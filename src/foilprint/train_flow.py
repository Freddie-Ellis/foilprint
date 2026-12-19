"""Train the FiLM flow model that corrects the panel-method prior.

Edit the settings block below, then run:

    python -m foilprint.train_flow

Folds match the shape autoencoder's k-fold split, and fold i uses the shape
encoder trained *without* fold i's airfoils, so validation airfoils are unseen
by both models. The refit on all training cases uses the encoder refit on all.

Per point the model predicts corrections to a physics prior plus an
auxiliary log1p(nu_t / nu) channel:

    velocity / U = A + phi(d) * r_uv,   phi(d) = d / (d + wall_scale)
    Cp           = prior_cp + r_cp

with the velocity base A set by ``prior``:

* ``"wall_law"``: A = law-of-the-wall prior (panel velocity damped by
  Musker's profile with a flat-plate friction estimate; see ``wall_law``).
  It is zero on the wall and carries an estimated wall shear, so the network
  only corrects the wall gradient and the boundary layer.
* ``"panel"``: A = phi(d) * panel velocity (the inviscid prior, made no-slip
  by phi), i.e. velocity = phi * (panel + r).

``d`` is the wall distance. phi = 0 on the wall (exact no-slip) and ~1 far
from it. Near the wall phi * r has gradient r / wall_scale, so the network's
output is a normal-sized correction to the wall gradient that sets wall shear
and viscous drag, instead of tiny velocities ~1e-6 chord off the wall.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from . import drag_gp, paths, physics, splits, wall_forces
from .flow_data import (
    FEATURE_NAMES,
    NEAREST_WALL_FEATURES,
    PRIOR_PANELS_PER_SIDE,
    CaseArrays,
    attach_wall_fields,
    build_training_cache,
    build_wall_fields_cache,
    cache_path,
    load_case,
)
from .models.autoencoder import MultiTaskShapeAE
from .models.flow import FiLMFlowNet
from .naming import parse_case_name
from .shape_targets import PANEL_ALPHAS_DEG
from .train_shape import ShapeTrainConfig, shape_arrays

# ------------------------------------------------------------ settings
SPLIT: splits.SplitId = "full"
DATA_ROOT: Path = paths.DATASET_ROOT
CACHE_DIR: Path = paths.CACHE_DIR
SHAPE_RUN: Path = paths.RUNS_DIR / "shape_ae" / "full-20261211-183501"
FOLDS_TO_RUN: list[int] = [0]  # TODO: run all folds (list(range(k))) on the HPC
REFIT_ALL: bool = False  # True: also train on all training cases with the refit encoder
RUN_NAME: str | None = None  # None -> runs/flow/<split>-<time>
# ---------------------------------------------------------------------

Log = splits.Log
N_OUT: int = 4  # residual u, residual v, residual Cp, log1p(nu_t / nu)
VELOCITY: slice = slice(0, 2)
# Feature columns left unscaled: wall normals and the on-wall flag.
UNSCALED_FEATURES: tuple[int, ...] = tuple(FEATURE_NAMES.index(k) for k in ("nx", "ny", "on_wall"))
# Inputs that are non-zero on wall nodes only; dropping them leaves the wall identified by the continuous
# wall-distance, y+ and bl_frac inputs.
WALL_ONLY_FEATURES: tuple[str, ...] = ("nx", "ny", "on_wall")


def feature_columns(drop: list[str], nearest_wall: bool = False) -> list[int]:
    """Indices into ``FEATURE_NAMES`` of the inputs a model uses; the nearest-wall ones only with ``nearest_wall``."""
    unknown = set(drop) - set(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"unknown features to drop: {sorted(unknown)}")
    left_out = set(drop) | (set() if nearest_wall else set(NEAREST_WALL_FEATURES))
    return [i for i, n in enumerate(FEATURE_NAMES) if n not in left_out]


def load_flow_case(cache_dir: Path, name: str, nearest_wall: bool, panels: int = PRIOR_PANELS_PER_SIDE) -> CaseArrays:
    """A cached case (prior with ``panels`` per side), with its nearest-wall fields when the model uses them."""
    case = load_case(cache_path(cache_dir, name, panels), name)
    return attach_wall_fields(case, cache_dir, panels) if nearest_wall else case


class FlowTrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt setting is an error, not silently ignored

    split: splits.SplitId = "full"
    width: int = 256  # TODO: sweep
    depth: int = 6  # TODO: sweep
    cond_hidden: int = 128
    epochs: int = 100  # TODO: choose by k-fold once all folds run
    cases_per_step: int = 8
    points_per_case: int = 4096  # TODO: sweep; more points per step = smoother gradients
    pool_points: int = 65536  # points per training case kept in RAM (all wall points + random others)
    # Share of each step's points taken from the wall group (wall + near-wall points). 0.1 before near-wall
    # points were added; 0.2 keeps about as many wall points per step, as the two groups are similar in size.
    wall_fraction: float = 0.2  # TODO: tune
    wall_weight: float = 5.0  # TODO: tune; loss weight on wall points (surface Cp drives several metrics)
    # Treat the first layer of off-wall points (``CaseArrays.near_wall``) like wall points: always in the pool,
    # drawn from the wall share of each step, and weighted by ``wall_weight``, with their velocity learned.
    # The scorer's wall shear depends only on velocity there. TODO: confirm on fold 0 (history.md, section 15).
    near_wall: bool = True
    # Add ``NEAREST_WALL_FEATURES`` to the inputs: the normal, curvature, surface position and panel Cp and
    # tangential speed of the wall point nearest each mesh point (off-wall points otherwise see no normal).
    # Fold 0, default budget: 93.6 -> 95.3 (history.md, section 17). TODO: confirm on all folds (sweep).
    nearest_wall_features: bool = True
    # Per-case pressure weights (``case_pressure_weights``): each training case's Cp loss is divided by its CFD
    # Cp mean square (wall nodes: over the wall; other points: over the field) to this power, so the loss tracks
    # the scorer's per-case relative errors. 0 is off, 1 matches the scorer: high-angle cases have pressure fields
    # 5-6x larger, so plain MSE favours them. Fold 0, power 1: 95.3 -> 94.9 (history.md, section 18), so off.
    case_pressure_power: float = 0.0
    # Panels per side of the prior's panel method; each count has its own caches (the first run at a new count
    # derives them from the PRIOR_PANELS_PER_SIDE ones). Fold 0: 150 -> 300 took 95.3 -> 95.9 (history.md, section 19).
    # Models saved before this setting used 150. TODO: try 600 (prior discretisation error against 1,200).
    prior_panels: int = 300
    channel_weights: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 0.1])  # TODO: tune nu_t weight
    # Wall-factor length [chord]. Measured on 3 cases: 5e-5 gives near-wall targets about the size of
    # far-field ones (p99 ~1 vs ~0.4-0.9); 2e-4 has p99 up to ~6, 1e-3 up to ~37. TODO: sweep on k-fold.
    wall_scale: float = 5e-5
    # Velocity base the network corrects: "wall_law" (law-of-the-wall prior) or "panel" (inviscid prior, as in
    # the first fold-0 runs). TODO: confirm "wall_law" on all folds (sweep).
    prior: Literal["wall_law", "panel"] = "wall_law"
    lr: float = 1e-3  # TODO: tune
    weight_decay: float = 1e-4
    grad_clip: float = 1.0  # max gradient norm; stops the loss spike seen at peak learning rate
    # RANS physics term (``physics``): weight on the robust relative continuity + momentum residual at mesh
    # stencils; 0 turns it off (and skips the stencil cache). Fold 0: 0.1 scored 77.8 and 0.01 scored 87.2, vs
    # 87.7 without (docs/history.md). TODO: a late start or excluding the inner BL, if it's revisited.
    physics_weight: float = 0.0
    physics_pool_centres: int = 512  # stencils per training case kept in RAM; TODO: raise if RAM allows
    physics_centres_per_case: int = 128  # stencils per case per step (each costs 1 + K_MAX evaluations); TODO: tune
    # Pressure-force term (``wall_forces``): weight on mean squared error of each step's cases' integrated pressure
    # drag and lift, each divided by its spread over the training cases; 0 turns it off. TODO: sweep on fold 0.
    force_weight: float = 0.0
    # Drag projection (``drag_gp`` + ``wall_forces.project_drag``): fit a GP for each case's pressure drag on the
    # training airfoils, save it beside the model, and also score predictions whose wall Cp is moved to match it.
    # Fold 0: 87.7 -> 91.0 (Cd R^2 0.751 -> 0.981). TODO: confirm on all folds (sweep).
    drag_projection: bool = True
    # Inputs left out of the network, by name in FEATURE_NAMES (e.g. WALL_ONLY_FEATURES). Dropping the wall-only
    # inputs scored 81.3 vs 87.7 on fold 0 (one seed each), so none are dropped by default.
    drop_features: list[str] = Field(default_factory=list)
    eval_every: int = 10
    seed: int = 0


# ------------------------------------------------------------- shape latents


def load_encoder(path: Path, device: torch.device) -> tuple[MultiTaskShapeAE, dict[str, Any]]:
    """Frozen shape autoencoder and its checkpoint."""
    state: dict[str, Any] = torch.load(path, map_location=device, weights_only=False)
    cfg = ShapeTrainConfig(**state["config"])
    n_in = len(state["norm"]["shape"][0])
    model = MultiTaskShapeAE(n_in=n_in, latent=cfg.latent, hidden=cfg.hidden, n_alphas=len(PANEL_ALPHAS_DEG))
    model.load_state_dict(state["model"])
    model.to(device).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, state


@torch.no_grad()
def encode_shapes(names: list[str], encoder_path: Path, cache_dir: Path | None, device: torch.device) -> np.ndarray:
    """Shape latent z for each case, (len(names), latent)."""
    model, state = load_encoder(encoder_path, device)
    cfg = ShapeTrainConfig(**state["config"])
    mean, std = (np.asarray(a, dtype=np.float32) for a in state["norm"]["shape"])
    shape = (shape_arrays(names, cfg.n_per_side, cache_dir)["shape"] - mean) / std
    return model.encode(torch.as_tensor(shape, device=device)).cpu().numpy()


def conditions(names: list[str], z: np.ndarray) -> np.ndarray:
    """Per-case condition vector [z, AoA (deg), log10 Re]."""
    cases = [parse_case_name(n) for n in names]
    extra = np.array([[c.aoa_deg, math.log10(c.reynolds)] for c in cases], dtype=np.float32)
    return np.hstack([z.astype(np.float32), extra])


# ----------------------------------------------------------- point pools


@dataclass
class FlowNorm:
    feat_mean: np.ndarray
    feat_std: np.ndarray
    target_mean: np.ndarray
    target_std: np.ndarray
    cond_mean: np.ndarray
    cond_std: np.ndarray

    def to_dict(self) -> dict[str, list[float]]:
        return {k: v.tolist() for k, v in self.__dict__.items()}

    @classmethod
    def from_dict(cls, d: dict[str, list[float]]) -> FlowNorm:
        return cls(**{k: np.asarray(v, dtype=np.float32) for k, v in d.items()})


@dataclass
class Pool:
    features: torch.Tensor  # (C, P, F), normalised; wall points first in each case, then near-wall points
    target: torch.Tensor  # (C, P, N_OUT), normalised
    wall: torch.Tensor  # (C, P) bool
    n_wall: torch.Tensor  # (C,) number of wall + near-wall points at the start of each case's row
    cond: torch.Tensor  # (C, n_cond), normalised
    near: torch.Tensor | None = None  # (C, P) bool, near-wall points; None when they are not used
    cp_weight: torch.Tensor | None = None  # (C, 2) per-case Cp loss weights (wall nodes, other points); None: all 1


def wall_factor(sdf: np.ndarray, wall_scale: float) -> np.ndarray:
    """phi(d) = d / (d + wall_scale): 0 on the wall, -> 1 far from it.

    ``wall_scale = 0`` gives phi = 1 off the wall, i.e. plain velocity
    prediction (how models trained before the wall factor worked).
    """
    if wall_scale == 0.0:
        return (sdf > 0).astype(np.float32)
    return sdf / (sdf + wall_scale)


PriorKind = Literal["wall_law", "panel"]


def velocity_base(case: CaseArrays, wall_scale: float, prior: PriorKind) -> np.ndarray:
    """The velocity the network corrects, A in velocity = A + phi * r, (N, 2); zero on the wall."""
    if prior == "wall_law":
        base = case.wall_law_prior()
    else:
        base = wall_factor(case.sdf, wall_scale)[:, None] * case.prior[:, :2]
    base = base.astype(np.float32)
    base[case.surface] = 0.0
    return base


def residual_target(case: CaseArrays, wall_scale: float, prior: PriorKind = "panel") -> np.ndarray:
    """What the network learns, (N, 4): (velocity - A) / phi, Cp - prior Cp, nu_t channel.

    Wall points have phi = 0; their velocity targets are set to 0 and masked
    out of the loss (no-slip is exact there).
    """
    if case.target is None:
        raise ValueError(f"{case.name} has no CFD targets")
    off = ~case.surface
    phi = wall_factor(case.sdf, wall_scale)
    base = velocity_base(case, wall_scale, prior)
    vel = np.zeros((len(case.sdf), 2), dtype=np.float32)
    vel[off] = (case.target[off, :2] - base[off]) / phi[off, None]
    cp = case.target[:, 2] - case.prior[:, 2]
    return np.column_stack([vel, cp, case.target[:, 3]]).astype(np.float32)


def velocity_from_output(
    case: CaseArrays, r_uv: np.ndarray, wall_scale: float, prior: PriorKind = "panel"
) -> np.ndarray:
    """Inverse of the velocity part of ``residual_target``: (N, 2) u/U, v/U, zero on the wall."""
    vel = velocity_base(case, wall_scale, prior) + wall_factor(case.sdf, wall_scale)[:, None] * r_uv
    vel[case.surface] = 0.0
    return vel


def near_wall_mask(case: CaseArrays, use: bool) -> np.ndarray:
    """The case's near-wall points if ``use``, else none, (N,) bool."""
    if not use:
        return np.zeros(len(case.sdf), dtype=bool)
    if case.near_wall is None:
        raise ValueError(f"{case.name}: cache has no near-wall mask (rebuild it, flow cache v4)")
    return case.near_wall


def _pool_rows(
    case: CaseArrays, n_points: int, wall_scale: float, prior: PriorKind, rng: np.random.Generator,
    columns: list[int], use_near_wall: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, int]:
    """Pool rows for one case: wall points, then near-wall points, then random others."""
    near = near_wall_mask(case, use_near_wall)
    wall_idx = np.flatnonzero(case.surface)
    near_idx = np.flatnonzero(near)
    other = np.flatnonzero(~case.surface & ~near)
    n_group = len(wall_idx) + len(near_idx)
    n_other = n_points - n_group
    if n_other <= 0:
        raise ValueError(f"pool_points {n_points} is smaller than {case.name}'s {n_group} wall and near-wall points")
    idx = np.concatenate([wall_idx, near_idx, rng.choice(other, size=n_other, replace=len(other) < n_other)])
    feats = case.features()[np.ix_(idx, columns)]
    return feats, residual_target(case, wall_scale, prior)[idx], case.surface[idx], near[idx], n_group


def build_pool(
    names: list[str], cases: Iterable[CaseArrays], n_points: int, wall_scale: float, prior: PriorKind, seed: int,
    columns: list[int], use_near_wall: bool = False,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Raw (unnormalised) pool arrays: features, targets, wall mask, near-wall mask, wall-group counts."""
    rng = np.random.default_rng(seed)
    feats, targs, walls, nears, n_wall = [], [], [], [], []
    for name, case in zip(names, cases, strict=True):
        if case.name != name:
            raise ValueError(f"case order mismatch: {case.name} != {name}")
        f, t, w, nr, nw = _pool_rows(case, n_points, wall_scale, prior, rng, columns, use_near_wall)
        feats.append(f), targs.append(t), walls.append(w), nears.append(nr), n_wall.append(nw)
    return np.stack(feats), np.stack(targs), np.stack(walls), np.stack(nears), np.asarray(n_wall)


def fit_flow_norm(features: np.ndarray, target: np.ndarray, cond: np.ndarray, columns: list[int]) -> FlowNorm:
    """Statistics from the training pool only; ``columns`` names the feature columns present."""
    flat_f = features.reshape(-1, features.shape[-1])
    feat_mean, feat_std = flat_f.mean(0), flat_f.std(0) + 1e-6
    unscaled = [k for k, c in enumerate(columns) if c in UNSCALED_FEATURES]
    feat_mean[unscaled], feat_std[unscaled] = 0.0, 1.0
    flat_t = target.reshape(-1, target.shape[-1])
    return FlowNorm(
        feat_mean=feat_mean.astype(np.float32),
        feat_std=feat_std.astype(np.float32),
        target_mean=flat_t.mean(0).astype(np.float32),
        target_std=(flat_t.std(0) + 1e-6).astype(np.float32),
        cond_mean=cond.mean(0).astype(np.float32),
        cond_std=(cond.std(0) + 1e-6).astype(np.float32),
    )


def case_pressure_weights(mean_squares: np.ndarray, power: float) -> np.ndarray:
    """Per-case Cp loss weights from each case's CFD Cp mean squares, (C, 2) -> (C, 2), mean 1 per column.

    ``mean_squares`` holds, per training case, mean Cp^2 over its wall nodes and over all its points. The weight is
    1 / mean square to ``power`` (1: the loss then sums each case's squared error relative to its own size, as the
    scorer's per-case relative L2 does; 0: all 1).
    """
    w = np.asarray(mean_squares, dtype=np.float64) ** -power
    return (w / w.mean(axis=0, keepdims=True)).astype(np.float32)


def point_cp_weights(pool: Pool, case_idx: torch.Tensor, wall: torch.Tensor) -> torch.Tensor | None:
    """(B, P) Cp loss weight of each sampled point: its case's wall weight on wall nodes, field weight elsewhere."""
    if pool.cp_weight is None:
        return None
    w = pool.cp_weight[case_idx]  # (B, 2)
    return torch.where(wall, w[:, :1], w[:, 1:])


def sample_batch(
    pool: Pool, case_idx: torch.Tensor, n_points: int, wall_fraction: float, gen: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Random points from each chosen case: a fixed share from the wall group, the rest elsewhere.

    Returns features, targets, the wall mask and the near-wall mask.
    """
    n_wall_pts = int(round(wall_fraction * n_points))
    n_pool = pool.features.shape[1]
    nw = pool.n_wall[case_idx].unsqueeze(1)
    iw = (torch.rand(len(case_idx), n_wall_pts, generator=gen) * nw).long()
    io = nw + (torch.rand(len(case_idx), n_points - n_wall_pts, generator=gen) * (n_pool - nw)).long()
    idx = torch.cat([iw, io], dim=1)
    rows = case_idx.unsqueeze(1)
    near = pool.near[rows, idx] if pool.near is not None else torch.zeros_like(pool.wall[rows, idx])
    return pool.features[rows, idx], pool.target[rows, idx], pool.wall[rows, idx], near


# ------------------------------------------------------------------ loss


def flow_loss(
    pred: torch.Tensor, target: torch.Tensor, wall: torch.Tensor, cfg: FlowTrainConfig,
    near: torch.Tensor | None = None, cp_w: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted MSE on normalised outputs.

    Wall and near-wall points get ``wall_weight``. Velocity is not learned on
    the wall: no-slip sets it to zero exactly, so those terms are masked out.
    ``cp_w`` (B, P) further weights the Cp channel point by point (``point_cp_weights``).
    """
    heavy = wall if near is None else wall | near
    point_w = torch.where(heavy, cfg.wall_weight, 1.0).unsqueeze(-1).expand_as(pred).clone()
    point_w[..., VELOCITY] = point_w[..., VELOCITY] * (~wall).unsqueeze(-1)
    if cp_w is not None:
        point_w[..., 2] = point_w[..., 2] * cp_w
    se = (pred - target) ** 2 * point_w
    per_channel = se.sum(dim=(0, 1)) / point_w.sum(dim=(0, 1)).clamp_min(1e-12)
    weights = torch.as_tensor(cfg.channel_weights, device=pred.device)
    names = ("u", "v", "cp", "nut")
    return (per_channel * weights).sum(), {n: float(v) for n, v in zip(names, per_channel.detach())}


# ---------------------------------------------------- pressure-force term


@dataclass
class ForcePool:
    """Per training case: wall-node weights giving (Cd_p, Cl_p) from wall Cp, in pool row order."""

    weights: torch.Tensor  # (C, W, 2), zero beyond each case's wall nodes; W = max wall count
    prior_cp: torch.Tensor  # (C, W) panel Cp at the wall nodes
    true: torch.Tensor  # (C, 2) CFD pressure drag and lift coefficients
    scale: torch.Tensor  # (2,) spread (std) of ``true`` over the training cases


def force_rows(case: CaseArrays, weights: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weights and panel Cp at the wall nodes (the pool's first rows), and the true (Cd_p, Cl_p)."""
    wall = np.flatnonzero(case.surface)
    if len(wall) != len(weights) or case.target is None:
        raise ValueError(f"{case.name}: {len(weights)} force weights for {len(wall)} wall nodes, or no targets")
    true = weights.T @ case.target[wall, 2].astype(np.float64)
    return weights.astype(np.float32), case.prior[wall, 2], true


def force_loss(
    model: FiLMFlowNet, pool: Pool, fpool: ForcePool, cond: torch.Tensor, case_idx: torch.Tensor,
    norm_t: tuple[torch.Tensor, torch.Tensor], device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Mean squared error of integrated pressure drag and lift over the chosen cases, in units of their spread.

    All of each case's wall nodes are evaluated (the integral needs every one);
    rows past a case's wall nodes have zero weight.
    """
    n_rows = fpool.weights.shape[1]
    feats = pool.features[case_idx, :n_rows].to(device)
    out = model(feats, cond)
    cp = fpool.prior_cp[case_idx].to(device) + out[..., 2] * norm_t[1][2] + norm_t[0][2]
    pred = torch.einsum("cw,cwk->ck", cp, fpool.weights[case_idx].to(device))
    err = (pred - fpool.true[case_idx].to(device)) / fpool.scale.to(device)
    sq = err.pow(2).mean(0)
    return sq.sum(), {"cdp_err_rel": float(sq[0].detach().sqrt()), "clp_err_rel": float(sq[1].detach().sqrt())}


# --------------------------------------------------------- physics term


@dataclass
class PhysicsPool:
    """Stencils per training case: network inputs at each centre and its neighbours, and derivative weights."""

    features: torch.Tensor  # (C, M, 1 + K, F), normalised
    base: torch.Tensor  # (C, M, 1 + K, 4): velocity base A (2), wall factor phi, prior Cp
    coef: torch.Tensor  # (C, M, N_DERIV, K)
    scale_cont: torch.Tensor  # (C, M) truth term sizes
    scale_mom: torch.Tensor  # (C, M)
    reynolds: torch.Tensor  # (C,)


def physics_rows(
    case: CaseArrays, st: physics.CaseStencils, n_centres: int, wall_scale: float, prior: PriorKind,
    rng: np.random.Generator, columns: list[int],
) -> tuple[np.ndarray, ...]:
    """One case's physics-pool arrays (raw features) and its truth residual floor (cont, mom)."""
    if len(st.centres) < n_centres:
        raise ValueError(f"{case.name}: {len(st.centres)} stencils, fewer than physics_pool_centres {n_centres}")
    keep = np.sort(rng.choice(len(st.centres), size=n_centres, replace=False))
    centres, nbr = st.centres[keep], st.neighbours[keep]
    per_node = np.column_stack([
        velocity_base(case, wall_scale, prior), wall_factor(case.sdf, wall_scale), case.prior[:, 2],
    ]).astype(np.float32)
    sub = physics.CaseStencils(case.name, centres, nbr, st.coef[keep], st.scale_cont[keep], st.scale_mom[keep],
                               st.reynolds)
    floor = physics.truth_floor(sub, case.target) if case.target is not None else (math.nan, math.nan)
    return (
        physics.stencil_fields(case.features()[:, columns], centres, nbr),
        physics.stencil_fields(per_node, centres, nbr),
        sub.coef, sub.scale_cont, sub.scale_mom, np.float64(st.reynolds), np.asarray(floor),
    )


def physics_loss(
    model: FiLMFlowNet, ppool: PhysicsPool, cond: torch.Tensor, case_idx: torch.Tensor, norm_t: tuple[torch.Tensor, torch.Tensor],
    n_centres: int, gen: torch.Generator, device: torch.device,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Robust relative RANS residual, mean log(1 + r^2) for continuity and momentum, at random stencils.

    The network is evaluated at every stencil node; its outputs become
    physical fields exactly as in ``predict_case`` (velocity = A + phi * r,
    Cp = prior + r, nu_t / nu = expm1 of the last channel), then go through
    ``physics.rans_residuals`` in float64.
    """
    n_pool = ppool.features.shape[1]
    j = (torch.rand(len(case_idx), n_centres, generator=gen) * n_pool).long()
    rows = case_idx.unsqueeze(1)
    feats, base = ppool.features[rows, j].to(device), ppool.base[rows, j].to(device)  # (B, m, 1+K, .)
    b, m, nodes, n_feat = feats.shape
    out = model(feats.reshape(b, m * nodes, n_feat), cond).reshape(b, m, nodes, N_OUT)
    out = out * norm_t[1] + norm_t[0]
    velocity = base[..., :2] + base[..., 2:3] * out[..., VELOCITY]
    pressure = 0.5 * (base[..., 3] + out[..., 2])
    nut_ratio = torch.expm1(out[..., 3]).clamp_min(0.0)
    fields = torch.cat([velocity, pressure.unsqueeze(-1), nut_ratio.unsqueeze(-1)], dim=-1).double()
    res = physics.rans_residuals(fields, ppool.coef[rows, j].to(device).double(),
                                 ppool.reynolds[case_idx].to(device).double().view(-1, 1))
    cont, mom = physics.relative_residuals(res, ppool.scale_cont[rows, j].to(device).double(),
                                           ppool.scale_mom[rows, j].to(device).double())
    # Robust: log(1 + r^2) ~ r^2 near the truth floor (~0.01) but grows only logarithmically for the heavy tail
    # (the data-only model's momentum residual has p99 ~50x its terms), so a few stencils cannot swamp the data loss.
    loss = torch.log1p(cont.pow(2)).mean() + torch.log1p(mom.pow(2)).mean()
    with torch.no_grad():
        parts = {"cont_rel_rms": float(cont.pow(2).mean().sqrt()), "mom_rel_rms": float(mom.pow(2).mean().sqrt()),
                 "mom_rel_median": float(mom.median())}
    return loss.float(), parts


# ------------------------------------------------------------ prediction


@torch.no_grad()
def predict_case(
    model: FiLMFlowNet, case: CaseArrays, cond_raw: np.ndarray, norm: FlowNorm, wall_scale: float,
    prior: PriorKind, device: torch.device, chunk: int = 65536, columns: list[int] | None = None,
) -> np.ndarray:
    """Full-mesh prediction, (N, 4): u/U, v/U, Cp, log1p(nu_t/nu); velocity zero on the wall.

    ``columns`` are the model's feature columns (``model_columns``); None takes
    the leading ones, as models trained before features were added need.
    """
    model.eval()
    if columns is None:
        columns = list(range(len(norm.feat_mean)))
    feats = (case.features()[:, columns] - norm.feat_mean) / norm.feat_std
    cond = torch.as_tensor((cond_raw - norm.cond_mean) / norm.cond_std, device=device).unsqueeze(0)
    out = np.empty((len(feats), N_OUT), dtype=np.float32)
    for i in range(0, len(feats), chunk):
        x = torch.as_tensor(feats[i:i + chunk], device=device).unsqueeze(0)
        out[i:i + chunk] = model(x, cond)[0].cpu().numpy()
    out = out * norm.target_std + norm.target_mean
    velocity = velocity_from_output(case, out[:, VELOCITY], wall_scale, prior)
    return np.column_stack([velocity, case.prior[:, 2] + out[:, 2], out[:, 3]]).astype(np.float32)


def model_columns(cfg: FlowTrainConfig, norm: FlowNorm) -> list[int]:
    """Feature columns of a trained model: its kept features, or the leading ones for models without drops."""
    if cfg.drop_features or cfg.nearest_wall_features:
        return feature_columns(cfg.drop_features, cfg.nearest_wall_features)
    return list(range(len(norm.feat_mean)))


def drag_projected(pred: np.ndarray, case: CaseArrays, weights: np.ndarray, cd_p_target: float) -> np.ndarray:
    """A prediction whose wall Cp is moved (``wall_forces.project_drag``) to give pressure drag ``cd_p_target``."""
    out = pred.copy()
    out[case.surface, 2] = wall_forces.project_drag(pred[case.surface, 2], weights, cd_p_target)
    return out


def prior_prediction(case: CaseArrays, prior: PriorKind = "panel") -> np.ndarray:
    """A prior alone (with no-slip), as a baseline, (N, 3): u/U, v/U, Cp.

    ``"panel"``: inviscid velocity, zeroed on the wall. ``"wall_law"``: the
    law-of-the-wall prior. Pressure is the panel Cp in both.
    """
    if prior == "wall_law":
        vel = case.wall_law_prior()
    else:
        vel = case.prior[:, :2].copy()
    vel[case.surface] = 0.0
    return np.column_stack([vel, case.prior[:, 2]]).astype(np.float32)


# --------------------------------------------------------------- metrics


def rel_l2(pred: np.ndarray, true: np.ndarray) -> float:
    return float(np.linalg.norm(pred - true) / max(np.linalg.norm(true), 1e-12))


def field_metrics(pred: np.ndarray, case: CaseArrays) -> dict[str, float]:
    """Relative L2 errors for one case (equal-node weighting)."""
    if case.target is None:
        raise ValueError(f"{case.name} has no CFD targets")
    wall = case.surface
    return {
        "vel_rel_l2": rel_l2(pred[:, VELOCITY], case.target[:, VELOCITY]),
        "p_rel_l2": rel_l2(pred[:, 2], case.target[:, 2]),
        "wall_p_rel_l2": rel_l2(pred[wall, 2], case.target[wall, 2]),
    }


def mean_metrics(per_case: list[dict[str, float]], prefix: str = "") -> dict[str, float]:
    return {f"{prefix}{k}": float(np.mean([m[k] for m in per_case])) for k in per_case[0]}


def benchmark_validation(
    preds: dict[str, np.ndarray], dataset_root: Path, split: splits.SplitId, cache_dir: Path | None, log: Log = print
) -> dict[str, float]:
    """FluidsBench overall and component scores on validation (training) cases.

    ``preds`` maps case name -> (N, >=3) dimensionless prediction (u/U, v/U, Cp, ...).
    """
    from .benchmark_score import aggregate, component_breakdown, score_case

    cases = []
    for i, (name, pred) in enumerate(preds.items(), 1):
        u_inf = parse_case_name(name).u_inf
        cases.append(score_case(dataset_root, name, pred[:, VELOCITY] * u_inf, pred[:, 2] * 0.5 * u_inf**2,
                                split, cache_dir))
        if i % 40 == 0:
            log(f"    scored {i}/{len(preds)} cases")
    values = aggregate(cases)
    return {**values, **component_breakdown(values)}


# -------------------------------------------------------------- training


def train_flow(
    train_names: list[str],
    val_names: list[str] | None,
    encoder_path: Path,
    cfg: FlowTrainConfig,
    out_dir: Path,
    cache_dir: Path,
    dataset_root: Path | None = None,
    device: torch.device | None = None,
    log: Log = print,
) -> dict[str, float]:
    """Train one flow model; with ``val_names`` evaluate on their full meshes.

    ``dataset_root`` enables the force and wall-shear metrics at the end.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cond_train = conditions(train_names, encode_shapes(train_names, encoder_path, cache_dir, device))
    columns = feature_columns(cfg.drop_features, cfg.nearest_wall_features)
    use_physics = cfg.physics_weight > 0.0
    phys_rows: list[tuple[np.ndarray, ...]] = []
    phys_rng = np.random.default_rng(cfg.seed + 1)
    use_force = cfg.force_weight > 0.0
    f_rows: list[tuple[np.ndarray, np.ndarray, np.ndarray]] = []
    cdp_train: list[float] = []
    cp_mean_squares: list[tuple[float, float]] = []

    def training_cases() -> Iterable[CaseArrays]:
        """Each training case once; the physics rows are taken on the same pass."""
        for n in train_names:
            case = load_flow_case(cache_dir, n, cfg.nearest_wall_features, cfg.prior_panels)
            if use_physics:
                st = physics.load_stencils(physics.stencil_path(cache_dir, n), n)
                phys_rows.append(physics_rows(case, st, cfg.physics_pool_centres, cfg.wall_scale, cfg.prior, phys_rng,
                                              columns))
            if use_force:
                f_rows.append(force_rows(case, wall_forces.load_weights(cache_dir, n)))
            if cfg.drag_projection:
                cdp_train.append(float(force_rows(case, wall_forces.load_weights(cache_dir, n))[2][0]))
            if cfg.case_pressure_power > 0.0 and case.target is not None:
                cp = case.target[:, 2].astype(np.float64)
                cp_mean_squares.append((float(np.mean(cp[case.surface] ** 2)), float(np.mean(cp**2))))
            yield case

    feats, targs, walls, nears, n_wall = build_pool(
        train_names, training_cases(), cfg.pool_points, cfg.wall_scale, cfg.prior, cfg.seed, columns, cfg.near_wall,
    )
    norm = fit_flow_norm(feats, targs, cond_train, columns)
    ppool: PhysicsPool | None = None
    if use_physics:
        cols = list(zip(*phys_rows, strict=True))
        ppool = PhysicsPool(
            features=torch.as_tensor((np.stack(cols[0]) - norm.feat_mean) / norm.feat_std),
            base=torch.as_tensor(np.stack(cols[1])),
            coef=torch.as_tensor(np.stack(cols[2])),
            scale_cont=torch.as_tensor(np.stack(cols[3])),
            scale_mom=torch.as_tensor(np.stack(cols[4])),
            reynolds=torch.as_tensor(np.asarray(cols[5])),
        )
        floor = np.stack(cols[6]).mean(0)
        del phys_rows, cols
        log(f"  physics pool: {cfg.physics_pool_centres} stencils per case; CFD truth floor "
            f"(rms relative residual) continuity {floor[0]:.4f}, momentum {floor[1]:.4f}")
    norm_t = (torch.as_tensor(norm.target_mean, device=device), torch.as_tensor(norm.target_std, device=device))
    fpool: ForcePool | None = None
    if use_force:
        n_rows = max(len(w) for w, _, _ in f_rows)
        weights = np.zeros((len(f_rows), n_rows, 2), dtype=np.float32)
        prior_cp = np.zeros((len(f_rows), n_rows), dtype=np.float32)
        for c, (w, pc, _) in enumerate(f_rows):
            weights[c, :len(w)], prior_cp[c, :len(w)] = w, pc
        true = np.stack([t for _, _, t in f_rows])
        fpool = ForcePool(torch.as_tensor(weights), torch.as_tensor(prior_cp),
                          torch.as_tensor(true, dtype=torch.float32), torch.as_tensor(true.std(0), dtype=torch.float32))
        del f_rows
        log(f"  force pool: up to {n_rows} wall nodes per case; training spread of Cd_p {true[:, 0].std():.5f}, "
            f"Cl_p {true[:, 1].std():.4f}")
    pool = Pool(
        features=torch.as_tensor((feats - norm.feat_mean) / norm.feat_std),
        target=torch.as_tensor((targs - norm.target_mean) / norm.target_std),
        wall=torch.as_tensor(walls),
        n_wall=torch.as_tensor(n_wall),
        cond=torch.as_tensor((cond_train - norm.cond_mean) / norm.cond_std),
        near=torch.as_tensor(nears) if cfg.near_wall else None,
        cp_weight=(torch.as_tensor(case_pressure_weights(np.array(cp_mean_squares), cfg.case_pressure_power))
                   if cfg.case_pressure_power > 0.0 else None),
    )
    if pool.cp_weight is not None:
        cw = pool.cp_weight.numpy()
        log(f"  per-case Cp weights (power {cfg.case_pressure_power}): wall {cw[:, 0].min():.3f}-{cw[:, 0].max():.2f}, "
            f"field {cw[:, 1].min():.3f}-{cw[:, 1].max():.2f} (mean 1)")
    del feats, targs, walls, nears
    log(f"  pool ready: {len(train_names)} cases x {cfg.pool_points} points ({time.time() - t0:.0f} s)"
        + (f"; wall + near-wall points per case: median {int(np.median(n_wall))}" if cfg.near_wall else ""))

    val_cases: list[CaseArrays] = []
    cond_val = np.zeros((0, pool.cond.shape[1]), dtype=np.float32)
    if val_names:
        val_cases = [load_flow_case(cache_dir, n, cfg.nearest_wall_features, cfg.prior_panels) for n in val_names]
        cond_val = conditions(val_names, encode_shapes(val_names, encoder_path, cache_dir, device))
        prior_metrics = mean_metrics([field_metrics(prior_prediction(c, cfg.prior), c) for c in val_cases], "prior_")
        log(f"  {cfg.prior} prior alone: " + ", ".join(f"{k} {v:.4f}" for k, v in prior_metrics.items()))
    else:
        prior_metrics = {}

    model = FiLMFlowNet(len(columns), pool.cond.shape[1], N_OUT, cfg.width, cfg.depth, cfg.cond_hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(train_names) / cfg.cases_per_step)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch)
    gen = torch.Generator().manual_seed(cfg.seed)
    log(f"  model: {sum(p.numel() for p in model.parameters()):,} parameters")

    final: dict[str, float] = {}
    with open(out_dir / "log.csv", "w", newline="", encoding="utf-8") as log_file:
        writer: csv.DictWriter[str] | None = None
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            perm = torch.randperm(len(train_names), generator=gen)
            running: list[float] = []
            running_aux: dict[str, list[float]] = {}
            for i in range(0, len(perm), cfg.cases_per_step):
                idx = perm[i:i + cfg.cases_per_step]
                x, y, wall, near = sample_batch(pool, idx, cfg.points_per_case, cfg.wall_fraction, gen)
                cond = pool.cond[idx].to(device)
                pred = model(x.to(device), cond)
                cp_w = point_cp_weights(pool, idx, wall)
                loss, _ = flow_loss(pred, y.to(device), wall.to(device), cfg, near.to(device),
                                    None if cp_w is None else cp_w.to(device))
                opt.zero_grad(set_to_none=True)
                terms: dict[str, torch.Tensor] = {"data": loss}
                parts: dict[str, float] = {}
                if ppool is not None:
                    phys, p_parts = physics_loss(model, ppool, cond, idx, norm_t, cfg.physics_centres_per_case, gen, device)
                    terms["phys"], parts = cfg.physics_weight * phys, {**parts, **p_parts}
                if fpool is not None:
                    force, f_parts = force_loss(model, pool, fpool, cond, idx, norm_t, device)
                    terms["force"], parts = cfg.force_weight * force, {**parts, **f_parts}
                if len(terms) == 1:
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
                else:
                    # Each term's gradient separately, to see which one drives (and gets clipped in) the update.
                    params = [p for p in model.parameters() if p.requires_grad]
                    for p in params:
                        p.grad = torch.zeros_like(p)
                    names = list(terms)
                    for k, name in enumerate(names):
                        grads = torch.autograd.grad(terms[name], params, retain_graph=k < len(names) - 1,
                                                    allow_unused=True)
                        norms = [torch.linalg.vector_norm(g) for g in grads if g is not None]
                        parts[f"grad_{name}"] = float(torch.linalg.vector_norm(torch.stack(norms))) if norms else 0.0
                        for p, g in zip(params, grads, strict=True):
                            if g is not None:
                                p.grad += g
                    total = torch.nn.utils.clip_grad_norm_(params, cfg.grad_clip)
                    parts["data_loss"], parts["clip_frac"] = float(loss.detach()), float(total > cfg.grad_clip)
                    loss = sum(terms.values())
                for k, v in parts.items():
                    running_aux.setdefault(k, []).append(v)
                opt.step()
                sched.step()
                running.append(float(loss.detach()))

            if epoch % cfg.eval_every and epoch != cfg.epochs:
                continue
            row: dict[str, float] = {"epoch": epoch, "time_s": round(time.time() - t0, 1), "train_loss": float(np.mean(running))}
            row.update({f"train_{k}": float(np.mean(v)) for k, v in running_aux.items()})
            if val_cases:
                preds = [predict_case(model, c, cond_val[j], norm, cfg.wall_scale, cfg.prior, device, columns=columns)
                         for j, c in enumerate(val_cases)]
                row.update(mean_metrics([field_metrics(p, c) for p, c in zip(preds, val_cases)], "val_"))
            final = dict(row)
            if writer is None:
                writer = csv.DictWriter(log_file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log_file.flush()
            log("  " + "  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))

    torch.save(
        {
            "model": model.state_dict(), "config": cfg.model_dump(), "norm": norm.to_dict(),
            "encoder": str(encoder_path), "train_cases": train_names, "val_cases": val_names or [],
        },
        out_dir / "model.pt",
    )
    final.update(prior_metrics)
    gp: drag_gp.DragGP | None = None
    if cfg.drag_projection:
        gp = drag_gp.fit_drag_gp(cond_train, np.asarray(cdp_train))
        gp.save(out_dir / "drag_gp.npz")
        log(f"  drag GP fitted on {len(cdp_train)} training cases (noise std {gp.noise_std:.2e})")
        if val_cases:
            true = np.array([force_rows(c, wall_forces.load_weights(cache_dir, c.name))[2][0] for c in val_cases])
            pred = gp.predict(cond_val)
            final["val_gp_cdp_r2"] = float(1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum())
            final["val_gp_cdp_rmse"] = float(np.sqrt(((pred - true) ** 2).mean()))
            log(f"  drag GP on validation: Cd_p R2 {final['val_gp_cdp_r2']:.3f}, rms {final['val_gp_cdp_rmse']:.2e}")
    if val_cases and dataset_root is not None:
        log("  FluidsBench score on the validation cases...")
        preds_by_name = {c.name: predict_case(model, c, cond_val[j], norm, cfg.wall_scale, cfg.prior, device, columns=columns)
                         for j, c in enumerate(val_cases)}
        bench = benchmark_validation(preds_by_name, dataset_root, cfg.split, cache_dir, log)
        final.update({f"bench_{k}": v for k, v in bench.items()})
        log(f"  FluidsBench overall score (validation): {bench['overall_score']:.1f}")
        if gp is not None:
            projected = {c.name: drag_projected(preds_by_name[c.name], c, wall_forces.load_weights(cache_dir, c.name),
                                                float(gp.predict(cond_val[j:j + 1])[0]))
                         for j, c in enumerate(val_cases)}
            bench_p = benchmark_validation(projected, dataset_root, cfg.split, cache_dir, log)
            final.update({f"bench_proj_{k}": v for k, v in bench_p.items()})
            log(f"  FluidsBench overall score with drag projection (validation): {bench_p['overall_score']:.1f}")
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    log(f"  done in {time.time() - t0:.0f} s")
    return final


# ------------------------------------------------------------------- run


def shape_fold_encoder(shape_run: Path, fold: int, expected_val: list[str]) -> Path:
    """The chosen shape candidate's encoder for this fold, checked to share the fold."""
    chosen = json.loads((shape_run / "selection.json").read_text(encoding="utf-8"))["chosen"]
    path = shape_run / f"cand{chosen}" / f"fold{fold}" / "model.pt"
    val = torch.load(path, map_location="cpu", weights_only=False)["val_cases"]
    if sorted(val) != sorted(expected_val):
        raise ValueError(f"shape fold {fold} validates on different airfoils; rerun with matching k and seed")
    return path


def run_flow_training(
    cfg: FlowTrainConfig,
    folds: list[int],
    refit_all: bool,
    shape_run: Path = SHAPE_RUN,
    data_root: Path = DATA_ROOT,
    cache_dir: Path = CACHE_DIR,
    run_name: str | None = None,
    log: Log = print,
) -> dict[str, dict[str, float]]:
    """Cache data, then train the requested folds and optionally the all-case refit."""
    selection = json.loads((shape_run / "selection.json").read_text(encoding="utf-8"))
    k = int(selection["k"])
    shape_seed = int(json.loads((shape_run / "final" / "config.json").read_text(encoding="utf-8"))["seed"])
    cases = splits.training_cases(data_root, cfg.split)
    build_training_cache(data_root, cases, cfg.split, cache_dir, log=log, panels=cfg.prior_panels)
    if cfg.nearest_wall_features:
        build_wall_fields_cache(cases, cache_dir, log=log, panels=cfg.prior_panels)
    if cfg.physics_weight > 0.0:
        physics.build_stencil_cache(data_root, cases, cfg.split, cache_dir, log=log)
    if cfg.force_weight > 0.0 or cfg.drag_projection:
        wall_forces.build_wall_force_cache(data_root, cases, cache_dir, log=log)

    out_dir = paths.RUNS_DIR / "flow" / (run_name or f"{cfg.split}-{time.strftime('%Y%m%d-%H%M%S')}")
    results: dict[str, dict[str, float]] = {}
    fold_pairs = splits.kfold(cases, k, shape_seed)
    for fold in folds:
        train_names, val_names = fold_pairs[fold]
        encoder = shape_fold_encoder(shape_run, fold, val_names)
        log(f"fold {fold}: {len(train_names)} train / {len(val_names)} val, encoder {encoder}")
        results[f"fold{fold}"] = train_flow(
            train_names, val_names, encoder, cfg, out_dir / f"fold{fold}", cache_dir, data_root, log=log
        )
    if refit_all:
        log(f"refit on all {len(cases)} training cases")
        results["final"] = train_flow(cases, None, shape_run / "final" / "model.pt", cfg, out_dir / "final", cache_dir, log=log)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "summary.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    return results


if __name__ == "__main__":
    summary = run_flow_training(FlowTrainConfig(split=SPLIT), FOLDS_TO_RUN, REFIT_ALL, run_name=RUN_NAME)
    for key, metrics in summary.items():
        print(key, json.dumps({k: round(v, 4) for k, v in metrics.items() if isinstance(v, float)}, indent=2))
