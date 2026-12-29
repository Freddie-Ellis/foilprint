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

from . import drag_gp, geometry, panel, paths, splits, wall_forces
from .flow_data import (
    FEATURE_NAMES,
    NEAREST_WALL_FEATURES,
    PRIOR_PANELS_PER_SIDE,
    CaseArrays,
    attach_wall_fields,
    smooth_prior_case,
    build_training_cache,
    build_wall_fields_cache,
    cache_path,
    load_case,
    mirror_case,
    panel_solution,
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
FOLDS_TO_RUN: list[int] = [0]  # folds to train here; k-fold sweeps run through flow_sweep (docs/hpc.md)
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


def load_flow_case(
    cache_dir: Path, name: str, nearest_wall: bool, panels: int = PRIOR_PANELS_PER_SIDE, smooth_prior: bool = False,
) -> CaseArrays:
    """A cached case (prior with ``panels`` per side), with its nearest-wall fields when the model uses them.

    ``smooth_prior`` applies ``smooth_prior_case``, which needs those fields.
    """
    case = load_case(cache_path(cache_dir, name, panels), name)
    if nearest_wall:
        attach_wall_fields(case, cache_dir, panels)
    return smooth_prior_case(case, panel_solution(name, panels)) if smooth_prior else case


PriorKind = Literal["wall_law", "panel"]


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
    # Fold 0, default budget: 93.6 -> 95.3 (history.md, section 17). Not ablated on the other folds.
    nearest_wall_features: bool = True
    # Panels per side of the prior's panel method; each count has its own caches (the first run at a new count
    # derives them from the PRIOR_PANELS_PER_SIDE ones). Fold 0: 150 -> 300 took 95.3 -> 95.9 (history.md, section 19).
    # Models saved before this setting used 150. TODO: try 600 (prior discretisation error against 1,200).
    prior_panels: int = 300
    # Interpolate the prior along the wall instead of reading it at the panels' singular edges
    # (``flow_data.smooth_prior_case``). Off in all submitted models. Fold 0,
    # default budget: 95.9 -> 96.5 (history.md, section 30). At 625 epochs: 97.4 -> 97.7.
    # Better on all five `full` folds: 96.19 against 95.53 with log drag (docs/history.md, section 30).
    smooth_prior: bool = False
    channel_weights: list[float] = Field(default_factory=lambda: [1.0, 1.0, 1.0, 0.1])  # TODO: tune nu_t weight
    # Wall-factor length [chord]. Measured on 3 cases: 5e-5 gives near-wall targets about the size of
    # far-field ones (p99 ~1 vs ~0.4-0.9); 2e-4 has p99 up to ~6, 1e-3 up to ~37. TODO: sweep on k-fold.
    wall_scale: float = 5e-5
    # Velocity base the network corrects: "wall_law" (law-of-the-wall prior) or "panel" (inviscid prior, as in
    # the first fold-0 runs). TODO: confirm "wall_law" on all folds (sweep).
    prior: PriorKind = "wall_law"
    lr: float = 1e-3  # TODO: tune
    weight_decay: float = 1e-4
    grad_clip: float = 1.0  # max gradient norm; stops the loss spike seen at peak learning rate
    # Drag projection (``drag_gp`` + ``wall_forces.project_drag``): fit a GP for each case's pressure drag on the
    # training airfoils, save it beside the model, and also score predictions whose wall Cp is moved to match it.
    # Fold 0: 87.7 -> 91.0 (Cd R^2 0.751 -> 0.981). Now mostly a safeguard (history.md, section 20).
    drag_projection: bool = True
    # Drag GP options, off in the submitted `full` model. On the `scarce` folds they took the GP's mean Cd_p R^2 from
    # 0.79 to 0.86, and the mean FluidsBench score from 88.99 to 90.17 (history.md, section 24).
    drag_gp_log: bool = False  # model log(Cd_p)
    drag_gp_suction_peak: bool = False  # add the panel method's suction peak to the GP's inputs
    # Inputs left out of the network, by name in FEATURE_NAMES (e.g. WALL_ONLY_FEATURES). Dropping the wall-only
    # inputs scored 81.3 vs 87.7 on fold 0 (one seed each), so none are dropped by default.
    drop_features: list[str] = Field(default_factory=list)
    # Also train on every training case flipped upside down (``mirror_case``), which gives the network negative angles
    # of attack. Needs a shape encoder trained with ``ShapeTrainConfig.mirror``. The drag GP uses the originals only.
    # An epoch has twice the steps. TODO: compare on the aoa_extrapolation hold-out (docs/aoa-extrapolation-plan.md).
    mirror: bool = False
    eval_every: int = 10
    seed: int = 0

    @classmethod
    def from_saved(cls, raw: dict[str, Any]) -> FlowTrainConfig:
        """The config a saved model was trained with (``model.pt``'s ``config``).

        Settings added since a model was trained take the value that reproduces it (``SAVED_DEFAULTS``), and
        retired settings (``RETIRED_SETTINGS``) are accepted only at the value that switched them off.
        """
        values = dict(raw)
        for key, off in RETIRED_SETTINGS.items():
            if key in values and values.pop(key) != off and off is not None:
                raise ValueError(f"model was trained with the retired setting {key}; it cannot be rebuilt")
        return cls(**{**SAVED_DEFAULTS, **values})


# Values that reproduce models saved before a setting existed: plain velocity output (no wall factor), the
# inviscid panel prior, no nearest-wall inputs, and 150 panels per side.
SAVED_DEFAULTS: dict[str, Any] = {"wall_scale": 0.0, "prior": "panel", "nearest_wall_features": False,
                                  "prior_panels": 150}
# Removed training terms and the value that turned each off (None: any value, as it only mattered when on). All
# scored worse on fold 0 (docs/history.md): the RANS residual loss (physics_*), the integrated pressure-force loss
# (force_weight) and per-case pressure weights (case_pressure_power).
RETIRED_SETTINGS: dict[str, float | None] = {
    "physics_weight": 0.0, "physics_pool_centres": None, "physics_centres_per_case": None,
    "force_weight": 0.0, "case_pressure_power": 0.0,
}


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
    return encode_with(model, state, names, cache_dir, device)


@torch.no_grad()
def encode_with(
    model: MultiTaskShapeAE, state: dict[str, Any], names: list[str], cache_dir: Path | None, device: torch.device,
    mirror: bool = False,
) -> np.ndarray:
    """``encode_shapes`` with an encoder already loaded by ``load_encoder``; ``cache_dir=None`` caches nothing.

    ``mirror`` encodes the airfoils flipped upside down.
    """
    cfg = ShapeTrainConfig(**state["config"])
    mean, std = (np.asarray(a, dtype=np.float32) for a in state["norm"]["shape"])
    if cache_dir is None:  # the outlines alone: the samples' other arrays are training targets
        outlines = np.stack([geometry.encoder_input(parse_case_name(n).naca, cfg.n_per_side) for n in names])
    else:
        outlines = shape_arrays(names, cfg.n_per_side, cache_dir)["shape"]
    if mirror:
        outlines = geometry.mirror_encoder_input(outlines)
    shape = (outlines - mean) / std
    return model.encode(torch.as_tensor(shape, device=device)).cpu().numpy()


def conditions(names: list[str], z: np.ndarray) -> np.ndarray:
    """Per-case condition vector [z, AoA (deg), log10 Re]."""
    cases = [parse_case_name(n) for n in names]
    extra = np.array([[c.aoa_deg, math.log10(c.reynolds)] for c in cases], dtype=np.float32)
    return np.hstack([z.astype(np.float32), extra])


def mirror_conditions(
    names: list[str], encoder_path: Path, cache_dir: Path | None, device: torch.device
) -> np.ndarray:
    """``conditions`` of the cases flipped upside down: the flipped outline's z, and minus the angle of attack."""
    model, state = load_encoder(encoder_path, device)
    if not state["config"].get("mirror", False):
        raise ValueError(f"{encoder_path} was not trained on mirrored airfoils (ShapeTrainConfig.mirror)")
    cond = conditions(names, encode_with(model, state, names, cache_dir, device, mirror=True))
    cond[:, -2] *= -1.0
    return cond


def drag_gp_inputs(cond: np.ndarray, sols: Iterable[panel.PanelSolution], cfg: FlowTrainConfig) -> np.ndarray:
    """The drag GP's inputs: the condition vectors, plus log(1 - lowest panel Cp) with ``drag_gp_suction_peak``.

    ``sols`` holds each case's panel solution, in the order of ``cond``; it is read only when needed.
    """
    if not cfg.drag_gp_suction_peak:
        return cond
    peak = np.array([[math.log1p(-float(sol.cp.min()))] for sol in sols])
    return np.hstack([cond, peak])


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


def wall_factor(sdf: np.ndarray, wall_scale: float) -> np.ndarray:
    """phi(d) = d / (d + wall_scale): 0 on the wall, -> 1 far from it.

    ``wall_scale = 0`` gives phi = 1 off the wall, i.e. plain velocity
    prediction (how models trained before the wall factor worked).
    """
    if wall_scale == 0.0:
        return (sdf > 0).astype(np.float32)
    return sdf / (sdf + wall_scale)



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
    """Raw (unnormalised) pool arrays: features, targets, wall mask, near-wall mask, wall-group counts.

    Each case is written straight into the final arrays: the submitted model's pool is 9.4 GB, so holding a second
    copy to stack would double the memory needed.
    """
    rng = np.random.default_rng(seed)
    pool: list[np.ndarray] = []
    n_wall: list[int] = []
    for i, (name, case) in enumerate(zip(names, cases, strict=True)):
        if case.name != name:
            raise ValueError(f"case order mismatch: {case.name} != {name}")
        *rows, nw = _pool_rows(case, n_points, wall_scale, prior, rng, columns, use_near_wall)
        if not pool:
            pool = [np.empty((len(names), *r.shape), dtype=r.dtype) for r in rows]
        for array, r in zip(pool, rows, strict=True):
            array[i] = r
        n_wall.append(nw)
    feats, targs, walls, nears = pool
    return feats, targs, walls, nears, np.asarray(n_wall)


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
    near: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Weighted MSE on normalised outputs.

    Wall and near-wall points get ``wall_weight``. Velocity is not learned on
    the wall: no-slip sets it to zero exactly, so those terms are masked out.
    """
    heavy = wall if near is None else wall | near
    point_w = torch.where(heavy, cfg.wall_weight, 1.0).unsqueeze(-1).expand_as(pred).clone()
    point_w[..., VELOCITY] = point_w[..., VELOCITY] * (~wall).unsqueeze(-1)
    se = (pred - target) ** 2 * point_w
    per_channel = se.sum(dim=(0, 1)) / point_w.sum(dim=(0, 1)).clamp_min(1e-12)
    weights = torch.as_tensor(cfg.channel_weights, device=pred.device)
    names = ("u", "v", "cp", "nut")
    return (per_channel * weights).sum(), {n: float(v) for n, v in zip(names, per_channel.detach())}


# ------------------------------------------------------- pressure forces


def pressure_forces(case: CaseArrays, weights: np.ndarray) -> np.ndarray:
    """A training case's CFD pressure drag and lift (Cd_p, Cl_p), from its wall Cp and ``wall_forces`` weights."""
    wall = np.flatnonzero(case.surface)
    if len(wall) != len(weights) or case.target is None:
        raise ValueError(f"{case.name}: {len(weights)} force weights for {len(wall)} wall nodes, or no targets")
    return weights.T @ case.target[wall, 2].astype(np.float64)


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


# Per-case columns written by ``benchmark_validation`` (the profile series stay out: they are long arrays).
PER_CASE_COLUMNS = (
    "case_id", "aoa_deg", "reynolds", "flow_domain_velocity_rel_l2", "flow_domain_pressure_rel_l2",
    "surface_pressure_rel_l2", "surface_wall_shear_rel_l2", "cd_pred", "cd_true", "cl_pred", "cl_true",
)


def write_per_case(path: Path, cases: list[dict[str, Any]]) -> None:
    """One row per validation case, to find the cases that cost the most score."""
    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(PER_CASE_COLUMNS))
        writer.writeheader()
        for c in cases:
            params = parse_case_name(c["case_id"])
            writer.writerow({**{k: c[k] for k in PER_CASE_COLUMNS if k in c},
                             "aoa_deg": params.aoa_deg, "reynolds": round(params.reynolds)})


def benchmark_validation(
    preds: dict[str, np.ndarray], dataset_root: Path, split: splits.SplitId, cache_dir: Path | None, log: Log = print,
    per_case_path: Path | None = None,
) -> dict[str, float]:
    """FluidsBench overall and component scores on validation (training) cases.

    ``preds`` maps case name -> (N, >=3) dimensionless prediction (u/U, v/U, Cp, ...). With ``per_case_path``,
    each case's own metrics are also written there as CSV.
    """
    from .benchmark_score import aggregate, component_breakdown, score_case

    cases = []
    for i, (name, pred) in enumerate(preds.items(), 1):
        u_inf = parse_case_name(name).u_inf
        cases.append(score_case(dataset_root, name, pred[:, VELOCITY] * u_inf, pred[:, 2] * 0.5 * u_inf**2,
                                split, cache_dir))
        if i % 40 == 0:
            log(f"    scored {i}/{len(preds)} cases")
    if per_case_path is not None:
        write_per_case(per_case_path, cases)
    values = aggregate(cases)
    return {**values, **component_breakdown(values)}


# -------------------------------------------------------------- training


def training_pool(
    train_names: list[str], cond_train: np.ndarray, cfg: FlowTrainConfig, columns: list[int], cache_dir: Path,
) -> tuple[Pool, FlowNorm, list[float]]:
    """The training point pool and the normalisation fitted on it, read in one pass over the training cases.

    Also returns each case's CFD pressure drag when the drag projection is on (the drag GP's targets).
    With ``cfg.mirror`` the flipped cases follow the originals, and ``cond_train`` holds both.
    """
    cdp_train: list[float] = []

    def cases() -> Iterable[CaseArrays]:
        for n in train_names:
            case = load_flow_case(cache_dir, n, cfg.nearest_wall_features, cfg.prior_panels, cfg.smooth_prior)
            if cfg.drag_projection:
                cdp_train.append(float(pressure_forces(case, wall_forces.load_weights(cache_dir, n))[0]))
            yield case
        if cfg.mirror:
            for n in train_names:
                yield mirror_case(load_flow_case(cache_dir, n, cfg.nearest_wall_features, cfg.prior_panels, cfg.smooth_prior))

    feats, targs, walls, nears, n_wall = build_pool(
        train_names * (2 if cfg.mirror else 1), cases(), cfg.pool_points, cfg.wall_scale, cfg.prior, cfg.seed, columns, cfg.near_wall,
    )
    norm = fit_flow_norm(feats, targs, cond_train, columns)
    for array, mean, std in ((feats, norm.feat_mean, norm.feat_std), (targs, norm.target_mean, norm.target_std)):
        array -= mean  # in place: no second copy of the pool
        array /= std
    pool = Pool(
        features=torch.as_tensor(feats),
        target=torch.as_tensor(targs),
        wall=torch.as_tensor(walls),
        n_wall=torch.as_tensor(n_wall),
        cond=torch.as_tensor((cond_train - norm.cond_mean) / norm.cond_std),
        near=torch.as_tensor(nears) if cfg.near_wall else None,
    )
    return pool, norm, cdp_train


def train_epoch(
    model: FiLMFlowNet, opt: torch.optim.Optimizer, sched: torch.optim.lr_scheduler.LRScheduler, pool: Pool,
    cfg: FlowTrainConfig, gen: torch.Generator, device: torch.device,
) -> float:
    """One pass over the training cases, ``cases_per_step`` at a time; returns the mean step loss."""
    model.train()
    perm = torch.randperm(pool.features.shape[0], generator=gen)
    losses: list[float] = []
    for i in range(0, len(perm), cfg.cases_per_step):
        idx = perm[i:i + cfg.cases_per_step]
        x, y, wall, near = sample_batch(pool, idx, cfg.points_per_case, cfg.wall_fraction, gen)
        pred = model(x.to(device), pool.cond[idx].to(device))
        loss, _ = flow_loss(pred, y.to(device), wall.to(device), cfg, near.to(device))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.grad_clip)
        opt.step()
        sched.step()
        losses.append(float(loss.detach()))
    return float(np.mean(losses))


# Training state saved every this many epochs (and at the last), so a job killed at its time limit resumes from the
# last save instead of epoch 1. 25 epochs took 17-26 min per task on Iridis (sweep full-sweep2, 16 cores).
CHECKPOINT_EVERY = 25
CHECKPOINT_FILE = "checkpoint.pt"


def save_checkpoint(path: Path, state: dict[str, Any]) -> None:
    """Write via a temporary file, so a kill mid-write leaves the previous checkpoint intact."""
    tmp = path.with_suffix(".tmp")
    torch.save(state, tmp)
    tmp.replace(path)


def load_checkpoint(path: Path, cfg: FlowTrainConfig, train_names: list[str]) -> dict[str, Any] | None:
    """The saved training state in ``path``, if any, after checking it is for this config and these cases."""
    if not path.exists():
        return None
    state: dict[str, Any] = torch.load(path, map_location="cpu", weights_only=False)
    if state["config"] != cfg.model_dump() or state["train_cases"] != train_names:
        raise ValueError(f"{path} is from a different config or case list; delete it to start again")
    return state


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
    checkpoint_every: int = CHECKPOINT_EVERY,
) -> dict[str, float]:
    """Train one flow model and save it; with ``val_names`` also evaluate on their full meshes.

    ``dataset_root`` enables the FluidsBench score of the validation cases at the end. Training resumes from
    ``out_dir/checkpoint.pt`` when one exists, and continues exactly as an uninterrupted run would.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    cond_train = conditions(train_names, encode_shapes(train_names, encoder_path, cache_dir, device))
    columns = feature_columns(cfg.drop_features, cfg.nearest_wall_features)
    cond_pool = cond_train
    if cfg.mirror:
        cond_pool = np.vstack([cond_train, mirror_conditions(train_names, encoder_path, cache_dir, device)])
    pool, norm, cdp_train = training_pool(train_names, cond_pool, cfg, columns, cache_dir)
    log(f"  pool ready: {len(cond_pool)} cases x {cfg.pool_points} points ({time.time() - t0:.0f} s)"
        + (f"; wall + near-wall points per case: median {int(np.median(pool.n_wall.numpy()))}" if cfg.near_wall else ""))

    val_cases: list[CaseArrays] = []
    cond_val = np.zeros((0, pool.cond.shape[1]), dtype=np.float32)
    prior_metrics: dict[str, float] = {}
    if val_names:
        val_cases = [load_flow_case(cache_dir, n, cfg.nearest_wall_features, cfg.prior_panels, cfg.smooth_prior) for n in val_names]
        cond_val = conditions(val_names, encode_shapes(val_names, encoder_path, cache_dir, device))
        prior_metrics = mean_metrics([field_metrics(prior_prediction(c, cfg.prior), c) for c in val_cases], "prior_")
        log(f"  {cfg.prior} prior alone: " + ", ".join(f"{k} {v:.4f}" for k, v in prior_metrics.items()))

    def gp_inputs(names: list[str], cond: np.ndarray) -> np.ndarray:
        return drag_gp_inputs(cond, (panel_solution(n, cfg.prior_panels) for n in names), cfg)

    def predict_validation() -> dict[str, np.ndarray]:
        return {c.name: predict_case(model, c, cond_val[j], norm, cfg.wall_scale, cfg.prior, device, columns=columns)
                for j, c in enumerate(val_cases)}

    model = FiLMFlowNet(len(columns), pool.cond.shape[1], N_OUT, cfg.width, cfg.depth, cfg.cond_hidden).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(len(cond_pool) / cfg.cases_per_step)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch)
    gen = torch.Generator().manual_seed(cfg.seed)
    log(f"  model: {sum(p.numel() for p in model.parameters()):,} parameters")

    checkpoint_path = out_dir / CHECKPOINT_FILE
    rows: list[dict[str, float]] = []
    start_epoch, elapsed_before = 1, 0.0
    saved = load_checkpoint(checkpoint_path, cfg, train_names)
    if saved is not None:
        model.load_state_dict(saved["model"])
        opt.load_state_dict(saved["optimizer"])
        sched.load_state_dict(saved["scheduler"])
        gen.set_state(saved["generator"])
        rows, start_epoch, elapsed_before = saved["log_rows"], saved["epoch"] + 1, saved["elapsed_s"]
        log(f"  resumed from {checkpoint_path.name} at epoch {saved['epoch']}")
    t_start = time.time()

    def elapsed() -> float:
        """Seconds since this run first started, across resumes."""
        return elapsed_before + time.time() - t_start

    def write_log() -> None:
        if rows:
            with open(out_dir / "log.csv", "w", newline="", encoding="utf-8") as log_file:
                writer = csv.DictWriter(log_file, fieldnames=list(rows[0]))
                writer.writeheader()
                writer.writerows(rows)

    write_log()
    for epoch in range(start_epoch, cfg.epochs + 1):
        train_loss = train_epoch(model, opt, sched, pool, cfg, gen, device)
        if epoch % cfg.eval_every == 0 or epoch == cfg.epochs:
            row: dict[str, float] = {"epoch": epoch, "time_s": round(elapsed(), 1), "train_loss": train_loss}
            if val_cases:
                preds = predict_validation()
                row.update(mean_metrics([field_metrics(preds[c.name], c) for c in val_cases], "val_"))
            rows.append(row)
            write_log()
            log("  " + "  ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in row.items()))
        if epoch % checkpoint_every == 0 or epoch == cfg.epochs:
            save_checkpoint(checkpoint_path, {
                "model": model.state_dict(), "optimizer": opt.state_dict(), "scheduler": sched.state_dict(),
                "generator": gen.get_state(), "epoch": epoch, "elapsed_s": elapsed(), "log_rows": rows,
                "config": cfg.model_dump(), "train_cases": train_names,
            })
            log(f"  checkpoint at epoch {epoch}/{cfg.epochs}, {elapsed():.0f} s")
    final: dict[str, float] = dict(rows[-1]) if rows else {}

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
        gp = drag_gp.fit_drag_gp(gp_inputs(train_names, cond_train), np.asarray(cdp_train), log_target=cfg.drag_gp_log)
        gp.save(out_dir / "drag_gp.npz")
        log(f"  drag GP fitted on {len(cdp_train)} training cases (noise std {gp.noise_std:.2e})")
        if val_cases:
            true = np.array([pressure_forces(c, wall_forces.load_weights(cache_dir, c.name))[0] for c in val_cases])
            pred = gp.predict(gp_inputs(val_names or [], cond_val))
            final["val_gp_cdp_r2"] = float(1 - ((pred - true) ** 2).sum() / ((true - true.mean()) ** 2).sum())
            final["val_gp_cdp_rmse"] = float(np.sqrt(((pred - true) ** 2).mean()))
            log(f"  drag GP on validation: Cd_p R2 {final['val_gp_cdp_r2']:.3f}, rms {final['val_gp_cdp_rmse']:.2e}")
    if val_cases and dataset_root is not None:
        log("  FluidsBench score on the validation cases...")
        preds = predict_validation()
        bench = benchmark_validation(preds, dataset_root, cfg.split, cache_dir, log, out_dir / "val_cases.csv")
        final.update({f"bench_{k}": v for k, v in bench.items()})
        log(f"  FluidsBench overall score (validation): {bench['overall_score']:.1f}")
        if gp is not None:
            gp_val = gp_inputs(val_names or [], cond_val)
            projected = {c.name: drag_projected(preds[c.name], c, wall_forces.load_weights(cache_dir, c.name),
                                                float(gp.predict(gp_val[j:j + 1])[0]))
                         for j, c in enumerate(val_cases)}
            bench_p = benchmark_validation(projected, dataset_root, cfg.split, cache_dir, log,
                                           out_dir / "val_cases_proj.csv")
            final.update({f"bench_proj_{k}": v for k, v in bench_p.items()})
            log(f"  FluidsBench overall score with drag projection (validation): {bench_p['overall_score']:.1f}")
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    checkpoint_path.unlink(missing_ok=True)  # metrics.json now marks the run finished
    log(f"  done in {elapsed():.0f} s")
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
    shape_cfg = ShapeTrainConfig.model_validate_json((shape_run / "final" / "config.json").read_text(encoding="utf-8"))
    cases = splits.training_cases(data_root, cfg.split)
    build_training_cache(data_root, cases, cfg.split, cache_dir, log=log, panels=cfg.prior_panels)
    if cfg.nearest_wall_features:
        build_wall_fields_cache(cases, cache_dir, log=log, panels=cfg.prior_panels)
    if cfg.drag_projection:
        wall_forces.build_wall_force_cache(data_root, cases, cache_dir, log=log)

    out_dir = paths.RUNS_DIR / "flow" / (run_name or f"{cfg.split}-{time.strftime('%Y%m%d-%H%M%S')}")
    results: dict[str, dict[str, float]] = {}
    fold_pairs = splits.validation_folds(cases, k, shape_cfg.seed, shape_cfg.fold_scheme)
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
