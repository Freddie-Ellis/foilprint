"""Train the multi-task shape autoencoder with k-fold model selection.

Edit the settings block below, then run:

    python -m foilprint.train_shape

1. Each candidate setting (e.g. epochs, weight decay) is scored by k-fold
   cross-validation over the split's official training cases: every airfoil
   is validated on once and trained on k - 1 times.
2. The candidate with the lowest mean validation loss is refit on *all* the
   training cases; that final model is the one to use downstream.

Test cases are never read (``splits.training_cases`` guards this). Each
AirfRANS case has its own airfoil, so validation airfoils are shapes the
fold's model has never seen.
"""

from __future__ import annotations

import csv
import json
import math
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field

from . import geometry, paths, splits
from .cfd_loads import cfd_loads
from .models.autoencoder import DEFAULT_WEIGHTS, MultiTaskShapeAE, multitask_loss
from .naming import NACA_SCALE, NACA_SLOTS, parse_case_name
from .shape_targets import PANEL_ALPHAS_DEG, SAMPLE_VERSION, shape_sample

# ------------------------------------------------------------ settings
SPLIT: splits.SplitId = "full"
DATA_ROOT: Path = paths.DATASET_ROOT
CACHE_DIR: Path = paths.CACHE_DIR
RUN_NAME: str | None = None  # None -> runs/shape_ae/<split>-<time>
K_FOLDS: int = 5
USE_LOADS: bool = True  # False skips the CFD loads head (and reading 800 simulations)
WEIGHT_OVERRIDES: dict[str, float] = {}  # e.g. {"panel": 0.0} for an ablation
# Settings to compare; each is a set of ShapeTrainConfig overrides.
# TODO: widen once the first sweep shows where the optimum is.
CANDIDATES: list[dict[str, Any]] = [
    {"epochs": 400, "weight_decay": 1e-4},
    {"epochs": 400, "weight_decay": 1e-2},
    {"epochs": 800, "weight_decay": 1e-4},
    {"epochs": 800, "weight_decay": 1e-2},
]
# ---------------------------------------------------------------------

Arrays = dict[str, np.ndarray]
Tensors = dict[str, torch.Tensor]
Norm = dict[str, tuple[np.ndarray, np.ndarray]]
Loads = dict[str, tuple[float, float]]
Log = Callable[[str], None]


class ShapeTrainConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")  # a misspelt setting is an error, not silently ignored

    split: splits.SplitId = "full"
    latent: int = 16  # TODO: sweep 8/16/32; NACA shapes have 3-4 true parameters
    hidden: int = 256  # TODO: sweep with latent
    n_per_side: int = 64  # outline points per surface fed to the encoder
    epochs: int = 400  # 5-fold CV: 400 beat 800 (val loss 0.025 vs 0.050). TODO: try 200-300
    batch: int = 64
    lr: float = 1e-3  # TODO: tune
    weight_decay: float = 1e-2  # 5-fold CV: 1e-4 and 1e-2 were indistinguishable
    seed: int = 0
    fold_scheme: splits.FoldScheme = "random"
    # Also train on every training airfoil flipped upside down (``mirror_arrays``), for flow models trained with
    # ``FlowTrainConfig.mirror``. Validation airfoils are never flipped.
    mirror: bool = False
    use_loads: bool = True
    eval_every: int = 10
    weights: dict[str, float] = Field(default_factory=lambda: dict(DEFAULT_WEIGHTS))


class CandidateResult(BaseModel):
    overrides: dict[str, Any]
    fold_metrics: list[dict[str, float]]
    mean: dict[str, float]
    std: dict[str, float]


# ---------------------------------------------------------------- data


def shape_arrays(names: list[str], n_per_side: int, cache_dir: Path | None = None) -> Arrays:
    """Geometry-only samples for each case, cached by case name."""
    cache: dict[str, Arrays] = {}
    path = cache_dir / f"shape_samples_v{SAMPLE_VERSION}_n{n_per_side}.npz" if cache_dir else None
    if path is not None and path.exists():
        with np.load(path) as f:
            stored = [str(n) for n in f["names"]]
            cache = {n: {k: f[k][i] for k in f.files if k != "names"} for i, n in enumerate(stored)}
    missing = [n for n in names if n not in cache]
    for n in missing:
        cache[n] = shape_sample(parse_case_name(n).naca, n_per_side)
    keys = list(next(iter(cache.values())).keys())
    if path is not None and missing:
        path.parent.mkdir(parents=True, exist_ok=True)
        all_names = sorted(cache)
        np.savez(path, names=np.array(all_names), **{k: np.stack([cache[n][k] for n in all_names]) for k in keys})
    return {k: np.stack([cache[n][k] for n in names]) for k in keys}


def condition_arrays(names: list[str]) -> np.ndarray:
    """(AoA in degrees, log10 Re) per case, for the loads head."""
    cases = [parse_case_name(n) for n in names]
    return np.array([[c.aoa_deg, math.log10(c.reynolds)] for c in cases], dtype=np.float32)


def loads_arrays(names: list[str], loads: Loads | None) -> tuple[np.ndarray, np.ndarray]:
    """(Cl, Cd) targets and a mask that is 0 where no CFD loads are known."""
    values = np.zeros((len(names), 2), dtype=np.float32)
    mask = np.zeros_like(values)
    for i, n in enumerate(names):
        if loads is not None and n in loads:
            values[i] = loads[n]
            mask[i] = 1.0
    return values, mask


def build_arrays(names: list[str], cfg: ShapeTrainConfig, loads: Loads | None, cache_dir: Path | None) -> Arrays:
    arrays = shape_arrays(names, cfg.n_per_side, cache_dir)
    arrays["cond"] = condition_arrays(names)
    arrays["loads"], arrays["loads_mask"] = loads_arrays(names, loads if cfg.use_loads else None)
    return arrays


def mirror_arrays(arrays: Arrays) -> Arrays:
    """The same samples flipped upside down (y -> -y), which negates the angle of attack and the lift.

    The inviscid lift at angle a is exactly A sin(a) + B cos(a), so the flipped curve -Cl(-a) follows from a fit
    to the original one. NACA parameters are masked out, as they have no negative camber.
    """
    a = np.radians(PANEL_ALPHAS_DEG)
    coef, *_ = np.linalg.lstsq(np.column_stack([np.sin(a), np.cos(a)]), arrays["panel_cl"].T, rcond=None)
    out = dict(arrays)
    out["shape"] = geometry.mirror_encoder_input(arrays["shape"])
    out["panel_cl"] = (np.column_stack([np.sin(a), -np.cos(a)]) @ coef).T.astype(np.float32)
    out["naca_mask"] = np.zeros_like(arrays["naca_mask"])
    out["cond"] = arrays["cond"] * np.array([-1.0, 1.0], dtype=np.float32)
    out["loads"] = arrays["loads"] * np.array([-1.0, 1.0], dtype=np.float32)
    return out


# ---------------------------------------------------------- normalisation


def fit_norm(train: Arrays) -> Norm:
    """Statistics from the airfoils being trained on only.

    The outline uses a per-coordinate mean but one shared scale, so the
    near-constant x positions are not blown up and the reconstruction error
    stays in chord units times a constant.
    """
    shape = train["shape"]
    shape_mean = shape.mean(0)
    norm: Norm = {
        "shape": (shape_mean, np.full(shape.shape[1], (shape - shape_mean).std())),
        "panel_cl": (train["panel_cl"].mean(0), train["panel_cl"].std(0) + 1e-6),
        "cond": (train["cond"].mean(0), train["cond"].std(0) + 1e-6),
    }
    known = train["loads_mask"][:, 0] > 0
    if known.any():
        norm["loads"] = (train["loads"][known].mean(0), train["loads"][known].std(0) + 1e-6)
    else:
        norm["loads"] = (np.zeros(2), np.ones(2))
    return {k: (m.astype(np.float32), s.astype(np.float32)) for k, (m, s) in norm.items()}


def to_tensors(arrays: Arrays, norm: Norm, device: torch.device) -> Tensors:
    out: Tensors = {}
    for k, v in arrays.items():
        if k in norm:
            mean, std = norm[k]
            v = (v - mean) / std
        out[k] = torch.as_tensor(np.asarray(v, dtype=np.float32), device=device)
    return out


# ------------------------------------------------------------- metrics


@torch.no_grad()
def evaluate(model: MultiTaskShapeAE, data: Tensors, norm: Norm, cfg: ShapeTrainConfig) -> dict[str, float]:
    """Loss plus errors in physical units on one set of airfoils."""
    model.eval()
    out = model(data["shape"], cond=data["cond"])
    loss, parts = multitask_loss(out, data, cfg.weights)
    metrics: dict[str, float] = {"loss": float(loss), **{f"loss_{k}": v for k, v in parts.items()}}
    device = data["shape"].device

    shape_scale = float(norm["shape"][1][0])
    metrics["recon_rmse_chord"] = float(((out["recon"] - data["shape"]) ** 2).mean().sqrt()) * shape_scale

    mask = data["naca_mask"]
    scale = torch.tensor([NACA_SCALE[k] for k in NACA_SLOTS], device=device)
    abs_err = (out["naca"] - data["naca"]).abs() * scale
    for j, slot in enumerate(NACA_SLOTS):
        if mask[:, j].sum() > 0:
            metrics[f"naca_mae_{slot}"] = float((abs_err[:, j] * mask[:, j]).sum() / mask[:, j].sum())
    metrics["series_acc"] = float(((out["series_logit"] > 0).float() == data["series"]).float().mean())
    five_digit = data["series"] > 0
    if bool(five_digit.any()):
        hits = ((out["reflex_logit"] > 0).float() == data["reflex"])[five_digit]
        metrics["reflex_acc"] = float(hits.float().mean())

    panel_std = torch.as_tensor(norm["panel_cl"][1], device=device)
    metrics["panel_cl_rmse"] = float((((out["panel_cl"] - data["panel_cl"]) * panel_std) ** 2).mean().sqrt())

    known = data["loads_mask"][:, 0] > 0
    if bool(known.any()):
        loads_std = torch.as_tensor(norm["loads"][1], device=device)
        err = (out["loads"][known] - data["loads"][known]) * loads_std
        metrics["cfd_cl_rmse"] = float((err[:, 0] ** 2).mean().sqrt())
        metrics["cfd_cd_rmse"] = float((err[:, 1] ** 2).mean().sqrt())
    return metrics


def linear_probe_r2(z_train: np.ndarray, y_train: np.ndarray, z_val: np.ndarray, y_val: np.ndarray) -> float:
    """R^2 on validation airfoils of a least-squares linear map z -> y.

    High values mean the latent encodes that property in a simple, readable way.
    """
    a = np.hstack([z_train, np.ones((len(z_train), 1))])
    coef, *_ = np.linalg.lstsq(a, y_train, rcond=None)
    pred = np.hstack([z_val, np.ones((len(z_val), 1))]) @ coef
    ss_res = float(((y_val - pred) ** 2).sum())
    ss_tot = float(((y_val - y_val.mean()) ** 2).sum())
    return 1.0 - ss_res / ss_tot if ss_tot > 0 else float("nan")


def shape_properties(names: list[str], panel_cl: np.ndarray) -> dict[str, np.ndarray]:
    """Thickness, inviscid Cl at 0 deg and inviscid lift slope per airfoil."""
    i0 = int(np.argmin(np.abs(PANEL_ALPHAS_DEG)))
    span = float(np.radians(PANEL_ALPHAS_DEG[-1] - PANEL_ALPHAS_DEG[0]))
    return {
        "thickness": np.array([parse_case_name(n).thickness for n in names]),
        "panel_cl0": panel_cl[:, i0],
        "panel_lift_slope": (panel_cl[:, -1] - panel_cl[:, 0]) / span,
    }


@torch.no_grad()
def latent_probes(
    model: MultiTaskShapeAE,
    train_t: Tensors,
    val_t: Tensors,
    train_np: Arrays,
    val_np: Arrays,
    train_names: list[str],
    val_names: list[str],
) -> dict[str, float]:
    """How linearly z encodes thickness, inviscid Cl(0) and lift slope."""
    model.eval()
    z_tr = model.encode(train_t["shape"]).cpu().numpy()
    z_va = model.encode(val_t["shape"]).cpu().numpy()
    p_tr = shape_properties(train_names, train_np["panel_cl"])
    p_va = shape_properties(val_names, val_np["panel_cl"])
    return {f"probe_r2_{k}": linear_probe_r2(z_tr, p_tr[k], z_va, p_va[k]) for k in p_tr}


# ------------------------------------------------------------ training


def train(
    train_names: list[str],
    val_names: list[str] | None,
    cfg: ShapeTrainConfig,
    out_dir: Path,
    loads: Loads | None = None,
    cache_dir: Path | None = None,
    device: torch.device | None = None,
    log: Log = print,
) -> dict[str, float]:
    """Train for ``cfg.epochs`` and save the final model to ``out_dir/model.pt``.

    There is no early stopping: the number of epochs is a setting chosen by
    k-fold CV, so the refit on all cases can use the same schedule. With
    ``val_names`` the returned metrics are the final-epoch validation metrics
    (plus latent probes); without, they are the final training metrics.
    """
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(cfg.seed)
    np.random.seed(cfg.seed)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_np = build_arrays(train_names, cfg, loads, cache_dir)
    if cfg.mirror:  # the originals stay first (``latent_probes`` uses only those)
        flipped = mirror_arrays(train_np)
        train_np = {k: np.concatenate([v, flipped[k]]) for k, v in train_np.items()}
    n_train = len(train_np["shape"])
    norm = fit_norm(train_np)
    train_t = to_tensors(train_np, norm, device)
    val_np = build_arrays(val_names, cfg, loads, cache_dir) if val_names else None
    val_t = to_tensors(val_np, norm, device) if val_np is not None else None

    model = MultiTaskShapeAE(
        n_in=train_np["shape"].shape[1], latent=cfg.latent, hidden=cfg.hidden, n_alphas=len(PANEL_ALPHAS_DEG)
    ).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    steps_per_epoch = math.ceil(n_train / cfg.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=cfg.lr, total_steps=cfg.epochs * steps_per_epoch)

    t0 = time.time()
    final: dict[str, float] = {}
    with open(out_dir / "log.csv", "w", newline="", encoding="utf-8") as log_file:
        writer: csv.DictWriter[str] | None = None
        for epoch in range(1, cfg.epochs + 1):
            model.train()
            perm = torch.randperm(n_train, device=device)
            for i in range(0, len(perm), cfg.batch):
                idx = perm[i:i + cfg.batch]
                batch = {k: v[idx] for k, v in train_t.items()}
                loss, _ = multitask_loss(model(batch["shape"], cond=batch["cond"]), batch, cfg.weights)
                opt.zero_grad(set_to_none=True)
                loss.backward()
                opt.step()
                sched.step()

            if epoch % cfg.eval_every and epoch != cfg.epochs:
                continue
            tr = evaluate(model, train_t, norm, cfg)
            row: dict[str, float] = {"epoch": epoch, "time_s": round(time.time() - t0, 1), "train_loss": tr["loss"]}
            final = tr
            if val_t is not None:
                va = evaluate(model, val_t, norm, cfg)
                row.update({f"val_{k}": v for k, v in va.items()})
                final = va
            if writer is None:
                writer = csv.DictWriter(log_file, fieldnames=list(row))
                writer.writeheader()
            writer.writerow(row)
            log_file.flush()

    if val_t is not None and val_np is not None and val_names:
        n = len(train_names)
        final.update(latent_probes(model, {k: v[:n] for k, v in train_t.items()}, val_t,
                                   {k: v[:n] for k, v in train_np.items()}, val_np, train_names, val_names))
    torch.save(_checkpoint(model, cfg, norm, train_names, val_names or [], final), out_dir / "model.pt")
    (out_dir / "metrics.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    log(f"  {out_dir.name}: {cfg.epochs} epochs in {time.time() - t0:.0f} s, final loss {final['loss']:.4f}")
    return final


def _checkpoint(
    model: MultiTaskShapeAE,
    cfg: ShapeTrainConfig,
    norm: Norm,
    train_names: list[str],
    val_names: list[str],
    metrics: dict[str, float],
) -> dict[str, Any]:
    return {
        "model": model.state_dict(),
        "config": cfg.model_dump(),
        "norm": {k: (m.tolist(), s.tolist()) for k, (m, s) in norm.items()},
        "train_cases": list(train_names),
        "val_cases": list(val_names),
        "metrics": metrics,
    }


# ------------------------------------------------------- model selection


def cross_validate(
    cases: list[str],
    cfg: ShapeTrainConfig,
    k: int,
    out_dir: Path,
    loads: Loads | None = None,
    cache_dir: Path | None = None,
    device: torch.device | None = None,
    log: Log = print,
) -> tuple[list[dict[str, float]], dict[str, float], dict[str, float]]:
    """Train on each of the k folds; return per-fold metrics, their mean and std."""
    folds = splits.validation_folds(cases, k, cfg.seed, cfg.fold_scheme)
    fold_metrics = [
        train(tr, va, cfg, out_dir / f"fold{i}", loads, cache_dir, device, log) for i, (tr, va) in enumerate(folds)
    ]
    keys = sorted(set.intersection(*(set(m) for m in fold_metrics)))
    mean = {key: float(np.mean([m[key] for m in fold_metrics])) for key in keys}
    std = {key: float(np.std([m[key] for m in fold_metrics])) for key in keys}
    return fold_metrics, mean, std


def select_and_refit(
    cases: list[str],
    base: ShapeTrainConfig,
    candidates: list[dict[str, Any]],
    k: int,
    out_dir: Path,
    loads: Loads | None = None,
    cache_dir: Path | None = None,
    device: torch.device | None = None,
    log: Log = print,
) -> tuple[ShapeTrainConfig, list[CandidateResult]]:
    """Score every candidate by k-fold CV, then refit the best on all ``cases``.

    Writes ``selection.json`` (all candidates' CV results) and ``final/`` (the
    refit model) under ``out_dir``. Returns the chosen config and the results.
    """
    results: list[CandidateResult] = []
    for i, overrides in enumerate(candidates):
        cfg = base.model_copy(update=overrides)
        log(f"candidate {i}: {overrides}")
        folds, mean, std = cross_validate(cases, cfg, k, out_dir / f"cand{i}", loads, cache_dir, device, log)
        results.append(CandidateResult(overrides=overrides, fold_metrics=folds, mean=mean, std=std))
        log(f"candidate {i}: mean val loss {mean['loss']:.4f} +- {std['loss']:.4f}")

    best_i = int(np.argmin([r.mean["loss"] for r in results]))
    chosen = base.model_copy(update=candidates[best_i])
    summary = {"chosen": best_i, "k": k, "candidates": [r.model_dump() for r in results]}
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    log(f"chosen candidate {best_i}: {candidates[best_i]}; refitting on all {len(cases)} airfoils")
    train(cases, None, chosen, out_dir / "final", loads, cache_dir, device, log)
    return chosen, results


# ------------------------------------------------------------------ run


def run_shape_training(
    base: ShapeTrainConfig,
    candidates: list[dict[str, Any]],
    k: int = K_FOLDS,
    data_root: Path = DATA_ROOT,
    cache_dir: Path = CACHE_DIR,
    run_name: str | None = None,
    log: Log = print,
) -> tuple[ShapeTrainConfig, list[CandidateResult]]:
    """Load the split's training cases (and CFD loads), select by k-fold, refit."""
    cases = splits.training_cases(data_root, base.split)
    loads = None
    if base.use_loads:
        loads = cfd_loads(data_root, cases, base.split, cache_dir / f"cfd_loads_{base.split}.json", log)
    out_dir = paths.RUNS_DIR / "shape_ae" / (run_name or f"{base.split}-{time.strftime('%Y%m%d-%H%M%S')}")
    log(f"{base.split}: {len(cases)} training airfoils, {k}-fold CV over {len(candidates)} candidates -> {out_dir}")
    return select_and_refit(cases, base, candidates, k, out_dir, loads, cache_dir, log=log)


def print_summary(results: list[CandidateResult], keys: tuple[str, ...]) -> None:
    """One row per candidate: mean +- std over folds for each metric."""
    print("candidate".ljust(44) + "".join(k[:24].rjust(26) for k in keys))
    for r in results:
        cells = "".join(f"{r.mean[k]:.4g} +- {r.std[k]:.2g}".rjust(26) if k in r.mean else "-".rjust(26) for k in keys)
        print(json.dumps(r.overrides).ljust(44) + cells)


if __name__ == "__main__":
    base_settings = ShapeTrainConfig(
        split=SPLIT, use_loads=USE_LOADS, weights={**DEFAULT_WEIGHTS, **WEIGHT_OVERRIDES}
    )
    chosen_cfg, all_results = run_shape_training(base_settings, CANDIDATES, run_name=RUN_NAME)
    print_summary(all_results, ("loss", "recon_rmse_chord", "reflex_acc", "cfd_cl_rmse", "probe_r2_thickness"))
    print("chosen:", chosen_cfg.model_dump_json())
