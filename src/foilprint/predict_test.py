"""Predict the official FluidsBench test cases with the refit model, for the submission.

Edit the settings block below, then run:

    python -m foilprint.predict_test

Writes ``predictions/<case_id>.npz`` (``velocity`` m/s, ``pressure`` kinematic
m^2/s^2, ``internal_points``, ``airfoil_points``, native point order) for every
case of the split in its official order, plus ``inference_timing.json`` and
``checkpoints.json`` for the package config. The FluidsBench evaluator
(``scripts/airfrans.py validate-entry`` / ``evaluate-entry``, Linux) reads the
predictions folder.

Test cases are read through ``flow_data.case_from_meshes(with_targets=False)``:
mesh points, wall distance and airfoil normals only, never a flow field.
Nothing here is scored or fed back: the official evaluator scores the
predictions once.

Set ``CHECK_MODEL_DIR`` to a fold model to run the identical pipeline on that
fold's validation (training) cases instead, and score them with
``benchmark_score``. Its overall score should match the fold's
``metrics.json``; this checks the pipeline without touching test cases.

Timing follows FluidsBench's ``fluidsbench-complete-case-v1`` protocol
(METHODOLOGY.md): models are loaded and warmed up first; each case's timer
starts once its meshes are read into memory and stops when its predictions are
back in host memory, so it covers the panel prior, nearest-wall fields, shape
encoding, the flow network, the drag projection and denormalising. Mesh reads
and file writes are outside it and recorded separately.
"""

from __future__ import annotations

import hashlib
import json
import os
import platform
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import drag_gp, paths, splits
from .flow_data import case_from_meshes, case_wall_fields, panel_solution, read_meshes, smooth_prior_case
from .flow_sweep import SHAPE_ENCODER_FILE
from .models.autoencoder import MultiTaskShapeAE
from .models.flow import FiLMFlowNet
from .naming import parse_case_name
from .train_flow import (
    N_OUT,
    VELOCITY,
    FlowNorm,
    FlowTrainConfig,
    benchmark_validation,
    conditions,
    drag_gp_inputs,
    drag_projected,
    encode_with,
    load_encoder,
    model_columns,
    predict_case,
)
from .wall_forces import wall_force_weights_from_meshes

# ------------------------------------------------------------ settings
ENTRY: str = "scarce_v2"  # the entry to predict, one of FINAL_MODELS; ``submission`` reads this too
# Per entry: the sweep whose selection.json names the final candidate, and the final model's folder in it. "final-gpu"
# is final_training's model; "final-gpu-drag" is the same networks with refit_drag's GP. The split is the model's own.
FINAL_MODELS: dict[str, tuple[str, str]] = {
    "full": ("full-sweep2", "final-gpu"), "full_v2": ("full-sweep3", "final-gpu"),
    "scarce": ("scarce-sweep1", "final-gpu-drag"), "scarce_v2": ("scarce-sweep2", "final-gpu"),
    "aoa_extrapolation": ("aoa-final1", "final-gpu")}
SWEEP_RUN, REFIT_FOLDER = FINAL_MODELS[ENTRY]
SWEEP_DIR: Path = paths.RUNS_DIR / "flow" / SWEEP_RUN
DATA_ROOT: Path = paths.DATASET_ROOT
OUT_DIR: Path = paths.RUNS_DIR / "submission" / SWEEP_RUN
# Timed repetitions over the whole split; the protocol reports the lower median. Predictions are written once.
REPEATS: int = 1
WARMUP_CASES: int = 1  # predicted before timing starts, then again inside the timed campaign
DEVICE: str = "cuda" if torch.cuda.is_available() else "cpu"
# A fold model (e.g. runs/flow/full-fold0-panels300/fold0) to check the pipeline on its validation cases instead.
CHECK_MODEL_DIR: Path | None = None
# ---------------------------------------------------------------------

PREDICTION_ARRAYS: tuple[str, ...] = ("velocity", "pressure", "internal_points", "airfoil_points")


@dataclass
class Predictor:
    """Everything a case's prediction needs, loaded once outside the timed region."""

    cfg: FlowTrainConfig
    model: FiLMFlowNet
    norm: FlowNorm
    columns: list[int]
    encoder: MultiTaskShapeAE
    encoder_state: dict[str, Any]
    gp: drag_gp.DragGP | None
    device: torch.device
    files: dict[str, Path]  # checkpoint id -> loaded file, for digests


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def refit_dir(sweep_dir: Path, refit_folder: str = REFIT_FOLDER) -> tuple[Path, bool]:
    """The refit model folder of the sweep's chosen candidate, and whether to apply the drag projection.

    The projection is applied when the candidate's mean validation score with it is at least the score without
    (both in ``selection.json``); the choice uses validation folds only. For ``aoa_extrapolation`` those are the scores
    of the hold-out run named in its ``selection.json``.
    """
    selection = json.loads((sweep_dir / "selection.json").read_text(encoding="utf-8"))
    chosen = selection["chosen"]
    if chosen is None:
        raise RuntimeError(f"{sweep_dir}: no candidate chosen; run the sweep's collect step")
    row = next(r for r in selection["candidates"] if r["name"] == chosen)
    with_proj = "bench_proj_overall_score" in row and (
        row["bench_proj_overall_score"]["mean"] >= row["bench_overall_score"]["mean"])
    return sweep_dir / refit_folder / chosen, with_proj


def load_predictor(model_dir: Path, use_projection: bool, device: torch.device, refit: bool) -> Predictor:
    """Load a flow model, its shape encoder and (with ``use_projection``) its drag GP.

    A refit (``refit=True``) must have no validation cases and its own copy of the encoder, checked against the
    digest the sweep's refit recorded; a fold model (pipeline check) uses the encoder path it recorded.
    """
    state: dict[str, Any] = torch.load(model_dir / "model.pt", map_location=device, weights_only=False)
    cfg = FlowTrainConfig.from_saved(state["config"])
    if refit:
        if state["val_cases"]:
            raise ValueError(f"{model_dir} has validation cases: not an all-case refit")
        encoder_path = model_dir / SHAPE_ENCODER_FILE
        recorded = json.loads((model_dir / "shape_encoder.json").read_text(encoding="utf-8"))["sha256"]
        if sha256(encoder_path) != recorded:
            raise ValueError(f"{encoder_path} does not match the digest the refit recorded")
    else:
        encoder_path = Path(state["encoder"])
    if set(state["train_cases"]) & splits.test_ids(cfg.split):
        raise splits.LeakageError(f"{model_dir} was trained on {cfg.split} test cases")

    norm = FlowNorm.from_dict(state["norm"])
    model = FiLMFlowNet(len(norm.feat_mean), len(norm.cond_mean), N_OUT, cfg.width, cfg.depth, cfg.cond_hidden)
    model.load_state_dict(state["model"])
    model.to(device).eval()
    encoder, encoder_state = load_encoder(encoder_path, device)
    files = {"flow_model": model_dir / "model.pt", "shape_encoder": encoder_path}
    gp = None
    if use_projection:
        files["drag_gp"] = model_dir / "drag_gp.npz"
        gp = drag_gp.DragGP.load(files["drag_gp"])
    return Predictor(cfg, model, norm, model_columns(cfg, norm), encoder, encoder_state, gp, device, files)


def predict_meshes(p: Predictor, name: str, mesh: Any, airfoil: Any) -> np.ndarray:
    """One case's dimensionless prediction (N, 3): u/U, v/U, Cp, at the internal mesh points in native order."""
    sol = panel_solution(name, p.cfg.prior_panels)
    case = case_from_meshes(name, mesh, airfoil, with_targets=False, sol=sol, device=p.device)
    if p.cfg.nearest_wall_features:
        case.wall_fields = case_wall_fields(name, case.position, sol=sol)
    if p.cfg.smooth_prior:
        case = smooth_prior_case(case, sol)
    z = encode_with(p.encoder, p.encoder_state, [name], None, p.device)
    cond = conditions([name], z)
    pred = predict_case(p.model, case, cond[0], p.norm, p.cfg.wall_scale, p.cfg.prior, p.device, columns=p.columns)
    if p.gp is not None:
        weights = wall_force_weights_from_meshes(name, mesh, airfoil)
        pred = drag_projected(pred, case, weights, float(p.gp.predict(drag_gp_inputs(cond, [sol], p.cfg))[0]))
    return pred[:, :3]


def to_native(name: str, pred: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Velocity [m/s] (N, 2) and kinematic gauge pressure [m^2/s^2] (N,) from u/U, v/U, Cp."""
    u_inf = parse_case_name(name).u_inf
    return pred[:, VELOCITY] * u_inf, pred[:, 2] * 0.5 * u_inf**2


def write_prediction(path: Path, name: str, pred: np.ndarray, mesh: Any, airfoil: Any) -> None:
    """``<case>.npz`` with exactly the four arrays the AirfRANS evaluator accepts, written atomically."""
    velocity, pressure = to_native(name, pred)
    arrays = {"velocity": velocity, "pressure": pressure,
              "internal_points": np.asarray(mesh.points), "airfoil_points": np.asarray(airfoil.points)}
    if not all(np.isfinite(a).all() for a in arrays.values()):
        raise ValueError(f"{name}: non-finite prediction")
    tmp = path.with_name(path.stem + ".tmp.npz")
    np.savez(tmp, **{k: arrays[k] for k in PREDICTION_ARRAYS})
    os.replace(tmp, path)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def hardware(device: torch.device) -> dict[str, Any]:
    """What this machine reports about itself, for the package's inference_compute record."""
    info: dict[str, Any] = {
        "platform": platform.platform(), "processor": platform.processor(), "machine": platform.machine(),
        "logical_cpus": os.cpu_count(), "torch_threads": torch.get_num_threads(), "device": str(device),
        "python": platform.python_version(), "torch": torch.__version__, "numpy": np.__version__,
    }
    if device.type == "cuda":
        info["gpu"] = torch.cuda.get_device_name(device)
    try:  # exact CPU model: lscpu on Linux, the registry name on Windows
        if platform.system() == "Linux":
            out = subprocess.run(["lscpu"], capture_output=True, text=True, check=True).stdout
            info["cpu_model"] = next(l.split(":", 1)[1].strip() for l in out.splitlines() if l.startswith("Model name"))
        elif platform.system() == "Windows":
            import winreg
            key = winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE, r"HARDWARE\DESCRIPTION\System\CentralProcessor\0")
            info["cpu_model"] = str(winreg.QueryValueEx(key, "ProcessorNameString")[0]).strip()
    except (OSError, StopIteration, subprocess.CalledProcessError):
        info["cpu_model"] = None
    return info


def git_commit() -> str | None:
    try:
        out = subprocess.run(["git", "-C", str(paths.REPO), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, check=True)
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_campaign(
    p: Predictor, names: list[str], data_root: Path, write_dir: Path | None, log: splits.Log = print
) -> tuple[dict[str, float], dict[str, np.ndarray]]:
    """One pass over ``names``: per-case timed seconds, and the predictions (kept only when not written)."""
    seconds: dict[str, float] = {}
    kept: dict[str, np.ndarray] = {}
    for i, name in enumerate(names, 1):
        mesh, airfoil = read_meshes(data_root, name)  # input-file read: outside the timed region
        synchronize(p.device)
        t0 = time.perf_counter()
        pred = predict_meshes(p, name, mesh, airfoil)
        synchronize(p.device)
        seconds[name] = time.perf_counter() - t0
        if write_dir is not None:
            write_prediction(write_dir / f"{name}.npz", name, pred, mesh, airfoil)
        else:
            kept[name] = pred
        if i % 20 == 0 or i == len(names):
            log(f"  {i}/{len(names)} cases, {sum(seconds.values()):.0f} s timed")
    return seconds, kept


def run_predict_test(
    sweep_dir: Path = SWEEP_DIR, data_root: Path = DATA_ROOT, out_dir: Path = OUT_DIR, repeats: int = REPEATS,
    warmup_cases: int = WARMUP_CASES, device_name: str = DEVICE, log: splits.Log = print,
    refit_folder: str = REFIT_FOLDER,
) -> dict[str, Any]:
    """Write the test predictions and the timing record; returns the timing record."""
    device = torch.device(device_name)
    model_dir, use_projection = refit_dir(sweep_dir, refit_folder)
    t_setup = time.perf_counter()
    p = load_predictor(model_dir, use_projection, device, refit=True)
    names = splits.evaluation_cases(p.cfg.split)
    log(f"{model_dir}: {len(names)} {p.cfg.split} test cases, drag projection {'on' if use_projection else 'off'}, "
        f"{device}")
    for name in names[:warmup_cases]:
        predict_meshes(p, name, *read_meshes(data_root, name))
    synchronize(device)
    setup_seconds = time.perf_counter() - t_setup

    pred_dir = out_dir / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    runs: list[dict[str, Any]] = []
    for r in range(repeats):
        log(f"campaign {r + 1}/{repeats}")
        t0 = time.perf_counter()
        seconds, _ = run_campaign(p, names, data_root, pred_dir if r == 0 else None, log)
        runs.append({"case_count": len(names), "wall_time_seconds": sum(seconds.values()),
                     "elapsed_including_io_seconds": time.perf_counter() - t0, "per_case_seconds": seconds})
    order = sorted(range(len(runs)), key=lambda i: runs[i]["wall_time_seconds"])  # stable: ties keep run order
    median = runs[order[(len(runs) - 1) // 2]]

    written = sorted(f.stem for f in pred_dir.glob("*.npz") if not f.stem.endswith(".tmp"))
    if written != sorted(names):
        raise RuntimeError(f"{pred_dir} holds {len(written)} predictions for {len(names)} cases")
    record = {
        "timing_protocol": "fluidsbench-complete-case-v1",
        "split": p.cfg.split, "model_dir": str(model_dir), "drag_projection": use_projection,
        "case_count": len(names), "repeats": repeats, "warmup_cases": warmup_cases,
        "setup_wall_time_seconds": setup_seconds,
        "campaign_wall_time_seconds": median["wall_time_seconds"],
        "precision": "float32", "points_per_forward_pass": 65536,
        "timed_region": "per case, from meshes in host memory to predictions in host memory: panel prior, "
                        "nearest wall fields, shape encoding, flow network, drag projection, denormalising. "
                        "Mesh reads and prediction writes are outside it; cases run one after another.",
        "hardware": hardware(device), "code": git_commit(), "runs": runs,
    }
    (out_dir / "inference_timing.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    checkpoints = {k: {"path": str(v), "sha256": sha256(v), "bytes": v.stat().st_size} for k, v in p.files.items()}
    (out_dir / "checkpoints.json").write_text(json.dumps(checkpoints, indent=2), encoding="utf-8")
    log(f"{len(names)} predictions in {pred_dir}; {median['wall_time_seconds']:.0f} s timed "
        f"({median['wall_time_seconds'] / len(names):.2f} s/case), setup {setup_seconds:.0f} s")
    return record


def run_pipeline_check(model_dir: Path, data_root: Path = DATA_ROOT, device_name: str = DEVICE,
                       log: splits.Log = print) -> dict[str, float]:
    """Run the test pipeline on a fold model's validation cases and score them (no test case is read)."""
    device = torch.device(device_name)
    use_projection = (model_dir / "drag_gp.npz").exists()
    p = load_predictor(model_dir, use_projection, device, refit=False)
    state = torch.load(model_dir / "model.pt", map_location="cpu", weights_only=False)
    names: list[str] = state["val_cases"]
    if set(names) & splits.test_ids(p.cfg.split):
        raise splits.LeakageError("validation cases include test cases")
    log(f"pipeline check on {len(names)} validation cases of {model_dir} (drag projection {use_projection})")
    seconds, preds = run_campaign(p, names, data_root, None, log)
    score = benchmark_validation(preds, data_root, p.cfg.split, None, log)
    metrics = json.loads((model_dir / "metrics.json").read_text(encoding="utf-8"))
    key = "bench_proj_overall_score" if use_projection else "bench_overall_score"
    log(f"overall score {score['overall_score']:.3f} (training run recorded {metrics.get(key, float('nan')):.3f}); "
        f"{sum(seconds.values()) / len(names):.2f} s/case timed")
    return score


if __name__ == "__main__":
    if CHECK_MODEL_DIR is not None:
        run_pipeline_check(CHECK_MODEL_DIR)
    else:
        run_predict_test()
