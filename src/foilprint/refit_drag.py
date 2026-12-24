"""Refit a trained model's drag GP with other options, keeping its networks unchanged.

Edit the settings block below, then run:

    python -m foilprint.refit_drag

Copies the final model from ``SOURCE_FOLDER`` to ``OUT_FOLDER`` (both in the sweep's folder), with the same network and
encoder weights, the new drag options in its config and a drag GP fitted with them. The source folder is not changed.
Only the model's own training cases are read. ``refit_drag.json`` records the options, the fit's time and the hardware.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import drag_gp, paths, splits, wall_forces
from .flow_data import panel_solution
from .flow_sweep import SHAPE_ENCODER_FILE
from .predict_test import hardware, sha256
from .train_flow import FlowTrainConfig, conditions, drag_gp_inputs, encode_shapes, load_flow_case, pressure_forces

# ------------------------------------------------------------ settings
SWEEP_DIR: Path = paths.RUNS_DIR / "flow" / "scarce-sweep1"
SOURCE_FOLDER: str = "final-gpu"  # the model trained by final_training
OUT_FOLDER: str = "final-gpu-drag"
# Chosen on the 5 `scarce` folds: mean score 88.99 with neither option, 90.17 with both (docs/history.md, section 24).
LOG_TARGET: bool = True
SUCTION_PEAK: bool = True
# ---------------------------------------------------------------------

RECORD_FILE: str = "refit_drag.json"
COPIED: tuple[str, ...] = (SHAPE_ENCODER_FILE, "shape_encoder.json", "training_timing.json")


def refit_drag(
    source: Path, out_dir: Path, log_target: bool, suction_peak: bool, cache_dir: Path, log: splits.Log = print,
) -> dict[str, Any]:
    """Write ``source``'s model to ``out_dir`` with a drag GP fitted with the given options; returns the record."""
    if out_dir.exists():
        raise FileExistsError(f"{out_dir} already exists; use a new OUT_FOLDER")
    state: dict[str, Any] = torch.load(source / "model.pt", map_location="cpu", weights_only=False)
    names: list[str] = state["train_cases"]
    cfg = FlowTrainConfig.from_saved(state["config"]).model_copy(
        update={"drag_gp_log": log_target, "drag_gp_suction_peak": suction_peak})
    if set(names) & splits.test_ids(cfg.split):
        raise splits.LeakageError(f"{source} was trained on {cfg.split} test cases")

    t0 = time.perf_counter()
    cond = conditions(names, encode_shapes(names, source / SHAPE_ENCODER_FILE, cache_dir, torch.device("cpu")))
    inputs = drag_gp_inputs(cond, (panel_solution(n, cfg.prior_panels) for n in names), cfg)
    drag = np.array([
        pressure_forces(load_flow_case(cache_dir, n, cfg.nearest_wall_features, cfg.prior_panels),
                        wall_forces.load_weights(cache_dir, n))[0] for n in names])
    gp = drag_gp.fit_drag_gp(inputs, drag, log_target=log_target)
    seconds = time.perf_counter() - t0

    out_dir.mkdir(parents=True)
    for name in COPIED:
        shutil.copyfile(source / name, out_dir / name)
    torch.save({**state, "config": cfg.model_dump()}, out_dir / "model.pt")
    (out_dir / "config.json").write_text(cfg.model_dump_json(indent=2), encoding="utf-8")
    gp.save(out_dir / "drag_gp.npz")
    record: dict[str, Any] = {
        "source_model_sha256": sha256(source / "model.pt"), "drag_gp_log": log_target,
        "drag_gp_suction_peak": suction_peak, "cases": len(names), "wall_seconds": seconds,
        "hardware": hardware(torch.device("cpu")),
    }
    (out_dir / RECORD_FILE).write_text(json.dumps(record, indent=2), encoding="utf-8")
    log(f"drag GP refitted on {len(names)} training cases in {seconds:.0f} s -> {out_dir}")
    return record


def run_refit_drag() -> dict[str, Any]:
    chosen: str = json.loads((SWEEP_DIR / "selection.json").read_text(encoding="utf-8"))["chosen"]
    return refit_drag(SWEEP_DIR / SOURCE_FOLDER / chosen, SWEEP_DIR / OUT_FOLDER / chosen, LOG_TARGET, SUCTION_PEAK,
                      paths.CACHE_DIR)


if __name__ == "__main__":
    run_refit_drag()
