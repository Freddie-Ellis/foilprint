"""Train the submitted model on one GPU: the shape encoder, then the flow network, both on all training cases.

Edit the settings block below, then run (on Kaggle, ``kaggle/final_training.ipynb`` and ``kaggle/aoa_final.ipynb`` do this):

    python -m foilprint.final_training

The settings are those of the candidate named in the sweep's ``selection.json``, with the sweep's own seeds. Nothing is selected
here and no case is held out. Into ``OUT_DIR/<candidate>/`` it writes the files ``predict_test`` loads (``model.pt``,
``shape_encoder.pt``, ``drag_gp.npz``) and ``training_timing.json``: the time and hardware of each of the two stages,
for the submission's compute record.

If it is stopped, run it again: a finished encoder is kept and the flow network resumes from its last checkpoint. The
recorded time then covers both sessions, except work after the last checkpoint and the first session's data loading.
"""

from __future__ import annotations

import json
import os
import shutil
import time
from pathlib import Path
from typing import Any

import torch

from . import paths, splits
from .cfd_loads import cfd_loads
from .flow_sweep import SHAPE_ENCODER_FILE, SweepConfig, load_sweep
from .predict_test import hardware, sha256
from .train_flow import CHECKPOINT_FILE, FlowTrainConfig, load_checkpoint, train_flow
from .train_shape import Loads, ShapeTrainConfig, train

# ------------------------------------------------------------ settings
# The notebooks name their sweep in FOILPRINT_SWEEP; the default is the `full` one.
SWEEP_CONFIG: Path = paths.REPO / "configs" / os.environ.get("FOILPRINT_SWEEP", "flow_sweep_full.toml")
OUT_FOLDER: str = "final-gpu"  # in the sweep's folder; "final" there is the CPU refit from Iridis
DEVICE: str = "cuda"
# ---------------------------------------------------------------------

TIMING_FILE: str = "training_timing.json"
ENCODER_STAGE, FLOW_STAGE = "shape_encoder", "flow_network"


def train_final(
    cases: list[str], shape_cfg: ShapeTrainConfig, flow_cfg: FlowTrainConfig, loads: Loads | None, out_dir: Path,
    cache_dir: Path, device: torch.device, log: splits.Log = print,
) -> dict[str, Any]:
    """Train both networks on ``cases`` and return the timing record (also written to ``out_dir``)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    timing_path, encoder = out_dir / TIMING_FILE, out_dir / SHAPE_ENCODER_FILE
    record: dict[str, Any] = {"hardware": hardware(device), "stages": {}}
    if timing_path.exists():
        previous = json.loads(timing_path.read_text(encoding="utf-8"))
        for key in ("device", "gpu"):
            if previous["hardware"].get(key) != record["hardware"].get(key):
                raise ValueError(f"{out_dir} was started on different hardware; use a new OUT_FOLDER")
        record = previous
    stages: dict[str, Any] = record["stages"]

    def save() -> None:
        timing_path.write_text(json.dumps(record, indent=2), encoding="utf-8")

    if ENCODER_STAGE not in stages:
        log(f"shape encoder: {len(cases)} cases, {shape_cfg.epochs} epochs, {device}")
        t0 = time.time()
        train(cases, None, shape_cfg, out_dir / "shape_ae", loads, cache_dir, device, log)
        stages[ENCODER_STAGE] = {"wall_seconds": time.time() - t0, "epochs": shape_cfg.epochs}
        shutil.copyfile(out_dir / "shape_ae" / "model.pt", encoder)
        (out_dir / "shape_encoder.json").write_text(
            json.dumps({"source": str(out_dir / "shape_ae" / "model.pt"), "sha256": sha256(encoder)}, indent=2),
            encoding="utf-8")
        save()

    if FLOW_STAGE not in stages:
        log(f"flow network: {len(cases)} cases, {flow_cfg.epochs} epochs, {device}")
        saved = load_checkpoint(out_dir / CHECKPOINT_FILE, flow_cfg, cases)
        earlier = float(saved["elapsed_s"]) if saved is not None else 0.0
        del saved
        t0 = time.time()
        metrics = train_flow(cases, None, encoder, flow_cfg, out_dir, cache_dir, device=device, log=log)
        stages[FLOW_STAGE] = {
            "wall_seconds": earlier + time.time() - t0,  # data loading, network training and the drag GP fit
            "network_seconds": metrics["time_s"],  # the training loop alone
            "epochs": flow_cfg.epochs, "resumed": earlier > 0,
        }
        save()

    for name, stage in stages.items():
        log(f"{name}: {stage['wall_seconds'] / 3600:.2f} h on {record['hardware'].get('gpu', device)}")
    return record


def chosen_shape_config(sweep: SweepConfig) -> ShapeTrainConfig:
    """The encoder settings the sweep's shape run chose; the defaults when that run is not on this machine."""
    path = sweep.shape_dir / "final" / "config.json"
    if not path.exists():
        return ShapeTrainConfig(split=sweep.split, fold_scheme=sweep.fold_scheme)
    return ShapeTrainConfig.model_validate_json(path.read_text(encoding="utf-8"))


def run_final_training(
    sweep_config: Path = SWEEP_CONFIG, out_folder: str = OUT_FOLDER, device_name: str = DEVICE,
    log: splits.Log = print,
) -> dict[str, Any]:
    """Train the sweep's chosen candidate on every official training case of its split."""
    sweep = load_sweep(sweep_config)
    chosen = json.loads((sweep.out_dir / "selection.json").read_text(encoding="utf-8"))["chosen"]
    candidate = next(c for c in sweep.candidates if c.name == chosen)
    cases = splits.training_cases(paths.DATASET_ROOT, sweep.split)
    loads = cfd_loads(paths.DATASET_ROOT, cases, sweep.split, paths.CACHE_DIR / f"cfd_loads_{sweep.split}.json", log)
    out_dir = sweep.out_dir / out_folder / candidate.name
    log(f"final training of {candidate.name} -> {out_dir}")
    return train_final(cases, chosen_shape_config(sweep), sweep.flow_config(candidate), loads, out_dir,
                       paths.CACHE_DIR, torch.device(device_name), log)


if __name__ == "__main__":
    run_final_training()
