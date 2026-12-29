"""Score saved flow models with the FluidsBench AirfRANS score on their validation cases.

Edit the settings block below, then run:

    python -m foilprint.score_flow

Each model folder must hold a ``model.pt`` from ``train_flow`` that has
validation cases (a fold, not the all-case refit). Results go to
``<model folder>/benchmark.json``.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import torch

from . import paths, splits
from .models.flow import FiLMFlowNet
from .train_flow import (
    N_OUT,
    FlowNorm,
    FlowTrainConfig,
    benchmark_validation,
    conditions,
    encode_shapes,
    load_flow_case,
    model_columns,
    predict_case,
)

# ------------------------------------------------------------ settings
MODEL_DIRS: list[Path] = [
    paths.RUNS_DIR / "flow" / "full-fold0-wallfactor" / "fold0",
]
DATA_ROOT: Path = paths.DATASET_ROOT
CACHE_DIR: Path = paths.CACHE_DIR
# ---------------------------------------------------------------------


def score_saved_model(
    model_dir: Path, data_root: Path = DATA_ROOT, cache_dir: Path = CACHE_DIR, device: torch.device | None = None
) -> dict[str, float]:
    """Predict the model's validation cases and score them; writes ``benchmark.json``."""
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    state: dict[str, Any] = torch.load(model_dir / "model.pt", map_location=device, weights_only=False)
    cfg = FlowTrainConfig.from_saved(state["config"])
    val_names: list[str] = state["val_cases"]
    if not val_names:
        raise ValueError(f"{model_dir} has no validation cases (all-case refit?)")
    if set(val_names) & splits.test_ids(cfg.split):
        raise splits.LeakageError("validation cases include test cases")

    norm = FlowNorm.from_dict(state["norm"])
    model = FiLMFlowNet(len(norm.feat_mean), len(norm.cond_mean), N_OUT, cfg.width, cfg.depth, cfg.cond_hidden)
    model.load_state_dict(state["model"])
    model.to(device)
    cond = conditions(val_names, encode_shapes(val_names, Path(state["encoder"]), cache_dir, device))
    preds = {
        n: predict_case(model, load_flow_case(cache_dir, n, cfg.nearest_wall_features, cfg.prior_panels, cfg.smooth_prior), cond[i], norm,
                        cfg.wall_scale,
                        cfg.prior, device,
                        columns=model_columns(cfg, norm))
        for i, n in enumerate(val_names)
    }
    result = benchmark_validation(preds, data_root, cfg.split, cache_dir)
    (model_dir / "benchmark.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def print_table(results: dict[str, dict[str, float]]) -> None:
    keys = ("overall_score", "field_score", "force_score", "diagnostic_score", "flow_domain_velocity_rel_l2",
            "flow_domain_pressure_rel_l2", "surface_pressure_rel_l2", "surface_wall_shear_rel_l2",
            "cd_r2", "cl_r2", "velocity_profile_r2")
    print("metric".ljust(30) + "".join(name[-28:].rjust(30) for name in results))
    for k in keys:
        print(k.ljust(30) + "".join(f"{r[k]:.4g}".rjust(30) for r in results.values()))


if __name__ == "__main__":
    scored = {str(d.relative_to(paths.RUNS_DIR)): score_saved_model(d) for d in MODEL_DIRS}
    print_table(scored)
    print("validation cases per model:", {k: int(v["case_count"]) for k, v in scored.items()})
