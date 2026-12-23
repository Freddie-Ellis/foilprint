"""The GPU final training, on tiny synthetic data and the CPU."""

import json
from pathlib import Path

import pytest
import torch

from foilprint import final_training
from foilprint.flow_data import cache_path, save_case
from foilprint.predict_test import load_predictor
from foilprint.train_flow import FlowTrainConfig
from foilprint.train_shape import ShapeTrainConfig

from test_flow import _synthetic_case
from test_train_shape import _synthetic_names

CPU = torch.device("cpu")


class _Killed(Exception):
    pass


def test_interrupted_run_resumes_and_loads_for_prediction(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    names = _synthetic_names(12, seed=5)
    cache, out = tmp_path / "cache", tmp_path / "out"
    for i, n in enumerate(names):
        save_case(cache_path(cache, n), _synthetic_case(n, i))
    shape_cfg = ShapeTrainConfig(epochs=4, batch=8, n_per_side=16, hidden=32, latent=4, eval_every=4)
    flow_cfg = FlowTrainConfig(prior_panels=150, drag_projection=False, nearest_wall_features=False, width=32, depth=2,
                               cond_hidden=16, epochs=30, cases_per_step=4, points_per_case=64, pool_points=500,
                               eval_every=30)

    def kill_after_checkpoint(line: str) -> None:
        if "checkpoint at epoch 25/30" in line:
            raise _Killed
    with pytest.raises(_Killed):
        final_training.train_final(names, shape_cfg, flow_cfg, None, out, cache, CPU, kill_after_checkpoint)
    stages = json.loads((out / "training_timing.json").read_text(encoding="utf-8"))["stages"]
    assert set(stages) == {"shape_encoder"}  # finished before the stop, so not repeated

    encoder_bytes = (out / "shape_encoder.pt").read_bytes()
    record = final_training.train_final(names, shape_cfg, flow_cfg, None, out, cache, CPU, lambda _: None)
    flow = record["stages"]["flow_network"]
    assert flow["resumed"] and flow["wall_seconds"] >= flow["network_seconds"] - 0.1
    assert (out / "shape_encoder.pt").read_bytes() == encoder_bytes

    monkeypatch.setattr("foilprint.splits.test_ids", lambda split: set())
    p = load_predictor(out, use_projection=False, device=CPU, refit=True)
    assert p.cfg == flow_cfg
