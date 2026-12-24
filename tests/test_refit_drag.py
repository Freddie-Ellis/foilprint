"""Refitting the drag GP of a trained model, on tiny synthetic data and the CPU."""

from pathlib import Path

import numpy as np
import pytest
import torch

from foilprint import final_training, wall_forces
from foilprint.flow_data import cache_path, save_case
from foilprint.predict_test import load_predictor
from foilprint.refit_drag import refit_drag
from foilprint.train_flow import FlowTrainConfig
from foilprint.train_shape import ShapeTrainConfig

from test_flow import _synthetic_case
from test_train_shape import _synthetic_names

CPU = torch.device("cpu")


def test_refit_changes_only_the_drag_gp(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    names = _synthetic_names(10, seed=8)
    cache, source, out = tmp_path / "cache", tmp_path / "source", tmp_path / "out"
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        case = _synthetic_case(n, i)
        save_case(cache_path(cache, n), case)
        path = wall_forces.weights_path(cache, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        weights = rng.uniform(0.001, 0.01, size=(int(case.surface.sum()), 2))
        assert case.target is not None
        weights[:, 0] *= np.sign(case.target[case.surface, 2])  # positive drag, as log_target needs
        np.save(path, weights)
    shape_cfg = ShapeTrainConfig(epochs=2, batch=8, n_per_side=16, hidden=32, latent=4, eval_every=2)
    flow_cfg = FlowTrainConfig(prior_panels=150, nearest_wall_features=False, width=32, depth=2, cond_hidden=16,
                               epochs=2, cases_per_step=4, points_per_case=64, pool_points=500, eval_every=2)
    final_training.train_final(names, shape_cfg, flow_cfg, None, source, cache, CPU, lambda _: None)
    monkeypatch.setattr("foilprint.splits.test_ids", lambda split: set())
    before = {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}

    record = refit_drag(source, out, True, True, cache, lambda _: None)
    assert record["cases"] == 10 and record["wall_seconds"] > 0
    assert before == {p.name: p.read_bytes() for p in source.iterdir() if p.is_file()}  # the source is untouched
    old, new = (load_predictor(d, use_projection=True, device=CPU, refit=True) for d in (source, out))
    assert new.cfg == old.cfg.model_copy(update={"drag_gp_log": True, "drag_gp_suction_peak": True})
    assert all(torch.equal(a, b) for a, b in zip(old.model.state_dict().values(), new.model.state_dict().values()))
    assert old.gp is not None and new.gp is not None
    assert new.gp.log_target and len(new.gp.x_mean) == len(old.gp.x_mean) + 1
    with pytest.raises(FileExistsError):
        refit_drag(source, out, True, True, cache, lambda _: None)
