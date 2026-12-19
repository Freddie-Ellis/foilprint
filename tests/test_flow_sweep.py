import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from foilprint import flow_sweep, paths
from foilprint.flow_sweep import SweepConfig, collect, load_sweep

CONFIG = paths.REPO / "configs" / "flow_sweep_full.toml"


def _sweep(**overrides: object) -> SweepConfig:
    base: dict[str, object] = {
        "split": "full", "run_name": "t", "shape_run": "s", "k": 3, "folds": [0, 1, 2],
        "base": {"epochs": 5}, "candidates": [{"name": "a"}, {"name": "b", "settings": {"width": 64}}],
    }
    return SweepConfig(**{**base, **overrides})


def test_shipped_config_loads() -> None:
    sweep = load_sweep(CONFIG)
    assert len(sweep.tasks()) == len(sweep.candidates) * len(sweep.folds) == 20
    base = sweep.flow_config(sweep.candidates[0])
    assert base.epochs == 625 and base.points_per_case == 8192  # from [base]
    assert sweep.flow_config(sweep.candidates[1]).wall_fraction == 0.1  # candidate overrides the default
    assert sweep.flow_config(sweep.candidates[3]).prior_panels == 600


def test_task_order_is_candidate_major() -> None:
    sweep = _sweep()
    assert [(c.name, f) for c, f in sweep.tasks()] == [("a", 0), ("a", 1), ("a", 2), ("b", 0), ("b", 1), ("b", 2)]


@pytest.mark.parametrize("bad", [
    {"candidates": [{"name": "a", "settings": {"widht": 64}}]},  # misspelt setting
    {"candidates": [{"name": "a"}, {"name": "a"}]},               # duplicate name
    {"folds": [0, 3]},                                            # fold out of range for k = 3
    {"candidates": []},
])
def test_invalid_sweeps_fail_at_load(bad: dict[str, object]) -> None:
    with pytest.raises(ValidationError):
        _sweep(**bad)


def test_collect_picks_best_complete_candidate(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path)
    sweep = _sweep()
    scores = {"a": [80.0, 82.0, 84.0], "b": [90.0, 91.0]}  # b is better but has a fold missing
    for name, values in scores.items():
        for fold, value in enumerate(values):
            out = sweep.out_dir / name / f"fold{fold}"
            out.mkdir(parents=True)
            (out / "metrics.json").write_text(json.dumps({"bench_overall_score": value, "bench_cd_r2": 0.8}))
    summary = collect(sweep, log=lambda _: None)
    assert summary["chosen"] == "a"
    row = summary["candidates"][0]
    assert row["folds_done"] == 3 and row["bench_overall_score"]["mean"] == pytest.approx(82.0)
    assert json.loads((sweep.out_dir / "selection.json").read_text())["chosen"] == "a"


def test_pack_splits_results_and_models(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import tarfile

    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path / "runs")
    monkeypatch.setattr(paths, "REPO", tmp_path)
    sweep = _sweep()
    for name in ("a", "b"):
        for fold in range(3):
            out = sweep.out_dir / name / f"fold{fold}"
            out.mkdir(parents=True)
            (out / "metrics.json").write_text(json.dumps({"bench_overall_score": 80.0 + fold}))
            (out / "model.pt").write_bytes(b"weights")
    small, models = flow_sweep.pack(sweep, log=lambda _: None)

    with tarfile.open(small) as tar:
        names = tar.getnames()
    assert "t/results.md" in names and "t/selection.json" in names and "t/a/fold0/metrics.json" in names
    assert not any(n.endswith(".pt") for n in names)
    with tarfile.open(models) as tar:
        assert sorted(tar.getnames()) == sorted(f"t/{c}/fold{f}/model.pt" for c in "ab" for f in range(3))
    assert "**(chosen)**" in (sweep.out_dir / "results.md").read_text(encoding="utf-8")


def test_task_id_out_of_range() -> None:
    with pytest.raises(ValueError):
        flow_sweep.run_task(_sweep(), 99)
