"""The one-session Kaggle sweep: how folds are shared between GPUs, what is chosen, and what is uploaded."""

import json
import threading
import time
from pathlib import Path

import pytest

from foilprint import kaggle_bundle, paths, splits
from foilprint.final_training import chosen_shape_config
from foilprint.flow_sweep import collect, load_sweep
from foilprint.kaggle_sweep import run_on_gpus
from foilprint.train_shape import ShapeTrainConfig

SCARCE: Path = paths.REPO / "configs" / "flow_sweep_scarce.toml"


def test_each_gpu_runs_one_task_at_a_time() -> None:
    lock, busy, done = threading.Lock(), set[int](), list[int]()

    def task(number: int, gpu: int) -> None:
        with lock:
            assert gpu not in busy
            busy.add(gpu)
        time.sleep(0.01)
        with lock:
            busy.remove(gpu)
            done.append(number)

    assert run_on_gpus(7, 2, task, lambda: True) == []
    assert sorted(done) == list(range(7))


def test_no_task_starts_after_the_time_limit_or_a_failure() -> None:
    done: list[int] = []
    assert run_on_gpus(5, 1, lambda number, gpu: done.append(number), lambda: len(done) < 2) == [2, 3, 4]

    def fail(number: int, gpu: int) -> None:
        done.append(number)
        raise RuntimeError("stopped")
    done.clear()
    with pytest.raises(RuntimeError, match="stopped"):
        run_on_gpus(5, 1, fail, lambda: True)
    assert done == [0]


def test_final_training_uses_the_chosen_encoder_settings(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path)
    sweep = load_sweep(SCARCE)
    assert chosen_shape_config(sweep) == ShapeTrainConfig(split="scarce")
    chosen = ShapeTrainConfig(split="scarce", epochs=1300)
    (sweep.shape_dir / "final").mkdir(parents=True)
    (sweep.shape_dir / "final" / "config.json").write_text(chosen.model_dump_json(), encoding="utf-8")
    assert chosen_shape_config(sweep) == chosen


def test_ranked_by_the_better_of_with_and_without_projection(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(paths, "RUNS_DIR", tmp_path)
    sweep = load_sweep(SCARCE)
    scores = {"steps-25k": (90.0, 91.0), "steps-50k": (92.0, 89.0)}  # (without, with the projection)
    for name, (raw, projected) in scores.items():
        for fold in sweep.folds:
            out = sweep.out_dir / name / f"fold{fold}"
            out.mkdir(parents=True)
            (out / "metrics.json").write_text(json.dumps(
                {"bench_overall_score": raw, "bench_proj_overall_score": projected}), encoding="utf-8")
    assert collect(sweep, lambda _: None)["chosen"] == "steps-50k"


@pytest.mark.skipif(not paths.DATASET_ROOT.exists(), reason="needs the AirfRANS data")
def test_scarce_bundle_has_only_training_cases_and_no_profile_truth() -> None:
    cases = splits.training_cases(paths.DATASET_ROOT, "scarce")
    files = kaggle_bundle.bundle_files(SCARCE, cases, with_folds=True)
    assert sum(name.endswith("_internal.vtu") for name in files) == len(cases) == 200
    test = splits.test_ids("scarce")
    assert not any(case in name for name in files if name.startswith("data/") for case in test)
    assert not any("releases/" in name or "profile-truth" in name for name in files)


@pytest.mark.skipif(not paths.DATASET_ROOT.exists(), reason="needs the AirfRANS data")
def test_code_only_bundle_holds_no_training_data() -> None:
    cases = splits.training_cases(paths.DATASET_ROOT, "scarce")
    files = kaggle_bundle.bundle_files(SCARCE, cases, with_folds=False, code_only=True)
    assert files and not any(name.startswith("data/") for name in files)
    assert {"code/src/foilprint/final_training.py", f"code/configs/{SCARCE.name}"} <= files.keys()


@pytest.mark.skipif(not (paths.RUNS_DIR / "shape_ae" / "scarce-kaggle").exists(), reason="needs the scarce encoders")
def test_scarce_v2_bundle_brings_the_encoders_and_changes_only_the_prior() -> None:
    config = paths.REPO / "configs" / "flow_sweep_scarce_v2.toml"
    cases = splits.training_cases(paths.DATASET_ROOT, "scarce")
    files = kaggle_bundle.bundle_files(config, cases, with_folds=True, code_only=True)
    assert not any(name.startswith("data/") or "releases/" in name for name in files)
    assert sum(name.startswith("runs/shape_ae/") and "/fold" in name for name in files) == 5
    sweep, first = load_sweep(config), load_sweep(SCARCE)
    new, old = (s.flow_config(s.candidates[0]).model_dump() for s in (sweep, first))
    assert {key for key in new if new[key] != old[key]} == {"smooth_prior", "drag_gp_log", "drag_gp_suction_peak"}
