"""Compute accounting, and the entry files against FluidsBench's own schemas."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from foilprint import paths, splits, submission, wall_forces
from foilprint.compute_accounting import parse_elapsed, read_jobs, stage_compute
from foilprint.drag_gp import DragGP
from foilprint.flow_sweep import load_sweep
from foilprint.models.autoencoder import MultiTaskShapeAE
from foilprint.models.flow import FiLMFlowNet
from foilprint.train_flow import N_OUT, FlowTrainConfig
from foilprint.train_shape import ShapeTrainConfig

FULL_SWEEP: Path = paths.REPO / "configs" / "flow_sweep_full.toml"  # whichever split the settings name
FULL_V2_SWEEP: Path = paths.REPO / "configs" / "flow_sweep_full_v2.toml"
SCARCE_V2_SWEEP: Path = paths.REPO / "configs" / "flow_sweep_scarce_v2.toml"
SCARCE_SWEEP: Path = paths.REPO / "configs" / "flow_sweep_scarce.toml"
AOA_SWEEP: Path = paths.REPO / "configs" / "flow_sweep_aoa_final.toml"

SACCT = """JobID|JobName|State|Elapsed|AllocCPUS|NodeList|Start|End
100|fp_prepare|TIMEOUT|08:00:00|32|red6084|2026-12-19T14:00:00|2026-12-19T22:00:00
101|fp_prepare|COMPLETED|02:00:00|64|red6083|2026-12-20T10:00:00|2026-12-20T12:00:00
102_0|fp_flow|TIMEOUT|10:00:00|16|red6083|2026-12-20T12:00:00|2026-12-20T22:00:00
102_1|fp_flow|COMPLETED|08:00:00|16|red6084|2026-12-20T13:00:00|2026-12-20T21:00:00
103_0|fp_flow|COMPLETED|1-01:30:00|16|red6083|2026-12-21T00:00:00|2026-12-22T01:30:00
103_1|fp_flow|CANCELLED by 123|00:00:00|0|None assigned|None|2026-12-20T12:00:00
104|fp_refit|COMPLETED|09:00:00|16|red6083|2026-12-22T13:00:00|2026-12-22T22:00:00
"""


@pytest.fixture
def sacct(tmp_path: Path) -> Path:
    path = tmp_path / "sacct.txt"
    path.write_text(SACCT, encoding="utf-8")
    return path


def test_elapsed_with_and_without_days() -> None:
    assert parse_elapsed("00:01:05") == 65
    assert parse_elapsed("2-03:00:00") == 51 * 3600


def test_stage_totals_count_timeouts_and_gaps(sacct: Path) -> None:
    flow = stage_compute(read_jobs(sacct), "fp_flow")
    assert flow.jobs == 3 and flow.states == {"TIMEOUT": 1, "COMPLETED": 2}  # the cancelled task never ran
    assert flow.core_hours == pytest.approx(16 * (10 + 8 + 25.5))
    assert flow.span_hours == pytest.approx(37.5) and flow.active_hours == pytest.approx(35.5)
    assert flow.max_concurrent_cores == 32 and flow.cores_per_job == 16
    assert stage_compute(read_jobs(sacct), "fp_prepare").cores_per_job is None  # 32, then 64


def test_unfinished_stage_is_refused(sacct: Path) -> None:
    sacct.write_text(SACCT.replace("104|fp_refit|COMPLETED", "104|fp_refit|RUNNING"), encoding="utf-8")
    with pytest.raises(ValueError, match="unfinished"):
        stage_compute(read_jobs(sacct), "fp_refit")


def _write_entry(root: Path, split: splits.SplitId = "full") -> None:
    """A stand-in for ``predict_test``'s output: untrained models of the real sizes and tiny predictions."""
    shape_cfg = ShapeTrainConfig()
    n_in = 4 * shape_cfg.n_per_side
    encoder = MultiTaskShapeAE(n_in=n_in)
    torch.save({"config": shape_cfg.model_dump(), "model": encoder.state_dict(),
                "norm": {"shape": (np.zeros(n_in), np.ones(n_in))}}, root / "shape_encoder.pt")
    scarce = split != "full"  # both later entries use the drag GP options
    cfg = FlowTrainConfig(split=split, epochs=625, points_per_case=8192, pool_points=131072, wall_fraction=0.1,
                          drag_gp_log=scarce, drag_gp_suction_peak=scarce)
    n_gp = 18 + scarce
    flow = FiLMFlowNet(18, 18, N_OUT, cfg.width, cfg.depth, cfg.cond_hidden)
    train = [f"train{i}" for i in range(10)]
    torch.save({"config": cfg.model_dump(), "model": flow.state_dict(), "train_cases": train}, root / "model.pt")
    DragGP(np.zeros(n_gp), np.ones(n_gp), 0.0, 1.0, np.zeros(n_gp + 2), np.zeros((10, n_gp)), np.zeros(10)).save(
        root / "drag_gp.npz")
    for i, name in enumerate(train):
        path = wall_forces.weights_path(root / "cache", name)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, np.zeros((1000 + i, 2)))
    files = {"flow_model": "model.pt", "shape_encoder": "shape_encoder.pt", "drag_gp": "drag_gp.npz"}
    (root / "checkpoints.json").write_text(json.dumps(
        {k: {"path": str(root / v), "sha256": "ab" * 32, "bytes": 1} for k, v in files.items()}), encoding="utf-8")
    (root / "inference_timing.json").write_text(json.dumps({
        "timing_protocol": "fluidsbench-complete-case-v1", "case_count": 200, "warmup_cases": 1,
        "setup_wall_time_seconds": 5.0, "campaign_wall_time_seconds": 2000.0, "points_per_forward_pass": 65536,
        "timed_region": "per case.", "runs": [{"wall_time_seconds": 2000.0}],
        "hardware": {"gpu": "NVIDIA T500", "cpu_model": "CPU", "platform": "Windows", "python": "3.12", "torch": "2",
                     "numpy": "2"},
    }), encoding="utf-8")
    (root / "training_timing.json").write_text(json.dumps({
        "hardware": {"gpu": "Tesla T4", "cpu_model": "CPU", "logical_cpus": 4, "platform": "Linux", "python": "3.12",
                     "torch": "2"},
        "stages": {"shape_encoder": {"wall_seconds": 90.0, "epochs": 400},
                   "flow_network": {"wall_seconds": 7200.0, "network_seconds": 6840.0, "epochs": 625,
                                    "resumed": False}},
    }), encoding="utf-8")
    (root / "predictions").mkdir()
    for i, name in enumerate(splits.evaluation_cases(split)):
        np.savez(root / "predictions" / f"{name}.npz", internal_points=np.zeros((50 + i, 2)),
                 airfoil_points=np.zeros((10, 2)))


def _run(root: Path, sacct: Path) -> dict[str, Any]:
    return submission.run_submission(root, FULL_SWEEP, sacct, "foilprint-test-v1", "A Person",
                                     "An Institution", "CC-BY-4.0", root / "cache", log=lambda _: None)


def _run_scarce(root: Path) -> dict[str, Any]:
    """The `scarce` entry, with a stand-in sweep, drag refit and drag option scores; no sacct record is needed."""
    (root / "refit_drag.json").write_text(json.dumps({"wall_seconds": 69.0, "hardware": {"cpu_model": "Laptop CPU"}}),
                                          encoding="utf-8")
    sweep = load_sweep(SCARCE_SWEEP).model_copy(update={"run_name": str(root / "sweep")})  # an absolute path wins
    for i in sweep.folds:
        (root / f"fold{i}.json").write_text(json.dumps({"scores": {
            "submitted": {"overall_score": 80.0 + i}, "log+peak": {"overall_score": 90.0 + i}}}), encoding="utf-8")
        for c in sweep.candidates:
            folder = sweep.out_dir / c.name / f"fold{i}"
            folder.mkdir(parents=True)
            (folder / "metrics.json").write_text(json.dumps({"time_s": 3600.0}), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(submission, "load_sweep", lambda _: sweep)
        return submission.run_submission(root, SCARCE_SWEEP, root / "no-sacct.txt", "foilprint-test-v1", "A Person",
                                         "An Institution", "CC-BY-4.0", root / "cache", log=lambda _: None,
                                         scores_dir=root)


def _run_aoa(root: Path) -> dict[str, Any]:
    """The `aoa_extrapolation` entry, with stand-in hold-out runs."""
    runs = (root / "unseen", root / "seen", root / "mirrored")
    for i, folder in enumerate(runs):
        folder.mkdir()
        (folder / "metrics.json").write_text(json.dumps({
            "time_s": 1800.0, "bench_overall_score": 80.0 + i, "bench_proj_overall_score": 90.0 + i}), encoding="utf-8")
    return submission.run_submission(root, AOA_SWEEP, root / "no-sacct.txt", "foilprint-test-v1", "A Person",
                                     "An Institution", "CC-BY-4.0", root / "cache", log=lambda _: None, aoa_runs=runs)


@pytest.mark.parametrize("split", ["full", "scarce", "aoa_extrapolation"])
def test_entry_files_match_fluidsbench_schemas(tmp_path: Path, sacct: Path, split: splits.SplitId) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    _write_entry(tmp_path, split)
    if split == "aoa_extrapolation" and not paths.DATASET_ROOT.exists():
        pytest.skip("counting the overlap between splits needs the dataset's case list")
    {"full": lambda p: _run(p, sacct), "scarce": _run_scarce, "aoa_extrapolation": _run_aoa}[split](tmp_path)
    config = json.loads((tmp_path / "package-config.json").read_text(encoding="utf-8"))
    rows = [json.loads(r) for r in (tmp_path / "discretization-cases.jsonl").read_text(encoding="utf-8").splitlines()]

    schemas = splits.spec_root().parents[1] / "schemas" / "v3"
    full, spatial, case = (json.loads((schemas / n).read_text(encoding="utf-8")) for n in (
        "submission.schema.json", "discretization.schema.json", "discretization-case.schema.json"))

    def check(schema: dict[str, Any], value: Any) -> None:
        errors = [f"{list(e.absolute_path)}: {e.message[:300]}"
                  for e in jsonschema.Draft202012Validator(schema).iter_errors(value)]
        assert not errors, "\n".join(errors)

    for key, value in {**config["participant"], "result_revision": config["result_revision"],
                       "reproducibility": config["reproducibility"]}.items():
        check({"$defs": full["$defs"], **full["properties"][key]}, value)
    for part in ("training", "inference"):
        check({"$defs": spatial["$defs"], **spatial["properties"][part]}, config["spatial_discretization"][part])
    for row in rows:
        check(case, row)
    assert [r["case_id"] for r in rows] == splits.evaluation_cases(split)

    for stage in config["participant"]["methodology"]["training"]["stages"]:
        assert len(stage["random_seeds"]) == stage["run_count"]  # FluidsBench wants one seed per run
    arch = config["participant"]["methodology"]["architecture"]
    assert arch["total_parameter_count"] == sum(c["parameter_count"] for c in arch["components"]) == (
        1_080_128 if split == "full" else 1_080_129)  # one more length scale in the drag GP


def test_scarce_entry_describes_its_drag_model_and_data_use(tmp_path: Path) -> None:
    _write_entry(tmp_path, "scarce")
    method = _run_scarce(tmp_path)["participant"]["methodology"]
    gp = next(c for c in method["architecture"]["components"] if c["id"] == "drag-gp")["description"]
    assert "logarithm of pressure drag" in gp and "suction peak" in gp and "Stochos DIM-GP" in gp
    assert "same as in our full split entry" in method["record_note"]
    notes = method["training"]["stages"][1]["compute"]["measurement_notes"]
    assert "10 runs, 10.0 GPU hours" in notes and "was 82.00 with" in notes and "92.00 with the one used" in notes
    assert "fitted in 69 s on a laptop CPU (Laptop CPU)" in notes and "Iridis" not in notes and "EPYC" not in notes


@pytest.mark.skipif(not paths.DATASET_ROOT.exists(), reason="counts the overlap from the dataset's case list")
def test_aoa_entry_states_its_overlap_with_the_other_splits(tmp_path: Path) -> None:
    _write_entry(tmp_path, "aoa_extrapolation")
    method = _run_aoa(tmp_path)["participant"]["methodology"]
    note = method["record_note"]
    assert "155 (full) and 38 (scarce) are test cases here" in note and "{" not in note
    stage = method["training"]["stages"][1]
    notes = stage["compute"]["measurement_notes"]
    assert "with the settings of our full split entry. The drag" in stage["description"]
    assert "3 short development runs (1.5 GPU hours" in notes
    assert "80.00 without the drag correction, 90.00 with it, and 92.00 with mirrored" in notes and "scored 91.00" in notes
    assert "Iridis" not in notes and "EPYC" not in notes


def test_second_full_entry_names_the_first_and_its_changes(tmp_path: Path) -> None:
    _write_entry(tmp_path)
    state = torch.load(tmp_path / "model.pt", weights_only=False)
    state["config"] |= {"smooth_prior": True, "drag_gp_log": True}
    torch.save(state, tmp_path / "model.pt")
    sweep = load_sweep(FULL_V2_SWEEP).model_copy(update={"run_name": str(tmp_path / "sweep")})
    for i in sweep.folds:
        folder = sweep.out_dir / sweep.candidates[0].name / f"fold{i}"
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps({"time_s": 7200.0}), encoding="utf-8")
    for path, name, mean in ((sweep.out_dir / "selection.json", sweep.candidates[0].name, 96.5),
                             (tmp_path / "first.json", "old", 95.25)):
        path.write_text(json.dumps({"chosen": name, "candidates": [
            {"name": name, "bench_proj_overall_score": {"mean": mean}}]}), encoding="utf-8")

    def run(submission_id: str) -> dict[str, Any]:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(submission, "load_sweep", lambda _: sweep)
            return submission.run_submission(
                tmp_path, FULL_V2_SWEEP, tmp_path / "no-sacct.txt", submission_id, "A Person", "An Institution",
                "CC-BY-4.0", tmp_path / "cache", log=lambda _: None, first_selection=tmp_path / "first.json")

    config = run("foilprint-full-v2")
    revision = config["result_revision"]
    assert (revision["series_id"], revision["version"], revision["supersedes"]) == (
        "foilprint-full", 2, "foilprint-full-v1")
    method = config["participant"]["methodology"]
    assert "replaces foilprint-full-v1, whose test score was known" in method["record_note"]
    assert "interpolated between panels" in method["architecture"]["description"]
    gp = next(c for c in method["architecture"]["components"] if c["id"] == "drag-gp")["description"]
    assert "logarithm of pressure drag" in gp and "lowest Cp" not in gp
    notes = method["training"]["stages"][1]["compute"]["measurement_notes"]
    assert "5 runs, 10.0 hours" in notes and "was 96.50, against 95.25 for version 1" in notes

    state["config"]["smooth_prior"] = False
    torch.save(state, tmp_path / "model.pt")
    with pytest.raises(ValueError, match="does not use it"):
        run("foilprint-full-v2")


def test_second_scarce_entry_names_the_first_and_its_change(tmp_path: Path) -> None:
    _write_entry(tmp_path, "scarce")
    state = torch.load(tmp_path / "model.pt", weights_only=False)
    state["config"]["smooth_prior"] = True
    torch.save(state, tmp_path / "model.pt")
    sweep = load_sweep(SCARCE_V2_SWEEP).model_copy(update={"run_name": str(tmp_path / "sweep")})
    name = sweep.candidates[0].name
    for i in sweep.folds:
        folder = sweep.out_dir / name / f"fold{i}"
        folder.mkdir(parents=True)
        (folder / "metrics.json").write_text(json.dumps({"time_s": 7200.0}), encoding="utf-8")
        (tmp_path / f"fold{i}.json").write_text(
            json.dumps({"scores": {"log+peak": {"overall_score": 90.0 + i}}}), encoding="utf-8")
    (sweep.out_dir / "selection.json").write_text(json.dumps({"chosen": name, "candidates": [
        {"name": name, "bench_proj_overall_score": {"mean": 93.5}}]}), encoding="utf-8")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(submission, "load_sweep", lambda _: sweep)
        config = submission.run_submission(
            tmp_path, SCARCE_V2_SWEEP, tmp_path / "no-sacct.txt", "foilprint-scarce-v2", "A Person", "An Institution",
            "CC-BY-4.0", tmp_path / "cache", log=lambda _: None, scores_dir=tmp_path)
    assert config["result_revision"]["supersedes"] == "foilprint-scarce-v1"
    method = config["participant"]["methodology"]
    assert "replaces foilprint-scarce-v1" in method["record_note"] and "were known by then" in method["record_note"]
    assert "logarithm of drag" not in config["result_revision"]["change_summary"]
    notes = method["training"]["stages"][1]["compute"]["measurement_notes"]
    assert "score was 93.50, against 92.00 for version 1" in notes and "5 runs, 10.0 hours" in notes


def test_sweep_of_another_split_is_refused(tmp_path: Path, sacct: Path) -> None:
    _write_entry(tmp_path, "scarce")
    with pytest.raises(ValueError, match="predictions are for scarce"):
        _run(tmp_path, sacct)


def test_package_config_has_the_template_keys(tmp_path: Path, sacct: Path) -> None:
    _write_entry(tmp_path)
    config = _run(tmp_path, sacct)
    repo = splits.spec_root().parents[1]
    template = json.loads((repo / "examples/airfrans-participant/package-config.template.json").read_text("utf-8"))
    assert set(config) == set(template) - {"_comment"}
    assert set(config["participant"]) == set(template["participant"])


def test_undecided_settings_are_refused(tmp_path: Path, sacct: Path) -> None:
    with pytest.raises(ValueError, match="SUBMITTER_NAME, INSTITUTION"):
        submission.run_submission(tmp_path, sacct_file=sacct, submitter=None, institution=None, result_license="x")


def test_final_training_is_reported_and_the_folds_only_noted(tmp_path: Path, sacct: Path) -> None:
    _write_entry(tmp_path)
    encoder, flow = _run(tmp_path, sacct)["participant"]["methodology"]["training"]["stages"]
    assert encoder["compute"]["aggregate_device_hours"] == 0.025
    assert flow["compute"]["aggregate_device_hours"] == 2.0
    assert flow["compute"]["accelerator"] == {"type": "gpu", "vendor": "NVIDIA", "model": "Tesla T4"}
    notes = flow["compute"]["measurement_notes"]
    assert "training loop took 1.90 h" in notes and "resumed" not in notes
    assert "not included: 5 fold cross validation of 4 settings (20 runs, 696 CPU core hours" in notes
    assert "(384 core hours)" in notes and "(144 core hours)" in notes  # preparation and the CPU refit


def test_unlisted_node_is_refused(tmp_path: Path, sacct: Path) -> None:
    sacct.write_text(SACCT.replace("104|fp_refit|COMPLETED|09:00:00|16|red6083",
                                   "104|fp_refit|COMPLETED|09:00:00|16|red9999"), encoding="utf-8")
    _write_entry(tmp_path)
    with pytest.raises(ValueError, match="red9999"):
        _run(tmp_path, sacct)
