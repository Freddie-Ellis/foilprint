"""Compute accounting, and the entry files against FluidsBench's own schemas."""

import json
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from foilprint import splits, submission, wall_forces
from foilprint.compute_accounting import parse_elapsed, read_jobs, stage_compute
from foilprint.drag_gp import DragGP
from foilprint.models.autoencoder import MultiTaskShapeAE
from foilprint.models.flow import FiLMFlowNet
from foilprint.train_flow import N_OUT, FlowTrainConfig
from foilprint.train_shape import ShapeTrainConfig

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


def _write_entry(root: Path) -> None:
    """A stand-in for ``predict_test``'s output: untrained models of the real sizes and tiny predictions."""
    shape_cfg = ShapeTrainConfig()
    n_in = 4 * shape_cfg.n_per_side
    encoder = MultiTaskShapeAE(n_in=n_in)
    torch.save({"config": shape_cfg.model_dump(), "model": encoder.state_dict(),
                "norm": {"shape": (np.zeros(n_in), np.ones(n_in))}}, root / "shape_encoder.pt")
    cfg = FlowTrainConfig(epochs=625, points_per_case=8192, pool_points=131072, wall_fraction=0.1)
    flow = FiLMFlowNet(18, 18, N_OUT, cfg.width, cfg.depth, cfg.cond_hidden)
    train = [f"train{i}" for i in range(10)]
    torch.save({"config": cfg.model_dump(), "model": flow.state_dict(), "train_cases": train}, root / "model.pt")
    DragGP(np.zeros(18), np.ones(18), 0.0, 1.0, np.zeros(20), np.zeros((10, 18)), np.zeros(10)).save(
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
    for i, name in enumerate(splits.evaluation_cases("full")):
        np.savez(root / "predictions" / f"{name}.npz", internal_points=np.zeros((50 + i, 2)),
                 airfoil_points=np.zeros((10, 2)))


def _run(root: Path, sacct: Path) -> dict[str, Any]:
    return submission.run_submission(root, submission.SWEEP_CONFIG, sacct, "foilprint-test-v1", "A Person",
                                     "An Institution", "CC-BY-4.0", root / "cache", log=lambda _: None)


def test_entry_files_match_fluidsbench_schemas(tmp_path: Path, sacct: Path) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    _write_entry(tmp_path)
    _run(tmp_path, sacct)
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
    assert [r["case_id"] for r in rows] == splits.evaluation_cases("full")

    for stage in config["participant"]["methodology"]["training"]["stages"]:
        assert len(stage["random_seeds"]) == stage["run_count"]  # FluidsBench wants one seed per run
    arch = config["participant"]["methodology"]["architecture"]
    assert arch["total_parameter_count"] == sum(c["parameter_count"] for c in arch["components"]) == 1_080_128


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
