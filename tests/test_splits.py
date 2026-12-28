import json
from pathlib import Path

import pytest

from foilprint import splits
from foilprint.naming import parse_case_name

DATA = Path(__file__).resolve().parents[1] / "data" / "raw" / "Dataset"
needs_spec = pytest.mark.skipif(not splits.spec_root().exists(), reason="fluidsbench-submission not cloned")
needs_data = pytest.mark.skipif(not (DATA / "manifest.json").exists(), reason="AirfRANS dataset not downloaded")


@needs_spec
def test_only_open_splits_are_used() -> None:
    assert set(splits.open_splits()) == {"full", "scarce", "aoa_extrapolation"}
    assert len(splits.test_ids("full")) == 200
    assert splits.test_ids("full") == splits.test_ids("scarce")
    assert len(splits.test_ids("aoa_extrapolation")) == 196
    with pytest.raises(ValueError):
        splits.test_ids("reynolds_extrapolation")


@needs_spec
def test_evaluation_cases_keep_the_official_order() -> None:
    cases = splits.evaluation_cases("full")
    listed = json.loads(splits.open_splits()["full"].read_text(encoding="utf-8"))["case_ids"]
    assert cases == listed and len(set(cases)) == 200
    assert set(cases) == splits.test_ids("full")
    with pytest.raises(ValueError):
        splits.evaluation_cases("reynolds_extrapolation")


@needs_spec
@needs_data
@pytest.mark.parametrize("split, n", [("full", 800), ("scarce", 200), ("aoa_extrapolation", 804)])
def test_training_cases_are_clean(split: str, n: int) -> None:
    train = splits.training_cases(DATA, split)
    assert len(train) == n
    assert not set(train) & splits.test_ids(split)


@needs_spec
def test_guard_catches_leak(tmp_path: Path) -> None:
    test_case = sorted(splits.test_ids("full"))[0]
    (tmp_path / "manifest.json").write_text(json.dumps({"full_train": [test_case]}))
    with pytest.raises(splits.LeakageError):
        splits.training_cases(tmp_path, "full")


def test_kfold_covers_every_case_once() -> None:
    ids = [f"case{i}" for i in range(23)]
    folds = splits.kfold(ids, k=5, seed=1)
    assert len(folds) == 5
    vals = [v for _, v in folds]
    assert sorted(c for v in vals for c in v) == sorted(ids)
    for train, val in folds:
        assert not set(train) & set(val) and len(train) + len(val) == len(ids)
    assert folds == splits.kfold(list(reversed(ids)), k=5, seed=1)
    with pytest.raises(ValueError):
        splits.kfold(ids, k=1)


def test_dev_split_is_deterministic() -> None:
    ids = [f"case{i}" for i in range(100)]
    a = splits.dev_split(ids, 0.1, seed=3)
    assert a == splits.dev_split(list(reversed(ids)), 0.1, seed=3)
    assert len(a[1]) == 10 and not set(a[0]) & set(a[1])


def test_aoa_end_folds_hold_out_both_ends_with_a_matched_control() -> None:
    ids = [f"airFoil2D_SST_50.0_{i / 20 - 5:.3f}_2.0_4.0_12.0" for i in range(400)]  # -5 to 14.95 degrees
    (middle, ends), (control, others) = splits.validation_folds(ids, 2, 0, "aoa_ends")
    assert all(0 <= parse_case_name(c).aoa_deg <= 10 for c in middle)
    assert not any(0 <= parse_case_name(c).aoa_deg <= 10 for c in ends)
    assert sorted(middle + ends) == sorted(ids)
    assert len(control) == len(middle) and len(others) == splits.AOA_CONTROL_VAL
    assert not set(control) & set(others)
    assert {c for c in control} & set(ends)  # the control sees the ends' angles
    with pytest.raises(ValueError):
        splits.validation_folds(ids, 5, 0, "aoa_ends")
    assert splits.validation_folds(ids, 5, 3) == splits.kfold(ids, 5, 3)
