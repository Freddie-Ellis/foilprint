"""Training-case lists with a guard against touching FluidsBench test cases.

FluidsBench rules: public evaluation (test) cases may be used only to compute
the final submitted result, never for fitting, selection, tuning or
normalisation statistics. Everything here returns training cases only and
refuses to run if any of them is an official test case.
"""

from __future__ import annotations

import json
import os
import random
from collections.abc import Callable
from pathlib import Path
from typing import Literal

SplitId = Literal["full", "scarce", "aoa_extrapolation"]
Log = Callable[[str], None]

# AirfRANS manifest task name for each FluidsBench split.
TASKS: dict[str, str] = {"full": "full", "scarce": "scarce", "aoa_extrapolation": "aoa"}

_DEFAULT_SPEC = Path(__file__).resolve().parents[3] / "fluidsbench-submission" / "benchmark-specs" / "airfrans"


class LeakageError(RuntimeError):
    """A training list contains an official FluidsBench test case."""


def spec_root() -> Path:
    return Path(os.environ.get("FLUIDSBENCH_AIRFRANS_SPEC", _DEFAULT_SPEC))


def load_manifest(dataset_root: str | Path) -> dict[str, list[str]]:
    with open(Path(dataset_root) / "manifest.json", encoding="utf-8") as f:
        return json.load(f)


def open_splits(spec: str | Path | None = None) -> dict[str, Path]:
    """Split id -> case-list file for the splits open for submission.

    Read from submission-spec.json, so closed splits (Reynolds) are left out.
    """
    root = Path(spec or spec_root())
    sub = json.loads((root / "submission-spec.json").read_text(encoding="utf-8"))
    return {s["id"]: root / s["index_file"] for s in sub["splits"]}


def test_ids(split: str, spec: str | Path | None = None) -> set[str]:
    """Official FluidsBench evaluation case ids for one open split."""
    files = open_splits(spec)
    if split not in files:
        raise ValueError(f"{split!r} is not an open split: {sorted(files)}")
    return set(json.loads(files[split].read_text(encoding="utf-8"))["case_ids"])


def evaluation_cases(split: str, spec: str | Path | None = None) -> list[str]:
    """Official FluidsBench test cases of one open split, in the split file's order.

    For writing the final submission's predictions only (``predict_test``):
    geometry and the case name may be read for these cases, never their flow
    fields, and nothing computed from them may feed back into training or selection.
    """
    files = open_splits(spec)
    if split not in files:
        raise ValueError(f"{split!r} is not an open split: {sorted(files)}")
    return list(json.loads(files[split].read_text(encoding="utf-8"))["case_ids"])


def training_cases(dataset_root: str | Path, split: str, spec: str | Path | None = None) -> list[str]:
    """Official training cases for a FluidsBench split, checked against its test cases.

    Splits overlap: e.g. some ``full`` training cases are ``aoa_extrapolation``
    test cases. A model trained for one split must not be reused for another.
    """
    if split not in TASKS:
        raise ValueError(f"split must be one of {list(TASKS)}")
    train = load_manifest(dataset_root)[f"{TASKS[split]}_train"]
    leaked = set(train) & test_ids(split, spec)
    if leaked:
        raise LeakageError(f"{len(leaked)} {split} training cases are {split} test cases, e.g. {sorted(leaked)[0]}")
    return list(train)


def kfold(case_ids: list[str], k: int = 5, seed: int = 0) -> list[tuple[list[str], list[str]]]:
    """Deterministic k-fold (train, validation) pairs over training cases.

    Every case is in exactly one validation fold, so all of them are used
    for both training and validation across the k runs.
    """
    if not 2 <= k <= len(case_ids):
        raise ValueError(f"k must be between 2 and {len(case_ids)}, got {k}")
    ids = sorted(case_ids)
    random.Random(seed).shuffle(ids)
    folds = [ids[i::k] for i in range(k)]
    return [([c for j, f in enumerate(folds) if j != i for c in f], folds[i]) for i in range(k)]


def dev_split(case_ids: list[str], val_fraction: float = 0.1, seed: int = 0) -> tuple[list[str], list[str]]:
    """Deterministic train/validation split of training cases for model selection."""
    ids = sorted(case_ids)
    random.Random(seed).shuffle(ids)
    n_val = max(1, round(len(ids) * val_fraction))
    return ids[n_val:], ids[:n_val]
