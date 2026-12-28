"""k-fold sweep of flow-model settings, split into Slurm-sized steps.

One TOML file describes the sweep (see ``configs/flow_sweep_full.toml``).
Each step is run as

    python -m foilprint.flow_sweep <sweep.toml> <step>

with ``step`` one of:

* ``prepare``  build data caches and, if missing, the shape-encoder run
               (5-fold encoders + refit) the flow folds need. CPU job.
* ``count``    print the number of (candidate, fold) tasks, for ``sbatch --array``.
* ``task``     train and score one (candidate, fold); the task number comes from
               ``SLURM_ARRAY_TASK_ID``. Skips work that already finished, so
               resubmitting is safe. GPU job.
* ``collect``  average every candidate's fold scores, pick the best, write
               ``selection.json``.
* ``refit``    train the chosen candidate on all training cases.
* ``pack``     bundle the sweep for download: ``results/<run_name>-results.tar.gz``
               (scores, logs, configs, ``results.md``; small) and
               ``results/<run_name>-models.tar.gz`` (the trained models).

Candidates are compared on the FluidsBench overall score of their validation
folds (training cases only; see ``benchmark_score``).
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import sys
import tomllib
from pathlib import Path
from typing import Any

import numpy as np
import torch
from pydantic import BaseModel, ConfigDict, Field, model_validator

from . import paths, splits
from .cfd_loads import cfd_loads
from .flow_data import build_training_cache, build_wall_fields_cache
from .wall_forces import build_wall_force_cache
from .train_flow import CHECKPOINT_FILE, FlowTrainConfig, shape_fold_encoder, train_flow
from .train_shape import ShapeTrainConfig, run_shape_training

# The refit's copy of its shape encoder, next to its model.pt (``refit``; read by ``predict_test``).
SHAPE_ENCODER_FILE: str = "shape_encoder.pt"


class Candidate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str
    settings: dict[str, Any] = Field(default_factory=dict)  # FlowTrainConfig overrides


class SweepConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")

    split: splits.SplitId
    run_name: str  # results go to runs/flow/<run_name>/<candidate>/fold<i>
    shape_run: str  # runs/shape_ae/<shape_run>; built by `prepare` if missing
    k: int = 5
    fold_scheme: splits.FoldScheme = "random"
    final_model: bool = True  # `kaggle_sweep`: train the chosen candidate on every training case afterwards
    folds: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])
    base: dict[str, Any] = Field(default_factory=dict)  # FlowTrainConfig settings shared by all candidates
    shape_candidates: list[dict[str, Any]] = Field(default_factory=lambda: [{}])  # ShapeTrainConfig overrides
    candidates: list[Candidate]

    @model_validator(mode="after")
    def _check(self) -> SweepConfig:
        if not self.candidates:
            raise ValueError("a sweep needs at least one candidate")
        names = [c.name for c in self.candidates]
        if len(set(names)) != len(names):
            raise ValueError(f"candidate names must be unique: {names}")
        if any(not 0 <= f < self.k for f in self.folds):
            raise ValueError(f"folds must be in 0..{self.k - 1}")
        if self.fold_scheme == "aoa_ends" and self.k != 2:
            raise ValueError("the aoa_ends fold scheme needs k = 2")
        for c in self.candidates:
            self.flow_config(c)  # fails here, at load time, on any unknown or invalid setting
        for overrides in self.shape_candidates:
            ShapeTrainConfig(**{"split": self.split, "fold_scheme": self.fold_scheme, **overrides})
        return self

    def flow_config(self, candidate: Candidate) -> FlowTrainConfig:
        return FlowTrainConfig(**{"split": self.split, **self.base, **candidate.settings})

    def validation_cases(self, cases: list[str]) -> list[str]:
        """The training cases that at least one fold is scored on."""
        folds = splits.validation_folds(cases, self.k, ShapeTrainConfig().seed, self.fold_scheme)
        scored = {name for i in self.folds for name in folds[i][1]}
        return [name for name in cases if name in scored]

    @property
    def out_dir(self) -> Path:
        return paths.RUNS_DIR / "flow" / self.run_name

    @property
    def shape_dir(self) -> Path:
        return paths.RUNS_DIR / "shape_ae" / self.shape_run

    def tasks(self) -> list[tuple[Candidate, int]]:
        """Task i -> (candidate, fold), candidates outer, folds inner."""
        return [(c, f) for c in self.candidates for f in self.folds]


def load_sweep(path: Path) -> SweepConfig:
    with open(path, "rb") as f:
        return SweepConfig(**tomllib.load(f))


def _workers() -> int:
    return int(os.environ.get("SLURM_CPUS_PER_TASK", "4"))


# ----------------------------------------------------------------- steps


def prepare(sweep: SweepConfig, log: splits.Log = print) -> None:
    """Caches for every training case of the split, and the shape-encoder run."""
    build_caches(sweep, log)
    torch.set_num_threads(_workers())  # the cache workers ran one thread each (prepare.slurm)
    train_shape_run(sweep, log)


def build_caches(sweep: SweepConfig, log: splits.Log = print) -> None:
    """The cached inputs and targets of every training case of the split."""
    cases = splits.training_cases(paths.DATASET_ROOT, sweep.split)
    log(f"{sweep.split}: {len(cases)} training cases; data in {paths.DATA_DIR}")
    build_training_cache(paths.DATASET_ROOT, cases, sweep.split, paths.CACHE_DIR, workers=_workers(), log=log)
    for panels in sorted({sweep.flow_config(c).prior_panels for c in sweep.candidates}):
        build_training_cache(paths.DATASET_ROOT, cases, sweep.split, paths.CACHE_DIR, workers=_workers(), log=log,
                             panels=panels)
        if any(sweep.flow_config(c).nearest_wall_features and sweep.flow_config(c).prior_panels == panels
               for c in sweep.candidates):
            build_wall_fields_cache(cases, paths.CACHE_DIR, workers=_workers(), log=log, panels=panels)
    if any(sweep.flow_config(c).drag_projection for c in sweep.candidates):
        build_wall_force_cache(paths.DATASET_ROOT, cases, paths.CACHE_DIR, workers=_workers(), log=log)
    cfd_loads(paths.DATASET_ROOT, cases, sweep.split, paths.CACHE_DIR / f"cfd_loads_{sweep.split}.json", log)


def train_shape_run(sweep: SweepConfig, log: splits.Log = print) -> None:
    """The k-fold shape encoders the flow folds need, and their refit, unless they exist."""
    if (sweep.shape_dir / "final" / "model.pt").exists():
        log(f"shape run {sweep.shape_dir} already exists")
        return
    log(f"training the shape encoder ({sweep.k}-fold + refit) -> {sweep.shape_dir}")
    base = ShapeTrainConfig(split=sweep.split, fold_scheme=sweep.fold_scheme)
    run_shape_training(base, sweep.shape_candidates, k=sweep.k, run_name=sweep.shape_run, log=log)


def run_task(sweep: SweepConfig, task_id: int, log: splits.Log = print) -> dict[str, float] | None:
    """Train and score one (candidate, fold). Returns None if it had already finished."""
    tasks = sweep.tasks()
    if not 0 <= task_id < len(tasks):
        raise ValueError(f"task {task_id} out of range 0..{len(tasks) - 1}")
    candidate, fold = tasks[task_id]
    out_dir = sweep.out_dir / candidate.name / f"fold{fold}"
    if (out_dir / "metrics.json").exists():
        log(f"task {task_id} ({candidate.name}, fold {fold}) already finished: {out_dir}")
        return None

    cases = splits.training_cases(paths.DATASET_ROOT, sweep.split)
    shape_seed = int(json.loads((sweep.shape_dir / "final" / "config.json").read_text(encoding="utf-8"))["seed"])
    train_names, val_names = splits.validation_folds(cases, sweep.k, shape_seed, sweep.fold_scheme)[fold]
    encoder = shape_fold_encoder(sweep.shape_dir, fold, val_names)
    cfg = sweep.flow_config(candidate)
    log(f"task {task_id}: candidate {candidate.name} {candidate.settings}, fold {fold} -> {out_dir}")
    return train_flow(train_names, val_names, encoder, cfg, out_dir, paths.CACHE_DIR, paths.DATASET_ROOT, log=log)


SCORE_KEYS: tuple[str, ...] = (
    "bench_overall_score", "bench_field_score", "bench_force_score", "bench_diagnostic_score",
    "bench_surface_pressure_rel_l2", "bench_surface_wall_shear_rel_l2", "bench_flow_domain_velocity_rel_l2",
    "bench_flow_domain_pressure_rel_l2", "bench_cd_r2", "bench_cl_r2", "bench_velocity_profile_r2",
    "bench_proj_overall_score", "bench_proj_surface_pressure_rel_l2", "bench_proj_cd_r2", "val_gp_cdp_r2",
)
# A candidate is ranked by the better of its mean scores with and without the drag projection: ``predict_test``
# applies the projection only when it raised the mean, so that is the score of what would be submitted.
RANK_KEYS: tuple[str, ...] = ("bench_proj_overall_score", "bench_overall_score")


def collect(sweep: SweepConfig, log: splits.Log = print) -> dict[str, Any]:
    """Mean and std over folds for every candidate; the best complete one is chosen."""
    table: list[dict[str, Any]] = []
    for c in sweep.candidates:
        folds = [sweep.out_dir / c.name / f"fold{f}" / "metrics.json" for f in sweep.folds]
        done = [json.loads(p.read_text(encoding="utf-8")) for p in folds if p.exists()]
        row: dict[str, Any] = {"name": c.name, "settings": c.settings, "folds_done": len(done)}
        for key in SCORE_KEYS:
            values = [m[key] for m in done if key in m]
            if values:
                row[key] = {"mean": float(np.mean(values)), "std": float(np.std(values))}
        table.append(row)

    def rank(r: dict[str, Any]) -> float:
        return max(float(r[k]["mean"]) for k in RANK_KEYS if k in r)

    complete = [r for r in table if r["folds_done"] == len(sweep.folds) and "bench_overall_score" in r]
    chosen = max(complete, key=rank)["name"] if complete else None
    summary = {"split": sweep.split, "k": sweep.k, "folds": sweep.folds, "chosen": chosen, "candidates": table}
    sweep.out_dir.mkdir(parents=True, exist_ok=True)
    (sweep.out_dir / "selection.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    log(f"{'candidate':24s}{'folds':>7s}{'overall':>18s}{'+ drag proj.':>18s}{'wall shear %':>18s}{'Cd R2':>16s}")
    for r in table:
        def cell(key: str, width: int) -> str:
            return (f"{r[key]['mean']:.4g} +- {r[key]['std']:.2g}" if key in r else "-").rjust(width)
        log(f"{r['name']:24s}{r['folds_done']:>7d}{cell('bench_overall_score', 18)}{cell('bench_proj_overall_score', 18)}"
            f"{cell('bench_surface_wall_shear_rel_l2', 18)}{cell('bench_cd_r2', 16)}")
    log(f"chosen: {chosen}" if chosen else "no candidate has all folds finished yet")
    return summary


def refit(sweep: SweepConfig, log: splits.Log = print) -> dict[str, float]:
    """Train the chosen candidate on every training case with the refit encoder."""
    selection = json.loads((sweep.out_dir / "selection.json").read_text(encoding="utf-8"))
    if selection["chosen"] is None:
        raise RuntimeError("no candidate chosen yet; run `collect` after all folds finish")
    candidate = next(c for c in sweep.candidates if c.name == selection["chosen"])
    cases = splits.training_cases(paths.DATASET_ROOT, sweep.split)
    log(f"refit {candidate.name} on all {len(cases)} training cases")
    encoder = sweep.shape_dir / "final" / "model.pt"
    out_dir = sweep.out_dir / "final" / candidate.name
    metrics = train_flow(cases, None, encoder, sweep.flow_config(candidate), out_dir, paths.CACHE_DIR, log=log)
    # The submission needs the encoder too; model.pt only records its path on this machine. ``pack`` puts this
    # copy in the models archive, and ``predict_test`` checks it against the digest recorded here.
    shutil.copyfile(encoder, out_dir / SHAPE_ENCODER_FILE)
    digest = hashlib.sha256((out_dir / SHAPE_ENCODER_FILE).read_bytes()).hexdigest()
    (out_dir / "shape_encoder.json").write_text(
        json.dumps({"source": str(encoder), "sha256": digest}, indent=2), encoding="utf-8")
    return metrics


def results_markdown(sweep: SweepConfig, summary: dict[str, Any]) -> str:
    """A readable table of every candidate's mean +- std FluidsBench validation scores."""
    columns = [
        ("bench_overall_score", "Overall"), ("bench_proj_overall_score", "Overall + drag proj."),
        ("bench_proj_cd_r2", "Cd R2 + drag proj."), ("bench_surface_pressure_rel_l2", "Surf. p %"),
        ("bench_surface_wall_shear_rel_l2", "Wall shear %"), ("bench_flow_domain_velocity_rel_l2", "Velocity %"),
        ("bench_flow_domain_pressure_rel_l2", "Pressure %"), ("bench_cd_r2", "Cd R2"), ("bench_cl_r2", "Cl R2"),
        ("bench_velocity_profile_r2", "Profiles R2"),
    ]
    lines = [
        f"# Sweep `{sweep.run_name}` ({sweep.split})",
        "",
        f"FluidsBench score on validation folds (training cases), mean +- std over folds {sweep.folds} "
        f"of {sweep.k}. Not the official test-set score.",
        "",
        "| Candidate | Settings | Folds | " + " | ".join(label for _, label in columns) + " |",
        "|---|---|---|" + "---|" * len(columns),
    ]
    for row in summary["candidates"]:
        mark = " **(chosen)**" if row["name"] == summary["chosen"] else ""
        cells = [
            f"{row[key]['mean']:.4g} ± {row[key]['std']:.2g}" if key in row else "–" for key, _ in columns
        ]
        settings = ", ".join(f"{k}={v}" for k, v in row["settings"].items()) or "base"
        lines.append(f"| {row['name']}{mark} | {settings} | {row['folds_done']}/{len(sweep.folds)} | "
                     + " | ".join(cells) + " |")
    lines += ["", f"Base settings: {sweep.base or 'defaults'}"]
    return "\n".join(lines) + "\n"


def pack(sweep: SweepConfig, log: splits.Log = print) -> tuple[Path, Path]:
    """Write ``results.md`` and two archives under ``<repo>/results/`` for download."""
    import tarfile

    summary = collect(sweep, log=lambda _: None)
    (sweep.out_dir / "results.md").write_text(results_markdown(sweep, summary), encoding="utf-8")
    dest = paths.REPO / "results"
    dest.mkdir(exist_ok=True)
    small = dest / f"{sweep.run_name}-results.tar.gz"
    models = dest / f"{sweep.run_name}-models.tar.gz"
    # A running task's checkpoint is training state, not a result.
    files = sorted(p for p in sweep.out_dir.rglob("*")
                   if p.is_file() and p.name != CHECKPOINT_FILE and p.suffix != ".tmp")
    with tarfile.open(small, "w:gz") as tar:
        for p in files:
            if p.suffix != ".pt":
                tar.add(p, arcname=p.relative_to(sweep.out_dir.parent).as_posix())
    with tarfile.open(models, "w:gz") as tar:
        for p in files:
            if p.suffix == ".pt":
                tar.add(p, arcname=p.relative_to(sweep.out_dir.parent).as_posix())
    for path in (small, models):
        log(f"{path} ({path.stat().st_size / 1e6:.1f} MB)")
    return small, models


def main(argv: list[str]) -> None:
    usage = "usage: python -m foilprint.flow_sweep <sweep.toml> <prepare|count|task|collect|refit|pack> [task id]"
    if len(argv) < 2:
        raise SystemExit(usage)
    sweep, step = load_sweep(Path(argv[0])), argv[1]
    if step == "prepare":
        prepare(sweep)
    elif step == "count":
        print(len(sweep.tasks()))
    elif step == "task":
        task_id = argv[2] if len(argv) > 2 else os.environ.get("SLURM_ARRAY_TASK_ID")
        if task_id is None:
            raise SystemExit("task needs SLURM_ARRAY_TASK_ID or a task id argument")
        run_task(sweep, int(task_id))
    elif step == "collect":
        collect(sweep)
    elif step == "refit":
        refit(sweep)
    elif step == "pack":
        pack(sweep)
    else:
        raise SystemExit(usage)


if __name__ == "__main__":
    main(sys.argv[1:])
