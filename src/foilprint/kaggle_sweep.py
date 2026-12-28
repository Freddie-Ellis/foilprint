"""Run a whole sweep in one Kaggle session: shape encoders, flow folds, selection, then the final model if wanted.

Edit the settings block below, then run (on Kaggle, the sweep notebooks in ``kaggle/`` do this):

    python -m foilprint.kaggle_sweep

The folds run side by side, one per GPU, and are scored on their validation cases (official training cases). The best
candidate is then trained on every training case by ``final_training``, alone on one GPU, so its recorded time is clean
(unless the sweep sets ``final_model = false``).
Finished folds are skipped when it is run again in the same folder.
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from pathlib import Path

import torch

from . import paths, splits
from .benchmark_score import aggregate, score_case
from .final_training import run_final_training
from .flow_sweep import SweepConfig, collect, load_sweep, results_markdown, train_shape_run

# ------------------------------------------------------------ settings
# The notebooks name their sweep in FOILPRINT_SWEEP; the default is the `scarce` one.
SWEEP_CONFIG: Path = paths.REPO / "configs" / os.environ.get("FOILPRINT_SWEEP", "flow_sweep_scarce.toml")
# No fold starts later than this, so that the final training still fits in Kaggle's 12-hour session. A candidate with
# missing folds cannot be chosen.
LAST_FOLD_START_H: float = 7.5
# ---------------------------------------------------------------------

RunTask = Callable[[int, int], None]  # (task number, GPU number)


def check_scoring(sweep: SweepConfig, log: splits.Log = print) -> None:
    """Score two training cases' own CFD fields, which must give a perfect result.

    Run before any training: it fails at once if this machine lacks something the fold scores need.
    """
    import airfrans as af

    scored = []
    for name in sweep.validation_cases(splits.training_cases(paths.DATASET_ROOT, sweep.split))[:2]:
        sim = af.Simulation(root=str(paths.DATASET_ROOT), name=name)
        scored.append(score_case(paths.DATASET_ROOT, name, sim.velocity.copy(), sim.pressure[:, 0].copy(),
                                 sweep.split, paths.CACHE_DIR))
    score = aggregate(scored)["overall_score"]
    if abs(score - 100.0) > 0.01:
        raise RuntimeError(f"the CFD fields themselves score {score:.3f}, not 100: scoring is broken here")
    log("scoring check passed")


def run_on_gpus(n_tasks: int, n_gpus: int, run_task: RunTask, may_start: Callable[[], bool]) -> list[int]:
    """Run tasks in order, one at a time on each GPU; returns the tasks never started.

    No new task starts once ``may_start`` is false or a task has failed; the first failure is raised at the end.
    """
    waiting: queue.SimpleQueue[int] = queue.SimpleQueue()
    for task in range(n_tasks):
        waiting.put(task)
    errors: list[Exception] = []

    def worker(gpu: int) -> None:
        while may_start() and not errors:
            try:
                task = waiting.get_nowait()
            except queue.Empty:
                return
            try:
                run_task(task, gpu)
            except Exception as error:  # re-raised below, once the other GPU's task has finished
                errors.append(error)

    threads = [threading.Thread(target=worker, args=(gpu,)) for gpu in range(n_gpus)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if errors:
        raise errors[0]
    return [waiting.get_nowait() for _ in range(waiting.qsize())]


def task_runner(sweep_config: Path, n_gpus: int, log: splits.Log = print) -> RunTask:
    """Runs one fold as its own process that sees one GPU, passing its output on with the task number in front."""
    threads = str(max(1, (os.cpu_count() or 1) // n_gpus))

    def run(task: int, gpu: int) -> None:
        env = {**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu), "OMP_NUM_THREADS": threads, "PYTHONUNBUFFERED": "1"}
        command = [sys.executable, "-m", "foilprint.flow_sweep", str(sweep_config), "task", str(task)]
        with subprocess.Popen(command, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
                              encoding="utf-8", errors="replace") as process:
            assert process.stdout is not None
            for line in process.stdout:
                if "checkpoint at epoch" not in line:
                    log(f"[{task}] {line.rstrip()}")
        if process.returncode:
            raise RuntimeError(f"task {task} stopped with exit code {process.returncode} (-9: out of memory)")

    return run


def run_kaggle_sweep(
    sweep_config: Path = SWEEP_CONFIG, last_fold_start_h: float = LAST_FOLD_START_H, log: splits.Log = print,
) -> None:
    start = time.time()
    sweep = load_sweep(sweep_config)
    n_gpus = torch.cuda.device_count()
    if n_gpus == 0:
        raise RuntimeError("no GPU: set the notebook's accelerator to GPU T4 x2")
    check_scoring(sweep, log)
    train_shape_run(sweep, log)

    n_tasks = len(sweep.tasks())
    log(f"{n_tasks} folds on {n_gpus} GPUs")
    left = run_on_gpus(n_tasks, n_gpus, task_runner(sweep_config, n_gpus, log),
                       lambda: time.time() - start < last_fold_start_h * 3600)
    if left:
        log(f"out of time: tasks {left} were not started")
    summary = collect(sweep, log)
    (sweep.out_dir / "results.md").write_text(results_markdown(sweep, summary), encoding="utf-8")
    if summary["chosen"] is None:
        raise RuntimeError("no candidate finished all its folds, so there is nothing to train")
    log(f"folds done after {(time.time() - start) / 3600:.2f} h")
    if sweep.final_model:
        run_final_training(sweep_config, log=log)


if __name__ == "__main__":
    run_kaggle_sweep()
