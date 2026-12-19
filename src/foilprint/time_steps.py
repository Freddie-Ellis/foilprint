"""Measure flow-model training speed on this machine and estimate a sweep's cost.

Edit the settings block, then run:

    python -m foilprint.time_steps

For each network size and thread count it times training steps on random
data of the real shape (no dataset needed), then prints the estimated hours
per sweep task, so the Slurm core count and time limit can be set from a
measurement rather than a guess.
"""

from __future__ import annotations

import math
import time
from pathlib import Path

import torch

from .flow_sweep import load_sweep
from .models.flow import FiLMFlowNet
from .train_flow import FlowTrainConfig, feature_columns, flow_loss

# ------------------------------------------------------------ settings
SWEEP_CONFIG: Path = Path(__file__).resolve().parents[2] / "configs" / "flow_sweep_full.toml"
THREAD_COUNTS: list[int] = []  # empty -> just the current torch.get_num_threads()
N_TRAIN_CASES: int = 640  # one fold's training cases (800 for the refit)
STEPS_TO_TIME: int = 10
SCORING_MINUTES: float = 10.0  # TODO: measure on Iridis; ~10 min for 160 cases on the laptop
# ---------------------------------------------------------------------


def time_step(cfg: FlowTrainConfig, threads: int) -> float:
    """Seconds per training step for this config at this thread count."""
    torch.set_num_threads(threads)
    n_cond = 18
    n_features = len(feature_columns(cfg.drop_features, cfg.nearest_wall_features))
    net = FiLMFlowNet(n_features, n_cond, 4, cfg.width, cfg.depth, cfg.cond_hidden)
    opt = torch.optim.AdamW(net.parameters(), lr=cfg.lr)
    x = torch.randn(cfg.cases_per_step, cfg.points_per_case, n_features)
    c = torch.randn(cfg.cases_per_step, n_cond)
    y = torch.randn(cfg.cases_per_step, cfg.points_per_case, 4)
    wall = torch.zeros(cfg.cases_per_step, cfg.points_per_case, dtype=torch.bool)
    for i in range(STEPS_TO_TIME + 3):
        if i == 3:
            start = time.perf_counter()
        loss, _ = flow_loss(net(x, c), y, wall, cfg)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
    return (time.perf_counter() - start) / STEPS_TO_TIME


def run_time_steps(config_path: Path = SWEEP_CONFIG) -> None:
    sweep = load_sweep(config_path)
    threads = THREAD_COUNTS or [torch.get_num_threads()]
    steps_per_epoch = math.ceil(N_TRAIN_CASES / FlowTrainConfig().cases_per_step)
    print(f"{'candidate':22s}{'threads':>8s}{'ms/step':>10s}{'epochs':>8s}{'hours/task':>12s}")
    total = {t: 0.0 for t in threads}
    for cand in sweep.candidates:
        cfg = sweep.flow_config(cand)
        for t in threads:
            step = time_step(cfg, t)
            hours = (step * steps_per_epoch * cfg.epochs) / 3600 + SCORING_MINUTES / 60
            total[t] += hours * len(sweep.folds)
            print(f"{cand.name:22s}{t:>8d}{step * 1000:>10.0f}{cfg.epochs:>8d}{hours:>12.2f}")
    for t, h in total.items():
        print(f"whole sweep at {t} threads: ~{h:.0f} task-hours over {len(sweep.tasks())} tasks "
              "(training steps + scoring; excludes data loading and validation passes)")


if __name__ == "__main__":
    run_time_steps()
