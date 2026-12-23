#!/bin/bash
# Train and score one (candidate, fold) of a sweep; an array job runs them all. Submitted by hpc/submit_sweep.sh, or:
#     sbatch --array=0-24 hpc/slurm/flow_task.slurm configs/flow_sweep_full.toml   (count: flow_sweep <config> count)
# Each task writes runs/flow/<run_name>/<candidate>/fold<i>/ and skips itself if that already finished,
# so resubmitting the whole array only redoes failed or missing tasks.
#
# CPU only (no GPU partition on this account). PyTorch uses OMP_NUM_THREADS = the cores below.
# Run hpc/slurm/time_steps.slurm first: it measures the step time on a node and prints what each task will take.

#SBATCH --job-name=fp_flow
# To use the scavenger partition (as RLGustControl's learner does), uncomment these two lines.
##SBATCH --partition=scavenger
##SBATCH --qos=scavenger
#SBATCH --nodes=1
#SBATCH --ntasks=1
# From time_steps.slurm on red6084 (19 Dec 2026): 8 threads 548-570 ms/step, 16: 447-476, 32: 392-441, 64: 557-958.
# 16 is the best use of a node (batch nodes have 192 cores and 770 GB, so twelve tasks fit; 32 is only ~1.1x faster).
#SBATCH --cpus-per-task=16
#SBATCH --mem=48G
# Sweep full-sweep2 (20 Dec 2026), ten tasks per node: finished tasks took 7.4-9.9 h; the slowest paced ~110 s/epoch
# over its first 125 epochs and ~62 s/epoch after, about 13 h in all. Training checkpoints every 25 epochs, so a
# task that still hits the limit resumes where it stopped when the sweep is resubmitted.
#SBATCH --time=16:00:00
#SBATCH --output=slurm-%A_%a-flow.out

set -euo pipefail
config="${1:?usage: sbatch --array=0-N hpc/slurm/flow_task.slurm <sweep.toml>}"
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
load_python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
print_environment
exec python -m foilprint.flow_sweep "${config}" task
