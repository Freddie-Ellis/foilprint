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
# TODO: set from time_steps.slurm (more cores help until the step time stops falling).
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
# TODO: set from time_steps.slurm's estimate for the longest candidate, plus margin.
#SBATCH --time=12:00:00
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
