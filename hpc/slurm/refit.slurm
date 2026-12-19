#!/bin/bash
# Train the sweep's chosen candidate on all training cases (runs/flow/<run_name>/final/<candidate>/), then re-pack.
# Submit by hand once you have looked at results.md:
#     sbatch hpc/slurm/refit.slurm configs/flow_sweep_full.toml
# CPU only; same settings as flow_task.slurm (800 cases instead of 640, so allow ~25% longer).

#SBATCH --job-name=fp_refit
##SBATCH --partition=scavenger
##SBATCH --qos=scavenger
#SBATCH --nodes=1
#SBATCH --ntasks=1
# TODO: same core count as flow_task.slurm.
#SBATCH --cpus-per-task=32
#SBATCH --mem=48G
# TODO: set from time_steps.slurm's estimate x 1.25, plus margin.
#SBATCH --time=16:00:00
#SBATCH --output=slurm-%j-refit.out

set -euo pipefail
config="${1:?usage: sbatch hpc/slurm/refit.slurm <sweep.toml>}"
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
load_python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
export MKL_NUM_THREADS="$SLURM_CPUS_PER_TASK"
print_environment
python -m foilprint.flow_sweep "${config}" refit
python -m foilprint.flow_sweep "${config}" pack   # re-pack so the archives include the refit model
