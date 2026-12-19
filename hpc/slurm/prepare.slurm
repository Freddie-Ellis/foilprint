#!/bin/bash
# Build the data caches and the shape-encoder run a sweep needs. Submitted by hpc/submit_sweep.sh, or alone:
#     sbatch hpc/slurm/prepare.slurm configs/flow_sweep_full.toml
# CPU only. Skips anything already built, so it is quick on a second sweep of the same split.

#SBATCH --job-name=fp_prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=32
#SBATCH --mem=64G
# The first run reads all 800 meshes, derives the prior for each panel count in the sweep, builds the nearest-wall
# caches (~2.5 h for one panel count on the laptop's 4 cores) and trains the 5-fold shape encoders + refit.
# TODO: lower once the first prepare log shows how long it takes on 32 cores.
#SBATCH --time=08:00:00
#SBATCH --output=slurm-%j-prepare.out

set -euo pipefail
config="${1:?usage: sbatch hpc/slurm/prepare.slurm <sweep.toml>}"
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
load_python
export PYTHONUNBUFFERED=1
export OMP_NUM_THREADS="$SLURM_CPUS_PER_TASK"
print_environment
exec python -m foilprint.flow_sweep "${config}" prepare
