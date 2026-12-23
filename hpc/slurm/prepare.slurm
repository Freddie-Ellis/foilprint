#!/bin/bash
# Build the data caches and the shape-encoder run a sweep needs. Submitted by hpc/submit_sweep.sh, or alone:
#     sbatch hpc/slurm/prepare.slurm configs/flow_sweep_full.toml
# CPU only. Skips anything already built, so it is quick on a second sweep of the same split.

#SBATCH --job-name=fp_prepare
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
# 32 workers peaked at 23 GB (job 5344285); twice the workers, twice the headroom.
#SBATCH --mem=128G
# The first run reads all 800 meshes, derives the prior for each panel count in the sweep, builds the nearest-wall
# caches and trains the 5-fold shape encoders + refit. Job 5344285 (32 cores, 19 Dec 2026; its workers were
# oversubscribed, ~32 threads each) reached nearest-wall case 700/800 at 300 panels in 8 h, before any of the
# 600-panel caches. TODO: lower once a full prepare log shows how long it takes.
#SBATCH --time=24:00:00
#SBATCH --output=slurm-%j-prepare.out

set -euo pipefail
config="${1:?usage: sbatch hpc/slurm/prepare.slurm <sweep.toml>}"
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
load_python
export PYTHONUNBUFFERED=1
# One maths thread per cache worker (the workers are the parallelism); prepare raises PyTorch's thread count
# for the shape-encoder training.
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
print_environment
exec python -m foilprint.flow_sweep "${config}" prepare
