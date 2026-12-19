#!/bin/bash
# After the flow array: average every candidate's fold scores, choose the best, and pack everything for download.
# Submitted by hpc/submit_sweep.sh; or by hand at any point (it packs whatever has finished so far):
#     sbatch hpc/slurm/collect.slurm configs/flow_sweep_full.toml
#
# Writes runs/flow/<run_name>/selection.json and results.md, and in results/:
#     <run_name>-results.tar.gz   scores, logs, configs, results.md (small)
#     <run_name>-models.tar.gz    the trained models
# Download them on your PC with hpc/download_results.ps1.

#SBATCH --job-name=fp_collect
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=slurm-%j-collect.out

set -euo pipefail
config="${1:?usage: sbatch hpc/slurm/collect.slurm <sweep.toml>}"
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
load_python
python -m foilprint.flow_sweep "${config}" collect
python -m foilprint.flow_sweep "${config}" pack
