#!/bin/bash
# Measure training speed on an Iridis CPU node before running a sweep (about 10-20 minutes, no dataset needed):
#     sbatch hpc/slurm/time_steps.slurm
# Prints ms per training step and estimated hours per task for each candidate in configs/flow_sweep_full.toml,
# at 8, 16, 32 and 64 threads. Use it to set --cpus-per-task and --time in flow_task.slurm and refit.slurm.

#SBATCH --job-name=fp_time
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=slurm-%j-time_steps.out

set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source hpc/env.sh
load_python
export PYTHONUNBUFFERED=1
print_environment
exec python -c "
import foilprint.time_steps as t
t.THREAD_COUNTS = [8, 16, 32, 64]
t.run_time_steps()
"
