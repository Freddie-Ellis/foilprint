#!/bin/bash
# Environment shared by the foilprint scripts on Iridis. Source it, then call what you need:
#     source hpc/env.sh
#     load_python        # the .venv-hpc environment made by hpc/setup.sh
# Also sets repo_root, and exports FOILPRINT_DATA unless it is already set. It needs ~45 GB for one panel count
# (14 GB unzipped dataset, 10 GB zip until deleted, 7.8 GB flow cache at 150 per side and 7.8 GB at the model's
# count, 3.3 GB nearest-wall cache), plus ~11 GB for each further panel count a sweep uses.

repo_root="$(git -C "$(dirname "${BASH_SOURCE[0]}")" rev-parse --show-toplevel)"

# TODO: confirm the scratch path on Iridis (and its purge policy); caches can be rebuilt by the prepare job.
export FOILPRINT_DATA="${FOILPRINT_DATA:-/scratch/${USER}/foilprint-data}"

load_python() {
    local venv="${repo_root}/.venv-hpc"
    if [ ! -f "${venv}/python_module" ]; then
        echo "No Python environment at ${venv}; run 'bash hpc/setup.sh' on the login node first." >&2
        return 1
    fi
    if ! command -v module > /dev/null 2>&1; then
        source /etc/profile > /dev/null 2>&1 || true
    fi
    local restore_u=0
    case $- in *u*) restore_u=1; set +u ;; esac  # module scripts (conda's especially) read unset variables
    module purge
    module load "$(cat "${venv}/python_module")"
    source "${venv}/bin/activate"
    [ "${restore_u}" = 1 ] && set -u
    return 0
}

print_environment() {
    echo "=== Environment ==="
    echo "Job ID:   ${SLURM_JOB_ID:-none}${SLURM_ARRAY_TASK_ID:+ (array task ${SLURM_ARRAY_TASK_ID})} on ${SLURM_JOB_NODELIST:-$(hostname)}"
    echo "CPUs:     ${SLURM_CPUS_PER_TASK:-?}   GPUs: ${CUDA_VISIBLE_DEVICES:-none}"
    # The exact CPU model is the submission's machine-recorded hardware identity (FluidsBench METHODOLOGY.md).
    echo "CPU:      $(lscpu 2>/dev/null | sed -n 's/^Model name:[[:space:]]*//p' | head -n 1) ($(lscpu 2>/dev/null | sed -n 's/^Socket(s):[[:space:]]*//p') sockets)"
    echo "Python:   $(command -v python) ($(python --version 2>&1))"
    echo "Torch:    $(python -c 'import torch; print(torch.__version__, "cuda" if torch.cuda.is_available() else "cpu only")')"
    echo "Commit:   $(git -C "${repo_root}" rev-parse --short HEAD 2>/dev/null || echo unknown)$(git -C "${repo_root}" diff --quiet 2>/dev/null || echo ' (uncommitted changes)')"
    echo "Data:     ${FOILPRINT_DATA}"
}
