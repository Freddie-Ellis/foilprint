#!/bin/bash
# Submit a whole sweep on the Iridis login node, as three chained jobs:
#     prepare (CPU)  ->  one array task per (candidate, fold) (CPU)  ->  collect
#
#     bash hpc/submit_sweep.sh configs/flow_sweep_full.toml
#     bash hpc/submit_sweep.sh configs/flow_sweep_full.toml --dry-run     show the sbatch commands only
#
# The array starts only if prepare succeeded; collect + pack run once the array ends, even if some tasks failed.
# Array tasks that already finished skip themselves, so re-running this after a failure only redoes what is missing.

set -euo pipefail
source "$(dirname "$(realpath "$0")")/env.sh"
load_python
config="${1:?usage: bash hpc/submit_sweep.sh <sweep.toml> [--dry-run]}"
dry_run="${2:-}"
cd "${repo_root}"

n_tasks="$(python -m foilprint.flow_sweep "${config}" count)"
echo "${config}: ${n_tasks} (candidate, fold) tasks; data in ${FOILPRINT_DATA}"

submit() {
    if [ "${dry_run}" = "--dry-run" ]; then
        echo "sbatch $*" >&2
        echo "DRYRUN"
    else
        sbatch --parsable --export=ALL "$@"
    fi
}

prepare_id="$(submit hpc/slurm/prepare.slurm "${config}")"
array_id="$(submit --dependency=afterok:${prepare_id} --array=0-$((n_tasks - 1)) hpc/slurm/flow_task.slurm "${config}")"
# afterany: collect and pack even if some tasks failed, so whatever finished can be downloaded.
collect_id="$(submit --dependency=afterany:${array_id} hpc/slurm/collect.slurm "${config}")"
echo "prepare ${prepare_id} -> flow array ${array_id} (${n_tasks} tasks) -> collect + pack ${collect_id}"
echo "watch with: squeue -u \$USER   and   tail -f slurm-${array_id}_0-flow.out"
echo "results when done: results/$(python -c "import tomllib,sys; print(tomllib.load(open(sys.argv[1],'rb'))['run_name'])" "${config}")-results.tar.gz"
