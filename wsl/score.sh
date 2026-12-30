#!/bin/bash
# The official FluidsBench evaluation, in WSL (its tools need Linux). From PowerShell, one step at a time:
#     wsl -d Ubuntu-24.04 bash /mnt/c/dev/foilprint/wsl/score.sh setup      # clone, environment, 1.5 GB reference data
#     wsl -d Ubuntu-24.04 bash /mnt/c/dev/foilprint/wsl/score.sh validate   # checks the predictions; no score
#     wsl -d Ubuntu-24.04 bash /mnt/c/dev/foilprint/wsl/score.sh evaluate   # THE score: once, for the final model only
#     wsl -d Ubuntu-24.04 bash /mnt/c/dev/foilprint/wsl/score.sh package    # builds and verifies the result folder
# For another entry, add `full_v2`, `scarce`, `scarce_v2` or `aoa_extrapolation` after the step (validate, evaluate, package); without it the
# entry is the first `full` one.
# Each step can be repeated if it is interrupted; evaluate resumes the cases it has finished.

set -euo pipefail
step="${1:?usage: score.sh setup|validate|evaluate|package [full|full_v2|scarce|scarce_v2|aoa_extrapolation]}"
name="${2:-full}"
# As in predict_test.py (FINAL_MODELS). Each entry has its own folders, so one never overwrites the other.
case "${name}" in
    full) run="full-sweep2"; entry="my-entry"; work="work/foilprint"; id="full-v1" ;;
    full_v2) run="full-sweep3"; entry="my-entry-full-v2"; work="work/foilprint-full-v2"; id="full-v2" ;;
    scarce) run="scarce-sweep1"; entry="my-entry-scarce"; work="work/foilprint-scarce"; id="scarce-v1" ;;
    scarce_v2) run="scarce-sweep2"; entry="my-entry-scarce-v2"; work="work/foilprint-scarce-v2"; id="scarce-v2" ;;
    aoa_extrapolation) run="aoa-final1"; entry="my-entry-aoa"; work="work/foilprint-aoa"; id="aoa-extrapolation-v1" ;;
    *) echo "unknown entry: ${name}" >&2; exit 1 ;;
esac
foilprint="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
source_entry="${foilprint}/runs/submission/${run}"
dataset="${foilprint}/data/raw/Dataset"
submission_id="foilprint-${id}"  # as in src/foilprint/submission.py
tools="${HOME}/fluidsbench-submission"
venv="${HOME}/fb-venv"

if [ "${step}" = setup ]; then
    [ -d "${tools}" ] || git clone https://github.com/FluidsBench/fluidsbench-submission.git "${tools}"
    [ -x "${venv}/bin/python" ] || python3 -m venv "${venv}"
    cd "${tools}"
    "${venv}/bin/python" -m pip install --quiet -r requirements-airfrans-participant.txt
    "${venv}/bin/python" scripts/airfrans.py fetch-support --destination support/airfrans
    echo "Setup done."
    exit 0
fi

cd "${tools}"
source "${venv}/bin/activate"
case "${step}" in
    validate)
        mkdir -p "${entry}/predictions"
        cp "${source_entry}"/{entry.json,package-config.json,discretization-cases.jsonl} "${entry}/"
        cp "${source_entry}"/predictions/*.npz "${entry}/predictions/"
        python scripts/airfrans.py validate-entry "${entry}" --dataset-root "${dataset}" --support-root support/airfrans
        ;;
    evaluate)
        python scripts/airfrans.py evaluate-entry "${entry}" --dataset-root "${dataset}" \
            --support-root support/airfrans --output "${work}" --resume
        ;;
    package)
        cp "${source_entry}"/{package-config.json,discretization-cases.jsonl} "${entry}/"
        python scripts/airfrans.py package --evaluation-root "${work}/evaluation" \
            --config "${entry}/package-config.json" --discretization-cases "${entry}/discretization-cases.jsonl" \
            --output "submissions/airfrans/${submission_id}"
        python scripts/airfrans.py verify-package "submissions/airfrans/${submission_id}"
        ;;
    *) echo "unknown step: ${step}" >&2; exit 1 ;;
esac
