#!/bin/bash
# The official FluidsBench evaluation, in WSL (its tools need Linux). From PowerShell, one step at a time:
#     wsl -d Ubuntu-24.04 bash /mnt/c/dev/foilprint/wsl/score.sh setup      # clone, environment, 1.5 GB reference data
#     wsl -d Ubuntu-24.04 bash /mnt/c/dev/foilprint/wsl/score.sh validate   # checks the predictions; no score
#     wsl -d Ubuntu-24.04 bash /mnt/c/dev/foilprint/wsl/score.sh evaluate   # THE score: once, for the final model only
#     wsl -d Ubuntu-24.04 bash /mnt/c/dev/foilprint/wsl/score.sh package    # builds and verifies the result folder
# Each step can be repeated if it is interrupted; evaluate resumes the cases it has finished.

set -euo pipefail
step="${1:?usage: score.sh setup|validate|evaluate|package}"
foilprint="$(cd "$(dirname "$(realpath "$0")")/.." && pwd)"
source_entry="${foilprint}/runs/submission/full-sweep2"
dataset="${foilprint}/data/raw/Dataset"
submission_id="foilprint-full-v1"  # as in src/foilprint/submission.py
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
        mkdir -p my-entry/predictions
        cp "${source_entry}"/{entry.json,package-config.json,discretization-cases.jsonl} my-entry/
        cp "${source_entry}"/predictions/*.npz my-entry/predictions/
        python scripts/airfrans.py validate-entry my-entry --dataset-root "${dataset}" --support-root support/airfrans
        ;;
    evaluate)
        python scripts/airfrans.py evaluate-entry my-entry --dataset-root "${dataset}" \
            --support-root support/airfrans --output work/foilprint --resume
        ;;
    package)
        cp "${source_entry}"/{package-config.json,discretization-cases.jsonl} my-entry/
        python scripts/airfrans.py package --evaluation-root work/foilprint/evaluation \
            --config my-entry/package-config.json --discretization-cases my-entry/discretization-cases.jsonl \
            --output "submissions/airfrans/${submission_id}"
        python scripts/airfrans.py verify-package "submissions/airfrans/${submission_id}"
        ;;
    *) echo "unknown step: ${step}" >&2; exit 1 ;;
esac
