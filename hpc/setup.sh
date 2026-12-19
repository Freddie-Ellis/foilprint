#!/bin/bash
# One-off setup on the Iridis LOGIN node (it downloads; compute nodes may have no internet):
#     bash hpc/setup.sh
# Safe to re-run: each step is skipped when already done. To rebuild the Python environment, delete .venv-hpc first.
#
# 1. .venv-hpc with Python 3.12 (pinned by the FluidsBench AirfRANS evaluator), PyTorch and this package.
# 2. The FluidsBench tools, cloned next to this repository (../fluidsbench-submission).
# 3. The AirfRANS dataset (10 GB zip, ~1,000 cases) into $FOILPRINT_DATA/raw/Dataset, checked against the
#    sizes and checksum the FluidsBench split files declare.

set -euo pipefail
source "$(dirname "$(realpath "$0")")/env.sh"

# CPU-only PyTorch: no GPU partition is available on this account. If one becomes available, use .../whl/cu126.
TORCH_INDEX="https://download.pytorch.org/whl/cpu"
DATASET_URL="https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip"
DATASET_BYTES=10029067577
MANIFEST_SHA256="3d1320005bcf3d94df80df2bf8338dd6ce6d394c6beafa14849b4ce1de7def13"
# Linux wheels for an offline install; used when this folder exists.
WHEELS="${HOME}/foilprint-wheels"

if ! command -v module > /dev/null 2>&1; then
    source /etc/profile > /dev/null 2>&1 || true
fi

# --- 1. Python environment
venv="${repo_root}/.venv-hpc"
if [ ! -f "${venv}/python_module" ]; then
    module purge
    python_module="$(module -t avail python 2>&1 | grep -E '^python/3\.12' | sort -V | tail -n 1)"
    if [ -z "${python_module}" ]; then
        echo "No python/3.12 module found; check 'module avail python' and edit this script." >&2
        exit 1
    fi
    module load "${python_module}"
    echo "Using ${python_module}: $(command -v python3) ($(python3 --version))"
    python3 -m venv "${venv}"
    source "${venv}/bin/activate"
    if [ -d "${WHEELS}" ]; then
        # Offline: wheels copied over by hand (see docs/hpc.md, "No internet on the login node").
        pip install --no-index --find-links "${WHEELS}" torch
        pip install --no-index --find-links "${WHEELS}" -e "${repo_root}"
    else
        pip install --upgrade pip
        pip install torch --index-url "${TORCH_INDEX}"
        pip install -e "${repo_root}"
    fi
    echo "${python_module}" > "${venv}/python_module"
fi
load_python
python -c "import torch, airfrans, pyvista, vtk, pydantic, foilprint; print('environment OK: torch', torch.__version__)"

# --- 2. FluidsBench tools
fluidsbench="$(dirname "${repo_root}")/fluidsbench-submission"
if [ ! -d "${fluidsbench}" ]; then
    git clone --depth 1 https://github.com/FluidsBench/fluidsbench-submission.git "${fluidsbench}"
fi

# --- 3. AirfRANS dataset
raw="${FOILPRINT_DATA}/raw"
mkdir -p "${raw}"
if [ ! -f "${raw}/Dataset/manifest.json" ]; then
    # Skip the download when a complete zip is already there (for example copied over with scp).
    if [ "$(stat -c %s "${raw}/Dataset.zip" 2>/dev/null || echo 0)" != "${DATASET_BYTES}" ]; then
        curl -L -C - --retry 5 --retry-delay 10 -o "${raw}/Dataset.zip" "${DATASET_URL}"
    fi
    actual="$(stat -c %s "${raw}/Dataset.zip")"
    if [ "${actual}" != "${DATASET_BYTES}" ]; then
        echo "Dataset.zip is ${actual} bytes, expected ${DATASET_BYTES}; re-run to resume the download." >&2
        exit 1
    fi
    unzip -q "${raw}/Dataset.zip" -d "${raw}"
fi
echo "${MANIFEST_SHA256}  ${raw}/Dataset/manifest.json" | sha256sum --check --quiet
echo "Dataset OK: $(find "${raw}/Dataset" -mindepth 1 -maxdepth 1 -type d | wc -l) cases in ${raw}/Dataset"
echo "You can delete ${raw}/Dataset.zip to save 10 GB."
