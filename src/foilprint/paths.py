"""Where code, data, caches and runs live. One place, shared by every module.

Data can live outside the repository (e.g. on HPC scratch) by setting the
``FOILPRINT_DATA`` environment variable to a folder holding ``raw/Dataset``
and ``cache/``. Runs can be moved with ``FOILPRINT_RUNS``.
"""

from __future__ import annotations

import os
from pathlib import Path

REPO: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = Path(os.environ.get("FOILPRINT_DATA", REPO / "data"))
DATASET_ROOT: Path = DATA_DIR / "raw" / "Dataset"
CACHE_DIR: Path = DATA_DIR / "cache"
RUNS_DIR: Path = Path(os.environ.get("FOILPRINT_RUNS", REPO / "runs"))
