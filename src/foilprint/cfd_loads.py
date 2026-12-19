"""CFD lift and drag coefficients per case, cached to disk.

Only ever computed for training cases: ``cfd_loads`` refuses any case that is
a test case of the given FluidsBench split.
"""

from __future__ import annotations

import json
from collections.abc import Callable
from pathlib import Path

import numpy as np

from . import splits


def _compute(dataset_root: Path, name: str) -> tuple[float, float]:
    import airfrans as af  # heavy import; only needed when filling the cache

    sim = af.Simulation(root=str(dataset_root), name=name)
    drag, lift = sim.force_coefficient()  # each is (total, pressure part, viscous part)
    return float(np.ravel(lift)[0]), float(np.ravel(drag)[0])


def cfd_loads(
    dataset_root: str | Path,
    names: list[str],
    split: str,
    cache_path: str | Path,
    log: Callable[[str], None] = print,
) -> dict[str, tuple[float, float]]:
    """Return ``{case: (Cl, Cd)}``, reading the cache and filling any gaps."""
    leaked = set(names) & splits.test_ids(split)
    if leaked:
        raise splits.LeakageError(f"refusing CFD loads for {len(leaked)} {split} test cases")
    cache_path = Path(cache_path)
    cache: dict[str, list[float]] = {}
    if cache_path.exists():
        cache = json.loads(cache_path.read_text(encoding="utf-8"))
    missing = [n for n in names if n not in cache]
    for i, name in enumerate(missing, 1):
        cache[name] = list(_compute(Path(dataset_root), name))
        if i % 25 == 0 or i == len(missing):
            log(f"CFD loads: {i}/{len(missing)} cases read")
            cache_path.parent.mkdir(parents=True, exist_ok=True)
            cache_path.write_text(json.dumps(cache), encoding="utf-8")
    return {n: (cache[n][0], cache[n][1]) for n in names}
