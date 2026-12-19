"""Pressure lift and drag as fixed linear weights on the wall pressure.

airfrans (``Simulation.force``) integrates pressure force as

    F_p = sum_cells p_cell * n_cell * L_cell,   p_cell = point-to-cell average of the airfoil points

with the airfoil points' pressure copied from the internal mesh's wall nodes
(``reorganize``), then rotates F_p by the angle of attack and divides by
0.5 rho U^2. Every step is linear in the wall pressure, so per case

    Cd_p = g_drag . Cp_wall,   Cl_p = g_lift . Cp_wall

for one weight per internal wall node, in ``np.flatnonzero(surface)`` order
(the order of ``flow_data`` and the training pool). The weights are derived by
pushing an identity matrix through the same point-to-cell step airfrans uses,
so they match its pipeline. They depend on geometry and angle of attack only,
not on any CFD field.

Pressure drag is ~40% of Cd but carries almost all the data-only model's drag
error (docs/history.md), hence a loss on these integrals and the drag projection.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np

from . import splits
from .naming import parse_case_name

WALL_FORCE_VERSION: int = 1


def wall_force_weights(dataset_root: str | Path, name: str) -> np.ndarray:
    """(n_wall, 2) weights giving (Cd_p, Cl_p) from wall Cp, in internal wall-node order."""
    import pyvista as pv

    folder = Path(dataset_root) / name
    mesh = pv.read(folder / f"{name}_internal.vtu")
    airfoil = pv.read(folder / f"{name}_aerofoil.vtp")
    return wall_force_weights_from_meshes(name, mesh, airfoil)


def wall_force_weights_from_meshes(name: str, mesh: Any, airfoil: Any) -> np.ndarray:
    """``wall_force_weights`` from already-read meshes; reads geometry only (no CFD field)."""
    from airfrans.reorganize import reorganize

    sdf = -np.asarray(mesh.point_data["implicit_distance"], dtype=np.float64)
    wall_pos = np.asarray(mesh.points[sdf <= 0.0, :2], dtype=np.float64)
    n_wall, n_af = len(wall_pos), airfoil.n_points

    # Which internal wall node each airfoil point takes its pressure from.
    source = reorganize(wall_pos, np.asarray(airfoil.points[:, :2], dtype=np.float64),
                        np.arange(n_wall, dtype=np.float64)[:, None])[:, 0]
    source = np.rint(source).astype(np.int64)

    probe = airfoil.copy()
    probe.point_data.clear()
    probe.point_data["basis"] = np.eye(n_af)
    cells = probe.ptc(pass_point_data=False)
    average = np.asarray(cells.cell_data["basis"], dtype=np.float64)  # (n_cells, n_af)
    normals = np.asarray(airfoil.ptc(pass_point_data=False).cell_data["Normals"][:, :2], dtype=np.float64)
    length = np.asarray(airfoil.cell_data["Length"], dtype=np.float64)
    per_point = average.T @ (normals * length[:, None])  # (n_af, 2): F_p / (kinematic p) per airfoil point

    weights = np.zeros((n_wall, 2))
    np.add.at(weights, source, per_point)
    aoa = parse_case_name(name).aoa_rad
    rot = np.array([[np.cos(aoa), np.sin(aoa)], [-np.sin(aoa), np.cos(aoa)]])
    # F_p uses kinematic p = 0.5 U^2 Cp and the coefficient divides by 0.5 U^2, so the weights act on Cp directly.
    return weights @ rot.T


def weights_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / f"wallforce_v{WALL_FORCE_VERSION}" / f"{name}.npy"


def _build_one(args: tuple[str, str, str]) -> str:
    dataset_root, name, out = args
    path = Path(out)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, wall_force_weights(dataset_root, name))
    os.replace(tmp, path)
    return name


def build_wall_force_cache(
    dataset_root: str | Path, names: list[str], cache_dir: Path, workers: int = 4, log: splits.Log | None = None
) -> None:
    """Write weights for cases that lack them (geometry and angle only; no CFD fields are read)."""
    todo = [(str(dataset_root), n, str(weights_path(cache_dir, n))) for n in names if not weights_path(cache_dir, n).exists()]
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(_build_one, todo, chunksize=8), 1):
            if log is not None and (i % 100 == 0 or i == len(todo)):
                log(f"wall-force cache: {i}/{len(todo)} cases")


def load_weights(cache_dir: Path, name: str) -> np.ndarray:
    return np.load(weights_path(cache_dir, name))


def project_drag(cp_wall: np.ndarray, weights: np.ndarray, cd_p_target: float) -> np.ndarray:
    """Smallest (L2) change to wall Cp that sets its pressure drag to ``cd_p_target`` and keeps its pressure lift.

    ``weights`` (n_wall, 2) from ``wall_force_weights``; with G = weights.T,

        delta = G^T (G G^T)^-1 [cd_p_target - g_D . cp, 0]

    Fold 0 (160 validation airfoils, GP target): Cd R^2 0.751 -> 0.981 for a
    median change of 0.3% of |Cp| on the wall.
    """
    cp = np.asarray(cp_wall, dtype=np.float64)
    g = np.asarray(weights, dtype=np.float64)
    rhs = np.array([cd_p_target - g[:, 0] @ cp, 0.0])
    return cp + g @ np.linalg.solve(g.T @ g, rhs)
