"""Per-case mesh arrays for the flow model, with the panel-method prior.

Everything is dimensionless so cases at different speeds look alike:

* velocity  -> u / U_inf, v / U_inf
* pressure  -> Cp = p / (0.5 U_inf^2)        (kinematic gauge pressure, freestream 0)
* eddy visc -> log1p(nu_t / nu)              (auxiliary target only; not scored)

Inputs come only from geometry and the case name (mesh points, wall distance,
wall normals, AoA, Re, panel solution), so test cases can be read the same way
with ``with_targets=False``; their flow fields are never opened.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from collections.abc import Callable
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np
import torch
from scipy.spatial import cKDTree

from . import geometry, panel, splits
from .naming import NU, parse_case_name
from .wall_law import damping, surface_friction, wall_law_fields

# v2 adds the law-of-the-wall fields (yplus_est, bl_frac); v3 flips the wall normals to point out of the airfoil,
# which moves the wall-point pressure prior from inside the airfoil to just outside it; v4 adds ``near_wall``.
FLOW_CACHE_VERSION: int = 4
# Panels per side of the original caches, and the default of the ``panels`` arguments. Models choose their own
# count (FlowTrainConfig.prior_panels, now 300); other counts' caches are derived from these. 150 per side has a
# 3.6% median discretisation error in wall Cp against 600 per side, 300 has 1.5% (history.md, section 19).
PRIOR_PANELS_PER_SIDE: int = 150
SURFACE_OFFSET: float = 1e-5  # chord; wall points evaluate the prior just outside the wall
SDF_FLOOR: float = 1e-7  # chord; keeps log(wall distance) finite on the wall
YPLUS_FLOOR: float = 0.1  # keeps log(y+) finite on the wall

TARGET_NAMES: tuple[str, ...] = ("u", "v", "cp", "log_nut_ratio")
# New features go at the end: a model trained with fewer features uses the leading columns.
BASE_FEATURE_NAMES: tuple[str, ...] = (
    "x", "y", "wall_dist", "log10_wall_dist", "nx", "ny", "on_wall", "prior_u", "prior_v", "prior_cp",
    "log10_yplus_est", "bl_frac",
)
# The wall point nearest each mesh point, on the prior's panel outline (``nearest_wall_fields``): its outward
# normal, log10 curvature, signed surface position (0 at the leading edge, +1 / -1 at the trailing edge on the
# upper / lower side), and the panel method's Cp and tangential speed there. Unlike nx/ny, these are non-zero off
# the wall. Not stored in the flow cache: ``attach_wall_fields`` adds them from their own cache.
NEAREST_WALL_FEATURES: tuple[str, ...] = (
    "wall_nx", "wall_ny", "wall_log10_curv", "wall_s", "wall_cp", "wall_vt",
)
FEATURE_NAMES: tuple[str, ...] = BASE_FEATURE_NAMES + NEAREST_WALL_FEATURES
NEAR_WALL_FIELDS_VERSION: int = 1  # bump when nearest_wall_fields changes, so its cache is rebuilt
# Floor on curvature [1/chord] before log10: flat panels give 0. Mid-chord curvature is O(1) and the leading edge
# O(100), so 1e-2 sits well below both. TODO: check the feature's spread on fold 0 once computed.
CURVATURE_FLOOR: float = 1e-2
# ``smooth_prior_case``: off-wall points whose nearest wall point is beyond this |surface position| keep their prior,
# and the blend's width in local panel lengths (0.25, 0.5 and 1 gave field pressure errors of 19.98%, 20.17% and 20.64%
# on 24 training airfoils, against 20.14% unsmoothed).
SMOOTH_PRIOR_MAX_S: float = 0.99
SMOOTH_PRIOR_WIDTH: float = 0.5


@dataclass
class CaseArrays:
    name: str
    position: np.ndarray  # (N, 2) mesh points [chord]
    sdf: np.ndarray  # (N,) distance to the wall [chord], 0 on the wall
    normals: np.ndarray  # (N, 2) outward wall normals, 0 off the wall
    surface: np.ndarray  # (N,) bool, wall points
    prior: np.ndarray  # (N, 3) panel-method u/U, v/U, Cp
    yplus_est: np.ndarray  # (N,) y+ from the law-of-the-wall friction estimate
    bl_frac: np.ndarray  # (N,) law-of-the-wall damping of the panel velocity, 0 on the wall -> 1 outside the BL
    target: np.ndarray | None  # (N, 4) CFD u/U, v/U, Cp, log1p(nu_t/nu); None for prediction
    # (N,) bool, off-wall points sharing a mesh cell with a wall point. The scorer's wall shear is the mesh
    # velocity gradient at the wall, which uses only these points. None in caches older than v4.
    near_wall: np.ndarray | None = None
    # (N, len(NEAREST_WALL_FEATURES)) from ``attach_wall_fields``; None until attached.
    wall_fields: np.ndarray | None = None

    def features(self) -> np.ndarray:
        """Per-point network input, float32: (N, len(FEATURE_NAMES)) once the wall fields are attached, else the
        leading (N, len(BASE_FEATURE_NAMES))."""
        base = self.base_features()
        if self.wall_fields is None:
            return base
        return np.hstack([base, self.wall_fields.astype(np.float32)])

    def base_features(self) -> np.ndarray:
        return np.column_stack([
            self.position,
            self.sdf,
            np.log10(self.sdf + SDF_FLOOR),
            self.normals,
            self.surface.astype(np.float32),
            self.prior,
            np.log10(self.yplus_est + YPLUS_FLOOR),
            self.bl_frac,
        ]).astype(np.float32)

    def wall_law_prior(self) -> np.ndarray:
        """Panel velocity damped by the law of the wall, (N, 2): 0 on the wall, inviscid outside the BL."""
        return self.prior[:, :2] * self.bl_frac[:, None]


# Signs that flip a case upside down: u, v, Cp (and nu_t); then ``NEAREST_WALL_FEATURES``. The tangential speed
# changes sign because the outline is always traversed in the same order.
MIRROR_TARGET: np.ndarray = np.array([1.0, -1.0, 1.0, 1.0], dtype=np.float32)
MIRROR_WALL_FIELDS: np.ndarray = np.array([1.0, -1.0, 1.0, -1.0, 1.0, -1.0], dtype=np.float32)


def mirror_case(case: CaseArrays) -> CaseArrays:
    """``case`` flipped upside down (y -> -y): the exact flow over the flipped airfoil at minus the angle of attack.

    The name is kept, so anything read from it (angle, shape) still describes the original.
    """
    flip = MIRROR_TARGET[:2]
    return replace(
        case,
        position=case.position * flip,
        normals=case.normals * flip,
        prior=case.prior * MIRROR_TARGET[:3],
        target=None if case.target is None else case.target * MIRROR_TARGET,
        wall_fields=None if case.wall_fields is None else case.wall_fields * MIRROR_WALL_FIELDS,
    )


def panel_solution(name: str, panels: int = PRIOR_PANELS_PER_SIDE) -> panel.PanelSolution:
    """The panel method's solution for a case's airfoil and angle of attack, with unit freestream speed."""
    case = parse_case_name(name)
    return panel.solve(geometry.naca_surface(case.naca, panels), case.aoa_rad, 1.0)


def prior_fields(
    name: str, position: np.ndarray, sdf: np.ndarray, normals: np.ndarray, panels: int = PRIOR_PANELS_PER_SIDE,
    sol: panel.PanelSolution | None = None, device: torch.device | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Panel prior (N, 3) u/U, v/U, Cp and the law-of-the-wall y+ and BL fraction (N,), from geometry and the name.

    ``sol`` reuses a ``panel_solution`` already computed; ``device`` evaluates its velocity there with PyTorch
    instead of NumPy.
    """
    sol = sol or panel_solution(name, panels)
    position = np.asarray(position, dtype=np.float64)
    probe = position + SURFACE_OFFSET * np.asarray(normals, dtype=np.float64)  # wall points: just outside the wall
    velocity = sol.velocity(probe) if device is None else sol.velocity_on(device, probe)
    prior = np.column_stack([velocity, 1.0 - (velocity**2).sum(axis=1)])
    yplus, bl_frac, _ = wall_law_fields(position, np.asarray(sdf, dtype=np.float64), sol, parse_case_name(name).reynolds)
    return prior, yplus, bl_frac


def read_meshes(dataset_root: str | Path, name: str) -> tuple[Any, Any]:
    """One case's internal mesh and airfoil curve, as PyVista datasets (``_internal.vtu``, ``_aerofoil.vtp``)."""
    import pyvista as pv

    folder = Path(dataset_root) / name
    return pv.read(folder / f"{name}_internal.vtu"), pv.read(folder / f"{name}_aerofoil.vtp")


def read_case(
    dataset_root: str | Path, name: str, with_targets: bool, panels: int = PRIOR_PANELS_PER_SIDE
) -> CaseArrays:
    """Read one case's mesh and compute its panel prior (``case_from_meshes``)."""
    mesh, airfoil = read_meshes(dataset_root, name)
    return case_from_meshes(name, mesh, airfoil, with_targets, panels)


def case_from_meshes(
    name: str, mesh: Any, airfoil: Any, with_targets: bool, panels: int = PRIOR_PANELS_PER_SIDE,
    sol: panel.PanelSolution | None = None, device: torch.device | None = None,
) -> CaseArrays:
    """Network inputs and panel prior of one case from its meshes (``read_meshes``).

    ``sol`` and ``device`` are passed on to ``prior_fields``.

    With ``with_targets=False`` no CFD field is read: only the mesh points, the
    wall distance (``implicit_distance``) and the airfoil normals, and the wall
    is found from the wall distance, not from the velocity.
    """
    from airfrans.reorganize import reorganize

    case = parse_case_name(name)
    position = np.asarray(mesh.points[:, :2], dtype=np.float64)
    sdf = np.maximum(-np.asarray(mesh.point_data["implicit_distance"], dtype=np.float64), 0.0)
    surface = sdf <= 0.0
    normals = np.zeros_like(position)
    # AirfRANS' aerofoil normals point into the airfoil; flip them so they point into the fluid.
    normals[surface] = -reorganize(
        np.asarray(airfoil.points[:, :2], dtype=np.float64),
        position[surface],
        np.asarray(airfoil.point_data["Normals"][:, :2], dtype=np.float64),
    )

    prior, yplus, bl_frac = prior_fields(name, position, sdf, normals, panels, sol, device)
    near_wall = first_layer(np.asarray(mesh.cell_connectivity), np.asarray(mesh.offset), surface)

    target = None
    if with_targets:
        u = np.asarray(mesh.point_data["U"][:, :2], dtype=np.float64) / case.u_inf
        cp = np.asarray(mesh.point_data["p"], dtype=np.float64) / (0.5 * case.u_inf**2)
        nut_ratio = np.maximum(np.asarray(mesh.point_data["nut"], dtype=np.float64), 0.0) / NU
        target = np.column_stack([u, cp, np.log1p(nut_ratio)]).astype(np.float32)

    return CaseArrays(
        name=name,
        position=position.astype(np.float32),
        sdf=sdf.astype(np.float32),
        normals=normals.astype(np.float32),
        surface=surface,
        prior=prior.astype(np.float32),
        yplus_est=yplus.astype(np.float32),
        bl_frac=bl_frac.astype(np.float32),
        target=target,
        near_wall=near_wall,
    )


def first_layer(connectivity: np.ndarray, offsets: np.ndarray, surface: np.ndarray) -> np.ndarray:
    """Off-wall points that share a cell with a wall point, (N,) bool.

    ``connectivity`` and ``offsets`` are the mesh's flat cell point lists and
    their start offsets (``offsets[-1] == len(connectivity)``).
    """
    cell_of = np.repeat(np.arange(len(offsets) - 1), np.diff(offsets))
    touches_wall = np.zeros(len(offsets) - 1, dtype=bool)
    touches_wall[cell_of[surface[connectivity]]] = True
    near = np.zeros(len(surface), dtype=bool)
    near[connectivity[touches_wall[cell_of]]] = True
    return near & ~surface


# ------------------------------------------------------- nearest wall point


def nearest_panel(points: np.ndarray, sol: panel.PanelSolution, chunk: int = 16384) -> tuple[np.ndarray, np.ndarray]:
    """Panel nearest each point and the position of the nearest point along it, (N,) int and (N,) in [0, 1].

    Finds the nearest control point with a k-d tree, then the nearest of it and its two neighbours on
    either side by distance to the segment. Where two panels are equally near (beyond a shared node), either
    may be returned; ``nearest_wall_fields`` interpolates node values, so both give the same fields.
    """
    start = sol.nodes[:-1]
    seg = sol.nodes[1:] - start
    seg_len2 = (seg**2).sum(axis=1)
    tree = cKDTree(sol.control_points)
    offsets = np.arange(-2, 3)
    index = np.empty(len(points), dtype=np.int64)
    frac = np.empty(len(points))
    for i in range(0, len(points), chunk):
        p = np.asarray(points[i:i + chunk], dtype=np.float64)
        coarse = tree.query(p)[1]
        cand = (coarse[:, None] + offsets[None, :]) % len(seg)
        rel = p[:, None, :] - start[cand]
        t = np.clip((rel * seg[cand]).sum(axis=2) / seg_len2[cand], 0.0, 1.0)
        best = ((rel - t[..., None] * seg[cand]) ** 2).sum(axis=2).argmin(axis=1)
        rows = np.arange(len(p))
        index[i:i + chunk], frac[i:i + chunk] = cand[rows, best], t[rows, best]
    return index, frac


def node_wall_fields(sol: panel.PanelSolution) -> np.ndarray:
    """``NEAREST_WALL_FEATURES`` at the panel nodes, (N_panels + 1, 6); row k is node k of the closed outline.

    Node values average the two panels that meet there. The trailing-edge node appears twice (first and last
    row) and differs only in its surface position: -1 or +1 by the side its panel is on.
    """
    n = len(sol.lengths)
    prev = np.roll(np.arange(n), 1)  # panel ending at node k is panel k - 1
    normal = sol.normals[prev] + sol.normals
    normal /= np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    t_in, t_out = sol.tangents[prev], sol.tangents
    turn = np.arctan2(t_in[:, 0] * t_out[:, 1] - t_in[:, 1] * t_out[:, 0], (t_in * t_out).sum(axis=1))
    curvature = np.abs(turn) / (0.5 * (sol.lengths[prev] + sol.lengths))
    cp = 0.5 * (sol.cp[prev] + sol.cp)
    vt = 0.5 * (sol.vt[prev] + sol.vt)

    nodes = sol.nodes[:-1]
    le = int(nodes[:, 0].argmin())
    arc = np.concatenate([[0.0], np.cumsum(sol.lengths)])  # arc length at nodes 0..n (node n == node 0)
    s = np.empty(n + 1)
    s[:le + 1] = (arc[le] - arc[:le + 1]) / arc[le]  # nodes 0..le: trailing edge -> leading edge
    s[le:] = (arc[le:] - arc[le]) / (arc[n] - arc[le])  # nodes le..n: leading edge -> trailing edge
    first_side_upper = sol.control_points[:le, 1].mean() > sol.control_points[le:, 1].mean()
    s[:le + 1] *= 1.0 if first_side_upper else -1.0
    s[le + 1:] *= -1.0 if first_side_upper else 1.0

    per_node = np.column_stack([normal, np.log10(curvature + CURVATURE_FLOOR), np.zeros(n), cp, vt])
    out = np.vstack([per_node, per_node[:1]])
    out[:, 3] = s
    return out


def nearest_wall_fields(points: np.ndarray, sol: panel.PanelSolution) -> np.ndarray:
    """``NEAREST_WALL_FEATURES`` at the outline point nearest each point, (N, 6) float32."""
    index, frac = nearest_panel(points, sol)
    # Points whose nearest wall point is the trailing-edge node are equally near its two panels, and the surface
    # position there is +1 or -1 by side: take the panel whose face points more towards the point.
    n = len(sol.lengths)
    at_te = ((index == 0) & (frac == 0.0)) | ((index == n - 1) & (frac == 1.0))
    if at_te.any():
        rel = np.asarray(points, dtype=np.float64)[at_te] - sol.nodes[0]
        first = rel @ sol.normals[0] >= rel @ sol.normals[n - 1]
        index[at_te] = np.where(first, 0, n - 1)
        frac[at_te] = np.where(first, 0.0, 1.0)
    nodes = node_wall_fields(sol)
    out = (1.0 - frac)[:, None] * nodes[index] + frac[:, None] * nodes[index + 1]
    normal = out[:, :2]
    out[:, :2] = normal / np.maximum(np.linalg.norm(normal, axis=1, keepdims=True), 1e-12)
    return out.astype(np.float32)


def case_wall_fields(
    name: str, position: np.ndarray, panels: int = PRIOR_PANELS_PER_SIDE, sol: panel.PanelSolution | None = None
) -> np.ndarray:
    """Nearest-wall fields of one case's mesh points, from geometry and angle of attack only."""
    return nearest_wall_fields(position, sol or panel_solution(name, panels))


def smooth_prior_case(case: CaseArrays, sol: panel.PanelSolution) -> CaseArrays:
    """``case`` with its prior made smooth along the wall; needs its nearest-wall fields.

    Close to the wall a panel method's velocity is jagged: it is singular at the panel edges, and the wall law takes
    each point's values from its nearest panel. Node to node, the wall Cp jumped by 0.8% of its norm against 0.03% in
    the CFD (docs/history.md, section 30). Here the wall's Cp and velocity are interpolated between panel nodes, and
    blended into the panel field over about half a local panel length. y+ and the damping factor use interpolated
    values at every distance. Off-wall points nearest the trailing edge, so the whole wake, are left as they were: the
    two sides' velocities are opposite there and average to about zero.
    """
    if case.wall_fields is None:
        raise ValueError(f"{case.name}: a smooth prior needs the nearest-wall fields")
    node = node_wall_fields(sol)
    n = len(sol.lengths)
    prev = np.roll(np.arange(n), 1)
    _, u_tau = surface_friction(sol, parse_case_name(case.name).reynolds)
    length = 0.5 * (sol.lengths[prev] + sol.lengths)
    friction = 0.5 * (np.abs(u_tau[prev]) + np.abs(u_tau))
    # Along the outline s runs from one trailing-edge side to the other, so it is monotonic.
    order = slice(None) if node[-1, 3] > node[0, 3] else slice(None, None, -1)
    node_s = node[order, 3]
    s = case.wall_fields[:, 3].astype(np.float64)
    h, ut = (np.interp(s, node_s, np.append(v, v[0])[order]) for v in (length, friction))

    fields = case.wall_fields.astype(np.float64)
    normal, cp, vt = fields[:, :2], fields[:, 4], fields[:, 5]
    tangent = np.column_stack([normal[:, 1], -normal[:, 0]])  # the panels' own: normal is left of travel
    wall = np.column_stack([vt[:, None] * tangent, cp])
    by_edge = (np.abs(s) > SMOOTH_PRIOR_MAX_S) & ~case.surface
    weight = np.exp(-(case.sdf / (SMOOTH_PRIOR_WIDTH * h)) ** 2)
    weight[by_edge] = 0.0
    weight[case.surface] = 1.0
    prior = (1.0 - weight)[:, None] * case.prior + weight[:, None] * wall
    yplus, bl_frac = damping(case.sdf.astype(np.float64), vt, ut, parse_case_name(case.name).reynolds)
    yplus, bl_frac = np.where(by_edge, case.yplus_est, yplus), np.where(by_edge, case.bl_frac, bl_frac)
    return replace(case, prior=prior.astype(case.prior.dtype), yplus_est=yplus.astype(case.yplus_est.dtype),
                   bl_frac=bl_frac.astype(case.bl_frac.dtype))


# ---------------------------------------------------------------- cache


def cache_path(cache_dir: Path, name: str, panels: int = PRIOR_PANELS_PER_SIDE) -> Path:
    return cache_dir / f"flow_v{FLOW_CACHE_VERSION}_p{panels}" / f"{name}.npz"


def save_case(path: Path, case: CaseArrays) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {k: getattr(case, k) for k in ("position", "sdf", "normals", "surface", "prior", "yplus_est", "bl_frac")}
    if case.target is not None:
        arrays["target"] = case.target
    if case.near_wall is not None:
        arrays["near_wall"] = case.near_wall
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **arrays)
    os.replace(tmp, path)


def load_case(path: Path, name: str) -> CaseArrays:
    with np.load(path) as f:
        return CaseArrays(
            name=name,
            position=f["position"],
            sdf=f["sdf"],
            normals=f["normals"],
            surface=f["surface"],
            prior=f["prior"],
            yplus_est=f["yplus_est"],
            bl_frac=f["bl_frac"],
            target=f["target"] if "target" in f.files else None,
            near_wall=f["near_wall"] if "near_wall" in f.files else None,
        )


def _build_one(args: tuple[str, str, str, int]) -> str:
    dataset_root, name, out, panels = args
    save_case(Path(out), read_case(dataset_root, name, with_targets=True, panels=panels))
    return name


def build_training_cache(
    dataset_root: str | Path,
    names: list[str],
    split: splits.SplitId,
    cache_dir: Path,
    workers: int = 4,
    log: splits.Log | None = None,
    panels: int = PRIOR_PANELS_PER_SIDE,
) -> None:
    """Write cached arrays (with CFD targets) for training cases that lack one.

    Refuses any case that is a test case of ``split``. A case already cached with the default panel count is
    copied with only its prior recomputed (``reprior_case``), which skips reading the mesh.
    """
    leaked = set(names) & splits.test_ids(split)
    if leaked:
        raise splits.LeakageError(f"refusing to cache targets for {len(leaked)} {split} test cases")
    missing = [n for n in names if not cache_path(cache_dir, n, panels).exists()]
    derive = [n for n in missing if panels != PRIOR_PANELS_PER_SIDE and cache_path(cache_dir, n).exists()]
    read = [n for n in missing if n not in set(derive)]
    jobs: list[tuple[Callable[[Any], str], list[Any], str]] = [
        (_reprior_one, [(str(cache_dir), n, panels) for n in derive], "re-priored"),
        (_build_one, [(str(dataset_root), n, str(cache_path(cache_dir, n, panels)), panels) for n in read], "read"),
    ]
    for fn, todo, what in jobs:
        if not todo:
            continue
        with ProcessPoolExecutor(max_workers=workers) as pool:
            for i, _ in enumerate(pool.map(fn, todo, chunksize=4), 1):
                if log is not None and (i % 50 == 0 or i == len(todo)):
                    log(f"flow cache (p{panels}, {what}): {i}/{len(todo)} cases")


def reprior_case(case: CaseArrays, panels: int) -> CaseArrays:
    """``case`` with its prior, y+ estimate and BL fraction recomputed with ``panels`` per side; the rest is kept."""
    prior, yplus, bl_frac = prior_fields(case.name, case.position, case.sdf, case.normals, panels)
    return replace(case, prior=prior.astype(np.float32), yplus_est=yplus.astype(np.float32),
                   bl_frac=bl_frac.astype(np.float32), wall_fields=None)


def _reprior_one(args: tuple[str, str, int]) -> str:
    cache_dir, name, panels = args
    case = load_case(cache_path(Path(cache_dir), name), name)
    save_case(cache_path(Path(cache_dir), name, panels), reprior_case(case, panels))
    return name


def wall_fields_path(cache_dir: Path, name: str, panels: int = PRIOR_PANELS_PER_SIDE) -> Path:
    return cache_dir / f"nearwall_v{NEAR_WALL_FIELDS_VERSION}_p{panels}" / f"{name}.npy"


def _build_wall_fields(args: tuple[str, str, int]) -> str:
    cache_dir, name, panels = args
    position = load_case(cache_path(Path(cache_dir), name, panels), name).position
    path = wall_fields_path(Path(cache_dir), name, panels)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, case_wall_fields(name, position, panels))
    os.replace(tmp, path)
    return name


def build_wall_fields_cache(
    names: list[str], cache_dir: Path, workers: int = 4, log: splits.Log | None = None,
    panels: int = PRIOR_PANELS_PER_SIDE,
) -> None:
    """Write nearest-wall fields for cases that lack them, from their flow-cache mesh points.

    Uses geometry and angle of attack only (no CFD fields), like the panel prior.
    """
    todo = [(str(cache_dir), n, panels) for n in names if not wall_fields_path(cache_dir, n, panels).exists()]
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(_build_wall_fields, todo, chunksize=4), 1):
            if log is not None and (i % 50 == 0 or i == len(todo)):
                log(f"nearest-wall cache: {i}/{len(todo)} cases")


def attach_wall_fields(case: CaseArrays, cache_dir: Path, panels: int = PRIOR_PANELS_PER_SIDE) -> CaseArrays:
    """``case`` with its nearest-wall fields, from the cache if there, else computed."""
    path = wall_fields_path(cache_dir, case.name, panels)
    fields = np.load(path) if path.exists() else case_wall_fields(case.name, case.position, panels)
    if len(fields) != len(case.position):
        raise ValueError(f"{path}: {len(fields)} rows for {len(case.position)} mesh points")
    case.wall_fields = fields
    return case
