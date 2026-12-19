"""RANS residuals on the CFD mesh, for a physics term in the flow-model loss.

The network is point-wise, so its outputs carry no derivatives. Instead each
physics point ("centre") gets a stencil: its mesh neighbours (the nodes sharing
a quad cell with it, or the two-cell ring where that gives too few). A
weighted least-squares quadratic fit over the stencil gives fixed weights for
the first and second derivatives:

    [f_x, f_y, f_xx, f_xy, f_yy] = coef @ (f_neighbours - f_centre)

Evaluating the network at the centre and its neighbours then gives every
derivative the steady incompressible RANS equations need, in the
dimensionless form used throughout (lengths in chords, velocity / U_inf,
P = Cp / 2, nu_t ratio = nu_t / nu, Re = U_inf c / nu):

    continuity  u_x + v_y = 0
    momentum    (u . grad) u + grad P - div[ (1 + nu_t/nu) / Re (grad u + grad u^T) ] = 0

With nu_t predicted, momentum is closed; the 2/3 k part of the Reynolds stress
sits in P, as in OpenFOAM's simpleFoam. k and omega are not needed.

The CFD truth itself does not satisfy these exactly with this discrete
operator. Measured on one case: continuity holds to < 0.2% of |grad u|
everywhere; momentum to ~0.1% of its largest term (median) off the wall, but
it fails on the wall and in parts of the inner boundary layer. So the loss
uses only centres where the truth passes (``MAX_TRUTH_RESIDUAL``), and each
residual is divided by the truth's own term sizes there. That uses the truth
only for where and how to weigh the equations; the residual itself is pure
physics. The cache therefore needs CFD fields and is built for training cases
only.
"""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import splits
from .naming import parse_case_name

STENCIL_CACHE_VERSION: int = 1
K_MAX: int = 16  # neighbours per stencil (padded with the centre itself, weight 0)
MIN_RING: int = 7  # fewer cell neighbours than this -> use the two-cell ring
N_CANDIDATES: int = 3072  # TODO: check kept count per case; random non-wall nodes tried per case
N_KEEP: int = 2048  # centres stored per case (training draws a subset); TODO: check RAM on the HPC
# Keep a centre only if the CFD truth's relative residual is below this for both equations. TODO: sweep; at
# 0.05 the measured case keeps the outer flow and most of the boundary layer.
MAX_TRUTH_RESIDUAL: float = 0.05
SCALE_FLOOR: float = 1e-12

N_DERIV: int = 5  # x, y, xx, xy, yy
# Field columns the residual expects: u/U, v/U, P = p/U^2 (kinematic), nu_t / nu.
FIELD_NAMES: tuple[str, ...] = ("u", "v", "P", "nut_ratio")


@dataclass
class CaseStencils:
    name: str
    centres: np.ndarray  # (M,) int, mesh node index of each centre
    neighbours: np.ndarray  # (M, K_MAX) int, mesh node indices; padding repeats the centre
    coef: np.ndarray  # (M, N_DERIV, K_MAX) float32 derivative weights on (f_nb - f_centre)
    scale_cont: np.ndarray  # (M,) truth |u_x| + |v_y| + |u_y| + |v_x|
    scale_mom: np.ndarray  # (M,) truth |conv| + |grad P| + |visc| (vector norms of the summed magnitudes)
    reynolds: float


# ------------------------------------------------------------- stencils


def node_rings(quads: np.ndarray, n_nodes: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """CSR (indptr, indices) of nodes sharing a cell, and of the two-cell ring; both include the node."""
    import scipy.sparse as sp

    rows = np.repeat(quads, quads.shape[1], axis=1).ravel()
    cols = np.tile(quads, (1, quads.shape[1])).ravel()
    one = sp.coo_matrix((np.ones(len(rows), dtype=np.float32), (rows, cols)), shape=(n_nodes, n_nodes)).tocsr()
    two = (one @ one).tocsr()
    return one.indptr, one.indices, two.indptr, two.indices


def stencil_neighbours(
    centres: np.ndarray, position: np.ndarray, rings: tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]
) -> tuple[np.ndarray, np.ndarray]:
    """(M, K_MAX) neighbour indices and a validity mask; the nearest K_MAX if a ring is larger."""
    p1, i1, p2, i2 = rings
    nbr = np.repeat(centres[:, None], K_MAX, axis=1)
    valid = np.zeros((len(centres), K_MAX), dtype=bool)
    for row, c in enumerate(centres):
        ring = i1[p1[c]:p1[c + 1]]
        ring = ring[ring != c]
        if len(ring) < MIN_RING:
            ring = i2[p2[c]:p2[c + 1]]
            ring = ring[ring != c]
        if len(ring) > K_MAX:
            ring = ring[np.argsort(((position[ring] - position[c]) ** 2).sum(1))[:K_MAX]]
        nbr[row, :len(ring)] = ring
        valid[row, :len(ring)] = True
    return nbr, valid


def stencil_coefficients(position: np.ndarray, centres: np.ndarray, nbr: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Least-squares quadratic derivative weights, (M, N_DERIV, K_MAX) float64.

    Offsets are scaled per stencil and direction (boundary-layer cells are
    long and thin) and weighted by inverse squared scaled distance.
    """
    d = position[nbr] - position[centres][:, None, :]  # (M, K, 2)
    h = np.where(valid[..., None], np.abs(d), 0.0).max(axis=1)  # (M, 2)
    h[h == 0.0] = 1.0
    ds = d / h[:, None, :]
    basis = np.stack(
        [ds[..., 0], ds[..., 1], 0.5 * ds[..., 0] ** 2, ds[..., 0] * ds[..., 1], 0.5 * ds[..., 1] ** 2], axis=-1
    )  # (M, K, 5)
    sw = np.where(valid, 1.0 / np.sqrt(np.maximum((ds**2).sum(-1), 1e-12)), 0.0)  # sqrt of 1/r^2
    coef = np.linalg.pinv(basis * sw[..., None]) * sw[:, None, :]  # (M, 5, K)
    scale = np.stack([h[:, 0], h[:, 1], h[:, 0] ** 2, h[:, 0] * h[:, 1], h[:, 1] ** 2], axis=1)
    return coef / scale[..., None]


# ------------------------------------------------------------ residuals


@dataclass
class Residuals:
    continuity: torch.Tensor  # (...)
    momentum: torch.Tensor  # (..., 2)
    scale_cont: torch.Tensor  # (...) |u_x| + |v_y| + |u_y| + |v_x|
    scale_mom: torch.Tensor  # (...) norm of the per-component sums of term magnitudes


def rans_residuals(fields: torch.Tensor, coef: torch.Tensor, reynolds: torch.Tensor) -> Residuals:
    """Residuals at stencil centres.

    ``fields`` (..., 1 + K, 4): centre first, then its neighbours, columns
    ``FIELD_NAMES``. ``coef`` (..., N_DERIV, K). ``reynolds`` broadcasts to
    the leading dimensions. Use float64: near-wall weights reach ~1e12.
    """
    centre = fields[..., 0, :]
    deriv = torch.einsum("...dk,...kf->...df", coef, fields[..., 1:, :] - centre.unsqueeze(-2))  # (..., 5, 4)
    u, v, nut = centre[..., 0], centre[..., 1], centre[..., 3]
    ux, uy, uxx, uxy, uyy = deriv[..., 0].unbind(-1)
    vx, vy, vxx, vxy, vyy = deriv[..., 1].unbind(-1)
    px, py = deriv[..., 0, 2], deriv[..., 1, 2]
    nx, ny = deriv[..., 0, 3], deriv[..., 1, 3]
    inv_re = 1.0 / reynolds
    nu_eff = (1.0 + nut) * inv_re
    shear = uy + vx
    conv = torch.stack([u * ux + v * uy, u * vx + v * vy], dim=-1)
    grad_p = torch.stack([px, py], dim=-1)
    visc = torch.stack([
        nu_eff * (2.0 * uxx + uyy + vxy) + inv_re * (2.0 * nx * ux + ny * shear),
        nu_eff * (vxx + uxy + 2.0 * vyy) + inv_re * (nx * shear + 2.0 * ny * vy),
    ], dim=-1)
    magnitude = conv.abs() + grad_p.abs() + visc.abs()
    return Residuals(
        continuity=ux + vy,
        momentum=conv + grad_p - visc,
        scale_cont=ux.abs() + vy.abs() + uy.abs() + vx.abs(),
        scale_mom=torch.linalg.vector_norm(magnitude, dim=-1),
    )


def relative_residuals(res: Residuals, scale_cont: torch.Tensor, scale_mom: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Residuals divided by given (truth) term sizes: continuity (...), momentum norm (...)."""
    cont = res.continuity / scale_cont.clamp_min(SCALE_FLOOR)
    mom = torch.linalg.vector_norm(res.momentum, dim=-1) / scale_mom.clamp_min(SCALE_FLOOR)
    return cont, mom


def stencil_fields(fields: np.ndarray, centres: np.ndarray, nbr: np.ndarray) -> np.ndarray:
    """(M, 1 + K, F) values at each centre and its neighbours."""
    return np.concatenate([fields[centres][:, None, :], fields[nbr]], axis=1)


# ------------------------------------------------------------- one case


def truth_fields(u: np.ndarray, cp: np.ndarray, log_nut_ratio: np.ndarray) -> np.ndarray:
    """(N, 4) residual inputs from the flow cache's dimensionless targets."""
    return np.column_stack([u, 0.5 * cp, np.expm1(log_nut_ratio)]).astype(np.float64)


def build_case_stencils(dataset_root: str | Path, name: str, target: np.ndarray, seed: int = 0) -> CaseStencils:
    """Stencils at random non-wall nodes where the CFD truth satisfies the equations.

    ``target`` is the flow cache's (N, 4) u/U, v/U, Cp, log1p(nu_t/nu).
    """
    import pyvista as pv

    mesh = pv.read(Path(dataset_root) / name / f"{name}_internal.vtu")
    position = np.asarray(mesh.points[:, :2], dtype=np.float64)
    sdf = -np.asarray(mesh.point_data["implicit_distance"], dtype=np.float64)
    quads = mesh.cells_dict[9]  # VTK_QUAD; AirfRANS meshes are all quads
    rings = node_rings(quads, len(position))
    rng = np.random.default_rng(seed)
    off_wall = np.flatnonzero(sdf > 0.0)
    centres = np.sort(rng.choice(off_wall, size=min(N_CANDIDATES, len(off_wall)), replace=False))
    nbr, valid = stencil_neighbours(centres, position, rings)
    coef = stencil_coefficients(position, centres, nbr, valid)
    reynolds = parse_case_name(name).reynolds

    fields = torch.as_tensor(stencil_fields(truth_fields(target[:, :2], target[:, 2], target[:, 3]), centres, nbr))
    res = rans_residuals(fields, torch.as_tensor(coef), torch.tensor(reynolds, dtype=torch.float64))
    cont, mom = relative_residuals(res, res.scale_cont, res.scale_mom)
    keep = np.flatnonzero(((cont.abs() < MAX_TRUTH_RESIDUAL) & (mom < MAX_TRUTH_RESIDUAL)).numpy())
    if len(keep) > N_KEEP:
        keep = np.sort(rng.choice(keep, size=N_KEEP, replace=False))
    return CaseStencils(
        name=name,
        centres=centres[keep],
        neighbours=nbr[keep],
        coef=coef[keep].astype(np.float32),
        scale_cont=res.scale_cont.numpy()[keep].astype(np.float32),
        scale_mom=res.scale_mom.numpy()[keep].astype(np.float32),
        reynolds=float(reynolds),
    )


# ---------------------------------------------------------------- cache


def stencil_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / f"stencil_v{STENCIL_CACHE_VERSION}_k{K_MAX}_m{N_KEEP}" / f"{name}.npz"


def save_stencils(path: Path, st: CaseStencils) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, centres=st.centres.astype(np.int32), neighbours=st.neighbours.astype(np.int32), coef=st.coef,
             scale_cont=st.scale_cont, scale_mom=st.scale_mom, reynolds=np.float64(st.reynolds))
    os.replace(tmp, path)


def load_stencils(path: Path, name: str) -> CaseStencils:
    with np.load(path) as f:
        return CaseStencils(
            name=name, centres=f["centres"].astype(np.int64), neighbours=f["neighbours"].astype(np.int64),
            coef=f["coef"], scale_cont=f["scale_cont"], scale_mom=f["scale_mom"], reynolds=float(f["reynolds"]),
        )


def _build_one(args: tuple[str, str, str, str]) -> str:
    from .flow_data import load_case

    dataset_root, name, flow_path, out = args
    target = load_case(Path(flow_path), name).target
    if target is None:
        raise ValueError(f"{name}: flow cache has no targets")
    save_stencils(Path(out), build_case_stencils(dataset_root, name, target))
    return name


def build_stencil_cache(
    dataset_root: str | Path,
    names: list[str],
    split: splits.SplitId,
    cache_dir: Path,
    workers: int = 4,
    log: splits.Log | None = None,
) -> None:
    """Write stencils for training cases that lack them (needs the flow cache). Refuses ``split``'s test cases."""
    from .flow_data import cache_path

    leaked = set(names) & splits.test_ids(split)
    if leaked:
        raise splits.LeakageError(f"refusing to build stencils from {len(leaked)} {split} test cases")
    todo = [(str(dataset_root), n, str(cache_path(cache_dir, n)), str(stencil_path(cache_dir, n)))
            for n in names if not stencil_path(cache_dir, n).exists()]
    if not todo:
        return
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i, _ in enumerate(pool.map(_build_one, todo, chunksize=4), 1):
            if log is not None and (i % 50 == 0 or i == len(todo)):
                log(f"stencil cache: {i}/{len(todo)} cases")


def truth_floor(st: CaseStencils, target: np.ndarray) -> tuple[float, float]:
    """RMS relative continuity and momentum residual of the CFD truth on kept centres (the loss's floor)."""
    fields = torch.as_tensor(stencil_fields(truth_fields(target[:, :2], target[:, 2], target[:, 3]),
                                            st.centres, st.neighbours))
    res = rans_residuals(fields, torch.as_tensor(st.coef, dtype=torch.float64),
                         torch.tensor(st.reynolds, dtype=torch.float64))
    cont, mom = relative_residuals(res, torch.as_tensor(st.scale_cont, dtype=torch.float64),
                                   torch.as_tensor(st.scale_mom, dtype=torch.float64))
    return float(cont.pow(2).mean().sqrt()), float(mom.pow(2).mean().sqrt())
