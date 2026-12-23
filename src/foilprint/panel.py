"""Hess-Smith panel method: constant-strength source panels plus one uniform vortex.

Gives the inviscid (potential-flow) solution around an airfoil from its
outline and angle of attack alone, in milliseconds. Used as a physics prior
(field features / baseline the network corrects) and to generate free
auxiliary targets such as Cl(alpha) for the shape autoencoder.

Conventions: nodes run clockwise (TE -> lower -> LE -> upper -> TE), so each
panel's outward normal is to the left of its direction of travel. Vortex
strength is positive counter-clockwise; a lifting airfoil has gamma < 0.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch

_TWO_PI = 2.0 * np.pi
_R_MIN = 1e-12


def to_clockwise(points: np.ndarray) -> np.ndarray:
    """Close the loop if needed and order it clockwise."""
    pts = np.asarray(points, dtype=float)
    if not np.allclose(pts[0], pts[-1]):
        pts = np.vstack([pts, pts[:1]])
    x, y = pts[:, 0], pts[:, 1]
    signed_area = 0.5 * np.sum(x[:-1] * y[1:] - x[1:] * y[:-1])
    return pts[::-1].copy() if signed_area > 0 else pts.copy()


def _frames(nodes: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Panel start points, unit tangents, outward normals and lengths."""
    start = nodes[:-1]
    d = nodes[1:] - start
    length = np.hypot(d[:, 0], d[:, 1])
    t = d / length[:, None]
    n = np.stack([-t[:, 1], t[:, 0]], axis=1)  # left of travel = outward for clockwise
    return start, t, n, length


def _unit_influence(
    points: np.ndarray,
    start: np.ndarray,
    t: np.ndarray,
    n: np.ndarray,
    length: np.ndarray,
    self_panel: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Global velocity per unit strength from every panel, each shape (P, N, 2).

    Returns (source, vortex). ``self_panel`` marks (point, panel) pairs where
    the point is that panel's own control point; the limit is taken from the
    outside (y' = +0), which gives the half-strength jump.
    """
    rel = points[:, None, :] - start[None, :, :]
    xl = rel[..., 0] * t[None, :, 0] + rel[..., 1] * t[None, :, 1]
    yl = rel[..., 0] * n[None, :, 0] + rel[..., 1] * n[None, :, 1]
    if self_panel is not None:
        yl = np.where(self_panel, 0.0, yl)
    r1 = np.maximum(np.hypot(xl, yl), _R_MIN)
    r2 = np.maximum(np.hypot(xl - length[None, :], yl), _R_MIN)
    beta = np.arctan2(yl, xl - length[None, :]) - np.arctan2(yl, xl)
    log_r = np.log(r1 / r2)
    # Local (along-panel, normal) components, then rotate to global.
    src_u, src_v = log_r / _TWO_PI, beta / _TWO_PI
    vor_u, vor_v = -beta / _TWO_PI, log_r / _TWO_PI
    tt, nn = t[None, :, :], n[None, :, :]
    source = src_u[..., None] * tt + src_v[..., None] * nn
    vortex = vor_u[..., None] * tt + vor_v[..., None] * nn
    return source, vortex


@dataclass
class PanelSolution:
    nodes: np.ndarray  # (N + 1, 2) clockwise, closed
    alpha: float  # rad
    u_inf: float
    q: np.ndarray  # (N,) source strengths
    gamma: float  # uniform vortex strength (CCW positive)
    control_points: np.ndarray  # (N, 2)
    tangents: np.ndarray  # (N, 2)
    normals: np.ndarray  # (N, 2) outward
    lengths: np.ndarray  # (N,)
    vt: np.ndarray  # (N,) tangential surface velocity

    @property
    def freestream(self) -> np.ndarray:
        return self.u_inf * np.array([np.cos(self.alpha), np.sin(self.alpha)])

    @property
    def chord(self) -> float:
        return float(np.ptp(self.nodes[:, 0]))

    @property
    def cp(self) -> np.ndarray:
        """Surface pressure coefficient at the control points."""
        return 1.0 - (self.vt / self.u_inf) ** 2

    @property
    def cl_kutta(self) -> float:
        """Lift coefficient from Kutta-Joukowski on the total circulation."""
        circulation = self.gamma * self.lengths.sum()
        return float(-2.0 * circulation / (self.u_inf * self.chord))

    def force_coefficients(self) -> tuple[float, float]:
        """(Cl, Cd) from integrating surface Cp; Cd should be ~0 (d'Alembert)."""
        cf = -(self.cp[:, None] * self.normals * self.lengths[:, None]).sum(axis=0) / self.chord
        lift_dir = np.array([-np.sin(self.alpha), np.cos(self.alpha)])
        drag_dir = np.array([np.cos(self.alpha), np.sin(self.alpha)])
        return float(cf @ lift_dir), float(cf @ drag_dir)

    def velocity(self, points: np.ndarray, chunk: int = 8192) -> np.ndarray:
        """Potential-flow velocity at arbitrary points outside the airfoil, (P, 2).

        Same influence formulas as ``_unit_influence``, combined per panel
        before rotating to global axes, with one arctan2 per (point, panel):
        beta = atan2(L * y', x'(x' - L) + y'^2), the angle the panel subtends.
        """
        start, t, n, length = self.nodes[:-1], self.tangents, self.normals, self.lengths
        points = np.asarray(points, dtype=float)[:, :2]
        out = np.empty((len(points), 2))
        for i in range(0, len(points), chunk):
            p = points[i:i + chunk]
            rx = p[:, 0, None] - start[None, :, 0]
            ry = p[:, 1, None] - start[None, :, 1]
            xl = rx * t[:, 0] + ry * t[:, 1]
            yl = rx * n[:, 0] + ry * n[:, 1]
            r1sq = np.maximum(xl * xl + yl * yl, _R_MIN**2)
            r2sq = np.maximum((xl - length) ** 2 + yl * yl, _R_MIN**2)
            log_r = 0.5 * np.log(r1sq / r2sq)
            beta = np.arctan2(length * yl, xl * (xl - length) + yl * yl)
            u_local = log_r * self.q - self.gamma * beta  # source + vortex, per panel
            v_local = beta * self.q + self.gamma * log_r
            out[i:i + chunk] = self.freestream + (u_local @ t + v_local @ n) / _TWO_PI
        return out

    @torch.no_grad()
    def velocity_on(self, device: torch.device, points: np.ndarray, chunk: int = 8192) -> np.ndarray:
        """``velocity`` computed with PyTorch on ``device``: the same formulas, also in double precision."""

        def tensor(a: np.ndarray) -> torch.Tensor:
            return torch.as_tensor(np.ascontiguousarray(a), dtype=torch.float64, device=device)

        start, t, n = tensor(self.nodes[:-1]), tensor(self.tangents), tensor(self.normals)
        length, q, freestream = tensor(self.lengths), tensor(self.q), tensor(self.freestream)
        out: list[torch.Tensor] = []
        for p in tensor(np.asarray(points)[:, :2]).split(chunk):
            rx = p[:, 0, None] - start[None, :, 0]
            ry = p[:, 1, None] - start[None, :, 1]
            xl = rx * t[:, 0] + ry * t[:, 1]
            yl = rx * n[:, 0] + ry * n[:, 1]
            r1sq = (xl * xl + yl * yl).clamp_min(_R_MIN**2)
            r2sq = ((xl - length) ** 2 + yl * yl).clamp_min(_R_MIN**2)
            log_r = 0.5 * torch.log(r1sq / r2sq)
            beta = torch.atan2(length * yl, xl * (xl - length) + yl * yl)
            u_local = log_r * q - self.gamma * beta
            v_local = beta * q + self.gamma * log_r
            out.append(freestream + (u_local @ t + v_local @ n) / _TWO_PI)
        return torch.cat(out).cpu().numpy()

    def pressure(self, points: np.ndarray, chunk: int = 4096) -> np.ndarray:
        """Kinematic gauge pressure p/rho (m^2/s^2), freestream = 0, like AirfRANS."""
        v = self.velocity(points, chunk)
        return 0.5 * (self.u_inf**2 - (v**2).sum(axis=1))


def solve(outline: np.ndarray, alpha: float, u_inf: float = 1.0) -> PanelSolution:
    """Solve for source strengths and circulation; ``alpha`` in radians."""
    nodes = to_clockwise(outline)
    start, t, n, length = _frames(nodes)
    cps = 0.5 * (nodes[:-1] + nodes[1:])
    count = len(length)
    source, vortex = _unit_influence(cps, start, t, n, length, self_panel=np.eye(count, dtype=bool))

    src_n = np.einsum("ijk,ik->ij", source, n)  # normal velocity at i per unit q_j
    src_t = np.einsum("ijk,ik->ij", source, t)
    vor_n = np.einsum("ijk,ik->i", vortex, n)  # per unit gamma, summed over panels
    vor_t = np.einsum("ijk,ik->i", vortex, t)
    v_inf = u_inf * np.array([np.cos(alpha), np.sin(alpha)])

    a = np.zeros((count + 1, count + 1))
    b = np.zeros(count + 1)
    a[:count, :count] = src_n
    a[:count, count] = vor_n
    b[:count] = -(n @ v_inf)
    # Kutta condition: equal speeds leaving the trailing edge on both sides.
    a[count, :count] = src_t[0] + src_t[-1]
    a[count, count] = vor_t[0] + vor_t[-1]
    b[count] = -(t[0] + t[-1]) @ v_inf

    x = np.linalg.solve(a, b)
    q, gamma = x[:count], float(x[count])
    vt = src_t @ q + gamma * vor_t + t @ v_inf
    return PanelSolution(nodes, alpha, u_inf, q, gamma, cps, t, n, length, vt)
