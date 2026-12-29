"""Law-of-the-wall boundary-layer prior.

Turns the inviscid panel solution into a near-wall profile with no-slip, an
estimated wall shear and a boundary-layer thickness, from physics alone:

1. Edge velocity U_e: the panel method's tangential surface velocity.
2. Friction velocity u_tau: turbulent flat-plate correlation
       c_f = 0.0592 Re_s^(-1/5),   u_tau = |U_e| sqrt(c_f / 2),
   with Re_s = |U_e| s / nu and s the surface distance from the stagnation
   point. (AirfRANS is fully turbulent, k-omega SST.) It ignores pressure
   gradients, so it is wrong near separation: the network corrects it.
3. Profile: Musker's explicit law of the wall u+(y+), valid through the
   viscous sublayer, buffer layer and log layer, with y+ = d u_tau / nu.
4. Damping factor f in [0, 1]: g = u_tau u+(y+) / |U_e|, joined smoothly to 1
   at the boundary-layer edge, f = g / (1 + g^p)^(1/p).

The prior velocity is f * (panel velocity): zero on the wall, wall gradient
u_tau^2 / nu (so wall shear tau = u_tau^2), and the inviscid flow outside
the boundary layer. Everything is dimensionless (U_inf = 1, chord = 1,
nu = 1 / Re).
"""

from __future__ import annotations

import numpy as np
from scipy.spatial import cKDTree

from .panel import PanelSolution

CF_COEFF: float = 0.0592  # turbulent flat plate, c_f = 0.0592 Re_x^-0.2
CF_EXPONENT: float = -0.2
RE_S_MIN: float = 1e3  # floor near the stagnation point, where Re_s -> 0
# p in f = g / (1 + g^p)^(1/p). g grows only logarithmically past the BL edge (log law), so a soft cap such as
# p = 4 left f ~ 0.93 half a chord off the wall; p = 20 gives f > 0.998 there, with f ~ g near the wall either way.
EDGE_SHARPNESS: float = 20.0  # TODO: tune against the CFD boundary-layer edge
U_EDGE_MIN: float = 1e-3  # floor on |U_e| near stagnation


def _musker_raw(y: np.ndarray) -> np.ndarray:
    return (
        5.424 * np.arctan((2.0 * y - 8.15) / 16.7)
        + 9.6 * np.log10(y + 10.6)
        - 2.0 * np.log10(y * y - 8.15 * y + 86.0)
        - 3.52
    )


# Musker's published constants give u+(0) = -0.009, not 0. Tiny in the log layer, but next to the wall (y+ ~ 0.01)
# it would more than halve u+ and so the wall gradient; it is subtracted so u+(0) = 0 exactly (slope there = 1.000).
_MUSKER_OFFSET: float = float(_musker_raw(np.array(0.0)))


def musker_uplus(yplus: np.ndarray) -> np.ndarray:
    """Musker (1979) explicit law of the wall: u+ as a function of y+ >= 0, shifted so u+(0) = 0.

    u+ ~ y+ in the viscous sublayer and ~ ln(y+)/0.41 + 5 in the log layer.
    """
    return _musker_raw(np.asarray(yplus, dtype=np.float64)) - _MUSKER_OFFSET


def surface_friction(sol: PanelSolution, reynolds: float) -> tuple[np.ndarray, np.ndarray]:
    """Signed edge velocity and signed friction velocity at each panel, (N,), (N,).

    Signs follow the panel tangent (positive = flow along the clockwise
    tangent). The stagnation point is where the tangential velocity changes
    sign nearest the leading edge.
    """
    vt = sol.vt / sol.u_inf
    centre = np.concatenate([[0.0], np.cumsum(sol.lengths)])[:-1] + 0.5 * sol.lengths
    crossings = np.flatnonzero(np.sign(vt[:-1]) != np.sign(vt[1:]))
    if len(crossings) == 0:
        raise ValueError("no stagnation point found on the panel solution")
    i = crossings[np.argmin(sol.control_points[crossings, 0])]  # the crossing nearest the leading edge
    s_stag = centre[i] + (centre[i + 1] - centre[i]) * vt[i] / (vt[i] - vt[i + 1])
    s = np.abs(centre - s_stag)
    u_edge = np.abs(vt)
    re_s = np.maximum(u_edge * s * reynolds, RE_S_MIN)
    u_tau = u_edge * np.sqrt(0.5 * CF_COEFF * re_s**CF_EXPONENT)
    return vt, np.sign(vt) * u_tau


def wall_law_fields(
    position: np.ndarray, sdf: np.ndarray, sol: PanelSolution, reynolds: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per mesh point: estimated y+, damping factor f, and estimated wall shear u_tau^2 (signed).

    Each point takes U_e and u_tau from the nearest panel; ``sdf`` (wall
    distance, chord) sets y+.
    """
    vt, u_tau = surface_friction(sol, reynolds)
    _, nearest = cKDTree(sol.control_points).query(position[:, :2])
    yplus, f = damping(sdf, vt[nearest], u_tau[nearest], reynolds)
    return yplus, f, np.sign(u_tau[nearest]) * np.abs(u_tau[nearest])**2


def damping(sdf: np.ndarray, vt: np.ndarray, u_tau: np.ndarray, reynolds: float) -> tuple[np.ndarray, np.ndarray]:
    """y+ and damping factor f per point, from its wall distance and its wall point's edge and friction velocities."""
    ue = np.maximum(np.abs(vt), U_EDGE_MIN)
    ut = np.abs(u_tau)
    yplus = np.maximum(sdf, 0.0) * ut * reynolds
    g = np.maximum(ut * musker_uplus(yplus) / ue, 0.0)
    return yplus, smooth_cap(g, EDGE_SHARPNESS)


def smooth_cap(g: np.ndarray, p: float) -> np.ndarray:
    """g / (1 + g^p)^(1/p) without overflow: ~g for g << 1, -> 1 for g >> 1."""
    g = np.asarray(g, dtype=np.float64)
    out = np.zeros_like(g)
    pos = g > 0
    log_g = np.log(g[pos])
    out[pos] = np.exp(log_g - np.logaddexp(0.0, p * log_g) / p)
    return out
