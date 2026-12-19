import numpy as np
import pytest

from foilprint import geometry, panel
from foilprint.wall_law import musker_uplus, surface_friction, wall_law_fields


def test_smooth_cap_is_stable_and_bounded() -> None:
    from foilprint.wall_law import smooth_cap

    g = np.array([0.0, 1e-6, 0.5, 1.0, 2.0, 1e6, 1e300])
    f = smooth_cap(g, 20.0)
    assert np.all(np.isfinite(f)) and np.all((f >= 0) & (f <= 1))
    assert f[1] == pytest.approx(1e-6) and f[-1] == pytest.approx(1.0) and f[4] > 0.999


def test_musker_matches_sublayer_and_log_law() -> None:
    assert float(musker_uplus(np.array(0.0))) == 0.0
    tiny = np.array([1e-4, 1e-2, 1.0])
    np.testing.assert_allclose(musker_uplus(tiny) / tiny, 1.0, atol=0.02)  # u+ = y+ in the sublayer
    yp = np.array([300.0, 1000.0, 3000.0])
    np.testing.assert_allclose(musker_uplus(yp), np.log(yp) / 0.41 + 5.0, atol=0.15)  # log law
    assert np.all(np.diff(musker_uplus(np.linspace(0, 5000, 200))) > 0)


@pytest.fixture(scope="module")
def naca0012_5deg() -> panel.PanelSolution:
    return panel.solve(geometry.naca_surface((0.0, 0.0, 12.0), 150), np.radians(5.0), 1.0)


def test_stagnation_near_leading_edge_and_friction_sign(naca0012_5deg: panel.PanelSolution) -> None:
    vt, u_tau = surface_friction(naca0012_5deg, 3e6)
    assert np.all(np.sign(u_tau) == np.sign(vt))
    i_min = int(np.argmin(np.abs(vt)))
    assert naca0012_5deg.control_points[i_min, 0] < 0.05  # stagnation is at the nose
    cf = 2 * (u_tau / np.maximum(np.abs(vt), 1e-6)) ** 2
    mid = np.abs(naca0012_5deg.control_points[:, 0] - 0.5) < 0.05
    assert np.all((cf[mid] > 1e-3) & (cf[mid] < 1e-2))  # turbulent flat-plate range at Re ~ 3e6


def test_damping_profile_and_wall_gradient(naca0012_5deg: panel.PanelSolution) -> None:
    re = 3e6
    sol = naca0012_5deg
    i = int(np.argmin(np.abs(sol.control_points[:, 0] - 0.5) + 10 * (sol.control_points[:, 1] < 0)))  # upper, x ~ 0.5
    d = np.array([0.0, 1e-7, 2e-7, 1e-3, 0.05, 0.5])
    pos = sol.control_points[i] + d[:, None] * sol.normals[i]
    yplus, frac, tau = wall_law_fields(pos, d, sol, re)
    assert frac[0] == 0.0 and frac[-1] == pytest.approx(1.0, abs=3e-3)  # inviscid well outside the BL
    assert np.all(np.diff(frac) >= 0)
    # Near the wall the prior velocity frac * U_e grows as tau * Re * d, i.e. wall shear = u_tau^2.
    ue = abs(sol.vt[i])
    slope = frac[1] * ue / d[1]
    assert slope == pytest.approx(abs(tau[1]) * re, rel=0.02)
    assert yplus[1] < 1.0  # first sample is inside the viscous sublayer
