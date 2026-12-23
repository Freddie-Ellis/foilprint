import numpy as np
import pytest
import torch

from foilprint import geometry, panel


@pytest.fixture(scope="module")
def naca0012() -> np.ndarray:
    return geometry.naca_surface((0.0, 0.0, 12.0), n_per_side=120)


def test_symmetric_airfoil_has_no_lift_at_zero_aoa(naca0012: np.ndarray) -> None:
    sol = panel.solve(naca0012, 0.0)
    assert abs(sol.cl_kutta) < 1e-6


def test_naca0012_lift_at_5deg(naca0012: np.ndarray) -> None:
    sol = panel.solve(naca0012, np.radians(5.0))
    # Inviscid NACA 0012: thin-airfoil theory 0.548, thickness adds ~10%.
    assert 0.57 < sol.cl_kutta < 0.64
    cl_p, cd_p = sol.force_coefficients()
    assert cl_p == pytest.approx(sol.cl_kutta, rel=0.02)
    assert abs(cd_p) < 0.005  # d'Alembert: no drag in potential flow


def test_boundary_condition_and_stagnation(naca0012: np.ndarray) -> None:
    sol = panel.solve(naca0012, np.radians(4.0))
    assert 0.95 < sol.cp.max() <= 1.0 + 1e-9
    # Flow just outside each panel is tangent to the surface.
    probe = sol.control_points + 1e-4 * sol.normals
    vn = np.einsum("ik,ik->i", sol.velocity(probe), sol.normals)
    assert np.max(np.abs(vn)) < 0.05


def test_far_field_and_pressure_convention(naca0012: np.ndarray) -> None:
    sol = panel.solve(naca0012, np.radians(3.0), u_inf=40.0)
    far = np.array([[60.0, 0.0], [-60.0, 20.0], [0.5, 80.0]])
    np.testing.assert_allclose(sol.velocity(far), np.tile(sol.freestream, (3, 1)), rtol=0, atol=0.4)
    assert np.all(np.abs(sol.pressure(far)) < 0.02 * 0.5 * 40.0**2)


def test_cambered_airfoil_lifts_at_zero_aoa() -> None:
    outline = geometry.naca_surface((4.0, 4.0, 12.0), n_per_side=120)
    cl = panel.solve(outline, 0.0).cl_kutta
    assert 0.4 < cl < 0.6  # NACA 4412 inviscid Cl(0) ~ 0.48-0.5


def test_ordering_does_not_matter(naca0012: np.ndarray) -> None:
    a = panel.solve(naca0012, np.radians(5.0)).cl_kutta
    b = panel.solve(naca0012[::-1], np.radians(5.0)).cl_kutta
    assert a == pytest.approx(b, rel=1e-10)


def test_torch_velocity_matches_numpy(naca0012: np.ndarray) -> None:
    sol = panel.solve(naca0012, np.radians(6.0))
    rng = np.random.default_rng(0)
    points = np.vstack([sol.control_points + 1e-5 * sol.normals, rng.uniform(-3.0, 4.0, (500, 2))])
    np.testing.assert_allclose(
        sol.velocity_on(torch.device("cpu"), points, chunk=100), sol.velocity(points), rtol=0, atol=1e-10)
