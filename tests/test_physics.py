from pathlib import Path

import numpy as np
import torch
from scipy.spatial import cKDTree

from foilprint import physics
from foilprint.flow_data import cache_path, save_case
from foilprint.train_flow import FlowTrainConfig, train_flow
from foilprint.train_shape import ShapeTrainConfig, train

from test_flow import _synthetic_case
from test_train_shape import _synthetic_names

CPU = torch.device("cpu")


def _quad_mesh(n: int = 12, jitter: float = 0.2, seed: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Jittered n x n node grid on [0, 1]^2 with anisotropic spacing, and its quads."""
    rng = np.random.default_rng(seed)
    x, y = np.meshgrid(np.linspace(0, 1, n), np.linspace(0, 0.05, n), indexing="ij")  # thin cells, like a BL
    pos = np.column_stack([x.ravel(), y.ravel()])
    pos += jitter * rng.uniform(-0.5, 0.5, pos.shape) * np.array([1 / n, 0.05 / n])
    idx = np.arange(n * n).reshape(n, n)
    quads = np.column_stack([idx[:-1, :-1].ravel(), idx[1:, :-1].ravel(), idx[1:, 1:].ravel(), idx[:-1, 1:].ravel()])
    return pos, quads


def _interior_stencils(pos: np.ndarray, quads: np.ndarray, n: int = 12) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    idx = np.arange(n * n).reshape(n, n)
    centres = idx[2:-2, 2:-2].ravel()
    nbr, valid = physics.stencil_neighbours(centres, pos, physics.node_rings(quads, len(pos)))
    return centres, nbr, physics.stencil_coefficients(pos, centres, nbr, valid)


def _residuals(fields: np.ndarray, centres: np.ndarray, nbr: np.ndarray, coef: np.ndarray, re: float) -> physics.Residuals:
    f = torch.as_tensor(physics.stencil_fields(fields, centres, nbr))
    return physics.rans_residuals(f, torch.as_tensor(coef), torch.tensor(re, dtype=torch.float64))


def test_stencil_derivatives_exact_for_quadratics() -> None:
    pos, quads = _quad_mesh()
    centres, nbr, coef = _interior_stencils(pos, quads)
    x, y = pos[:, 0], pos[:, 1]
    f = 1.0 + 2.0 * x - 3.0 * y + 0.5 * x**2 + 4.0 * x * y - 7.0 * y**2
    deriv = np.einsum("mdk,mk->md", coef, f[nbr] - f[centres][:, None])
    xc, yc = x[centres], y[centres]
    expected = np.column_stack([2 + xc + 4 * yc, -3 + 4 * xc - 14 * yc, np.full_like(xc, 1.0),
                                np.full_like(xc, 4.0), np.full_like(xc, -14.0)])
    np.testing.assert_allclose(deriv, expected, rtol=1e-8, atol=1e-8)


def test_poiseuille_flow_has_zero_residual() -> None:
    """u = y (h - y), v = 0, dP/dx = -2 / Re solves steady laminar RANS (nu_t = 0) exactly."""
    pos, quads = _quad_mesh()
    centres, nbr, coef = _interior_stencils(pos, quads)
    re, h = 100.0, 0.05
    x, y = pos[:, 0], pos[:, 1]
    fields = np.column_stack([y * (h - y), np.zeros_like(x), -2.0 * x / re, np.zeros_like(x)])
    res = _residuals(fields, centres, nbr, coef, re)
    assert float(res.continuity.abs().max()) < 1e-10
    assert float(res.momentum.abs().max()) < 1e-8 * float(res.scale_mom.max())


def test_eddy_viscosity_gradient_enters_momentum() -> None:
    """u = y^2, nu_t / nu = c y: viscous x-term is [2 (1 + c y) + 2 c y] / Re, y-term 0."""
    pos, quads = _quad_mesh()
    centres, nbr, coef = _interior_stencils(pos, quads)
    re, c = 50.0, 30.0
    y = pos[:, 1]
    fields = np.column_stack([y**2, np.zeros_like(y), np.zeros_like(y), c * y])
    res = _residuals(fields, centres, nbr, coef, re)
    yc = y[centres]
    np.testing.assert_allclose(res.momentum[:, 0].numpy(), -(2 * (1 + c * yc) + 2 * c * yc) / re, rtol=1e-7)
    np.testing.assert_allclose(res.momentum[:, 1].numpy(), 0.0, atol=1e-9)


def _synthetic_stencils(case_name: str, seed: int, n_keep: int) -> physics.CaseStencils:
    """Nearest-neighbour stencils on a synthetic case (its points are not a quad mesh)."""
    case = _synthetic_case(case_name, seed)
    pos = case.position.astype(np.float64)
    off = np.flatnonzero(~case.surface)
    centres = off[:n_keep]
    _, nbr = cKDTree(pos).query(pos[centres], k=physics.K_MAX + 1)
    nbr = nbr[:, 1:]
    coef = physics.stencil_coefficients(pos, centres, nbr, np.ones_like(nbr, dtype=bool))
    ones = np.ones(len(centres), dtype=np.float32)
    return physics.CaseStencils(case_name, centres, nbr, coef.astype(np.float32), ones, ones, 1e5)


def test_train_flow_with_physics_term(tmp_path: Path) -> None:
    names = _synthetic_names(12, seed=21)
    cache_dir = tmp_path / "cache"
    for i, n in enumerate(names):
        save_case(cache_path(cache_dir, n), _synthetic_case(n, i))
        physics.save_stencils(physics.stencil_path(cache_dir, n), _synthetic_stencils(n, i, 64))
    loaded = physics.load_stencils(physics.stencil_path(cache_dir, names[0]), names[0])
    assert loaded.coef.shape == (64, physics.N_DERIV, physics.K_MAX)

    shape_cfg = ShapeTrainConfig(epochs=3, batch=6, n_per_side=16, hidden=32, latent=4, eval_every=3)
    train(names, None, shape_cfg, tmp_path / "shape", cache_dir=cache_dir, device=CPU, log=lambda _: None)
    cfg = FlowTrainConfig(prior_panels=150, drag_projection=False, width=32, depth=2, cond_hidden=16, epochs=4, cases_per_step=4, points_per_case=128,
                          pool_points=1000, eval_every=2, physics_weight=0.1, physics_pool_centres=32,
                          physics_centres_per_case=8)
    metrics = train_flow(names[:9], names[9:], tmp_path / "shape" / "model.pt", cfg, tmp_path / "flow", cache_dir,
                         device=CPU, log=lambda _: None)
    assert np.isfinite(metrics["train_cont_rel_rms"]) and np.isfinite(metrics["train_mom_rel_rms"])
    assert np.isfinite(metrics["train_loss"])
    assert metrics["train_grad_phys"] > 0.0 and metrics["train_grad_data"] > 0.0
    assert 0.0 <= metrics["train_clip_frac"] <= 1.0 and metrics["train_data_loss"] <= metrics["train_loss"]
