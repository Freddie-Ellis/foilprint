from pathlib import Path

import numpy as np
import pytest
import torch

from foilprint import paths, wall_forces
from foilprint.flow_data import cache_path, save_case
from foilprint.train_flow import FlowTrainConfig, train_flow
from foilprint.train_shape import ShapeTrainConfig, train

from test_flow import _synthetic_case
from test_train_shape import _synthetic_names

CPU = torch.device("cpu")


@pytest.mark.skipif(not paths.DATASET_ROOT.exists(), reason="AirfRANS dataset not downloaded")
def test_weights_reproduce_airfrans_pressure_forces() -> None:
    import airfrans as af

    from foilprint import splits

    name = splits.training_cases(paths.DATASET_ROOT, "full")[1]
    weights = wall_forces.wall_force_weights(paths.DATASET_ROOT, name)
    sim = af.Simulation(root=str(paths.DATASET_ROOT), name=name)
    (_, cdp, _), (_, clp, _) = sim.force_coefficient(reference=True)
    surface = sim.sdf[:, 0] <= 0.0
    cp = sim.pressure[surface, 0] / (0.5 * sim.inlet_velocity**2)
    assert weights.shape == (int(surface.sum()), 2)
    np.testing.assert_allclose(weights.T @ cp, [cdp, clp], rtol=1e-8)


def test_train_flow_fits_the_drag_gp(tmp_path: Path) -> None:
    names = _synthetic_names(12, seed=31)
    cache_dir = tmp_path / "cache"
    rng = np.random.default_rng(0)
    for i, n in enumerate(names):
        case = _synthetic_case(n, i)
        save_case(cache_path(cache_dir, n), case)
        path = wall_forces.weights_path(cache_dir, n)
        path.parent.mkdir(parents=True, exist_ok=True)
        np.save(path, rng.normal(size=(int(case.surface.sum()), 2)) * 0.01)
    shape_cfg = ShapeTrainConfig(epochs=3, batch=6, n_per_side=16, hidden=32, latent=4, eval_every=3)
    train(names, None, shape_cfg, tmp_path / "shape", cache_dir=cache_dir, device=CPU, log=lambda _: None)
    cfg = FlowTrainConfig(prior_panels=150, width=32, depth=2, cond_hidden=16, epochs=4, cases_per_step=4,
                          points_per_case=128, pool_points=1000, eval_every=2, nearest_wall_features=False,
                          drag_gp_suction_peak=True)
    metrics = train_flow(names[:9], names[9:], tmp_path / "shape" / "model.pt", cfg, tmp_path / "flow", cache_dir,
                         device=CPU, log=lambda _: None)
    assert (tmp_path / "flow" / "drag_gp.npz").exists() and np.isfinite(metrics["val_gp_cdp_rmse"])


def test_drag_projection_hits_target_and_keeps_lift() -> None:
    rng = np.random.default_rng(3)
    weights, cp = rng.normal(size=(80, 2)) * 0.01, rng.normal(size=80)
    new = wall_forces.project_drag(cp, weights, 0.02)
    assert weights[:, 0] @ new == pytest.approx(0.02, abs=1e-12)
    assert weights[:, 1] @ new == pytest.approx(weights[:, 1] @ cp, abs=1e-12)
    # minimal: the change lies in the span of the two weight vectors
    delta = new - cp
    coef, *_ = np.linalg.lstsq(weights, delta, rcond=None)
    np.testing.assert_allclose(weights @ coef, delta, atol=1e-12)


def test_drag_gp_gradient_and_fit() -> None:
    from scipy.optimize import approx_fprime

    from foilprint.drag_gp import DragGP, _negative_log_likelihood, fit_drag_gp

    rng = np.random.default_rng(0)
    x = rng.normal(size=(40, 3))
    y = np.sin(x[:, 0]) + 0.1 * x[:, 1] ** 2 + 0.01 * rng.normal(size=40)
    theta = np.array([0.2, -0.3, 0.5, 0.1, -2.0])
    numeric = approx_fprime(theta, lambda t: _negative_log_likelihood(t, x, y)[0], 1e-6)
    np.testing.assert_allclose(_negative_log_likelihood(theta, x, y)[1], numeric, atol=1e-4)
    gp = fit_drag_gp(x, y)
    xt = rng.normal(size=(100, 3))
    assert np.sqrt(np.mean((gp.predict(xt) - (np.sin(xt[:, 0]) + 0.1 * xt[:, 1] ** 2)) ** 2)) < 0.1
    assert gp.length_scales[2] > 10 * gp.length_scales[0]  # the irrelevant input is switched off


@pytest.mark.parametrize("kernel", ["rbf", "matern52"])
def test_gp_kernel_gradients(kernel: str) -> None:
    from scipy.optimize import approx_fprime

    from foilprint.drag_gp import _negative_log_likelihood

    rng = np.random.default_rng(4)
    x, y = rng.normal(size=(30, 3)), rng.normal(size=30)
    theta = np.array([0.1, -0.4, 0.6, 0.2, -1.5])
    numeric = approx_fprime(theta, lambda t: _negative_log_likelihood(t, x, y, kernel)[0], 1e-6)
    np.testing.assert_allclose(_negative_log_likelihood(theta, x, y, kernel)[1], numeric, atol=1e-4)


def test_gp_linear_mean_extrapolates_a_trend(tmp_path: Path) -> None:
    from foilprint.drag_gp import DragGP, fit_drag_gp

    rng = np.random.default_rng(5)
    x = rng.uniform(-1, 1, size=(60, 2))
    y = 3.0 * x[:, 0] + 0.1 * np.sin(4 * x[:, 1])
    gp = fit_drag_gp(x, y, kernel="matern52", linear_mean=True, initial_length_scales=(1.0, 3.0))
    far = np.array([[4.0, 0.0]])
    assert gp.predict(far)[0] == pytest.approx(12.0, rel=0.1)  # a constant-mean GP would fall back to ~0
    assert gp.predict_std(x[:3]).max() < gp.predict_std(far)[0]  # less sure far from the data
    gp.save(tmp_path / "gp.npz")
    again = DragGP.load(tmp_path / "gp.npz")
    np.testing.assert_allclose(again.predict(far), gp.predict(far))
    assert again.kernel == "matern52"


def test_log_drag_gp_round_trip(tmp_path: Path) -> None:
    from foilprint.drag_gp import DragGP, fit_drag_gp

    rng = np.random.default_rng(2)
    x = rng.uniform(-1, 1, size=(60, 2))
    y = np.exp(x[:, 0] - 2 * x[:, 1])
    gp = fit_drag_gp(x[:50], y[:50], log_target=True)
    np.testing.assert_allclose(gp.predict(x[50:]), y[50:], rtol=0.02)
    gp.save(tmp_path / "gp.npz")
    np.testing.assert_allclose(DragGP.load(tmp_path / "gp.npz").predict(x), gp.predict(x))
    with pytest.raises(ValueError, match="positive"):
        fit_drag_gp(x, -y, log_target=True)


def test_drag_gp_inputs_add_the_suction_peak_only_when_asked() -> None:
    from foilprint.flow_data import panel_solution
    from foilprint.train_flow import drag_gp_inputs

    names = _synthetic_names(3, seed=5)
    cond = np.ones((3, 4), dtype=np.float32)
    sols = [panel_solution(n, 50) for n in names]
    assert drag_gp_inputs(cond, sols, FlowTrainConfig()) is cond
    x = drag_gp_inputs(cond, sols, FlowTrainConfig(drag_gp_suction_peak=True))
    np.testing.assert_allclose(x[:, 4], [np.log1p(-s.cp.min()) for s in sols])


def test_drag_gp_round_trip(tmp_path: Path) -> None:
    from foilprint.drag_gp import DragGP, fit_drag_gp

    rng = np.random.default_rng(1)
    x, y = rng.normal(size=(20, 2)), rng.normal(size=20)
    gp = fit_drag_gp(x, y)
    gp.save(tmp_path / "gp.npz")
    np.testing.assert_allclose(DragGP.load(tmp_path / "gp.npz").predict(x), gp.predict(x))
