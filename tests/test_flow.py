from collections.abc import Callable
from pathlib import Path

import numpy as np
import pytest
import torch

from foilprint.flow_data import (
    BASE_FEATURE_NAMES,
    FEATURE_NAMES,
    NEAREST_WALL_FEATURES,
    CaseArrays,
    cache_path,
    load_case,
    save_case,
)
from foilprint.models.flow import FiLMFlowNet
from foilprint.train_flow import (
    FlowTrainConfig,
    Pool,
    flow_loss,
    predict_case,
    rel_l2,
    sample_batch,
    train_flow,
)
from foilprint.train_shape import ShapeTrainConfig, train

from test_train_shape import _synthetic_names

CPU = torch.device("cpu")


def _synthetic_case(name: str, seed: int, n: int = 3000, n_wall: int = 60) -> CaseArrays:
    """Made-up mesh: wall points on a unit circle, others around it; smooth fields."""
    rng = np.random.default_rng(seed)
    theta = rng.uniform(0, 2 * np.pi, n)
    radius = np.concatenate([np.ones(n_wall), 1 + rng.exponential(0.5, n - n_wall)])
    pos = np.column_stack([radius * np.cos(theta), radius * np.sin(theta)]).astype(np.float32)
    sdf = (radius - 1).astype(np.float32)
    surface = sdf <= 0
    normals = np.zeros_like(pos)
    normals[surface] = pos[surface]
    prior = np.column_stack([1 - 1 / radius**2, 0.1 * np.sin(theta), 1 - (1 - 1 / radius**2) ** 2]).astype(np.float32)
    shift = 0.05 * (seed % 5)
    target = np.column_stack([
        prior[:, 0] * np.tanh(5 * sdf) + shift, prior[:, 1], prior[:, 2] - 0.2 * np.exp(-sdf), np.exp(-3 * sdf),
    ]).astype(np.float32)
    target[surface, :2] = 0.0
    yplus = (sdf * 1e4).astype(np.float32)
    bl_frac = (1.0 - np.exp(-sdf / 0.05)).astype(np.float32)
    near_wall = ~surface & (sdf < np.sort(sdf[~surface])[n_wall])  # the n_wall closest off-wall points
    return CaseArrays(name=name, position=pos, sdf=sdf, normals=normals, surface=surface, prior=prior,
                      yplus_est=yplus, bl_frac=bl_frac, target=target, near_wall=near_wall)


def test_case_round_trip_and_features(tmp_path: Path) -> None:
    case = _synthetic_case("airFoil2D_SST_50.0_2.0_2.0_4.0_12.0", 0)
    path = cache_path(tmp_path, case.name)
    save_case(path, case)
    again = load_case(path, case.name)
    np.testing.assert_array_equal(again.target, case.target)
    np.testing.assert_array_equal(again.near_wall, case.near_wall)
    f = again.features()
    assert f.shape == (3000, len(BASE_FEATURE_NAMES)) and np.isfinite(f).all()  # no wall fields attached


def test_film_net_shapes_and_identity_start() -> None:
    net = FiLMFlowNet(n_features=10, n_cond=18, width=32, depth=3)
    x, c = torch.randn(2, 7, 10), torch.randn(2, 18)
    assert net(x, c).shape == (2, 7, 4)
    # FiLM output starts at zero, so the condition has no effect before training.
    torch.testing.assert_close(net(x, c), net(x, torch.randn(2, 18)))


def test_loss_ignores_wall_velocity() -> None:
    cfg = FlowTrainConfig()
    pred, target = torch.zeros(1, 4, 4), torch.zeros(1, 4, 4)
    wall = torch.tensor([[True, False, False, False]])
    target[0, 0, :2] = 10.0  # huge velocity error on the wall point only
    _, parts = flow_loss(pred, target, wall, cfg)
    assert parts["u"] == 0.0 and parts["v"] == 0.0


def test_sample_batch_wall_share() -> None:
    n_cases, n_pool, n_wall = 3, 100, 10
    wall = torch.zeros(n_cases, n_pool, dtype=torch.bool)
    wall[:, :n_wall] = True
    pool = Pool(torch.randn(n_cases, n_pool, 10), torch.randn(n_cases, n_pool, 4), wall,
                torch.full((n_cases,), n_wall), torch.randn(n_cases, 18))
    _, _, w, near = sample_batch(pool, torch.tensor([0, 2]), 40, 0.25, torch.Generator().manual_seed(0))
    assert w.shape == (2, 40) and int(w.sum()) == 2 * 10 and not near.any()


def test_near_wall_points_lead_the_pool_and_are_weighted() -> None:
    from foilprint.train_flow import _pool_rows

    case = _synthetic_case("airFoil2D_SST_50.0_2.0_2.0_4.0_12.0", 0)
    cols = list(range(len(BASE_FEATURE_NAMES)))
    _, _, wall, near, n_group = _pool_rows(case, 500, 5e-5, "wall_law", np.random.default_rng(0), cols, True)
    assert n_group == 120 and wall[:60].all() and near[60:120].all() and not (wall[120:] | near[120:]).any()
    # A near-wall velocity error costs wall_weight times a field one; a wall velocity error costs nothing.
    cfg = FlowTrainConfig()
    pred, target = torch.zeros(1, 3, 4), torch.zeros(1, 3, 4)
    target[0, :, 0] = 1.0
    wall_t, near_t = torch.tensor([[True, False, False]]), torch.tensor([[False, True, False]])
    _, parts = flow_loss(pred, target, wall_t, cfg, near_t)
    assert parts["u"] == pytest.approx(1.0)  # (5 * 1 + 1 * 1) / (5 + 1)
    pred[0, 2, 0] = 1.0  # fix the field point: only the near-wall error is left
    _, parts = flow_loss(pred, target, wall_t, cfg, near_t)
    assert parts["u"] == pytest.approx(5 / 6)


def test_first_layer_mask() -> None:
    from foilprint.flow_data import first_layer

    # Two triangles (0, 1, 2) and (1, 3, 2), and a quad (3, 4, 5, 6); point 0 is the only wall point.
    connectivity = np.array([0, 1, 2, 1, 3, 2, 3, 4, 5, 6])
    offsets = np.array([0, 3, 6, 10])
    surface = np.zeros(7, dtype=bool)
    surface[0] = True
    np.testing.assert_array_equal(np.flatnonzero(first_layer(connectivity, offsets, surface)), [1, 2])


def test_rel_l2_percent_weights_vectors_per_point() -> None:
    from foilprint.benchmark_score import rel_l2_percent

    true = np.array([[3.0, 4.0], [0.0, 0.0]])
    pred = np.array([[3.0, 4.0], [3.0, 4.0]])
    assert rel_l2_percent(pred, true) == pytest.approx(100.0)
    assert rel_l2_percent(pred, true, np.array([1.0, 0.0])) == 0.0


def test_legacy_wall_scale_zero_is_plain_velocity() -> None:
    from foilprint.train_flow import velocity_from_output

    case = _synthetic_case("airFoil2D_SST_50.0_2.0_2.0_4.0_12.0", 5)
    r = np.full((len(case.sdf), 2), 0.1, dtype=np.float32)
    vel = velocity_from_output(case, r, 0.0)
    np.testing.assert_allclose(vel[~case.surface], case.prior[~case.surface, :2] + 0.1, rtol=1e-6)
    assert np.all(vel[case.surface] == 0.0)


@pytest.mark.skipif(not __import__("foilprint.splits").splits.spec_root().exists(),
                    reason="fluidsbench-submission not cloned")
def test_official_composite_is_reused() -> None:
    from foilprint.benchmark_score import _fb, component_breakdown

    values = {"surface_pressure_rel_l2": 7.5, "surface_wall_shear_rel_l2": 0.0, "flow_domain_velocity_rel_l2": 0.0,
              "flow_domain_pressure_rel_l2": 0.0, "cd_r2": 1.0, "cl_r2": 1.0, "velocity_profile_r2": 1.0}
    spec = _fb()["submission_spec"]["overall_score_composite"]
    assert _fb()["scores"].composite_overall_score(values, spec) == pytest.approx(100 - 0.15 * 50)
    assert component_breakdown(values)["surface_pressure_rel_l2_points"] == pytest.approx(7.5)


def test_train_flow_end_to_end(tmp_path: Path) -> None:
    names = _synthetic_names(16, seed=11)
    cache_dir = tmp_path / "cache"
    for i, n in enumerate(names):
        save_case(cache_path(cache_dir, n), _synthetic_case(n, i))
    shape_cfg = ShapeTrainConfig(epochs=5, batch=8, n_per_side=16, hidden=32, latent=4, eval_every=5)
    train(names, None, shape_cfg, tmp_path / "shape", cache_dir=cache_dir, device=CPU, log=lambda _: None)

    cfg = FlowTrainConfig(prior_panels=150, drag_projection=False, width=32, depth=2, cond_hidden=16, epochs=20, cases_per_step=4, points_per_case=256,
                          pool_points=1000, eval_every=10)
    train_names, val_names = names[:12], names[12:]
    metrics = train_flow(train_names, val_names, tmp_path / "shape" / "model.pt", cfg, tmp_path / "flow",
                         cache_dir, device=CPU, log=lambda _: None)

    assert metrics["val_vel_rel_l2"] < metrics["prior_vel_rel_l2"]  # learns something beyond the prior
    assert {"val_p_rel_l2", "val_wall_p_rel_l2"} <= set(metrics)
    state = torch.load(tmp_path / "flow" / "model.pt", weights_only=False)
    assert state["val_cases"] == val_names and not set(state["train_cases"]) & set(val_names)


class _Killed(Exception):
    """Stands in for a job killed at its time limit."""


def test_resumed_training_matches_an_uninterrupted_run(tmp_path: Path) -> None:
    names = _synthetic_names(16, seed=11)
    cache_dir = tmp_path / "cache"
    for i, n in enumerate(names):
        save_case(cache_path(cache_dir, n), _synthetic_case(n, i))
    shape_cfg = ShapeTrainConfig(epochs=5, batch=8, n_per_side=16, hidden=32, latent=4, eval_every=5)
    train(names, None, shape_cfg, tmp_path / "shape", cache_dir=cache_dir, device=CPU, log=lambda _: None)
    cfg = FlowTrainConfig(prior_panels=150, drag_projection=False, width=32, depth=2, cond_hidden=16, epochs=12,
                          cases_per_step=4, points_per_case=256, pool_points=1000, eval_every=4)
    encoder = tmp_path / "shape" / "model.pt"

    def run(out: Path, log: Callable[[str], None] = lambda _: None) -> dict[str, float]:
        return train_flow(names[:12], names[12:], encoder, cfg, out, cache_dir, device=CPU, log=log,
                          checkpoint_every=3)

    whole = run(tmp_path / "whole")

    def kill_at_epoch_8(line: str) -> None:
        if line.strip().startswith("epoch 8 "):
            raise _Killed
    with pytest.raises(_Killed):
        run(tmp_path / "resumed", kill_at_epoch_8)  # last checkpoint: epoch 6
    assert torch.load(tmp_path / "resumed" / "checkpoint.pt", weights_only=False)["epoch"] == 6
    lines: list[str] = []
    resumed = run(tmp_path / "resumed", lines.append)

    assert any("resumed from checkpoint.pt at epoch 6" in line for line in lines)
    a = torch.load(tmp_path / "whole" / "model.pt", weights_only=False)["model"]
    b = torch.load(tmp_path / "resumed" / "model.pt", weights_only=False)["model"]
    assert all(torch.equal(a[k], b[k]) for k in a)
    assert {k: v for k, v in whole.items() if k != "time_s"} == {k: v for k, v in resumed.items() if k != "time_s"}
    log_epochs = (tmp_path / "resumed" / "log.csv").read_text(encoding="utf-8").splitlines()[1:]
    assert [row.split(",")[0] for row in log_epochs] == ["4", "8", "12"]
    assert not (tmp_path / "resumed" / "checkpoint.pt").exists()


def test_checkpoint_from_another_config_is_refused(tmp_path: Path) -> None:
    from foilprint.train_flow import load_checkpoint, save_checkpoint
    cfg = FlowTrainConfig(epochs=12)
    save_checkpoint(tmp_path / "checkpoint.pt", {"config": cfg.model_dump(), "train_cases": ["a"]})
    assert load_checkpoint(tmp_path / "checkpoint.pt", cfg, ["a"]) is not None
    with pytest.raises(ValueError, match="different config"):
        load_checkpoint(tmp_path / "checkpoint.pt", FlowTrainConfig(epochs=13), ["a"])
    assert load_checkpoint(tmp_path / "missing.pt", cfg, ["a"]) is None


def test_train_flow_without_wall_only_inputs(tmp_path: Path) -> None:
    from foilprint.train_flow import WALL_ONLY_FEATURES, feature_columns

    names = _synthetic_names(10, seed=12)
    cache_dir = tmp_path / "cache"
    for i, n in enumerate(names):
        save_case(cache_path(cache_dir, n), _synthetic_case(n, i))
    shape_cfg = ShapeTrainConfig(epochs=3, batch=5, n_per_side=16, hidden=32, latent=4, eval_every=3)
    train(names, None, shape_cfg, tmp_path / "shape", cache_dir=cache_dir, device=CPU, log=lambda _: None)
    cfg = FlowTrainConfig(prior_panels=150, drag_projection=False, width=32, depth=2, cond_hidden=16, epochs=4, cases_per_step=4, points_per_case=128,
                          pool_points=1000, eval_every=2, drop_features=list(WALL_ONLY_FEATURES),
                          nearest_wall_features=False)
    metrics = train_flow(names[:8], names[8:], tmp_path / "shape" / "model.pt", cfg, tmp_path / "flow",
                         cache_dir, device=CPU, log=lambda _: None)
    assert np.isfinite(metrics["val_vel_rel_l2"])
    state = torch.load(tmp_path / "flow" / "model.pt", weights_only=False)
    assert state["model"]["inp.weight"].shape[1] == len(BASE_FEATURE_NAMES) - 3 == len(state["norm"]["feat_mean"])
    assert [FEATURE_NAMES[c] for c in feature_columns(cfg.drop_features)] == [
        n for n in BASE_FEATURE_NAMES if n not in WALL_ONLY_FEATURES]
    with pytest.raises(ValueError):
        feature_columns(["nope"])


def test_predict_case_enforces_no_slip(tmp_path: Path) -> None:
    from foilprint.train_flow import FlowNorm

    case = _synthetic_case("airFoil2D_SST_50.0_2.0_2.0_4.0_12.0", 3)
    net = FiLMFlowNet(10, 6, width=16, depth=1)
    norm = FlowNorm(np.zeros(10, np.float32), np.ones(10, np.float32), np.zeros(4, np.float32),
                    np.ones(4, np.float32), np.zeros(6, np.float32), np.ones(6, np.float32))
    pred = predict_case(net, case, np.zeros(6, np.float32), norm, 5e-5, "wall_law", CPU)
    assert np.all(pred[case.surface, :2] == 0.0)
    assert rel_l2(case.prior[:, 2], case.prior[:, 2]) == 0.0


@pytest.mark.parametrize("prior", ["panel", "wall_law"])
def test_wall_factor_round_trip(prior: str) -> None:
    from foilprint.train_flow import residual_target, velocity_from_output

    case = _synthetic_case("airFoil2D_SST_50.0_2.0_2.0_4.0_12.0", 4)
    r = residual_target(case, 5e-5, prior)
    assert np.all(r[case.surface, :2] == 0.0) and np.isfinite(r).all()
    vel = velocity_from_output(case, r[:, :2], 5e-5, prior)
    np.testing.assert_allclose(vel, case.target[:, :2], atol=1e-5)


def test_wall_law_prior_keeps_its_wall_gradient() -> None:
    """With r = 0 the wall-law prediction is the prior itself, not damped again by phi."""
    from foilprint.train_flow import velocity_from_output

    case = _synthetic_case("airFoil2D_SST_50.0_2.0_2.0_4.0_12.0", 6)
    vel = velocity_from_output(case, np.zeros((len(case.sdf), 2), np.float32), 5e-5, "wall_law")
    np.testing.assert_allclose(vel, case.wall_law_prior() * (~case.surface)[:, None], rtol=1e-6)


@pytest.mark.skipif(not __import__("foilprint.paths").paths.DATASET_ROOT.exists(),
                    reason="AirfRANS dataset not downloaded")
def test_wall_prior_is_outside_the_airfoil() -> None:
    """Wall normals point into the fluid, so the wall-point pressure prior is a sensible inviscid Cp."""
    from foilprint import paths, splits
    from foilprint.flow_data import read_case

    name = splits.training_cases(paths.DATASET_ROOT, "full")[1]
    case = read_case(paths.DATASET_ROOT, name, with_targets=True)
    assert case.target is not None
    wall = case.surface
    position, normals = case.position[wall], case.normals[wall]
    leading_edge = int(np.argmin(position[:, 0]))
    assert normals[leading_edge, 0] < -0.9  # points upstream, out of the airfoil
    prior_cp, true_cp = case.prior[wall, 2], case.target[wall, 2]
    assert prior_cp.max() > 0.9  # stagnation point
    assert np.linalg.norm(prior_cp - true_cp) / np.linalg.norm(true_cp) < 0.4


def test_nearest_wall_fields_on_a_naca_outline() -> None:
    from foilprint import geometry, panel
    from foilprint.flow_data import nearest_panel, nearest_wall_fields

    sol = panel.solve(geometry.naca_surface((2.0, 4.0, 12.0), 150), np.radians(4.0), 1.0)
    rng = np.random.default_rng(0)
    pts = rng.uniform([-2.0, -1.5], [3.0, 1.5], size=(4000, 2))
    # The fast search finds a nearest panel: same distance as a brute-force search over every panel.
    index, frac = nearest_panel(pts, sol)
    start, seg = sol.nodes[:-1], np.diff(sol.nodes, axis=0)
    near = start[index] + frac[:, None] * seg[index]
    t = np.clip(((pts[:, None] - start) * seg).sum(2) / (seg**2).sum(1), 0.0, 1.0)
    brute = np.linalg.norm(pts[:, None] - start - t[..., None] * seg, axis=2).min(axis=1)
    np.testing.assert_allclose(np.linalg.norm(pts - near, axis=1), brute, rtol=1e-9, atol=1e-12)

    probes = np.array([[-0.5, 0.0], [0.5, 0.3], [0.5, -0.3], [1.5, 0.3], [1.5, -0.3]])
    f = nearest_wall_fields(probes, sol)
    col = {k: j for j, k in enumerate(NEAREST_WALL_FEATURES)}
    assert abs(f[0, col["wall_s"]]) < 0.02 and f[0, col["wall_nx"]] < -0.99  # upstream: the leading edge
    assert 0.0 < f[1, col["wall_s"]] < 1.0 and f[1, col["wall_ny"]] > 0.95  # above: upper side, facing up
    assert -1.0 < f[2, col["wall_s"]] < 0.0 and f[2, col["wall_ny"]] < -0.95  # below: lower side, facing down
    np.testing.assert_allclose(f[3:, col["wall_s"]], [1.0, -1.0])  # behind the trailing edge, by side
    assert f[0, col["wall_log10_curv"]] > f[1, col["wall_log10_curv"]] + 1.0  # leading edge far more curved
    assert f[1, col["wall_cp"]] < 0.0 < f[2, col["wall_cp"]] - f[1, col["wall_cp"]]  # suction above, less below
    assert np.isfinite(f).all() and f.dtype == np.float32


def test_train_flow_with_nearest_wall_features(tmp_path: Path) -> None:
    from foilprint.flow_data import build_wall_fields_cache, wall_fields_path
    from foilprint.score_flow import load_flow_case
    from foilprint.train_flow import feature_columns

    names = _synthetic_names(10, seed=13)
    cache_dir = tmp_path / "cache"
    for i, n in enumerate(names):
        save_case(cache_path(cache_dir, n), _synthetic_case(n, i))
    build_wall_fields_cache(names[:2], cache_dir, workers=1)
    assert wall_fields_path(cache_dir, names[0]).exists() and not wall_fields_path(cache_dir, names[2]).exists()
    case = load_flow_case(cache_dir, names[2], True)  # not cached: computed on load
    assert case.features().shape == (3000, len(FEATURE_NAMES))
    shape_cfg = ShapeTrainConfig(epochs=3, batch=5, n_per_side=16, hidden=32, latent=4, eval_every=3)
    train(names, None, shape_cfg, tmp_path / "shape", cache_dir=cache_dir, device=CPU, log=lambda _: None)
    cfg = FlowTrainConfig(prior_panels=150, drag_projection=False, width=32, depth=2, cond_hidden=16, epochs=4, cases_per_step=4,
                          points_per_case=128, pool_points=1000, eval_every=2, nearest_wall_features=True)
    metrics = train_flow(names[:8], names[8:], tmp_path / "shape" / "model.pt", cfg, tmp_path / "flow",
                         cache_dir, device=CPU, log=lambda _: None)
    assert np.isfinite(metrics["val_vel_rel_l2"])
    state = torch.load(tmp_path / "flow" / "model.pt", weights_only=False)
    assert state["model"]["inp.weight"].shape[1] == len(FEATURE_NAMES)
    assert feature_columns([], nearest_wall=False) == list(range(len(BASE_FEATURE_NAMES)))


def test_saved_configs_load_with_legacy_and_retired_settings() -> None:
    old = FlowTrainConfig.from_saved({"split": "full", "physics_weight": 0.0, "force_weight": 0.0,
                                      "physics_pool_centres": 512})
    assert old.wall_scale == 0.0 and old.prior == "panel" and old.prior_panels == 150
    current = FlowTrainConfig().model_dump()
    assert FlowTrainConfig.from_saved(current) == FlowTrainConfig()
    with pytest.raises(ValueError, match="retired"):
        FlowTrainConfig.from_saved({"physics_weight": 0.1})


def test_reprior_case_changes_only_the_prior(tmp_path: Path) -> None:
    from foilprint.flow_data import PRIOR_PANELS_PER_SIDE, build_training_cache, prior_fields, reprior_case

    names = _synthetic_names(3, seed=15)
    for i, n in enumerate(names):
        save_case(cache_path(tmp_path, n), _synthetic_case(n, i))
    build_training_cache(tmp_path / "no-data", names, "full", tmp_path, workers=1, panels=60)
    for n in names:
        base = load_case(cache_path(tmp_path, n), n)
        fine = load_case(cache_path(tmp_path, n, 60), n)
        np.testing.assert_array_equal(fine.position, base.position)
        np.testing.assert_array_equal(fine.target, base.target)
        prior, yplus, _ = prior_fields(n, base.position, base.sdf, base.normals, 60)
        np.testing.assert_allclose(fine.prior, prior.astype(np.float32))
        np.testing.assert_allclose(fine.yplus_est, yplus.astype(np.float32))
        assert reprior_case(base, PRIOR_PANELS_PER_SIDE).prior.shape == base.prior.shape
    assert not cache_path(tmp_path, names[0], 60) == cache_path(tmp_path, names[0])


def test_per_case_scores_are_written(tmp_path: Path) -> None:
    from foilprint.train_flow import PER_CASE_COLUMNS, write_per_case
    name = _synthetic_names(1, seed=3)[0]
    case = {k: 1.5 for k in PER_CASE_COLUMNS} | {"case_id": name, "profiles_pred": [], "profiles_true": []}
    write_per_case(tmp_path / "val_cases.csv", [case])
    header, row = (tmp_path / "val_cases.csv").read_text(encoding="utf-8").splitlines()
    assert header.split(",") == list(PER_CASE_COLUMNS)
    assert row.startswith(name + ",") and "profiles" not in header


def test_mirror_case_matches_the_panel_method_on_the_flipped_airfoil() -> None:
    from foilprint import geometry, panel
    from foilprint.flow_data import mirror_case, nearest_wall_fields, prior_fields
    from foilprint.naming import parse_case_name

    name = "airFoil2D_SST_50.0_6.0_4.0_4.0_12.0"
    params = parse_case_name(name)
    outline = geometry.naca_surface(params.naca, 100)
    sol = panel.solve(outline, params.aoa_rad, 1.0)
    flipped = geometry.mirror_encoder_input(outline[:-1].reshape(1, -1)).reshape(-1, 2)
    flipped_sol = panel.solve(np.vstack([flipped, flipped[:1]]), -params.aoa_rad, 1.0)

    rng = np.random.default_rng(0)
    pick = rng.integers(0, len(sol.lengths), 400)
    dist = 10 ** rng.uniform(-5, 0, 400)
    dist[:50] = 0.0  # wall points
    pos = sol.control_points[pick] + dist[:, None] * sol.normals[pick]
    normals = np.where(dist[:, None] == 0, sol.normals[pick], 0.0)
    prior, yplus, frac = prior_fields(name, pos, dist, normals, sol=sol)
    case = CaseArrays(name=name, position=pos, sdf=dist, normals=normals, surface=dist == 0, prior=prior,
                      yplus_est=yplus, bl_frac=frac, target=None, wall_fields=nearest_wall_fields(pos, sol))
    mirrored = mirror_case(case)
    prior_f, yplus_f, frac_f = prior_fields(name, mirrored.position, dist, mirrored.normals, sol=flipped_sol)
    np.testing.assert_allclose(mirrored.prior, prior_f, atol=1e-6)
    np.testing.assert_allclose(mirrored.yplus_est, yplus_f, rtol=1e-5)
    np.testing.assert_allclose(mirrored.bl_frac, frac_f, atol=1e-6)
    np.testing.assert_allclose(mirrored.wall_fields, nearest_wall_fields(mirrored.position, flipped_sol), atol=2e-4)
    assert np.abs(case.wall_fields - mirrored.wall_fields).max() > 0.5  # the flip does change the inputs
    np.testing.assert_allclose(mirror_case(mirrored).features(), case.features())


def test_train_flow_with_mirrored_cases(tmp_path: Path) -> None:
    names = _synthetic_names(10, seed=21)
    cache_dir = tmp_path / "cache"
    for i, n in enumerate(names):
        save_case(cache_path(cache_dir, n), _synthetic_case(n, i))
    cfg = FlowTrainConfig(prior_panels=150, drag_projection=False, width=32, depth=2, cond_hidden=16, epochs=2,
                          cases_per_step=4, points_per_case=128, pool_points=1000, eval_every=2, mirror=True)
    log: list[str] = []
    for mirror in (False, True):
        shape_cfg = ShapeTrainConfig(epochs=3, batch=5, n_per_side=16, hidden=32, latent=4, eval_every=3, mirror=mirror)
        train(names[:8], names[8:], shape_cfg, tmp_path / f"shape{mirror}", cache_dir=cache_dir, device=CPU,
              log=lambda _: None)
    with pytest.raises(ValueError, match="mirrored"):
        train_flow(names[:8], names[8:], tmp_path / "shapeFalse" / "model.pt", cfg, tmp_path / "bad", cache_dir,
                   device=CPU, log=lambda _: None)
    metrics = train_flow(names[:8], names[8:], tmp_path / "shapeTrue" / "model.pt", cfg, tmp_path / "flow", cache_dir,
                         device=CPU, log=log.append)
    assert np.isfinite(metrics["val_vel_rel_l2"])
    assert any("pool ready: 16 cases" in line for line in log)
    # Originals and flipped cases together have a mean angle of zero.
    assert abs(torch.load(tmp_path / "flow" / "model.pt", weights_only=False)["norm"]["cond_mean"][-2]) < 1e-5


def test_smooth_prior_removes_panel_edge_jitter_and_keeps_the_far_field() -> None:
    from foilprint.flow_data import nearest_wall_fields, panel_solution, prior_fields, smooth_prior_case

    name = "airFoil2D_SST_50.0_6.0_4.0_4.0_12.0"
    sol = panel_solution(name, 100)
    # Points marching along the upper side, several per panel, on the wall, just off it, and well away.
    k = np.flatnonzero((sol.control_points[:, 0] > 0.05) & (sol.control_points[:, 0] < 0.6) & (sol.normals[:, 1] > 0.5))
    frac = np.tile(np.linspace(0.05, 0.95, 7), len(k))
    panels = np.repeat(k, 7)
    base = sol.nodes[panels] + (frac * sol.lengths[panels])[:, None] * sol.tangents[panels]

    def both(distance: float) -> tuple[CaseArrays, CaseArrays]:
        dist = np.full(len(base), distance)
        pos = base + distance * sol.normals[panels]
        normals = sol.normals[panels] if distance == 0.0 else np.zeros_like(base)
        prior, yplus, damp = prior_fields(name, pos, dist, normals, sol=sol)
        case = CaseArrays(name=name, position=pos, sdf=dist, normals=normals, surface=dist == 0, prior=prior,
                          yplus_est=yplus, bl_frac=damp, target=None, wall_fields=nearest_wall_fields(pos, sol))
        return case, smooth_prior_case(case, sol)

    def jumps(v: np.ndarray) -> float:
        return float(np.abs(np.diff(v, n=2)).max())

    for distance in (0.0, 2e-6):
        raw, smooth = both(distance)
        assert jumps(smooth.prior[:, 2]) < 0.1 * jumps(raw.prior[:, 2])
        np.testing.assert_allclose(np.median(smooth.prior - raw.prior, axis=0), 0.0, atol=0.02)
    raw, smooth = both(2e-6)
    assert jumps(smooth.bl_frac) < 0.2 * jumps(raw.bl_frac)
    raw, smooth = both(0.2)
    np.testing.assert_array_equal(smooth.prior, raw.prior)
    np.testing.assert_allclose(smooth.bl_frac, raw.bl_frac, rtol=0.05)
