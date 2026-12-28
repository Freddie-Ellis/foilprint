import json
from pathlib import Path

import numpy as np
import pytest
import torch

from foilprint.train_shape import (
    ShapeTrainConfig,
    fit_norm,
    linear_probe_r2,
    select_and_refit,
    shape_arrays,
    train,
)

CPU = torch.device("cpu")
TINY = ShapeTrainConfig(epochs=40, batch=16, n_per_side=16, hidden=64, latent=8, eval_every=5)


def _synthetic_names(n: int, seed: int) -> list[str]:
    """Made-up AirfRANS-style names spanning both NACA series (no real data)."""
    rng = np.random.default_rng(seed)
    names: list[str] = []
    for i in range(n):
        u, aoa = rng.uniform(31.3, 93.6), rng.uniform(-5, 15)
        if i % 2:
            naca = f"{rng.uniform(0, 7):.3f}_{rng.uniform(1.5, 7):.3f}_{rng.uniform(5, 20):.3f}"
        else:
            naca = f"{rng.uniform(0, 4):.3f}_{rng.uniform(3, 8):.3f}_{float(i % 4 == 0):.1f}_{rng.uniform(5, 20):.3f}"
        names.append(f"airFoil2D_SST_{u:.3f}_{aoa:.3f}_{naca}")
    return names


def _quiet(_: str) -> None:
    pass


def test_shape_cache_round_trip(tmp_path: Path) -> None:
    names = _synthetic_names(4, seed=1)
    first = shape_arrays(names, 16, tmp_path)
    again = shape_arrays(names[::-1], 16, tmp_path)
    np.testing.assert_allclose(first["shape"], again["shape"][::-1])
    assert len(list(tmp_path.glob("shape_samples_v*_n16.npz"))) == 1


def test_norm_uses_one_scale_for_the_outline() -> None:
    arrays = shape_arrays(_synthetic_names(6, seed=2), 16)
    arrays["cond"] = np.zeros((6, 2), np.float32)
    arrays["loads"] = np.zeros((6, 2), np.float32)
    arrays["loads_mask"] = np.zeros((6, 2), np.float32)
    norm = fit_norm(arrays)
    assert np.all(norm["shape"][1] == norm["shape"][1][0])


def test_linear_probe_recovers_a_linear_property() -> None:
    rng = np.random.default_rng(0)
    z = rng.normal(size=(200, 4))
    y = z @ np.array([1.0, -2.0, 0.5, 0.0]) + 3.0
    assert linear_probe_r2(z[:150], y[:150], z[150:], y[150:]) == pytest.approx(1.0)


def test_training_run_learns_and_saves(tmp_path: Path) -> None:
    train_names, val_names = _synthetic_names(48, seed=3), _synthetic_names(12, seed=4)
    loads = {n: (0.1 * i, 0.01) for i, n in enumerate(train_names + val_names)}
    final = train(train_names, val_names, TINY, tmp_path, loads=loads, device=CPU, log=_quiet)

    header, first, *_ = (tmp_path / "log.csv").read_text().splitlines()
    first_val = float(first.split(",")[header.split(",").index("val_loss")])
    assert final["loss"] < first_val
    assert {"recon_rmse_chord", "series_acc", "reflex_acc", "cfd_cl_rmse", "probe_r2_thickness"} <= set(final)
    state = torch.load(tmp_path / "model.pt", weights_only=False)
    assert state["val_cases"] == val_names and not set(state["train_cases"]) & set(val_names)
    assert json.loads((tmp_path / "config.json").read_text())["latent"] == 8


def test_training_without_validation(tmp_path: Path) -> None:
    final = train(_synthetic_names(24, seed=5), None, TINY, tmp_path, device=CPU, log=_quiet)
    assert "loss" in final and "probe_r2_thickness" not in final
    assert "val_loss" not in (tmp_path / "log.csv").read_text().splitlines()[0]


def test_select_and_refit_uses_every_case(tmp_path: Path) -> None:
    cases = _synthetic_names(30, seed=6)
    candidates = [{"epochs": 10}, {"epochs": 40}]
    chosen, results = select_and_refit(cases, TINY, candidates, 3, tmp_path, device=CPU, log=_quiet)

    assert len(results) == 2 and all(len(r.fold_metrics) == 3 for r in results)
    summary = json.loads((tmp_path / "selection.json").read_text())
    assert chosen.epochs == candidates[summary["chosen"]]["epochs"]
    validated = set()
    for i in range(3):
        validated |= set(torch.load(tmp_path / "cand0" / f"fold{i}" / "model.pt", weights_only=False)["val_cases"])
    assert validated == set(cases)  # every airfoil is validated on exactly once
    final = torch.load(tmp_path / "final" / "model.pt", weights_only=False)
    assert sorted(final["train_cases"]) == sorted(cases) and final["val_cases"] == []


def test_mirror_arrays_match_the_panel_method_on_the_flipped_airfoil() -> None:
    from foilprint import geometry, panel
    from foilprint.shape_targets import PANEL_ALPHAS_DEG
    from foilprint.train_shape import build_arrays, mirror_arrays

    names = _synthetic_names(3, seed=5)
    arrays = build_arrays(names, TINY, {n: (0.5, 0.01) for n in names}, None)
    flipped = mirror_arrays(arrays)
    outline = geometry.encoder_input((4.0, 4.0, 12.0), 100)[None]
    pts = geometry.mirror_encoder_input(outline).reshape(-1, 2).astype(np.float64)
    closed = np.vstack([pts, pts[:1]])
    expected = [panel.solve(closed, np.radians(a)).cl_kutta for a in PANEL_ALPHAS_DEG]
    from foilprint.shape_targets import panel_lift_curve

    one = mirror_arrays({**{k: v[:1] for k, v in arrays.items()}, "shape": outline,
                         "panel_cl": panel_lift_curve((4.0, 4.0, 12.0))[None]})
    np.testing.assert_allclose(one["panel_cl"][0], expected, atol=1e-3)
    np.testing.assert_allclose(flipped["cond"][:, 0], -arrays["cond"][:, 0])
    np.testing.assert_allclose(flipped["loads"], [[-0.5, 0.01]] * 3)
    assert not flipped["naca_mask"].any()
    np.testing.assert_array_equal(geometry.mirror_encoder_input(flipped["shape"]), arrays["shape"])
