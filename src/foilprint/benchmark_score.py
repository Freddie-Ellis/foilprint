"""FluidsBench AirfRANS score, computed on our own validation cases.

For development only. Validation cases are official *training* cases, so
scoring models on them is allowed; the official evaluator on the *test* cases
is run once, on the final submitted model (FluidsBench forbids using test
cases to compare or select models).

What is reused from the FluidsBench repository (``../fluidsbench-submission``),
so the numbers follow the official definitions:

* boundary-layer profile extraction: ``examples/airfrans-profile-extraction/extract.py``
  (``extract_profiles``) with ``velocity-profiles-v1.json``
* profile score: ``reference.airfrans_profiles.score_airfrans_velocity_profiles``
* curve length weights: ``reference.airfrans.geometry.equal_share_dual_weights``
* force R^2: ``reference.metrics.r2_score``
* overall / field / force / diagnostic scores: ``reference.scores`` with the
  weights and caps in ``benchmark-specs/airfrans/submission-spec.json``

Repeated here (a few airfrans calls), from
``scripts/derive_airfrans_predicted_fields.derive_case`` for predictions and
``scripts/build_airfrans_scoring_support.build_case`` for the truth: surface
pressure via ``reorganize``, wall shear via ``Simulation.wallshearstress(
over_airfoil=True)``, forces via ``Simulation.force_coefficient``.

Relative L2 metrics are per case in percent, then macro-averaged over cases:
flow domain with equal node weights, airfoil curve with dual-length weights.
Nothing is read from the repository's profile-truth folders (those hold
test-case truth).
"""

from __future__ import annotations

import importlib.util
import json
import sys
from functools import cache
from pathlib import Path
from types import ModuleType
from typing import Any

import numpy as np

from . import splits

TRUTH_CACHE_VERSION: int = 1


# ------------------------------------------------------------ FluidsBench code


def fluidsbench_root() -> Path:
    return splits.spec_root().parents[1]


@cache
def _fb() -> dict[str, Any]:
    """Import the FluidsBench reference modules and the scoring declarations."""
    root = fluidsbench_root()
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    import reference.airfrans_profiles as profiles
    import reference.metrics as metrics
    import reference.scores as scores
    from reference.airfrans.geometry import equal_share_dual_weights

    path = root / "examples" / "airfrans-profile-extraction" / "extract.py"
    module_spec = importlib.util.spec_from_file_location("fluidsbench_airfrans_extract", path)
    if module_spec is None or module_spec.loader is None:
        raise ImportError(f"cannot load {path}")
    extract: ModuleType = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(extract)

    spec_dir = splits.spec_root()
    return {
        "profiles": profiles,
        "r2": metrics.r2_score,
        "scores": scores,
        "dual_weights": equal_share_dual_weights,
        "extract": extract,
        "profile_definition": json.loads((spec_dir / "velocity-profiles-v1.json").read_text(encoding="utf-8")),
        "submission_spec": json.loads((spec_dir / "submission-spec.json").read_text(encoding="utf-8")),
    }


def rel_l2_percent(pred: np.ndarray, true: np.ndarray, weights: np.ndarray | None = None) -> float:
    """100 * sqrt(sum w |e|^2 / sum w |t|^2); vector components share each point's weight."""
    pred2 = pred.reshape(len(pred), -1)
    true2 = true.reshape(len(true), -1)
    w = np.ones(len(true2)) if weights is None else np.asarray(weights, dtype=np.float64)
    num = float(np.sum(w[:, None] * (pred2 - true2) ** 2))
    den = float(np.sum(w[:, None] * true2**2))
    return 100.0 * float(np.sqrt(num / den))


# ------------------------------------------------------------------- truth


def _truth_path(cache_dir: Path, name: str) -> Path:
    return cache_dir / f"bench_truth_v{TRUTH_CACHE_VERSION}" / f"{name}.json"


def case_truth(sim: Any, name: str, split: splits.SplitId, cache_dir: Path | None) -> dict[str, Any]:
    """Reference curve pressure, wall shear, forces and profiles for one *training* case."""
    if name in splits.test_ids(split):
        raise splits.LeakageError(f"refusing to build benchmark truth for {split} test case {name}")
    path = _truth_path(cache_dir, name) if cache_dir is not None else None
    if path is not None and path.exists():
        return json.loads(path.read_text(encoding="utf-8"))
    from airfrans.reorganize import reorganize

    fb = _fb()
    curve_p = reorganize(sim.position[sim.surface], sim.airfoil_position, sim.pressure[sim.surface])[:, 0]
    (cd, _, _), (cl, _, _) = sim.force_coefficient()
    series, _ = fb["extract"].extract_profiles(sim, fb["profile_definition"], reference=True)
    truth = {
        "curve_weights": fb["dual_weights"](sim.airfoil, "Length").tolist(),
        "curve_pressure": curve_p.tolist(),
        "curve_wss": sim.wallshearstress(over_airfoil=True).tolist(),
        "cd": float(cd),
        "cl": float(cl),
        "profiles": series,
    }
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(truth), encoding="utf-8")
    return truth


# -------------------------------------------------------------------- scoring


def score_case(
    dataset_root: Path,
    name: str,
    velocity: np.ndarray,
    pressure: np.ndarray,
    split: splits.SplitId,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """Per-case metrics for one prediction in FluidsBench units.

    ``velocity`` (N, 2) in m/s and ``pressure`` (N,) kinematic in m^2/s^2,
    on the native internal mesh in its native point order.
    """
    import airfrans as af
    from airfrans.reorganize import reorganize

    fb = _fb()
    sim = af.Simulation(root=str(dataset_root), name=name)
    truth_velocity, truth_pressure = sim.velocity.copy(), sim.pressure[:, 0].copy()
    truth = case_truth(sim, name, split, cache_dir)

    velocity = np.asarray(velocity, dtype=np.float64)
    pressure = np.asarray(pressure, dtype=np.float64).reshape(-1)
    if velocity.shape != truth_velocity.shape or pressure.shape != truth_pressure.shape:
        raise ValueError(f"{name}: prediction shapes {velocity.shape}, {pressure.shape} do not match the mesh")
    sim.velocity = velocity
    sim.pressure = pressure[:, None]
    curve_p = reorganize(sim.position[sim.surface], sim.airfoil_position, sim.pressure[sim.surface])[:, 0]
    curve_wss = sim.wallshearstress(over_airfoil=True)
    (cd, _, _), (cl, _, _) = sim.force_coefficient()
    series, _ = fb["extract"].extract_profiles(sim, fb["profile_definition"], reference=False, velocity=velocity)

    weights = np.asarray(truth["curve_weights"])
    return {
        "case_id": name,
        "flow_domain_velocity_rel_l2": rel_l2_percent(velocity, truth_velocity),
        "flow_domain_pressure_rel_l2": rel_l2_percent(pressure, truth_pressure),
        "surface_pressure_rel_l2": rel_l2_percent(curve_p, np.asarray(truth["curve_pressure"]), weights),
        "surface_wall_shear_rel_l2": rel_l2_percent(curve_wss, np.asarray(truth["curve_wss"]), weights),
        "cd_pred": float(cd), "cd_true": truth["cd"], "cl_pred": float(cl), "cl_true": truth["cl"],
        "profiles_pred": series, "profiles_true": truth["profiles"],
    }


def aggregate(cases: list[dict[str, Any]]) -> dict[str, float]:
    """Split-level metrics and the official composite scores from per-case results."""
    fb = _fb()
    definition = fb["profile_definition"]
    values: dict[str, float] = {
        key: float(np.mean([c[key] for c in cases]))
        for key in ("flow_domain_velocity_rel_l2", "flow_domain_pressure_rel_l2",
                    "surface_pressure_rel_l2", "surface_wall_shear_rel_l2")
    }
    cd_t, cd_p = np.array([c["cd_true"] for c in cases]), np.array([c["cd_pred"] for c in cases])
    cl_t, cl_p = np.array([c["cl_true"] for c in cases]), np.array([c["cl_pred"] for c in cases])
    values["cd_r2"] = float(fb["r2"](cd_t, cd_p))
    values["cl_r2"] = float(fb["r2"](cl_t, cl_p))
    values["c_drag_mae"] = float(np.mean(np.abs(cd_p - cd_t)))
    values["c_lift_mae"] = float(np.mean(np.abs(cl_p - cl_t)))
    profile = fb["profiles"].score_airfrans_velocity_profiles(
        [{"cases": [{"case_id": c["case_id"], "series": c["profiles_true"]} for c in cases]}],
        [{"cases": [{"case_id": c["case_id"], "series": c["profiles_pred"]} for c in cases]}],
        station_ids=[s["id"] for s in definition["stations"]],
        quantity_ids=[q["id"] for q in definition["quantities"]],
        panel_id=definition["metric_binding"]["panel_id"],
    )
    values["velocity_profile_r2"] = float(profile["value"])
    spec = fb["submission_spec"]
    values["overall_score"] = float(fb["scores"].composite_overall_score(values, spec["overall_score_composite"]))
    values.update(fb["scores"].composite_component_group_scores(
        values, spec["overall_score_composite"], spec["component_score_groups"]
    ))
    values["case_count"] = float(len(cases))
    return values


def component_breakdown(values: dict[str, float]) -> dict[str, float]:
    """Each component's 0-100 score and its points contributed to the overall score."""
    out: dict[str, float] = {}
    for comp in _fb()["submission_spec"]["overall_score_composite"]["components"]:
        v = values[comp["metric_id"]]
        if comp["transform"] == "bounded_error":
            s = float(np.clip(100.0 * (1.0 - v / comp["cap"]), 0.0, 100.0))
        else:
            s = float(100.0 * np.clip(v, 0.0, 1.0))
        out[f"{comp['metric_id']}_score"] = s
        out[f"{comp['metric_id']}_points"] = s * comp["weight"]
    return out
