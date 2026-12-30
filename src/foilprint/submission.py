"""Write the FluidsBench entry files that go with the test predictions.

Run after ``final_training``, ``refit_drag`` (``scarce`` only) and ``predict_test``, whose ``ENTRY`` setting this uses.
The first ``full`` entry also needs the sacct record saved from Iridis (see ``compute_accounting``). Fill in the settings block, then:

    python -m foilprint.submission

Into ``ENTRY_DIR`` (``predict_test``'s output folder, next to ``predictions/``) it writes:

* ``entry.json``: which submission and split this is;
* ``package-config.json``: method, parameter counts, training compute, checkpoint digests and inference timing;
* ``discretization-cases.jsonl``: the point counts of every test case, in the official order.

The training compute is that of the submitted model: its shape encoder and flow network, timed by ``final_training``. The
cross-validation, data preparation and (for ``full``) unused CPU refit are stated in the notes, not added to it.

Counts, digests, timings and compute are read from the artefacts themselves, not typed in. ``scripts/airfrans.py
package`` (Linux) runs FluidsBench's full contributor validation on them; ``tests/test_submission.py`` checks the same
records against its JSON schemas. No score or test-case truth is read here.
"""

from __future__ import annotations

import json
import math
import statistics
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import torch

from . import drag_gp, paths, splits, wall_forces
from .compute_accounting import StageCompute, read_jobs, stage_compute
from .flow_data import BASE_FEATURE_NAMES, NEAREST_WALL_FEATURES
from .final_training import ENCODER_STAGE, FLOW_STAGE, TIMING_FILE
from .flow_sweep import SweepConfig, load_sweep
from .predict_test import ENTRY, OUT_DIR
from .refit_drag import RECORD_FILE
from .train_flow import FlowTrainConfig, load_encoder
from .train_shape import ShapeTrainConfig

Json = dict[str, Any]

# ------------------------------------------------------------ settings
# The sweep file's name and the end of the submission id, per entry.
SHORT_NAMES: dict[str, tuple[str, str]] = {
    "full": ("full", "full-v1"), "full_v2": ("full_v2", "full-v2"), "scarce": ("scarce", "scarce-v1"),
    "scarce_v2": ("scarce_v2", "scarce-v2"),
    "aoa_extrapolation": ("aoa_final", "aoa-extrapolation-v1")}
SWEEP_CONFIG: Path = paths.REPO / "configs" / f"flow_sweep_{SHORT_NAMES[ENTRY][0]}.toml"
ENTRY_DIR: Path = OUT_DIR
SACCT_FILE: Path = paths.REPO / "results" / "sacct.txt"  # read for the first ``full`` entry only
# Scores of the drag GP options on the `scarce` folds (docs/history.md, section 24); read for both ``scarce`` entries.
DRAG_OPTION_SCORES: Path = paths.REPO / "results" / "scarce-drag-options"
# The hold-out runs behind the `aoa_extrapolation` choices (docs/aoa-extrapolation-plan.md), as run folders: the baseline
# on unseen angles, its control on seen angles, and mirrored airfoils on unseen angles. Read for that split only.
AOA_RUNS: tuple[Path, Path, Path] = (
    paths.RUNS_DIR / "flow" / "aoa-baseline1" / "short" / "fold0",
    paths.RUNS_DIR / "flow" / "aoa-baseline1" / "short" / "fold1",
    paths.RUNS_DIR / "flow" / "aoa-mirror1" / "short" / "fold0",
)
# The first ``full`` entry's sweep, whose scores the second one's notes compare with. Read for ``full_v2`` only.
FIRST_FULL_SELECTION: Path = paths.RUNS_DIR / "flow" / "full-sweep2" / "selection.json"
SUBMISSION_ID: str = f"foilprint-{SHORT_NAMES[ENTRY][1]}"
MODEL_NAME: str = "foilprint (shape encoder + panel prior + FiLM MLP)"  # the leaderboard shows this
SUBMITTER_NAME: str | None = "Freddie Ellis"
INSTITUTION: str | None = "pinnit"
RESULT_LICENSE: str | None = "CC-BY-4.0"  # credit required, any use allowed
PAPER_URL: str = "https://freddie-ellis.github.io/pinnit-site/projects/foilprint.html"  # the project page
# ---------------------------------------------------------------------

# CPU of each Iridis node, as the jobs' own lscpu line recorded it (hpc/env.sh). A stage that ran on any other node
# is refused until its log has been checked and the node added here.
NODE_CPUS: dict[str, str] = {f"red{n}": "EPYC 9654" for n in (6081, 6082, 6083, 6084, 6085)}

FLOW, ENCODER, HEADS, GP = "flow-network", "shape-encoder", "shape-training-heads", "drag-gp"
DOMAIN_SUPPORT, CURVE_SUPPORT = "two-dimensional-domain-native", "airfoil-curve-native"
FORCE_SUPPORT = "airfoil-force-coefficients-native"
OUTPUT_ID, CURVE_INPUT_ID, DOMAIN_INPUT_ID = "native-domain-velocity-pressure", "airfoil-geometry", "domain-points"
OUTLINE_ENTITY, CURVE_ENTITY, DOMAIN_ENTITY = "outline_points", "airfoil_curve_points", "domain_points"

ROLES_NOTE: str = (
    "The submitter led the project, chose the methods and experiments, ran the training and the official evaluation, "
    "and is responsible for the result. AI assistance: Anthropic's Claude (Claude Code) wrote the code and drafted the "
    "documentation, with input on the method and analysis. "
)
DATA_USE_NOTES: dict[str, str] = {
    "full": (
        "Test cases were not used for training, normalisation, model selection or early stopping; every design choice"
        " was made on validation folds of the 800 official training cases."
    ),
    "scarce": (
        "Test cases were not used for training, normalisation, model selection or early stopping. Every weight and "
        "statistic of this model comes from the 200 official training cases of the scarce split. The network is the same "
        "as in our full split entry, with an improved drag correction. In cross validation, one airfoil with separated "
        "flow and very high drag distorted the drag model for the other airfoils, so the drag model now uses the "
        "logarithm of drag and the panel method's suction peak. That airfoil itself is still predicted poorly when held "
        "out. The training length and the drag model were chosen on validation folds of the 200 scarce training cases."
    ),
    # {overlap} and {scarce_overlap} are counted from the official case lists (``data_use_note``).
    "aoa_extrapolation": (
        "Test cases of this split were not used for training, normalisation or early stopping: every weight and "
        "statistic of this model comes from its 804 official training cases. The network and training length are the "
        "same as in our full split entry, and the drag model the same as in our scarce entry. Those were chosen on "
        "validation folds of the training cases of those splits, of which {overlap} (full) and {scarce_overlap} "
        "(scarce) are test cases here, so the design is not independent of this test set. On this split's own training "
        "cases, a model trained on 0 to 10 degrees and scored on the cases outside that range was used to keep the "
        "drag correction and to reject mirrored airfoils as extra training data. That check contains no stalled airfoil."
    ),
}
# The second ``full`` and ``scarce`` entries: added to the split's note, and their change summaries.
V2_NOTES: dict[str, str] = {"full": (
    " This entry replaces foilprint-full-v1, whose test score was known when it was developed. Its two changes, a smooth "
    "prior along the wall and a drag model on the logarithm of drag, were chosen on the same validation folds, not on "
    "test results."
), "scarce": (
    " This entry replaces foilprint-scarce-v1. Its one change is a smooth prior along the wall, chosen on validation folds "
    "of the full split's training cases and confirmed on the scarce folds before this model was evaluated. The test scores "
    "of foilprint-scarce-v1 and of our second full split entry, which have the same test cases, were known by then, but "
    "were not used for the choice."
)}
V2_CHANGES: dict[str, str] = {"full": (
    "New model, trained again from scratch. The panel method prior is now smooth along the wall, and the drag Gaussian "
    "process models the logarithm of pressure drag. All other settings are those of version 1."
), "scarce": (
    "New model, trained again from scratch. The panel method prior is now smooth along the wall. All other settings are "
    "those of version 1."
)}
# Whose training cases chose the network's settings: the end of each checkpoint's selection rule.
SETTINGS_SOURCE: dict[str, str] = {
    "full": ".", "scarce": " of the full split (network) and the scarce split (training length).",
    "aoa_extrapolation": " of the full split.",
}
# Where the drag GP's two options came from, as named on the leaderboard.
DRAG_CREDIT: str = (
    "Modelling the logarithm of drag was adopted from published scarce entries: Stochos DIM-GP, Simullus-AeroPhys, "
    "Potential-flow Transolver ensemble + GP drag correction, and Panel-prior FiLM MLP ensemble (5 members) with drag "
    "correction."
)
PEAK_CREDIT: str = " The first and last of these also use the panel method's lowest Cp as an input."


def data_use_note(split: splits.SplitId, version: int = 1, data_root: Path = paths.DATASET_ROOT) -> str:
    """The split's ``DATA_USE_NOTES`` entry, with its overlap with the other splits' training cases counted."""
    if version == 2:
        if split not in V2_NOTES:
            raise ValueError(f"no note is written for version 2 of the {split} entry")
        return DATA_USE_NOTES[split] + V2_NOTES[split]
    if split != "aoa_extrapolation":
        return DATA_USE_NOTES[split]
    test = splits.test_ids(split)
    overlap, scarce = (len(test & set(splits.training_cases(data_root, s))) for s in ("full", "scarce"))
    return DATA_USE_NOTES[split].format(overlap=overlap, scarce_overlap=scarce)


@dataclass
class Model:
    """The refit model's files, as ``predict_test`` loaded them."""

    flow_cfg: FlowTrainConfig
    shape_cfg: ShapeTrainConfig
    train_cases: list[str]
    parameters: dict[str, int]  # component id -> count
    checkpoints: Json  # checkpoints.json
    drag_refit: Json | None  # refit_drag's record, when the drag GP was refitted after training


def load_model(checkpoints: Json) -> Model:
    """Configs and exact parameter counts, read from the checkpoint files the predictions used."""
    if "drag_gp" not in checkpoints:
        raise ValueError("the predictions did not use the drag projection; this record describes a model that does")
    flow: Json = torch.load(checkpoints["flow_model"]["path"], map_location="cpu", weights_only=False)
    encoder, shape = load_encoder(Path(checkpoints["shape_encoder"]["path"]), torch.device("cpu"))
    gp = drag_gp.DragGP.load(Path(checkpoints["drag_gp"]["path"]))
    in_encoder = sum(p.numel() for p in encoder.encoder.parameters())
    refit_record = Path(checkpoints["flow_model"]["path"]).parent / RECORD_FILE
    return Model(
        drag_refit=json.loads(refit_record.read_text(encoding="utf-8")) if refit_record.exists() else None,
        flow_cfg=FlowTrainConfig.from_saved(flow["config"]), shape_cfg=ShapeTrainConfig(**shape["config"]),
        train_cases=flow["train_cases"], checkpoints=checkpoints,
        parameters={
            FLOW: sum(t.numel() for t in flow["model"].values()),
            ENCODER: in_encoder,
            HEADS: sum(p.numel() for p in encoder.parameters()) - in_encoder,
            GP: len(gp.theta),
        },
    )


# ------------------------------------------------------------- methodology


SMOOTH_PRIOR_NOTE: dict[bool, str] = {False: "", True: (
    "Along the wall the prior is interpolated between panels, because a panel method's velocity is jagged that close "
    "to its panels. ")}


def architecture(m: Model) -> Json:
    f, s, n = m.flow_cfg, m.shape_cfg, m.parameters
    total = sum(n.values())
    outline = 2 * s.n_per_side
    latent = [ENCODER, FLOW, GP]
    gp_options = ""
    if f.drag_gp_log:
        gp_options += "It models the logarithm of pressure drag. "
    if f.drag_gp_suction_peak:
        gp_options += "The panel method's suction peak is one of its inputs. "
    if gp_options:
        gp_options += DRAG_CREDIT + (PEAK_CREDIT if f.drag_gp_suction_peak else "") + " "

    def component(cid: str, family: str, role: str, description: str) -> Json:
        return {"id": cid, "family": family, "role": role, "description": description, "parameter_count": n[cid]}

    def setting(sid: str, components: list[str], value: int | float | str, description: str) -> Json:
        return {"id": sid.replace("_", "-"), "component_ids": components, "name": sid, "value": value,
                "description": description}

    def feature(fid: str, components: list[str], domain: str, count: int, description: str) -> Json:
        return {"id": fid.replace("_", "-"), "component_ids": components, "name": fid, "domain": domain,
                "component_count": count, "description": description}

    return {
        "description": (
            "A physics prior corrected by a small network. A Hess-Smith panel method with a law of the wall boundary "
            "layer gives velocity and pressure at every mesh point. " + SMOOTH_PRIOR_NOTE[f.smooth_prior] + "A shape encoder compresses the airfoil outline "
            f"to {s.latent} numbers, which with angle of attack and Reynolds number condition, through FiLM scales "
            "and shifts, a network that predicts, at each point, the correction to the prior. A Gaussian process predicts "
            "each case's pressure drag, and the wall pressure is moved by the smallest amount that matches it at "
            f"unchanged lift. {n[FLOW] + n[ENCODER] + n[GP]:,} of the {total:,} parameters are used for prediction; "
            "the other shape autoencoder parts are used in training only."
        ),
        "total_parameter_count": total,
        "parameter_count_basis": "exact",
        "submitter_trainable_parameter_count": total,
        "components": [
            component(FLOW, "FiLM conditioned residual MLP", "Predicts the correction to the physics prior.",
                      f"{f.depth} residual layers of width {f.width}, h + GELU((1 + gamma) W h + beta), applied to "
                      f"each mesh point separately. A generator MLP with {f.cond_hidden} hidden units maps the "
                      "case's condition to gamma and beta for every layer. Velocity corrections are multiplied by "
                      f"d / (d + {f.wall_scale:g}), d being wall distance in chords, so velocity is exactly zero on the wall. A "
                      "fourth output, turbulent viscosity, only helps training."),
            component(ENCODER, "MLP encoder", "Compresses the airfoil outline into the shape latent.",
                      f"MLP from {outline} outline points (x, y) to {s.latent} numbers, {s.hidden} hidden units in "
                      "two layers. Frozen while the flow network trains."),
            component(HEADS, "MLP decoder and prediction heads",
                      "Training only: stored in the encoder checkpoint, not run for prediction.",
                      "Reconstruct the outline and predict NACA parameters, the panel method's lift curve and CFD "
                      "lift and drag from the latent, so that it carries aerodynamic information. The NACA head's "
                      f"5 digit reflex output had loss weight {s.weights['reflex']:g}."),
            component(GP, "Exact Gaussian process", "Predicts pressure drag for the drag projection.",
                      "Squared exponential kernel with one length scale per input. " + gp_options +
                      "The count is its fitted "
                      "hyperparameters (length scales, amplitude, noise). It also stores its training inputs and "
                      f"one weight for each of the {len(m.train_cases)} training cases, which are not counted."),
        ],
        "key_hyperparameters": [
            setting("flow_width", [FLOW], f.width, "Hidden width of the flow network."),
            setting("flow_depth", [FLOW], f.depth, "Number of FiLM conditioned residual layers."),
            setting("latent_size", [ENCODER, HEADS], s.latent, "Size of the shape latent."),
            setting("prior_panels_per_side", [FLOW], f.prior_panels, "Panels per airfoil side in the panel method."),
            setting("wall_fraction", [FLOW], f.wall_fraction,
                    "Share of each training sample drawn from wall and near wall points; chosen by 5 fold "
                    "cross validation" + ("." if f.split == "full" else " on the full split's training cases.")),
            setting("wall_weight", [FLOW], f.wall_weight, "Loss weight on wall and near wall points."),
        ],
        "input_features": [
            feature("airfoil_outline", [ENCODER], "curve", 2,
                    f"x, y of {outline} outline points generated from the NACA parameters in the case name."),
            feature("shape_latent", [FLOW, GP], "case", s.latent, "The shape encoder's output."),
            feature("flow_condition", [FLOW, GP], "case", 2, "Angle of attack (degrees) and log10 Reynolds number."),
            *([feature("panel_suction_peak", [GP], "case", 1, "log(1 - Cp) at the panel method's lowest wall Cp.")]
              if f.drag_gp_suction_peak else []),
            feature("mesh_and_prior", [FLOW], "domain", len(BASE_FEATURE_NAMES),
                    "Position, wall distance and its log, wall normal and on wall flag (wall points only), prior "
                    "velocity and Cp, estimated log10 y+, and boundary layer fraction."),
            feature("nearest_wall", [FLOW], "domain", len(NEAREST_WALL_FEATURES),
                    "At the nearest wall point: outward normal, log10 curvature, signed surface position, and the "
                    "panel method's Cp and tangential speed."),
        ],
        "predicted_fields": [
            {"field_id": f"{DOMAIN_SUPPORT}.U", "domain": "domain", "component_count": 2,
             "component_ids": [ENCODER, FLOW], "production": "direct_model_output",
             "description": "Cartesian velocity on every native 2D flow domain point: prior plus network correction."},
            {"field_id": f"{DOMAIN_SUPPORT}.p", "domain": "domain", "component_count": 1, "component_ids": latent,
             "production": "direct_model_output",
             "description": "Kinematic pressure on every native 2D flow domain point: prior plus network correction, "
                            "with the drag projection applied on wall points."},
            {"field_id": f"{CURVE_SUPPORT}.p", "domain": "curve", "component_count": 1, "component_ids": latent,
             "production": "derived_from_model_output",
             "description": "The domain pressure at the native surface points, reordered onto the airfoil curve by "
                            "the official evaluator."},
        ],
    }


def gpu_model(hardware: Json) -> str:
    """The GPU's name without its vendor, as ``torch`` reported it (e.g. "NVIDIA T500", "Tesla T4")."""
    if "gpu" not in hardware:
        raise ValueError("this was timed on a CPU; the record describes single-GPU runs")
    return hardware["gpu"].removeprefix("NVIDIA ")


def final_compute(training: Json, stage: str, notes: str) -> Json:
    """One final-training stage's compute record, from ``final_training``'s own timer on its one GPU."""
    hw, hours = training["hardware"], training["stages"][stage]["wall_seconds"] / 3600
    return {
        "hardware": f"1 x NVIDIA {gpu_model(hw)}, {hw['cpu_model']} ({hw['logical_cpus']} logical CPUs); "
                    f"{hw['platform']}. Python {hw['python']}, PyTorch {hw['torch']}.",
        "accelerator": {"type": "gpu", "vendor": "NVIDIA", "model": gpu_model(hw)},
        "hardware_identity_basis": "machine_recorded",
        "devices_per_job": 1, "max_concurrent_device_count": 1,
        "campaign_wall_time_hours": round(hours, 4), "aggregate_device_hours": round(hours, 4),
        "measurement_basis": "measured", "cost_scope": "final_training",
        "measurement_notes": "Wall time of the training process's own timer, on one GPU. " + notes,
    }


def separate_compute_note(sweep: SweepConfig, compute: dict[str, StageCompute]) -> str:
    """The Iridis work that is not in the training totals, in core hours from Slurm's records."""
    unknown = sorted({n for c in compute.values() for n in c.nodes} - set(NODE_CPUS))
    if unknown:
        raise ValueError(f"CPU model not recorded for nodes {unknown}: check their job logs, then add to NODE_CPUS")
    cpus = " and ".join(sorted({NODE_CPUS[n] for c in compute.values() for n in c.nodes}))
    prepare, folds, refit = compute["fp_prepare"], compute["fp_flow"], compute["fp_refit"]
    return (
        f"Done separately and not included: {sweep.k} fold cross validation of {len(sweep.candidates)} settings "
        f"({len(sweep.tasks())} runs, {folds.core_hours:,.0f} CPU core hours, including tasks that hit the time limit), "
        f"which chose the setting used here; data preparation with the cross validation's shape encoders "
        f"({prepare.core_hours:,.0f} core hours), whose cached physics priors and point features this training "
        f"reads; and a first version of this final training on CPU ({refit.core_hours:,.0f} core hours), replaced by "
        f"this one before any test case was scored. All ran on AMD {cpus} nodes; hours are allocated cores x elapsed "
        "time from Slurm accounting. Earlier single fold development runs on a laptop GPU are not included either."
    )


def mean_fold_score(selection: Path) -> float:
    """The chosen candidate's mean validation score with the drag projection."""
    s = json.loads(selection.read_text(encoding="utf-8"))
    return next(c for c in s["candidates"] if c["name"] == s["chosen"])["bench_proj_overall_score"]["mean"]


def drag_option_score(scores_dir: Path, folds: list[int], option: str) -> float:
    """The first `scarce` entry's mean validation score with one of the drag GP's options."""
    return statistics.mean(json.loads((scores_dir / f"fold{i}.json").read_text(encoding="utf-8"))["scores"][option][
        "overall_score"] for i in folds)


def v2_compute_note(sweep: SweepConfig, first_score: float) -> str:
    """A second entry's folds: their time, and their mean score against the first entry's on the same folds."""
    hours = sum(json.loads((sweep.out_dir / c.name / f"fold{i}" / "metrics.json").read_text(encoding="utf-8"))["time_s"]
                for c in sweep.candidates for i in sweep.folds) / 3600

    return (
        f"Done separately and not included: {sweep.k} fold cross validation of these settings ({len(sweep.tasks())} runs, "
        f"{hours:.1f} hours of network training in total, each on 16 CPU cores of a university cluster). The mean "
        f"FluidsBench validation score was {mean_fold_score(sweep.out_dir / 'selection.json'):.2f}, against "
        f"{first_score:.2f} for version 1 on the same folds. The cached physics priors and point features this "
        "training reads were made for version 1; its entry describes them and the development of the other settings. "
        "Short development runs on a laptop GPU are not included either."
    )


def scarce_compute_note(sweep: SweepConfig, scores_dir: Path) -> str:
    """The `scarce` work that is not in the training totals, and how the drag GP's options were chosen."""
    hours = sum(json.loads((sweep.out_dir / c.name / f"fold{i}" / "metrics.json").read_text(encoding="utf-8"))["time_s"]
                for c in sweep.candidates for i in sweep.folds) / 3600
    before, after = (drag_option_score(scores_dir, sweep.folds, key) for key in ("submitted", "log+peak"))
    return (
        f"Done separately and not included: {sweep.k} fold cross validation of {len(sweep.candidates)} training lengths "
        f"({len(sweep.tasks())} runs, {hours:.1f} GPU hours of network training on Tesla T4), which chose the length used "
        "here; and data preparation on a laptop, not timed, whose cached physics priors and point features this "
        "training reads. The drag model's options were then compared on the same folds: the mean FluidsBench validation "
        f"score was {before:.2f} with the drag model of our full split entry and {after:.2f} with the one used here. The "
        "development of the design for the full split is described in that entry and not included either."
    )


def aoa_compute_note(runs: tuple[Path, Path, Path]) -> str:
    """The `aoa_extrapolation` work that is not in the training totals, and what it decided."""
    unseen, seen, mirrored = (json.loads((r / "metrics.json").read_text(encoding="utf-8")) for r in runs)
    hours = sum(r["time_s"] for r in (unseen, seen, mirrored)) / 3600
    key = "bench_proj_overall_score"
    return (
        f"Done separately and not included: {len(runs)} short development runs ({hours:.1f} GPU hours of network training on a "
        "laptop NVIDIA T500) on this split's training cases, and data preparation on the laptop, not timed, whose "
        "cached physics priors and point features this training reads. Trained on 0 to 10 degrees and scored on the "
        f"training cases outside that range, the FluidsBench score was {unseen['bench_overall_score']:.2f} without the "
        f"drag correction, {unseen[key]:.2f} with it, and {mirrored[key]:.2f} with mirrored airfoils added. The same "
        f"training on cases from all angles scored {seen[key]:.2f} on held out cases. The development of the design for "
        "the full and scarce splits is described in those entries and not included either."
    )


def training_stages(m: Model, sweep: SweepConfig, separate_note: str, training: Json) -> list[Json]:
    f, s = m.flow_cfg, m.shape_cfg
    w = s.weights
    n_cases = len(m.train_cases)
    flow = training["stages"][FLOW_STAGE]

    def adamw(lr: float, decay: float) -> list[Json]:
        return [{"name": "AdamW", "learning_rate": lr, "schedule": f"One cycle; the rate given is its maximum. "
                                                                   f"Weight decay {decay:g}."}]

    return [
        {
            "id": "shape-autoencoder", "status": "performed_by_submitter", "component_ids": [ENCODER, HEADS],
            "description": f"Multitask training of the shape autoencoder on all {n_cases} official training cases.",
            "procedure": {
                "kind": "gradient_based",
                "loss": {
                    "description": "Mean squared error on the outline, NACA parameters, panel method lift curve and "
                                   "CFD lift and drag; cross entropy on the NACA series.",
                    "weighting": ", ".join(f"{k} {v:g}" for k, v in w.items()),
                },
                "optimizers": adamw(s.lr, s.weight_decay),
                "batch": {"value": s.batch, "unit": "cases", "gradient_accumulation_steps": 1},
                "duration": {"epochs": s.epochs, "optimizer_steps": s.epochs * math.ceil(n_cases / s.batch)},
            },
            "run_count": 1, "stochastic": True, "random_seeds": [s.seed],
            "compute": final_compute(training, ENCODER_STAGE, "Includes reading its data."),
        },
        {
            "id": "flow-network", "status": "performed_by_submitter", "component_ids": [FLOW, GP],
            "description": f"The flow network trained once on all {n_cases} official training cases, with "
                           + ("the settings of our full split entry" if f.split == "aoa_extrapolation"
                              else "the setting chosen by cross validation") + ". The drag Gaussian process is then fitted on the same cases "
                           "by maximum marginal likelihood (L-BFGS), on the CPU.",
            "procedure": {
                "kind": "gradient_based",
                "loss": {
                    "description": "Mean squared error on normalised corrections to velocity and Cp and on turbulent "
                                   "viscosity.",
                    "weighting": f"Wall and near wall points x{f.wall_weight:g}; channels u, v, Cp, viscosity: "
                                 f"{', '.join(f'{v:g}' for v in f.channel_weights)}. Velocity is not learned on the "
                                 "wall.",
                },
                "optimizers": adamw(f.lr, f.weight_decay),
                "batch": {"value": f.cases_per_step, "unit": f"cases, {f.points_per_case} points each",
                          "gradient_accumulation_steps": 1},
                "duration": {"epochs": f.epochs, "optimizer_steps": f.epochs * math.ceil(n_cases / f.cases_per_step)},
            },
            "run_count": 1, "stochastic": True, "random_seeds": [f.seed],
            "compute": final_compute(
                training, FLOW_STAGE,
                f"The network's training loop took {flow['network_seconds'] / 3600:.2f} h of it; the rest is reading "
                "the data and the drag GP fit, with the GPU idle. "
                + ("The run was interrupted and resumed from its last checkpoint; work after that checkpoint is not "
                   "counted. " if flow["resumed"] else "")
                + (f"That drag GP was then replaced by the one used here, fitted in {m.drag_refit['wall_seconds']:.0f} s "
                   f"on a laptop CPU ({m.drag_refit['hardware']['cpu_model']}), which is not counted. "
                   if m.drag_refit else "")
                + separate_note),
        },
    ]


def inference_compute(timing: Json) -> Json:
    hw = timing["hardware"]
    runs = [{"wall_time_seconds": r["wall_time_seconds"], "aggregate_device_time_seconds": r["wall_time_seconds"]}
            for r in timing["runs"]]
    return {
        "status": "measured",
        "timing_protocol": timing["timing_protocol"],
        "hardware": f"Laptop: 1 x NVIDIA {gpu_model(hw)}, {hw['cpu_model']}; {hw['platform']}.",
        "accelerator": {"type": "gpu", "vendor": "NVIDIA", "model": gpu_model(hw)},
        "hardware_identity_basis": "machine_recorded",
        "devices_per_job": 1, "max_concurrent_device_count": 1, "max_concurrent_jobs": 1,
        "case_count": timing["case_count"],
        "campaign_wall_time_seconds": timing["campaign_wall_time_seconds"],
        "aggregate_device_time_seconds": timing["campaign_wall_time_seconds"],
        "campaign_runs": runs,
        "setup_wall_time_seconds": timing["setup_wall_time_seconds"],
        "peak_device_memory_bytes": None,
        "includes_preprocessing": True, "includes_mapping": True,
        "execution": {
            "precision": "fp32", "batch_size": timing["points_per_forward_pass"], "batch_unit": "mesh points of one case per pass",
            "warmup_cases": timing["warmup_cases"],
            "software": f"Python {hw['python']}, PyTorch {hw['torch']}, NumPy {hw['numpy']}",
            "notes": "The networks run in fp32 on the GPU, and the panel method's velocities at the mesh points in "
                     "fp64 on the GPU. The panel solve, nearest wall search and drag projection run on the CPU. "
                     "Nothing is cached between cases.",
        },
        "measurement_notes": "Wall time is the sum of the timers of each case, cases run one after another. Timed region: "
                             + timing["timed_region"] + " Device time counts the one GPU for the whole timed region, "
                             "although it is idle during the CPU parts.",
    }


def methodology(m: Model, sweep: SweepConfig, separate_note: str, training: Json, timing: Json, version: int) -> Json:
    f = m.flow_cfg
    roles: dict[str, tuple[list[str], str]] = {
        "flow_model": ([FLOW], "Flow network weights and normalisation statistics."),
        "shape_encoder": ([ENCODER, HEADS], "Shape autoencoder; only its encoder is run."),
        "drag_gp": ([GP], "Drag Gaussian process: hyperparameters and stored training inputs."),
    }
    return {
        "format": "fluidsbench-method-v1",
        "record_kind": "submitter_reported",
        "record_note": ROLES_NOTE + data_use_note(f.split, version),
        "architecture": architecture(m),
        "data_handling": {
            "normalization": "Inputs, targets and each case's condition are standardised with means and standard "
                             "deviations of the official training cases only. Velocity is divided by the free stream "
                             "speed and pressure by the free stream dynamic pressure.",
            "preprocessing": f"For each case: panel method with {f.prior_panels} panels per side, law of the wall "
                             "boundary layer, and the nearest wall point of every mesh point. These use only the "
                             "geometry, angle of attack and Reynolds number.",
            "sampling": f"Training keeps {f.pool_points} points per case, always including every wall and near wall "
                        f"point, and draws {f.points_per_case} of them per case at each step, {f.wall_fraction:.0%} "
                        "from the wall and near wall points. Prediction uses every native mesh point.",
        },
        "training": {"stages": training_stages(m, sweep, separate_note, training)},
        "checkpoints": [
            {"id": cid.replace("_", "-"), "component_ids": components, "sha256": m.checkpoints[cid]["sha256"],
             "digest_scope": "raw_loaded_file", "bytes_description": "Raw bytes of the file loaded for prediction.",
             "role": role,
             "selection_rule": "Maximum marginal likelihood fit on the official training cases." if cid == "drag_gp"
                               else "Last epoch of the fixed training budget; settings chosen by 5 fold "
                                    "cross validation on the official training cases"
                                    + SETTINGS_SOURCE[f.split]}
            for cid, (components, role) in roles.items()
        ],
        "inference_compute": inference_compute(timing),
    }


# ---------------------------------------------------------- discretization


def per_case(values: list[int]) -> Json:
    return {"kind": "per_case", "minimum": min(values), "median": statistics.median(values), "maximum": max(values)}


def fixed(value: int) -> Json:
    return {"kind": "fixed", "value": value}


def representation(kind: str, counts: dict[str, Json], connectivity: str, sampling: Json | None = None,
                   notes: str | None = None, record_id: str | None = None) -> Json:
    out: Json = {
        "used": True, "representation": kind,
        "entity_counts": [{"entity": e, "count": c} for e, c in counts.items()],
        "native_comparison": {"status": "not_applicable"}, "sampling": sampling or {"kind": "none"},
        "domain": {"kind": "full_dataset_domain"}, "connectivity": connectivity,
    }
    if notes:
        out["notes"] = notes
    if record_id:
        out["case_record_id"] = record_id
    return out


def test_case_counts(predictions: Path, names: list[str]) -> dict[str, tuple[int, int]]:
    """(domain points, airfoil points) of each test case, from its prediction file."""
    counts: dict[str, tuple[int, int]] = {}
    for name in names:
        with np.load(predictions / f"{name}.npz") as f:
            counts[name] = (len(f["internal_points"]), len(f["airfoil_points"]))
    return counts


def spatial_discretization(
    m: Model, counts: dict[str, tuple[int, int]], train_curve_points: list[int], points_per_pass: int,
) -> Json:
    f = m.flow_cfg
    outline = {OUTLINE_ENTITY: fixed(2 * m.shape_cfg.n_per_side)}
    domain = {DOMAIN_ENTITY: per_case([n for n, _ in counts.values()])}
    curve = {CURVE_ENTITY: per_case([n for _, n in counts.values()])}
    drawn: Json = {"kind": "resampled_each_epoch", "seed": f.seed,
                   "method": f"uniform within two groups, {f.wall_fraction:.0%} from wall and near wall points"}
    pool_note = (f"Points drawn per case at each step, from a fixed random pool of {f.pool_points} per case that "
                 "holds every wall and near wall point.")

    def mapping(support: str, method: Json) -> Json:
        return {"support_id": support, "source_output_id": OUTPUT_ID, "method": method,
                "implementation": "scripts/derive_airfrans_predicted_fields.py",
                "extrapolation_policy": "forbidden", "unmapped_fraction": 0.0, "extrapolated_fraction": 0.0,
                "final_coverage_fraction": 1.0}

    def rule(rule_id: str) -> Json:
        return {"kind": "reference_rule", "rule_id": rule_id, "rule_version": "1"}

    return {
        "training": {
            "surface_input": representation("airfoil outline points", outline, "participant_generated",
                                            notes="Cosine spaced, generated from the NACA parameters."),
            "surface_supervision": representation(
                "native airfoil points", {CURVE_ENTITY: per_case(train_curve_points)}, "none",
                notes="Pressure at the wall points. All are in the training pool; each step draws some of them."),
            "volume_input": representation("native mesh points", {DOMAIN_ENTITY: fixed(f.points_per_case)}, "none",
                                           drawn, pool_note),
            "volume_supervision": representation("native mesh points", {DOMAIN_ENTITY: fixed(f.points_per_case)},
                                                 "none", drawn, pool_note),
        },
        "inference": {
            "geometry_dependency": "native_cfd_mesh",
            "surface_input": representation(
                "generated outline and native airfoil points", {**outline, **curve}, "native",
                notes="The outline feeds the shape encoder; the native points give wall normals and the drag "
                      "projection's weights.", record_id=CURVE_INPUT_ID),
            "volume_input": representation("native mesh points", domain, "none", record_id=DOMAIN_INPUT_ID,
                                           notes="Positions and wall distance only; no flow field is read."),
            "direct_outputs": [{
                "id": OUTPUT_ID, "domain": "volume",
                "representation": representation("native mesh points", domain, "none",
                                                 notes="The last pass of each case has fewer points."),
                "queries_per_forward_pass": fixed(points_per_pass),
            }],
            "mappings": [mapping(DOMAIN_SUPPORT, {"kind": "identity"}),
                         mapping(CURVE_SUPPORT, rule("airfrans-surface-subset-reorganize-v1")),
                         mapping(FORCE_SUPPORT, rule("airfrans-force-integration-v1"))],
        },
    }


def case_record(submission_id: str, split: str, name: str, n_domain: int, n_curve: int, n_outline: int) -> Json:
    def entity(name_: str, count: int) -> Json:
        return {"entity": name_, "count": count}

    def mapping(support: str, count: int) -> Json:
        return {"support_id": support, "source_output_id": OUTPUT_ID, "support_count": count, "scored_count": count,
                "unmapped_count": 0, "extrapolated_count": 0, "final_coverage_fraction": 1.0}

    return {
        "$schema": "https://fluidsbench.org/schemas/v3/discretization-case.schema.json", "schema_version": "1.0",
        "submission_id": submission_id, "dataset_id": "airfrans", "split_id": split, "case_id": name,
        "inference": {
            "inputs": [
                {"id": CURVE_INPUT_ID, "entity_counts": [entity(OUTLINE_ENTITY, n_outline),
                                                         entity(CURVE_ENTITY, n_curve)]},
                {"id": DOMAIN_INPUT_ID, "entity_counts": [entity(DOMAIN_ENTITY, n_domain)]},
            ],
            "direct_outputs": [{"id": OUTPUT_ID, "entity_counts": [entity(DOMAIN_ENTITY, n_domain)]}],
            "mappings": [mapping(DOMAIN_SUPPORT, n_domain), mapping(CURVE_SUPPORT, n_curve),
                         mapping(FORCE_SUPPORT, 1)],
        },
    }


# --------------------------------------------------------------------- run


def run_submission(
    entry_dir: Path = ENTRY_DIR, sweep_config: Path = SWEEP_CONFIG, sacct_file: Path = SACCT_FILE,
    submission_id: str = SUBMISSION_ID, submitter: str | None = SUBMITTER_NAME, institution: str | None = INSTITUTION,
    result_license: str | None = RESULT_LICENSE, cache_dir: Path = paths.CACHE_DIR, log: splits.Log = print,
    scores_dir: Path = DRAG_OPTION_SCORES, aoa_runs: tuple[Path, Path, Path] = AOA_RUNS,
    first_selection: Path = FIRST_FULL_SELECTION,
) -> Json:
    """Write the three entry files and return the package config."""
    undecided = [label for label, value in (("SUBMITTER_NAME", submitter), ("INSTITUTION", institution),
                                            ("RESULT_LICENSE", result_license)) if not value]
    if undecided:
        raise ValueError(f"fill in the settings first: {', '.join(undecided)}")

    def load(name: str) -> Json:
        return json.loads((entry_dir / name).read_text(encoding="utf-8"))

    timing = load("inference_timing.json")
    m = load_model(load("checkpoints.json"))
    model_dir = Path(m.checkpoints["flow_model"]["path"]).parent
    training: Json = json.loads((model_dir / TIMING_FILE).read_text(encoding="utf-8"))
    split = m.flow_cfg.split
    series, _, number = submission_id.rpartition("-v")
    version = int(number)
    sweep = load_sweep(sweep_config)
    if sweep.split != split:
        raise ValueError(f"{sweep_config.name} is for {sweep.split}, but the predictions are for {split}")
    compute: dict[str, StageCompute] = {}
    if version == 2:
        if not m.flow_cfg.smooth_prior:
            raise ValueError("version 2 describes the smooth prior, but the predictions' model does not use it")
        separate_note = v2_compute_note(sweep, mean_fold_score(first_selection) if split == "full"
                                        else drag_option_score(scores_dir, sweep.folds, "log+peak"))
    elif split == "full":
        jobs = read_jobs(sacct_file)
        compute = {name: stage_compute(jobs, name) for name in ("fp_prepare", "fp_flow", "fp_refit")}
        separate_note = separate_compute_note(sweep, compute)
    elif split == "scarce":
        separate_note = scarce_compute_note(sweep, scores_dir)
    else:
        separate_note = aoa_compute_note(aoa_runs)

    names = splits.evaluation_cases(split)
    counts = test_case_counts(entry_dir / "predictions", names)
    train_curve_points = [len(wall_forces.load_weights(cache_dir, n)) for n in m.train_cases]
    config: Json = {
        "split_id": split, "submission_id": submission_id,
        "result_revision": {"series_id": series, "version": version,
                            "supersedes": f"{series}-v{version - 1}" if version > 1 else None,
                            "change_summary": V2_CHANGES[split] if version > 1 else "First submission."},
        "participant": {
            "model": MODEL_NAME, "model_type": "Coordinate network",
            "model_types": ["Coordinate network", "MLP", "Physics-guided", "Autoencoder", "Gaussian process"],
            "training_regime": "from_scratch", "target_data_used": "official_train",
            "external_pretraining": False, "pretraining_data": [],
            "methodology": methodology(m, sweep, separate_note, training, timing, version),
            "submitter_name": submitter, "institution": institution, "paper_url": PAPER_URL,
        },
        "reproducibility": {"contract_version": "open-reproducibility-3.0", "access": "public",
                            "public_test_data_use": "evaluation_only", "result_data_license_spdx": result_license},
        "spatial_discretization": spatial_discretization(m, counts, train_curve_points,
                                                         timing["points_per_forward_pass"]),
    }
    cases = [case_record(submission_id, split, n, *counts[n], 2 * m.shape_cfg.n_per_side) for n in names]

    entry = {"schema": "fluidsbench-airfrans-entry-v1", "submission_id": submission_id, "split_id": split,
             "force_prediction_source": "field_integrated"}
    for name, text in (
        ("entry.json", json.dumps(entry, indent=2) + "\n"),
        ("package-config.json", json.dumps(config, indent=2) + "\n"),
        ("discretization-cases.jsonl", "".join(json.dumps(row) + "\n" for row in cases)),
    ):
        (entry_dir / name).write_text(text, encoding="utf-8", newline="\n")
    log(f"entry files for {len(cases)} cases written to {entry_dir}")
    for name, stage in training["stages"].items():
        log(f"  {name}: {stage['wall_seconds'] / 3600:.2f} h on {training['hardware']['gpu']}")
    for name, c in compute.items():
        log(f"  in the notes, {name}: {c.jobs} jobs, {c.core_hours:,.0f} core hours, states {c.states}")
    return config


if __name__ == "__main__":
    run_submission()
