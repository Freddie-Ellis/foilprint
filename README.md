# foilprint

**Project page: [foilprint on pinnit](https://freddie-ellis.github.io/pinnit-site/projects/foilprint.html)**

A FluidsBench AirfRANS entry built around a **physics-augmented shape latent**:
a multi-task autoencoder compresses each airfoil's outline into a small vector
`z` (its "foilprint"), trained to also predict its NACA parameters, its
inviscid lift curve from a panel method, and (where available) its CFD loads.
`z` then conditions a flow model that corrects a physics prior (panel method plus
law of the wall), and a GP drag model fixes the integrated pressure drag.

## Status

| Piece | State |
|---|---|
| Case-name parsing (U, AoA, NACA params, Re) | done, tested |
| Hess-Smith panel method (surface Cp, Cl, field velocity/pressure) | done, tested |
| Multi-task shape autoencoder (model + loss) | done, tested |
| Split lists with test-leakage guard | done, tested |
| CFD loads (Cl, Cd) per training case, cached | done |
| Shape-AE training with 5-fold selection (`python -m foilprint.train_shape`) | done, tested, run on `full` |
| Flow data cache (mesh, wall distance, normals, panel prior) | done, tested |
| Flow model + training (`python -m foilprint.train_flow`) | done, tested; 5 folds trained |
| FluidsBench score on validation cases (`python -m foilprint.score_flow`) | done, tested; 5-fold mean **95.5** for the first entry (`full-sweep2`, `wall-share-0.1`), **96.2** for the second (`full-sweep3`) |
| Drag projection (GP drag model + minimum wall-Cp change) | done, tested, on by default. On an early model a 2–3 minute GP fit was worth nearly as much as 3.3 hours more training ([history](docs/history.md), section 13); now mostly a safeguard |
| HPC sweep jobs (`hpc/`, `configs/`, `python -m foilprint.flow_sweep`) | done; sweep run on Iridis, refit on all 800 cases done (7.9 h) — see [docs/hpc.md](docs/hpc.md) |
| Final training on one GPU (`python -m foilprint.final_training`) | done on a Kaggle T4: 1.90 h — see [docs/kaggle.md](docs/kaggle.md) |
| `scarce` split: sweep and final model in one Kaggle session (`python -m foilprint.kaggle_sweep`) | done on 23 December 2026: 5-fold mean **90.17** with the refitted drag GP (`python -m foilprint.refit_drag`; [history](docs/history.md), section 24) |
| Test predictions and submission files (`python -m foilprint.predict_test`, `python -m foilprint.submission`; `ENTRY` picks the entry) | all done: 200 cases for `full` (1.9 s per case; v2 2.3 s) and `scarce` (1.8 s; v2 2.2 s), 196 for `aoa_extrapolation` (1.8 s) on the laptop (NVIDIA T500) |
| Official FluidsBench evaluation (`wsl/score.sh`, once) | `full` done 23 December 2026: **97.92** overall; submitted, [pull request](https://github.com/FluidsBench/fluidsbench-submission/pull/390) open. Second `full` entry (v2) done 29 December 2026: **98.55** overall ([history](docs/history.md), section 31), to submit once the first is published. `scarce` done 24 December 2026: **96.00** overall ([history](docs/history.md), section 25); submitted, [pull request](https://github.com/FluidsBench/fluidsbench-submission/pull/393) open. Second `scarce` entry (v2) done 30 December 2026: **96.48** overall ([history](docs/history.md), section 33), to submit once the first is published. `aoa_extrapolation` done 28 December 2026: **88.33** overall ([history](docs/history.md), section 29); submitted, [pull request](https://github.com/FluidsBench/fluidsbench-submission/pull/405) open |

- [docs/methodology.md](docs/methodology.md): how the current model works, simply, start to finish.
- [docs/history.md](docs/history.md): every iteration tried, its fold-0 score and what it taught us.
- [docs/architecture.html](docs/architecture.html): interactive architecture diagram (`docs/architecture.py`).

## Layout

```
src/foilprint/
  naming.py         parse case names; NACA target vector + mask
  geometry.py       airfoil outline from NACA params (airfrans generator)
  panel.py          Hess-Smith panel method
  shape_targets.py  per-airfoil autoencoder samples (incl. panel Cl(alpha))
  splits.py         training cases per FluidsBench split, leakage guard
  models/autoencoder.py
tests/
data/               (git-ignored) raw AirfRANS dataset
```

## Setup (Windows)

```powershell
& "$env:USERPROFILE\.pyenv\pyenv-win\versions\3.12.4\python.exe" -m venv .venv
.\.venv\Scripts\python.exe -m pip install -e ".[dev]"
.\.venv\Scripts\python.exe -m pip install torch --index-url https://download.pytorch.org/whl/cu126
.\.venv\Scripts\python.exe -m pytest
```

Data: `Dataset.zip` (10,029,067,577 bytes) from
`https://data.isir.upmc.fr/extrality/NeurIPS_2022/Dataset.zip`, unzipped to
`data/raw/Dataset` (1,000 cases; `manifest.json` SHA-256 `3d1320...def13`
matches the FluidsBench spec).

The FluidsBench tools are expected in a sibling clone,
`../fluidsbench-submission` (override with `FLUIDSBENCH_AIRFRANS_SPEC`).

## Training the shape autoencoder

Edit the settings block at the top of `src/foilprint/train_shape.py` (split,
number of folds, the candidate settings to compare, whether to use the CFD
loads head, loss-weight overrides for ablations), then:

```powershell
.\.venv\Scripts\python.exe -m foilprint.train_shape
```

Model selection uses **k-fold cross-validation** over the split's training
airfoils, so every airfoil is used for training:

1. Each candidate (e.g. `{"epochs": 400, "weight_decay": 1e-2}`) is trained k
   times; each airfoil is in the validation fold exactly once.
2. The candidate with the lowest mean validation loss is refit on **all** the
   training airfoils. There is no early stopping: the epoch count is itself a
   candidate setting, so the refit uses the same schedule.

A run writes to `runs/shape_ae/<split>-<time>/`:
- `selection.json`: every candidate's per-fold metrics, mean and std, and the chosen one
- `cand<i>/fold<j>/`: each fold's `log.csv`, `model.pt`, `metrics.json`, `config.json`
- `final/model.pt`: the refit model to use downstream (with its normalisation and case list)

Metrics, on each fold's validation airfoils:
- `recon_rmse_chord`: outline reconstruction error, in chords
- `naca_mae_<slot>`: NACA parameter error in the name's own units
- `series_acc`: 4- vs 5-digit classification accuracy
- `reflex_acc`: 5-digit reflex flag accuracy (5-digit airfoils only)
- `panel_cl_rmse`, `cfd_cl_rmse`, `cfd_cd_rmse`: head errors
- `probe_r2_*`: how well a linear fit on `z` recovers thickness, inviscid
  Cl at 0 deg and lift slope (1 = perfectly linear)

## Rules this project follows

- **Test cases are for the final evaluation only.** No fitting, early
  stopping, model selection, tuning or normalisation statistics on them.
  `splits.training_cases` refuses to return a list that contains the split's
  test cases.
- **One model per split.** Splits overlap: 155 `full` training cases are
  `aoa_extrapolation` test cases, and 159 `aoa_extrapolation` training cases
  are `full`/`scarce` test cases. Never reuse a model across splits.
- **Panel-method targets come from training airfoils only.** Running the
  panel method on a test airfoil at prediction time is input processing.
- **Scoring support files contain test-set truth.** They are only fetched on
  the machine that runs the official evaluation, never alongside training.
- The FluidsBench scripts import `fcntl` and so need Linux (the HPC, WSL or
  their Docker image); this project's own code runs on Windows.

## First checks on real data

- 1,000 cases: 489 4-digit, 511 5-digit; U 31.3-93.6 m/s, AoA -4.9 to 14.9 deg,
  Re 2.0-6.0 M.
- Panel-method surface Cp vs CFD on a sample case (AoA 11.3 deg): correlation
  0.975; panel Cl 1.82 vs CFD 1.39, the viscous gap the network has to learn.
