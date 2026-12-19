# CLAUDE.md

## Project
FluidsBench AirfRANS entry (2D airfoil RANS surrogate). Approach: a multi-task, physics-augmented shape autoencoder
compresses each airfoil outline into a small latent `z`, trained to also predict its NACA parameters, its inviscid
lift curve from a panel method, and its CFD loads. `z` then conditions a flow model that corrects a panel-method prior.
See `README.md` for status and layout.

## Code structure
- Python 3.12 (pinned by the FluidsBench AirfRANS evaluator), venv in `.venv`, package in `src/foilprint/`.
- FluidsBench tools are a sibling clone, `../fluidsbench-submission`. Its scripts need Linux (they import `fcntl`).
- Raw data in `data/raw/Dataset` (git-ignored); caches in `data/cache`; runs in `runs/`. All paths come from
  `paths.py` (`FOILPRINT_DATA` / `FOILPRINT_RUNS` move them, e.g. to HPC scratch).
- `hpc/` holds the Iridis scripts (setup, Slurm jobs for k-fold sweeps); `configs/` holds sweep TOMLs. See `docs/hpc.md`.

## Libraries
Use these, and don't substitute alternatives:
- PyTorch
- NumPy
- Polars (not Pandas) for tables
- Pydantic (serialisable, safe typing, configs)
- Matplotlib (one-off plotting only)
- airfrans / PyVista (pinned by FluidsBench; reading AirfRANS data)

## Rules
- All Python code must be fully type hinted.
- Use Polars, never Pandas.
- Ask before adding new dependencies.
- No argparse in runnable scripts. Put a labelled settings block of constants near the top, do the work in a typed
  `run_*()` function, and call it from `if __name__ == "__main__":`.
- Mark every uncertain value, unmeasured constant or pending decision with `TODO:` and what would settle it. Never
  write "placeholder", "guess" or "to be changed".
- Never fill in data we don't have (no extrapolated or invented numbers in tables, configs or docs).
- Don't commit or push; the user does that.
- Never run anything on the university HPC without an explicit request for that specific action.

## Benchmark rules (FluidsBench)
- Test cases are for the final evaluation only: no fitting, early stopping, selection, tuning or normalisation
  statistics on them. Get case lists through `splits.training_cases`, which refuses leaked lists.
- One model per split. Splits overlap (155 `full` training cases are `aoa_extrapolation` test cases), so a model is
  never reused across splits.
- CFD loads and panel-method targets are computed for training airfoils only.
- Scoring support files contain test-set truth: fetch them only on the machine running the official evaluation.
  The repo's `benchmark-specs/airfrans/releases/*/profile-truth/` folders also hold test-case truth: never read them.
- Compare models with `score_flow` (FluidsBench score on validation folds). Run the official evaluator on test cases
  only once, for the final submitted model.
- Disclose Claude's part in the submission's methodology `record_note`.
