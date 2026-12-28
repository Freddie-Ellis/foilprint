# Training on Kaggle GPUs

Three notebooks, each with its own upload made by `foilprint.kaggle_bundle` (settings at the top of that file):

| Notebook | Split | What it runs | `SWEEP_CONFIG`, `WITH_FOLDS` |
|---|---|---|---|
| `kaggle/scarce_sweep.ipynb` | `scarce` | 5-fold sweep, then the final model | `flow_sweep_scarce.toml`, `True` |
| `kaggle/final_training.ipynb` | `full` | the final model only | `flow_sweep_full.toml`, `False` |
| `kaggle/aoa_final.ipynb` | `aoa_extrapolation` | the final model only | `flow_sweep_aoa_final.toml`, `False` |

**You need:** a Kaggle account with a verified phone number (Kaggle asks for it before allowing GPUs and internet).

## `scarce`: sweep and final model in one session

`configs/flow_sweep_scarce.toml` keeps the model settings chosen for `full` and compares two training lengths (25k and
50k steps) on 5 folds of the 200 training cases. The shape encoder's length is chosen on the same folds. Each GPU trains
one fold at a time; the final model then trains alone on one GPU, so its recorded time is clean.

A training length is ranked by the better of its mean scores with and without the drag projection, and the submission
uses the projection only if it raised that mean. This was fixed before any `scarce` result existed.

1. Make the upload (4.1 GB; training cases only): `.\.venv\Scripts\python.exe -m foilprint.kaggle_bundle`
2. On Kaggle: **Create > New Dataset**, upload `results/kaggle/foilprint-scarce.zip`, and keep it **private**.
3. **Create > New Notebook**, then **File > Import Notebook** and choose `kaggle/scarce_sweep.ipynb`.
4. Add the dataset as input, set the accelerator to **GPU T4 x2** and turn the internet on.
5. **Save Version > Save & Run All**. It checks the scoring first, so a setup problem shows within minutes.
   The first run took 5.9 h for the folds and 0.9 h for the final model. No fold starts after 7.5 h, to leave room for
   the final model within Kaggle's 12 h limit.
6. Download `foilprint-scarce-results.zip` from the version's output and unpack it into `runs/`.

7. Run `python -m foilprint.refit_drag`. It copies the final model to `final-gpu-drag/` and refits only its drag GP, with
   log drag and the suction peak (history.md, section 24). On the laptop's CPU it took 69 s.
8. With `SPLIT = "scarce"` in `predict_test`, run `python -m foilprint.predict_test`, then
   `python -m foilprint.submission`.
9. Validate and score in WSL with `wsl/score.sh <step> scarce`.

## `aoa_extrapolation`: the final model

Same steps as `full` below, with `kaggle/aoa_final.ipynb` and `results/kaggle/foilprint-aoa-final.zip` (8.2 GB). The
result, `foilprint-aoa-final-gpu.zip`, unpacks into `runs/flow/aoa-final1/`. `full` took 1.9 h for almost as many steps.
What was chosen and why: [the plan](aoa-extrapolation-plan.md).

Then, with `SPLIT = "aoa_extrapolation"` in `predict_test`, run `python -m foilprint.predict_test`, then
`python -m foilprint.submission`. In WSL, run `wsl/score.sh <step> aoa_extrapolation` for `validate`, `evaluate` (once)
and `package`.

## `full`: the final model

Trains the submitted model on one GPU: the shape encoder, then the flow network, both on all 800 training cases with
the setting the 5-fold sweep chose. The folds aren't repeated; the submission's notes state their compute separately.
The CPU refit from Iridis (`final/`) isn't submitted.

1. On the PC, set `kaggle_bundle`'s settings as in the table and `OUT_FILE` to `foilprint-final-training.zip`, then make
   the upload (about 8.1 GB; training cases only):

   ```powershell
   .\.venv\Scripts\python.exe -m foilprint.kaggle_bundle
   ```

2. On Kaggle: **Create > New Dataset**, upload `results/kaggle/foilprint-final-training.zip`, and keep it **private**.
   Kaggle unpacks it.
3. **Create > New Notebook**, then **File > Import Notebook** and choose `kaggle/final_training.ipynb`.
4. In the notebook's side panel: add the dataset as input, set the accelerator to **GPU T4 x2** (one is used) and turn
   the internet on.
5. **Save Version > Save & Run All**. It keeps running with the browser closed. The log prints a line every 25 epochs
   of 625, so the first few give the total time. On 23 December 2026 a T4 took 33 s for the shape encoder and 1.89 h
   for the flow network (1.77 h of training, the rest data loading and the drag GP fit).
6. When it's done, download `foilprint-final-gpu.zip` from the version's output and unpack it into
   `runs/flow/full-sweep2/`, which gives `runs/flow/full-sweep2/final-gpu/wall-share-0.1/`.
7. With `SPLIT = "full"` in `predict_test`, run `python -m foilprint.predict_test`, then `python -m foilprint.submission`.

`training_timing.json` in that folder records each network's time and the hardware. A run restarted in the same
folder resumes from its last checkpoint, but a new Kaggle version starts with an empty folder.
