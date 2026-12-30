# Training on Kaggle GPUs

Six notebooks, each with its own upload made by `foilprint.kaggle_bundle` (settings at the top of that file):

| Notebook | Split | What it runs | `SWEEP_CONFIG`, `WITH_FOLDS` |
|---|---|---|---|
| `kaggle/scarce_sweep.ipynb` | `scarce` | 5-fold sweep, then the final model | `flow_sweep_scarce.toml`, `True` |
| `kaggle/scarce_v2_sweep.ipynb` | `scarce`, second entry | 5 folds, then the final model | `flow_sweep_scarce_v2.toml`, `True`, with `CODE_ONLY = True` |
| `kaggle/scarce_v2_final.ipynb` | `scarce`, second entry | the final model only | the same upload as `scarce_v2_sweep.ipynb` |
| `kaggle/final_training.ipynb` | `full` | the final model only | `flow_sweep_full.toml`, `False` |
| `kaggle/full_v2_final.ipynb` | `full`, second entry | the final model only | `flow_sweep_full_v2.toml`, `False`, with `CODE_ONLY = True` |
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
8. With `ENTRY = "scarce"` in `predict_test`, run `python -m foilprint.predict_test`, then
   `python -m foilprint.submission`.
9. Validate and score in WSL with `wsl/score.sh <step> scarce`.

## `scarce`, second entry (v2): folds and final model in one session

The first entry's model with the smooth wall prior, on the same folds and shape encoders. The first entry already has log
drag and the suction peak, and its five folds averaged 90.17 (history.md, section 24). **Decide on the folds:** v2 replaces
the first entry only if its mean beats that. The final model is trained either way, to avoid a second session.

1. Make the upload (about 7 MB): `.\.venv\Scripts\python.exe -m foilprint.kaggle_bundle`
2. On Kaggle: **Create > New Dataset**, upload `results/kaggle/foilprint-scarce-v2-code.zip`, and keep it **private**.
3. **Create > New Notebook**, then **File > Import Notebook** and choose `kaggle/scarce_v2_sweep.ipynb`.
4. Add **both** datasets as input: the new one, and the first entry's (`foilprint-scarce.zip`). If that one is gone from
   Kaggle, upload the zip from `results/kaggle/` again.
5. Set the accelerator to **GPU T4 x2**, turn the internet on, then **Save Version > Save & Run All**.
6. Download `foilprint-scarce-v2-results.zip` and unpack its `flow/scarce-sweep2/` into `runs/flow/`.

**With little GPU time,** use `kaggle/scarce_v2_final.ipynb` with the same two datasets. It trains only the final model (about
an hour; the first entry's took 0.86 h) and gives `foilprint-scarce-v2-final-gpu.zip`, which unpacks into
`runs/flow/scarce-sweep2/`. The folds still have to be run before the model is used: on Iridis, see [hpc.md](hpc.md).

The folds averaged 90.76, so v2 is used (history.md, section 32). With `ENTRY = "scarce_v2"` in `predict_test`, run
`python -m foilprint.predict_test`, then `python -m foilprint.submission`. In WSL, run `wsl/score.sh <step> scarce_v2` for
`validate`, `evaluate` (once) and `package`.

## `aoa_extrapolation`: the final model

Same steps as `full` below, with `kaggle/aoa_final.ipynb` and `results/kaggle/foilprint-aoa-final.zip` (8.2 GB). The
result, `foilprint-aoa-final-gpu.zip`, unpacks into `runs/flow/aoa-final1/`. `full` took 1.9 h for almost as many steps.
What was chosen and why: [the plan](aoa-extrapolation-plan.md).

Then, with `ENTRY = "aoa_extrapolation"` in `predict_test`, run `python -m foilprint.predict_test`, then
`python -m foilprint.submission`. In WSL, run `wsl/score.sh <step> aoa_extrapolation` for `validate`, `evaluate` (once)
and `package`.

## `full`, second entry (v2): the final model

The smooth wall prior and the log drag GP, chosen on five folds (history.md, section 30). The training data is the same as
the first entry's, so the new upload holds only the code (0.1 MB).

1. Make the upload: `.\.venv\Scripts\python.exe -m foilprint.kaggle_bundle`
2. On Kaggle: **Create > New Dataset**, upload `results/kaggle/foilprint-full-v2-code.zip`, and keep it **private**.
3. **Create > New Notebook**, then **File > Import Notebook** and choose `kaggle/full_v2_final.ipynb`.
4. Add **both** datasets as input: the new one, and the first entry's (`foilprint-final-training.zip`). If that one is gone
   from Kaggle, upload the zip from `results/kaggle/` again.
5. Set the accelerator to **GPU T4 x2** (one is used), turn the internet on, then **Save Version > Save & Run All**.
6. Unpack `foilprint-full-v2-final-gpu.zip` into `runs/flow/full-sweep3/`, which gives
   `runs/flow/full-sweep3/final-gpu/smooth-prior-log-drag/`.

7. With `ENTRY = "full_v2"` in `predict_test`, run `python -m foilprint.predict_test`, then `python -m foilprint.submission`.
8. In WSL, run `wsl/score.sh <step> full_v2` for `validate`, `evaluate` (once) and `package`.

On 29 December 2026 a T4 took 34 s for the shape encoder and 1.98 h for the flow network.

## `full`: the final model

Trains the submitted model on one GPU: the shape encoder, then the flow network, both on all 800 training cases with
the setting the 5-fold sweep chose. The folds aren't repeated; the submission's notes state their compute separately.
The CPU refit from Iridis (`final/`) isn't submitted.

1. On the PC, set `kaggle_bundle`'s settings as in the table, `CODE_ONLY` to `False` and `OUT_FILE` to `foilprint-final-training.zip`, then make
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
7. With `ENTRY = "full"` in `predict_test`, run `python -m foilprint.predict_test`, then `python -m foilprint.submission`.

`training_timing.json` in that folder records each network's time and the hardware. A run restarted in the same
folder resumes from its last checkpoint, but a new Kaggle version starts with an empty folder.
