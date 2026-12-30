# Running the flow-model sweep on Iridis

These scripts run a k-fold sweep of flow-model settings as Slurm jobs and
pick the best setting by its FluidsBench score on the validation folds.
Nothing here runs by itself: every step below is a command you run.

## What a sweep does

```
prepare (1 job)  ->  flow tasks (1 array task per candidate x fold)  ->  collect (1 small job)
```
All CPU jobs.

| Step | What it does | Output |
|---|---|---|
| `prepare` | caches every training case's mesh + panel prior (150 per side from the meshes, then each panel count the sweep uses, derived without re-reading them), the nearest-wall fields for each count, the wall-force weights and CFD loads; trains the 5-fold shape encoders + refit if `shape_run` doesn't exist yet | `$FOILPRINT_DATA/cache/`, `runs/shape_ae/<shape_run>/` |
| `task` | trains one candidate on one fold (with that fold's encoder) and scores its 160 validation airfoils with the FluidsBench formula | `runs/flow/<run_name>/<candidate>/fold<i>/` (`model.pt`, `log.csv`, `metrics.json`, per-case scores in `val_cases.csv` and `val_cases_proj.csv`) |
| `collect` + `pack` | mean ± std over folds per candidate; chooses the best overall score among candidates with every fold done; bundles everything for download. Runs even if some tasks failed | `runs/flow/<run_name>/selection.json`, `results.md`; `results/<run_name>-results.tar.gz` and `-models.tar.gz` |
| `refit` (you submit it) | trains the chosen candidate on all 800 training airfoils, then re-packs | `runs/flow/<run_name>/final/<candidate>/` |

The sweep is `configs/flow_sweep_full.toml` (run `full-sweep2`): 4 candidates
× 5 folds = 20 CPU tasks, all at the 50k-step budget (625 epochs, 8 cases ×
8,192 points per step) with the current defaults (nearest-wall inputs, a
300-per-side panel prior, near-wall points; fold 0 at the 100-epoch budget:
95.9). The candidates are that baseline, wall shares of 10% and 15% (the field
accuracy the 20% share costs, `docs/history.md` section 16), and a 600-per-side
prior. The earlier sweep `full-sweep1` (priors at 100 and 300 epochs) is
superseded by the fold-0 runs in `docs/history.md` and was never run.

## Before the first run

1. **Get the code onto Iridis through GitHub.**
   - On your PC: create an empty **private** repository on github.com (no
     README, so the first push isn't rejected), then commit and push:
     ```powershell
     git -C C:\dev\foilprint add -A
     git -C C:\dev\foilprint commit -m "foilprint: shape AE, flow model, benchmark scorer, HPC sweep"
     git -C C:\dev\foilprint remote add origin https://github.com/<you>/foilprint.git
     git -C C:\dev\foilprint push -u origin main
     ```
     `.gitignore` keeps data, caches, runs, results and `.venv*` out; the
     commit is code, configs and docs only (a few hundred kB).
   - On Iridis: `git clone https://github.com/<you>/foilprint.git`, with the
     same GitHub login you use for RLGustControl there (a private repo needs
     a token or SSH key). Later changes: push from the PC, `git pull` on Iridis.
   - The jobs log the commit they ran, and flag uncommitted changes.
2. **Fill in the `TODO:`s** (`grep -rn TODO: hpc/`). Everything runs on CPU
   nodes (no GPU partition on this account; `setup.sh` installs CPU PyTorch).
   - `hpc/env.sh`: where `FOILPRINT_DATA` lives. Default
     `/scratch/$USER/foilprint-data`; for this sweep it needs ~56 GB (14 GB
     unzipped dataset, the 10 GB zip until you delete it, 7.8 GB flow cache
     per panel count (150, 300, 600 per side) and 3.3 GB nearest-wall cache per
     count the model uses (300, 600)).
   - `hpc/slurm/flow_task.slurm` and `refit.slurm`: `--cpus-per-task` and
     `--time`, from the timing job below. To use the scavenger partition (as
     RLGustControl's learner does), uncomment its two lines.
3. **Set up, on the login node** (downloads the 10 GB dataset; resumable):
   ```bash
   bash hpc/setup.sh
   ```
   It makes `.venv-hpc` with Python 3.12, clones `../fluidsbench-submission`,
   downloads and unzips the dataset, and checks its size and manifest
   checksum against the FluidsBench split files.

   **No internet on the login node** (Iridis 6, December 2026): copy
   everything from the PC first, and `setup.sh` then skips each download.
   Run the PC steps in Git Bash from `C:\dev`.
   - Wheels (447 MB): on the PC, run `pip download` with `--platform
     manylinux_2_28_x86_64 --python-version 3.12 --only-binary=:all:` for
     CPU torch (index `https://download.pytorch.org/whl/cpu`) and the
     `pyproject.toml` dependencies plus `setuptools wheel`. Copy the folder
     to `~/foilprint-wheels` on Iridis. When that folder exists, `setup.sh`
     installs from it with `--no-index`.
   - Code: on the PC, `git -C foilprint bundle create ../foilprint.bundle --all`;
     on Iridis, `git clone foilprint.bundle foilprint`.
   - FluidsBench (1.1 MB, not the 13 GB clone): on the PC, `tar -czf
     fluidsbench-min.tgz --exclude='*profile-truth*' benchmark-specs/airfrans
     examples/airfrans-profile-extraction reference scripts schemas
     requirements-airfrans-evaluator.txt` inside
     `fluidsbench-submission`. On Iridis, unpack it into
     `~/fluidsbench-submission`, next to the repository.
   - Dataset: `sftp` the 10 GB zip to `$FOILPRINT_DATA/raw/Dataset.zip`,
     using `reput` to resume after a dropped connection. `setup.sh` skips the
     download when the size matches, then unzips and checks it.

4. **Time a CPU node** (10–20 min, no dataset needed):
   ```bash
   sbatch hpc/slurm/time_steps.slurm
   ```
   `slurm-<id>-time_steps.out` lists ms per training step and estimated
   hours per task for every candidate at 8, 16, 32 and 64 threads. Pick the
   thread count where the time stops falling much, and set
   `--cpus-per-task` and `--time` in `flow_task.slurm` and `refit.slurm`.
   The 50k-step budget took 3.75 h per fold on the laptop's GPU (an NVIDIA
   T500); there is no CPU measurement of it yet. If a task would take far
   longer than a day, lower `epochs` in the config's `[base]` before
   submitting.

## Running a sweep

```bash
bash hpc/submit_sweep.sh configs/flow_sweep_full.toml --dry-run   # shows the sbatch commands
bash hpc/submit_sweep.sh configs/flow_sweep_full.toml             # submits prepare -> array -> collect
squeue -u $USER
tail -f slurm-<array id>_0-flow.out
```

Each job starts only if the one before succeeded. A task that already
finished skips itself, so after a failure you can just run
`submit_sweep.sh` again; only missing tasks redo their work.

When the collect job has run, the table is at the end of
`slurm-<id>-collect.out` and in `runs/flow/full-sweep2/results.md`. To pack
partial results while tasks are still running, submit
`sbatch hpc/slurm/collect.slurm configs/flow_sweep_full.toml` yourself.

### The `full` v2 folds

`configs/flow_sweep_full_v2.toml` (run `full-sweep3`) trains the smooth prior and log drag on the five folds, reusing the
caches and shape encoders of `full-sweep2`. Copy the code over first, on the PC, then submit it like any other sweep:

```powershell
scp -r C:\dev\foilprint\src C:\dev\foilprint\hpc C:\dev\foilprint\configs iridis:~/foilprint/
```

### The `scarce` v2 folds

`configs/flow_sweep_scarce_v2.toml` (run `scarce-sweep2`) trains the smooth prior on the five `scarce` folds, with the shape
encoders the first `scarce` entry was trained with on Kaggle. Copy the code and those encoders over first, on the PC:

```powershell
scp -r C:\dev\foilprint\src C:\dev\foilprint\hpc C:\dev\foilprint\configs iridis:~/foilprint/
scp -r C:\dev\foilprint\runs\shape_ae\scarce-kaggle iridis:~/foilprint/runs/shape_ae/
```

Without the encoders, the prepare job would train new ones and the comparison with 90.17 would not be like for like.

## Downloading results to your PC

The collect job leaves two archives in `results/` on Iridis:

| File | Contents | Size |
|---|---|---|
| `<run_name>-results.tar.gz` | `results.md` table, `selection.json`, every fold's `metrics.json`, `log.csv`, `config.json`, `val_cases*.csv` | small (well under 1 MB) |
| `<run_name>-models.tar.gz` | every trained `model.pt` | ~3 MB per model |

On your PC, set `$RemoteRepo` (and `$RunName`) at the top of
`hpc/download_results.ps1`, then:

```powershell
powershell -File C:\dev\foilprint\hpc\download_results.ps1
```

It copies the archive(s) with `scp` through your `iridis` SSH alias, unpacks
them into `runs/flow/<run_name>/` and prints `results.md`. Set
`$WithModels = $true` to fetch the models too.

## Refit the winner

```bash
sbatch hpc/slurm/refit.slurm configs/flow_sweep_full.toml
```

It re-packs at the end, so run the download script again with `$WithModels = $true` to fetch the final
model. The refit also copies its shape encoder next to the model (`shape_encoder.pt`), so the models archive
holds everything `predict_test` needs, which `src/foilprint/predict_test.py` then runs on the PC.

## Save the compute record

The submission reports measured training compute. Once the refit has finished, save Slurm's record of every job, on
Iridis:

```bash
cd ~/foilprint && sacct -X -S 2026-12-19 -P -o JobID,JobName,State,Elapsed,AllocCPUS,NodeList,Start,End > results/sacct.txt
```

Then copy it to `results/sacct.txt` on the PC, where `python -m foilprint.submission` reads it:

```powershell
scp iridis:foilprint/results/sacct.txt C:\dev\foilprint\results\
```

It adds up `fp_prepare`, `fp_flow` and `fp_refit`, including jobs that timed out, in core-hours. The submission states
these in its notes; its training compute is the GPU run in [kaggle.md](kaggle.md). If a job ran on a node
not listed in `submission.NODE_CPUS`, check the `CPU:` line in its log and add the node.

## Your own sweeps

Copy `configs/flow_sweep_full.toml`, give it a new `run_name`, and list
candidates. `settings` takes any `FlowTrainConfig` field (`train_flow.py`);
a misspelt field is an error when the config loads, before anything is
submitted:

```toml
[[candidates]]
name = "w384-d8-e500"
settings = { width = 384, depth = 8, epochs = 500 }
```

`count` prints how many array tasks a config makes:
`python -m foilprint.flow_sweep <config> count`.

## Rules the jobs follow

- Only the split's training cases are read with their flow fields; folds and
  the encoder for each fold are the same as the shape stage's, so validation
  airfoils are unseen by both models.
- Scores are on validation folds. The official FluidsBench evaluator on the
  test cases is for the final submitted model only.

## If something fails

| Symptom | Likely cause / fix |
|---|---|
| `No python/3.12 module found` | `module avail python`; edit the pattern in `hpc/setup.sh` |
| `import vtk` fails with `libGL.so.1` / `libX11` missing | the node lacks graphics libraries VTK links to; try `module avail mesa` / `libglvnd`, or `pip install vtk-osmesa==9.6.2 --extra-index-url https://wheels.vtk.org` in `.venv-hpc` |
| tasks hit the time limit | resubmit: finished tasks are skipped and unfinished ones resume from their last `checkpoint.pt` (saved every 25 epochs) |
| out of memory | raise `--mem` (at the 50k budget the pool for 640 cases is ~7.5 GB, plus 160 full validation meshes; 48 GB leaves room) |
| prepare hits the time limit | it resumes: resubmit it (or the sweep); finished caches are skipped |
| `shape fold i validates on different airfoils` | the shape run was made with a different `k` or seed; use a new `shape_run` name |
