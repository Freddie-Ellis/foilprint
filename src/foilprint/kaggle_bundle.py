"""Pack everything a Kaggle run needs into one zip, to upload as a private dataset.

    python -m foilprint.kaggle_bundle

The zip holds the code, the sweep's config, the cached inputs and targets of the official *training* cases, and
FluidsBench's case lists (ids only), so the check against test cases also runs on Kaggle. ``WITH_FOLDS`` decides the rest:

* True, for ``kaggle_sweep`` (the sweep notebooks): what scoring the folds needs, which is the meshes and
  reference values of the training cases they validate on, and FluidsBench's scoring code.
* False, for ``final_training`` alone (``kaggle/final_training.ipynb``, ``kaggle/aoa_final.ipynb``,
  ``kaggle/full_v2_final.ipynb``): the sweep's ``selection.json``.

``CODE_ONLY`` leaves the training data out, for when a dataset already on Kaggle holds the same data
(``kaggle/full_v2_final.ipynb`` and ``kaggle/scarce_v2_sweep.ipynb`` read it from the first entries' datasets). With
``WITH_FOLDS`` it adds the sweep's trained shape encoders instead, so the folds use the same ones as before.

It holds no data of any test case.
"""

from __future__ import annotations

import json
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from . import benchmark_score, paths, splits, wall_forces
from .flow_data import cache_path, wall_fields_path
from .flow_sweep import SweepConfig, build_caches, load_sweep
from .shape_targets import SAMPLE_VERSION
from .train_shape import ShapeTrainConfig, shape_arrays

# ------------------------------------------------------------ settings
SWEEP_CONFIG: Path = paths.REPO / "configs" / "flow_sweep_scarce_v2.toml"
WITH_FOLDS: bool = True
CODE_ONLY: bool = True  # no training data: only code, config, case lists, and the selection or shape encoders
OUT_FILE: Path = paths.REPO / "results" / "kaggle" / "foilprint-scarce-v2-code.zip"
COMPRESSION_LEVEL: int = 1  # 9.6 MB cases shrink to 73%; higher levels are slower
# Kaggle's upload page refused a sound 4.1 GB zip ("not a valid zip file") but took an 8.1 GB one. The likely cause is
# its reading of zips between 2 and 4 GiB, as larger ones use the zip64 format. A bundle in that range is written again
# with the caches uncompressed, which takes it past 4 GiB. TODO: confirm; the next upload will settle it.
REFUSED_SIZES: tuple[int, int] = (2**31, 2**32)
WORKERS: int = 4  # processes reading simulations
# ---------------------------------------------------------------------


MESH_FILES: tuple[str, ...] = ("internal.vtu", "aerofoil.vtp", "freestream.vtp")


def fill_caches(sweep: SweepConfig, cases: list[str], with_folds: bool, log: splits.Log = print) -> None:
    """Compute any cache entry still missing: Kaggle's copy of the caches is read-only."""
    split = sweep.split
    build_caches(sweep, log)
    shape_arrays(cases, ShapeTrainConfig().n_per_side, paths.CACHE_DIR)
    scored = sweep.validation_cases(cases) if with_folds else []
    missing = [n for n in scored if not benchmark_score.truth_path(paths.CACHE_DIR, n).exists()]
    if missing:
        log(f"reference values for scoring: {len(missing)} cases")
        with ProcessPoolExecutor(WORKERS) as pool:
            list(pool.map(_build_truth, missing, [split] * len(missing)))


def _build_truth(name: str, split: splits.SplitId) -> None:
    import airfrans as af

    benchmark_score.case_truth(af.Simulation(root=str(paths.DATASET_ROOT), name=name), name, split, paths.CACHE_DIR)


def bundle_files(sweep_config: Path, cases: list[str], with_folds: bool, code_only: bool = False) -> dict[str, Path]:
    """Path in the zip -> file. The layout mirrors what ``paths`` and ``splits`` expect (see the notebooks)."""
    sweep = load_sweep(sweep_config)
    selection = sweep.out_dir / "selection.json"
    if with_folds:
        candidates = sweep.candidates
    else:
        chosen = json.loads(selection.read_text(encoding="utf-8"))["chosen"]
        candidates = [c for c in sweep.candidates if c.name == chosen]
    files = {f"code/{p.relative_to(paths.REPO).as_posix()}": p
             for p in sorted((paths.REPO / "src" / "foilprint").rglob("*.py"))}
    files[f"code/configs/{sweep_config.name}"] = sweep_config
    if not with_folds:
        files[f"runs/{selection.relative_to(paths.RUNS_DIR).as_posix()}"] = selection
    spec, fluidsbench = splits.spec_root(), benchmark_score.fluidsbench_root()
    benchmark = [spec / "submission-spec.json", *splits.open_splits(spec).values()]
    if with_folds:
        benchmark += [spec / "velocity-profiles-v1.json", *sorted((fluidsbench / "reference").rglob("*.py")),
                      fluidsbench / "examples" / "airfrans-profile-extraction" / "extract.py"]
    files.update({f"fluidsbench/{p.relative_to(fluidsbench).as_posix()}": p for p in benchmark})
    if code_only:
        if with_folds:
            files.update({f"runs/{p.relative_to(paths.RUNS_DIR).as_posix()}": p for p in shape_run_files(sweep)})
        return files
    n_side = ShapeTrainConfig().n_per_side
    data = [
        paths.DATASET_ROOT / "manifest.json",
        paths.CACHE_DIR / f"cfd_loads_{sweep.split}.json",
        paths.CACHE_DIR / f"shape_samples_v{SAMPLE_VERSION}_n{n_side}.npz",
    ]
    scored = set(sweep.validation_cases(cases)) if with_folds else set[str]()
    for name in cases:
        for panels in sorted({sweep.flow_config(c).prior_panels for c in candidates}):
            data += [cache_path(paths.CACHE_DIR, name, panels), wall_fields_path(paths.CACHE_DIR, name, panels)]
        data.append(wall_forces.weights_path(paths.CACHE_DIR, name))
        if name in scored:
            data.append(benchmark_score.truth_path(paths.CACHE_DIR, name))
            data += [paths.DATASET_ROOT / name / f"{name}_{part}" for part in MESH_FILES]
    files.update({f"data/{p.relative_to(paths.DATA_DIR).as_posix()}": p for p in data})
    return files


def shape_run_files(sweep: SweepConfig) -> list[Path]:
    """What the flow folds and ``final_training`` read of a finished shape run: the chosen encoders and their settings."""
    chosen = json.loads((sweep.shape_dir / "selection.json").read_text(encoding="utf-8"))["chosen"]
    return [sweep.shape_dir / "selection.json", sweep.shape_dir / "final" / "config.json",
            sweep.shape_dir / "final" / "model.pt",
            *(sweep.shape_dir / f"cand{chosen}" / f"fold{fold}" / "model.pt" for fold in sweep.folds)]


def write_zip(out_file: Path, files: dict[str, Path], compress_caches: bool, log: splits.Log = print) -> None:
    with zipfile.ZipFile(out_file, "w", zipfile.ZIP_DEFLATED, compresslevel=COMPRESSION_LEVEL) as z:
        for i, (name, path) in enumerate(files.items(), 1):
            store = name.startswith("data/cache/") and not compress_caches
            z.write(path, name, compress_type=zipfile.ZIP_STORED if store else None)
            if i % 400 == 0 or i == len(files):
                log(f"  {i}/{len(files)} files")


def run_kaggle_bundle(
    sweep_config: Path = SWEEP_CONFIG, out_file: Path = OUT_FILE, with_folds: bool = WITH_FOLDS,
    code_only: bool = CODE_ONLY, log: splits.Log = print,
) -> Path:
    sweep = load_sweep(sweep_config)
    split = sweep.split
    cases = splits.training_cases(paths.DATASET_ROOT, split)
    if not code_only:
        fill_caches(sweep, cases, with_folds, log)
    files = bundle_files(sweep_config, cases, with_folds, code_only)
    missing = [str(p) for p in files.values() if not p.exists()]
    if missing:
        raise FileNotFoundError(f"{len(missing)} files missing, e.g. {missing[0]}")
    test = splits.test_ids(split)
    if any(p.stem in test or p.parent.name in test for p in files.values()):
        raise splits.LeakageError("the bundle would contain test cases")
    out_file.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_file.with_suffix(".tmp")
    write_zip(tmp, files, compress_caches=True, log=log)
    if REFUSED_SIZES[0] <= tmp.stat().st_size < REFUSED_SIZES[1]:
        log("size in the range Kaggle refuses: writing it again with the caches uncompressed")
        write_zip(tmp, files, compress_caches=False, log=log)
        if tmp.stat().st_size < REFUSED_SIZES[1]:
            raise RuntimeError(f"still {tmp.stat().st_size / 1e9:.1f} GB, which Kaggle's upload page may refuse")
    tmp.replace(out_file)
    log(f"{out_file}: {out_file.stat().st_size / 1e6:,.1f} MB")
    return out_file


if __name__ == "__main__":
    run_kaggle_bundle()
