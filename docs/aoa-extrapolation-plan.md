# Plan: the `aoa_extrapolation` split

Written on 24 December 2026. Baseline (step 2) done on 27 December 2026.

## The split

- 804 training airfoils from −2.48° to 12.45°. 196 test airfoils, all outside that: 111 below (down to −4.94°) and 85
  above (up to 14.93°).
- Best published overall score: 90.18. Best published Cd R²: 0.852, on another entry (Stochos DIM-GP, 88.46 overall).

## Does the drag GP extrapolate?

Checked on the 645 training airfoils whose CFD loads were already cached. The ends of the angle range (−2.5° to 0°: 121
airfoils; 10° to 12.5°: 98) were held out and the GP was fitted on the 426 between them, so it has to reach 2.5° beyond
its data at each end, as on the real split. Inputs were NACA parameters (not the shape latent), angle and log Re; the
target was total Cd.

| Drag GP | R², random hold-out | R², both ends | Low end | High end |
|---|---|---|---|---|
| As in `full` | 0.998 | 0.988 | 0.947 | 0.943 |
| Log drag and suction peak (as in `scarce`) | 1.000 | **0.997** | 0.990 | 0.983 |
| The same with a linear trend | 1.000 | 0.996 | 0.994 | 0.978 |
| Both surfaces' peaks, no angle | 0.993 | 0.966 | 0.828 | 0.835 |

- It does not fall back to the mean over 2.5°, and a linear trend adds nothing clear.
- The held-out ends contain no stalled airfoil, so this says nothing about stall. Stall is not in the training angles
  examined, so no model can learn it from them. An earlier separation estimate (history.md, section 24) did not flag it.

## Overlap with the other splits

- 159 of the training airfoils are `full`/`scarce` test cases. Finish choosing any `full` v2 before looking at them.
- 155 of the test airfoils are `full` training cases. Our network settings and the log drag and suction peak options were
  chosen on folds that include some of them. Choose again on this split's training airfoils, and disclose the earlier
  contact. Eight published PhysicsNeMo entries on this split disclose choosing parts of their recipe on `full`
  training cases.

## Baseline result (27 December 2026)

One quick run each (120 epochs, about 8k steps), one seed, training airfoils only. Scores include the drag projection.

| | Ends (unseen angles, 271 airfoils) | Control (seen angles, 100 airfoils) |
|---|---|---|
| Overall score | 94.88 | 97.25 |
| Overall without the drag projection | 94.42 | 97.11 |
| Field score | 90.29 | 94.56 |
| Cd R² | 0.987 | 1.000 |
| Velocity error | 1.03% | 0.52% |
| Wall shear error | 2.46% | 1.33% |

Both converged: training loss and held-out errors fell throughout, and held-out errors never rose at the unseen angles.

By angle, in the ends run:

| Angle | Airfoils | Velocity | Wall pressure | Wall shear | Drag error | Drag bias |
|---|---|---|---|---|---|---|
| -2.5° to -1.5° | 53 | 1.48% | 2.13% | 3.74% | 1.0% | -0.6% |
| -1.5° to 0° | 101 | 0.87% | 1.49% | 1.77% | 0.5% | -0.2% |
| 10° to 11° | 44 | 0.65% | 0.51% | 1.55% | 0.8% | -0.5% |
| 11° to 12° | 54 | 1.05% | 1.02% | 2.96% | 2.5% | -2.2% |
| 12° to 12.5° | 19 | 1.51% | 1.50% | 3.30% | 3.5% | -3.2% |

- Errors grow steadily with distance past the training range.
- The 36 airfoils outside 0° to 10° that both runs were scored on had 1.6 to 1.7 times the velocity error and 1.7 times
  the wall shear error in the ends run.
- Drag is underestimated at high angles, by up to 15% on one airfoil. The GP does not follow the drag rise fully.
- This is not an estimate of the test score: this hold-out has no stalled airfoil, and the test set has at least two.
  They are the thin airfoils at -4.4° described in history.md, known from the `full` split, where they are training
  cases. The `full` folds that held them out missed their field pressure by 422% and 231%. Do not tune for them here.

Script: `results/aoa-baseline/aoa_bins.py` (not in git).

## Mirrored airfoils (27 December 2026)

Every training airfoil was also used flipped upside down, in the shape encoder and the flow network, with the same
number of steps (`configs/flow_sweep_aoa_mirror.toml`, `runs/flow/aoa-mirror1/`). One seed, same 271 airfoils, scores
with the drag projection.

| | Baseline | Mirrored |
|---|---|---|
| Overall score | **94.88** | 94.69 |
| Wall shear error, below 0° | 2.45% | **2.12%** |
| Wall pressure error, below 0° | 1.73% | **1.43%** |
| Velocity error, below 0° | 1.08% | **0.85%** |
| Wall shear error, above 10° | **2.49%** | 2.80% |
| Wall pressure error, above 10° | **0.93%** | 1.42% |
| Velocity error, above 10° | **0.97%** | 1.32% |

- It helped the low end and hurt the high end: velocity was worse on 98% of the airfoils above 10°.
- With equal steps the network saw each real airfoil half as often, which may be why the high end lost.
  `TODO:` a mirrored run with twice the steps would settle it.
- Decision: the final model does not use it.

## Final model

`configs/flow_sweep_aoa_final.toml` and `kaggle/aoa_final.ipynb`: the baseline network on all 804 airfoils for 625
epochs, as `full` used. The drag projection stays on, because it raised the hold-out score from 94.42 to 94.88. Both
were fixed before any test case was predicted. The steps after training are in
[kaggle.md](kaggle.md).

Done on 28 December 2026: the model trained in 1.96 hours on a T4 (final training loss 0.00063), on exactly the 804
official training airfoils. The 196 test airfoils were then predicted once on the laptop's T500, at 1.81 s each, and the
entry files were built. The official score is **88.33** ([history](history.md),
section 29).

## Steps

1. Decide on a `full` v2 first (refit the drag GP on the `full` folds with the `scarce` options).
2. Baseline: the present network with an angle hold-out, on training airfoils only (`splits.aoa_end_folds`,
   `configs/flow_sweep_aoa.toml`, results in `runs/flow/aoa-baseline1/`). *Ends* trains on the 533 airfoils from 0° to
   10° and is scored on the other 271 (154 below, 117 above). *Control* trains on 533 airfoils from all angles and is
   scored on 100 others, so the gap between the two is the cost of extrapolating. Only a short pair (about
   8k steps) for now; `full` used 50k. Both use log drag and the suction peak in the drag GP.
3. Compare on that hold-out (laptop GPU; Kaggle is kept for the final model): the present network; mirrored airfoils (y to −y, angle to −angle) as extra
   training data; the angle removed from the network's condition, leaving it to the panel method; both changes.
4. Compare the drag GP options on the same hold-out.
5. Train the best setting on all 804 airfoils, predict and score once.

**Stop after step 3** if nothing beats the present network and the wall shear or velocity errors at the ends are several
times those on random folds. TODO: set the threshold; the baseline's
ratio is about 1.7, so it does not stop the plan.
