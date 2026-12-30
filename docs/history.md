# foilprint history: what we tried

What was tried, in order, what it scored and what it taught us. Every
number is *measured*, mostly on fold 0 of the `full` split: 640 training and 160 validation airfoils,
FluidsBench score on the validation airfoils. Each run is one seed; the noise between seeds hasn't been
measured yet, so differences under about 0.5 points may not be real. For the method as it stands, see
[methodology.md](methodology.md).

## Score at a glance

| # | Change | Run | Fold-0 score | Kept? |
|---|---|---|---|---|
| 1 | First flow model: predict velocity directly, panel prior | `full-20261211-193352` | 64.1 | replaced |
| 2 | Wall factor: velocity = prior + φ(d)·correction | `full-fold0-wallfactor` | 86.9 | yes |
| 3 | Law-of-the-wall prior instead of the inviscid panel prior | `full-fold0-walllaw` | 87.7 | yes |
| 4 | RANS physics loss, weight 0.1 | `full-fold0-walllaw-phys0.1` | 77.8 | no |
| 5 | RANS physics loss, weight 0.01 | `full-fold0-walllaw-phys0.01` | 87.2 | no |
| 6 | Pressure-force loss, weight 0.1 | `full-fold0-walllaw-force0.1` | 77.1 | no |
| 7 | Pressure-force loss, weight 0.01 | `full-fold0-walllaw-force0.01` | 87.4 | no |
| 8 | Remove the wall-only inputs (normals, on-wall flag) | `full-fold0-walllaw-nowallinputs` | 81.3 | no |
| 9 | Force loss 0.1 without the wall-only inputs | `full-fold0-walllaw-force0.1-nowallinputs` | 60.3 | no |
| 10 | **Drag projection** (GP drag model + minimum wall-Cp change) | `full-fold0-walllaw-dragproj` | **91.0** | **yes** |
| 11 | Whole-surface projection (GP on surface-Cp modes) | scratch experiment | worse at every setting | no |
| 13 | **50k-step training budget** (8 cases × 8,192 points, 625 epochs) | `full-fold0-long50k` | **94.9** (raw 91.5) | **yes** |
| 14 | **Bug fix: wall normals point out of the airfoil** (default budget) | `full-fold0-outwardnormals` | **93.1** (raw 91.7) | **yes** |
| 15 | **Near-wall points** sampled and weighted like wall points, wall share 10% → 20% | `full-fold0-nearwall` | **93.6** (raw 92.9) | **yes** |
| 16 | 50k-step budget with the wall-normal fix and near-wall points | `full-fold0-long50k-nearwall` | 94.9 (raw 92.7) | yes (no net gain) |
| 17 | **Nearest-wall-point inputs** (default budget) | `full-fold0-nearestwall` | **95.3** (raw 95.0) | **yes** |
| 18 | Per-case pressure weights in the loss (power 1) | `full-fold0-cpweight1` | 94.9 (raw 94.1) | no |
| 19 | **Prior with 300 panels per side** instead of 150 | `full-fold0-panels300` | **95.9** (raw 95.9) | **yes** |
| 20 | **50k steps with everything above, all 5 folds** (4 candidates, Iridis) | `full-sweep2` | 97.4 (raw 97.8); **5-fold mean 95.5** | **yes** (`wall-share-0.1`) |
| 30 | **Smooth prior along the wall** (default budget; compare with 19) | `full-fold0-smoothprior` | **96.5** (raw 96.3) | candidate for `full` v2 |
| 30 | **Smooth prior and log drag, 625 epochs** (compare with 97.36) | `full-fold0-long50k-smoothprior` | **98.3** (raw 98.0) | candidate for `full` v2 |
| 30 | **Smooth prior and log drag, five folds** (compare with 95.53) | `full-sweep3` | **96.2** (raw 96.0) | better on every fold; settings for `full` v2 |
| 31 | **`full` v2, official test score** (v1: 97.92) | `full-sweep3` final | **98.55** (test) | to submit after v1 is published |

## 0. Shape autoencoder: choosing its training (5-fold CV, run `full-20261211-183501`)

| Candidate | Mean validation loss | Outline RMSE [chord] | Reflex accuracy | CFD Cl RMSE | Thickness probe R² |
|---|---|---|---|---|---|
| 400 epochs, weight decay 1e-4 | 0.0252 ± 0.013 | 0.00019 | 0.50 | 0.021 | 0.997 |
| **400 epochs, weight decay 1e-2 (chosen)** | **0.0252 ± 0.013** | **0.00018** | **0.50** | **0.020** | **0.997** |
| 800 epochs, weight decay 1e-4 | 0.0508 ± 0.015 | 0.00019 | 0.48 | 0.024 | 0.995 |
| 800 epochs, weight decay 1e-2 | 0.0490 ± 0.016 | 0.00019 | 0.47 | 0.022 | 0.995 |

- Longer training overfits; weight decay made no difference.
- A linear fit on `z` recovers thickness, inviscid Cl(0°) and lift slope on unseen airfoils with R² ≈ 0.997.
  `z` carries both shape and aerodynamics.
- The reflex flag stayed at chance (50%): the outline barely shows it. Its loss dominated model selection, so
  its weight is now 0 (this sweep ran with 0.02).
- Fold 4's loss is about 3× the others because of the CFD-loads head. TODO: find the airfoils responsible.

## 1–2. Predicting velocity through a wall factor (64.1 → 86.9)

The first flow model predicted velocity directly and failed on the wall. Wall shear error was 119% and Cd R²
was −0.26. Wall shear comes from the velocity gradient at the wall, and the first mesh points off the wall are
about 1e-6 chord away, so tiny output errors become huge gradient errors.

**Change:** predict a correction scaled by φ(d) = d / (d + δ), δ = 5e-5 chord. No-slip then holds exactly, and
near the wall the network outputs a normal-sized number (about δ × the wall gradient).

**Why it works:** with 1% output noise, wall-shear error went from 12–24% to 0.2–0.3% (3 cases). A δ of 5e-5
makes near-wall targets about the size of far-field ones (99th percentile about 1, against 0.4–0.9). δ = 2e-4
and 1e-3 gave tails up to about 6 and 37.

| Component | Direct velocity | Wall factor |
|---|---|---|
| Surface pressure | 6.16% | 3.79% |
| Wall shear | 118.6% | 7.18% |
| Velocity | 1.73% | 0.83% |
| Pressure | 3.60% | 2.49% |
| Cd R² | −0.26 | 0.804 |
| **Score** | **64.1** | **86.9** |

## 3. Law-of-the-wall prior (86.9 → 87.7)

**Change:** give the network a prior that already has a boundary layer. The panel velocity is damped by
Musker's profile, using friction estimated from a flat-plate formula; the network corrects that.

Tests caught two bugs on the way:
- Musker's published constants give u⁺(0) = −0.009, which more than halved the wall gradient. Fixed by
  subtracting the offset.
- A soft cap (p = 4) left the damping at 0.93 half a chord from the wall. Fixed with p = 20 (at least 0.995
  beyond 0.2 chord).

| Prior alone (no network) | Panel | Law of the wall |
|---|---|---|
| Wall shear | 6,925% | 32.3% |
| Velocity | 42.5% | 14.1% |
| Velocity profiles R² | 0.378 | 0.646 |
| **Score** | **9.5** | **16.2** |

Against the CFD on 5 cases, velocity error near the wall (within 0.02 chord) fell from 0.59–0.77 to 0.12–0.30,
and the estimated wall shear correlates 0.76–0.97 with the truth.

| With the network | Panel prior | Law-of-the-wall prior |
|---|---|---|
| Surface pressure | 3.79% | 3.56% |
| Wall shear | 7.18% | 4.70% |
| Velocity | 0.83% | 0.75% |
| Cd R² | 0.804 | 0.751 |
| **Score** | **86.9** | **87.7** |

Wall shear improved by 35%. Cd R² dropped although the mean drag error was unchanged, and one fold and one seed
can't settle +0.8 overall; the 5-fold sweep compares the two priors properly.

## Diagnosis: where the 87.7 model loses points (60 cases each)

| Cases | Score | Surface p | Wall shear | Cd R² | Pressure-drag error | Friction-drag error |
|---|---|---|---|---|---|---|
| validation | 85.6 | 3.87% | 5.29% | 0.672 | 54% | 1.6% |
| training | 87.9 | 3.30% | 4.96% | 0.758 | 40% | 1.4% |

- **It underfits rather than overfits.** It does almost as badly on airfoils it trained on.
- **The drag error is pressure drag.** Friction drag is within 1.5%. Pressure drag is the small remainder of
  large surface forces (Cd_p ≈ 0.005 against Cl ≈ 1), so a few percent of surface-Cp error becomes about 50%
  drag error. The worst cases are at the edges of the angle range (12–14° and −4°).
- **Training was still improving at epoch 100.** Validation velocity error went 0.0087 → 0.0077 → 0.0075 over
  the last 20 epochs.

## 4–5. RANS physics loss (77.8 and 87.2: dropped)

**Idea:** make the predicted field satisfy the steady RANS equations, as a loss term on continuity and momentum
residuals.

**How:**
- The network is point-wise, so derivatives come from a least-squares quadratic fit over each node's mesh
  neighbours.
- With ν_t predicted, momentum is closed, and k and ω aren't needed.
- The loss is applied only where the CFD truth itself passes (truth residual under 5%).
- It uses the robust form log(1 + r²).
- Exact-solution tests: quadratic fields, Poiseuille flow, varying ν_t.

| Model | Score | Surface p | Cd R² | Continuity residual | Momentum residual |
|---|---|---|---|---|---|
| CFD truth | – | – | – | 0.003 | 0.009 |
| Wall-law prior | 16.2 | – | – | 0.080 | 1.93 |
| Data only (87.7 model) | 87.7 | 3.56% | 0.751 | 0.53 | 31.9 |
| Physics weight 0.1 | 77.8 | 5.17% | 0.284 | 0.062 | 1.05 |
| Physics weight 0.01 | 87.2 | 4.04% | 0.748 | – | about 10 (training) |

**Learned:**
- **The data-only network is rough at the mesh scale.** Its momentum residual is 18× the prior's, even far
  from the wall.
- **The physics term does cut the residuals,** 30× at weight 0.1, but the scores get worse. The model is still
  about 100× above the truth's residual, so the loss trades data fit for fields that are still far from
  physical.
- **It isn't a gradient-imbalance problem.** At 0.01 the physics gradient stayed small (0.3–0.5 against a data
  gradient of 24 → 0.24), and the final data loss matched the baseline (0.0171 against 0.0167). Neutral, at
  best.
- **Gradient clipping** at norm 1 was active on every step for the first ~30 epochs, falling to 1% by the end.

## 6–7. Pressure-force loss (77.1 and 87.4: dropped)

**Idea:** train directly on the integrated pressure drag and lift. They are exactly linear in wall Cp, with
weights reproducing airfrans to 1e-8.

| Model | Score | Surface p | Wall shear | Cd R² |
|---|---|---|---|---|
| Data only | 87.7 | 3.56% | 4.70% | 0.751 |
| Force weight 0.1 | 77.1 | 13.98% | 7.78% | 0.951 |
| Force weight 0.01 | 87.4 | 6.00% | 5.27% | 0.934 |

**Learned:** the force loss fixes drag (Cd R² 0.93–0.95) but trades away the shape of the pressure curve at
every weight. Drag is one weighted sum of about 1,000 wall values, so the network can hit it by reshaping the
curve badly. At weight 0.1 the force gradient was 5–8× the data gradient.

## 8–9. Removing the wall-only inputs (81.3 and 60.3: dropped)

**Idea:** the normals and the on-wall flag are non-zero only on wall nodes. Dropping them might force wall Cp to
join up smoothly with the field just off the wall, and stop the force loss from reshaping the wall alone.

| Model | Score | Surface p | Cd R² |
|---|---|---|---|
| With them (87.7 model) | 87.7 | 3.56% | 0.751 |
| Without them | 81.3 | 5.67% | 0.499 |
| Without them + force 0.1 | 60.3 | 33.7% | −0.141 |

**Learned:** the network needs them to get wall Cp right. The continuous wall-distance inputs don't replace
them.

## 10. Drag projection (87.7 → 91.0: kept)

**Idea:** since training on the drag integral spoils the curve, fix drag *after* prediction.

- A GP predicts each airfoil's pressure drag from `z`, the angle and Re: validation R² 0.983, against 0.782 for
  integrating the network's own wall Cp.
- The wall Cp is then changed by the smallest amount that gives that drag while keeping the lift.

| | Score | Surface p | Cd R² |
|---|---|---|---|
| Raw | 87.7 | 3.56% | 0.751 |
| + drag projection | **91.0** | 3.63% | **0.981** |

The median change is 0.3% of the wall Cp. It was built into training as the default and confirmed by a retrain
through the integrated code: raw 87.7, projected 91.0, GP R² 0.982.

**Why it works:** a per-airfoil scalar is a smooth function of (z, angle, Re), which a GP fits well from 640
airfoils. The network has to produce it indirectly, through 1,000 wall values that nearly cancel.

## 11. Whole-surface projection (dropped)

**Idea:** extend the projection to the shape of the whole wall-Cp curve. Represent Cp at fixed stations along
the surface, take its POD modes over the training airfoils, and predict each mode's coefficient with a GP.
Then correct the network's curve toward those coefficients.

**Attempt 1 (stations by x/c, 100 a side):**
- The mode GPs were accurate: R² of 0.99 or more for the first 5 modes, falling to about 0.7–0.8 by mode 20.
  10 modes capture 99.95% of the variance.
- A pure-GP surface beat the network at the stations (0.023 against 0.035 relative L2).
- But every correction made the wall Cp at the nodes *worse* (0.033–0.050 against 0.0327).

**Cause:** stations spaced by x can't follow the rounded nose, where x hardly changes while Cp swings from
stagnation to suction. Round-tripping the truth through the stations alone cost 4.5% (up to 8.5%).

**Attempt 2:** stations by arc length, 200 a side, which cuts the round-trip error to 0.18%.
- The mode GPs got better: R² 0.988–0.999 for the first 5 modes, and 0.78–0.95 for modes 11–20.
- Still, every correction made the wall Cp worse than the network alone (0.0327):

| Variant (each followed by the drag projection) | Wall-Cp relative L2 |
|---|---|
| Network, drag projection only | **0.0327** |
| Minimum-change projection onto 1–20 GP modes | 0.034–0.039 |
| Network with its first 1–20 mode coefficients replaced by the GP's, smoothly | 0.041–0.048 |
| Pure GP surface (20 modes) | 0.035 |

**Learned:** the network's low modes are already more accurate than the GP's. Even mode 1, with GP R² 0.999,
makes it worse when swapped in. The network's remaining surface error sits in local, fine-scale detail that
smooth modes can't fix. A per-airfoil scalar like drag suits the GP; the shape of the curve doesn't. Dropped.
The scripts stayed in the scratch folder, not in the repo.

## 12. Comparison with leaderboard entries of the same design

Two `full`-split entries close to ours in design and size, from their public `submission.json` records
(test scores; ours is the fold-0 validation score):

| | ENSEEIHT world model | Michigan panel-residual FiLM MLP | Ours |
|---|---|---|---|
| Score | 98.5 | 97.5 | 91.0 |
| Parameters | 0.90M | 0.94M | 0.93M |
| Surface pressure | 0.39% | 0.36% | 3.56% |
| Wall shear | 1.00% | 1.44% | 4.70% |
| Field pressure | 0.28% | 0.38% | 2.56% |
| Cd R² | 0.989 (no correction) | 0.974 | 0.751 raw, 0.980 projected |
| Training samples | about 5 billion points | 3.3 billion (50k steps × 65,536) | 0.26 billion (8k steps × 32,768) |

**Learned:**
- **The recipe is shared.** Panel prior + FiLM-conditioned MLP + a no-slip wall factor is common to all three.
  Neither of the others uses a law-of-the-wall velocity prior or an exact drag projection.
- **Training budget is the most likely cause of our 10× larger pressure errors.** We train on 12–20× fewer
  point samples, and we were already underfitting and still improving when training stopped.
- Tested in section 13: the longer budget gave 94.9.

**GP variants tried on the way:** Matérn 5/2 with a linear mean and 3 starts did no better than the RBF GP on
the modes, and slightly worse on drag (0.977 against 0.982). RBF stays. The options remain in `drag_gp.py`.

## 13. Training at the leaderboard budget (91.0 → 94.9: kept)

Same model, prior and drag projection as row 10; only the budget changed: 50,000 steps × 65,536 points
(8 cases × 8,192), a 131,072-point pool per case, 625 epochs. That is about 12× the earlier 8,000 × 32,768
and matches Michigan's recorded budget. It took 13,484 s to train (3.75 h) and 14,078 s with scoring, on this PC.

| | Default budget (`full-fold0-walllaw-dragproj`) | 50k steps (`full-fold0-long50k`) |
|---|---|---|
| Score, raw | 87.7 | 91.5 |
| **Score, with drag projection** | **91.0** | **94.9** |
| Surface pressure (projected) | 3.63% | 2.05% |
| Wall shear | 4.70% | 2.15% |
| Field velocity | 0.75% | 0.48% |
| Field pressure | 2.56% | 1.65% |
| Cd R², raw / projected | 0.751 / 0.980 | 0.747 / 0.981 |
| Drag GP Cd_p R² (validation) | 0.982 | 0.982 |

**Learned:**
- **Budget was the main limit.** Every field error fell by 35–55%. Wall shear more than halved.
- **Raw Cd did not improve** (R² 0.747). Integrated drag stays the network's weak point even when its fields are
  better, so the drag projection is still worth 3.4 points.
- The projection now costs a little surface pressure (1.97% → 2.05%), as before.
- Validation errors were still falling at the end of training (wall Cp 0.0195 at epoch 550, 0.0190 at 625), but
  slowly, as the one-cycle learning rate decayed.
- Pressure is still 4–5× worse than the leaderboard entries (2.05% against 0.36–0.39% surface pressure), so the
  budget does not explain the whole gap. TODO: settle how much of what remains is architecture (the changes
  under "Ideas not yet tried") and how much is more training, with ablations at this budget on the HPC.
- One seed, fold 0 only. All 5 folds were run later, with a better model (section 20).

**The drag GP did the work of most of the extra training, for minutes instead of hours.** The same two runs, read
the other way:

| | Training | Extra cost over the short run | Score | Cd R² | Surface pressure |
|---|---|---|---|---|---|
| Short run, raw | 100 epochs, 26 min | – | 87.7 | 0.751 | 3.56% |
| **Short run + drag GP and projection** | 100 epochs, 26 min | **2–3 min** (GP fit, laptop CPU) | **91.0** | **0.980** | 3.63% |
| Long run, raw | 625 epochs, 3.75 h | 3.3 h (laptop GPU) | 91.5 | 0.747 | 1.97% |
| Long run + drag GP and projection | 625 epochs, 3.75 h | 3.3 h + 2–3 min | 94.9 | 0.981 | 2.05% |

- The GP recovered 3.4 of the 3.8 points that 6× the epochs did, at roughly 1/70 of the extra time. The fit was timed
  afterwards on two sweep folds of 640 airfoils: 111 s and 195 s.
- **The two are not interchangeable.** The GP fixes one integrated number (Cd, 15% of the score) and leaves the fields
  as they were; the training improved the fields and left Cd alone. That is why the gains add up.
- It is worth most when the network's own drag is poor. Better inputs shrank the gain from 3.4 points to nothing on
  this fold (sections 14–19), and longer training alone did not. Section 20 has all five folds.
- Fold 0, one seed.

## 14. Bug fix: wall normals pointed into the airfoil (91.0 → 93.1 at the default budget: kept)

AirfRANS' aerofoil normals point into the airfoil. `read_case` evaluated the wall points' panel prior at
`position + 1e-5 · normal`, so every wall point's prior came from inside the airfoil (Cp −1.29 at a stagnation
point where the CFD gives +0.99). Rows 1–13 all had this bug. The normals are now flipped to point into the fluid
(flow cache v3); this also flips the `nx`, `ny` inputs. A test reads a real case and checks the prior.

| Default budget (8,000 steps) | Before (`full-fold0-walllaw-dragproj`) | After (`full-fold0-outwardnormals`) |
|---|---|---|
| Prior alone: wall Cp error | 169% | 22% |
| Prior alone: field pressure error | 28.3% | 20.1% |
| Score, raw | 87.7 | 91.7 |
| **Score, with drag projection** | **91.0** | **93.1** |
| Surface pressure (projected) | 3.63% | 1.96% |
| Wall shear | 4.70% | 4.39% |
| Field velocity | 0.75% | 0.75% |
| Field pressure | 2.56% | 2.17% |
| Cd R², raw / projected | 0.751 / 0.980 | 0.877 / 0.979 |

**Learned:**
- **Surface pressure error almost halved,** and raw drag improved a lot (Cd R² 0.751 → 0.877), because the
  network no longer has to cancel a wrong prior at the wall. The drag projection now adds 1.4 points, not 3.4.
- Velocity is unchanged: the wall-law prior sets wall velocity to zero, so the bug only affected pressure.
- At the default budget the fixed model's raw score (91.7) already matches the 50k-step run without the fix
  (91.5). Tested together with the near-wall points in section 16.

## 15. Near-wall points (93.1 → 93.6 at the default budget: kept)

The scorer's wall shear is the mesh velocity gradient at each wall node, which uses only the wall node (velocity
0) and the points sharing a cell with it. On 20 fold-0 validation cases (93.1 model, medians): wall-shear error
2.71%; with the CFD velocity put on those first-layer points only, 0.00%. The model's velocity error there was
7.9%, against 0.75% over the field. Training hardly saw them: the wall share of each batch held only wall nodes,
whose velocity is masked out, so the ~1,030 first-layer points per case (of ~180k) were ~0.5% of each batch.

Change: the flow cache (v4) stores a `near_wall` mask (points sharing a cell with a wall point). They are always in
the pool, drawn with the wall nodes from the wall share of each batch, and weighted 5×, with velocity learned. The
wall share went from 10% to 20%, which keeps about as many wall nodes per step (wall + near-wall points: median
2,038 per case, about half each). `near_wall=False` turns it off.

| Default budget | Before (`full-fold0-outwardnormals`) | After (`full-fold0-nearwall`) |
|---|---|---|
| Score, raw | 91.7 | 92.9 |
| **Score, with drag projection** | **93.1** | **93.6** |
| Wall shear | 4.39% | 2.46% |
| Surface pressure (projected) | 1.96% | 2.03% |
| Field velocity | 0.75% | 0.95% |
| Field pressure | 2.17% | 2.33% |
| Cd R², raw / projected | 0.877 / 0.979 | 0.923 / 0.981 |
| Velocity profiles R² | 0.999 | 0.997 |

**Learned:**
- **Wall shear error fell 44%,** and raw Cd improved (friction drag comes from the same gradient).
- **Field velocity and pressure got worse** (0.75% → 0.95%, 2.17% → 2.33%): each step now has 80% field points,
  not 90%, and the network spends capacity at the wall. The net gain is small (+0.5 projected, +1.2 raw).
- Two things changed at once (near-wall points and the wall share), so their effects are not separated.
  TODO: a sweep on the wall share (0.1, 0.15, 0.2) and the near-wall weight, at the long budget, to keep the wall
  shear gain without the field loss.

## 16. Both fixes at the 50k-step budget (94.9 → 94.9: no net gain)

Run `full-fold0-long50k-nearwall`: the 50k-step budget of section 13 (625 epochs, 8 cases × 8,192 points, pool
131,072) with the wall-normal fix (section 14), the near-wall points and the 20% wall share (section 15). Training
took 14,230 s on the laptop GPU, about the same as section 13.

| 50k-step budget | Before fixes (`full-fold0-long50k`) | With both (`full-fold0-long50k-nearwall`) |
|---|---|---|
| Score, raw | 91.5 | 92.7 |
| **Score, with drag projection** | **94.9** | **94.9** |
| Surface pressure (projected) | 2.05% | 1.82% |
| Wall shear | 2.16% | 1.72% |
| Field velocity | 0.48% | 0.64% |
| Field pressure | 1.65% | 1.94% |
| Cd R², raw / projected | 0.747 / 0.981 | 0.831 / 0.982 |
| Velocity profiles R² | 0.9996 | 0.9988 |

**Learned:**
- **The wall improved and the field got worse by about as much.** Surface pressure −11% and wall shear −20%
  (about +0.4 points together), against field velocity +35% and field pressure +18% (about −0.4). Same pattern as
  section 15 at the default budget, so it is likely the 20% wall share taking points away from the field.
- **Raw drag improved a lot** (Cd R² 0.747 → 0.831), but the projection replaces the network's drag anyway, so it
  doesn't show in the projected score.
- **The training log's wall-pressure metric disagreed with the scorer:** `val_wall_p_rel_l2` went 1.90% → 2.30%
  while the scored surface pressure went 2.05% → 1.82%. Judge wall changes by the FluidsBench score.
  TODO: find why the two differ (pooled vs per-case averaging, or the scorer's wall node set).
- The wall-share sweep (section 15's TODO) is now the clearest next test: keep the near-wall points, and lower the
  share to 0.1–0.15 to win back the field.

## 17. Nearest-wall-point inputs (93.6 → 95.3 at the default budget: kept)

Why: the leading-edge check (fold-0 validation airfoils, scratch experiment) showed the shape latent z already holds
the leading-edge radius to 0.6% (a quadratic fit from z; the autoencoder's decoder gets it only to 12%, but the flow
model never uses the decoder). So z was not missing detail; the question was whether the network can turn a global
z into a correction at one particular place. Off-wall points had no local wall information at all: their normal
input was 0.

Change: 6 inputs per mesh point from the nearest point on the prior's panel outline (150 panels per side): its
outward normal (2), log10 curvature, signed surface position (0 at the leading edge, +1 / −1 at the trailing edge
on the upper / lower side) and the panel method's Cp and tangential speed. Node values are interpolated along the
panel; behind the trailing edge the side is taken from which panel faces the point. Geometry and angle only, like
the prior. Own cache `nearwall_v1_p150` (about 3.4 GB for 800 cases, about 35 minutes to build on the laptop while
nothing else runs). `FlowTrainConfig.nearest_wall_features`, now on by default; models trained before it load
with it off.

| Default budget | Before (`full-fold0-nearwall`) | After (`full-fold0-nearestwall`) | 50k steps (`full-fold0-long50k-nearwall`) |
|---|---|---|---|
| Score, raw | 92.9 | 95.0 | 92.7 |
| **Score, with drag projection** | **93.6** | **95.3** | 94.9 |
| Surface pressure (projected) | 2.03% | 1.42% | 1.82% |
| Wall shear | 2.46% | 1.68% | 1.72% |
| Field velocity | 0.95% | 0.83% | 0.64% |
| Field pressure | 2.33% | 1.64% | 1.94% |
| Cd R², raw / projected | 0.923 / 0.981 | 0.958 / 0.982 | 0.831 / 0.982 |
| Velocity profiles R² | 0.997 | 0.998 | 0.999 |
| Training time | 1,572 s | 1,920 s | 14,230 s |

**Learned:**
- **Every component improved,** most at the wall: surface pressure −30%, wall shear −32%, field pressure −30%.
  The network uses 1,536 more parameters (799,364).
- **At the default budget it beats the 50k-step run** on every metric except field velocity and profiles, in an
  eighth of the time.
- **Raw drag improved too** (Cd R² 0.923 → 0.958), so the raw score (95.0) is almost the projected one.
- Local wall information was the gap, not z's content.
- TODO: the 50k-step budget with these inputs; and the same check on all folds.

## Diagnosis: where the 95.3 model loses points (160 cases)

Error maps and breakdowns of `full-fold0-nearestwall` on its 160 validation cases (scratch experiment; plots in
`runs/flow/full-fold0-nearestwall/fold0/error_maps/`). Points lost: surface pressure 1.4, field pressure 1.1, field
velocity 1.0, wall shear 0.8, Cd 0.3.

| AoA | Cases | Field pressure | Surface Cp | Velocity | rms wall Cp (CFD) |
|---|---|---|---|---|---|
| −5° to 0° | 39 | 2.83% | 2.77% | 1.09% | 0.64 |
| 0° to 5° | 48 | 1.63% | 1.39% | 0.67% | 0.55 |
| 5° to 10° | 39 | 1.13% | 0.81% | 0.74% | 1.44 |
| 10° to 15° | 34 | 0.87% | 0.65% | 0.85% | 3.56 |

- **Low and negative angles have the largest relative errors,** but their absolute errors are about the same as at
  high angle (wall Cp: about 0.018 against 0.023): high-angle pressure fields are 5-6× larger and the scorer divides
  each case by its own size.
- **Surface pressure:** 90% of the squared surface-Cp error is within |s| < 0.1 of the leading edge (44% of wall
  nodes), and the error per node there is about 3× the mid-chord level.
- **Field pressure:** 70% of each case's squared error is within 0.01 chord of the wall; near field, wake and far
  field about 10% each.
- Worst case (NACA 1.9/4.3/5.0 at −2.4°, field pressure 14.7%): an error band along the lower surface from the
  leading edge, possibly lower-surface separation on a thin cambered airfoil at negative angle (not checked).

**Panel count of the prior** (scratch experiment, 160 cases). Prior Cp against a 600-per-side prior (discretisation
error alone), median / max: 150 per side 3.6% / 12.4% on the wall and 3.9% / 9.2% at the leading edge; 300 per side
1.5% / 3.7% and 1.6% / 3.7%. Against the CFD, wall Cp median 19.8% (150), 17.9% (300), 17.2% (600): most of the
prior's error is viscous, but the 150-panel discretisation error is larger than the model's final surface error.
Tested in section 19.

## 18. Per-case pressure weights (95.3 → 94.9: dropped)

Why: the diagnosis above shows the loss (squared error on globally normalised Cp) counts a high-angle case's
pressure up to ~40× more than a low-angle one, while the scorer weighs each case by its own size. Change:
`case_pressure_power` divides each training case's Cp loss by its CFD Cp mean square to that power (wall nodes by
the wall's, other points by the field's), with the weights scaled to average 1. Power 1 matches the scorer; the
weights ranged 0.004-3.6 (wall) and 0.008-4.2 (field).

| Default budget | Without (`full-fold0-nearestwall`) | Power 1 (`full-fold0-cpweight1`) |
|---|---|---|
| Score, raw | 95.0 | 94.1 |
| **Score, with drag projection** | **95.3** | **94.9** |
| Surface pressure (projected) | 1.42% | 1.66% |
| Field pressure | 1.64% | 1.84% |
| Field velocity | 0.83% | 0.81% |
| Wall shear | 1.68% | 1.65% |
| Cd R², raw | 0.958 | 0.919 |

**Learned:**
- **Pressure got worse on the scorer's own per-case measure,** not better: the validation mean of per-case relative
  errors rose too (wall 1.43% → 1.65%). Down-weighting high-angle cases did not buy accuracy at low angle.
  A likely reason: high-angle cases carry most of the pressure signal, and the network learns pressure features
  from them that low-angle cases also use.
- Raw drag got worse (Cd R² 0.958 → 0.919): drag is a cross-case absolute measure that high-angle cases dominate.
- `case_pressure_power` stays in the code at 0 (off). A milder power (0.5) was not tried.

## 19. Prior with 300 panels per side (95.3 → 95.9: kept)

Why: the diagnosis above put 90% of the surface-pressure error at the leading edge, where the 150-per-side prior had a
3.6-3.9% median discretisation error (up to 12% in some cases); 300 per side cuts that to about 1.5%.

Change: `FlowTrainConfig.prior_panels` (now 300; models saved earlier load with 150). Each count has its own flow
and nearest-wall caches (`flow_v4_p300`, `nearwall_v1_p300`). The flow cache is derived from the p150 one with only
the prior, y+ estimate and BL fraction recomputed (`flow_data.reprior_case`; no mesh reading). On the laptop the two
caches took about 2.5 hours for 800 cases, mostly the nearest-wall search.

| Default budget | 150 per side (`full-fold0-nearestwall`) | 300 per side (`full-fold0-panels300`) |
|---|---|---|
| Prior alone: wall Cp / field Cp | 21.95% / 20.08% | 20.50% / 19.04% |
| Score, raw | 95.0 | 95.9 |
| **Score, with drag projection** | **95.3** | **95.9** |
| Surface pressure (projected) | 1.42% | 1.19% |
| Wall shear | 1.68% | 1.38% |
| Field velocity | 0.83% | 0.76% |
| Field pressure | 1.64% | 1.43% |
| Cd R², raw / projected | 0.958 / 0.982 | 0.977 / 0.982 |
| Velocity profiles R² | 0.998 | 0.998 |

**Learned:**
- **Every field component improved** (surface pressure −17%, wall shear −17%, field pressure −13%, velocity −8%),
  from a prior that is only about 1.5 points better on its own. A more accurate inviscid part leaves the network less
  to correct where it is hardest.
- **The drag projection is now neutral** (95.906 raw, 95.893 projected): raw Cd R² rose to 0.977, and moving the wall
  Cp to the GP's drag now costs about as much surface accuracy (1.10% → 1.19%) as it gains in Cd.
  TODO: the 50/50 blend of network and GP drag, or turning the projection off.
- TODO: 600 per side (the prior check measured 600 against itself only; compare against a finer reference first).

## 20. All five folds at the 50k-step budget (sweep `full-sweep2`, Iridis: `wall-share-0.1` kept)

Four candidates with the section 19 model, 625 epochs each, 5 folds. FluidsBench score with the drag projection:

| Candidate | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Mean, raw |
|---|---|---|---|---|---|---|---|
| `base` (20% wall share) | 97.06 | 97.49 | 97.76 | 97.63 | 86.99 | 95.38 | 95.45 |
| **`wall-share-0.1`** | 97.36 | 97.54 | 97.81 | 97.78 | 87.15 | **95.53** | **95.49** |
| `wall-share-0.15` | 97.24 | 97.43 | 97.78 | 97.66 | 87.08 | 95.44 | 95.42 |
| `panels-600` | 97.08 | 97.60 | 97.84 | 97.69 | 87.10 | 95.46 | 94.99 |

**Learned:**
- **The long budget now pays:** fold 0 went from 95.9 to 97.1 with the same settings (`base`).
- **The candidates are tied.** They span 0.15 points, less than the noise between seeds is likely to be.
  `wall-share-0.1` leads with and without the projection, so it was kept.
- **600 panels per side did not help** overall. It gave the best surface pressure (0.92% raw against 0.96–0.98%) but
  the worst raw drag.
- **Fold 4's low score comes from two of its 160 airfoils.** Without them it would score 98.4 (`wall-share-0.1`).

| | `50.077_-4.416_2.834_4.029_1.0_5.156` | `37.191_-4.384_1.742_3.249_0.0_5.697` |
|---|---|---|
| Thickness, angle | 5.2%, −4.4° | 5.7%, −4.4° |
| Cd, CFD / predicted (raw) | 0.046 / 0.011 | 0.035 / 0.010 |
| Field pressure error (fold median 0.5%) | 422% | 231% |

  In the CFD the flow separates at the leading edge and stays separated along much of the lower surface, which looks
  like thin-airfoil stall; the model predicts attached flow. The 18 other training airfoils under 8% thick and below
  −3° all have normal drag (0.007–0.009), some at steeper angles. Both separated cases were held out together, so the
  model had no example. TODO: whether these two solutions are converged; the simulations' residuals would settle it.
  Both stay in the refit's training set.

**The drag projection is now insurance.** Over the 20 runs it lowered the score in 13, by up to 0.45, because it moves
the wall pressure (about 0.1 points of surface error). It helped all four candidates on fold 1, by 0.2 to 2.6, where
the raw Cd R² was as low as 0.81 and the projection restored 0.99. It cannot fix the stalled cases: the GP misses them
too. It stays on, because the refit has no validation fold that would show a poor raw drag.

**Cost:** 6.2 to 9.7 h of training per run on 16 cores, with about ten tasks sharing each node. 12 of the 20 hit the first 10 h limit
and had no checkpoint to resume from; training now saves one every 25 epochs.

## 21. Final training on a GPU

The submitted model was retrained on all 800 cases on one Kaggle Tesla T4, so that its training cost compares with other
entries: 33 s for the shape encoder and 1.89 h for the flow network. The same training took 7.9 h on 16 Iridis cores,
and both ended at a training loss of 0.00083. The CPU version was not scored on any test case.

The first attempt ran out of Kaggle's 30 GB of memory while building the 9.4 GB training pool, because loading held
several copies at once. Writing cases straight into the final arrays and normalising in place cut the peak from 2.6 to
1.8 times the pool's size (measured on 100 cases), with bit-identical data.

## 22. Faster prediction

The first timed run over the 200 test cases took 9.41 s per case on the laptop (NVIDIA T500). In a profile of one case,
the panel method's velocity at the mesh points, in NumPy, was 75% of it, and a lift curve that only training needs
about 10%. The velocities now run on the GPU in double precision, the lift curve is skipped, the panel system is solved
once per case instead of twice, and the nearest-panel search uses a k-d tree. The same run now takes 1.90 s per case.
Of the 200 predictions, 196 are bit-identical to the earlier ones and the other 4 differ by at most 5e-7.

## 23. The official test score: 97.92

The submitted model (section 21, drag projection on) was scored once by FluidsBench's evaluator on the 200 test cases,
on 23 December 2026.
An earlier start of the same evaluation was stopped at 101 of 200 cases, before it gave a score.

| | Test | 5-fold mean, same setting |
|---|---|---|
| **Overall** | **97.92** | 95.53 |
| Field / force / diagnostic score | 96.33 / 99.08 / 99.93 | |
| Surface pressure error | 0.643% | 1.048% |
| Cd R² | 0.985 | 0.917 |

- It is close to folds 0 to 3 (97.4 to 97.8). The fold mean is lower because of fold 4's two separated airfoils
  (section 20).
- The fields cost the most: the field score is 96.3, against 99.1 for the forces.
- Against the 35 `full` submission files in the repository on 10 December, it would be 13th, or 12th counting one
  method's two versions once. Two single-model entries score higher: Stochos DIM-GP (98.93) and the FiLM auto-decoder
  "World model" (98.49, 3.5 h on the same type of GPU).
- Every entry above it reports more training time except Stochos DIM-GP (0.21 h, on a faster GPU).

This score must not guide any further choices for this split: a new version is chosen on the validation folds.

## 24. Log drag and the suction peak (for `scarce`)

On `scarce`, one airfoil (`50.077_-4.416_2.834_4.029_1.0_5.156`, 5.2% thick, at −4.4°) has the highest drag of the 200
training cases: Cd 0.046, against a median of 0.011. The drag GP misses it when it is held out (fold 0), and its
neighbours were predicted too high when it is trained on. Two options were added to the drag GP, both already used by
published entries:

- `drag_gp_log`: model log(Cd_p), as Stochos DIM-GP, Simullus-AeroPhys, the potential-flow Transolver ensemble and the
  5-member panel-prior FiLM ensemble do.
- `drag_gp_suction_peak`: add the panel method's lowest wall Cp to the inputs, as most of those entries do.

GP alone, R² of the pressure drag on each `scarce` fold (40 validation cases, shape encoder trained for 400 epochs):

| | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Median error |
|---|---|---|---|---|---|---|---|
| As submitted for `full` | 0.299 | 0.737 | 0.956 | 0.971 | 0.985 | 0.790 | 4.0% |
| Log | 0.298 | 0.978 | 0.991 | 0.997 | 0.995 | 0.852 | 1.3% |
| Peak | 0.312 | 0.736 | 0.994 | 0.993 | 0.994 | 0.806 | 1.5% |
| **Log and peak** | 0.352 | 0.977 | 0.997 | 0.999 | 0.999 | **0.865** | 1.1% |

- Neither predicts the stalled airfoil itself. Fold 0 without it: 0.990 before, 0.997 with both.
- A turbulent boundary-layer separation estimate (Buri's parameter from the panel solution) as a further input added
  nothing (0.864), and did not flag the stalled airfoil: it ranked 184th of 200.
- Both options are off by default, so the submitted `full` model is unchanged.

FluidsBench score of the Kaggle sweep's `steps-25k` folds (`scarce-sweep1`, 40 validation cases each), changing only the
drag correction:

| | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Cd R² mean |
|---|---|---|---|---|---|---|---|
| No correction | 74.02 | 75.17 | 95.65 | 95.49 | 95.29 | 87.12 | 0.540 |
| As submitted for `full` | 71.62 | 86.13 | 95.53 | 95.70 | 95.95 | 88.99 | 0.787 |
| Log | 71.61 | 89.55 | 96.11 | 96.31 | 96.10 | 89.94 | 0.848 |
| Peak | 71.81 | 86.16 | 96.17 | 96.24 | 96.09 | 89.30 | 0.804 |
| **Log and peak** | 72.50 | 89.55 | 96.29 | 96.36 | 96.15 | **90.17** | **0.863** |

- Log and peak beats the submitted correction on all five folds, and no correction on four. It still loses to no
  correction on fold 0 (72.50 against 74.02), where the stalled airfoil (true Cd 0.046) is predicted at 0.010 with it
  and 0.013 without.
- Longer training did not help: `steps-50k` averaged 86.11 without correction and 88.67 with the submitted one.
- The first two rows reproduce the scores saved by the training run. The options were chosen on these same folds, so
  90.17 may be slightly high.
- Refitting the submitted GP on another computer moved single low-drag predictions by up to 33% (fold 3), but its R² by
  at most 0.006. The log and peak fit did not change when its inputs were nudged by 1e-7.
- Score files and scripts: `results/scarce-drag-options/` (not in git).
- **Decision:** `scarce` uses both. `refit_drag` refitted the final model's drag GP on all 200 training cases (network
  unchanged), and `submission.py` describes the options, credits the entries above and gives both fold means.
- The network's design was chosen on `full`'s 800 training cases, 600 of which are not `scarce` training cases (none is
  a test case). The submission says the network is the same as `full`'s, with settings chosen on `full`'s training cases.

## 25. The official `scarce` test score: 96.00

The final `scarce` model (section 24, log drag and suction peak) was scored once by FluidsBench's evaluator on the 200
test cases, on 24 December 2026. They are the same 200 test cases as for `full`.

| | `scarce` test | `scarce` 5-fold mean | `full` test |
|---|---|---|---|
| **Overall** | **96.00** | 90.17 | 97.92 |
| Field score | 92.33 | | 96.33 |
| Force score | 99.54 | | 99.08 |
| Diagnostic score | 99.81 | | 99.93 |
| Velocity error | 0.698% | | 0.283% |
| Pressure error | 1.192% | | 0.570% |
| Surface pressure error | 1.115% | | 0.643% |
| Wall shear error | 2.108% | | 0.920% |
| Cd R² | 0.992 | 0.863 | 0.985 |

- It is close to folds 2 to 4 (96.2 to 96.4). Folds 0 (72.50) and 1 (89.55) pull the fold mean down.
- The gap to `full` is all in the fields; wall shear error more than doubles. The forces score slightly higher.
- Against the `scarce` submission files in the repository on 23 December (latest version of each method), it would be
  10th of 29, counting ours.

This score must not guide any further choices for this split, nor for `full`, which has the same test cases.

## 26. Would the `scarce` drag options help `full`?

The drag GP of each `full` fold (`wall-share-0.1`) was refitted with log drag and the suction peak (section 24) and
rescored on its 160 validation cases, with the networks unchanged. Run on 24 and 26 December 2026.

| Score | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean | Mean Cd R² |
|---|---|---|---|---|---|---|---|
| No correction | 97.81 | 96.99 | 97.81 | 98.01 | 87.47 | 95.62 | 0.918 |
| Submitted correction | 97.40 | 97.39 | 97.62 | 97.77 | 87.10 | 95.46 | 0.916 |
| Log drag | 97.83 | 97.56 | 97.85 | 98.05 | 87.41 | **95.74** | **0.931** |
| Suction peak | 96.13 | 97.27 | 97.39 | 97.46 | 87.69 | 95.19 | 0.898 |
| Log drag and peak | 97.01 | 97.58 | 97.76 | 98.02 | 87.32 | 95.54 | 0.917 |
| Saved by the run: no correction | 97.81 | 96.37 | 97.81 | 98.01 | 87.47 | 95.49 | 0.909 |
| Saved by the run: submitted | 97.36 | 97.54 | 97.81 | 97.78 | 87.15 | 95.53 | 0.917 |

- **Approximate:** the fold encoders are only on Iridis, so the validation shape codes were rebuilt from the outlines
  (worst code, typical error 0.10 to 0.14 of a standard deviation). The submitted correction comes out within 0.19 of
  its saved score on every fold.
- Fold 1 has no saved per-case scores, so its uncorrected score also uses rebuilt codes. It is 0.62 above the saved
  one, nearly all from Cd R² (0.959 against 0.910), which a few hard airfoils dominate.
- Log drag and peak together, the version planned for a second `full` entry, is level with the submitted correction's
  saved mean and below no correction scored the same way. The suction peak lowers the score here.
- Log drag alone beats the submitted correction on all five folds (mean +0.29) and no correction on four of five
  (mean +0.12). It was picked after comparing four options on these folds, so the gain may be slightly high.
- Fold 4 stays near 87 with every option: two airfoils with true Cd 0.046 and 0.035 are predicted at about 0.010.
- Score files and scripts: `results/full-v2-drag-options/` (not in git).
- `TODO:` decide whether to submit a second `full` entry with log drag alone. It would need the final model's drag GP
  refitted, new test predictions and one official evaluation, after the first entry is merged.

## 27. Moving parts against FiLM on wakes: FiLM wins

A test of a possible new small architecture, run on 26 December 2026. "Moving parts" adds up 8 learned shapes, and the
airfoil sets each one's centre, width and strength along the wake. It was compared with a FiLM MLP of the same size and
with the same parts unable to move or stretch (a neural POD). All predict the speed deficit behind the airfoil (x from
1.02 to 3 chords) from outline, angle and Reynolds number, with no panel prior. Data: `full` training cases only, 640 to
train and 160 to validate. 10,000 steps, the better of two learning rates, 3 seeds.

| Mean validation error | 10k parameters | 30k | 100k |
|---|---|---|---|
| Fixed parts | | 5.07% | |
| Moving parts | 1.86% | 1.71% | 1.87% |
| **FiLM MLP** | **1.51%** | **1.15%** | **1.07%** |

- FiLM won at every size and on every seed, so moving parts failed the rule set before the run.
- Moving parts led after 1,500 steps (4.9% against 6.7% at 10k), so it learns faster at first and then stalls. Its
  training error stalls too, so this version is too rigid rather than overfitting.
- Moving helps a lot against fixed parts, but FiLM can already shift and stretch its inputs.
- Limits: one design, wakes only, and the best learning rate was the highest one tried for every model.
- Code and runs: `results/moving-parts-test/` (not in git).

## 28. A boundary layer march as a drag GP input

Run on 27 December 2026 on the 800 `full` training cases. The panel method's surface speed drives the textbook integral
boundary layer equations from the stagnation point along both sides: Thwaites until the momentum thickness Reynolds
number reaches 200, then Head's turbulent method. The momentum thickness and shape factor H at 0.95 chord give a
Squire-Young drag estimate. Nothing is fitted to our data.

| Angle | Cases | Median estimate / RANS total Cd | 10% to 90% |
|---|---|---|---|
| -6 to 0 | 210 | 0.997 | 0.978 to 1.009 |
| 0 to 5 | 225 | 1.005 | 0.984 to 1.019 |
| 5 to 10 | 201 | 1.021 | 0.988 to 1.056 |
| 10 to 16 | 164 | 1.108 | 1.041 to 1.246 |

Pressure Cd R² of the log drag GP on the `full-sweep2` folds, with the estimate (as a log) and H as extra inputs:

| Inputs | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean of median errors |
|---|---|---|---|---|---|---|
| Shape codes (validation codes rebuilt, section 26) | 0.998 | 0.998 | 0.996 | 0.997 | 0.660 | 0.27e-4 |
| Shape codes, estimate | 0.998 | 0.998 | 0.966 | 0.996 | 0.750 | 0.16e-4 |
| Shape codes, estimate, H | 0.998 | 0.998 | 0.970 | 0.997 | 0.749 | 0.15e-4 |
| Outline components | 0.997 | 0.962 | 0.992 | 0.994 | 0.655 | 0.21e-4 |
| Outline components, estimate | 0.999 | 0.993 | 0.997 | 0.999 | 0.721 | 0.12e-4 |
| Outline components, estimate, H | 0.999 | 0.993 | 0.997 | 0.999 | 0.721 | 0.13e-4 |

- The rule set beforehand was to beat log drag alone on at least four folds. With the shape codes the model uses, the
  estimate wins only folds 1 and 4 (H: 1 and 4), so it **fails**. With outline components (8, exact for every case) it
  wins all five.
- It makes typical errors 40% to 45% smaller. The loss on fold 2 comes mostly from one airfoil at 14.4 degrees, where the
  estimate is 0.056 against a true 0.035.
- H reaches its cap of 3 on 78% of the airfoils above 10 degrees, so it says little there, and adds little to the GP.
- It misses fold 4's two airfoils (true Cd 0.046 and 0.035, estimates 0.012 and 0.009).
- `TODO:` whether the momentum thickness and H along the surface help the flow network itself, which needs a GPU run.
- Code and results: `results/bl-march-test/` (not in git).

## 29. The official `aoa_extrapolation` test score: 88.33

The final angle split model ([plan](aoa-extrapolation-plan.md)) was scored once by FluidsBench's evaluator on the 196 test
cases, on 28 December 2026.

| | Test | Best published (PhysicsNeMo ensemble) |
|---|---|---|
| Overall score | **88.33** | 90.18 |
| Velocity error | 1.56% | 1.03% |
| Pressure error | 4.67% | 4.25% |
| Wall pressure error | 2.54% | 2.02% |
| Wall shear error | 3.26% | 2.20% |
| Cd R² | 0.844 | 0.832 |
| Cl R² | 0.9998 | 0.9998 |
| Velocity profile R² | 0.996 | 0.998 |

- Against the 26 `aoa_extrapolation` submission files in the repository on 28 December, it would be 9th.
- The prediction made beforehand was about 90.5, likely 88.5 to 91.5, so it landed just below that range.
- Two stalled thin airfoils (`50.077_-4.416_2.834_4.029_1.0_5.156` and `37.191_-4.384_1.742_3.249_0.0_5.697`) cost 4.93 points
  in the four field errors. They cost the other entries in the top 15 between 4.2 and 5.1, so they do not explain the gap.
- The gap is on the other 194 airfoils. Field errors there cost 4.32 points, against 1.96 to 2.91 for the top five. Mean
  errors there are 0.94% velocity and 2.07% shear, against 0.40% and 1.00% for the best published entry.
- The Cd R² is higher than that of the eight entries above except Stochos DIM-GP.
- These are test results. They are recorded here, and must not be used to choose settings.

## 30. Where `full` loses points, and a jagged wall prior (28 December 2026)

Diagnosis for a second `full` entry, on `full` training airfoils only (`full-sweep2`, `wall-share-0.1`).

- **Surface pressure is the largest loss** on each of folds 0 to 3: 0.77 of 2.4 points on average, then wall shear 0.49,
  field pressure 0.46, velocity 0.39 and drag 0.25. On fold 4 the two separated airfoils dominate.
- **Mostly not a generalisation gap:** fold 0's wall Cp error is 0.72% on 80 held-out airfoils and 0.54% on 80 it trained on.
- **The prior is jagged along the wall.** Node to node jitter, as a share of the wall Cp norm: CFD 0.03%, the prior 0.81%,
  the same panel solution interpolated between panels (the `wall_cp` input) 0.03%. The prior is evaluated 1e-5 chords
  off the wall, close to the panels' edges. 81% of its jitter is within 10% of the surface length from the leading edge.
- The network cancels part of it: 0.36% is left in its prediction, out of a total error of 0.68% (100 held-out airfoils,
  without the last 3% before the trailing edge).
- Smoothing the predicted wall Cp over 15 nodes, with no retraining, lowers that error from 0.68% to 0.54%.
- The first mesh layer off the wall was jagged too: Cp 2.5% and u 1.1%, against 0.02% and 0.09% in the CFD.

**Fix (`smooth_prior`, off by default):** wall Cp and velocity are interpolated between panel nodes and blended into the panel
field over half a panel length, and y+ and the damping factor use interpolated values. The jitter falls to 0.03% (Cp) and
0.12% (u). Points behind the trailing edge are unchanged, because the two sides' velocities cancel at that node.

Fold 0, default budget (100 epochs), same encoder and seed, with the drag projection unless marked raw:

| | Prior as before (`full-fold0-panels300`) | Smooth prior (`full-fold0-smoothprior`) |
|---|---|---|
| Overall score | 95.89 | **96.48** |
| Overall, raw | 95.91 | **96.31** |
| Surface pressure | 1.19% | **0.87%** |
| Surface pressure, raw | 1.10% | **0.79%** |
| Wall shear | 1.38% | **1.16%** |
| Velocity | 0.76% | **0.72%** |
| Field pressure | 1.43% | **1.28%** |
| Cd R² | 0.982 | 0.982 |
| Cd R², raw | **0.977** | 0.965 |

- Every field error fell. Raw drag got slightly worse, and the projection restores it.
- One fold, one seed, short training.

**The gain holds at the full 625 epochs** (fold 0, same encoder, settings and seed, `full-fold0-long50k-smoothprior`, 3.7 h on the
laptop GPU; the old prior's run was trained on Iridis CPUs):

| | Old prior, submitted drag GP | Smooth prior, submitted drag GP | Smooth prior, log drag GP |
|---|---|---|---|
| Overall score | 97.36 | 97.68 | **98.29** |
| Surface pressure | 0.85% | 0.67% | **0.53%** |
| Wall shear | 0.78% | **0.67%** | **0.67%** |
| Velocity | 0.32% | **0.30%** | **0.30%** |
| Field pressure | 0.73% | **0.66%** | **0.66%** |
| Cd R² | 0.967 | 0.967 | **0.998** |

- Raw, without the drag projection: 97.81 -> 98.00, with surface pressure 0.71 -> 0.50%, but Cd R² 0.987 -> 0.978.
- With the smooth prior and log drag, surface pressure improved on 151 of the 160 validation airfoils, velocity on 146,
  wall shear on 139 and field pressure on 138.
- Of the 0.93 gained, log drag alone gives about 0.47: the old prior's network scores 97.83 with it (section 26, rebuilt shape
  codes). The smooth prior adds the other 0.46.
- The five fold check is below.

**All five folds, 625 epochs on Iridis** (`full-sweep3`, 29 December 2026), with the drag projection, against the submitted
settings (`full-sweep2`, `wall-share-0.1`):

| | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---|---|---|---|---|---|
| Submitted settings (v1) | 97.36 | 97.54 | 97.81 | 97.78 | 87.15 | 95.53 |
| Smooth prior, log drag GP (v2) | **98.24** | **98.13** | **98.36** | **98.50** | **87.70** | **96.19** |

| Mean of five folds | v1 | v2 |
|---|---|---|
| Surface pressure | 1.05% | **0.77%** |
| Wall shear | 1.21% | **1.02%** |
| Velocity | 0.46% | **0.44%** |
| Field pressure | 1.48% | **1.42%** |
| Cd R² | 0.917 | **0.932** |
| Velocity profiles R² | **0.9993** | 0.9992 |
| Overall, raw | 95.49 | **95.99** |

- v2 wins on every fold. Without fold 4 the means are 97.62 and 98.31.
- Surface pressure improved on 599 of the 640 airfoils that can be paired (fold 1 has no v1 per-case file).
- **The two separated airfoils in fold 4 (-4.4 degrees) are not fixed.** Predicted Cd is 0.0103 and 0.0098, against 0.0459 and
  0.0346 in the CFD. Without those two, fold 4's Cd R² is 0.999 and its surface pressure error 0.33%.
- Fold 0 agrees with the laptop GPU run (98.24 against 98.29).
- Both are `full` training cases but `aoa_extrapolation` test cases, so no fix aimed at them will be tried.
- Decision: v2's settings are confirmed for `full`. The final model was trained on all 800 cases on Kaggle on 29 December ([steps](kaggle.md)).
  Test predictions took 2.30 s per case on the laptop. The official score is in section 31.
- Scripts: `results/v2-wall-diagnosis/` (not in git).

## 31. The official `full` test score of v2: 98.55

The final v2 model was scored once by FluidsBench's evaluator on the 200 test cases, on 29 December 2026.

| | v1 | v2 |
|---|---|---|
| Overall score | 97.92 | **98.55** |
| Surface pressure | 0.64% | **0.39%** |
| Wall shear | 0.92% | **0.63%** |
| Velocity | 0.28% | **0.26%** |
| Field pressure | 0.57% | **0.51%** |
| Cd R² | 0.985 | **0.995** |
| Cl R² | 0.9999 | 0.9999 |
| Velocity profiles R² | 0.9993 | **0.9994** |

- The gain of 0.63 matches the folds' 0.66.
- Against the 33 `full` entries published on 28 December it would be 8th; v1 would be 12th. The seven above it use 2.0 million
  to 1.2 billion parameters, against 1.08 million here.
- These are test results. They are recorded here, and must not be used to choose settings.
- `TODO:` submit once the first entry is approved and published. Until then FluidsBench's contributor validation refuses v2, and that
  is its only error. The package is in WSL, `submissions/airfrans/foilprint-full-v2`.

## 32. The smooth prior on `scarce` (v2)

`scarce-sweep2`: the submitted `scarce` model with the smooth wall prior (section 30), on the same five folds and shape
encoders. Trained on Iridis (v1's folds ran on Kaggle), with log drag, the suction peak and the drag projection in both. The
rule was set before the folds ran: v2 replaces v1 only if its mean beats 90.17.

| | Fold 0 | Fold 1 | Fold 2 | Fold 3 | Fold 4 | Mean |
|---|---|---|---|---|---|---|
| Submitted (v1) | **72.50** | 89.55 | 96.29 | 96.36 | 96.15 | 90.17 |
| Smooth prior (v2) | 72.09 | **91.44** | **96.75** | **96.84** | **96.66** | **90.76** |

| Mean of five folds | v1 | v2 |
|---|---|---|
| Surface pressure | 2.35% | **2.07%** |
| Wall shear | 2.79% | **2.42%** |
| Velocity | 1.17% | **1.12%** |
| Field pressure | 3.80% | **3.68%** |
| Cd R² | **0.863** | 0.862 |

- v2 is better on four folds. Fold 0 holds the separated airfoil of section 24, whose field pressure error went from
  409% to 434%; neither version predicts it.
- Before the drag projection, surface pressure improved on 164 of the 200 airfoils.
- Decision: v2 replaces v1. Its final model was trained on all 200 cases on Kaggle on 29 December 2026 (0.82 h on one T4).
- When this was decided, the test scores of `scarce` v1 (96.00) and `full` v2 (98.55), on the same 200 test cases, were known. They
  were not used for the choice, and the submission says so.
- The official score is in section 33.

## 33. The official `scarce` test score of v2: 96.48

The final scarce v2 model was scored once by FluidsBench's evaluator on the 200 test cases, on 30 December 2026.

| | v1 | v2 |
|---|---|---|
| Overall score | 96.00 | **96.48** |
| Surface pressure | 1.11% | **0.90%** |
| Wall shear | 2.11% | **1.76%** |
| Velocity | 0.70% | **0.65%** |
| Field pressure | 1.19% | **1.12%** |
| Cd R² | **0.9925** | 0.9918 |
| Cl R² | **0.99975** | 0.99972 |
| Velocity profiles R² | **0.9981** | 0.9978 |

- The gain of 0.48 is close to the folds' 0.59. All four field errors fell; drag, lift and the profiles are very slightly worse.
- Against the 30 `scarce` entries published on 28 December it would be 8th; v1 would be 10th. The seven above it use 5.9 million to
  405 million parameters, against 1.08 million here.
- Test predictions took 2.19 s per case on the laptop.
- These are test results. They are recorded here, and must not be used to choose settings.
- `TODO:` submit once the first entry (pull request 393) is approved and published. Until then FluidsBench's contributor validation
  refuses v2, and that is its only error. The package is in WSL, `submissions/airfrans/foilprint-scarce-v2`.

## Ideas not yet tried

- Fourier features of surface position and log wall distance (the nearest-wall inputs are in, section 17).
- A wall loss weighted by segment length, as the score does.
- Longer training (300 epochs) and a bigger network (width 384, depth 8). Both are in the HPC sweep.
- Mirror symmetry: a cheap check of whether predictions break the y → −y symmetry, then either augmenting the
  data or symmetrising the predictions.
- The `aoa_extrapolation` split: see [the plan](aoa-extrapolation-plan.md).
