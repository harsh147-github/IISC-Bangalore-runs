# Neural operator for lightest-laminate design: pilot report

## 1. Summary of findings

- **The design question is answered on this plate.** The lightest feasible lay-up is 14 plies at the primary load level, rising to 20 plies at full load. Every model except V0 found the true ply count in 52 of 52 searches, and in 51 of 52 returned a lay-up with the same worst deflection as the true best one. (`all_seeds/design_runs.csv`, `design_verification.csv`)
- **The best operator (V2) is very accurate on familiar kinds of load.** On unseen lay-ups its median deflection error is 0.033% (V1 0.41%, V0 27%). (`all_seeds/summary_fields.csv`)
- **All models fail on fine-wavelength loads (H6).** Median relative error is 161% for V2. The true deflection there is tiny (median peak 0.0026 mm), so the typical absolute error is 0.0035 mm, but the worst case reaches 0.83 mm, close to the 1.06 mm limit. (`report/absolute_errors.csv`)
- **Do not trust it on a lay-up region it never saw.** The hold-out V2 calls 16% of failing near-limit plates safe; the full V2 does so for 0.17%. (`all_seeds/summary_decisions.csv`)
- **On this rectangular plate the operator does not beat Ritz one plate at a time** (2.46 ms against 1.72 ms), because Ritz only covers simple geometries and is extremely cheap there, while the operator's advantage would be that it can learn from any solver (not tested here).
- **It does pay back against FE**, after 13,594 plate queries, and against Ritz only if queries are batched, after 3,324,920. One design search at the primary load level used 20,912 plate queries. (`timing/breakeven.csv`, `all_seeds/design_runs.csv`)
- **The 90 Hz frequency floor decides nothing:** no lay-up that meets the deflection limit is below it. (`report/floor_check.csv`)

## 2. Research question

Find the **lightest feasible symmetric lay-up under an unfamiliar load distribution**, varying both the ply count and the stacking sequence. Material, planform and ply thickness are fixed, so only the ply count changes mass. The supporting question is whether a neural operator trained on a few thousand Ritz solutions earns its place against classical solvers.

## 3. Setup

Source: `config.yaml`, `results/preregistration.md`, `results/truth.json`.

| item | value |
|---|---|
| plate | 0.5 m x 0.25 m, all edges simply supported, thin-plate (Kirchhoff) theory |
| material | carbon/epoxy: E1 181 GPa, E2 10.3 GPa, G12 7.17 GPa, density 1600 kg/m3 |
| lay-up | symmetric, ply 0.125 mm, angles 0/±45/90, 6 to 20 plies |
| search space | 1,398,080 stacks, 1,179,122 unique plates |
| limits | worst deflection ≤ 1.06 mm over 20 design loads; first frequency ≥ 90 Hz |
| training set | 2,000 lay-ups x 40 loads; validation 200 x 10 |
| held out | B1: 20 plies; B2: ξ1 ≥ 0.3 lay-ups; H1-H6: load families never trained on |
| seeds | 3 per model (preregistered: 5); the h³ ablation has 1 |
| training hardware | laptop CPU (AMD Ryzen 9 5900HX) and Kaggle Tesla T4; per run in section 7 |
| timing hardware | AMD Ryzen 9 5900HX, 31.4 GB RAM; queries and data generation on 1 thread |

**Model versions**

| name | what it is |
|---|---|
| V0 | plain DeepONet: a network reads load and lay-up, a second network gives the spatial basis |
| V1 | DeepONet made linear in the load, as the physics is |
| V2 | physics-built operator: exact load projection and Ritz basis; the network predicts only a 144 x 144 correction to the compliance matrix |
| V3 | V2 trained on potential energy instead of on solutions |
| V2noh | ablation: V2 without the exact h⁻³ thickness factor |
| FREQ | small network for the first frequency |
| full / hold | *full* trains over all regions; *hold* never sees B1 or B2 lay-ups |

## 4. Results: accuracy

### 4.1 Main results table

Mean ± sample standard deviation over seeds; reference is Ritz P = 12. Source: `all_seeds/summary_fields.csv`, `summary_decisions.csv`, `design_runs.csv`.

| model | A: deflection error, median / 95th (%) | A: peak deflection, median (%) | A: failure index, median (%) | B2 (held-out lay-ups), median (%) | C_H3 (narrow patches), median (%) | C_H6 (fine cosine), median (%) | false-feasible (%) | design regret, plies (λ = 0.25) |
|---|---|---|---|---|---|---|---|---|
| V0 full | 27.4 ± 8 / 98.3 ± 63 | 16.4 ± 3.2 | 28.6 ± 2.8 | 44.1 ± 4.5 | 199 ± 1.8e+02 | 1.1e+04 ± 9.3e+03 | 69 ± 19 | 1.33 |
| V1 full | 0.411 ± 0.047 / 1.84 ± 0.08 | 0.219 ± 0.04 | 4.47 ± 0.39 | 0.657 ± 0.11 | 25 ± 1.6 | 6.86e+03 ± 1.6e+03 | 1.17 ± 0.5 | 0.00 |
| V2 full | 0.0329 ± 0.0026 / 0.149 ± 0.019 | 0.0168 ± 0.0013 | 0.0779 ± 0.007 | 0.0525 ± 0.0054 | 0.4 ± 0.033 | 161 ± 7.8 | 0.167 ± 0 | 0.00 |
| V3 full | 0.0696 ± 0.047 / 0.23 ± 0.16 | 0.0426 ± 0.03 | 0.14 ± 0.1 | 0.1 ± 0.071 | 0.375 ± 0.082 | 89.7 ± 1.5 | 0.278 ± 0.19 | 0.00 |
| V2 hold | 0.032 ± 0.0055 / 0.173 ± 0.042 | 0.0168 ± 0.0023 | 0.0782 ± 0.018 | 1.95 ± 0.51 | 0.401 ± 0.036 | 184 ± 20 | 16.3 ± 0.86 | 0.00 |
| V2noh hold | 0.105 (1 seed) / 0.654 (1 seed) | 0.0588 (1 seed) | 0.192 (1 seed) | 1.45 (1 seed) | 1.34 (1 seed) | 516 (1 seed) | 5.33 (1 seed) | 0.00 |

**Reading it.** V2 and V3 meet the preregistered lines on test A (median ≤ 1%, 95th ≤ 5%). V2 (0.033%) and V3 (0.070%) are not separable: their gap is within the seed spread of V3, and the preregistration asks for two standard deviations over five seeds. The preregistration expected V2 and V3 to pass on A and C and degrade only mildly on B2; on C that is **not** met, because of H6 (section 4.3). The large step is from V0 to V1 (building in linearity) and from V1 to V2 (building in the exact projection). The hold-out operator is the same as the full one on familiar lay-ups and clearly worse on B2 (1.95% against 0.053%), with a false-feasible rate above the 1% line.

### 4.2 Training curves

![Validation loss against epoch for every run (source: runs/*/log.csv).](figures/training_curves.png)

*Validation loss against epoch for every run (source: runs/*/log.csv).*

**What it shows.** V1, V2 and V3 go down steadily. V0 does not: its validation loss jumps by an order of magnitude from epoch to epoch without a downward trend, so early stopping ends it after 58 to 120 epochs. **Why it matters:** V0 did not train with this recipe (no tuning was done), so it is a weak baseline rather than a measure of what a plain DeepONet can reach. **Weakness:** V3's loss is an energy, so it is plotted shifted by 0.5 and its scale cannot be compared with the others.

### 4.3 Error by test set

![Median deflection error per model and test set; whiskers are the seed range (source: all_seeds/metrics_fields.csv).](figures/errors_by_test_set.png)

*Median deflection error per model and test set; whiskers are the seed range (source: all_seeds/metrics_fields.csv).*

**What it shows.** H1, H2 and H5 are about as easy as test A for V1, V2 and V3: the ratio of their median error to the test A error (preregistered M6; flag above 3) is 0.63 to 1.59 over C and D (`report/sentence_checks.csv`). H3 (narrow patches) and H4 (line strips) raise the error of every model: M6 ratio 38 to 61 for V1, 4.0 to 19.2 for V2 and 2.0 to 7.7 for V3, so only V1 is far past the flag of 3 in relative terms; V1's median error is 38 to 140 times V2's (`report/sentence_checks.csv`). H6 breaks everything. **Why it matters:** V2 and V3 generalise across loads because the load enters through an exact projection, not because they learned it. **Weakness:** on H6 the reference itself differs from a P = 20 solution by 9% (C) and 13% (D), so even a perfect operator trained on P = 12 would be inaccurate there (`all_seeds/solver_truncation_floor.csv`). The operator's error is much larger than that floor.

**H3 and H6 in absolute terms** (V2 full, seed 0; `report/absolute_errors.csv`):

| test | median true peak (mm) | median largest error (mm) | worst error (mm) |
|---|---|---|---|
| C_H1 | 3.8684 | 0.0013 | 0.318 |
| C_H2 | 1.2915 | 0.0004 | 0.111 |
| C_H3 | 0.0758 | 0.0003 | 0.034 |
| C_H4 | 0.2132 | 0.0003 | 0.080 |
| C_H5 | 1.6098 | 0.0005 | 0.084 |
| C_H6 | 0.0026 | 0.0035 | 0.512 |
| D_H1 | 6.5240 | 0.0035 | 2.769 |
| D_H2 | 2.2226 | 0.0012 | 1.082 |
| D_H3 | 0.1164 | 0.0007 | 0.176 |
| D_H4 | 0.3761 | 0.0008 | 0.249 |
| D_H5 | 3.1431 | 0.0013 | 0.905 |
| D_H6 | 0.0042 | 0.0101 | 0.830 |

### 4.4 Version comparison

![V0 to V3 on five test sets for deflection, peak deflection and failure index (source: all_seeds/metrics_fields.csv).](figures/version_comparison.png)

*V0 to V3 on five test sets for deflection, peak deflection and failure index (source: all_seeds/metrics_fields.csv).*

**What it shows.** The order V2 and V3 better than V1 better than V0 holds in 14 of 15 cells (3 quantities x 5 test sets); the exception is C_H6 M3_median (V0 / V1 / V2 / V3 = 343.8 / 710.6 / 60.01 / 14.08 %) (`report/sentence_checks.csv`). Failure index is harder than deflection for V1 (4.5% on A, above the 3% line) because it needs second derivatives. **Weakness:** the failure index uses in-plane stresses only.

### 4.5 Predicted against true fields

![V2 full, seed 0, on five held-out cases (source: data/test_*.npz and runs/V2_full_s0).](figures/predicted_vs_true.png)

*V2 full, seed 0, on five held-out cases (source: data/test_*.npz and runs/V2_full_s0).*

**What it shows.** 4 of the 5 cases have a relative L2 error below 0.5% (A 0.111%, C_H3 0.420%, D_H4 0.384%, D_H5 0.026%); the fifth is C_H6 at 187% (`report/sentence_checks.csv`). The H6 row is the failure: the true field is a fine ripple of a few micrometres and the prediction adds a smooth spurious bulge of similar size. **Why it matters:** the learned correction leaks low-order shape into loads it never saw.

### 4.6 Frequency, decisions, linearity

Frequency error of f1 against Ritz P = 12 (`all_seeds/summary_frequency.csv`):

| operator | test | median (%) | max (%) |
|---|---|---|---|
| full | A | 0.056 ± 0.0054 | 0.532 ± 0.049 |
| full | B1 | 0.0395 ± 0.0058 | 0.216 ± 0.018 |
| full | B2 | 0.0836 ± 0.018 | 0.621 ± 0.082 |
| hold | A | 0.0716 ± 0.027 | 0.992 ± 0.36 |
| hold | B1 | 0.0706 ± 0.043 | 0.36 ± 0.1 |
| hold | B2 | 0.503 ± 0.3 | 8.72 ± 5.5 |

The full frequency model meets the lines (median ≤ 0.5%, max ≤ 2%). The hold-out one does not on B2: its worst case is several percent.

Constraint decisions near the limit, 2,000 plates within ±20% (`all_seeds/summary_decisions.csv`), and linearity (`summary_linearity.csv`):

| model | false-feasible (%) | false-infeasible (%) | scaling error | superposition error |
|---|---|---|---|---|
| V0 full | 69 ± 19 | 13 ± 12 | 1.3e+00 | 3.1e-01 |
| V1 full | 1.17 ± 0.5 | 0.286 ± 0.071 | 1.9e-15 | 1.1e-15 |
| V2 full | 0.167 ± 0 | 0.19 ± 0.082 | 2.5e-15 | 1.4e-15 |
| V3 full | 0.278 ± 0.19 | 0.143 ± 0.071 | 2.4e-15 | 1.5e-15 |
| V2 hold | 16.3 ± 0.86 | 0.119 ± 0.082 | 2.4e-15 | 1.6e-15 |
| V2noh hold | 5.33 (1 seed) | 0 (1 seed) | 3.5e-15 | 3.2e-15 |

False-feasible is the dangerous error (a failing plate called safe); the line is 1%. V2 full and V3 pass; V1 is just over the line; V0 is unusable; the hold-out V2 fails because part of the near-limit plates lie in the region it never saw. V1, V2 and V3 are linear to machine precision, V0 is not.

### 4.7 h³ ablation

| test | V2 hold (%) | V2noh hold (%), 1 seed |
|---|---|---|
| A | 0.032 ± 0.0055 | 0.105 |
| B1 | 0.0283 ± 0.0031 | 3.04 |
| B2 | 1.95 ± 0.51 | 1.45 |

Removing the exact thickness factor hurts most when extrapolating to 20 plies (B1: 3.04% against 0.028%). On B2 the two are comparable. With one seed this is an indication, not a measurement of the effect.

### 4.8 Where it breaks

Median deflection error of V2 full, seed 0, against Ritz P = 20 (`all_seeds/breaking_points.csv`):

| ladder | value | error (%) |
|---|---|---|
| patch_sigma_m | 0.12 | 0.0387 |
| patch_sigma_m | 0.06 | 0.0492 |
| patch_sigma_m | 0.03 | 0.189 |
| patch_sigma_m | 0.02 | 0.411 |
| patch_sigma_m | 0.012 | 0.749 |
| patch_sigma_m | 0.008 | 0.893 |
| cosine_mode | 2 | 0.126 |
| cosine_mode | 4 | 0.327 |
| cosine_mode | 6 | 12.6 |
| cosine_mode | 8 | 79.4 |
| cosine_mode | 10 | 67.1 |
| cosine_mode | 12 | 80.8 |
| amplitude_factor | 1 | 0.0578 |
| amplitude_factor | 3 | 0.0578 |
| amplitude_factor | 10 | 0.0578 |
| amplitude_factor | 30 | 0.0578 |
| xi1_from | 0.0 | 0.0281 |
| xi1_from | 0.3 | 0.0361 |
| xi1_from | 0.45 | 0.0412 |
| xi1_from | 0.6 | 0.0565 |
| xi1_from | 0.75 | 0.134 |
| xi1_from | 0.9 | 0.337 |

Narrower patches raise the error gently. Amplitude has no effect (linearity). Cosine modes of 6 and above break it: training loads only contain modes up to 4.

## 5. Design verification

The exhaustive sweep gives the true answer at each load level λ (scale of the 17 random design loads). Source: `report/true_optima.json`.

| λ | lightest plies | mass (kg) | best half-stack, outer first | worst w (mm) | f1 (Hz) |
|---|---|---|---|---|---|
| 0.25 | 14 | 0.350 | 90 90 -45 45 45 45 45 | 1.0005 | 130.1 |
| 0.5 | 16 | 0.400 | 45 90 -45 -45 45 90 -45 -45 | 0.7987 | 138.5 |
| 0.75 | 18 | 0.450 | 90 45 -45 45 -45 -45 45 45 -45 | 0.8414 | 156.2 |
| 1.0 | 20 | 0.500 | 45 90 -45 45 -45 90 -45 -45 90 -45 | 0.8179 | 173.1 |

![Operator-found lay-up against the true lightest one, mean over seeds (source: all_seeds/design_verification.csv, report/true_optima.json).](figures/design_result.png)

*Operator-found lay-up against the true lightest one, mean over seeds (source: all_seeds/design_verification.csv, report/true_optima.json).*

| model | searches with the true ply count | mean Ritz re-checks |
|---|---|---|
| V0 full | 7/12 | 1745 |
| V1 full | 12/12 | 1670 |
| V2 full | 12/12 | 1670 |
| V3 full | 12/12 | 1670 |
| V2 hold | 12/12 | 1670 |
| V2noh hold | 4/4 | 1670 |

**Independent check.** All returned lay-ups were re-solved with a finite-element code, a sine-basis Ritz code and Ritz P = 20 (`all_seeds/design_verification.csv`, 62 rows). 62 of 62 pass the limits under FE. The largest difference in worst deflection from Ritz P = 12 is 0.30% (FE), 1.27% (sine) and 0.28% (P = 20).

**Weakness.** The search re-checks the operator's best 300 plates per ply count with Ritz, so the operator only has to *rank* well enough; success here does not mean its values could be trusted unchecked. At λ = 0.25 the held-out loads never govern the optimum (preregistration), so the higher rungs are the ones that test unfamiliar loads.

[![The search: every lay-up of the sweep in grey, the feasible band in green, the operator's candidates and Ritz re-checks by ply count, and the final pick on the true optimum.](animations/design_search.png)](animations/design_search.gif)

*The search: every lay-up of the sweep in grey, the feasible band in green, the operator's candidates and Ritz re-checks by ply count, and the final pick on the true optimum. [Open the animation](animations/design_search.gif).*

## 5a. Balanced lay-ups

Balanced means the half-stack has as many +45 plies as -45 plies. The exhaustive sweep (`data/truth.npz`) already holds w and f1 for every plate, so the balanced optima are a filter, not a new solve (`balanced/balanced_optima.py`, `balanced/balanced_optima.csv`). Same limits and design loads as section 5.

| λ | balanced: plies | balanced half-stack, outer first | w (mm) | f1 (Hz) | unbalanced half-stack | w (mm) | f1 (Hz) | feasible stacks that are balanced |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 14 | 90 90 45 -45 -45 45 90 | 1.0008 | 130.2 | 90 90 -45 45 45 45 45 | 1.0005 | 130.1 | 221 of 902 |
| 0.5 | 16 | 45 90 -45 -45 45 90 -45 45 | 0.7987 | 138.5 | 45 90 -45 -45 45 90 -45 -45 | 0.7987 | 138.5 | 7,640 of 37,338 |
| 0.75 | 18 | 90 45 -45 45 -45 -45 45 45 -45 | 0.8414 | 156.2 | 90 45 -45 45 -45 -45 45 45 -45 | 0.8414 | 156.2 | 25,772 of 132,026 |
| 1.0 | 20 | 90 45 45 -45 -45 -45 -45 90 45 45 | 0.8179 | 173.3 | 45 90 -45 45 -45 90 -45 -45 90 -45 | 0.8179 | 173.1 | 110,243 of 600,775 |

- λ = 0.25: the lightest balanced lay-up has 14 plies, the same as the unbalanced optimum (14); its worst deflection is 1.0008 mm against 1.0005 mm (+0.029%), f1 130.2 Hz against 130.1 Hz, and 221 of the 902 feasible stacks at that ply count are balanced (`balanced/balanced_optima.csv`).
- λ = 0.5: the lightest balanced lay-up has 16 plies, the same as the unbalanced optimum (16); its worst deflection is 0.7987 mm against 0.7987 mm (+0.003%), f1 138.5 Hz against 138.5 Hz, and 7,640 of the 37,338 feasible stacks at that ply count are balanced (`balanced/balanced_optima.csv`).
- λ = 0.75: the lightest balanced lay-up has 18 plies, the same as the unbalanced optimum (18); its worst deflection is 0.8414 mm against 0.8414 mm (+0.000%), f1 156.2 Hz against 156.2 Hz, and 25,772 of the 132,026 feasible stacks at that ply count are balanced (`balanced/balanced_optima.csv`).
- λ = 1.0: the lightest balanced lay-up has 20 plies, the same as the unbalanced optimum (20); its worst deflection is 0.8179 mm against 0.8179 mm (+0.000%), f1 173.3 Hz against 173.1 Hz, and 110,243 of the 600,775 feasible stacks at that ply count are balanced (`balanced/balanced_optima.csv`).

**Operator search restricted to balanced stacks** (V2 full, seeds 0 to 2; `balanced/design_balanced_runs.csv`, `balanced/design_balanced_verification.csv`). Every returned stack was re-solved with FE 64x32, FE 32x16, sine Ritz and Ritz P = 20.

| λ | true balanced plies | searches finding it | plates scored | Ritz re-checks | feasible under FE | max FE vs Ritz P=12, w (%) | max Ritz P=20 vs P=12, w (%) | returned stack balanced |
|---|---|---|---|---|---|---|---|---|
| 0.25 | 14 | 3/3 | 4546 | 942 | 3/3 | 0.02 | 0.02 | 3/3 |
| 0.5 | 16 | 3/3 | 16598 | 1242 | 3/3 | 0.01 | 0.01 | 3/3 |
| 0.75 | 18 | 3/3 | 60700 | 1542 | 3/3 | 0.01 | 0.01 | 3/3 |
| 1.0 | 20 | 3/3 | 217574 | 1842 | 3/3 | 0.01 | 0.01 | 3/3 |

The returned stacks and per-solver numbers are in `balanced/design_balanced_verification.csv`.

## 6. Break-even

One *plate query* is one lay-up against 20 loads: deflection fields and first frequency (ply stresses left out for all methods). The same 200 test A plates were used for all methods. Source: `timing/timing_per_plate.csv`, `breakeven.csv`, `per_epoch.csv`, `timing.json`.

| method | mode | median time per plate (ms) |
|---|---|---|
| FE | one plate at a time | 438.358 |
| Ritz | one plate at a time | 1.717 |
| V2 operator | one plate at a time | 2.464 |
| V2 operator | batch of 200 | 0.456 |
| Ritz | batch of 200 | 2.238 |

| one-off cost | seconds |
|---|---|
| data generation (train + validation), laptop, 1 thread | 15.4 |
| V2 training, laptop: 19.6 s/epoch x 300 | 5,880 |
| FREQ training, laptop | 30 |
| (V2 training on a T4 instead: 3.8 s/epoch x 300) | 1,140 |

**Queries needed to pay back:**

| training | one-off cost (s) | vs FE, single | vs Ritz, single | vs FE, batched | vs Ritz, batched |
|---|---|---|---|---|---|
| all on laptop | 5,925 | 13,594 | never | 13,531 | 3,324,920 |
| V2 training on a T4 instead | 1,185 | 2,720 | never | 2,707 | 665,176 |

If V2 is trained on a T4 instead, the one-off cost falls about five times and so does every finite break-even count (second row); query times stay those of the laptop.

**Break-even as preregistered, next to the adjusted definition used above** (`timing/breakeven_preregistered.csv`, `timing/breakeven.csv`):

| quantity | preregistered | adjusted (this report) |
|---|---|---|
| C_data | 20.0 s (generation time on file, `generation_times.json`) | 15.4 s (re-timed, 1 thread) |
| C_train | longest of 5 seeds + longest FREQ; only 3 seeds exist: 5880 + 30 s | seed 0: 5880 + 30 s |
| query returns | w, peak ply index, f1 | w and f1 |
| reference | Ritz at P = 6 and P = 12; FE | Ritz P = 12; FE |
| c_ref, c_op | not measured with the ply index; P = 6 not measured | measured (table above) |
| N* | not computable: needs c_op and c_ref with the ply index, and R1 at P = 6; not estimated | 13,594 against FE, never against Ritz (single plate) |

![Cumulative cost against number of queries (source: timing/breakeven.csv).](figures/breakeven.png)

*Cumulative cost against number of queries (source: timing/breakeven.csv).*

**Operator against Ritz, plainly:** one plate at a time it is slower (2.46 ms against 1.72 ms) and never pays back.

**Why.** Ritz on a rectangle is a single 144 x 144 solve. V2 spends its time predicting a 144 x 144 matrix, which costs about as much. Batching shares that work (0.46 ms per plate against 2.24 ms for batched Ritz). Ritz only covers simple geometries, whereas an operator can learn from any solver, so the fair comparison for a complex part is against FE (438 ms per plate here). That case was **not tested**: V2 is itself built on the Ritz basis, so another geometry would need a different trunk and would likely lose some of this accuracy.

**Weaknesses.** FE used a fine 64 x 32 mesh; a coarser mesh would be faster and move the FE break-even up. Training ran on 8 threads, queries on 1. Times are medians on one laptop.

## 7. Training cost per run

Cost = median seconds per epoch x epochs trained (`timing/per_epoch.csv`). Raw wall-clock totals are not used.

| run | machine | epochs | median s/epoch | cost (s) |
|---|---|---|---|---|
| FREQ_full_s0 | laptop CPU | 300 | 0.1 | 30.0 |
| FREQ_full_s1 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_full_s2 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_hold_s0 | laptop CPU | 297 | 0.1 | 29.7 |
| FREQ_hold_s1 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_hold_s2 | Kaggle T4 | 300 | 0.1 | 30.0 |
| V0_full_s0 | Kaggle T4 | 58 | 3.6 | 208.8 |
| V0_full_s1 | Kaggle T4 | 120 | 3.7 | 444.0 |
| V0_full_s2 | Kaggle T4 | 100 | 3.7 | 370.0 |
| V1_full_s0 | Kaggle T4 | 300 | 3.3 | 990.0 |
| V1_full_s1 | Kaggle T4 | 300 | 3.9 | 1170.0 |
| V1_full_s2 | Kaggle T4 | 300 | 3.7 | 1110.0 |
| V2_full_s0 | laptop CPU | 300 | 19.6 | 5880.0 |
| V2_full_s1 | Kaggle T4 | 300 | 3.8 | 1140.0 |
| V2_full_s2 | Kaggle T4 | 300 | 3.8 | 1140.0 |
| V2_hold_s0 | laptop CPU | 300 | 19.15 | 5745.0 |
| V2_hold_s1 | Kaggle T4 | 300 | 3.8 | 1140.0 |
| V2_hold_s2 | Kaggle T4 | 300 | 3.8 | 1140.0 |
| V2noh_hold_s0 | Kaggle T4 | 300 | 4.0 | 1200.0 |
| V3_full_s0 | Kaggle T4 | 147 | 3.4 | 499.8 |
| V3_full_s1 | Kaggle T4 | 300 | 3.3 | 990.0 |
| V3_full_s2 | Kaggle T4 | 300 | 3.4 | 1020.0 |

## 8. Does the 90 Hz floor rule out any lay-up?

Many lay-ups are below 90 Hz on their own (for example 2,362 of the 16,384 14-ply stacks), but **the number that meet the deflection limit and fail only the frequency floor is 0**, over all ply counts and load levels (`report/floor_check.csv`). The design problem is a deflection problem.

## 9. Watching it work

[![Pressure load, network activations, predicted correction matrix, operator and true deflection, ply failure index, and the stack being improved one ply angle at a time at 14 plies.](animations/neural_operator_at_work.png)](animations/neural_operator_at_work.gif)

*Pressure load, network activations, predicted correction matrix, operator and true deflection, ply failure index, and the stack being improved one ply angle at a time at 14 plies. [Open the animation](animations/neural_operator_at_work.gif).*

[![Six held-out lay-ups with held-out load patterns: true field, prediction, error and solve times.](animations/operator_vs_solver.png)](animations/operator_vs_solver.gif)

*Six held-out lay-ups with held-out load patterns: true field, prediction, error and solve times. [Open the animation](animations/operator_vs_solver.gif).*

[![Deflection as plies are added, for three stacking patterns, truth beside prediction.](animations/layup_morph.png)](animations/layup_morph.gif)

*Deflection as plies are added, for three stacking patterns, truth beside prediction. [Open the animation](animations/layup_morph.gif).*

[![explorer](figures/explorer_still.png)](explorer.html)

*Interactive [explorer](explorer.html): choose a lay-up and a test load. It runs the V2 weights and a Ritz solver directly in the browser (no ONNX, no precomputed grid).*

## 10. Limitations and honest caveats

- **Mixed hardware:** four seed-0 runs were trained on the laptop CPU, the rest on Kaggle T4s.
- **V0 stopped early** (58 to 120 epochs), as did V3 seed 0 (147). V0 results describe this training recipe, not the architecture's limit.
- **Three seeds, not the preregistered five;** the h³ ablation has one.
- **Break-even was redefined after seeing results:** per-epoch training cost from seed 0 instead of the longest of five seeds, a query without the ply index, and an added T4 row. See `results/exploratory.md`.
- **Physics:** thin-plate linear theory, in-plane stresses, one plate, one material, one boundary condition. w/h (worst deflection over thickness) is 0.33 to 0.58 over all 128 rows of `report/wh_ratios.csv`; 33 of them exceed 0.5, so part of the design space is in the range where geometric nonlinearity begins to matter.
- **Loads finer than the 32 x 16 cell grid are not seen.**
- **V2/V3 load generalisation is by construction**, not learned.

## 11. Next steps

1. Fix the fine-wavelength failure: add cosine modes up to 8 to training, or zero the correction for high modes, and re-test H6 (with a P = 20 reference).
2. Test the claim that matters for the operator: a geometry Ritz cannot handle (cut-out, stiffener), trained from FE.
3. Finish seeds 3 and 4 and repeat the h³ ablation.
4. Add geometric nonlinearity, where classical solves become expensive.
