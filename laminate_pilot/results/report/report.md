# Neural operator for lightest-laminate design: pilot report (version 2, five seeds)

*Version 1 (three seeds) is kept as `report_v1_3seeds.html`. In this version the main tables use five seeds; animations, explorer and video are from the first three seeds' seed-0 models.*

## 1. Summary of findings

- **The design question is answered on this plate.** The lightest feasible lay-up is 14 plies at the primary load level, rising to 20 plies at full load. Every model except V0 and V0 tuned found the true ply count in 100 of 100 searches, and in 96 of 100 returned a lay-up with the same worst deflection as the true best one. (`all_seeds_5/design_runs.csv`, `design_verification.csv`)
- **The best operator (V2) is very accurate on familiar kinds of load.** On unseen lay-ups its median deflection error is 0.033% (V1 0.38%, V0 26%). (`all_seeds_5/summary_fields.csv`)
- **All models fail on fine-wavelength loads (H6).** Median relative error is 164% for V2. The true deflection there is tiny (median peak 0.0026 mm), so the typical absolute error is 0.0039 mm, but the worst case reaches 1.08 mm, above the 1.06 mm deflection limit. (`report/v2/absolute_errors_5seeds.csv`)
- **Do not trust it on a lay-up region it never saw.** The hold-out V2 calls 17% of failing near-limit plates safe; the full V2 does so for 0.20%. (`all_seeds_5/summary_decisions.csv`)
- **On this rectangular plate the operator does not beat Ritz one plate at a time** (2.55 ms against 1.21 ms), because Ritz only covers simple geometries and is extremely cheap there, while the operator's advantage would be that it can learn from any solver (not tested here).
- **It does pay back against FE**, after 16,346 plate queries, and against Ritz only if queries are batched, after 3,754,279. One design search at the primary load level used 20,912 plate queries. (`timing/retimed/breakeven.csv`, `all_seeds_5/design_runs.csv`)
- **Five seeds** are used throughout (preregistered number). V0 tuned (lr 1e-4 cosine to 1e-5) reaches 9.9% median error on A against 26.5% untuned, still far behind V1 (0.38%). (`all_seeds_5/summary_fields.csv`, `all_seeds_5/tune_choice.json`)
- **A residual or ensemble flag can catch most wrong "safe" calls of the hold-out model,** at the price of flagging many correct ones (section 5b). (`uncertainty/flags_summary.csv`)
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
| seeds | 5 per model, as preregistered (seeds 0-2 from the first run, 3-4 added on Kaggle); the h³ ablation (V2noh hold) has 5; V0 tuned: seed 0 is the tuning run itself, seeds 1-4 retrained with the chosen setting |
| training hardware | laptop CPU (AMD Ryzen 9 5900HX) and Kaggle Tesla T4; per run in section 7 |
| timing hardware | AMD Ryzen 9 5900HX, 31.4 GB RAM; queries and data generation on 1 thread |

**Model versions**

| name | what it is |
|---|---|
| V0 | plain DeepONet: a network reads load and lay-up, a second network gives the spatial basis |
| V0t ("V0 tuned") | V0 with the learning-rate setting chosen by validation loss on seed 0 (lr 1e-4 cosine to 1e-5); see section 4.9 |
| V1 | DeepONet made linear in the load, as the physics is |
| V2 | physics-built operator: exact load projection and Ritz basis; the network predicts only a 144 x 144 correction to the compliance matrix |
| V3 | V2 trained on potential energy instead of on solutions |
| V2noh | ablation: V2 without the exact h⁻³ thickness factor |
| FREQ | small network for the first frequency |
| full / hold | *full* trains over all regions; *hold* never sees B1 or B2 lay-ups |

## 4. Results: accuracy

### 4.1 Main results table

Mean ± sample standard deviation over seeds; reference is Ritz P = 12. Source: `all_seeds_5/summary_fields.csv`, `summary_decisions.csv`, `design_runs.csv`.

| model | A: deflection error, median / 95th (%) | A: peak deflection, median (%) | A: failure index, median (%) | B2 (held-out lay-ups), median (%) | C_H3 (narrow patches), median (%) | C_H6 (fine cosine), median (%) | false-feasible (%) | design regret, plies (λ = 0.25) |
|---|---|---|---|---|---|---|---|---|
| V0 full | 26.5 ± 6.1 / 89.9 ± 47 | 16.3 ± 2.7 | 28.2 ± 2.3 | 43.3 ± 3.9 | 168 ± 1.4e+02 | 1.07e+04 ± 7.3e+03 | 62.7 ± 16 | 2.00 |
| V0t full | 9.92 ± 4 / 25.9 ± 7.7 | 6.77 ± 2.4 | 19.3 ± 2.2 | 19.9 ± 12 | 134 ± 19 | 3.66e+04 ± 1e+04 | 59.3 ± 19 | 0.80 |
| V1 full | 0.377 ± 0.061 / 1.75 ± 0.15 | 0.192 ± 0.048 | 4.23 ± 0.45 | 0.571 ± 0.14 | 25 ± 1.4 | 6.9e+03 ± 1.4e+03 | 0.867 ± 0.55 | 0.00 |
| V2 full | 0.0329 ± 0.002 / 0.147 ± 0.015 | 0.0171 ± 0.001 | 0.0787 ± 0.0072 | 0.0542 ± 0.0057 | 0.402 ± 0.027 | 164 ± 11 | 0.2 ± 0.075 | 0.00 |
| V3 full | 0.0573 ± 0.037 / 0.19 ± 0.13 | 0.0347 ± 0.024 | 0.113 ± 0.081 | 0.0827 ± 0.056 | 0.347 ± 0.07 | 86.2 ± 5 | 0.233 ± 0.15 | 0.00 |
| V2 hold | 0.0292 ± 0.0058 / 0.158 ± 0.04 | 0.0156 ± 0.0024 | 0.0716 ± 0.016 | 1.93 ± 0.37 | 0.384 ± 0.036 | 168 ± 28 | 16.8 ± 0.91 | 0.00 |
| V2noh hold | 0.105 ± 0.0046 / 0.606 ± 0.054 | 0.061 ± 0.003 | 0.203 ± 0.013 | 1.25 ± 0.15 | 1.41 ± 0.051 | 525 ± 30 | 5.67 ± 1.1 | 0.00 |

**Reading it.** On test A, V2 has median 0.033% and 95th percentile 0.15%; V3 has 0.057% and 0.19% (preregistered lines: median ≤ 1%, 95th ≤ 5%). The gap between V2 and V3 is 0.024 points; the larger of their standard deviations over 5 seeds is 0.037, so the gap is less than two standard deviations (the preregistered separation criterion). The preregistration expected V2 and V3 to pass on A and C and degrade only mildly on B2; on C that is **not** met, because of H6 (section 4.3). The large step is from V0 to V1 (building in linearity) and from V1 to V2 (building in the exact projection); the tuned V0 (V0t) is compared with the untuned V0 in section 4.9. The hold-out operator is about the same as the full one on familiar lay-ups (A: 0.029% against 0.033%) and clearly worse on B2 (1.93% against 0.054%); its false-feasible rate is 16.8% against the 1% line.

### 4.2 Training curves

![Validation loss against epoch for every run (source: runs/*/log.csv).](figures_5seeds/training_curves.png)

*Validation loss against epoch for every run (source: runs/*/log.csv).*

**What it shows.** V1, V2 and V3 go down steadily. Untuned V0 does not (this was seen in the first three seeds; see the V0 panel). The V0t panel shows the tuned V0 (seed 0 is the tuning run). **Why it matters:** untuned V0 did not train with the shared recipe, and section 4.9 shows how far a one-parameter tuning gets it, so V0 is a baseline for that recipe, not a measure of what a plain DeepONet can reach. **Weakness:** V3's loss is an energy, so it is plotted shifted by 0.5 and its scale cannot be compared with the others.

### 4.3 Error by test set

![Median deflection error per model and test set; whiskers are the seed range (source: all_seeds_5/metrics_fields.csv).](figures_5seeds/errors_by_test_set.png)

*Median deflection error per model and test set; whiskers are the seed range (source: all_seeds_5/metrics_fields.csv).*

**What it shows.** H1, H2 and H5 are about as easy as test A for V1, V2 and V3: the ratio of their median error to the test A error (preregistered M6; flag above 3) is 0.61 to 1.65 over C and D (`report/v2/sentence_checks.csv`). H3 (narrow patches) and H4 (line strips) raise the error of every model: M6 ratio 41 to 66 for V1, 4.1 to 19.3 for V2 and 2.2 to 8.9 for V3, so only V1 is far past the flag of 3 in relative terms; V1's median error is 38 to 139 times V2's (`report/v2/sentence_checks.csv`). H6 breaks everything. **Why it matters:** V2 and V3 generalise across loads because the load enters through an exact projection, not because they learned it. **Weakness:** on H6 the reference itself differs from a P = 20 solution by 9% (C) and 13% (D), so even a perfect operator trained on P = 12 would be inaccurate there (`all_seeds_5/solver_truncation_floor.csv`). The operator's error is much larger than that floor.

**H3 and H6 in absolute terms** (V2 full; median over 5 seeds of each seed's median error, and the worst over 5 seeds; `report/v2/absolute_errors_5seeds.csv`):

| test | median true peak (mm) | median largest error (mm) | worst error (mm) |
|---|---|---|---|
| C_H1 | 3.8684 | 0.0016 | 0.411 |
| C_H2 | 1.2915 | 0.0005 | 0.167 |
| C_H3 | 0.0758 | 0.0003 | 0.045 |
| C_H4 | 0.2132 | 0.0003 | 0.120 |
| C_H5 | 1.6098 | 0.0005 | 0.105 |
| C_H6 | 0.0026 | 0.0039 | 0.657 |
| D_H1 | 6.5240 | 0.0041 | 4.009 |
| D_H2 | 2.2226 | 0.0014 | 1.515 |
| D_H3 | 0.1164 | 0.0008 | 0.214 |
| D_H4 | 0.3761 | 0.0009 | 0.365 |
| D_H5 | 3.1431 | 0.0016 | 1.416 |
| D_H6 | 0.0042 | 0.0101 | 1.077 |

### 4.4 Version comparison

![V0 to V3 on five test sets for deflection, peak deflection and failure index (source: all_seeds_5/metrics_fields.csv).](figures_5seeds/version_comparison.png)

*V0 to V3 on five test sets for deflection, peak deflection and failure index (source: all_seeds_5/metrics_fields.csv).*

**What it shows.** The order V2 and V3 better than V1 better than V0 holds in 14 of 15 cells (3 quantities x 5 test sets); the exception is C_H6 M3_median (V0 / V1 / V2 / V3 = 379.2 / 738.9 / 60.66 / 13.7 %) (`report/v2/sentence_checks.csv`). Failure index is harder than deflection for V1 (4.2% on A, above the 3% line) because it needs second derivatives. **Weakness:** the failure index uses in-plane stresses only.

### 4.5 Predicted against true fields

![V2 full, seed 0, on five held-out cases (source: data/test_*.npz and runs/V2_full_s0).](figures_5seeds/predicted_vs_true.png)

*V2 full, seed 0, on five held-out cases (source: data/test_*.npz and runs/V2_full_s0).*

**What it shows.** 4 of the 5 cases have a relative L2 error below 0.5% (A 0.111%, C_H3 0.420%, D_H4 0.384%, D_H5 0.026%); the fifth is C_H6 at 187% (`report/v2/sentence_checks.csv`). The H6 row is the failure: the true field is a fine ripple of a few micrometres and the prediction adds a smooth spurious bulge of similar size. **Why it matters:** the learned correction leaks low-order shape into loads it never saw.

### 4.6 Frequency, decisions, linearity

Frequency error of f1 against Ritz P = 12 (`all_seeds_5/summary_frequency.csv`):

| operator | test | median (%) | max (%) |
|---|---|---|---|
| full | A | 0.0554 ± 0.0051 | 0.513 ± 0.045 |
| full | B1 | 0.0391 ± 0.0091 | 0.191 ± 0.039 |
| full | B2 | 0.0776 ± 0.016 | 0.536 ± 0.13 |
| hold | A | 0.0683 ± 0.02 | 0.883 ± 0.3 |
| hold | B1 | 0.0694 ± 0.033 | 0.368 ± 0.074 |
| hold | B2 | 0.512 ± 0.23 | 8.77 ± 3.9 |

The full frequency model meets the lines (median ≤ 0.5%, max ≤ 2%). The hold-out one does not on B2: its worst case is several percent.

Constraint decisions near the limit, 2,000 plates within ±20% (`all_seeds_5/summary_decisions.csv`), and linearity (`summary_linearity.csv`):

| model | false-feasible (%) | false-infeasible (%) | scaling error | superposition error |
|---|---|---|---|---|
| V0 full | 62.7 ± 16 | 17.7 ± 11 | 1.2e+00 | 4.0e-01 |
| V0t full | 59.3 ± 19 | 3.14 ± 1.9 | 3.9e-01 | 1.0e-01 |
| V1 full | 0.867 ± 0.55 | 0.286 ± 0.071 | 1.8e-15 | 1.0e-15 |
| V2 full | 0.2 ± 0.075 | 0.2 ± 0.06 | 2.6e-15 | 1.5e-15 |
| V3 full | 0.233 ± 0.15 | 0.1 ± 0.081 | 2.4e-15 | 1.6e-15 |
| V2 hold | 16.8 ± 0.91 | 0.114 ± 0.064 | 2.4e-15 | 1.6e-15 |
| V2noh hold | 5.67 ± 1.1 | 0.0714 ± 0.051 | 3.5e-15 | 2.8e-15 |

False-feasible is the dangerous error (a failing plate called safe); the preregistered line is 1%. Means over 5 seeds: V0 full 62.73% (above the line; seed standard deviation 16.17), V0t full 59.33% (above the line; seed standard deviation 18.90), V1 full 0.87% (below the line; seed standard deviation 0.55), V2 full 0.20% (below the line; seed standard deviation 0.07), V3 full 0.23% (below the line; seed standard deviation 0.15), V2 hold 16.77% (above the line; seed standard deviation 0.91); V2noh hold 5.67% (also above the line). Linearity: V1, V2 and V3 are linear to about 1e-15, V0 and V0t are not (scaling error 1.2e+00 and 3.9e-01). The hold-out models' false-feasible rates are high because part of the near-limit plates lie in the region they never saw (`all_seeds_5/summary_decisions.csv`).

### 4.7 h³ ablation

V2 hold against V2noh hold (same hold-out training, no exact thickness factor), mean ± sample standard deviation over 5 seeds, median deflection error (`all_seeds_5/summary_fields.csv`):

| test | V2 hold (%) | V2noh hold (%) | ratio V2noh / V2 |
|---|---|---|---|
| A | 0.0292 ± 0.0058 | 0.105 ± 0.0046 | 3.61 |
| B1 | 0.0261 ± 0.0044 | 1.84 ± 0.79 | 70.49 |
| B2 | 1.93 ± 0.37 | 1.25 ± 0.15 | 0.65 |

Without the exact thickness factor the median error on B1 (20 plies, never seen) is 1.84% against 0.026% (V2noh seed standard deviation 0.79); on B2 it is 1.25% against 1.93% (V2noh standard deviation 0.15). Five seeds per arm.

### 4.8 Where it breaks

Median deflection error of V2 full, seed 0, against Ritz P = 20 (`all_seeds_5/breaking_points.csv`):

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

### 4.9 V0 tuning

V0 was tuned by training four settings on seed 0 (learning rate 1e-4 or 3e-4, each with cosine decay or constant) and choosing the lowest best validation loss only (`all_seeds_5/tune_choice.json`). Seeds 1 to 4 were then trained with the chosen setting. Nothing else was changed.

| setting | description | best validation loss | chosen |
|---|---|---|---|
| a | lr 1e-4 cosine to 1e-5 | 0.1992 | yes |
| b | lr 1e-4 constant | 0.3324 |  |
| c | lr 3e-4 cosine to 1e-5 | 0.3885 |  |
| d | lr 3e-4 constant | 0.4295 |  |

| test | V0 untuned (%) | V0t tuned (%) |
|---|---|---|
| A | 26.5 ± 6.1 | 9.92 ± 4 |
| B1 | 24.2 ± 6.4 | 7.58 ± 3.6 |
| B2 | 43.3 ± 3.9 | 19.9 ± 12 |
| C_H3 | 168 ± 1.4e+02 | 134 ± 19 |
| C_H6 | 1.07e+04 ± 7.3e+03 | 3.66e+04 ± 1e+04 |

Median deflection error on test A: V0 26.5% (untuned), V0t 9.9%, V1 0.38%, V2 0.033%. Source: `all_seeds_5/summary_fields.csv`. The V0t seed-0 run is the one that was used to choose, so its validation loss is optimistic; its test numbers are not used for the choice.

## 5. Design verification

The exhaustive sweep gives the true answer at each load level λ (scale of the 17 random design loads). Source: `report/figures_5seeds/true_optima_recomputed.json`.

| λ | lightest plies | mass (kg) | best half-stack, outer first | worst w (mm) | f1 (Hz) |
|---|---|---|---|---|---|
| 0.25 | 14 | 0.350 | 90 90 -45 45 45 45 45 | 1.0005 | 130.1 |
| 0.5 | 16 | 0.400 | 45 90 -45 -45 45 90 -45 -45 | 0.7987 | 138.5 |
| 0.75 | 18 | 0.450 | 90 45 -45 45 -45 -45 45 45 -45 | 0.8414 | 156.2 |
| 1.0 | 20 | 0.500 | 45 90 -45 45 -45 90 -45 -45 90 -45 | 0.8179 | 173.1 |

![Operator-found lay-up against the true lightest one, mean over seeds (source: all_seeds_5/design_verification.csv, report/figures_5seeds/true_optima_recomputed.json).](figures_5seeds/design_result.png)

*Operator-found lay-up against the true lightest one, mean over seeds (source: all_seeds_5/design_verification.csv, report/figures_5seeds/true_optima_recomputed.json).*

| model | searches with the true ply count | mean Ritz re-checks |
|---|---|---|
| V0 full | 12/20 | 1775 |
| V0t full | 17/20 | 1715 |
| V1 full | 20/20 | 1670 |
| V2 full | 20/20 | 1670 |
| V3 full | 20/20 | 1670 |
| V2 hold | 20/20 | 1670 |
| V2noh hold | 20/20 | 1670 |

**Independent check.** All returned lay-ups were re-solved with a finite-element code, a sine-basis Ritz code and Ritz P = 20 (`all_seeds_5/design_verification.csv`, 137 rows). 137 of 137 pass the limits under FE. The largest difference in worst deflection from Ritz P = 12 is 0.30% (FE), 1.27% (sine) and 0.28% (P = 20).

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

## 5b. Knowing when it is wrong

Analysis only; no model was trained. The 2,000 near-limit plates of section 4.6 (reference margin within ±20%, λ = 0.25) were passed through the 5 seeds of V2 full and of V2 hold (`uncertainty/flags.py`, `uncertainty/flags_summary.csv`). A *wrong safe call* is a plate the ensemble (mean over seeds) calls feasible while Ritz P = 12 says it fails. **Rule A:** flag when mean + 2 standard deviations over seeds of the predicted worst deflection exceeds 1.06 mm while the mean does not. **Rule B:** flag when the relative residual of the operator's coefficients in the Ritz equations, largest over the 20 design loads and averaged over seeds, is above the 95th percentile of the same quantity on the 500 test A plates.

| model | rule | wrong safe calls | caught | caught (%) | correct passes flagged needlessly | needless (%) | all flagged |
|---|---|---|---|---|---|---|---|
| V2 full | A ensemble | 1 | 1 | 100.0 | 3 | 0.2 | 4 |
| V2 full | B physics residual | 1 | 1 | 100.0 | 73 | 5.2 | 74 |
| V2 full | A or B | 1 | 1 | 100.0 | 76 | 5.4 | 77 |
| V2 hold | A ensemble | 103 | 31 | 30.1 | 2 | 0.1 | 33 |
| V2 hold | B physics residual | 103 | 93 | 90.3 | 375 | 26.8 | 468 |
| V2 hold | A or B | 103 | 100 | 97.1 | 377 | 26.9 | 477 |

**What it shows.** For the hold-out V2, rule A alone catches 31 of 103 wrong safe calls (30%) and flags 2 correct passes; rule B catches 93 (90%) but flags 375 correct passes (27%); together they catch 100 (97%). For the full V2 there is 1 wrong safe call in 2,000 and both rules catch it. **Why it matters:** a residual check needs no reference solve, only the stiffness matrix, so it can run on a new design before anyone trusts it. **Weakness:** the residual threshold is the 95th percentile on test A by construction, so rule B flags about 5% of ordinary plates and many more outside the training region (27% of correct passes for the hold-out); the 95th-percentile threshold is itself a relative residual of 1.61 (V2 full) and 1.48 (V2 hold), so the residual works as a flag, not as a calibrated error estimate. Rule A needs five trained models.

## 6. Break-even

One *plate query* is one lay-up against 20 loads: deflection fields and first frequency (ply stresses left out for all methods). The same 200 test A plates were used for all methods. Source: `timing/retimed/timing_per_plate.csv`, `timing/retimed/breakeven.csv`, `timing/per_epoch_5seeds.csv`, `timing/retimed/timing.json` (re-timed in this goal by `timing/timing_5seeds.py`).

| method | mode | median time per plate (ms) |
|---|---|---|
| FE | one plate at a time | 364.789 |
| Ritz | one plate at a time | 1.205 |
| V2 operator | one plate at a time | 2.549 |
| V2 operator | batch of 200 | 0.424 |
| Ritz | batch of 200 | 2.001 |

| one-off cost | seconds |
|---|---|
| data generation (train + validation), laptop, 1 thread | 11.3 |
| V2 training, laptop: 19.6 s/epoch x 300 | 5,880 |
| FREQ training, laptop | 30 |
| (V2 training on a T4 instead: 3.8 s/epoch x 300) | 1,140 |

**Queries needed to pay back:**

| training | one-off cost (s) | vs FE, single | vs Ritz, single | vs FE, batched | vs Ritz, batched |
|---|---|---|---|---|---|
| all on laptop | 5,921 | 16,346 | never | 16,251 | 3,754,279 |
| V2 training on a T4 instead | 1,181 | 3,261 | never | 3,242 | 748,954 |

If V2 is trained on a T4 instead, the one-off cost falls 5.0 times and so does every finite break-even count (second row); query times stay those of the laptop.

**Break-even as preregistered, next to the adjusted definition used above** (`timing/breakeven_preregistered_5seeds.csv`, `timing/retimed/breakeven.csv`):

| quantity | preregistered | adjusted (this report) |
|---|---|---|
| C_data | 20.0 s (generation time recorded when the data were built, `data/generation_times.json`; cannot be re-measured without rebuilding) | 11.3 s (re-timed, 1 thread) |
| C_train | longest of the 5 V2 full seeds + longest FREQ: 5880 + 30 s (machines differ between seeds, section 7) | seed 0: 5880 + 30 s |
| query returns | w, peak ply index, f1 | w and f1 |
| reference | Ritz at P = 6 and P = 12; FE | Ritz P = 12; FE |
| c_ref, c_op | not measured with the ply index; P = 6 not measured | measured (table above) |
| N* | not computable: needs c_op and c_ref with the ply index, and R1 at P = 6; not estimated | 16,346 against FE, never against Ritz (single plate) |

![Cumulative cost against number of queries (source: timing/retimed/breakeven.csv).](figures_5seeds/breakeven.png)

*Cumulative cost against number of queries (source: timing/retimed/breakeven.csv).*

**Operator against Ritz, plainly:** one plate at a time it is slower (2.55 ms against 1.21 ms) and never pays back.

**Why.** Ritz on a rectangle is a single 144 x 144 solve. V2 spends its time predicting a 144 x 144 matrix, which costs about as much. Batching shares that work (0.42 ms per plate against 2.00 ms for batched Ritz). Ritz only covers simple geometries, whereas an operator can learn from any solver, so the fair comparison for a complex part is against FE (365 ms per plate here). That case was **not tested**: V2 is itself built on the Ritz basis, so another geometry would need a different trunk and would likely lose some of this accuracy.

**Weaknesses.** FE used a fine 64 x 32 mesh; a coarser mesh would be faster and move the FE break-even up. Training ran on 8 threads, queries on 1. Times are medians on one laptop.

## 7. Training cost per run

Cost = median seconds per epoch x epochs trained (`timing/per_epoch_5seeds.csv`). Raw wall-clock totals are not used.

| run | machine | epochs | median s/epoch | cost (s) |
|---|---|---|---|---|
| FREQ_full_s0 | laptop CPU | 300 | 0.1 | 30.0 |
| FREQ_full_s1 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_full_s2 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_full_s3 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_full_s4 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_hold_s0 | laptop CPU | 297 | 0.1 | 29.7 |
| FREQ_hold_s1 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_hold_s2 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_hold_s3 | Kaggle T4 | 300 | 0.1 | 30.0 |
| FREQ_hold_s4 | Kaggle T4 | 300 | 0.1 | 30.0 |
| V0_full_s0 | Kaggle T4 | 58 | 3.6 | 208.8 |
| V0_full_s1 | Kaggle T4 | 120 | 3.7 | 444.0 |
| V0_full_s2 | Kaggle T4 | 100 | 3.7 | 370.0 |
| V0_full_s3 | Kaggle T4 | 94 | 3.6 | 338.4 |
| V0_full_s4 | Kaggle T4 | 71 | 3.8 | 269.8 |
| V0tune_a | Kaggle T4 | 300 | 3.4 | 1020.0 |
| V0tune_b | Kaggle T4 | 129 | 3.6 | 464.4 |
| V0tune_c | Kaggle T4 | 64 | 3.3 | 211.2 |
| V0tune_d | Kaggle T4 | 58 | 3.7 | 214.6 |
| V0tuned_s1 | Kaggle T4 | 300 | 3.6 | 1080.0 |
| V0tuned_s2 | Kaggle T4 | 300 | 3.6 | 1080.0 |
| V0tuned_s3 | Kaggle T4 | 300 | 3.4 | 1020.0 |
| V0tuned_s4 | Kaggle T4 | 94 | 3.6 | 338.4 |
| V1_full_s0 | Kaggle T4 | 300 | 3.3 | 990.0 |
| V1_full_s1 | Kaggle T4 | 300 | 3.9 | 1170.0 |
| V1_full_s2 | Kaggle T4 | 300 | 3.7 | 1110.0 |
| V1_full_s3 | Kaggle T4 | 300 | 3.9 | 1170.0 |
| V1_full_s4 | Kaggle T4 | 300 | 3.7 | 1110.0 |
| V2_full_s0 | laptop CPU | 300 | 19.6 | 5880.0 |
| V2_full_s1 | Kaggle T4 | 300 | 3.8 | 1140.0 |
| V2_full_s2 | Kaggle T4 | 300 | 3.8 | 1140.0 |
| V2_full_s3 | Kaggle T4 | 300 | 3.9 | 1170.0 |
| V2_full_s4 | Kaggle T4 | 300 | 3.7 | 1110.0 |
| V2_hold_s0 | laptop CPU | 300 | 19.15 | 5745.0 |
| V2_hold_s1 | Kaggle T4 | 300 | 3.8 | 1140.0 |
| V2_hold_s2 | Kaggle T4 | 300 | 3.8 | 1140.0 |
| V2_hold_s3 | Kaggle T4 | 300 | 3.9 | 1170.0 |
| V2_hold_s4 | Kaggle T4 | 300 | 3.7 | 1110.0 |
| V2noh_hold_s0 | Kaggle T4 | 300 | 4.0 | 1200.0 |
| V2noh_hold_s1 | Kaggle T4 | 300 | 3.9 | 1170.0 |
| V2noh_hold_s2 | Kaggle T4 | 300 | 3.7 | 1110.0 |
| V2noh_hold_s3 | Kaggle T4 | 300 | 3.9 | 1170.0 |
| V2noh_hold_s4 | Kaggle T4 | 300 | 3.7 | 1110.0 |
| V3_full_s0 | Kaggle T4 | 147 | 3.4 | 499.8 |
| V3_full_s1 | Kaggle T4 | 300 | 3.3 | 990.0 |
| V3_full_s2 | Kaggle T4 | 300 | 3.4 | 1020.0 |
| V3_full_s3 | Kaggle T4 | 300 | 3.4 | 1020.0 |
| V3_full_s4 | Kaggle T4 | 300 | 3.3 | 990.0 |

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

- **Mixed hardware:** the first runs of seed 0 were trained on the laptop CPU, the rest, including seeds 3 and 4 and the V0 tuning, on Kaggle T4s (per run in section 7).
- **Runs that stopped before 300 epochs by early stopping** (from `timing/per_epoch_5seeds.csv`): FREQ: 297 to 297 epochs in 1 runs; V0: 58 to 120 epochs in 5 runs; V0tune: 58 to 129 epochs in 3 runs; V0tuned: 94 to 94 epochs in 1 runs; V3: 147 to 147 epochs in 1 runs.
- **Five seeds as preregistered.** The V0 tuning chose its setting on seed 0, so V0t seed 0 is not an independent draw.
- **Break-even was redefined after seeing results:** per-epoch training cost from seed 0 instead of the longest of five seeds, a query without the ply index, and an added T4 row. The preregistered version cannot be computed because the ply-index query time and Ritz at P = 6 were never measured (section 6). See `results/exploratory.md`.
- **The H6 failure is NOT fixed.** The fine-wavelength loads (cosine modes 6 and above) still break every model; it was not retrained or re-tested here.
- **Cut-out geometry was NOT tested.** All results are for the full rectangle; the claim that matters for a neural operator (a geometry Ritz cannot handle) remains open.
- **Geometric nonlinearity was NOT checked.** Thin-plate linear theory throughout. w/h (worst deflection over thickness) is 0.32 to 0.58 over all 278 rows of `report/v2/wh_ratios.csv`; 65 of them exceed 0.5, so part of the design space is in the range where geometric nonlinearity begins to matter.
- **Physics:** in-plane stresses, one plate, one material, one boundary condition.
- **Loads finer than the 32 x 16 cell grid are not seen.**
- **V2/V3 load generalisation is by construction**, not learned.
- **Animations, the explorer and the video** were made from the first three seeds' seed-0 models; they are unchanged.
- **Phase 2 balanced search** used V2 full seeds 0 to 2 only.

## 11. Next steps

1. Fix the fine-wavelength failure: add cosine modes up to 8 to training, or zero the correction for high modes, and re-test H6 (with a P = 20 reference).
2. Test the claim that matters for the operator: a geometry Ritz cannot handle (cut-out, stiffener), trained from FE.
3. Tune the other baselines the same way (only V0 was tuned) and repeat the h³ ablation with the full training set.
4. Add geometric nonlinearity, where classical solves become expensive.
