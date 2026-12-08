# Preregistration: laminate neural-operator pilot

Written after the exhaustive Ritz sweep (task T4) and before any training. It is not edited after
operator results exist; anything added later goes in `results/exploratory.md`.

## Frozen design problem

- w_lim = **1.06 mm**, f_min = **90 Hz** (provisional 1.0 mm / 90 Hz failed the freeze rule: no
  14-ply stack and 50% of 16-ply stacks were feasible).
- 20 design loads: uniform 1.25 kPa; +5 kPa patch (0.35, 0.08) m, sigma 40 mm; -5 kPa patch
  (0.15, 0.18) m, sigma 50 mm; 17 loads drawn from H1-H6 (3, 3, 3, 3, 3, 2; seed 204), each scaled
  by lambda = 0.25.
- Hold-out region B2: xi1 >= 0.3 (not mirrored; every feasible 14-ply plate has xi1 < -0.49).

## Truth (all 1,398,080 stacks, 1,179,122 unique plates)

- Lightest feasible: **14 plies**; 902 of 16,384 stacks (5.5%) are feasible. 12 plies: none.
- Best margin: [90/90/-45/45/45/45/45]s, worst |w| = 1.0005 mm, f1 = 130.1 Hz, w/h = 0.57
  (**above 0.5, flagged**), first-ply failure index 0.040. FE 64x32, sine-Ritz and Ritz P=20 all
  give 1.0007 mm.
- P = 20 recheck of the 1,742 14-ply plates within 5% of a limit: 12 decisions flip; feasible plates
  856 -> 844; the lightest ply count is unchanged.

### Two things the frozen problem does NOT test (known before training)

1. **At lambda = 0.25 the 17 held-out loads never govern.** The best plate is governed by the named
   -5 kPa patch (1.0005 mm); the largest held-out load gives 0.62 mm. The primary optimum therefore
   says nothing about unfamiliar loads. The ladder rungs do:

   | lambda | lightest plies | governing load of best plate | feasible plates governed by a held-out load |
   |---|---|---|---|
   | 0.25 | 14 | named patch | 0% |
   | 0.50 | 16 | H1 | 67% |
   | 0.75 | 18 | H1 | 100% |
   | 1.00 | 20 | H1 | 100% |

2. **The frequency floor is never active.** On every rung, all plates that meet the deflection limit
   also exceed 90 Hz. The design decision is a deflection decision.

## Pre-registered metrics (theory 8.4, copied)

| Id | Metric | Definition | Pass line |
|---|---|---|---|
| M1 | Field error | Relative L2 error of w over the grid, median and 95th percentile over samples | Test A: median <= 1%, 95th <= 5% for V2, V3; V0 and V1 reported, no pass line |
| M2 | Peak deflection error | Relative error of max abs w | Test A: median <= 1%, 95th <= 3% |
| M3 | Stress error | Relative error of the largest ply maximum-stress index per sample | Test A: median <= 3%, 95th <= 10% |
| M4 | Frequency error | Relative error of f1 against the P = 12 Ritz reference | Median <= 0.5%, max <= 2% |
| M5 | Constraint decisions | False-feasible and false-infeasible rates near the limit (within 20% margin) | False-feasible <= 1% |
| M6 | Extrapolation penalty | Median M1 on B1, B2, C (per family), D divided by median M1 on A | No pass line; ratio above 3 flagged as degraded |
| M7 | Design regret | Operator-found ply count minus true optimum ply count, after FE verification | 0 full success; <= 2 partial; a stack failing FE verification is a failure |
| M8 | Search cost | Wall-clock and Ritz re-checks of the operator search, against exhaustive R1 | Reported |
| M9 | Linearity | Scaling and superposition error | <= 1e-8 for V1, V2, V3 |
| M10 | Seed spread | Standard deviation of M1 and M7 across 5 seeds | Reported; "better than" claims must exceed 2 standard deviations |

## Expected pattern (theory 8.4, written before running)

V2 and V3 pass on A, C, and degrade only mildly on B2; V0 degrades on H1 (magnitude) and H3, H6
(spatial detail); V1 holds H1 and H2 exactly (M9) but degrades on H3 and H6. If the outcome differs,
the results must say so, with the reason, and the prediction is not moved.

## Definitions fixed here

- Pass lines are applied against the P = 12 reference. Every test split is also scored against
  P = 20, and the P = 12 vs P = 20 difference is reported as the solver truncation floor.
- M5: 2,000 plates sampled (seed 11) from those whose reference margin min(1 - w/w_lim,
  f1/f_min - 1) is within +-0.2; lambda = 0.25. False-feasible = P(predicted pass | reference fail).
- M7/M8: for each n from 3, all unique plates are scored on the 20 design loads; the 300 best by
  predicted margin are re-solved at P = 12; the first n with a verified feasible plate is returned,
  with the best-margin plate. D1 = full operator, D2 = hold-out operator. Run at every lambda rung.
- M9 is evaluated with the model cast to float64.
- Breaking-point ladders (seed 0, against P = 20): patch sigma 120 to 8 mm; cosine mode 2 to 12;
  amplitude x1 to x30; xi1 slices from 0.0 to 0.9. No pass lines.
- Break-even: N* = (C_data + C_train)/(c_ref - c_op), else "never". C_data = single-core generation
  time of the training and validation files; C_train = longest of 5 seeds plus longest frequency
  head. A query returns w, peak ply index and f1. R1 is reported at P = 6 and at P = 12. R2 timing
  omits FE stress recovery (which favours R2).
- Training: Adam, lr 1e-3 cosine to 1e-5, batch 256, up to 300 epochs, early stop after 40 epochs
  without improvement, seeds 0-4.

## Deviations from the brief and theory (all decided before training)

1. Half-stacks are listed outer ply first. Neither document states an order; only this one
   reproduces the anchor values.
2. P = 6 vs P = 16 tolerance on w: 0.2% instead of 0.1% (the angle-ply anchor is 0.14% off; random
   stacks reach 1.6% in w and 0.8% in f1). R1 at P = 6 is less accurate than the theory assumes.
3. Monotone convergence is tested on load work f^T c and on f1, not on peak w, which overshoots.
4. Sine-Ritz: 1e-3 for cross-ply only. For angle-ply the error must fall over 20, 30, 40 terms
   (an all-45 stack is 3.4% off at 20 terms).
5. FE simple support sets w and the tangential edge slope to zero. "w = 0, rotations free" leaves w
   non-zero between nodes (0.6% error for an all-45 stack).
6. FE mesh refinement is measured against Ritz P = 20 (P = 12 is itself 0.4% off for all-45).
7. The 17 random design loads: H1-H6 mix at lambda = 0.25 (at full amplitude no stack is feasible
   at 1 mm), plus the preregistered ladder lambda = 0.25, 0.5, 0.75, 1.0.
8. The freeze rule is applied deterministically: keep provisional values if they satisfy it,
   otherwise keep f_min and set w_lim to give 5% feasible stacks at 14 plies.
9. A load is piecewise constant on its 32 x 16 cells, integrated exactly, in every solver. Unstated
   details: the added cosine field is scaled to a peak drawn from the amplitude range; H4 uses the
   covered area fraction of each cell; H5 ramps from zero to the amplitude.
10. Splits are over unique (n, xi) plates. n = 3, 4 are too small for equal shares (split 70/10/20,
    shortfall to larger n). B1 = n = 10 with xi1 < 0.3; B2 = xi1 >= 0.3 with n <= 9; Test C uses 200
    of the Test A plates; Test D uses the B2 plates. The full operator never trains on test plates.
11. H2 (sign flip) has the same distribution as training, since training amplitudes already have
    random sign. It is reported but is not an out-of-distribution test.
12. V1 has no b0 (it would break M9). V0 keeps b0, so V0 does not satisfy the edge condition exactly.
13. V0 and V1 outputs are scaled by a^4 / D_ref(h) with D_ref = U1 h^3/12.
14. V2/V3: Ghat = L^-T (I + MLP) L^-1, L = chol(K0). Same function class, better conditioned.
15. V2/V3 batches hold 8 loads per plate (32 plates per batch of 256).
16. The V3 energy is normalised by f^T c* with c* from the stored reference. This is a solver
    quantity, so V3 is charged the same C_data as the other models.
17. The frequency head is trained on squared relative error, batch 64.
18. Trunk second derivatives are propagated analytically instead of by autograd (same values).
19. The V2 no-h^3 ablation is trained for the hold-out operator only.
20. Datasets store q, c and f1 (and per-ply peak index for test sets); fields are recomputed from c.
21. Demo models for the visualiser (reduced data, `runs_demo/`) are trained after this file is
    committed. They are not pilot results and no choice here may change because of them.
