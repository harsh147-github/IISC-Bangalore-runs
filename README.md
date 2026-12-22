# Neural operator for lightest-laminate design (pilot)

Find the **lightest feasible symmetric lay-up** of a simply supported 0.5 m x 0.25 m carbon/epoxy
plate **under an unfamiliar load distribution**, varying both ply count and stacking sequence, and
measure whether a neural operator earns its place against Ritz and finite-element (FE) solvers.

![neural operator at work](laminate_pilot/results/report/animations/neural_operator_at_work.gif)

*One stack being improved at 14 plies, one ply angle per step: pressure load, network activations,
the predicted 144 x 144 correction matrix, operator and true deflection, ply-stress failure index, and
the optimisation history.*

**Full write-up:** [report.md](laminate_pilot/results/report/report.md)
(or download [report.html](laminate_pilot/results/report/report.html), self-contained).
**Interactive explorer:** download [explorer.html](laminate_pilot/results/report/explorer.html) and open it in a browser.

## Findings in short

| question | answer |
|---|---|
| Lightest feasible lay-up | 14 plies (0.35 kg), `[90/90/-45/45/45/45/45]s`, 1.00 mm, 130 Hz at the primary load level; 16, 18, 20 plies as the unfamiliar loads are scaled up |
| Did the search find it? | True ply count in 52 of 52 searches with V1, V2, V3 and the ablation (V0 missed some) |
| Best operator accuracy, unseen lay-ups | V2: 0.033% median deflection error (V1 0.41%, V0 27%) |
| Where it fails | Fine-wavelength loads (161% median relative error; worst absolute error 0.83 mm), and lay-up regions never trained on (16% false-feasible) |
| Faster than Ritz? | **No**, one plate at a time (2.46 ms against 1.72 ms); slightly, when batched |
| Faster than FE? | Yes; training pays back after about 13,600 plate queries (2,700 if trained on a T4) |
| Does the 90 Hz floor matter? | No lay-up is rejected by frequency alone |

Three seeds per model (the preregistration asks for five). Every number is in
[laminate_pilot/results/](laminate_pilot/results/).

## Video: from a blank network to the lightest plate (2 min 54 s)

[`neural_operator_story.mp4`](laminate_pilot/results/video/neural_operator_story.mp4) (download or open on GitHub) shows, from recorded data:

1. **Training from a random start.** V1 (60 epochs) and V2 (40 epochs) are re-trained on this laptop with the repository's own loss, optimiser and batching. After each snapshot you see the loss falling, the predicted deflection against the truth for held-out plates (centre-lines converge onto the dashed truth), 300 unseen cases moving onto the diagonal, and V2's 144 x 144 correction matrix filling in. These are compressed runs; the published ones use 300 epochs.
2. **Data through the trained network:** load, 144 modal forces, lay-up numbers, the four hidden layers, the correction matrix, coefficients and deflection, for several lay-ups with the same weights.
3. **Inference over everything:** the trained V2 operator scored all 1,179,122 distinct plates (1,398,080 stacks) under the 20 design loads in 227 s on 8 threads, with a live plates/s and stacks/s counter next to what Ritz and FE would take at their measured single-plate speeds. At 14 plies the operator flags 850 plates feasible; Ritz says 856, and the operator wrongly calls none feasible.
4. **Lock and move:** at 14 plies, one ply position at a time, try each of the four angles, keep the best, lock it, move on. This reads the operator's scores of all 16,384 stacks and ends on the stack that Ritz confirms (1.0005 mm, 130.1 Hz). It is a way of reading the ranking; the published search ranks every plate at the chosen ply count and re-solves the best 300.

Rebuild: `python results/video/record_training.py V1 60`, `... V2 40`, `python results/video/sweep_all.py`, `python results/video/make_video.py`, `bash results/video/concat.sh` (needs `pip install imageio imageio-ffmpeg`).

## The problem

- Plate: thin (Kirchhoff) theory, all edges simply supported. Carbon/epoxy, E1 181 GPa, E2 10.3 GPa.
- Lay-up: symmetric, 0.125 mm plies at 0/±45/90, 6 to 20 plies: 1,398,080 stacks, 1,179,122 unique plates.
- Constraints: worst deflection over 20 design loads ≤ 1.06 mm, first frequency ≥ 90 Hz.
- Only the ply count changes mass; the stacking sequence decides whether that ply count is feasible.

Thin symmetric laminates are described by three lamination parameters ξ1, ξ2, ξ3 and the thickness h,
and the bending stiffness scales as h³. So a lay-up enters the operator as `(ξ1, ξ2, ξ3, n/10)` plus h.

Theory: [formulation from scratch](Laminate%20neural-operator%20pilot%20formulation%20from%20scratch.md).
Brief: [CLAUDE_CODE_laminate_pilot.md](CLAUDE_CODE_laminate_pilot.md).
Limits and pass lines fixed in advance: [preregistration](laminate_pilot/results/preregistration.md).
Later changes: [exploratory.md](laminate_pilot/results/exploratory.md).

## The neural operator

The operator maps a whole load field (32 x 16 cells) and a lay-up to the whole deflection field.
Four versions were built, each adding more of the physics:

| version | idea | code |
|---|---|---|
| V0 | plain DeepONet: a branch net reads load and lay-up, a trunk net gives spatial basis functions that vanish on the edges | `DeepONet(linear=False)` |
| V1 | made **linear in the load**: `b = V (g(s) ⊙ U q)`, so scaling and superposition hold exactly | `DeepONet(linear=True)` |
| V2 | **physics-built**: fixed Ritz basis, exact load projection, exact h⁻³; the network predicts only a correction to the compliance matrix | `RitzOperator` |
| V3 | V2 trained on potential energy (no solved examples in the loss) | `RitzOperator.energy` |
| FREQ | `f1 = h · const · (1 + net(ξ))` | `FrequencyHead` |

V2 in one line, with `K0 = L Lᵀ` a constant reference stiffness and `N(s)` the network output:

```
c = (12 / h³) · L⁻ᵀ (I + N(s)) L⁻¹ · B_load · q          w(x, y) = E_w(x, y) · c
```

```mermaid
flowchart LR
  q["load q (512 cells)"] -->|exact projection B_load| f["144 modal forces"]
  s["lay-up ξ1 ξ2 ξ3 n/10"] --> net["MLP 4 x 128, tanh"] --> N["correction N, 144 x 144"]
  f --> c["coefficients c"]
  N --> c
  h["thickness h"] -->|exact 12/h³| c
  c -->|Ritz basis| w["deflection w, curvatures, ply stresses"]
```

Because `N = 0` already gives the reference plate's answer, the network only learns how lay-up changes
the compliance. Load generalisation is therefore **by construction**, not learned. Model code:
[src/models.py](laminate_pilot/src/models.py).

## How it was built, step by step

1. **Solvers first.** Ritz (P = 12 reference, P = 20 check), sine-basis Ritz, Hermite FE and Navier
   solutions, cross-checked by tests ([src/](laminate_pilot/src/), [tests/](laminate_pilot/tests/)).
2. **Exhaustive truth.** Every one of the 1.4 million stacks was swept, so the right answer to the
   design problem is known ([truth.py](laminate_pilot/src/truth.py), `results/truth.json`).
3. **Freeze** the limits and the pass/fail lines before any training.
4. **Data:** 2,000 lay-ups x 40 random loads, labelled by Ritz. Held out: all 20-ply lay-ups (B1),
   the region ξ1 ≥ 0.3 (B2), and six load families never trained on (H1-H6).
5. **Train** V0 to V3, the h³ ablation and the frequency head (laptop CPU and Kaggle T4). The loss is
   relative error of deflection plus 0.3 x curvature (energy for V3).
6. **Evaluate** accuracy, false-feasible decisions, linearity and breaking points
   ([evaluate.py](laminate_pilot/src/evaluate.py)).
7. **Optimise with the operator** and verify the answer with independent solvers
   ([design.py](laminate_pilot/src/design.py)).
8. **Time** everything on one laptop and compute break-even, then figures, animations and report.

## Optimising the stack

For each ply count from 6 upwards: the operator scores **every unique lay-up** under the 20 design loads,
the best 300 are re-solved with Ritz, and the first ply count with a verified feasible plate is the
answer. At the primary load level this takes 20,912 operator plate evaluations and 1,220 Ritz re-checks.

![design search](laminate_pilot/results/report/animations/design_search.gif)

![design result](laminate_pilot/results/report/figures/design_result.png)

## Results

### Accuracy

![errors by test set](laminate_pilot/results/report/figures/errors_by_test_set.png)

![version comparison](laminate_pilot/results/report/figures/version_comparison.png)

![predicted against true](laminate_pilot/results/report/figures/predicted_vs_true.png)

The last row of this figure is the failure case: a fine cosine load whose true deflection is a few
micrometres, where the operator adds a smooth bulge of similar size.

### Operator against solver

![operator vs solver](laminate_pilot/results/report/animations/operator_vs_solver.gif)

![lay-up morph](laminate_pilot/results/report/animations/layup_morph.gif)

### Training

![training curves](laminate_pilot/results/report/figures/training_curves.png)

V0's validation loss never settles and early stopping ends it. It was not tuned, so treat it as a weak
baseline.

### Cost and break-even

![break-even](laminate_pilot/results/report/figures/breakeven.png)

| training | one-off (s) | vs FE, single | vs Ritz, single | vs FE, batched | vs Ritz, batched |
|---|---|---|---|---|---|
| all on laptop | 5,925 | 13,594 | never | 13,531 | 3,324,920 |
| V2 trained on a T4 | 1,185 | 2,720 | never | 2,707 | 665,176 |

Numbers are plate queries (one lay-up under 20 loads). The operator does not beat Ritz one plate at a
time on this rectangle: Ritz is a single small solve here. Ritz only covers simple geometries, while an
operator can learn from any solver; that advantage was **not tested** in this pilot.

## Limitations

Linear thin-plate theory, in-plane stresses only, one plate and material; 3 of 5 seeds; one seed for
the ablation; mixed CPU/GPU training; the optimum has deflection/thickness above 0.5, where geometric
nonlinearity starts to matter.

## Run it

Python 3.11 or later. From the repository root:

```bash
python -m venv .venv
.venv/Scripts/python -m pip install -r laminate_pilot/requirements.txt    # Linux/macOS: .venv/bin/python
cd laminate_pilot
../.venv/Scripts/python -m pytest -q tests
```

The trained weights (`runs/*/best.pt`) and training logs are included. The data set (about 1.2 GB) is
not; rebuild it, then re-run any stage:

```bash
python -m src.truth sweep                  # exhaustive truth, about 10 min on 8 cores
python -m src.data build                   # training, validation and test sets
python -m src.train --variant V2 --op full --seed 0     # one model (or use the shipped weights)
python -m src.evaluate --out results/all_seeds
python -m src.design --out results/all_seeds
python results/all_seeds/summarise.py
python results/timing/per_epoch.py
python results/timing/timing.py
python results/report/make_figures.py
python results/report/h6_absolute.py
python results/report/make_animations.py   # all GIFs, or name one
python results/report/make_explorer.py
python results/report/make_report.py       # also needs: pip install markdown-it-py
```

### Live visualiser

```bash
python viz/server.py            # opens http://127.0.0.1:8765
python viz/record.py            # writes results/animation.mp4 (needs requirements-extra.txt)
```

### SLURM cluster

Set the partition in `scripts/*.slurm` and modules in `scripts/env.sh`, then `bash scripts/setup_env.sh`
and submit `00_data.slurm`, `10_train.slurm` (55 runs, resumable), `20_evaluate.slurm`.
