# Claude Code brief: laminate neural-operator pilot

Companion to the Claude Doc "Laminate neural-operator pilot: formulation from scratch" (theory, equations, reasoning). Read that first; section numbers (§) below refer to it. Your job: implement, test, run, and report. Do NOT change any frozen choice after you have seen operator results.

## 0. Ground rules
- Question: can we find the lightest feasible symmetric lay-up under an unfamiliar load distribution, and does a neural operator earn its place against the best classical solver (break-even query count)?
- Python 3.11+, numpy, scipy, torch, matplotlib, pytest, pyyaml. CPU for data; GPU optional for training. Fixed seeds everywhere (config.yaml).
- Pre-register: before any training, write `results/preregistration.md` (copy §8.4 metrics + pass lines + the expected pattern) and commit it. Never edit it afterwards; add `results/exploratory.md` for anything extra.
- Report failures plainly. "Never breaks even vs R1" is a valid result. No tuning on test sets.
- Do not email or publish anything.

## 1. Layout
```
laminate_pilot/
  config.yaml            # all constants, frozen limits, seeds
  src/
    material.py          # Q, Qbar, ply props, strengths
    laminate.py          # ABD, D, lamination params xi, invariants U1..U5
    ritz.py              # basis, K0..K3 (affine), M, B (load projection), solve, f1, fields, stress
    loads.py             # training family + H1..H6 generators on 32x16 sensor grid
    stacks.py            # stack encoding, sampling, hold-out regions
    navier.py            # exact series (cross-ply)
    fe_hermite.py        # independent bicubic Hermite Kirchhoff FE with full D (adapt knowledge/PIELM Ite1/.../03_new_fem_kirchhoff_plate)
    ritz_sine.py         # independent sine-basis Ritz
    data.py              # dataset build, splits, npz/h5 storage
    models.py            # V0, V1, V2, V3, frequency head
    train.py             # training loop, losses, seeds
    evaluate.py          # metrics M1..M10
    design.py            # exhaustive search, operator-driven search, FE verification
    breakeven.py         # timing and N*
  tests/
  results/               # tables (csv), figures (png), logs, preregistration.md
  REPORT.md
```

## 2. Constants (config.yaml) — frozen
- Plate a=0.5 m (x), b=0.25 m (y), all edges simply supported. Kirchhoff thin plate.
- T300/5208-type: E1=181e9, E2=10.3e9, G12=7.17e9, nu12=0.28, rho=1600, ply t=0.125e-3. Strengths (Pa): Xt=Xc=1500e6, Yt=40e6, Yc=246e6, S=68e6.
- Angles {0, 45, -45, 90}; symmetric half-stack length n=3..10 (6..20 plies); 4^n stacks per n (~1.4M total).
- Ritz: basis phi_i(xi)=(1-xi^2)P_{i-1}(xi), P terms per direction: reference P=12 (data), baseline P=6 (R1), convergence check P=16. Gauss-Legendre P+8 points.
- Sensor grid for loads: 32x16 cell centres. Output grid 33x17.
- Provisional design set (freeze after §8.3 rule): w_lim=1.0 mm, f_min=90 Hz; design loads: uniform 1.25 kPa; Gaussian patch +5 kPa centre (0.35,0.08) m sigma 40 mm; patch -5 kPa centre (0.15,0.18) m sigma 50 mm; plus 17 random held-out-family loads (fixed seed) = 20.

## 3. Tasks (in order; do not skip a gate)

### T1 Mechanics core
Implement material.py, laminate.py, ritz.py per §3.
Formulas: Q from E1,E2,nu12,G12; Qbar = T^-1 Q R T R^-1 (R=diag(1,1,2)); A,B,D sums; D=(1/3)sum Qbar(z_k^3-z_{k-1}^3); xi = sum w_k [cos2th, sin2th, cos4th, sin4th], w_k=4(z_k^3-z_{k-1}^3)/h^3; D11=h^3/12(U1+xi1 U2+xi3 U3), D22=...(U1-xi1 U2+xi3 U3), D12=...(U4-xi3 U3), D66=...(U5-xi3 U3), D16=...(xi2 U2/2+xi4 U3), D26=...(xi2 U2/2-xi4 U3); U1=(3Q11+3Q22+2Q12+4Q66)/8, U2=(Q11-Q22)/2, U3=(Q11+Q22-2Q12-4Q66)/8, U4=(Q11+Q22+6Q12-4Q66)/8, U5=(Q11+Q22-2Q12+4Q66)/8.
Ritz: K=sum_pq D_pq ∫ B_p B_q, B=[-phi_i'' phi_j, -phi_i phi_j'', -2 phi_i' phi_j'], M=∫(phi_i phi_j)(phi_k phi_l), f=B_load q, static K c=f, eigen K c = w^2 rho h M c, f1=w/2pi. Precompute K0..K3 so K(s)=h^3/12(K0+xi1K1+xi2K2+xi3K3). Mind: K scales with h^3 exactly; M with h.
Stress: kappa from basis derivatives; sigma_xy^(k)=Qbar_k kappa z; sigma_12=T_k sigma_xy; max-stress failure index per ply at top and bottom of each ply.
Tests (must pass): Q16=Q26=0 at 0/90; B=0 to 1e-12 for symmetric stacks; affine D equals direct D to 1e-10 for 1000 random stacks; anchors from §2: [0/90]_3s (half=[0,90,0,90,0,90]), uniform 5 kPa: w_max=12.2332 mm, f1=81.8964 Hz and equals Navier to 1e-4; [45,-45,0,90]x3 half (24 plies) uniform 5 kPa: w_max=1.17686 mm, f1=186.212 Hz at P=16; P=6 within 0.1% of P=16 for w and 0.05% for f1; w converges monotonically from below, f1 from above.
Note the plate is thin-plate linear; report w/h for every optimum and flag > 0.5.

### T2 Independent verifiers
navier.py (cross-ply SSSS, uniform load, w and f1). fe_hermite.py: conforming bicubic Hermite (16 DOF) Kirchhoff element with full D matrix, 64x32 mesh and 32x16 for a mesh-halving check, SSSS (w=0 on edges; rotations free). ritz_sine.py: sin(m pi x/a) sin(n pi y/b) basis, 20x20. Tests: cross-ply Navier vs Ritz P=12 within 1e-4 on 50 random stacks; FE vs Ritz within 0.5% on 50 random stacks, error decreasing with mesh refinement; sine-Ritz vs Ritz within 1e-3.

### T3 Loads and stacks
loads.py per §5.3-5.4: training family (1-4 Gaussian patches, centre anywhere, sigma 30-120 mm, amplitude 0.25-5 kPa random sign, 30% with added cosine field up to mode 4x4); held-out H1 (x3 amplitude, up to 15 kPa), H2 (sign flip), H3 (sigma 8-20 mm), H4 (strips 15 mm wide at random angle), H5 (linear ramp, random plan direction), H6 (cosine mode 6-8). stacks.py: uniform sampling stratified over n; hold-out regions: n=10 (B1) and xi1>=0.3 (B2).

### T4 Exhaustive truth for design (gate)
Enumerate all stacks, dedupe on (n, round(xi,10)), compute f1 once per unique key and worst-case |w| over the 20 design loads. Report: unique count, feasible count per n, true optimum (ply count, all optimal stacks, margins), w/h. Apply freeze rule: adjust w_lim and f_min ONCE so that the true optimum has 12-16 plies and 1-10% of stacks at that n are feasible; if optimum xi lies in xi1>=0.3, mirror B2 to xi1<=-0.3. Write frozen values to config.yaml, commit, write preregistration.md. Only now proceed.

### T5 Dataset
Per §5.5 with training n=3..9 outside B2 for the hold-out operator, and all n=3..10 for the full operator. Reference solver P=12, factorise K once per stack and reuse for its loads. Store stack code, xi, h, q (32x16), c (144), w and kappa (grid), f1, per-ply stress index. Time and log: one full R0 solve, one back-substitution, total generation time. float64 storage.

### T6 Models (§6.3)
- Trunk (V0,V1): MLP 2->128x4 (tanh) -> p=64; output w = B(x,y)*sum b_k t_k + b0, B=(1-xi^2)(1-eta^2).
- V0: branch MLP on [q/5kPa (512), xi1,xi2,xi3, n/10] -> p.
- V1: b = V diag(g(s)) U q, U 32x512, V 64x32, g MLP of (xi1..3, n/10); no bias on q path.
- V2: c = (12/h^3) Ghat(s) B_load q with fixed exact B_load (144x512) and Ghat MLP -> 144x144 (input xi1..3, n/10), fixed Ritz trunk, float64. Curvatures exact.
- V3: V2 architecture trained with normalised energy loss Pi(c)=0.5 c^T K c - f^T c divided by |f^T K^-1 f| per sample (no labels).
- Frequency head: MLP (xi1..3, n/10) -> f1 h-scaled (f1 ~ h * g(xi)).
Losses: data: rel L2 of w + 0.3 rel L2 of kappa (V0,V1 kappa via autograd). Adam lr 1e-3 cosine to 1e-5, batch 256, 300 epochs, early stopping on validation, 5 seeds. Ablation: V2 without analytic h^3 factor.
Tests: scaling q->2q and q->-q exact to 1e-10 for V1,V2,V3; superposition to 1e-8; V2 with the true K^-1 plugged in reproduces the reference to 1e-10 (checks plumbing).

### T7 Evaluation (§8.4)
Compute M1-M10 for each model, seed, and split A, B1, B2, C(H1-H6), D. Median and 95th percentile; per-family tables; extrapolation ratios; false-feasible/infeasible rates near the limit. Linearity test on random loads. Save csv + figures: error histograms, w-field examples (reference, prediction, error) for worst and typical cases, H-family bar chart, parity plots of f1.

### T8 Design runs (§4, §8.3)
D1: full operator, search n=3,4,... for each n score all 4^n stacks (deduped) against the 20 design loads, take the best 300 by predicted margin, re-check with R0 Ritz, accept first n with a verified feasible stack. D2: same with the hold-out operator. Verify each returned optimum with fe_hermite on all 20 loads and with ritz_sine. Report M7 regret, M8 cost, w/h, first-ply failure index, and compare with the true optimum from T4.

### T9 Break-even (§8.5)
Time, same hardware, single core CPU and batch-10,000 GPU if available: R0 (naive P=12, rebuild D and integrals), R1 (affine cached P=6, deduped), R2 (FE 64x32), and each operator at per-query and batched cost; C_data and C_train (longest seed). N* = (C_data+C_train)/(c_ref-c_op) or "never". Report separately for per-pair queries and for the design task. State M (queries used in the whole design task) beside N*.

### T10 Report
`REPORT.md` with: setup recap, tables for every metric, figures, deviations from preregistration (list, even if none), honest reading of results (what the operator is and is not shown to do; linearity and sensor-resolution limits), N* table, optimum verification table, limits (thin plate, linear, one plate). Also `results/summary.json` with all headline numbers. Keep REPORT.md self-contained so it can be merged with the theory document.

## 4. Definition of done
All tests green; T4 truth and frozen config committed before training; all five seeds finished for every model; every metric in §8.4 filled or marked with the reason; independent verification table complete; N* reported against R0, R1, R2; REPORT.md written. If a gate fails, stop and write the failure into REPORT.md rather than adjusting thresholds.
