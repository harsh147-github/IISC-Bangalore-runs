# All Runs 3.0 — Fix Order for Claude Code

**Audience:** a fresh Claude Code session with no memory of the debugging conversation that
produced this document. Everything needed to execute is below — file paths, function names,
exact code, exact commands, exact pass/fail numbers. Do not guess at anything this document
doesn't specify; if something genuinely isn't covered, stop and ask rather than improvise.

**Origin:** produced by Claude (Cowork) after (1) auditing the full `All Runs 3.0` folder and
`RUN_LOG.md`/`SYNTHESIS_STATUS_2026-08-24.md`, and (2) three independent deep-dive code reviews
of the three broken PINN tracks (2D-Modal modes 2-5, 2D-Buckling, 3D-Buckling-torsion), each of
which read the actual library code line-by-line rather than relying on the project's own prior
narrative. All three reviews found real, previously-unidentified defects — this is not a repeat
of what's already in `RUN_LOG.md`.

**Location:** everything below operates inside `All Runs 3.0/` (sibling structure:
`01_1D_Beam/`, `02_2D_Tapered_Beam/`, `03_3D_Solid/`, `_shared_reference/`). Do not touch the
older `All Runs/` or `All Runs 2.0/` folders.

---

## 0. Non-negotiable ground rules (apply to every section below)

1. **Never touch, cancel, or resubmit an HPC job without first checking its current status.**
   Section 1 below is a status check, not an action — read before you act.
2. **Do not delete or overwrite any existing checkpoint, log, or results file.** Every fix below
   writes to a NEW file/checkpoint directory (`_v6`, `_v3`/`_cw` variants, etc.) — the old ones
   (`model_checkpoints_v3/`, `results_abaqus_hpc_buckle_classified_detail.csv`, etc.) stay in
   place as the "before" baseline for comparison.
3. **Every fix has an explicit, numeric pass/fail criterion below.** Do not declare a fix
   "successful" on a qualitative impression ("looks better now") — check the actual numbers
   against the stated thresholds and report which gate passed/failed.
4. **Log everything, including failures.** If a fix's numbers don't clear the bar, that's a
   real, reportable result — write it to the corresponding summary JSON/log file honestly, do
   not re-run until it looks better and only report the good run.
5. **Run sections in the stated order.** Section 1 (HPC status) has no dependencies and should
   run first. Sections 2-4 (the three PINN fixes) are independent of each other and independent
   of Section 1 — they can run in parallel if you have the compute for it, but each one
   internally must run its steps in order (fix code → verify mechanism → full rerun → check
   pass/fail). Section 5 (synthesis regeneration) depends on all of Sections 1-4 being complete
   and must run last.

---

## 1. HPC status check — resolve the interrupted job first

The last session's `RUN_LOG.md` ends mid-action: a 3D-buckling HPC geometry (`O1_S3K_tr_0032`,
part of the one-by-one timing campaign) had failed twice with a Lanczos "increase iterations"
eigenvalue error, was manually patched via SSH (`*Buckle` card blocksize 208→308,
max-iterations 10000→50000), succeeded once as job **14446**, got accidentally clobbered by a
re-run of the driver script before results could be pulled, and was resubmitted as job
**14448**. The log ends before 14448's outcome was recorded.

**Step 1.1 — check job 14448's actual status:**
```bash
squeue -u Harsh   # is 14448 still running, finished, or gone from the queue?
```
If it's not in the queue, check the remote job directory directly for `.sta`/`.msg`:
```bash
ssh <cluster-host> "tail -50 /home/Harsh/Simulations/O1_S3K_tr_0032/*.sta"
ssh <cluster-host> "grep -i error /home/Harsh/Simulations/O1_S3K_tr_0032/*.msg"
```
Look for `THE ANALYSIS HAS COMPLETED SUCCESSFULLY` in the `.sta` file with 0 errors in `.msg`.

**Step 1.2 — if 14448 succeeded:** pull results back **immediately**, before running any driver
script again (this is the exact mistake that clobbered job 14446 — the driver
`run_one_by_one_hpc_buckle.py` rebuilds the deck from scratch with default `*Buckle` card
parameters and will silently re-submit over a manually-patched job if run again for this
geometry). Manually `scp` back `.dat`/`.sta`/`.odb` and manually append the parsed row to
`03_3D_Solid/fem_hpc/one_by_one/one_by_one_hpc_buckle_results.csv` — do not let the driver
script touch `O1_S3K_tr_0032` again until that CSV row exists.

**Step 1.3 — if 14448 failed or was lost:** re-apply the same fix (blocksize 308, max-iter
50000) directly to the remote deck via SSH one more time, submit as a fresh job, and this time
pull results back manually the moment `.sta` confirms success — do not touch
`run_one_by_one_hpc_buckle.py` for this specific geometry again.

**Step 1.4 — once this geometry is resolved,** confirm the 3D one-by-one buckling campaign is
genuinely 50/50 complete:
```bash
wc -l "All Runs 3.0/03_3D_Solid/fem_hpc/one_by_one/one_by_one_hpc_buckle_results.csv"
# should be 51 lines (50 geometries + header)
```
This CSV is a hard dependency for Section 5 (timing ledger regeneration) — do not proceed to
Section 5 until it's confirmed complete.

---

## 2. Fix — 2D-Modal PINN, modes 2–5

### 2.0 What's actually wrong (do not skip this — it changes what "success" looks like)

Two **independent** bugs, not one:

1. **Gram-Schmidt normalization instability.** `gram_schmidt_normalize_2d` in
   `parametric_2d_elasticity_pinn_lib.py` divides by a clamped residual norm (floor `1e-30`).
   Because low-frequency content dominates any Tanh network early in training, higher raw modes
   keep drifting toward the span of already-frozen lower modes, pushing the residual norm toward
   that floor — where `d(1/√x)/dx` diverges and float32 noise turns into huge gradients. Evidence:
   mode 2's converged loss (4197) is >100× its theoretical Euler-Bernoulli-scaled target (~39);
   mode 8's loss actually *increases* mid-training (39122→71210) before L-BFGS partially recovers
   it — a smooth, correctly-scaled loss does not spontaneously roughly double.
2. **Unvalidated bending/axial classifier at taper.** The `|Γ_y| > |Γ_x|` participation-factor
   split (`infer_multimode_bending_only`) is only ever checked against an UNTAPERED reference
   (`mini_fem_2d.py`), but the real training/test set tapers down to a 4:1 ratio, where bending
   and axial deformation are geometrically coupled. Evidence: the pipeline often finds only 3-5
   of the expected 5 bending modes per geometry (mean 4.88/5), and mode 5 is valid for only 15/50
   geometries.

Fix #1 must land first and be verified in isolation (Section 2.4, Gate A) before judging whether
fix #2 is also needed — if #1 alone doesn't close the gap, that's expected, not a sign #1 failed;
proceed to validate/fix #2 next.

### 2.1 Library fix — `parametric_2d_elasticity_pinn_lib.py`

**File:** `02_2D_Tapered_Beam/pinn/parametric_2d_elasticity_pinn_lib.py`

Before editing, run `grep -n "def gram_schmidt_normalize_2d" parametric_2d_elasticity_pinn_lib.py`
to confirm the function still starts where expected (originally lines 391-402) — line numbers may
have drifted since this was written; the code block below is the source of truth, not the number.

**CURRENT CODE (verbatim):**
```python
def gram_schmidt_normalize_2d(mf, prev_modes, b_xi, detJ, rho, quad_2d, passes=2):
    """mf: ModeFields (graph-attached, from the network currently training).
    prev_modes: list of already GS'd+normalized, DETACHED ModeFields.
    Returns the GS'd+normalized ModeFields (still attached to mf's graph
    through the un-detached terms)."""
    for _ in range(passes):
        for mf_j in prev_modes:
            c = mass_inner_product_2d(mf.u, mf.v, mf_j.u, mf_j.v, b_xi, detJ, rho, quad_2d).view(-1, 1)
            mf = mf - (c, mf_j)
    norm = torch.sqrt(torch.clamp(
        mass_inner_product_2d(mf.u, mf.v, mf.u, mf.v, b_xi, detJ, rho, quad_2d), min=1e-30))
    return mf / norm
```

**REPLACE WITH:**
```python
def gram_schmidt_normalize_2d(mf, prev_modes, b_xi, detJ, rho, quad_2d, passes=2,
                               clamp_floor=1e-6, return_diag=False):
    """mf: ModeFields (graph-attached, from the network currently training).
    prev_modes: list of already GS'd+normalized, DETACHED ModeFields.
    Returns the GS'd+normalized ModeFields (still attached to mf's graph
    through the un-detached terms).

    STABILITY FIX (2026-08-26 GS-collapse audit): clamp_floor raised from
    1e-30 to 1e-6. The old 1e-30 floor let the post-GS residual's mass-norm
    collapse to numerical noise before the clamp engaged; at that point
    d(1/sqrt(x))/dx diverges and float32 gradients through the subsequent
    division blow up -- this is the confirmed mechanism behind modes 2-5's
    stalled/erratic training loss (retrain_v3_run3.log: mode2 loss plateaus
    at 4197 vs a theoretical Euler-Bernoulli target of ~39; mode8 loss
    nearly doubles epoch 2000->2500). Typical converged per-geometry mass
    norms in this problem are O(1) once earlier modes are normalized, so a
    residual floor of sqrt(1e-6)=1e-3 caps the maximum possible 1/norm
    amplification at ~1000x instead of the old ~1e15x, while still not
    interfering with any genuinely small-but-real residual.

    If return_diag=True, also returns the RAW (pre-clamp) residual mass-norm
    SQUARED (detached, (N,) tensor) so callers can log/monitor how close
    training runs to the clamp floor -- this is the direct observable for
    the collapse hypothesis. Default False preserves the exact old call
    signature/behavior for every existing caller (train_multimode_parametric,
    train_multimode_parametric_v2, infer_multimode_bending_only,
    infer_multimode_one) -- none of those need to change."""
    for _ in range(passes):
        for mf_j in prev_modes:
            c = mass_inner_product_2d(mf.u, mf.v, mf_j.u, mf_j.v, b_xi, detJ, rho, quad_2d).view(-1, 1)
            mf = mf - (c, mf_j)
    raw_norm_sq = mass_inner_product_2d(mf.u, mf.v, mf.u, mf.v, b_xi, detJ, rho, quad_2d)
    norm = torch.sqrt(torch.clamp(raw_norm_sq, min=clamp_floor))
    mf_normalized = mf / norm
    if return_diag:
        return mf_normalized, raw_norm_sq.detach()
    return mf_normalized
```

**Insert this new function immediately after it** (above `rayleigh_quotient_from_fields`):
```python
def overlap_penalty_2d(mf_raw, prev_modes, b_xi, detJ, rho, quad_2d, eps=1e-8):
    """EXPLICIT REPULSION TERM (2026-08-26 GS-collapse fix). Encourages the
    RAW (pre-GS) field to carry energy OUTSIDE the span of prev_modes,
    directly regularizing against the mode-collapse pathway that
    gram_schmidt_normalize_2d's post-hoc division amplifies (see that
    function's docstring). Nothing in the original loss (omega2 of the
    POST-normalization field) gives the optimizer explicit gradient signal
    to avoid the raw field aligning with already-frozen modes -- it only
    finds out via the numerically unstable 1/norm chain. This penalty adds
    that signal directly, on the RAW field, before GS.

    Returns a per-geometry (N,) tensor equal to the sum of squared
    mass-weighted cosine similarities between the raw field and each
    already-frozen (unit-mass-normalized) mode -- 0.0 if fully orthogonal,
    up to len(prev_modes) if fully degenerate (raw field is a linear
    combination purely of previous modes). Scale-invariant to the raw
    field's own magnitude (a true cosine-similarity-squared quantity), so
    it does not compete with or distort the Rayleigh quotient's own natural
    scale invariance."""
    self_e = mass_inner_product_2d(mf_raw.u, mf_raw.v, mf_raw.u, mf_raw.v, b_xi, detJ, rho, quad_2d)
    if not prev_modes:
        return torch.zeros_like(self_e)
    penalty = torch.zeros_like(self_e)
    for mf_j in prev_modes:
        c = mass_inner_product_2d(mf_raw.u, mf_raw.v, mf_j.u, mf_j.v, b_xi, detJ, rho, quad_2d)
        penalty = penalty + (c ** 2) / (self_e + eps)
    return penalty
```

Both edits are backward-compatible: default arguments reproduce the old signature for every
existing caller. The only globally-applied behavior change is the raised clamp floor
(1e-30 → 1e-6), which is desired everywhere it's used.

### 2.2 Classifier validation fix — `mini_fem_2d.py`

**File:** `02_2D_Tapered_Beam/pinn/mini_fem_2d.py`

Append at the end of the file (after `q4_plane_frequencies`, before `if __name__ ==
"__main__":`). This reuses the existing isoparametric Q4 machinery (`_plane_D`,
`_q4_shape_derivs`, `GAUSS_PTS`) — a tapered mesh just needs different node coordinates and a
per-element thickness; the Jacobian/`Bmat` code already handles non-rectangular (trapezoidal)
quads unchanged.

```python
def taper_dim(x, d0, alpha, L):
    """Same linear taper law as parametric_2d_elasticity_pinn_lib.py's
    taper_dim, but parameterized in physical x (not normalized xi)."""
    return d0 * (1.0 + (alpha - 1.0) * x / L)


def q4_tapered_plane_frequencies(E, rho, L, b0, h0, alpha_b=1.0, alpha_h=1.0, nu=0.3,
                                  nx=60, ny=12, plane_strain=False, n_modes=5,
                                  bending_only=True, n_pool=15):
    """TAPERED extension of q4_plane_frequencies (2026-08-26 classifier
    validation gap fix). q4_plane_frequencies only ever validated the
    |Gamma_y|>|Gamma_x| bending/axial classification convention (shared by
    parametric_2d_elasticity_pinn_lib.py::mode_participation_factors) at the
    UNTAPERED limit (alpha_b=alpha_h=1). The actual PINN training/test set
    samples alpha down to 0.25 (ParamRanges.ALPHA_MIN), where taper-induced
    axial/bending geometric coupling can make that binary split genuinely
    ambiguous. Builds the same Q4 cantilever mesh but with a TAPERED height
    profile so the classifier can be checked at a representative tapered
    case (e.g. alpha_h=0.4) instead of only alpha=1.

    Geometry: x in [0,L]; at each x-station the mesh height is centered on
    y=0, producing TRAPEZOIDAL (not rectangular) Q4 elements -- the
    isoparametric shape-function/Jacobian/Bmat code is unchanged and
    handles this correctly automatically.

    Returns ascending bending-classified frequencies (Hz), same convention
    as q4_plane_frequencies(bending_only=True)."""
    D = _plane_D(E, nu, plane_strain)

    xs = np.linspace(0.0, L, nx + 1)
    eta_lines = np.linspace(-0.5, 0.5, ny + 1)
    nnx, nny = nx + 1, ny + 1
    nnodes = nnx * nny

    def node_id(i, j):
        return j * nnx + i

    h_at = taper_dim(xs, h0, alpha_h, L)
    coords = np.zeros((nnodes, 2))
    for j in range(nny):
        for i in range(nnx):
            coords[node_id(i, j)] = [xs[i], h_at[i] * eta_lines[j]]

    ndof = 2 * nnodes
    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))

    for ey in range(ny):
        for ex in range(nx):
            n0 = node_id(ex, ey); n1 = node_id(ex + 1, ey)
            n2 = node_id(ex + 1, ey + 1); n3 = node_id(ex, ey + 1)
            enodes = [n0, n1, n2, n3]
            ex_coords = coords[enodes]
            edofs = []
            for nd in enodes:
                edofs += [2 * nd, 2 * nd + 1]

            x_mid = 0.5 * (xs[ex] + xs[ex + 1])
            b_elem = taper_dim(x_mid, b0, alpha_b, L)

            Ke = np.zeros((8, 8))
            Me = np.zeros((8, 8))
            for gx in GAUSS_PTS:
                for gy in GAUSS_PTS:
                    N, dN_dxi, dN_deta = _q4_shape_derivs(gx, gy)
                    J = np.zeros((2, 2))
                    J[0, 0] = dN_dxi @ ex_coords[:, 0]; J[0, 1] = dN_dxi @ ex_coords[:, 1]
                    J[1, 0] = dN_deta @ ex_coords[:, 0]; J[1, 1] = dN_deta @ ex_coords[:, 1]
                    detJ = np.linalg.det(J)
                    Jinv = np.linalg.inv(J)
                    dN_dxdy = Jinv @ np.vstack([dN_dxi, dN_deta])
                    dN_dx, dN_dy = dN_dxdy[0], dN_dxdy[1]

                    Bmat = np.zeros((3, 8))
                    for a in range(4):
                        Bmat[0, 2 * a] = dN_dx[a]
                        Bmat[1, 2 * a + 1] = dN_dy[a]
                        Bmat[2, 2 * a] = dN_dy[a]
                        Bmat[2, 2 * a + 1] = dN_dx[a]

                    Nmat = np.zeros((2, 8))
                    for a in range(4):
                        Nmat[0, 2 * a] = N[a]
                        Nmat[1, 2 * a + 1] = N[a]

                    w = 1.0
                    Ke += (Bmat.T @ D @ Bmat) * b_elem * detJ * w
                    Me += (Nmat.T @ Nmat) * rho * b_elem * detJ * w

            for a in range(8):
                for c in range(8):
                    K[edofs[a], edofs[c]] += Ke[a, c]
                    M[edofs[a], edofs[c]] += Me[a, c]

    fixed_dofs = []
    for j in range(nny):
        nd = node_id(0, j)
        fixed_dofs += [2 * nd, 2 * nd + 1]
    fixed_dofs = sorted(set(fixed_dofs))
    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]

    Kff = K[np.ix_(free_dofs, free_dofs)]
    Mff = M[np.ix_(free_dofs, free_dofs)]

    if not bending_only:
        eigvals, eigvecs = sla.eigh(Kff, Mff)
        eigvals = np.clip(eigvals, 0, None)
        freqs_hz = np.sqrt(eigvals) / (2 * np.pi)
        return np.sort(freqs_hz)[:n_modes]

    n_pool = max(n_pool, n_modes)
    eigvals, eigvecs = sla.eigh(Kff, Mff, subset_by_index=[0, min(n_pool, len(free_dofs) - 1) - 1])
    eigvals = np.clip(eigvals, 0, None)
    freqs_all = np.sqrt(eigvals) / (2 * np.pi)
    order = np.argsort(freqs_all)

    r_x = np.array([1.0 if d % 2 == 0 else 0.0 for d in free_dofs])
    r_y = np.array([1.0 if d % 2 == 1 else 0.0 for d in free_dofs])
    Mr_x = Mff @ r_x
    Mr_y = Mff @ r_y

    bending_freqs = []
    for i in order:
        phi = eigvecs[:, i]
        gx = phi @ Mr_x
        gy = phi @ Mr_y
        if abs(gy) > abs(gx):
            bending_freqs.append(freqs_all[i])
            if len(bending_freqs) >= n_modes:
                break
    return np.array(bending_freqs)


def debug_participation_factors_tapered(E=210e9, rho=7850.0, L=1.0, b0=0.04, h0=0.04,
                                         alpha_b=1.0, alpha_h=0.4, nx=60, ny=12, n_pool=15):
    """Diagnostic for the classifier validation gap: prints
    (rank, freq_hz, Gamma_x, Gamma_y, |Gamma_y/Gamma_x|) for the first
    n_pool raw eigenmodes of a REPRESENTATIVE TAPERED geometry (default
    alpha_h=0.4, matching the mid-range of ParamRanges.ALPHA_MIN=0.25..1.0)
    so a human can check for near-ties (ratio close to 1) where the binary
    |Gamma_y|>|Gamma_x| classifier is at risk of misclassifying a mode.
    Run this BEFORE trusting infer_multimode_bending_only's output on the
    real (alpha down to 0.25) training/test geometries. A clean validation
    looks like q4_plane_frequencies' untapered case: every mode's ratio is
    either >>1 (bending) or <<1 (axial), never near 1."""
    D = _plane_D(E, 0.3, plane_strain=False)
    xs = np.linspace(0.0, L, nx + 1)
    eta_lines = np.linspace(-0.5, 0.5, ny + 1)
    nnx, nny = nx + 1, ny + 1
    nnodes = nnx * nny

    def node_id(i, j):
        return j * nnx + i

    h_at = taper_dim(xs, h0, alpha_h, L)
    coords = np.zeros((nnodes, 2))
    for j in range(nny):
        for i in range(nnx):
            coords[node_id(i, j)] = [xs[i], h_at[i] * eta_lines[j]]

    ndof = 2 * nnodes
    K = np.zeros((ndof, ndof))
    M = np.zeros((ndof, ndof))
    for ey in range(ny):
        for ex in range(nx):
            n0 = node_id(ex, ey); n1 = node_id(ex + 1, ey)
            n2 = node_id(ex + 1, ey + 1); n3 = node_id(ex, ey + 1)
            enodes = [n0, n1, n2, n3]
            ex_coords = coords[enodes]
            edofs = []
            for nd in enodes:
                edofs += [2 * nd, 2 * nd + 1]
            x_mid = 0.5 * (xs[ex] + xs[ex + 1])
            b_elem = taper_dim(x_mid, b0, alpha_b, L)
            Ke = np.zeros((8, 8)); Me = np.zeros((8, 8))
            for gx in GAUSS_PTS:
                for gy in GAUSS_PTS:
                    N, dN_dxi, dN_deta = _q4_shape_derivs(gx, gy)
                    J = np.zeros((2, 2))
                    J[0, 0] = dN_dxi @ ex_coords[:, 0]; J[0, 1] = dN_dxi @ ex_coords[:, 1]
                    J[1, 0] = dN_deta @ ex_coords[:, 0]; J[1, 1] = dN_deta @ ex_coords[:, 1]
                    detJ = np.linalg.det(J)
                    Jinv = np.linalg.inv(J)
                    dN_dxdy = Jinv @ np.vstack([dN_dxi, dN_deta])
                    dN_dx, dN_dy = dN_dxdy[0], dN_dxdy[1]
                    Bmat = np.zeros((3, 8))
                    for a in range(4):
                        Bmat[0, 2 * a] = dN_dx[a]; Bmat[1, 2 * a + 1] = dN_dy[a]
                        Bmat[2, 2 * a] = dN_dy[a]; Bmat[2, 2 * a + 1] = dN_dx[a]
                    Nmat = np.zeros((2, 8))
                    for a in range(4):
                        Nmat[0, 2 * a] = N[a]; Nmat[1, 2 * a + 1] = N[a]
                    Ke += (Bmat.T @ D @ Bmat) * b_elem * detJ
                    Me += (Nmat.T @ Nmat) * rho * b_elem * detJ
            for a in range(8):
                for c in range(8):
                    K[edofs[a], edofs[c]] += Ke[a, c]
                    M[edofs[a], edofs[c]] += Me[a, c]

    fixed_dofs = sorted({2 * node_id(0, j) for j in range(nny)} | {2 * node_id(0, j) + 1 for j in range(nny)})
    free_dofs = [d for d in range(ndof) if d not in fixed_dofs]
    Kff = K[np.ix_(free_dofs, free_dofs)]
    Mff = M[np.ix_(free_dofs, free_dofs)]
    eigvals, eigvecs = sla.eigh(Kff, Mff, subset_by_index=[0, min(n_pool, len(free_dofs) - 1) - 1])
    eigvals = np.clip(eigvals, 0, None)
    freqs_all = np.sqrt(eigvals) / (2 * np.pi)
    order = np.argsort(freqs_all)
    r_x = np.array([1.0 if d % 2 == 0 else 0.0 for d in free_dofs])
    r_y = np.array([1.0 if d % 2 == 1 else 0.0 for d in free_dofs])
    Mr_x = Mff @ r_x; Mr_y = Mff @ r_y

    print(f"Tapered classifier check: alpha_h={alpha_h}, alpha_b={alpha_b}, L/h0={L/h0:.1f}")
    print(f"{'rank':>4} {'freq_hz':>12} {'Gamma_x':>14} {'Gamma_y':>14} {'|gy/gx|':>10} {'class':>8}")
    for rank, i in enumerate(order):
        phi = eigvecs[:, i]
        gx = phi @ Mr_x; gy = phi @ Mr_y
        ratio = abs(gy) / (abs(gx) + 1e-30)
        cls = "BENDING" if abs(gy) > abs(gx) else "AXIAL"
        flag = "  <-- NEAR TIE" if 0.2 < ratio < 5.0 else ""
        print(f"{rank:>4} {freqs_all[i]:>12.3f} {gx:>14.6e} {gy:>14.6e} {ratio:>10.3f} {cls:>8}{flag}")
```

**Also extend the file's existing `if __name__ == "__main__":` block** to run the new diagnostic:
```python
if __name__ == "__main__":
    # (keep the existing untapered self-check call as-is, then add:)
    print()
    debug_participation_factors_tapered(alpha_h=0.4, alpha_b=1.0)
    print()
    debug_participation_factors_tapered(alpha_h=0.25, alpha_b=0.25)  # dataset's extreme taper
```

Run standalone: `python mini_fem_2d.py` from `02_2D_Tapered_Beam/pinn/`. Any row flagged
`<-- NEAR TIE` (`0.2 < |Γy/Γx| < 5.0`) is a concrete, numeric demonstration the classifier is
unreliable at that taper — treat this as the go/no-go check for whether bug #2 needs its own
fix (a soft/margin-based threshold or curvature-based classification) beyond what Section 2.3
below provides.

### 2.3 New retrain script — `run_parametric_2d_retrain_v6.py`

**New file:** `02_2D_Tapered_Beam/pinn/run_parametric_2d_retrain_v6.py`

```python
"""RETRAIN v6 driver for the 2D-Modal-PINN (2026-08-26 GS-stability fix).

Directly tests the root-cause hypothesis: modes 2-5's non-convergence
(training_summary_v3.json: final_normalized_loss 4197/4562/4945/31336 for
modes 2-5, vs Euler-Bernoulli-ratio theoretical targets of ~39/308/1182/3232)
is caused by gram_schmidt_normalize_2d's post-GS residual mass-norm
collapsing toward its 1e-30 clamp floor, at which point d(1/sqrt(x))/dx
diverges and float32 gradients through the subsequent normalization blow up.

THREE CHANGES vs. v3 (run_parametric_2d_retrain_v3.py):
  1. gram_schmidt_normalize_2d's clamp_floor raised 1e-30 -> 1e-6 (lib.py
     default, applies automatically).
  2. NEW: overlap_penalty_2d(...) explicit repulsion term added to the
     training loss, weight LAMBDA_REPULSION=50.0 (reasoned: a fully
     degenerate raw field at mode k=10 has up to 9 frozen modes, so max
     penalty ~9*50=450, comparable to or larger than the typical mid-pool
     RQ loss magnitude (1e3-3e4 per retrain_v3_run3.log) -- large enough to
     give the optimizer a clear incentive to avoid collapse, while
     contributing ~0 once a mode is genuinely orthogonal).
  3. NEW: gradient-norm clipping (max_norm=5.0) on the Adam phase only
     (NOT L-BFGS -- L-BFGS's strong-Wolfe line search and quasi-Newton
     Hessian approximation require the gradient it receives to be the true
     gradient of the returned loss value; clipping would silently corrupt
     that contract).

Also logs the GS residual mass-norm (raw_norm_sq from
gram_schmidt_normalize_2d(..., return_diag=True)) every 500 epochs, per
mode, so the collapse/stall hypothesis is DIRECTLY observable in this run's
log instead of only inferable from the final loss values.

Same 3000-epoch Adam + up-to-300-iter L-BFGS schedule, same K_raw=10 wide
pool + bending-only Ritz cleanup, same 35-train/15-test SUBSET_50 split as
v3, for a direct, fair before/after comparison.
"""
import os
import sys
import json
import time
import numpy as np
import pandas as pd
import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "..", "..", "geometry"))

from tapered_beam_geometry_set import SUBSET_35_TRAIN, SUBSET_15_TEST, SUBSET_50, params_dict  # noqa: E402
import parametric_2d_elasticity_pinn_lib as lib  # noqa: E402

RESULTS_DIR = os.path.join(HERE, "..", "results")
CKPT_DIR = os.path.join(RESULTS_DIR, "model_checkpoints_v6")
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(CKPT_DIR, exist_ok=True)

FEM_HPC_DIR = os.path.join(HERE, "..", "fem_hpc")

K_RAW = 10
LAMBDA_REPULSION = 50.0
GRAD_CLIP_MAX_NORM = 5.0
GS_CLAMP_FLOOR = 1e-6

# Theoretical Euler-Bernoulli omega2_k/omega2_1 ratios -- the reference
# scale each raw mode's converged normalized loss should land within a
# few x of, if training is finding the true mode (see Section 2.4 gates).
EB_RATIO_TARGET = {1: 1.0, 2: 39.28, 3: 308.0, 4: 1181.9, 5: 3231.9}


def log(msg):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def train_multimode_parametric_v6(params_phys_np, num_modes=K_RAW, n_xi=40, n_eta=20,
                                   adam_epochs=3000, lbfgs_iter=300, lr=2e-3,
                                   seed_base=42, width=128, depth=4,
                                   check_every=100, tol=1e-6, patience=8, log=print):
    """Copy of lib.train_multimode_parametric_v2's loop with the GS-stability
    fix (raised clamp floor + overlap penalty + Adam-phase grad clipping)
    and per-mode residual-norm diagnostics. All physics/quadrature/
    loss-normalization/optimizer settings otherwise identical to v3."""
    ranges = lib.ParamRanges()
    params_phys = torch.tensor(params_phys_np, dtype=lib.DTYPE, device=lib.device)
    params_norm = torch.tensor(ranges.normalize(params_phys_np), dtype=lib.DTYPE, device=lib.device)
    xi_grid, eta_grid, quad_2d = lib.make_grids(n_xi, n_eta)
    rho = params_phys[:, 1:2]

    omega2_ref_np = lib.euler_bernoulli_omega2_ref(params_phys_np)
    omega2_ref = torch.tensor(omega2_ref_np, dtype=lib.DTYPE, device=lib.device)

    models = []
    frozen_modes = []
    histories = []

    for k in range(1, num_modes + 1):
        model = lib.ParametricPINN2D(seed=seed_base * 1000 + k, width=width, depth=depth).to(lib.device)
        opt = torch.optim.Adam(model.parameters(), lr=lr)
        sch = torch.optim.lr_scheduler.ExponentialLR(opt, 0.999)

        best_loss = float('inf'); best_state = None
        last_check_loss = float('inf'); stall = 0
        conv_ep, conv_t = adam_epochs, None
        t0 = time.time(); loss_history = []
        resid_norm_min_ever = float('inf')

        def compute_loss():
            fields = lib.raw_field_and_strains(model, params_phys, params_norm, xi_grid, eta_grid)
            mf_raw = lib.ModeFields(fields["u"], fields["v"], fields["eps_xx"],
                                     fields["eps_yy"], fields["gamma_xy"])
            mf_gs, resid_norm_sq = lib.gram_schmidt_normalize_2d(
                mf_raw, frozen_modes, fields["b_xi"], fields["detJ"], rho, quad_2d,
                clamp_floor=GS_CLAMP_FLOOR, return_diag=True)
            omega2 = lib.rayleigh_quotient_from_fields(mf_gs, fields["b_xi"], fields["detJ"],
                                                        params_phys, quad_2d)
            rq_loss = (omega2 / omega2_ref).mean()
            overlap = lib.overlap_penalty_2d(mf_raw, frozen_modes, fields["b_xi"], fields["detJ"],
                                              rho, quad_2d)
            penalty_loss = LAMBDA_REPULSION * overlap.mean()
            total_loss = rq_loss + penalty_loss
            return total_loss, omega2, resid_norm_sq, rq_loss.item(), penalty_loss.item()

        # --- Phase 1: Adam warmup (with grad clipping + residual-norm logging) ---
        for ep in range(adam_epochs):
            opt.zero_grad()
            loss, omega2, resid_norm_sq, rq_loss_v, penalty_v = compute_loss()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=GRAD_CLIP_MAX_NORM)
            opt.step()
            if ep % 200 == 0 and ep:
                sch.step()

            lv = loss.item()
            loss_history.append(lv)
            rmin = resid_norm_sq.min().item()
            resid_norm_min_ever = min(resid_norm_min_ever, rmin)
            if lv < best_loss:
                best_loss = lv
                best_state = {kk: v.clone() for kk, v in model.state_dict().items()}
            if ep > 0 and ep % check_every == 0:
                rel_improve = (last_check_loss - best_loss) / last_check_loss if last_check_loss < float('inf') else 1.0
                last_check_loss = best_loss
                stall = stall + 1 if rel_improve < tol else 0
                if stall >= patience:
                    conv_ep, conv_t = ep, time.time() - t0
                    log(f"  [mode {k}] Adam converged at epoch {ep}/{adam_epochs} (rel_improve<{tol} for {patience} checks)")
                    break
            if ep % 500 == 0:
                log(f"  [mode {k}] Adam epoch {ep:5d}  total_loss={lv:.6e}  rq_loss={rq_loss_v:.6e}  "
                    f"penalty={penalty_v:.6e}  GS_resid_norm_sq[min/mean/max]="
                    f"{resid_norm_sq.min().item():.3e}/{resid_norm_sq.mean().item():.3e}/"
                    f"{resid_norm_sq.max().item():.3e}  (clamp_floor={GS_CLAMP_FLOOR:.0e})")

        if best_state is not None:
            model.load_state_dict(best_state)

        # --- Phase 2: L-BFGS refinement (NO grad clipping -- see module docstring) ---
        lbfgs = torch.optim.LBFGS(model.parameters(), lr=1.0, max_iter=lbfgs_iter,
                                   history_size=50, tolerance_grad=1e-12,
                                   tolerance_change=1e-14, line_search_fn='strong_wolfe')

        def closure():
            lbfgs.zero_grad()
            loss, _, _, _, _ = compute_loss()
            loss.backward()
            return loss

        lbfgs_loss = lbfgs.step(closure)
        final_loss_val = lbfgs_loss.item() if lbfgs_loss is not None else best_loss

        with torch.no_grad():
            _, _, resid_norm_sq_final, rq_loss_final, penalty_final = compute_loss()
        log(f"  [mode {k}] L-BFGS final total_loss={final_loss_val:.6e}  rq_loss={rq_loss_final:.6e}  "
            f"penalty={penalty_final:.6e}  GS_resid_norm_sq_min_ever_this_mode={resid_norm_min_ever:.3e}")
        eb_target = EB_RATIO_TARGET.get(k)
        if eb_target is not None:
            ratio_to_target = rq_loss_final / eb_target
            log(f"  [mode {k}] rq_loss / EB-theoretical-target ({eb_target:.1f}) = {ratio_to_target:.2f}x")

        model.eval()
        wall = time.time() - t0
        log(f"  [mode {k}] DONE in {wall:.2f}s")

        fields = lib.raw_field_and_strains(model, params_phys, params_norm, xi_grid, eta_grid)
        mf = lib.ModeFields(fields["u"], fields["v"], fields["eps_xx"], fields["eps_yy"], fields["gamma_xy"])
        mf_final = lib.gram_schmidt_normalize_2d(mf, frozen_modes, fields["b_xi"], fields["detJ"], rho, quad_2d,
                                                  clamp_floor=GS_CLAMP_FLOOR)
        frozen_modes.append(mf_final.detach())

        models.append(model)
        histories.append({
            "mode": k, "adam_epochs_run": conv_ep, "adam_epochs_budget": adam_epochs,
            "lbfgs_iter_budget": lbfgs_iter, "train_wall_clock_s": wall,
            "final_total_loss": final_loss_val, "final_rq_loss": rq_loss_final,
            "final_penalty_loss": penalty_final,
            "gs_resid_norm_sq_min_ever": resid_norm_min_ever,
            "eb_theoretical_target": EB_RATIO_TARGET.get(k),
            "ratio_to_eb_target": (rq_loss_final / EB_RATIO_TARGET[k]) if k in EB_RATIO_TARGET else None,
            "loss_history": loss_history,
        })

    return models, xi_grid, eta_grid, quad_2d, histories


def run_training():
    log("=" * 70)
    log(f"RETRAIN v6: GS-stability fix (clamp_floor={GS_CLAMP_FLOOR:.0e}, "
        f"overlap_penalty weight={LAMBDA_REPULSION}, grad_clip_max_norm={GRAD_CLIP_MAX_NORM}), "
        f"wide raw pool K_raw={K_RAW}, 35 train geometries")
    log("=" * 70)
    t0 = time.time()
    models, xi_grid, eta_grid, quad_2d, hists = train_multimode_parametric_v6(
        SUBSET_35_TRAIN, num_modes=K_RAW, n_xi=40, n_eta=20,
        adam_epochs=3000, lbfgs_iter=300, lr=2e-3,
        width=128, depth=4, check_every=100, tol=1e-6, patience=8, log=log)
    wall = time.time() - t0
    log(f"Training complete in {wall:.1f}s.")

    for k, model in enumerate(models, start=1):
        torch.save(model.state_dict(), os.path.join(CKPT_DIR, f"raw_mode{k}.pt"))
    torch.save({
        "xi_grid": xi_grid.cpu(), "eta_grid": eta_grid.cpu(), "quad_2d": quad_2d.cpu(),
        "n_xi": 40, "n_eta": 20, "K_RAW": K_RAW,
    }, os.path.join(CKPT_DIR, "grids.pt"))

    train_summary = {
        "n_train": SUBSET_35_TRAIN.shape[0], "K_raw": K_RAW, "num_out_bending": 5,
        "total_wall_clock_s": wall,
        "fixes_applied": [
            f"GS clamp_floor raised 1e-30 -> {GS_CLAMP_FLOOR:.0e} (gram_schmidt_normalize_2d)",
            f"explicit overlap_penalty_2d repulsion term added to loss, weight={LAMBDA_REPULSION}",
            f"Adam-phase gradient clipping, max_norm={GRAD_CLIP_MAX_NORM} (L-BFGS phase unclipped)",
            "SAME as v3 otherwise: wide raw pool (K_raw=10), bending/axial participation-factor "
            "classification, per-geometry Euler-Bernoulli loss normalization, n_eta=20/n_xi=40, "
            "Adam(3000)+L-BFGS(300) schedule",
        ],
        "per_mode": [{"raw_mode": h["mode"], "adam_epochs_run": h["adam_epochs_run"],
                      "train_wall_clock_s": h["train_wall_clock_s"],
                      "final_total_loss": h["final_total_loss"],
                      "final_rq_loss": h["final_rq_loss"],
                      "gs_resid_norm_sq_min_ever": h["gs_resid_norm_sq_min_ever"],
                      "ratio_to_eb_target": h["ratio_to_eb_target"]} for h in hists],
    }
    with open(os.path.join(RESULTS_DIR, "training_summary_v6.json"), "w") as f:
        json.dump(train_summary, f, indent=2)
    return models, xi_grid, eta_grid, quad_2d, train_summary


def load_bending_only_hpc(variant):
    path = os.path.join(FEM_HPC_DIR, f"results_abaqus_hpc_b2m_{variant}_bending_only.csv")
    df = pd.read_csv(path)
    out = {}
    for (tag, idx), sub in df.groupby(["tag", "idx"]):
        sub = sub.sort_values("bending_mode_rank")
        out[(tag, idx)] = sub["freq_hz"].tolist()
    return out


def evaluate_vs_hpc(models, xi_grid, eta_grid, quad_2d):
    bending_ps = load_bending_only_hpc("ps")
    bending_pe = load_bending_only_hpc("pe")

    rows = []
    n_bending_found_list = []
    for pos in range(SUBSET_50.shape[0]):
        row = SUBSET_50[pos]
        if pos < 35:
            tag, idx = "tr", pos
        else:
            tag, idx = "te", 100 + (pos - 35)
        freqs_hz, raw_freqs_hz, n_found = lib.infer_multimode_bending_only(
            models, row, xi_grid, eta_grid, quad_2d, num_raw=K_RAW, num_out=5)
        n_bending_found_list.append(n_found)
        bend_ps = bending_ps.get((tag, idx), [])
        bend_pe = bending_pe.get((tag, idx), [])
        for k in range(5):
            pinn_hz = float(freqs_hz[k]) if k < len(freqs_hz) else None
            hpc_ps = bend_ps[k] if k < len(bend_ps) else None
            hpc_pe = bend_pe[k] if k < len(bend_pe) else None
            err_ps = 100.0 * (pinn_hz - hpc_ps) / hpc_ps if (hpc_ps is not None and pinn_hz is not None) else None
            err_pe = 100.0 * (pinn_hz - hpc_pe) / hpc_pe if (hpc_pe is not None and pinn_hz is not None) else None
            rows.append({
                "pos": pos, "tag": tag, "idx": idx, "mode": k + 1,
                "pinn_hz": pinn_hz, "n_bending_found_pinn": n_found,
                "hpc_bending_ps_hz": hpc_ps, "err_ps_pct": err_ps,
                "hpc_bending_pe_hz": hpc_pe, "err_pe_pct": err_pe,
            })
    log(f"n_bending_found across 50 geometries: min={min(n_bending_found_list)} "
        f"max={max(n_bending_found_list)} mean={np.mean(n_bending_found_list):.2f} "
        f"(target 5; K_raw={K_RAW})")
    return pd.DataFrame(rows)


def main():
    models, xi_grid, eta_grid, quad_2d, train_summary = run_training()

    log("Evaluating vs. bending-mode-filtered 2D-HPC ground truth on SUBSET_50 ...")
    df = evaluate_vs_hpc(models, xi_grid, eta_grid, quad_2d)
    out_csv = os.path.join(RESULTS_DIR, "corrected_2d_pinn_v6_vs_2d_hpc_bending_only_SUBSET_50.csv")
    df.to_csv(out_csv, index=False)

    summary = {"per_mode_ps": {}, "per_mode_pe": {}}
    for k in range(1, 6):
        sub = df[df["mode"] == k]
        valid_ps = sub.dropna(subset=["err_ps_pct"])
        valid_pe = sub.dropna(subset=["err_pe_pct"])
        summary["per_mode_ps"][f"mode{k}"] = {
            "mean_abs_err_pct": float(valid_ps.err_ps_pct.abs().mean()) if len(valid_ps) else None,
            "max_abs_err_pct": float(valid_ps.err_ps_pct.abs().max()) if len(valid_ps) else None,
            "n_valid": int(len(valid_ps)),
        }
        summary["per_mode_pe"][f"mode{k}"] = {
            "mean_abs_err_pct": float(valid_pe.err_pe_pct.abs().mean()) if len(valid_pe) else None,
            "max_abs_err_pct": float(valid_pe.err_pe_pct.abs().max()) if len(valid_pe) else None,
            "n_valid": int(len(valid_pe)),
        }
    all_valid_ps = df.dropna(subset=["err_ps_pct"])
    all_valid_pe = df.dropna(subset=["err_pe_pct"])
    summary["overall_mean_abs_err_pct_ps"] = float(all_valid_ps.err_ps_pct.abs().mean())
    summary["overall_mean_abs_err_pct_pe"] = float(all_valid_pe.err_pe_pct.abs().mean())
    summary["n_mode_slots_total"] = int(len(df))
    summary["n_valid_ps"] = int(len(all_valid_ps))
    summary["n_valid_pe"] = int(len(all_valid_pe))
    summary["K_raw"] = K_RAW
    summary["comparison_to_v3"] = ("v3: overall PS=105.66%, PE=96.24%, mode1=33.16%, "
                                   "mode2=109.37%, mode3=173.36%, mode4=112.69%, mode5=92.21%. "
                                   "This run should be compared directly, per-mode.")

    with open(os.path.join(RESULTS_DIR, "corrected_2d_pinn_v6_vs_2d_hpc_bending_only_SUBSET_50_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    log("Corrected v6 2D-PINN vs 2D-HPC (plane-stress) per-mode summary:")
    log(json.dumps(summary["per_mode_ps"], indent=2))
    log(f"OVERALL (plane-stress) mean|err|% = {summary['overall_mean_abs_err_pct_ps']:.4f}")
    log(f"OVERALL (plane-strain) mean|err|% = {summary['overall_mean_abs_err_pct_pe']:.4f}")
    log(f"Wrote {out_csv}")
    log("DONE.")


if __name__ == "__main__":
    main()
```

**MAC note:** the v3 driver does not itself compute MAC — a separate script produced
`mac_matrices_2d_v3.json`. Locate that generator script and rerun it against
`model_checkpoints_v6/` the same way it was run against `model_checkpoints_v3/`, producing
`mac_matrices_2d_v6.json`. If it hardcodes the `v3` checkpoint path, swap that one path string
to `v6` — no other change needed.

### 2.4 Run it, and the exact pass/fail gates

**Command** (from `02_2D_Tapered_Beam/pinn/`):
```bash
cd 02_2D_Tapered_Beam/pinn
python run_parametric_2d_retrain_v6.py 2>&1 | tee retrain_v6_run1.log
```

**Output locations** (mirrors the v3 convention):
- `results/model_checkpoints_v6/raw_mode{1..10}.pt`, `results/model_checkpoints_v6/grids.pt`
- `results/training_summary_v6.json`
- `results/corrected_2d_pinn_v6_vs_2d_hpc_bending_only_SUBSET_50.csv`
- `results/corrected_2d_pinn_v6_vs_2d_hpc_bending_only_SUBSET_50_summary.json`

**Gate A — mechanism check** (from `training_summary_v6.json`):
- `gs_resid_norm_sq_min_ever` for modes 2-5 stays well above `1e-6` (target: > `1e-3`). Within
  ~10x of `1e-6` means the clamp is still being approached — raise `LAMBDA_REPULSION` or lower
  `lr` before declaring this gate passed.
- `ratio_to_eb_target` for modes 2-5 lands in **0.5x-3x** (mode2 target 39.3 → acceptable
  20-120; mode3 target 308 → 150-920; mode4 target 1182 → 590-3550; mode5 target 3232 →
  1600-9700). v3's ratios were 107x/14.8x/4.2x/9.7x — a factor of a few above pure-EB is
  expected (2D shear + taper genuinely raise the true Rayleigh quotient above 1D EB), a factor
  of 10-100x is not.
- **Pass**: modes 2, 3, 5 all land in the 0.5-3x band (mode 4 was already borderline in v3 at
  4.2x, so 4.2x→≤3x is the bar there too).

**Gate B — frequency error vs. real HPC** (from
`corrected_2d_pinn_v6_..._summary.json`):
- Mode 1 reference bar (already accepted): ~33% mean abs error.
- **Pass**: modes 2-5 `mean_abs_err_pct` each drop below **~40%**, down from v3's
  109.4%/173.4%/112.7%/92.2%.
- **Strong pass**: below **~20%**.
- **Fail**: any mode still above ~70% — means the GS fix alone is insufficient and the
  classifier issue (bug #2, Section 2.2) is the dominant remaining error source; apply and
  re-evaluate that fix next, don't conclude the GS fix "didn't work."

**Gate C — mode-shape correlation** (MAC, from the regenerated `mac_matrices_2d_v6.json`):
- **Pass**: modes 2-5 MAC > **0.85** each (mode 1's v3 result was 0.98).
- **Strong pass**: > 0.95.
- **Fail**: ≤ 0.5 for any mode (the current v3/v4 state) — frequency-only agreement without
  shape agreement is not a valid pass.

**Gate D — classifier fix check** (from `mini_fem_2d.py`'s printed table and the v6 run's
`n_bending_found` log line):
- **Pass**: no `<-- NEAR TIE` rows at `alpha_h=0.4` or `alpha_h=0.25`.
- **Pass**: `n_bending_found` reads `min=5 max=5 mean=5.00` across all 50 geometries (up from
  v3's `min=3 max=5 mean=4.88`).
- **Fail**: any near-tie flagged, or min stays below 5 — the classifier needs replacing
  (soft/margin threshold or curvature-based classification) independent of Gate A-C's outcome.

If Gate A passes but B/C don't: the GS-collapse fix solved the optimization-stall problem but
the classifier problem is a second, independent bug also requiring its fix — run Gate D to
confirm, and if it fails, apply the classifier fix as the next required step, not evidence the
GS fix was wrong.

---

## 3. Fix — 2D-Buckling PINN

### 3.0 What's actually wrong — and one hypothesis retracted

Initial code review suspected the geometric-stiffness denominator
(`denom_components_fn`/`KG_hat`, using unpaired `du_dx`/`dv_dx`) let the network cheat via a
`du_dy ≈ -dv_dx` pure-rotation direction. **This was checked rigorously and does not hold**: the
root-clamp boundary condition (`u=v=0` for all η at ξ=0) already forces any spatially-uniform
rotation coefficient to zero, and concentrating the "free" rotation into a thin boundary layer
near the root doesn't help either — the curvature cost of a narrowing layer grows, not shrinks,
as `C²/width`. **Do not modify `denom_components_fn` or the geometric-stiffness functional** —
it is the standard, correct von-Kármán form and this is a dead end. (One harmless doc-only fix
remains: Section 3.1.)

The actual, confirmed, dominant defect is **sequential Gram-Schmidt deflation compounding**.
Evidence from `diag_ritz.log`: raw per-network `P_cr` for modes 1-5 came out as `122502, 207943,
338935104, 328175392, 8712054` N — modes 3 and 4 are ~2800x mode 1 and even out of physical
order. Each mode is trained orthogonal only to the previous, imperfectly-converged mode, so
deflation error compounds mode-over-mode — consistent with `RUN_LOG.md`'s own note that
`final_mean_loss` climbs sharply and monotonically with mode number (mode1=0.88 → mode5=37.5).
Going from v1 to v2 (70% more training budget) only improved overall error by ~4% (906.38% →
868.90%) — a genuinely under-trained-but-correct landscape improves a lot with more budget; a
landscape that converges cleanly to the wrong answer does not, which is exactly what's observed.

**Reproducibility is also broken independent of the above**: the untapered single-geometry
sanity check produced mode-1 P_cr values of 117,937 / 115,945 / 832,285 N across different runs
— a >7x spread from run-to-run variance alone. The 6.7%-error number in `RUN_LOG.md` (117,937 N)
was a real but lucky outlier run; the 578%-error number in the JSON currently on disk (749,660
N) is the last of four overwritten attempts and should be treated as more representative of this
track's actual (broken) reliability, not as a worse mistake to explain away.

### 3.1 Documentation-only fix (no behavior change)

**File:** `02_2D_Tapered_Beam/pinn/parametric_2d_elasticity_buckling_pinn_lib.py`, module
docstring around lines 40-53. The derivation drops a minus sign going from `σ0_xx = -P/A(x)` to
the stated `KG_energy = P * KG_hat`. Correct the comment only:
```
- KG_energy = P * KG_hat,
+ KG_energy = -P * KG_hat   (KG_hat itself defined positive; the eigenproblem
+ K x = P_cr * KG_hat x carries the compressive sign implicitly, same
+ convention as a standard linear-buckling K/Kg pair)
```
No code changes — this only matters if a paper reviewer checks the written derivation against
the code and finds an apparent mismatch.

### 3.2 Real fix — widen the raw pool and add Ritz cleanup across it

**Chosen approach:** train a wider pool of raw modes (10 instead of 5) and let the existing
Ritz-cleanup generalized eigenproblem re-derive the true lowest 5 eigenpairs from the full span
— the same pattern that fixed 2D-Modal mode 1. This is far more tractable than rewriting
sequential training into a genuine joint block-Rayleigh-Ritz objective, because
`infer_multimode_buckling_one` already performs a K×K Ritz cleanup; the only missing piece is
training/cleaning over a pool wider than the 5 modes actually needed.

**Step 3.2a — training call.** New file `02_2D_Tapered_Beam/pinn/run_parametric_2d_buckling_sweep_v3.py`,
identical to `run_parametric_2d_buckling_sweep_v2.py` except the training call:
```python
# OLD (v2):
models, xi_grid, eta_grid, quad_2d, hists = blib.train_multimode_buckling_2d(
    SUBSET_35_TRAIN, num_modes=5, n_xi=40, n_eta=20, epochs=5000, lr=2e-3,
    width=160, depth=4, n_restarts_from_mode=2, lbfgs_iters=600, log=log)

# NEW (v3): train a WIDE raw pool of 10 sequentially-deflated networks
# instead of exactly 5 -- gives the downstream Ritz cleanup enough span to
# correct compounding GS-deflation error, mirroring the modal fix's
# K_raw=10 pattern.
NUM_RAW = 10
NUM_OUT = 5
models, xi_grid, eta_grid, quad_2d, hists = blib.train_multimode_buckling_2d(
    SUBSET_35_TRAIN, num_modes=NUM_RAW, n_xi=40, n_eta=20, epochs=5000, lr=2e-3,
    width=160, depth=4, n_restarts_from_mode=2, lbfgs_iters=600, log=log)
```

**Step 3.2b — inference function change.** In
`parametric_2d_elasticity_buckling_pinn_lib.py`, add a `num_out` parameter to
`infer_multimode_buckling_one` (around lines 530-578):

**CURRENT (verbatim signature + body):**
```python
def infer_multimode_buckling_one(models, params_phys_row, xi_grid, eta_grid, quad_2d, num_modes=None):
    """Rayleigh-Ritz cleanup for ONE geometry (params_phys_row: (7,) numpy
    array). Rebuilds each mode's GS'd field for this specific geometry via
    the generic engine's `ritz_cleanup_buckling`/`gram_schmidt_orthonormalize`,
    then solves the small K x K generalized eigenproblem. Returns
    (Pcr_N (K,) ascending, raw_Pcr_N (K,) un-cleaned per-network)."""
    K = num_modes or len(models)
    ranges = ParamRanges()
    params_phys = torch.tensor(params_phys_row[None, :], dtype=DTYPE, device=device)
    params_norm = torch.tensor(ranges.normalize(params_phys_row[None, :]), dtype=DTYPE, device=device)

    b_xi, detJ, nx, ne = geometry_fields(params_phys, xi_grid, eta_grid)
    trial_fn = make_trial_fn(params_phys, eta_grid)
    numerator_fn = make_numerator_fn(b_xi, detJ)
    L_col = params_phys[:, 2:3]
    denom_weight = 0.5 * L_col

    gs_ip = lambda f, g: be.inner_product(
        denom_components_fn(f), denom_components_fn(g), quad_2d, weight=denom_weight)

    raw_modes = []
    raw_Pcrs = []
    for k in range(K):
        field = trial_fn(models[k], params_norm, xi_grid)
        num = numerator_fn(field, params_phys, quad_2d)
        den = gs_ip(field, field)
        raw_Pcrs.append((num / den)[0].item())
        field_gs = be.gram_schmidt_orthonormalize(field, raw_modes, gs_ip)
        raw_modes.append({kk: v.detach() for kk, v in field_gs.items()})

    E = params_phys[0, 0].item()
    C11, C12, G = plane_constants(params_phys[:, 0:1])
    q = quad_2d.view(1, -1)
    L_val = params_phys[0, 2].item()

    def numerator_bilinear_fn(mi, mj):
        w = 0.5 * (
            C11 * (mi["eps_xx"] * mj["eps_xx"] + mi["eps_yy"] * mj["eps_yy"])
            + C12 * (mi["eps_xx"] * mj["eps_yy"] + mi["eps_yy"] * mj["eps_xx"])
            + G * mi["gamma_xy"] * mj["gamma_xy"]
        )
        return (b_xi * w * detJ * q).sum().item()

    def denom_bilinear_fn(mi, mj):
        term = (mi["du_dx"] * mj["du_dx"] + mi["dv_dx"] * mj["dv_dx"]) * q
        return (0.5 * L_val * term.sum()).item()

    eigvals, eigvecs = be.ritz_cleanup_buckling(raw_modes, numerator_bilinear_fn, denom_bilinear_fn)
    return eigvals, np.array(raw_Pcrs)
```

**REPLACE WITH (only the signature and the return line change; everything in between is
unchanged, included in full below so this is a drop-in replacement):**
```python
def infer_multimode_buckling_one(models, params_phys_row, xi_grid, eta_grid, quad_2d,
                                  num_modes=None, num_out=None):
    """Rayleigh-Ritz cleanup for ONE geometry (params_phys_row: (7,) numpy
    array). Rebuilds each mode's GS'd field for this specific geometry via
    the generic engine's `ritz_cleanup_buckling`/`gram_schmidt_orthonormalize`,
    then solves the small K x K generalized eigenproblem. Returns
    (Pcr_N (K or num_out,) ascending, raw_Pcr_N (K,) un-cleaned per-network).

    WIDE-POOL FIX (2026-08-26): `models` may now be a POOL of K=num_modes
    sequentially-deflated raw networks LARGER than the number of physical
    modes actually wanted (`num_out`). Solving the full K x K generalized
    eigenproblem over the whole wide pool -- rather than treating each raw
    network's OWN GS-deflated Rayleigh quotient as final -- lets the Ritz
    cleanup re-derive the true lowest eigenpairs from the full span,
    correcting for compounding Gram-Schmidt deflation error in any single
    raw network (see diag_ritz.log: raw per-network P_cr for a 5-wide pool
    landed at [1.2e5, 2.1e5, 3.4e8, 3.3e8, 8.7e6] N for modes 1-5 --
    modes 3/4 nearly 3000x mode 1 and out of order -- direct evidence
    sequential deflation alone is insufficient without this widening).
    `num_out=None` (default) preserves the OLD behavior (returns all K
    eigenvalues) for backward compatibility with existing call sites."""
    K = num_modes or len(models)
    ranges = ParamRanges()
    params_phys = torch.tensor(params_phys_row[None, :], dtype=DTYPE, device=device)
    params_norm = torch.tensor(ranges.normalize(params_phys_row[None, :]), dtype=DTYPE, device=device)

    b_xi, detJ, nx, ne = geometry_fields(params_phys, xi_grid, eta_grid)
    trial_fn = make_trial_fn(params_phys, eta_grid)
    numerator_fn = make_numerator_fn(b_xi, detJ)
    L_col = params_phys[:, 2:3]
    denom_weight = 0.5 * L_col

    gs_ip = lambda f, g: be.inner_product(
        denom_components_fn(f), denom_components_fn(g), quad_2d, weight=denom_weight)

    raw_modes = []
    raw_Pcrs = []
    for k in range(K):
        field = trial_fn(models[k], params_norm, xi_grid)
        num = numerator_fn(field, params_phys, quad_2d)
        den = gs_ip(field, field)
        raw_Pcrs.append((num / den)[0].item())
        field_gs = be.gram_schmidt_orthonormalize(field, raw_modes, gs_ip)
        raw_modes.append({kk: v.detach() for kk, v in field_gs.items()})

    E = params_phys[0, 0].item()
    C11, C12, G = plane_constants(params_phys[:, 0:1])
    q = quad_2d.view(1, -1)
    L_val = params_phys[0, 2].item()

    def numerator_bilinear_fn(mi, mj):
        w = 0.5 * (
            C11 * (mi["eps_xx"] * mj["eps_xx"] + mi["eps_yy"] * mj["eps_yy"])
            + C12 * (mi["eps_xx"] * mj["eps_yy"] + mi["eps_yy"] * mj["eps_xx"])
            + G * mi["gamma_xy"] * mj["gamma_xy"]
        )
        return (b_xi * w * detJ * q).sum().item()

    def denom_bilinear_fn(mi, mj):
        term = (mi["du_dx"] * mj["du_dx"] + mi["dv_dx"] * mj["dv_dx"]) * q
        return (0.5 * L_val * term.sum()).item()

    eigvals, eigvecs = be.ritz_cleanup_buckling(raw_modes, numerator_bilinear_fn, denom_bilinear_fn)
    if num_out is not None:
        eigvals = np.asarray(eigvals)[:num_out]
    return eigvals, np.array(raw_Pcrs)
```

**Update every call site** (in the new v3 sweep script and the sanity script below):
```python
# OLD:
Pcr, raw = blib.infer_multimode_buckling_one(models, geoms[i], xi_grid, eta_grid, quad_2d)

# NEW:
Pcr, raw = blib.infer_multimode_buckling_one(
    models, geoms[i], xi_grid, eta_grid, quad_2d, num_modes=NUM_RAW, num_out=NUM_OUT)
```

**Wall-clock note:** training 10 raw modes (with restarts on modes ≥2) roughly doubles the ~3546s
v2 training time — budget ~1.5-2 hours for the full 35-geometry sweep.

### 3.3 Quadrature hygiene fixes (trivial, do these too)

**File:** `parametric_2d_elasticity_buckling_pinn_lib.py`, `train_multimode_buckling_2d`
signature:
```python
# OLD:
def train_multimode_buckling_2d(params_phys_np, num_modes=5, n_xi=28, n_eta=7,

# NEW:
def train_multimode_buckling_2d(params_phys_np, num_modes=5, n_xi=28, n_eta=20,
```
**File:** `diag_ritz.py`, line ~10:
```python
# OLD:
    geom, num_modes=5, n_xi=32, n_eta=8, epochs=2500, lr=3e-3,

# NEW:
    geom, num_modes=5, n_xi=32, n_eta=20, epochs=2500, lr=3e-3,
```
(Matches the modal library's own `n_eta=20` fix, adopted after finding `n_eta=7` too coarse to
resolve through-height stress variation for high-aspect-ratio geometries.)

### 3.4 Required inspection before finalizing — `_shared_reference/buckling_engine.py`

This shared module (imported by the buckling lib as `be`) was not available for direct review
and must be checked before this fix package is considered complete:
```bash
grep -n "def inner_product\|def gram_schmidt_orthonormalize\|def rayleigh_quotient\|def ritz_cleanup_buckling\|clamp\|min=" \
  "All Runs 3.0/_shared_reference/buckling_engine.py"
```
Then read the full bodies of `inner_product` and `gram_schmidt_orthonormalize`. Check whether
the normalization step clamps the self-inner-product before taking its square root, analogous
to the modal library's:
```python
norm = torch.sqrt(torch.clamp(mass_inner_product_2d(...), min=1e-30))
```
**If no equivalent clamp exists, add one** at the corresponding normalization point in
`buckling_engine.py`. **Important caveat:** since Section 3.0 established `KG_hat` has no
unbounded-escape degeneracy under the root BC, do not blindly copy `1e-30` from the modal
library — `KG_hat`'s natural magnitude scale (unweighted slope-squared, no mass/density
weighting) is generally much smaller than the mass-weighted kinetic energy's scale. Print the
actual observed range of the pre-clamp denominator across a real training run first, and pick a
floor value based on that observed range, not by copying the modal library's number.

### 3.5 Rerun plan — multi-seed sanity gate, then the full sweep

**New file:** `02_2D_Tapered_Beam/pinn/run_2d_buckling_untapered_sanity_multiseed.py`
```python
"""Multi-seed untapered single-geometry buckling sanity check -- fixes the
reproducibility problem found in the pre-fix trainer (three single-geometry
mode-1 runs converged to 117,937 / 115,945 / 832,285 N, a >7x spread from
seed/early-stopping luck alone). Runs SEED_LIST with the CosineAnnealingLR
+ L-BFGS trainer, n_eta=20 (Section 3.3 fix), 10-wide raw pool + Ritz
cleanup (Section 3.2), and requires the run-to-run spread to be tight
BEFORE trusting any single number. This script is the GATE for
run_parametric_2d_buckling_sweep_v3.py -- do not run the full 35-geometry
sweep until this passes.
"""
import numpy as np
import torch
import parametric_2d_elasticity_buckling_pinn_lib as blib

E, rho, L, b0, h0 = 210e9, 7850.0, 1.0, 0.04, 0.04
geom = np.array([[E, rho, L, b0, h0, 1.0, 1.0]])
EULER_REF_N = (np.pi ** 2) * E * (b0 * h0 ** 3 / 12.0) / (4.0 * L ** 2)  # 110,540 N

NUM_RAW = 10
NUM_OUT = 5
SEED_LIST = [42, 137, 271, 314, 512]  # exactly 5 fixed seeds

mode1_results = []
for seed in SEED_LIST:
    print(f"=== seed {seed} ===", flush=True)
    models, xi_grid, eta_grid, quad_2d, hists = blib.train_multimode_buckling_2d(
        geom, num_modes=NUM_RAW, n_xi=40, n_eta=20, epochs=5000, lr=2e-3,
        seed_base=seed, width=160, depth=4, n_restarts_from_mode=2,
        lbfgs_iters=600, log=print)
    Pcr, raw = blib.infer_multimode_buckling_one(
        models, geom[0], xi_grid, eta_grid, quad_2d, num_modes=NUM_RAW, num_out=NUM_OUT)
    mode1 = float(Pcr[0])
    err_pct = 100.0 * (mode1 - EULER_REF_N) / EULER_REF_N
    mode1_results.append(mode1)
    print(f"seed {seed}: mode-1 P_cr = {mode1:.1f} N  (Euler ref {EULER_REF_N:.1f} N, "
          f"err {err_pct:+.2f}%)", flush=True)

arr = np.array(mode1_results)
mean, std = arr.mean(), arr.std()
rel_spread = std / mean
mean_err_pct = 100.0 * abs(mean - EULER_REF_N) / EULER_REF_N

print("=" * 70)
print(f"mode-1 P_cr across {len(SEED_LIST)} seeds: {arr.tolist()}")
print(f"mean = {mean:.1f} N, std = {std:.1f} N, std/mean = {rel_spread:.3%}")
print(f"mean error vs Euler closed-form (110,540 N) = {mean_err_pct:.2f}%")

REPRODUCIBILITY_OK = rel_spread < 0.10          # std/mean < 10%
ACCURACY_OK = mean_err_pct <= 5.0               # mean within 5% of Euler ref

print(f"REPRODUCIBILITY GATE (std/mean < 10%): {'PASS' if REPRODUCIBILITY_OK else 'FAIL'}")
print(f"ACCURACY GATE (mean err <= 5%): {'PASS' if ACCURACY_OK else 'FAIL'}")
if REPRODUCIBILITY_OK and ACCURACY_OK:
    print("SANITY CHECK PASSED -- proceed to run_parametric_2d_buckling_sweep_v3.py")
else:
    print("SANITY CHECK FAILED -- DO NOT run the full 35-geometry sweep yet. "
          "Fix the underlying issue and rerun this script first.")
```

**Full sweep:** `run_parametric_2d_buckling_sweep_v3.py` (Section 3.2a) — identical to v2
except the `NUM_RAW=10` training call and every `infer_multimode_buckling_one(...)` call adding
`num_modes=NUM_RAW, num_out=NUM_OUT`. **Only run this after the sanity script above prints
`SANITY CHECK PASSED`.**

### 3.6 Explicit numeric pass/fail criteria

**Gate 1 — sanity check** (`run_2d_buckling_untapered_sanity_multiseed.py`), required before
the sweep runs at all:
- `std/mean` across the 5 seeds' mode-1 `P_cr` **< 10%**.
- mean mode-1 `P_cr` within **5%** of Euler closed-form 110,540 N, i.e. in
  **[105,013 N, 116,067 N]**.
- If either fails: do not proceed to the full sweep — the wide-pool fix hasn't resolved
  reproducibility and needs further iteration.

**Gate 2 — full 35-geometry sweep vs. 15 held-out HPC geometries**
(`run_parametric_2d_buckling_sweep_v3.py`):
- **Overall mean abs %err ≤ 10%** (down from v1's 906.38% / v2's 868.90%). Set above the 1D/3D
  baselines (0.69% and <5%) because this is a newly-fixed cell — 10% confirms the fix is
  working, not final parity.
- **No single mode's mean abs %err > 15%.**
- **Max single-geometry single-mode error ≤ 50%** — rules out any remaining catastrophic outlier
  like v2's 16,426% max.
- If Gate 2 fails but Gate 1 passed: the wide-pool Ritz cleanup reduced but did not eliminate
  deflation-compounding for the parametric multi-geometry case specifically — next step is
  widening the raw pool further (e.g. `NUM_RAW=15`), not re-tuning epochs/width again (that
  lever is already exhausted, per the v1→v2 comparison in Section 3.0).

---

## 4. Fix — 3D-Buckling-Torsion

### 4.0 Correction to the project record — read this before doing anything else

**The 142.8%/251.14% figures are, and always have been, 3D-Buckling-torsion numbers, not
modal.** `RUN_LOG.md`, `SYNTHESIS_STATUS_2026-08-24.md`, and `BUCKLING_README.md` are all
already correctly labeled — no edits needed to any of them. 3D-Modal (all three families
including torsion) validates fine at 1.23% overall, consistent with the 2.0 baseline's 1.196%.
If any paper-draft language anywhere describes this as a modal-torsion failure, fix it to:

> "The 3D-Modal PINN (weak-axis, strong-axis, and torsion families) validates at 1.23% mean
> absolute error against real Abaqus/HPC data (30 geometries), consistent with the 2.0
> baseline's 1.196%. The 3D-**Buckling** PINN's torsion family is the one open failure: 142.8%
> mean |%error| against real HPC (22/25 matched modes, 5 geometries), reduced to 113.6%
> excluding one stubby-geometry outlier. This is a formulation gap specific to torsional
> buckling under Saint-Venant theory on a tapered, tip-loaded member — not a modal-vibration
> result and not present in the modal PINN."

Run `grep -rn "modal.*torsion\|torsion.*modal" <paper draft dir>` and check every hit against
this correction before the paper draft is next touched.

### 4.1 Re-verify the 251.14% Cw number before citing it further

The Cw-retrain script's `.py` files on disk already read the correct, enriched-schema CSV
(`buckling_family_pct_error_real_sample.csv`, with the `family_mode_k` column) — the `KeyError`
crash recorded in `retrain_torsion_cw_log.txt` predates that fix and is not evidence of a
current bug. But the actual output artifacts that would independently confirm 251.14% are not
present in what was reviewed, so re-generate them fresh before citing that number again:

```bash
cd "<repo_root>/All Runs 3.0/03_3D_Solid/pinn"

# Preconditions -- confirm both exist before running:
ls ../results/model_checkpoints/stage3_tapered_multimode_buckling_pinn_cw.pt
ls ../fem_hpc/buckling_family_pct_error_real_sample.csv

python resume_torsion_cw_comparison.py | tee resume_torsion_cw_comparison_log.txt
```

**Check these output files after the run:**
1. `../fem_hpc/buckling_family_pct_error_real_sample_cw.csv` — `family=="torsional"` rows,
   `pct_error_cw` column.
2. `../results/buckling_torsion_cw_retrain_summary.json` —
   `family_summary.torsional.mean_abs_pct_err_new_cw` and
   `mean_abs_pct_err_new_cw_excl_outlier`.

**Confirms 251.14%:** `mean_abs_pct_err_new_cw` ≈ 251.14 and
`mean_abs_pct_err_new_cw_excl_outlier` ≈ 133.83. Also confirm `pct_error_old_cw0` in the
row-level CSV matches the already-published 142.8%/113.6% (weak/strong/old-torsion are
untouched, so these should be reused verbatim). **If the numbers don't reproduce**, treat
142.8%/251.14% as unverified and re-derive before it goes in a paper.

### 4.2 Concrete next experiment — Saint-Venant end-softening near the loaded tip

**Physical rationale** (grounded in `BUCKLING_README.md` §8's own diagnosis): PINN mode-1 already
matches the closed-form pointwise minimum of `GJ(xi)/r0²(xi)` to <15% (usually <0.1%), but real
HPC sits *below* that theoretical floor on every one of the 5 geometries (ratio HPC/pointwise-min
= 0.135-0.940). Every sampled geometry tapers toward the tip, so the weakest cross-section and
the point-load application point coincide exactly at ξ=1. Saint-Venant's principle: end effects
from a load application point decay over roughly one cross-sectional depth — a length scale the
1D beam-theory model has no way to represent, since it only ever evaluates `J(xi)` pointwise
with no memory of distance-from-a-loaded-end. This is the concrete, testable form of the
"3D-informed local correction" `BUCKLING_README.md` §8 gestures at.

**The correction** — a single global fit constant `kappa` (0 ≤ kappa < 1) and a decay length
tied to the tip cross-section depth (end effects scale with section size, not span):
```
GJ_eff(xi) = G * J(xi) * [ 1 - kappa * exp( -(1 - xi) * L / h_tip ) ]

where h_tip = bmax(xi=1)  (the larger tip cross-section dimension)
```
This softens torsional stiffness only in a boundary layer near the loaded tip (ξ→1), decaying to
zero effect near the root (ξ→0) — the Saint-Venant end-effect shape. Touches only the torsion
family's `J(xi)` term; flexure (already accurate at 1.9-2.3%) is untouched.

**Step 4.2a — cheap closed-form fit first, no retraining.** New file
`03_3D_Solid/pinn/fit_saint_venant_kappa.py`:
```python
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "geometry"))
from tapered_beam_geometry_set import taper_dim, moment_of_inertia_weak, moment_of_inertia_strong, cross_section_area, SUBSET_35_TRAIN, SUBSET_15_TEST
from parametric_multimode_pinn_lib import torsion_constant_field, NU

FEM_DIR = os.path.join(os.path.dirname(__file__), "..", "fem_hpc")
detail = pd.read_csv(os.path.join(FEM_DIR, "buckling_family_pct_error_real_sample.csv"))
JOB_TO_GEOM = {"S3K_tr_0021": ("train", 21), "S3K_tr_0029": ("train", 29),
               "S3K_te_0014": ("test", 14), "S3K_tr_0011": ("train", 11), "S3K_te_0003": ("test", 3)}

def corrected_min_gj_over_r0sq(row, kappa, n=2000):
    E, rho, L, b0, h0, alpha_b, alpha_h = row
    xi = np.linspace(0, 1, n)
    b_xi = taper_dim(xi, b0, alpha_b); h_xi = taper_dim(xi, h0, alpha_h)
    J_xi = torsion_constant_field(b_xi, h_xi)
    A_xi = cross_section_area(b_xi, h_xi)
    r0sq_xi = (moment_of_inertia_weak(b_xi, h_xi) + moment_of_inertia_strong(b_xi, h_xi)) / A_xi
    G = E / (2 * (1 + NU))
    h_tip = max(taper_dim(1.0, b0, alpha_b), taper_dim(1.0, h0, alpha_h))
    decay_len = h_tip / L
    softening = 1 - kappa * np.exp(-(1 - xi) / decay_len)
    return np.min(G * J_xi * softening / r0sq_xi)

def objective(kappa):
    sq_err = []
    for jobname, (split, idx) in JOB_TO_GEOM.items():
        if jobname == "S3K_tr_0021":
            continue  # exclude known outlier, per README Sec 7/8 convention
        row = SUBSET_35_TRAIN[idx] if split == "train" else SUBSET_15_TEST[idx]
        sub = detail[(detail.jobname == jobname) & (detail.family == "torsional") & (detail.family_mode_k == 1)]
        if sub.empty:
            continue
        hpc_val = sub.iloc[0]["hpc_Pcr_N"]
        pred = corrected_min_gj_over_r0sq(row, kappa)
        sq_err.append(((pred - hpc_val) / hpc_val) ** 2)
    return np.mean(sq_err)

result = minimize_scalar(objective, bounds=(0.0, 0.99), method="bounded")
print(f"Fitted kappa = {result.x:.4f}, mean sq rel err = {result.fun:.4f}")
```
Run it and read the fitted `kappa` and residual error. **If the residual drops materially below
the current 113.6% (excl. outlier) baseline on mode-1, proceed to Step 4.2b. If it doesn't, this
functional form is falsified — do not force it in, go to Section 4.3 instead.**

**Step 4.2b — if the fit helps, wire it into the network.** In
`parametric_multimode_buckling_pinn_lib.py`, add next to `warping_constant_field`:
```python
def saint_venant_tip_softening_field(params_phys, xi_grid, kappa):
    """Empirical Saint-Venant end-effect softening of GJ(xi) near the
    loaded, thinnest tip (xi=1). Motivated by BUCKLING_README.md Sec.8:
    real HPC torsional buckling capacity sits BELOW the Cw=0 theory's own
    pointwise-minimum floor on every checked geometry, and every sampled
    geometry's weakest cross-section coincides with the tip load-
    application point. `kappa` is a single global dimensionless constant,
    NOT per-geometry, fit against real HPC data by fit_saint_venant_kappa.py
    -- not tuned per-geometry, to keep this a physically motivated
    correction rather than a curve fit to each test case."""
    N = params_phys.shape[0]
    n_grid = xi_grid.shape[0]
    xi_2d = xi_grid.view(1, n_grid).expand(N, n_grid)
    L = params_phys[:, 2:3]
    b0 = params_phys[:, 3:4]
    h0 = params_phys[:, 4:5]
    alpha_b = params_phys[:, 5:6]
    alpha_h = params_phys[:, 6:7]
    b_tip = taper_dim(torch.ones_like(xi_2d[:, :1]), b0, alpha_b)
    h_tip = taper_dim(torch.ones_like(xi_2d[:, :1]), h0, alpha_h)
    h_tip_dim = torch.maximum(b_tip, h_tip)
    decay_len = h_tip_dim / L
    softening = 1.0 - kappa * torch.exp(-(1.0 - xi_2d) / decay_len)
    return softening  # (N, n_grid), multiply elementwise into J_xi
```
Apply it in exactly one place — the torsion family's training/inference calls only (do NOT touch
`geometry_weight_fields` in the modal file; modal torsion is not broken, leave it alone):
```python
# In train_multimode_multifamily_buckling and infer_multimode_buckling_one, torsion path only:
I_weak_xi, I_strong_xi, A_xi, J_xi, Jp_xi, r0sq_xi = geometry_fields_and_r0sq(params_phys, xi_grid)
KAPPA_SV = 0.0  # <-- replace with the fitted value from fit_saint_venant_kappa.py
J_xi_torsion_only = J_xi * saint_venant_tip_softening_field(params_phys, xi_grid, KAPPA_SV)
# pass J_xi_torsion_only (NOT J_xi) into the torsion-family train_family_buckling /
# _ritz_cleanup_family calls specifically; leave J_xi unmodified everywhere else
# (weak/strong don't use J_xi at all, so this only touches the torsion path).
```
Then retrain only the torsion-buckling family (copy `run_retrain_torsion_cw.py` as a template,
swap the Cw call for the softening-field call), and re-run the same real-HPC comparison used in
Section 4.1 to confirm generalization to modes 2-5 (note: `BUCKLING_README.md` §8 documents
modes 2-5 as a weighted-average-of-the-field read rather than independent physics, so a smaller
improvement there than at mode 1 is expected and should be reported as such, not treated as a
failure of the fit).

### 4.3 When to stop and report the limitation instead

Attempt Section 4.2 once — it's cheap (a closed-form fit before any retraining) — but do not
iterate further with additional candidate correction terms if it doesn't close the gap.
`BUCKLING_README.md` §8 already rigorously ruled out Cw and showed the untapered degenerate
eigenproblem behavior is exact, not approximate; curve-fitting more free parameters against only
5 geometries / 22 data points risks fitting noise, not physics.

**If Section 4.2 doesn't pan out, use this paper-ready limitations-section language instead of
forcing a fix:**

> "The torsional-buckling family exhibits a 142.8% mean absolute error against real
> high-fidelity FE data (113.6% excluding one outlier geometry), which we were unable to close
> within the reduced-order 1D beam-theory framework. We show analytically that the pure
> Saint-Venant torsional-buckling formulation is exactly degenerate for an untapered member and
> becomes analytically ill-posed as a genuine eigenvalue problem once taper is introduced,
> collapsing to a prediction of the weakest local cross-section along the member. Real FE data
> shows the true 3D solid buckles torsionally at loads below even this theoretical floor on
> every geometry tested, consistent with a local 3D stress-concentration effect at the tapered,
> load-bearing tip that no order of 1D beam theory captures; a physically-motivated
> warping-constant correction (Vlasov thin-walled theory, inapplicable in magnitude to these
> compact sections) was tested and found to worsen agreement (251.1% mean error), confirming
> this is not a warping-stiffness gap. We report this torsional-buckling result as an open
> limitation of the reduced-order surrogate rather than force an unphysical fit to close it."

### 4.4 Explicit numeric pass/fail criteria

- **Section 4.1 (Cw re-verification):** pass if `mean_abs_pct_err_new_cw` ≈ 251.14 (±5%) and
  `_excl_outlier` ≈ 133.83 (±5%) reproduce; otherwise treat as unverified.
- **Section 4.2 (Saint-Venant fit):** the closed-form fit (Step 4.2a) is worth wiring into the
  network (Step 4.2b) only if the fitted-kappa residual mean-sq-rel-err corresponds to a
  mode-1 error materially below 113.6% — target **< 50%** mode-1 error as the bar for
  "worth retraining," since anything less than roughly half the current error isn't a
  meaningful enough improvement to justify the retrain and re-verification cost.
- **After Step 4.2b retrain (if attempted):** mode-1 real-HPC error **< 50%** confirms success
  for that mode; modes 2-5 are expected to improve less (per the weighted-average caveat above)
  — report their actual post-fix numbers rather than requiring them to hit the same bar.
- **If Section 4.2 is not attempted or fails either gate:** use the Section 4.3 language and
  mark this cell as an honest, reported limitation rather than a pending fix.

---

## 5. Post-fix synthesis regeneration (run LAST, after Sections 1-4 are all resolved)

Per `_shared_reference/reports/SYNTHESIS_STATUS_2026-08-24.md`, these downstream reports are
stale and must be regenerated in this order once the fixes above land:

1. Regenerate `timing_ledger.csv`/`timing_ledger_summary.md` from the completed one-by-one HPC
   CSVs (`{01_1D_Beam,02_2D_Tapered_Beam,03_3D_Solid}/fem_hpc/one_by_one/one_by_one_*.csv`) —
   this replaces the old quantized/batched-sweep timing numbers. Confirm all 6 files
   (1D-modal, 1D-buckling, 2D-modal, 2D-buckling, 3D-modal, 3D-buckling one-by-one CSVs) are
   present and complete first (Section 1.4 above covers the 3D-buckling one specifically).
2. Decide the reported 2D-Modal-PINN checkpoint (v6, if Section 2's gates pass; otherwise v3
   remains the reported mode-1-only result) and the reported 2D-Buckling-PINN checkpoint (v3
   from Section 3, if its gates pass).
3. Regenerate `modal_cross_fidelity_comparison.csv` and `buckling_cross_fidelity_comparison.csv`
   against whichever checkpoints were decided in step 2.
4. Re-run the MAC-matrix generator against the same decided checkpoints (produces
   `mac_matrices_2d_v6.json` and, for buckling, whatever the 2D-buckling MAC equivalent is if
   one exists — check `_shared_reference/reports/` for the generator script's naming
   convention).
5. Update `PLOTS_AND_RESULTS_CATALOG.md`'s narrative sections for every cell touched by
   Sections 2-4 above, including the 3D-buckling-torsion correction from Section 4.0 (this
   catalog currently has no torsion-family-specific narrative distinguishing modal from
   buckling — add one).
6. Only after all of the above: update `PAPER_DRAFT_v2.md`/`.docx` — buckling leads per the
   project's own gap analysis, the fidelity-ladder comparison is the methodological backbone,
   the corrected 2D-Modal/2D-Buckling numbers (or, if the fixes didn't clear their gates, the
   honestly-reported unresolved status) go into the results tables, and the Section 4.0
   correction language goes wherever the torsion result is currently discussed.

Do not skip straight to step 6 — every prior step's output is a stated input to the next paper
section, per the project's own three-way-validation and honesty-clause conventions already
established in `All_Runs_2.0_Plan.md` §6.
