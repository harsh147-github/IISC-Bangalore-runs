# Laminate neural-operator pilot: formulation from scratch

Dec 8, 2026 · @Harsh

## 1. What the pilot answers

The pilot's headline question, as set in the supervisor's note: can we find the lightest feasible lay-up under an unfamiliar load distribution? Material, planform and ply thickness are fixed, so rotating plies changes stiffness but cannot save a gram; only the ply count saves mass, so ply count varies together with the stacking sequence. The supporting question is whether a neural operator can trained on a few thousand Ritz solutions of one fixed laminated plate predict deflection and ply stresses for lay-ups and load fields it has never seen, accurately enough to find the lightest feasible lay-up, and after how many queries does it pay for itself against the Ritz solver it was trained on?

This is the pilot your supervisor's note asked for: lightest feasible lay-up with a variable ply count, load field in and deflection out, a deflection limit and a first-frequency floor checked by Ritz, held-out lay-ups and loads, an independent check of the optimum, and a break-even query count. No large dataset is needed.

### What carries over from the isotropic papers

The weak-form PIELM papers (CMAME, then IJNME) and the EABE damping follow-on all used the same core idea: write the total energy of the structure, expand the unknown field in a set of shape functions that already satisfy the fixed (essential) boundary conditions, and turn the energy into small matrices (stiffness K and mass M). That is the Ritz method. Everything here reuses that idea.

### What changes for an orthotropic laminate

| Item | Isotropic plate (earlier papers) | Symmetric laminate (this pilot) |
| --- | --- | --- |
| Bending stiffness | one number, D = E h³ / 12(1−ν²) | six numbers D11, D12, D22, D66, D16, D26 (the D matrix) |
| Directional behaviour | same in every direction | stiff along fibres, soft across them |
| Bending–twisting coupling (D16, D26) | zero | not zero for any lay-up with ±45° plies, even when balanced |
| Exact series solution (Navier) | available for simply supported edges | only when D16 = D26 = 0 (cross-ply); otherwise Ritz or FE is needed |
| Stress through the thickness | one linear profile | jumps at every ply interface because each ply has its own stiffness |
| Design variables | thickness | ply count and the angle of every ply (stacking sequence) |

The last two rows are why this is a real step up. Stresses must be recovered ply by ply (section 3), and the design space is discrete and huge (section 4).

### The one-line answer to "how can it handle loads it has never seen?"

The plate problem here is linear: double the pressure and every deflection and stress doubles, and the response to two loads added together is the sum of the two responses (superposition). A neural operator that is built to respect that linearity (section 6) needs to learn only how the plate responds to a set of basic load shapes; every other load, at any magnitude and in any direction or pattern made from those shapes, follows exactly. A generic network that does not respect linearity has no such guarantee, and the pilot measures the difference. The same linearity is also what makes the classical solver extremely hard to beat, which section 7 states plainly.

## 2. The fixed test plate

One plate is used for every run in the pilot: a 0.5 m × 0.25 m rectangular carbon/epoxy laminate, simply supported on all four edges, with a symmetric stack of 6 to 20 plies drawn from four angles. Nothing in this table changes between data generation, training, testing and verification.

| Item | Fixed value | Why this value |
| --- | --- | --- |
| Plate size a × b | 0.5 m × 0.25 m (aspect ratio 2) | Aspect 2 breaks the symmetry of a square plate, so 0° and 90° plies play different roles and the stacking order matters. |
| Edges | Simply supported on all four (deflection w = 0, bending moment normal to the edge = 0) | Only w = 0 has to be built into the shape functions; the moment condition comes out of the energy on its own. For cross-ply stacks the exact Navier series exists, which gives a truth that is independent of our code. |
| Ply material | Carbon/epoxy, T300/5208-type: E1 = 181 GPa, E2 = 10.3 GPa, G12 = 7.17 GPa, ν12 = 0.28, density 1600 kg/m³ | Textbook values (Jones, Mechanics of Composite Materials) that every reader can check. E1/E2 ≈ 17.6 gives strong directionality, so lay-up really matters. |
| Ply thickness | 0.125 mm | Standard prepreg thickness; 6 to 20 plies gives h = 0.75 to 2.5 mm. |
| Ply angles allowed | 0°, +45°, −45°, 90° | The four angles used in industry practice. Free ±45 placement keeps D16 and D26 non-zero, which is the hard case where no closed form exists. |
| Stacking | Symmetric about the mid-plane, half-stack of n = 3 to 10 plies, so 6 to 20 plies in total | Symmetry makes the coupling matrix B zero, so bending separates from stretching and one 3×3 matrix D governs the problem. It is also how real panels are laid up. |
| Number of distinct lay-ups | About 1.4 million (the sum of 4^n for n = 3 to 10) | Small enough to check every one by Ritz, so the true lightest lay-up is known and not estimated. |
| Plate theory | Classical (Kirchhoff) thin plate, transverse shear ignored | Smallest span-to-thickness ratio is b/h = 100. Shear would change the deflection by a few percent for the most angle-dominated stacks; since the operator and the reference share the same model, the comparison stays fair. This is a stated limit, not a hidden one. |
| Loads | Transverse pressure q(x, y) only, any sign | In-plane loads do not bend a symmetric laminate (B = 0), so they are a separate extension. |

### Why not a bigger or more realistic case

A pilot has to be decisive. With one geometry and one material, any difference between methods comes from the method and not from the case. The size of the space (1.4 million lay-ups) is large enough that a search is meaningful and small enough that exhaustive enumeration gives the exact answer to compare against.

### Two numbers every test must reproduce

These come from a prototype Ritz solver written while preparing this document, converged at 16 terms per direction. They become unit tests in the coding file.

| Laminate | Load | Centre deflection | First frequency |
| --- | --- | --- | --- |
| \[0/90\]₃ₛ symmetric (12 plies), cross-ply | uniform 5 kPa | 12.2332 mm (Navier series gives 12.2332 mm) | 81.8964 Hz (Navier gives 81.8964 Hz) |
| \[45/−45/0/90\]₃ₛ (24 plies), D16 ≠ 0 | uniform 5 kPa | 1.17686 mm (no closed form; needs an independent FE check) | 186.212 Hz |

With the 6×6 = 36-term basis the cross-ply deflection already agrees with Navier to 0.02%, and with 8×8 to 0.0005%. Even the 24-ply angle-ply case is converged to about 4 digits at 36 terms.

## 3. Composite mechanics: from one ply to deflection, frequency and stress

The chain is: one ply (stiffness matrix Q) → rotate it to the plate axes (Qbar) → stack the plies (ABD matrix) → write the plate energy → expand the deflection in shape functions (Ritz) → solve a small linear system. Each step is explained below with the term in brackets.

### 3.1 One ply

A single ply is a stack of parallel fibres in resin. It is stiff along the fibres (direction 1) and soft across them (direction 2). A material like this, with different stiffness along three perpendicular directions, is called orthotropic. In a thin plate under in-plane stress (plane stress) its stress–strain law in the ply's own axes uses the reduced stiffness matrix Q:

```latex
\begin{bmatrix}\sigma_1\\ \sigma_2\\ \tau_{12}\end{bmatrix} = Q \begin{bmatrix}\varepsilon_1\\ \varepsilon_2\\ \gamma_{12}\end{bmatrix},\qquad
Q=\begin{bmatrix}\dfrac{E_1}{1-\nu_{12}\nu_{21}} & \dfrac{\nu_{12}E_2}{1-\nu_{12}\nu_{21}} & 0\\ \dfrac{\nu_{12}E_2}{1-\nu_{12}\nu_{21}} & \dfrac{E_2}{1-\nu_{12}\nu_{21}} & 0\\ 0&0&G_{12}\end{bmatrix},\quad \nu_{21}=\nu_{12}\frac{E_2}{E_1}
```

### 3.2 Rotating the ply to plate axes

A ply at angle θ to the plate x-axis has stiffness in plate axes Qbar = T⁻¹ Q R T R⁻¹, where T is the stress rotation matrix with m = cos θ, n = sin θ, and R = diag(1, 1, 2) converts tensor shear strain to engineering shear strain:

```latex
T=\begin{bmatrix} m^2 & n^2 & 2mn\\ n^2 & m^2 & -2mn\\ -mn & mn & m^2-n^2\end{bmatrix},\qquad \bar Q(\theta)=T^{-1}\,Q\,R\,T\,R^{-1}
```

For a ply that is not at 0° or 90°, Qbar has non-zero entries Q16 and Q26. These couple stretching to shearing, and they are why a ±45° ply behaves so differently from a 0° ply. Unit test: Q16 = Q26 = 0 at 0° and 90°.

### 3.3 The laminate: ABD matrix and the D matrix

Stacking N plies with interfaces at heights z0 = −h/2, …, zN = +h/2 gives the three laminate stiffness matrices A (stretching), B (stretching–bending coupling) and D (bending):

```latex
A=\sum_k \bar Q_k (z_k-z_{k-1}),\quad B=\tfrac12\sum_k \bar Q_k (z_k^2-z_{k-1}^2),\quad D=\tfrac13\sum_k \bar Q_k (z_k^3-z_{k-1}^3)
```

For a symmetric stack B = 0 exactly. The code builds the full ABD matrix and asserts that B is zero to machine precision, then uses only D. The six independent entries are D11, D12, D22, D66, D16, D26. The bending moments per unit width are M = D κ, where κ is the curvature vector.

Because each ply sits at a different height, the plies far from the mid-plane contribute most (z³ weighting). Putting 0° plies on the outside gives high bending stiffness along x; putting 90° plies on the outside gives it along y. That is the whole reason stacking order matters even when the ply count and angle mix are the same.

### 3.4 A shortcut that matters later: lamination parameters

With the standard invariants of the ply (U1 to U5, computed once from Q), every D entry is a linear function of four numbers that describe the stack, the lamination parameters ξ1 to ξ4, and of h³:

```latex
D_{11}=\tfrac{h^3}{12}(U_1+\xi_1U_2+\xi_3U_3),\quad D_{22}=\tfrac{h^3}{12}(U_1-\xi_1U_2+\xi_3U_3),\quad D_{12}=\tfrac{h^3}{12}(U_4-\xi_3U_3)\\
D_{66}=\tfrac{h^3}{12}(U_5-\xi_3U_3),\quad D_{16}=\tfrac{h^3}{12}(\tfrac12\xi_2U_2+\xi_4U_3),\quad D_{26}=\tfrac{h^3}{12}(\tfrac12\xi_2U_2-\xi_4U_3)\\
\xi_{(1,2,3,4)}=\sum_k w_k\,[\cos2\theta_k,\ \sin2\theta_k,\ \cos4\theta_k,\ \sin4\theta_k],\quad w_k=\frac{4\,(z_k^3-z_{k-1}^3)}{h^3}
```

U1 = (3Q11 + 3Q22 + 2Q12 + 4Q66)/8, U2 = (Q11 − Q22)/2, U3 = (Q11 + Q22 − 2Q12 − 4Q66)/8, U4 = (Q11 + Q22 + 6Q12 − 4Q66)/8, U5 = (Q11 + Q22 − 2Q12 + 4Q66)/8. These formulas were checked against the direct sum of section 3.3 and agree to machine precision.

Two consequences, both important. First, every one of the 1.4 million lay-ups reduces to only h and three numbers (ξ4 = 0 for the angle set 0, ±45, 90 because sin 4θ = 0 at all four). Second, the plate stiffness matrix is then an exact affine function of those numbers, so a classical solver can precompute everything once. Section 7 explains why this makes the baseline very strong.

### 3.5 Plate energy and the Ritz method

For a thin plate the curvature vector is κ = \[−w,xx, −w,yy, −2 w,xy\]. The strain energy, kinetic energy and work of the pressure q are:

```latex
U=\tfrac12\int_\Omega \kappa^{T} D\,\kappa \,dA,\qquad T=\tfrac12\,\rho h\int_\Omega \dot w^{2}\,dA,\qquad W=\int_\Omega q\,w\,dA
```

The equilibrium shape is the one that makes U − W as small as possible (principle of minimum potential energy). Ritz does this by writing the deflection as a sum of known shape functions with unknown weights, then finding the weights:

```latex
w(x,y)=\sum_{i=1}^{P}\sum_{j=1}^{P} c_{ij}\,\phi_i(x)\,\phi_j(y),\qquad \phi_i(x)=(1-\xi^2)\,P_{i-1}(\xi),\ \ \xi=\tfrac{2x}{a}-1
```

Pᵢ is the Legendre polynomial of degree i. The factor (1 − ξ²) makes w zero on every edge automatically, which is the simple-support condition. The matrices are:

```latex
K_{(ij),(kl)}=\sum_{p,q=1}^{3} D_{pq}\int_\Omega B_p^{ij}\,B_q^{kl}\,dA,\quad B^{ij}=\big[\,-\phi_i''\phi_j,\ -\phi_i\phi_j'',\ -2\phi_i'\phi_j'\,\big]\\
M_{(ij),(kl)}=\int_\Omega \phi_i\phi_j\phi_k\phi_l\,dA,\qquad f_{ij}=\int_\Omega q\,\phi_i\phi_j\,dA
```

The integrals are done once with Gauss–Legendre quadrature (P + 8 points per direction, which is exact for the polynomial parts). Then:

```latex
\textbf{Static:}\ \ K\,c=f\qquad\qquad \textbf{Free vibration:}\ \ K\,c=\omega^2\,\rho h\,M\,c,\quad f_1=\frac{\omega_{\min}}{2\pi}
```

Since the basis is not exact, the computed plate is slightly too stiff, so the computed deflection is a little too small and the computed frequency a little too high, and both approach the truth from that side as P grows. This gives a clean convergence test: raise P until the answer stops changing in the fifth digit.

The connection with your earlier papers is direct: the isotropic work used the same energy with one scalar D; here D becomes the 3×3 matrix, which also brings in the mixed derivative term w,xy through D16 and D26.

### 3.6 Ply stresses from the deflection

Once c is known, curvatures come from differentiating w, and the stress in ply k at height z (measured from the mid-plane) in plate axes is σ = Qbar\_k κ z. Rotating with T gives the stress along and across the fibres, which is what failure criteria need:

```latex
\sigma^{(k)}_{xy}(x,y,z)=\bar Q_k\,\kappa(x,y)\,z,\qquad \sigma^{(k)}_{12}=T_k\,\sigma^{(k)}_{xy}
```

Stresses jump at every ply boundary, because Qbar changes from ply to ply even though strain varies smoothly. For the pilot we record the in-plane stress at the top and bottom face of every ply, and the maximum-stress failure index of each ply (stress divided by the strength in that direction; strengths: Xt = 1500 MPa, Xc = 1500 MPa, Yt = 40 MPa, Yc = 246 MPa, S = 68 MPa). Interlaminar shear and normal stress are outside classical theory and are not claimed.

### 3.7 What the Ritz solver is, in one sentence

A linear map from the load q and the six D entries to the weights c, which is c = K(D)⁻¹ f(q). The next sections build everything on that structure.

## 4. The design problem: the lightest feasible lay-up

The design question is: which symmetric stack has the fewest plies (and so the lowest mass, since all plies weigh the same) while still passing two checks, one on stiffness under load and one on vibration?

```latex
\min_{s}\ \ N(s)\qquad \text{subject to}\qquad \max_{q\in\mathcal{Q}_{design}}\ \max_{x,y}|w(x,y;s,q)| \le w_{lim},\qquad f_1(s)\ \ge\ f_{min}
```

Here s is the stack (the angle of each ply in the half-stack, plus the half-stack length n), N = 2n is the ply count, Q\_design is a fixed set of design pressure fields, w\_lim is the deflection limit and f\_min the floor on the first natural frequency (the lowest frequency at which the plate vibrates freely, which must stay above the frequency of whatever excites it).

### Why the problem is awkward for gradient methods

The ply count and each ply angle are discrete choices, so there is no gradient to follow. Stiffness does not change smoothly when a ply moves from outer to inner position, and feasible and infeasible stacks sit next to each other. This is why enumeration plus a fast surrogate is a natural fit, and why the exhaustive Ritz sweep is a trustworthy reference.

### How the search is organised

Because the objective is the ply count, the search goes n = 3, 4, 5, … and stops at the first n for which any stack is feasible. At each n there are 4^n stacks. The operator is used to screen them: it scores all 4^n stacks for every design load, the best few hundred by predicted margin are re-checked with the Ritz solver, and the first one that passes the check is accepted. If the operator wrongly rejects the only feasible stack, the search will go to a heavier n; that failure is exactly what the pilot measures (the regret, section 8).

### Provisional limits (frozen before training)

A 150-sample random-stack prototype, run with loads four times the final design loads (so its deflections are 4 times the final ones), gave, at 14 plies, a smallest worst-case deflection of 3.95 mm and a first frequency of 57 to 135 Hz; at 16 plies, 2.66 mm and 79 to 154 Hz. The provisional constraint set below was picked so the optimum lands mid-range, where both constraints and the ply count all bite:

| Quantity | Provisional value | Freeze rule |
| --- | --- | --- |
| Deflection limit w\_lim | 1.0 mm over the design load set | After the exhaustive Ritz sweep, adjust so the true optimum has 12 to 16 plies and 1% to 10% of stacks at that ply count are feasible. |
| First-frequency floor f\_min | 90 Hz | Same rule. Freeze both values, write them to config, and never change them after seeing any operator result. |
| Design load set Q\_design | 3 loads: uniform 1.25 kPa; a 5 kPa Gaussian patch (centre 0.35, 0.08 m, spread 40 mm); a −5 kPa patch (centre 0.15, 0.18 m, spread 50 mm). Add 17 random held-out loads (section 5) for the final study, so 20 in total. | Loads are drawn once with a fixed seed. |

The frequency floor is independent of the load, so it is computed directly from K and M. The deflection limit uses the worst case over the whole design load set, which is where the neural operator is actually asked to generalise.

### Optional second constraint, kept off the critical path

A ply-wise maximum-stress failure index below 1 with a safety factor can be added as a third constraint. It is reported as a prediction target in every run (section 3.6), but the headline optimum uses only the deflection and frequency constraints requested in the brief. Claude Code should log the first-ply failure index for the optimum found, so the answer “does the lightest stack also survive stress?” is available.

## 5. How the data is generated

The data are not measurements. Every training example is a Ritz solution (section 3.5) computed for one lay-up and one pressure field. This is the standard way to train a neural operator when the physics is known: the solver plays the role of the experiment, and the point of the pilot is to find out how much of that solver's behaviour the network can absorb.

### 5.1 What one example contains

| Field | Shape | Meaning |
| --- | --- | --- |
| Lay-up code | half-stack of n angles, padded to 10 with a “none” token; plus n | The input that describes the stack. Also stored: h and ξ1, ξ2, ξ3 for the classical baseline. |
| Load field q | 32 × 16 values of pressure at cell centres | The input that describes the loading (512 numbers). |
| Reference weights c | 12 × 12 = 144 numbers | Ritz solution at P = 12, treated as the ground truth. |
| Deflection w | on a 33 × 17 grid | Computed from c. |
| Curvatures κ | 3 × 33 × 17 | Computed from c by exact differentiation of the basis. |
| First frequency f1 | one number | Depends on the lay-up only, not on the load. |
| Ply stresses and failure index | per ply, top and bottom, on the grid | Computed from κ and Qbar\_k (section 3.6). |

### 5.2 Why data is cheap here, and how to exploit it

Because the problem is linear, for one lay-up the matrix K is factorised once (about a millisecond) and every extra load only needs a back-substitution (microseconds). So the data set is built as a table of lay-ups × loads: for each lay-up, many loads share one factorisation. This also gives a clean split: lay-ups and loads can be held out independently.

### 5.3 Training load family

A load is a sum of one to four Gaussian pressure patches with random centre (anywhere on the plate), random spread (30 to 120 mm) and random amplitude (0.25 to 5 kPa) with a random sign. A random sign is how a reversed load direction enters. In 30% of samples a smooth random field built from cosines up to mode 4 × 4 is added. Orientation (where the patch sits and which way the pressure points) varies freely.

### 5.4 Held-out load families (never in training)

| Name | What it is | What it tests |
| --- | --- | --- |
| H1 magnitude | The training family scaled by 3 (amplitudes up to 15 kPa) | Magnitude outside the training range. A linear plate must respond exactly in proportion. |
| H2 sign | Every training-family load multiplied by −1 | Reversed direction of the pressure. |
| H3 narrow | Patches with spread 8 to 20 mm (finer than any training load) | Spatial detail beyond what training covered; the hardest honest test. |
| H4 strips | A strip of pressure 15 mm wide, at a random angle across the plate | A load pattern with a direction in the plane, unlike any patch. |
| H5 ramp | A linearly varying pressure whose gradient points in a random plan direction | A smooth, global pattern of a different kind. |
| H6 high mode | A cosine pattern at mode 6 to 8 | Pattern of a spatial frequency above the training maximum. |

The phrase “load direction” is used in two ways and the pilot separates them. A pressure pushing the plate the other way (H2) is reversed sign. A pattern with a directional orientation in the plane of the plate (H4, H5) is a rotated spatial pattern. Pressure that is tilted so that it also pushes sideways would need in-plane loads and a membrane model; that is outside this pilot and is said so plainly.

### 5.5 Sizes and splits

| Split | Lay-ups | Loads | Samples | Purpose |
| --- | --- | --- | --- | --- |
| Train | 2,000 random stacks, n = 3 to 9, outside the ξ1 ≥ 0.3 region | 40 per stack, training family | 80,000 | Fit the operator. |
| Validation | 200 other stacks | 10 per stack, training family | 2,000 | Pick epochs and hyper-parameters; early stop. |
| Test A (in-distribution) | 500 other stacks (same region as training) | 20 per stack, training family | 10,000 | Baseline accuracy. |
| Test B (new lay-ups) | 200 stacks each from B1 (n = 10) and B2 (ξ1 ≥ 0.3), see section 8 | 20 per stack, training family | 4,000 | Lay-up generalisation. |
| Test C (new loads) | 200 stacks from the training lay-up family | 20 per stack for each of H1 to H6 | 24,000 | Load generalisation. |

The random stacks are drawn stratified over n so that every ply count from 6 to 20 appears in about equal numbers; a plain random draw would be dominated by the heaviest stacks, since 4^10 is 64 times more than 4^7.

### 5.6 Cost to record

Claude Code must time, with the same hardware and single-core settings, (a) one full Ritz solve with P = 12 (lay-up and load given), (b) one back-substitution with a cached factorisation, (c) generation of the whole data set. These are the numbers the break-even calculation in section 8 uses. In the prototype one full P = 8 solve with eigenvalue took about 2.4 ms in plain Python.

## 6. The neural operator (DeepONet) from scratch

### 6.1 What an operator is, and why not an ordinary network

An ordinary neural network (regression model) maps a short list of numbers to another short list. Here the input is a whole pressure field q(x, y) and a lay-up, and the output is a whole deflection field w(x, y). A map from functions to functions is called an operator, written G: (s, q) → w. A neural operator is a network built to learn such a map, so that one trained model answers for any new load field without re-training. This is different from a physics-informed neural network (PINN), which solves one load case per training run.

### 6.2 DeepONet in one equation

The deep operator network (DeepONet) rests on a theorem of Chen and Chen (1995): a continuous operator can be approximated by a sum of products of two kinds of functions. One kind depends only on the input function and is produced by a branch network. The other depends only on the position (x, y) where we want the answer and is produced by a trunk network:

```latex
w(x,y)\ \approx\ B(x,y)\ \sum_{k=1}^{p} b_k(s,q)\ t_k(x,y)\ +\ b_0,\qquad B(x,y)=(1-\xi^2)(1-\eta^2)
```

The branch outputs p numbers b\_k from the lay-up s and the pressure q (sampled at 512 sensor points, plus a short code for the stack). The trunk outputs p functions t\_k at each point. The weights b\_k are the amplitudes and the trunk functions are the learned shapes, which is the same idea as Ritz with c\_ij and φ\_iφ\_j. The factor B(x,y) forces w = 0 on all four edges exactly, so no boundary-loss term is needed (a hard boundary condition). Here ξ and η are the plate coordinates mapped to \[−1, 1\].

### 6.3 The four models compared

| Model | Branch (how amplitudes depend on the load) | Trunk | Trained with |
| --- | --- | --- | --- |
| V0 Vanilla DeepONet | b = MLP(\[q, s\]): free nonlinear function of the load | MLP on (x, y), 4 layers × 128, tanh | Labels (Ritz solutions) |
| V1 Load-linear DeepONet | b = V diag(g(s)) U q, with U (R × 512) and V (p × R) learned matrices and g(s) an MLP of the lay-up; no bias in q | Same as V0 | Labels |
| V2 Ritz-trunk operator | c = (12/h³) Ghat(s) B q, where B (144 × 512) is the exact load-projection matrix and Ghat(s) is a learned 144 × 144 matrix (MLP of ξ1, ξ2, ξ3 or of the stack code) | Fixed: the exact Ritz basis φ\_iφ\_j | Labels |
| V3 Energy-trained V2 | Same architecture as V2 | Same | No labels: the energy of section 6.5 |

The differences are the point of the pilot. V0 has no built-in knowledge that the plate is linear. V1 has linearity in the load built in but learns the load–shape relation. V2 builds in both linearity and the exact way a load turns into a force vector, and learns only how the lay-up sets the compliance. V3 is V2 trained without any solver output, using only the physics, as in your Ritz and PIELM papers and the physics-informed DeepONet of the reference paper.

### 6.4 Why the load-linear structure can generalise to new magnitudes and directions

Plate bending under small deflection is linear. That gives two exact facts for any model that obeys them: scaling (G(αq) = α G(q), so a load three times larger, or reversed, gives exactly three times, or minus, the response) and superposition (G(q1 + q2) = G(q1) + G(q2)). V1, V2 and V3 satisfy both exactly by their construction, whatever the training data was. V0 does not; it may learn them approximately inside the training range but has no reason to hold outside it. That is the “physics must be so strong” part of the brief, and it is concrete: it is the linearity of the problem, put into the network by design.

What this does not give for free, and the document is clear about it:

- V1 still has to learn U from the loads it saw. Load shapes that are far outside the span of training loads (very narrow patches, high-mode patterns) excite directions in U that were never trained. Expect V1 to degrade there, and V0 to degrade more. That is the test H3 and H6.
- V2 and V3 take the load through the exact projection B, so shape, direction and magnitude of the load are handled exactly up to the Ritz resolution (12 × 12 terms) and the 32 × 16 sensor grid. Loads with content finer than that grid are aliased; this is a limit of the sensor representation, not of the network. A narrow load below the grid cell is not represented at all, so H3 uses spread ≥ 8 mm (half a cell is 7.8 mm).
- What V2 and V3 learn is the single non-trivial thing: how the compliance matrix K⁻¹ depends on the lay-up. That is a smooth map from three lamination parameters, so it is an easy learning problem, and the reason the pilot is a fair test of the machinery but a weak test of whether a neural operator is needed (section 7).
- Nothing guarantees lay-up generalisation outside the training family. Section 8 measures it.

### 6.5 Training losses

Data loss (V0, V1, V2): the relative error between predicted and reference fields,

```latex
\mathcal{L}_{data}=\frac{\lVert w_\theta-w^{ref}\rVert_2}{\lVert w^{ref}\rVert_2}+\lambda_\kappa\,\frac{\lVert \kappa_\theta-\kappa^{ref}\rVert_2}{\lVert \kappa^{ref}\rVert_2},\qquad \lambda_\kappa=0.3
```

The curvature term matters because stress is a second derivative of w: a network can get w right to 0.1% and still have 5% stress error. For V0 and V1 curvatures come from automatic differentiation of the trunk (tanh is smooth, so second derivatives exist). For V2 and V3 they are exact.

Energy loss (V3): for the Ritz coefficients c\_θ predicted by the network the potential energy is Π(c) = ½ cᵀ K c − fᵀ c. The true c\* minimises it, and the excess over the minimum is exactly the energy norm of the error:

```latex
\Pi(c_\theta)-\Pi(c^{*})=\tfrac12\,(c_\theta-c^{*})^{T}K\,(c_\theta-c^{*})\ \ge 0
```

So Π(c\_θ) itself, which needs only K(s) and f(q), both cheap and known, is a label-free loss with its minimum at the true solution. Normalise by |Π(c\*)| estimated from fᵀ K⁻¹ f on the batch so the loss is O(1). This is the physics-informed variant: no solver run is needed for training, only for testing.

### 6.6 Scaling so the network sees well-behaved numbers

In an earlier PINN of yours, a non-dimensionalisation error produced a 310% error. The same trap exists here: deflection scales as 1/h³, pressure ranges over orders of magnitude, and plate dimensions are small. The rules are:

- Pressure input divided by 5 kPa; lay-up inputs are ξ1, ξ2, ξ3 (range −1 to 1) and n/10.
- Output deflection divided by a reference w\_ref = q\_ref a⁴ / D11\_ref, so values are O(1).
- The h³ dependence is multiplied in analytically: the network predicts the h-independent compliance of the stack and the code multiplies by 12/h³. An ablation turns this off to show what the network would have to learn otherwise.
- A unit test checks that doubling q doubles w and flipping the sign flips w, to 1e-10 relative, for V1, V2, V3.

### 6.7 Training set-up

Adam optimiser, learning rate 1e-3 decaying by cosine schedule to 1e-5, batch 256, 300 epochs, early stopping on the validation set, p = 64 modes for V0 and V1, R = 32. Five random seeds per model; every number in the results is a mean and a spread over seeds. PyTorch, float32 for V0 and V1, float64 for V2 and V3 (the matrix is ill-conditioned for large P and the target accuracy is 1e-4 or better). Training is run by Claude Code, not by this document.

## 7. The strongest classical baseline, and what limits the operator

A neural operator earns its place only if it beats the best classical method given the same inputs and accuracy target. For this plate that method is very strong, and the pilot is built to measure it honestly, not to avoid it.

### 7.1 The baseline: affine Ritz with cached matrices

From section 3.4, K depends on the lay-up only through h and the three numbers ξ1, ξ2, ξ3, and linearly:

```latex
K(s)=\tfrac{h^3}{12}\Big(K_0+\xi_1K_1+\xi_2K_2+\xi_3K_3\Big),\qquad f=B\,q
```

The five matrices K0 to K3 and B (and the mass matrix M) are computed once. After that, each query is: compute ξ from the stack (a short sum), form K (one weighted sum of four small matrices), and solve. With 6 × 6 = 36 terms (0.02% from the exact series for the cross-ply check in section 2), a prototype measured about 17 microseconds per solve for a given load and about 73 microseconds for the first frequency, in plain NumPy on one core. Three further tricks make it stronger still:

- Many stacks share the same ξ (for example, swapping two plies at the same distance from the mid-plane does not matter, and many orderings land on the same three numbers). Deduplicating on (n, ξ) means far fewer than 1.4 million distinct solves. Claude Code must report the count.
- Load cases share a factorisation per stack: each extra load costs a back-substitution only.
- Frequency needs only the lay-up, so it is computed once per distinct (n, ξ) and is independent of the number of loads.

This is the baseline every cost and accuracy comparison in section 8 is made against, called R1. Two weaker references are kept for context: R0 is the naive Ritz solve that rebuilds D and all integrals every time (P = 12, the data-generation solver), and R2 is a Kirchhoff plate finite-element solve on a 64 × 32 mesh, which stands for the kind of solver you would be stuck with in a more complicated geometry.

### 7.2 What this means for the pilot

- The operator cannot be faster than R1 on this plate by a large factor in single-sample use, and may be slower per sample on a CPU. On a GPU, scoring a million stacks in one batch can beat a serial CPU loop, but R1 also vectorises. Expect the honest outcome to be “the operator matches R1 in accuracy and does not beat it in cost”, and the break-even against R1 may be never.
- What the pilot can show is therefore the machinery: that the operator is accurate on new lay-ups and loads, that load-linear structure generalises where the vanilla form does not, that it finds the true optimum, and how its cost compares with R0 and R2, the solvers you would face when the physics is harder (thicker plates, delamination, nonlinear loading).
- A positive result would be for the operator to win where R1 does not exist: when the stiffness is not an affine function of three numbers, or the solver takes seconds, not microseconds. This plate is chosen so the answer is known; the pilot is a calibration of the method, not a claim about complex cases.

### 7.3 Where the load generalisation really comes from

In the Ritz formulation the load enters only through f = B q, an exact linear map that needs no learning. Any statement of the form “the operator handles loads it has never seen” is therefore a statement about linearity plus the sensor resolution, and the physics does the work, not the network. The network's contribution is the lay-up map c = K(s)⁻¹ f. For V0 and V1, where the load map is learned, generalisation to loads of new shape is a genuine learning question, and the held-out loads H1 to H6 measure it. This is stated at the front because a result of “operator generalises to any load” would otherwise be easy to over-read.

### 7.4 Other limits to state in any write-up

| Limit | What it means for claims |
| --- | --- |
| Linear, small-deflection plate | Deflection up to about half the thickness is within the model; under the design loads the thinnest stacks (6 plies, 0.75 mm) deflect several times their thickness, which is geometrically nonlinear in practice, so such stacks are infeasible anyway. The design loads were scaled so a feasible design at about 2 mm thickness deflects 1 mm (w/h about 0.5), inside the linear range. Claude Code must report w/h for every optimum. |
| Thin-plate theory | Ignores transverse shear; a few percent error on deflection for angle-ply stacks relative to a first-order shear theory. |
| Failure and stress | Only ply in-plane stress and a maximum-stress index; no interlaminar stress, no damage. |
| One plate, one material | Conclusions apply to this case. A different aspect ratio, boundary condition or material needs a new run. |
| Sensor resolution | Load content finer than the 32 × 16 grid is not seen by the operator. |

Because the problem is linear, scaling all loads changes the deflections in proportion and nothing else, so the design loads and the limit w\_lim can be rescaled together without changing which stack is optimal. They were set so the optimum has w/h near 0.5 or less, where thin-plate linear theory is a fair model. Claude Code must report w/h at every optimum and flag any above 0.5.

## 8. Hold-out design, independent verification, metrics and break-even

### 8.1 What is held out

A test is only meaningful if the model never saw anything like it. Two separate things are held out, lay-ups and loads, and the two are tested on their own and together.

| Hold-out | Definition | Question it answers |
| --- | --- | --- |
| Unseen stacks | Random stacks not in the training set, ply counts n = 3 to 9 (6 to 18 plies) | Does the operator interpolate between lay-ups it has seen? (Test A) |
| Unseen ply count | All stacks with n = 10 (20 plies), none in training | Does it extrapolate to a heavier laminate? (Test B1) |
| Unseen region of lay-up space | All stacks with ξ1 ≥ 0.3 (outer plies strongly 0°-dominated), none in training | Does it extrapolate in lamination-parameter space, not just in count? (Test B2) |
| Unseen loads | Families H1 to H6 of section 5.4 | Does it hold for new magnitudes, signs, shapes, directions? (Test C) |
| Both at once | B2 stacks with H1 to H6 loads | The worst case. (Test D) |

If the exhaustive search (8.3) shows that the true optimum lies in the ξ1 ≥ 0.3 region, the hold-out region is mirrored to ξ1 ≤ −0.3 before any training starts, so the hold-out never hides the answer. This rule is fixed now and written to the config.

Two operators are trained per variant: a full one on all stacks n = 3 to 10 (used for the main design result, run D1) and a hold-out one on the training region only (used for tests B1, B2, D and the stress-test design run D2, where it must still find the optimum in a region it was not trained on).

### 8.2 Independent verification

The data generator and the operator share one model (thin-plate Ritz). A result can be wrong because of a bug in the Ritz code and still look consistent. So every claim is verified against solvers that do not share that code.

1. Exact series. For 50 random cross-ply stacks (only 0° and 90° plies, so D16 = D26 = 0) the Navier double series gives w and f1 for the uniform load to any accuracy. Required agreement with the P = 12 Ritz reference: 1e-4 relative.
2. Independent discretisation. A conforming bicubic Hermite finite-element plate solver, adapted from the Kirchhoff FE code already in the project (knowledge/PIELM Ite1, 03\_new\_fem\_kirchhoff\_plate) to take the full 3×3 D matrix, run on a 64 × 32 mesh with a mesh-halving check. It covers angle-ply stacks where no exact series exists. Required: w and f1 within 0.5% of the P = 12 Ritz reference on 50 random stacks and on the final optimum, and error falling when the mesh is refined.
3. Different basis. A second Ritz run with a sine-series basis (20 × 20 terms) for the final optimum and its three nearest competitors.
4. Final optimum. The stack returned by the operator-driven search is re-solved by the independent FE solver on all 20 design loads. It counts as feasible only if the FE solver agrees that w\_max ≤ w\_lim and f1 ≥ f\_min. The exhaustive sweep gives the true optimum for comparison.
5. Physics sanity checks on the operator itself: scaling and sign flip (section 6.6), superposition of two random loads to 1e-8, and symmetry (a stack and its mirror image give the same answers because it is symmetric by construction).
6. Anchor test: the two numbers in section 2 are reproduced by the final code before anything else runs.

### 8.3 Ground truth for design: exhaustive search

With the affine baseline, all 1.4 million stacks are checked against all 20 design loads and the frequency floor. Deduplicated on (n, ξ), the work is much smaller. This gives the true lightest feasible stack, the true number of feasible stacks at every ply count, and the true margin of every one, so the operator's regret can be computed exactly and not estimated.

### 8.4 Pre-registered metrics

These are written to a file and committed before any training. A metric or threshold is not changed after results exist; if something unplanned is added, it is labelled exploratory.

| Id | Metric | Definition | Pass line |
| --- | --- | --- | --- |
| M1 | Field error | Relative L2 error of w over the grid, median and 95th percentile over samples | Test A: median ≤ 1%, 95th ≤ 5% for V2, V3; V0 and V1 are reported, with no pass line |
| M2 | Peak deflection error | Relative error of max abs w | Test A: median ≤ 1%, 95th ≤ 3% |
| M3 | Stress error | Relative error of the largest ply maximum-stress index per sample | Test A: median ≤ 3%, 95th ≤ 10% |
| M4 | Frequency error | Relative error of f1 against the P = 12 Ritz reference | Median ≤ 0.5%, max ≤ 2% |
| M5 | Constraint decisions | False-feasible rate (operator says pass, reference says fail) and false-infeasible rate on stacks near the limit (within 20% margin) | False-feasible ≤ 1% |
| M6 | Extrapolation penalty | Median M1 on each of B1, B2, C (per family), D divided by median M1 on A | Reported with no pass line; a ratio above 3 is flagged as degraded |
| M7 | Design regret | (Ply count of operator-found optimum) − (true optimum ply count), after verification by the independent FE solver | Regret = 0 plies is full success; ≤ 2 plies counts as partial; a stack that fails FE verification is a failure whatever its ply count |
| M8 | Search cost | Wall-clock and number of Ritz re-checks needed by the operator-driven search, against exhaustive R1 | Reported |
| M9 | Linearity | Scaling and superposition error | ≤ 1e-8 for V1, V2, V3 |
| M10 | Seed spread | Standard deviation of M1 and M7 across 5 seeds | Reported; any result stated as better than another must exceed 2 standard deviations |

The expected pattern, written down before running: V2 and V3 pass on A, C, and degrade only mildly on B2; V0 degrades on H1 (magnitude) and H3, H6 (spatial detail); V1 holds H1 and H2 exactly (M9) but degrades on H3 and H6. If the outcome differs, the document of results must say so, with the reason, and not move the prediction.

### 8.5 Break-even query count

The operator costs time to build (generating data, training) and then saves time per query when it is cheaper than the solver it replaces. The number of queries at which the saving has repaid the build cost is:

```latex
N^{*}=\frac{C_{data}+C_{train}}{c_{ref}-c_{op}}\qquad (\text{defined only if } c_{op}<c_{ref};\ \text{otherwise never})
```

Here C\_data is the wall-clock time to generate the training set, C\_train the time to train (the longest of the five seeds, a conservative choice), c\_ref the time per query of the reference solver and c\_op the time per query of the trained operator, both at the same accuracy level and on the same hardware. A query is one (stack, load) pair answered with w, peak stress and f1 (the frequency is included in c for the solver and the operator alike).

Claude Code reports N\* against each of R0 (naive Ritz), R1 (affine cached Ritz) and R2 (FE), separately for single-sample use (batch of one, CPU) and for batched use (batch of 10,000, GPU if available), and for the design task, where one query is the screening of a full set of stacks. For V3 (energy-trained, no labels) C\_data is zero for the labels but the cost of the solver runs that make the test sets is not part of the build cost, only the pairs used for training inputs; this is stated in the results.

A result of “N\* = never against R1” is a valid and expected outcome, and it is reported without softening. The result is also reported as a plain statement: at the break-even point the operator pays for itself after N\* queries, and the whole design task involves M queries, so it is worthwhile only if M > N\*.

## 9. Glossary and references

| Term | Plain meaning |
| --- | --- |
| Ply | One thin layer of parallel fibres in resin, 0.125 mm here |
| Orthotropic | Different stiffness along three perpendicular directions: stiff along fibres, soft across |
| Q and Qbar | Ply stiffness matrix in its own axes, and rotated to the plate axes |
| ABD matrix | Laminate stiffness: A for stretching, B for stretching–bending coupling, D for bending |
| Symmetric laminate | Stack that mirrors about its mid-plane; makes B zero |
| Curvature (κ) | How much the plate bends: second derivatives of deflection |
| Ritz method | Approximate the deflection by a sum of shape functions and pick the weights that minimise total energy |
| Lamination parameters (ξ) | Four numbers summarising how plies are spread through the thickness; D is linear in them |
| Operator | A map from a function (the load) to a function (the deflection) |
| DeepONet | Operator network: branch net reads the load, trunk net reads the position, output is their sum of products |
| Superposition | Response to two loads added is the sum of the two responses; true for linear plates |
| Hold-out | Data kept away from training to test generalisation |
| Regret | Extra plies the operator's chosen design has over the true optimum |
| Break-even (N\*) | Number of queries after which time saved equals the build cost |
| First-frequency floor | Minimum allowed lowest natural frequency |

### References

- Jeon, Han, Yoon, Composite Structures 395 (2026) 120743, input-adaptive shear representation with a physics-informed DeepONet (the reference paper; check its exact title in the authors' PDF).
- Jones, Mechanics of Composite Materials, 2nd ed.: ply, ABD and material values.
- Reddy, Mechanics of Laminated Composite Plates and Shells: Navier and Ritz solutions for laminates.
- Lu, Jin, Pang, Zhang, Karniadakis, Nature Machine Intelligence 3 (2021): DeepONet; Chen and Chen, IEEE Trans. Neural Networks 6 (1995): operator approximation theorem.
- Tsai and Hahn, Introduction to Composite Materials: invariants and lamination parameters.
- Your own CMAME, IJNME and EABE weak-form PIELM drafts in the project files: energy formulation and Ritz machinery reused here.
