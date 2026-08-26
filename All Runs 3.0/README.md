# All Runs 3.0

This folder mirrors the local working tree at
`D:\Harsh Sonavane - RA (NMCAD)\Iisc Bangalore\Simulations\All Runs 3.0`.

**Status:** scaffolding only. The actual simulation code, checkpoints, HPC results,
and logs live and run locally (and on the HPC cluster via SSH) — this repo is the
cloud-storage destination they'll be pushed to once the local fixes below are done
and verified. Nothing in this folder has been executed in this cloud session.

## Layout

- `01_1D_Beam/` — 1D beam track.
- `02_2D_Tapered_Beam/` — 2D tapered-beam PINN track (modal + buckling).
  - `pinn/` — PINN library/training scripts (e.g. `parametric_2d_elasticity_pinn_lib.py`,
    `mini_fem_2d.py`, `run_parametric_2d_retrain_v6.py`).
  - `results/` — checkpoints (`model_checkpoints_v3/`, `_v6/`, ...), summaries, MAC matrices.
  - `fem_hpc/` — Abaqus/HPC ground-truth results used to validate the PINN.
- `03_3D_Solid/` — 3D solid PINN track (buckling/torsion).
  - `pinn/`, `results/`, `fem_hpc/one_by_one/` — same conventions as above.
- `geometry/` — shared parametric geometry definitions (e.g. tapered-beam geometry sets)
  used by both the 2D and 3D PINN tracks.
- `_shared_reference/` — cross-track reference code (`buckling_engine.py`) and
  status/synthesis reports (`reports/`).

## Ground rules (see the fix-order doc for full detail)

1. Never touch/cancel/resubmit an HPC job without checking its current status first.
2. Never delete or overwrite an existing checkpoint, log, or results file — every fix
   writes to a new file/checkpoint directory (`_v6`, `_cw`, etc.); old ones stay as the
   "before" baseline.
3. Every fix has an explicit numeric pass/fail gate — don't declare success on a
   qualitative impression.
4. Log failures too, honestly, in the corresponding summary JSON/log.
5. Do not touch the older `All Runs/` or `All Runs 2.0/` folders.

See `_shared_reference/All_Runs_3.0_Fix_Order_for_Claude_Code.md` for the full,
step-by-step fix plan (HPC status check, 2D-Modal PINN fix, 2D-Buckling PINN fix,
3D-Buckling-torsion fix, synthesis regeneration) to be executed locally.
