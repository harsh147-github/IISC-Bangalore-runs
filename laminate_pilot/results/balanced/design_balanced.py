"""Phase 2.2: the existing operator design search (src/design.py, unchanged) restricted to balanced stacks,
for V2 full seeds 0-2 at all four load levels, then FE (64x32, 32x16), sine Ritz and Ritz P=20 re-checks exactly as
src.design.verify does them. Restriction by wrapping: while the search runs, stacks.xi_of returns only the plates
that contain at least one balanced stack; afterwards the plate index is mapped back and each plate is represented by a
balanced stack of that plate (identical stiffness, so identical w and f1; the ply failure index uses the balanced stack).
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import design, stacks, truth  # noqa: E402
from src.config import CFG, RUNS  # noqa: E402
from src.train import load_model  # noqa: E402

OUTDIR = ROOT / "results" / "balanced"
LIM = CFG["design"]["frozen"]
W_LIM, F_MIN = LIM["w_lim"], LIM["f_min"]
ORIG_XI, ORIG_UNIQUE = stacks.xi_of, stacks.unique_plates
BAL = {}


def balanced_info(n):
    if n not in BAL:
        keys, reps, inv = ORIG_UNIQUE(n)
        codes = stacks.all_codes(n)
        ok = (codes == 1).sum(1) == (codes == 2).sum(1)
        plates, first = np.unique(inv[ok], return_index=True)
        rep_codes = reps.copy()
        rep_codes[plates] = codes[ok][first]        # a balanced stack for every balanced plate
        BAL[n] = (plates, rep_codes)
    return BAL[n]


def xi_balanced(n):
    return ORIG_XI(n)[balanced_info(n)[0]]


def unique_balanced(n):
    keys, reps, inv = ORIG_UNIQUE(n)
    return keys, balanced_info(n)[1], inv


def write(path, rows):
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


def main():
    table = truth.load_truth()
    true_bal = {r["lambda"]: r for r in csv.DictReader(open(OUTDIR / "balanced_optima.csv"))}
    rows, checks = [], []
    for seed in (0, 1, 2):
        model, head = load_model(RUNS / f"V2_full_s{seed}"), load_model(RUNS / f"FREQ_full_s{seed}")
        for lam in CFG["design"]["lambda_ladder"]:
            stacks.xi_of = xi_balanced
            try:
                res = design.search(model, head, W_LIM, F_MIN, lam)
            finally:
                stacks.xi_of = ORIG_XI
            true_n = int(true_bal[str(lam)]["balanced_plies"])
            row = {"variant": "V2", "run": "D1", "seed": seed, "lambda": lam, "true_balanced_plies": true_n,
                   "found_plies": None if res["n"] is None else 2 * res["n"], **res}
            if res["n"] is not None:
                full_plate = int(balanced_info(res["n"])[0][res["plate"]])
                row["plate"] = full_plate
                stacks.unique_plates = unique_balanced
                try:
                    v = design.verify(res["n"], full_plate, W_LIM, F_MIN, lam)
                finally:
                    stacks.unique_plates = ORIG_UNIQUE
                row["regret_plies"] = row["found_plies"] - true_n
                row["fe_feasible"] = v["fe_feasible"]
                nb = v["half_stack"].split()
                row["balanced_check"] = nb.count("45") == nb.count("-45")
                checks.append({"variant": "V2", "run": "D1", "seed": seed, "lambda": lam, **v})
            rows.append(row)
            print(json.dumps(row), flush=True)
    write(OUTDIR / "design_balanced_runs.csv", rows)
    write(OUTDIR / "design_balanced_verification.csv", checks)


if __name__ == "__main__":
    main()
