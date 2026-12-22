"""Phase 2.1: lightest feasible BALANCED stack per load level, from the stored exhaustive sweep (data/truth.npz).
Balanced = number of +45 plies equals number of -45 plies in the half-stack (angle codes 1 and 2).
The sweep stores one row per unique plate; every stack inherits the values of its plate, so nothing is re-solved.
"""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import stacks, truth  # noqa: E402
from src.config import CFG  # noqa: E402

LIM = CFG["design"]["frozen"]
W_LIM, F_MIN = LIM["w_lim"], LIM["f_min"]
RHO, PLY, A, B = CFG["material"]["rho"], CFG["material"]["ply_t"], CFG["plate"]["a"], CFG["plate"]["b"]
ANG = CFG["angles"]


def balanced_mask(codes):
    return (codes == 1).sum(1) == (codes == 2).sum(1)


def best(table, lam, n, only_balanced):
    t = table[f"n{n}"]
    inv = stacks.unique_plates(n)[2]
    codes = stacks.all_codes(n)
    w = truth.worst_w(t, lam)
    m = truth.margin(w, t[:, 2], W_LIM, F_MIN)[inv]
    ok = balanced_mask(codes) if only_balanced else np.ones(len(codes), bool)
    feas = ok & (m >= 0)
    if not feas.any():
        return None
    k = int(np.argmax(np.where(ok, m, -np.inf)))
    p = inv[k]
    return {"plies": 2 * n, "mass_kg": RHO * A * B * 2 * n * PLY, "half_stack": " ".join(str(ANG[c]) for c in codes[k]),
            "worst_w_mm": float(w[p] * 1e3), "f1_Hz": float(t[p, 2]), "feasible_stacks": int(feas.sum()),
            "feasible_stacks_any_balance": int((m >= 0).sum()), "candidate_stacks": int(ok.sum())}


def main():
    table = truth.load_truth()
    rows = []
    for lam in CFG["design"]["lambda_ladder"]:
        out = {"lambda": lam}
        for tag, flag in (("balanced", True), ("unbalanced", False)):
            res = next((best(table, lam, n, flag) for n in stacks.NS if best(table, lam, n, flag)), None)
            for k, v in (res or {}).items():
                out[f"{tag}_{k}"] = v
        rows.append(out)
        print(out, flush=True)
    with open(ROOT / "results" / "balanced" / "balanced_optima.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader(); w.writerows(rows)


if __name__ == "__main__":
    main()
