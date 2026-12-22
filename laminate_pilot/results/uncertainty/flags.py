"""Phase 4: can a wrong "safe" call be flagged? Analysis only, no training.
Plates: the 2,000 near-limit plates of the decision table (src.evaluate.near_limit_plates, seed 11), lambda = 0.25.
Models: the seeds of V2 full and of V2 hold (with their FREQ heads). Decision of the ensemble = mean over seeds of the predicted
worst deflection and of f1, passed through the same margin as M5. A "wrong safe call" = ensemble says pass, Ritz P=12 says fail.
Rule A (ensemble): flag if mean + 2 std of worst deflection > 1.06 mm while the mean <= 1.06 mm.
Rule B (physics): relative residual ||K c - f|| / ||f|| of the operator's coefficients c (K from RitzOperator.stiffness, f = B_load q),
  largest over the 20 design loads, averaged over seeds; flag above the 95th percentile of the same quantity on the 500 test A plates.
    python results/uncertainty/flags.py --seeds 0 1 2 3 4 --out results/uncertainty
"""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import loads, predict, stacks, truth  # noqa: E402
from src.config import CFG, DATA  # noqa: E402
from src.evaluate import near_limit_plates  # noqa: E402
from src.train import load_model  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2, 3, 4])
ap.add_argument("--runs", default=str(ROOT / "runs"))
ap.add_argument("--out", default=str(ROOT / "results" / "uncertainty"))
a = ap.parse_args()
torch.set_num_threads(4)
LIM, LAM = CFG["design"]["frozen"], CFG["design"]["lambda_primary"]
W_LIM, F_MIN = LIM["w_lim"], LIM["f_min"]
Q = loads.design_set(LAM)
near = near_limit_plates(truth.load_truth(), W_LIM, F_MIN, LAM)
_, n_near, xi_near, h_near = stacks.plate_arrays([(p[0], p[1]) for p in near])
s_near = np.column_stack([xi_near, n_near / 10])
ref_pass = np.array([p[2] >= 0 for p in near])
dA = np.load(DATA / "test_A.npz")
s_A, h_A = np.column_stack([dA["xi"], dA["n"] / 10]), dA["h"]


@torch.no_grad()
def residual(model, s, h, batch=256):
    """max over design loads of ||K c - f|| / ||f||, per plate."""
    Qt = torch.tensor(Q, dtype=torch.float64)
    out = []
    for i in range(0, len(s), batch):
        sb = torch.tensor(s[i:i + batch], dtype=torch.float64)
        hb = torch.tensor(h[i:i + batch], dtype=torch.float64)
        K = model.stiffness(sb, hb)                                   # (B, 144, 144)
        f = Qt @ model.B_load.T                                       # (L, 144)
        c = model.coefficients(Qt.repeat(len(sb), 1), sb.repeat_interleave(len(Qt), 0), hb.repeat_interleave(len(Qt)))
        c = c.view(len(sb), len(Qt), -1)
        r = torch.einsum("bij,blj->bli", K, c) - f[None]
        out.append((r.norm(dim=2) / f.norm(dim=1)[None]).amax(1).numpy())
    return np.concatenate(out)


rows = []
for op in ("full", "hold"):
    W, F, RN, RA = [], [], [], []
    for sd in a.seeds:
        model = load_model(Path(a.runs) / f"V2_{op}_s{sd}")
        head = load_model(Path(a.runs) / f"FREQ_{op}_s{sd}")
        W.append(predict.worst_deflection(model, s_near, h_near, Q))
        F.append(predict.frequency(head, s_near, h_near))
        RN.append(residual(model, s_near, h_near))
        RA.append(residual(model, s_A, h_A))
        print(op, sd, flush=True)
    W, F = np.array(W), np.array(F)
    mean, std = W.mean(0), W.std(0, ddof=1)
    pred_pass = truth.margin(mean, F.mean(0), W_LIM, F_MIN) >= 0
    flag_a = pred_pass & (mean <= W_LIM) & (mean + 2 * std > W_LIM)
    res_near, res_A = np.mean(RN, 0), np.mean(RA, 0)
    thr = float(np.percentile(res_A, 95))
    flag_b = pred_pass & (res_near > thr)
    wrong = pred_pass & ~ref_pass
    right = pred_pass & ref_pass
    for name, fl in (("A ensemble", flag_a), ("B physics residual", flag_b), ("A or B", flag_a | flag_b)):
        rows.append({"model": f"V2 {op}", "seeds": len(a.seeds), "rule": name, "near_limit_plates": len(near),
                     "predicted_pass": int(pred_pass.sum()), "wrong_safe_calls": int(wrong.sum()),
                     "wrong_safe_caught": int((fl & wrong).sum()),
                     "caught_pct": 100 * float((fl & wrong).sum() / wrong.sum()) if wrong.sum() else float("nan"),
                     "correct_pass": int(right.sum()), "correct_flagged_needlessly": int((fl & right).sum()),
                     "needless_pct": 100 * float((fl & right).sum() / right.sum()) if right.sum() else float("nan"),
                     "all_flagged": int(fl.sum()), "residual_threshold_p95_testA": thr})
out = Path(a.out)
out.mkdir(parents=True, exist_ok=True)
with open(out / "flags_summary.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader(); w.writerows(rows)
for r in rows:
    print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in r.items()})
