"""Five-seed version (writes report/v2/absolute_errors_5seeds.csv). Absolute size of the V2 (full, seeds 0-4) peak-deflection error per load family, on test C and D."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import predict, ritz  # noqa: E402
from src.train import load_model  # noqa: E402

r = ritz.get(12)
rows = []
for seed in range(5):
    model = load_model(ROOT / "runs" / f"V2_full_s{seed}")
    for test in [f"{g}_H{i}" for g in "CD" for i in range(1, 7)]:
        d = np.load(ROOT / "data" / f"test_{test}.npz")
        nl = d["q"].shape[1]
        s = np.repeat(np.column_stack([d["xi"], d["n"] / 10]), nl, 0)
        w, _ = predict.fields(model, d["q"].reshape(-1, 512), s, np.repeat(d["h"], nl))
        ref = d["c"].reshape(-1, r.ndof) @ r.E_w.T
        peak = np.abs(ref).max(1) * 1e3
        err = np.abs(w - ref).max(1) * 1e3
        rows.append({"seed": seed, "test": test, "median_true_peak_mm": float(np.median(peak)),
                     "median_max_abs_error_mm": float(np.median(err)), "largest_abs_error_mm": float(err.max())})
    print("seed", seed, flush=True)
out = ROOT / "results" / "report" / "v2"
with open(out / "absolute_errors_5seeds.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
