"""Absolute size of the V2 (full, seed 0) peak-deflection error per load family, on test C and D."""
import csv
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import predict, ritz  # noqa: E402
from src.train import load_model  # noqa: E402

model, r = load_model(ROOT / "runs" / "V2_full_s0"), ritz.get(12)
rows = []
for test in [f"{g}_H{i}" for g in "CD" for i in range(1, 7)]:
    d = np.load(ROOT / "data" / f"test_{test}.npz")
    nl = d["q"].shape[1]
    s = np.repeat(np.column_stack([d["xi"], d["n"] / 10]), nl, 0)
    w, _ = predict.fields(model, d["q"].reshape(-1, 512), s, np.repeat(d["h"], nl))
    ref = d["c"].reshape(-1, r.ndof) @ r.E_w.T
    peak = np.abs(ref).max(1) * 1e3
    err = np.abs(w - ref).max(1) * 1e3
    rows.append({"test": test, "median_true_peak_mm": float(np.median(peak)),
                 "median_max_abs_error_mm": float(np.median(err)),
                 "largest_abs_error_mm": float(err.max())})
    print(rows[-1], flush=True)
with open(ROOT / "results" / "report" / "absolute_errors.csv", "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
