"""Training cost per run = median seconds per epoch x epochs trained.

log.csv holds cumulative training seconds, so one epoch's time is the difference
between consecutive rows. A repeated epoch number (retry after a crash) keeps the
last row only.
"""
import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
NAMES = {"cpu": "laptop CPU", "cuda": "Kaggle T4"}

rows = []
for run in sorted(p for p in (ROOT / "runs").iterdir() if (p / "log.csv").exists()):
    with open(run / "log.csv") as fh:
        raw = list(csv.DictReader(fh))
    by_epoch = {int(r["epoch"]): float(r["seconds"]) for r in raw}
    epochs = sorted(by_epoch)
    dt = np.diff([0.0] + [by_epoch[e] for e in epochs])
    done = json.loads((run / "done.json").read_text())
    med = float(np.median(dt))
    rows.append({"run": run.name, "device": NAMES[done["device"]], "epochs": len(epochs),
                 "repeated_rows": len(raw) - len(epochs),
                 "median_s_per_epoch": round(med, 3),
                 "p10": round(float(np.percentile(dt, 10)), 3),
                 "p90": round(float(np.percentile(dt, 90)), 3),
                 "cost_s": round(med * len(epochs), 1),
                 "raw_total_s": round(by_epoch[epochs[-1]], 1)})

with open(Path(__file__).with_name("per_epoch.csv"), "w", newline="") as fh:
    wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
    wr.writeheader()
    wr.writerows(rows)
for r in rows:
    print(" | ".join(str(v) for v in r.values()))
