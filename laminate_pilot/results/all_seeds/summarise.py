"""Mean and spread over seeds of the CSVs written by evaluate.py and design.py.

Writes summary_*.csv (mean, sample std, min, max, n_seeds) and summary.md.
"""
import csv
from collections import defaultdict
from pathlib import Path

import numpy as np

OUT = Path(__file__).resolve().parent


def read(name):
    with open(OUT / name, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def aggregate(rows, keys, values):
    groups = defaultdict(list)
    for r in rows:
        groups[tuple(r[k] for k in keys)].append(r)
    out = []
    for g, rs in groups.items():
        for v in values:
            x = np.array([float(r[v]) for r in rs if r.get(v) not in (None, "")])
            out.append({**dict(zip(keys, g)), "metric": v, "n_seeds": len(x),
                        "mean": x.mean() if len(x) else "",
                        "std": x.std(ddof=1) if len(x) > 1 else "",
                        "min": x.min() if len(x) else "", "max": x.max() if len(x) else ""})
    return out


def write(name, rows):
    with open(OUT / name, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


def cell(r, scale, digits):
    if r is None or r["mean"] == "":
        return "-"
    s = f"{r['mean'] * scale:.{digits}f}"
    return s if r["std"] == "" else f"{s} ± {r['std'] * scale:.{digits}f}"


def table(title, agg, metric, col, scale=100.0, digits=2):
    sel = [r for r in agg if r["metric"] == metric]
    models = sorted({(r["variant"], r["op"]) for r in sel})
    cols = list(dict.fromkeys(r[col] for r in sel))
    look = {(r["variant"], r["op"], r[col]): r for r in sel}
    lines = [f"### {title}", "", "| " + col + " | " + " | ".join(f"{v} {o}" for v, o in models) + " |",
             "|---" * (len(models) + 1) + "|"]
    for c in cols:
        lines.append(f"| {c} | " + " | ".join(cell(look.get((v, o, c)), scale, digits)
                                            for v, o in models) + " |")
    return "\n".join(lines) + "\n"


md = []

fields = aggregate(read("metrics_fields.csv"), ["variant", "op", "test", "ref_P"],
                   [f"{m}_{s}" for m in ("M1", "M2", "M3", "kappa") for s in ("median", "p95", "max")])
write("summary_fields.csv", fields)
p12 = [r for r in fields if r["ref_P"] == "12"]
for metric, title in (("M1_median", "M1 deflection field rel. L2, median (%)"),
                      ("M1_p95", "M1 deflection field rel. L2, 95th percentile (%)"),
                      ("M2_median", "M2 peak deflection error, median (%)"),
                      ("M3_median", "M3 peak failure index error, median (%)")):
    md.append(table(title, p12, metric, "test"))

freq = aggregate(read("metrics_frequency.csv"), ["variant", "op", "test"], ["M4_median", "M4_max"])
write("summary_frequency.csv", freq)
md.append(table("M4 frequency error, median (%)", freq, "M4_median", "test", digits=3))

for name, values, titles in (
        ("decisions", ["false_feasible", "false_infeasible"],
         ["M5 false-feasible rate (%)", "M5 false-infeasible rate (%)"]),
        ("linearity", ["scaling", "superposition"],
         ["M9 scaling error", "M9 superposition error"])):
    rows = aggregate(read(f"metrics_{name}.csv"), ["variant", "op"], values)
    write(f"summary_{name}.csv", rows)
    for r in rows:
        r["all"] = "value"
    for v, t in zip(values, titles):
        if name == "linearity":
            lines = [f"### {t}", "", "| model | mean | max |", "|---|---|---|"]
            lines += [f"| {r['variant']} {r['op']} | {r['mean']:.2e} | {r['max']:.2e} |"
                      for r in rows if r["metric"] == v]
            md.append("\n".join(lines) + "\n")
        else:
            md.append(table(t, rows, v, "all"))

design = read("design_runs.csv")
for r in design:
    r["op"] = "full" if r["run"] == "D1" else "hold"
    r["found"] = 0 if r.get("found_plies") in (None, "") else 1
    r["fe_ok"] = 1 if r.get("fe_feasible") == "True" else 0
    r.setdefault("regret_plies", "")
agg = aggregate(design, ["variant", "op", "lambda"],
                ["found", "fe_ok", "regret_plies", "rechecks", "seconds"])
write("summary_design.csv", agg)
for metric, title, scale, digits in (("regret_plies", "M7 design regret (plies)", 1, 2),
                                     ("fe_ok", "M8 returned design passes FE check (% of seeds)", 100, 0),
                                     ("found", "Design found (% of seeds)", 100, 0),
                                     ("rechecks", "Reference re-checks used", 1, 0)):
    md.append(table(title, agg, metric, "lambda", scale, digits))

(OUT / "summary.md").write_text("\n".join(md), encoding="utf-8")
print("\n".join(md))
