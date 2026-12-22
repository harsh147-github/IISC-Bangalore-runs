"""Phase 5 re-run of the Phase 1 checks on the five-seed summaries (all_seeds_5). Outputs go to report/v2 and timing/*_5seeds.csv.
Phase 1 of GOAL_pilot_fixes.md. Writes, from files already in results/:
  report/wh_ratios.csv            w/h for every design-verification row and every true optimum
  report/sentence_checks.csv      the numbers behind four interpretive sentences of the report
  timing/breakeven_preregistered.csv   break-even as preregistered, what can and cannot be computed
"""
import csv
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import predict, ritz  # noqa: E402
from src.config import CFG  # noqa: E402
from src.train import load_model  # noqa: E402

RES = ROOT / "results"
PLY_MM = CFG["material"]["ply_t"] * 1e3


def rd(p):
    return list(csv.DictReader(open(p, encoding="utf-8")))


def wr(p, rows):
    with open(p, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


# ---- 1a w/h
rows = []
for r in rd(RES / "all_seeds_5" / "design_verification.csv"):
    th = int(r["plies"]) * PLY_MM
    for solver in ("ritz12", "fe64"):
        w = float(r[f"{solver}_w_mm"])
        rows.append({"source": "design_verification.csv", "variant": r["variant"], "run": r["run"], "seed": r["seed"],
                     "lambda": r["lambda"], "plies": r["plies"], "solver": solver, "w_mm": w,
                     "thickness_mm": th, "w_over_h": w / th})
for lam, o in json.load(open(RES / "report" / "true_optima.json")).items():
    th = o["plies"] * PLY_MM
    rows.append({"source": "true_optima.json", "variant": "truth", "run": "", "seed": "", "lambda": lam,
                 "plies": o["plies"], "solver": "ritz12", "w_mm": o["w_mm"], "thickness_mm": th,
                 "w_over_h": o["w_mm"] / th})
(RES / "report" / "v2").mkdir(exist_ok=True)
wr(RES / "report" / "v2" / "wh_ratios.csv", rows)

# ---- 1b sentence checks
F = rd(RES / "all_seeds_5" / "summary_fields.csv")


def m(v, o, t, met="M1_median"):
    for r in F:
        if (r["variant"], r["op"], r["test"], r["metric"], r["ref_P"]) == (v, o, t, met, "12"):
            return 100 * float(r["mean"])
    raise KeyError((v, o, t, met))


chk = []
for v in ("V1", "V2", "V3"):                                   # sentence 1
    for t in ("C_H1", "D_H1", "C_H2", "D_H2", "C_H5", "D_H5"):
        chk.append({"sentence": "4.3 H1/H2/H5 as easy as A", "model": v, "test": t, "value_pct": m(v, "full", t),
                    "reference_pct": m(v, "full", "A"), "ratio": m(v, "full", t) / m(v, "full", "A"), "note": "M1 median, mean over seeds; ratio = M6 (preregistered flag above 3)"})
for t in ("C_H3", "D_H3", "C_H4", "D_H4"):                    # sentence 2
    for v in ("V1", "V2", "V3"):
        chk.append({"sentence": "4.3 H3/H4 hurt V1 more", "model": v, "test": t, "value_pct": m(v, "full", t),
                    "reference_pct": m(v, "full", "A"), "ratio": m(v, "full", t) / m(v, "full", "A"), "note": "ratio = M6"})
    chk.append({"sentence": "4.3 H3/H4 hurt V1 more", "model": "V1 / V2", "test": t, "value_pct": m("V1", "full", t) / m("V2", "full", t),
                "reference_pct": "", "ratio": "", "note": "value = V1 error divided by V2 error"})
for met in ("M1_median", "M2_median", "M3_median"):          # sentence 3
    for t in ("A", "B1", "B2", "C_H3", "C_H6"):
        vals = {v: m(v, "full", t, met) for v in ("V0", "V1", "V2", "V3")}
        order_ok = max(vals["V2"], vals["V3"]) < vals["V1"] < vals["V0"]
        chk.append({"sentence": "4.4 ranking V2/V3 < V1 < V0", "model": "V0/V1/V2/V3", "test": f"{t} {met}",
                    "value_pct": " / ".join(f"{vals[v]:.4g}" for v in ("V0", "V1", "V2", "V3")),
                    "reference_pct": "", "ratio": "", "note": f"holds={order_ok}"})
# sentence 4: the five cases of predicted_vs_true.png
model, r = load_model(ROOT / "runs" / "V2_full_s0"), ritz.get(12)
for test, i, j in [("A", 3, 0), ("C_H3", 10, 1), ("C_H6", 20, 2), ("D_H4", 5, 3), ("D_H5", 40, 4)]:
    d = np.load(ROOT / "data" / f"test_{test}.npz")
    s = np.column_stack([d["xi"][i:i + 1], d["n"][i:i + 1] / 10])
    w, _ = predict.fields(model, d["q"][i, j:j + 1], s, d["h"][i:i + 1])
    ref = r.E_w @ d["c"][i, j]
    chk.append({"sentence": "4.5 cases below 0.5%", "model": "V2 full s0", "test": f"{test} plate {i} load {j}",
                "value_pct": 100 * np.linalg.norm(w[0] - ref) / np.linalg.norm(ref), "reference_pct": "", "ratio": "",
                "note": f"true peak {np.abs(ref).max() * 1e3:.4f} mm"})
wr(RES / "report" / "v2" / "sentence_checks.csv", chk)

# ---- 2 preregistered break-even
pe = {r["run"]: r for r in rd(RES / "timing" / "per_epoch_5seeds.csv")}
seeds_have = sorted({r.split("_s")[-1] for r in pe if r.startswith("V2_full")})
longest_v2 = max(float(pe[k]["cost_s"]) for k in pe if k.startswith("V2_full"))
longest_fr = max(float(pe[k]["cost_s"]) for k in pe if k.startswith("FREQ_full"))
ad = rd(RES / "timing" / "retimed" / "breakeven.csv")
tj = json.load(open(RES / "timing" / "retimed" / "timing.json"))
rows = [
    {"item": "C_data, full operator (train_full + val_full)", "value": tj["data_generation_s"]["train_full"] + tj["data_generation_s"]["val_full"], "unit": "s",
     "file": "results/timing/retimed/timing.json", "status": "computed: preregistered definition is the single-core generation time of the train and validation files, re-timed in this goal on 1 thread (the earlier recorded time is not used)"},
    {"item": "C_data, re-timed single thread (train_full + val_full)", "value": tj["data_generation_s"]["train_full"] + tj["data_generation_s"]["val_full"], "unit": "s",
     "file": "results/timing/retimed/timing.json", "status": "computed (adjusted definition)"},
    {"item": f"C_train, longest of the seeds on disk for V2 full (seeds {','.join(seeds_have)}; preregistered: 5)", "value": longest_v2, "unit": "s",
     "file": "results/timing/per_epoch_5seeds.csv", "status": "computed as median s/epoch x epochs; five seeds on disk; machines differ between seeds (see per_epoch_5seeds.csv)"},
    {"item": "C_train, longest FREQ full run", "value": longest_fr, "unit": "s", "file": "results/timing/per_epoch_5seeds.csv", "status": "computed"},
    {"item": "c_op, query returning w, peak ply index and f1", "value": "", "unit": "s", "file": "", "status": "NOT MEASURED: only w and f1 were timed"},
    {"item": "c_ref R1 (Ritz) at P = 12 with peak ply index", "value": "", "unit": "s", "file": "", "status": "NOT MEASURED: stress recovery was excluded from the Ritz timing"},
    {"item": "c_ref R1 (Ritz) at P = 6", "value": "", "unit": "s", "file": "", "status": "NOT MEASURED: only P = 12 was timed"},
    {"item": "c_ref R2 (FE), preregistered omits stress recovery", "value": float(ad[0]["c_ref_s"]), "unit": "s", "file": "results/timing/retimed/timing_per_plate.csv",
     "status": "available (FE 64x32, w and f1)"},
    {"item": "N* preregistered", "value": "not computable", "unit": "plate queries", "file": "",
     "status": "needs c_op and c_ref with the ply index, and R1 at P = 6; not estimated"},
]
wr(RES / "timing" / "breakeven_preregistered_5seeds.csv", rows)
print("ok", len(rows), len(chk))
