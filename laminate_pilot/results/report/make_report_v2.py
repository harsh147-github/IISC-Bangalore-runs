"""Writes report.md and a self-contained report.html. Every number is read from a file under
results/ (or config.yaml / data/generation_times.json) and the file is named where it is used.

    python results/report/make_report.py
"""
import base64
import csv
import json
import re
import sys
from pathlib import Path

import numpy as np
from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.config import CFG  # noqa: E402

RES = ROOT / "results"
REP, ALL, TIM = RES / "report", RES / "all_seeds_5", RES / "timing"
V2D = REP / "v2"


def read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def js(path):
    return json.loads(path.read_text(encoding="utf-8"))


def table(header, rows):
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    return "\n".join(out + ["| " + " | ".join(str(c) for c in r) + " |" for r in rows]) + "\n"


fields = read(ALL / "summary_fields.csv")
freq = read(ALL / "summary_frequency.csv")
dec = read(ALL / "summary_decisions.csv")
lin = read(ALL / "summary_linearity.csv")
design = read(ALL / "design_runs.csv")
verify = read(ALL / "design_verification.csv")
floor = {r["test"]: r for r in read(ALL / "solver_truncation_floor.csv")}
breaks = read(ALL / "breaking_points.csv")
per_epoch = {r["run"]: r for r in read(TIM / "per_epoch_5seeds.csv")}
timing = read(TIM / "retimed" / "timing_per_plate.csv")
even = read(TIM / "retimed" / "breakeven.csv")
tmeta = js(TIM / "retimed" / "timing.json")
truth = js(RES / "truth.json")
optima = js(REP / "figures_5seeds" / "true_optima_recomputed.json")
floor90 = read(REP / "floor_check.csv")
_ab = read(V2D / "absolute_errors_5seeds.csv")
absolute = {}
for _t in dict.fromkeys(r["test"] for r in _ab):
    _r = [r for r in _ab if r["test"] == _t]
    absolute[_t] = {"test": _t, "median_true_peak_mm": _r[0]["median_true_peak_mm"],
                    "median_max_abs_error_mm": str(float(np.median([float(r["median_max_abs_error_mm"]) for r in _r]))),
                    "largest_abs_error_mm": str(max(float(r["largest_abs_error_mm"]) for r in _r))}
SC = read(V2D / "sentence_checks.csv")
WH = [float(r["w_over_h"]) for r in read(V2D / "wh_ratios.csv")]
PRE = read(TIM / "breakeven_preregistered_5seeds.csv")
TUNE = js(ALL / "tune_choice.json")
TUNE_TXT = TUNE["settings"][TUNE["chosen"]]
FLAGS = read(RES / "uncertainty" / "flags_summary.csv")


def _sc(sentence, model=None):
    return [r for r in SC if r["sentence"] == sentence and (model is None or r["model"] == model)]


_e = _sc("4.3 H1/H2/H5 as easy as A")
_e_r = [float(r["ratio"]) for r in _e]
S1 = (f"H1, H2 and H5 are about as easy as test A for V1, V2 and V3: the ratio of their median error to the test A error "
      f"(preregistered M6; flag above 3) is {min(_e_r):.2f} to {max(_e_r):.2f} over C and D (`report/v2/sentence_checks.csv`).")
_h = {m: [float(r["ratio"]) for r in SC if r["sentence"] == "4.3 H3/H4 hurt V1 more" and r["model"] == m and r["ratio"] != ""] for m in ("V1", "V2", "V3")}
_q = [float(r["value_pct"]) for r in SC if r["sentence"] == "4.3 H3/H4 hurt V1 more" and r["model"] == "V1 / V2"]
S2 = (f"H3 (narrow patches) and H4 (line strips) raise the error of every model: M6 ratio {min(_h['V1']):.0f} to {max(_h['V1']):.0f} for V1, "
      f"{min(_h['V2']):.1f} to {max(_h['V2']):.1f} for V2 and {min(_h['V3']):.1f} to {max(_h['V3']):.1f} for V3, so only V1 is far past the flag of 3 "
      f"in relative terms; V1's median error is {min(_q):.0f} to {max(_q):.0f} times V2's (`report/v2/sentence_checks.csv`).")
_rk = [r for r in SC if r["sentence"] == "4.4 ranking V2/V3 < V1 < V0"]
_bad = [r for r in _rk if r["note"] != "holds=True"]
S3 = (f"The order V2 and V3 better than V1 better than V0 holds in {len(_rk) - len(_bad)} of {len(_rk)} cells "
      f"(3 quantities x 5 test sets)" + ("" if not _bad else "; the exception is " + "; ".join(
          f"{r['test']} (V0 / V1 / V2 / V3 = {r['value_pct']} %)" for r in _bad)) + " (`report/v2/sentence_checks.csv`).")
_c = _sc("4.5 cases below 0.5%")
_ok = [r for r in _c if float(r["value_pct"]) < 0.5]
S4 = (f"{len(_ok)} of the {len(_c)} cases have a relative L2 error below 0.5% (" + ", ".join(
      f"{r['test'].split(' plate')[0]} {float(r['value_pct']):.3f}%" for r in _ok) + "); the fifth is C_H6 at "
      + f"{float([r for r in _c if r['test'].startswith('C_H6')][0]['value_pct']):.0f}% (`report/v2/sentence_checks.csv`).")
_wh_hi = sum(x > 0.5 for x in WH)
S5 = (f"w/h (worst deflection over thickness) is {min(WH):.2f} to {max(WH):.2f} over all {len(WH)} rows of `report/v2/wh_ratios.csv`; "
      f"{_wh_hi} of them exceed 0.5, so part of the design space is in the range where geometric nonlinearity begins to matter.")

MODELS = [("V0", "full"), ("V0t", "full"), ("V1", "full"), ("V2", "full"), ("V3", "full"), ("V2", "hold"),
          ("V2noh", "hold")]


def get(rows, v, o, metric, **more):
    for r in rows:
        if (r["variant"], r["op"], r["metric"]) == (v, o, metric) and all(r[k] == x for k, x in more.items()):
            return r
    raise KeyError((v, o, metric, more))


def val(v, o, test, metric="M1_median"):
    return 100 * float(get(fields, v, o, metric, test=test, ref_P="12")["mean"])


def cell(r, scale=100.0, digits=3):
    s = f"{float(r['mean']) * scale:.{digits}g}"
    return s + (f" ± {float(r['std']) * scale:.2g}" if r["std"] else " (1 seed)")


def main_table():
    head = ["model", "A: deflection error, median / 95th (%)", "A: peak deflection, median (%)",
            "A: failure index, median (%)", "B2 (held-out lay-ups), median (%)",
            "C_H3 (narrow patches), median (%)", "C_H6 (fine cosine), median (%)",
            "false-feasible (%)", "design regret, plies (λ = 0.25)"]
    rows = []
    for v, o in MODELS:
        f = lambda test, m: cell(get(fields, v, o, m, test=test, ref_P="12"))       # noqa: E731
        reg = [int(r["regret_plies"]) for r in design if r["variant"] == v and r["lambda"] == "0.25"
               and r["run"] == ("D1" if o == "full" else "D2") and r["regret_plies"] != ""]
        rows.append([f"{v} {o}", f("A", "M1_median") + " / " + f("A", "M1_p95"), f("A", "M2_median"),
                     f("A", "M3_median"), f("B2", "M1_median"), f("C_H3", "M1_median"),
                     f("C_H6", "M1_median"), cell(get(dec, v, o, "false_feasible")),
                     f"{np.mean(reg):.2f}"])
    return table(head, rows)


def be_rows(scenario, mode, ref):
    return next(r for r in even if (r["scenario"], r["query_mode"], r["reference"]) == (scenario, mode, ref))


def nstar(r):
    return "never" if r["N_star_plate_queries"] == "never" else f"{float(r['N_star_plate_queries']):,.0f}"


def breakeven_table():
    rows = []
    for sc in ("all on laptop", "V2 training on a T4 instead"):
        one = float(be_rows(sc, "batch of 200", "FE")["one_off_s"])
        rows.append([sc, f"{one:,.0f}"] + [nstar(be_rows(sc, m, ref)) for m in
                    ("one plate at a time", "batch of 200") for ref in ("FE", "Ritz")])
    return table(["training", "one-off cost (s)", "vs FE, single", "vs Ritz, single",
                  "vs FE, batched", "vs Ritz, batched"], rows)


def fig(name, caption):
    return f"![{caption}](figures_5seeds/{name})\n\n*{caption}*\n"


def anim(name, caption):
    return (f"[![{caption}](animations/{name}.png)](animations/{name}.gif)\n\n"
            f"*{caption} [Open the animation](animations/{name}.gif).*\n")


def build():
    single_op = float(be_rows("all on laptop", "one plate at a time", "Ritz")["c_op_s"]) * 1e3
    single_ritz = float(be_rows("all on laptop", "one plate at a time", "Ritz")["c_ref_s"]) * 1e3
    batch_op = float(be_rows("all on laptop", "batch of 200", "Ritz")["c_op_s"]) * 1e3
    batch_ritz = float(be_rows("all on laptop", "batch of 200", "Ritz")["c_ref_s"]) * 1e3
    fe_ms = float(be_rows("all on laptop", "batch of 200", "FE")["c_ref_s"]) * 1e3
    nfe = nstar(be_rows("all on laptop", "one plate at a time", "FE"))
    nritz = nstar(be_rows("all on laptop", "batch of 200", "Ritz"))
    q25 = next(r for r in design if r["lambda"] == "0.25" and r["variant"] == "V2" and r["run"] == "D1")
    good = [r for r in design if r["variant"] not in ("V0", "V0t")]
    hit = sum(r["found_plies"] == r["true_plies"] for r in good)
    same = sum(abs(float(c["ritz12_w_mm"]) - optima[str(float(c["lambda"]))]["w_mm"]) < 1e-6
               for c in verify if c["variant"] not in ("V0", "V0t"))
    n_same = sum(c["variant"] not in ("V0", "V0t") for c in verify)
    fe_gap = max(abs(float(c["fe64_w_mm"]) / float(c["ritz12_w_mm"]) - 1) for c in verify)
    sine_gap = max(abs(float(c["sine40_w_mm"]) / float(c["ritz12_w_mm"]) - 1) for c in verify)
    p20_gap = max(abs(float(c["ritz20_w_mm"]) / float(c["ritz12_w_mm"]) - 1) for c in verify)
    fe_pass = sum(c["fe_feasible"] == "True" for c in verify)
    rejected = sum(int(r["rejected_by_90Hz_only"]) for r in floor90)
    low14 = next(r for r in floor90 if r["lambda"] == "0.25" and r["plies"] == "14")

    md = []
    w = md.append
    w("# Neural operator for lightest-laminate design: pilot report (version 2, five seeds)\n")
    w("*Version 1 (three seeds) is kept as `report_v1_3seeds.html`. In this version the main tables use five seeds; animations, explorer and video are from the first three seeds' seed-0 models.*\n")

    w("## 1. Summary of findings\n")
    w(f"""- **The design question is answered on this plate.** The lightest feasible lay-up is {truth['optimum']['plies']} plies at the primary load level, rising to {optima['1.0']['plies']} plies at full load. Every model except V0 and V0 tuned found the true ply count in {hit} of {len(good)} searches, and in {same} of {n_same} returned a lay-up with the same worst deflection as the true best one. (`all_seeds_5/design_runs.csv`, `design_verification.csv`)
- **The best operator (V2) is very accurate on familiar kinds of load.** On unseen lay-ups its median deflection error is {val('V2','full','A'):.3f}% (V1 {val('V1','full','A'):.2f}%, V0 {val('V0','full','A'):.0f}%). (`all_seeds_5/summary_fields.csv`)
- **All models fail on fine-wavelength loads (H6).** Median relative error is {val('V2','full','C_H6'):.0f}% for V2. The true deflection there is tiny (median peak {float(absolute['C_H6']['median_true_peak_mm']):.4f} mm), so the typical absolute error is {float(absolute['C_H6']['median_max_abs_error_mm']):.4f} mm, but the worst case reaches {max(float(absolute[k]['largest_abs_error_mm']) for k in ('C_H6','D_H6')):.2f} mm, {'above' if max(float(absolute[k]['largest_abs_error_mm']) for k in ('C_H6','D_H6')) > 1.06 else 'below'} the 1.06 mm deflection limit. (`report/v2/absolute_errors_5seeds.csv`)
- **Do not trust it on a lay-up region it never saw.** The hold-out V2 calls {100*float(get(dec,'V2','hold','false_feasible')['mean']):.0f}% of failing near-limit plates safe; the full V2 does so for {100*float(get(dec,'V2','full','false_feasible')['mean']):.2f}%. (`all_seeds_5/summary_decisions.csv`)
- **On this rectangular plate the operator does not beat Ritz one plate at a time** ({single_op:.2f} ms against {single_ritz:.2f} ms), because Ritz only covers simple geometries and is extremely cheap there, while the operator's advantage would be that it can learn from any solver (not tested here).
- **It does pay back against FE**, after {nfe} plate queries, and against Ritz only if queries are batched, after {nritz}. One design search at the primary load level used {int(q25['plates_scored']):,} plate queries. (`timing/retimed/breakeven.csv`, `all_seeds_5/design_runs.csv`)
- **Five seeds** are used throughout (preregistered number). V0 tuned ({TUNE_TXT}) reaches {val('V0t','full','A'):.1f}% median error on A against {val('V0','full','A'):.1f}% untuned, still far behind V1 ({val('V1','full','A'):.2f}%). (`all_seeds_5/summary_fields.csv`, `all_seeds_5/tune_choice.json`)
- **A residual or ensemble flag can catch most wrong "safe" calls of the hold-out model,** at the price of flagging many correct ones (section 5b). (`uncertainty/flags_summary.csv`)
- **The 90 Hz frequency floor decides nothing:** no lay-up that meets the deflection limit is below it. (`report/floor_check.csv`)
""")

    w("## 2. Research question\n")
    w("Find the **lightest feasible symmetric lay-up under an unfamiliar load distribution**, varying both the ply count and the stacking sequence. Material, planform and ply thickness are fixed, so only the ply count changes mass. The supporting question is whether a neural operator trained on a few thousand Ritz solutions earns its place against classical solvers.\n")

    w("## 3. Setup\n")
    w("Source: `config.yaml`, `results/preregistration.md`, `results/truth.json`.\n")
    m = CFG["material"]
    w(table(["item", "value"], [
        ["plate", "0.5 m x 0.25 m, all edges simply supported, thin-plate (Kirchhoff) theory"],
        ["material", f"carbon/epoxy: E1 {m['E1']/1e9:.0f} GPa, E2 {m['E2']/1e9:.1f} GPa, G12 {m['G12']/1e9:.2f} GPa, density {m['rho']:.0f} kg/m3"],
        ["lay-up", "symmetric, ply 0.125 mm, angles 0/±45/90, 6 to 20 plies"],
        ["search space", f"{truth['stacks']:,} stacks, {truth['unique_plates']:,} unique plates"],
        ["limits", "worst deflection ≤ 1.06 mm over 20 design loads; first frequency ≥ 90 Hz"],
        ["training set", "2,000 lay-ups x 40 loads; validation 200 x 10"],
        ["held out", "B1: 20 plies; B2: ξ1 ≥ 0.3 lay-ups; H1-H6: load families never trained on"],
        ["seeds", "5 per model, as preregistered (seeds 0-2 from the first run, 3-4 added on Kaggle); the h³ ablation (V2noh hold) has 5; V0 tuned: seed 0 is the tuning run itself, seeds 1-4 retrained with the chosen setting"],
        ["training hardware", "laptop CPU (AMD Ryzen 9 5900HX) and Kaggle Tesla T4; per run in section 7"],
        ["timing hardware", "AMD Ryzen 9 5900HX, 31.4 GB RAM; queries and data generation on 1 thread"]]))
    w("""**Model versions**

""" + table(["name", "what it is"], [
        ["V0", "plain DeepONet: a network reads load and lay-up, a second network gives the spatial basis"],
        ["V0t (\"V0 tuned\")", f"V0 with the learning-rate setting chosen by validation loss on seed 0 ({TUNE_TXT}); see section 4.9"],
        ["V1", "DeepONet made linear in the load, as the physics is"],
        ["V2", "physics-built operator: exact load projection and Ritz basis; the network predicts only a 144 x 144 correction to the compliance matrix"],
        ["V3", "V2 trained on potential energy instead of on solutions"],
        ["V2noh", "ablation: V2 without the exact h⁻³ thickness factor"],
        ["FREQ", "small network for the first frequency"],
        ["full / hold", "*full* trains over all regions; *hold* never sees B1 or B2 lay-ups"]]))

    w("## 4. Results: accuracy\n")
    w("### 4.1 Main results table\n")
    w("Mean ± sample standard deviation over seeds; reference is Ritz P = 12. Source: `all_seeds_5/summary_fields.csv`, `summary_decisions.csv`, `design_runs.csv`.\n")
    w(main_table())
    _a = lambda v: float(get(fields, v, "full", "M1_median", test="A", ref_P="12")["mean"]) * 100        # noqa: E731
    _sd = lambda v: float(get(fields, v, "full", "M1_median", test="A", ref_P="12")["std"]) * 100        # noqa: E731
    _gap = abs(_a("V2") - _a("V3")); _s2 = max(_sd("V2"), _sd("V3"))
    _p95 = {v: 100 * float(get(fields, v, "full", "M1_p95", test="A", ref_P="12")["mean"]) for v in ("V2", "V3")}
    w(f"""**Reading it.** On test A, V2 has median {_a('V2'):.3f}% and 95th percentile {_p95['V2']:.2f}%; V3 has {_a('V3'):.3f}% and {_p95['V3']:.2f}% (preregistered lines: median ≤ 1%, 95th ≤ 5%). The gap between V2 and V3 is {_gap:.3f} points; the larger of their standard deviations over 5 seeds is {_s2:.3f}, so the gap is {'less' if _gap < 2 * _s2 else 'more'} than two standard deviations (the preregistered separation criterion). The preregistration expected V2 and V3 to pass on A and C and degrade only mildly on B2; on C that is **not** met, because of H6 (section 4.3). The large step is from V0 to V1 (building in linearity) and from V1 to V2 (building in the exact projection); the tuned V0 (V0t) is compared with the untuned V0 in section 4.9. The hold-out operator is {'about the same as' if abs(val('V2','hold','A') - _a('V2')) < 3 * _a('V2') else 'different from'} the full one on familiar lay-ups (A: {val('V2','hold','A'):.3f}% against {_a('V2'):.3f}%) and clearly worse on B2 ({val('V2','hold','B2'):.2f}% against {val('V2','full','B2'):.3f}%); its false-feasible rate is {100*float(get(dec,'V2','hold','false_feasible')['mean']):.1f}% against the 1% line.
""")
    w("### 4.2 Training curves\n")
    w(fig("training_curves.png", "Validation loss against epoch for every run (source: runs/*/log.csv)."))
    w("**What it shows.** V1, V2 and V3 go down steadily. Untuned V0 does not (this was seen in the first three seeds; see the V0 panel). The V0t panel shows the tuned V0 (seed 0 is the tuning run). **Why it matters:** untuned V0 did not train with the shared recipe, and section 4.9 shows how far a one-parameter tuning gets it, so V0 is a baseline for that recipe, not a measure of what a plain DeepONet can reach. **Weakness:** V3's loss is an energy, so it is plotted shifted by 0.5 and its scale cannot be compared with the others.\n")
    w("### 4.3 Error by test set\n")
    w(fig("errors_by_test_set.png", "Median deflection error per model and test set; whiskers are the seed range (source: all_seeds_5/metrics_fields.csv)."))
    w(f"""**What it shows.** {S1} {S2} H6 breaks everything. **Why it matters:** V2 and V3 generalise across loads because the load enters through an exact projection, not because they learned it. **Weakness:** on H6 the reference itself differs from a P = 20 solution by {100*float(floor['C_H6']['M1_median']):.0f}% (C) and {100*float(floor['D_H6']['M1_median']):.0f}% (D), so even a perfect operator trained on P = 12 would be inaccurate there (`all_seeds_5/solver_truncation_floor.csv`). The operator's error is much larger than that floor.

**H3 and H6 in absolute terms** (V2 full; median over 5 seeds of each seed's median error, and the worst over 5 seeds; `report/v2/absolute_errors_5seeds.csv`):
""")
    w(table(["test", "median true peak (mm)", "median largest error (mm)", "worst error (mm)"],
            [[t, f"{float(r['median_true_peak_mm']):.4f}", f"{float(r['median_max_abs_error_mm']):.4f}",
              f"{float(r['largest_abs_error_mm']):.3f}"] for t, r in absolute.items()]))
    w("### 4.4 Version comparison\n")
    w(fig("version_comparison.png", "V0 to V3 on five test sets for deflection, peak deflection and failure index (source: all_seeds_5/metrics_fields.csv)."))
    w(f"**What it shows.** {S3} Failure index is harder than deflection for V1 ({val('V1','full','A','M3_median'):.1f}% on A, above the 3% line) because it needs second derivatives. **Weakness:** the failure index uses in-plane stresses only.\n")
    w("### 4.5 Predicted against true fields\n")
    w(fig("predicted_vs_true.png", "V2 full, seed 0, on five held-out cases (source: data/test_*.npz and runs/V2_full_s0)."))
    w("**What it shows.** " + S4 + " The H6 row is the failure: the true field is a fine ripple of a few micrometres and the prediction adds a smooth spurious bulge of similar size. **Why it matters:** the learned correction leaks low-order shape into loads it never saw.\n")

    w("### 4.6 Frequency, decisions, linearity\n")
    w("Frequency error of f1 against Ritz P = 12 (`all_seeds_5/summary_frequency.csv`):\n")
    w(table(["operator", "test", "median (%)", "max (%)"], [
        [o, t, cell(get(freq, "FREQ", o, "M4_median", test=t)), cell(get(freq, "FREQ", o, "M4_max", test=t))]
        for o in ("full", "hold") for t in ("A", "B1", "B2")]))
    w("The full frequency model meets the lines (median ≤ 0.5%, max ≤ 2%). The hold-out one does not on B2: its worst case is several percent.\n")
    w("Constraint decisions near the limit, 2,000 plates within ±20% (`all_seeds_5/summary_decisions.csv`), and linearity (`summary_linearity.csv`):\n")
    w(table(["model", "false-feasible (%)", "false-infeasible (%)", "scaling error", "superposition error"], [
        [f"{v} {o}", cell(get(dec, v, o, "false_feasible")), cell(get(dec, v, o, "false_infeasible")),
         f"{float(get(lin, v, o, 'scaling')['mean']):.1e}", f"{float(get(lin, v, o, 'superposition')['mean']):.1e}"]
        for v, o in MODELS]))
    _ff = lambda v, o: get(dec, v, o, "false_feasible")        # noqa: E731
    _fm = lambda v, o: 100 * float(_ff(v, o)["mean"])         # noqa: E731
    _fs = lambda v, o: 100 * float(_ff(v, o)["std"])          # noqa: E731
    w("False-feasible is the dangerous error (a failing plate called safe); the preregistered line is 1%. Means over 5 seeds: " + ", ".join(
        f"{v} {o} {_fm(v, o):.2f}% ({'below' if _fm(v, o) < 1 else 'above'} the line; seed standard deviation {_fs(v, o):.2f})" for v, o in MODELS if v != "V2noh") + f"; V2noh hold {_fm('V2noh', 'hold'):.2f}% (also above the line). Linearity: V1, V2 and V3 are linear to about 1e-15, V0 and V0t are not (scaling error {float(get(lin, 'V0', 'full', 'scaling')['mean']):.1e} and {float(get(lin, 'V0t', 'full', 'scaling')['mean']):.1e}). The hold-out models' false-feasible rates are high because part of the near-limit plates lie in the region they never saw (`all_seeds_5/summary_decisions.csv`).\n")
    w("### 4.7 h³ ablation\n")
    w("V2 hold against V2noh hold (same hold-out training, no exact thickness factor), mean ± sample standard deviation over 5 seeds, median deflection error (`all_seeds_5/summary_fields.csv`):\n")
    w(table(["test", "V2 hold (%)", "V2noh hold (%)", "ratio V2noh / V2"],
            [[t, cell(get(fields, "V2", "hold", "M1_median", test=t, ref_P="12")),
              cell(get(fields, "V2noh", "hold", "M1_median", test=t, ref_P="12")),
              f"{val('V2noh','hold',t) / val('V2','hold',t):.2f}"] for t in ("A", "B1", "B2")]))
    _s = {t: (float(get(fields, "V2noh", "hold", "M1_median", test=t, ref_P="12")["std"]) * 100) for t in ("B1", "B2")}
    w(f"Without the exact thickness factor the median error on B1 (20 plies, never seen) is {val('V2noh','hold','B1'):.2f}% against {val('V2','hold','B1'):.3f}% (V2noh seed standard deviation {_s['B1']:.2f}); on B2 it is {val('V2noh','hold','B2'):.2f}% against {val('V2','hold','B2'):.2f}% (V2noh standard deviation {_s['B2']:.2f}). Five seeds per arm.\n")
    w("### 4.8 Where it breaks\n")
    w("Median deflection error of V2 full, seed 0, against Ritz P = 20 (`all_seeds_5/breaking_points.csv`):\n")
    w(table(["ladder", "value", "error (%)"], [
        [r["ladder"], r["value"], f"{100*float(r['median_rel_l2']):.3g}"] for r in breaks
        if (r["variant"], r["op"], r["seed"]) == ("V2", "full", "0")]))
    w("Narrower patches raise the error gently. Amplitude has no effect (linearity). Cosine modes of 6 and above break it: training loads only contain modes up to 4.\n")

    w("### 4.9 V0 tuning\n")
    w("V0 was tuned by training four settings on seed 0 (learning rate 1e-4 or 3e-4, each with cosine decay or constant) and choosing the lowest best validation loss only (`all_seeds_5/tune_choice.json`). Seeds 1 to 4 were then trained with the chosen setting. Nothing else was changed.\n")
    w(table(["setting", "description", "best validation loss", "chosen"],
            [[k, TUNE["settings"][k], f"{v:.4f}", "yes" if k == TUNE["chosen"] else ""] for k, v in TUNE["best_val"].items()]))
    w(table(["test", "V0 untuned (%)", "V0t tuned (%)"], [[t, cell(get(fields, "V0", "full", "M1_median", test=t, ref_P="12")), cell(get(fields, "V0t", "full", "M1_median", test=t, ref_P="12"))] for t in ("A", "B1", "B2", "C_H3", "C_H6")]))
    w(f"Median deflection error on test A: V0 {val('V0','full','A'):.1f}% (untuned), V0t {val('V0t','full','A'):.1f}%, V1 {val('V1','full','A'):.2f}%, V2 {val('V2','full','A'):.3f}%. Source: `all_seeds_5/summary_fields.csv`. The V0t seed-0 run is the one that was used to choose, so its validation loss is optimistic; its test numbers are not used for the choice.\n")
    w("## 5. Design verification\n")
    w("The exhaustive sweep gives the true answer at each load level λ (scale of the 17 random design loads). Source: `report/figures_5seeds/true_optima_recomputed.json`.\n")
    w(table(["λ", "lightest plies", "mass (kg)", "best half-stack, outer first", "worst w (mm)", "f1 (Hz)"],
            [[l, o["plies"], f"{o['mass_kg']:.3f}", o["half_stack"], f"{o['w_mm']:.4f}", f"{o['f1_Hz']:.1f}"]
             for l, o in optima.items()]))
    w(fig("design_result.png", "Operator-found lay-up against the true lightest one, mean over seeds (source: all_seeds_5/design_verification.csv, report/figures_5seeds/true_optima_recomputed.json)."))
    rows = []
    for v, o in MODELS:
        run = "D1" if o == "full" else "D2"
        rs = [r for r in design if r["variant"] == v and r["run"] == run]
        rows.append([f"{v} {o}", f"{sum(r['found_plies'] == r['true_plies'] for r in rs)}/{len(rs)}",
                     f"{np.mean([int(r['rechecks']) for r in rs]):.0f}"])
    w(table(["model", "searches with the true ply count", "mean Ritz re-checks"], rows))
    w(f"""**Independent check.** All returned lay-ups were re-solved with a finite-element code, a sine-basis Ritz code and Ritz P = 20 (`all_seeds_5/design_verification.csv`, {len(verify)} rows). {fe_pass} of {len(verify)} pass the limits under FE. The largest difference in worst deflection from Ritz P = 12 is {100*fe_gap:.2f}% (FE), {100*sine_gap:.2f}% (sine) and {100*p20_gap:.2f}% (P = 20).

**Weakness.** The search re-checks the operator's best 300 plates per ply count with Ritz, so the operator only has to *rank* well enough; success here does not mean its values could be trusted unchecked. At λ = 0.25 the held-out loads never govern the optimum (preregistration), so the higher rungs are the ones that test unfamiliar loads.
""")
    w(anim("design_search", "The search: every lay-up of the sweep in grey, the feasible band in green, the operator's candidates and Ritz re-checks by ply count, and the final pick on the true optimum."))

    BO = read(RES / "balanced" / "balanced_optima.csv")
    BR = read(RES / "balanced" / "design_balanced_runs.csv")
    BV = read(RES / "balanced" / "design_balanced_verification.csv")
    w("## 5a. Balanced lay-ups\n")
    w("Balanced means the half-stack has as many +45 plies as -45 plies. The exhaustive sweep (`data/truth.npz`) already holds w and f1 for every plate, so the balanced optima are a filter, not a new solve (`balanced/balanced_optima.py`, `balanced/balanced_optima.csv`). Same limits and design loads as section 5.\n")
    w(table(["λ", "balanced: plies", "balanced half-stack, outer first", "w (mm)", "f1 (Hz)", "unbalanced half-stack", "w (mm)", "f1 (Hz)", "feasible stacks that are balanced"],
            [[r["lambda"], r["balanced_plies"], r["balanced_half_stack"], f"{float(r['balanced_worst_w_mm']):.4f}", f"{float(r['balanced_f1_Hz']):.1f}",
              r["unbalanced_half_stack"], f"{float(r['unbalanced_worst_w_mm']):.4f}", f"{float(r['unbalanced_f1_Hz']):.1f}",
              f"{int(r['balanced_feasible_stacks']):,} of {int(r['unbalanced_feasible_stacks']):,}"] for r in BO]))
    for r in BO:
        dw = 100 * (float(r["balanced_worst_w_mm"]) / float(r["unbalanced_worst_w_mm"]) - 1)
        same = r["balanced_plies"] == r["unbalanced_plies"]
        w(f"- λ = {r['lambda']}: the lightest balanced lay-up has {r['balanced_plies']} plies, "
          f"{'the same as' if same else 'not the same as'} the unbalanced optimum ({r['unbalanced_plies']}); its worst deflection is {float(r['balanced_worst_w_mm']):.4f} mm against {float(r['unbalanced_worst_w_mm']):.4f} mm ({dw:+.3f}%), "
          f"f1 {float(r['balanced_f1_Hz']):.1f} Hz against {float(r['unbalanced_f1_Hz']):.1f} Hz, and {int(r['balanced_feasible_stacks']):,} of the {int(r['unbalanced_feasible_stacks']):,} feasible stacks at that ply count are balanced (`balanced/balanced_optima.csv`).")
    w("")
    w("**Operator search restricted to balanced stacks** (V2 full, seeds 0 to 2; `balanced/design_balanced_runs.csv`, `balanced/design_balanced_verification.csv`). Every returned stack was re-solved with FE 64x32, FE 32x16, sine Ritz and Ritz P = 20.\n")
    rows = []
    for lam in ("0.25", "0.5", "0.75", "1.0"):
        rs = [r for r in BR if r["lambda"] == lam]
        vs = [v for v in BV if v["lambda"] == lam]
        rows.append([lam, rs[0]["true_balanced_plies"], f"{sum(r['found_plies'] == r['true_balanced_plies'] for r in rs)}/{len(rs)}",
                     rs[0]["plates_scored"], rs[0]["rechecks"], f"{sum(v['fe_feasible'] == 'True' for v in vs)}/{len(vs)}",
                     f"{100 * max(abs(float(v['fe64_w_mm']) / float(v['ritz12_w_mm']) - 1) for v in vs):.2f}",
                     f"{100 * max(abs(float(v['ritz20_w_mm']) / float(v['ritz12_w_mm']) - 1) for v in vs):.2f}",
                     f"{sum(r['balanced_check'] == 'True' for r in rs)}/{len(rs)}"])
    w(table(["λ", "true balanced plies", "searches finding it", "plates scored", "Ritz re-checks", "feasible under FE", "max FE vs Ritz P=12, w (%)", "max Ritz P=20 vs P=12, w (%)", "returned stack balanced"], rows))
    w("The returned stacks and per-solver numbers are in `balanced/design_balanced_verification.csv`.\n")
    w("## 5b. Knowing when it is wrong\n")
    w("Analysis only; no model was trained. The 2,000 near-limit plates of section 4.6 (reference margin within ±20%, λ = 0.25) were passed through the 5 seeds of V2 full and of V2 hold (`uncertainty/flags.py`, `uncertainty/flags_summary.csv`). A *wrong safe call* is a plate the ensemble (mean over seeds) calls feasible while Ritz P = 12 says it fails. **Rule A:** flag when mean + 2 standard deviations over seeds of the predicted worst deflection exceeds 1.06 mm while the mean does not. **Rule B:** flag when the relative residual of the operator's coefficients in the Ritz equations, largest over the 20 design loads and averaged over seeds, is above the 95th percentile of the same quantity on the 500 test A plates.\n")
    w(table(["model", "rule", "wrong safe calls", "caught", "caught (%)", "correct passes flagged needlessly", "needless (%)", "all flagged"],
            [[r["model"], r["rule"], r["wrong_safe_calls"], r["wrong_safe_caught"], f"{float(r['caught_pct']):.1f}", r["correct_flagged_needlessly"], f"{float(r['needless_pct']):.1f}", r["all_flagged"]] for r in FLAGS]))
    _fh = {r["rule"]: r for r in FLAGS if r["model"] == "V2 hold"}
    _ff = {r["rule"]: r for r in FLAGS if r["model"] == "V2 full"}
    w(f"""**What it shows.** For the hold-out V2, rule A alone catches {_fh['A ensemble']['wrong_safe_caught']} of {_fh['A ensemble']['wrong_safe_calls']} wrong safe calls ({float(_fh['A ensemble']['caught_pct']):.0f}%) and flags {_fh['A ensemble']['correct_flagged_needlessly']} correct passes; rule B catches {_fh['B physics residual']['wrong_safe_caught']} ({float(_fh['B physics residual']['caught_pct']):.0f}%) but flags {_fh['B physics residual']['correct_flagged_needlessly']} correct passes ({float(_fh['B physics residual']['needless_pct']):.0f}%); together they catch {_fh['A or B']['wrong_safe_caught']} ({float(_fh['A or B']['caught_pct']):.0f}%). For the full V2 there is {_ff['A ensemble']['wrong_safe_calls']} wrong safe call in 2,000 and both rules catch it. **Why it matters:** a residual check needs no reference solve, only the stiffness matrix, so it can run on a new design before anyone trusts it. **Weakness:** the residual threshold is the 95th percentile on test A by construction, so rule B flags about 5% of ordinary plates and many more outside the training region ({float(_fh['B physics residual']['needless_pct']):.0f}% of correct passes for the hold-out); the 95th-percentile threshold is itself a relative residual of {float(_ff['B physics residual']['residual_threshold_p95_testA']):.2f} (V2 full) and {float(_fh['B physics residual']['residual_threshold_p95_testA']):.2f} (V2 hold), so the residual works as a flag, not as a calibrated error estimate. Rule A needs five trained models.
""")
    w("## 6. Break-even\n")
    w("One *plate query* is one lay-up against 20 loads: deflection fields and first frequency (ply stresses left out for all methods). The same 200 test A plates were used for all methods. Source: `timing/retimed/timing_per_plate.csv`, `timing/retimed/breakeven.csv`, `timing/per_epoch_5seeds.csv`, `timing/retimed/timing.json` (re-timed in this goal by `timing/timing_5seeds.py`).\n")
    w(table(["method", "mode", "median time per plate (ms)"],
            [[r["method"], r["mode"], f"{1e3*float(r['median_s']):.3f}"] for r in timing]))
    one = be_rows("all on laptop", "batch of 200", "FE")
    w(table(["one-off cost", "seconds"], [
        ["data generation (train + validation), laptop, 1 thread", f"{float(one['data_s']):.1f}"],
        [f"V2 training, laptop: {per_epoch['V2_full_s0']['median_s_per_epoch']} s/epoch x 300", f"{float(one['V2_train_s']):,.0f}"],
        ["FREQ training, laptop", f"{float(one['FREQ_train_s']):.0f}"],
        [f"(V2 training on a T4 instead: {tmeta['t4_V2_s_per_epoch']} s/epoch x 300)", f"{300*tmeta['t4_V2_s_per_epoch']:,.0f}"]]))
    w("**Queries needed to pay back:**\n")
    w(breakeven_table())
    w(f"If V2 is trained on a T4 instead, the one-off cost falls {float(be_rows('all on laptop','batch of 200','FE')['one_off_s'])/float(be_rows('V2 training on a T4 instead','batch of 200','FE')['one_off_s']):.1f} times and so does every finite break-even count (second row); query times stay those of the laptop.\n")
    w("**Break-even as preregistered, next to the adjusted definition used above** (`timing/breakeven_preregistered_5seeds.csv`, `timing/retimed/breakeven.csv`):\n")
    pv = {r["item"]: r for r in PRE}
    k0 = list(pv)
    w(table(["quantity", "preregistered", "adjusted (this report)"], [
        ["C_data", f"{float(pv[k0[0]]['value']):.1f} s (generation time recorded when the data were built, `data/generation_times.json`; cannot be re-measured without rebuilding)", f"{float(pv[k0[1]]['value']):.1f} s (re-timed, 1 thread)"],
        ["C_train", f"longest of the 5 V2 full seeds + longest FREQ: {float(pv[k0[2]]['value']):.0f} + {float(pv[k0[3]]['value']):.0f} s (machines differ between seeds, section 7)", f"seed 0: {float(one['V2_train_s']):.0f} + {float(one['FREQ_train_s']):.0f} s"],
        ["query returns", "w, peak ply index, f1", "w and f1"],
        ["reference", "Ritz at P = 6 and P = 12; FE", "Ritz P = 12; FE"],
        ["c_ref, c_op", "not measured with the ply index; P = 6 not measured", "measured (table above)"],
        ["N*", pv[k0[-1]]["value"] + ": " + pv[k0[-1]]["status"], f"{nstar(be_rows('all on laptop', 'one plate at a time', 'FE'))} against FE, {nstar(be_rows('all on laptop', 'one plate at a time', 'Ritz'))} against Ritz (single plate)"]]))
    w(fig("breakeven.png", "Cumulative cost against number of queries (source: timing/retimed/breakeven.csv)."))
    w(f"""**Operator against Ritz, plainly:** one plate at a time it is slower ({single_op:.2f} ms against {single_ritz:.2f} ms) and never pays back.

**Why.** Ritz on a rectangle is a single 144 x 144 solve. V2 spends its time predicting a 144 x 144 matrix, which costs about as much. Batching shares that work ({batch_op:.2f} ms per plate against {batch_ritz:.2f} ms for batched Ritz). Ritz only covers simple geometries, whereas an operator can learn from any solver, so the fair comparison for a complex part is against FE ({fe_ms:.0f} ms per plate here). That case was **not tested**: V2 is itself built on the Ritz basis, so another geometry would need a different trunk and would likely lose some of this accuracy.

**Weaknesses.** FE used a fine 64 x 32 mesh; a coarser mesh would be faster and move the FE break-even up. Training ran on 8 threads, queries on 1. Times are medians on one laptop.
""")

    w("## 7. Training cost per run\n")
    w("Cost = median seconds per epoch x epochs trained (`timing/per_epoch_5seeds.csv`). Raw wall-clock totals are not used.\n")
    w(table(["run", "machine", "epochs", "median s/epoch", "cost (s)"],
            [[r["run"], r["device"], r["epochs"], r["median_s_per_epoch"], r["cost_s"]] for r in per_epoch.values()]))

    w("## 8. Does the 90 Hz floor rule out any lay-up?\n")
    w(f"Many lay-ups are below 90 Hz on their own (for example {int(low14['below_90Hz']):,} of the {int(low14['stacks']):,} 14-ply stacks), but **the number that meet the deflection limit and fail only the frequency floor is {rejected}**, over all ply counts and load levels (`report/floor_check.csv`). The design problem is a deflection problem.\n")

    w("## 9. Watching it work\n")
    w(anim("neural_operator_at_work", "Pressure load, network activations, predicted correction matrix, operator and true deflection, ply failure index, and the stack being improved one ply angle at a time at 14 plies."))
    w(anim("operator_vs_solver", "Six held-out lay-ups with held-out load patterns: true field, prediction, error and solve times."))
    w(anim("layup_morph", "Deflection as plies are added, for three stacking patterns, truth beside prediction."))
    if (REP / "figures" / "explorer_still.png").exists():
        w("[![explorer](figures/explorer_still.png)](explorer.html)\n\n*Interactive [explorer](explorer.html): choose a lay-up and a test load. It runs the V2 weights and a Ritz solver directly in the browser (no ONNX, no precomputed grid).*\n")

    w("## 10. Limitations and honest caveats\n")
    _short = {}
    for r in per_epoch.values():
        if int(r["epochs"]) < 300:
            _short.setdefault(r["run"].split("_")[0], []).append(int(r["epochs"]))
    _stop = "; ".join(f"{k}: {min(v)} to {max(v)} epochs in {len(v)} runs" for k, v in sorted(_short.items()))
    w(f"""- **Mixed hardware:** the first runs of seed 0 were trained on the laptop CPU, the rest, including seeds 3 and 4 and the V0 tuning, on Kaggle T4s (per run in section 7).
- **Runs that stopped before 300 epochs by early stopping** (from `timing/per_epoch_5seeds.csv`): {_stop}.
- **Five seeds as preregistered.** The V0 tuning chose its setting on seed 0, so V0t seed 0 is not an independent draw.
- **Break-even was redefined after seeing results:** per-epoch training cost from seed 0 instead of the longest of five seeds, a query without the ply index, and an added T4 row. The preregistered version cannot be computed because the ply-index query time and Ritz at P = 6 were never measured (section 6). See `results/exploratory.md`.
- **The H6 failure is NOT fixed.** The fine-wavelength loads (cosine modes 6 and above) still break every model; it was not retrained or re-tested here.
- **Cut-out geometry was NOT tested.** All results are for the full rectangle; the claim that matters for a neural operator (a geometry Ritz cannot handle) remains open.
- **Geometric nonlinearity was NOT checked.** Thin-plate linear theory throughout. {S5}
- **Physics:** in-plane stresses, one plate, one material, one boundary condition.
- **Loads finer than the 32 x 16 cell grid are not seen.**
- **V2/V3 load generalisation is by construction**, not learned.
- **Animations, the explorer and the video** were made from the first three seeds' seed-0 models; they are unchanged.
- **Phase 2 balanced search** used V2 full seeds 0 to 2 only.
""")
    w("## 11. Next steps\n")
    w("""1. Fix the fine-wavelength failure: add cosine modes up to 8 to training, or zero the correction for high modes, and re-test H6 (with a P = 20 reference).
2. Test the claim that matters for the operator: a geometry Ritz cannot handle (cut-out, stiffener), trained from FE.
3. Tune the other baselines the same way (only V0 was tuned) and repeat the h³ ablation with the full training set.
4. Add geometric nonlinearity, where classical solves become expensive.
""")
    text = "\n".join(md).replace("@@WH@@", S5)
    (REP / "report.md").write_text(text, encoding="utf-8", newline="\n")
    html(text)


def html(text):
    body = MarkdownIt("commonmark").enable("table").render(text)

    def embed(m):
        data = base64.b64encode((REP / m.group(1)).read_bytes()).decode()
        return f'src="data:image/png;base64,{data}"'

    body = re.sub(r'src="((?:figures_5seeds|figures|animations)/[^"]+\.png)"', embed, body)
    css = ("body{font:15px/1.55 system-ui,sans-serif;max-width:1000px;margin:30px auto;padding:0 16px}"
           "img{max-width:100%;border:1px solid #ddd}table{border-collapse:collapse;margin:12px 0;"
           "display:block;overflow-x:auto;font-size:13px}td,th{border:1px solid #ccc;padding:4px 8px}"
           "th{background:#f2f2f2}h2{border-bottom:1px solid #ccc;margin-top:36px}")
    (REP / "report.html").write_text(
        f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>Laminate neural-operator '
        f'pilot report</title><style>{css}</style></head><body>{body}</body></html>', encoding="utf-8")
    print("wrote report.md, report.html")


if __name__ == "__main__":
    build()
