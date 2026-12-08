"""T10: assemble REPORT.md, figures and results/summary.json from result files.

Tables are generated. The "Reading of the results" section is written by hand
after the runs; it is kept in results/reading.md and copied in unchanged.

    python -m src.report [--out results]
"""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                       # noqa: E402

from .config import CFG, RESULTS, ROOT   # noqa: E402

PASS = {"M1": (0.01, 0.05), "M2": (0.01, 0.03), "M3": (0.03, 0.10)}


def read_csv(path):
    if not path.exists():
        return []
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def table(header, rows):
    if not rows:
        return "_Not available: the runs that produce this table have not finished._\n"
    out = ["| " + " | ".join(header) + " |", "|" + "---|" * len(header)]
    out += ["| " + " | ".join(str(v) for v in r) + " |" for r in rows]
    return "\n".join(out) + "\n"


def mean_std(values):
    v = np.array(values, dtype=float)
    return v.mean(), v.std(ddof=1) if len(v) > 1 else float("nan")


def grouped(rows, keys, column):
    g = defaultdict(list)
    for r in rows:
        g[tuple(r[k] for k in keys)].append(float(r[column]))
    return {k: mean_std(v) for k, v in sorted(g.items())}


def pct(ms):
    return f"{100 * ms[0]:.3g} ± {100 * ms[1]:.2g}"


def field_tables(rows):
    rows = [r for r in rows if r["ref_P"] == str(CFG["ritz"]["P_ref"])]
    out = []
    for metric, (med_line, p95_line) in PASS.items():
        med = grouped(rows, ("variant", "op", "test"), f"{metric}_median")
        p95 = grouped(rows, ("variant", "op", "test"), f"{metric}_p95")
        body = []
        for (v, op, t), m in med.items():
            verdict = "-"
            if t == "A" and v in ("V2", "V3"):
                verdict = "pass" if m[0] <= med_line and p95[v, op, t][0] <= p95_line else "FAIL"
            body.append([v, op, t, pct(m), pct(p95[v, op, t]), verdict])
        out.append(f"### {metric} (%, mean ± sd over seeds)\n\n"
                   + table(["model", "operator", "test", "median", "95th", "pass line"], body))
    a = {k[:2]: v[0] for k, v in grouped(rows, ("variant", "op", "test"), "M1_median").items()
         if k[2] == "A"}
    med = grouped(rows, ("variant", "op", "test"), "M1_median")
    body = [[v, op, t, f"{m[0] / a[v, op]:.2f}", "degraded" if m[0] / a[v, op] > 3 else ""]
            for (v, op, t), m in med.items() if t != "A" and (v, op) in a]
    out.append("### M6 extrapolation penalty (median M1 / median M1 on A)\n\n"
               + table(["model", "operator", "test", "ratio", "flag"], body))
    return "\n".join(out)


def figures(res, rows):
    fig_dir = res / "figures"
    fig_dir.mkdir(exist_ok=True)
    made = []
    for f in sorted(res.glob("examples_*.npz")):
        d = np.load(f)
        tag = f.stem.replace("examples_", "")
        order = np.argsort(d["err"][::37][:len(d["w"])])
        picks = [("typical", order[len(order) // 2]), ("worst", order[-1])]
        fig, ax = plt.subplots(2, 3, figsize=(11, 4.6), constrained_layout=True)
        for row, (label, i) in enumerate(picks):
            w, ref = d["w"][i].reshape(33, 17) * 1e3, d["ref"][i].reshape(33, 17) * 1e3
            lim = np.abs(ref).max()
            for col, (title, z, v) in enumerate((("reference", ref, lim), ("prediction", w, lim),
                                                 ("error", w - ref, np.abs(w - ref).max()))):
                im = ax[row, col].imshow(z.T, origin="lower", extent=[0, 0.5, 0, 0.25],
                                         cmap="RdBu_r", vmin=-v, vmax=v)
                ax[row, col].set_title(f"{label}: {title} (mm)")
                fig.colorbar(im, ax=ax[row, col], shrink=0.7)
        fig.savefig(fig_dir / f"fields_{tag}.png", dpi=150)
        plt.close(fig)
        made.append(f"fields_{tag}.png")
        plt.figure(figsize=(5, 3.2))
        plt.hist(np.log10(d["err"]), bins=60)
        plt.xlabel("log10 relative L2 error of w (test A)")
        plt.ylabel("samples")
        plt.tight_layout()
        plt.savefig(fig_dir / f"hist_{tag}.png", dpi=150)
        plt.close()
        made.append(f"hist_{tag}.png")
    use = [r for r in rows if r["ref_P"] == str(CFG["ritz"]["P_ref"]) and r["op"] == "hold"
           and r["test"].startswith("C_")]
    if use:
        med = grouped(use, ("variant", "test"), "M1_median")
        variants = sorted({k[0] for k in med})
        fams = sorted({k[1] for k in med})
        plt.figure(figsize=(8, 3.5))
        for i, v in enumerate(variants):
            plt.bar(np.arange(len(fams)) + i * 0.8 / len(variants),
                    [100 * med.get((v, f), (np.nan,))[0] for f in fams],
                    width=0.8 / len(variants), label=v)
        plt.xticks(np.arange(len(fams)) + 0.3, [f[2:] for f in fams])
        plt.yscale("log")
        plt.ylabel("median relative L2 error of w (%)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(fig_dir / "load_families.png", dpi=150)
        plt.close()
        made.append("load_families.png")
    return made


def main(out=RESULTS):
    res = Path(out)
    truth = json.loads((res / "truth.json").read_text()) if (res / "truth.json").exists() else None
    fields = read_csv(res / "metrics_fields.csv")
    freq = read_csv(res / "metrics_frequency.csv")
    dec = read_csv(res / "metrics_decisions.csv")
    lin = read_csv(res / "metrics_linearity.csv")
    design = read_csv(res / "design_runs.csv")
    checks = read_csv(res / "design_verification.csv")
    even = read_csv(res / "breakeven.csv")
    floor = read_csv(res / "solver_truncation_floor.csv")
    breaks = read_csv(res / "breaking_points.csv")
    figs = figures(res, fields) if fields else []
    reading = (res / "reading.md").read_text(encoding="utf-8") if (res / "reading.md").exists() \
        else "_To be written after all runs have finished._\n"
    prereg = (res / "preregistration.md").read_text(encoding="utf-8")
    deviations = prereg[prereg.index("## Deviations"):]
    lim = CFG["design"]["frozen"]
    md = ["# Laminate neural-operator pilot: report\n",
          "## Setup\n",
          "0.5 m x 0.25 m symmetric laminate, all edges simply supported, T300/5208-type plies of "
          "0.125 mm, angles 0/±45/90, half-stack n = 3 to 10. Reference: Legendre-Ritz P = 12. "
          f"Frozen limits: w_lim = {lim['w_lim'] * 1e3:.4g} mm, f_min = {lim['f_min']:g} Hz; 20 design "
          "loads (3 named + 17 from H1-H6 scaled by 0.25).\n"]
    if truth:
        md += ["## True optimum (exhaustive search)\n",
               table(["plies", "stacks", "unique plates", "feasible stacks", "feasible fraction",
                      "min worst w (mm)"],
                     [[r["plies"], r["stacks"], r["plates"], r["feasible_stacks"],
                       f"{r['feasible_fraction']:.2%}", f"{r['min_worst_w_mm']:.3f}"]
                      for r in truth["per_n"]]),
               table(["quantity", "value"], [[k, v] for k, v in truth.get("optimum", {}).items()]),
               "### Difficulty ladder (scale of the 17 random loads)\n",
               table(["lambda", "lightest plies", "feasible stacks", "min w/h", "governing load",
                      "feasible plates governed by a held-out load"],
                     [[e["lambda"], 2 * e["n_opt"] if e["n_opt"] else "none",
                       e.get("feasible_stacks", "-"),
                       f"{e['min_w_over_h']:.2f}" if "min_w_over_h" in e else "-",
                       e.get("governing_load", "-"),
                       f"{e['feasible_plates_governed_by_held_out']:.0%}"
                       if "governing_load" in e else "-"]
                      for e in truth["lambda_ladder"]])]
    md += ["## Accuracy\n", field_tables(fields) if fields else table([], []),
           "### M4 frequency\n",
           table(["operator", "test", "median %", "max %"],
                 [[*k, pct(v), pct(grouped(freq, ("op", "test"), "M4_max")[k])]
                  for k, v in grouped(freq, ("op", "test"), "M4_median").items()] if freq else []),
           "### M5 constraint decisions\n",
           table(["model", "operator", "false feasible %", "false infeasible %"],
                 [[*k, pct(v), pct(grouped(dec, ("variant", "op"), "false_infeasible")[k])]
                  for k, v in grouped(dec, ("variant", "op"), "false_feasible").items()] if dec else []),
           "### M9 linearity (largest over seeds)\n",
           table(["model", "operator", "scaling", "superposition"],
                 [[v, op, f"{max(float(r['scaling']) for r in lin if (r['variant'], r['op']) == (v, op)):.1e}",
                   f"{max(float(r['superposition']) for r in lin if (r['variant'], r['op']) == (v, op)):.1e}"]
                  for v, op in sorted({(r["variant"], r["op"]) for r in lin})]),
           "### Solver truncation error (P = 12 against P = 20)\n",
           table(["test", "M1 median %", "M1 95th %"],
                 [[r["test"], f"{100 * float(r['M1_median']):.3g}", f"{100 * float(r['M1_p95']):.3g}"]
                  for r in floor]),
           "### Breaking-point ladders (seed 0, against P = 20)\n",
           table(["model", "operator", "ladder", "value", "median error %"],
                 [[r["variant"], r["op"], r["ladder"], r["value"],
                   f"{100 * float(r['median_rel_l2']):.3g}"] for r in breaks]),
           "## Design runs (M7, M8, M10)\n",
           table(["run", "model", "seed", "lambda", "true plies", "found plies", "regret",
                  "FE feasible", "rechecks", "seconds"],
                 [[r["run"], r["variant"], r["seed"], r["lambda"], r["true_plies"], r["found_plies"],
                   r.get("regret_plies", ""), r.get("fe_feasible", ""), r["rechecks"],
                   f"{float(r['seconds']):.1f}"] for r in design]),
           "## Independent verification of returned optima\n",
           table(list(checks[0].keys()) if checks else [], [list(r.values()) for r in checks]),
           "## Break-even\n",
           table(["model", "operator", "device", "mode", "reference", "c_ref (s)", "c_op (s)", "N*"],
                 [[r["variant"], r["op"], r["device"], r["mode"], r["reference"],
                   f"{float(r['c_ref_s']):.2e}", f"{float(r['c_op_s']):.2e}",
                   r["N_star"] if r["N_star"] == "never" else f"{float(r['N_star']):.3g}"]
                  for r in even]),
           ("Queries used by one design run (M): "
            + ", ".join(sorted({r["queries"] for r in design})) + "\n") if design else "",
           "## Figures\n", "".join(f"![{f}](results/figures/{f})\n\n" for f in figs),
           "## Reading of the results\n", reading,
           deviations,
           "## Limits\n",
           "Thin-plate linear theory (no transverse shear, no geometric nonlinearity); in-plane ply "
           "stresses only; one plate, one material, one boundary condition; load detail below the "
           "32 x 16 cell grid is not seen. For V2/V3 load generalisation follows from linearity and "
           "the exact load projection, not from learning.\n"]
    (ROOT / "REPORT.md").write_text("\n".join(md), encoding="utf-8", newline="\n")
    summary = {"frozen": lim, "optimum": truth and truth.get("optimum"),
               "M1_median_A": {"/".join(k[:2]): v[0] for k, v in grouped(
                   [r for r in fields if r["test"] == "A" and r["ref_P"] == "12"],
                   ("variant", "op", "test"), "M1_median").items()},
               "design": design, "breakeven": even}
    (res / "summary.json").write_text(json.dumps(summary, indent=1))
    print("wrote REPORT.md and summary.json")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(RESULTS))
    main(ap.parse_args().out)
