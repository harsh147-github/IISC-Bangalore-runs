"""Figures (200 dpi) and two derived data files for the report. Run from the project root:

    python results/report/make_figures.py
"""
import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import predict, stacks, truth  # noqa: E402
from src.config import CFG  # noqa: E402
from src.train import load_model  # noqa: E402

REP = ROOT / "results" / "report"
FIG = REP / "figures_5seeds"
ALL = ROOT / "results" / "all_seeds_5"
TIM = ROOT / "results" / "timing"
FIG.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({"font.size": 10, "axes.grid": True, "grid.alpha": 0.3})

MODELS = [("V0", "full"), ("V0t", "full"), ("V1", "full"), ("V2", "full"), ("V3", "full"), ("V2", "hold"),
          ("V2noh", "hold"), ("FREQ", "full"), ("FREQ", "hold")]
COLOR = {("V0", "full"): "#999999", ("V0t", "full"): "#d55e00", ("V1", "full"): "#e69f00", ("V2", "full"): "#0072b2",
         ("V3", "full"): "#009e73", ("V2", "hold"): "#56b4e9", ("V2noh", "hold"): "#cc79a7",
         ("FREQ", "full"): "#333333", ("FREQ", "hold"): "#aaaaaa"}
EXT = [0, CFG["plate"]["a"], 0, CFG["plate"]["b"]]
TUNE = json.loads((ROOT / "results" / "all_seeds_5" / "tune_choice.json").read_text())["chosen"]
W_LIM, F_MIN = CFG["design"]["frozen"]["w_lim"], CFG["design"]["frozen"]["f_min"]


def read(path):
    with open(path, encoding="utf-8") as fh:
        return list(csv.DictReader(fh))


def save(fig, name):
    fig.savefig(FIG / name, dpi=200)
    plt.close(fig)
    print("wrote", name, flush=True)


def label(v, o):
    return f"{v} {o}"


def training_curves():
    fig, ax = plt.subplots(2, 5, figsize=(18, 6.5), constrained_layout=True)
    for a, (v, o) in zip(ax.ravel(), MODELS):
        for seed in range(5):
            name = (f"V0tune_{TUNE}" if seed == 0 else f"V0tuned_s{seed}") if v == "V0t" else f"{v}_{o}_s{seed}"
            p = ROOT / "runs" / name / "log.csv"
            if not p.exists():
                continue
            rows = {int(r["epoch"]): float(r["val_loss"]) for r in read(p)}
            x = np.array(sorted(rows))
            y = np.array([rows[i] for i in x])
            if v == "V3":
                y = np.clip(y + 0.5, 1e-7, None)
            a.semilogy(x, y, lw=1, label=f"seed {seed}")
        a.set_title(label(v, o))
        a.set_xlabel("epoch")
        a.set_ylabel("validation loss + 0.5" if v == "V3" else "validation loss")
        a.legend(fontsize=8)
    for a in ax.ravel()[len(MODELS):]:
        a.set_visible(False)
    save(fig, "training_curves.png")


def stats(rows, v, o, test, metric):
    x = [100 * float(r[metric]) for r in rows
         if (r["variant"], r["op"], r["test"], r["ref_P"]) == (v, o, test, "12")]
    if not x:
        return np.nan, 0, 0
    return np.mean(x), np.mean(x) - min(x), max(x) - np.mean(x)


def bars(ax, rows, models, tests, metric, names):
    width = 0.85 / len(models)
    for i, (v, o) in enumerate(models):
        s = np.array([stats(rows, v, o, t, metric) for t in tests])
        ax.bar(np.arange(len(tests)) + i * width, s[:, 0], width, yerr=s[:, 1:].T,
               color=COLOR[v, o], label=label(v, o), error_kw={"lw": 0.8, "capsize": 2})
    ax.set_xticks(np.arange(len(tests)) + width * (len(models) - 1) / 2, names)
    ax.set_yscale("log")


def test_set_errors(rows):
    models = [m for m in MODELS if m[0] != "FREQ"]
    fam = [f"H{i}" for i in range(1, 7)]
    fig, ax = plt.subplots(3, 1, figsize=(11, 10.5), constrained_layout=True)
    for a, title, tests, names in (
            (ax[0], "A (unseen lay-ups), B1 (20 plies), B2 (held-out lay-up region)",
             ["A", "B1", "B2"], ["A", "B1", "B2"]),
            (ax[1], "C: unfamiliar load patterns on unseen lay-ups", [f"C_{f}" for f in fam], fam),
            (ax[2], "D: unfamiliar load patterns on held-out lay-ups", [f"D_{f}" for f in fam], fam)):
        bars(a, rows, models, tests, "M1_median", names)
        a.set_title(title)
        a.set_ylabel("median deflection error (%)")
    ax[0].legend(ncol=6, fontsize=8)
    save(fig, "errors_by_test_set.png")


def version_comparison(rows):
    models = [("V0", "full"), ("V0t", "full"), ("V1", "full"), ("V2", "full"), ("V3", "full")]
    tests = ["A", "B1", "B2", "C_H3", "C_H6"]
    fig, ax = plt.subplots(3, 1, figsize=(9, 9), constrained_layout=True)
    for a, metric, title in zip(ax, ("M1_median", "M2_median", "M3_median"),
                                ("Deflection field error", "Peak deflection error",
                                 "Peak failure index error")):
        bars(a, rows, models, tests, metric, tests)
        a.set_title(title + " (median over samples; bar = mean over seeds, whisker = min-max)")
        a.set_ylabel("%")
    ax[0].legend(ncol=4, fontsize=8)
    save(fig, "version_comparison.png")


def field_examples():
    model = load_model(ROOT / "runs" / "V2_full_s0")
    cases = [("A", 3, 0), ("C_H3", 10, 1), ("C_H6", 20, 2), ("D_H4", 5, 3), ("D_H5", 40, 4)]
    fig, ax = plt.subplots(len(cases), 3, figsize=(11, 2.2 * len(cases)), constrained_layout=True)
    from src import ritz
    r = ritz.get(CFG["ritz"]["P_ref"])
    for row, (test, i, j) in enumerate(cases):
        d = np.load(ROOT / "data" / f"test_{test}.npz")
        s = np.column_stack([d["xi"][i:i + 1], d["n"][i:i + 1] / 10])
        w, _ = predict.fields(model, d["q"][i, j:j + 1], s, d["h"][i:i + 1])
        ref = (r.E_w @ d["c"][i, j]).reshape(33, 17) * 1e3
        w = w[0].reshape(33, 17) * 1e3
        err = 100 * np.linalg.norm(w - ref) / np.linalg.norm(ref)
        lim = np.abs(ref).max()
        for col, (z, v, title) in enumerate((
                (ref, lim, f"{test}: true (Ritz), {2 * d['n'][i]} plies"),
                (w, lim, "V2 full prediction"),
                (w - ref, np.abs(w - ref).max(), f"error, rel. L2 {err:.2f}%"))):
            im = ax[row, col].imshow(z.T, origin="lower", extent=EXT, cmap="RdBu_r", vmin=-v, vmax=v)
            ax[row, col].set_title(title, fontsize=9)
            ax[row, col].grid(False)
            fig.colorbar(im, ax=ax[row, col], shrink=0.8, label="mm")
    save(fig, "predicted_vs_true.png")


def mass(n):
    return (CFG["material"]["rho"] * 2 * n * CFG["material"]["ply_t"]
            * CFG["plate"]["a"] * CFG["plate"]["b"])


def truth_checks():
    table = truth.load_truth()
    floor, best = [], {}
    for lam in CFG["design"]["lambda_ladder"]:
        rows, n_opt = truth.evaluate_limits(table, W_LIM, F_MIN, lam)
        for n in stacks.NS:
            t = table[f"n{n}"]
            inv = stacks.unique_plates(n)[2]
            stiff = truth.worst_w(t, lam) <= W_LIM
            low = t[:, 2] < F_MIN
            floor.append({"lambda": lam, "plies": 2 * n, "stacks": int(len(inv)),
                          "meet_deflection": int(stiff[inv].sum()),
                          "below_90Hz": int(low[inv].sum()),
                          "rejected_by_90Hz_only": int((stiff & low)[inv].sum())})
        t = table[f"n{n_opt}"]
        k = int(np.argmax(truth.margin(truth.worst_w(t, lam), t[:, 2], W_LIM, F_MIN)))
        codes = stacks.unique_plates(n_opt)[1][k]
        best[str(lam)] = {"plies": 2 * n_opt, "mass_kg": mass(n_opt),
                          "half_stack": " ".join(str(CFG["angles"][c]) for c in codes),
                          "w_mm": float(truth.worst_w(t[k:k + 1], lam)[0] * 1e3),
                          "f1_Hz": float(t[k, 2])}
    with open(REP / "floor_check.csv", "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(floor[0]))
        wr.writeheader()
        wr.writerows(floor)
    (FIG / "true_optima_recomputed.json").write_text(json.dumps(best, indent=1))
    return best


def design_figure(best):
    runs = read(ALL / "design_runs.csv")
    ver = {(r["variant"], r["run"], r["seed"], r["lambda"]): r
           for r in read(ALL / "design_verification.csv")}
    lams = [str(x) for x in CFG["design"]["lambda_ladder"]]
    groups = [("V0", "D1"), ("V0t", "D1"), ("V1", "D1"), ("V2", "D1"), ("V3", "D1"), ("V2", "D2"), ("V2noh", "D2")]
    colors = [COLOR[v, "full" if d == "D1" else "hold"] for v, d in groups]
    fig, ax = plt.subplots(4, 1, figsize=(11, 12), constrained_layout=True)
    keys = (("plies", "ply count"), ("mass_kg", "mass (kg)"), ("w_mm", "worst deflection (mm)"),
            ("f1_Hz", "first frequency (Hz)"))
    width = 0.85 / (len(groups) + 1)
    for a, (key, title) in zip(ax, keys):
        a.bar(np.arange(len(lams)), [best[l][key] for l in lams], width, color="black",
              label="true lightest (sweep)")
        for i, (v, d) in enumerate(groups):
            y = []
            for l in lams:
                vals = []
                for r in runs:
                    k = (r["variant"], r["run"], r["seed"], r["lambda"])
                    if k[:2] == (v, d) and float(r["lambda"]) == float(l) and k in ver:
                        c = ver[k]
                        n = int(c["plies"]) // 2
                        vals.append({"plies": 2 * n, "mass_kg": mass(n),
                                     "w_mm": float(c["ritz12_w_mm"]),
                                     "f1_Hz": float(c["ritz12_f1"])}[key])
                y.append(np.mean(vals) if vals else np.nan)
            a.bar(np.arange(len(lams)) + (i + 1) * width, y, width, color=colors[i],
                  label=f"{v} {d}")
        a.set_title(title)
        a.set_xticks(np.arange(len(lams)) + width * len(groups) / 2, [f"load scale {l}" for l in lams])
    ax[2].axhline(W_LIM * 1e3, color="red", lw=1, ls="--")
    ax[3].axhline(F_MIN, color="red", lw=1, ls="--")
    ax[0].legend(ncol=4, fontsize=8)
    ax[0].set_ylim(0, 27)
    save(fig, "design_result.png")


def breakeven_figure():
    even = read(TIM / "retimed" / "breakeven.csv")
    lap = [r for r in even if r["scenario"] == "all on laptop"]
    t4 = [r for r in even if r["scenario"] != "all on laptop"]
    fig, ax = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True, sharey=True)
    q = np.logspace(1, 8, 200)
    for a, mode in zip(ax, ("one plate at a time", "batch of 200")):
        rows = [r for r in lap if r["query_mode"] == mode]
        ref = {r["reference"]: float(r["c_ref_s"]) for r in rows}
        op = float(rows[0]["c_op_s"])
        a.loglog(q, q * ref["FE"], color="#d55e00", label="FE")
        a.loglog(q, q * ref["Ritz"], color="#009e73", label="Ritz")
        a.loglog(q, float(rows[0]["one_off_s"]) + q * op, color="#0072b2",
                 label="V2, trained on laptop")
        a.loglog(q, float(t4[0]["one_off_s"]) + q * op, color="#0072b2", ls="--",
                 label="V2, trained on a T4")
        for r in rows:
            if r["N_star_plate_queries"] != "never":
                x = float(r["N_star_plate_queries"])
                a.axvline(x, color="grey", lw=0.8, ls=":")
                a.annotate(f"pays back vs {r['reference']}: {x:,.0f}", (x, 1), rotation=90,
                           fontsize=8, ha="right")
        a.set_title(f"queries: {mode}")
        a.set_xlabel("number of plate queries (one lay-up, 20 loads)")
    ax[0].set_ylabel("cumulative time on the laptop CPU (s)")
    ax[0].legend(fontsize=8)
    save(fig, "breakeven.png")


def main():
    rows = read(ALL / "metrics_fields.csv")
    training_curves()
    test_set_errors(rows)
    version_comparison(rows)
    field_examples()
    design_figure(truth_checks())
    breakeven_figure()


if __name__ == "__main__":
    main()
