"""T7: metrics M1-M6, M9 for every finished run, plus breaking-point sweeps.

    python -m src.evaluate [--data data] [--runs runs] [--out results]
(M7, M8 come from design.py; M10 is the seed spread, computed in report.py.)
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import torch

from . import loads, predict, ritz, stacks, truth
from .config import CFG, DATA, RESULTS, RUNS
from .train import load_model

TESTS = ["A", "B1", "B2"] + [f"{g}_{f}" for g in "CD" for f in loads.FAMILIES]


def rel_l2(p, r):
    return np.linalg.norm(p - r, axis=1) / np.linalg.norm(r, axis=1)


def reference(data_dir, name, P):
    """Flattened inputs and reference fields of one test file at order P."""
    d = np.load(Path(data_dir) / f"test_{name}.npz")
    ns, nl = d["q"].shape[:2]
    rep = lambda a: np.repeat(a, nl, axis=0)                      # noqa: E731
    out = {"q": d["q"].reshape(ns * nl, -1), "codes": rep(d["codes"]), "n": rep(d["n"]),
           "s": rep(np.column_stack([d["xi"], d["n"] / 10])), "h": rep(d["h"]),
           "xi_plate": d["xi"], "n_plate": d["n"], "h_plate": d["h"]}
    r = ritz.get(P)
    if P == CFG["ritz"]["P_ref"]:
        c, f1 = d["c"], d["f1"]
    else:
        c = np.array([r.solve(d["xi"][i], d["h"][i], d["q"][i].T).T for i in range(ns)])
        f1 = np.array([r.f1(d["xi"][i], d["h"][i]) for i in range(ns)])
    c = c.reshape(ns * nl, -1)
    out["w"] = c @ r.E_w.T
    out["kappa"] = np.stack([c @ r.E_k[i].T for i in range(3)], axis=1)
    out["fi"] = predict.peak_failure_index(out["codes"], out["n"], out["kappa"])
    out["f1"] = f1
    return out


def field_errors(w, kappa, fi, ref):
    wmax, rmax = np.abs(w).max(1), np.abs(ref["w"]).max(1)
    return {"M1": rel_l2(w, ref["w"]), "M2": np.abs(wmax / rmax - 1),
            "M3": np.abs(fi / ref["fi"] - 1),
            "kappa": rel_l2(kappa.reshape(len(w), -1), ref["kappa"].reshape(len(w), -1))}


def summarise(err):
    return {f"{k}_{s}": float(f(v)) for k, v in err.items()
            for s, f in (("median", np.median), ("p95", lambda a: np.percentile(a, 95)),
                         ("max", np.max))}


def linearity_error(model, seed=7):
    """M9, in float64."""
    m = model.double()
    if hasattr(m, "set_grid"):
        m.set_grid(*__import__("src.models", fromlist=["x"]).grid_points())
    rng = np.random.default_rng(seed)
    q1 = loads.sample("train", 64, rng)
    q2 = loads.sample("H4", 64, rng)
    n = rng.integers(3, 11, 64)
    s = np.column_stack([rng.uniform(-0.5, 0.5, (64, 3)), n / 10])
    h = 2 * n * CFG["material"]["ply_t"]
    f = lambda q: predict.fields(m, q, s, h)[0]                   # noqa: E731
    w1, w2 = f(q1), f(q2)
    scale = np.linalg.norm(w1, axis=1)
    sc = max(np.linalg.norm(f(a * q1) - a * w1, axis=1).__truediv__(abs(a) * scale).max()
             for a in (3.0, -1.0))
    sup = (np.linalg.norm(f(q1 + q2) - w1 - w2, axis=1)
           / (scale + np.linalg.norm(w2, axis=1))).max()
    return float(sc), float(sup)


def near_limit_plates(table, w_lim, f_min, lam, band=0.2, count=2000, seed=11):
    """Plates (n, index) whose reference margin is within +-band."""
    pool = []
    for n in stacks.NS:
        t = table[f"n{n}"]
        m = truth.margin(truth.worst_w(t, lam), t[:, 2], w_lim, f_min)
        pool += [(n, int(i), float(m[i]), float(truth.worst_w(t[i:i + 1], lam)[0]),
                  float(t[i, 2])) for i in np.flatnonzero(np.abs(m) <= band)]
    rng = np.random.default_rng(seed)
    pick = rng.permutation(len(pool))[:count]
    return [pool[i] for i in pick]


def constraint_decisions(model, head, near, w_lim, f_min, lam):
    """M5: false-feasible = P(pred pass | ref fail); false-infeasible likewise."""
    _, n, xi, h = stacks.plate_arrays([(p[0], p[1]) for p in near])
    s = np.column_stack([xi, n / 10])
    w = predict.worst_deflection(model, s, h, loads.design_set(lam))
    f = predict.frequency(head, s, h)
    pred = truth.margin(w, f, w_lim, f_min) >= 0
    ref = np.array([p[2] >= 0 for p in near])
    return {"n_near": len(near), "n_ref_pass": int(ref.sum()),
            "false_feasible": float(pred[~ref].mean()) if (~ref).any() else float("nan"),
            "false_infeasible": float((~pred[ref]).mean()) if ref.any() else float("nan")}


def breaking_points(model, seed=5, n_plates=40, n_loads=10):
    """Preregistered ladders: patch width, cosine mode, amplitude, xi1 depth."""
    rng = np.random.default_rng(seed)
    plates = stacks.make_splits()["C"][:n_plates]
    ref_r = ritz.get(CFG["ritz"]["P_check"])

    def error(pl, q):
        _, n, xi, h = stacks.plate_arrays(pl)
        s = np.column_stack([xi, n / 10])
        w, _ = predict.fields(model, np.tile(q, (len(pl), 1)), np.repeat(s, len(q), 0),
                              np.repeat(h, len(q)))
        ref = np.vstack([(ref_r.E_w @ ref_r.solve(xi[i], h[i], q.T)).T for i in range(len(pl))])
        return float(np.median(rel_l2(w, ref)))

    base = loads.sample("train", n_loads, rng)
    rows = []
    for sig in (0.120, 0.060, 0.030, 0.020, 0.012, 0.008):
        q = np.array([loads.gaussian(3000, rng.uniform(0.1, 0.4), rng.uniform(0.05, 0.2),
                                     sig).ravel() for _ in range(n_loads)])
        rows.append(("patch_sigma_m", sig, error(plates, q)))
    for mode in (2, 4, 6, 8, 10, 12):
        q = np.array([loads.cosine_mode(3000, mode, k).ravel() for k in (1, mode)])
        rows.append(("cosine_mode", mode, error(plates, q)))
    for amp in (1, 3, 10, 30):
        rows.append(("amplitude_factor", amp, error(plates, amp * base)))
    for lo in (0.0, 0.3, 0.45, 0.6, 0.75, 0.9):
        pool = [(n, int(i)) for n in range(5, 10)
                for i in np.flatnonzero((stacks.CFG["splits"]["b2_sign"] * stacks.xi_of(n)[:, 0] >= lo)
                                        & (stacks.CFG["splits"]["b2_sign"] * stacks.xi_of(n)[:, 0] < lo + 0.15))]
        if pool:
            pick = [pool[i] for i in rng.permutation(len(pool))[:n_plates]]
            rows.append(("xi1_from", lo, error(pick, base)))
    return rows


def write_csv(path, rows):
    if not rows:
        return
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(path, "w", newline="", encoding="utf-8") as fh:
        wr = csv.DictWriter(fh, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)


def evaluate(data_dir=DATA, run_root=RUNS, out=RESULTS):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    runs = sorted(p.parent for p in Path(run_root).glob("*/done.json"))
    P_ref, P_chk = CFG["ritz"]["P_ref"], CFG["ritz"]["P_check"]
    refs = {(t, P): reference(data_dir, t, P) for t in TESTS for P in (P_ref, P_chk)}
    floor = []
    for t in TESTS:
        a, b = refs[t, P_ref], refs[t, P_chk]
        floor.append({"test": t, **summarise(field_errors(a["w"], a["kappa"], a["fi"], b))})
    write_csv(out / "solver_truncation_floor.csv", floor)
    lim = CFG["design"]["frozen"]
    lam = CFG["design"]["lambda_primary"]
    near = near_limit_plates(truth.load_truth(), lim["w_lim"], lim["f_min"], lam)
    metrics, freq, decisions, linear, breaks = [], [], [], [], []
    for run in runs:
        variant, op, seed = run.name.rsplit("_", 2)
        tag = {"variant": variant, "op": op, "seed": int(seed[1:])}
        model = load_model(run, device)
        if variant == "FREQ":
            for t in ("A", "B1", "B2"):
                r = refs[t, P_ref]
                s = np.column_stack([r["xi_plate"], r["n_plate"] / 10])
                e = np.abs(predict.frequency(model, s, r["h_plate"]) / r["f1"] - 1)
                freq.append({**tag, "test": t, "M4_median": float(np.median(e)),
                             "M4_max": float(e.max())})
            continue
        head_dir = Path(run_root) / f"FREQ_{op}_{seed}"
        for t in TESTS:
            r = refs[t, P_ref]
            w, k = predict.fields(model, r["q"], r["s"], r["h"])
            fi = predict.peak_failure_index(r["codes"], r["n"], k)
            for P in (P_ref, P_chk):
                metrics.append({**tag, "test": t, "ref_P": P,
                                **summarise(field_errors(w, k, fi, refs[t, P]))})
            if t == "A" and tag["seed"] == 0:
                np.savez(out / f"examples_{variant}_{op}.npz", w=w[::37], ref=r["w"][::37],
                         err=rel_l2(w, r["w"]))
        if (head_dir / "best.pt").exists():
            decisions.append({**tag, **constraint_decisions(
                model, load_model(head_dir, device), near, lim["w_lim"], lim["f_min"], lam)})
        if tag["seed"] == 0:
            breaks += [{**tag, "ladder": a, "value": b, "median_rel_l2": c}
                       for a, b, c in breaking_points(model)]
        sc, sup = linearity_error(load_model(run, device))        # fresh copy
        linear.append({**tag, "scaling": sc, "superposition": sup})
        print("evaluated", run.name, flush=True)
    write_csv(out / "metrics_fields.csv", metrics)
    write_csv(out / "metrics_frequency.csv", freq)
    write_csv(out / "metrics_decisions.csv", decisions)
    write_csv(out / "metrics_linearity.csv", linear)
    write_csv(out / "breaking_points.csv", breaks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    evaluate(a.data, a.runs, a.out)
