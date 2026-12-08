"""T8: operator-driven search (D1 full operator, D2 hold-out operator) and
independent verification of what it returns.

    python -m src.design [--runs runs] [--out results]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import fe_hermite, loads, predict, ritz, ritz_sine, stacks, truth
from .config import CFG, RESULTS, RUNS
from .evaluate import write_csv
from .laminate import abd, full_angles
from .train import load_model


def recheck(n, indices, w_lim, f_min, Q):
    """Reference Ritz (P = 12) margins of the shortlisted plates."""
    r = ritz.get(CFG["ritz"]["P_ref"])
    xi = stacks.xi_of(n)
    h = float(2 * n * CFG["material"]["ply_t"])
    m = np.empty(len(indices))
    for j, i in enumerate(indices):
        K = r.K(xi[i], h)
        w = np.abs(r.E_w @ np.linalg.solve(K, r.B_load @ Q.T)).max()
        m[j] = truth.margin(w, r.f1(xi[i], h, K=K), w_lim, f_min)
    return m


def search(model, head, w_lim, f_min, lam):
    """Lightest n with a verified feasible plate among the operator's shortlist."""
    Q = loads.design_set(lam)
    t0 = time.perf_counter()
    scored = checks = 0
    for n in stacks.NS:
        xi = stacks.xi_of(n)
        h = np.full(len(xi), 2 * n * CFG["material"]["ply_t"])
        s = np.column_stack([xi, np.full(len(xi), n / 10)])
        w = predict.worst_deflection(model, s, h, Q)
        pm = truth.margin(w, predict.frequency(head, s, h), w_lim, f_min)
        scored += len(xi)
        short = np.argsort(-pm)[:CFG["design"]["shortlist"]]
        m = recheck(n, short, w_lim, f_min, Q)
        checks += len(short)
        if (m >= 0).any():
            best = int(short[np.argmax(m)])
            return {"n": n, "plate": best, "margin": float(m.max()), "rechecks": checks,
                    "plates_scored": scored, "queries": scored * len(Q),
                    "seconds": time.perf_counter() - t0}
    return {"n": None, "plate": None, "rechecks": checks, "plates_scored": scored,
            "queries": scored * len(Q), "seconds": time.perf_counter() - t0}


_verified = {}


def verify(n, plate, w_lim, f_min, lam):
    """FE (two meshes), sine Ritz and Ritz P = 20 on all design loads."""
    key = (n, plate, w_lim, f_min, lam)
    if key in _verified:
        return _verified[key]
    codes = stacks.unique_plates(n)[1][plate]
    D = abd(full_angles(codes))[2]
    xi = stacks.xi_of(n)[plate]
    h = float(2 * n * CFG["material"]["ply_t"])
    Q = loads.design_set(lam)
    out = {"half_stack": " ".join(str(CFG["angles"][c]) for c in codes), "plies": 2 * n}
    for name, mesh in (("fe64", (64, 32)), ("fe32", (32, 16))):
        fe = fe_hermite.get(*mesh)
        K = fe.K(D)
        out[f"{name}_w_mm"] = float(np.abs(fe.solve(D, Q.T, K=K)).max() * 1e3)
        out[f"{name}_f1"] = fe.f1(D, h, K=K)
    for N in (20, 40):
        sine = ritz_sine.get(N)
        K = sine.K(D)
        out[f"sine{N}_w_mm"] = float(np.abs(sine.solve(D, Q.T, K=K)).max() * 1e3)
        out[f"sine{N}_f1"] = sine.f1(D, h, K=K)
    for P in (CFG["ritz"]["P_ref"], CFG["ritz"]["P_check"]):
        r = ritz.get(P)
        c = r.solve(xi, h, Q.T)
        out[f"ritz{P}_w_mm"] = float(np.abs(r.w_grid(c)).max() * 1e3)
        out[f"ritz{P}_f1"] = r.f1(xi, h)
        if P == CFG["ritz"]["P_ref"]:
            out["first_ply_failure_index"] = float(
                ritz.ply_failure_index(codes, r.kappa_grid(c)).max())
    out["w_over_h"] = out["ritz12_w_mm"] * 1e-3 / h
    out["fe_feasible"] = bool(out["fe64_w_mm"] <= w_lim * 1e3 and out["fe64_f1"] >= f_min)
    _verified[key] = out
    return out


def run_all(run_root=RUNS, out=RESULTS):
    out = Path(out)
    lim = CFG["design"]["frozen"]
    w_lim, f_min = lim["w_lim"], lim["f_min"]
    table = truth.load_truth()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    true_n = {lam: truth.evaluate_limits(table, w_lim, f_min, lam)[1]
              for lam in CFG["design"]["lambda_ladder"]}
    rows, checks = [], []
    for run in sorted(p.parent for p in Path(run_root).glob("*/done.json")):
        variant, op, seed = run.name.rsplit("_", 2)
        head_dir = Path(run_root) / f"FREQ_{op}_{seed}"
        if variant == "FREQ" or not (head_dir / "best.pt").exists():
            continue
        model, head = load_model(run, device), load_model(head_dir, device)
        for lam in CFG["design"]["lambda_ladder"]:
            res = search(model, head, w_lim, f_min, lam)
            row = {"variant": variant, "run": "D1" if op == "full" else "D2",
                   "seed": int(seed[1:]), "lambda": lam,
                   "true_plies": None if true_n[lam] is None else 2 * true_n[lam],
                   "found_plies": None if res["n"] is None else 2 * res["n"], **res}
            if res["n"] is not None:
                v = verify(res["n"], res["plate"], w_lim, f_min, lam)
                row["regret_plies"] = row["found_plies"] - row["true_plies"]
                row["fe_feasible"] = v["fe_feasible"]
                checks.append({"variant": variant, "run": row["run"], "seed": row["seed"],
                               "lambda": lam, **v})
            rows.append(row)
            print(json.dumps(row), flush=True)
    write_csv(out / "design_runs.csv", rows)
    write_csv(out / "design_verification.csv", checks)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    run_all(a.runs, a.out)
