"""T4: exhaustive Ritz truth for the design problem, and the freeze rule.

    python -m src.truth sweep   [--workers 8]   # all unique plates, P = 12
    python -m src.truth report                  # provisional or frozen limits
    python -m src.truth freeze                  # apply the rule once, write config

For every unique plate the sweep stores the worst |w| over the 3 named loads,
the worst |w| over the 17 random loads at scale 1, and f1. By linearity the worst
case at any load scale lambda is max(w_named, lambda * w_random).
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "1")

import argparse                                    # noqa: E402
import json                                        # noqa: E402
import time                                        # noqa: E402
from multiprocessing import Pool                   # noqa: E402

import numpy as np                                 # noqa: E402
from scipy.linalg import cho_factor, cho_solve     # noqa: E402

from . import loads, ritz, stacks                  # noqa: E402
from .config import CFG, DATA, RESULTS, ROOT, load  # noqa: E402

N_NAMED = 3


def solve_plates(args):
    """(w_named, w_random, f1) for plates of half-length n with parameters xi."""
    n, xi, P = args
    r = ritz.get(P)
    named, rand, _ = loads.design_loads()
    F = r.B_load @ np.vstack([named, rand]).T
    h = float(2 * n * CFG["material"]["ply_t"])
    out = np.empty((len(xi), 3))
    for i, x in enumerate(xi):
        K = r.K(x, h)
        w = np.abs(r.E_w @ cho_solve(cho_factor(K, check_finite=False), F,
                                     check_finite=False)).max(axis=0)
        out[i] = w[:N_NAMED].max(), w[N_NAMED:].max(), r.f1(x, h, K=K)
    return out


def sweep(workers, P=None):
    P = P or CFG["ritz"]["P_ref"]
    DATA.mkdir(exist_ok=True)
    result, t0 = {}, time.perf_counter()
    with Pool(workers) as pool:
        for n in stacks.NS:
            xi = stacks.xi_of(n)
            chunks = np.array_split(xi, max(1, len(xi) // 2000))
            result[f"n{n}"] = np.vstack(pool.map(solve_plates, [(n, c, P) for c in chunks]))
            print(f"n={n}: {len(xi)} plates, {time.perf_counter() - t0:.0f} s", flush=True)
    result["seconds"] = np.array(time.perf_counter() - t0)
    result["workers"] = np.array(workers)
    np.savez(DATA / "truth.npz", **result)


def load_truth():
    return np.load(DATA / "truth.npz")


def worst_w(table, lam):
    return np.maximum(table[:, 0], lam * table[:, 1])


def margin(w, f, w_lim, f_min):
    return np.minimum(1 - w / w_lim, f / f_min - 1)


def evaluate_limits(truth, w_lim, f_min, lam):
    """Feasible counts per n and the true lightest n."""
    rows, n_opt = [], None
    for n in stacks.NS:
        t = truth[f"n{n}"]
        inv = stacks.unique_plates(n)[2]
        m = margin(worst_w(t, lam), t[:, 2], w_lim, f_min)
        feas = m >= 0
        count = int(feas[inv].sum())
        rows.append({"n": n, "plies": 2 * n, "stacks": 4**n, "plates": len(t),
                     "feasible_stacks": count, "feasible_plates": int(feas.sum()),
                     "feasible_fraction": count / 4**n,
                     "min_worst_w_mm": float(worst_w(t, lam).min() * 1e3),
                     "max_f1_Hz": float(t[:, 2].max())})
        if n_opt is None and count:
            n_opt = n
    return rows, n_opt


def meets_rule(rows, n_opt):
    rule = CFG["design"]["freeze_rule"]
    if n_opt is None or not rule["n_half_range"][0] <= n_opt <= rule["n_half_range"][1]:
        return False
    frac = rows[n_opt - stacks.NS[0]]["feasible_fraction"]
    return rule["feasible_fraction"][0] <= frac <= rule["feasible_fraction"][1]


def choose_limits(truth):
    """The deterministic form of the freeze rule."""
    d = CFG["design"]
    lam = d["lambda_primary"]
    w_lim, f_min = d["provisional"]["w_lim"], d["provisional"]["f_min"]
    rows, n_opt = evaluate_limits(truth, w_lim, f_min, lam)
    if meets_rule(rows, n_opt):
        return w_lim, f_min, "provisional values already satisfy the rule"
    n = d["freeze_rule"]["fallback_n_half"]
    t, inv = truth[f"n{n}"], stacks.unique_plates(n)[2]
    w = np.where(t[:, 2] >= f_min, worst_w(t, lam), np.inf)[inv]
    k = int(np.ceil(d["freeze_rule"]["fallback_fraction"] * len(w)))
    w_lim = float(f"{np.sort(w)[k - 1]:.3g}")
    rows, n_opt = evaluate_limits(truth, w_lim, f_min, lam)
    if not meets_rule(rows, n_opt):
        raise SystemExit(f"freeze rule cannot be met: w_lim={w_lim}, n_opt={n_opt}")
    return w_lim, f_min, (f"provisional values failed the rule; f_min kept, w_lim set to "
                          f"{d['freeze_rule']['fallback_fraction']:.0%} feasible at n={n}")


def optimum_details(truth, n, w_lim, f_min, lam):
    t = truth[f"n{n}"]
    keys, reps, inv = stacks.unique_plates(n)
    w = worst_w(t, lam)
    m = margin(w, t[:, 2], w_lim, f_min)
    best = int(np.argmax(m))
    feas = np.flatnonzero(m >= 0)
    xi = keys[best] / n**3
    h = float(2 * n * CFG["material"]["ply_t"])
    r = ritz.get(CFG["ritz"]["P_ref"])
    c = r.solve(xi, h, loads.design_set(lam).T)
    fi = ritz.ply_failure_index(reps[best], r.kappa_grid(c))
    codes = stacks.all_codes(n)
    optimal = codes[m[inv] >= 0]
    return {
        "n": n, "plies": 2 * n,
        "best_half_stack_outer_first": [CFG["angles"][c] for c in reps[best]],
        "best_xi": xi.tolist(), "best_margin": float(m[best]),
        "best_worst_w_mm": float(w[best] * 1e3), "best_f1_Hz": float(t[best, 2]),
        "best_w_over_h": float(w[best] / h),
        "w_over_h_range_feasible": [float(w[feas].min() / h), float(w[feas].max() / h)],
        "best_first_ply_failure_index": float(fi.max()),
        "n_feasible_stacks": int(len(optimal)),
        "feasible_in_B2_fraction": float(stacks.in_b2(keys[feas, 0] / n**3).mean()),
        "xi1_range_feasible": [float(keys[feas, 0].min() / n**3),
                               float(keys[feas, 0].max() / n**3)],
    }, [[CFG["angles"][c] for c in s] for s in optimal], np.sort(m[feas])[::-1]


def governing_load(n, plate, lam):
    """Which design load gives the worst deflection of this plate."""
    r = ritz.get(CFG["ritz"]["P_ref"])
    h = float(2 * n * CFG["material"]["ply_t"])
    w = np.abs(r.w_grid(r.solve(stacks.xi_of(n)[plate], h, loads.design_set(lam).T))).max(axis=0)
    k = int(np.argmax(w))
    names = ["uniform", "patch+", "patch-"] + loads.design_loads()[2]
    return {"index": k, "family": names[k], "held_out": k >= N_NAMED,
            "w_mm": float(w[k] * 1e3),
            "largest_held_out_w_mm": float(w[N_NAMED:].max() * 1e3),
            "largest_named_w_mm": float(w[:N_NAMED].max() * 1e3)}


def check_p20(truth, n_opt, w_lim, f_min, lam, band=0.05, workers=8):
    """Re-solve at P = 20 every plate at n <= n_opt within `band` of the limits."""
    out = []
    with Pool(workers) as pool:
        for n in range(stacks.NS[0], n_opt + 1):
            t = truth[f"n{n}"]
            m = margin(worst_w(t, lam), t[:, 2], w_lim, f_min)
            near = np.flatnonzero(np.abs(m) <= band)
            if not len(near):
                out.append({"n": n, "checked": 0, "flips": 0, "feasible_p20": int((m >= 0).sum())})
                continue
            xi = stacks.xi_of(n)[near]
            P = CFG["ritz"]["P_check"]
            res = np.vstack(pool.map(solve_plates, [(n, c, P) for c in
                                                    np.array_split(xi, min(len(xi), 4 * workers))]))
            m20 = margin(worst_w(res, lam), res[:, 2], w_lim, f_min)
            flips = (m20 >= 0) != (m[near] >= 0)
            feasible = int((m >= 0).sum() + (m20 >= 0).sum() - (m[near] >= 0).sum())
            out.append({"n": n, "checked": int(len(near)), "flips": int(flips.sum()),
                        "feasible_p20": feasible})
    return out


def report(w_lim, f_min, workers):
    truth = load_truth()
    lam = CFG["design"]["lambda_primary"]
    rows, n_opt = evaluate_limits(truth, w_lim, f_min, lam)
    summary = {"w_lim_m": w_lim, "f_min_Hz": f_min, "lambda": lam,
               "unique_plates": sum(r["plates"] for r in rows),
               "stacks": sum(r["stacks"] for r in rows),
               "sweep_seconds": float(truth["seconds"]), "sweep_workers": int(truth["workers"]),
               "per_n": rows, "n_opt": n_opt, "rule_met": meets_rule(rows, n_opt)}
    RESULTS.mkdir(exist_ok=True)
    if n_opt is not None:
        det, optimal, margins = optimum_details(truth, n_opt, w_lim, f_min, lam)
        t = truth[f"n{n_opt}"]
        best = int(np.argmax(margin(worst_w(t, lam), t[:, 2], w_lim, f_min)))
        det["governing_load"] = governing_load(n_opt, best, lam)
        summary["optimum"] = det
        summary["p20_check"] = check_p20(truth, n_opt, w_lim, f_min, lam, workers=workers)
        with open(RESULTS / "optimal_stacks.csv", "w", encoding="utf-8") as fh:
            fh.write("half_stack_outer_first\n")
            fh.writelines(" ".join(map(str, s)) + "\n" for s in optimal)
    ladder = []
    for lm in CFG["design"]["lambda_ladder"]:
        r, no = evaluate_limits(truth, w_lim, f_min, lm)
        entry = {"lambda": lm, "n_opt": no}
        if no is not None:
            t = truth[f"n{no}"]
            feas = margin(worst_w(t, lm), t[:, 2], w_lim, f_min) >= 0
            best = int(np.argmax(margin(worst_w(t, lm), t[:, 2], w_lim, f_min)))
            entry["governing_load"] = governing_load(no, best, lm)["family"]
            entry["feasible_plates_governed_by_held_out"] = float(
                (lm * t[feas, 1] > t[feas, 0]).mean())
            entry.update(feasible_stacks=r[no - stacks.NS[0]]["feasible_stacks"],
                         min_w_over_h=float(worst_w(t, lm)[feas].min()
                                            / (2 * no * CFG["material"]["ply_t"])))
        else:
            entry["min_worst_w_mm_at_20_plies"] = r[-1]["min_worst_w_mm"]
        ladder.append(entry)
    summary["lambda_ladder"] = ladder
    with open(RESULTS / "truth.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)
    print(json.dumps(summary, indent=1))
    return summary


def freeze(workers):
    if load()["design"]["frozen"]:
        raise SystemExit("limits are already frozen; they are written once")
    truth = load_truth()
    w_lim, f_min, why = choose_limits(truth)
    summary = report(w_lim, f_min, workers)
    best_xi1 = summary["optimum"]["best_xi"][0]
    if stacks.in_b2(best_xi1):
        raise SystemExit("optimum lies in the held-out region: set splits.b2_sign to -1")
    path = ROOT / "config.yaml"
    text = path.read_text(encoding="utf-8")
    text = text.replace("  frozen: null                      # filled by T4",
                        f"  frozen: {{w_lim: {w_lim!r}, f_min: {f_min!r}}}   # T4: {why}")
    path.write_text(text, encoding="utf-8", newline="\n")
    print("frozen:", w_lim, f_min, "|", why)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["sweep", "report", "freeze"])
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    if args.command == "sweep":
        sweep(args.workers)
    elif args.command == "freeze":
        freeze(args.workers)
    else:
        lim = CFG["design"]["frozen"] or CFG["design"]["provisional"]
        report(lim["w_lim"], lim["f_min"], args.workers)
