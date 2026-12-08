"""T5: dataset build. Reference solver at P = 12; q and c are stored (float64).

Deflection, curvature and ply stresses are linear in c and are recomputed on
demand (storing stress grids would need tens of GB). Each file also keeps f1 and
the peak failure index of every ply.

    python -m src.data build [--out data] [--scale 1.0]
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import loads, ritz, stacks
from .config import CFG, DATA

NPLY = 2 * CFG["n_max"]


def solve_set(plates, q, P=None, with_fi=True):
    """q: (n_plates, n_loads, 512). Returns arrays for one dataset file."""
    P = P or CFG["ritz"]["P_ref"]
    r = ritz.get(P)
    codes, n, xi, h = stacks.plate_arrays(plates)
    ns, nl = q.shape[:2]
    c = np.empty((ns, nl, r.ndof))
    f1 = np.empty(ns)
    fi = np.full((ns, nl, NPLY), np.nan)
    for i in range(ns):
        K = r.K(xi[i], h[i])
        c[i] = cho_solve(cho_factor(K), r.B_load @ q[i].T).T
        f1[i] = r.f1(xi[i], h[i], K=K)
        if with_fi:
            kappa = r.E_k @ c[i].T                         # (3, npts, nl)
            fi[i, :, :2 * n[i]] = ritz.ply_failure_index(codes[i, :n[i]], kappa).T
    return {"codes": codes, "n": n, "xi": xi, "h": h, "q": q, "c": c, "f1": f1, "fi": fi}


def family_loads(family, n_stacks, n_loads, seed):
    rng = np.random.default_rng(seed)
    return loads.sample(family, n_stacks * n_loads, rng).reshape(n_stacks, n_loads, -1)


def dataset_specs():
    """name -> (plate-split, load family, loads per plate, seed)."""
    s, seeds = CFG["splits"], CFG["seeds"]
    specs = {}
    for op in ("hold", "full"):
        specs[f"train_{op}"] = (f"train_{op}", "train", s["train_loads"], seeds["loads_train"])
        specs[f"val_{op}"] = (f"val_{op}", "train", s["val_loads"], seeds["loads_val"])
    base = seeds["loads_test"]
    specs["test_A"] = ("A", "train", s["test_loads"], base)
    specs["test_B1"] = ("B1", "train", s["test_loads"], base + 1)
    specs["test_B2"] = ("B2", "train", s["test_loads"], base + 2)
    for i, fam in enumerate(loads.FAMILIES):
        specs[f"test_C_{fam}"] = ("C", fam, s["test_loads"], base + 10 + i)
        specs[f"test_D_{fam}"] = ("B2", fam, s["test_loads"], base + 20 + i)
    return specs


def build(out=DATA, scale=1.0):
    """scale < 1 builds a small data set for smoke tests and demos only."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    splits = stacks.make_splits()
    times, t_all = {}, time.perf_counter()
    for name, (split, family, n_loads, seed) in dataset_specs().items():
        plates = splits[split]
        if scale < 1:
            rng = np.random.default_rng(0)
            keep = rng.permutation(len(plates))[:max(8, int(scale * len(plates)))]
            plates = [plates[i] for i in keep]
        t0 = time.perf_counter()
        q = family_loads(family, len(plates), n_loads, seed)
        d = solve_set(plates, q, with_fi=name.startswith("test"))
        np.savez(out / f"{name}.npz", **d)
        times[name] = time.perf_counter() - t0
        print(f"{name}: {len(plates)} plates x {n_loads} loads, {times[name]:.1f} s", flush=True)
    times["total"] = time.perf_counter() - t_all
    times["scale"] = scale
    (out / "generation_times.json").write_text(json.dumps(times, indent=1))
    return times


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("command", choices=["build"])
    ap.add_argument("--out", default=str(DATA))
    ap.add_argument("--scale", type=float, default=1.0)
    a = ap.parse_args()
    build(a.out, a.scale)
