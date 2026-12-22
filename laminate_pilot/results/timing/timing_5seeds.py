"""Re-run of timing.py for the five-seed report; writes to results/timing/retimed/ (the earlier files are untouched).
T4 epoch time = median over V2 full seeds 1-4 (all trained on a T4).
Single-thread CPU timing of FE, Ritz and the V2 operator on the same 200 test_A plates,
and the break-even query count. Run from the project root:

    python results/timing/timing.py

One "plate query" = one lay-up against its 20 test_A loads: deflection fields and f1.
Ply stresses are left out for all three methods.
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import csv
import json
import platform
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import data, fe_hermite, ritz  # noqa: E402
from src.config import CFG  # noqa: E402
from src.laminate import abd, full_angles  # noqa: E402
from src.train import load_model  # noqa: E402

torch.set_num_threads(1)
TIMING = Path(__file__).resolve().parent
OUT = TIMING / "retimed"
OUT.mkdir(exist_ok=True)
N_PLATES, SEED = 200, 0


def main():
    d = np.load(ROOT / "data" / "test_A.npz")
    pick = np.sort(np.random.default_rng(SEED).permutation(len(d["n"]))[:N_PLATES])
    codes, n, xi, h, q = (d[k][pick] for k in ("codes", "n", "xi", "h", "q"))
    nl = q.shape[1]
    s = np.column_stack([xi, n / 10])

    r = ritz.get(CFG["ritz"]["P_ref"])
    fe = fe_hermite.get(64, 32)
    model = load_model(ROOT / "runs" / "V2_full_s0")
    head = load_model(ROOT / "runs" / "FREQ_full_s0")

    def run_fe(i):
        D = abd(full_angles(codes[i, :n[i]]))[2]
        K = fe.K(D)
        fe.solve(D, q[i].T, K=K)
        fe.f1(D, h[i], K=K)

    def run_ritz(i):
        K = r.K(xi[i], h[i])
        r.E_w @ np.linalg.solve(K, r.B_load @ q[i].T)
        r.f1(xi[i], h[i], K=K)

    qt = torch.tensor(q)
    st = torch.tensor(np.repeat(s[:, None], nl, axis=1))
    ht = torch.tensor(np.repeat(h[:, None], nl, axis=1))

    @torch.no_grad()
    def run_op(i):
        c = model.coefficients(qt[i], st[i], ht[i], group=nl)
        c @ model.E_w.T
        head(st[i, :1], ht[i, :1])

    per_plate = {}
    for name, fn in (("FE", run_fe), ("Ritz", run_ritz), ("V2 operator", run_op)):
        for i in range(3):
            fn(i)
        t = np.empty(N_PLATES)
        for i in range(N_PLATES):
            t0 = time.perf_counter()
            fn(i)
            t[i] = time.perf_counter() - t0
        per_plate[name] = t
        print(f"{name}: median {np.median(t) * 1e3:.3f} ms/plate", flush=True)

    @torch.no_grad()
    def run_batched():
        c = model.coefficients(qt.reshape(-1, qt.shape[-1]), st.reshape(-1, 4),
                               ht.reshape(-1), group=nl)
        c @ model.E_w.T
        head(st[:, 0], ht[:, 0])

    run_batched()
    tb = []
    for _ in range(5):
        t0 = time.perf_counter()
        run_batched()
        tb.append((time.perf_counter() - t0) / N_PLATES)
    batched = float(np.median(tb))

    # Ritz as one vectorised batch of 200, so the batched operator has a like-for-like reference
    def ritz_batched():
        x = np.column_stack([np.ones(N_PLATES), xi])
        K = np.einsum("bi,ijk->bjk", x, r.Kaff) * (h**3 / 12)[:, None, None]
        c = np.linalg.solve(K, np.einsum("qk,blk->bql", r.B_load, q))
        np.matmul(r.E_w, c)
        Li = np.linalg.inv(np.linalg.cholesky(r.M * CFG["material"]["rho"]))
        np.linalg.eigvalsh(np.matmul(np.matmul(Li, K / h[:, None, None]), Li.T))[:, 0]

    ritz_batched()
    tr = []
    for _ in range(3):
        t0 = time.perf_counter()
        ritz_batched()
        tr.append((time.perf_counter() - t0) / N_PLATES)
    ritz_batch = float(np.median(tr))

    rows = [{"method": k, "mode": "one plate at a time", "plates": N_PLATES, "loads_per_plate": nl,
             "median_s": float(np.median(v)), "mean_s": float(v.mean()),
             "p95_s": float(np.percentile(v, 95))} for k, v in per_plate.items()]
    for name, v, all_t in (("V2 operator", batched, tb), ("Ritz", ritz_batch, tr)):
        rows.append({"method": name, "mode": "batch of 200", "plates": N_PLATES, "loads_per_plate": nl,
                     "median_s": v, "mean_s": float(np.mean(all_t)), "p95_s": ""})
    save("timing_per_plate.csv", rows)

    # data generation, re-timed here with one thread (nothing is written to data/)
    gen = {}
    splits = data.stacks.make_splits()
    for name, (split, family, n_loads, seed) in data.dataset_specs().items():
        if name in ("train_full", "val_full"):
            t0 = time.perf_counter()
            qq = data.family_loads(family, len(splits[split]), n_loads, seed)
            data.solve_set(splits[split], qq, with_fi=False)
            gen[name] = time.perf_counter() - t0
            print(f"data generation {name}: {gen[name]:.1f} s", flush=True)

    # training cost = median seconds per epoch x epochs (per_epoch.py)
    with open(TIMING / "per_epoch_5seeds.csv") as fh:
        cost = {r_["run"]: r_ for r_ in csv.DictReader(fh)}
    data_s = gen["train_full"] + gen["val_full"]
    freq_s = float(cost["FREQ_full_s0"]["cost_s"])
    t4_epoch = float(np.median([float(cost[f"V2_full_s{i}"]["median_s_per_epoch"]) for i in (1, 2, 3, 4)]))
    scenarios = {"all on laptop": float(cost["V2_full_s0"]["cost_s"]),
                 "V2 training on a T4 instead": t4_epoch * 300}

    c_op = {"one plate at a time": float(np.median(per_plate["V2 operator"])), "batch of 200": batched}
    c_ref = {("FE", "one plate at a time"): float(np.median(per_plate["FE"])),
             ("Ritz", "one plate at a time"): float(np.median(per_plate["Ritz"])),
             ("FE", "batch of 200"): float(np.median(per_plate["FE"])),
             ("Ritz", "batch of 200"): ritz_batch}
    even = []
    for scenario, v2_s in scenarios.items():
        total = data_s + v2_s + freq_s
        for mode, co in c_op.items():
            for ref in ("FE", "Ritz"):
                cr = c_ref[ref, mode]
                n_star = total / (cr - co) if co < cr else None
                even.append({"scenario": scenario, "reference": ref, "query_mode": mode,
                             "c_ref_s": cr, "c_op_s": co, "data_s": data_s, "V2_train_s": v2_s,
                             "FREQ_train_s": freq_s, "one_off_s": total,
                             "N_star_plate_queries": n_star if n_star else "never"})
    save("breakeven.csv", even)
    (OUT / "timing.json").write_text(json.dumps(
        {"machine_processor": platform.processor(), "logical_cpus": os.cpu_count(),
         "torch": torch.__version__, "query_and_data_threads": 1,
         "laptop_training_threads": json.loads((ROOT / "runs/V2_full_s0/done.json").read_text())["threads"],
         "data_generation_s": gen, "t4_V2_s_per_epoch": t4_epoch}, indent=1))
    for e in even:
        print(e)


def save(name, rows):
    with open(OUT / name, "w", newline="") as fh:
        wr = csv.DictWriter(fh, fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)


if __name__ == "__main__":
    main()
