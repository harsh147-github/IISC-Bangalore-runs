"""T9: timing of the reference solvers and operators, and N*.

A query is one (stack, load) pair answered with w, peak ply index and f1. Run on
one machine; CPU timings use a single thread.

    python -m src.breakeven [--runs runs] [--data data] [--out results]
"""
import os

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import argparse                      # noqa: E402
import json                          # noqa: E402
import platform                      # noqa: E402
import time                          # noqa: E402
from pathlib import Path             # noqa: E402

import numpy as np                   # noqa: E402
import torch                         # noqa: E402

from . import fe_hermite, loads, predict, ritz, stacks     # noqa: E402
from .config import CFG, DATA, RESULTS, RUNS               # noqa: E402
from .evaluate import write_csv                            # noqa: E402
from .laminate import abd, full_angles                     # noqa: E402
from .train import load_model                              # noqa: E402

N_HALF = 7


def timeit(fn, repeat, warmup=2):
    for _ in range(warmup):
        fn()
    t = []
    for _ in range(repeat):
        t0 = time.perf_counter()
        fn()
        t.append(time.perf_counter() - t0)
    return float(np.median(t))


def post(codes, kappa):
    return predict.peak_failure_index_torch(codes, kappa)


def reference_times(batch=10000):
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, N_HALF)
    q = loads.sample("train", 1, rng)[0]
    h = 2 * N_HALF * CFG["material"]["ply_t"]
    codes_t = torch.tensor(codes[None].astype(np.int64))
    out = {}

    def r0():
        r = ritz.get(CFG["ritz"]["P_ref"])
        c, _ = r.solve_naive(codes, q)
        r.E_w @ c
        post(codes_t, torch.tensor(r.E_k @ c)[None])

    def r1(P):
        r = ritz.get(P)
        from .laminate import xi_from_codes

        def fn():
            xi = xi_from_codes(codes)
            K = r.K(xi, h)
            c = np.linalg.solve(K, r.B_load @ q)
            r.f1(xi, h, K=K)
            r.E_w @ c
            post(codes_t, torch.tensor(r.E_k @ c)[None])
        return fn

    def r2():
        fe = fe_hermite.get(64, 32)
        D = abd(full_angles(codes))[2]
        K = fe.K(D)
        fe.solve(D, q, K=K)
        fe.f1(D, h, K=K)

    ritz.get(CFG["ritz"]["P_base"])
    fe_hermite.get(64, 32)
    out["R0"] = {"single": timeit(r0, 20)}
    out["R1_P6"] = {"single": timeit(r1(CFG["ritz"]["P_base"]), 200)}
    out["R1_P12"] = {"single": timeit(r1(CFG["ritz"]["P_ref"]), 100)}
    # FE stress recovery is omitted, which favours R2 (stated in the report)
    out["R2"] = {"single": timeit(r2, 5)}
    return out


def batched_ritz(P, device, batch=10000, chunk=1000):
    """Vectorised R1: batched Cholesky and eigenvalue on the device."""
    r = ritz.get(P)
    rng = np.random.default_rng(0)
    t = lambda a: torch.tensor(a, dtype=torch.float64, device=device)   # noqa: E731
    codes = rng.integers(0, 4, (batch, N_HALF))
    from .laminate import xi_from_codes
    h = 2 * N_HALF * CFG["material"]["ply_t"]
    x = t(np.column_stack([np.ones(batch), xi_from_codes(codes)]))
    f = t(loads.sample("train", 100, rng)).repeat(batch // 100, 1) @ t(r.B_load).T
    Kaff, E_w, E_k = t(r.Kaff), t(r.E_w), t(r.E_k)
    Lm_inv = torch.linalg.inv(torch.linalg.cholesky(t(r.M) * CFG["material"]["rho"] * h))
    codes_t = torch.tensor(codes, dtype=torch.int64, device=device)

    def fn():
        for i in range(0, batch, chunk):
            K = torch.einsum("bi,ijk->bjk", x[i:i + chunk], Kaff) * h**3 / 12
            c = torch.cholesky_solve(f[i:i + chunk, :, None], torch.linalg.cholesky(K))[..., 0]
            torch.linalg.eigvalsh(Lm_inv @ K @ Lm_inv.T)[:, 0]
            c @ E_w.T
            post(codes_t[i:i + chunk], torch.stack([c @ E_k[k].T for k in range(3)], 1))
        if device != "cpu":
            torch.cuda.synchronize()

    return timeit(fn, 3, warmup=1) / batch


def operator_times(model, head, device, batch=10000, chunk=1000):
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, (batch, N_HALF))
    from .laminate import xi_from_codes
    dt = predict.dtype_of(model)
    t = lambda a, ty=dt: torch.tensor(a, dtype=ty, device=device)      # noqa: E731
    xi = xi_from_codes(codes)
    s = np.column_stack([xi, np.full(batch, N_HALF / 10)])
    st, sd = t(s), t(s, torch.float64)
    h = np.full(batch, 2 * N_HALF * CFG["material"]["ply_t"])
    ht, hd = t(h), t(h, torch.float64)
    q = t(loads.sample("train", 100, rng)).repeat(batch // 100, 1)
    codes_t = torch.tensor(codes, dtype=torch.int64, device=device)

    @torch.no_grad()
    def run(a, b):
        _, k = model(q[a:b], st[a:b], ht[a:b])
        head(sd[a:b], hd[a:b])
        post(codes_t[a:b], k.double())

    def batched():
        for i in range(0, batch, chunk):
            run(i, i + chunk)
        if device != "cpu":
            torch.cuda.synchronize()

    return {"single": timeit(lambda: run(0, 1), 100),
            "batched": timeit(batched, 3, warmup=1) / batch}


def n_star(build, c_ref, c_op):
    return build / (c_ref - c_op) if c_op < c_ref else "never"


def main(run_root=RUNS, data_dir=DATA, out=RESULTS):
    torch.set_num_threads(1)
    run_root, out = Path(run_root), Path(out)
    gen = json.loads((Path(data_dir) / "generation_times.json").read_text())
    refs = reference_times()
    refs["R1_P6"]["batched"] = batched_ritz(CFG["ritz"]["P_base"], "cpu")
    refs["R1_P12"]["batched"] = batched_ritz(CFG["ritz"]["P_ref"], "cpu", batch=2000)
    devices = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
    if "cuda" in devices:
        for P, k in ((6, "R1_P6"), (12, "R1_P12")):
            refs[k]["batched_gpu"] = batched_ritz(P, "cuda")
    rows = []
    for variant in ("V0", "V1", "V2", "V3"):
        for op in ("hold", "full"):
            done = [json.loads(p.read_text())
                    for p in run_root.glob(f"{variant}_{op}_s*/done.json")]
            heads = [json.loads(p.read_text())
                     for p in run_root.glob(f"FREQ_{op}_s*/done.json")]
            if not done or not heads:
                continue
            c_data = gen[f"train_{op}"] + gen[f"val_{op}"]
            c_train = max(d["seconds"] for d in done) + max(d["seconds"] for d in heads)
            for dev in devices:
                model = load_model(run_root / f"{variant}_{op}_s0", dev)
                head = load_model(run_root / f"FREQ_{op}_s0", dev)
                tm = operator_times(model, head, dev, batch=10000)
                for mode in ("single", "batched"):
                    if dev == "cuda" and mode == "single":
                        continue
                    key = "batched_gpu" if dev == "cuda" else mode
                    for ref, times in refs.items():
                        c_ref = times.get(key, times.get(mode))
                        if c_ref is None:
                            continue
                        rows.append({"variant": variant, "op": op, "device": dev, "mode": mode,
                                     "reference": ref, "c_ref_s": c_ref, "c_op_s": tm[mode],
                                     "C_data_s": c_data, "C_train_s": c_train,
                                     "N_star": n_star(c_data + c_train, c_ref, tm[mode])})
    write_csv(out / "breakeven.csv", rows)
    meta = {"machine": platform.node(), "processor": platform.processor(),
            "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
            "torch": torch.__version__, "reference_seconds": refs,
            "generation_seconds": gen}
    (out / "timing.json").write_text(json.dumps(meta, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--out", default=str(RESULTS))
    a = ap.parse_args()
    main(a.runs, a.data, a.out)
