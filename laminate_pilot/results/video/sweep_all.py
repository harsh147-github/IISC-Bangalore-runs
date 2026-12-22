"""Runs the trained V2 operator and the frequency head over EVERY unique plate (1,179,122) under the 20
design loads (lambda = 0.25), in chunks, and records the real elapsed time of each chunk.
Used for the video; the published design search stops at the first feasible ply count.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import loads, predict, stacks, truth  # noqa: E402
from src.config import CFG, RUNS  # noqa: E402
from src.train import load_model  # noqa: E402

torch.set_num_threads(8)
model, head = load_model(RUNS / "V2_full_s0"), load_model(RUNS / "FREQ_full_s0")
Q = loads.design_set()
CH = 8192
W, F, NN, T, DONE = [], [], [], [], []
t0, done = time.perf_counter(), 0
for n in stacks.NS:
    xi = stacks.xi_of(n)
    h = np.full(len(xi), 2 * n * CFG["material"]["ply_t"])
    s = np.column_stack([xi, np.full(len(xi), n / 10)])
    for i in range(0, len(xi), CH):
        w = predict.worst_deflection(model, s[i:i + CH], h[i:i + CH], Q)
        f = predict.frequency(head, s[i:i + CH], h[i:i + CH])
        W.append(w.astype(np.float32)); F.append(f.astype(np.float32)); NN.append(np.full(len(w), n, np.int8))
        done += len(w)
        T.append(time.perf_counter() - t0); DONE.append(done)
    print(f"n={n} plates={len(xi)} elapsed={T[-1]:.0f}s rate={done / T[-1]:.0f} plates/s", flush=True)
np.savez(ROOT / "results" / "video" / "cache" / "sweep.npz", w=np.concatenate(W), f=np.concatenate(F),
         n=np.concatenate(NN), t=np.array(T), done=np.array(DONE), threads=8, loads=len(Q),
         seconds=T[-1])
