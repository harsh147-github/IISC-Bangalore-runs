"""Re-trains one operator from a random start with the repository's own loss, optimiser and batching
(src/train.py, unchanged) and saves snapshots of what it predicts, for the video.

    python results/video/record_training.py V1 60      # variant, number of epochs
This is a compressed run (fewer epochs than the 300-epoch published runs), on this laptop CPU.
"""
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import models, predict, train  # noqa: E402
from src.config import CFG, DATA  # noqa: E402

variant, epochs = sys.argv[1], int(sys.argv[2])
torch.set_num_threads(8)
torch.manual_seed(0)
gen = torch.Generator().manual_seed(1000)
TC = train.TC
dtype = torch.float32 if variant in ("V0", "V1") else torch.float64
tr = train.Split(DATA / "train_full.npz", "cpu", dtype)
va = train.Split(DATA / "val_full.npz", "cpu", dtype)
model = models.build(variant)
group = train.group_size(variant, tr)
steps = int(np.ceil(tr.ns * tr.nl / TC["batch"]))
opt = torch.optim.Adam(model.parameters(), lr=TC["lr"])
sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps, eta_min=TC["lr_min"])

# fixed held-out cases: three validation lay-ups with a spread of peak deflection
vd = np.load(DATA / "val_full.npz")
r_E = va.E_w.numpy()
truth_all = (va.c.numpy() @ r_E.T)                      # (ns*nl, 561)
peak = np.abs(truth_all).max(1)
order = np.argsort(peak)
cases = np.array([order[int(len(order) * f)] for f in (0.85, 0.5, 0.15)])
rng = np.random.default_rng(0)
scat = rng.choice(len(peak), 300, replace=False)
sel = np.concatenate([cases, scat])
q_sel, s_sel, h_sel = (a[sel].numpy() for a in (va.q, va.s, va.h))


def snapshot():
    model.eval()
    w, _ = predict.fields(model, q_sel.astype(np.float64), s_sel.astype(np.float64), h_sel.astype(np.float64))
    out = {"w_cases": w[:3].reshape(3, 33, 17), "pk_scatter": np.abs(w[3:]).max(1),
           "val": train.evaluate_loss(variant, model, va, TC["batch"])}
    if variant in ("V2", "V3"):
        with torch.no_grad():
            out["N"] = model.correction(torch.tensor(s_sel[:1], dtype=torch.float64))[0].numpy()
    model.train()
    return out


snaps, t0, step = [], time.perf_counter(), 0
early = {0, 3, 10, 30, 60, 100, 150, 200, 260}
run_loss = []
snap = snapshot()
snaps.append({"step": 0, "epoch": 0.0, "train": float("nan"), **snap, "t": 0.0})
model.train()
for ep in range(epochs):
    for idx in train.batches(variant, tr, TC["batch"], group, gen):
        opt.zero_grad(set_to_none=True)
        loss = train.loss_fn(variant, model, tr, idx, group)
        loss.backward()
        opt.step()
        sched.step()
        step += 1
        run_loss.append(loss.item())
        if ep == 0 and (step in early):
            snaps.append({"step": step, "epoch": step / steps, "train": float(np.mean(run_loss[-20:])),
                          **snapshot(), "t": time.perf_counter() - t0})
    snaps.append({"step": step, "epoch": ep + 1.0, "train": float(np.mean(run_loss[-steps:])),
                  **snapshot(), "t": time.perf_counter() - t0})
    print(f"{variant} epoch {ep + 1}/{epochs} train {snaps[-1]['train']:.4e} val {snaps[-1]['val']:.4e} "
          f"{time.perf_counter() - t0:.0f}s", flush=True)
    np.savez_compressed(ROOT / "results" / "video" / "cache" / f"train_{variant}.npz",
                        n=len(snaps), step=[s["step"] for s in snaps], epoch=[s["epoch"] for s in snaps],
                        train=[s["train"] for s in snaps], val=[s["val"] for s in snaps],
                        t=[s["t"] for s in snaps], w_cases=np.stack([s["w_cases"] for s in snaps]),
                        pk_scatter=np.stack([s["pk_scatter"] for s in snaps]),
                        N=np.stack([s["N"] for s in snaps]) if "N" in snaps[0] else np.zeros(1),
                        w_true=truth_all[cases].reshape(3, 33, 17), pk_true=peak[scat],
                        case_h=h_sel[:3], case_s=s_sel[:3], case_q=q_sel[:3], steps_per_epoch=steps,
                        epochs=epochs)
