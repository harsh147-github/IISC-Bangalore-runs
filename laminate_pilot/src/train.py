"""T6: training loop. Resumable; one run per (variant, operator, seed).

    python -m src.train --variant V2 --op hold --seed 0
"""
import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch

from . import models, ritz
from .config import CFG, DATA, RUNS

TC = CFG["train"]
VARIANTS = ["V0", "V1", "V2", "V3", "V2noh", "FREQ"]


class Split:
    """One dataset file held as tensors on the device."""

    def __init__(self, path, device, dtype):
        d = np.load(path)
        ns, nl = d["q"].shape[:2]
        self.ns, self.nl = ns, nl
        s = models.inputs(d["xi"], d["n"])
        t = lambda a, ty=dtype: torch.tensor(a, dtype=ty, device=device)  # noqa: E731
        self.q = t(d["q"].reshape(ns * nl, -1))
        self.c = t(d["c"].reshape(ns * nl, -1), torch.float64)
        self.s = t(np.repeat(s, nl, axis=0))
        self.h = t(np.repeat(d["h"], nl))
        self.s_plate, self.h_plate = t(s), t(d["h"])
        self.f1 = t(d["f1"], torch.float64)
        r = ritz.get(CFG["ritz"]["P_ref"])
        self.E_w = t(r.E_w, torch.float64)
        self.E_k = t(r.E_k, torch.float64)
        self.B_load = t(r.B_load, torch.float64)

    def targets(self, idx):
        c = self.c[idx]
        return c @ self.E_w.T, torch.stack([c @ self.E_k[i].T for i in range(3)], dim=1)

    def compliance(self, idx):
        return ((self.q[idx].double() @ self.B_load.T) * self.c[idx]).sum(1)


def rel_l2(pred, ref):
    p, r = pred.flatten(1), ref.flatten(1)
    return torch.linalg.vector_norm(p - r, dim=1) / torch.linalg.vector_norm(r, dim=1)


def loss_fn(variant, model, data, idx, group):
    if variant == "FREQ":
        pred = model(data.s_plate[idx], data.h_plate[idx])
        return (((pred - data.f1[idx]) / data.f1[idx]) ** 2).mean()
    q, s, h = data.q[idx], data.s[idx], data.h[idx]
    if variant == "V3":
        return model.energy(q, s, h, data.compliance(idx), group=group).mean()
    if isinstance(model, models.RitzOperator):
        w, k = model(q, s, h, group=group)
    else:
        w, k = model(q, s, h)
    wr, kr = data.targets(idx)
    wr, kr = wr.to(w.dtype), kr.to(k.dtype)
    return (rel_l2(w, wr) + TC["lambda_kappa"] * rel_l2(k, kr)).mean()


def batches(variant, data, batch, group, generator):
    """Index batches for one epoch. V2/V3 use blocks of `group` loads per plate."""
    dev = data.s.device
    if variant == "FREQ":
        yield from torch.randperm(data.ns, generator=generator).to(dev).split(batch)
        return
    if group == 1:
        yield from torch.randperm(data.ns * data.nl, generator=generator).to(dev).split(batch)
        return
    order = torch.rand(data.ns, data.nl, generator=generator).argsort(1)
    nb = data.nl // group
    blocks = (order[:, :nb * group] + torch.arange(data.ns)[:, None] * data.nl).reshape(-1, group)
    blocks = blocks[torch.randperm(len(blocks), generator=generator)]
    for part in blocks.split(max(1, batch // group)):
        yield part.reshape(-1).to(dev)


def group_size(variant, data):
    if variant in ("V2", "V3", "V2noh"):
        return min(TC["group_loads"], data.nl)
    return 1


def evaluate_loss(variant, model, data, batch):
    n = data.ns if variant == "FREQ" else data.ns * data.nl
    group = group_size(variant, data)
    if group > 1:
        group = data.nl
        batch = max(batch // group, 1) * group
    total = 0.0
    with torch.no_grad():
        for idx in torch.arange(n, device=data.s.device).split(batch):
            total += float(loss_fn(variant, model, data, idx, group)) * len(idx)
    return total / n


def train(variant, op, seed, data_dir=DATA, run_root=RUNS, epochs=None, device=None,
          max_hours=None, quiet=False):
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    epochs = epochs or TC["epochs"]
    run = Path(run_root) / f"{variant}_{op}_s{seed}"
    run.mkdir(parents=True, exist_ok=True)
    if (run / "done.json").exists():
        return run
    torch.manual_seed(seed)
    gen = torch.Generator().manual_seed(1000 + seed)
    dtype = torch.float32 if variant in ("V0", "V1") else torch.float64
    tr = Split(Path(data_dir) / f"train_{op}.npz", device, dtype)
    va = Split(Path(data_dir) / f"val_{op}.npz", device, dtype)
    model = models.build(variant).to(device)
    if variant == "FREQ":
        model.f_over_h.fill_(float((tr.f1 / tr.h_plate).mean()))
    model_batch = TC["batch"] if variant != "FREQ" else 64
    group = group_size(variant, tr)
    n_items = tr.ns if variant == "FREQ" else tr.ns * tr.nl
    steps = max(1, int(np.ceil(n_items / model_batch)))
    opt = torch.optim.Adam(model.parameters(), lr=TC["lr"])
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs * steps, eta_min=TC["lr_min"])
    start, best, bad, seconds = 0, float("inf"), 0, 0.0
    if (run / "last.pt").exists():
        ck = torch.load(run / "last.pt", map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        sched.load_state_dict(ck["sched"])
        gen.set_state(ck["gen"].cpu())
        start, best, bad, seconds = ck["epoch"], ck["best"], ck["bad"], ck["seconds"]
    else:
        (run / "log.csv").write_text("epoch,train_loss,val_loss,seconds,lr\n")
    session = time.perf_counter()
    for epoch in range(start, epochs):
        t0 = time.perf_counter()
        total, count = 0.0, 0
        for idx in batches(variant, tr, model_batch, group, gen):
            opt.zero_grad(set_to_none=True)
            loss = loss_fn(variant, model, tr, idx, group)
            loss.backward()
            opt.step()
            if sched.last_epoch < epochs * steps:
                sched.step()
            total += loss.item() * len(idx)
            count += len(idx)
        val = evaluate_loss(variant, model, va, model_batch)
        seconds += time.perf_counter() - t0
        with open(run / "log.csv", "a") as fh:
            fh.write(f"{epoch + 1},{total / count:.6e},{val:.6e},{seconds:.1f},"
                     f"{opt.param_groups[0]['lr']:.3e}\n")
        if not quiet:
            print(f"{run.name} epoch {epoch + 1}/{epochs} train {total / count:.4e} "
                  f"val {val:.4e}", flush=True)
        if val < best - 1e-12:
            best, bad = val, 0
            torch.save({"model": model.state_dict(), "variant": variant, "epoch": epoch + 1},
                       run / "best.pt")
        else:
            bad += 1
        torch.save({"model": model.state_dict(), "opt": opt.state_dict(),
                    "sched": sched.state_dict(), "gen": gen.get_state(), "epoch": epoch + 1,
                    "best": best, "bad": bad, "seconds": seconds}, run / "last.tmp")
        (run / "last.tmp").replace(run / "last.pt")
        if bad >= TC["patience"]:
            break
        if max_hours and time.perf_counter() - session > max_hours * 3600:
            return run                      # resubmit to continue
    (run / "done.json").write_text(json.dumps(
        {"variant": variant, "op": op, "seed": seed, "best_val": best, "seconds": seconds,
         "device": str(device), "threads": torch.get_num_threads()}, indent=1))
    return run


def load_model(run, device="cpu"):
    ck = torch.load(Path(run) / "best.pt", map_location=device, weights_only=False)
    model = models.build(ck["variant"]).to(device)
    model.load_state_dict(ck["model"])
    if hasattr(model, "set_grid"):
        model.set_grid(*models.grid_points())
    return model.eval()


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--variant", required=True, choices=VARIANTS)
    ap.add_argument("--op", required=True, choices=["hold", "full"])
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--data", default=str(DATA))
    ap.add_argument("--runs", default=str(RUNS))
    ap.add_argument("--epochs", type=int)
    ap.add_argument("--device")
    ap.add_argument("--max-hours", type=float)
    a = ap.parse_args()
    train(a.variant, a.op, a.seed, a.data, a.runs, a.epochs, a.device, a.max_hours)
