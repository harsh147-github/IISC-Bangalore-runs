"""Renders results/video/neural_operator_story.mp4 from recorded data (nothing here is invented):
  cache/train_V1.npz, cache/train_V2.npz   record_training.py  (re-training from random start)
  cache/sweep.npz                          sweep_all.py        (operator over all 1,179,122 plates)
  runs/V2_full_s0, runs/FREQ_full_s0       the published trained models
  data/truth.npz, results/report/true_optima.json, results/timing/timing_per_plate.csv

    python results/video/make_video.py [scene ...]     scenes: intro train_V1 train_V2 flow sweep lock outro
"""
import csv
import json
import sys
import time
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import imageio.v2 as imageio  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import loads, ritz, stacks, truth  # noqa: E402
from src.config import CFG, DATA, RUNS  # noqa: E402
from src.laminate import full_angles  # noqa: E402
from src.train import load_model  # noqa: E402

torch.set_num_threads(2)
CACHE, OUT = ROOT / "results" / "video" / "cache", ROOT / "results" / "video"
FPS = 15
A, B = CFG["plate"]["a"], CFG["plate"]["b"]
W_LIM, F_MIN = CFG["design"]["frozen"]["w_lim"], CFG["design"]["frozen"]["f_min"]
RHO, PLY = CFG["material"]["rho"], CFG["material"]["ply_t"]
COL = {0: "#1b9e77", 45: "#d95f02", -45: "#7570b3", 90: "#e7298a"}
plt.rcParams.update({"font.size": 10, "axes.titlesize": 11})
GRID_X, GRID_Y = np.linspace(0, A, 33), np.linspace(0, B, 17)


class Video:
    def __init__(self, path):
        self.w = imageio.get_writer(str(path), fps=FPS, codec="libx264", macro_block_size=1,
                                    ffmpeg_params=["-crf", "22", "-an"])

    def add(self, fig, seconds):
        fig.canvas.draw()
        img = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
        plt.close(fig)
        for _ in range(max(1, round(seconds * FPS))):
            self.w.append_data(img)

    def close(self):
        self.w.close()


def new_fig(title, caption=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    fig.text(0.015, 0.955, title, fontsize=17, weight="bold", va="center")
    if caption:
        fig.text(0.015, 0.035, caption, fontsize=11.5, va="center", color="#222")
    return fig


def card(lines, size=19, title=None):
    fig = plt.figure(figsize=(12.8, 7.2), dpi=100)
    if title:
        fig.text(0.05, 0.9, title, fontsize=30, weight="bold", va="center")
    y = 0.74 if title else 0.85
    for ln in lines:
        fig.text(0.05, y, ln, fontsize=size, va="top")
        y -= 0.085
    return fig


def mm_field(ax, z, lim, title=None):
    ax.contourf(GRID_X, GRID_Y, np.asarray(z).reshape(33, 17).T, levels=np.linspace(-lim, lim, 17),
                cmap="RdBu_r", extend="both")
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    if title:
        ax.set_title(title)


def pressure(ax, q, title):
    z = np.asarray(q).reshape(32, 16) / 1e3
    lim = np.abs(z).max() or 1
    ax.contourf((np.arange(32) + .5) * A / 32, (np.arange(16) + .5) * B / 16, z.T,
                levels=np.linspace(-lim, lim, 17), cmap="PuOr_r")
    ax.set_xlim(0, A); ax.set_ylim(0, B); ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title)


def stack_axis(ax, codes, title, locked=None):
    ang = full_angles(np.asarray(codes))
    n = len(codes)
    for i, a in enumerate(ang):
        k = i if i < n else 2 * n - 1 - i
        on = locked is None or k < locked
        ax.barh(i, 1, color=COL[a] if on else "#dddddd", edgecolor="white")
        ax.text(.5, i, f"{a}°" if on else "?", ha="center", va="center", fontsize=7,
                color="white" if on else "#777")
    ax.set_ylim(-.5, len(ang) - .5); ax.invert_yaxis(); ax.set_xticks([]); ax.set_yticks([])
    ax.set_title(title)


# --------------------------------------------------------------------------- scenes
def intro(v):
    v.add(card(["A neural operator for laminate design:", "how it learns, and how it searches 1.18 million plates"],
               size=24, title="From a blank graph to the lightest plate"), 4)
    d = np.load(DATA / "test_A.npz")
    p, n = 3, int(np.load(DATA / "test_A.npz")["n"][3])
    fig = new_fig("The problem",
                  "Plate 0.5 m x 0.25 m, simply supported, carbon/epoxy. Choose ply count and ply angles (0, 45, -45, 90) to be lightest.")
    ax = fig.add_axes([.04, .2, .36, .62]); pressure(ax, d["q"][p, 0], "An example pressure load (kPa)")
    ax = fig.add_axes([.45, .2, .08, .62]); stack_axis(ax, d["codes"][p, :n], f"a lay-up\n({2 * n} plies)")
    fig.text(.58, .78, "Question:", fontsize=17, weight="bold")
    for i, t in enumerate(["Which stack is lightest while still:", "   - bending less than 1.06 mm under 20 load cases", "   - vibrating above 90 Hz",
                           "", "Checking one stack with a solver takes", "milliseconds. There are 1,398,080 stacks", "(1,179,122 distinct plates).",
                           "", "So: teach a neural network to give the", "deflection field instantly, then search."]):
        fig.text(.58, .72 - i * .052, t, fontsize=14)
    v.add(fig, 9)
    v.add(card(["1. Training: a blank network turns into a function (real re-run)",
                "2. How one load and one lay-up travel through the trained network",
                "3. Inference: the operator scores every plate, with a speed counter",
                "4. Lock and move: how the final stack is chosen, one ply position at a time"],
               size=21, title="What you will see"), 7)


def train_scene(v, name, title, note):
    z = np.load(CACHE / f"train_{name}.npz")
    nsn, tp = int(z["n"]), z["step"]
    w_true, case_q = z["w_true"] * 1e3, z["case_q"]
    lim = np.abs(w_true[0]).max()
    epochs, spe = int(z["epochs"]), int(z["steps_per_epoch"])
    Nlim = np.abs(z["N"][-1]).max() if name == "V2" else 1
    pk_true = z["pk_true"] * 1e3
    frames = list(range(nsn))
    for k in frames:
        pred = z["w_cases"][k] * 1e3
        fig = new_fig(title, note)
        gs = fig.add_gridspec(2, 5, left=.05, right=.98, top=.88, bottom=.14, wspace=.35, hspace=.38)
        ax = fig.add_subplot(gs[0, :2])
        st = np.maximum(tp[:k + 1], 1)
        ax.loglog(st, z["val"][:k + 1], "-o", ms=3, color="#d62728", label="validation loss")
        tr = z["train"][:k + 1]; ok = ~np.isnan(tr)
        ax.loglog(st[ok], tr[ok], "-", color="#1f77b4", label="training loss")
        ax.set_xlim(1, max(tp) * 1.2); ax.set_ylim(np.nanmin(z["val"]) * .7, np.nanmax(z["val"]) * 1.5)
        ax.set_xlabel("training step"); ax.set_title(f"loss falling   (epoch {z['epoch'][k]:.2f} of {epochs})")
        ax.legend(loc="upper right", fontsize=8); ax.grid(alpha=.3)
        pressure(fig.add_subplot(gs[0, 2]), case_q[0], "load (held-out case)")
        mm_field(fig.add_subplot(gs[0, 3]), w_true[0], lim, f"true deflection, peak {np.abs(w_true[0]).max():.2f} mm")
        err = np.linalg.norm(pred[0] - w_true[0]) / np.linalg.norm(w_true[0])
        mm_field(fig.add_subplot(gs[0, 4]), pred[0], lim, f"network, peak {np.abs(pred[0]).max():.2f} mm\nerror {100 * err:.1f}%")
        ax = fig.add_subplot(gs[1, :2])
        ps = np.maximum(z["pk_scatter"][k] * 1e3, 1e-2)
        ax.loglog(pk_true, ps, ".", ms=4, color="#2ca02c")
        ax.plot([1e-2, 30], [1e-2, 30], "k--", lw=.8)
        ax.set_xlim(.03, 30); ax.set_ylim(1e-2, 30)
        med = np.median(np.abs(ps - pk_true) / pk_true)
        ax.set_xlabel("true peak deflection (mm)"); ax.set_ylabel("network (mm)")
        ax.set_title(f"300 unseen cases: median peak error {100 * med:.1f}%"); ax.grid(alpha=.3)
        ax = fig.add_subplot(gs[1, 2:4 if name == "V2" else 5])
        xs = np.linspace(0, A, 33)
        for c, colr in zip(range(3), ("#1f77b4", "#ff7f0e", "#2ca02c")):
            ax.plot(xs, w_true[c][:, 8], "--", color=colr, lw=1.2)
            ax.plot(xs, pred[c][:, 8], "-", color=colr, lw=2)
        ax.set_xlabel("position along the 0.5 m side (m)"); ax.set_ylabel("deflection (mm)")
        ax.set_title("centre-line of 3 held-out plates: dashed truth, solid network"); ax.grid(alpha=.3)
        if name == "V2":
            ax = fig.add_subplot(gs[1, 4])
            ax.imshow(z["N"][k], cmap="RdBu_r", vmin=-Nlim, vmax=Nlim)
            ax.set_xticks([]); ax.set_yticks([]); ax.set_title("learned 144x144\ncorrection matrix")
        fig.text(.98, .955, f"step {int(tp[k]):,} of {epochs * spe:,}", ha="right", fontsize=11, va="center")
        hold = 1.1 if k < 11 else (0.3 if k < nsn - 1 else 4)
        v.add(fig, hold)


def flow_scene(v):
    d = np.load(DATA / "test_A.npz")
    model = load_model(RUNS / "V2_full_s0").double()
    r = ritz.get(12)
    Linv, Bl = model.Linv.numpy(), model.B_load.numpy()
    sel = [(3, 0), (3, 0), (3, 0), (3, 0), (3, 0), (3, 0)] + [(p, 0) for p in (10, 20, 30, 40, 50, 60, 70, 80)]
    state = {}

    def run(p, l):
        n = int(d["n"][p]); codes = d["codes"][p, :n]; q = d["q"][p, l]
        s = torch.tensor([[*d["xi"][p], n / 10]], dtype=torch.float64); h = 2 * n * PLY
        acts, x = [], s
        with torch.no_grad():
            for layer in model.net:
                x = layer(x)
                if isinstance(layer, torch.nn.Tanh):
                    acts.append(x[0].numpy().copy())
            N = x.view(144, 144).numpy()
        f = Bl @ q; ft = Linv @ f
        y = ft + N @ ft; c = (Linv.T @ y) * (12 / h**3); w = r.E_w @ c * 1e3
        wt = r.E_w @ d["c"][p, l] * 1e3
        return dict(n=n, codes=codes, q=q, s=s[0].numpy(), acts=acts, N=N, f=f, c=c, w=w, wt=wt, h=h)

    def draw(st, upto, mark=None, tag=""):
        fig = new_fig("How data flows through the trained network" + tag,
                      "(1)(2) load -> 144 modal forces.   (3)(4) lay-up numbers -> 4 hidden layers -> 144x144 correction.   (5)(6) combine -> coefficients -> deflection.")
        gs = fig.add_gridspec(2, 3, left=.05, right=.98, top=.88, bottom=.12, wspace=.3, hspace=.4)

        def box(ax, k):
            for sp in ax.spines.values():
                sp.set_linewidth(4 if mark == k else .8); sp.set_color("#d62728" if mark == k else "k")
        ax = fig.add_subplot(gs[0, 0])
        if upto >= 1:
            pressure(ax, st["q"], "(1) pressure load, 32x16 cells")
        else:
            ax.axis("off")
        box(ax, 1)
        ax = fig.add_subplot(gs[0, 1])
        if upto >= 2:
            ax.bar(range(144), st["f"], color="#555"); ax.set_title("(2) projected onto 144 shape functions"); ax.set_xlabel("mode"); ax.grid(alpha=.3)
        else:
            ax.axis("off")
        box(ax, 2)
        ax = fig.add_subplot(gs[0, 2])
        if upto >= 3:
            m = np.zeros((128, 5)); m[:4, 0] = st["s"] / np.array([1, 1, 1, 1])
            for i, a in enumerate(st["acts"]):
                m[:, i + 1] = a
            ax.imshow(m[:, 1:], aspect="auto", cmap="RdBu_r", vmin=-1, vmax=1)
            ax.set_xticks(range(4)); ax.set_xticklabels(["layer 1", "layer 2", "layer 3", "layer 4"])
            ax.set_ylabel("neurons"); ax.set_title(f"(3) lay-up in: xi={np.round(st['s'][:3], 2)}, n={st['n']}\nneuron values (tanh)")
        else:
            ax.axis("off")
        box(ax, 3)
        ax = fig.add_subplot(gs[1, 0])
        if upto >= 4:
            lm = np.abs(st["N"]).max() or 1
            ax.imshow(st["N"], cmap="RdBu_r", vmin=-lm, vmax=lm); ax.set_xticks([]); ax.set_yticks([])
            ax.set_title("(4) network output: 144x144 correction")
        else:
            ax.axis("off")
        box(ax, 4)
        ax = fig.add_subplot(gs[1, 1])
        if upto >= 5:
            ax.bar(range(144), st["c"] * 1e3, color="#1f77b4"); ax.set_title("(5) coefficients of the plate shape"); ax.set_xlabel("mode"); ax.grid(alpha=.3)
        else:
            ax.axis("off")
        box(ax, 5)
        ax = fig.add_subplot(gs[1, 2])
        if upto >= 6:
            lim = np.abs(st["wt"]).max()
            mm_field(ax, st["w"], lim, f"(6) deflection, peak {np.abs(st['w']).max():.3f} mm\n(true {np.abs(st['wt']).max():.3f} mm, error {100 * np.linalg.norm(st['w'] - st['wt']) / np.linalg.norm(st['wt']):.2f}%)")
        else:
            ax.axis("off")
        box(ax, 6)
        return fig

    st0 = run(3, 0)
    for k in range(1, 7):
        v.add(draw(st0, k, mark=k), 2.2)
    for p, l in sel[6:]:
        v.add(draw(run(p, l), 6, tag="  (different lay-ups, same trained weights)"), 1.0)


def sweep_data():
    z = np.load(CACHE / "sweep.npz")
    t = truth.load_truth()
    return z, t


def sweep_scene(v):
    z, t = sweep_data()
    w, f, nn = z["w"].astype(np.float64), z["f"].astype(np.float64), z["n"]
    T, DONE = z["t"], z["done"]
    tot = int(DONE[-1])
    mass = RHO * A * B * 2 * nn * PLY
    marg = truth.margin(w, f, W_LIM, F_MIN)
    # exact stacks covered at the end of each chunk
    cum, off = [], 0
    stk = []
    for n in stacks.NS:
        per_plate = np.bincount(stacks.unique_plates(n)[2])
        stk.append(np.cumsum(per_plate))
    starts = {n: int(np.sum(nn < n)) for n in stacks.NS}
    base = {n: int(sum(4**m for m in stacks.NS if m < n)) for n in stacks.NS}

    def stacks_done(i):
        n = int(nn[i - 1]); k = i - starts[n]
        return base[n] + int(stk[n - stacks.NS[0]][k - 1])
    rows = list(csv.DictReader(open(ROOT / "results" / "timing" / "timing_per_plate.csv")))
    ms = {(r["method"], r["mode"]): float(r["median_s"]) for r in rows}
    t_ritz = ms[("Ritz", "one plate at a time")] * tot
    t_fe = ms[("FE", "one plate at a time")] * tot
    rng = np.random.default_rng(1)
    pick = rng.permutation(tot)[:30000]
    pick.sort()
    ck = [int(c) for c in np.linspace(0, len(DONE) - 1, 64).astype(int)]
    locked, lock_t = None, None
    for ci in ck:
        i = int(DONE[ci])
        feas = marg[:i] >= 0
        if locked is None and feas.any():
            locked = int(nn[:i][feas].min()); lock_t = T[ci]
        fig = new_fig("Inference: the operator scores every plate",
                      f"Real run of the trained V2 operator + frequency head, 8 CPU threads, 20 loads per plate. Green = predicted feasible.\nThis video plays about {T[-1] / (len(ck) * .25):.0f}x faster than real time.")
        ax = fig.add_axes([.06, .13, .55, .75])
        sub = pick[pick < i]
        jit = (np.random.default_rng(2).random(len(sub)) - .5) * .012
        fe = marg[sub] >= 0
        ax.scatter(mass[sub][~fe] + jit[~fe], w[sub][~fe] * 1e3, s=1.5, c="#bbbbbb", lw=0)
        ax.scatter(mass[sub][fe] + jit[fe], w[sub][fe] * 1e3, s=3, c="#1a9850", lw=0)
        ax.axhline(W_LIM * 1e3, color="g", lw=1)
        ax.set_yscale("log"); ax.set_xlim(.13, .52); ax.set_ylim(.25, 60)
        ax.set_xlabel("mass (kg)"); ax.set_ylabel("worst deflection over 20 loads (mm), network prediction")
        ax.set_title(f"design space so far (30,000 plates sampled for drawing)"); ax.grid(alpha=.3)
        ax2 = fig.add_axes([.66, .13, .32, .75]); ax2.axis("off")
        sd = stacks_done(i)
        lines = [(f"plates (of {tot:,})", f"{i:,}"), ("stacks (of 1,398,080)", f"{sd:,}"),
                 ("elapsed (real)", f"{T[ci]:.1f} s"), ("speed", f"{i / T[ci]:,.0f} plates/s"),
                 ("", f"= {sd / T[ci]:,.0f} stacks/s"), ("predicted feasible", f"{int(feas.sum()):,}")]
        for j, (a, b) in enumerate(lines):
            ax2.text(0, .96 - j * .075, a, fontsize=10.5, color="#444"); ax2.text(.6, .96 - j * .075, b, fontsize=13, weight="bold")
        ax2.text(0, .47, "Same job at the measured one-by-one speeds\n(timing_per_plate.csv, 1 thread):", fontsize=10.5, color="#444")
        ax2.text(0, .36, f"Ritz solver: {t_ritz / 60:.0f} min", fontsize=13)
        ax2.text(0, .29, f"Finite element: {t_fe / 86400:.1f} days", fontsize=13)
        ax2.text(0, .20, f"Operator here: {T[-1] / 60:.1f} min", fontsize=13, weight="bold")
        cur = int(nn[i - 1])
        k0 = i - starts[cur]
        reps = stacks.unique_plates(cur)[1]
        tick = "\n".join("[" + " ".join(f"{CFG['angles'][c]:>3d}" for c in reps[max(k0 - 1 - j * 997, 0)]) + "]" for j in range(6))
        ax.text(.99, .98, "stacks being scored now (half-stack,\nouter ply first):\n" + tick, transform=ax.transAxes, ha="right", va="top",
                fontsize=7.5, family="monospace", bbox=dict(fc="white", ec="#ccc", alpha=.9))
        ax2.text(0, .1, f"now scoring plates with {2 * cur} plies", fontsize=12, color="#1f77b4")
        if locked:
            ax2.text(0, .01, f"LOCK: lightest feasible = {2 * locked} plies", fontsize=14, color="#d62728", weight="bold")
        v.add(fig, .25 if ci < ck[-1] else 4)
    # final comparison with the solver truth
    tn = t[f"n{locked}"]; mt = truth.margin(truth.worst_w(tn, CFG["design"]["lambda_primary"]), tn[:, 2], W_LIM, F_MIN)
    mo = marg[nn == locked]
    fig = card([f"Plates with {2 * locked} plies: {len(mo):,}",
                f"Ritz says feasible: {int((mt >= 0).sum()):,}     operator says feasible: {int((mo >= 0).sum()):,}",
                f"Both agree on {int(((mt >= 0) & (mo >= 0)).sum()):,}.   Operator wrongly feasible: {int(((mt < 0) & (mo >= 0)).sum()):,}.   Operator wrongly infeasible: {int(((mt >= 0) & (mo < 0)).sum()):,}",
                "Lighter plates (fewer plies): neither finds any feasible plate.",
                "The published search stops at the first feasible ply count and re-solves its best 300 with Ritz."],
               size=17, title="Checked against the solver")
    v.add(fig, 8)


def lock_scene(v):
    z, t = sweep_data()
    nn = z["n"]
    n = 7
    m = truth.margin(z["w"].astype(np.float64)[nn == n], z["f"].astype(np.float64)[nn == n], W_LIM, F_MIN)
    inv = stacks.unique_plates(n)[2]
    ms = m[inv]; codes = stacks.all_codes(n)
    mask = np.ones(len(codes), bool); locked = []
    opt = json.load(open(ROOT / "results" / "report" / "true_optima.json"))["0.25"]
    shown = codes[int(np.argmax(ms))].copy()
    feas_all = ms >= 0
    cap = "For one ply position: try each of the 4 angles, scoring the best completion the network can find with the later positions still free. Keep the best, lock it, move on."
    for pos in range(7):
        best = []
        for a in range(4):
            sel = mask & (codes[:, pos] == a)
            best.append(ms[sel].max() if sel.any() else -9)
        win = int(np.argmax(best))
        for phase in (0, 1):
            fig = new_fig(f"Lock and move: position {pos + 1} of 7 (outer ply first), 14-ply plates", cap)
            ax = fig.add_axes([.04, .12, .12, .76]); stack_axis(ax, [locked[i] for i in range(pos)] + [0] * (7 - pos), "stack", locked=pos)
            ax = fig.add_axes([.26, .15, .42, .70])
            bars = ax.bar(range(4), np.array(best) * 100, color=[COL[x] for x in (0, 45, -45, 90)])
            ax.set_xticks(range(4)); ax.set_xticklabels(["0°", "45°", "-45°", "90°"])
            ax.axhline(0, color="k", lw=1)
            ax.set_ylabel("best margin reachable (%)\n(>0 means some completion is feasible)")
            ax.set_title(f"angle at position {pos + 1}: best the network can find with this angle")
            if phase:
                bars[win].set_edgecolor("#d62728"); bars[win].set_linewidth(4)
            ax.set_ylim(min(-4, min(best) * 100 * 1.15), 8); ax.grid(alpha=.3)
            ax3 = fig.add_axes([.74, .15, .24, .70]); ax3.axis("off")
            rem = int((mask).sum()); remf = int((mask & feas_all).sum())
            ax3.text(0, .9, f"stacks still open: {rem:,}", fontsize=14)
            ax3.text(0, .8, f"of them feasible: {remf:,}", fontsize=14)
            if phase:
                ax3.text(0, .62, f"LOCK {['0°', '45°', '-45°', '90°'][win]}", fontsize=24, color="#d62728", weight="bold")
            v.add(fig, 1.2 if not phase else 1.8)
        locked.append(win); mask &= codes[:, pos] == win
        if pos == 0:
            pass
    final = np.array(locked)
    r = ritz.get(12); Q = loads.design_set()
    xi = stacks.xi_of(n)[inv[np.flatnonzero((codes == final).all(1))[0]]]
    h = 2 * n * PLY
    K = r.K(xi, h)
    wmax = np.abs(r.E_w @ np.linalg.solve(K, r.B_load @ Q.T)).max() * 1e3; f1 = r.f1(xi, h, K=K)
    ang = [CFG["angles"][c] for c in final]
    fig = new_fig("Result: locked stack, checked with the Ritz solver",
                  "The real pipeline re-solves the best 300 candidates with Ritz and keeps the best verified one; here the single top candidate is shown.")
    ax = fig.add_axes([.04, .12, .12, .76]); stack_axis(ax, final, "locked stack")
    ax2 = fig.add_axes([.25, .12, .7, .76]); ax2.axis("off")
    rows = [f"half-stack (outer first): {ang}", f"Ritz check: worst deflection {wmax:.4f} mm (limit 1.06),  f1 {f1:.1f} Hz (floor 90)",
            f"feasible: {'YES' if wmax < 1.06 and f1 >= 90 else 'NO'},  mass {RHO * A * B * h:.2f} kg,  14 plies",
            f"True lightest from the exhaustive sweep: 14 plies, {opt['half_stack']}, {opt['w_mm']:.4f} mm, {opt['f1_Hz']:.1f} Hz",
            "", "How it moved: ply count first (lightest that is feasible), then position by position.",
            "Each lock drops 3 of the 4 angles at that position; the comparisons read the operator scores of all 16,384 stacks from the sweep."]
    for i, s in enumerate(rows):
        ax2.text(0, .92 - i * .1, s, fontsize=13.5)
    v.add(fig, 12)


def outro(v):
    z = np.load(CACHE / "sweep.npz")
    v.add(card(["Training re-runs for this video: V1 60 epochs, V2 40 epochs, laptop CPU",
                "(the published runs use 300 epochs).",
                f"Inference over all {int(z['done'][-1]):,} plates x 20 loads: {float(z['seconds']):.0f} s on 8 threads.",
                "Published numbers and caveats: results/report/report.html.",
                "Where it fails: fine-wavelength loads (H6) and lay-up regions never trained on.",
                "The lock-and-move picture is a way of reading the operator's ranking of all stacks;",
                "the published search ranks every plate at the chosen ply count and re-solves the best 300."],
               size=16, title="Summary"), 14)


SCENES = {"intro": intro, "train_V1": lambda v: train_scene(v, "V1", "Training V1 from a random start",
          "Compressed re-run for the video (60 epochs; published runs: 300), same loss, optimiser and batches as src/train.py."),
          "train_V2": lambda v: train_scene(v, "V2", "Training V2: physics built in, the network learns a correction",
          "Compressed re-run for the video (40 epochs; published runs: 300). It starts with the reference plate's answer, then the matrix learns."),
          "flow": flow_scene, "sweep": sweep_scene, "lock": lock_scene, "outro": outro}

if __name__ == "__main__":
    want = sys.argv[1:] or list(SCENES)
    for name in want:
        t0 = time.perf_counter()
        v = Video(OUT / f"scene_{name}.mp4")
        SCENES[name](v)
        v.close()
        print(name, f"{time.perf_counter() - t0:.0f} s", flush=True)
