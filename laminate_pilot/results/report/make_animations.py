"""GIFs of the operator at work, all computed from the trained V2 model and the Ritz solver.

    python results/report/make_animations.py [operator_vs_solver|design_search|layup_morph|at_work]
"""
import io
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src import loads, predict, ritz, stacks, truth  # noqa: E402
from src.config import CFG  # noqa: E402
from src.laminate import full_angles, xi_from_codes  # noqa: E402
from src.material import Qbar, T_matrix, failure_index  # noqa: E402
from src.train import load_model  # noqa: E402

torch.set_num_threads(2)
OUT = ROOT / "results" / "report" / "animations"
OUT.mkdir(parents=True, exist_ok=True)
EXT = [0, CFG["plate"]["a"], 0, CFG["plate"]["b"]]
W_LIM, F_MIN = CFG["design"]["frozen"]["w_lim"], CFG["design"]["frozen"]["f_min"]
T_PLY = CFG["material"]["ply_t"]
R = ritz.get(CFG["ritz"]["P_ref"])
MODEL = load_model(ROOT / "runs" / "V2_full_s0")
HEAD = load_model(ROOT / "runs" / "FREQ_full_s0")
ANGLE_COLOR = {0: "#1b9e77", 45: "#d95f02", -45: "#7570b3", 90: "#e7298a"}
plt.rcParams.update({"font.size": 9})


def grid(v):
    return np.asarray(v).reshape(33, 17)


def operator(codes, q):
    """Deflection (mm), curvature, f1 and solve time of the V2 operator."""
    n = len(codes)
    s = np.column_stack([xi_from_codes(codes[None]), [n / 10]])
    h = np.array([2 * n * T_PLY])
    t0 = time.perf_counter()
    w, k = predict.fields(MODEL, q[None], s, h)
    dt = time.perf_counter() - t0
    return w[0] * 1e3, k[0], float(predict.frequency(HEAD, s, h)[0]), dt


def solver(codes, q):
    n = len(codes)
    xi, h = xi_from_codes(codes), 2 * n * T_PLY
    t0 = time.perf_counter()
    K = R.K(xi, h)
    c = np.linalg.solve(K, R.B_load @ q)
    w = R.E_w @ c
    dt = time.perf_counter() - t0
    return w * 1e3, R.E_k @ c, R.f1(xi, h, K=K), dt


def ply_stress(codes, kappa):
    """Failure index on the grid: the largest over all plies and both faces."""
    angles = full_angles(codes)
    z = ritz.stress_operators(len(codes))
    fi = np.zeros(kappa.shape[1])
    for k, th in enumerate(angles):
        s = np.tensordot(T_matrix(th) @ Qbar(th), kappa, axes=1)
        fi = np.maximum(fi, np.maximum(failure_index(s * z[k, 0]), failure_index(s * z[k, 1])))
    return fi


def stack_axis(ax, codes, title):
    angles = full_angles(codes)
    for i, a in enumerate(angles):
        ax.barh(i, 1, color=ANGLE_COLOR[a], edgecolor="white")
        ax.text(0.5, i, f"{a}°", ha="center", va="center", color="white", fontsize=7)
    ax.set_ylim(-0.5, 19.5)
    ax.set_xticks([])
    ax.set_yticks([])
    ax.set_title(title)


def field(ax, z, title, lim=None, cmap="RdBu_r", vmin=None):
    lim = np.abs(z).max() or 1.0 if lim is None else lim
    x, y = np.linspace(0, EXT[1], 33), np.linspace(0, EXT[3], 17)
    vmin = -lim if vmin is None else vmin
    cs = ax.contourf(x, y, grid(z).T, levels=np.linspace(vmin, lim, 17), cmap=cmap, extend="both")
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return cs


def pressure(ax, q, title):
    z = q.reshape(32, 16) / 1e3
    lim = np.abs(z).max() or 1.0
    x = (np.arange(32) + 0.5) * EXT[1] / 32
    y = (np.arange(16) + 0.5) * EXT[3] / 16
    cs = ax.contourf(x, y, z.T, levels=np.linspace(-lim, lim, 17), cmap="PuOr_r")
    ax.set_xlim(0, EXT[1])
    ax.set_ylim(0, EXT[3])
    ax.set_aspect("equal")
    ax.set_title(title)
    ax.set_xticks([])
    ax.set_yticks([])
    return cs


class Gif:
    """Frames are stored as compressed palette images to keep memory low."""

    def __init__(self, name, ms):
        self.name, self.ms, self.frames = name, ms, []

    def add(self, fig, hold=1):
        buf = io.BytesIO()
        fig.savefig(buf, format="png", dpi=90)
        plt.close(fig)
        im = Image.open(buf).convert("P", palette=Image.ADAPTIVE, colors=128)
        self.frames += [im] * hold

    def save(self):
        first, rest = self.frames[0], self.frames[1:]
        first.save(OUT / f"{self.name}.gif", save_all=True, append_images=rest, duration=self.ms,
                   loop=0, optimize=False)
        first.convert("RGB").save(OUT / f"{self.name}.png")
        self.frames[len(self.frames) // 2].convert("RGB").save(OUT / f"{self.name}.png")
        print("wrote", self.name, len(self.frames), "frames", flush=True)


def operator_vs_solver():
    plates = stacks.make_splits()["A"]
    picks = [plates[i] for i in np.linspace(40, len(plates) - 1, 6).astype(int)]
    rng = np.random.default_rng(31)
    gif = Gif("operator_vs_solver", 900)
    for p, (n, idx) in enumerate(picks):
        codes = stacks.unique_plates(n)[1][idx].astype(np.int64)
        for fam in ("train", f"H{p % 6 + 1}", f"H{(p + 3) % 6 + 1}"):
            q = loads.sample(fam, 1, rng)[0]
            for fn in (operator, solver):          # warm up so timings are fair
                fn(codes, q)
            wp, _, _, tp = operator(codes, q)
            wr, _, _, tr = solver(codes, q)
            fig, ax = plt.subplots(1, 5, figsize=(14, 2.9), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [0.25, 1, 1, 1, 1]})
            stack_axis(ax[0], codes, f"{2 * n} plies")
            pressure(ax[1], q, f"load ({fam}) kPa, peak {np.abs(q).max() / 1e3:.1f}")
            lim = np.abs(wr).max()
            field(ax[2], wr, f"true (Ritz), {tr * 1e3:.2f} ms", lim)
            cs = field(ax[3], wp, f"V2 operator, {tp * 1e3:.2f} ms", lim)
            fig.colorbar(cs, ax=ax[2:4], shrink=0.7, label="w (mm)")
            err = 100 * np.linalg.norm(wp - wr) / np.linalg.norm(wr)
            cs = field(ax[4], wp - wr, f"error, rel. L2 {err:.2f}%", cmap="PiYG")
            fig.colorbar(cs, ax=ax[4], shrink=0.7, label="mm")
            fig.suptitle(f"held-out lay-up {p + 1} of 6 (test A), single CPU query")
            gif.add(fig)
    gif.save()


def layup_morph():
    seqs = {"quasi-isotropic": [0, 1, 2, 3], "all ±45": [1, 2], "90 outside": [3, 3, 1, 2]}
    q = loads.design_set()[1]
    gif = Gif("layup_morph", 800)
    for name, pat in seqs.items():
        for n in range(3, 11):
            codes = np.array((pat * 5)[:n])
            wp, _, fp, _ = operator(codes, q)
            wr, _, fr, _ = solver(codes, q)
            fig, ax = plt.subplots(1, 4, figsize=(12, 2.9), constrained_layout=True,
                                   gridspec_kw={"width_ratios": [0.25, 1, 1, 1]})
            stack_axis(ax[0], codes, f"{2 * n} plies")
            pressure(ax[1], q, "design load (kPa)")
            lim = np.abs(wr).max()
            field(ax[2], wr, f"true: peak {lim:.2f} mm, f1 {fr:.0f} Hz", lim)
            cs = field(ax[3], wp, f"V2: peak {np.abs(wp).max():.2f} mm, f1 {fp:.0f} Hz", lim)
            fig.colorbar(cs, ax=ax[2:], shrink=0.7, label="w (mm)")
            fig.suptitle(f"{name}: adding plies (colour scale is rescaled each frame)")
            gif.add(fig)
    gif.save()


def design_data():
    """Every unique plate with its mass, worst deflection and f1 from the sweep."""
    table, lam = truth.load_truth(), CFG["design"]["lambda_primary"]
    mass, w, f = [], [], []
    for n in stacks.NS:
        t = table[f"n{n}"]
        inv = stacks.unique_plates(n)[2]
        m = CFG["material"]["rho"] * 2 * n * T_PLY * EXT[1] * EXT[3]
        mass.append(np.full(len(inv), m))
        w.append(truth.worst_w(t, lam)[inv] * 1e3)
        f.append(t[inv, 2])
    return table, np.concatenate(mass), np.concatenate(w), np.concatenate(f)


def design_search():
    table, mass, w, _ = design_data()
    lam = CFG["design"]["lambda_primary"]
    Q = loads.design_set(lam)
    ms = np.unique(mass)
    rng = np.random.default_rng(0)
    jitter = mass + rng.uniform(-0.008, 0.008, len(mass))
    bg, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
    ax.hexbin(jitter, w, gridsize=(160, 110), yscale="log", cmap="Greys", bins="log", mincnt=1)
    ax.axhspan(0.3, W_LIM * 1e3, color="#4daf4a", alpha=0.15)
    ax.axhline(W_LIM * 1e3, color="#2b7a2b", lw=1)
    ax.set_xlabel("mass (kg)")
    ax.set_ylabel("worst deflection over the 20 design loads (mm)")
    ax.text(ms[0], W_LIM * 1e3 * 0.9, f"feasible: w <= {W_LIM * 1e3:.2f} mm and f1 >= {F_MIN:.0f} Hz",
            va="top", color="#2b7a2b")
    bg.canvas.draw()
    lims = ax.get_xlim(), ax.get_ylim()
    k_true = None
    for n in stacks.NS:
        t = table[f"n{n}"]
        m = truth.margin(truth.worst_w(t, lam), t[:, 2], W_LIM, F_MIN)
        if (m >= 0).any():
            k_true = (n, int(np.argmax(m)), t)
            break
    nt, it, tt = k_true
    true_pt = (CFG["material"]["rho"] * 2 * nt * T_PLY * EXT[1] * EXT[3],
               float(truth.worst_w(tt[it:it + 1], lam)[0] * 1e3))
    plt.close(bg)

    def frame(points, title):
        fig, a = plt.subplots(figsize=(10, 6), constrained_layout=True)
        a.hexbin(jitter, w, gridsize=(160, 110), yscale="log", cmap="Greys", bins="log", mincnt=1)
        a.axhspan(lims[1][0], W_LIM * 1e3, color="#4daf4a", alpha=0.15)
        a.axhline(W_LIM * 1e3, color="#2b7a2b", lw=1)
        a.set_xlim(lims[0])
        a.set_ylim(lims[1])
        a.set_xlabel("mass (kg)")
        a.set_ylabel("worst deflection over the 20 design loads (mm)")
        for x, y, style in points:
            a.scatter(x, y, **style)
        a.set_title(title)
        a.legend(loc="upper right", fontsize=8)
        return fig

    gif = Gif("design_search", 1100)
    gif.add(frame([([ms[0]], [np.nan], {"label": f"{len(mass):,} lay-ups from the sweep", "c": "grey"})],
                  "The design space"), hold=2)
    history, queries = [], 0
    for n in stacks.NS:
        xi = stacks.xi_of(n)
        h = np.full(len(xi), 2 * n * T_PLY)
        s = np.column_stack([xi, np.full(len(xi), n / 10)])
        wp = predict.worst_deflection(MODEL, s, h, Q, batch=256)
        fp = predict.frequency(HEAD, s, h)
        pm = truth.margin(wp, fp, W_LIM, F_MIN)
        queries += len(xi) * len(Q)
        m_kg = CFG["material"]["rho"] * 2 * n * T_PLY * EXT[1] * EXT[3]
        short = np.argsort(-pm)[:CFG["design"]["shortlist"]]
        ref_w = np.empty(len(short))
        ref_m = np.empty(len(short))
        for j, i in enumerate(short):
            K = R.K(xi[i], h[i])
            ww = np.abs(R.E_w @ np.linalg.solve(K, R.B_load @ Q.T)).max()
            ref_w[j] = ww * 1e3
            ref_m[j] = truth.margin(ww, R.f1(xi[i], h[i], K=K), W_LIM, F_MIN)
        show = rng.permutation(len(xi))[:2500]
        cand = (m_kg + rng.uniform(-0.008, 0.008, len(show)), wp[show] * 1e3,
                {"s": 3, "c": "#377eb8", "label": f"operator scores all {len(xi):,} plates (up to 2,500 drawn)"})
        sl = (np.full(len(short), m_kg) + rng.uniform(-0.008, 0.008, len(short)), ref_w,
              {"s": 6, "c": "#ff7f00", "label": f"best {len(short)} re-checked with Ritz"})
        gif.add(frame(history + [cand], f"{2 * n} plies: operator screens every unique lay-up"))
        found = (ref_m >= 0).any()
        note = "feasible lay-up verified" if found else "none feasible, add plies"
        gif.add(frame(history + [cand, sl], f"{2 * n} plies: Ritz re-check, {note}"))
        history.append(([m_kg], [ref_w.min()], {"s": 30, "c": "#984ea3",
                                                "label": f"best at {2 * n} plies"}))
        if found:
            best = int(short[np.argmax(ref_m)])
            bw = float(ref_w[np.argmax(ref_m)])
            break
    codes = stacks.unique_plates(n)[1][best]
    stack = "/".join(str(CFG["angles"][c]) for c in codes)
    final = history[:-1] + [
        ([true_pt[0]], [true_pt[1]], {"s": 260, "marker": "o", "facecolors": "none",
                                      "edgecolors": "black", "linewidths": 2,
                                      "label": f"true lightest ({2 * nt} plies, {true_pt[1]:.3f} mm)"}),
        ([m_kg], [bw], {"s": 180, "marker": "*", "c": "red",
                        "label": f"operator's pick ({2 * n} plies, {bw:.3f} mm)"})]
    gif.add(frame(final, f"Pick: [{stack}]s after {queries:,} operator queries"), hold=4)
    gif.save()


def at_work():
    """Stack optimisation at 14 plies: one ply-angle change at a time, scored by the
    operator, with load, deflection, ply failure index and network activations."""
    lam = CFG["design"]["lambda_primary"]
    Q = loads.design_set(lam)

    def score(codes):
        s = np.column_stack([xi_from_codes(codes[None]), [len(codes) / 10]])
        h = np.array([2 * len(codes) * T_PLY])
        return float(predict.worst_deflection(MODEL, s, h, Q)[0])

    codes = np.zeros(7, dtype=np.int64)
    path, hist = [codes.copy()], [score(codes)]
    while True:                                        # greedy single-ply moves
        trials = []
        for i in range(7):
            for a in range(4):
                if a != codes[i]:
                    c = codes.copy()
                    c[i] = a
                    trials.append((score(c), i, a, c))
        best = min(trials, key=lambda t: t[0])
        if best[0] >= hist[-1] - 1e-9:
            break
        codes = best[3]
        path.append(codes.copy())
        hist.append(best[0])
    gif = Gif("neural_operator_at_work", 1400)
    linears = [m for m in MODEL.net if isinstance(m, torch.nn.Linear)]
    for it, c in enumerate(path):
        s = np.column_stack([xi_from_codes(c[None]), [0.7]])
        h = np.array([14 * T_PLY])
        w_all, _ = predict.fields(MODEL, Q, np.repeat(s, 20, 0), np.repeat(h, 20))
        j = int(np.argmax(np.abs(w_all).max(1)))       # governing load
        wp, kp, fp, _ = operator(c, Q[j])
        wr, kr, _, _ = solver(c, Q[j])
        acts, x = [s[0]], torch.tensor(s, dtype=torch.float64)
        with torch.no_grad():
            for m in MODEL.net:
                x = m(x)
                if isinstance(m, torch.nn.Tanh):
                    acts.append(x[0].numpy())
        fig = plt.figure(figsize=(13, 7.2), constrained_layout=True)
        gs = fig.add_gridspec(3, 4, width_ratios=[0.35, 1, 1, 1])
        stack_axis(fig.add_subplot(gs[:2, 0]), c, "stack")
        pressure(fig.add_subplot(gs[0, 1]), Q[j], f"1. pressure load (kPa), design load {j + 1}")
        a = fig.add_subplot(gs[0, 2])
        for li, v in enumerate(acts):
            yy = np.linspace(0, 1, len(v))
            a.scatter(np.full(len(v), li), yy, c=v, cmap="coolwarm", s=10 if len(v) > 4 else 60,
                      vmin=-1, vmax=1)
        a.set_title(f"2. network: 4 inputs, {len(linears) - 1} hidden layers")
        a.set_xticks(range(len(acts)), ["in", "h1", "h2", "h3", "h4"][:len(acts)])
        a.set_yticks([])
        with torch.no_grad():
            N = MODEL.correction(torch.tensor(s, dtype=torch.float64))[0].numpy()
        a = fig.add_subplot(gs[0, 3])
        lim = np.percentile(np.abs(N), 99) or 1
        a.imshow(N, cmap="RdBu_r", vmin=-lim, vmax=lim)
        a.set_title("3. predicted 144 x 144 correction matrix")
        a.set_xticks([])
        a.set_yticks([])
        lim = np.abs(wr).max()
        cs = field(fig.add_subplot(gs[1, 1]), wp, f"4. operator deflection, peak {np.abs(wp).max():.3f} mm",
                   lim)
        field(fig.add_subplot(gs[1, 2]), wr, f"true (Ritz), peak {lim:.3f} mm", lim)
        a = fig.add_subplot(gs[1, 3])
        fi = ply_stress(c, kp)
        cf = field(a, fi, f"5. ply failure index (max stress), peak {fi.max():.3f}", fi.max(),
                   cmap="inferno", vmin=0)
        fig.colorbar(cf, ax=a, shrink=0.7)
        a = fig.add_subplot(gs[2, :])
        a.plot(range(len(hist)), hist * 1000 if isinstance(hist, np.ndarray) else np.array(hist) * 1e3,
               color="#bbbbbb")
        a.plot(range(it + 1), np.array(hist[:it + 1]) * 1e3, "o-", color="#d62728")
        a.axhline(W_LIM * 1e3, color="green", ls="--", label="limit 1.06 mm")
        a.set_yscale("log")
        a.set_xlabel("optimisation step (one ply angle changed per step)")
        a.set_ylabel("worst w, 20 loads (mm)")
        ok = hist[it] <= W_LIM and fp >= F_MIN
        a.set_title(f"6. step {it}: {hist[it] * 1e3:.3f} mm, f1 {fp:.0f} Hz, "
                    f"{'FEASIBLE' if ok else 'not feasible'}")
        a.legend()
        gif.add(fig, hold=4 if it == len(path) - 1 else 1)
    gif.save()


if __name__ == "__main__":
    jobs = {"operator_vs_solver": operator_vs_solver, "design_search": design_search,
            "layup_morph": layup_morph, "at_work": at_work}
    for name in (sys.argv[1:] or jobs):
        jobs[name]()
