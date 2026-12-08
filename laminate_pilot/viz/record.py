"""Record the animation to a video file.  Run from laminate_pilot/:

    python viz/record.py                      -> results/animation.mp4
    python viz/record.py --frames 120 --out clip.gif
"""
import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt                       # noqa: E402
import numpy as np                                    # noqa: E402
from matplotlib.animation import FFMpegWriter, PillowWriter    # noqa: E402

import engine                                         # noqa: E402

COLORS = {0: "#4cc2ff", 45: "#ffb454", -45: "#c58bff", 90: "#3fd07f"}


def scenario(n_frames, seed=4):
    """Stack walk with a moving patch, ending on the stacks of the search."""
    rng = np.random.default_rng(seed)
    cands = engine.candidates(per_n=2)
    stack = [0, 1, 2, 3, 0, 3]
    n_walk = int(0.7 * n_frames)
    for t in range(n_frames):
        if t < n_walk and t % 6 == 5:
            if t % 60 == 59:
                stack = rng.integers(0, 4, rng.integers(3, 11)).tolist()
            else:
                stack = list(stack)
                k = rng.integers(len(stack))
                stack[k] = int((stack[k] + rng.integers(1, 4)) % 4)
        if t >= n_walk:
            stack = cands[min(len(cands) - 1, (t - n_walk) * len(cands) // (n_frames - n_walk))]
        load = {"kind": "patch", "amp": 5000 * np.cos(t * 0.045),
                "x0": 0.25 + 0.17 * np.cos(t * 0.09), "y0": 0.125 + 0.075 * np.sin(t * 0.13),
                "sigma": 0.045 + 0.02 * np.sin(t * 0.05)}
        yield t, stack, load, "search" if t >= n_walk else "walk"


def contour(ax, vals, title, signed=True):
    nx, ny = engine.FX, engine.FY
    z = np.asarray(vals).reshape(nx, ny).T
    x, y = np.linspace(0, 500, nx), np.linspace(0, 250, ny)
    vmax = np.abs(z).max() or 1e-12
    levels = np.linspace(-vmax if signed else 0, vmax, 15)
    cs = ax.contourf(x, y, z, levels=levels, cmap="RdBu_r" if signed else "viridis")
    ax.contour(x, y, z, levels=levels, colors="k", linewidths=0.3)
    ax.set_aspect("equal")
    ax.set_title(f"{title}   max {vmax:.3g}", fontsize=9)
    ax.set_xticks([])
    ax.set_yticks([])
    return cs


def draw(fig, d, t, mode):
    fig.clear()
    gs = fig.add_gridspec(3, 4, height_ratios=[1, 1, 1.5])
    ax = fig.add_subplot(gs[0:2, 0])
    for k, a in enumerate(d["angles"]):
        ax.barh(k, 1, height=0.9, color=COLORS[a], alpha=1 if k == d["ply"] else 0.55,
                edgecolor="white" if k == d["ply"] else "none")
        ax.text(1.03, k, f"{a}°", va="center", fontsize=8)
    ax.set_xlim(0, 1.2)
    ax.set_ylim(-0.7, 19.7)
    ax.axis("off")
    ax.set_title(f"{2 * d['n']} plies, h = {d['h_mm']:.2f} mm", fontsize=10)
    q = np.asarray(d["q"]).reshape(32, 16).T
    axq = fig.add_subplot(gs[0, 1])
    lim = np.abs(q).max() or 1
    axq.imshow(q, origin="lower", cmap="RdBu_r", vmin=-lim, vmax=lim)
    axq.set_title(f"pressure q (kPa)   max {lim:.3g}", fontsize=9)
    axq.set_xticks([])
    axq.set_yticks([])
    contour(fig.add_subplot(gs[0, 2]), d["w"], "w, Ritz (mm)")
    contour(fig.add_subplot(gs[1, 2]), d["stress"],
            f"{d['quantity']}, ply {d['ply'] + 1}", signed=False)
    net = d["net"]
    contour(fig.add_subplot(gs[0, 3]), net["w"], f"w, {net['variant']} network (mm)")
    contour(fig.add_subplot(gs[1, 3]), np.asarray(net["w"]) - np.asarray(d["w"]),
            f"network - Ritz ({100 * net['rel_err']:.2g} %)")
    axt = fig.add_subplot(gs[1, 1])
    axt.axis("off")
    z = d["design"]
    D = np.asarray(d["D"])
    axt.text(0, 1, f"[{'/'.join(map(str, d['half']))}]s\n"
             f"xi = {d['xi'][0]:.3f}, {d['xi'][1]:.3f}, {d['xi'][2]:.3f}\n"
             f"D11 {D[0, 0]:.2f}  D22 {D[1, 1]:.2f}\nD12 {D[0, 1]:.2f}  D66 {D[2, 2]:.2f}\n"
             f"D16 {D[0, 2]:.2f}  N·m\nf1 = {d['f1']:.1f} Hz\n"
             f"design w {z['w_mm']:.3f} / {z['w_lim_mm']:.3f} mm", va="top", fontsize=9,
             family="monospace")
    axt.text(0, 0.02, "FEASIBLE" if z["feasible"] else "NOT FEASIBLE", fontsize=15,
             weight="bold", color="#3fd07f" if z["feasible"] else "#ff6b6b")
    axn = fig.add_subplot(gs[2, :])
    layers = net["layers"]
    pos = []
    for i, layer in enumerate(layers):
        n = len(layer)
        cols = 4 if n > 32 else 1
        rows = int(np.ceil(n / cols))
        pos.append(np.array([(i + (k % cols) * 0.05, 1 - (k // cols + 0.5) / rows)
                             for k in range(n)]))
    for i, edges in enumerate(net["edges"]):
        for j, (a, b, v) in enumerate(edges):
            p = pos[i][int(a * len(pos[i]) / net["sizes"][i])]
            e = pos[i + 1][b % len(pos[i + 1])]
            col = "#f48c5a" if v > 0 else "#4ca0f0"
            axn.plot([p[0], e[0]], [p[1], e[1]], color=col, lw=0.4 + abs(v), alpha=0.25)
            if j % 3 == 0:
                s = (t * 0.08 + j * 0.137 - i * 0.2) % 1
                axn.plot(*(p + s * (e - p)), ".", color=col, ms=4)
    for i, layer in enumerate(layers):
        v = np.asarray(layer)
        blink = 0.8 + 0.2 * np.sin(t * 0.7 + np.arange(len(v)) * 1.7 + i)
        axn.scatter(pos[i][:, 0], pos[i][:, 1], c=v, s=10 + 45 * np.abs(v) * blink,
                    cmap="RdBu_r", vmin=-1, vmax=1, zorder=3)
        axn.text(i, -0.07, f"{net['sizes'][i]} values", ha="center", fontsize=8)
    axn.set_ylim(-0.12, 1.02)
    axn.axis("off")
    label = "trained" if net["trained"] else "UNTRAINED"
    axn.set_title(f"{net['variant']} network, {label}: {net['source']}", fontsize=9)
    fig.suptitle("Lay-up search" if mode == "search" else "Lay-up changes under a moving load",
                 fontsize=13)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=360)
    ap.add_argument("--fps", type=int, default=10)
    ap.add_argument("--variant", default="V2")
    ap.add_argument("--runs")
    ap.add_argument("--out", default=str(engine.ROOT / "results" / "animation.mp4"))
    a = ap.parse_args()
    net = engine.Network(a.runs, a.variant)
    if a.out.endswith(".gif"):
        writer = PillowWriter(fps=a.fps)
    else:
        import imageio_ffmpeg
        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
        writer = FFMpegWriter(fps=a.fps, bitrate=2500)
    plt.style.use("dark_background")
    fig = plt.figure(figsize=(14, 8), layout="constrained")
    with writer.saving(fig, a.out, dpi=100):
        for t, stack, load, mode in scenario(a.frames):
            d = engine.frame(stack, load, ply=0, net=net)
            ply = int(np.argmax(d["fi_ply"]))
            d = engine.frame(stack, load, ply=ply, face="top" if ply >= len(stack) else "bottom",
                             net=net)
            draw(fig, d, t, mode)
            writer.grab_frame()
            if t % 60 == 0:
                print(f"frame {t}/{a.frames}", flush=True)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
