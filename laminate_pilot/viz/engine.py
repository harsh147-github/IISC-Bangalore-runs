"""Computes everything one visualiser frame shows, with the pilot's own solver
and network code. Used by the web server and the video recorder.
"""
import sys
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from src import loads, models, ritz, stacks, truth                   # noqa: E402
from src.config import CFG, DATA                                     # noqa: E402
from src.laminate import D_from_xi, full_angles, thickness, xi_from_codes  # noqa: E402
from src.material import Qbar, T_matrix, failure_index               # noqa: E402
from src.train import load_model                                     # noqa: E402

FX, FY = 65, 33                                   # display grid
P = CFG["ritz"]["P_ref"]
QUANTITIES = ["failure index", "sigma_1 (fibre, MPa)", "sigma_2 (across, MPa)",
              "tau_12 (shear, MPa)"]


def limits():
    return CFG["design"]["frozen"] or CFG["design"]["provisional"]


@lru_cache(maxsize=1)
def fine_ops():
    return ritz.get(P).eval_matrices(np.linspace(-1, 1, FX), np.linspace(-1, 1, FY))


def make_load(spec):
    """spec: dict(kind=..., x0, y0, sigma, amp, seed, index) -> (512,) Pa."""
    kind = spec.get("kind", "patch")
    amp = float(spec.get("amp", 5000.0))
    if kind == "patch":
        return loads.gaussian(amp, float(spec.get("x0", 0.25)), float(spec.get("y0", 0.125)),
                              float(spec.get("sigma", 0.04))).ravel()
    if kind == "uniform":
        return np.full(512, amp)
    if kind == "design":
        return loads.design_set()[int(spec.get("index", 0)) % 20]
    rng = np.random.default_rng(int(spec.get("seed", 0)))
    return loads.GENERATORS[kind](rng).ravel()


class Network:
    """A checkpoint if one exists, otherwise an untrained network, and says so."""

    def __init__(self, runs=None, variant="V2"):
        torch.set_num_threads(2)
        self.variant, self.trained, self.source = variant, False, "untrained (random weights)"
        self.model, self.head = None, None
        roots = [Path(runs)] if runs else [ROOT / "runs", ROOT / "runs_demo"]
        for root in roots:
            found = sorted(root.glob(f"{variant}_*/best.pt"))
            if not found:
                continue
            run = found[0].parent
            self.model = load_model(run)
            self.trained = True
            demo = root.name != "runs"
            self.source = f"{root.name}/{run.name}" + (
                "  (DEMO model on a reduced data set - not a pilot result)" if demo else "")
            head = root / ("FREQ_" + run.name.split("_", 1)[1]) / "best.pt"
            if head.exists():
                self.head = load_model(head.parent)
            break
        if self.model is None:
            torch.manual_seed(0)
            self.model = models.build(variant).eval()
        self.mlp = getattr(self.model, "net", None) or getattr(self.model, "g", None) \
            or self.model.branch
        self.model.set_grid(np.linspace(-1, 1, FX), np.linspace(-1, 1, FY))

    @torch.no_grad()
    def run(self, q, s, h):
        dt = next(self.model.parameters()).dtype
        qt = torch.tensor(q[None], dtype=dt)
        st = torch.tensor(s[None], dtype=dt)
        ht = torch.tensor([h], dtype=dt)
        linears = [m for m in self.mlp if isinstance(m, torch.nn.Linear)]
        seen = []
        hook = self.mlp.register_forward_pre_hook(lambda mod, inp: seen.append(inp[0]))
        w, _ = self.model(qt, st, ht)
        hook.remove()
        # walk the same input through the layers, keeping every stage
        x = seen[0]
        acts = [x[0].numpy().copy()]
        for m in self.mlp:
            x = m(x)
            if isinstance(m, torch.nn.Tanh) or m is linears[-1]:
                acts.append(x[0].numpy().copy())
        edges = []
        for i, lin in enumerate(linears):
            contrib = lin.weight.numpy() * acts[i][None, :lin.weight.shape[1]]
            if contrib.shape[0] > 128:                      # huge output layer
                contrib = contrib[::contrib.shape[0] // 128][:128]
            flat = np.abs(contrib).ravel()
            top = np.argpartition(flat, -min(60, flat.size))[-60:]
            out_idx, in_idx = np.unravel_index(top, contrib.shape)
            scale = flat[top].max() or 1.0
            edges.append([[int(a), int(b), round(float(contrib[b, a] / scale), 3)]
                          for b, a in zip(out_idx, in_idx)])
        f1 = None
        if self.head is not None:
            f1 = float(self.head(torch.tensor(s[None]), torch.tensor([h], dtype=torch.float64))[0])
        return w[0].numpy().astype(float), acts, edges, f1


def thin(a, n):
    a = np.asarray(a)
    return a if len(a) <= n else a[np.linspace(0, len(a) - 1, n).astype(int)]


def block(mat, n=36):
    i = np.linspace(0, mat.shape[0] - 1, n).astype(int)
    return mat[np.ix_(i, i)]


def r4(a):
    return np.round(np.asarray(a, dtype=float), 5).tolist()


def frame(codes, load_spec, ply=0, face="top", quantity=0, net=None):
    codes = np.asarray(codes, dtype=int)
    n = len(codes)
    xi, h = xi_from_codes(codes), float(thickness(n))
    r = ritz.get(P)
    q = make_load(load_spec)
    K = r.K(xi, h)
    f = r.B_load @ q
    c = np.linalg.solve(K, f)
    E_w, E_k = fine_ops()
    w = E_w @ c
    kappa = E_k @ c
    angles = full_angles(codes)                              # bottom to top
    ply = int(np.clip(ply, 0, 2 * n - 1))
    z = (ply + (1 if face == "top" else 0) - n) * CFG["material"]["ply_t"]
    s12 = T_matrix(angles[ply]) @ Qbar(angles[ply]) @ kappa * z
    stress = failure_index(s12) if quantity == 0 else s12[quantity - 1] / 1e6
    fi_ply = ritz.ply_failure_index(codes, kappa)
    f1 = r.f1(xi, h, K=K)
    lim = limits()
    w_design = float(np.abs(r.E_w @ np.linalg.solve(K, r.B_load @ loads.design_set().T)).max())
    out = {
        "n": n, "angles": angles, "half": [CFG["angles"][i] for i in codes], "h_mm": h * 1e3,
        "xi": r4(xi), "D": r4(D_from_xi(xi, h)), "ply": ply, "face": face,
        "ply_angle": angles[ply], "z_mm": z * 1e3, "quantity": QUANTITIES[quantity],
        "grid": [FX, FY], "q": r4(q / 1000), "w": r4(w * 1e3), "stress": r4(stress),
        "fi_ply": r4(fi_ply), "f1": f1, "c": r4(c / (np.abs(c).max() or 1)),
        "K": r4(np.sign(block(K)) * np.log10(1 + np.abs(block(K)))),
        "f": r4(f / (np.abs(f).max() or 1)), "w_peak_mm": float(np.abs(w).max() * 1e3),
        "design": {"w_mm": w_design * 1e3, "w_lim_mm": lim["w_lim"] * 1e3, "f1": f1,
                   "f_min": lim["f_min"],
                   "feasible": bool(w_design <= lim["w_lim"] and f1 >= lim["f_min"]),
                   "frozen": CFG["design"]["frozen"] is not None},
    }
    if net is not None:
        s = models.inputs(xi[None], [n])[0]
        w_net, acts, edges, f1_net = net.run(q, s, h)
        err = float(np.linalg.norm(w_net - w) / (np.linalg.norm(w) or 1))
        layers = [r4(thin(a, 128) / (np.abs(a).max() or 1)) for a in acts]
        out["net"] = {"variant": net.variant, "trained": net.trained, "source": net.source,
                      "layers": layers, "sizes": [len(a) for a in acts], "edges": edges,
                      "w": r4(w_net * 1e3), "rel_err": err, "f1": f1_net}
    return out


def candidates(per_n=5, seed=3):
    """Stacks for the search animation: random ones per ply count, then the best
    plate of the exhaustive sweep when it is available."""
    rng = np.random.default_rng(seed)
    table = truth.load_truth() if (DATA / "truth.npz").exists() else None
    lim, out = limits(), []
    for n in range(CFG["n_min"], CFG["n_max"] + 1):
        out += [rng.integers(0, 4, n).tolist() for _ in range(per_n)]
        if table is None:
            continue
        t = table[f"n{n}"]
        m = truth.margin(truth.worst_w(t, CFG["design"]["lambda_primary"]), t[:, 2],
                         lim["w_lim"], lim["f_min"])
        out.append(stacks.unique_plates(n)[1][int(np.argmax(m))].tolist())
        if m.max() >= 0:
            break
    return out
