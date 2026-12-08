"""Load families on the 32x16 cell grid (theory 5.3-5.4). Units: Pa, m.

Every generator returns an array (n, 512), index ix*16 + iy. Gaussian, cosine and
ramp fields are sampled at cell centres; a strip takes the covered area fraction
of each cell (it is narrower than a cell).
"""
import numpy as np

from .config import CFG

LC = CFG["loads"]
A, B = CFG["plate"]["a"], CFG["plate"]["b"]
NX, NY = CFG["grid"]["sensor_x"], CFG["grid"]["sensor_y"]
X, Y = np.meshgrid((np.arange(NX) + 0.5) * A / NX, (np.arange(NY) + 0.5) * B / NY,
                   indexing="ij")
FAMILIES = ["H1", "H2", "H3", "H4", "H5", "H6"]


def gaussian(amp, x0, y0, sigma):
    return amp * np.exp(-((X - x0) ** 2 + (Y - y0) ** 2) / (2 * sigma**2))


def _amp(rng):
    return rng.uniform(*LC["amp"]) * rng.choice([-1.0, 1.0])


def _patches(rng, sigma_range):
    q = np.zeros_like(X)
    lo, hi = LC["n_patches"]
    for _ in range(rng.integers(lo, hi + 1)):
        q += gaussian(_amp(rng), rng.uniform(0, A), rng.uniform(0, B),
                      rng.uniform(*sigma_range))
    return q


def _cosine_field(rng):
    m = np.arange(LC["cosine_max_mode"] + 1)
    coef = rng.standard_normal((len(m), len(m)))
    coef[0, 0] = 0.0
    cx = np.cos(np.outer(m, X[:, 0]) * np.pi / A)
    cy = np.cos(np.outer(m, Y[0]) * np.pi / B)
    f = np.einsum("mn,mi,nj->ij", coef, cx, cy)
    return f / np.abs(f).max() * rng.uniform(*LC["amp"])


def training(rng):
    q = _patches(rng, LC["sigma"])
    if rng.random() < LC["cosine_prob"]:
        q = q + _cosine_field(rng)
    return q


def h1(rng):
    return LC["h1_scale"] * training(rng)


def h2(rng):
    return -training(rng)


def h3(rng):
    return _patches(rng, LC["h3_sigma"])


def strip(amp, x0, y0, angle, width, sub=16):
    """Cell-area fraction covered by the band |distance to the line| <= width/2."""
    dx, dy = A / NX, B / NY
    off = (np.arange(sub) + 0.5) / sub - 0.5
    px = X[:, :, None, None] + off[None, None, :, None] * dx
    py = Y[:, :, None, None] + off[None, None, None, :] * dy
    dist = -(px - x0) * np.sin(angle) + (py - y0) * np.cos(angle)
    return amp * (np.abs(dist) <= width / 2).mean(axis=(2, 3))


def h4(rng):
    return strip(_amp(rng), rng.uniform(0.2, 0.8) * A, rng.uniform(0.2, 0.8) * B,
                 rng.uniform(0, np.pi), LC["h4_width"])


def h5(rng):
    """Ramp from zero to the amplitude along a random plan direction."""
    th = rng.uniform(0, 2 * np.pi)
    s = X * np.cos(th) + Y * np.sin(th)
    corners = np.array([0, A * np.cos(th), B * np.sin(th),
                        A * np.cos(th) + B * np.sin(th)])
    return _amp(rng) * (s - corners.min()) / (corners.max() - corners.min())


def cosine_mode(amp, m, n):
    return amp * np.cos(m * np.pi * X / A) * np.cos(n * np.pi * Y / B)


def h6(rng):
    lo, hi = LC["h6_modes"]
    return cosine_mode(_amp(rng), rng.integers(lo, hi + 1), rng.integers(lo, hi + 1))


GENERATORS = {"train": training, "H1": h1, "H2": h2, "H3": h3, "H4": h4,
              "H5": h5, "H6": h6}


def sample(family, n, rng):
    g = GENERATORS[family]
    return np.array([g(rng).ravel() for _ in range(n)]).reshape(n, NX * NY)


def design_loads():
    """(q_named (3, 512), q_random (17, 512) unscaled, family of each random one)."""
    d = CFG["design"]
    named = [np.full(X.shape, d["named_loads"]["uniform"])]
    named += [gaussian(*p) for p in d["named_loads"]["patches"]]
    rng = np.random.default_rng(CFG["seeds"]["loads_design"])
    fam = [FAMILIES[i % len(FAMILIES)] for i in range(d["n_random"])]
    rand = np.array([GENERATORS[f](rng).ravel() for f in fam])
    return np.array([q.ravel() for q in named]), rand, fam


def design_set(lam=None):
    named, rand, _ = design_loads()
    lam = CFG["design"]["lambda_primary"] if lam is None else lam
    return np.vstack([named, lam * rand])
