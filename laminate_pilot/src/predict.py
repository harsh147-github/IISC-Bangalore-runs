"""Batched inference helpers shared by evaluation, design, timing and the viewer."""
import numpy as np
import torch

from . import models
from .config import CFG
from .material import Qbar, T_matrix


def device_of(model):
    return next(model.parameters()).device


def dtype_of(model):
    return next(model.parameters()).dtype


@torch.no_grad()
def fields(model, q, s, h, batch=512):
    """q (B, 512), s (B, 4), h (B,) numpy -> w (B, npts), kappa (B, 3, npts)."""
    dev, dt = device_of(model), dtype_of(model)
    W, K = [], []
    for i in range(0, len(q), batch):
        args = [torch.tensor(a[i:i + batch], dtype=dt, device=dev) for a in (q, s, h)]
        w, k = model(*args)
        W.append(w.cpu().numpy().astype(np.float64))
        K.append(k.cpu().numpy().astype(np.float64))
    return np.concatenate(W), np.concatenate(K)


@torch.no_grad()
def worst_deflection(model, s, h, Q, batch=1024):
    """max over loads Q (L, 512) and grid of |w| for every plate (s, h)."""
    dev, dt = device_of(model), dtype_of(model)
    Qt = torch.tensor(Q, dtype=dt, device=dev)
    L = len(Q)
    out = np.empty(len(s))
    if isinstance(model, models.RitzOperator):
        ft = Qt @ model.B_load.T @ model.Linv.T                  # (L, 144)
    else:
        T = model.trunk(model.pts)[0]
        scale_q = models.Q_REF
        if model.linear:
            Uq = model.U(Qt / scale_q)                           # (L, R)
    for i in range(0, len(s), batch):
        sb = torch.tensor(s[i:i + batch], dtype=dt, device=dev)
        hb = torch.tensor(h[i:i + batch], dtype=dt, device=dev)
        if isinstance(model, models.RitzOperator):
            N = model.correction(sb)                             # (B, 144, 144)
            y = ft + torch.einsum("lj,bij->bli", ft, N)
            c = y @ model.Linv
            hh = hb if model.h_factor else torch.full_like(hb, models.H_REF)
            c = c * (12 / hh**3)[:, None, None]
            w = c @ model.E_w.T                                  # (B, L, npts)
        else:
            if model.linear:
                b = model.V(model.g(sb)[:, None, :] * Uq[None])
                offset = 0.0
            else:
                x = torch.cat([(Qt / scale_q).expand(len(sb), L, -1),
                               sb[:, None, :].expand(-1, L, -1)], dim=2)
                b = model.branch(x)
                offset = model.b0
            hh = hb if model.h_factor else torch.full_like(hb, models.H_REF)
            w = (b @ T.T + offset) * (models.field_scale(hh) * scale_q)[:, None, None]
        out[i:i + batch] = w.abs().amax(dim=(1, 2)).cpu().numpy()
    return out


@torch.no_grad()
def frequency(head, s, h, batch=65536):
    dev = device_of(head)
    return np.concatenate([
        head(torch.tensor(s[i:i + batch], device=dev),
             torch.tensor(h[i:i + batch], device=dev)).cpu().numpy()
        for i in range(0, len(s), batch)])


def stress_maps(n):
    """T_k Qbar_k for the four angle codes, shape (4, 3, 3)."""
    return np.array([T_matrix(a) @ Qbar(a) for a in CFG["angles"]])


def peak_failure_index_torch(codes, kappa):
    """Largest ply maximum-stress index per sample.

    codes (B, n) long half-stacks of equal n (outer first);
    kappa (B, 3, npts) float64.  Same definition as ritz.ply_failure_index.
    """
    dev = kappa.device
    n = codes.shape[1]
    t = CFG["material"]["ply_t"]
    st = CFG["strength"]
    maps = torch.tensor(stress_maps(n), device=dev)
    s_unit = torch.einsum("bkij,bjp->bkip", maps[codes], kappa)   # (B, n, 3, npts)
    # faces of half ply k (0 = outer): |z| = (n - k) t and (n - k - 1) t
    k = torch.arange(n, device=dev, dtype=kappa.dtype)
    best = None
    for z in ((n - k) * t, (n - k - 1) * t):
        for sign in (1.0, -1.0):                                  # both halves
            s = s_unit * (sign * z)[None, :, None, None]
            s1, s2, tau = s[:, :, 0], s[:, :, 1], s[:, :, 2]
            fi = torch.maximum(
                torch.maximum(torch.where(s1 >= 0, s1 / st["Xt"], -s1 / st["Xc"]),
                              torch.where(s2 >= 0, s2 / st["Yt"], -s2 / st["Yc"])),
                tau.abs() / st["S"])
            peak = fi.amax(dim=(1, 2))
            best = peak if best is None else torch.maximum(best, peak)
    return best


def peak_failure_index(codes, n, kappa, batch=256):
    """codes (B, n_max) padded, n (B,), kappa (B, 3, npts) numpy."""
    out = np.empty(len(n))
    for nn_ in np.unique(n):
        idx = np.flatnonzero(n == nn_)
        for i in range(0, len(idx), batch):
            j = idx[i:i + batch]
            out[j] = peak_failure_index_torch(
                torch.tensor(codes[j, :nn_].astype(np.int64)),
                torch.tensor(kappa[j])).numpy()
    return out
