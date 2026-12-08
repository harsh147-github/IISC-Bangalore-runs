"""Independent Kirchhoff FE: conforming bicubic Hermite (BFS, 16 DOF), full D.

A structured BFS mesh is the Kronecker product of two 1D cubic-Hermite spaces
(idea taken from the earlier isotropic code 03_new_fem_kirchhoff_plate;
rewritten here with D16/D26, a load vector, physical sizes and Gauss rules).

Simple support: w = 0 AND the tangential slope = 0 at every edge node, so that w
vanishes along the whole edge and not only at the nodes.
"""
from functools import lru_cache

import numpy as np
import scipy.sparse as sps
from numpy.polynomial import legendre as L
from scipy.sparse.linalg import eigsh, splu

from .config import CFG


def _one_d(ne, length, ncell):
    """Global 1D matrices G[i, j] = int N^(i) N^(j)^T and the cell-load matrix."""
    h = length / ne
    s, w = L.leggauss(5)
    u = (s + 1) / 2
    w = w * h / 2
    N0 = np.array([1 - 3 * u**2 + 2 * u**3, h * (u - 2 * u**2 + u**3),
                   3 * u**2 - 2 * u**3, h * (-u**2 + u**3)])
    N1 = np.array([-6 * u + 6 * u**2, h * (1 - 4 * u + 3 * u**2),
                   6 * u - 6 * u**2, h * (-2 * u + 3 * u**2)]) / h
    N2 = np.array([-6 + 12 * u, h * (-4 + 6 * u),
                   6 - 12 * u, h * (-2 + 6 * u)]) / h**2
    Ns = [N0, N1, N2]
    nd = 2 * (ne + 1)
    idx = np.arange(4)[None, :] + 2 * np.arange(ne)[:, None]
    rows = np.repeat(idx, 4, axis=1).ravel()
    cols = np.tile(idx, (1, 4)).ravel()
    G = {}
    for i in range(3):
        for j in range(3):
            m = (Ns[i] * w) @ Ns[j].T
            G[i, j] = sps.csr_matrix((np.tile(m.ravel(), ne), (rows, cols)), shape=(nd, nd))
    assert ne % ncell == 0, "elements must nest inside load cells"
    F = np.zeros((nd, ncell))
    for e in range(ne):
        F[idx[e], e // (ne // ncell)] += N0 @ w
    return G, F, nd


class PlateFE:
    def __init__(self, nx=64, ny=32):
        self.nx, self.ny = nx, ny
        a, b = CFG["plate"]["a"], CFG["plate"]["b"]
        X, self.Fx, self.ndx = _one_d(nx, a, CFG["grid"]["sensor_x"])
        Y, self.Fy, self.ndy = _one_d(ny, b, CFG["grid"]["sensor_y"])
        ops = [(-1, 2, 0), (-1, 0, 2), (-2, 1, 1)]
        self.Kpq = [[p[0] * q[0] * sps.kron(X[p[1], q[1]], Y[p[2], q[2]], format="csr")
                     for q in ops] for p in ops]
        self.M0 = sps.kron(X[0, 0], Y[0, 0], format="csr")
        removed = set()
        for i in (0, nx):                          # edges x = const
            for j in range(ny + 1):
                removed.add(2 * i * self.ndy + 2 * j)           # w
                removed.add(2 * i * self.ndy + 2 * j + 1)       # w_y
        for j in (0, ny):                          # edges y = const
            for i in range(nx + 1):
                removed.add(2 * i * self.ndy + 2 * j)           # w
                removed.add((2 * i + 1) * self.ndy + 2 * j)     # w_x
        self.keep = np.setdiff1d(np.arange(self.ndx * self.ndy), list(removed))
        n_el_load = np.kron(self.Fx, self.Fy)
        self.F = sps.csr_matrix(n_el_load)

    def K(self, D):
        K = sum(D[p, q] * self.Kpq[p][q] for p in range(3) for q in range(3))
        return K[self.keep][:, self.keep].tocsc()

    def solve(self, D, q, K=None):
        """Deflection at the output grid nodes (x-major), for q (512, [nloads])."""
        K = self.K(D) if K is None else K
        q2 = q.reshape(len(q), -1)
        f = np.asarray(self.F @ q2)
        c = np.zeros_like(f)
        c[self.keep] = splu(K).solve(f[self.keep])
        gx, gy = CFG["grid"]["out_x"] - 1, CFG["grid"]["out_y"] - 1
        w = c.reshape(self.ndx, self.ndy, -1)[::2 * self.nx // gx, ::2 * self.ny // gy]
        w = w.reshape(-1, q2.shape[1])
        return w[:, 0] if q.ndim == 1 else w

    def f1(self, D, h, K=None):
        K = self.K(D) if K is None else K
        M = (CFG["material"]["rho"] * h * self.M0)[self.keep][:, self.keep].tocsc()
        lam = eigsh(K, k=1, M=M, sigma=0, which="LM")[0][0]
        return float(np.sqrt(lam) / (2 * np.pi))


@lru_cache(maxsize=4)
def get(nx=64, ny=32):
    return PlateFE(nx, ny)
