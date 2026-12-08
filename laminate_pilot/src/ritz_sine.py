"""Independent sine-series Ritz: w = sum c_mn sin(m pi x/a) sin(n pi y/b)."""
from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre as L
from scipy.linalg import cho_factor, cho_solve, eigh

from .config import CFG


class SineRitz:
    def __init__(self, N=20):
        self.N = N
        a, b = CFG["plate"]["a"], CFG["plate"]["b"]
        s, w = L.leggauss(2 * N + 24)

        def one(length, ncell):
            x = (s + 1) / 2 * length
            wx = w * length / 2
            k = np.arange(1, N + 1) * np.pi / length
            kx = np.outer(k, x)
            V = [np.sin(kx), k[:, None] * np.cos(kx), -(k**2)[:, None] * np.sin(kx)]
            G = {(i, j): (V[i] * wx) @ V[j].T for i in range(3) for j in range(3)}
            edges = np.linspace(0, length, ncell + 1)
            C = np.cos(np.outer(k, edges))
            F = (C[:, :-1] - C[:, 1:]) / k[:, None]            # exact cell integrals
            return G, F, k

        X, Fx, self.kx = one(a, CFG["grid"]["sensor_x"])
        Y, Fy, self.ky = one(b, CFG["grid"]["sensor_y"])
        ops = [(-1, 2, 0), (-1, 0, 2), (-2, 1, 1)]
        self.Kpq = np.array([[p[0] * q[0] * np.kron(X[p[1], q[1]], Y[p[2], q[2]])
                              for q in ops] for p in ops])
        self.M = np.kron(X[0, 0], Y[0, 0])
        self.F = np.kron(Fx, Fy)
        gx = np.linspace(0, a, CFG["grid"]["out_x"])
        gy = np.linspace(0, b, CFG["grid"]["out_y"])
        self.E = np.kron(np.sin(np.outer(self.kx, gx)), np.sin(np.outer(self.ky, gy))).T

    def K(self, D):
        return np.einsum("pq,pqij->ij", D, self.Kpq)

    def solve(self, D, q, K=None):
        K = self.K(D) if K is None else K
        return self.E @ cho_solve(cho_factor(K), self.F @ q)

    def f1(self, D, h, K=None):
        K = self.K(D) if K is None else K
        lam = eigh(K, CFG["material"]["rho"] * h * self.M, eigvals_only=True,
                   subset_by_index=[0, 0])
        return float(np.sqrt(lam[0]) / (2 * np.pi))


@lru_cache(maxsize=4)
def get(N=20):
    return SineRitz(N)
