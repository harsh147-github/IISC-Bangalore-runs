"""Legendre-Ritz Kirchhoff plate, SSSS (theory 3.5-3.6, 7.1).

Basis phi_i(s) = (1 - s^2) P_{i-1}(s). Coefficient index = i*P + j (i: x).
A load is a vector of 32x16 cell values (index ix*16 + iy), piecewise constant
on its cell and integrated exactly.
"""
from functools import lru_cache

import numpy as np
from numpy.polynomial import legendre as L
from scipy.linalg import cho_factor, cho_solve, eigh

from .config import CFG
from .laminate import D_from_xi, full_angles, ply_interfaces
from .material import Qbar, T_matrix, failure_index, invariants


def basis1d(P, s):
    """Values, first and second derivatives wrt s: array (3, P, len(s))."""
    out = np.zeros((3, P, len(s)))
    for i in range(P):
        c = np.zeros(i + 1)
        c[i] = 1.0
        cc = L.legmul(c, [2 / 3, 0, -2 / 3])      # 1 - s^2 in Legendre form
        for k in range(3):
            out[k, i] = L.legval(s, L.legder(cc, k) if k else cc)
    return out


def _phys(P, s, length):
    v = basis1d(P, s)
    v[1] *= 2 / length
    v[2] *= (2 / length) ** 2
    return v


class Ritz:
    def __init__(self, P):
        self.P = P
        self.ndof = P * P
        self.a, self.b = CFG["plate"]["a"], CFG["plate"]["b"]
        self.rho = CFG["material"]["rho"]
        s, w = L.leggauss(P + 8)
        X, Y = _phys(P, s, self.a), _phys(P, s, self.b)
        wx, wy = w * self.a / 2, w * self.b / 2

        def gx(i, j):
            return (X[i] * wx) @ X[j].T

        def gy(i, j):
            return (Y[i] * wy) @ Y[j].T

        # B_p = factor * d^dx phi_i * d^dy phi_j
        ops = [(-1, 2, 0), (-1, 0, 2), (-2, 1, 1)]
        self.Kpq = np.array([[p[0] * q[0] * np.kron(gx(p[1], q[1]), gy(p[2], q[2]))
                              for q in ops] for p in ops])
        self.M = np.kron(gx(0, 0), gy(0, 0))
        self.B_load = self._load_matrix()
        # affine decomposition K = h^3/12 (K0 + xi1 K1 + xi2 K2 + xi3 K3)
        U1, U2, U3, U4, U5 = invariants()
        mats = [
            np.array([[U1, U4, 0], [U4, U1, 0], [0, 0, U5]]),
            np.array([[U2, 0, 0], [0, -U2, 0], [0, 0, 0]]),
            np.array([[0, 0, U2 / 2], [0, 0, U2 / 2], [U2 / 2, U2 / 2, 0]]),
            np.array([[U3, -U3, 0], [-U3, U3, 0], [0, 0, -U3]]),
        ]
        self.Kaff = np.array([self.K_from_D(m) for m in mats])
        gxo = np.linspace(-1, 1, CFG["grid"]["out_x"])
        gyo = np.linspace(-1, 1, CFG["grid"]["out_y"])
        self.E_w, self.E_k = self.eval_matrices(gxo, gyo)

    def _load_matrix(self):
        s, w = L.leggauss(self.P + 4)

        def one(n, length):
            h = length / n
            out = np.zeros((self.P, n))
            for c in range(n):
                x = c * h + (s + 1) / 2 * h
                out[:, c] = basis1d(self.P, 2 * x / length - 1)[0] @ (w * h / 2)
            return out

        return np.kron(one(CFG["grid"]["sensor_x"], self.a),
                       one(CFG["grid"]["sensor_y"], self.b))

    def eval_matrices(self, sx, sy):
        """Deflection (npts, ndof) and curvature (3, npts, ndof) operators on a
        tensor grid given in [-1, 1] coordinates; points ordered x-major."""
        X, Y = _phys(self.P, sx, self.a), _phys(self.P, sy, self.b)
        E_w = np.kron(X[0], Y[0]).T
        E_k = np.stack([-np.kron(X[2], Y[0]).T,
                        -np.kron(X[0], Y[2]).T,
                        -2 * np.kron(X[1], Y[1]).T])
        return E_w, E_k

    def K_from_D(self, D):
        return np.einsum("pq,pqij->ij", D, self.Kpq)

    def K(self, xi, h):
        """Affine assembly (the R1 route)."""
        x = np.array([1.0, xi[0], xi[1], xi[2]])
        return h**3 / 12 * np.tensordot(x, self.Kaff, axes=1)

    def solve(self, xi, h, q):
        """Coefficients for loads q of shape (512,) or (512, nloads)."""
        return cho_solve(cho_factor(self.K(xi, h)), self.B_load @ q)

    def f1(self, xi, h, K=None):
        K = self.K(xi, h) if K is None else K
        lam = eigh(K, self.rho * h * self.M, eigvals_only=True, subset_by_index=[0, 0])
        return float(np.sqrt(lam[0]) / (2 * np.pi))

    def solve_naive(self, codes, q):
        """R0: rebuild D from the plies and the integrals on every call."""
        from .laminate import abd
        fresh = Ritz(self.P)
        D = abd(full_angles(codes))[2]
        K = fresh.K_from_D(D)
        h = len(codes) * 2 * CFG["material"]["ply_t"]
        c = cho_solve(cho_factor(K), fresh.B_load @ q)
        return c, fresh.f1(None, h, K=K)

    def w_grid(self, c):
        return self.E_w @ c

    def kappa_grid(self, c):
        return self.E_k @ c


@lru_cache(maxsize=8)
def get(P):
    return Ritz(P)


@lru_cache(maxsize=None)
def stress_operators(n):
    """For half-stacks of n plies: the ply-face heights of the full stack."""
    z = ply_interfaces(2 * n)
    return np.stack([z[:-1], z[1:]], axis=1)       # (2n, 2): bottom, top


def ply_failure_index(codes, kappa):
    """Peak maximum-stress index of every ply (bottom to top), over the grid and
    both faces. kappa has shape (3, npts) or (3, npts, nloads)."""
    angles = full_angles(codes)
    z = stress_operators(len(codes))
    ops = {}
    out = []
    for k, th in enumerate(angles):
        if th not in ops:
            ops[th] = T_matrix(th) @ Qbar(th)
        s_unit = np.tensordot(ops[th], kappa, axes=1)        # per unit z
        fi = np.maximum(failure_index(s_unit * z[k, 0]), failure_index(s_unit * z[k, 1]))
        out.append(fi.max(axis=0))
    return np.array(out)


__all__ = ["Ritz", "get", "basis1d", "ply_failure_index", "D_from_xi"]
