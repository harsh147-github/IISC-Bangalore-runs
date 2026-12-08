"""Symmetric laminate: ABD, D, lamination parameters (theory 3.3-3.4).

A stack is a half-stack of angle codes (index into CFG['angles']), OUTER ply
first. With n half plies, xi * n^3 is an integer, so equal plates can be
identified exactly (no rounding).
"""
import numpy as np

from .config import CFG
from .material import Qbar, invariants

# cos2th, sin2th, cos4th for the codes 0, 45, -45, 90 (sin4th is always 0)
TRIG = np.array([[1, 0, 1], [0, 1, -1], [0, -1, -1], [-1, 0, 1]], dtype=np.int64)


def thickness(n):
    return 2 * np.asarray(n) * CFG["material"]["ply_t"]


def int_weights(n):
    """w_k * n^3 for half-stack position k (0 = outer ply)."""
    j = np.arange(n, 0, -1, dtype=np.int64)
    return j**3 - (j - 1) ** 3


def int_params(codes):
    """codes (..., n) -> integer lamination parameters (..., 3)."""
    codes = np.asarray(codes)
    w = int_weights(codes.shape[-1])
    return np.stack([TRIG[codes, i] @ w for i in range(3)], axis=-1)


def xi_from_codes(codes):
    """(xi1, xi2, xi3) of half-stacks of equal length."""
    n = np.asarray(codes).shape[-1]
    return int_params(codes) / n**3


def D_from_xi(xi, h, mat=None):
    U1, U2, U3, U4, U5 = invariants(mat)
    x1, x2, x3 = xi[:3]
    x4 = xi[3] if len(xi) > 3 else 0.0
    D11 = U1 + x1 * U2 + x3 * U3
    D22 = U1 - x1 * U2 + x3 * U3
    D12 = U4 - x3 * U3
    D66 = U5 - x3 * U3
    D16 = 0.5 * x2 * U2 + x4 * U3
    D26 = 0.5 * x2 * U2 - x4 * U3
    return h**3 / 12 * np.array([[D11, D12, D16], [D12, D22, D26], [D16, D26, D66]])


def full_angles(codes):
    """Bottom-to-top ply angles (degrees) of the symmetric stack."""
    half = [CFG["angles"][c] for c in codes]     # outer first
    return half + half[::-1]


def ply_interfaces(n_plies):
    t = CFG["material"]["ply_t"]
    return (np.arange(n_plies + 1) - n_plies / 2) * t


def abd(angles_deg, mat=None):
    """Direct through-thickness sums for plies listed bottom to top."""
    t = (mat or CFG["material"])["ply_t"]
    N = len(angles_deg)
    z = (np.arange(N + 1) - N / 2) * t
    A, B, D = np.zeros((3, 3)), np.zeros((3, 3)), np.zeros((3, 3))
    for k, th in enumerate(angles_deg):
        Qb = Qbar(th, mat)
        A += Qb * (z[k + 1] - z[k])
        B += Qb * (z[k + 1] ** 2 - z[k] ** 2) / 2
        D += Qb * (z[k + 1] ** 3 - z[k] ** 3) / 3
    return A, B, D
