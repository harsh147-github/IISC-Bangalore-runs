"""Exact Navier series for cross-ply SSSS plates (D16 = D26 = 0).

Independent of ritz.py: takes D from the direct ply sums.
"""
import numpy as np

from .config import CFG


def _modal_stiffness(D, m, n, a, b):
    al, be = m * np.pi / a, n * np.pi / b
    return D[0, 0] * al**4 + 2 * (D[0, 1] + 2 * D[2, 2]) * al**2 * be**2 + D[1, 1] * be**4


def deflection_uniform(D, q0, x, y, terms=399):
    """w on the tensor grid x * y for a uniform pressure q0."""
    a, b = CFG["plate"]["a"], CFG["plate"]["b"]
    m = np.arange(1, terms + 1, 2)[:, None]
    n = np.arange(1, terms + 1, 2)[None, :]
    amp = 16 * q0 / (np.pi**2 * m * n) / _modal_stiffness(D, m, n, a, b)
    sx = np.sin(np.outer(x, m.ravel()) * np.pi / a)
    sy = np.sin(np.outer(y, n.ravel()) * np.pi / b)
    return sx @ amp @ sy.T


def f1(D, h):
    a, b = CFG["plate"]["a"], CFG["plate"]["b"]
    m = np.arange(1, 8)[:, None]
    n = np.arange(1, 8)[None, :]
    lam = _modal_stiffness(D, m, n, a, b).min() / (CFG["material"]["rho"] * h)
    return float(np.sqrt(lam) / (2 * np.pi))
