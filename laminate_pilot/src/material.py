"""Ply stiffness: Q, Qbar, invariants, maximum-stress index (theory 3.1-3.2, 3.6)."""
import numpy as np

from .config import CFG


def Q_matrix(mat=None):
    m = mat or CFG["material"]
    nu21 = m["nu12"] * m["E2"] / m["E1"]
    d = 1.0 - m["nu12"] * nu21
    return np.array([[m["E1"] / d, m["nu12"] * m["E2"] / d, 0.0],
                     [m["nu12"] * m["E2"] / d, m["E2"] / d, 0.0],
                     [0.0, 0.0, m["G12"]]])


def T_matrix(theta_deg):
    """Stress rotation from plate axes to ply axes."""
    th = np.radians(theta_deg)
    m, n = np.cos(th), np.sin(th)
    return np.array([[m * m, n * n, 2 * m * n],
                     [n * n, m * m, -2 * m * n],
                     [-m * n, m * n, m * m - n * n]])


def Qbar(theta_deg, mat=None):
    T = T_matrix(theta_deg)
    R = np.diag([1.0, 1.0, 2.0])
    return np.linalg.solve(T, Q_matrix(mat) @ R @ T @ np.linalg.inv(R))


def invariants(mat=None):
    Q = Q_matrix(mat)
    Q11, Q22, Q12, Q66 = Q[0, 0], Q[1, 1], Q[0, 1], Q[2, 2]
    return np.array([
        (3 * Q11 + 3 * Q22 + 2 * Q12 + 4 * Q66) / 8,
        (Q11 - Q22) / 2,
        (Q11 + Q22 - 2 * Q12 - 4 * Q66) / 8,
        (Q11 + Q22 + 6 * Q12 - 4 * Q66) / 8,
        (Q11 + Q22 - 2 * Q12 + 4 * Q66) / 8,
    ])


def failure_index(s12, strength=None):
    """Maximum-stress index; s12 has the components (s1, s2, t12) on axis 0."""
    st = strength or CFG["strength"]
    s1, s2, t = s12
    f1 = np.where(s1 >= 0, s1 / st["Xt"], -s1 / st["Xc"])
    f2 = np.where(s2 >= 0, s2 / st["Yt"], -s2 / st["Yc"])
    return np.maximum(np.maximum(f1, f2), np.abs(t) / st["S"])
