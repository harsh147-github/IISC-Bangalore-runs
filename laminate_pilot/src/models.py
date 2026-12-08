"""T6: V0-V3 operators and the frequency head (theory 6).

Common call:  model(q, s, h) -> (w, kappa)
    q (B, 512) Pa;  s (B, 4) = [xi1, xi2, xi3, n/10];  h (B,) m
    w (B, npts);    kappa (B, 3, npts) on the grid given to set_grid (default 33x17)
"""
import numpy as np
import torch
from torch import nn

from . import ritz
from .config import CFG
from .material import invariants

A, B = CFG["plate"]["a"], CFG["plate"]["b"]
Q_REF = CFG["loads"]["q_ref"]
H_REF = 12 * CFG["material"]["ply_t"]
U1 = float(invariants()[0])
MC = CFG["model"]


def mlp(n_in, n_out, width=None, depth=None):
    width, depth = width or MC["width"], depth or MC["depth"]
    layers, d = [], n_in
    for _ in range(depth):
        layers += [nn.Linear(d, width), nn.Tanh()]
        d = width
    layers.append(nn.Linear(d, n_out))
    return nn.Sequential(*layers)


def grid_points(nx=None, ny=None):
    """Output grid in [-1, 1]^2, x-major (same order as ritz E_w)."""
    gx = np.linspace(-1, 1, nx or CFG["grid"]["out_x"])
    gy = np.linspace(-1, 1, ny or CFG["grid"]["out_y"])
    return gx, gy


class Trunk(nn.Module):
    """MLP on (xi, eta) times B = (1 - xi^2)(1 - eta^2), with exact x, y
    second derivatives propagated forward through the layers."""

    def __init__(self, p):
        super().__init__()
        self.net = mlp(2, p)

    def forward(self, pts):
        h = pts
        hx = torch.zeros_like(pts)
        hx[:, 0] = 1
        hy = torch.zeros_like(pts)
        hy[:, 1] = 1
        hxx = hyy = hxy = torch.zeros_like(pts)
        for layer in self.net:
            if isinstance(layer, nn.Linear):
                W = layer.weight
                h = layer(h)
                hx, hy = hx @ W.T, hy @ W.T
                hxx, hyy, hxy = hxx @ W.T, hyy @ W.T, hxy @ W.T
            else:                                    # tanh
                a = torch.tanh(h)
                d1 = 1 - a * a
                d2 = -2 * a * d1
                hxx = d2 * hx * hx + d1 * hxx
                hyy = d2 * hy * hy + d1 * hyy
                hxy = d2 * hx * hy + d1 * hxy
                hx, hy, h = d1 * hx, d1 * hy, a
        x, y = pts[:, :1], pts[:, 1:]
        bx, by = 1 - x * x, 1 - y * y
        T = bx * by * h
        Txx = by * (-2 * h - 4 * x * hx + bx * hxx)
        Tyy = bx * (-2 * h - 4 * y * hy + by * hyy)
        Txy = 4 * x * y * h - 2 * x * by * hy - 2 * y * bx * hx + bx * by * hxy
        sx, sy = 2 / A, 2 / B                        # d/dx = sx d/dxi
        return T, Txx * sx * sx, Tyy * sy * sy, Txy * sx * sy


def field_scale(h):
    """a^4 / D_ref(h) with D_ref = U1 h^3 / 12 (metres per pascal)."""
    return A**4 / (U1 * h**3 / 12)


class DeepONet(nn.Module):
    """V0 (linear=False) and V1 (linear=True)."""

    def __init__(self, linear, h_factor=True):
        super().__init__()
        p, R = MC["p"], MC["R"]
        self.linear, self.h_factor = linear, h_factor
        self.trunk = Trunk(p)
        if linear:
            self.U = nn.Linear(512, R, bias=False)
            self.V = nn.Linear(R, p, bias=False)
            self.g = mlp(4, R)
            nn.init.normal_(self.U.weight, std=1 / np.sqrt(512))
        else:
            self.branch = mlp(512 + 4, p)
            self.b0 = nn.Parameter(torch.zeros(1))
        self.set_grid(*grid_points())

    def set_grid(self, gx, gy):
        pts = np.array([(x, y) for x in gx for y in gy])
        ref = next(self.parameters())
        self.register_buffer("pts", torch.tensor(pts, dtype=ref.dtype, device=ref.device),
                             persistent=False)

    def coefficients(self, q, s):
        if self.linear:
            return self.V(self.g(s) * self.U(q / Q_REF))
        return self.branch(torch.cat([q / Q_REF, s], dim=1))

    def forward(self, q, s, h):
        b = self.coefficients(q, s)
        T, Txx, Tyy, Txy = self.trunk(self.pts)
        scale = field_scale(h if self.h_factor else torch.full_like(h, H_REF)) * Q_REF
        scale = scale[:, None]
        w = b @ T.T
        if not self.linear:
            w = w + self.b0
        kappa = torch.stack([-(b @ Txx.T), -(b @ Tyy.T), -2 * (b @ Txy.T)], dim=1)
        return w * scale, kappa * scale[:, None]


class RitzOperator(nn.Module):
    """V2 / V3:  c = (12/h^3) Ghat(s) B_load q  on the fixed Ritz trunk, float64.

    Ghat = L^-T (I + N(s)) L^-1 with L the Cholesky factor of the constant matrix
    K0. N = 0 gives the K0 compliance; the MLP learns only the departure from it.
    """

    def __init__(self, h_factor=True):
        super().__init__()
        r = ritz.get(CFG["ritz"]["P_ref"])
        self.n = r.ndof
        self.h_factor = h_factor
        self.net = mlp(4, self.n * self.n).double()
        with torch.no_grad():
            self.net[-1].weight *= 0.01
            self.net[-1].bias.zero_()
        L = np.linalg.cholesky(r.Kaff[0])
        self.register_buffer("Linv", torch.tensor(np.linalg.inv(L)), persistent=False)
        self.register_buffer("L", torch.tensor(L), persistent=False)
        self.register_buffer("B_load", torch.tensor(r.B_load), persistent=False)
        self.register_buffer("Kaff", torch.tensor(r.Kaff), persistent=False)
        self.set_grid(*grid_points())

    def set_grid(self, gx, gy):
        r = ritz.get(CFG["ritz"]["P_ref"])
        E_w, E_k = r.eval_matrices(np.asarray(gx), np.asarray(gy))
        dev = self.L.device
        self.register_buffer("E_w", torch.tensor(E_w, device=dev), persistent=False)
        self.register_buffer("E_k", torch.tensor(E_k, device=dev), persistent=False)

    def correction(self, s):
        return self.net(s).view(-1, self.n, self.n)

    def coefficients(self, q, s, h, group=1, N=None):
        """With group > 1, consecutive blocks of `group` rows share one stack and
        the matrix is built once per block."""
        q, s, h = q.double(), s.double(), h.double()
        f = q @ self.B_load.T
        ft = f @ self.Linv.T
        N = self.correction(s[::group]) if N is None else N
        ftg = ft.view(-1, group, self.n)
        y = ftg + ftg @ N.transpose(1, 2)
        c = y.reshape(-1, self.n) @ self.Linv
        hh = h if self.h_factor else torch.full_like(h, H_REF)
        return c * (12 / hh**3)[:, None]

    def fields(self, c):
        return c @ self.E_w.T, torch.stack([c @ self.E_k[i].T for i in range(3)], dim=1)

    def forward(self, q, s, h, group=1):
        return self.fields(self.coefficients(q, s, h, group))

    def stiffness(self, s, h):
        x = torch.cat([torch.ones_like(s[:, :1]), s[:, :3]], dim=1).double()
        return torch.einsum("bi,ijk->bjk", x, self.Kaff) * (h.double() ** 3 / 12)[:, None, None]

    def energy(self, q, s, h, compliance, group=1):
        """Potential energy divided by |f^T K^-1 f|; its minimum is -0.5."""
        c = self.coefficients(q, s, h, group)
        f = q.double() @ self.B_load.T
        K = self.stiffness(s[::group], h[::group])
        cg = c.view(-1, group, self.n)
        Kc = (cg @ K).reshape(-1, self.n)
        return (0.5 * (c * Kc).sum(1) - (f * c).sum(1)) / compliance.abs()


class FrequencyHead(nn.Module):
    """f1 = h * g(xi)."""

    def __init__(self):
        super().__init__()
        self.net = mlp(4, 1).double()
        self.register_buffer("f_over_h", torch.tensor(1.0, dtype=torch.float64))

    def forward(self, s, h):
        return h.double() * self.f_over_h * (1 + self.net(s.double())[:, 0])


def build(variant):
    if variant == "V0":
        return DeepONet(linear=False)
    if variant == "V1":
        return DeepONet(linear=True)
    if variant in ("V2", "V3"):
        return RitzOperator()
    if variant == "V2noh":
        return RitzOperator(h_factor=False)
    if variant == "FREQ":
        return FrequencyHead()
    raise ValueError(variant)


def inputs(xi, n):
    return np.column_stack([xi, np.asarray(n) / 10.0])
