"""T6 gates. Linearity is checked in float64."""
import numpy as np
import pytest
import torch

from src import models, ritz, stacks
from src.laminate import thickness, xi_from_codes


def sample_inputs(n_batch=4):
    rng = np.random.default_rng(0)
    codes = rng.integers(0, 4, (n_batch, 6))
    xi = xi_from_codes(codes)
    s = torch.tensor(models.inputs(xi, [6] * n_batch))
    h = torch.full((n_batch,), float(thickness(6)), dtype=torch.float64)
    q = torch.tensor(rng.normal(0, 3000, (n_batch, 512)))
    return q, s, h, xi


@pytest.mark.parametrize("variant", ["V1", "V2", "V3"])
def test_scaling_sign_superposition(variant):
    torch.manual_seed(0)
    m = models.build(variant).double()
    if variant == "V1":
        m.set_grid(*models.grid_points())
    q, s, h, _ = sample_inputs()
    q2 = q.flip(0)
    with torch.no_grad():
        for out, o2, om, osum, other in zip(m(q, s, h), m(2 * q, s, h), m(-q, s, h),
                                            m(q + q2, s, h), m(q2, s, h)):
            scale = out.abs().max()
            assert (o2 - 2 * out).abs().max() <= 1e-10 * scale
            assert (om + out).abs().max() <= 1e-10 * scale
            assert (osum - out - other).abs().max() <= 1e-8 * scale


def test_v0_is_not_linear():
    torch.manual_seed(0)
    m = models.build("V0").double()
    m.set_grid(*models.grid_points())
    q, s, h, _ = sample_inputs()
    with torch.no_grad():
        w, w2 = m(q, s, h)[0], m(2 * q, s, h)[0]
    assert (w2 - 2 * w).abs().max() > 1e-6 * w.abs().max()


def test_v2_with_true_inverse_reproduces_reference():
    """Plumbing: plug the exact compliance into the V2 path."""
    m = models.build("V2")
    q, s, h, xi = sample_inputs()
    r = ritz.get(12)
    for i in range(len(q)):
        Kt = torch.tensor(r.K(xi[i], 1.0) * 12)             # h-independent part
        N = m.L.T @ torch.linalg.solve(Kt, m.L) - torch.eye(m.n, dtype=torch.float64)
        c = m.coefficients(q[i:i + 1], s[i:i + 1], h[i:i + 1], N=N[None])
        ref = r.solve(xi[i], float(h[i]), q[i].numpy())
        w, wr = r.E_w @ c[0].numpy(), r.E_w @ ref
        assert np.abs(w - wr).max() <= 1e-10 * np.abs(wr).max()


def test_energy_minimum_is_minus_half():
    m = models.build("V3")
    q, s, h, xi = sample_inputs(1)
    r = ritz.get(12)
    ref = r.solve(xi[0], float(h[0]), q[0].numpy())
    f = r.B_load @ q[0].numpy()
    K = m.stiffness(s, h)[0].numpy()
    assert np.allclose(K, r.K(xi[0], float(h[0])), rtol=1e-12, atol=1e-12 * np.abs(K).max())
    assert (0.5 * ref @ K @ ref - f @ ref) / (f @ ref) == pytest.approx(-0.5, rel=1e-9)


def test_grouped_equals_ungrouped():
    torch.manual_seed(0)
    m = models.build("V2")
    q, s, h, _ = sample_inputs(2)
    q = torch.cat([q, 2 * q])[[0, 2, 1, 3]]
    s, h = s.repeat_interleave(2, 0), h.repeat_interleave(2, 0)
    with torch.no_grad():
        assert torch.allclose(m.coefficients(q, s, h, group=2), m.coefficients(q, s, h))


def test_trunk_derivatives_match_autograd():
    torch.manual_seed(0)
    t = models.Trunk(5).double()
    pts = torch.rand(7, 2, dtype=torch.float64) * 2 - 1
    T, Txx, Tyy, Txy = t(pts)
    sx, sy = 2 / models.A, 2 / models.B
    for i in range(len(pts)):
        for k in range(5):
            H = torch.autograd.functional.hessian(lambda p: t(p[None])[0][0, k], pts[i])
            assert Txx[i, k].item() == pytest.approx(H[0, 0].item() * sx * sx, rel=1e-8, abs=1e-8)
            assert Tyy[i, k].item() == pytest.approx(H[1, 1].item() * sy * sy, rel=1e-8, abs=1e-8)
            assert Txy[i, k].item() == pytest.approx(H[0, 1].item() * sx * sy, rel=1e-8, abs=1e-8)


def test_hard_boundary():
    for v in ("V1", "V2"):
        m = models.build(v)
        q, s, h, _ = sample_inputs()
        with torch.no_grad():
            w = m(q.float(), s.float(), h.float())[0] if v == "V1" else m(q, s, h)[0]
        w = w.reshape(len(q), 33, 17)
        edge = torch.cat([w[:, 0], w[:, -1], w[:, :, 0], w[:, :, -1]], dim=1)
        assert edge.abs().max() <= 1e-6 * w.abs().max()


def test_input_encoding():
    n, i = stacks.make_splits()["A"][0]
    _, n_arr, xi, _ = stacks.plate_arrays([(n, i)])
    assert models.inputs(xi, n_arr).shape == (1, 4)
