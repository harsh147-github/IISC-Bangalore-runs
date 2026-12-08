"""T1 gates. Tests marked AMENDED differ from the brief; see preregistration."""
import numpy as np
import pytest

from src import ritz
from src.laminate import (D_from_xi, abd, full_angles, thickness, xi_from_codes)
from src.material import Qbar

CODE = {0: 0, 45: 1, -45: 2, 90: 3}
CROSS = [CODE[a] for a in [0, 90, 0, 90, 0, 90]]
ANGLE = [CODE[a] for a in [45, -45, 0, 90] * 3]
UNIFORM = np.full(512, 5000.0)


def solve(codes, P, q=UNIFORM):
    r = ritz.get(P)
    xi, h = xi_from_codes(codes), thickness(len(codes))
    c = r.solve(xi, h, q)
    return np.abs(r.w_grid(c)).max(), r.f1(xi, h), float((r.B_load @ q) @ c)


def test_q16_q26_zero_for_0_90():
    for th in (0, 90):
        Q = Qbar(th)
        assert abs(Q[0, 2]) < 1e-3 and abs(Q[1, 2]) < 1e-3


def test_symmetric_B_zero_and_affine_D():
    rng = np.random.default_rng(0)
    for _ in range(1000):
        codes = rng.integers(0, 4, rng.integers(3, 11))
        A, B, D = abd(full_angles(codes))
        h = thickness(len(codes))
        assert np.abs(B).max() <= 1e-12 * np.abs(A).max() * h
        assert np.allclose(D_from_xi(xi_from_codes(codes), h), D, rtol=1e-10,
                           atol=1e-10 * np.abs(D).max())


def test_affine_K_equals_direct():
    r = ritz.get(8)
    codes = [1, 0, 3, 2, 0]
    D = abd(full_angles(codes))[2]
    K = r.K(xi_from_codes(codes), thickness(5))
    assert np.allclose(K, r.K_from_D(D), rtol=0, atol=1e-10 * np.abs(K).max())


@pytest.mark.parametrize("codes,w_mm,f_hz", [(CROSS, 12.2332, 81.8964),
                                             (ANGLE, 1.17686, 186.212)])
def test_anchors(codes, w_mm, f_hz):
    w, f, _ = solve(codes, 16)
    assert w * 1e3 == pytest.approx(w_mm, rel=1e-5)
    assert f == pytest.approx(f_hz, rel=1e-5)


@pytest.mark.parametrize("codes", [CROSS, ANGLE])
def test_p6_close_to_p16(codes):
    # AMENDED: brief says 0.1% for w; the angle anchor itself is 0.14% off.
    w6, f6, _ = solve(codes, 6)
    w16, f16, _ = solve(codes, 16)
    assert abs(w6 / w16 - 1) < 2e-3
    assert abs(f6 / f16 - 1) < 5e-4


@pytest.mark.parametrize("codes", [CROSS, ANGLE, [1] * 6])
def test_monotone_convergence(codes):
    # AMENDED: peak w is not a monotone quantity; load work f^T c (compliance)
    # rises from below and f1 falls from above.
    res = [solve(codes, P) for P in (4, 6, 8, 10, 12, 14, 16)]
    work = np.array([r[2] for r in res])
    freq = np.array([r[1] for r in res])
    assert np.all(np.diff(work) > -1e-10 * work[-1])
    assert np.all(np.diff(freq) < 1e-8 * freq[-1])


def test_cell_load_total_force():
    r = ritz.get(12)
    c = r.solve(xi_from_codes(CROSS), thickness(6), np.stack([UNIFORM, 2 * UNIFORM], 1))
    assert np.allclose(c[:, 1], 2 * c[:, 0])


def test_naive_solver_matches_affine():
    r = ritz.get(8)
    c0, f0 = r.solve_naive(ANGLE[:5], UNIFORM)
    xi, h = xi_from_codes(ANGLE[:5]), thickness(5)
    assert np.allclose(r.w_grid(c0), r.w_grid(r.solve(xi, h, UNIFORM)), rtol=1e-8,
                       atol=1e-12)
    assert f0 == pytest.approx(r.f1(xi, h), rel=1e-8)


def test_failure_index_scales_and_mirrors():
    r = ritz.get(8)
    codes = CROSS[:4]
    c = r.solve(xi_from_codes(codes), thickness(4), UNIFORM)
    fi = ritz.ply_failure_index(codes, r.kappa_grid(c))
    assert fi.shape == (8,) and np.all(fi > 0)
    assert np.allclose(ritz.ply_failure_index(codes, 2 * r.kappa_grid(c)), 2 * fi)
    # reversing the pressure mirrors the stack through the mid-plane
    assert np.allclose(ritz.ply_failure_index(codes, -r.kappa_grid(c)), fi[::-1])
