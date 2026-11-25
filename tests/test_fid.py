"""Kiểm thử khoảng cách Fréchet: đúng công thức, đối chiếu scipy, và các tính chất cơ bản."""
import numpy as np
import scipy.linalg
import torch

from src.eval.fid import fd_to_real, frechet_distance, stats


def _rand_cov(d, rng):
    a = rng.randn(d, d)
    return a @ a.T / d + 0.1 * np.eye(d)


def test_matches_scipy_sqrtm():
    rng = np.random.RandomState(0)
    for d in (3, 10, 40):
        s1, s2, m1, m2 = _rand_cov(d, rng), _rand_cov(d, rng), rng.randn(d), rng.randn(d)
        covmean = scipy.linalg.sqrtm(s1 @ s2).real
        ref = float((m1 - m2) @ (m1 - m2) + np.trace(s1) + np.trace(s2) - 2 * np.trace(covmean))
        assert abs(frechet_distance(m1, s1, m2, s2) - ref) < 1e-6 * max(1, abs(ref))


def test_zero_for_identical_and_pure_mean_shift():
    rng = np.random.RandomState(1)
    s, m = _rand_cov(6, rng), rng.randn(6)
    assert abs(frechet_distance(m, s, m, s)) < 1e-8
    shift = np.array([3.0, 0, 0, 0, 0, 0])
    assert abs(frechet_distance(m + shift, s, m, s) - 9.0) < 1e-8          # cùng hiệp phương sai: FD = ||dm||^2


def test_symmetric_and_nonnegative():
    rng = np.random.RandomState(2)
    s1, s2, m1, m2 = _rand_cov(8, rng), _rand_cov(8, rng), rng.randn(8), rng.randn(8)
    a, b = frechet_distance(m1, s1, m2, s2), frechet_distance(m2, s2, m1, s1)
    assert abs(a - b) < 1e-8 and a >= 0


def test_sanity_halves_closer_than_noise():
    """Kiểm tra kiểu 'sanity' của kế hoạch (C4): hai nửa của cùng tập gần nhau hơn tập thật và nhiễu."""
    g = torch.Generator().manual_seed(0)
    real = torch.randn(4000, 16, generator=g) @ torch.randn(16, 16, generator=g)
    noise = torch.randn(2000, 16, generator=g) * 5
    st = stats(real[:2000])
    assert fd_to_real(real[2000:], st) < 0.05 * fd_to_real(noise, st)
