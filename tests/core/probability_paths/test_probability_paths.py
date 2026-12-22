"""Tests for the concrete probability paths."""

import math

import pytest
import torch

from sckitflow.core.methods import IsotropicGaussianNoiseSamplerConfig
from sckitflow.core.probability_paths._base import BasePath
from sckitflow.core.probability_paths._probability_paths import EncDecPath, GaussianBridgePath, LinearPath, TrigPath

ALL = [LinearPath, TrigPath, EncDecPath]

_GAUSS = IsotropicGaussianNoiseSamplerConfig()
_R = math.sqrt(0.5)


def _path(cls, sigma: float = 1.0) -> BasePath:
    return cls(sigma, sampler_cfg=_GAUSS)


# alpha_t, beta_t and sigma_t at t = 0, 1/4, 1/2, 3/4, 1, for sigma = 2.
_COEFFS = {
    LinearPath: (
        [1.0, 0.75, 0.5, 0.25, 0.0],
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [0.0, math.sqrt(3) / 2, 1.0, math.sqrt(3) / 2, 0.0],
    ),
    TrigPath: (
        [1.0, math.cos(math.pi / 8), _R, math.sin(math.pi / 8), 0.0],
        [0.0, math.sin(math.pi / 8), _R, math.cos(math.pi / 8), 1.0],
        [0.0, math.sqrt(3) / 2, 1.0, math.sqrt(3) / 2, 0.0],
    ),
    EncDecPath: (
        [1.0, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5, 1.0],
        [0.0, 1.0, 2.0, 1.0, 0.0],
    ),
}


@pytest.mark.parametrize("cls", ALL)
def test_coefficients(cls) -> None:
    p = _path(cls, 2.0)
    t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    for fn, expected in zip((p.compute_alpha_t, p.compute_beta_t, p.compute_sigma_t), _COEFFS[cls], strict=True):
        torch.testing.assert_close(fn(t), torch.tensor(expected, dtype=torch.float64))


def test_trig_preserves_unit_norm() -> None:
    p = _path(TrigPath)
    t = torch.linspace(0, 1, 11, dtype=torch.float64)
    torch.testing.assert_close(p.compute_alpha_t(t) ** 2 + p.compute_beta_t(t) ** 2, torch.ones_like(t))


def test_enc_dec_rejects_zero_sigma() -> None:
    with pytest.raises(ValueError, match="sigma > 0"):
        EncDecPath(0.0)


# dot alpha_t and dot beta_t at given t.
_DOTS = [
    (LinearPath, [0.2, 0.9], [-1.0, -1.0], [1.0, 1.0]),
    (TrigPath, [0.0, 1.0], [0.0, -math.pi / 2], [math.pi / 2, 0.0]),
    (EncDecPath, [0.25, 0.75], [-math.pi, 0.0], [0.0, math.pi]),
]


@pytest.mark.parametrize(("cls", "t", "dot_alpha", "dot_beta"), _DOTS, ids=[c.__name__ for c, *_ in _DOTS])
def test_derivatives(cls, t, dot_alpha, dot_beta) -> None:
    p = _path(cls)
    t = torch.tensor(t, dtype=torch.float64)
    torch.testing.assert_close(p.compute_alpha_t_and_dot_alpha_t(t)[1], torch.tensor(dot_alpha, dtype=torch.float64))
    torch.testing.assert_close(p.compute_beta_t_and_dot_beta_t(t)[1], torch.tensor(dot_beta, dtype=torch.float64))


@pytest.mark.parametrize("cls", ALL)
def test_anchors_at_data(cls) -> None:
    p = _path(cls)
    x0 = torch.randn(3, 4, dtype=torch.float64)
    x1 = torch.randn(3, 4, dtype=torch.float64)
    t0 = torch.zeros(3, 1, dtype=torch.float64)
    t1 = torch.ones(3, 1, dtype=torch.float64)
    # sigma_t(0) = sigma_t(1) = 0 for every path, so the output is exactly x0 / x1 whatever the noise.
    torch.testing.assert_close(p.compute_xt(t0, x0, x1, generator=torch.Generator()), x0)
    torch.testing.assert_close(p.compute_xt(t1, x0, x1, generator=torch.Generator()), x1)


@pytest.mark.parametrize("cls", ALL)
def test_velocity_matches_jvp(cls) -> None:
    """``compute_ut`` should equal ``d/dt compute_xt`` under fixed noise."""
    x0 = torch.randn(5, 3, dtype=torch.float64)
    x1 = torch.randn(5, 3, dtype=torch.float64)
    p = _path(cls, 0.7)

    def xt_of(t: torch.Tensor) -> torch.Tensor:  # a fixed seed fixes the noise draw
        return p.compute_xt(t, x0, x1, generator=torch.Generator().manual_seed(0))

    t = torch.tensor([[0.1], [0.3], [0.5], [0.7], [0.9]], dtype=torch.float64)
    xt, dxt_dt = torch.func.jvp(xt_of, (t,), (torch.ones_like(t),))
    torch.testing.assert_close(p.compute_ut(t, xt, x0, x1), dxt_dt)


@pytest.mark.parametrize("cls", [LinearPath, TrigPath])
@pytest.mark.parametrize("endpoint", [0.0, 1.0])
def test_bridge_endpoint_convention(cls, endpoint):
    t = torch.tensor([endpoint], requires_grad=True)
    x = torch.ones(1, 2)
    path = _path(cls)
    xt, ut = path.sample(t, x, 2 * x, generator=torch.Generator())
    expected = path.compute_alpha_t_and_dot_alpha_t(t)[1] * x + path.compute_beta_t_and_dot_beta_t(t)[1] * (2 * x)
    torch.testing.assert_close(ut, expected)
    torch.testing.assert_close(path.compute_ut(t, xt, x, 2 * x), expected)
    (xt + ut).sum().backward()
    assert torch.isfinite(t.grad).all()


def test_smooth_velocity_finite_at_endpoints() -> None:
    p = _path(EncDecPath)
    x0 = torch.randn(2, 3, dtype=torch.float64)
    x1 = torch.randn(2, 3, dtype=torch.float64)
    xt = torch.randn(2, 3, dtype=torch.float64)
    t = torch.tensor([[0.0], [1.0]], dtype=torch.float64)
    torch.testing.assert_close(p.compute_sigma_t(t), torch.zeros_like(t), atol=0, rtol=0)
    torch.testing.assert_close(p.compute_ut(t, xt, x0, x1), torch.zeros_like(x0))


@pytest.mark.parametrize("cls", ALL)
@pytest.mark.parametrize(
    "t",
    [
        torch.tensor(0.4),
        torch.tensor([0.4]),
        torch.tensor([0.3, 0.6]),  # (B,), as CFM passes it
        torch.tensor([[0.3], [0.6]]),
        torch.tensor([[0.1, 0.2, 0.3, 0.4], [0.5, 0.6, 0.7, 0.8]]),
    ],
    ids=["()", "(1,)", "(B,)", "(B,1)", "(B,D)"],
)
def test_t_broadcast(cls, t) -> None:
    """Every t shape gives the same xt and ut as t expanded to the data's shape."""
    p = _path(cls)
    x0 = torch.randn(2, 4, dtype=torch.float64)
    x1 = torch.randn(2, 4, dtype=torch.float64)
    xt_in = torch.randn(2, 4, dtype=torch.float64)
    t = t.double()
    t_full = (t[:, None] if t.shape == (2,) else t).expand(2, 4)

    def xt_of(t):
        return p.compute_xt(t, x0, x1, generator=torch.Generator().manual_seed(0))

    torch.testing.assert_close(xt_of(t), xt_of(t_full))
    torch.testing.assert_close(p.compute_ut(t, xt_in, x0, x1), p.compute_ut(t_full, xt_in, x0, x1))


@pytest.mark.parametrize("sigma", [0.0, 0.25, 0.5, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gaussian_bridge(sigma, dtype):
    path = GaussianBridgePath(sigma, sigma_min=0.0)
    t = torch.tensor([0.0, 0.25, 0.5, 0.999], dtype=dtype, requires_grad=True)
    s = t[:, None]
    z = torch.ones(4, 2, dtype=dtype)
    y = torch.full_like(z, 2.0)
    rng = torch.Generator()
    xt, ut = path.sample(t, z, y, generator=rng)
    assert torch.equal(rng.get_state(), torch.Generator().get_state())
    q = (1 - s) ** 2 + sigma**2 * s * (1 - s)
    dq = -2 * (1 - s) + sigma**2 * (1 - 2 * s)
    torch.testing.assert_close(xt, s * y + q.sqrt() * z)
    torch.testing.assert_close(ut, y + dq / (2 * q.sqrt()) * z)
    torch.testing.assert_close(path.compute_ut(t, xt, z, y), ut)
    (xt + ut).sum().backward()
    assert torch.isfinite(t.grad).all()
    end = torch.ones_like(t, requires_grad=True)
    state, velocity = path.sample(end, z, y, generator=rng)
    torch.testing.assert_close(state, y)
    torch.testing.assert_close(velocity, y if sigma else y - z)
    (state + velocity).sum().backward()
    assert torch.isfinite(end.grad).all()


@pytest.mark.parametrize("sigma", [0.0, 0.25, 1.0])
@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_gaussian_terminal_noise(sigma, dtype):
    m = 0.01
    path = GaussianBridgePath(sigma)
    t = torch.tensor([0.0, 0.25, 0.999999, 1.0], dtype=dtype, requires_grad=True)
    z = torch.ones(4, 2, dtype=dtype)
    y = torch.full_like(z, 2.0)
    xt, ut = path.sample(t, z, y, generator=torch.Generator())
    s = t[:, None]
    b = 1 - s + m * s
    c = (b.square() + sigma**2 * s * (1 - s)).sqrt()
    dc = ((m - 1) * b + sigma**2 * (0.5 - s)) / c
    torch.testing.assert_close(xt, s * y + c * z)
    torch.testing.assert_close(ut, y + dc * z)
    torch.testing.assert_close(xt[-1], y[-1] + m * z[-1])
    torch.testing.assert_close(ut[-1], y[-1] + (m - 1 - sigma**2 / (2 * m)) * z[-1])
    (xt + ut).sum().backward()
    assert torch.isfinite(t.grad).all()


def test_half_precision_gaussian_endpoint():
    t = torch.ones(1, dtype=torch.float16, requires_grad=True)
    for m in (1e-4, 0.01):
        scale, slope = GaussianBridgePath(0.5, sigma_min=m).compute_alpha_t_and_dot_alpha_t(t)
        torch.testing.assert_close(scale, torch.full_like(t, m))
        torch.testing.assert_close(slope, torch.full_like(t, m - 1 - 0.125 / m))
    (curvature,) = torch.autograd.grad(slope.sum(), t)
    torch.testing.assert_close(curvature, torch.full_like(t, -18125.0))


def test_half_precision_velocity_avoids_overflow():
    path = LinearPath(0.5, _GAUSS)
    t = torch.tensor([2**-18], dtype=torch.float16)
    x = torch.ones(1, 1, dtype=t.dtype)
    xt = x + path.compute_sigma_t(t)
    _, slope = path.compute_sigma_t_and_dot_sigma_t(t)
    torch.testing.assert_close(path.compute_ut(t, xt, x, x), slope[:, None])
    torch.testing.assert_close(path.compute_ut(t, x, x, x), torch.zeros_like(x))


def test_small_noise_with_large_standardized_residual():
    path = LinearPath(1e-5, _GAUSS)
    t = torch.tensor([0.25, 0.5], dtype=torch.float16)
    x = torch.zeros(2, 1, dtype=t.dtype)
    velocity = path.compute_ut(t, torch.ones_like(x), x, x)
    torch.testing.assert_close(velocity, torch.tensor([[4 / 3], [0.0]], dtype=t.dtype))


def test_gaussian_integer_endpoints():
    scale = GaussianBridgePath(0.5).compute_alpha_t(torch.tensor([0, 1]))
    torch.testing.assert_close(scale, torch.tensor([1.0, 0.01]))
