import pytest
import torch

from sckitflow.core.probability_paths import (
    AffinePath,
    BridgeNoise,
    ConstantNoise,
    EncDecPath,
    LinearInterpolant,
    PathNoise,
    SourceStart,
    TrigInterpolant,
)

ALL = [
    AffinePath(LinearInterpolant(), start=SourceStart()),
    AffinePath(TrigInterpolant(), BridgeNoise(1.0), start=SourceStart()),
    EncDecPath(1.0, start=SourceStart()),
]
_IDS = ["linear", "trig-bridge", "enc_dec"]


class _Quadratic(PathNoise):
    """``sigma_t = 2 t(1 - t)``."""

    def compute_sigma_t(self, t):
        return 2 * t * (1 - t)


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


T = torch.tensor([[0.5], [0.25]], dtype=torch.float64)
X0 = torch.tensor([[1.0, -1.0], [2.0, 0.0]], dtype=torch.float64)
X1 = torch.tensor([[3.0, 1.0], [-2.0, 4.0]], dtype=torch.float64)


def test_no_noise_draws_nothing() -> None:
    g = _gen()
    state = g.get_state()
    xt, ut = AffinePath(LinearInterpolant(), start=SourceStart()).sample(T, X0, X1, generator=g)
    torch.testing.assert_close(xt, (1 - T) * X0 + T * X1)
    torch.testing.assert_close(ut, X1 - X0)
    assert torch.equal(g.get_state(), state)


@pytest.mark.parametrize(
    ("noise", "sigma", "dsigma"),
    [(_Quadratic(), 2 * T * (1 - T), 2 * (1 - 2 * T)), (ConstantNoise(0.5), 0.5, 0.0)],
    ids=["quadratic", "constant"],
)
def test_noise_is_standard_normal_from_generator(noise, sigma, dsigma) -> None:
    xt, ut = AffinePath(LinearInterpolant(), noise, start=SourceStart()).sample(T, X0, X1, generator=_gen())
    eps = torch.randn(X1.shape, generator=_gen(), dtype=torch.float64)
    torch.testing.assert_close(xt, (1 - T) * X0 + T * X1 + sigma * eps)
    torch.testing.assert_close(ut, X1 - X0 + dsigma * eps)


@pytest.mark.parametrize("path", ALL, ids=_IDS)
def test_anchors_at_data(path) -> None:
    x0, x1 = torch.randn(3, 4, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)
    assert path.initial_distribution is path.start
    for t, end in ((0.0, x0), (1.0, x1)):
        xt, ut = path.sample(torch.full((3, 1), t, dtype=torch.float64), x0, x1, generator=_gen())
        torch.testing.assert_close(xt, end)
        assert torch.isfinite(ut).all()


def test_constant_noise_starts_prediction_from_the_path_at_zero() -> None:
    path = AffinePath(LinearInterpolant(), ConstantNoise(0.1), start=SourceStart())
    assert path.initial_distribution.sigma == 0.1


@pytest.mark.parametrize("path", ALL, ids=_IDS)
def test_velocity_is_time_derivative(path) -> None:
    x0, x1 = torch.randn(5, 3, dtype=torch.float64), torch.randn(5, 3, dtype=torch.float64)
    t = torch.tensor([[0.1], [0.3], [0.5], [0.7], [0.9]], dtype=torch.float64)

    def xt_of(t):
        return path.sample(t, x0, x1, generator=_gen())[0]

    _, dxt_dt = torch.func.jvp(xt_of, (t,), (torch.ones_like(t),))
    torch.testing.assert_close(path.sample(t, x0, x1, generator=_gen())[1], dxt_dt)


@pytest.mark.parametrize("path", ALL, ids=_IDS)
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
def test_t_broadcast(path, t) -> None:
    """Every t shape gives the same draw as t expanded to the data's shape."""
    x0, x1 = torch.randn(2, 4, dtype=torch.float64), torch.randn(2, 4, dtype=torch.float64)
    t = t.double()
    t_full = (t[:, None] if t.shape == (2,) else t).expand(2, 4)
    for a, b in zip(
        path.sample(t, x0, x1, generator=_gen()), path.sample(t_full, x0, x1, generator=_gen()), strict=True
    ):
        torch.testing.assert_close(a, b)
