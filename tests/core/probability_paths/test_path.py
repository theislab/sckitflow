import pytest
import torch

from sckitflow.core.probability_paths import EncDecSchedule, LinearSchedule, ProbabilityPath, Schedule, TrigSchedule

ALL = [LinearSchedule(1.0), TrigSchedule(1.0), EncDecSchedule(1.0)]
_IDS = [type(s).__name__ for s in ALL]


class _Quadratic(Schedule):
    """``alpha_t = 1 - t``, ``beta_t = t``, ``sigma_t = sigma t(1 - t)``."""

    def __init__(self, sigma: float | None) -> None:
        self.sigma = sigma

    def compute_alpha_t(self, t):
        return 1 - t

    def compute_beta_t(self, t):
        return t

    def compute_sigma_t(self, t):
        return None if self.sigma is None else self.sigma * t * (1 - t)


def _gen(seed: int = 0) -> torch.Generator:
    return torch.Generator().manual_seed(seed)


T = torch.tensor([[0.5], [0.25]], dtype=torch.float64)
X0 = torch.tensor([[1.0, -1.0], [2.0, 0.0]], dtype=torch.float64)
X1 = torch.tensor([[3.0, 1.0], [-2.0, 4.0]], dtype=torch.float64)


def test_noiseless_schedule_draws_nothing() -> None:
    g = _gen()
    state = g.get_state()
    xt, ut = ProbabilityPath(_Quadratic(None)).sample(T, X0, X1, generator=g)
    torch.testing.assert_close(xt, (1 - T) * X0 + T * X1)
    torch.testing.assert_close(ut, X1 - X0)
    assert torch.equal(g.get_state(), state)


def test_noise_is_standard_normal_from_generator() -> None:
    xt, ut = ProbabilityPath(_Quadratic(2.0)).sample(T, X0, X1, generator=_gen())
    eps = torch.randn(X1.shape, generator=_gen(), dtype=torch.float64)
    torch.testing.assert_close(xt, (1 - T) * X0 + T * X1 + 2 * T * (1 - T) * eps)
    torch.testing.assert_close(ut, X1 - X0 + 2 * (1 - 2 * T) * eps)


@pytest.mark.parametrize("schedule", ALL, ids=_IDS)
def test_anchors_at_data(schedule) -> None:
    x0, x1 = torch.randn(3, 4, dtype=torch.float64), torch.randn(3, 4, dtype=torch.float64)
    path = ProbabilityPath(schedule)
    for t, end in ((0.0, x0), (1.0, x1)):
        xt, ut = path.sample(torch.full((3, 1), t, dtype=torch.float64), x0, x1, generator=_gen())
        torch.testing.assert_close(xt, end)
        assert torch.isfinite(ut).all()


@pytest.mark.parametrize("schedule", ALL, ids=_IDS)
def test_velocity_is_time_derivative(schedule) -> None:
    x0, x1 = torch.randn(5, 3, dtype=torch.float64), torch.randn(5, 3, dtype=torch.float64)
    path = ProbabilityPath(schedule)
    t = torch.tensor([[0.1], [0.3], [0.5], [0.7], [0.9]], dtype=torch.float64)

    def xt_of(t):
        return path.sample(t, x0, x1, generator=_gen())[0]

    _, dxt_dt = torch.func.jvp(xt_of, (t,), (torch.ones_like(t),))
    torch.testing.assert_close(path.sample(t, x0, x1, generator=_gen())[1], dxt_dt)


@pytest.mark.parametrize("schedule", ALL, ids=_IDS)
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
def test_t_broadcast(schedule, t) -> None:
    """Every t shape gives the same draw as t expanded to the data's shape."""
    path = ProbabilityPath(schedule)
    x0, x1 = torch.randn(2, 4, dtype=torch.float64), torch.randn(2, 4, dtype=torch.float64)
    t = t.double()
    t_full = (t[:, None] if t.shape == (2,) else t).expand(2, 4)
    for a, b in zip(
        path.sample(t, x0, x1, generator=_gen()), path.sample(t_full, x0, x1, generator=_gen()), strict=True
    ):
        torch.testing.assert_close(a, b)
