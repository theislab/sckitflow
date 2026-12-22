import math

import pytest
import torch

from sckitflow.core.probability_paths import EncDecSchedule, LinearSchedule, ProbabilityPath, TrigSchedule

ALL = [LinearSchedule, TrigSchedule, EncDecSchedule]
_R = math.sqrt(0.5)

# alpha_t, beta_t and sigma_t at t = 0, 1/4, 1/2, 3/4, 1, for sigma = 2.
_COEFFS = {
    LinearSchedule: (
        [1.0, 0.75, 0.5, 0.25, 0.0],
        [0.0, 0.25, 0.5, 0.75, 1.0],
        [0.0, math.sqrt(3) / 2, 1.0, math.sqrt(3) / 2, 0.0],
    ),
    TrigSchedule: (
        [1.0, math.cos(math.pi / 8), _R, math.sin(math.pi / 8), 0.0],
        [0.0, math.sin(math.pi / 8), _R, math.cos(math.pi / 8), 1.0],
        [0.0, math.sqrt(3) / 2, 1.0, math.sqrt(3) / 2, 0.0],
    ),
    EncDecSchedule: (
        [1.0, 0.5, 0.0, 0.0, 0.0],
        [0.0, 0.0, 0.0, 0.5, 1.0],
        [0.0, 1.0, 2.0, 1.0, 0.0],
    ),
}


@pytest.mark.parametrize("cls", ALL)
def test_coefficients(cls) -> None:
    s = cls(2.0)
    t = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)
    for fn, expected in zip((s.compute_alpha_t, s.compute_beta_t, s.compute_sigma_t), _COEFFS[cls], strict=True):
        torch.testing.assert_close(fn(t), torch.tensor(expected, dtype=torch.float64))


def test_trig_preserves_unit_norm() -> None:
    s = TrigSchedule()
    t = torch.linspace(0, 1, 11, dtype=torch.float64)
    torch.testing.assert_close(s.compute_alpha_t(t) ** 2 + s.compute_beta_t(t) ** 2, torch.ones_like(t))


@pytest.mark.parametrize("cls", [LinearSchedule, TrigSchedule])
def test_zero_sigma_adds_no_noise(cls) -> None:
    assert cls().compute_sigma_t(torch.tensor(0.5)) is None


@pytest.mark.parametrize(
    ("cls", "sigma"),
    [(LinearSchedule, -1.0), (TrigSchedule, math.inf), (LinearSchedule, math.nan), (EncDecSchedule, 0.0)],
)
def test_invalid_sigma_raises(cls, sigma) -> None:
    with pytest.raises(ValueError, match="sigma must be a finite"):
        cls(sigma)


# t, dot alpha_t and dot beta_t.
_DOTS = [
    (LinearSchedule, [0.2, 0.9], [-1.0, -1.0], [1.0, 1.0]),
    (TrigSchedule, [0.0, 1.0], [0.0, -math.pi / 2], [math.pi / 2, 0.0]),
    (EncDecSchedule, [0.25, 0.75], [-math.pi, 0.0], [0.0, math.pi]),
]


@pytest.mark.parametrize(("cls", "t", "dot_alpha", "dot_beta"), _DOTS, ids=[c.__name__ for c, *_ in _DOTS])
def test_derivatives(cls, t, dot_alpha, dot_beta) -> None:
    path = ProbabilityPath(cls(1.0))
    t = torch.tensor(t, dtype=torch.float64)[:, None]
    zero, one = torch.zeros_like(t), torch.ones_like(t)

    def ut(x0, x1):  # one seed, so the noise term cancels in differences
        return path.sample(t, x0, x1, generator=torch.Generator().manual_seed(0))[1]

    torch.testing.assert_close(ut(one, zero) - ut(zero, zero), torch.tensor(dot_alpha, dtype=torch.float64)[:, None])
    torch.testing.assert_close(ut(zero, one) - ut(zero, zero), torch.tensor(dot_beta, dtype=torch.float64)[:, None])
