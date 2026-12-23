import math

import pytest
import torch

from sckitflow.core.probability_paths import (
    AffinePath,
    BridgeNoise,
    ConstantNoise,
    EncDecPath,
    LinearInterpolant,
    SourceStart,
    TrigInterpolant,
)

START = SourceStart()
_R = math.sqrt(0.5)
T = torch.tensor([0.0, 0.25, 0.5, 0.75, 1.0], dtype=torch.float64)


@pytest.mark.parametrize(
    ("fn", "expected"),
    [
        (LinearInterpolant().compute_alpha_t, [1.0, 0.75, 0.5, 0.25, 0.0]),
        (LinearInterpolant().compute_beta_t, [0.0, 0.25, 0.5, 0.75, 1.0]),
        (TrigInterpolant().compute_alpha_t, [1.0, math.cos(math.pi / 8), _R, math.sin(math.pi / 8), 0.0]),
        (TrigInterpolant().compute_beta_t, [0.0, math.sin(math.pi / 8), _R, math.cos(math.pi / 8), 1.0]),
        (BridgeNoise(2.0).compute_sigma_t, [0.0, math.sqrt(3) / 2, 1.0, math.sqrt(3) / 2, 0.0]),
        (ConstantNoise(2.0).compute_sigma_t, [2.0] * 5),
        (EncDecPath(2.0, start=START).interpolant.compute_alpha_t, [1.0, 0.5, 0.0, 0.0, 0.0]),
        (EncDecPath(2.0, start=START).interpolant.compute_beta_t, [0.0, 0.0, 0.0, 0.5, 1.0]),
        (EncDecPath(2.0, start=START).noise.compute_sigma_t, [0.0, 1.0, 2.0, 1.0, 0.0]),
    ],
    ids=[
        "linear-a",
        "linear-b",
        "trig-a",
        "trig-b",
        "bridge-noise",
        "constant-noise",
        "enc_dec-a",
        "enc_dec-b",
        "enc_dec-sigma",
    ],
)
def test_coefficients(fn, expected) -> None:
    torch.testing.assert_close(fn(T), torch.tensor(expected, dtype=torch.float64))


def test_trig_preserves_unit_norm() -> None:
    s = TrigInterpolant()
    t = torch.linspace(0, 1, 11, dtype=torch.float64)
    torch.testing.assert_close(s.compute_alpha_t(t) ** 2 + s.compute_beta_t(t) ** 2, torch.ones_like(t))


@pytest.mark.parametrize(
    "make", [BridgeNoise, ConstantNoise, lambda s: EncDecPath(s, start=START)], ids=["bridge", "constant", "enc_dec"]
)
@pytest.mark.parametrize("sigma", [0.0, -1.0, math.inf, math.nan])
def test_invalid_sigma_raises(make, sigma) -> None:
    with pytest.raises(ValueError, match="sigma must be a finite positive"):
        make(sigma)


# t, dot alpha_t and dot beta_t.
_DOTS = [
    (AffinePath(LinearInterpolant(), start=START), [0.2, 0.9], [-1.0, -1.0], [1.0, 1.0]),
    (AffinePath(TrigInterpolant(), start=START), [0.0, 1.0], [0.0, -math.pi / 2], [math.pi / 2, 0.0]),
    (EncDecPath(1.0, start=START), [0.25, 0.75], [-math.pi, 0.0], [0.0, math.pi]),
]


@pytest.mark.parametrize(("path", "t", "dot_alpha", "dot_beta"), _DOTS, ids=["linear", "trig", "enc_dec"])
def test_derivatives(path, t, dot_alpha, dot_beta) -> None:
    t = torch.tensor(t, dtype=torch.float64)[:, None]
    zero, one = torch.zeros_like(t), torch.ones_like(t)

    def ut(x0, x1):  # one seed, so the noise term cancels in differences
        return path.sample(t, x0, x1, generator=torch.Generator().manual_seed(0))[1]

    torch.testing.assert_close(ut(one, zero) - ut(zero, zero), torch.tensor(dot_alpha, dtype=torch.float64)[:, None])
    torch.testing.assert_close(ut(zero, one) - ut(zero, zero), torch.tensor(dot_beta, dtype=torch.float64)[:, None])
