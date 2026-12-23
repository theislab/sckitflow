import pytest
import torch

from sckitflow.core.probability_paths import NoiseStart, SourceStart

S = torch.arange(6, dtype=torch.float64).reshape(3, 2)


def _gen() -> torch.Generator:
    return torch.Generator().manual_seed(0)


def _sample(start, shape, source=S, generator=None):
    return start.sample(source, shape, generator=generator or _gen(), device=None, dtype=torch.float64)


def test_exact_source_start_is_the_source_and_draws_nothing() -> None:
    g = _gen()
    state = g.get_state()
    assert _sample(SourceStart(), (3, 2), generator=g) is S
    assert torch.equal(g.get_state(), state)


@pytest.mark.parametrize("shape", [(3, 2), (4, 3, 2)], ids=["one draw", "draw axis"])
def test_noisy_source_start_adds_scaled_noise(shape) -> None:
    z = torch.randn(shape, generator=_gen(), dtype=torch.float64)
    torch.testing.assert_close(_sample(SourceStart(0.5), shape), S.expand(shape) + 0.5 * z)


@pytest.mark.parametrize(
    ("start", "shape", "source", "match"),
    [
        (SourceStart(), (3, 2), None, "requires source observations"),
        (SourceStart(), (4, 2), S, "Expected source of shape"),
        (SourceStart(), (4, 3, 2), S, "Expected source of shape"),
        (SourceStart(0.5), (4, 4, 2), S, "Expected source of shape"),
    ],
    ids=["no source", "rows", "draw axis without noise", "draw axis wrong rows"],
)
def test_source_start_rejects(start, shape, source, match) -> None:
    with pytest.raises(ValueError, match=match):
        _sample(start, shape, source=source)


def test_noise_start_draws_from_its_sampler_and_ignores_the_source() -> None:
    torch.testing.assert_close(
        _sample(NoiseStart(torch.randn), (3, 2)), torch.randn(3, 2, generator=_gen(), dtype=torch.float64)
    )


@pytest.mark.parametrize(("sigma", "noise", "total"), [(None, 0.5, 0.5), (0.3, 0.4, 0.5)], ids=["exact", "noisy"])
def test_source_start_with_noise_adds_variances(sigma, noise, total) -> None:
    assert SourceStart(sigma).with_noise(noise).sigma == pytest.approx(total)


def test_noise_start_with_noise_adds_noise_to_its_draw() -> None:
    g = _gen()
    z, eps = (torch.randn(3, 2, generator=g, dtype=torch.float64) for _ in range(2))
    torch.testing.assert_close(_sample(NoiseStart(torch.randn).with_noise(0.5), (3, 2)), z + 0.5 * eps)


@pytest.mark.parametrize("sigma", [0.0, -1.0, float("nan")])
def test_source_start_rejects_bad_sigma(sigma) -> None:
    with pytest.raises(ValueError, match="None or a finite positive"):
        SourceStart(sigma)
