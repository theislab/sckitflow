from __future__ import annotations

import abc
import math
from collections.abc import Callable
from typing import ClassVar

import torch

__all__ = ["Start", "SourceStart", "NoiseStart"]


class Start(abc.ABC):
    r"""Where a path's initial sample :math:`\boldsymbol{x}_0` comes from."""

    from_source: ClassVar[bool]
    r"""Whether :math:`\boldsymbol{x}_0` is built from the matched source cell."""

    @property
    def deterministic(self) -> bool:
        r"""Whether each input has a single :math:`\boldsymbol{x}_0`, so a single prediction."""
        return False

    @abc.abstractmethod
    def sample(
        self,
        source: torch.Tensor | None,
        shape: tuple[int, ...],
        *,
        generator: torch.Generator,
        device: torch.types.Device,
        dtype: torch.dtype,
    ) -> torch.Tensor:
        r"""Returns :math:`\boldsymbol{x}_0` of ``shape``. ``source`` holds the matched source cells, or ``None``."""

    def with_noise(self, sigma: float) -> Start:
        r"""Returns the start of :math:`\boldsymbol{x}_0 + \sigma \boldsymbol{\epsilon}`, :math:`\boldsymbol{\epsilon} \sim \mathcal{N}(0, I)`."""
        raise NotImplementedError(f"{type(self).__name__} cannot add noise to its start.")


class SourceStart(Start):
    r"""Starts at the source cell: :math:`\boldsymbol{x}_0 = S + \sigma \boldsymbol{z}`, :math:`\boldsymbol{z} \sim \mathcal{N}(0, I)`.

    With ``sigma=None`` the start is the source cell itself, so each cell has one prediction. With ``sigma > 0``
    each cell gives a distribution of starts, so prediction can draw several per cell.
    """

    from_source = True

    def __init__(self, sigma: float | None = None) -> None:
        if sigma is not None and not (math.isfinite(sigma) and sigma > 0):
            raise ValueError(f"sigma must be None or a finite positive float, found {sigma=}.")
        self.sigma = sigma

    @property
    def deterministic(self) -> bool:
        return self.sigma is None

    def sample(self, source, shape, *, generator, device, dtype):
        if source is None:
            raise ValueError("This flow requires source observations.")
        shape, rows = tuple(shape), tuple(source.shape)
        if rows != shape and (self.sigma is None or shape[1:] != rows):
            raise ValueError(f"Expected source of shape {shape}, got {rows}.")
        if self.sigma is None:
            return source
        z = torch.randn(shape, generator=generator, device=source.device, dtype=source.dtype)
        return source.expand(shape) + self.sigma * z

    def with_noise(self, sigma: float) -> SourceStart:
        return SourceStart(math.hypot(0.0 if self.sigma is None else self.sigma, sigma))


class NoiseStart(Start):
    r"""Starts from noise: :math:`\boldsymbol{x}_0 = \boldsymbol{z}`, drawn by ``sampler``. The source is not the start."""

    from_source = False

    def __init__(self, sampler: Callable[..., torch.Tensor]) -> None:
        self.sampler = sampler

    def sample(self, source, shape, *, generator, device, dtype):
        return self.sampler(shape, generator=generator, device=device, dtype=dtype)

    def with_noise(self, sigma: float) -> NoiseStart:
        def sampler(shape, *, generator, device, dtype):
            z = self.sampler(shape, generator=generator, device=device, dtype=dtype)
            return z + sigma * torch.randn(z.shape, generator=generator, device=z.device, dtype=z.dtype)

        return NoiseStart(sampler)
