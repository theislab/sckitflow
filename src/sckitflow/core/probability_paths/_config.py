from __future__ import annotations

from abc import abstractmethod

from modelbinder.registry import ComponentConfig, component
from pydantic import Field

from sckitflow.core.probability_paths._interpolants import (
    BridgeNoise,
    ConstantNoise,
    Interpolant,
    LinearInterpolant,
    PathNoise,
    TrigInterpolant,
)
from sckitflow.core.probability_paths._path import AffinePath, EncDecPath, ProbabilityPath

__all__ = [
    "PathConfig",
    "AffinePathConfig",
    "EncDecPathConfig",
    "InterpolantConfig",
    "LinearInterpolantConfig",
    "TrigInterpolantConfig",
    "PathNoiseConfig",
    "BridgeNoiseConfig",
    "ConstantNoiseConfig",
]


class InterpolantConfig(ComponentConfig):
    """Family base for interpolants, registered under ``sckitflow.interpolant.*``."""

    @abstractmethod
    def build(self) -> Interpolant:
        """Build the configured interpolant."""


@component("sckitflow.interpolant.linear")
class LinearInterpolantConfig(InterpolantConfig):
    """Config for :class:`~sckitflow.core.probability_paths.LinearInterpolant`."""

    def build(self) -> LinearInterpolant:
        return LinearInterpolant()


@component("sckitflow.interpolant.trig")
class TrigInterpolantConfig(InterpolantConfig):
    """Config for :class:`~sckitflow.core.probability_paths.TrigInterpolant`."""

    def build(self) -> TrigInterpolant:
        return TrigInterpolant()


class PathNoiseConfig(ComponentConfig):
    """Family base for the noise of an affine path, registered under ``sckitflow.path_noise.*``."""

    @abstractmethod
    def build(self) -> PathNoise:
        """Build the configured noise."""


@component("sckitflow.path_noise.bridge")
class BridgeNoiseConfig(PathNoiseConfig):
    """Config for :class:`~sckitflow.core.probability_paths.BridgeNoise`."""

    sigma: float = Field(gt=0)

    def build(self) -> BridgeNoise:
        return BridgeNoise(self.sigma)


@component("sckitflow.path_noise.constant")
class ConstantNoiseConfig(PathNoiseConfig):
    """Config for :class:`~sckitflow.core.probability_paths.ConstantNoise`."""

    sigma: float = Field(gt=0)

    def build(self) -> ConstantNoise:
        return ConstantNoise(self.sigma)


class PathConfig(ComponentConfig):
    """Family base for probability paths, registered under ``sckitflow.path.*``."""

    @abstractmethod
    def build(self) -> ProbabilityPath:
        """Build the configured path."""


@component("sckitflow.path.affine")
class AffinePathConfig(PathConfig):
    """Config for :class:`~sckitflow.core.probability_paths.AffinePath`. The default interpolates linearly without noise."""

    interpolant: InterpolantConfig = LinearInterpolantConfig()
    noise: PathNoiseConfig | None = None

    def build(self) -> AffinePath:
        return AffinePath(self.interpolant.build(), None if self.noise is None else self.noise.build())


@component("sckitflow.path.enc_dec")
class EncDecPathConfig(PathConfig):
    """Config for :class:`~sckitflow.core.probability_paths.EncDecPath`."""

    sigma: float = Field(gt=0)

    def build(self) -> EncDecPath:
        return EncDecPath(self.sigma)
