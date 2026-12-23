from __future__ import annotations

from abc import abstractmethod

from modelbinder.registry import ComponentConfig, component
from pydantic import Field

from sckitflow._samplers import IsotropicGaussianNoiseSamplerConfig, NoiseSamplerConfig
from sckitflow.core.probability_paths._interpolants import (
    BridgeNoise,
    ConstantNoise,
    Interpolant,
    LinearInterpolant,
    PathNoise,
    TrigInterpolant,
)
from sckitflow.core.probability_paths._path import AffinePath, EncDecPath, GaussianBridgePath, ProbabilityPath
from sckitflow.core.probability_paths._starts import NoiseStart, SourceStart, Start

__all__ = [
    "PathConfig",
    "AffinePathConfig",
    "EncDecPathConfig",
    "GaussianBridgePathConfig",
    "InterpolantConfig",
    "LinearInterpolantConfig",
    "TrigInterpolantConfig",
    "PathNoiseConfig",
    "BridgeNoiseConfig",
    "ConstantNoiseConfig",
    "StartConfig",
    "SourceStartConfig",
    "NoiseStartConfig",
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


class StartConfig(ComponentConfig):
    """Family base for where a path starts, registered under ``sckitflow.start.*``."""

    @abstractmethod
    def build(self) -> Start:
        """Build the configured start."""


@component("sckitflow.start.source")
class SourceStartConfig(StartConfig):
    """Config for :class:`~sckitflow.core.probability_paths.SourceStart`. ``sigma=None`` starts exactly at the source cell."""

    sigma: float | None = Field(default=None, gt=0)

    def build(self) -> SourceStart:
        return SourceStart(self.sigma)


@component("sckitflow.start.noise")
class NoiseStartConfig(StartConfig):
    """Config for :class:`~sckitflow.core.probability_paths.NoiseStart`."""

    sampler: NoiseSamplerConfig = IsotropicGaussianNoiseSamplerConfig()

    def build(self) -> NoiseStart:
        return NoiseStart(self.sampler.build())


class PathConfig(ComponentConfig):
    """Family base for probability paths, registered under ``sckitflow.path.*``."""

    @abstractmethod
    def build(self) -> ProbabilityPath:
        """Build the configured path."""


@component("sckitflow.path.affine")
class AffinePathConfig(PathConfig):
    """Config for :class:`~sckitflow.core.probability_paths.AffinePath`. The interpolant defaults to linear."""

    start: StartConfig
    interpolant: InterpolantConfig = LinearInterpolantConfig()
    noise: PathNoiseConfig | None = None

    def build(self) -> AffinePath:
        noise = None if self.noise is None else self.noise.build()
        return AffinePath(self.interpolant.build(), noise, start=self.start.build())


@component("sckitflow.path.enc_dec")
class EncDecPathConfig(PathConfig):
    """Config for :class:`~sckitflow.core.probability_paths.EncDecPath`."""

    sigma: float = Field(gt=0)
    start: StartConfig

    def build(self) -> EncDecPath:
        return EncDecPath(self.sigma, start=self.start.build())


@component("sckitflow.path.gaussian_bridge")
class GaussianBridgePathConfig(PathConfig):
    """Config for :class:`~sckitflow.core.probability_paths.GaussianBridgePath`. It always starts from noise."""

    sigma: float = Field(ge=0)
    sigma_min: float = Field(default=0.01, ge=0)

    def build(self) -> GaussianBridgePath:
        return GaussianBridgePath(self.sigma, sigma_min=self.sigma_min)
