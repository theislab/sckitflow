from __future__ import annotations

from abc import abstractmethod

from modelbinder.registry import ComponentConfig, component
from pydantic import Field, model_validator

from sckitflow._samplers import IsotropicGaussianNoiseSamplerConfig, NoiseSamplerConfig
from sckitflow.core.probability_paths._base import BasePath
from sckitflow.core.probability_paths._probability_paths import (
    DEFAULT_SIGMA_MIN,
    EncDecPath,
    GaussianBridgePath,
    LinearPath,
    TrigPath,
)

__all__ = [
    "PathConfig",
    "AdditiveNoisePathConfig",
    "GaussianBridgePathConfig",
    "LinearPathConfig",
    "TrigPathConfig",
    "EncDecPathConfig",
]


class PathConfig(ComponentConfig):
    r"""Family base for probability path configurations.

    Each registered path defines how its non-negative noise strength is used.
    """

    sigma: float = Field(default=0.0, ge=0)

    def validate_initial(self, initial: ComponentConfig) -> None:
        """Check any assumptions the path makes about its initial law."""

    @abstractmethod
    def build(self) -> BasePath:
        """Build the configured path."""


@component("sckitflow.probability_path.gaussian_bridge")
class GaussianBridgePathConfig(PathConfig):
    """Use a single standard Gaussian draw.

    The default ``sigma_min=0.01`` smooths the target with Gaussian noise of
    standard deviation 0.01 per coordinate, even when ``sigma=0``. Set
    ``sigma_min=0`` for the exact target.
    """

    sigma: float = Field(ge=0)
    sigma_min: float = Field(default=DEFAULT_SIGMA_MIN, ge=0, allow_inf_nan=False)

    def validate_initial(self, initial: ComponentConfig) -> None:
        if type(initial) is not IsotropicGaussianNoiseSamplerConfig:
            raise ValueError("GaussianBridgePath requires an independent standard Gaussian initial distribution.")

    def build(self) -> GaussianBridgePath:
        return GaussianBridgePath(self.sigma, sigma_min=self.sigma_min)


class AdditiveNoisePathConfig(PathConfig):
    """Paths with an independent noise draw whenever sigma is positive."""

    sampler_cfg: NoiseSamplerConfig | None = None

    @model_validator(mode="after")
    def _noise_needs_sampler(self) -> PathConfig:
        if self.sigma > 0 and self.sampler_cfg is None:
            raise ValueError("Positive sigma requires a sampler_cfg.")
        return self


@component("sckitflow.probability_path.linear")
class LinearPathConfig(AdditiveNoisePathConfig):
    r"""Config for :class:`~sckitflow.core.probability_paths.LinearPath`.

    Registered under ``sckitflow.probability_path.linear``. The built path interpolates linearly between
    :math:`\boldsymbol{x}_0` and :math:`\boldsymbol{x}_1` with a :math:`\sigma \sqrt{t (1 - t)}` noise schedule.
    """

    def build(self) -> LinearPath:
        return LinearPath(self.sigma, sampler_cfg=self.sampler_cfg)


@component("sckitflow.probability_path.trig")
class TrigPathConfig(AdditiveNoisePathConfig):
    r"""Config for :class:`~sckitflow.core.probability_paths.TrigPath`.

    Registered under ``sckitflow.probability_path.trig``. The built path uses :math:`\cos`/:math:`\sin` interpolation with a
    :math:`\sigma \sqrt{t (1 - t)}` noise schedule.
    """

    def build(self) -> TrigPath:
        return TrigPath(self.sigma, sampler_cfg=self.sampler_cfg)


@component("sckitflow.probability_path.enc_dec")
class EncDecPathConfig(AdditiveNoisePathConfig):
    r"""Config for :class:`~sckitflow.core.probability_paths.EncDecPath`.

    Registered under ``sckitflow.probability_path.enc_dec``. The built path uses the piecewise :math:`\cos^2(\pi t)`
    encoder/decoder schedule with a :math:`\sigma \sin^2(\pi t)` noise profile. ``sigma`` must be positive.
    """

    sigma: float = Field(gt=0)

    def build(self) -> EncDecPath:
        return EncDecPath(self.sigma, sampler_cfg=self.sampler_cfg)
