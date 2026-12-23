from __future__ import annotations

from abc import abstractmethod

from modelbinder.registry import ComponentConfig, component
from pydantic import Field

from sckitflow.core.probability_paths._path import AffinePath, EncDecPath, ProbabilityPath
from sckitflow.core.probability_paths._schedules import BridgeNoise, LinearSchedule, PathNoise, Schedule, TrigSchedule

__all__ = [
    "PathConfig",
    "AffinePathConfig",
    "EncDecPathConfig",
    "ScheduleConfig",
    "LinearScheduleConfig",
    "TrigScheduleConfig",
    "PathNoiseConfig",
    "BridgeNoiseConfig",
]


class ScheduleConfig(ComponentConfig):
    """Family base for interpolation schedules, registered under ``sckitflow.schedule.*``."""

    @abstractmethod
    def build(self) -> Schedule:
        """Build the configured schedule."""


@component("sckitflow.schedule.linear")
class LinearScheduleConfig(ScheduleConfig):
    """Config for :class:`~sckitflow.core.probability_paths.LinearSchedule`."""

    def build(self) -> LinearSchedule:
        return LinearSchedule()


@component("sckitflow.schedule.trig")
class TrigScheduleConfig(ScheduleConfig):
    """Config for :class:`~sckitflow.core.probability_paths.TrigSchedule`."""

    def build(self) -> TrigSchedule:
        return TrigSchedule()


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


class PathConfig(ComponentConfig):
    """Family base for probability paths, registered under ``sckitflow.path.*``."""

    @abstractmethod
    def build(self) -> ProbabilityPath:
        """Build the configured path."""


@component("sckitflow.path.affine")
class AffinePathConfig(PathConfig):
    """Config for :class:`~sckitflow.core.probability_paths.AffinePath`. The default interpolates linearly without noise."""

    schedule: ScheduleConfig = LinearScheduleConfig()
    noise: PathNoiseConfig | None = None

    def build(self) -> AffinePath:
        return AffinePath(self.schedule.build(), None if self.noise is None else self.noise.build())


@component("sckitflow.path.enc_dec")
class EncDecPathConfig(PathConfig):
    """Config for :class:`~sckitflow.core.probability_paths.EncDecPath`."""

    sigma: float = Field(gt=0)

    def build(self) -> EncDecPath:
        return EncDecPath(self.sigma)
