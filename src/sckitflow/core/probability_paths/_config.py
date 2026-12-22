from __future__ import annotations

from abc import abstractmethod

from modelbinder.registry import ComponentConfig, component
from pydantic import Field

from sckitflow.core.probability_paths._path import ProbabilityPath
from sckitflow.core.probability_paths._schedules import EncDecSchedule, LinearSchedule, Schedule, TrigSchedule

__all__ = [
    "PathConfig",
    "ScheduleConfig",
    "LinearScheduleConfig",
    "TrigScheduleConfig",
    "EncDecScheduleConfig",
]


class ScheduleConfig(ComponentConfig):
    """Family base for interpolation schedules, registered under ``sckitflow.schedule.*``."""

    @abstractmethod
    def build(self) -> Schedule:
        """Build the configured schedule."""


@component("sckitflow.schedule.linear")
class LinearScheduleConfig(ScheduleConfig):
    """Config for :class:`~sckitflow.core.probability_paths.LinearSchedule`. ``sigma=0`` adds no noise."""

    sigma: float = Field(default=0.0, ge=0)

    def build(self) -> LinearSchedule:
        return LinearSchedule(self.sigma)


@component("sckitflow.schedule.trig")
class TrigScheduleConfig(ScheduleConfig):
    """Config for :class:`~sckitflow.core.probability_paths.TrigSchedule`. ``sigma=0`` adds no noise."""

    sigma: float = Field(default=0.0, ge=0)

    def build(self) -> TrigSchedule:
        return TrigSchedule(self.sigma)


@component("sckitflow.schedule.enc_dec")
class EncDecScheduleConfig(ScheduleConfig):
    """Config for :class:`~sckitflow.core.probability_paths.EncDecSchedule`. ``sigma`` must be positive."""

    sigma: float = Field(gt=0)

    def build(self) -> EncDecSchedule:
        return EncDecSchedule(self.sigma)


@component("sckitflow.probability_path")
class PathConfig(ComponentConfig):
    """Config for :class:`~sckitflow.core.probability_paths.ProbabilityPath`."""

    schedule: ScheduleConfig = LinearScheduleConfig()
    """The interpolation schedule. The default interpolates linearly without noise."""

    def build(self) -> ProbabilityPath:
        return ProbabilityPath(self.schedule.build())
