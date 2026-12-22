import pydantic
import pytest

from sckitflow.core.probability_paths import (
    EncDecSchedule,
    EncDecScheduleConfig,
    LinearSchedule,
    LinearScheduleConfig,
    PathConfig,
    ProbabilityPath,
    TrigSchedule,
    TrigScheduleConfig,
)

PAIRS = [
    (LinearScheduleConfig, "sckitflow.schedule.linear", LinearSchedule),
    (TrigScheduleConfig, "sckitflow.schedule.trig", TrigSchedule),
    (EncDecScheduleConfig, "sckitflow.schedule.enc_dec", EncDecSchedule),
]
_IDS = [cfg_cls.__name__ for cfg_cls, _, _ in PAIRS]


@pytest.mark.parametrize(("cfg_cls", "key", "cls"), PAIRS, ids=_IDS)
def test_path_builds_its_schedule_and_round_trips(cfg_cls, key, cls) -> None:
    cfg = PathConfig(schedule=cfg_cls(sigma=2.5))
    path = cfg.build()
    assert type(path) is ProbabilityPath and type(path.schedule) is cls and path.schedule.sigma == 2.5
    spec = cfg.to_spec()
    assert spec["schedule"]["type"] == key
    assert PathConfig.from_spec(spec) == cfg


def test_default_path_is_noiseless_linear() -> None:
    schedule = PathConfig().build().schedule
    assert type(schedule) is LinearSchedule and schedule.sigma == 0.0


def test_path_spec_needs_no_type() -> None:
    cfg = PathConfig.model_validate({"schedule": {"type": "sckitflow.schedule.trig", "sigma": 0.5}})
    assert cfg == PathConfig(schedule=TrigScheduleConfig(sigma=0.5))


@pytest.mark.parametrize(
    "make",
    [
        lambda: LinearScheduleConfig(sigma=-1.0),
        lambda: TrigScheduleConfig(sigma=float("inf")),
        lambda: LinearScheduleConfig(sigma=float("nan")),
        lambda: EncDecScheduleConfig(),
        lambda: EncDecScheduleConfig(sigma=0.0),
    ],
)
def test_invalid_sigma_rejected_at_config_time(make) -> None:
    with pytest.raises(pydantic.ValidationError, match="sigma"):
        make()
