import pydantic
import pytest

from sckitflow.core.probability_paths import (
    AffinePath,
    AffinePathConfig,
    BridgeNoise,
    BridgeNoiseConfig,
    ConstantNoise,
    ConstantNoiseConfig,
    EncDecPath,
    EncDecPathConfig,
    LinearInterpolant,
    PathConfig,
    TrigInterpolant,
    TrigInterpolantConfig,
)


@pytest.mark.parametrize(
    ("cfg", "key", "check"),
    [
        (
            AffinePathConfig(),
            "sckitflow.path.affine",
            lambda p: type(p) is AffinePath and type(p.interpolant) is LinearInterpolant and p.noise is None,
        ),
        (
            AffinePathConfig(interpolant=TrigInterpolantConfig(), noise=BridgeNoiseConfig(sigma=2.5)),
            "sckitflow.path.affine",
            lambda p: type(p.interpolant) is TrigInterpolant and type(p.noise) is BridgeNoise and p.noise.sigma == 2.5,
        ),
        (
            AffinePathConfig(noise=ConstantNoiseConfig(sigma=0.1)),
            "sckitflow.path.affine",
            lambda p: type(p.noise) is ConstantNoise and p.noise.sigma == 0.1,
        ),
        (
            EncDecPathConfig(sigma=0.5),
            "sckitflow.path.enc_dec",
            lambda p: type(p) is EncDecPath and p.noise.sigma == 0.5,
        ),
    ],
    ids=["affine-default", "affine-trig-bridge", "affine-constant", "enc_dec"],
)
def test_builds_and_round_trips(cfg, key, check) -> None:
    assert check(cfg.build())
    spec = cfg.to_spec()
    assert spec["type"] == key
    assert PathConfig.from_spec(spec) == cfg


@pytest.mark.parametrize(
    "make",
    [
        lambda: BridgeNoiseConfig(sigma=0.0),
        lambda: BridgeNoiseConfig(sigma=float("inf")),
        lambda: ConstantNoiseConfig(sigma=0.0),
        lambda: EncDecPathConfig(sigma=float("nan")),
        lambda: EncDecPathConfig(),
    ],
)
def test_invalid_sigma_rejected_at_config_time(make) -> None:
    with pytest.raises(pydantic.ValidationError, match="sigma"):
        make()
