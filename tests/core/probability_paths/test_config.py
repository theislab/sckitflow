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
    GaussianBridgePath,
    GaussianBridgePathConfig,
    LinearInterpolant,
    NoiseStart,
    NoiseStartConfig,
    PathConfig,
    SourceStart,
    SourceStartConfig,
    TrigInterpolant,
    TrigInterpolantConfig,
)


@pytest.mark.parametrize(
    ("cfg", "key", "check"),
    [
        (
            AffinePathConfig(start=NoiseStartConfig()),
            "sckitflow.path.affine",
            lambda p: type(p) is AffinePath
            and type(p.interpolant) is LinearInterpolant
            and p.noise is None
            and type(p.start) is NoiseStart,
        ),
        (
            AffinePathConfig(
                start=SourceStartConfig(sigma=0.5),
                interpolant=TrigInterpolantConfig(),
                noise=BridgeNoiseConfig(sigma=2.5),
            ),
            "sckitflow.path.affine",
            lambda p: type(p.interpolant) is TrigInterpolant
            and type(p.noise) is BridgeNoise
            and p.noise.sigma == 2.5
            and type(p.start) is SourceStart
            and p.start.sigma == 0.5,
        ),
        (
            AffinePathConfig(start=SourceStartConfig(), noise=ConstantNoiseConfig(sigma=0.1)),
            "sckitflow.path.affine",
            lambda p: type(p.noise) is ConstantNoise and p.noise.sigma == 0.1,
        ),
        (
            EncDecPathConfig(sigma=0.5, start=SourceStartConfig()),
            "sckitflow.path.enc_dec",
            lambda p: type(p) is EncDecPath and p.noise.sigma == 0.5,
        ),
        (
            GaussianBridgePathConfig(sigma=0.25),
            "sckitflow.path.gaussian_bridge",
            lambda p: type(p) is GaussianBridgePath
            and p.interpolant.sigma_min == 0.01
            and p.noise is None
            and type(p.start) is NoiseStart,
        ),
    ],
    ids=["affine-default", "affine-trig-bridge", "affine-constant", "enc_dec", "gaussian_bridge"],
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
        lambda: EncDecPathConfig(start=NoiseStartConfig()),
        lambda: SourceStartConfig(sigma=-1.0),
        lambda: SourceStartConfig(sigma=0.0),
        lambda: GaussianBridgePathConfig(sigma=0.5, sigma_min=-1.0),
    ],
)
def test_invalid_sigma_rejected_at_config_time(make) -> None:
    with pytest.raises(pydantic.ValidationError, match="sigma"):
        make()


def test_path_needs_a_start() -> None:
    with pytest.raises(pydantic.ValidationError, match="start"):
        AffinePathConfig()
