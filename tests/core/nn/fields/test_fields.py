"""Tests for :class:`NeuralVelocity` built from :class:`NeuralVelocityConfig`."""

import pandas as pd
import pytest
import torch

from sckitflow.core.nn import MLPConfig, MLPEncoderConfig, NeuralVelocityConfig, SetEncoderConfig
from sckitflow.data._dims import DataDimensions


def _dims(**kwargs) -> DataDimensions:
    fields = dict.fromkeys(
        (
            "condition_reps_dims",
            "condition_continuous_dims",
            "response_reps_dims",
            "response_continuous_dims",
            "source_lin_dim",
            "source_quad_dim",
            "target_lin_dim",
            "target_quad_dim",
        )
    )
    return DataDimensions(state_dim=5, feature_names=pd.Index(list("abcde")), **{**fields, **kwargs})


def test_default_field_sees_the_scale_and_offset_of_the_state():
    torch.manual_seed(0)
    module = NeuralVelocityConfig().build(_dims())
    t, x = torch.rand(8), torch.randn(8, 5)
    assert not torch.allclose(module(t, x), module(t, 3 * x + 7))


def test_sources_sharing_the_state_are_encoded_from_it():
    """``source_state_dim=None`` means the sources share the targets' state, so the encoder reads ``state_dim``."""
    torch.manual_seed(0)
    layer = MLPEncoderConfig(mlp=MLPConfig(), output_dim=4)
    cfg = NeuralVelocityConfig(
        condition_encoder=SetEncoderConfig(output_dim=4, continuous_input_layers={"source_state": layer})
    )
    with pytest.raises(ValueError, match="No input layer.*drug"):
        cfg.build(_dims(condition_reps_dims={"drug": 3}))
    module = cfg.build(_dims())
    t, x = torch.rand(8), torch.randn(8, 5)
    assert not torch.allclose(
        module(t, x, condition_dict={"source_state": x}), module(t, x, condition_dict={"source_state": -x})
    )


def test_encode_condition_is_the_condition_encoder_alone():
    torch.manual_seed(0)
    encoder = SetEncoderConfig(
        output_dim=6, categorical_input_layers={"drug": MLPEncoderConfig(mlp=MLPConfig(), output_dim=4)}
    )
    dims = _dims(condition_reps_dims={"drug": 3})
    module = NeuralVelocityConfig(condition_encoder=encoder).build(dims).eval()
    cond = {"drug": torch.randn(2, 1, 3)}

    z = module.encode_condition(cond)
    assert z.shape == (2, 6)
    torch.testing.assert_close(z, module._field["condition_encoder"](cond))
    assert NeuralVelocityConfig().build(_dims()).encode_condition(cond) is None


@pytest.mark.parametrize("shape", [(8, 5), (3, 8, 5)])
def test_shared_setting_with_per_cell_source(shape):
    layer = MLPEncoderConfig(mlp=MLPConfig(), output_dim=4)
    encoder = SetEncoderConfig(output_dim=6, continuous_input_layers={"dose": layer, "source_state": layer})
    field = NeuralVelocityConfig(condition_encoder=encoder).build(_dims(condition_continuous_dims={"dose": 1}))
    source = torch.randn(shape, requires_grad=True)
    dose = torch.ones(*shape[:-2], 1, 1)
    z = field.encode_condition({"dose": dose, "source_state": source})
    expanded = dose.expand(*shape[:-1], 1)
    torch.testing.assert_close(z, field.encode_condition({"dose": expanded, "source_state": source}))
    z.sum().backward()
    assert source.grad.abs().sum() > 0
