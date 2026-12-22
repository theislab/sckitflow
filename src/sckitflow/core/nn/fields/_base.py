from __future__ import annotations

import abc

import torch

from sckitflow.core._utils import ensure_2d_tensor_with_singleton_trailing_dim
from sckitflow.core.nn._config import ModuleConfig
from sckitflow.core.nn.blocks._mlp import MLPConfig, MLPEncoderConfig
from sckitflow.core.nn.blocks._set_encoder import SetEncoderConfig
from sckitflow.core.nn.blocks._time_features import TimeFeaturesConfig
from sckitflow.core.nn.blocks.conditioning._base import BaseConditioningLayerConfig
from sckitflow.core.nn.blocks.conditioning._concat import ConcatConditioningConfig
from sckitflow.data._dims import DataDimensions

__all__ = ["NeuralFieldMixin", "BaseNeuralFieldConfig"]


STATE_ENCODER_KEY = "state_encoder"
CONDITIONING_LAYER_KEY = "conditioning"
CONDITION_ENCODER_KEY = "condition_encoder"
TIME_FEATURES_KEY = "time_features"
T_ENCODER_KEY = "t_encoder"
FIELD_DECODER_KEY = "field_decoder"


class NeuralFieldMixin(abc.ABC, torch.nn.Module):
    def __init__(
        self,
        cfg: BaseNeuralFieldConfig,
        *,
        dims: DataDimensions,
    ) -> None:
        # The first thing we have to do in any case, is to call the constructor of the parent class.
        super().__init__()

        # ------------------------------------------------------------------------------------------
        # ---- A. Verify and register attributes + set defaults. -----------------------------------
        # ------------------------------------------------------------------------------------------
        # Regardless of the configurations, we are always going to require a conditioning layer
        # and a field decoder. We initialize these to their defaults when they are not provided.
        conditioning_cfg = ConcatConditioningConfig() if cfg.conditioning is None else cfg.conditioning
        field_decoder_cfg = MLPConfig() if cfg.field_decoder is None else cfg.field_decoder

        # ------------------------------------------------------------------------------------------
        # ---- B. Initialize neural networks. ------------------------------------------------------
        # ------------------------------------------------------------------------------------------
        # Initialize store for the entire field. This will be the outermost dictionary that we
        # will use to initialize the neural fields.
        field_dict = {}
        # ---- B-1 Build state encoder ----
        # When builiding the state decoder, we need to store its output dimensions; this will be
        # needed to compute the input dimension used to initialize the field decoder.
        if cfg.state_encoder is not None:
            latent_state_dim = cfg.state_encoder.output_dim
            field_dict[STATE_ENCODER_KEY] = cfg.state_encoder.build(dims.state_dim)
        # When no state encoder is provided, the latent state dimensionality will remain unchanged.
        # However, we still need to store it under the same name.
        else:
            latent_state_dim = dims.state_dim

        # ---- B-2 Build time features and time encoder ----
        # NOTE: This is the problematic piece of logic to share between velocity and flow map fields,
        # as the latter will need to encode two time indices instead of only one. This difference also
        # affects the construction of the conditioning layer, as the contribution of the time
        # information to the ``latent_time_dim`` will be doubled.

        # Same thing for the time features: we need to register the resulting dimensionality (depending
        # on the provided configuration) to carry the desired dimensionality forward until the (optional)
        # initialization of the time decoder; such dimensionality will be transitively carried through
        # both the optional time features and encoder.
        # Build the time features: they will only be there when explicitly provided, otherwise they
        # will be modeled as a scalar index.
        if cfg.time_features is not None:
            n_time_features = cfg.time_features.n_time_features
            field_dict[TIME_FEATURES_KEY] = cfg.time_features.build()
        else:
            n_time_features = 1
        # We then build the time encoder, taking as input the number of time features, resolved
        # by the presence of the corresponding time-features configurations.
        if cfg.time_encoder is not None:
            latent_time_dim = cfg.time_encoder.output_dim
            field_dict[T_ENCODER_KEY] = cfg.time_encoder.build(n_time_features)
        else:
            latent_time_dim = n_time_features

        # ---- B-4 Build condition encoder ----
        latent_condition_dim = None
        self.requires_source = False
        if encoder := cfg.condition_encoder:
            continuous = dict(dims.condition_continuous_dims or {})
            categorical = dims.condition_reps_dims or {}
            layers = encoder.continuous_input_layers or {}
            missing = (continuous.keys() - layers.keys()) | (
                categorical.keys() - (encoder.categorical_input_layers or {}).keys()
            )
            if missing:
                raise ValueError(f"No input layer for declared conditions {sorted(missing)}.")
            self.requires_source = "source_state" in layers
            if self.requires_source:
                continuous["source_state"] = dims.source_state_dim or dims.state_dim
            latent_condition_dim = encoder.output_dim
            field_dict[CONDITION_ENCODER_KEY] = encoder.build(categorical_dims=categorical, continuous_dims=continuous)

        # ---- B-5 Build conditioning layer ----
        # NOTE: We may need to adapt this building step to accommodate flow map fields: the only required change would
        # be to double the value of ``latent_dim_dim`` before initializing the conditioning layer. One possible
        # way to achieve this, would be to expose the ``h_time_dim`` property from the ``NeuralFieldConfig``, and
        # override it for flow map configurations.
        # Then, we initialize the conditioning layer, which will always be required regardless of the configurations.
        field_dict[CONDITIONING_LAYER_KEY] = conditioning_cfg.build(
            latent_state_dim=latent_state_dim,
            latent_time_dim=latent_time_dim,
            latent_condition_dim=latent_condition_dim,
        )

        # ---- B-6 Build field decoder ----
        # Similarly to the conditioning layer, the field decoder will always be present.
        field_dict[FIELD_DECODER_KEY] = field_decoder_cfg.build(
            field_dict[CONDITIONING_LAYER_KEY].output_dim, dims.state_dim
        )
        # We then register all these neural modules as a single ``torch.nn.ModuleDict``.
        self._field = torch.nn.ModuleDict(field_dict)

    def _encode_time(self, t: torch.Tensor) -> torch.Tensor:
        # We firts retrieve the optional time feature extractor. When available, we transform
        # the time index with it; otherwise, we keep it unchanged.
        if TIME_FEATURES_KEY in self._field:
            t = self._field[TIME_FEATURES_KEY](t)
        else:
            # raw time comes as ``()`` (ODE solvers) or ``(B,)`` (training); the layers want a trailing time axis
            t = ensure_2d_tensor_with_singleton_trailing_dim(t)

        if T_ENCODER_KEY in self._field:
            return self._field[T_ENCODER_KEY](t)
        return t

    def _encode_state(self, x: torch.Tensor) -> torch.Tensor:
        if STATE_ENCODER_KEY in self._field:
            return self._field[STATE_ENCODER_KEY](x)
        return x

    def encode_condition(self, condition_dict: dict[str, torch.Tensor]) -> torch.Tensor | None:
        """The condition encoder's embedding of ``condition_dict``; `None` for a field without one."""
        if CONDITION_ENCODER_KEY not in self._field:
            return None
        return self._field[CONDITION_ENCODER_KEY](condition_dict)

    def _encode(
        self,
        t: torch.Tensor,
        x: torch.Tensor,
        *,
        cond_dict: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Compose the shared encoder stack → conditioning layer."""
        h_time = self._encode_time(t)
        h_x = self._encode_state(x)
        h_c = self.encode_condition(cond_dict or {})
        return self._field[CONDITIONING_LAYER_KEY](h_time, h_x, h_c)


class BaseNeuralFieldConfig(ModuleConfig):
    """Base configuration set for time-dependent neural fields."""

    state_encoder: MLPEncoderConfig | None = None
    """State representation fields.

    The states will be passed through an MLP encoder to extract a richer representation.
    If both ``state_encoder`` and ``state_encoder_output_dim`` are provided;
    they need to either be both ``None`` or both initialized for the constructor to work.
    In the initialization of the MLP feature extractor, the output dimensionality is a free variable that can be arbitrarily set;
    therefore, the state encoder needs to be initialized with an ``MLPEncoderConfig``
    and not an ``MLPConfig`` -- the former allows to set upfront the output dimension,
    while the latter assumes the output dimension to be known only at build time,
    because it is constrained by the rest of the architecture.

    :param state_encoder: The ``MLPEncoderConfig`` for the optional ``MLP`` state encoder.
    """

    condition_encoder: SetEncoderConfig | None = None
    """Use ``continuous_input_layers={"source_state": encoder}`` to condition on the original source."""

    time_features: TimeFeaturesConfig | None = None
    time_encoder: MLPEncoderConfig | None = None
    """Time representation fields.

    Time representations are obtained as the modular composition of a sinusoidal time
    feature extractor -- configured with the ``time_features`` field -- and an ``MLP`` featurizer --
    specified with ``time_encoder``. In the initialization of the MLP feature extractor, the output
    dimensionality is a free variable that can be arbitrarily set; therefore, the time encoder
    needs to be initialized with an ``MLPEncoderConfig`` and not an ``MLPConfig`` -- the former
    allows to set upfront the output dimension, while the latter assumes the output
    dimension to be known only at build time, because it is constrained by the rest of the architecture.

    When neither are provided, the model will process raw scalar time indices.

    :param time_features: Optional ``TimeFeaturesConfig`` configuring the used time features.
        When ``None`` no time features will be extracted and the time indices will be processed with
        their raw values.
    :param time_encoder: The ``MLPEncoderConfig`` for the optional ``MLP`` time encoder.
    """

    conditioning: BaseConditioningLayerConfig | None = None
    """Configurations specifying the conditioning layer to be used. Defaults to ``ConcatConditioningConfig``."""

    field_decoder: MLPConfig | None = None
    """The ``MLPConfig`` for the field decoder."""
