"""Named conditions for a whole group, a source cell or a target cell."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Annotated, Any, Self

import numpy as np
import pandas as pd
from anndata.acc import ItemAcc
from modelbinder.registry import ComponentConfig, component
from pydantic import BeforeValidator, Field, model_validator

from sckitflow.data._group_encoders import GroupEncoderConfig, GroupEncoderContext, OneHotEncoderConfig
from sckitflow.data._utils import ObsColumn, ObsConditionField, is_obs_column
from sckitflow.data.containers import CategoricalData

__all__ = ["GroupConditionConfig", "SourceConditionConfig", "TargetConditionConfig"]


def _encode(frame: pd.DataFrame, name: str, encoding: str | GroupEncoderConfig, uns: Mapping[str, Any]) -> np.ndarray:
    """Encode the slots of one group or one distinct observation category as (1, slots, width)."""
    data = CategoricalData.from_pandas(
        frame,
        repr_dict={name: uns[encoding]} if isinstance(encoding, str) else {},
        categorical_encoders={}
        if isinstance(encoding, str)
        else {name: encoding.build(GroupEncoderContext(frame.to_numpy().ravel()))},
        categorical_reps_map=dict.fromkeys(frame.columns, name),
    )
    return data.extract_reps().mapping[name]


def _encoding_key(value: Any) -> Any:
    if isinstance(value, ItemAcc):
        if value.scope is not None or len(value.path) != 1:
            raise ValueError(f"Expected a top-level A.uns[key] for encoding, got {value!r}.")
        return value.path[0]
    return value


_Encoding = Annotated[str, BeforeValidator(_encoding_key)] | GroupEncoderConfig


@component("sckitflow.condition.group")
class GroupConditionConfig(ComponentConfig):
    """One set per batch. Each column belongs to a target group. The encoding is A.uns[key], a string key or an encoder."""

    columns: tuple[ObsColumn, ...] = Field(min_length=1)
    encoding: _Encoding

    empty_value: str | int | float | bool | None = None

    def is_empty(self, value: Any) -> bool:
        """Preserve numeric equality and also let ``"0"`` from a YAML spec match an integer column."""
        return self.empty_value is not None and (value == self.empty_value or str(value) == str(self.empty_value))

    def encode(self, name: str, leaf: pd.DataFrame, uns: Mapping[str, Any]) -> np.ndarray:
        """Omit empty control slots before looking up or fitting any categories."""
        if len(leaf) != 1:
            raise ValueError(f"Expected one representative row for {name!r}, got {len(leaf)}.")
        active = [col for col in self.columns if not self.is_empty(leaf[col].iat[0])]
        if active:
            return _encode(leaf.loc[:, active], name, self.encoding, uns)
        # Even a group with no active slots needs the feature width for dimension inference.
        if isinstance(self.encoding, str):
            width = np.asarray(next(iter(uns[self.encoding].values()))).shape[-1]
        elif isinstance(self.encoding, OneHotEncoderConfig):
            width = len(self.encoding.categories)
        else:
            width = 1  # label and scalar transforms
        return np.empty((1, 0, width), dtype=np.float32)


class _ObsConditionConfig(ComponentConfig):
    ref: ObsConditionField
    encoding: _Encoding | None = None

    def __init__(self, ref: ObsConditionField, *, encoding: _Encoding | ItemAcc | None = None, **kwargs: Any) -> None:
        super().__init__(ref=ref, encoding=encoding, **kwargs)

    @model_validator(mode="after")
    def _validate_encoding(self) -> Self:
        column = is_obs_column(self.ref)
        if column and self.encoding is None:
            raise ValueError("An .obs column requires an encoding.")
        if not column and self.encoding is not None:
            raise ValueError("An array condition cannot have an encoding.")
        return self

    def encode(self, name: str, values: pd.Series, uns: Mapping[str, Any]) -> np.ndarray:
        """Encode each distinct category once and restore the original row order."""
        where = f"`conditions[{name!r}]` reads A.obs[{values.name!r}]"
        if pd.api.types.is_float_dtype(values):
            raise TypeError(f"{where}, which holds floats. Put continuous values in an array such as A.obsm[...].")
        if values.isna().any():
            raise ValueError(f"{where}, which has missing values.")
        codes, categories = pd.factorize(values)
        assert self.encoding is not None
        try:
            vectors = [_encode(pd.DataFrame({"value": [c]}), name, self.encoding, uns)[0, 0] for c in categories]
        except (KeyError, ValueError) as e:
            raise ValueError(f"{where}, which it cannot encode: {e}") from e
        return np.asarray(vectors, dtype=np.float32)[codes]


@component("sckitflow.condition.source")
class SourceConditionConfig(_ObsConditionConfig):
    """A source cell's array or categorical .obs column, carried with the cell through matching."""


@component("sckitflow.condition.target")
class TargetConditionConfig(_ObsConditionConfig):
    """A target cell's array or categorical .obs column."""
