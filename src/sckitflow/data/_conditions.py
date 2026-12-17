"""Categorical conditions as vectors: a group's encoded once per batch, an ``.obs`` column's per row."""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from sckitflow.data._group_encoders import GroupEncoderConfig, GroupEncoderContext
from sckitflow.data.containers import CategoricalData

__all__ = ["Encoding", "encode"]

type Encoding = str | GroupEncoderConfig
"""How a categorical condition becomes a vector: the key of an ``.uns`` table, or an encoder."""


def encode(
    frame: pd.DataFrame,
    columns: Mapping[str, Sequence[str]],
    encodings: Mapping[str, Encoding],
    uns: Mapping[str, Any],
) -> dict[str, np.ndarray]:
    """``{name: (n_rows, n_columns, d)}``: each name's columns of ``frame``, looked up in its table or encoded.

    :param columns: Each condition's ``.obs`` columns; several form a set (e.g. ``drug1``, ``drug2``).
    :param encodings: Each condition's :data:`Encoding`.
    :param uns: The ``.uns`` the tables are read from.
    """
    if not columns:
        return {}
    tables = {name: uns[encodings[name]] for name in columns if isinstance(encodings[name], str)}
    encoders = {
        name: encodings[name].build(GroupEncoderContext(frame.loc[:, list(cols)].to_numpy().ravel()))
        for name, cols in columns.items()
        if not isinstance(encodings[name], str)
    }
    data = CategoricalData.from_pandas(
        frame.loc[:, [col for cols in columns.values() for col in cols]],
        repr_dict=tables,
        categorical_encoders=encoders,
        categorical_reps_map={col: name for name, cols in columns.items() for col in cols},
    )
    return dict(data.extract_reps().mapping)
