from functools import partial

from sckitflow.core.metrics._metrics import (
    EnergyDistance,
    MaximumMeanDiscrepancy,
    MeanAggregatedRSquared,
    rbf_kernel_torch,
)

METRICS_REGISTRY = {
    "e-dist": EnergyDistance,
    "e-dist-sq": partial(EnergyDistance, squared=True),  # scPerturb's and CellFlow's E-distance
    "mmd": MaximumMeanDiscrepancy,
    "r_squared": MeanAggregatedRSquared,
}

__all__ = ["EnergyDistance", "MaximumMeanDiscrepancy", "MeanAggregatedRSquared", "rbf_kernel_torch", "METRICS_REGISTRY"]
