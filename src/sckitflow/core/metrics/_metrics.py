from typing import Any

import torch
from torchmetrics import Metric

__all__ = [
    "rbf_kernel_torch",
    "EnergyDistance",
    "MaximumMeanDiscrepancy",
    "MeanAggregatedRSquared",
]


def _subsample(x: torch.Tensor, max_samples: int | None) -> torch.Tensor:
    """At most ``max_samples`` rows of ``x``, drawn at random with a fixed seed."""
    if max_samples is None or len(x) <= max_samples:
        return x
    generator = torch.Generator(device=x.device).manual_seed(0)
    return x[torch.randperm(len(x), generator=generator, device=x.device)[:max_samples]]


def rbf_kernel_torch(x1: torch.Tensor, x2: torch.Tensor, gamma: float = 1.0):
    return torch.exp(-gamma * torch.cdist(x1, x2) ** 2)


class EnergyDistance(Metric):
    """Energy distance between predictions and targets, averaged over updates.

    :param max_samples: Score at most this many rows of ``pred`` and of ``target`` per update, drawn
        at random with a fixed seed. The cost is quadratic in the rows, and validation scores every
        sample of every cell. ``None`` scores all rows.
    :param squared: Use squared Euclidean distances, the E-distance of scPerturb and CellFlow
        (``cellflow.metrics.compute_e_distance``); the default is the energy distance on Euclidean ones.
    """

    def __init__(self, dist_sync_on_step=False, max_samples: int | None = None, squared: bool = False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.max_samples = max_samples
        self.squared = squared

        self.add_state("energy_distance_raw", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred, target = _subsample(pred, self.max_samples), _subsample(target, self.max_samples)
        power = 2 if self.squared else 1
        sigma_pred = torch.cdist(pred, pred).pow(power).mean()
        sigma_target = torch.cdist(target, target).pow(power).mean()
        delta = torch.cdist(pred, target).pow(power).mean()
        self.energy_distance_raw += 2.0 * delta - sigma_pred - sigma_target
        self.total += 1

    def compute(self) -> Any:
        return self.energy_distance_raw / self.total


class MaximumMeanDiscrepancy(Metric):
    """MMD between predictions and targets with RBF kernels, averaged over gammas and updates.

    :param max_samples: As for :class:`EnergyDistance`.
    """

    def __init__(self, gammas: list[float] = None, dist_sync_on_step=False, max_samples: int | None = None):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.max_samples = max_samples
        if gammas is None:
            self.gammas = [2, 1, 0.5, 0.1, 0.01, 0.005]
        else:
            self.gammas = gammas

        self.add_state("mmd_raw", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred, target = _subsample(pred, self.max_samples), _subsample(target, self.max_samples)
        mmds = []
        for gamma in self.gammas:
            xx = rbf_kernel_torch(pred, pred, gamma=gamma).mean()
            xy = rbf_kernel_torch(pred, target, gamma=gamma).mean()
            yy = rbf_kernel_torch(target, target, gamma=gamma).mean()
            mmds.append(xx + yy - 2 * xy)
        self.mmd_raw += torch.nanmean(torch.tensor(mmds))
        self.total += 1

    def compute(self) -> Any:
        return self.mmd_raw / self.total


class MeanAggregatedRSquared(Metric):
    """R² of the predicted mean profile against the target's, averaged over updates (groups).

    Each population is reduced to its mean over cells, ``(n_features,)``, and R² is taken across features with
    the target as the truth: CellFlow's ``compute_r_squared``, ``r2_score(target.mean(0), pred.mean(0))``. It needs
    no pairing of cells, and it sees only the means.
    """

    def __init__(self, dist_sync_on_step=False):
        super().__init__(dist_sync_on_step=dist_sync_on_step)
        self.add_state("r2_sum", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")
        self.add_state("total", default=torch.tensor(0.0, dtype=torch.float32), dist_reduce_fx="sum")

    def update(self, pred: torch.Tensor, target: torch.Tensor):
        pred_mean, target_mean = pred.mean(dim=0), target.mean(dim=0)
        ss_res = (target_mean - pred_mean).pow(2).sum()
        ss_tot = (target_mean - target_mean.mean()).pow(2).sum().clamp_min(1e-12)
        self.r2_sum += 1.0 - ss_res / ss_tot
        self.total += 1

    def compute(self) -> Any:
        return self.r2_sum / self.total
