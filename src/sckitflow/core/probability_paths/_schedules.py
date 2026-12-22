import abc
import math

import torch

from sckitflow._constants import PI

__all__ = [
    "Schedule",
    "LinearSchedule",
    "TrigSchedule",
    "EncDecSchedule",
]


class Schedule(abc.ABC):
    r"""Interpolation coefficients of a probability path.

    A schedule gives :math:`\alpha_t`, :math:`\beta_t` and :math:`\sigma_t` in

    .. math::

        \boldsymbol{x}_t = \alpha_t \, \boldsymbol{x}_0
                         + \beta_t \, \boldsymbol{x}_1
                         + \sigma_t \, \boldsymbol{\epsilon},
        \qquad
        \boldsymbol{\epsilon} \sim \mathcal{N}(0, I).

    :class:`~sckitflow.core.probability_paths.ProbabilityPath` draws the samples and differentiates the
    coefficients, so a schedule only defines them.
    """

    @abc.abstractmethod
    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        r"""Returns the coefficient :math:`\alpha_t` of the initial sample."""

    @abc.abstractmethod
    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        r"""Returns the coefficient :math:`\beta_t` of the final sample."""

    def compute_sigma_t(self, t: torch.Tensor) -> torch.Tensor | None:
        r"""Returns the scale :math:`\sigma_t` of the added noise, or ``None`` when no noise is added."""
        return None


def _check_sigma(sigma: float, *, positive: bool = False) -> None:
    if not math.isfinite(sigma) or sigma < 0 or (positive and sigma == 0):
        bound = "positive" if positive else "non-negative"
        raise ValueError(f"sigma must be a finite {bound} float, found {sigma=}.")


def _sqrt(value: torch.Tensor) -> torch.Tensor:
    """Square root with a zero derivative where ``value`` is zero."""
    zero = value == 0
    return torch.where(zero, 0.0, torch.sqrt(torch.where(zero, 1.0, value)))


class _BridgeNoise(Schedule):
    r"""Adds noise :math:`\sigma_t = \sigma \sqrt{t (1 - t)}`, zero at both endpoints and largest at :math:`t = \tfrac{1}{2}`.

    Its slope diverges at both endpoints, where it is set to zero.
    """

    def __init__(self, sigma: float = 0.0) -> None:
        _check_sigma(sigma)
        self.sigma = sigma

    def compute_sigma_t(self, t: torch.Tensor) -> torch.Tensor | None:
        r"""Returns :math:`\sigma_t = \sigma \sqrt{t \, (1 - t)}`, or ``None`` when ``sigma`` is zero."""
        if self.sigma == 0:
            return None
        return self.sigma * _sqrt(t * (1 - t))


class LinearSchedule(_BridgeNoise):
    r"""Linear interpolation :math:`\alpha_t = 1 - t`, :math:`\beta_t = t`, with :math:`\sigma_t = \sigma \sqrt{t (1 - t)}`."""

    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return 1 - t

    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        return t


class TrigSchedule(_BridgeNoise):
    r"""Trigonometric interpolation :math:`\alpha_t = \cos(\tfrac{\pi}{2} t)`, :math:`\beta_t = \sin(\tfrac{\pi}{2} t)`, with :math:`\sigma_t = \sigma \sqrt{t (1 - t)}`.

    With :math:`\sigma = 0` and independent unit-variance endpoints, :math:`\alpha_t^2 + \beta_t^2 = 1` keeps the
    variance constant along the path.
    """

    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.cos(0.5 * PI * t)

    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sin(0.5 * PI * t)


class EncDecSchedule(Schedule):
    r"""Encoder/decoder schedule: collapse :math:`\boldsymbol{x}_0` to the origin, then expand towards :math:`\boldsymbol{x}_1`.

    .. math::

        \alpha_t = \cos^2(\pi t) \, [t \le \tfrac{1}{2}],
        \qquad
        \beta_t = \cos^2(\pi t) \, [t > \tfrac{1}{2}],
        \qquad
        \sigma_t = \sigma \sin^2(\pi t).

    Both :math:`\alpha_t` and :math:`\beta_t` vanish at :math:`t = \tfrac{1}{2}`, so ``sigma`` must be positive.
    """

    def __init__(self, sigma: float) -> None:
        _check_sigma(sigma, positive=True)
        self.sigma = sigma

    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.where(t <= 0.5, torch.cos(PI * t) ** 2, torch.zeros_like(t))

    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > 0.5, torch.cos(PI * t) ** 2, torch.zeros_like(t))

    def compute_sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        # sin²(πt) = sin²(π(1-t)), so both anchors evaluate sin(0) exactly.
        return self.sigma * torch.sin(PI * torch.where(t <= 0.5, t, 1 - t)) ** 2
