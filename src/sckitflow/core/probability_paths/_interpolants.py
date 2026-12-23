import abc
import math

import torch

from sckitflow._constants import PI

__all__ = [
    "Interpolant",
    "LinearInterpolant",
    "TrigInterpolant",
    "PathNoise",
    "BridgeNoise",
    "ConstantNoise",
]


class Interpolant(abc.ABC):
    r"""Interpolation coefficients :math:`\alpha_t` and :math:`\beta_t` of :math:`\alpha_t \boldsymbol{x}_0 + \beta_t \boldsymbol{x}_1`.

    :class:`~sckitflow.core.probability_paths.AffinePath` differentiates them, so an interpolant only defines them.
    """

    @abc.abstractmethod
    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        r"""Returns the coefficient :math:`\alpha_t` of the initial sample."""

    @abc.abstractmethod
    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        r"""Returns the coefficient :math:`\beta_t` of the final sample."""


class LinearInterpolant(Interpolant):
    r"""Linear interpolation :math:`\alpha_t = 1 - t`, :math:`\beta_t = t`."""

    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return 1 - t

    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        return t


class TrigInterpolant(Interpolant):
    r"""Trigonometric interpolation :math:`\alpha_t = \cos(\tfrac{\pi}{2} t)`, :math:`\beta_t = \sin(\tfrac{\pi}{2} t)`.

    With independent unit-variance endpoints, :math:`\alpha_t^2 + \beta_t^2 = 1` keeps the variance constant
    along the path.
    """

    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.cos(0.5 * PI * t)

    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.sin(0.5 * PI * t)


class _GaussianBridgeInterpolant(Interpolant):
    def __init__(self, sigma: float, *, sigma_min: float = 0.01) -> None:
        for name, value in (("sigma", sigma), ("sigma_min", sigma_min)):
            if not (math.isfinite(value) and value >= 0):
                raise ValueError(f"{name} must be a finite non-negative float, found {value}.")
        self.sigma = sigma
        self.sigma_min = sigma_min

    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        # Square small terminal scales and differentiate the root in at least float32.
        low = t.dtype in (torch.float16, torch.bfloat16)
        time = t.float() if low else t
        scale = 1 - time + self.sigma_min * time
        if self.sigma > 0:
            variance = scale.square() + self.sigma**2 * time * (1 - time)
            zero = variance == 0
            scale = torch.where(zero, 0.0, torch.sqrt(torch.where(zero, 1.0, variance)))
        return scale.to(t.dtype) if low else scale

    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        return t


class PathNoise(abc.ABC):
    r"""Scale :math:`\sigma_t` of the noise :math:`\sigma_t \boldsymbol{\epsilon}` added to an affine path."""

    @abc.abstractmethod
    def compute_sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        r"""Returns :math:`\sigma_t`."""


def _check_sigma(sigma: float) -> None:
    if not (math.isfinite(sigma) and sigma > 0):
        raise ValueError(f"sigma must be a finite positive float, found {sigma=}.")


class BridgeNoise(PathNoise):
    r"""Noise :math:`\sigma_t = \sigma \sqrt{t (1 - t)}`, zero at both endpoints and largest at :math:`t = \tfrac{1}{2}`.

    Its slope diverges at both endpoints, where it is set to zero.
    """

    def __init__(self, sigma: float) -> None:
        _check_sigma(sigma)
        self.sigma = sigma

    def compute_sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        variance = t * (1 - t)
        zero = variance == 0
        return self.sigma * torch.where(zero, 0.0, torch.sqrt(torch.where(zero, 1.0, variance)))


class ConstantNoise(PathNoise):
    r"""Noise :math:`\sigma_t = \sigma` at every time, so it also blurs both endpoints.

    Its slope is zero, so the velocity has no noise term. Prediction starts from the start plus :math:`\sigma
    \boldsymbol{\epsilon}`, the path at :math:`t = 0`, and ends at the target blurred by :math:`\sigma` (Tong et al.
    2023, Prop. 3.3).
    """

    def __init__(self, sigma: float) -> None:
        _check_sigma(sigma)
        self.sigma = sigma

    def compute_sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.full_like(t, self.sigma)


class _EncDecInterpolant(Interpolant):
    def compute_alpha_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.where(t <= 0.5, torch.cos(PI * t) ** 2, torch.zeros_like(t))

    def compute_beta_t(self, t: torch.Tensor) -> torch.Tensor:
        return torch.where(t > 0.5, torch.cos(PI * t) ** 2, torch.zeros_like(t))


class _SineNoise(PathNoise):
    def __init__(self, sigma: float) -> None:
        _check_sigma(sigma)
        self.sigma = sigma

    def compute_sigma_t(self, t: torch.Tensor) -> torch.Tensor:
        return self.sigma * torch.sin(PI * t) ** 2
