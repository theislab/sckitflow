import abc
import math
from collections.abc import Callable

import torch

from sckitflow._samplers import NoiseSamplerConfig
from sckitflow.core._utils import broadcast_to_target_shape

__all__ = ["BasePath"]


class BasePath(abc.ABC):
    r"""Base class for conditional probability paths :math:`p_t(\boldsymbol{x}_t | \boldsymbol{x}_0, \boldsymbol{x}_1)`.

    Given an initial sample and a target sample, a path specifies a time-dependent mean

    .. math::

        \boldsymbol{\mu}_t = \alpha_t \, \boldsymbol{x}_0
                           + \beta_t \, \boldsymbol{x}_1

    and a time-dependent standard deviation :math:`\sigma_t`. Samples along
    the path are drawn as

    .. math::

        \boldsymbol{x}_t = \boldsymbol{\mu}_t
                         + \sigma_t \, \boldsymbol{\epsilon},

    where :math:`\boldsymbol{\epsilon}` is drawn from the path's noise sampler.

    Subclasses supply :math:`\alpha_t`, :math:`\beta_t` and
    :math:`\sigma_t` by implementing :meth:`compute_alpha_t`,
    :meth:`compute_beta_t` and :meth:`compute_sigma_t`; the remaining
    machinery (sampling, time-derivatives, velocity field) is shared here.
    """

    uses_initial_noise = False
    """Whether the initial standard normal supplies all noise, even for positive sigma."""

    def __init__(
        self,
        sigma: float,
        sampler_cfg: NoiseSamplerConfig | None = None,
    ) -> None:
        r"""Initializes the probability path.

        :param sigma: Non-negative bridge strength. For paths with additive noise this
            scales the standard deviation of the independent draw.

        :param sampler_cfg: Configuration used to build the noise sampler.
            Required for positive additive noise.

        :raises ValueError: For invalid strengths or incompatible noise samplers.
        """
        if not (math.isfinite(sigma) and sigma >= 0):
            raise ValueError(f"sigma must be a finite non-negative float, found {sigma=}.")
        if self.uses_initial_noise and sampler_cfg is not None:
            raise ValueError("This path uses the initial noise only. Omit sampler_cfg.")
        if sigma > 0 and not self.uses_initial_noise and sampler_cfg is None:
            raise ValueError("Positive sigma requires a sampler to be passed")
        cls = type(self)
        if cls.sample is BasePath.sample and (
            cls.compute_xt is not BasePath.compute_xt or cls.compute_ut is not BasePath.compute_ut
        ):
            raise TypeError(f"{cls.__name__} must override sample() to define a custom state or velocity for training.")
        self._sigma = sigma
        self._sampler = sampler_cfg.build() if sigma > 0 and sampler_cfg is not None else None

    @abc.abstractmethod
    def compute_alpha_t(
        self,
        t: torch.Tensor,
    ) -> torch.Tensor:
        r"""Returns the coefficient :math:`\alpha_t` of the initial sample."""

    @abc.abstractmethod
    def compute_beta_t(
        self,
        t: torch.Tensor,
    ) -> torch.Tensor:
        r"""Returns the coefficient :math:`\beta_t` of the final sample."""

    @abc.abstractmethod
    def compute_sigma_t(
        self,
        t: torch.Tensor,
    ) -> torch.Tensor:
        r"""Returns the time-dependent standard deviation :math:`\sigma_t`."""

    def _value_and_dot(
        self, fn: Callable[[torch.Tensor], torch.Tensor], t: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Returns ``fn(t)`` and its time-derivative, by a VJP so the derivative stays analytic.

        :param fn: One of the coefficient methods.

        :param t: Time tensor, with values in :math:`[0, 1]`.

        :returns: The pair ``(fn(t), d fn(t) / dt)``.
        """
        value, grad_fn = torch.func.vjp(fn, t)
        return value, grad_fn(torch.ones_like(value))[0]

    def compute_alpha_t_and_dot_alpha_t(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Returns :math:`\alpha_t` and its time-derivative :math:`\dot{\alpha}_t`."""
        return self._value_and_dot(self.compute_alpha_t, t)

    def compute_beta_t_and_dot_beta_t(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Returns :math:`\beta_t` and its time-derivative :math:`\dot{\beta}_t`."""
        return self._value_and_dot(self.compute_beta_t, t)

    def compute_sigma_t_and_dot_sigma_t(self, t: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Returns :math:`\sigma_t` and its time-derivative :math:`\dot{\sigma}_t`."""
        return self._value_and_dot(self.compute_sigma_t, t)

    def _mean_and_dot(self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        alpha, da = (broadcast_to_target_shape(v, x0.shape) for v in self.compute_alpha_t_and_dot_alpha_t(t))
        beta, db = (broadcast_to_target_shape(v, x0.shape) for v in self.compute_beta_t_and_dot_beta_t(t))
        return alpha * x0 + beta * x1, da * x0 + db * x1

    def _draw_noise(self, x0: torch.Tensor, x1: torch.Tensor, generator: torch.Generator) -> torch.Tensor | None:
        if self._sampler is None:
            return None
        return self._sampler(x1.shape, generator=generator, device=x0.device, dtype=x0.dtype)

    def sample(
        self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Draw the state and velocity together. Override this method for a custom joint draw."""
        xt, ut = self._mean_and_dot(t, x0, x1)
        noise = self._draw_noise(x0, x1, generator)
        if noise is None:
            return xt, ut
        scale, derivative = (broadcast_to_target_shape(v, x0.shape) for v in self.compute_sigma_t_and_dot_sigma_t(t))
        return xt + scale * noise, ut + derivative * noise

    def compute_xt(
        self,
        t: torch.Tensor,
        x0: torch.Tensor,
        x1: torch.Tensor,
        *,
        generator: torch.Generator,
    ) -> torch.Tensor:
        r"""Draws a sample :math:`\boldsymbol{x}_t` along the path.

        The sample is computed as

        .. math::

            \boldsymbol{x}_t = \alpha_t \, \boldsymbol{x}_0
                             + \beta_t \, \boldsymbol{x}_1
                             + \sigma_t \, \boldsymbol{\epsilon},

        The additive term vanishes for paths without a separate noise sampler.

        :param t: Time tensor, with values in :math:`[0, 1]`.

        :param x0: The initial sample :math:`\boldsymbol{x}_0`.

        :param x1: The final sample :math:`\boldsymbol{x}_1`.

        :param generator: Random generator used to draw the noise.

        :returns: The sample :math:`\boldsymbol{x}_t`.
        """
        alpha_t = broadcast_to_target_shape(self.compute_alpha_t(t), x0.shape)
        beta_t = broadcast_to_target_shape(self.compute_beta_t(t), x0.shape)
        mu_t = alpha_t * x0 + beta_t * x1
        noise = self._draw_noise(x0, x1, generator)
        if noise is not None:
            return mu_t + broadcast_to_target_shape(self.compute_sigma_t(t), x0.shape) * noise
        return mu_t

    def compute_ut(
        self,
        t: torch.Tensor,
        xt: torch.Tensor,
        x0: torch.Tensor,
        x1: torch.Tensor,
    ) -> torch.Tensor:
        r"""Returns the velocity field :math:`\boldsymbol{u}_t` along the path.

        The velocity is computed analytically from the interpolation
        coefficients as

        .. math::

            \boldsymbol{u}_t = \dot{\boldsymbol{\mu}}_t
                             + \frac{\dot{\sigma}_t}{\sigma_t}
                               \left( \boldsymbol{x}_t - \boldsymbol{\mu}_t \right),

        with

        .. math::

            \boldsymbol{\mu}_t = \alpha_t \, \boldsymbol{x}_0
                               + \beta_t \, \boldsymbol{x}_1,
            \qquad
            \dot{\boldsymbol{\mu}}_t = \dot{\alpha}_t \, \boldsymbol{x}_0
                                     + \dot{\beta}_t \, \boldsymbol{x}_1.

        Use :meth:`sample` for training. Reconstructing noise from a rounded
        state here can lose precision when the noise scale is small.

        :param t: Time tensor, with values in :math:`[0, 1]`.

        :param xt: The sample :math:`\boldsymbol{x}_t` at time ``t``.

        :param x0: The initial sample :math:`\boldsymbol{x}_0`.

        :param x1: The final sample :math:`\boldsymbol{x}_1`.

        :returns: The velocity :math:`\boldsymbol{u}_t`.
        """
        mu_t, dot_mu_t = self._mean_and_dot(t, x0, x1)
        # Return mean differential for deterministic paths.
        if self._sampler is None:
            return dot_mu_t

        # The ratio can overflow in half precision even when the final velocity is small.
        time = t.float() if t.dtype in (torch.float16, torch.bfloat16) else t
        scale, slope = self.compute_sigma_t_and_dot_sigma_t(time)
        zero = scale == 0
        ratio = (slope / scale.masked_fill(zero, 1)).masked_fill(zero, 0)
        residual = xt - mu_t
        velocity = dot_mu_t + broadcast_to_target_shape(ratio, x0.shape) * residual
        return velocity.to(residual.dtype)

    @property
    def sigma(self) -> float:
        r"""The scalar noise strength :math:`\sigma` of the path."""
        return self._sigma
