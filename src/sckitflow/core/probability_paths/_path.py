from collections.abc import Callable

import torch

from sckitflow.core._utils import broadcast_to_target_shape
from sckitflow.core.probability_paths._schedules import Schedule

__all__ = ["ProbabilityPath"]


class ProbabilityPath:
    r"""Conditional probability path :math:`p_t(\boldsymbol{x}_t | \boldsymbol{x}_0, \boldsymbol{x}_1)` of a schedule.

    Samples follow

    .. math::

        \boldsymbol{x}_t = \alpha_t \, \boldsymbol{x}_0
                         + \beta_t \, \boldsymbol{x}_1
                         + \sigma_t \, \boldsymbol{\epsilon},
        \qquad
        \boldsymbol{u}_t = \dot{\alpha}_t \, \boldsymbol{x}_0
                         + \dot{\beta}_t \, \boldsymbol{x}_1
                         + \dot{\sigma}_t \, \boldsymbol{\epsilon},

    with :math:`\boldsymbol{\epsilon} \sim \mathcal{N}(0, I)` drawn only when the schedule adds noise. The time
    derivatives come from autograd.

    :param schedule: The coefficients :math:`\alpha_t`, :math:`\beta_t` and :math:`\sigma_t`.
    """

    def __init__(self, schedule: Schedule) -> None:
        self.schedule = schedule

    def sample(
        self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Draws :math:`\boldsymbol{x}_t` and its velocity :math:`\boldsymbol{u}_t` from one noise draw.

        :param t: Time, with values in :math:`[0, 1]`, broadcast against ``x0``.

        :param x0: The initial sample :math:`\boldsymbol{x}_0`.

        :param x1: The final sample :math:`\boldsymbol{x}_1`.

        :param generator: Random generator for the noise.

        :returns: The pair :math:`(\boldsymbol{x}_t, \boldsymbol{u}_t)`.
        """
        alpha, dalpha = self._value_and_dot(self.schedule.compute_alpha_t, t, x0)
        beta, dbeta = self._value_and_dot(self.schedule.compute_beta_t, t, x0)
        xt, ut = alpha * x0 + beta * x1, dalpha * x0 + dbeta * x1
        if self.schedule.compute_sigma_t(t) is None:
            return xt, ut
        noise = torch.randn(x1.shape, generator=generator, device=x1.device, dtype=x1.dtype)
        sigma, dsigma = self._value_and_dot(self.schedule.compute_sigma_t, t, x0)
        return xt + sigma * noise, ut + dsigma * noise

    @staticmethod
    def _value_and_dot(
        fn: Callable[[torch.Tensor], torch.Tensor], t: torch.Tensor, like: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value, grad_fn = torch.func.vjp(fn, t)
        return tuple(broadcast_to_target_shape(v, like.shape) for v in (value, grad_fn(torch.ones_like(value))[0]))
