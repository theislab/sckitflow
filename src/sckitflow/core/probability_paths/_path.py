import abc
from collections.abc import Callable

import torch

from sckitflow.core._utils import broadcast_to_target_shape
from sckitflow.core.probability_paths._interpolants import Interpolant, PathNoise, _EncDecInterpolant, _SineNoise
from sckitflow.core.probability_paths._starts import Start

__all__ = ["ProbabilityPath", "AffinePath", "EncDecPath"]


class ProbabilityPath(abc.ABC):
    r"""Conditional probability path :math:`p_t(\boldsymbol{x}_t | \boldsymbol{x}_0, \boldsymbol{x}_1)`.

    :param start: Where :math:`\boldsymbol{x}_0` comes from: the source cell
        (:class:`~sckitflow.core.probability_paths.SourceStart`) or noise
        (:class:`~sckitflow.core.probability_paths.NoiseStart`). Training and prediction draw it the same way.
    """

    def __init__(self, *, start: Start) -> None:
        self.start = start

    @property
    def initial_distribution(self) -> Start:
        r"""Distribution of :math:`\boldsymbol{x}_t` at :math:`t = 0`, where prediction starts."""
        return self.start

    @abc.abstractmethod
    def sample(
        self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        r"""Draws :math:`\boldsymbol{x}_t` and its velocity :math:`\boldsymbol{u}_t`.

        :param t: Time, with values in :math:`[0, 1]`, broadcast against ``x0``.

        :param x0: The initial sample :math:`\boldsymbol{x}_0`.

        :param x1: The final sample :math:`\boldsymbol{x}_1`.

        :param generator: Random generator for any noise.

        :returns: The pair :math:`(\boldsymbol{x}_t, \boldsymbol{u}_t)`.
        """


class AffinePath(ProbabilityPath):
    r"""Path of an interpolant, with optional noise.

    Affine means that at each time :math:`\boldsymbol{x}_t` is a linear combination of :math:`\boldsymbol{x}_0`,
    :math:`\boldsymbol{x}_1` and :math:`\boldsymbol{\epsilon}` with scalar coefficients. The coefficients can be any
    functions of :math:`t`; a path where the data enter nonlinearly is not affine.

    .. math::

        \boldsymbol{x}_t = \alpha_t \, \boldsymbol{x}_0
                         + \beta_t \, \boldsymbol{x}_1
                         + \sigma_t \, \boldsymbol{\epsilon},
        \qquad
        \boldsymbol{u}_t = \dot{\alpha}_t \, \boldsymbol{x}_0
                         + \dot{\beta}_t \, \boldsymbol{x}_1
                         + \dot{\sigma}_t \, \boldsymbol{\epsilon},

    with :math:`\boldsymbol{\epsilon} \sim \mathcal{N}(0, I)`. Without ``noise`` the last terms are dropped and
    nothing is drawn. The time derivatives come from autograd.

    :param interpolant: The coefficients :math:`\alpha_t` and :math:`\beta_t`.

    :param noise: The scale :math:`\sigma_t`, or ``None`` for no noise.

    :param start: Where :math:`\boldsymbol{x}_0` comes from.
    """

    def __init__(self, interpolant: Interpolant, noise: PathNoise | None = None, *, start: Start) -> None:
        super().__init__(start=start)
        self.interpolant = interpolant
        self.noise = noise

    def sample(
        self, t: torch.Tensor, x0: torch.Tensor, x1: torch.Tensor, *, generator: torch.Generator
    ) -> tuple[torch.Tensor, torch.Tensor]:
        alpha, dalpha = self._value_and_dot(self.interpolant.compute_alpha_t, t, x0.shape)
        beta, dbeta = self._value_and_dot(self.interpolant.compute_beta_t, t, x0.shape)
        xt, ut = alpha * x0 + beta * x1, dalpha * x0 + dbeta * x1
        if self.noise is None:
            return xt, ut
        eps = torch.randn(x1.shape, generator=generator, device=x1.device, dtype=x1.dtype)
        sigma, dsigma = self._value_and_dot(self.noise.compute_sigma_t, t, x0.shape)
        return xt + sigma * eps, ut + dsigma * eps

    @property
    def initial_distribution(self) -> Start:
        r"""Distribution of :math:`\boldsymbol{x}_t` at :math:`t = 0`: the start, plus :math:`\sigma_0 \boldsymbol{\epsilon}` if :math:`\sigma_0 > 0`."""
        sigma = 0.0 if self.noise is None else float(self.noise.compute_sigma_t(torch.zeros((), dtype=torch.float64)))
        return self.start if sigma == 0 else self.start.with_noise(sigma)

    @staticmethod
    def _value_and_dot(
        fn: Callable[[torch.Tensor], torch.Tensor], t: torch.Tensor, shape: torch.Size
    ) -> tuple[torch.Tensor, torch.Tensor]:
        value, grad_fn = torch.func.vjp(fn, t)
        return tuple(broadcast_to_target_shape(v, shape) for v in (value, grad_fn(torch.ones_like(value))[0]))


class EncDecPath(AffinePath):
    r"""Encoder/decoder path: collapse :math:`\boldsymbol{x}_0` into noise, then expand it towards :math:`\boldsymbol{x}_1`.

    .. math::

        \alpha_t = \cos^2(\pi t) \, [t \le \tfrac{1}{2}],
        \qquad
        \beta_t = \cos^2(\pi t) \, [t > \tfrac{1}{2}],
        \qquad
        \sigma_t = \sigma \sin^2(\pi t).

    At :math:`t = \tfrac{1}{2}` only the noise is left, so ``sigma`` must be positive.
    """

    def __init__(self, sigma: float, *, start: Start) -> None:
        super().__init__(_EncDecInterpolant(), _SineNoise(sigma), start=start)
