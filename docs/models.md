# Models: configs and math

Every model here trains a velocity field $v_\theta$ on one affine path,

$$
x_t = \alpha_t x_0 + \beta_t x_1 + \sigma_t \varepsilon, \qquad
u_t = \dot\alpha_t x_0 + \dot\beta_t x_1 + \dot\sigma_t \varepsilon, \qquad
\mathcal L = \mathbb E \,\lVert v_\theta(t, x_t) - u_t \rVert^2,
$$

with $t \sim \mathcal U[0, 1]$, $\varepsilon \sim \mathcal N(0, I)$, $x_1$ a target cell and $S$ the source cell paired
with it. Prediction integrates $\dot x = v_\theta(t, x)$ from $t = 0$ to $1$, starting from `path.initial_distribution`,
the law of $x_t$ at $t = 0$.

| Term | Set by |
| --- | --- |
| $x_0$ | `flow.path.start`: `sckitflow.start.source` gives $S$, or $S + \sigma z$ with `sigma`; `sckitflow.start.noise` gives $z \sim \mathcal N(0, I)$ |
| $\alpha_t, \beta_t$ | `flow.path.interpolant`: `sckitflow.interpolant.linear` ($1 - t$, $t$) or `sckitflow.interpolant.trig` ($\cos\tfrac{\pi t}{2}$, $\sin\tfrac{\pi t}{2}$) |
| $\sigma_t$ | `flow.path.noise`: none ($0$), `sckitflow.path_noise.bridge` ($\sigma\sqrt{t(1-t)}$) or `sckitflow.path_noise.constant` ($\sigma$) |
| pairs $(S, x_1)$ | `training.coupling` of `sckitflow.training_method.matched`; without source cells it pairs $x_0$ with $x_1$ |
| $v_\theta$ sees $S$ | `flow.source_role: condition`, or `start` with a noisy start, and a `source_encoder` on the field |

Each example below gives the `flow` and `training` of a `ModelConfig` spec. The rest is as in
[`configs/cellflow.yaml`](configs/cellflow.yaml). With `source_role: none`, leave out `data.source`.

## Flow matching from noise

Rectified flow, first rectification ([Liu et al. 2022](https://arxiv.org/abs/2209.03003)), and I-CFM with
$\sigma = 0$ ([Tong et al. 2023](https://arxiv.org/abs/2302.00482)). Reflow is not supported.

$$x_0 = z, \qquad x_t = (1 - t) z + t x_1, \qquad u_t = x_1 - z$$

```yaml
flow:
  type: sckitflow.flow
  source_role: none
  path: {type: sckitflow.path.affine, start: {type: sckitflow.start.noise}}
training: {type: sckitflow.training_method.cfm}
```

## Flow matching, optimal transport path

The conditional OT path of [Lipman et al. 2023](https://arxiv.org/abs/2210.02747). The target is blurred by
$\sigma_{\min}$.

$$x_t = \big(1 - (1 - \sigma_{\min}) t\big) z + t x_1, \qquad u_t = x_1 - (1 - \sigma_{\min}) z$$

```yaml
flow:
  type: sckitflow.flow
  source_role: none
  path: {type: sckitflow.path.gaussian_bridge, sigma: 0.0, sigma_min: 0.01}
training: {type: sckitflow.training_method.cfm}
```

## I-CFM

Independent pairs with a constant noise width ([Tong et al. 2023](https://arxiv.org/abs/2302.00482), Eq. 14-15). The
marginals at both ends are blurred by $\sigma$ (Prop. 3.3), so prediction starts from $x_0 + \sigma\varepsilon$.

$$x_t = (1 - t) x_0 + t x_1 + \sigma \varepsilon, \qquad u_t = x_1 - x_0$$

```yaml
flow:
  type: sckitflow.flow
  source_role: none
  path:
    type: sckitflow.path.affine
    start: {type: sckitflow.start.noise}
    noise: {type: sckitflow.path_noise.constant, sigma: 0.1}
training: {type: sckitflow.training_method.cfm}
```

Between two populations of cells, start from the source and pair at random:

```yaml
flow:
  type: sckitflow.flow
  source_role: start
  path:
    type: sckitflow.path.affine
    start: {type: sckitflow.start.source}
    noise: {type: sckitflow.path_noise.constant, sigma: 0.1}
training:
  type: sckitflow.training_method.matched
  coupling: {type: sckitflow.coupling.independent}
  method: {type: sckitflow.training_method.cfm}
```

## OT-CFM

Source and target cells paired by minibatch OT ([Tong et al. 2023](https://arxiv.org/abs/2302.00482), Eq. 17). The
coupling needs `data.rep_lin`. Add `noise: {type: sckitflow.path_noise.constant, sigma: ...}` for $\sigma > 0$.

$$(S, x_1) \sim \pi_{\mathrm{OT}}, \qquad x_t = (1 - t) S + t x_1, \qquad u_t = x_1 - S$$

```yaml
flow:
  type: sckitflow.flow
  source_role: start
  path: {type: sckitflow.path.affine, start: {type: sckitflow.start.source}}
training:
  type: sckitflow.training_method.matched
  coupling: {type: sckitflow.coupling.pot.exact}
  method: {type: sckitflow.training_method.cfm}
```

## OT-CFM from noise

Noise paired with the target by minibatch OT on the state, OT-CFM from a Gaussian
([Tong et al. 2023](https://arxiv.org/abs/2302.00482), Prop. 3.4) and multisample flow matching
([Pooladian et al. 2023](https://arxiv.org/abs/2304.14772)). The marginals do not change, so prediction starts from
$\mathcal N(0, I)$.

$$z \sim \mathcal N(0, I), \qquad (z, x_1) \sim \pi_{\mathrm{OT}}, \qquad x_t = (1 - t) z + t x_1$$

```yaml
flow:
  type: sckitflow.flow
  source_role: none
  path: {type: sckitflow.path.affine, start: {type: sckitflow.start.noise}}
training:
  type: sckitflow.training_method.matched
  coupling: {type: sckitflow.coupling.pot.exact}
  method: {type: sckitflow.training_method.cfm}
```

## SB-CFM

A Brownian bridge between cells paired by entropic OT with $\varepsilon = 2\sigma^2$
([Tong et al. 2023](https://arxiv.org/abs/2302.00482), Eq. 19-21). `scale_cost: 1.0` keeps the squared Euclidean
cost unscaled. Nothing ties `reg` to the noise `sigma`; keep them consistent by hand.

$$
(S, x_1) \sim \pi_{2\sigma^2}, \qquad
x_t = (1 - t) S + t x_1 + \sigma \sqrt{t(1 - t)} \, \varepsilon, \qquad
u_t = x_1 - S + \sigma \frac{1 - 2t}{2\sqrt{t(1 - t)}} \, \varepsilon
$$

```yaml
flow:
  type: sckitflow.flow
  source_role: start
  path:
    type: sckitflow.path.affine
    start: {type: sckitflow.start.source}
    noise: {type: sckitflow.path_noise.bridge, sigma: 0.5}
training:
  type: sckitflow.training_method.matched
  coupling: {type: sckitflow.coupling.pot.sinkhorn, reg: 0.5, scale_cost: 1.0}
  method: {type: sckitflow.training_method.cfm}
```

## CellFlow

OT-CFM with an entropic coupling, conditioned on the perturbation
([CellFlow](https://github.com/theislab/CellFlow)). The full spec is [`configs/cellflow.yaml`](configs/cellflow.yaml).
CellFlow's `probability_path={"constant_noise": sigma}` is `noise: {type: sckitflow.path_noise.constant}`, and
`{"bridge": sigma}` is `noise: {type: sckitflow.path_noise.bridge}`. Its default, `constant_noise` of $0$, is no noise.

$$(S, x_1) \sim \pi_{\varepsilon}, \qquad x_t = (1 - t) S + t x_1, \qquad v_\theta(t, x_t \mid c)$$

```yaml
flow:
  type: sckitflow.flow
  source_role: start
  path: {type: sckitflow.path.affine, start: {type: sckitflow.start.source}}
training:
  type: sckitflow.training_method.matched
  coupling: {type: sckitflow.coupling.pot.sinkhorn, reg: 0.5}
  method: {type: sckitflow.training_method.cfm}
```

## GENOT

Generation from noise with the field conditioned on the source cell, paired by entropic Gromov-Wasserstein across
spaces ([Klein et al. 2023](https://arxiv.org/abs/2310.09254)). The field needs a `source_encoder`, and the coupling
needs `data.source_rep_quad` and `data.target_rep_quad`. Within one space, use `sckitflow.coupling.pot.sinkhorn`.

$$(S, x_1) \sim \pi_{\mathrm{GW}, \varepsilon}, \qquad x_t = (1 - t) z + t x_1, \qquad v_\theta(t, x_t \mid S)$$

```yaml
flow:
  type: sckitflow.flow
  source_role: condition
  path: {type: sckitflow.path.affine, start: {type: sckitflow.start.noise}}
training:
  type: sckitflow.training_method.matched
  coupling: {type: sckitflow.coupling.pot.gromov_wasserstein, epsilon: 1.0}
  method: {type: sckitflow.training_method.cfm}
```

## Stochastic interpolants

The trigonometric interpolant of [Albergo & Vanden-Eijnden 2022](https://arxiv.org/abs/2209.15571):

$$x_t = \cos\tfrac{\pi t}{2} \, z + \sin\tfrac{\pi t}{2} \, x_1$$

```yaml
flow:
  type: sckitflow.flow
  source_role: none
  path:
    type: sckitflow.path.affine
    start: {type: sckitflow.start.noise}
    interpolant: {type: sckitflow.interpolant.trig}
training: {type: sckitflow.training_method.cfm}
```

A latent term $\gamma_t z'$ with $\gamma_t = \sigma\sqrt{t(1-t)}$
([Albergo, Boffi & Vanden-Eijnden 2023](https://arxiv.org/abs/2303.08797)). Sampling stays an ODE; the SDE with a
learned score is not supported.

$$x_t = (1 - t) x_0 + t x_1 + \sigma\sqrt{t(1 - t)} \, z'$$

```yaml
flow:
  type: sckitflow.flow
  source_role: none
  path:
    type: sckitflow.path.affine
    start: {type: sckitflow.start.noise}
    noise: {type: sckitflow.path_noise.bridge, sigma: 0.5}
training: {type: sckitflow.training_method.cfm}
```

The encoder-decoder interpolant of the same paper collapses the source into noise at $t = \tfrac12$ and expands it
into the target. The coupling has no effect on its law, so pairs are random.

$$
x_t = \cos^2(\pi t) \big([t \le \tfrac12] \, S + [t > \tfrac12] \, x_1\big) + \sigma \sin^2(\pi t) \, \varepsilon
$$

```yaml
flow:
  type: sckitflow.flow
  source_role: start
  path: {type: sckitflow.path.enc_dec, sigma: 0.5, start: {type: sckitflow.start.source}}
training:
  type: sckitflow.training_method.matched
  coupling: {type: sckitflow.coupling.independent}
  method: {type: sckitflow.training_method.cfm}
```

## Noisy Brownian bridge

From standard normal noise independent of the target, $x_t$ has the law of the noisy Brownian bridge (Antipov et al.
2026, Table 3), from one Gaussian draw instead of two. With $\sigma_{\min} = 0$ it has the law of the latent-term
interpolant above. Noise paired with the target, as in OT-CFM from noise, keeps the endpoints but not this law. A positive
$\sigma_{\min}$ keeps the end velocity finite and blurs the target by $\sigma_{\min}$.

$$x_t = t x_1 + \sqrt{(1 - t + \sigma_{\min} t)^2 + \sigma^2 t (1 - t)} \; z$$

```yaml
flow:
  type: sckitflow.flow
  source_role: none
  path: {type: sckitflow.path.gaussian_bridge, sigma: 0.5, sigma_min: 0.01}
training: {type: sckitflow.training_method.cfm}
```

## Data-dependent couplings

A noisy copy of the source cell as the start, with the field also seeing the source
([Albergo et al. 2023](https://arxiv.org/abs/2310.03725)), for $m$ the identity and isotropic noise. Pairs come from
OT between unpaired cells instead of a known corruption of $x_1$. The field needs a `source_encoder`. Each cell gives
`n_samples` predictions.

$$x_0 = S + \sigma z, \qquad x_t = (1 - t) x_0 + t x_1, \qquad v_\theta(t, x_t \mid S)$$

```yaml
flow:
  type: sckitflow.flow
  source_role: start
  path: {type: sckitflow.path.affine, start: {type: sckitflow.start.source, sigma: 0.1}}
training:
  type: sckitflow.training_method.matched
  coupling: {type: sckitflow.coupling.pot.sinkhorn, reg: 0.5}
  method: {type: sckitflow.training_method.cfm}
```
