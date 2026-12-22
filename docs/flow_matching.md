# Flow matching

This page states the math sckitflow implements and names the class behind each term.
Notation: $x_1$ is a target cell, $x_0$ is where its flow starts, $t \in [0, 1]$ is time and $c$ holds the
conditions.

## The model

A trained model moves a point $x_0$ at $t = 0$ to a cell $x_1$ at $t = 1$ by integrating an ODE

$$
\frac{\mathrm{d}x_t}{\mathrm{d}t} = v_\theta(t, x_t, c).
$$

| Term | Meaning | Implemented by |
| --- | --- | --- |
| $v_\theta$ | the velocity field, a neural network | {class}`~sckitflow.core.nn.fields.NeuralVelocity` |
| $x_0$ | Gaussian noise, or a source cell such as a control | {class}`~sckitflow.core.methods.IsotropicGaussianNoiseSamplerConfig`, the loader's `source_state` |
| $x_1$ | a target cell, read from `target_sample_rep` | {class}`~sckitflow.data.DataManagerConfig` |
| $c$ | what the cell's group and the cell itself are conditioned on | {class}`~sckitflow.data.conditions.GroupConditionConfig`, {class}`~sckitflow.data.conditions.TargetConditionConfig` |

Flow matching {cite:p}`Lipman_2023,Liu_2023,Albergo_2023` trains $v_\theta$ by regression, with no ODE solve
during training.

## Conditional probability paths

Fix one pair $(x_0, x_1)$. A probability path joins them through

$$
x_t = \alpha_t x_0 + \beta_t x_1 + \sigma_t \varepsilon,
\qquad \varepsilon \sim \mathcal{N}(0, I),
$$

with mean $\mu_t = \alpha_t x_0 + \beta_t x_1$. The velocity that moves along this path is

$$
u_t(x_t \mid x_0, x_1) = \dot\alpha_t x_0 + \dot\beta_t x_1 + \frac{\dot\sigma_t}{\sigma_t}\,(x_t - \mu_t).
$$

{meth}`~sckitflow.core.probability_paths.BasePath.compute_xt` draws $x_t$ and
{meth}`~sckitflow.core.probability_paths.BasePath.compute_ut` returns $u_t$. A path only defines $\alpha_t$,
$\beta_t$ and $\sigma_t$; the time derivatives come from autograd.

| Path | $\alpha_t$ | $\beta_t$ | $\sigma_t$ |
| --- | --- | --- | --- |
| {class}`~sckitflow.core.probability_paths.LinearPath` | $1 - t$ | $t$ | $\sigma\sqrt{t(1-t)}$ |
| {class}`~sckitflow.core.probability_paths.TrigPath` | $\cos(\tfrac{\pi}{2}t)$ | $\sin(\tfrac{\pi}{2}t)$ | $\sigma\sqrt{t(1-t)}$ |
| {class}`~sckitflow.core.probability_paths.EncDecPath` | $\cos^2(\pi t)$ for $t \le \tfrac12$, else $0$ | $0$ for $t \le \tfrac12$, else $\cos^2(\pi t)$ | $\sigma\sin^2(\pi t)$ |

The default is {class}`~sckitflow.core.probability_paths.LinearPathConfig` with $\sigma = 0$. Then
$x_t = (1 - t)x_0 + t x_1$ and $u_t = x_1 - x_0$: a straight line at constant speed.

## The training objective

The loss is the conditional flow matching objective

$$
\mathcal{L}(\theta) =
\mathbb{E}_{t \sim p(t),\ (x_0, x_1) \sim \pi,\ \varepsilon}
\big\lVert v_\theta(t, x_t, c) - u_t(x_t \mid x_0, x_1) \big\rVert^2 .
$$

Its gradient equals that of regressing on the marginal velocity, which is intractable
{cite:p}`Lipman_2023,Tong_2024`. So fitting the per-pair velocity learns the field that transports the whole
distribution.

| Term | Default | Set with |
| --- | --- | --- |
| $p(t)$ | $\mathcal{U}[0, 1)$ | `time_sampler`, {class}`~sckitflow.core.methods.UniformTimeSamplerConfig` |
| $\varepsilon$, noise $x_0$ | $\mathcal{N}(0, I)$ | `noise_sampler`, {class}`~sckitflow.core.methods.IsotropicGaussianNoiseSamplerConfig` |
| path | linear, $\sigma = 0$ | `probability_path`, {class}`~sckitflow.core.probability_paths.PathConfig` |
| $\pi$ | independent pairs | {class}`~sckitflow.core.methods.MatchedTrainingConfig`, see [Couplings](#couplings) |

All of these are fields of {class}`~sckitflow.core.methods.FlowMethodConfig`. One gradient step is
{meth}`~sckitflow.core.methods.CFMTraining.compute_loss`.

## Where $x_0$ comes from

The start of the flow depends on the data and on `generate_from_noise`.

1. **No sources.** $x_0 \sim \mathcal{N}(0, I)$. The model generates cells, as in {doc}`notebooks/try_cfm_toy`.
2. **Sources in the targets' space.** $x_0$ is a source cell, for example a control. The flow moves each control
   to a perturbed cell.
3. **Sources as a condition.** With `generate_from_noise=True`, $x_0$ is noise and the source cell enters
   $v_\theta$ through {attr}`~sckitflow.core.nn.fields.BaseNeuralFieldConfig.source_encoder`. This is
   required when the sources have their own feature space (`source_sample_rep`), as in GENOT
   {cite:p}`Klein_2023`.

## Couplings

A coupling $\pi$ decides which $x_0$ is paired with which $x_1$ inside a batch. Without one, rows are paired
at random, so $\pi = p_0 \otimes p_1$. {class}`~sckitflow.core.methods.MatchedTrainingConfig` solves an
optimal transport plan $P$ on every batch, then draws the pairs i.i.d. from $P$ with replacement. Pairing by
minibatch OT gives straighter paths and fewer solver steps {cite:p}`Tong_2024,Pooladian_2023`.

The linear couplings read `rep_lin` and use the squared Euclidean cost
$C_{ij} = \lVert a_i - b_j \rVert^2$, divided by its mean (`scale_cost`). With uniform weights $a, b$ and
$U(a, b)$ the plans with those marginals:

| Coupling | Problem | Config |
| --- | --- | --- |
| independent | $P = a b^\top$ | {class}`~sckitflow.core.coupling.IndependentCouplingConfig` |
| exact OT | $\min_{P \in U(a,b)} \langle C, P \rangle$ | {class}`~sckitflow.core.coupling.ExactCouplingConfig` |
| entropic OT {cite:p}`Cuturi_2013` | $\min_{P \in U(a,b)} \langle C, P \rangle + \varepsilon \sum_{ij} P_{ij}\log P_{ij}$ | {class}`~sckitflow.core.coupling.SinkhornCouplingConfig`, $\varepsilon$ = `reg` |
| unbalanced {cite:p}`Chizat_2018` | entropic OT with the marginal constraints replaced by $\tau\,\mathrm{KL}(P\mathbf{1} \Vert a) + \tau\,\mathrm{KL}(P^\top\mathbf{1} \Vert b)$ | {class}`~sckitflow.core.coupling.UnbalancedCouplingConfig`, $\tau$ = `reg_m` |
| partial | entropic OT that moves only mass $m$, with $P\mathbf{1} \le a$, $P^\top\mathbf{1} \le b$ | {class}`~sckitflow.core.coupling.PartialCouplingConfig` |

When source and target live in different spaces, a cost between them does not exist. Gromov-Wasserstein
{cite:p}`Peyre_2016` compares distances within each space instead. With $D^s$ the pairwise distances of
`source_rep_quad` and $D^t$ those of `target_rep_quad`:

$$
\min_{P \in U(a,b)} \sum_{ijkl} \big(D^s_{ik} - D^t_{jl}\big)^2 P_{ij} P_{kl} + \varepsilon \sum_{ij} P_{ij}\log P_{ij}.
$$

| Coupling | Config |
| --- | --- |
| Gromov-Wasserstein | {class}`~sckitflow.core.coupling.GromovWassersteinCouplingConfig` |
| fused Gromov-Wasserstein {cite:p}`Vayer_2019`: $(1 - \alpha)$ times the linear term on `rep_lin` plus $\alpha$ times the quadratic term | {class}`~sckitflow.core.coupling.FusedGromovWassersteinCouplingConfig` |

{class}`~sckitflow.core.methods.Matcher` runs the coupling. If a plan is non-finite or all zero, the batch is
paired at random and the metric `coupling_fallback` is 1.

## Conditions

$c$ collects everything $v_\theta$ reads besides $t$ and $x$. {doc}`data_format` explains where each part
comes from.

| Part | Shape per batch | Encoded by |
| --- | --- | --- |
| group conditions, one set per batch | $(1, \text{slots}, d)$ | {class}`~sckitflow.core.nn.blocks.SetEncoder` with a pooling layer |
| per-cell conditions of targets or sources | $(B, d)$ | {class}`~sckitflow.core.nn.blocks.SetEncoder` |
| the source cell, when generating from noise | $(B, D_\text{src})$ | `source_encoder` |

The field encodes time, state and conditions, joins them in a conditioning layer and decodes a velocity:

$$
v_\theta(t, x, c) = \mathrm{dec}\big(\mathrm{cond}(\phi_t(t), \phi_x(x), \phi_c(c))\big).
$$

The conditioning layer is {class}`~sckitflow.core.nn.blocks.ConcatConditioning` by default. FiLM
{class}`~sckitflow.core.nn.blocks.FiLMConditioning` scales and shifts the state features by functions of the
condition. {class}`~sckitflow.core.nn.blocks.AdaLNZeroConditioning` and
{class}`~sckitflow.core.nn.blocks.ResNetConditioning` are the other options.

## Inference

{class}`~sckitflow.core.methods.ODEInference` draws $x_0$, then integrates the ODE from $t = 0$ to $t = 1$ on
`n_steps` evenly spaced points with torchdiffeq {cite:p}`Chen_2018`. The integrator is `solver_kwargs["method"]`,
Euler by default. With `n_samples` above one, each cell gets several samples; the prediction's `X` is their
mean and every sample is kept in `obsm["raw_samples"]`.
