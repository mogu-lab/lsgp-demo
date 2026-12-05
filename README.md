# Latent Similarity Gaussian Processes

Code accompanying the paper:

**Latent Similarity Gaussian Processes: A Theory-Grounded Approach to Personalized Suicide-Risk Forecasting for Clinical Decision-Support**<br>
[Yaniv Yacoby](https://yanivyacoby.github.io/), Weiwei Pan, Hope Neveux, Taylor C. McGuire, Franchesca Castro-Ramirez, Anushka R. Patel, Matthew K. Nock

> **Abstract.** Forecasting suicide attempts is challenging due to low base rates and the heterogeneity of pathways to risk. We present Latent Similarity Gaussian Processes (LSGPs), which embed patients in a continuous latent space to jointly model inter-patient similarity and forecast risk. By selectively drawing information from latent neighbors, LSGPs better capture individualized risk trajectories, generalizing nomothetic (pooled) and idiographic (per-patient) frameworks and, as a model class, hierarchical (mixed-effects) models. Our contributions are: (1) an identifiable two-channel Similarity Kernel; (2) proof that, under stated conditions, factorized (mean-field) variational inference penalizes personalization by a coupling gap that vanishes only at the nomothetic model, along with a fix; and (3) results on intensive longitudinal data of affect and suicidal thoughts and behaviors, demonstrating that LSGPs outperform nomothetic, idiographic, and hierarchical baselines in next-week risk forecasting, with the largest gains in forecasting first-occurrence suicide-related events.

## About this repository

This repository contains the implementation of LSGPs used in the paper and a notebook working through the paper's low-prevalence synthetic experiment.


## Contents

```
lsgp/                         the LSGP package
  sparse_polya_gamma_model.py   the Pólya-Gamma LSGPs: structured q(U|Z) and factorized q(U)
  sparse_variational_model.py   the sparse variational LSGP
  model.py                      the shared base class: fitting, prediction, learned similarity
  kernels.py                    input kernels K^x and patient-similarity kernels K^z
  variational_family.py         code posteriors q(z) and, for the sparse variational model, q(U|Z)
  set_encoder.py                the DeepSet encoder behind the amortized posteriors
  inducing_points.py            inducing points
  mean_function.py              GP prior means
  svi.py                        the optimization loop (NumPyro SVI with a NaN retry)
hemisphere.py                 the synthetic "Hemisphere" cohorts and their blocked-temporal split
metrics.py                    per-patient AP, log-likelihood, collapse (MODS), similarity recovery
example.ipynb                 the example notebook
hemisphere_experiment.py      the paper's full low-prevalence experiment (360 fits)
```

## Installation

Create a virtual environment and install the requirements into it:

```bash
python -m venv .venv
source .venv/bin/activate        # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

Run everything from the repository root, so that `import lsgp` finds the package. This installs JAX for CPU. For a GPU, install the matching `jax[cuda12]` wheel first (see the [JAX installation guide](https://docs.jax.dev/en/latest/installation.html)).

## Using LSGPs on your own data

**Data format.** The models take a pandas DataFrame `X` whose first column, `ppt_id`, holds integer patient ids $0, \dots, P-1$, followed by the features, and a Series `y` of binary labels. The models are transductive: every patient needs at least one training row, and forecasts are made for patients seen in training. Scale the features to $[0, 1]$ on the training rows, which the settings below assume.

**Fitting the paper's model.** This builds and fits the structured PG-LSGP with the settings of the paper:

```python
import jax.random as jr
import numpyro.distributions.constraints as C
from lsgp import (AmortizedZPosterior, ConstantMean, DeepSet, InducingPoints, LSGP,
                  SparsePolyaGammaLSGP, kernel_initialization)

num_patients, num_features = X_train["ppt_id"].nunique(), X_train.shape[1] - 1

# K = K^x(x, x') * K^z(z, z'): linear on the features, ARD on 1-D patient codes.
kernel = kernel_initialization("linear_x", "ard_z", Dx=num_features, Dz=1, key=jr.PRNGKey(0))
model = SparsePolyaGammaLSGP(
    kernel,
    InducingPoints(100, x_constraint=C.unit_interval),
    total_num_patients=num_patients,
    seed=0,
    q_z=AmortizedZPosterior(lambda i, o, k: DeepSet(i, 64, 2, o, k), center_inputs=True),
    mean_fn=ConstantMean(),
)
losses = model.fit(jr.PRNGKey(0), X_train, y_train, learning_rate=0.01, num_steps=6000,
                   num_mc_samples=3, num_cavi_steps=15)

prob = model.predict_proba(jr.PRNGKey(1), X_test)      # P(y = 1) for each test row
A = model.compute_adjacency_matrix(jr.PRNGKey(2))       # (P, P) learned patient similarity
model.save("model.pkl")
model = LSGP.load("model.pkl")
```

`model.predictive_logits` returns the Monte Carlo logit draws, from which `model.proba_from_logits` and `model.row_log_likelihood_from_logits` give probabilities and per-row log-likelihoods without a second predictive pass. `model.avg_log_likelihood` gives the mean held-out log-likelihood directly.

**Options.**

- **Models:**
  - `SparsePolyaGammaLSGP`: the structured $q(U \mid Z)$, in closed form by Pólya-Gamma augmentation (the paper's model).
  - `DecoupledPolyaGammaLSGP`: the factorized $q(U)$ under the same bound, for comparison. With `q_u_cavi_samples=J` it uses the closed-form optimum averaged over $J$ code draws (the paper uses $J = 64$); with `0`, a free $q(U)$ trained by gradient steps.
  - `SparseVariationalLSGP`: the sparse variational LSGP, with `q_u=MeanFieldUPosterior()` (factorized) or `q_u=AmortizedUPosterior(...)` (structured).
- **Input kernel** `kernel_x`: `linear_x`, `ard_x`, `arccos_x` or `nn_erf_x`.
- **Patient-similarity kernel** `kernel_z`: `ard_z`, `warped_z` (ARD after a learned monotone warp of the codes) or `constant_z` (similarity switched off, giving a shared GP). An `amp_` prefix (e.g. `amp_ard_z`) adds a learned per-patient amplitude.
- **Code posterior** `q_z`: `AmortizedZPosterior` (an encoder over each patient's surveys) or `MeanFieldZPosterior` (free per-patient parameters, the default). Increase `Dz` in `kernel_initialization` for higher-dimensional codes.
- **Prior mean** `mean_fn`: `ConstantMean` (an intercept, started at the base-rate logit), `LinearMean` (the default) or `ZeroMean`.

## Reproducing the synthetic experiment

Open `example.ipynb`. It works through one cohort (28 patients, 128 surveys each), a setting in which the paper found a large difference between the two families. It fits both models from three restarts with lighter settings than the paper (1,500 steps, $J = 3$; about 30 minutes on a CPU) and keeps the restart with the best validation log-likelihood. To re-run all 360 fits (36 cohorts × 2 variants × 5 restarts, 6,000 steps each), run

```bash
python hemisphere_experiment.py --results results
```

A GPU is recommended: the factorized model with $J = 64$ code draws may take hours per fit on a CPU. Fits are cached as JSON under `results/`, named by cohort, variant, restart and fit settings, so the sweep can be interrupted and resumed (or split across processes by calling `run_grid` on disjoint parts of the grid from Python), and fits made with different settings (e.g. `--quick`) never stand in for the paper's. `--quick` runs a short check on two cohorts.

## Relation to the paper's implementation

The package is the paper's implementation with unused features removed. Its synthetic cohorts and data splits are identical to the paper's, and fits made with it follow the paper's runs: on the 28-patient, 128-survey cohort, the training losses of both the structured and the factorized model matched the paper's saved runs for the same seed to within $10^{-5}$ over the first 200 steps (the remaining differences are floating-point rounding between hardware).
