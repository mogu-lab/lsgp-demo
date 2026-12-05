from argparse import Namespace

import jax
import jax.numpy as jnp
import jax.nn as jnn
import jax.random as jrandom

# float64 is required for the Cholesky / SVGP math to stay well-conditioned.
# kernels.py sets this too; declare it here as well so
# the main model module doesn't rely on an import side effect.
jax.config.update('jax_enable_x64', True)

import chex
import numpyro
import numpyro.distributions as D
from numpyro.distributions.kl import kl_divergence

from .kernels import *
from .variational_family import (
    ZPosterior,
    UPosterior,
    MeanFieldZPosterior,
    MeanFieldUPosterior,
    kl_or_mc,   # noqa: F401  (re-exported)
)
from .model import LSGP
from .mean_function import LinearMean


def effective_subsample_size(batch_size, n):
    # numpyro.plate warns ("subsample_size does not match len(subsample)") and
    # silently falls back to using all n points (mis-scaling the plate density)
    # whenever subsample_size > n. Disable subsampling when a batch would cover
    # the whole population, and never request more than n.
    if batch_size is None or batch_size >= n:
        return None
    return batch_size


# kl_or_mc (analytic KL when numpyro has a registered pair, else single-sample MC)
# is defined in variational_family.py and imported above.


def _kl_q_u_against_factor(q_u_mean, q_u_cov, L_fac, M):
    """``KL[N(μ, Σ) || N(0, K)]`` with ``K = L_fac · L_facᵀ``, evaluated through
    the inducing-point factor's solves and log-determinant.

    Identical (closed form) to ``kl_divergence(q_u, MVN(covariance_matrix=K_mm))``."""
    Kinv_Sigma = L_fac.solve_T(L_fac.solve(q_u_cov))          # K⁻¹ Σ   (M, M)
    Kinv_mu = L_fac.solve_T(L_fac.solve(q_u_mean))            # K⁻¹ μ   (M,)
    trace_term = jnp.trace(Kinv_Sigma)
    quad = q_u_mean @ Kinv_mu
    logdet_K = 2.0 * L_fac.log_diagonal_sum()                 # log|K|  (exact)
    logdet_S = jnp.linalg.slogdet(q_u_cov)[1]                 # log|Σ|
    return 0.5 * (logdet_K - logdet_S - M + trace_term + quad)


class SparseVariationalLSGP(LSGP):
    '''
    Sparse-variational Latent-Similarity GP classifier (Hang et al.,
    arXiv:2511.18199). The sparse-variational GP layer implements Eq. 21 of
    Hensman et al. (https://arxiv.org/pdf/1411.2005) with an MC estimate of the
    expected log-likelihood.

    Constructor arguments
    ---------------------
    kernel             : a ``JointKernel`` (build one with ``kernel_initialization``); the
                         feature and code dimensions are read from it.
    Ni                 : number of inducing points M, or an ``InducingPoints`` instance.
    total_num_patients : number of patients (one latent code z_n each).
    seed               : PRNG seed for kernel / parameter initialization.
    jitter             : diagonal jitter added to kernel / covariance matrices.
                         (Inference hyperparameters -- learning_rate, num_steps,
                         num_mc_samples -- are `fit` arguments.)
    q_z                : the per-patient latent-code posterior q(z), a `ZPosterior`
                         (see `variational_family.py`). Defaults to `MeanFieldZPosterior()`
                         (free mean-field q(z_n)); pass `AmortizedZPosterior(enc)` to
                         amortize q(z_n | X_n, Y_n) over each patient's observations.
    q_u                : the inducing-output posterior q(U | Z), an `UPosterior`
                         (SV-specific). Defaults to `MeanFieldUPosterior()` (the paper's
                         free full-cov q(U)); pass `AmortizedUPosterior(enc, rank=...)`
                         for an amortized, z-dependent q(U | Z). The chosen families' own
                         constructors carry their hyperparameters (encoder width / depth,
                         q(U) covariance rank).
    '''

    def __init__(
            self,
            kernel,
            Ni,
            total_num_patients,
            seed,
            jitter=1e-6,
            q_z=None,
            q_u=None,
            mean_fn=None,
    ):
        super().__init__(kernel, Ni, total_num_patients, seed, jitter=jitter)

        # Pluggable variational factors: q(z) (shared with every model) and q(U|Z)
        # (SV-specific). Both default to the paper's mean-field families. Inject the
        # shared model dimensions (read off the kernel by super) before any trace runs.
        if q_z is None:
            q_z = MeanFieldZPosterior()
        elif not isinstance(q_z, ZPosterior):
            raise TypeError('q_z must be a ZPosterior instance.')
        if q_u is None:
            q_u = MeanFieldUPosterior()
        elif not isinstance(q_u, UPosterior):
            raise TypeError('q_u must be a UPosterior instance.')

        configure = dict(
            n_patients=total_num_patients, Ni=self.Ni, Dx=self.Dx, Dz=self.Dz,
            seed=seed, jitter=jitter,
        )
        self.q_z = q_z.configure(**configure)
        self.q_u = q_u.configure(**configure)
        # GP mean function m(x): a per-row logit offset (f = m(x) + g), added to E[f] in the
        # ELBO reconstruction and the predictive. Default LinearMean; mean_fn=ZeroMean() gives a
        # zero-mean GP. LSGP.fit hands it the training rows for its optional warm start.
        self.mean_fn = (mean_fn or LinearMean()).configure(self.Dx, self.Dz, seed)

    def fit(self, *args, num_mc_samples=50, **kwargs):
        """Same as :meth:`LSGP.fit`, but defaults ``num_mc_samples`` to 50: the
        SV-LSGP ELBO reconstructs ``q(f|u)`` by Monte Carlo, so it wants more
        f-samples per step than the base default. All other arguments forward to
        ``LSGP.fit``."""
        return super().fit(*args, num_mc_samples=num_mc_samples, **kwargs)

    def _get_shared(self, key_z=None):
        kernel_hyperparameters = self.get_kernel_hyperparameters()
        ip_params = self.inducing_points.numpyro_params()
        Kii, L_fac = self.inducing_points.Kmm_and_L(
            ip_params, self.kernel_fn, kernel_hyperparameters, self.jitter
        )

        # Delegate the variational factors q(U, Z) = q(U | Z) q(Z) to the pluggable
        # families. q(Z) and its prior come first (its params registered in-trace),
        # then the codes are drawn (a direct rsample for the ELBO, a sample site for
        # Predictive), then the inducing-output posterior q(U | Z), which may depend
        # on the drawn z.
        q_z_params = self.q_z.numpyro_params()
        p_z = self.get_p_z()
        # Draw the codes z through the SAME two ZPosterior hooks the PG model uses, rather
        # than reimplementing them here: `sample_and_kl` on the ELBO path (a reparameterized
        # draw plus the scalar KL[q(z)||p(z)], so the pathwise gradient flows to q(Z)'s
        # params with no sample site), `predictive_codes` on the prediction path (a
        # numpyro.sample('z') site so Predictive resamples the codes).
        if key_z is not None:
            z, kl_z = self.q_z.sample_and_kl(q_z_params, p_z, key_z)
        else:
            z, kl_z = self.q_z.predictive_codes(q_z_params), None
        chex.assert_shape(z, (self.total_num_patients, self.Dz))
        u = self.q_u.get_q_u(z)
        q_u, q_u_mean, q_u_cov = u.q_u, u.q_u_mean, u.q_u_cov

        # GP mean-function params (registered in-trace); applied per row to the x-block below.
        mean_params = self.mean_fn.numpyro_params()

        return Namespace(
            kernel_hyperparameters=kernel_hyperparameters,
            ip_params=ip_params,
            Kii=Kii,
            L_fac=L_fac,
            p_z=p_z,
            kl_z=kl_z,      # scalar KL[q(z)||p(z)] on the ELBO path; None under Predictive
            z=z,
            q_u=q_u,
            q_u_mean=q_u_mean,
            q_u_cov=q_u_cov,
            mean_params=mean_params,
        )

    def _predictive(self, X, y=None, independent=True):
        assert(isinstance(X, jax.Array))        
        chex.assert_rank(X, 2)
        chex.assert_axis_dimension_gteq(X, -1, 2)
        
        if y is not None:
            assert(isinstance(y, jax.Array))
            chex.assert_shape(y, (X.shape[0],))

        shared = self._get_shared()

        u = numpyro.sample('u', shared.q_u)

        with numpyro.plate('data', X.shape[-2]):
            
            patient_id = X[..., 0]
            Z = shared.z[patient_id.astype('int')]
            XZ = jnp.concatenate([X[..., 1:], Z], axis=-1)
            
            Kxi = self.inducing_points.Knm(
                shared.ip_params, self.kernel_fn, shared.kernel_hyperparameters, XZ,
            )

            _alpha_T = shared.L_fac.solve(Kxi.T)
            pre = shared.L_fac.solve_T(_alpha_T).T

            # f = m(x) + g: the mean function offsets E[f|u] (a function of the x-block only).
            m_x = self.mean_fn(shared.mean_params, X[..., 1:])
            mu_f_given_u = numpyro.deterministic('mu_f_given_u', m_x + pre @ u)
            chex.assert_shape(mu_f_given_u, (X.shape[-2],))

            if independent:
                Kxx_diag = compute_kernel_diag(
                    self.kernel_fn, shared.kernel_hyperparameters, XZ,
                )
                #sigma_f_given_u = Kxx_diag - jnp.diag(pre @ Kxi.T)
                sigma_f_given_u = Kxx_diag - jnp.sum(pre * Kxi, axis=-1)
                # The subtraction can dip slightly negative from numerical error,
                # which would NaN the sqrt below; floor it at the jitter level.
                sigma_f_given_u = jnp.clip(sigma_f_given_u, min=self.jitter)
                chex.assert_equal_shape((sigma_f_given_u, Kxx_diag))
            else:
                Kxx = compute_kernel(
                    self.kernel_fn, shared.kernel_hyperparameters, XZ, XZ,
                )
                Kxx = add_to_diagonal(Kxx, self.jitter)
                sigma_f_given_u = Kxx - pre @ Kxi.T
                chex.assert_equal_shape((sigma_f_given_u, Kxx))
                
            if independent:
                f = numpyro.sample(
                    'f',
                    D.Normal(
                        loc=mu_f_given_u,
                        scale=jnp.sqrt(sigma_f_given_u),
                    ),
                )
                
            else:            
                f = numpyro.sample(
                    'f',
                    D.MultivariateNormal(
                        loc=mu_f_given_u,
                        covariance_matrix=sigma_f_given_u,
                    ),
                )
                
            # The base's predict_proba/avg_log_likelihood read the shared site
            # contract: logit (=f) is the per-row logit, rho = sigmoid(logit) = P(y=1),
            # and y ~ Bernoulli(logits). Scoring via logit is numerically safe for
            # saturated f (sigmoid would round to 0/1 and underflow log_prob).
            logit = numpyro.deterministic('logit', f)
            numpyro.deterministic('rho', jnn.sigmoid(f))
            numpyro.sample('y', D.Bernoulli(logits=logit), obs=y)

    def _elbo(self, X, y, num_mc_samples, batch_size=None):
        assert(isinstance(X, jax.Array))        
        assert(isinstance(y, jax.Array))
        chex.assert_rank(X, 2)
        chex.assert_shape(y, (X.shape[0],))
        chex.assert_axis_dimension_gteq(X, -1, 2)

        key_z, key_mc = jrandom.split(numpyro.prng_key(), 2)
        shared = self._get_shared(key_z=key_z)
        
        # KL[q(U) || p(U)] with p(U) = N(0, K_mm + jitter·I), evaluated through the
        # inducing-point factor.
        M = shared.q_u_mean.shape[0]
        numpyro.factor(
            'KL[q_u||p_u]',
            -_kl_q_u_against_factor(shared.q_u_mean, shared.q_u_cov, shared.L_fac, M),
        )

        # KL[q(z)||p(z)], already reduced to a SCALAR by the family's `sample_and_kl`:
        # analytic when the type pair is registered (the Gaussian families). The per-patient
        # sum lives in the family, not here -- one definition for both models.
        chex.assert_shape(shared.kl_z, ())
        numpyro.factor('KL[q_z||p_z]', -shared.kl_z)
        
        with numpyro.plate(
                'data', X.shape[-2],
                subsample_size=effective_subsample_size(batch_size, X.shape[-2]),
        ) as indices:
            X = X[indices]
            y = y[indices]

            patient_id = X[..., 0].astype('int')
            Z = shared.z[patient_id]
            XZ = jnp.concatenate([X[..., 1:], Z], axis=-1)
                        
            Kxi = self.inducing_points.Knm(
                shared.ip_params, self.kernel_fn, shared.kernel_hyperparameters, XZ,
            )

            _alpha_T = shared.L_fac.solve(Kxi.T)
            pre = shared.L_fac.solve_T(_alpha_T).T

            # f = m(x) + g: the mean function offsets E[f] (a function of the x-block only).
            m_x = self.mean_fn(shared.mean_params, X[..., 1:])
            mu_f_given_u = numpyro.deterministic('mu_f_given_u', m_x + pre @ shared.q_u_mean)
            chex.assert_shape(mu_f_given_u, (len(indices),))
            
            Kxx_diag = compute_kernel_diag(
                self.kernel_fn, shared.kernel_hyperparameters, XZ,
            )
            chex.assert_shape(Kxx_diag, (len(indices),))
            
            #sigma_f_given_u = Kxx_diag + jnp.diag(
            #    pre @ (shared.q_u_cov - shared.Kii) @ pre.T
            #) + self.jitter
            sigma_f_given_u = Kxx_diag + jnp.sum(
                (pre @ (shared.q_u_cov - shared.Kii)) * pre, axis=-1,
            ) + self.jitter
            sigma_f_given_u = numpyro.deterministic(
                'sigma_f_given_u', sigma_f_given_u,
            )
            chex.assert_equal_shape((sigma_f_given_u, Kxx_diag))

            q_f = D.Normal(
                loc=mu_f_given_u,
                scale=jnp.sqrt(sigma_f_given_u),
            ).to_event(1)

            # MC estimate. Score with logits (=f) rather than probs (=sigmoid(f)):
            # for saturated f, sigmoid rounds to 0/1 and Bernoulli(probs).log_prob
            # underflows to -inf; the logits parameterization is numerically safe.
            f_samples = q_f.rsample(key_mc, (num_mc_samples,))
            chex.assert_shape(f_samples, (num_mc_samples, len(indices)))

            reconstruction = D.Bernoulli(logits=f_samples).log_prob(y).mean(0)
            chex.assert_shape(reconstruction, (len(indices),))
            numpyro.factor('Reconstruction', reconstruction)

    def posterior_predictive(self, key, X_test, num_mc_samples=20):
        """The full set of ``_predictive`` posterior-predictive sites for ``X_test``
        (SV-specific convenience; ``predict_proba`` / ``avg_log_likelihood`` /
        ``compute_adjacency_matrix`` are provided by the base)."""
        if self.result is None:
            raise Exception('You must first fit the model to data.')

        # Same input handling as the base's read-outs (`predict` / `predict_proba` /
        # `avg_log_likelihood` all go through `_predictive_sites`): accept the DataFrame form
        # callers already use, and reject out-of-range patient ids -- the model is transductive,
        # so an unknown id would index the trained codes out of bounds rather than error.
        X_arr = self._to_array(X_test)
        self._check_patient_ids(X_arr)

        predictive = numpyro.infer.Predictive(
            self._predictive,
            guide=self.guide,
            params=self.result.params,
            num_samples=num_mc_samples,
            parallel=True,
        )

        return predictive(key, X_arr)
