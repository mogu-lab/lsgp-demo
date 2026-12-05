"""sparse_polya_gamma_model.py -- Sparse Pólya-Gamma SVGP Latent-Similarity GP classifier.

This module implements :class:`SparsePolyaGammaLSGP`, a scalable, **mini-batchable**
Latent-Similarity GP classifier. It is the LSGP instantiation of the *Scalable
Logit Gaussian Process Classification* model (Wenzel, Galy-Fajou, Donner, Kloft &
Opper, NeurIPS 2017 workshop; AAAI 2019): a Hensman sparse variational GP with
``M`` inducing points whose logistic likelihood is handled by **Pólya-Gamma (PG)
data augmentation**, giving **closed-form** updates for the inducing posterior
``q(U | Z, omega)`` and the auxiliaries ``q(omega)`` -- no MC over ``f``, no
learned ``q(U)`` covariance, no amortized variational family.

It implements the abstract ``model.LSGP`` interface (``fit`` / ``predict`` /
``predict_proba`` / ``avg_log_likelihood`` / ``get_learned_parameters`` /
``compute_adjacency_matrix``).

The code is organized in three layers:

1. the **PG math** (pure functions): :func:`sparse_pg_bound` (closed-form ``q(U)``
   + the ELBO contribution for a row-minibatch) and :func:`sparse_pg_cavi` (its
   conjugate coordinate-ascent fixed point);
2. the **q(z) family** -- a shared ``variational_family.ZPosterior`` (mean-field or
   amortized) passed as ``q_z=``, behind a uniform
   ``distribution`` / ``moments`` interface (also used by the SV-LSGP); the ELBO draws
   ``z`` and forms ``KL[q(z)||p(z)]`` against the base's ``get_p_z``;
3. the **model** (:class:`SparsePolyaGammaLSGP`): the GP/inducing machinery, the
   ``_elbo`` (factor form) trained by ``SVI`` + ``AutoDelta``, and the ``_predictive``
   forecast model -- prediction / adjacency / read-out are inherited from ``LSGP``.

==============================================================================
The probabilistic model
==============================================================================
Patient ``n`` has a latent code ``z_n ~ N(0, I_{Dz})``, with mean-field
``q(z_n) = N(mu_n, diag(sigma_n^2))`` by default. Each observed row ``i`` belongs
to patient ``patient(i)`` with features ``x_i``; we form ``xz_i = [x_i,
z_{patient(i)}]`` and place a sparse GP on the latent function with inducing inputs
``W`` (in the joint ``[x, z]`` space) and inducing outputs ``U`` (Wenzel
eqs. 5--6)::

    p(U)   = N(0, K_mm),     p(f | U) = N(Psi U, K~),  K~ = K_nn - Psi K_mm Psi^T
    y_i ~ Bernoulli(sigmoid(f_i)),   y_i in {0, 1}

where ``Psi = K_nm K_mm^{-1}`` is the projection matrix.

==============================================================================
Inference: Pólya-Gamma augmentation -> closed-form conjugate SVI
==============================================================================
The PG identity (Polson, Scott & Windle 2013; Wenzel eq. 3) makes the logistic
likelihood Gaussian in ``f`` conditioned on PG variables ``omega``, so with a
structured mean-field ``q(U, omega) = q(U) q(omega)``, ``q(omega_i) = PG(1, c_i)``
and ``q(U) = N(mu_U, Sigma_U)``, both blocks have **closed-form** coordinate-ascent
updates (Wenzel eqs. 8--9):

* ``q(U | Z, omega)`` (``Z`` enters via the projection ``Psi = K_nm K_mm^{-1}``;
  ``omega`` via ``Omega_bar = diag(omega_bar)``)::

      Sigma_U_inv = K_mm^{-1} + Psi^T Omega_bar Psi,   mu_U = Sigma_U Psi^T kappa,
      kappa = y - 1/2

* ``q(omega_i) = PG(1, c_i)`` with the local update (Wenzel eq. 8)::

      c_i^2 = mu_f_i^2 + sigma_f2_i,   mu_f_i = psi_i^T mu_U,
      sigma_f2_i = psi_i^T Sigma_U psi_i + K_tilde_ii,
      omega_bar_i = E[PG(1, c_i)] = (1 / (2 c_i)) tanh(c_i / 2)

The data term of the ELBO is a **per-row sum**, so it mini-batches: pass a row
subset and rescale the sufficient statistics ``Psi^T Omega_bar Psi`` / ``Psi^T kappa``
and the reconstruction by ``scale = n / batch_size`` (Wenzel's stochastic VI).

**Objective (maximized):**

    L = (n/b) sum_{i in batch} [ const(c_i) + kappa_i mu_f_i
                                  - (omega_bar_i/2)(mu_f_i^2 + sigma_f2_i) ]
        - KL[q(U) || p(U)] - KL[q(z) || p(z)]

maximized by NumPyro ``SVI`` + an (empty) ``AutoDelta`` guide over
``{kernel hyperparameters, inducing inputs, q(z) params}`` -- ``L`` enters ``_elbo``
as a single ``numpyro.factor``; ``q(U)`` and
``q(omega)`` are closed-form (recomputed each step), not gradient parameters. Cost is
``O(b M^2 + M^3)`` per step.

"""

from __future__ import annotations

import math

import numpy as np
import jax
import jax.numpy as jnp
import jax.nn as jnn
import jax.random as jrandom
import jax.scipy.linalg as jsl
import chex
import numpyro
import numpyro.distributions as D
import numpyro.distributions.constraints as C
import numpyro.optim
from numpyro.distributions.kl import kl_divergence

# Match kernels.py so the product kernel / Cholesky run in
# float64 (the closed-form Cholesky / triangular solves are ill-conditioned in
# float32).
jax.config.update("jax_enable_x64", True)

from .kernels import (  # noqa: E402
    compute_kernel,
    compute_kernel_diag,
    add_to_diagonal,
)
from .model import LSGP  # noqa: E402
from .variational_family import MeanFieldZPosterior  # noqa: E402
from .mean_function import MeanFunction, ZeroMean, LinearMean  # noqa: E402,F401
from .inducing_points import CholeskyFactor, DenseCholeskyFactor  # noqa: E402


# ========================================================================== #
# PG math (pure functions).
# ========================================================================== #
def pg_omega_mean(c):
    """
    Numerically stable computation of mean of a Pólya-Gamma ``PG(1, c)`` variable: ``tanh(c/2) / (2c)``.
    """
    a = jnp.abs(c)
    small = a < 1e-6
    safe = jnp.where(small, 1.0, a)               # avoid div-by-0 in the dead branch
    exact = jnp.tanh(safe / 2.0) / (2.0 * safe)
    taylor = 0.25 - a ** 2 / 48.0
    return jnp.where(small, taylor, exact)


def _logcosh(x):
    """
    Numerically stable ``log cosh(x) = logaddexp(x, -x) - log 2`` (no overflow).
    Reference: https://stackoverflow.com/questions/57785222/avoiding-overflow-in-logcoshx
    """
    return jnp.logaddexp(x, -x) - math.log(2.0)


def sparse_pg_bound(Kmm, Knm, kdiag, y, c, jitter, scale=1.0, L_fac=None, need_kl=True,
                    prior_mean=None):
    """Sparse PG-SVGP: closed-form ``q(U | Z, omega)`` and the PG ELBO contribution.

    Conditioned on the codes ``Z`` (which enter through the cross-kernel ``Knm`` /
    projection ``Psi``) and the PG tangent points ``c`` (which determine
    ``omega_bar = pg_omega_mean(c)``), the optimal inducing-output posterior is the
    Gaussian (Wenzel et al. 2017, eqs. 5--9)::

        q(U) = N(mu_U, Sigma_U),
        Sigma_U^{-1} = K_mm^{-1} + Psi^T Omega_bar Psi,
        mu_U = Sigma_U Psi^T kappa,
        Psi = K_nm K_mm^{-1},  Omega_bar = diag(omega_bar),  kappa = y - 1/2.

    The data term is a per-row sum, so it minibatches: pass a row-minibatch and
    ``scale = n / batch_size`` (the suff-stats ``Psi^T Omega_bar Psi`` /
    ``Psi^T kappa`` and the reconstruction sum are rescaled by ``scale``;
    ``scale=1`` is full-batch). A valid lower bound on ``log p(y)`` for ANY ``c``
    and ``q(U)``.

    Args:
        Kmm: (M, M) inducing kernel K(W, W), already jittered when ``L_fac`` is
            provided; jitter is added internally otherwise.
        Knm: (b, M) cross-kernel K(data rows, inducing points W).
        kdiag: (b,) prior variances k(xz_i, xz_i) of the data rows.
        y: (b,) targets in {0, 1}.
        c: (b,) PG tangent points c_i (omega_bar = pg_omega_mean(c)).
        jitter: added to the Kmm diagonal (ignored when ``L_fac`` is provided).
        scale: n / batch_size (1.0 for full batch).
        L_fac: optional :class:`CholeskyFactor` of ``Kmm``.  When provided the
            solves use it directly; otherwise ``Kmm`` is jittered and factorized
            here into a :class:`DenseCholeskyFactor`.
        prior_mean: (b,) the GP prior mean ``m(x_i)`` at these rows -- the
            :class:`~mean_function.MeanFunction` output, entering as an additive
            per-row logit offset (``f_i = m_i + g_i``, ``g`` the zero-mean inducing
            GP), so ``q(U)`` fits only the RESIDUAL log-odds.  ``None`` -> ``m = 0``
            (a zero-mean GP).

    Returns:
        dict with the closed-form ``q(U)`` (``mu_U`` (M,),
        ``L_Sigma_U_inv`` = chol of Sigma_U^{-1},
        ``Lmm`` = dense chol of K_mm, ``None`` when ``need_kl=False``),
        the per-row moments ``mu_f`` / ``sigma_f2`` (b,) -- ``mu_f`` is the
        CENTERED mean ``E[g_i]``, so a caller wanting ``E[f_i]`` adds ``m_i``,
        ``omega_bar`` (b,), the scaled ``datafit`` and ``kl_U`` scalars,
        and the ELBO contribution ``elbo = datafit - kl_U``
        (add the q(z) KL outside).
    """
    chex.assert_rank((Kmm, Knm), 2)
    M, b = Kmm.shape[0], Knm.shape[0]
    chex.assert_shape(Kmm, (M, M))
    chex.assert_shape(Knm, (b, M))
    chex.assert_shape((kdiag, y, c), (b,))

    if L_fac is None:
        Kmm = add_to_diagonal(Kmm, jitter)
        L_fac = DenseCholeskyFactor(jnp.linalg.cholesky(Kmm))

    eye = jnp.eye(M, dtype=Kmm.dtype)
    kappa = y - 0.5
    omega_bar = pg_omega_mean(c)
    
    # GP mean function m(x) enters as a fixed per-row logit offset: f_i = m_i + g_i, with g the
    # zero-mean inducing GP. It shifts ONLY the linear term of the PG-augmented Gaussian
    # (kappa -> kappa - omega_bar*m, so mu_U picks up the mean) and the data term / tangent c
    # (which use the TOTAL mean m + E[g]); the quadratic term Sigma_U^{-1} is unchanged. The
    # returned mu_f stays the CENTERED mean E[g] (the CAVI / predict combine it with m).
    # prior_mean=None -> m=0.
    m = 0.0 if prior_mean is None else prior_mean
    kappa_tilde = kappa - omega_bar * m

    # Psi^T = K_mm^{-1} K_nm^T (M, b) via two triangular solves.
    # L_K_Wn = L_mm^{-1} K_nm^T is the intermediate (M, b).
    L_K_Wn = L_fac.solve(Knm.T)                                       # (M, b)
    Psi_T = L_fac.solve_T(L_K_Wn)                                     # (M, b)
    q_diag = jnp.sum(L_K_Wn * L_K_Wn, axis=0)                        # psi_i^T K_mm psi_i (b,)
    K_tilde_diag = jnp.clip(kdiag - q_diag, min=0.0)                 # K~_ii = K_nn_ii - q_ii (b,)

    # Scaled sufficient statistics:
    #   Psi_T_Omega_bar_Psi = scale * Psi^T Omega_bar Psi  (M, M)
    #   Psi_T_kappa         = scale * Psi^T kappa          (M,)
    Psi_T_Omega_bar_Psi = scale * ((Psi_T * omega_bar[None, :]) @ Psi_T.T)   # (M, M)
    Psi_T_kappa = scale * (Psi_T @ kappa_tilde)                               # (M,) (mean-shifted)

    K_mm_inv = L_fac.solve_T(L_fac.solve(eye))                        # (M, M)
    Sigma_U_inv = K_mm_inv + Psi_T_Omega_bar_Psi                     # Sigma_U^{-1}
    L_Sigma_U_inv = jnp.linalg.cholesky(Sigma_U_inv)
    mu_U = jsl.cho_solve((L_Sigma_U_inv, True), Psi_T_kappa)         # Sigma_U Psi^T kappa

    # Per-row q(f_i) moments:
    #   mu_f_i    = psi_i^T mu_U          = E_q[g_i]  (CENTERED -- excludes m_i)
    #   sigma_f2_i = psi_i^T Sigma_U psi_i + K~_ii  = Var_q[f_i]
    mu_f = Psi_T.T @ mu_U                                             # (b,)
    L_inv_Psi_T = jsl.solve_triangular(L_Sigma_U_inv, Psi_T, lower=True)   # (M, b)
    sigma_f2 = jnp.sum(L_inv_Psi_T * L_inv_Psi_T, axis=0) + K_tilde_diag  # (b,)
    chex.assert_shape((mu_f, sigma_f2), (b,))
    chex.assert_shape(mu_U, (M,))

    # KL[q*(omega_i) || PG(1, 0)], in closed form. The optimal auxiliary factor is the
    # exponential tilt q*(omega_i) = PG(1, c_i) = cosh(c_i/2) * exp(-omega_i c_i^2 / 2) * PG(1, 0)
    # (its normalizer is the PG Laplace transform E_PG(1,0)[exp(-omega c^2/2)] = 1/cosh(c/2)), so
    #   KL = E_q*[ -omega_i c_i^2 / 2 + log cosh(c_i/2) ]
    #      = log cosh(c_i/2) - (c_i^2 / 2) * omega_bar_i        [ = the expression below, since
    #        omega_bar_i = tanh(c_i/2) / (2 c_i) ].
    # This is the per-row `- KL[q(omega_i) || PG(1,0)]` term of the PG-ELBO, in closed form.
    kl_omega = _logcosh(c / 2.0) - 0.25 * c * jnp.tanh(c / 2.0)      # (b,)
    # Data term: scale * sum_i [ const(c_i) + kappa_i mu_f_i
    #                             - (omega_bar_i / 2)(mu_f_i^2 + sigma_f2_i) ], where the -log 2
    # is the constant of log ell(y_i | f_i, omega_i) itself.
    const = -math.log(2.0) - kl_omega
    total_mu = m + mu_f                                              # E[f_i] = m_i + E[g_i]
    datafit = scale * jnp.sum(
        const + kappa * total_mu - 0.5 * omega_bar * (total_mu ** 2 + sigma_f2))

    # KL[q(U) || p(U)] = KL[N(mu_U, Sigma_U) || N(0, K_mm)], closed form via NumPyro's
    # registered MultivariateNormal-MultivariateNormal divergence. q(U) is supplied by
    # its precision Sigma_U^{-1}; p(U) by the dense Cholesky `L_dense` of K_mm.
    #
    # Skipped on CAVI sweeps (`need_kl=False`): those consume only mu_f / sigma_f2 to
    # update the tangent points c, so computing the KL every sweep is pure waste.
    # `to_scale_tril` is also evaluated once here (not twice) and reused for `Lmm`.
    if need_kl:
        L_dense = L_fac.to_scale_tril()
        kl_U = kl_divergence(
            D.MultivariateNormal(loc=mu_U, precision_matrix=Sigma_U_inv),
            D.MultivariateNormal(loc=jnp.zeros(M, dtype=Kmm.dtype), scale_tril=L_dense),
        )
    else:
        L_dense = None
        kl_U = jnp.zeros((), dtype=Kmm.dtype)

    return dict(mu_U=mu_U, L_Sigma_U_inv=L_Sigma_U_inv, L_fac=L_fac,
                Lmm=L_dense,   # None on CAVI sweeps
                mu_f=mu_f, sigma_f2=sigma_f2, omega_bar=omega_bar,
                datafit=datafit, kl_U=kl_U, elbo=datafit - kl_U)


def sparse_pg_cavi(Kmm, Knm, kdiag, y, jitter, scale=1.0, num_sweeps=15, L_fac=None,
                   prior_mean=None):
    """Conjugate coordinate ascent for the sparse PG-SVGP (Wenzel et al. 2017).

    ``num_sweeps`` (default 15): conjugate coordinate-ascent sweeps of the inner PG
    solve (alternating the closed-form ``q(U)`` / ``q(omega)`` updates) -- the
    Jaakkola-Jordan / PG fixed point converges monotonically and fast, so ~15 is ample.
    ``L_fac``: optional pre-computed :class:`CholeskyFactor` of ``Kmm`` (see
    :func:`sparse_pg_bound`); reused across all CAVI sweeps.

    Alternates the two closed-form updates to the fixed point and returns the final
    :func:`sparse_pg_bound` dict. Each sweep applies the closed-form
    ``q(U | Z, omega)`` (inside ``sparse_pg_bound``) and the closed-form local
    update (Wenzel eq. 8)
    ``q(omega_i) = PG(1, c_i)`` with
    ``c_i^2 = E_q[f_i^2] = mu_f_i^2 + sigma_f2_i`` --
    i.e. ``c <- sqrt(mu_f^2 + sigma_f2)``. Unrolled with ``fori_loop``
    (jittable / differentiable). No variational distribution over ``omega`` is
    learned; it is recomputed in closed form here.
    """
    chex.assert_rank(Knm, 2)

    m = 0.0 if prior_mean is None else prior_mean

    def sweep(_, c):
        # Sweeps need only mu_f / sigma_f2 to update c -> skip the KL (need_kl=False). The tangent
        # uses the TOTAL mean m + E[g]: c_i^2 = E[f_i^2] = (m_i + mu_g_i)^2 + sigma_g2_i.
        out = sparse_pg_bound(Kmm, Knm, kdiag, y, c, jitter, scale, L_fac=L_fac,
                              need_kl=False, prior_mean=prior_mean)
        return jnp.sqrt(jnp.clip((m + out["mu_f"]) ** 2 + out["sigma_f2"], min=0.0))

    c = jax.lax.fori_loop(0, num_sweeps, sweep, jnp.ones(Knm.shape[0], dtype=Kmm.dtype))
    # Treat the converged tangent points c (the local q(omega) variational params) as
    # fixed before the final, differentiated bound: at the CAVI fixed point dL/dc = 0,
    # so by the envelope theorem the gradient w.r.t. {kernel HPs, inducing inputs, z}
    # equals the partial derivative holding c fixed. stop_gradient(c) realizes that AND
    # frees reverse-mode AD from storing the per-sweep (M, b) intermediates of the
    # fori_loop -- the dominant training-time memory at large M / full batch. The
    # forward value is unchanged (c is identical); only its gradient path is cut.
    c = jax.lax.stop_gradient(c)
    # Final bound carries the KL (need_kl defaults True).
    return sparse_pg_bound(Kmm, Knm, kdiag, y, c, jitter, scale, L_fac=L_fac, prior_mean=prior_mean)


def sparse_pg_bound_free_qu(Kmm, Knm, kdiag, y, mu_U, L_Sigma_U, jitter, scale=1.0, L_fac=None,
                            prior_mean=None):
    """The PG ELBO contribution for a **free, code-independent** ``q(U) = N(mu_U, Sigma_U)``.

    This is the DECOUPLED counterpart of :func:`sparse_pg_bound` / :func:`sparse_pg_cavi`. The
    coupled path computes ``q(U | Z)`` in closed form from ``Sigma_U^{-1} = K_mm^{-1} + Psi^T
    Omega_bar Psi`` -- so its inducing posterior reads the codes through ``Psi`` (i.e. through
    ``Knm``). Here ``q(U)`` is supplied by the caller as free variational parameters that do NOT
    depend on ``Z``; only the projection ``Psi`` (hence ``E[f]``, ``Var[f]``) still does, because
    ``f`` is a GP evaluated at ``(x, z)``. Maximizing over it gives the factorized family's
    ``max_{q(U)} L`` instead of the structured family's ``max_{q(U|Z)} L``.

    The PG quadratic bound is a valid lower bound on ``log p(y)`` for ANY ``q(U)`` and tangent
    ``c`` (see :func:`sparse_pg_bound`). For a FIXED ``q(U)`` the optimal tangent is the single
    closed-form fixed point ``c_i^2 = E_q[f_i^2] = (m_i + mu_f_i)^2 + sigma_f2_i`` -- no CAVI
    sweeps, because ``q(U)`` is not being re-solved. ``c`` is ``stop_gradient``'d (envelope
    theorem: ``dL/dc = 0`` at the optimum), exactly as :func:`sparse_pg_cavi` does.

    CONSISTENCY: evaluating this at the *conjugate* ``q(U)`` that :func:`sparse_pg_cavi` returns
    reproduces that call's ``datafit``/``kl_U``/``elbo`` bit-for-bit (the conjugate ``q(U)`` is
    just one particular free ``q(U)``), and any other ``q(U)`` yields a smaller ``elbo``.

    Args:
        mu_U: (M,) free variational mean of ``q(U)``.
        L_Sigma_U: (M, M) lower-triangular Cholesky of ``Sigma_U`` (so ``Sigma_U = L L^T``).
            NOTE this is the Cholesky of ``Sigma_U`` itself, *not* of ``Sigma_U^{-1}`` (which is
            what :func:`sparse_pg_bound` returns as ``L_Sigma_U_inv``).
        (all others as in :func:`sparse_pg_bound`.)

    Returns: the same dict shape as :func:`sparse_pg_bound` (``mu_f``/``sigma_f2``/``omega_bar``/
    ``datafit``/``kl_U``/``elbo``), plus the supplied ``mu_U``/``L_Sigma_U``.
    """
    chex.assert_rank((Kmm, Knm), 2)
    M, b = Kmm.shape[0], Knm.shape[0]
    chex.assert_shape((mu_U,), (M,))
    chex.assert_shape(L_Sigma_U, (M, M))

    if L_fac is None:
        Kmm = add_to_diagonal(Kmm, jitter)
        L_fac = DenseCholeskyFactor(jnp.linalg.cholesky(Kmm))

    kappa = y - 0.5
    m = 0.0 if prior_mean is None else prior_mean

    # Psi^T = K_mm^{-1} K_nm^T (M, b), and K~_ii = k_ii - psi_i^T K_mm psi_i -- identical to
    # sparse_pg_bound, so the f-moments coincide when mu_U/Sigma_U coincide.
    L_K_Wn = L_fac.solve(Knm.T)                                      # (M, b)
    Psi_T = L_fac.solve_T(L_K_Wn)                                    # (M, b)
    q_diag = jnp.sum(L_K_Wn * L_K_Wn, axis=0)                        # (b,)
    K_tilde_diag = jnp.clip(kdiag - q_diag, min=0.0)                 # (b,)

    # q(g_i): CENTERED mean psi_i^T mu_U (excludes m_i, added below as total_mu),
    # variance psi_i^T Sigma_U psi_i + K~_ii, with
    # psi_i^T Sigma_U psi_i = || L_Sigma_U^T psi_i ||^2 (Sigma_U = L L^T).
    mu_f = Psi_T.T @ mu_U                                            # (b,)
    L_Sig_Psi = L_Sigma_U.T @ Psi_T                                 # (M, b)
    sigma_f2 = jnp.sum(L_Sig_Psi * L_Sig_Psi, axis=0) + K_tilde_diag  # (b,)

    # Optimal tangent for THIS fixed q(U): c_i = sqrt(E[f_i^2]); no iteration. stop_gradient by
    # the envelope theorem (matches sparse_pg_cavi's final treatment of c).
    total_mu = m + mu_f
    c = jax.lax.stop_gradient(jnp.sqrt(jnp.clip(total_mu ** 2 + sigma_f2, min=0.0)))
    omega_bar = pg_omega_mean(c)

    # KL[q*(omega_i) || PG(1, 0)] at the tilted optimum PG(1, c_i); see `sparse_pg_bound`.
    kl_omega = _logcosh(c / 2.0) - 0.25 * c * jnp.tanh(c / 2.0)      # (b,)
    const = -math.log(2.0) - kl_omega
    datafit = scale * jnp.sum(
        const + kappa * total_mu - 0.5 * omega_bar * (total_mu ** 2 + sigma_f2))

    L_dense = L_fac.to_scale_tril()
    kl_U = kl_divergence(
        D.MultivariateNormal(loc=mu_U, scale_tril=L_Sigma_U),
        D.MultivariateNormal(loc=jnp.zeros(M, dtype=Kmm.dtype), scale_tril=L_dense),
    )
    return dict(mu_U=mu_U, L_Sigma_U=L_Sigma_U, L_fac=L_fac,
                mu_f=mu_f, sigma_f2=sigma_f2, omega_bar=omega_bar,
                datafit=datafit, kl_U=kl_U, elbo=datafit - kl_U)


def sparse_pg_cavi_factorized(Kmm, Knm_J, kdiag_J, y, jitter, scale=1.0, num_sweeps=15,
                              L_fac=None, prior_mean=None):
    """Closed-form coordinate ascent for the **factorized** bound: the optimal code-independent
    ``q(U)`` over ``J`` code draws, alternated with the per-draw Pólya-Gamma updates.

    As the paper shows (Theorem 1, Part 2), with ``q(omega | Z)``
    held fixed, the maximizer of the factorized bound over code-independent ``q(U)`` is the Gaussian
    at the EXPECTED natural parameters of the code-conditional optima,
    ``eta_bar = E_{q(Z)}[eta(Z)]``, i.e. the precisions average::

        Sigma_bar^{-1} = K_mm^{-1} + mean_j Psi_j^T Omega_bar_j Psi_j,
        Sigma_bar^{-1} mu_bar = mean_j Psi_j^T (kappa - Omega_bar_j m),

    with ``E_{q(Z)}`` estimated by the ``J`` draws whose cross-kernels are stacked in ``Knm_J``.
    The other coordinate is the per-draw tangent update under the SHARED ``q(U)``:
    ``c_i^(j) = sqrt(E[f_i^2])`` with ``E`` over ``q_bar(U)`` and draw ``j``'s projection (the
    auxiliary factor stays code-dependent, exactly as :func:`sparse_pg_bound_free_qu` computes it
    per draw). Alternating the two is CAVI on the factorized bound for the empirical code
    distribution, so it climbs monotonically to that bound's optimum in ``(q(U), q(omega|Z))``.

    ``J = 1`` reduces EXACTLY to :func:`sparse_pg_cavi` (one draw: the average is the draw). A finite ``J`` estimates ``E_{q(Z)}`` by its empirical distribution,
    whose Bregman information shrinks toward 0 as ``J -> 1``, so small ``J`` UNDER-penalizes
    the factorized model -- a bias in its favour.

    As in :func:`sparse_pg_cavi`, the converged ``c`` is ``stop_gradient``'d (envelope theorem)
    before the final, differentiable ``q(U)`` is formed from it, and the bound is then evaluated
    at that SAME ``c`` -- term for term as :func:`sparse_pg_bound` does for the structured model
    (per draw, then averaged), with ``KL[q(U)||p(U)]`` from the precision. So at ``J = 1`` the
    returned ``elbo`` equals :func:`sparse_pg_cavi`'s, and no Cholesky of ``Sigma_bar`` itself is
    ever formed.

    Args:
        Kmm: (M, M) inducing kernel (code-independent; shared by every draw).
        Knm_J: (J, b, M) cross-kernels, one per code draw.
        kdiag_J: (J, b) prior variances, one per code draw.
        (others as in :func:`sparse_pg_bound`.)

    Returns:
        dict with ``mu_U`` (M,), ``L_Sigma_U_inv`` (chol of ``Sigma_bar^{-1}``), ``c`` (J, b),
        ``L_fac``, the per-draw scaled ``datafit`` (J,), the shared ``kl_U``, and
        ``elbo = mean_j datafit_j - kl_U`` (subtract the q(z) KL outside).
    """
    chex.assert_rank((Knm_J, kdiag_J), (3, 2))
    J, b, M = Knm_J.shape
    chex.assert_shape(Kmm, (M, M))
    chex.assert_shape(kdiag_J, (J, b))
    chex.assert_shape(y, (b,))

    if L_fac is None:
        Kmm = add_to_diagonal(Kmm, jitter)
        L_fac = DenseCholeskyFactor(jnp.linalg.cholesky(Kmm))

    eye = jnp.eye(M, dtype=Kmm.dtype)
    kappa = y - 0.5
    m = jnp.zeros((b,), dtype=Kmm.dtype) if prior_mean is None else prior_mean

    # Per-draw projections, computed once and reused by every sweep (the expensive part).
    def project(Knm):
        L_K_Wn = L_fac.solve(Knm.T)                                  # (M, b)
        Psi_T = L_fac.solve_T(L_K_Wn)                                # (M, b)
        q_diag = jnp.sum(L_K_Wn * L_K_Wn, axis=0)                    # (b,)
        return Psi_T, q_diag

    Psi_T_J, q_diag_J = jax.vmap(project)(Knm_J)                     # (J, M, b), (J, b)
    K_tilde_J = jnp.clip(kdiag_J - q_diag_J, min=0.0)                # (J, b)
    K_mm_inv = L_fac.solve_T(L_fac.solve(eye))                       # (M, M)

    def q_u_from_c(c_J):
        """The averaged-natural-parameter q(U) given the per-draw tangents."""
        omega_J = pg_omega_mean(c_J)                                 # (J, b)
        prec_data = jnp.mean(jnp.einsum("jmb,jb,jnb->jmn", Psi_T_J, omega_J, Psi_T_J), axis=0)
        lin = jnp.mean(jnp.einsum("jmb,jb->jm", Psi_T_J, kappa[None, :] - omega_J * m[None, :]),
                       axis=0)
        L_prec = jnp.linalg.cholesky(K_mm_inv + scale * prec_data)
        mu_U = jsl.cho_solve((L_prec, True), scale * lin)
        return mu_U, L_prec

    def c_from_q_u(mu_U, L_prec):
        """Per-draw tangent c_i^(j) = sqrt(E[f_i^2]) under the shared q(U)."""
        mu_f_J = jnp.einsum("jmb,m->jb", Psi_T_J, mu_U)              # (J, b) centered E[g]
        V = jax.vmap(lambda P: jsl.solve_triangular(L_prec, P, lower=True))(Psi_T_J)  # (J, M, b)
        sigma_f2_J = jnp.sum(V * V, axis=1) + K_tilde_J              # (J, b)
        return jnp.sqrt(jnp.clip((m[None, :] + mu_f_J) ** 2 + sigma_f2_J, min=0.0))

    def sweep(_, c_J):
        return c_from_q_u(*q_u_from_c(c_J))

    c_J = jax.lax.fori_loop(0, num_sweeps, sweep, jnp.ones((J, b), dtype=Kmm.dtype))
    c_J = jax.lax.stop_gradient(c_J)
    mu_U, L_prec = q_u_from_c(c_J)

    # The bound at (q_bar(U), c_J): per draw, the same terms as sparse_pg_bound.
    omega_J = pg_omega_mean(c_J)                                     # (J, b)
    mu_f_J = jnp.einsum("jmb,m->jb", Psi_T_J, mu_U)                  # (J, b) centered E[g]
    V = jax.vmap(lambda P: jsl.solve_triangular(L_prec, P, lower=True))(Psi_T_J)
    sigma_f2_J = jnp.sum(V * V, axis=1) + K_tilde_J                  # (J, b)
    kl_omega_J = _logcosh(c_J / 2.0) - 0.25 * c_J * jnp.tanh(c_J / 2.0)
    total_mu_J = m[None, :] + mu_f_J
    datafit_J = scale * jnp.sum(
        -math.log(2.0) - kl_omega_J + kappa[None, :] * total_mu_J
        - 0.5 * omega_J * (total_mu_J ** 2 + sigma_f2_J), axis=1)    # (J,)
    kl_U = kl_divergence(
        D.MultivariateNormal(loc=mu_U, precision_matrix=L_prec @ L_prec.T),
        D.MultivariateNormal(loc=jnp.zeros(M, dtype=Kmm.dtype), scale_tril=L_fac.to_scale_tril()),
    )
    return dict(mu_U=mu_U, L_Sigma_U_inv=L_prec, c=c_J, L_fac=L_fac,
                datafit=datafit_J, kl_U=kl_U, elbo=jnp.mean(datafit_J) - kl_U)


# ========================================================================== #
# The models.
# ========================================================================== #
class SparsePolyaGammaLSGP(LSGP):
    """Sparse (inducing-point) Pólya-Gamma SVGP Latent-Similarity GP classifier.

    See the module docstring for the model and objective. The GP layer is the
    Hensman sparse variational GP with ``Ni`` inducing points; Pólya-Gamma
    augmentation makes the inducing posterior ``q(U | Z, omega)`` and ``q(omega)``
    **closed-form** (Wenzel et al. 2017) -- no MC over ``f``, no learned ``q(U)``
    covariance, no amortized family. Because the ELBO's data term is a per-row sum,
    ``fit`` supports **mini-batch SGD** over rows (``batch_size``); cost per step is
    ``O(b M^2 + M^3)``.

    The per-patient codes ``q(z)`` are a pluggable ``variational_family.ZPosterior``
    passed as ``q_z=`` (default :class:`MeanFieldZPosterior`): e.g.
    ``q_z=AmortizedZPosterior(encoder_factory)`` for amortized ``q(z_n | X_n, Y_n)``.
    The PG ``q(U)`` /
    ``q(omega)`` machinery is identical across them.
    """

    def __init__(
        self,
        kernel,
        Ni,
        total_num_patients,
        seed,
        q_z=None,
        mean_fn=None,
        jitter=1e-5,
    ):
        super().__init__(kernel, Ni, total_num_patients, seed, jitter=jitter)
        # self.inducing_points is configured by super().__init__ (LSGP base).

        # Pluggable q(z) family (variational_family.py); inject the model dims.
        self.q_z = (q_z or MeanFieldZPosterior()).configure(
            total_num_patients, self.Ni, self.Dx, self.Dz, seed, jitter,
        )
        # GP mean function m(x): a per-row logit offset (default LinearMean). Pass
        # mean_fn=ZeroMean() for a zero-mean GP or ConstantMean() for an intercept only.
        self.mean_fn = (mean_fn or LinearMean()).configure(self.Dx, self.Dz, seed)

    def fit(self, *args, num_cavi_steps=15, num_mc_samples=1, **kwargs):
        """Add the PG-specific inference hyperparameters to the shared ``LSGP.fit`` and
        default ``num_mc_samples`` to 1 (the PG ELBO is closed-form given the codes, so a
        single MC code ``z`` per step suffices -- vs. the base default). PG-specific:
        ``num_cavi_steps`` (default 15; conjugate coordinate-ascent sweeps in the
        closed-form q(U) solve) -- stashed on ``self`` because both training (``_elbo``)
        and prediction (``_predictive``, which rebuilds q(U) identically) use it. All
        other fit arguments (learning_rate / num_steps / code_init /
        code_freeze_steps / ...) forward to ``LSGP.fit``."""
        self.num_cavi_steps = num_cavi_steps
        return super().fit(*args, num_mc_samples=num_mc_samples, **kwargs)

    def predictive_logits(self, key, X, num_mc_samples=15):
        """As :meth:`LSGP.predictive_logits`, but defaults ``num_mc_samples`` (MC codes ``z``) to 15
        rather than the base default, matching ``predict_proba`` / ``avg_log_likelihood``."""
        return super().predictive_logits(key, X, num_mc_samples=num_mc_samples)

    def predict(self, key, X, num_mc_samples=15):
        """As :meth:`LSGP.predict`, but defaults ``num_mc_samples`` (MC codes ``z`` drawn
        at predict time) to 15 rather than the base default."""
        return super().predict(key, X, num_mc_samples=num_mc_samples)

    def predict_proba(self, key, X, num_mc_samples=15):
        """As :meth:`LSGP.predict_proba`, but defaults ``num_mc_samples`` (MC codes ``z``)
        to 15 rather than the base default."""
        return super().predict_proba(key, X, num_mc_samples=num_mc_samples)

    def avg_log_likelihood(self, key, X, y, num_mc_samples=15):
        """As :meth:`LSGP.avg_log_likelihood`, but defaults ``num_mc_samples`` (MC codes
        ``z``) to 15 rather than the base default."""
        return super().avg_log_likelihood(key, X, y, num_mc_samples=num_mc_samples)

    def _predictive_sites(self, key, X, num_mc_samples, sites, batch_size=None, parallel=False):
        """Override the base row-batching: PG's ``_predictive`` rebuilds the closed-form
        ``q(U | Z)`` from the **full training set** inside :meth:`_q_f_star` (the dominant
        ``O(num_cavi · M³)`` cost, and *independent of the test rows*). The base loops over
        row-chunks of size ``batch_size``, which would recompute that training CAVI once per
        chunk -- an ``O(n_test / batch_size)`` factor of pure waste. Scoring all rows in a
        single pass runs the CAVI once per MC sample instead; only the cheap test-side
        projection (``K_te_mm`` etc.) grows with ``n``.

        Unlike the base, this defaults to ``parallel=False`` (the MC code draws are run
        **sequentially**, one ``z`` at a time, via NumPyro's ``soft_vmap`` chunk loop):
        each draw reruns the full-training CAVI, whose dense ``(M, n_train)`` projection
        matrices dominate memory, so vmapping all ``num_mc_samples`` draws at once would
        multiply that peak by ``num_mc_samples`` (it OOMs at large M / full batch). Pass
        ``parallel=True`` to trade memory for speed when the training set is small."""
        n = self._to_array(X).shape[0]
        return super()._predictive_sites(
            key, X, num_mc_samples, sites, batch_size=max(n, 1), parallel=parallel,
        )

    # ------------------------------------------------------------------ #
    # Helpers.
    # ------------------------------------------------------------------ #
    def _numpyro_params(self):
        """Register every learnable quantity as a numpyro.param site (inside a trace)
        and return them as the ``{kernel_hps, ip_params, <q(z) params>}`` pytree that
        ``_kernels_for`` / ``self.q_z`` consume. Shared by ``_elbo`` and ``_predictive``;
        ``self.result.params`` keys are
        exactly the sites registered here, so ``Predictive`` / ``H.substitute`` resolve."""
        kernel_hps = self.get_kernel_hyperparameters()          # registers 'kx/..' 'kz/..'
        ip_params = self.inducing_points.numpyro_params()
        return {
            "kernel_hps": kernel_hps,
            "ip_params": ip_params,
            "mean": self.mean_fn.numpyro_params(),
            **self.q_z.numpyro_params(),
        }

    def _kernels_for(self, params, feat, pid, z):
        """Kii (M,M), Knm (b,M), kdiag (b,), L_fac (CholeskyFactor) for the given rows under codes z.
        Kii = K_mm + jitter*I; L_fac.solve/solve_T give efficient triangular solves."""
        XZ = jnp.concatenate([feat, z[pid]], axis=-1)
        chex.assert_shape(XZ, (feat.shape[0], self.Dx + self.Dz))
        ip_params = params["ip_params"]
        hp = params["kernel_hps"]
        Kii, L_fac = self.inducing_points.Kmm_and_L(ip_params, self.kernel_fn, hp, self.jitter)
        Knm = self.inducing_points.Knm(ip_params, self.kernel_fn, hp, XZ)
        kdiag = compute_kernel_diag(self.kernel_fn, hp, XZ)
        return Kii, Knm, kdiag, L_fac

    # ------------------------------------------------------------------ #
    # ELBO model (numpyro factor form) -- trained by SVI + AutoDelta: every learnable
    # quantity is a numpyro.param and the
    # PG bound enters as a single numpyro.factor (no latent sample sites; the codes z
    # are reparameterized-sampled and q(U)/q(omega) are closed-form). The empty
    # AutoDelta guide reduces SVI's objective to maximizing this factor.
    # ------------------------------------------------------------------ #
    def _elbo(self, X, y, num_mc_samples, batch_size=None):
        params = self._numpyro_params()
        pid = X[..., 0].astype(jnp.int32)
        feat = X[..., 1:]
        n = X.shape[0]

        # Row-minibatch handled here (not via a numpyro subsample plate): the PG bound
        # bundles the scaled per-row data term with the *unscaled* KL[q(U)||p(U)] in one
        # closed-form q(U) over the whole minibatch, which the plate's uniform n/b
        # density rescaling would double-count. Fresh indices each SVI step come from the
        # model's own rng (numpyro.prng_key), so subsampling is still stochastic.
        b = n if (batch_size is None or batch_size >= n) else int(batch_size)
        scale = float(n) / float(b)
        key_batch, key_mc = jrandom.split(numpyro.prng_key())
        batch_idx = (jrandom.choice(key_batch, n, (b,), replace=False)
                     if b < n else jnp.arange(n))

        def one_sample(k):
            z, kl_z = self.q_z.sample_and_kl(params, self.get_p_z(), k)  # codes + KL[q(z)||p(z)]
            Kii, Knm, kdiag, L_fac = self._kernels_for(params, feat[batch_idx], pid[batch_idx], z)
            m = self.mean_fn(params["mean"], feat[batch_idx])           # GP mean offset m(x) (b,)
            out = sparse_pg_cavi(Kii, Knm, kdiag, y[batch_idx], self.jitter,
                                 scale, self.num_cavi_steps, L_fac=L_fac, prior_mean=m)
            return out["elbo"] - kl_z

        elbo = jnp.mean(jax.vmap(one_sample)(jrandom.split(key_mc, num_mc_samples)))
        numpyro.factor("pg_elbo", elbo)

    # ------------------------------------------------------------------ #
    # Prediction: build q(U) from the FULL training set, then q(f*) + MacKay logit.
    # fit / predict_proba / avg_log_likelihood / compute_adjacency_matrix are inherited from
    # LSGP, which stashes the training rows as self._train_X / self._train_y; this model
    # supplies only _predictive, which rebuilds q(U) from them.
    # ------------------------------------------------------------------ #
    def _q_f_star(self, params, z, test_feat, test_pid):
        """The sparse-SVGP predictive ``q(f*) = N(mu_f_star, var_f_star)`` at the test
        rows (Wenzel et al. 2017, eq. 13):
        ``mu_f_star = Psi_te^T mu_U``,
        ``var_f_star = k_te_te - q_te + psi_te^T Sigma_U psi_te``
        with ``Psi_te^T = K_te_mm K_mm^{-1}``.
        ``q(U) = N(mu_U, Sigma_U)`` is rebuilt in closed form from the FULL training
        set (``self._train_X`` / ``self._train_y``) given codes z, with the GP mean function
        m(x) as a fixed offset (so q(U) fits the RESIDUAL log-odds).
        Returns ``(mu_f_star, var_f_star)`` where ``mu_f_star`` is the TOTAL predictive mean
        ``m(x*) + E[g*]`` (the callers squash it directly), ``var_f_star`` the GP variance."""
        train_pid = self._train_X[:, 0].astype(jnp.int32)
        train_feat = self._train_X[:, 1:]
        Kii, Knm_tr, kdiag_tr, L_fac = self._kernels_for(params, train_feat, train_pid, z)
        m_train = self.mean_fn(params["mean"], train_feat)              # mean offset on train (n,)
        sol = sparse_pg_cavi(Kii, Knm_tr, kdiag_tr, self._train_y, self.jitter,
                             1.0, self.num_cavi_steps, L_fac=L_fac, prior_mean=m_train)
        mu_U, L_Sigma_U_inv = sol["mu_U"], sol["L_Sigma_U_inv"]

        XZ_te = jnp.concatenate([test_feat, z[test_pid]], axis=-1)
        hp = params["kernel_hps"]
        K_te_mm = self.inducing_points.Knm(params["ip_params"], self.kernel_fn, hp, XZ_te)  # (t, M)
        k_te_diag = compute_kernel_diag(self.kernel_fn, hp, XZ_te)                   # (t,)

        L_K_Wte = L_fac.solve(K_te_mm.T)                                 # (M, t)
        Psi_T_te = L_fac.solve_T(L_K_Wte)                                # (M, t)
        mu_g_star = Psi_T_te.T @ mu_U                                    # centered GP mean E[g*] (t,)
        L_inv_Psi_T_te = jsl.solve_triangular(L_Sigma_U_inv, Psi_T_te, lower=True)  # (M, t)
        var_f_star = jnp.clip(
            k_te_diag - jnp.sum(L_K_Wte * L_K_Wte, axis=0)
            + jnp.sum(L_inv_Psi_T_te * L_inv_Psi_T_te, axis=0),
            min=self.jitter,
        )
        mu_f_star = self.mean_fn(params["mean"], test_feat) + mu_g_star  # total mean m(x*) + E[g*]
        chex.assert_shape((mu_f_star, var_f_star), (test_feat.shape[0],))
        return mu_f_star, var_f_star

    def _predictive(self, X, y=None):
        """Posterior-predictive generative model (proper numpyro primitives), à la
        ``SparseVariationalLSGP._predictive``, for use under ``numpyro.infer.Predictive``.

        Registers the trained quantities via :meth:`_numpyro_params` (``Predictive``
        substitutes ``self.result.params`` into those sites), draws the codes
        ``z ~ q(z)`` as a ``sample`` site, rebuilds the closed-form PG ``q(U | Z)`` from
        the training data given ``z``, and exposes the shared site contract: the
        ``logit`` (the analytic MacKay logit -- ``f*`` is marginalized in closed form, so
        there is no ``f`` sample site / MC over ``f``), ``rho = sigmoid(logit) = P(y=1)``,
        and ``y ~ Bernoulli(logits=logit)``. So the base's ``predict_proba`` /
        ``avg_log_likelihood`` work unchanged.

        ``X`` is the ``[ppt_id, features...]`` array; transductive over training ids.
        """
        params = self._numpyro_params()
        pid = X[..., 0].astype(jnp.int32)
        feat = X[..., 1:]
        z = self.q_z.predictive_codes(params)                                # (P, Dz)
        mu_f_star, var_f_star = self._q_f_star(params, z, feat, pid)          # q(f*) moments
        with numpyro.plate("data", X.shape[0]):
            mu_f = numpyro.deterministic("mu_f", mu_f_star)
            sigma_f = numpyro.deterministic("sigma_f", var_f_star)
            # MacKay/Gibbs probit squash of the Gaussian predictive over f*: the analytic
            # approximation E_{f*}[sigmoid(f*)] ~= sigmoid(mu*/sqrt(1 + (pi/8) var*)), so
            # there is no f sample site / MC over f. (Wenzel eq. 14 marginalizes f* by
            # quadrature; this is the closed-form probit approximation to that integral.)
            logit = numpyro.deterministic("logit", mu_f / jnp.sqrt(1.0 + (math.pi / 8.0) * sigma_f))
            numpyro.deterministic("rho", jnn.sigmoid(logit))
            numpyro.sample("y", D.Bernoulli(logits=logit), obs=y)


class DecoupledPolyaGammaLSGP(SparsePolyaGammaLSGP):
    """PG-LSGP with a **code-independent** (factorized) ``q(U)``.

    Identical to :class:`SparsePolyaGammaLSGP` in every respect (same Pólya-Gamma likelihood
    bound, same kernel, same ``q(z)``, same inducing points, same GP mean) EXCEPT that ``q(U)``
    is a free, full-covariance variational Gaussian ``N(mu_U, Sigma_U)`` that does **not** depend
    on the codes ``Z``, optimized by SVI -- instead of the closed-form conjugate ``q(U | Z)`` that
    :func:`sparse_pg_cavi` rebuilds per code sample.

    The structured parent attains the exact ``max_{q(U|Z)} L`` and this subclass the exact
    ``max_{q(U)} L`` under the SAME bound, so comparing the two isolates the variational family:
    the augmentation scheme, the likelihood treatment and everything else are identical (unlike an
    SV-vs-PG comparison, which changes all of them at once). Keep the two in step when editing.

    q(U) is a full covariance (matching the parent's conjugate q(U|Z), which is also full-cov) so
    the ONLY thing that differs is whether q(U) reads Z.

    ``q_u_cavi_samples`` chooses HOW that factorized q(U) is optimized:

      ``0`` (default) -- free variational parameters ``(mu_U, L_U)`` updated by the shared
          gradient step. Converges slowly: ``L_U`` starts at the identity, far from
          the K_mm prior, so the initial KL is enormous.
      ``J > 0`` -- the CLOSED-FORM factorized optimum, recomputed every step like the parent's
          q(U|Z): ``num_cavi_steps`` sweeps of :func:`sparse_pg_cavi_factorized` over ``J`` code
          draws (the average of the code-conditional natural parameters). Then
          both models attain their exact optimum in q(U) at every step, so the comparison matches
          the optimizer as well as the bound. No q(U) parameters are registered, and the ``J``
          draws replace ``num_mc_samples`` as the ELBO's code samples. Cost per step is ``J``
          times the parent's, and the predictive rebuilds q(U) from the training set with ``J``
          fresh draws, so it is meant for small cohorts.
    """

    def __init__(self, *args, q_u_cavi_samples=0, **kwargs):
        super().__init__(*args, **kwargs)
        self.q_u_cavi_samples = int(q_u_cavi_samples)

    def _cavi_samples(self):
        return int(getattr(self, "q_u_cavi_samples", 0) or 0)

    def _closed_form_q_u(self, params, feat, pid, y, key, scale=1.0, prior_mean=None):
        """The closed-form factorized q(U) over ``J`` fresh code draws on the given rows.
        Returns ``(sol, Kii, L_fac, Knm_J, kdiag_J, kl_z_J)``."""
        J = self._cavi_samples()
        hp, ip_params = params["kernel_hps"], params["ip_params"]
        Kii, L_fac = self.inducing_points.Kmm_and_L(ip_params, self.kernel_fn, hp, self.jitter)
        p_z = self.get_p_z()
        z_J, kl_z_J = jax.vmap(lambda k: self.q_z.sample_and_kl(params, p_z, k))(
            jrandom.split(key, J))

        def cross(z):
            XZ = jnp.concatenate([feat, z[pid]], axis=-1)
            return (self.inducing_points.Knm(ip_params, self.kernel_fn, hp, XZ),
                    compute_kernel_diag(self.kernel_fn, hp, XZ))

        Knm_J, kdiag_J = jax.vmap(cross)(z_J)
        sol = sparse_pg_cavi_factorized(Kii, Knm_J, kdiag_J, y, self.jitter, scale,
                                        self.num_cavi_steps, L_fac=L_fac, prior_mean=prior_mean)
        return sol, Kii, L_fac, Knm_J, kdiag_J, kl_z_J

    def _q_u_params(self):
        """Register the free q(U) = N(mu_U, Sigma_U) variational params and return (mu_U, L) with
        Sigma_U = L L^T."""
        M = self.Ni
        mu_U = numpyro.param("q_u_mean", init_value=lambda k: jnp.zeros(M, dtype=jnp.float64))
        # Init Sigma_U = I (KL to the K_mm prior is finite; SVI moves it). lower_cholesky keeps it
        # a valid Cholesky factor (positive diagonal) throughout optimization.
        L_Sigma_U = numpyro.param(
            "q_u_scale_tril",
            init_value=lambda k: jnp.eye(M, dtype=jnp.float64),
            constraint=C.lower_cholesky,
        )
        return mu_U, L_Sigma_U

    def _elbo(self, X, y, num_mc_samples, batch_size=None):
        if self._cavi_samples():
            return self._elbo_closed_form(X, y, batch_size)
        params = self._numpyro_params()
        mu_U, L_Sigma_U = self._q_u_params()
        pid = X[..., 0].astype(jnp.int32)
        feat = X[..., 1:]
        n = X.shape[0]

        # Row-minibatch exactly as the parent (indices from the model's own rng, scale = n/b).
        b = n if (batch_size is None or batch_size >= n) else int(batch_size)
        scale = float(n) / float(b)
        key_batch, key_mc = jrandom.split(numpyro.prng_key())
        batch_idx = (jrandom.choice(key_batch, n, (b,), replace=False)
                     if b < n else jnp.arange(n))

        def one_sample(k):
            z, kl_z = self.q_z.sample_and_kl(params, self.get_p_z(), k)
            Kii, Knm, kdiag, L_fac = self._kernels_for(params, feat[batch_idx], pid[batch_idx], z)
            m = self.mean_fn(params["mean"], feat[batch_idx])
            # The ONLY line that differs from the parent: the free-q(U) bound instead of the
            # conjugate CAVI. Same q(U) is shared across code samples (it is Z-independent).
            out = sparse_pg_bound_free_qu(Kii, Knm, kdiag, y[batch_idx], mu_U, L_Sigma_U,
                                          self.jitter, scale, L_fac=L_fac, prior_mean=m)
            return out["elbo"] - kl_z

        elbo = jnp.mean(jax.vmap(one_sample)(jrandom.split(key_mc, num_mc_samples)))
        numpyro.factor("pg_elbo", elbo)

    def _elbo_closed_form(self, X, y, batch_size=None):
        """The factorized bound at its closed-form optimum in q(U): the same J code draws give
        both the averaged-natural-parameter q(U) and the Monte Carlo data term, so q(U) is the
        exact maximizer of the bound being differentiated (minibatching as in the parent)."""
        params = self._numpyro_params()
        pid = X[..., 0].astype(jnp.int32)
        feat = X[..., 1:]
        n = X.shape[0]
        b = n if (batch_size is None or batch_size >= n) else int(batch_size)
        scale = float(n) / float(b)
        key_batch, key_mc = jrandom.split(numpyro.prng_key())
        batch_idx = (jrandom.choice(key_batch, n, (b,), replace=False)
                     if b < n else jnp.arange(n))
        fb, pb, yb = feat[batch_idx], pid[batch_idx], y[batch_idx]
        m = self.mean_fn(params["mean"], fb)
        sol, *_rest, kl_z_J = self._closed_form_q_u(
            params, fb, pb, yb, key_mc, scale=scale, prior_mean=m)
        # mean_j datafit_j - KL[q(U)||p(U)] - mean_j KL[q(z)||p(z)]: the factorized objective at the
        # closed-form q(U), evaluated at the converged tangents exactly as the parent does.
        numpyro.factor("pg_elbo", sol["elbo"] - jnp.mean(kl_z_J))

    def _q_f_star(self, params, z, test_feat, test_pid):
        """``q(f*)`` from the factorized q(U). Free mode: the learned params. Closed-form mode:
        rebuilt from the full training set with ``J`` fresh code draws, like the parent rebuilds
        q(U|Z) -- q(U) does not depend on the code ``z`` used for the test rows."""
        hp, ip_params = params["kernel_hps"], params["ip_params"]
        if self._cavi_samples():
            train_pid = self._train_X[:, 0].astype(jnp.int32)
            train_feat = self._train_X[:, 1:]
            key = numpyro.prng_key()
            key = jrandom.PRNGKey(0) if key is None else key
            sol, _Kii, L_fac, *_ = self._closed_form_q_u(
                params, train_feat, train_pid, self._train_y, key,
                prior_mean=self.mean_fn(params["mean"], train_feat))
            mu_U, L_prec = sol["mu_U"], sol["L_Sigma_U_inv"]
            # psi^T Sigma_U psi = || L_prec^{-1} psi ||^2, as the parent computes it.
            sigma_proj = lambda P: jsl.solve_triangular(L_prec, P, lower=True)
        else:
            mu_U, L_Sigma_U = self._q_u_params()
            _Kii, L_fac = self.inducing_points.Kmm_and_L(ip_params, self.kernel_fn, hp, self.jitter)
            # psi^T Sigma_U psi = || L_U^T psi ||^2 for Sigma_U = L_U L_U^T.
            sigma_proj = lambda P: L_Sigma_U.T @ P

        XZ_te = jnp.concatenate([test_feat, z[test_pid]], axis=-1)
        K_te_mm = self.inducing_points.Knm(ip_params, self.kernel_fn, hp, XZ_te)   # (t, M)
        k_te_diag = compute_kernel_diag(self.kernel_fn, hp, XZ_te)                 # (t,)

        L_K_Wte = L_fac.solve(K_te_mm.T)                                # (M, t)
        Psi_T_te = L_fac.solve_T(L_K_Wte)                               # (M, t)
        mu_g_star = Psi_T_te.T @ mu_U                                   # E[g*] (t,)
        L_Sig_Psi = sigma_proj(Psi_T_te)                                # (M, t); psi^T Sigma_U psi
        var_f_star = jnp.clip(
            k_te_diag - jnp.sum(L_K_Wte * L_K_Wte, axis=0)
            + jnp.sum(L_Sig_Psi * L_Sig_Psi, axis=0),
            min=self.jitter,
        )
        mu_f_star = self.mean_fn(params["mean"], test_feat) + mu_g_star  # total mean m(x*) + E[g*]
        chex.assert_shape((mu_f_star, var_f_star), (test_feat.shape[0],))
        return mu_f_star, var_f_star
