"""variational_family.py -- pluggable variational factors for the LSGP models.

Every LSGP variant places one latent code ``z_n`` per patient; the sparse-variational
model additionally has inducing outputs ``U``. Both variational factors live here,
behind one configuration interface, as two role-specialized hierarchies of
:class:`VariationalPosterior`:

* **q(z)** -- :class:`ZPosterior` (the per-patient codes). Passed to **every**
  model (``q_z=``). Families: :class:`MeanFieldZPosterior` (free params, the
  default), :class:`AmortizedZPosterior` (a set encoder over each patient's
  ``[x, y]`` rows).
* **q(U | Z)** -- :class:`UPosterior` (the inducing-output posterior). Passed
  to the **SV-LSGP only** (``q_u=``). Families: :class:`MeanFieldUPosterior` (a free
  Gaussian ``q(U)``) and :class:`AmortizedUPosterior` (a set encoder over the codes
  decodes ``q(U)``'s mean / low-rank-plus-diagonal covariance). **``get_q_u`` always
  takes the codes ``z``** -- the mean-field family ignores them -- so any ``q(U)``
  composes with any ``q(z)``.

So a model just takes the factors it needs::

    SparsePolyaGammaLSGP(..., q_z=MeanFieldZPosterior())
    SparseVariationalLSGP(..., q_z=AmortizedZPosterior(enc), q_u=AmortizedUPosterior(enc, rank=20))

A ``q(z)`` family registers its params inside the NumPyro trace with ``numpyro_params()``
and builds a ``distribution(params)`` from them, plus per-patient ``moments`` (for the code
read-out). The family does **not**
know the prior ``p(z)``: each model draws ``z`` from ``distribution`` and forms
``KL[q(z)||p(z)]`` itself in its ELBO (via :func:`kl_or_mc` against the model's
``get_p_z``). A ``q(U|Z)`` family is used only inside the SV NumPyro trace, so it
just registers its params and builds ``q(U)`` in :meth:`UPosterior.get_q_u`.

Model dimensions (``Ni`` / ``Dx`` / ``Dz`` / ``n_patients`` / ``seed``) are injected
by the model via :meth:`VariationalPosterior.configure` after construction, so a
caller specifies only the family-specific knobs.

Naming convention: a class tied to a specific latent variable carries that variable's
letter -- the ``q(z)`` hierarchy is ``ZPosterior`` (``MeanField`` / ``Amortized`` +
``ZPosterior``), the ``q(U|Z)`` hierarchy is ``UPosterior`` -- mirroring
the ``q_z=`` / ``q_u=`` kwargs and the ``q_z_*`` / ``q_u_*`` param names. Only the
shared, variable-agnostic base keeps a descriptive word (``VariationalPosterior``).
"""

from __future__ import annotations

import abc
from argparse import Namespace

import jax
import jax.numpy as jnp
import jax.nn as jnn
import jax.random as jrandom
import chex
import numpyro
import numpyro.distributions as D
import numpyro.distributions.constraints as C
from numpyro.distributions.kl import kl_divergence
from numpyro.contrib.module import eqx_module
import equinox as eqx

from .set_encoder import SetEncoder


def kl_or_mc(q, p, sample):
    """``KL[q || p]``, analytic when numpyro has a registered pair, else Monte-Carlo.

    ``kl_divergence`` is a ``multipledispatch`` dispatcher; ``.dispatch(type(q),
    type(p))`` returns the registered closed form or ``None``. Conjugate pairs (e.g.
    Normal/Normal) use the exact KL; an unregistered ``q``
    falls back to ``log q(sample) - log p(sample)``, unbiased for ``E_q[log q - log
    p]`` when ``sample`` is a reparameterized draw.
    """
    if kl_divergence.dispatch(type(q), type(p)) is not None:
        return kl_divergence(q, p)
    return q.log_prob(sample) - p.log_prob(sample)


def vec_to_lower_tri(vec, n):
    """Scatter a length-``n(n+1)/2`` vector into the lower triangle of an n x n matrix."""
    mat = jnp.zeros((n, n), dtype=vec.dtype)
    return mat.at[jnp.tril_indices(n)].set(vec)


# ========================================================================== #
# Shared base.
# ========================================================================== #
class VariationalPosterior(abc.ABC):
    """Base of every variational factor. Construct with the family's own knobs; the
    model calls :meth:`configure` to inject the shared dimensions before any params
    are built or any trace runs."""

    def configure(self, n_patients, Ni, Dx, Dz, seed, jitter=1e-6):
        self.n_patients = n_patients
        self.Ni = Ni
        self.Dx = Dx
        self.Dz = Dz
        self.seed = seed
        self.jitter = jitter
        self._build()
        return self

    def _build(self):
        """Build any sub-modules that need the configured dims (e.g. encoders)."""

    def set_training_data(self, X, y):
        """Hook for families that read each patient's observations (the amortized
        q(z) encoder). ``X`` = ``[ppt_id, features...]`` array, ``y`` = labels. No-op
        otherwise. ``LSGP.fit`` calls this with the full training arrays before optimizing."""
        return self

    # Set-encoder construction / registration, shared by the amortized families.
    def _make_encoder(self, in_dim, out_dim, key_offset):
        enc = self._encoder_factory(in_dim, out_dim, jrandom.PRNGKey(self.seed + key_offset))
        if not isinstance(enc, SetEncoder):
            raise TypeError(f"encoder_factory must return a SetEncoder; got {type(enc).__name__}.")
        return enc

    @staticmethod
    def _register_eqx(name, module):
        """Register an Equinox module's array leaves as a numpyro param (``eqx_module``)."""
        return eqx_module(name, module)


# ========================================================================== #
# q(z): the per-patient latent codes. Used by every model.
# ========================================================================== #
class ZPosterior(VariationalPosterior):
    """q(z): one ``z_n`` per patient. Subclasses implement :meth:`init_params`,
    :meth:`numpyro_params`, and :meth:`distribution`; the base derives the rest."""

    @abc.abstractmethod
    def init_params(self, key):
        """The family's trainable pytree as plain arrays."""

    @abc.abstractmethod
    def numpyro_params(self):
        """Register the family's params inside the active NumPyro trace and return the
        same-shaped pytree (the SV model's path)."""

    @abc.abstractmethod
    def distribution(self, params):
        """``q(z)`` as a NumPyro ``Distribution`` (batch ``(P,)``, event ``(Dz,)``)
        from a params pytree (from either param path)."""

    def distribution_for(self, X, y, params):
        """``q(z)`` for the distinct patients in ``X`` (``[ppt_id, features...]``) /
        ``y`` -- used for prediction on new data. The amortized family re-encodes the
        observations; the others ignore ``X`` / ``y`` (see overrides)."""
        return self.distribution(params)

    def moments(self, params, key=None):
        """Per-patient ``(mean, log_std)`` (P, Dz); the base uses Monte-Carlo, the
        Gaussian families override with the closed form."""
        key = jrandom.PRNGKey(0) if key is None else key
        q = self.distribution(params)
        zs = jax.vmap(lambda k: q.rsample(k))(jrandom.split(key, 256))
        return jnp.mean(zs, axis=0), jnp.log(jnp.std(zs, axis=0) + 1e-8)

    def set_init_mean(self, codes):
        """Seed the per-patient code means at ``codes`` (P, Dz) (``fit(code_init=...)``).
        Only families with an explicit per-patient mean (``MeanFieldZPosterior``) support
        this; others raise so a misconfigured warm-start fails loudly, not silently."""
        raise NotImplementedError(
            f"{type(self).__name__} does not support code_init (use MeanFieldZPosterior).")

    def set_freeze_mean(self, flag):
        """Freeze / release the code means for a code-freeze warm-up. No-op for families
        that do not implement it; ``MeanFieldZPosterior`` stop-gradients its means."""
        return None

    def sample_and_kl(self, params, p_z, key):
        """Draw reparameterized codes ``z`` (shape ``(P, Dz)``) and the scalar
        ``KL[q(z)||p(z)]`` contribution for the ELBO. Default: the per-patient
        factorized form -- a reparameterized draw plus the summed per-patient KLs
        (analytic for the Gaussian families, via :func:`kl_or_mc`). ``p_z`` is the model's ``get_p_z()``
        (the per-patient prior ``N(0, I_Dz)``)."""
        q = self.distribution(params)
        z = q.rsample(key)
        return z, jnp.sum(kl_or_mc(q, p_z, z))

    def predictive_codes(self, params):
        """Draw the codes as a ``numpyro.sample('z', ...)`` site (for ``_predictive`` run
        under ``Predictive``), shaped ``(P, Dz)``. Default: the family's ``distribution``
        is already per-patient (batch ``(P,)``, event ``(Dz,)``), so the sample is
        ``(P, Dz)`` directly."""
        return numpyro.sample("z", self.distribution(params))

    def sample_codes(self, params, key, n_samples):
        """Draw ``n_samples`` full code matrices ``z ~ q(z)`` (shape ``(n_samples, P, Dz)``)
        under ``params`` -- the read-out path for ``compute_adjacency_matrix(mode='samples')``. Default: sample the per-patient
        ``distribution`` (batch ``(P,)``, event ``(Dz,)`` -> ``(n_samples, P, Dz)``)."""
        return self.distribution(params).sample(key, (n_samples,))


class _GaussianZPosterior(ZPosterior):
    """A diagonal-Gaussian ``q(z) = N(mu, diag sigma^2)``; subclasses provide
    ``_mean_logstd(params) -> (mu, log_std)``."""

    @abc.abstractmethod
    def _mean_logstd(self, params):
        ...

    def distribution(self, params):
        mu, log_std = self._mean_logstd(params)
        chex.assert_shape((mu, log_std), (self.n_patients, self.Dz))
        return D.Normal(mu, jnp.exp(log_std)).to_event(1)

    def moments(self, params, key=None):
        return self._mean_logstd(params)


class MeanFieldZPosterior(_GaussianZPosterior):
    """Free per-patient variational params ``mu_n``, ``log sigma_n`` (the default).
    Registers the load-bearing names ``q_z_mean`` / ``q_z_log_std``."""

    def set_init_mean(self, codes):
        """Seed q(z_n)'s mean at per-patient ``codes`` (n_patients, Dz) -- the
        ``fit(code_init=...)`` warm-start. Takes effect through the param's ``init_value``."""
        codes = jnp.asarray(codes)
        chex.assert_shape(codes, (self.n_patients, self.Dz))
        self._init_mean = codes

    def set_freeze_mean(self, flag):
        """When set, ``numpyro_params`` stop-gradients q_z_mean / q_z_log_std so the codes
        stay pinned while the decoder trains (the code-freeze warm-up)."""
        self._freeze_mean = bool(flag)

    def init_params(self, key):
        mean = (jnp.asarray(self._init_mean) if getattr(self, "_init_mean", None) is not None
                else jrandom.normal(key, (self.n_patients, self.Dz)).astype(jnp.float64))
        return {
            "q_z_mean": mean,
            "q_z_log_std": jnp.full((self.n_patients, self.Dz), jnp.log(0.1), dtype=jnp.float64),
        }

    def numpyro_params(self):
        mean_init = (jnp.asarray(self._init_mean) if getattr(self, "_init_mean", None) is not None
                     else (lambda k: D.Normal().sample(k, (self.n_patients, self.Dz))))
        q_z_mean = numpyro.param("q_z_mean", init_value=mean_init)
        q_z_log_std = numpyro.param(
            "q_z_log_std",
            init_value=jnp.full((self.n_patients, self.Dz), jnp.log(0.1)),
        )
        if getattr(self, "_freeze_mean", False):
            q_z_mean = jax.lax.stop_gradient(q_z_mean)
            q_z_log_std = jax.lax.stop_gradient(q_z_log_std)
        return {"q_z_mean": q_z_mean, "q_z_log_std": q_z_log_std}

    def _mean_logstd(self, params):
        return params["q_z_mean"], params["q_z_log_std"]

    def distribution_for(self, X, y, params):
        # Inference: look q(z_n) up by ppt_id; a patient unseen in training
        # (id >= n_patients) has no learned code, so fall back to the prior N(0, I).
        ids = jnp.unique(jnp.asarray(X[..., 0]).astype(int))
        known = ids < self.n_patients
        safe = jnp.where(known, ids, 0)
        mean = jnp.where(known[:, None], params["q_z_mean"][safe], 0.0)
        log_std = jnp.where(known[:, None], params["q_z_log_std"][safe], 0.0)
        return D.Normal(mean, jnp.exp(log_std)).to_event(1)


def _pack_observations(X, y, Dx, num_patients, center_x=False):
    """Pack flat rows ``X`` = ``[ppt_id, features...]`` + labels ``y`` into a padded
    ``(num_patients, max_obs, Dx+1)`` ``[x, y]`` tensor and a real/pad mask.

    ``center_x``: remap the feature block from an assumed ``[0,1]`` (min-max scaled features) to
    ``[-1,1]`` via ``2x-1`` for the encoder's copy only (the kernel still sees the original
    features). Off by default. A never-negative ``[0,1]`` input tends to drive the amortized
    encoder's posterior to collapse onto the prior."""

    # Column 0 of X is the patient id; pull it out as ints for grouping/scattering.
    pid = jnp.asarray(X[..., 0]).astype(int)

    feats = X[..., 1:]
    if center_x:
        feats = 2.0 * feats - 1.0
    # The encoder consumes [features, label] per row, so append y as a trailing column.
    obs = jnp.concatenate([feats, y[..., None].astype(X.dtype)], axis=-1)

    # Guard the contract: one row per input row, Dx features + 1 label.
    chex.assert_shape(obs, (X.shape[0], Dx + 1))

    # How many rows each patient has; length=num_patients so absent ids show up as 0.
    counts = jnp.bincount(pid, length=num_patients)

    # A patient with no rows would silently become an all-padding (all-masked) set, which
    # the encoder's masked mean would divide by zero -- fail loudly instead.
    if int(counts.min()) == 0:
        raise ValueError("every patient id in [0, num_patients) must have >=1 observation.")

    # The padded tensor is rectangular, so it is sized by the busiest patient.
    max_obs = int(counts.max())

    # Group the row indices by patient. `stable=True` keeps each patient's rows in input
    # order, for deterministic packing (DeepSet mean-pools, so slot order does not change
    # its output).
    order = jnp.argsort(pid, stable=True)

    # For each row (in grouped order), the index where its patient's block starts.
    starts = jnp.searchsorted(pid[order], pid[order])

    # Rank within the grouped array minus the patient's start = rank within the patient,
    # i.e. a slot in 0..count-1. Scattered back to the original row positions via `order`.
    slot = jnp.zeros_like(pid).at[order].set(jnp.arange(pid.shape[0]) - starts)

    # Scatter each row to (its patient, its slot); untouched entries stay 0 = padding.
    # Slots start at 0 per patient, so every patient's padding is trailing.
    obs_padded = jnp.zeros((num_patients, max_obs, obs.shape[-1]), obs.dtype).at[pid, slot].set(obs)

    # Same scatter with 1.0, marking which (patient, slot) cells hold a real row.
    mask = jnp.zeros((num_patients, max_obs), obs.dtype).at[pid, slot].set(1.0)

    return obs_padded, mask


class AmortizedZPosterior(_GaussianZPosterior):
    """Amortized ``q(z_n | X_n, Y_n)``: a permutation-invariant set encoder over each
    patient's ``[x, y]`` rows emits ``(mu_n, raw std_n)``. Built from an
    ``encoder_factory=(in_dim, out_dim, key) -> SetEncoder`` (e.g. ``DeepSet``).

    ``center_inputs`` (default ``False``): see :func:`_pack_observations` -- remaps the
    encoder's OWN copy of the features from ``[0,1]`` to ``[-1,1]`` before it ever reaches the
    encoder. The kernel still sees the untouched feature matrix; only this class's internal
    packing is affected, and only when explicitly turned on."""

    def __init__(self, encoder_factory, center_inputs=False):
        self._encoder_factory = encoder_factory
        self._center_inputs = center_inputs
        self._obs = self._mask = None

    def _build(self):
        enc = self._make_encoder(self.Dx + 1, 2 * self.Dz, key_offset=2)
        self._enc_init, self._enc_static = eqx.partition(enc, eqx.is_inexact_array)

    def set_training_data(self, X, y):
        self._obs, self._mask = _pack_observations(X, y, self.Dx, self.n_patients,
                                                    center_x=self._center_inputs)
        return self

    def init_params(self, key):
        return {"z_enc": self._enc_init}

    def numpyro_params(self):
        net = self._register_eqx(
            "z_encoder", eqx.combine(self._enc_init, self._enc_static),
        )
        return {"z_enc": eqx.partition(net, eqx.is_inexact_array)[0]}

    def _mean_logstd_for(self, obs, mask, params):
        """``(mu, log_std)`` for an arbitrary packed ``(k, max_obs, Dx+1)`` batch -- the general
        form of :meth:`_mean_logstd`, which is this bound to the cached training rows. Mirrors
        the ``distribution`` / ``distribution_for`` pairing above (data first, params last).

        The encoder emits ``2*Dz`` per patient: the first ``Dz`` are the mean, the last ``Dz`` a
        raw scale. The scale goes through ``softplus`` (positive by construction) floored by
        ``jitter`` (so the following ``log`` cannot hit ``-inf``) rather than an ``exp``
        parameterization, which is unbounded both ways and can collapse to zero variance.
        Shared by the in-trace path and ``distribution_for`` so the two cannot drift apart."""
        enc = eqx.combine(params["z_enc"], self._enc_static)
        out = enc(obs, mask=mask)                               # (k, 2 Dz)
        chex.assert_axis_dimension(out, -1, 2 * self.Dz)
        return out[..., :self.Dz], jnp.log(jnn.softplus(out[..., self.Dz:]) + self.jitter)

    def _mean_logstd(self, params):
        return self._mean_logstd_for(self._obs, self._mask, params)

    def distribution_for(self, X, y, params):
        # Re-encode arbitrary patients: relabel distinct ids to 0..k-1 (so a subset /
        # non-contiguous ids don't trip the "empty patient" guard), then encode.
        pid = jnp.asarray(X[..., 0]).astype(int)
        ids = jnp.unique(pid)
        X = X.at[..., 0].set(jnp.searchsorted(ids, pid))
        obs, mask = _pack_observations(X, y, self.Dx, ids.shape[0], center_x=self._center_inputs)
        mean, log_std = self._mean_logstd_for(obs, mask, params)
        return D.Normal(mean, jnp.exp(log_std)).to_event(1)


# ========================================================================== #
# q(U | Z): the inducing-output posterior. Used by the SV-LSGP only.
# ========================================================================== #
class UPosterior(VariationalPosterior):
    """q(U | Z): the inducing-output posterior. Always takes the codes ``z`` (the
    mean-field family ignores them), so any q(U) composes with any q(z). Used only
    inside the SV-LSGP NumPyro trace, so it just builds q(U) in :meth:`get_q_u`."""

    @abc.abstractmethod
    def get_q_u(self, z):
        """Build q(U|Z) inside the active trace; return ``Namespace(q_u, q_u_mean,
        q_u_cov)`` (the latter two feed the analytic SVGP predictive moments)."""


class MeanFieldUPosterior(UPosterior):
    """A free full-covariance Gaussian ``q(U) = N(q_u_mean, q_u_cov)`` (ignores z)."""

    def get_q_u(self, z):
        q_u_mean = numpyro.param(
            "q_u_mean", init_value=lambda k: D.Normal().sample(k, (self.Ni,)),
        )
        q_u_cov = numpyro.param(
            "q_u_cov",
            init_value=lambda k: jnp.diag(D.HalfNormal().sample(k, (self.Ni,))),
            constraint=C.positive_semidefinite,
        ) + self.jitter * jnp.eye(self.Ni)
        q_u = D.MultivariateNormal(loc=q_u_mean, covariance_matrix=q_u_cov)
        return Namespace(q_u=q_u, q_u_mean=q_u_mean, q_u_cov=q_u_cov)


class AmortizedUPosterior(UPosterior):
    """Amortized, z-dependent ``q(U | Z)``: a set encoder over the codes ``Z`` decodes
    ``q(U)``'s mean and covariance. ``rank`` sets the decoded covariance structure
    (and the decoder's output width, which is what blows up at large ``M = Ni``)::

        None -> full-rank Cholesky      decoder emits M + M(M+1)/2   [O(M^2)]
        0    -> diagonal (mean-field)    decoder emits M + M          [O(M)]
        r>0  -> diag + rank-r            decoder emits M + M + M*r    [O(M r)]

    ``encoder_factory=(in_dim, out_dim, key) -> SetEncoder`` (e.g.
    ``lambda i, o, k: DeepSet(i, 64, 2, o, k)``)."""

    def __init__(self, encoder_factory, rank=None):
        self._encoder_factory = encoder_factory
        self.rank = rank

    def get_q_u(self, z):
        if self.rank is None:
            cov_out = self.Ni * (self.Ni + 1) // 2
        elif self.rank == 0:
            cov_out = self.Ni
        else:
            cov_out = self.Ni + self.Ni * self.rank

        net = self._register_eqx(
            "amortized_qu", self._make_encoder(self.Dz, self.Ni + cov_out, key_offset=1),
        )
        output = net(z)                       # encoder pools the codes -> one vector
        chex.assert_rank(output, 1)
        chex.assert_axis_dimension(output, -1, self.Ni + cov_out)

        q_u_mean = output[..., :self.Ni]
        tail = output[..., self.Ni:]
        eyeM = jnp.eye(self.Ni)
        if self.rank is None:                                  # full-rank Cholesky factor
            q_u_L = vec_to_lower_tri(tail, self.Ni)
            q_u_cov = q_u_L @ jnp.swapaxes(q_u_L, -1, -2) + self.jitter * eyeM
        elif self.rank == 0:                                   # diagonal (mean-field q(U))
            q_u_cov = (jnn.softplus(tail) + self.jitter)[..., None] * eyeM
        else:                                                  # V V^T + diag(d)
            d = jnn.softplus(tail[..., :self.Ni]) + self.jitter
            V = tail[..., self.Ni:].reshape(self.Ni, self.rank)
            q_u_cov = V @ jnp.swapaxes(V, -1, -2) + d[..., None] * eyeM
        chex.assert_shape(q_u_cov, (self.Ni, self.Ni))

        q_u = D.MultivariateNormal(loc=q_u_mean, covariance_matrix=q_u_cov)
        return Namespace(q_u=q_u, q_u_mean=q_u_mean, q_u_cov=q_u_cov)
