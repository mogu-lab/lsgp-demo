"""lsgp/model.py -- the Latent-Similarity GP classifier base class.

Every concrete LSGP variant subclasses :class:`LSGP` and shares this interface, so
callers can treat them interchangeably:

* :class:`sparse_polya_gamma_model.SparsePolyaGammaLSGP` -- Pólya-Gamma, structured ``q(U | Z)``;
* :class:`sparse_polya_gamma_model.DecoupledPolyaGammaLSGP` -- Pólya-Gamma, factorized ``q(U)``;
* :class:`sparse_variational_model.SparseVariationalLSGP` -- sparse variational (Monte Carlo ELBO).

Since all variants are NumPyro ``SVI`` + ``AutoDelta`` models with an ``_elbo``
(factor form) and a ``_predictive`` (generative posterior-predictive), the base is a
**template-method** class: it provides the shared constructor, ``fit`` itself, and all
the post-fit machinery -- ``predict`` / ``predict_proba`` / ``avg_log_likelihood`` /
``compute_adjacency_matrix`` and the learned-code read-out -- on top of just two
subclass primitives, ``_elbo`` and ``_predictive``.

Subclass contract (the attributes / sites the shared methods read):

* ``self.result``  -- the ``numpyro`` ``SVIRunResult`` from ``fit`` (``.params``);
* ``self.guide``   -- the (empty) ``AutoDelta`` guide over ``_elbo``;
* ``self.q_z``     -- the configured ``variational_family.ZPosterior``;
* ``self.Dx``, ``self.Dz``, ``self.total_num_patients`` (``self.seed`` is a
  construction-only record -- methods needing randomness take an explicit ``key``);
* ``self.kernel_fn`` -- the model's ``kernels.JointKernel`` (the full ``K(x,z)``); its
  ``.latent_similarity(z_i, z_j)`` z-marginal backs ``compute_adjacency_matrix``, and
  ``.hyperparameters`` is the (kx/kz-scoped) HP getter;
* ``_predictive`` must register, per data row, a ``deterministic`` ``logit`` (s.t.
  ``P(y=1) = sigmoid(logit)``), a ``deterministic`` ``rho = sigmoid(logit)``, and an
  observed ``y ~ Bernoulli(logits=logit)``.

Data conventions, shared by every method: ``X`` is a pandas DataFrame whose FIRST
column is ``ppt_id`` followed by the features; ``y`` is a binary ``pd.Series``;
``key`` is a JAX PRNG key. ``fit`` returns the per-step training losses.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

import numpy
import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.scipy.special as jss

# float64 is required for the Cholesky / SVGP math. kernels.py sets
# this too, but declare it here as well so the base module doesn't rely on an import
# side effect (matching the per-model-module convention).
jax.config.update("jax_enable_x64", True)

import chex
import cloudpickle
import numpyro
import numpyro.distributions as D
import numpyro.handlers as H
import numpyro.optim
from numpyro.infer.autoguide import AutoDelta

from .kernels import JointKernel
from .svi import RobustSVI


class _ELBO(numpyro.infer.Trace_ELBO):
    """``Trace_ELBO`` evaluated with the first of three keys split from each step's key. The
    split reproduces the random-number stream of the original training runs, so fits made with
    this package match them exactly."""

    def loss_with_mutable_state(self, rng_key, param_map, model, guide, *args, **kwargs):
        key_elbo, _, _ = jrandom.split(rng_key, 3)
        return super().loss_with_mutable_state(key_elbo, param_map, model, guide, *args,
                                               **kwargs)


class LSGP(ABC):
    """Latent-Similarity GP classifier: one latent code ``z_n`` per patient and a
    single GP shared over the joint ``(features, z)`` space, so patients with
    similar codes borrow strength. Concrete subclasses differ only in how the
    GP-classification posterior is approximated.

    Subclasses implement just the two primitives ``_elbo`` / ``_predictive``; the base's ``__init__`` stores the shared
    dimensions + product kernel, and the base provides ``fit``, ``predict`` /
    ``predict_proba`` / ``avg_log_likelihood`` / ``compute_adjacency_matrix`` and the
    learned-code read-out, shared by all variants (see the module docstring for the
    attribute / site contract).
    """

    def __init__(self, kernel, Ni, total_num_patients, seed, jitter=1e-6):
        """Store the structural dimensions / jitter every variant shares and the model's
        kernel. ``kernel`` is a :class:`kernels.JointKernel` -- the full ``K(x, z)`` that
        also exposes the z-marginal ``latent_similarity`` (used by the adjacency). Build one from
        string keys with ``kernels.kernel_initialization(kernel_x, kernel_z, Dx, Dz, key)``
        (a ``ProductKernel``) or pass any custom ``JointKernel``. Subclasses call
        ``super().__init__(...)`` and then add only their own variational machinery
        (q(z), q(U|Z) / inducing inputs). Inference hyperparameters are ``fit`` arguments,
        not constructor args. ``self.result`` / ``self.guide`` start ``None`` (set by
        ``fit``).

        ``seed`` is consumed here (only) to deterministically initialize the *non-kernel*
        parameters (inducing inputs, q(z)); the kernel carries its own init (from the key
        passed to ``kernel_initialization``). ``self.seed`` is kept solely as that
        construction record -- every later method that needs randomness (e.g.
        ``compute_adjacency_matrix`` / ``get_learned_parameters``) takes an explicit
        ``key`` rather than re-deriving one from ``self.seed``."""
        if not isinstance(kernel, JointKernel):
            raise TypeError(
                "kernel must be a kernels.JointKernel (it exposes latent_similarity for the "
                f"adjacency); got {type(kernel).__name__}. Build one with "
                "kernel_initialization(kernel_x, kernel_z, Dx, Dz, key=...).")
        self.Dx = kernel.get_Dx()      # dims come from the kernel
        self.Dz = kernel.get_Dz()

        # Accept an int (the number of inducing points) or an InducingPoints instance.
        if isinstance(Ni, int):
            from .inducing_points import InducingPoints
            ip = InducingPoints(Ni)
        else:
            ip = Ni
        ip.configure(self.Dx, self.Dz, seed + 1)
        self.inducing_points = ip
        self.Ni = ip.M   # the number of inducing points, as an int

        self.total_num_patients = total_num_patients
        self.seed = seed
        self.jitter = jitter
        self.result = None
        self.guide = None

        self.kernel_fn = kernel
        self.get_kernel_hyperparameters = self.kernel_fn.hyperparameters

    def get_p_z(self):
        """The per-patient code prior ``p(z_n) = N(0, I_Dz)`` -- the GPLVM prior shared
        by every variant. Each ``_elbo`` forms ``KL[q(z)||p(z)]`` against it (via
        ``variational_family.kl_or_mc``), so the q(z) family itself never stores a prior."""
        return D.Normal(jnp.zeros(self.Dz), jnp.ones(self.Dz)).to_event(1)

    # ----------------------------------------------------------------- primitives
    @abstractmethod
    def _elbo(self, X, y, num_mc_samples, batch_size=None):
        """The training model: every learnable quantity a ``numpyro.param`` and the
        ELBO added as ``numpyro.factor`` terms (trained by SVI + an empty ``AutoDelta``
        guide)."""

    @abstractmethod
    def _predictive(self, X, y=None):
        """The generative posterior-predictive model, run under ``numpyro.infer.
        Predictive`` with ``self.result.params``. ``X`` is the ``[ppt_id, features...]``
        array. Must register, per row: a ``deterministic`` ``logit`` (with
        ``P(y=1) = sigmoid(logit)``), a ``deterministic`` ``rho = sigmoid(logit)``, and
        an observed ``y ~ Bernoulli(logits=logit)``."""

    # -------------------------------------------------------------------- fit
    def fit(self, key, X_train, y_train, batch_size=None,
            learning_rate=1e-2, num_steps=1000, num_mc_samples=20, grad_clip=None,
            code_init=None, code_freeze_steps=0, progress_bar=True):
        """Fit by maximizing the ELBO with SVI and an empty ``AutoDelta`` guide. ``X_train``
        is a DataFrame whose first column is ``ppt_id`` (integer patient ids ``0..P-1``)
        followed by the features; ``y_train`` is a Series of binary labels. Stores the
        ``SVIRunResult`` on ``self.result`` and returns the per-step losses. Fully shared across variants --
        the only model-specific behaviour is inside the ``_elbo`` / ``_predictive``
        primitives it drives. (All ``fit`` arguments are inference hyperparameters;
        subclasses with extra ones override ``fit`` to set them and call ``super``.)"""
        X_train_arr = self._to_array(X_train)
        y_train_arr = jnp.asarray(y_train.to_numpy()).astype(X_train_arr.dtype)
        chex.assert_shape(y_train_arr, (X_train_arr.shape[0],))

        # Hand the training rows to q(z) (the amortized encoder packs them per patient;
        # mean-field ignores it) and stash them: a model whose _predictive rebuilds
        # q(U) from the training set (the PG model) reads them back from self._train_X.
        self.q_z.set_training_data(X_train_arr, y_train_arr)
        self._train_X = X_train_arr
        self._train_y = y_train_arr

        # Let the GP mean function see the training rows, for its optional warm start
        # (ConstantMean: the base-rate logit; LinearMean with warm_start=True: a pooled
        # logistic regression).
        mean_fn = getattr(self, "mean_fn", None)
        if mean_fn is not None:
            mean_fn.set_training_data(X_train_arr, y_train_arr)

        # Plain Adam by default; with grad_clip set, prepend global-norm gradient clipping
        # (via optax) to bound the SVI step, a stabilizer for high-variance gradients.
        if grad_clip is not None:
            import optax
            from numpyro.optim import optax_to_numpyro
            optimizer = optax_to_numpyro(
                optax.chain(optax.clip_by_global_norm(grad_clip), optax.adam(learning_rate))
            )
        else:
            optimizer = numpyro.optim.Adam(step_size=learning_rate)
        loss = _ELBO()

        # Custom warm-start: seed q(z)'s per-patient mean at user-supplied codes.
        # `code_freeze_steps=K` then holds the codes fixed for the first K steps while the
        # decoder (kernel HPs + inducing; for PG the closed-form q(U)) trains, before release.
        if code_init is not None:
            if self.result is not None:
                # A resumed fit reuses self.result.params as init_params, which overrides the
                # seed -- so the warm-start would be silently discarded. Warn rather than lie.
                import warnings
                warnings.warn("code_init is ignored on a resumed fit (self.result is set): "
                              "the seed only takes effect on a fresh model.", stacklevel=2)
            self.q_z.set_init_mean(
                self._resolve_code_init(code_init, X_train, y_train))

        # SVI over the factor ELBO with an empty AutoDelta guide; stable_update +
        # resumable init_params let a second fit() continue from the prior result.
        self.guide = AutoDelta(self._elbo)
        svi = RobustSVI(self._elbo, self.guide, optimizer, loss=loss)
        model_args = (X_train_arr, y_train_arr, num_mc_samples)
        run_kw = dict(batch_size=batch_size, stable_update=True, progress_bar=progress_bar)
        init = None if self.result is None else self.result.params
        warmup = min(int(code_freeze_steps), num_steps) if code_freeze_steps else 0
        if warmup > 0:
            k1, k2 = jrandom.split(key)                         # independent noise per segment
            self.q_z.set_freeze_mean(True)                      # codes pinned; decoder trains
            try:
                res1 = svi.run(k1, warmup, *model_args, init_params=init, **run_kw)
            finally:
                self.q_z.set_freeze_mean(False)                 # always release, even on error
            if num_steps - warmup > 0:
                res2 = svi.run(k2, num_steps - warmup, *model_args,
                               init_params=res1.params, **run_kw)
                self.result = res2._replace(losses=jnp.concatenate(
                    [jnp.asarray(res1.losses), jnp.asarray(res2.losses)]))
            else:                                               # warmup == num_steps: never released
                import warnings
                warnings.warn(f"code_freeze_steps ({code_freeze_steps}) >= num_steps "
                              f"({num_steps}): the codes are frozen for the ENTIRE fit and "
                              f"never trained.", stacklevel=2)
                self.result = res1
        else:
            self.result = svi.run(key, num_steps, *model_args, init_params=init, **run_kw)
        return self.result.losses

    def _resolve_code_init(self, code_init, X_train, y_train):
        """Resolve ``code_init`` to a ``(P, Dz)`` code array. Accepts a precomputed array or a
        callable ``(X_tr, y_tr, Dz, P) -> codes``."""
        import numpy as _np
        if isinstance(code_init, str):
            raise ValueError(f"unknown code_init {code_init!r} (expected a (P, Dz) array or a "
                             f"callable)")
        if callable(code_init):
            return jnp.asarray(code_init(X_train, y_train, self.Dz, self.total_num_patients))
        return jnp.asarray(_np.asarray(code_init))

    # ----------------------------------------------------------------- prediction
    def predict(self, key, X, num_mc_samples=20):
        """Hard 0/1 predictions at the 0.5 probability threshold (all variants)."""
        return (self.predict_proba(key, X, num_mc_samples=num_mc_samples) >= 0.5).astype(int)

    def predictive_logits(self, key, X, num_mc_samples=20):
        """The raw ``(S, n)`` draws of the ``logit`` site -- the one quantity every predictive
        read-out is a function of: probabilities are the mean of ``sigmoid(logit)`` and the
        held-out log-likelihood is a ``logsumexp`` over the same array. A caller that needs both
        should take these draws once and derive both with :meth:`proba_from_logits` and
        :meth:`row_log_likelihood_from_logits`: for the PG models a predictive pass rebuilds the
        closed-form ``q(U)`` from the whole training set once per draw, so it is not cheap."""
        return self._predictive_sites(key, X, num_mc_samples, ["logit"])["logit"]   # (S, n)

    @staticmethod
    def row_log_likelihood_from_logits(logit, y):
        """PER-ROW held-out log-likelihood ``(n,)`` from ``(S, n)`` logit draws -- the single
        definition, which :meth:`log_likelihood_from_logits` averages.

        Exposed per row so pooled (per-row) and per-patient (macro) log-likelihoods can both be
        computed from the same array.

        Computed by ``logsumexp`` in LOG space, which matters at saturation: the algebraically
        equal ``log(1 - mean rho)`` cancels catastrophically once ``mean rho`` rounds to 1, while
        this stays exact."""
        y_arr = jnp.asarray(y.to_numpy() if hasattr(y, "to_numpy") else y)
        return numpy.asarray(
            jss.logsumexp(D.Bernoulli(logits=logit).log_prob(y_arr), axis=0)
            - jnp.log(logit.shape[0]))

    @staticmethod
    def log_likelihood_from_logits(logit, y):
        """Mean held-out log-likelihood from ``(S, n)`` logit draws -- used by
        :meth:`avg_log_likelihood` and by any caller that already holds the draws.

        Unclipped: a per-row floor, if wanted, belongs to the caller."""
        return float(numpy.mean(LSGP.row_log_likelihood_from_logits(logit, y)))

    @staticmethod
    def proba_from_logits(logit):
        """``P(y=1)`` per row from ``(S, n)`` logit draws: the MC mean of ``sigmoid(logit)``,
        identical to averaging the ``rho`` site of the same draws."""
        return numpy.asarray(jnp.mean(jax.nn.sigmoid(logit), axis=0))

    def predict_proba(self, key, X, num_mc_samples=20):
        """Posterior-predictive ``P(y=1)`` for each row of ``X`` (numpy array): the
        mean over ``num_mc_samples`` draws of ``sigmoid`` of the ``logit`` site.

        If you also need the log-likelihood on the same rows, call
        :meth:`predictive_logits` once instead and derive both -- see why there."""
        return self.proba_from_logits(self.predictive_logits(key, X, num_mc_samples))

    def avg_log_likelihood(self, key, X, y, num_mc_samples=20):
        """Mean held-out log-likelihood of the true labels ``y`` under the posterior
        predictive: the marginal ``log (1/S) sum_s p(y|f_s)`` per row, computed in log
        space as ``logsumexp_s log p(y|f_s) - log S`` and scored with the ``logit`` site
        (numerically safe for saturated logits), then averaged over rows."""
        return self.log_likelihood_from_logits(
            self.predictive_logits(key, X, num_mc_samples), y)

    def _predictive_sites(self, key, X, num_mc_samples, sites, batch_size=32, parallel=True):
        """``Predictive`` draws of the requested ``_predictive`` sites, each returned as
        an ``(S, n)`` array. Batched over rows (``batch_size``) and substituting the
        learned ``self.result.params``; transductive, so out-of-range ids are rejected.
        ``parallel`` vectorizes the ``num_mc_samples`` draws (vs. sequential)."""
        if self.result is None:
            raise Exception("You must first fit the model to data.")

        X_arr = self._to_array(X)
        self._check_patient_ids(X_arr)
        n = X_arr.shape[0]

        predictive = jax.jit(numpyro.infer.Predictive(
            self._predictive,
            guide=self.guide,
            params=self.result.params,
            num_samples=num_mc_samples,
            parallel=parallel,
            return_sites=list(sites),
        ))

        chunks = {s: [] for s in sites}
        for start in range(0, n, batch_size):
            X_batch = X_arr[start:start + batch_size]
            key, key_s = jrandom.split(key)
            pred = predictive(key_s, X_batch)
            for s in sites:
                chunks[s].append(pred[s])
        return {s: jnp.concatenate(chunks[s], axis=1) for s in sites}   # (S, n)

    # ------------------------------------------------------------ learned read-out
    def get_learned_parameters(self, key):
        """The learned SVI parameters (``self.result.params``: inducing inputs, scoped
        kernel HPs, q(z) params) plus the per-patient codes ``q_z_mean`` / ``q_z_log_std``
        derived uniformly across q(z) families -- for mean-field these equal the free
        params, for the amortized family they are the encoder output (read by
        ``compute_adjacency_matrix``). ``key`` is passed to the q(z) moment computation."""
        if self.result is None:
            raise Exception("You must first fit the model to data.")
        q_z_mean, q_z_log_std = self._q_z_moments(key)
        return {**self.result.params, "q_z_mean": q_z_mean, "q_z_log_std": q_z_log_std}

    def _q_z_moments(self, key):
        """Per-patient ``(mean, log_std)`` codes under the learned params: re-run q(z)'s
        in-trace ``numpyro_params`` / ``moments`` under ``H.substitute`` of
        ``self.result.params``. Generic across q(z) families -- mean-field returns the
        free params, the amortized family its encoder output."""
        if self.result is None:
            raise Exception("You must first fit the model to data.")
        thunk = lambda: self.q_z.moments(self.q_z.numpyro_params(), key)
        return H.substitute(H.seed(thunk, key), self.result.params)()

    def _q_z_distribution(self, key):
        """q(z) over all patients under the learned params -- the numpyro Distribution
        (batch ``(P,)``, event ``(Dz,)``) built by re-running q(z)'s in-trace
        ``numpyro_params`` / ``distribution`` under ``H.substitute`` of the learned
        params. Use to draw codes ``z ~ q(z)`` (any q(z) family)."""
        if self.result is None:
            raise Exception("You must first fit the model to data.")
        thunk = lambda: self.q_z.distribution(self.q_z.numpyro_params())
        return H.substitute(H.seed(thunk, key), self.result.params)()

    def _q_z_samples(self, key, n_samples):
        """``n_samples`` draws of the full code matrix ``z ~ q(z)`` (shape ``(n_samples, P,
        Dz)``) under the learned params."""
        if self.result is None:
            raise Exception("You must first fit the model to data.")
        thunk = lambda: self.q_z.sample_codes(self.q_z.numpyro_params(), key, n_samples)
        return H.substitute(H.seed(thunk, key), self.result.params)()

    def compute_adjacency_matrix(self, key, mode="mean", num_samples=64):
        """The ``(P, P)`` latent-similarity matrix between patients -- the z-marginal of the
        kernel evaluated on the learned codes, **correlation-normalized** (unit diagonal).

        The normalization happens inside ``JointKernel.latent_similarity``, so this matrix is
        directly comparable across z-kernels: an amplitude-scaled kernel's per-patient
        ``sigma(z)`` is divided out. (Read raw, an amplitude-scaled adjacency is a covariance
        whose off-diagonal sits on an arbitrary scale.)

        ``mode``:
          * ``"mean"`` (default): ``K^z`` evaluated at the posterior-*mean* codes
            ``E_q[z]`` -- a point estimate that ignores the code uncertainty.
          * ``"samples"``: the posterior-*expected* similarity ``E_{q(z)}[K^z(z_i, z_j)]``
            estimated by averaging ``K^z`` over ``num_samples`` draws ``z ~ q(z)``, so the
            (possibly large) per-patient code uncertainty is propagated into the
            similarity rather than collapsed to a point.
        """
        if mode not in ("mean", "samples"):
            raise ValueError(f"mode must be 'mean' or 'samples', got {mode!r}.")

        # Resolve all kernel HPs (the 'kx/..' and 'kz/..' scoped params) to their learned
        # values; hyperparameters() does the kx/kz scoping internally, so substituting the
        # fitted params into it yields {'hp_x': .., 'hp_z': ..} (else substitution silently
        # misses them and falls back to the init values).
        hp = H.substitute(self.kernel_fn.hyperparameters, self.result.params)()

        def adjacency(Z):
            # K^z(z_i, z_j) over all patient pairs, directly on the codes -- the
            # JointKernel's normalized z-marginal (no fake zero-x padding).
            return jax.vmap(
                lambda zi: jax.vmap(lambda zj: self.kernel_fn.latent_similarity(zi, zj, **hp))(Z)
            )(Z)

        if mode == "mean":
            Z, _ = self._q_z_moments(key)
            chex.assert_shape(Z, (self.total_num_patients, self.Dz))
            return adjacency(Z)

        # mode == "samples": E_q(z)[K^z] ~= mean over num_samples draws z ~ q(z).
        Zs = self._q_z_samples(key, num_samples)                      # (S, P, Dz)
        chex.assert_shape(Zs, (num_samples, self.total_num_patients, self.Dz))
        return jax.vmap(adjacency)(Zs).mean(axis=0)

    # ----------------------------------------------------------------- persistence
    def save(self, path):
        """Serialize this fitted model to ``path`` (a ``str`` / ``os.PathLike``).

        Pickles the whole model object -- the learned ``self.result`` (SVI params +
        state), the live ``JointKernel`` (with its Equinox-module HPs), the ``q(z)`` /
        ``q(U)`` families, the stashed training rows, and the structural dims -- so a
        :meth:`load` reconstructs a model that predicts identically with no need to
        rebuild the kernel or re-pass the constructor args. ``cloudpickle`` (not stdlib
        ``pickle``) is required: NumPyro stores per-param init *closures* in the SVI
        state that the stdlib pickler can't handle. Reload with the static
        :meth:`LSGP.load`. Raises if the model has not been fitted."""
        if self.result is None:
            raise Exception("You must first fit the model before saving it.")
        with open(path, "wb") as f:
            cloudpickle.dump(self, f)

    @staticmethod
    def load(path):
        """Load a model saved by :meth:`save` from ``path`` and return it. The concrete
        subclass (``SparseVariationalLSGP`` / ``SparsePolyaGammaLSGP``) is preserved by
        the pickle, so the result is ready for ``predict`` / ``predict_proba`` /
        ``avg_log_likelihood`` / ``compute_adjacency_matrix`` immediately."""
        with open(path, "rb") as f:
            model = cloudpickle.load(f)
        if not isinstance(model, LSGP):
            raise TypeError(
                f"{path!r} did not contain an LSGP model (loaded a "
                f"{type(model).__name__}).")
        return model

    # ----------------------------------------------------------------- data helpers
    @staticmethod
    def _to_array(X):
        """The ``[ppt_id, features...]`` float array (``X`` is a DataFrame, ppt_id first)."""
        assert X.columns[0] == "ppt_id"
        return jnp.asarray(X.to_numpy())

    def _check_patient_ids(self, X_arr):
        # The models are transductive: there is a latent code z_n only for each TRAINING
        # patient (ppt_id in [0, total_num_patients)). A larger id would silently alias
        # to another patient's code via JAX's out-of-bounds gather clamp and return a
        # confident-but-meaningless prediction -- so reject it explicitly. A NEGATIVE id
        # aliases too (it wraps around to count from the last patient), and a fractional
        # one is truncated to its integer part by the gathers' int cast.
        ids = numpy.asarray(X_arr[:, 0], dtype=float)
        if ids.size == 0:
            return
        if not numpy.all(ids == numpy.round(ids)):
            raise ValueError("patient ids must be integers; got a non-integer id "
                             f"{ids[ids != numpy.round(ids)][0]}.")
        min_id = int(ids.min())
        if min_id < 0:
            raise ValueError(
                f"patient id {min_id} < 0; the model only has latent codes for training "
                f"patients [0, total_num_patients={self.total_num_patients}).")
        max_id = int(ids.max())
        if max_id >= self.total_num_patients:
            raise ValueError(
                f"patient id {max_id} >= total_num_patients "
                f"({self.total_num_patients}); the model only has latent codes for "
                "training patients [0, total_num_patients). Predicting for an unseen "
                "patient is not supported."
            )
