"""mean_function.py -- pluggable GP mean function m(x) for the LSGP models.

The latent logit is ``f = m(x) + g``, ``g ~ GP(0, K)`` the zero-mean (inducing) GP. Without a
mean the sparse predictor reverts to ``sigmoid(0) = 1/2`` wherever inducing support is thin
(data-poor / cold-start regions) -- badly miscalibrated for a low-base-rate outcome; a mean makes
it revert to ``m(x)`` (e.g. the pooled logistic trend) instead. Shared by both the Pólya-Gamma and
sparse-variational LSGP models (each adds ``m(x)`` to its per-row ``E[f]``); the default is
:class:`LinearMean`.
"""
from __future__ import annotations

from abc import ABC, abstractmethod

import jax.numpy as jnp
import numpyro



class MeanFunction(ABC):
    """Prior mean of the GP logit, ``m(x)``, added as a per-row offset: ``logit = m(x) + f`` with
    ``f ~ GP(0, K)``. Only the **x-block** is passed (the shared trend is a function of the
    features; per-patient structure is the GP's job through ``z``), so ``m`` is code-independent.

    Subclass to change the parametric form: implement ``__call__(params, feat)`` (map ``feat``
    ``(n, Dx)`` -> offsets ``(n,)``) and, if it has parameters, ``numpyro_params()``. The
    model default is :class:`LinearMean`; pass ``mean_fn=ZeroMean()`` for a zero-mean GP.
    ``configure`` / ``set_training_data`` / ``numpyro_params`` have working defaults, so a
    parameterless mean needs only ``__call__``."""

    def configure(self, Dx, Dz, seed):
        self.Dx, self.Dz, self.seed = Dx, Dz, seed
        return self

    def set_training_data(self, X, y):
        """Hook to warm-start the mean from the training rows (``X`` = ``[ppt_id, features...]``
        array, ``y`` = labels), called by ``LSGP.fit`` before optimizing. No-op by default;
        :class:`LinearMean` overrides it to fit a pooled logistic regression."""
        return self

    def numpyro_params(self):
        return {}

    @abstractmethod
    def __call__(self, params, feat):
        """Map ``feat`` ``(n, Dx)`` (the x-block, ppt_id already dropped) to offsets ``(n,)``."""


class ZeroMean(MeanFunction):
    """No mean (``m(x) = 0``) -- the original zero-mean GP."""

    def __call__(self, params, feat):
        return jnp.zeros(feat.shape[0], dtype=feat.dtype)


class ConstantMean(MeanFunction):
    """Constant (intercept-only) mean ``m(x) = b`` -- a single learnable scalar, param ``mean_b`` ().

    A middle ground between :class:`ZeroMean` and :class:`LinearMean`. A zero mean starts at
    ``sigmoid(0) = 0.5`` and, on a low-base-rate outcome, can stall at the base rate until the GP
    learns the offset; a linear mean's per-feature slopes can absorb the shared trend and drive the
    amortized codes to collapse onto the prior. A constant mean sets the prior log-odds to the base
    rate but has no slopes, so the codes stay free to carry per-patient structure.

    ``warm_start=True`` (default) initializes ``b`` to the base-rate logit ``logit(mean(y))`` of the
    pooled training rows, so the model starts at the prevalence instead of 0.5; being
    code-independent, it cannot collapse the codes. ``warm_start=False`` starts at 0."""

    def __init__(self, warm_start=True):
        self.warm_start = warm_start
        self._init_b = None

    def set_training_data(self, X, y):
        if not self.warm_start:
            return self
        import numpy as _np
        yy = _np.asarray(y).astype(float).ravel()
        p = float(_np.clip(yy.mean(), 1e-3, 1 - 1e-3))
        self._init_b = float(_np.log(p / (1.0 - p)))
        return self

    def numpyro_params(self):
        b0 = jnp.zeros(()) if self._init_b is None else jnp.asarray(self._init_b)
        return {"mean_b": numpyro.param("mean_b", b0)}

    def __call__(self, params, feat):
        return jnp.full(feat.shape[0], params["mean_b"], dtype=feat.dtype)


class LinearMean(MeanFunction):
    """Linear (pooled-logit) mean ``m(x) = w . x + b`` -- the shared trend a pooled logistic
    regression would learn, leaving the GP to model per-patient residual structure. Params
    ``mean_w`` (Dx,) / ``mean_b`` () are learned jointly with the rest.

    ``warm_start=True`` **initializes** ``(w, b)`` to a scikit-learn ``LogisticRegression`` fit on the
    pooled training rows (so the GP starts at the pooled trend, never the 0.5 collapse); the params stay
    learnable and are refined during training. ``warm_start=False`` (default) starts at 0: the pooled
    warm start can pre-explain the signal and drive the amortized codes to collapse onto the prior,
    while a zero start can stall at the base rate on hard, imbalanced data."""

    def __init__(self, warm_start=False):
        self.warm_start = warm_start
        self._init_w = None
        self._init_b = None

    def set_training_data(self, X, y):
        if not self.warm_start:
            return self
        import numpy as _np
        from sklearn.linear_model import LogisticRegression
        feat = _np.asarray(X[:, 1:])                              # x-block (drop ppt_id)
        yy = _np.asarray(y).astype(int).ravel()
        if len(_np.unique(yy)) < 2:                               # single-class -> just the base rate
            p = float(_np.clip(yy.mean(), 1e-3, 1 - 1e-3))
            self._init_w = _np.zeros(self.Dx)
            self._init_b = float(_np.log(p / (1.0 - p)))
        else:
            lr = LogisticRegression(max_iter=5000).fit(feat, yy)
            self._init_w = lr.coef_.ravel().astype(float)
            self._init_b = float(lr.intercept_[0])
        return self

    def numpyro_params(self):
        w0 = jnp.zeros(self.Dx) if self._init_w is None else jnp.asarray(self._init_w)
        b0 = jnp.zeros(()) if self._init_b is None else jnp.asarray(self._init_b)
        return {"mean_w": numpyro.param("mean_w", w0), "mean_b": numpyro.param("mean_b", b0)}

    def __call__(self, params, feat):
        return feat @ params["mean_w"] + params["mean_b"]
