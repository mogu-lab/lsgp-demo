"""set_encoder.py -- permutation-invariant set encoders for the LSGP.

A *set encoder* maps a set of vectors to a single fixed-size vector, invariantly to the
ordering of the set's elements. The LSGP uses one for the amortized ``q(z_n | X_n, y_n)``
(over a patient's ``[x, y]`` rows) and, in the sparse variational model, for the amortized
``q(U | Z)`` (over the latent codes).

This module defines:

* :class:`SetEncoder` -- an abstract ``eqx.Module`` interface;
* :class:`DeepSet` -- a DeepSets encoder (Zaheer et al., 2017), permutation-invariant.

Both are Equinox modules. Register one inside a NumPyro model with
:func:`numpyro.contrib.module.eqx_module`, which partitions the module's
array leaves into a ``numpyro.param`` and returns the live module::

    module = DeepSet(in_dim, hidden_dim, depth, out_dim, key=...)  # outside model
    net = eqx_module("amortized_qu", module)                       # inside model
    out = net(z)
"""

from __future__ import annotations

from abc import abstractmethod

import jax
import jax.numpy as jnp
import jax.random as jrandom
import chex
import equinox as eqx



def apply_pointwise(fn, x):
    """Apply ``fn``, which maps a single vector ``(D,) -> (E,)``, over the last
    axis of ``x`` ``(..., D)``, returning ``(..., E)`` for arbitrary leading
    (batch / set) dimensions."""
    chex.assert_rank(x, {1, 2, 3})
    flat = x.reshape(-1, x.shape[-1])
    out = jax.vmap(fn)(flat)
    return out.reshape(x.shape[:-1] + (out.shape[-1],))


class SetEncoder(eqx.Module):
    """Map a set ``z`` of shape ``(..., P, in_dim)`` to ``(..., out_dim)``.

    Concrete encoders (e.g. :class:`DeepSet`) are invariant to permutations of the ``P``
    set elements -- required for the ``q(U | z)`` path, whose input is an unordered set of
    codes.
    Concrete subclasses are Equinox modules; register their weights with
    :func:`numpyro.contrib.module.eqx_module` before calling them in a model.

    The ``in_dim`` / ``hidden_dim`` / ``out_dim`` static fields record the
    architecture and back the ``chex`` shape assertions in each forward pass.
    """

    in_dim: int = eqx.field(static=True)
    hidden_dim: int = eqx.field(static=True)
    out_dim: int = eqx.field(static=True)

    @abstractmethod
    def __call__(self, z, mask=None):
        """Encode the set ``z`` ``(..., P, in_dim)`` to ``(..., out_dim)``.

        ``mask`` is an optional ``(..., P)`` array marking which of the ``P`` set
        elements are real (nonzero / True) vs. padding (zero / False). It lets a
        ragged set be passed as a padded rectangle without the padding polluting the
        permutation-invariant pool. ``mask=None`` treats every element as real. At least one element per set must be real.
        """
        raise NotImplementedError


class DeepSet(SetEncoder):
    """DeepSets encoder (Zaheer et al., 2017): ``rho( mean_i phi(z_i) )``.

    An MLP ``phi`` is applied to each set element, the results are mean-pooled
    (the permutation-invariant step), and an MLP ``rho`` maps the pooled vector
    to the output. ``phi`` and ``rho`` are ``eqx.nn.MLP``s, each with ``depth``
    hidden layers of width ``hidden_dim``.

    Args:
      in_dim:      dimensionality of each set element (``Dz``).
      hidden_dim:  width of the encoder/decoder hidden layers.
      depth:       number of hidden layers in each MLP.
      out_dim:     dimensionality of the decoded output.
      key:         PRNG key for weight initialization.
      activation:  hidden-layer nonlinearity.
    """

    encoder: eqx.nn.MLP
    decoder: eqx.nn.MLP

    def __init__(self, in_dim, hidden_dim, depth, out_dim, key, activation=jax.nn.tanh):
        self.in_dim = in_dim
        self.hidden_dim = hidden_dim
        self.out_dim = out_dim
        k_enc, k_dec = jrandom.split(key)
        self.encoder = eqx.nn.MLP(
            in_dim, hidden_dim, hidden_dim, depth, activation=activation, key=k_enc,
        )
        self.decoder = eqx.nn.MLP(
            hidden_dim, out_dim, hidden_dim, depth, activation=activation, key=k_dec,
        )

    def __call__(self, z, mask=None):
        chex.assert_axis_dimension(z, -1, self.in_dim)
        encoded = apply_pointwise(self.encoder, z)   # (..., P, hidden)
        chex.assert_axis_dimension(encoded, -1, self.hidden_dim)
        if mask is None:
            aggregated = encoded.mean(axis=-2)       # pool over set elements
        else:
            chex.assert_equal_shape([mask, z[..., 0]])   # mask is (..., P)
            # treat nonzero entries as real, so the contract is "nonzero = real"
            # rather than a weighted mean.
            m = (mask > 0).astype(encoded.dtype)[..., None]   # (..., P, 1)
            # masked mean: padded rows contribute 0; clip the denom so an all-real
            # set is exact and a degenerate empty set can't divide by zero.
            aggregated = (encoded * m).sum(axis=-2) / jnp.clip(m.sum(axis=-2), 1.0)
        chex.assert_axis_dimension(aggregated, -1, self.hidden_dim)
        out = apply_pointwise(self.decoder, aggregated)
        chex.assert_axis_dimension(out, -1, self.out_dim)  # (..., out_dim)
        return out
