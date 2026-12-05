"""inducing_points.py -- the inducing points of the sparse GP.

:class:`InducingPoints` holds a free ``(M, Dx+Dz)`` matrix of inducing inputs. Its ``K_mm``
square root is a :class:`DenseCholeskyFactor`, behind the :class:`CholeskyFactor` interface the
models use for triangular solves.
"""

from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.scipy.linalg as jsl
import numpyro
import numpyro.distributions as D
import numpyro.distributions.constraints as C
import chex


jax.config.update('jax_enable_x64', True)

from .kernels import compute_kernel, add_to_diagonal


# ---------------------------------------------------------------------------
class CholeskyFactor(ABC):
    """Abstract Cholesky factor: L s.t. ``L @ L.T = K_mm + jitter*I``.

    Encapsulates the factor behind a uniform
    interface so model code never calls ``jsl.solve_triangular`` directly.
    """

    @abstractmethod
    def solve(self, V: jnp.ndarray) -> jnp.ndarray:
        """Compute ``L⁻¹ V``.  ``V`` shape ``(M, k)`` → ``(M, k)``."""

    @abstractmethod
    def solve_T(self, V: jnp.ndarray) -> jnp.ndarray:
        """Compute ``L⁻ᵀ V``.  ``V`` shape ``(M, k)`` → ``(M, k)``."""

    @abstractmethod
    def log_diagonal_sum(self) -> jnp.ndarray:
        """``sum(log(diag(L)))``.  Use ``2 × this`` for ``log|K_mm|``."""

    @abstractmethod
    def to_scale_tril(self) -> jnp.ndarray:
        """Dense ``(M, M)`` lower-triangular ``L``.  Required by NumPyro
        distributions that need a concrete matrix (e.g.
        ``MultivariateNormal(scale_tril=…)``)."""


class DenseCholeskyFactor(CholeskyFactor):
    """Wraps a dense ``(M, M)`` lower-triangular Cholesky factor."""

    def __init__(self, L: jnp.ndarray):
        self.L = L

    def solve(self, V):
        return jsl.solve_triangular(self.L, V, lower=True)

    def solve_T(self, V):
        return jsl.solve_triangular(self.L.T, V, lower=False)

    def log_diagonal_sum(self):
        return jnp.sum(jnp.log(jnp.diag(self.L)))

    def to_scale_tril(self):
        return self.L


class InducingPoints:
    """Sparse-GP inducing points: ``M`` free locations in the joint ``[x, z]`` space, stored as
    separate ``(M, Dx)`` and ``(M, Dz)`` params (``'x_inducing'`` and ``'z_inducing'``) that are
    concatenated before use.

    :meth:`configure` is called by ``LSGP.__init__`` once the model dimensions (``Dx``, ``Dz``)
    are known. :meth:`numpyro_params` is called **inside a NumPyro trace** (``_elbo`` /
    ``_predictive``) to register the parameters and return them as an ``ip_params`` array.
    :meth:`Kmm_and_L` and :meth:`Knm` consume ``ip_params`` to build the kernel matrices the
    model needs.

    Args:
        Ni: Number of inducing points ``M``.
        x_constraint: NumPyro constraint on the inducing points' feature coordinates, e.g.
            ``constraints.unit_interval`` for features scaled to ``[0, 1]``. Defaults to
            ``constraints.real`` (no constraint).
        z_constraint: NumPyro constraint on the inducing points' code coordinates. Defaults
            to ``constraints.real`` (no constraint).
        chunk_size: If set, the ``K_mm`` / ``K_nm`` kernel evaluations are computed in
            row-chunks of this many rows (see :func:`kernels.compute_kernel`), bounding
            peak memory instead of materializing the full pairwise tensor, for large ``M``
            on a memory-limited device; ``None`` (default) computes them in one vmapped pass.
    """

    def __init__(self, Ni: int, x_constraint=C.real, z_constraint=C.real, chunk_size=None):
        self._Ni = Ni
        self.x_constraint = x_constraint
        self.z_constraint = z_constraint
        self.chunk_size = chunk_size
        self.Dx = self.Dz = None      # set by configure

    @property
    def M(self) -> int:
        """Total number of inducing points."""
        return self._Ni

    def configure(self, Dx: int, Dz: int, seed: int) -> 'InducingPoints':
        """Inject the model dimensions. Mutates ``self`` and returns it for chaining."""
        self.Dx, self.Dz = Dx, Dz
        return self

    def numpyro_params(self):
        """Register the inducing inputs as ``numpyro.param`` sites and return them as one
        ``(M, Dx + Dz)`` array. Must be called inside a NumPyro trace."""
        M, Dx, Dz = self._Ni, self.Dx, self.Dz

        def x_init_fn(key):
            kx, _ = jrandom.split(key)
            return D.Uniform(0.0, 1.0).sample(kx, (M, Dx)).astype(jnp.float64)

        def z_init_fn(key):
            _, kz = jrandom.split(key)
            return D.Normal(0.0, 1.0).sample(kz, (M, Dz)).astype(jnp.float64)

        x_ind = numpyro.param('x_inducing', init_value=x_init_fn, constraint=self.x_constraint)
        z_ind = numpyro.param('z_inducing', init_value=z_init_fn, constraint=self.z_constraint)
        W = jnp.concatenate([x_ind, z_ind], axis=-1)
        chex.assert_shape(W, (M, Dx + Dz))
        return W

    def Kmm_and_L(self, ip_params, kernel_fn, hp, jitter: float):
        """Return ``(Kii, L)`` where ``Kii = K_mm + jitter*I`` (shape ``(M, M)``) and ``L`` is
        its :class:`CholeskyFactor` (``L.solve_T(L.solve(V)) = Kii^{-1} V``)."""
        W = ip_params       # (M, Dx+Dz)
        Kii = compute_kernel(kernel_fn, hp, W, W, chunk_size=self.chunk_size)
        Kii = add_to_diagonal(Kii, jitter)
        return Kii, DenseCholeskyFactor(jnp.linalg.cholesky(Kii))

    def Knm(self, ip_params, kernel_fn, hp, XZ: jnp.ndarray) -> jnp.ndarray:
        """Return the ``(len(XZ), M)`` cross-kernel ``K_nm`` between data rows ``XZ`` and the
        inducing points."""
        W = ip_params       # (M, Dx+Dz)
        return compute_kernel(kernel_fn, hp, XZ, W, chunk_size=self.chunk_size)   # (n, M)
