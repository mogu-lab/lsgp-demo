from abc import ABC, abstractmethod

import jax
import jax.numpy as jnp
import jax.random as jrandom
import jax.nn as jnn
import chex
import equinox as eqx
import numpyro
import numpyro.distributions.constraints as C
import numpyro.handlers as H
from numpyro.contrib.module import eqx_module

jax.config.update('jax_enable_x64', True)


EPSILON = 1e-4
# Floor on the self-similarity used to normalize the latent marginal to a correlation,
# guarding the divide (e.g. for an amplitude-scaled z-kernel with a tiny amplitude).
_SELF_SIM_FLOOR = 1e-30


def compute_kernel(
        kernel_fn,
        kernel_hyperparameters,
        X1,
        X2,
        chunk_size=None,
):
    chex.assert_rank((X1, X2), 2)
    chex.assert_equal_shape_suffix((X1, X2), 1)

    def per_row(x1):
        return jax.vmap(lambda x2: kernel_fn(x1, x2, **kernel_hyperparameters))(X2)

    if chunk_size is None:
        K = jax.vmap(per_row)(X1)
    else:
        # Row-chunked over X1: bounds the peak intermediate to ~(chunk_size, len(X2), D)
        # instead of the full (len(X1), len(X2), D) pairwise tensor, which can run out of
        # memory at large M. `lax.map` scans over row
        # batches (sequential forward, so the forward is bounded), and `jax.checkpoint` on
        # the per-row fn makes the *backward* recompute each batch's intermediate rather
        # than stacking it across batches -- otherwise reverse-mode would re-materialise the
        # whole (n, M, D) tensor as scan residuals. Numerically identical to the unchunked
        # path; only the memory/'compute schedule differs.
        K = jax.lax.map(jax.checkpoint(per_row), X1, batch_size=chunk_size)

    chex.assert_shape(K, (X1.shape[-2], X2.shape[-2]))
    return K


def compute_kernel_diag(
        kernel_fn,
        kernel_hyperparameters,        
        X,
):
    K = jax.vmap(lambda x: kernel_fn(x, x, **kernel_hyperparameters))(X)
    chex.assert_shape(K, (X.shape[0],))
    return K


def add_to_diagonal(M, v):
    chex.assert_shape(M, (M.shape[0], M.shape[0]))
    indices = jnp.diag_indices(M.shape[0])
    return M.at[indices].add(v)


def split_xz(xz1, xz2, Dx, Dz):
    chex.assert_shape((xz1, xz2), (Dx + Dz,))

    x1 = xz1[..., :Dx]
    x2 = xz2[..., :Dx]
    chex.assert_shape((x1, x2), (Dx,))

    z1 = xz1[..., Dx:]
    z2 = xz2[..., Dx:]
    chex.assert_shape((z1, z2), (Dz,))

    return x1, x2, z1, z2


def _input_selector(space, Dx, Dz):
    """How a full ``(xz1, xz2)`` pair is reduced to the vectors a base kernel sees,
    plus that vector's dimension ``D``. ``space='x'`` uses the features only (a
    ``kernel_x``); ``space='z'`` uses the z block only (a ``kernel_z`` similarity on the
    latent codes); ``space='xz'`` uses the whole input (the ``ProductKernel``, which hands
    it to each factor). ``take`` also asserts the incoming
    ``(Dx + Dz,)`` shape. Used by ``Kernel`` so every kernel's slice handling and
    input check live in one place."""
    if space == 'xz':
        def take(xz1, xz2):
            chex.assert_shape((xz1, xz2), (Dx + Dz,))
            return xz1, xz2
        return take, Dx + Dz
    if space == 'z':
        def take(xz1, xz2):
            _, _, z1, z2 = split_xz(xz1, xz2, Dx, Dz)   # asserts (Dx+Dz,) and (Dz,)
            return z1, z2
        return take, Dz
    if space == 'x':
        def take(xz1, xz2):
            x1, x2, _, _ = split_xz(xz1, xz2, Dx, Dz)   # asserts (Dx+Dz,) and (Dx,)
            return x1, x2
        return take, Dx
    raise ValueError(f"unknown space '{space}' (expected 'xz', 'z', or 'x').")


def calc_angular_dependence(n, theta):
    """Angular function J_n(theta) of the order-n arc-cosine kernel
    (Cho & Saul, 2009, Table 1)."""
    theta = jnp.clip(theta, 1e-5, jnp.pi - 1e-5)
    if n == 0:
        return jnp.pi - theta
    elif n == 1:
        return jnp.sin(theta) + (jnp.pi - theta) * jnp.cos(theta)
    elif n == 2:
        return 3 * jnp.sin(theta) * jnp.cos(theta) + (jnp.pi - theta) * (1 + 2 * jnp.cos(theta) ** 2)
    else:
        raise NotImplementedError(f"J_n for n={n} not implemented")


# --------------------------------------------------------------------------- #
# Shared kernel math (factored out so the ARD / linear forms have one definition,
# reused by several Kernel subclasses).
# --------------------------------------------------------------------------- #
def ard_rbf(v1, v2, importance):
    """ARD radial-basis kernel on two vectors with per-dimension ``importance``
    (inverse lengthscales):  ``exp(-1/2 sum_d importance_d^2 (v1_d - v2_d)^2)``.
    Unit diagonal, PSD. The shared core of ``ARDKernel`` and ``MonotoneWarpKernel``."""
    sq_diff = (jnp.sum((v1 * importance) ** 2.0)
               + jnp.sum((v2 * importance) ** 2.0)
               - 2.0 * jnp.sum(v1 * v2 * importance ** 2.0))
    chex.assert_shape(sq_diff, ())
    k = jnp.exp(-0.5 * sq_diff)
    chex.assert_shape(k, ())
    return k


def linear_dot(a1, a2, c1, c2, b_prod, v_prod):
    """Linear (dot-product) kernel with per-point centers ``c1, c2`` and the
    bias / slope products ``b_prod, v_prod``:
    ``b_prod + v_prod * <a1 - c1, a2 - c2>``. PSD (an inner product of the features
    ``[sqrt(b), sqrt(v)(a - c)]``). Used by ``LinearKernel`` (fixed ``c``, scalar
    ``b2``/``v2``)."""
    k = (b_prod + v_prod * jnp.dot(a1 - c1, a2 - c2)).squeeze()
    chex.assert_shape(k, ())
    return k


class Kernel(ABC):
    """A base kernel over the ``space``-selected slice of the ``(x, z)`` input.

    Subclasses implement ``_kernel(v1, v2, **hp)`` (the scalar kernel on the selected
    vectors, each shape ``(self.D,)``) and -- if they have learnable parameters --
    override ``hyperparameters()`` (register them as ``numpyro.param`` sites and return
    them as the kwargs ``_kernel`` expects). The base owns everything shared:

    * slice selection via ``_input_selector(space)`` -> ``self.take`` / ``self.D``;
    * the incoming ``(Dx + Dz,)`` shape assertion (in ``self.take``) and the scalar
      output assertion (in ``__call__``);
    * the callable interface the consumers use -- a ``Kernel`` instance *is* the
      ``kernel_fn`` (``compute_kernel`` / ``ProductKernel`` call it directly),
      and ``instance.hyperparameters`` is the HP getter.

    ``space='x'`` makes a ``kernel_x`` on the features; ``space='z'`` a ``kernel_z`` on the
    latent codes; ``space='xz'`` takes the full input (used by :class:`ProductKernel`)."""

    def __init__(self, key, Dx, Dz, space):
        self.key, self.Dx, self.Dz, self.space = key, Dx, Dz, space
        self.take, self.D = _input_selector(space, Dx, Dz)

    def hyperparameters(self):
        """Register and return this kernel's numpyro params (default: none)."""
        return {}

    @abstractmethod
    def _kernel(self, v1, v2, **hp):
        """Scalar kernel value on the selected vectors ``v1, v2`` (shape ``(self.D,)``)."""

    def __call__(self, xz1, xz2, **hp):
        v1, v2 = self.take(xz1, xz2)        # asserts the (Dx + Dz,) input shape
        k = self._kernel(v1, v2, **hp)
        chex.assert_shape(k, ())
        return k


class ARDKernel(Kernel):
    """ARD radial-basis kernel  k = exp(-1/2 sum_d imp_d^2 (a_d - b_d)^2)  (unit
    diagonal, PSD). The default LSGP z-similarity (``ard_z``)."""

    def hyperparameters(self):
        return dict(importance=numpyro.param(
            'importance', init_value=jnp.ones(self.D), constraint=C.positive))

    def _kernel(self, v1, v2, importance):
        chex.assert_shape((v1, v2, importance), (self.D,))
        return ard_rbf(v1, v2, importance)


class ConstantKernel(Kernel):
    """Constant kernel  k = 1  for every pair (the all-ones Gram, PSD as ``1 1^T``).

    As a z-kernel (``constant_z``) this makes ``K^z == 1``, so a ``ProductKernel`` reduces to
    ``K = K^x * 1 = K^x``: the codes ``z`` no longer enter the kernel and every patient shares one
    GP. It is the LSGP with its **personalization / similarity channel switched off**: a shared GP
    built from the same machinery, and, by construction, the fully collapsed similarity (all
    patients deemed alike). No hyperparameters (a learnable constant would just be a global
    amplitude, which ``K^x`` already carries)."""

    def _kernel(self, v1, v2):
        chex.assert_shape((v1, v2), (self.D,))
        return jnp.asarray(1.0, dtype=jnp.float64)


class LinearKernel(Kernel):
    """Plain linear (dot-product) kernel  k = b2 + v2 <a - c, b - c>  (PSD;
    k = <phi_i, phi_j> with phi = [sqrt(b2), sqrt(v2)(.-c)])."""

    def hyperparameters(self):
        return dict(
            linear_c=numpyro.param('linear_c', init_value=jnp.zeros(self.D), constraint=C.real),
            linear_b2=numpyro.param(
                'linear_b2', init_value=jnp.ones(1), constraint=C.positive) + EPSILON,
            linear_v2=numpyro.param(
                'linear_v2', init_value=jnp.ones(1), constraint=C.positive) + EPSILON)

    def _kernel(self, v1, v2, linear_c, linear_b2, linear_v2):
        chex.assert_shape((v1, v2, linear_c), (self.D,))
        chex.assert_shape((linear_b2, linear_v2), (1,))
        # fixed shared center linear_c; bias/slope are the scalar params themselves.
        return linear_dot(v1, v2, linear_c, linear_c, linear_b2, linear_v2)


class ArcCosKernel(Kernel):
    """Order-``order`` arc-cosine kernel (Cho & Saul, 2009) -- PSD by construction (the
    n-th moment of a step/ramp random feature), no hyperparameters. ``order=1`` is the
    ReLU-like default. See https://arxiv.org/pdf/1112.3712 ."""

    def __init__(self, key, Dx, Dz, space, order=1):
        super().__init__(key, Dx, Dz, space)
        self.order = order

    def _kernel(self, v1, v2):
        chex.assert_shape((v1, v2), (self.D,))
        n1 = jnp.linalg.norm(v1) + 1e-8
        n2 = jnp.linalg.norm(v2) + 1e-8
        cos_theta = jnp.clip(jnp.dot(v1, v2) / (n1 * n2), -1.0, 1.0)
        theta = jnp.arccos(cos_theta)
        chex.assert_shape((n1, n2, theta), ())
        j_n = calc_angular_dependence(self.order, theta)
        K = (1.0 / jnp.pi) * n1 ** self.order * n2 ** self.order * j_n
        chex.assert_shape(K, ())
        return K


class NNErfKernel(Kernel):
    """Neural-network (erf) kernel (Williams, 1998; Rasmussen & Williams eq. 4.29) on
    the bias-augmented slice, with isotropic learned weight variance ``sigma``:

        k(a, b) = (2/pi) arcsin( 2 sigma <a~, b~> /
                  sqrt((1 + 2 sigma <a~, a~>)(1 + 2 sigma <b~, b~>)) ),   a~ = [a, 1].

    PSD for sigma > 0. The arcsin argument -- a correlation, analytically in [-1, 1] --
    is clipped for float safety."""

    def hyperparameters(self):
        return dict(nn_erf_sigma=numpyro.param(
            'nn_erf_sigma', init_value=jnp.ones(1), constraint=C.positive) + EPSILON)

    def _kernel(self, v1, v2, nn_erf_sigma):
        chex.assert_shape((v1, v2), (self.D,))
        chex.assert_shape(nn_erf_sigma, (1,))
        a = jnp.concatenate([v1, jnp.ones(1)], axis=-1)
        b = jnp.concatenate([v2, jnp.ones(1)], axis=-1)
        chex.assert_shape((a, b), (self.D + 1,))
        num = 2.0 * nn_erf_sigma * jnp.dot(a, b)
        den = jnp.sqrt((1.0 + 2.0 * nn_erf_sigma * jnp.dot(a, a))
                       * (1.0 + 2.0 * nn_erf_sigma * jnp.dot(b, b)))
        arg = jnp.clip((num / den).squeeze(), -1.0 + 1e-7, 1.0 - 1e-7)
        chex.assert_shape(arg, ())
        K = (2.0 / jnp.pi) * jnp.arcsin(arg)
        chex.assert_shape(K, ())
        return K


# softplus^{-1}(1): a raw value whose softplus is 1, so a warp initialized here starts at
# unit slope (~ the identity), reducing the warped kernel to a stationary ARD RBF at init.
_INV_SOFTPLUS_1 = float(jnp.log(jnp.expm1(1.0)))


class _MonotonePerDimWarp(eqx.Module):
    """Per-dimension monotone-increasing warp
    ``phi_d(v) = softplus(a_d) v + sum_k softplus(w_dk) sigmoid(softplus(b_dk) v + c_dk)``.
    Each ``phi_d`` is a positive linear term plus a positive-weighted sum of increasing
    sigmoids, so ``dphi_d/dv > 0`` -- strictly increasing, per axis independently. A flexible
    monotone (order-preserving) bijection R -> R on each dimension; ``K`` sets its resolution.
    Initialized to ~ the identity (unit linear slope, tiny sigmoid weights). Monotonicity is
    enforced exactly, by functional form (a sigmoid network with non-negative weights is
    increasing; Archer & Wang, Decision Sciences 24(1), 1993)."""

    a: jnp.ndarray   # (D,)    raw linear slope  -> softplus > 0  (guarantees strict monotonicity)
    w: jnp.ndarray   # (D, K)  raw sigmoid weights -> softplus >= 0
    b: jnp.ndarray   # (D, K)  raw sigmoid slopes  -> softplus > 0  (each sigmoid increasing)
    c: jnp.ndarray   # (D, K)  sigmoid biases (free): where each hinge turns on

    def __init__(self, D, K, key):
        kw, kc = jrandom.split(key)
        self.a = jnp.full((D,), _INV_SOFTPLUS_1)          # softplus(a)=1 -> identity slope
        self.w = 0.01 * jrandom.normal(kw, (D, K))        # near-zero hinges -> ~ identity
        self.b = jnp.zeros((D, K))
        self.c = jrandom.normal(kc, (D, K))               # spread the hinge locations

    def __call__(self, v):
        chex.assert_rank(v, 1)
        lin = jnn.softplus(self.a) * v                                          # (D,)
        hinge = jnp.sum(jnn.softplus(self.w) * jnn.sigmoid(
            jnn.softplus(self.b) * v[:, None] + self.c), axis=-1)               # (D,)
        return lin + hinge


class MonotoneWarpKernel(Kernel):
    """ARD kernel on a **monotone-warped** slice: ``phi = warp(v)``, then
    ``exp(-1/2 sum_d imp_d^2 (phi(v1)_d - phi(v2)_d)^2)``. Because ``phi`` is an
    order-preserving (monotone) bijection, it **never scrambles which codes are near** -- so
    ``k`` stays a faithful, monotone-in-warped-distance proximity measure -- yet it is
    **non-stationary**: ``phi`` compresses some regions and stretches others, i.e. a locally
    varying effective lengthscale. At init ``phi ~= identity``, so it
    **starts at ``ard_z``** and departs monotonically; the lengthscale is the ARD
    ``importance`` in warped space.

    References. The construction -- a *monotone* input warp composed with a stationary kernel to
    get non-stationarity without losing order -- is **input warping**: Snoek, Swersky, Zemel &
    Adams, "Input Warping for Bayesian Optimization of Non-Stationary Functions", ICML 2014
    (arXiv:1402.0929). (They warp with a Beta/Kumaraswamy CDF; here the warp is instead a
    *monotone network* -- see :class:`_MonotonePerDimWarp` -- which
    is strictly more flexible, at the cost of Snoek's [0,1] bijection being on an unbounded
    domain.)

    Registry key ``warped_z`` (``space='z'``): a **per-dimension** monotone warp
    (axis-aligned, interpretable). The eqx warp module is registered in-trace via
    ``eqx_module`` under a space-specific name."""

    _PERDIM_HINGES = 8

    def __init__(self, key, Dx, Dz, space):
        super().__init__(key, Dx, Dz, space)
        _, key_w = jrandom.split(key)
        self.warp = _MonotonePerDimWarp(self.D, self._PERDIM_HINGES, key_w)

    def hyperparameters(self):
        name = f'warp_{self.space}_net'
        return dict(
            importance=numpyro.param(
                'importance', init_value=jnp.ones(self.D), constraint=C.positive),
            warp_net=eqx_module(name, self.warp))

    def _kernel(self, v1, v2, importance, warp_net):
        chex.assert_shape((v1, v2, importance), (self.D,))
        w1 = warp_net(v1)
        w2 = warp_net(v2)
        chex.assert_shape((w1, w2), (self.D,))
        return ard_rbf(w1, w2, importance)


class AmplitudeScaledKernel(Kernel):
    """Wrap a z-kernel ``base`` (a correlation, unit diagonal) with a per-code **amplitude**::

        K(z, z') = sigma(z) * sigma(z') * base(z, z'),   sigma(z) = softplus(MLP(z)) > 0.

    This turns any correlation z-kernel into a **covariance** whose diagonal
    ``K(z, z) = sigma(z)^2`` is a learned, code-amortized per-patient amplitude, while the
    normalized off-diagonal ``K(z, z') / sqrt(K(z,z) K(z',z')) = base(z, z')`` is unchanged.
    Paired with a **pure-x** ``K^x`` in a :class:`ProductKernel`, it adds per-patient signal
    strength while keeping the similarity -- the normalized off-diagonal -- *identified*: the
    amplitude lives on the diagonal, the similarity on the normalized off-diagonal, and the two
    cannot trade.

    ``base`` is any ``space='z'`` :class:`Kernel` instance (``ard_z``, ``warped_z``, ...); the
    amplitude MLP (``D -> 1``, two hidden layers of ``hidden``, tanh) registers in-trace via
    ``eqx_module`` as ``amp_net``, and ``base``'s own HPs are scoped under ``base/``.
    Read out through a :class:`ProductKernel`, ``latent_similarity`` returns exactly ``base``:
    the normalization divides the amplitude out, so the adjacency stays a comparable similarity.
    The amplitude itself is a training-time quantity only -- it shapes ``K^z`` and hence the fit,
    but it is deliberately not surfaced as a read-out."""

    def __init__(self, key, Dx, Dz, base, hidden=64, layers=2):
        super().__init__(key, Dx, Dz, space=base.space)
        self.base = base
        _, key_w = jrandom.split(key)
        self.mlp = eqx.nn.MLP(self.D, 1, hidden, layers, activation=jnn.tanh, key=key_w)

    def hyperparameters(self):
        with H.scope(prefix='base'):
            hp_base = self.base.hyperparameters()
        return dict(hp_base=hp_base, amp_net=eqx_module('amp_net', self.mlp))

    def _amplitude(self, v, amp_net):
        return jnn.softplus(amp_net(v)[0])               # scalar sigma(z) > 0

    def _kernel(self, v1, v2, hp_base, amp_net):
        s1 = self._amplitude(v1, amp_net)
        s2 = self._amplitude(v2, amp_net)
        k = self.base._kernel(v1, v2, **hp_base)
        chex.assert_shape((s1, s2, k), ())
        return s1 * s2 * k


# Selectable kernels by string key. The x-kernels act on the survey features only
# (space='x'), so K^x is shared across patients and the codes enter only through K^z.
_X_KERNELS = {
    'linear_x': LinearKernel,
    'ard_x':    ARDKernel,
    'arccos_x': ArcCosKernel,
    'nn_erf_x': NNErfKernel,
}

_Z_KERNELS = {
    'ard_z':      ARDKernel,
    'warped_z':   MonotoneWarpKernel,     # non-stationary but monotone (per-dim warp + RBF)
    'constant_z': ConstantKernel,         # K^z == 1: no personalization -> shared GP over x
}

# Prefix wrapping a z-kernel in an AmplitudeScaledKernel (e.g. 'amp_ard_z').
_AMP_PREFIX = 'amp_'


class JointKernel(Kernel):
    """A kernel over the full ``(x, z)`` input that, on top of the full kernel
    ``__call__(xz1, xz2)``, exposes a **z-marginal** -- the similarity between two latent codes
    alone -- which ``LSGP.compute_adjacency_matrix`` uses to build the patient graph from the
    learned codes (no fake zero-x padding). Subclasses implement the raw marginal
    ``_latent_covariance``; the base normalizes it to a correlation, ``latent_similarity``. Having a z-marginal *is* what makes a
    kernel "joint" here. The concrete one is ``ProductKernel`` (`K^x ⊙ K^z`, marginal = the
    ``K^z`` factor). **This is the kernel object LSGP consumes** (its ``self.kernel_fn``); the
    model reads its dimensions via ``get_Dx`` / ``get_Dz``."""

    def __init__(self, Dx, Dz):
        super().__init__(key=None, Dx=Dx, Dz=Dz, space='xz')   # always the full input

    def get_Dx(self):
        """Feature dimensionality ``Dx`` (the LSGP reads its dims from the kernel)."""
        return self.Dx

    def get_Dz(self):
        """Latent-code dimensionality ``Dz`` (the LSGP reads its dims from the kernel)."""
        return self.Dz

    @abstractmethod
    def _latent_covariance(self, z1, z2, **hp):
        """The RAW z-marginal ``k_z(z1, z2)`` -- a *covariance*, whose diagonal need not be 1
        (it is ``sigma(z)^2`` under an amplitude-scaled z-kernel). Subclasses implement this;
        callers should use :meth:`latent_similarity`, which normalizes it."""

    def latent_similarity(self, z1, z2, **hp):
        """Similarity between two latent codes ``z1, z2`` (each shape ``(Dz,)``), **normalized
        to a correlation**::

            latent_similarity(z1, z2) = k_z(z1, z2) / sqrt(k_z(z1, z1) * k_z(z2, z2))

        This is the quantity the patient graph is made of (``LSGP.compute_adjacency_matrix``),
        and it is normalized *here* rather than at the consumer so that no caller can obtain
        the entangled form by accident. For every ordinary (unit-diagonal) z-kernel the
        division is exactly 1 and this returns the kernel value untouched; for an
        :class:`AmplitudeScaledKernel` (``K^z = sigma sigma' base``) it returns exactly
        ``base`` -- the per-patient amplitude is *not* similarity, and is dropped here rather
        than left to contaminate the read-out. The two are identified precisely because they do
        not mix: amplitude on the diagonal, similarity on the normalized off-diagonal."""
        k12 = self._latent_covariance(z1, z2, **hp)
        k11 = self._latent_covariance(z1, z1, **hp)
        k22 = self._latent_covariance(z2, z2, **hp)
        denom = jnp.sqrt(jnp.clip(k11 * k22, _SELF_SIM_FLOOR, None))
        k = k12 / denom
        chex.assert_shape(k, ())
        return k


class ProductKernel(JointKernel):
    """Product of two kernels  K(xz1, xz2) = K^x(xz1, xz2) * K^z(xz1, xz2)  -- a
    ``JointKernel`` composed from an x-factor and a z-factor (both ``Kernel`` instances).
    Both factors receive the *full* (x, z) input and apply their own slice; their
    hyperparameters are registered under disjoint scopes ('kx/' for the x-factor, 'kz/'
    for the z-factor). Its z-marginal (which the base normalizes into ``latent_similarity``)
    is the z-factor evaluated on the codes directly. This is the ``JointKernel`` LSGP builds and
    consumes by default."""

    def __init__(self, x_kernel, z_kernel, Dx, Dz):
        super().__init__(Dx, Dz)              # JointKernel: full input, space='xz'
        self.x_kernel = x_kernel
        self.z_kernel = z_kernel

    def hyperparameters(self):
        with H.scope(prefix='kx'):
            hp_x = self.x_kernel.hyperparameters()
        with H.scope(prefix='kz'):
            hp_z = self.z_kernel.hyperparameters()
        # hp_x / hp_z stay as separate nested dicts, each passed to its own factor; the
        # 'kx/' vs 'kz/' scoping keeps the numpyro params disjoint even when the same base
        # kernel fills both roles (e.g. ard_x + ard_z -> kx/.. vs kz/..).
        return dict(hp_x=hp_x, hp_z=hp_z)

    def _kernel(self, v1, v2, hp_x, hp_z):
        # space='xz' -> v1, v2 are the full (x, z) vectors; hand them to each factor.
        kx = self.x_kernel(v1, v2, **hp_x)
        kz = self.z_kernel(v1, v2, **hp_z)
        chex.assert_shape((kx, kz), ())
        k = kx * kz
        chex.assert_shape(k, ())
        return k

    def _latent_covariance(self, z1, z2, hp_x, hp_z):
        # The raw z-marginal is the K^z factor on the codes directly (the base normalizes it
        # into latent_similarity). The z-factor
        # is a space='z' kernel whose _kernel operates on the z slice -- z1, z2 ARE that
        # slice, so call _kernel directly (no fake zero-x padding). hp_x is unused.
        chex.assert_shape((z1, z2), (self.Dz,))
        k = self.z_kernel._kernel(z1, z2, **hp_z)
        chex.assert_shape(k, ())
        return k


def kernel_initialization(kernel_x, kernel_z, Dx, Dz, key=None):
    """Build the model's product kernel ``K^x * K^z`` from string keys -- a ``ProductKernel``
    ready to pass straight to an LSGP. ``key`` seeds the kernels' neural-network weights.

    ``kernel_x`` is one of ``_X_KERNELS`` (``linear_x``, ``ard_x``, ``arccos_x``, ``nn_erf_x``);
    ``kernel_z`` is one of ``_Z_KERNELS`` (``ard_z``, ``warped_z``, ``constant_z``), optionally
    prefixed with ``amp_`` to wrap it in an :class:`AmplitudeScaledKernel` (a learned
    per-patient signal amplitude ``sigma(z)``). Unknown keys raise ``ValueError``."""
    assert key is not None
    if kernel_x not in _X_KERNELS:
        raise ValueError(f"unknown kernel_x '{kernel_x}' (expected one of {sorted(_X_KERNELS)}).")
    amp_z = kernel_z.startswith(_AMP_PREFIX)
    z_base = kernel_z[len(_AMP_PREFIX):] if amp_z else kernel_z
    if z_base not in _Z_KERNELS:
        raise ValueError(
            f"unknown kernel_z '{kernel_z}' (expected one of {sorted(_Z_KERNELS)}, "
            f"optionally prefixed with '{_AMP_PREFIX}').")
    kz = _Z_KERNELS[z_base](key, Dx, Dz, space='z')
    if amp_z:
        kz = AmplitudeScaledKernel(jrandom.fold_in(key, 10), Dx, Dz, base=kz)
    kx = _X_KERNELS[kernel_x](key, Dx, Dz, space='x')
    return ProductKernel(kx, kz, Dx, Dz)
