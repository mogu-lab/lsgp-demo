"""Latent Similarity Gaussian Processes (LSGPs).

An LSGP embeds each patient in a continuous latent space and forecasts each patient's risk by
drawing on patients with similar codes. The models expect a pandas DataFrame whose first column
is ``ppt_id`` (integer patient ids ``0..P-1``) followed by the features, and a binary label
Series. See the README for a worked example.
"""

from .model import LSGP  # the abstract base
from .inducing_points import (
    InducingPoints, CholeskyFactor, DenseCholeskyFactor,
)
from .sparse_variational_model import SparseVariationalLSGP
from .sparse_polya_gamma_model import SparsePolyaGammaLSGP, DecoupledPolyaGammaLSGP
from .mean_function import MeanFunction, ZeroMean, ConstantMean, LinearMean
from .variational_family import (
    VariationalPosterior,
    ZPosterior,
    UPosterior,
    MeanFieldZPosterior,
    AmortizedZPosterior,
    MeanFieldUPosterior,
    AmortizedUPosterior,
)
from .set_encoder import (
    SetEncoder, DeepSet,
)
from .kernels import (
    kernel_initialization, compute_kernel, Kernel, JointKernel, ProductKernel,
    AmplitudeScaledKernel,
)

__all__ = [
    "LSGP",
    "SparseVariationalLSGP",
    "SparsePolyaGammaLSGP",
    "DecoupledPolyaGammaLSGP",
    "MeanFunction",
    "ZeroMean",
    "ConstantMean",
    "LinearMean",
    "VariationalPosterior",
    "ZPosterior",
    "UPosterior",
    "MeanFieldZPosterior",
    "AmortizedZPosterior",
    "MeanFieldUPosterior",
    "AmortizedUPosterior",
    "SetEncoder",
    "DeepSet",
    "InducingPoints",
    "CholeskyFactor",
    "DenseCholeskyFactor",
    "kernel_initialization",
    "compute_kernel",
    "Kernel",
    "JointKernel",
    "ProductKernel",
    "AmplitudeScaledKernel",
]
