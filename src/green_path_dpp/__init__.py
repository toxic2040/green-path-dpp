"""Exact rational determinantal algorithms for grounded paths.

The generic API handles min kernels ``B[i,j] = s[max(i,j)]``.  The Delannoy
API supplies a two-parity Green kernel, certified evaluation, and an audited
incremental network update.  Every decision path uses integers and
``fractions.Fraction``; floating-point inputs are rejected.
"""

from ._rationals import IntegerRng, Matrix, RationalInput, as_fraction, fraction_text
from .certify import (
    DelannoyCertificate,
    IntervalCertificate,
    RatioCertificate,
    certified_delannoy_interval,
    certify_delannoy,
)
from .dpp import (
    BlockDppPlan,
    BlockKDppPlan,
    DppCardinalityDistribution,
    DppSample,
    KDppSample,
    PreparedMinKernelKDpp,
    PreparedPathKDpp,
    dpp_subset_weight,
    inclusion_probabilities,
    min_kernel_cardinality_weights,
    min_kernel_inclusion_probabilities,
    min_kernel_laplacian,
    min_kernel_subset_weight,
    path_dpp_cardinality_distribution,
    path_dpp_cardinality_weights,
    path_dpp_partition,
    prepare_min_kernel_k_dpp,
    prepare_path_k_dpp,
    sample_min_kernel_k_dpp,
    sample_path_dpp,
    sample_path_k_dpp,
    sample_prepared_min_kernel_k_dpp,
    sample_prepared_path_k_dpp,
)
from .kernel import (
    delannoy_t,
    effective_resistance,
    green_laplacian,
    green_matrix,
    green_tails,
    resolvent_remainder,
)
from .network import (
    IncrementalNetworkState,
    KernelBlock,
    NetworkUpdateAudit,
    build_incremental_network,
    extend_incremental_network,
    seed_incremental_network,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "RationalInput",
    "Matrix",
    "IntegerRng",
    "as_fraction",
    "fraction_text",
    "delannoy_t",
    "RatioCertificate",
    "DelannoyCertificate",
    "certify_delannoy",
    "IntervalCertificate",
    "certified_delannoy_interval",
    "green_tails",
    "green_matrix",
    "green_laplacian",
    "dpp_subset_weight",
    "BlockDppPlan",
    "BlockKDppPlan",
    "PreparedMinKernelKDpp",
    "PreparedPathKDpp",
    "min_kernel_subset_weight",
    "min_kernel_laplacian",
    "min_kernel_cardinality_weights",
    "min_kernel_inclusion_probabilities",
    "inclusion_probabilities",
    "path_dpp_cardinality_weights",
    "DppCardinalityDistribution",
    "path_dpp_cardinality_distribution",
    "path_dpp_partition",
    "KDppSample",
    "prepare_min_kernel_k_dpp",
    "sample_prepared_min_kernel_k_dpp",
    "sample_min_kernel_k_dpp",
    "prepare_path_k_dpp",
    "sample_prepared_path_k_dpp",
    "sample_path_k_dpp",
    "DppSample",
    "sample_path_dpp",
    "resolvent_remainder",
    "effective_resistance",
    "KernelBlock",
    "IncrementalNetworkState",
    "NetworkUpdateAudit",
    "seed_incremental_network",
    "extend_incremental_network",
    "build_incremental_network",
]
