"""Command-line interface for the Delannoy Green-path application."""

from __future__ import annotations

import argparse
import json
import random

from ._rationals import as_fraction, fraction_text
from .bridge import (
    regular_bridge_gap_moments,
    regular_bridge_k_inclusion_probabilities,
    sample_regular_bridge_k_dpp,
)
from .certify import DelannoyCertificate, certify_delannoy
from .dpp import (
    inclusion_probabilities,
    path_dpp_cardinality_distribution,
    sample_path_dpp,
    sample_path_k_dpp,
)
from .network import build_incremental_network


def _certificate_json(certificate: DelannoyCertificate) -> dict[str, object]:
    return {
        "algorithm": "certified_delannoy",
        "x": fraction_text(certificate.x),
        "n": certificate.n,
        "t": fraction_text(certificate.t),
        "y": fraction_text(certificate.y),
        "value": fraction_text(certificate.value),
        "coarse_interval": [
            fraction_text(certificate.coarse_lower),
            fraction_text(certificate.coarse_upper),
        ],
        "ratio_steps": len(certificate.ratios),
        "verified": True,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    certify_parser = commands.add_parser("certify", help="certify T(x,n)")
    certify_parser.add_argument("--x", required=True)
    certify_parser.add_argument("--n", required=True, type=int)

    sample_parser = commands.add_parser(
        "sample", help="sample the DPP with L-ensemble matrix y B_n"
    )
    sample_parser.add_argument("--x", required=True)
    sample_parser.add_argument("--n", required=True, type=int)
    sample_parser.add_argument("--seed", type=int, default=0)

    sample_k_parser = commands.add_parser(
        "sample-k", help="sample the fixed-cardinality DPP induced by base matrix B_n"
    )
    sample_k_parser.add_argument("--n", required=True, type=int)
    sample_k_parser.add_argument("--k", required=True, type=int)
    sample_k_parser.add_argument("--seed", type=int, default=0)

    cardinality_parser = commands.add_parser(
        "cardinality", help="compute the exact size law for L-ensemble matrix y B_n"
    )
    cardinality_parser.add_argument("--x", required=True)
    cardinality_parser.add_argument("--n", required=True, type=int)

    marginal_parser = commands.add_parser(
        "marginals", help="compute every exact inclusion probability"
    )
    marginal_parser.add_argument("--x", required=True)
    marginal_parser.add_argument("--n", required=True, type=int)

    bridge_sample_parser = commands.add_parser(
        "bridge-sample",
        help="sample a fixed checkpoint budget from the regular two-boundary Green kernel",
    )
    bridge_sample_parser.add_argument("--n", required=True, type=int)
    bridge_sample_parser.add_argument("--k", required=True, type=int)
    bridge_sample_parser.add_argument("--seed", type=int, default=0)

    bridge_marginal_parser = commands.add_parser(
        "bridge-marginals",
        help="compute exact checkpoint exposures and gap moments on a regular grid",
    )
    bridge_marginal_parser.add_argument("--n", required=True, type=int)
    bridge_marginal_parser.add_argument("--k", required=True, type=int)

    grow_parser = commands.add_parser("grow", help="replay signed network updates")
    grow_parser.add_argument("--x", required=True)
    grow_parser.add_argument("--n", required=True, type=int)

    args = parser.parse_args()
    if args.command == "bridge-sample":
        sample = sample_regular_bridge_k_dpp(args.n, args.k, random.Random(args.seed))
        payload = {
            "algorithm": "polya_bridge_k_dpp",
            "n": sample.n,
            "k": sample.k,
            "horizon": sample.n + 1,
            "subset": list(sample.subset),
            "checkpoints": [fraction_text(value) for value in sample.checkpoints],
            "gaps": [fraction_text(value) for value in sample.gaps],
            "weight": fraction_text(sample.weight),
            "partition": fraction_text(sample.partition),
            "probability": fraction_text(sample.probability),
        }
    elif args.command == "bridge-marginals":
        probabilities = regular_bridge_k_inclusion_probabilities(args.n, args.k)
        moments = regular_bridge_gap_moments(args.n, args.k)
        payload = {
            "algorithm": "polya_bridge_k_dpp_marginals",
            "n": args.n,
            "k": args.k,
            "probabilities": [fraction_text(value) for value in probabilities],
            "probability_sum": fraction_text(sum(probabilities)),
            "gap_mean": fraction_text(moments.mean),
            "gap_variance": fraction_text(moments.variance),
            "uniform_gap_variance": fraction_text(moments.uniform_variance),
            "gap_variance_reduction": fraction_text(moments.variance_reduction),
        }
    elif args.command == "sample-k":
        sample = sample_path_k_dpp(args.n, args.k, random.Random(args.seed))
        payload = {
            "algorithm": "path_k_dpp_sampler",
            "n": args.n,
            "k": args.k,
            "subset": list(sample.subset),
            "weight": fraction_text(sample.weight),
            "partition": fraction_text(sample.partition),
            "probability": fraction_text(sample.probability),
            "activity_independent": True,
        }
    elif args.command == "certify":
        x = as_fraction(args.x)
        payload = _certificate_json(certify_delannoy(x, args.n))
    elif args.command == "sample":
        x = as_fraction(args.x)
        y = (2 * x + 1) ** 2 - 1
        sample = sample_path_dpp(args.n, y, random.Random(args.seed))
        payload = {
            "algorithm": "path_dpp_sampler",
            "n": args.n,
            "y": fraction_text(y),
            "subset": list(sample.subset),
            "weight": fraction_text(sample.weight),
            "partition": fraction_text(sample.partition),
            "probability": fraction_text(sample.probability),
        }
    elif args.command == "cardinality":
        x = as_fraction(args.x)
        y = (2 * x + 1) ** 2 - 1
        distribution = path_dpp_cardinality_distribution(args.n, y)
        payload = {
            "algorithm": "path_dpp_cardinality",
            "n": args.n,
            "y": fraction_text(y),
            "coefficients": [fraction_text(value) for value in distribution.coefficients],
            "probabilities": [fraction_text(value) for value in distribution.probabilities],
            "partition": fraction_text(distribution.partition),
            "mean": fraction_text(distribution.mean),
            "variance": fraction_text(distribution.variance),
        }
    elif args.command == "marginals":
        x = as_fraction(args.x)
        y = (2 * x + 1) ** 2 - 1
        payload = {
            "algorithm": "path_dpp_marginals",
            "n": args.n,
            "y": fraction_text(y),
            "probabilities": [fraction_text(value) for value in inclusion_probabilities(args.n, y)],
        }
    elif args.command == "grow":
        x = as_fraction(args.x)
        y = (2 * x + 1) ** 2 - 1
        state, audits = build_incremental_network(args.n, y)
        payload = {
            "algorithm": "signed_network_update",
            "n": state.n,
            "y": fraction_text(y),
            "updates": len(audits),
            "all_audits_pass": all(audit.passed for audit in audits),
            "q_plus": fraction_text(state.q_plus),
            "q_minus": fraction_text(state.q_minus),
        }
    else:  # pragma: no cover - argparse enforces the command set
        raise AssertionError(f"unhandled command: {args.command}")
    print(json.dumps(payload, sort_keys=True))
