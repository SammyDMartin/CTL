"""
CLI entrypoint:  python -m ctl.run --experiment <name> [options]

Experiments:
  identifiability   - Phase 0: H3 probe for a given true kernel
  thesis_periodic   - Thesis Scenario 1: periodic corpus → transfer
  thesis_rbf        - Thesis Scenario 2: RBF corpus → transfer
  thesis_mixed      - Thesis Scenario 3: mixed corpus → transfer
  full              - Run all of the above in sequence
"""

from __future__ import annotations
import argparse
import json
import sys

import numpy as np

from .kernels import KernelNode, enumerate_structures, to_sklearn, BASE_KERNELS
from .scoring import loo_score
from .grammar import PCFG, corpus_grammar
from .pipeline import run_corpus, run_transfer, predict_averaged
from .experiments import (
    identifiability_probe, generate_periodic, generate_rbf, generate_linear,
    generate_from_kernel,
)


def _run_identifiability(args):
    """H3 probe for RBF, PER, and RBF+PER."""
    print("\n" + "=" * 70)
    print("PHASE 0 — IDENTIFIABILITY PROBE")
    print("=" * 70)

    targets = [
        KernelNode("RBF"),
        KernelNode("PER"),
        KernelNode("SUM", (KernelNode("RBF"), KernelNode("PER"))),
        KernelNode("SUM", (KernelNode("PER"), KernelNode("LIN"))),
    ]
    for target in targets:
        print()
        result = identifiability_probe(
            true_node=target,
            n_trials=args.n_trials,
            n_points=args.n_points,
            noise=args.noise,
            max_depth=args.max_depth,
            n_restarts=args.n_restarts,
            seed=args.seed,
            verbose=args.verbose,
        )
        print(result.report())


def _run_thesis_periodic(args):
    """Corpus of periodic series → transfer to new period."""
    print("\n" + "=" * 70)
    print("THESIS EXPERIMENT — PERIODIC PENDULUMS")
    print("=" * 70)

    rng = np.random.default_rng(args.seed)
    periods = [1.5, 2.0, 2.5, 3.0, 3.5]
    corpus = [generate_periodic(n=args.n_points, period=p,
                                noise=args.noise, rng=rng)
              for p in periods]
    print(f"Corpus: {len(periods)} periodic series, periods={periods}")

    corpus_res = run_corpus(corpus, max_depth=args.max_depth,
                            n_restarts=args.n_restarts, verbose=args.verbose)
    print("\n" + corpus_res.report())

    X_new, y_new = generate_periodic(n=args.n_points, period=4.0,
                                     noise=args.noise, rng=rng)
    print(f"\nTransfer target: period=4.0 (unseen)\n")
    transfer_res = run_transfer(X_new, y_new, corpus_res,
                                max_depth=args.max_depth,
                                n_restarts=args.n_restarts, verbose=args.verbose)
    print(transfer_res.report())

    if args.json:
        print(json.dumps(transfer_res.to_json(), indent=2))


def _run_thesis_rbf(args):
    """Corpus of RBF series → transfer to new lengthscale."""
    print("\n" + "=" * 70)
    print("THESIS EXPERIMENT — RBF SMOOTH")
    print("=" * 70)

    rng = np.random.default_rng(args.seed)
    scales = [0.5, 0.8, 1.0, 1.2, 1.5, 2.0, 2.5, 3.0]
    corpus = [generate_rbf(n=args.n_points, length_scale=ls,
                           noise=args.noise, rng=rng)
              for ls in scales]
    print(f"Corpus: {len(scales)} RBF series")

    corpus_res = run_corpus(corpus, max_depth=args.max_depth,
                            n_restarts=args.n_restarts, verbose=args.verbose)
    print("\n" + corpus_res.report())

    X_new, y_new = generate_rbf(n=args.n_points, length_scale=1.8,
                                 noise=args.noise, rng=rng)
    print("\nTransfer target: RBF length_scale=1.8 (unseen)\n")
    transfer_res = run_transfer(X_new, y_new, corpus_res,
                                max_depth=args.max_depth,
                                n_restarts=args.n_restarts, verbose=args.verbose)
    print(transfer_res.report())


def _run_thesis_mixed(args):
    """Mixed corpus → transfer."""
    print("\n" + "=" * 70)
    print("THESIS EXPERIMENT — MIXED CORPUS")
    print("=" * 70)

    rng = np.random.default_rng(args.seed)
    corpus = []
    for i, p in enumerate([2.0, 2.5, 3.0]):
        corpus.append(generate_periodic(n=args.n_points, period=p,
                                        noise=args.noise, rng=rng))
    for ls in [0.8, 1.5, 2.0]:
        corpus.append(generate_rbf(n=args.n_points, length_scale=ls,
                                   noise=args.noise, rng=rng))
    for slope in [0.4, 0.7]:
        corpus.append(generate_linear(n=args.n_points, slope=slope,
                                      noise=args.noise, rng=rng))

    print(f"Corpus: {len(corpus)} series (3 periodic, 3 RBF, 2 linear)")
    corpus_res = run_corpus(corpus, max_depth=args.max_depth,
                            n_restarts=args.n_restarts, verbose=args.verbose)
    print("\n" + corpus_res.report())

    X_new, y_new = generate_periodic(n=args.n_points, period=3.5,
                                     noise=args.noise, rng=rng)
    print("\nTransfer target: periodic, period=3.5 (unseen)\n")
    transfer_res = run_transfer(X_new, y_new, corpus_res,
                                max_depth=args.max_depth,
                                n_restarts=args.n_restarts, verbose=args.verbose)
    print(transfer_res.report())


def main():
    p = argparse.ArgumentParser(description="Covariance Tree Learner experiments")
    p.add_argument("--experiment", "-e",
                   choices=["identifiability", "thesis_periodic", "thesis_rbf",
                            "thesis_mixed", "full"],
                   default="full")
    p.add_argument("--n-points",   type=int,   default=50)
    p.add_argument("--n-trials",   type=int,   default=20)
    p.add_argument("--noise",      type=float, default=0.15)
    p.add_argument("--max-depth",  type=int,   default=2)
    p.add_argument("--n-restarts", type=int,   default=5)
    p.add_argument("--seed",       type=int,   default=42)
    p.add_argument("--verbose",    action="store_true", default=True)
    p.add_argument("--json",       action="store_true")
    args = p.parse_args()

    dispatch = {
        "identifiability": _run_identifiability,
        "thesis_periodic":  _run_thesis_periodic,
        "thesis_rbf":       _run_thesis_rbf,
        "thesis_mixed":     _run_thesis_mixed,
    }
    if args.experiment == "full":
        for fn in dispatch.values():
            fn(args)
    else:
        dispatch[args.experiment](args)


if __name__ == "__main__":
    main()
