"""
Full CTL experiment runner.  Produces a structured markdown report to stdout.

Usage:
  python run_experiments.py [--fast] [--seed N] [--llm] [--verbose]

--fast:    fewer trials and restarts (smoke-test speed)
--llm:     include LLM in-context prior (requires ANTHROPIC_API_KEY)
--verbose: show per-structure scores during search
"""

from __future__ import annotations
import argparse
import json
import warnings
import os

import numpy as np
from sklearn.exceptions import ConvergenceWarning

# Suppress sklearn convergence noise globally in this runner
warnings.filterwarnings("ignore", category=ConvergenceWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)

from ctl.kernels import KernelNode, enumerate_structures
from ctl.experiments import (
    identifiability_probe, generate_periodic, generate_rbf, generate_linear,
)
from ctl.pipeline import run_corpus, run_transfer
from ctl.spectral import spectral_prefilter, extract_spectral_features
from ctl.grammar import corpus_grammar


def section(title: str):
    print(f"\n{'='*70}")
    print(title)
    print('='*70)


# ─────────────────────────────────────────────────────────────────────────────
# Phase 0 — Identifiability probe
# ─────────────────────────────────────────────────────────────────────────────

def run_phase0(args):
    section("PHASE 0 — IDENTIFIABILITY PROBE (H3 hypothesis test)")
    print("""
Experiment B (IDEATION §2): exhaustively fit all candidate structures with
closed-form LOO, measure how often the true structure wins.  Tests whether
identifiability failure (H3) or optimisation failure (H1) is the bottleneck.
""")

    targets = [
        ("RBF",     KernelNode("RBF")),
        ("PER",     KernelNode("PER")),
        ("LIN",     KernelNode("LIN")),
        ("RBF+PER", KernelNode("SUM",  (KernelNode("RBF"), KernelNode("PER")))),
        ("PER+LIN", KernelNode("SUM",  (KernelNode("PER"), KernelNode("LIN")))),
        ("RBF×LIN", KernelNode("PROD", (KernelNode("RBF"), KernelNode("LIN")))),
    ]

    rows = []
    for label, node in targets:
        print(f"\n--- {label} ---", flush=True)
        r = identifiability_probe(
            true_node=node,
            n_trials=args.n_trials,
            n_points=args.n_points,
            noise=args.noise,
            max_depth=1,
            n_restarts=args.n_restarts,
            seed=args.seed,
            verbose=False,
        )
        rate = r.recovery_rate
        verdict = ("H3 (identifiability)" if rate < 0.1 else
                   "H1/H2 (fixable)"      if rate > 0.5 else
                   "partial/borderline")
        print(f"  Recovery: {rate:.1%}  Mean rank: {r.mean_rank_of_true:.1f}  → {verdict}")
        rows.append((label, rate, r.mean_rank_of_true, verdict))

    print("\n### Summary")
    print(f"{'Structure':<12} {'Recovery':>10} {'Mean rank':>10}  Verdict")
    print("-" * 60)
    for label, rate, rank, verdict in rows:
        print(f"{label:<12} {rate:>9.1%}  {rank:>9.1f}  {verdict}")

    h3_structures = [l for l, rate, _, _ in rows if rate < 0.1]
    h1_structures = [l for l, rate, _, _ in rows if rate > 0.5]
    print(f"\n→ H3 confirmed for: {h3_structures or 'none'}")
    print(f"→ H1/H2 suspected for: {h1_structures or 'none'}")
    if h3_structures:
        print("→ Prior is ESSENTIAL for these structures — data alone can't identify them.")
    return rows


# ─────────────────────────────────────────────────────────────────────────────
# Phase 1 — Faithful reimplementation
# ─────────────────────────────────────────────────────────────────────────────

def run_phase1(args):
    section("PHASE 1 — FAITHFUL REIMPLEMENTATION")
    print("""
Thesis scenarios with:
  • Closed-form analytic LOO (not 3-fold CV)
  • Empirical-Bayes pseudocount c (not hand-tuned)
  • Exhaustive enumeration → exact posterior (no MH mixing issues)
  • Model-averaged predictions available via result.posterior_weights()
""")
    rng = np.random.default_rng(args.seed)

    results = {}

    # ── Scenario 1: Periodic ──────────────────────────────────────────────────
    print("--- Scenario 1: Periodic corpus (periods 1.5–3.5) → transfer period=4.0 ---")
    corpus1 = [generate_periodic(n=args.n_points, period=p,
                                  noise=args.noise, rng=rng)
               for p in [1.5, 2.0, 2.5, 3.0, 3.5]]
    c1 = run_corpus(corpus1, max_depth=1, n_restarts=args.n_restarts, verbose=False)
    print(c1.report())

    X_t, y_t = generate_periodic(n=args.n_points, period=4.0, noise=args.noise, rng=rng)
    t1 = run_transfer(X_t, y_t, c1, max_depth=1, n_restarts=args.n_restarts, verbose=False)
    print(t1.report())
    results["periodic"] = (c1, t1)

    # ── Scenario 2: RBF smooth ────────────────────────────────────────────────
    print("--- Scenario 2: RBF corpus (ls 0.5–2.5) → transfer ls=1.8 ---")
    corpus2 = [generate_rbf(n=args.n_points, length_scale=ls,
                             noise=args.noise, rng=rng)
               for ls in [0.5, 1.0, 1.5, 2.0, 2.5]]
    c2 = run_corpus(corpus2, max_depth=1, n_restarts=args.n_restarts, verbose=False)
    print(c2.report())

    X_t2, y_t2 = generate_rbf(n=args.n_points, length_scale=1.8, noise=args.noise, rng=rng)
    t2 = run_transfer(X_t2, y_t2, c2, max_depth=1, n_restarts=args.n_restarts, verbose=False)
    print(t2.report())
    results["rbf"] = (c2, t2)

    # ── Scenario 3: Mixed ─────────────────────────────────────────────────────
    print("--- Scenario 3: Mixed corpus (3 PER + 3 RBF + 2 LIN) → transfer PER ---")
    corpus3 = []
    for p in [2.0, 2.5, 3.0]:
        corpus3.append(generate_periodic(n=args.n_points, period=p,
                                          noise=args.noise, rng=rng))
    for ls in [0.8, 1.5, 2.0]:
        corpus3.append(generate_rbf(n=args.n_points, length_scale=ls,
                                    noise=args.noise, rng=rng))
    for slope in [0.4, 0.7]:
        corpus3.append(generate_linear(n=args.n_points, slope=slope,
                                       noise=args.noise, rng=rng))

    c3 = run_corpus(corpus3, max_depth=1, n_restarts=args.n_restarts, verbose=False)
    print(c3.report())

    X_t3, y_t3 = generate_periodic(n=args.n_points, period=3.5, noise=args.noise, rng=rng)
    t3 = run_transfer(X_t3, y_t3, c3, max_depth=1, n_restarts=args.n_restarts, verbose=False)
    print(t3.report())
    results["mixed"] = (c3, t3)

    return results


# ─────────────────────────────────────────────────────────────────────────────
# Phase 2 — Better extraction
# ─────────────────────────────────────────────────────────────────────────────

def run_phase2_spectral(args):
    section("PHASE 2 — SPECTRAL PRE-FILTER (§5.3)")
    print("""
Use the data's periodogram to rank candidate structures before any GP fitting.
Cost: O(N log N) — a fast first-pass filter.
""")
    rng = np.random.default_rng(args.seed)
    structures = enumerate_structures(max_depth=1)

    scenarios = [
        ("Periodic series (period=2.0)",
         generate_periodic(n=args.n_points, period=2.0, noise=args.noise, rng=rng)),
        ("RBF smooth series",
         generate_rbf(n=args.n_points, length_scale=1.0, noise=args.noise, rng=rng)),
        ("Linear trend",
         generate_linear(n=args.n_points, slope=0.5, noise=args.noise, rng=rng)),
    ]

    for label, (X, y) in scenarios:
        feats = extract_spectral_features(y)
        top = spectral_prefilter(y, structures, top_k=5)
        print(f"\n{label}")
        print(f"  Features: ac1={feats['autocorr_lag1']:.2f}  "
              f"peak_power={feats['peak_power']:.3f}  "
              f"linear_r2={feats['linear_trend_r2']:.2f}")
        print("  Spectral top-5:")
        for node, score in top:
            print(f"    {node!r:<22}  spec_similarity={score:.4f}")


def run_phase2_retrieval(args):
    section("PHASE 2 — RETRIEVAL-CONDITIONED PRIOR (§5.2)")
    print("""
Build the grammar from the k nearest corpus members (by spectral features)
rather than the full corpus.  Tests: does local weighting help on a mixed corpus?
""")
    rng = np.random.default_rng(args.seed)
    from ctl.search import exhaustive_posterior

    # Mixed corpus: 4 PER, 4 RBF
    corpus = []
    labels = []
    for p in [1.5, 2.0, 2.5, 3.0]:
        corpus.append(generate_periodic(n=args.n_points, period=p,
                                        noise=args.noise, rng=rng))
        labels.append("PER")
    for ls in [0.5, 1.0, 1.5, 2.0]:
        corpus.append(generate_rbf(n=args.n_points, length_scale=ls,
                                   noise=args.noise, rng=rng))
        labels.append("RBF")

    c_res = run_corpus(corpus, max_depth=1, n_restarts=args.n_restarts, verbose=False)
    fitted_trees = c_res.fitted_trees

    corpus_feats = np.stack([
        np.array([
            extract_spectral_features(y)["autocorr_lag1"],
            extract_spectral_features(y)["peak_power"],
            extract_spectral_features(y)["linear_trend_r2"],
        ])
        for _, y in corpus
    ])

    X_test, y_test = generate_periodic(n=args.n_points, period=3.5,
                                        noise=args.noise, rng=rng)
    test_feat = np.array([
        extract_spectral_features(y_test)["autocorr_lag1"],
        extract_spectral_features(y_test)["peak_power"],
        extract_spectral_features(y_test)["linear_trend_r2"],
    ])
    dists = np.linalg.norm(corpus_feats - test_feat, axis=1)

    k = 4
    nn_idx = np.argsort(dists)[:k]
    print(f"Test series: periodic period=3.5")
    print(f"Nearest corpus members (k={k}):")
    for idx in nn_idx:
        print(f"  {labels[idx]:<5}  dist={dists[idx]:.3f}  "
              f"fitted_as={fitted_trees[idx]!r}")

    retrieval_grammar = corpus_grammar([fitted_trees[i] for i in nn_idx], c=c_res.c)
    global_grammar = c_res.grammar

    g_ranked = exhaustive_posterior(X_test, y_test, global_grammar,
                                    max_depth=1, n_restarts=args.n_restarts)
    r_ranked = exhaustive_posterior(X_test, y_test, retrieval_grammar,
                                    max_depth=1, n_restarts=args.n_restarts)

    print(f"\nGlobal grammar top-3:")
    for r in g_ranked[:3]:
        print(f"  {r.node!r:<20} LOO={r.loo_lpd:.2f} prior={r.prior_log_prob:.2f} "
              f"post={r.posterior_score:.2f}")
    print(f"\nRetrieval grammar top-3:")
    for r in r_ranked[:3]:
        print(f"  {r.node!r:<20} LOO={r.loo_lpd:.2f} prior={r.prior_log_prob:.2f} "
              f"post={r.posterior_score:.2f}")

    print(f"\nGlobal winner:    {g_ranked[0].node!r}")
    print(f"Retrieval winner: {r_ranked[0].node!r}")


# ─────────────────────────────────────────────────────────────────────────────
# Phase 3 — LLM in-context prior
# ─────────────────────────────────────────────────────────────────────────────

def run_phase3_llm(args, corpus_trees, corpus_ys):
    section("PHASE 3 — LLM IN-CONTEXT PRIOR (§6.2)")
    print("""
Ask a language model to suggest kernel structures based on:
  • Spectral features of the test series
  • Corpus examples (feature-summary → fitted structure) in the prompt
  • Pretrained world knowledge

Then combine LLM prior × GP likelihood → posterior.
No fine-tuning.  The LLM proposes; the data decides.
""")
    from ctl.llm_prior import llm_suggest_structures, llm_log_prob_for_node, ood_score
    from ctl.search import exhaustive_posterior
    from ctl.grammar import PCFG

    rng = np.random.default_rng(args.seed + 10)
    X_test, y_test = generate_periodic(n=args.n_points, period=4.0,
                                        noise=args.noise, rng=rng)
    structures = enumerate_structures(max_depth=1)

    api_key = os.environ.get("ANTHROPIC_API_KEY")
    if not api_key:
        print("  ANTHROPIC_API_KEY not set — skipping LLM prior (using uniform fallback)")

    print("Calling LLM for structure ranking...")
    try:
        llm_log_probs, raw_response = llm_suggest_structures(
            y=y_test,
            corpus_trees=corpus_trees,
            corpus_ys=corpus_ys,
            model="claude-haiku-4-5-20251001",
            api_key=api_key,
        )
        print(f"LLM response:\n{raw_response}\n")
    except Exception as e:
        print(f"LLM call failed: {e}")
        return

    # Build a synthetic PCFG-like grammar from LLM log-probs
    class LLMPrior:
        def log_prob(self, node):
            return llm_log_prob_for_node(node, llm_log_probs)

    llm_grammar = LLMPrior()

    # Score all structures with LLM prior × GP likelihood
    from ctl.scoring import loo_score
    from ctl.kernels import to_sklearn

    results = []
    for node in structures:
        try:
            _, data_s = loo_score(X_test, y_test, to_sklearn(node),
                                  n_restarts=args.n_restarts)
            prior_lp = llm_log_prob_for_node(node, llm_log_probs)
            results.append((node, data_s, prior_lp, data_s + prior_lp))
        except Exception:
            pass

    results.sort(key=lambda x: x[3], reverse=True)

    print("LLM prior × GP likelihood top-5:")
    print(f"{'Structure':<22} {'LOO':>8} {'LLM prior':>10} {'Posterior':>10}")
    print("-" * 55)
    for node, ds, lp, post in results[:5]:
        print(f"{node!r:<22} {ds:8.2f} {lp:10.2f} {post:10.2f}")

    # OOD score: how far did the posterior drift from the LLM prior?
    posterior_log_probs = {repr(node): post for node, _, _, post in results}
    ood = ood_score(posterior_log_probs, llm_log_probs)
    print(f"\nOOD score (KL posterior||LLM prior): {ood:.3f}")
    if ood > 2.0:
        print("  → HIGH: data pulled significantly from LLM prior — possible OOD series")
    else:
        print("  → LOW: data consistent with LLM prior — in-domain series")


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser(description="CTL experiment runner")
    p.add_argument("--fast",    action="store_true",
                   help="Fewer trials/restarts for speed")
    p.add_argument("--llm",     action="store_true",
                   help="Include LLM in-context prior (needs ANTHROPIC_API_KEY)")
    p.add_argument("--verbose", action="store_true", default=False)
    p.add_argument("--seed",    type=int, default=42)
    args = p.parse_args()

    if args.fast:
        args.n_trials   = 10
        args.n_points   = 30
        args.noise      = 0.15
        args.n_restarts = 3
    else:
        args.n_trials   = 30
        args.n_points   = 50
        args.noise      = 0.15
        args.n_restarts = 5

    print("# COVARIANCE TREE LEARNER — EXPERIMENT REPORT")
    print(f"seed={args.seed}  n_points={args.n_points}  "
          f"noise={args.noise}  n_restarts={args.n_restarts}  fast={args.fast}")

    run_phase0(args)
    phase1 = run_phase1(args)
    run_phase2_spectral(args)
    run_phase2_retrieval(args)

    if args.llm:
        # Use corpus from the periodic scenario for context
        c_res, t_res = phase1["periodic"]
        rng = np.random.default_rng(args.seed)
        corpus_ys = [
            generate_periodic(n=args.n_points, period=p,
                               noise=args.noise, rng=rng)[1]
            for p in [1.5, 2.0, 2.5, 3.0, 3.5]
        ]
        run_phase3_llm(args, c_res.fitted_trees, corpus_ys)

    print("\n" + "="*70)
    print("DONE")
    print("="*70)


if __name__ == "__main__":
    main()
