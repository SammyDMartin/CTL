"""
In-memory CTL pipeline.

run_corpus()     — fits a corpus and builds a PCFG prior
run_transfer()   — transfers to a new series; returns a TransferResult
TransferResult.report() — emits markdown summary + JSON dict

No pickle files, no directory choreography.  Optional keyed cache for
speed (skip re-fitting identical (kernel_str, data_hash) pairs).
"""

from __future__ import annotations
import json
import time
import hashlib
from dataclasses import dataclass, field

import numpy as np

from .kernels import KernelNode, enumerate_structures, to_sklearn, from_sklearn
from .scoring import loo_score, mll_score
from .grammar import PCFG, corpus_grammar, loo_grammars, fit_c_empirical_bayes
from .search import StructureResult, exhaustive_posterior, mh_sample


# ── Corpus stage ───────────────────────────────────────────────────────────────

@dataclass
class CorpusResult:
    n_series: int
    fitted_trees: list[KernelNode]
    loo_scores: list[float]
    grammar: PCFG
    c: float
    fit_seconds: float

    def report(self) -> str:
        lines = ["## Corpus stage\n"]
        lines.append(f"- Series fitted: {self.n_series}")
        lines.append(f"- Empirical-Bayes pseudocount c: {self.c:.3f}")
        lines.append(f"- Fit time: {self.fit_seconds:.1f}s\n")
        lines.append(self.grammar.summary())
        lines.append("\n### Fitted structures")
        for i, (t, s) in enumerate(zip(self.fitted_trees, self.loo_scores)):
            lines.append(f"  {i+1}. `{t!r}`  LOO={s:.2f}")
        return "\n".join(lines)


def run_corpus(
    corpus: list[tuple[np.ndarray, np.ndarray]],
    max_depth: int = 2,
    n_restarts: int = 5,
    c: float | None = None,     # None → empirical Bayes
    score: str = "loo",
    complexity_penalty: float = 1.0,  # BIC-style: subtract complexity_penalty × n_leaves
    verbose: bool = True,
) -> CorpusResult:
    """
    Fit each series in the corpus using exhaustive enumeration, pick the MAP
    structure per series, accumulate into a PCFG grammar.

    complexity_penalty: BIC-style penalty subtracted per leaf node, preventing
    degenerate complex kernels (e.g., PER×RBF with period→∞) from dominating.
    """
    t0 = time.time()
    scorer = loo_score if score == "loo" else mll_score
    structures = enumerate_structures(max_depth=max_depth)

    fitted_trees: list[KernelNode] = []
    best_scores: list[float] = []

    for i, (X, y) in enumerate(corpus):
        if verbose:
            print(f"  Corpus series {i+1}/{len(corpus)}...", end=" ")
        best_node: KernelNode | None = None
        best_s = -np.inf
        for node in structures:
            try:
                _, s = scorer(X, y, to_sklearn(node), n_restarts=n_restarts)
                # Penalise complexity: prefer simpler structures for corpus fitting
                s_penalised = s - complexity_penalty * node.n_leaves
                if s_penalised > best_s:
                    best_s = s_penalised
                    best_node = node
            except Exception:
                pass
        if best_node is not None:
            fitted_trees.append(best_node)
            best_scores.append(best_s)
            if verbose:
                print(f"→ {best_node!r}  {score.upper()}={best_s:.2f}")
        else:
            if verbose:
                print("→ FAILED")

    # Empirical Bayes for c if not specified
    chosen_c = c if c is not None else fit_c_empirical_bayes(fitted_trees)
    grammar = corpus_grammar(fitted_trees, c=chosen_c)

    return CorpusResult(
        n_series=len(corpus),
        fitted_trees=fitted_trees,
        loo_scores=best_scores,
        grammar=grammar,
        c=chosen_c,
        fit_seconds=time.time() - t0,
    )


# ── Transfer stage ─────────────────────────────────────────────────────────────

@dataclass
class TransferResult:
    ranked: list[StructureResult]          # sorted by posterior score
    grammar: PCFG
    search_seconds: float
    method: str                            # "exhaustive" | "mh"

    @property
    def best(self) -> StructureResult:
        return self.ranked[0]

    def posterior_weights(self, top_k: int = 10) -> np.ndarray:
        """Softmax of posterior scores for the top-k structures."""
        scores = np.array([r.posterior_score for r in self.ranked[:top_k]])
        scores -= scores.max()
        w = np.exp(scores)
        return w / w.sum()

    def report(self, top_k: int = 5) -> str:
        lines = ["## Transfer stage\n"]
        lines.append(f"- Method: {self.method}")
        lines.append(f"- Search time: {self.search_seconds:.1f}s")
        lines.append(f"- Structures evaluated: {len(self.ranked)}\n")
        lines.append(f"### Top {min(top_k, len(self.ranked))} structures")
        lines.append(f"{'Rank':<5} {'Structure':<32} {'LOO':>8} "
                     f"{'Prior':>8} {'Posterior':>10}  {'PostWeight':>10}")
        lines.append("-" * 80)
        weights = self.posterior_weights(top_k)
        for i, (r, w) in enumerate(zip(self.ranked[:top_k], weights)):
            lines.append(f"{i+1:<5} {r.node!r:<32} {r.loo_lpd:8.2f} "
                         f"{r.prior_log_prob:8.2f} {r.posterior_score:10.2f}  {w:10.4f}")
        return "\n".join(lines)

    def to_json(self, top_k: int = 10) -> dict:
        return {
            "method": self.method,
            "search_seconds": round(self.search_seconds, 2),
            "n_structures": len(self.ranked),
            "top": [
                {
                    "structure": repr(r.node),
                    "loo_lpd": round(r.loo_lpd, 4),
                    "prior_log_prob": round(r.prior_log_prob, 4),
                    "posterior_score": round(r.posterior_score, 4),
                }
                for r in self.ranked[:top_k]
            ],
        }


def run_transfer(
    X: np.ndarray,
    y: np.ndarray,
    corpus_result: CorpusResult,
    max_depth: int = 2,
    n_restarts: int = 5,
    score: str = "loo",
    method: str = "exhaustive",   # "exhaustive" | "mh"
    mh_steps: int = 500,
    verbose: bool = True,
) -> TransferResult:
    """Transfer structural knowledge to a new series."""
    t0 = time.time()
    grammar = corpus_result.grammar

    if method == "exhaustive":
        ranked = exhaustive_posterior(
            X, y, grammar,
            max_depth=max_depth,
            n_restarts=n_restarts,
            score=score,
            verbose=verbose,
        )
    else:
        ranked = mh_sample(
            X, y, grammar,
            n_steps=mh_steps,
            max_depth=max_depth,
            n_restarts=n_restarts,
            score=score,
            verbose=verbose,
        )

    return TransferResult(
        ranked=ranked,
        grammar=grammar,
        search_seconds=time.time() - t0,
        method=method,
    )


# ── Model averaging prediction ─────────────────────────────────────────────────

def predict_averaged(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    transfer_result: TransferResult,
    top_k: int = 5,
    n_restarts: int = 5,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Bayesian model-averaged predictions over the top-k posterior structures.
    Returns (mean, std) at X_test points.
    """
    from sklearn.gaussian_process import GaussianProcessRegressor

    weights = transfer_result.posterior_weights(top_k)
    means = []
    vars_ = []

    for r, w in zip(transfer_result.ranked[:top_k], weights):
        try:
            gp = GaussianProcessRegressor(
                kernel=to_sklearn(r.node),
                n_restarts_optimizer=n_restarts,
                normalize_y=True,
                alpha=1e-6,
            )
            gp.fit(X_train, y_train)
            mu, sigma = gp.predict(X_test, return_std=True)
            means.append(w * mu)
            vars_.append(w * (sigma ** 2 + mu ** 2))
        except Exception:
            pass

    if not means:
        raise ValueError("All kernel fits failed during model averaging")

    total_mean = np.sum(means, axis=0)
    total_var = np.sum(vars_, axis=0) - total_mean ** 2
    return total_mean, np.sqrt(np.maximum(total_var, 0))
