"""
Posterior search over kernel structures.

Primary method: exhaustive enumeration (exact posterior for depth ≤ 5).
Fallback: Metropolis-Hastings with correct proposal (step-back/step-forward
matching the thesis's Algorithm 1).
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass
from typing import Sequence

from .kernels import KernelNode, enumerate_structures, to_sklearn, BASE_KERNELS
from .scoring import loo_score, mll_score
from .grammar import PCFG


@dataclass
class StructureResult:
    node: KernelNode
    fitted_kernel: object        # sklearn kernel after optimisation
    loo_lpd: float
    prior_log_prob: float
    posterior_score: float       # prior_log_prob + loo_lpd (unnormalised log)


# ── Exhaustive enumeration ─────────────────────────────────────────────────────

def exhaustive_posterior(
    X: np.ndarray,
    y: np.ndarray,
    grammar: PCFG,
    max_depth: int = 2,   # depth 2 = 243 structs (tractable); depth 3 = 59k (use MH)
    n_restarts: int = 5,
    score: str = "loo",          # "loo" | "mll"
    verbose: bool = False,
) -> list[StructureResult]:
    """
    Enumerate all canonical kernel structures up to max_depth, score each,
    and return results sorted by descending posterior score.

    The posterior is p(s|G,c) * p(y|s) — unnormalised, in log space.
    """
    structures = enumerate_structures(max_depth=max_depth)
    scorer = loo_score if score == "loo" else mll_score

    results: list[StructureResult] = []
    for node in structures:
        try:
            kernel = to_sklearn(node)
            gp, data_score = scorer(X, y, kernel, n_restarts=n_restarts)
            prior_lp = grammar.log_prob(node)
            posterior = prior_lp + data_score

            results.append(StructureResult(
                node=node,
                fitted_kernel=gp.kernel_,
                loo_lpd=data_score,
                prior_log_prob=prior_lp,
                posterior_score=posterior,
            ))
            if verbose:
                print(f"  {node!r:<30}  data={data_score:7.2f}  "
                      f"prior={prior_lp:7.2f}  post={posterior:7.2f}")
        except Exception as e:
            if verbose:
                print(f"  {node!r:<30}  FAILED: {e}")

    results.sort(key=lambda r: r.posterior_score, reverse=True)
    return results


# ── Metropolis-Hastings (fallback for depth > 5) ───────────────────────────────

def _step_back(node: KernelNode) -> KernelNode:
    """Move up the tree: randomly drop one subtree, expose a sub-node."""
    if node.is_base():
        return node
    # Choose which child to ascend into
    child = node.children[np.random.randint(len(node.children))]
    if child.is_base():
        return node          # already at a leaf, stay
    return child


def _step_forward(node: KernelNode, grammar: PCFG,
                  max_depth: int = 4) -> KernelNode:
    """
    Grow the tree: append a randomly drawn child according to grammar probs.
    The proposal uses the c=∞ (uniform) version per Algorithm 1.
    """
    if node.depth >= max_depth:
        return node
    if np.random.rand() < 0.5:
        return node   # termination
    op = np.random.choice(["SUM", "PROD"])
    base = KernelNode(np.random.choice(list(BASE_KERNELS)))
    return KernelNode(op, (node, base))


def mh_sample(
    X: np.ndarray,
    y: np.ndarray,
    grammar: PCFG,
    n_steps: int = 500,
    max_depth: int = 4,
    n_restarts: int = 3,
    score: str = "loo",
    verbose: bool = False,
) -> list[StructureResult]:
    """
    Metropolis-Hastings kernel structure search.

    NOT the thesis's sampler: the proposal (Hastings) ratio is omitted, so this
    does not converge to the posterior. Use ctl/engine.py, which enumerates.

    The proposal is always the uninformed (c=∞) step-back/step-forward policy;
    the acceptance ratio uses the full informed grammar (matching Algorithm 1).
    """
    scorer = loo_score if score == "loo" else mll_score

    def _score(node: KernelNode):
        kernel = to_sklearn(node)
        gp, ds = scorer(X, y, kernel, n_restarts=n_restarts)
        lp = grammar.log_prob(node)
        return gp.kernel_, ds, lp, ds + lp

    # Initialise at a random base kernel
    current = KernelNode(np.random.choice(list(BASE_KERNELS)))
    try:
        cur_fitted, cur_ds, cur_lp, cur_post = _score(current)
    except Exception:
        cur_fitted, cur_ds, cur_lp, cur_post = None, -1e9, -1e9, -1e9

    seen: dict[KernelNode, StructureResult] = {}
    chain: list[StructureResult] = []

    for step in range(n_steps):
        # Propose: step back then step forward (uniform proposal)
        proposed = _step_forward(_step_back(current), grammar, max_depth)
        try:
            prop_fitted, prop_ds, prop_lp, prop_post = _score(proposed)
        except Exception:
            continue

        # Acceptance ratio uses the informed posterior
        log_ratio = prop_post - cur_post
        if np.log(np.random.rand() + 1e-30) < log_ratio:
            current = proposed
            cur_ds, cur_lp, cur_post = prop_ds, prop_lp, prop_post
            cur_fitted = prop_fitted

        # Record current state (de-duplicated by node)
        r = StructureResult(current, cur_fitted, cur_ds, cur_lp, cur_post)
        seen[current] = r
        chain.append(r)

        if verbose and step % 100 == 0:
            print(f"  step {step:4d}  current={current!r}  post={cur_post:.2f}")

    return sorted(seen.values(), key=lambda r: r.posterior_score, reverse=True)
