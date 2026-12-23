"""
Probabilistic Context-Free Grammar for kernel structures.

Differences from the original:
- Full Dirichlet posterior with concentration c (empirical Bayes c via LOO)
- Leave-one-out grammar construction so each series' prior excludes itself
- NOTE: counts parent/child node types; this is not the thesis's unambiguous
  X_B grammar. ctl/engine.py implements that.
"""

from __future__ import annotations
from collections import defaultdict
from typing import Sequence
import numpy as np

from .kernels import KernelNode


class PCFG:
    """
    Grammar over kernel trees.

    Productions are (parent_name, child_name) pairs.
    The root non-terminal is 'Start'; base kernels are terminals.
    Pseudocount c controls Dirichlet concentration (c=0 → ML counts,
    c→∞ → uniform prior).
    """

    def __init__(self, c: float = 1.0):
        self.c = c
        self._counts: dict[tuple[str, str], float] = defaultdict(float)
        self._parent_totals: dict[str, float] = defaultdict(float)
        self._children_per_parent: dict[str, set[str]] = defaultdict(set)

    # ── fitting ────────────────────────────────────────────────────────────────

    def add_tree(self, root: KernelNode, weight: float = 1.0):
        """Accumulate production-rule counts from a single kernel tree."""
        self._traverse(root, "Start", weight)

    def _traverse(self, node: KernelNode, parent: str, weight: float):
        child = node.name
        self._counts[(parent, child)] += weight
        self._parent_totals[parent] += weight
        self._children_per_parent[parent].add(child)

        if not node.is_base():
            for ch in node.children:
                self._traverse(ch, child, weight)

    # ── querying ───────────────────────────────────────────────────────────────

    @property
    def alphabet_size(self) -> int:
        """Number of distinct child symbols seen (used for pseudocount scaling)."""
        all_children: set[str] = set()
        for parent_set in self._children_per_parent.values():
            all_children |= parent_set
        return max(1, len(all_children))

    def prob(self, parent: str, child: str) -> float:
        """Dirichlet-smoothed production probability."""
        G = self.alphabet_size
        num   = self._counts[(parent, child)] + self.c
        denom = self._parent_totals[parent] + self.c * G
        if denom == 0:
            return 1e-10   # unseen parent (can happen in LOO grammars with c=0)
        return float(num / denom)

    def log_prob(self, root: KernelNode) -> float:
        """Log probability of an entire kernel tree under this grammar."""
        return self._log_prob_node(root, "Start")

    def _log_prob_node(self, node: KernelNode, parent: str) -> float:
        p = self.prob(parent, node.name)
        lp = np.log(p + 1e-30)
        if not node.is_base():
            for ch in node.children:
                lp += self._log_prob_node(ch, node.name)
        return lp

    def summary(self) -> str:
        lines = ["PCFG production rules (c={:.3f}):".format(self.c)]
        for parent in sorted(self._parent_totals):
            lines.append(f"\n  {parent} →")
            children = self._children_per_parent[parent]
            for child in sorted(children):
                p = self.prob(parent, child)
                ct = self._counts[(parent, child)]
                lines.append(f"    {child}: {p:.3f}  (count {ct:.1f})")
        return "\n".join(lines)


# ── Grammar construction from a corpus ────────────────────────────────────────

def corpus_grammar(trees: Sequence[KernelNode], c: float = 1.0,
                   weights: Sequence[float] | None = None) -> PCFG:
    """Build a PCFG from a full corpus of fitted trees."""
    g = PCFG(c=c)
    if weights is None:
        weights = [1.0] * len(trees)
    for tree, w in zip(trees, weights):
        g.add_tree(tree, weight=w)
    return g


def loo_grammars(trees: Sequence[KernelNode], c: float = 1.0,
                 weights: Sequence[float] | None = None) -> list[PCFG]:
    """
    Return a list of leave-one-out grammars: grammar[i] is built from all
    trees *except* trees[i].  Matches the thesis's CTL03C approach.
    """
    if weights is None:
        weights = [1.0] * len(trees)
    grammars = []
    for i in range(len(trees)):
        g = PCFG(c=c)
        for j, (tree, w) in enumerate(zip(trees, weights)):
            if j != i:
                g.add_tree(tree, weight=w)
        grammars.append(g)
    return grammars


# ── Empirical-Bayes pseudocount ────────────────────────────────────────────────

def fit_c_empirical_bayes(trees: Sequence[KernelNode],
                           c_grid: Sequence[float] | None = None,
                           ) -> float:
    """
    Choose c by maximising the leave-one-out grammar log-likelihood on the
    corpus itself (Eq. 2.1 generalisation).

    For each c, build the LOO grammar for each series i, then score tree[i]
    under that grammar.  Choose c with the highest total LOO log-prob.
    """
    if c_grid is None:
        # Start at 1e-3, not 0: c=0 gives ML estimates where unseen rules get prob 0
        c_grid = [1e-3, 0.01, 0.05, 0.1, 0.5, 1.0, 2.0, 5.0, 10.0, 50.0]

    best_c = 1.0
    best_score = -np.inf

    for c in c_grid:
        loo_gs = loo_grammars(trees, c=c)
        total = sum(g.log_prob(t) for g, t in zip(loo_gs, trees))
        if total > best_score:
            best_score = total
            best_c = c

    return best_c
