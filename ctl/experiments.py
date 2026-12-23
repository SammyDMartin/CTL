"""
Experiments matching the thesis + Phase 0 probes.

identifiability_probe()  — H3 test: does the true structure win on LOO?
thesis_experiment()      — faithful replica of the thesis's CTL evaluation
generate_*()             — synthetic data generators
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass

from sklearn.gaussian_process import GaussianProcessRegressor

from .kernels import KernelNode, enumerate_structures, to_sklearn, BASE_KERNELS
from .scoring import loo_score


# ── Data generators ────────────────────────────────────────────────────────────

def generate_periodic(n: int = 50, period: float = 2.0,
                      noise: float = 0.1, rng: np.random.Generator | None = None
                      ) -> tuple[np.ndarray, np.ndarray]:
    rng = rng or np.random.default_rng()
    X = np.linspace(0, 10, n).reshape(-1, 1)
    y = np.sin(2 * np.pi * X.ravel() / period) + noise * rng.standard_normal(n)
    return X, y


def generate_rbf(n: int = 50, length_scale: float = 1.0,
                 noise: float = 0.1, rng: np.random.Generator | None = None
                 ) -> tuple[np.ndarray, np.ndarray]:
    from sklearn.gaussian_process.kernels import RBF as RBFk
    rng = rng or np.random.default_rng()
    seed = int(rng.integers(0, 2**31))
    X = np.linspace(0, 10, n).reshape(-1, 1)
    gp = GaussianProcessRegressor(kernel=RBFk(length_scale), random_state=seed)
    y = gp.sample_y(X, n_samples=1, random_state=seed).ravel()
    y += noise * rng.standard_normal(n)
    return X, y


def generate_linear(n: int = 50, slope: float = 0.5,
                    noise: float = 0.2, rng: np.random.Generator | None = None
                    ) -> tuple[np.ndarray, np.ndarray]:
    rng = rng or np.random.default_rng()
    X = np.linspace(0, 10, n).reshape(-1, 1)
    y = slope * X.ravel() + noise * rng.standard_normal(n)
    return X, y


def generate_from_kernel(node: KernelNode, n: int = 50,
                         noise: float = 0.1,
                         rng: np.random.Generator | None = None
                         ) -> tuple[np.ndarray, np.ndarray]:
    """Sample from the exact GP prior defined by a KernelNode."""
    rng = rng or np.random.default_rng()
    seed = int(rng.integers(0, 2**31))
    X = np.linspace(0, 10, n).reshape(-1, 1)
    gp = GaussianProcessRegressor(kernel=to_sklearn(node), random_state=seed)
    y = gp.sample_y(X, n_samples=1, random_state=seed).ravel()
    y += noise * rng.standard_normal(n)
    return X, y


# ── H3 Identifiability probe ───────────────────────────────────────────────────

@dataclass
class IdentifiabilityResult:
    true_node: KernelNode
    n_trials: int
    recovery_rate: float           # fraction of trials where true kernel wins
    mean_rank_of_true: float
    n_structures_evaluated: int
    per_trial: list[dict]          # per-trial details

    def report(self) -> str:
        lines = [
            "## Identifiability Probe",
            f"\nTrue structure: `{self.true_node!r}`",
            f"Trials: {self.n_trials}",
            f"Structures evaluated per trial: {self.n_structures_evaluated}",
            f"",
            f"**Recovery rate (LOO selects true structure): "
            f"{self.recovery_rate:.1%}**",
            f"Mean rank of true structure: {self.mean_rank_of_true:.1f}",
        ]
        if self.recovery_rate == 0.0:
            lines.append(
                "\n→ H3 holds: identifiability failure even with good fitting.\n"
                "  The prior must break the tie — structure recovery from one\n"
                "  series at this noise/sample level is impossible without it."
            )
        else:
            lines.append(
                "\n→ True structure is identifiable. Failure in original was H1\n"
                "  (bad optimisation) or H2 (insufficient MH mixing)."
            )
        return "\n".join(lines)


def identifiability_probe(
    true_node: KernelNode,
    n_trials: int = 30,
    n_points: int = 50,
    noise: float = 0.1,
    max_depth: int = 2,
    n_restarts: int = 5,
    seed: int = 0,
    verbose: bool = True,
) -> IdentifiabilityResult:
    """
    Phase 0, Experiment B: draw n_trials series from the true_node kernel,
    fit ALL structures up to max_depth with full optimisation (LOO score),
    and measure how often the true structure wins.

    This directly tests H3 (identifiability) — no grammar, no prior,
    no MH. Just: can the data, with a good fitter, identify the structure?
    """
    rng = np.random.default_rng(seed)
    structures = enumerate_structures(max_depth=max_depth)
    true_canon = true_node.canonical()

    if verbose:
        print(f"Identifiability probe: true structure = {true_node!r}")
        print(f"  Structures to evaluate: {len(structures)}")
        print(f"  Trials: {n_trials}, N={n_points}, noise={noise}")

    per_trial = []
    true_won = 0
    ranks = []

    for trial in range(n_trials):
        X, y = generate_from_kernel(true_node, n=n_points, noise=noise, rng=rng)
        scores: list[tuple[KernelNode, float]] = []

        for node in structures:
            try:
                _, s = loo_score(X, y, to_sklearn(node), n_restarts=n_restarts)
                scores.append((node, s))
            except Exception:
                pass

        if not scores:
            continue

        scores.sort(key=lambda x: x[1], reverse=True)
        ranked_nodes = [n for n, _ in scores]

        # Find rank of true structure (canonical match)
        rank = next(
            (i + 1 for i, n in enumerate(ranked_nodes)
             if n.canonical() == true_canon),
            len(ranked_nodes) + 1,
        )
        won = rank == 1
        if won:
            true_won += 1
        ranks.append(rank)

        if verbose and (trial % 5 == 0 or trial < 3):
            top = ranked_nodes[0]
            print(f"  Trial {trial+1:3d}: winner={top!r}  "
                  f"true rank={rank}  {'✓' if won else '✗'}")

        per_trial.append({
            "trial": trial + 1,
            "top_structure": repr(ranked_nodes[0]),
            "true_rank": rank,
            "won": won,
        })

    return IdentifiabilityResult(
        true_node=true_node,
        n_trials=len(per_trial),
        recovery_rate=true_won / max(len(per_trial), 1),
        mean_rank_of_true=float(np.mean(ranks)) if ranks else float("nan"),
        n_structures_evaluated=len(structures),
        per_trial=per_trial,
    )


# ── Thesis experiment replica ──────────────────────────────────────────────────

@dataclass
class ThesisExperimentResult:
    scenario: str
    corpus_true_structures: list[KernelNode]
    corpus_fitted_structures: list[KernelNode]
    transfer_true_structure: KernelNode
    transfer_result_structure: KernelNode
    transfer_rank: int
    transfer_loo: float
    baseline_loo: float            # best LOO without prior (flat c=∞ grammar)

    def report(self) -> str:
        correct = (self.transfer_result_structure.canonical() ==
                   self.transfer_true_structure.canonical())
        lines = [
            f"## Thesis experiment: {self.scenario}",
            f"\nCorpus ({len(self.corpus_true_structures)} series):",
        ]
        for i, (t, f) in enumerate(zip(self.corpus_true_structures,
                                        self.corpus_fitted_structures)):
            match = "✓" if t.canonical() == f.canonical() else "✗"
            lines.append(f"  {i+1}. true={t!r}  fitted={f!r}  {match}")

        lines += [
            f"\nTransfer target: `{self.transfer_true_structure!r}`",
            f"CTL found:       `{self.transfer_result_structure!r}` "
            f"  (rank {self.transfer_rank})  "
            f"{'✓ CORRECT' if correct else '✗ wrong'}",
            f"  CTL LOO={self.transfer_loo:.2f}   "
            f"Baseline LOO={self.baseline_loo:.2f}  "
            f"Δ={self.transfer_loo - self.baseline_loo:+.2f}",
        ]
        return "\n".join(lines)
