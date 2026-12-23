"""
LLM in-context prior (§6.2, approach 1: "In-context, no training").

Uses a language model to suggest kernel structures based on:
  1. Time-series features extracted from the data (FFT, autocorrelation, trend)
  2. Corpus examples (feature-summary → best fitted structure) in the prompt
  3. The LLM's pretrained world knowledge about the domain

The LLM's ranking is converted to log-prior probabilities and combined
with the GP likelihood, giving:

  LLM world-knowledge prior × rigorous data likelihood → posterior

Key design points (from IDEATION.md §6.1):
  - No fine-tuning: we use the model in-context only, preserving world knowledge
  - The LLM proposes; the GP likelihood decides
  - If the posterior pulls far from the LLM prior → OOD signal
"""

from __future__ import annotations
import json
import os
from typing import Optional

import numpy as np

from .kernels import KernelNode, enumerate_structures
from .spectral import extract_spectral_features, feature_vector


KERNEL_DESCRIPTIONS = {
    "RBF":     "RBF (smooth / squared-exponential) — gradually varying, no periodicity",
    "PER":     "PER (periodic / ExpSineSquared) — regular oscillations, seasonality",
    "LIN":     "LIN (linear / dot-product) — linear trend",
    "SUM":     "SUM (+) — additive composition: both components present independently",
    "PROD":    "PROD (×) — multiplicative: one component modulates the other",
}

VALID_STRUCTURES_DEPTH1 = [
    "RBF", "PER", "LIN",
    "(RBF+PER)", "(RBF+LIN)", "(PER+LIN)",
    "(RBF×PER)", "(RBF×LIN)", "(PER×LIN)",
    "(RBF+RBF)", "(PER+PER)", "(LIN+LIN)",
    "(RBF×RBF)", "(PER×PER)", "(LIN×LIN)",
]


def _format_features(feats: dict) -> str:
    return (
        f"  autocorr_lag1={feats['autocorr_lag1']:.3f}  "
        f"peak_power={feats['peak_power']:.3f}  "
        f"peak_freq={feats['peak_freq']:.3f}  "
        f"low_freq_frac={feats['low_freq_frac']:.3f}  "
        f"linear_r2={feats['linear_trend_r2']:.3f}"
    )


def _build_prompt(
    test_features: dict,
    corpus_examples: list[dict],
    candidate_structures: list[str],
) -> str:
    """Build the in-context learning prompt for structure suggestion."""

    system_msg = """You are an expert in Gaussian process kernel structure selection for time series analysis.

Given features of a time series and examples from a related corpus, suggest the most likely kernel structure(s).

Kernel vocabulary:
- RBF: smooth, slowly-varying signal (correlated over short timescales)
- PER: periodic / seasonal oscillations
- LIN: linear trend (increases or decreases steadily)
- SUM (+): both components present additively
- PROD (×): one component modulates the amplitude of another

Feature guide:
- high autocorr_lag1 (>0.7): smooth signal → RBF likely
- high peak_power (>0.1) at non-zero frequency: periodic component → PER likely
- high linear_r2 (>0.5): linear trend → LIN likely
- combinations of the above → compositional structures"""

    corpus_section = ""
    if corpus_examples:
        corpus_section = "\n\nCorpus examples (related series → their best-fitting structure):\n"
        for ex in corpus_examples:
            corpus_section += f"  Features: {_format_features(ex['features'])}\n"
            corpus_section += f"  Best structure: {ex['structure']}\n\n"

    user_msg = f"""New time series features:
{_format_features(test_features)}
{corpus_section}
Candidate structures (from simplest to more complex):
{chr(10).join('  ' + s for s in candidate_structures)}

Rank the top 5 candidate structures from most to least likely for this time series.
For each, give:
1. The structure string (exactly as listed above)
2. A probability estimate (0-1, sum to 1 across your top 5)
3. A one-line reason

Respond ONLY with valid JSON in this format:
{{
  "rankings": [
    {{"structure": "PER", "probability": 0.4, "reason": "high peak_power suggests periodicity"}},
    ...
  ]
}}"""

    return system_msg, user_msg


def llm_suggest_structures(
    y: np.ndarray,
    corpus_trees: Optional[list[KernelNode]] = None,
    corpus_ys: Optional[list[np.ndarray]] = None,
    candidate_structures: Optional[list[str]] = None,
    model: str = "claude-haiku-4-5-20251001",
    api_key: Optional[str] = None,
) -> dict[str, float]:
    """
    Ask an LLM to suggest kernel structure probabilities for a time series.

    Returns a dict mapping structure string → log-probability.
    Falls back to uniform distribution if the API call fails.

    Args:
        y: time series values (1D numpy array)
        corpus_trees: KernelNode structures fitted to the corpus
        corpus_ys: corresponding corpus y arrays (for feature extraction)
        candidate_structures: list of structure strings to consider
        model: Anthropic model ID
        api_key: Anthropic API key (uses ANTHROPIC_API_KEY env var if None)
    """
    try:
        import anthropic
    except ImportError:
        raise ImportError("pip install anthropic  to use LLM prior")

    if candidate_structures is None:
        candidate_structures = VALID_STRUCTURES_DEPTH1

    # Extract features for test series
    test_feats = extract_spectral_features(y)

    # Build corpus examples
    corpus_examples = []
    if corpus_trees and corpus_ys:
        for tree, cy in zip(corpus_trees, corpus_ys):
            feats = extract_spectral_features(cy)
            corpus_examples.append({
                "features":  feats,
                "structure": repr(tree),
            })

    system_msg, user_msg = _build_prompt(test_feats, corpus_examples,
                                          candidate_structures)

    client = anthropic.Anthropic(
        api_key=api_key or os.environ.get("ANTHROPIC_API_KEY")
    )

    try:
        response = client.messages.create(
            model=model,
            max_tokens=1024,
            system=system_msg,
            messages=[{"role": "user", "content": user_msg}],
        )
        text = response.content[0].text.strip()

        # Parse JSON response
        if "```json" in text:
            text = text.split("```json")[1].split("```")[0].strip()
        elif "```" in text:
            text = text.split("```")[1].split("```")[0].strip()

        result = json.loads(text)
        rankings = result["rankings"]

        # Convert to log-probabilities
        log_probs: dict[str, float] = {}
        for item in rankings:
            struct = item["structure"]
            prob = float(item["probability"])
            log_probs[struct] = np.log(max(prob, 1e-6))

        # Fill in unseen candidates with very low log-prob
        for s in candidate_structures:
            if s not in log_probs:
                log_probs[s] = np.log(1e-6)

        return log_probs, text

    except Exception as e:
        # Fallback: uniform distribution
        n = len(candidate_structures)
        log_probs = {s: np.log(1.0 / n) for s in candidate_structures}
        return log_probs, f"LLM call failed: {e}"


def llm_log_prob_for_node(node: KernelNode,
                           llm_log_probs: dict[str, float]) -> float:
    """Look up a KernelNode's log-probability from LLM output."""
    key = repr(node)
    if key in llm_log_probs:
        return llm_log_probs[key]
    # Try canonical forms
    return llm_log_probs.get(node.name, np.log(1e-6))


def ood_score(
    posterior_log_probs: dict[str, float],
    llm_log_probs: dict[str, float],
) -> float:
    """
    Out-of-distribution score (§6.4): KL divergence from LLM prior to
    GP posterior.  High KL → data pulled far from LLM prior → OOD signal.
    """
    # Normalise posteriors (softmax)
    structures = list(posterior_log_probs.keys())
    post_lps = np.array([posterior_log_probs[s] for s in structures])
    post_lps -= post_lps.max()
    post_probs = np.exp(post_lps)
    post_probs /= post_probs.sum()

    llm_lps = np.array([llm_log_probs.get(s, np.log(1e-6)) for s in structures])
    llm_lps -= llm_lps.max()
    llm_probs = np.exp(llm_lps)
    llm_probs /= llm_probs.sum()

    # KL(posterior || LLM prior)
    kl = float(np.sum(post_probs * (np.log(post_probs + 1e-12) -
                                     np.log(llm_probs + 1e-12))))
    return kl
