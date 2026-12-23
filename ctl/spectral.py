"""
Spectral-density approach to structure discovery (§5.3).

Instead of discrete search, represent structure as a distribution over the
spectral density of the kernel:
  RBF   → Gaussian bump centred at frequency 0 (smooth / "DC" component)
  PER   → narrow peak at some non-zero frequency
  LIN   → linear growth of power with frequency²

The spectral pre-filter (§5.4) uses the data's periodogram to RANK
candidate kernel structures BEFORE any expensive GP fitting:
  1. Compute the periodogram of the time series (FFT, O(N log N))
  2. For each candidate kernel, evaluate its spectral density on the
     same frequency grid
  3. Score by cosine similarity / correlation between periodogram and
     spectral density
  4. Keep only the top-K candidates for full GP scoring

This is a fast first pass: no matrix inversion, no gradient optimisation.
"""

from __future__ import annotations
import numpy as np
from typing import Sequence

from .kernels import KernelNode, enumerate_structures


# ── Spectral feature extraction ────────────────────────────────────────────────

def periodogram(y: np.ndarray, dt: float = 1.0) -> tuple[np.ndarray, np.ndarray]:
    """One-sided normalised periodogram.  Returns (freqs, power)."""
    n = len(y)
    y_c = y - y.mean()
    fft = np.abs(np.fft.rfft(y_c)) ** 2
    fft /= (fft.sum() + 1e-12)      # normalise to probability distribution over freqs
    freqs = np.fft.rfftfreq(n, d=dt)
    return freqs, fft


def extract_spectral_features(y: np.ndarray, dt: float = 1.0) -> dict:
    """
    Summarise the periodogram into a feature vector useful for structure
    classification.  All features are scale-independent.
    """
    freqs, power = periodogram(y, dt)

    # DC component fraction (slow, correlated → RBF-like)
    dc_frac = float(power[0])
    low_freq_frac = float(power[:max(1, len(power)//4)].sum())  # bottom quarter

    # Peak frequency (periodicity)
    peak_idx = int(power[1:].argmax()) + 1  # skip DC
    peak_freq = float(freqs[peak_idx])
    peak_power = float(power[peak_idx])

    # Spectral flatness (how spread / noise-like)
    geom_mean = float(np.exp(np.log(power + 1e-12).mean()))
    arith_mean = float(power.mean())
    spectral_flatness = geom_mean / (arith_mean + 1e-12)

    # Lag-1 autocorrelation (smooth → high; noisy → near 0)
    if len(y) > 1:
        ac1 = float(np.corrcoef(y[:-1], y[1:])[0, 1])
    else:
        ac1 = 0.0

    # Linear trend strength
    t = np.arange(len(y), dtype=float)
    m = np.polyfit(t, y, 1)
    trend_r2 = float(1 - np.var(y - np.polyval(m, t)) / (np.var(y) + 1e-12))

    return {
        "dc_frac":         dc_frac,
        "low_freq_frac":   low_freq_frac,
        "peak_freq":       peak_freq,
        "peak_power":      peak_power,
        "spectral_flatness": spectral_flatness,
        "autocorr_lag1":   ac1,
        "linear_trend_r2": trend_r2,
    }


def feature_vector(y: np.ndarray, dt: float = 1.0) -> np.ndarray:
    """Return features as a numpy array (for distance computations)."""
    f = extract_spectral_features(y, dt)
    return np.array([
        f["dc_frac"],
        f["low_freq_frac"],
        f["peak_power"],
        f["spectral_flatness"],
        f["autocorr_lag1"],
        f["linear_trend_r2"],
    ])


# ── Spectral density of a kernel ──────────────────────────────────────────────

def _rbf_spectral_density(freqs: np.ndarray, ls: float = 1.0) -> np.ndarray:
    """Squared exponential spectral density (Gaussian in frequency)."""
    s = np.exp(-2 * (np.pi * freqs * ls) ** 2)
    return s / (s.sum() + 1e-12)


def _per_spectral_density(freqs: np.ndarray, period: float = 2.0,
                           width: float = 0.5) -> np.ndarray:
    """Periodic kernel: narrow Gaussian peak at 1/period."""
    f0 = 1.0 / period
    s = np.exp(-0.5 * ((freqs - f0) / (width * f0 + 1e-6)) ** 2)
    s += np.exp(-0.5 * ((freqs + f0) / (width * f0 + 1e-6)) ** 2)  # mirror
    return s / (s.sum() + 1e-12)


def _lin_spectral_density(freqs: np.ndarray) -> np.ndarray:
    """Linear kernel: power grows as freq^2 (dominated by low frequencies)."""
    s = freqs ** 2 + 1e-8
    return s / (s.sum() + 1e-12)


def kernel_spectral_density(node: KernelNode, freqs: np.ndarray,
                             dominant_freq: float | None = None) -> np.ndarray:
    """
    Approximate spectral density of a KernelNode on the given frequency grid.

    dominant_freq: the data's estimated dominant non-DC frequency, used to
    parameterise PER so the score is adaptive rather than fixed at period=2.
    """
    if node.name == "RBF":
        return _rbf_spectral_density(freqs)
    elif node.name == "PER":
        # Use the data's dominant frequency if available; else a reasonable default
        if dominant_freq is not None and dominant_freq > 0:
            period = 1.0 / dominant_freq
        else:
            period = 2.0
        return _per_spectral_density(freqs, period=period)
    elif node.name == "LIN":
        return _lin_spectral_density(freqs)
    elif node.name == "MAT":
        return _rbf_spectral_density(freqs, ls=0.7)   # Matern ≈ smoother RBF
    elif node.name == "SUM":
        d1 = kernel_spectral_density(node.children[0], freqs, dominant_freq)
        d2 = kernel_spectral_density(node.children[1], freqs, dominant_freq)
        s = 0.5 * (d1 + d2)
        return s / (s.sum() + 1e-12)
    elif node.name == "PROD":
        d1 = kernel_spectral_density(node.children[0], freqs, dominant_freq)
        d2 = kernel_spectral_density(node.children[1], freqs, dominant_freq)
        s = np.sqrt(d1 * d2 + 1e-24)
        return s / (s.sum() + 1e-12)
    else:
        return _rbf_spectral_density(freqs)


def spectral_score(data_power: np.ndarray, kernel_sd: np.ndarray) -> float:
    """Cosine similarity between data periodogram and kernel spectral density."""
    n1 = np.linalg.norm(data_power)
    n2 = np.linalg.norm(kernel_sd)
    if n1 < 1e-12 or n2 < 1e-12:
        return 0.0
    return float(np.dot(data_power, kernel_sd) / (n1 * n2))


# ── Pre-filter ─────────────────────────────────────────────────────────────────

def spectral_prefilter(
    y: np.ndarray,
    structures: list[KernelNode],
    top_k: int = 10,
    dt: float = 1.0,
) -> list[tuple[KernelNode, float]]:
    """
    Rank kernel structures by spectral similarity to the data's periodogram.
    Returns top_k (node, score) pairs, sorted by descending score.

    Cost: O(N log N) for the FFT + O(K × N/2) for the kernel densities.
    No GP fitting, no matrix inversions.
    """
    freqs, power = periodogram(y, dt)

    # Extract dominant non-DC frequency for adaptive PER scoring
    dominant_idx = int(power[1:].argmax()) + 1
    dominant_freq = float(freqs[dominant_idx]) if len(freqs) > 1 else None

    ranked = []
    for node in structures:
        ksd = kernel_spectral_density(node, freqs, dominant_freq)
        sc  = spectral_score(power, ksd)
        ranked.append((node, sc))

    ranked.sort(key=lambda x: x[1], reverse=True)
    return ranked[:top_k]


# ── Spectral prior ─────────────────────────────────────────────────────────────

def spectral_prior_log_probs(
    structures: list[KernelNode],
    y: np.ndarray,
    dt: float = 1.0,
    temperature: float = 5.0,
) -> dict[KernelNode, float]:
    """
    Convert spectral similarity scores into log-prior probabilities.
    Can be combined with or used instead of the PCFG grammar prior.

    temperature controls sharpness: high T → nearly uniform; low T → peaked.
    """
    freqs, power = periodogram(y, dt)
    dominant_idx = int(power[1:].argmax()) + 1
    dominant_freq = float(freqs[dominant_idx]) if len(freqs) > 1 else None
    scores = np.array([
        spectral_score(power, kernel_spectral_density(node, freqs, dominant_freq))
        for node in structures
    ])
    # Softmax with temperature
    scores = scores * temperature
    scores -= scores.max()
    log_probs = scores - np.log(np.exp(scores).sum() + 1e-12)
    return {node: float(lp) for node, lp in zip(structures, log_probs)}
