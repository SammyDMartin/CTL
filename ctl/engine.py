"""
Corrected CTL engine: GP fitting *with observation noise*, the thesis's
unambiguous X_B grammar, and the exact posterior by enumeration.

A structure is a tuple (B1, op, B2, op, B3 ...) read left to right, i.e.
((B1 op B2) op B3): exactly the unary trees the thesis's grammar generates.
Inputs are assumed scaled so the full series spans [-1, 1].
"""
from __future__ import annotations
import itertools
from dataclasses import dataclass
import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize

BASES = ("LIN", "PER", "RBF")
N_RULES = 24                       # 3 start rules + 7 per non-terminal (thesis 2.1.1)


# ---------------------------------------------------------------- structures
def strings(max_len=3):
    out = []
    for n in range(1, max_len + 1):
        for bs in itertools.product(BASES, repeat=n):
            for ops in itertools.product("+*", repeat=n - 1):
                s = [bs[0]]
                for o, b in zip(ops, bs[1:]):
                    s += [o, b]
                out.append(tuple(s))
    return out


def canonical(s):
    """Sum-of-products normal form, merging algebraically identical kernels:
    order is ignored, RBF*RBF = RBF, LIN+LIN = LIN, PER*PER kept distinct."""
    terms = [(s[0],)]
    for op, b in zip(s[1::2], s[2::2]):
        terms = terms + [(b,)] if op == "+" else [t + (b,) for t in terms]
    clean = []
    for t in terms:
        t = sorted(t)
        while t.count("RBF") > 1:
            t.remove("RBF")
        clean.append(tuple(t))
    while clean.count(("LIN",)) > 1:
        clean.remove(("LIN",))
    return tuple(sorted(clean, key=lambda t: (len(t), t)))


def name(c):
    return " + ".join("×".join(t) for t in c)


def classes(max_len=3):
    """canonical form -> list of grammar strings that produce it."""
    d = {}
    for s in strings(max_len):
        d.setdefault(canonical(s), []).append(s)
    return d


# ------------------------------------------------------------------ GP model
@dataclass
class Fit:
    theta: np.ndarray
    logml: float
    bic: float        # -BIC/2: approximate log evidence, higher is better
    loo: float
    n_par: int


class GP:
    """Kernel = variance-weighted sum of products of base kernels + noise."""

    def __init__(self, struct, x, y, noise=True):
        self.c, self.x = struct, np.asarray(x, float)
        self.mu, self.sd = float(np.mean(y)), float(np.std(y)) or 1.0
        self.y = (np.asarray(y, float) - self.mu) / self.sd
        self.noise = noise
        self.kinds, self.bounds = [], []
        span = np.ptp(self.x)
        dx = span / (len(x) - 1)
        self.B = dict(var=(1e-4, 1e4), ell=(dx, 10 * span),
                      per=(3 * dx, span), wid=(0.2, 10.0), off=(1e-3, 10.0),
                      noise=(1e-5, 2.0))
        for t in struct:
            self._add("var")
            for b in t:
                for k in dict(RBF=["ell"], PER=["per", "wid"], LIN=["off"])[b]:
                    self._add(k)
        if noise:
            self._add("noise")

    def _add(self, k):
        self.kinds.append(k)
        self.bounds.append(tuple(np.log(self.B[k])))

    def _K(self, th, a, b, grad=False):
        d = a[:, None] - b[None, :]
        K, G, i = np.zeros(d.shape), [], 0
        for t in self.c:
            v = np.exp(th[i]); i += 1
            T, parts = np.full(d.shape, v), []
            for base in t:
                if base == "RBF":
                    r = (d / np.exp(th[i])) ** 2
                    k, dk = np.exp(-r / 2), [r]; i += 1          # d log k / d th
                elif base == "PER":
                    p, w = np.exp(th[i]), np.exp(th[i + 1]); i += 2
                    u = np.pi * d / p; s2 = np.sin(u) ** 2
                    k = np.exp(-2 * s2 / w**2)
                    dk = [2 * np.sin(2 * u) * u / w**2, 4 * s2 / w**2]
                else:
                    o = np.exp(th[i]) ** 2; i += 1
                    k = np.outer(a, b) + o
                    dk = None
                parts.append((k, dk, o if base == "LIN" else 0))
                T = T * k
            K = K + T
            if grad:
                G.append(T)
                for j, (k, dk, o) in enumerate(parts):
                    if dk is not None:
                        G += [T * g for g in dk]
                    else:
                        rest = np.full(d.shape, v)
                        for m, q in enumerate(parts):
                            if m != j:
                                rest = rest * q[0]
                        G.append(rest * 2 * o)
        return K, G

    def _s2(self, th):
        return np.exp(th[-1]) if self.noise else 1e-6

    def nll(self, th):
        n = len(self.y)
        K, G = self._K(th, self.x, self.x, True)
        K[np.diag_indices(n)] += self._s2(th) + 1e-8
        try:
            cf = cho_factor(K, lower=True)
        except Exception:
            return 1e10, np.zeros_like(th)
        a = cho_solve(cf, self.y)
        Q = np.outer(a, a) - cho_solve(cf, np.eye(n))
        g = [-0.5 * np.sum(Q * D) for D in G]
        if self.noise:
            g.append(-0.5 * np.trace(Q) * self._s2(th))
        f = 0.5 * self.y @ a + np.log(np.diag(cf[0])).sum() + n / 2 * np.log(2 * np.pi)
        return f, np.array(g)

    def _inits(self, rng, restarts):
        r = self.y - np.polyval(np.polyfit(self.x, self.y, 1), self.x)
        P = np.abs(np.fft.rfft(r, 4 * len(r))) ** 2
        f = np.fft.rfftfreq(4 * len(r), (self.x[-1] - self.x[0]) / (len(r) - 1))
        lo, hi = self.B["per"]
        ok = (f >= 1 / hi) & (f <= 1 / lo)
        order = np.argsort(-P[ok])
        peaks = [1 / f[ok][order[0]]]
        for j in order:
            if all(abs(np.log(1 / f[ok][j] / q)) > 0.3 for q in peaks):
                peaks.append(1 / f[ok][j])
            if len(peaks) == 3:
                break
        base = dict(var=0.5, ell=0.5, wid=1.0, off=0.5, noise=0.1)
        for m in range(restarts + 1):
            th, np_ = [], 0
            for k in self.kinds:
                if k == "per":
                    v = peaks[(m + np_) % len(peaks)]; np_ += 1
                    th.append(np.log(v) + 0.05 * rng.normal() * (m > 0))
                else:
                    th.append(np.log(base[k]) + rng.normal() * (m > 0))
            yield np.clip(th, *np.array(self.bounds).T)

    def fit(self, restarts=4, seed=0):
        best = None
        for th0 in self._inits(np.random.default_rng(seed), restarts):
            o = minimize(self.nll, th0, jac=True, method="L-BFGS-B",
                         bounds=self.bounds, options=dict(maxiter=150))
            if best is None or o.fun < best.fun:
                best = o
        self.th, n, k = best.x, len(self.y), len(best.x)
        K = self._K(self.th, self.x, self.x)[0]
        K[np.diag_indices(n)] += self._s2(self.th) + 1e-8
        self.L = np.linalg.cholesky(K)
        self.a = cho_solve((self.L, True), self.y)
        iv = (solve_triangular(self.L, np.eye(n), lower=True) ** 2).sum(0)
        loo = float(-0.5 * np.sum(np.log(2 * np.pi / iv) + self.a**2 / iv))
        return Fit(self.th, -best.fun, -best.fun - k / 2 * np.log(n), loo, k)

    def predict(self, xs):
        """Mean and variance of noisy observations, original units."""
        Ks = self._K(self.th, np.asarray(xs, float), self.x)[0]
        V = solve_triangular(self.L, Ks.T, lower=True)
        kss = np.array([self._K(self.th, np.array([q]), np.array([q]))[0][0, 0] for q in xs])
        var = np.maximum(kss - (V**2).sum(0), 0) + self._s2(self.th)
        return self.mu + self.sd * Ks @ self.a, self.sd**2 * var


# -------------------------------------------------------- grammar (Eq. 2.1)
def productions(s):
    """Unique parse of a string: Start->B, X_B->(X_B) op B', X_B->Terminal."""
    out, cur = [("Start", s[0])], s[0]
    for op, b in zip(s[1::2], s[2::2]):
        out.append((cur, op + b)); cur = b
    return out + [(cur, "end")]


RULES = {"Start": list(BASES),
         **{b: [o + q for o in "+*" for q in BASES] + ["end"] for b in BASES}}


class Grammar:
    def __init__(self, corpus, space, c):
        """corpus: canonical structures. Their count is shared equally between
        the equivalent strings that spell the same kernel."""
        self.c, self.n = c, {}
        for k in corpus:
            for s in space[k]:
                for r in productions(s):
                    self.n[r] = self.n.get(r, 0) + 1 / len(space[k])

    def p(self, left, right):
        R = RULES[left]
        if np.isinf(self.c):
            return 1 / len(R)
        e = self.c / N_RULES
        return (self.n.get((left, right), 0) + e) / (
            sum(self.n.get((left, r), 0) for r in R) + e * len(R))

    def logprior(self, space):
        """Prior of each distinct kernel, summed over its spellings, normalised."""
        lp = {k: np.logaddexp.reduce([sum(np.log(self.p(*r)) for r in productions(s))
                                      for s in ss]) for k, ss in space.items()}
        z = np.logaddexp.reduce(list(lp.values()))
        return {k: v - z for k, v in lp.items()}


def posterior(evidence, logprior):
    ks = list(evidence)
    v = np.array([evidence[k] + logprior[k] for k in ks])
    v = np.exp(v - np.logaddexp.reduce(v))
    return dict(zip(ks, v))


def choose_c(corpus, space, grid=10.0 ** np.arange(-9, 5)):
    """Empirical Bayes: c that best predicts each corpus member from the rest."""
    def score(c):
        return sum(Grammar(corpus[:i] + corpus[i + 1:], space, c).logprior(space)[k]
                   for i, k in enumerate(corpus))
    return max(grid, key=score)
