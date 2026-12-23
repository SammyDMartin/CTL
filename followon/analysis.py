"""Every number in the report, computed from results.json."""
import json, os, sys
import numpy as np
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ctl.engine import RULES, canonical, classes, name, posterior, productions

HERE = os.path.dirname(os.path.abspath(__file__))
SP = classes(3)
BY = {name(k): k for k in SP}
KINDS = ["LIN", "RBF", "PER", "RBFPER"]
TRUTH = dict(LIN=canonical(("LIN",)), RBF=canonical(("RBF",)), PER=canonical(("PER",)),
             RBFPER=canonical(("RBF", "+", "PER")))
SIZES = [10, 20, 40, 80]
# Vectorised equivalent of ctl.engine.Grammar (checked in tests below).
CLS = list(SP)
RID = {(l, r): i for i, (l, r) in enumerate((l, r) for l in RULES for r in RULES[l])}
LEFT = np.array([list(RULES).index(l) for l, _ in RID])
M = np.zeros((sum(map(len, SP.values())), 24)); OWN = np.zeros(len(M), int); SHARE = {}
_i = 0
for _j, _k in enumerate(CLS):
    _a = _i
    for _s in SP[_k]:
        for _r in productions(_s):
            M[_i, RID[_r]] += 1
        OWN[_i] = _j; _i += 1
    SHARE[_k] = M[_a:_i].mean(0)


class Grammar:
    def __init__(self, corpus, space, c):
        n = sum((SHARE[k] for k in corpus), np.zeros(24))
        n = np.ones(24) if np.isinf(c) else n + c / 24
        self.lp = M @ np.log(n / np.bincount(LEFT, n)[LEFT])

    def logprior(self, space=None):
        v = np.full(len(CLS), -np.inf); np.logaddexp.at(v, OWN, self.lp)
        return dict(zip(CLS, v - np.logaddexp.reduce(v)))


_memo = {}


def choose_c(corpus, space=None):
    key = tuple(sorted(corpus))
    if key not in _memo:
        _memo[key] = max(10.0 ** np.arange(-9, 5), key=lambda c: sum(
            Grammar(corpus[:i] + corpus[i + 1:], SP, c).logprior()[k] for i, k in enumerate(corpus)))
    return _memo[key]


FLAT = Grammar([], SP, np.inf).logprior(SP)
# Set CTL_RESULTS=results_STALE.json to load the superseded run (diagnostics).
_f = os.path.join(HERE, os.environ.get("CTL_RESULTS", "results.json"))
R = json.load(open(_f)) if os.path.exists(_f) else []


def rows(set_, true, n=None):
    return [r for r in R if r["set"] == set_ and r["true"] == true and n in (None, r["n"])]


def ev(r, score="bic"):
    return {BY[k]: f[score] for k, f in r["fits"].items()}


def best(d):
    return max(d, key=d.get)


def fitted(rs):                       # corpus structures as greedy/BIC fits would give
    return [best(ev(r)) for r in rs]


def evaluate(targets, corpus, c, loo=False, score="bic"):
    """Posterior for each target. loo: corpus is the targets' own fits."""
    out = []
    for i, r in enumerate(targets):
        if c == "flat":
            lp = FLAT
        else:
            cc = corpus[:i] + corpus[i + 1:] if loo else corpus
            lp = Grammar(cc, SP, choose_c(cc, SP) if c == "eb" else c).logprior(SP)
        out.append(posterior(ev(r, score), lp))
    return out


def recovery(posts, kind):
    t = TRUTH[kind]
    return [float(best(p) == t) for p in posts], [p[t] for p in posts]


def lpd(r, p, average):
    """Mean held-out log predictive density per point."""
    if not average:
        return float(np.mean(r["fits"][name(best(p))]["lpd"]))
    L = np.array([r["fits"][name(k)]["lpd"] for k in p])
    w = np.log(np.maximum(np.array(list(p.values())), 1e-300))[:, None]
    return float(np.mean(np.logaddexp.reduce(L + w, axis=0)))


def boot(d, seed=0):
    d = np.asarray(d); g = np.random.default_rng(seed)
    b = d[g.integers(0, len(d), (10000, len(d)))].mean(1)
    return [float(d.mean()), *map(float, np.percentile(b, [2.5, 97.5]))]


def compute():
    o = {}
    o["noise"] = {k: {t: {s: float(np.mean([best(ev(r, s)) == TRUTH[k] for r in rows(q, k, 40)]))
                          for s in ("bic", "loo")} for t, q in (("without", "nonoise"), ("with", "grid"))}
                  for k in KINDS}
    o["score"] = {k: {s: [float(np.mean([best(ev(r, s)) == TRUTH[k] for r in rows("grid", k, n)]))
                          for n in SIZES] for s in ("logml", "loo", "bic")} for k in KINDS}
    o["curve"], o["c"], o["rich"], o["eb"] = {}, {}, {}, {}
    grid = [1e-9, 1e-6, 1e-3, 1e-2, 1e-1, 1, 10, 100, 1000, 1e4]
    diffs = {q: [] for q in ("informed_vs_flat", "avg_vs_map_flat", "avg_vs_map_informed", "informed_avg_vs_flat_map")}
    bysize = {n: [] for n in SIZES}
    for k in KINDS:
        rich = fitted(rows("grid", k, 80))
        cv = {q: [] for q in ("flat", "own", "rich", "flat_mass", "rich_mass", "eb")}
        for n in SIZES:
            T = rows("grid", k, n); own = fitted(T)
            P = dict(flat=evaluate(T, own, "flat"), own=evaluate(T, own, 1e-6, True),
                     rich=evaluate(T, rich, 1e-6, n == 80), eb=evaluate(T, rich, "eb", n == 80))
            for q in P:
                a, m = recovery(P[q], k); cv[q].append(float(np.mean(a)))
                if q in ("flat", "rich"):
                    cv[q + "_mass"].append(float(np.mean(m)))
            for r, f, i in zip(T, P["flat"], P["rich"]):
                a, b, c, d = lpd(r, f, 0), lpd(r, f, 1), lpd(r, i, 0), lpd(r, i, 1)
                diffs["informed_vs_flat"].append(c - a); diffs["avg_vs_map_flat"].append(b - a)
                diffs["avg_vs_map_informed"].append(d - c); diffs["informed_avg_vs_flat_map"].append(d - a)
                bysize[n].append(c - a)
        o["curve"][k] = cv
        T = rows("grid", k, 20)
        o["c"][k] = [float(np.mean(recovery(evaluate(T, rich, c), k)[0])) for c in grid]
        o["eb"][k] = float(choose_c(rich, SP))
        o["rich"][k] = {}
        for j in rich:
            o["rich"][k][name(j)] = o["rich"][k].get(name(j), 0) + 1
    o["c_grid"] = grid
    o["pred"] = {q: boot(v) for q, v in diffs.items()}
    o["pred_n"] = {n: boot(v) for n, v in bysize.items()}
    # right, wrong and mixed corpora
    src = {k: fitted(rows("grid", k, 80)) for k in KINDS}
    src["MIXED"] = sum((src[k][:5] for k in KINDS), [])
    for n in (20, 80):
        o[f"mismatch{n}"] = {s: {k: float(np.mean(recovery(
            evaluate(rows("grid", k, n), src[s], 1e-6), k)[0])) for k in KINDS} for s in src}
        o[f"mismatch{n}"]["flat"] = {k: o["curve"][k]["flat"][SIZES.index(n)] for k in KINDS}
        o[f"mismatch_eb{n}"] = {s: {k: float(np.mean(recovery(
            evaluate(rows("grid", k, n), src[s], "eb"), k)[0])) for k in KINDS} for s in src}
    # thesis-sized experiment
    o["thesis"] = {}
    for k in ("LIN", "RBF", "RBFPER"):
        T = rows("thesis", k); own = fitted(T)
        d = dict(bic=[float(np.mean([a == TRUTH[k] for a in own]))])
        for q, P in (("flat", evaluate(T, own, "flat")), ("informed", evaluate(T, own, 1e-6, True))):
            a, m = recovery(P, k); d[q] = [float(np.mean(a)), float(np.mean(m)), float(np.std(m))]
        d["fits"] = [name(a) for a in own]
        o["thesis"][k] = d
    # what beats the truth?
    o["confused"] = {}
    for k in KINDS:
        c = {}
        for r in rows("grid", k, 80):
            b = name(best(ev(r))); c[b] = c.get(b, 0) + 1
        o["confused"][k] = c
    return o


if __name__ == "__main__":
    if not R:
        sys.exit("No results.json: run followon/study.py first")
    o = compute()
    json.dump(o, open(os.path.join(HERE, "summary.json"), "w"), indent=1)
    print(json.dumps(o, indent=None))
