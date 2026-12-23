"""Fit every candidate kernel to every synthetic series once and cache the
scores. All transfer experiments are then arithmetic on this cache.
Run:  OPENBLAS_NUM_THREADS=1 python followon/study.py   (~10-15 min, 4 cores)"""
import json, os, sys, time
from multiprocessing import Pool
import numpy as np
from scipy.stats import norm
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from ctl.engine import GP, classes, name

TRUE = dict(LIN=(("LIN",),), RBF=(("RBF",),), PER=(("PER",),),
            RBFPER=(("PER",), ("RBF",)))
SIZES, REPS, NOISE = (10, 20, 40, 80), 20, 0.3


def draw(kind, n, rng, noise):
    x = np.linspace(-1, 1, n)
    d = x[:, None] - x[None]
    def gp(K):
        f = np.linalg.cholesky(K + 1e-8 * np.eye(n)) @ rng.normal(size=n)
        return (f - f.mean()) / f.std()
    f = np.zeros(n)
    if kind == "LIN":
        f = rng.choice([-1, 1]) * rng.uniform(.2, 1) * x + rng.uniform(-.5, .5)
    if "RBF" in kind:
        f = f + gp(np.exp(-.5 * (d / rng.uniform(.2, .8)) ** 2))
    if "PER" in kind:
        f = f + gp(np.exp(-2 * np.sin(np.pi * d / rng.uniform(.25, .7)) ** 2 / rng.uniform(.6, 1.5) ** 2))
    return x, (f - f.mean()) / f.std() + noise * rng.normal(size=n)


def thesis_linear(n, noise, rng):
    x = np.linspace(-1, 1, n)
    return x, rng.uniform(-1, 1) * x + rng.uniform(-.5, .5) + noise * rng.normal(size=n)


def jobs():
    out = []
    for i, k in enumerate(TRUE):
        for n in SIZES:
            for r in range(REPS):
                x, y = draw(k, round(n * 1.2), np.random.default_rng([i, n, r]), NOISE)
                out.append(dict(set="grid", true=k, n=n, r=r, x=x, y=y, ntr=n, noise=True))
                if n == 40:
                    out.append(dict(set="nonoise", true=k, n=n, r=r, x=x, y=y, ntr=n, noise=False))
    # thesis-sized sets (2.4.1): sizes and counts as in the thesis
    for r in range(11):
        n, s = (240, .03) if r < 7 else (24, .2)
        x, y = thesis_linear(n, s, np.random.default_rng([90, r]))
        out.append(dict(set="thesis", true="LIN", n=n, r=r, x=x, y=y, ntr=n * 5 // 6, noise=True))
    for r in range(8):
        for k, n in (("RBF", 50), ("RBFPER", 300)):
            x, y = draw(k, n, np.random.default_rng([91, n, r]), .1)
            out.append(dict(set="thesis", true=k, n=n, r=r, x=x, y=y, ntr=n * 5 // 6, noise=True))
    return sorted(out, key=lambda j: -j["ntr"])


SPACE = list(classes(3))


def run(j):
    x, y, m = j["x"], j["y"], j["ntr"]
    fits = {}
    for k in SPACE:
        g = GP(k, x[:m], y[:m], noise=j["noise"])
        f = g.fit(restarts=3)
        mu, v = g.predict(x[m:])
        fits[name(k)] = dict(bic=f.bic, loo=f.loo, logml=f.logml,
                             lpd=norm.logpdf(y[m:], mu, np.sqrt(v)).round(4).tolist())
    return {**{k: j[k] for k in ("set", "true", "n", "r", "ntr")},
            "x": x.round(5).tolist(), "y": y.round(5).tolist(), "fits": fits}


if __name__ == "__main__":
    J, t, res = jobs(), time.time(), []
    with Pool() as p:
        for i, r in enumerate(p.imap_unordered(run, J)):
            res.append(r)
            if i % 20 == 0:
                print(i, len(J), round(time.time() - t), flush=True)
    res.sort(key=lambda r: (r["set"], r["true"], r["n"], r["r"]))
    json.dump(res, open(os.path.join(os.path.dirname(__file__), "results.json"), "w"))
    print("done", round(time.time() - t))
