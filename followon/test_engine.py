"""python followon/test_engine.py : checks on the maths the report relies on."""
import os, sys
import numpy as np
from scipy.optimize import approx_fprime
sys.path[:0] = [os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")]
from ctl import engine as E
import analysis as A

SP = E.classes(3); rng = np.random.default_rng(0)
x = np.linspace(-1, 1, 25); y = np.sin(9 * x) + x + .2 * rng.normal(size=25)
for c in SP:                                        # gradients
    g = E.GP(c, x, y); th = np.array([rng.uniform(*b) * .4 for b in g.bounds]); f, G = g.nll(th)
    if f < 1e9:
        assert np.allclose(G, approx_fprime(th, lambda t: g.nll(t)[0], 1e-6), atol=1e-2, rtol=1e-3)
g = E.GP((("RBF",),), x, y); F = g.fit(); b = 0      # leave-one-out by brute force
K = g._K(g.th, x, x)[0] + np.eye(25) * (g._s2(g.th) + 1e-8)
for i in range(25):
    m = np.arange(25) != i; a = np.linalg.solve(K[np.ix_(m, m)], K[m, i]); v = K[i, i] - a @ K[m, i]
    b += -.5 * np.log(2 * np.pi * v) - .5 * (g.y[i] - a @ g.y[m]) ** 2 / v
assert abs(b - F.loo) < 1e-8
cor = [list(SP)[i] for i in (0, 2, 2, 9)]           # fast grammar == reference grammar
for c in (1e-9, 1e-3, 1.0, 1e4, np.inf):
    p, q = E.Grammar(cor, SP, c).logprior(SP), A.Grammar(cor, SP, c).logprior()
    assert all(abs(p[k] - q[k]) < 1e-9 for k in SP) and abs(sum(np.exp(list(p.values()))) - 1) < 1e-12
print("all checks passed")
