# Compositional Transfer Learning in Time Series — Explainer

## What This Project Is

This codebase implements a Bayesian machine learning research pipeline for automatic time series analysis. The core goal: given a 1D time series (e.g. airline passenger counts, CO₂ measurements), automatically discover its underlying statistical structure without requiring the user to specify a model upfront.

The project has two major components, built on top of each other:

1. **ABCD** — Automatic Bayesian Covariance Discovery (a re-implementation of prior work by Duvenaud, Lloyd et al.)
2. **CTL** — Compositional Transfer Learning (the novel MSc contribution)

---

## Background: Gaussian Processes and Compositional Kernels

A Gaussian Process (GP) is a probabilistic model for functions. You specify a *kernel* (covariance function) that encodes your prior beliefs about the structure of the data — how smooth it is, whether it has periodicity, whether it grows linearly, etc.

The key insight behind ABCD is that **many real-world time series can be described as combinations of a small set of base kernels**:

| Symbol | Kernel | What it captures |
|--------|--------|-----------------|
| `RBF` | Radial Basis Function (squared exponential) | Smooth, locally correlated variation |
| `PERIODIC` | Periodic Exponential | Repeating patterns (seasonality) |
| `LIN` | Linear + Bias | Trends (linear growth/decay) |
| `RQ` | Rational Quadratic | Multi-scale smooth variation |

These base kernels can be combined by **addition** (`+`) or **multiplication** (`×`):
- Addition models superimposed independent components (e.g. trend + seasonality)
- Multiplication models amplitude modulation (e.g. growing seasonal oscillation)

The full kernel language is a simple context-free grammar. For example:
- `RBF + PERIODIC` — smooth variation plus a seasonal component
- `(RBF + PERIODIC) × LIN` — a linear trend modulating the sum of smooth and periodic components
- `RBF + PERIODIC × LIN` — smooth variation plus a linearly growing seasonal component

The nested list representation used internally encodes this: `['RBF', 'PERIODIC']` means `RBF + PERIODIC`, and `[['RBF', 'PERIODIC'], 'LIN']` means `(RBF + PERIODIC) × LIN`.

---

## Stage 1 — CTL02: Greedy Kernel Search (ABCD)

**File: `CTL02.py`, `CTLGPy.py`**

This implements a greedy best-first search over the kernel grammar.

**Algorithm:**
1. Start with no kernel (empty model, infinite loss)
2. Try adding or multiplying every base kernel to the current best model
3. For each candidate: fit a GP using GPy's `optimize_restarts`, score it (MLL, BIC, or validation loss)
4. Keep the best one as the new frontier
5. Repeat until improvement falls below a threshold or a depth limit is reached

The result is a tree structure (using `anytree`) where each node is a kernel composition. The path from root to the "best" flagged node records the search trajectory. The final fitted model and its grammar transition counts are saved as a pickle file.

**Scoring modes:**
- `loss` — negative marginal log-likelihood (MLL) on training data; prone to overfitting
- `BIC` — Bayesian Information Criterion; penalises number of parameters
- `validation_loss` — log predictive density on a held-out validation set
- `cross_validation_loss` — k-fold cross-validation of log predictive density; most robust

**`CTLGPy.py`** wraps the GPy library into a `CompositionalGPyModel` class. GPy's `PeriodicExponential`, `RBF`, `Linear`, `RatQuad` etc. map to the kernel symbols above. The `extract_kernel` method recursively builds the GPy kernel object from the nested list representation.

---

## Stage 2 — CTL03C: Building a Grammar Prior (Leave-One-Out)

**Files: `CTL03.py`, `CTL03C.py`**

Once you have ABCD results (search trees) for a *library* of related time series, you can extract a **Probabilistic Context-Free Grammar (PCFG)** that captures which kernel transitions tend to be useful.

**How it works:**

Each search tree contains a `counts` dictionary recording which grammar transitions were used to reach the best model. For example, if the best model was `RBF + PERIODIC`, the counts would record:
- `+RBF` (started with RBF): 1
- `RBF + PERIODIC` (added PERIODIC after RBF): 1  
- `PERIODIC-` (PERIODIC was the terminal): 1

`CTL03C` does **leave-one-out**: for each time series in the library, it builds a grammar from *all other* time series. This gives a series-specific grammar that can serve as an unbiased prior when running the MH search on that series.

The grammar is then normalised so that all outgoing transition probabilities from each node sum to 1, and saved as a pickle file.

`CTL03` (non-LOO version) builds a single grammar from all series, useful for summary/reporting.

---

## Stage 3 — CTL04: Metropolis-Hastings MCMC Search

**File: `CTL04.py`**

This is the CTL algorithm proper. Instead of greedy search, it uses **Metropolis-Hastings MCMC** to explore the kernel structure space. It runs two parallel chains:

- **Informed chain**: uses the PCFG prior (from CTL03C) to guide both proposals and the posterior
- **Uninformed chain**: uses a flat/uniform prior; serves as the baseline comparison

**The MH algorithm per step:**
1. Take the current kernel structure `s`
2. **Step back**: randomly ascend the kernel tree a uniform number of levels
3. **Step forward**: descend according to the proposal policy (PCFG-based or uniform), stopping randomly according to a termination probability
4. **Evaluate**: fit the proposed kernel `s_` using cross-validation loss (calls GPy)
5. **Accept/reject**: compute the MH ratio:

```
log A(s_ | s) = [log posterior(s_) - log posterior(s)]
              + [log Q(s | s_) - log Q(s_ | s)]
```

where `Q` is the proposal probability (derived from the PCFG or uniform grammar) and the posterior is `log prior(s) - CV_loss(s)`.

6. Accept with probability `min(1, A)`. If rejected and `NJNEW=True`, append `s` again to maintain the correct stationary distribution.

Multiple chains run in **parallel using Python's `multiprocessing`** module, one per time series × two (informed/uninformed). Results are saved as pickle files periodically.

A caching mechanism (`Trees/Caches/`) stores already-evaluated kernel losses so repeated evaluations of the same kernel don't require re-fitting.

---

## Analysis — CTL-reader and CTL-modal

**CTL-reader.py**: Reads MH sequence pickles and plots how often a target kernel (e.g. `PERIODIC`) appears in the acceptance sequence over time. Produces comparison plots of informed vs uninformed chains.

**CTL-modal.py**: Reads both the greedy search trees (CTL02 results) and the MH sequences (CTL04 results). Computes and prints:
- The MAP (maximum a posteriori) estimate from each chain
- How often the true ground-truth structure is recovered
- A table comparing informed CTL, uninformed CTL, and the ABCD baseline

**CTL05.py**: Given an MH sequence, extracts the modal kernel and fits it to test data, producing fitted model plots.

**CTL00.py**: A utility for fitting specific named kernels from previous runs (used for the final comparison experiments in the thesis).

---

## Data and Format

**`KernelGen.py`**: Generates synthetic 1D time series either from a known GP prior (for ground truth recovery experiments) or from an analytic function. Also loads `.mat` files (MATLAB format) from the [Lloyd et al. dataset](https://github.com/jamesrobertlloyd/gp-structure-search/tree/master/data).

Data splits: 80% train / 10% validation / 10% test by default.

---

## The Full Research Pipeline

```
[Synthetic/Real Data]
       │
       ▼
  CTL02.py ──── Greedy ABCD search ────► [Tree .pickle files + plots]
       │                                          │
       │                                          ▼
       │                                    CTL03C.py
       │                               Leave-one-out grammar
       │                                          │
       │                                          ▼
       │                                  [Grammar .pickle files]
       │                                          │
       ▼                                          ▼
  CTL04.py ──── MH search (informed + uninformed, parallel) ─► [Sequence .pickle files]
                                                                          │
                              ┌───────────────────────────────────────────┤
                              ▼                                           ▼
                       CTL-reader.py                              CTL-modal.py
                    (convergence plots)                     (MAP recovery tables)
```

---

## Known Limitations and Technical Debt

- **Ancient dependencies**: numpy 1.16.3 (2019), matplotlib 2.2.4, GPy 1.9.8, Python 3.6. Modern equivalents exist.
- **Heavy global state**: module-level variables (`LIM`, `mode`, `thresh`, `LOAD`, `Inputs`) are mutated between imports, making the code fragile and untestable.
- **Duplicated code**: `describe_kernel`, `extract_kernel`, `selectkernel` are implemented three separate times across `CTL01.py`, `CTL02.py`/`CTLGPy.py`, and `CTL04.py`.
- **Fragile grammar parsing**: transition counting relies on substring matching over kernel description strings (e.g. `"RBF + PERIODIC"`), which breaks on ambiguous substrings and is hard to extend.
- **`sys.stdout` hijacking**: log output is redirected by assigning to `sys.stdout`, which is brittle and makes debugging painful.
- **No tests**: there is no test suite of any kind.
- **Pickle-based serialisation**: results depend on class definitions being stable across Python/library versions; pickles break silently if you rename a class.
- **`is` for value comparison**: several places use `is` to compare strings/integers (e.g. `if node.name is 'root'`), which is a Python anti-pattern that works by accident due to string interning.
- **Blocking cross-validation in the MH loop**: each MH step re-fits a GP from scratch (including multiple random restarts), making the chain extremely slow.
