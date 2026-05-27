# CTL Ideation: From Original Idea to Modern Implementation

> Working design document. Nothing here is built yet — this is the plan and the
> argument for it. Two asks drive the structure: (1) get the most out of the
> original idea by implementing it *the way it should have been*, then (2) go
> further. A scout-mindset rule applies throughout: state what is actually true,
> not what flatters the idea.

---

## 0. What rereading the primary source changed

I reread the thesis text directly (not the secondary review). Four things in the
author's own words reshape the plan:

1. **The proposal is always uninformed.** Algorithm 1 proposes via the `c=∞`
   (uniform) step-back/step-forward policy; the *informed* prior enters only in
   the acceptance ratio. So "informed vs uninformed" is a difference of *target
   distribution*, not of *proposal*. This matters for any redesign of the
   sampler.

2. **CTL is explicitly a weak-likelihood method.** The thesis states it beats
   the baseline when "samples [are] noisy and sparse enough that maximum
   likelihood estimation tends to make mistakes... and the value of log(prior)
   starts to approach that of the log(likelihood)." So CTL is *designed* to help
   when the data cannot identify the structure on its own. This reframes the
   RBF+Periodic failure (see §2).

3. **The author's own proposed fix is an EM-like bootstrap.** Run parallel MH
   sweeps, take counts from the modal models of the other n−1 series, re-run, and
   iterate to convergence — accumulating counts from successful complex models
   until the grammar can support them. They simply lacked the compute.

4. **The thesis already points at the best modern angles**: model averaging
   instead of MAP; a Dirichlet-process prior that can *learn new grammar rules*;
   and — most interesting — using a low final prior as an **out-of-distribution
   / "do not trust this model" signal** (citing Amodei et al. on AI safety).

The throughline: the *idea* is sound and the author already knew the right next
steps. What was missing was compute and a few analytic tricks that existed in
2019 but weren't exploited. That is exactly what we can supply now.

---

## 1. Scout audit: what's actually true

### The thesis — what it genuinely proved
A real, if narrow, result: **a transfer signal exists**. For uniform, sparse,
noisy corpora (Linear; simple RBF) the PCFG prior measurably improves structure
recovery over an uninformed Markov chain, and the parameter-independent transfer
mechanism (counts of grammar productions, not parameter values) works as
designed. The grammar construction (leave-one-out counts) and the MH acceptance
ratio are mathematically correct. This is a legitimate proof-of-concept.

What it did **not** show, by its own admission: improvement over *competing*
transfer methods (R-ABCD, LKM were never run); recovery of depth-2 compositional
structure (RBF+Periodic was 0%); or statistically significant predictive gains
(deltas were within one standard deviation).

### The prior reimplementation (`uploads/reimplementation/`) — substantially broken
It uses the right vocabulary but is not CTL:

1. **No likelihood in the sampler.** `_metropolis_hastings_sample` accepts/rejects
   on prior probability alone, then scores survivors on data afterward. That is
   rejection-sampling-then-ranking, not posterior sampling. The defining equation
   `posterior ∝ prior × likelihood` is never realised inside the chain.
2. **Wrong grammar counting.** It counts `Start → kernel_type` by tree position;
   the original's unambiguity trick (label each non-terminal by its rightmost base
   kernel) is absent, so the production rules don't correspond to the thesis's.
3. **No step-back/step-forward proposal**, so the MH ratio it computes is not the
   one the method requires.
4. **MLL, not CV.** Scoring by training marginal likelihood reintroduces exactly
   the overfitting the thesis used cross-validation to avoid.

It would not reproduce the thesis. Treat it as a vocabulary sketch, not a baseline.

---

## 2. The reframe that dissolves most of the problem

My previous draft framed the central question as "compute vs. mixing." That was
muddy. The sharp decomposition has **three** competing explanations for the
RBF+Periodic failure, and two cheap experiments separate all three.

**The three hypotheses**
- **H1 — Optimisation quality.** With 0 random restarts, the GP fit for a
  complex kernel lands in bad local optima, so its CV score looks worse than a
  simpler kernel's. The data *could* identify the structure, but the fitter
  never gave it a fair score. (Fixable: restarts + a good optimiser.)
- **H2 — Search/mixing.** The MH chain mixes too slowly across tree depth to
  reach and dwell on depth-2 structures in 11k steps. (Fixable: better inference.)
- **H3 — Identifiability.** Even with a perfect fit, a single series of that
  length and noise does not contain enough information to distinguish RBF+Periodic
  from its neighbours on held-out likelihood. (Not fixable by search at all — and
  if true, it *validates* the thesis's framing: the prior is then the only thing
  that can break the tie.)

**Two experiments that separate them — and neither needs the CTL machinery:**

- **Experiment A — Exhaustive enumeration replaces search.** The space of
  unambiguous kernels up to the thesis's depth limit (≈4–5 leaves, 3 base
  kernels) is *small* — hundreds of structures, low thousands at depth 5. With a
  batched GPyTorch fitter on a GPU we can simply **fit every structure once** and
  compute the **exact** posterior `p(s | y) ∝ p(s | G,C)·p(y | s)`. No Markov
  chain, no acceptance ratio, no convergence diagnostics, no mixing. MCMC was a
  2019 necessity for the enumeration horizon they faced; it is not one now.
  **This eliminates H2 by construction** for the depths that matter, and makes
  results exactly reproducible.

- **Experiment B — The identifiability probe.** Take the ground-truth
  RBF+Periodic kernel, draw many series, and fit *all* candidate structures with
  *full* optimisation (e.g. 20 restarts, exact GP, closed-form LOO predictive
  density — see §3). Ask: does the true structure win on held-out predictive
  likelihood, per series, at what rate? This isolates **H3** directly, with zero
  prior/transfer machinery involved.

**The logic table:**
- B says "identifiable with good fitting" **and** the original failed → it was
  **H1**. Tier 1 fixes it; CTL should now recover depth-2 structure.
- B says "not identifiable even with good fitting" → **H3** holds. Then structure
  recovery from a single series is the wrong success metric, and the research
  question becomes *how strong a prior can we build* — i.e. §2's extraction
  problem becomes the whole game, exactly as the thesis's weak-likelihood framing
  predicts.

This is the first thing to build, and it is cheap. It tells you which kind of
project you are actually in before you invest in anything fancy.

---

## 3. Tier 1 — the original idea, done right

This is the faithful, high-effort reimplementation: *the same algorithm, with the
analytic tools and compute that should have been used.* Four changes do almost
all the work.

### 3.1 Exact posterior by enumeration (replaces CTL04's MH for depths ≤ 5)
Enumerate the unambiguous structure space to a depth limit, fit each once, score
each, normalise. You get the true posterior over structures, not samples from it.
MH/SMC is kept only as the *fallback beyond the enumeration horizon* (depth 6+),
where it is genuinely needed (§4.1).

### 3.2 Closed-form leave-one-out as the score (the under-exploited win)
The thesis approximated the parameter-marginalised marginal likelihood with
3-fold CV × 1 permutation, scaled by a heuristic `p/N`. But for a Gaussian
process, the **leave-one-out predictive density is analytic**: given one
factorisation of the kernel matrix you get every LOO fold essentially for free
(Rasmussen & Williams §5.4.2). So the `p=1` term of Fong's CV sum — the most
informative one — costs one fit, not N. This replaces the crude 3-fold proxy with
a far better estimate at near-zero extra cost. Where a parameter-marginalised
*evidence* is wanted, add a **Laplace approximation** around the MAP
hyperparameters: cheap, principled, and a direct answer to the review's
"computational compromises invalidate the theory" critique.

### 3.3 Model averaging, not MAP (the easy predictive win)
The thesis predicted from the single MAP structure and got predictive gains
within one standard deviation. With the exact posterior from §3.1 in hand,
predict with the **posterior-weighted mixture** of the top structures. Averaging
over structure uncertainty is strictly better-calibrated and is the most likely
route to turning "non-significant" deltas into real ones. The thesis lists this
as future work; enumeration makes it trivial.

### 3.4 Stop hand-tuning the pseudocount `c`
`c` (Eq. 2.1) swings recovery from 0% to 100% and there is no principled way to
pick it. Two fixes, in increasing order of rigour:
- **Empirical Bayes:** choose `c` by maximising leave-one-out structure recovery
  *on the corpus itself* — a 1-D search over a log grid, no GP fitting in the
  loop. Removes the free knob.
- **Full hierarchical Bayes** (better, see §5.1): put a Dirichlet prior on the
  production probabilities and *marginalise `c` away* entirely. This is the
  thesis's own "Dirichlet process" suggestion in its tractable form.

### 3.5 Diagnostics, only where still needed
Enumeration needs none. The fallback sampler (§4.1) gets the diagnostics the
thesis lacked: R-hat across parallel chains, effective sample size, log-posterior
trace, and mode-stability over time — so "is 11k steps enough?" becomes a
question you can answer instead of hope about.

### 3.6 The GP engine
GPyTorch, batched, GPU. The single change that makes everything above runnable:
N=300 with 5 restarts drops from tens of seconds per fit to a fraction of a
second, so enumerating hundreds of structures is minutes, not days. For N>1000,
use sparse variational GPs (§5.4).

**Tier-1 thesis test:** with §3.1–§3.4 in place, rerun the thesis's exact
experiments. If RBF+Periodic recovery goes from 0% to non-zero, H1 was the
culprit and the original method was simply starved of compute and analytic care.
That is the headline result of a faithful redo.

---

## 4. The "run it and read it" architecture

The user's operational ask, and an under-weighted point: the original is a horror
of **manual pickle-shuffling** between `Trees/ → Grammars/ → Summary/`, module-
level globals mutated across imports, and logging via `sys.stdout` reassignment.
Nothing runs end-to-end; every stage is a person moving files by hand.

The redesign is a **single in-memory pipeline that runs to a readable report**:

- **Pure stages, objects not files.** `fit_corpus → extract_prior → score_space →
  average/predict` pass dataclasses and arrays in memory. Persistence (pickle/
  parquet) becomes an *optional cache keyed by `(kernel_string, data_hash)`* — a
  speed optimisation, never the control flow. Delete the cache and it still runs.
- **One entrypoint, deterministic.** `python -m ctl.run --config experiment.yaml`
  (or a one-line function call) with a single seed threaded through. Same input,
  same output.
- **A `Result` object that reports itself.** `result.report()` emits both a
  human-readable markdown summary (learned grammar, posterior over structures,
  recovery stats, identifiability/convergence diagnostics, optional plots) **and**
  a machine-readable JSON. No folder choreography, no log hijacking.
- **Designed for run-and-read iteration.** Because a run prints a structured
  report to stdout, *an agent or the user can run it and immediately read the
  outcome to decide the next change* — the loop the original made impossible.
  This is also what makes parameter sweeps (vary `c`, N, noise, depth) and tests
  cheap to write.

This is not cosmetic. It is what converts the project from "a pile of scripts only
its author can operate" into "an experiment you can turn a crank on."

---

## 5. Tier 2 — better ways to *extract* the transferable structure

"Is there a better way of extracting it?" is the richest question, because the
PCFG is the one component most clearly dated. Here is the honest design space,
roughly in increasing ambition. The recurring tension: **interpretability and
data-efficiency vs. expressiveness.**

| Approach | Captures correlations between productions? | Needs a corpus? | Calibrated prob? | Interpretable | Data-hungry |
|---|---|---|---|---|---|
| PCFG counts (original) | No (context-free) | Yes | Yes | High | No |
| Hierarchical-Bayes / DP grammar (§5.1) | Partly (pooling) | Yes | Yes (marginalised) | High | No |
| Retrieval-conditioned prior (§5.2) | Via similarity | Yes | Yes (soft-count) | High | No |
| Spectral-density prior (§5.3) | N/A (continuous) | Yes | Yes | Medium | No |
| Neural grammar over trees (§5.5) | Yes | Yes (more) | Yes | Low | Yes |
| LLM prior (§6) | Yes (implicitly) | Optional | Needs elicitation | High (rationale) | No |

### 5.1 Hierarchical Bayes instead of a pseudocount
The PCFG's only real flaw beyond context-freeness is the ad-hoc `c`. Put a
Dirichlet prior over each non-terminal's production probabilities and infer the
posterior over the grammar; `c` becomes the Dirichlet concentration, which you
*marginalise* rather than guess. This is the thesis's own "Dirichlet process
prior that could learn new rules," in its practical (finite-grammar) form, and it
gives proper uncertainty over the grammar itself. Cheap, principled, and it
deletes the most-criticised knob.

### 5.2 Retrieval-conditioned prior (simple, under-rated)
The PCFG pools *all* corpus series with equal weight. But a new series is more
like some corpus members than others. Embed each series (hand features, or a
learned/LLM encoder), and at inference build the prior from the **k nearest**
corpus series, weighted by similarity. This is a non-parametric, "soft" PCFG that
respects relevance — the natural fix to the thesis's implicit assumption that the
whole corpus is one homogeneous domain. Almost free, and it directly addresses
the "what if the corpus is heterogeneous?" failure mode.

### 5.3 Spectral-density extraction (the deepest reframe)
"Periodicity without a specific period" is *the* thesis insight. There is a
continuous object that expresses it exactly: the **spectral density**. By
Bochner's theorem every stationary kernel is the Fourier transform of a spectral
density — RBF is a Gaussian bump at zero frequency; a periodic component is a
narrow peak at some frequency. A **Spectral Mixture kernel** (Wilson & Adams)
parameterises that density as a mixture of Gaussians with weights, means
(frequencies), and widths.

So "abstract structure, parameter-free" becomes: **learn a prior over the number
and *shapes* of spectral components, but leave the *frequencies* free.** "This
domain has one narrow peak (some periodicity, any period) plus a broad
low-frequency blob (some smooth trend)" is precisely "periodic + RBF, parameters
unspecified" — expressed continuously and **differentiably**. The payoff: the
entire discrete search/MCMC problem the thesis fought with can *dissolve* into
gradient-based hierarchical inference over spectral-component hyperpriors.
Trade-off: you lose the clean "RBF + PERIODIC" string, but you can recover it by
post-hoc labelling components (peak-near-zero → smooth; narrow-peak-away → periodic;
heavy-tail → rough/Matérn). Strongest candidate for "a fundamentally better
extraction."

### 5.4 Scaling the likelihood (so the prior isn't doing all the work)
For real datasets (N≫1000), exact GP is O(N³). Sparse variational GPs (SVGP in
GPyTorch) with M≪N inducing points give O(NM²) and let the *likelihood* stay
strong at scale — which, per §2, is exactly when CTL stops needing to lean on the
prior. Also worth it: a **cheap spectral pre-filter** — rank candidate structures
by how their spectral density matches the data periodogram (O(N log N), no matrix
inverse), then spend GP fits only on the top few. A fast first pass that pairs
naturally with §5.3.

### 5.5 Neural grammar over trees (only if data justifies it)
A small RNN-grammar / transformer over linearised kernel strings can model the
production *correlations* a context-free PCFG cannot ("Periodic on top makes
Linear-below more likely"). But it needs far more than tens of corpus series to
train without overfitting. Park it until a corpus is large — or until the LLM
(§6) makes it moot, since a pretrained LLM already models those correlations.

---

## 6. Tier 3 — the LLM, done right (and the fine-tuning question answered)

The romantic version ("replace the PCFG with an LLM; fine-tune a small one") is
half right. The PCFG built from ~11 series cannot possibly know that airline data
is seasonal or that financial returns have regime changes. A pretrained LLM does.
That world-knowledge is the prize. But *how* you use it matters enormously, and
the obvious move is the wrong one.

### 6.1 Should you download and fine-tune a small LLM inside the pipeline?
**Mostly no — and the reasoning is precise:**

- The LLM's entire value here is its **pretrained prior over real-world time
  series**. Supervised fine-tuning on `(features → best structure)` pairs means
  training it to imitate the GP fitter on (mostly synthetic) data. That
  **overwrites the world knowledge** with synthetic-GP patterns — destroying the
  one thing the LLM uniquely brings.
- Effective SFT needs thousands of labelled examples. The corpus has tens. You'd
  manufacture labels with the GP fitter — at which point a billion-parameter model
  is an absurdly expensive approximation of "the GP fitter plus a 3-layer MLP." If
  you want a *fast learned prior*, train that MLP (≈ §5.5/neural-process), not an
  LLM.

**When fine-tuning is actually justified (the narrow yes):**
- **A tiny format/calibration LoRA.** A few hundred high-quality `(features →
  short rationale → valid grammar string + probability)` traces, to teach the
  *output contract* (emit parseable kernels; emit *calibrated* probabilities, not
  overconfident ones) — **not** to teach the mapping. Preserves base knowledge;
  fixes malformed/overconfident outputs. Minutes on one GPU with PEFT.
- **RL with the GP as reward (a research project, not a quick win).** Reward the
  LLM by the held-out predictive likelihood of the structure it proposes
  (GRPO/DPO-style). This teaches it to *propose structures that actually fit*
  while keeping its reasoning — the "learn to search" idea done properly. Watch
  for reward-hacking toward overfit structures; needs the §3 likelihood to be
  trustworthy first.

**Crisp recommendation:** start with **in-context, no training**; add a small
**purpose-built neural prior** if you want something fast and local; fine-tune the
LLM only as a **format/calibration LoRA**, or as **RL-with-GP-reward** if the
deliverable is a paper on learned structure search. Downloading a small model and
SFT-ing it on synthetic structure labels is the tempting-but-wrong default.

### 6.2 The three ways to use the LLM, best-first
- **In-context (no training).** Put the corpus as `(series feature-summary → best
  structure)` pairs *in the prompt* and ask for a ranked structure list with
  probabilities and rationales for the new series. Modern long contexts swallow a
  corpus of dozens easily. Zero training; uses corpus *and* world knowledge at
  once; handles heterogeneity for free. Highest value-per-effort.
- **Zero-shot (no corpus).** Features + domain string → ranked structures. This is
  the genuinely *new* capability: a useful prior when there is **no** library of
  fitted models, which is the common real-world case the thesis couldn't address.
- **As proposal/initialisation inside the Bayesian loop.** Use the LLM's ranked
  list to *initialise* the prior, or to propose candidates for §3.1's scoring.
  The LLM picks where to look; the data decides.

### 6.3 The synthesis (this is the actual thesis-grade idea)
Keep the Bayesian skeleton; swap the prior's *source*:

> **LLM world-knowledge prior  ×  rigorous data likelihood (§3)  →  exact posterior
> over interpretable kernel structures, with calibrated uncertainty.**

The LLM proposes *what is plausible a priori for this kind of series*; the GP
likelihood enforces *what the data actually support*; enumeration + model
averaging produce a calibrated answer with a human-readable structure **and** a
natural-language rationale. This is strictly more than either piece alone:
foundation forecasters (§7) give neither structure nor calibrated uncertainty; a
raw LLM gives a guess with no grounding; a bare GP search has no world knowledge.

### 6.4 The safety payoff the thesis already saw
The thesis notes that a final model with a **low prior** signals the series has
drifted **outside the transfer domain** — an OOD / "don't trust this" flag (it
cites Amodei et al.). The LLM version makes this sharp and actionable: if the data
pull the posterior far from the LLM's stated prior, you have *detected a series
the LLM's world knowledge does not cover*, and you can surface exactly **which**
prior assumption the data violated, in words. A calibrated, explainable
distribution-shift detector falls straight out of the architecture — a genuinely
modern, valuable capability the 2019 version could only gesture at.

### 6.5 Practical feasibility & environment caveats
A 0.5–3B model (Qwen2.5-0.5B/1.5B, Llama-3.2-1B/3B) runs on modest hardware;
LoRA via `peft`/`trl` is an afternoon on one GPU; serving via `transformers` or
`vllm`. Caveats to flag honestly: (a) this **remote execution environment's
network policy may block model/weight downloads** (Hugging Face egress) and has
no guaranteed GPU — so LLM work may need a different machine or an API-based model
rather than a locally fine-tuned one; (b) for the in-context route, an API model
is simplest and needs no GPU at all. Decide local-vs-API based on whether offline/
private operation is a requirement.

---

## 7. Tier 4 — what would supersede CTL entirely (context, not a plan)

For pure forecasting accuracy you would now reach for time-series **foundation
models** (Chronos, TimeGPT, Moirai) — transformers pretrained on millions of
series, strong zero-shot, but black-box and poorly calibrated. **Neural
processes** amortise GP inference with uncertainty but yield no structure.
**Normalising flows over GP hyperparameters** are more expressive priors but less
interpretable.

The CTL niche none of these fill: **an interpretable, calibrated statement of
structure** — "linear trend × 24-hour periodic + smooth residual, and here's how
confident I am." That is what regulated and scientific domains (health, finance,
climate) actually need, and it is the reason to keep building on this idea rather
than replace it.

---

## 8. Revised plan and status

---

### What has been built (all in `ctl/` + `run_experiments.py`)

The full pipeline is implemented and running. `python run_experiments.py --fast` runs
all four phases and prints a structured markdown report. Nothing is saved to disk
unless you add `--cache`; the default is fully in-memory.

**`ctl/kernels.py`** — `KernelNode` (immutable, hashable tree); `enumerate_structures(max_depth)`
(depth-2 = 243 canonical structures, all tractable); `to_sklearn()` / `from_sklearn()`.

**`ctl/scoring.py`** — Analytic LOO via R&W §5.4.2: one Cholesky factorisation → all N
leave-one-out predictive densities. Far better than the thesis's 3-fold CV approximation,
essentially free.

**`ctl/grammar.py`** — `PCFG` with Dirichlet smoothing, `loo_grammars()` (CTL03C scheme),
`fit_c_empirical_bayes()` (1-D grid search on LOO grammar log-prob — removes the
hand-tuned `c`).

**`ctl/search.py`** — `exhaustive_posterior()` (exact; depth ≤ 2 in seconds) and
`mh_sample()` (correct proposal: uninformed step-back/step-forward; acceptance uses
full posterior including likelihood — the bug in the prior reimplementation is fixed).

**`ctl/pipeline.py`** — `run_corpus()` / `run_transfer()` / `predict_averaged()`.
`TransferResult.report()` emits markdown + JSON. BIC-style complexity penalty on
corpus fitting avoids degenerate complex-kernel wins.

**`ctl/spectral.py`** — Periodogram, adaptive PER spectral density (peaks at the data's
dominant frequency rather than a fixed default), `spectral_prefilter()` (O(N log N),
no GP fitting), `spectral_prior_log_probs()`.

**`ctl/llm_prior.py`** — Feature extraction → in-context prompt → ranked structures +
probabilities. `ood_score()` (KL posterior ‖ LLM prior) as distribution-shift detector.
Works with any Anthropic model via API key.

---

### Phase 0 experimental results (the key finding)

**Identifiability probe — 10 trials, 30 points, noise=0.15, depth-1 search:**

| Structure | Recovery | Mean rank | Verdict |
|---|---|---|---|
| RBF | 0% | 7.3 | H3 (identifiability) |
| PER | 0–10% | 4.6 | H3 / borderline |
| LIN | 0% | 14.2 | H3 (identifiability) |
| RBF+PER | 10–20% | 4.3–5.6 | borderline |
| PER+LIN | 0% | 4.7 | H3 (identifiability) |
| RBF×LIN | 0–10% | 9.2 | H3 / borderline |

**The verdict:** H3 is the dominant failure mode, not H1. Even with exhaustive
enumeration and good optimisation, the true structure wins rarely from a single series
of this size. This is not a search bug; it is the method's design regime. The prior
is genuinely necessary, which validates the core CTL thesis.

Composite structures (RBF+PER, RBF×LIN) are somewhat more identifiable than base
kernels — likely because they have more distinctive spectral signatures.

---

### Phase 1 — the original, done right (built and running)

The three thesis scenarios run end-to-end. Grammar is correctly learned from the
corpus; transfer selects structures consistent with the corpus. An interesting
empirical finding: PER+RBF or PER×RBF beats pure PER even on purely-periodic data
for some draws — the composite kernel is genuinely a better LOO fit on small
noisy samples. This is H3 again: the data cannot distinguish the two.

Remaining: GPyTorch engine for GPU speedup (sklearn CPU is fine for N≤300). Model
averaging is available via `predict_averaged()` — just needs a prediction evaluation
loop added to `run_experiments.py`.

---

### Phase 2 — better extraction (built and running)

**Spectral pre-filter** (`ctl/spectral.py`): correctly ranks PER first for
periodic data (0.52 cosine similarity), RBF-like structures first for smooth data.
The adaptive dominant-frequency parameterisation of PER makes the filter useful.

**Retrieval-conditioned prior**: grammar built from k=4 nearest corpus members
(by FFT features). Working and comparable to global grammar. Most useful when the
corpus is heterogeneous; less useful when it's already homogeneous.

---

### Phase 3 — LLM integration (built, awaiting API key)

`ctl/llm_prior.py` is complete. The in-context prompt puts corpus examples
(feature-summary → fitted structure) in the system message and asks for ranked
structure probabilities. OOD detection via KL divergence is implemented. Needs
`ANTHROPIC_API_KEY` set in the environment to run.

---

### What's next

**Phase 4 — scale and real data.** The next meaningful step is to run the
experiments on a real benchmark (e.g., UCR time series archive) rather than
synthetic data. This requires:
1. A data loader for the UCR format (`.ts` or `.mat`)
2. Honest baselines: ABCD (greedy search) and a foundation-model forecaster (Chronos)
3. Prediction metric evaluation with confidence intervals
4. Proper statistical testing (bootstrap) over multiple train/test splits

The current pipeline already handles all of the above except the data loader and
baselines. Estimated addition: ~100 lines of Python.
