# CTL Ideation: From Original Idea to Modern Implementation

## Scout Mindset: What's Actually True Here

Before ideating, let's be honest about what the existing materials show.

### The original thesis — what it actually proved

The thesis demonstrated one non-trivial thing: **a Bayesian transfer learning signal exists for simple kernel structures (Linear, RBF) in small, noisy time series, and the PCFG prior can capture it**. The RBF+Periodic failure isn't just a computational problem — it reveals a deeper issue with the MH chain's ability to explore depth-2 trees when the landscape is rough and each evaluation is expensive. That's a real finding, not just a limitation.

The key genuine contribution: the grammar construction (CTL03C's leave-one-out approach) and the MH acceptance ratio formulation are both mathematically sound. The idea is right.

### The reimplementation (covariance_tree_learner.py) — honest critique

This is substantially broken. It's not an implementation of CTL; it's a sketch that uses the right words.

**Specific problems:**
1. **The MH sampler doesn't use data likelihood**. `_metropolis_hastings_sample` computes acceptance ratios from prior probability only. The whole point is `posterior ∝ prior × likelihood`. The reimplementation separates these — it runs MH on the prior, then evaluates winners on data. That's not MH with a learned prior; it's just rejection sampling followed by scoring.

2. **The grammar parsing is wrong**. `parse_sklearn_kernel` builds a tree but the counting (`'Start' → kernel_type`) doesn't match the original grammar. The original encodes transitions based on the rightmost base kernel (X_B notation) to ensure unambiguity. The reimplementation counts structural positions that don't correspond to actual production rules.

3. **The step-back/step-forward procedure is absent**. The proposal distribution is just "pick from corpus 70% of time, random base kernel 30%". This has nothing to do with the actual CTL proposal mechanism, which is carefully constructed so the MH ratio is tractable.

4. **No cross-validation**. Using MLL for model selection causes overfitting. The original uses CV loss for good reason — it's the only tractable approximation to the true marginal likelihood that penalises complexity.

The reimplementation would not reproduce the thesis results. It's a demo that looks like the algorithm but isn't.

---

## Tier 1: Getting the Most From the Original Idea

The question: if we simply reimplement CTL correctly with modern tools, how much do we gain?

### What "correctly" means

The algorithm as specified in the thesis is:

```
For each MH step:
  1. s_back = step_back(s_current)           # ascend tree uniformly at random
  2. s' = step_forward(grammar, s_back)       # descend using PCFG or uniform policy
  3. Fit GP to s' using k-fold CV             # THE BOTTLENECK
  4. compute log_posterior(s') = log_prior(s', grammar) - CV_loss(s')
  5. A = log_posterior(s') - log_posterior(s)
         + log_Q(s | s') - log_Q(s' | s)      # proposal correction
  6. Accept s' with prob min(1, exp(A))
```

Everything above step 3 is fast. Step 3 is O(N³) per CV fold per restart. In 2019, N=50-300, 3-fold CV, 0 restarts: each step took ~10-30 seconds. At 11k steps, that's 30-90 hours of compute — and it was clearly not actually running that long, so the 0-restart approximation was load-bearing.

### The GPyTorch fix

With GPyTorch on GPU:
- N=300, 5-fold CV, 5 restarts: ~0.2 seconds per step
- N=1000, 5-fold CV, 5 restarts: ~1 second per step
- 50k steps for N=300: ~2.8 hours

This is the **single most important change**. It makes the algorithm that was described in the thesis actually runnable as described.

### The architecture that should exist

```
ctl/
├── kernels/
│   ├── base.py          # KernelNode class, kernel string repr
│   ├── grammar.py       # PCFG: counts, normalise, log_prior
│   ├── transitions.py   # generate_transitions() — the fragile bit, rewrite properly
│   └── builder.py       # kernel_list → GPyTorch kernel object
├── search/
│   ├── greedy.py        # CTL02 replacement — proper greedy search
│   ├── mh.py            # CTL04 replacement — MH with correct proposal
│   └── cache.py         # persistent cache: kernel_str → CV_loss
├── fitting/
│   ├── gpytorch_model.py  # compositional GP in GPyTorch
│   └── cv.py              # k-fold CV loss, LOO approx
├── analysis/
│   ├── convergence.py   # R-hat, ESS, trace plots
│   └── recovery.py      # structure recovery statistics
└── pipeline.py          # end-to-end: learn grammar → MH search
```

### Critical fixes from the original

**1. Grammar transition counting — rewrite from scratch**

The original `update_at_end` / `generate_transitions` uses substring matching on kernel strings (e.g. scanning for `"RBF + PERIODIC"` as a substring). This is fragile and wrong for complex kernels — it double-counts substring matches.

A tree-based approach: represent each kernel as an expression tree, then walk the tree to emit production rules. This is 30 lines of clean recursive code.

**2. The PCFG ambiguity problem — the thesis solution was right**

The original restricts to "unary trees" (sum of products form only) to make the grammar unambiguous. This is mathematically correct but reduces expressiveness. The fix is to label each non-terminal with the rightmost base kernel it contains (the X_B labeling from the thesis), which makes the grammar unambiguous without restricting structure.

**3. Pseudocount selection**

The c parameter (added to every grammar count to prevent zero probabilities) dominates performance:
- c too small → grammar too peaked, rejects anything not in corpus
- c too large → grammar is flat, no transfer

The correct approach: set c via empirical Bayes — find the c that maximises hold-out structure recovery on the corpus itself. This is fast (just grid search over a log-scale range, no GP fitting needed).

**4. Convergence diagnostics**

The thesis shows time-averaged acceptance rates but nothing else. For the reimplemented version, add:
- Gelman-Rubin R-hat across multiple parallel chains
- Effective sample size (ESS) — how many independent samples you're actually getting
- Trace plots of log-posterior over time
- Mode stability: how quickly does the empirical mode of the chain stabilise

Without these, you can't tell if your 11k steps are enough or if you need 100k.

**5. The RBF+Periodic failure — is it fixable with better compute?**

The hypothesis is: the depth-2 problem failed because (a) 0 restarts meant poor CV loss estimates, and (b) the MH chain had too slow mixing across depth levels. With GPyTorch and 5-10 restarts, hypothesis (a) is fixed. For (b), a simple improvement is **simulated tempering**: run chains at different temperatures and swap states between them. This is standard for multi-modal posteriors and should help with the depth-2 case.

### Expected gain from Tier 1 alone

If the hypothesis is right (computational constraints caused the RBF+Periodic failure), then with:
- GPyTorch on GPU
- 5-fold CV, 5 restarts
- 50k MH steps
- Proper pseudocount selection

...the original thesis's experiments should now show non-zero recovery on RBF+Periodic. That's the test. If it still fails at depth 2, the problem is algorithmic (not computational), which is more interesting.

---

## Tier 2: Algorithmic Improvements to the Core Method

Assuming Tier 1 gives us a working baseline, what are the best algorithmic improvements?

### 2a. Better MCMC: Sequential Monte Carlo over structure space

MH has one chain that does a random walk. A much better approach for discrete-structured spaces is **Sequential Monte Carlo (SMC)**:

- Maintain a population of kernel structures (particles), each with a weight
- At each step: resample particles by weight, mutate each particle (like MH proposal), reweight by likelihood ratio
- Particles that fit the data well survive; others die off
- Natural parallelism: each particle is independent

This has several advantages over MH:
1. Doesn't get stuck in local modes (population maintains diversity)
2. Naturally provides uncertainty estimates (the particle cloud IS the posterior)
3. The PCFG prior weights can be incorporated as the initial particle distribution
4. Can detect multi-modal posteriors (multiple kernel structures that fit equally well)

For tree-structured spaces, there's a natural SMC variant where particles are partial trees that grow over time (Sequential Tree-Building). This would be the most technically novel improvement.

### 2b. Better GP: Sparse inducing points + GPU

For N > 1000, exact GP is O(N³). Use sparse GPs (Stochastic Variational GP in GPyTorch):
- Select M << N inducing points (e.g., M=100)
- Approximate posterior: O(NM²) per fit
- Enables scaling to N=10,000+ without approximation error blowing up

This matters for real datasets (airline data has N=144, Mauna Loa has N=500+, real applications might have N=50,000).

### 2c. Amortised CV loss

The bottleneck is: each MH step requires fitting a GP from scratch with k-fold CV. This is wasteful — many kernel structures are similar.

**Key insight**: Train a neural network to predict the CV loss of a kernel on a time series, given:
- A feature vector of the time series (FFT coefficients, lag-autocorrelations, trend estimates)
- An encoding of the kernel structure (can be a fixed vector: one-hot over grammar rules)

This is a **surrogate model** for the GP CV loss. It won't be perfect, but it can quickly rank candidates. Use it as:
1. Run surrogate for all candidates (fast, O(1) per candidate)
2. Run actual GP only on the top-K (K=5) candidates
3. Accept/reject based on real CV loss

This gives approximately K-fold speedup in the MH loop. Training the surrogate requires a dataset of (time-series-features, kernel-structure, CV-loss) triples, which can be collected as a byproduct of running the search.

### 2d. Richer grammar: Beyond RBF + PERIODIC + LIN

The thesis uses three base kernels. The grammar could be extended with:

- **Rational Quadratic (RQ)**: already in the original codebase but not used in the main grammar
- **Matérn family**: Matérn-1/2 (rough), Matérn-3/2 (medium), Matérn-5/2 (smooth) — captures different smoothness levels RBF can't express
- **Change point (CP)**: a kernel that is a weighted sum of two kernels, where the weights smoothly switch at a learned changepoint. Captures regime changes. Hard to implement but important for real-world time series.
- **Deep kernel learning (DKL)**: wraps a GP kernel around a neural network feature extractor. Allows kernels to be non-stationary in a learnable way.

Adding CP is the most impactful: many real time series have structural breaks (financial crises, policy changes, technology shifts) that no stationary kernel can capture.

---

## Tier 3: The LLM Integration — Done Right

The naive version of this (from the uploaded chat) is: replace the PCFG with an LLM that suggests kernel structures. Let me think about what's actually useful here.

### What LLMs are genuinely good at here

LLMs have read essentially all GP literature and time series modelling papers. They "know" that:
- Airline passenger data = trend × seasonal
- CO₂ data = trend + seasonal + smooth residual
- Financial returns = heavy tails, no trend, regime changes
- Temperature data = 24-hour + annual periodicity + smooth residual

This is knowledge that a PCFG built from a corpus of 11 time series absolutely cannot have.

### Architecture: LLM as warm start, not replacement

The correct integration is **not** to replace the Bayesian framework with an LLM. The Bayesian framework (prior × likelihood → posterior) is what gives you calibrated uncertainty and correct structure recovery. The LLM should enhance it, not replace it.

**Approach: LLM-guided initialisation**

```
1. Extract time series features: FFT (dominant frequencies), trend estimate,
   autocorrelation function, variance, skewness, seasonality tests

2. Ask LLM (via structured prompt):
   "Given these features: {features}, and domain: {domain}, 
    rank the following kernel structures by how likely they are to work:
    {list_of_candidates}"
   
3. Use LLM ranking to initialise the PCFG prior weights
   (instead of learning them from a corpus of fitted models)
   
4. Run MH with this initialised prior
   (LLM sets the starting distribution; data corrects it)
```

This is useful when you have **no corpus** (zero-shot setting). The LLM's domain knowledge replaces the need for a training library of fitted models.

**Approach: LLM as proposal distribution**

Instead of the step-back/step-forward PCFG-based proposal, use the LLM to propose the next kernel structure:

```
Prompt: "Current kernel: {s}. CV loss: {loss}. 
         Search history: {history}. 
         Suggest the single most promising kernel to try next."
Response: kernel structure string
```

This replaces the random walk with guided exploration. The LLM can reason about WHY to try `RBF × LIN` after seeing `RBF` underfit and `LIN` underfit, which the PCFG cannot.

The MH acceptance ratio still applies — the LLM is just the proposal distribution Q(s' | s). The ratio Q(s | s') / Q(s' | s) needs to be computable, so you'd need the LLM to output a probability over structures, not just a single suggestion.

**Practical approach**: Use LLM to generate top-K candidates, then run parallel MH starting from each one. No proposal ratio required (this is more like simulated annealing with LLM restarts).

### What an LLM-CTL paper would actually show

The comparison would be:
- CTL (original): PCFG from corpus, MH with corpus prior
- CTL-LLM (zero-shot): LLM initialised prior, MH
- CTL-LLM (few-shot): LLM prior + corpus fine-tuning, MH

The claim: CTL-LLM (zero-shot) beats original CTL when the corpus is small or the domain is new. CTL-LLM (few-shot) beats both in the standard setting.

This is publishable because it's the first integration of LLM domain knowledge with GP kernel structure search in a principled Bayesian framework.

---

## Tier 4: What Replaces This Entirely

For completeness: what would you use instead of GP + kernel search if you just wanted to model time series well?

- **Foundation models for time series**: TimeGPT, Chronos, Moirai — these are transformers trained on millions of time series. They give good predictions with zero fitting. No interpretability, no uncertainty calibration, but fast and often accurate.
- **Neural processes (ANP, TNP)**: amortise the GP inference, give uncertainty estimates, can be conditioned on context. Don't give you a kernel structure.
- **Normalising flows over GP hyperparameters**: learn a prior over (kernel structure, parameters) jointly, use variational inference. More expressive than a PCFG but less interpretable.

**The CTL niche that isn't replaced**: interpretability. When you need to tell someone "this time series has a linear trend times a periodic component with period 24 hours", no foundation model gives you that. CTL does. This is valuable in regulated domains (healthcare, finance, climate science) where you need to explain your model.

---

## Priority Order for Implementation

Given the above, here's what to build in order:

**Phase 1 (get the original working correctly):**
1. Rewrite grammar module: tree-based representation, unambiguous production rules
2. Replace GPy with GPyTorch compositional GP
3. Implement proper k-fold CV (5-fold, 5 restarts)
4. Fix the MH acceptance ratio (verify against thesis equations)
5. Add convergence diagnostics
6. Run the original experiments and see if depth-2 structures now work

**Phase 2 (algorithmic improvements):**
7. Empirical Bayes pseudocount selection
8. Simulated tempering for multi-modal posteriors
9. Change point kernel addition
10. SMC variant as alternative to MH

**Phase 3 (LLM integration):**
11. Time series feature extraction (FFT, ACF, trend tests)
12. Structured prompting for kernel suggestion
13. LLM-warm-start experiment: does it reduce burn-in?
14. Zero-shot comparison: LLM prior vs. uniform prior vs. learned PCFG prior

**Phase 4 (scaling):**
15. Sparse GP (SVGP) for N > 1000
16. Surrogate model for CV loss
17. Real benchmark experiments: UCR archive, electricity, climate

---

## The Falsifiable Hypothesis

The central question, stated sharply: **Did the thesis fail on RBF+Periodic because of compute (fixable) or because the MH chain has poor mixing on depth-2 trees (structural problem)?**

If fixable: Phase 1 above resolves it. Paper: "CTL revisited with modern compute — negative results become positive."

If structural: The problem is that the step-back/step-forward proposal has low acceptance rates for deep trees. SMC (Tier 2a) is the right fix. Paper: "SMC over kernel structure space with learned PCFG prior."

Phase 1 is the experiment that distinguishes these two cases. Build it first.
