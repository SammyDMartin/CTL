"""
COVARIANCE TREE LEARNER - QUICK START GUIDE
============================================

How to use the Covariance Tree Learner for your own time series data.


INSTALLATION
============

Just need standard scientific Python:
```bash
pip install numpy scipy scikit-learn matplotlib
```

That's it! No exotic dependencies.


BASIC USAGE
===========

```python
from covariance_tree_learner import CovarianceTreeLearner
import numpy as np

# Step 1: Prepare your corpus of related time series
# Each time series is a tuple of (X, y) where:
#   X: np.array of shape (n_samples, 1) - time points
#   y: np.array of shape (n_samples,) - observations

corpus = [
    (X1, y1),  # First related time series
    (X2, y2),  # Second related time series
    # ... add more related series
]

# Step 2: Create CTL and learn from corpus
ctl = CovarianceTreeLearner(max_depth=4)
ctl.learn_from_corpus(corpus)

# Step 3: Transfer to new time series
X_new = np.linspace(0, 10, 50).reshape(-1, 1)
y_new = your_new_data  # Your new time series observations

result = ctl.transfer_to_new_series(X_new, y_new, n_candidates=20)

# Step 4: Use the fitted model
gp_model = result['gp']
predictions = gp_model.predict(X_test)

print(f"Best structure found: {result['structure']}")
print(f"Marginal log-likelihood: {result['mll']:.2f}")
```


EXAMPLE: LEARNING FROM PERIODIC DATA
=====================================

```python
from covariance_tree_learner import CovarianceTreeLearner
import numpy as np

# Generate corpus: pendulums with different periods
def make_pendulum(period, n=50, noise=0.1):
    X = np.linspace(0, 10, n).reshape(-1, 1)
    y = np.sin(2 * np.pi * X / period).ravel()
    y += noise * np.random.randn(n)
    return X, y

corpus = [
    make_pendulum(period=2.0),
    make_pendulum(period=2.5),
    make_pendulum(period=3.0),
    make_pendulum(period=3.5),
]

# Learn patterns
ctl = CovarianceTreeLearner()
ctl.learn_from_corpus(corpus)

# CTL learns: "These are all periodic! But with different periods."

# Transfer to new pendulum with unseen period
X_new, y_new = make_pendulum(period=4.2)  # Never seen before!
result = ctl.transfer_to_new_series(X_new, y_new)

# CTL thinks: "This looks periodic too, let me fit a periodic kernel"
# → Finds good fit without trying all possible structures
```


WHEN TO USE CTL
===============

✓ Good use cases:
- You have multiple related time series (e.g., sensors measuring similar phenomena)
- The series share abstract patterns but different parameters
- You want to transfer learned patterns to new, similar series
- You're doing time series forecasting/regression with GPs

✗ Not ideal for:
- Single time series (no transfer learning benefit)
- Completely unrelated time series corpora  
- When you already know the exact kernel structure
- Need real-time predictions (GP fitting is slow)


CUSTOMIZATION
=============

Custom Kernel Candidates
-------------------------
```python
from sklearn.gaussian_process.kernels import RBF, Matern, ExpSineSquared

custom_kernels = [
    RBF(),
    Matern(nu=2.5),
    ExpSineSquared(periodicity=1.0),
    RBF() + Matern(nu=1.5),
    # Add any sklearn kernels you want to try
]

ctl.learn_from_corpus(corpus, candidate_kernels=custom_kernels)
```

Adjusting Search Intensity
---------------------------
```python
# More candidates = better search but slower
result = ctl.transfer_to_new_series(X, y, n_candidates=50)  # Thorough

result = ctl.transfer_to_new_series(X, y, n_candidates=10)  # Fast
```

Viewing Learned Patterns
-------------------------
```python
# After learning from corpus:
print(ctl.pcfg_prior.summary())

# Shows you what structures CTL thinks are common:
# PCFG Production Rules:
# 
# Start →
#   RBF: 0.312 (count: 5)
#   Periodic: 0.562 (count: 9)
#   Matern: 0.125 (count: 2)
```


UNDERSTANDING THE OUTPUT
=========================

```python
result = {
    'structure': KernelStructure('Sum', [KernelStructure('RBF'), ...]),
    'kernel': <fitted sklearn kernel>,
    'gp': <fitted GaussianProcessRegressor>,
    'mll': -15.3,  # Marginal log-likelihood (higher is better)
    'prior_log_prob': -2.1,  # How common is this structure?
    'posterior_score': -17.4  # Combined score (higher is better)
}
```

- **structure**: Abstract kernel structure found (e.g., "RBF + Periodic")
- **kernel**: Fitted sklearn kernel with optimized hyperparameters
- **gp**: Full GP model, use for predictions
- **mll**: How well does this fit the data? (higher = better)
- **prior_log_prob**: How common is this structure in the corpus?
- **posterior_score**: Combined score balancing prior and likelihood


TIPS & TRICKS
=============

1. **Corpus size**: 5-20 time series is usually enough to learn patterns
   - Too few (<3): Not enough to learn patterns
   - Too many (>50): Diminishing returns, just slower

2. **Time series length**: 30-100 points works well
   - Too short (<20): Hard to identify structure
   - Too long (>200): GP fitting gets slow

3. **Related data**: Corpus should be genuinely related
   - Good: Multiple sensors measuring temperature
   - Good: Stock prices from same sector  
   - Bad: Temperature + stock prices + pendulum swings
   
4. **Normalize your data**: GP performance improves with normalized y-values
   ```python
   y_normalized = (y - y.mean()) / y.std()
   ```

5. **Multiple runs**: MH sampling is stochastic, try multiple transfers:
   ```python
   results = [ctl.transfer_to_new_series(X, y) for _ in range(5)]
   best = max(results, key=lambda r: r['posterior_score'])
   ```


TROUBLESHOOTING
===============

"Convergence warnings"
----------------------
These are normal! sklearn's optimizer sometimes struggles with GP hyperparameters.
The model still works, just might not be perfectly optimized.

"All candidates failed"
-----------------------
- Check your data isn't degenerate (all zeros, NaNs, etc.)
- Try simpler candidate kernels
- Ensure X and y have correct shapes

"CTL finds weird structures"
----------------------------
- Your corpus might be too diverse (unrelated series)
- Try a more homogeneous corpus
- Increase n_candidates to search more thoroughly

"Transfer is slow"
------------------
- GP fitting is O(n³) in data points
- Reduce n_candidates (10-20 is usually enough)
- Use shorter time series if possible
- Future: Use GPyTorch/GPJax for GPU acceleration


WHAT MAKES THIS NOVEL?
=======================

Traditional GP:
  "Fit this specific kernel to this data"

Automatic kernel discovery (ABCD):
  "Search over all possible kernels for this data"

Transfer learning:
  "Use this trained model on new data"
  
CTL:
  "Learn which STRUCTURES work well on related data,
   then use that knowledge to guide search on new data,
   WITHOUT transferring the specific parameters"

Key insight: "Periodic" is useful knowledge even if the period changes!


NEXT STEPS
==========

Once you're comfortable with basic CTL:

1. Try on your own data
2. Compare with baseline GP (no transfer)
3. Experiment with different corpus compositions
4. Tune n_candidates vs speed tradeoff

For advanced users:
- Modify the grammar in PCFGPrior
- Add custom kernel types
- Implement more sophisticated MH proposals
- Integrate with GPyTorch for GPU acceleration


SUPPORT
=======

This is research code! It works, but it's not production-ready.

Issues to be aware of:
- Computational cost (GP fitting is slow)
- Grammar expressiveness (limited to binary trees)
- MH sampling could be more sophisticated
- No statistical significance testing

But it demonstrates the core concept and works for proof-of-concept!


Happy transfer learning! 🚀
