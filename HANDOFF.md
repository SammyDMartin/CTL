# Handoff: Compositional Transfer Learning (CTL)

## What was asked for
1. One PDF containing a follow-on report plus the original 2019 thesis. **Not done.**
2. The follow-on report: thesis style (LaTeX, British spelling, "we"), easy to
   read, shorter than the thesis, with charts. **Not written in corrected form.**
3. An honest view of the work. The author got a distinction for the thesis and
   did it all by hand.

## Do not use
- `CTL_report.html`, `generate_report.py`, `run_experiments.py`: the first
  follow-on report and its code. Its headline (that structure cannot be
  identified from one series) was caused by a bug of Claude's: the GP fits had
  no observation-noise term. The 2019 code did not have this fault, and the
  thesis recovered RBF in 100% and RBF+Periodic in 63% of cases with BIC.
- `followon/results_STALE.json`, `summary_STALE.json`: from the corrected
  engine, but with an optimiser that sometimes missed the best fit and that has
  since been changed. Do not quote these numbers.
- The LLM prior has never been run. No real data has been used.

## State of the code
- `ctl/engine.py`: the corrected engine (noise, amplitudes, BIC, the thesis's
  unambiguous grammar and Eq. 2.1). Use this one.
- `ctl/scoring.py`, `ctl/pipeline.py`: noise bug fixed. `ctl/search.py` still
  lacks the proposal correction in the thesis's Algorithm 1, and
  `ctl/grammar.py` is not the thesis's grammar. Both are labelled.
- `followon/study.py` -> `results.json` -> `analysis.py` -> `summary.json` ->
  `figures.py`. `figures.py` has never been run.
- `followon/test_engine.py`: gradients, leave-one-out, grammar equivalence.
- `followon/diagnostics/`: the scripts behind the finding below. Run them with
  `CTL_RESULTS=results_STALE.json`; they reuse its series and old scores.

## The open problem: period initialisation
`GP._inits` starts the period from periodogram peaks, which miss the true period
on some RBF+Periodic series. A dense scan of starting periods
(`diagnostics/period_scan.py`) found much better fits. Log-likelihoods for the
true structure on the thesis-sized set, N = 250 (scan alone, optimiser as BIC):

| Series | Scan logML | Period found | Periodogram peaks tried |
|---|---|---|---|
| 2 | 149.3 | 0.345 | 0.174, 0.114, 0.086 |
| 3 | 186.1 | 0.676 | 0.892, 0.334, 0.227, 0.343, 0.219, 0.186 |
| 7 | 190.2 | 0.380 | 0.372, 1.216, 0.188, 0.382, 0.186, 0.273 |

On series 2 and 3 the peaks sit near half the period found, so they look like
harmonics. BIC subtracts about 16.6 here (6 parameters). The current optimiser
gives BIC 28.4, 149.5 and 173.6, so it fails badly on 2, falls short on 3 and
matches on 7. Suggested fix, untested: also start from 2x and 3x each
peak, plus a coarse geometric grid of periods.

## Next steps
1. Fix the period starts; confirm with `diagnostics/check_optimiser.py`.
2. Rerun `study.py` (previous run: about 15 minutes on 4 cores), then
   `analysis.py` and `figures.py`.
3. Things to look at in the new results: whether BIC still beats leave-one-out
   and raw likelihood; whether a prior from related series still helps at small
   N; whether a prior from the wrong kind of series still hurts. All three
   appeared in the stale run, and all need confirming.
4. Extreme values (as low as -13,853 per point) dominated the average held-out
   score in the stale run. Report medians, not only means.
5. Write the report in LaTeX, state that Claude prepared it as a follow-on to
   Martin (2019), and include the correction. Append
   `uploads/thesis/MSc_thesis.pdf` (54 pages) unmodified, with bookmarks.

## Setup
`pip install numpy scipy scikit-learn matplotlib pypdf`; set
`OPENBLAS_NUM_THREADS=1` when running the study. Branch:
`claude/busy-knuth-9np6V`.
