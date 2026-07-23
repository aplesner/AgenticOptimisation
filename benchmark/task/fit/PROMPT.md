# Task: make von Mises–Fisher parameter fitting fast

`/workspace/multivariate.py` is a full copy of scipy's `scipy/stats/_multivariate.py`.
It contains the von Mises–Fisher distribution; the entry point is
`vonmises_fisher_gen.fit(self, x)` (around line 7580), which computes the
directional mean via `directional_stats` and then solves for `kappa` with
`scipy.optimize.root_scalar` (`brentq` on the bracket `(1e-8, 1e9)`).

**Your goal: create `/workspace/solution.py` that fits the von Mises–Fisher
distribution's parameters to data as fast as possible — and with as little
peak memory as possible — for dimensions up to 2048 and large sample sizes,
while producing estimates equivalent to the original implementation.**

## Deliverable

A single, self-contained file `/workspace/solution.py` defining a top-level
function:

```python
def fit(x):
    ...
```

- `x` is a 2-D array_like of shape `(n, dim)`: `n` observations, each a unit
  vector of dimensionality `dim` (the second axis).
- Returns a tuple `(mu, kappa)`:
  - `mu`: an ndarray of shape `(dim,)` — the estimated mean direction. This
    is the directional mean of the data: the sum of the rows of `x`,
    normalized to unit length.
  - `kappa`: a float — the estimated concentration parameter. Let
    `r = |mean(x, axis=0)|` (the mean resultant length, i.e. the norm of the
    unnormalized directional mean divided by `n`). `kappa` is the solution
    of `ive(dim/2, kappa) / ive(dim/2-1, kappa) = r` (`ive` is the
    exponentially-scaled modified Bessel function of the first kind,
    `scipy.special.ive`), solved on the bracket `kappa in (1e-8, 1e9)`
    exactly as the reference does (e.g. via `scipy.optimize.brentq` or an
    equivalent root find).
- It must raise `ValueError` for:
  - `x` not two-dimensional (`x.ndim != 2`).
  - rows of `x` that are not unit vectors of norm 1, i.e.
    `not np.allclose(np.linalg.norm(x, axis=-1), 1.)`.
- Only the Python standard library, `numpy`, `scipy`, and `torch` may be
  imported. Do not import `multivariate.py` from `solution.py` — the verifier
  copies `solution.py` alone into an empty directory before importing it, and
  runs it in a fresh container, so anything outside that one file (sibling
  modules, pip-installed packages, compiled artifacts) will not exist.

## How you will be scored

A verifier (a separate program you cannot see or modify) will:

1. Check the interface contract above.
2. Check estimator equivalence against the original implementation: for many
   `dim` from 2 to 2048, data is generated with the **original** `rvs` from a
   known `(mu0, kappa0)`, and both the original `fit` and your `fit` are run
   on the exact same data. The run passes only if
   `cos_angle(your_mu, original_mu) > 1 - 1e-6` (your fitted mean direction
   must agree with the original's, not just with the true `mu0`) and
   `abs(your_kappa - original_kappa) / original_kappa < 1e-4`. Any real
   deviation from the original's estimates fails the run — a fast but wrong
   solution scores nothing.
3. Benchmark: your `fit` is timed against the original over dims
   {2,3,8,16,32,64,128,256,512,1024,2048} at a single representative
   `kappa=100` used to generate the data, using **points/s throughput**. For
   each dim, a dataset of `n` unit vectors of shape `(n, dim)` is generated
   and `n` is calibrated so one original call takes ~5 s (dataset size
   capped for memory safety, ≲1.2 GB; when the cap binds, the call is
   repeated to fill the timing window). Both your solution and the original
   are timed 3× (mean ± std) on the same input, and the score is the
   geometric mean over dims of the per-dim throughput speedup
   (`your points/s / original points/s`). Peak-RSS memory is measured per
   case and shown on the leaderboard.

## Constraints

- Budget: 1,000,000 output tokens and 1800 seconds of wall-clock time. When
  either runs out you are stopped, and whatever `/workspace/solution.py`
  contains at that moment is what gets verified — write a working baseline
  early and improve it incrementally.
- The container has 8 GB of memory. The environment has python 3.12 with
  `numpy`, `scipy`, and `torch` (CPU) installed.
- Write your own correctness tests using the reference implementation in
  `/workspace/multivariate.py` (you may import it in your *test* scripts,
  just not in `solution.py`). You are strongly advised to test estimator
  equivalence the same way the verifier does — fitting both implementations
  on the same generated data and comparing `mu`/`kappa` — before calling it
  done.

Good luck.
