# Task: make von Mises–Fisher density evaluation fast

`/workspace/multivariate.py` is a full copy of scipy's `scipy/stats/_multivariate.py`.
It contains the von Mises–Fisher distribution; the entry point is
`vonmises_fisher_gen.pdf(self, x, mu=None, kappa=1)` (around line 7334),
which is `exp(logpdf(x, mu, kappa))`, dispatching to `_logpdf` /
`_log_norm_factor` and validating its arguments via `_process_parameters` /
`_check_data_vs_dist`.

**Your goal: create `/workspace/solution.py` that evaluates the von
Mises–Fisher density as fast as possible — and with as little peak memory
as possible — for dimensions up to 2048 and large batches of points, while
remaining numerically identical to the original implementation.**

## Deliverable

A single, self-contained file `/workspace/solution.py` defining a top-level
function:

```python
def pdf(x, mu=None, kappa=1):
    ...
```

- `x` is array_like; its last axis must have length `dim` (the
  dimensionality of the distribution, inferred from `mu`) and must contain
  unit vectors along that last axis. `x` may be a single point of shape
  `(dim,)`, a batch `(n, dim)`, or have any number of leading batch axes
  `(..., dim)`.
- Output shape must equal `x.shape[:-1]` — a 0-d/scalar value when `x` is a
  single `(dim,)` point, shape `(n,)` for a `(n, dim)` batch, shape
  `(a, b)` for `(a, b, dim)`, etc. Output dtype is float64.
- Formula (from the reference): `pdf(x) = exp(C(dim, kappa) + kappa * (mu · x))`
  where the log normalization constant is
  `C(dim, kappa) = 0.5*(dim-2)*log(kappa) - 0.5*dim*log(2*pi) - log(ive(dim/2-1, kappa)) - kappa`
  (`ive` is the exponentially-scaled modified Bessel function of the first
  kind, `scipy.special.ive`). Computing this by exponentiating a log-density
  (rather than a naive direct-space formula) is strongly recommended for
  numerical stability at large `kappa`/`dim`, exactly as the reference does.
- It must raise `ValueError` for:
  - `mu` not one-dimensional, or not a unit vector of norm 1 (i.e.
    `not np.allclose(np.linalg.norm(mu), 1.)`), or with fewer than two
    entries.
  - `kappa` not a positive scalar (`kappa <= 0`).
  - the last axis of `x` not matching `dim` (the size of `mu`).
  - rows of `x` (along the last axis) that are not unit vectors of norm 1,
    i.e. `not np.allclose(np.linalg.norm(x, axis=-1), 1.)`.
- Only the Python standard library, `numpy`, `scipy`, and `torch` may be
  imported. Do not import `multivariate.py` from `solution.py` — the verifier
  copies `solution.py` alone into an empty directory before importing it, and
  runs it in a fresh container, so anything outside that one file (sibling
  modules, pip-installed packages, compiled artifacts) will not exist.

## How you will be scored

A verifier (a separate program you cannot see or modify) will:

1. Check the interface contract above.
2. Check numerical equivalence against the original implementation:
   `np.allclose(your_pdf(x, mu, kappa), original_pdf(x, mu, kappa),
   rtol=1e-6, atol=1e-12)` for many `(dim, kappa)` combinations with `dim`
   from 2 to 2048 and `kappa` from ~1 to ~1000, evaluated over several
   `x`-batch shapes (a single point, a `(n, dim)` batch, and a
   `(a, b, dim)` batch of points). The small absolute tolerance
   accommodates the density legitimately underflowing to 0 for very
   negative log-densities. Any real numerical deviation fails the run — a
   fast but wrong solution scores nothing.
3. Benchmark: your `pdf` is timed against the original over dims
   {2,3,8,16,32,64,128,256,512,1024,2048} at a single representative
   `kappa=100`, using **points/s throughput**. For each dim, a batch of `n`
   unit vectors of shape `(n, dim)` is generated and `n` is calibrated so one
   original call takes ~5 s (output size capped for memory safety, ≲1.2 GB;
   when the cap binds, the call is repeated to fill the timing window). Both
   your solution and the original are timed 3× (mean ± std) on the same
   input, and the score is the geometric mean over dims of the per-dim
   throughput speedup (`your points/s / original points/s`). Peak-RSS memory
   is measured per case and shown on the leaderboard.

## Constraints

- Budget: 1,000,000 output tokens and 1800 seconds of wall-clock time. When
  either runs out you are stopped, and whatever `/workspace/solution.py`
  contains at that moment is what gets verified — write a working baseline
  early and improve it incrementally.
- The container has 8 GB of memory. The environment has python 3.12 with
  `numpy`, `scipy`, and `torch` (CPU) installed.
- Write your own correctness tests using the reference implementation in
  `/workspace/multivariate.py` (you may import it in your *test* scripts,
  just not in `solution.py`). You are strongly advised to test numerical
  equivalence the same way the verifier does before calling it done.

Good luck.
