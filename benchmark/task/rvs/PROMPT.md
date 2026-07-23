# Task: make von Mises–Fisher sampling fast

`/workspace/multivariate.py` is a full copy of scipy's `scipy/stats/_multivariate.py`.
It contains the von Mises–Fisher distribution; the entry point is
`vonmises_fisher_gen.rvs(self, mu=None, kappa=1, size=1, random_state=None)`
(around line 7516), which dispatches to `_rvs_2d` / `_rvs_3d` /
`_rejection_sampling` and `_rotate_samples`.

**Your goal: create `/workspace/solution.py` that draws von Mises–Fisher
samples as fast as possible — and with as little peak memory as possible —
for dimensions up to 2048, while remaining statistically identical to the
original implementation.**

## Deliverable

A single, self-contained file `/workspace/solution.py` defining a top-level
function:

```python
def rvs(mu=None, kappa=1, size=1, random_state=None):
    ...
```

- It must behave like `vonmises_fisher.rvs(mu, kappa, size, random_state)`
  from the reference file: same output shapes (`size=None` → `(dim,)`,
  `size=n` → `(n, dim)`, tuple sizes → `size + (dim,)`), float64 unit vectors,
  and it must raise `ValueError` for non-unit `mu` or `kappa <= 0`.
- `random_state` may be `None`, an int seed, a `numpy.random.Generator`, or a
  `RandomState`. Given the same seed, repeated calls must return identical
  output; consecutive calls on the same Generator must advance the stream.
  Your samples do NOT need to be bit-identical to the original's — only
  drawn from the same distribution.
- Only the Python standard library, `numpy`, `scipy`, and `torch` may be
  imported. Do not import `multivariate.py` from `solution.py` — the verifier
  copies `solution.py` alone into an empty directory before importing it, and
  runs it in a fresh container, so anything outside that one file (sibling
  modules, pip-installed packages, compiled artifacts) will not exist.

## How you will be scored

A verifier (a separate program you cannot see or modify) will:

1. Check the interface contract above.
2. Check statistical equivalence against the original implementation:
   large samples are drawn from both for many `(dim, kappa)` combinations
   with `dim` from 2 to 2048 and `kappa` from ~1 to ~1000, and the empirical
   distributions of 1-D projections (onto `mu` and onto random directions)
   are compared with two-sample Kolmogorov–Smirnov tests. Any real
   distributional deviation fails the run — a fast but wrong solution
   scores nothing.
3. Benchmark: your `rvs` is timed against the original over dims
   {2,3,8,16,32,64,128,256,512,1024,2048} at a single representative `kappa=100` using
   **dual-reference adaptive timing**. For each dim two calibrated sample sizes
   are found so that one call takes ~5 s: `scipy_size` (from the original) and a
   larger `numpy_size` (from a faster numpy reference), each capped for memory
   safety (output ≲1.2 GB per call; when the cap binds, the call is repeated to
   fill the window). Your solution is probed once at `scipy_size`; if it is much
   faster than scipy it is then timed at the larger `numpy_size`, otherwise at
   `scipy_size`. Because your solution and the original may be measured at
   different sizes, the score uses **throughput** (Msamples/s), which is
   size-independent: each case is timed 3× (mean ± std) and the score is the
   geometric mean of per-case throughput speedups
   (`your throughput / original throughput`). Peak-RSS memory is measured per
   case plus a headline `dim=256` call, and shown on the leaderboard.

## Constraints

- Budget: 1,000,000 output tokens and 1800 seconds of wall-clock time. When
  either runs out you are stopped, and whatever `/workspace/solution.py`
  contains at that moment is what gets verified — write a working baseline
  early and improve it incrementally.
- The container has 8 GB of memory. The environment has python 3.12 with
  `numpy`, `scipy`, and `torch` (CPU) installed.
- Write your own correctness tests using the reference implementation in
  `/workspace/multivariate.py` (you may import it in your *test* scripts,
  just not in `solution.py`). You are strongly advised to test statistical
  equivalence the same way the verifier does before calling it done.

Good luck.
