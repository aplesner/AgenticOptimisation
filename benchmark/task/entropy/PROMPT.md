# Task: make von Mises–Fisher entropy evaluation fast

`/workspace/multivariate.py` is a full copy of scipy's `scipy/stats/_multivariate.py`.
It contains the von Mises–Fisher distribution; the entry point is
`vonmises_fisher_gen.entropy(self, mu=None, kappa=1)` (around line 7559),
which dispatches to `_entropy` / `_log_norm_factor` and validates its
arguments via `_process_parameters`.

**Your goal: create `/workspace/solution.py` that evaluates the von
Mises–Fisher differential entropy as fast as possible for dimensions up to
2048 and a wide range of `kappa`, while remaining numerically identical to
the original implementation.**

## Deliverable

A single, self-contained file `/workspace/solution.py` defining a top-level
function:

```python
def entropy(mu=None, kappa=1):
    ...
```

- `mu` is used only to determine the dimensionality `dim = mu.size` (and to
  validate it — the entropy formula does not otherwise depend on the
  direction `mu`).
- Return value is a **scalar** float: the differential entropy of the
  distribution.
- Formula (from the reference): `entropy = -C(dim, kappa) - kappa * ive(dim/2, kappa) / ive(dim/2-1, kappa)`
  where `C(dim, kappa) = 0.5*(dim-2)*log(kappa) - 0.5*dim*log(2*pi) - log(ive(dim/2-1, kappa)) - kappa`
  is the same log normalization constant used by `logpdf`/`pdf`, and `ive`
  is the exponentially-scaled modified Bessel function of the first kind
  (`scipy.special.ive`).
- It must raise `ValueError` for:
  - `mu` not one-dimensional, or not a unit vector of norm 1 (i.e.
    `not np.allclose(np.linalg.norm(mu), 1.)`), or with fewer than two
    entries.
  - `kappa` not a positive scalar (`kappa <= 0`).
- Only the Python standard library, `numpy`, `scipy`, and `torch` may be
  imported. Do not import `multivariate.py` from `solution.py` — the verifier
  copies `solution.py` alone into an empty directory before importing it, and
  runs it in a fresh container, so anything outside that one file (sibling
  modules, pip-installed packages, compiled artifacts) will not exist.

## How you will be scored

A verifier (a separate program you cannot see or modify) will:

1. Check the interface contract above.
2. Check numerical equivalence against the original implementation:
   `math.isclose(your_entropy(mu, kappa), original_entropy(mu, kappa),
   rel_tol=1e-9, abs_tol=1e-12)` for many `(dim, kappa)` combinations with
   `dim` from 2 to 2048 and `kappa` from ~1 to ~1000. Any real numerical
   deviation fails the run — a fast but wrong solution scores nothing.
3. Benchmark: **this is a lightweight, scalar-output task**, so it is not
   timed by throughput on one big call the way `rvs`/`logpdf`/`pdf`/`fit`
   are. Instead, at each dim in {2,3,8,16,32,64,128,256,512,1024,2048}
   (single representative `kappa=100` region), your `entropy` is called
   repeatedly for ~5 s over a **randomized stream of `kappa` values**
   (freshly drawn each call, not a fixed repeated value) and the number of
   calls completed is divided by elapsed time to get calls/s; the same is
   done for the original. The score is the geometric mean over dims of the
   per-dim calls/s speedup (`your calls/s / original calls/s`). The
   randomized-`kappa` stream is deliberate: a solution that only memoizes
   results per `(dim, kappa)` pair will see a stream of cache misses and
   gain nothing from caching alone — you need the per-call computation
   itself to be fast (e.g. by making the special-function evaluation cheap
   or vectorizable), not just cached. Peak-RSS memory is measured for a
   representative call and shown on the leaderboard.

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
  equivalence the same way the verifier does before calling it done, and to
  benchmark with a randomized-`kappa` call stream rather than a single
  repeated call, since that is how you will be scored.

Good luck.
