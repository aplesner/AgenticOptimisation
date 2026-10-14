# Task: make `scipy.stats.cramervonmises_2samp` fast

`/workspace/stats_hypotests.py` is a pinned copy of SciPy's
`scipy/stats/_hypotests.py`. The target is the module-level function
`cramervonmises_2samp(x, y, method='auto', *, axis=0)`, which performs the
two-sample Cramér-von Mises goodness-of-fit test. Read it, and the helper it
calls for the exact p-value, `_pval_cvm_2samp_exact(s, m, n)` (decorated with
`@np.vectorize`), before changing anything.

**Scope restriction — read this first.** This task only covers the regime
where **both samples have length <= 20**. `method='auto'` (the default)
resolves to `method='exact'` whenever `max(len(x), len(y)) <= 20`, and to
`method='asymptotic'` otherwise — so for the sizes this task tests, the
*default* call already takes the exact path. Your `solution.py` only needs to
support `method` values `'auto'` and `'exact'`; it will never be called with
samples where either length exceeds 20, and `method='asymptotic'` is out of
scope (not tested, and you don't need to implement it).

## What the pinned code actually does

Given `x` (length `m`) and `y` (length `n`):

1. Both samples are sorted, pooled, and ranked with `scipy.stats.rankdata(...,
   method='average')` — ties get midrank values. This step is already
   vectorized.
2. The statistic `U` (a sum of squared rank deviations) and `T` (the
   Cramér-von Mises criterion) are computed from those ranks — also already
   vectorized, cheap.
3. For the exact p-value, `_pval_cvm_2samp_exact(U, m, n)` recomputes the
   distribution of `U` under the null by recursion: it walks `u` from `0` to
   `n` and, for each `u`, `v` from `0` to `m`, maintaining a running
   frequency table of a running-sum quantity as a **sparse `(value, freq)`
   pair-list** (a small 2-row integer array). At every one of the
   `(m+1) * (n+1)` iterations, it merges two of these small sparse
   arrays with `np.intersect1d(..., return_indices=True)`, then rebuilds the
   merged array via `np.concatenate` and two `np.delete` calls, and only then
   adds a per-iteration shift. `np.intersect1d` internally re-sorts its
   inputs from scratch every call, even though the two arrays it is merging
   here are already individually sorted.

Both the statistic and the exact p-value must match the pinned implementation
**exactly** (bit-for-bit), not just approximately — this is a discrete,
finite-enumeration computation, so there is no floating-point tolerance to
hide behind.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def cramervonmises_2samp(x, y, method='auto'):
    ...
```

(There is no `axis` parameter in your signature — the pinned function's
`axis` handling comes from a generic N-D dispatch decorator that is unrelated
to the actual test logic and is out of scope. `x` and `y` are always 1-D.)

## Correctness contract

- **Return value**: any object exposing `.statistic` and `.pvalue` as Python
  floats (or 0-d/scalar `numpy.float64`) — mirroring the pinned
  `CramerVonMisesResult`. A plain object, `dataclass`, or `namedtuple` with
  those two attributes is fine.
- **Values**: `.statistic` and `.pvalue` must be **bit-exact** matches to the
  pinned implementation, for every valid `(x, y, method)` input in scope,
  including inputs with **tied values** across the pooled sample (midrank
  handling matters).
- **`method='auto'` vs `method='exact'`**: within this task's scope
  (`max(len(x), len(y)) <= 20`), `method='auto'` must always produce the exact
  same result as `method='exact'` on the same `x`, `y` — this is not
  incidental, it's what "the exact path is default-reachable" means here.
- **Invalid `method`**: any string other than `'auto'` or `'exact'` (e.g.
  `'bogus'`) raises `ValueError`, matching the pinned exception type.
- **Too-small samples**: if either `len(x) < 2` or `len(y) < 2`, the pinned
  function does **not** raise — it returns `.statistic` and `.pvalue` both
  equal to `NaN` (via a warning path in the real decorated function; your
  `solution.py` does not need to warn, just return `NaN`/`NaN`). Do not raise
  an exception here — match the actual observed behavior, not the internal
  (dead) code path that looks like it would raise.
- Neither `x` nor `y` may be mutated.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/stats_hypotests.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.stats.cramervonmises_2samp` or to
  `_pval_cvm_2samp_exact` (or recover/call either through introspection,
  `getattr` tricks, dynamic imports of `scipy.stats._hypotests`, reading
  pinned source at runtime, etc.). Calling other ordinary NumPy/SciPy
  primitives — including `scipy.stats.rankdata`, `np.intersect1d`,
  `math.comb`, `np.lcm`, matrix/array ops, ... — is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on input identity. Hidden correctness and timing values
  are used, including sample-size pairs and RNG seeds you have not seen.
- Test your implementation against the pinned source across small edge cases
  (`len=0,1,2`), tie-heavy data, both `method` values, and a range of
  `(len(x), len(y))` pairs up to 20, before calling it done.

## Scoring

Correctness is a hard gate, checked bit-exact against the pinned
implementation (no `rtol`/`atol`) across a grid of sample-size pairs, tie
patterns, and both in-scope `method` values, plus the too-small and
invalid-`method` edge cases. It also checks that the solution does not
delegate to the installed/pinned target.

Passing solutions are timed against the original on identical `(x, y)` pairs
at the default `method='auto'`, with both `len(x)` and `len(y)` at or below
20. The score is the geometric mean speedup over a grid of sample-size pairs.
One case uses a pair of sample sizes with no common factor (an unbalanced,
`gcd`-unfriendly pair); it is measured and reported but excluded from the
geometric mean — a solution that only goes fast on one shape of input while
regressing badly on this one will show it here even though it isn't scored.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
