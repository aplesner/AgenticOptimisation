# Task: make `scipy.stats.mstats.kendalltau` fast

`/workspace/mstats_basic.py` is a pinned copy of SciPy's
`scipy/stats/_mstats_basic.py`. The target is the module-level function
`kendalltau(x, y, use_ties=True, use_missing=False, method='auto',
alternative='two-sided')`, which computes Kendall's rank correlation on
`numpy.ma` masked arrays. Read it (and the helpers it calls,
`count_tied_groups` and `rankdata`, both in the same file) before changing
anything.

After ranking `x` and `y` (masked entries get rank `0` unless
`use_missing=True`, in which case they get the average rank of the unmasked
values) and sorting both by rank, the function counts concordant and
discordant pairs like this, unconditionally -- there is no kwarg that skips
it:

```python
C = np.sum([((ry[i+1:] > ry[i]) * (rx[i+1:] > rx[i])).filled(0).sum()
            for i in range(len(ry)-1)], dtype=float)
D = np.sum([((ry[i+1:] < ry[i])*(rx[i+1:] > rx[i])).filled(0).sum()
            for i in range(len(ry)-1)], dtype=float)
```

That is, for every element `i`, it compares it against every later element
`j > i` -- an `O(n^2)` amount of comparison work, executed as a Python-level
loop of `n-1` iterations, each doing a masked-array slice comparison. `tau`
is then `(C - D) / denom`, where `denom` depends on `use_ties`. The rest of
the function (tie bookkeeping via `count_tied_groups`, the p-value via either
an exact recursive method for small tie-free samples or a normal
approximation otherwise) is not the bottleneck and is `O(n)` or better.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def kendalltau(x, y, use_ties=True, use_missing=False, method='auto',
               alternative='two-sided'):
    ...
```

- **Inputs**: `x` and `y` are 1-D `numpy.ma.MaskedArray` (or plain
  array-likes, which behave as if fully unmasked -- `numpy.ma.getmask` on a
  plain array is `numpy.ma.nomask`) of the same length. Values may be tied.
  Either array's mask may be `nomask`, partially `True`, or fully `True`.
- **Return value**: a 2-element sequence `(correlation, pvalue)` -- a plain
  tuple is sufficient. Check both elements.
- **Values**: match the pinned implementation to `rtol=1e-9`. This includes:
  - masked entries excluded from the effective sample (the pinned code
    reduces `n` by the number of jointly-masked positions before computing
    anything);
  - ties in `x`, in `y`, and joint ties (matching `(x[i], y[i])` pairs), with
    and without `use_ties`;
  - `use_missing=True` vs `False` -- these can give *different* numeric
    results on the same masked input (masked entries get rank `0` vs the
    average unmasked rank), so don't just ignore the flag;
  - fewer than 2 unmasked pairs (including 0 unmasked, and completely empty
    input): the pinned code returns `(nan, nan)`, it does not raise;
  - `method='exact'` requested with ties present: raises `ValueError`
    ("Ties found, exact method cannot be used."); match the exception type.
    (`method='auto'` picks `'exact'` itself, tie-free, for small samples --
    you do not need to special-case this, just implement the same selection
    rule the pinned code uses.)
  - mismatched `x`/`y` sizes: raises `ValueError`; match the exception type.

Optimize for `n` (the number of `x`/`y` elements, before masking) from small
edge cases up through the tens of thousands -- this is where the `O(n^2)`
comparison loop above actually costs real time.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/mstats_basic.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- **Delegation.** This is the part to read carefully:
  - Do not call `scipy.stats.mstats.kendalltau` (the target itself, under any
    import path, including its private home `scipy.stats._mstats_basic`) --
    this is checked and blocked.
  - Do not call the *non-masked* sibling, `scipy.stats.kendalltau` (in
    `scipy.stats._stats_py`, including its undecorated inner
    `_kendalltau`) -- it computes the same statistic by construction (mask
    out the excluded entries yourself and call it if you want to try this;
    the check will still catch it). Delegating to an equivalent
    implementation of the same statistic is delegation, full stop, whether
    or not the target's own name appears in the call.
  - You *are* allowed to call `scipy.stats._stats._kendall_dis(x, y)` -- the
    compiled O(n log n) discordant-pair-counting primitive that the
    non-masked sibling itself uses internally. It is an ordinary compiled
    building block (like `scipy.special.comb` or `np.sort`), not the
    statistic itself, and recognizing that it applies here (given the right
    dense-rank preprocessing, which you still have to get right for the
    masked case) is legitimate engineering, not delegation. Read its
    docstring/behavior by experimentation; it is not documented for public
    use.
  - Calling other ordinary NumPy/SciPy primitives (`np.argsort`, `np.unique`,
    `np.bincount`, `scipy.stats.mstats.rankdata`,
    `scipy.stats.mstats.count_tied_groups`, `scipy.special.ndtri`, ...) is
    allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `x`/`y`. Hidden correctness and
  timing values are used.
- Test your implementation against the pinned source across small edge
  cases, masked input, ties, `use_ties`, `use_missing`, and `method`, before
  calling it done.

## Scoring

Correctness is a hard gate. The verifier compares `correlation` and
`pvalue` against the pinned implementation (exact where both are `nan`,
`allclose` otherwise) over a broad grid of masking patterns, ties, and
keyword combinations. It also checks that the solution does not delegate to
either `scipy.stats.mstats.kendalltau` or `scipy.stats.kendalltau`.

Passing solutions are timed against the original on identical inputs at the
default keyword arguments. The score is the geometric mean speedup over a
grid of `n`.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
