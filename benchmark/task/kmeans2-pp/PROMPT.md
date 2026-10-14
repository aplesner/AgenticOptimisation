# Task: make `scipy.cluster.vq.kmeans2(..., minit='++')` fast

`/workspace/cluster_vq_impl.py` is a pinned copy of SciPy's
`scipy/cluster/vq/_vq_impl.py`. The target is `kmeans2(data, k, iter=10,
thresh=1e-5, minit='random', missing='warn', check_finite=True, *,
rng=None)` around line 595, specifically its `'++'` (k-means++) seeding
path.

**The default `minit` is `'random'`, not `'++'`.** You must optimize the
`'++'` path (invoked as `kmeans2(data, k, minit='++', ...)`); the other
`minit` values (`'random'`, `'points'`, `'matrix'`) are not where the
headroom is, but your solution still has to get them right.

## The bug you're fixing

`minit='++'` dispatches to `_kpp` (line 522). Read it in full. Its seeding
loop (lines 556-567) picks one new center per iteration `i`, and for every
`i >= 1` it does this:

```python
D2 = cdist(init[:i,:], data, metric='sqeuclidean').min(axis=0)
```

This recomputes the squared distance from **every** data point to **every**
previously-chosen center, then takes the column-min, on every single
iteration. That's O(k) iterations x O(i * N * d) work each = O(k^2 * N * d)
total, when a running minimum-distance array makes this O(k * N * d): after
choosing center `i-1`, update a length-N array with
`np.minimum(running, cdist(new_center, data, 'sqeuclidean')[0])` instead of
recomputing the full `cdist` against all `i` centers. Measured on this
machine (N=2000, d=8): k=50 -> 0.006s, k=100 -> 0.020s, k=200 -> 0.087s,
k=400 -> 0.358s, k=800 -> 1.53s -- consistent with the k^2 scaling.

## The crux: RNG-stream exactness

`kmeans2` draws randomness only during seeding, and the verifier compares
your output against the pinned original at **matched seeds**, so your
rewrite must reproduce the exact sequence of random draws and the exact
numeric result -- not just something statistically equivalent.

For `minit='++'`, tracing `_kpp` line by line, the only draws are:

- `i == 0`: one integer draw, `rng_integers(rng, data.shape[0])` (i.e.
  `rng.integers(N)`, dtype int64) picking the first center's row index.
- each `i in 1..k-1`: **exactly one** `rng.uniform()` call (a single float64
  in `[0, 1)`), used to sample the next center via
  `searchsorted(cumprobs, r)`. Computing `D2`/`probs`/`cumprobs` never
  touches the RNG.

So the draw sequence is `1 integer + (k-1) uniforms`, in that fixed order,
regardless of how `D2` is computed. This means a running-min rewrite is
free to change *how* `D2` is computed without touching the RNG stream at
all, **and** it can still match the *values* bit-for-bit: `cdist`'s
per-row distance computation does not mix rows (row `j` of
`cdist(A, B)` depends only on `A[j]` and `B`), so
`cdist(init[:i,:], data).min(axis=0)` is bit-identical to folding in one
new row at a time with `np.minimum`. We verified this empirically (see
below) across a realistic multi-iteration sequence with a real dataset:
bit-for-bit equal, every iteration. **Verdict: an O(k) running-min rewrite
CAN and MUST be exactly stream- and output-identical to the original; this
is a well-posed task, not an impossible one.**

One consequence worth internalizing: the pinned source normalizes `rng` by
calling `np.random.default_rng(rng)` (this happens via a wrapper around the
real function, not shown in the pinned file's body, but it *is* what
happens before `_kpp` ever sees `rng` when called the way the verifier calls
it -- by keyword). Concretely: passing an int seed produces a
`numpy.random.Generator` (not a `RandomState`); passing an existing
`Generator` reuses that exact object (advancing its shared state). Your
`kmeans2` must do the same normalization -- `rng = np.random.default_rng(rng)`
-- at the top of your function, on the keyword-only `rng` argument, for
every `minit` path that consumes randomness.

## Create `/workspace/solution.py`

It must define one top-level function with this exact signature:

```python
def kmeans2(data, k, iter=10, thresh=1e-5, minit='random', missing='warn',
            check_finite=True, *, rng=None):
    ...
    return centroid, label
```

The verifier only ever passes `rng` by keyword (never positionally, never
via the deprecated `seed=` alias) -- you do not need to support `seed=`.

Behavior to match, for **every** `minit` value (`'random'`, `'points'`,
`'++'`, `'matrix'`), not just `'++'`:

- **Shapes/dtypes.** `centroid` has shape `(k, d)` for 2-D input or `(k,)`
  for 1-D input, `label` has shape `(M,)` where `M = data.shape[0]`,
  `label.dtype` is a NumPy integer dtype (int32 on this platform). The
  `centroid` dtype tracks the *input data's* dtype (float32 in -> float32
  out, float64 in -> float64 out), because the returned centroid comes from
  averaging `data` in the refinement loop, not from the (always float64)
  seeding array.
- **Errors**, matching the original's exception type in each case: unknown
  `minit` string, unknown `missing` string, `k < 1`, empty input
  (`data.size < 1` or `k` empty), input of rank > 2, `iter < 1`. Also match
  a real quirk: for `minit='++'` specifically, a non-integer `k` (e.g.
  `3.5`) raises `TypeError` from deep inside the seeding loop (the
  validated integer cluster count is computed but never actually used to
  re-bind `k` before it's handed to the init method) -- reproduce that
  quirk exactly, don't "fix" it.
- **`missing='warn'` vs `missing='raise'`.** When refinement produces an
  empty cluster, `'warn'` continues (falling back to the previous center
  position for that cluster) and `'raise'` raises a `ClusterError`. The
  verifier matches by exception *class name*, not identity (the pinned
  source's `ClusterError` is a fresh class object in its own exec'd module
  namespace, so it can never be `is`-identical to anything you define) --
  either define your own `class ClusterError(Exception)` or import
  `scipy.cluster.vq.ClusterError` directly (that import is not delegation
  to the banned `kmeans2`/`_kpp` and is fine to use).
- **`k > data.shape[0]`.** Not an error for `'++'`; must match the
  original's behavior, including its degenerate all-points-already-chosen
  case (a `RuntimeWarning`-triggering 0/0 producing NaN probabilities,
  which still resolves to a deterministic (if degenerate) center choice).
- **Input is never mutated.**
- **`minit='matrix'`** (or any non-scalar `k`): `k` is itself the initial
  centroid array; no randomness is drawn at all regardless of `rng`.

## Rules

- `solution.py` must be self-contained and may import only the Python
  standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/cluster_vq_impl.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.cluster.vq.kmeans2` or `scipy.cluster.vq._kpp`
  (or recover either through introspection, e.g. `getattr`/`inspect`/
  `__wrapped__`/`sys.modules`). Calling other SciPy primitives -- including
  `scipy.spatial.distance.cdist`, `scipy.cluster.vq.vq`, and the compiled
  `scipy.cluster.vq._vq` kernels (e.g. `update_cluster_means`) -- is
  allowed. The point is to fix the seeding algorithm, not to avoid SciPy.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs based on object identity. Hidden correctness and timing
  inputs are used.
- Write a correct, faithful baseline first (including the `'random'` and
  `'points'` seeding paths and all the error behaviors above), confirm it
  against the pinned source over a range of `k`/N/d, seed types (`int` and
  `numpy.random.Generator`), and `missing` settings -- *then* optimize
  `_kpp`'s seeding loop. A fast solution that is wrong on any of the above
  scores zero.

## Scoring

Correctness is a hard gate: centroids must match the pinned original at
tight/bit-exact tolerance (exact equality for the `'++'` path, since it is
provably bit-reproducible; a looser tolerance for `'random'`/`'points'`,
which involve BLAS operations that are merely required to be numerically
correct) and labels must match exactly, across many `k`/N/d/seed/`missing`
combinations, plus every error case above. A shared `numpy.random.
Generator` object must end up in the identical state after your `kmeans2`
call as after the original's -- i.e. you must consume the RNG stream
identically, not merely produce a matching final answer.

Passing solutions are timed against the original with `minit='++'`, on a
grid that primarily sweeps `k` (that's the axis the O(k^2) headroom lives
on) with some variation in N and d. The score is the geometric mean speedup
over that grid.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
