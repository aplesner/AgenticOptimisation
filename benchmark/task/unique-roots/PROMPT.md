# Task: make `scipy.signal.unique_roots` fast

`/workspace/signaltools.py` is a pinned copy of SciPy's
`scipy/signal/_signaltools.py`. The target is the module-level function
`unique_roots(p, tol=1e-3, rtype='min')`. Read it in full before changing
anything.

## The mechanism

`unique_roots` groups a 1-D array of (possibly complex) roots into clusters
of mutually-nearby values and reduces each cluster to a single representative
root plus a multiplicity count. The pinned implementation:

```python
p = np.asarray(p)
points = np.empty((len(p), 2))
points[:, 0] = np.real(p)
points[:, 1] = np.imag(p)
tree = cKDTree(points)

p_unique = []
p_multiplicity = []
used = np.zeros(len(p), dtype=bool)
for i in range(len(p)):
    if used[i]:
        continue
    group = tree.query_ball_point(points[i], tol)
    group = [x for x in group if not used[x]]
    p_unique.append(reduce(p[group]))
    p_multiplicity.append(len(group))
    used[group] = True

return np.asarray(p_unique), np.asarray(p_multiplicity)
```

The KD-tree is built once, up front, over all `len(p)` points. The cost is in
the Python `for` loop after that: it makes one `tree.query_ball_point` call
*per unprocessed root* (not batched across roots), and on every iteration
does a Python-level list comprehension to filter already-used indices out of
that call's result, then two more NumPy calls (`p[group]`, `used[group] =
True`) using fancy indexing on small index lists. `reduce` is one of
`np.max`, `np.min`, or `np.mean`, selected once up front from `rtype`.

**Exact grouping semantics matter and are not the obvious ones.** A "group"
for representative index `i` is defined as *all currently-unused points
within `tol` of point `i`* — a single query centered on `i`, not a
transitive closure. If `a` is within `tol` of `b`, and `b` is within `tol` of
`c`, but `a` is *not* within `tol` of `c`, and `a` is processed first, the
pinned code puts `a` and `b` in one group and leaves `c` to start its own
group later — it does **not** merge `a`, `b`, and `c` into one cluster the
way a connected-components / single-linkage clustering routine would. Which
roots end up in which group is therefore a function of the **input order**
of `p`, not just the pairwise distances. Any reimplementation — however it
finds nearby points — must reproduce this specific, order-dependent,
non-transitive grouping rule exactly, not a transitive-closure
approximation of it.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def unique_roots(p, tol=1e-3, rtype='min'):
    ...
```

It must behave like `scipy.signal.unique_roots(p, tol=tol, rtype=rtype)`
from the pinned source:

- **Grouping**: exactly the order-dependent, non-transitive rule described
  above — process roots in the order they appear in `p`; each not-yet-used
  root starts a new group consisting of itself and every not-yet-used root
  within `tol` of it (Euclidean distance in the `(real, imag)` plane);
  those roots are then marked used and never considered again.
- **`rtype`**: one of `'max'`, `'maximum'`, `'min'`, `'minimum'`, `'avg'`,
  `'mean'`. `'max'`/`'maximum'` and `'min'`/`'minimum'` pick an *actual
  element* of the group (compared by real part first, then imaginary part
  for complex input) — match those exactly (bit-for-bit; no arithmetic is
  involved in selecting them). `'avg'`/`'mean'` returns the group's mean,
  which only needs to match to floating-point tolerance. An `rtype` outside
  this set must raise the same exception type as the pinned code.
- **Returns**: a 2-tuple `(roots, multiplicity)`. `roots` has the same
  dtype as the (possibly promoted) input — real input stays real
  (`float64`), complex input stays complex (`complex128`). `multiplicity`
  holds the group sizes; match the pinned output's dtype exactly, including
  its edge case for empty input (see below).
- **Empty input**: `p` of length 0 returns two empty arrays; match their
  dtypes to the pinned code's (this is a real edge case worth checking
  directly against the pinned source rather than assuming — it is not what
  you'd get from `np.asarray([])` composed the "obvious" way for both
  outputs).
- **All-identical input**: every element within `tol` of every other must
  collapse into a single group with multiplicity equal to the input length.
- **Plain Python list input** (not just `ndarray`) must work, matching
  `np.asarray(p)`'s behavior.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signaltools.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.signal.unique_roots` (or recover/call that
  target through introspection, `getattr` tricks, reaching into
  `scipy.signal._signaltools`, reading its source at runtime, etc.). Calling
  other ordinary NumPy/SciPy primitives — including `scipy.spatial.cKDTree`
  and any of its methods, `np.unique`, sorting, set/graph data structures,
  and so on — is allowed and encouraged.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `p`. Hidden correctness and timing
  inputs are used.
- Test your implementation against the pinned source across small edge cases
  (empty input, a single root, all-identical roots), all three `rtype`
  families, real and complex input, and root sets with varying amounts of
  clustering, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (exact
element-identity for `'max'`/`'min'`, floating-point tolerance for `'avg'`),
dtypes, shapes, and exception behavior against the pinned implementation
over a broad grid, including inputs specifically constructed to distinguish
the pinned code's order-dependent grouping rule from a transitive-closure
approximation of it. It also checks that the solution does not simply call
`scipy.signal.unique_roots`.

Passing solutions are timed against the original on root sets of varying
size. The realistic common case for this function — a set of roots that are
mostly distinct, with only occasional near-duplicates or repeated poles —
makes up most of the scored grid; a heavily-clustered case is also measured
(not scored into the main geomean, but reported) to catch solutions that
only work well when nearly everything collapses into one group.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
