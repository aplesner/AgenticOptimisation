# Task: make `scipy.spatial.KDTree.sparse_distance_matrix` fast

`/workspace/spatial_kdtree.py` is a pinned copy of SciPy's
`scipy/spatial/_kdtree.py`. It defines the `KDTree` class, a thin Python
subclass of the compiled `cKDTree`. The target is its method:

```python
def sparse_distance_matrix(self, other, max_distance, p=2.0, output_type='dok_matrix'):
    ...
```

Read the pinned file's `sparse_distance_matrix` and its docstring in full.
Its body is a single line that forwards to the compiled base class, so there
is no Python algorithm here to port — you are told the exact contract below
instead, and you reimplement an *equivalent* computation using whatever
legal building blocks get you there fastest.

## The contract

`self`/`other` are both `KDTree` instances (each wrapping a set of points in
`R^m`, m fixed per pair). For every pair `(i, j)` with `i` an index into
`self.data` and `j` an index into `other.data`, let `d(i, j)` be the
Minkowski `p`-distance between `self.data[i]` and `other.data[j]`. The method
returns the sparse set of pairs with `d(i, j) <= max_distance` (pairs whose
distance exceeds `max_distance` are simply absent — there is nothing "zero"
to represent for them, no matrix cell to actually write). Pairs with distance
*exactly* `max_distance` are included. `max_distance` is a non-negative
float; `max_distance=0` keeps only exactly-coincident pairs (distance exactly
`0.0`), which do occur in real data (duplicate sensor readings, repeated
sample points, snapped-to-grid coordinates, ...) — do not assume they can't
happen. `p` follows the usual `scipy.spatial` convention: any float `>= 1`,
including `p=1`, `p=2` (the default), and `p=float('inf')`.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def sparse_distance_matrix(tree1, tree2, max_distance, p=2.0):
    ...
```

- `tree1`, `tree2` are already-constructed `KDTree` instances (built by the
  caller before your function is ever invoked). **Tree construction is never
  part of what is measured or scored** — you receive fully-built trees, and
  you should not reconstruct, rebuild, or copy them.
- Return a plain Python `dict` (exactly `type(result) is dict`, not a
  subclass, not a sparse matrix) mapping `(i, j)` — plain Python `int`s — to
  the `p`-distance between them (a plain Python `float`), for every pair with
  distance `<= max_distance`. There is nothing to deduplicate in a correct
  result: each `(i, j)` pair is structurally unique.
- Either tree may have zero points; the result is then `{}`.
- `self`/`other` in the contract above map onto `tree1`/`tree2`.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/spatial_kdtree.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `KDTree.sparse_distance_matrix` (the pinned copy's or
  the installed scipy's) in a way that reproduces the exact behavior under
  test. Concretely:
  - Calling `<tree>.sparse_distance_matrix(...)` with `output_type` left at
    its default, or explicitly set to `'dok_matrix'`, `'dok_array'`, or
    `'dict'`, is a hard fail.
  - Calling it with `output_type='coo_array'`, `'coo_matrix'`, or `'ndarray'`
    is allowed, but you must still assemble the returned `dict` yourself —
    that call alone does not satisfy the contract above.
  - Recovering the method via `getattr`, storing a bound/unbound reference to
    it, introspection, reading its source at runtime, etc. is also a hard
    fail.
  - Any other public method of `KDTree`/`cKDTree` — `query_ball_tree`,
    `query_ball_point`, `query_pairs`, `count_neighbors`, `query`, direct
    access to `tree1.data`/`tree2.data`, ... — is unrestricted.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on tree identity. Hidden correctness and timing values
  are used.
- Test your implementation against the pinned source across small edge cases
  (0, 1, and 2 points per side; unequal tree sizes; `max_distance=0`;
  coincident/duplicate points; all three of `p=1`, `p=2`, `p=inf`), before
  calling it done.

## Scoring

Correctness is a hard gate. The verifier compares your returned `dict`
against the reference's for exact key-set equality and close (`~1e-9`
relative) values, across a broad grid: empty trees, tiny trees, unequal tree
sizes, `max_distance=0` with and without coincident/duplicate points (both
across the two trees and within one tree), dense and sparse neighborhoods,
2-D/3-D/5-D points, and all three of `p=1`, `p=2`, `p=inf`. It also runs the
anti-delegation checks above.

Passing solutions are timed against `tree1.sparse_distance_matrix(tree2,
max_distance, p=p)` (the default `output_type`) on identical, already-built
trees, over a grid of point counts at a fixed interaction radius, plus an
unscored guard case with an empty result set (little to no speedup is
available there). The score is the geometric mean speedup over the scored
cases.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
