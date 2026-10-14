# Task: make `scipy.cluster.hierarchy.cut_tree` fast

`/workspace/cluster_hierarchy_impl.py` is a pinned copy of SciPy's
`scipy/cluster/hierarchy/_hierarchy_impl.py` (scipy 1.18.0). The target is the
public function `cut_tree(Z, n_clusters=None, height=None)` at line 1211.

Two stacked mechanisms make it slow. `_order_cluster_tree` (line 1182) walks
the tree and builds a by-distance-sorted node list with
`bisect.insort_left(nodes, node)` at line 1204 — inserting into a plain
Python list is O(n) per call, and it's called once per internal node, so this
alone is O(n^2). Separately, `cut_tree`'s own loop (starting line 1285) calls
`node.pre_order()` (line 1286) on every one of the n-1 internal nodes, and
each call re-walks that node's *entire* subtree from scratch — see
`ClusterNode.pre_order` at line 1115. Read both functions, `pre_order`, and
`to_tree` (line 1299, which `_order_cluster_tree` calls to build the tree in
the first place) before changing anything. Line numbers in comments and
docs elsewhere can drift between SciPy versions — trust what you read in this
pinned file over any cited line number, including the ones above.

Create `/workspace/solution.py` containing one top-level function:

```python
def cut_tree(Z, n_clusters=None, height=None):
    ...
```

It must behave exactly like `scipy.cluster.hierarchy.cut_tree(Z, n_clusters,
height)` from the pinned source, including:

- the correct output shape for every combination of `n_clusters`/`height`
  being `None`, a scalar, or an array_like, and for neither being given
  (the default full cut tree);
- **the exact same integer cluster-label array, element for element** — not
  merely an equivalent partition of points into groups. `cut_tree`'s labeling
  convention (which integer names which cluster at each cut, and how labels
  get renumbered as clusters merge) is arbitrary but fully deterministic, and
  the verifier compares label arrays against the pinned original entry by
  entry. A solution that recovers the right *grouping* of points but assigns
  different integer labels to the groups is scored WRONG — this is the
  single easiest way for an otherwise-correct rewrite to fail. Read the
  renumbering step at the end of `cut_tree`'s loop (`this_group[idx] =
  xp.min(...)`, then `this_group[this_group > xp.max(...)] -= 1`) carefully
  and reproduce its exact numbering, not just its exact partition;
- the same behavior on invalid input, e.g. raising when both `n_clusters` and
  `height` are given.

`Z` is a linkage matrix (as returned by `scipy.cluster.hierarchy.linkage`),
not raw observation data. You may call `linkage` itself, or any other
ordinary SciPy/NumPy primitive, freely — both to build your own test inputs
and as part of your solution's implementation.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/cluster_hierarchy_impl.py` or any sibling file
  from the final solution. The verifier copies `solution.py` alone, into a
  directory with nothing else in it, before importing it.
- Do not delegate to `scipy.cluster.hierarchy.cut_tree`, and do not recover
  or call that target through introspection (`getattr` tricks, walking
  `sys.modules`, `__wrapped__`, etc.). Calling other ordinary SciPy/NumPy
  primitives — including `scipy.cluster.hierarchy.linkage`, `to_tree`, or
  `is_valid_linkage` — is allowed and encouraged where useful.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs based on object identity. Hidden correctness and timing
  inputs are used.
- Test your implementation against the pinned source over several `n`,
  several linkage methods and metrics (tree shape varies a lot with these:
  chained/skewed trees vs. balanced trees stress the target's O(n^2)
  behavior very differently), `n_clusters` as scalar and array, `height` as
  scalar and array, the default (neither) case, and invalid input.

## Scoring

Correctness is a hard gate: exact integer array equality (both values and
shape) against the pinned implementation over a broad grid of `n`, linkage
methods/metrics, and cut specifications, plus matching exceptions on invalid
input. Only solutions that pass are timed.

Passing solutions are timed against the pinned original on identical,
pre-built linkage matrices — generating those matrices (via `linkage()`) is
never part of the timed region, only the `cut_tree` call itself is. The score
is the geometric mean speedup over a grid of `n` and cut specifications.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
