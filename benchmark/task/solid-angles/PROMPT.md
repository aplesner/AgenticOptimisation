# Task: make `scipy.spatial._spherical_voronoi.calculate_solid_angles` fast

`/workspace/spatial_spherical_voronoi.py` is a pinned copy of SciPy's
`scipy/spatial/_spherical_voronoi.py`. The target is the module-level
function `calculate_solid_angles(R)`, used internally by `SphericalVoronoi`
to compute the area of each spherical polygon region (it is called once per
triangle in the region's fan triangulation). It is a private module
function — not part of the public `scipy.spatial` API — so read its exact
body and docstring in the pinned file before changing anything; the contract
below states its signature and semantics precisely so there is no ambiguity
about what you are reimplementing.

## The contract

`R` is an array of shape `(N, 3, 3)`: `N` plane triangles, each given as 3
row vectors `R[k, 0]`, `R[k, 1]`, `R[k, 2]` in `R^3`. The docstring's stated
assumption is that these are **unit vectors** (points on the unit sphere,
viewed from its center) — real callers only ever pass unit vectors, and your
solution does not need to handle or correct for non-unit input, but it also
must not *assume* anything beyond what the formula itself uses (i.e. do not
silently renormalize — just reproduce the same arithmetic on whatever `R`
you are given, exactly as the pinned function does).

For each triangle `k`, letting `r0, r1, r2 = R[k, 0], R[k, 1], R[k, 2]`, the
result is:

```
numerator   = det([r0, r1, r2])      # the 3x3 matrix with rows r0, r1, r2
denominator = 1 + r0.r1 + r1.r2 + r2.r0
result[k]   = abs(2 * arctan2(numerator, denominator))
```

`N` may be `0` (return an empty array). Preserve the input floating dtype
(a `float32` input returns `float32`; `float64` returns `float64`); numpy's
usual type promotion from the arithmetic above is exactly what determines
this, so a direct-enough port will get this right without special-casing.

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def calculate_solid_angles(R):
    ...
```

- **Values**: match the pinned implementation to within `1e-9` relative /
  `1e-12` absolute tolerance. Both the pinned code and any correct
  reimplementation are ultimately computing the same triple product and dot
  products in a different order, so there is no numerical excuse for
  anything looser.
- Use `np.arctan2` (or equivalent) for the final step so that degenerate
  triangles (`numerator == 0`, i.e. a coplanar/degenerate `[r0, r1, r2]`)
  land in the same branch of `arctan2` as the pinned code, including when
  `denominator` is negative (where the pinned code returns `2*pi`, not `0`).

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/spatial_spherical_voronoi.py` or any sibling file
  from the final solution. The verifier copies `solution.py` alone before
  importing it.
- Do not delegate to `calculate_solid_angles` (the pinned copy's, or the
  installed scipy's private `scipy.spatial._spherical_voronoi` module's), or
  recover/call it through introspection, `getattr` tricks, dynamically
  importing the private module that defines it, reading its source at
  runtime, `SphericalVoronoi` instance internals, etc. Calling other ordinary
  NumPy/SciPy primitives (`np.linalg.det`, `np.cross`, `np.einsum`, plain
  array arithmetic, ...) is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `R`. Hidden correctness and timing
  values are used.
- Test your implementation against the pinned source across small edge cases
  (`N = 0, 1, 2`), degenerate triangles, and a moderate batch, before
  calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values, shapes, and dtypes
against the pinned implementation over a grid including `N=0`, small `N`,
degenerate/coplanar triangles, near-antipodal configurations, non-unit-norm
input, `float32` and `float64` dtypes, and moderate-to-large random batches.
It also checks that the solution does not simply call
`calculate_solid_angles`.

Passing solutions are timed against the original on identical inputs, over a
grid of `N` spanning several orders of magnitude, plus an unscored guard case
at very small `N` (little to no speedup is available there — the fixed
per-call cost dominates at that scale for any implementation). The score is
the geometric mean speedup over the scored cases.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
