# Task: make `scipy.sparse.linalg.expm` fast

`/workspace/sparse_matfuncs.py` is a pinned copy of SciPy's
`scipy/sparse/linalg/_matfuncs.py`. The target is the module-level function
`expm(A)`. Read the whole file before changing anything, in particular
`expm`, `_expm`, `_ExpmPadeHelper`, `_solve_P_Q`, and `_fragment_2_1`.

## The mechanism

`expm(A)` computes the matrix exponential via a scaling-and-squaring Pade
approximation (Al-Mohy & Higham, 2009). `_expm`:

1. Handles the `(0, 0)` and `(1, 1)` shapes as trivial special cases, and
   casts non-floating-point input to `float`.
2. Detects whether `A` is upper triangular (`_is_upper_triangular`).
3. Builds a `_ExpmPadeHelper`, which lazily computes powers of `A`
   (`A^2`, `A^4`, ...) and one-norm estimates to pick a Pade order (3, 5, 7,
   9, or 13) and, for order 13, a number of scaling stages `s`.
4. Forms the Pade numerator/denominator matrices `U`, `V` for the chosen
   order, then `P = U + V`, `Q = -U + V`, and calls `_solve_P_Q(U, V,
   structure)`, which solves `Q @ X = P` for `X` — via
   `scipy.sparse.linalg.spsolve` when `U`/`V` are sparse (which they are
   whenever `A` is sparse), via `scipy.linalg.solve` for dense unstructured
   input, or via `scipy.linalg.solve_triangular` for dense
   upper-triangular input.
5. If the chosen order was 13:
   - When `A` is upper triangular, `_fragment_2_1(X, A, s)` is called: a
     Python loop over the `s` scaling stages, each doing one matrix product
     `X = X.dot(X)` followed by two Python `for k in range(n)` loops that
     overwrite `X`'s diagonal and first superdiagonal with values from
     explicit closed-form expressions (`_eq_10_42`/`_exp_sinch`), rather
     than trusting the squaring to get those entries right numerically.
   - Otherwise, `X` is squared `s` more times by repeated `X.dot(X)`.

`A` here is a SciPy sparse array or sparse matrix (any of the common
formats). Profile before deciding where to spend your effort — do not
assume the first thing that looks expensive by inspection (the explicit
`for k in range(n)` loops in `_fragment_2_1`) actually dominates wall time
for realistic sparse inputs; measure it.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def expm(A):
    ...
```

It must behave like `scipy.sparse.linalg.expm(A)` from the pinned source:

- **Scope**: `A` is a square SciPy sparse array or sparse matrix — CSR, CSC,
  or an old-style `scipy.sparse.spmatrix` — real or complex, any numeric
  dtype (integer input must be handled like the pinned code handles it:
  cast to float before computing). Dense `ndarray` input is out of scope —
  you do not need to support it.
- **Return type**: sparse, in the *same* concrete class as the input (e.g.
  `csc_array` in, `csc_array` out) — the pinned code achieves this via
  `A.__class__(...)` for the trivial `(0,0)`/`(1,1)` cases, and the general
  path preserves format through the sparse arithmetic it does internally.
- **Shape**: `(n, n)`, same as the input. Non-square input raises the same
  exception the pinned code raises (`ValueError('expected a square
  matrix')`).
- **dtype**: `float64` for real input (including integer input, which gets
  cast), `complex128` if the input is complex.
- **Values**: matching to tight floating-point tolerance — not bit-for-bit,
  but the pinned algorithm is deterministic, so a solution computing the
  mathematically same Pade approximation and linear solve should match to
  something like 1e-13 relative, not merely "close in a visual sense."
- **Sparsity structure**: match the pinned result's explicit nonzero
  pattern (e.g. a triangular input's exponential has exact zeros in the
  positions the pinned code leaves as exact zeros — don't introduce
  spurious near-zero entries by, say, densifying and resparsifying without
  care for entries that are supposed to be exactly zero).

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/sparse_matfuncs.py` or any sibling file from the
  final solution. The verifier copies `solution.py` alone before importing
  it.
- Do not delegate to `scipy.sparse.linalg.expm`, its private implementation
  (`_expm`, `_ExpmPadeHelper`, `_solve_P_Q`, `_fragment_2_1`), or
  recover/call any of those through introspection, `getattr` tricks, reading
  their source at runtime, etc. Calling other ordinary NumPy/SciPy
  primitives — sparse-to-dense conversion, dense/sparse linear solves,
  `scipy.sparse.linalg.spsolve`, `scipy.sparse.linalg.onenormest`, sparse
  matrix powers, CPU Torch's batched linear algebra, and so on — is allowed
  and encouraged.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `A`. Hidden correctness and timing
  values are used.
- Test your implementation against the pinned source across small sparse
  matrices of varying density and structure (triangular and general, real
  and complex, several formats), the `(0,0)`/`(1,1)` edge cases, integer-
  dtype input, and the non-square error case, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (to tight
floating-point tolerance), shape, dtype, sparse format, and explicit
nonzero structure against the pinned implementation over a broad grid of
matrix sizes, densities, structures (triangular and general), dtypes
(real, complex, integer input), and sparse formats. It also checks that the
solution does not simply call `scipy.sparse.linalg.expm` or its private
helpers.

Passing solutions are timed against the original on sparse, upper
triangular matrices — a structured input class the pinned code itself
detects and branches on — over a grid of matrix sizes chosen to keep the
reference call in a measurable range. A tiny matrix is also measured as a
regression guard: it is reported but not scored into the main geometric
mean, to catch a solution that wins on the scored grid by breaking or
slowing everything else.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
