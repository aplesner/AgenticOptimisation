# Task: make `scipy.signal.lsim` fast

`/workspace/signal_ltisys.py` is a pinned copy of SciPy's `scipy/signal/_ltisys.py`.
The target is the module-level function
`lsim(system, U, T, X0=None, interp=True)`. Read it in full before changing
anything, in particular the `no_input` branch, the `interp` branch, and the
per-step loops inside them.

## System representation — required contract

`lsim` normally accepts `system` in several forms: an `lti` instance, a
2-tuple `(num, den)`, a 3-tuple `(zeros, poles, gain)`, or a 4-tuple
`(A, B, C, D)` — see the pinned `lti.__new__` for the dispatch. **This task
only requires the 4-tuple state-space form.** `solution.py`'s `lsim` will
only ever be called with `system` as a length-4 sequence of array_likes
`(A, B, C, D)` (real-valued `float64`, already 2-D or trivially broadcastable
to 2-D, as `abcd_normalize` would produce). You do not need to handle `lti`
instances, transfer-function tuples, zeros-poles-gain tuples, or complex-valued
system matrices — none of those are exercised by the verifier.

## The mechanism

Given the state-space system, `lsim`:

1. Builds the initial state `xout[0]` (either `X0` directly when `T[0] == 0`,
   or `X0` advanced forward from time 0 to `T[0]` via a single `linalg.expm`
   call when the requested start time is nonzero).
2. If the input is identically zero (`U is None`, `U == 0`, or `not
   np.any(U)`), advances the state with a single one-time `linalg.expm` call
   and then a **Python `for` loop over `n_steps`** doing `xout[i] =
   xout[i-1] @ expAT_dt` — one small matrix-vector product per iteration.
3. Otherwise (nonzero input), it builds one (`interp=False`) or two
   (`interp=True`) discrete transition matrices with a single one-time
   `linalg.expm` call on an augmented block matrix, then runs a **Python
   `for` loop over `n_steps`** doing `xout[i] = xout[i-1] @ Ad + ...` — again
   one or two small matrix-vector products per iteration.

The one-time `expm` call's cost depends only on the number of states and is
paid once regardless of how many time samples there are. The `for` loop's
cost is paid once *per time sample*, and for realistic state-space systems
(a handful of states, feeding a long time series) that loop — pure Python,
iterating a small matrix-vector product one time step at a time — is where
the wall-clock time actually goes.

## Your task

Create `/workspace/solution.py` containing one top-level function with
exactly this signature:

```python
def lsim(system, U, T, X0=None, interp=True):
    ...
```

It must behave like `scipy.signal.lsim(system, U, T, X0=X0, interp=interp)`
from the pinned source, for `system` given as the 4-tuple `(A, B, C, D)`
described above.

- **Inputs**: `A` is `(n, n)`, `B` is `(n, m)`, `C` is `(p, n)`, `D` is
  `(p, m)` (or broadcastable scalars/1-D arrays, exactly as `abcd_normalize`
  accepts — you may assume the pinned `abcd_normalize`/`StateSpace`
  conventions for shape normalization, since state-space construction itself
  is not the optimization target). `T` is a 1-D array of nondecreasing,
  equally spaced, nonnegative time points. `U` is `None`, `0`, a scalar, a
  1-D array of length `len(T)` (single input), or a 2-D array of shape
  `(len(T), m)`.
- **Return value**: the 3-tuple `(T, yout, xout)`, matching the pinned
  code's shapes exactly, including its `np.squeeze` calls on `yout` and
  `xout` (so, e.g., a single-output system collapses `yout` to 1-D, and
  `n_steps == 1` collapses `xout` further).
- **Values**: match the pinned implementation to the tolerance stated under
  Scoring, for every branch: zero and nonzero input, `T[0] == 0` and
  `T[0] > 0`, `interp=True` and `interp=False`, `n_steps == 1`, single- and
  multi-input systems, single- and multi-output systems, and `X0` given or
  omitted.
- **Error behavior**: raise the same exception type as the pinned code for:
  `T` not rank-1, `T[0] < 0`, `T` not equally spaced (within the pinned
  code's `np.allclose` check), `U` with the wrong number of rows, and `U`
  with the wrong number of columns for the system's input count.
- The correctness grid also includes state matrices `A` with repeated or
  near-repeated eigenvalues (defective or near-defective systems). Your
  solution must match the pinned reference within tolerance on these too —
  do not assume `A` has a well-conditioned eigenbasis.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/signal_ltisys.py` or any sibling file from the final
  solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.signal.lsim` (or recover/call that target through
  introspection, `getattr` tricks, reaching into `scipy.signal._ltisys`,
  reading its source at runtime, etc.). Calling other ordinary NumPy/SciPy
  primitives — `scipy.linalg.expm`, `scipy.linalg.eig`, `scipy.signal.lfilter`,
  `scipy.signal.StateSpace`, matrix multiplication, and so on — is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `system`, `U`, or `T`. Hidden
  correctness and timing values are used.
- Test your implementation against the pinned source across small edge cases
  (`n_steps == 1`, zero input, `T[0] > 0`), a mid-size grid, both `interp`
  settings, and multi-input/multi-output systems, before calling it done.

## Scoring

Correctness is a hard gate. The verifier compares values (to the tolerance
below), shapes, dtypes, and exception behavior against the pinned
implementation over a broad grid of state-space systems and `lsim` keyword
combinations, including at least one system with a defective state matrix.
Tolerance: `rtol=1e-6, atol=1e-8` (looser than exact-integer tasks — the
pinned computation itself goes through `linalg.expm`). It also checks that
the solution does not simply call `scipy.signal.lsim`.

Passing solutions are timed against the original on state-space systems with
a small, realistic number of states and a long time grid — the regime in
which `lsim` is actually used in practice (control-engineering models tend to
have a handful of states; the time axis is what actually gets long). At least
one case with a much larger number of states is also measured (not scored
into the main geomean, but reported) so a solution that only gets fast on
tiny systems doesn't look artificially strong.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
