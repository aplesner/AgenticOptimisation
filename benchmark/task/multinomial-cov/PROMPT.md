# Task: make `scipy.stats.multinomial.cov` fast

`/workspace/multivariate.py` is a pinned copy of SciPy's
`scipy/stats/_multivariate.py`. The target is
`multinomial_gen.cov(self, n, p)` around line 4130. Read its parameter helpers
and invalid-input behavior before changing the implementation.

Create `/workspace/solution.py` containing one top-level function:

```python
def cov(n, p):
    ...
```

It must behave like `scipy.stats.multinomial.cov(n, p)` from the pinned source,
including NumPy broadcasting, output shape and dtype, and `NaN` results for
invalid parameters.
Neither input may be mutated.

Optimize for batches of distributions and category counts from 2 into the
thousands. The output has shape `broadcast_batch_shape + (categories,
categories)` and can be large, so runtime and temporary memory both matter.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import `/workspace/multivariate.py` or any sibling file from the final
  solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.stats.multinomial.cov` (or recover/call that target
  through introspection). Calling other ordinary NumPy/SciPy primitives is
  allowed.
- Do not specialize for a disclosed benchmark shape, inspect caller state, or
  cache outputs based on object identity. Hidden correctness and timing shapes
  are used.
- Test your implementation against the pinned source over scalar and batched
  inputs, valid and invalid probabilities, integer and floating `n`, and
  several category counts.

## Scoring

Correctness is a hard gate. The verifier compares values, shapes, dtypes,
exceptions, input immutability, and broadcast behavior against the pinned
implementation. Passing solutions are timed against the original on identical
inputs. The score is the geometric mean speedup over a grid of batch sizes and
category counts. Peak memory will be added to this task after the pilot.

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
