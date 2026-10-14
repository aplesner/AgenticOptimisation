# Task: make `scipy.stats.studentized_range`'s `ppf`/`cdf` fast

`/workspace/stats_continuous_distns.py` is a pinned copy of SciPy's
`scipy/stats/_continuous_distns.py`. The target is
`studentized_range_gen`'s `cdf`/`ppf`, i.e. `scipy.stats.studentized_range.cdf`
and `.ppf`. Find `class studentized_range_gen(rv_continuous)` and read it.
`/workspace/stats_distn_infrastructure.py` (a pinned copy of
`scipy/stats/_distn_infrastructure.py`) is included too, so you can read the
generic machinery it relies on — you don't need to modify it.

The class defines `_cdf` but **not** `_ppf`:

```python
def _cdf(self, x, k, df):
    def _single_cdf(q, k, df):
        if df < 100000:
            cython_symbol = '_studentized_range_cdf'
            ...
            ranges = [(-np.inf, np.inf), (0, np.inf)]
        else:
            cython_symbol = '_studentized_range_cdf_asymptotic'
            ...
            ranges = [(-np.inf, np.inf)]
        llc = LowLevelCallable.from_cython(_stats, cython_symbol, usr_data)
        opts = dict(epsabs=1e-11, epsrel=1e-12)
        return integrate.nquad(llc, ranges=ranges, opts=opts)[0]
    ufunc = np.frompyfunc(_single_cdf, 3, 1)
    ...
```

For `df < 100,000` (essentially all real usage — this is the class
docstring's own documented threshold, see the note there about an
"asymptotic approximation" above it) each `cdf` evaluation is one *nested,
adaptive, two-dimensional* numerical integral (`integrate.nquad` recursing
into `integrate.quad` in each dimension), evaluated independently for every
element of `x` via `np.frompyfunc`. `ppf` is not overridden at all — it comes
entirely from the generic `rv_continuous` machinery in
`stats_distn_infrastructure.py`: for each element, it brackets a root and
calls `scipy.optimize.brentq` on `self.cdf(x, k, df) - q`, i.e. it re-runs
that whole nested integral once per bisection step, through the public
`.cdf()` dispatch (broadcasting, `_argcheck`, etc.) on top. The class's own
docstring calls `rvs` (which is `ppf(uniform())`) "very slow" for exactly
this reason.

The double integral's mathematical form (given in the class docstring) is

```
F(x; k, nu) = C(k, nu) * ∫_0^∞ ∫_{-∞}^∞  s^(nu-1) e^(-nu s²/2) φ(z) [Φ(sx+z) - Φ(z)]^(k-1)  dz ds
```

for `df = nu < 100,000`, where `φ`/`Φ` are the standard normal pdf/cdf and
`C(k, nu)` is a closed-form constant. Above `df = 100,000` scipy uses a
different, much cheaper single-integral asymptotic formula (the `nu -> ∞`
limit) — read the branch in the pinned file.

Create `/workspace/solution.py` containing two top-level functions with
exactly these signatures:

```python
def cdf(x, k, df):
    ...

def ppf(q, k, df):
    ...
```

Both must behave like `scipy.stats.studentized_range.cdf(x, k, df)` /
`.ppf(q, k, df)` from the pinned source (no `loc`/`scale` — fixed at their
defaults 0 and 1):

- **Broadcasting**: the value argument (`x` or `q`), `k`, and `df` broadcast
  together exactly like NumPy/scipy. Scalar-scalar-scalar -> shape `()`;
  array combinations -> the broadcast shape. dtype is always `float64`.
- **Domain**: `k > 1` and `df > 0` are required; outside that, `nan`
  (elementwise, matching scipy's `_argcheck` failure behavior).
- **`cdf` edges**: `x < 0` -> `0.0`. Large `x` -> `1.0`.
- **`ppf` edges**: `q < 0` or `q > 1` -> `nan`. `q == 0` -> `0.0` (the
  support's lower bound). `q == 1` -> `+inf`.
- **The `df >= 100,000` branch** must dispatch correctly and match the
  pinned original there too — it is a real, documented code path, not an
  edge case you can ignore.
- **Tolerance**: `allclose` against the pinned implementation's value
  (`rtol=1e-4, atol=1e-5`; nan/inf placement must match exactly). This is a
  numerical integration target, not exact-integer — see the verifier's
  comments for how that tolerance was chosen.

## Rules

- The submitted `solution.py` must be self-contained and may import only the
  Python standard library, NumPy, SciPy, or CPU Torch.
- Do not import either pinned file or any sibling file from the final
  solution. The verifier copies `solution.py` alone before importing it.
- Do not delegate to `scipy.stats.studentized_range` (its `ppf`, `cdf`,
  `pdf`, `sf`, `isf`, `rvs`, or constructing a fresh instance of
  `studentized_range_gen`), and do not recover it through introspection,
  `getattr` tricks, reading its source at runtime, etc. Calling other
  ordinary NumPy/SciPy primitives (`scipy.special.erf`/`ndtr`, `scipy.special
  .gammaln`, `numpy.polynomial.legendre`, `scipy.optimize.brentq`,
  `scipy.integrate.*`, ...) is allowed.
- Do not special-case a disclosed benchmark shape, inspect caller state, or
  cache outputs keyed on the identity of `x`/`q`/`k`/`df`. Hidden correctness
  and timing values are used.
- Check your implementation against the pinned source across the edge cases,
  several `(k, df)` combinations including the `df >= 100,000` branch, and a
  range of `x`/`q`, before calling it done.

## Scoring

Correctness is a hard gate, checked as described above over a grid of `x`/
`q`, `k`, and `df` (including the asymptotic branch and the edge cases). It
also checks that the solution does not simply call
`scipy.stats.studentized_range`.

Passing solutions are timed against the pinned original on identical
inputs. Each timed case evaluates `cdf` or `ppf` on a *batch of distinct
`(k, df)` shape-parameter combinations* at once (e.g. building a table of
Tukey HSD critical values or p-values across many group-count/error-df
combinations — exactly how such tables are produced) — the number of
combinations grows across cases from a single lookup up into the dozens for
`ppf`, and into the hundreds for `cdf`. The score is the geometric mean
speedup over the cases marked scored (a `df >= 100,000` case is measured and
reported but excluded from the score, since scipy is already fast there).

Your submission is scored on Linux with python 3.12, numpy 2.4.1, scipy
1.18.0 and CPU torch, on 4 cores. The agent phase may run somewhere else,
so do not depend on anything specific to the machine you are working on.

There is no time or token budget. Work until you are satisfied that the
implementation is correct and as fast as you can make it, then stop.
Whatever valid `/workspace/solution.py` exists at that point is the
submission.
