# SciPy candidate inventory

This directory tracks possible optimization tasks before we invest in a prompt,
input grid, and verifier for each one.

## First source snapshot

The initial inventory is deliberately limited to the source already pinned in
this repository:

- source: `original/multivariate.py`
- upstream location: `scipy/stats/_multivariate.py`
- length: 8,054 lines
- SHA-256: `9c4073ff8ed8d46628552431a0928be062d1e1c89203c2d7d0cbb17d5a7c202c`

The file exports 18 multivariate distribution objects. Its generator classes
define 78 public methods. Five belong to `vonmises_fisher`, leaving **73
non-vMF public methods**.

The frozen classes are not counted again: their methods normally delegate to
the same generator implementation. Likewise, private helpers are part of the
implementation context of a public task, not separate benchmark tasks.

## Screening result

| Disposition | Count | Meaning |
|---|---:|---|
| Tier A | **27** | Recommended first-wave targets with scalable work and plausible optimization headroom |
| Tier B | **21** | Viable controls/expansion targets, but likely backend-dominated, low-headroom, or expensive to verify |
| Exclude | **25** | Duplicate `pdf`/`pmf` wrappers, tiny formulas, slicing helpers, or redundant semantics |
| **Total reviewed** | **73** | Every non-vMF public generator method in the pinned file |

So this one source file gives **48 usable benchmark candidates**, of which
**27 are strong initial candidates**. This is a reviewed static screen, not a
claim that all 27 will produce speedups. Baseline calibration should remove
methods that cannot sustain a meaningful timing window or whose runtime is
almost entirely in a compiled dependency.

The complete accounting, source lines, rationale, and suggested verifier for
every method are in [`multivariate_candidates.csv`](multivariate_candidates.csv).
Regenerate and validate it with:

```bash
python3 benchmark/candidates/inventory_multivariate.py
python3 benchmark/candidates/inventory_multivariate.py --check
```

The script fails if the pinned source hash changes or if a public method is not
classified.

## Tier A candidates

### Continuous matrix distributions

- `scipy.stats.multivariate_normal.logpdf`
- `scipy.stats.multivariate_normal.fit`
- `scipy.stats.matrix_normal.logpdf`
- `scipy.stats.matrix_normal.rvs`
- `scipy.stats.matrix_t.logpdf`
- `scipy.stats.matrix_t.rvs`
- `scipy.stats.wishart.logpdf`
- `scipy.stats.wishart.rvs`
- `scipy.stats.invwishart.logpdf`
- `scipy.stats.invwishart.rvs`
- `scipy.stats.multivariate_t.logpdf`
- `scipy.stats.multivariate_t.rvs`

### Discrete multivariate distributions

- `scipy.stats.multinomial.logpmf`
- `scipy.stats.multinomial.cov`
- `scipy.stats.multinomial.entropy`
- `scipy.stats.multivariate_hypergeom.logpmf`
- `scipy.stats.multivariate_hypergeom.cov`
- `scipy.stats.random_table.logpmf`
- `scipy.stats.random_table.rvs`
- `scipy.stats.dirichlet_multinomial.logpmf`
- `scipy.stats.dirichlet_multinomial.cov`

### Structured and directional sampling

- `scipy.stats.special_ortho_group.rvs`
- `scipy.stats.ortho_group.rvs`
- `scipy.stats.random_correlation.rvs`
- `scipy.stats.unitary_group.rvs`
- `scipy.stats.uniform_direction.rvs`

### Dense summary construction

- `scipy.stats.dirichlet.cov`

## Suggested Laguna pilot

Do not begin with all 27 tasks. A useful first test of
`poolside/laguna-s-2.1` is a six-task panel that spans different implementation
patterns and verifier difficulty:

| Task | Why include it |
|---|---|
| `multinomial.cov` | Deterministic, exact verifier, visible Python diagonal loop |
| `multinomial.entropy` | Deterministic kernel whose work scales in trials and categories |
| `matrix_t.logpdf` | Dense matrix algebra and batching without a statistical verifier |
| `random_table.logpmf` | Discrete validation and reduction over large tables |
| `matrix_normal.rvs` | Moderate random-sampling task with clear moment checks |
| `random_correlation.rvs` | Hard custom algorithm with nested Python/Givens work |

This panel deliberately includes four deterministic tasks and two samplers. It
will tell us whether the generalized task interface works before statistical
verification becomes the dominant engineering cost.

## Rules for adding more SciPy files

A public method is a candidate when:

1. It has scalable work that can be calibrated to a stable CPU timing window.
2. Correctness can be checked independently over a broad generated input grid.
3. The candidate cannot win by returning a cached constant or handling only one
   benchmark shape.
4. Runtime is not primarily file I/O, network I/O, plotting, or an arbitrary
   user callback.
5. The method is not just `exp(logpdf)` or another wrapper around a task already
   represented.
6. Random methods can be checked for API/seed behavior and distributional
   correctness, not merely output shape.
7. The verifier can prevent delegation to the installed target function.

Future source snapshots should be inventoried separately by SciPy subpackage so
that counts remain tied to explicit files and hashes rather than to whichever
SciPy wheel happens to be installed locally.
