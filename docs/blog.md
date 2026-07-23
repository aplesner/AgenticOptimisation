# Can a coding agent make SciPy’s sampler faster?

*An agentic optimization benchmark built around the von Mises–Fisher distribution.*

> **Draft:** the structure, figures, and tables are in place; the prose is intentionally light. Reported timings use the full exclusive Slurm rerun on `arton10`.

The experiment is simple: give a coding agent SciPy’s implementation of one numerical routine, a fixed time budget, and a strict verifier. Ask it to return a single faster `solution.py`. A submission only receives a speed score after it passes interface and statistical checks.

For this first benchmark, the target was
`scipy.stats.vonmises_fisher.rvs`: sampling unit vectors concentrated around a direction `mu`, in dimensions from 2 to 2048.

## The short version

- Most valid agent solutions reached roughly **2–5× geometric-mean speedup** on the cluster.
- The common useful idea was algorithmic, not cosmetic: replace a dense rotation with an **O(n·d) Householder transform** or sample directly in the tangent space.
- The gain grew rapidly with dimension: leading solutions reached roughly 47–177× in the largest case.
- One high-effort submission was a clear outlier. It combined direct tangent-space construction with deterministic multithreading.
- Higher reasoning effort was not uniformly better, and higher API cost was not a reliable predictor of performance.
- Fast but statistically wrong code received no valid score.

![Agent leaderboard](figures/leaderboard-speedup.svg)

*Figure 1. Geometric-mean throughput speedup across the dimension grid. Only submissions that passed the correctness gate are shown. The live values and run metadata are in the [full leaderboard table](tables/leaderboard.md).*

## Why this routine has room to improve

The sampler first draws an axial component and a random tangent direction, then rotates samples from a canonical pole to the requested mean direction. The reference path uses a dense rotation whose cost becomes painful at high dimension.

| Stage | Reference-style cost | Optimized pattern |
|:--|:--|:--|
| Draw axial coordinate | Wood rejection sampler | Keep the same exact distribution |
| Draw tangent direction | Gaussian vector + normalization | Vectorize and reuse output buffers |
| Align with `mu` | Dense/QR-based rotation, effectively O(n·d²) | Householder reflection or direct tangent projection, O(n·d) |
| Large batches | Large temporary arrays | Chunking, in-place ufuncs, or controlled threading |

The benchmark therefore rewards a solution that preserves the probability law while changing the expensive geometry.

The publication controls were rerun under the same cluster setup. The SciPy wrapper measured 1.00×, while the handwritten NumPy Householder implementation reached **2.83× overall** and **46.66× at dimension 2048**. A deliberately wrong Gaussian sampler was faster at the largest dimension but failed the statistical gate. See the [baseline comparison](tables/baseline-comparison.md).

![Speedup by dimension](figures/speedup-by-dimension.svg)

*Figure 2. Per-dimension speedup. The low-dimensional special cases remain important, but removing the quadratic rotation dominates as `d` grows. Exact values are available as [Markdown](tables/per-dimension-speedup.md) and [CSV](tables/per-dimension-speedup.csv).*

## What the agents found

Many independently generated submissions converged on the same core design:

1. Keep SciPy’s special cases in dimensions 2 and 3.
2. Use Wood’s rejection sampler for the marginal cosine in higher dimensions.
3. Generate a uniform tangent direction from normalized Gaussians.
4. Replace the dense rotation with one Householder reflection.
5. Reduce allocations with output buffers, in-place NumPy operations, and cache-sized chunks.

That convergence is useful evidence. The agents were not merely tuning constants around the original implementation; they repeatedly identified the asymptotic bottleneck and reconstructed a better algorithm around it.

The outlier went one step further. Instead of constructing canonical samples and then rotating them, it projected Gaussian vectors directly into the tangent space of `mu`, scaled them by the sampled axial coordinate, and filled large batches across independent deterministic random streams. This is also why the result deserves a cluster rerun: multithreaded speedups are especially sensitive to CPU topology and thread limits.

## Correctness is the gate, not a footnote

Sampling code can look plausible while returning the wrong distribution. The verifier checks:

| Check | What is tested |
|:--|:--|
| Interface | shapes, float64 output, unit norms, seed determinism, stream advancement, invalid inputs |
| Distribution | two-sample KS tests on projections onto `mu` and fixed random directions |
| Coverage | dimensions 2–2048, several concentrations, and a rotation-sign edge case |
| Isolation | only the submitted `solution.py` is imported in a fresh environment |
| Scoring | geometric mean of throughput ratios, only if every correctness phase passes |

A deliberately wrong normalized-Gaussian control is very fast and still scores nothing. This is the behavior we want from an optimization benchmark: correctness is a hard constraint, not a weighted objective that speed can compensate for.

## Does more reasoning buy more speed?

Usually, only a little. In most paired runs, high and low effort landed on similar Householder implementations. The major exception was the high-effort outlier, which discovered a more aggressive parallel construction.

The complete paired comparison is in the [effort table](tables/effort-comparison.md).

![Cost versus speedup](figures/cost-vs-speedup.svg)

*Figure 3. Agent API cost versus valid speedup. Marker area represents agent wall time. Spend alone does not explain solution quality.*

This is a small sample and not a model ranking in the general sense. It says something narrower: for this numerical task, once an agent recognizes the right algorithmic move, additional inference often changes implementation quality more than the core approach.

## Benchmark protocol

The agent and verifier are separated. Agent runs may happen anywhere; final timing runs happen on one fixed CPU machine through Slurm.

```text
prompt + pinned SciPy source
          │
          ▼
 coding agent (time/token budget)
          │  writes one solution.py
          ▼
 isolated correctness verifier
          │  pass only
          ▼
 fixed-node throughput + peak-RSS benchmark
          │
          ▼
 result JSON → tables and figures
```

For final measurements, submissions are synchronized to
`/itet-stor/aplesner/net_scratch`, placed in a sequential Slurm job array, and run in the same Apptainer image on one exclusive `arton` CPU node. Each verifier is bound to four cores while the remaining cores stay idle. Math-library and Torch thread counts are pinned to those four cores. Each result JSON records the node, Slurm IDs, source commit, thread settings, mode, and exclusive allocation.

| Reproducibility choice | Setting |
|:--|:--|
| Cluster | `tik42x.ethz.ch` via the `tik42x` SSH alias |
| Partition / node | `cpu.normal` / fixed `arton10` by default |
| Scheduling | Slurm array, concurrency 1 |
| CPU allocation | 4 bound cores per verifier |
| Environment | Python 3.12 Apptainer image with pinned-family NumPy/SciPy/CPU-Torch dependencies |
| Storage | large artifacts under `net_scratch`; only results and docs return to Git |
| Publication mode | whole-node `--exclusive` allocation; verifier bound to 4 cores |

The workflow is documented in [`benchmark/cluster/README.md`](../benchmark/cluster/README.md), and the figure generator records its selected inputs in [`data/figure-metadata.json`](data/figure-metadata.json).

## What I would test next

The natural next step is to move from one method to a small suite: `logpdf`, `pdf`, `entropy`, and `fit` already exercise different numerical patterns. That would make it harder for one specialized trick to dominate and would give a better view of whether agents can repeatedly find useful changes across an API, rather than once in a sampler.

Other useful follow-ups:

- rerun the top solutions on more than one CPU architecture;
- separate single-core algorithmic gains from controlled parallel gains;
- compare speed at a fixed memory ceiling;
- upstream the simplest robust implementation and benchmark it inside SciPy’s own test suite.

For now, the main result is encouraging: under a strict statistical verifier, coding agents consistently found the real bottleneck and produced substantial, valid speedups—not just faster wrong answers.
