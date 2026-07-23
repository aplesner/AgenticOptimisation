---
name: benchmark-blog
description: Regenerates the AgenticOptimisation blog figures, CSV/Markdown tables, and data provenance from collected cluster result JSONs. Use when cluster jobs finish, benchmark results change, or the blog plots/tables need updating.
compatibility: Run from the repository root; figure generation uses uv and matplotlib.
---

# Benchmark blog artifacts

The draft is [`docs/blog.md`](../../../docs/blog.md). Its generated assets come
from [`docs/generate_figures.py`](../../../docs/generate_figures.py).

## Refresh after cluster jobs

First run `./benchmark/cluster/status.sh JOB_ID` and wait until the complete
publication array has left `squeue`; do not generate a partial leaderboard.
Then:

```bash
./benchmark/cluster/collect.sh --all
uv run --with matplotlib python docs/generate_figures.py
```

The generator prefers result JSONs in `docs/data/cluster-results/` whose
`cluster.mode` is `full`. If none exist, it falls back to historical
`benchmark/results/` and labels every output as a pending local draft. Never
remove or manually hide that source label.

## Validate before publishing

1. Read `docs/data/figure-metadata.json` and confirm the intended input set.
2. For publication results, require one fixed cluster node and full mode.
3. Prefer `cluster.exclusive == true`; if shared results are used, say so.
4. Open all PNG previews in `docs/figures/` and check title/legend/annotation
   overlap. SVG is embedded in the post; PNG is the review fallback; PDF is
   the print artifact.
5. Confirm the values in `docs/tables/*.md` agree with the JSONs. Do not edit
   generated tables by hand.
6. Keep prose claims narrower than the evidence. A vMF benchmark is not a
   general model ranking.

## Outputs

- `docs/figures/{leaderboard-speedup,speedup-by-dimension,cost-vs-speedup}.{svg,png,pdf}`
- `docs/tables/{leaderboard,baseline-comparison,effort-comparison,per-dimension-speedup}.{md,csv}`
- `docs/data/figure-metadata.json`
