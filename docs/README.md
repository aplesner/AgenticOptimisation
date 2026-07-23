# Blog draft and generated assets

- [`blog.md`](blog.md) — light prose draft
- [`generate_figures.py`](generate_figures.py) — deterministic figure/table generator
- [`figures/`](figures/) — SVG for the post, PNG previews, and print-ready PDF
- [`tables/`](tables/) — Markdown and CSV versions of all numeric tables
- [`data/figure-metadata.json`](data/figure-metadata.json) — exact input files and selected data source
- `data/cluster-results/` — collected full Slurm result JSONs (created by `collect.sh`)

Regenerate from the repository root:

```bash
./benchmark/cluster/collect.sh --all
uv run --with matplotlib python docs/generate_figures.py
```

The generator uses full cluster results when available and otherwise marks the
outputs as historical local drafts. Do not edit generated tables by hand.
