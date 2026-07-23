# Cluster benchmark workflow (`tik42x`)

This directory runs generated submissions on one fixed ETH **arton CPU node**
through Slurm. Large and disposable files live below
`/itet-stor/aplesner/net_scratch/AgenticOptimisation`; the backed-up home is
used only for SSH configuration. The default node is `arton10`, with four
cores per verifier and array concurrency one, so candidates never benchmark
against one another.

## Typical use

```bash
# Upload source plus all generated solution.py files, build the image if needed,
# and submit one sequential, whole-node-exclusive full-benchmark array.
./benchmark/cluster/submit.sh --all

# Smoke-test selected submissions with the reduced grid on a shared node.
./benchmark/cluster/submit.sh --quick run-a run-b

# Run the handwritten baselines and negative control under the same full setup.
./benchmark/cluster/submit.sh \
  example-scipy-wrapper example-householder \
  example-torch-hh example-torch-hh-inplace example-wrong-gaussian

# Explicitly allow a shared node for a non-publication full run.
./benchmark/cluster/submit.sh --shared --all

./benchmark/cluster/status.sh [job-id]
./benchmark/cluster/collect.sh --all
```

`collect.sh` writes to `docs/data/cluster-results/` by default, preserving the
older laptop measurements. `collect.sh --publish` instead copies the cluster
JSONs into `benchmark/results/` and rebuilds the main leaderboard.

## Files

| file | role |
|---|---|
| `config.sh` | overridable host, scratch, Slurm, node, CPU and memory defaults |
| `sync.sh` | rsync source and minimal run bundles to `net_scratch` |
| `agentic-opt.def` + `requirements.txt` | Python 3.12 SIF plus pinned read-only NumPy/SciPy/CPU-Torch package layer |
| `build_image.sh` | submit the Apptainer image build through Slurm |
| `submit.sh` | create a TSV manifest and submit a sequential job array |
| `verify_job.sh` | execute one manifest row, pin math-library thread counts, attach provenance |
| `status.sh` | show `squeue`, `sacct`, and completed scores |
| `collect.sh` | download result JSONs and optionally publish the leaderboard |

## Reproducibility choices

- Every timing result comes from the same named physical node.
- The array defaults to `%1`; submissions do not contend with each other.
- Slurm binds one task to `CLUSTER_CPUS=4` cores. OpenMP, OpenBLAS, MKL,
  NumExpr and Torch are all explicitly limited to the same count. A small
  `sitecustomize.py` also makes Python 3.12's `os.cpu_count()` report that
  allocation instead of every host CPU (matching normal container cgroups).
- Full runs reserve the whole node by default (`--exclusive`) while `srun`
  binds the verifier itself to `CLUSTER_CPUS` cores. This intentionally leaves
  the remaining cores idle so unrelated workloads cannot perturb timing.
  Quick runs share by default; `--shared` explicitly opts a full run out of
  publication isolation. The choice is recorded in each result's `cluster`
  block.
- The verifier runs with `apptainer exec --cleanenv --containall`, read-only
  source/submission mounts, and a private output directory.
- Each JSON records node, Slurm job IDs, source commit, CPU count, mode,
  exclusivity, thread settings, elapsed time and verifier exit status.

Override defaults inline, for example:

```bash
CLUSTER_NODE=arton11 CLUSTER_CPUS=8 CLUSTER_MEMORY=24G \
  ./benchmark/cluster/submit.sh --exclusive --all
```
