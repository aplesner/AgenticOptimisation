---
name: eth-cluster-benchmarks
description: Syncs AgenticOptimisation submissions to tik42x net_scratch, builds the Apptainer verifier image, submits or monitors Slurm arrays on a fixed arton CPU node, and collects benchmark JSONs. Use for any cluster benchmark, rerun, Slurm status, or result collection in this repository.
compatibility: Requires SSH alias tik42x, rsync, and Slurm/Apptainer on the remote cluster.
---

# ETH cluster benchmarks

Use the checked-in workflow in [`benchmark/cluster/`](../../../benchmark/cluster/).
Read its [README](../../../benchmark/cluster/README.md) before changing resource
requests or paths.

## Rules

1. Put images, submissions, logs, work directories and result staging under
   `/itet-stor/aplesner/net_scratch/AgenticOptimisation`, never in the small
   backed-up home directory.
2. Submit compute through Slurm. Do not execute verifiers or image builds on
   the login node.
3. Use one fixed arton CPU node and array concurrency one for timing. Use
   `--exclusive` for publication runs. Never run timing candidates in parallel.
4. Do not print or copy provider credentials to the cluster; verification is
   offline and does not need them.
5. Preserve failed result JSONs. A correctness failure is benchmark evidence,
   not a reason to delete the row.

## Commands

From the repository root:

```bash
# Source only, or source plus selected/all submissions
./benchmark/cluster/sync.sh
./benchmark/cluster/sync.sh run-a run-b
./benchmark/cluster/sync.sh --all

# Submit selected smoke checks
./benchmark/cluster/submit.sh --quick run-a run-b

# Final full run on a quiet, fixed node
./benchmark/cluster/submit.sh --exclusive --all

# Monitor the most recent array (or pass an explicit job id)
./benchmark/cluster/status.sh
./benchmark/cluster/status.sh JOB_ID

# Collect into docs/data/cluster-results (non-destructive default)
./benchmark/cluster/collect.sh --all

# Deliberately replace main leaderboard results
./benchmark/cluster/collect.sh --publish --all
```

All configuration can be overridden in the environment; defaults are in
[`config.sh`](../../../benchmark/cluster/config.sh). Prefer an inline override
over editing defaults for one-off runs.

## Troubleshooting

- If no image exists, `submit.sh` automatically submits an image build and
  adds an `afterok` dependency.
- Inspect `$REMOTE_ROOT/logs` through `status.sh` and SSH; do not copy the full
  SIF image back to the laptop.
- If an array row fails before producing JSON, inspect its `%A_%a.out` log and
  rerun only that run name.
- Before trusting timings, verify every collected JSON has
  `cluster.host == "arton10"` (or the intentionally selected node),
  `cluster.mode == "full"`, and the expected `cluster.exclusive` value.
