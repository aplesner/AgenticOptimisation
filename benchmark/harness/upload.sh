#!/usr/bin/env bash
# Ship one or more local run bundles (produced by run_agent.sh / run_local.sh)
# to the cluster, where run_verify.sh can then benchmark them.
#
# Usage:
#   CLUSTER_HOST=cluster.example.com CLUSTER_DIR=/data/agentic-opt/runs \
#       ./benchmark/harness/upload.sh my-run [other-run ...]
#
# --- Cluster target (TBD — fill these in once cluster details are known) ---
#   CLUSTER_HOST  (required) hostname/IP of the cluster login/head node
#   CLUSTER_DIR   (required) absolute path on the cluster to receive runs,
#                 e.g. /data/agentic-opt-bench/runs — each run lands at
#                 $CLUSTER_DIR/<run-name>/
#   CLUSTER_USER  (optional) ssh user, if not the current user / not in
#                 ~/.ssh/config
# -----------------------------------------------------------------------
set -euo pipefail

[[ $# -ge 1 ]] || { echo "usage: upload.sh <run-name> [run-name ...]" >&2; exit 1; }

[[ -n "${CLUSTER_HOST:-}" ]] || { echo "error: set CLUSTER_HOST (cluster hostname/IP) — see the comment block at the top of this script" >&2; exit 1; }
[[ -n "${CLUSTER_DIR:-}" ]] || { echo "error: set CLUSTER_DIR (remote base dir to receive runs) — see the comment block at the top of this script" >&2; exit 1; }

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
SSH_TARGET="${CLUSTER_USER:+$CLUSTER_USER@}$CLUSTER_HOST"

for run_name in "$@"; do
    RUN_DIR="$BENCH/runs/$run_name"
    [[ -d "$RUN_DIR" ]] || { echo "error: $RUN_DIR not found" >&2; exit 1; }
    [[ -f "$RUN_DIR/workspace/solution.py" ]] || echo "warning: $RUN_DIR/workspace/solution.py missing — uploading anyway" >&2

    echo "== uploading $run_name -> $SSH_TARGET:$CLUSTER_DIR/$run_name/ =="
    # Pre-create the remote dir over ssh rather than relying on rsync --mkpath
    # (which needs rsync >= 3.2.3, absent on older/macOS rsync).
    ssh "$SSH_TARGET" "mkdir -p '$CLUSTER_DIR/$run_name'"
    rsync -avz "$RUN_DIR/" "$SSH_TARGET:$CLUSTER_DIR/$run_name/"

    echo "  shipped to: ${CLUSTER_USER:+$CLUSTER_USER@}$CLUSTER_HOST:$CLUSTER_DIR/$run_name/"
    echo "  next: on the cluster, run ./benchmark/harness/run_verify.sh $run_name"
done
