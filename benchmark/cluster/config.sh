#!/usr/bin/env bash
# Shared defaults for the ETH/ISG cluster workflow. Override any value in the
# environment (for example CLUSTER_NODE=arton11 ./submit.sh ...).

CLUSTER_HOST=${CLUSTER_HOST:-tik42x}
CLUSTER_USER=${CLUSTER_USER:-aplesner}
CLUSTER_SSH=${CLUSTER_SSH:-${CLUSTER_USER}@${CLUSTER_HOST}}

REMOTE_ROOT=${REMOTE_ROOT:-/itet-stor/aplesner/net_scratch/AgenticOptimisation}
REMOTE_REPO=${REMOTE_REPO:-$REMOTE_ROOT/repo}
REMOTE_RUNS=${REMOTE_RUNS:-$REMOTE_ROOT/runs}
REMOTE_RESULTS=${REMOTE_RESULTS:-$REMOTE_ROOT/results}
REMOTE_LOGS=${REMOTE_LOGS:-$REMOTE_ROOT/logs}
REMOTE_MANIFESTS=${REMOTE_MANIFESTS:-$REMOTE_ROOT/manifests}
REMOTE_IMAGE=${REMOTE_IMAGE:-$REMOTE_ROOT/images/agentic-opt-bench.sif}
REMOTE_PACKAGES=${REMOTE_PACKAGES:-$REMOTE_ROOT/env/site-packages}

CLUSTER_PARTITION=${CLUSTER_PARTITION:-cpu.normal}
CLUSTER_NODE=${CLUSTER_NODE:-arton10}
CLUSTER_CPUS=${CLUSTER_CPUS:-4}
CLUSTER_MEMORY=${CLUSTER_MEMORY:-16G}
CLUSTER_TIME=${CLUSTER_TIME:-02:00:00}
# Keep timing jobs sequential on one physical machine. Set to a larger value
# only for correctness-only/quick runs, not for publishable timings.
ARRAY_CONCURRENCY=${ARRAY_CONCURRENCY:-1}
