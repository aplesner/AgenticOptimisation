#!/usr/bin/env bash
# Sync submissions and submit a sequential Slurm array on one arton CPU node.
#
# Usage:
#   ./benchmark/cluster/submit.sh run-a run-b
#   ./benchmark/cluster/submit.sh --all                # full, whole-node exclusive
#   ./benchmark/cluster/submit.sh --quick --all        # shared-node smoke test
#   ./benchmark/cluster/submit.sh --shared --all       # explicit non-publication full run
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=config.sh
source "$HERE/config.sh"

mode=full
# Auto policy: full timing reserves the whole node; quick smoke tests share it.
# --exclusive / --shared can override this explicitly.
exclusive=""
all=0
do_sync=1
dependency=""
runs=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --quick) mode=quick ;;
        --exclusive) exclusive=1 ;;
        --shared) exclusive=0 ;;
        --all) all=1 ;;
        --no-sync) do_sync=0 ;;
        --dependency) shift; dependency=${1:?--dependency needs a job id} ;;
        -h|--help) sed -n '2,10p' "$0"; exit 0 ;;
        --*) echo "unknown option: $1" >&2; exit 2 ;;
        *) runs+=("$1") ;;
    esac
    shift
done

if [[ -z "$exclusive" ]]; then
    if [[ "$mode" == full ]]; then
        exclusive=1
    else
        exclusive=0
    fi
fi

if [[ $all == 1 ]]; then
    runs=()
    while IFS= read -r path; do
        runs+=("$(basename "$(dirname "$(dirname "$path")")")")
    done < <(find "$REPO/benchmark/runs" -mindepth 3 -maxdepth 3 \
        -path '*/workspace/solution.py' -type f | sort)
fi
[[ ${#runs[@]} -gt 0 ]] || { echo "usage: submit.sh [options] <run...> | --all" >&2; exit 2; }

if [[ $do_sync == 1 ]]; then
    "$HERE/sync.sh" "${runs[@]}"
fi

# Build the image once and make the array depend on it when needed.
if ! ssh "$CLUSTER_SSH" "test -f '$REMOTE_IMAGE' && test -d '$REMOTE_PACKAGES'"; then
    if [[ -n "$dependency" ]]; then
        echo "container environment is absent; assuming dependency $dependency builds it" >&2
    else
        echo "container environment is absent; submitting a build first" >&2
        dependency=$("$HERE/build_image.sh")
    fi
fi

commit=$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)
stamp=$(date -u +%Y%m%dT%H%M%SZ)
manifest_name="${stamp}-${mode}.tsv"
tmp=$(mktemp)
trap 'rm -f "$tmp"' EXIT

for run in "${runs[@]}"; do
    dir="$REPO/benchmark/runs/$run"
    is_example=0
    case "$run" in
        example-householder|example-scipy-wrapper|example-torch-hh|example-torch-hh-inplace|example-wrong-gaussian)
            is_example=1 ;;
    esac
    if [[ $is_example == 0 && ! -f "$dir/workspace/solution.py" ]]; then
        echo "missing solution for $run" >&2
        exit 2
    fi
    task=rvs
    if [[ $is_example == 0 && -f "$dir/run_meta.json" ]]; then
        task=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("task") or "rvs")' "$dir/run_meta.json")
    fi
    stats_rel="runs/$run/workspace/agent_stats.json"
    [[ $is_example == 0 && -f "$dir/workspace/agent_stats.json" ]] || stats_rel="-"
    printf '%s\t%s\t%s\t%s\t%s\n' \
        "$run" "$task" "runs/$run/workspace/solution.py" "$stats_rel" "$commit" >> "$tmp"
done

manifest="$REMOTE_MANIFESTS/$manifest_name"
rsync -az "$tmp" "$CLUSTER_SSH:$manifest"
count=${#runs[@]}

sbatch_args=(
    --parsable
    --job-name="agentopt-${mode}"
    --partition="$CLUSTER_PARTITION"
    --nodelist="$CLUSTER_NODE"
    --ntasks=1
    --cpus-per-task="$CLUSTER_CPUS"
    --mem="$CLUSTER_MEMORY"
    --time="$CLUSTER_TIME"
    --array="0-$((count - 1))%$ARRAY_CONCURRENCY"
    --output="$REMOTE_LOGS/${manifest_name}-%A_%a.out"
)
if [[ $exclusive == 1 ]]; then
    sbatch_args+=(--exclusive)
fi
if [[ -n "$dependency" ]]; then
    sbatch_args+=(--dependency="afterok:$dependency")
fi
exports="ALL,MANIFEST=$manifest,REMOTE_ROOT=$REMOTE_ROOT,REMOTE_REPO=$REMOTE_REPO,REMOTE_RUNS=$REMOTE_RUNS,REMOTE_RESULTS=$REMOTE_RESULTS,REMOTE_IMAGE=$REMOTE_IMAGE,REMOTE_PACKAGES=$REMOTE_PACKAGES,CLUSTER_CPUS=$CLUSTER_CPUS,BENCHMARK_MODE=$mode,BENCHMARK_EXCLUSIVE=$exclusive"
sbatch_args+=(--export="$exports")

job_id=$(ssh "$CLUSTER_SSH" sbatch "${sbatch_args[@]}" \
    "$REMOTE_REPO/benchmark/cluster/verify_job.sh")
job_id=${job_id%%;*}
isolation=$([[ $exclusive == 1 ]] && echo whole-node-exclusive || echo shared-node)
printf 'submitted %s benchmark(s) as job array %s on %s (%s, %s, concurrency=%s)\n' \
    "$count" "$job_id" "$CLUSTER_NODE" "$mode" "$isolation" "$ARRAY_CONCURRENCY"
echo "manifest: $CLUSTER_SSH:$manifest"
echo "logs:     $CLUSTER_SSH:$REMOTE_LOGS/${manifest_name}-${job_id}_<index>.out"
echo "status:   $HERE/status.sh $job_id"
echo "$job_id" > "$HERE/.last-job"
