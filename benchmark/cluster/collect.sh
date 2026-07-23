#!/usr/bin/env bash
# Download completed result JSONs. By default they go under docs/data so the
# blog figures remain tied to the cluster measurements without overwriting the
# historical local leaderboard. Use --publish to replace benchmark/results.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(cd "$HERE/../.." && pwd)"
# shellcheck source=config.sh
source "$HERE/config.sh"

dest="$REPO/docs/data/cluster-results"
publish=0
runs=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --publish) publish=1; dest="$REPO/benchmark/results" ;;
        --dest) shift; dest=${1:?--dest needs a directory} ;;
        --all) ;;
        -h|--help) sed -n '2,5p' "$0"; exit 0 ;;
        --*) echo "unknown option: $1" >&2; exit 2 ;;
        *) runs+=("$1") ;;
    esac
    shift
done
mkdir -p "$dest"

if [[ ${#runs[@]} -eq 0 ]]; then
    rsync -az "$CLUSTER_SSH:$REMOTE_RESULTS/" "$dest/"
else
    for run in "${runs[@]}"; do
        rsync -az "$CLUSTER_SSH:$REMOTE_RESULTS/$run.json" "$dest/$run.json"
    done
fi

echo "collected result JSONs in $dest"
if [[ $publish == 1 ]]; then
    python3 "$REPO/benchmark/leaderboard.py" "$REPO/benchmark/results" \
        "$REPO/benchmark/LEADERBOARD.html"
fi
