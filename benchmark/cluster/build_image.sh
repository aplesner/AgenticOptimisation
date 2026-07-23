#!/usr/bin/env bash
# Sync source and submit the Apptainer image build to an arton CPU node.
# Prints only the numeric Slurm job id on stdout; progress goes to stderr.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=config.sh
source "$HERE/config.sh"

"$HERE/sync.sh" >&2
ssh "$CLUSTER_SSH" "mkdir -p '$REMOTE_LOGS' '$(dirname "$REMOTE_IMAGE")'"

job_id=$(ssh "$CLUSTER_SSH" sbatch --parsable \
    --job-name=agentopt-image \
    --partition="$CLUSTER_PARTITION" \
    --nodelist="$CLUSTER_NODE" \
    --ntasks=1 --cpus-per-task=4 --mem=12G --time=01:00:00 \
    --output="$REMOTE_LOGS/image-%j.out" \
    --export="ALL,REMOTE_ROOT=$REMOTE_ROOT,REMOTE_REPO=$REMOTE_REPO,REMOTE_IMAGE=$REMOTE_IMAGE,REMOTE_PACKAGES=$REMOTE_PACKAGES" \
    "$REMOTE_REPO/benchmark/cluster/build_image_job.sh")
job_id=${job_id%%;*}
echo "submitted image build $job_id; log: $CLUSTER_SSH:$REMOTE_LOGS/image-$job_id.out" >&2
echo "$job_id"
