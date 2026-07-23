#!/usr/bin/env bash
# Runs inside a Slurm allocation. Normally submitted by build_image.sh.
set -euo pipefail

: "${REMOTE_ROOT:?REMOTE_ROOT is required}"
: "${REMOTE_REPO:?REMOTE_REPO is required}"
: "${REMOTE_IMAGE:?REMOTE_IMAGE is required}"
: "${REMOTE_PACKAGES:?REMOTE_PACKAGES is required}"

def="$REMOTE_REPO/benchmark/cluster/agentic-opt.def"
requirements="$REMOTE_REPO/benchmark/cluster/requirements.txt"
[[ -f "$def" ]] || { echo "missing definition: $def" >&2; exit 1; }
[[ -f "$requirements" ]] || { echo "missing requirements: $requirements" >&2; exit 1; }
mkdir -p "$(dirname "$REMOTE_IMAGE")" "$(dirname "$REMOTE_PACKAGES")"

echo "host=$(hostname) start=$(date -Is)"
echo "building $REMOTE_IMAGE from $def"
image_tmp="${REMOTE_IMAGE}.tmp.${SLURM_JOB_ID:-$$}"
packages_tmp="${REMOTE_PACKAGES}.tmp.${SLURM_JOB_ID:-$$}"
trap 'rm -rf "$image_tmp" "$packages_tmp"' EXIT

# A definition with %post needs fakeroot on this cluster, whose fakeroot IPC
# can fail under Slurm. Keep the immutable SIF as a Python base and install the
# pinned scientific stack into an adjacent read-only layer instead. Runtime
# isolation is unchanged: both are mounted read-only with --containall.
apptainer build --force "$image_tmp" "$def"
mkdir -p "$packages_tmp"
apptainer exec --cleanenv --bind "$REMOTE_ROOT:/scratch" "$image_tmp" \
    python3 -m pip install --no-cache-dir --target \
    "/scratch/${packages_tmp#"$REMOTE_ROOT"/}" -r "/scratch/${requirements#"$REMOTE_ROOT"/}"
apptainer exec --cleanenv --bind "$REMOTE_ROOT:/scratch" "$image_tmp" \
    python3 -m pip install --no-cache-dir --target \
    "/scratch/${packages_tmp#"$REMOTE_ROOT"/}" "torch==2.13.0" \
    --index-url https://download.pytorch.org/whl/cpu

apptainer exec --cleanenv --containall \
    --bind "$packages_tmp:/packages:ro" --env PYTHONPATH=/packages \
    "$image_tmp" python3 - <<'PY'
import numpy, scipy, torch
print("numpy", numpy.__version__)
print("scipy", scipy.__version__)
print("torch", torch.__version__)
PY

rm -rf "$REMOTE_PACKAGES"
mv "$packages_tmp" "$REMOTE_PACKAGES"
mv -f "$image_tmp" "$REMOTE_IMAGE"
trap - EXIT
apptainer test "$REMOTE_IMAGE"
echo "environment ready: $REMOTE_IMAGE + $REMOTE_PACKAGES ($(date -Is))"
