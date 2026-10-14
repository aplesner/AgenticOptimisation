#!/usr/bin/env bash
# One Slurm array element: run one verifier in the shared Apptainer image.
set -euo pipefail

: "${MANIFEST:?MANIFEST is required}"
: "${REMOTE_REPO:?REMOTE_REPO is required}"
: "${REMOTE_RUNS:?REMOTE_RUNS is required}"
: "${REMOTE_RESULTS:?REMOTE_RESULTS is required}"
: "${REMOTE_IMAGE:?REMOTE_IMAGE is required}"
: "${REMOTE_PACKAGES:?REMOTE_PACKAGES is required}"

idx=${SLURM_ARRAY_TASK_ID:-0}
line=$(sed -n "$((idx + 1))p" "$MANIFEST")
[[ -n "$line" ]] || { echo "no manifest row for array index $idx" >&2; exit 2; }
IFS=$'\t' read -r run task solution_rel stats_rel source_commit <<< "$line"

# Each task maps to a verifier and to the pinned source it is scored against
# (see original/PINNED.json for upstream provenance and hashes).
original=multivariate.py
case "$task" in
    rvs) verifier=verify.py ;;
    logpdf) verifier=verify_logpdf.py ;;
    pdf) verifier=verify_pdf.py ;;
    entropy) verifier=verify_entropy.py ;;
    fit) verifier=verify_fit.py ;;
    multinomial-cov) verifier=verify_multinomial_cov.py ;;
    invpascal) verifier=verify_invpascal.py; original=special_matrices.py ;;
    factorial) verifier=verify_factorial.py; original=special_basic.py ;;
    cut-tree) verifier=verify_cut_tree.py; original=cluster_hierarchy_impl.py ;;
    kmeans2-pp) verifier=verify_kmeans2_pp.py; original=cluster_vq_impl.py ;;
    lfilter) verifier=verify_lfilter.py; original=signaltools.py ;;
    find-peaks-cwt) verifier=verify_find_peaks_cwt.py; original=signal_peak_finding.py ;;
    ndimage-histogram) verifier=verify_ndimage_histogram.py; original=ndimage_measurements.py ;;
    expm-multiply) verifier=verify_expm_multiply.py; original=sparse_expm_multiply.py ;;
    studentized-range) verifier=verify_studentized_range.py; original=stats_continuous_distns.py ;;
    norminvgauss-ppf) verifier=verify_norminvgauss_ppf.py; original=stats_continuous_distns.py ;;
    pascal) verifier=verify_pascal.py; original=special_matrices.py ;;
    sparse-expm) verifier=verify_sparse_expm.py; original=sparse_matfuncs.py ;;
    boxcox-normmax) verifier=verify_boxcox_normmax.py; original=stats_morestats.py ;;
    yeojohnson-normmax) verifier=verify_yeojohnson_normmax.py; original=stats_morestats.py ;;
    floater-hormann) verifier=verify_floater_hormann.py; original=interpolate_bary_rational.py ;;
    betabinom-ppf) verifier=verify_betabinom_ppf.py; original=stats_discrete_distns.py ;;
    spalde) verifier=verify_spalde.py; original=interpolate_fitpack_impl.py ;;
    make-smoothing-spline) verifier=verify_make_smoothing_spline.py; original=interpolate_bsplines.py ;;
    cvm-2samp) verifier=verify_cvm_2samp.py; original=stats_hypotests.py ;;
    permutation-test) verifier=verify_permutation_test.py; original=stats_resampling.py ;;
    detrend) verifier=verify_detrend.py; original=signaltools.py ;;
    unique-roots) verifier=verify_unique_roots.py; original=signaltools.py ;;
    lsim) verifier=verify_lsim.py; original=signal_ltisys.py ;;
    dlsim) verifier=verify_dlsim.py; original=signal_ltisys.py ;;
    stft-forward) verifier=verify_stft_forward.py; original=signal_short_time_fft.py ;;
    stft-inverse) verifier=verify_stft_inverse.py; original=signal_short_time_fft.py ;;
    mstats-kendalltau) verifier=verify_mstats_kendalltau.py; original=mstats_basic.py ;;
    theilslopes) verifier=verify_theilslopes.py; original=stats_correlation.py ;;
    loadarff) verifier=verify_loadarff.py; original=io_arffread.py ;;
    quad-vec) verifier=verify_quad_vec.py; original=integrate_quad_vec.py ;;
    kdtree-sparse-distance) verifier=verify_kdtree_sparse_distance.py; original=spatial_kdtree.py ;;
    solid-angles) verifier=verify_solid_angles.py; original=spatial_spherical_voronoi.py ;;
    legacy-istft) verifier=verify_legacy_istft.py; original=signal_spectral_py.py ;;
    invhilbert) verifier=verify_invhilbert.py; original=special_matrices.py ;;
    lombscargle) verifier=verify_lombscargle.py; original=signal_spectral_py.py ;;
    *) echo "unknown task '$task' in $MANIFEST" >&2; exit 2 ;;
esac

solution="$REMOTE_ROOT/$solution_rel"
stats="$REMOTE_ROOT/$stats_rel"
[[ -f "$solution" ]] || { echo "missing solution: $solution" >&2; exit 2; }
[[ -f "$REMOTE_IMAGE" ]] || { echo "missing image: $REMOTE_IMAGE" >&2; exit 2; }
[[ -d "$REMOTE_PACKAGES" ]] || { echo "missing package layer: $REMOTE_PACKAGES" >&2; exit 2; }

mkdir -p "$REMOTE_RESULTS" "$REMOTE_ROOT/work"
work="$REMOTE_ROOT/work/${SLURM_ARRAY_JOB_ID:-manual}_${idx}"
rm -rf "$work"
mkdir -p "$work"
trap 'rm -rf "$work"' EXIT
out="$work/result.json"
requirements_path="$REMOTE_REPO/benchmark/cluster/requirements.txt"

args=(
    python3 "/repo/benchmark/verifier/$verifier"
    --solution "/runs/$solution_rel"
    --original "/repo/original/$original"
    --run-name "$run"
    --out /out/result.json
)
if [[ -f "$stats" ]]; then
    args+=(--agent-stats "/runs/$stats_rel")
fi
if [[ "${BENCHMARK_MODE:-full}" == quick ]]; then
    args+=(--quick)
fi

export OMP_NUM_THREADS=${CLUSTER_CPUS:-4}
export OPENBLAS_NUM_THREADS=${CLUSTER_CPUS:-4}
export MKL_NUM_THREADS=${CLUSTER_CPUS:-4}
export NUMEXPR_NUM_THREADS=${CLUSTER_CPUS:-4}
export TORCH_NUM_THREADS=${CLUSTER_CPUS:-4}
export PYTHONHASHSEED=0

echo "run=$run task=$task mode=${BENCHMARK_MODE:-full} node=$(hostname) job=${SLURM_JOB_ID:-none} index=$idx"
echo "cpu affinity before srun: $(taskset -pc $$ 2>/dev/null || true)"
lscpu | grep -E '^(Architecture|Model name|Socket|Core|Thread|CPU\(s\)|NUMA)' || true
start_epoch=$(date +%s)

# `apptainer --containall` hands the job a private, memory-backed /tmp. On
# arton10 that is a 4 GB tmpfs, and a task whose fixture is a large temp file
# (loadarff writes a multi-GB ARFF) dies with "OSError: [Errno 28] No space
# left on device" *in the timing phase* -- correctness passes, score comes back
# null, and it reads like a solution bug. Bind /tmp to node-local /scratch
# (343 GB free, and real disk rather than RAM, so it does not compete with the
# 8 GB the solution is allowed to use).
jobtmp="/scratch/$USER/agentopt-tmp/${SLURM_JOB_ID:-nojob}-${idx:-0}"
mkdir -p "$jobtmp"
trap 'rm -rf "$jobtmp"' EXIT

set +e
srun --ntasks=1 --cpus-per-task="${CLUSTER_CPUS:-4}" --cpu-bind=cores \
    apptainer exec --cleanenv --containall \
    --env "PYTHONPATH=/repo/benchmark/cluster:/packages,AGENTOPT_CPU_COUNT=$CLUSTER_CPUS,OMP_NUM_THREADS=$OMP_NUM_THREADS,OPENBLAS_NUM_THREADS=$OPENBLAS_NUM_THREADS,MKL_NUM_THREADS=$MKL_NUM_THREADS,NUMEXPR_NUM_THREADS=$NUMEXPR_NUM_THREADS,TORCH_NUM_THREADS=$TORCH_NUM_THREADS,PYTHONHASHSEED=0,PYTHONUNBUFFERED=1,TMPDIR=/tmp" \
    --bind "$REMOTE_REPO:/repo:ro,$REMOTE_ROOT:/runs:ro,$REMOTE_PACKAGES:/packages:ro,$work:/out:rw,$jobtmp:/tmp:rw" \
    "$REMOTE_IMAGE" "${args[@]}"
verifier_status=$?
set -e
end_epoch=$(date +%s)

if [[ ! -f "$out" ]]; then
    echo "verifier exited $verifier_status without producing $out" >&2
    exit "$verifier_status"
fi

# Attach enough provenance to make the published tables independently auditable.
python3 - "$out" <<PY
import json, os, platform, socket, sys
p = sys.argv[1]
with open(p) as f:
    d = json.load(f)
try:
    cpu_model = next(line.split(":", 1)[1].strip() for line in open("/proc/cpuinfo")
                     if line.lower().startswith("model name"))
except Exception:
    cpu_model = platform.processor() or None
try:
    requirements = open(${requirements_path@Q}).read().strip().splitlines()
except Exception:
    requirements = []
d["cluster"] = {
    "host": socket.gethostname(),
    "partition": os.environ.get("SLURM_JOB_PARTITION"),
    "job_id": os.environ.get("SLURM_JOB_ID"),
    "array_job_id": os.environ.get("SLURM_ARRAY_JOB_ID"),
    "array_task_id": os.environ.get("SLURM_ARRAY_TASK_ID"),
    "cpus_per_task": int(os.environ.get("CLUSTER_CPUS", "4")),
    "cpu_model": cpu_model,
    "mode": os.environ.get("BENCHMARK_MODE", "full"),
    "exclusive": os.environ.get("BENCHMARK_EXCLUSIVE", "0") == "1",
    "source_commit": ${source_commit@Q},
    "image": ${REMOTE_IMAGE@Q},
    "requirements": requirements,
    "elapsed_seconds": $((end_epoch - start_epoch)),
    "verifier_exit_status": $verifier_status,
    "thread_env": {
        k: os.environ[k] for k in (
            "OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS")
    },
}
with open(p, "w") as f:
    json.dump(d, f, indent=2)
    f.write("\\n")
PY

final="$REMOTE_RESULTS/$run.json"
mv -f "$out" "$final"
echo "result=$final elapsed=$((end_epoch - start_epoch))s verifier_status=$verifier_status"
# A statistically invalid submission still writes a useful result. Return zero
# so one failed candidate does not make Slurm dependency chains misleading.
exit 0
