#!/usr/bin/env bash
# Verify + leaderboard phase (runs on the cluster, or locally for a single-
# machine run):
#   3. run the verifier on the produced solution.py (fresh container, no network)
#   4. regenerate the leaderboard
#
# Only needs the run bundle at benchmark/runs/<run-name>/ to have been
# produced by run_agent.sh (locally or shipped via upload.sh) — i.e.
# workspace/solution.py and workspace/agent_stats.json must exist.
#
# Usage:
#   ./benchmark/harness/run_verify.sh <run-name>
#   ENGINE=docker ./benchmark/harness/run_verify.sh my-run
set -euo pipefail

RUN_NAME=${1:-}
[[ -n "$RUN_NAME" ]] || { echo "usage: run_verify.sh <run-name>" >&2; exit 1; }

ENGINE=${ENGINE:-podman}
IMG=${IMG:-agentic-opt-bench}
MEMORY=${MEMORY:-8g}
CPUS=${CPUS:-4}

BENCH="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
REPO="$(cd "$BENCH/.." && pwd)"
RUN_DIR="$BENCH/runs/$RUN_NAME"
WS="$RUN_DIR/workspace"

[[ -d "$WS" ]] || { echo "error: $WS not found — run run_agent.sh (or upload.sh from another machine) first" >&2; exit 1; }
[[ -f "$WS/solution.py" ]] || { echo "error: $WS/solution.py not found — agent phase did not produce a solution" >&2; exit 1; }
[[ -f "$WS/agent_stats.json" ]] || { echo "error: $WS/agent_stats.json not found — agent phase did not produce stats" >&2; exit 1; }

# Which task was this run for? Precedence: TASK env > run_meta.json > default rvs.
if [[ -z "${TASK:-}" && -f "$RUN_DIR/run_meta.json" ]]; then
    TASK=$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1])).get("task") or "rvs")' "$RUN_DIR/run_meta.json" 2>/dev/null || echo rvs)
fi
TASK=${TASK:-rvs}
# Each task maps to a verifier and to the pinned source it is scored against.
# Tasks targeting scipy/stats/_multivariate.py use multivariate.py; the wider
# SciPy tasks each pin their own upstream file (see original/PINNED.json).
ORIGINAL="multivariate.py"
case "$TASK" in
    rvs)     VERIFIER="verify.py" ;;
    logpdf)  VERIFIER="verify_logpdf.py" ;;
    pdf)     VERIFIER="verify_pdf.py" ;;
    entropy) VERIFIER="verify_entropy.py" ;;
    fit)             VERIFIER="verify_fit.py" ;;
    multinomial-cov) VERIFIER="verify_multinomial_cov.py" ;;
    invpascal)  VERIFIER="verify_invpascal.py";  ORIGINAL="special_matrices.py" ;;
    factorial)  VERIFIER="verify_factorial.py";  ORIGINAL="special_basic.py" ;;
    cut-tree)   VERIFIER="verify_cut_tree.py";   ORIGINAL="cluster_hierarchy_impl.py" ;;
    kmeans2-pp) VERIFIER="verify_kmeans2_pp.py"; ORIGINAL="cluster_vq_impl.py" ;;
    lfilter)    VERIFIER="verify_lfilter.py";    ORIGINAL="signaltools.py" ;;
    find-peaks-cwt) VERIFIER="verify_find_peaks_cwt.py"; ORIGINAL="signal_peak_finding.py" ;;
    ndimage-histogram) VERIFIER="verify_ndimage_histogram.py"; ORIGINAL="ndimage_measurements.py" ;;
    expm-multiply) VERIFIER="verify_expm_multiply.py"; ORIGINAL="sparse_expm_multiply.py" ;;
    studentized-range) VERIFIER="verify_studentized_range.py"; ORIGINAL="stats_continuous_distns.py" ;;
    norminvgauss-ppf) VERIFIER="verify_norminvgauss_ppf.py"; ORIGINAL="stats_continuous_distns.py" ;;
    pascal)      VERIFIER="verify_pascal.py";      ORIGINAL="special_matrices.py" ;;
    sparse-expm) VERIFIER="verify_sparse_expm.py"; ORIGINAL="sparse_matfuncs.py" ;;
    boxcox-normmax) VERIFIER="verify_boxcox_normmax.py"; ORIGINAL="stats_morestats.py" ;;
    yeojohnson-normmax) VERIFIER="verify_yeojohnson_normmax.py"; ORIGINAL="stats_morestats.py" ;;
    floater-hormann) VERIFIER="verify_floater_hormann.py"; ORIGINAL="interpolate_bary_rational.py" ;;
    betabinom-ppf) VERIFIER="verify_betabinom_ppf.py"; ORIGINAL="stats_discrete_distns.py" ;;
    spalde) VERIFIER="verify_spalde.py"; ORIGINAL="interpolate_fitpack_impl.py" ;;
    make-smoothing-spline) VERIFIER="verify_make_smoothing_spline.py"; ORIGINAL="interpolate_bsplines.py" ;;
    cvm-2samp) VERIFIER="verify_cvm_2samp.py"; ORIGINAL="stats_hypotests.py" ;;
    permutation-test) VERIFIER="verify_permutation_test.py"; ORIGINAL="stats_resampling.py" ;;
    detrend) VERIFIER="verify_detrend.py"; ORIGINAL="signaltools.py" ;;
    unique-roots) VERIFIER="verify_unique_roots.py"; ORIGINAL="signaltools.py" ;;
    lsim)  VERIFIER="verify_lsim.py";  ORIGINAL="signal_ltisys.py" ;;
    dlsim) VERIFIER="verify_dlsim.py"; ORIGINAL="signal_ltisys.py" ;;
    stft-forward) VERIFIER="verify_stft_forward.py"; ORIGINAL="signal_short_time_fft.py" ;;
    stft-inverse) VERIFIER="verify_stft_inverse.py"; ORIGINAL="signal_short_time_fft.py" ;;
    mstats-kendalltau) VERIFIER="verify_mstats_kendalltau.py"; ORIGINAL="mstats_basic.py" ;;
    theilslopes) VERIFIER="verify_theilslopes.py"; ORIGINAL="stats_correlation.py" ;;
    loadarff) VERIFIER="verify_loadarff.py"; ORIGINAL="io_arffread.py" ;;
    quad-vec) VERIFIER="verify_quad_vec.py"; ORIGINAL="integrate_quad_vec.py" ;;
    kdtree-sparse-distance) VERIFIER="verify_kdtree_sparse_distance.py"; ORIGINAL="spatial_kdtree.py" ;;
    solid-angles) VERIFIER="verify_solid_angles.py"; ORIGINAL="spatial_spherical_voronoi.py" ;;
    legacy-istft) VERIFIER="verify_legacy_istft.py"; ORIGINAL="signal_spectral_py.py" ;;
    invhilbert) VERIFIER="verify_invhilbert.py"; ORIGINAL="special_matrices.py" ;;
    lombscargle) VERIFIER="verify_lombscargle.py"; ORIGINAL="signal_spectral_py.py" ;;
    *) echo "error: unknown TASK '$TASK'" >&2; exit 1 ;;
esac

echo "config: run=$RUN_NAME task=$TASK verifier=$VERIFIER mem=$MEMORY cpus=$CPUS engine=$ENGINE"

if ! "$ENGINE" image inspect "$IMG" >/dev/null 2>&1; then
    echo "== [0/2] building image (not found locally) =="
    "$ENGINE" build -q -t "$IMG" -f "$BENCH/Dockerfile" "$REPO"
fi

echo "== [1/2] verifier phase (offline container) =="
"$ENGINE" run --rm \
    --network=none \
    --memory="$MEMORY" --memory-swap="$MEMORY" --cpus="$CPUS" \
    -v "$WS":/workspace:ro \
    -v "$RUN_DIR":/out \
    "$IMG" \
    timeout 3600 python3 "/bench/verifier/$VERIFIER" \
        --solution /workspace/solution.py \
        --original "/bench/original/$ORIGINAL" \
        --agent-stats /workspace/agent_stats.json \
        --run-name "$RUN_NAME" \
        --out /out/result.json \
    | tee "$RUN_DIR/verify.log" \
    || echo "(verifier reported failure — see $RUN_DIR/verify.log)"

cp "$RUN_DIR/result.json" "$BENCH/results/$RUN_NAME.json"

echo "== [2/2] leaderboard =="
python3 "$BENCH/leaderboard.py" "$BENCH/results" "$BENCH/LEADERBOARD.html"
echo "open $BENCH/LEADERBOARD.html"
