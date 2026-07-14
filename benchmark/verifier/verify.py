#!/usr/bin/env python3
"""Verifier for the von Mises-Fisher rvs() optimisation benchmark.

Checks the agent's ``solution.py`` against the pinned original scipy
implementation in three phases and writes a single result JSON:

1. Interface — signature contract: output shapes for scalar/tuple/None sizes,
   dtype, unit norms, seed determinism, input validation.
2. Statistical equivalence — for a grid of (dim, kappa, mu) cases, draw large
   samples from both implementations and compare the empirical CDFs of 1-D
   projections (onto mu and onto fixed random directions) with two-sample
   Kolmogorov-Smirnov tests.  A failing case is retried once with fresh seeds
   and twice the sample size, so a single unlucky draw cannot fail a run.
3. Performance — interleaved A/B timing over a (dim, kappa, size) grid; the
   score is the geometric mean of per-case speedups (original / solution).
   Peak memory of one large call is measured for both implementations in
   separate subprocesses.

The score is only valid when phases 1 and 2 pass.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import signal
import subprocess
import sys
import time
import traceback
from contextlib import contextmanager

import numpy as np
from scipy import stats as sps

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from refload import load_original, load_solution, load_reference_numpy  # noqa: E402

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

ALPHA = 1e-4                 # per-projection KS p-value threshold (with retry)
N_CORRECTNESS = 30_000       # samples per implementation per case (dim <= HIGHDIM_DIM)
# The original (scipy) rotates samples in O(n * dim^2), so a fixed 30k draw is very
# slow at large dim (~57 s/call at dim 2048).  Above HIGHDIM_DIM we use fewer samples:
# the two-sample KS on 1-D projections still has ample power (n=8k detects a CDF shift
# of ~0.035 at alpha=1e-4, and any genuinely wrong sampler deviates far more).
N_CORRECTNESS_HIGHDIM = 8_000
HIGHDIM_DIM = 512
PER_CALL_TIMEOUT = 150       # seconds, any single rvs() call

CORRECTNESS_DIMS = [2, 3, 4, 8, 32, 128, 256, 512, 1024, 2048]
CORRECTNESS_KAPPAS = [1.0, 50.0, 1000.0]


def correctness_n(dim, n_base):
    """Samples per case: full n_base up to HIGHDIM_DIM, fewer above (scipy is slow)."""
    return n_base if dim <= HIGHDIM_DIM else min(n_base, N_CORRECTNESS_HIGHDIM)

# --- performance timing (dual-reference adaptive) -------------------------
# Timing uses one representative kappa (the sampler's cost is essentially
# kappa-independent); correctness still sweeps many kappas.  Two reference
# implementations calibrate the measurement SIZE (they are never scored):
#   * scipy = the pinned original (also the correctness reference)
#   * numpy = verifier/reference_numpy.py, a numpy Householder sampler (faster)
# For each dim we precompute two sizes so ONE reference call takes ~TARGET_SECONDS:
# scipy_size and (larger) numpy_size, each clamped so a call's output stays within
# SIZE_CAP_OUTPUT_BYTES.  A candidate is probed once at scipy_size; if that call is
# much faster than scipy (< PROBE_FAST_THRESHOLD) it is timed at the larger
# numpy_size, else at scipy_size.  Since the two branches use different sizes, cases
# are scored by THROUGHPUT ratio (samples/s), which is size-independent in steady
# state.  When a size is memory-capped below its target the call is repeated enough
# times to fill the window.  Each measurement is REPEATS repeats -> mean +/- std.
TIMING_DIMS = [2, 3, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
TIMING_KAPPA = 100.0
REPEATS = 3
TARGET_SECONDS = 5.0                   # one reference call should take ~this long
PROBE_FAST_THRESHOLD = 1.0             # candidate < this at scipy_size -> use numpy_size
PROBE_SIZE = 4_000                     # cheap probe to estimate a per-sample rate
# Per-call output cap. Default 1.2 GB keeps peak (~4-5x) under the 8 GB container.
# Override via BENCH_SIZE_CAP_BYTES on a bigger host so very fast (e.g.
# multithreaded) candidates get large-enough calls to measure at steady state
# rather than being dominated by per-call/dispatch overhead at small sizes.
SIZE_CAP_OUTPUT_BYTES = int(os.environ.get("BENCH_SIZE_CAP_BYTES", 1_200_000_000))
MIN_SIZE = 2_000


def size_cap(dim):
    return max(MIN_SIZE, SIZE_CAP_OUTPUT_BYTES // (dim * 8))


MEM_CASE = {"dim": 256, "kappa": 100.0, "size": 200_000}

# Per-case memory is probed at min(timing_size, this-many bytes of output).  The
# memory *difference* between implementations is the working set (e.g. scipy's
# O(dim^2) rotation matrix), which is visible at any n, so we cap the size to keep
# the slow original probe quick at high dim rather than running it at the (huge)
# candidate timing size.  The headline call still shows large-output behaviour.
MEM_PER_CASE_MAX_OUTPUT_BYTES = 120_000_000


def mem_probe_size(dim, size):
    cap = max(MIN_SIZE, MEM_PER_CASE_MAX_OUTPUT_BYTES // (dim * 8))
    return min(size, cap)


class CallTimeout(Exception):
    pass


@contextmanager
def time_limit(seconds):
    def handler(signum, frame):
        raise CallTimeout(f"call exceeded {seconds}s")
    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


def unit_vector(dim, seed, negate_first=False):
    v = np.random.default_rng(seed).standard_normal(dim)
    v /= np.linalg.norm(v)
    if negate_first:
        v[0] = -abs(v[0])
        v /= np.linalg.norm(v)
    return v


# ---------------------------------------------------------------------------
# phase 1: interface
# ---------------------------------------------------------------------------

def check_interface(rvs):
    checks = []

    def add(name, fn):
        try:
            with time_limit(PER_CALL_TIMEOUT):
                fn()
            checks.append({"name": name, "ok": True})
        except Exception as e:
            checks.append({"name": name, "ok": False,
                           "error": f"{type(e).__name__}: {e}"})

    mu8 = unit_vector(8, 42)

    def shapes():
        s = rvs(mu=mu8, kappa=2.0, size=5, random_state=np.random.default_rng(0))
        assert np.asarray(s).shape == (5, 8), f"size=5 -> {np.asarray(s).shape}, want (5, 8)"
        s = rvs(mu=mu8, kappa=2.0, size=1, random_state=np.random.default_rng(0))
        assert np.asarray(s).shape == (1, 8), f"size=1 -> {np.asarray(s).shape}, want (1, 8)"
        s = rvs(mu=mu8, kappa=2.0, size=None, random_state=np.random.default_rng(0))
        assert np.asarray(s).shape == (8,), f"size=None -> {np.asarray(s).shape}, want (8,)"
        s = rvs(mu=mu8, kappa=2.0, size=(2, 3), random_state=np.random.default_rng(0))
        assert np.asarray(s).shape == (2, 3, 8), f"size=(2,3) -> {np.asarray(s).shape}, want (2, 3, 8)"
    add("output shapes (int, 1, None, tuple)", shapes)

    def dtype():
        s = np.asarray(rvs(mu=mu8, kappa=2.0, size=4,
                           random_state=np.random.default_rng(0)))
        assert s.dtype == np.float64, f"dtype {s.dtype}, want float64"
    add("float64 dtype", dtype)

    def norms():
        for dim in (2, 3, 17, 256):
            mu = unit_vector(dim, dim)
            s = rvs(mu=mu, kappa=5.0, size=200,
                    random_state=np.random.default_rng(1))
            err = np.abs(np.linalg.norm(np.asarray(s), axis=-1) - 1.0).max()
            assert err < 1e-9, f"dim={dim}: max |norm-1| = {err:.2e}"
    add("samples are unit vectors", norms)

    def determinism():
        for seed_like in (np.random.default_rng(7), 7):
            a = rvs(mu=mu8, kappa=3.0, size=100,
                    random_state=(np.random.default_rng(7)
                                  if not isinstance(seed_like, int) else seed_like))
            b = rvs(mu=mu8, kappa=3.0, size=100,
                    random_state=(np.random.default_rng(7)
                                  if not isinstance(seed_like, int) else seed_like))
            assert np.array_equal(np.asarray(a), np.asarray(b)), \
                f"same seed ({type(seed_like).__name__}) gave different samples"
    add("deterministic given a seed (Generator and int)", determinism)

    def stream_advances():
        rng = np.random.default_rng(7)
        a = rvs(mu=mu8, kappa=3.0, size=100, random_state=rng)
        b = rvs(mu=mu8, kappa=3.0, size=100, random_state=rng)
        assert not np.array_equal(np.asarray(a), np.asarray(b)), \
            "two calls on the same Generator returned identical samples"
    add("consecutive calls on one Generator differ", stream_advances)

    def validation():
        for bad in ({"mu": mu8 * 2.0, "kappa": 1.0},   # non-unit mu
                    {"mu": mu8, "kappa": -1.0},        # negative kappa
                    {"mu": mu8, "kappa": 0.0}):        # zero kappa
            try:
                rvs(size=2, random_state=np.random.default_rng(0), **bad)
            except ValueError:
                continue
            raise AssertionError(f"no ValueError for {bad}")
    add("rejects non-unit mu and kappa <= 0", validation)

    return checks


# ---------------------------------------------------------------------------
# phase 2: statistical equivalence
# ---------------------------------------------------------------------------

def _projection_pvalues(sol_rvs, orig_rvs, dim, kappa, mu, n, seed):
    """Two-sample KS p-values on projections of both sample clouds."""
    dir_rng = np.random.default_rng(seed + 1)
    dirs = [mu]
    for _ in range(2):
        w = dir_rng.standard_normal(dim)
        w /= np.linalg.norm(w)
        dirs.append(w)

    with time_limit(PER_CALL_TIMEOUT):
        xs = np.asarray(sol_rvs(mu=mu, kappa=kappa, size=n,
                                random_state=np.random.default_rng(seed + 2)))
    with time_limit(PER_CALL_TIMEOUT):
        xo = np.asarray(orig_rvs(mu=mu, kappa=kappa, size=n,
                                 random_state=np.random.default_rng(seed + 3)))

    norm_err = np.abs(np.linalg.norm(xs, axis=-1) - 1.0).max()
    if norm_err > 1e-9:
        raise AssertionError(f"solution samples not unit norm (max err {norm_err:.2e})")

    return [float(sps.ks_2samp(xs @ d, xo @ d).pvalue) for d in dirs]


def check_distribution(sol_rvs, orig_rvs, n_samples):
    cases = [(d, k, False) for d in CORRECTNESS_DIMS for k in CORRECTNESS_KAPPAS]
    cases.append((8, 50.0, True))  # mu pointing away from the north pole (rotation sign)

    results = []
    all_ok = True
    for i, (dim, kappa, negate) in enumerate(cases):
        mu = unit_vector(dim, 1000 + dim, negate_first=negate)
        n_eff = correctness_n(dim, n_samples)
        entry = {"dim": dim, "kappa": kappa, "mu": "-e1-ish" if negate else "random",
                 "n": n_eff}
        try:
            pvals = _projection_pvalues(sol_rvs, orig_rvs, dim, kappa, mu,
                                        n_eff, seed=10_000 + 17 * i)
            entry["ks_pvalues"] = [round(p, 6) for p in pvals]
            if min(pvals) < ALPHA:
                # retry once with fresh seeds and double the sample size
                pvals2 = _projection_pvalues(sol_rvs, orig_rvs, dim, kappa, mu,
                                             2 * n_eff, seed=90_000 + 17 * i)
                entry["ks_pvalues_retry"] = [round(p, 6) for p in pvals2]
                entry["ok"] = bool(min(pvals2) >= ALPHA)
            else:
                entry["ok"] = True
        except Exception as e:
            entry["ok"] = False
            entry["error"] = f"{type(e).__name__}: {e}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# phase 3: performance and memory
# ---------------------------------------------------------------------------

def _mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / n if n > 1 else 0.0
    return m, math.sqrt(var)


def _timed_call(fn, mu, kappa, size, seed):
    """One rvs() call under the per-call timeout; returns seconds elapsed."""
    rng = np.random.default_rng(seed)
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        fn(mu=mu, kappa=kappa, size=size, random_state=rng)
        return time.perf_counter() - t0


def _measure(fn, mu, kappa, size, reps, seed0):
    """Mean per-call time over `reps` calls (one 'repeat' worth of work)."""
    total = 0.0
    for i in range(reps):
        total += _timed_call(fn, mu, kappa, size, seed0 + i)
    return total / reps


def _reps_to_fill(size, rate, target):
    """Calls of `size` samples at `rate` s/sample needed to fill ~target seconds."""
    est_call = max(size * rate, 1e-9)
    return max(1, round(target / est_call))


def _calibrate(ref_rvs, mu, kappa, target, cap):
    """Probe a reference to get (size, capped, rate) so ONE call ~= target sec."""
    try:
        t_probe = _timed_call(ref_rvs, mu, kappa, PROBE_SIZE, seed=7)
    except CallTimeout:
        t_probe = float(PER_CALL_TIMEOUT)
    rate = max(t_probe / PROBE_SIZE, 1e-12)          # seconds per sample
    calib = int(target / rate)                       # size for a ~target call
    size = max(MIN_SIZE, min(calib, cap))
    return size, calib > cap, rate


def bench(sol_rvs, orig_rvs, numpy_rvs, dims, kappa, repeats):
    """Dual-reference adaptive timing.

    Per dim: calibrate scipy_size and (larger) numpy_size so one reference call
    takes ~TARGET_SECONDS.  Measure the original (scipy) at scipy_size.  Probe the
    candidate once at scipy_size to pick a regime; if it is much faster than scipy
    time it at numpy_size, else at scipy_size.  Both sides are measured
    symmetrically (one warm-up call, then `repeats` measurements).  Score each case
    by throughput ratio (size-independent)."""
    table = []
    for dim in dims:
        mu = unit_vector(dim, 2000 + dim)
        target = TARGET_SECONDS
        cap = size_cap(dim)

        # 1) calibrate the two reference sizes
        scipy_size, scipy_capped, scipy_rate = _calibrate(orig_rvs, mu, kappa, target, cap)
        numpy_size, numpy_capped, numpy_rate = _calibrate(numpy_rvs, mu, kappa, target, cap)
        numpy_size = max(numpy_size, scipy_size)     # invariant: numpy_size >= scipy_size

        # 2) measure the ORIGINAL (scipy) at scipy_size -> reference throughput
        reps_orig = _reps_to_fill(scipy_size, scipy_rate, target)
        try:
            _timed_call(orig_rvs, mu, kappa, scipy_size, seed=11)   # warm up
            o_means = [_measure(orig_rvs, mu, kappa, scipy_size, reps_orig, 100 + 10 * r)
                       for r in range(repeats)]
        except CallTimeout:
            o_means = []

        # 3) probe the CANDIDATE once at scipy_size (used only to pick the regime)
        try:
            t_probe = _timed_call(sol_rvs, mu, kappa, scipy_size, seed=500)
        except CallTimeout:
            t_probe = float(PER_CALL_TIMEOUT)
        sol_rate = max(t_probe / scipy_size, 1e-12)

        if t_probe < PROBE_FAST_THRESHOLD:
            regime, size, capped = "numpy", numpy_size, numpy_capped
        else:
            regime, size, capped = "scipy", scipy_size, scipy_capped
        reps_sol = _reps_to_fill(size, sol_rate, target)

        # 4) measure the candidate symmetrically with the original: one warm-up
        #    call, then `repeats` measurements (the probe was only for the regime).
        candidate_timed_out = False
        try:
            _timed_call(sol_rvs, mu, kappa, size, seed=513)          # warm up
            s_means = [_measure(sol_rvs, mu, kappa, size, reps_sol, 500 + 10 * r)
                       for r in range(repeats)]
        except CallTimeout:
            s_means, candidate_timed_out = [], True

        row = {"dim": dim, "kappa": kappa, "size": size, "reps": reps_sol,
               "size_regime": regime, "scipy_size": scipy_size,
               "numpy_size": numpy_size, "reps_orig": reps_orig,
               "target_s": target, "size_capped": bool(capped)}

        # The original timing out is an environment/verifier failure, not the
        # candidate's fault -> exclude this case from the score entirely.
        if not o_means:
            row.update({"t_original_ms_mean": None, "t_original_ms_std": None,
                        "t_solution_ms_mean": None, "t_solution_ms_std": None,
                        "speedup": None, "orig_Msamples_per_s": None,
                        "sol_Msamples_per_s": None,
                        "note": f"original exceeded {PER_CALL_TIMEOUT}s timeout "
                                "(case excluded from score)"})
            table.append(row)
            continue

        # A candidate timeout IS a candidate failure -> penalize it in the geomean
        # at a conservative lower-bound time (one full timeout per call) instead of
        # dropping the (worst) case, which would inflate the reported speedup.
        if not s_means:
            s_means = [float(PER_CALL_TIMEOUT)]

        om, os_ = _mean_std(o_means)   # per-call seconds, scipy at scipy_size
        sm, ss = _mean_std(s_means)    # per-call seconds, candidate at `size`
        orig_tp = scipy_size / om if om > 0 else None       # samples/s
        sol_tp = size / sm if sm > 0 else None
        speedup = (sol_tp / orig_tp) if (orig_tp and sol_tp) else None

        notes = [f"candidate timed at {regime}_size={size:,}"
                 + (f" (scipy measured at scipy_size={scipy_size:,})"
                    if regime == "numpy" else "")]
        if candidate_timed_out:
            notes.append(f"candidate exceeded {PER_CALL_TIMEOUT}s timeout; penalized "
                         "at the timeout (reported throughput is an upper bound)")
        if scipy_capped:
            notes.append(f"scipy_size capped for memory ({reps_orig} call(s)/measurement)")
        if regime == "numpy" and numpy_capped:
            notes.append(f"numpy_size capped for memory ({reps_sol} call(s)/measurement)")
        row.update({
            "t_original_ms_mean": round(om * 1e3, 3),
            "t_original_ms_std": round(os_ * 1e3, 3),
            "t_solution_ms_mean": round(sm * 1e3, 3),
            "t_solution_ms_std": round(ss * 1e3, 3),
            "speedup": round(speedup, 3) if speedup else None,
            "orig_Msamples_per_s": round(orig_tp / 1e6, 4) if orig_tp else None,
            "sol_Msamples_per_s": round(sol_tp / 1e6, 4) if sol_tp else None,
            "candidate_timed_out": candidate_timed_out,
            "note": "; ".join(notes),
        })
        table.append(row)

    speedups = [r["speedup"] for r in table if r.get("speedup")]
    geomean = (math.exp(sum(math.log(s) for s in speedups) / len(speedups))
               if speedups else None)
    return (round(geomean, 3) if geomean else None), table


def run_memprobe(kind, path, dim, kappa, size, timeout=600):
    """Peak-RSS of one rvs() call, measured in a clean subprocess."""
    cmd = [sys.executable, os.path.join(HERE, "memprobe.py"),
           "--kind", kind, "--path", path,
           "--dim", str(dim), "--kappa", str(kappa), "--size", str(size)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return {"error": r.stderr.strip()[-500:]}
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


def measure_memory_headline(solution_path, original_path):
    """The big reference call shown as the leaderboard's memory column."""
    return {
        "original": run_memprobe("original", original_path, **MEM_CASE),
        "solution": run_memprobe("solution", solution_path, **MEM_CASE),
    }


def measure_memory_per_case(solution_path, original_path, cases):
    """Peak-RSS growth per (dim, kappa, size) case, for both implementations."""
    out = []
    for dim, kappa, size in cases:
        out.append({
            "dim": dim, "kappa": kappa, "size": size,
            "original": run_memprobe("original", original_path, dim, kappa, size),
            "solution": run_memprobe("solution", solution_path, dim, kappa, size),
        })
    return out


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--solution", required=True, help="path to solution.py")
    p.add_argument("--original", required=True, help="path to pinned multivariate.py")
    p.add_argument("--out", required=True, help="result JSON path")
    p.add_argument("--run-name", default="unnamed")
    p.add_argument("--agent-stats", default=None,
                   help="agent_stats.json from the harness, embedded in the result")
    p.add_argument("--quick", action="store_true",
                   help="smaller grids for smoke testing")
    args = p.parse_args()

    global CORRECTNESS_DIMS, TARGET_SECONDS, PROBE_FAST_THRESHOLD, size_cap
    n_corr, repeats = N_CORRECTNESS, REPEATS
    timing_dims = TIMING_DIMS
    if args.quick:
        CORRECTNESS_DIMS = [3, 8, 256]
        timing_dims = [3, 8, 256]
        n_corr, repeats = 8_000, 2
        # tiny targets + small cap so a smoke run finishes in seconds
        TARGET_SECONDS = 0.3
        PROBE_FAST_THRESHOLD = 0.1
        size_cap = lambda dim: max(2_000, 20_000_000 // (dim * 8))  # noqa: E731

    result = {
        "run": args.run_name,
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "correct": False,
        "score_geomean_speedup": None,
    }
    if args.agent_stats and os.path.exists(args.agent_stats):
        with open(args.agent_stats) as f:
            result["agent"] = json.load(f)

    try:
        if not os.path.exists(args.solution):
            raise FileNotFoundError(f"{args.solution} does not exist — "
                                    "the agent produced no solution.py")
        # Embed the solution program in the (committed) result so it is stored
        # durably even though runs/ workspaces are gitignored / ephemeral.
        with open(args.solution, "rb") as f:
            _src_bytes = f.read()
        result["solution_source"] = _src_bytes.decode("utf-8", errors="replace")
        result["solution_sha256"] = hashlib.sha256(_src_bytes).hexdigest()
        orig_rvs = load_original(args.original)
        sol_rvs = load_solution(args.solution)
        numpy_rvs = load_reference_numpy()   # size-calibration reference only

        print("== phase 1: interface ==", flush=True)
        iface = check_interface(sol_rvs)
        result["interface"] = iface
        for c in iface:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['name']}"
                  + ("" if c["ok"] else f" -- {c['error']}"), flush=True)
        iface_ok = all(c["ok"] for c in iface)

        print("== phase 2: distribution (two-sample KS on projections) ==", flush=True)
        dist_ok, dist = check_distribution(sol_rvs, orig_rvs, n_corr)
        result["distribution"] = dist
        for c in dist:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] dim={c['dim']:>3} "
                  f"kappa={c['kappa']:<7} min_p="
                  f"{min(c.get('ks_pvalues_retry', c.get('ks_pvalues', [float('nan')]))):.2e}"
                  + (f" -- {c['error']}" if "error" in c else ""), flush=True)

        result["correct"] = bool(iface_ok and dist_ok)

        print("== phase 3: performance (dual-reference adaptive timing, ~"
              f"{TARGET_SECONDS:g}s targets, throughput-ratio speedup, mean±std over "
              f"{repeats} repeats) ==", flush=True)
        geomean, table = bench(sol_rvs, orig_rvs, numpy_rvs, timing_dims,
                               TIMING_KAPPA, repeats)
        result["perf"] = table
        for row in table:
            om, sm = row.get("t_original_ms_mean"), row.get("t_solution_ms_mean")
            if om is None or sm is None:
                print(f"  dim={row['dim']:>3} size={row['size']:>9,} "
                      f"reps={row['reps']}: {row.get('note','timed out')}", flush=True)
                continue
            o_thr, s_thr = row.get("orig_Msamples_per_s"), row.get("sol_Msamples_per_s")
            print(f"  dim={row['dim']:>3} [{row['size_regime']:>5}] "
                  f"size={row['size']:>9,} reps={row['reps']}: "
                  f"orig {o_thr:.3f} -> sol {s_thr:.3f} Msamp/s "
                  f"({row['speedup']}x)"
                  + (f"  [{row['note']}]" if row.get("note") else ""), flush=True)
        if result["correct"]:
            result["score_geomean_speedup"] = geomean
        else:
            result["score_geomean_speedup_invalid"] = geomean

        print("== phase 3b: peak memory (headline call) ==", flush=True)
        result["memory"] = measure_memory_headline(args.solution, args.original)
        print(json.dumps(result["memory"], indent=2), flush=True)

        print("== phase 3c: peak memory per case ==", flush=True)
        # measure memory at the same calibrated (memory-capped) sizes as timing
        mem_cases = [(r["dim"], r["kappa"], mem_probe_size(r["dim"], r["size"]))
                     for r in table]
        result["memory_per_case"] = measure_memory_per_case(
            args.solution, args.original, mem_cases)
        for c in result["memory_per_case"]:
            o = c["original"].get("call_delta_mb")
            s = c["solution"].get("call_delta_mb")
            print(f"  dim={c['dim']:>3} kappa={c['kappa']:<6} size={c['size']:>6}: "
                  f"orig ΔRSS {o if o is not None else '?'} MB -> "
                  f"sol ΔRSS {s if s is not None else '?'} MB", flush=True)

    except Exception as e:
        result["error"] = f"{type(e).__name__}: {e}"
        result["traceback"] = traceback.format_exc()
        print(f"VERIFIER ERROR: {result['error']}", file=sys.stderr, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)

    print(f"\ncorrect: {result['correct']}   "
          f"score (geomean speedup): {result['score_geomean_speedup']}", flush=True)
    print(f"result written to {args.out}", flush=True)
    sys.exit(0 if result["correct"] else 1)


if __name__ == "__main__":
    main()
