#!/usr/bin/env python3
"""Verifier for the von Mises-Fisher entropy() optimisation benchmark.

Checks the agent's ``solution.py`` (a top-level ``entropy(mu=None, kappa=1)``
function returning a scalar) against the pinned original scipy implementation
in three phases and writes a single result JSON, matching the shape produced
by ``verify.py`` (the ``rvs`` verifier) plus a top-level ``"task": "entropy"``:

1. Interface — scalar output; input validation (non-unit mu, kappa <= 0).
2. Correctness — over a (dim, kappa) grid, ``math.isclose(sol, orig,
   rel_tol=1e-9, atol=1e-12)``.
3. Performance — entropy is a lightweight, scalar-output computation, so it
   is scored by **calls/s** rather than points/s: at each dim, the function
   is called repeatedly over a RANDOMIZED stream of kappa values (so a naive
   per-(dim, kappa) memoization table cannot trivially win) for ~5s; the
   score is the geometric mean over dims of the per-dim calls/s speedup.
   Peak memory of one representative call is measured for both
   implementations in separate subprocesses (entropy allocates ~nothing, so
   only a headline call is taken).

The score is only valid when phases 1 and 2 pass.
"""

import argparse
import hashlib
import json
import math
import os
import platform
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from refload import load_original_attr, load_solution_fn  # noqa: E402
from common import (  # noqa: E402
    CallTimeout, time_limit, unit_vector, _mean_std, geomean,
    _reps_to_fill, _calibrate, run_memprobe,
    TARGET_SECONDS as _DEFAULT_TARGET_SECONDS,
    REPEATS as _DEFAULT_REPEATS,
    PER_CALL_TIMEOUT, MIN_SIZE,
)

TASK = "entropy"

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

CORRECTNESS_DIMS = [2, 3, 8, 32, 128, 256, 512, 1024, 2048]
CORRECTNESS_KAPPAS = [1.0, 50.0, 1000.0]
REL_TOL, ABS_TOL = 1e-9, 1e-12   # entropy tolerance (math.isclose)

TIMING_DIMS = [2, 3, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
TIMING_KAPPA = 100.0             # nominal label; actual kappa is randomized
REPEATS = _DEFAULT_REPEATS
TARGET_SECONDS = _DEFAULT_TARGET_SECONDS

# Randomized-kappa call stream: many distinct kappa values per dim so a
# solution cannot win merely by memoizing per-(dim, kappa) results.
STREAM_LEN = 20_000
KAPPA_LO, KAPPA_HI = 1.0, 1000.0

PROBE_CALLS = 200      # cheap probe (in calls) to estimate a per-call rate
MIN_CALLS = 50
CALL_CAP = 5_000_000   # hard upper bound on calls per measurement block

MEM_CASE = {"dim": 256, "kappa": 100.0, "size": 1}


def _kappa_stream(dim, seed, length):
    rng = np.random.default_rng(seed)
    return rng.uniform(KAPPA_LO, KAPPA_HI, size=length)


# ---------------------------------------------------------------------------
# phase 1: interface
# ---------------------------------------------------------------------------

def check_interface(fn):
    checks = []

    def add(name, f):
        try:
            with time_limit(PER_CALL_TIMEOUT):
                f()
            checks.append({"name": name, "ok": True})
        except Exception as e:
            checks.append({"name": name, "ok": False,
                           "error": f"{type(e).__name__}: {e}"})

    mu8 = unit_vector(8, 42)

    def scalar_output():
        v = fn(mu=mu8, kappa=2.0)
        arr = np.asarray(v)
        assert arr.shape == (), f"entropy returned shape {arr.shape}, want scalar"
        float(v)   # must be convertible to a python float
    add("scalar output", scalar_output)

    def validation():
        for bad in ({"mu": mu8 * 2.0, "kappa": 2.0},   # non-unit mu
                    {"mu": mu8, "kappa": 0.0},          # zero kappa
                    {"mu": mu8, "kappa": -1.0}):        # negative kappa
            try:
                fn(**bad)
            except ValueError:
                continue
            raise AssertionError(f"no ValueError for {bad}")
    add("rejects non-unit mu and kappa <= 0", validation)

    return checks


# ---------------------------------------------------------------------------
# phase 2: correctness
# ---------------------------------------------------------------------------

def check_correctness(sol, orig, dims, kappas):
    results = []
    all_ok = True
    for dim in dims:
        mu = unit_vector(dim, 1000 + dim)
        for kappa in kappas:
            entry = {"dim": dim, "kappa": kappa}
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    s = float(sol(mu=mu, kappa=kappa))
                with time_limit(PER_CALL_TIMEOUT):
                    o = float(orig(mu=mu, kappa=kappa))
                entry["sol"] = s
                entry["orig"] = o
                entry["abs_err"] = abs(s - o)
                entry["ok"] = bool(math.isclose(s, o, rel_tol=REL_TOL, abs_tol=ABS_TOL))
            except Exception as e:
                entry["ok"] = False
                entry["error"] = f"{type(e).__name__}: {e}"
            all_ok &= entry["ok"]
            results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# phase 3: performance (calls/s, randomized kappa stream) and memory
# ---------------------------------------------------------------------------

def _timed_block(fn, mu, stream, cursor, n, timeout=PER_CALL_TIMEOUT):
    """Time `n` calls drawing kappa from `stream` starting at cursor[0],
    advancing the cursor (mod len(stream)) so consecutive blocks keep moving
    through fresh values rather than repeating the same window."""
    with time_limit(timeout):
        L = len(stream)
        start = cursor[0]
        t0 = time.perf_counter()
        for i in range(n):
            fn(mu=mu, kappa=float(stream[(start + i) % L]))
        elapsed = time.perf_counter() - t0
    cursor[0] = (start + n) % L
    return elapsed


def _measure_block(fn, mu, stream, cursor, n, reps):
    """Mean time for one block of `n` calls, over `reps` blocks."""
    total = 0.0
    for _ in range(reps):
        total += _timed_block(fn, mu, stream, cursor, n)
    return total / reps


def bench(sol_fn, orig_fn, dims, repeats):
    table = []
    for dim in dims:
        mu = unit_vector(dim, 2000 + dim)
        stream = _kappa_stream(dim, 9000 + dim, STREAM_LEN)
        cursor = [0]

        # _calibrate wraps probe_call in its own time_limit, so this must NOT
        # nest another time_limit.
        def probe_call(ref_fn, n, mu=mu, stream=stream, cursor=cursor):
            L = len(stream)
            start = cursor[0]
            t0 = time.perf_counter()
            for i in range(n):
                ref_fn(mu=mu, kappa=float(stream[(start + i) % L]))
            elapsed = time.perf_counter() - t0
            cursor[0] = (start + n) % L
            return elapsed

        size, capped, rate = _calibrate(orig_fn, TARGET_SECONDS, CALL_CAP, probe_call,
                                         probe_size=PROBE_CALLS, min_size=MIN_CALLS)
        reps_orig = _reps_to_fill(size, rate, TARGET_SECONDS)

        try:
            _timed_block(orig_fn, mu, stream, cursor, size)   # warm-up
            o_means = [_measure_block(orig_fn, mu, stream, cursor, size, reps_orig)
                       for _ in range(repeats)]
        except CallTimeout:
            o_means = []

        row = {"dim": dim, "kappa": TIMING_KAPPA, "size": size,
               "target_s": TARGET_SECONDS, "size_capped": bool(capped)}

        if not o_means:
            row.update({"reps": reps_orig, "t_original_ms_mean": None, "t_original_ms_std": None,
                        "t_solution_ms_mean": None, "t_solution_ms_std": None,
                        "speedup": None, "orig_Msamples_per_s": None,
                        "sol_Msamples_per_s": None,
                        "note": f"original exceeded {PER_CALL_TIMEOUT}s timeout "
                                "(case excluded from score); throughput = calls/s "
                                "(entropy is scalar; randomized kappa stream)"})
            table.append(row)
            continue

        # probe the candidate once at `size` to pick its own reps-to-fill
        try:
            t_probe = _timed_block(sol_fn, mu, stream, cursor, size)
        except CallTimeout:
            t_probe = float(PER_CALL_TIMEOUT)
        sol_rate = max(t_probe / size, 1e-12)
        reps_sol = _reps_to_fill(size, sol_rate, TARGET_SECONDS)

        candidate_timed_out = False
        try:
            _timed_block(sol_fn, mu, stream, cursor, size)    # warm-up
            s_means = [_measure_block(sol_fn, mu, stream, cursor, size, reps_sol)
                       for _ in range(repeats)]
        except CallTimeout:
            s_means, candidate_timed_out = [], True

        if not s_means:
            s_means = [float(PER_CALL_TIMEOUT) * size]   # block-time penalty

        om, osd = _mean_std(o_means)   # seconds per block of `size` calls
        sm, ssd = _mean_std(s_means)
        orig_tp = size / om if om > 0 else None   # calls/s
        sol_tp = size / sm if sm > 0 else None
        speedup = (sol_tp / orig_tp) if (orig_tp and sol_tp) else None

        notes = ["throughput = calls/s (entropy is scalar; randomized kappa stream)"]
        if candidate_timed_out:
            notes.append(f"candidate exceeded {PER_CALL_TIMEOUT}s timeout; penalized "
                         "at the timeout (reported throughput is an upper bound)")
        if capped:
            notes.append(f"calls-per-block capped at {CALL_CAP:,}")

        row.update({
            "reps": reps_sol,
            "reps_orig": reps_orig,
            "t_original_ms_mean": round(om / size * 1e3, 6),
            "t_original_ms_std": round(osd / size * 1e3, 6),
            "t_solution_ms_mean": round(sm / size * 1e3, 6),
            "t_solution_ms_std": round(ssd / size * 1e3, 6),
            "speedup": round(speedup, 3) if speedup else None,
            "orig_Msamples_per_s": round(orig_tp / 1e6, 6) if orig_tp else None,
            "sol_Msamples_per_s": round(sol_tp / 1e6, 6) if sol_tp else None,
            "candidate_timed_out": candidate_timed_out,
            "note": "; ".join(notes),
        })
        table.append(row)

    speedups = [r.get("speedup") for r in table]
    return geomean(speedups), table


def measure_memory_headline(solution_path, original_path):
    return {
        "original": run_memprobe(TASK, "original", original_path, **MEM_CASE),
        "solution": run_memprobe(TASK, "solution", solution_path, **MEM_CASE),
    }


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

    corr_dims = CORRECTNESS_DIMS
    timing_dims = TIMING_DIMS
    repeats = REPEATS
    target_seconds = TARGET_SECONDS
    call_cap = CALL_CAP
    stream_len = STREAM_LEN
    probe_calls = PROBE_CALLS
    if args.quick:
        corr_dims = [3, 8, 256]
        timing_dims = [3, 8, 256]
        repeats = 2
        target_seconds = 0.3
        call_cap = 20_000
        stream_len = 2_000
        probe_calls = 50

    # patch module-level knobs the helper functions (bench()) close over
    globals()["TARGET_SECONDS"] = target_seconds
    globals()["CALL_CAP"] = call_cap
    globals()["STREAM_LEN"] = stream_len
    globals()["PROBE_CALLS"] = probe_calls

    result = {
        "run": args.run_name,
        "task": TASK,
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
        with open(args.solution, "rb") as f:
            _src_bytes = f.read()
        result["solution_source"] = _src_bytes.decode("utf-8", errors="replace")
        result["solution_sha256"] = hashlib.sha256(_src_bytes).hexdigest()

        orig_fn = load_original_attr(args.original, TASK)
        sol_fn = load_solution_fn(args.solution, TASK)

        print("== phase 1: interface ==", flush=True)
        iface = check_interface(sol_fn)
        result["interface"] = iface
        for c in iface:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['name']}"
                  + ("" if c["ok"] else f" -- {c['error']}"), flush=True)
        iface_ok = all(c["ok"] for c in iface)

        print(f"== phase 2: correctness (math.isclose rel_tol={REL_TOL:g} "
              f"abs_tol={ABS_TOL:g}) ==", flush=True)
        corr_ok, corr = check_correctness(sol_fn, orig_fn, corr_dims, CORRECTNESS_KAPPAS)
        result["correctness"] = corr
        for c in corr:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] dim={c['dim']:>4} "
                  f"kappa={c['kappa']:<7} abs_err={c.get('abs_err', float('nan')):.2e}"
                  + (f" -- {c['error']}" if "error" in c else ""), flush=True)

        result["correct"] = bool(iface_ok and corr_ok)

        print(f"== phase 3: performance (~{target_seconds:g}s targets, "
              f"throughput = calls/s over a randomized kappa stream, "
              f"mean±std over {repeats} repeats) ==", flush=True)
        geo, table = bench(sol_fn, orig_fn, timing_dims, repeats)
        result["perf"] = table
        for row in table:
            om, sm = row.get("t_original_ms_mean"), row.get("t_solution_ms_mean")
            if om is None or sm is None:
                print(f"  dim={row['dim']:>4} size={row['size']:>9,}: "
                      f"{row.get('note', 'timed out')}", flush=True)
                continue
            o_thr, s_thr = row.get("orig_Msamples_per_s"), row.get("sol_Msamples_per_s")
            print(f"  dim={row['dim']:>4} size={row['size']:>9,} reps={row['reps']}: "
                  f"orig {o_thr:.4f} -> sol {s_thr:.4f} Mcalls/s "
                  f"({row['speedup']}x)"
                  + (f"  [{row['note']}]" if row.get("note") else ""), flush=True)

        if result["correct"]:
            result["score_geomean_speedup"] = round(geo, 3) if geo else None
        else:
            result["score_geomean_speedup_invalid"] = round(geo, 3) if geo else None

        print("== phase 3b: peak memory (headline call) ==", flush=True)
        result["memory"] = measure_memory_headline(args.solution, args.original)
        print(json.dumps(result["memory"], indent=2), flush=True)

        # entropy allocates ~nothing; a per-case memory sweep adds little signal
        # over the headline call, so it is left empty (schema still has the key).
        result["memory_per_case"] = []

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
