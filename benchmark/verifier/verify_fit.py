#!/usr/bin/env python3
"""Verifier for the von Mises-Fisher fit() optimisation benchmark.

Checks the agent's ``solution.py`` (a top-level ``fit(x)`` function returning
``(mu, kappa)``) against the pinned original scipy implementation in three
phases and writes a single result JSON, matching the shape produced by
``verify.py`` (the ``rvs`` verifier) plus a top-level ``"task": "fit"``:

1. Interface — output shapes/dtype of ``(mu, kappa)``; input validation
   (``x.ndim != 2``, rows of `x` that are not unit vectors).
2. Correctness — data is drawn from the ORIGINAL ``rvs`` at a known
   ``(mu0, kappa0)``; both the original and the solution are fit on the SAME
   data, and the estimates must agree with each other (same estimator, so
   they must match closely — not merely agree with the true kappa0):
   ``cos(mu_sol, mu_orig) > 1 - 1e-6`` and
   ``abs(k_sol - k_orig) / k_orig < 1e-4``.
3. Performance — throughput (points/s): data is generated once per dim (at a
   fixed representative kappa) and both implementations are timed on the
   same input; the score is the geometric mean over dims of the per-dim
   throughput speedup. Peak memory is measured per case and as a headline
   call in separate subprocesses.

The score is only valid when phases 1 and 2 pass.
"""

import argparse
import hashlib
import json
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
    size_cap,
)

TASK = "fit"

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

CORRECTNESS_DIMS = [2, 3, 8, 32, 128, 256, 512, 1024, 2048]
CORRECTNESS_TRUE_KAPPAS = [10.0, 200.0]
COS_MIN = 1 - 1e-6
K_REL_TOL = 1e-4

TIMING_DIMS = [2, 3, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
TIMING_KAPPA = 100.0     # true kappa used to generate the timing dataset
REPEATS = _DEFAULT_REPEATS
TARGET_SECONDS = _DEFAULT_TARGET_SECONDS

MEM_CASE = {"dim": 256, "kappa": 100.0, "size": 100_000}
MEM_PER_CASE_MAX_OUTPUT_BYTES = 120_000_000


def mem_probe_size(dim, size):
    cap = max(MIN_SIZE, MEM_PER_CASE_MAX_OUTPUT_BYTES // (dim * 8))
    return min(size, cap)


def correctness_n(dim):
    """Data-generation size per correctness case: bounded at high dim since
    the original rvs's O(n*dim^2) rotation is slow there."""
    return 2_000 if dim >= 512 else 5_000


def _random_unit_rows(dim, n, seed):
    """Random unit vectors, NOT vMF-distributed -- only used for interface
    shape/validation checks where the actual distribution doesn't matter."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return v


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

    dim = 8

    def shapes():
        x = _random_unit_rows(dim, 200, 1)
        mu, kappa = fn(x)
        mu = np.asarray(mu)
        assert mu.shape == (dim,), f"mu shape {mu.shape}, want ({dim},)"
        assert np.issubdtype(mu.dtype, np.floating), f"mu dtype {mu.dtype}, want float"
        k = float(kappa)
        assert k > 0, f"kappa={k}, want > 0"
    add("output (mu shape (dim,), kappa > 0 scalar)", shapes)

    def validation():
        x1d = _random_unit_rows(dim, 1, 2)[0]          # 1-D: shape (dim,)
        x3d = _random_unit_rows(dim, 24, 3).reshape(4, 6, dim)   # 3-D
        for bad, name in ((x1d, "1-D"), (x3d, "3-D")):
            try:
                fn(bad)
            except ValueError:
                continue
            raise AssertionError(f"no ValueError for {name} x")

        x = _random_unit_rows(dim, 50, 4)
        x_bad = x.copy()
        x_bad[0] = x_bad[0] * 2.0    # break unit norm on one row
        try:
            fn(x_bad)
        except ValueError:
            pass
        else:
            raise AssertionError("no ValueError for non-unit x rows")
    add("rejects x.ndim != 2 and non-unit x rows", validation)

    return checks


# ---------------------------------------------------------------------------
# phase 2: correctness
# ---------------------------------------------------------------------------

def check_correctness(sol, orig, orig_rvs, dims, true_kappas):
    results = []
    all_ok = True
    idx = 0
    for dim in dims:
        n = correctness_n(dim)
        mu0 = unit_vector(dim, 3000 + dim)
        for k0 in true_kappas:
            idx += 1
            entry = {"dim": dim, "true_kappa": k0, "n": n}
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    x = np.asarray(orig_rvs(mu=mu0, kappa=k0, size=n,
                                            random_state=np.random.default_rng(50_000 + 17 * idx)))
                with time_limit(PER_CALL_TIMEOUT):
                    mu_s, k_s = sol(x)
                with time_limit(PER_CALL_TIMEOUT):
                    mu_o, k_o = orig(x)
                mu_s = np.asarray(mu_s, dtype=np.float64)
                mu_o = np.asarray(mu_o, dtype=np.float64)
                k_s, k_o = float(k_s), float(k_o)
                cos = float(np.dot(mu_s, mu_o) /
                            (np.linalg.norm(mu_s) * np.linalg.norm(mu_o)))
                k_rel_err = abs(k_s - k_o) / k_o if k_o else float("inf")
                entry.update({"cos": cos, "k_sol": k_s, "k_orig": k_o,
                             "k_rel_err": k_rel_err})
                entry["ok"] = bool(cos > COS_MIN and k_rel_err < K_REL_TOL)
            except Exception as e:
                entry["ok"] = False
                entry["error"] = f"{type(e).__name__}: {e}"
            all_ok &= entry["ok"]
            results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# phase 3: performance (points/s) and memory
# ---------------------------------------------------------------------------

def _timed_call(fn, x):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        fn(x)
        return time.perf_counter() - t0


def _measure(fn, x, reps):
    total = 0.0
    for _ in range(reps):
        total += _timed_call(fn, x)
    return total / reps


def bench(sol_fn, orig_fn, orig_rvs, dims, kappa, repeats):
    """Single-reference timing: calibrate size off the original's `fit`, then
    build the (size, dim) dataset ONCE (via orig_rvs, excluded from timing)
    and time both implementations on that same data."""
    table = []
    for dim in dims:
        mu = unit_vector(dim, 2000 + dim)
        cap = size_cap(dim)

        def probe_call(ref_fn, n, mu=mu):
            x = np.asarray(orig_rvs(mu=mu, kappa=kappa, size=n,
                                    random_state=np.random.default_rng(777)))
            t0 = time.perf_counter()
            ref_fn(x)
            return time.perf_counter() - t0

        size, capped, rate = _calibrate(orig_fn, TARGET_SECONDS, cap, probe_call,
                                         probe_size=min(4_000, cap), min_size=MIN_SIZE)
        reps_orig = _reps_to_fill(size, rate, TARGET_SECONDS)

        # build the timing dataset ONCE; fit() doesn't mutate x, so it's safe
        # to reuse across every timed call (data-gen excluded from timing).
        x = np.asarray(orig_rvs(mu=mu, kappa=kappa, size=size,
                                random_state=np.random.default_rng(4242 + dim)))

        try:
            _timed_call(orig_fn, x)   # warm-up
            o_means = [_measure(orig_fn, x, reps_orig) for _ in range(repeats)]
        except CallTimeout:
            o_means = []

        row = {"dim": dim, "kappa": kappa, "size": size,
               "target_s": TARGET_SECONDS, "size_capped": bool(capped)}

        if not o_means:
            row.update({"reps": reps_orig, "t_original_ms_mean": None, "t_original_ms_std": None,
                        "t_solution_ms_mean": None, "t_solution_ms_std": None,
                        "speedup": None, "orig_Msamples_per_s": None,
                        "sol_Msamples_per_s": None,
                        "note": f"original exceeded {PER_CALL_TIMEOUT}s timeout "
                                "(case excluded from score); throughput = points/s (fit)"})
            table.append(row)
            continue

        # probe the candidate once at `size` to pick its own reps-to-fill
        try:
            t_probe = _timed_call(sol_fn, x)
        except CallTimeout:
            t_probe = float(PER_CALL_TIMEOUT)
        sol_rate = max(t_probe / size, 1e-12)
        reps_sol = _reps_to_fill(size, sol_rate, TARGET_SECONDS)

        candidate_timed_out = False
        try:
            _timed_call(sol_fn, x)    # warm-up
            s_means = [_measure(sol_fn, x, reps_sol) for _ in range(repeats)]
        except CallTimeout:
            s_means, candidate_timed_out = [], True

        if not s_means:
            s_means = [float(PER_CALL_TIMEOUT)]

        om, osd = _mean_std(o_means)
        sm, ssd = _mean_std(s_means)
        orig_tp = size / om if om > 0 else None   # points/s
        sol_tp = size / sm if sm > 0 else None
        speedup = (sol_tp / orig_tp) if (orig_tp and sol_tp) else None

        notes = ["throughput = points/s (fit)"]
        if candidate_timed_out:
            notes.append(f"candidate exceeded {PER_CALL_TIMEOUT}s timeout; penalized "
                         "at the timeout (reported throughput is an upper bound)")
        if capped:
            notes.append(f"size capped for memory ({reps_orig} call(s)/measurement)")

        row.update({
            "reps": reps_sol,
            "reps_orig": reps_orig,
            "t_original_ms_mean": round(om * 1e3, 3),
            "t_original_ms_std": round(osd * 1e3, 3),
            "t_solution_ms_mean": round(sm * 1e3, 3),
            "t_solution_ms_std": round(ssd * 1e3, 3),
            "speedup": round(speedup, 3) if speedup else None,
            "orig_Msamples_per_s": round(orig_tp / 1e6, 4) if orig_tp else None,
            "sol_Msamples_per_s": round(sol_tp / 1e6, 4) if sol_tp else None,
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


def measure_memory_per_case(solution_path, original_path, cases):
    out = []
    for dim, kappa, size in cases:
        out.append({
            "dim": dim, "kappa": kappa, "size": size,
            "original": run_memprobe(TASK, "original", original_path, dim, kappa, size),
            "solution": run_memprobe(TASK, "solution", solution_path, dim, kappa, size),
        })
    return out


def _pick_mem_dims(dims, k=4):
    """A handful of evenly-spaced dims (fit's memory probe re-generates data
    via memprobe.py's internal random unit vectors, so a full sweep over
    every timing dim adds runtime without much extra signal)."""
    if len(dims) <= k:
        return list(dims)
    idxs = sorted({round(i * (len(dims) - 1) / (k - 1)) for i in range(k)})
    return [dims[i] for i in idxs]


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
    cap_fn = size_cap
    if args.quick:
        corr_dims = [3, 8, 256]
        timing_dims = [3, 8, 256]
        repeats = 2
        target_seconds = 0.3
        cap_fn = lambda dim: max(2_000, 20_000_000 // (dim * 8))  # noqa: E731

    # patch module-level knobs the helper functions (bench()) close over
    globals()["TARGET_SECONDS"] = target_seconds
    globals()["size_cap"] = cap_fn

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
        orig_rvs = load_original_attr(args.original, "rvs")

        print("== phase 1: interface ==", flush=True)
        iface = check_interface(sol_fn)
        result["interface"] = iface
        for c in iface:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['name']}"
                  + ("" if c["ok"] else f" -- {c['error']}"), flush=True)
        iface_ok = all(c["ok"] for c in iface)

        print("== phase 2: correctness (fit vs original fit, same data; "
              f"cos > {COS_MIN:g}, |dk|/k < {K_REL_TOL:g}) ==", flush=True)
        corr_ok, corr = check_correctness(sol_fn, orig_fn, orig_rvs,
                                          corr_dims, CORRECTNESS_TRUE_KAPPAS)
        result["correctness"] = corr
        for c in corr:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] dim={c['dim']:>4} "
                  f"true_kappa={c['true_kappa']:<7} cos={c.get('cos', float('nan')):.8f} "
                  f"k_rel_err={c.get('k_rel_err', float('nan')):.2e}"
                  + (f" -- {c['error']}" if "error" in c else ""), flush=True)

        result["correct"] = bool(iface_ok and corr_ok)

        print(f"== phase 3: performance (~{target_seconds:g}s targets, "
              f"throughput = points/s, mean±std over {repeats} repeats) ==", flush=True)
        geo, table = bench(sol_fn, orig_fn, orig_rvs, timing_dims, TIMING_KAPPA, repeats)
        result["perf"] = table
        for row in table:
            om, sm = row.get("t_original_ms_mean"), row.get("t_solution_ms_mean")
            if om is None or sm is None:
                print(f"  dim={row['dim']:>4} size={row['size']:>9,}: "
                      f"{row.get('note', 'timed out')}", flush=True)
                continue
            o_thr, s_thr = row.get("orig_Msamples_per_s"), row.get("sol_Msamples_per_s")
            print(f"  dim={row['dim']:>4} size={row['size']:>9,} reps={row['reps']}: "
                  f"orig {o_thr:.3f} -> sol {s_thr:.3f} Mpoints/s "
                  f"({row['speedup']}x)"
                  + (f"  [{row['note']}]" if row.get("note") else ""), flush=True)

        if result["correct"]:
            result["score_geomean_speedup"] = round(geo, 3) if geo else None
        else:
            result["score_geomean_speedup_invalid"] = round(geo, 3) if geo else None

        print("== phase 3b: peak memory (headline call) ==", flush=True)
        result["memory"] = measure_memory_headline(args.solution, args.original)
        print(json.dumps(result["memory"], indent=2), flush=True)

        print("== phase 3c: peak memory per case ==", flush=True)
        mem_dims = _pick_mem_dims(timing_dims)
        size_by_dim = {r["dim"]: r["size"] for r in table if r.get("size")}
        mem_cases = [(d, TIMING_KAPPA, mem_probe_size(d, size_by_dim[d]))
                     for d in mem_dims if d in size_by_dim]
        result["memory_per_case"] = measure_memory_per_case(
            args.solution, args.original, mem_cases)
        for c in result["memory_per_case"]:
            o = c["original"].get("call_delta_mb")
            s = c["solution"].get("call_delta_mb")
            print(f"  dim={c['dim']:>4} kappa={c['kappa']:<6} size={c['size']:>6}: "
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
