#!/usr/bin/env python3
"""Verifier for the von Mises-Fisher pdf() optimisation benchmark.

Checks the agent's ``solution.py`` (a top-level ``pdf(x, mu=None, kappa=1)``
function) against the pinned original scipy implementation in three phases and
writes a single result JSON, matching the shape produced by ``verify.py``
(the ``rvs`` verifier) plus a top-level ``"task": "pdf"``:

1. Interface — output shapes for x of shape (dim,), (n, dim), (a, b, dim);
   float64 dtype; input validation (non-unit mu, kappa <= 0, last-axis
   dimension mismatch, x rows that are not unit vectors).
2. Correctness — over a (dim, kappa) grid plus a couple of batch shapes, draw
   random unit-vector points and compare ``sol`` and ``orig`` with
   ``np.allclose(rtol=1e-6, atol=1e-12)`` (pdf underflows to 0 for very
   negative logpdf; the atol handles it).
3. Performance — throughput (points/s) at each dim; the score is the
   geometric mean of per-dim speedups (solution / original). Peak memory of
   one large call is measured for both implementations in separate
   subprocesses.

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
    _reps_to_fill, _calibrate, timed_call, run_memprobe,
    TARGET_SECONDS as _DEFAULT_TARGET_SECONDS,
    REPEATS as _DEFAULT_REPEATS,
    PER_CALL_TIMEOUT, MIN_SIZE,
    size_cap,
)

TASK = "pdf"

# ---------------------------------------------------------------------------
# configuration
# ---------------------------------------------------------------------------

CORRECTNESS_DIMS = [2, 3, 8, 32, 128, 256, 512, 1024, 2048]
CORRECTNESS_KAPPAS = [1.0, 50.0, 1000.0]
RTOL, ATOL = 1e-6, 1e-12   # pdf tolerance (underflow to 0 handled by atol)

TIMING_DIMS = [2, 3, 8, 16, 32, 64, 128, 256, 512, 1024, 2048]
TIMING_KAPPA = 100.0
REPEATS = _DEFAULT_REPEATS
TARGET_SECONDS = _DEFAULT_TARGET_SECONDS

MEM_CASE = {"dim": 256, "kappa": 100.0, "size": 200_000}
MEM_PER_CASE_MAX_OUTPUT_BYTES = 120_000_000


def mem_probe_size(dim, size):
    cap = max(MIN_SIZE, MEM_PER_CASE_MAX_OUTPUT_BYTES // (dim * 8))
    return min(size, cap)


def correctness_n(dim):
    """Points per correctness case: capped so runtime stays bounded at high dim."""
    if dim >= 2048:
        return 2_000
    if dim >= 1024:
        return 5_000
    return 20_000


def _unit_points(shape, dim, seed):
    """Random unit vectors of shape `shape + (dim,)`."""
    rng = np.random.default_rng(seed)
    v = rng.standard_normal(shape + (dim,))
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
    mu = unit_vector(dim, 42)

    def shapes():
        x1 = _unit_points((), dim, 1)
        out = np.asarray(fn(x1, mu=mu, kappa=2.0))
        assert out.shape == (), f"x shape (dim,) -> {out.shape}, want ()"
        xn = _unit_points((5,), dim, 2)
        out = np.asarray(fn(xn, mu=mu, kappa=2.0))
        assert out.shape == (5,), f"x shape (n,dim) -> {out.shape}, want (5,)"
        xab = _unit_points((2, 3), dim, 3)
        out = np.asarray(fn(xab, mu=mu, kappa=2.0))
        assert out.shape == (2, 3), f"x shape (a,b,dim) -> {out.shape}, want (2, 3)"
    add("output shapes ((dim,), (n,dim), (a,b,dim))", shapes)

    def dtype():
        xn = _unit_points((5,), dim, 2)
        out = np.asarray(fn(xn, mu=mu, kappa=2.0))
        assert out.dtype == np.float64, f"dtype {out.dtype}, want float64"
    add("float64 dtype", dtype)

    def validation():
        xn = _unit_points((5,), dim, 2)

        try:
            fn(xn, mu=mu * 2.0, kappa=2.0)
        except ValueError:
            pass
        else:
            raise AssertionError("no ValueError for non-unit mu")

        for k in (0.0, -1.0):
            try:
                fn(xn, mu=mu, kappa=k)
            except ValueError:
                pass
            else:
                raise AssertionError(f"no ValueError for kappa={k}")

        x_wrong_dim = xn[:, :-1]  # shape (5, dim-1): last-axis mismatch
        try:
            fn(x_wrong_dim, mu=mu, kappa=2.0)
        except ValueError:
            pass
        else:
            raise AssertionError("no ValueError for last-axis dim mismatch")

        x_bad_norm = xn.copy()
        x_bad_norm[0] = x_bad_norm[0] * 2.0
        try:
            fn(x_bad_norm, mu=mu, kappa=2.0)
        except ValueError:
            pass
        else:
            raise AssertionError("no ValueError for non-unit x rows")
    add("rejects non-unit mu, kappa<=0, dim mismatch, non-unit x rows", validation)

    return checks


# ---------------------------------------------------------------------------
# phase 2: correctness
# ---------------------------------------------------------------------------

def _compare(sol, orig, x, mu, kappa, entry):
    with time_limit(PER_CALL_TIMEOUT):
        so = np.asarray(sol(x, mu=mu, kappa=kappa), dtype=np.float64)
    with time_limit(PER_CALL_TIMEOUT):
        oo = np.asarray(orig(x, mu=mu, kappa=kappa), dtype=np.float64)
    diff = np.abs(so - oo)
    max_abs_err = float(diff.max()) if diff.size else 0.0
    denom = np.maximum(np.abs(oo), 1e-300)
    max_rel_err = float((diff / denom).max()) if diff.size else 0.0
    ok = bool(np.allclose(so, oo, rtol=RTOL, atol=ATOL))
    entry.update({"ok": ok, "max_abs_err": max_abs_err, "max_rel_err": max_rel_err})


def check_correctness(sol, orig, dims, kappas):
    results = []
    all_ok = True
    idx = 0
    for dim in dims:
        for kappa in kappas:
            idx += 1
            mu = unit_vector(dim, 1000 + dim)
            n = correctness_n(dim)
            entry = {"dim": dim, "kappa": kappa, "n": n}
            try:
                x = _unit_points((n,), dim, 5000 + 17 * idx)
                _compare(sol, orig, x, mu, kappa, entry)
            except Exception as e:
                entry["ok"] = False
                entry["error"] = f"{type(e).__name__}: {e}"
            all_ok &= entry["ok"]
            results.append(entry)

    # a couple of extra batch shapes to exercise (dim,) and (a,b,dim) inputs
    dim, kappa = 8, 50.0
    mu = unit_vector(dim, 777)
    for shape_name, shape, seed in (("scalar-x", (), 6001), ("batch3d", (4, 5), 6002)):
        entry = {"dim": dim, "kappa": kappa, "shape": shape_name}
        try:
            x = _unit_points(shape, dim, seed)
            _compare(sol, orig, x, mu, kappa, entry)
        except Exception as e:
            entry["ok"] = False
            entry["error"] = f"{type(e).__name__}: {e}"
        all_ok &= entry["ok"]
        results.append(entry)

    return all_ok, results


# ---------------------------------------------------------------------------
# phase 3: performance and memory
# ---------------------------------------------------------------------------

def _timed_call(fn, x, mu, kappa):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        fn(x, mu=mu, kappa=kappa)
        return time.perf_counter() - t0


def _measure(fn, x, mu, kappa, reps):
    total = 0.0
    for _ in range(reps):
        total += _timed_call(fn, x, mu, kappa)
    return total / reps


def bench(sol_fn, orig_fn, dims, kappa, repeats):
    """Single-reference timing: calibrate off the original, measure both at the
    same size (logpdf/pdf are cheap and O(n*dim), so a dual-reference regime
    like rvs's is unnecessary)."""
    table = []
    for dim in dims:
        mu = unit_vector(dim, 2000 + dim)
        cap = size_cap(dim)

        def probe_call(ref_fn, size, dim=dim, mu=mu, kappa=kappa):
            x = _unit_points((size,), dim, 42)
            return timed_call(ref_fn, x, mu=mu, kappa=kappa)

        size, capped, rate = _calibrate(orig_fn, TARGET_SECONDS, cap, probe_call)
        reps = _reps_to_fill(size, rate, TARGET_SECONDS)

        # build x ONCE before timing so timing measures only the fn call
        x = _unit_points((size,), dim, 123)

        try:
            _timed_call(orig_fn, x, mu, kappa)   # warm-up
            o_means = [_measure(orig_fn, x, mu, kappa, reps) for _ in range(repeats)]
        except CallTimeout:
            o_means = []

        row = {"dim": dim, "kappa": kappa, "size": size, "reps": reps,
               "target_s": TARGET_SECONDS, "size_capped": bool(capped)}

        if not o_means:
            row.update({"t_original_ms_mean": None, "t_original_ms_std": None,
                        "t_solution_ms_mean": None, "t_solution_ms_std": None,
                        "speedup": None, "orig_Msamples_per_s": None,
                        "sol_Msamples_per_s": None,
                        "note": f"original exceeded {PER_CALL_TIMEOUT}s timeout "
                                "(case excluded from score); throughput = points/s"})
            table.append(row)
            continue

        candidate_timed_out = False
        try:
            _timed_call(sol_fn, x, mu, kappa)     # warm-up
            s_means = [_measure(sol_fn, x, mu, kappa, reps) for _ in range(repeats)]
        except CallTimeout:
            s_means, candidate_timed_out = [], True

        if not s_means:
            s_means = [float(PER_CALL_TIMEOUT)]

        om, osd = _mean_std(o_means)
        sm, ssd = _mean_std(s_means)
        orig_tp = size / om if om > 0 else None
        sol_tp = size / sm if sm > 0 else None
        speedup = (sol_tp / orig_tp) if (orig_tp and sol_tp) else None

        notes = ["throughput = points/s"]
        if candidate_timed_out:
            notes.append(f"candidate exceeded {PER_CALL_TIMEOUT}s timeout; penalized "
                         "at the timeout (reported throughput is an upper bound)")
        if capped:
            notes.append(f"size capped for memory ({reps} call(s)/measurement)")

        row.update({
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

        print("== phase 1: interface ==", flush=True)
        iface = check_interface(sol_fn)
        result["interface"] = iface
        for c in iface:
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] {c['name']}"
                  + ("" if c["ok"] else f" -- {c['error']}"), flush=True)
        iface_ok = all(c["ok"] for c in iface)

        print(f"== phase 2: correctness (allclose rtol={RTOL:g} atol={ATOL:g}) ==",
              flush=True)
        corr_ok, corr = check_correctness(sol_fn, orig_fn, corr_dims, CORRECTNESS_KAPPAS)
        result["correctness"] = corr
        for c in corr:
            label = f"dim={c['dim']:>4} kappa={c.get('kappa', '?'):<7}"
            if "shape" in c:
                label += f" shape={c['shape']}"
            print(f"  [{'ok' if c['ok'] else 'FAIL'}] {label} "
                  f"max_abs_err={c.get('max_abs_err', float('nan')):.2e}"
                  + (f" -- {c['error']}" if "error" in c else ""), flush=True)

        result["correct"] = bool(iface_ok and corr_ok)

        print(f"== phase 3: performance (~{target_seconds:g}s targets, "
              f"throughput = points/s, mean±std over {repeats} repeats) ==", flush=True)
        geo, table = bench(sol_fn, orig_fn, timing_dims, TIMING_KAPPA, repeats)
        result["perf"] = table
        for row in table:
            om, sm = row.get("t_original_ms_mean"), row.get("t_solution_ms_mean")
            if om is None or sm is None:
                print(f"  dim={row['dim']:>4} size={row['size']:>9,} "
                      f"reps={row['reps']}: {row.get('note', 'timed out')}", flush=True)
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
        mem_cases = [(r["dim"], r["kappa"], mem_probe_size(r["dim"], r["size"]))
                     for r in table if r.get("size")]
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
