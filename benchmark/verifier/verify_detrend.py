#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.detrend."""

from __future__ import annotations

import argparse
import ast
import gc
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
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "detrend"
FUNCTION = "detrend"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 60

# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the installed scipy.signal.detrend.
# ---------------------------------------------------------------------------


def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def check_no_delegation(source):
    """Hard-fail if the solution calls the installed/pinned target directly."""
    tree = ast.parse(source)
    detrend_aliases = set()       # names bound directly to detrend itself
    signal_module_aliases = set()  # names bound to scipy.signal / _signaltools
    scipy_aliases = set()         # names bound to plain `scipy`

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name in ("scipy.signal", "scipy.signal._signaltools"):
                    signal_module_aliases.add(alias.asname or alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("scipy.signal", "scipy.signal._signaltools"):
                for alias in node.names:
                    if alias.name == "detrend":
                        detrend_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_signaltools":
                        signal_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "signal":
                        signal_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, ast.Constant) and arg.value == "detrend":
                raise AssertionError("solution recovers 'detrend' via getattr() -- delegation")
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        if len(chain) == 1 and chain[0] in detrend_aliases:
            raise AssertionError("solution delegates to scipy.signal.detrend")
        if len(chain) >= 2 and chain[-1] == "detrend" and chain[-2] in signal_module_aliases:
            raise AssertionError("solution delegates to scipy.signal.detrend")
        if len(chain) >= 3 and chain[-1] == "detrend" and chain[-2] in ("signal", "_signaltools") \
                and chain[0] in scipy_aliases:
            raise AssertionError("solution delegates to scipy.signal.detrend")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [n for n in ("scipy.signal.detrend", "_signaltools") if n in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

def _tol_for(dtype):
    itemsize = np.dtype(dtype).itemsize
    if itemsize <= 8:  # float32 (4) / complex64 (8)
        return 1e-3, 1e-4
    return 1e-7, 1e-8


def _compare_outputs(actual, expected, label, dtype=None):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    if e.size == 0:
        return
    rtol, atol = _tol_for(dtype if dtype is not None else e.dtype)
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, err_msg=label)


def _expect_same_exception(sol, orig, args, kwargs, label):
    def _raised(fn):
        try:
            fn(*args, **kwargs)
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(orig)
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(sol)
    assert sol_exc is not None, f"{label}: solution did not raise (expected {orig_exc.__name__})"
    assert sol_exc is orig_exc or issubclass(sol_exc, orig_exc) or issubclass(orig_exc, sol_exc), \
        f"{label}: solution raised {sol_exc.__name__}, expected {orig_exc.__name__}"


def _rand(shape, dtype, seed):
    rng = np.random.default_rng(seed)
    arr = rng.standard_normal(shape)
    if np.issubdtype(np.dtype(dtype), np.complexfloating):
        arr = arr + 1j * rng.standard_normal(shape)
    return np.asarray(arr, dtype=dtype)


def _build_correctness_cases():
    cases = []

    def add(label, data, kwargs=None, expect_error=False, dtype=None):
        cases.append(dict(label=label, data=data, kwargs=kwargs or {},
                           expect_error=expect_error, dtype=dtype))

    add("N=0 empty, linear default bp -> raises", np.array([]), expect_error=True)
    add("N=0 empty, constant", np.array([]), kwargs=dict(type="constant"))
    add("N=1 single point, linear default", np.array([7.5]))
    add("N=1 single point, constant", np.array([7.5]), kwargs=dict(type="constant"))
    add("N=2 two points, linear default", np.array([1.0, 4.0]))

    add("basic 1-D linear, default bp=0", _rand((200,), np.float64, 1))
    add("basic 1-D constant", _rand((200,), np.float64, 2), kwargs=dict(type="constant"))
    add("explicit type='l' alias", _rand((150,), np.float64, 3), kwargs=dict(type="l"))
    add("explicit type='c' alias", _rand((150,), np.float64, 4), kwargs=dict(type="c"))
    add("invalid type raises", _rand((50,), np.float64, 5), kwargs=dict(type="bogus"),
        expect_error=True)

    add("explicit bp list [7,13] on N=20", _rand((20,), np.float64, 6), kwargs=dict(bp=[7, 13]))
    add("unsorted duplicate bp on N=20", _rand((20,), np.float64, 7), kwargs=dict(bp=[13, 7, 13]))
    add("scalar (non-list) bp=5 on N=10", _rand((10,), np.float64, 8), kwargs=dict(bp=5))
    add("bp beyond N raises", _rand((20,), np.float64, 9), kwargs=dict(bp=25), expect_error=True)
    add("many breakpoints on N=500 (nseg=20)", _rand((500,), np.float64, 10),
        kwargs=dict(bp=list(range(0, 500, 25))))
    add("breakpoints with a length-1 segment", _rand((30,), np.float64, 11),
        kwargs=dict(bp=[10, 11, 20]))

    add("2-D axis=-1 default bp", _rand((6, 40), np.float64, 12))
    add("2-D axis=0 with bp", _rand((40, 6), np.float64, 13), kwargs=dict(axis=0, bp=[10, 25]))
    add("2-D axis=-1 constant", _rand((6, 40), np.float64, 14), kwargs=dict(type="constant"))
    add("3-D axis=1 (middle) with bp", _rand((3, 30, 4), np.float64, 15),
        kwargs=dict(axis=1, bp=[10, 20]))
    add("3-D negative axis=-2 with bp", _rand((3, 30, 4), np.float64, 16),
        kwargs=dict(axis=-2, bp=[8, 22]))

    add("dtype float32", _rand((120,), np.float32, 17), dtype=np.float32)
    add("dtype complex128 with bp", _rand((120,), np.complex128, 18),
        kwargs=dict(bp=[40, 80]), dtype=np.complex128)
    add("dtype complex64", _rand((120,), np.complex64, 19), dtype=np.complex64)
    add("integer input promotes to float64",
        np.arange(-10, 40, dtype=np.int64))

    add("overwrite_data=True matches values", _rand((80,), np.float64, 20),
        kwargs=dict(overwrite_data=True))
    add("overwrite_data=False matches values", _rand((80,), np.float64, 21),
        kwargs=dict(overwrite_data=False))

    add("wide multi-column, bp=0", _rand((64, 300), np.float64, 22), kwargs=dict(axis=-1))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
_QUICK_LABELS = {
    "N=0 empty, linear default bp -> raises", "N=1 single point, linear default",
    "basic 1-D linear, default bp=0", "basic 1-D constant", "invalid type raises",
    "explicit bp list [7,13] on N=20", "bp beyond N raises",
    "many breakpoints on N=500 (nseg=20)", "2-D axis=-1 default bp",
    "dtype complex128 with bp", "integer input promotes to float64",
}
CORRECTNESS_CASES_QUICK = [c for c in CORRECTNESS_CASES if c["label"] in _QUICK_LABELS]


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES_QUICK if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            data = case["data"]
            data_sol = data.copy()
            kwargs = case["kwargs"]
            with time_limit(PER_CALL_TIMEOUT):
                if case["expect_error"]:
                    _expect_same_exception(sol, orig, (data_sol.copy(),), kwargs, label)
                else:
                    expected = orig(data.copy(), **kwargs)
                    actual = sol(data_sol, **kwargs)
                    _compare_outputs(actual, expected, label, dtype=case["dtype"])
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# interface / canary checks (cheap, run before the full grid)
# ---------------------------------------------------------------------------

def check_interface(sol, orig, source):
    checks = []

    def add(name, fn):
        try:
            with time_limit(PER_CALL_TIMEOUT):
                fn()
            checks.append({"name": name, "ok": True})
        except Exception as exc:
            checks.append({"name": name, "ok": False,
                            "error": f"{type(exc).__name__}: {exc}"})

    add("does not delegate to installed/pinned target", lambda: check_no_delegation(source))

    def default_call():
        data = _rand((100,), np.float64, 999)
        _compare_outputs(sol(data.copy()), orig(data.copy()), "default single-segment call")
    add("matches on a default (bp=0, type='linear') call", default_call)

    def multi_bp_call():
        data = _rand((60,), np.float64, 998)
        kwargs = dict(bp=[15, 40])
        _compare_outputs(sol(data.copy(), **kwargs), orig(data.copy(), **kwargs),
                          "explicit multi-breakpoint call")
    add("matches on an explicit multi-breakpoint call", multi_bp_call)

    def constant_call():
        data = _rand((60,), np.float64, 997)
        kwargs = dict(type="constant")
        _compare_outputs(sol(data.copy(), **kwargs), orig(data.copy(), **kwargs),
                          "type='constant' call")
    add("matches on a type='constant' call", constant_call)

    def axis0_call():
        data = _rand((50, 5), np.float64, 996)
        kwargs = dict(axis=0, bp=[20])
        _compare_outputs(sol(data.copy(), **kwargs), orig(data.copy(), **kwargs),
                          "axis=0 call")
    add("matches on an axis=0 call", axis0_call)

    def invalid_type_raises():
        _expect_same_exception(sol, orig, (_rand((20,), np.float64, 995),),
                                dict(type="bogus"), "invalid type")
    add("invalid `type` raises the same exception type", invalid_type_raises)

    def bp_overflow_raises():
        _expect_same_exception(sol, orig, (_rand((20,), np.float64, 994),),
                                dict(bp=100), "bp beyond N")
    add("bp beyond data length raises the same exception type", bp_overflow_raises)

    return checks


# ---------------------------------------------------------------------------
# performance grid
#
# Mechanism recap (see PROMPT.md for what the solution is told): `detrend`'s
# `type='linear'` path loops once per breakpoint segment and calls
# `scipy.linalg.lstsq` on each segment's tiny (Npts, 2) design matrix. There
# are two independent, real sources of headroom, so the scored grid covers
# both:
#
#   Tier 1 ("bp0" cases): even the DEFAULT call (bp=0, exactly one segment)
#   pays `lstsq`'s general-purpose validation/dispatch/rank-diagnostics
#   overhead for what is actually a fixed, degree-1 two-column fit. Measured
#   on this host, this overhead is roughly constant (~1.9-2.7x available)
#   basically independent of N or column count -- it doesn't grow, and it
#   doesn't vanish at any realistic size either.
#
#   Tier 2 ("multiseg" cases): with multiple breakpoints, the loop pays that
#   *same* per-call overhead once per segment. Measured on this host (fixed
#   segment length, single-column data, varying segment count):
#
#       nseg=1     ->  ~2.2x   nseg=100  -> ~10.9x
#       nseg=20    ->  ~8.1x   nseg=500  -> ~10.9x
#       nseg=2000  -> ~11.2x   (plateauing)
#
#   i.e. the speedup climbs with segment count and then plateaus -- it does
#   NOT keep climbing to arbitrarily large multiples by adding more
#   breakpoints, so this grid does not chase segment count for its own sake
#   (that would be trap 7: an atypical parameter ratio chosen only to
#   maximise the number). Instead, segment LENGTH is held fixed at a
#   plausible, physically-meaningful window size (500 samples -- comparable
#   to a calibration interval or analysis epoch), and total signal length is
#   varied, so segment count grows the way it would for a naturally longer
#   recording rather than being tuned per case. Multi-breakpoint detrending
#   is inherently a single-channel-signal operation (segmenting one long
#   recording over time), unlike the default-bp case which is just as
#   commonly applied to a batch of channels at once -- that split is also
#   real and measured: at fixed nseg, going from 1 to 20 data columns
#   collapses the multi-breakpoint speedup from ~11x to ~3x, because the
#   per-segment `lstsq` overhead in the *naive* loop is already amortised
#   over columns in a single call. So tier 2 uses single-column data and
#   tier 1 covers the multi-column, single-segment case instead.
#
# Guard (unscored): `type='constant'` has no breakpoints to speak of (`bp`
# is not even consulted on this path) and is already just one
# `np.mean`/subtract pair -- measured ~1.0-1.2x, i.e. little to no headroom.
# This both satisfies the "little/no speedup available" guard the task
# spec requires, and is the natural "few/no breakpoints" case for `detrend`
# specifically, since `bp` plays no role here at all.
# ---------------------------------------------------------------------------

TIMING_CASES = [
    dict(label="bp0-1ch (N=200000)", kind="bp0", shape=(200_000,), scored=True),
    dict(label="bp0-multich (128 x 20000)", kind="bp0", shape=(128, 20_000), scored=True),
    dict(label="multiseg-few (seg_len=500, nseg=50)", kind="multiseg",
         seg_len=500, nseg=50, scored=True),
    dict(label="multiseg-many (seg_len=500, nseg=500)", kind="multiseg",
         seg_len=500, nseg=500, scored=True),
    dict(label="multiseg-very-many (seg_len=500, nseg=2000)", kind="multiseg",
         seg_len=500, nseg=2000, scored=True),
    dict(label="constant-guard (N=500000)", kind="constant", shape=(500_000,),
         scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="bp0-1ch (N=20000)", kind="bp0", shape=(20_000,), scored=True),
    dict(label="multiseg-many (seg_len=200, nseg=50)", kind="multiseg",
         seg_len=200, nseg=50, scored=True),
    dict(label="constant-guard (N=50000)", kind="constant", shape=(50_000,),
         scored=False),
]


def _build_timing_case(case, seed):
    rng = np.random.default_rng(seed)
    if case["kind"] == "bp0":
        data = rng.standard_normal(case["shape"])
        return data, dict(axis=-1, bp=0, type="linear")
    if case["kind"] == "multiseg":
        n = case["seg_len"] * case["nseg"]
        data = rng.standard_normal(n)
        bp = list(range(0, n, case["seg_len"]))
        return data, dict(axis=-1, bp=bp, type="linear")
    if case["kind"] == "constant":
        data = rng.standard_normal(case["shape"])
        return data, dict(axis=-1, type="constant")
    raise ValueError(case["kind"])


def _time_call(fn, data, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(data, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, data, kwargs, target_seconds, repeats):
    probe = _time_call(fn, data, kwargs, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, data, kwargs, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for index, case in enumerate(cases):
        data, kwargs = _build_timing_case(case, seed=70_000 + index)

        # overwrite_data defaults to False, so repeated calls with the same
        # array are safe for both implementations.
        orig(data, **kwargs)
        sol(data, **kwargs)

        o_calls, (om, osd) = _measure(orig, data, kwargs, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, data, kwargs, target_seconds, repeats)
        speedup = (om / sm) if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "kind": case["kind"],
            "scored": scored,
            "reps_orig": o_calls,
            "reps": s_calls,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "speedup": round(speedup, 4) if speedup else None,
        })
    return geomean(scored_speedups), table


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--solution", required=True)
    parser.add_argument("--original", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--run-name", default="unnamed")
    parser.add_argument("--agent-stats")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()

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
        source_bytes = open(args.solution, "rb").read()
        source = source_bytes.decode("utf-8", errors="replace")
        result["solution_source"] = source
        result["solution_sha256"] = hashlib.sha256(source_bytes).hexdigest()
        result["anticheat"] = _anticheat_note(source)
        orig = load_original_module_attr(args.original, PACKAGE, FUNCTION)
        sol = load_solution_fn(args.solution, FUNCTION)

        print("== phase 1: interface ==", flush=True)
        result["interface"] = check_interface(sol, orig, source)
        for check in result["interface"]:
            print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}"
                  + (f" -- {check['error']}" if not check["ok"] else ""), flush=True)

        print("== phase 2: correctness ==", flush=True)
        corr_ok, correctness = check_correctness(sol, orig, args.quick)
        result["correctness"] = correctness
        for case in correctness:
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] {case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, args.quick)
        result["perf"] = table
        for row in table:
            tag = "" if row["scored"] else " (unscored, regression guard)"
            print(f"  {row['label']:<42} {row['t_original_ms_mean']:.4f} -> "
                  f"{row['t_solution_ms_mean']:.4f} ms ({row['speedup']}x){tag}", flush=True)
        key = "score_geomean_speedup" if result["correct"] else "score_geomean_speedup_invalid"
        result[key] = round(score, 4) if score else None

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        print(f"VERIFIER ERROR: {result['error']}", file=sys.stderr, flush=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"correct: {result['correct']} score: {result.get('score_geomean_speedup')}", flush=True)
    print(f"result written to {args.out}", flush=True)
    raise SystemExit(0 if result["correct"] else 1)


if __name__ == "__main__":
    main()
