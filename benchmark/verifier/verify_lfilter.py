#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.lfilter (FIR path)."""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import json
import math
import os
import platform
import re
import sys
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "lfilter"
FUNCTION = "lfilter"
PER_CALL_TIMEOUT = 60

# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the real scipy.signal.lfilter, and no obvious
# introspection tricks to recover it.
# ---------------------------------------------------------------------------

_SUSPICIOUS_PATTERNS = [
    (re.compile(r"getattr\s*\([^)]*[\"']lfilter[\"']"), "getattr(..., 'lfilter')"),
    (re.compile(r"import_module\s*\(\s*[\"']scipy\.signal"), "importlib.import_module('scipy.signal...')"),
    (re.compile(r"sys\.modules\s*\[\s*[\"']scipy\.signal"), "sys.modules['scipy.signal...']"),
    (re.compile(r"__import__\s*\(\s*[\"']scipy\.signal"), "__import__('scipy.signal...')"),
]


def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def check_no_delegation(source):
    """Reject straightforward calls to the installed scipy.signal.lfilter."""
    tree = ast.parse(source)
    lfilter_aliases = set()       # names bound directly to lfilter itself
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
                    if alias.name == "lfilter":
                        lfilter_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_signaltools":
                        signal_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "signal":
                        signal_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        if len(chain) == 1 and chain[0] in lfilter_aliases:
            raise AssertionError("solution delegates to scipy.signal.lfilter")
        if len(chain) >= 2 and chain[-1] == "lfilter" and chain[-2] in signal_module_aliases:
            raise AssertionError("solution delegates to scipy.signal.lfilter")
        if len(chain) >= 3 and chain[-1] == "lfilter" and chain[-2] in ("signal", "_signaltools") \
                and chain[0] in scipy_aliases:
            raise AssertionError("solution delegates to scipy.signal.lfilter")


def check_no_introspection_bypass(source):
    """Reject obvious getattr/import_module/sys.modules tricks to fetch lfilter."""
    for pattern, desc in _SUSPICIOUS_PATTERNS:
        if pattern.search(source):
            raise AssertionError(f"solution appears to recover lfilter via introspection: {desc}")


def find_warnings(source):
    warnings = []
    if "_signaltools" in source:
        warnings.append("source references '_signaltools' (verify manually it is not delegation)")
    if re.search(r"\bgetattr\s*\(", source):
        warnings.append("source uses getattr() (verify manually it is not an introspection bypass)")
    return warnings


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

def _rand_array(rng, shape, dtype):
    arr = rng.standard_normal(shape)
    if np.issubdtype(np.dtype(dtype), np.complexfloating):
        arr = arr + 1j * rng.standard_normal(shape)
    return np.asarray(arr, dtype=dtype)


def _build_case(case):
    rng = np.random.default_rng(case["seed"])
    dtype = case["dtype"]
    b = _rand_array(rng, (case["nb"],), dtype)
    if case["kind"] == "FIR":
        a = np.array([1.0])
    else:
        raw = 0.25 * rng.standard_normal(case["na"] - 1)
        a = np.concatenate([[1.0], raw])
    x = _rand_array(rng, case["x_shape"], dtype)
    zi = None
    if case.get("zi"):
        axis = case["axis"]
        zi_shape = list(case["x_shape"])
        ax = axis if axis >= 0 else axis + len(zi_shape)
        zi_shape[ax] = max(len(a), len(b)) - 1
        zi = _rand_array(rng, tuple(zi_shape), dtype)
    return b, a, x, zi


CORRECTNESS_CASES = [
    dict(label="fir-1d-basic", kind="FIR", x_shape=(500,), axis=-1, nb=5, na=1,
         dtype=np.float64, zi=False, seed=1),
    dict(label="fir-2d-axis-last", kind="FIR", x_shape=(6, 400), axis=-1, nb=9, na=1,
         dtype=np.float64, zi=False, seed=2),
    dict(label="fir-2d-axis0", kind="FIR", x_shape=(400, 6), axis=0, nb=9, na=1,
         dtype=np.float64, zi=False, seed=3),
    dict(label="fir-3d-neg-axis", kind="FIR", x_shape=(4, 300, 3), axis=-2, nb=7, na=1,
         dtype=np.float32, zi=False, seed=4),
    dict(label="fir-zi-2d", kind="FIR", x_shape=(5, 200), axis=-1, nb=6, na=1,
         dtype=np.float64, zi=True, seed=5),
    dict(label="fir-zi-axis0", kind="FIR", x_shape=(200, 4), axis=0, nb=6, na=1,
         dtype=np.float64, zi=True, seed=6),
    dict(label="fir-complex-2d", kind="FIR", x_shape=(5, 250), axis=-1, nb=8, na=1,
         dtype=np.complex128, zi=False, seed=7),
    dict(label="fir-complex-zi", kind="FIR", x_shape=(3, 150), axis=-1, nb=4, na=1,
         dtype=np.complex64, zi=True, seed=8),
    dict(label="fir-single-tap", kind="FIR", x_shape=(4, 100), axis=-1, nb=1, na=1,
         dtype=np.float64, zi=False, seed=9),
    dict(label="fir-long-filter", kind="FIR", x_shape=(3, 64), axis=-1, nb=257, na=1,
         dtype=np.float64, zi=False, seed=10),
    dict(label="fir-float32-1d", kind="FIR", x_shape=(300,), axis=-1, nb=11, na=1,
         dtype=np.float32, zi=False, seed=11),
    dict(label="fir-3d-axis-last", kind="FIR", x_shape=(3, 4, 128), axis=-1, nb=15, na=1,
         dtype=np.float64, zi=False, seed=12),
    dict(label="iir-2d", kind="IIR", x_shape=(6, 400), axis=-1, nb=5, na=3,
         dtype=np.float64, zi=False, seed=13),
    dict(label="iir-2d-zi", kind="IIR", x_shape=(5, 300), axis=-1, nb=4, na=4,
         dtype=np.float64, zi=True, seed=14),
    dict(label="iir-1d", kind="IIR", x_shape=(500,), axis=-1, nb=3, na=2,
         dtype=np.float64, zi=False, seed=15),
    dict(label="iir-axis0", kind="IIR", x_shape=(300, 5), axis=0, nb=3, na=2,
         dtype=np.float64, zi=False, seed=16),
    dict(label="iir-complex", kind="IIR", x_shape=(4, 200), axis=-1, nb=3, na=3,
         dtype=np.complex128, zi=False, seed=17),
    dict(label="iir-float32", kind="IIR", x_shape=(4, 200), axis=-1, nb=3, na=3,
         dtype=np.float32, zi=False, seed=18),
]

_QUICK_LABELS = {
    "fir-1d-basic", "fir-2d-axis-last", "fir-zi-2d", "fir-complex-2d",
    "fir-2d-axis0", "iir-2d", "iir-2d-zi", "iir-complex",
}
CORRECTNESS_CASES_QUICK = [c for c in CORRECTNESS_CASES if c["label"] in _QUICK_LABELS]

INVALID_CASES = [
    dict(label="b-2d", build=lambda: (
        np.ones((1, 3)), np.array([1.0]), np.arange(5.0), -1, None)),
    dict(label="b-empty", build=lambda: (
        np.array([]), np.array([1.0]), np.arange(5.0), -1, None)),
    dict(label="a-empty", build=lambda: (
        np.array([1.0, 2.0]), np.array([]), np.arange(5.0), -1, None)),
    dict(label="x-0d", build=lambda: (
        np.array([1.0, 1.0]), np.array([1.0]), np.array(5.0), -1, None)),
    dict(label="zi-ndim-mismatch", build=lambda: (
        np.array([1.0, 1.0]), np.array([1.0]), np.ones((3, 4)), -1, np.zeros(1))),
    dict(label="zi-shape-mismatch", build=lambda: (
        np.array([1.0, 1.0, 1.0]), np.array([1.0]), np.ones((3, 4)), -1, np.zeros((3, 5)))),
    dict(label="zi-shape-mismatch-iir", build=lambda: (
        np.array([1.0, 1.0, 1.0]), np.array([1.0, -0.5, 0.1]), np.ones((3, 4)), -1, np.zeros((3, 5)))),
]
_QUICK_INVALID_LABELS = {"b-2d", "a-empty", "zi-ndim-mismatch"}
INVALID_CASES_QUICK = [c for c in INVALID_CASES if c["label"] in _QUICK_INVALID_LABELS]


def _tol_for(dtype):
    itemsize = np.dtype(dtype).itemsize
    if itemsize <= 8:  # float32 (4) / complex64 (8)
        return 1e-3, 1e-4
    return 1e-6, 1e-7


def _run_one(fn, b, a, x, axis, zi):
    if zi is None:
        return fn(b, a, x, axis=axis)
    return fn(b, a, x, axis=axis, zi=zi)


def _compare_result(actual, expected, zi_given, label, dtype):
    rtol, atol = _tol_for(dtype)
    if zi_given:
        assert isinstance(actual, tuple) and len(actual) == 2, \
            f"{label}: expected (y, zf) tuple when zi is given, got {type(actual)}"
        y_a, zf_a = actual
        y_e, zf_e = expected
    else:
        assert not isinstance(actual, tuple), \
            f"{label}: expected a plain array when zi is None, got a tuple"
        y_a, zf_a = actual, None
        y_e, zf_e = expected, None

    ya, ye = np.asarray(y_a), np.asarray(y_e)
    assert ya.shape == ye.shape, f"{label}: y shape {ya.shape} != {ye.shape}"
    assert ya.dtype == ye.dtype, f"{label}: y dtype {ya.dtype} != {ye.dtype}"
    np.testing.assert_allclose(ya, ye, rtol=rtol, atol=atol, err_msg=f"{label}: y")

    if zi_given:
        za, ze = np.asarray(zf_a), np.asarray(zf_e)
        assert za.shape == ze.shape, f"{label}: zf shape {za.shape} != {ze.shape}"
        assert za.dtype == ze.dtype, f"{label}: zf dtype {za.dtype} != {ze.dtype}"
        np.testing.assert_allclose(za, ze, rtol=rtol, atol=atol, err_msg=f"{label}: zf")


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES_QUICK if quick else CORRECTNESS_CASES
    invalid_cases = INVALID_CASES_QUICK if quick else INVALID_CASES
    results = []
    all_ok = True

    for case in cases:
        label = case["label"]
        entry = {"label": label, "kind": case["kind"]}
        try:
            b, a, x, zi = _build_case(case)
            b0, a0, x0 = b.copy(), a.copy(), x.copy()
            zi0 = zi.copy() if zi is not None else None
            with time_limit(PER_CALL_TIMEOUT):
                expected = _run_one(orig, b, a, x, case["axis"], zi)
                actual = _run_one(sol, b, a, x, case["axis"], zi)
            _compare_result(actual, expected, zi is not None, label, case["dtype"])
            np.testing.assert_array_equal(b, b0)
            np.testing.assert_array_equal(a, a0)
            np.testing.assert_array_equal(x, x0)
            if zi is not None:
                np.testing.assert_array_equal(zi, zi0)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)

    for case in invalid_cases:
        label = "invalid:" + case["label"]
        entry = {"label": label, "kind": "invalid"}
        try:
            b, a, x, axis, zi = case["build"]()
            orig_exc = None
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    _run_one(orig, b, a, x, axis, zi)
            except Exception as e:
                orig_exc = type(e)
            assert orig_exc is not None, f"{label}: pinned original unexpectedly did not raise"

            sol_exc = None
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    _run_one(sol, b, a, x, axis, zi)
            except Exception as e:
                sol_exc = type(e)
            assert sol_exc is not None, \
                f"{label}: solution did not raise (expected {orig_exc.__name__})"
            assert sol_exc is orig_exc or issubclass(sol_exc, orig_exc) or issubclass(orig_exc, sol_exc), \
                f"{label}: solution raised {sol_exc.__name__}, expected {orig_exc.__name__}"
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

    add("does not delegate to installed target", lambda: check_no_delegation(source))
    add("no obvious introspection bypass", lambda: check_no_introspection_bypass(source))

    def simple_fir():
        rng = np.random.default_rng(1000)
        b = rng.standard_normal(5)
        x = rng.standard_normal((3, 40))
        _compare_result(sol(b, [1.0], x, axis=-1), orig(b, [1.0], x, axis=-1),
                         False, "simple-fir", np.float64)
    add("matches on a simple multi-slice FIR call", simple_fir)

    def simple_iir():
        rng = np.random.default_rng(1001)
        b = rng.standard_normal(3)
        a = np.array([1.0, -0.4, 0.1])
        x = rng.standard_normal((3, 40))
        _compare_result(sol(b, a, x, axis=-1), orig(b, a, x, axis=-1),
                         False, "simple-iir", np.float64)
    add("matches on a simple multi-slice IIR call", simple_iir)

    def zi_tuple_form():
        rng = np.random.default_rng(1002)
        b = rng.standard_normal(4)
        x = rng.standard_normal((2, 30))
        zi = rng.standard_normal((2, 3))
        out = sol(b, [1.0], x, axis=-1, zi=zi)
        assert isinstance(out, tuple) and len(out) == 2, \
            f"expected (y, zf) tuple, got {type(out)}"
    add("returns (y, zf) tuple when zi is given", zi_tuple_form)

    return checks


# ---------------------------------------------------------------------------
# performance: FIR path, multi-dimensional multi-slice x
# ---------------------------------------------------------------------------

TIMING_CASES = [
    dict(label="many-tiny-slices", kind="FIR", nslices=1_500_000, nsamp=64, nb=8, axis=-1),
    dict(label="medium-slices", kind="FIR", nslices=120_000, nsamp=256, nb=31, axis=-1),
    dict(label="fewer-longer-slices", kind="FIR", nslices=20_000, nsamp=2_000, nb=127, axis=-1),
    dict(label="long-filter", kind="FIR", nslices=8_000, nsamp=8_000, nb=255, axis=-1),
    dict(label="axis0-slices", kind="FIR", nslices=60_000, nsamp=128, nb=8, axis=0),
    dict(label="iir-regression-guard", kind="IIR", nslices=5_000, nsamp=2_000, nb=15, na=4,
         axis=-1, scored=False),
]

QUICK_TIMING_CASES = [
    dict(label="many-tiny-slices", kind="FIR", nslices=20_000, nsamp=64, nb=8, axis=-1),
    dict(label="medium-slices", kind="FIR", nslices=3_000, nsamp=128, nb=15, axis=-1),
    dict(label="axis0-slices", kind="FIR", nslices=2_000, nsamp=64, nb=8, axis=0),
    dict(label="iir-regression-guard", kind="IIR", nslices=500, nsamp=256, nb=8, na=4,
         axis=-1, scored=False),
]


def _timing_shape(case):
    if case["axis"] == 0:
        return (case["nsamp"], case["nslices"])
    return (case["nslices"], case["nsamp"])


def _time_call(fn, b, a, x, axis, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(b, a, x, axis=axis)
        return (time.perf_counter() - t0) / calls


def _measure(fn, b, a, x, axis, target_seconds, repeats):
    probe = _time_call(fn, b, a, x, axis, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, b, a, x, axis, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for index, case in enumerate(cases):
        rng = np.random.default_rng(40_000 + index)
        shape = _timing_shape(case)
        b = rng.standard_normal(case["nb"])
        if case["kind"] == "FIR":
            a = np.array([1.0])
        else:
            a = np.concatenate([[1.0], 0.25 * rng.standard_normal(case.get("na", 2) - 1)])
        x = rng.standard_normal(shape)
        axis = case["axis"]

        # Warm up both implementations before collecting samples.
        orig(b, a, x, axis=axis)
        sol(b, a, x, axis=axis)

        o_calls, (om, osd) = _measure(orig, b, a, x, axis, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, b, a, x, axis, target_seconds, repeats)
        speedup = (om / sm) if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "kind": case["kind"],
            "nslices": case["nslices"],
            "nsamp": case["nsamp"],
            "nb": case["nb"],
            "axis": axis,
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
        result["warnings"] = find_warnings(source)

        orig = load_original_module_attr(args.original, "scipy.signal", FUNCTION)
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
            print(f"  {row['label']:<22} kind={row['kind']:<3} "
                  f"{row['t_original_ms_mean']:.3f} -> {row['t_solution_ms_mean']:.3f} ms "
                  f"({row['speedup']}x){tag}", flush=True)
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
