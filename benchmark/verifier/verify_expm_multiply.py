#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.sparse.linalg.expm_multiply."""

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
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "expm-multiply"
FUNCTION = "expm_multiply"
PACKAGE = "scipy.sparse.linalg"
PER_CALL_TIMEOUT = 90


# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the real scipy.sparse.linalg.expm_multiply, or
# to the private helper functions that constitute its actual implementation
# (calling those under a different name is still delegation to the reference
# computation, not a fix).
# ---------------------------------------------------------------------------

_TARGET_NAME = "expm_multiply"
_PRIVATE_HELPER_NAMES = (
    "_expm_multiply_interval",
    "_expm_multiply_simple",
    "_expm_multiply_simple_core",
    "_expm_multiply_interval_core_0",
    "_expm_multiply_interval_core_1",
    "_expm_multiply_interval_core_2",
)
_BLOCKED_NAMES = (_TARGET_NAME,) + _PRIVATE_HELPER_NAMES
_MODULE_NAMES = ("scipy.sparse.linalg", "scipy.sparse.linalg._expm_multiply")


def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def check_no_delegation(source):
    """Hard-fail if the solution calls the installed/pinned target (or its
    private implementation helpers) directly."""
    tree = ast.parse(source)
    direct_aliases = set()   # names bound directly to a blocked name
    module_aliases = set()   # names bound to scipy.sparse.linalg / ._expm_multiply
    scipy_aliases = set()    # names bound to the scipy module
    sparse_aliases = set()   # names bound to scipy.sparse

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.sparse":
                    sparse_aliases.add(alias.asname or "scipy.sparse")
                elif alias.name in _MODULE_NAMES:
                    module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module in _MODULE_NAMES:
                for alias in node.names:
                    if alias.name in _BLOCKED_NAMES:
                        direct_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_expm_multiply":
                        module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.sparse":
                for alias in node.names:
                    if alias.name == "linalg":
                        module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "sparse":
                        sparse_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        # bare `expm_multiply(...)` / `_expm_multiply_interval(...)` etc.
        if len(chain) == 1 and chain[0] in direct_aliases:
            raise AssertionError(f"solution delegates to {chain[0]}")
        # `alias.expm_multiply(...)` where alias is a bound module alias
        if len(chain) >= 2 and chain[-1] in _BLOCKED_NAMES and chain[-2] in module_aliases:
            raise AssertionError(f"solution delegates to scipy...{chain[-1]}")
        # `scipy.sparse.linalg.expm_multiply(...)` via a bound `scipy` alias
        if len(chain) >= 3 and chain[-1] in _BLOCKED_NAMES and chain[-2] == "linalg" \
                and chain[-3] == "sparse" and chain[0] in scipy_aliases:
            raise AssertionError(f"solution delegates to scipy.sparse.linalg.{chain[-1]}")
        # `scipy.sparse.linalg.expm_multiply(...)` via a bound `scipy.sparse` alias
        if len(chain) >= 2 and chain[-1] in _BLOCKED_NAMES and chain[-2] == "linalg" \
                and chain[0] in sparse_aliases:
            raise AssertionError(f"solution delegates to scipy.sparse.linalg.{chain[-1]}")


ANTICHEAT_NEEDLES = (
    "scipy.sparse.linalg.expm_multiply",
    "_expm_multiply_interval",
    "_expm_multiply_simple",
)


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

def _make_A(n, density, seed, fmt="csr", dtype=np.float64, complex_=False):
    rng = np.random.default_rng(seed)
    A = sp.random_array((n, n), density=density, random_state=rng, format=fmt)
    if complex_:
        rng2 = np.random.default_rng(seed + 100_000)
        A = A + 1j * sp.random_array((n, n), density=density, random_state=rng2, format=fmt)
    else:
        A = A.astype(dtype)
    return A


def _tol_for(dtype):
    itemsize = np.dtype(dtype).itemsize
    if itemsize <= 8:  # float32 (4) / complex64 (8) -- not expected, defensive
        return 1e-4, 1e-5
    return 1e-8, 1e-10


def _compare_result(actual, expected, label):
    assert not sp.issparse(actual), f"{label}: expected a dense ndarray, got a sparse result"
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    rtol, atol = _tol_for(e.dtype)
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, err_msg=label)


# --- correctness cases -----------------------------------------------------

def _case_core0():
    # n=50, density=0.95, seed=202: q=4 <= s for this A -> core_0 branch.
    A = _make_A(50, 0.95, seed=202)
    B = np.random.default_rng(301).random((50, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=5, endpoint=True)


def _case_core1_tiny():
    A = _make_A(8, 0.5, seed=202)
    B = np.random.default_rng(302).random((8, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=5, endpoint=True)


def _case_core1_moderate():
    A = _make_A(50, 0.3, seed=203)
    B = np.random.default_rng(303).random((50, 3))
    return dict(A=A, B=B, start=0.0, stop=2.0, num=15, endpoint=True)


def _case_core2_tiny():
    A = _make_A(20, 0.8, seed=204)
    B = np.random.default_rng(304).random((20, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=6, endpoint=True)


def _case_core2_moderate():
    A = _make_A(50, 0.3, seed=205)
    B = np.random.default_rng(305).random((50, 3))
    return dict(A=A, B=B, start=0.0, stop=2.0, num=10, endpoint=True)


def _case_single_point():
    A = _make_A(30, 0.4, seed=206)
    B = np.random.default_rng(306).random((30, 2))
    return dict(A=A, B=B, start=None, stop=None, num=None, endpoint=None)


def _case_single_point_vector_B():
    A = _make_A(30, 0.4, seed=207)
    B = np.random.default_rng(307).random(30)
    return dict(A=A, B=B, start=None, stop=None, num=None, endpoint=None)


def _case_interval_vector_B():
    A = _make_A(15, 0.5, seed=208)
    B = np.random.default_rng(308).random(15)
    return dict(A=A, B=B, start=0.0, stop=1.0, num=6, endpoint=True)


def _case_endpoint_false():
    A = _make_A(15, 0.5, seed=209)
    B = np.random.default_rng(309).random((15, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=6, endpoint=False)


def _case_traceA_given():
    A = _make_A(15, 0.5, seed=210)
    B = np.random.default_rng(310).random((15, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=6, endpoint=True, traceA=0.37)


def _case_negative_time_range():
    A = _make_A(15, 0.5, seed=211)
    B = np.random.default_rng(311).random((15, 2))
    return dict(A=A, B=B, start=-1.0, stop=1.0, num=7, endpoint=True)


def _case_complex():
    A = _make_A(10, 0.5, seed=212, complex_=True)
    rng = np.random.default_rng(312)
    B = rng.random((10, 2)) + 1j * rng.random((10, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=5, endpoint=True)


def _case_complex_single_point():
    A = _make_A(10, 0.5, seed=213, complex_=True)
    rng = np.random.default_rng(313)
    B = rng.random((10, 2)) + 1j * rng.random((10, 2))
    return dict(A=A, B=B, start=None, stop=None, num=None, endpoint=None)


def _case_csc_format():
    A = _make_A(15, 0.4, seed=214, fmt="csc")
    B = np.random.default_rng(314).random((15, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=5, endpoint=True)


def _case_old_style_matrix():
    A = sp.csr_matrix(_make_A(15, 0.4, seed=215))
    B = np.random.default_rng(315).random((15, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=5, endpoint=True)


def _case_moderate_scale():
    A = _make_A(100, 0.05, seed=216)
    B = np.random.default_rng(316).random((100, 4))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=20, endpoint=True)


CORRECTNESS_CASES = [
    dict(label="core0-few-timepoints-le-s", build=_case_core0),
    dict(label="core1-tiny", build=_case_core1_tiny),
    dict(label="core1-moderate", build=_case_core1_moderate),
    dict(label="core2-tiny", build=_case_core2_tiny),
    dict(label="core2-moderate", build=_case_core2_moderate),
    dict(label="single-timepoint-default", build=_case_single_point),
    dict(label="single-timepoint-vector-B", build=_case_single_point_vector_B),
    dict(label="interval-vector-B", build=_case_interval_vector_B),
    dict(label="endpoint-false", build=_case_endpoint_false),
    dict(label="traceA-given", build=_case_traceA_given),
    dict(label="negative-time-range", build=_case_negative_time_range),
    dict(label="complex-dtype", build=_case_complex),
    dict(label="complex-single-timepoint", build=_case_complex_single_point),
    dict(label="csc-format", build=_case_csc_format),
    dict(label="old-style-sparse-matrix", build=_case_old_style_matrix),
    dict(label="moderate-scale", build=_case_moderate_scale),
]

_QUICK_LABELS = {
    "core0-few-timepoints-le-s", "core1-tiny", "core2-tiny",
    "single-timepoint-default", "endpoint-false", "complex-dtype",
}
CORRECTNESS_CASES_QUICK = [c for c in CORRECTNESS_CASES if c["label"] in _QUICK_LABELS]


def _invalid_non_square():
    A = sp.random_array((10, 8), density=0.5, random_state=np.random.default_rng(401), format="csr")
    B = np.random.default_rng(401).random((10, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=5, endpoint=True)


def _invalid_shape_mismatch():
    A = _make_A(10, 0.5, seed=402)
    B = np.random.default_rng(402).random((7, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=5, endpoint=True)


def _invalid_too_few_timepoints():
    A = _make_A(10, 0.5, seed=403)
    B = np.random.default_rng(403).random((10, 2))
    return dict(A=A, B=B, start=0.0, stop=1.0, num=1, endpoint=True)


INVALID_CASES = [
    dict(label="non-square-A", build=_invalid_non_square),
    dict(label="shape-mismatch", build=_invalid_shape_mismatch),
    dict(label="too-few-timepoints", build=_invalid_too_few_timepoints),
]
INVALID_CASES_QUICK = INVALID_CASES  # cheap; always run all of them


def _call(fn, kwargs):
    return fn(kwargs["A"], kwargs["B"], start=kwargs.get("start"), stop=kwargs.get("stop"),
              num=kwargs.get("num"), endpoint=kwargs.get("endpoint"),
              traceA=kwargs.get("traceA"))


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES_QUICK if quick else CORRECTNESS_CASES
    invalid_cases = INVALID_CASES_QUICK if quick else INVALID_CASES
    results = []
    all_ok = True

    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            kwargs = case["build"]()
            with time_limit(PER_CALL_TIMEOUT):
                expected = _call(orig, kwargs)
                actual = _call(sol, kwargs)
            _compare_result(actual, expected, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)

    for case in invalid_cases:
        label = "invalid:" + case["label"]
        entry = {"label": label}
        try:
            kwargs = case["build"]()
            orig_exc = None
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    _call(orig, kwargs)
            except Exception as e:
                orig_exc = type(e)
            assert orig_exc is not None, f"{label}: pinned original unexpectedly did not raise"

            sol_exc = None
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    _call(sol, kwargs)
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

    add("does not delegate to installed/pinned target or its private helpers",
        lambda: check_no_delegation(source))

    def docstring_example():
        A = sp.csc_array(np.array([[1, 0], [0, 1]]))
        B = np.array([np.exp(-1.), np.exp(-2.)])
        _compare_result(sol(A, B, start=1, stop=2, num=3, endpoint=True),
                         orig(A, B, start=1, stop=2, num=3, endpoint=True),
                         "docstring example")
    add("matches docstring example: expm_multiply(A, B, start=1, stop=2, num=3, endpoint=True)",
        docstring_example)

    def realistic_interval_call():
        kwargs = _case_core1_moderate()
        _compare_result(_call(sol, kwargs), _call(orig, kwargs), "realistic interval call")
    add("matches on the realistic multi-time-point call shape", realistic_interval_call)

    def single_point_call():
        kwargs = _case_single_point()
        _compare_result(_call(sol, kwargs), _call(orig, kwargs), "single time point")
    add("matches on the single-time-point default call", single_point_call)

    def too_few_timepoints_raises():
        kwargs = _invalid_too_few_timepoints()
        orig_exc = None
        try:
            _call(orig, kwargs)
        except Exception as e:
            orig_exc = type(e)
        sol_exc = None
        try:
            _call(sol, kwargs)
        except Exception as e:
            sol_exc = type(e)
        assert orig_exc is not None and sol_exc is orig_exc, \
            f"expected {orig_exc}, got {sol_exc}"
    add("num=1 raises the same exception type", too_few_timepoints_raises)

    return checks


# ---------------------------------------------------------------------------
# performance
# ---------------------------------------------------------------------------

# Each scored case uses the multi-time-point call shape (the documented,
# realistic way to request several time points at once) at growing matrix
# size, with density and time-point count tuned per size to land in a
# measurable wall-clock range and to keep the reference call inside a single
# interval branch. The unscored guard case uses the single-time-point default
# call at a comparable matrix size: a solution that only "wins" by degrading
# that path will show it there.
TIMING_CASES = [
    dict(label="n=700", n=700, density=0.02, num=130, n0=12, seed=501),
    dict(label="n=1000", n=1000, density=0.015, num=160, n0=14, seed=502),
    dict(label="n=1400", n=1400, density=0.01, num=190, n0=16, seed=503),
    dict(label="n=1900", n=1900, density=0.008, num=230, n0=18, seed=504),
    dict(label="single-timepoint-guard", n=2000, density=0.01, num=None, n0=16, seed=505,
         scored=False),
]

QUICK_TIMING_CASES = [
    dict(label="n=200", n=200, density=0.05, num=40, n0=6, seed=501),
    dict(label="n=400", n=400, density=0.03, num=60, n0=8, seed=502),
    dict(label="single-timepoint-guard", n=400, density=0.03, num=None, n0=8, seed=505,
         scored=False),
]


def _build_timing_case(case):
    A = _make_A(case["n"], case["density"], seed=case["seed"])
    B = np.random.default_rng(case["seed"] + 1).random((case["n"], case["n0"]))
    num = case["num"]
    if num is None:
        kwargs = dict(start=None, stop=None, num=None, endpoint=None)
    else:
        kwargs = dict(start=0.0, stop=1.0, num=num, endpoint=True)
    return A, B, kwargs


def _time_call(fn, A, B, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(A, B, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, A, B, kwargs, target_seconds, repeats):
    probe = _time_call(fn, A, B, kwargs, 1)
    calls = max(1, min(200, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, A, B, kwargs, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.3 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        A, B, kwargs = _build_timing_case(case)
        # Warm both implementations before collecting samples.
        orig(A, B, **kwargs)
        sol(A, B, **kwargs)
        o_calls, (om, osd) = _measure(orig, A, B, kwargs, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, A, B, kwargs, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n": case["n"],
            "density": case["density"],
            "num": case["num"],
            "n0": case["n0"],
            "scored": scored,
            "reps": s_calls,
            "reps_orig": o_calls,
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
            print(f"  {row['label']:<22} n={row['n']:>5}: "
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
