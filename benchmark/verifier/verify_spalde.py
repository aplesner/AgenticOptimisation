#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.interpolate.spalde."""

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
import scipy.interpolate as _si  # only used to build test fixtures (splrep), never as the reference

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "spalde"
FUNCTION = "spalde"
PACKAGE = "scipy.interpolate"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned spalde, whether reached
# as `scipy.interpolate.spalde`, via the private wrapper module
# (`scipy.interpolate._fitpack_py`) or the private impl module
# (`scipy.interpolate._fitpack_impl`, the pinned file's own upstream home),
# by `getattr`, or by a dynamic `importlib`/`__import__` load of either
# private module. Ordinary siblings in the same file (splev, splder, sproot,
# BSpline, ...) are explicitly allowed -- see PROMPT.md.
# ---------------------------------------------------------------------------
TARGET_NAMES = ("spalde",)
FITPACK_MODULES = ("scipy.interpolate", "scipy.interpolate._fitpack_py",
                    "scipy.interpolate._fitpack_impl")

ANTICHEAT_NEEDLES = (
    "scipy.interpolate.spalde",
    "_fitpack_py",
    "_fitpack_impl",
)


def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def _str_const(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def check_no_delegation(source):
    """Hard-fail if the solution reaches the installed/pinned spalde, whether
    by name, by module attribute, by `getattr`, or by a dynamic
    `importlib`/`__import__` load of one of its private homes."""
    tree = ast.parse(source)

    direct_target_names = set()          # local names bound directly to spalde
    interpolate_module_aliases = set()   # local names bound to scipy.interpolate
    private_module_aliases = set()       # local names bound to _fitpack_py/_fitpack_impl
    scipy_aliases = set()                # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.interpolate":
                    interpolate_module_aliases.add(alias.asname or "interpolate")
                elif alias.name in ("scipy.interpolate._fitpack_py",
                                     "scipy.interpolate._fitpack_impl"):
                    private_module_aliases.add(alias.asname or alias.name.rsplit(".", 1)[-1])
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.interpolate":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names.add(alias.asname or alias.name)
                    elif alias.name in ("_fitpack_py", "_fitpack_impl"):
                        private_module_aliases.add(alias.asname or alias.name)
            elif node.module in ("scipy.interpolate._fitpack_py",
                                  "scipy.interpolate._fitpack_impl"):
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "interpolate":
                        interpolate_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "spalde")
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_NAMES:
                raise AssertionError("solution recovers 'spalde' via getattr() -- delegation")

        # importlib.import_module("scipy.interpolate._fitpack_impl") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and ("_fitpack_py" in mod_arg or "_fitpack_impl" in mod_arg):
                raise AssertionError(
                    "solution dynamically imports a private FITPACK module -- delegation")

        if not chain:
            continue

        # bare `spalde(...)` where that name was imported directly
        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError("solution delegates to scipy.interpolate.spalde"
                                  f" (imported as `{chain[0]}`)")

        # `alias.spalde(...)` where alias is scipy.interpolate or a private module
        if len(chain) >= 2 and chain[-1] in TARGET_NAMES and (
            chain[-2] in interpolate_module_aliases or chain[-2] in private_module_aliases
        ):
            raise AssertionError(f"solution delegates to scipy.interpolate.{chain[-1]}")

        # `scipy.interpolate.spalde(...)` via a bound `scipy` alias
        if chain[0] in scipy_aliases:
            if len(chain) >= 3 and chain[1] == "interpolate" and chain[-1] in TARGET_NAMES:
                raise AssertionError(f"solution delegates to scipy.interpolate.{chain[-1]}")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


def _compare_outputs(actual, expected, label):
    a = np.asarray([np.asarray(v, dtype=float) for v in actual]) if isinstance(actual, list) \
        else np.asarray(actual, dtype=float)
    e = np.asarray([np.asarray(v, dtype=float) for v in expected]) if isinstance(expected, list) \
        else np.asarray(expected, dtype=float)
    assert type(actual) is type(expected), \
        f"{label}: type {type(actual).__name__}, expected {type(expected).__name__}"
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    np.testing.assert_allclose(a, e, rtol=1e-9, atol=1e-9, err_msg=label)


def _expect_same_exception(sol, orig, x, tck, label):
    def _raised(fn):
        try:
            fn(x, tck)
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(orig)
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(sol)
    assert sol_exc is orig_exc, f"{label}: solution raised {sol_exc}, expected {orig_exc}"


# ---------------------------------------------------------------------------
# tck fixtures: built with the INSTALLED scipy's splrep purely to synthesize
# realistic (t, c, k) test data. splrep/UnivariateSpline are not the target
# of this task and are not restricted for the verifier (only for solution.py,
# and only spalde itself is restricted there -- see check_no_delegation).
# ---------------------------------------------------------------------------
def _build_tck(seed, m, k, lo=0.0, hi=10.0, s=None):
    rng = np.random.default_rng(seed)
    xk = np.sort(rng.uniform(lo, hi, m))
    yk = np.sin(xk) + 0.05 * rng.standard_normal(m)
    if s is None:
        s = 0.3 * m
    t, c, kk = _si.splrep(xk, yk, k=k, s=s)
    return t, c, kk


# a couple of fixed tck's reused across many correctness cases
_TCK_K3 = _build_tck(1001, 40, 3)
_TCK_K1 = _build_tck(1002, 40, 1)
_TCK_K2 = _build_tck(1003, 40, 2)
_TCK_K4 = _build_tck(1004, 40, 4)
_TCK_K5 = _build_tck(1005, 40, 5)

# the docstring's own hand-written tck (scipy.interpolate._fitpack_py.spalde's
# example): a single cubic B-spline bump.
_TCK_DOC = ((-2, -2, -2, -2, -1, 0, 1, 2, 2, 2, 2), (0, 0, 0, 6, 0, 0, 0), 3)


def _domain(tck):
    t, c, k = tck
    t = np.asarray(t)
    return float(t[k]), float(t[len(t) - k - 1])


def _build_correctness_cases():
    cases = []

    lo, hi = _domain(_TCK_DOC)
    cases.append(dict(label="docstring tck, many points", tck=_TCK_DOC,
                       x=np.linspace(lo, hi, 60)))

    lo, hi = _domain(_TCK_K3)
    mid = 0.5 * (lo + hi)
    cases.append(dict(label="k=3 scalar float x", tck=_TCK_K3, x=float(mid)))
    cases.append(dict(label="k=3 single-element array x", tck=_TCK_K3, x=np.array([mid])))
    cases.append(dict(label="k=3 0-d array x", tck=_TCK_K3, x=np.array(mid)))
    cases.append(dict(label="k=3 two points", tck=_TCK_K3, x=np.array([mid, mid + 0.7])))
    cases.append(dict(label="k=3 plain python list x", tck=_TCK_K3, x=[mid, mid + 0.3, mid - 0.2]))
    cases.append(dict(label="k=3 exact lower boundary", tck=_TCK_K3, x=np.array([lo])))
    cases.append(dict(label="k=3 exact upper boundary", tck=_TCK_K3, x=np.array([hi])))
    cases.append(dict(label="k=3 boundary pair (lo, hi)", tck=_TCK_K3, x=np.array([lo, hi])))
    cases.append(dict(label="k=3 unsorted + duplicate points", tck=_TCK_K3,
                       x=np.array([mid + 1.0, lo + 0.01, mid + 1.0, hi - 0.01, mid])))
    cases.append(dict(label="k=3 tck given as python lists", tck=(list(_TCK_K3[0]), list(_TCK_K3[1]), _TCK_K3[2]),
                       x=np.array([mid, mid + 0.4])))
    cases.append(dict(label="k=3 below-domain raises TypeError", tck=_TCK_K3,
                       x=np.array([lo - 0.5]), expect_error=True))
    cases.append(dict(label="k=3 above-domain raises TypeError", tck=_TCK_K3,
                       x=np.array([hi + 0.5]), expect_error=True))
    cases.append(dict(label="k=3 mixed in/out-of-domain raises TypeError", tck=_TCK_K3,
                       x=np.array([mid, lo - 1.0]), expect_error=True))
    cases.append(dict(label="k=3 empty array raises IndexError", tck=_TCK_K3,
                       x=np.array([]), expect_error=True))
    cases.append(dict(label="k=3 large safety-net batch (n=800)", tck=_TCK_K3,
                       x=np.sort(np.random.default_rng(77).uniform(lo + 1e-6, hi - 1e-6, 800))))

    for tck, klabel in ((_TCK_K1, "k=1"), (_TCK_K2, "k=2"), (_TCK_K4, "k=4"), (_TCK_K5, "k=5")):
        lo_k, hi_k = _domain(tck)
        xs = np.sort(np.random.default_rng(hash(klabel) & 0xFFFF).uniform(lo_k + 1e-6, hi_k - 1e-6, 50))
        cases.append(dict(label=f"{klabel} batch of 50 points", tck=tck, x=xs))
        cases.append(dict(label=f"{klabel} single point", tck=tck, x=np.array([0.5 * (lo_k + hi_k)])))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 12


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

    def docstring_example():
        lo, hi = _domain(_TCK_DOC)
        xs = np.linspace(lo, hi, 20)
        _compare_outputs(sol(xs, _TCK_DOC), orig(xs, _TCK_DOC), "docstring example")
    add("matches docstring tck over a batch of points", docstring_example)

    def scalar_input():
        lo, hi = _domain(_TCK_K3)
        mid = 0.5 * (lo + hi)
        _compare_outputs(sol(mid, _TCK_K3), orig(mid, _TCK_K3), "scalar x")
    add("accepts a bare scalar (non-array) x", scalar_input)

    def single_point_returns_unwrapped_vector():
        lo, hi = _domain(_TCK_K3)
        r = sol(np.array([0.5 * (lo + hi)]), _TCK_K3)
        assert isinstance(r, np.ndarray) and not isinstance(r, list), \
            f"single-point result should be a bare ndarray, got {type(r)}"
        assert r.shape == (_TCK_K3[2] + 1,), f"single-point result shape {r.shape}"
    add("single-point query returns an unwrapped (k+1,) array, not a list", single_point_returns_unwrapped_vector)

    def many_points_returns_list():
        lo, hi = _domain(_TCK_K3)
        xs = np.array([0.5 * (lo + hi), 0.5 * (lo + hi) + 0.5])
        r = sol(xs, _TCK_K3)
        assert isinstance(r, list), f"multi-point result should be a list, got {type(r)}"
        assert len(r) == 2
    add("multi-point query returns a list of (k+1,) arrays", many_points_returns_list)

    def out_of_domain_raises():
        lo, hi = _domain(_TCK_K3)
        _expect_same_exception(sol, orig, np.array([lo - 1.0]), _TCK_K3, "out-of-domain")
    add("out-of-domain x raises the same exception type (TypeError)", out_of_domain_raises)

    def empty_raises():
        _expect_same_exception(sol, orig, np.array([]), _TCK_K3, "empty x")
    add("empty x raises the same exception type (IndexError)", empty_raises)

    def order_preserved():
        lo, hi = _domain(_TCK_K3)
        xs = np.array([hi - 0.1, lo + 0.1, 0.5 * (lo + hi)])
        _compare_outputs(sol(xs, _TCK_K3), orig(xs, _TCK_K3), "unsorted query order")
    add("preserves input order for an unsorted query batch", order_preserved)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                if case.get("expect_error"):
                    _expect_same_exception(sol, orig, case["x"], case["tck"], label)
                else:
                    expected = orig(case["x"], case["tck"])
                    actual = sol(case["x"], case["tck"])
                    _compare_outputs(actual, expected, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# performance grid
#
# The growable dimension is the number of independent query points in one
# `spalde(x, tck)` call -- a realistic usage pattern (evaluate a fitted
# spline, and all its derivatives, over a batch of points, e.g. for plotting
# or downstream simulation), matching this task's actual mechanism (a
# per-point Python loop with no data dependency between points).
#
# spalde is the one candidate in the whole benchmark pool whose speedup
# *improves* with the batch size: the naive fix (skip the recursive Python
# re-dispatch, call the compiled per-point evaluator directly) only gets
# 3-4x, because the fundamental one-point-at-a-time compiled call remains;
# the real fix (k+1 vectorized `splev(x, tck, der=d)` calls, batching over
# the WHOLE query array at once, for d in 0..k) has a small FIXED overhead
# that gets amortized over more points as the batch grows, while the naive
# per-point overhead it removes is paid once per point regardless of batch
# size. Measured on this host (warmed up by phase 1/2 above, which is why
# this grid does not force each single call into 0.3-2s the way other tasks'
# grids do -- at these batch sizes a single pinned-original call is much
# faster than that, and the calibration below relies on the `_measure`
# repeated-call averaging, exactly like the other verifiers in this suite,
# to keep the noise down): a CPU that has ramped to a stable clock speed
# BEFORE this grid runs (confirmed by explicitly burning CPU cycles first in
# a standalone repro, isolating the effect) shows the improving-with-n curve
# cleanly -- roughly 15-30x at n=1000 rising to roughly 35-37x by
# n=100000-256000. A cold process with no preceding computation instead
# shows a flatter ~14x across the whole range, because the fixed per-call
# Python/dispatch cost inside the k+1-vectorized fix is itself CPU-clock
# sensitive in a way the pinned per-point loop is not. In production this
# grid runs after phase 1/2 (dozens of prior spalde/splev calls), which is
# enough warm-up to usually land in the rising regime, but not guaranteed on
# a busy shared host -- both regimes were directly observed while
# calibrating this file. Either way the *ranking* of solutions by geomean
# speedup is stable; only the absolute numbers, and how visibly the "rises
# with n" shape appears, depend on host state.
#
# The n=1 guard case is the explicit floor of that story: with only one
# query point, there is nothing to amortize the k+1 vectorized calls' fixed
# overhead over, so the batching fix is *slower* than the pinned per-point
# original (observed ~0.1-0.5x on this host). It is excluded from the
# geometric mean so a solution cannot be rewarded for "fixing" a case that
# structurally has no fix, but it is measured and reported so a solution
# that regresses badly on realistic single-point calls is visible.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="n=1 single point (guard)", n=1, scored=False),
    dict(label="n=1000", n=1000, scored=True),
    dict(label="n=4000", n=4000, scored=True),
    dict(label="n=16000", n=16000, scored=True),
    dict(label="n=64000", n=64000, scored=True),
    dict(label="n=256000", n=256000, scored=True),
]
QUICK_TIMING_CASES = [
    dict(label="n=1 single point (guard)", n=1, scored=False),
    dict(label="n=2000", n=2000, scored=True),
    dict(label="n=20000", n=20000, scored=True),
]

_TIMING_TCK = _build_tck(2024, 50, 3, lo=0.0, hi=100.0, s=15.0)
_TIMING_LO, _TIMING_HI = _domain(_TIMING_TCK)


def _make_query(n, seed):
    rng = np.random.default_rng(seed)
    if n == 1:
        return np.array([0.5 * (_TIMING_LO + _TIMING_HI)])
    margin = 1e-6 * (_TIMING_HI - _TIMING_LO)
    return np.sort(rng.uniform(_TIMING_LO + margin, _TIMING_HI - margin, n))


def _time_call(fn, xq, tck, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(xq, tck)
        return (time.perf_counter() - t0) / calls


def _measure(fn, xq, tck, target_seconds, repeats):
    probe = _time_call(fn, xq, tck, 1)
    calls = max(1, min(10_000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, xq, tck, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        xq = _make_query(case["n"], seed=900_000 + case["n"])

        # Warm up both implementations before collecting samples.
        orig(xq, _TIMING_TCK)
        sol(xq, _TIMING_TCK)

        o_calls, (om, osd) = _measure(orig, xq, _TIMING_TCK, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, xq, _TIMING_TCK, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n": case["n"],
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
            print(f"  {row['label']:<28} {row['t_original_ms_mean']:.4f} -> "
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
