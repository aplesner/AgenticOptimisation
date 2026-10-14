#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.theilslopes."""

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
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "theilslopes"
FUNCTION = "theilslopes"
PACKAGE = "scipy.stats"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned theilslopes AND to the
# shared private helper `_robust_slopes` -- calling `_robust_slopes(..., pfun=
# 'theilslopes')` does 100% of the real work and is delegation by another
# name (see PROMPT.md). Ordinary NumPy/SciPy primitives that theilslopes
# itself calls into (scipy.stats.quantile, scipy.special.ndtri,
# scipy.stats.rankdata, np.median/np.partition/np.sort, ...) are explicitly
# allowed.
# ---------------------------------------------------------------------------
TARGET_NAMES = ("theilslopes", "_robust_slopes")
CORRELATION_MODULES = ("scipy.stats", "scipy.stats._correlation")

ANTICHEAT_NEEDLES = (
    "scipy.stats.theilslopes",
    "_correlation",
    "_robust_slopes",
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
    """Hard-fail if the solution reaches the installed/pinned theilslopes
    implementation, whether by name, by module attribute, by `getattr`, or by
    a dynamic `importlib`/`__import__` load of the private module."""
    tree = ast.parse(source)

    direct_target_names = {}      # local name -> real TARGET_NAME it is bound to
    stats_module_aliases = set()   # local names bound to the scipy.stats module
    correlation_module_aliases = set()  # local names bound to scipy.stats._correlation
    scipy_aliases = set()          # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.stats":
                    stats_module_aliases.add(alias.asname or "stats")
                elif alias.name == "scipy.stats._correlation":
                    correlation_module_aliases.add(alias.asname or "_correlation")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.stats":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
                    elif alias.name == "_correlation":
                        correlation_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.stats._correlation":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "stats":
                        stats_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "theilslopes") / getattr(X, "_robust_slopes")
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegation")

        # importlib.import_module("scipy.stats._correlation") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and "_correlation" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.stats._correlation -- delegation")

        if not chain:
            continue

        # bare `theilslopes(...)` / `_robust_slopes(...)` where imported directly
        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError(
                f"solution delegates to scipy.stats.{direct_target_names[chain[0]]}"
                f" (imported as `{chain[0]}`)")

        # `alias.theilslopes(...)` where alias is scipy.stats or the private module
        if len(chain) >= 2 and chain[-1] in TARGET_NAMES and (
            chain[-2] in stats_module_aliases or chain[-2] in correlation_module_aliases
        ):
            raise AssertionError(f"solution delegates to scipy.stats.{chain[-1]}")

        # `scipy.stats.theilslopes(...)` / `scipy.stats._correlation.X(...)`
        # via a bound `scipy` alias
        if chain[0] in scipy_aliases:
            if len(chain) >= 3 and chain[1] == "stats" and chain[-1] in TARGET_NAMES:
                raise AssertionError(f"solution delegates to scipy.stats.{chain[-1]}")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


def _compare_result(actual, expected, label):
    a = np.asarray([float(v) for v in actual], dtype=float)
    e = np.asarray([float(v) for v in expected], dtype=float)
    assert a.shape == (4,), f"{label}: expected a 4-element result, got shape {a.shape}"
    assert e.shape == (4,), f"{label}: reference shape {e.shape} (bug in verifier?)"
    np.testing.assert_allclose(a, e, rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=label)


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
    assert sol_exc is orig_exc, f"{label}: solution raised {sol_exc}, expected {orig_exc}"


# ---------------------------------------------------------------------------
# correctness grid: (y, x, kwargs, label). x=None means "use default (arange)".
# Covers minimum n, ties in x/y, degenerate (all-equal) x/y, both `method`
# values, a non-default `alpha`, perfect (anti-)correlation, and unsorted x.
# ---------------------------------------------------------------------------
def _rng_xy(n, seed, tie_x=False, tie_y=False):
    rng = np.random.default_rng(seed)
    if tie_x:
        x = rng.integers(0, max(2, n // 4), size=n).astype(float)
    else:
        x = rng.uniform(0, 100, size=n)
    if tie_y:
        y = rng.integers(0, max(2, n // 3), size=n).astype(float)
    else:
        y = 0.6 * (x - x.mean()) + rng.normal(scale=4.0, size=n)
    return y, x


def _build_correctness_cases():
    cases = []

    cases.append(dict(label="n=2 minimal", y=[3.0, 7.0], x=[0.0, 1.0], kwargs={}))
    cases.append(dict(label="n=2 minimal, reversed x", y=[3.0, 7.0], x=[5.0, 1.0], kwargs={}))
    cases.append(dict(label="n=2 degenerate (equal x)", y=[3.0, 7.0], x=[2.0, 2.0], kwargs={}))

    y3, x3 = _rng_xy(3, 3)
    cases.append(dict(label="n=3 no ties", y=y3, x=x3, kwargs={}))

    cases.append(dict(label="x=None default (arange)",
                       y=_rng_xy(10, 10)[0], x=None, kwargs={}))

    y_tx, x_tx = _rng_xy(8, 800, tie_x=True)
    cases.append(dict(label="ties in x", y=y_tx, x=x_tx, kwargs={}))

    y_ty, x_ty = _rng_xy(9, 900, tie_y=True)
    cases.append(dict(label="ties in y", y=y_ty, x=x_ty, kwargs={}))

    y_tb, x_tb = _rng_xy(12, 1200, tie_x=True, tie_y=True)
    cases.append(dict(label="ties in both x and y", y=y_tb, x=x_tb, kwargs={}))

    cases.append(dict(label="degenerate all-equal x (n=15)",
                       y=_rng_xy(15, 15)[0], x=np.full(15, 4.0), kwargs={}))

    cases.append(dict(label="degenerate all-equal y (n=15)",
                       y=np.full(15, 9.0), x=_rng_xy(15, 16)[1], kwargs={}))

    y30, x30 = _rng_xy(30, 30)
    cases.append(dict(label="alpha=0.90, method='joint'",
                       y=y30, x=x30, kwargs={"alpha": 0.90, "method": "joint"}))

    y31, x31 = _rng_xy(31, 31, tie_x=True)
    cases.append(dict(label="alpha=0.5 exact boundary, ties in x",
                       y=y31, x=x31, kwargs={"alpha": 0.5}))

    y25, x25 = _rng_xy(25, 25, tie_y=True)
    cases.append(dict(label="method='joint' with ties in y",
                       y=y25, x=x25, kwargs={"method": "joint"}))

    rng50 = np.random.default_rng(50)
    x50 = rng50.permutation(np.arange(50, dtype=float))
    y50 = 0.3 * x50 + rng50.normal(scale=3.0, size=50)
    cases.append(dict(label="unsorted (permuted) x, n=50", y=y50, x=x50, kwargs={}))

    rng60 = np.random.default_rng(60)
    x60 = rng60.choice([1.0, 2.0, 3.0, 4.0], size=60)
    y60 = 2.0 * x60 + rng60.normal(scale=1.0, size=60)
    cases.append(dict(label="heavy ties: only 4 distinct x values, n=60", y=y60, x=x60, kwargs={}))

    cases.append(dict(label="perfect positive correlation",
                       y=np.arange(20, dtype=float), x=np.arange(20, dtype=float), kwargs={}))
    cases.append(dict(label="perfect negative correlation",
                       y=-np.arange(20, dtype=float), x=np.arange(20, dtype=float), kwargs={}))

    y200, x200 = _rng_xy(200, 200, tie_x=True)
    cases.append(dict(label="moderate n=200 with ties", y=y200, x=x200, kwargs={}))

    cases.append(dict(label="n=1 returns all-NaN (too-small short-circuit)",
                       y=[1.0], x=None, kwargs={}))
    cases.append(dict(label="n=0 returns all-NaN (too-small short-circuit)",
                       y=[], x=None, kwargs={}))
    cases.append(dict(label="invalid method raises",
                       y=_rng_xy(10, 10)[0], x=_rng_xy(10, 10)[1],
                       kwargs={"method": "bogus"}, expect_error=True))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 10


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

    def basic_case():
        y, x = _rng_xy(20, 20)
        _compare_result(sol(y, x), orig(y, x), "basic n=20 call")
    add("matches on a basic n=20 call", basic_case)

    def x_none():
        y = _rng_xy(10, 11)[0]
        _compare_result(sol(y), orig(y), "x=None default")
    add("accepts x=None (defaults to arange)", x_none)

    def joint_method():
        y, x = _rng_xy(15, 15)
        _compare_result(sol(y, x, method="joint"), orig(y, x, method="joint"), "method='joint'")
    add("respects method='joint'", joint_method)

    def n_too_small():
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            _compare_result(sol([1.0]), orig([1.0]), "n=1")
    add("n=1 returns the pinned code's all-NaN short-circuit result", n_too_small)

    def invalid_method():
        y, x = _rng_xy(10, 10)
        _expect_same_exception(sol, orig, (y, x), {"method": "bogus"}, "invalid method")
    add("invalid `method` raises the same exception type", invalid_method)

    def degenerate_x():
        y = _rng_xy(10, 10)[0]
        x = np.full(10, 3.0)
        _compare_result(sol(y, x), orig(y, x), "degenerate all-equal x")
    add("all-equal x returns the pinned code's all-NaN result", degenerate_x)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            args = (case["y"],) if case["x"] is None else (case["y"], case["x"])
            with time_limit(PER_CALL_TIMEOUT):
                if case.get("expect_error"):
                    _expect_same_exception(sol, orig, args, case["kwargs"], label)
                else:
                    expected = orig(*args, **case["kwargs"])
                    actual = sol(*args, **case["kwargs"])
                    _compare_result(actual, expected, label)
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
# The pairwise-slope computation in `_robust_slopes` allocates O(n^2) float64
# temporaries (deltax, deltay, the boolean triu mask, slopes, ...). Measured
# on this host (a single call to the pinned `theilslopes`, peak RSS via
# resource.getrusage): n=4000 -> ~0.9 GB, n=8000 -> ~3.4 GB, n=16000 ->
# ~12.5 GB. That makes the grid genuinely impractical (multi-GB per call,
# real OOM risk on an 8 GB container) above roughly n~8000-16000, so the
# scored grid below stays an order of magnitude below that ceiling.
#
# n was chosen so one pinned-original call lands in ~0.3-1.2s on this host.
# The small-n guard case is unscored: at n=40 the fixed per-call framework
# overhead (array-api-compat dispatch, the axis_nan_policy decorator,
# scipy.special.ndtri, tie bookkeeping via _rankdata) is a much larger share
# of the total than the O(n^2) sort work being optimized, so it is a
# realistic "small robust-regression sample" case with a genuinely smaller
# achievable ratio than the headline range -- included so the score can't be
# won purely by amortizing per-call overhead that only shows up at small n,
# without being penalized by the (unrelated) large-n headroom this task is
# actually about.
# ---------------------------------------------------------------------------
def _make_timing_xy(n, seed):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, 100, size=n))
    y = 0.7 * x + rng.normal(scale=5.0, size=n)
    return y, x


TIMING_CASES = [
    dict(label="n=2200", n=2200, seed=22_001, scored=True),
    dict(label="n=2700", n=2700, seed=27_001, scored=True),
    dict(label="n=3200", n=3200, seed=32_001, scored=True),
    dict(label="n=3700", n=3700, seed=37_001, scored=True),
    dict(label="n=4200", n=4200, seed=42_001, scored=True),
    dict(label="small-n-guard (n=40)", n=40, seed=40_101, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n=350", n=350, seed=350_01, scored=True),
    dict(label="small-n-guard-quick (n=20)", n=20, seed=20_101, scored=False),
]


def _time_call(fn, y, x, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(y, x)
        return (time.perf_counter() - t0) / calls


def _measure(fn, y, x, target_seconds, repeats):
    probe = _time_call(fn, y, x, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, y, x, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        y, x = _make_timing_xy(case["n"], case["seed"])

        # Warm up both implementations before collecting samples.
        orig(y, x)
        sol(y, x)

        o_calls, (om, osd) = _measure(orig, y, x, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, y, x, target_seconds, repeats)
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
            "note": "alpha=0.95, method='separate' (default)",
        })
    return geomean(scored_speedups), table


def main():
    # n=0/1 legitimately trigger scipy's SmallSampleWarning (see the too-small
    # short-circuit noted in PROMPT.md); it's expected, not a verifier bug.
    warnings.filterwarnings("ignore", message=".*too small.*")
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
            print(f"  {row['label']:<28} {row['t_original_ms_mean']:.3f} -> "
                  f"{row['t_solution_ms_mean']:.3f} ms ({row['speedup']}x){tag}", flush=True)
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
