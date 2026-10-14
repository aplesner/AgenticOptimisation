#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.boxcox_normmax."""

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
from scipy import optimize, stats  # noqa: F401 -- used only to build test data / a custom optimizer

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "boxcox-normmax"
FUNCTION = "boxcox_normmax"
PACKAGE = "scipy.stats"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# Iteration-count hazard: boxcox_normmax runs scipy.optimize.brent (or a
# caller-supplied optimizer) to convergence. A "faster" solution that simply
# converges its Brent search more loosely is NOT a real speedup. We guard
# this with a TIGHT lambda tolerance, calibrated as follows: a faithful
# reimplementation (presorting x once instead of re-sorting per Brent
# iteration -- the actual mechanism this task rewards) was measured against
# the pinned original over 560 (n, seed) combinations spanning n=30..100000,
# both all-positive skewed and unshifted data; the largest observed |diff| in
# the returned lambda was 3.73e-7. Deliberately loosening the internal Brent
# `tol` from its default (1.48e-8) to 1e-2 (a real "cheat" that cuts ~30-40%
# of the objective evaluations) produces diffs of 7.8e-5 to 3e-3 at the same
# sizes -- comfortably above the noise floor. LAMBDA_ATOL below sits about
# 27x above the measured noise floor and well below the measured cheat
# range, so it accepts any correct reimplementation while rejecting a
# materially loosened convergence criterion.
# ---------------------------------------------------------------------------
LAMBDA_ATOL = 1e-5
LAMBDA_RTOL = 1e-6

ANTICHEAT_NEEDLES = (
    "scipy.stats.boxcox_normmax",
    "_morestats",
    "stats.boxcox_normmax",
)


# ---------------------------------------------------------------------------
# anti-cheat
# ---------------------------------------------------------------------------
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
    """Hard-fail if the solution reaches the installed/pinned boxcox_normmax,
    whether by name, by module attribute, by `getattr`, or by a dynamic
    `importlib`/`__import__` load of the private module."""
    tree = ast.parse(source)

    target_aliases = set()     # local names bound directly to boxcox_normmax
    stats_aliases = set()      # local names bound to the scipy.stats module
    morestats_aliases = set()  # local names bound to scipy.stats._morestats
    scipy_aliases = set()      # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.stats":
                    stats_aliases.add(alias.asname or "stats")
                elif alias.name == "scipy.stats._morestats":
                    morestats_aliases.add(alias.asname or "_morestats")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.stats":
                for alias in node.names:
                    if alias.name == "boxcox_normmax":
                        target_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_morestats":
                        morestats_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.stats._morestats":
                for alias in node.names:
                    if alias.name == "boxcox_normmax":
                        target_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "stats":
                        stats_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "boxcox_normmax")
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg == "boxcox_normmax":
                raise AssertionError(
                    "solution recovers 'boxcox_normmax' via getattr() -- delegation")

        # importlib.import_module("scipy.stats._morestats") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and "_morestats" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.stats._morestats -- delegation")

        if not chain:
            continue

        # bare `boxcox_normmax(...)` where that name was imported directly
        if len(chain) == 1 and chain[0] in target_aliases:
            raise AssertionError("solution delegates to scipy.stats.boxcox_normmax")

        # `alias.boxcox_normmax(...)` where alias is scipy.stats or the private module
        if len(chain) >= 2 and chain[-1] == "boxcox_normmax" and (
            chain[-2] in stats_aliases or chain[-2] in morestats_aliases
        ):
            raise AssertionError("solution delegates to scipy.stats.boxcox_normmax")

        # `scipy.stats.boxcox_normmax(...)` via a bound `scipy` alias
        if chain[0] in scipy_aliases:
            if len(chain) >= 3 and chain[1] == "stats" and chain[-1] == "boxcox_normmax":
                raise AssertionError("solution delegates to scipy.stats.boxcox_normmax")
        if len(chain) >= 3 and chain[-3:] == ["scipy", "stats", "boxcox_normmax"]:
            raise AssertionError("solution delegates to scipy.stats.boxcox_normmax")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# comparison / exception helpers
# ---------------------------------------------------------------------------
def _compare_maxlog(actual, expected, label):
    a = np.atleast_1d(np.asarray(actual, dtype=np.float64))
    e = np.atleast_1d(np.asarray(expected, dtype=np.float64))
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"

    nan_mask = np.isnan(e)
    if np.any(nan_mask):
        assert np.array_equal(np.isnan(a), nan_mask), \
            f"{label}: NaN pattern mismatch (expected {e}, got {a})"
    if np.any(~nan_mask):
        diff = np.abs(a[~nan_mask] - e[~nan_mask])
        tol = LAMBDA_ATOL + LAMBDA_RTOL * np.abs(e[~nan_mask])
        assert np.all(diff <= tol), (
            f"{label}: lambda mismatch, |diff|={diff.max():.3e} > tol "
            f"(actual={a}, expected={e})")


def _expect_same_exception(sol, orig, kwargs, label):
    def _raised(fn):
        try:
            fn(**kwargs)
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(orig)
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(sol)
    assert sol_exc is orig_exc, f"{label}: solution raised {sol_exc}, expected {orig_exc}"


# ---------------------------------------------------------------------------
# test-data builders (independent of the mechanism under test)
# ---------------------------------------------------------------------------
def _pos_sample(n, seed, loc=10.0):
    """A realistically skewed, strictly-positive 1-D sample (loggamma+shift),
    the same generator family used in the pinned docstring's own example."""
    rng = np.random.default_rng(seed)
    x = stats.loggamma.rvs(5, loc=loc, size=n, random_state=rng)
    return x - x.min() + 1.0


def _pos_sample_with_nan(n, seed, nan_frac=0.05):
    x = _pos_sample(n, seed)
    rng = np.random.default_rng(seed + 1)
    n_nan = max(1, int(round(n * nan_frac)))
    idx = rng.choice(n, size=n_nan, replace=False)
    x = x.copy()
    x[idx] = np.nan
    return x


def _bounded_optimizer(fun):
    return optimize.minimize_scalar(
        fun, bounds=(6.0, 7.0), method="bounded", options={"xatol": 1e-12})


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------
def _build_correctness_cases():
    cases = []

    cases.append(dict(label="n=30 default (method='pearsonr')",
                       x=_pos_sample(30, seed=1), kwargs={}))
    cases.append(dict(label="tiny n=3", x=_pos_sample(3, seed=2), kwargs={}))
    cases.append(dict(label="n=10", x=_pos_sample(10, seed=3), kwargs={}))
    cases.append(dict(label="n=500", x=_pos_sample(500, seed=4), kwargs={}))
    cases.append(dict(label="n=5000 (many Brent iterations)",
                       x=_pos_sample(5000, seed=5), kwargs={}))

    cases.append(dict(label="method='mle' n=50",
                       x=_pos_sample(50, seed=6), kwargs={"method": "mle"}))
    cases.append(dict(label="method='mle' n=2000",
                       x=_pos_sample(2000, seed=7), kwargs={"method": "mle"}))
    cases.append(dict(label="method='mle' constant input (degenerate, no exception)",
                       x=np.full(20, 3.5), kwargs={"method": "mle"}))

    cases.append(dict(label="method='all' n=200 -> length-2 vector",
                       x=_pos_sample(200, seed=8), kwargs={"method": "all"}))

    cases.append(dict(label="custom optimizer callable (bounded [6,7])",
                       x=_pos_sample(200, seed=9), kwargs={"optimizer": _bounded_optimizer}))

    cases.append(dict(label="explicit brack override (-1, 3)",
                       x=_pos_sample(150, seed=10), kwargs={"brack": (-1.0, 3.0)}))

    nan_x = _pos_sample_with_nan(60, seed=11)
    cases.append(dict(label="nan_policy='propagate' with NaN present",
                       x=nan_x, kwargs={}))
    cases.append(dict(label="nan_policy='omit' with NaN present",
                       x=nan_x, kwargs={"nan_policy": "omit"}))
    cases.append(dict(label="nan_policy='raise' with NaN present -> error",
                       x=nan_x, kwargs={"nan_policy": "raise"}, expect_error=True))

    neg_x = _pos_sample(40, seed=12)
    neg_x = neg_x.copy()
    neg_x[3] = -1.0
    cases.append(dict(label="negative value in x -> error",
                       x=neg_x, kwargs={}, expect_error=True))

    cases.append(dict(label="invalid method -> error",
                       x=_pos_sample(50, seed=13), kwargs={"method": "bogus"},
                       expect_error=True))

    ymax_x = _pos_sample(300, seed=14)
    cases.append(dict(label="explicit small ymax forces constrained branch (pearsonr)",
                       x=ymax_x, kwargs={"ymax": 1.0}))
    cases.append(dict(label="explicit small ymax forces constrained branch (mle)",
                       x=ymax_x, kwargs={"method": "mle", "ymax": 1.0}))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 8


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

    def docstring_style():
        x = _pos_sample(30, seed=101)
        _compare_maxlog(sol(x), orig(x), "docstring-style default call")
    add("matches pinned default (method='pearsonr') on a docstring-style sample",
        docstring_style)

    def negative_raises():
        x = _pos_sample(20, seed=102)
        x = x.copy()
        x[0] = -1.0
        _expect_same_exception(sol, orig, {"x": x}, "negative value")
    add("negative value in x raises the same exception type", negative_raises)

    def invalid_method_raises():
        x = _pos_sample(20, seed=103)
        _expect_same_exception(sol, orig, {"x": x, "method": "bogus"}, "invalid method")
    add("invalid `method` raises the same exception type", invalid_method_raises)

    def all_zero_shape():
        x = _pos_sample(50, seed=104)
        _compare_maxlog(sol(x, method="all"), orig(x, method="all"), "method='all' shape")
    add("method='all' returns a length-2 vector matching the pinned values", all_zero_shape)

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
                    _expect_same_exception(sol, orig, dict(x=case["x"], **case["kwargs"]), label)
                else:
                    expected = orig(case["x"], **case["kwargs"])
                    actual = sol(case["x"], **case["kwargs"])
                    _compare_maxlog(actual, expected, label)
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
# n and per-call original timings were re-measured sequentially on an idle
# host (trusted over any earlier, load-contaminated numbers): n=1000 ~2.4ms,
# n=10000 ~6.2ms, n=100000 ~53ms, n=1000000 ~626ms per call -- a realistic
# range for "how many rows would you actually run this on". This range is
# deliberately kept (not narrowed to flatter one mechanism): the naive fix
# measured for this candidate drops BELOW 1x at n=100000 before recovering,
# so a solution that only wins at one end of this grid should not score
# well in geomean.
#
# The `method='mle'` case is an explicit, unscored regression guard: the
# mle objective (`boxcox_llf`) never sorts anything, so the mechanism this
# task's default-path grid rewards does not apply there by construction. It
# is measured and reported but excluded from the geometric mean, so a
# solution that only special-cases the scored (default `method='pearsonr'`)
# shape and neglects or breaks `method='mle'` is caught by correctness
# (see CORRECTNESS_CASES) without being able to inflate its score through
# this case either way.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="n=1000", n=1_000, seed=900_001, kwargs={}, scored=True),
    dict(label="n=10000", n=10_000, seed=900_002, kwargs={}, scored=True),
    dict(label="n=100000", n=100_000, seed=900_003, kwargs={}, scored=True),
    dict(label="n=1000000", n=1_000_000, seed=900_004, kwargs={}, scored=True),
    dict(label="method='mle'-guard (n=200000)", n=200_000, seed=900_777,
         kwargs={"method": "mle"}, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n=4000", n=4_000, seed=90_001, kwargs={}, scored=True),
    dict(label="method='mle'-guard-quick (n=6000)", n=6_000, seed=90_777,
         kwargs={"method": "mle"}, scored=False),
]


def _time_call(fn, x, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(x, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, x, kwargs, target_seconds, repeats):
    probe = _time_call(fn, x, kwargs, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, x, kwargs, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        x = _pos_sample(case["n"], case["seed"])
        kwargs = case["kwargs"]

        # Warm up both implementations before collecting samples.
        orig(x, **kwargs)
        sol(x, **kwargs)

        o_calls, (om, osd) = _measure(orig, x, kwargs, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, x, kwargs, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n": case["n"],
            "kwargs": {k: v for k, v in kwargs.items() if not callable(v)},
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
            print(f"  {row['label']:<40} {row['t_original_ms_mean']:.3f} -> "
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
