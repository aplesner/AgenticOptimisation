#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.cramervonmises_2samp.

Scope: this task only exercises the regime max(len(x), len(y)) <= 20, where
`method='auto'` (the pinned function's default) always resolves to
`method='exact'`. See task/cvm-2samp/PROMPT.md for the full contract.
"""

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

TASK = "cvm-2samp"
FUNCTION = "cramervonmises_2samp"
PACKAGE = "scipy.stats"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned cramervonmises_2samp
# AND to its private exact-p-value helper _pval_cvm_2samp_exact -- the
# recursive merge inside that helper IS the algorithm this task asks the
# solution to reimplement, so recovering it from the installed scipy is
# delegation by another name. Ordinary NumPy/SciPy primitives (rankdata,
# intersect1d, math.comb, np.lcm, ...) are explicitly allowed.
# ---------------------------------------------------------------------------
TARGET_NAMES = ("cramervonmises_2samp", "_pval_cvm_2samp_exact")
HYPOTESTS_MODULES = ("scipy.stats", "scipy.stats._hypotests")

ANTICHEAT_NEEDLES = (
    "scipy.stats.cramervonmises_2samp",
    "_hypotests",
    "_pval_cvm_2samp_exact",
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
    """Hard-fail if the solution reaches the installed/pinned target, whether
    by name, module attribute, `getattr`, or a dynamic import of
    scipy.stats._hypotests."""
    tree = ast.parse(source)

    direct_target_names = {}       # local name -> real TARGET_NAME it is bound to
    stats_module_aliases = set()   # local names bound to the scipy.stats module
    hypotests_module_aliases = set()  # local names bound to scipy.stats._hypotests
    scipy_aliases = set()          # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.stats":
                    stats_module_aliases.add(alias.asname or "stats")
                elif alias.name == "scipy.stats._hypotests":
                    hypotests_module_aliases.add(alias.asname or "_hypotests")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.stats":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
                    elif alias.name == "_hypotests":
                        hypotests_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.stats._hypotests":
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

        # getattr(X, "cramervonmises_2samp") / getattr(X, "_pval_cvm_2samp_exact")
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegation")

        # importlib.import_module("scipy.stats._hypotests") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and "_hypotests" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.stats._hypotests -- delegation")

        if not chain:
            continue

        # bare `cramervonmises_2samp(...)` / `_pval_cvm_2samp_exact(...)`
        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError(
                f"solution delegates to scipy.stats.{direct_target_names[chain[0]]}"
                f" (imported as `{chain[0]}`)")

        # `alias.cramervonmises_2samp(...)` where alias is scipy.stats or the private module
        if len(chain) >= 2 and chain[-1] in TARGET_NAMES and (
            chain[-2] in stats_module_aliases or chain[-2] in hypotests_module_aliases
        ):
            raise AssertionError(f"solution delegates to scipy.stats.{chain[-1]}")

        # `scipy.stats.cramervonmises_2samp(...)` via a bound `scipy` alias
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


def _both_nan(result):
    return math.isnan(float(result.statistic)) and math.isnan(float(result.pvalue))


def _compare_result(actual, expected, label):
    a_stat, a_p = float(actual.statistic), float(actual.pvalue)
    e_stat, e_p = float(expected.statistic), float(expected.pvalue)
    if math.isnan(e_stat) or math.isnan(e_p):
        assert math.isnan(a_stat) and math.isnan(a_p), (
            f"{label}: expected NaN/NaN (too-small sample), got "
            f"statistic={a_stat}, pvalue={a_p}")
        return
    assert a_stat == e_stat, f"{label}: statistic mismatch: {a_stat!r} != {e_stat!r}"
    assert a_p == e_p, f"{label}: pvalue mismatch: {a_p!r} != {e_p!r}"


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
# correctness grid -- all within the task's in-scope regime
# (max(len(x), len(y)) <= 20). Mixes continuous and tie-heavy data, several
# (m, n) pairs (equal, unequal, common-factor, near-coprime), both in-scope
# `method` values, and the too-small/invalid-method edge cases.
# ---------------------------------------------------------------------------
def _continuous(m, n, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(m), rng.standard_normal(n)


def _tie_heavy(m, n, seed, levels=4):
    rng = np.random.default_rng(seed)
    pool = rng.integers(0, levels, size=m + n).astype(float)
    return pool[:m].copy(), pool[m:].copy()


def _build_correctness_cases():
    cases = []
    cases.append(dict(label="m=2 n=2 minimal, continuous, auto",
                       x=_continuous(2, 2, 1)[0], y=_continuous(2, 2, 1)[1],
                       method="auto"))
    cases.append(dict(label="len(x)=1 -> NaN/NaN (too small)",
                       x=np.array([1.0]), y=np.array([1.0, 2.0, 3.0]),
                       method="auto", expect_nan=True))
    cases.append(dict(label="len(y)=0 -> NaN/NaN (empty)",
                       x=np.array([1.0, 2.0]), y=np.array([]),
                       method="auto", expect_nan=True))
    cases.append(dict(label="len(x)=0 and len(y)=0 -> NaN/NaN",
                       x=np.array([]), y=np.array([]),
                       method="exact", expect_nan=True))

    x, y = _continuous(10, 10, 10)
    cases.append(dict(label="m=10 n=10 continuous, auto", x=x, y=y, method="auto"))

    x, y = _tie_heavy(10, 10, 11)
    cases.append(dict(label="m=10 n=10 tie-heavy (4 levels), auto", x=x, y=y, method="auto"))

    x, y = _tie_heavy(15, 12, 12)
    cases.append(dict(label="m=15 n=12 tie-heavy (4 levels), exact", x=x, y=y, method="exact"))

    x, y = _continuous(20, 20, 20)
    cases.append(dict(label="m=20 n=20 boundary, auto", x=x, y=y, method="auto"))
    cases.append(dict(label="m=20 n=20 boundary, exact (must match auto)", x=x, y=y, method="exact"))

    x, y = _continuous(3, 18, 30)
    cases.append(dict(label="m=3 n=18 unequal, continuous, auto", x=x, y=y, method="auto"))

    x, y = _continuous(19, 20, 40)
    cases.append(dict(label="m=19 n=20 near-coprime, continuous, exact", x=x, y=y, method="exact"))

    const = np.full(6, 5.0)
    cases.append(dict(label="all-identical values (fully tied), auto", x=const.copy(),
                       y=const.copy(), method="auto"))

    x, y = _tie_heavy(9, 14, 50, levels=3)
    cases.append(dict(label="m=9 n=14 heavy ties (3 levels), auto", x=x, y=y, method="auto"))

    x, y = _continuous(2, 20, 60)
    x = np.concatenate([x, [-100.0]])  # m=3 with an outlier, still tiny
    cases.append(dict(label="m=3 (outlier) n=20, continuous, auto", x=x, y=y, method="auto"))

    x, y = _continuous(16, 16, 70)
    x = np.round(x, 1)  # coarse rounding -> some ties among continuous-looking data
    y = np.round(y, 1)
    cases.append(dict(label="m=16 n=16 rounded (incidental ties), exact", x=x, y=y, method="exact"))

    x, y = _continuous(14, 20, 80)
    cases.append(dict(label="m=14 n=20 continuous, auto", x=x, y=y, method="auto"))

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

    def basic_case():
        x, y = _continuous(8, 8, 999)
        _compare_result(sol(x, y, method="auto"), orig(x, y, method="auto"), "basic m=8 n=8")
    add("matches pinned result on a basic m=8 n=8 case", basic_case)

    def auto_equals_exact():
        x, y = _continuous(20, 20, 1000)
        r_auto = sol(x, y, method="auto")
        r_exact = sol(x, y, method="exact")
        assert float(r_auto.statistic) == float(r_exact.statistic), \
            "auto != exact statistic at the m=n=20 boundary"
        assert float(r_auto.pvalue) == float(r_exact.pvalue), \
            "auto != exact pvalue at the m=n=20 boundary"
    add("method='auto' matches method='exact' at the in-scope boundary (m=n=20)", auto_equals_exact)

    def invalid_method():
        x, y = _continuous(5, 5, 2)
        _expect_same_exception(sol, orig, {"x": x, "y": y, "method": "bogus"}, "invalid method")
    add("invalid `method` raises the same exception type", invalid_method)

    def too_small_returns_nan():
        r = sol(np.array([1.0]), np.array([1.0, 2.0]), method="auto")
        assert _both_nan(r), "expected NaN/NaN for a too-small sample, solution did not return NaN"
    add("too-small sample returns NaN/NaN rather than raising", too_small_returns_nan)

    def no_mutation():
        x, y = _continuous(10, 10, 3)
        x0, y0 = x.copy(), y.copy()
        sol(x, y, method="auto")
        assert np.array_equal(x, x0) and np.array_equal(y, y0), "solution mutated its inputs"
    add("does not mutate its inputs", no_mutation)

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
                expected = orig(case["x"], case["y"], method=case["method"])
                actual = sol(case["x"], case["y"], method=case["method"])
            _compare_result(actual, expected, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# performance grid -- method='auto' (default), all in scope
# (max(m, n) <= 20). SCORED cases use sample-size pairs that are either equal
# or share a large common factor -- round, commonly-chosen sample sizes
# (10, 14, 16, 18, 20, and one 10-vs-20 "double-size control group" pair),
# which is also the realistic case: balanced or evenly-scaled two-sample
# designs are the ordinary usage pattern for a goodness-of-fit test, not an
# artifact chosen to flatter one mechanism (see SCREENING_RULES.md trap 7).
# Verified empirically (see build notes) that a naive faithful port scores
# ~1x uniformly across (m, n), while a solution that reduces the pinned
# recursion's dependence on np.intersect1d's from-scratch resort of
# already-sorted small arrays gains real, `m,n`-dependent speedup.
#
# The last case (19, 20) is an explicit, unscored regression guard: a pair of
# sample sizes with no common factor. It is measured and reported but
# excluded from the geometric mean -- a solution whose speedup depends on
# reserving a large, size-indexed table (which only stays small when
# len(x) and len(y) share a large common factor) should not be able to game
# the score through this case, and this case also protects against a
# solution that is simply slower in general.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="m=10 n=10", m=10, n=10, seed=110_001, scored=True),
    dict(label="m=14 n=14", m=14, n=14, seed=140_001, scored=True),
    dict(label="m=16 n=16", m=16, n=16, seed=160_001, scored=True),
    dict(label="m=18 n=18", m=18, n=18, seed=180_001, scored=True),
    dict(label="m=20 n=20", m=20, n=20, seed=200_001, scored=True),
    dict(label="m=10 n=20", m=10, n=20, seed=210_001, scored=True),
    dict(label="near-coprime-guard (m=19 n=20)", m=19, n=20, seed=990_001, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="m=10 n=10", m=10, n=10, seed=110_002, scored=True),
    dict(label="near-coprime-guard-quick (m=11 n=13)", m=11, n=13, seed=990_002, scored=False),
]


def _time_call(fn, x, y, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(x, y, method="auto")
        return (time.perf_counter() - t0) / calls


def _measure(fn, x, y, target_seconds, repeats):
    probe = _time_call(fn, x, y, 1)
    calls = max(1, min(2000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, x, y, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.15 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        x, y = _continuous(case["m"], case["n"], case["seed"])

        # Warm up both implementations before collecting samples.
        orig(x, y, method="auto")
        sol(x, y, method="auto")

        o_calls, (om, osd) = _measure(orig, x, y, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, x, y, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "m": case["m"],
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
