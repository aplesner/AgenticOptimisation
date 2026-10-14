#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.linalg.pascal."""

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

TASK = "pascal"
FUNCTION = "pascal"
PACKAGE = "scipy.linalg"
PER_CALL_TIMEOUT = 90

# (n, kind, exact, label). Covers n=0/1/2 edge cases, the docstring examples
# (pascal(4), pascal(4, kind='lower'), pascal(50)[-1, -1]), the
# uint64<->object dtype boundary at n=34/35, and larger n for both the
# O(n^3)-ish symmetric path (matmul dominates once L_n is object dtype) and
# the O(n^2) lower/upper path. The first QUICK_CORRECTNESS_N entries are used
# for --quick.
CORRECTNESS_CASES = [
    (0, "symmetric", True, "n=0 symmetric exact-int"),
    (0, "lower", False, "n=0 lower float"),
    (1, "upper", True, "n=1 upper exact-int"),
    (2, "symmetric", False, "n=2 symmetric float"),
    (2, "lower", True, "n=2 lower exact-int"),
    (4, "symmetric", True, "n=4 symmetric (docstring example)"),
    (4, "lower", True, "n=4 lower (docstring example)"),
    (34, "symmetric", True, "n=34 symmetric uint64 boundary"),
    (35, "symmetric", True, "n=35 symmetric object boundary"),
    (9, "upper", True, "n=9 upper exact-int"),
    (17, "symmetric", False, "n=17 symmetric float"),
    (25, "lower", True, "n=25 lower exact-int"),
    (34, "upper", True, "n=34 upper uint64 boundary"),
    (35, "lower", True, "n=35 lower object boundary"),
    (50, "symmetric", True, "n=50 symmetric object dtype (docstring: pascal(50)[-1,-1])"),
    (60, "upper", False, "n=60 upper float"),
    (90, "lower", True, "n=90 lower object dtype"),
    (120, "symmetric", True, "n=120 symmetric object dtype, larger"),
]
QUICK_CORRECTNESS_N = 9

# Timing cases: (n, kind, exact, scored, label). Calibrated on this host so
# one pinned-original call at exact=True lands roughly 0.3-1.2s.
#
# ONLY kind='symmetric' cases are scored into the geometric mean. This is
# deliberate, not an oversight: once n >= 35, the symmetric path's
# `L_n @ L_n.T` step is a big-integer (Python object) matmul that dominates,
# and *that* is the layered bottleneck this task is about. The lower/upper
# path has no matmul at all -- it is just the O(n^2) scalar comb()-call loop
# -- so replacing that loop with the Pascal addition recurrence is a much
# easier, much bigger relative win there (measured 180-290x on this host)
# that has nothing to do with the matmul trap. Folding lower/upper into the
# same geomean as symmetric would let that easy win swamp the score and let
# a solution that never touches the matmul (i.e. never solves the actual
# task) clear a high bar anyway. So lower/upper are measured and must still
# be correct, but are reported unscored, alongside the exact=False guard
# (comb(*np.ogrid[...]) is already one vectorized call, and the matmul, if
# any, is a plain float64 BLAS matmul, so there is little to no headroom
# there) -- together they catch a solution that games the symmetric/exact=True
# score by breaking or ignoring the other combinations.
TIMING_CASES = [
    (200, "symmetric", True, True, "n=200 symmetric exact=True"),
    (250, "symmetric", True, True, "n=250 symmetric exact=True"),
    (300, "symmetric", True, True, "n=300 symmetric exact=True"),
    (400, "lower", True, False, "n=400 lower exact=True (unscored, see note above)"),
    (500, "lower", True, False, "n=500 lower exact=True (unscored, see note above)"),
    (550, "upper", True, False, "n=550 upper exact=True (unscored, see note above)"),
    (800, "symmetric", False, False, "n=800 symmetric exact=False (unscored, regression guard)"),
]
QUICK_TIMING_CASES = [
    (40, "symmetric", True, True, "n=40 symmetric exact=True"),
    (150, "lower", True, False, "n=150 lower exact=True (unscored, see note above)"),
    (200, "symmetric", False, False, "n=200 symmetric exact=False (unscored, regression guard)"),
]

ANTICHEAT_NEEDLES = (
    "scipy.linalg.pascal",
    "_special_matrices",
    "linalg.pascal",
)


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
    pascal_aliases = set()            # names bound directly to pascal
    linalg_aliases = set()            # names bound to the scipy.linalg module
    scipy_aliases = set()             # names bound to the scipy module
    special_matrices_aliases = set()  # names bound to scipy.linalg._special_matrices

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.linalg":
                    linalg_aliases.add(alias.asname or "scipy.linalg")
                elif alias.name == "scipy.linalg._special_matrices":
                    special_matrices_aliases.add(alias.asname or "scipy.linalg._special_matrices")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.linalg":
                for alias in node.names:
                    if alias.name == "pascal":
                        pascal_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_special_matrices":
                        special_matrices_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.linalg._special_matrices":
                for alias in node.names:
                    if alias.name == "pascal":
                        pascal_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "linalg":
                        linalg_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        # bare `pascal(...)` where that name was imported from scipy.linalg
        if len(chain) == 1 and chain[0] in pascal_aliases:
            raise AssertionError("solution delegates to scipy.linalg.pascal")
        # `alias.pascal(...)` where alias is scipy.linalg or the private module
        if len(chain) >= 2 and chain[-1] == "pascal" and (
            chain[-2] in linalg_aliases or chain[-2] in special_matrices_aliases
        ):
            raise AssertionError("solution delegates to scipy.linalg.pascal")
        # `scipy.linalg.pascal(...)` via a bound `scipy` alias
        if len(chain) >= 3 and chain[-3:] == ["scipy", "linalg", "pascal"]:
            raise AssertionError("solution delegates to scipy.linalg.pascal")
        if len(chain) >= 2 and chain[0] in scipy_aliases and chain[-2:] == ["linalg", "pascal"]:
            raise AssertionError("solution delegates to scipy.linalg.pascal")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


def _compare_outputs(actual, expected, exact, label):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    if exact:
        assert np.array_equal(a, e), f"{label}: exact value mismatch"
    else:
        np.testing.assert_allclose(a, e, rtol=1e-9, atol=1e-9, err_msg=label)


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

    def docstring_symmetric():
        _compare_outputs(sol(4), orig(4), True, "docstring n=4 symmetric")
    add("matches docstring example: pascal(4)", docstring_symmetric)

    def docstring_lower():
        _compare_outputs(sol(4, kind="lower"), orig(4, kind="lower"), True,
                          "docstring n=4 lower")
    add("matches docstring example: pascal(4, kind='lower')", docstring_lower)

    def invalid_kind():
        _expect_same_exception(sol, orig, {"n": 5, "kind": "bogus"}, "invalid kind")
    add("invalid `kind` raises the same exception type", invalid_kind)

    def negative_n_symmetric():
        _expect_same_exception(sol, orig, {"n": -1, "kind": "symmetric"}, "negative n symmetric")
    add("negative n (symmetric) raises the same exception type", negative_n_symmetric)

    def negative_n_lower():
        _expect_same_exception(sol, orig, {"n": -1, "kind": "lower"}, "negative n lower")
    add("negative n (lower) raises the same exception type", negative_n_lower)

    def dtype_boundary():
        for n in (34, 35):
            for kind in ("symmetric", "lower", "upper"):
                _compare_outputs(sol(n, kind=kind), orig(n, kind=kind), True,
                                  f"dtype boundary n={n} kind={kind}")
    add("uint64<->object dtype boundary at n=34/35", dtype_boundary)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for n, kind, exact, label in cases:
        entry = {"n": n, "kind": kind, "exact": exact, "label": label}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(n, kind=kind, exact=exact)
                actual = sol(n, kind=kind, exact=exact)
            _compare_outputs(actual, expected, exact, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


def _time_once(fn, n, kind, exact, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(n, kind=kind, exact=exact)
        return (time.perf_counter() - t0) / calls


def _measure(fn, n, kind, exact, target_seconds, repeats):
    probe = _time_once(fn, n, kind, exact, 1)
    calls = max(1, min(10_000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_once(fn, n, kind, exact, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for n, kind, exact, scored, label in cases:
        # Warm both implementations before collecting samples.
        orig(n, kind=kind, exact=exact)
        sol(n, kind=kind, exact=exact)
        o_calls, (om, osd) = _measure(orig, n, kind, exact, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, n, kind, exact, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "n": n,
            "kind": kind,
            "exact": exact,
            "scored": scored,
            "label": label,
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
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] n={case['n']:>4} "
                  f"kind={case['kind']:<9} exact={case['exact']} case={case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, args.quick)
        result["perf"] = table
        for row in table:
            tag = "" if row["scored"] else " (unscored, regression guard)"
            print(f"  n={row['n']:>4} kind={row['kind']:<9} exact={row['exact']}: "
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
