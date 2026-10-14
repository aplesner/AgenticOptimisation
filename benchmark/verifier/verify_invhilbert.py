#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.linalg.invhilbert."""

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

TASK = "invhilbert"
FUNCTION = "invhilbert"
PACKAGE = "scipy.linalg"
PER_CALL_TIMEOUT = 90

# NOTE ON THIS TASK'S DIFFICULTY (see PROMPT.md / final report): this is an
# EASY control task. The default exact=False path's entire win is one
# vectorization step (replace the O(n^2) scalar comb() loop with three
# whole-array comb() calls) -- naive vectorization essentially equals the
# best achievable implementation. It is included as a low-difficulty anchor
# in the task pool, not because it is expected to discriminate strongly
# between models.

# (n, exact, label). Covers n=0/1/2 edge cases, the docstring examples, the
# int64<->object dtype boundary at n=14/15 (NOTE: this threshold is 14, not
# the 34/35 boundary `pascal`/`invpascal` use in the same source file), and
# larger n for both exact settings. The first QUICK_CORRECTNESS_N entries
# are used for --quick.
CORRECTNESS_CASES = [
    (0, True, "n=0 exact-int"),
    (0, False, "n=0 float"),
    (1, True, "n=1 exact-int"),
    (1, False, "n=1 float"),
    (2, False, "n=2 float"),
    (2, True, "n=2 exact-int"),
    (4, False, "n=4 float (docstring example)"),
    (4, True, "n=4 exact-int (docstring example)"),
    (14, True, "n=14 int64 boundary"),
    (15, True, "n=15 object boundary"),
    (16, False, "n=16 float (docstring example, has overflowing entries downstream)"),
    (16, True, "n=16 exact-int (docstring example)"),
    (20, False, "n=20 float"),
    (34, True, "n=34 exact-int (well past object boundary)"),
    (60, True, "n=60 exact-int, deep object dtype"),
    (90, False, "n=90 float"),
    (120, True, "n=120 exact-int, deep object dtype"),
]
QUICK_CORRECTNESS_N = 10

# Scored grid: default exact=False, calibrated on this host so one pinned-
# original call lands roughly in the 0.4-1.5s range. exact=True is NOT part
# of the scored grid (see PROMPT.md and bench() below for why) -- it is a
# separate unscored regression guard.
TIMING_CASES = [350, 450, 550, 650]
QUICK_TIMING_CASES = [60, 120]

# Unscored guards, run and reported but excluded from the geomean:
#   - exact=True at a moderate n: comb() does not support array arguments
#     under exact=True ("Array arguments accepted only for exact=False
#     case" -- see SCREENING_RULES.md's non-default-kwarg-gate trap), so
#     the big three-whole-array-comb() trick that wins the scored path is
#     simply not available here. Real headroom still exists (swapping the
#     scalar scipy.special.comb(exact=True) calls for the stdlib
#     math.comb, which is a compiled C function, measured ~3.8x on this
#     host at n=220) but it is much smaller than the scored path's ~31x,
#     and a solution could "win" by quietly breaking or slowing this path
#     while over-fitting the exact=False vectorization. This guard catches
#     that.
#   - a tiny n (exact=False): at n=3 the O(n^2) scalar loop is only a few
#     microseconds, so a vectorized implementation's fixed numpy call
#     overhead (building index grids, three comb() dispatches) is
#     comparable to or larger than the loop it replaces. Measured on this
#     host: naive vectorization is ~1.0-1.1x here, i.e. genuinely "little
#     speedup available" -- the intended guard shape from the build spec.
GUARD_EXACT_TRUE_N = 220
GUARD_TINY_N = 3

ANTICHEAT_NEEDLES = (
    "scipy.linalg.invhilbert",
    "_special_matrices",
    "linalg.invhilbert",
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
    invhilbert_aliases = set()        # names bound directly to invhilbert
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
                    if alias.name == "invhilbert":
                        invhilbert_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_special_matrices":
                        special_matrices_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.linalg._special_matrices":
                for alias in node.names:
                    if alias.name == "invhilbert":
                        invhilbert_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "linalg":
                        linalg_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, ast.Constant) and arg.value == "invhilbert":
                raise AssertionError("solution recovers 'invhilbert' via getattr() -- delegation")
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        # bare `invhilbert(...)` where that name was imported from scipy.linalg
        if len(chain) == 1 and chain[0] in invhilbert_aliases:
            raise AssertionError("solution delegates to scipy.linalg.invhilbert")
        # `alias.invhilbert(...)` where alias is scipy.linalg or the private module
        if len(chain) >= 2 and chain[-1] == "invhilbert" and (
            chain[-2] in linalg_aliases or chain[-2] in special_matrices_aliases
        ):
            raise AssertionError("solution delegates to scipy.linalg.invhilbert")
        # `scipy.linalg.invhilbert(...)` via a bound `scipy` alias
        if len(chain) >= 3 and chain[-3:] == ["scipy", "linalg", "invhilbert"]:
            raise AssertionError("solution delegates to scipy.linalg.invhilbert")
        if len(chain) >= 2 and chain[0] in scipy_aliases and chain[-2:] == ["linalg", "invhilbert"]:
            raise AssertionError("solution delegates to scipy.linalg.invhilbert")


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
        # allclose treats same-signed inf as equal to inf, which is exactly
        # what we want here: invhilbert(n, exact=False) genuinely overflows
        # to inf for some entries once n is large enough, and that overflow
        # must reproduce at the same positions, not be "fixed".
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

    def docstring_default():
        _compare_outputs(sol(4), orig(4), False, "docstring n=4 exact=False")
    add("matches docstring example: invhilbert(4)", docstring_default)

    def docstring_exact():
        _compare_outputs(sol(4, exact=True), orig(4, exact=True), True,
                          "docstring n=4 exact=True")
    add("matches docstring example: invhilbert(4, exact=True)", docstring_exact)

    def negative_n():
        _expect_same_exception(sol, orig, {"n": -1}, "negative n")
    add("negative n raises the same exception type", negative_n)

    def negative_n_exact():
        _expect_same_exception(sol, orig, {"n": -1, "exact": True}, "negative n exact=True")
    add("negative n (exact=True) raises the same exception type", negative_n_exact)

    def dtype_boundary():
        for n in (14, 15):
            _compare_outputs(sol(n, exact=True), orig(n, exact=True), True,
                              f"dtype boundary n={n}")
    add("int64<->object dtype boundary at n=14/15", dtype_boundary)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for n, exact, label in cases:
        entry = {"n": n, "exact": exact, "label": label}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(n, exact=exact)
                actual = sol(n, exact=exact)
            _compare_outputs(actual, expected, exact, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


def _time_once(fn, n, exact, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(n, exact=exact)
        return (time.perf_counter() - t0) / calls


def _measure(fn, n, exact, target_seconds, repeats):
    probe = _time_once(fn, n, exact, 1)
    calls = max(1, min(10_000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_once(fn, n, exact, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    scored_ns = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []

    def run_case(n, exact, scored, note):
        # Warm both implementations before collecting samples.
        orig(n, exact=exact)
        sol(n, exact=exact)
        o_calls, (om, osd) = _measure(orig, n, exact, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, n, exact, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "n": n,
            "exact": exact,
            "scored": scored,
            "reps": s_calls,
            "reps_orig": o_calls,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "speedup": round(speedup, 4) if speedup else None,
            "note": note,
        })

    for n in scored_ns:
        run_case(n, False, True, "scored: exact=False (default); wall-clock per invhilbert(n) call")

    # Unscored regression guards (always run, even in --quick, at reduced n).
    guard_exact_n = 60 if quick else GUARD_EXACT_TRUE_N
    run_case(guard_exact_n, True, False,
             "unscored guard: exact=True -- comb() can't vectorize here, headroom is much "
             "smaller; checks the scored path didn't win by breaking this one")
    run_case(GUARD_TINY_N, False, False,
             "unscored guard: tiny n, exact=False -- fixed call overhead dominates, "
             "little/no speedup available")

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
                  f"exact={case['exact']} case={case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, args.quick)
        result["perf"] = table
        for row in table:
            tag = "" if row["scored"] else " (unscored, regression guard)"
            print(f"  n={row['n']:>4} exact={row['exact']!s:<5}: "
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
