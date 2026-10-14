#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.integrate.quad_vec."""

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

TASK = "quad-vec"
FUNCTION = "quad_vec"
PACKAGE = "scipy.integrate"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the installed/pinned scipy.integrate.quad_vec.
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
    target_aliases = set()      # names bound directly to quad_vec
    module_aliases = set()      # names bound to scipy.integrate._quad_vec
    integrate_aliases = set()   # names bound to scipy.integrate
    scipy_aliases = set()       # names bound to the top-level `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname
                if bound is None:
                    top = alias.name.split(".")[0]
                    if top == "scipy":
                        scipy_aliases.add(top)
                    continue
                if alias.name == "scipy.integrate._quad_vec":
                    module_aliases.add(bound)
                elif alias.name == "scipy.integrate":
                    integrate_aliases.add(bound)
                elif alias.name == "scipy":
                    scipy_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module
            if mod == "scipy.integrate":
                for alias in node.names:
                    if alias.name == "quad_vec":
                        target_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_quad_vec":
                        module_aliases.add(alias.asname or alias.name)
            elif mod == "scipy.integrate._quad_vec":
                for alias in node.names:
                    if alias.name == "quad_vec":
                        target_aliases.add(alias.asname or alias.name)
            elif mod == "scipy":
                for alias in node.names:
                    if alias.name == "integrate":
                        integrate_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, ast.Constant) and arg.value == "quad_vec":
                raise AssertionError("solution recovers 'quad_vec' via getattr() -- delegation")
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        # bare `quad_vec(...)` imported directly from scipy
        if len(chain) == 1 and chain[0] in target_aliases:
            raise AssertionError("solution delegates to scipy.integrate.quad_vec")
        # `integrate.quad_vec(...)` / `_quad_vec.quad_vec(...)`
        if len(chain) >= 2 and chain[-1] == "quad_vec" and chain[-2] in (
                integrate_aliases | module_aliases):
            raise AssertionError("solution delegates to scipy.integrate.quad_vec")
        # `scipy.integrate.quad_vec(...)` / `scipy.integrate._quad_vec.quad_vec(...)`
        if len(chain) >= 3 and chain[0] in scipy_aliases and chain[1] == "integrate" \
                and chain[-1] == "quad_vec":
            raise AssertionError("solution delegates to scipy.integrate.quad_vec")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [n for n in ("scipy.integrate.quad_vec", "_quad_vec", "integrate.quad_vec")
            if n in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# integrand family
#
# `f = lambda x: x**alpha` with `alpha = linspace(0, 2, d)` is the docstring's
# own example, used here as the pinned, deterministic integrand for every
# case: it is a genuine vector-valued function whose output dimension is the
# scaling knob, and matches the naive/best numbers this task was calibrated
# against (see verify_quad_vec.py's TIMING_CASES comment below).
# ---------------------------------------------------------------------------


def _power_integrand(d, work=0):
    alpha = np.linspace(0.0, 2.0, num=d)
    if work:
        def f(x):
            acc = 0.0
            for i in range(work):
                acc += math.sin(x * 0.001 * i)
            return x ** alpha + acc * 0.0
        return f

    def f(x):
        return x ** alpha
    return f


def _scalar_integrand(x):
    return float(np.exp(-x ** 2))


# ---------------------------------------------------------------------------
# result comparison
# ---------------------------------------------------------------------------


def _compare_result(actual, expected, label, full_output, neval_floor_frac=None):
    if full_output:
        a_res, a_err, a_info = actual
        e_res, e_err, e_info = expected
    else:
        a_res, a_err = actual
        e_res, e_err = expected

    is_scalar_expected = isinstance(e_res, (float, complex)) and not isinstance(e_res, np.ndarray)
    if is_scalar_expected:
        assert isinstance(a_res, (float, complex)), \
            f"{label}: expected a plain float/complex, got {type(a_res)}"
    a_arr, e_arr = np.asarray(a_res), np.asarray(e_res)
    assert a_arr.shape == e_arr.shape, f"{label}: shape {a_arr.shape}, expected {e_arr.shape}"
    np.testing.assert_allclose(a_arr, e_arr, rtol=1e-6, atol=1e-9, err_msg=f"{label}: res")
    np.testing.assert_allclose(a_err, e_err, rtol=1e-2, atol=1e-9, err_msg=f"{label}: err")

    if full_output:
        assert a_info.success == e_info.success, f"{label}: info.success mismatch"
        assert a_info.status == e_info.status, f"{label}: info.status mismatch"
        assert a_info.message == e_info.message, f"{label}: info.message mismatch"
        floor = neval_floor_frac if neval_floor_frac is not None else 0.9
        assert a_info.neval >= floor * e_info.neval, (
            f"{label}: info.neval={a_info.neval} is far below the reference's "
            f"{e_info.neval} -- looks like early stopping / looser convergence, "
            f"not a faster implementation of the same algorithm")
        ai = np.asarray(a_info.intervals)
        ei = np.asarray(e_info.intervals)
        assert ai.shape == ei.shape, f"{label}: info.intervals shape mismatch"
        # Order of leftover leaf intervals can depend on heap tie-breaks; sort
        # both before comparing so this isn't a false failure.
        a_sorted = ai[np.lexsort((ai[:, 1], ai[:, 0]))]
        e_sorted = ei[np.lexsort((ei[:, 1], ei[:, 0]))]
        np.testing.assert_allclose(a_sorted, e_sorted, rtol=1e-6, atol=1e-9,
                                    err_msg=f"{label}: info.intervals")


# ---------------------------------------------------------------------------
# interface / canary checks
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

    def docstring_example():
        f = _power_integrand(30)
        _compare_result(sol(f, 0.0, 2.0), orig(f, 0.0, 2.0), "docstring example (d=30)",
                         full_output=False)
    add("matches the docstring example (vector output, d=30)", docstring_example)

    def scalar_return():
        _compare_result(sol(_scalar_integrand, 0.0, 5.0), orig(_scalar_integrand, 0.0, 5.0),
                         "scalar-valued integrand", full_output=False)
    add("plain float integrand returns a plain float (not an array)", scalar_return)

    def full_output_smoke():
        f = _power_integrand(20)
        _compare_result(sol(f, 0.0, 2.0, full_output=True), orig(f, 0.0, 2.0, full_output=True),
                         "full_output=True (d=20)", full_output=True)
    add("full_output=True exposes matching info fields", full_output_smoke)

    def reversed_bounds():
        f = _power_integrand(10)
        _compare_result(sol(f, 2.0, 0.0), orig(f, 2.0, 0.0), "reversed bounds (b<a)",
                         full_output=False)
    add("reversed bounds (b < a) match the pinned behavior", reversed_bounds)

    def zero_width():
        f = _power_integrand(10)
        _compare_result(sol(f, 1.0, 1.0), orig(f, 1.0, 1.0), "zero-width interval (a==b)",
                         full_output=False)
    add("zero-width interval (a == b) matches the pinned behavior", zero_width)

    def norm_max():
        f = _power_integrand(15)
        _compare_result(sol(f, 0.0, 2.0, norm='max'), orig(f, 0.0, 2.0, norm='max'),
                         "norm='max'", full_output=False)
    add("norm='max' selects the same error norm as the pinned code", norm_max)

    return checks


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

CORRECTNESS_CASES = [
    dict(label="docstring example (d=30, [0,2], default tol)", d=30, a=0.0, b=2.0, kwargs={}),
    dict(label="d=1 vector edge case", d=1, a=0.0, b=2.0, kwargs={}),
    dict(label="loose epsrel (1e-3)", d=15, a=0.0, b=2.0, kwargs=dict(epsrel=1e-3)),
    dict(label="tight epsabs binding (loose epsrel)", d=15, a=0.0, b=2.0,
         kwargs=dict(epsrel=1.0, epsabs=1e-6)),
    dict(label="norm='max'", d=15, a=0.0, b=2.0, kwargs=dict(norm='max')),
    dict(label="reversed bounds (b<a)", d=10, a=2.0, b=0.0, kwargs={}),
    dict(label="zero-width interval (a==b)", d=10, a=1.0, b=1.0, kwargs={}),
    dict(label="full_output=True (d=20)", d=20, a=0.0, b=2.0, kwargs=dict(full_output=True)),
    dict(label="larger vector, tighter tolerance (d=200, epsrel=1e-10)", d=200, a=0.0, b=2.0,
         kwargs=dict(epsrel=1e-10)),
]
_QUICK_LABELS = {
    "docstring example (d=30, [0,2], default tol)",
    "d=1 vector edge case",
    "full_output=True (d=20)",
    "reversed bounds (b<a)",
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
            f = _power_integrand(case["d"])
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(f, case["a"], case["b"], **case["kwargs"])
                actual = sol(f, case["a"], case["b"], **case["kwargs"])
            _compare_result(actual, expected, label, full_output=case["kwargs"].get(
                "full_output", False))
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# neval comparability check -- run each SCORED timing configuration once with
# full_output=True (not timed) to prove the solution does a comparable amount
# of adaptive-subdivision work, not just a numerically-close answer via a
# looser convergence. See PROMPT.md's "Adaptivity" section.
# ---------------------------------------------------------------------------


def check_neval_comparability(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    results = []
    all_ok = True
    for case in cases:
        label = f"neval-check: {case['label']}"
        entry = {"label": label}
        try:
            f = _power_integrand(case["d"], work=case.get("work", 0))
            kwargs = dict(case["kwargs"])
            kwargs["full_output"] = True
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(f, case["a"], case["b"], **kwargs)
                actual = sol(f, case["a"], case["b"], **kwargs)
            _compare_result(actual, expected, label, full_output=True)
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
# `d` (the output dimension of f) is the scaling knob. Chosen range 1..1000
# is the docstring's own use case (`alpha = np.linspace(0, 2, num=...)`)
# scaled from a single value up to a 1000-entry parameter sweep -- a
# realistic span for "integrate this family of functions all at once" rather
# than a ratio picked to flatter one implementation. Re-timed sequentially on
# an idle machine (see BUILD_SPEC): the win DECAYS as d grows (naive
# 2.21x->1.26x, best 4.76x->1.41x, geomean best ~2.67x) because the per-call
# Python-level bookkeeping being optimized is fixed-cost per quadrature
# evaluation/subdivision, while the real numeric work inside f (and inside
# any vectorized replacement) grows with d -- this is reported honestly, not
# hidden, and the grid is NOT stacked at d=1 to inflate the score.
#
# Guard (unscored): an "expensive-integrand" case with the same d=10 vector
# integrand but an artificial ~3000-op inner loop per f-call. This mirrors
# the `optimize.approx_fprime` trap noted in SCREENING_RULES.md: once the
# objective's own per-call cost dominates, optimizing the framework's fixed
# per-call overhead buys almost nothing. Included so a solution that wins by
# assuming a cheap f (e.g. by doing extra bookkeeping in exchange for saving
# a fraction of a cheap f-call) can't hide a regression on realistic
# expensive integrands.
# ---------------------------------------------------------------------------

TIMING_CASES = [
    dict(label="d=1", d=1, a=0.0, b=2.0, kwargs=dict(epsrel=1e-8), scored=True),
    dict(label="d=10", d=10, a=0.0, b=2.0, kwargs=dict(epsrel=1e-8), scored=True),
    dict(label="d=100", d=100, a=0.0, b=2.0, kwargs=dict(epsrel=1e-8), scored=True),
    dict(label="d=1000", d=1000, a=0.0, b=2.0, kwargs=dict(epsrel=1e-8), scored=True),
    dict(label="expensive-integrand guard (d=10, ~3000 sin()/call)", d=10, a=0.0, b=2.0,
         kwargs=dict(epsrel=1e-8), work=3000, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="d=10-quick", d=10, a=0.0, b=2.0, kwargs=dict(epsrel=1e-8), scored=True),
    dict(label="d=1000-quick", d=1000, a=0.0, b=2.0, kwargs=dict(epsrel=1e-8), scored=True),
]


def _time_call(fn, f, a, b, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(f, a, b, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, f, a, b, kwargs, target_seconds, repeats):
    probe = _time_call(fn, f, a, b, kwargs, 1)
    calls = max(1, min(2000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, f, a, b, kwargs, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.3 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []

    # CPU-frequency ramp-up warm-up: exercise both implementations on a
    # small throwaway case before any real measurement (the host may be
    # under load from other concurrent verifier runs).
    warm_f = _power_integrand(5)
    for _ in range(3):
        orig(warm_f, 0.0, 1.0, epsrel=1e-6)
        sol(warm_f, 0.0, 1.0, epsrel=1e-6)

    for case in cases:
        f = _power_integrand(case["d"], work=case.get("work", 0))
        a, b, kwargs = case["a"], case["b"], case["kwargs"]

        orig(f, a, b, **kwargs)
        sol(f, a, b, **kwargs)

        o_calls, (om, osd) = _measure(orig, f, a, b, kwargs, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, f, a, b, kwargs, target_seconds, repeats)
        speedup = (om / sm) if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "d": case["d"],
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
        neval_ok, neval_checks = check_neval_comparability(sol, orig, args.quick)
        result["correctness"] = correctness + neval_checks
        for case in correctness + neval_checks:
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] {case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok and neval_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, args.quick)
        result["perf"] = table
        for row in table:
            tag = "" if row["scored"] else " (unscored, expensive-integrand guard)"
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
