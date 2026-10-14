#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.unique_roots."""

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

TASK = "unique-roots"
FUNCTION = "unique_roots"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 60

# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the installed scipy.signal.unique_roots.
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
    ur_aliases = set()            # names bound directly to unique_roots itself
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
                    if alias.name == "unique_roots":
                        ur_aliases.add(alias.asname or alias.name)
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
            if isinstance(arg, ast.Constant) and arg.value == "unique_roots":
                raise AssertionError("solution recovers 'unique_roots' via getattr() -- delegation")
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        if len(chain) == 1 and chain[0] in ur_aliases:
            raise AssertionError("solution delegates to scipy.signal.unique_roots")
        if len(chain) >= 2 and chain[-1] == "unique_roots" and chain[-2] in signal_module_aliases:
            raise AssertionError("solution delegates to scipy.signal.unique_roots")
        if len(chain) >= 3 and chain[-1] == "unique_roots" and chain[-2] in ("signal", "_signaltools") \
                and chain[0] in scipy_aliases:
            raise AssertionError("solution delegates to scipy.signal.unique_roots")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [n for n in ("scipy.signal.unique_roots", "_signaltools") if n in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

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


def _compare_outputs(actual, expected, rtype, label):
    assert isinstance(actual, tuple) and len(actual) == 2, \
        f"{label}: expected a 2-tuple (roots, multiplicity), got {type(actual)}"
    au, am = actual
    eu, em = expected
    au, eu = np.asarray(au), np.asarray(eu)
    am, em = np.asarray(am), np.asarray(em)

    assert au.shape == eu.shape, f"{label}: roots shape {au.shape}, expected {eu.shape}"
    assert au.dtype == eu.dtype, f"{label}: roots dtype {au.dtype}, expected {eu.dtype}"
    assert am.shape == em.shape, f"{label}: multiplicity shape {am.shape}, expected {em.shape}"
    assert am.dtype == em.dtype, f"{label}: multiplicity dtype {am.dtype}, expected {em.dtype}"

    if eu.size:
        if rtype in ("avg", "mean"):
            np.testing.assert_allclose(au, eu, rtol=1e-9, atol=1e-9, err_msg=f"{label}: roots")
        else:
            # 'max'/'min' select an actual input element -- no arithmetic,
            # so this must match exactly.
            assert np.array_equal(au, eu), f"{label}: roots value mismatch: {au} != {eu}"
    if em.size:
        assert np.array_equal(am, em), f"{label}: multiplicity value mismatch: {am} != {em}"


def _build_correctness_cases():
    cases = []

    def add(label, p, kwargs=None, expect_error=False):
        cases.append(dict(label=label, p=np.asarray(p) if not isinstance(p, list) else p,
                           kwargs=kwargs or {}, expect_error=expect_error))

    add("empty input", np.array([]))
    add("single root", np.array([5.0]))
    add("two well-separated roots", np.array([0.0, 10.0]))
    add("all-identical real (n=6)", np.array([3.0] * 6))
    add("all-identical complex (n=4)", np.array([1 + 2j] * 4))

    add("docstring example, avg", [0, 1.3, 1.31, 2.8, 1.25, 2.2, 10.3],
        kwargs=dict(tol=2e-2, rtype="avg"))

    # Non-transitive grouping: a-b close, b-c close, a-c NOT close. Whichever
    # element is processed first determines the grouping.
    add("chain, a first: {a,b} then {c}", np.array([0.0, 0.0005, 0.0011]),
        kwargs=dict(tol=1e-3))
    add("chain, c first: {c,b} then {a}", np.array([0.0011, 0.0005, 0.0]),
        kwargs=dict(tol=1e-3))
    add("chain, b first: {a,b,c} all in one group", np.array([0.0005, 0.0, 0.0011]),
        kwargs=dict(tol=1e-3))

    add("rtype='max'", np.array([1.0, 1.0002, 5.0]), kwargs=dict(tol=1e-3, rtype="max"))
    add("rtype='maximum' alias", np.array([1.0, 1.0002]), kwargs=dict(tol=1e-3, rtype="maximum"))
    add("rtype='min'", np.array([1.0, 1.0002, 5.0]), kwargs=dict(tol=1e-3, rtype="min"))
    add("rtype='minimum' alias", np.array([1.0, 1.0002]), kwargs=dict(tol=1e-3, rtype="minimum"))
    add("rtype='avg'", np.array([1.0, 1.0002, 5.0]), kwargs=dict(tol=1e-3, rtype="avg"))
    add("rtype='mean' alias", np.array([1.0, 1.0002]), kwargs=dict(tol=1e-3, rtype="mean"))
    add("invalid rtype raises", np.array([1.0, 2.0]), kwargs=dict(rtype="bogus"),
        expect_error=True)

    add("complex, equal real differ imag, max", np.array([1 + 2j, 1 + 2.0001j]),
        kwargs=dict(tol=1e-3, rtype="max"))
    add("complex, equal real differ imag, min", np.array([1 + 2j, 1 + 2.0001j]),
        kwargs=dict(tol=1e-3, rtype="min"))
    add("complex, differing real part, max", np.array([1 + 5j, 2 + 1j]),
        kwargs=dict(tol=2.0, rtype="max"))
    add("complex, mixed group, avg", np.array([1 + 5j, 1.0002 + 5.0001j, 9 + 1j]),
        kwargs=dict(tol=1e-3, rtype="avg"))

    add("plain python list input", [1.0, 1.0001, 5.0])
    add("tol=0, exact duplicates only", np.array([2.0, 2.0, 3.0]), kwargs=dict(tol=0))
    add("negative real parts", np.array([-5.0, -5.0001, 3.0]), kwargs=dict(tol=1e-3))

    rng = np.random.default_rng(4242)
    mid_mostly_unique = _make_mostly_unique(300, rng, tol=1e-3, cluster_frac=0.08)
    add("moderate mostly-unique mix (n=300)", mid_mostly_unique, kwargs=dict(tol=1e-3))
    mid_clustered = _make_clustered(300, rng, tol=1e-3)
    add("moderate heavily-clustered mix (n=300)", mid_clustered, kwargs=dict(tol=1e-3))

    return cases


def _make_mostly_unique(n, rng, tol=1e-3, cluster_frac=0.05, box=100.0):
    """Mostly-distinct roots with a small fraction of tight near-duplicate
    pairs -- representative of typical pole/root sets from filter design or
    root-finding, where most roots are numerically distinct and only a few
    coincide (repeated poles, near-degenerate conjugate pairs, etc.)."""
    base = rng.uniform(-box, box, n) + 1j * rng.uniform(-box, box, n)
    n_clustered = int(n * cluster_frac)
    n_clustered -= n_clustered % 2
    if n_clustered > 0:
        idx = rng.choice(n, size=n_clustered, replace=False)
        for i in range(0, len(idx), 2):
            a, b = idx[i], idx[i + 1]
            base[b] = base[a] + (tol * 0.3) * (rng.random() + 1j * rng.random())
    return base


def _make_clustered(n, rng, tol=1e-3):
    """All roots packed into one tight cluster -- the adversarial opposite
    of `_make_mostly_unique`, used only as an unscored regression guard."""
    center = 5.0 + 2.0j
    return center + (tol * 2) * (rng.standard_normal(n) + 1j * rng.standard_normal(n))


CORRECTNESS_CASES = _build_correctness_cases()
_QUICK_LABELS = {
    "empty input", "single root", "all-identical real (n=6)",
    "docstring example, avg", "chain, a first: {a,b} then {c}",
    "chain, b first: {a,b,c} all in one group", "rtype='max'", "rtype='avg'",
    "invalid rtype raises", "complex, equal real differ imag, max",
    "plain python list input", "moderate mostly-unique mix (n=300)",
    "moderate heavily-clustered mix (n=300)",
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
            p = case["p"]
            kwargs = case["kwargs"]
            rtype = kwargs.get("rtype", "min")
            with time_limit(PER_CALL_TIMEOUT):
                if case["expect_error"]:
                    _expect_same_exception(sol, orig, (p,), kwargs, label)
                else:
                    expected = orig(p, **kwargs)
                    actual = sol(p, **kwargs)
                    _compare_outputs(actual, expected, rtype, label)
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
        p = np.array([0.0, 1.3, 1.31, 2.8, 1.25, 2.2, 10.3])
        _compare_outputs(sol(p), orig(p), "min", "default call")
    add("matches on the default (tol=1e-3, rtype='min') docstring example", default_call)

    def avg_call():
        p = np.array([0, 1.3, 1.31, 2.8, 1.25, 2.2, 10.3])
        kwargs = dict(tol=2e-2, rtype="avg")
        _compare_outputs(sol(p, **kwargs), orig(p, **kwargs), "avg", "rtype='avg' call")
    add("matches on an rtype='avg' call", avg_call)

    def empty_call():
        p = np.array([])
        _compare_outputs(sol(p), orig(p), "min", "empty input")
    add("handles empty input (dtype/shape match)", empty_call)

    def non_transitive_grouping():
        # b processed first must merge all three into one group.
        p = np.array([0.0005, 0.0, 0.0011])
        _compare_outputs(sol(p, tol=1e-3), orig(p, tol=1e-3), "min", "non-transitive grouping")
    add("reproduces order-dependent, non-transitive grouping", non_transitive_grouping)

    def invalid_rtype_raises():
        _expect_same_exception(sol, orig, (np.array([1.0, 2.0]),), dict(rtype="bogus"),
                                "invalid rtype")
    add("invalid `rtype` raises the same exception type", invalid_rtype_raises)

    return checks


# ---------------------------------------------------------------------------
# performance grid
#
# Mechanism recap (see PROMPT.md for what the solution is told): the pinned
# implementation loops over roots one at a time, doing a fresh
# `tree.query_ball_point` call (plus Python-level filtering/bookkeeping) per
# unprocessed root.
#
# The realistic common case for this function is a set of roots that are
# mostly distinct, with only occasional near-duplicates -- e.g. poles from
# filter design, or roots from a root-finder, which are numerically distinct
# except for the rare repeated/degenerate pole. `_make_mostly_unique` builds
# exactly that: widely-scattered points with a small (5-8%) fraction forming
# tight near-duplicate pairs. This is why it makes up the bulk of the scored
# grid below, per the task's own guidance to prefer the realistic input
# distribution over whichever one maximises the score.
#
# `_make_clustered` is the adversarial opposite -- every root packed into one
# tight cluster -- included as an explicit, UNSCORED regression guard: dense
# clustering is a fundamentally different regime for any KD-tree-based
# grouping approach (a single query can return a large fraction of all
# points), and a solution that only targets the sparse, mostly-unique regime
# should not be penalized for it here, but a solution that silently produces
# wrong output (rather than just being unimpressive) on this input must still
# fail correctness (see CORRECTNESS_CASES's clustered case above).
# ---------------------------------------------------------------------------

TIMING_CASES = [
    dict(label="mostly-unique n=20000", kind="mostly_unique", n=20_000, scored=True),
    dict(label="mostly-unique n=80000", kind="mostly_unique", n=80_000, scored=True),
    dict(label="mostly-unique n=200000", kind="mostly_unique", n=200_000, scored=True),
    dict(label="mostly-unique n=350000", kind="mostly_unique", n=350_000, scored=True),
    dict(label="heavily-clustered n=4000 (guard)", kind="clustered", n=4_000, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="mostly-unique n=3000", kind="mostly_unique", n=3_000, scored=True),
    dict(label="mostly-unique n=8000", kind="mostly_unique", n=8_000, scored=True),
    dict(label="heavily-clustered n=800 (guard)", kind="clustered", n=800, scored=False),
]


def _build_timing_case(case, seed):
    rng = np.random.default_rng(seed)
    if case["kind"] == "mostly_unique":
        p = _make_mostly_unique(case["n"], rng, tol=1e-3, cluster_frac=0.05)
    elif case["kind"] == "clustered":
        p = _make_clustered(case["n"], rng, tol=1e-3)
    else:
        raise ValueError(case["kind"])
    return p, dict(tol=1e-3, rtype="min")


def _time_call(fn, p, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(p, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, p, kwargs, target_seconds, repeats):
    probe = _time_call(fn, p, kwargs, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, p, kwargs, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for index, case in enumerate(cases):
        p, kwargs = _build_timing_case(case, seed=80_000 + index)

        orig(p, **kwargs)
        sol(p, **kwargs)

        o_calls, (om, osd) = _measure(orig, p, kwargs, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, p, kwargs, target_seconds, repeats)
        speedup = (om / sm) if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "kind": case["kind"],
            "n": case["n"],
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
            print(f"  {row['label']:<34} {row['t_original_ms_mean']:.4f} -> "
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
