#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.cluster.vq.kmeans2 with
minit='++' (k-means++ seeding).

The pinned original recomputes ``cdist`` against ALL previously chosen
centers on every iteration of ``_kpp`` (the k-means++ seeding helper),
giving O(k^2 * N * d) instead of the O(k * N * d) a running minimum-distance
array achieves. Because ``kmeans2`` consumes randomness during seeding, the
comparison against the pinned original must match bit-for-bit given the same
seed -- see PROMPT.md for why a running-min rewrite can (and must) reproduce
the exact stream and exact output, not just a statistically similar one.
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
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "kmeans2-pp"
FUNCTION = "kmeans2"
PACKAGE = "scipy.cluster.vq"
PER_CALL_TIMEOUT = 180


# ---------------------------------------------------------------------------
# data generation (never part of the timed region; fixed seeds throughout so
# the correctness grid is reproducible)
# ---------------------------------------------------------------------------

def _make_data(spec):
    kind = spec[0]
    if kind == "gauss":
        _, n, d, seed = spec
        return np.random.default_rng(seed).standard_normal((n, d))
    if kind == "gauss1d":
        _, n, _unused, seed = spec
        return np.random.default_rng(seed).standard_normal(n)
    if kind == "gauss32":
        _, n, d, seed = spec
        return np.random.default_rng(seed).standard_normal((n, d)).astype(np.float32)
    if kind == "degen3":
        # A handful of unique locations repeated many times: k-means++ is
        # forced to reuse near-duplicate points once unique locations run
        # out, deterministically producing empty clusters after refinement.
        _, n, d, seed = spec
        rng = np.random.default_rng(seed)
        base = rng.standard_normal((3, d)) * 12.0
        reps = -(-n // 3)
        return np.repeat(base, reps, axis=0)[:n]
    if kind == "blobs":
        _, n, d, k_true, seed = spec
        rng = np.random.default_rng(seed)
        centers = rng.uniform(-10.0, 10.0, size=(k_true, d))
        assign = rng.integers(0, k_true, size=n)
        return centers[assign] + rng.normal(0.0, 0.5, size=(n, d))
    raise ValueError(f"unknown data spec: {spec}")


def _apply_rng(spec):
    """Build a fresh rng argument from a (kind, value) spec. Called
    separately for the original and the solution so a stateful Generator
    given to one is never accidentally shared with (and thus advanced by)
    the other."""
    if spec is None:
        return None
    kind, val = spec
    if kind == "int":
        return val
    if kind == "gen":
        return np.random.default_rng(val)
    raise ValueError(spec)


def _fresh_kwargs(kwargs_base, rng_spec):
    kw = dict(kwargs_base)
    rng_val = _apply_rng(rng_spec)
    if rng_val is not None:
        kw["rng"] = rng_val
    return kw


# ---------------------------------------------------------------------------
# anti-cheat: reject delegation to the installed target (kmeans2 and its
# _kpp seeding helper), warn on suspicious references to pinned internals.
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
    """Reject calls to the installed scipy.cluster.vq.kmeans2 / _kpp, direct
    or via a bound alias, and obvious getattr-based recovery of either."""
    tree = ast.parse(source)

    scipy_aliases = set()
    cluster_aliases = set()
    vq_aliases = set()
    vqimpl_aliases = set()
    kmeans2_names = set()
    kpp_names = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.cluster":
                    cluster_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.cluster.vq":
                    vq_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.cluster.vq._vq_impl":
                    vqimpl_aliases.add(alias.asname or "scipy")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "scipy":
                for alias in node.names:
                    if alias.name == "cluster":
                        cluster_aliases.add(alias.asname or "cluster")
            elif mod == "scipy.cluster":
                for alias in node.names:
                    if alias.name == "vq":
                        vq_aliases.add(alias.asname or "vq")
            elif mod == "scipy.cluster.vq":
                for alias in node.names:
                    if alias.name == "kmeans2":
                        kmeans2_names.add(alias.asname or "kmeans2")
                    elif alias.name == "_kpp":
                        kpp_names.add(alias.asname or "_kpp")
                    elif alias.name == "_vq_impl":
                        vqimpl_aliases.add(alias.asname or "_vq_impl")
            elif mod == "scipy.cluster.vq._vq_impl":
                for alias in node.names:
                    if alias.name == "kmeans2":
                        kmeans2_names.add(alias.asname or "kmeans2")
                    elif alias.name == "_kpp":
                        kpp_names.add(alias.asname or "_kpp")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and (func.id in kmeans2_names or func.id in kpp_names):
            raise AssertionError(f"solution delegates to scipy.cluster.vq's {func.id}")
        chain = _attribute_chain(func)
        if chain:
            tail = chain[-1]
            if tail in ("kmeans2", "_kpp"):
                if len(chain) >= 2 and (chain[-2] in vq_aliases or chain[-2] in vqimpl_aliases):
                    raise AssertionError(f"solution delegates to scipy.cluster.vq.{tail}")
                if len(chain) >= 3 and chain[-2] == "vq" and chain[-3] in cluster_aliases:
                    raise AssertionError(f"solution delegates to scipy.cluster.vq.{tail}")
                if (len(chain) >= 4 and chain[-3:-1] == ["cluster", "vq"]
                        and chain[0] in scipy_aliases):
                    raise AssertionError(f"solution delegates to scipy.cluster.vq.{tail}")
                if (len(chain) >= 3 and chain[-2] == "_vq_impl"
                        and (chain[-3] in vq_aliases or chain[-3] in cluster_aliases
                             or chain[0] in scipy_aliases)):
                    raise AssertionError(
                        f"solution delegates to scipy.cluster.vq._vq_impl.{tail}")
        if isinstance(func, ast.Name) and func.id == "getattr":
            for arg in node.args:
                if (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                        and arg.value in ("kmeans2", "_kpp")):
                    raise AssertionError(
                        "solution recovers kmeans2/_kpp via getattr introspection")


def suspicious_references(source):
    """Non-fatal: mentions of the pinned module's private helpers are worth
    a human look even though they don't hard-fail (e.g. reimplementing the
    same algorithm under a similar name is fine; importing it is not, and
    is caught above when unambiguous)."""
    hits = [name for name in
            ("_vq_impl", "_kpp", "_krandinit", "_kpoints", "_valid_init_meth")
            if name in source]
    return hits


# ---------------------------------------------------------------------------
# comparison + generic case runner
# ---------------------------------------------------------------------------

def _compare_kmeans2(actual, expected, label, exact=True):
    ac, al = actual
    ec, el = expected
    ac, al = np.asarray(ac), np.asarray(al)
    ec, el = np.asarray(ec), np.asarray(el)
    assert ac.shape == ec.shape, f"{label}: centroid shape {ac.shape} != {ec.shape}"
    assert ac.dtype == ec.dtype, f"{label}: centroid dtype {ac.dtype} != {ec.dtype}"
    assert al.shape == el.shape, f"{label}: label shape {al.shape} != {el.shape}"
    assert np.issubdtype(al.dtype, np.integer), f"{label}: label dtype {al.dtype} not integer"
    if exact:
        # The k-means++ seeding path is provably bit-reproducible under a
        # running-minimum rewrite (see PROMPT.md), so hold it to bit-exact
        # equality rather than a numeric tolerance.
        np.testing.assert_array_equal(
            ac, ec, err_msg=f"{label}: centroid mismatch (bit-exact required)")
    else:
        np.testing.assert_allclose(
            ac, ec, rtol=1e-7, atol=1e-9, err_msg=f"{label}: centroid mismatch")
    np.testing.assert_array_equal(al, el, err_msg=f"{label}: label mismatch")


def _run_case(sol, orig, data, k, kwargs_base, rng_spec, label,
              exact=True, expect_error=False):
    data0 = np.array(data, copy=True)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if expect_error:
            orig_exc = None
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    orig(data, k, **_fresh_kwargs(kwargs_base, rng_spec))
            except Exception as exc:
                orig_exc = exc
            if orig_exc is None:
                raise AssertionError(f"{label}: expected original to raise, it did not")
            sol_exc = None
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    sol(data, k, **_fresh_kwargs(kwargs_base, rng_spec))
            except Exception as exc:
                sol_exc = exc
            if sol_exc is None:
                raise AssertionError(
                    f"{label}: solution did not raise (expected {type(orig_exc).__name__})")
            # Compare by exception type *name*, not identity: the pinned
            # source defines its own ClusterError class in its exec'd module
            # namespace, so even a byte-identical reimplementation's
            # ClusterError is never `is`-identical to it.
            if type(sol_exc).__name__ != type(orig_exc).__name__:
                raise AssertionError(
                    f"{label}: solution raised {type(sol_exc).__name__}, "
                    f"expected {type(orig_exc).__name__} ({orig_exc})")
        else:
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(data, k, **_fresh_kwargs(kwargs_base, rng_spec))
            with time_limit(PER_CALL_TIMEOUT):
                actual = sol(data, k, **_fresh_kwargs(kwargs_base, rng_spec))
            _compare_kmeans2(actual, expected, label, exact=exact)
    np.testing.assert_array_equal(data, data0, err_msg=f"{label}: input data mutated")


# ---------------------------------------------------------------------------
# phase 1: interface -- cheap, hand-picked smoke checks
# ---------------------------------------------------------------------------

def check_interface(sol, orig, source):
    checks = []

    def add(name, fn):
        try:
            fn()
            checks.append({"name": name, "ok": True})
        except Exception as exc:
            checks.append({"name": name, "ok": False,
                            "error": f"{type(exc).__name__}: {exc}"})

    add("does not delegate to installed target", lambda: check_no_delegation(source))

    def invalid_minit():
        data = _make_data(("gauss", 20, 3, 9001))
        _run_case(sol, orig, data, 4, dict(minit="bogus"), None,
                  "invalid-minit", expect_error=True)
    add("invalid minit raises the same error as the original", invalid_minit)

    def invalid_missing():
        data = _make_data(("gauss", 20, 3, 9002))
        _run_case(sol, orig, data, 4, dict(minit="++", missing="bogus"), ("int", 70),
                  "invalid-missing", expect_error=True)
    add("invalid missing method raises the same error as the original", invalid_missing)

    def k_zero():
        data = _make_data(("gauss", 20, 3, 9003))
        _run_case(sol, orig, data, 0, dict(minit="++"), None,
                  "k-zero", expect_error=True)
    add("k=0 raises the same error as the original", k_zero)

    def k_negative():
        data = _make_data(("gauss", 20, 3, 9004))
        _run_case(sol, orig, data, -2, dict(minit="++"), None,
                  "k-negative", expect_error=True)
    add("negative k raises the same error as the original", k_negative)

    def empty_data():
        data = np.empty((0, 3))
        _run_case(sol, orig, data, 3, dict(minit="++"), None,
                  "empty-data", expect_error=True)
    add("empty input raises the same error as the original", empty_data)

    def rank3_data():
        data = np.random.default_rng(9005).standard_normal((5, 4, 2))
        _run_case(sol, orig, data, 3, dict(minit="++"), None,
                  "rank3-data", expect_error=True)
    add("rank > 2 input raises the same error as the original", rank3_data)

    def iter_zero():
        data = _make_data(("gauss", 20, 3, 9006))
        _run_case(sol, orig, data, 4, dict(minit="++", iter=0), ("int", 66),
                  "iter-zero", expect_error=True)
    add("iter=0 raises the same error as the original", iter_zero)

    def noninteger_k_pp():
        # Real quirk of the pinned source: for minit='++' the ORIGINAL
        # (float) k is forwarded to _kpp's `range(k)`, not the validated
        # integer count, so a non-integer k raises TypeError. A solution
        # that "fixes" this instead of reproducing it fails this check.
        data = _make_data(("gauss", 20, 3, 9007))
        _run_case(sol, orig, data, 3.5, dict(minit="++"), ("int", 67),
                  "noninteger-k-pp", expect_error=True)
    add("non-integer k with minit='++' matches the original's quirky TypeError",
        noninteger_k_pp)

    def matrix_minit():
        data = _make_data(("gauss", 30, 4, 9008))
        init_matrix = np.random.default_rng(9009).standard_normal((6, 4))
        with time_limit(PER_CALL_TIMEOUT):
            expected = orig(data, init_matrix.copy(), minit="matrix")
            actual = sol(data, init_matrix.copy(), minit="matrix")
        _compare_kmeans2(actual, expected, "minit-matrix", exact=False)
    add("minit='matrix' path matches the original", matrix_minit)

    def does_not_mutate():
        data = _make_data(("gauss", 30, 3, 9010))
        data0 = data.copy()
        sol(data, 5, minit="++", rng=99)
        np.testing.assert_array_equal(data, data0)
    add("does not mutate the input data array", does_not_mutate)

    def stream_advancement():
        # The crux of this task: a correct O(k) rewrite must consume the
        # SAME number, order, and kind of random draws as the original, so
        # a shared Generator ends up in the same state afterward. This is
        # sensitive to off-by-one draw counts even if the returned centroids
        # happened to match by coincidence.
        data = _make_data(("gauss", 50, 3, 9011))
        seed = 4242
        g_orig = np.random.default_rng(seed)
        orig(data, 6, minit="++", rng=g_orig)
        tail_orig = g_orig.uniform(size=8)

        g_sol = np.random.default_rng(seed)
        sol(data, 6, minit="++", rng=g_sol)
        tail_sol = g_sol.uniform(size=8)

        np.testing.assert_array_equal(
            tail_orig, tail_sol,
            err_msg="solution consumed a different number/order of rng draws "
                    "than the original (shared Generator diverged)")
    add("advances a shared rng.Generator identically to the original", stream_advancement)

    return checks


# ---------------------------------------------------------------------------
# phase 2: correctness grid
# ---------------------------------------------------------------------------

CASES_FULL = [
    dict(label="pp-basic-int", data=("gauss", 40, 3, 1001), k=5,
         kwargs=dict(minit="++"), rng=("int", 11)),
    dict(label="pp-basic-gen", data=("gauss", 60, 2, 1002), k=8,
         kwargs=dict(minit="++"), rng=("gen", 12)),
    dict(label="pp-1d", data=("gauss1d", 35, None, 1003), k=4,
         kwargs=dict(minit="++"), rng=("int", 13)),
    dict(label="pp-float32", data=("gauss32", 50, 4, 1004), k=6,
         kwargs=dict(minit="++"), rng=("int", 14)),
    dict(label="pp-k-near-N", data=("gauss", 20, 2, 1005), k=18,
         kwargs=dict(minit="++"), rng=("int", 15)),
    dict(label="pp-k-gt-N", data=("gauss", 10, 2, 1006), k=15,
         kwargs=dict(minit="++"), rng=("int", 16)),
    dict(label="pp-blobs-iter1", data=("blobs", 80, 3, 4, 1007), k=6,
         kwargs=dict(minit="++", iter=1), rng=("int", 17)),
    dict(label="pp-blobs-iter25", data=("blobs", 80, 3, 4, 1008), k=6,
         kwargs=dict(minit="++", iter=25), rng=("int", 18)),
    dict(label="pp-check-finite-false", data=("gauss", 45, 3, 1009), k=5,
         kwargs=dict(minit="++", check_finite=False), rng=("int", 19)),
    dict(label="pp-missing-warn-empty", data=("degen3", 60, 2, 1010), k=8,
         kwargs=dict(minit="++", missing="warn"), rng=("int", 20)),
    dict(label="pp-missing-raise", data=("degen3", 60, 2, 1010), k=8,
         kwargs=dict(minit="++", missing="raise"), rng=("int", 20),
         expect_error=True),
    dict(label="pp-large-k", data=("gauss", 300, 6, 1013), k=60,
         kwargs=dict(minit="++"), rng=("int", 23)),
    dict(label="default-minit-random", data=("gauss", 40, 3, 1011), k=5,
         kwargs=dict(), rng=("int", 21), exact=False),
    dict(label="minit-points", data=("gauss", 40, 3, 1012), k=5,
         kwargs=dict(minit="points"), rng=("int", 22), exact=False),
]

CASES_QUICK = [
    dict(label="pp-basic-int", data=("gauss", 40, 3, 1001), k=5,
         kwargs=dict(minit="++"), rng=("int", 11)),
    dict(label="pp-basic-gen", data=("gauss", 60, 2, 1002), k=8,
         kwargs=dict(minit="++"), rng=("gen", 12)),
    dict(label="pp-k-near-N", data=("gauss", 20, 2, 1005), k=18,
         kwargs=dict(minit="++"), rng=("int", 15)),
    dict(label="pp-missing-raise", data=("degen3", 60, 2, 1010), k=8,
         kwargs=dict(minit="++", missing="raise"), rng=("int", 20),
         expect_error=True),
    dict(label="default-minit-random", data=("gauss", 40, 3, 1011), k=5,
         kwargs=dict(), rng=("int", 21), exact=False),
]


def check_correctness(sol, orig, quick=False):
    cases = CASES_QUICK if quick else CASES_FULL
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"case": label}
        try:
            data = _make_data(case["data"])
            _run_case(sol, orig, data, case["k"], case["kwargs"], case["rng"], label,
                       exact=case.get("exact", True),
                       expect_error=case.get("expect_error", False))
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# phase 3: performance -- sweep k (where the O(k^2) lives), plus N and d
# variation. Calibrated so one original call ~= 2-5s (full grid).
# ---------------------------------------------------------------------------

TIMING_CASES_FULL = [
    ("k300", 300, 2000, 8),
    ("k600", 600, 2000, 8),
    ("k1000", 1000, 2000, 8),
    ("mixed-Nd", 1000, 4000, 4),
    ("mixed-d16", 800, 1000, 16),
]
TIMING_CASES_QUICK = [
    ("quick-k60", 60, 500, 8),
    ("quick-k120", 120, 500, 8),
]


def _time_once(fn, data, k, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(data, k, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, data, k, kwargs, target_seconds, repeats):
    probe = _time_once(fn, data, k, kwargs, 1)
    calls = max(1, min(20, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_once(fn, data, k, kwargs, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = TIMING_CASES_QUICK if quick else TIMING_CASES_FULL
    target_seconds = 0.05 if quick else 3.0
    repeats = 2 if quick else 3
    table = []
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        for idx, (label, k, n, d) in enumerate(cases):
            data = np.random.default_rng(30_000 + idx).standard_normal((n, d))
            kwargs = dict(minit="++", rng=40_000 + idx)

            # Warm up both implementations outside the measured region.
            orig(data, k, **kwargs)
            sol(data, k, **kwargs)

            o_calls, (om, osd) = _measure(orig, data, k, kwargs, target_seconds, repeats)
            s_calls, (sm, ssd) = _measure(sol, data, k, kwargs, target_seconds, repeats)
            speedup = om / sm if sm > 0 else None
            table.append({
                "case": label,
                "k": k,
                "n": n,
                "d": d,
                "reps": s_calls,
                "reps_orig": o_calls,
                "t_original_ms_mean": round(om * 1e3, 4),
                "t_original_ms_std": round(osd * 1e3, 4),
                "t_solution_ms_mean": round(sm * 1e3, 4),
                "t_solution_ms_std": round(ssd * 1e3, 4),
                "speedup": round(speedup, 4) if speedup is not None else None,
            })
    return geomean(row["speedup"] for row in table), table


# ---------------------------------------------------------------------------
# main
# ---------------------------------------------------------------------------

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

        refs = suspicious_references(source)
        if refs:
            result["suspicious_references"] = refs
            print(f"  [warn] solution references pinned-module internals: {refs}",
                  flush=True)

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
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] {case['case']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, args.quick)
        result["perf"] = table
        for row in table:
            print(f"  {row['case']:<12} k={row['k']:>5} n={row['n']:>5} d={row['d']:>3}: "
                  f"{row['t_original_ms_mean']:.3f} -> {row['t_solution_ms_mean']:.3f} ms "
                  f"({row['speedup']}x)", flush=True)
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
