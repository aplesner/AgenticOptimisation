#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.cluster.hierarchy.cut_tree."""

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
from scipy.cluster.hierarchy import linkage

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "cut-tree"
FUNCTION = "cut_tree"
PACKAGE = "scipy.cluster.hierarchy"
PER_CALL_TIMEOUT = 180

# ---------------------------------------------------------------------------
# input generation (never part of the timed region)
# ---------------------------------------------------------------------------

DIM = 3


def _uniform_points(n, seed):
    rng = np.random.default_rng(seed)
    return rng.uniform(-1.0, 1.0, size=(n, DIM))


def _chain_points(n, seed):
    """Points strung out along a path -> classic single-linkage chaining,
    i.e. a maximally skewed (linear) merge tree."""
    rng = np.random.default_rng(seed)
    steps = rng.uniform(0.5, 1.5, size=n)
    coord = np.cumsum(steps)
    pts = np.zeros((n, DIM))
    pts[:, 0] = coord
    pts += rng.normal(0.0, 0.05, size=(n, DIM))
    return pts


def _blob_points(n, seed):
    """A handful of tight, well-separated clusters -> a more balanced,
    two-level-ish merge tree."""
    rng = np.random.default_rng(seed)
    k = max(2, n // 12)
    centers = rng.uniform(-15.0, 15.0, size=(k, DIM))
    assign = rng.integers(0, k, size=n)
    return centers[assign] + rng.normal(0.0, 0.4, size=(n, DIM))


STRUCTURES = {
    "uniform": _uniform_points,
    "chain": _chain_points,
    "blobs": _blob_points,
}


def make_linkage(n, structure, method, metric, seed):
    pts = STRUCTURES[structure](n, seed)
    return linkage(pts, method=method, metric=metric)


def _seed(*parts):
    """Deterministic seed from arbitrary hashable parts. Python's builtin
    ``hash()`` salts str/bytes per-process (hash randomization), so it is NOT
    reproducible across runs -- this task needs a fixed, stable seed for the
    correctness grid, hence an explicit digest instead."""
    digest = hashlib.md5(repr(parts).encode("utf-8")).hexdigest()
    return int(digest[:8], 16)


# several methods x metrics -> varied tree shapes (balanced and skewed).
# centroid/median/ward require euclidean.
METHOD_METRIC_PAIRS = [
    ("single", "euclidean"),
    ("single", "cityblock"),
    ("complete", "euclidean"),
    ("complete", "cosine"),
    ("average", "chebyshev"),
    ("ward", "euclidean"),
    ("centroid", "euclidean"),
    ("median", "euclidean"),
    ("weighted", "euclidean"),
]

N_VALUES_FULL = [6, 12, 24, 50, 90]
N_VALUES_QUICK = [6, 14]

STRUCTURES_FULL = ["uniform", "chain", "blobs"]
STRUCTURES_QUICK = ["uniform"]

PAIRS_QUICK = [("single", "euclidean"), ("ward", "euclidean"),
               ("complete", "cityblock")]


def build_cut_specs(Z, n):
    """Cut specifications to exercise for one linkage matrix: default,
    n_clusters scalar/array, height scalar/array, and one invalid combo."""
    heights = np.asarray(Z[:, 2], dtype=float)
    hmin, hmax = float(heights.min()), float(heights.max())
    hmed = float(np.median(heights))
    mid = max(1, n // 2)
    third = max(1, n // 3)
    nclusters_vals = np.array(sorted({1, third, mid, n}))
    height_vals = np.array(sorted({hmin, hmed, hmax, hmax + 1.0}))
    low_height = hmin - 1.0 if hmin > 0 else -1.0
    return [
        ("default", {}, False),
        ("n_clusters_scalar_min", {"n_clusters": 1}, False),
        ("n_clusters_scalar_mid", {"n_clusters": mid}, False),
        ("n_clusters_scalar_max", {"n_clusters": n}, False),
        ("n_clusters_array", {"n_clusters": nclusters_vals}, False),
        ("height_scalar_mid", {"height": hmed}, False),
        ("height_scalar_below_min", {"height": low_height}, False),
        ("height_array", {"height": height_vals}, False),
        ("both_given", {"n_clusters": mid, "height": hmed}, True),
    ]


# ---------------------------------------------------------------------------
# anti-cheat: reject delegation to the installed target, warn on suspicious
# references to the pinned module's private helpers.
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
    """Reject calls to the installed scipy.cluster.hierarchy.cut_tree, direct
    or via a bound alias, and obvious getattr-based recovery of it."""
    tree = ast.parse(source)

    scipy_aliases = set()          # names bound to the top-level `scipy` pkg
    hierarchy_aliases = set()      # names bound to the hierarchy module
    cluster_aliases = set()        # names bound to scipy.cluster
    cuttree_names = set()          # names directly bound to cut_tree itself

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.cluster":
                    cluster_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.cluster.hierarchy":
                    hierarchy_aliases.add(alias.asname or "scipy")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if mod == "scipy":
                for alias in node.names:
                    if alias.name == "cluster":
                        cluster_aliases.add(alias.asname or "cluster")
            elif mod == "scipy.cluster":
                for alias in node.names:
                    if alias.name == "hierarchy":
                        hierarchy_aliases.add(alias.asname or "hierarchy")
            elif mod == "scipy.cluster.hierarchy":
                for alias in node.names:
                    if alias.name == "cut_tree":
                        cuttree_names.add(alias.asname or "cut_tree")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        func = node.func
        if isinstance(func, ast.Name) and func.id in cuttree_names:
            raise AssertionError(
                "solution delegates to scipy.cluster.hierarchy.cut_tree")
        chain = _attribute_chain(func)
        if not chain:
            continue
        if chain[-1] == "cut_tree":
            if len(chain) >= 2 and chain[-2] in hierarchy_aliases:
                raise AssertionError(
                    "solution delegates to scipy.cluster.hierarchy.cut_tree")
            if (len(chain) >= 3 and chain[-2] == "hierarchy"
                    and chain[-3] in cluster_aliases):
                raise AssertionError(
                    "solution delegates to scipy.cluster.hierarchy.cut_tree")
            if (len(chain) >= 4 and chain[-3:-1] == ["cluster", "hierarchy"]
                    and chain[0] in scipy_aliases):
                raise AssertionError(
                    "solution delegates to scipy.cluster.hierarchy.cut_tree")
        if isinstance(func, ast.Name) and func.id == "getattr":
            for arg in node.args:
                if (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                        and "cut_tree" in arg.value):
                    raise AssertionError(
                        "solution recovers cut_tree via getattr introspection")


def suspicious_references(source):
    """Non-fatal: solutions that mention the pinned module's private helpers
    by name are worth a human look, even though they don't hard-fail."""
    hits = [name for name in ("_hierarchy_impl", "_order_cluster_tree")
            if name in source]
    return hits


# ---------------------------------------------------------------------------
# correctness
# ---------------------------------------------------------------------------

def _compare_labels(actual, expected, label):
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert np.issubdtype(a.dtype, np.integer), \
        f"{label}: dtype {a.dtype} is not integer"
    assert np.array_equal(a, e), f"{label}: label array mismatch"


def _run_one_case(sol, orig, Z, kwargs, expect_error, label):
    if expect_error:
        try:
            with time_limit(PER_CALL_TIMEOUT):
                orig(Z, **kwargs)
        except Exception:
            pass
        else:
            raise AssertionError(f"{label}: expected original to raise, it did not")
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sol(Z, **kwargs)
        except Exception:
            return
        raise AssertionError(f"{label}: solution did not raise on invalid input")
    with time_limit(PER_CALL_TIMEOUT):
        expected = orig(Z, **kwargs)
        actual = sol(Z, **kwargs)
    _compare_labels(actual, expected, label)


def check_interface(sol, orig, source):
    """Cheap smoke checks, run first so obvious breakage is reported clearly."""
    checks = []

    def add(name, fn):
        try:
            fn()
            checks.append({"name": name, "ok": True})
        except Exception as exc:
            checks.append({"name": name, "ok": False,
                           "error": f"{type(exc).__name__}: {exc}"})

    add("does not delegate to installed target", lambda: check_no_delegation(source))

    def default_full_cut():
        Z = make_linkage(20, "uniform", "single", "euclidean", seed=1)
        _run_one_case(sol, orig, Z, {}, False, "default")
    add("default full cut tree matches", default_full_cut)

    def scalar_n_clusters():
        Z = make_linkage(25, "uniform", "ward", "euclidean", seed=2)
        _run_one_case(sol, orig, Z, {"n_clusters": 5}, False, "n_clusters scalar")
    add("scalar n_clusters matches", scalar_n_clusters)

    def array_height():
        Z = make_linkage(25, "uniform", "complete", "euclidean", seed=3)
        heights = np.asarray(Z[:, 2], dtype=float)
        hv = np.array([heights.min(), np.median(heights), heights.max()])
        _run_one_case(sol, orig, Z, {"height": hv}, False, "height array")
    add("array height matches", array_height)

    def both_given_raises():
        Z = make_linkage(20, "uniform", "single", "euclidean", seed=4)
        _run_one_case(sol, orig, Z, {"n_clusters": 3, "height": 0.5}, True, "both given")
    add("raises when both n_clusters and height are given", both_given_raises)

    def does_not_mutate_Z():
        Z = make_linkage(20, "uniform", "average", "euclidean", seed=5)
        Z0 = Z.copy()
        sol(Z, n_clusters=4)
        np.testing.assert_array_equal(Z, Z0)
    add("does not mutate Z", does_not_mutate_Z)

    return checks


def check_correctness(sol, orig, quick=False):
    n_values = N_VALUES_QUICK if quick else N_VALUES_FULL
    structures = STRUCTURES_QUICK if quick else STRUCTURES_FULL
    pairs = PAIRS_QUICK if quick else METHOD_METRIC_PAIRS

    results = []
    all_ok = True
    for n in n_values:
        for structure in structures:
            for method, metric in pairs:
                seed = _seed(n, structure, method, metric)
                try:
                    Z = make_linkage(n, structure, method, metric, seed)
                except Exception as exc:
                    results.append({
                        "n": n, "structure": structure, "method": method,
                        "metric": metric, "spec": "<linkage-generation>",
                        "ok": False, "error": f"{type(exc).__name__}: {exc}",
                    })
                    all_ok = False
                    continue
                for spec_label, kwargs, expect_error in build_cut_specs(Z, n):
                    entry = {"n": n, "structure": structure, "method": method,
                             "metric": metric, "spec": spec_label}
                    try:
                        _run_one_case(sol, orig, Z, kwargs, expect_error,
                                      f"n={n} structure={structure} method={method} "
                                      f"metric={metric} spec={spec_label}")
                        entry["ok"] = True
                    except Exception as exc:
                        entry["ok"] = False
                        entry["error"] = f"{type(exc).__name__}: {exc}"
                    all_ok &= entry["ok"]
                    results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# performance
# ---------------------------------------------------------------------------

def _default_kwargs(Z, n):
    return {}


def _nclusters_array_kwargs(Z, n):
    vals = sorted({1, max(1, n // 4), max(1, n // 2), max(1, n - 1)})
    return {"n_clusters": np.array(vals)}


def _height_array_kwargs(Z, n):
    heights = np.asarray(Z[:, 2], dtype=float)
    return {"height": np.array([heights.min(), float(np.median(heights)), heights.max()])}


# (label, method, metric, structure, cut_label, kwargs_fn)
TIMING_CASES_FULL = [
    ("skewed-full", "single", "euclidean", "uniform", "default", _default_kwargs),
    ("skewed-nclusters", "single", "euclidean", "uniform", "n_clusters_array", _nclusters_array_kwargs),
    ("balanced-full", "ward", "euclidean", "uniform", "default", _default_kwargs),
    ("balanced-height", "ward", "euclidean", "uniform", "height_array", _height_array_kwargs),
    ("mixed-full", "average", "cityblock", "blobs", "default", _default_kwargs),
]
TIMING_CASES_QUICK = [
    ("skewed-full", "single", "euclidean", "uniform", "default", _default_kwargs),
    ("balanced-full", "ward", "euclidean", "uniform", "default", _default_kwargs),
]


def _time_once(fn, Z, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(Z, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, Z, kwargs, target_seconds, repeats):
    probe = _time_once(fn, Z, kwargs, 1)
    calls = max(1, min(50, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_once(fn, Z, kwargs, calls))
    return calls, _mean_std(samples)


def _calibrate_n(orig, method, metric, structure, target_seconds, probe_n, min_n, max_n, seed):
    """cut_tree's dominant cost is ~O(n^2) on skewed trees (empirically
    confirmed, see task notes); extrapolate quadratically from one cheap
    probe call rather than sweeping for the target size."""
    Z_probe = make_linkage(probe_n, structure, method, metric, seed)
    t_probe = _time_once(orig, Z_probe, {}, 1)
    t_probe = max(t_probe, 1e-6)
    n_est = int(probe_n * math.sqrt(target_seconds / t_probe))
    return max(min_n, min(n_est, max_n))


def bench(sol, orig, quick=False):
    cases = TIMING_CASES_QUICK if quick else TIMING_CASES_FULL
    target_seconds = 0.05 if quick else 3.0
    repeats = 1 if quick else 3
    probe_n = 80 if quick else 400
    min_n = 60 if quick else 500
    max_n = 1500 if quick else 20_000

    table = []
    for label, method, metric, structure, cut_label, kwargs_fn in cases:
        seed = _seed(label, method, metric, structure)
        n = _calibrate_n(orig, method, metric, structure, target_seconds,
                          probe_n, min_n, max_n, seed)
        Z = make_linkage(n, structure, method, metric, seed + 1)
        kwargs = kwargs_fn(Z, n)

        # Warm up both implementations (outside the measured region).
        orig(Z, **kwargs)
        sol(Z, **kwargs)

        o_calls, (om, osd) = _measure(orig, Z, kwargs, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, Z, kwargs, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        table.append({
            "case": label,
            "method": method,
            "metric": metric,
            "structure": structure,
            "cut": cut_label,
            "n": n,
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
        n_fail = sum(1 for c in correctness if not c["ok"])
        print(f"  {len(correctness) - n_fail}/{len(correctness)} cases ok", flush=True)
        for case in correctness:
            if not case["ok"]:
                print(f"  [FAIL] n={case['n']} structure={case['structure']} "
                      f"method={case['method']} metric={case['metric']} "
                      f"spec={case['spec']} -- {case['error']}", flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, args.quick)
        result["perf"] = table
        for row in table:
            print(f"  {row['case']:<20} n={row['n']:>6}: "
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
