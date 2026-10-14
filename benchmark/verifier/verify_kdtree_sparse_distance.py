#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.spatial.KDTree.sparse_distance_matrix."""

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
from refload import load_original_module, load_solution_fn  # noqa: E402

TASK = "kdtree-sparse-distance"
FUNCTION = "sparse_distance_matrix"
PACKAGE = "scipy.spatial"
PER_CALL_TIMEOUT = 90

# Per-entry byte estimate for the returned dict, used only to keep the
# largest scored case under BENCH_SIZE_CAP_BYTES on constrained hosts.
BYTES_PER_DICT_ENTRY = 300
SIZE_CAP_BYTES = int(os.environ.get("BENCH_SIZE_CAP_BYTES", 1_200_000_000))

# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the installed/pinned KDTree.sparse_distance_matrix
#
# Unlike most tasks in this benchmark, the pinned source for the target
# method is a one-line forward to the compiled cKDTree backend -- there is no
# pure-Python algorithm to port. The method's *output_type* argument selects
# between materially different compiled code paths, though, and the task
# under test is specifically the DEFAULT one (`output_type` omitted, or
# 'dok_matrix'/'dok_array'), plus the fully-assembled 'dict' path (which hands
# the whole job to the same method). Any call reproducing one of those is
# delegation and a hard fail, regardless of how it is spelled (bound call,
# unbound call through the class, or getattr recovery). Calling the same
# method with output_type='coo_array'/'coo_matrix'/'ndarray' (a raw,
# unassembled container) is a different code path and is not blocked -- the
# solution still has to build the final dict itself.
# ---------------------------------------------------------------------------

_BLOCKED_OUTPUT_TYPES = {"dok_matrix", "dok_array", "dict"}
_ALLOWED_OUTPUT_TYPES = {"coo_array", "coo_matrix", "ndarray"}


def _literal_str(node):
    if isinstance(node, ast.Constant) and isinstance(node.value, str):
        return node.value
    return None


def check_no_delegation(source):
    """Hard-fail if the solution calls sparse_distance_matrix in a way that
    reproduces the default (or fully-assembled 'dict') output of the target."""
    tree = ast.parse(source)
    vetted_attr_nodes = set()

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        # getattr(obj, 'sparse_distance_matrix') recovery, in any form.
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            arg = node.args[1]
            if _literal_str(arg) == "sparse_distance_matrix":
                raise AssertionError(
                    "solution recovers 'sparse_distance_matrix' via getattr() -- delegation")

        if not (isinstance(node.func, ast.Attribute) and node.func.attr == "sparse_distance_matrix"):
            continue

        vetted_attr_nodes.add(id(node.func))

        # Find the output_type value: keyword first, else the 4th positional
        # arg in a bound call (other, max_distance, p, output_type).
        output_type_node = None
        for kw in node.keywords:
            if kw.arg == "output_type":
                output_type_node = kw.value
                break
        if output_type_node is None and len(node.args) >= 4:
            output_type_node = node.args[3]

        if output_type_node is None:
            raise AssertionError(
                "solution calls sparse_distance_matrix() with the default "
                "output_type -- delegation")

        literal = _literal_str(output_type_node)
        if literal is None:
            raise AssertionError(
                "solution calls sparse_distance_matrix() with a non-literal "
                "output_type -- cannot verify it avoids delegation")
        if literal in _BLOCKED_OUTPUT_TYPES:
            raise AssertionError(
                f"solution calls sparse_distance_matrix(output_type={literal!r}) "
                "-- delegation")
        if literal not in _ALLOWED_OUTPUT_TYPES:
            raise AssertionError(
                f"solution calls sparse_distance_matrix() with unrecognized "
                f"output_type={literal!r}")

    # Any other reference to the attribute (stored in a variable, passed
    # around, etc.) that we didn't already vet above is conservatively
    # treated as an attempted dodge.
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and node.attr == "sparse_distance_matrix":
            if id(node) not in vetted_attr_nodes:
                raise AssertionError(
                    "solution references 'sparse_distance_matrix' outside of "
                    "a directly-vetted call -- delegation")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [n for n in ("sparse_distance_matrix", "dok_matrix", "dok_array") if n in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# reference wiring
# ---------------------------------------------------------------------------

def _make_reference(KDTreeCls):
    """Wrap the pinned KDTree class's target method as a plain function with
    the same signature/return-type contract as the solution's."""

    def _orig_dict(tree1, tree2, max_distance, p=2.0):
        # output_type='dict' is the exact-value ground truth for correctness:
        # same compiled kernel as every other output_type, plain int/float
        # containers, directly comparable to the solution's return value.
        return tree1.sparse_distance_matrix(tree2, max_distance, p=p, output_type="dict")

    def _orig_default(tree1, tree2, max_distance, p=2.0):
        # The exact call the task is timed against: output_type left at its
        # documented default.
        return tree1.sparse_distance_matrix(tree2, max_distance, p=p)

    return _orig_dict, _orig_default


def _build_tree(KDTreeCls, pts):
    return KDTreeCls(np.asarray(pts, dtype=np.float64))


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

def _rand(n, dim, seed):
    return np.random.default_rng(seed).random((n, dim))


def _compare_dicts(actual, expected, label):
    assert isinstance(actual, dict), f"{label}: expected a plain dict, got {type(actual)}"
    ek, ak = set(expected.keys()), set(actual.keys())
    assert ak == ek, (
        f"{label}: key set mismatch (missing {list(ek - ak)[:5]}, "
        f"extra {list(ak - ek)[:5]}, expected {len(ek)} got {len(ak)})"
    )
    for k, ev in expected.items():
        av = actual[k]
        assert math.isclose(float(av), float(ev), rel_tol=1e-9, abs_tol=1e-12), (
            f"{label}: value mismatch at {k}: {av} vs {ev}"
        )


def _build_correctness_cases():
    cases = []

    def add(label, n1, n2, dim, max_distance, p=2.0, seed=0, dup=None):
        cases.append(dict(label=label, n1=n1, n2=n2, dim=dim, max_distance=max_distance,
                           p=p, seed=seed, dup=dup))

    add("empty tree1", 0, 5, 3, 0.3)
    add("empty tree2", 5, 0, 3, 0.3)
    add("both empty", 0, 0, 3, 0.3)
    add("n1=1,n2=1 close", 1, 1, 3, 10.0, seed=1)
    add("n1=1,n2=1 far, max_distance small", 1, 1, 3, 1e-6, seed=1)
    add("n1=2,n2=3 default p", 2, 3, 3, 0.6, seed=2)
    add("n1=2,n2=3 p=1", 2, 3, 3, 0.6, p=1.0, seed=2)
    add("n1=2,n2=3 p=inf", 2, 3, 3, 0.6, p=np.inf, seed=2)
    add("max_distance=0, no duplicates (random continuous data)", 40, 45, 3, 0.0, seed=3)
    add("max_distance=0, cross-tree duplicates, p=2", 30, 35, 3, 0.0, seed=4,
        dup=("cross", 6))
    add("max_distance=0, cross-tree duplicates, p=1", 30, 35, 3, 0.0, p=1.0, seed=4,
        dup=("cross", 6))
    add("max_distance=0, cross-tree duplicates, p=inf", 30, 35, 3, 0.0, p=np.inf, seed=4,
        dup=("cross", 6))
    add("max_distance=0, within-tree duplicate points too", 30, 35, 3, 0.0, seed=5,
        dup=("both", 5))
    add("moderate n, dense (large max_distance), p=2", 150, 180, 3, 0.5, seed=6)
    add("moderate n, dense, p=1", 150, 180, 3, 0.5, p=1.0, seed=6)
    add("moderate n, dense, p=inf", 150, 180, 3, 0.5, p=np.inf, seed=6)
    add("moderate n, sparse (small max_distance)", 300, 250, 3, 0.05, seed=7)
    add("very large max_distance captures all pairs", 20, 25, 3, 100.0, seed=8)
    add("unequal tree sizes, small vs large", 8, 120, 3, 0.4, seed=9)
    add("2-D points", 80, 90, 2, 0.15, seed=10)
    add("5-D points", 60, 70, 5, 0.6, seed=11)
    add("single-point trees, p=inf, coincident", 1, 1, 3, 0.0, p=np.inf, seed=12,
        dup=("cross", 1))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
_QUICK_LABELS = {
    "empty tree1", "n1=1,n2=1 close", "n1=2,n2=3 default p",
    "max_distance=0, no duplicates (random continuous data)",
    "max_distance=0, cross-tree duplicates, p=2",
    "moderate n, dense (large max_distance), p=2",
    "unequal tree sizes, small vs large", "2-D points",
}
CORRECTNESS_CASES_QUICK = [c for c in CORRECTNESS_CASES if c["label"] in _QUICK_LABELS]


def _make_points_for_case(case):
    rng = np.random.default_rng(case["seed"])
    pts1 = rng.random((case["n1"], case["dim"]))
    pts2 = rng.random((case["n2"], case["dim"]))
    dup = case["dup"]
    if dup is not None:
        kind, count = dup
        count = min(count, case["n1"], case["n2"])
        if kind in ("cross", "both") and count > 0:
            # Force exact coincidences between tree1[:count] and tree2[:count].
            pts2[:count] = pts1[:count]
        if kind == "both" and count > 1:
            # Also force a within-tree1 duplicate pair (indices 0 and 1 identical).
            pts1[1] = pts1[0]
            pts2[1] = pts2[0]
    return pts1, pts2


def check_correctness(sol, orig_dict, KDTreeCls, quick=False):
    cases = CORRECTNESS_CASES_QUICK if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            pts1, pts2 = _make_points_for_case(case)
            tree1 = _build_tree(KDTreeCls, pts1)
            tree2 = _build_tree(KDTreeCls, pts2)
            kwargs = dict(max_distance=case["max_distance"], p=case["p"])
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig_dict(tree1, tree2, **kwargs)
                actual = sol(tree1, tree2, **kwargs)
            _compare_dicts(actual, expected, label)
            entry["ok"] = True
            entry["nnz"] = len(expected)
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# interface / canary checks
# ---------------------------------------------------------------------------

def check_interface(sol, orig_dict, KDTreeCls, source):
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
        rng = np.random.default_rng(101)
        t1 = _build_tree(KDTreeCls, rng.random((30, 3)))
        t2 = _build_tree(KDTreeCls, rng.random((35, 3)))
        exp = orig_dict(t1, t2, max_distance=0.4)
        act = sol(t1, t2, max_distance=0.4)
        _compare_dicts(act, exp, "default p=2 call")
    add("matches on a default (p=2) call", default_call)

    def returns_plain_dict():
        rng = np.random.default_rng(102)
        t1 = _build_tree(KDTreeCls, rng.random((10, 3)))
        t2 = _build_tree(KDTreeCls, rng.random((12, 3)))
        act = sol(t1, t2, max_distance=0.5)
        assert type(act) is dict, f"expected exactly `dict`, got {type(act)}"
    add("returns a plain `dict`", returns_plain_dict)

    def p1_call():
        rng = np.random.default_rng(103)
        t1 = _build_tree(KDTreeCls, rng.random((25, 3)))
        t2 = _build_tree(KDTreeCls, rng.random((28, 3)))
        exp = orig_dict(t1, t2, max_distance=0.5, p=1.0)
        act = sol(t1, t2, max_distance=0.5, p=1.0)
        _compare_dicts(act, exp, "p=1 call")
    add("matches on a p=1 call", p1_call)

    def pinf_call():
        rng = np.random.default_rng(104)
        t1 = _build_tree(KDTreeCls, rng.random((25, 3)))
        t2 = _build_tree(KDTreeCls, rng.random((28, 3)))
        exp = orig_dict(t1, t2, max_distance=0.5, p=np.inf)
        act = sol(t1, t2, max_distance=0.5, p=np.inf)
        _compare_dicts(act, exp, "p=inf call")
    add("matches on a p=inf call", pinf_call)

    def zero_distance_duplicates():
        rng = np.random.default_rng(105)
        pts1 = rng.random((20, 3))
        pts2 = rng.random((22, 3))
        pts2[:4] = pts1[:4]
        t1 = _build_tree(KDTreeCls, pts1)
        t2 = _build_tree(KDTreeCls, pts2)
        exp = orig_dict(t1, t2, max_distance=0.0)
        act = sol(t1, t2, max_distance=0.0)
        _compare_dicts(act, exp, "max_distance=0 with coincident duplicates")
    add("matches max_distance=0 with coincident duplicate points", zero_distance_duplicates)

    def empty_tree():
        rng = np.random.default_rng(106)
        t1 = _build_tree(KDTreeCls, np.zeros((0, 3)))
        t2 = _build_tree(KDTreeCls, rng.random((5, 3)))
        exp = orig_dict(t1, t2, max_distance=1.0)
        act = sol(t1, t2, max_distance=1.0)
        _compare_dicts(act, exp, "empty tree1")
    add("matches with an empty tree", empty_tree)

    return checks


# ---------------------------------------------------------------------------
# performance grid
#
# Mechanism recap for the record (see PROMPT.md for what the solution is
# told): the DEFAULT call, `tree1.sparse_distance_matrix(tree2, max_distance,
# p=p)`, is materially slower than the same computation obtained through the
# method's other output_type branches -- consistently, across scales.
#
# Grid: a fixed, physically-meaningful interaction radius (max_distance=0.08
# in a unit cube) held constant while the point count grows. This mirrors a
# real usage pattern (a fixed neighbor-interaction cutoff -- e.g. a physical
# search radius in a particle simulation or spatial-statistics pair count --
# applied to denser and denser samples of the same domain, rather than a
# cutoff tuned per dataset size). Average neighbor count per point grows
# naturally with n under this fixed radius (measured: ~29 nbrs/point at
# n=15000 up to ~59 nbrs/point at n=32000 on this host), which is exactly the
# axis the measured speedup tracks.
#
# Guard (unscored): max_distance=0 on purely random continuous data (no
# coincident points), where the result set is empty at any practical n --
# measured ~1.0x, i.e. no headroom, since there is nothing to assemble either
# way. This is the natural "few/no pairs" case for this function specifically
# (unlike the scored cases, there is no dict-construction cost to shrink).
# ---------------------------------------------------------------------------

DIM = 3
TIMING_CASES = [
    dict(label="n=15000 (fixed r=0.08)", n=15_000, max_distance=0.08, scored=True),
    dict(label="n=20000 (fixed r=0.08)", n=20_000, max_distance=0.08, scored=True),
    dict(label="n=25000 (fixed r=0.08)", n=25_000, max_distance=0.08, scored=True),
    dict(label="n=32000 (fixed r=0.08)", n=32_000, max_distance=0.08, scored=True),
    dict(label="empty-result guard (n=1500000, max_distance=0)", n=1_500_000,
         max_distance=0.0, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n=3000 (fixed r=0.08)", n=3_000, max_distance=0.08, scored=True),
    dict(label="empty-result guard (n=300000, max_distance=0)", n=300_000,
         max_distance=0.0, scored=False),
]


def _build_timing_trees(KDTreeCls, case, seed):
    rng = np.random.default_rng(seed)
    pts1 = rng.random((case["n"], DIM))
    pts2 = rng.random((case["n"], DIM))
    return _build_tree(KDTreeCls, pts1), _build_tree(KDTreeCls, pts2)


def _time_call(fn, tree1, tree2, max_distance, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(tree1, tree2, max_distance)
        return (time.perf_counter() - t0) / calls


def _measure(fn, tree1, tree2, max_distance, target_seconds, repeats):
    probe = _time_call(fn, tree1, tree2, max_distance, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, tree1, tree2, max_distance, calls))
    return calls, _mean_std(samples)


def bench(sol, orig_default, KDTreeCls, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for index, case in enumerate(cases):
        tree1, tree2 = _build_timing_trees(KDTreeCls, case, seed=900_000 + index)

        # Cheap probe to estimate output size and respect BENCH_SIZE_CAP_BYTES
        # on constrained hosts before committing to the full measurement.
        probe_nnz = len(orig_default(tree1, tree2, case["max_distance"]))
        est_bytes = probe_nnz * BYTES_PER_DICT_ENTRY
        if est_bytes > SIZE_CAP_BYTES:
            table.append({
                "label": case["label"], "scored": False, "skipped": True,
                "reason": f"estimated {est_bytes} bytes > BENCH_SIZE_CAP_BYTES",
            })
            continue

        # Warm up both paths (per-host JIT/frequency-ramp warm-up; the
        # machine may be under concurrent load).
        orig_default(tree1, tree2, case["max_distance"])
        sol(tree1, tree2, case["max_distance"])

        o_calls, (om, osd) = _measure(orig_default, tree1, tree2, case["max_distance"],
                                       target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, tree1, tree2, case["max_distance"],
                                       target_seconds, repeats)
        speedup = (om / sm) if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n": case["n"],
            "max_distance": case["max_distance"],
            "nnz": probe_nnz,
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

        mod = load_original_module(args.original, PACKAGE)
        KDTreeCls = getattr(mod, "KDTree", None)
        if KDTreeCls is None or not callable(KDTreeCls):
            raise AttributeError(f"pinned module {args.original} has no `KDTree` class")
        orig_dict, orig_default = _make_reference(KDTreeCls)
        sol = load_solution_fn(args.solution, FUNCTION)

        print("== phase 1: interface ==", flush=True)
        result["interface"] = check_interface(sol, orig_dict, KDTreeCls, source)
        for check in result["interface"]:
            print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}"
                  + (f" -- {check['error']}" if not check["ok"] else ""), flush=True)

        print("== phase 2: correctness ==", flush=True)
        corr_ok, correctness = check_correctness(sol, orig_dict, KDTreeCls, args.quick)
        result["correctness"] = correctness
        for case in correctness:
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] {case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig_default, KDTreeCls, args.quick)
        result["perf"] = table
        for row in table:
            if row.get("skipped"):
                print(f"  {row['label']:<42} SKIPPED -- {row['reason']}", flush=True)
                continue
            tag = "" if row["scored"] else " (unscored, regression guard)"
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
