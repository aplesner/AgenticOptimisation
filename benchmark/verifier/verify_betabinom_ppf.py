#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.betabinom.ppf."""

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

TASK = "betabinom-ppf"
FUNCTION = "ppf"
PACKAGE = "scipy.stats"
PER_CALL_TIMEOUT = 90

# `betabinom` defines no `_ppf`/`_cdf` override: `ppf` is the generic
# rv_discrete inverse -- np.vectorize(_drv2_ppfsingle) doing one independent
# basic-bisection search per element of q, and each bisection step calls
# `_cdf_single`, which resums `_logpmf` from scratch over [0, candidate] --
# see PROMPT.md. The distinguishing trap here (unlike norminvgauss-ppf, its
# continuous sibling) is that the "obvious" fix -- batch the *bisection loop*
# across q while still resumming per step -- is a measured REGRESSION
# (0.73-0.84x), not merely a small win; the correct/real win precomputes the
# pmf over the whole support ONCE via one vectorized array call, takes its
# cumsum, and answers every query with `np.searchsorted`. Because ppf values
# are exact integers (as float64), correctness here is checked with EXACT
# equality, never `allclose` -- see `_compare` below.
ANTICHEAT_NEEDLES = (
    "scipy.stats.betabinom",
    "_discrete_distns",
    "betabinom.ppf",
    "betabinom.cdf",
    "betabinom.pmf",
)

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned betabinom distribution
# object (its ppf/cdf/pmf/logpmf/sf/isf, or constructing a fresh instance of
# betabinom_gen) rather than computing its own answer.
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
    """Hard-fail if the solution reaches the installed/pinned betabinom
    distribution object (its ppf/cdf/pmf/logpmf/sf/isf, or a fresh instance
    of betabinom_gen) rather than computing its own answer."""
    tree = ast.parse(source)
    direct_names = set()      # names bound straight to betabinom/betabinom_gen
    stats_aliases = set()     # names bound to the scipy.stats module
    scipy_aliases = set()     # names bound to the scipy top-level package
    distns_aliases = set()    # names bound to scipy.stats._discrete_distns

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = (alias.asname or alias.name.split(".")[0])
                if alias.name == "scipy" or (alias.name.startswith("scipy.") and not alias.asname):
                    scipy_aliases.add(bound)
                if alias.asname and alias.name == "scipy.stats":
                    stats_aliases.add(alias.asname)
                if alias.asname and alias.name == "scipy.stats._discrete_distns":
                    distns_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.stats":
                for alias in node.names:
                    if alias.name in ("betabinom", "betabinom_gen"):
                        direct_names.add(alias.asname or alias.name)
            elif node.module == "scipy.stats._discrete_distns":
                for alias in node.names:
                    if alias.name in ("betabinom", "betabinom_gen"):
                        direct_names.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "stats":
                        stats_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        if chain[0] in direct_names:
            raise AssertionError("solution delegates to scipy.stats.betabinom")
        if len(chain) >= 2 and chain[0] in stats_aliases and chain[1] == "betabinom":
            raise AssertionError("solution delegates to scipy.stats.betabinom")
        if len(chain) >= 3 and chain[0] in scipy_aliases and chain[1] == "stats" and chain[2] == "betabinom":
            raise AssertionError("solution delegates to scipy.stats.betabinom")
        if len(chain) >= 2 and chain[0] in distns_aliases and chain[1] == "betabinom":
            raise AssertionError("solution delegates to scipy.stats.betabinom")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


def _compare(sol_val, orig_val, label, results, all_ok_ref):
    """Exact comparison (never allclose): ppf of a discrete distribution is
    integral, stored as float64. nan/inf placement must match exactly; finite
    values must match with ==, not within a tolerance."""
    so = np.asarray(sol_val, dtype=np.float64)
    oo = np.asarray(orig_val, dtype=np.float64)
    entry = {"label": label}
    try:
        assert so.shape == oo.shape, f"shape {so.shape} vs {oo.shape}"
        nan_ok = np.array_equal(np.isnan(so), np.isnan(oo))
        inf_ok = np.array_equal(np.isposinf(so), np.isposinf(oo)) and \
            np.array_equal(np.isneginf(so), np.isneginf(oo))
        assert nan_ok, f"{label}: nan mask mismatch sol={so} orig={oo}"
        assert inf_ok, f"{label}: inf mask mismatch sol={so} orig={oo}"
        finite_mask = np.isfinite(oo)
        if finite_mask.any():
            exact_ok = np.array_equal(so[finite_mask], oo[finite_mask])
            assert exact_ok, (f"{label}: exact-integer mismatch "
                               f"sol={so[finite_mask]} orig={oo[finite_mask]}")
        entry["ok"] = True
    except Exception as exc:
        entry["ok"] = False
        entry["error"] = f"{type(exc).__name__}: {exc}"
    results.append(entry)
    all_ok_ref[0] &= entry["ok"]


# ---------------------------------------------------------------------------
# correctness grid: (n, a, b) fixed per case, q an array spanning [0, 1]
# including the exact 0/1 boundary. n stays modest here (this grid is about
# exact-value correctness, not timing) but spans small to moderate supports.
# ---------------------------------------------------------------------------
_CORR_SHAPES = [
    (5, 2.0, 3.0), (5, 0.3, 0.3), (10, 1.0, 1.0), (20, 0.5, 4.0),
    (20, 4.0, 0.5), (50, 2.5, 2.5), (100, 1.2, 6.0), (0, 1.0, 1.0),
    (1, 2.0, 2.0), (500, 3.0, 1.5), (2000, 0.8, 0.8),
]
_CORR_Q = np.array([0.0, 0.001, 0.05, 0.15, 0.3, 0.45, 0.5, 0.6, 0.75, 0.9, 0.97, 0.999, 1.0])

CORRECTNESS_CASES = []
for _n, _a, _b in _CORR_SHAPES:
    CORRECTNESS_CASES.append(
        {"kind": "grid", "n": _n, "a": _a, "b": _b, "q": _CORR_Q.tolist(),
         "label": f"n={_n} a={_a} b={_b} q-grid"})
QUICK_CORRECTNESS_N = 6

# Edge / invalid-input cases, each (q, n, a, b, label); compared elementwise
# via _compare (arrays of length 1).
EDGE_CASES = [
    (0.5, -1, 2.0, 3.0, "n<0 -> nan"),
    (0.5, 5.5, 2.0, 3.0, "non-integral n -> nan"),
    (0.5, 5, -1.0, 3.0, "a<=0 -> nan"),
    (0.5, 5, 2.0, 0.0, "b<=0 -> nan"),
    (-0.1, 5, 2.0, 3.0, "q<0 -> nan"),
    (1.1, 5, 2.0, 3.0, "q>1 -> nan"),
    (np.nan, 5, 2.0, 3.0, "q=nan -> nan"),
    (0.0, 5, 2.0, 3.0, "q=0 -> n_support - 1 == -1"),
    (1.0, 5, 2.0, 3.0, "q=1 -> n_support (n)"),
    (0.0, 0, 1.0, 1.0, "n=0, q=0 -> -1"),
    (1.0, 0, 1.0, 1.0, "n=0, q=1 -> 0"),
]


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

    def dtype_float64():
        out = np.asarray(sol(np.array([0.2, 0.5]), 20, 2.0, 3.0))
        assert out.dtype == np.float64, f"dtype {out.dtype}, want float64"
    add("float64 dtype even though values are integral", dtype_float64)

    def broadcast_q_array():
        q = np.array([0.2, 0.5, 0.8])
        out = np.asarray(sol(q, 20, 2.0, 3.0))
        assert out.shape == (3,), f"array q -> shape {out.shape}, want (3,)"
    add("array q, scalar n/a/b -> shape (m,)", broadcast_q_array)

    def broadcast_scalar_all():
        out = np.asarray(sol(0.5, 20, 2.0, 3.0))
        assert out.shape == (), f"all-scalar -> shape {out.shape}, want ()"
    add("all-scalar args -> scalar-shaped () output", broadcast_scalar_all)

    def broadcast_n_array():
        n_arr = np.array([5, 20, 100])
        out = np.asarray(sol(0.5, n_arr, 2.0, 3.0))
        assert out.shape == (3,), f"array n -> shape {out.shape}, want (3,)"
        expected = np.asarray(orig(0.5, n_arr, 2.0, 3.0), dtype=np.float64)
        assert np.array_equal(out.astype(np.float64), expected), \
            f"array-n broadcast values mismatch: {out} vs {expected}"
    add("array n (varying support), scalar q/a/b broadcasts and matches", broadcast_n_array)

    def broadcast_ab_array():
        a_arr = np.array([1.0, 2.0, 4.0])
        b_arr = np.array([4.0, 2.0, 1.0])
        out = np.asarray(sol(0.5, 20, a_arr, b_arr))
        expected = np.asarray(orig(0.5, 20, a_arr, b_arr), dtype=np.float64)
        assert np.array_equal(out.astype(np.float64), expected), \
            f"array-a/b broadcast values mismatch: {out} vs {expected}"
    add("array a/b (varying shape), scalar q/n broadcasts and matches", broadcast_ab_array)

    def full_broadcast_grid():
        q = np.array([0.2, 0.5, 0.8])[:, None]      # (3, 1)
        n_arr = np.array([10, 50])[None, :]          # (1, 2)
        out = np.asarray(sol(q, n_arr, 2.0, 3.0))
        assert out.shape == (3, 2), f"2-D broadcast -> shape {out.shape}, want (3, 2)"
        expected = np.asarray(orig(q, n_arr, 2.0, 3.0), dtype=np.float64)
        assert np.array_equal(out.astype(np.float64), expected), \
            f"2-D broadcast values mismatch:\n{out}\nvs\n{expected}"
    add("full 2-D broadcast of q against n matches", full_broadcast_grid)

    def matches_docstring_example():
        q = np.array([0.1, 0.5, 0.9])
        so = np.asarray(sol(q, 20, 2.0, 3.0), dtype=np.float64)
        oo = np.asarray(orig(q, 20, 2.0, 3.0), dtype=np.float64)
        assert np.array_equal(so, oo), f"{so} vs {oo}"
    add("matches pinned ppf on n=20, a=2.0, b=3.0", matches_docstring_example)

    return checks


def check_correctness(sol, orig, quick=False):
    results = []
    all_ok = [True]

    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    for case in cases:
        q = np.asarray(case["q"], dtype=float)
        n, a, b = case["n"], case["a"], case["b"]
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sv = sol(q, n, a, b)
            with time_limit(PER_CALL_TIMEOUT):
                ov = orig(q, n, a, b)
            _compare(sv, ov, case["label"], results, all_ok)
        except Exception as exc:
            results.append({"label": case["label"], "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            all_ok[0] = False

    edge_cases = EDGE_CASES if not quick else EDGE_CASES[:6]
    for q, n, a, b, label in edge_cases:
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sv = sol(q, n, a, b)
            with time_limit(PER_CALL_TIMEOUT):
                ov = orig(q, n, a, b)
            _compare(sv, ov, label, results, all_ok)
        except Exception as exc:
            results.append({"label": label, "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            all_ok[0] = False

    return all_ok[0], results


# ---------------------------------------------------------------------------
# performance grid: fixed (n, a, b) per case, m=300 query points spanning
# [0.02, 0.98] -- the realistic "quantile band for a beta-binomial model with
# n trials" usage pattern (norminvgauss-ppf's continuous sibling uses the
# same m-fixed-shape-params framing; here the scaling axis that actually
# separates implementations is n, the support size, not m -- see PROMPT.md
# for why: the mechanism is a single O(n) pmf pass amortized over the m
# queries, so the win grows with n). n grid calibrated on an idle host so
# scipy's own ppf(q_array) call lands roughly in the 0.3-2s range; (a, b)
# vary per case for realism, not tuned for effect (weight computation is
# insensitive to their values).
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="n=5000",  n=5000,  a=2.0, b=5.0, m=300, scored=True),
    dict(label="n=9000",  n=9000,  a=1.5, b=3.0, m=300, scored=True),
    dict(label="n=15000", n=15000, a=3.0, b=2.0, m=300, scored=True),
    dict(label="n=22000", n=22000, a=0.8, b=1.2, m=300, scored=True),
    dict(label="n=26000", n=26000, a=5.0, b=5.0, m=300, scored=True),
    # Guard: a single-point lookup at a moderate n (the realistic "value at
    # one quantile" case). Catches a solution that special-cases large
    # batches and does something slow/broken for m=1.
    dict(label="single-query-guard (n=12000, m=1)", n=12000, a=2.0, b=2.0, m=1, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n=3000", n=3000, a=2.0, b=5.0, m=40, scored=True),
    dict(label="single-query-guard-quick (n=2000, m=1)", n=2000, a=2.0, b=2.0, m=1, scored=False),
]


def _timed_call(fn, q, n, a, b):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        fn(q, n, a, b)
        return time.perf_counter() - t0


def _measure(fn, q, n, a, b, repeats):
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_timed_call(fn, q, n, a, b))
    return _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        n, a, b, m, scored = case["n"], case["a"], case["b"], case["m"], case["scored"]
        q = np.array([0.5]) if m == 1 else np.linspace(0.02, 0.98, m)

        orig(q, n, a, b)   # warm-up
        sol(q, n, a, b)

        om, osd = _measure(orig, q, n, a, b, repeats)
        sm, ssd = _measure(sol, q, n, a, b, repeats)
        speedup = om / sm if sm > 0 else None
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"], "n": n, "a": a, "b": b, "m": m,
            "scored": scored, "reps": repeats,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "speedup": round(speedup, 4) if speedup else None,
            "note": "wall-clock per ppf(q_array, n, a, b) call"
                    + ("" if scored else "; unscored regression guard (single-point lookup)"),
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
        dist = getattr(mod, "betabinom")
        orig = dist.ppf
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
            print(f"  {row['label']:<34} {row['t_original_ms_mean']:.3f} -> "
                  f"{row['t_solution_ms_mean']:.3f} ms ({row['speedup']}x)"
                  + ("" if row["scored"] else " [unscored guard]"), flush=True)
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
