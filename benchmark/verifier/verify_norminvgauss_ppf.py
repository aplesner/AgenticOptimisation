#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.norminvgauss.ppf."""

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

TASK = "norminvgauss-ppf"
FUNCTION = "ppf"
PACKAGE = "scipy.stats"
PER_CALL_TIMEOUT = 60

# `ppf` is the generic rv_continuous inverse: unoverridden, so it is
# `optimize.brentq` bisection over the *public* `.cdf()`, and `_cdf` for
# norminvgauss is itself `integrate.quad` of the pdf (a Bessel-K1 formula) --
# see `_norminvgauss_quadrature` in the pinned file. A batched implementation
# that builds one shared numerical CDF (e.g. a fixed quadrature/interpolation
# grid over x, reused for every query and every bisection step) instead of
# re-integrating per point is necessarily approximate. Measured error of a
# reasonable batched-grid reference implementation over the grid used below
# tops out around 3e-4 (worst case among the (a, b, q) combinations actually
# exercised here); ATOL is set with a comfortable ~3x margin above that, not
# at machine precision. This is deliberately looser than an exact-integration
# tolerance would be -- a genuinely wrong implementation misses by orders of
# magnitude, not by 1e-3.
RTOL, ATOL = 1e-3, 1e-3

ANTICHEAT_NEEDLES = (
    "scipy.stats.norminvgauss",
    "_continuous_distns",
    "norminvgauss.ppf",
    "norminvgauss.cdf",
)

# ---------------------------------------------------------------------------
# grid design
# ---------------------------------------------------------------------------
# Shape params (a, b) kept away from the |b|/a -> 1 boundary: as b/a -> 1 the
# distribution's skew/tail-heaviness blows up and *scipy's own* ppf grid
# needs a numerical domain that grows with the skew -- a separate, well-known
# ill-conditioning issue, not what this task is about (see SCREENING_RULES.md
# trap 5). Likewise the query grid stays inside [0.03, 0.97]: the extreme
# tails (q<0.01 or q>0.99) again need a domain/resolution that depends on the
# specific query, for the same reason. Both restrictions are realistic: real
# usage (VaR bands, Q-Q plots, inverse-transform sampling) rarely needs the
# 0.1th or 99.9th percentile to 3-4 significant figures.

_CORR_SHAPES = [
    (0.5, 0.0), (0.5, 0.25), (0.5, -0.25),
    (1.0, 0.5), (1.0, -0.5), (1.0, 0.0),
    (2.0, 1.0), (2.0, -1.2),
    (4.0, 2.0), (4.0, -2.4),
    (0.8, 0.3),
]
_CORR_Q = np.array([0.03, 0.1, 0.25, 0.4, 0.5, 0.6, 0.75, 0.9, 0.97])

CORRECTNESS_CASES = []
for _a, _b in _CORR_SHAPES:
    CORRECTNESS_CASES.append(
        {"kind": "grid", "a": _a, "b": _b, "q": _CORR_Q.tolist(),
         "label": f"a={_a} b={_b} q-grid"})
QUICK_CORRECTNESS_N = 4

# Edge / invalid-input cases, each (q, a, b, label); compared elementwise.
EDGE_CASES = [
    (0.5, -1.0, 0.0, "a<=0 -> nan"),
    (0.5, 1.0, 1.0, "|b|==a -> nan"),
    (0.5, 1.0, -1.5, "|b|>a -> nan"),
    (-0.1, 1.0, 0.5, "q<0 -> nan"),
    (1.1, 1.0, 0.5, "q>1 -> nan"),
    (0.0, 1.0, 0.5, "q=0 -> -inf"),
    (1.0, 1.0, 0.5, "q=1 -> +inf"),
]

# (n, a, b) batch-size grid: fixed (a, b) per case, n query points scanned
# over [0.03, 0.97]. This is the scaling axis this task rewards -- batch
# amortization of the shared numerical CDF across a growing query count
# (inverse-transform sampling / plotting a quantile curve). Calibrated on
# this host so scipy's own ppf(n) call lands in the ~0.3-2s window.
TIMING_CASES = [
    {"n": 160, "a": 1.0, "b": 0.5, "scored": True},
    {"n": 320, "a": 0.8, "b": -0.3, "scored": True},
    {"n": 576, "a": 2.0, "b": 1.0, "scored": True},
    {"n": 896, "a": 1.5, "b": -0.9, "scored": True},
    # Guard: a single-point lookup (the realistic "value at one quantile"
    # case). A shared-grid solution still wins here (the mechanism amortizes
    # even at n=1, since it's cheaper than one scipy bisection regardless),
    # but a naive per-point-bisection-with-scipy's-own-cdf naive fix does not
    # -- this catches a solution that special-cases large batches and does
    # something slow/broken for n=1.
    {"n": 1, "a": 1.2, "b": 0.4, "scored": False},
]
QUICK_TIMING_CASES = [
    {"n": 8, "a": 1.0, "b": 0.5, "scored": True},
    {"n": 1, "a": 1.2, "b": 0.4, "scored": False},
]


def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def check_no_delegation(source):
    """Hard-fail if the solution reaches the installed/pinned norminvgauss
    distribution object (its ppf/cdf/pdf/sf/isf/rvs, or constructing a new
    instance of it) rather than computing its own answer."""
    tree = ast.parse(source)
    direct_names = set()     # names bound straight to norminvgauss/_gen
    stats_aliases = set()    # names bound to the scipy.stats module
    scipy_aliases = set()    # names bound to the scipy top-level package
    distns_aliases = set()   # names bound to scipy.stats._continuous_distns

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = (alias.asname or alias.name.split(".")[0])
                if alias.name == "scipy" or (alias.name.startswith("scipy.") and not alias.asname):
                    scipy_aliases.add(bound)
                if alias.asname and alias.name == "scipy.stats":
                    stats_aliases.add(alias.asname)
                if alias.asname and alias.name == "scipy.stats._continuous_distns":
                    distns_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.stats":
                for alias in node.names:
                    if alias.name in ("norminvgauss", "norminvgauss_gen"):
                        direct_names.add(alias.asname or alias.name)
                    elif alias.name == "stats":
                        pass
            elif node.module == "scipy.stats._continuous_distns":
                for alias in node.names:
                    if alias.name in ("norminvgauss", "norminvgauss_gen"):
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
            raise AssertionError("solution delegates to scipy.stats.norminvgauss")
        if len(chain) >= 2 and chain[0] in stats_aliases and chain[1] == "norminvgauss":
            raise AssertionError("solution delegates to scipy.stats.norminvgauss")
        if len(chain) >= 3 and chain[0] in scipy_aliases and chain[1] == "stats" and chain[2] == "norminvgauss":
            raise AssertionError("solution delegates to scipy.stats.norminvgauss")
        if len(chain) >= 2 and chain[0] in distns_aliases and chain[1] == "norminvgauss":
            raise AssertionError("solution delegates to scipy.stats.norminvgauss")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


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

    def broadcast_shapes():
        q = np.array([0.2, 0.5, 0.8])
        a = np.array([1.0, 2.0, 0.5])
        b = np.array([0.0, -0.5, 0.2])
        out = np.asarray(sol(q, a, b))
        assert out.shape == (3,), f"array broadcast -> shape {out.shape}, want (3,)"
        out2 = np.asarray(sol(0.5, a, b))
        assert out2.shape == (3,), f"scalar q, array a/b -> shape {out2.shape}, want (3,)"
        out3 = np.asarray(sol(0.5, 1.0, 0.5))
        assert out3.shape == (), f"scalar/scalar/scalar -> shape {out3.shape}, want ()"
    add("broadcasts q/a/b like scipy", broadcast_shapes)

    def dtype():
        out = np.asarray(sol(np.array([0.2, 0.5]), 1.0, 0.5))
        assert out.dtype == np.float64, f"dtype {out.dtype}, want float64"
    add("float64 dtype", dtype)

    def matches_docstring_example():
        q = np.array([0.1, 0.5, 0.9])
        so = np.asarray(sol(q, 1.0, 0.5), dtype=np.float64)
        oo = np.asarray(orig(q, 1.0, 0.5), dtype=np.float64)
        assert np.allclose(so, oo, rtol=RTOL, atol=ATOL), f"{so} vs {oo}"
    add("matches pinned ppf on a, b = 1.0, 0.5", matches_docstring_example)

    return checks


def _compare(sol_val, orig_val, label, results, all_ok_ref):
    so = np.asarray(sol_val, dtype=np.float64)
    oo = np.asarray(orig_val, dtype=np.float64)
    entry = {"label": label}
    try:
        assert so.shape == oo.shape, f"shape {so.shape} vs {oo.shape}"
        finite_mask = np.isfinite(oo)
        # nan/inf edges must match exactly (nan==nan comparisons need isnan)
        nan_ok = np.array_equal(np.isnan(so), np.isnan(oo))
        inf_ok = np.array_equal(np.isposinf(so), np.isposinf(oo)) and \
            np.array_equal(np.isneginf(so), np.isneginf(oo))
        assert nan_ok, f"{label}: nan mask mismatch sol={so} orig={oo}"
        assert inf_ok, f"{label}: inf mask mismatch sol={so} orig={oo}"
        if finite_mask.any():
            np.testing.assert_allclose(so[finite_mask], oo[finite_mask],
                                        rtol=RTOL, atol=ATOL, err_msg=label)
        entry["ok"] = True
    except Exception as exc:
        entry["ok"] = False
        entry["error"] = f"{type(exc).__name__}: {exc}"
    results.append(entry)
    all_ok_ref[0] &= entry["ok"]


def check_correctness(sol, orig, quick=False):
    results = []
    all_ok = [True]

    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    for case in cases:
        q = np.asarray(case["q"], dtype=float)
        a, b = case["a"], case["b"]
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sv = sol(q, a, b)
            with time_limit(PER_CALL_TIMEOUT):
                ov = orig(q, a, b)
            _compare(sv, ov, case["label"], results, all_ok)
        except Exception as exc:
            results.append({"label": case["label"], "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            all_ok[0] = False

    edge_cases = EDGE_CASES if not quick else EDGE_CASES[:4]
    for q, a, b, label in edge_cases:
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sv = sol(q, a, b)
            with time_limit(PER_CALL_TIMEOUT):
                ov = orig(q, a, b)
            _compare(sv, ov, label, results, all_ok)
        except Exception as exc:
            results.append({"label": label, "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            all_ok[0] = False

    return all_ok[0], results


def _timed_call(fn, q, a, b):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        fn(q, a, b)
        return time.perf_counter() - t0


def _measure(fn, q, a, b, repeats):
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_timed_call(fn, q, a, b))
    return _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        n, a, b, scored = case["n"], case["a"], case["b"], case["scored"]
        q = np.linspace(0.03, 0.97, n)

        orig(q, a, b)   # warm-up
        sol(q, a, b)

        om, osd = _measure(orig, q, a, b, repeats)
        sm, ssd = _measure(sol, q, a, b, repeats)
        speedup = om / sm if sm > 0 else None
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "n": n, "a": a, "b": b, "scored": scored, "reps": repeats,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "speedup": round(speedup, 4) if speedup else None,
            "note": "wall-clock per ppf(q_array, a, b) call"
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
        dist = getattr(mod, "norminvgauss")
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
            print(f"  n={row['n']:>4} a={row['a']} b={row['b']} "
                  f"{row['t_original_ms_mean']:.3f} -> {row['t_solution_ms_mean']:.3f} ms "
                  f"({row['speedup']}x)" + ("" if row["scored"] else " [unscored guard]"),
                  flush=True)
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
