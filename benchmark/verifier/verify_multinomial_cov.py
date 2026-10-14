#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.multinomial.cov."""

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
from common import CallTimeout, time_limit, _mean_std, geomean  # noqa: E402
from refload import load_original_distribution_attr, load_solution_fn  # noqa: E402

TASK = "multinomial-cov"
FUNCTION = "cov"
PER_CALL_TIMEOUT = 120

CORRECTNESS_CASES = [
    (2, (), (), "scalar"),
    (3, (), (4,), "p-batch"),
    (7, (5,), (5,), "paired-batch"),
    (11, (2, 1), (1, 3), "broadcast-batch"),
    (64, (), (9,), "wide"),
    (257, (2,), (2,), "very-wide"),
]
TIMING_CASES = [
    (8, 100_000),
    (32, 8_000),
    (128, 512),
    (512, 32),
    (2048, 2),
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
    """Reject straightforward calls to the installed target implementation."""
    tree = ast.parse(source)
    multinomial_aliases = set()
    scipy_stats_aliases = set()
    scipy_aliases = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.stats":
                    scipy_stats_aliases.add(alias.asname or "scipy.stats")
        elif isinstance(node, ast.ImportFrom) and node.module == "scipy.stats":
            for alias in node.names:
                if alias.name == "multinomial":
                    multinomial_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if len(chain) >= 2 and chain[-1] == "cov" and chain[-2] in multinomial_aliases:
            raise AssertionError("solution delegates to scipy.stats.multinomial.cov")
        if len(chain) >= 3 and chain[-3:] == ["stats", "multinomial", "cov"] \
                and chain[0] in scipy_aliases:
            raise AssertionError("solution delegates to scipy.stats.multinomial.cov")
        if len(chain) >= 3 and chain[-2:] == ["multinomial", "cov"] \
                and chain[0] in scipy_stats_aliases:
            raise AssertionError("solution delegates to scipy.stats.multinomial.cov")


def _probabilities(rng, shape, categories):
    flat = int(np.prod(shape, dtype=int)) if shape else 1
    p = rng.dirichlet(np.linspace(0.7, 1.7, categories), size=flat)
    return p.reshape(shape + (categories,)) if shape else p[0]


def _n_values(rng, shape):
    if not shape:
        return np.int64(37)
    return rng.integers(1, 500, size=shape, dtype=np.int64)


def _compare_outputs(actual, expected, label):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    np.testing.assert_allclose(a, e, rtol=2e-14, atol=2e-14, equal_nan=True,
                               err_msg=label)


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

    add("does not delegate to installed target", lambda: check_no_delegation(source))

    def scalar_shape_dtype():
        p = np.array([0.2, 0.3, 0.5])
        _compare_outputs(sol(10, p), orig(10, p), "scalar")
    add("scalar parameters: value, shape, and dtype", scalar_shape_dtype)

    def broadcasting():
        rng = np.random.default_rng(91)
        n = _n_values(rng, (2, 1))
        p = _probabilities(rng, (1, 3), 5)
        _compare_outputs(sol(n, p), orig(n, p), "broadcast")
    add("broadcasted batch dimensions", broadcasting)

    def immutable():
        rng = np.random.default_rng(92)
        n = _n_values(rng, (4,))
        p = _probabilities(rng, (4,), 7)
        n0, p0 = n.copy(), p.copy()
        sol(n, p)
        np.testing.assert_array_equal(n, n0)
        np.testing.assert_array_equal(p, p0)
    add("does not mutate n or p", immutable)

    def invalid_semantics():
        cases = [
            (-1, [0.2, 0.8]),
            (10, [0.2, 0.2]),
            (10, [-0.1, 1.1]),
            (np.array([5, -2]), np.array([[0.4, 0.6], [0.3, 0.7]])),
        ]
        for i, (n, p) in enumerate(cases):
            _compare_outputs(sol(n, p), orig(n, p), f"invalid-{i}")
    add("matches invalid-parameter NaN semantics", invalid_semantics)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:3] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for index, (categories, n_shape, p_shape, label) in enumerate(cases):
        entry = {"dim": categories, "kappa": int(np.prod(p_shape) if p_shape else 1),
                 "mu": label}
        try:
            rng = np.random.default_rng(10_000 + index)
            n = _n_values(rng, n_shape)
            p = _probabilities(rng, p_shape, categories)
            n0, p0 = np.array(n, copy=True), np.array(p, copy=True)
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(n, p)
                actual = sol(n, p)
            _compare_outputs(actual, expected, label)
            np.testing.assert_array_equal(n, n0)
            np.testing.assert_array_equal(p, p0)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


def _time_once(fn, n, p, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(n, p)
        return (time.perf_counter() - t0) / calls


def _measure(fn, n, p, target_seconds, repeats):
    probe = _time_once(fn, n, p, 1)
    calls = max(1, min(10_000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_once(fn, n, p, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = [(8, 2_000), (128, 32)] if quick else TIMING_CASES
    target_seconds = 0.08 if quick else 0.6
    repeats = 2 if quick else 3
    table = []
    for categories, batch in cases:
        rng = np.random.default_rng(20_000 + categories)
        n = _n_values(rng, (batch,))
        p = _probabilities(rng, (batch,), categories)
        # Warm both implementations before collecting samples.
        orig(n, p)
        sol(n, p)
        o_calls, (om, osd) = _measure(orig, n, p, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, n, p, target_seconds, repeats)
        cells = batch * categories * categories
        orig_tp = cells / om
        sol_tp = cells / sm
        speedup = sol_tp / orig_tp
        table.append({
            "dim": categories,
            "kappa": batch,
            "size": batch,
            "reps": s_calls,
            "reps_orig": o_calls,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "orig_Msamples_per_s": round(orig_tp / 1e6, 4),
            "sol_Msamples_per_s": round(sol_tp / 1e6, 4),
            "speedup": round(speedup, 4),
            "note": "throughput = covariance matrix cells/s (multinomial.cov)",
        })
    return geomean(row["speedup"] for row in table), table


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
        orig = load_original_distribution_attr(args.original, "multinomial", FUNCTION)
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
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] categories={case['dim']} "
                  f"case={case['mu']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, args.quick)
        result["perf"] = table
        for row in table:
            print(f"  categories={row['dim']:>4} batch={row['size']:>7}: "
                  f"{row['t_original_ms_mean']:.3f} -> {row['t_solution_ms_mean']:.3f} ms "
                  f"({row['speedup']:.3f}x)", flush=True)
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
