#!/usr/bin/env python3
"""Correctness and throughput verifier for
scipy.spatial._spherical_voronoi.calculate_solid_angles."""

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

TASK = "solid-angles"
FUNCTION = "calculate_solid_angles"
PACKAGE = "scipy.spatial"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the installed/pinned calculate_solid_angles.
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
    fn_aliases = set()            # names bound directly to calculate_solid_angles
    module_aliases = set()        # names bound to scipy.spatial._spherical_voronoi
    spatial_aliases = set()       # names bound to scipy.spatial
    scipy_aliases = set()         # names bound to plain `scipy`

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.spatial":
                    spatial_aliases.add(alias.asname or alias.name.split(".")[-1])
                elif alias.name == "scipy.spatial._spherical_voronoi":
                    module_aliases.add(alias.asname or alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("scipy.spatial", "scipy.spatial._spherical_voronoi"):
                for alias in node.names:
                    if alias.name == "calculate_solid_angles":
                        fn_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_spherical_voronoi":
                        module_aliases.add(alias.asname or alias.name)
                    elif alias.name == "SphericalVoronoi":
                        # not the target itself, but keep track in case someone
                        # tries to reach into its module via __module__/sys.modules.
                        pass
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "spatial":
                        spatial_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue

        # getattr(obj, 'calculate_solid_angles') recovery, in any form.
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, ast.Constant) and arg.value == "calculate_solid_angles":
                raise AssertionError(
                    "solution recovers 'calculate_solid_angles' via getattr() -- delegation")

        chain = _attribute_chain(node.func)
        if not chain:
            continue
        if len(chain) == 1 and chain[0] in fn_aliases:
            raise AssertionError("solution delegates to calculate_solid_angles")
        if len(chain) >= 2 and chain[-1] == "calculate_solid_angles" and (
            chain[-2] in module_aliases or chain[-2] in spatial_aliases
        ):
            raise AssertionError("solution delegates to calculate_solid_angles")
        if len(chain) >= 3 and chain[-1] == "calculate_solid_angles" and chain[0] in scipy_aliases:
            raise AssertionError("solution delegates to calculate_solid_angles")

    # sys.modules['scipy.spatial._spherical_voronoi'] introspection dodge.
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript):
            val = node.value
            if isinstance(val, ast.Attribute) and val.attr == "modules":
                sub = node.slice
                if isinstance(sub, ast.Constant) and isinstance(sub.value, str) \
                        and "_spherical_voronoi" in sub.value:
                    raise AssertionError(
                        "solution reaches into sys.modules for the private module -- delegation")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [n for n in ("calculate_solid_angles", "_spherical_voronoi", "SphericalVoronoi")
            if n in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

def _unit_triangles(n, dim3, seed, dtype=np.float64):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, 3, dim3)).astype(dtype)
    norm = np.linalg.norm(v, axis=-1, keepdims=True)
    norm[norm == 0] = 1.0
    return (v / norm).astype(dtype)


def _tol_for(dtype):
    # float32 has ~1e-7 relative precision; float64 gets the tight tolerance
    # the task promises (no numerical excuse for anything looser there).
    itemsize = np.dtype(dtype).itemsize
    if itemsize <= 4:
        return 1e-4, 1e-6
    return 1e-9, 1e-12


def _compare_outputs(actual, expected, label):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    if e.size == 0:
        return
    rtol, atol = _tol_for(e.dtype)
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, err_msg=label)


def _build_correctness_cases():
    cases = []

    def add(label, R):
        cases.append(dict(label=label, R=R))

    add("N=0 empty float64", np.zeros((0, 3, 3), dtype=np.float64))
    add("N=1 generic", _unit_triangles(1, 3, seed=1))
    add("N=2 generic", _unit_triangles(2, 3, seed=2))

    # denominator == 0, numerator == 0 (r1 = -r0): result == 0 exactly.
    r0 = np.array([1.0, 0.0, 0.0])
    r1 = -r0
    r2 = np.array([0.0, 1.0, 0.0])
    add("antipodal r0/r1 -> denom=0, num=0", np.stack([r0, r1, r2])[None, :, :])

    # coplanar triangle through the origin's plane with denom < 0, num == 0:
    # exercises the arctan2(0, negative) = pi branch -> result == 2*pi.
    r0b = np.array([1.0, 0.0, 0.0])
    r1b = np.array([0.0, 1.0, 0.0])
    r2b = np.array([-1 / np.sqrt(2), -1 / np.sqrt(2), 0.0])
    add("coplanar, denom<0, num=0 -> 2*pi", np.stack([r0b, r1b, r2b])[None, :, :])

    # batch mixing generic rows with a couple of the degenerate rows above.
    generic = _unit_triangles(6, 3, seed=3)
    mixed = np.concatenate([
        generic[:2],
        np.stack([r0, r1, r2])[None, :, :],
        generic[2:4],
        np.stack([r0b, r1b, r2b])[None, :, :],
        generic[4:],
    ], axis=0)
    add("mixed batch: generic + both degenerate rows", mixed)

    add("moderate random batch N=500", _unit_triangles(500, 3, seed=4))
    add("moderate random batch N=2000, different seed", _unit_triangles(2000, 3, seed=5))

    # dtype preservation.
    add("float32 dtype preserved", _unit_triangles(50, 3, seed=6, dtype=np.float32))
    add("N=0 empty float32", np.zeros((0, 3, 3), dtype=np.float32))

    # non-unit-norm input: exact same formula, no assumption enforced.
    rng = np.random.default_rng(7)
    non_unit = rng.standard_normal((20, 3, 3)) * 3.0
    add("non-unit-norm input (raw formula fidelity)", non_unit)

    # near-degenerate but not exact (very small angle triangles).
    base = np.array([1.0, 0.0, 0.0])
    eps = 1e-6
    near = np.stack([
        base,
        base + np.array([0.0, eps, 0.0]),
        base + np.array([0.0, 0.0, eps]),
    ])
    near = near / np.linalg.norm(near, axis=-1, keepdims=True)
    add("near-degenerate (tiny triangle)", near[None, :, :])

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
_QUICK_LABELS = {
    "N=0 empty float64", "N=1 generic", "antipodal r0/r1 -> denom=0, num=0",
    "coplanar, denom<0, num=0 -> 2*pi", "mixed batch: generic + both degenerate rows",
    "moderate random batch N=500", "float32 dtype preserved",
    "non-unit-norm input (raw formula fidelity)",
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
            R = case["R"]
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(R.copy())
                actual = sol(R.copy())
            _compare_outputs(actual, expected, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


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

    def basic_call():
        R = _unit_triangles(20, 3, seed=101)
        _compare_outputs(sol(R.copy()), orig(R.copy()), "basic N=20 call")
    add("matches on a basic batch call", basic_call)

    def empty_call():
        R = np.zeros((0, 3, 3))
        _compare_outputs(sol(R.copy()), orig(R.copy()), "N=0 call")
    add("matches on N=0", empty_call)

    def degenerate_call():
        r0 = np.array([1.0, 0.0, 0.0])
        r1 = -r0
        r2 = np.array([0.0, 1.0, 0.0])
        R = np.stack([r0, r1, r2])[None, :, :]
        _compare_outputs(sol(R.copy()), orig(R.copy()), "antipodal degenerate call")
    add("matches on a degenerate (denom=0, num=0) triangle", degenerate_call)

    def float32_call():
        R = _unit_triangles(15, 3, seed=102, dtype=np.float32)
        act, exp = sol(R.copy()), orig(R.copy())
        assert np.asarray(act).dtype == np.float32, \
            f"expected float32 output, got {np.asarray(act).dtype}"
        _compare_outputs(act, exp, "float32 call")
    add("preserves float32 dtype", float32_call)

    return checks


# ---------------------------------------------------------------------------
# performance grid
#
# Mechanism recap for the record (see PROMPT.md for what the solution is
# told): the pinned implementation calls generic np.linalg.det (a batched
# LAPACK LU factorization) on trivial 3x3 matrices, plus three separate
# np.einsum calls for the dot products.
#
# Grid: `calculate_solid_angles` is called internally once per triangle in a
# spherical Voronoi diagram's fan triangulation, where the triangle count
# scales linearly with the number of input generator points (~6*n_points for
# 3-D input). The scored cases below map onto generator-point counts of
# roughly 2e3 / 2e4 / 2e5 / 7e5 (a modest, a dense, a fine, and a very fine
# spherical sampling), i.e. three-plus orders of magnitude of realistic mesh
# density, not a ratio picked to maximize the number.
#
# Guard (unscored): N=8, the triangle count of the smallest realistic
# spherical Voronoi diagram (the docstring's own example: 6 generator points,
# an octahedron-like hull with 8 triangular faces). Measured on this host:
# at this scale the fixed per-call cost of *any* implementation dominates,
# and a scalar rewrite is a wash (sometimes even a slight regression) versus
# the batched LAPACK call -- there is no headroom to capture at this size.
# ---------------------------------------------------------------------------

TIMING_CASES = [
    dict(label="N=12,000 (~2e3 generator points)", n=12_000, scored=True),
    dict(label="N=120,000 (~2e4 generator points)", n=120_000, scored=True),
    dict(label="N=1,200,000 (~2e5 generator points)", n=1_200_000, scored=True),
    dict(label="N=4,000,000 (~7e5 generator points)", n=4_000_000, scored=True),
    dict(label="N=8 guard (smallest realistic diagram)", n=8, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="N=20,000", n=20_000, scored=True),
    dict(label="N=8 guard", n=8, scored=False),
]


def _time_call(fn, R, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(R)
        return (time.perf_counter() - t0) / calls


def _measure(fn, R, target_seconds, repeats):
    probe = _time_call(fn, R, 1)
    calls = max(1, min(200_000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, R, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.3
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for index, case in enumerate(cases):
        R = _unit_triangles(case["n"], 3, seed=800_000 + index)

        # Warm both implementations (host may be under concurrent load; warm
        # up before measuring to avoid CPU-frequency-ramp artifacts).
        orig(R.copy())
        sol(R.copy())

        o_calls, (om, osd) = _measure(orig, R, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, R, target_seconds, repeats)
        speedup = (om / sm) if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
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
            print(f"  {row['label']:<38} {row['t_original_ms_mean']:.4f} -> "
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
