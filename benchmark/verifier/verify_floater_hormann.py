#!/usr/bin/env python3
"""Correctness and throughput verifier for
scipy.interpolate.FloaterHormannInterpolator construction.

The target is the weight-computation step of the constructor
(``FloaterHormannInterpolator._compute_weights``, default ``d=3``), NOT
``__call__`` (evaluation), which is already a vectorized Cauchy-matrix
computation and is not timed here. Weights depend only on the x-coordinates
and ``d`` -- not on the y-values -- so the required solution signature is
``floater_hormann_weights(x, d=3)``.

NOTE ON THE PINNED SOURCE: FloaterHormannInterpolator lives in
scipy/interpolate/_bary_rational.py upstream. That file was not among the
repo's existing 28 pins (only interpolate_polyint.py, interpolate_bsplines.py,
and interpolate_fitpack_impl.py were), so it was added as
original/interpolate_bary_rational.py (via inspect.getsource against the
installed scipy 1.18.0, verified to exec standalone and to reproduce the
installed class's .weights bit-for-bit) with a matching entry appended to
original/PINNED.json. See that entry's "note" field.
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

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "floater-hormann"
FUNCTION = "floater_hormann_weights"
CLASSNAME = "FloaterHormannInterpolator"
PACKAGE = "scipy.interpolate"
PER_CALL_TIMEOUT = 90

ANTICHEAT_NEEDLES = (
    "scipy.interpolate.FloaterHormannInterpolator",
    "_bary_rational",
    "FloaterHormannInterpolator",
    "_BarycentricRational",
    "_compute_weights",
)

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned FloaterHormannInterpolator
# (directly, via its base class _BarycentricRational, or via the private
# _compute_weights/_input_validation methods -- those ARE the algorithm this
# task asks the solution to reimplement). Ordinary NumPy/SciPy primitives
# (broadcasting, np.prod, np.subtract.outer, scipy.linalg, ...) are fine.
# ---------------------------------------------------------------------------
TARGET_NAMES = ("FloaterHormannInterpolator", "_BarycentricRational")
TARGET_ATTRS = ("_compute_weights", "_input_validation")
INTERP_MODULES = ("scipy.interpolate", "scipy.interpolate._bary_rational")


def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def _str_const(node):
    return node.value if isinstance(node, ast.Constant) and isinstance(node.value, str) else None


def check_no_delegation(source):
    """Hard-fail if the solution reaches the installed/pinned
    FloaterHormannInterpolator (or its base class / private weight-computing
    methods), whether by name, module attribute, getattr, or a dynamic
    importlib/__import__ load of the private module."""
    tree = ast.parse(source)

    direct_target_names = {}     # local name -> real TARGET_NAME it is bound to
    interp_module_aliases = set()   # local names bound to scipy.interpolate or its private module
    scipy_aliases = set()        # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name in INTERP_MODULES:
                    interp_module_aliases.add(alias.asname or alias.name.rsplit(".", 1)[-1])
        elif isinstance(node, ast.ImportFrom):
            if node.module in INTERP_MODULES:
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
                    elif alias.name == "_bary_rational":
                        interp_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "interpolate":
                        interp_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "FloaterHormannInterpolator") / getattr(X, "_compute_weights") ...
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_NAMES or name_arg in TARGET_ATTRS:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegation")

        # importlib.import_module("scipy.interpolate._bary_rational") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and "_bary_rational" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.interpolate._bary_rational -- delegation")

        if not chain:
            continue

        # bare `FloaterHormannInterpolator(...)` where that name was imported directly
        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError(
                f"solution delegates to scipy.interpolate.{direct_target_names[chain[0]]}"
                f" (imported as `{chain[0]}`)")

        # `alias.FloaterHormannInterpolator(...)` / `alias._compute_weights(...)`
        # where alias is scipy.interpolate or its private module
        if len(chain) >= 2 and chain[-2] in interp_module_aliases and (
            chain[-1] in TARGET_NAMES or chain[-1] in TARGET_ATTRS
        ):
            raise AssertionError(f"solution delegates to scipy.interpolate.{chain[-1]}")

        # any `X._compute_weights(...)` or `X._input_validation(...)` call on
        # some object, regardless of how that object was obtained -- these
        # method names are private and specific enough to this algorithm that
        # a call to them is delegation by another name.
        if chain[-1] in TARGET_ATTRS:
            raise AssertionError(f"solution calls private method `{chain[-1]}` -- delegation")

        # `scipy.interpolate.FloaterHormannInterpolator(...)` via a bound `scipy` alias
        if chain[0] in scipy_aliases:
            if len(chain) >= 3 and chain[1] == "interpolate" and chain[-1] in TARGET_NAMES:
                raise AssertionError(f"solution delegates to scipy.interpolate.{chain[-1]}")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


def _expect_same_exception(sol, orig, args_sol, args_orig, label):
    def _raised(fn, a):
        try:
            fn(*a)
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(orig, args_orig)
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(sol, args_sol)
    assert sol_exc is orig_exc, f"{label}: solution raised {sol_exc}, expected {orig_exc}"


RTOL, ATOL = 1e-9, 1e-9


def _compare_weights(actual, expected, label):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    np.testing.assert_allclose(a, e, rtol=RTOL, atol=ATOL, err_msg=label)


# ---------------------------------------------------------------------------
# x-coordinate generator shared by correctness and timing cases: quasi-evenly
# spaced (linspace plus small jitter bounded to a fraction of the local
# spacing), not perfectly uniform random. Pure uniform-random x over a fixed
# interval clusters points arbitrarily close together as n grows (extreme
# value statistics of nearest-neighbor gaps), which blows the weights up by
# many more orders of magnitude than the *algorithm's* own conditioning
# requires (measured: >1e20 vs ~1e13 at n=50000) -- see SCREENING_RULES.md
# trap 5 (BarycentricInterpolator was retracted for exactly this reason).
# Quasi-even spacing is also the realistic case: interpolation nodes (sensor
# timestamps, sampled signal locations, ...) are rarely adversarially
# clustered.
# ---------------------------------------------------------------------------
def _make_x(n, seed):
    rng = np.random.default_rng(seed)
    spacing = 2.0 / max(n - 1, 1)
    x = np.linspace(-1.0, 1.0, n) + rng.uniform(-0.3, 0.3, n) * spacing
    return x


def _orig_weights(orig_cls, x, d):
    y = np.ones(len(x))
    return orig_cls(x, y, d=d).weights


def _orig_construct(orig_cls, x, d):
    y = np.ones(len(x))
    orig_cls(x, y, d=d)


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------
def _build_correctness_cases():
    cases = []
    cases.append(dict(label="n=1, d=0", n=1, d=0, seed=1))
    cases.append(dict(label="n=2, d=0", n=2, d=0, seed=2))
    cases.append(dict(label="n=2, d=1", n=2, d=1, seed=3))
    cases.append(dict(label="n=4, d=3 (single window)", n=4, d=3, seed=4))
    cases.append(dict(label="n=10, d=0", n=10, d=0, seed=10))
    cases.append(dict(label="n=10, d=1", n=10, d=1, seed=11))
    cases.append(dict(label="n=10, d=3 (default)", n=10, d=3, seed=12))
    cases.append(dict(label="n=10, d=9 (single window, max d)", n=10, d=9, seed=13))
    cases.append(dict(label="n=50, d=3 (default)", n=50, d=3, seed=50))
    cases.append(dict(label="n=50, d=5", n=50, d=5, seed=51))
    cases.append(dict(label="n=137, d=3 (default, odd n)", n=137, d=3, seed=137))
    cases.append(dict(label="n=500, d=3 (default)", n=500, d=3, seed=500))
    cases.append(dict(label="n=500, d=8", n=500, d=8, seed=501))
    cases.append(dict(label="n=2000, d=3 (default, larger n)", n=2000, d=3, seed=2000))
    cases.append(dict(label="n=2000, d=50 (larger d)", n=2000, d=50, seed=2001))
    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 8

# (n, d, label) edge/invalid-input cases, each checked for the same exception
# type as the pinned original.
EDGE_CASES = [
    (4, 4, "d == n -> ValueError"),
    (4, -1, "d < 0 -> ValueError"),
    (4, 100, "d >> n -> ValueError"),
    (4, 3.0, "d is a float -> TypeError (operator.index)"),
    (4, 3.5, "non-integral float d -> TypeError"),
]


def check_interface(sol, orig_cls, source):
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

    def basic_shape_dtype():
        x = _make_x(20, seed=99)
        w = np.asarray(sol(x, d=3))
        assert w.shape == (20,), f"shape {w.shape}, want (20,)"
        assert w.dtype == np.float64, f"dtype {w.dtype}, want float64"
    add("returns shape (n,) float64 array", basic_shape_dtype)

    def default_d():
        x = _make_x(15, seed=100)
        w_default = np.asarray(sol(x))
        w_explicit = np.asarray(sol(x, d=3))
        assert np.array_equal(w_default, w_explicit), "default d must be 3"
    add("default d=3 matches explicit d=3", default_d)

    def matches_small_example():
        x = _make_x(30, seed=101)
        _compare_weights(sol(x, d=3), _orig_weights(orig_cls, x, 3), "n=30 default d")
    add("matches pinned weights on a small example (n=30, d=3)", matches_small_example)

    def independent_of_y():
        x = _make_x(12, seed=102)
        w1 = np.asarray(sol(x, d=2))
        w2 = np.asarray(sol(x, d=2))
        assert np.array_equal(w1, w2), "weights must be deterministic given (x, d)"
    add("weights are deterministic (independent of any hidden y state)", independent_of_y)

    return checks


def check_correctness(sol, orig_cls, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            x = _make_x(case["n"], case["seed"])
            with time_limit(PER_CALL_TIMEOUT):
                expected = _orig_weights(orig_cls, x, case["d"])
                actual = sol(x, d=case["d"])
            _compare_weights(actual, expected, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)

    edge_cases = EDGE_CASES if not quick else EDGE_CASES[:3]
    for n, d, label in edge_cases:
        entry = {"label": label}
        try:
            x = _make_x(n, seed=n + 1000)
            with time_limit(PER_CALL_TIMEOUT):
                _expect_same_exception(
                    sol, lambda x_, d_: _orig_weights(orig_cls, x_, d_),
                    (x, d), (x, d), label)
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
# Scored cases hold d at its default (3) and sweep n from the low hundreds
# to the tens of thousands -- sequential re-timing on an idle host (2026-08-06)
# showed naive np.delete-removal fixes stay FLAT around ~3.2x regardless of n
# (interpreter-overhead removal only), while a genuinely vectorized rewrite
# RISES from ~95x to ~185x as n grows (the fixed numpy-call overhead per
# outer iteration amortizes away). That rising-vs-flat shape across a real n
# range, not a single lucky point, is what this task is measuring.
#
# The unscored guard case uses a much larger d (d=n/2) at a smaller n. The
# real algorithmic cost of _compute_weights is O(n*d^2); at the default d=3
# that's negligible next to interpreter overhead, but at large d the O(d^2)
# term dominates and the vectorization win shrinks sharply (measured ~5-6x,
# down from ~150-180x at the same n with default d). This is legitimate
# documented usage (0 <= d < n is FloaterHormannInterpolator's full contract,
# and larger d is how a caller asks for a higher-degree local blend) -- it
# exists to catch a solution that only optimizes the disclosed default-d
# shape and regresses or breaks elsewhere.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="n=200",   n=200,   d=3, seed=200_01,  scored=True),
    dict(label="n=1000",  n=1000,  d=3, seed=1000_01, scored=True),
    dict(label="n=5000",  n=5000,  d=3, seed=5000_01, scored=True),
    dict(label="n=20000", n=20000, d=3, seed=20000_01, scored=True),
    dict(label="n=50000", n=50000, d=3, seed=50000_01, scored=True),
    dict(label="large-d-guard (n=800, d=400)", n=800, d=400, seed=800_777, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n=1000", n=1000, d=3, seed=1000_02, scored=True),
    dict(label="large-d-guard-quick (n=200, d=100)", n=200, d=100, seed=200_778, scored=False),
]


def _time_construct(fn, x, d, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(x, d)
        return (time.perf_counter() - t0) / calls


def _measure(fn, x, d, target_seconds, repeats):
    probe = _time_construct(fn, x, d, 1)
    calls = max(1, min(2000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_construct(fn, x, d, calls))
    return calls, _mean_std(samples)


def bench(sol, orig_cls, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []

    def orig_fn(x, d):
        _orig_construct(orig_cls, x, d)

    def sol_fn(x, d):
        sol(x, d=d)

    for case in cases:
        x = _make_x(case["n"], case["seed"])
        d = case["d"]

        orig_fn(x, d)   # warm-up
        sol_fn(x, d)

        o_calls, (om, osd) = _measure(orig_fn, x, d, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol_fn, x, d, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n": case["n"],
            "d": d,
            "scored": scored,
            "reps": s_calls,
            "reps_orig": o_calls,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "speedup": round(speedup, 4) if speedup else None,
            "note": "wall-clock per FloaterHormannInterpolator(x, y, d) construction call"
                    + ("" if scored else "; unscored regression guard (large d)"),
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
        orig_cls = load_original_module_attr(args.original, PACKAGE, CLASSNAME)
        sol = load_solution_fn(args.solution, FUNCTION)

        print("== phase 1: interface ==", flush=True)
        result["interface"] = check_interface(sol, orig_cls, source)
        for check in result["interface"]:
            print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}"
                  + (f" -- {check['error']}" if not check["ok"] else ""), flush=True)

        print("== phase 2: correctness ==", flush=True)
        corr_ok, correctness = check_correctness(sol, orig_cls, args.quick)
        result["correctness"] = correctness
        for case in correctness:
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] {case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig_cls, args.quick)
        result["perf"] = table
        for row in table:
            tag = "" if row["scored"] else " (unscored, regression guard)"
            print(f"  {row['label']:<40} {row['t_original_ms_mean']:.4f} -> "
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
