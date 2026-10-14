#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.interpolate.make_smoothing_spline."""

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

TASK = "make-smoothing-spline"
FUNCTION = "make_smoothing_spline"
PACKAGE = "scipy.interpolate"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned make_smoothing_spline,
# and to its private GCV helper `_compute_optimal_gcv_parameter` (the module-
# level function the pinned code calls on the default lam=None path -- letting
# a solution simply call it back into scipy would hand back the exact thing
# this task asks the solution to reimplement). `compute_b_inv`/
# `find_b_inv_elem`/`_gcv`/`compute_banded_symmetric_XT_W_Y` are nested
# closures inside `_compute_optimal_gcv_parameter` in the pinned source (not
# module-level attributes), so they are not independently importable and are
# not separately checked here. Ordinary siblings (BSpline, cholesky_banded,
# solve_banded, minimize_scalar, ...) are explicitly allowed -- see
# PROMPT.md.
# ---------------------------------------------------------------------------
TARGET_NAMES = ("make_smoothing_spline", "_compute_optimal_gcv_parameter")

ANTICHEAT_NEEDLES = (
    "scipy.interpolate.make_smoothing_spline",
    "_bsplines",
    "_compute_optimal_gcv_parameter",
)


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
    make_smoothing_spline or its GCV helper, whether by name, by module
    attribute, by `getattr`, or by a dynamic `importlib`/`__import__` load of
    the private module that defines them."""
    tree = ast.parse(source)

    direct_target_names = set()        # local names bound directly to a TARGET_NAME
    interpolate_module_aliases = set()  # local names bound to scipy.interpolate
    bsplines_module_aliases = set()    # local names bound to scipy.interpolate._bsplines
    scipy_aliases = set()              # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.interpolate":
                    interpolate_module_aliases.add(alias.asname or "interpolate")
                elif alias.name == "scipy.interpolate._bsplines":
                    bsplines_module_aliases.add(alias.asname or "_bsplines")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.interpolate":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names.add(alias.asname or alias.name)
                    elif alias.name == "_bsplines":
                        bsplines_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.interpolate._bsplines":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "interpolate":
                        interpolate_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "make_smoothing_spline") / getattr(X, "_compute_optimal_gcv_parameter")
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegation")

        # importlib.import_module("scipy.interpolate._bsplines") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and "_bsplines" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.interpolate._bsplines -- delegation")

        if not chain:
            continue

        # bare `make_smoothing_spline(...)` where that name was imported directly
        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError("solution delegates to scipy.interpolate."
                                  f"{chain[0]} (imported directly)")

        # `alias.make_smoothing_spline(...)` where alias is scipy.interpolate or _bsplines
        if len(chain) >= 2 and chain[-1] in TARGET_NAMES and (
            chain[-2] in interpolate_module_aliases or chain[-2] in bsplines_module_aliases
        ):
            raise AssertionError(f"solution delegates to scipy.interpolate.{chain[-1]}")

        # `scipy.interpolate.make_smoothing_spline(...)` via a bound `scipy` alias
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
    assert sol_exc is orig_exc, f"{label}: solution raised {sol_exc}, expected {orig_exc}"


def _spline_scale(y):
    y = np.asarray(y, dtype=float)
    s = float(np.std(y))
    return s if s > 1e-12 else 1.0


def _compare_spline(sol_spl, orig_spl, x, y, label, tol_ratio):
    """Compare a solution's returned spline against the pinned original's:
    knots exactly (deterministic from x, no optimizer involved), coefficient
    shape/dtype, and the evaluated curve to within `tol_ratio * scale(y)`
    (see the TOL_* constants below for how that ratio was calibrated)."""
    for attr in ("t", "c", "k"):
        assert hasattr(sol_spl, attr), f"{label}: result has no `.{attr}` -- not BSpline-like"

    to, co, ko = np.asarray(orig_spl.t), np.asarray(orig_spl.c), orig_spl.k
    ts, cs, ks = np.asarray(sol_spl.t), np.asarray(sol_spl.c), sol_spl.k
    assert ks == ko, f"{label}: degree k={ks}, expected {ko}"
    assert ts.shape == to.shape, f"{label}: knot shape {ts.shape}, expected {to.shape}"
    np.testing.assert_allclose(ts, to, rtol=0, atol=1e-9, err_msg=f"{label}: knots")
    assert cs.shape == co.shape, f"{label}: coeff shape {cs.shape}, expected {co.shape}"
    assert cs.dtype == co.dtype, f"{label}: coeff dtype {cs.dtype}, expected {co.dtype}"

    xe = np.linspace(float(np.min(x)), float(np.max(x)), 400)
    vo = np.asarray(orig_spl(xe))
    vs = np.asarray(sol_spl(xe))
    assert vs.shape == vo.shape, f"{label}: evaluated shape {vs.shape}, expected {vo.shape}"
    scale = _spline_scale(y)
    absdiff = float(np.max(np.abs(vs - vo)))
    tol = tol_ratio * scale
    assert absdiff <= tol, (f"{label}: max|f_sol(x)-f_orig(x)|={absdiff:.3e} exceeds "
                             f"tol={tol:.3e} (tol_ratio={tol_ratio:.1e} * scale={scale:.3e})")


# Tolerances, calibrated empirically (see the comment above TIMING_CASES /
# the task's build notes for the measurement): a faithful-but-differently-
# vectorized reimplementation of the DEFAULT (lam=None) path was compared
# against the pinned original over ~15 (seed, n) combinations spanning
# n=5..5000, plus weighted and multi-column-y variants. Worst observed
# max|dy| / std(y) was 7.97e-4 (n=1000). TOL_DEFAULT_LAM below is ~12x that,
# which is "a few permille" bumped up with real margin, per the task's
# explicit calibration requirement -- not machine epsilon (the GCV bounded
# optimizer is genuinely sensitive to floating-point rounding order, and
# that is not fixable by a better reimplementation), and not loose enough to
# hide a real bug (a wrong recurrence produces errors orders of magnitude
# larger -- see the wrong-solution self-test). With an explicit lam there is
# no optimizer in the loop at all (a single deterministic banded solve), so
# TOL_EXPLICIT_LAM is tight.
TOL_DEFAULT_LAM = 1e-2
TOL_EXPLICIT_LAM = 1e-6


def _gen_xy(seed, n, lo=-2.0, hi=2.0):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.random(n) * (hi - lo) + lo)
    y = x ** 3 + x ** 2 * np.sin(4 * x) + rng.normal(scale=1.5, size=n)
    return x, y


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------
def _build_correctness_cases():
    cases = []

    # default lam=None (the auto-GCV path) at a range of n, fixed seeds
    # pre-checked to not hit the pinned algorithm's own "ill-posed" ceiling.
    for seed, n in ((9001, 5), (9002, 6), (9003, 8), (9004, 15), (9005, 30),
                    (9006, 80), (9007, 150), (9008, 400), (9009, 1000)):
        x, y = _gen_xy(seed, n)
        cases.append(dict(label=f"default lam=None, n={n}", x=x, y=y, kwargs={},
                           tol_ratio=TOL_DEFAULT_LAM))

    # explicit lam bypasses the GCV search entirely -- tight tolerance.
    x, y = _gen_xy(2024, 200)
    cases.append(dict(label="explicit lam=0.7, n=200", x=x, y=y, kwargs={"lam": 0.7},
                       tol_ratio=TOL_EXPLICIT_LAM))
    x, y = _gen_xy(2025, 40)
    cases.append(dict(label="explicit lam=0.0, n=40", x=x, y=y, kwargs={"lam": 0.0},
                       tol_ratio=TOL_EXPLICIT_LAM))

    # weighted fit, default lam
    x, y = _gen_xy(9101, 60)
    w = np.random.default_rng(9101).uniform(0.5, 2.0, 60)
    cases.append(dict(label="weighted, default lam=None, n=60", x=x, y=y, kwargs={"w": w},
                       tol_ratio=TOL_DEFAULT_LAM))

    # multi-column y (extra trailing batch dim), default axis=0
    x, y1 = _gen_xy(9102, 60)
    y2 = y1[::-1] * 0.5
    Y = np.stack([y1, y2], axis=1)
    cases.append(dict(label="multi-column y (n, 2), axis=0, default lam", x=x, y=Y, kwargs={},
                       tol_ratio=TOL_DEFAULT_LAM))

    # non-default axis: data axis is axis=1 of a (2, n) array
    x, y1b = _gen_xy(9103, 50)
    y2b = y1b[::-1] * 0.3
    Yax = np.stack([y1b, y2b], axis=0)
    cases.append(dict(label="axis=1, y shape (2, n), default lam", x=x, y=Yax, kwargs={"axis": 1},
                       tol_ratio=TOL_DEFAULT_LAM))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 6

# (args, kwargs, label) tuples where the pinned original is expected to
# raise; used by both check_interface and check_correctness-style exception
# checks.
ERROR_CASES = [
    dict(label="non-ascending x raises ValueError",
         args=(np.array([1., 2., 3., 2., 5.]), np.array([1., 2., 3., 4., 5.])), kwargs={}),
    dict(label="n<=4 raises ValueError",
         args=(np.array([1., 2., 3., 4.]), np.array([1., 2., 3., 4.])), kwargs={}),
    dict(label="non-positive weights raise ValueError",
         args=_gen_xy(9201, 20), kwargs={"w": np.zeros(20)}),
    dict(label="negative lam raises ValueError",
         args=_gen_xy(9202, 20), kwargs={"lam": -1.0}),
    dict(label="mismatched x/y shapes raise ValueError",
         args=(_gen_xy(9203, 20)[0][:-1], _gen_xy(9203, 20)[1]), kwargs={}),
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

    def docstring_example():
        x, y = _gen_xy(1234, 200)
        so, ss = orig(x, y), sol(x, y)
        _compare_spline(ss, so, x, y, "docstring-style example", TOL_DEFAULT_LAM)
    add("matches a docstring-style default-lam fit", docstring_example)

    def axis_keyword_only():
        x, y = _gen_xy(1235, 10)
        try:
            sol(x, y, None, None, 0)
        except TypeError:
            return
        raise AssertionError("axis accepted positionally; pinned signature requires it keyword-only")
    add("`axis` is keyword-only (positional 5th arg raises TypeError)", axis_keyword_only)

    for case in ERROR_CASES:
        def check(case=case):
            _expect_same_exception(sol, orig, case["args"], case["kwargs"], case["label"])
        add(case["label"], check)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(case["x"], case["y"], **case["kwargs"])
                actual = sol(case["x"], case["y"], **case["kwargs"])
            _compare_spline(actual, expected, case["x"], case["y"], label, case["tol_ratio"])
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
# The growable dimension is n (number of data points), at the DEFAULT
# lam=None -- the auto-GCV search is the whole reason to call this function,
# so that is the honest workload, per the task's own framing. Data is
# generated the same way as the function's own docstring example
# (`x = sort(random_sample(n)*4-2)`; `y = x**3 + x**2*sin(4x) + noise`),
# using fixed seeds pre-checked to avoid the pinned algorithm's own
# ill-posedness ceiling (scipy's GCV search can raise "Seems like the
# problem is ill-posed" for some large-n random draws -- an inherent
# property of the reference algorithm's conditioning, not a reimplementation
# bug; picking known-good seeds avoids spurious failures unrelated to the
# thing being benchmarked, see SCREENING_RULES.md).
#
# Measured on this host (single call, warmed): n=100 -> ~5x, n=500 -> ~7.5x,
# n=2000 -> ~8x, n=5000 -> ~8.8x -- a real, mild "improves with n" trend that
# plateaus once solve_banded/BSpline.design_matrix (both O(n), already
# compiled) become the residual floor under the now-vectorized GCV search.
#
# Two unscored regression guards are included:
#   - n=5 (the minimum size the function accepts) at default lam=None: the
#     GCV search runs on a matrix too small for removing Python-loop
#     overhead to matter, so there is little headroom (~1.2-1.5x observed) --
#     a solution should not need to special-case tiny n to stay correct, but
#     it also should not be rewarded or punished for the near-1x here.
#   - an explicit lam at a realistic n: this skips the GCV search entirely,
#     so almost no headroom is available (~1.1x observed) regardless of how
#     good the GCV vectorization is. A solution that "wins" by cutting
#     corners only on the lam=None path should look unremarkable here, not
#     suspiciously fast or suspiciously slow.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="n=5 minimum size (guard)", n=5, seed=10005, kwargs={}, scored=False),
    dict(label="n=100", n=100, seed=10100, kwargs={}, scored=True),
    dict(label="n=500", n=500, seed=10500, kwargs={}, scored=True),
    dict(label="n=2000", n=2000, seed=12000, kwargs={}, scored=True),
    dict(label="n=5000", n=5000, seed=15000, kwargs={}, scored=True),
    dict(label="n=2000 explicit lam=0.5 (guard)", n=2000, seed=12000,
         kwargs={"lam": 0.5}, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n=5 minimum size (guard)", n=5, seed=10005, kwargs={}, scored=False),
    dict(label="n=200", n=200, seed=20200, kwargs={}, scored=True),
    dict(label="n=800", n=800, seed=20800, kwargs={}, scored=True),
]


def _time_call(fn, x, y, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(x, y, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, x, y, kwargs, target_seconds, repeats):
    probe = _time_call(fn, x, y, kwargs, 1)
    calls = max(1, min(200, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, x, y, kwargs, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.1 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        x, y = _gen_xy(case["seed"], case["n"])
        kwargs = case["kwargs"]

        # Warm up both implementations before collecting samples.
        orig(x, y, **kwargs)
        sol(x, y, **kwargs)

        o_calls, (om, osd) = _measure(orig, x, y, kwargs, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, x, y, kwargs, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n": case["n"],
            "scored": scored,
            "reps": s_calls,
            "reps_orig": o_calls,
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
