#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.mstats.kendalltau."""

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
import numpy.ma as ma

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "mstats-kendalltau"
FUNCTION = "kendalltau"
PACKAGE = "scipy.stats"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat -- read PROMPT.md's "Delegation" section for the full rationale.
# Two things are blocked:
#
#   1. the target itself, scipy.stats.mstats.kendalltau (equivalently
#      scipy.stats._mstats_basic.kendalltau, its private home), and its
#      internal exact-p-value helper _kendall_p_exact from that same module.
#   2. the non-masked SIBLING, scipy.stats.kendalltau (equivalently
#      scipy.stats._stats_py.kendalltau / the undecorated ._kendalltau) --
#      this computes the identical statistic and would let a solution mask
#      out the excluded entries and hand off the real work, which is
#      delegation to an equivalent implementation, not a different one.
#
# scipy.stats._stats._kendall_dis -- the compiled O(n log n) discordant-pair
# primitive that the SIBLING uses internally -- is deliberately NOT blocked.
# It is an ordinary compiled building block (like scipy.special.comb), and
# recognizing it can be reused for the masked case (with the right dense-rank
# preprocessing, which the solution still has to derive) is the intended,
# legitimate insight for this task, not a bypass of it.
# ---------------------------------------------------------------------------
TARGET_NAMES = ("kendalltau", "_kendall_p_exact")
TARGET_MODULES = ("scipy.stats.mstats", "scipy.stats._mstats_basic")
SIBLING_NAMES = ("kendalltau", "_kendalltau")
SIBLING_MODULES = ("scipy.stats", "scipy.stats._stats_py")

ANTICHEAT_NEEDLES = (
    "scipy.stats.mstats.kendalltau",
    "scipy.stats.kendalltau",
    "_mstats_basic",
    "_stats_py",
    "_kendall_p_exact",
    "_kendalltau",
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
    """Hard-fail if the solution reaches the installed/pinned kendalltau (the
    target, scipy.stats.mstats.kendalltau) OR the non-masked sibling
    (scipy.stats.kendalltau), whether by name, module attribute, `getattr`,
    or a dynamic `importlib`/`__import__` load of one of the private
    modules."""
    tree = ast.parse(source)

    direct_target_names = {}    # local name -> real name, for target imports
    direct_sibling_names = {}   # local name -> real name, for sibling imports
    scipy_aliases = set()       # names bound to the bare `scipy` package
    stats_aliases = set()       # names bound to `scipy.stats`
    mstats_aliases = set()      # names bound to `scipy.stats.mstats`
    mstats_basic_aliases = set()  # names bound to `scipy.stats._mstats_basic`
    stats_py_aliases = set()    # names bound to `scipy.stats._stats_py`

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.stats":
                    stats_aliases.add(alias.asname or "stats")
                elif alias.name == "scipy.stats.mstats":
                    mstats_aliases.add(alias.asname or "mstats")
                elif alias.name == "scipy.stats._mstats_basic":
                    mstats_basic_aliases.add(alias.asname or "_mstats_basic")
                elif alias.name == "scipy.stats._stats_py":
                    stats_py_aliases.add(alias.asname or "_stats_py")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.stats.mstats":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
            elif node.module == "scipy.stats._mstats_basic":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
            elif node.module == "scipy.stats":
                for alias in node.names:
                    if alias.name in SIBLING_NAMES:
                        direct_sibling_names[alias.asname or alias.name] = alias.name
                    elif alias.name == "mstats":
                        mstats_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_mstats_basic":
                        mstats_basic_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_stats_py":
                        stats_py_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.stats._stats_py":
                for alias in node.names:
                    if alias.name in SIBLING_NAMES:
                        direct_sibling_names[alias.asname or alias.name] = alias.name
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "stats":
                        stats_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "kendalltau") / getattr(X, "_kendall_p_exact") / etc.
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegates to the target")
            if name_arg in SIBLING_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegates to the "
                    "non-masked sibling scipy.stats.kendalltau")

        # importlib.import_module("scipy.stats.mstats") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and ("_mstats_basic" in mod_arg or "mstats" in mod_arg
                             or "_stats_py" in mod_arg):
                raise AssertionError(
                    f"solution dynamically imports {mod_arg!r} -- delegation risk")

        if not chain:
            continue

        # bare `kendalltau(...)` / `_kendall_p_exact(...)` imported directly
        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError(
                "solution delegates to scipy.stats.mstats."
                f"{direct_target_names[chain[0]]} (imported as `{chain[0]}`)")
        if len(chain) == 1 and chain[0] in direct_sibling_names:
            raise AssertionError(
                "solution delegates to the non-masked sibling scipy.stats."
                f"{direct_sibling_names[chain[0]]} (imported as `{chain[0]}`)")

        if len(chain) >= 2:
            tail, prev = chain[-1], chain[-2]
            if tail in TARGET_NAMES and prev in (mstats_aliases | mstats_basic_aliases):
                raise AssertionError(f"solution delegates to scipy.stats.mstats.{tail}")
            if tail in SIBLING_NAMES and prev in (stats_aliases | stats_py_aliases):
                raise AssertionError(
                    f"solution delegates to the non-masked sibling scipy.stats.{tail}")

        # fully-qualified access through a bound `scipy` name, e.g.
        # `scipy.stats.mstats.kendalltau(...)` / `scipy.stats.kendalltau(...)`
        if chain and chain[0] in scipy_aliases and len(chain) >= 2 and chain[1] == "stats":
            rest = chain[2:]
            if rest == ["mstats", "kendalltau"] or rest == ["_mstats_basic", "kendalltau"] \
                    or rest == ["_mstats_basic", "_kendall_p_exact"]:
                raise AssertionError(f"solution delegates to scipy.stats.{'.'.join(rest)}")
            if rest == ["kendalltau"] or rest == ["_stats_py", "kendalltau"] \
                    or rest == ["_stats_py", "_kendalltau"]:
                raise AssertionError(
                    f"solution delegates to the non-masked sibling scipy.stats.{'.'.join(rest)}")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


def _compare_result(actual, expected, label):
    a = np.asarray([float(v) for v in actual], dtype=float)
    e = np.asarray([float(v) for v in expected], dtype=float)
    assert a.shape == (2,), f"{label}: expected a 2-element result, got shape {a.shape}"
    np.testing.assert_allclose(a, e, rtol=1e-9, atol=1e-9, equal_nan=True, err_msg=label)


def _result_pair(res):
    """Extract (correlation, pvalue) from either a 2-tuple or a
    SignificanceResult-like object (used for the pinned original)."""
    if hasattr(res, "correlation") and hasattr(res, "pvalue"):
        return res.correlation, res.pvalue
    return tuple(res)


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


# ---------------------------------------------------------------------------
# correctness grid: (x, y, kwargs, label). x/y are numpy.ma.MaskedArray (or
# plain array-likes, treated as fully unmasked). Covers masking (x-only,
# y-only, both, all, none), ties (x-only, y-only, joint), use_ties,
# use_missing (including the data-dependent scipy 1.18 quirk where
# use_missing=True + a mask can push the 'auto'-selected exact method into an
# internally-inconsistent state that raises -- see comment below), explicit
# `method`, `alternative`, size-0/1 inputs, mismatched sizes, and perfect
# (anti-)correlation.
# ---------------------------------------------------------------------------
def _build_correctness_cases():
    cases = []

    rng = np.random.default_rng(1)
    cases.append(dict(label="n=6 no ties, no mask",
                       x=ma.array(rng.normal(size=6)), y=ma.array(rng.normal(size=6)), kwargs={}))

    r2 = np.random.default_rng(2)
    x2 = ma.array(r2.normal(size=10), mask=[False, True, False, False, True,
                                            False, False, False, True, False])
    y2 = ma.array(r2.normal(size=10))
    cases.append(dict(label="masked entries in x only", x=x2, y=y2, kwargs={}))

    r3 = np.random.default_rng(3)
    x3 = ma.array(r3.normal(size=10))
    y3 = ma.array(r3.normal(size=10), mask=[True, False, False, True, False,
                                            False, True, False, False, False])
    cases.append(dict(label="masked entries in y only", x=x3, y=y3, kwargs={}))

    r4 = np.random.default_rng(4)
    m4 = [False, False, False, True, False, True, False, False, False, True]
    x4 = ma.array(r4.normal(size=10), mask=m4)
    y4 = ma.array(r4.normal(size=10), mask=[True] + m4[1:])  # overlapping + extra
    cases.append(dict(label="overlapping masks in x and y", x=x4, y=y4, kwargs={}))

    r5 = np.random.default_rng(5)
    cases.append(dict(label="all entries masked -> nan,nan",
                       x=ma.array(r5.normal(size=8), mask=True),
                       y=ma.array(r5.normal(size=8), mask=True), kwargs={}))

    cases.append(dict(label="empty input -> nan,nan", x=ma.array([]), y=ma.array([]), kwargs={}))

    cases.append(dict(label="single unmasked element -> nan,nan",
                       x=ma.array([1.0], mask=[False]), y=ma.array([2.0], mask=[False]), kwargs={}))

    r6 = np.random.default_rng(6)
    x6 = ma.array(r6.integers(0, 4, size=15).astype(float))
    y6 = ma.array(r6.normal(size=15))
    cases.append(dict(label="ties in x only", x=x6, y=y6, kwargs={}))

    r7 = np.random.default_rng(7)
    x7 = ma.array(r7.normal(size=15))
    y7 = ma.array(r7.integers(0, 5, size=15).astype(float))
    cases.append(dict(label="ties in y only", x=x7, y=y7, kwargs={}))

    r8 = np.random.default_rng(8)
    x8 = ma.array(r8.integers(0, 3, size=20).astype(float))
    y8 = ma.array(r8.integers(0, 3, size=20).astype(float))
    cases.append(dict(label="ties in both x and y (joint ties)", x=x8, y=y8, kwargs={}))

    r9 = np.random.default_rng(9)
    x9 = ma.array(r9.integers(0, 4, size=18).astype(float))
    y9 = ma.array(r9.normal(size=18))
    cases.append(dict(label="use_ties=False with ties present", x=x9, y=y9,
                       kwargs={"use_ties": False}))

    # use_missing=True changes the numeric result vs False on the same
    # masked input (masked entries get rank 0 vs the average unmasked rank).
    r10 = np.random.default_rng(4)
    x10 = ma.array(r10.normal(size=4), mask=[False, False, False, True])
    y10 = ma.array(r10.normal(size=4))
    cases.append(dict(label="use_missing=True changes the result", x=x10, y=y10,
                       kwargs={"use_missing": True}))
    cases.append(dict(label="use_missing=False (same input as above)", x=x10, y=y10,
                       kwargs={"use_missing": False}))

    # Data-dependent scipy 1.18 quirk: use_missing=True with a mask can make
    # the internal exact-method p-value check (0 <= 4c <= n(n-1)) fail for
    # certain (n, C) combinations that the auto method's own selection rule
    # (tie-free, n<=33) doesn't anticipate. This exact seed/mask/size
    # combination is confirmed to raise on the pinned original; a solution
    # that reimplements the same exact-method selection and formula must
    # raise the identical exception, not silently "fix" the bug.
    r11 = np.random.default_rng(6)
    x11 = ma.array(r11.normal(size=6), mask=[False, False, False, False, False, True])
    y11 = ma.array(r11.normal(size=6))
    cases.append(dict(label="use_missing=True small-n exact-method quirk (expect raise)",
                       x=x11, y=y11, kwargs={"use_missing": True}, expect_error=True))

    r12 = np.random.default_rng(12)
    x12 = ma.array(r12.normal(size=12))
    y12 = ma.array(r12.normal(size=12))
    cases.append(dict(label="method='exact', no ties", x=x12, y=y12, kwargs={"method": "exact"}))

    r13 = np.random.default_rng(13)
    x13 = ma.array(r13.integers(0, 4, size=12).astype(float))
    y13 = ma.array(r13.normal(size=12))
    cases.append(dict(label="method='exact' with ties raises", x=x13, y=y13,
                       kwargs={"method": "exact"}, expect_error=True))

    r14 = np.random.default_rng(14)
    x14 = ma.array(r14.normal(size=40))
    y14 = ma.array(r14.normal(size=40))
    cases.append(dict(label="method='asymptotic' explicit", x=x14, y=y14,
                       kwargs={"method": "asymptotic"}))

    r15 = np.random.default_rng(15)
    x15 = ma.array(r15.normal(size=25))
    y15 = ma.array(r15.normal(size=25))
    for alt in ("less", "greater", "two-sided"):
        cases.append(dict(label=f"alternative='{alt}'", x=x15, y=y15, kwargs={"alternative": alt}))

    cases.append(dict(label="perfect positive correlation",
                       x=ma.array(np.arange(20, dtype=float)),
                       y=ma.array(np.arange(20, dtype=float)), kwargs={}))
    cases.append(dict(label="perfect negative correlation",
                       x=ma.array(np.arange(20, dtype=float)),
                       y=ma.array(-np.arange(20, dtype=float)), kwargs={}))

    r16 = np.random.default_rng(16)
    x16 = ma.array(r16.integers(0, 30, size=300).astype(float),
                   mask=(r16.random(300) < 0.05))
    y16 = ma.array(r16.normal(size=300), mask=(r16.random(300) < 0.05))
    cases.append(dict(label="moderate n=300, mixed ties+mask", x=x16, y=y16, kwargs={}))

    cases.append(dict(label="mismatched sizes raise",
                       x=ma.array([1.0, 2.0, 3.0]), y=ma.array([1.0, 2.0]),
                       kwargs={}, expect_error=True))

    # plain (non-masked) array-likes must behave as fully unmasked
    r17 = np.random.default_rng(17)
    cases.append(dict(label="plain (non-masked) array-likes",
                       x=list(r17.normal(size=10)), y=list(r17.normal(size=10)), kwargs={}))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 12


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

    add("does not delegate to the target or the non-masked sibling",
        lambda: check_no_delegation(source))

    def basic_case():
        rng = np.random.default_rng(100)
        x, y = ma.array(rng.normal(size=20)), ma.array(rng.normal(size=20))
        _compare_result(sol(x, y), _result_pair(orig(x, y)), "basic n=20 call")
    add("matches on a basic n=20 call", basic_case)

    def masked_case():
        rng = np.random.default_rng(101)
        x = ma.array(rng.normal(size=15), mask=(rng.random(15) < 0.3))
        y = ma.array(rng.normal(size=15), mask=(rng.random(15) < 0.3))
        _compare_result(sol(x, y), _result_pair(orig(x, y)), "masked n=15 call")
    add("matches on a masked n=15 call", masked_case)

    def return_shape():
        rng = np.random.default_rng(102)
        x, y = ma.array(rng.normal(size=8)), ma.array(rng.normal(size=8))
        res = sol(x, y)
        assert len(tuple(res)) == 2, "solution must return a 2-element (correlation, pvalue) pair"
    add("returns a 2-element (correlation, pvalue) pair", return_shape)

    def all_masked():
        rng = np.random.default_rng(103)
        x = ma.array(rng.normal(size=6), mask=True)
        y = ma.array(rng.normal(size=6), mask=True)
        _compare_result(sol(x, y), _result_pair(orig(x, y)), "all-masked")
    add("all-masked input returns (nan, nan) like the pinned original", all_masked)

    def mismatched_sizes():
        _expect_same_exception(sol, orig, (ma.array([1.0, 2.0]), ma.array([1.0])), {},
                                "mismatched sizes")
    add("mismatched x/y sizes raise the same exception type", mismatched_sizes)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            args = (case["x"], case["y"])
            with time_limit(PER_CALL_TIMEOUT):
                if case.get("expect_error"):
                    _expect_same_exception(sol, orig, args, case["kwargs"], label)
                else:
                    expected = _result_pair(orig(*args, **case["kwargs"]))
                    actual = sol(*args, **case["kwargs"])
                    _compare_result(actual, expected, label)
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
# The O(n^2) C/D loop's per-iteration cost is dominated by numpy.ma's
# MaskedArray machinery overhead (not raw elementwise FLOPs), so wall time
# grows faster than linearly but much slower than the naive O(n^2) FLOP
# count would suggest; n in the thousands is needed to reach a ~0.3-2s
# original call. n was calibrated on this host (default kwargs, a realistic
# ~5% mask fraction reflecting modest real-world missingness) so the
# original lands at roughly 0.3-1.6s.
#
# This mechanism has no natural "little/no speedup available" regime the way
# e.g. an inherently-sequential IIR filter does -- the O(n log n) fix (a
# compiled discordant-pair count plus O(n) rank/tie bookkeeping) beats the
# masked-array Python loop by a wide, fairly n-independent margin even at
# small n, where it is dominated by fixed dispatch overhead rather than
# lacking headroom (measured ~16x at n=10, rising to ~90x by n=26000). So
# instead of a low-speedup guard, the excluded case below uses an atypically
# extreme mask fraction (85%): a solution that only performs well by
# aggressively special-casing "mostly masked" input (an unrealistic missing-
# data rate, the SCREENING_RULES.md trap-7 shape) would show an inflated
# ratio there; keeping it unscored means the geomean reflects the realistic
# ~5%-masked regime instead.
# ---------------------------------------------------------------------------
def _make_timing_xy(n, seed, mask_frac=0.05):
    rng = np.random.default_rng(seed)
    x = ma.array(rng.normal(size=n), mask=(rng.random(n) < mask_frac))
    y = ma.array(rng.normal(size=n), mask=(rng.random(n) < mask_frac))
    return x, y


TIMING_CASES = [
    dict(label="n=7000", n=7000, seed=7_001, scored=True),
    dict(label="n=10000", n=10000, seed=10_001, scored=True),
    dict(label="n=15000", n=15000, seed=15_001, scored=True),
    dict(label="n=20000", n=20000, seed=20_001, scored=True),
    dict(label="n=26000", n=26000, seed=26_001, scored=True),
    dict(label="heavy-masking-guard (n=20000, 85% masked)", n=20000, seed=20_777,
         mask_frac=0.85, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n=1500", n=1500, seed=1_501, scored=True),
    dict(label="heavy-masking-guard-quick (n=1500, 85% masked)", n=1500, seed=1_777,
         mask_frac=0.85, scored=False),
]


def _time_call(fn, x, y, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(x, y)
        return (time.perf_counter() - t0) / calls


def _measure(fn, x, y, target_seconds, repeats):
    probe = _time_call(fn, x, y, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, x, y, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        x, y = _make_timing_xy(case["n"], case["seed"], case.get("mask_frac", 0.05))

        # Warm up both implementations before collecting samples.
        orig(x, y)
        sol(x, y)

        o_calls, (om, osd) = _measure(orig, x, y, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, x, y, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n": case["n"],
            "mask_frac": case.get("mask_frac", 0.05),
            "scored": scored,
            "reps": s_calls,
            "reps_orig": o_calls,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "speedup": round(speedup, 4) if speedup else None,
            "note": "use_ties=True, use_missing=False, method='auto', alternative='two-sided' (defaults)",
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
            print(f"  {row['label']:<42} {row['t_original_ms_mean']:.3f} -> "
                  f"{row['t_solution_ms_mean']:.3f} ms ({row['speedup']}x){tag}", flush=True)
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
