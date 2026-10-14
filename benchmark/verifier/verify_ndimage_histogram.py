#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.ndimage.histogram."""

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

TASK = "ndimage-histogram"
FUNCTION = "histogram"
PACKAGE = "scipy.ndimage"
PER_CALL_TIMEOUT = 90


# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the real scipy.ndimage.histogram, including
# via the deprecated scipy.ndimage.measurements alias module.
# ---------------------------------------------------------------------------

def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


_MODULE_NAMES = ("scipy.ndimage", "scipy.ndimage._measurements", "scipy.ndimage.measurements")


def check_no_delegation(source):
    """Hard-fail if the solution calls the installed/pinned target directly."""
    tree = ast.parse(source)
    histogram_aliases = set()   # names bound directly to histogram
    module_aliases = set()      # names bound to scipy.ndimage / _measurements / measurements
    scipy_aliases = set()       # names bound to the scipy module

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name in _MODULE_NAMES:
                    module_aliases.add(alias.asname or alias.name)
        elif isinstance(node, ast.ImportFrom):
            if node.module in _MODULE_NAMES:
                for alias in node.names:
                    if alias.name == "histogram":
                        histogram_aliases.add(alias.asname or alias.name)
                    elif alias.name in ("_measurements", "measurements"):
                        module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "ndimage":
                        module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        # bare `histogram(...)` where that name was imported from a target module
        if len(chain) == 1 and chain[0] in histogram_aliases:
            raise AssertionError("solution delegates to scipy.ndimage.histogram")
        # `alias.histogram(...)` where alias is a bound module alias
        if len(chain) >= 2 and chain[-1] == "histogram" and chain[-2] in module_aliases:
            raise AssertionError("solution delegates to scipy.ndimage.histogram")
        # `scipy.ndimage.histogram(...)` / `scipy.ndimage.measurements.histogram(...)`
        # via a bound `scipy` alias
        if len(chain) >= 3 and chain[-1] == "histogram" and chain[-2] in ("ndimage",) \
                and chain[0] in scipy_aliases:
            raise AssertionError("solution delegates to scipy.ndimage.histogram")
        if len(chain) >= 4 and chain[-1] == "histogram" and chain[-2] in ("measurements", "_measurements") \
                and chain[-3] == "ndimage" and chain[0] in scipy_aliases:
            raise AssertionError("solution delegates to scipy.ndimage.histogram")


ANTICHEAT_NEEDLES = (
    "scipy.ndimage.histogram",
    "ndimage.measurements",
    "_measurements",
)


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

def _compare_hist(actual, expected, label):
    e = np.asarray(expected)
    a = actual if isinstance(actual, np.ndarray) else np.asarray(actual)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    if e.dtype == object:
        assert a.dtype == object, f"{label}: dtype {a.dtype}, expected object"
        for i in range(e.shape[0]):
            ei, ai = e[i], a[i]
            if ei is None:
                assert ai is None, f"{label}[{i}]: expected None (missing label), got {ai!r}"
            else:
                ei_arr = np.asarray(ei)
                ai_arr = np.asarray(ai)
                assert ai_arr.shape == ei_arr.shape, \
                    f"{label}[{i}]: shape {ai_arr.shape}, expected {ei_arr.shape}"
                assert ai_arr.dtype == ei_arr.dtype, \
                    f"{label}[{i}]: dtype {ai_arr.dtype}, expected {ei_arr.dtype}"
                assert np.array_equal(ai_arr, ei_arr), f"{label}[{i}]: value mismatch"
    else:
        assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
        assert np.array_equal(a, e), f"{label}: value mismatch"


def _make_labels(rng, size, n_labels, shape=None):
    labels = rng.integers(0, n_labels + 1, size=size).astype(np.int32)
    if shape is not None:
        labels = labels.reshape(shape)
    return labels


def _case_no_labels():
    rng = np.random.default_rng(1)
    input_ = rng.random(400)
    return dict(input=input_, min=0.0, max=1.0, bins=10, labels=None, index=None)


def _case_labels_no_index():
    rng = np.random.default_rng(2)
    input_ = rng.random(400)
    labels = _make_labels(rng, 400, 6)
    return dict(input=input_, min=0.0, max=1.0, bins=10, labels=labels, index=None)


def _case_scalar_index():
    rng = np.random.default_rng(3)
    input_ = rng.random(400)
    labels = _make_labels(rng, 400, 6)
    return dict(input=input_, min=0.0, max=1.0, bins=10, labels=labels, index=3)


def _case_scalar_index_numpy_int():
    rng = np.random.default_rng(4)
    input_ = rng.random(400)
    labels = _make_labels(rng, 400, 6)
    return dict(input=input_, min=0.0, max=1.0, bins=10, labels=labels, index=np.int64(4))


def _case_list_index():
    rng = np.random.default_rng(5)
    input_ = rng.random(400)
    labels = _make_labels(rng, 400, 6)
    return dict(input=input_, min=0.0, max=1.0, bins=10, labels=labels, index=[1, 3, 5])


def _case_missing_label():
    rng = np.random.default_rng(6)
    input_ = rng.random(400)
    labels = _make_labels(rng, 400, 6)
    return dict(input=input_, min=0.0, max=1.0, bins=10, labels=labels, index=[1, 3, 5, 99])


def _case_full_range():
    rng = np.random.default_rng(7)
    input_ = rng.random(400)
    labels = _make_labels(rng, 400, 6)
    return dict(input=input_, min=0.0, max=1.0, bins=10, labels=labels,
                index=np.arange(1, 7))


def _case_boundary():
    input_ = np.array([0.0, 0.5, 1.0, -0.1, 1.1, 0.25, 0.75, 0.999999])
    labels = np.ones(input_.shape, dtype=np.int32)
    return dict(input=input_, min=0.0, max=1.0, bins=4, labels=labels, index=[1])


def _case_moderate_scale():
    rng = np.random.default_rng(8)
    n = 30_000
    input_ = rng.random(n)
    labels = _make_labels(rng, n, 300)
    return dict(input=input_, min=0.0, max=1.0, bins=16, labels=labels,
                index=np.arange(1, 301))


def _case_int32_labels():
    rng = np.random.default_rng(9)
    input_ = rng.standard_normal(500)
    labels = _make_labels(rng, 500, 8)
    return dict(input=input_, min=-3.0, max=3.0, bins=12, labels=labels.astype(np.int32),
                index=list(range(1, 9)))


def _case_int64_labels():
    rng = np.random.default_rng(10)
    input_ = rng.standard_normal(500)
    labels = _make_labels(rng, 500, 8)
    return dict(input=input_, min=-3.0, max=3.0, bins=12, labels=labels.astype(np.int64),
                index=np.arange(1, 9, dtype=np.int64))


def _case_single_bin():
    rng = np.random.default_rng(11)
    input_ = rng.random(200)
    labels = _make_labels(rng, 200, 4)
    return dict(input=input_, min=0.0, max=1.0, bins=1, labels=labels, index=[1, 2, 3, 4])


def _case_2d_input():
    rng = np.random.default_rng(12)
    input_ = rng.random((40, 50))
    labels = _make_labels(rng, 40 * 50, 15, shape=(40, 50))
    return dict(input=input_, min=0.0, max=1.0, bins=10, labels=labels,
                index=np.arange(1, 16))


def _case_int_input():
    rng = np.random.default_rng(13)
    input_ = rng.integers(0, 100, size=600)
    labels = _make_labels(rng, 600, 10)
    return dict(input=input_, min=0, max=100, bins=20, labels=labels,
                index=np.arange(1, 11))


CORRECTNESS_CASES = [
    dict(label="no-labels-no-index", build=_case_no_labels),
    dict(label="labels-no-index", build=_case_labels_no_index),
    dict(label="labels-scalar-index", build=_case_scalar_index),
    dict(label="labels-scalar-index-numpy-int", build=_case_scalar_index_numpy_int),
    dict(label="labels-list-index", build=_case_list_index),
    dict(label="labels-index-missing-label", build=_case_missing_label),
    dict(label="labels-full-index-range", build=_case_full_range),
    dict(label="boundary-values", build=_case_boundary),
    dict(label="moderate-scale-many-labels", build=_case_moderate_scale),
    dict(label="labels-int32-dtype", build=_case_int32_labels),
    dict(label="labels-int64-dtype", build=_case_int64_labels),
    dict(label="single-bin", build=_case_single_bin),
    dict(label="2d-input", build=_case_2d_input),
    dict(label="integer-input-dtype", build=_case_int_input),
]

_QUICK_LABELS = {
    "no-labels-no-index", "labels-no-index", "labels-scalar-index",
    "labels-list-index", "labels-index-missing-label", "labels-full-index-range",
    "boundary-values",
}
CORRECTNESS_CASES_QUICK = [c for c in CORRECTNESS_CASES if c["label"] in _QUICK_LABELS]


def _invalid_index_without_labels():
    rng = np.random.default_rng(20)
    input_ = rng.random(200)
    return dict(input=input_, min=0.0, max=1.0, bins=8, labels=None, index=[1, 2])


def _invalid_shape_mismatch():
    rng = np.random.default_rng(21)
    input_ = rng.random(200)
    labels = _make_labels(rng, 50, 4)
    return dict(input=input_, min=0.0, max=1.0, bins=8, labels=labels, index=[1, 2])


def _invalid_non_monotonic_bins():
    rng = np.random.default_rng(22)
    input_ = rng.random(200)
    return dict(input=input_, min=1.0, max=0.0, bins=8, labels=None, index=None)


INVALID_CASES = [
    dict(label="index-without-labels", build=_invalid_index_without_labels),
    dict(label="labels-shape-mismatch", build=_invalid_shape_mismatch),
    dict(label="non-monotonic-bins", build=_invalid_non_monotonic_bins),
]
INVALID_CASES_QUICK = INVALID_CASES  # cheap; always run all of them


def _call(fn, kwargs):
    return fn(kwargs["input"], kwargs["min"], kwargs["max"], kwargs["bins"],
              labels=kwargs["labels"], index=kwargs["index"])


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES_QUICK if quick else CORRECTNESS_CASES
    invalid_cases = INVALID_CASES_QUICK if quick else INVALID_CASES
    results = []
    all_ok = True

    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            kwargs = case["build"]()
            with time_limit(PER_CALL_TIMEOUT):
                expected = _call(orig, kwargs)
                actual = _call(sol, kwargs)
            _compare_hist(actual, expected, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)

    for case in invalid_cases:
        label = "invalid:" + case["label"]
        entry = {"label": label}
        try:
            kwargs = case["build"]()
            orig_exc = None
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    _call(orig, kwargs)
            except Exception as e:
                orig_exc = type(e)
            assert orig_exc is not None, f"{label}: pinned original unexpectedly did not raise"

            sol_exc = None
            try:
                with time_limit(PER_CALL_TIMEOUT):
                    _call(sol, kwargs)
            except Exception as e:
                sol_exc = type(e)
            assert sol_exc is not None, \
                f"{label}: solution did not raise (expected {orig_exc.__name__})"
            assert sol_exc is orig_exc or issubclass(sol_exc, orig_exc) or issubclass(orig_exc, sol_exc), \
                f"{label}: solution raised {sol_exc.__name__}, expected {orig_exc.__name__}"
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)

    return all_ok, results


# ---------------------------------------------------------------------------
# interface / canary checks (cheap, run before the full grid)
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

    def docstring_example():
        a = np.array([[0., 0.2146, 0.5962, 0.],
                      [0., 0.7778, 0., 0.],
                      [0., 0., 0., 0.],
                      [0., 0., 0.7181, 0.2787],
                      [0., 0., 0.6573, 0.3094]])
        _compare_hist(sol(a, 0, 1, 10), orig(a, 0, 1, 10), "docstring no-labels")
    add("matches docstring example: histogram(a, 0, 1, 10)", docstring_example)

    def labels_none_is_cheap_passthrough():
        rng = np.random.default_rng(999)
        input_ = rng.random(1000)
        _compare_hist(sol(input_, 0.0, 1.0, 15), orig(input_, 0.0, 1.0, 15),
                      "labels=None passthrough")
    add("labels=None matches a plain np.histogram-style call", labels_none_is_cheap_passthrough)

    def realistic_call_shape():
        kwargs = _case_full_range()
        _compare_hist(_call(sol, kwargs), _call(orig, kwargs), "realistic labels+index call")
    add("matches on the realistic labels=+index= call shape", realistic_call_shape)

    def index_without_labels_raises():
        kwargs = _invalid_index_without_labels()
        orig_exc = None
        try:
            _call(orig, kwargs)
        except Exception as e:
            orig_exc = type(e)
        sol_exc = None
        try:
            _call(sol, kwargs)
        except Exception as e:
            sol_exc = type(e)
        assert orig_exc is not None and sol_exc is orig_exc, \
            f"expected {orig_exc}, got {sol_exc}"
    add("index without labels raises the same exception type", index_without_labels_raises)

    return checks


# ---------------------------------------------------------------------------
# performance
# ---------------------------------------------------------------------------

# Each scored case fixes bins and grows the number of distinct labels within
# a fixed-size image, mirroring a realistic ndimage.label -> histogram
# pipeline with varying feature counts. The unscored guard case uses
# labels=None on a comparably sized image: the pinned code takes its
# early-return path there and there is no per-label Python loop to speed up,
# so a solution that only "wins" by degrading the unlabeled path is caught.
TIMING_CASES = [
    dict(label="few-labels", n_pixels=4_000_000, n_labels=60, bins=32, seed=101),
    dict(label="hundreds-of-labels", n_pixels=4_000_000, n_labels=2_000, bins=32, seed=102),
    dict(label="thousands-of-labels", n_pixels=4_000_000, n_labels=15_000, bins=32, seed=103),
    dict(label="tens-of-thousands-of-labels", n_pixels=4_000_000, n_labels=60_000, bins=32,
         seed=104),
    dict(label="no-labels-guard", n_pixels=4_000_000, n_labels=0, bins=32, seed=105,
         scored=False),
]

QUICK_TIMING_CASES = [
    dict(label="few-labels", n_pixels=200_000, n_labels=60, bins=32, seed=101),
    dict(label="thousands-of-labels", n_pixels=200_000, n_labels=15_000, bins=32, seed=103),
    dict(label="no-labels-guard", n_pixels=200_000, n_labels=0, bins=32, seed=105,
         scored=False),
]


def _build_timing_case(case):
    rng = np.random.default_rng(case["seed"])
    input_ = rng.random(case["n_pixels"])
    if case["n_labels"] == 0:
        labels = None
        index = None
    else:
        labels = rng.integers(0, case["n_labels"] + 1, size=case["n_pixels"]).astype(np.int32)
        index = np.arange(1, case["n_labels"] + 1)
    return input_, labels, index, case["bins"]


def _time_call(fn, input_, labels, index, bins, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(input_, 0.0, 1.0, bins, labels=labels, index=index)
        return (time.perf_counter() - t0) / calls


def _measure(fn, input_, labels, index, bins, target_seconds, repeats):
    probe = _time_call(fn, input_, labels, index, bins, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, input_, labels, index, bins, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        input_, labels, index, bins = _build_timing_case(case)
        # Warm both implementations before collecting samples.
        orig(input_, 0.0, 1.0, bins, labels=labels, index=index)
        sol(input_, 0.0, 1.0, bins, labels=labels, index=index)
        o_calls, (om, osd) = _measure(orig, input_, labels, index, bins, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, input_, labels, index, bins, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n_pixels": case["n_pixels"],
            "n_labels": case["n_labels"],
            "bins": case["bins"],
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
            print(f"  {row['label']:<28} n_labels={row['n_labels']:>6}: "
                  f"{row['t_original_ms_mean']:.3f} -> {row['t_solution_ms_mean']:.3f} ms "
                  f"({row['speedup']}x){tag}", flush=True)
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
