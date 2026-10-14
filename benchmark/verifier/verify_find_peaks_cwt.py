#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.find_peaks_cwt."""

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

TASK = "find-peaks-cwt"
FUNCTION = "find_peaks_cwt"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed find_peaks_cwt AND to its
# private helpers (_filter_ridge_lines / _identify_ridge_lines /
# _boolrelextrema) -- those three functions together with the wavelet
# convolution step ARE the algorithm this task asks the solution to
# reimplement, so pulling them from the installed scipy is delegation by
# another name. Using scipy.signal._wavelets (_cwt/_ricker), scipy.signal's
# convolution functions, scipy.stats.scoreatpercentile, or any other ordinary
# NumPy/SciPy primitive is explicitly allowed (see PROMPT.md).
# ---------------------------------------------------------------------------
TARGET_NAMES = ("find_peaks_cwt", "_filter_ridge_lines",
                "_identify_ridge_lines", "_boolrelextrema")
PEAK_FINDING_MODULES = ("scipy.signal", "scipy.signal._peak_finding")

ANTICHEAT_NEEDLES = (
    "scipy.signal.find_peaks_cwt",
    "_peak_finding",
    "_filter_ridge_lines",
    "_identify_ridge_lines",
    "_boolrelextrema",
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
    """Hard-fail if the solution reaches the installed/pinned find_peaks_cwt
    implementation, whether by name, by module attribute, by `getattr`, or by
    a dynamic `importlib`/`__import__` load of the private module."""
    tree = ast.parse(source)

    direct_target_names = {}      # local name -> real TARGET_NAME it is bound to
    signal_module_aliases = set()     # local names bound to the scipy.signal module
    peak_finding_module_aliases = set()  # local names bound to scipy.signal._peak_finding
    scipy_aliases = set()         # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.signal":
                    signal_module_aliases.add(alias.asname or "signal")
                elif alias.name == "scipy.signal._peak_finding":
                    peak_finding_module_aliases.add(alias.asname or "_peak_finding")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.signal":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
                    elif alias.name == "_peak_finding":
                        peak_finding_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.signal._peak_finding":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "signal":
                        signal_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "find_peaks_cwt") / getattr(X, "_filter_ridge_lines") ...
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegation")

        # importlib.import_module("scipy.signal._peak_finding") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and "_peak_finding" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.signal._peak_finding -- delegation")

        if not chain:
            continue

        # bare `find_peaks_cwt(...)` (etc.) where that name was imported directly
        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError(
                f"solution delegates to scipy.signal.{direct_target_names[chain[0]]}"
                f" (imported as `{chain[0]}`)")

        # `alias.find_peaks_cwt(...)` where alias is scipy.signal or the private module
        if len(chain) >= 2 and chain[-1] in TARGET_NAMES and (
            chain[-2] in signal_module_aliases or chain[-2] in peak_finding_module_aliases
        ):
            raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")

        # `scipy.signal.find_peaks_cwt(...)` / `scipy.signal._peak_finding.X(...)`
        # via a bound `scipy` alias
        if chain[0] in scipy_aliases:
            if len(chain) >= 3 and chain[1] == "signal" and chain[-1] in TARGET_NAMES:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


def _compare_outputs(actual, expected, label):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    assert np.array_equal(a, e), f"{label}: value mismatch: {a} != {e}"


def _expect_same_exception(sol, orig, kwargs, label):
    def _raised(fn):
        try:
            fn(**kwargs)
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(orig)
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(sol)
    assert sol_exc is orig_exc, f"{label}: solution raised {sol_exc}, expected {orig_exc}"


# ---------------------------------------------------------------------------
# synthetic signal builder shared by correctness cases and timing cases:
# Gaussian bumps of random width/amplitude on a noisy baseline. This is a
# defensible "realistic" peak-detection input (not shaped to flatter a
# particular mechanism).
# ---------------------------------------------------------------------------
def _make_signal(n, npeaks, seed, noise_scale=0.1):
    rng = np.random.default_rng(seed)
    x = np.arange(n)
    vec = rng.normal(scale=noise_scale, size=n)
    npeaks = min(npeaks, n) if n > 0 else 0
    if npeaks > 0:
        centers = rng.choice(n, size=npeaks, replace=False)
        for c in centers:
            width = rng.uniform(3, 8)
            amp = rng.uniform(3, 8)
            vec += amp * np.exp(-0.5 * ((x - c) / width) ** 2)
    return vec


def _box_wavelet(points, width):
    """A deliberately non-Ricker wavelet, to check the solution doesn't
    hardcode the default. Normalized boxcar; ignores `width`'s exact shape
    but still varies with it through `points` (set by the caller)."""
    return np.ones(points) / points


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------
def _build_correctness_cases():
    cases = []

    xs_doc = np.arange(0, np.pi, 0.05)
    data_doc = np.sin(xs_doc)
    cases.append(dict(label="docstring example: sin(x), widths=1..9",
                       vector=data_doc, widths=np.arange(1, 10), kwargs={}))

    cases.append(dict(label="flat signal -> empty float64 result",
                       vector=np.zeros(50), widths=np.arange(1, 10), kwargs={}))

    cases.append(dict(label="n=1 vector -> empty result",
                       vector=np.array([1.0]), widths=np.arange(1, 3), kwargs={}))

    cases.append(dict(label="empty vector raises", vector=np.array([]),
                       widths=np.arange(1, 3), kwargs={}, expect_error=True))

    cases.append(dict(label="scalar (non-array) widths",
                       vector=data_doc, widths=3, kwargs={}))

    cases.append(dict(label="custom (non-Ricker) wavelet callable",
                       vector=_make_signal(200, 3, seed=1101), widths=np.arange(2, 12),
                       kwargs={"wavelet": _box_wavelet}))

    cases.append(dict(label="small synthetic signal, n=300",
                       vector=_make_signal(300, 5, seed=300), widths=np.arange(1, 15),
                       kwargs={}))

    cases.append(dict(label="mid synthetic signal, n=2000, default kwargs",
                       vector=_make_signal(2000, 10, seed=2000), widths=np.arange(1, 31),
                       kwargs={}))

    cases.append(dict(
        label="explicit min_snr/noise_perc/window_size/min_length/gap_thresh",
        vector=_make_signal(1500, 8, seed=1501), widths=np.arange(1, 20),
        kwargs={"min_snr": 2.0, "noise_perc": 25, "window_size": 15,
                "min_length": 3, "gap_thresh": 4}))

    cases.append(dict(label="window_size larger than the whole signal",
                       vector=_make_signal(50, 3, seed=50), widths=np.arange(1, 5),
                       kwargs={"window_size": 500}))

    cases.append(dict(label="widths not starting at 1 (default gap_thresh)",
                       vector=_make_signal(800, 6, seed=801), widths=np.arange(5, 25),
                       kwargs={}))

    cases.append(dict(label="non-integer (float) widths",
                       vector=_make_signal(500, 4, seed=502),
                       widths=np.array([1.5, 2.7, 4.2, 6.9]), kwargs={}))

    cases.append(dict(label="explicit max_distances array",
                       vector=_make_signal(1200, 10, seed=1200), widths=np.arange(2, 22),
                       kwargs={"max_distances": np.full(20, 3.0)}))

    cases.append(dict(label="larger synthetic safety net, n=6000, default kwargs",
                       vector=_make_signal(6000, 24, seed=6000), widths=np.arange(1, 31),
                       kwargs={}))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 6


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
        xs = np.arange(0, np.pi, 0.05)
        data = np.sin(xs)
        widths = np.arange(1, 10)
        _compare_outputs(sol(data, widths), orig(data, widths), "docstring example")
    add("matches docstring example: sin(x) over [0,pi), widths=1..9", docstring_example)

    def flat_signal_empty_result():
        vec = np.zeros(50)
        widths = np.arange(1, 10)
        _compare_outputs(sol(vec, widths), orig(vec, widths), "flat signal (no peaks)")
    add("empty-result dtype/shape matches on a flat (no-peak) signal", flat_signal_empty_result)

    def empty_vector_raises():
        _expect_same_exception(sol, orig, {"vector": np.array([]), "widths": np.arange(1, 3)},
                                "empty vector")
    add("empty input vector raises the same exception type", empty_vector_raises)

    def scalar_widths():
        xs = np.arange(0, np.pi, 0.05)
        data = np.sin(xs)
        _compare_outputs(sol(data, 3), orig(data, 3), "scalar (non-array) widths")
    add("accepts a scalar (non-array) `widths` argument", scalar_widths)

    def custom_wavelet():
        vec = _make_signal(200, 3, seed=1101)
        widths = np.arange(2, 12)
        _compare_outputs(sol(vec, widths, wavelet=_box_wavelet),
                          orig(vec, widths, wavelet=_box_wavelet), "custom wavelet")
    add("respects a caller-supplied `wavelet` callable", custom_wavelet)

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
                if case.get("expect_error"):
                    _expect_same_exception(
                        sol, orig,
                        {"vector": case["vector"], "widths": case["widths"], **case["kwargs"]},
                        label)
                else:
                    expected = orig(case["vector"], case["widths"], **case["kwargs"])
                    actual = sol(case["vector"], case["widths"], **case["kwargs"])
                    _compare_outputs(actual, expected, label)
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
# All cases use default keyword arguments (only `vector` length and the
# `widths` range vary), since that's the realistic usage pattern -- see
# SCREENING_RULES.md trap 7. Signal lengths were calibrated on an idle host
# so the *original* call lands roughly in the 0.25-1.3s range per call; the
# geometric-mean speedup of a correct fast implementation lands just under
# 2x, climbing towards ~2x at the largest size, matching the measured
# best-case ceiling for this candidate (it is NOT a 10x+ task).
#
# The last case is an explicit, unscored regression guard: a much wider
# `widths` range relative to signal length shifts wall-clock cost away from
# the per-column noise-floor loop (this task's real bottleneck) towards the
# wavelet convolution and ridge-linking stages, so there is little headroom
# left there. A solution that only fixes the noise-floor loop and neglects
# (or breaks) the rest of the pipeline should not be able to game the score
# through this case; it is measured and reported but excluded from the
# geometric mean.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="n=14000", n=14000, widths_max=31, npeaks=56, seed=140_001, scored=True),
    dict(label="n=18000", n=18000, widths_max=31, npeaks=72, seed=180_001, scored=True),
    dict(label="n=23000", n=23000, widths_max=31, npeaks=92, seed=230_001, scored=True),
    dict(label="n=28000", n=28000, widths_max=31, npeaks=112, seed=280_001, scored=True),
    dict(label="n=34000", n=34000, widths_max=31, npeaks=136, seed=340_001, scored=True),
    dict(label="wide-widths-guard (n=4000, widths=1..999)", n=4000, widths_max=1000,
         npeaks=16, seed=400_777, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n=1500", n=1500, widths_max=31, npeaks=8, seed=150_001, scored=True),
    dict(label="wide-widths-guard-quick (n=400, widths=1..119)", n=400, widths_max=120,
         npeaks=3, seed=40_077, scored=False),
]


def _time_call(fn, vector, widths, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(vector, widths)
        return (time.perf_counter() - t0) / calls


def _measure(fn, vector, widths, target_seconds, repeats):
    probe = _time_call(fn, vector, widths, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, vector, widths, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        vector = _make_signal(case["n"], case["npeaks"], case["seed"])
        widths = np.arange(1, case["widths_max"])

        # Warm up both implementations before collecting samples.
        orig(vector, widths)
        sol(vector, widths)

        o_calls, (om, osd) = _measure(orig, vector, widths, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, vector, widths, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n": case["n"],
            "widths_max": case["widths_max"],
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
            print(f"  {row['label']:<40} {row['t_original_ms_mean']:.3f} -> "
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
