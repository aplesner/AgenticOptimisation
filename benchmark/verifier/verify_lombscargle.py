#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.lombscargle.

MECHANISM / DIFFICULTY NOTE (see PROMPT.md for what the solution is told):
this is the pool's clearest "compiled code would help" candidate. SciPy
1.18 rewrote lombscargle in pure Python/NumPy (there is no Cython path any
more, contrary to older assumptions/docs), and profiling shows the whole
achievable win here is a SINGLE numpy-level step: the pinned code computes
cos()/sin() of the full (Nx, Nf) matrix `freqst` twice -- once directly, and
again after subtracting a per-frequency phase `tau` -- when the second pair
can be gotten from the first via the angle-subtraction identity
(cos(a-b) = cos(a)cos(b) + sin(a)sin(b), and similarly for sin), using only
two *cheap* length-Nf cos/sin calls on `tau` plus elementwise array algebra
on the already-computed (Nx, Nf) coswt/sinwt. Naive and best both land at
this same ~1.5-1.6x ceiling -- it is SATURATING at the numpy level. A fused
sincos C kernel was separately microbenchmarked at a further ~1.3-1.5x
beyond this ceiling, but the benchmark contract here is a single
self-contained Python file with no compiled-extension escape hatch, so that
extra headroom is not reachable in this task. This task is the natural probe
for a future v2 contract that permits compiled extensions (e.g. a C
extension module, Cython, or a Torch/Numba kernel that a solution ships and
builds itself).

Because the margin is small, the scored grid uses cases long enough (each
pinned-original call ~0.3-0.9s on the reference host) that noise on a loaded
machine does not swamp the ~1.5x signal; see bench()'s cases and the
run-to-run variation reported in this file's header comment history / the
task's build report.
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
import warnings

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "lombscargle"
FUNCTION = "lombscargle"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 90

ANTICHEAT_NEEDLES = (
    "scipy.signal.lombscargle",
    "_spectral_py",
    "signal.lombscargle",
)


# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the installed/pinned lombscargle.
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
    ls_aliases = set()        # names bound directly to lombscargle
    signal_aliases = set()    # names bound to scipy.signal / _spectral_py
    scipy_aliases = set()     # names bound to plain `scipy`

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name in ("scipy.signal", "scipy.signal._spectral_py"):
                    signal_aliases.add(alias.asname or alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            if node.module in ("scipy.signal", "scipy.signal._spectral_py"):
                for alias in node.names:
                    if alias.name == "lombscargle":
                        ls_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_spectral_py":
                        signal_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "signal":
                        signal_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, ast.Constant) and arg.value == "lombscargle":
                raise AssertionError("solution recovers 'lombscargle' via getattr() -- delegation")
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        if len(chain) == 1 and chain[0] in ls_aliases:
            raise AssertionError("solution delegates to scipy.signal.lombscargle")
        if len(chain) >= 2 and chain[-1] == "lombscargle" and chain[-2] in signal_aliases:
            raise AssertionError("solution delegates to scipy.signal.lombscargle")
        if len(chain) >= 3 and chain[-1] == "lombscargle" and chain[-2] in ("signal", "_spectral_py") \
                and chain[0] in scipy_aliases:
            raise AssertionError("solution delegates to scipy.signal.lombscargle")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [n for n in ANTICHEAT_NEEDLES if n in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# calling convention: the pinned original's `precenter` defaults to an
# internal deprecation sentinel purely to control a warning; solutions use a
# plain bool default False instead (see PROMPT.md). This wraps both call
# styles so a single case definition can drive both.
# ---------------------------------------------------------------------------

def _call_orig(orig, x, y, freqs, precenter=False, **kwargs):
    if precenter:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
            return orig(x, y, freqs, precenter=True, **kwargs)
    return orig(x, y, freqs, **kwargs)


def _call_sol(sol, x, y, freqs, precenter=False, **kwargs):
    return sol(x, y, freqs, precenter=precenter, **kwargs)


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

def _uneven(nin, seed, window=200.0, freq=2.0, noise=0.15):
    rng = np.random.default_rng(seed)
    x = np.sort(rng.uniform(0, window, nin))
    y = np.cos(freq * x) + noise * rng.standard_normal(nin)
    return x, y


def _compare_outputs(actual, expected, label):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    if e.size == 0:
        return
    np.testing.assert_allclose(a, e, rtol=1e-7, atol=1e-9, err_msg=label)


def _expect_same_exception(sol, orig, x, y, freqs, kwargs, label):
    def _raised(fn, call):
        try:
            call(fn, x.copy(), y.copy(), freqs.copy(), **kwargs)
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(orig, _call_orig)
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(sol, _call_sol)
    assert sol_exc is not None, f"{label}: solution did not raise (expected {orig_exc.__name__})"
    assert sol_exc is orig_exc or issubclass(sol_exc, orig_exc) or issubclass(orig_exc, sol_exc), \
        f"{label}: solution raised {sol_exc.__name__}, expected {orig_exc.__name__}"


def _build_correctness_cases():
    cases = []

    def add(label, nin, nout, kwargs=None, expect_error=False, seed=0,
            window=200.0, freq=2.0, weights_kind=None):
        cases.append(dict(label=label, nin=nin, nout=nout, kwargs=kwargs or {},
                           expect_error=expect_error, seed=seed, window=window,
                           freq=freq, weights_kind=weights_kind))

    add("small default (Nx=40, Nf=30)", 40, 30, seed=1)
    add("normalize=True", 60, 50, kwargs=dict(normalize=True), seed=2)
    add("normalize='power' (explicit, == default False)", 60, 50,
        kwargs=dict(normalize="power"), seed=2)
    add("normalize='normalize' (explicit, == default True)", 60, 50,
        kwargs=dict(normalize="normalize"), seed=2)
    add("normalize='amplitude' (complex output)", 60, 50,
        kwargs=dict(normalize="amplitude"), seed=3)
    add("floating_mean=True", 80, 40, kwargs=dict(floating_mean=True), seed=4)
    add("floating_mean=True + normalize='amplitude'", 80, 40,
        kwargs=dict(floating_mean=True, normalize="amplitude"), seed=4)
    add("floating_mean=True + normalize=True", 80, 40,
        kwargs=dict(floating_mean=True, normalize=True), seed=5)
    add("precenter=True", 70, 45, kwargs=dict(precenter=True), seed=6)
    add("precenter=True + floating_mean=True (redundant but must still match)",
        70, 45, kwargs=dict(precenter=True, floating_mean=True), seed=6)
    add("explicit uniform weights == default", 50, 30,
        weights_kind="uniform", seed=7)
    add("explicit non-uniform weights", 50, 30, weights_kind="nonuniform", seed=7)
    add("non-uniform weights + floating_mean", 50, 30,
        kwargs=dict(floating_mean=True), weights_kind="nonuniform", seed=8)
    add("very uneven sampling (exponential gaps)", 90, 60, seed=9)
    add("N=1 sample", 1, 5, seed=10)
    add("Nf=1 output frequency", 40, 1, seed=11)
    add("frequency grid includes zero", 50, 20, seed=12)
    add("wide Nx >> Nf", 400, 20, seed=13)
    add("wide Nf >> Nx", 20, 400, seed=14)
    add("integer x/y cast to float64", 30, 25, seed=15)

    add("x/y length mismatch raises", 30, 20, expect_error=True, seed=16)
    add("weights wrong length raises", 30, 20, expect_error=True,
        weights_kind="wrong_length", seed=17)
    add("negative weight raises", 30, 20, expect_error=True,
        weights_kind="negative", seed=18)
    add("all-zero weights raise", 30, 20, expect_error=True,
        weights_kind="zero", seed=19)
    add("empty freqs raises", 30, 0, expect_error=True, seed=20)
    add("invalid normalize string raises", 30, 20,
        kwargs=dict(normalize="bogus"), expect_error=True, seed=21)

    return cases


def _materialize(case):
    nin, nout, seed = case["nin"], case["nout"], case["seed"]
    x, y = _uneven(nin, seed, window=case["window"], freq=case["freq"])
    if case["label"] == "integer x/y cast to float64":
        rng = np.random.default_rng(seed)
        x = np.arange(nin, dtype=np.int64)
        y = rng.integers(-5, 5, size=nin).astype(np.int64)
    if case["label"] == "very uneven sampling (exponential gaps)":
        rng = np.random.default_rng(seed)
        x = np.cumsum(rng.exponential(3.0, nin))
        y = np.cos(case["freq"] * x) + 0.15 * rng.standard_normal(nin)
    if case["label"] == "x/y length mismatch raises":
        y = y[:-1]
    freqs = np.linspace(0.0, 6.0, nout) if case["label"] == "frequency grid includes zero" \
        else np.linspace(0.05, 6.0, max(nout, 1))
    if nout == 0:
        freqs = np.array([])

    kwargs = dict(case["kwargs"])
    weights_kind = case["weights_kind"]
    if weights_kind == "uniform":
        kwargs["weights"] = np.ones(nin)
    elif weights_kind == "nonuniform":
        rng = np.random.default_rng(case["seed"] + 500)
        kwargs["weights"] = rng.uniform(0.1, 3.0, nin)
    elif weights_kind == "wrong_length":
        kwargs["weights"] = np.ones(max(nin - 1, 1))
    elif weights_kind == "negative":
        w = np.ones(nin)
        w[0] = -1.0
        kwargs["weights"] = w
    elif weights_kind == "zero":
        kwargs["weights"] = np.zeros(nin)

    precenter = kwargs.pop("precenter", False)
    return x, y, freqs, precenter, kwargs


CORRECTNESS_CASES = _build_correctness_cases()
_QUICK_LABELS = {
    "small default (Nx=40, Nf=30)", "normalize=True", "normalize='amplitude' (complex output)",
    "floating_mean=True", "precenter=True", "explicit non-uniform weights",
    "very uneven sampling (exponential gaps)", "N=1 sample", "wide Nx >> Nf",
    "wide Nf >> Nx", "x/y length mismatch raises", "negative weight raises",
    "invalid normalize string raises",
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
            x, y, freqs, precenter, kwargs = _materialize(case)
            with time_limit(PER_CALL_TIMEOUT):
                if case["expect_error"]:
                    _expect_same_exception(sol, orig, x, y, freqs,
                                            dict(precenter=precenter, **kwargs), label)
                else:
                    expected = _call_orig(orig, x.copy(), y.copy(), freqs.copy(),
                                           precenter=precenter, **kwargs)
                    actual = _call_sol(sol, x.copy(), y.copy(), freqs.copy(),
                                       precenter=precenter, **kwargs)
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

    def default_call():
        x, y = _uneven(50, 900)
        freqs = np.linspace(0.1, 5, 40)
        _compare_outputs(_call_sol(sol, x.copy(), y.copy(), freqs.copy()),
                          _call_orig(orig, x.copy(), y.copy(), freqs.copy()),
                          "default call")
    add("matches on a default call", default_call)

    def amplitude_call():
        x, y = _uneven(50, 901)
        freqs = np.linspace(0.1, 5, 40)
        _compare_outputs(
            _call_sol(sol, x.copy(), y.copy(), freqs.copy(), normalize="amplitude"),
            _call_orig(orig, x.copy(), y.copy(), freqs.copy(), normalize="amplitude"),
            "normalize='amplitude' call")
    add("matches on a normalize='amplitude' call", amplitude_call)

    def floating_mean_call():
        x, y = _uneven(50, 902)
        freqs = np.linspace(0.1, 5, 40)
        _compare_outputs(
            _call_sol(sol, x.copy(), y.copy(), freqs.copy(), floating_mean=True),
            _call_orig(orig, x.copy(), y.copy(), freqs.copy(), floating_mean=True),
            "floating_mean=True call")
    add("matches on a floating_mean=True call", floating_mean_call)

    def weighted_call():
        rng = np.random.default_rng(903)
        x, y = _uneven(50, 903)
        freqs = np.linspace(0.1, 5, 40)
        w = rng.uniform(0.1, 2.0, 50)
        _compare_outputs(
            _call_sol(sol, x.copy(), y.copy(), freqs.copy(), weights=w.copy()),
            _call_orig(orig, x.copy(), y.copy(), freqs.copy(), weights=w.copy()),
            "explicit weights call")
    add("matches on an explicit-weights call", weighted_call)

    def mismatch_raises():
        x, y = _uneven(50, 904)
        freqs = np.linspace(0.1, 5, 40)
        _expect_same_exception(sol, orig, x, y[:-1], freqs, {}, "length mismatch")
    add("x/y length mismatch raises the same exception type", mismatch_raises)

    def invalid_normalize_raises():
        x, y = _uneven(30, 905)
        freqs = np.linspace(0.1, 5, 20)
        _expect_same_exception(sol, orig, x, y, freqs, dict(normalize="bogus"),
                                "invalid normalize")
    add("invalid `normalize` raises the same exception type", invalid_normalize_raises)

    return checks


# ---------------------------------------------------------------------------
# performance grid
#
# See the module docstring for the mechanism. Cases are sized so a single
# pinned-original call takes ~0.3-0.9s on the reference host -- long enough
# that the ~1.5-1.6x margin is well above run-to-run noise (see the task's
# build report for measured std/mean, typically 1-3% but occasionally
# spiking higher under concurrent machine load; `_measure` below uses
# gc.collect() + multiple repeats to damp that).
#
# Ratio is deliberately varied across the scored cases (40:1 down to 1:1)
# because the mechanism (eliminating the second full-matrix cos/sin call via
# the angle-subtraction identity) is symmetric in Nx and Nf -- measured
# speedup is ~1.5-1.6x at every ratio tried, not just one flattering choice
# (see SCREENING_RULES.md trap 7). x is kept within a fixed, bounded time
# window regardless of Nx (denser sampling of the same baseline, not an
# ever-growing one) -- an earlier prototype that let x's range grow with Nx
# (e.g. cumulative-sum sample times) inflated the measured speedup to
# 2-2.7x, because huge-magnitude trig arguments cost more to range-reduce
# and the eliminated second cos/sin call disproportionately benefited from
# that removed cost. That grid was rejected as unrealistic/self-flattering.
# ---------------------------------------------------------------------------

TIMING_CASES = [
    dict(label="Nx=800 Nf=40000 (sparse samples, dense freq scan)",
         nin=800, nout=40000, kwargs={}, scored=True),
    dict(label="Nx=2000 Nf=20000", nin=2000, nout=20000, kwargs={}, scored=True),
    dict(label="Nx=4000 Nf=12000, floating_mean=True",
         nin=4000, nout=12000, kwargs=dict(floating_mean=True), scored=True),
    dict(label="Nx=8000 Nf=8000 (symmetric)", nin=8000, nout=8000, kwargs={}, scored=True),
    dict(label="tiny (Nx=30 Nf=30) -- overhead-dominated guard",
         nin=30, nout=30, kwargs={}, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="Nx=150 Nf=4000", nin=150, nout=4000, kwargs={}, scored=True),
    dict(label="Nx=800 Nf=800", nin=800, nout=800, kwargs={}, scored=True),
    dict(label="tiny (Nx=30 Nf=30) -- overhead-dominated guard",
         nin=30, nout=30, kwargs={}, scored=False),
]


def _build_timing_case(case, seed):
    x, y = _uneven(case["nin"], seed, window=200.0, freq=2.0)
    freqs = np.linspace(0.05, 6.0, case["nout"])
    return x, y, freqs, case["kwargs"]


def _time_call(fn, call, x, y, freqs, kwargs, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            call(fn, x, y, freqs, **kwargs)
        return (time.perf_counter() - t0) / calls


def _measure(fn, call, x, y, freqs, kwargs, target_seconds, repeats):
    probe = _time_call(fn, call, x, y, freqs, kwargs, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, call, x, y, freqs, kwargs, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 3 if quick else 4
    table = []
    scored_speedups = []
    for index, case in enumerate(cases):
        x, y, freqs, kwargs = _build_timing_case(case, seed=80_000 + index)

        _call_orig(orig, x, y, freqs, **kwargs)
        _call_sol(sol, x, y, freqs, **kwargs)

        o_calls, (om, osd) = _measure(orig, _call_orig, x, y, freqs, kwargs,
                                       target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, _call_sol, x, y, freqs, kwargs,
                                       target_seconds, repeats)
        speedup = (om / sm) if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "nin": case["nin"],
            "nout": case["nout"],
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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)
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
            print(f"  {row['label']:<48} {row['t_original_ms_mean']:.4f} -> "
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
