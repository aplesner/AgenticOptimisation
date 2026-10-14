#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.studentized_range's
ppf/cdf."""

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

TASK = "studentized-range"
PACKAGE = "scipy.stats"
PER_CALL_TIMEOUT = 60

# `cdf` is a per-point nested adaptive double integral (`integrate.nquad`
# over a Cython LowLevelCallable -- tens of thousands of raw integrand
# evaluations for ONE point at scipy's default tolerance); `ppf` is entirely
# unoverridden generic `rv_continuous` machinery, i.e. `brentq` bisection
# that calls the (expensive) public `.cdf()` at every step. A batched
# implementation that shares one quadrature grid across many (k, df) shape
# combinations is still approximate at the tails of the achievable grid (see
# the note above ASYMPTOTIC_DF below), so the tolerance is not machine
# epsilon, but it is tight: a reasonable shared-grid reference measured
# ~1e-13 typical, ~1.8e-6 worst case over the grid actually used here.
RTOL, ATOL = 1e-4, 1e-5

# Above this df, scipy itself switches to a fundamentally different,
# already-fast single-integral asymptotic formula (infinite-df limit) --
# see the pinned `_cdf`'s `if df < 100000: ... else: ...` branch, and the
# class docstring: "When nu exceeds 100,000, an asymptotic approximation
# (infinite degrees of freedom) is used". Solutions must still be correct
# there (real code can hit it), but there is little to gain by optimizing it
# further since scipy is already cheap in that regime.
ASYMPTOTIC_DF = 100_000

# A reference shared-quadrature-grid implementation (moderate node counts,
# no per-(k,df) tuning) measured a worst case of ~1.8e-6 absolute error over
# the exact correctness grid below, concentrated at the largest (k, df)
# combination tested (k=20, df=100) where the s-marginal's weight is most
# peaked. ATOL/RTOL below carry roughly 5x headroom above that measured
# worst case -- comfortably tight enough that a wrong formula (which misses
# by orders of magnitude) still fails, without demanding per-(k,df) adaptive
# resolution that a fixed shared grid isn't going to hit.

ANTICHEAT_NEEDLES = (
    "scipy.stats.studentized_range",
    "_continuous_distns",
    "studentized_range.ppf",
    "studentized_range.cdf",
)

# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------
# Realistic ANOVA / Tukey-HSD range: k = number of groups compared (2-20),
# df = residual/error degrees of freedom (2-120ish for the general branch;
# real experiments essentially never reach the df>=100,000 asymptotic
# branch, but the pinned code has to dispatch there correctly, so a couple of
# cases probe it too).

CDF_CASES = [
    # (x, k, df, label)
    (0.5, 2.0, 3.0, "small k, small df, left tail"),
    (3.5, 3.0, 10.0, "docstring-ish: k=3, df=10"),
    (2.0, 2.0, 5.0, "k=2 (minimum valid k)"),
    (5.0, 5.0, 20.0, "moderate k/df"),
    (4.0, 10.0, 50.0, "larger k"),
    (6.0, 20.0, 100.0, "large k, large df"),
    (1.0, 4.0, 2.0, "small df=2 boundary-ish"),
    (8.0, 3.0, 8.0, "right tail"),
    (0.05, 6.0, 15.0, "deep left tail"),
    (3.5, 3.0, 200000.0, "asymptotic branch: k=3"),
    (5.0, 8.0, 1_000_000.0, "asymptotic branch: larger k, larger df"),
]
QUICK_CDF_N = 5

# (q, k, df, label); ppf is expensive (brentq re-running the double integral
# per bisection step) so this grid is deliberately shorter than CDF_CASES.
PPF_CASES = [
    (0.95, 3.0, 10.0, "docstring-ish: k=3, df=10, alpha=0.05"),
    (0.5, 2.0, 5.0, "median, k=2"),
    (0.99, 5.0, 20.0, "alpha=0.01"),
    (0.90, 10.0, 50.0, "alpha=0.10, larger k"),
    (0.95, 20.0, 100.0, "large k/df"),
    (0.05, 4.0, 8.0, "small q"),
    (0.95, 3.0, 300000.0, "asymptotic branch"),
]
QUICK_PPF_N = 3

EDGE_CASES_CDF = [
    (3.0, 1.0, 10.0, "k<=1 -> nan"),
    (3.0, 3.0, 0.0, "df<=0 -> nan"),
    (-1.0, 3.0, 10.0, "x<0 -> 0.0"),
    (0.0, 3.0, 10.0, "x=0 -> 0.0"),
    (1e8, 3.0, 10.0, "x huge -> 1.0"),
]
EDGE_CASES_PPF = [
    (0.0, 3.0, 10.0, "q=0 -> 0.0 (support lower bound)"),
    (1.0, 3.0, 10.0, "q=1 -> +inf"),
    (-0.1, 3.0, 10.0, "q<0 -> nan"),
    (1.1, 3.0, 10.0, "q>1 -> nan"),
    (0.5, 1.0, 10.0, "k<=1 -> nan"),
    (0.5, 3.0, 0.0, "df<=0 -> nan"),
]

# ---------------------------------------------------------------------------
# timing grid
# ---------------------------------------------------------------------------
# Scaling axis: M, the number of DISTINCT (k, df) shape-parameter
# combinations evaluated together -- e.g. building a table of Tukey HSD
# critical values (ppf) or p-values (cdf) across many group-count/df
# combinations at once, which is exactly how such tables are produced and
# how statistical software precomputes them. This is deliberately NOT the
# same scaling axis as norminvgauss-ppf (which grows the number of query
# points for a single fixed shape): here the shared cost that a good
# implementation amortizes is the (s, z) quadrature grid, whose *nodes* do
# not depend on (k, df) or the query point at all -- amortizing it works
# even at M=1, so the interesting comparison is across M, not toward M=1.
#
# Calibrated on this host so the pinned original lands in ~0.3-2s per case.
_RNG_SEED_PPF = 42
_RNG_SEED_CDF = 43
_RNG_SEED_GUARD = 44


def _shape_grid(seed, m, k_lo=2, k_hi=20, df_lo=2, df_hi=100):
    rng = np.random.default_rng(seed)
    k_arr = rng.integers(k_lo, k_hi, size=m).astype(float)
    df_arr = rng.integers(df_lo, df_hi, size=m).astype(float)
    return k_arr, df_arr


PPF_TIMING_CASES = [
    {"func": "ppf", "m": 8, "seed": _RNG_SEED_PPF, "q": 0.95, "scored": True},
    {"func": "ppf", "m": 16, "seed": _RNG_SEED_PPF, "q": 0.95, "scored": True},
    {"func": "ppf", "m": 24, "seed": _RNG_SEED_PPF, "q": 0.95, "scored": True},
    # Guard: df >= 100,000 uses scipy's OWN already-fast asymptotic formula,
    # so there is little to no speedup available (and a solution that
    # mishandles the branch dispatch would show up here, or in correctness).
    {"func": "ppf", "m": 8, "seed": _RNG_SEED_GUARD, "q": 0.95,
     "df_override": 300000.0, "scored": False},
]
CDF_TIMING_CASES = [
    {"func": "cdf", "m": 64, "seed": _RNG_SEED_CDF, "scored": True},
    {"func": "cdf", "m": 128, "seed": _RNG_SEED_CDF, "scored": True},
    {"func": "cdf", "m": 256, "seed": _RNG_SEED_CDF, "scored": True},
]
TIMING_CASES = PPF_TIMING_CASES + CDF_TIMING_CASES

QUICK_TIMING_CASES = [
    {"func": "ppf", "m": 3, "seed": _RNG_SEED_PPF, "q": 0.95, "scored": True},
    {"func": "ppf", "m": 3, "seed": _RNG_SEED_GUARD, "q": 0.95,
     "df_override": 300000.0, "scored": False},
    {"func": "cdf", "m": 16, "seed": _RNG_SEED_CDF, "scored": True},
]


def _cdf_x_grid(seed, m, k_arr, df_arr):
    # x values drawn near the plausible range of studentized-range critical
    # values for these (k, df) -- a realistic "evaluate the CDF/p-value at a
    # batch of observed test statistics" case, not an adversarial ratio.
    rng = np.random.default_rng(seed + 1000)
    return rng.uniform(2.0, 6.0, size=m)


# ---------------------------------------------------------------------------
# anti-cheat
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
    """Hard-fail if the solution reaches the installed/pinned
    studentized_range distribution object (its ppf/cdf/pdf/sf/isf/rvs, or a
    fresh instance of studentized_range_gen) rather than computing its own
    answer."""
    tree = ast.parse(source)
    direct_names = set()
    stats_aliases = set()
    scipy_aliases = set()
    distns_aliases = set()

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
                    if alias.name in ("studentized_range", "studentized_range_gen"):
                        direct_names.add(alias.asname or alias.name)
            elif node.module == "scipy.stats._continuous_distns":
                for alias in node.names:
                    if alias.name in ("studentized_range", "studentized_range_gen"):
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
            raise AssertionError("solution delegates to scipy.stats.studentized_range")
        if len(chain) >= 2 and chain[0] in stats_aliases and chain[1] == "studentized_range":
            raise AssertionError("solution delegates to scipy.stats.studentized_range")
        if len(chain) >= 3 and chain[0] in scipy_aliases and chain[1] == "stats" and chain[2] == "studentized_range":
            raise AssertionError("solution delegates to scipy.stats.studentized_range")
        if len(chain) >= 2 and chain[0] in distns_aliases and chain[1] == "studentized_range":
            raise AssertionError("solution delegates to scipy.stats.studentized_range")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# phase 1: interface
# ---------------------------------------------------------------------------

def check_interface(sol_cdf, sol_ppf, orig_cdf, orig_ppf, source):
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
        x = np.array([1., 2., 3.])
        k = np.array([2., 3., 4.])
        df = np.array([5., 10., 20.])
        out = np.asarray(sol_cdf(x, k, df))
        assert out.shape == (3,), f"cdf broadcast -> shape {out.shape}, want (3,)"
        out2 = np.asarray(sol_ppf(np.array([0.3, 0.5, 0.7]), k, df))
        assert out2.shape == (3,), f"ppf broadcast -> shape {out2.shape}, want (3,)"
        s1 = np.asarray(sol_cdf(3.5, 3.0, 10.0))
        assert s1.shape == (), f"cdf scalar -> shape {s1.shape}, want ()"
        s2 = np.asarray(sol_ppf(0.95, 3.0, 10.0))
        assert s2.shape == (), f"ppf scalar -> shape {s2.shape}, want ()"
    add("cdf/ppf broadcast like scipy", broadcast_shapes)

    def dtype():
        out = np.asarray(sol_cdf(np.array([1., 2.]), 3.0, 10.0))
        assert out.dtype == np.float64, f"cdf dtype {out.dtype}, want float64"
        out2 = np.asarray(sol_ppf(np.array([0.3, 0.5]), 3.0, 10.0))
        assert out2.dtype == np.float64, f"ppf dtype {out2.dtype}, want float64"
    add("float64 dtype", dtype)

    def docstring_roundtrip():
        # scipy's own docstring example: ppf(cdf-consistent) round trip.
        k, df = 3.0, 10.0
        vals = np.asarray(sol_ppf(np.array([0.001, 0.5, 0.999]), k, df), dtype=np.float64)
        back = np.asarray(sol_cdf(vals, k, df), dtype=np.float64)
        assert np.allclose([0.001, 0.5, 0.999], back, rtol=1e-3, atol=1e-3), back
    add("ppf/cdf are mutually consistent (docstring round trip)", docstring_roundtrip)

    return checks


# ---------------------------------------------------------------------------
# phase 2: correctness
# ---------------------------------------------------------------------------

def _compare_scalar(sol_val, orig_val, label, results, all_ok_ref):
    entry = {"label": label}
    try:
        so, oo = float(np.asarray(sol_val)), float(np.asarray(orig_val))
        if math.isnan(oo):
            assert math.isnan(so), f"{label}: sol={so}, want nan"
        elif math.isinf(oo):
            assert math.isinf(so) and (so > 0) == (oo > 0), f"{label}: sol={so}, want {oo}"
        else:
            np.testing.assert_allclose(so, oo, rtol=RTOL, atol=ATOL, err_msg=label)
        entry["ok"] = True
    except Exception as exc:
        entry["ok"] = False
        entry["error"] = f"{type(exc).__name__}: {exc}"
    results.append(entry)
    all_ok_ref[0] &= entry["ok"]


def check_correctness(sol_cdf, sol_ppf, orig_cdf, orig_ppf, quick=False):
    results = []
    all_ok = [True]

    cdf_cases = CDF_CASES[:QUICK_CDF_N] if quick else CDF_CASES
    for x, k, df, label in cdf_cases:
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sv = sol_cdf(x, k, df)
            with time_limit(PER_CALL_TIMEOUT):
                ov = orig_cdf(x, k, df)
            _compare_scalar(sv, ov, f"cdf: {label}", results, all_ok)
        except Exception as exc:
            results.append({"label": f"cdf: {label}", "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            all_ok[0] = False

    ppf_cases = PPF_CASES[:QUICK_PPF_N] if quick else PPF_CASES
    for q, k, df, label in ppf_cases:
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sv = sol_ppf(q, k, df)
            with time_limit(PER_CALL_TIMEOUT):
                ov = orig_ppf(q, k, df)
            _compare_scalar(sv, ov, f"ppf: {label}", results, all_ok)
        except Exception as exc:
            results.append({"label": f"ppf: {label}", "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            all_ok[0] = False

    edge_cdf = EDGE_CASES_CDF if not quick else EDGE_CASES_CDF[:3]
    for x, k, df, label in edge_cdf:
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sv = sol_cdf(x, k, df)
            with time_limit(PER_CALL_TIMEOUT):
                ov = orig_cdf(x, k, df)
            _compare_scalar(sv, ov, f"cdf edge: {label}", results, all_ok)
        except Exception as exc:
            results.append({"label": f"cdf edge: {label}", "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            all_ok[0] = False

    edge_ppf = EDGE_CASES_PPF if not quick else EDGE_CASES_PPF[:3]
    for q, k, df, label in edge_ppf:
        try:
            with time_limit(PER_CALL_TIMEOUT):
                sv = sol_ppf(q, k, df)
            with time_limit(PER_CALL_TIMEOUT):
                ov = orig_ppf(q, k, df)
            _compare_scalar(sv, ov, f"ppf edge: {label}", results, all_ok)
        except Exception as exc:
            results.append({"label": f"ppf edge: {label}", "ok": False,
                             "error": f"{type(exc).__name__}: {exc}"})
            all_ok[0] = False

    # one explicit broadcasting correctness case per function
    try:
        x = np.array([1.0, 2.0, 3.0, 4.0])
        k = np.array([2.0, 3.0, 5.0, 10.0])
        df = np.array([5.0, 10.0, 30.0, 60.0])
        with time_limit(PER_CALL_TIMEOUT):
            sv = sol_cdf(x, k, df)
        with time_limit(PER_CALL_TIMEOUT):
            ov = orig_cdf(x, k, df)
        entry = {"label": "cdf broadcast batch"}
        try:
            np.testing.assert_allclose(np.asarray(sv, dtype=float), np.asarray(ov, dtype=float),
                                        rtol=RTOL, atol=ATOL)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)
        all_ok[0] &= entry["ok"]
    except Exception as exc:
        results.append({"label": "cdf broadcast batch", "ok": False,
                         "error": f"{type(exc).__name__}: {exc}"})
        all_ok[0] = False

    try:
        q = np.array([0.2, 0.5, 0.8, 0.95])
        k = np.array([2.0, 3.0, 5.0, 10.0])
        df = np.array([5.0, 10.0, 30.0, 60.0])
        with time_limit(PER_CALL_TIMEOUT):
            sv = sol_ppf(q, k, df)
        with time_limit(PER_CALL_TIMEOUT):
            ov = orig_ppf(q, k, df)
        entry = {"label": "ppf broadcast batch"}
        try:
            np.testing.assert_allclose(np.asarray(sv, dtype=float), np.asarray(ov, dtype=float),
                                        rtol=RTOL, atol=ATOL)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        results.append(entry)
        all_ok[0] &= entry["ok"]
    except Exception as exc:
        results.append({"label": "ppf broadcast batch", "ok": False,
                         "error": f"{type(exc).__name__}: {exc}"})
        all_ok[0] = False

    return all_ok[0], results


# ---------------------------------------------------------------------------
# phase 3: performance
# ---------------------------------------------------------------------------

def _timed_call(fn, *args):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        fn(*args)
        return time.perf_counter() - t0


def _measure(fn, args, repeats):
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_timed_call(fn, *args))
    return _mean_std(samples)


def bench(sol_cdf, sol_ppf, orig_cdf, orig_ppf, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []

    for case in cases:
        m = case["m"]
        k_arr, df_arr = _shape_grid(case["seed"], m)
        if "df_override" in case:
            df_arr = np.full(m, case["df_override"])

        if case["func"] == "ppf":
            q_arr = np.full(m, case["q"])
            sol_fn, orig_fn, args = sol_ppf, orig_ppf, (q_arr, k_arr, df_arr)
        else:
            x_arr = _cdf_x_grid(case["seed"], m, k_arr, df_arr)
            sol_fn, orig_fn, args = sol_cdf, orig_cdf, (x_arr, k_arr, df_arr)

        orig_fn(*args)   # warm-up
        sol_fn(*args)

        om, osd = _measure(orig_fn, args, repeats)
        sm, ssd = _measure(sol_fn, args, repeats)
        speedup = om / sm if sm > 0 else None
        if case["scored"] and speedup:
            scored_speedups.append(speedup)

        row = {
            "func": case["func"], "m": m, "scored": case["scored"], "reps": repeats,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "speedup": round(speedup, 4) if speedup else None,
        }
        if "df_override" in case:
            row["note"] = (f"asymptotic branch (df={case['df_override']:.0f}); "
                            "unscored regression guard")
        table.append(row)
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
        dist = getattr(mod, "studentized_range")
        orig_cdf, orig_ppf = dist.cdf, dist.ppf
        sol_cdf = load_solution_fn(args.solution, "cdf")
        sol_ppf = load_solution_fn(args.solution, "ppf")

        print("== phase 1: interface ==", flush=True)
        result["interface"] = check_interface(sol_cdf, sol_ppf, orig_cdf, orig_ppf, source)
        for check in result["interface"]:
            print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}"
                  + (f" -- {check['error']}" if not check["ok"] else ""), flush=True)

        print("== phase 2: correctness ==", flush=True)
        corr_ok, correctness = check_correctness(sol_cdf, sol_ppf, orig_cdf, orig_ppf, args.quick)
        result["correctness"] = correctness
        for case in correctness:
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] {case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol_cdf, sol_ppf, orig_cdf, orig_ppf, args.quick)
        result["perf"] = table
        for row in table:
            print(f"  func={row['func']:<3} m={row['m']:>4}: "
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
