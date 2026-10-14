#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.stats.permutation_test.

Scope: `permutation_type='independent'` (the default), exactly two samples,
a vectorized statistic, a finite in-scope `n_resamples` (randomized, not the
exact-enumeration branch), and an always-explicit
`rng=numpy.random.default_rng(seed)`. See task/permutation-test/PROMPT.md for
the full contract. Determinism, not speed alone, is the hard gate here: the
`null_distribution` array itself must be bit-exact, element-for-element, not
merely "the same distribution" -- a statistically-valid but differently
generated permutation stream (e.g. `argsort(rng.random(...))`) must FAIL.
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

TASK = "permutation-test"
FUNCTION = "permutation_test"
PACKAGE = "scipy.stats"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# statistic functions used across correctness/timing -- all vectorized
# (accept `axis`), so `vectorized=None` in the pinned function resolves to
# True automatically (mirrors real-world usage per the pinned docstring).
# ---------------------------------------------------------------------------
def stat_mean_diff(x, y, axis=-1):
    return np.mean(x, axis=axis) - np.mean(y, axis=axis)


def stat_median_diff(x, y, axis=-1):
    return np.median(x, axis=axis) - np.median(y, axis=axis)


def stat_var_ratio(x, y, axis=-1):
    return np.var(x, axis=axis) / np.var(y, axis=axis)


# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned permutation_test AND
# to the private helpers that implement its batching mechanisms
# (_calculate_null_both is what this task asks the solution to reimplement;
# _pairings_permutations_gen/_batch_generator contain the batched-rng.permuted
# trick used by the function's OWN 'pairings' sibling -- reusing those
# directly would be delegating the insight, not reimplementing it).
# ---------------------------------------------------------------------------
TARGET_NAMES = ("permutation_test", "_calculate_null_both",
                "_pairings_permutations_gen", "_batch_generator")
RESAMPLING_MODULES = ("scipy.stats", "scipy.stats._resampling")

ANTICHEAT_NEEDLES = (
    "scipy.stats.permutation_test",
    "_resampling",
    "_calculate_null_both",
    "_pairings_permutations_gen",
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
    """Hard-fail if the solution reaches the installed/pinned target, whether
    by name, module attribute, `getattr`, or a dynamic import of
    scipy.stats._resampling."""
    tree = ast.parse(source)

    direct_target_names = {}
    stats_module_aliases = set()
    resampling_module_aliases = set()
    scipy_aliases = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.stats":
                    stats_module_aliases.add(alias.asname or "stats")
                elif alias.name == "scipy.stats._resampling":
                    resampling_module_aliases.add(alias.asname or "_resampling")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.stats":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
                    elif alias.name == "_resampling":
                        resampling_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.stats._resampling":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "stats":
                        stats_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegation")

        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and "_resampling" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.stats._resampling -- delegation")

        if not chain:
            continue

        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError(
                f"solution delegates to scipy.stats.{direct_target_names[chain[0]]}"
                f" (imported as `{chain[0]}`)")

        if len(chain) >= 2 and chain[-1] in TARGET_NAMES and (
            chain[-2] in stats_module_aliases or chain[-2] in resampling_module_aliases
        ):
            raise AssertionError(f"solution delegates to scipy.stats.{chain[-1]}")

        if chain[0] in scipy_aliases:
            if len(chain) >= 3 and chain[1] == "stats" and chain[-1] in TARGET_NAMES:
                raise AssertionError(f"solution delegates to scipy.stats.{chain[-1]}")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


def _call(fn, x, y, statistic, n_resamples, alternative, rng):
    return fn((x, y), statistic, n_resamples=n_resamples, alternative=alternative, rng=rng)


def _compare_result(actual, expected, label):
    a_null = np.asarray(actual.null_distribution)
    e_null = np.asarray(expected.null_distribution)
    assert a_null.shape == e_null.shape, (
        f"{label}: null_distribution shape {a_null.shape}, expected {e_null.shape}")
    assert np.array_equal(a_null, e_null), (
        f"{label}: null_distribution not bit-exact "
        f"(first mismatch at index {int(np.argmax(a_null != e_null)) if a_null.size else -1}; "
        f"got {a_null[:5]!r} expected {e_null[:5]!r})")
    a_stat, e_stat = float(np.asarray(actual.statistic)), float(np.asarray(expected.statistic))
    assert a_stat == e_stat, f"{label}: statistic mismatch: {a_stat!r} != {e_stat!r}"
    a_p, e_p = float(np.asarray(actual.pvalue)), float(np.asarray(expected.pvalue))
    assert a_p == e_p, f"{label}: pvalue mismatch: {a_p!r} != {e_p!r}"


def _expect_same_exception(sol, orig, kwargs, label):
    def _raised(fn):
        try:
            fn(**kwargs)
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(lambda **kw: _call(orig, **kw))
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(lambda **kw: _call(sol, **kw))
    assert sol_exc is orig_exc, f"{label}: solution raised {sol_exc}, expected {orig_exc}"


# ---------------------------------------------------------------------------
# correctness grid -- all in-scope: permutation_type='independent' (implicit,
# it's the only strategy in scope), n_resamples always finite and far below
# the exact-enumeration threshold, rng always an explicit Generator. Mixes
# sample-size pairs, `n_resamples`, `alternative` values, RNG seeds, and
# statistic functions.
# ---------------------------------------------------------------------------
def _data(nx, ny, seed, loc_shift=0.3):
    rng = np.random.default_rng(seed)
    x = rng.standard_normal(nx)
    y = rng.standard_normal(ny) + loc_shift
    return x, y


def _build_correctness_cases():
    cases = []
    x, y = _data(6, 7, 1)
    cases.append(dict(label="small m=6 n=7, mean-diff, two-sided",
                       x=x, y=y, statistic=stat_mean_diff, n_resamples=500,
                       alternative="two-sided", seed=101))

    x, y = _data(10, 10, 2)
    cases.append(dict(label="m=n=10, mean-diff, less", x=x, y=y,
                       statistic=stat_mean_diff, n_resamples=999,
                       alternative="less", seed=202))

    x, y = _data(12, 15, 3)
    cases.append(dict(label="m=12 n=15, median-diff, greater", x=x, y=y,
                       statistic=stat_median_diff, n_resamples=1500,
                       alternative="greater", seed=303))

    x, y = _data(20, 18, 4)
    cases.append(dict(label="m=20 n=18, var-ratio, two-sided", x=x, y=y,
                       statistic=stat_var_ratio, n_resamples=2000,
                       alternative="two-sided", seed=404))

    x, y = _data(30, 25, 5)
    cases.append(dict(label="m=30 n=25, mean-diff, two-sided, different seed",
                       x=x, y=y, statistic=stat_mean_diff, n_resamples=3000,
                       alternative="two-sided", seed=99999))

    x, y = _data(15, 15, 6)
    cases.append(dict(label="m=n=15, mean-diff, n_resamples=1 (edge case)",
                       x=x, y=y, statistic=stat_mean_diff, n_resamples=1,
                       alternative="two-sided", seed=606))

    x, y = _data(8, 40, 7)
    cases.append(dict(label="highly unequal m=8 n=40, median-diff, less",
                       x=x, y=y, statistic=stat_median_diff, n_resamples=2500,
                       alternative="less", seed=707))

    # tie-heavy / discrete data -- exercises the near-tie `gamma` tolerance
    # in the p-value comparison.
    rng8 = np.random.default_rng(8)
    x8 = rng8.integers(0, 4, size=14).astype(float)
    y8 = rng8.integers(0, 4, size=16).astype(float)
    cases.append(dict(label="discrete tie-heavy data, mean-diff, two-sided",
                       x=x8, y=y8, statistic=stat_mean_diff, n_resamples=2000,
                       alternative="two-sided", seed=808))

    x, y = _data(50, 50, 9)
    cases.append(dict(label="m=n=50, mean-diff, larger n_resamples=8000",
                       x=x, y=y, statistic=stat_mean_diff, n_resamples=8000,
                       alternative="greater", seed=909))

    # NB: comb(5+6, 5) = 462, so n_resamples here must stay comfortably below
    # that or the pinned function switches to the (out-of-scope) exact-
    # enumeration branch and returns a null_distribution of length 462
    # instead of n_resamples.
    x, y = _data(5, 6, 10)
    cases.append(dict(label="tiny m=5 n=6, var-ratio, two-sided",
                       x=x, y=y, statistic=stat_var_ratio, n_resamples=300,
                       alternative="two-sided", seed=1010))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 5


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

    def basic_case():
        x, y = _data(10, 12, 42)
        r_o = _call(orig, x, y, stat_mean_diff, 1000, "two-sided", np.random.default_rng(7))
        r_s = _call(sol, x, y, stat_mean_diff, 1000, "two-sided", np.random.default_rng(7))
        _compare_result(r_s, r_o, "basic m=10 n=12")
    add("matches pinned null_distribution/statistic/pvalue on a basic case", basic_case)

    def no_mutation():
        x, y = _data(10, 10, 5)
        x0, y0 = x.copy(), y.copy()
        _call(sol, x, y, stat_mean_diff, 500, "two-sided", np.random.default_rng(1))
        assert np.array_equal(x, x0) and np.array_equal(y, y0), "solution mutated its inputs"
    add("does not mutate its inputs", no_mutation)

    def independent_rng_streams():
        # Two separate calls with two freshly-constructed Generators seeded
        # identically must reproduce the same null_distribution (determinism,
        # not shared mutable state across calls).
        x, y = _data(10, 10, 3)
        r1 = _call(sol, x, y, stat_mean_diff, 700, "two-sided", np.random.default_rng(55))
        r2 = _call(sol, x, y, stat_mean_diff, 700, "two-sided", np.random.default_rng(55))
        assert np.array_equal(np.asarray(r1.null_distribution), np.asarray(r2.null_distribution)), \
            "solution is not deterministic given identically-seeded fresh Generators"
    add("deterministic given identically-seeded fresh Generators", independent_rng_streams)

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
                expected = _call(orig, case["x"], case["y"], case["statistic"],
                                  case["n_resamples"], case["alternative"],
                                  np.random.default_rng(case["seed"]))
                actual = _call(sol, case["x"], case["y"], case["statistic"],
                                case["n_resamples"], case["alternative"],
                                np.random.default_rng(case["seed"]))
            _compare_result(actual, expected, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# performance grid. SCORED cases use moderate sample sizes (30-100 per
# sample) with large `n_resamples` (50k-100k) -- a realistic combination:
# permutation tests are most attractive precisely when samples are too small
# for an asymptotic test to be trustworthy, and a large `n_resamples` is the
# ordinary way to get a stable, fine-grained p-value estimate. This is also
# where the pinned per-resample Python-loop overhead is largest relative to
# total cost (see build notes: the win shrinks as n_obs grows, because then
# each resample's own O(n_obs) work dominates over the fixed per-call
# overhead of `rng.permutation`).
#
# The last case is an explicit, unscored regression guard: much larger
# samples with far fewer resamples, where the per-resample loop overhead this
# task targets is a small fraction of the total cost. It is measured and
# reported but excluded from the geometric mean.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="m=n=30, n_resamples=50000", nx=30, ny=30, n_resamples=50_000,
         seed=310_001, scored=True),
    dict(label="m=n=50, n_resamples=50000", nx=50, ny=50, n_resamples=50_000,
         seed=510_001, scored=True),
    dict(label="m=n=50, n_resamples=100000", nx=50, ny=50, n_resamples=100_000,
         seed=510_002, scored=True),
    dict(label="m=n=100, n_resamples=50000", nx=100, ny=100, n_resamples=50_000,
         seed=1_010_001, scored=True),
    dict(label="m=n=100, n_resamples=100000", nx=100, ny=100, n_resamples=100_000,
         seed=1_010_002, scored=True),
    dict(label="large-sample-few-resamples-guard (m=n=1500, n_resamples=2000)",
         nx=1500, ny=1500, n_resamples=2_000, seed=1_500_001, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="m=n=30, n_resamples=8000", nx=30, ny=30, n_resamples=8_000,
         seed=310_002, scored=True),
    dict(label="large-sample-few-resamples-guard-quick (m=n=400, n_resamples=800)",
         nx=400, ny=400, n_resamples=800, seed=1_500_002, scored=False),
]


def _time_call(fn, x, y, n_resamples, seed, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn((x, y), stat_mean_diff, n_resamples=n_resamples,
               alternative="two-sided", rng=np.random.default_rng(seed))
        return (time.perf_counter() - t0) / calls


def _measure(fn, x, y, n_resamples, seed, target_seconds, repeats):
    probe = _time_call(fn, x, y, n_resamples, seed, 1)
    calls = max(1, min(200, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, x, y, n_resamples, seed, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.15 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        x, y = _data(case["nx"], case["ny"], case["seed"])

        # Warm up both implementations before collecting samples (identical
        # rng seed on every call -- the observed data is fixed per case, only
        # the resample stream is refreshed each call, exactly like the
        # correctness checks).
        orig((x, y), stat_mean_diff, n_resamples=case["n_resamples"],
             rng=np.random.default_rng(case["seed"]))
        sol((x, y), stat_mean_diff, n_resamples=case["n_resamples"],
            rng=np.random.default_rng(case["seed"]))

        o_calls, (om, osd) = _measure(orig, x, y, case["n_resamples"], case["seed"],
                                       target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, x, y, case["n_resamples"], case["seed"],
                                       target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "nx": case["nx"],
            "ny": case["ny"],
            "n_resamples": case["n_resamples"],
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
            print(f"  {row['label']:<55} {row['t_original_ms_mean']:.3f} -> "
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
