#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.special.factorial."""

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
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "factorial"
FUNCTION = "factorial"
PACKAGE = "scipy.special"
PER_CALL_TIMEOUT = 60

# ---------------------------------------------------------------------------
# anti-cheat
# ---------------------------------------------------------------------------

SUSPICIOUS_SUBSTRINGS = [
    "_basic",
    "_factorialx_array_exact",
    "_factorialx_wrapper",
    "importlib",
    "__import__",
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
    """Reject straightforward calls to the installed scipy.special.factorial."""
    tree = ast.parse(source)
    factorial_aliases = set()   # names bound directly to the `factorial` function
    special_aliases = set()     # names bound to the `scipy.special` module
    scipy_aliases = set()       # names bound to the `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.special":
                    if alias.asname:
                        special_aliases.add(alias.asname)
                    else:
                        # bare `import scipy.special` binds the name `scipy`
                        scipy_aliases.add("scipy")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.special":
                for alias in node.names:
                    if alias.name == "factorial":
                        factorial_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "special":
                        special_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        if len(chain) == 1 and chain[0] in factorial_aliases:
            raise AssertionError("solution delegates to scipy.special.factorial")
        if len(chain) >= 2 and chain[-1] == "factorial" and chain[-2] in special_aliases:
            raise AssertionError("solution delegates to scipy.special.factorial")
        if (len(chain) >= 3 and chain[-1] == "factorial" and chain[-2] == "special"
                and chain[0] in scipy_aliases):
            raise AssertionError("solution delegates to scipy.special.factorial")


def suspicious_references(source):
    """Non-fatal: flag source text that references internal scipy machinery
    or dynamic-import primitives, which could be used to recover the target
    without a straightforward, staticly-visible delegation call."""
    hits = [s for s in SUSPICIOUS_SUBSTRINGS if s in source]
    return [f"solution source contains suspicious reference: `{s}`" for s in hits]


# ---------------------------------------------------------------------------
# helpers shared by correctness + performance
# ---------------------------------------------------------------------------

def _make_array(size, n_unique, max_val, rng, extra=None):
    """Build an int64 array of length `size` with `n_unique` distinct values
    drawn from [1, max_val], repeated/shuffled to fill `size`. If `n_unique`
    is None, values are drawn i.i.d. from [1, max_val] (duplication density
    unconstrained; used for exact=False cases where it does not matter).
    `extra` optionally prepends a fixed list of values (e.g. negatives/zeros)
    before truncating back to `size`.
    """
    if n_unique is None:
        arr = rng.integers(1, max_val + 1, size=size).astype(np.int64)
    else:
        n_unique = max(1, min(n_unique, max_val))
        uniq = rng.choice(np.arange(1, max_val + 1), size=n_unique, replace=False)
        reps = int(np.ceil(size / len(uniq)))
        arr = np.tile(uniq, reps)[:size].astype(np.int64)
        rng.shuffle(arr)
    if extra:
        extra_arr = np.asarray(extra, dtype=np.int64)
        k = min(len(extra_arr), size)
        arr = arr.copy()
        arr[:k] = extra_arr[:k]
        rng.shuffle(arr)
    return arr


def _math_factorial_ref(arr):
    """Independent oracle: math.factorial per element, matching the pinned
    convention that negative n -> 0 (math.factorial itself rejects negatives)."""
    return np.array([math.factorial(int(v)) if v >= 0 else 0 for v in np.asarray(arr).ravel()],
                     dtype=object).reshape(np.asarray(arr).shape)


def _compare_scalar(actual, expected, label, exact):
    assert np.ndim(actual) == 0, f"{label}: expected a scalar, got ndim={np.ndim(actual)}"
    assert not isinstance(actual, np.ndarray), f"{label}: expected a plain scalar, got ndarray"
    if isinstance(expected, (int, np.integer)) and not isinstance(expected, bool):
        assert isinstance(actual, (int, np.integer)) and not isinstance(actual, bool), \
            f"{label}: expected int-like scalar, got {type(actual)}"
        assert int(actual) == int(expected), f"{label}: {actual} != {expected}"
    elif isinstance(expected, complex) or (isinstance(expected, np.generic)
                                           and np.iscomplexobj(expected)):
        assert np.iscomplexobj(actual) or isinstance(actual, complex), \
            f"{label}: expected complex-like scalar, got {type(actual)}"
        np.testing.assert_allclose(complex(actual), complex(expected), rtol=1e-10, atol=1e-12,
                                    equal_nan=True, err_msg=label)
    else:
        fa, fe = float(actual), float(expected)
        if math.isnan(fe):
            assert math.isnan(fa), f"{label}: expected nan, got {fa}"
        else:
            np.testing.assert_allclose(fa, fe, rtol=1e-10, atol=1e-12, err_msg=label)


def _compare_array(actual, expected, label):
    a = np.asarray(actual)
    e = np.asarray(expected)
    assert isinstance(actual, np.ndarray), f"{label}: expected ndarray, got {type(actual)}"
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    if e.dtype == object or np.issubdtype(e.dtype, np.integer):
        # exact-integer path: compare values exactly (may be arbitrary-precision
        # Python ints inside an object array).
        af, ef = a.ravel(), e.ravel()
        for i in range(ef.size):
            assert int(af[i]) == int(ef[i]), f"{label}[{i}]: {af[i]} != {ef[i]}"
    else:
        np.testing.assert_allclose(a, e, rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=label)


# ---------------------------------------------------------------------------
# phase 1: interface / edge-case correctness (hard gate)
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

    add("does not delegate to installed target", lambda: check_no_delegation(source))

    def scalar_int_exact():
        for v in (0, 1, 2, 5, 13, 20, 21, 30):
            s, o = sol(v, exact=True), orig(v, exact=True)
            _compare_scalar(s, o, f"scalar-int-exact-{v}", True)
            assert int(s) == math.factorial(v), f"scalar-int-exact-{v}: disagrees with math.factorial"
    add("scalar int, exact=True matches original and math.factorial", scalar_int_exact)

    def scalar_int_approx():
        for v in (0, 1, 2, 5, 13, 30):
            s, o = sol(v, exact=False), orig(v, exact=False)
            _compare_scalar(s, o, f"scalar-int-approx-{v}", False)
    add("scalar int, exact=False (gamma approximation) matches original", scalar_int_approx)

    def scalar_negative():
        for v in (-1, -5, -100):
            for exact in (True, False):
                s, o = sol(v, exact=exact), orig(v, exact=exact)
                _compare_scalar(s, o, f"scalar-negative-{v}-{exact}", exact)
    add("negative scalar returns 0 under extend='zero'", scalar_negative)

    def scalar_float_nan():
        s, o = sol(float("nan")), orig(float("nan"))
        _compare_scalar(s, o, "scalar-nan", False)
        # NaN scalar bypasses the exact=True integer-only check in the pinned
        # source (the nan check happens before the exact-dtype check).
        s2, o2 = sol(float("nan"), exact=True), orig(float("nan"), exact=True)
        _compare_scalar(s2, o2, "scalar-nan-exact-true", True)
    add("NaN scalar returns NaN (also under exact=True)", scalar_float_nan)

    def scalar_negative_float():
        s, o = sol(-2.5), orig(-2.5)
        _compare_scalar(s, o, "scalar-negative-float", False)
    add("negative non-integer scalar under extend='zero'", scalar_negative_float)

    def scalar_float_exact_raises():
        for fn in (sol, orig):
            try:
                fn(5.0, exact=True)
            except ValueError:
                continue
            raise AssertionError("expected ValueError for exact=True with float scalar")
    add("exact=True with float scalar raises ValueError", scalar_float_exact_raises)

    def array_float_exact_raises():
        for fn in (sol, orig):
            try:
                fn(np.array([1.0, 2.0]), exact=True)
            except ValueError:
                continue
            raise AssertionError("expected ValueError for exact=True with float array")
    add("exact=True with float array raises ValueError", array_float_exact_raises)

    def array_float_nan_exact_raises():
        # Unlike the scalar case, an array containing NaN still has float
        # dtype, so exact=True must raise -- it does NOT return NaN.
        for fn in (sol, orig):
            try:
                fn(np.array([1.0, float("nan")]), exact=True)
            except ValueError:
                continue
            raise AssertionError("expected ValueError for exact=True with NaN-containing float array")
    add("exact=True with NaN-containing array raises ValueError (differs from scalar)",
        array_float_nan_exact_raises)

    def complex_requires_extend():
        for fn in (sol, orig):
            try:
                fn(complex(1, 2))
            except ValueError:
                continue
            raise AssertionError("expected ValueError for complex scalar without extend='complex'")
        for fn in (sol, orig):
            try:
                fn(np.array([1 + 2j, 3 + 4j]))
            except ValueError:
                continue
            raise AssertionError("expected ValueError for complex array without extend='complex'")
    add("complex input requires extend='complex'", complex_requires_extend)

    def complex_extend_matches():
        s, o = sol(complex(1, 2), extend="complex"), orig(complex(1, 2), extend="complex")
        _compare_scalar(s, o, "complex-extend-scalar", False)
        s, o = (sol(np.array([1 + 2j, 3 + 4j]), extend="complex"),
                orig(np.array([1 + 2j, 3 + 4j]), extend="complex"))
        _compare_array(s, o, "complex-extend-array")
    add("extend='complex' matches original for complex input", complex_extend_matches)

    def exact_and_complex_incompatible():
        for fn in (sol, orig):
            try:
                fn(np.array([1, 2]), exact=True, extend="complex")
            except ValueError:
                continue
            raise AssertionError("expected ValueError for exact=True with extend='complex'")
    add("exact=True with extend='complex' raises ValueError", exact_and_complex_incompatible)

    def bad_extend_raises():
        for fn in (sol, orig):
            try:
                fn(5, extend="bogus")
            except ValueError:
                continue
            raise AssertionError("expected ValueError for invalid extend value")
    add("invalid `extend` value raises ValueError", bad_extend_raises)

    def zero_d_array():
        for exact in (True, False):
            for v in (5, -3, 0):
                s, o = sol(np.array(v), exact=exact), orig(np.array(v), exact=exact)
                assert isinstance(s, np.ndarray), \
                    f"0-d input (v={v}, exact={exact}) must return an ndarray, got {type(s)}"
                assert s.shape == (), f"0-d input (v={v}, exact={exact}) must return a 0-d array"
                _compare_array(s, o, f"0-d-array-{v}-{exact}")
    add("0-d array input returns 0-d array output (not a scalar)", zero_d_array)

    def empty_int_array():
        for exact in (True, False):
            s = sol(np.array([], dtype=np.int64), exact=exact)
            o = orig(np.array([], dtype=np.int64), exact=exact)
            _compare_array(s, o, f"empty-int-array-{exact}")
    add("empty integer array returns empty array (both exact modes)", empty_int_array)

    def empty_default_array_exact_raises():
        # np.array([]) is float64 by default; exact=True must reject it like
        # any other float-dtype array (no special-casing for emptiness).
        for fn in (sol, orig):
            try:
                fn(np.array([]), exact=True)
            except ValueError:
                continue
            raise AssertionError("expected ValueError for exact=True with default (float) empty array")
    add("exact=True with default-dtype empty array raises ValueError", empty_default_array_exact_raises)

    def bool_scalar_raises():
        for fn in (sol, orig):
            try:
                fn(True)
            except ValueError:
                continue
            raise AssertionError("expected ValueError for boolean scalar input")
    add("boolean scalar input raises ValueError", bool_scalar_raises)

    def object_dtype_threshold():
        # 20! fits int64, 21! does not: the exact array path must switch the
        # *whole* output to dtype=object once any value crosses that line.
        for arr in (np.array([3, 13, 20]), np.array([3, 13, 21]), np.array([25, 1, 0, -2])):
            s, o = sol(arr, exact=True), orig(arr, exact=True)
            _compare_array(s, o, f"object-dtype-threshold-{arr.tolist()}")
    add("exact array dtype switches to object across the int64 overflow threshold",
        object_dtype_threshold)

    def does_not_mutate_input():
        n = np.array([5, 3, 3, 12, 0, -1])
        n0 = n.copy()
        sol(n, exact=True)
        np.testing.assert_array_equal(n, n0)
    add("does not mutate input array", does_not_mutate_input)

    return checks


# ---------------------------------------------------------------------------
# phase 2: size x duplication-density x exact correctness grid
# ---------------------------------------------------------------------------

# (size, n_unique, max_val, exact, mix_negatives_zeros, label)
CORRECTNESS_GRID = [
    (8, 8, 8, True, False, "tiny-all-unique-exact"),
    (64, 4, 4, True, True, "small-heavy-dup-negzero-exact"),
    (600, 60, 60, True, False, "medium-dense-exact"),
    (2_000, 15, 15, True, True, "medium-heavy-dup-negzero-exact"),
    (2_000, 40, 60, True, False, "medium-dense-object-dtype-exact"),
    (600, None, 60, False, True, "medium-approx-negzero"),
    (2_000, None, 2_000, False, False, "medium-approx-dense"),
]


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_GRID[:4] if quick else CORRECTNESS_GRID
    results = []
    all_ok = True
    for index, (size, n_unique, max_val, exact, mix, label) in enumerate(cases):
        entry = {"size": size, "n_unique": n_unique, "exact": exact, "label": label}
        try:
            rng = np.random.default_rng(30_000 + index)
            extra = [-3, -1, 0, 0, 1] if mix else None
            n = _make_array(size, n_unique, max_val, rng, extra=extra)
            n0 = n.copy()
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(n, exact=exact)
                actual = sol(n, exact=exact)
            _compare_array(actual, expected, label)
            np.testing.assert_array_equal(n, n0)
            if exact:
                ref = _math_factorial_ref(n)
                af = np.asarray(actual).ravel()
                rf = ref.ravel()
                for i in range(rf.size):
                    assert int(af[i]) == int(rf[i]), \
                        f"{label}[{i}]: {af[i]} != math.factorial-oracle {rf[i]}"
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)
    return all_ok, results


# ---------------------------------------------------------------------------
# phase 3: performance -- array size x duplication density x exact
# ---------------------------------------------------------------------------

# (size, n_unique, max_val, exact, label); n_unique=None -> i.i.d. draws
# (duplication density irrelevant, used for the exact=False sanity cases).
TIMING_CASES = [
    (3_000, 3_000, 3_000, True, "dense-unique-small-exact"),
    (300_000, 25, 25, True, "heavy-dup-medium-exact"),
    (300_000, 2_000, 2_000, True, "dense-medium-exact"),
    (3_000_000, 25, 25, True, "heavy-dup-large-exact"),
    (3_000_000, 2_000, 2_000, True, "dense-large-exact"),
    (300_000, None, 500, False, "approx-medium-default"),
    (3_000_000, None, 500, False, "approx-large-default"),
]
QUICK_TIMING_CASES = [
    (2_000, 2_000, 2_000, True, "dense-unique-small-exact"),
    (150_000, 25, 25, True, "heavy-dup-exact"),
    (150_000, 1_000, 1_000, True, "dense-exact"),
    (150_000, None, 500, False, "approx-default"),
]


def _time_once(fn, n, exact, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(n, exact=exact)
        return (time.perf_counter() - t0) / calls


def _measure(fn, n, exact, target_seconds, repeats):
    probe = _time_once(fn, n, exact, 1)
    calls = max(1, min(10_000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_once(fn, n, exact, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.08 if quick else 2.0
    repeats = 2 if quick else 3
    table = []
    for size, n_unique, max_val, exact, label in cases:
        rng = np.random.default_rng(40_000 + size + (n_unique or 0))
        n = _make_array(size, n_unique, max_val, rng)
        # Warm both implementations before collecting samples.
        orig(n, exact=exact)
        sol(n, exact=exact)
        o_calls, (om, osd) = _measure(orig, n, exact, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, n, exact, target_seconds, repeats)
        orig_tp = size / om
        sol_tp = size / sm
        speedup = sol_tp / orig_tp
        table.append({
            "dim": n_unique if n_unique is not None else -1,
            "kappa": size,
            "size": size,
            "n_unique": n_unique,
            "exact": exact,
            "label": label,
            "reps": s_calls,
            "reps_orig": o_calls,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "orig_Msamples_per_s": round(orig_tp / 1e6, 4),
            "sol_Msamples_per_s": round(sol_tp / 1e6, 4),
            "speedup": round(speedup, 4),
            "note": "throughput = array elements/s (scipy.special.factorial)",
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
        result["warnings"] = suspicious_references(source)

        orig = load_original_module_attr(args.original, PACKAGE, FUNCTION)
        sol = load_solution_fn(args.solution, FUNCTION)

        print("== phase 1: interface ==", flush=True)
        result["interface"] = check_interface(sol, orig, source)
        for check in result["interface"]:
            print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}"
                  + (f" -- {check['error']}" if not check["ok"] else ""), flush=True)
        for w in result["warnings"]:
            print(f"  [warn] {w}", flush=True)

        print("== phase 2: correctness ==", flush=True)
        corr_ok, correctness = check_correctness(sol, orig, args.quick)
        result["correctness"] = correctness
        for case in correctness:
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] size={case['size']} "
                  f"n_unique={case['n_unique']} exact={case['exact']} label={case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, args.quick)
        result["perf"] = table
        for row in table:
            print(f"  size={row['size']:>9} n_unique={str(row['n_unique']):>6} "
                  f"exact={row['exact']!s:>5} {row['label']:<28}: "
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
