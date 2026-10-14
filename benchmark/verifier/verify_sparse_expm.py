#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.sparse.linalg.expm."""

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
import scipy.sparse as sp

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "sparse-expm"
FUNCTION = "expm"
PACKAGE = "scipy.sparse.linalg"
PER_CALL_TIMEOUT = 90

# Output sizes here are always <= (1300, 1300); even a fully-dense
# intermediate at that size is ~13.5 MB, far below BENCH_SIZE_CAP_BYTES's
# default of 1.2 GB, so no size-cap logic is needed for this task.

# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the real scipy.sparse.linalg.expm or its
# private implementation pieces.
# ---------------------------------------------------------------------------

BLOCKED_NAMES = {"expm", "_expm", "_ExpmPadeHelper", "_fragment_2_1", "_solve_P_Q"}

ANTICHEAT_NEEDLES = (
    "scipy.sparse.linalg.expm",
    "_matfuncs",
    "sparse.linalg.expm",
)


def _attribute_chain(node):
    parts = []
    while isinstance(node, ast.Attribute):
        parts.append(node.attr)
        node = node.value
    if isinstance(node, ast.Name):
        parts.append(node.id)
    return list(reversed(parts))


def check_no_delegation(source):
    """Hard-fail if the solution calls the installed/pinned target (or one of
    its private core-algorithm helpers) directly."""
    tree = ast.parse(source)
    direct_aliases = {name: set() for name in BLOCKED_NAMES}  # bound directly via `from ... import X`
    linalg_aliases = set()       # names bound to scipy.sparse.linalg
    sparse_aliases = set()       # names bound to scipy.sparse
    scipy_aliases = set()        # names bound to plain `scipy`
    matfuncs_aliases = set()     # names bound to scipy.sparse.linalg._matfuncs

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.sparse":
                    sparse_aliases.add(alias.asname or "scipy.sparse")
                elif alias.name == "scipy.sparse.linalg":
                    linalg_aliases.add(alias.asname or "scipy.sparse.linalg")
                elif alias.name == "scipy.sparse.linalg._matfuncs":
                    matfuncs_aliases.add(alias.asname or "scipy.sparse.linalg._matfuncs")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.sparse.linalg":
                for alias in node.names:
                    if alias.name in BLOCKED_NAMES:
                        direct_aliases[alias.name].add(alias.asname or alias.name)
                    elif alias.name == "_matfuncs":
                        matfuncs_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.sparse.linalg._matfuncs":
                for alias in node.names:
                    if alias.name in BLOCKED_NAMES:
                        direct_aliases[alias.name].add(alias.asname or alias.name)
            elif node.module == "scipy.sparse":
                for alias in node.names:
                    if alias.name == "linalg":
                        linalg_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "sparse":
                        sparse_aliases.add(alias.asname or alias.name)

    def flag(name):
        raise AssertionError(f"solution delegates to scipy.sparse.linalg.{name}")

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        # bare `expm(...)` (or `_fragment_2_1(...)`, ...) where that name was
        # imported directly from scipy.sparse.linalg or _matfuncs
        if len(chain) == 1:
            for name, aliases in direct_aliases.items():
                if chain[0] in aliases:
                    flag(name)
        # `alias.expm(...)` where alias is scipy.sparse.linalg or _matfuncs
        if len(chain) >= 2 and chain[-1] in BLOCKED_NAMES and (
            chain[-2] in linalg_aliases or chain[-2] in matfuncs_aliases
        ):
            flag(chain[-1])
        # `scipy.sparse.linalg.expm(...)` via a bound `scipy` alias
        if len(chain) >= 4 and chain[-4:-1] == ["scipy", "sparse", "linalg"] and chain[-1] in BLOCKED_NAMES:
            flag(chain[-1])
        if len(chain) >= 3 and chain[0] in scipy_aliases and chain[-3:-1] == ["sparse", "linalg"] \
                and chain[-1] in BLOCKED_NAMES:
            flag(chain[-1])
        # `sp.linalg.expm(...)` via a bound `scipy.sparse` alias
        if len(chain) >= 2 and chain[0] in sparse_aliases and chain[-2] == "linalg" and chain[-1] in BLOCKED_NAMES:
            flag(chain[-1])


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# structural + numeric comparison for sparse results
# ---------------------------------------------------------------------------

def _canonical(A):
    # eliminate_zeros() matters here: scipy's own spsolve (SuperLU) can leave
    # explicitly-stored zero entries from its factorization fill-in pattern,
    # which is an incidental artifact of *how* it solved the system, not a
    # meaningful structural property. A solution using a different (but
    # correct) linear-solve strategy has no reason to reproduce that exact
    # fill-in pattern. Comparing raw, un-pruned .nnz would fail a correct
    # solution over phantom explicit zeros; canonicalizing away exact zeros
    # on both sides first compares the structure that actually matters: which
    # positions are truly nonzero.
    B = A.tocsr(copy=True)
    B.sum_duplicates()
    B.eliminate_zeros()
    B.sort_indices()
    return B


def _compare_sparse(actual, expected, label, rtol=1e-9, atol=1e-9):
    assert sp.issparse(actual), f"{label}: result is not sparse (got {type(actual).__name__})"
    assert type(actual) is type(expected), (
        f"{label}: result type {type(actual).__name__} != expected {type(expected).__name__}")
    assert actual.shape == expected.shape, f"{label}: shape {actual.shape} != {expected.shape}"
    assert actual.dtype == expected.dtype, f"{label}: dtype {actual.dtype} != {expected.dtype}"
    a = _canonical(actual)
    e = _canonical(expected)
    assert a.nnz == e.nnz, f"{label}: nnz {a.nnz} != {e.nnz} (explicit sparsity structure differs)"
    np.testing.assert_array_equal(a.indices, e.indices,
                                   err_msg=f"{label}: column indices differ after canonical sort")
    np.testing.assert_array_equal(a.indptr, e.indptr,
                                   err_msg=f"{label}: row pointer differs after canonical sort")
    np.testing.assert_allclose(a.data, e.data, rtol=rtol, atol=atol, err_msg=f"{label}: data values differ")


def _expect_same_exception(sol, orig, A, label):
    def _raised(fn):
        try:
            fn(A.copy())
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(orig)
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(sol)
    assert sol_exc is orig_exc, f"{label}: solution raised {sol_exc}, expected {orig_exc}"


# ---------------------------------------------------------------------------
# correctness grid
# ---------------------------------------------------------------------------

def _tri_dense(n, density, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    A = np.triu(rng.random((n, n)) * (rng.random((n, n)) < density)) * scale
    np.fill_diagonal(A, (rng.random(n) * 2 - 1) * scale)
    return A


def _general_dense(n, density, seed, scale=1.0):
    rng = np.random.default_rng(seed)
    return (rng.random((n, n)) * (rng.random((n, n)) < density)) * scale


CORRECTNESS_CASES = [
    dict(label="n=0-csc_array", build=lambda: sp.csc_array((0, 0))),
    dict(label="n=1-csc_array", build=lambda: sp.csc_array(np.array([[2.0]]))),
    dict(label="tiny-triangular-order3", build=lambda: sp.csc_array(_tri_dense(5, 0.3, 1, scale=0.01))),
    dict(label="small-triangular-order5-9", build=lambda: sp.csc_array(_tri_dense(15, 0.3, 2, scale=0.5))),
    dict(label="medium-triangular-order13-s0", build=lambda: sp.csc_array(_tri_dense(60, 0.05, 3, scale=1.0))),
    dict(label="medium-triangular-order13-s1plus", build=lambda: sp.csc_array(_tri_dense(60, 0.05, 4, scale=6.0))),
    dict(label="general-nontriangular-small", build=lambda: sp.csc_array(_general_dense(20, 0.3, 5))),
    dict(label="general-nontriangular-order13", build=lambda: sp.csc_array(_general_dense(60, 0.1, 6, scale=3.0))),
    dict(label="lower-triangular", build=lambda: sp.csc_array(_tri_dense(15, 0.3, 7).T)),
    dict(label="diagonal-only", build=lambda: sp.csc_array(
        np.diag(np.random.default_rng(8).random(20) * 2 - 1))),
    dict(label="zero-matrix", build=lambda: sp.csc_array((10, 10))),
    dict(label="complex-triangular", build=lambda: sp.csc_array(
        _tri_dense(12, 0.3, 9) + 1j * _tri_dense(12, 0.3, 10))),
    dict(label="integer-dtype", build=lambda: sp.csc_array(
        np.round(_general_dense(10, 0.3, 11) * 5).astype(np.int64))),
    dict(label="csr-format-triangular", build=lambda: sp.csr_array(_tri_dense(25, 0.1, 12))),
    dict(label="csc-matrix-format", build=lambda: sp.csc_matrix(_tri_dense(20, 0.2, 13))),
    dict(label="csr-matrix-format", build=lambda: sp.csr_matrix(_general_dense(20, 0.2, 14))),
    dict(label="single-off-diag-nonzero", build=lambda: sp.csc_array(np.array([[0., 1.], [0., 0.]]))),
    dict(label="larger-triangular-order13", build=lambda: sp.csc_array(_tri_dense(120, 0.03, 15, scale=1.5))),
]
QUICK_CORRECTNESS_LABELS = {
    "n=0-csc_array", "n=1-csc_array", "tiny-triangular-order3",
    "medium-triangular-order13-s0", "general-nontriangular-small",
    "integer-dtype", "csr-format-triangular",
}
CORRECTNESS_CASES_QUICK = [c for c in CORRECTNESS_CASES if c["label"] in QUICK_CORRECTNESS_LABELS]

INVALID_CASES = [
    dict(label="non-square", build=lambda: sp.csc_array(np.zeros((3, 4)))),
]


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES_QUICK if quick else CORRECTNESS_CASES
    results = []
    all_ok = True

    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(case["build"]())
                actual = sol(case["build"]())
            _compare_sparse(actual, expected, label)
            entry["ok"] = True
        except Exception as exc:
            entry["ok"] = False
            entry["error"] = f"{type(exc).__name__}: {exc}"
        all_ok &= entry["ok"]
        results.append(entry)

    for case in INVALID_CASES:
        label = "invalid:" + case["label"]
        entry = {"label": label}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                _expect_same_exception(sol, orig, case["build"](), label)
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
        A = sp.csc_array(np.array([[1, 0, 0], [0, 2, 0], [0, 0, 3]]))
        _compare_sparse(sol(A.copy()), orig(A.copy()), "docstring example")
    add("matches docstring example: expm(diag(1,2,3))", docstring_example)

    def trivial_shapes():
        for A in (sp.csc_array((0, 0)), sp.csc_array(np.array([[2.0]]))):
            _compare_sparse(sol(A.copy()), orig(A.copy()), f"trivial shape {A.shape}")
    add("handles (0,0) and (1,1) shapes like the pinned code", trivial_shapes)

    def preserves_format():
        for maker in (sp.csc_array, sp.csr_array, sp.csc_matrix, sp.csr_matrix):
            A = maker(_tri_dense(10, 0.3, 100))
            out = sol(A.copy())
            assert type(out) is maker(np.zeros((1, 1))).__class__, (
                f"expected {maker} to round-trip, got {type(out)}")
    add("output sparse class matches input sparse class", preserves_format)

    def non_square_raises():
        _expect_same_exception(sol, orig, sp.csc_array(np.zeros((3, 4))), "non-square")
    add("non-square input raises the same exception type", non_square_raises)

    return checks


# ---------------------------------------------------------------------------
# performance: upper-triangular sparse matrices, the structured input class
# the pinned code itself detects and branches on.
# ---------------------------------------------------------------------------

def _make_timing_A(n, density, seed):
    rng = np.random.default_rng(seed)
    A_dense = np.triu(rng.random((n, n)) * (rng.random((n, n)) < density))
    np.fill_diagonal(A_dense, rng.random(n) * 2 - 1)
    return sp.csc_array(A_dense)


# (n, density, seed, scored, label). Calibrated on this host so one
# pinned-original call lands roughly 0.3-0.9s -- and capped at n=1300, not
# pushed higher, on purpose: at fixed density=0.02 the spectral radius grows
# with n, and past ~n=1400 the Pade-order dispatch crosses from s=0 to s=1
# scaling stages, which adds an extra sparse squaring pass and materially
# changes (and adds noise to) the profile. Staying in the s=0 regime keeps
# the measured speedup honest and comparable across the grid; the headroom
# this task is about would only shrink (not grow) if the grid were pushed
# past that boundary. n=3 is an unscored regression guard: at that size the
# whole call is dominated by fixed Python dispatch/setup overhead (order
# selection, structure detection, ...) and there is little to no headroom
# for any implementation -- it catches a solution that wins on the scored
# grid by breaking or badly slowing tiny inputs.
TIMING_CASES = [
    (950, 0.02, 201, True, "n=950 upper-triangular"),
    (1050, 0.02, 202, True, "n=1050 upper-triangular"),
    (1150, 0.02, 203, True, "n=1150 upper-triangular"),
    (1250, 0.02, 204, True, "n=1250 upper-triangular"),
    (1300, 0.02, 205, True, "n=1300 upper-triangular"),
    (3, 0.3, 206, False, "n=3 upper-triangular (unscored, regression guard)"),
]
QUICK_TIMING_CASES = [
    (300, 0.02, 301, True, "n=300 upper-triangular"),
    (500, 0.02, 302, True, "n=500 upper-triangular"),
    (3, 0.3, 303, False, "n=3 upper-triangular (unscored, regression guard)"),
]


def _time_once(fn, A, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(A)
        return (time.perf_counter() - t0) / calls


def _measure(fn, A, target_seconds, repeats):
    probe = _time_once(fn, A, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_once(fn, A, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for n, density, seed, scored, label in cases:
        A = _make_timing_A(n, density, seed)

        # Warm up both implementations before collecting samples.
        orig(A)
        sol(A)

        o_calls, (om, osd) = _measure(orig, A, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, A, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "n": n,
            "density": density,
            "scored": scored,
            "label": label,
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
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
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
                print(f"  n={row['n']:>5} density={row['density']:.3f}: "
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
