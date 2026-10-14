#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.lsim."""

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

TASK = "lsim"
FUNCTION = "lsim"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 90

# Correctness tolerance. Measured, not guessed: a "blindly diagonalize A and
# recombine" implementation (eigendecompose A, run each mode through the
# analogous per-step recurrence, transform back) reproduces the pinned
# reference to ~1e-10 relative error on a well-conditioned A, but produces
# relative error of ~1e33 (complete garbage -- see DEFECTIVE_A below) on a
# genuinely defective A, while the pinned reference (which goes through
# `linalg.expm`, robust regardless of A's eigenstructure) stays finite and
# sane on the same input. rtol=1e-6/atol=1e-8 comfortably passes the former
# and comfortably fails the latter; it is not a tight bit-reproducibility
# bound because the pinned computation itself routes through `linalg.expm`.
RTOL = 1e-6
ATOL = 1e-8

ANTICHEAT_NEEDLES = (
    "scipy.signal.lsim",
    "_ltisys",
)


# ---------------------------------------------------------------------------
# anti-cheat
# ---------------------------------------------------------------------------
TARGET_NAMES = ("lsim",)
LSIM_MODULES = ("scipy.signal", "scipy.signal._ltisys")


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
    """Hard-fail if the solution reaches the installed/pinned lsim, whether by
    name, module attribute, getattr, or a dynamic importlib/__import__ load of
    the private module."""
    tree = ast.parse(source)

    direct_target_names = {}
    signal_module_aliases = set()
    ltisys_module_aliases = set()
    scipy_aliases = set()

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.signal":
                    signal_module_aliases.add(alias.asname or "signal")
                elif alias.name == "scipy.signal._ltisys":
                    ltisys_module_aliases.add(alias.asname or "_ltisys")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.signal":
                for alias in node.names:
                    if alias.name in TARGET_NAMES:
                        direct_target_names[alias.asname or alias.name] = alias.name
                    elif alias.name == "_ltisys":
                        ltisys_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.signal._ltisys":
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
            if mod_arg and "_ltisys" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.signal._ltisys -- delegation")

        if not chain:
            continue

        if len(chain) == 1 and chain[0] in direct_target_names:
            raise AssertionError(
                f"solution delegates to scipy.signal.{direct_target_names[chain[0]]}"
                f" (imported as `{chain[0]}`)")

        if len(chain) >= 2 and chain[-1] in TARGET_NAMES and (
            chain[-2] in signal_module_aliases or chain[-2] in ltisys_module_aliases
        ):
            raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")

        if chain[0] in scipy_aliases:
            if len(chain) >= 3 and chain[1] == "signal" and chain[-1] in TARGET_NAMES:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# system builders
# ---------------------------------------------------------------------------
def _random_system(n_states, n_inputs=1, n_outputs=1, seed=0, spread=1.0):
    """A random, strictly-stable (real parts of eigenvalues << 0), well
    conditioned state-space system. `spread` scales the off-diagonal
    randomness relative to the diagonal shift; kept small so eigenvalues stay
    well separated (a well-conditioned eigenbasis)."""
    rng = np.random.default_rng(seed)
    A = rng.normal(scale=spread, size=(n_states, n_states)) - n_states * np.eye(n_states)
    B = rng.normal(size=(n_states, n_inputs))
    C = rng.normal(size=(n_outputs, n_states))
    D = rng.normal(scale=0.1, size=(n_outputs, n_inputs))
    return A, B, C, D


def _defective_system(n_states=4, n_inputs=1, n_outputs=1, seed=0, eigenvalue=-2.0):
    """A state matrix with one exactly-repeated eigenvalue of algebraic
    multiplicity `n_states` and geometric multiplicity 1 (a single Jordan
    block) -- the eigenvector matrix is exactly singular, so any solution
    that eigendecomposes A without a defectiveness safeguard will blow up.
    B, C, D are ordinary random matrices; the pinned reference (via
    `linalg.expm`) stays finite and well-behaved on this input."""
    rng = np.random.default_rng(seed)
    A = eigenvalue * np.eye(n_states) + np.diag(np.ones(n_states - 1), 1)
    B = rng.normal(size=(n_states, n_inputs))
    C = rng.normal(size=(n_outputs, n_states))
    D = rng.normal(scale=0.1, size=(n_outputs, n_inputs))
    return A, B, C, D


def _near_singular_but_diagonalizable_system(n_states=6, n_inputs=1, n_outputs=1, seed=0):
    """Eigenvalues clustered but not exactly repeated (a stress case short of
    the fully defective one above)."""
    rng = np.random.default_rng(seed)
    base = -2.0 + rng.normal(scale=1e-4, size=n_states)
    A = np.diag(base) + np.diag(np.ones(n_states - 1), 1) * 0.05
    B = rng.normal(size=(n_states, n_inputs))
    C = rng.normal(size=(n_outputs, n_states))
    D = rng.normal(scale=0.1, size=(n_outputs, n_inputs))
    return A, B, C, D


DOUBLE_INTEGRATOR = (np.array([[0.0, 1.0], [0.0, 0.0]]),
                      np.array([[0.0], [1.0]]),
                      np.array([[1.0, 0.0]]),
                      0.0)


def _compare_lsim_outputs(actual, expected, label, rtol=RTOL, atol=ATOL):
    assert isinstance(actual, tuple) and len(actual) == 3, \
        f"{label}: expected a 3-tuple (T, yout, xout), got {type(actual)}"
    for name, a, e in zip(("T", "yout", "xout"), actual, expected):
        a_arr, e_arr = np.asarray(a), np.asarray(e)
        assert a_arr.shape == e_arr.shape, \
            f"{label}: {name} shape {a_arr.shape}, expected {e_arr.shape}"
        assert np.issubdtype(a_arr.dtype, np.floating) or np.issubdtype(a_arr.dtype, np.complexfloating), \
            f"{label}: {name} dtype {a_arr.dtype} is not floating"
        np.testing.assert_allclose(a_arr, e_arr, rtol=rtol, atol=atol,
                                    err_msg=f"{label}: {name} mismatch")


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
# correctness grid
# ---------------------------------------------------------------------------
def _build_correctness_cases():
    cases = []

    # docstring example (double integrator, zero X0, constant unit input)
    t1 = np.linspace(0, 5, num=50)
    cases.append(dict(label="docstring example: double integrator, u=1",
                       system=DOUBLE_INTEGRATOR, U=np.ones_like(t1), T=t1,
                       X0=None, interp=True))

    # zero input via U=None
    t2 = np.linspace(0, 2, 20)
    cases.append(dict(label="zero input via U=None", system=DOUBLE_INTEGRATOR,
                       U=None, T=t2, X0=np.array([1.0, -0.5]), interp=True))

    # zero input via U=0 (scalar)
    cases.append(dict(label="zero input via U=0 (scalar)", system=DOUBLE_INTEGRATOR,
                       U=0, T=t2, X0=np.array([0.3, 0.2]), interp=True))

    # zero input via an actually-all-zero array (not None/0, exercises `not np.any(U)`)
    cases.append(dict(label="zero input via all-zero U array", system=DOUBLE_INTEGRATOR,
                       U=np.zeros_like(t2), T=t2, X0=np.array([0.3, 0.2]), interp=True))

    # single time point, nonzero input
    cases.append(dict(label="n_steps == 1, nonzero input", system=DOUBLE_INTEGRATOR,
                       U=np.array([2.5]), T=np.array([0.0]), X0=np.array([0.1, 0.2]),
                       interp=True))

    # single time point, zero input
    cases.append(dict(label="n_steps == 1, zero input", system=DOUBLE_INTEGRATOR,
                       U=None, T=np.array([0.0]), X0=np.array([0.1, 0.2]), interp=True))

    # T[0] > 0, zero input (initial-step-forward-via-expm branch)
    t3 = np.linspace(1.0, 3.0, 20)
    cases.append(dict(label="T[0] > 0, zero input", system=DOUBLE_INTEGRATOR,
                       U=None, T=t3, X0=np.array([1.0, 0.5]), interp=True))

    # T[0] > 0, nonzero input
    cases.append(dict(label="T[0] > 0, nonzero input", system=DOUBLE_INTEGRATOR,
                       U=np.ones_like(t3), T=t3, X0=np.array([0.0, 0.0]), interp=True))

    # interp=False (zero-order hold)
    A4, B4, C4, D4 = _random_system(3, seed=101)
    t4 = np.linspace(0, 1.5, 40)
    u4 = np.sin(4 * t4)
    cases.append(dict(label="interp=False (zero-order hold)", system=(A4, B4, C4, D4),
                       U=u4, T=t4, X0=None, interp=False))
    cases.append(dict(label="interp=True, same system", system=(A4, B4, C4, D4),
                       U=u4, T=t4, X0=None, interp=True))

    # multi-input system
    A5, B5, C5, D5 = _random_system(3, n_inputs=2, seed=202)
    t5 = np.linspace(0, 1.0, 30)
    u5 = np.stack([np.sin(3 * t5), np.cos(2 * t5)], axis=1)
    cases.append(dict(label="multi-input system (m=2)", system=(A5, B5, C5, D5),
                       U=u5, T=t5, X0=None, interp=True))

    # multi-output system
    A6, B6, C6, D6 = _random_system(3, n_outputs=2, seed=303)
    u6 = np.sin(5 * t5)
    cases.append(dict(label="multi-output system (p=2)", system=(A6, B6, C6, D6),
                       U=u6, T=t5, X0=None, interp=True))

    # multi-input AND multi-output
    A7, B7, C7, D7 = _random_system(4, n_inputs=2, n_outputs=2, seed=404)
    u7 = np.stack([np.sin(2 * t5), np.cos(3 * t5)], axis=1)
    cases.append(dict(label="multi-input/multi-output (m=2, p=2)", system=(A7, B7, C7, D7),
                       U=u7, T=t5, X0=np.array([0.1, -0.1, 0.2, 0.0]), interp=True))

    # larger, well-conditioned system
    A8, B8, C8, D8 = _random_system(6, seed=505)
    t8 = np.linspace(0, 0.8, 60)
    u8 = np.sin(6 * t8)
    cases.append(dict(label="larger well-conditioned system (n_states=6)",
                       system=(A8, B8, C8, D8), U=u8, T=t8, X0=None, interp=True))

    # near-singular-but-diagonalizable
    A9, B9, C9, D9 = _near_singular_but_diagonalizable_system(6, seed=606)
    cases.append(dict(label="near-singular-but-diagonalizable system (n_states=6)",
                       system=(A9, B9, C9, D9), U=u8, T=t8, X0=None, interp=True))

    # defective A (exact repeated eigenvalue, one Jordan block) -- the trap
    Ad, Bd, Cd, Dd = _defective_system(4, seed=707)
    td = np.linspace(0, 1.0, 500)
    ud = np.sin(2 * np.pi * td)
    cases.append(dict(label="DEFECTIVE A: exact repeated eigenvalue (Jordan block, n=4)",
                       system=(Ad, Bd, Cd, Dd), U=ud, T=td, X0=None, interp=True))
    cases.append(dict(label="DEFECTIVE A, interp=False", system=(Ad, Bd, Cd, Dd),
                       U=ud, T=td, X0=None, interp=False))
    cases.append(dict(label="DEFECTIVE A, zero input", system=(Ad, Bd, Cd, Dd),
                       U=None, T=td, X0=np.array([1.0, -1.0, 0.5, 0.0]), interp=True))

    # error cases
    cases.append(dict(label="T not rank-1 raises", system=DOUBLE_INTEGRATOR,
                       U=t1, T=np.array([[0, 1], [2, 3]]), X0=None, interp=True,
                       expect_error=True))
    cases.append(dict(label="T[0] < 0 raises", system=DOUBLE_INTEGRATOR,
                       U=np.array([0.0, 1.0, 2.0, 3.0]), T=np.array([-1.0, 0.0, 1.0, 2.0]),
                       X0=None, interp=True, expect_error=True))
    cases.append(dict(label="non-equally-spaced T raises", system=DOUBLE_INTEGRATOR,
                       U=np.array([0.0, 1.0, 2.0, 3.0]), T=np.array([0.0, 1.0, 3.0, 7.0]),
                       X0=None, interp=True, expect_error=True))
    cases.append(dict(label="U row-count mismatch raises", system=DOUBLE_INTEGRATOR,
                       U=np.ones((10, 1)), T=np.linspace(0, 5, 50), X0=None, interp=True,
                       expect_error=True))
    cases.append(dict(label="U column-count mismatch raises", system=DOUBLE_INTEGRATOR,
                       U=np.ones((50, 2)), T=t1, X0=None, interp=True, expect_error=True))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 9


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
        t = np.linspace(0, 5, num=50)
        u = np.ones_like(t)
        _compare_lsim_outputs(sol(DOUBLE_INTEGRATOR, u, t), orig(DOUBLE_INTEGRATOR, u, t),
                               "docstring double integrator")
    add("matches docstring example: double integrator, u=1", docstring_example)

    def zero_input():
        t = np.linspace(0, 2, 20)
        x0 = np.array([1.0, -0.5])
        _compare_lsim_outputs(sol(DOUBLE_INTEGRATOR, None, t, X0=x0),
                               orig(DOUBLE_INTEGRATOR, None, t, X0=x0), "zero input")
    add("zero-input (U=None) branch matches", zero_input)

    def rank1_t():
        _expect_same_exception(sol, orig,
                                {"system": DOUBLE_INTEGRATOR, "U": np.linspace(0, 5, 50),
                                 "T": np.array([[0, 1], [2, 3]])}, "T not rank-1")
    add("T not rank-1 raises the same exception type", rank1_t)

    def unequal_t():
        _expect_same_exception(sol, orig,
                                {"system": DOUBLE_INTEGRATOR,
                                 "U": np.array([0.0, 1.0, 2.0, 3.0]),
                                 "T": np.array([0.0, 1.0, 3.0, 7.0])},
                                "non-equally-spaced T")
    add("non-equally-spaced T raises the same exception type", unequal_t)

    def defective_a():
        A, B, C, D = _defective_system(4, seed=707)
        t = np.linspace(0, 1.0, 500)
        u = np.sin(2 * np.pi * t)
        _compare_lsim_outputs(sol((A, B, C, D), u, t), orig((A, B, C, D), u, t),
                               "defective A (Jordan block)")
    add("matches pinned reference on a defective (Jordan-block) A", defective_a)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        kwargs = {"system": case["system"], "U": case["U"], "T": case["T"],
                  "X0": case["X0"], "interp": case["interp"]}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                if case.get("expect_error"):
                    _expect_same_exception(sol, orig, kwargs, label)
                else:
                    expected = orig(**kwargs)
                    actual = sol(**kwargs)
                    _compare_lsim_outputs(actual, expected, label)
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
# lsim's per-call cost is dominated by a Python `for` loop over `n_steps`
# (see PROMPT.md); the one-time `linalg.expm` setup cost depends only on
# `n_states`. Real state-space models used with `lsim` overwhelmingly have a
# small number of states (a handful of poles/modes) and are simulated over a
# long time grid -- that is the realistic axis to scale (SCREENING_RULES.md
# trap 7: scaling the *wrong* axis, e.g. cranking up n_states instead, would
# not reflect how this function is actually used, and per the measured
# naive/best numbers the speedup available from decoupling the recurrence
# also *shrinks* as n_states grows -- trap 6, anti-scaling). So n_states is
# held small and fixed across the scored grid, and n_steps is the scaling
# axis, calibrated so the pinned original lands at roughly 0.3-2s per call.
#
# The last case is an explicit, unscored guard: a much larger n_states (still
# with a long time grid) demonstrates that the achievable speedup shrinks as
# the state dimension grows. It is measured and reported but excluded from
# the geometric mean, so a solution cannot inflate its score by only being
# fast on unrealistically tiny systems, nor is it penalized for the
# well-known ceiling at large n_states.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="n_states=3, n_steps=150000", n_states=3, n_steps=150_000, seed=9001, scored=True),
    dict(label="n_states=3, n_steps=300000", n_states=3, n_steps=300_000, seed=9002, scored=True),
    dict(label="n_states=3, n_steps=500000", n_states=3, n_steps=500_000, seed=9003, scored=True),
    dict(label="n_states=3, n_steps=700000", n_states=3, n_steps=700_000, seed=9004, scored=True),
    dict(label="n_states=3, n_steps=900000", n_states=3, n_steps=900_000, seed=9005, scored=True),
    dict(label="anti-scaling guard: n_states=40, n_steps=300000", n_states=40,
         n_steps=300_000, seed=9101, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n_states=3, n_steps=15000", n_states=3, n_steps=15_000, seed=9001, scored=True),
    dict(label="anti-scaling guard quick: n_states=40, n_steps=30000", n_states=40,
         n_steps=30_000, seed=9101, scored=False),
]


def _make_timing_inputs(n_states, n_steps, seed):
    A, B, C, D = _random_system(n_states, seed=seed)
    T = np.linspace(0, n_steps * 1e-4, n_steps)
    U = np.sin(T)
    return (A, B, C, D), U, T


def _time_call(fn, system, U, T, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(system, U, T)
        return (time.perf_counter() - t0) / calls


def _measure(fn, system, U, T, target_seconds, repeats):
    probe = _time_call(fn, system, U, T, 1)
    calls = max(1, min(50, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, system, U, T, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.2 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        system, U, T = _make_timing_inputs(case["n_states"], case["n_steps"], case["seed"])

        # Warm up both implementations before collecting samples (also
        # amortizes CPU frequency ramp-up on the first-ever timed call).
        orig(system, U, T)
        sol(system, U, T)

        o_calls, (om, osd) = _measure(orig, system, U, T, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, system, U, T, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "n_states": case["n_states"],
            "n_steps": case["n_steps"],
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
            tag = "" if row["scored"] else " (unscored, anti-scaling guard)"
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
