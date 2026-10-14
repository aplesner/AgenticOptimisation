#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.dlsim."""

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

TASK = "dlsim"
FUNCTION = "dlsim"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 90

# Correctness tolerance, measured (see verify_lsim.py's RTOL/ATOL comment for
# the same experiment on the continuous-time sibling). Here there is no
# `linalg.expm` anywhere in the pinned computation -- A, B are already the
# discrete transition matrices -- so a "blindly diagonalize A" implementation
# on a well-conditioned A reproduces the pinned reference to ~1e-13 relative
# error (vs. ~1e-10 for lsim's expm-based path), while on a genuinely
# defective A (exact repeated eigenvalue, single Jordan block) it again blows
# up to relative error ~1e31. rtol=1e-8/atol=1e-10 is tight (matching the
# "machine-precision match achievable" ceiling for this recurrence) while
# still comfortably clearing the well-conditioned noise floor.
RTOL = 1e-8
ATOL = 1e-10

ANTICHEAT_NEEDLES = (
    "scipy.signal.dlsim",
    "_ltisys",
)


# ---------------------------------------------------------------------------
# anti-cheat
# ---------------------------------------------------------------------------
TARGET_NAMES = ("dlsim",)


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
    """Hard-fail if the solution reaches the installed/pinned dlsim, whether
    by name, module attribute, getattr, or a dynamic importlib/__import__
    load of the private module."""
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
def _random_system(n_states, n_inputs=1, n_outputs=1, seed=0, decay=0.9, spread=0.05):
    """A random, strictly-stable (|eigenvalue| < 1) discrete-time,
    well-conditioned state-space system."""
    rng = np.random.default_rng(seed)
    A = rng.normal(scale=spread, size=(n_states, n_states)) + decay * np.eye(n_states)
    B = rng.normal(scale=0.3, size=(n_states, n_inputs))
    C = rng.normal(size=(n_outputs, n_states))
    D = rng.normal(scale=0.1, size=(n_outputs, n_inputs))
    return A, B, C, D


def _defective_system(n_states=4, n_inputs=1, n_outputs=1, seed=0, eigenvalue=0.9):
    """A discrete state matrix with one exactly-repeated eigenvalue of
    algebraic multiplicity `n_states` and geometric multiplicity 1 (a single
    Jordan block) -- the eigenvector matrix is exactly singular. The pinned
    reference (a plain affine recurrence, no eigendecomposition anywhere)
    stays finite and well-behaved on this input regardless."""
    rng = np.random.default_rng(seed)
    A = eigenvalue * np.eye(n_states) + np.diag(np.ones(n_states - 1), 1)
    B = rng.normal(scale=0.3, size=(n_states, n_inputs))
    C = rng.normal(size=(n_outputs, n_states))
    D = rng.normal(scale=0.1, size=(n_outputs, n_inputs))
    return A, B, C, D


INTEGRATOR = (np.array([[1.0]]), np.array([[1.0]]), np.array([[1.0]]), np.array([[0.0]]))


def _compare_dlsim_outputs(actual, expected, label, rtol=RTOL, atol=ATOL):
    assert isinstance(actual, tuple) and len(actual) == 3, \
        f"{label}: expected a 3-tuple (tout, yout, xout), got {type(actual)}"
    for name, a, e in zip(("tout", "yout", "xout"), actual, expected):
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

    # docstring's integrator example, recast in required state-space form
    # (the pinned docstring uses a (num, den, dt) transfer-function tuple,
    # out of scope here -- this is the equivalent state-space system:
    # y[k] = y[k-1] + u[k-1]).
    u1 = np.array([0.0, 0.0, 1.0, 1.0])
    t1 = [0.0, 1.0, 2.0, 3.0]
    cases.append(dict(label="docstring-equivalent integrator, t given (dt matches spacing)",
                       system=INTEGRATOR, u=u1, t=t1, x0=None))
    cases.append(dict(label="same integrator, t=None", system=INTEGRATOR, u=u1, t=None, x0=None))

    # x0 given (nonzero initial state)
    cases.append(dict(label="x0 given (nonzero)", system=INTEGRATOR, u=u1, t=None,
                       x0=np.array([2.5])))

    # u as a plain 1-D array vs an explicit 2-D column -- must agree
    A2, B2, C2, D2 = _random_system(2, seed=11)
    u2 = np.sin(np.linspace(0, 3, 20))
    cases.append(dict(label="u as 1-D array", system=(A2, B2, C2, D2), u=u2, t=None, x0=None))
    cases.append(dict(label="u as 2-D column array", system=(A2, B2, C2, D2),
                       u=u2[:, None], t=None, x0=None))

    # multi-input, single output
    A3, B3, C3, D3 = _random_system(3, n_inputs=2, seed=22)
    u3 = np.stack([np.sin(np.linspace(0, 4, 25)), np.cos(np.linspace(0, 4, 25))], axis=1)
    cases.append(dict(label="multi-input system (m=2)", system=(A3, B3, C3, D3),
                       u=u3, t=None, x0=None))

    # multi-output, single input
    A4, B4, C4, D4 = _random_system(3, n_outputs=2, seed=33)
    u4 = np.sin(np.linspace(0, 4, 25))
    cases.append(dict(label="multi-output system (p=2)", system=(A4, B4, C4, D4),
                       u=u4, t=None, x0=None))

    # multi-input AND multi-output, t given (spline resampling), dt != 1
    A5, B5, C5, D5 = _random_system(2, n_inputs=2, n_outputs=2, seed=44)
    u5 = np.stack([np.sin(np.linspace(0, 3, 10)), np.cos(np.linspace(0, 3, 10))], axis=1)
    t5 = np.linspace(0, 4.5, 10)
    cases.append(dict(label="multi-input/multi-output, t given, dt=0.5",
                       system=(A5, B5, C5, D5, 0.5), u=u5, t=t5, x0=None,
                       system_has_dt=True))

    # small dt, t=None
    A6, B6, C6, D6 = _random_system(3, seed=55)
    u6 = np.sin(np.linspace(0, 5, 400))
    cases.append(dict(label="small dt (0.05), t=None", system=(A6, B6, C6, D6, 0.05),
                       u=u6, t=None, x0=None, system_has_dt=True))

    # larger well-conditioned system
    A7, B7, C7, D7 = _random_system(6, seed=66)
    u7 = np.sin(np.linspace(0, 6, 300))
    cases.append(dict(label="larger well-conditioned system (n_states=6)",
                       system=(A7, B7, C7, D7), u=u7, t=None, x0=None))

    # defective A (exact repeated eigenvalue, one Jordan block) -- the trap
    Ad, Bd, Cd, Dd = _defective_system(4, seed=77)
    ud = np.sin(2 * np.pi * np.linspace(0, 1.0, 500))
    cases.append(dict(label="DEFECTIVE A: exact repeated eigenvalue (Jordan block, n=4)",
                       system=(Ad, Bd, Cd, Dd), u=ud, t=None, x0=None))
    cases.append(dict(label="DEFECTIVE A, x0 given", system=(Ad, Bd, Cd, Dd), u=ud, t=None,
                       x0=np.array([1.0, -1.0, 0.5, 0.0])))

    # error case: inconsistent shapes must raise (a genuine shape conflict --
    # not one that numpy would silently broadcast away)
    cases.append(dict(label="B row-count mismatch raises",
                       system=(np.zeros((3, 3)), np.zeros((2, 1)), np.zeros((1, 3)), np.zeros((1, 1))),
                       u=np.array([1.0, 2.0, 3.0]), t=None, x0=None, expect_error=True))

    return cases


CORRECTNESS_CASES = _build_correctness_cases()
QUICK_CORRECTNESS_N = 7


def _system_arg(case):
    system = case["system"]
    if case.get("system_has_dt"):
        return system
    A, B, C, D = system
    return (A, B, C, D, 1.0)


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

    def docstring_equivalent():
        system = (INTEGRATOR[0], INTEGRATOR[1], INTEGRATOR[2], INTEGRATOR[3], 1.0)
        u = np.array([0.0, 0.0, 1.0, 1.0])
        t = [0.0, 1.0, 2.0, 3.0]
        _compare_dlsim_outputs(sol(system, u, t=t), orig(system, u, t=t),
                                "docstring-equivalent integrator")
    add("matches docstring-equivalent integrator (state-space form)", docstring_equivalent)

    def t_none_branch():
        system = (INTEGRATOR[0], INTEGRATOR[1], INTEGRATOR[2], INTEGRATOR[3], 1.0)
        u = np.array([0.0, 0.0, 1.0, 1.0])
        _compare_dlsim_outputs(sol(system, u), orig(system, u), "t=None branch")
    add("t=None branch matches", t_none_branch)

    def shape_mismatch_raises():
        system = (np.zeros((3, 3)), np.zeros((2, 1)), np.zeros((1, 3)), np.zeros((1, 1)), 1.0)
        _expect_same_exception(sol, orig, {"system": system, "u": np.array([1.0, 2.0, 3.0])},
                                "B row-count mismatch")
    add("inconsistent B shape raises the same exception type", shape_mismatch_raises)

    def defective_a():
        A, B, C, D = _defective_system(4, seed=77)
        u = np.sin(2 * np.pi * np.linspace(0, 1.0, 500))
        system = (A, B, C, D, 1.0)
        _compare_dlsim_outputs(sol(system, u), orig(system, u), "defective A (Jordan block)")
    add("matches pinned reference on a defective (Jordan-block) A", defective_a)

    return checks


def check_correctness(sol, orig, quick=False):
    cases = CORRECTNESS_CASES[:QUICK_CORRECTNESS_N] if quick else CORRECTNESS_CASES
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        kwargs = {"system": _system_arg(case), "u": case["u"], "t": case["t"], "x0": case["x0"]}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                if case.get("expect_error"):
                    _expect_same_exception(sol, orig, kwargs, label)
                else:
                    expected = orig(**kwargs)
                    actual = sol(**kwargs)
                    _compare_dlsim_outputs(actual, expected, label)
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
# Same reasoning as verify_lsim.py: dlsim's per-call cost is a Python `for`
# loop over `out_samples`, with per-iteration cost essentially independent of
# `n_states` (there is no per-call expm setup at all). Realistic discrete-time
# state-space models have a handful of states and are simulated over long
# sample sequences, so n_states is held small and fixed and out_samples (via
# `len(u)`) is the scaling axis, calibrated so the pinned original lands at
# roughly 0.3-2s per call (SCREENING_RULES.md trap 7 -- this is the axis that
# matches real usage, not the one that maximizes the number).
#
# The last case is an explicit, unscored anti-scaling guard at a much larger
# n_states (measured and reported, excluded from the geometric mean) --
# the diagonalize-and-batch fix's own overhead grows with n_states even
# though the pinned original's per-step cost barely does, so the achievable
# speedup shrinks there.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="n_states=4, n_steps=130000", n_states=4, n_steps=130_000, seed=8001, scored=True),
    dict(label="n_states=4, n_steps=250000", n_states=4, n_steps=250_000, seed=8002, scored=True),
    dict(label="n_states=4, n_steps=450000", n_states=4, n_steps=450_000, seed=8003, scored=True),
    dict(label="n_states=4, n_steps=650000", n_states=4, n_steps=650_000, seed=8004, scored=True),
    dict(label="n_states=4, n_steps=800000", n_states=4, n_steps=800_000, seed=8005, scored=True),
    dict(label="anti-scaling guard: n_states=40, n_steps=300000", n_states=40,
         n_steps=300_000, seed=8101, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="n_states=4, n_steps=13000", n_states=4, n_steps=13_000, seed=8001, scored=True),
    dict(label="anti-scaling guard quick: n_states=40, n_steps=30000", n_states=40,
         n_steps=30_000, seed=8101, scored=False),
]


def _make_timing_inputs(n_states, n_steps, seed):
    A, B, C, D = _random_system(n_states, seed=seed)
    u = np.sin(np.linspace(0, n_steps * 1e-3, n_steps))
    return (A, B, C, D, 1.0), u


def _time_call(fn, system, u, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(system, u)
        return (time.perf_counter() - t0) / calls


def _measure(fn, system, u, target_seconds, repeats):
    probe = _time_call(fn, system, u, 1)
    calls = max(1, min(50, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, system, u, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.2 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    for case in cases:
        system, u = _make_timing_inputs(case["n_states"], case["n_steps"], case["seed"])

        # Warm up both implementations before collecting samples (also
        # amortizes CPU frequency ramp-up on the first-ever timed call).
        orig(system, u)
        sol(system, u)

        o_calls, (om, osd) = _measure(orig, system, u, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, system, u, target_seconds, repeats)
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
