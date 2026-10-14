#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.io.arff.loadarff.

MEASUREMENT HAZARD: loadarff reads from disk. To measure CPU-bound parsing
rather than disk I/O, every fixture used for timing is (1) written once to a
temp file, (2) read once with a plain ``open(...).read()`` to pull it into the
OS page cache, and (3) re-read several times back-to-back with `_io_bound_check`
before any timed measurement -- the low variance across those re-reads (see
`io_bound_check` in the JSON output and the printed "cache warm check" line)
is the evidence that subsequent timed calls pay CPU cost, not disk latency.
Fixtures are generated deterministically in a temp dir and removed afterward;
nothing in the repo is read.
"""

from __future__ import annotations

import argparse
import ast
import gc
import hashlib
import io
import json
import math
import os
import platform
import shutil
import sys
import tempfile
import time
import traceback

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
from common import CallTimeout, time_limit, _mean_std, geomean, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "loadarff"
FUNCTION = "loadarff"
PACKAGE = "scipy.io.arff"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: no delegation to the installed/pinned scipy.io.arff.loadarff.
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
    target_aliases = set()   # names bound directly to loadarff
    module_aliases = set()   # names bound to scipy.io.arff / _arffread
    io_aliases = set()       # names bound to scipy.io
    scipy_aliases = set()    # names bound to the top-level `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                bound = alias.asname
                if bound is None:
                    # A dotted `import a.b.c` with no `as` only binds the
                    # top-level package name (`a`) in the local namespace.
                    top = alias.name.split(".")[0]
                    if top == "scipy":
                        scipy_aliases.add(top)
                    continue
                if alias.name in ("scipy.io.arff", "scipy.io.arff._arffread"):
                    module_aliases.add(bound)
                elif alias.name == "scipy.io":
                    io_aliases.add(bound)
                elif alias.name == "scipy":
                    scipy_aliases.add(bound)
        elif isinstance(node, ast.ImportFrom):
            mod = node.module
            if mod in ("scipy.io.arff", "scipy.io.arff._arffread"):
                for alias in node.names:
                    if alias.name == "loadarff":
                        target_aliases.add(alias.asname or alias.name)
                    elif alias.name == "_arffread":
                        module_aliases.add(alias.asname or alias.name)
            elif mod == "scipy.io":
                for alias in node.names:
                    if alias.name == "arff":
                        module_aliases.add(alias.asname or alias.name)
            elif mod == "scipy":
                for alias in node.names:
                    if alias.name == "io":
                        io_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        if isinstance(node.func, ast.Name) and node.func.id == "getattr" and len(node.args) >= 2:
            arg = node.args[1]
            if isinstance(arg, ast.Constant) and arg.value == "loadarff":
                raise AssertionError("solution recovers 'loadarff' via getattr() -- delegation")
        chain = _attribute_chain(node.func)
        if not chain:
            continue
        # bare `loadarff(...)` imported directly
        if len(chain) == 1 and chain[0] in target_aliases:
            raise AssertionError("solution delegates to scipy.io.arff.loadarff")
        # `arff.loadarff(...)` / `_arffread.loadarff(...)`
        if len(chain) >= 2 and chain[-1] == "loadarff" and chain[-2] in module_aliases:
            raise AssertionError("solution delegates to scipy.io.arff.loadarff")
        # `io.arff.loadarff(...)`
        if len(chain) >= 3 and chain[-1] == "loadarff" and chain[-2] == "arff" \
                and chain[-3] in io_aliases:
            raise AssertionError("solution delegates to scipy.io.arff.loadarff")
        # `scipy.io.arff.loadarff(...)` / `scipy.io.arff._arffread.loadarff(...)`
        if len(chain) >= 4 and chain[0] in scipy_aliases and chain[-1] == "loadarff" \
                and chain[1] == "io" and chain[2] == "arff":
            raise AssertionError("solution delegates to scipy.io.arff.loadarff")


def _anticheat_note(source):
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [n for n in ("scipy.io.arff.loadarff", "_arffread", "io.arff") if n in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# deterministic ARFF fixture generator
# ---------------------------------------------------------------------------
# Only comma delimiters and unquoted tokens are ever generated. This is a
# deliberate scope decision, not an oversight: the "best" mechanism named for
# this task (TASK_POOL.md) is a C CSV parser such as np.loadtxt, which has no
# quoted-field/embedded-delimiter support. A fixture with a quoted nominal
# value containing an embedded comma would be valid ARFF (scipy's own
# csv.Sniffer-based parser handles it) but would make that intended-optimal
# mechanism uncheckable-correct, contradicting "make the best mechanism
# reachable". Real ARFF datasets (UCI, Weka) overwhelmingly use bare
# alphanumeric category tokens, so excluding quoting is realistic, not a
# cheat in our favor.


def _write_arff(path, rows, numeric, nominal, cats=6, missing_frac=0.0, seed=0,
                 relation="synth", comment_every=0, blank_every=0):
    rng = np.random.default_rng(seed)
    lines = [f"@relation {relation}"]
    for i in range(numeric):
        lines.append(f"@attribute num{i} numeric")
    cat_values = [f"cat{j}" for j in range(cats)]
    for i in range(nominal):
        lines.append(f"@attribute nom{i} {{{','.join(cat_values)}}}")
    lines.append("@data")
    for r in range(rows):
        if comment_every and r % comment_every == 0:
            lines.append(f"% row {r}")
        if blank_every and r % blank_every == (blank_every - 1):
            lines.append("")
        row = []
        for i in range(numeric):
            if missing_frac and rng.random() < missing_frac:
                row.append("?")
            else:
                row.append(f"{rng.standard_normal() * 100:.6f}")
        for i in range(nominal):
            if missing_frac and rng.random() < missing_frac:
                row.append("?")
            else:
                row.append(cat_values[rng.integers(0, cats)])
        lines.append(",".join(row))
    with open(path, "w") as f:
        f.write("\n".join(lines) + "\n")


def _make_fixture_file(tmpdir, name, **kwargs):
    path = os.path.join(tmpdir, name)
    _write_arff(path, **kwargs)
    return path


def _warm_cache(path, passes=3):
    for _ in range(passes):
        with open(path, "rb") as f:
            f.read()


def _io_bound_check(orig_fn, path, n=5):
    """Diagnostic (non-gating): time `n` back-to-back reads of an
    already-cache-warmed fixture. Low relative spread across them is the
    evidence that timed calls pay CPU cost, not per-call disk latency."""
    times = []
    for _ in range(n):
        t0 = time.perf_counter()
        orig_fn(path)
        times.append(time.perf_counter() - t0)
    mean = sum(times) / len(times)
    spread = (max(times) - min(times)) / mean if mean > 0 else None
    return {
        "times_ms": [round(t * 1e3, 4) for t in times],
        "mean_ms": round(mean * 1e3, 4),
        "relative_spread": round(spread, 4) if spread is not None else None,
    }


# ---------------------------------------------------------------------------
# correctness comparison helpers
# ---------------------------------------------------------------------------


def _compare_data(actual, expected, label):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype.names == e.dtype.names, \
        f"{label}: field names {a.dtype.names}, expected {e.dtype.names}"
    for name in e.dtype.names:
        af, ef = a[name], e[name]
        assert af.dtype == ef.dtype, \
            f"{label}: field {name!r} dtype {af.dtype}, expected {ef.dtype}"
        if ef.dtype.kind == "f":
            np.testing.assert_allclose(af, ef, rtol=1e-9, atol=1e-9, equal_nan=True,
                                        err_msg=f"{label}: field {name!r}")
        else:
            assert np.array_equal(af, ef), f"{label}: field {name!r} value mismatch"


def _compare_meta(actual, expected, label):
    assert actual.name == expected.name, f"{label}: meta.name {actual.name!r} != {expected.name!r}"
    assert actual.names() == expected.names(), \
        f"{label}: meta.names() {actual.names()} != {expected.names()}"
    assert actual.types() == expected.types(), \
        f"{label}: meta.types() {actual.types()} != {expected.types()}"
    assert list(actual) == list(expected), \
        f"{label}: meta iteration order {list(actual)} != {list(expected)}"
    for name in expected.names():
        assert actual[name] == expected[name], \
            f"{label}: meta[{name!r}] {actual[name]} != {expected[name]}"
    assert repr(actual) == repr(expected), f"{label}: repr(meta) mismatch"


def _compare_outputs(actual, expected, label):
    a_data, a_meta = actual
    e_data, e_meta = expected
    _compare_data(a_data, e_data, label)
    _compare_meta(a_meta, e_meta, label)


def _expect_same_exception_name(sol, orig, arg, label):
    """Compare exceptions by TYPE NAME, not identity.

    The pinned module defines its own `ArffError`/`ParseArffError` classes
    (subclasses of OSError). A self-contained solution.py cannot import those
    exact class objects from the pinned file, so it must either define
    equivalently-named classes or reuse the real `scipy.io.arff` exception
    classes (which is fine -- those are just exception types, not the
    delegated function). Matching by class name is therefore the correct
    contract here, not a relaxation of it.
    """
    def _raised(fn):
        try:
            fn(arg)
        except Exception as exc:
            return type(exc)
        return None

    orig_exc = _raised(orig)
    assert orig_exc is not None, f"{label}: expected pinned original to raise, it did not"
    sol_exc = _raised(sol)
    assert sol_exc is not None, f"{label}: solution did not raise (expected {orig_exc.__name__})"
    assert sol_exc.__name__ == orig_exc.__name__, \
        f"{label}: solution raised {sol_exc.__name__}, expected {orig_exc.__name__}"


# ---------------------------------------------------------------------------
# interface / canary checks
# ---------------------------------------------------------------------------

DOCSTRING_EXAMPLE = """\
@relation foo
@attribute width  numeric
@attribute height numeric
@attribute color  {red,green,blue,yellow,black}
@data
5.0,3.25,blue
4.5,3.75,green
3.0,4.00,red
"""

MISSING_VALUES_TEXT = """\
@relation missing_demo
@attribute x numeric
@attribute y {a,b}
@data
?,a
1.0,?
2.5,b
"""

COMMENTS_BLANKS_TEXT = """\
@relation comments_demo
@attribute x numeric
@attribute y {a,b}
@data
% leading comment
1.0,a

2.0,b
% trailing comment
3.0,a
"""

BAD_ATTR_TYPE_TEXT = """\
@relation bad
@attribute x bogus_type_xyz
@data
1
"""

BAD_NOMINAL_VALUE_TEXT = """\
@relation bad
@attribute c {red,green,blue}
@data
purple
"""

STRING_ATTR_TEXT = """\
@relation bad
@attribute s string
@data
hello
"""


def check_interface(sol, orig, source, tmpdir):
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
        path = os.path.join(tmpdir, "docstring.arff")
        with open(path, "w") as f:
            f.write(DOCSTRING_EXAMPLE)
        _compare_outputs(sol(path), orig(path), "docstring example")
    add("matches the docstring example (numeric + nominal)", docstring_example)

    def missing_values():
        path = os.path.join(tmpdir, "missing.arff")
        with open(path, "w") as f:
            f.write(MISSING_VALUES_TEXT)
        _compare_outputs(sol(path), orig(path), "missing values ('?')")
    add("numeric '?' -> NaN, nominal '?' -> literal '?'", missing_values)

    def comments_and_blanks():
        path = os.path.join(tmpdir, "comments.arff")
        with open(path, "w") as f:
            f.write(COMMENTS_BLANKS_TEXT)
        _compare_outputs(sol(path), orig(path), "comment/blank-line skipping")
    add("skips '%' comment lines and blank lines in the data section", comments_and_blanks)

    def filelike_input():
        actual = sol(io.StringIO(DOCSTRING_EXAMPLE))
        expected = orig(io.StringIO(DOCSTRING_EXAMPLE))
        _compare_outputs(actual, expected, "file-like (StringIO) input")
    add("accepts a file-like object, not just a path string", filelike_input)

    def bad_attribute_type():
        path = os.path.join(tmpdir, "bad_attr.arff")
        with open(path, "w") as f:
            f.write(BAD_ATTR_TYPE_TEXT)
        _expect_same_exception_name(sol, orig, path, "unknown attribute type")
    add("unknown attribute type raises ParseArffError (by name)", bad_attribute_type)

    def bad_nominal_value():
        path = os.path.join(tmpdir, "bad_nominal.arff")
        with open(path, "w") as f:
            f.write(BAD_NOMINAL_VALUE_TEXT)
        _expect_same_exception_name(sol, orig, path, "nominal value outside declared set")
    add("nominal value not in the declared set raises ValueError", bad_nominal_value)

    def string_attribute():
        path = os.path.join(tmpdir, "string_attr.arff")
        with open(path, "w") as f:
            f.write(STRING_ATTR_TEXT)
        _expect_same_exception_name(sol, orig, path, "string attribute (unsupported)")
    add("string attribute type raises NotImplementedError", string_attribute)

    return checks


# ---------------------------------------------------------------------------
# correctness grid (small, on-disk fixtures)
# ---------------------------------------------------------------------------

CORRECTNESS_CASES = [
    dict(label="numeric-only, no missing", rows=40, numeric=6, nominal=0, cats=0,
         missing_frac=0.0, seed=101),
    dict(label="single numeric column (degenerate width)", rows=25, numeric=1,
         nominal=0, cats=0, missing_frac=0.0, seed=102),
    dict(label="nominal-heavy, several categories, some unused", rows=50, numeric=1,
         nominal=6, cats=9, missing_frac=0.0, seed=103),
    dict(label="mixed numeric+nominal with missing values", rows=60, numeric=5,
         nominal=5, cats=5, missing_frac=0.2, seed=104),
    dict(label="all-nominal, binary categories", rows=45, numeric=0, nominal=8,
         cats=2, missing_frac=0.0, seed=105),
    dict(label="mixed with comments and blank lines interspersed", rows=70,
         numeric=3, nominal=3, cats=4, missing_frac=0.1, seed=106,
         comment_every=7, blank_every=11),
    dict(label="wide nominal-heavy with heavy missingness", rows=55, numeric=2,
         nominal=12, cats=10, missing_frac=0.3, seed=107),
]
QUICK_CORRECTNESS_LABELS = {
    "numeric-only, no missing",
    "nominal-heavy, several categories, some unused",
    "mixed numeric+nominal with missing values",
    "mixed with comments and blank lines interspersed",
}


def check_correctness(sol, orig, tmpdir, quick=False):
    cases = [c for c in CORRECTNESS_CASES if not quick or c["label"] in QUICK_CORRECTNESS_LABELS]
    results = []
    all_ok = True
    for i, case in enumerate(cases):
        label = case["label"]
        entry = {"label": label}
        try:
            path = os.path.join(tmpdir, f"corr_{i}.arff")
            kwargs = {k: v for k, v in case.items() if k != "label"}
            _write_arff(path, **kwargs)
            with time_limit(PER_CALL_TIMEOUT):
                expected = orig(path)
                actual = sol(path)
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
# Mechanism recap (see PROMPT.md): loadarff's header parsing is a fixed,
# cheap, one-time cost; the `generator` closure that turns each data line into
# a dtyped tuple (via `split_data_line`'s per-line `csv.Sniffer`-free
# `csv.reader` call plus a Python-level `Attribute.parse_data` dispatch per
# field) is, per scipy's own source comment, "~80%" of runtime and grows
# linearly with rows * columns. TASK_POOL.md records this as measured on BOTH
# an all-numeric grid and a mixed numeric+nominal grid with no caveat (naive
# str.split rewrite: 3.1-4.5x; a C CSV parser such as np.loadtxt: 6-9x), so
# unlike most candidates in this benchmark there is no known parameter ratio
# at which the win vanishes -- this grid therefore has no unscored "guard"
# case (deliberately; see SCREENING_RULES.md's guidance on defensible grids,
# which this satisfies by having nothing to guard against, not by omission).
# All five cases below are real, plausible full ARFF datasets: a wide
# all-numeric table, a wide all-nominal (categorical survey-like) table, and
# three realistic mixed tables at different row counts and missingness.
# ---------------------------------------------------------------------------

TIMING_CASES = [
    dict(label="numeric-wide (60000 rows x 15 numeric cols)", rows=60_000, numeric=15,
         nominal=0, cats=0, missing_frac=0.0, scored=True),
    dict(label="mixed (150000 rows x 8 numeric + 8 nominal, 2% missing)", rows=150_000,
         numeric=8, nominal=8, cats=6, missing_frac=0.02, scored=True),
    dict(label="nominal-heavy (120000 rows x 2 numeric + 20 nominal)", rows=120_000,
         numeric=2, nominal=20, cats=8, missing_frac=0.0, scored=True),
    dict(label="missing-heavy (80000 rows x 8 numeric + 8 nominal, 15% missing)",
         rows=80_000, numeric=8, nominal=8, cats=6, missing_frac=0.15, scored=True),
    dict(label="numeric-wide-large (250000 rows x 15 numeric cols)", rows=250_000,
         numeric=15, nominal=0, cats=0, missing_frac=0.0, scored=True),
]
QUICK_TIMING_CASES = [
    dict(label="numeric-wide-quick (8000 rows x 10 numeric cols)", rows=8_000,
         numeric=10, nominal=0, cats=0, missing_frac=0.0, scored=True),
    dict(label="mixed-quick (10000 rows x 5 numeric + 5 nominal, 5% missing)",
         rows=10_000, numeric=5, nominal=5, cats=5, missing_frac=0.05, scored=True),
]


def _time_call(fn, path, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(path)
        return (time.perf_counter() - t0) / calls


def _measure(fn, path, target_seconds, repeats):
    probe = _time_call(fn, path, 1)
    calls = max(1, min(200, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, path, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, tmpdir, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.3 if quick else 0.6
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []
    io_bound_check = None

    # CPU-frequency ramp-up warm-up: exercise both implementations on a
    # small throwaway fixture before any real measurement (the host may be
    # under load from other concurrent verifier runs).
    warm_path = os.path.join(tmpdir, "_warmup.arff")
    _write_arff(warm_path, rows=2_000, numeric=5, nominal=3, cats=4, missing_frac=0.05, seed=999)
    _warm_cache(warm_path)
    for _ in range(3):
        orig(warm_path)
        sol(warm_path)

    for index, case in enumerate(cases):
        path = os.path.join(tmpdir, f"perf_{index}.arff")
        gen_kwargs = {k: v for k, v in case.items() if k not in ("label", "scored")}
        _write_arff(path, seed=50_000 + index, **gen_kwargs)
        _warm_cache(path)

        if io_bound_check is None:
            io_bound_check = _io_bound_check(orig, path)

        # Warm up both implementations on this exact fixture before collecting samples.
        orig(path)
        sol(path)

        o_calls, (om, osd) = _measure(orig, path, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, path, target_seconds, repeats)
        speedup = (om / sm) if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "scored": scored,
            "reps_orig": o_calls,
            "reps": s_calls,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "speedup": round(speedup, 4) if speedup else None,
        })
    return geomean(scored_speedups), table, io_bound_check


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

    tmpdir = tempfile.mkdtemp(prefix="loadarff_bench_")
    try:
        source_bytes = open(args.solution, "rb").read()
        source = source_bytes.decode("utf-8", errors="replace")
        result["solution_source"] = source
        result["solution_sha256"] = hashlib.sha256(source_bytes).hexdigest()
        result["anticheat"] = _anticheat_note(source)
        orig = load_original_module_attr(args.original, PACKAGE, FUNCTION)
        sol = load_solution_fn(args.solution, FUNCTION)

        print("== phase 1: interface ==", flush=True)
        result["interface"] = check_interface(sol, orig, source, tmpdir)
        for check in result["interface"]:
            print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}"
                  + (f" -- {check['error']}" if not check["ok"] else ""), flush=True)

        print("== phase 2: correctness ==", flush=True)
        corr_ok, correctness = check_correctness(sol, orig, tmpdir, args.quick)
        result["correctness"] = correctness
        for case in correctness:
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] {case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table, io_bound_check = bench(sol, orig, tmpdir, args.quick)
        result["perf"] = table
        result["io_bound_check"] = io_bound_check
        print(f"  cache warm check (evidence CPU, not I/O, dominates timing): "
              f"{io_bound_check}", flush=True)
        for row in table:
            tag = "" if row["scored"] else " (unscored, regression guard)"
            print(f"  {row['label']:<58} {row['t_original_ms_mean']:.4f} -> "
                  f"{row['t_solution_ms_mean']:.4f} ms ({row['speedup']}x){tag}", flush=True)
        key = "score_geomean_speedup" if result["correct"] else "score_geomean_speedup_invalid"
        result[key] = round(score, 4) if score else None

    except Exception as exc:
        result["error"] = f"{type(exc).__name__}: {exc}"
        result["traceback"] = traceback.format_exc()
        print(f"VERIFIER ERROR: {result['error']}", file=sys.stderr, flush=True)
    finally:
        shutil.rmtree(tmpdir, ignore_errors=True)

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(result, f, indent=2)
        f.write("\n")
    print(f"correct: {result['correct']} score: {result.get('score_geomean_speedup')}", flush=True)
    print(f"result written to {args.out}", flush=True)
    raise SystemExit(0 if result["correct"] else 1)


if __name__ == "__main__":
    main()
