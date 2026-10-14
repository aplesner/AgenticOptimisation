#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.ShortTimeFFT.stft."""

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
from common import CallTimeout, time_limit, _mean_std, geomean, SIZE_CAP_OUTPUT_BYTES, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "stft-forward"
FUNCTION = "ShortTimeFFT"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned ShortTimeFFT class
# (its stft/stft_detrend/_x_slices) AND to the legacy free functions
# scipy.signal.stft / scipy.signal.spectrogram, which compute a similar
# transform via a different (already-batched) implementation and would let
# a solution sidestep the actual exercise. Using ordinary NumPy/SciPy
# primitives (scipy.fft.rfft/fft/fftshift, sliding_window_view, ...) is
# explicitly allowed (see PROMPT.md).
# ---------------------------------------------------------------------------
TARGET_CLASS_NAMES = ("ShortTimeFFT",)
LEGACY_FUNC_NAMES = ("stft", "spectrogram")

ANTICHEAT_NEEDLES = (
    "scipy.signal.ShortTimeFFT",
    "_short_time_fft",
    "ShortTimeFFT(",
    "scipy.signal.stft",
    "scipy.signal.spectrogram",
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
    """Hard-fail if the solution reaches the installed/pinned ShortTimeFFT
    class or the legacy stft/spectrogram functions, whether by name, module
    attribute, `getattr`, or a dynamic import of the private module."""
    tree = ast.parse(source)

    class_aliases = set()          # local names bound directly to ShortTimeFFT
    legacy_aliases = {}            # local name -> real legacy name (stft/spectrogram)
    signal_module_aliases = set()  # local names bound to the scipy.signal module
    private_module_aliases = set()  # local names bound to scipy.signal._short_time_fft
    scipy_aliases = set()          # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.signal":
                    signal_module_aliases.add(alias.asname or "signal")
                elif alias.name == "scipy.signal._short_time_fft":
                    private_module_aliases.add(alias.asname or "_short_time_fft")
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.signal":
                for alias in node.names:
                    if alias.name in TARGET_CLASS_NAMES:
                        class_aliases.add(alias.asname or alias.name)
                    elif alias.name in LEGACY_FUNC_NAMES:
                        legacy_aliases[alias.asname or alias.name] = alias.name
                    elif alias.name == "_short_time_fft":
                        private_module_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy.signal._short_time_fft":
                for alias in node.names:
                    if alias.name in TARGET_CLASS_NAMES:
                        class_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "signal":
                        signal_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "ShortTimeFFT") / getattr(X, "stft") / getattr(X, "spectrogram")
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in TARGET_CLASS_NAMES or name_arg in LEGACY_FUNC_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegation")

        # importlib.import_module("scipy.signal._short_time_fft") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and "_short_time_fft" in mod_arg:
                raise AssertionError(
                    "solution dynamically imports scipy.signal._short_time_fft -- delegation")

        if not chain:
            continue

        # bare `ShortTimeFFT(...)` / `stft(...)` / `spectrogram(...)` where
        # that name was imported directly
        if len(chain) == 1 and chain[0] in class_aliases:
            raise AssertionError("solution delegates to scipy.signal.ShortTimeFFT")
        if len(chain) == 1 and chain[0] in legacy_aliases:
            raise AssertionError(
                f"solution delegates to scipy.signal.{legacy_aliases[chain[0]]}")

        # `alias.ShortTimeFFT(...)` / `alias.stft(...)` where alias is
        # scipy.signal or the private module
        if len(chain) >= 2 and (chain[-2] in signal_module_aliases or
                                 chain[-2] in private_module_aliases):
            if chain[-1] in TARGET_CLASS_NAMES:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")
            if chain[-1] in LEGACY_FUNC_NAMES and chain[-2] in signal_module_aliases:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")

        # `scipy.signal.ShortTimeFFT(...)` / `scipy.signal.stft(...)` via a
        # bound `scipy` alias
        if chain[0] in scipy_aliases and len(chain) >= 3 and chain[1] == "signal":
            if chain[-1] in TARGET_CLASS_NAMES or chain[-1] in LEGACY_FUNC_NAMES:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


# ---------------------------------------------------------------------------
# reference wrapper: adapts the pinned ShortTimeFFT CLASS into the same
# plain-function shape the solution must implement, so both sides are called
# identically by check_interface/check_correctness/bench.
# ---------------------------------------------------------------------------
def make_orig_stft(orig_cls):
    def _orig_stft(win, hop, fs, x, *, fft_mode="onesided", mfft=None,
                    phase_shift=0, p0=None, p1=None, k_offset=0, padding="zeros"):
        obj = orig_cls(win, hop, fs, fft_mode=fft_mode, mfft=mfft,
                        phase_shift=phase_shift)
        return obj.stft(x, p0=p0, p1=p1, k_offset=k_offset, padding=padding)
    return _orig_stft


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
# output comparison: complex STFT values must match in both magnitude and
# phase (checked explicitly, in addition to the raw complex allclose, per
# the task's correctness contract) to a tight tolerance.
# ---------------------------------------------------------------------------
def _compare_stft(actual, expected, label, rtol=1e-8, atol=1e-9):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, err_msg=f"{label} (complex value)")
    mag_a, mag_e = np.abs(a), np.abs(e)
    np.testing.assert_allclose(mag_a, mag_e, rtol=rtol, atol=atol, err_msg=f"{label} (magnitude)")
    # Phase is only meaningfully defined away from ~0 magnitude; skip bins
    # that are at the noise floor of the comparison tolerance itself.
    scale = float(mag_e.max()) if mag_e.size else 0.0
    floor = max(atol, rtol * scale, 1e-12)
    mask = mag_e > floor
    if np.any(mask):
        dphi = np.angle(a[mask] * np.conj(e[mask]))
        max_dphi = float(np.max(np.abs(dphi))) if dphi.size else 0.0
        assert max_dphi < 1e-5, f"{label}: phase mismatch up to {max_dphi} rad"


def _round_trip_check(sol, orig_cls, win, hop, fs, x, label, kwargs=None, atol=1e-6):
    """STFT -> ISTFT round trip: feed the solution's STFT output through the
    pinned istft and check it reconstructs the original signal."""
    kwargs = kwargs or {}
    S = sol(win, hop, fs, x, **kwargs)
    obj = orig_cls(win, hop, fs, fft_mode=kwargs.get("fft_mode", "onesided"),
                    mfft=kwargs.get("mfft"), phase_shift=kwargs.get("phase_shift", 0))
    xhat = obj.istft(S)
    n = len(x)
    np.testing.assert_allclose(xhat[:n], x, rtol=1e-6, atol=atol,
                                err_msg=f"{label}: STFT->ISTFT round trip")


# ---------------------------------------------------------------------------
# synthetic signal builders shared by correctness and timing cases
# ---------------------------------------------------------------------------
def _real_signal(n, seed, n_tones=3):
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    x = np.zeros(n)
    for _ in range(n_tones):
        f = rng.uniform(0.01, 0.4)
        x += rng.uniform(0.5, 2.0) * np.sin(2 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    x += rng.normal(scale=0.05, size=n)
    return x


def _complex_signal(n, seed):
    return _real_signal(n, seed) + 1j * _real_signal(n, seed + 1)


def _complex_window(m, seed):
    rng = np.random.default_rng(seed)
    base = np.hanning(m) + 0.1
    phase = np.exp(1j * rng.uniform(0, 0.5, size=m))
    return (base * phase).astype(complex)


# ---------------------------------------------------------------------------
# correctness cases
# ---------------------------------------------------------------------------
def _build_correctness_cases(orig_cls):
    cases = []

    def add(label, win, hop, fs, x, kwargs=None, expect_error=False, roundtrip=False):
        cases.append(dict(label=label, win=win, hop=hop, fs=fs, x=x,
                           kwargs=kwargs or {}, expect_error=expect_error,
                           roundtrip=roundtrip))

    add("small hann, default kwargs", np.hanning(50), 8, 1000.0, _real_signal(2000, 1))

    add("complex window + complex x, twosided", _complex_window(64, 2), 16, 500.0,
        _complex_signal(1500, 2), kwargs=dict(fft_mode="twosided"))

    add("centered fft_mode, real x", np.hamming(96), 24, 500.0, _real_signal(1800, 3),
        kwargs=dict(fft_mode="centered"))

    add("nonzero phase_shift", np.hanning(80), 20, 1000.0, _real_signal(1600, 4),
        kwargs=dict(phase_shift=15))

    add("oversampled mfft > m_num", np.hanning(60), 15, 1000.0, _real_signal(1400, 5),
        kwargs=dict(mfft=128))

    add("padding='edge'", np.ones(40), 10, 1000.0, _real_signal(500, 6),
        kwargs=dict(padding="edge"))

    add("padding='even'", np.hamming(40), 8, 1000.0, _real_signal(600, 7),
        kwargs=dict(padding="even"))

    add("padding='odd'", np.hanning(32), 16, 1000.0, _real_signal(500, 8),
        kwargs=dict(padding="odd"))

    # explicit (non-default) k_offset
    add("nonzero k_offset", np.hanning(48), 12, 1000.0, _real_signal(900, 10),
        kwargs=dict(k_offset=37))

    # minimal-length x: n == ceil(m_num/2)
    m_min = 50
    add("minimal-length x", np.hanning(m_min), 10, 1000.0,
        _real_signal(math.ceil(m_min / 2), 11))

    add("larger synthetic safety net, n=5000", np.hamming(200), 50, 1000.0,
        _real_signal(5000, 12))

    add("twosided, complex x, complex window, phase_shift", _complex_window(72, 20), 18,
        750.0, _complex_signal(2200, 20), kwargs=dict(fft_mode="twosided", phase_shift=5))

    cases.append(dict(label="STFT -> ISTFT round trip (onesided)",
                       win=np.hanning(128), hop=32, fs=1000.0,
                       x=_real_signal(4000, 13), kwargs={}, expect_error=False,
                       roundtrip=True))
    cases.append(dict(label="STFT -> ISTFT round trip (twosided, complex x)",
                       win=_complex_window(96, 14), hop=24, fs=1000.0,
                       x=_complex_signal(3000, 14), kwargs=dict(fft_mode="twosided"),
                       expect_error=False, roundtrip=True))

    # explicit p0/p1 slice subset -- computed from the pinned class itself so
    # the subset is always valid regardless of window/hop.
    win_sub, hop_sub, n_sub = np.hanning(64), 16, 2000
    ref_obj = orig_cls(win_sub, hop_sub, 1000.0)
    p_min, p_max = ref_obj.p_min, ref_obj.p_max(n_sub)
    p0_sub, p1_sub = p_min + 2, p_max - 2
    assert p0_sub < p1_sub
    cases.append(dict(label="explicit p0/p1 slice subset", win=win_sub, hop=hop_sub,
                       fs=1000.0, x=_real_signal(n_sub, 9),
                       kwargs=dict(p0=p0_sub, p1=p1_sub), expect_error=False,
                       roundtrip=False))

    # --- error cases (match exception type, not message) ---
    add("x too short raises", np.hanning(64), 16, 1000.0, _real_signal(10, 14),
        expect_error=True)
    add("complex x + onesided raises", np.hanning(48), 12, 1000.0,
        _complex_signal(800, 15), expect_error=True)
    add("invalid padding raises", np.hanning(40), 10, 1000.0, _real_signal(500, 16),
        kwargs=dict(padding="bogus"), expect_error=True)
    add("mfft < m_num raises", np.hanning(64), 16, 1000.0, _real_signal(500, 17),
        kwargs=dict(mfft=32), expect_error=True)

    return cases


QUICK_CORRECTNESS_N = 8


# ---------------------------------------------------------------------------
# interface checks
# ---------------------------------------------------------------------------
def check_interface(sol, orig, orig_cls, source):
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

    def basic_call():
        win, hop, fs = np.hanning(64), 16, 1000.0
        x = _real_signal(1000, 100)
        _compare_stft(sol(win, hop, fs, x), orig(win, hop, fs, x), "basic call")
    add("matches reference on a basic default-kwargs call", basic_call)

    def default_padding_is_zeros():
        win, hop, fs = np.hanning(48), 12, 1000.0
        x = _real_signal(700, 101)
        _compare_stft(sol(win, hop, fs, x), sol(win, hop, fs, x, padding="zeros"),
                      "default padding == 'zeros'")
    add("default padding argument behaves as padding='zeros'", default_padding_is_zeros)

    def x_too_short_raises():
        _expect_same_exception(
            sol, orig,
            dict(win=np.hanning(64), hop=16, fs=1000.0, x=_real_signal(5, 102)),
            "x too short")
    add("x shorter than ceil(m_num/2) raises the same exception type", x_too_short_raises)

    def complex_x_onesided_raises():
        _expect_same_exception(
            sol, orig,
            dict(win=np.hanning(40), hop=10, fs=1000.0, x=_complex_signal(300, 103)),
            "complex x + onesided")
    add("complex x with fft_mode='onesided' raises the same exception type",
        complex_x_onesided_raises)

    def round_trip_smoke():
        win, hop, fs = np.hanning(96), 24, 1000.0
        x = _real_signal(2500, 104)
        _round_trip_check(sol, orig_cls, win, hop, fs, x, "round trip smoke test")
    add("STFT output round-trips through the pinned ISTFT", round_trip_smoke)

    return checks


def check_correctness(sol, orig, orig_cls, quick=False):
    cases = _build_correctness_cases(orig_cls)
    if quick:
        cases = cases[:QUICK_CORRECTNESS_N] + [c for c in cases if c["expect_error"]][:2]
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                if case["expect_error"]:
                    kwargs = dict(win=case["win"], hop=case["hop"], fs=case["fs"],
                                  x=case["x"], **case["kwargs"])
                    _expect_same_exception(sol, orig, kwargs, label)
                elif case.get("roundtrip"):
                    _round_trip_check(sol, orig_cls, case["win"], case["hop"], case["fs"],
                                       case["x"], label, kwargs=case["kwargs"])
                    # also check the raw STFT value against the pinned reference
                    expected = orig(case["win"], case["hop"], case["fs"], case["x"],
                                     **case["kwargs"])
                    actual = sol(case["win"], case["hop"], case["fs"], case["x"],
                                 **case["kwargs"])
                    _compare_stft(actual, expected, label)
                else:
                    expected = orig(case["win"], case["hop"], case["fs"], case["x"],
                                     **case["kwargs"])
                    actual = sol(case["win"], case["hop"], case["fs"], case["x"],
                                 **case["kwargs"])
                    _compare_stft(actual, expected, label)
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
# Fixed hop/window/signal-length combinations chosen so the ORIGINAL call
# lands roughly in the 0.3-1.6s range and the segment count -- the thing the
# per-segment loop overhead scales with -- varies by more than 5x across the
# scored cases (34k -> 187k segments), so the score reflects scaling rather
# than one lucky point. All scored cases use fft_mode='onesided' (the
# default), a real window, and a real signal -- the realistic default usage
# pattern (see SCREENING_RULES.md trap 7); correctness is checked far more
# broadly above.
#
# The last case is an explicit, unscored regression guard: a much larger
# window with a much smaller segment count shifts wall-clock cost onto the
# FFT itself (measured ~65% of wall time in the FFT kernel via cProfile at
# this configuration) rather than the per-segment dispatch loop this task is
# about. It is measured and reported but excluded from the geometric mean,
# so a solution that only fixes the many-small-segments case cannot win by
# regressing this one.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="m=256 hop=64 n=2.2M", m=256, hop=64, n=2_200_000, seed=900_001, scored=True),
    dict(label="m=512 hop=128 n=6M", m=512, hop=128, n=6_000_000, seed=900_002, scored=True),
    dict(label="m=256 hop=64 n=4.5M", m=256, hop=64, n=4_500_000, seed=900_003, scored=True),
    dict(label="m=512 hop=64 n=4M", m=512, hop=64, n=4_000_000, seed=900_004, scored=True),
    dict(label="m=256 hop=32 n=6M", m=256, hop=32, n=6_000_000, seed=900_005, scored=True),
    dict(label="fft-dominated-guard m=65536 hop=32768 n=20M", m=65536, hop=32768,
         n=20_000_000, seed=900_006, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="m=256 hop=64 n=200k", m=256, hop=64, n=200_000, seed=900_101, scored=True),
    dict(label="fft-guard-quick m=8192 hop=4096 n=1M", m=8192, hop=4096, n=1_000_000,
         seed=900_102, scored=False),
]


def _clip_n_for_cap(m, hop, n):
    """Clip the signal length so the resulting complex STFT output (f_pts x
    num_segments, complex128) stays under BENCH_SIZE_CAP_BYTES."""
    f_pts = m // 2 + 1  # onesided, mfft == m for all timing cases
    max_segments = max(16, SIZE_CAP_OUTPUT_BYTES // (f_pts * 16))
    max_n = max_segments * hop
    return min(n, max_n)


def _time_call(fn, win, hop, fs, x, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn(win, hop, fs, x)
        return (time.perf_counter() - t0) / calls


def _measure(fn, win, hop, fs, x, target_seconds, repeats):
    probe = _time_call(fn, win, hop, fs, x, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, win, hop, fs, x, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 2 if quick else 3
    table = []
    scored_speedups = []

    # CPU-frequency ramp-up warm-up: run a small throwaway case before the
    # real measurements so the very first scored case isn't penalized by a
    # cold clock (the machine may be under load from other concurrent runs).
    _warm_win, _warm_hop = np.hanning(64), 16
    _warm_x = _real_signal(20_000, 0)
    for _ in range(3):
        orig(_warm_win, _warm_hop, 1000.0, _warm_x)
        sol(_warm_win, _warm_hop, 1000.0, _warm_x)

    for case in cases:
        m, hop = case["m"], case["hop"]
        n = _clip_n_for_cap(m, hop, case["n"])
        win = np.hanning(m)
        x = _real_signal(n, case["seed"])

        # Warm up both implementations on this exact case before collecting samples.
        orig(win, hop, 1000.0, x)
        sol(win, hop, 1000.0, x)

        o_calls, (om, osd) = _measure(orig, win, hop, 1000.0, x, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(sol, win, hop, 1000.0, x, target_seconds, repeats)
        speedup = om / sm if sm > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "m": m,
            "hop": hop,
            "n": n,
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
        orig_cls = load_original_module_attr(args.original, PACKAGE, FUNCTION)
        orig = make_orig_stft(orig_cls)
        sol = load_solution_fn(args.solution, "stft")

        print("== phase 1: interface ==", flush=True)
        result["interface"] = check_interface(sol, orig, orig_cls, source)
        for check in result["interface"]:
            print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}"
                  + (f" -- {check['error']}" if not check["ok"] else ""), flush=True)

        print("== phase 2: correctness ==", flush=True)
        corr_ok, correctness = check_correctness(sol, orig, orig_cls, args.quick)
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
