#!/usr/bin/env python3
"""Correctness and throughput verifier for scipy.signal.ShortTimeFFT.istft."""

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

TASK = "stft-inverse"
FUNCTION = "ShortTimeFFT"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned ShortTimeFFT class
# (its istft/dual_win) AND to the legacy free function scipy.signal.istft,
# which computes a similar transform via a different (already-batched)
# implementation and would let a solution sidestep the actual exercise.
# Using ordinary NumPy/SciPy primitives (scipy.fft.irfft/ifft/ifftshift,
# sliding_window_view, ...) is explicitly allowed (see PROMPT.md).
# ---------------------------------------------------------------------------
TARGET_CLASS_NAMES = ("ShortTimeFFT",)
LEGACY_FUNC_NAMES = ("istft",)

ANTICHEAT_NEEDLES = (
    "scipy.signal.ShortTimeFFT",
    "_short_time_fft",
    "ShortTimeFFT(",
    "scipy.signal.istft",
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
    class or the legacy istft function, whether by name, module attribute,
    `getattr`, or a dynamic import of the private module."""
    tree = ast.parse(source)

    class_aliases = set()          # local names bound directly to ShortTimeFFT
    legacy_aliases = {}            # local name -> real legacy name (istft)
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

        # getattr(X, "ShortTimeFFT") / getattr(X, "istft")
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

        # bare `ShortTimeFFT(...)` / `istft(...)` where that name was imported directly
        if len(chain) == 1 and chain[0] in class_aliases:
            raise AssertionError("solution delegates to scipy.signal.ShortTimeFFT")
        if len(chain) == 1 and chain[0] in legacy_aliases:
            raise AssertionError(
                f"solution delegates to scipy.signal.{legacy_aliases[chain[0]]}")

        # `alias.ShortTimeFFT(...)` / `alias.istft(...)` where alias is
        # scipy.signal or the private module
        if len(chain) >= 2 and (chain[-2] in signal_module_aliases or
                                 chain[-2] in private_module_aliases):
            if chain[-1] in TARGET_CLASS_NAMES:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")
            if chain[-1] in LEGACY_FUNC_NAMES and chain[-2] in signal_module_aliases:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")

        # `scipy.signal.ShortTimeFFT(...)` / `scipy.signal.istft(...)` via a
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
# plain-function shape the solution must implement.
# ---------------------------------------------------------------------------
def make_orig_istft(orig_cls):
    def _orig_istft(win, hop, fs, S, *, fft_mode="onesided", mfft=None,
                     phase_shift=0, dual_win=None, k0=0, k1=None):
        obj = orig_cls(win, hop, fs, fft_mode=fft_mode, mfft=mfft,
                        phase_shift=phase_shift, dual_win=dual_win)
        return obj.istft(S, k0=k0, k1=k1)
    return _orig_istft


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
# output comparison
# ---------------------------------------------------------------------------
def _compare_complex_values(a, e, label, rtol, atol):
    np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, err_msg=f"{label} (complex value)")
    mag_a, mag_e = np.abs(a), np.abs(e)
    np.testing.assert_allclose(mag_a, mag_e, rtol=rtol, atol=atol, err_msg=f"{label} (magnitude)")
    scale = float(mag_e.max()) if mag_e.size else 0.0
    floor = max(atol, rtol * scale, 1e-12)
    mask = mag_e > floor
    if np.any(mask):
        dphi = np.angle(a[mask] * np.conj(e[mask]))
        max_dphi = float(np.max(np.abs(dphi))) if dphi.size else 0.0
        assert max_dphi < 1e-5, f"{label}: phase mismatch up to {max_dphi} rad"


def _compare_istft(actual, expected, label, rtol=1e-8, atol=1e-9):
    a, e = np.asarray(actual), np.asarray(expected)
    assert a.shape == e.shape, f"{label}: shape {a.shape}, expected {e.shape}"
    assert a.dtype == e.dtype, f"{label}: dtype {a.dtype}, expected {e.dtype}"
    if np.iscomplexobj(e):
        _compare_complex_values(a, e, label, rtol, atol)
    else:
        np.testing.assert_allclose(a, e, rtol=rtol, atol=atol, err_msg=label)


def _round_trip_check(sol, orig_cls, win, hop, fs, x, label, kwargs=None, atol=1e-6):
    """STFT (pinned) -> ISTFT (solution) round trip against the original signal."""
    kwargs = kwargs or {}
    fft_mode = kwargs.get("fft_mode", "onesided")
    mfft = kwargs.get("mfft")
    phase_shift = kwargs.get("phase_shift", 0)
    stft_obj = orig_cls(win, hop, fs, fft_mode=fft_mode, mfft=mfft, phase_shift=phase_shift)
    S = stft_obj.stft(x)
    xhat = sol(win, hop, fs, S, **kwargs)
    n = len(x)
    np.testing.assert_allclose(xhat[:n], x, rtol=1e-6, atol=atol,
                                err_msg=f"{label}: STFT->ISTFT round trip")


# ---------------------------------------------------------------------------
# synthetic signal builders (shared with stft-forward's conventions)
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


def _make_S(orig_cls, win, hop, fs, x, fft_mode="onesided", mfft=None, phase_shift=0):
    """Realistic S: the pinned STFT of a synthetic signal, not an arbitrary array."""
    obj = orig_cls(win, hop, fs, fft_mode=fft_mode, mfft=mfft, phase_shift=phase_shift)
    return obj.stft(x)


# ---------------------------------------------------------------------------
# correctness cases
# ---------------------------------------------------------------------------
def _build_correctness_cases(orig_cls):
    cases = []

    def add(label, win, hop, fs, S, kwargs=None, expect_error=False, roundtrip=False,
            x=None):
        cases.append(dict(label=label, win=win, hop=hop, fs=fs, S=S,
                           kwargs=kwargs or {}, expect_error=expect_error,
                           roundtrip=roundtrip, x=x))

    win1, hop1, fs1 = np.hanning(50), 8, 1000.0
    x1 = _real_signal(2000, 1)
    add("small hann, default kwargs, dual_win=None", win1, hop1, fs1,
        _make_S(orig_cls, win1, hop1, fs1, x1), x=x1)

    win2, hop2, fs2 = _complex_window(64, 2), 16, 500.0
    x2 = _complex_signal(1500, 2)
    add("complex window + complex S, twosided, dual_win=None", win2, hop2, fs2,
        _make_S(orig_cls, win2, hop2, fs2, x2, fft_mode="twosided"),
        kwargs=dict(fft_mode="twosided"), x=x2)

    win3, hop3, fs3 = np.hamming(96), 24, 500.0
    x3 = _real_signal(1800, 3)
    add("centered fft_mode, real x, dual_win=None", win3, hop3, fs3,
        _make_S(orig_cls, win3, hop3, fs3, x3, fft_mode="centered"),
        kwargs=dict(fft_mode="centered"), x=x3)

    win4, hop4, fs4 = np.hanning(80), 20, 1000.0
    x4 = _real_signal(1600, 4)
    add("nonzero phase_shift, dual_win=None", win4, hop4, fs4,
        _make_S(orig_cls, win4, hop4, fs4, x4, phase_shift=15),
        kwargs=dict(phase_shift=15), x=x4)

    win5, hop5, fs5 = np.hanning(60), 15, 1000.0
    x5 = _real_signal(1400, 5)
    add("oversampled mfft > m_num, dual_win=None", win5, hop5, fs5,
        _make_S(orig_cls, win5, hop5, fs5, x5, mfft=128),
        kwargs=dict(mfft=128), x=x5)

    win6, hop6, fs6 = np.hanning(64), 16, 1000.0
    x6 = _real_signal(2000, 6)
    dual_win6 = orig_cls(win6, hop6, fs6).dual_win
    add("explicit dual_win supplied (bypasses lazy compute)", win6, hop6, fs6,
        _make_S(orig_cls, win6, hop6, fs6, x6), kwargs=dict(dual_win=dual_win6), x=x6)

    win7, hop7, fs7 = np.hanning(48), 12, 1000.0
    x7 = _real_signal(1500, 7)
    ref7 = orig_cls(win7, hop7, fs7)
    S7 = _make_S(orig_cls, win7, hop7, fs7, x7)
    q_max7 = S7.shape[-1] + ref7.p_min
    k_max7 = (q_max7 - 1) * hop7 + ref7.m_num - ref7.m_num_mid
    k0_7, k1_7 = ref7.k_min + 3, k_max7 - 3
    assert ref7.k_min <= k0_7 < k1_7 <= k_max7
    add("explicit k0/k1 sub-range", win7, hop7, fs7, S7,
        kwargs=dict(k0=k0_7, k1=k1_7), x=x7)

    win8, hop8, fs8 = np.hanning(50), 10, 1000.0
    x8 = _real_signal(math.ceil(50 / 2) + 5, 8)
    add("minimal-length S (few segments), dual_win=None", win8, hop8, fs8,
        _make_S(orig_cls, win8, hop8, fs8, x8), x=x8)

    win9, hop9, fs9 = np.hamming(200), 50, 1000.0
    x9 = _real_signal(5000, 9)
    add("larger synthetic safety net, n=5000", win9, hop9, fs9,
        _make_S(orig_cls, win9, hop9, fs9, x9), x=x9)

    cases.append(dict(label="STFT -> ISTFT round trip (onesided)",
                       win=np.hanning(128), hop=32, fs=1000.0, S=None,
                       kwargs={}, expect_error=False, roundtrip=True,
                       x=_real_signal(4000, 10)))
    cases.append(dict(label="STFT -> ISTFT round trip (twosided, complex)",
                       win=_complex_window(96, 11), hop=24, fs=1000.0, S=None,
                       kwargs=dict(fft_mode="twosided"), expect_error=False,
                       roundtrip=True, x=_complex_signal(3000, 11)))

    # --- error cases (match exception type, not message) ---
    win_e1, hop_e1, fs_e1 = np.hanning(64), 16, 1000.0
    x_e1 = _real_signal(2000, 12)
    S_e1 = _make_S(orig_cls, win_e1, hop_e1, fs_e1, x_e1)
    add("S wrong frequency-axis size raises", win_e1, hop_e1, fs_e1, S_e1[:-1],
        expect_error=True)
    add("S time-axis too small raises", win_e1, hop_e1, fs_e1, S_e1[:, :1],
        expect_error=True)
    add("dual_win wrong shape raises", win_e1, hop_e1, fs_e1, S_e1,
        kwargs=dict(dual_win=np.ones(30)), expect_error=True)

    win_bad, hop_bad, fs_bad = np.hanning(32), 64, 1000.0
    x_bad = _real_signal(500, 13)
    S_bad = _make_S(orig_cls, win_bad, hop_bad, fs_bad, x_bad)
    add("hop > len(win), dual_win=None raises (not invertible)", win_bad, hop_bad,
        fs_bad, S_bad, expect_error=True)

    add("k0 >= k1 raises", win_e1, hop_e1, fs_e1, S_e1, kwargs=dict(k0=100, k1=50),
        expect_error=True)
    add("k1-k0 shorter than ceil(m_num/2) raises", win_e1, hop_e1, fs_e1, S_e1,
        kwargs=dict(k0=0, k1=5), expect_error=True)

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
        S = _make_S(orig_cls, win, hop, fs, x)
        _compare_istft(sol(win, hop, fs, S), orig(win, hop, fs, S), "basic call")
    add("matches reference on a basic default-kwargs call (dual_win=None)", basic_call)

    def dual_win_supplied_matches_none():
        win, hop, fs = np.hanning(56), 14, 1000.0
        x = _real_signal(1200, 101)
        S = _make_S(orig_cls, win, hop, fs, x)
        dual_win = orig_cls(win, hop, fs).dual_win
        _compare_istft(sol(win, hop, fs, S, dual_win=dual_win), sol(win, hop, fs, S),
                       "explicit dual_win matches the None (lazily computed) path")
    add("explicit dual_win produces the same result as the default None path",
        dual_win_supplied_matches_none)

    def s_wrong_shape_raises():
        win, hop, fs = np.hanning(64), 16, 1000.0
        x = _real_signal(1000, 102)
        S = _make_S(orig_cls, win, hop, fs, x)
        _expect_same_exception(sol, orig, dict(win=win, hop=hop, fs=fs, S=S[:-1]),
                                "S wrong frequency-axis size")
    add("S with wrong frequency-axis size raises the same exception type",
        s_wrong_shape_raises)

    def not_invertible_raises():
        win, hop, fs = np.hanning(32), 64, 1000.0
        x = _real_signal(500, 103)
        S = _make_S(orig_cls, win, hop, fs, x)
        _expect_same_exception(sol, orig, dict(win=win, hop=hop, fs=fs, S=S),
                                "hop > len(win), dual_win=None")
    add("hop > len(win) with dual_win=None raises the same exception type",
        not_invertible_raises)

    def round_trip_smoke():
        win, hop, fs = np.hanning(96), 24, 1000.0
        x = _real_signal(2500, 104)
        _round_trip_check(sol, orig_cls, win, hop, fs, x, "round trip smoke test")
    add("pinned STFT output round-trips through the solution's ISTFT", round_trip_smoke)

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
                                  S=case["S"], **case["kwargs"])
                    _expect_same_exception(sol, orig, kwargs, label)
                elif case.get("roundtrip"):
                    _round_trip_check(sol, orig_cls, case["win"], case["hop"], case["fs"],
                                       case["x"], label, kwargs=case["kwargs"])
                    # also check the raw ISTFT value against the pinned reference
                    S = _make_S(orig_cls, case["win"], case["hop"], case["fs"], case["x"],
                                fft_mode=case["kwargs"].get("fft_mode", "onesided"),
                                mfft=case["kwargs"].get("mfft"),
                                phase_shift=case["kwargs"].get("phase_shift", 0))
                    expected = orig(case["win"], case["hop"], case["fs"], S, **case["kwargs"])
                    actual = sol(case["win"], case["hop"], case["fs"], S, **case["kwargs"])
                    _compare_istft(actual, expected, label)
                else:
                    expected = orig(case["win"], case["hop"], case["fs"], case["S"],
                                     **case["kwargs"])
                    actual = sol(case["win"], case["hop"], case["fs"], case["S"],
                                 **case["kwargs"])
                    _compare_istft(actual, expected, label)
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
# Same (window, hop, signal-length) grid as verify_stft_forward.py's, so the
# two sibling tasks are directly comparable case-for-case: the ORIGINAL call
# lands roughly in the 0.3-1.8s range and the segment count spans 34k-187k
# across the scored cases. All scored cases use fft_mode='onesided' (the
# default) and a real window/signal.
#
# *** MEASURED TRAP handled here, not left to chance: `dual_win` is
# lazily cached per-instance and its construction is O(m_num^2/hop). Both
# the pinned reference and the solution are plain functions with no
# persistent object to cache anything on across repeated timed calls, so if
# each timed call were left to compute its own dual_win from scratch (via
# the default `dual_win=None`), every one of the `calls` repetitions inside
# `_measure` would re-pay that one-time construction cost instead of the
# steady-state per-segment loop this task is about -- garbage numbers. The
# fix: compute `dual_win` ONCE per case, before any timing starts (using the
# pinned reference class, which is guaranteed correct), and pass that same
# precomputed array explicitly to BOTH the reference wrapper and the
# solution for every timed call below. See PROMPT.md's "dual window"
# section -- this is exactly why `dual_win` is a public parameter of the
# required signature.
#
# The last case is an explicit, unscored regression guard: a much larger
# window with a much smaller segment count shifts wall-clock cost onto the
# inverse FFT itself rather than the per-segment loop; it is measured and
# reported but excluded from the geometric mean.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="m=256 hop=64 n=2.2M", m=256, hop=64, n=2_200_000, seed=910_001, scored=True),
    dict(label="m=512 hop=128 n=6M", m=512, hop=128, n=6_000_000, seed=910_002, scored=True),
    dict(label="m=256 hop=64 n=4.5M", m=256, hop=64, n=4_500_000, seed=910_003, scored=True),
    dict(label="m=512 hop=64 n=4M", m=512, hop=64, n=4_000_000, seed=910_004, scored=True),
    dict(label="m=256 hop=32 n=6M", m=256, hop=32, n=6_000_000, seed=910_005, scored=True),
    dict(label="ifft-dominated-guard m=65536 hop=32768 n=20M", m=65536, hop=32768,
         n=20_000_000, seed=910_006, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="m=256 hop=64 n=200k", m=256, hop=64, n=200_000, seed=910_101, scored=True),
    dict(label="ifft-guard-quick m=8192 hop=4096 n=1M", m=8192, hop=4096, n=1_000_000,
         seed=910_102, scored=False),
]


def _clip_n_for_cap(m, hop, n):
    """Clip the signal length so the STFT matrix fed into istft (f_pts x
    num_segments, complex128) stays under BENCH_SIZE_CAP_BYTES."""
    f_pts = m // 2 + 1  # onesided, mfft == m for all timing cases
    max_segments = max(16, SIZE_CAP_OUTPUT_BYTES // (f_pts * 16))
    max_n = max_segments * hop
    return min(n, max_n)


def _time_call(fn, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn()
        return (time.perf_counter() - t0) / calls


def _measure(fn, target_seconds, repeats):
    probe = _time_call(fn, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, calls))
    return calls, _mean_std(samples)


def bench(sol, orig, orig_cls, quick=False):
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
    _warm_S = _make_S(orig_cls, _warm_win, _warm_hop, 1000.0, _warm_x)
    _warm_dual = orig_cls(_warm_win, _warm_hop, 1000.0).dual_win
    for _ in range(3):
        orig(_warm_win, _warm_hop, 1000.0, _warm_S, dual_win=_warm_dual)
        sol(_warm_win, _warm_hop, 1000.0, _warm_S, dual_win=_warm_dual)

    for case in cases:
        m, hop = case["m"], case["hop"]
        n = _clip_n_for_cap(m, hop, case["n"])
        win = np.hanning(m)
        x = _real_signal(n, case["seed"])
        S = _make_S(orig_cls, win, hop, 1000.0, x)

        # See the module-level comment above: compute dual_win ONCE, here,
        # outside the timed region, and pass it explicitly to both sides.
        dual_win = orig_cls(win, hop, 1000.0).dual_win

        def _orig_call():
            return orig(win, hop, 1000.0, S, dual_win=dual_win)

        def _sol_call():
            return sol(win, hop, 1000.0, S, dual_win=dual_win)

        # Warm up both implementations on this exact case before collecting samples.
        _orig_call()
        _sol_call()

        o_calls, (om, osd) = _measure(_orig_call, target_seconds, repeats)
        s_calls, (sm, ssd) = _measure(_sol_call, target_seconds, repeats)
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
        orig = make_orig_istft(orig_cls)
        sol = load_solution_fn(args.solution, "istft")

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
        score, table = bench(sol, orig, orig_cls, args.quick)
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
