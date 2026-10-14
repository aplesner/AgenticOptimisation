#!/usr/bin/env python3
"""Correctness and throughput verifier for the LEGACY scipy.signal.istft
free function (scipy/signal/_spectral_py.py) -- NOT the newer
`ShortTimeFFT.istft` class method (scipy/signal/_short_time_fft.py, covered
by the sibling `stft-inverse` task against a different pinned file). See the
anti-cheat section below: this verifier blocks delegation to BOTH, since
either would let a solution sidestep the actual exercise.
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
from common import CallTimeout, time_limit, _mean_std, geomean, SIZE_CAP_OUTPUT_BYTES, code_only  # noqa: E402
from refload import load_original_module_attr, load_solution_fn  # noqa: E402

TASK = "legacy-istft"
FUNCTION = "istft"
PACKAGE = "scipy.signal"
PER_CALL_TIMEOUT = 90

# ---------------------------------------------------------------------------
# anti-cheat: block delegation to the installed/pinned legacy free function
# `scipy.signal.istft` (the actual target) AND to the `ShortTimeFFT` class
# (a DIFFERENT implementation of a similar transform, pinned in a different
# file for the sibling `stft-forward`/`stft-inverse` tasks). Using either
# would sidestep this task's exercise, so both are hard-blocked. Ordinary
# NumPy/SciPy primitives (scipy.fft.irfft/ifft, scipy.signal.get_window,
# ...) are allowed and expected -- see PROMPT.md.
# ---------------------------------------------------------------------------
LEGACY_FUNC_NAMES = ("istft",)
CLASS_NAMES = ("ShortTimeFFT",)

ANTICHEAT_NEEDLES = (
    "scipy.signal.istft",
    "_spectral_py",
    "ShortTimeFFT",
    "_short_time_fft",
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
    """Hard-fail if the solution reaches the installed/pinned legacy `istft`
    function or the `ShortTimeFFT` class, whether by name, module attribute,
    `getattr`, or a dynamic import of either private module."""
    tree = ast.parse(source)

    legacy_aliases = {}             # local name -> real legacy name ("istft")
    class_aliases = set()           # local names bound directly to ShortTimeFFT
    signal_module_aliases = set()   # local names bound to the scipy.signal module
    private_module_aliases = set()  # local names bound to _spectral_py / _short_time_fft
    scipy_aliases = set()           # local names bound to the bare `scipy` package

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if alias.name == "scipy":
                    scipy_aliases.add(alias.asname or "scipy")
                elif alias.name == "scipy.signal":
                    signal_module_aliases.add(alias.asname or "signal")
                elif alias.name in ("scipy.signal._spectral_py", "scipy.signal._short_time_fft"):
                    private_module_aliases.add(alias.asname or alias.name.split(".")[-1])
        elif isinstance(node, ast.ImportFrom):
            if node.module == "scipy.signal":
                for alias in node.names:
                    if alias.name in LEGACY_FUNC_NAMES:
                        legacy_aliases[alias.asname or alias.name] = alias.name
                    elif alias.name in CLASS_NAMES:
                        class_aliases.add(alias.asname or alias.name)
                    elif alias.name in ("_spectral_py", "_short_time_fft"):
                        private_module_aliases.add(alias.asname or alias.name)
            elif node.module in ("scipy.signal._spectral_py", "scipy.signal._short_time_fft"):
                for alias in node.names:
                    if alias.name in LEGACY_FUNC_NAMES:
                        legacy_aliases[alias.asname or alias.name] = alias.name
                    elif alias.name in CLASS_NAMES:
                        class_aliases.add(alias.asname or alias.name)
            elif node.module == "scipy":
                for alias in node.names:
                    if alias.name == "signal":
                        signal_module_aliases.add(alias.asname or alias.name)

    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        chain = _attribute_chain(node.func)

        # getattr(X, "istft") / getattr(X, "ShortTimeFFT")
        if (isinstance(node.func, ast.Name) and node.func.id == "getattr"
                and len(node.args) >= 2):
            name_arg = _str_const(node.args[1])
            if name_arg in LEGACY_FUNC_NAMES or name_arg in CLASS_NAMES:
                raise AssertionError(
                    f"solution recovers {name_arg!r} via getattr() -- delegation")

        # importlib.import_module("scipy.signal._spectral_py") / __import__(...)
        is_import_module_call = (
            (isinstance(node.func, ast.Attribute) and node.func.attr == "import_module")
            or (isinstance(node.func, ast.Name) and node.func.id in ("import_module", "__import__"))
        )
        if is_import_module_call and node.args:
            mod_arg = _str_const(node.args[0])
            if mod_arg and ("_spectral_py" in mod_arg or "_short_time_fft" in mod_arg):
                raise AssertionError(
                    f"solution dynamically imports {mod_arg!r} -- delegation")

        if not chain:
            continue

        # bare `istft(...)` / `ShortTimeFFT(...)` where that name was imported directly
        if len(chain) == 1 and chain[0] in legacy_aliases:
            raise AssertionError(
                f"solution delegates to scipy.signal.{legacy_aliases[chain[0]]}")
        if len(chain) == 1 and chain[0] in class_aliases:
            raise AssertionError("solution delegates to scipy.signal.ShortTimeFFT")

        # `alias.istft(...)` / `alias.ShortTimeFFT(...)` where alias is
        # scipy.signal or one of the private modules
        if len(chain) >= 2 and (chain[-2] in signal_module_aliases or
                                 chain[-2] in private_module_aliases):
            if chain[-1] in LEGACY_FUNC_NAMES or chain[-1] in CLASS_NAMES:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")

        # `scipy.signal.istft(...)` / `scipy.signal.ShortTimeFFT(...)` via a
        # bound `scipy` alias
        if chain[0] in scipy_aliases and len(chain) >= 3 and chain[1] == "signal":
            if chain[-1] in LEGACY_FUNC_NAMES or chain[-1] in CLASS_NAMES:
                raise AssertionError(f"solution delegates to scipy.signal.{chain[-1]}")


def _anticheat_note(source):
    """Non-blocking record of suspicious substrings for manual review."""
    # Scan code, not prose: a docstring naming the routine being
    # replaced is not delegation. See common.code_only.
    source = code_only(source)
    hits = [needle for needle in ANTICHEAT_NEEDLES if needle in source]
    return {"suspicious_substrings": hits}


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
def _compare_istft(actual, expected, label, rtol=1e-8, atol=1e-9):
    at, ax = actual
    et, ex = expected
    at, et = np.asarray(at), np.asarray(et)
    ax, ex = np.asarray(ax), np.asarray(ex)
    assert at.shape == et.shape, f"{label}: time array shape {at.shape}, expected {et.shape}"
    np.testing.assert_allclose(at, et, rtol=1e-9, atol=1e-12, err_msg=f"{label} (time array)")
    assert ax.shape == ex.shape, f"{label}: x shape {ax.shape}, expected {ex.shape}"
    assert ax.dtype == ex.dtype, f"{label}: x dtype {ax.dtype}, expected {ex.dtype}"
    if ex.size == 0:
        return
    np.testing.assert_allclose(ax, ex, rtol=rtol, atol=atol, err_msg=f"{label} (x)")


def _round_trip_check(sol, stft_orig, x, label, stft_kwargs=None, istft_kwargs=None,
                       rtol=1e-6, atol=1e-6):
    """STFT (pinned, legacy) -> ISTFT (solution) round trip against the original signal."""
    stft_kwargs = stft_kwargs or {}
    istft_kwargs = istft_kwargs or {}
    f, t, Zxx = stft_orig(x, **stft_kwargs)
    _, xhat = sol(Zxx, **istft_kwargs)
    n = len(x)
    assert len(xhat) >= n, f"{label}: reconstruction shorter than input"
    np.testing.assert_allclose(np.asarray(xhat)[:n], x, rtol=rtol, atol=atol,
                                err_msg=f"{label}: STFT->ISTFT round trip")


# ---------------------------------------------------------------------------
# synthetic signal builders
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


def _random_complex(shape, seed):
    rng = np.random.default_rng(seed)
    return rng.standard_normal(shape) + 1j * rng.standard_normal(shape)


# ---------------------------------------------------------------------------
# correctness cases
# ---------------------------------------------------------------------------
def _build_correctness_cases(stft_orig):
    cases = []

    def add(label, Zxx, kwargs=None, expect_error=False, roundtrip=False,
            x=None, stft_kwargs=None):
        cases.append(dict(label=label, Zxx=Zxx, kwargs=kwargs or {},
                           expect_error=expect_error, roundtrip=roundtrip,
                           x=x, stft_kwargs=stft_kwargs or {}))

    # --- basic complex-input / real-output cases, various nperseg/noverlap ---
    x1 = _real_signal(2000, 1)
    _, _, Z1 = stft_orig(x1, nperseg=64, noverlap=32)
    add("default nperseg/noverlap (complex Zxx -> real x)", Z1, kwargs=dict(nperseg=64, noverlap=32))

    x2 = _real_signal(1500, 2)
    _, _, Z2 = stft_orig(x2, nperseg=32, noverlap=8)
    add("small nperseg, non-default (low) noverlap", Z2, kwargs=dict(nperseg=32, noverlap=8))

    x3 = _real_signal(1800, 3)
    _, _, Z3 = stft_orig(x3, nperseg=48, noverlap=24, nfft=64)
    add("nfft > nperseg (zero-padded FFT)", Z3, kwargs=dict(nperseg=48, noverlap=24, nfft=64))

    x4 = _real_signal(3000, 4)
    _, _, Z4 = stft_orig(x4, nperseg=65, noverlap=32)
    add("odd nperseg, unpadded (nfft=None)", Z4, kwargs=dict(nperseg=65, noverlap=32))

    x5 = _real_signal(1600, 5)
    _, _, Z5 = stft_orig(x5, nperseg=80, noverlap=20)
    add("noverlap = nperseg/4 (75% hop)", Z5, kwargs=dict(nperseg=80, noverlap=20))

    # --- input_onesided=False: complex Zxx from a twosided STFT, complex output ---
    x6 = _real_signal(1500, 6)
    _, _, Z6 = stft_orig(x6, nperseg=64, noverlap=32, return_onesided=False)
    add("input_onesided=False (twosided, complex output)", Z6,
        kwargs=dict(nperseg=64, noverlap=32, input_onesided=False))

    x7c = _complex_signal(1500, 7)
    _, _, Z7 = stft_orig(x7c, nperseg=64, noverlap=32, return_onesided=False)
    add("complex input signal, twosided round trip components", Z7,
        kwargs=dict(nperseg=64, noverlap=32, input_onesided=False))

    # --- window handling ---
    x8 = _real_signal(1600, 8)
    _, _, Z8 = stft_orig(x8, window=np.hamming(64), nperseg=64, noverlap=32)
    add("explicit array window (hamming)", Z8,
        kwargs=dict(window=np.hamming(64), nperseg=64, noverlap=32))

    # --- boundary handling ---
    x9 = _real_signal(1700, 9)
    _, _, Z9 = stft_orig(x9, nperseg=64, noverlap=32, boundary=None)
    add("boundary=False (no boundary extension to strip)", Z9,
        kwargs=dict(nperseg=64, noverlap=32, boundary=False))

    # --- scaling ---
    x10 = _real_signal(1600, 10)
    _, _, Z10 = stft_orig(x10, nperseg=64, noverlap=32, scaling='psd')
    add("scaling='psd'", Z10, kwargs=dict(nperseg=64, noverlap=32, scaling='psd'))

    # --- time_axis / freq_axis handling: transpose Zxx and pass matching axes ---
    x11 = _real_signal(1500, 11)
    _, _, Z11 = stft_orig(x11, nperseg=64, noverlap=32)
    Z11_swapped = np.swapaxes(Z11, 0, 1)  # (time, freq) instead of (freq, time)
    add("time_axis=0, freq_axis=1 (swapped from default)", Z11_swapped,
        kwargs=dict(nperseg=64, noverlap=32, time_axis=0, freq_axis=1))

    # --- extra leading (batch) dimensions ---
    x12 = _real_signal(1500, 12)
    _, _, Z12 = stft_orig(x12, nperseg=64, noverlap=32)
    Z12_batch = np.stack([Z12, Z12 * 0.5, Z12 * -1.0], axis=0)
    add("extra leading batch dimension", Z12_batch, kwargs=dict(nperseg=64, noverlap=32))

    # --- default nperseg/nfft inference from Zxx.shape (nperseg=None) ---
    x13 = _real_signal(2000, 13)
    _, _, Z13 = stft_orig(x13, nperseg=64, noverlap=32)
    add("nperseg=None (inferred from Zxx shape)", Z13, kwargs=dict(noverlap=32))

    # --- purely real Zxx (structural cast path), not from a real signal ---
    Z14 = np.abs(_random_complex((33, 40), 14))
    add("purely real-valued Zxx input (gets cast to complex)", Z14, kwargs=dict(nperseg=64, noverlap=32))

    # --- multiple breakpoints in scaling/nperseg together with fs != 1 ---
    x15 = _real_signal(2400, 15)
    _, _, Z15 = stft_orig(x15, fs=500.0, nperseg=100, noverlap=40)
    add("fs != 1.0, nperseg=100, noverlap=40", Z15, kwargs=dict(fs=500.0, nperseg=100, noverlap=40))

    # --- minimal-length Zxx (few segments) ---
    x16 = _real_signal(200, 16)
    _, _, Z16 = stft_orig(x16, nperseg=64, noverlap=32)
    Z16_min = Z16[:, :2]
    add("minimal Zxx (2 segments)", Z16_min, kwargs=dict(nperseg=64, noverlap=32))

    # --- STFT -> ISTFT round trips against the original signal ---
    cases.append(dict(label="round trip: default hann_periodic, nperseg=128, noverlap=64",
                       Zxx=None, kwargs={}, expect_error=False, roundtrip=True,
                       x=_real_signal(5000, 20),
                       stft_kwargs=dict(nperseg=128, noverlap=64),
                       ))
    # (kwargs for the istft side of the round trip must mirror stft_kwargs)
    cases[-1]["kwargs"] = dict(nperseg=128, noverlap=64)

    cases.append(dict(label="round trip: complex signal, twosided",
                       Zxx=None, kwargs=dict(nperseg=96, noverlap=48, input_onesided=False),
                       expect_error=False, roundtrip=True,
                       x=_complex_signal(3000, 21),
                       stft_kwargs=dict(nperseg=96, noverlap=48, return_onesided=False)))

    cases.append(dict(label="round trip: nfft padding",
                       Zxx=None, kwargs=dict(nperseg=50, noverlap=25, nfft=64),
                       expect_error=False, roundtrip=True,
                       x=_real_signal(4000, 22),
                       stft_kwargs=dict(nperseg=50, noverlap=25, nfft=64)))

    cases.append(dict(label="round trip: psd scaling",
                       Zxx=None, kwargs=dict(nperseg=64, noverlap=32, scaling='psd'),
                       expect_error=False, roundtrip=True,
                       x=_real_signal(4000, 23),
                       stft_kwargs=dict(nperseg=64, noverlap=32, scaling='psd')))

    # --- error cases (match exception type, not message) ---
    x_e1 = _real_signal(1500, 30)
    _, _, Z_e1 = stft_orig(x_e1, nperseg=64, noverlap=32)
    add("Zxx.ndim < 2 raises", np.zeros(10, dtype=complex), expect_error=True)
    add("freq_axis == time_axis raises", Z_e1, kwargs=dict(freq_axis=-1, time_axis=-1),
        expect_error=True)
    add("nperseg < 1 raises", Z_e1, kwargs=dict(nperseg=0), expect_error=True)
    add("nfft < nperseg raises", Z_e1, kwargs=dict(nperseg=64, nfft=32), expect_error=True)
    add("noverlap >= nperseg raises", Z_e1, kwargs=dict(nperseg=64, noverlap=64),
        expect_error=True)
    add("array window with wrong length raises", Z_e1,
        kwargs=dict(nperseg=64, window=np.ones(10)), expect_error=True)
    add("array window not 1-D raises", Z_e1,
        kwargs=dict(nperseg=64, window=np.ones((8, 8))), expect_error=True)
    add("invalid scaling raises", Z_e1, kwargs=dict(nperseg=64, noverlap=32, scaling="bogus"),
        expect_error=True)

    return cases


QUICK_CORRECTNESS_N = 8


# ---------------------------------------------------------------------------
# interface checks
# ---------------------------------------------------------------------------
def check_interface(sol, orig, stft_orig, source):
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
        x = _real_signal(1000, 100)
        _, _, Z = stft_orig(x, nperseg=64, noverlap=32)
        _compare_istft(sol(Z, nperseg=64, noverlap=32), orig(Z, nperseg=64, noverlap=32),
                        "basic call")
    add("matches reference on a basic call", basic_call)

    def twosided_call():
        x = _real_signal(1200, 101)
        _, _, Z = stft_orig(x, nperseg=56, noverlap=14, return_onesided=False)
        _compare_istft(sol(Z, nperseg=56, noverlap=14, input_onesided=False),
                        orig(Z, nperseg=56, noverlap=14, input_onesided=False),
                        "twosided call")
    add("matches reference on input_onesided=False", twosided_call)

    def s_ndim_raises():
        _expect_same_exception(sol, orig, dict(Zxx=np.zeros(10, dtype=complex)),
                                "Zxx.ndim < 2")
    add("Zxx.ndim < 2 raises the same exception type", s_ndim_raises)

    def bad_scaling_raises():
        x = _real_signal(1000, 102)
        _, _, Z = stft_orig(x, nperseg=64, noverlap=32)
        _expect_same_exception(sol, orig, dict(Zxx=Z, nperseg=64, noverlap=32, scaling="bogus"),
                                "invalid scaling")
    add("invalid scaling raises the same exception type", bad_scaling_raises)

    def round_trip_smoke():
        x = _real_signal(2500, 104)
        _round_trip_check(sol, stft_orig, x, "round trip smoke test",
                           stft_kwargs=dict(nperseg=96, noverlap=48),
                           istft_kwargs=dict(nperseg=96, noverlap=48))
    add("pinned STFT output round-trips through the solution's ISTFT", round_trip_smoke)

    return checks


def check_correctness(sol, orig, stft_orig, quick=False):
    cases = _build_correctness_cases(stft_orig)
    if quick:
        errs = [c for c in cases if c["expect_error"]][:2]
        cases = cases[:QUICK_CORRECTNESS_N] + errs
    results = []
    all_ok = True
    for case in cases:
        label = case["label"]
        entry = {"label": label}
        try:
            with time_limit(PER_CALL_TIMEOUT):
                if case["expect_error"]:
                    kwargs = dict(Zxx=case["Zxx"], **case["kwargs"])
                    _expect_same_exception(sol, orig, kwargs, label)
                elif case.get("roundtrip"):
                    _round_trip_check(sol, stft_orig, case["x"], label,
                                       stft_kwargs=case["stft_kwargs"],
                                       istft_kwargs=case["kwargs"])
                    # also check the raw ISTFT value against the pinned reference
                    f, t, Z = stft_orig(case["x"], **case["stft_kwargs"])
                    expected = orig(Z, **case["kwargs"])
                    actual = sol(Z, **case["kwargs"])
                    _compare_istft(actual, expected, label)
                else:
                    expected = orig(case["Zxx"], **case["kwargs"])
                    actual = sol(case["Zxx"], **case["kwargs"])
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
# Mechanism recap (see PROMPT.md for what the solution is told): the pinned
# legacy `istft` already batches its inverse FFT into ONE `irfft`/`ifft` call
# over all segments at once (`ifunc(Zxx, axis=-2, n=nfft)`); unlike the
# `ShortTimeFFT` sibling task, there is no per-segment FFT-dispatch overhead
# to remove. What remains is the overlap-add loop:
#
#   for ii in range(nseg):
#       x[..., ii*nstep:ii*nstep+nperseg] += xsubs[..., ii] * win
#       norm[..., ii*nstep:ii*nstep+nperseg] += win**2
#
# a real, measurable, but BOUNDED source of Python-level overhead: the
# batched irfft itself already accounts for a large share of total wall
# time, especially as `nperseg` grows, so no implementation can push the
# overall speedup arbitrarily high. Measured on this host with a careful
# (but not exotic) vectorized rewrite of just this loop, at the single
# standard default `noverlap = nperseg // 2` (the literal library default
# when `noverlap=None`, not a cherry-picked ratio -- see SCREENING_RULES.md
# trap 7):
#
#   nperseg=192   -> ~2.36x      nperseg=512   -> ~1.52x
#   nperseg=256   -> ~2.00x      nperseg=1024  -> ~1.33x
#
#   scored geomean over {192, 256, 512, 1024} @ 50% overlap: ~1.75x
#
# and it keeps shrinking as nperseg grows further -- by nperseg=2048 (same
# 50% overlap) the loop's share of total wall time is small enough that
# careless vectorization overhead (extra copies/reshapes) can even eat the
# whole gain. That's the deliberate GUARD case below: little to no headroom
# is genuinely available there, so a solution that wins big elsewhere by
# regressing this case is caught (scored: False, like verify_detrend.py's
# constant-guard and verify_stft_inverse.py's ifft-dominated-guard).
#
# Run-to-run noise measured on this host with this exact `_measure` scheme
# (target_seconds=0.5, repeats=3): relative std of the mean is consistently
# well under 1% (0.2-0.9%) across all cases below, i.e. two orders of
# magnitude smaller than the smallest scored speedup margin (~1.33x), so the
# scored differences are not noise.
# ---------------------------------------------------------------------------
TIMING_CASES = [
    dict(label="nperseg=192 (50% overlap) n=6M", nperseg=192, n=6_000_000, seed=810_001, scored=True),
    dict(label="nperseg=256 (50% overlap) n=8M", nperseg=256, n=8_000_000, seed=810_002, scored=True),
    dict(label="nperseg=512 (50% overlap) n=10M", nperseg=512, n=10_000_000, seed=810_003, scored=True),
    dict(label="nperseg=1024 (50% overlap) n=14M", nperseg=1024, n=14_000_000, seed=810_004, scored=True),
    dict(label="low-headroom-guard nperseg=2048 (50% overlap) n=16M", nperseg=2048,
         n=16_000_000, seed=810_005, scored=False),
]
QUICK_TIMING_CASES = [
    dict(label="nperseg=256 (50% overlap) n=400k", nperseg=256, n=400_000, seed=810_101, scored=True),
    dict(label="low-headroom-guard nperseg=2048 n=2M", nperseg=2048, n=2_000_000,
         seed=810_102, scored=False),
]


def _clip_n_for_cap(nperseg, n):
    """Clip signal length so the STFT matrix fed into istft (f_pts x
    num_segments, complex128) stays under BENCH_SIZE_CAP_BYTES."""
    step = nperseg // 2  # all timing cases use the default 50% overlap
    f_pts = nperseg // 2 + 1
    max_segments = max(16, SIZE_CAP_OUTPUT_BYTES // (f_pts * 16))
    max_n = max_segments * step
    return min(n, max_n)


def _time_call(fn, calls):
    with time_limit(PER_CALL_TIMEOUT):
        t0 = time.perf_counter()
        for _ in range(calls):
            fn()
        return (time.perf_counter() - t0) / calls


def _measure(fn, target_seconds, repeats):
    """Returns (calls, (mean, std), median) over `repeats` independent samples,
    each itself the average of `calls` back-to-back invocations.

    This task's margin is only ~1.7x, so a single repeat clobbered by an
    unrelated scheduling hiccup (observed once during calibration on this
    host, under heavy concurrent load from other benchmark runs: one repeat
    at nperseg=1024 came back ~40% slower than its neighbors while the other
    4/5 repeats agreed to within ~1%) must not be allowed to swing the
    reported speedup. The MEDIAN across repeats is used as the point
    estimate fed into the speedup ratio; mean/std are still reported for
    diagnostics.
    """
    probe = _time_call(fn, 1)
    calls = max(1, min(1000, math.ceil(target_seconds / max(probe, 1e-9))))
    samples = []
    for _ in range(repeats):
        gc.collect()
        samples.append(_time_call(fn, calls))
    mean, std = _mean_std(samples)
    median = sorted(samples)[len(samples) // 2]
    return calls, (mean, std), median


def bench(sol, orig, stft_orig, quick=False):
    cases = QUICK_TIMING_CASES if quick else TIMING_CASES
    target_seconds = 0.05 if quick else 0.5
    repeats = 3 if quick else 5
    table = []
    scored_speedups = []

    # Warm-up: the machine may be under load from other concurrent runs, so
    # run a small throwaway case before the real measurements to avoid
    # penalizing the first scored case with a cold clock.
    _warm_x = _real_signal(20_000, 0)
    _, _, _warm_Z = stft_orig(_warm_x, nperseg=64, noverlap=32)
    for _ in range(3):
        orig(_warm_Z, nperseg=64, noverlap=32)
        sol(_warm_Z, nperseg=64, noverlap=32)

    for case in cases:
        nperseg = case["nperseg"]
        n = _clip_n_for_cap(nperseg, case["n"])
        noverlap = nperseg // 2
        x = _real_signal(n, case["seed"])
        f, t, Z = stft_orig(x, nperseg=nperseg, noverlap=noverlap)
        nseg = Z.shape[-1]

        def _orig_call():
            return orig(Z, nperseg=nperseg, noverlap=noverlap)

        def _sol_call():
            return sol(Z, nperseg=nperseg, noverlap=noverlap)

        # Warm up both implementations on this exact case before collecting samples.
        _orig_call()
        _sol_call()

        o_calls, (om, osd), omed = _measure(_orig_call, target_seconds, repeats)
        s_calls, (sm, ssd), smed = _measure(_sol_call, target_seconds, repeats)
        # Speedup is computed from the MEDIAN of repeats (robust to a single
        # scheduling-hiccup outlier); mean/std are reported for diagnostics.
        speedup = omed / smed if smed > 0 else None
        scored = case.get("scored", True)
        if scored and speedup:
            scored_speedups.append(speedup)
        table.append({
            "label": case["label"],
            "nperseg": nperseg,
            "noverlap": noverlap,
            "n": n,
            "nseg": int(nseg),
            "scored": scored,
            "reps": s_calls,
            "reps_orig": o_calls,
            "t_original_ms_mean": round(om * 1e3, 4),
            "t_original_ms_std": round(osd * 1e3, 4),
            "t_original_ms_median": round(omed * 1e3, 4),
            "t_solution_ms_mean": round(sm * 1e3, 4),
            "t_solution_ms_std": round(ssd * 1e3, 4),
            "t_solution_ms_median": round(smed * 1e3, 4),
            "noise_pct_of_mean": round(100 * osd / om, 3) if om else None,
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
        stft_orig = load_original_module_attr(args.original, PACKAGE, "stft")
        sol = load_solution_fn(args.solution, FUNCTION)

        print("== phase 1: interface ==", flush=True)
        result["interface"] = check_interface(sol, orig, stft_orig, source)
        for check in result["interface"]:
            print(f"  [{'ok' if check['ok'] else 'FAIL'}] {check['name']}"
                  + (f" -- {check['error']}" if not check["ok"] else ""), flush=True)

        print("== phase 2: correctness ==", flush=True)
        corr_ok, correctness = check_correctness(sol, orig, stft_orig, args.quick)
        result["correctness"] = correctness
        for case in correctness:
            print(f"  [{'ok' if case['ok'] else 'FAIL'}] {case['label']}"
                  + (f" -- {case['error']}" if not case["ok"] else ""), flush=True)

        result["correct"] = all(c["ok"] for c in result["interface"]) and corr_ok

        print("== phase 3: performance ==", flush=True)
        score, table = bench(sol, orig, stft_orig, args.quick)
        result["perf"] = table
        for row in table:
            tag = "" if row["scored"] else " (unscored, low-headroom guard)"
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
