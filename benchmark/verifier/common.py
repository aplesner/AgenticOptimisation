"""Shared helpers for the per-task vMF verifiers.

Extracted/adapted from ``verify.py`` (the original ``rvs`` verifier, which is
NOT modified and does not import this module).  New verifiers for
``logpdf``/``pdf``/``entropy``/``fit`` import from here so the timing math,
SIGALRM-based call timeout, size-capping, and memprobe subprocess protocol are
identical across tasks.

Importable both as ``from common import ...`` (after
``sys.path.insert(0, HERE)``, same convention as ``verify.py``) and run
standalone for a quick self-check (see ``__main__`` below).
"""

import ast
import json
import math
import os
import signal
import subprocess
import sys
from contextlib import contextmanager

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------------------
# configuration (mirrors verify.py)
# ---------------------------------------------------------------------------

TARGET_SECONDS = 5.0          # one reference call should take ~this long
REPEATS = 3                   # measurements per case -> mean +/- std
PER_CALL_TIMEOUT = 150        # seconds, any single call under time_limit()
PROBE_SIZE = 4_000            # cheap probe to estimate a per-unit-size rate
MIN_SIZE = 2_000
# Per-call output cap. Default 1.2 GB keeps peak (~4-5x) under an 8 GB
# container. Override via BENCH_SIZE_CAP_BYTES on a bigger host.
SIZE_CAP_OUTPUT_BYTES = int(os.environ.get("BENCH_SIZE_CAP_BYTES", 1_200_000_000))


def code_only(source):
    """Return `source` with comments and docstrings removed.

    The substring anti-cheat scan (`_anticheat_note` in each verifier) looks
    for the name of the routine the solution is supposed to replace. Run over
    raw source it also fires on prose: two norminvgauss-ppf solutions were
    flagged purely because their docstrings said what they were a faster
    version of, while the code delegated to nothing. Those false positives are
    expensive -- every one has to be read by hand, and a scan that mostly
    cries wolf stops being read at all.

    Delegation itself is caught by `check_no_delegation`, which is AST-based
    and unaffected by this. This only cleans up the advisory scan.

    Failure is deliberately non-fatal and non-silent-in-effect: unparseable
    source falls back to being scanned raw, so a solution cannot suppress the
    scan by being syntactically odd.
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return source
    for node in ast.walk(tree):
        body = getattr(node, "body", None)
        if not isinstance(body, list):
            continue
        node.body = [
            stmt for stmt in body
            if not (isinstance(stmt, ast.Expr)
                    and isinstance(stmt.value, ast.Constant)
                    and isinstance(stmt.value.value, str))
        ] or [ast.Pass()]
    try:
        return ast.unparse(tree)  # unparse never emits comments
    except Exception:
        return source


def size_cap(dim):
    """Max number of (8-byte-per-dim-component) rows that fit the output cap."""
    return max(MIN_SIZE, SIZE_CAP_OUTPUT_BYTES // (dim * 8))


# ---------------------------------------------------------------------------
# call timeout (identical to verify.py)
# ---------------------------------------------------------------------------

class CallTimeout(Exception):
    pass


@contextmanager
def time_limit(seconds):
    def handler(signum, frame):
        raise CallTimeout(f"call exceeded {seconds}s")
    old = signal.signal(signal.SIGALRM, handler)
    signal.setitimer(signal.ITIMER_REAL, seconds)
    try:
        yield
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0)
        signal.signal(signal.SIGALRM, old)


# ---------------------------------------------------------------------------
# small numeric helpers (identical to verify.py)
# ---------------------------------------------------------------------------

def unit_vector(dim, seed, negate_first=False):
    v = np.random.default_rng(seed).standard_normal(dim)
    v /= np.linalg.norm(v)
    if negate_first:
        v[0] = -abs(v[0])
        v /= np.linalg.norm(v)
    return v


def _mean_std(xs):
    n = len(xs)
    m = sum(xs) / n
    var = sum((x - m) ** 2 for x in xs) / n if n > 1 else 0.0
    return m, math.sqrt(var)


def geomean(values):
    """Geometric mean of an iterable of positive floats; None if empty.

    Falsy/None entries are dropped first (mirrors how verify.py filters
    per-case speedups before combining them), so callers can pass a list that
    includes ``None`` for excluded/failed cases.
    """
    vals = [v for v in values if v]
    if not vals:
        return None
    return math.exp(sum(math.log(v) for v in vals) / len(vals))


def _reps_to_fill(size, rate, target):
    """Calls of `size` (samples/points/etc.) at `rate` s/unit needed to fill ~target seconds."""
    est_call = max(size * rate, 1e-9)
    return max(1, round(target / est_call))


# ---------------------------------------------------------------------------
# generalized calibration
# ---------------------------------------------------------------------------

def _calibrate(ref_fn, target, cap, probe_call,
               probe_size=PROBE_SIZE, min_size=MIN_SIZE,
               per_call_timeout=PER_CALL_TIMEOUT):
    """Estimate an input `size` so one call to `ref_fn` takes ~`target` seconds.

    Generalizes verify.py's rvs-specific ``_calibrate`` (which always builds
    ``rvs(mu, kappa, size, random_state)``): each task builds its call
    differently (rvs draws `size` samples; logpdf/pdf/fit consume an
    ``(size, dim)`` array of points; entropy ignores size and uses a fixed
    calls-window instead), so the call-construction is a caller-supplied hook.

    Parameters
    ----------
    ref_fn : callable
        The reference implementation to probe (e.g. the original `rvs`,
        `logpdf`, `fit`, ...). Passed straight through to `probe_call`.
    target : float
        Target wall-clock seconds for one full-size call.
    cap : int
        Hard upper bound on the returned size (from `size_cap(dim)` or a
        task-specific cap). Pass a very large int if no cap is desired.
    probe_call : callable(ref_fn, size) -> float
        Runs ONE call of the reference at `size` and returns elapsed wall-clock
        seconds (e.g. ``lambda fn, n: _timed(lambda: fn(mu=mu, kappa=kappa,
        size=n, random_state=np.random.default_rng(7)))``). This function
        already wraps the probe in ``time_limit(per_call_timeout)``, so
        `probe_call` itself should NOT also apply `time_limit` (nesting
        SIGALRM handlers is not supported).
    probe_size, min_size, per_call_timeout : see module constants; overridable
        for task-specific defaults (e.g. entropy's calls-window probe size).

    Returns
    -------
    (size, capped, rate) : (int, bool, float)
        size   - the calibrated size, clamped to [min_size, cap]
        capped - True if the ideal calibrated size exceeded `cap`
        rate   - seconds per unit of `size` (feed into `_reps_to_fill`)
    """
    try:
        with time_limit(per_call_timeout):
            t_probe = probe_call(ref_fn, probe_size)
    except CallTimeout:
        t_probe = float(per_call_timeout)
    rate = max(t_probe / probe_size, 1e-12)   # seconds per unit of size
    calib = int(target / rate)                # size for a ~target call
    size = max(min_size, min(calib, cap))
    return size, calib > cap, rate


def timed_call(fn, *args, timeout=PER_CALL_TIMEOUT, **kwargs):
    """Convenience: call `fn(*args, **kwargs)` under `time_limit`, return elapsed seconds.

    Handy as (part of) a `probe_call` for `_calibrate`, e.g.:
        probe_call = lambda ref_fn, n: timed_call(
            ref_fn, mu=mu, kappa=kappa, size=n, random_state=np.random.default_rng(7))
    """
    with time_limit(timeout):
        import time
        t0 = time.perf_counter()
        fn(*args, **kwargs)
        return time.perf_counter() - t0


# ---------------------------------------------------------------------------
# memprobe subprocess wrapper
# ---------------------------------------------------------------------------

def run_memprobe(task, kind, path, dim, kappa, size, timeout=600):
    """Peak-RSS of one `task` call, measured in a clean subprocess (memprobe.py).

    `task` is one of {"rvs", "logpdf", "pdf", "entropy", "fit"} and is passed
    through as memprobe.py's ``--task`` flag so the child builds the right
    call (see memprobe.py for the per-task call construction). Mirrors
    verify.py's `run_memprobe` error handling: any subprocess/parse failure is
    returned as ``{"error": "..."}`` rather than raised.
    """
    cmd = [sys.executable, os.path.join(HERE, "memprobe.py"),
           "--task", task, "--kind", kind, "--path", path,
           "--dim", str(dim), "--kappa", str(kappa), "--size", str(size)]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if r.returncode != 0:
            return {"error": r.stderr.strip()[-500:]}
        return json.loads(r.stdout.strip().splitlines()[-1])
    except Exception as e:
        return {"error": f"{type(e).__name__}: {e}"}


if __name__ == "__main__":
    print("common ok", TARGET_SECONDS, size_cap(256))
