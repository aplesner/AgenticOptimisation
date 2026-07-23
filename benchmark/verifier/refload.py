"""Loaders for the pinned reference module and the agent's solution.

The reference is the full ``scipy/stats/_multivariate.py`` file pinned in
``original/multivariate.py``.  It uses scipy-internal relative imports, so it
is executed with ``__package__`` set to ``scipy.stats`` against the installed
scipy (the container pins a compatible version).

The solution is loaded from a *copy* placed alone in a temporary directory, so
it cannot import sibling files from the agent workspace (e.g. the reference
``multivariate.py``) — the contract is a single self-contained file.
"""

import importlib.util
import os
import shutil
import sys
import tempfile


def load_original(path):
    """Return the ``vonmises_fisher`` frozen-gen instance from the pinned file."""
    import scipy.stats  # noqa: F401  -- initialise parent package for relative imports

    spec = importlib.util.spec_from_file_location(
        "scipy.stats._multivariate_original", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "scipy.stats"
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod.vonmises_fisher.rvs


def load_solution(path):
    """Return ``rvs`` from the agent's solution.py, loaded in isolation."""
    tmpdir = tempfile.mkdtemp(prefix="solution_")
    dest = os.path.join(tmpdir, "solution.py")
    shutil.copyfile(path, dest)
    spec = importlib.util.spec_from_file_location("solution", dest)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["solution"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "rvs") or not callable(mod.rvs):
        raise AttributeError(
            "solution.py must define a top-level callable `rvs`")
    return mod.rvs


def load_original_attr(path, attr):
    """Return an arbitrary attribute (e.g. ``logpdf``, ``pdf``, ``entropy``,
    ``fit``) off the ``vonmises_fisher`` frozen-gen instance in the pinned
    file, loaded the same way as ``load_original``."""
    import scipy.stats  # noqa: F401  -- initialise parent package for relative imports

    spec = importlib.util.spec_from_file_location(
        "scipy.stats._multivariate_original", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "scipy.stats"
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return getattr(mod.vonmises_fisher, attr)


def load_solution_fn(path, name):
    """Return the top-level callable `name` from the agent's solution.py,
    loaded in isolation (like ``load_solution``, but for any function name)."""
    tmpdir = tempfile.mkdtemp(prefix="solution_")
    dest = os.path.join(tmpdir, "solution.py")
    shutil.copyfile(path, dest)
    spec = importlib.util.spec_from_file_location("solution", dest)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["solution"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, name) or not callable(getattr(mod, name)):
        raise AttributeError(
            f"solution.py must define a top-level callable `{name}`")
    return getattr(mod, name)


def load_reference_numpy(path=None):
    """Load the numpy Householder reference used only for size calibration.

    Defaults to ``reference_numpy.py`` next to this file. It is a self-contained
    module exposing ``rvs``; it is never scored or compared for correctness.
    """
    if path is None:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                            "reference_numpy.py")
    spec = importlib.util.spec_from_file_location("reference_numpy", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["reference_numpy"] = mod
    spec.loader.exec_module(mod)
    if not hasattr(mod, "rvs") or not callable(mod.rvs):
        raise AttributeError("reference_numpy.py must define a callable `rvs`")
    return mod.rvs


def load_impl(kind, path):
    if kind == "original":
        return load_original(path)
    if kind == "solution":
        return load_solution(path)
    raise ValueError(kind)
