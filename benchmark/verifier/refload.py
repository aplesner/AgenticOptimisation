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


def load_original_distribution_attr(path, distribution, attr):
    """Load ``attr`` from a distribution object in the pinned source file."""
    import scipy.stats  # noqa: F401  -- initialise parent package for relative imports

    spec = importlib.util.spec_from_file_location(
        "scipy.stats._multivariate_original", path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = "scipy.stats"
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    dist = getattr(mod, distribution)
    return getattr(dist, attr)


def load_original_attr(path, attr):
    """Return ``attr`` from the pinned ``vonmises_fisher`` object."""
    return load_original_distribution_attr(path, "vonmises_fisher", attr)


def load_original_module(path, package):
    """Exec a pinned SciPy source file as a member of ``package`` and return the
    module.

    Generalises the ``load_original`` trick to pinned files outside
    ``scipy/stats/``: the file is executed with ``__package__`` set so its
    scipy-internal *relative* imports resolve against the installed scipy, and
    it is registered in ``sys.modules`` under a unique name so repeated loads
    (and any intra-file imports) behave.

    ``package`` must match the file's real upstream home, e.g.
    ``"scipy.linalg"`` for ``original/special_matrices.py``. See
    ``original/PINNED.json`` for the pinned files, their upstream paths,
    packages and hashes.
    """
    __import__(package)  # initialise the parent package for relative imports
    unique = "_pinned_" + os.path.splitext(os.path.basename(path))[0]
    name = f"{package}.{unique}"
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    mod.__package__ = package
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


def load_original_module_attr(path, package, attr):
    """Return the module-level callable ``attr`` from a pinned SciPy file.

    The counterpart of ``load_original_distribution_attr`` for plain functions
    (``invpascal``, ``factorial``, ``cut_tree``, ``kmeans2``, ``lfilter``, ...)
    rather than methods hanging off a distribution object.
    """
    mod = load_original_module(path, package)
    fn = getattr(mod, attr, None)
    if fn is None or not callable(fn):
        raise AttributeError(
            f"pinned module {path} has no top-level callable `{attr}`")
    return fn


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
