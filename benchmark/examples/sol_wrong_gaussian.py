"""Wrong solution: normalized Gaussian around kappa*mu (not vMF).

Looks plausible (unit vectors concentrated around mu) but has the wrong
distribution; the verifier's KS tests must catch this.
"""
import numpy as np
from scipy._lib._util import check_random_state


def rvs(mu=None, kappa=1, size=1, random_state=None):
    mu = np.asarray(mu, dtype=float)
    if mu.ndim != 1 or not np.isclose(np.linalg.norm(mu), 1.0):
        raise ValueError("mu must be a unit vector")
    if kappa <= 0:
        raise ValueError("kappa must be positive")
    rng = check_random_state(random_state)
    dim = mu.shape[0]
    if size is None:
        shape = (dim,)
    elif np.iterable(size):
        shape = tuple(size) + (dim,)
    else:
        shape = (size, dim)
    x = rng.standard_normal(shape) + kappa * mu
    return x / np.linalg.norm(x, axis=-1, keepdims=True)
