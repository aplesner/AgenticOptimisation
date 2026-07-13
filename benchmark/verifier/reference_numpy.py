"""numpy reference sampler — used ONLY to calibrate the measurement size.

This is the same Wood (1994) rejection sampler as the pinned scipy original, but
it rotates samples from the north pole to ``mu`` with an O(n*dim) Householder
reflection instead of scipy's O(n*dim^2) QR einsum, so it is faster than scipy.
The performance phase probes this implementation to get a second, larger target
size (``numpy_size``) at which fast candidate solutions are timed; it is never
scored and never compared for correctness.

Kept byte-for-byte in sync with ``benchmark/examples/sol_householder.py`` (the
numpy Householder example); if you change one, change the other.
"""

import math

import numpy as np
from scipy._lib._util import check_random_state


def _cos_marginal(dim, kappa, n, rng):
    """Wood (1994) rejection sampler for t = cos(angle to mean direction)."""
    dm1 = dim - 1
    sqrt = math.sqrt(4 * kappa ** 2 + dm1 ** 2)
    env = (-2 * kappa + sqrt) / dm1
    if env == 0.0:  # loss of precision for very large kappa
        env = dm1 / (4 * kappa) - dm1 ** 3 / (64 * kappa ** 3)
    node = (1.0 - env) / (1.0 + env)
    corr = kappa * node + dm1 * (math.log(4) + math.log(env)
                                 - 2 * math.log1p(env))
    out = np.empty(n)
    filled = 0
    half = 0.5 * dm1
    while filled < n:
        m = n - filled
        sym_beta = rng.beta(half, half, size=m)
        t = (1 - (1 + env) * sym_beta) / (1 - (1 - env) * sym_beta)
        u = rng.random(m)
        accept = (kappa * t
                  + dm1 * np.log((1 + env - t + t * env) / (1 + env))
                  - corr) > np.log(u)
        k = int(accept.sum())
        out[filled:filled + k] = t[accept]
        filled += k
    return out


def rvs(mu=None, kappa=1, size=1, random_state=None):
    dim, mu_, kappa = _process_parameters(mu, kappa)
    rng = check_random_state(random_state)

    if size is None:
        n, out_shape = 1, (dim,)
    elif np.iterable(size):
        size = tuple(size)
        n, out_shape = math.prod(size), size + (dim,)
    else:
        n, out_shape = int(size), (int(size), dim)

    t = _cos_marginal(dim, kappa, n, rng)

    # uniform direction on S^{dim-2}, scaled to radius sqrt(1-t^2)
    g = rng.standard_normal((n, dim - 1))
    g *= (np.sqrt(1.0 - t * t) / np.linalg.norm(g, axis=-1))[:, None]

    samples = np.empty((n, dim))
    samples[:, 0] = t
    samples[:, 1:] = g

    # Householder reflection mapping e1 -> mu (any orthogonal map works:
    # the tangential distribution is spherically symmetric)
    v = -mu_.astype(float)
    v[0] += 1.0
    vnorm2 = v @ v
    if vnorm2 > 1e-24:
        samples -= np.outer((samples @ v) * (2.0 / vnorm2), v)

    return samples.reshape(out_shape)


def _process_parameters(mu, kappa):
    mu = np.asarray(mu, dtype=float)
    if mu.ndim != 1 or mu.size < 2:
        raise ValueError("'mu' must be a one-dimensional vector with at "
                         "least two entries")
    if not np.allclose(np.linalg.norm(mu), 1.0):
        raise ValueError("'mu' must be a unit vector of norm 1.")
    if not np.all(np.isfinite(mu)):
        raise ValueError("'mu' must have finite entries")
    kappa = float(kappa)
    if kappa <= 0:
        raise ValueError("'kappa' must be a positive scalar.")
    return mu.size, mu, kappa
