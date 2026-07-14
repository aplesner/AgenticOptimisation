"""Strong baseline (in-place rotation): torch (CPU) von Mises-Fisher sampler.

Adapted from ../vMF-sampling/src/vmf_torch_hh.py into the benchmark's
single-file `rvs(mu, kappa, size, random_state)` contract. For dim >= 4 it uses
the Wood (1994) rejection sampler for the cosine marginal, like scipy, but:

  * all inner work is done with torch tensors (float64) — the rejection loop,
    the uniform tangential direction, and the rotation are vectorised;
  * the north-pole -> mu rotation is a SINGLE Householder reflection (O(n*dim))
    rather than scipy's O(n*dim^2) QR-matrix einsum. vMF is rotationally
    symmetric about mu, so a reflection (det -1) gives the same distribution as
    a rotation and is half the work of the previous two-reflection version.
    This is the IN-PLACE variant (mutates the sample buffer -> lower peak
    memory). See sol_torch_hh.py for the out-of-place version.

For dim == 2 and dim == 3 it uses the same closed-form special cases as scipy
(`_rvs_2d` / `_rvs_3d`): the general rejection sampler + rotation is much slower
at those dims.  The upstream vMF-sampling code lacked these; they are added here.

Determinism: numpy's `random_state` is honoured by drawing a single seed from
it (so repeated calls on one Generator advance the stream, and a fixed seed is
reproducible), which then seeds torch's global RNG for this call.
"""

import math

import numpy as np
import torch
from scipy._lib._util import check_random_state


def _process_parameters(mu, kappa):
    mu = np.asarray(mu, dtype=np.float64)
    if mu.ndim != 1 or mu.size < 2:
        raise ValueError("'mu' must be a one-dimensional vector with at least "
                         "two entries")
    if not np.all(np.isfinite(mu)):
        raise ValueError("'mu' must have finite entries")
    if not np.allclose(np.linalg.norm(mu), 1.0):
        raise ValueError("'mu' must be a unit vector of norm 1.")
    kappa = float(kappa)
    if kappa <= 0:
        raise ValueError("'kappa' must be a positive scalar.")
    return mu.size, mu, kappa


def _rvs_2d(mu, kappa, n, rng):
    """dim=2: vMF reduces to the von Mises distribution on the circle (scipy _rvs_2d)."""
    mean_angle = math.atan2(mu[1], mu[0])
    angles = rng.vonmises(mean_angle, kappa, size=n)
    return np.stack([np.cos(angles), np.sin(angles)], axis=-1)


def _rvs_3d(mu, kappa, n, rng):
    """dim=3: closed-form inverse CDF for the polar coordinate (scipy _rvs_3d)."""
    u = rng.random(n)
    x = 1.0 + np.log(u + (1.0 - u) * np.exp(-2.0 * kappa)) / kappa
    temp = np.sqrt(1.0 - x * x)
    circ = rng.standard_normal((n, 2))
    circ /= np.linalg.norm(circ, axis=-1, keepdims=True)
    samples = np.empty((n, 3))
    samples[:, 0] = x
    samples[:, 1] = temp * circ[:, 0]
    samples[:, 2] = temp * circ[:, 1]
    # Householder reflection mapping the north pole e1 -> mu (O(n*dim))
    v = -mu.astype(np.float64)
    v[0] += 1.0
    vnorm2 = v @ v
    if vnorm2 > 1e-24:
        samples -= np.outer((samples @ v) * (2.0 / vnorm2), v)
    return samples


def _cos_marginal(dim, kappa, n, dtype):
    """Wood rejection sampler for t = cos(angle to the north pole)."""
    dm1 = dim - 1
    sqrt = math.sqrt(4 * kappa ** 2 + dm1 ** 2)
    env = (-2 * kappa + sqrt) / dm1
    if env == 0.0:                       # loss of precision at very large kappa
        env = dm1 / (4 * kappa) - dm1 ** 3 / (64 * kappa ** 3)
    node = (1.0 - env) / (1.0 + env)
    corr = kappa * node + dm1 * (math.log(4) + math.log(env)
                                 - 2 * math.log1p(env))
    half = 0.5 * dm1
    beta = torch.distributions.Beta(half, half)

    x = torch.empty(n, dtype=dtype)
    filled = 0
    while filled < n:
        m = n - filled
        sym_beta = beta.sample((m,)).to(dtype)
        t = (1 - (1 + env) * sym_beta) / (1 - (1 - env) * sym_beta)
        u = torch.rand(m, dtype=dtype)
        accept = (kappa * t
                  + dm1 * torch.log((1 + env - t + t * env) / (1 + env))
                  - corr) > torch.log(u)
        k = int(accept.sum().item())
        x[filled:filled + k] = t[accept]
        filled += k
    return x


def _rotate_single_hh_inplace(samples, mu_t):
    """Single Householder reflection mapping e1 -> mu, applied IN PLACE.

    H(s) = s - 2 (s·u) u,  with u = (e1 - mu) / ||e1 - mu||.  Mutates `samples`
    (lower peak memory than the out-of-place variant). Handles the antipodal
    case (mu == -e1) naturally; only mu == e1 (v == 0) needs the no-rotation
    guard.
    """
    dim = mu_t.shape[0]
    e1 = torch.zeros(dim, dtype=mu_t.dtype)
    e1[0] = 1.0
    v = e1 - mu_t
    vnorm = torch.linalg.norm(v)
    if vnorm < 1e-12:                    # mu ≈ e1, no rotation needed
        return samples
    u = v / vnorm
    dot = torch.mv(samples, u)
    dot.mul_(2.0)
    samples.sub_(torch.outer(dot, u))
    return samples


def rvs(mu=None, kappa=1, size=1, random_state=None):
    dim, mu_np, kappa = _process_parameters(mu, kappa)

    rng = check_random_state(random_state)

    if size is None:
        n, out_shape = 1, (dim,)
    elif np.iterable(size):
        size = tuple(int(s) for s in size)
        n, out_shape = int(np.prod(size)) if size else 1, size + (dim,)
    else:
        n, out_shape = int(size), (int(size), dim)

    # Low-dim closed forms (mirror scipy) — far faster than rejection + rotation.
    if dim == 2:
        return _rvs_2d(mu_np, kappa, n, rng).reshape(out_shape)
    if dim == 3:
        return _rvs_3d(mu_np, kappa, n, rng).reshape(out_shape)

    # general case (dim >= 4): torch rejection sampler + Householder rotation
    if hasattr(rng, "integers"):                 # numpy Generator
        seed = int(rng.integers(0, 2 ** 63 - 1))
    else:                                        # legacy RandomState
        seed = int(rng.randint(0, 2 ** 31 - 1))
    torch.manual_seed(seed)

    dtype = torch.float64
    t = _cos_marginal(dim, kappa, n, dtype)

    # uniform direction on S^{dim-2}, scaled to radius sqrt(1 - t^2)
    g = torch.randn((n, dim - 1), dtype=dtype)
    g.div_(torch.linalg.norm(g, dim=-1, keepdim=True))
    g.mul_(torch.sqrt(1.0 - t * t).unsqueeze(-1))

    samples = torch.empty((n, dim), dtype=dtype)
    samples[:, 0] = t
    samples[:, 1:] = g

    mu_t = torch.from_numpy(mu_np)
    if not bool(torch.isclose(mu_t[0], torch.tensor(1.0, dtype=dtype))):
        samples = _rotate_single_hh_inplace(samples, mu_t)

    return samples.numpy().reshape(out_shape)
