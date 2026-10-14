"""Handwritten vectorized control for the multinomial.cov pilot task."""

import numpy as np


def cov(n, p):
    eps = np.finfo(np.result_type(np.asarray(p), np.float32)).eps * 10
    p = np.array(p, dtype=np.float64, copy=True)
    pcond = np.abs(1 - p.sum(axis=-1)) > eps
    pcond |= np.any(p < 0, axis=-1)
    pcond |= np.any(p > 1, axis=-1)

    n = np.array(n, dtype=int, copy=True)
    cond = (n < 0) | pcond

    result = -n[..., None, None] * p[..., :, None] * p[..., None, :]
    diagonal = np.arange(p.shape[-1])
    result[..., diagonal, diagonal] += n[..., None] * p

    if cond.ndim:
        result[cond] = np.nan
    elif cond:
        result[...] = np.nan
    return result
