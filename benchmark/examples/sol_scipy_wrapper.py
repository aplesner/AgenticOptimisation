"""Trivial correct solution: delegate to installed scipy."""
from scipy.stats import vonmises_fisher


def rvs(mu=None, kappa=1, size=1, random_state=None):
    return vonmises_fisher.rvs(mu=mu, kappa=kappa, size=size,
                               random_state=random_state)
