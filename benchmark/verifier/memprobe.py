"""Subprocess memory probe: peak RSS growth of one large call.

Run as a child process so peak-RSS measurements of the solution and the
original implementation do not contaminate each other.  Prints one JSON
object on stdout.

``--task`` selects which vonmises_fisher method is measured (default ``rvs``,
unchanged behavior):
  rvs     - rvs(mu, kappa, size, random_state)
  logpdf  - logpdf(x, mu=mu, kappa=kappa) where x is (size, dim) unit vectors
  pdf     - pdf(x, mu=mu, kappa=kappa)    where x is (size, dim) unit vectors
  entropy - entropy(mu=mu, kappa=kappa)   (size is ignored)
  fit     - fit(x)                        where x is (size, dim) unit vectors
"""

import argparse
import json
import resource
import sys

import numpy as np


def peak_rss_mb():
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    # ru_maxrss is bytes on macOS, kilobytes on Linux
    return ru / (1024 * 1024) if sys.platform == "darwin" else ru / 1024


def _unit_vectors(dim, n, seed):
    rng = np.random.default_rng(seed)
    v = rng.standard_normal((n, dim))
    v /= np.linalg.norm(v, axis=-1, keepdims=True)
    return v


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--task", choices=["rvs", "logpdf", "pdf", "entropy", "fit"],
                   default="rvs")
    p.add_argument("--kind", choices=["original", "solution"], required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--kappa", type=float, required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from refload import load_impl, load_original_attr, load_solution_fn

    if args.task == "rvs":
        fn = load_impl(args.kind, args.path)
    elif args.kind == "original":
        fn = load_original_attr(args.path, args.task)
    else:
        fn = load_solution_fn(args.path, args.task)

    rng = np.random.default_rng(args.seed)
    mu = rng.standard_normal(args.dim)
    mu /= np.linalg.norm(mu)

    if args.task == "rvs":
        # Warm up with a tiny call so lazy imports/allocations land in the baseline.
        fn(mu=mu, kappa=args.kappa, size=8, random_state=np.random.default_rng(0))
        baseline = peak_rss_mb()

        out = fn(mu=mu, kappa=args.kappa, size=args.size,
                  random_state=np.random.default_rng(args.seed))
        peak = peak_rss_mb()
        n_bytes = np.asarray(out).nbytes

    elif args.task in ("logpdf", "pdf"):
        x_warm = _unit_vectors(args.dim, 8, args.seed + 1)
        fn(x_warm, mu=mu, kappa=args.kappa)
        baseline = peak_rss_mb()

        x = _unit_vectors(args.dim, args.size, args.seed + 2)
        out = fn(x, mu=mu, kappa=args.kappa)
        peak = peak_rss_mb()
        n_bytes = np.asarray(out).nbytes

    elif args.task == "entropy":
        # Scalar output; `size` is unused (kept for a uniform CLI/JSON schema).
        fn(mu=mu, kappa=args.kappa)
        baseline = peak_rss_mb()

        out = fn(mu=mu, kappa=args.kappa)
        peak = peak_rss_mb()
        n_bytes = 0

    else:  # fit
        x_warm = _unit_vectors(args.dim, 8, args.seed + 1)
        fn(x_warm)
        baseline = peak_rss_mb()

        x = _unit_vectors(args.dim, args.size, args.seed + 2)
        out = fn(x)
        peak = peak_rss_mb()
        mu_out = out[0] if isinstance(out, (tuple, list)) else out
        n_bytes = np.asarray(mu_out).nbytes

    print(json.dumps({
        "kind": args.kind,
        "task": args.task,
        "dim": args.dim,
        "kappa": args.kappa,
        "size": args.size,
        "baseline_rss_mb": round(baseline, 1),
        "peak_rss_mb": round(peak, 1),
        "call_delta_mb": round(peak - baseline, 1),
        "output_mb": round(n_bytes / (1024 * 1024), 1),
    }))


if __name__ == "__main__":
    main()
