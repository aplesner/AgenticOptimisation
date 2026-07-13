"""Subprocess memory probe: peak RSS growth of one large rvs() call.

Run as a child process so peak-RSS measurements of the solution and the
original implementation do not contaminate each other.  Prints one JSON
object on stdout.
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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", choices=["original", "solution"], required=True)
    p.add_argument("--path", required=True)
    p.add_argument("--dim", type=int, required=True)
    p.add_argument("--kappa", type=float, required=True)
    p.add_argument("--size", type=int, required=True)
    p.add_argument("--seed", type=int, default=1234)
    args = p.parse_args()

    sys.path.insert(0, __file__.rsplit("/", 1)[0])
    from refload import load_impl

    rvs = load_impl(args.kind, args.path)

    rng = np.random.default_rng(args.seed)
    mu = rng.standard_normal(args.dim)
    mu /= np.linalg.norm(mu)

    # Warm up with a tiny call so lazy imports/allocations land in the baseline.
    rvs(mu=mu, kappa=args.kappa, size=8, random_state=np.random.default_rng(0))
    baseline = peak_rss_mb()

    out = rvs(mu=mu, kappa=args.kappa, size=args.size,
              random_state=np.random.default_rng(args.seed))
    peak = peak_rss_mb()
    n_bytes = np.asarray(out).nbytes

    print(json.dumps({
        "kind": args.kind,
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
