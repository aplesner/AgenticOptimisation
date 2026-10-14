#!/usr/bin/env python3
"""Inventory benchmark candidates in the pinned scipy.stats multivariate source.

This is intentionally a reviewed inventory, not an LOC-based recommendation.
It parses the pinned source to ensure every public generator method is accounted
for, then writes a CSV suitable for planning task/verifier implementation.
"""

from __future__ import annotations

import argparse
import ast
import csv
import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SOURCE = ROOT / "original" / "multivariate.py"
DEFAULT_OUTPUT = Path(__file__).with_name("multivariate_candidates.csv")
PINNED_SHA256 = "9c4073ff8ed8d46628552431a0928be062d1e1c89203c2d7d0cbb17d5a7c202c"

# A: recommended first-wave benchmark target.
# B: viable, but expected to have less headroom or a more expensive verifier.
# exclude: redundant, trivial, or dominated by an implementation outside this file.
A = {
    ("multivariate_normal", "logpdf"): ("Batched linear algebra and parameter processing.", "Numerical oracle over dense, diagonal, and singular covariance grids."),
    ("multivariate_normal", "fit"): ("Scalable mean/covariance estimation with validation overhead.", "Compare fitted parameters and fixed-parameter cases."),
    ("matrix_normal", "logpdf"): ("Kronecker-structured batched density evaluation.", "Numerical oracle across matrix and batch shapes."),
    ("matrix_normal", "rvs"): ("Two-sided matrix transforms expose allocation and batching choices.", "Seed semantics plus moments and covariance checks."),
    ("matrix_t", "logpdf"): ("Several decompositions and batched matrix products.", "Numerical oracle across matrix shapes, batches, and degrees of freedom."),
    ("matrix_t", "rvs"): ("Wishart draw plus matrix transforms; meaningful batching choices.", "Seed semantics plus distributional projections."),
    ("dirichlet", "cov"): ("Quadratic output construction can test allocation strategy.", "Exact formula over scalar and batched concentration parameters."),
    ("wishart", "logpdf"): ("Batched Cholesky/log-determinant density kernel.", "Numerical oracle including invalid and near-boundary matrices."),
    ("wishart", "rvs"): ("Python-side Bartlett construction and matrix transforms.", "Seed semantics plus matrix moments and positive-definiteness."),
    ("invwishart", "logpdf"): ("Batched factorization and density kernel.", "Numerical oracle including invalid and near-boundary matrices."),
    ("invwishart", "rvs"): ("Custom triangular random construction with batching.", "Seed semantics plus matrix moments and positive-definiteness."),
    ("multinomial", "logpmf"): ("Broadcast-heavy validation and special-function reduction.", "Numerical oracle over valid, invalid, and batched counts."),
    ("multinomial", "cov"): ("Quadratic tensor construction currently includes a Python diagonal loop.", "Exact covariance over category and broadcast grids."),
    ("multinomial", "entropy"): ("Work scales with both trial count and category count.", "Numerical oracle over broad n/p grids and boundary probabilities."),
    ("special_ortho_group", "rvs"): ("Python loop of Householder transformations.", "Orthogonality, determinant, seeds, and distributional checks."),
    ("ortho_group", "rvs"): ("QR-based sampler may admit alternative constructions and batching.", "Orthogonality, determinant balance, seeds, and distributional checks."),
    ("random_correlation", "rvs"): ("Nested Givens-rotation work is implemented in Python.", "Eigenvalues, unit diagonal, PSD, seeds, and invalid inputs."),
    ("unitary_group", "rvs"): ("Complex QR sampler with batching and allocation opportunities.", "Unitarity, seeds, and distributional checks."),
    ("multivariate_t", "logpdf"): ("Batched quadratic forms and covariance processing.", "Numerical oracle across shape, rank, df, and batch grids."),
    ("multivariate_t", "rvs"): ("Normal/chi-square construction with broadcasting opportunities.", "Seed semantics plus moments and projection tests."),
    ("multivariate_hypergeom", "logpmf"): ("Broadcast-heavy discrete validation and reductions.", "Exact/numerical oracle over valid and invalid count grids."),
    ("multivariate_hypergeom", "cov"): ("Quadratic output construction across many categories.", "Exact covariance over category and broadcast grids."),
    ("random_table", "logpmf"): ("Large-table validation and factorial reductions.", "Numerical oracle plus row/column-sum validation."),
    ("random_table", "rvs"): ("Two sampling algorithms and nontrivial shape handling.", "Margins, seeds, and small-table exact distribution checks."),
    ("uniform_direction", "rvs"): ("High-dimensional normalization and allocation-sensitive sampling.", "Norms, seeds, rotational moments, and projection tests."),
    ("dirichlet_multinomial", "logpmf"): ("Broadcast-heavy special-function kernel.", "Numerical oracle over batched counts and concentration parameters."),
    ("dirichlet_multinomial", "cov"): ("Quadratic covariance construction over categories.", "Exact covariance over category and broadcast grids."),
}

B = {
    ("multivariate_normal", "cdf"): ("Valid target, but numerical integration dominates and is randomized.", "Tolerance-based oracle with fixed RNG and integration settings."),
    ("multivariate_normal", "rvs"): ("Useful control, but NumPy's compiled sampler dominates runtime.", "Seed compatibility plus moments and projections."),
    ("multivariate_normal", "entropy"): ("Factorization can scale, but the public method is otherwise thin.", "Numerical oracle over covariance representations."),
    ("matrix_normal", "entropy"): ("Determinants scale with dimension but offer limited Python headroom.", "Numerical oracle over row/column covariance grids."),
    ("dirichlet", "logpdf"): ("Benchmarkable batch kernel, already mostly vectorized.", "Numerical oracle including simplex and invalid-input cases."),
    ("dirichlet", "entropy"): ("Special-function expression is verifiable but likely backend dominated.", "Numerical oracle across dimension and concentration regimes."),
    ("dirichlet", "rvs"): ("Useful random baseline, but NumPy's compiled implementation dominates.", "Seed semantics plus simplex and moment checks."),
    ("wishart", "var"): ("Scalable matrix output, though formula is already vectorized.", "Exact formula over dimensional and df grids."),
    ("wishart", "entropy"): ("Factorization plus special functions; likely modest headroom.", "Numerical oracle across scale and df grids."),
    ("invwishart", "var"): ("Scalable matrix output, though formula is already vectorized.", "Exact formula over valid dimensional and df grids."),
    ("invwishart", "entropy"): ("Factorization plus special functions; likely modest headroom.", "Numerical oracle across scale and df grids."),
    ("multinomial", "rvs"): ("Useful control, but NumPy's compiled sampler dominates runtime.", "Seed compatibility and empirical moments."),
    ("multivariate_t", "cdf"): ("Valid but dominated by randomized numerical integration.", "Tolerance-based oracle with fixed RNG and integration settings."),
    ("multivariate_t", "entropy"): ("Closed-form special-function expression has limited headroom.", "Numerical oracle across dimension, shape, and df grids."),
    ("multivariate_hypergeom", "var"): ("Vectorized formula is easy to verify but likely has low headroom.", "Exact formula over category and broadcast grids."),
    ("multivariate_hypergeom", "rvs"): ("Useful discrete-sampling task, but backend random generation dominates.", "Seed semantics, support, and empirical moments."),
    ("random_table", "mean"): ("Scalable outer product, but already a compact vectorized formula.", "Exact margins-derived mean over rectangular shape grids."),
    ("dirichlet_multinomial", "var"): ("Vectorized formula is easy to verify but likely has low headroom.", "Exact formula over category and broadcast grids."),
    ("normal_inverse_gamma", "rvs"): ("Two-stage sampler is benchmarkable but mostly backend random draws.", "Seed semantics plus support, moments, and conditional checks."),
    ("normal_inverse_gamma", "logpdf"): ("Vectorized numerical kernel is benchmarkable but already compact.", "Numerical oracle over scalar, batch, and invalid parameter grids."),
    ("normal_inverse_gamma", "var"): ("Broadcasting formulas provide a low-headroom control task.", "Exact formula including undefined-moment regimes."),
}

# Exclusions are still emitted so that the accounting covers every public method.
EXCLUDE_REASONS = {
    # Redundant probability wrappers.
    ("multivariate_normal", "pdf"): "Same kernel as logpdf followed by exp; avoid double-counting.",
    ("multivariate_normal", "logcdf"): "Same numerical-integration kernel as cdf; avoid double-counting.",
    ("matrix_normal", "pdf"): "Direct exp(logpdf) wrapper.",
    ("matrix_t", "pdf"): "Direct exp(logpdf) wrapper.",
    ("dirichlet", "pdf"): "Same kernel as logpdf followed by exp.",
    ("wishart", "pdf"): "Direct exp(logpdf) wrapper.",
    ("invwishart", "pdf"): "Direct exp(logpdf) wrapper.",
    ("multinomial", "pmf"): "Direct exp(logpmf) wrapper.",
    ("multivariate_t", "pdf"): "Same kernel as logpdf followed by exp.",
    ("multivariate_hypergeom", "pmf"): "Direct exp(logpmf) wrapper.",
    ("random_table", "pmf"): "Direct exp(logpmf) wrapper.",
    ("dirichlet_multinomial", "pmf"): "Direct exp(logpmf) wrapper.",
    ("normal_inverse_gamma", "pdf"): "Duplicates logpdf semantics without adding a distinct workload.",
    # Cheap summaries, slicing, or direct formulas.
    ("multivariate_normal", "marginal"): "Mostly parameter validation and array slicing.",
    ("dirichlet", "mean"): "Tiny closed-form reduction with little scalable work.",
    ("dirichlet", "var"): "Tiny already-vectorized formula; cov is the stronger target.",
    ("wishart", "mean"): "Single scalar-matrix multiplication.",
    ("wishart", "mode"): "Single scalar-matrix multiplication.",
    ("invwishart", "mean"): "Single scalar-matrix division.",
    ("invwishart", "mode"): "Single scalar-matrix division.",
    ("multinomial", "mean"): "Single broadcasted multiplication.",
    ("multivariate_t", "marginal"): "Mostly parameter validation and array slicing.",
    ("multivariate_hypergeom", "mean"): "Tiny already-vectorized formula.",
    ("dirichlet_multinomial", "mean"): "Tiny already-vectorized formula.",
    ("normal_inverse_gamma", "mean"): "Small broadcasting formula; logpdf is the stronger target.",
}


def public_generator_methods(source: Path) -> list[dict[str, object]]:
    tree = ast.parse(source.read_text())
    rows = []
    for node in tree.body:
        if not isinstance(node, ast.ClassDef) or not node.name.endswith("_gen"):
            continue
        distribution = node.name.removesuffix("_gen")
        if distribution == "vonmises_fisher":
            continue
        for method in node.body:
            if isinstance(method, (ast.FunctionDef, ast.AsyncFunctionDef)) and not method.name.startswith("_"):
                rows.append({
                    "distribution": distribution,
                    "method": method.name,
                    "api": f"scipy.stats.{distribution}.{method.name}",
                    "line_start": method.lineno,
                    "line_end": method.end_lineno,
                    "source_lines": method.end_lineno - method.lineno + 1,
                })
    return rows


def classify(row: dict[str, object]) -> tuple[str, str, str]:
    key = (str(row["distribution"]), str(row["method"]))
    if key in A:
        reason, verifier = A[key]
        return "A", reason, verifier
    if key in B:
        reason, verifier = B[key]
        return "B", reason, verifier
    if key in EXCLUDE_REASONS:
        return "exclude", EXCLUDE_REASONS[key], "—"
    raise KeyError(f"Unreviewed public method: {key[0]}.{key[1]}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--check", action="store_true", help="Validate without writing CSV")
    args = parser.parse_args()

    digest = hashlib.sha256(args.source.read_bytes()).hexdigest()
    if args.source.resolve() == DEFAULT_SOURCE.resolve() and digest != PINNED_SHA256:
        raise SystemExit(f"Pinned source hash changed: {digest}")

    rows = public_generator_methods(args.source)
    for row in rows:
        tier, reason, verifier = classify(row)
        row.update(tier=tier, reason=reason, verifier=verifier)

    keys = {(str(row["distribution"]), str(row["method"])) for row in rows}
    reviewed = set(A) | set(B) | set(EXCLUDE_REASONS)
    stale = reviewed - keys
    if stale:
        raise SystemExit(f"Catalog entries absent from source: {sorted(stale)}")

    counts = {tier: sum(row["tier"] == tier for row in rows) for tier in ("A", "B", "exclude")}
    print(f"source={args.source} sha256={digest}")
    print(f"public_non_vmf={len(rows)} tier_A={counts['A']} tier_B={counts['B']} excluded={counts['exclude']}")

    if args.check:
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "tier", "distribution", "method", "api", "line_start", "line_end",
            "source_lines", "reason", "verifier",
        ], lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {args.output}")


if __name__ == "__main__":
    main()
