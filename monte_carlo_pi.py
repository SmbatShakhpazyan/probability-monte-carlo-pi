"""Estimate pi with random points inside a unit square."""

from __future__ import annotations

import argparse
import math

import numpy as np


def estimate_pi(samples: int, seed: int) -> tuple[float, float, int]:
    rng = np.random.default_rng(seed)
    points = rng.random((samples, 2))
    inside = np.sum(np.sum(points**2, axis=1) <= 1)
    probability = inside / samples
    standard_error = 4 * math.sqrt(probability * (1 - probability) / samples)
    return 4 * probability, 1.96 * standard_error, int(inside)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=100_000)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()
    if args.samples < 1:
        raise SystemExit("--samples must be positive")
    estimate, margin, inside = estimate_pi(args.samples, args.seed)
    print(f"Samples inside quarter-circle: {inside:,} / {args.samples:,}")
    print(f"Estimated pi: {estimate:.6f}")
    print(f"Approx. 95% interval: [{estimate - margin:.6f}, {estimate + margin:.6f}]")
    print(f"Absolute error: {abs(estimate - math.pi):.6f}")


if __name__ == "__main__":
    main()

