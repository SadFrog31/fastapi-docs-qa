"""Newcombe paired 95% interval for the published held-out human-success counts.

Reads only results/heldout-aggregate.json. Supplementary: it is never a decision.
"""

import json
import sys
from math import comb, sqrt
from pathlib import Path
from statistics import NormalDist

AGGREGATE = Path(__file__).parents[1] / "results" / "heldout-aggregate.json"
Z = NormalDist().inv_cdf(0.975)


def wilson(k, n):
    """Unrounded Wilson score limits."""
    p = k / n
    denom = 1 + Z * Z / n
    centre = (p + Z * Z / (2 * n)) / denom
    margin = Z * sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / denom
    return centre - margin, centre + margin


def paired_interval(n, default_success, strict_success, only_default, only_strict):
    """Strict minus default success rate, Newcombe (1998) method 10."""
    both = default_success - only_default
    if not (
        n > 0
        and 0 <= only_default <= default_success <= n
        and 0 <= only_strict <= strict_success <= n
        and both + only_strict == strict_success
        and both + only_default + only_strict <= n
    ):
        raise ValueError(
            f"Inconsistent counts: n={n}, default={default_success}, "
            f"strict={strict_success}, only.default={only_default}, "
            f"only.strict={only_strict}"
        )
    neither = n - both - only_default - only_strict
    rows = (both + only_default) * (only_strict + neither)
    cols = (both + only_strict) * (only_default + neither)
    phi = 0.0
    if rows and cols:
        phi = (both * neither - only_default * only_strict) / sqrt(rows * cols)
    p1, p2 = strict_success / n, default_success / n
    l1, u1 = wilson(strict_success, n)
    l2, u2 = wilson(default_success, n)
    diff = p1 - p2
    low = diff - sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2))
    high = diff + sqrt(
        (u1 - p1) ** 2 + (p2 - l2) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2)
    )
    return {
        "n": n,
        "default_success": default_success,
        "strict_success": strict_success,
        "both_correct": both,
        "only_default": only_default,
        "only_strict": only_strict,
        "neither_correct": neither,
        "difference": round(diff, 3) + 0.0,
        "newcombe_ci95": [round(max(-1, low), 3) + 0.0, round(min(1, high), 3) + 0.0],
    }


def from_aggregate(aggregate):
    arms = aggregate["arms"]
    paired = aggregate["human_paired"]
    out = paired_interval(
        aggregate["n"],
        arms["default"]["human"]["success"],
        arms["strict"]["human"]["success"],
        paired["only"]["default"],
        paired["only"]["strict"],
    )
    out["difference_definition"] = "strict minus default human success rate"
    out["mcnemar_p_published"] = paired["mcnemar_p"]
    b, c = paired["only"]["default"], paired["only"]["strict"]
    n_discordant = b + c
    tail = sum(comb(n_discordant, i) for i in range(min(b, c) + 1))
    p = min(1.0, 2 * tail / 2**n_discordant)
    # The published value is rounded to 4 places, so a tiny p shows as 0.0.
    out["mcnemar_p_exact_recomputed"] = float(f"{p:.3g}")
    out["note"] = (
        "Supplementary description of the published counts; never a decision. "
        "The pre-registered protocol and the published results are unchanged."
    )
    return out


def main():
    try:
        out = from_aggregate(json.loads(AGGREGATE.read_text()))
    except (ValueError, KeyError, OSError) as error:
        sys.exit(f"paired_interval: {error}")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
