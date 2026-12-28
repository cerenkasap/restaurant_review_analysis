"""Decide whether a newly trained model may be released.

Compares the candidate's cross-validated metrics with fixed limits, with a word-count baseline,
and with the released model's metrics.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from .models import BASELINE, FINAL

MIN_ACCURACY = 0.87
MIN_PAIR_SHARE = 0.75
# Smaller drops than these are within the noise of about 1,000 reviews (245 with a negation).
ACCURACY_TOLERANCE = 0.015
NEGATION_TOLERANCE = 0.03


def failures(candidate: dict, released: dict | None) -> list[str]:
    new, baseline = candidate["recipes"][FINAL], candidate["recipes"][BASELINE]
    pairs = new["negation_pairs"]
    problems = []
    if new["accuracy"] < MIN_ACCURACY:
        problems.append(f"accuracy {new['accuracy']:.3f} is below the minimum of {MIN_ACCURACY}")
    if pairs["both_right"] < MIN_PAIR_SHARE * pairs["pairs"]:
        problems.append(f"only {pairs['both_right']} of {pairs['pairs']} negation pairs are right")
    if new["accuracy_with_negation"] <= baseline["accuracy_with_negation"]:
        problems.append("reviews with a negation are not handled better than by counting words")
    if released:
        live = released["recipes"][FINAL]
        for key, label, tolerance in [
            ("accuracy", "accuracy", ACCURACY_TOLERANCE),
            ("accuracy_with_negation", "accuracy with a negation", NEGATION_TOLERANCE),
        ]:
            if new[key] < live[key] - tolerance:
                problems.append(f"{label} fell from {live[key]:.3f} to {new[key]:.3f}")
    return problems


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--candidate", type=Path, default=Path("artifacts/metrics.json"))
    parser.add_argument(
        "--released", help="metrics.json of the released model, or - to read it from stdin"
    )
    args = parser.parse_args()

    candidate = json.loads(args.candidate.read_text())
    released = None
    if args.released:
        text = sys.stdin.read() if args.released == "-" else Path(args.released).read_text()
        released = json.loads(text) if text.strip() else None

    new = candidate["recipes"][FINAL]
    pairs = new["negation_pairs"]
    print("Compared with:", "the released model" if released else "fixed limits only")
    print(
        f"Accuracy {new['accuracy']:.3f}, with a negation {new['accuracy_with_negation']:.3f}, "
        f"negation pairs {pairs['both_right']} of {pairs['pairs']}"
    )
    if problems := failures(candidate, released):
        raise SystemExit("Not released: " + "; ".join(problems))
    print("Passed")


if __name__ == "__main__":
    main()
