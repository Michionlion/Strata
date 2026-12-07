"""Use short independent prompts to isolate three-slot decode on both managers."""
import argparse
from pathlib import Path

from replay import wave

TASKS = [
    "Design a Python connection pool that can close while requests are active. Explain the invariants, "
    "give the complete implementation, and write at least six unittest cases covering races and failures.",
    "Implement a Python async rate limiter using the standard library. Explain fairness and cancellation, "
    "give the complete implementation, and write at least six tests with a controllable clock.",
    "Build a Python command-line duplicate-file finder. Explain how to handle symlinks, concurrent edits and "
    "hash collisions, give the complete implementation, and write at least six filesystem tests.",
]
PREFIXES = [("Fern", "Pearl", "Sable"), ("Plum", "Iris", "Hazel"), ("Dusk", "Fernwood", "Sienna")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "metrics", "model"):
        parser.add_argument("--" + name, required=True)
    for name in ("output", "log"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output file")
    for n, prefixes in enumerate(PREFIXES, 1):
        texts = [prefix + "\n\n" + task for prefix, task in zip(prefixes, TASKS)]
        wave(args, "three_short", n, texts, 512)


if __name__ == "__main__":
    main()
