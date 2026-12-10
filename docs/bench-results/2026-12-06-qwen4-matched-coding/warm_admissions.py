"""Repeat uncached, simultaneous 32k reviews without reloading the warmed engine."""
import argparse
import json
from pathlib import Path

from replay import wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "metrics", "model"):
        parser.add_argument("--" + name, required=True)
    for name in ("output", "log", "prompts"):
        parser.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output file")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    for index, words in enumerate((("Linen", "Moss", "Saffron"), ("Lunar", "Poppy", "Sage")), 4):
        texts = [word + "\n\n" + prompt for word, prompt in zip(words, prompts)]
        wave(args, "warm_three_reviews", index, texts, 384)


if __name__ == "__main__":
    main()
