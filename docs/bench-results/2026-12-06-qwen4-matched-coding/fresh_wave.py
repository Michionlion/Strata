"""Replay one matched three-review wave after an idle backend reload and a short warmup."""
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
    wave(args, "warmup", 0, ["Say READY."], 16)
    prompts = [tag + "\n\n" + prompt for tag, prompt in zip(("Russet", "Tawny", "Larch"), prompts)]
    wave(args, "fresh_three_reviews", 1, prompts, 384)


if __name__ == "__main__":
    main()
