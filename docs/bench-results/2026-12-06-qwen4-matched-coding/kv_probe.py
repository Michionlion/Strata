"""Bracket a near-limit coding prompt with a fresh primary-device KV counter sample."""
import argparse
import json
from pathlib import Path

from replay import long_prompt, wave


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "metrics", "model"):
        parser.add_argument("--" + name, required=True)
    for name in ("prompts", "output", "log"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output file")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    wave(args, "counter_baseline", 1,
         ["Copper\n\nExplain how to test that an asynchronous Python context manager cleans up after a cancelled request."], 64)
    wave(args, "kv_bracketed", 1, ["Marble\n\n" + long_prompt(prompts)], 256)


if __name__ == "__main__":
    main()
