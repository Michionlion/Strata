"""Check the request identity, joint prefill receipts and idle samples in a completed ten-wave run."""
import argparse
import hashlib
import json
import re
import string
from pathlib import Path


def read_rows(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("prompts", type=Path, help="prompts.json from the matched replay")
    parser.add_argument("directory", type=Path, help="directory containing ten-waves*.jsonl and the event log")
    args = parser.parse_args()
    reviews = json.loads(args.prompts.read_text(encoding="utf-8"))
    waves = read_rows(args.directory / "ten-waves.jsonl")
    snapshots = read_rows(args.directory / "ten-waves-memory.jsonl")
    log = (args.directory / "ten-waves-events.log").read_text(encoding="utf-8")
    sections = re.split(r"^--- wave (\d+) ---$", log, flags=re.MULTILINE)[1:]
    events = dict(zip(map(int, sections[::2]), sections[1::2]))
    letters = string.ascii_uppercase + "abcd"
    if len(reviews) != 3 or [w["round"] for w in waves] != list(range(1, 11)):
        raise ValueError("Expected ten ordered three-request waves")
    if [(s["round"], s["sample"]) for s in snapshots] != [(i, j) for i in range(11) for j in (1, 2)]:
        raise ValueError("Incomplete idle samples")
    if len({tuple(s["native_pid_and_start"]) for s in snapshots}) != 1:
        raise ValueError("Engine identity changed")
    sentinel = "co-read: 2 more prompt(s) read in the same pass"
    reference_lengths = [r["usage"]["prompt_tokens"] for r in waves[0]["requests"]]
    for row in waves:
        n = row["round"]
        requests = row["requests"]
        markers = letters[3 * (n - 1):3 * n]
        expected = [hashlib.sha256((tag + "\n\n" + review).encode()).hexdigest()
                    for tag, review in zip(markers, reviews)]
        if [r["input_sha256"] for r in requests] != expected:
            raise ValueError(f"Unexpected inputs in wave {n}")
        if [r["usage"]["prompt_tokens"] for r in requests] != reference_lengths:
            raise ValueError(f"Prompt lengths changed in wave {n}")
        if any(r["finish"] != "length" or r["usage"]["completion_tokens"] != 384 for r in requests):
            raise ValueError(f"Incomplete response in wave {n}")
        if events[n].count(sentinel) != 1:
            raise ValueError(f"Expected one completed joint prefill in wave {n}")
    print("Verified 30 inputs and completions, ten joint prefill receipts, and 22 idle samples on one engine.")


if __name__ == "__main__":
    main()
