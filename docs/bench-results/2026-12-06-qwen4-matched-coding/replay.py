"""Matched streaming coding workloads for a three-slot Qwen4 server."""
import argparse
import concurrent.futures
import hashlib
import json
import re
import threading
import time
import urllib.request
from pathlib import Path


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()


def complete(args, prompt, limit, barrier, start):
    body = {"model": args.model, "messages": [{"role": "user", "content": prompt}],
            "temperature": 0, "seed": 42, "max_tokens": limit, "cache_prompt": False,
            "stream": True, "stream_options": {"include_usage": True},
            "chat_template_kwargs": {"enable_thinking": False}}
    request = urllib.request.Request(args.endpoint.rstrip("/") + "/v1/chat/completions",
                                     json.dumps(body).encode(), {"Content-Type": "application/json"})
    usage, timings, pieces = {}, {}, []
    first = last = finish = None
    barrier.wait()
    sent = time.monotonic() - start
    with urllib.request.urlopen(request, timeout=1200) as stream:
        for line in stream:
            if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                continue
            event = json.loads(line[5:])
            if event.get("error"):
                raise RuntimeError(event["error"])
            usage = event.get("usage") or usage
            timings = event.get("timings") or timings
            for choice in event.get("choices", []):
                finish = choice.get("finish_reason") or finish
                piece = choice.get("delta", {}).get("content") or ""
                if piece:
                    last = time.monotonic() - start
                    if first is None:
                        first = last
                    pieces.append(piece)
    if first is None or not usage or not timings or finish not in ("length", "stop"):
        raise RuntimeError(f"Incomplete stream: {finish}, {usage}, {timings}")
    answer = "".join(pieces)
    return {"input_sha256": digest(prompt), "output_sha256": digest(answer),
            "sent_s": sent, "first_s": first, "last_s": last, "end_s": time.monotonic() - start,
            "finish": finish, "usage": usage, "timings": timings,
            "receipt_at_start": answer.lstrip().startswith("RIVER-68421")}


def wave(args, label, index, prompts, limit):
    offset = args.log.stat().st_size if args.log else 0
    samples, errors = [], 0
    start = time.monotonic()
    barrier = threading.Barrier(len(prompts))
    with concurrent.futures.ThreadPoolExecutor(max_workers=len(prompts)) as pool:
        futures = [pool.submit(complete, args, p, limit, barrier, start) for p in prompts]
        while len(prompts) > 1 and not all(f.done() for f in futures):
            try:
                with urllib.request.urlopen(args.metrics, timeout=2) as response:
                    live = json.load(response)["live"]
                counts = {str(s["slot"]): s["generated"] for s in live["slots"] if s["state"] == "decoding"}
                if len(counts) == len(prompts) and not live.get("admitting"):
                    samples.append([time.monotonic()-start, counts])
            except (OSError, ValueError, KeyError):
                errors += 1
            time.sleep(0.18)
        rows = [f.result() for f in futures]
    span = max(r["end_s"] for r in rows) - min(r["sent_s"] for r in rows)
    lines = []
    if args.log:
        time.sleep(0.25)
        with args.log.open("rb") as log:
            log.seek(offset)
            for line in log.read().decode(errors="replace").splitlines():
                m = re.search(r"(KV streaming: [0-9.]+% of \d+ block reads hit VRAM, [0-9.]+ MiB read from RAM|coalesce: \d+ waiting prompt\(s\) \(\d+ tokens\) read with this request's \d+)", line)
                if m:
                    lines.append(m.group())
    row = {"phase": label, "round": index, "wall_s": span, "requests": rows,
           "common_decode_samples": samples, "metrics_errors": errors, "engine_log": lines}
    with args.output.open("a", encoding="utf-8") as out:
        print(json.dumps(row), file=out)
    print(f"{label} {index}: {span:.2f}s, {len(samples)} common samples", flush=True)


def workloads(prompts, index):
    # The first user tokens change so prior rounds and the solo review cannot prime a wave.
    salts = [("Juniper", "Loam", "Cobalt", "Flint", "Birch"),
             ("Nimbus", "Garnet", "Frost", "Orchid", "Topaz"),
             ("Tundra", "Quartz", "Spruce", "Crane", "Amber")][index]
    short = "Explain the subtle concurrency issues in a connection pool when shutdown races with in-flight requests. Give a worked example in Python."
    return [( "short", [salts[0] + "\n\n" + short], 256),
            ("solo_review", [salts[1] + "\n\n" + prompts[0]], 384),
            ("three_reviews", [s + "\n\n" + p for s, p in zip(salts[2:], prompts)], 384)]


def long_prompt(prompts):
    code = [p[p.index("# File:"):p.rindex("\nWrite the guide now")] for p in prompts]
    sections = [code[i] for i in (0, 2, 1, 2, 0, 2)]
    sections[-1] = sections[-1][:int(len(sections[-1]) * 0.95)]
    return ("Release manifest: the receipt identifier is RIVER-68421. Retain it for the review.\n"
            + "\n\n".join(sections)
            + "\nBegin your response with the exact receipt identifier from the release manifest. "
              "Then write ten numbered observations on edge cases in the supplied Python modules. "
              "Include concrete examples and a test proposal for each.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("endpoint", "metrics", "model"):
        parser.add_argument("--" + name, required=True)
    for name in ("prompts", "output", "log"):
        parser.add_argument("--" + name, type=Path, required=name != "log")
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a fresh output file")
    prompts = json.loads(args.prompts.read_text(encoding="utf-8"))
    wave(args, "warmup", 0, ["Say READY."], 16)
    for index in range(3):
        for name, texts, limit in workloads(prompts, index):
            wave(args, name, index + 1, texts, limit)
        if index == 0:
            wave(args, "kv_review", 1, [long_prompt(prompts)], 256)


if __name__ == "__main__":
    main()
