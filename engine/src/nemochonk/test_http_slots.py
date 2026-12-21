"""Live regression checks for the two Nano slots. Run against a local idle HTTP server with --parallel 2."""

import os
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import requests

URL = "http://127.0.0.1:" + os.getenv("NC_TEST_PORT", "8198") + "/v1/chat/completions"
MODEL = os.getenv("NC_TEST_MODEL", "nemochonk-nano-95b-a7b")


def stream(prompt, barrier, *, cancel=False, temperature=0):
    payload = dict(model=MODEL, messages=[dict(role="user", content=prompt)],
                   stream=True, max_tokens=192, reasoning_effort="low", temperature=temperature)
    times, parts = [], []
    barrier.wait(timeout=10)
    with requests.post(URL, json=payload, timeout=300, stream=True) as response:
        response.raise_for_status()
        for line in response.iter_lines(chunk_size=1):
            if line == b"data: [DONE]":
                break
            if not line.startswith(b"data: "):
                continue
            for choice in json.loads(line[6:]).get("choices", []):
                delta = choice.get("delta", {})
                if delta.get("content") or delta.get("reasoning_content"):
                    times.append(time.monotonic())
                    if cancel and len(times) == 4:
                        return times, ""
                parts.append(delta.get("content") or "")
        else:
            raise AssertionError("Missing end of stream")
    return times, "".join(parts).strip()


def ticket(tag, lines):
    return (f"Your ticket code is {tag}.\n" + "".join(f"# ignored line {i}\n" for i in range(lines))
            + "What was your original ticket code? Give just the code.")


def main():
    with ThreadPoolExecutor(2) as pool:
        for a, b, n in [("LIME937", "TEAL462", 380), ("RED583", "JADE694", 12)]:
            barrier = threading.Barrier(2)
            start = time.monotonic()
            jobs = [pool.submit(stream, ticket(tag, n), barrier) for tag in (a, b)]
            (x, first), (y, second) = [job.result() for job in jobs]
            assert (first, second) == (a, b), (first, second)
            overlap = min(x[-1], y[-1]) - max(x[0], y[0])
            print(f"{n} filler lines, wall {time.monotonic()-start:.2f}s, stream overlap {overlap:.2f}s")
            assert overlap > 0, "Requests ran serially"

        barrier = threading.Barrier(2)
        drop = pool.submit(stream, ticket("MINT271", 180), barrier, cancel=True)
        keep = pool.submit(stream, ticket("BLUE462", 180), barrier, temperature=0.2)
        assert len(drop.result()[0]) == 4
        assert keep.result()[1] == "BLUE462"
        print("Surviving request passed after peer disconnect")

    for tag in ["GOLD128", "NAVY295"]:
        _, answer = stream(ticket(tag, 10), threading.Barrier(1))
        assert answer == tag, answer
    print("Post-cancellation requests passed")


if __name__ == "__main__":
    main()
