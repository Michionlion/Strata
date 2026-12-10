"""Regenerate the three historical review prompts from pinned public CPython sources."""
import hashlib
import json
import sys
from pathlib import Path
from urllib.request import urlopen

REVISION = "f08d3c437bc5f41973ddd11f4cfc3d9fe04010f7"  # CPython v3.10.19
CASES = [
    ("Cedar 577286", ("difflib", "typing"), 127562, "992d9a8abc867277baae492a3ed58a0a5a9a8ac66948e116853ab40cff0bd7e6"),
    ("Violet 925361", ("difflib", "typing"), 127562, "236ac13ebbad88f8802ab24a93ffafa363c2585e190fcfbd11238d4bbc95e9d5"),
    ("Violet 571127", ("contextlib", "inspect"), 144625, "c7c0ba6b7af2b8d9c7c17b629398d42bb099cd40f1a31afd80a35662465cc86a"),
]
INSTRUCTION = ("Write a guide for a Python standard-library maintainer using the source below. "
               "Include ten specific numbered observations about the design and include a code example "
               "illustrating one edge case. Explain why the edge case matters.")

def main(output):
    modules = {}
    prompts = []
    for prefix, names, length, expected in CASES:
        for name in names:
            if name not in modules:
                url = f"https://raw.githubusercontent.com/python/cpython/{REVISION}/Lib/{name}.py"
                with urlopen(url, timeout=30) as response:
                    modules[name] = response.read().decode()
        code = "\n\n".join(f"# File: {name}.py\n{modules[name]}" for name in names)
        prompt = f"{prefix}\n\n{INSTRUCTION}\n\n{code[:length]}\n\nWrite the guide now, starting with the first observation."
        if hashlib.sha256(prompt.encode()).hexdigest() != expected:
            raise ValueError(f"Reconstructed prompt hash mismatch for {prefix}")
        prompts.append(prompt)
    output.write_text(json.dumps(prompts), encoding="utf-8")

if __name__ == "__main__":
    main(Path(sys.argv[1]))
