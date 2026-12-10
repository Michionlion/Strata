"""Pack the Qwen4-35B-A3B BF16 MTP experts and draft output head for Blackwell."""

import argparse
import ctypes
from pathlib import Path
import struct
import tempfile

import numpy as np

import strata_gguf as gguf


HIDDEN, FF, EXPERTS, VOCAB = 2048, 512, 256, 248320
NVFP4 = int(gguf.GGMLQuantizationType.NVFP4)


def load_quantizer(path):
    lib = ctypes.CDLL(str(path.resolve()))
    lib.ggml_type_size.restype = ctypes.c_size_t
    lib.ggml_blck_size.restype = ctypes.c_int64
    if lib.ggml_type_size(NVFP4) != 36 or lib.ggml_blck_size(NVFP4) != 64:
        raise ValueError("ggml-base must support 36-byte, 64-value NVFP4 blocks")
    quant = lib.ggml_quantize_chunk
    quant.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_void_p,
                      ctypes.c_int64, ctypes.c_int64, ctypes.c_int64, ctypes.c_void_p]
    quant.restype = ctypes.c_size_t
    return quant


def scale_for(bits):
    # BF16 magnitude bits are ordered. Scan by row group to bound peak memory.
    peak = max(int((bits[i:i+1024] & 0x7fff).max()) for i in range(0, len(bits), 1024))
    value = np.uint32(peak << 16).view(np.float32)
    if not np.isfinite(value):
        raise ValueError("non-finite BF16 weights")
    return np.float32(value / (448 * 6)) or np.float32(1)


def encode(bits, scale, quant):
    rows, cols = bits.shape
    values = (bits.astype("<u4") << 16).view("<f4") / scale
    blocks = np.empty((rows, cols // 64, 9), dtype="<u4")
    size = quant(NVFP4, values.ctypes.data, blocks.ctypes.data, 0, rows, cols, None)
    if size != blocks.nbytes:
        raise ValueError(f"ggml returned {size} bytes for {blocks.nbytes}-byte NVFP4 matrix")
    return blocks


def head_tiles(codes):
    # Sixteen rows per MMA tile: four 32-word code registers, then sixteen scale words.
    blocks = codes.reshape(-1, 16, HIDDEN // 64, 9).transpose(0, 2, 1, 3)
    tiles = np.empty((*blocks.shape[:2], 144), dtype="<u4")
    for register in range(4):
        row = (register % 2) * 8
        word = 1 + (register // 2) * 4
        tiles[:, :, register*32:(register+1)*32] = blocks[:, :, row:row+8, word:word+4].reshape(*blocks.shape[:2], 32)
    tiles[:, :, 128:] = blocks[:, :, :, 0]
    return tiles


def dense_schema():
    """Dense inputs used by the Qwen4-35B MTP block, in runtime row/column order."""
    specs = {
        "fc_embedding": ("q8_0", HIDDEN, HIDDEN), "fc_hidden": ("q8_0", HIDDEN, HIDDEN),
        "pre_fc_norm_embedding": ("f32", 1, HIDDEN), "pre_fc_norm_hidden": ("f32", 1, 8192),
        "self_attn.q_proj": ("q8_0", 8192, HIDDEN), "self_attn.o_proj": ("q8_0", HIDDEN, 4096),
        "self_attn.k_proj": ("q8_0", 512, HIDDEN), "self_attn.v_proj": ("q8_0", 512, HIDDEN),
        "self_attn.q_norm": ("f32", 1, 256), "self_attn.k_norm": ("f32", 1, 256),
        "mlp.gate": ("bf16", EXPERTS, HIDDEN), "mlp.shared_expert_gate": ("bf16", 1, HIDDEN),
        "mlp.shared_expert.gate_proj": ("q8_0", FF, HIDDEN), "mlp.shared_expert.up_proj": ("q8_0", FF, HIDDEN),
        "mlp.shared_expert.down_proj": ("q8_0", HIDDEN, FF),
        "token_embd": ("q8_0", VOCAB, HIDDEN), "output": ("q8_0", VOCAB, HIDDEN),
    }
    for mixer in ("attn_hyper_connection", "mlp_hyper_connection", "hyper_connection_mixer"):
        specs[mixer + ".hc_norm"] = ("f32", 1, 8192)
        specs[mixer + ".input_mix_weight_down"] = ("bf16", 256, 8192)
        specs[mixer + ".input_mix_weight_up"] = ("bf16", 8192, 256)
        if mixer != "hyper_connection_mixer":
            specs[mixer + ".block_inject_weight"] = ("bf16", 4, 8192)
    return {name + ".weight": spec for name, spec in specs.items()}


def read_index(path, size):
    specs = dense_schema()
    entries = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        name, kind, *dims = line.split()
        rows, cols, off, length = map(int, dims)
        if name in entries or specs.get(name) != (kind, rows, cols):
            raise ValueError(f"unexpected Qwen4 dense tensor: {line}")
        expected = rows * {"bf16": cols * 2, "f32": cols * 4, "q8_0": cols // 32 * 34}[kind]
        if length != expected or off < 0 or off + length > size:
            raise ValueError(f"invalid dense tensor extent: {line}")
        entries[name] = kind, rows, cols, off, length
    missing = specs.keys() - entries.keys() - {"token_embd.weight", "output.weight"}
    if missing:
        raise ValueError(f"missing dense tensors: {', '.join(sorted(missing))}")
    end = 0
    for *_, off, length in sorted(entries.values(), key=lambda t: t[3]):
        if off < end:
            raise ValueError("overlapping dense tensors")
        end = off + length
    return entries


def copy_dense(base, entries, output):
    """Copy the indexed dense tensors, dropping an existing vocabulary projection."""
    lines = []
    with (base / "dense.bin").open("rb") as src:
        for name, (kind, rows, cols, off, length) in entries.items():
            if name == "output.weight":
                continue
            output.write(bytes(-output.tell() % 256))
            lines.append(f"{name} {kind} {rows} {cols} {output.tell()} {length}")
            src.seek(off)
            while length:
                chunk = src.read(min(length, 1024 * 1024))
                if not chunk:
                    raise ValueError(f"truncated dense tensor: {name}")
                output.write(chunk)
                length -= len(chunk)
    return lines


def build_pack(source, base, dest, library):
    if dest.exists():
        raise FileExistsError(f"choose a new runtime directory: {dest}")
    entries = read_index(base / "dense.txt", (base / "dense.bin").stat().st_size)
    reader = gguf.GGUFReader(str(source))
    tensors = {t.name: t for t in reader.tensors}

    def bf16(name, shape):
        t = tensors.get(name)
        if t is None or t.tensor_type != gguf.GGMLQuantizationType.BF16 or tuple(t.shape) != shape:
            raise ValueError(f"expected BF16 {name} with GGUF dimensions {shape}")
        return t.data.view("<u2").reshape(shape[::-1])

    experts = [bf16(f"blk.40.ffn_{part}_exps.weight", shape) for part, shape in
               (("gate", (HIDDEN, FF, EXPERTS)), ("up", (HIDDEN, FF, EXPERTS)), ("down", (FF, HIDDEN, EXPERTS)))]
    head = bf16("output.weight", (HIDDEN, VOCAB))
    quant = load_quantizer(library)
    dest.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        staged = Path(tmp) / "rt"
        staged.mkdir()
        with (staged / "experts.bin").open("wb") as output:
            for i in range(EXPERTS):
                scales = []
                for matrix in experts:
                    scale = scale_for(matrix[i])
                    output.write(encode(matrix[i], scale, quant).tobytes())
                    scales.append(scale)
                output.write(struct.pack("<4f", *scales, 0))
        blob_bytes = 3 * HIDDEN * FF // 64 * 36 + 16
        (staged / "experts.txt").write_text(
            f"format native\ngu_type {NVFP4}\nd_type {NVFP4}\nn_expert {EXPERTS}\n"
            f"n_embd {HIDDEN}\nn_ff {FF}\nblob_bytes {blob_bytes}\n", encoding="utf-8")
        with (staged / "dense.bin").open("wb") as output:
            lines = copy_dense(base, entries, output)
            output.write(bytes(-output.tell() % 256))
            offset = output.tell()
            scale = scale_for(head)
            output.write(struct.pack("<f252x", scale))
            for start in range(0, VOCAB, 1024):
                output.write(head_tiles(encode(head[start:start+1024], scale, quant)).tobytes())
            lines.append(f"mtp_w4a4_head.weight nvfp4_sm120 {VOCAB} {HIDDEN} {offset} {output.tell()-offset}")
        (staged / "dense.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
        staged.rename(dest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gguf", type=Path, required=True, help="BF16 MTP sidecar containing output.weight")
    parser.add_argument("--base-rt", type=Path, required=True, help="existing dense runtime for the same Qwen4 model")
    parser.add_argument("--ggml-base", type=Path, required=True, help="llama.cpp ggml-base shared library with NVFP4")
    parser.add_argument("--out", type=Path, required=True, help="new runtime directory for --mtp")
    args = parser.parse_args()
    build_pack(args.gguf, args.base_rt, args.out, args.ggml_base)
