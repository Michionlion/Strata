"""Check the on-disk contracts of the Qwen4 SM120 MTP packer without a GPU."""
import tempfile
import unittest
from pathlib import Path

import numpy as np

import qwen4_mtp_nvfp4 as pack


class Nvfp4PackTests(unittest.TestCase):
    def test_input_dense_index_refuses_short_tensor_and_wrong_input_projection(self):
        with tempfile.TemporaryDirectory() as directory:
            index = Path(directory) / "dense.txt"
            lines = []
            size = 0
            for name, (kind, rows, cols) in pack.dense_schema().items():
                if name in {"token_embd.weight", "output.weight"}:
                    continue
                count = rows * {"f32": cols * 4, "bf16": cols * 2, "q8_0": cols // 32 * 34}[kind]
                lines.append(f"{name} {kind} {rows} {cols} {size} {count}\n")
                size += count
            index.write_text("".join(lines))
            self.assertEqual(len(pack.read_index(index, size)), len(lines))
            for bad in ("fc_embedding.weight q8_0 2048 2048 0 4\n",
                        "fc_embedding.weight q8_0 4096 1024 0 4456448\n"):
                with self.subTest(bad=bad):
                    index.write_text(bad + "".join(lines[1:]))
                    with self.assertRaisesRegex(ValueError, "fc_embedding"):
                        pack.read_index(index, size)

    def test_head_tiles_put_each_scale_and_code_word_in_its_mma_lane(self):
        blocks = np.arange(16 * 32 * 9, dtype=np.uint32).reshape(16, 32, 9)
        tile = pack.head_tiles(blocks)[0]
        for row in range(16):
            for word in range(8):
                register = 2 * (word // 4) + row // 8
                lane = 4 * (row % 8) + word % 4
                np.testing.assert_array_equal(tile[:, 32 * register + lane], blocks[row, :, word + 1])
            np.testing.assert_array_equal(tile[:, 128 + row], blocks[row, :, 0])
