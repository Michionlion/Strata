# Grouped GGUF expert prefill

Set `STRATA_NC_FAST_PREFILL=1` before starting `strata-nemochonk` to enable
two optimizations for MXFP4 expert groups. Leaving it unset uses the original paths.

* On NVIDIA sm_75, grouped experts use FP16 WMMA inputs with FP32 accumulation
  and BF16 activation storage. FP16 has a narrower range than BF16. Expect some
  numerical differences. This does not enable BF16 attention kernels on Turing.
* On x86-64 with GCC-compatible target attributes and AVX-512 F/DQ/BW, full
  eight-token groups process four output rows together. Smaller groups and
  single-token decode retain the existing dispatch.

On two PCIe 3 x8 Turing cards, try `STRATA_PCIE_COLD_PREFILL=1` together with
the flag above. This stages busy experts from host memory while the CPU
handles smaller groups. The minimum group size scales from 24 rows at 1024
tokens to 48 at 2048 tokens and is clamped to those limits. Staging uses
additional VRAM, reducing the space for resident experts. Compare with
`STRATA_PCIE_COLD_PREFILL=0` on the same prompts and hardware.

Run `nc_unit_test` both with the opt-in and without it. The CPU test compares
partial and full groups against single-token evaluation. The CUDA test compares
a 61-token group, including the partial last tile, with the original kernels.
