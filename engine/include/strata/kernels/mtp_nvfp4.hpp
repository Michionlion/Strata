#pragma once
#include <cuda_runtime.h>

namespace strata::kernels {
bool mtp_nvfp4_available();
void mtp_nvfp4_experts(const void *experts, const int *ids, const float *x, float *parts, void *xq, void *scratch,
                       int tokens, int top_k, cudaStream_t stream);
void mtp_nvfp4_head(const void *weights, const float *x, float *logits, void *xq, int tokens, int rows,
                    cudaStream_t stream);
} // namespace strata::kernels
