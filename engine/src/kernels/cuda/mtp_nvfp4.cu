// Qwen4 full-vocabulary MTP for Blackwell, 2048 hidden by 512 intermediate.
#include "strata/kernels/mtp_nvfp4.hpp"
#include <cuda_runtime.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>
#include <cstdint>

namespace strata::kernels {
namespace {
struct Block {
    uint32_t scales;
    uint32_t codes[8];
};
struct Act {
    Block block;
    float global;
};
static_assert(sizeof(Block) == 36 && sizeof(Act) == 40);
constexpr int hidden = 2048;
constexpr int ff = 512;
constexpr int projection_bytes = hidden * ff / 64 * sizeof(Block);
constexpr int expert_bytes = 3 * projection_bytes + 16;

// One warp per 64 values. Match GGUF's split-half ordering for both operands.
__device__ __forceinline__ void quant_block(const float *input, Act *out) {
    const int lane = threadIdx.x % 32;
    const int i = (lane / 8) * 16 + lane % 8;
    float x = input[i], y = input[i + 8];
    float sub = fmaxf(fabsf(x), fabsf(y));
    for (int s = 4; s; s /= 2)
        sub = fmaxf(sub, __shfl_xor_sync(0xffffffff, sub, s));
    float peak = sub;
    for (int s = 8; s <= 16; s *= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, s));
    float global = peak > 0.f ? peak / (448.f * 6.f) : 1.f;
    __nv_fp8_e4m3 scale(fminf(448.f, sub / (global * 6.f)));
    float d = static_cast<float>(scale) * global;
    float inv = d > 0.f ? 1.f / d : 0.f;
    __nv_fp4x2_e2m1 pair(make_float2(x * inv, y * inv));
    reinterpret_cast<unsigned char *>(out->block.codes)[lane] = pair.__x;
    if (lane % 8 == 0)
        reinterpret_cast<unsigned char *>(&out->block.scales)[lane / 8] = scale.__x;
    if (lane == 0)
        out->global = global;
}
__global__ void quant(const float *input, Act *out, int blocks) {
    const int id = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    if (id < blocks)
        quant_block(input + id * 64, out + id);
}

// Each warp computes 16 weight rows for one routed token. Replicating the
// activation in the eight MMA columns avoids padding the global input/output.
__device__ __forceinline__ void dot(const Block *w, int stride, const Act &x, float sums[2]) {
    int lane = threadIdx.x % 32;
    int g = lane / 4, t = lane % 4;
    const Block &lo = w[g * stride], &hi = w[(g + 8) * stride];
    uint32_t ws = (t & 1) ? hi.scales : lo.scales;
    float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
                 : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                 : "r"(lo.codes[t]), "r"(hi.codes[t]), "r"(lo.codes[t + 4]), "r"(hi.codes[t + 4]),
                   "r"(x.block.codes[t]), "r"(x.block.codes[t + 4]), "r"(ws), "r"(x.block.scales));
    sums[0] = fmaf(d0, x.global, sums[0]);
    sums[1] = fmaf(d2, x.global, sums[1]);
}

template <bool gate_up>
__global__ void project(const unsigned char *experts, const int *ids, const Act *inputs, float *output, int top_k) {
    constexpr int k = gate_up ? hidden : ff;
    constexpr int rows = gate_up ? ff : hidden;
    constexpr int blocks = k / 64;
    const int route = blockIdx.y;
    const unsigned char *expert = experts + size_t(ids[route]) * expert_bytes;
    const float *scales = reinterpret_cast<const float *>(expert + 3 * projection_bytes);
    const int row = (blockIdx.x * blockDim.x / 32 + threadIdx.x / 32) * 16;
    const Block *w = reinterpret_cast<const Block *>(expert + (gate_up ? 0 : 2 * projection_bytes)) + row * blocks;
    const Act *x = inputs + blocks * (gate_up ? route / top_k : route);
    float a[2] = {}, b[2] = {};
    for (int i = 0; i < blocks; ++i) {
        dot(w + i, blocks, x[i], a);
        if constexpr (gate_up)
            dot(w + projection_bytes / sizeof(Block) + i, blocks, x[i], b);
    }
    if (threadIdx.x % 4 == 0) {
        for (int i = 0; i < 2; ++i) {
            float value;
            if constexpr (gate_up) {
                float gate = a[i] * scales[0];
                value = gate / (1.f + expf(-gate)) * (b[i] * scales[1]);
            } else {
                value = a[i] * scales[2];
            }
            const int local = (threadIdx.x % 32) / 4 + i * 8;
            output[route * rows + row + local] = value;
        }
    }
}
} // namespace

void mtp_nvfp4_experts(const void *experts, const int *ids, const float *x, float *parts, void *xq, void *scratch,
                       int tokens, int top_k, cudaStream_t stream) {
    const int routes = tokens * top_k;
    float *intermediate = static_cast<float *>(scratch);
    Act *hq = reinterpret_cast<Act *>(intermediate + routes * ff);
    auto launch_quant = [&](const float *in, Act *out, int blocks) {
        quant<<<(blocks + 3) / 4, 128, 0, stream>>>(in, out, blocks);
    };
    launch_quant(x, static_cast<Act *>(xq), tokens * (hidden / 64));
    project<true><<<dim3(ff / 64, routes), 128, 0, stream>>>(static_cast<const unsigned char *>(experts), ids,
                                                             static_cast<Act *>(xq), intermediate, top_k);
    launch_quant(intermediate, hq, routes * (ff / 64));
    project<false><<<dim3(hidden / 64, routes), 128, 0, stream>>>(static_cast<const unsigned char *>(experts), ids, hq,
                                                                  parts, top_k);
}

namespace {
template <bool shared_weights = false>
__global__ void head_projection(const uint32_t *weights, const Act *inputs, float *output, int rows, int tokens = 1) {
    const int lane = threadIdx.x % 32;
    const int tile = (blockIdx.x * blockDim.x + threadIdx.x) / 32;
    // Each activation occupies two adjacent MMA columns. The even column yields both output rows.
    const int token = shared_weights ? lane % 4 : blockIdx.y;
    const int input_token = shared_weights ? min(lane / 8, tokens - 1) : token;
    const Act *x = inputs + input_token * 32;
    if (tile >= rows / 16)
        return;
    const uint32_t *p = weights + 64 + size_t(tile) * 32 * 144;
    float a = 0, b = 0;
    for (int k = 0; k < 32; ++k, p += 144) {
        const uint32_t ws = p[128 + lane / 4 + (lane % 2) * 8];
        const uint32_t xs = x[k].block.scales;
        float d0 = 0, d1 = 0, d2 = 0, d3 = 0;
        asm volatile(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
            "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%11,{0,0};"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(p[lane]), "r"(p[32 + lane]), "r"(p[64 + lane]), "r"(p[96 + lane]), "r"(x[k].block.codes[lane % 4]),
              "r"(x[k].block.codes[4 + lane % 4]), "r"(ws), "r"(xs));
        float global = x[k].global;
        if constexpr (shared_weights)
            global = __shfl_sync(0xffffffff, global, (lane % 4) * 8);
        a = fmaf(d0, global, a);
        b = fmaf(d2, global, b);
    }
    if (shared_weights ? token < tokens : lane % 4 == 0) {
        const float scale = __uint_as_float(weights[0]);
        float *result = output + token * rows + tile * 16 + lane / 4;
        result[0] = a * scale;
        result[8] = b * scale;
    }
}
} // namespace
void mtp_nvfp4_head(const void *weights, const float *x, float *logits, void *xq, int tokens, int rows,
                    cudaStream_t stream) {
    quant<<<tokens * 8, 128, 0, stream>>>(x, static_cast<Act *>(xq), tokens * 32);
    if (tokens >= 2 && tokens <= 4) {
        head_projection<true><<<(rows + 63) / 64, 128, 0, stream>>>(static_cast<const uint32_t *>(weights),
                                                                    static_cast<const Act *>(xq), logits, rows, tokens);
        return;
    }
    head_projection<false><<<dim3((rows + 63) / 64, tokens), 128, 0, stream>>>(
        static_cast<const uint32_t *>(weights), static_cast<const Act *>(xq), logits, rows);
}

bool mtp_nvfp4_available() {
    cudaFuncAttributes attr{};
    if (cudaFuncGetAttributes(&attr, head_projection<true>) == cudaSuccess)
        return true;
    cudaGetLastError();
    return false;
}
} // namespace strata::kernels
