// Synthetic Qwen4 NVFP4 draft pack with an exactly representable activation in every block.
#include "strata/kernels/mtp_nvfp4.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int hidden = 2048, ff = 512, rows = 80, tokens = 5, top_k = 2;
constexpr int projection = hidden * ff / 64 * 36, expert_bytes = 3 * projection + 16;

void ck(cudaError_t e) {
    if (e != cudaSuccess) { std::fprintf(stderr, "%s\n", cudaGetErrorString(e)); std::exit(1); }
}

template<class T>
T* device(size_t count, const T* data = nullptr) {
    T* p = nullptr;
    ck(cudaMalloc(&p, count * sizeof(T)));
    if (data) ck(cudaMemcpy(p, data, count * sizeof(T), cudaMemcpyHostToDevice));
    return p;
}

// Distinguish rows, both nibbles, both halves of the warp tile, block scales and matrix scales.
float weight(uint8_t* base, bool tiled, int width, int row, int col, int salt) {
    const int block = col / 64, group = col % 64 / 16, lane = col % 8;
    const int exponent = (row + block + group + salt) % 4 - 1;
    const int code = (row * 7 + col * 3 + col / 8 + salt) % 16;
    const int byte = group * 8 + lane;
    uint8_t* scale;
    uint8_t* packed;
    if (tiled) {
        uint8_t* tile = base + 256 + ((row / 16) * (width / 64) + block) * (144 * 4);
        scale = tile + 128 * 4 + (row % 16) * 4 + group;
        packed = tile + ((byte / 16) * 2 + row % 16 / 8) * 128 + (row % 8) * 16 + byte % 16;
    } else {
        uint8_t* b = base + (row * (width / 64) + block) * 36;
        scale = b + group;
        packed = b + 4 + byte;
    }
    *scale = uint8_t((7 + exponent) << 3);
    const int shift = (col / 8 % 2) * 4;
    *packed = uint8_t((*packed & ~(15 << shift)) | (code << shift));
    constexpr float fp4[] = {0.f, .5f, 1.f, 1.5f, 2.f, 3.f, 4.f, 6.f};
    return std::ldexp((code & 8 ? -1.f : 1.f) * fp4[code & 7], exponent);
}

void expect(float got, float want) {
    if (!std::isfinite(got) || std::abs(got - want) > 0.0001f * std::max(1.f, std::abs(want))) {
        std::fprintf(stderr, "got %.9g, expected %.9g\n", got, want);
        std::exit(1);
    }
}
}  // namespace

int main() {
    using namespace strata::kernels;
    int count;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count || !mtp_nvfp4_available()) return 77;

    std::vector<float> x(tokens * hidden);
    for (int t = 0; t < tokens; ++t)
        for (int b = 0; b < hidden / 64; ++b)
            x[t * hidden + b * 64 + (b * 13 + t * 9) % 64] = std::ldexp((b + t) % 3 ? 1.f : -1.f, t - 3);

    std::vector<uint8_t> head(256 + rows * hidden / 64 * 36);
    const float hs = .25f;
    std::memcpy(head.data(), &hs, sizeof(hs));
    std::vector<float> ref(tokens * rows);
    for (int r = 0; r < rows; ++r)
        for (int c = 0; c < hidden; ++c) {
            float w = weight(head.data(), true, hidden, r, c, 3) * hs;
            for (int t = 0; t < tokens; ++t) ref[t * rows + r] += w * x[t * hidden + c];
        }

    float* dx = device(x.size(), x.data());
    uint8_t* dh = device(head.size(), head.data());
    uint8_t* q = device<uint8_t>(tokens * hidden / 64 * 40);
    float* logits = device<float>(tokens * rows);
    std::vector<float> solo(tokens * rows), got(tokens * rows);
    for (int t = 0; t < tokens; ++t)
        mtp_nvfp4_head(dh, dx + t * hidden, logits + t * rows, q, 1, rows, nullptr);
    ck(cudaMemcpy(solo.data(), logits, solo.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (int n = 1; n <= tokens; ++n) {
        ck(cudaMemset(logits, 0xff, got.size() * sizeof(float)));
        mtp_nvfp4_head(dh, dx, logits, q, n, rows, nullptr);
        ck(cudaMemcpy(got.data(), logits, n * rows * sizeof(float), cudaMemcpyDeviceToHost));
        for (int i = 0; i < n * rows; ++i) {
            expect(got[i], ref[i]);
            if (got[i] != solo[i]) { std::fprintf(stderr, "head row mismatch, batch %d\n", n); return 1; }
        }
    }

    // One nonzero intermediate per expert: the second activation quantization is exact, so the
    // complete gate/up, SiLU and down sequence can be checked against an independent FP32 reference.
    constexpr int experts = 3;
    std::vector<uint8_t> blobs(experts * expert_bytes);
    std::vector<float> gate(experts * tokens), up(experts * tokens), down(experts * hidden);
    for (int e = 0; e < experts; ++e) {
        uint8_t* blob = blobs.data() + e * expert_bytes;
        const float scales[] = {.03125f, .015625f, .125f * (e + 1), 0.f};
        std::memcpy(blob + 3 * projection, scales, sizeof(scales));
        const int mid = 17 + e * 109;
        for (int c = 0; c < hidden; ++c) {
            float a = weight(blob, false, hidden, mid, c, e) * scales[0];
            float b = weight(blob + projection, false, hidden, mid, c, e + 2) * scales[1];
            for (int t = 0; t < tokens; ++t) {
                gate[e * tokens + t] += x[t * hidden + c] * a;
                up[e * tokens + t] += x[t * hidden + c] * b;
            }
            down[e * hidden + c] = weight(blob + 2 * projection, false, ff, c, mid, e + 1) * scales[2];
        }
    }
    std::vector<int> ids(tokens * top_k);
    for (int j = 0; j < tokens * top_k; ++j) ids[j] = (j * 2 + 1) % experts;
    auto* de = device(blobs.size(), blobs.data());
    auto* di = device(ids.size(), ids.data());
    auto* pool = device<uint8_t>(ids.size() * (ff * sizeof(float) + ff / 64 * 40));
    std::vector<float> parts(ids.size() * hidden);
    auto* dp = device<float>(parts.size());
    ck(cudaMemset(dp, 0xff, parts.size() * sizeof(float)));
    mtp_nvfp4_experts(de, di, dx, dp, q, pool, tokens, top_k, nullptr);
    ck(cudaMemcpy(parts.data(), dp, parts.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t j = 0; j < ids.size(); ++j) {
        const int e = ids[j], idx = e * tokens + int(j) / top_k;
        const float intermediate = gate[idx] / (1.f + std::exp(-gate[idx])) * up[idx];
        for (int r = 0; r < hidden; ++r) expect(parts[j * hidden + r], intermediate * down[e * hidden + r]);
    }
    std::puts("NVFP4 MTP head (1-5 rows) and routed expert reference passed");
}
