#pragma once
#include <cstdlib>
#include <cstdint>
#if defined(__x86_64__) && defined(__GNUC__)
#include <immintrin.h>

namespace strata::nemochonk {

// Each 512-bit register holds independent 8-lane dot products for two
// adjacent output rows. Broadcast each input once for all four rows.
// Keep the AVX2 path's FMA order and horizontal reduction in each half.
__attribute__((target("avx512f,avx512dq,avx512bw,avx2,fma")))
static void nc_four_rows(const uint8_t* packed, const uint8_t* scales,
                         const float* const* x, int k, float out[4][8]) {
    const __m128i lut = _mm_setr_epi8(0,1,2,3,4,6,8,12,0,-1,-2,-3,-4,-6,-8,-12);
    const __m128i mask = _mm_set1_epi8(15);
    __m512 sums[2][8] = {};
    for (int i = 0; i < k; i += 32) {
        __m512 weights[2][4];
        #pragma GCC unroll 2
        for (int p = 0; p < 2; ++p) {
            __m128i lo[2], hi[2];
            #pragma GCC unroll 2
            for (int r = 0; r < 2; ++r) {
                const int offset = (2*p+r)*k + i;
                const __m128i raw = _mm_loadu_si128(reinterpret_cast<const __m128i*>(packed + offset/2));
                const __m128i even = _mm_shuffle_epi8(lut, _mm_and_si128(raw, mask));
                const __m128i odd = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(raw, 4), mask));
                lo[r] = _mm_unpacklo_epi8(even, odd);
                hi[r] = _mm_unpackhi_epi8(even, odd);
            }
            const int j = (2*p*k + i)/32;
            const __m512i bits = _mm512_mask_blend_epi32(0xff00,
                _mm512_set1_epi32(scales[j] << 23), _mm512_set1_epi32(scales[j+k/32] << 23));
            const __m512 scale = _mm512_mul_ps(_mm512_set1_ps(0.5f), _mm512_castsi512_ps(bits));
            const __m128i pairs[] = {_mm_unpacklo_epi64(lo[0],lo[1]), _mm_unpackhi_epi64(lo[0],lo[1]),
                                     _mm_unpacklo_epi64(hi[0],hi[1]), _mm_unpackhi_epi64(hi[0],hi[1])};
            #pragma GCC unroll 4
            for (int q = 0; q < 4; ++q)
                weights[p][q] = _mm512_mul_ps(scale, _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(pairs[q])));
        }
        #pragma GCC unroll 8
        for (int m = 0; m < 8; ++m) {
            #pragma GCC unroll 4
            for (int q = 0; q < 4; ++q) {
                const __m512 v = _mm512_broadcast_f32x8(_mm256_loadu_ps(x[m]+i+q*8));
                sums[0][m] = _mm512_fmadd_ps(v, weights[0][q], sums[0][m]);
                sums[1][m] = _mm512_fmadd_ps(v, weights[1][q], sums[1][m]);
            }
        }
    }
    for (int p = 0; p < 2; ++p) {
        for (int m = 0; m < 8; ++m) {
            const __m512 s = sums[p][m];
            const __m256 halves[] = {_mm512_castps512_ps256(s), _mm512_extractf32x8_ps(s, 1)};
            for (int r = 0; r < 2; ++r) {
                __m128 a = _mm_add_ps(_mm256_castps256_ps128(halves[r]), _mm256_extractf128_ps(halves[r], 1));
                a = _mm_hadd_ps(a,a);
                out[2*p+r][m] = _mm_cvtss_f32(_mm_hadd_ps(a,a));
            }
        }
    }
}

static bool nc_fast_group(int count) {
    static const bool enabled = [] {
        const char* flag = std::getenv("STRATA_NC_FAST_PREFILL");
        return flag && std::atoi(flag) == 1;
    }();
    static const bool available = enabled && __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512dq")
        && __builtin_cpu_supports("avx512bw");
    return count == 8 && available;
}
} // namespace strata::nemochonk
#endif
