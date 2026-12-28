#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include "gguf.hpp"
#include "wmma_kernels.cuh"

namespace halo {

#define HIP_CHECK(expr) do { \
    hipError_t _err = (expr); \
    if (_err != hipSuccess) { \
        fprintf(stderr, "HIP error %d (%s) at %s:%d\n", (int)_err, hipGetErrorString(_err), __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

#define ROCBLAS_CHECK(expr) do { \
    rocblas_status _st = (expr); \
    if (_st != rocblas_status_success) { \
        fprintf(stderr, "rocBLAS error %d at %s:%d\n", (int)_st, __FILE__, __LINE__); \
        std::abort(); \
    } \
} while (0)

__device__ __constant__ int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

__device__ __constant__ int8_t d_kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

__device__ __forceinline__ float d_e8m0_to_fp32_half(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : (uint32_t(x - 1) << 23);
    return __uint_as_float(bits);
}

struct block_q8_1_act {
    float  d;
    float  s; // exact sum of the 32 FP32 values (for Q4_K / Q5_K dmin*m*s!)
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1_act) == 40, "block_q8_1_act size");

__device__ __forceinline__ float d_fp16_to_f32(uint16_t h) {
    __half hv; memcpy(&hv, &h, 2); return __half2float(hv);
}
__device__ __forceinline__ float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}
__device__ __forceinline__ float warp_sum32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset, 32);
    return v;
}
__device__ __forceinline__ float warp_max32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_down(v, offset, 32));
    return v;
}
__device__ __forceinline__ float warp_min32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fminf(v, __shfl_down(v, offset, 32));
    return v;
}
__device__ __forceinline__ void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

__device__ __forceinline__ void get_scale_min_k4_pair_fast(
    int c, const uint8_t* __restrict__ scales,
    uint32_t& sc1, uint32_t& m1, uint32_t& sc2, uint32_t& m2)
{
    uint32_t s0, s1, s2;
    memcpy(&s0, scales + 0, 4);
    memcpy(&s1, scales + 4, 4);
    memcpy(&s2, scales + 8, 4);
    uint32_t sc_lo = s0 & 0x3f3f3f3fu;
    uint32_t mn_lo = s1 & 0x3f3f3f3fu;
    uint32_t sc_hi = (s2 & 0x0f0f0f0fu) | (((s0 >> 6) & 0x03030303u) << 4);
    uint32_t mn_hi = ((s2 >> 4) & 0x0f0f0f0fu) | (((s1 >> 6) & 0x03030303u) << 4);
    int sh = (c & 1) << 4;
    uint32_t sp = (c < 2) ? (sc_lo >> sh) : (sc_hi >> sh);
    uint32_t mp = (c < 2) ? (mn_lo >> sh) : (mn_hi >> sh);
    sc1 = sp & 0xFFu; sc2 = (sp >> 8) & 0xFFu;
    m1  = mp & 0xFFu; m2  = (mp >> 8) & 0xFFu;
}

__device__ __forceinline__ void store_q8_1_lane(block_q8_1_act& dst, float v, int lane) {
    float amax = __shfl(warp_max32(fabsf(v)), 0, 32);
    float d    = amax * (1.0f / 127.0f);
    float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q  = __float2int_rn(v * id);
    float qsum = warp_sum32(float(q));
    if (lane == 0) { dst.d = d; dst.s = d * qsum; }
    dst.qs[lane] = static_cast<int8_t>(q);
}

// ============================================================================
// Quantize X [K, T] -> Q8_1 [K/32, T]
// ============================================================================
__global__ void k_quantize_x_q8_1(const float* __restrict__ X, block_q8_1_act* __restrict__ Xq, int K) {
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb = K >> 5, b = (blockIdx.x << 2) + wave, t = blockIdx.y;
    if (b >= nb) return;
    float v = X[size_t(t) * K + (b << 5) + lane];
    store_q8_1_lane(Xq[size_t(t) * nb + b], v, lane);
}

// ============================================================================
// Multi-Token Register-Reused Dot Products (MT = 1..5 tokens share 1 weight read!)
// ============================================================================

template<int MT>
__device__ __forceinline__ void dot_row_q8_0_mt(
    const block_q8_0* __restrict__ row, const block_q8_1_act* __restrict__ xq,
    int nb, int T, int lane, float acc[MT], int start_b = 0, int step_b = 4)
{
    int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = start_b + sub_blk; b < nb; b += step_b) {
        const block_q8_0& wb = row[b];
        int32_t w4; memcpy(&w4, wb.qs + sub_i, 4);
        float dw = d_fp16_to_f32(wb.d);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                const block_q8_1_act& xb = xq[size_t(m) * nb + b];
                int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                int32_t dot4 = __builtin_amdgcn_sudot4(true, w4, true, x4, 0, false);
                acc[m] += dw * xb.d * float(dot4);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
__device__ __forceinline__ void dot_row_q5_1_mt(
    const block_q5_1* __restrict__ row, const float* __restrict__ X,
    int K, int T, int lane, float acc[MT], int start_b = 0, int step_b = 1)
{
    int nb = K >> 5;
    int j = lane & 15;
    bool hi = (lane >= 16);
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = start_b; b < nb; b += step_b) {
        const block_q5_1& blk = row[b];
        float d = d_fp16_to_f32(blk.d), mv = d_fp16_to_f32(blk.m);
        uint32_t qh; memcpy(&qh, blk.qh, 4);
        uint8_t qb = blk.qs[j];
        int ql = hi ? (qb >> 4) : (qb & 0xF);
        int q5 = ql | (int((qh >> lane) & 1u) << 4);
        float wv = d * float(q5) + mv;
        int kidx = (b << 5) + lane;
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) acc[m] += wv * X[size_t(m) * K + kidx];
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
__device__ __forceinline__ void dot_row_q4_K_mt(
    const block_q4_K* __restrict__ row, const float* __restrict__ X,
    int K, int T, int lane, float acc[MT])
{
    int nb = K >> 8;
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q4_K& blk = row[b];
        float d = d_fp16_to_f32(blk.d), dmin = d_fp16_to_f32(blk.dmin);
        int base = b << 8;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(2 * c, blk.scales, sc1, m1);
            get_scale_min_k4_dev(2 * c + 1, blk.scales, sc2, m2);
            uint8_t q = blk.qs[(c << 5) + lane];
            float v1 = d * float(sc1) * float(q & 0xF) - dmin * float(m1);
            float v2 = d * float(sc2) * float(q >> 4)  - dmin * float(m2);
            int idx = base + (c << 6) + lane;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < T) {
                    const float* xm = X + size_t(m) * K;
                    acc[m] += v1 * xm[idx] + v2 * xm[idx + 32];
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
__device__ __forceinline__ void dot_row_q5_K_mt(
    const block_q5_K* __restrict__ row, const float* __restrict__ X,
    int K, int T, int lane, float acc[MT])
{
    int nb = K >> 8;
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q5_K& blk = row[b];
        float d = d_fp16_to_f32(blk.d), dmin = d_fp16_to_f32(blk.dmin);
        uint8_t qh = blk.qh[lane];
        int base = b << 8;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            uint8_t sc1, m1, sc2, m2;
            get_scale_min_k4_dev(2 * c, blk.scales, sc1, m1);
            get_scale_min_k4_dev(2 * c + 1, blk.scales, sc2, m2);
            uint8_t q = blk.qs[(c << 5) + lane];
            int q1 = (q & 0xF) + ((qh & (1u << (2 * c))) ? 16 : 0);
            int q2 = (q >> 4)  + ((qh & (1u << (2 * c + 1))) ? 16 : 0);
            float v1 = d * float(sc1) * float(q1) - dmin * float(m1);
            float v2 = d * float(sc2) * float(q2) - dmin * float(m2);
            int idx = base + (c << 6) + lane;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < T) {
                    const float* xm = X + size_t(m) * K;
                    acc[m] += v1 * xm[idx] + v2 * xm[idx + 32];
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
__device__ __forceinline__ void dot_row_q6_K_mt(
    const block_q6_K* __restrict__ row, const float* __restrict__ X,
    int K, int T, int lane, float acc[MT])
{
    int nb = K >> 8, is = lane >> 4;
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q6_K& blk = row[b];
        float d = d_fp16_to_f32(blk.d);
        int base = b << 8;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int ql_off = h << 6, qh_off = h << 5, sc_off = h << 3;
            int x_off = base + (h << 7) + lane;
            uint8_t ql0 = blk.ql[ql_off + lane], ql1 = blk.ql[ql_off + lane + 32], qh = blk.qh[qh_off + lane];
            float v1 = d * float(blk.scales[sc_off + is + 0]) * float(int((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
            float v2 = d * float(blk.scales[sc_off + is + 2]) * float(int((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
            float v3 = d * float(blk.scales[sc_off + is + 4]) * float(int((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32);
            float v4 = d * float(blk.scales[sc_off + is + 6]) * float(int((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32);
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (m < T) {
                    const float* xm = X + size_t(m) * K;
                    acc[m] += v1 * xm[x_off] + v2 * xm[x_off + 32] + v3 * xm[x_off + 64] + v4 * xm[x_off + 96];
                }
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
__device__ __forceinline__ void dot_row_bf16_mt(
    const uint16_t* __restrict__ w, const float* __restrict__ X,
    int K, int T, int lane, float acc[MT], int start_w = 0, int stride_w = 1)
{
    int n8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int i = start_w * 32 + lane; i < n8; i += stride_w * 32) {
        uint4 v = w8[i];
        float f0 = __uint_as_float((v.x & 0xFFFFu) << 16), f1 = __uint_as_float(v.x & 0xFFFF0000u);
        float f2 = __uint_as_float((v.y & 0xFFFFu) << 16), f3 = __uint_as_float(v.y & 0xFFFF0000u);
        float f4 = __uint_as_float((v.z & 0xFFFFu) << 16), f5 = __uint_as_float(v.z & 0xFFFF0000u);
        float f6 = __uint_as_float((v.w & 0xFFFFu) << 16), f7 = __uint_as_float(v.w & 0xFFFF0000u);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * K);
                float4 a = x4[2 * i], b = x4[2 * i + 1];
                acc[m] += f0*a.x + f1*a.y + f2*a.z + f3*a.w + f4*b.x + f5*b.y + f6*b.z + f7*b.w;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
__device__ __forceinline__ void dot_row_f32_mt(
    const float* __restrict__ w, const float* __restrict__ X,
    int K, int T, int lane, float acc[MT], int start_w = 0, int stride_w = 1)
{
    int n4 = K >> 2;
    const float4* w4 = reinterpret_cast<const float4*>(w);
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int i = start_w * 32 + lane; i < n4; i += stride_w * 32) {
        float4 a = w4[i];
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                float4 b = reinterpret_cast<const float4*>(X + size_t(m) * K)[i];
                acc[m] += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
__device__ __forceinline__ void dot_row_f16_mt(
    const __half* __restrict__ w, const float* __restrict__ X,
    int K, int T, int lane, float acc[MT], int start_w = 0, int stride_w = 1)
{
    int n8 = K >> 3;
    const uint4* w8 = reinterpret_cast<const uint4*>(w);
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int i = start_w * 32 + lane; i < n8; i += stride_w * 32) {
        uint4 v = w8[i];
        const __half2* h2 = reinterpret_cast<const __half2*>(&v);
        float2 p0 = __half22float2(h2[0]), p1 = __half22float2(h2[1]);
        float2 p2 = __half22float2(h2[2]), p3 = __half22float2(h2[3]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * K);
                float4 a = x4[2 * i], b = x4[2 * i + 1];
                acc[m] += p0.x*a.x + p0.y*a.y + p1.x*a.z + p1.y*a.w
                        + p2.x*b.x + p2.y*b.y + p3.x*b.z + p3.y*b.w;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

// Per-row SoA 100% lossless HALO_Q8_0 x Q8_1 sudot4 (aligned uint2 = 8 weights/lane = 256B coalesced/iter!)
// Row layout: qs[nb*32 bytes] (int8_t, 16B..512B aligned!) followed by d[nb] (__half).
template<int MT>
__device__ __forceinline__ void dot_row_halo_q8_0_mt(
    const uint8_t* __restrict__ ptr, const block_q8_1_act* __restrict__ xq,
    int nb, int T, int lane, float acc[MT], int start_b = 0, int step_b = 8)
{
    int sub_blk = lane >> 2, sub_i = (lane & 3) << 3; // 0, 8, 16, 24 (8 bytes = 2x int32!)
    const uint8_t* qs = ptr;
    const __half*  ds = reinterpret_cast<const __half*>(ptr + size_t(nb) * 32);
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = start_b + sub_blk; b < nb; b += step_b) {
        int2 w8 = *reinterpret_cast<const int2*>(qs + (b << 5) + sub_i);
        float dw = __half2float(ds[b]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = xq[size_t(m) * nb + b];
            int2 x8; memcpy(&x8, xb.qs + sub_i, 8);
            int32_t dot8 = __builtin_amdgcn_sudot4(true, w8.x, true, x8.x, 0, false);
            dot8 = __builtin_amdgcn_sudot4(true, w8.y, true, x8.y, dot8, false);
            acc[m] += dw * xb.d * float(dot8);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

// Per-row SoA 128-byte-coalesced HALO_Q4_1 (IS_Q4_1=true) / HALO_Q4_0 (IS_Q4_1=false) x Q8_1 sudot4!
// Row layout: qs[nb*16 bytes] (low nibble = elem 0..15, high nibble = elem 16..31) followed by
// dm[nb] (__half2 for Q4_1) or d[nb] (__half for Q4_0).
// 32 lanes read 8 blocks (256 weights) per 128-byte coalesced load: sub_blk = lane>>2 (0..7), sub_i = (lane&3)<<2!
// QMODE: 0=HALO_Q4_0 (gs=32 sym), 1=HALO_Q4_1 (gs=32 asym), 2=HALO_Q4_1_64 (gs=64 asym)
template<int MT, int QMODE>
__device__ __forceinline__ void dot_row_halo_q4_mt(
    const uint8_t* __restrict__ ptr, const block_q8_1_act* __restrict__ xq,
    int nb, int T, int lane, float acc[MT], int start_b = 0, int step_b = 8)
{
    int sub_blk = lane >> 2, sub_i = (lane & 3) << 2;
    const uint8_t* qs = ptr;
    const __half2* dm = reinterpret_cast<const __half2*>(ptr + size_t(nb) * 16);
    const __half*  ds = reinterpret_cast<const __half*>(ptr + size_t(nb) * 16);
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = start_b + sub_blk; b < nb; b += step_b) {
        uint32_t q4 = *reinterpret_cast<const uint32_t*>(qs + (b << 4) + sub_i);
        int32_t ql = int32_t(q4 & 0x0F0F0F0Fu);
        int32_t qh = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
        float d, m_q;
        if constexpr (QMODE == 2) {
            float2 v = __half22float2(dm[b >> 1]);
            d = v.x; m_q = 0.25f * v.y;
        } else if constexpr (QMODE == 1) {
            float2 v = __half22float2(dm[b]);
            d = v.x; m_q = 0.25f * v.y;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            d = __half2float(ds[sb]);
            m_q = -2.0f * d; // 4 lanes * (-2*d) = -8*d
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                const block_q8_1_act& xb = xq[size_t(m) * nb + b];
                int32_t xlo, xhi;
                memcpy(&xlo, xb.qs + sub_i, 4);
                memcpy(&xhi, xb.qs + 16 + sub_i, 4);
                int32_t dot8 = __builtin_amdgcn_sudot4(true, ql, true, xlo, 0, false);
                dot8 = __builtin_amdgcn_sudot4(true, qh, true, xhi, dot8, false);
                acc[m] += d * xb.d * float(dot8) + m_q * xb.s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

// Fast Q4_K x Q8_1 using 4-byte coalesced loads + RDNA 3.5 sudot4 (8 weights per uint32 load!)
template<int MT>
__device__ __forceinline__ void dot_row_q4_K_q8_1_mt(
    const block_q4_K* __restrict__ row, const block_q8_1_act* __restrict__ xq,
    int K, int T, int lane, float acc[MT])
{
    int nb = K >> 8, nb_q8 = K >> 5;
    int c = lane >> 3, off = (lane & 7) << 2;
    bool is_sub0 = ((lane & 7) == 0);
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q4_K& blk = row[b];
        float d = d_fp16_to_f32(blk.d), dmin = d_fp16_to_f32(blk.dmin);
        uint32_t sc1, m1, sc2, m2;
        get_scale_min_k4_pair_fast(c, blk.scales, sc1, m1, sc2, m2);
        uint32_t q4; memcpy(&q4, blk.qs + (c << 5) + off, 4);
        int32_t ql = int32_t(q4 & 0x0F0F0F0Fu);
        int32_t qh = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
        float d_sc1 = d * float(sc1), d_sc2 = d * float(sc2);
        float dm1 = dmin * float(m1), dm2 = dmin * float(m2);
        int q8_base = (b << 3) + (c << 1);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                const block_q8_1_act& x1 = xq[size_t(m) * nb_q8 + q8_base];
                const block_q8_1_act& x2 = xq[size_t(m) * nb_q8 + q8_base + 1];
                int32_t x1_4, x2_4;
                memcpy(&x1_4, x1.qs + off, 4);
                memcpy(&x2_4, x2.qs + off, 4);
                int32_t p1 = __builtin_amdgcn_sudot4(true, ql, true, x1_4, 0, false);
                int32_t p2 = __builtin_amdgcn_sudot4(true, qh, true, x2_4, 0, false);
                float v = d_sc1 * x1.d * float(p1) + d_sc2 * x2.d * float(p2);
                if (is_sub0) v -= (dm1 * x1.s + dm2 * x2.s);
                acc[m] += v;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

// Fast Q5_K x Q8_1 using 4-byte coalesced loads + RDNA 3.5 sudot4!
template<int MT>
__device__ __forceinline__ void dot_row_q5_K_q8_1_mt(
    const block_q5_K* __restrict__ row, const block_q8_1_act* __restrict__ xq,
    int K, int T, int lane, float acc[MT])
{
    int nb = K >> 8, nb_q8 = K >> 5;
    int c = lane >> 3, off = (lane & 7) << 2;
    bool is_sub0 = ((lane & 7) == 0);
    int sh1 = 2 * c, sh2 = 2 * c + 1;
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q5_K& blk = row[b];
        float d = d_fp16_to_f32(blk.d), dmin = d_fp16_to_f32(blk.dmin);
        uint32_t sc1, m1, sc2, m2;
        get_scale_min_k4_pair_fast(c, blk.scales, sc1, m1, sc2, m2);
        uint32_t q4, qh4;
        memcpy(&q4,  blk.qs + (c << 5) + off, 4);
        memcpy(&qh4, blk.qh + off, 4);
        uint32_t hb1 = ((qh4 >> sh1) & 0x01010101u) << 4;
        uint32_t hb2 = ((qh4 >> sh2) & 0x01010101u) << 4;
        int32_t ql = int32_t((q4 & 0x0F0F0F0Fu) | hb1);
        int32_t qh = int32_t(((q4 >> 4) & 0x0F0F0F0Fu) | hb2);
        float d_sc1 = d * float(sc1), d_sc2 = d * float(sc2);
        float dm1 = dmin * float(m1), dm2 = dmin * float(m2);
        int q8_base = (b << 3) + (c << 1);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                const block_q8_1_act& x1 = xq[size_t(m) * nb_q8 + q8_base];
                const block_q8_1_act& x2 = xq[size_t(m) * nb_q8 + q8_base + 1];
                int32_t x1_4, x2_4;
                memcpy(&x1_4, x1.qs + off, 4);
                memcpy(&x2_4, x2.qs + off, 4);
                int32_t p1 = __builtin_amdgcn_sudot4(true, ql, true, x1_4, 0, false);
                int32_t p2 = __builtin_amdgcn_sudot4(true, qh, true, x2_4, 0, false);
                float v = d_sc1 * x1.d * float(p1) + d_sc2 * x2.d * float(p2);
                if (is_sub0) v -= (dm1 * x1.s + dm2 * x2.s);
                acc[m] += v;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

// Convert 4 packed 6-bit unsigned ints [0..63] to 4 packed signed int8s [-32..+31] (zero borrows, 4 bitwise ops!)
__device__ __forceinline__ int32_t q6_to_s8x4(uint32_t v) {
    uint32_t neg = (~v) & 0x20202020u;
    return int32_t((v & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
}

// Fast Q6_K x Q8_1 using 4-byte coalesced loads + signed-shifted RDNA 3.5 sudot4 (2x fewer sudot4!)
template<int MT>
__device__ __forceinline__ void dot_row_q6_K_q8_1_mt(
    const block_q6_K* __restrict__ row, const block_q8_1_act* __restrict__ xq,
    int K, int T, int lane, float acc[MT])
{
    int nb = K >> 8, nb_q8 = K >> 5;
    int h = lane >> 4, qp = (lane >> 3) & 1, off = (lane & 7) << 2, is = (lane >> 2) & 1;
    int sh_lo = qp * 2, sh_hi = 4 + qp * 2;
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const block_q6_K& blk = row[b];
        float d = d_fp16_to_f32(blk.d);
        uint32_t ql4, qh4;
        memcpy(&ql4, blk.ql + (h << 6) + (qp << 5) + off, 4);
        memcpy(&qh4, blk.qh + (h << 5) + off, 4);
        int32_t v_lo = q6_to_s8x4((ql4 & 0x0F0F0F0Fu) | (((qh4 >> sh_lo) & 0x03030303u) << 4));
        int32_t v_hi = q6_to_s8x4(((ql4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh_hi) & 0x03030303u) << 4));
        float sc_lo = d * float(blk.scales[(h << 3) + qp * 2 + is]);
        float sc_hi = d * float(blk.scales[(h << 3) + (qp + 2) * 2 + is]);
        int q8_lo = (b << 3) + (h << 2) + qp;
        int q8_hi = q8_lo + 2;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                const block_q8_1_act& x1 = xq[size_t(m) * nb_q8 + q8_lo];
                const block_q8_1_act& x2 = xq[size_t(m) * nb_q8 + q8_hi];
                int32_t x1_4, x2_4;
                memcpy(&x1_4, x1.qs + off, 4);
                memcpy(&x2_4, x2.qs + off, 4);
                int32_t p1 = __builtin_amdgcn_sudot4(true, v_lo, true, x1_4, 0, false);
                int32_t p2 = __builtin_amdgcn_sudot4(true, v_hi, true, x2_4, 0, false);
                acc[m] += sc_lo * x1.d * float(p1) + sc_hi * x2.d * float(p2);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
__device__ __forceinline__ void dot_row_dispatch_mt(
    const uint8_t* __restrict__ W, uint32_t type, size_t row_bytes,
    int row_idx, const float* __restrict__ X, const block_q8_1_act* __restrict__ Xq,
    int K, int T, int lane, float acc[MT])
{
    const uint8_t* ptr = W + size_t(row_idx) * row_bytes;
    switch (type) {
        case GGML_Q8_0:
            if (Xq) {
                dot_row_q8_0_mt<MT>(reinterpret_cast<const block_q8_0*>(ptr), Xq, K >> 5, T, lane, acc);
            } else {
                const block_q8_0* row_q8 = reinterpret_cast<const block_q8_0*>(ptr);
                int nb = K >> 5;
                #pragma unroll
                for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    float wv = d_fp16_to_f32(row_q8[b].d) * float(row_q8[b].qs[lane]);
                    int kidx = (b << 5) + lane;
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) if (m < T) acc[m] += wv * X[size_t(m) * K + kidx];
                }
                #pragma unroll
                for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
            }
            break;
        case GGML_HALO_Q8_0:    dot_row_halo_q8_0_mt<MT>(ptr, Xq, K >> 5, T, lane, acc); break;
        case GGML_HALO_Q4_1_64: dot_row_halo_q4_mt<MT, 2>(ptr, Xq, K >> 5, T, lane, acc); break;
        case GGML_HALO_Q4_0_64: dot_row_halo_q4_mt<MT, 3>(ptr, Xq, K >> 5, T, lane, acc); break;
        case GGML_HALO_Q4_1:    dot_row_halo_q4_mt<MT, 1>(ptr, Xq, K >> 5, T, lane, acc); break;
        case GGML_HALO_Q4_0:    dot_row_halo_q4_mt<MT, 0>(ptr, Xq, K >> 5, T, lane, acc); break;
        case GGML_Q5_1:      dot_row_q5_1_mt<MT>(reinterpret_cast<const block_q5_1*>(ptr), X, K, T, lane, acc); break;
        case GGML_Q4_K:      dot_row_q4_K_mt<MT>(reinterpret_cast<const block_q4_K*>(ptr), X, K, T, lane, acc); break;
        case GGML_Q5_K:      dot_row_q5_K_mt<MT>(reinterpret_cast<const block_q5_K*>(ptr), X, K, T, lane, acc); break;
        case GGML_Q6_K:      dot_row_q6_K_mt<MT>(reinterpret_cast<const block_q6_K*>(ptr), X, K, T, lane, acc); break;
        case GGML_BF16:      dot_row_bf16_mt<MT>(reinterpret_cast<const uint16_t*>(ptr), X, K, T, lane, acc); break;
        case GGML_F16:       dot_row_f16_mt<MT>(reinterpret_cast<const __half*>(ptr), X, K, T, lane, acc); break;
        case GGML_F32:       dot_row_f32_mt<MT>(reinterpret_cast<const float*>(ptr), X, K, T, lane, acc); break;
        default: for (int m = 0; m < MT; ++m) acc[m] = 0.0f; break;
    }
}

__device__ __forceinline__ int32_t dot32_q4_u4_hip(uint4 q, int4 xlo, int4 xhi) {
    int32_t d = __builtin_amdgcn_sudot4(true, int32_t(q.x & 0x0F0F0F0Fu), true, xlo.x, 0, false);
    d = __builtin_amdgcn_sudot4(true, int32_t((q.x >> 4) & 0x0F0F0F0Fu), true, xhi.x, d, false);
    d = __builtin_amdgcn_sudot4(true, int32_t(q.y & 0x0F0F0F0Fu), true, xlo.y, d, false);
    d = __builtin_amdgcn_sudot4(true, int32_t((q.y >> 4) & 0x0F0F0F0Fu), true, xhi.y, d, false);
    d = __builtin_amdgcn_sudot4(true, int32_t(q.z & 0x0F0F0F0Fu), true, xlo.z, d, false);
    d = __builtin_amdgcn_sudot4(true, int32_t((q.z >> 4) & 0x0F0F0F0Fu), true, xhi.z, d, false);
    d = __builtin_amdgcn_sudot4(true, int32_t(q.w & 0x0F0F0F0Fu), true, xlo.w, d, false);
    d = __builtin_amdgcn_sudot4(true, int32_t((q.w >> 4) & 0x0F0F0F0Fu), true, xhi.w, d, false);
    return d;
}

__device__ __forceinline__ int32_t dot32_q8_i4_hip(int4 wl, int4 wh, int4 xl, int4 xh) {
    int32_t d = __builtin_amdgcn_sudot4(true, wl.x, true, xl.x, 0, false);
    d = __builtin_amdgcn_sudot4(true, wl.y, true, xl.y, d, false);
    d = __builtin_amdgcn_sudot4(true, wl.z, true, xl.z, d, false);
    d = __builtin_amdgcn_sudot4(true, wl.w, true, xl.w, d, false);
    d = __builtin_amdgcn_sudot4(true, wh.x, true, xh.x, d, false);
    d = __builtin_amdgcn_sudot4(true, wh.y, true, xh.y, d, false);
    d = __builtin_amdgcn_sudot4(true, wh.z, true, xh.z, d, false);
    d = __builtin_amdgcn_sudot4(true, wh.w, true, xh.w, d, false);
    return d;
}

// 4-rows-per-wave HALO_Q4_1_64/Q4_1/Q4_0 GEMV for T=1 (128-bit uint4 coalesced, 32 blocks/iter!)
template<int QMODE>
__global__ void k_gemv_halo_q4_4row_t1(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 4) + (wave << 2);
    if (row0 >= N) return;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 16;
    const uint8_t* r0 = W + size_t(row0) * row_bytes;
    const uint8_t* r1 = (row0 + 1 < N) ? (W + size_t(row0 + 1) * row_bytes) : r0;
    const uint8_t* r2 = (row0 + 2 < N) ? (W + size_t(row0 + 2) * row_bytes) : r0;
    const uint8_t* r3 = (row0 + 3 < N) ? (W + size_t(row0 + 3) * row_bytes) : r0;

    // 128-bit uint4 loads: 1 lane = 1 full 32-element block -> 2x fewer loop iters & scale loads!
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = lane; b < nb; b += 32) {
        const block_q8_1_act& xb = Xq[b];
        int4 xlo, xhi;
        memcpy(&xlo, xb.qs, 16);
        memcpy(&xhi, xb.qs + 16, 16);
        float dx = xb.d, xs = xb.s;
        int qoff = b << 4;
        uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
        uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
        uint4 q2 = *reinterpret_cast<const uint4*>(r2 + qoff);
        uint4 q3 = *reinterpret_cast<const uint4*>(r3 + qoff);
        int32_t d0 = dot32_q4_u4_hip(q0, xlo, xhi);
        int32_t d1 = dot32_q4_u4_hip(q1, xlo, xhi);
        int32_t d2 = dot32_q4_u4_hip(q2, xlo, xhi);
        int32_t d3 = dot32_q4_u4_hip(q3, xlo, xhi);
        if constexpr (QMODE == 4 || QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 4) ? (b >> 2) : ((QMODE == 2) ? (b >> 1) : b);
            float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
            float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
            float2 s2 = __half22float2(reinterpret_cast<const __half2*>(r2 + sc_off)[sb]);
            float2 s3 = __half22float2(reinterpret_cast<const __half2*>(r3 + sc_off)[sb]);
            a0 += s0.x * dx * float(d0) + s0.y * xs;
            a1 += s1.x * dx * float(d1) + s1.y * xs;
            a2 += s2.x * dx * float(d2) + s2.y * xs;
            a3 += s3.x * dx * float(d3) + s3.y * xs;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            float s0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]);
            float s1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]);
            float s2 = __half2float(reinterpret_cast<const __half*>(r2 + sc_off)[sb]);
            float s3 = __half2float(reinterpret_cast<const __half*>(r3 + sc_off)[sb]);
            a0 += s0 * (dx * float(d0) - 8.0f * xs);
            a1 += s1 * (dx * float(d1) - 8.0f * xs);
            a2 += s2 * (dx * float(d2) - 8.0f * xs);
            a3 += s3 * (dx * float(d3) - 8.0f * xs);
        }
    }
    a0 = warp_sum32(a0); a1 = warp_sum32(a1); a2 = warp_sum32(a2); a3 = warp_sum32(a3);
    if (lane == 0) {
        Y[row0] = a0 * scale;
        if (row0 + 1 < N) Y[row0 + 1] = a1 * scale;
        if (row0 + 2 < N) Y[row0 + 2] = a2 * scale;
        if (row0 + 3 < N) Y[row0 + 3] = a3 * scale;
    }
}

// 4-rows-per-wave Multi-Token HALO_Q4_1_64/Q4_1/Q4_0 GEMV for T=2..3 (128-bit uint4 loads, 2x fewer iters & scales!)
template<int MT, int QMODE>
__global__ void k_gemv_halo_q4_4row_mt(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 4) + (wave << 2);
    if (row0 >= N) return;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 16;
    const uint8_t* r0 = W + size_t(row0) * row_bytes;
    const uint8_t* r1 = (row0 + 1 < N) ? (W + size_t(row0 + 1) * row_bytes) : r0;
    const uint8_t* r2 = (row0 + 2 < N) ? (W + size_t(row0 + 2) * row_bytes) : r0;
    const uint8_t* r3 = (row0 + 3 < N) ? (W + size_t(row0 + 3) * row_bytes) : r0;

    float a0[MT], a1[MT], a2[MT], a3[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f; }

    for (int b = lane; b < nb; b += 32) {
        int qoff = b << 4;
        uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
        uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
        uint4 q2 = *reinterpret_cast<const uint4*>(r2 + qoff);
        uint4 q3 = *reinterpret_cast<const uint4*>(r3 + qoff);
        float d0, mq0, d1, mq1, d2, mq2, d3, mq3;
        if constexpr (QMODE == 4 || QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 4) ? (b >> 2) : ((QMODE == 2) ? (b >> 1) : b);
            float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
            float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
            float2 s2 = __half22float2(reinterpret_cast<const __half2*>(r2 + sc_off)[sb]);
            float2 s3 = __half22float2(reinterpret_cast<const __half2*>(r3 + sc_off)[sb]);
            d0 = s0.x; mq0 = s0.y; d1 = s1.x; mq1 = s1.y;
            d2 = s2.x; mq2 = s2.y; d3 = s3.x; mq3 = s3.y;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]); mq0 = -8.0f * d0;
            d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]); mq1 = -8.0f * d1;
            d2 = __half2float(reinterpret_cast<const __half*>(r2 + sc_off)[sb]); mq2 = -8.0f * d2;
            d3 = __half2float(reinterpret_cast<const __half*>(r3 + sc_off)[sb]); mq3 = -8.0f * d3;
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
            int4 xlo, xhi;
            memcpy(&xlo, xb.qs, 16);
            memcpy(&xhi, xb.qs + 16, 16);
            float dx = xb.d, xs = xb.s;
            a0[m] += d0 * dx * float(dot32_q4_u4_hip(q0, xlo, xhi)) + mq0 * xs;
            a1[m] += d1 * dx * float(dot32_q4_u4_hip(q1, xlo, xhi)) + mq1 * xs;
            a2[m] += d2 * dx * float(dot32_q4_u4_hip(q2, xlo, xhi)) + mq2 * xs;
            a3[m] += d3 * dx * float(dot32_q4_u4_hip(q3, xlo, xhi)) + mq3 * xs;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        a0[m] = warp_sum32(a0[m]); a1[m] = warp_sum32(a1[m]);
        a2[m] = warp_sum32(a2[m]); a3[m] = warp_sum32(a3[m]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            Y[size_t(m) * N + row0] = a0[m] * scale;
            if (row0 + 1 < N) Y[size_t(m) * N + row0 + 1] = a1[m] * scale;
            if (row0 + 2 < N) Y[size_t(m) * N + row0 + 2] = a2[m] * scale;
            if (row0 + 3 < N) Y[size_t(m) * N + row0 + 3] = a3[m] * scale;
        }
    }
}

// 2-rows-per-wave Multi-Token HALO_Q4_1_64/Q4_1/Q4_0 GEMV (uint2 256B qs + exact 64B dm coalesced, 16 blocks/iter!)
template<int MT, int QMODE>
__global__ void k_gemv_halo_q4_2row_mt(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has1 = (row1 < N);
    int nb = K >> 5;
    int sub_blk = lane >> 1, sub_i = (lane & 1) << 3;
    size_t sc_off = size_t(nb) * 16;
    const uint8_t* r0 = W + size_t(row0) * row_bytes;
    const uint8_t* r1 = has1 ? (W + size_t(row1) * row_bytes) : r0;

    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int b = sub_blk; b < nb; b += 16) {
        int qoff = (b << 4) + sub_i;
        uint2 q0 = *reinterpret_cast<const uint2*>(r0 + qoff);
        uint2 q1 = *reinterpret_cast<const uint2*>(r1 + qoff);
        int32_t ql0x = int32_t(q0.x & 0x0F0F0F0Fu), qh0x = int32_t((q0.x >> 4) & 0x0F0F0F0Fu);
        int32_t ql0y = int32_t(q0.y & 0x0F0F0F0Fu), qh0y = int32_t((q0.y >> 4) & 0x0F0F0F0Fu);
        int32_t ql1x = int32_t(q1.x & 0x0F0F0F0Fu), qh1x = int32_t((q1.x >> 4) & 0x0F0F0F0Fu);
        int32_t ql1y = int32_t(q1.y & 0x0F0F0F0Fu), qh1y = int32_t((q1.y >> 4) & 0x0F0F0F0Fu);
        float d0, mq0, d1, mq1;
        if constexpr (QMODE == 4 || QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 4) ? (b >> 2) : ((QMODE == 2) ? (b >> 1) : b);
            float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
            float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
            d0 = s0.x; mq0 = 0.5f * s0.y; d1 = s1.x; mq1 = 0.5f * s1.y;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]); mq0 = -4.0f * d0;
            d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]); mq1 = -4.0f * d1;
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
            int2 xlo, xhi;
            memcpy(&xlo, xb.qs + sub_i, 8);
            memcpy(&xhi, xb.qs + 16 + sub_i, 8);
            int32_t p0 = __builtin_amdgcn_sudot4(true, ql0x, true, xlo.x, 0, false);
            p0 = __builtin_amdgcn_sudot4(true, qh0x, true, xhi.x, p0, false);
            p0 = __builtin_amdgcn_sudot4(true, ql0y, true, xlo.y, p0, false);
            p0 = __builtin_amdgcn_sudot4(true, qh0y, true, xhi.y, p0, false);
            int32_t p1 = __builtin_amdgcn_sudot4(true, ql1x, true, xlo.x, 0, false);
            p1 = __builtin_amdgcn_sudot4(true, qh1x, true, xhi.x, p1, false);
            p1 = __builtin_amdgcn_sudot4(true, ql1y, true, xlo.y, p1, false);
            p1 = __builtin_amdgcn_sudot4(true, qh1y, true, xhi.y, p1, false);
            acc0[m] += d0 * xb.d * float(p0) + mq0 * xb.s;
            acc1[m] += d1 * xb.d * float(p1) + mq1 * xb.s;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = warp_sum32(acc0[m]); acc1[m] = warp_sum32(acc1[m]); }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            Y[size_t(m) * N + row0] = acc0[m] * scale;
            if (has1) Y[size_t(m) * N + row1] = acc1[m] * scale;
        }
    }
}

// 4-rows-per-wave Q8_0 GEMV for T=1 (4x DRAM MLP, cuts Xq reads 4x -> saturates 238 GB/s!)
__global__ void k_gemv_q8_0_4row_t1(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 4) + (wave << 2);
    if (row0 >= N) return;
    int nb = K >> 5;
    int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
    const block_q8_0* r0 = reinterpret_cast<const block_q8_0*>(W + size_t(row0) * row_bytes);
    const block_q8_0* r1 = (row0 + 1 < N) ? reinterpret_cast<const block_q8_0*>(W + size_t(row0 + 1) * row_bytes) : r0;
    const block_q8_0* r2 = (row0 + 2 < N) ? reinterpret_cast<const block_q8_0*>(W + size_t(row0 + 2) * row_bytes) : r0;
    const block_q8_0* r3 = (row0 + 3 < N) ? reinterpret_cast<const block_q8_0*>(W + size_t(row0 + 3) * row_bytes) : r0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = sub_blk; b < nb; b += 4) {
        const block_q8_1_act& xb = Xq[b];
        int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
        float dx = xb.d;
        int32_t w0, w1, w2, w3;
        memcpy(&w0, r0[b].qs + sub_i, 4);
        memcpy(&w1, r1[b].qs + sub_i, 4);
        memcpy(&w2, r2[b].qs + sub_i, 4);
        memcpy(&w3, r3[b].qs + sub_i, 4);
        a0 += d_fp16_to_f32(r0[b].d) * dx * float(__builtin_amdgcn_sudot4(true, w0, true, x4, 0, false));
        a1 += d_fp16_to_f32(r1[b].d) * dx * float(__builtin_amdgcn_sudot4(true, w1, true, x4, 0, false));
        a2 += d_fp16_to_f32(r2[b].d) * dx * float(__builtin_amdgcn_sudot4(true, w2, true, x4, 0, false));
        a3 += d_fp16_to_f32(r3[b].d) * dx * float(__builtin_amdgcn_sudot4(true, w3, true, x4, 0, false));
    }
    a0 = warp_sum32(a0); a1 = warp_sum32(a1); a2 = warp_sum32(a2); a3 = warp_sum32(a3);
    if (lane == 0) {
        Y[row0] = a0 * scale;
        if (row0 + 1 < N) Y[row0 + 1] = a1 * scale;
        if (row0 + 2 < N) Y[row0 + 2] = a2 * scale;
        if (row0 + 3 < N) Y[row0 + 3] = a3 * scale;
    }
}

// 2-rows-per-wave F32 GEMV (for MoE router N=256, K=2048: zero barriers, float4 coalesced, 2x X reuse!)
template<int MT>
__global__ void k_gemv_f32_2row_mt(
    const float* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int n4 = K >> 2;
    const float4* w0 = reinterpret_cast<const float4*>(W + size_t(row0) * K);
    const float4* w1 = has1 ? reinterpret_cast<const float4*>(W + size_t(row0 + 1) * K) : w0;
    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    for (int i = lane; i < n4; i += 32) {
        float4 v0 = w0[i], v1 = w1[i];
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            float4 b = reinterpret_cast<const float4*>(X + size_t(m) * K)[i];
            a0[m] += v0.x*b.x + v0.y*b.y + v0.z*b.z + v0.w*b.w;
            a1[m] += v1.x*b.x + v1.y*b.y + v1.z*b.z + v1.w*b.w;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = warp_sum32(a0[m]); a1[m] = warp_sum32(a1[m]); }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            Y[size_t(m) * N + row0] = a0[m] * scale;
            if (has1) Y[size_t(m) * N + row0 + 1] = a1[m] * scale;
        }
    }
}

// Contiguous 4-wave K-split F32 GEMV (for MoE router N=256, K=2048: 256 blocks x 4 waves = 1024 waves!)
template<int MT>
__global__ void k_gemv_ksplit_f32_4w_mt(
    const float* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int row = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (row >= N) return;
    int n4 = K >> 2;
    int chunk = (n4 + 3) >> 2;
    int i0 = wave * chunk;
    int i1 = min(n4, i0 + chunk);
    const float4* w4 = reinterpret_cast<const float4*>(W + size_t(row) * K);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int i = i0 + lane; i < i1; i += 32) {
        float4 a = w4[i];
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            float4 b = reinterpret_cast<const float4*>(X + size_t(m) * K)[i];
            acc[m] += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
    }
    __shared__ float smem[4][MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = warp_sum32(acc[m]);
        if (lane == 0) smem[wave][m] = acc[m];
    }
    __syncthreads();
    if (threadIdx.x < T) {
        int m = threadIdx.x;
        Y[size_t(m) * N + row] = (smem[0][m] + smem[1][m] + smem[2][m] + smem[3][m]) * scale;
    }
}

// Contiguous 4-wave K-split Q8_0 GEMV (for hc_down_inj N=260, K=8192: contiguous 2.2KB bursts per wave!)
template<int MT>
__global__ void k_gemv_ksplit_q8_0_4w_mt(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int row = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 5;
    int chunk = (nb + 3) >> 2;
    int b0 = wave * chunk;
    int b1 = min(nb, b0 + chunk);
    int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
    const block_q8_0* rp = reinterpret_cast<const block_q8_0*>(W + size_t(row) * row_bytes);
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = b0 + sub_blk; b < b1; b += 4) {
        const block_q8_0& wb = rp[b];
        int32_t w4; memcpy(&w4, wb.qs + sub_i, 4);
        float dw = d_fp16_to_f32(wb.d);
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
            int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
            acc[m] += dw * xb.d * float(__builtin_amdgcn_sudot4(true, w4, true, x4, 0, false));
        }
    }
    __shared__ float smem[4][MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc[m] = warp_sum32(acc[m]);
        if (lane == 0) smem[wave][m] = acc[m];
    }
    __syncthreads();
    if (threadIdx.x < T) {
        int m = threadIdx.x;
        Y[size_t(m) * N + row] = (smem[0][m] + smem[1][m] + smem[2][m] + smem[3][m]) * scale;
    }
}

// 2-rows-per-wave Multi-Token Q8_0 GEMV (cuts Xq reads in half + 2x DRAM MLP on gfx1151!)
template<int MT>
__global__ void k_gemv_q8_0_2row_mt(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has1 = (row1 < N);
    int nb = K >> 5;
    int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
    const block_q8_0* r0 = reinterpret_cast<const block_q8_0*>(W + size_t(row0) * row_bytes);
    const block_q8_0* r1 = has1 ? reinterpret_cast<const block_q8_0*>(W + size_t(row1) * row_bytes) : r0;

    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int b = sub_blk; b < nb; b += 4) {
        const block_q8_0& wb0 = r0[b];
        const block_q8_0& wb1 = r1[b];
        int32_t w0, w1;
        memcpy(&w0, wb0.qs + sub_i, 4);
        memcpy(&w1, wb1.qs + sub_i, 4);
        float dw0 = d_fp16_to_f32(wb0.d);
        float dw1 = d_fp16_to_f32(wb1.d);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < T) {
                const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
                int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                float dx = xb.d;
                int32_t d0 = __builtin_amdgcn_sudot4(true, w0, true, x4, 0, false);
                int32_t d1 = __builtin_amdgcn_sudot4(true, w1, true, x4, 0, false);
                acc0[m] += dw0 * dx * float(d0);
                acc1[m] += dw1 * dx * float(d1);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        acc0[m] = warp_sum32(acc0[m]);
        acc1[m] = warp_sum32(acc1[m]);
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            Y[size_t(m) * N + row0] = acc0[m] * scale;
            if (has1) Y[size_t(m) * N + row1] = acc1[m] * scale;
        }
    }
}

// Multi-token GEMV (T <= MT): reads weight ONCE for all T tokens!
template<int MT>
__global__ void k_gemv_quant_mt(
    const uint8_t* __restrict__ W, uint32_t type, size_t row_bytes,
    const float* __restrict__ X, const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row  = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    float acc[MT];
    dot_row_dispatch_mt<MT>(W, type, row_bytes, row, X, Xq, K, T, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) Y[size_t(m) * N + row] = acc[m] * scale;
    }
}

// Multi-token K-split GEMV (N <= 1024, T <= MT): 1 block/row, 8 waves splitting K, reads weight ONCE for all T tokens!
template<int MT>
__global__ void k_gemv_ksplit_mt(
    const uint8_t* __restrict__ W, uint32_t type, size_t row_bytes,
    const float* __restrict__ X, const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int row = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (row >= N) return;
    const uint8_t* ptr = W + size_t(row) * row_bytes;
    float acc[MT];
    if (type == GGML_Q8_0)           dot_row_q8_0_mt<MT>(reinterpret_cast<const block_q8_0*>(ptr), Xq, K >> 5, T, lane, acc, wave * 4, 32);
    else if (type == GGML_HALO_Q8_0)    dot_row_halo_q8_0_mt<MT>(ptr, Xq, K >> 5, T, lane, acc, wave * 8, 64);
    else if (type == GGML_HALO_Q4_1_64) dot_row_halo_q4_mt<MT, 2>(ptr, Xq, K >> 5, T, lane, acc, wave * 8, 64);
    else if (type == GGML_HALO_Q4_0_64) dot_row_halo_q4_mt<MT, 3>(ptr, Xq, K >> 5, T, lane, acc, wave * 8, 64);
    else if (type == GGML_HALO_Q4_1)    dot_row_halo_q4_mt<MT, 1>(ptr, Xq, K >> 5, T, lane, acc, wave * 8, 64);
    else if (type == GGML_HALO_Q4_0)    dot_row_halo_q4_mt<MT, 0>(ptr, Xq, K >> 5, T, lane, acc, wave * 8, 64);
    else if (type == GGML_Q5_1)      dot_row_q5_1_mt<MT>(reinterpret_cast<const block_q5_1*>(ptr), X, K, T, lane, acc, wave, 8);
    else if (type == GGML_F16)       dot_row_f16_mt<MT>(reinterpret_cast<const __half*>(ptr), X, K, T, lane, acc, wave, 8);
    else if (type == GGML_F32)       dot_row_f32_mt<MT>(reinterpret_cast<const float*>(ptr), X, K, T, lane, acc, wave, 8);
    else if (type == GGML_BF16)      dot_row_bf16_mt<MT>(reinterpret_cast<const uint16_t*>(ptr), X, K, T, lane, acc, wave, 8);
    else for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    __shared__ float smem[8][MT];
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) smem[wave][m] = acc[m];
    }
    __syncthreads();
    if (threadIdx.x < T) {
        int m = threadIdx.x;
        float tot = smem[0][m]+smem[1][m]+smem[2][m]+smem[3][m]+smem[4][m]+smem[5][m]+smem[6][m]+smem[7][m];
        Y[size_t(m) * N + row] = tot * scale;
    }
}

// 2-row 128-bit single-shot K-split HALO_Q8_0 GEMV (Grid: (N+1)/2, Block: 256 = 8 wave32 waves)
// 1 lane = 1 full 32-element block (2x int4 loads) -> 8 waves x 32 lanes = 256 blocks = K=8192 in 1 shot, 2x fewer scale/xb.d loads!
template<int MT>
__global__ void k_gemv_halo_q8_2row_ksplit_mt(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int row0 = blockIdx.x << 1;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 32;

    const uint8_t* r0 = W + size_t(row0) * row_bytes;
    const uint8_t* r1 = has1 ? (W + size_t(row0 + 1) * row_bytes) : r0;
    const __half* ds0 = reinterpret_cast<const __half*>(r0 + sc_off);
    const __half* ds1 = reinterpret_cast<const __half*>(r1 + sc_off);

    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int b = (wave << 5) + lane; b < nb; b += 256) {
        int qoff = b << 5;
        int4 w0l = *reinterpret_cast<const int4*>(r0 + qoff);
        int4 w0h = *reinterpret_cast<const int4*>(r0 + qoff + 16);
        float dw0 = __half2float(ds0[b]);
        int4 w1l = *reinterpret_cast<const int4*>(r1 + qoff);
        int4 w1h = *reinterpret_cast<const int4*>(r1 + qoff + 16);
        float dw1 = __half2float(ds1[b]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
            int4 xl, xh;
            memcpy(&xl, xb.qs, 16);
            memcpy(&xh, xb.qs + 16, 16);
            float dx = xb.d;
            a0[m] += dw0 * dx * float(dot32_q8_i4_hip(w0l, w0h, xl, xh));
            a1[m] += dw1 * dx * float(dot32_q8_i4_hip(w1l, w1h, xl, xh));
        }
    }

    __shared__ float smem[2][8][MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = warp_sum32(a0[m]);
        float v1 = warp_sum32(a1[m]);
        if (lane == 0) { smem[0][wave][m] = v0; smem[1][wave][m] = v1; }
    }
    __syncthreads();
    if (threadIdx.x < T) {
        int m = threadIdx.x;
        float t0 = smem[0][0][m] + smem[0][1][m] + smem[0][2][m] + smem[0][3][m]
                 + smem[0][4][m] + smem[0][5][m] + smem[0][6][m] + smem[0][7][m];
        Y[size_t(m) * N + row0] = t0 * scale;
        if (has1) {
            float t1 = smem[1][0][m] + smem[1][1][m] + smem[1][2][m] + smem[1][3][m]
                     + smem[1][4][m] + smem[1][5][m] + smem[1][6][m] + smem[1][7][m];
            Y[size_t(m) * N + row0 + 1] = t1 * scale;
        }
    }
}

// 2-row 128-bit single-shot K-split HALO_Q4 GEMV (Grid: (N+1)/2, Block: NWAVES*32)
// Replaces 1-row 4-byte k_gemv_ksplit_mt for wk/wv (N=512,K=2048 -> NWAVES=2, 0-loop!) & K>=4096 (NWAVES=4)
template<int MT, int QMODE, int NWAVES>
__global__ void k_gemv_halo_q4_2row_ksplit_mt(
    const uint8_t* __restrict__ W, size_t row_bytes,
    const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int row0 = blockIdx.x << 1;
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 16;

    const uint8_t* r0 = W + size_t(row0) * row_bytes;
    const uint8_t* r1 = has1 ? (W + size_t(row0 + 1) * row_bytes) : r0;

    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int b = (wave << 5) + lane; b < nb; b += (NWAVES << 5)) {
        int qoff = b << 4;
        uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
        uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
        float d0, mq0, d1, mq1;
        if constexpr (QMODE == 4 || QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 4) ? (b >> 2) : ((QMODE == 2) ? (b >> 1) : b);
            float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
            float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
            d0 = s0.x; mq0 = s0.y; d1 = s1.x; mq1 = s1.y;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]); mq0 = -8.0f * d0;
            d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]); mq1 = -8.0f * d1;
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
            int4 xlo, xhi;
            memcpy(&xlo, xb.qs, 16);
            memcpy(&xhi, xb.qs + 16, 16);
            float dx = xb.d, xs = xb.s;
            a0[m] += d0 * dx * float(dot32_q4_u4_hip(q0, xlo, xhi)) + mq0 * xs;
            a1[m] += d1 * dx * float(dot32_q4_u4_hip(q1, xlo, xhi)) + mq1 * xs;
        }
    }

    __shared__ float smem[2][NWAVES][MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = warp_sum32(a0[m]);
        float v1 = warp_sum32(a1[m]);
        if (lane == 0) { smem[0][wave][m] = v0; smem[1][wave][m] = v1; }
    }
    __syncthreads();
    if (threadIdx.x < T) {
        int m = threadIdx.x;
        float t0 = 0.0f, t1 = 0.0f;
        #pragma unroll
        for (int w = 0; w < NWAVES; ++w) {
            t0 += smem[0][w][m];
            t1 += smem[1][w][m];
        }
        Y[size_t(m) * N + row0] = t0 * scale;
        if (has1) Y[size_t(m) * N + row0 + 1] = t1 * scale;
    }
}

// ============================================================================
// Dequant-to-FP16 (single matrix + sparse active-expert list for hipBLASLt!)
// ============================================================================
__device__ __forceinline__ void dequant_row_fp16_dev(
    const uint8_t* __restrict__ ptr, uint32_t type, __half* __restrict__ out, int K, int lane)
{
    if (type == GGML_Q8_0) {
        const auto* blk = reinterpret_cast<const block_q8_0*>(ptr);
        int nb = K >> 5;
        for (int b = 0; b < nb; ++b) out[(b << 5) + lane] = __float2half(d_fp16_to_f32(blk[b].d) * float(blk[b].qs[lane]));
    } else if (type == GGML_HALO_Q8_0) {
        int nb = K >> 5;
        const int8_t* qs = reinterpret_cast<const int8_t*>(ptr);
        const __half* ds = reinterpret_cast<const __half*>(ptr + size_t(nb) * 32);
        for (int b = 0; b < nb; ++b) out[(b << 5) + lane] = __float2half(__half2float(ds[b]) * float(qs[(b << 5) + lane]));
    } else if (type == GGML_HALO_Q4_1 || type == GGML_HALO_Q4_1_64 || type == GGML_HALO_Q4_1_128) {
        int nb = K >> 5;
        int sh = (type == GGML_HALO_Q4_1_128) ? 2 : ((type == GGML_HALO_Q4_1_64) ? 1 : 0);
        const uint8_t* qs = ptr;
        const __half2* dm = reinterpret_cast<const __half2*>(ptr + size_t(nb) * 16);
        int q_i = lane & 15; bool hi = (lane >= 16);
        for (int b = 0; b < nb; ++b) {
            float2 v = __half22float2(dm[b >> sh]);
            uint8_t byte = qs[(b << 4) + q_i];
            int q = hi ? (byte >> 4) : (byte & 0xF);
            out[(b << 5) + lane] = __float2half(v.x * float(q) + v.y);
        }
    } else if (type == GGML_HALO_Q4_0 || type == GGML_HALO_Q4_0_64) {
        int nb = K >> 5;
        bool is64 = (type == GGML_HALO_Q4_0_64);
        const uint8_t* qs = ptr;
        const __half*  ds = reinterpret_cast<const __half*>(ptr + size_t(nb) * 16);
        int q_i = lane & 15; bool hi = (lane >= 16);
        for (int b = 0; b < nb; ++b) {
            float d = __half2float(ds[is64 ? (b >> 1) : b]);
            uint8_t byte = qs[(b << 4) + q_i];
            int q = hi ? (byte >> 4) : (byte & 0xF);
            out[(b << 5) + lane] = __float2half(d * float(q - 8));
        }
    } else if (type == GGML_Q5_1) {
        const auto* blk = reinterpret_cast<const block_q5_1*>(ptr);
        int nb = K >> 5;
        int j = lane & 15;
        bool hi = (lane >= 16);
        for (int b = 0; b < nb; ++b) {
            float d = d_fp16_to_f32(blk[b].d), mv = d_fp16_to_f32(blk[b].m);
            uint32_t qh; memcpy(&qh, blk[b].qh, 4);
            uint8_t qb = blk[b].qs[j];
            int ql = hi ? (qb >> 4) : (qb & 0xF);
            int q5 = ql | (int((qh >> lane) & 1u) << 4);
            out[(b << 5) + lane] = __float2half(d * float(q5) + mv);
        }
    } else if (type == GGML_MXFP4) {
        const auto* blk = reinterpret_cast<const block_mxfp4*>(ptr);
        int nb = K >> 5;
        int j = lane & 15;
        bool hi = (lane >= 16);
        for (int b = 0; b < nb; ++b) {
            float d = d_e8m0_to_fp32_half(blk[b].e);
            uint8_t qb = blk[b].qs[j];
            int q = hi ? (qb >> 4) : (qb & 0x0F);
            out[(b << 5) + lane] = __float2half(d * float(d_kvalues_mxfp4[q]));
        }
    } else if (type == GGML_Q4_K) {
        const auto* blk = reinterpret_cast<const block_q4_K*>(ptr);
        int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            float d = d_fp16_to_f32(blk[b].d), dmin = d_fp16_to_f32(blk[b].dmin);
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(2 * c, blk[b].scales, sc1, m1);
                get_scale_min_k4_dev(2 * c + 1, blk[b].scales, sc2, m2);
                uint8_t q = blk[b].qs[(c << 5) + lane];
                int idx = base + (c << 6) + lane;
                out[idx]      = __float2half(d * float(sc1) * float(q & 0xF) - dmin * float(m1));
                out[idx + 32] = __float2half(d * float(sc2) * float(q >> 4)  - dmin * float(m2));
            }
        }
    } else if (type == GGML_Q5_K) {
        const auto* blk = reinterpret_cast<const block_q5_K*>(ptr);
        int nb = K >> 8;
        for (int b = 0; b < nb; ++b) {
            float d = d_fp16_to_f32(blk[b].d), dmin = d_fp16_to_f32(blk[b].dmin);
            uint8_t qh = blk[b].qh[lane];
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(2 * c, blk[b].scales, sc1, m1);
                get_scale_min_k4_dev(2 * c + 1, blk[b].scales, sc2, m2);
                uint8_t q = blk[b].qs[(c << 5) + lane];
                int q1 = (q & 0xF) + ((qh & (1u << (2 * c))) ? 16 : 0);
                int q2 = (q >> 4)  + ((qh & (1u << (2 * c + 1))) ? 16 : 0);
                int idx = base + (c << 6) + lane;
                out[idx]      = __float2half(d * float(sc1) * float(q1) - dmin * float(m1));
                out[idx + 32] = __float2half(d * float(sc2) * float(q2) - dmin * float(m2));
            }
        }
    } else if (type == GGML_Q6_K) {
        const auto* blk = reinterpret_cast<const block_q6_K*>(ptr);
        int nb = K >> 8, is = lane >> 4;
        for (int b = 0; b < nb; ++b) {
            float d = d_fp16_to_f32(blk[b].d);
            int base = b << 8;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int ql_off = h << 6, qh_off = h << 5, sc_off = h << 3;
                int x_off = base + (h << 7) + lane;
                uint8_t ql0 = blk[b].ql[ql_off + lane], ql1 = blk[b].ql[ql_off + lane + 32], qh = blk[b].qh[qh_off + lane];
                out[x_off]      = __float2half(d * float(blk[b].scales[sc_off + is + 0]) * float(int((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32));
                out[x_off + 32] = __float2half(d * float(blk[b].scales[sc_off + is + 2]) * float(int((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32));
                out[x_off + 64] = __float2half(d * float(blk[b].scales[sc_off + is + 4]) * float(int((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32));
                out[x_off + 96] = __float2half(d * float(blk[b].scales[sc_off + is + 6]) * float(int((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32));
            }
        }
    } else if (type == GGML_BF16) {
        const auto* w = reinterpret_cast<const uint16_t*>(ptr);
        for (int i = lane; i < K; i += 32) out[i] = __float2half(d_bf16_to_f32(w[i]));
    } else if (type == GGML_F32) {
        const auto* w = reinterpret_cast<const float*>(ptr);
        for (int i = lane; i < K; i += 32) out[i] = __float2half(w[i]);
    } else if (type == GGML_F16) {
        const auto* w = reinterpret_cast<const __half*>(ptr);
        for (int i = lane; i < K; i += 32) out[i] = w[i];
    }
}

__global__ void k_dequant_to_fp16(
    const uint8_t* __restrict__ W, uint32_t type, size_t row_bytes,
    __half* __restrict__ dst, int K, int N)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    dequant_row_fp16_dev(W + size_t(row) * row_bytes, type, dst + size_t(row) * K, K, lane);
}

// 100% lossless startup repack: block_q8_0 (34B misaligned) -> per-row SoA HALO_Q8_0 (qs[K] aligned + d[nb])!
__global__ void k_repack_to_halo_q8_0(
    const uint8_t* __restrict__ src, size_t src_rb,
    uint8_t* __restrict__ dst, size_t dst_rb, int K, int N)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    int nb = K >> 5;
    const block_q8_0* srow = reinterpret_cast<const block_q8_0*>(src + size_t(row) * src_rb);
    uint8_t* drow = dst + size_t(row) * dst_rb;
    int8_t* dqs = reinterpret_cast<int8_t*>(drow);
    __half* dds = reinterpret_cast<__half*>(drow + size_t(nb) * 32);
    for (int b = 0; b < nb; ++b) {
        dqs[(b << 5) + lane] = srow[b].qs[lane];
        if (lane == 0) memcpy(&dds[b], &srow[b].d, 2);
    }
}

// GPU startup repacking: Q8_0 or FP16 -> per-row SoA HALO_Q4_1 / HALO_Q4_0!
template<bool IS_Q4_1>
__global__ void k_repack_to_halo_q4(
    const uint8_t* __restrict__ src, uint32_t src_type, size_t src_rb,
    uint8_t* __restrict__ dst, size_t dst_rb, int K, int N)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    int nb = K >> 5;
    const uint8_t* srow = src + size_t(row) * src_rb;
    uint8_t* drow = dst + size_t(row) * dst_rb;
    uint8_t* dqs  = drow;
    __half2* ddm  = reinterpret_cast<__half2*>(drow + size_t(nb) * 16);
    __half*  dds  = reinterpret_cast<__half*>(drow + size_t(nb) * 16);

    for (int b = 0; b < nb; ++b) {
        float w = 0.0f;
        if (src_type == GGML_Q8_0) {
            const block_q8_0& blk = reinterpret_cast<const block_q8_0*>(srow)[b];
            w = d_fp16_to_f32(blk.d) * float(blk.qs[lane]);
        } else if (src_type == GGML_Q5_1) {
            const block_q5_1& blk = reinterpret_cast<const block_q5_1*>(srow)[b];
            uint32_t qh; memcpy(&qh, blk.qh, 4);
            uint8_t qb = blk.qs[lane & 15];
            int ql = (lane >= 16) ? (qb >> 4) : (qb & 0xF);
            int q5 = ql | (int((qh >> lane) & 1u) << 4);
            w = d_fp16_to_f32(blk.d) * float(q5) + d_fp16_to_f32(blk.m);
        } else if (src_type == GGML_F16) {
            w = __half2float(reinterpret_cast<const __half*>(srow)[(b << 5) + lane]);
        } else if (src_type == GGML_F32) {
            w = reinterpret_cast<const float*>(srow)[(b << 5) + lane];
        } else if (src_type == GGML_BF16) {
            w = d_bf16_to_f32(reinterpret_cast<const uint16_t*>(srow)[(b << 5) + lane]);
        } else if (src_type == GGML_MXFP4) {
            const block_mxfp4& blk = reinterpret_cast<const block_mxfp4*>(srow)[b];
            uint8_t qb = blk.qs[lane & 15];
            int qm = (lane >= 16) ? (qb >> 4) : (qb & 0xF);
            w = d_e8m0_to_fp32_half(blk.e) * float(d_kvalues_mxfp4[qm]);
        } else if (src_type == GGML_Q4_K) {
            const block_q4_K& blk = reinterpret_cast<const block_q4_K*>(srow)[b >> 3];
            int sub = b & 7; // 0..7 sub-blocks of 32 elements inside 256-elem Q4_K superblock
            int c = sub >> 1;
            bool hi = (sub & 1) != 0;
            uint8_t sc, mn;
            get_scale_min_k4_dev(sub, blk.scales, sc, mn);
            uint8_t qb = blk.qs[(c << 5) + lane];
            int qv = hi ? (qb >> 4) : (qb & 0xF);
            w = d_fp16_to_f32(blk.d) * float(sc) * float(qv) - d_fp16_to_f32(blk.dmin) * float(mn);
        }
        int q = 0;
        if constexpr (IS_Q4_1) {
            float wmin = __shfl(warp_min32(w), 0, 32);
            float wmax = __shfl(warp_max32(w), 0, 32);
            float d = (wmax - wmin) * (1.0f / 15.0f);
            float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
            q = max(0, min(15, __float2int_rn((w - wmin) * id)));
            if (lane == 0) ddm[b] = __floats2half2_rn(d, wmin);
        } else {
            // Exact GGML Q4_0 signed-max quantization: d = v_amax / -8.0f -> q in [0..15] where 8 is zero!
            float amax = fabsf(w);
            float best_a = amax, best_v = w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float oa = __shfl_down(best_a, off, 32);
                float ov = __shfl_down(best_v, off, 32);
                if (oa > best_a) { best_a = oa; best_v = ov; }
            }
            float vmax = __shfl(best_v, 0, 32);
            float d = vmax * (-0.125f);
            float id = (d != 0.0f) ? (1.0f / d) : 0.0f;
            q = max(0, min(15, __float2int_rn(w * id + 8.0f)));
            if (lane == 0) dds[b] = __float2half(d);
        }
        int q_hi = __shfl_down(q, 16, 32);
        if (lane < 16) dqs[(b << 4) + lane] = static_cast<uint8_t>((q & 0xF) | ((q_hi & 0xF) << 4));
    }
}

// GPU startup repacking: Q8_0 / FP16 / F32 / BF16 -> per-row SoA HALO_Q4_1_64 (gs=64 asym, 36 B/64 = 4.50 bpw)!
__global__ void k_repack_to_halo_q4_64(
    const uint8_t* __restrict__ src, uint32_t src_type, size_t src_rb,
    uint8_t* __restrict__ dst, size_t dst_rb, int K, int N)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    int nb32 = K >> 5, ng64 = K >> 6;
    const uint8_t* srow = src + size_t(row) * src_rb;
    uint8_t* drow = dst + size_t(row) * dst_rb;
    uint8_t* dqs  = drow;
    __half2* ddm  = reinterpret_cast<__half2*>(drow + size_t(nb32) * 16);

    auto load_w = [&](int b) -> float {
        if (src_type == GGML_Q8_0) {
            const block_q8_0& blk = reinterpret_cast<const block_q8_0*>(srow)[b];
            return d_fp16_to_f32(blk.d) * float(blk.qs[lane]);
        } else if (src_type == GGML_Q5_1) {
            const block_q5_1& blk = reinterpret_cast<const block_q5_1*>(srow)[b];
            uint32_t qh; memcpy(&qh, blk.qh, 4);
            uint8_t qb = blk.qs[lane & 15];
            int ql = (lane >= 16) ? (qb >> 4) : (qb & 0xF);
            int q5 = ql | (int((qh >> lane) & 1u) << 4);
            return d_fp16_to_f32(blk.d) * float(q5) + d_fp16_to_f32(blk.m);
        } else if (src_type == GGML_F16) {
            return __half2float(reinterpret_cast<const __half*>(srow)[(b << 5) + lane]);
        } else if (src_type == GGML_F32) {
            return reinterpret_cast<const float*>(srow)[(b << 5) + lane];
        } else if (src_type == GGML_BF16) {
            return d_bf16_to_f32(reinterpret_cast<const uint16_t*>(srow)[(b << 5) + lane]);
        }
        return 0.0f;
    };

    for (int g = 0; g < ng64; ++g) {
        int b0 = g << 1, b1 = b0 + 1;
        float w0 = load_w(b0);
        float w1 = load_w(b1);
        float wmin = __shfl(warp_min32(fminf(w0, w1)), 0, 32);
        float wmax = __shfl(warp_max32(fmaxf(w0, w1)), 0, 32);
        float d  = (wmax - wmin) * (1.0f / 15.0f);
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        if (lane == 0) ddm[g] = __floats2half2_rn(d, wmin);
        int q0 = max(0, min(15, __float2int_rn((w0 - wmin) * id)));
        int q1 = max(0, min(15, __float2int_rn((w1 - wmin) * id)));
        int q0_hi = __shfl_down(q0, 16, 32);
        int q1_hi = __shfl_down(q1, 16, 32);
        if (lane < 16) {
            dqs[(b0 << 4) + lane] = static_cast<uint8_t>((q0 & 0xF) | ((q0_hi & 0xF) << 4));
            dqs[(b1 << 4) + lane] = static_cast<uint8_t>((q1 & 0xF) | ((q1_hi & 0xF) << 4));
        }
    }
}

// GPU startup repacking: Q8_0 / FP16 / F32 / BF16 -> per-row SoA HALO_Q4_0_64 (gs=64 sym, 34 B/64 = 4.25 bpw)!
__global__ void k_repack_to_halo_q4_0_64(
    const uint8_t* __restrict__ src, uint32_t src_type, size_t src_rb,
    uint8_t* __restrict__ dst, size_t dst_rb, int K, int N)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    int nb32 = K >> 5, ng64 = K >> 6;
    const uint8_t* srow = src + size_t(row) * src_rb;
    uint8_t* drow = dst + size_t(row) * dst_rb;
    uint8_t* dqs  = drow;
    __half*  dds  = reinterpret_cast<__half*>(drow + size_t(nb32) * 16);

    auto load_w = [&](int b) -> float {
        if (src_type == GGML_Q8_0) {
            const block_q8_0& blk = reinterpret_cast<const block_q8_0*>(srow)[b];
            return d_fp16_to_f32(blk.d) * float(blk.qs[lane]);
        } else if (src_type == GGML_Q5_1) {
            const block_q5_1& blk = reinterpret_cast<const block_q5_1*>(srow)[b];
            uint32_t qh; memcpy(&qh, blk.qh, 4);
            uint8_t qb = blk.qs[lane & 15];
            int ql = (lane >= 16) ? (qb >> 4) : (qb & 0xF);
            int q5 = ql | (int((qh >> lane) & 1u) << 4);
            return d_fp16_to_f32(blk.d) * float(q5) + d_fp16_to_f32(blk.m);
        } else if (src_type == GGML_F16) {
            return __half2float(reinterpret_cast<const __half*>(srow)[(b << 5) + lane]);
        } else if (src_type == GGML_F32) {
            return reinterpret_cast<const float*>(srow)[(b << 5) + lane];
        } else if (src_type == GGML_BF16) {
            return d_bf16_to_f32(reinterpret_cast<const uint16_t*>(srow)[(b << 5) + lane]);
        }
        return 0.0f;
    };

    for (int g = 0; g < ng64; ++g) {
        int b0 = g << 1, b1 = b0 + 1;
        float w0 = load_w(b0);
        float w1 = load_w(b1);
        float amax = __shfl(warp_max32(fmaxf(fabsf(w0), fabsf(w1))), 0, 32);
        float d  = amax * (1.0f / 7.0f);
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        if (lane == 0) dds[g] = __float2half(d);
        int q0 = max(0, min(15, __float2int_rn(w0 * id) + 8));
        int q1 = max(0, min(15, __float2int_rn(w1 * id) + 8));
        int q0_hi = __shfl_down(q0, 16, 32);
        int q1_hi = __shfl_down(q1, 16, 32);
        if (lane < 16) {
            dqs[(b0 << 4) + lane] = static_cast<uint8_t>((q0 & 0xF) | ((q0_hi & 0xF) << 4));
            dqs[(b1 << 4) + lane] = static_cast<uint8_t>((q1 & 0xF) | ((q1_hi & 0xF) << 4));
        }
    }
}

// Dequant ONLY the active experts listed in active_ids[0..n_act-1]!
__global__ void k_dequant_active_experts_fp16(
    const uint8_t* __restrict__ W_exps, uint32_t type, size_t row_bytes, size_t exp_stride,
    const int32_t* __restrict__ active_ids, __half* __restrict__ dst, int K, int N)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave, b = blockIdx.y;
    if (row >= N) return;
    int e = active_ids[b];
    dequant_row_fp16_dev(W_exps + size_t(e) * exp_stride + size_t(row) * row_bytes, type, dst + (size_t(b) * N + row) * K, K, lane);
}

// Dequant Gate + Up of active experts side-by-side into [2*FF, D] FP16 per expert!
__global__ void k_dequant_active_gu_fp16(
    const uint8_t* __restrict__ W_gate, uint32_t t_gate, size_t rb_gate, size_t stride_gate,
    const uint8_t* __restrict__ W_up,   uint32_t t_up,   size_t rb_up,   size_t stride_up,
    const int32_t* __restrict__ active_ids, __half* __restrict__ dst, int D = 2048, int FF = 512)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave, b = blockIdx.y;
    if (row >= FF) return;
    int e = active_ids[b];
    __half* base = dst + size_t(b) * (2 * FF) * D;
    dequant_row_fp16_dev(W_gate + size_t(e) * stride_gate + size_t(row) * rb_gate, t_gate, base + size_t(row) * D, D, lane);
    dequant_row_fp16_dev(W_up   + size_t(e) * stride_up   + size_t(row) * rb_up,   t_up,   base + size_t(FF + row) * D, D, lane);
}

__global__ void k_f32_to_fp16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        float4 v = *reinterpret_cast<const float4*>(src + i);
        __half2 h0 = __floats2half2_rn(v.x, v.y);
        __half2 h1 = __floats2half2_rn(v.z, v.w);
        __half2* d2 = reinterpret_cast<__half2*>(dst + i);
        d2[0] = h0; d2[1] = h1;
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) dst[j] = __float2half(src[j]);
    }
}

__global__ void k_fp16_to_f32(const __half* __restrict__ src, float* __restrict__ dst, size_t n) {
    size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const __half2* s2 = reinterpret_cast<const __half2*>(src + i);
        float2 a = __half22float2(s2[0]), b = __half22float2(s2[1]);
        float4 out = {a.x, a.y, b.x, b.y};
        *reinterpret_cast<float4*>(dst + i) = out;
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) dst[j] = __half2float(src[j]);
    }
}

// ============================================================================
// Fused Hyper-Connection Kernels (eliminates 240+ kernel launches & DRAM roundtrips!)
// ============================================================================

// Fused grouped RMSNorm + optional Q8_1 (decode) OR direct FP16 (prefill) output!
// Register-caches X for D=2048 (0 re-reads) + single __syncthreads()!
__global__ void k_grouped_rmsnorm_q8(
    const float* __restrict__ X, const float* __restrict__ W,
    float* __restrict__ Y, block_q8_1_act* __restrict__ Yq,
    __half* __restrict__ Y16, int D, int G, float eps)
{
    int g = blockIdx.x, t = blockIdx.y;
    const float* x = X + (size_t(t) * G + g) * D;
    const float* w = W + size_t(g) * D;
    float*       y = Y ? (Y + (size_t(t) * G + g) * D) : nullptr;
    __half*    y16 = Y16 ? (Y16 + (size_t(t) * G + g) * D) : nullptr;

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb_g = D >> 5;
    block_q8_1_act* yq_g = Yq ? (Yq + (size_t(t) * G + g) * nb_g) : nullptr;
    __shared__ float smem[8];

    if (D == 2048) {
        float v_reg[8];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = ((k * 8 + wave) << 5) + lane;
            float v = x[idx];
            v_reg[k] = v;
            ss += v * v;
        }
        ss = warp_sum32(ss);
        if (lane == 0) smem[wave] = ss;
        __syncthreads();
        float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int b = k * 8 + wave;
            int idx = (b << 5) + lane;
            float val = v_reg[k] * inv * w[idx];
            if (y) y[idx] = val;
            if (y16) y16[idx] = __float2half(val);
            if (yq_g) store_q8_1_lane(yq_g[b], val, lane);
        }
        return;
    }

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float v = x[i]; ss += v * v; }
    ss = warp_sum32(ss);
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float inv = rsqrtf(total / float(D) + eps);
    for (int b = wave; b < nb_g; b += 8) {
        int idx = (b << 5) + lane;
        float val = x[idx] * inv * w[idx];
        if (y) y[idx] = val;
        if (y16) y16[idx] = __float2half(val);
        if (yq_g) store_q8_1_lane(yq_g[b], val, lane);
    }
}

// Prefill fused split_silu -> direct FP16 lo_fp16 (reads lo_inj FP16 directly from rocBLAS!)
__global__ void k_hc_split_silu_fp16_in(
    const __half* __restrict__ lo_inj_fp16, float* __restrict__ lo_inj_f32,
    __half* __restrict__ lo_fp16, int lr, int hc)
{
    int t = blockIdx.x, tid = threadIdx.x;
    int stride = lr + hc;
    for (int i = tid; i < lr; i += blockDim.x) {
        float v = __half2float(lo_inj_fp16[size_t(t) * stride + i]);
        if (lo_inj_f32) lo_inj_f32[size_t(t) * stride + i] = v;
        lo_fp16[size_t(t) * lr + i] = __float2half(v / (1.0f + expf(-v)));
    }
    if (lo_inj_f32 && tid < hc) {
        lo_inj_f32[size_t(t) * stride + lr + tid] = __half2float(lo_inj_fp16[size_t(t) * stride + lr + tid]);
    }
}

// Prefill fused gated_mean reading FP16 xn & FP16 gate directly (eliminates 8.1 GB FP32 d_xn traffic!)
__global__ void k_hc_gated_mean_fp16(
    const __half* __restrict__ xn_fp16, const __half* __restrict__ gate_fp16,
    float* __restrict__ mixed, __half* __restrict__ mixed_fp16, int D, int hc, int T)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float acc = 0.0f;
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) {
        float x = __half2float(xn_fp16[base + s * D]);
        float g = __half2float(gate_fp16[base + s * D]);
        acc += x / (1.0f + expf(-g));
    }
    float out = acc * (1.0f / float(hc));
    mixed[size_t(t) * D + d] = out;
    if (mixed_fp16) mixed_fp16[size_t(t) * D + d] = __float2half(out);
}

// Fused HC combine + next grouped RMSNorm + optional Q8_1 (decode) OR direct FP16 (prefill)!
// Register-caches res_hc for D=2048 (0 re-reads) + single __syncthreads()!
__global__ void k_hc_combine_and_norm_q8(
    float* __restrict__ res_hc, const float* __restrict__ out,
    const float* __restrict__ lo_inj, const float* __restrict__ w_norm,
    float* __restrict__ Y, block_q8_1_act* __restrict__ Yq,
    __half* __restrict__ Y16, int D, int G, int lr, float eps)
{
    int g = blockIdx.x, t = blockIdx.y;
    float*       x = res_hc + (size_t(t) * G + g) * D;
    const float* o = out + size_t(t) * D;
    const float* w = w_norm + size_t(g) * D;
    float*       y = Y ? (Y + (size_t(t) * G + g) * D) : nullptr;
    __half*    y16 = Y16 ? (Y16 + (size_t(t) * G + g) * D) : nullptr;
    float inj = lo_inj[size_t(t) * (lr + G) + lr + g];
    float scale = 2.0f / (1.0f + __expf(-inj));

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb_g = D >> 5;
    block_q8_1_act* yq_g = Yq ? (Yq + (size_t(t) * G + g) * nb_g) : nullptr;
    __shared__ float smem[8];

    if (D == 2048) {
        float v_reg[8];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int idx = ((k * 8 + wave) << 5) + lane;
            float v = x[idx] + o[idx] * scale;
            x[idx] = v;
            v_reg[k] = v;
            ss += v * v;
        }
        ss = warp_sum32(ss);
        if (lane == 0) smem[wave] = ss;
        __syncthreads();
        float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int b = k * 8 + wave;
            int idx = (b << 5) + lane;
            float val = v_reg[k] * inv * w[idx];
            if (y) y[idx] = val;
            if (y16) y16[idx] = __float2half(val);
            if (yq_g) store_q8_1_lane(yq_g[b], val, lane);
        }
        return;
    }

    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = x[i] + o[i] * scale;
        x[i] = v;
        ss += v * v;
    }
    ss = warp_sum32(ss);
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float inv = rsqrtf(total / float(D) + eps);
    for (int b = wave; b < nb_g; b += 8) {
        int idx = (b << 5) + lane;
        float val = x[idx] * inv * w[idx];
        if (y) y[idx] = val;
        if (y16) y16[idx] = __float2half(val);
        if (yq_g) store_q8_1_lane(yq_g[b], val, lane);
    }
}

// Separate lean Prefill-only float4+register-cached HC combine+norm (1 barrier!)
__global__ void k_hc_combine_and_norm_fp16(
    float* __restrict__ res_hc, const float* __restrict__ out,
    const float* __restrict__ lo_inj, const float* __restrict__ w_norm,
    __half* __restrict__ Y16, int G, int lr, float eps, int D = 2048)
{
    int g = blockIdx.x, t = blockIdx.y;
    float4*       x4 = reinterpret_cast<float4*>(res_hc + (size_t(t) * G + g) * D);
    const float4* o4 = reinterpret_cast<const float4*>(out + size_t(t) * D);
    const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * D);
    uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * G + g) * D);
    float inj = lo_inj[size_t(t) * (lr + G) + lr + g];
    float scale = 2.0f / (1.0f + __expf(-inj));
    __shared__ float smem[8];
    if (D == 2048) {
        int i0 = threadIdx.x, i1 = threadIdx.x + 256;
        float4 a0 = x4[i0], b0 = o4[i0];
        float4 a1 = x4[i1], b1 = o4[i1];
        a0.x += b0.x * scale; a0.y += b0.y * scale; a0.z += b0.z * scale; a0.w += b0.w * scale;
        a1.x += b1.x * scale; a1.y += b1.y * scale; a1.z += b1.z * scale; a1.w += b1.w * scale;
        x4[i0] = a0; x4[i1] = a1;
        float ss = a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w
                 + a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w;
        ss = warp_sum32(ss);
        if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
        __syncthreads();
        float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
        float4 ww0 = w4[i0], ww1 = w4[i1];
        __half2 h00 = __floats2half2_rn(a0.x * inv * ww0.x, a0.y * inv * ww0.y);
        __half2 h01 = __floats2half2_rn(a0.z * inv * ww0.z, a0.w * inv * ww0.w);
        __half2 h10 = __floats2half2_rn(a1.x * inv * ww1.x, a1.y * inv * ww1.y);
        __half2 h11 = __floats2half2_rn(a1.z * inv * ww1.z, a1.w * inv * ww1.w);
        uint2 u0, u1;
        memcpy(&u0.x, &h00, 4); memcpy(&u0.y, &h01, 4);
        memcpy(&u1.x, &h10, 4); memcpy(&u1.y, &h11, 4);
        y16u[i0] = u0; y16u[i1] = u1;
        return;
    }
    int n4 = D >> 2;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 a = x4[i], b = o4[i];
        a.x += b.x * scale; a.y += b.y * scale; a.z += b.z * scale; a.w += b.w * scale;
        x4[i] = a;
        ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
    }
    ss = warp_sum32(ss);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float inv = rsqrtf(total / float(D) + eps);
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 a = x4[i], ww = w4[i];
        __half2 h0 = __floats2half2_rn(a.x * inv * ww.x, a.y * inv * ww.y);
        __half2 h1 = __floats2half2_rn(a.z * inv * ww.z, a.w * inv * ww.w);
        uint2 u; memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
        y16u[i] = u;
    }
}

// Deferred-residual Prefill Attention->FFN HC Combine + Norm:
// Grid: dim3(T), Block: 256. Reads d_block_out ONCE across all 4 streams (FP16 or FP32), saves attn inject scale
// into attn_scale_out[t*4+g], and SKIPS writing 67 MB res_hc back (reapplied by fused MoE combine!).
template<bool OUT_FP16 = false>
__global__ void k_hc_combine_defer_norm_fp16(
    const float* __restrict__ res_hc, const void* __restrict__ out_raw,
    const float* __restrict__ lo_inj, const float* __restrict__ w_norm,
    __half* __restrict__ Y16, float* __restrict__ attn_scale_out,
    int lr, float eps, int D = 2048)
{
    int t = blockIdx.x;
    __shared__ float smem[4][8];
    if (D == 2048) {
        int i0 = threadIdx.x, i1 = threadIdx.x + 256;
        float4 b0, b1;
        if constexpr (OUT_FP16) {
            const uint2* o2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(out_raw) + size_t(t) * 2048);
            uint2 u0 = o2[i0], u1 = o2[i1];
            __half2 h00, h01, h10, h11;
            memcpy(&h00, &u0.x, 4); memcpy(&h01, &u0.y, 4);
            memcpy(&h10, &u1.x, 4); memcpy(&h11, &u1.y, 4);
            float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
            float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
            b0 = make_float4(f00.x, f00.y, f01.x, f01.y);
            b1 = make_float4(f10.x, f10.y, f11.x, f11.y);
        } else {
            const float4* o4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(out_raw) + size_t(t) * 2048);
            b0 = o4[i0]; b1 = o4[i1];
        }
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float inj = lo_inj[size_t(t) * (lr + 4) + lr + g];
            float scale = 2.0f / (1.0f + expf(-inj));
            if (threadIdx.x == 0) attn_scale_out[size_t(t) * 4 + g] = scale;

            const float4* x4 = reinterpret_cast<const float4*>(res_hc + (size_t(t) * 4 + g) * 2048);
            const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * 2048);
            uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * 4 + g) * 2048);

            float4 a0 = x4[i0], a1 = x4[i1];
            a0.x += b0.x * scale; a0.y += b0.y * scale; a0.z += b0.z * scale; a0.w += b0.w * scale;
            a1.x += b1.x * scale; a1.y += b1.y * scale; a1.z += b1.z * scale; a1.w += b1.w * scale;

            float ss = a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w
                     + a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w;
            ss = warp_sum32(ss);
            if ((threadIdx.x & 31) == 0) smem[g][threadIdx.x >> 5] = ss;
            __syncthreads();
            float total = smem[g][0] + smem[g][1] + smem[g][2] + smem[g][3]
                        + smem[g][4] + smem[g][5] + smem[g][6] + smem[g][7];
            float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
            float4 ww0 = w4[i0], ww1 = w4[i1];
            __half2 h00 = __floats2half2_rn(a0.x * inv * ww0.x, a0.y * inv * ww0.y);
            __half2 h01 = __floats2half2_rn(a0.z * inv * ww0.z, a0.w * inv * ww0.w);
            __half2 h10 = __floats2half2_rn(a1.x * inv * ww1.x, a1.y * inv * ww1.y);
            __half2 h11 = __floats2half2_rn(a1.z * inv * ww1.z, a1.w * inv * ww1.w);
            uint2 u0, u1;
            memcpy(&u0.x, &h00, 4); memcpy(&u0.y, &h01, 4);
            memcpy(&u1.x, &h10, 4); memcpy(&u1.y, &h11, 4);
            y16u[i0] = u0; y16u[i1] = u1;
        }
        return;
    }

    int n4 = D >> 2;
    float4 b_arr[4];
    int n_it = 0;
    for (int i = threadIdx.x; i < n4; i += 256) {
        if constexpr (OUT_FP16) {
            const uint2* o2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(out_raw) + size_t(t) * D);
            uint2 u = o2[i];
            __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            b_arr[n_it++] = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            const float4* o4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(out_raw) + size_t(t) * D);
            b_arr[n_it++] = o4[i];
        }
    }
    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float inj = lo_inj[size_t(t) * (lr + 4) + lr + g];
        float scale = 2.0f / (1.0f + expf(-inj));
        if (threadIdx.x == 0) attn_scale_out[size_t(t) * 4 + g] = scale;

        const float4* x4 = reinterpret_cast<const float4*>(res_hc + (size_t(t) * 4 + g) * D);
        const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * D);
        uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * 4 + g) * D);

        float4 a_arr[4];
        float ss = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            int i = threadIdx.x + it * 256;
            float4 a = x4[i], b = b_arr[it];
            a.x += b.x * scale; a.y += b.y * scale; a.z += b.z * scale; a.w += b.w * scale;
            a_arr[it] = a;
            ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
        }
        ss = warp_sum32(ss);
        if ((threadIdx.x & 31) == 0) smem[g][threadIdx.x >> 5] = ss;
        __syncthreads();
        float total = smem[g][0] + smem[g][1] + smem[g][2] + smem[g][3]
                    + smem[g][4] + smem[g][5] + smem[g][6] + smem[g][7];
        float inv = rsqrtf(total / float(D) + eps);
        for (int it = 0; it < n_it; ++it) {
            int i = threadIdx.x + it * 256;
            float4 a = a_arr[it], ww = w4[i];
            __half2 h0 = __floats2half2_rn(a.x * inv * ww.x, a.y * inv * ww.y);
            __half2 h1 = __floats2half2_rn(a.z * inv * ww.z, a.w * inv * ww.w);
            uint2 u; memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
            y16u[i] = u;
        }
    }
}

// Fused MoE Unpermute+Reduce + Deferred Attn Residual + FFN Residual + Next-Layer RMSNorm:
// Grid: dim3(T), Block: 256. Eliminates k_moe_unpermute_reduce_fp16 + halves res_hc DRAM writes!
template<bool WRITE_NORM, bool ATTN_FP16 = false, bool SH_FP16 = false>
__global__ void k_hc_combine_moe_and_norm_fp16(
    float* __restrict__ res_hc,
    const void* __restrict__ attn_out_raw,
    const float* __restrict__ attn_scale_in,
    const __half* __restrict__ down_pad_fp16,
    const int32_t* __restrict__ pair_to_pad,
    const float* __restrict__ top_w,
    const void* __restrict__ sh_out_raw,
    const float* __restrict__ sh_gate,
    const float* __restrict__ lo_inj,
    const float* __restrict__ w_norm,
    __half* __restrict__ Y16,
    int lr, float eps, int D = 2048, int top_k = 8)
{
    int t = blockIdx.x;
    __shared__ int32_t s_pad[16];
    __shared__ float   s_tw[16];
    __shared__ float   smem[4][8];
    if (threadIdx.x < top_k) {
        int pair = t * top_k + threadIdx.x;
        s_pad[threadIdx.x] = pair_to_pad[pair];
        s_tw[threadIdx.x]  = top_w[pair];
    }
    __syncthreads();

    float sg = sh_gate[t];
    if (D == 2048 && top_k == 8) {
        int i0 = threadIdx.x, i1 = threadIdx.x + 256;
        float4 sh0, sh1;
        if constexpr (SH_FP16) {
            const uint2* sh2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(sh_out_raw) + size_t(t) * 2048);
            uint2 u0 = sh2[i0], u1 = sh2[i1];
            __half2 h00, h01, h10, h11;
            memcpy(&h00, &u0.x, 4); memcpy(&h01, &u0.y, 4);
            memcpy(&h10, &u1.x, 4); memcpy(&h11, &u1.y, 4);
            float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
            float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
            sh0 = make_float4(f00.x, f00.y, f01.x, f01.y);
            sh1 = make_float4(f10.x, f10.y, f11.x, f11.y);
        } else {
            const float4* sh4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sh_out_raw) + size_t(t) * 2048);
            sh0 = sh4[i0]; sh1 = sh4[i1];
        }
        float4 m0 = make_float4(sh0.x * sg, sh0.y * sg, sh0.z * sg, sh0.w * sg);
        float4 m1 = make_float4(sh1.x * sg, sh1.y * sg, sh1.z * sg, sh1.w * sg);

        #pragma unroll
        for (int slot = 0; slot < 8; ++slot) {
            int pad = s_pad[slot];
            float w = s_tw[slot];
            const uint2* d2 = reinterpret_cast<const uint2*>(down_pad_fp16 + size_t(pad) * 2048);
            uint2 u0 = d2[i0], u1 = d2[i1];
            __half2 h00, h01, h10, h11;
            memcpy(&h00, &u0.x, 4); memcpy(&h01, &u0.y, 4);
            memcpy(&h10, &u1.x, 4); memcpy(&h11, &u1.y, 4);
            float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
            float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
            m0.x += w * f00.x; m0.y += w * f00.y; m0.z += w * f01.x; m0.w += w * f01.y;
            m1.x += w * f10.x; m1.y += w * f10.y; m1.z += w * f11.x; m1.w += w * f11.y;
        }

        float4 ab0, ab1;
        if constexpr (ATTN_FP16) {
            const uint2* ao2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(attn_out_raw) + size_t(t) * 2048);
            uint2 u0 = ao2[i0], u1 = ao2[i1];
            __half2 h00, h01, h10, h11;
            memcpy(&h00, &u0.x, 4); memcpy(&h01, &u0.y, 4);
            memcpy(&h10, &u1.x, 4); memcpy(&h11, &u1.y, 4);
            float2 f00 = __half22float2(h00), f01 = __half22float2(h01);
            float2 f10 = __half22float2(h10), f11 = __half22float2(h11);
            ab0 = make_float4(f00.x, f00.y, f01.x, f01.y);
            ab1 = make_float4(f10.x, f10.y, f11.x, f11.y);
        } else {
            const float4* ao4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(attn_out_raw) + size_t(t) * 2048);
            ab0 = ao4[i0]; ab1 = ao4[i1];
        }

        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            float sa = attn_scale_in[size_t(t) * 4 + g];
            float sf = 2.0f / (1.0f + __expf(-lo_inj[size_t(t) * (lr + 4) + lr + g]));

            float4* x4 = reinterpret_cast<float4*>(res_hc + (size_t(t) * 4 + g) * 2048);
            float4 a0 = x4[i0], a1 = x4[i1];
            a0.x = (a0.x + ab0.x * sa) + m0.x * sf;
            a0.y = (a0.y + ab0.y * sa) + m0.y * sf;
            a0.z = (a0.z + ab0.z * sa) + m0.z * sf;
            a0.w = (a0.w + ab0.w * sa) + m0.w * sf;
            a1.x = (a1.x + ab1.x * sa) + m1.x * sf;
            a1.y = (a1.y + ab1.y * sa) + m1.y * sf;
            a1.z = (a1.z + ab1.z * sa) + m1.z * sf;
            a1.w = (a1.w + ab1.w * sa) + m1.w * sf;
            x4[i0] = a0; x4[i1] = a1;

            if constexpr (WRITE_NORM) {
                float ss = a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w
                         + a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w;
                ss = warp_sum32(ss);
                if ((threadIdx.x & 31) == 0) smem[g][threadIdx.x >> 5] = ss;
                __syncthreads();
                float total = smem[g][0] + smem[g][1] + smem[g][2] + smem[g][3]
                            + smem[g][4] + smem[g][5] + smem[g][6] + smem[g][7];
                float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
                const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * 2048);
                uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * 4 + g) * 2048);
                float4 ww0 = w4[i0], ww1 = w4[i1];
                __half2 h00 = __floats2half2_rn(a0.x * inv * ww0.x, a0.y * inv * ww0.y);
                __half2 h01 = __floats2half2_rn(a0.z * inv * ww0.z, a0.w * inv * ww0.w);
                __half2 h10 = __floats2half2_rn(a1.x * inv * ww1.x, a1.y * inv * ww1.y);
                __half2 h11 = __floats2half2_rn(a1.z * inv * ww1.z, a1.w * inv * ww1.w);
                uint2 u0, u1;
                memcpy(&u0.x, &h00, 4); memcpy(&u0.y, &h01, 4);
                memcpy(&u1.x, &h10, 4); memcpy(&u1.y, &h11, 4);
                y16u[i0] = u0; y16u[i1] = u1;
            }
        }
        return;
    }

    int n4 = D >> 2;
    float4 m_arr[4], ab_arr[4];
    int n_it = 0;
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 sh;
        if constexpr (SH_FP16) {
            const uint2* sh2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(sh_out_raw) + size_t(t) * D);
            uint2 u = sh2[i];
            __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            sh = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            const float4* sh4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(sh_out_raw) + size_t(t) * D);
            sh = sh4[i];
        }
        float4 m = make_float4(sh.x * sg, sh.y * sg, sh.z * sg, sh.w * sg);
        for (int slot = 0; slot < top_k; ++slot) {
            int pad = s_pad[slot];
            float w = s_tw[slot];
            const uint2* d2 = reinterpret_cast<const uint2*>(down_pad_fp16 + size_t(pad) * D);
            uint2 u = d2[i];
            __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            m.x += w * f0.x; m.y += w * f0.y; m.z += w * f1.x; m.w += w * f1.y;
        }
        m_arr[n_it] = m;
        if constexpr (ATTN_FP16) {
            const uint2* ao2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(attn_out_raw) + size_t(t) * D);
            uint2 u = ao2[i];
            __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            ab_arr[n_it] = make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            const float4* ao4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(attn_out_raw) + size_t(t) * D);
            ab_arr[n_it] = ao4[i];
        }
        ++n_it;
    }

    #pragma unroll
    for (int g = 0; g < 4; ++g) {
        float sa = attn_scale_in[size_t(t) * 4 + g];
        float sf = 2.0f / (1.0f + __expf(-lo_inj[size_t(t) * (lr + 4) + lr + g]));
        float4* x4 = reinterpret_cast<float4*>(res_hc + (size_t(t) * 4 + g) * D);
        float4 a_arr[4];
        float ss = 0.0f;
        for (int it = 0; it < n_it; ++it) {
            int i = threadIdx.x + it * 256;
            float4 a = x4[i], ab = ab_arr[it], m = m_arr[it];
            a.x = (a.x + ab.x * sa) + m.x * sf;
            a.y = (a.y + ab.y * sa) + m.y * sf;
            a.z = (a.z + ab.z * sa) + m.z * sf;
            a.w = (a.w + ab.w * sa) + m.w * sf;
            x4[i] = a;
            a_arr[it] = a;
            if constexpr (WRITE_NORM) ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
        }
        if constexpr (WRITE_NORM) {
            ss = warp_sum32(ss);
            if ((threadIdx.x & 31) == 0) smem[g][threadIdx.x >> 5] = ss;
            __syncthreads();
            float total = smem[g][0] + smem[g][1] + smem[g][2] + smem[g][3]
                        + smem[g][4] + smem[g][5] + smem[g][6] + smem[g][7];
            float inv = rsqrtf(total / float(D) + eps);
            const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * D);
            uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * 4 + g) * D);
            for (int it = 0; it < n_it; ++it) {
                int i = threadIdx.x + it * 256;
                float4 a = a_arr[it], ww = w4[i];
                __half2 h0 = __floats2half2_rn(a.x * inv * ww.x, a.y * inv * ww.y);
                __half2 h1 = __floats2half2_rn(a.z * inv * ww.z, a.w * inv * ww.w);
                uint2 u; memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
                y16u[i] = u;
            }
        }
    }
}

__global__ void k_grouped_rmsnorm_fp16(
    const float* __restrict__ X, const float* __restrict__ w_norm,
    __half* __restrict__ Y16, int G, float eps, int D = 2048)
{
    int g = blockIdx.x, t = blockIdx.y;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t(t) * G + g) * D);
    const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * D);
    uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * G + g) * D);
    __shared__ float smem[8];
    if (D == 2048) {
        int i0 = threadIdx.x, i1 = threadIdx.x + 256;
        float4 a0 = x4[i0], a1 = x4[i1];
        float ss = a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w
                 + a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w;
        ss = warp_sum32(ss);
        if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
        __syncthreads();
        float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
        float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
        float4 ww0 = w4[i0], ww1 = w4[i1];
        __half2 h00 = __floats2half2_rn(a0.x * inv * ww0.x, a0.y * inv * ww0.y);
        __half2 h01 = __floats2half2_rn(a0.z * inv * ww0.z, a0.w * inv * ww0.w);
        __half2 h10 = __floats2half2_rn(a1.x * inv * ww1.x, a1.y * inv * ww1.y);
        __half2 h11 = __floats2half2_rn(a1.z * inv * ww1.z, a1.w * inv * ww1.w);
        uint2 u0, u1;
        memcpy(&u0.x, &h00, 4); memcpy(&u0.y, &h01, 4);
        memcpy(&u1.x, &h10, 4); memcpy(&u1.y, &h11, 4);
        y16u[i0] = u0; y16u[i1] = u1;
        return;
    }
    int n4 = D >> 2;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 a = x4[i];
        ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
    }
    ss = warp_sum32(ss);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    float total = smem[0] + smem[1] + smem[2] + smem[3] + smem[4] + smem[5] + smem[6] + smem[7];
    float inv = rsqrtf(total / float(D) + eps);
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 a = x4[i], ww = w4[i];
        __half2 h0 = __floats2half2_rn(a.x * inv * ww.x, a.y * inv * ww.y);
        __half2 h1 = __floats2half2_rn(a.z * inv * ww.z, a.w * inv * ww.w);
        uint2 u; memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
        y16u[i] = u;
    }
}

// Fused SiLU + Q8_1 quantize of lo_buf[0..255] + 16-lane half-wave HC Up + Sigmoid + Gated Mean!
// Grid = D/8 = 256 WGs (1024 waves -> 25.6 waves/CU), __expf hardware fast-exp!
template<int MT>
__global__ void k_hc_up_from_lo_inj_mt(
    const uint8_t* __restrict__ W_up, uint32_t type_up, size_t rb_up,
    const float* __restrict__ lo_buf, int lo_stride,
    const float* __restrict__ xn, float* __restrict__ mixed,
    int D, int T)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    __shared__ block_q8_1_act s_lo_q8[MT][8];

    // 4 waves quantize all 8 blocks (256 floats) of SiLU(lo_buf) directly into L1/LDS!
    #pragma unroll
    for (int m = 0; m < MT; ++m) if (m < T) {
        const float* src = lo_buf + size_t(m) * lo_stride;
        float v0 = src[(wave << 5) + lane];
        store_q8_1_lane(s_lo_q8[m][wave], v0 / (1.0f + __expf(-v0)), lane);
        float v1 = src[((wave + 4) << 5) + lane];
        store_q8_1_lane(s_lo_q8[m][wave + 4], v1 / (1.0f + __expf(-v1)), lane);
    }
    __syncthreads();

    int half_w = threadIdx.x >> 4; // 0..7 -> 8 hidden dims/WG (grid = D/8 = 256 WGs -> 1024 waves!)
    int sub_l  = threadIdx.x & 15; // 0..15 -> 2 lanes/block x 8 blocks = K=256 in 1 shot!
    int d = (blockIdx.x << 3) + half_w;
    if (d >= D) return;
    int b = sub_l >> 1; // 0..7
    auto warp_sum16_sub = [](float v) -> float {
        v += __shfl_xor(v, 8, 16);
        v += __shfl_xor(v, 4, 16);
        v += __shfl_xor(v, 2, 16);
        v += __shfl_xor(v, 1, 16);
        return v;
    };
    if (type_up == GGML_HALO_Q8_0) {
        int sub_i = (sub_l & 1) << 4;
        const uint8_t* r0 = W_up + size_t(0 * D + d) * rb_up;
        const uint8_t* r1 = W_up + size_t(1 * D + d) * rb_up;
        const uint8_t* r2 = W_up + size_t(2 * D + d) * rb_up;
        const uint8_t* r3 = W_up + size_t(3 * D + d) * rb_up;
        int qoff = (b << 5) + sub_i;
        int4 w0 = *reinterpret_cast<const int4*>(r0 + qoff);
        int4 w1 = *reinterpret_cast<const int4*>(r1 + qoff);
        int4 w2 = *reinterpret_cast<const int4*>(r2 + qoff);
        int4 w3 = *reinterpret_cast<const int4*>(r3 + qoff);
        float d0 = __half2float(reinterpret_cast<const __half*>(r0 + 256)[b]);
        float d1 = __half2float(reinterpret_cast<const __half*>(r1 + 256)[b]);
        float d2 = __half2float(reinterpret_cast<const __half*>(r2 + 256)[b]);
        float d3 = __half2float(reinterpret_cast<const __half*>(r3 + 256)[b]);
        auto dot16_q8 = [](int4 w, int4 x) -> int32_t {
            int32_t s = __builtin_amdgcn_sudot4(true, w.x, true, x.x, 0, false);
            s = __builtin_amdgcn_sudot4(true, w.y, true, x.y, s, false);
            s = __builtin_amdgcn_sudot4(true, w.z, true, x.z, s, false);
            s = __builtin_amdgcn_sudot4(true, w.w, true, x.w, s, false);
            return s;
        };
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = s_lo_q8[m][b];
            int4 x16; memcpy(&x16, xb.qs + sub_i, 16);
            float dx = xb.d;
            float a0 = warp_sum16_sub(d0 * dx * float(dot16_q8(w0, x16)));
            float a1 = warp_sum16_sub(d1 * dx * float(dot16_q8(w1, x16)));
            float a2 = warp_sum16_sub(d2 * dx * float(dot16_q8(w2, x16)));
            float a3 = warp_sum16_sub(d3 * dx * float(dot16_q8(w3, x16)));
            if (sub_l == 0) {
                size_t base = size_t(m) * 4 * D + d;
                float s = xn[base + 0 * D] / (1.0f + __expf(-a0))
                        + xn[base + 1 * D] / (1.0f + __expf(-a1))
                        + xn[base + 2 * D] / (1.0f + __expf(-a2))
                        + xn[base + 3 * D] / (1.0f + __expf(-a3));
                mixed[size_t(m) * D + d] = s * 0.25f;
            }
        }
    } else {
        int sub_i = (sub_l & 1) << 3;
        const uint8_t* r0 = W_up + size_t(0 * D + d) * rb_up;
        const uint8_t* r1 = W_up + size_t(1 * D + d) * rb_up;
        const uint8_t* r2 = W_up + size_t(2 * D + d) * rb_up;
        const uint8_t* r3 = W_up + size_t(3 * D + d) * rb_up;
        int qoff = (b << 4) + sub_i;
        uint2 q0 = *reinterpret_cast<const uint2*>(r0 + qoff);
        uint2 q1 = *reinterpret_cast<const uint2*>(r1 + qoff);
        uint2 q2 = *reinterpret_cast<const uint2*>(r2 + qoff);
        uint2 q3 = *reinterpret_cast<const uint2*>(r3 + qoff);
        float d0, mq0, d1, mq1, d2, mq2, d3, mq3;
        if (type_up == GGML_HALO_Q4_1 || type_up == GGML_HALO_Q4_1_64) {
            int sb = (type_up == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
            float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + 128)[sb]);
            float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + 128)[sb]);
            float2 s2 = __half22float2(reinterpret_cast<const __half2*>(r2 + 128)[sb]);
            float2 s3 = __half22float2(reinterpret_cast<const __half2*>(r3 + 128)[sb]);
            d0 = s0.x; mq0 = 0.5f * s0.y; d1 = s1.x; mq1 = 0.5f * s1.y;
            d2 = s2.x; mq2 = 0.5f * s2.y; d3 = s3.x; mq3 = 0.5f * s3.y;
        } else {
            int sb = (type_up == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
            d0 = __half2float(reinterpret_cast<const __half*>(r0 + 128)[sb]); mq0 = -4.0f * d0;
            d1 = __half2float(reinterpret_cast<const __half*>(r1 + 128)[sb]); mq1 = -4.0f * d1;
            d2 = __half2float(reinterpret_cast<const __half*>(r2 + 128)[sb]); mq2 = -4.0f * d2;
            d3 = __half2float(reinterpret_cast<const __half*>(r3 + 128)[sb]); mq3 = -4.0f * d3;
        }
        auto dot16_q4 = [](uint2 q, int2 xlo, int2 xhi) -> int32_t {
            int32_t s = __builtin_amdgcn_sudot4(true, int32_t(q.x & 0x0F0F0F0Fu), true, xlo.x, 0, false);
            s = __builtin_amdgcn_sudot4(true, int32_t((q.x >> 4) & 0x0F0F0F0Fu), true, xhi.x, s, false);
            s = __builtin_amdgcn_sudot4(true, int32_t(q.y & 0x0F0F0F0Fu), true, xlo.y, s, false);
            s = __builtin_amdgcn_sudot4(true, int32_t((q.y >> 4) & 0x0F0F0F0Fu), true, xhi.y, s, false);
            return s;
        };
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = s_lo_q8[m][b];
            int2 xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 8); memcpy(&xhi, xb.qs + 16 + sub_i, 8);
            float dx = xb.d, xs = xb.s;
            float a0 = warp_sum16_sub(d0 * dx * float(dot16_q4(q0, xlo, xhi)) + mq0 * xs);
            float a1 = warp_sum16_sub(d1 * dx * float(dot16_q4(q1, xlo, xhi)) + mq1 * xs);
            float a2 = warp_sum16_sub(d2 * dx * float(dot16_q4(q2, xlo, xhi)) + mq2 * xs);
            float a3 = warp_sum16_sub(d3 * dx * float(dot16_q4(q3, xlo, xhi)) + mq3 * xs);
            if (sub_l == 0) {
                size_t base = size_t(m) * 4 * D + d;
                float s = xn[base + 0 * D] / (1.0f + __expf(-a0))
                        + xn[base + 1 * D] / (1.0f + __expf(-a1))
                        + xn[base + 2 * D] / (1.0f + __expf(-a2))
                        + xn[base + 3 * D] / (1.0f + __expf(-a3));
                mixed[size_t(m) * D + d] = s * 0.25f;
            }
        }
    }
}

// Tiny 1-block-per-token SiLU + Q8_1 quantizer for HC low-rank [256 or 320] (eliminates redundant expf() + LDS!)
__global__ void k_hc_lo_silu_q8(
    const float* __restrict__ lo_inj, int lo_stride,
    float* __restrict__ lo_f32, block_q8_1_act* __restrict__ lo_q8, int lr)
{
    int t = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb = lr >> 5;
    int nwaves = blockDim.x >> 5;
    for (int b = wave; b < nb; b += nwaves) {
        int idx = (b << 5) + lane;
        float v = lo_inj[size_t(t) * lo_stride + idx];
        float sv = v / (1.0f + __expf(-v));
        if (lo_f32) lo_f32[size_t(t) * lr + idx] = sv;
        store_q8_1_lane(lo_q8[size_t(t) * nb + b], sv, lane);
    }
}

// Zero-LDS, zero-barrier HC up + sigmoid + multiply xn + mean -> mixed [2048, T]!
// Reads pre-quantized lo_q8 (320B..1.9KB, 100% L1-resident!) with single-iteration uint2 HALO_Q8_0 / HALO_Q4!
template<int MT>
__global__ void k_hc_up_silu_gated_mean_mt(
    const uint8_t* __restrict__ W_up, uint32_t type_up, size_t rb_up,
    const float* __restrict__ lo_f32, const block_q8_1_act* __restrict__ lo_q8,
    const float* __restrict__ xn, float* __restrict__ mixed,
    int D, int hc, int lr, int T)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int d = (blockIdx.x << 2) + wave;
    if (d >= D) return;
    float inv_hc = 1.0f / float(hc);
    if (type_up == GGML_HALO_Q8_0 && hc == 4 && lr == 256) {
        // Single-iteration aligned uint2 (8 weights/lane = ALL 8 blocks in 1 shot, 0 loops, 0 LDS, 0 barriers!)
        int b = lane >> 2, sub_i = (lane & 3) << 3;
        const uint8_t* r0 = W_up + size_t(0 * D + d) * rb_up;
        const uint8_t* r1 = W_up + size_t(1 * D + d) * rb_up;
        const uint8_t* r2 = W_up + size_t(2 * D + d) * rb_up;
        const uint8_t* r3 = W_up + size_t(3 * D + d) * rb_up;
        int qoff = (b << 5) + sub_i;
        int2 w0 = *reinterpret_cast<const int2*>(r0 + qoff);
        int2 w1 = *reinterpret_cast<const int2*>(r1 + qoff);
        int2 w2 = *reinterpret_cast<const int2*>(r2 + qoff);
        int2 w3 = *reinterpret_cast<const int2*>(r3 + qoff);
        float d0 = __half2float(reinterpret_cast<const __half*>(r0 + 256)[b]);
        float d1 = __half2float(reinterpret_cast<const __half*>(r1 + 256)[b]);
        float d2 = __half2float(reinterpret_cast<const __half*>(r2 + 256)[b]);
        float d3 = __half2float(reinterpret_cast<const __half*>(r3 + 256)[b]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = lo_q8[size_t(m) * 8 + b];
            int2 x8; memcpy(&x8, xb.qs + sub_i, 8);
            float dx = xb.d;
            float a0 = warp_sum32(d0 * dx * float(__builtin_amdgcn_sudot4(true, w0.y, true, x8.y, __builtin_amdgcn_sudot4(true, w0.x, true, x8.x, 0, false), false)));
            float a1 = warp_sum32(d1 * dx * float(__builtin_amdgcn_sudot4(true, w1.y, true, x8.y, __builtin_amdgcn_sudot4(true, w1.x, true, x8.x, 0, false), false)));
            float a2 = warp_sum32(d2 * dx * float(__builtin_amdgcn_sudot4(true, w2.y, true, x8.y, __builtin_amdgcn_sudot4(true, w2.x, true, x8.x, 0, false), false)));
            float a3 = warp_sum32(d3 * dx * float(__builtin_amdgcn_sudot4(true, w3.y, true, x8.y, __builtin_amdgcn_sudot4(true, w3.x, true, x8.x, 0, false), false)));
            if (lane == 0) {
                size_t base = size_t(m) * 4 * D + d;
                float s = xn[base + 0 * D] / (1.0f + expf(-a0))
                        + xn[base + 1 * D] / (1.0f + expf(-a1))
                        + xn[base + 2 * D] / (1.0f + expf(-a2))
                        + xn[base + 3 * D] / (1.0f + expf(-a3));
                mixed[size_t(m) * D + d] = s * inv_hc;
            }
        }
    } else if ((type_up == GGML_HALO_Q4_1 || type_up == GGML_HALO_Q4_0 || type_up == GGML_HALO_Q4_1_64 || type_up == GGML_HALO_Q4_0_64) && hc == 4 && lr == 256) {
        int b = lane >> 2, sub_i = (lane & 3) << 2;
        const uint8_t* r0 = W_up + size_t(0 * D + d) * rb_up;
        const uint8_t* r1 = W_up + size_t(1 * D + d) * rb_up;
        const uint8_t* r2 = W_up + size_t(2 * D + d) * rb_up;
        const uint8_t* r3 = W_up + size_t(3 * D + d) * rb_up;
        int qoff = (b << 4) + sub_i;
        uint32_t q0 = *reinterpret_cast<const uint32_t*>(r0 + qoff);
        uint32_t q1 = *reinterpret_cast<const uint32_t*>(r1 + qoff);
        uint32_t q2 = *reinterpret_cast<const uint32_t*>(r2 + qoff);
        uint32_t q3 = *reinterpret_cast<const uint32_t*>(r3 + qoff);
        int32_t ql0 = int32_t(q0 & 0x0F0F0F0Fu), qh0 = int32_t((q0 >> 4) & 0x0F0F0F0Fu);
        int32_t ql1 = int32_t(q1 & 0x0F0F0F0Fu), qh1 = int32_t((q1 >> 4) & 0x0F0F0F0Fu);
        int32_t ql2 = int32_t(q2 & 0x0F0F0F0Fu), qh2 = int32_t((q2 >> 4) & 0x0F0F0F0Fu);
        int32_t ql3 = int32_t(q3 & 0x0F0F0F0Fu), qh3 = int32_t((q3 >> 4) & 0x0F0F0F0Fu);
        float d0, mq0, d1, mq1, d2, mq2, d3, mq3;
        if (type_up == GGML_HALO_Q4_1 || type_up == GGML_HALO_Q4_1_64) {
            int sb = (type_up == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
            float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + 128)[sb]);
            float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + 128)[sb]);
            float2 s2 = __half22float2(reinterpret_cast<const __half2*>(r2 + 128)[sb]);
            float2 s3 = __half22float2(reinterpret_cast<const __half2*>(r3 + 128)[sb]);
            d0 = s0.x; mq0 = 0.25f * s0.y; d1 = s1.x; mq1 = 0.25f * s1.y;
            d2 = s2.x; mq2 = 0.25f * s2.y; d3 = s3.x; mq3 = 0.25f * s3.y;
        } else {
            int sb = (type_up == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
            d0 = __half2float(reinterpret_cast<const __half*>(r0 + 128)[sb]); mq0 = -2.0f * d0;
            d1 = __half2float(reinterpret_cast<const __half*>(r1 + 128)[sb]); mq1 = -2.0f * d1;
            d2 = __half2float(reinterpret_cast<const __half*>(r2 + 128)[sb]); mq2 = -2.0f * d2;
            d3 = __half2float(reinterpret_cast<const __half*>(r3 + 128)[sb]); mq3 = -2.0f * d3;
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& xb = lo_q8[size_t(m) * 8 + b];
            int32_t xlo, xhi;
            memcpy(&xlo, xb.qs + sub_i, 4);
            memcpy(&xhi, xb.qs + 16 + sub_i, 4);
            float dx = xb.d, xs = xb.s;
            float a0 = warp_sum32(d0 * dx * float(__builtin_amdgcn_sudot4(true, qh0, true, xhi, __builtin_amdgcn_sudot4(true, ql0, true, xlo, 0, false), false)) + mq0 * xs);
            float a1 = warp_sum32(d1 * dx * float(__builtin_amdgcn_sudot4(true, qh1, true, xhi, __builtin_amdgcn_sudot4(true, ql1, true, xlo, 0, false), false)) + mq1 * xs);
            float a2 = warp_sum32(d2 * dx * float(__builtin_amdgcn_sudot4(true, qh2, true, xhi, __builtin_amdgcn_sudot4(true, ql2, true, xlo, 0, false), false)) + mq2 * xs);
            float a3 = warp_sum32(d3 * dx * float(__builtin_amdgcn_sudot4(true, qh3, true, xhi, __builtin_amdgcn_sudot4(true, ql3, true, xlo, 0, false), false)) + mq3 * xs);
            if (lane == 0) {
                size_t base = size_t(m) * 4 * D + d;
                float s = xn[base + 0 * D] / (1.0f + expf(-a0))
                        + xn[base + 1 * D] / (1.0f + expf(-a1))
                        + xn[base + 2 * D] / (1.0f + expf(-a2))
                        + xn[base + 3 * D] / (1.0f + expf(-a3));
                mixed[size_t(m) * D + d] = s * inv_hc;
            }
        }
    } else if (type_up == GGML_Q8_0 && hc == 4 && lr == 256) {
        int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
        const block_q8_0* r0 = reinterpret_cast<const block_q8_0*>(W_up + size_t(0 * D + d) * rb_up);
        const block_q8_0* r1 = reinterpret_cast<const block_q8_0*>(W_up + size_t(1 * D + d) * rb_up);
        const block_q8_0* r2 = reinterpret_cast<const block_q8_0*>(W_up + size_t(2 * D + d) * rb_up);
        const block_q8_0* r3 = reinterpret_cast<const block_q8_0*>(W_up + size_t(3 * D + d) * rb_up);
        float g0[MT], g1[MT], g2[MT], g3[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { g0[m] = g1[m] = g2[m] = g3[m] = 0.0f; }
        #pragma unroll
        for (int iter = 0; iter < 2; ++iter) {
            int b = iter * 4 + sub_blk;
            int32_t w0, w1, w2, w3;
            memcpy(&w0, r0[b].qs + sub_i, 4); float dw0 = d_fp16_to_f32(r0[b].d);
            memcpy(&w1, r1[b].qs + sub_i, 4); float dw1 = d_fp16_to_f32(r1[b].d);
            memcpy(&w2, r2[b].qs + sub_i, 4); float dw2 = d_fp16_to_f32(r2[b].d);
            memcpy(&w3, r3[b].qs + sub_i, 4); float dw3 = d_fp16_to_f32(r3[b].d);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = lo_q8[size_t(m) * 8 + b];
                int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                float dx = xb.d;
                g0[m] += dw0 * dx * float(__builtin_amdgcn_sudot4(true, w0, true, x4, 0, false));
                g1[m] += dw1 * dx * float(__builtin_amdgcn_sudot4(true, w1, true, x4, 0, false));
                g2[m] += dw2 * dx * float(__builtin_amdgcn_sudot4(true, w2, true, x4, 0, false));
                g3[m] += dw3 * dx * float(__builtin_amdgcn_sudot4(true, w3, true, x4, 0, false));
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            float a0 = warp_sum32(g0[m]), a1 = warp_sum32(g1[m]), a2 = warp_sum32(g2[m]), a3 = warp_sum32(g3[m]);
            if (lane == 0) {
                size_t base = size_t(m) * 4 * D + d;
                float s = xn[base + 0 * D] / (1.0f + expf(-a0))
                        + xn[base + 1 * D] / (1.0f + expf(-a1))
                        + xn[base + 2 * D] / (1.0f + expf(-a2))
                        + xn[base + 3 * D] / (1.0f + expf(-a3));
                mixed[size_t(m) * D + d] = s * inv_hc;
            }
        }
    } else {
        float sum[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) sum[m] = 0.0f;
        for (int s = 0; s < hc; ++s) {
            float g[MT];
            dot_row_dispatch_mt<MT>(W_up, type_up, rb_up, s * D + d, lo_f32, lo_q8, lr, T, lane, g);
            if (lane == 0) {
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < T) sum[m] += xn[(size_t(m) * hc + s) * D + d] / (1.0f + expf(-g[m]));
                }
            }
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) mixed[size_t(m) * D + d] = sum[m] * inv_hc;
        }
    }
}

__global__ void k_hc_combine_from_loinj(
    float* __restrict__ res_hc, const float* __restrict__ out,
    const float* __restrict__ lo_inj, int D, int hc, int lr, int T)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float o = out[size_t(t) * D + d];
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) {
        float inj = lo_inj[size_t(t) * (lr + hc) + lr + s];
        res_hc[base + s * D] += o * (2.0f / (1.0f + expf(-inj)));
    }
}

__global__ void k_hc_gated_mean(
    const float* __restrict__ xn, const float* __restrict__ gate,
    float* __restrict__ mixed, int D, int hc, int T)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float acc = 0.0f;
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) acc += xn[base + s * D] / (1.0f + expf(-gate[base + s * D]));
    mixed[size_t(t) * D + d] = acc * (1.0f / float(hc));
}

__global__ void k_hc_combine(
    float* __restrict__ res_hc, const float* __restrict__ out,
    const float* __restrict__ inject, int D, int hc, int T)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float o = out[size_t(t) * D + d];
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) res_hc[base + s * D] += o * (2.0f / (1.0f + expf(-inject[size_t(t) * hc + s])));
}

__global__ void k_hc_init(const float* __restrict__ emb, float* __restrict__ res_hc, int D, int hc, int T) {
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float v = emb[size_t(t) * D + d];
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) res_hc[base + s * D] = v;
}

// ============================================================================
// Layer-1 PLE Kernels
// ============================================================================
__global__ void k_ple_gate_and_norm(
    const float* __restrict__ key_in, const float* __restrict__ val_in,
    const float* __restrict__ hidden_in, const float* __restrict__ w_norm_key,
    const float* __restrict__ w_norm_q, const float* __restrict__ w_norm_conv,
    float* __restrict__ gated_out, float* __restrict__ norm_out,
    int D, int hc, float eps)
{
    int s = blockIdx.x, t = blockIdx.y;
    size_t off = (size_t(t) * hc + s) * D;
    const float* k_ptr = key_in + off, *h_ptr = hidden_in + off, *v_ptr = val_in + size_t(t) * D;
    const float* wk = w_norm_key + s * D, *wq = w_norm_q + s * D, *wc = w_norm_conv + s * D;

    __shared__ float smem[16];
    float ssk = 0.0f, ssh = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float kv = k_ptr[i], hv = h_ptr[i]; ssk += kv * kv; ssh += hv * hv; }
    ssk = warp_sum32(ssk); ssh = warp_sum32(ssh);
    if ((threadIdx.x & 31) == 0) { smem[threadIdx.x >> 5] = ssk; smem[8 + (threadIdx.x >> 5)] = ssh; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float tk = 0.0f, th = 0.0f; for (int i = 0; i < 8; ++i) { tk += smem[i]; th += smem[8 + i]; }
        smem[0] = rsqrtf(tk / float(D) + eps); smem[1] = rsqrtf(th / float(D) + eps);
    }
    __syncthreads();
    float inv_k = smem[0], inv_h = smem[1];

    float dot = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) dot += (k_ptr[i] * inv_k * wk[i]) * (h_ptr[i] * inv_h * wq[i]);
    dot = warp_sum32(dot);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = dot;
    __syncthreads();
    if (threadIdx.x == 0) {
        float td = 0.0f; for (int i = 0; i < 8; ++i) td += smem[i];
        float sv = td * rsqrtf(float(D));
        float mag = sqrtf(fmaxf(fabsf(sv), 1e-6f));
        float sgn = (sv > 0.0f) ? 1.0f : ((sv < 0.0f) ? -1.0f : 0.0f);
        smem[0] = 1.0f / (1.0f + expf(-(sgn * mag)));
    }
    __syncthreads();
    float gate = smem[0];

    float ssg = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float g = v_ptr[i] * gate; gated_out[off + i] = g; ssg += g * g; }
    ssg = warp_sum32(ssg);
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ssg;
    __syncthreads();
    if (threadIdx.x == 0) {
        float tg = 0.0f; for (int i = 0; i < 8; ++i) tg += smem[i];
        smem[0] = rsqrtf(tg / float(D) + eps);
    }
    __syncthreads();
    float inv_g = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) norm_out[off + i] = gated_out[off + i] * inv_g * wc[i];
}

__global__ void k_commit_snapshot_ptrs(StateSlot* slots, int n_slots, int acc_idx) {
    int i = threadIdx.x;
    if (i < n_slots) {
        float* tmp = slots[i].cur;
        slots[i].cur = slots[i].snap[acc_idx];
        slots[i].snap[acc_idx] = tmp;
    }
}

__global__ void k_copy_f32(const float* __restrict__ src, float* __restrict__ dst, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];
}

// Supports zero-copy per-step conv state snapshots via device StateSlot (HIP Graph friendly!)
__global__ void k_ple_dilated_conv_add(
    float* __restrict__ hidden, const float* __restrict__ gated,
    const float* __restrict__ norm_in, const float* __restrict__ conv_w,
    const StateSlot* __restrict__ slot, bool save_snaps, int C, int T)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float* conv_state = slot->cur;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1];
    float w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) h[k] = conv_state[c * 9 + k];
    for (int t = 0; t < T; ++t) {
        float x_cur = norm_in[size_t(t) * C + c];
        float acc = w0 * h[0] + w1 * h[3] + w2 * h[6] + w3 * x_cur;
        hidden[size_t(t) * C + c] += gated[size_t(t) * C + c] + (acc / (1.0f + expf(-acc)));
        #pragma unroll
        for (int k = 0; k < 8; ++k) h[k] = h[k + 1];
        h[8] = x_cur;
        if (save_snaps) {
            float* dst = slot->snap[t] + c * 9;
            #pragma unroll
            for (int k = 0; k < 9; ++k) dst[k] = h[k];
        }
    }
    if (!save_snaps) {
        #pragma unroll
        for (int k = 0; k < 9; ++k) conv_state[c * 9 + k] = h[k];
    }
}

// ============================================================================
// Gated DeltaNet Kernels (fused conv1d+silu+L2norm+gates & norm+gate+Q8_1!)
// ============================================================================
// Grid: 32+n_vh heads (0..15=Q, 16..31=K, 32..32+n_vh-1=V), Block: 128 threads/head!
__global__ void k_gdn_conv_l2_gates(
    const float* __restrict__ qkvz, const float* __restrict__ conv_w,
    const float* __restrict__ ba, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    const StateSlot* __restrict__ slot, bool save_snaps,
    float* __restrict__ qkv_conv, float* __restrict__ beta_out, float* __restrict__ gate_out,
    int T, float eps, int n_vh = 32)
{
    int h = blockIdx.x, i = threadIdx.x;
    int c = h * 128 + i;
    int qkv_dim  = 4096 + n_vh * 128;
    int qkvz_dim = 4096 + n_vh * 256;
    float* conv_state = slot->cur;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[c * 3 + 0], h1 = conv_state[c * 3 + 1], h2 = conv_state[c * 3 + 2];
    __shared__ float smem[2][4];

    for (int t = 0; t < T; ++t) {
        float x = qkvz[size_t(t) * qkvz_dim + c];
        float v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        float sv = v / (1.0f + __expf(-v));
        h0 = h1; h1 = h2; h2 = x;
        if (save_snaps) {
            float* dst = slot->snap[t] + c * 3;
            dst[0] = h0; dst[1] = h1; dst[2] = h2;
        }
        if (h < 32) {
            int sb = t & 1;
            float ss = warp_sum32(sv * sv);
            if ((i & 31) == 0) smem[sb][i >> 5] = ss;
            __syncthreads();
            float inv = rsqrtf(fmaxf(smem[sb][0] + smem[sb][1] + smem[sb][2] + smem[sb][3], eps * eps));
            qkv_conv[size_t(t) * qkv_dim + c] = sv * inv;
        } else {
            qkv_conv[size_t(t) * qkv_dim + c] = sv;
        }
        if (h < n_vh && i == 0) {
            float b_raw = ba[size_t(t) * (2 * n_vh) + h];
            float a_raw = ba[size_t(t) * (2 * n_vh) + n_vh + h] + ssm_dt[h];
            float sp = (a_raw > 20.0f) ? a_raw : log1pf(expf(a_raw));
            beta_out[size_t(t) * n_vh + h] = 1.0f / (1.0f + expf(-b_raw));
            gate_out[size_t(t) * n_vh + h] = sp * ssm_a[h];
        }
    }
    if (!save_snaps) {
        conv_state[c * 3 + 0] = h0; conv_state[c * 3 + 1] = h1; conv_state[c * 3 + 2] = h2;
    }
}

// Fast pure Conv1d + SiLU prefill kernel reading FP16 qkvz_fp16 directly (HALF the DRAM read!):
// Grid: dim3(32+n_vh, (T+31)/32), Block: 128.
__global__ void k_gdn_conv_silu_prefill_fp16(
    const __half* __restrict__ qkvz_fp16, const float* __restrict__ conv_w,
    const StateSlot* __restrict__ slot, __half* __restrict__ qkv_conv_fp16, int T, int n_vh = 32)
{
    int c = blockIdx.x * 128 + threadIdx.x;
    int t0 = blockIdx.y * 32;
    if (t0 >= T) return;
    int t1 = min(T, t0 + 32);
    int qkv_dim  = 4096 + n_vh * 128;
    int qkvz_dim = 4096 + n_vh * 256;
    const float* conv_state = slot->cur;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    auto get_prev = [&](int k) -> float {
        return (k >= 0) ? __half2float(qkvz_fp16[size_t(k) * qkvz_dim + c]) : conv_state[c * 3 + (k + 3)];
    };
    float h0 = get_prev(t0 - 3), h1 = get_prev(t0 - 2), h2 = get_prev(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        float x = __half2float(qkvz_fp16[size_t(t) * qkvz_dim + c]);
        float v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        h0 = h1; h1 = h2; h2 = x;
        qkv_conv_fp16[size_t(t) * qkv_dim + c] = __float2half_rn(v / (1.0f + __expf(-v)));
    }
}

__global__ void k_gdn_conv_state_save_fp16(const __half* __restrict__ qkvz_fp16, const StateSlot* __restrict__ slot, int T, int n_vh = 32) {
    int c = blockIdx.x * 128 + threadIdx.x;
    int qkvz_dim = 4096 + n_vh * 256;
    float* conv_state = slot->cur;
    conv_state[c * 3 + 0] = __half2float(qkvz_fp16[size_t(T - 3) * qkvz_dim + c]);
    conv_state[c * 3 + 1] = __half2float(qkvz_fp16[size_t(T - 2) * qkvz_dim + c]);
    conv_state[c * 3 + 2] = __half2float(qkvz_fp16[size_t(T - 1) * qkvz_dim + c]);
}

// Fast pure Conv1d + SiLU prefill kernel (NO L2 norm, NO barriers, NO beta/gate writes!):
// Grid: dim3(32+n_vh, (T+31)/32), Block: 128 (1 thread per channel, 32 consecutive tokens).
__global__ void k_gdn_conv_silu_prefill(
    const float* __restrict__ qkvz, const float* __restrict__ conv_w,
    const StateSlot* __restrict__ slot, float* __restrict__ qkv_conv, int T, int n_vh = 32)
{
    int c = blockIdx.x * 128 + threadIdx.x;
    int t0 = blockIdx.y * 32;
    if (t0 >= T) return;
    int t1 = min(T, t0 + 32);
    int qkv_dim  = 4096 + n_vh * 128;
    int qkvz_dim = 4096 + n_vh * 256;
    const float* conv_state = slot->cur;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    auto get_prev = [&](int k) -> float {
        return (k >= 0) ? qkvz[size_t(k) * qkvz_dim + c] : conv_state[c * 3 + (k + 3)];
    };
    float h0 = get_prev(t0 - 3), h1 = get_prev(t0 - 2), h2 = get_prev(t0 - 1);
    for (int t = t0; t < t1; ++t) {
        float x = qkvz[size_t(t) * qkvz_dim + c];
        float v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        h0 = h1; h1 = h2; h2 = x;
        qkv_conv[size_t(t) * qkv_dim + c] = v / (1.0f + __expf(-v));
    }
}

// Parallel Prefill GDN Conv1d + L2-Norm + Gates: dim3(32+n_vh, (T+15)/16), block=128
__global__ void k_gdn_conv_l2_gates_prefill(
    const float* __restrict__ qkvz, const float* __restrict__ conv_w,
    const float* __restrict__ ba, const float* __restrict__ ssm_dt, const float* __restrict__ ssm_a,
    const StateSlot* __restrict__ slot,
    float* __restrict__ qkv_conv, float* __restrict__ beta_out, float* __restrict__ gate_out,
    int T, float eps, int n_vh = 32)
{
    int h = blockIdx.x, i = threadIdx.x;
    int t0 = blockIdx.y * 16;
    if (t0 >= T) return;
    int t1 = min(T, t0 + 16);
    int c = h * 128 + i;
    int qkv_dim  = 4096 + n_vh * 128;
    int qkvz_dim = 4096 + n_vh * 256;
    const float* conv_state = slot->cur;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    auto get_prev = [&](int k) -> float {
        return (k >= 0) ? qkvz[size_t(k) * qkvz_dim + c] : conv_state[c * 3 + (k + 3)];
    };
    float h0 = get_prev(t0 - 3), h1 = get_prev(t0 - 2), h2 = get_prev(t0 - 1);
    __shared__ float smem[4];

    for (int t = t0; t < t1; ++t) {
        float x = qkvz[size_t(t) * qkvz_dim + c];
        float v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        float sv = v / (1.0f + __expf(-v));
        h0 = h1; h1 = h2; h2 = x;
        if (h < 32) {
            float ss = warp_sum32(sv * sv);
            if ((i & 31) == 0) smem[i >> 5] = ss;
            __syncthreads();
            if (i == 0) smem[0] = rsqrtf(fmaxf(smem[0] + smem[1] + smem[2] + smem[3], eps * eps));
            __syncthreads();
            qkv_conv[size_t(t) * qkv_dim + c] = sv * smem[0];
        } else {
            qkv_conv[size_t(t) * qkv_dim + c] = sv;
        }
        if (h < n_vh && i == 0) {
            float b_raw = ba[size_t(t) * (2 * n_vh) + h];
            float a_raw = ba[size_t(t) * (2 * n_vh) + n_vh + h] + ssm_dt[h];
            float sp = (a_raw > 20.0f) ? a_raw : log1pf(expf(a_raw));
            beta_out[size_t(t) * n_vh + h] = 1.0f / (1.0f + expf(-b_raw));
            gate_out[size_t(t) * n_vh + h] = sp * ssm_a[h];
        }
    }
}

__global__ void k_gdn_conv_state_save(const float* __restrict__ qkvz, const StateSlot* __restrict__ slot, int T, int n_vh = 32) {
    int c = blockIdx.x * 128 + threadIdx.x;
    int qkvz_dim = 4096 + n_vh * 256;
    float* conv_state = slot->cur;
    conv_state[c * 3 + 0] = qkvz[size_t(T - 3) * qkvz_dim + c];
    conv_state[c * 3 + 1] = qkvz[size_t(T - 2) * qkvz_dim + c];
    conv_state[c * 3 + 2] = qkvz[size_t(T - 1) * qkvz_dim + c];
}

// 100% COALESCED 16-VGPR GDN Recurrence: dim3(n_vh, 8), block=128 (4 waves)!
// Thread i (0..127) owns column i across 16 consecutive rows -> contiguous 512B bursts, 2 barriers/tok!
__global__ void k_gdn_recurrent(
    const float* __restrict__ qkv_conv, const float* __restrict__ beta_in,
    const float* __restrict__ gate_in, const StateSlot* __restrict__ slot,
    bool save_snaps, float* __restrict__ out_all, int T, int n_vh = 32)
{
    int hv = blockIdx.x, blk_r = blockIdx.y, hk = hv & 15;
    int i = threadIdx.x, wave = i >> 5, lane = i & 31;
    int j0 = blk_r * 16;
    int qkv_dim = 4096 + n_vh * 128;
    int z_dim   = n_vh * 128;
    float* S_base = slot->cur + size_t(hv * 128 + j0) * 128;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = S_base[size_t(r) * 128 + i];

    __shared__ float smem_k[2][16][4], smem_o[2][16][4];
    __shared__ float s_v[2][16];
    const float q_scale = 0.08838834764831845f;

    for (int t = 0; t < T; ++t) {
        int sb = t & 1;
        const float* base = qkv_conv + size_t(t) * qkv_dim;
        float q_i = base[hk * 128 + i];
        float k_i = base[2048 + hk * 128 + i];
        if (i < 16) s_v[sb][i] = base[4096 + hv * 128 + j0 + i];
        float decay = expf(gate_in[size_t(t) * n_vh + hv]);
        float beta  = beta_in[size_t(t) * n_vh + hv];

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] *= decay;
            float p = warp_sum32(s_reg[r] * k_i);
            if (lane == 0) smem_k[sb][r][wave] = p;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float dot_k = smem_k[sb][r][0] + smem_k[sb][r][1] + smem_k[sb][r][2] + smem_k[sb][r][3];
            float delta = (s_v[sb][r] - dot_k) * beta;
            s_reg[r] += k_i * delta;
            float po = warp_sum32(s_reg[r] * q_i);
            if (lane == 0) smem_o[sb][r][wave] = po;
        }
        __syncthreads();

        if (i < 16) {
            out_all[size_t(t) * z_dim + hv * 128 + j0 + i] =
                (smem_o[sb][i][0] + smem_o[sb][i][1] + smem_o[sb][i][2] + smem_o[sb][i][3]) * q_scale;
        }
        if (save_snaps && (t == 0 || t == T - 1)) {
            float* snap_base = slot->snap[(t == 0) ? 0 : 1] + size_t(hv * 128 + j0) * 128;
            #pragma unroll
            for (int r = 0; r < 16; ++r) snap_base[size_t(r) * 128 + i] = s_reg[r];
        }
    }
    if (!save_snaps) {
        #pragma unroll
        for (int r = 0; r < 16; ++r) S_base[size_t(r) * 128 + i] = s_reg[r];
    }
}

// Batched exact FP32 GDN middle-step replay from snap[0] -> cur (1 <= acc_idx <= T-2).
// Grid: dim3(n_vh, 8, n_recr), Block: 128. Only invoked on partial middle acceptance.
__global__ void k_gdn_replay_mid(
    const float* __restrict__ qkv_all, const float* __restrict__ beta_all,
    const float* __restrict__ gate_all, const StateSlot* __restrict__ ssm_slots,
    int acc_idx, int max_snap, int n_vh = 32)
{
    int hv = blockIdx.x, blk_r = blockIdx.y, gi = blockIdx.z, hk = hv & 15;
    int i = threadIdx.x, wave = i >> 5, lane = i & 31;
    int j0 = blk_r * 16;
    int qkv_dim = 4096 + n_vh * 128;
    const StateSlot& slot = ssm_slots[gi];
    const float* S0_base = slot.snap[0] + size_t(hv * 128 + j0) * 128;
    float*       S_dst   = slot.cur     + size_t(hv * 128 + j0) * 128;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = S0_base[size_t(r) * 128 + i];

    __shared__ float smem_k[16][4];
    __shared__ float s_v[16];

    const float* qkv_g  = qkv_all  + size_t(gi) * max_snap * qkv_dim;
    const float* beta_g = beta_all + size_t(gi) * max_snap * n_vh;
    const float* gate_g = gate_all + size_t(gi) * max_snap * n_vh;

    for (int t = 1; t <= acc_idx; ++t) {
        const float* base = qkv_g + size_t(t) * qkv_dim;
        float k_i = base[2048 + hk * 128 + i];
        if (i < 16) s_v[i] = base[4096 + hv * 128 + j0 + i];
        float decay = expf(gate_g[size_t(t) * n_vh + hv]);
        float beta  = beta_g[size_t(t) * n_vh + hv];

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] *= decay;
            float p = warp_sum32(s_reg[r] * k_i);
            if (lane == 0) smem_k[r][wave] = p;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float dot_k = smem_k[r][0] + smem_k[r][1] + smem_k[r][2] + smem_k[r][3];
            float delta = (s_v[r] - dot_k) * beta;
            s_reg[r] += k_i * delta;
        }
        if (t < acc_idx) __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) S_dst[size_t(r) * 128 + i] = s_reg[r];
}

// ============================================================================
// Chunkwise WY WMMA-FP16 Gated DeltaNet Kernels (C=64, ~5x faster than SGEMM, FP32 state!)
// ============================================================================
__global__ void k_gdn_chunk_prep_fp16(
    const float* __restrict__ qkv_conv, const float* __restrict__ beta_in,
    const float* __restrict__ gate_in,
    __half* __restrict__ Q_raw, __half* __restrict__ K_raw,
    __half* __restrict__ Q_dec, __half* __restrict__ K_bg,
    __half* __restrict__ V_beta, __half* __restrict__ K_end,
    float* __restrict__ G_cum, float* __restrict__ g_end_out, int n_chunks, int n_vh = 32)
{
    int hv = blockIdx.x, c = blockIdx.y, hk = hv & 15, i = threadIdx.x;
    int qkv_dim = 4096 + n_vh * 128;
    __shared__ float s_g[64], s_b[64];
    if (i < 64) {
        int t = c * 64 + i;
        s_g[i] = gate_in[size_t(t) * n_vh + hv];
        s_b[i] = beta_in[size_t(t) * n_vh + hv];
    }
    __syncthreads();
    if (i == 0) {
        float acc = 0.0f;
        for (int k = 0; k < 64; ++k) { acc += s_g[k]; s_g[k] = acc; }
        g_end_out[size_t(c) * n_vh + hv] = expf(acc);
    }
    __syncthreads();
    float g_last = s_g[63];
    if (i < 64) G_cum[(size_t(c) * n_vh + hv) * 64 + i] = s_g[i];

    size_t ch_off = (size_t(c) * n_vh + hv) * (64 * 128);
    for (int r = 0; r < 64; ++r) {
        int t = c * 64 + r;
        const float* base = qkv_conv + size_t(t) * qkv_dim;
        float qv = base[hk * 128 + i];
        float kv = base[2048 + hk * 128 + i];
        float vv = base[4096 + hv * 128 + i];
        float er = expf(s_g[r]);
        float br = s_b[r];
        float ek = expf(g_last - s_g[r]);
        size_t off = ch_off + size_t(r) * 128 + i;
        Q_raw[off]  = __float2half(qv);
        K_raw[off]  = __float2half(kv);
        Q_dec[off]  = __float2half(qv * er);
        K_bg[off]   = __float2half(kv * (br * er));
        V_beta[off] = __float2half(vv * br);
        K_end[off]  = __float2half(kv * ek);
    }
}

__global__ void k_gdn_chunk_invert_and_mask_fp16(
    const __half* __restrict__ KK, const __half* __restrict__ QK,
    const float* __restrict__ beta_in, const float* __restrict__ G_cum,
    __half* __restrict__ M_out, __half* __restrict__ Attn_out, int n_vh = 32)
{
    int hv = blockIdx.x, c = blockIdx.y, j = threadIdx.x;
    size_t mat_off = (size_t(c) * n_vh + hv) * (64 * 64);
    const __half* kk = KK + mat_off;
    const __half* qk = QK + mat_off;
    __half* mo = M_out + mat_off;
    __half* ao = Attn_out + mat_off;

    __shared__ float sG[64], sB[64], sA[64][64], sM[64][64];
    sG[j] = G_cum[(size_t(c) * n_vh + hv) * 64 + j];
    sB[j] = beta_in[size_t(c * 64 + j) * n_vh + hv];
    __syncthreads();

    for (int i = 0; i < 64; ++i) {
        if (j < i) {
            float dec = expf(sG[i] - sG[j]);
            sA[i][j] = sB[i] * dec * __half2float(kk[i * 64 + j]);
            ao[i * 64 + j] = __float2half(dec * __half2float(qk[i * 64 + j]));
        } else if (j == i) {
            sA[i][j] = 0.0f;
            ao[i * 64 + j] = qk[i * 64 + j];
        } else {
            sA[i][j] = 0.0f;
            ao[i * 64 + j] = __float2half(0.0f);
        }
        sM[i][j] = (i == j) ? 1.0f : 0.0f;
    }
    __syncthreads();

    for (int i = 1; i < 64; ++i) {
        if (j < i) {
            float sum = 0.0f;
            for (int k = j; k < i; ++k) sum += sA[i][k] * sM[k][j];
            sM[i][j] = -sum;
        }
        __syncthreads();
    }
    for (int i = 0; i < 64; ++i) mo[i * 64 + j] = __float2half(sM[i][j]);
}

// Convert FP32 state S -> FP16 S_fp16 (for WMMA GEMMs) AND also update FP32 S = g_end*S + dS_fp16!
__global__ void k_gdn_state_to_fp16(const StateSlot* __restrict__ slot, __half* __restrict__ S_fp16, int n_vh = 32) {
    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx < n_vh * 128 * 128) {
        float4 v = *reinterpret_cast<const float4*>(slot->cur + idx);
        __half2* d2 = reinterpret_cast<__half2*>(S_fp16 + idx);
        d2[0] = __floats2half2_rn(v.x, v.y);
        d2[1] = __floats2half2_rn(v.z, v.w);
    }
}

__global__ void k_gdn_state_update_and_fp16(
    const StateSlot* __restrict__ slot, const __half* __restrict__ dS_fp16,
    const float* __restrict__ g_end_c, __half* __restrict__ S_fp16)
{
    int hv = blockIdx.y;
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < 128 * 128 / 4) {
        float sc = g_end_c[hv];
        size_t off4 = size_t(hv) * (128 * 128 / 4) + idx;
        float4* sp = reinterpret_cast<float4*>(slot->cur);
        const __half2* dp = reinterpret_cast<const __half2*>(dS_fp16) + off4 * 2;
        float2 d0 = __half22float2(dp[0]), d1 = __half22float2(dp[1]);
        float4 v = sp[off4];
        v.x = v.x * sc + d0.x; v.y = v.y * sc + d0.y;
        v.z = v.z * sc + d1.x; v.w = v.w * sc + d1.y;
        sp[off4] = v;
        __half2* hp = reinterpret_cast<__half2*>(S_fp16) + off4 * 2;
        hp[0] = __floats2half2_rn(v.x, v.y);
        hp[1] = __floats2half2_rn(v.z, v.w);
    }
}

__global__ void k_gdn_unpack_out_fp16(const __half* __restrict__ O_chunks, float* __restrict__ out_all, int n_chunks, int n_vh = 32) {
    int i = threadIdx.x, r = blockIdx.x, hv = blockIdx.y, c = blockIdx.z;
    int t = c * 64 + r;
    int z_dim = n_vh * 128;
    out_all[size_t(t) * z_dim + hv * 128 + i] = __half2float(O_chunks[((size_t(c) * n_vh + hv) * 64 + r) * 128 + i]);
}

// Fused GDN RMSNorm + Sigmoid Gate + optional Q8_1 quantization of output (single barrier!)
__global__ void k_gdn_norm_gate_q8(
    float* __restrict__ out_all, block_q8_1_act* __restrict__ out_q8,
    const float* __restrict__ qkvz, const float* __restrict__ w_norm, float eps, int n_vh = 32)
{
    int hv = blockIdx.x, t = blockIdx.y, i = threadIdx.x;
    int wave = i >> 5, lane = i & 31;
    int z_dim    = n_vh * 128;
    int qkv_dim  = 4096 + z_dim;
    int qkvz_dim = 4096 + 2 * z_dim;
    float* y = out_all + size_t(t) * z_dim + hv * 128;
    float v = y[i];
    float ss = warp_sum32(v * v);
    __shared__ float smem[4];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    float inv = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 128.0f) + eps);
    float z = qkvz[size_t(t) * qkvz_dim + qkv_dim + hv * 128 + i];
    float val = (v * inv * w_norm[i]) / (1.0f + __expf(-z));
    y[i] = val;
    if (out_q8) store_q8_1_lane(out_q8[size_t(t) * (n_vh * 4) + hv * 4 + wave], val, lane);
}

// ============================================================================
// QSA Kernels (support device-side d_pos0 for HIP Graph capture!)
// ============================================================================
template<typename QT = float>
__global__ void k_qsa_qk_norm_rope_store(
    const QT* __restrict__ q_full, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ w_qnorm,
    const float* __restrict__ w_knorm, float* __restrict__ q_out,
    float* __restrict__ gate_out, __half* __restrict__ k_cache,
    __half* __restrict__ v_cache, const int32_t* __restrict__ d_pos0, int pos0_imm, float freq_base, float eps, int n_qh = 16)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x, pos = pos0 + t;
    int q_dim = n_qh * 256, qfull_dim = n_qh * 512;
    __shared__ float smem[256], rbuf[8];
    if (b < n_qh) {
        const QT* qsrc = q_full + size_t(t) * qfull_dim + b * 512;
        float qv;
        if constexpr (std::is_same_v<QT, __half>) qv = __half2float(qsrc[i]);
        else                                      qv = qsrc[i];
        if (gate_out) {
            float gv;
            if constexpr (std::is_same_v<QT, __half>) gv = __half2float(qsrc[256 + i]);
            else                                      gv = qsrc[256 + i];
            gate_out[size_t(t) * q_dim + b * 256 + i] = gv;
        }
        float ss = warp_sum32(qv * qv);
        if ((i & 31) == 0) rbuf[i >> 5] = ss;
        __syncthreads();
        if (i == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += rbuf[w]; rbuf[0] = rsqrtf(tot / 256.0f + eps); }
        __syncthreads();
        smem[i] = qv * rbuf[0] * w_qnorm[i];
        __syncthreads();
        float res = smem[i];
        if (i < 64) {
            int p = i & 31;
            float theta = float(pos) * powf(freq_base, -2.0f * float(p) / 64.0f);
            float c = cosf(theta), s = sinf(theta);
            res = (i < 32) ? (smem[p] * c - smem[p + 32] * s) : (smem[p] * s + smem[p + 32] * c);
        }
        q_out[size_t(t) * q_dim + b * 256 + i] = res;
    } else {
        int hk = b - n_qh;
        const float* ksrc = k_in + size_t(t) * 512 + hk * 256;
        const float* vsrc = v_in + size_t(t) * 512 + hk * 256;
        float kv = ksrc[i];
        float ss = warp_sum32(kv * kv);
        if ((i & 31) == 0) rbuf[i >> 5] = ss;
        __syncthreads();
        if (i == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += rbuf[w]; rbuf[0] = rsqrtf(tot / 256.0f + eps); }
        __syncthreads();
        smem[i] = kv * rbuf[0] * w_knorm[i];
        __syncthreads();
        float res = smem[i];
        if (i < 64) {
            int p = i & 31;
            float theta = float(pos) * powf(freq_base, -2.0f * float(p) / 64.0f);
            float c = cosf(theta), s = sinf(theta);
            res = (i < 32) ? (smem[p] * c - smem[p + 32] * s) : (smem[p] * s + smem[p + 32] * c);
        }
        size_t dst_off = (size_t(pos) * 2 + hk) * 256 + i;
        k_cache[dst_off] = __float2half(res);
        v_cache[dst_off] = __float2half(vsrc[i]);
    }
}

// Per-32-element Q8_0 KV cache store (47% less KV RAM & bandwidth vs FP16, cosine > 0.99995!)
template<typename QT = float>
__global__ void k_qsa_qk_norm_rope_store_q8(
    const QT* __restrict__ q_full, const float* __restrict__ k_in,
    const float* __restrict__ v_in, const float* __restrict__ w_qnorm,
    const float* __restrict__ w_knorm, float* __restrict__ q_out,
    float* __restrict__ gate_out,
    int8_t* __restrict__ k_q8, __half* __restrict__ k_sc,
    int8_t* __restrict__ v_q8, __half* __restrict__ v_sc,
    const int32_t* __restrict__ d_pos0, int pos0_imm, float freq_base, float eps, int n_qh = 16)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int b = blockIdx.x, t = blockIdx.y, i = threadIdx.x, pos = pos0 + t;
    int q_dim = n_qh * 256, qfull_dim = n_qh * 512;
    __shared__ float smem[256], rbuf[8];
    if (b < n_qh) {
        const QT* qsrc = q_full + size_t(t) * qfull_dim + b * 512;
        float qv;
        if constexpr (std::is_same_v<QT, __half>) qv = __half2float(qsrc[i]);
        else                                      qv = qsrc[i];
        if (gate_out) {
            float gv;
            if constexpr (std::is_same_v<QT, __half>) gv = __half2float(qsrc[256 + i]);
            else                                      gv = qsrc[256 + i];
            gate_out[size_t(t) * q_dim + b * 256 + i] = gv;
        }
        float ss = warp_sum32(qv * qv);
        if ((i & 31) == 0) rbuf[i >> 5] = ss;
        __syncthreads();
        if (i == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += rbuf[w]; rbuf[0] = rsqrtf(tot / 256.0f + eps); }
        __syncthreads();
        smem[i] = qv * rbuf[0] * w_qnorm[i];
        __syncthreads();
        float res = smem[i];
        if (i < 64) {
            int p = i & 31;
            float theta = float(pos) * powf(freq_base, -2.0f * float(p) / 64.0f);
            float c = cosf(theta), s = sinf(theta);
            res = (i < 32) ? (smem[p] * c - smem[p + 32] * s) : (smem[p] * s + smem[p + 32] * c);
        }
        q_out[size_t(t) * q_dim + b * 256 + i] = res;
    } else {
        int hk = b - n_qh;
        const float* ksrc = k_in + size_t(t) * 512 + hk * 256;
        const float* vsrc = v_in + size_t(t) * 512 + hk * 256;
        float kv = ksrc[i];
        float ss = warp_sum32(kv * kv);
        if ((i & 31) == 0) rbuf[i >> 5] = ss;
        __syncthreads();
        if (i == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += rbuf[w]; rbuf[0] = rsqrtf(tot / 256.0f + eps); }
        __syncthreads();
        smem[i] = kv * rbuf[0] * w_knorm[i];
        __syncthreads();
        float res = smem[i];
        if (i < 64) {
            int p = i & 31;
            float theta = float(pos) * powf(freq_base, -2.0f * float(p) / 64.0f);
            float c = cosf(theta), s = sinf(theta);
            res = (i < 32) ? (smem[p] * c - smem[p + 32] * s) : (smem[p] * s + smem[p + 32] * c);
        }
        float vv = vsrc[i];
        int w = i >> 5, lane = i & 31;
        float kamax = __shfl(warp_max32(fabsf(res)), 0, 32);
        float kd = kamax * (1.0f / 127.0f);
        float kid = (kd > 0.0f) ? (1.0f / kd) : 0.0f;
        int kq = max(-127, min(127, __float2int_rn(res * kid)));

        float vamax = __shfl(warp_max32(fabsf(vv)), 0, 32);
        float vd = vamax * (1.0f / 127.0f);
        float vid = (vd > 0.0f) ? (1.0f / vd) : 0.0f;
        int vq = max(-127, min(127, __float2int_rn(vv * vid)));

        size_t head_idx = size_t(pos) * 2 + hk;
        k_q8[head_idx * 256 + i] = static_cast<int8_t>(kq);
        v_q8[head_idx * 256 + i] = static_cast<int8_t>(vq);
        if (lane == 0) {
            k_sc[head_idx * 8 + w] = __float2half(kd);
            v_sc[head_idx * 8 + w] = __float2half(vd);
        }
    }
}

__global__ void k_qsa_idx_store_and_pool(const float* __restrict__ k_raw, float* __restrict__ idx_raw_cache, const int32_t* __restrict__ d_pos0, int pos0_imm, int T) {
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int t = blockIdx.x, i = threadIdx.x;
    if (t < T) idx_raw_cache[size_t(pos0 + t) * 128 + i] = k_raw[size_t(t) * 128 + i];
}

__global__ void k_qsa_idx_build_pools(
    const float* __restrict__ idx_raw_cache, const float* __restrict__ w_knorm,
    float* __restrict__ idx_pool_cache, const int32_t* __restrict__ d_pos0, int pos0_imm, int T, float freq_base, float eps)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int pool_start = pos0 / 4;
    int n_new_pools = (pos0 + T) / 4 - pool_start;
    int p = pool_start + blockIdx.x, i = threadIdx.x;
    if (blockIdx.x >= n_new_pools) return;
    int base_pos = p * 4;
    float mean = 0.25f * (
        idx_raw_cache[size_t(base_pos + 0) * 128 + i] + idx_raw_cache[size_t(base_pos + 1) * 128 + i] +
        idx_raw_cache[size_t(base_pos + 2) * 128 + i] + idx_raw_cache[size_t(base_pos + 3) * 128 + i]);
    float ss = warp_sum32(mean * mean);
    __shared__ float smem[128], rbuf[4];
    if ((i & 31) == 0) rbuf[i >> 5] = ss;
    __syncthreads();
    if (i == 0) rbuf[0] = rsqrtf((rbuf[0] + rbuf[1] + rbuf[2] + rbuf[3]) / 128.0f + eps);
    __syncthreads();
    smem[i] = mean * rbuf[0] * w_knorm[i];
    __syncthreads();
    float res = smem[i];
    if (i < 64) {
        int q = i & 31;
        float theta = float(base_pos) * powf(freq_base, -2.0f * float(q) / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        res = (i < 32) ? (smem[q] * c - smem[q + 32] * s) : (smem[q] * s + smem[q + 32] * c);
    }
    idx_pool_cache[size_t(p) * 128 + i] = res;
}

__global__ void k_qsa_idx_q_norm_rope(
    float* __restrict__ q_idx, const float* __restrict__ w_qnorm, const int32_t* __restrict__ d_pos0, int pos0_imm, float freq_base, float eps)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x, pos = pos0 + t;
    float* qp = q_idx + size_t(t) * 512 + h * 128;
    float v = qp[i];
    float ss = warp_sum32(v * v);
    __shared__ float smem[128], rbuf[4];
    if ((i & 31) == 0) rbuf[i >> 5] = ss;
    __syncthreads();
    if (i == 0) rbuf[0] = rsqrtf((rbuf[0] + rbuf[1] + rbuf[2] + rbuf[3]) / 128.0f + eps);
    __syncthreads();
    smem[i] = v * rbuf[0] * w_qnorm[i];
    __syncthreads();
    float res = smem[i];
    if (i < 64) {
        int q = i & 31;
        float theta = float(pos) * powf(freq_base, -2.0f * float(q) / 64.0f);
        float c = cosf(theta), s = sinf(theta);
        res = (i < 32) ? (smem[q] * c - smem[q + 32] * s) : (smem[q] * s + smem[q + 32] * c);
    }
    qp[i] = res;
}

__global__ void k_qsa_idx_score(
    const float* __restrict__ q_idx, const float* __restrict__ idx_pool_cache,
    float* __restrict__ scores, const int32_t* __restrict__ d_pos0, int pos0_imm, int T, int score_stride)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int n_pool = (pos0 + T) / 4;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int p = (blockIdx.x << 2) + wave, t = blockIdx.y;
    if (p >= n_pool) return;
    if (p * 4 + 3 > pos0 + t) { if (lane == 0) scores[size_t(t) * score_stride + p] = -1e30f; return; }
    const float* kp = idx_pool_cache + size_t(p) * 128;
    const float* qp = q_idx + size_t(t) * 512;
    float total = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        float dot = 0.0f;
        #pragma unroll
        for (int k = lane; k < 128; k += 32) dot += qp[h * 128 + k] * kp[k];
        dot = warp_sum32(dot);
        if (lane == 0 && dot > 0.0f) total += dot;
    }
    if (lane == 0) scores[size_t(t) * score_stride + p] = total * 0.08838834764831845f;
}

__global__ void k_qsa_select_top512_pools(
    const float* __restrict__ scores, int32_t* __restrict__ top_pools, int score_stride, const int32_t* __restrict__ d_pos0, int pos0_imm)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int t = blockIdx.x, tid = threadIdx.x;
    const float* sc = scores + size_t(t) * score_stride;
    int32_t* out = top_pools + size_t(t) * 512;
    int vis_pools = (pos0 + t + 1) / 4;
    if (vis_pools <= 512) { for (int i = tid; i < 512; i += blockDim.x) out[i] = (i < vis_pools) ? i : -1; return; }
    __shared__ float s_min[8], s_max[8], lo, hi;
    __shared__ int cnt, s_hist[256], s_above;
    float lmin = 1e30f, lmax = -1e30f;
    for (int i = tid; i < vis_pools; i += blockDim.x) { float v = sc[i]; if (v < lmin) lmin = v; if (v > lmax) lmax = v; }
    for (int off = 16; off > 0; off >>= 1) { lmin = fminf(lmin, __shfl_down(lmin, off, 32)); lmax = fmaxf(lmax, __shfl_down(lmax, off, 32)); }
    if ((tid & 31) == 0) { s_min[tid >> 5] = lmin; s_max[tid >> 5] = lmax; }
    __syncthreads();
    if (tid == 0) { float gmin = 1e30f, gmax = -1e30f; for (int w = 0; w < 8; ++w) { gmin = fminf(gmin, s_min[w]); gmax = fmaxf(gmax, s_max[w]); } lo = gmin; hi = gmax; }
    __syncthreads();
    // 2 passes of 256-bin histogram narrow [lo, hi] by ~7,225x before 10 binary search steps (12 vs 26 passes!)
    for (int hp = 0; hp < 2; ++hp) {
        float span = hi - lo;
        if (span <= 1e-6f) break;
        s_hist[tid] = 0;
        if (tid == 0) s_above = 0;
        __syncthreads();
        float inv_span = 256.0f / span;
        for (int i = tid; i < vis_pools; i += blockDim.x) {
            float v = sc[i];
            if (v > hi) atomicAdd(&s_above, 1);
            else if (v >= lo) {
                int b = int((v - lo) * inv_span);
                if (b < 0) b = 0; else if (b > 255) b = 255;
                atomicAdd(&s_hist[b], 1);
            }
        }
        __syncthreads();
        if (tid == 0) {
            int acc = s_above;
            int b_cut = 0;
            for (int b = 255; b >= 0; --b) {
                acc += s_hist[b];
                if (acc >= 512) { b_cut = b; break; }
            }
            float step = span / 256.0f;
            float nlo = lo + float(max(0, b_cut - 1)) * step;
            float nhi = lo + float(min(256, b_cut + 2)) * step;
            lo = nlo; hi = nhi;
        }
        __syncthreads();
    }
    for (int iter = 0; iter < 12; ++iter) {
        if (tid == 0) cnt = 0;
        __syncthreads();
        float mid = 0.5f * (lo + hi);
        int local_gt = 0;
        for (int i = tid; i < vis_pools; i += blockDim.x) if (sc[i] > mid) local_gt++;
        local_gt = int(warp_sum32(float(local_gt)));
        if ((tid & 31) == 0 && local_gt > 0) atomicAdd(&cnt, local_gt);
        __syncthreads();
        if (tid == 0) { if (cnt >= 512) lo = mid; else hi = mid; }
        __syncthreads();
    }
    float thresh = hi;
    if (tid == 0) cnt = 0;
    __syncthreads();
    __shared__ int s_wcnt[8], s_woff[8];
    int wave = tid >> 5, lane = tid & 31;
    uint32_t lo_mask = (1u << lane) - 1u;
    // Strictly-ascending ballot-scan emit (0 atomicAdd contention + lockstep L2/MALL locality in sparse Flash2!)
    for (int base = 0; base < vis_pools; base += 256) {
        int cur_cnt = cnt;
        if (cur_cnt >= 512) break;
        int i = base + tid;
        bool hit = (i < vis_pools) && (sc[i] > thresh);
        uint32_t m32 = uint32_t(__ballot(hit));
        if (lane == 0) s_wcnt[wave] = __popc(m32);
        __syncthreads();
        if (tid == 0) {
            int acc = 0;
            for (int w = 0; w < 8; ++w) { s_woff[w] = acc; acc += s_wcnt[w]; }
            cnt = cur_cnt + acc;
        }
        __syncthreads();
        if (hit) {
            int pos = cur_cnt + s_woff[wave] + __popc(m32 & lo_mask);
            if (pos < 512) out[pos] = i;
        }
        __syncthreads();
    }
    if (cnt < 512) {
        for (int base = 0; base < vis_pools; base += 256) {
            int cur_cnt = cnt;
            if (cur_cnt >= 512) break;
            int i = base + tid;
            bool hit = (i < vis_pools) && (sc[i] <= thresh && sc[i] >= lo - 1e-6f);
            uint32_t m32 = uint32_t(__ballot(hit));
            if (lane == 0) s_wcnt[wave] = __popc(m32);
            __syncthreads();
            if (tid == 0) {
                int acc = 0;
                for (int w = 0; w < 8; ++w) { s_woff[w] = acc; acc += s_wcnt[w]; }
                cnt = cur_cnt + acc;
            }
            __syncthreads();
            if (hit) {
                int pos = cur_cnt + s_woff[wave] + __popc(m32 & lo_mask);
                if (pos < 512) out[pos] = i;
            }
            __syncthreads();
        }
    }
    __syncthreads();
    for (int i = tid; i < 512; i += blockDim.x) if (i >= cnt) out[i] = -1;
}

// Dense QSA Tensor-Core Prefill Helpers + GQA Sparse Attention (8x less KV DRAM traffic!)
__global__ void k_qsa_pack_q_fp16(const float* __restrict__ q_in, __half* __restrict__ q_out, int T, int n_qh = 16) {
    // q_in: [T, n_qh, 256] -> q_out: [n_qh, T, 256] (head-major for strided-batched GEMM!)
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y, h = blockIdx.z;
    if (d < 256 && t < T) {
        q_out[(size_t(h) * T + t) * 256 + d] = __float2half(q_in[(size_t(t) * n_qh + h) * 256 + d]);
    }
}

__global__ void k_qsa_pack_kv_fp16(
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    __half* __restrict__ k_out, __half* __restrict__ v_out, int kv_len)
{
    // k_cache: [kv_len, 2, 256] -> k_out: [2, kv_len, 256]
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int pos = blockIdx.y, hk = blockIdx.z;
    if (d < 256 && pos < kv_len) {
        size_t src = (size_t(pos) * 2 + hk) * 256 + d;
        size_t dst = (size_t(hk) * kv_len + pos) * 256 + d;
        k_out[dst] = k_cache[src];
        v_out[dst] = v_cache[src];
    }
}

// 1-pass register-cached causal softmax on S_fp16 [8, T, kv_len] (kv_len <= 2048 -> 8 elems/thread in regs!)
__global__ void k_qsa_causal_softmax_fp16(__half* __restrict__ S, int kv_len, int pos0, int T) {
    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    __half* row = S + (size_t(h) * T + t) * kv_len;
    int max_k = pos0 + t;
    __shared__ float rbuf[8];
    float reg[8];
    float lmax = -1e30f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int k = r * 256 + tid;
        if (k <= max_k) { float v = __half2float(row[k]); reg[r] = v; lmax = fmaxf(lmax, v); }
        else reg[r] = -1e30f;
    }
    lmax = warp_max32(lmax);
    if ((tid & 31) == 0) rbuf[tid >> 5] = lmax;
    __syncthreads();
    if (tid == 0) { float g = rbuf[0]; for (int w = 1; w < 8; ++w) g = fmaxf(g, rbuf[w]); rbuf[0] = g; }
    __syncthreads();
    float gmax = rbuf[0];

    float lsum = 0.0f;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int k = r * 256 + tid;
        if (k <= max_k) { float e = expf(reg[r] - gmax); reg[r] = e; lsum += e; }
        else reg[r] = 0.0f;
    }
    lsum = warp_sum32(lsum);
    if ((tid & 31) == 0) rbuf[tid >> 5] = lsum;
    __syncthreads();
    if (tid == 0) { float g = 0.0f; for (int w = 0; w < 8; ++w) g += rbuf[w]; rbuf[0] = 1.0f / g; }
    __syncthreads();
    float inv = rbuf[0];
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        int k = r * 256 + tid;
        if (k < kv_len) row[k] = __float2half(reg[r] * inv);
    }
}

// Unpack O_fp16 [gqa, T, 256] for KV-head group hk + apply sigmoid gate -> out_buf [T, n_qh, 256] FP32
__global__ void k_qsa_unpack_gate_f32(
    const __half* __restrict__ O_fp16, const float* __restrict__ gate_in,
    float* __restrict__ out_buf, int hk, int T, int n_qh = 16)
{
    int d = threadIdx.x, h_loc = blockIdx.x, t = blockIdx.y;
    int gqa = n_qh >> 1;
    int h = hk * gqa + h_loc;
    int q_dim = n_qh * 256;
    float o = __half2float(O_fp16[(size_t(h_loc) * T + t) * 256 + d]);
    float g = gate_in[size_t(t) * q_dim + h * 256 + d];
    out_buf[size_t(t) * q_dim + h * 256 + d] = o / (1.0f + expf(-g));
}

// GQA Sparse Attention: 1 block per (hk, g_blk, t), 8 waves = up to 8 Q-heads sharing 1 KV load into LDS!
// Supports gqa=8 (n_qh=16, grid.x=2) and gqa=12 (n_qh=24, grid.x=4)!
__global__ void k_qsa_sparse_gqa8(
    const float* __restrict__ q_in, const float* __restrict__ gate_in,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const int32_t* __restrict__ top_pools, float* __restrict__ out_buf,
    block_q8_1_act* __restrict__ out_q8,
    const int32_t* __restrict__ d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1;
    int g_blks = (gqa + 7) >> 3;
    int hk = blockIdx.x / g_blks, t = blockIdx.y;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int h_loc = (blockIdx.x % g_blks) * 8 + wave;
    bool active = (h_loc < gqa);
    int h = hk * gqa + (active ? h_loc : 0);
    int q_dim = n_qh * 256;
    int pos = pos0 + t;

    float q_r[8], acc_r[8];
    const float* qp = q_in + size_t(t) * q_dim + h * 256;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { q_r[r] = qp[r * 32 + lane] * 0.0625f; acc_r[r] = 0.0f; }
    float m_i = -1e30f, l_i = 0.0f;

    __shared__ __half sK[4][256];
    __shared__ __half sV[4][256];

    auto attend_pool4 = [&](int c0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t o = (size_t(c0 + j) * 2 + hk) * 256 + tid;
            sK[j][tid] = k_cache[o];
            sV[j][tid] = v_cache[o];
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            float qv = q_r[r];
            s0 += qv * __half2float(sK[0][idx]);
            s1 += qv * __half2float(sK[1][idx]);
            s2 += qv * __half2float(sK[2][idx]);
            s3 += qv * __half2float(sK[3][idx]);
        }
        s0 = __shfl(warp_sum32(s0), 0, 32);
        s1 = __shfl(warp_sum32(s1), 0, 32);
        s2 = __shfl(warp_sum32(s2), 0, 32);
        s3 = __shfl(warp_sum32(s3), 0, 32);
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            acc_r[r] = acc_r[r] * alpha
                     + p0 * __half2float(sV[0][idx]) + p1 * __half2float(sV[1][idx])
                     + p2 * __half2float(sV[2][idx]) + p3 * __half2float(sV[3][idx]);
        }
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
        __syncthreads();
    };
    auto attend_one = [&](int cell) {
        size_t o = (size_t(cell) * 2 + hk) * 256 + tid;
        sK[0][tid] = k_cache[o];
        sV[0][tid] = v_cache[o];
        __syncthreads();
        float s0 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s0 += q_r[r] * __half2float(sK[0][r * 32 + lane]);
        s0 = __shfl(warp_sum32(s0), 0, 32);
        float m_new = fmaxf(m_i, s0);
        float alpha = expf(m_i - m_new), p0 = expf(s0 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc_r[r] = acc_r[r] * alpha + p0 * __half2float(sV[0][r * 32 + lane]);
        l_i = l_i * alpha + p0;
        m_i = m_new;
        __syncthreads();
    };

    if (!use_sparse || pos < 2048) {
        int n_full = (pos + 1) / 4;
        for (int b = 0; b < n_full; ++b) attend_pool4(b * 4);
        for (int cell = n_full * 4; cell <= pos; ++cell) attend_one(cell);
    } else {
        const int32_t* tp = top_pools + size_t(t) * 512;
        for (int b = 0; b < 512; ++b) { int pid = tp[b]; if (pid >= 0) attend_pool4(pid * 4); }
        int tail_start = ((pos + 1) / 4) * 4;
        for (int cell = tail_start; cell <= pos; ++cell) attend_one(cell);
    }

    if (active) {
        float inv_l = 1.0f / l_i;
        const float* gp = gate_in + size_t(t) * q_dim + h * 256;
        float* op = out_buf + size_t(t) * q_dim + h * 256;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            float val = (acc_r[r] * inv_l) / (1.0f + expf(-gp[idx]));
            op[idx] = val;
            if (out_q8) store_q8_1_lane(out_q8[size_t(t) * (n_qh * 8) + h * 8 + r], val, lane);
        }
    }
}

// Flash-Decoding 16-Way Split-KV GQA QSA Attention!
// Grid: dim3(2 * ((n_qh/2 + 7)/8), NS, T)
template<int NS>
__global__ void k_qsa_sparse_gqa8_split(
    const float* __restrict__ q_in,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const int32_t* __restrict__ top_pools,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const int32_t* __restrict__ d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1;
    int g_blks = (gqa + 7) >> 3;
    int hk = blockIdx.x / g_blks, sp = blockIdx.y, t = blockIdx.z;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int h_loc = (blockIdx.x % g_blks) * 8 + wave;
    bool active = (h_loc < gqa);
    int h = hk * gqa + (active ? h_loc : 0);
    int q_dim = n_qh * 256;
    int pos = pos0 + t;

    float q_r[8], acc_r[8];
    const float* qp = q_in + size_t(t) * q_dim + h * 256;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { q_r[r] = qp[r * 32 + lane] * 0.0625f; acc_r[r] = 0.0f; }
    float m_i = -1e30f, l_i = 0.0f;

    __shared__ __half sK[4][256];
    __shared__ __half sV[4][256];

    auto attend_pool4 = [&](int c0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t o = (size_t(c0 + j) * 2 + hk) * 256 + tid;
            sK[j][tid] = k_cache[o];
            sV[j][tid] = v_cache[o];
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            float qv = q_r[r];
            s0 += qv * __half2float(sK[0][idx]);
            s1 += qv * __half2float(sK[1][idx]);
            s2 += qv * __half2float(sK[2][idx]);
            s3 += qv * __half2float(sK[3][idx]);
        }
        s0 = __shfl(warp_sum32(s0), 0, 32);
        s1 = __shfl(warp_sum32(s1), 0, 32);
        s2 = __shfl(warp_sum32(s2), 0, 32);
        s3 = __shfl(warp_sum32(s3), 0, 32);
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            acc_r[r] = acc_r[r] * alpha
                     + p0 * __half2float(sV[0][idx]) + p1 * __half2float(sV[1][idx])
                     + p2 * __half2float(sV[2][idx]) + p3 * __half2float(sV[3][idx]);
        }
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
        __syncthreads();
    };
    auto attend_one = [&](int cell) {
        size_t o = (size_t(cell) * 2 + hk) * 256 + tid;
        sK[0][tid] = k_cache[o];
        sV[0][tid] = v_cache[o];
        __syncthreads();
        float s0 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s0 += q_r[r] * __half2float(sK[0][r * 32 + lane]);
        s0 = __shfl(warp_sum32(s0), 0, 32);
        float m_new = fmaxf(m_i, s0);
        float alpha = expf(m_i - m_new), p0 = expf(s0 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc_r[r] = acc_r[r] * alpha + p0 * __half2float(sV[0][r * 32 + lane]);
        l_i = l_i * alpha + p0;
        m_i = m_new;
        __syncthreads();
    };

    if (!use_sparse || pos < 2048) {
        int n_full = (pos + 1) / 4;
        int chunk = (n_full + NS - 1) / NS;
        int b0 = sp * chunk, b1 = min(n_full, b0 + chunk);
        for (int b = b0; b < b1; ++b) attend_pool4(b * 4);
        if (sp == 0) {
            for (int cell = n_full * 4; cell <= pos; ++cell) attend_one(cell);
        }
    } else {
        const int32_t* tp = top_pools + size_t(t) * 512;
        constexpr int CH = 512 / NS;
        int b0 = sp * CH, b1 = b0 + CH;
        for (int b = b0; b < b1; ++b) { int pid = tp[b]; if (pid >= 0) attend_pool4(pid * 4); }
        if (sp == 0) {
            int tail_start = ((pos + 1) / 4) * 4;
            for (int cell = tail_start; cell <= pos; ++cell) attend_one(cell);
        }
    }

    if (active) {
        size_t slot_id = (size_t(t) * n_qh + h) * NS + sp;
        if (lane == 0) {
            part_ml[slot_id * 2 + 0] = m_i;
            part_ml[slot_id * 2 + 1] = l_i;
        }
        if (l_i > 0.0f) {
            float* po = part_o + slot_id * 256;
            #pragma unroll
            for (int r = 0; r < 8; ++r) po[r * 32 + lane] = acc_r[r];
        }
    }
}

// Q8_0 KV Cache variant of GQA Sparse Attention (47% less KV bandwidth!)
__global__ void k_qsa_sparse_gqa8_q8(
    const float* __restrict__ q_in, const float* __restrict__ gate_in,
    const int8_t* __restrict__ k_q8, const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8, const __half* __restrict__ v_sc,
    const int32_t* __restrict__ top_pools, float* __restrict__ out_buf,
    block_q8_1_act* __restrict__ out_q8,
    const int32_t* __restrict__ d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1;
    int g_blks = (gqa + 7) >> 3;
    int hk = blockIdx.x / g_blks, t = blockIdx.y;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int h_loc = (blockIdx.x % g_blks) * 8 + wave;
    bool active = (h_loc < gqa);
    int h = hk * gqa + (active ? h_loc : 0);
    int q_dim = n_qh * 256;
    int pos = pos0 + t;

    float q_r[8], acc_r[8];
    const float* qp = q_in + size_t(t) * q_dim + h * 256;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { q_r[r] = qp[r * 32 + lane] * 0.0625f; acc_r[r] = 0.0f; }
    float m_i = -1e30f, l_i = 0.0f;

    __shared__ float sK[4][256];
    __shared__ float sV[4][256];
    int sc_g = tid >> 5;

    auto attend_pool4 = [&](int c0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t hidx = size_t(c0 + j) * 2 + hk;
            sK[j][tid] = float(k_q8[hidx * 256 + tid]) * __half2float(k_sc[hidx * 8 + sc_g]);
            sV[j][tid] = float(v_q8[hidx * 256 + tid]) * __half2float(v_sc[hidx * 8 + sc_g]);
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            float qv = q_r[r];
            s0 += qv * sK[0][idx];
            s1 += qv * sK[1][idx];
            s2 += qv * sK[2][idx];
            s3 += qv * sK[3][idx];
        }
        s0 = __shfl(warp_sum32(s0), 0, 32);
        s1 = __shfl(warp_sum32(s1), 0, 32);
        s2 = __shfl(warp_sum32(s2), 0, 32);
        s3 = __shfl(warp_sum32(s3), 0, 32);
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            acc_r[r] = acc_r[r] * alpha + p0 * sV[0][idx] + p1 * sV[1][idx] + p2 * sV[2][idx] + p3 * sV[3][idx];
        }
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
        __syncthreads();
    };
    auto attend_one = [&](int cell) {
        size_t hidx = size_t(cell) * 2 + hk;
        sK[0][tid] = float(k_q8[hidx * 256 + tid]) * __half2float(k_sc[hidx * 8 + sc_g]);
        sV[0][tid] = float(v_q8[hidx * 256 + tid]) * __half2float(v_sc[hidx * 8 + sc_g]);
        __syncthreads();
        float s0 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s0 += q_r[r] * sK[0][r * 32 + lane];
        s0 = __shfl(warp_sum32(s0), 0, 32);
        float m_new = fmaxf(m_i, s0);
        float alpha = expf(m_i - m_new), p0 = expf(s0 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc_r[r] = acc_r[r] * alpha + p0 * sV[0][r * 32 + lane];
        l_i = l_i * alpha + p0;
        m_i = m_new;
        __syncthreads();
    };

    if (!use_sparse || pos < 2048) {
        int n_full = (pos + 1) / 4;
        for (int b = 0; b < n_full; ++b) attend_pool4(b * 4);
        for (int cell = n_full * 4; cell <= pos; ++cell) attend_one(cell);
    } else {
        const int32_t* tp = top_pools + size_t(t) * 512;
        for (int b = 0; b < 512; ++b) { int pid = tp[b]; if (pid >= 0) attend_pool4(pid * 4); }
        int tail_start = ((pos + 1) / 4) * 4;
        for (int cell = tail_start; cell <= pos; ++cell) attend_one(cell);
    }

    if (active) {
        float inv_l = 1.0f / l_i;
        const float* gp = gate_in + size_t(t) * q_dim + h * 256;
        float* op = out_buf + size_t(t) * q_dim + h * 256;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            float val = (acc_r[r] * inv_l) / (1.0f + expf(-gp[idx]));
            op[idx] = val;
            if (out_q8) store_q8_1_lane(out_q8[size_t(t) * (n_qh * 8) + h * 8 + r], val, lane);
        }
    }
}

template<int NS>
__global__ void k_qsa_sparse_gqa8_split_q8(
    const float* __restrict__ q_in,
    const int8_t* __restrict__ k_q8, const __half* __restrict__ k_sc,
    const int8_t* __restrict__ v_q8, const __half* __restrict__ v_sc,
    const int32_t* __restrict__ top_pools,
    float* __restrict__ part_o, float* __restrict__ part_ml,
    const int32_t* __restrict__ d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1;
    int g_blks = (gqa + 7) >> 3;
    int hk = blockIdx.x / g_blks, sp = blockIdx.y, t = blockIdx.z;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int h_loc = (blockIdx.x % g_blks) * 8 + wave;
    bool active = (h_loc < gqa);
    int h = hk * gqa + (active ? h_loc : 0);
    int q_dim = n_qh * 256;
    int pos = pos0 + t;

    float q_r[8], acc_r[8];
    const float* qp = q_in + size_t(t) * q_dim + h * 256;
    #pragma unroll
    for (int r = 0; r < 8; ++r) { q_r[r] = qp[r * 32 + lane] * 0.0625f; acc_r[r] = 0.0f; }
    float m_i = -1e30f, l_i = 0.0f;

    __shared__ float sK[4][256];
    __shared__ float sV[4][256];
    int sc_g = tid >> 5;

    auto attend_pool4 = [&](int c0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t hidx = size_t(c0 + j) * 2 + hk;
            sK[j][tid] = float(k_q8[hidx * 256 + tid]) * __half2float(k_sc[hidx * 8 + sc_g]);
            sV[j][tid] = float(v_q8[hidx * 256 + tid]) * __half2float(v_sc[hidx * 8 + sc_g]);
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            float qv = q_r[r];
            s0 += qv * sK[0][idx];
            s1 += qv * sK[1][idx];
            s2 += qv * sK[2][idx];
            s3 += qv * sK[3][idx];
        }
        s0 = __shfl(warp_sum32(s0), 0, 32);
        s1 = __shfl(warp_sum32(s1), 0, 32);
        s2 = __shfl(warp_sum32(s2), 0, 32);
        s3 = __shfl(warp_sum32(s3), 0, 32);
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane;
            acc_r[r] = acc_r[r] * alpha + p0 * sV[0][idx] + p1 * sV[1][idx] + p2 * sV[2][idx] + p3 * sV[3][idx];
        }
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
        __syncthreads();
    };
    auto attend_one = [&](int cell) {
        size_t hidx = size_t(cell) * 2 + hk;
        sK[0][tid] = float(k_q8[hidx * 256 + tid]) * __half2float(k_sc[hidx * 8 + sc_g]);
        sV[0][tid] = float(v_q8[hidx * 256 + tid]) * __half2float(v_sc[hidx * 8 + sc_g]);
        __syncthreads();
        float s0 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) s0 += q_r[r] * sK[0][r * 32 + lane];
        s0 = __shfl(warp_sum32(s0), 0, 32);
        float m_new = fmaxf(m_i, s0);
        float alpha = expf(m_i - m_new), p0 = expf(s0 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) acc_r[r] = acc_r[r] * alpha + p0 * sV[0][r * 32 + lane];
        l_i = l_i * alpha + p0;
        m_i = m_new;
        __syncthreads();
    };

    if (!use_sparse || pos < 2048) {
        int n_full = (pos + 1) / 4;
        int chunk = (n_full + NS - 1) / NS;
        int b0 = sp * chunk, b1 = min(n_full, b0 + chunk);
        for (int b = b0; b < b1; ++b) attend_pool4(b * 4);
        if (sp == 0) {
            for (int cell = n_full * 4; cell <= pos; ++cell) attend_one(cell);
        }
    } else {
        const int32_t* tp = top_pools + size_t(t) * 512;
        constexpr int CH = 512 / NS;
        int b0 = sp * CH, b1 = b0 + CH;
        for (int b = b0; b < b1; ++b) { int pid = tp[b]; if (pid >= 0) attend_pool4(pid * 4); }
        if (sp == 0) {
            int tail_start = ((pos + 1) / 4) * 4;
            for (int cell = tail_start; cell <= pos; ++cell) attend_one(cell);
        }
    }

    if (active) {
        size_t slot_id = (size_t(t) * n_qh + h) * NS + sp;
        if (lane == 0) {
            part_ml[slot_id * 2 + 0] = m_i;
            part_ml[slot_id * 2 + 1] = l_i;
        }
        if (l_i > 0.0f) {
            float* po = part_o + slot_id * 256;
            #pragma unroll
            for (int r = 0; r < 8; ++r) po[r * 32 + lane] = acc_r[r];
        }
    }
}

template<int NS>
__global__ void k_qsa_gqa8_reduce(
    const float* __restrict__ part_o, const float* __restrict__ part_ml,
    const float* __restrict__ gate_in, float* __restrict__ out_buf,
    block_q8_1_act* __restrict__ out_q8, int n_qh = 16)
{
    int h = blockIdx.x, t = blockIdx.y;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    size_t base = (size_t(t) * n_qh + h) * NS;
    float m_arr[NS], l_arr[NS];
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        m_arr[s] = part_ml[(base + s) * 2 + 0];
        l_arr[s] = part_ml[(base + s) * 2 + 1];
        if (l_arr[s] > 0.0f) m_max = fmaxf(m_max, m_arr[s]);
    }
    float acc = 0.0f, l_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        if (l_arr[s] > 0.0f) {
            float w = expf(m_arr[s] - m_max);
            l_tot += w * l_arr[s];
            acc += w * part_o[(base + s) * 256 + tid];
        }
    }
    size_t o_idx = size_t(t) * (n_qh * 256) + h * 256 + tid;
    float val = (acc / l_tot) / (1.0f + expf(-gate_in[o_idx]));
    out_buf[o_idx] = val;
    if (out_q8) store_q8_1_lane(out_q8[size_t(t) * (n_qh * 8) + h * 8 + wave], val, lane);
}

__global__ void k_qsa_attn_and_gate(
    const float* __restrict__ q_in, const float* __restrict__ gate_in,
    const __half* __restrict__ k_cache, const __half* __restrict__ v_cache,
    const int32_t* __restrict__ top_pools, float* __restrict__ out_buf,
    block_q8_1_act* __restrict__ out_q8,
    const int32_t* __restrict__ d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16)
{
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1;
    int q_dim = n_qh * 256;
    int h = blockIdx.x, hk = h / gqa, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
    float q_d = q_in[size_t(t) * q_dim + h * 256 + d] * 0.0625f;
    __shared__ float rbuf[4][8];
    float m_i = -1e30f, l_i = 0.0f, acc = 0.0f;

    auto attend_4 = [&](int c0) {
        size_t o0 = (size_t(c0 + 0) * 2 + hk) * 256 + d;
        size_t o1 = (size_t(c0 + 1) * 2 + hk) * 256 + d;
        size_t o2 = (size_t(c0 + 2) * 2 + hk) * 256 + d;
        size_t o3 = (size_t(c0 + 3) * 2 + hk) * 256 + d;
        float d0 = warp_sum32(q_d * __half2float(k_cache[o0]));
        float d1 = warp_sum32(q_d * __half2float(k_cache[o1]));
        float d2 = warp_sum32(q_d * __half2float(k_cache[o2]));
        float d3 = warp_sum32(q_d * __half2float(k_cache[o3]));
        if ((d & 31) == 0) { int w = d >> 5; rbuf[0][w] = d0; rbuf[1][w] = d1; rbuf[2][w] = d2; rbuf[3][w] = d3; }
        __syncthreads();
        float s0 = rbuf[0][0]+rbuf[0][1]+rbuf[0][2]+rbuf[0][3]+rbuf[0][4]+rbuf[0][5]+rbuf[0][6]+rbuf[0][7];
        float s1 = rbuf[1][0]+rbuf[1][1]+rbuf[1][2]+rbuf[1][3]+rbuf[1][4]+rbuf[1][5]+rbuf[1][6]+rbuf[1][7];
        float s2 = rbuf[2][0]+rbuf[2][1]+rbuf[2][2]+rbuf[2][3]+rbuf[2][4]+rbuf[2][5]+rbuf[2][6]+rbuf[2][7];
        float s3 = rbuf[3][0]+rbuf[3][1]+rbuf[3][2]+rbuf[3][3]+rbuf[3][4]+rbuf[3][5]+rbuf[3][6]+rbuf[3][7];
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        acc = acc * alpha + p0 * __half2float(v_cache[o0]) + p1 * __half2float(v_cache[o1])
                          + p2 * __half2float(v_cache[o2]) + p3 * __half2float(v_cache[o3]);
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
    };
    auto attend_1 = [&](int cell) {
        size_t o = (size_t(cell) * 2 + hk) * 256 + d;
        float dot = warp_sum32(q_d * __half2float(k_cache[o]));
        if ((d & 31) == 0) rbuf[0][d >> 5] = dot;
        __syncthreads();
        float s = rbuf[0][0]+rbuf[0][1]+rbuf[0][2]+rbuf[0][3]+rbuf[0][4]+rbuf[0][5]+rbuf[0][6]+rbuf[0][7];
        float m_new = fmaxf(m_i, s);
        float alpha = expf(m_i - m_new), p = expf(s - m_new);
        acc = acc * alpha + p * __half2float(v_cache[o]);
        l_i = l_i * alpha + p;
        m_i = m_new;
    };

    if (!use_sparse || pos < 2048) {
        int n_full = (pos + 1) / 4;
        for (int b = 0; b < n_full; ++b) attend_4(b * 4);
        for (int cell = n_full * 4; cell <= pos; ++cell) attend_1(cell);
    } else {
        const int32_t* tp = top_pools + size_t(t) * 512;
        for (int b = 0; b < 512; ++b) { int pool_id = tp[b]; if (pool_id >= 0) attend_4(pool_id * 4); }
        int tail_start = ((pos + 1) / 4) * 4;
        for (int cell = tail_start; cell <= pos; ++cell) attend_1(cell);
    }
    float g = gate_in[size_t(t) * q_dim + h * 256 + d];
    float val = (acc / l_i) / (1.0f + expf(-g));
    out_buf[size_t(t) * q_dim + h * 256 + d] = val;
    if (out_q8) {
        int wave = d >> 5, lane = d & 31;
        store_q8_1_lane(out_q8[size_t(t) * (n_qh * 8) + h * 8 + wave], val, lane);
    }
}

// ============================================================================
// MoE Router + Decode (fast coalesced Q4_K/Q5_K + sudot4 Q8_0!) + Prefill hipBLASLt
// ============================================================================
// Zero-barrier single-wave32 Top-K Softmax Router (32 lanes x (N_EXP/32) experts/lane, 0 barriers, 0 LDS!)
template<typename XT = float, int N_EXP = 256, int TOP_K = 8>
__global__ void k_moe_top8_softmax(
    const float* __restrict__ logits, const XT* __restrict__ X,
    const float* __restrict__ W_sh_gate, int32_t* __restrict__ top_idx,
    float* __restrict__ top_w, float* __restrict__ sh_gate_out, int D = 2048)
{
    constexpr int EPT = N_EXP / 32;
    int t = blockIdx.x, lane = threadIdx.x;
    const float* lrow = logits + size_t(t) * N_EXP;
    float lv[EPT];
    float lmax = -1e30f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        lv[i] = lrow[i * 32 + lane];
        lmax = fmaxf(lmax, lv[i]);
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, off, 32));

    float p[EPT];
    float lsum = 0.0f;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) {
        p[i] = expf(lv[i] - lmax);
        lsum += p[i];
    }
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_xor(lsum, off, 32);
    float inv_sum = 1.0f / lsum;
    #pragma unroll
    for (int i = 0; i < EPT; ++i) p[i] *= inv_sum;

    // Shared expert sigmoid gate dot product in parallel (32 lanes x (D/128) float4)
    const float4* wg4 = reinterpret_cast<const float4*>(W_sh_gate);
    int n4 = D >> 2;
    float sdot = 0.0f;
    if constexpr (std::is_same_v<XT, __half>) {
        const uint2* xh = reinterpret_cast<const uint2*>(X + size_t(t) * D);
        #pragma unroll 4
        for (int k = lane; k < n4; k += 32) {
            float4 w = wg4[k];
            uint2 u = xh[k];
            __half2 h01, h23;
            memcpy(&h01, &u.x, 4);
            memcpy(&h23, &u.y, 4);
            float2 f01 = __half22float2(h01);
            float2 f23 = __half22float2(h23);
            sdot += w.x * f01.x + w.y * f01.y + w.z * f23.x + w.w * f23.y;
        }
    } else {
        const float4* xf = reinterpret_cast<const float4*>(X + size_t(t) * D);
        #pragma unroll 4
        for (int k = lane; k < n4; k += 32) {
            float4 w = wg4[k];
            float4 x = xf[k];
            sdot += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
        }
    }
    sdot = warp_sum32(sdot);
    if (lane == 0) sh_gate_out[t] = 1.0f / (1.0f + expf(-sdot));

    // Zero-barrier Top-K selection via TOP_K in-wave butterfly argmax passes!
    float topw[TOP_K];
    int   topi[TOP_K];
    #pragma unroll
    for (int r = 0; r < TOP_K; ++r) {
        float bv = p[0]; int bi = lane;
        #pragma unroll
        for (int i = 1; i < EPT; ++i) {
            int e = i * 32 + lane;
            if (p[i] > bv || (p[i] == bv && e < bi)) { bv = p[i]; bi = e; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_xor(bv, off, 32);
            int   oi = __shfl_xor(bi, off, 32);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        topw[r] = bv;
        topi[r] = bi;
        if ((bi & 31) == lane) {
            int slot = bi >> 5;
            #pragma unroll
            for (int i = 0; i < EPT; ++i) {
                if (i == slot) p[i] = -2.0f;
            }
        }
    }
    if (lane < TOP_K) {
        float wsum = 0.0f;
        #pragma unroll
        for (int r = 0; r < TOP_K; ++r) wsum += topw[r];
        float inv_w = (wsum > 0.0f) ? (1.0f / wsum) : 1.0f;
        int my_i = 0; float my_w = 0.0f;
        #pragma unroll
        for (int r = 0; r < TOP_K; ++r) {
            if (r == lane) { my_i = topi[r]; my_w = topw[r]; }
        }
        top_idx[t * TOP_K + lane] = my_i;
        top_w[t * TOP_K + lane]   = my_w * inv_w;
    }
}

// Quantize ALL (top_k+1) MoE intermediate slots -> Q8_1 [T, top_k+1, FF/32] in 1 launch!
__global__ void k_quantize_moe_all_q8_1(const float* __restrict__ inter_buf, block_q8_1_act* __restrict__ moe_q8, int FF = 512, int top_k = 8) {
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb = FF >> 5, n_slots = top_k + 1;
    int b = (blockIdx.x << 2) + wave, slot = blockIdx.y, t = blockIdx.z;
    if (b >= nb) return;
    const float* x = inter_buf + (size_t(t) * n_slots + slot) * FF;
    float v = x[(b << 5) + lane];
    store_q8_1_lane(moe_q8[(size_t(t) * n_slots + slot) * nb + b], v, lane);
}

// Quantize shared-expert intermediate slot top_k for all T tokens (kept for compatibility)
__global__ void k_quantize_moe_sh_q8_1(const float* __restrict__ inter_buf, block_q8_1_act* __restrict__ sh_q8, int FF = 512, int top_k = 8) {
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nb = FF >> 5, n_slots = top_k + 1;
    int b = (blockIdx.x << 2) + wave, t = blockIdx.y;
    if (b >= nb) return;
    const float* x = inter_buf + (size_t(t) * n_slots + top_k) * FF;
    float v = x[(b << 5) + lane];
    store_q8_1_lane(sh_q8[size_t(t) * nb + b], v, lane);
}

// Compact GPU Unique-Expert Deduplicator for T=2..6 (1 wave, 0 CPU sync, 100% HIP-Graph compatible!)
// Produces uniq_exp[u], uniq_cnt[u] (1..T), uniq_toks[u*8+k], uniq_slots[u*8+k], and n_uniq_out[0]!
__global__ void k_moe_dedup_small_t(
    const int32_t* __restrict__ top_idx,
    int32_t* __restrict__ uniq_exp, int8_t* __restrict__ uniq_cnt,
    int8_t* __restrict__ uniq_toks, int8_t* __restrict__ uniq_slots,
    int32_t* __restrict__ n_uniq_out, int T, int top_k = 8)
{
    if (threadIdx.x != 0) return;
    int max_u = top_k * T;
    int n_u = 0;
    for (int t = 0; t < T; ++t) {
        for (int s = 0; s < top_k; ++s) {
            int e = top_idx[t * top_k + s];
            int found = -1;
            for (int u = 0; u < n_u; ++u) {
                if (uniq_exp[u] == e) { found = u; break; }
            }
            if (found < 0) {
                found = n_u++;
                uniq_exp[found] = e;
                uniq_cnt[found] = 0;
            }
            int k = uniq_cnt[found]++;
            uniq_toks[found * 8 + k]  = int8_t(t);
            uniq_slots[found * 8 + k] = int8_t(s);
        }
    }
    for (int u = n_u; u < max_u; ++u) { uniq_exp[u] = -1; uniq_cnt[u] = 0; }
    n_uniq_out[0] = n_u;
}

// Multi-token register-reused Shared Expert Gate+Up+SiLU (reads shared expert weights ONCE for all T<=6 tokens!)
template<int MT>
__global__ void k_moe_shexp_gate_up_silu_mt(
    const float* __restrict__ X, const block_q8_1_act* __restrict__ Xq,
    const uint8_t* __restrict__ W_gate_sh, uint32_t t_gsh, size_t rb_gsh,
    const uint8_t* __restrict__ W_up_sh,   uint32_t t_ush, size_t rb_ush,
    float* __restrict__ inter_buf, int T, int D = 2048, int FF = 512, int top_k = 8)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= FF) return;
    float g[MT], u[MT];
    dot_row_dispatch_mt<MT>(W_gate_sh, t_gsh, rb_gsh, row, X, Xq, D, T, lane, g);
    dot_row_dispatch_mt<MT>(W_up_sh,   t_ush, rb_ush, row, X, Xq, D, T, lane, u);
    if (lane == 0) {
        int n_slots = top_k + 1;
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T)
            inter_buf[(size_t(m) * n_slots + top_k) * FF + row] = (g[m] / (1.0f + expf(-g[m]))) * u[m];
    }
}

// Fused Gate+Up single-pass dot product for Q4_K / Q5_K / Q8_0 (compile-time unrolled, exact FP32!)
__device__ __forceinline__ void dot_pair_gate_up_1(
    const uint8_t* __restrict__ Wg, uint32_t tg, size_t rbg,
    const uint8_t* __restrict__ Wu, uint32_t tu, size_t rbu,
    int row, const float* __restrict__ X, const block_q8_1_act* __restrict__ Xq,
    int K, int lane, float& g_out, float& u_out)
{
    if (tg == GGML_Q4_K && tu == GGML_Q4_K) {
        const auto* rg = reinterpret_cast<const block_q4_K*>(Wg + size_t(row) * rbg);
        const auto* ru = reinterpret_cast<const block_q4_K*>(Wu + size_t(row) * rbu);
        int nb = K >> 8;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q4_K& bg = rg[b];
            const block_q4_K& bu = ru[b];
            float dg = d_fp16_to_f32(bg.d), dmg = d_fp16_to_f32(bg.dmin);
            float du = d_fp16_to_f32(bu.d), dmu = d_fp16_to_f32(bu.dmin);
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = base + (c << 6) + lane;
                float x1 = X[idx], x2 = X[idx + 32];
                uint8_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
                get_scale_min_k4_dev(2 * c,     bg.scales, sg1, mg1);
                get_scale_min_k4_dev(2 * c + 1, bg.scales, sg2, mg2);
                get_scale_min_k4_dev(2 * c,     bu.scales, su1, mu1);
                get_scale_min_k4_dev(2 * c + 1, bu.scales, su2, mu2);
                uint8_t qg = bg.qs[(c << 5) + lane];
                uint8_t qu = bu.qs[(c << 5) + lane];
                ag += (dg * float(sg1) * float(qg & 0xF) - dmg * float(mg1)) * x1
                    + (dg * float(sg2) * float(qg >> 4)  - dmg * float(mg2)) * x2;
                au += (du * float(su1) * float(qu & 0xF) - dmu * float(mu1)) * x1
                    + (du * float(su2) * float(qu >> 4)  - dmu * float(mu2)) * x2;
            }
        }
        g_out = warp_sum32(ag);
        u_out = warp_sum32(au);
        return;
    }
    if (tg == GGML_Q5_K && tu == GGML_Q5_K) {
        const auto* rg = reinterpret_cast<const block_q5_K*>(Wg + size_t(row) * rbg);
        const auto* ru = reinterpret_cast<const block_q5_K*>(Wu + size_t(row) * rbu);
        int nb = K >> 8;
        float ag = 0.0f, au = 0.0f;
        for (int b = 0; b < nb; ++b) {
            const block_q5_K& bg = rg[b];
            const block_q5_K& bu = ru[b];
            float dg = d_fp16_to_f32(bg.d), dmg = d_fp16_to_f32(bg.dmin);
            float du = d_fp16_to_f32(bu.d), dmu = d_fp16_to_f32(bu.dmin);
            uint8_t qhg = bg.qh[lane], qhu = bu.qh[lane];
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = base + (c << 6) + lane;
                float x1 = X[idx], x2 = X[idx + 32];
                uint8_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
                get_scale_min_k4_dev(2 * c,     bg.scales, sg1, mg1);
                get_scale_min_k4_dev(2 * c + 1, bg.scales, sg2, mg2);
                get_scale_min_k4_dev(2 * c,     bu.scales, su1, mu1);
                get_scale_min_k4_dev(2 * c + 1, bu.scales, su2, mu2);
                uint8_t qg = bg.qs[(c << 5) + lane];
                uint8_t qu = bu.qs[(c << 5) + lane];
                int qg1 = (qg & 0xF) + ((qhg & (1u << (2 * c))) ? 16 : 0);
                int qg2 = (qg >> 4)  + ((qhg & (1u << (2 * c + 1))) ? 16 : 0);
                int qu1 = (qu & 0xF) + ((qhu & (1u << (2 * c))) ? 16 : 0);
                int qu2 = (qu >> 4)  + ((qhu & (1u << (2 * c + 1))) ? 16 : 0);
                ag += (dg * float(sg1) * float(qg1) - dmg * float(mg1)) * x1
                    + (dg * float(sg2) * float(qg2) - dmg * float(mg2)) * x2;
                au += (du * float(su1) * float(qu1) - dmu * float(mu1)) * x1
                    + (du * float(su2) * float(qu2) - dmu * float(mu2)) * x2;
            }
        }
        g_out = warp_sum32(ag);
        u_out = warp_sum32(au);
        return;
    }
    if ((tg == GGML_HALO_Q4_1 || tg == GGML_HALO_Q4_0 || tg == GGML_HALO_Q4_1_64 || tg == GGML_HALO_Q4_0_64) && tu == tg && Xq) {
        const uint8_t* rg = Wg + size_t(row) * rbg;
        const uint8_t* ru = Wu + size_t(row) * rbu;
        int nb = K >> 5, sub_blk = lane >> 2, sub_i = (lane & 3) << 2;
        size_t sc_off = size_t(nb) * 16;
        float ag = 0.0f, au = 0.0f;
        for (int b = sub_blk; b < nb; b += 8) {
            const block_q8_1_act& xb = Xq[b];
            int32_t xlo, xhi;
            memcpy(&xlo, xb.qs + sub_i, 4);
            memcpy(&xhi, xb.qs + 16 + sub_i, 4);
            float dx = xb.d, xs = xb.s;
            int qoff = (b << 4) + sub_i;
            uint32_t qg = *reinterpret_cast<const uint32_t*>(rg + qoff);
            uint32_t qu = *reinterpret_cast<const uint32_t*>(ru + qoff);
            int32_t dg8 = __builtin_amdgcn_sudot4(true, int32_t((qg >> 4) & 0x0F0F0F0Fu), true, xhi, __builtin_amdgcn_sudot4(true, int32_t(qg & 0x0F0F0F0Fu), true, xlo, 0, false), false);
            int32_t du8 = __builtin_amdgcn_sudot4(true, int32_t((qu >> 4) & 0x0F0F0F0Fu), true, xhi, __builtin_amdgcn_sudot4(true, int32_t(qu & 0x0F0F0F0Fu), true, xlo, 0, false), false);
            if (tg == GGML_HALO_Q4_1 || tg == GGML_HALO_Q4_1_64) {
                int sb = (tg == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
                float2 sg = __half22float2(reinterpret_cast<const __half2*>(rg + sc_off)[sb]);
                float2 su = __half22float2(reinterpret_cast<const __half2*>(ru + sc_off)[sb]);
                ag += sg.x * dx * float(dg8) + 0.25f * sg.y * xs;
                au += su.x * dx * float(du8) + 0.25f * su.y * xs;
            } else {
                int sb = (tg == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
                float sg = __half2float(reinterpret_cast<const __half*>(rg + sc_off)[sb]);
                float su = __half2float(reinterpret_cast<const __half*>(ru + sc_off)[sb]);
                ag += sg * (dx * float(dg8) - 2.0f * xs);
                au += su * (dx * float(du8) - 2.0f * xs);
            }
        }
        g_out = warp_sum32(ag);
        u_out = warp_sum32(au);
        return;
    }
    if (tg == GGML_Q8_0 && tu == GGML_Q8_0 && Xq) {
        const auto* rg = reinterpret_cast<const block_q8_0*>(Wg + size_t(row) * rbg);
        const auto* ru = reinterpret_cast<const block_q8_0*>(Wu + size_t(row) * rbu);
        int nb = K >> 5, sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
        float ag = 0.0f, au = 0.0f;
        for (int b = sub_blk; b < nb; b += 4) {
            const block_q8_1_act& xb = Xq[b];
            int32_t x4, wg4, wu4;
            memcpy(&x4,  xb.qs + sub_i, 4);
            memcpy(&wg4, rg[b].qs + sub_i, 4);
            memcpy(&wu4, ru[b].qs + sub_i, 4);
            float dx = xb.d;
            ag += d_fp16_to_f32(rg[b].d) * dx * float(__builtin_amdgcn_sudot4(true, wg4, true, x4, 0, false));
            au += d_fp16_to_f32(ru[b].d) * dx * float(__builtin_amdgcn_sudot4(true, wu4, true, x4, 0, false));
        }
        g_out = warp_sum32(ag);
        u_out = warp_sum32(au);
        return;
    }
    float g[1], u[1];
    dot_row_dispatch_mt<1>(Wg, tg, rbg, row, X, Xq, K, 1, lane, g);
    dot_row_dispatch_mt<1>(Wu, tu, rbu, row, X, Xq, K, 1, lane, u);
    g_out = g[0]; u_out = u[0];
}

// Fast single-launch T=1 Gate+Up+SiLU (Q8_1 sudot4 for both routed Q4_K/Q5_K and shared Q8_0!)
__global__ void k_moe_gate_up_silu_t1(
    const float* __restrict__ X, const block_q8_1_act* __restrict__ Xq,
    const int32_t* __restrict__ top_idx,
    const uint8_t* __restrict__ W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* __restrict__ W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    const uint8_t* __restrict__ W_gate_sh,   uint32_t t_gsh,  size_t rb_gsh,
    const uint8_t* __restrict__ W_up_sh,     uint32_t t_ush,  size_t rb_ush,
    float* __restrict__ inter_buf, int D = 2048, int FF = 512, int top_k = 8)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave, slot = blockIdx.y;
    if (row >= FF) return;
    float g, u;
    if (slot < top_k) {
        int e = top_idx[slot];
        dot_pair_gate_up_1(W_gate_exps + size_t(e) * exp_stride_gate, t_gate, rb_gate,
                           W_up_exps   + size_t(e) * exp_stride_up,   t_up,   rb_up,
                           row, X, Xq, D, lane, g, u);
    } else {
        dot_pair_gate_up_1(W_gate_sh, t_gsh, rb_gsh, W_up_sh, t_ush, rb_ush, row, X, Xq, D, lane, g, u);
    }
    if (lane == 0) inter_buf[size_t(slot) * FF + row] = (g / (1.0f + expf(-g))) * u;
}

// Fast single-launch T=1 Down+Reduce (exact FP32 routed + Q8_1 sudot4 shared!)
__global__ void k_moe_down_reduce_t1(
    const float* __restrict__ inter_buf, const block_q8_1_act* __restrict__ inter_sh_q,
    const int32_t* __restrict__ top_idx, const float* __restrict__ top_w,
    const float* __restrict__ sh_gate,
    const uint8_t* __restrict__ W_down_exps, uint32_t t_down, size_t rb_down, size_t exp_stride_down,
    const uint8_t* __restrict__ W_down_sh,   uint32_t t_dsh,  size_t rb_dsh,
    float* __restrict__ out_buf, int D = 2048, int FF = 512, int top_k = 8)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= D) return;
    float acc = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int e = top_idx[slot];
        float w = top_w[slot];
        float v[1];
        dot_row_dispatch_mt<1>(W_down_exps + size_t(e) * exp_stride_down, t_down, rb_down, row,
                               inter_buf + size_t(slot) * FF, nullptr, FF, 1, lane, v);
        if (lane == 0) acc += w * v[0];
    }
    float v_sh[1];
    dot_row_dispatch_mt<1>(W_down_sh, t_dsh, rb_dsh, row, inter_buf + size_t(top_k) * FF, inter_sh_q, FF, 1, lane, v_sh);
    if (lane == 0) out_buf[row] = __fmul_rn(sh_gate[0], v_sh[0]) + acc;
}

// Count-specialized 2-token and 3-token branch-free Gate+Up helpers (Q4_K & Q5_K -> 100% of 40 layers!)
__device__ __forceinline__ void dot_pair_gate_up_2(
    const uint8_t* __restrict__ Wg, uint32_t tg, size_t rbg,
    const uint8_t* __restrict__ Wu, uint32_t tu, size_t rbu,
    int row, const float* __restrict__ x0, const float* __restrict__ x1,
    int K, int lane, float& g0, float& u0, float& g1, float& u1)
{
    int nb = K >> 8;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
    if (tg == GGML_Q4_K && tu == GGML_Q4_K) {
        const auto* rg = reinterpret_cast<const block_q4_K*>(Wg + size_t(row) * rbg);
        const auto* ru = reinterpret_cast<const block_q4_K*>(Wu + size_t(row) * rbu);
        for (int b = 0; b < nb; ++b) {
            const block_q4_K& bg = rg[b]; const block_q4_K& bu = ru[b];
            float dg = d_fp16_to_f32(bg.d), dmg = d_fp16_to_f32(bg.dmin);
            float du = d_fp16_to_f32(bu.d), dmu = d_fp16_to_f32(bu.dmin);
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = base + (c << 6) + lane;
                uint8_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
                get_scale_min_k4_dev(2 * c, bg.scales, sg1, mg1); get_scale_min_k4_dev(2 * c + 1, bg.scales, sg2, mg2);
                get_scale_min_k4_dev(2 * c, bu.scales, su1, mu1); get_scale_min_k4_dev(2 * c + 1, bu.scales, su2, mu2);
                uint8_t qg = bg.qs[(c << 5) + lane], qu = bu.qs[(c << 5) + lane];
                float vg1 = dg * float(sg1) * float(qg & 0xF) - dmg * float(mg1);
                float vg2 = dg * float(sg2) * float(qg >> 4)  - dmg * float(mg2);
                float vu1 = du * float(su1) * float(qu & 0xF) - dmu * float(mu1);
                float vu2 = du * float(su2) * float(qu >> 4)  - dmu * float(mu2);
                float a0 = x0[idx], b0 = x0[idx + 32], a1 = x1[idx], b1 = x1[idx + 32];
                ag0 += vg1 * a0 + vg2 * b0; au0 += vu1 * a0 + vu2 * b0;
                ag1 += vg1 * a1 + vg2 * b1; au1 += vu1 * a1 + vu2 * b1;
            }
        }
    } else {
        const auto* rg = reinterpret_cast<const block_q5_K*>(Wg + size_t(row) * rbg);
        const auto* ru = reinterpret_cast<const block_q5_K*>(Wu + size_t(row) * rbu);
        for (int b = 0; b < nb; ++b) {
            const block_q5_K& bg = rg[b]; const block_q5_K& bu = ru[b];
            float dg = d_fp16_to_f32(bg.d), dmg = d_fp16_to_f32(bg.dmin);
            float du = d_fp16_to_f32(bu.d), dmu = d_fp16_to_f32(bu.dmin);
            uint8_t qhg = bg.qh[lane], qhu = bu.qh[lane];
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = base + (c << 6) + lane;
                uint8_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
                get_scale_min_k4_dev(2 * c, bg.scales, sg1, mg1); get_scale_min_k4_dev(2 * c + 1, bg.scales, sg2, mg2);
                get_scale_min_k4_dev(2 * c, bu.scales, su1, mu1); get_scale_min_k4_dev(2 * c + 1, bu.scales, su2, mu2);
                uint8_t qg = bg.qs[(c << 5) + lane], qu = bu.qs[(c << 5) + lane];
                float vg1 = dg * float(sg1) * float((qg & 0xF) + ((qhg & (1u << (2 * c))) ? 16 : 0))     - dmg * float(mg1);
                float vg2 = dg * float(sg2) * float((qg >> 4)  + ((qhg & (1u << (2 * c + 1))) ? 16 : 0)) - dmg * float(mg2);
                float vu1 = du * float(su1) * float((qu & 0xF) + ((qhu & (1u << (2 * c))) ? 16 : 0))     - dmu * float(mu1);
                float vu2 = du * float(su2) * float((qu >> 4)  + ((qhu & (1u << (2 * c + 1))) ? 16 : 0)) - dmu * float(mu2);
                float a0 = x0[idx], b0 = x0[idx + 32], a1 = x1[idx], b1 = x1[idx + 32];
                ag0 += vg1 * a0 + vg2 * b0; au0 += vu1 * a0 + vu2 * b0;
                ag1 += vg1 * a1 + vg2 * b1; au1 += vu1 * a1 + vu2 * b1;
            }
        }
    }
    g0 = warp_sum32(ag0); u0 = warp_sum32(au0);
    g1 = warp_sum32(ag1); u1 = warp_sum32(au1);
}

__device__ __forceinline__ void dot_pair_gate_up_3(
    const uint8_t* __restrict__ Wg, uint32_t tg, size_t rbg,
    const uint8_t* __restrict__ Wu, uint32_t tu, size_t rbu,
    int row, const float* __restrict__ x0, const float* __restrict__ x1, const float* __restrict__ x2,
    int K, int lane, float& g0, float& u0, float& g1, float& u1, float& g2, float& u2)
{
    int nb = K >> 8;
    float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f, ag2 = 0.0f, au2 = 0.0f;
    if (tg == GGML_Q4_K && tu == GGML_Q4_K) {
        const auto* rg = reinterpret_cast<const block_q4_K*>(Wg + size_t(row) * rbg);
        const auto* ru = reinterpret_cast<const block_q4_K*>(Wu + size_t(row) * rbu);
        for (int b = 0; b < nb; ++b) {
            const block_q4_K& bg = rg[b]; const block_q4_K& bu = ru[b];
            float dg = d_fp16_to_f32(bg.d), dmg = d_fp16_to_f32(bg.dmin);
            float du = d_fp16_to_f32(bu.d), dmu = d_fp16_to_f32(bu.dmin);
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = base + (c << 6) + lane;
                uint8_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
                get_scale_min_k4_dev(2 * c, bg.scales, sg1, mg1); get_scale_min_k4_dev(2 * c + 1, bg.scales, sg2, mg2);
                get_scale_min_k4_dev(2 * c, bu.scales, su1, mu1); get_scale_min_k4_dev(2 * c + 1, bu.scales, su2, mu2);
                uint8_t qg = bg.qs[(c << 5) + lane], qu = bu.qs[(c << 5) + lane];
                float vg1 = dg * float(sg1) * float(qg & 0xF) - dmg * float(mg1);
                float vg2 = dg * float(sg2) * float(qg >> 4)  - dmg * float(mg2);
                float vu1 = du * float(su1) * float(qu & 0xF) - dmu * float(mu1);
                float vu2 = du * float(su2) * float(qu >> 4)  - dmu * float(mu2);
                float a0 = x0[idx], b0 = x0[idx + 32]; ag0 += vg1 * a0 + vg2 * b0; au0 += vu1 * a0 + vu2 * b0;
                float a1 = x1[idx], b1 = x1[idx + 32]; ag1 += vg1 * a1 + vg2 * b1; au1 += vu1 * a1 + vu2 * b1;
                float a2 = x2[idx], b2 = x2[idx + 32]; ag2 += vg1 * a2 + vg2 * b2; au2 += vu1 * a2 + vu2 * b2;
            }
        }
    } else {
        const auto* rg = reinterpret_cast<const block_q5_K*>(Wg + size_t(row) * rbg);
        const auto* ru = reinterpret_cast<const block_q5_K*>(Wu + size_t(row) * rbu);
        for (int b = 0; b < nb; ++b) {
            const block_q5_K& bg = rg[b]; const block_q5_K& bu = ru[b];
            float dg = d_fp16_to_f32(bg.d), dmg = d_fp16_to_f32(bg.dmin);
            float du = d_fp16_to_f32(bu.d), dmu = d_fp16_to_f32(bu.dmin);
            uint8_t qhg = bg.qh[lane], qhu = bu.qh[lane];
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = base + (c << 6) + lane;
                uint8_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
                get_scale_min_k4_dev(2 * c, bg.scales, sg1, mg1); get_scale_min_k4_dev(2 * c + 1, bg.scales, sg2, mg2);
                get_scale_min_k4_dev(2 * c, bu.scales, su1, mu1); get_scale_min_k4_dev(2 * c + 1, bu.scales, su2, mu2);
                uint8_t qg = bg.qs[(c << 5) + lane], qu = bu.qs[(c << 5) + lane];
                float vg1 = dg * float(sg1) * float((qg & 0xF) + ((qhg & (1u << (2 * c))) ? 16 : 0))     - dmg * float(mg1);
                float vg2 = dg * float(sg2) * float((qg >> 4)  + ((qhg & (1u << (2 * c + 1))) ? 16 : 0)) - dmg * float(mg2);
                float vu1 = du * float(su1) * float((qu & 0xF) + ((qhu & (1u << (2 * c))) ? 16 : 0))     - dmu * float(mu1);
                float vu2 = du * float(su2) * float((qu >> 4)  + ((qhu & (1u << (2 * c + 1))) ? 16 : 0)) - dmu * float(mu2);
                float a0 = x0[idx], b0 = x0[idx + 32]; ag0 += vg1 * a0 + vg2 * b0; au0 += vu1 * a0 + vu2 * b0;
                float a1 = x1[idx], b1 = x1[idx + 32]; ag1 += vg1 * a1 + vg2 * b1; au1 += vu1 * a1 + vu2 * b1;
                float a2 = x2[idx], b2 = x2[idx + 32]; ag2 += vg1 * a2 + vg2 * b2; au2 += vu1 * a2 + vu2 * b2;
            }
        }
    }
    g0 = warp_sum32(ag0); u0 = warp_sum32(au0);
    g1 = warp_sum32(ag1); u1 = warp_sum32(au1);
    g2 = warp_sum32(ag2); u2 = warp_sum32(au2);
}

// Count-specialized branch-free Deduplicated Routed Gate+Up+SiLU for T=2..6
__global__ void k_moe_gate_up_dedup_fast(
    const float* __restrict__ X, const block_q8_1_act* __restrict__ Xq,
    const int32_t* __restrict__ uniq_exp, const int8_t* __restrict__ uniq_cnt,
    const int8_t* __restrict__ uniq_toks, const int8_t* __restrict__ uniq_slots,
    const uint8_t* __restrict__ W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* __restrict__ W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    float* __restrict__ inter_buf, int D = 2048, int FF = 512, int top_k = 8)
{
    int u_idx = blockIdx.y;
    int e = uniq_exp[u_idx];
    if (e < 0) return;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= FF) return;

    int cnt = uniq_cnt[u_idx];
    int n_slots = top_k + 1;
    int nb_d = D >> 5;
    const uint8_t* Wg = W_gate_exps + size_t(e) * exp_stride_gate;
    const uint8_t* Wu = W_up_exps   + size_t(e) * exp_stride_up;
    const int8_t* toks  = uniq_toks  + u_idx * 8;
    const int8_t* slots = uniq_slots + u_idx * 8;

    int k = 0;
    while (k < cnt) {
        int rem = cnt - k;
        if (rem >= 3 && (t_gate == GGML_Q4_K || t_gate == GGML_Q5_K) && t_gate == t_up) {
            int t0 = toks[k], t1 = toks[k+1], t2 = toks[k+2];
            float g0, u0, g1, u1, g2, u2;
            dot_pair_gate_up_3(Wg, t_gate, rb_gate, Wu, t_up, rb_up, row,
                               X + size_t(t0)*D, X + size_t(t1)*D, X + size_t(t2)*D,
                               D, lane, g0, u0, g1, u1, g2, u2);
            if (lane == 0) {
                inter_buf[(size_t(t0)*n_slots + slots[k])  *FF + row] = (g0 / (1.0f + expf(-g0))) * u0;
                inter_buf[(size_t(t1)*n_slots + slots[k+1])*FF + row] = (g1 / (1.0f + expf(-g1))) * u1;
                inter_buf[(size_t(t2)*n_slots + slots[k+2])*FF + row] = (g2 / (1.0f + expf(-g2))) * u2;
            }
            k += 3;
        } else if (rem >= 2 && (t_gate == GGML_Q4_K || t_gate == GGML_Q5_K) && t_gate == t_up) {
            int t0 = toks[k], t1 = toks[k+1];
            float g0, u0, g1, u1;
            dot_pair_gate_up_2(Wg, t_gate, rb_gate, Wu, t_up, rb_up, row,
                               X + size_t(t0)*D, X + size_t(t1)*D,
                               D, lane, g0, u0, g1, u1);
            if (lane == 0) {
                inter_buf[(size_t(t0)*n_slots + slots[k])  *FF + row] = (g0 / (1.0f + expf(-g0))) * u0;
                inter_buf[(size_t(t1)*n_slots + slots[k+1])*FF + row] = (g1 / (1.0f + expf(-g1))) * u1;
            }
            k += 2;
        } else {
            int t0 = toks[k];
            float g0, u0;
            dot_pair_gate_up_1(Wg, t_gate, rb_gate, Wu, t_up, rb_up, row,
                               X + size_t(t0)*D, Xq + size_t(t0)*nb_d, D, lane, g0, u0);
            if (lane == 0) inter_buf[(size_t(t0)*n_slots + slots[k])*FF + row] = (g0 / (1.0f + expf(-g0))) * u0;
            k += 1;
        }
    }
}

// Count-specialized 2-token and 3-token Down helpers (Q6_K & Q5_K -> 100% of 40 layers!)
__device__ __forceinline__ void dot_row_down_2(
    const uint8_t* __restrict__ ptr, uint32_t t_down,
    const float* __restrict__ x0, const float* __restrict__ x1, int lane, float& v0, float& v1)
{
    float a0 = 0.0f, a1 = 0.0f;
    if (t_down == GGML_Q6_K) {
        const auto* rp = reinterpret_cast<const block_q6_K*>(ptr);
        int is = lane >> 4;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const block_q6_K& blk = rp[b];
            float d = d_fp16_to_f32(blk.d);
            int base = b << 8;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int ql_off = h << 6, qh_off = h << 5, sc_off = h << 3, xo = base + (h << 7) + lane;
                uint8_t ql0 = blk.ql[ql_off + lane], ql1 = blk.ql[ql_off + lane + 32], qh = blk.qh[qh_off + lane];
                float w1 = d * float(blk.scales[sc_off + is + 0]) * float(int((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
                float w2 = d * float(blk.scales[sc_off + is + 2]) * float(int((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
                float w3 = d * float(blk.scales[sc_off + is + 4]) * float(int((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32);
                float w4 = d * float(blk.scales[sc_off + is + 6]) * float(int((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32);
                a0 += w1*x0[xo] + w2*x0[xo+32] + w3*x0[xo+64] + w4*x0[xo+96];
                a1 += w1*x1[xo] + w2*x1[xo+32] + w3*x1[xo+64] + w4*x1[xo+96];
            }
        }
    } else {
        const auto* rp = reinterpret_cast<const block_q5_K*>(ptr);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const block_q5_K& blk = rp[b];
            float d = d_fp16_to_f32(blk.d), dmin = d_fp16_to_f32(blk.dmin);
            uint8_t qh = blk.qh[lane];
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(2*c, blk.scales, sc1, m1); get_scale_min_k4_dev(2*c+1, blk.scales, sc2, m2);
                uint8_t q = blk.qs[(c << 5) + lane];
                float w1 = d * float(sc1) * float((q & 0xF) + ((qh & (1u << (2*c))) ? 16 : 0))     - dmin * float(m1);
                float w2 = d * float(sc2) * float((q >> 4)  + ((qh & (1u << (2*c+1))) ? 16 : 0))   - dmin * float(m2);
                int idx = base + (c << 6) + lane;
                a0 += w1*x0[idx] + w2*x0[idx+32];
                a1 += w1*x1[idx] + w2*x1[idx+32];
            }
        }
    }
    v0 = warp_sum32(a0); v1 = warp_sum32(a1);
}

__device__ __forceinline__ void dot_row_down_3(
    const uint8_t* __restrict__ ptr, uint32_t t_down,
    const float* __restrict__ x0, const float* __restrict__ x1, const float* __restrict__ x2,
    int lane, float& v0, float& v1, float& v2)
{
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
    if (t_down == GGML_Q6_K) {
        const auto* rp = reinterpret_cast<const block_q6_K*>(ptr);
        int is = lane >> 4;
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const block_q6_K& blk = rp[b];
            float d = d_fp16_to_f32(blk.d);
            int base = b << 8;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                int ql_off = h << 6, qh_off = h << 5, sc_off = h << 3, xo = base + (h << 7) + lane;
                uint8_t ql0 = blk.ql[ql_off + lane], ql1 = blk.ql[ql_off + lane + 32], qh = blk.qh[qh_off + lane];
                float w1 = d * float(blk.scales[sc_off + is + 0]) * float(int((ql0 & 0xF) | (((qh >> 0) & 3) << 4)) - 32);
                float w2 = d * float(blk.scales[sc_off + is + 2]) * float(int((ql1 & 0xF) | (((qh >> 2) & 3) << 4)) - 32);
                float w3 = d * float(blk.scales[sc_off + is + 4]) * float(int((ql0 >> 4)  | (((qh >> 4) & 3) << 4)) - 32);
                float w4 = d * float(blk.scales[sc_off + is + 6]) * float(int((ql1 >> 4)  | (((qh >> 6) & 3) << 4)) - 32);
                a0 += w1*x0[xo] + w2*x0[xo+32] + w3*x0[xo+64] + w4*x0[xo+96];
                a1 += w1*x1[xo] + w2*x1[xo+32] + w3*x1[xo+64] + w4*x1[xo+96];
                a2 += w1*x2[xo] + w2*x2[xo+32] + w3*x2[xo+64] + w4*x2[xo+96];
            }
        }
    } else {
        const auto* rp = reinterpret_cast<const block_q5_K*>(ptr);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {
            const block_q5_K& blk = rp[b];
            float d = d_fp16_to_f32(blk.d), dmin = d_fp16_to_f32(blk.dmin);
            uint8_t qh = blk.qh[lane];
            int base = b << 8;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                uint8_t sc1, m1, sc2, m2;
                get_scale_min_k4_dev(2*c, blk.scales, sc1, m1); get_scale_min_k4_dev(2*c+1, blk.scales, sc2, m2);
                uint8_t q = blk.qs[(c << 5) + lane];
                float w1 = d * float(sc1) * float((q & 0xF) + ((qh & (1u << (2*c))) ? 16 : 0))     - dmin * float(m1);
                float w2 = d * float(sc2) * float((q >> 4)  + ((qh & (1u << (2*c+1))) ? 16 : 0))   - dmin * float(m2);
                int idx = base + (c << 6) + lane;
                a0 += w1*x0[idx] + w2*x0[idx+32];
                a1 += w1*x1[idx] + w2*x1[idx+32];
                a2 += w1*x2[idx] + w2*x2[idx+32];
            }
        }
    }
    v0 = warp_sum32(a0); v1 = warp_sum32(a1); v2 = warp_sum32(a2);
}

// Fused Count-Specialized Deduplicated Down + Shared Expert Reduce for T=2..6
template<int MT>
__global__ void k_moe_down_dedup_fast(
    const float* __restrict__ inter_buf, const block_q8_1_act* __restrict__ sh_q8,
    const int32_t* __restrict__ uniq_exp, const int8_t* __restrict__ uniq_cnt,
    const int8_t* __restrict__ uniq_toks, const int8_t* __restrict__ uniq_slots, const int32_t* __restrict__ n_uniq_ptr,
    const float* __restrict__ top_w, const float* __restrict__ sh_gate,
    const uint8_t* __restrict__ W_down_exps, uint32_t t_down, size_t rb_down, size_t exp_stride_down,
    const uint8_t* __restrict__ W_down_sh,   uint32_t t_dsh,  size_t rb_dsh,
    float* __restrict__ out_buf, int T, int D = 2048, int FF = 512, int top_k = 8)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= D) return;

    int n_u = n_uniq_ptr[0];
    int n_slots = top_k + 1;
    int nb_ff = FF >> 5;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int u = 0; u < n_u; ++u) {
        int e = uniq_exp[u];
        int cnt = uniq_cnt[u];
        const int8_t* toks  = uniq_toks  + u * 8;
        const int8_t* slots = uniq_slots + u * 8;
        const uint8_t* ptr = W_down_exps + size_t(e) * exp_stride_down + size_t(row) * rb_down;

        int k = 0;
        while (k < cnt) {
            int rem = cnt - k;
            if (rem >= 3 && FF == 512 && (t_down == GGML_Q6_K || t_down == GGML_Q5_K)) {
                int t0 = toks[k], t1 = toks[k+1], t2 = toks[k+2];
                int s0 = slots[k], s1 = slots[k+1], s2 = slots[k+2];
                float v0, v1, v2;
                dot_row_down_3(ptr, t_down,
                               inter_buf + (size_t(t0)*n_slots + s0)*FF,
                               inter_buf + (size_t(t1)*n_slots + s1)*FF,
                               inter_buf + (size_t(t2)*n_slots + s2)*FF,
                               lane, v0, v1, v2);
                if (lane == 0) {
                    acc[t0] += top_w[t0*top_k + s0] * v0;
                    acc[t1] += top_w[t1*top_k + s1] * v1;
                    acc[t2] += top_w[t2*top_k + s2] * v2;
                }
                k += 3;
            } else if (rem >= 2 && FF == 512 && (t_down == GGML_Q6_K || t_down == GGML_Q5_K)) {
                int t0 = toks[k], t1 = toks[k+1];
                int s0 = slots[k], s1 = slots[k+1];
                float v0, v1;
                dot_row_down_2(ptr, t_down,
                               inter_buf + (size_t(t0)*n_slots + s0)*FF,
                               inter_buf + (size_t(t1)*n_slots + s1)*FF,
                               lane, v0, v1);
                if (lane == 0) {
                    acc[t0] += top_w[t0*top_k + s0] * v0;
                    acc[t1] += top_w[t1*top_k + s1] * v1;
                }
                k += 2;
            } else {
                int t0 = toks[k], s0 = slots[k];
                float v[1];
                dot_row_dispatch_mt<1>(W_down_exps + size_t(e) * exp_stride_down, t_down, rb_down, row,
                                       inter_buf + (size_t(t0)*n_slots + s0)*FF, nullptr, FF, 1, lane, v);
                if (lane == 0) acc[t0] += top_w[t0*top_k + s0] * v[0];
                k += 1;
            }
        }
    }

    // Shared expert Down (read ONCE for all T tokens!)
    float v_sh[MT];
    if (t_dsh == GGML_HALO_Q4_1_64) {
        dot_row_halo_q4_mt<MT, 2>(W_down_sh + size_t(row) * rb_dsh, sh_q8, nb_ff, T, lane, v_sh);
    } else if (t_dsh == GGML_HALO_Q4_0_64) {
        dot_row_halo_q4_mt<MT, 3>(W_down_sh + size_t(row) * rb_dsh, sh_q8, nb_ff, T, lane, v_sh);
    } else if (t_dsh == GGML_HALO_Q4_1) {
        dot_row_halo_q4_mt<MT, 1>(W_down_sh + size_t(row) * rb_dsh, sh_q8, nb_ff, T, lane, v_sh);
    } else if (t_dsh == GGML_HALO_Q4_0) {
        dot_row_halo_q4_mt<MT, 0>(W_down_sh + size_t(row) * rb_dsh, sh_q8, nb_ff, T, lane, v_sh);
    } else if (t_dsh == GGML_HALO_Q8_0) {
        dot_row_halo_q8_0_mt<MT>(W_down_sh + size_t(row) * rb_dsh, sh_q8, nb_ff, T, lane, v_sh);
    } else if (t_dsh == GGML_Q8_0) {
        const auto* rsh = reinterpret_cast<const block_q8_0*>(W_down_sh + size_t(row) * rb_dsh);
        int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
        #pragma unroll
        for (int m = 0; m < MT; ++m) v_sh[m] = 0.0f;
        for (int b = sub_blk; b < nb_ff; b += 4) {
            int32_t w4; memcpy(&w4, rsh[b].qs + sub_i, 4);
            float dw = d_fp16_to_f32(rsh[b].d);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = sh_q8[size_t(m) * nb_ff + b];
                int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                v_sh[m] += dw * xb.d * float(__builtin_amdgcn_sudot4(true, w4, true, x4, 0, false));
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) v_sh[m] = warp_sum32(v_sh[m]);
    } else {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            v_sh[m] = 0.0f;
            if (m < T) {
                float tmp[1];
                dot_row_dispatch_mt<1>(W_down_sh, t_dsh, rb_dsh, row,
                                       inter_buf + (size_t(m) * n_slots + top_k) * FF,
                                       sh_q8 + size_t(m) * nb_ff, FF, 1, lane, tmp);
                v_sh[m] = tmp[0];
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) out_buf[size_t(m) * D + row] = __fmul_rn(sh_gate[m], v_sh[m]) + acc[m];
    }
}

// Fast dedicated Q6_K x Q8_1 sudot4 GEMV for LM head (2 rows/wave + signed-shifted sudot4 -> 2x faster at T=3..6!)
template<int MT>
__global__ void k_gemv_q6_K_q8_1_mt(
    const block_q6_K* __restrict__ W, const block_q8_1_act* __restrict__ Xq,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has1 = (row1 < N);
    int nb = K >> 8, nb_q8 = K >> 5;
    int h = lane >> 4, qp = (lane >> 3) & 1, off = (lane & 7) << 2, is = (lane >> 2) & 1;
    int sh_lo = qp * 2, sh_hi = 4 + qp * 2;
    const block_q6_K* r0 = W + size_t(row0) * nb;
    const block_q6_K* r1 = has1 ? (W + size_t(row1) * nb) : r0;

    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    for (int b = 0; b < nb; ++b) {
        const block_q6_K& b0 = r0[b]; const block_q6_K& b1 = r1[b];
        float d0 = d_fp16_to_f32(b0.d), d1 = d_fp16_to_f32(b1.d);
        uint32_t ql0, qh0, ql1, qh1;
        memcpy(&ql0, b0.ql + (h << 6) + (qp << 5) + off, 4);
        memcpy(&qh0, b0.qh + (h << 5) + off, 4);
        memcpy(&ql1, b1.ql + (h << 6) + (qp << 5) + off, 4);
        memcpy(&qh1, b1.qh + (h << 5) + off, 4);
        int32_t vlo0 = q6_to_s8x4((ql0 & 0x0F0F0F0Fu) | (((qh0 >> sh_lo) & 0x03030303u) << 4));
        int32_t vhi0 = q6_to_s8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> sh_hi) & 0x03030303u) << 4));
        int32_t vlo1 = q6_to_s8x4((ql1 & 0x0F0F0F0Fu) | (((qh1 >> sh_lo) & 0x03030303u) << 4));
        int32_t vhi1 = q6_to_s8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> sh_hi) & 0x03030303u) << 4));
        float slo0 = d0 * float(b0.scales[(h << 3) + qp * 2 + is]);
        float shi0 = d0 * float(b0.scales[(h << 3) + (qp + 2) * 2 + is]);
        float slo1 = d1 * float(b1.scales[(h << 3) + qp * 2 + is]);
        float shi1 = d1 * float(b1.scales[(h << 3) + (qp + 2) * 2 + is]);
        int q8_lo = (b << 3) + (h << 2) + qp;
        int q8_hi = q8_lo + 2;
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const block_q8_1_act& x1 = Xq[size_t(m) * nb_q8 + q8_lo];
            const block_q8_1_act& x2 = Xq[size_t(m) * nb_q8 + q8_hi];
            int32_t x1_4, x2_4;
            memcpy(&x1_4, x1.qs + off, 4);
            memcpy(&x2_4, x2.qs + off, 4);
            float d1x = x1.d, d2x = x2.d;
            a0[m] += slo0 * d1x * float(__builtin_amdgcn_sudot4(true, vlo0, true, x1_4, 0, false))
                   + shi0 * d2x * float(__builtin_amdgcn_sudot4(true, vhi0, true, x2_4, 0, false));
            a1[m] += slo1 * d1x * float(__builtin_amdgcn_sudot4(true, vlo1, true, x1_4, 0, false))
                   + shi1 * d2x * float(__builtin_amdgcn_sudot4(true, vhi1, true, x2_4, 0, false));
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = warp_sum32(a0[m]); a1[m] = warp_sum32(a1[m]); }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            Y[size_t(m) * N + row0] = a0[m] * scale;
            if (has1) Y[size_t(m) * N + row1] = a1[m] * scale;
        }
    }
}

// Fast 1-row-per-wave zero-barrier F16 GEMV for MoE router (N=256, K=2048 -> 256 waves, uint4 coalesced!)
template<int MT>
__global__ void k_gemv_f16_1row_mt(
    const __half* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int K, int N, int T, float scale)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    float acc[MT];
    dot_row_f16_mt<MT>(W + size_t(row) * K, X, K, T, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) Y[size_t(m) * N + row] = acc[m] * scale;
    }
}

// ============================================================================
// High-Bandwidth uint32 sudot4 (Q8_1) MoE Decode Kernels (T=1 and Deduplicated T=2..6!)
// Handles Q4_K / Q5_K Gate+Up and Q6_K (signed-shifted!) / Q5_K Down in 1 weight read for cnt=1..6!
// ============================================================================
__device__ __forceinline__ void dot_pair_gu_q4k_q8_1_cnt(
    const block_q4_K* __restrict__ rg, const block_q4_K* __restrict__ ru,
    const block_q8_1_act* __restrict__ Xq, const int8_t* __restrict__ toks, int cnt,
    int K, int lane, float ag[8], float au[8])
{
    int nb = K >> 8, nb_q8 = K >> 5;
    int c = lane >> 3, off = (lane & 7) << 2;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { ag[k] = 0.0f; au[k] = 0.0f; }
    for (int b = 0; b < nb; ++b) {
        const block_q4_K& bg = rg[b]; const block_q4_K& bu = ru[b];
        float dg = d_fp16_to_f32(bg.d), dmg = -0.125f * d_fp16_to_f32(bg.dmin);
        float du = d_fp16_to_f32(bu.d), dmu = -0.125f * d_fp16_to_f32(bu.dmin);
        uint32_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
        get_scale_min_k4_pair_fast(c, bg.scales, sg1, mg1, sg2, mg2);
        get_scale_min_k4_pair_fast(c, bu.scales, su1, mu1, su2, mu2);
        uint32_t qg4, qu4;
        memcpy(&qg4, bg.qs + (c << 5) + off, 4);
        memcpy(&qu4, bu.qs + (c << 5) + off, 4);
        int32_t qgl = int32_t(qg4 & 0x0F0F0F0Fu), qgh = int32_t((qg4 >> 4) & 0x0F0F0F0Fu);
        int32_t qul = int32_t(qu4 & 0x0F0F0F0Fu), quh = int32_t((qu4 >> 4) & 0x0F0F0F0Fu);
        float dg1 = dg * float(sg1), dg2 = dg * float(sg2), mg1s = dmg * float(mg1), mg2s = dmg * float(mg2);
        float du1 = du * float(su1), du2 = du * float(su2), mu1s = dmu * float(mu1), mu2s = dmu * float(mu2);
        int q8_base = (b << 3) + (c << 1);
        for (int k = 0; k < cnt; ++k) {
            int t = toks ? int(toks[k]) : 0;
            const block_q8_1_act& x1 = Xq[size_t(t) * nb_q8 + q8_base];
            const block_q8_1_act& x2 = Xq[size_t(t) * nb_q8 + q8_base + 1];
            int32_t x1_4, x2_4;
            memcpy(&x1_4, x1.qs + off, 4);
            memcpy(&x2_4, x2.qs + off, 4);
            float d1 = x1.d, d2 = x2.d, s1 = x1.s, s2 = x2.s;
            ag[k] += dg1 * d1 * float(__builtin_amdgcn_sudot4(true, qgl, true, x1_4, 0, false))
                   + dg2 * d2 * float(__builtin_amdgcn_sudot4(true, qgh, true, x2_4, 0, false))
                   + mg1s * s1 + mg2s * s2;
            au[k] += du1 * d1 * float(__builtin_amdgcn_sudot4(true, qul, true, x1_4, 0, false))
                   + du2 * d2 * float(__builtin_amdgcn_sudot4(true, quh, true, x2_4, 0, false))
                   + mu1s * s1 + mu2s * s2;
        }
    }
    for (int k = 0; k < cnt; ++k) { ag[k] = warp_sum32(ag[k]); au[k] = warp_sum32(au[k]); }
}

__device__ __forceinline__ void dot_pair_gu_q5k_q8_1_cnt(
    const block_q5_K* __restrict__ rg, const block_q5_K* __restrict__ ru,
    const block_q8_1_act* __restrict__ Xq, const int8_t* __restrict__ toks, int cnt,
    int K, int lane, float ag[8], float au[8])
{
    int nb = K >> 8, nb_q8 = K >> 5;
    int c = lane >> 3, off = (lane & 7) << 2;
    int sh1 = c << 1, sh2 = (c << 1) + 1;
    #pragma unroll
    for (int k = 0; k < 8; ++k) { ag[k] = 0.0f; au[k] = 0.0f; }
    for (int b = 0; b < nb; ++b) {
        const block_q5_K& bg = rg[b]; const block_q5_K& bu = ru[b];
        float dg = d_fp16_to_f32(bg.d), dmg = -0.125f * d_fp16_to_f32(bg.dmin);
        float du = d_fp16_to_f32(bu.d), dmu = -0.125f * d_fp16_to_f32(bu.dmin);
        uint32_t sg1, mg1, sg2, mg2, su1, mu1, su2, mu2;
        get_scale_min_k4_pair_fast(c, bg.scales, sg1, mg1, sg2, mg2);
        get_scale_min_k4_pair_fast(c, bu.scales, su1, mu1, su2, mu2);
        uint32_t qg4, qhg4, qu4, qhu4;
        memcpy(&qg4,  bg.qs + (c << 5) + off, 4); memcpy(&qhg4, bg.qh + off, 4);
        memcpy(&qu4,  bu.qs + (c << 5) + off, 4); memcpy(&qhu4, bu.qh + off, 4);
        int32_t qgl = int32_t((qg4 & 0x0F0F0F0Fu) | (((qhg4 >> sh1) & 0x01010101u) << 4));
        int32_t qgh = int32_t(((qg4 >> 4) & 0x0F0F0F0Fu) | (((qhg4 >> sh2) & 0x01010101u) << 4));
        int32_t qul = int32_t((qu4 & 0x0F0F0F0Fu) | (((qhu4 >> sh1) & 0x01010101u) << 4));
        int32_t quh = int32_t(((qu4 >> 4) & 0x0F0F0F0Fu) | (((qhu4 >> sh2) & 0x01010101u) << 4));
        float dg1 = dg * float(sg1), dg2 = dg * float(sg2), mg1s = dmg * float(mg1), mg2s = dmg * float(mg2);
        float du1 = du * float(su1), du2 = du * float(su2), mu1s = dmu * float(mu1), mu2s = dmu * float(mu2);
        int q8_base = (b << 3) + (c << 1);
        for (int k = 0; k < cnt; ++k) {
            int t = toks ? int(toks[k]) : 0;
            const block_q8_1_act& x1 = Xq[size_t(t) * nb_q8 + q8_base];
            const block_q8_1_act& x2 = Xq[size_t(t) * nb_q8 + q8_base + 1];
            int32_t x1_4, x2_4;
            memcpy(&x1_4, x1.qs + off, 4);
            memcpy(&x2_4, x2.qs + off, 4);
            float d1 = x1.d, d2 = x2.d, s1 = x1.s, s2 = x2.s;
            ag[k] += dg1 * d1 * float(__builtin_amdgcn_sudot4(true, qgl, true, x1_4, 0, false))
                   + dg2 * d2 * float(__builtin_amdgcn_sudot4(true, qgh, true, x2_4, 0, false))
                   + mg1s * s1 + mg2s * s2;
            au[k] += du1 * d1 * float(__builtin_amdgcn_sudot4(true, qul, true, x1_4, 0, false))
                   + du2 * d2 * float(__builtin_amdgcn_sudot4(true, quh, true, x2_4, 0, false))
                   + mu1s * s1 + mu2s * s2;
        }
    }
    for (int k = 0; k < cnt; ++k) { ag[k] = warp_sum32(ag[k]); au[k] = warp_sum32(au[k]); }
}

__global__ void k_moe_gate_up_silu_t1_q8_1(
    const float* __restrict__ X, const block_q8_1_act* __restrict__ Xq,
    const int32_t* __restrict__ top_idx,
    const uint8_t* __restrict__ W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* __restrict__ W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    const uint8_t* __restrict__ W_gate_sh,   uint32_t t_gsh,  size_t rb_gsh,
    const uint8_t* __restrict__ W_up_sh,     uint32_t t_ush,  size_t rb_ush,
    float* __restrict__ inter_buf, int D = 2048, int FF = 512, int top_k = 8)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave, slot = blockIdx.y;
    if (row >= FF) return;
    float g = 0.0f, u = 0.0f;
    if (slot < top_k) {
        int e = top_idx[slot];
        const uint8_t* Wg = W_gate_exps + size_t(e) * exp_stride_gate + size_t(row) * rb_gate;
        const uint8_t* Wu = W_up_exps   + size_t(e) * exp_stride_up   + size_t(row) * rb_up;
        float ag[8], au[8];
        if (t_gate == GGML_Q4_K && t_up == GGML_Q4_K) {
            dot_pair_gu_q4k_q8_1_cnt(reinterpret_cast<const block_q4_K*>(Wg), reinterpret_cast<const block_q4_K*>(Wu), Xq, nullptr, 1, D, lane, ag, au);
            g = ag[0]; u = au[0];
        } else if (t_gate == GGML_Q5_K && t_up == GGML_Q5_K) {
            dot_pair_gu_q5k_q8_1_cnt(reinterpret_cast<const block_q5_K*>(Wg), reinterpret_cast<const block_q5_K*>(Wu), Xq, nullptr, 1, D, lane, ag, au);
            g = ag[0]; u = au[0];
        } else {
            dot_pair_gate_up_1(W_gate_exps + size_t(e) * exp_stride_gate, t_gate, rb_gate,
                               W_up_exps   + size_t(e) * exp_stride_up,   t_up,   rb_up,
                               row, X, Xq, D, lane, g, u);
        }
    } else {
        dot_pair_gate_up_1(W_gate_sh, t_gsh, rb_gsh, W_up_sh, t_ush, rb_ush, row, X, Xq, D, lane, g, u);
    }
    if (lane == 0) inter_buf[size_t(slot) * FF + row] = (g / (1.0f + expf(-g))) * u;
}

// ============================================================================
// Ultra-Fast HALO_Q4_1 / HALO_Q4_0 MoE Decode Kernels (uint2 256B qs + 64B dm!)
// ============================================================================
// 1-row-per-wave (2 weight rows: gate+up -> high occupancy, 220+ GB/s!) HALO_Q4 MoE Gate+Up+SiLU!
template<int QMODE>
__global__ void k_moe_gate_up_silu_t1_halo_q4(
    const block_q8_1_act* __restrict__ Xq,
    const int32_t* __restrict__ top_idx,
    const uint8_t* __restrict__ W_gate_exps, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* __restrict__ W_up_exps,   size_t rb_up,   size_t exp_stride_up,
    const uint8_t* __restrict__ W_gate_sh,   size_t rb_gsh,
    const uint8_t* __restrict__ W_up_sh,     size_t rb_ush,
    float* __restrict__ inter_buf, int D = 2048, int FF = 512, int top_k = 8)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave, slot = blockIdx.y;
    if (row >= FF) return;
    const uint8_t *rg, *ru;
    if (slot < top_k) {
        int e = top_idx[slot];
        rg = W_gate_exps + size_t(e) * exp_stride_gate + size_t(row) * rb_gate;
        ru = W_up_exps   + size_t(e) * exp_stride_up   + size_t(row) * rb_up;
    } else {
        rg = W_gate_sh + size_t(row) * rb_gsh;
        ru = W_up_sh   + size_t(row) * rb_ush;
    }
    int nb = D >> 5;
    int sub_blk = lane >> 1, sub_i = (lane & 1) << 3;
    size_t SC_OFF = size_t(nb) * 16;
    float ag = 0.0f, au = 0.0f;
    for (int b = sub_blk; b < nb; b += 16) {
        const block_q8_1_act& xb = Xq[b];
        int2 xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 8); memcpy(&xhi, xb.qs + 16 + sub_i, 8);
        float dx = xb.d, xs = xb.s;
        int qoff = (b << 4) + sub_i;
        uint2 qg = *reinterpret_cast<const uint2*>(rg + qoff);
        uint2 qu = *reinterpret_cast<const uint2*>(ru + qoff);
        int32_t dg = __builtin_amdgcn_sudot4(true, int32_t(qg.x & 0x0F0F0F0Fu), true, xlo.x, 0, false);
        dg = __builtin_amdgcn_sudot4(true, int32_t((qg.x >> 4) & 0x0F0F0F0Fu), true, xhi.x, dg, false);
        dg = __builtin_amdgcn_sudot4(true, int32_t(qg.y & 0x0F0F0F0Fu), true, xlo.y, dg, false);
        dg = __builtin_amdgcn_sudot4(true, int32_t((qg.y >> 4) & 0x0F0F0F0Fu), true, xhi.y, dg, false);
        int32_t du = __builtin_amdgcn_sudot4(true, int32_t(qu.x & 0x0F0F0F0Fu), true, xlo.x, 0, false);
        du = __builtin_amdgcn_sudot4(true, int32_t((qu.x >> 4) & 0x0F0F0F0Fu), true, xhi.x, du, false);
        du = __builtin_amdgcn_sudot4(true, int32_t(qu.y & 0x0F0F0F0Fu), true, xlo.y, du, false);
        du = __builtin_amdgcn_sudot4(true, int32_t((qu.y >> 4) & 0x0F0F0F0Fu), true, xhi.y, du, false);
        if constexpr (QMODE == 4 || QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 4) ? (b >> 2) : ((QMODE == 2) ? (b >> 1) : b);
            float2 sg = __half22float2(reinterpret_cast<const __half2*>(rg + SC_OFF)[sb]);
            float2 su = __half22float2(reinterpret_cast<const __half2*>(ru + SC_OFF)[sb]);
            ag += sg.x * dx * float(dg) + 0.5f * sg.y * xs;
            au += su.x * dx * float(du) + 0.5f * su.y * xs;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            float sg = __half2float(reinterpret_cast<const __half*>(rg + SC_OFF)[sb]);
            float su = __half2float(reinterpret_cast<const __half*>(ru + SC_OFF)[sb]);
            ag += sg * (dx * float(dg) - 4.0f * xs);
            au += su * (dx * float(du) - 4.0f * xs);
        }
    }
    ag = warp_sum32(ag); au = warp_sum32(au);
    if (lane == 0) inter_buf[size_t(slot) * FF + row] = (ag / (1.0f + __expf(-ag))) * au;
}

// 2-rows-per-wave 128-bit uint4 HALO_Q4 MoE Gate+Up+SiLU for deduplicated T=2..6:
template<int MC, int QMODE>
__global__ void k_moe_gate_up_dedup_halo_q4(
    const block_q8_1_act* __restrict__ Xq,
    const int32_t* __restrict__ uniq_exp, const int8_t* __restrict__ uniq_cnt,
    const int8_t* __restrict__ uniq_toks, const int8_t* __restrict__ uniq_slots,
    const uint8_t* __restrict__ W_gate_exps, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* __restrict__ W_up_exps,   size_t rb_up,   size_t exp_stride_up,
    float* __restrict__ inter_buf, int D = 2048, int FF = 512, int top_k = 8)
{
    int u_idx = blockIdx.y;
    int e = uniq_exp[u_idx];
    if (e < 0) return;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= FF) return;
    int cnt = uniq_cnt[u_idx];
    int nb = D >> 5;
    int n_slots = top_k + 1;
    const int8_t* toks  = uniq_toks  + u_idx * 8;
    const int8_t* slots = uniq_slots + u_idx * 8;

    const uint8_t* rg0 = W_gate_exps + size_t(e) * exp_stride_gate + size_t(row0) * rb_gate;
    const uint8_t* rg1 = rg0 + rb_gate;
    const uint8_t* ru0 = W_up_exps   + size_t(e) * exp_stride_up   + size_t(row0) * rb_up;
    const uint8_t* ru1 = ru0 + rb_up;
    size_t SC_OFF = size_t(nb) * 16;

    if (cnt == 1) {
        int t0 = toks[0], sl0 = slots[0];
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int b = lane; b < nb; b += 32) {
            const block_q8_1_act& xb = Xq[size_t(t0) * nb + b];
            int4 xlo, xhi; memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
            float dx = xb.d, xs = xb.s;
            int qoff = b << 4;
            uint4 qg0 = *reinterpret_cast<const uint4*>(rg0 + qoff);
            uint4 qu0 = *reinterpret_cast<const uint4*>(ru0 + qoff);
            uint4 qg1 = *reinterpret_cast<const uint4*>(rg1 + qoff);
            uint4 qu1 = *reinterpret_cast<const uint4*>(ru1 + qoff);
            int32_t pg0 = dot32_q4_u4_hip(qg0, xlo, xhi);
            int32_t pu0 = dot32_q4_u4_hip(qu0, xlo, xhi);
            int32_t pg1 = dot32_q4_u4_hip(qg1, xlo, xhi);
            int32_t pu1 = dot32_q4_u4_hip(qu1, xlo, xhi);
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
                float2 sg0 = __half22float2(reinterpret_cast<const __half2*>(rg0 + SC_OFF)[sb]);
                float2 su0 = __half22float2(reinterpret_cast<const __half2*>(ru0 + SC_OFF)[sb]);
                float2 sg1 = __half22float2(reinterpret_cast<const __half2*>(rg1 + SC_OFF)[sb]);
                float2 su1 = __half22float2(reinterpret_cast<const __half2*>(ru1 + SC_OFF)[sb]);
                ag0 += sg0.x * dx * float(pg0) + sg0.y * xs;
                au0 += su0.x * dx * float(pu0) + su0.y * xs;
                ag1 += sg1.x * dx * float(pg1) + sg1.y * xs;
                au1 += su1.x * dx * float(pu1) + su1.y * xs;
            } else {
                int sb = (QMODE == 3) ? (b >> 1) : b;
                float sg0 = __half2float(reinterpret_cast<const __half*>(rg0 + SC_OFF)[sb]);
                float su0 = __half2float(reinterpret_cast<const __half*>(ru0 + SC_OFF)[sb]);
                float sg1 = __half2float(reinterpret_cast<const __half*>(rg1 + SC_OFF)[sb]);
                float su1 = __half2float(reinterpret_cast<const __half*>(ru1 + SC_OFF)[sb]);
                ag0 += sg0 * (dx * float(pg0) - 8.0f * xs);
                au0 += su0 * (dx * float(pu0) - 8.0f * xs);
                ag1 += sg1 * (dx * float(pg1) - 8.0f * xs);
                au1 += su1 * (dx * float(pu1) - 8.0f * xs);
            }
        }
        ag0 = warp_sum32(ag0); au0 = warp_sum32(au0);
        ag1 = warp_sum32(ag1); au1 = warp_sum32(au1);
        if (lane == 0) {
            size_t base = (size_t(t0) * n_slots + sl0) * FF;
            inter_buf[base + row0] = (ag0 / (1.0f + __expf(-ag0))) * au0;
            inter_buf[base + row1] = (ag1 / (1.0f + __expf(-ag1))) * au1;
        }
        return;
    }

    int t_arr[MC], s_arr[MC];
    #pragma unroll
    for (int k = 0; k < MC; ++k) {
        t_arr[k] = (k < cnt) ? int(toks[k]) : 0;
        s_arr[k] = (k < cnt) ? int(slots[k]) : 0;
    }
    float ag0[MC], au0[MC], ag1[MC], au1[MC];
    #pragma unroll
    for (int k = 0; k < MC; ++k) { ag0[k] = 0.0f; au0[k] = 0.0f; ag1[k] = 0.0f; au1[k] = 0.0f; }

    for (int b = lane; b < nb; b += 32) {
        int qoff = b << 4;
        uint4 qg0 = *reinterpret_cast<const uint4*>(rg0 + qoff);
        uint4 qu0 = *reinterpret_cast<const uint4*>(ru0 + qoff);
        uint4 qg1 = *reinterpret_cast<const uint4*>(rg1 + qoff);
        uint4 qu1 = *reinterpret_cast<const uint4*>(ru1 + qoff);
        float dg0, mg0, du0, mu0, dg1, mg1, du1, mu1;
        if constexpr (QMODE == 4 || QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 4) ? (b >> 2) : ((QMODE == 2) ? (b >> 1) : b);
            float2 sg0 = __half22float2(reinterpret_cast<const __half2*>(rg0 + SC_OFF)[sb]);
            float2 su0 = __half22float2(reinterpret_cast<const __half2*>(ru0 + SC_OFF)[sb]);
            float2 sg1 = __half22float2(reinterpret_cast<const __half2*>(rg1 + SC_OFF)[sb]);
            float2 su1 = __half22float2(reinterpret_cast<const __half2*>(ru1 + SC_OFF)[sb]);
            dg0 = sg0.x; mg0 = sg0.y; du0 = su0.x; mu0 = su0.y;
            dg1 = sg1.x; mg1 = sg1.y; du1 = su1.x; mu1 = su1.y;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            dg0 = __half2float(reinterpret_cast<const __half*>(rg0 + SC_OFF)[sb]); mg0 = -8.0f * dg0;
            du0 = __half2float(reinterpret_cast<const __half*>(ru0 + SC_OFF)[sb]); mu0 = -8.0f * du0;
            dg1 = __half2float(reinterpret_cast<const __half*>(rg1 + SC_OFF)[sb]); mg1 = -8.0f * dg1;
            du1 = __half2float(reinterpret_cast<const __half*>(ru1 + SC_OFF)[sb]); mu1 = -8.0f * du1;
        }
        #pragma unroll
        for (int k = 0; k < MC; ++k) if (k < cnt) {
            const block_q8_1_act& xb = Xq[size_t(t_arr[k]) * nb + b];
            int4 xlo, xhi; memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
            float dx = xb.d, xs = xb.s;
            ag0[k] += dg0 * dx * float(dot32_q4_u4_hip(qg0, xlo, xhi)) + mg0 * xs;
            au0[k] += du0 * dx * float(dot32_q4_u4_hip(qu0, xlo, xhi)) + mu0 * xs;
            ag1[k] += dg1 * dx * float(dot32_q4_u4_hip(qg1, xlo, xhi)) + mg1 * xs;
            au1[k] += du1 * dx * float(dot32_q4_u4_hip(qu1, xlo, xhi)) + mu1 * xs;
        }
    }
    #pragma unroll
    for (int k = 0; k < MC; ++k) if (k < cnt) {
        float g0 = warp_sum32(ag0[k]), u0 = warp_sum32(au0[k]);
        float g1 = warp_sum32(ag1[k]), u1 = warp_sum32(au1[k]);
        if (lane == 0) {
            size_t base = (size_t(t_arr[k]) * n_slots + s_arr[k]) * FF;
            inter_buf[base + row0] = (g0 / (1.0f + __expf(-g0))) * u0;
            inter_buf[base + row1] = (g1 / (1.0f + __expf(-g1))) * u1;
        }
    }
}

// 16-lane half-wave 128-bit uint4 HALO_Q4 MoE Down + Reduce (grid=D/8, block=64)
// 16 lanes cover K=512 (nb=16) in 1 shot, or K=640 (nb=20) in 1-2 iters!
template<int MT, int QMODE>
__global__ void k_moe_down_dedup_halo_q4(
    const block_q8_1_act* __restrict__ moe_q8,
    const int32_t* __restrict__ uniq_exp, const int8_t* __restrict__ uniq_cnt,
    const int8_t* __restrict__ uniq_toks, const int8_t* __restrict__ uniq_slots,
    const int32_t* __restrict__ n_uniq_ptr,
    const float* __restrict__ top_w, const float* __restrict__ sh_gate,
    const uint8_t* __restrict__ W_down_exps, size_t rb_down, size_t exp_stride_down,
    const uint8_t* __restrict__ W_down_sh,   uint32_t t_dsh, size_t rb_dsh,
    float* __restrict__ out_buf, int T, int D = 2048, int FF = 512, int top_k = 8)
{
    int half_w = threadIdx.x >> 4; // 0..3 -> 4 half-waves x 2 rows = 8 rows/WG
    int lane16 = threadIdx.x & 15;
    int row0   = (blockIdx.x << 3) + (half_w << 1);
    int row1   = row0 + 1;
    if (row0 >= D) return;
    int n_uniq = n_uniq_ptr[0];
    int nb     = FF >> 5;
    int n_slots = top_k + 1;
    size_t SC_OFF = size_t(nb) * 16;

    auto warp_sum16_sub = [](float v) -> float {
        v += __shfl_xor(v, 8, 16);
        v += __shfl_xor(v, 4, 16);
        v += __shfl_xor(v, 2, 16);
        v += __shfl_xor(v, 1, 16);
        return v;
    };

    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    if constexpr (MT == 1) {
        #pragma unroll 2
        for (int u = 0; u < n_uniq; ++u) {
            int e = uniq_exp[u], sl = uniq_slots[u * 8];
            const uint8_t* r0 = W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down;
            const uint8_t* r1 = r0 + rb_down;
            float w = top_w[sl];
            for (int b = lane16; b < nb; b += 16) {
                int qoff = b << 4;
                uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
                uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
                const block_q8_1_act& xb = moe_q8[size_t(sl) * nb + b];
                int4 xlo, xhi; memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d, xs = xb.s;
                if constexpr (QMODE == 2 || QMODE == 1) {
                    int sb = (QMODE == 2) ? (b >> 1) : b;
                    float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + SC_OFF)[sb]);
                    float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + SC_OFF)[sb]);
                    acc0[0] += w * (s0.x * dx * float(dot32_q4_u4_hip(q0, xlo, xhi)) + s0.y * xs);
                    acc1[0] += w * (s1.x * dx * float(dot32_q4_u4_hip(q1, xlo, xhi)) + s1.y * xs);
                } else {
                    int sb = (QMODE == 3) ? (b >> 1) : b;
                    float d0 = __half2float(reinterpret_cast<const __half*>(r0 + SC_OFF)[sb]);
                    float d1 = __half2float(reinterpret_cast<const __half*>(r1 + SC_OFF)[sb]);
                    acc0[0] += w * d0 * (dx * float(dot32_q4_u4_hip(q0, xlo, xhi)) - 8.0f * xs);
                    acc1[0] += w * d1 * (dx * float(dot32_q4_u4_hip(q1, xlo, xhi)) - 8.0f * xs);
                }
            }
        }
    } else {
        for (int u = 0; u < n_uniq; ++u) {
            int e = uniq_exp[u], cnt = uniq_cnt[u];
            const int8_t* toks  = uniq_toks  + u * 8;
            const int8_t* slots = uniq_slots + u * 8;
            const uint8_t* r0 = W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down;
            const uint8_t* r1 = r0 + rb_down;
            for (int b = lane16; b < nb; b += 16) {
                int qoff = b << 4;
                uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
                uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
                float d0, mq0, d1, mq1;
                if constexpr (QMODE == 2 || QMODE == 1) {
                    int sb = (QMODE == 2) ? (b >> 1) : b;
                    float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + SC_OFF)[sb]);
                    float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + SC_OFF)[sb]);
                    d0 = s0.x; mq0 = s0.y; d1 = s1.x; mq1 = s1.y;
                } else {
                    int sb = (QMODE == 3) ? (b >> 1) : b;
                    d0 = __half2float(reinterpret_cast<const __half*>(r0 + SC_OFF)[sb]); mq0 = -8.0f * d0;
                    d1 = __half2float(reinterpret_cast<const __half*>(r1 + SC_OFF)[sb]); mq1 = -8.0f * d1;
                }
                for (int k = 0; k < cnt; ++k) {
                    int t = toks[k], sl = slots[k];
                    const block_q8_1_act& xb = moe_q8[(size_t(t) * n_slots + sl) * nb + b];
                    int4 xlo, xhi; memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
                    float dx = xb.d, xs = xb.s;
                    float w = top_w[t * top_k + sl];
                    float p0 = w * (d0 * dx * float(dot32_q4_u4_hip(q0, xlo, xhi)) + mq0 * xs);
                    float p1 = w * (d1 * dx * float(dot32_q4_u4_hip(q1, xlo, xhi)) + mq1 * xs);
                    #pragma unroll
                    for (int m = 0; m < MT; ++m) {
                        if (m == t) {
                            acc0[m] += p0;
                            acc1[m] += p1;
                        }
                    }
                }
            }
        }
    }

    // Shared expert Down (128-bit loads!)
    const uint8_t* rsh0 = W_down_sh + size_t(row0) * rb_dsh;
    const uint8_t* rsh1 = rsh0 + rb_dsh;
    if (t_dsh == GGML_Q8_0) {
        for (int b = lane16; b < nb; b += 16) {
            const auto* b0 = reinterpret_cast<const block_q8_0*>(rsh0) + b;
            const auto* b1 = reinterpret_cast<const block_q8_0*>(rsh1) + b;
            int4 w0l, w0h, w1l, w1h;
            memcpy(&w0l, b0->qs, 16); memcpy(&w0h, b0->qs + 16, 16);
            memcpy(&w1l, b1->qs, 16); memcpy(&w1h, b1->qs + 16, 16);
            float dw0 = d_fp16_to_f32(b0->d);
            float dw1 = d_fp16_to_f32(b1->d);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * n_slots + top_k) * nb + b];
                int4 xl, xh; memcpy(&xl, xb.qs, 16); memcpy(&xh, xb.qs + 16, 16);
                float g = sh_gate[m];
                acc0[m] += g * (dw0 * xb.d * float(dot32_q8_i4_hip(w0l, w0h, xl, xh)));
                acc1[m] += g * (dw1 * xb.d * float(dot32_q8_i4_hip(w1l, w1h, xl, xh)));
            }
        }
    } else if (t_dsh == GGML_HALO_Q8_0) {
        size_t sc_q8 = size_t(nb) * 32;
        const __half* ds0 = reinterpret_cast<const __half*>(rsh0 + sc_q8);
        const __half* ds1 = reinterpret_cast<const __half*>(rsh1 + sc_q8);
        for (int b = lane16; b < nb; b += 16) {
            int qoff = b << 5;
            int4 w0l = *reinterpret_cast<const int4*>(rsh0 + qoff);
            int4 w0h = *reinterpret_cast<const int4*>(rsh0 + qoff + 16);
            int4 w1l = *reinterpret_cast<const int4*>(rsh1 + qoff);
            int4 w1h = *reinterpret_cast<const int4*>(rsh1 + qoff + 16);
            float dw0 = __half2float(ds0[b]);
            float dw1 = __half2float(ds1[b]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * n_slots + top_k) * nb + b];
                int4 xl, xh; memcpy(&xl, xb.qs, 16); memcpy(&xh, xb.qs + 16, 16);
                float g = sh_gate[m];
                acc0[m] += g * (dw0 * xb.d * float(dot32_q8_i4_hip(w0l, w0h, xl, xh)));
                acc1[m] += g * (dw1 * xb.d * float(dot32_q8_i4_hip(w1l, w1h, xl, xh)));
            }
        }
    } else {
        for (int b = lane16; b < nb; b += 16) {
            int qoff = b << 4;
            uint4 qs0 = *reinterpret_cast<const uint4*>(rsh0 + qoff);
            uint4 qs1 = *reinterpret_cast<const uint4*>(rsh1 + qoff);
            float ds0, ms0, ds1, ms1;
            if (t_dsh == GGML_HALO_Q4_1 || t_dsh == GGML_HALO_Q4_1_64) {
                int sb = (t_dsh == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
                float2 s0 = __half22float2(reinterpret_cast<const __half2*>(rsh0 + SC_OFF)[sb]);
                float2 s1 = __half22float2(reinterpret_cast<const __half2*>(rsh1 + SC_OFF)[sb]);
                ds0 = s0.x; ms0 = s0.y; ds1 = s1.x; ms1 = s1.y;
            } else {
                int sb = (t_dsh == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
                ds0 = __half2float(reinterpret_cast<const __half*>(rsh0 + SC_OFF)[sb]); ms0 = -8.0f * ds0;
                ds1 = __half2float(reinterpret_cast<const __half*>(rsh1 + SC_OFF)[sb]); ms1 = -8.0f * ds1;
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * n_slots + top_k) * nb + b];
                int4 xlo, xhi; memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d, xs = xb.s;
                float g = sh_gate[m];
                acc0[m] += g * (ds0 * dx * float(dot32_q4_u4_hip(qs0, xlo, xhi)) + ms0 * xs);
                acc1[m] += g * (ds1 * dx * float(dot32_q4_u4_hip(qs1, xlo, xhi)) + ms1 * xs);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) if (m < T) {
        float v0 = warp_sum16_sub(acc0[m]);
        float v1 = warp_sum16_sub(acc1[m]);
        if (lane16 == 0) {
            out_buf[size_t(m) * D + row0] = v0;
            out_buf[size_t(m) * D + row1] = v1;
        }
    }
}

// 2-rows-per-wave Q8_1 sudot4 MoE Gate+Up+SiLU for deduplicated T=2..6 (halves Xq reads, 2x DRAM MLP!)
template<int MC>
__global__ void k_moe_gate_up_dedup_q8_1_2row(
    const block_q8_1_act* __restrict__ Xq,
    const int32_t* __restrict__ uniq_exp, const int8_t* __restrict__ uniq_cnt,
    const int8_t* __restrict__ uniq_toks, const int8_t* __restrict__ uniq_slots,
    const uint8_t* __restrict__ W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* __restrict__ W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    float* __restrict__ inter_buf, int D = 2048, int FF = 512, int top_k = 8)
{
    int u_idx = blockIdx.y;
    int e = uniq_exp[u_idx];
    if (e < 0) return;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= FF) return;
    int cnt = uniq_cnt[u_idx];
    int nb_k = D >> 8, nb_q8 = D >> 5, n_slots = top_k + 1;
    const int8_t* toks  = uniq_toks  + u_idx * 8;
    const int8_t* slots = uniq_slots + u_idx * 8;
    int c = lane >> 3, off = (lane & 7) << 2;

    float ag0[MC], au0[MC], ag1[MC], au1[MC];
    #pragma unroll
    for (int k = 0; k < MC; ++k) { ag0[k] = 0.0f; au0[k] = 0.0f; ag1[k] = 0.0f; au1[k] = 0.0f; }

    if (t_gate == GGML_Q4_K && t_up == GGML_Q4_K) {
        const auto* rg0 = reinterpret_cast<const block_q4_K*>(W_gate_exps + size_t(e) * exp_stride_gate + size_t(row0) * rb_gate);
        const auto* rg1 = reinterpret_cast<const block_q4_K*>(W_gate_exps + size_t(e) * exp_stride_gate + size_t(row1) * rb_gate);
        const auto* ru0 = reinterpret_cast<const block_q4_K*>(W_up_exps   + size_t(e) * exp_stride_up   + size_t(row0) * rb_up);
        const auto* ru1 = reinterpret_cast<const block_q4_K*>(W_up_exps   + size_t(e) * exp_stride_up   + size_t(row1) * rb_up);
        for (int b = 0; b < nb_k; ++b) {
            uint32_t s1, m1, s2, m2;
            uint32_t q4;
            const block_q4_K& bg0 = rg0[b];
            float d = d_fp16_to_f32(bg0.d), dm = -0.125f * d_fp16_to_f32(bg0.dmin);
            get_scale_min_k4_pair_fast(c, bg0.scales, s1, m1, s2, m2);
            memcpy(&q4, bg0.qs + (c << 5) + off, 4);
            int32_t g0l = int32_t(q4 & 0x0F0F0F0Fu), g0h = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
            float dg01 = d * float(s1), dg02 = d * float(s2), mg01 = dm * float(m1), mg02 = dm * float(m2);

            const block_q4_K& bu0 = ru0[b];
            d = d_fp16_to_f32(bu0.d); dm = -0.125f * d_fp16_to_f32(bu0.dmin);
            get_scale_min_k4_pair_fast(c, bu0.scales, s1, m1, s2, m2);
            memcpy(&q4, bu0.qs + (c << 5) + off, 4);
            int32_t u0l = int32_t(q4 & 0x0F0F0F0Fu), u0h = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
            float du01 = d * float(s1), du02 = d * float(s2), mu01 = dm * float(m1), mu02 = dm * float(m2);

            const block_q4_K& bg1 = rg1[b];
            d = d_fp16_to_f32(bg1.d); dm = -0.125f * d_fp16_to_f32(bg1.dmin);
            get_scale_min_k4_pair_fast(c, bg1.scales, s1, m1, s2, m2);
            memcpy(&q4, bg1.qs + (c << 5) + off, 4);
            int32_t g1l = int32_t(q4 & 0x0F0F0F0Fu), g1h = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
            float dg11 = d * float(s1), dg12 = d * float(s2), mg11 = dm * float(m1), mg12 = dm * float(m2);

            const block_q4_K& bu1 = ru1[b];
            d = d_fp16_to_f32(bu1.d); dm = -0.125f * d_fp16_to_f32(bu1.dmin);
            get_scale_min_k4_pair_fast(c, bu1.scales, s1, m1, s2, m2);
            memcpy(&q4, bu1.qs + (c << 5) + off, 4);
            int32_t u1l = int32_t(q4 & 0x0F0F0F0Fu), u1h = int32_t((q4 >> 4) & 0x0F0F0F0Fu);
            float du11 = d * float(s1), du12 = d * float(s2), mu11 = dm * float(m1), mu12 = dm * float(m2);

            int q8_base = (b << 3) + (c << 1);
            for (int k = 0; k < cnt; ++k) {
                int t = int(toks[k]);
                const block_q8_1_act& x1 = Xq[size_t(t) * nb_q8 + q8_base];
                const block_q8_1_act& x2 = Xq[size_t(t) * nb_q8 + q8_base + 1];
                int32_t x1_4, x2_4;
                memcpy(&x1_4, x1.qs + off, 4); memcpy(&x2_4, x2.qs + off, 4);
                float d1 = x1.d, d2 = x2.d, sx1 = x1.s, sx2 = x2.s;
                ag0[k] += dg01 * d1 * float(__builtin_amdgcn_sudot4(true, g0l, true, x1_4, 0, false)) + dg02 * d2 * float(__builtin_amdgcn_sudot4(true, g0h, true, x2_4, 0, false)) + mg01 * sx1 + mg02 * sx2;
                au0[k] += du01 * d1 * float(__builtin_amdgcn_sudot4(true, u0l, true, x1_4, 0, false)) + du02 * d2 * float(__builtin_amdgcn_sudot4(true, u0h, true, x2_4, 0, false)) + mu01 * sx1 + mu02 * sx2;
                ag1[k] += dg11 * d1 * float(__builtin_amdgcn_sudot4(true, g1l, true, x1_4, 0, false)) + dg12 * d2 * float(__builtin_amdgcn_sudot4(true, g1h, true, x2_4, 0, false)) + mg11 * sx1 + mg12 * sx2;
                au1[k] += du11 * d1 * float(__builtin_amdgcn_sudot4(true, u1l, true, x1_4, 0, false)) + du12 * d2 * float(__builtin_amdgcn_sudot4(true, u1h, true, x2_4, 0, false)) + mu11 * sx1 + mu12 * sx2;
            }
        }
    } else if (t_gate == GGML_Q8_0 && t_up == GGML_Q8_0) {
        const auto* rg0 = reinterpret_cast<const block_q8_0*>(W_gate_exps + size_t(e) * exp_stride_gate + size_t(row0) * rb_gate);
        const auto* rg1 = reinterpret_cast<const block_q8_0*>(W_gate_exps + size_t(e) * exp_stride_gate + size_t(row1) * rb_gate);
        const auto* ru0 = reinterpret_cast<const block_q8_0*>(W_up_exps   + size_t(e) * exp_stride_up   + size_t(row0) * rb_up);
        const auto* ru1 = reinterpret_cast<const block_q8_0*>(W_up_exps   + size_t(e) * exp_stride_up   + size_t(row1) * rb_up);
        for (int b = c; b < nb_q8; b += 4) {
            int32_t wg0, wg1, wu0, wu1;
            memcpy(&wg0, rg0[b].qs + off, 4); memcpy(&wg1, rg1[b].qs + off, 4);
            memcpy(&wu0, ru0[b].qs + off, 4); memcpy(&wu1, ru1[b].qs + off, 4);
            float dg0 = d_fp16_to_f32(rg0[b].d), dg1 = d_fp16_to_f32(rg1[b].d);
            float du0 = d_fp16_to_f32(ru0[b].d), du1 = d_fp16_to_f32(ru1[b].d);
            for (int k = 0; k < cnt; ++k) {
                const block_q8_1_act& xb = Xq[size_t(toks[k]) * nb_q8 + b];
                int32_t x4; memcpy(&x4, xb.qs + off, 4);
                float dx = xb.d;
                ag0[k] += dg0 * dx * float(__builtin_amdgcn_sudot4(true, wg0, true, x4, 0, false));
                au0[k] += du0 * dx * float(__builtin_amdgcn_sudot4(true, wu0, true, x4, 0, false));
                ag1[k] += dg1 * dx * float(__builtin_amdgcn_sudot4(true, wg1, true, x4, 0, false));
                au1[k] += du1 * dx * float(__builtin_amdgcn_sudot4(true, wu1, true, x4, 0, false));
            }
        }
    } else {
        int sh1 = c << 1, sh2 = (c << 1) + 1;
        const auto* rg0 = reinterpret_cast<const block_q5_K*>(W_gate_exps + size_t(e) * exp_stride_gate + size_t(row0) * rb_gate);
        const auto* rg1 = reinterpret_cast<const block_q5_K*>(W_gate_exps + size_t(e) * exp_stride_gate + size_t(row1) * rb_gate);
        const auto* ru0 = reinterpret_cast<const block_q5_K*>(W_up_exps   + size_t(e) * exp_stride_up   + size_t(row0) * rb_up);
        const auto* ru1 = reinterpret_cast<const block_q5_K*>(W_up_exps   + size_t(e) * exp_stride_up   + size_t(row1) * rb_up);
        for (int b = 0; b < nb_k; ++b) {
            uint32_t s1, m1, s2, m2, q4, qh4;
            const block_q5_K& bg0 = rg0[b];
            float d = d_fp16_to_f32(bg0.d), dm = -0.125f * d_fp16_to_f32(bg0.dmin);
            get_scale_min_k4_pair_fast(c, bg0.scales, s1, m1, s2, m2);
            memcpy(&q4, bg0.qs + (c << 5) + off, 4); memcpy(&qh4, bg0.qh + off, 4);
            int32_t g0l = int32_t((q4 & 0x0F0F0F0Fu) | (((qh4 >> sh1) & 0x01010101u) << 4));
            int32_t g0h = int32_t(((q4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh2) & 0x01010101u) << 4));
            float dg01 = d * float(s1), dg02 = d * float(s2), mg01 = dm * float(m1), mg02 = dm * float(m2);

            const block_q5_K& bu0 = ru0[b];
            d = d_fp16_to_f32(bu0.d); dm = -0.125f * d_fp16_to_f32(bu0.dmin);
            get_scale_min_k4_pair_fast(c, bu0.scales, s1, m1, s2, m2);
            memcpy(&q4, bu0.qs + (c << 5) + off, 4); memcpy(&qh4, bu0.qh + off, 4);
            int32_t u0l = int32_t((q4 & 0x0F0F0F0Fu) | (((qh4 >> sh1) & 0x01010101u) << 4));
            int32_t u0h = int32_t(((q4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh2) & 0x01010101u) << 4));
            float du01 = d * float(s1), du02 = d * float(s2), mu01 = dm * float(m1), mu02 = dm * float(m2);

            const block_q5_K& bg1 = rg1[b];
            d = d_fp16_to_f32(bg1.d); dm = -0.125f * d_fp16_to_f32(bg1.dmin);
            get_scale_min_k4_pair_fast(c, bg1.scales, s1, m1, s2, m2);
            memcpy(&q4, bg1.qs + (c << 5) + off, 4); memcpy(&qh4, bg1.qh + off, 4);
            int32_t g1l = int32_t((q4 & 0x0F0F0F0Fu) | (((qh4 >> sh1) & 0x01010101u) << 4));
            int32_t g1h = int32_t(((q4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh2) & 0x01010101u) << 4));
            float dg11 = d * float(s1), dg12 = d * float(s2), mg11 = dm * float(m1), mg12 = dm * float(m2);

            const block_q5_K& bu1 = ru1[b];
            d = d_fp16_to_f32(bu1.d); dm = -0.125f * d_fp16_to_f32(bu1.dmin);
            get_scale_min_k4_pair_fast(c, bu1.scales, s1, m1, s2, m2);
            memcpy(&q4, bu1.qs + (c << 5) + off, 4); memcpy(&qh4, bu1.qh + off, 4);
            int32_t u1l = int32_t((q4 & 0x0F0F0F0Fu) | (((qh4 >> sh1) & 0x01010101u) << 4));
            int32_t u1h = int32_t(((q4 >> 4) & 0x0F0F0F0Fu) | (((qh4 >> sh2) & 0x01010101u) << 4));
            float du11 = d * float(s1), du12 = d * float(s2), mu11 = dm * float(m1), mu12 = dm * float(m2);

            int q8_base = (b << 3) + (c << 1);
            for (int k = 0; k < cnt; ++k) {
                int t = int(toks[k]);
                const block_q8_1_act& x1 = Xq[size_t(t) * nb_q8 + q8_base];
                const block_q8_1_act& x2 = Xq[size_t(t) * nb_q8 + q8_base + 1];
                int32_t x1_4, x2_4;
                memcpy(&x1_4, x1.qs + off, 4); memcpy(&x2_4, x2.qs + off, 4);
                float d1 = x1.d, d2 = x2.d, sx1 = x1.s, sx2 = x2.s;
                ag0[k] += dg01 * d1 * float(__builtin_amdgcn_sudot4(true, g0l, true, x1_4, 0, false)) + dg02 * d2 * float(__builtin_amdgcn_sudot4(true, g0h, true, x2_4, 0, false)) + mg01 * sx1 + mg02 * sx2;
                au0[k] += du01 * d1 * float(__builtin_amdgcn_sudot4(true, u0l, true, x1_4, 0, false)) + du02 * d2 * float(__builtin_amdgcn_sudot4(true, u0h, true, x2_4, 0, false)) + mu01 * sx1 + mu02 * sx2;
                ag1[k] += dg11 * d1 * float(__builtin_amdgcn_sudot4(true, g1l, true, x1_4, 0, false)) + dg12 * d2 * float(__builtin_amdgcn_sudot4(true, g1h, true, x2_4, 0, false)) + mg11 * sx1 + mg12 * sx2;
                au1[k] += du11 * d1 * float(__builtin_amdgcn_sudot4(true, u1l, true, x1_4, 0, false)) + du12 * d2 * float(__builtin_amdgcn_sudot4(true, u1h, true, x2_4, 0, false)) + mu11 * sx1 + mu12 * sx2;
            }
        }
    }
    for (int k = 0; k < cnt; ++k) {
        float g0 = warp_sum32(ag0[k]), u0 = warp_sum32(au0[k]);
        float g1 = warp_sum32(ag1[k]), u1 = warp_sum32(au1[k]);
        if (lane == 0) {
            size_t base = (size_t(toks[k]) * n_slots + slots[k]) * FF;
            inter_buf[base + row0] = (g0 / (1.0f + expf(-g0))) * u0;
            inter_buf[base + row1] = (g1 / (1.0f + expf(-g1))) * u1;
        }
    }
}

__global__ void k_moe_gate_up_dedup_q8_1(
    const block_q8_1_act* __restrict__ Xq,
    const int32_t* __restrict__ uniq_exp, const int8_t* __restrict__ uniq_cnt,
    const int8_t* __restrict__ uniq_toks, const int8_t* __restrict__ uniq_slots,
    const uint8_t* __restrict__ W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* __restrict__ W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    float* __restrict__ inter_buf, int D = 2048, int FF = 512, int top_k = 8)
{
    int u_idx = blockIdx.y;
    int e = uniq_exp[u_idx];
    if (e < 0) return;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= FF) return;
    int cnt = uniq_cnt[u_idx];
    int n_slots = top_k + 1;
    const uint8_t* Wg = W_gate_exps + size_t(e) * exp_stride_gate + size_t(row) * rb_gate;
    const uint8_t* Wu = W_up_exps   + size_t(e) * exp_stride_up   + size_t(row) * rb_up;
    const int8_t* toks  = uniq_toks  + u_idx * 8;
    const int8_t* slots = uniq_slots + u_idx * 8;
    float ag[8], au[8];
    if (t_gate == GGML_Q4_K && t_up == GGML_Q4_K) {
        dot_pair_gu_q4k_q8_1_cnt(reinterpret_cast<const block_q4_K*>(Wg), reinterpret_cast<const block_q4_K*>(Wu), Xq, toks, cnt, D, lane, ag, au);
    } else {
        dot_pair_gu_q5k_q8_1_cnt(reinterpret_cast<const block_q5_K*>(Wg), reinterpret_cast<const block_q5_K*>(Wu), Xq, toks, cnt, D, lane, ag, au);
    }
    if (lane == 0) {
        for (int k = 0; k < cnt; ++k) {
            float g = ag[k], u = au[k];
            inter_buf[(size_t(toks[k]) * n_slots + slots[k]) * FF + row] = (g / (1.0f + expf(-g))) * u;
        }
    }
}

// 2-rows-per-wave Q8_1 sudot4 MoE Down + Reduce (T=1 and deduplicated T=2..6, 1 weight pass for cnt=1..6!)
template<int MT>
__global__ void k_moe_down_dedup_q8_1(
    const block_q8_1_act* __restrict__ moe_q8,
    const int32_t* __restrict__ uniq_exp, const int8_t* __restrict__ uniq_cnt,
    const int8_t* __restrict__ uniq_toks, const int8_t* __restrict__ uniq_slots,
    const int32_t* __restrict__ n_uniq_ptr,
    const float* __restrict__ top_w, const float* __restrict__ sh_gate,
    const uint8_t* __restrict__ W_down_exps, uint32_t t_down, size_t rb_down, size_t exp_stride_down,
    const uint8_t* __restrict__ W_down_sh,   uint32_t t_dsh,  size_t rb_dsh,
    float* __restrict__ out_buf, int T, int D = 2048, int FF = 512, int top_k = 8)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= D) return;
    int n_uniq = n_uniq_ptr[0];
    int nb_q8 = FF >> 5, nb_k = FF >> 8, n_slots = top_k + 1;
    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    if (t_down == GGML_Q6_K) {
        int h = lane >> 4, qp = (lane >> 3) & 1, off = (lane & 7) << 2, is = (lane >> 2) & 1;
        int sh_lo = qp * 2, sh_hi = 4 + qp * 2;
        for (int u = 0; u < n_uniq; ++u) {
            int e = uniq_exp[u], cnt = uniq_cnt[u];
            const int8_t* toks = uniq_toks + u * 8;
            const int8_t* slots = uniq_slots + u * 8;
            const block_q6_K* r0 = reinterpret_cast<const block_q6_K*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down);
            const block_q6_K* r1 = reinterpret_cast<const block_q6_K*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row1) * rb_down);
            float p0[MT], p1[MT];
            #pragma unroll
            for (int k = 0; k < MT; ++k) { p0[k] = 0.0f; p1[k] = 0.0f; }
            for (int b = 0; b < nb_k; ++b) {
                const block_q6_K& b0 = r0[b]; const block_q6_K& b1 = r1[b];
                float d0 = d_fp16_to_f32(b0.d), d1 = d_fp16_to_f32(b1.d);
                uint32_t ql0, qh0, ql1, qh1;
                memcpy(&ql0, b0.ql + (h << 6) + (qp << 5) + off, 4); memcpy(&qh0, b0.qh + (h << 5) + off, 4);
                memcpy(&ql1, b1.ql + (h << 6) + (qp << 5) + off, 4); memcpy(&qh1, b1.qh + (h << 5) + off, 4);
                int32_t vlo0 = q6_to_s8x4((ql0 & 0x0F0F0F0Fu) | (((qh0 >> sh_lo) & 0x03030303u) << 4));
                int32_t vhi0 = q6_to_s8x4(((ql0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> sh_hi) & 0x03030303u) << 4));
                int32_t vlo1 = q6_to_s8x4((ql1 & 0x0F0F0F0Fu) | (((qh1 >> sh_lo) & 0x03030303u) << 4));
                int32_t vhi1 = q6_to_s8x4(((ql1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> sh_hi) & 0x03030303u) << 4));
                float slo0 = d0 * float(b0.scales[(h << 3) + qp * 2 + is]);
                float shi0 = d0 * float(b0.scales[(h << 3) + (qp + 2) * 2 + is]);
                float slo1 = d1 * float(b1.scales[(h << 3) + qp * 2 + is]);
                float shi1 = d1 * float(b1.scales[(h << 3) + (qp + 2) * 2 + is]);
                int q8_lo = (b << 3) + (h << 2) + qp;
                int q8_hi = q8_lo + 2;
                for (int k = 0; k < cnt; ++k) {
                    size_t xb_base = (size_t(toks[k]) * n_slots + slots[k]) * nb_q8;
                    const block_q8_1_act& x1 = moe_q8[xb_base + q8_lo];
                    const block_q8_1_act& x2 = moe_q8[xb_base + q8_hi];
                    int32_t x1_4, x2_4;
                    memcpy(&x1_4, x1.qs + off, 4); memcpy(&x2_4, x2.qs + off, 4);
                    float d1x = x1.d, d2x = x2.d;
                    p0[k] += slo0 * d1x * float(__builtin_amdgcn_sudot4(true, vlo0, true, x1_4, 0, false))
                           + shi0 * d2x * float(__builtin_amdgcn_sudot4(true, vhi0, true, x2_4, 0, false));
                    p1[k] += slo1 * d1x * float(__builtin_amdgcn_sudot4(true, vlo1, true, x1_4, 0, false))
                           + shi1 * d2x * float(__builtin_amdgcn_sudot4(true, vhi1, true, x2_4, 0, false));
                }
            }
            for (int k = 0; k < cnt; ++k) {
                float v0 = warp_sum32(p0[k]), v1 = warp_sum32(p1[k]);
                if (lane == 0) {
                    int t = toks[k], sl = slots[k];
                    float w = top_w[t * top_k + sl];
                    acc0[t] += w * v0; acc1[t] += w * v1;
                }
            }
        }
    } else if (t_down == GGML_Q8_0) {
        int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
        for (int u = 0; u < n_uniq; ++u) {
            int e = uniq_exp[u], cnt = uniq_cnt[u];
            const int8_t* toks = uniq_toks + u * 8;
            const int8_t* slots = uniq_slots + u * 8;
            const block_q8_0* r0 = reinterpret_cast<const block_q8_0*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down);
            const block_q8_0* r1 = reinterpret_cast<const block_q8_0*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row1) * rb_down);
            float p0[MT], p1[MT];
            #pragma unroll
            for (int k = 0; k < MT; ++k) { p0[k] = 0.0f; p1[k] = 0.0f; }
            for (int b = sub_blk; b < nb_q8; b += 4) {
                int32_t w0, w1;
                memcpy(&w0, r0[b].qs + sub_i, 4); memcpy(&w1, r1[b].qs + sub_i, 4);
                float d0 = d_fp16_to_f32(r0[b].d), d1 = d_fp16_to_f32(r1[b].d);
                for (int k = 0; k < cnt; ++k) {
                    const block_q8_1_act& xb = moe_q8[(size_t(toks[k]) * n_slots + slots[k]) * nb_q8 + b];
                    int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                    p0[k] += d0 * xb.d * float(__builtin_amdgcn_sudot4(true, w0, true, x4, 0, false));
                    p1[k] += d1 * xb.d * float(__builtin_amdgcn_sudot4(true, w1, true, x4, 0, false));
                }
            }
            for (int k = 0; k < cnt; ++k) {
                float v0 = warp_sum32(p0[k]), v1 = warp_sum32(p1[k]);
                if (lane == 0) {
                    int t = toks[k], sl = slots[k];
                    float w = top_w[t * top_k + sl];
                    acc0[t] += w * v0; acc1[t] += w * v1;
                }
            }
        }
    } else if (t_down == GGML_Q5_1) {
        int j = lane & 15;
        bool hi = (lane >= 16);
        for (int u = 0; u < n_uniq; ++u) {
            int e = uniq_exp[u], cnt = uniq_cnt[u];
            const int8_t* toks = uniq_toks + u * 8;
            const int8_t* slots = uniq_slots + u * 8;
            const block_q5_1* r0 = reinterpret_cast<const block_q5_1*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down);
            const block_q5_1* r1 = reinterpret_cast<const block_q5_1*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row1) * rb_down);
            float p0[MT], p1[MT];
            #pragma unroll
            for (int k = 0; k < MT; ++k) { p0[k] = 0.0f; p1[k] = 0.0f; }
            for (int b = 0; b < nb_q8; ++b) {
                const block_q5_1& b0 = r0[b]; const block_q5_1& b1 = r1[b];
                uint32_t qh0, qh1;
                memcpy(&qh0, b0.qh, 4); memcpy(&qh1, b1.qh, 4);
                int q0 = (hi ? (b0.qs[j] >> 4) : (b0.qs[j] & 0xF)) | (int((qh0 >> lane) & 1u) << 4);
                int q1 = (hi ? (b1.qs[j] >> 4) : (b1.qs[j] & 0xF)) | (int((qh1 >> lane) & 1u) << 4);
                float w0 = d_fp16_to_f32(b0.d) * float(q0) + d_fp16_to_f32(b0.m);
                float w1 = d_fp16_to_f32(b1.d) * float(q1) + d_fp16_to_f32(b1.m);
                for (int k = 0; k < cnt; ++k) {
                    const block_q8_1_act& xb = moe_q8[(size_t(toks[k]) * n_slots + slots[k]) * nb_q8 + b];
                    float xv = xb.d * float(xb.qs[lane]);
                    p0[k] += w0 * xv;
                    p1[k] += w1 * xv;
                }
            }
            for (int k = 0; k < cnt; ++k) {
                float v0 = warp_sum32(p0[k]), v1 = warp_sum32(p1[k]);
                if (lane == 0) {
                    int t = toks[k], sl = slots[k];
                    float w = top_w[t * top_k + sl];
                    acc0[t] += w * v0; acc1[t] += w * v1;
                }
            }
        }
    } else {
        // Q5_K Down
        int c = lane >> 3, off = (lane & 7) << 2;
        int sh1 = c << 1, sh2 = (c << 1) + 1;
        for (int u = 0; u < n_uniq; ++u) {
            int e = uniq_exp[u], cnt = uniq_cnt[u];
            const int8_t* toks = uniq_toks + u * 8;
            const int8_t* slots = uniq_slots + u * 8;
            const block_q5_K* r0 = reinterpret_cast<const block_q5_K*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down);
            const block_q5_K* r1 = reinterpret_cast<const block_q5_K*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row1) * rb_down);
            float p0[MT], p1[MT];
            #pragma unroll
            for (int k = 0; k < MT; ++k) { p0[k] = 0.0f; p1[k] = 0.0f; }
            for (int b = 0; b < nb_k; ++b) {
                const block_q5_K& b0 = r0[b]; const block_q5_K& b1 = r1[b];
                float d0 = d_fp16_to_f32(b0.d), dm0 = -0.125f * d_fp16_to_f32(b0.dmin);
                float d1 = d_fp16_to_f32(b1.d), dm1 = -0.125f * d_fp16_to_f32(b1.dmin);
                uint32_t s01, m01, s02, m02, s11, m11, s12, m12;
                get_scale_min_k4_pair_fast(c, b0.scales, s01, m01, s02, m02);
                get_scale_min_k4_pair_fast(c, b1.scales, s11, m11, s12, m12);
                uint32_t q0, qh0, q1, qh1;
                memcpy(&q0, b0.qs + (c << 5) + off, 4); memcpy(&qh0, b0.qh + off, 4);
                memcpy(&q1, b1.qs + (c << 5) + off, 4); memcpy(&qh1, b1.qh + off, 4);
                int32_t ql0 = int32_t((q0 & 0x0F0F0F0Fu) | (((qh0 >> sh1) & 0x01010101u) << 4));
                int32_t qh_0 = int32_t(((q0 >> 4) & 0x0F0F0F0Fu) | (((qh0 >> sh2) & 0x01010101u) << 4));
                int32_t ql1 = int32_t((q1 & 0x0F0F0F0Fu) | (((qh1 >> sh1) & 0x01010101u) << 4));
                int32_t qh_1 = int32_t(((q1 >> 4) & 0x0F0F0F0Fu) | (((qh1 >> sh2) & 0x01010101u) << 4));
                float d01 = d0 * float(s01), d02 = d0 * float(s02), mm01 = dm0 * float(m01), mm02 = dm0 * float(m02);
                float d11 = d1 * float(s11), d12 = d1 * float(s12), mm11 = dm1 * float(m11), mm12 = dm1 * float(m12);
                int q8_base = (b << 3) + (c << 1);
                for (int k = 0; k < cnt; ++k) {
                    size_t xb_base = (size_t(toks[k]) * n_slots + slots[k]) * nb_q8;
                    const block_q8_1_act& x1 = moe_q8[xb_base + q8_base];
                    const block_q8_1_act& x2 = moe_q8[xb_base + q8_base + 1];
                    int32_t x1_4, x2_4;
                    memcpy(&x1_4, x1.qs + off, 4); memcpy(&x2_4, x2.qs + off, 4);
                    float dx1 = x1.d, dx2 = x2.d, sx1 = x1.s, sx2 = x2.s;
                    p0[k] += d01 * dx1 * float(__builtin_amdgcn_sudot4(true, ql0, true, x1_4, 0, false))
                           + d02 * dx2 * float(__builtin_amdgcn_sudot4(true, qh_0, true, x2_4, 0, false))
                           + mm01 * sx1 + mm02 * sx2;
                    p1[k] += d11 * dx1 * float(__builtin_amdgcn_sudot4(true, ql1, true, x1_4, 0, false))
                           + d12 * dx2 * float(__builtin_amdgcn_sudot4(true, qh_1, true, x2_4, 0, false))
                           + mm11 * sx1 + mm12 * sx2;
                }
            }
            for (int k = 0; k < cnt; ++k) {
                float v0 = warp_sum32(p0[k]), v1 = warp_sum32(p1[k]);
                if (lane == 0) {
                    int t = toks[k], sl = slots[k];
                    float w = top_w[t * top_k + sl];
                    acc0[t] += w * v0; acc1[t] += w * v1;
                }
            }
        }
    }

    // Shared expert Down (slot top_k inside moe_q8)
    float sh0[MT], sh1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { sh0[m] = 0.0f; sh1[m] = 0.0f; }
    if (t_dsh == GGML_HALO_Q4_1 || t_dsh == GGML_HALO_Q4_0 || t_dsh == GGML_HALO_Q4_1_64 || t_dsh == GGML_HALO_Q4_0_64) {
        int sub_blk = lane >> 2, sub_i = (lane & 3) << 2;
        size_t sc_off = size_t(nb_q8) * 16;
        const uint8_t* r0 = W_down_sh + size_t(row0) * rb_dsh;
        const uint8_t* r1 = W_down_sh + size_t(row1) * rb_dsh;
        for (int b = sub_blk; b < nb_q8; b += 8) {
            int qoff = (b << 4) + sub_i;
            uint32_t q0 = *reinterpret_cast<const uint32_t*>(r0 + qoff);
            uint32_t q1 = *reinterpret_cast<const uint32_t*>(r1 + qoff);
            int32_t ql0 = int32_t(q0 & 0x0F0F0F0Fu), qh0 = int32_t((q0 >> 4) & 0x0F0F0F0Fu);
            int32_t ql1 = int32_t(q1 & 0x0F0F0F0Fu), qh1 = int32_t((q1 >> 4) & 0x0F0F0F0Fu);
            float d0, mq0, d1, mq1;
            if (t_dsh == GGML_HALO_Q4_1 || t_dsh == GGML_HALO_Q4_1_64) {
                int sb = (t_dsh == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
                float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
                float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
                d0 = s0.x; mq0 = 0.25f * s0.y; d1 = s1.x; mq1 = 0.25f * s1.y;
            } else {
                int sb = (t_dsh == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
                d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]); mq0 = -2.0f * d0;
                d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]); mq1 = -2.0f * d1;
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * n_slots + top_k) * nb_q8 + b];
                int32_t xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 4); memcpy(&xhi, xb.qs + 16 + sub_i, 4);
                int32_t dot0 = __builtin_amdgcn_sudot4(true, qh0, true, xhi, __builtin_amdgcn_sudot4(true, ql0, true, xlo, 0, false), false);
                int32_t dot1 = __builtin_amdgcn_sudot4(true, qh1, true, xhi, __builtin_amdgcn_sudot4(true, ql1, true, xlo, 0, false), false);
                sh0[m] += d0 * xb.d * float(dot0) + mq0 * xb.s;
                sh1[m] += d1 * xb.d * float(dot1) + mq1 * xb.s;
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) { sh0[m] = warp_sum32(sh0[m]); sh1[m] = warp_sum32(sh1[m]); }
    } else if (t_dsh == GGML_HALO_Q8_0) {
        int sub_blk = lane >> 2, sub_i = (lane & 3) << 3;
        size_t sc_off = size_t(nb_q8) * 32;
        const uint8_t* r0 = W_down_sh + size_t(row0) * rb_dsh;
        const uint8_t* r1 = W_down_sh + size_t(row1) * rb_dsh;
        const __half* ds0 = reinterpret_cast<const __half*>(r0 + sc_off);
        const __half* ds1 = reinterpret_cast<const __half*>(r1 + sc_off);
        for (int b = sub_blk; b < nb_q8; b += 8) {
            int2 w0 = *reinterpret_cast<const int2*>(r0 + (b << 5) + sub_i);
            int2 w1 = *reinterpret_cast<const int2*>(r1 + (b << 5) + sub_i);
            float d0 = __half2float(ds0[b]), d1 = __half2float(ds1[b]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * n_slots + top_k) * nb_q8 + b];
                int2 x8; memcpy(&x8, xb.qs + sub_i, 8);
                int32_t dot0 = __builtin_amdgcn_sudot4(true, w0.y, true, x8.y, __builtin_amdgcn_sudot4(true, w0.x, true, x8.x, 0, false), false);
                int32_t dot1 = __builtin_amdgcn_sudot4(true, w1.y, true, x8.y, __builtin_amdgcn_sudot4(true, w1.x, true, x8.x, 0, false), false);
                sh0[m] += d0 * xb.d * float(dot0);
                sh1[m] += d1 * xb.d * float(dot1);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) { sh0[m] = warp_sum32(sh0[m]); sh1[m] = warp_sum32(sh1[m]); }
    } else if (t_dsh == GGML_Q8_0) {
        int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
        const block_q8_0* r0 = reinterpret_cast<const block_q8_0*>(W_down_sh + size_t(row0) * rb_dsh);
        const block_q8_0* r1 = reinterpret_cast<const block_q8_0*>(W_down_sh + size_t(row1) * rb_dsh);
        for (int b = sub_blk; b < nb_q8; b += 4) {
            int32_t w0, w1; memcpy(&w0, r0[b].qs + sub_i, 4); memcpy(&w1, r1[b].qs + sub_i, 4);
            float d0 = d_fp16_to_f32(r0[b].d), d1 = d_fp16_to_f32(r1[b].d);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * n_slots + top_k) * nb_q8 + b];
                int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                sh0[m] += d0 * xb.d * float(__builtin_amdgcn_sudot4(true, w0, true, x4, 0, false));
                sh1[m] += d1 * xb.d * float(__builtin_amdgcn_sudot4(true, w1, true, x4, 0, false));
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) { sh0[m] = warp_sum32(sh0[m]); sh1[m] = warp_sum32(sh1[m]); }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            out_buf[size_t(m) * D + row0] = __fmul_rn(sh_gate[m], sh0[m]) + acc0[m];
            out_buf[size_t(m) * D + row1] = __fmul_rn(sh_gate[m], sh1[m]) + acc1[m];
        }
    }
}

// Hybrid M_TILE=128 / 64 / 32 padded bucket builder:
__global__ void k_moe_build_padded_buckets(
    const int32_t* __restrict__ top_idx, int32_t* __restrict__ exp_pad_offsets,
    int32_t* __restrict__ pad_to_pair, int32_t* __restrict__ pair_to_pad, int T, int n_experts = 256, int top_k = 8)
{
    int e = threadIdx.x, total = top_k * T, cnt = 0;
    for (int i = 0; i < total; ++i) if (top_idx[i] == e) cnt++;
    __shared__ int s_cnt[512], s_pad[512];
    s_cnt[e] = cnt;
    __syncthreads();
    if (e == 0) {
        int acc = 0;
        for (int i = 0; i < n_experts; ++i) {
            s_pad[i] = acc;
            exp_pad_offsets[i] = acc;
            int c = s_cnt[i];
            int p = (c == 0) ? 0 : ((c <= 16) ? 16 : ((c <= 32) ? 32 : ((c <= 64) ? 64 : ((c + 127) & ~127))));
            acc += p;
        }
        exp_pad_offsets[n_experts] = acc;
    }
    __syncthreads();
    int wp = s_pad[e];
    int p = (cnt == 0) ? 0 : ((cnt <= 16) ? 16 : ((cnt <= 32) ? 32 : ((cnt <= 64) ? 64 : ((cnt + 127) & ~127))));
    int end_pad = wp + p;
    for (int i = 0; i < total; ++i) {
        if (top_idx[i] == e) { pad_to_pair[wp] = i; pair_to_pad[i] = wp; wp++; }
    }
    while (wp < end_pad) { pad_to_pair[wp] = -1; wp++; }
}

__global__ void k_moe_gather_x_padded_fp16(
    const float* __restrict__ X, const int32_t* __restrict__ pad_to_pair,
    __half* __restrict__ X_pad_fp16, int total_pad, int D = 2048, int top_k = 8)
{
    int d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4, p = blockIdx.y;
    if (d4 >= D || p >= total_pad) return;
    int pair = pad_to_pair[p];
    __half2* dst2 = reinterpret_cast<__half2*>(X_pad_fp16 + size_t(p) * D + d4);
    if (pair >= 0) {
        int tok = (top_k == 8) ? (pair >> 3) : (pair / top_k);
        float4 v = *reinterpret_cast<const float4*>(X + size_t(tok) * D + d4);
        dst2[0] = __floats2half2_rn(v.x, v.y);
        dst2[1] = __floats2half2_rn(v.z, v.w);
    } else {
        __half2 z = __floats2half2_rn(0.0f, 0.0f);
        dst2[0] = z; dst2[1] = z;
    }
}

// Fused SiLU * Up on interleaved [gate(FF), up(FF)] FP16 rows -> inter[FF] FP16!
__global__ void k_silu_mul_gu_fp16(const __half* __restrict__ gu_fp16, __half* __restrict__ inter_fp16, int n_rows, int FF = 512) {
    int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= FF || r >= n_rows) return;
    const __half* row = gu_fp16 + size_t(r) * (2 * FF);
    float g = __half2float(row[d]);
    float u = __half2float(row[FF + d]);
    inter_fp16[size_t(r) * FF + d] = __float2half((g / (1.0f + expf(-g))) * u);
}

__global__ void k_moe_unpermute_reduce_fp16(
    const __half* __restrict__ down_pad_fp16, const int32_t* __restrict__ pair_to_pad,
    const float* __restrict__ top_w, const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate, float* __restrict__ out_buf, int T, int D = 2048, int top_k = 8)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float acc = sh_out[size_t(t) * D + d] * sh_gate[t];
    for (int slot = 0; slot < top_k; ++slot) {
        int pair = t * top_k + slot;
        acc += top_w[pair] * __half2float(down_pad_fp16[size_t(pair_to_pad[pair]) * D + d]);
    }
    out_buf[size_t(t) * D + d] = acc;
}

__global__ void k_moe_build_buckets(
    const int32_t* __restrict__ top_idx, int32_t* __restrict__ exp_offsets,
    int32_t* __restrict__ sorted_pairs, int32_t* __restrict__ pair_to_sorted, int T, int n_experts = 256, int top_k = 8)
{
    int e = threadIdx.x, total = top_k * T, cnt = 0;
    for (int i = 0; i < total; ++i) if (top_idx[i] == e) cnt++;
    __shared__ int s_cnt[512];
    s_cnt[e] = cnt;
    __syncthreads();
    if (e == 0) {
        int acc = 0;
        for (int i = 0; i < n_experts; ++i) { int c = s_cnt[i]; s_cnt[i] = acc; exp_offsets[i] = acc; acc += c; }
        exp_offsets[n_experts] = acc;
    }
    __syncthreads();
    int wp = s_cnt[e];
    for (int i = 0; i < total; ++i) {
        if (top_idx[i] == e) { sorted_pairs[wp] = i; pair_to_sorted[i] = wp; wp++; }
    }
}

__global__ void k_moe_gather_x_fp16(
    const float* __restrict__ X, const int32_t* __restrict__ sorted_pairs,
    __half* __restrict__ X_sorted_fp16, int n_pairs, int D = 2048, int top_k = 8)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x, p = blockIdx.y;
    if (d >= D || p >= n_pairs) return;
    int tok = (top_k == 8) ? (sorted_pairs[p] >> 3) : (sorted_pairs[p] / top_k);
    X_sorted_fp16[size_t(p) * D + d] = __float2half(X[size_t(tok) * D + d]);
}

__global__ void k_silu_mul_to_fp16(const float* __restrict__ g, const float* __restrict__ u, __half* __restrict__ out_fp16, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { float gv = g[i]; out_fp16[i] = __float2half((gv / (1.0f + expf(-gv))) * u[i]); }
}

__global__ void k_moe_unpermute_reduce(
    const float* __restrict__ down_sorted, const int32_t* __restrict__ pair_to_sorted,
    const float* __restrict__ top_w, const float* __restrict__ sh_out,
    const float* __restrict__ sh_gate, float* __restrict__ out_buf, int T, int D = 2048, int top_k = 8)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float acc = sh_out[size_t(t) * D + d] * sh_gate[t];
    for (int slot = 0; slot < top_k; ++slot) {
        int pair = t * top_k + slot;
        acc += top_w[pair] * down_sorted[size_t(pair_to_sorted[pair]) * D + d];
    }
    out_buf[size_t(t) * D + d] = acc;
}

__global__ void k_silu_mul_inplace(float* __restrict__ g, const float* __restrict__ u, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { float gv = g[i]; g[i] = (gv / (1.0f + expf(-gv))) * u[i]; }
}

// ============================================================================
// MTP Helpers (blk.40) + Batched Argmax!
// ============================================================================
__global__ void k_rmsnorm_1d(const float* __restrict__ X, const float* __restrict__ W, float* __restrict__ Y, int D, float eps) {
    int t = blockIdx.x;
    const float* x = X + size_t(t) * D;
    float* y = Y + size_t(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[i] * x[i];
    ss = warp_sum32(ss);
    __shared__ float smem[8];
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += smem[w]; smem[0] = rsqrtf(tot / float(D) + eps); }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = x[i] * inv * W[i];
}

__global__ void k_mtp_concat(
    const float* __restrict__ e_norm, const float* __restrict__ h_norm,
    float* __restrict__ eh_cat, int D, int hc, int T)
{
    int d = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, t = blockIdx.z;
    if (d >= D) return;
    size_t dst_off = (size_t(t) * hc + s) * (2 * D);
    eh_cat[dst_off + d]     = e_norm[size_t(t) * D + d];
    eh_cat[dst_off + D + d] = h_norm[(size_t(t) * hc + s) * D + d];
}

__global__ void k_argmax_batch(const float* __restrict__ logits, int V, int32_t* __restrict__ out_idx) {
    int t = blockIdx.x;
    const float* row = logits + size_t(t) * V;
    __shared__ float s_val[8];
    __shared__ int   s_idx[8];
    float best_v = -1e30f; int best_i = 0;
    for (int i = threadIdx.x; i < V; i += blockDim.x) { float v = row[i]; if (v > best_v) { best_v = v; best_i = i; } }
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down(best_v, off, 32); int oi = __shfl_down(best_i, off, 32);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    if ((threadIdx.x & 31) == 0) { s_val[threadIdx.x >> 5] = best_v; s_idx[threadIdx.x >> 5] = best_i; }
    __syncthreads();
    if (threadIdx.x == 0) {
        float gv = -1e30f; int gi = 0;
        for (int w = 0; w < 8; ++w) if (s_val[w] > gv) { gv = s_val[w]; gi = s_idx[w]; }
        out_idx[t] = gi;
    }
}

// Single-pass GPU Top-32 logit extractor (0.02 ms, eliminates 1 MB full-vocab CPU sort!)
// Grid: T, Block: 256. Outputs top-32 (val, idx) per token sorted descending!
__global__ void k_topk32_batch(
    const float* __restrict__ logits, int V,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx)
{
    int t = blockIdx.x, tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    const float* row = logits + size_t(t) * V;

    // Each thread keeps its own top-4 across V/256 elements (1024 candidates total in LDS!)
    float tv[4] = {-1e30f, -1e30f, -1e30f, -1e30f};
    int   ti[4] = {0, 0, 0, 0};
    for (int i = tid; i < V; i += 256) {
        float v = row[i];
        if (v > tv[3]) {
            if (v > tv[0]) { tv[3]=tv[2]; ti[3]=ti[2]; tv[2]=tv[1]; ti[2]=ti[1]; tv[1]=tv[0]; ti[1]=ti[0]; tv[0]=v; ti[0]=i; }
            else if (v > tv[1]) { tv[3]=tv[2]; ti[3]=ti[2]; tv[2]=tv[1]; ti[2]=ti[1]; tv[1]=v; ti[1]=i; }
            else if (v > tv[2]) { tv[3]=tv[2]; ti[3]=ti[2]; tv[2]=v; ti[2]=i; }
            else { tv[3]=v; ti[3]=i; }
        }
    }
    __shared__ float s_v[1024], w_v[8];
    __shared__ int   s_i[1024], w_i[8], best_slot;
    #pragma unroll
    for (int k = 0; k < 4; ++k) { s_v[k * 256 + tid] = tv[k]; s_i[k * 256 + tid] = ti[k]; }
    __syncthreads();

    // 32 parallel block-argmax passes over 1024 LDS entries!
    for (int r = 0; r < 32; ++r) {
        float bv = -1e30f; int bi = -1;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int sl = k * 256 + tid;
            if (s_v[sl] > bv) { bv = s_v[sl]; bi = sl; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off, 32);
            int   oi = __shfl_down(bi, off, 32);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) { w_v[wave] = bv; w_i[wave] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f; int gi = 0;
            for (int w = 0; w < 8; ++w) if (w_v[w] > gv) { gv = w_v[w]; gi = w_i[w]; }
            out_val[t * 32 + r] = gv;
            out_idx[t * 32 + r] = s_i[gi];
            best_slot = gi;
            s_v[gi] = -1e30f;
        }
        __syncthreads();
    }
}

// Multi-block parallel GPU Top-32 extractor (32 CUs scan V in parallel -> 0.02ms instead of 0.35ms!)
// Stage 1: Grid = dim3(32, T), Block = 256 -> writes 32*32 = 1024 candidates per token to tmp_val/tmp_idx.
__global__ void k_topk32_stage1(
    const float* __restrict__ logits, int V,
    float* __restrict__ tmp_val, int32_t* __restrict__ tmp_idx)
{
    int p = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    int chunk = (V + 31) >> 5;
    int i0 = p * chunk, i1 = min(V, i0 + chunk);
    const float* row = logits + size_t(t) * V;

    float tv[2] = {-1e30f, -1e30f};
    int   ti[2] = {0, 0};
    for (int i = i0 + tid; i < i1; i += 256) {
        float v = row[i];
        if (v > tv[1]) {
            if (v > tv[0]) { tv[1] = tv[0]; ti[1] = ti[0]; tv[0] = v; ti[0] = i; }
            else           { tv[1] = v; ti[1] = i; }
        }
    }
    __shared__ float s_v[512], w_v[8];
    __shared__ int   s_i[512], w_i[8];
    s_v[tid] = tv[0]; s_i[tid] = ti[0];
    s_v[256 + tid] = tv[1]; s_i[256 + tid] = ti[1];
    __syncthreads();

    size_t base = (size_t(t) * 32 + p) * 32;
    for (int r = 0; r < 32; ++r) {
        float bv = (s_v[tid] >= s_v[256 + tid]) ? s_v[tid] : s_v[256 + tid];
        int   bi = (s_v[tid] >= s_v[256 + tid]) ? tid : (256 + tid);
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off, 32);
            int   oi = __shfl_down(bi, off, 32);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) { w_v[wave] = bv; w_i[wave] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f; int gi = 0;
            for (int w = 0; w < 8; ++w) if (w_v[w] > gv) { gv = w_v[w]; gi = w_i[w]; }
            tmp_val[base + r] = gv;
            tmp_idx[base + r] = s_i[gi];
            s_v[gi] = -1e30f;
        }
        __syncthreads();
    }
}

// Stage 2: Grid = T, Block = 256 -> merges 1024 candidates into final sorted top-32!
__global__ void k_topk32_stage2(
    const float* __restrict__ tmp_val, const int32_t* __restrict__ tmp_idx,
    float* __restrict__ out_val, int32_t* __restrict__ out_idx)
{
    int t = blockIdx.x, tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    __shared__ float s_v[1024], w_v[8];
    __shared__ int   s_i[1024], w_i[8];
    size_t base = size_t(t) * 1024;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        s_v[k * 256 + tid] = tmp_val[base + k * 256 + tid];
        s_i[k * 256 + tid] = tmp_idx[base + k * 256 + tid];
    }
    __syncthreads();
    for (int r = 0; r < 32; ++r) {
        float bv = -1e30f; int bi = 0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int sl = k * 256 + tid;
            if (s_v[sl] > bv) { bv = s_v[sl]; bi = sl; }
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float ov = __shfl_down(bv, off, 32);
            int   oi = __shfl_down(bi, off, 32);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) { w_v[wave] = bv; w_i[wave] = bi; }
        __syncthreads();
        if (tid == 0) {
            float gv = -1e30f; int gi = 0;
            for (int w = 0; w < 8; ++w) if (w_v[w] > gv) { gv = w_v[w]; gi = w_i[w]; }
            out_val[t * 32 + r] = gv;
            out_idx[t * 32 + r] = s_i[gi];
            s_v[gi] = -1e30f;
        }
        __syncthreads();
    }
}

// ============================================================================
// Runtime LoRA Low-Rank Projection Kernels: Y[t, n] += eff_scale * (X @ A^T) @ B^T
// ============================================================================
// Step 1: tmp[t, r] = sum_k A[r, k] * X[t, k], Grid = dim3(R, T), Block = 256
__global__ void k_lora_down(
    const float* __restrict__ X, const float* __restrict__ A,
    float* __restrict__ tmp, int K, int R)
{
    int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* xt = X + size_t(t) * size_t(K);
    const float* ar = A + size_t(r) * size_t(K);
    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) acc += ar[k] * xt[k];
    acc = warp_sum32(acc);
    __shared__ float sm[8];
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm[w];
        tmp[size_t(t) * size_t(R) + r] = s;
    }
}

// Step 2: Y[t, n] += eff_scale * sum_r B[n, r] * tmp[t, r], Grid = dim3((N + 255) / 256, T), Block = 256
__global__ void k_lora_up_add(
    const float* __restrict__ tmp, const float* __restrict__ B,
    float* __restrict__ Y, int N, int R, float eff_scale)
{
    int n = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (n >= N) return;
    const float* tt = tmp + size_t(t) * size_t(R);
    const float* bn = B + size_t(n) * size_t(R);
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) acc += bn[r] * tt[r];
    Y[size_t(t) * size_t(N) + n] += eff_scale * acc;
}

// ============================================================================
// GPU-Chained Multi-Step MTP Pick + Bit-Exact Draft Embedding Dequant Kernel
// Grid = dim3(B) (B=1 single-slot, B=2 dual-slot), Block = dim3(256)
// Picks greedy (temp <= 0) or filtered top-32 sampled (temp > 0) draft_idx,
// stores out_picked[b], and optionally dequantizes row draft_idx directly into
// out_emb[b * n_embd] (100% bit-exact with dequant_row_{iq4_nl,q8_0}_host).
// ============================================================================
struct MtpChainParams {
    float temp;
    float top_p;
    float min_p;
    int32_t top_k;
    float u[8];
};

__global__ void k_mtp_pick_and_embed(
    const float* __restrict__ topk_val, const int32_t* __restrict__ topk_idx,
    const MtpChainParams* __restrict__ params, int step,
    int32_t* __restrict__ out_picked,
    const uint8_t* __restrict__ draft_tok_emb, uint32_t emb_type, size_t emb_row_bytes,
    float* __restrict__ out_emb, int n_embd)
{
    int b = blockIdx.x;
    int tid = threadIdx.x;
    __shared__ int32_t smem_picked;

    if (tid == 0) {
        const float*   val = topk_val + size_t(b) * 32;
        const int32_t* idx = topk_idx + size_t(b) * 32;
        const MtpChainParams p = params[b];
        int32_t picked = idx[0];
        if (p.temp > 0.0f) {
            int K = (p.top_k > 0 && p.top_k < 32) ? p.top_k : 32;
            float mx = val[0];
            float inv_t = 1.0f / p.temp;
            float probs[32];
            float sum = 0.0f;
            for (int i = 0; i < K; ++i) {
                probs[i] = expf((val[i] - mx) * inv_t);
                sum += probs[i];
            }
            float inv_s = (sum > 0.0f) ? (1.0f / sum) : 1.0f;
            for (int i = 0; i < K; ++i) probs[i] *= inv_s;

            if (p.min_p > 0.0f && p.min_p < 1.0f && K > 1) {
                float thresh = p.min_p * probs[0];
                int cut = 1;
                while (cut < K && probs[cut] >= thresh) ++cut;
                if (cut < K) {
                    float nsum = 0.0f;
                    for (int i = 0; i < cut; ++i) nsum += probs[i];
                    if (nsum > 0.0f) {
                        float r = 1.0f / nsum;
                        for (int i = 0; i < cut; ++i) probs[i] *= r;
                    }
                    K = cut;
                }
            }
            if (p.top_p > 0.0f && p.top_p < 1.0f) {
                float cum = 0.0f;
                int cut = K;
                for (int i = 0; i < K; ++i) {
                    cum += probs[i];
                    if (cum >= p.top_p) { cut = i + 1; break; }
                }
                float nsum = 0.0f;
                for (int i = 0; i < cut; ++i) nsum += probs[i];
                if (nsum > 0.0f) {
                    float r = 1.0f / nsum;
                    for (int i = 0; i < cut; ++i) probs[i] *= r;
                }
                K = cut;
            }
            float u = p.u[step];
            float cum = 0.0f;
            int chosen = (K > 0) ? (K - 1) : 0;
            for (int i = 0; i < K; ++i) {
                cum += probs[i];
                if (u <= cum) { chosen = i; break; }
            }
            picked = idx[chosen];
        }
        smem_picked = picked;
        if (out_picked) out_picked[b] = picked;
    }
    __syncthreads();

    if (!out_emb || !draft_tok_emb) return;
    int32_t picked = smem_picked;
    const uint8_t* row = draft_tok_emb + size_t(picked) * emb_row_bytes;
    float* dst = out_emb + size_t(b) * size_t(n_embd);
    int nb = n_embd >> 5;

    static constexpr int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
    };

    if (emb_type == GGML_IQ4_NL) {
        for (int blk = tid >> 2; blk < nb; blk += 64) {
            int sub = tid & 3;
            const uint8_t* bp = row + size_t(blk) * 18;
            __half dh;
            memcpy(&dh, bp, 2);
            float d = __half2float(dh);
            const uint8_t* qs = bp + 2;
            int j0 = sub * 4;
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint8_t q = qs[j0 + k];
                dst[blk * 32 + j0 + k]      = d * float(kIq4Nl[q & 0xF]);
                dst[blk * 32 + j0 + k + 16] = d * float(kIq4Nl[q >> 4]);
            }
        }
    } else {
        for (int blk = tid >> 2; blk < nb; blk += 64) {
            int sub = tid & 3;
            const uint8_t* bp = row + size_t(blk) * 34;
            __half dh;
            memcpy(&dh, bp, 2);
            float d = __half2float(dh);
            const int8_t* qs = reinterpret_cast<const int8_t*>(bp + 2);
            int j0 = sub * 8;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dst[blk * 32 + j0 + k] = d * float(qs[j0 + k]);
            }
        }
    }
}

// ============================================================================
// Native DFlash2 Parallel Block-Diffusion Drafter Kernels (HIP, exact FP32/BF16)
// ============================================================================

__device__ __forceinline__ float dflash_bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

__device__ __forceinline__ uint16_t dflash_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

// Capture target layer's [T, H] attention-stage hidden state into dst[t, slot_idx * H + c].
__global__ void k_dflash_capture_aux(
    const float* __restrict__ src, float* __restrict__ dst,
    int T, int H, int n_slots, int slot_idx)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c < H && t < T) {
        dst[(size_t(t) * n_slots + slot_idx) * H + c] = src[size_t(t) * H + c];
    }
}

// Standard RMSNorm (y = x * rsqrt(mean(x^2) + eps) * w), exact FP32. Grid: T, Block: 256.
__global__ void k_dflash_rmsnorm_f32(
    const float* __restrict__ x, const float* __restrict__ w,
    float* __restrict__ y, int T, int H, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    const float* xr = x + size_t(t) * H;
    float* yr = y + size_t(t) * H;
    float ss = 0.0f;
    for (int i = tid; i < H; i += 256) {
        float v = xr[i];
        ss += v * v;
    }
    ss = warp_sum32(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int i = tid; i < H; i += 256) {
        yr[i] = xr[i] * inv * w[i];
    }
}

// Context KV materialization: per-(token, kv_head) K-RMSNorm + NeoX split-half RoPE + BF16 ring-buffer KV store.
// Grid: dim3(n_kv_heads, N), Block: 64 (half_dim = head_dim / 2 = 64).
__global__ void k_dflash_ctx_kv_store(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    const float* __restrict__ k_norm_w,
    uint16_t* __restrict__ k_cache, uint16_t* __restrict__ v_cache,
    int pos0, int N, int n_kv_heads, int head_dim, int swa_window,
    float eps, double rope_theta)
{
    int h = blockIdx.x;
    int t = blockIdx.y;
    int i = threadIdx.x;
    int half_d = head_dim >> 1;
    if (h >= n_kv_heads || t >= N || i >= half_d) return;

    int kv_dim = n_kv_heads * head_dim;
    const float* kr = k_in + size_t(t) * kv_dim + h * head_dim;
    const float* vr = v_in + size_t(t) * kv_dim + h * head_dim;

    float k0 = kr[i];
    float k1 = kr[i + half_d];
    float ss = k0 * k0 + k1 * k1;
    ss = warp_sum32(ss);
    __shared__ float smem[4];
    int wave = i >> 5, lane = i & 31;
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    int n_waves = (half_d + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < n_waves; ++w) tot += smem[w];
    float inv = rsqrtf(tot / float(head_dim) + eps);

    k0 = k0 * inv * k_norm_w[i];
    k1 = k1 * inv * k_norm_w[i + half_d];

    int pos = pos0 + t;
    double inv_freq = pow(rope_theta, -2.0 * double(i) / double(head_dim));
    double ang = double(pos) * inv_freq;
    float c = float(cos(ang));
    float s = float(sin(ang));
    float rk0 = k0 * c - k1 * s;
    float rk1 = k1 * c + k0 * s;

    int slot = pos % swa_window;
    size_t out_off = (size_t(slot) * n_kv_heads + h) * head_dim;
    k_cache[out_off + i]          = dflash_f32_to_bf16(rk0);
    k_cache[out_off + i + half_d] = dflash_f32_to_bf16(rk1);
    v_cache[out_off + i]          = dflash_f32_to_bf16(vr[i]);
    v_cache[out_off + i + half_d] = dflash_f32_to_bf16(vr[i + half_d]);
}

// Draft block in-place QK RMSNorm + NeoX split-half RoPE (FP32, HIP-Graph safe via d_pos0!).
// Grid: dim3(n_q_heads + n_kv_heads, B), Block: 64.
__global__ void k_dflash_block_qk_norm_rope(
    float* __restrict__ q_buf, float* __restrict__ k_buf,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ d_pos0, int B, int n_q_heads, int n_kv_heads, int head_dim,
    float eps, double rope_theta)
{
    int bh = blockIdx.x;
    int t  = blockIdx.y;
    int i  = threadIdx.x;
    int half_d = head_dim >> 1;
    if (t >= B || i >= half_d) return;

    bool is_q = (bh < n_q_heads);
    int h = is_q ? bh : (bh - n_q_heads);
    if (!is_q && h >= n_kv_heads) return;

    float* row = is_q
        ? (q_buf + size_t(t) * (n_q_heads * head_dim) + h * head_dim)
        : (k_buf + size_t(t) * (n_kv_heads * head_dim) + h * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    float x0 = row[i];
    float x1 = row[i + half_d];
    float ss = x0 * x0 + x1 * x1;
    ss = warp_sum32(ss);
    __shared__ float smem[4];
    int wave = i >> 5, lane = i & 31;
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    int n_waves = (half_d + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < n_waves; ++w) tot += smem[w];
    float inv = rsqrtf(tot / float(head_dim) + eps);

    x0 = x0 * inv * nw[i];
    x1 = x1 * inv * nw[i + half_d];

    int pos = d_pos0[0] + t;
    double inv_freq = pow(rope_theta, -2.0 * double(i) / double(head_dim));
    double ang = double(pos) * inv_freq;
    float c = float(cos(ang));
    float s = float(sin(ang));
    row[i]          = x0 * c - x1 * s;
    row[i + half_d] = x1 * c + x0 * s;
}

// DFlash2 side-0 grouped dynamic conv prepare:
//   y[t, c] = sum_{j=0..taps-1, t>=j} (base0[j, c] + coeff[t, j * G + g]) * x[t - j, c]
// Grid: dim3((H + 255) / 256, B), Block: 256.
__global__ void k_dflash_conv_prepare(
    const float* __restrict__ coeff, const float* __restrict__ x,
    const float* __restrict__ base0, float* __restrict__ y,
    int B, int H, int taps, int G)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= H || t >= B) return;
    int gs = H / G;
    int g = c / gs;
    int nc = 2 * taps * G;
    float acc = 0.0f;
    for (int j = 0; j < taps; ++j) {
        if (t >= j) {
            float d0 = coeff[size_t(t) * nc + j * G + g];
            // Round delta to BF16 as in SGLang reference conv_prepare
            d0 = dflash_bf16_to_f32(dflash_f32_to_bf16(d0));
            float coef = base0[size_t(j) * H + c] + d0;
            acc += coef * x[size_t(t - j) * H + c];
        }
    }
    y[size_t(t) * H + c] = dflash_bf16_to_f32(dflash_f32_to_bf16(acc));
}

// DFlash2 side-1 grouped dynamic conv + residual add + next RMSNorm in one fused launch!
//   conv_out[t, c] = sum_{j=0..taps-1, t>=j} (base1[j, c] + coeff[t, (taps + j) * G + g]) * x[t - j, c]
//   res_out[t, c]  = bf16(conv_out[t, c]) + residual[t, c]
//   y_norm[t, c]   = RMSNorm(res_out[t, c], norm_w[c], eps)
// Grid: B, Block: 256 (each thread handles H / 256 = 8 channels for H = 2048).
__global__ void k_dflash_conv_finish_add_rmsnorm(
    const float* __restrict__ x, const float* __restrict__ coeff,
    const float* __restrict__ base1, const float* residual,
    const float* __restrict__ norm_w,
    float* __restrict__ y_norm, float* res_out,
    int B, int H, int taps, int G, float eps)
{
    int t = blockIdx.x;
    if (t >= B) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    int gs = H / G;
    int nc = 2 * taps * G;

    float s_reg[32];
    float ss = 0.0f;
    int k_idx = 0;
    for (int c = tid; c < H; c += 256) {
        int g = c / gs;
        float acc = 0.0f;
        for (int j = 0; j < taps; ++j) {
            if (t >= j) {
                float d1 = coeff[size_t(t) * nc + (taps + j) * G + g];
                d1 = dflash_bf16_to_f32(dflash_f32_to_bf16(d1));
                float coef = base1[size_t(j) * H + c] + d1;
                acc += coef * x[size_t(t - j) * H + c];
            }
        }
        float conv_bf16 = dflash_bf16_to_f32(dflash_f32_to_bf16(acc));
        float s = conv_bf16 + residual[size_t(t) * H + c];
        res_out[size_t(t) * H + c] = s;
        s_reg[k_idx++] = s;
        ss += s * s;
    }

    ss = warp_sum32(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / float(H) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    k_idx = 0;
    for (int c = tid; c < H; c += 256) {
        y_norm[size_t(t) * H + c] = s_reg[k_idx++] * inv * norm_w[c];
    }
}

// DFlash2 Causal Sliding-Window GQA Attention over [ctx KV ring buffer (BF16), draft block KV (FP32)].
// Specialized for head_dim = 128: 4 waves x 32 lanes (each lane holds 4 contiguous dims -> ZERO barriers inside key loop!).
// Grid: dim3(n_q_heads, B), Block: 128.
__global__ void k_dflash_attn_causal_swa(
    const float* __restrict__ q_buf,       // [B, n_q_heads, 128]
    const uint16_t* __restrict__ k_cache,  // [swa_window, n_kv_heads, 128] BF16
    const uint16_t* __restrict__ v_cache,  // [swa_window, n_kv_heads, 128] BF16
    const float* __restrict__ k_blk,       // [B, n_kv_heads, 128] FP32
    const float* __restrict__ v_blk,       // [B, n_kv_heads, 128] FP32
    float* __restrict__ out_buf,           // [B, n_q_heads, 128]
    const int32_t* __restrict__ d_ctx_len, int B, int n_q_heads, int n_kv_heads, int swa_window,
    bool is_causal = true)
{
    int qh = blockIdx.x;
    int t  = blockIdx.y;
    if (qh >= n_q_heads || t >= B) return;

    int ctx_len = d_ctx_len[0];

    int kvh = qh / (n_q_heads / n_kv_heads);
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int d0 = lane * 4;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const float* qr = q_buf + (size_t(t) * n_q_heads + qh) * 128 + d0;
    float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];

    int q_pos = ctx_len + t;
    int c_start = q_pos - swa_window + 1;
    if (c_start < 0) c_start = 0;
    int n_ctx = ctx_len - c_start;
    if (n_ctx < 0) n_ctx = 0;
    int n_blk = is_causal ? (t + 1) : B; // causal (Qwen4) vs bidirectional diffusion (Muse Glimmer)
    int total_k = n_ctx + n_blk;

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int idx = wave; idx < total_k; idx += 4) {
        float k0, k1, k2, k3, v0, v1, v2, v3;
        if (idx < n_ctx) {
            int pos = c_start + idx;
            int slot = pos % swa_window;
            size_t off = (size_t(slot) * n_kv_heads + kvh) * 128 + d0;
            const uint2* kp = reinterpret_cast<const uint2*>(k_cache + off);
            const uint2* vp = reinterpret_cast<const uint2*>(v_cache + off);
            uint2 kv = *kp;
            uint2 vv = *vp;
            k0 = dflash_bf16_to_f32(uint16_t(kv.x & 0xFFFFu));
            k1 = dflash_bf16_to_f32(uint16_t(kv.x >> 16));
            k2 = dflash_bf16_to_f32(uint16_t(kv.y & 0xFFFFu));
            k3 = dflash_bf16_to_f32(uint16_t(kv.y >> 16));
            v0 = dflash_bf16_to_f32(uint16_t(vv.x & 0xFFFFu));
            v1 = dflash_bf16_to_f32(uint16_t(vv.x >> 16));
            v2 = dflash_bf16_to_f32(uint16_t(vv.y & 0xFFFFu));
            v3 = dflash_bf16_to_f32(uint16_t(vv.y >> 16));
        } else {
            int j = idx - n_ctx;
            size_t off = (size_t(j) * n_kv_heads + kvh) * 128 + d0;
            k0 = k_blk[off + 0]; k1 = k_blk[off + 1]; k2 = k_blk[off + 2]; k3 = k_blk[off + 3];
            v0 = v_blk[off + 0]; v1 = v_blk[off + 1]; v2 = v_blk[off + 2]; v3 = v_blk[off + 3];
        }
        float dot = q0 * k0 + q1 * k1 + q2 * k2 + q3 * k3;
        dot = __shfl(warp_sum32(dot), 0, 32) * scale;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float beta  = expf(dot - m_new);
        o0 = o0 * alpha + beta * v0;
        o1 = o1 * alpha + beta * v1;
        o2 = o2 * alpha + beta * v2;
        o3 = o3 * alpha + beta * v3;
        l_w = l_w * alpha + beta;
        m_w = m_new;
    }

    __shared__ float smem_m[4];
    __shared__ float smem_l[4];
    __shared__ float smem_o[4][128];
    if (lane == 0) {
        smem_m[wave] = m_w;
        smem_l[wave] = l_w;
    }
    smem_o[wave][d0 + 0] = o0;
    smem_o[wave][d0 + 1] = o1;
    smem_o[wave][d0 + 2] = o2;
    smem_o[wave][d0 + 3] = o3;
    __syncthreads();

    if (tid < 128) {
        float m_all = fmaxf(fmaxf(smem_m[0], smem_m[1]), fmaxf(smem_m[2], smem_m[3]));
        float w0 = (smem_l[0] > 0.0f) ? expf(smem_m[0] - m_all) : 0.0f;
        float w1 = (smem_l[1] > 0.0f) ? expf(smem_m[1] - m_all) : 0.0f;
        float w2 = (smem_l[2] > 0.0f) ? expf(smem_m[2] - m_all) : 0.0f;
        float w3 = (smem_l[3] > 0.0f) ? expf(smem_m[3] - m_all) : 0.0f;
        float l_all = smem_l[0] * w0 + smem_l[1] * w1 + smem_l[2] * w2 + smem_l[3] * w3;
        float inv_l = (l_all > 0.0f) ? (1.0f / l_all) : 0.0f;
        float ov = (smem_o[0][tid] * w0 + smem_o[1][tid] * w1 + smem_o[2][tid] * w2 + smem_o[3][tid] * w3) * inv_l;
        out_buf[(size_t(t) * n_q_heads + qh) * 128 + tid] = ov;
    }
}

// Elementwise SwiGLU: out[i] = silu(gate[i]) * up[i].
__global__ void k_dflash_swiglu(
    const float* __restrict__ gate, const float* __restrict__ up,
    float* __restrict__ out, int n)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void k_f32_to_bf16(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = dflash_f32_to_bf16(src[i]);
}

// Fast startup quantization: BF16 [N, K] -> per-row SoA HALO_Q8_0 (34 B / 32 weights = 8.5 bpw)
__global__ void k_repack_bf16_to_halo_q8_0(
    const uint16_t* __restrict__ src, uint8_t* __restrict__ dst, size_t dst_rb, int K, int N)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    int nb = K >> 5;
    const uint16_t* srow = src + size_t(row) * K;
    uint8_t* drow = dst + size_t(row) * dst_rb;
    int8_t* dqs = reinterpret_cast<int8_t*>(drow);
    __half* dds = reinterpret_cast<__half*>(drow + size_t(nb) * 32);
    for (int b = 0; b < nb; ++b) {
        float w = dflash_bf16_to_f32(srow[(b << 5) + lane]);
        float amax = __shfl(warp_max32(fabsf(w)), 0, 32);
        float d = amax * (1.0f / 127.0f);
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        int q = max(-127, min(127, __float2int_rn(w * id)));
        dqs[(b << 5) + lane] = static_cast<int8_t>(q);
        if (lane == 0) dds[b] = __float2half(d);
    }
}

} // namespace halo
