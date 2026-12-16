#pragma once
#include "sycl_runtime.hpp"
#include "gguf.hpp"

namespace halo {

static constexpr int8_t d_kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

struct block_q8_1_act {
    float  d;
    float  s; // exact sum of the 32 FP32 values (for Q4_K / Q5_K dmin*m*s!)
    int8_t qs[32];
};
static_assert(sizeof(block_q8_1_act) == 40, "block_q8_1_act size");

inline float d_fp16_to_f32(uint16_t h) {
    __half hv; memcpy(&hv, &h, 2); return __half2float(hv);
}
inline float d_bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}
inline float warp_sum32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down(v, offset, 32);
    return v;
}
inline float warp_max32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_down(v, offset, 32));
    return v;
}
inline float warp_min32(float v) {
    #pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) v = fminf(v, __shfl_down(v, offset, 32));
    return v;
}
inline void get_scale_min_k4_dev(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
    if (j < 4) { d = q[j] & 63; m = q[j + 4] & 63; }
    else { d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4); m = (q[j + 4] >> 4) | ((q[j] >> 6) << 4); }
}

inline void get_scale_min_k4_pair_fast(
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

inline void store_q8_1_lane(block_q8_1_act& dst, float v, int lane) {
    float amax = __shfl(warp_max32(fabsf(v)), 0, 32);
    float d    = amax * (1.0f / 127.0f);
    float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q  = __float2int_rn(v * id);
    float qsum = warp_sum32(float(q));
    if (lane == 0) { dst.d = d; dst.s = d * qsum; }
    dst.qs[lane] = static_cast<int8_t>(q);
}

// Native Xe3 SIMD16 Q8_1 block quantizer: 16 lanes x 2 adjacent elements = 32 elements!
inline void store_q8_1_pair_s16(sycl::sub_group sg, block_q8_1_act& dst, float v0, float v1, int lane) {
    float amax = fmaxf(fabsf(v0), fabsf(v1));
    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 8u));
    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 4u));
    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 2u));
    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 1u));
    float d    = amax * (1.0f / 127.0f);
    float id   = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int32_t q0 = __float2int_rn(v0 * id);
    int32_t q1 = __float2int_rn(v1 * id);
    float qsum = float(q0 + q1);
    qsum += sycl::permute_group_by_xor(sg, qsum, 8u);
    qsum += sycl::permute_group_by_xor(sg, qsum, 4u);
    qsum += sycl::permute_group_by_xor(sg, qsum, 2u);
    qsum += sycl::permute_group_by_xor(sg, qsum, 1u);
    if (lane == 0) { dst.d = d; dst.s = d * qsum; }
    dst.qs[lane * 2 + 0] = static_cast<int8_t>(q0);
    dst.qs[lane * 2 + 1] = static_cast<int8_t>(q1);
}

// ============================================================================
// Quantize X [K, T] -> Q8_1 [K/32, T] (Native SIMD16: Block=64 = 4 blocks/WG!)
// ============================================================================
inline void k_quantize_x_q8_1(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  X, block_q8_1_act*  Xq, int K) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
    int nb = K >> 5, b = (blockIdx.x << 2) + wave, t = blockIdx.y;
    if (b >= nb) return;
    float2 v = reinterpret_cast<const float2*>(X + size_t(t) * K + (b << 5))[lane];
    store_q8_1_pair_s16(sg, Xq[size_t(t) * nb + b], v.x, v.y, lane);

    });
}

// ============================================================================
// Multi-Token Register-Reused Dot Products (MT = 1..5 tokens share 1 weight read!)
// ============================================================================

template<int MT>
inline void dot_row_q8_0_mt(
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
                int32_t dot4 = HALO_SUDOT4(true, w4, true, x4, 0);
                acc[m] += dw * xb.d * float(dot4);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
inline void dot_row_q5_1_mt(
    const block_q5_1* __restrict__ row, const float* __restrict__ X,
    int K, int T, int lane, float acc[MT], int start_b = 0, int step_b = 1)
{
    int nb = K >> 5;
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = start_b; b < nb; b += step_b) {
        const block_q5_1& blk = row[b];
        float d = d_fp16_to_f32(blk.d), mv = d_fp16_to_f32(blk.m);
        uint32_t qh; memcpy(&qh, blk.qh, 4);
        int q_i = lane & 15;
        uint8_t byte = blk.qs[q_i];
        int q4 = (lane < 16) ? (byte & 0xF) : (byte >> 4);
        int q5 = q4 | (((qh >> lane) & 1u) << 4);
        float wv = d * float(q5) + mv;
        int kidx = (b << 5) + lane;
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) acc[m] += wv * X[size_t(m) * K + kidx];
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
inline void dot_row_q4_K_mt(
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
inline void dot_row_q5_K_mt(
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
inline void dot_row_q6_K_mt(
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
inline void dot_row_bf16_mt(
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
inline void dot_row_f32_mt(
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
inline void dot_row_f16_mt(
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
inline void dot_row_halo_q8_0_mt(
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
            int32_t dot8 = HALO_SUDOT4(true, w8.x, true, x8.x, 0);
            dot8 = HALO_SUDOT4(true, w8.y, true, x8.y, dot8);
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
inline void dot_row_halo_q4_mt(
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
                int32_t dot8 = HALO_SUDOT4(true, ql, true, xlo, 0);
                dot8 = HALO_SUDOT4(true, qh, true, xhi, dot8);
                acc[m] += d * xb.d * float(dot8) + m_q * xb.s;
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

// Fast Q4_K x Q8_1 using 4-byte coalesced loads + RDNA 3.5 sudot4 (8 weights per uint32 load!)
template<int MT>
inline void dot_row_q4_K_q8_1_mt(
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
                int32_t p1 = HALO_SUDOT4(true, ql, true, x1_4, 0);
                int32_t p2 = HALO_SUDOT4(true, qh, true, x2_4, 0);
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
inline void dot_row_q5_K_q8_1_mt(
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
                int32_t p1 = HALO_SUDOT4(true, ql, true, x1_4, 0);
                int32_t p2 = HALO_SUDOT4(true, qh, true, x2_4, 0);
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
inline int32_t q6_to_s8x4(uint32_t v) {
    uint32_t neg = (~v) & 0x20202020u;
    return int32_t((v & 0x1F1F1F1Fu) | neg | (neg << 1) | (neg << 2));
}

// Fast Q6_K x Q8_1 using 4-byte coalesced loads + signed-shifted RDNA 3.5 sudot4 (2x fewer sudot4!)
template<int MT>
inline void dot_row_q6_K_q8_1_mt(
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
                int32_t p1 = HALO_SUDOT4(true, v_lo, true, x1_4, 0);
                int32_t p2 = HALO_SUDOT4(true, v_hi, true, x2_4, 0);
                acc[m] += sc_lo * x1.d * float(p1) + sc_hi * x2.d * float(p2);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = warp_sum32(acc[m]);
}

template<int MT>
inline void dot_row_dispatch_mt(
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

// 4-rows-per-wave HALO_Q4_1_64/Q4_1/Q4_0 GEMV for T=1 (uint2 256B qs + exact 64B dm coalesced, 16 blocks/iter!)
template<int QMODE>
inline void k_gemv_halo_q4_4row_t1(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, size_t row_bytes,
    const block_q8_1_act*  Xq,
    float*  Y, int K, int N, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 4) + (wave << 2);
    if (row0 >= N) return;
    int nb = K >> 5;
    int sub_blk = lane >> 1, sub_i = (lane & 1) << 3; // 16 blocks/iter, 8 bytes (16 weights)/lane!
    size_t sc_off = size_t(nb) * 16;
    const uint8_t* r0 = W + size_t(row0) * row_bytes;
    const uint8_t* r1 = (row0 + 1 < N) ? (W + size_t(row0 + 1) * row_bytes) : r0;
    const uint8_t* r2 = (row0 + 2 < N) ? (W + size_t(row0 + 2) * row_bytes) : r0;
    const uint8_t* r3 = (row0 + 3 < N) ? (W + size_t(row0 + 3) * row_bytes) : r0;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (int b = sub_blk; b < nb; b += 16) {
        const block_q8_1_act& xb = Xq[b];
        int2 xlo, xhi;
        memcpy(&xlo, xb.qs + sub_i, 8);
        memcpy(&xhi, xb.qs + 16 + sub_i, 8);
        float dx = xb.d, xs = xb.s;
        int qoff = (b << 4) + sub_i;
        uint2 q0 = *reinterpret_cast<const uint2*>(r0 + qoff);
        uint2 q1 = *reinterpret_cast<const uint2*>(r1 + qoff);
        uint2 q2 = *reinterpret_cast<const uint2*>(r2 + qoff);
        uint2 q3 = *reinterpret_cast<const uint2*>(r3 + qoff);
        auto dot16 = [&](uint2 q) -> int32_t {
            int32_t d = HALO_SUDOT4(true, int32_t(q.x & 0x0F0F0F0Fu), true, xlo.x, 0);
            d = HALO_SUDOT4(true, int32_t((q.x >> 4) & 0x0F0F0F0Fu), true, xhi.x, d);
            d = HALO_SUDOT4(true, int32_t(q.y & 0x0F0F0F0Fu), true, xlo.y, d);
            d = HALO_SUDOT4(true, int32_t((q.y >> 4) & 0x0F0F0F0Fu), true, xhi.y, d);
            return d;
        };
        int32_t d0 = dot16(q0), d1 = dot16(q1), d2 = dot16(q2), d3 = dot16(q3);
        if constexpr (QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 2) ? (b >> 1) : b;
            float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
            float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
            float2 s2 = __half22float2(reinterpret_cast<const __half2*>(r2 + sc_off)[sb]);
            float2 s3 = __half22float2(reinterpret_cast<const __half2*>(r3 + sc_off)[sb]);
            a0 += s0.x * dx * float(d0) + 0.5f * s0.y * xs;
            a1 += s1.x * dx * float(d1) + 0.5f * s1.y * xs;
            a2 += s2.x * dx * float(d2) + 0.5f * s2.y * xs;
            a3 += s3.x * dx * float(d3) + 0.5f * s3.y * xs;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            float s0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]);
            float s1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]);
            float s2 = __half2float(reinterpret_cast<const __half*>(r2 + sc_off)[sb]);
            float s3 = __half2float(reinterpret_cast<const __half*>(r3 + sc_off)[sb]);
            a0 += s0 * (dx * float(d0) - 4.0f * xs);
            a1 += s1 * (dx * float(d1) - 4.0f * xs);
            a2 += s2 * (dx * float(d2) - 4.0f * xs);
            a3 += s3 * (dx * float(d3) - 4.0f * xs);
        }
    }
    a0 = warp_sum32(a0); a1 = warp_sum32(a1); a2 = warp_sum32(a2); a3 = warp_sum32(a3);
    if (lane == 0) {
        Y[row0] = a0 * scale;
        if (row0 + 1 < N) Y[row0 + 1] = a1 * scale;
        if (row0 + 2 < N) Y[row0 + 2] = a2 * scale;
        if (row0 + 3 < N) Y[row0 + 3] = a3 * scale;
    }

    });
}

// 4-rows-per-wave Multi-Token HALO_Q4_1_64/Q4_1/Q4_0 GEMV for T=2..3 (halves Xq reads vs 2row, 2x DRAM MLP on dense + LM head!)
template<int MT, int QMODE>
inline void k_gemv_halo_q4_4row_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, size_t row_bytes,
    const block_q8_1_act*  Xq,
    float*  Y, int K, int N, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 4) + (wave << 2);
    if (row0 >= N) return;
    int nb = K >> 5;
    int sub_blk = lane >> 1, sub_i = (lane & 1) << 3;
    size_t sc_off = size_t(nb) * 16;
    const uint8_t* r0 = W + size_t(row0) * row_bytes;
    const uint8_t* r1 = (row0 + 1 < N) ? (W + size_t(row0 + 1) * row_bytes) : r0;
    const uint8_t* r2 = (row0 + 2 < N) ? (W + size_t(row0 + 2) * row_bytes) : r0;
    const uint8_t* r3 = (row0 + 3 < N) ? (W + size_t(row0 + 3) * row_bytes) : r0;

    float a0[MT], a1[MT], a2[MT], a3[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; a2[m] = 0.0f; a3[m] = 0.0f; }

    for (int b = sub_blk; b < nb; b += 16) {
        int qoff = (b << 4) + sub_i;
        uint2 q0 = *reinterpret_cast<const uint2*>(r0 + qoff);
        uint2 q1 = *reinterpret_cast<const uint2*>(r1 + qoff);
        uint2 q2 = *reinterpret_cast<const uint2*>(r2 + qoff);
        uint2 q3 = *reinterpret_cast<const uint2*>(r3 + qoff);
        int32_t ql0x = int32_t(q0.x & 0x0F0F0F0Fu), qh0x = int32_t((q0.x >> 4) & 0x0F0F0F0Fu);
        int32_t ql0y = int32_t(q0.y & 0x0F0F0F0Fu), qh0y = int32_t((q0.y >> 4) & 0x0F0F0F0Fu);
        int32_t ql1x = int32_t(q1.x & 0x0F0F0F0Fu), qh1x = int32_t((q1.x >> 4) & 0x0F0F0F0Fu);
        int32_t ql1y = int32_t(q1.y & 0x0F0F0F0Fu), qh1y = int32_t((q1.y >> 4) & 0x0F0F0F0Fu);
        int32_t ql2x = int32_t(q2.x & 0x0F0F0F0Fu), qh2x = int32_t((q2.x >> 4) & 0x0F0F0F0Fu);
        int32_t ql2y = int32_t(q2.y & 0x0F0F0F0Fu), qh2y = int32_t((q2.y >> 4) & 0x0F0F0F0Fu);
        int32_t ql3x = int32_t(q3.x & 0x0F0F0F0Fu), qh3x = int32_t((q3.x >> 4) & 0x0F0F0F0Fu);
        int32_t ql3y = int32_t(q3.y & 0x0F0F0F0Fu), qh3y = int32_t((q3.y >> 4) & 0x0F0F0F0Fu);
        float d0, mq0, d1, mq1, d2, mq2, d3, mq3;
        if constexpr (QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 2) ? (b >> 1) : b;
            float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
            float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
            float2 s2 = __half22float2(reinterpret_cast<const __half2*>(r2 + sc_off)[sb]);
            float2 s3 = __half22float2(reinterpret_cast<const __half2*>(r3 + sc_off)[sb]);
            d0 = s0.x; mq0 = 0.5f * s0.y; d1 = s1.x; mq1 = 0.5f * s1.y;
            d2 = s2.x; mq2 = 0.5f * s2.y; d3 = s3.x; mq3 = 0.5f * s3.y;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]); mq0 = -4.0f * d0;
            d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]); mq1 = -4.0f * d1;
            d2 = __half2float(reinterpret_cast<const __half*>(r2 + sc_off)[sb]); mq2 = -4.0f * d2;
            d3 = __half2float(reinterpret_cast<const __half*>(r3 + sc_off)[sb]); mq3 = -4.0f * d3;
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
            int2 xlo, xhi;
            memcpy(&xlo, xb.qs + sub_i, 8);
            memcpy(&xhi, xb.qs + 16 + sub_i, 8);
            float dx = xb.d, xs = xb.s;
            int32_t p0 = HALO_SUDOT4(true, ql0x, true, xlo.x, 0);
            p0 = HALO_SUDOT4(true, qh0x, true, xhi.x, p0);
            p0 = HALO_SUDOT4(true, ql0y, true, xlo.y, p0);
            p0 = HALO_SUDOT4(true, qh0y, true, xhi.y, p0);
            int32_t p1 = HALO_SUDOT4(true, ql1x, true, xlo.x, 0);
            p1 = HALO_SUDOT4(true, qh1x, true, xhi.x, p1);
            p1 = HALO_SUDOT4(true, ql1y, true, xlo.y, p1);
            p1 = HALO_SUDOT4(true, qh1y, true, xhi.y, p1);
            int32_t p2 = HALO_SUDOT4(true, ql2x, true, xlo.x, 0);
            p2 = HALO_SUDOT4(true, qh2x, true, xhi.x, p2);
            p2 = HALO_SUDOT4(true, ql2y, true, xlo.y, p2);
            p2 = HALO_SUDOT4(true, qh2y, true, xhi.y, p2);
            int32_t p3 = HALO_SUDOT4(true, ql3x, true, xlo.x, 0);
            p3 = HALO_SUDOT4(true, qh3x, true, xhi.x, p3);
            p3 = HALO_SUDOT4(true, ql3y, true, xlo.y, p3);
            p3 = HALO_SUDOT4(true, qh3y, true, xhi.y, p3);
            a0[m] += d0 * dx * float(p0) + mq0 * xs;
            a1[m] += d1 * dx * float(p1) + mq1 * xs;
            a2[m] += d2 * dx * float(p2) + mq2 * xs;
            a3[m] += d3 * dx * float(p3) + mq3 * xs;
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

    });
}

// 2-rows-per-wave Multi-Token HALO_Q4_1_64/Q4_1/Q4_0 GEMV (uint2 256B qs + exact 64B dm coalesced, 16 blocks/iter!)
template<int MT, int QMODE>
inline void k_gemv_halo_q4_2row_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, size_t row_bytes,
    const block_q8_1_act*  Xq,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
        if constexpr (QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 2) ? (b >> 1) : b;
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
            int32_t p0 = HALO_SUDOT4(true, ql0x, true, xlo.x, 0);
            p0 = HALO_SUDOT4(true, qh0x, true, xhi.x, p0);
            p0 = HALO_SUDOT4(true, ql0y, true, xlo.y, p0);
            p0 = HALO_SUDOT4(true, qh0y, true, xhi.y, p0);
            int32_t p1 = HALO_SUDOT4(true, ql1x, true, xlo.x, 0);
            p1 = HALO_SUDOT4(true, qh1x, true, xhi.x, p1);
            p1 = HALO_SUDOT4(true, ql1y, true, xlo.y, p1);
            p1 = HALO_SUDOT4(true, qh1y, true, xhi.y, p1);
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

    });
}

// 4-rows-per-wave Q8_0 GEMV for T=1 (4x DRAM MLP, cuts Xq reads 4x -> saturates 238 GB/s!)
inline void k_gemv_q8_0_4row_t1(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, size_t row_bytes,
    const block_q8_1_act*  Xq,
    float*  Y, int K, int N, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
        a0 += d_fp16_to_f32(r0[b].d) * dx * float(HALO_SUDOT4(true, w0, true, x4, 0));
        a1 += d_fp16_to_f32(r1[b].d) * dx * float(HALO_SUDOT4(true, w1, true, x4, 0));
        a2 += d_fp16_to_f32(r2[b].d) * dx * float(HALO_SUDOT4(true, w2, true, x4, 0));
        a3 += d_fp16_to_f32(r3[b].d) * dx * float(HALO_SUDOT4(true, w3, true, x4, 0));
    }
    a0 = warp_sum32(a0); a1 = warp_sum32(a1); a2 = warp_sum32(a2); a3 = warp_sum32(a3);
    if (lane == 0) {
        Y[row0] = a0 * scale;
        if (row0 + 1 < N) Y[row0 + 1] = a1 * scale;
        if (row0 + 2 < N) Y[row0 + 2] = a2 * scale;
        if (row0 + 3 < N) Y[row0 + 3] = a3 * scale;
    }

    });
}

// 2-rows-per-wave F32 GEMV (for MoE router N=256, K=2048: zero barriers, float4 coalesced, 2x X reuse!)
template<int MT>
inline void k_gemv_f32_2row_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  W, const float*  X,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

// Contiguous 4-wave K-split F32 GEMV (for MoE router N=256, K=2048: 256 blocks x 4 waves = 1024 waves!)
template<int MT>
inline void k_gemv_ksplit_f32_4w_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  W, const float*  X,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][MT]>(_it.get_group());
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

    });
}

// Contiguous 4-wave K-split Q8_0 GEMV (for hc_down_inj N=260, K=8192: contiguous 2.2KB bursts per wave!)
template<int MT>
inline void k_gemv_ksplit_q8_0_4w_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, size_t row_bytes,
    const block_q8_1_act*  Xq,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
            acc[m] += dw * xb.d * float(HALO_SUDOT4(true, w4, true, x4, 0));
        }
    }
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][MT]>(_it.get_group());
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

    });
}

// 2-rows-per-wave Multi-Token Q8_0 GEMV (cuts Xq reads in half + 2x DRAM MLP on gfx1151!)
template<int MT>
inline void k_gemv_q8_0_2row_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, size_t row_bytes,
    const block_q8_1_act*  Xq,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
                int32_t d0 = HALO_SUDOT4(true, w0, true, x4, 0);
                int32_t d1 = HALO_SUDOT4(true, w1, true, x4, 0);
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

    });
}

// Multi-token GEMV (T <= MT): reads weight ONCE for all T tokens!
template<int MT>
inline void k_gemv_quant_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, uint32_t type, size_t row_bytes,
    const float*  X, const block_q8_1_act*  Xq,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row  = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    float acc[MT];
    dot_row_dispatch_mt<MT>(W, type, row_bytes, row, X, Xq, K, T, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) Y[size_t(m) * N + row] = acc[m] * scale;
    }

    });
}

// Multi-token K-split GEMV (N <= 1024, T <= MT): 1 block/row, 8 waves splitting K, reads weight ONCE for all T tokens!
template<int MT>
inline void k_gemv_ksplit_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, uint32_t type, size_t row_bytes,
    const float*  X, const block_q8_1_act*  Xq,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8][MT]>(_it.get_group());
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

    });
}

// ============================================================================
// Dequant-to-FP16 (single matrix + sparse active-expert list for hipBLASLt!)
// ============================================================================
inline void dequant_row_fp16_dev(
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
    } else if (type == GGML_HALO_Q4_1 || type == GGML_HALO_Q4_1_64) {
        int nb = K >> 5;
        bool is64 = (type == GGML_HALO_Q4_1_64);
        const uint8_t* qs = ptr;
        const __half2* dm = reinterpret_cast<const __half2*>(ptr + size_t(nb) * 16);
        int q_i = lane & 15; bool hi = (lane >= 16);
        for (int b = 0; b < nb; ++b) {
            float2 v = __half22float2(dm[is64 ? (b >> 1) : b]);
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
        int q_i = lane & 15;
        for (int b = 0; b < nb; ++b) {
            float d = d_fp16_to_f32(blk[b].d), mv = d_fp16_to_f32(blk[b].m);
            uint32_t qh; memcpy(&qh, blk[b].qh, 4);
            uint8_t byte = blk[b].qs[q_i];
            int q4 = (lane < 16) ? (byte & 0xF) : (byte >> 4);
            int q5 = q4 | (((qh >> lane) & 1u) << 4);
            out[(b << 5) + lane] = __float2half(d * float(q5) + mv);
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

// Fast native SIMD16 vectorized HALO_Q8_0 / HALO_Q4_* dequantizer (64B/128B full-cacheline stores + optional K-split + zero-pad!)
// Grid: dim3((N_pad + 7) / 8, k_splits), Block: 128 (8 SIMD16 subgroups = 8 rows/WG).
inline void k_dequant_halo_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W, uint32_t type, size_t row_bytes,
    __half* dst, int K, int N, int N_pad, int k_splits) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    const int sg_id = threadIdx.x >> 4;
    const int lane  = threadIdx.x & 15;
    const int row   = (blockIdx.x << 3) + sg_id;
    if (row >= N_pad) return;

    const int nk64 = K >> 6;
    const int k_per = (nk64 + k_splits - 1) / k_splits;
    const int k_beg = blockIdx.y * k_per;
    const int k_end = min(nk64, k_beg + k_per);
    __half* out = dst + size_t(row) * K;

    if (row >= N) {
        uint2* out_u2 = reinterpret_cast<uint2*>(out);
        for (int k64 = k_beg; k64 < k_end; ++k64) out_u2[k64 * 16 + lane] = uint2{0, 0};
        return;
    }

    const uint8_t* ptr = W + size_t(row) * row_bytes;
    if (type == GGML_HALO_Q8_0) {
        const uint32_t* qs4 = reinterpret_cast<const uint32_t*>(ptr);
        const __half*   ds  = reinterpret_cast<const __half*>(ptr + size_t(K));
        uint2* out_u2 = reinterpret_cast<uint2*>(out);
        const int sub_b = lane >> 3; // 0 or 1 (32-elem block within k64)
        for (int k64 = k_beg; k64 < k_end; ++k64) {
            const float d = __half2float(ds[(k64 << 1) + sub_b]);
            const uint32_t q = qs4[k64 * 16 + lane];
            __half2 h01 = __floats2half2_rn(float(int8_t(q & 0xFFu)) * d,         float(int8_t((q >> 8)  & 0xFFu)) * d);
            __half2 h23 = __floats2half2_rn(float(int8_t((q >> 16) & 0xFFu)) * d, float(int8_t((q >> 24) & 0xFFu)) * d);
            uint2 u;
            memcpy(&u.x, &h01, 4); memcpy(&u.y, &h23, 4);
            out_u2[k64 * 16 + lane] = u;
        }
    } else if (type == GGML_HALO_Q4_1 || type == GGML_HALO_Q4_1_64) {
        const bool is64 = (type == GGML_HALO_Q4_1_64);
        const uint16_t* qs2 = reinterpret_cast<const uint16_t*>(ptr);
        const __half2*  dm  = reinterpret_cast<const __half2*>(ptr + size_t(K >> 1));
        uint32_t* out_u1 = reinterpret_cast<uint32_t*>(out);
        const int hi = (lane >= 8) ? 4 : 0;
        const int q_idx = lane & 7;
        for (int k64 = k_beg; k64 < k_end; ++k64) {
            const int b0 = k64 << 1;
            const float2 dm0 = __half22float2(dm[is64 ? k64 : b0]);
            const float2 dm1 = is64 ? dm0 : __half22float2(dm[b0 + 1]);
            {
                const uint32_t pair = uint32_t(qs2[b0 * 8 + q_idx]);
                const int q0 = (pair >> hi) & 0xF;
                const int q1 = (pair >> (8 + hi)) & 0xF;
                __half2 h = __floats2half2_rn(dm0.x * float(q0) + dm0.y, dm0.x * float(q1) + dm0.y);
                uint32_t u; memcpy(&u, &h, 4);
                out_u1[b0 * 16 + lane] = u;
            }
            {
                const int b1 = b0 + 1;
                const uint32_t pair = uint32_t(qs2[b1 * 8 + q_idx]);
                const int q0 = (pair >> hi) & 0xF;
                const int q1 = (pair >> (8 + hi)) & 0xF;
                __half2 h = __floats2half2_rn(dm1.x * float(q0) + dm1.y, dm1.x * float(q1) + dm1.y);
                uint32_t u; memcpy(&u, &h, 4);
                out_u1[b1 * 16 + lane] = u;
            }
        }
    } else if (type == GGML_HALO_Q4_0 || type == GGML_HALO_Q4_0_64) {
        const bool is64 = (type == GGML_HALO_Q4_0_64);
        const uint16_t* qs2 = reinterpret_cast<const uint16_t*>(ptr);
        const __half*   ds  = reinterpret_cast<const __half*>(ptr + size_t(K >> 1));
        uint32_t* out_u1 = reinterpret_cast<uint32_t*>(out);
        const int hi = (lane >= 8) ? 4 : 0;
        const int q_idx = lane & 7;
        for (int k64 = k_beg; k64 < k_end; ++k64) {
            const int b0 = k64 << 1;
            const float d0 = __half2float(ds[is64 ? k64 : b0]);
            const float d1 = is64 ? d0 : __half2float(ds[b0 + 1]);
            {
                const uint32_t pair = uint32_t(qs2[b0 * 8 + q_idx]);
                const int q0 = ((pair >> hi) & 0xF) - 8;
                const int q1 = ((pair >> (8 + hi)) & 0xF) - 8;
                __half2 h = __floats2half2_rn(d0 * float(q0), d0 * float(q1));
                uint32_t u; memcpy(&u, &h, 4);
                out_u1[b0 * 16 + lane] = u;
            }
            {
                const int b1 = b0 + 1;
                const uint32_t pair = uint32_t(qs2[b1 * 8 + q_idx]);
                const int q0 = ((pair >> hi) & 0xF) - 8;
                const int q1 = ((pair >> (8 + hi)) & 0xF) - 8;
                __half2 h = __floats2half2_rn(d1 * float(q0), d1 * float(q1));
                uint32_t u; memcpy(&u, &h, 4);
                out_u1[b1 * 16 + lane] = u;
            }
        }
    }

    });
}

inline void k_dequant_to_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W, uint32_t type, size_t row_bytes,
    __half*  dst, int K, int N) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31, row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    dequant_row_fp16_dev(W + size_t(row) * row_bytes, type, dst + size_t(row) * K, K, lane);

    });
}

// 100% lossless startup repack: block_q8_0 (34B misaligned) -> per-row SoA HALO_Q8_0 (qs[K] aligned + d[nb])!
inline void k_repack_to_halo_q8_0(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  src, size_t src_rb,
    uint8_t*  dst, size_t dst_rb, int K, int N) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

// GPU startup repacking: Q8_0 or FP16 -> per-row SoA HALO_Q4_1 / HALO_Q4_0!
template<bool IS_Q4_1>
inline void k_repack_to_halo_q4(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  src, uint32_t src_type, size_t src_rb,
    uint8_t*  dst, size_t dst_rb, int K, int N) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
            uint8_t byte = blk.qs[lane & 15];
            int q4 = (lane < 16) ? (byte & 0xF) : (byte >> 4);
            int q5 = q4 | (((qh >> lane) & 1u) << 4);
            w = d_fp16_to_f32(blk.d) * float(q5) + d_fp16_to_f32(blk.m);
        } else if (src_type == GGML_F16) {
            w = __half2float(reinterpret_cast<const __half*>(srow)[(b << 5) + lane]);
        } else if (src_type == GGML_F32) {
            w = reinterpret_cast<const float*>(srow)[(b << 5) + lane];
        } else if (src_type == GGML_BF16) {
            w = d_bf16_to_f32(reinterpret_cast<const uint16_t*>(srow)[(b << 5) + lane]);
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

    });
}

// GPU startup repacking: Q8_0 / FP16 / F32 / BF16 -> per-row SoA HALO_Q4_1_64 (gs=64 asym, 36 B/64 = 4.50 bpw)!
inline void k_repack_to_halo_q4_64(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  src, uint32_t src_type, size_t src_rb,
    uint8_t*  dst, size_t dst_rb, int K, int N) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
            uint8_t byte = blk.qs[lane & 15];
            int q4 = (lane < 16) ? (byte & 0xF) : (byte >> 4);
            int q5 = q4 | (((qh >> lane) & 1u) << 4);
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

    });
}

// GPU startup repacking: Q8_0 / FP16 / F32 / BF16 -> per-row SoA HALO_Q4_0_64 (gs=64 sym, 34 B/64 = 4.25 bpw)!
inline void k_repack_to_halo_q4_0_64(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t*  src, uint32_t src_type, size_t src_rb,
    uint8_t*  dst, size_t dst_rb, int K, int N) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
            uint8_t byte = blk.qs[lane & 15];
            int q4 = (lane < 16) ? (byte & 0xF) : (byte >> 4);
            int q5 = q4 | (((qh >> lane) & 1u) << 4);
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

    });
}

// Dequant ONLY the active experts listed in active_ids[0..n_act-1]!
inline void k_dequant_active_experts_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W_exps, uint32_t type, size_t row_bytes, size_t exp_stride,
    const int32_t*  active_ids, __half*  dst, int K, int N) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave, b = blockIdx.y;
    if (row >= N) return;
    int e = active_ids[b];
    dequant_row_fp16_dev(W_exps + size_t(e) * exp_stride + size_t(row) * row_bytes, type, dst + (size_t(b) * N + row) * K, K, lane);

    });
}

// Dequant Gate + Up of active experts side-by-side into [2*FF, D] FP16 per expert!
inline void k_dequant_active_gu_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W_gate, uint32_t t_gate, size_t rb_gate, size_t stride_gate,
    const uint8_t*  W_up,   uint32_t t_up,   size_t rb_up,   size_t stride_up,
    const int32_t*  active_ids, __half*  dst, int D = 2048, int FF = 512) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave, b = blockIdx.y;
    if (row >= FF) return;
    int e = active_ids[b];
    __half* base = dst + size_t(b) * (2 * FF) * D;
    dequant_row_fp16_dev(W_gate + size_t(e) * stride_gate + size_t(row) * rb_gate, t_gate, base + size_t(row) * D, D, lane);
    dequant_row_fp16_dev(W_up   + size_t(e) * stride_up   + size_t(row) * rb_up,   t_up,   base + size_t(FF + row) * D, D, lane);

    });
}

inline void k_f32_to_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  src, __half*  dst, size_t n) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

inline void k_fp16_to_f32(sycl::queue& _q, dim3 _grid, dim3 _block, const __half*  src, float*  dst, size_t n) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    size_t i = (size_t(blockIdx.x) * blockDim.x + threadIdx.x) * 4;
    if (i + 3 < n) {
        const __half2* s2 = reinterpret_cast<const __half2*>(src + i);
        float2 a = __half22float2(s2[0]), b = __half22float2(s2[1]);
        float4 out = {a.x, a.y, b.x, b.y};
        *reinterpret_cast<float4*>(dst + i) = out;
    } else {
        for (size_t j = i; j < n && j < i + 4; ++j) dst[j] = __half2float(src[j]);
    }

    });
}

// ============================================================================
// Fused Hyper-Connection Kernels (eliminates 240+ kernel launches & DRAM roundtrips!)
// ============================================================================

// Fused grouped RMSNorm + optional Q8_1 (decode) OR direct FP16 (prefill) output (native SIMD16, 1 barrier!)
inline void k_grouped_rmsnorm_q8(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const float*  W,
    float*  Y, block_q8_1_act*  Yq,
    __half*  Y16, int D, int G, float eps) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    const int g = blockIdx.x, t = blockIdx.y;
    const int sg_id = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const int nb_g = D >> 5;
    const float2* x2 = reinterpret_cast<const float2*>(X + (size_t(t) * G + g) * D);
    const float2* w2 = reinterpret_cast<const float2*>(W + size_t(g) * D);
    float2*       y2 = Y ? reinterpret_cast<float2*>(Y + (size_t(t) * G + g) * D) : nullptr;
    uint32_t*   y16u = Y16 ? reinterpret_cast<uint32_t*>(Y16 + (size_t(t) * G + g) * D) : nullptr;
    block_q8_1_act* yq_g = Yq ? (Yq + (size_t(t) * G + g) * nb_g) : nullptr;
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());

    if (D == 2048) {
        float2 a[4];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = sg_id + k * 16;
            const int i2 = (b << 4) + lane;
            a[k] = x2[i2];
            ss += a[k].x * a[k].x + a[k].y * a[k].y;
        }
        ss += sycl::permute_group_by_xor(sg, ss, 8u);
        ss += sycl::permute_group_by_xor(sg, ss, 4u);
        ss += sycl::permute_group_by_xor(sg, ss, 2u);
        ss += sycl::permute_group_by_xor(sg, ss, 1u);
        if (lane == 0) smem[sg_id] = ss;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += smem[i];
        const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = sg_id + k * 16;
            const int i2 = (b << 4) + lane;
            const float2 wv = w2[i2];
            const float v0 = a[k].x * inv * wv.x;
            const float v1 = a[k].y * inv * wv.y;
            if (y2) y2[i2] = make_float2(v0, v1);
            if (y16u) {
                __half2 h = __floats2half2_rn(v0, v1);
                uint32_t u; memcpy(&u, &h, 4);
                y16u[i2] = u;
            }
            if (yq_g) store_q8_1_pair_s16(sg, yq_g[b], v0, v1, lane);
        }
    } else {
        float ss = 0.0f;
        for (int b = sg_id; b < nb_g; b += 16) {
            const float2 xv = x2[(b << 4) + lane];
            ss += xv.x * xv.x + xv.y * xv.y;
        }
        ss += sycl::permute_group_by_xor(sg, ss, 8u);
        ss += sycl::permute_group_by_xor(sg, ss, 4u);
        ss += sycl::permute_group_by_xor(sg, ss, 2u);
        ss += sycl::permute_group_by_xor(sg, ss, 1u);
        if (lane == 0) smem[sg_id] = ss;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += smem[i];
        const float inv = rsqrtf(total / float(D) + eps);
        for (int b = sg_id; b < nb_g; b += 16) {
            const int i2 = (b << 4) + lane;
            const float2 xv = x2[i2];
            const float2 wv = w2[i2];
            const float v0 = xv.x * inv * wv.x;
            const float v1 = xv.y * inv * wv.y;
            if (y2) y2[i2] = make_float2(v0, v1);
            if (y16u) {
                __half2 h = __floats2half2_rn(v0, v1);
                uint32_t u; memcpy(&u, &h, 4);
                y16u[i2] = u;
            }
            if (yq_g) store_q8_1_pair_s16(sg, yq_g[b], v0, v1, lane);
        }
    }

    });
}

// Prefill fused split_silu -> direct FP16 lo_fp16 (native SIMD16, 64B coalesced __half2, skips 168 MB dead lo_inj[0..255] write!)
// Grid: dim3(T), Block: 128 (2 channels/thread = 256 lo channels/WG, supports padded in_stride >= lr + hc).
inline void k_hc_split_silu_fp16_in(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const __half*  lo_inj_fp16, float*  lo_inj_f32,
    __half*  lo_fp16, int lr, int hc, int in_stride = 0) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    const int t = blockIdx.x, tid = threadIdx.x;
    const int out_stride = lr + hc;
    const int src_stride = (in_stride > 0) ? in_stride : out_stride;
    const __half* src_row = lo_inj_fp16 + size_t(t) * src_stride;
    if (int(blockDim.x) * 2 == lr && (lr & 1) == 0) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(src_row + tid * 2);
        __half2 h; memcpy(&h, &u, 4);
        const float2 v = __half22float2(h);
        __half2 ho = __floats2half2_rn(v.x / (1.0f + expf(-v.x)), v.y / (1.0f + expf(-v.y)));
        uint32_t uo; memcpy(&uo, &ho, 4);
        *reinterpret_cast<uint32_t*>(lo_fp16 + size_t(t) * lr + tid * 2) = uo;
    } else {
        const float v = __half2float(src_row[tid]);
        lo_fp16[size_t(t) * lr + tid] = __float2half(v / (1.0f + expf(-v)));
    }
    if (lo_inj_f32 && tid < hc) {
        lo_inj_f32[size_t(t) * out_stride + lr + tid] = __half2float(src_row[lr + tid]);
    }

    });
}

// Prefill fused split_silu -> group-32 INT8 (lo_i8 [T, 256], lo_d [T, 8], lo_s [T, 8])
// Grid: dim3(T), Block: 128 (8 SIMD16 subgroups = 8 group-32 blocks per token, 2 elems/lane!)
inline void k_hc_split_silu_i8_32(sycl::queue& _q, dim3 _grid, dim3 _block,
    const __half* lo_inj_fp16, float* lo_inj_f32,
    int8_t* lo_i8, float* lo_d, float* lo_s,
    int lr, int hc, int in_stride = 0, bool write_sum = true) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    const int t = blockIdx.x, tid = threadIdx.x;
    const int sg_id = int(sg.get_group_linear_id()); // 0..7
    const int lane  = int(sg.get_local_linear_id()); // 0..15 -> 2 elements
    const int out_stride = lr + hc;
    const int src_stride = (in_stride > 0) ? in_stride : out_stride;
    const __half* src_row = lo_inj_fp16 + size_t(t) * src_stride;

    const uint32_t u = *reinterpret_cast<const uint32_t*>(src_row + tid * 2);
    __half2 h; memcpy(&h, &u, 4);
    const float2 v = __half22float2(h);
    const float s0 = v.x / (1.0f + sycl::native::exp(-v.x));
    const float s1 = v.y / (1.0f + sycl::native::exp(-v.y));

    float amax = fmaxf(fabsf(s0), fabsf(s1));
    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 8));
    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 4));
    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 2));
    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 1));
    float sum = s0 + s1;
    if (write_sum) {
        sum += sycl::permute_group_by_xor(sg, sum, 8);
        sum += sycl::permute_group_by_xor(sg, sum, 4);
        sum += sycl::permute_group_by_xor(sg, sum, 2);
        sum += sycl::permute_group_by_xor(sg, sum, 1);
    }
    const float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    const uint16_t b0 = uint16_t(uint8_t(static_cast<int8_t>(sycl::rint(s0 * inv_d))));
    const uint16_t b1 = uint16_t(uint8_t(static_cast<int8_t>(sycl::rint(s1 * inv_d))));
    *reinterpret_cast<uint16_t*>(lo_i8 + size_t(t) * lr + tid * 2) = uint16_t(b0 | (b1 << 8));
    if (lane == 0) {
        const size_t sidx = size_t(t) * (lr >> 5) + sg_id;
        lo_d[sidx] = amax * (1.0f / 127.0f);
        if (write_sum) lo_s[sidx] = sum;
    }
    if (lo_inj_f32 && tid < hc) {
        lo_inj_f32[size_t(t) * out_stride + lr + tid] = __half2float(src_row[lr + tid]);
    }

    });
}

// Prefill fused gated_mean reading FP16 xn & FP16 gate directly (eliminates 8.1 GB FP32 d_xn traffic!)
inline void k_hc_gated_mean_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const __half*  xn_fp16, const __half*  gate_fp16,
    float*  mixed, __half*  mixed_fp16, int D, int hc, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

// Fused HC combine + next grouped RMSNorm + optional Q8_1 (decode) OR direct FP16 (prefill)!
// Native SIMD16, 1 barrier (vs 2), register-cached res_hc for D=2048 (zero re-read in pass 2!)
inline void k_hc_combine_and_norm_q8(sycl::queue& _q, dim3 _grid, dim3 _block, 
    float*  res_hc, const float*  out,
    const float*  lo_inj, const float*  w_norm,
    float*  Y, block_q8_1_act*  Yq,
    __half*  Y16, int D, int G, int lr, float eps) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    const int g = blockIdx.x, t = blockIdx.y;
    const int sg_id = threadIdx.x >> 4, lane = threadIdx.x & 15;
    const int nb_g = D >> 5;
    float2*       x2 = reinterpret_cast<float2*>(res_hc + (size_t(t) * G + g) * D);
    const float2* o2 = reinterpret_cast<const float2*>(out + size_t(t) * D);
    const float2* w2 = reinterpret_cast<const float2*>(w_norm + size_t(g) * D);
    float2*       y2 = Y ? reinterpret_cast<float2*>(Y + (size_t(t) * G + g) * D) : nullptr;
    uint32_t*   y16u = Y16 ? reinterpret_cast<uint32_t*>(Y16 + (size_t(t) * G + g) * D) : nullptr;
    block_q8_1_act* yq_g = Yq ? (Yq + (size_t(t) * G + g) * nb_g) : nullptr;
    const float inj = lo_inj[size_t(t) * (lr + G) + lr + g];
    const float scale = 2.0f / (1.0f + expf(-inj));
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());

    if (D == 2048) {
        float2 a[4];
        float ss = 0.0f;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = sg_id + k * 16;
            const int i2 = (b << 4) + lane;
            float2 xv = x2[i2];
            const float2 ov = o2[i2];
            xv.x += ov.x * scale;
            xv.y += ov.y * scale;
            x2[i2] = xv;
            a[k] = xv;
            ss += xv.x * xv.x + xv.y * xv.y;
        }
        ss += sycl::permute_group_by_xor(sg, ss, 8u);
        ss += sycl::permute_group_by_xor(sg, ss, 4u);
        ss += sycl::permute_group_by_xor(sg, ss, 2u);
        ss += sycl::permute_group_by_xor(sg, ss, 1u);
        if (lane == 0) smem[sg_id] = ss;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += smem[i];
        const float inv = rsqrtf(total * (1.0f / 2048.0f) + eps);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int b = sg_id + k * 16;
            const int i2 = (b << 4) + lane;
            const float2 wv = w2[i2];
            const float v0 = a[k].x * inv * wv.x;
            const float v1 = a[k].y * inv * wv.y;
            if (y2) y2[i2] = make_float2(v0, v1);
            if (y16u) {
                __half2 h = __floats2half2_rn(v0, v1);
                uint32_t u; memcpy(&u, &h, 4);
                y16u[i2] = u;
            }
            if (yq_g) store_q8_1_pair_s16(sg, yq_g[b], v0, v1, lane);
        }
    } else {
        float ss = 0.0f;
        for (int b = sg_id; b < nb_g; b += 16) {
            const int i2 = (b << 4) + lane;
            float2 xv = x2[i2];
            const float2 ov = o2[i2];
            xv.x += ov.x * scale;
            xv.y += ov.y * scale;
            x2[i2] = xv;
            ss += xv.x * xv.x + xv.y * xv.y;
        }
        ss += sycl::permute_group_by_xor(sg, ss, 8u);
        ss += sycl::permute_group_by_xor(sg, ss, 4u);
        ss += sycl::permute_group_by_xor(sg, ss, 2u);
        ss += sycl::permute_group_by_xor(sg, ss, 1u);
        if (lane == 0) smem[sg_id] = ss;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += smem[i];
        const float inv = rsqrtf(total / float(D) + eps);
        for (int b = sg_id; b < nb_g; b += 16) {
            const int i2 = (b << 4) + lane;
            const float2 xv = x2[i2];
            const float2 wv = w2[i2];
            const float v0 = xv.x * inv * wv.x;
            const float v1 = xv.y * inv * wv.y;
            if (y2) y2[i2] = make_float2(v0, v1);
            if (y16u) {
                __half2 h = __floats2half2_rn(v0, v1);
                uint32_t u; memcpy(&u, &h, 4);
                y16u[i2] = u;
            }
            if (yq_g) store_q8_1_pair_s16(sg, yq_g[b], v0, v1, lane);
        }
    }

    });
}

// Separate lean Prefill-only float4+register-cached HC combine+norm (native SIMD16, 1 barrier!)
inline void k_hc_combine_and_norm_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    float*  res_hc, const float*  out,
    const float*  lo_inj, const float*  w_norm,
    __half*  Y16, int G, int lr, float eps, int D = 2048) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    int g = blockIdx.x, t = blockIdx.y;
    float4*       x4 = reinterpret_cast<float4*>(res_hc + (size_t(t) * G + g) * D);
    const float4* o4 = reinterpret_cast<const float4*>(out + size_t(t) * D);
    const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * D);
    uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * G + g) * D);
    float inj = lo_inj[size_t(t) * (lr + G) + lr + g];
    float scale = 2.0f / (1.0f + sycl::native::exp(-inj));
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());
    if (D == 2048) {
        int i0 = threadIdx.x, i1 = threadIdx.x + 256;
        float4 a0 = x4[i0], b0 = o4[i0];
        float4 a1 = x4[i1], b1 = o4[i1];
        a0.x += b0.x * scale; a0.y += b0.y * scale; a0.z += b0.z * scale; a0.w += b0.w * scale;
        a1.x += b1.x * scale; a1.y += b1.y * scale; a1.z += b1.z * scale; a1.w += b1.w * scale;
        x4[i0] = a0; x4[i1] = a1;
        float ss = a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w
                 + a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w;
        ss += sycl::permute_group_by_xor(sg, ss, 8u);
        ss += sycl::permute_group_by_xor(sg, ss, 4u);
        ss += sycl::permute_group_by_xor(sg, ss, 2u);
        ss += sycl::permute_group_by_xor(sg, ss, 1u);
        if ((threadIdx.x & 15) == 0) smem[threadIdx.x >> 4] = ss;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += smem[i];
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
    } else {
        int n4 = D >> 2;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n4; i += 256) {
            float4 a = x4[i], b = o4[i];
            a.x += b.x * scale; a.y += b.y * scale; a.z += b.z * scale; a.w += b.w * scale;
            x4[i] = a;
            ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
        }
        ss += sycl::permute_group_by_xor(sg, ss, 8u);
        ss += sycl::permute_group_by_xor(sg, ss, 4u);
        ss += sycl::permute_group_by_xor(sg, ss, 2u);
        ss += sycl::permute_group_by_xor(sg, ss, 1u);
        if ((threadIdx.x & 15) == 0) smem[threadIdx.x >> 4] = ss;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += smem[i];
        float inv = rsqrtf(total / float(D) + eps);
        for (int i = threadIdx.x; i < n4; i += 256) {
            float4 a = x4[i], ww = w4[i];
            __half2 h0 = __floats2half2_rn(a.x * inv * ww.x, a.y * inv * ww.y);
            __half2 h1 = __floats2half2_rn(a.z * inv * ww.z, a.w * inv * ww.w);
            uint2 u; memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
            y16u[i] = u;
        }
    }

    });
}

// Deferred-residual Prefill Attention->FFN HC Combine + Norm (native SIMD16, 4 barriers vs 11!):
// Grid: dim3(T), Block: 256. Reads d_block_out ONCE across all 4 streams (FP16 or FP32), saves attn inject scale
// into attn_scale_out[t*4+g], and SKIPS writing 67 MB res_hc back (reapplied by fused MoE combine!).
template<bool OUT_FP16 = false>
inline void k_hc_combine_defer_norm_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  res_hc, const void*  out_raw,
    const float*  lo_inj, const float*  w_norm,
    __half*  Y16, float*  attn_scale_out,
    int lr, float eps, int D = 2048) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    int t = blockIdx.x;
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][16]>(_it.get_group());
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
            float scale = 2.0f / (1.0f + sycl::native::exp(-inj));
            if (threadIdx.x == 0) attn_scale_out[size_t(t) * 4 + g] = scale;

            const float4* x4 = reinterpret_cast<const float4*>(res_hc + (size_t(t) * 4 + g) * 2048);
            const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * 2048);
            uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * 4 + g) * 2048);

            float4 a0 = x4[i0], a1 = x4[i1];
            a0.x += b0.x * scale; a0.y += b0.y * scale; a0.z += b0.z * scale; a0.w += b0.w * scale;
            a1.x += b1.x * scale; a1.y += b1.y * scale; a1.z += b1.z * scale; a1.w += b1.w * scale;

            float ss = a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w
                     + a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w;
            ss += sycl::permute_group_by_xor(sg, ss, 8u);
            ss += sycl::permute_group_by_xor(sg, ss, 4u);
            ss += sycl::permute_group_by_xor(sg, ss, 2u);
            ss += sycl::permute_group_by_xor(sg, ss, 1u);
            if ((threadIdx.x & 15) == 0) smem[g][threadIdx.x >> 4] = ss;
            __syncthreads();
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) total += smem[g][w];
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
    } else {
        int n4 = D >> 2;
        auto load_o4 = [&](int i) -> float4 {
            if constexpr (OUT_FP16) {
                const uint2* o2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(out_raw) + size_t(t) * D);
                uint2 u = o2[i];
                __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                return make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                const float4* o4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(out_raw) + size_t(t) * D);
                return o4[i];
            }
        };
        for (int g = 0; g < 4; ++g) {
            float inj = lo_inj[size_t(t) * (lr + 4) + lr + g];
            float scale = 2.0f / (1.0f + sycl::native::exp(-inj));
            if (threadIdx.x == 0) attn_scale_out[size_t(t) * 4 + g] = scale;

            const float4* x4 = reinterpret_cast<const float4*>(res_hc + (size_t(t) * 4 + g) * D);
            const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * D);
            uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * 4 + g) * D);

            float ss = 0.0f;
            for (int i = threadIdx.x; i < n4; i += 256) {
                float4 a = x4[i], b = load_o4(i);
                a.x += b.x * scale; a.y += b.y * scale; a.z += b.z * scale; a.w += b.w * scale;
                ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
            }
            ss += sycl::permute_group_by_xor(sg, ss, 8u);
            ss += sycl::permute_group_by_xor(sg, ss, 4u);
            ss += sycl::permute_group_by_xor(sg, ss, 2u);
            ss += sycl::permute_group_by_xor(sg, ss, 1u);
            if ((threadIdx.x & 15) == 0) smem[g][threadIdx.x >> 4] = ss;
            __syncthreads();
            float total = 0.0f;
            #pragma unroll
            for (int w = 0; w < 16; ++w) total += smem[g][w];
            float inv = rsqrtf(total / float(D) + eps);
            for (int i = threadIdx.x; i < n4; i += 256) {
                float4 a = x4[i], b = load_o4(i), ww = w4[i];
                a.x += b.x * scale; a.y += b.y * scale; a.z += b.z * scale; a.w += b.w * scale;
                __half2 h0 = __floats2half2_rn(a.x * inv * ww.x, a.y * inv * ww.y);
                __half2 h1 = __floats2half2_rn(a.z * inv * ww.z, a.w * inv * ww.w);
                uint2 u; memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
                y16u[i] = u;
            }
        }
    }

    });
}

// Fused MoE Unpermute+Reduce + Deferred Attn Residual + FFN Residual + Next-Layer RMSNorm (native SIMD16!):
// Grid: dim3(T), Block: 256. Eliminates k_moe_unpermute_reduce_fp16 + halves res_hc DRAM writes!
template<bool WRITE_NORM, bool ATTN_FP16 = false, bool SH_FP16 = false>
inline void k_hc_combine_moe_and_norm_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    float*  res_hc,
    const void*  attn_out_raw,
    const float*  attn_scale_in,
    const __half*  down_pad_fp16,
    const int32_t*  pair_to_pad,
    const float*  top_w,
    const void*  sh_out_raw,
    const float*  sh_gate,
    const float*  lo_inj,
    const float*  w_norm,
    __half*  Y16,
    int lr, float eps, int D = 2048, int top_k = 8) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    int t = blockIdx.x;
    auto& s_pad = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[16]>(_it.get_group());
    auto& s_tw = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][16]>(_it.get_group());
    if (threadIdx.x < top_k) {
        int pair = t * top_k + threadIdx.x;
        s_pad[threadIdx.x] = pair_to_pad[pair];
        s_tw[threadIdx.x]  = top_w[pair];
    }
    __syncthreads();

    float sg_w = sh_gate[t];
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
        float4 m0 = make_float4(sh0.x * sg_w, sh0.y * sg_w, sh0.z * sg_w, sh0.w * sg_w);
        float4 m1 = make_float4(sh1.x * sg_w, sh1.y * sg_w, sh1.z * sg_w, sh1.w * sg_w);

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
            float sf = 2.0f / (1.0f + sycl::native::exp(-lo_inj[size_t(t) * (lr + 4) + lr + g]));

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
                ss += sycl::permute_group_by_xor(sg, ss, 8u);
                ss += sycl::permute_group_by_xor(sg, ss, 4u);
                ss += sycl::permute_group_by_xor(sg, ss, 2u);
                ss += sycl::permute_group_by_xor(sg, ss, 1u);
                if ((threadIdx.x & 15) == 0) smem[g][threadIdx.x >> 4] = ss;
                __syncthreads();
                float total = 0.0f;
                #pragma unroll
                for (int w = 0; w < 16; ++w) total += smem[g][w];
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
    } else {
        int n4 = D >> 2;
        float sa[4], sf[4];
        #pragma unroll
        for (int g = 0; g < 4; ++g) {
            sa[g] = attn_scale_in[size_t(t) * 4 + g];
            sf[g] = 2.0f / (1.0f + sycl::native::exp(-lo_inj[size_t(t) * (lr + 4) + lr + g]));
        }
        float ss[4] = {0.0f, 0.0f, 0.0f, 0.0f};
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
            float4 m = make_float4(sh.x * sg_w, sh.y * sg_w, sh.z * sg_w, sh.w * sg_w);
            for (int slot = 0; slot < top_k; ++slot) {
                int pad = s_pad[slot];
                float w = s_tw[slot];
                const uint2* d2 = reinterpret_cast<const uint2*>(down_pad_fp16 + size_t(pad) * D);
                uint2 u = d2[i];
                __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                m.x += w * f0.x; m.y += w * f0.y; m.z += w * f1.x; m.w += w * f1.y;
            }
            float4 ab;
            if constexpr (ATTN_FP16) {
                const uint2* ao2 = reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(attn_out_raw) + size_t(t) * D);
                uint2 u = ao2[i];
                __half2 h0, h1; memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
                float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
                ab = make_float4(f0.x, f0.y, f1.x, f1.y);
            } else {
                const float4* ao4 = reinterpret_cast<const float4*>(reinterpret_cast<const float*>(attn_out_raw) + size_t(t) * D);
                ab = ao4[i];
            }
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float4* x4 = reinterpret_cast<float4*>(res_hc + (size_t(t) * 4 + g) * D);
                float4 a = x4[i];
                a.x = (a.x + ab.x * sa[g]) + m.x * sf[g];
                a.y = (a.y + ab.y * sa[g]) + m.y * sf[g];
                a.z = (a.z + ab.z * sa[g]) + m.z * sf[g];
                a.w = (a.w + ab.w * sa[g]) + m.w * sf[g];
                x4[i] = a;
                if constexpr (WRITE_NORM) ss[g] += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
            }
        }
        if constexpr (WRITE_NORM) {
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float s = ss[g];
                s += sycl::permute_group_by_xor(sg, s, 8u);
                s += sycl::permute_group_by_xor(sg, s, 4u);
                s += sycl::permute_group_by_xor(sg, s, 2u);
                s += sycl::permute_group_by_xor(sg, s, 1u);
                if ((threadIdx.x & 15) == 0) smem[g][threadIdx.x >> 4] = s;
            }
            __syncthreads();
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                float total = 0.0f;
                #pragma unroll
                for (int w = 0; w < 16; ++w) total += smem[g][w];
                float inv = rsqrtf(total / float(D) + eps);
                const float4* x4 = reinterpret_cast<const float4*>(res_hc + (size_t(t) * 4 + g) * D);
                const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * D);
                uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * 4 + g) * D);
                for (int i = threadIdx.x; i < n4; i += 256) {
                    float4 a = x4[i], ww = w4[i];
                    __half2 h0 = __floats2half2_rn(a.x * inv * ww.x, a.y * inv * ww.y);
                    __half2 h1 = __floats2half2_rn(a.z * inv * ww.z, a.w * inv * ww.w);
                    uint2 u; memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
                    y16u[i] = u;
                }
            }
        }
    }

    });
}

inline void k_grouped_rmsnorm_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const float*  w_norm,
    __half*  Y16, int G, float eps, int D = 2048) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    int g = blockIdx.x, t = blockIdx.y;
    const float4* x4 = reinterpret_cast<const float4*>(X + (size_t(t) * G + g) * D);
    const float4* w4 = reinterpret_cast<const float4*>(w_norm + size_t(g) * D);
    uint2*      y16u = reinterpret_cast<uint2*>(Y16 + (size_t(t) * G + g) * D);
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());
    if (D == 2048) {
        int i0 = threadIdx.x, i1 = threadIdx.x + 256;
        float4 a0 = x4[i0], a1 = x4[i1];
        float ss = a0.x*a0.x + a0.y*a0.y + a0.z*a0.z + a0.w*a0.w
                 + a1.x*a1.x + a1.y*a1.y + a1.z*a1.z + a1.w*a1.w;
        ss += sycl::permute_group_by_xor(sg, ss, 8u);
        ss += sycl::permute_group_by_xor(sg, ss, 4u);
        ss += sycl::permute_group_by_xor(sg, ss, 2u);
        ss += sycl::permute_group_by_xor(sg, ss, 1u);
        if ((threadIdx.x & 15) == 0) smem[threadIdx.x >> 4] = ss;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += smem[i];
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
    } else {
        int n4 = D >> 2;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < n4; i += 256) {
            float4 a = x4[i];
            ss += a.x*a.x + a.y*a.y + a.z*a.z + a.w*a.w;
        }
        ss += sycl::permute_group_by_xor(sg, ss, 8u);
        ss += sycl::permute_group_by_xor(sg, ss, 4u);
        ss += sycl::permute_group_by_xor(sg, ss, 2u);
        ss += sycl::permute_group_by_xor(sg, ss, 1u);
        if ((threadIdx.x & 15) == 0) smem[threadIdx.x >> 4] = ss;
        __syncthreads();
        float total = 0.0f;
        #pragma unroll
        for (int i = 0; i < 16; ++i) total += smem[i];
        float inv = rsqrtf(total / float(D) + eps);
        for (int i = threadIdx.x; i < n4; i += 256) {
            float4 a = x4[i], ww = w4[i];
            __half2 h0 = __floats2half2_rn(a.x * inv * ww.x, a.y * inv * ww.y);
            __half2 h1 = __floats2half2_rn(a.z * inv * ww.z, a.w * inv * ww.w);
            uint2 u; memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
            y16u[i] = u;
        }
    }

    });
}

// Fused SiLU + Q8_1 quantize of lo_buf[0..255] + HC Up + Sigmoid + Gated Mean!
// Deletes 81 serial 1-block k_hc_lo_silu_q8 launches + 81 GPU barriers per decode step!
template<int MT>
inline void k_hc_up_from_lo_inj_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W_up, uint32_t type_up, size_t rb_up,
    const float*  lo_buf, int lo_stride,
    const float*  xn, float*  mixed,
    int D, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    auto& s_lo_q8 = *sycl::ext::oneapi::group_local_memory_for_overwrite<block_q8_1_act[MT][8]>(_it.get_group());

    // 4 waves quantize all 8 blocks (256 floats) of SiLU(lo_buf) directly into L1/LDS!
    #pragma unroll
    for (int m = 0; m < MT; ++m) if (m < T) {
        const float* src = lo_buf + size_t(m) * lo_stride;
        float v0 = src[(wave << 5) + lane];
        store_q8_1_lane(s_lo_q8[m][wave], v0 / (1.0f + expf(-v0)), lane);
        float v1 = src[((wave + 4) << 5) + lane];
        store_q8_1_lane(s_lo_q8[m][wave + 4], v1 / (1.0f + expf(-v1)), lane);
    }
    __syncthreads();

    int d = (blockIdx.x << 2) + wave;
    if (d >= D) return;
    if (type_up == GGML_HALO_Q8_0) {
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
            const block_q8_1_act& xb = s_lo_q8[m][b];
            int2 x8; memcpy(&x8, xb.qs + sub_i, 8);
            float dx = xb.d;
            float a0 = warp_sum32(d0 * dx * float(HALO_SUDOT4(true, w0.y, true, x8.y, HALO_SUDOT4(true, w0.x, true, x8.x, 0))));
            float a1 = warp_sum32(d1 * dx * float(HALO_SUDOT4(true, w1.y, true, x8.y, HALO_SUDOT4(true, w1.x, true, x8.x, 0))));
            float a2 = warp_sum32(d2 * dx * float(HALO_SUDOT4(true, w2.y, true, x8.y, HALO_SUDOT4(true, w2.x, true, x8.x, 0))));
            float a3 = warp_sum32(d3 * dx * float(HALO_SUDOT4(true, w3.y, true, x8.y, HALO_SUDOT4(true, w3.x, true, x8.x, 0))));
            if (lane == 0) {
                size_t base = size_t(m) * 4 * D + d;
                float s = xn[base + 0 * D] / (1.0f + expf(-a0))
                        + xn[base + 1 * D] / (1.0f + expf(-a1))
                        + xn[base + 2 * D] / (1.0f + expf(-a2))
                        + xn[base + 3 * D] / (1.0f + expf(-a3));
                mixed[size_t(m) * D + d] = s * 0.25f;
            }
        }
    } else {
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
            const block_q8_1_act& xb = s_lo_q8[m][b];
            int32_t xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 4); memcpy(&xhi, xb.qs + 16 + sub_i, 4);
            float dx = xb.d, xs = xb.s;
            float a0 = warp_sum32(d0 * dx * float(HALO_SUDOT4(true, qh0, true, xhi, HALO_SUDOT4(true, ql0, true, xlo, 0))) + mq0 * xs);
            float a1 = warp_sum32(d1 * dx * float(HALO_SUDOT4(true, qh1, true, xhi, HALO_SUDOT4(true, ql1, true, xlo, 0))) + mq1 * xs);
            float a2 = warp_sum32(d2 * dx * float(HALO_SUDOT4(true, qh2, true, xhi, HALO_SUDOT4(true, ql2, true, xlo, 0))) + mq2 * xs);
            float a3 = warp_sum32(d3 * dx * float(HALO_SUDOT4(true, qh3, true, xhi, HALO_SUDOT4(true, ql3, true, xlo, 0))) + mq3 * xs);
            if (lane == 0) {
                size_t base = size_t(m) * 4 * D + d;
                float s = xn[base + 0 * D] / (1.0f + expf(-a0))
                        + xn[base + 1 * D] / (1.0f + expf(-a1))
                        + xn[base + 2 * D] / (1.0f + expf(-a2))
                        + xn[base + 3 * D] / (1.0f + expf(-a3));
                mixed[size_t(m) * D + d] = s * 0.25f;
            }
        }
    }

    });
}

// Tiny 1-block-per-token SiLU + Q8_1 quantizer for HC low-rank [lr] (eliminates 512x redundant expf() + 6KB LDS!)
inline void k_hc_lo_silu_q8(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  lo_inj, int lo_stride,
    float*  lo_f32, block_q8_1_act*  lo_q8, int lr) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int t = blockIdx.x, wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int nwaves = blockDim.x >> 5;
    int nb = lr >> 5;
    for (int b = wave; b < nb; b += nwaves) {
        int idx = (b << 5) + lane;
        float v = lo_inj[size_t(t) * lo_stride + idx];
        float sv = v / (1.0f + expf(-v));
        lo_f32[size_t(t) * lr + idx] = sv;
        store_q8_1_lane(lo_q8[size_t(t) * nb + b], sv, lane);
    }

    });
}

// Zero-LDS, zero-barrier HC up + sigmoid + multiply xn + mean -> mixed [2048, T]!
// Reads pre-quantized lo_q8 (320B..1.9KB, 100% L1-resident!) with single-iteration uint2 HALO_Q8_0 / HALO_Q4!
template<int MT>
inline void k_hc_up_silu_gated_mean_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const uint8_t*  W_up, uint32_t type_up, size_t rb_up,
    const float*  lo_f32, const block_q8_1_act*  lo_q8,
    const float*  xn, float*  mixed,
    int D, int hc, int lr, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
            float a0 = warp_sum32(d0 * dx * float(HALO_SUDOT4(true, w0.y, true, x8.y, HALO_SUDOT4(true, w0.x, true, x8.x, 0))));
            float a1 = warp_sum32(d1 * dx * float(HALO_SUDOT4(true, w1.y, true, x8.y, HALO_SUDOT4(true, w1.x, true, x8.x, 0))));
            float a2 = warp_sum32(d2 * dx * float(HALO_SUDOT4(true, w2.y, true, x8.y, HALO_SUDOT4(true, w2.x, true, x8.x, 0))));
            float a3 = warp_sum32(d3 * dx * float(HALO_SUDOT4(true, w3.y, true, x8.y, HALO_SUDOT4(true, w3.x, true, x8.x, 0))));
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
            float a0 = warp_sum32(d0 * dx * float(HALO_SUDOT4(true, qh0, true, xhi, HALO_SUDOT4(true, ql0, true, xlo, 0))) + mq0 * xs);
            float a1 = warp_sum32(d1 * dx * float(HALO_SUDOT4(true, qh1, true, xhi, HALO_SUDOT4(true, ql1, true, xlo, 0))) + mq1 * xs);
            float a2 = warp_sum32(d2 * dx * float(HALO_SUDOT4(true, qh2, true, xhi, HALO_SUDOT4(true, ql2, true, xlo, 0))) + mq2 * xs);
            float a3 = warp_sum32(d3 * dx * float(HALO_SUDOT4(true, qh3, true, xhi, HALO_SUDOT4(true, ql3, true, xlo, 0))) + mq3 * xs);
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
                g0[m] += dw0 * dx * float(HALO_SUDOT4(true, w0, true, x4, 0));
                g1[m] += dw1 * dx * float(HALO_SUDOT4(true, w1, true, x4, 0));
                g2[m] += dw2 * dx * float(HALO_SUDOT4(true, w2, true, x4, 0));
                g3[m] += dw3 * dx * float(HALO_SUDOT4(true, w3, true, x4, 0));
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

    });
}

inline void k_hc_combine_from_loinj(sycl::queue& _q, dim3 _grid, dim3 _block, 
    float*  res_hc, const float*  out,
    const float*  lo_inj, int D, int hc, int lr, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float o = out[size_t(t) * D + d];
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) {
        float inj = lo_inj[size_t(t) * (lr + hc) + lr + s];
        res_hc[base + s * D] += o * (2.0f / (1.0f + expf(-inj)));
    }

    });
}

inline void k_hc_gated_mean(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  xn, const float*  gate,
    float*  mixed, int D, int hc, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float acc = 0.0f;
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) acc += xn[base + s * D] / (1.0f + expf(-gate[base + s * D]));
    mixed[size_t(t) * D + d] = acc * (1.0f / float(hc));

    });
}

inline void k_hc_combine(sycl::queue& _q, dim3 _grid, dim3 _block, 
    float*  res_hc, const float*  out,
    const float*  inject, int D, int hc, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float o = out[size_t(t) * D + d];
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) res_hc[base + s * D] += o * (2.0f / (1.0f + expf(-inject[size_t(t) * hc + s])));

    });
}

inline void k_hc_init(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  emb, float*  res_hc, int D, int hc, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float v = emb[size_t(t) * D + d];
    size_t base = size_t(t) * hc * D + d;
    for (int s = 0; s < hc; ++s) res_hc[base + s * D] = v;

    });
}

// ============================================================================
// Layer-1 PLE Kernels
// ============================================================================
inline void k_ple_gate_and_norm(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  key_in, const float*  val_in,
    const float*  hidden_in, const float*  w_norm_key,
    const float*  w_norm_q, const float*  w_norm_conv,
    float*  gated_out, float*  norm_out,
    int D, int hc, float eps) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int s = blockIdx.x, t = blockIdx.y;
    size_t off = (size_t(t) * hc + s) * D;
    const float* k_ptr = key_in + off, *h_ptr = hidden_in + off, *v_ptr = val_in + size_t(t) * D;
    const float* wk = w_norm_key + s * D, *wq = w_norm_q + s * D, *wc = w_norm_conv + s * D;

    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());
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

    });
}

inline void k_commit_snapshot_ptrs(sycl::queue& _q, dim3 _grid, dim3 _block, StateSlot* slots, int n_slots, int acc_idx) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int i = threadIdx.x;
    if (i < n_slots) {
        float* tmp = slots[i].cur;
        slots[i].cur = slots[i].snap[acc_idx];
        slots[i].snap[acc_idx] = tmp;
    }

    });
}

inline void k_copy_f32(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  src, float*  dst, int n) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = src[i];

    });
}

// Supports zero-copy per-step conv state snapshots via device StateSlot (HIP Graph friendly!)
inline void k_ple_dilated_conv_add(sycl::queue& _q, dim3 _grid, dim3 _block, 
    float*  hidden, const float*  gated,
    const float*  norm_in, const float*  conv_w,
    const StateSlot*  slot, bool save_snaps, int C, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

// ============================================================================
// Gated DeltaNet Kernels (fused conv1d+silu+L2norm+gates & norm+gate+Q8_1!)
// ============================================================================
// Grid: (32 + n_vh) heads (0..15=Q, 16..31=K, 32..32+n_vh-1=V), Block: 128 threads/head!
inline void k_gdn_conv_l2_gates(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  qkvz, const float*  conv_w,
    const float*  ba, const float*  ssm_dt, const float*  ssm_a,
    const StateSlot*  slot, bool save_snaps,
    float*  qkv_conv, float*  beta_out, float*  gate_out,
    int T, float eps, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int h = blockIdx.x, i = threadIdx.x;
    int c = h * 128 + i;
    int qkv_dim  = (32 + n_vh) * 128;
    int qkvz_dim = (32 + 2 * n_vh) * 128;
    float* conv_state = slot->cur;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    float h0 = conv_state[c * 3 + 0], h1 = conv_state[c * 3 + 1], h2 = conv_state[c * 3 + 2];
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][4]>(_it.get_group());

    for (int t = 0; t < T; ++t) {
        float x = qkvz[size_t(t) * qkvz_dim + c];
        float v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        float sv = v / (1.0f + expf(-v));
        h0 = h1; h1 = h2; h2 = x;
        if (save_snaps) {
            float* dst = slot->snap[t] + c * 3;
            dst[0] = h0; dst[1] = h1; dst[2] = h2;
        }
        if (i == 0 && h < n_vh) {
            float b_raw = ba[size_t(t) * (2 * n_vh) + h];
            float a_raw = ba[size_t(t) * (2 * n_vh) + n_vh + h] + ssm_dt[h];
            float sp = (a_raw > 20.0f) ? a_raw : log1pf(expf(a_raw));
            beta_out[size_t(t) * n_vh + h] = 1.0f / (1.0f + expf(-b_raw));
            gate_out[size_t(t) * n_vh + h] = sp * ssm_a[h];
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
    }
    if (!save_snaps) {
        conv_state[c * 3 + 0] = h0; conv_state[c * 3 + 1] = h1; conv_state[c * 3 + 2] = h2;
    }

    });
}

// Fast pure Conv1d + SiLU prefill kernel reading FP16 qkvz_fp16 directly (HALF the DRAM read!):
// Grid: dim3(32 + n_vh, (T+31)/32), Block: 128.
inline void k_gdn_conv_silu_prefill_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const __half*  qkvz_fp16, const float*  conv_w,
    const StateSlot*  slot, float*  qkv_conv, int T, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int c = blockIdx.x * 128 + threadIdx.x;
    int t0 = blockIdx.y * 32;
    if (t0 >= T) return;
    int t1 = min(T, t0 + 32);
    int qkv_dim  = (32 + n_vh) * 128;
    int qkvz_dim = (32 + 2 * n_vh) * 128;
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
        qkv_conv[size_t(t) * qkv_dim + c] = v / (1.0f + sycl::native::exp(-v));
    }

    });
}

inline void k_gdn_conv_state_save_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, const __half*  qkvz_fp16, const StateSlot*  slot, int T, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int c = blockIdx.x * 128 + threadIdx.x;
    int qkvz_dim = (32 + 2 * n_vh) * 128;
    float* conv_state = slot->cur;
    conv_state[c * 3 + 0] = __half2float(qkvz_fp16[size_t(T - 3) * qkvz_dim + c]);
    conv_state[c * 3 + 1] = __half2float(qkvz_fp16[size_t(T - 2) * qkvz_dim + c]);
    conv_state[c * 3 + 2] = __half2float(qkvz_fp16[size_t(T - 1) * qkvz_dim + c]);

    });
}

// Fast pure Conv1d + SiLU prefill kernel (NO L2 norm, NO barriers, NO beta/gate writes!):
// Grid: dim3(32 + n_vh, (T+31)/32), Block: 128 (1 thread per channel, 32 consecutive tokens).
inline void k_gdn_conv_silu_prefill(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  qkvz, const float*  conv_w,
    const StateSlot*  slot, float*  qkv_conv, int T, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int c = blockIdx.x * 128 + threadIdx.x;
    int t0 = blockIdx.y * 32;
    if (t0 >= T) return;
    int t1 = min(T, t0 + 32);
    int qkv_dim  = (32 + n_vh) * 128;
    int qkvz_dim = (32 + 2 * n_vh) * 128;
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
        qkv_conv[size_t(t) * qkv_dim + c] = v / (1.0f + sycl::native::exp(-v));
    }

    });
}

// Parallel Prefill GDN Conv1d + L2-Norm + Gates: dim3(32 + n_vh, (T+15)/16), block=128
inline void k_gdn_conv_l2_gates_prefill(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  qkvz, const float*  conv_w,
    const float*  ba, const float*  ssm_dt, const float*  ssm_a,
    const StateSlot*  slot,
    float*  qkv_conv, float*  beta_out, float*  gate_out,
    int T, float eps, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int h = blockIdx.x, i = threadIdx.x;
    int t0 = blockIdx.y * 16;
    if (t0 >= T) return;
    int t1 = min(T, t0 + 16);
    int c = h * 128 + i;
    int qkv_dim  = (32 + n_vh) * 128;
    int qkvz_dim = (32 + 2 * n_vh) * 128;
    const float* conv_state = slot->cur;
    float w0 = conv_w[c * 4 + 0], w1 = conv_w[c * 4 + 1], w2 = conv_w[c * 4 + 2], w3 = conv_w[c * 4 + 3];
    auto get_prev = [&](int k) -> float {
        return (k >= 0) ? qkvz[size_t(k) * qkvz_dim + c] : conv_state[c * 3 + (k + 3)];
    };
    float h0 = get_prev(t0 - 3), h1 = get_prev(t0 - 2), h2 = get_prev(t0 - 1);
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());

    for (int t = t0; t < t1; ++t) {
        float x = qkvz[size_t(t) * qkvz_dim + c];
        float v = w0 * h0 + w1 * h1 + w2 * h2 + w3 * x;
        float sv = v / (1.0f + expf(-v));
        h0 = h1; h1 = h2; h2 = x;
        if (i == 0 && h < n_vh) {
            float b_raw = ba[size_t(t) * (2 * n_vh) + h];
            float a_raw = ba[size_t(t) * (2 * n_vh) + n_vh + h] + ssm_dt[h];
            float sp = (a_raw > 20.0f) ? a_raw : log1pf(expf(a_raw));
            beta_out[size_t(t) * n_vh + h] = 1.0f / (1.0f + expf(-b_raw));
            gate_out[size_t(t) * n_vh + h] = sp * ssm_a[h];
        }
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
    }

    });
}

inline void k_gdn_conv_state_save(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  qkvz, const StateSlot*  slot, int T, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int c = blockIdx.x * 128 + threadIdx.x;
    int qkvz_dim = (32 + 2 * n_vh) * 128;
    float* conv_state = slot->cur;
    conv_state[c * 3 + 0] = qkvz[size_t(T - 3) * qkvz_dim + c];
    conv_state[c * 3 + 1] = qkvz[size_t(T - 2) * qkvz_dim + c];
    conv_state[c * 3 + 2] = qkvz[size_t(T - 1) * qkvz_dim + c];

    });
}

// 100% COALESCED 16-VGPR Native SIMD16 GDN Recurrence: dim3(n_vh, 8), block=128 (8 SIMD16 subgroups)!
// Native Xe3 SIMD16 width halves GRF pressure & cuts 32x subgroup reductions/tok from 5 stages to 4!
inline void k_gdn_recurrent(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  qkv_conv, const float*  beta_in,
    const float*  gate_in, const StateSlot*  slot,
    bool save_snaps, float*  out_all, int T, int n_vh = 32) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    auto sum16 = [&](float v) -> float {
        v += sycl::permute_group_by_xor(sg, v, 8u);
        v += sycl::permute_group_by_xor(sg, v, 4u);
        v += sycl::permute_group_by_xor(sg, v, 2u);
        v += sycl::permute_group_by_xor(sg, v, 1u);
        return v;
    };

    int hv = blockIdx.x, blk_r = blockIdx.y, hk = hv & 15;
    int i = threadIdx.x, wave = i >> 4, lane = i & 15;
    int j0 = blk_r * 16;
    int qkv_dim = (32 + n_vh) * 128;
    int z_dim   = n_vh * 128;
    float* S_base = slot->cur + size_t(hv * 128 + j0) * 128;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = S_base[size_t(r) * 128 + i];

    auto& smem_k = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][16][8]>(_it.get_group());
    auto& smem_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][16][8]>(_it.get_group());
    auto& s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][16]>(_it.get_group());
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
            float p = sum16(s_reg[r] * k_i);
            if (lane == 0) smem_k[sb][r][wave] = p;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float dot_k = (smem_k[sb][r][0] + smem_k[sb][r][1]) + (smem_k[sb][r][2] + smem_k[sb][r][3])
                        + (smem_k[sb][r][4] + smem_k[sb][r][5]) + (smem_k[sb][r][6] + smem_k[sb][r][7]);
            float delta = (s_v[sb][r] - dot_k) * beta;
            s_reg[r] += k_i * delta;
            float po = sum16(s_reg[r] * q_i);
            if (lane == 0) smem_o[sb][r][wave] = po;
        }
        __syncthreads();

        if (i < 16) {
            float tot_o = (smem_o[sb][i][0] + smem_o[sb][i][1]) + (smem_o[sb][i][2] + smem_o[sb][i][3])
                        + (smem_o[sb][i][4] + smem_o[sb][i][5]) + (smem_o[sb][i][6] + smem_o[sb][i][7]);
            out_all[size_t(t) * z_dim + hv * 128 + j0 + i] = tot_o * q_scale;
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

    });
}

// Batched n_recr-layer exact FP32 Native SIMD16 GDN middle-step replay from snap[0] -> cur (1 <= acc_idx <= T-2).
// Grid: dim3(n_vh, 8, n_recr), Block: 128 (8 SIMD16 subgroups).
inline void k_gdn_replay_mid(sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* qkv_all, const float* beta_all,
    const float* gate_all, const StateSlot* ssm_slots,
    int acc_idx, int max_snap, int n_vh = 32) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    auto sum16 = [&](float v) -> float {
        v += sycl::permute_group_by_xor(sg, v, 8u);
        v += sycl::permute_group_by_xor(sg, v, 4u);
        v += sycl::permute_group_by_xor(sg, v, 2u);
        v += sycl::permute_group_by_xor(sg, v, 1u);
        return v;
    };

    int hv = blockIdx.x, blk_r = blockIdx.y, gi = blockIdx.z, hk = hv & 15;
    int i = threadIdx.x, wave = i >> 4, lane = i & 15;
    int j0 = blk_r * 16;
    int qkv_dim = (32 + n_vh) * 128;
    const StateSlot& slot = ssm_slots[gi];
    const float* S0_base = slot.snap[0] + size_t(hv * 128 + j0) * 128;
    float*       S_dst   = slot.cur     + size_t(hv * 128 + j0) * 128;

    float s_reg[16];
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = S0_base[size_t(r) * 128 + i];

    auto& smem_k = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16][8]>(_it.get_group());
    auto& s_v    = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());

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
            float p = sum16(s_reg[r] * k_i);
            if (lane == 0) smem_k[r][wave] = p;
        }
        __syncthreads();

        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            float dot_k = (smem_k[r][0] + smem_k[r][1]) + (smem_k[r][2] + smem_k[r][3])
                        + (smem_k[r][4] + smem_k[r][5]) + (smem_k[r][6] + smem_k[r][7]);
            float delta = (s_v[r] - dot_k) * beta;
            s_reg[r] += k_i * delta;
        }
        if (t < acc_idx) __syncthreads();
    }
    #pragma unroll
    for (int r = 0; r < 16; ++r) S_dst[size_t(r) * 128 + i] = s_reg[r];

    });
}

// ============================================================================
// Chunkwise WY WMMA-FP16 Gated DeltaNet Kernels (C=64, ~5x faster than SGEMM, FP32 state!)
// ============================================================================
inline void k_gdn_chunk_prep_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  qkv_conv, const float*  beta_in,
    const float*  gate_in,
    __half*  Q_raw, __half*  K_raw,
    __half*  Q_dec, __half*  K_bg,
    __half*  V_beta, __half*  K_end,
    float*  G_cum, float*  g_end_out, int n_chunks, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int hv = blockIdx.x, c = blockIdx.y, hk = hv & 15, i = threadIdx.x;
    int qkv_dim = (32 + n_vh) * 128;
    auto& s_g = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(_it.get_group());
    auto& s_b = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(_it.get_group());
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

    });
}

inline void k_gdn_chunk_invert_and_mask_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const __half*  KK, const __half*  QK,
    const float*  beta_in, const float*  G_cum,
    __half*  M_out, __half*  Attn_out, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int hv = blockIdx.x, c = blockIdx.y, j = threadIdx.x;
    size_t mat_off = (size_t(c) * n_vh + hv) * (64 * 64);
    const __half* kk = KK + mat_off;
    const __half* qk = QK + mat_off;
    __half* mo = M_out + mat_off;
    __half* ao = Attn_out + mat_off;

    auto& sG = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(_it.get_group());
    auto& sB = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(_it.get_group());
    auto& sA = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64][64]>(_it.get_group());
    auto& sM = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64][64]>(_it.get_group());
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

    });
}

// Convert FP32 state S -> FP16 S_fp16 (for WMMA GEMMs) AND also update FP32 S = g_end*S + dS_fp16!
inline void k_gdn_state_to_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, const StateSlot*  slot, __half*  S_fp16, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int idx = (blockIdx.x * blockDim.x + threadIdx.x) * 4;
    if (idx < n_vh * 128 * 128) {
        float4 v = *reinterpret_cast<const float4*>(slot->cur + idx);
        __half2* d2 = reinterpret_cast<__half2*>(S_fp16 + idx);
        d2[0] = __floats2half2_rn(v.x, v.y);
        d2[1] = __floats2half2_rn(v.z, v.w);
    }

    });
}

inline void k_gdn_state_update_and_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const StateSlot*  slot, const __half*  dS_fp16,
    const float*  g_end_c, __half*  S_fp16) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

inline void k_gdn_unpack_out_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, const __half*  O_chunks, float*  out_all, int n_chunks, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int i = threadIdx.x, r = blockIdx.x, hv = blockIdx.y, c = blockIdx.z;
    int t = c * 64 + r;
    out_all[size_t(t) * (n_vh * 128) + hv * 128 + i] = __half2float(O_chunks[((size_t(c) * n_vh + hv) * 64 + r) * 128 + i]);

    });
}

// Fused GDN RMSNorm + Sigmoid Gate + optional Q8_1 quantization (Native SIMD16, Block=64, 1 barrier!)
inline void k_gdn_norm_gate_q8(sycl::queue& _q, dim3 _grid, dim3 _block, 
    float*  out_all, block_q8_1_act*  out_q8,
    const float*  qkvz, const float*  w_norm, float eps, int n_vh = 32) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    const int hv = blockIdx.x, t = blockIdx.y, i2 = threadIdx.x;
    const int wave = i2 >> 4, lane = i2 & 15;
    const int z_dim    = n_vh * 128;
    const int qkv_dim  = (32 + n_vh) * 128;
    const int qkvz_dim = qkv_dim + z_dim;
    const int z_nb     = n_vh * 4;
    float2*       y2 = reinterpret_cast<float2*>(out_all + size_t(t) * z_dim + hv * 128);
    const float2* z2 = reinterpret_cast<const float2*>(qkvz + size_t(t) * qkvz_dim + qkv_dim + hv * 128);
    const float2* w2 = reinterpret_cast<const float2*>(w_norm);
    const float2 v = y2[i2];
    const float ss = sycl::reduce_over_group(sg, v.x * v.x + v.y * v.y, sycl::plus<float>());
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    const float inv = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 128.0f) + eps);
    const float2 zv = z2[i2];
    const float2 wv = w2[i2];
    const float val0 = (v.x * inv * wv.x) / (1.0f + expf(-zv.x));
    const float val1 = (v.y * inv * wv.y) / (1.0f + expf(-zv.y));
    y2[i2] = make_float2(val0, val1);
    if (out_q8) store_q8_1_pair_s16(sg, out_q8[size_t(t) * z_nb + hv * 4 + wave], val0, val1, lane);

    });
}

// ============================================================================
// QSA Kernels (native SIMD16 on Xe3, support device-side d_pos0 for graph capture!)
// Grid: dim3(18, T), Block: 128 (8 SIMD16 subgroups = 8x32 dims, 2 elems/lane)
// ============================================================================
template<typename QT = float>
inline void k_qsa_qk_norm_rope_store(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const QT*  q_full, const float*  k_in,
    const float*  v_in, const float*  w_qnorm,
    const float*  w_knorm, float*  q_out,
    float*  gate_out, __half*  k_cache,
    __half*  v_cache, const int32_t*  d_pos0, int pos0_imm, float freq_base, float eps, int n_qh = 16) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, pos = pos0 + t;
    int sg_id = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
    int i0 = tid * 2, i1 = i0 + 1;
    int q_dim = n_qh * 256, qfull_dim = n_qh * 512;
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[256]>(_it.get_group());
    auto& rbuf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());

    auto block_rsqrt = [&](float v0, float v1) {
        float ss = v0 * v0 + v1 * v1;
        ss += sycl::permute_group_by_xor(sg, ss, 8);
        ss += sycl::permute_group_by_xor(sg, ss, 4);
        ss += sycl::permute_group_by_xor(sg, ss, 2);
        ss += sycl::permute_group_by_xor(sg, ss, 1);
        if (lane == 0) rbuf[sg_id] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += rbuf[w];
            rbuf[0] = rsqrtf(tot / 256.0f + eps);
        }
        __syncthreads();
        return rbuf[0];
    };

    if (b < n_qh) {
        const QT* qsrc = q_full + size_t(t) * qfull_dim + b * 512;
        float q0, q1;
        if constexpr (std::is_same_v<QT, __half>) {
            uint32_t u = *reinterpret_cast<const uint32_t*>(qsrc + i0);
            __half2 h; memcpy(&h, &u, 4);
            float2 f = __half22float2(h);
            q0 = f.x; q1 = f.y;
        } else {
            float2 f = *reinterpret_cast<const float2*>(qsrc + i0);
            q0 = f.x; q1 = f.y;
        }
        if (gate_out) {
            float g0, g1;
            if constexpr (std::is_same_v<QT, __half>) {
                uint32_t u = *reinterpret_cast<const uint32_t*>(qsrc + 256 + i0);
                __half2 h; memcpy(&h, &u, 4);
                float2 f = __half22float2(h);
                g0 = f.x; g1 = f.y;
            } else {
                float2 f = *reinterpret_cast<const float2*>(qsrc + 256 + i0);
                g0 = f.x; g1 = f.y;
            }
            *reinterpret_cast<float2*>(gate_out + size_t(t) * q_dim + b * 256 + i0) = make_float2(g0, g1);
        }
        float inv_rms = block_rsqrt(q0, q1);
        float2 wq = *reinterpret_cast<const float2*>(w_qnorm + i0);
        float r0 = q0 * inv_rms * wq.x;
        float r1 = q1 * inv_rms * wq.y;
        if (i0 < 64) { smem[i0] = r0; smem[i1] = r1; }
        __syncthreads();
        if (i0 < 64) {
            int p0 = i0 & 31, p1 = i1 & 31;
            float th0 = float(pos) * powf(freq_base, -2.0f * float(p0) / 64.0f);
            float th1 = float(pos) * powf(freq_base, -2.0f * float(p1) / 64.0f);
            float c0 = cosf(th0), s0 = sinf(th0);
            float c1 = cosf(th1), s1 = sinf(th1);
            r0 = (i0 < 32) ? (smem[p0] * c0 - smem[p0 + 32] * s0) : (smem[p0] * s0 + smem[p0 + 32] * c0);
            r1 = (i1 < 32) ? (smem[p1] * c1 - smem[p1 + 32] * s1) : (smem[p1] * s1 + smem[p1 + 32] * c1);
        }
        *reinterpret_cast<float2*>(q_out + size_t(t) * q_dim + b * 256 + i0) = make_float2(r0, r1);
    } else {
        int hk = b - n_qh;
        const float* ksrc = k_in + size_t(t) * 512 + hk * 256;
        const float* vsrc = v_in + size_t(t) * 512 + hk * 256;
        float2 kf = *reinterpret_cast<const float2*>(ksrc + i0);
        float inv_rms = block_rsqrt(kf.x, kf.y);
        float2 wk = *reinterpret_cast<const float2*>(w_knorm + i0);
        float r0 = kf.x * inv_rms * wk.x;
        float r1 = kf.y * inv_rms * wk.y;
        if (i0 < 64) { smem[i0] = r0; smem[i1] = r1; }
        __syncthreads();
        if (i0 < 64) {
            int p0 = i0 & 31, p1 = i1 & 31;
            float th0 = float(pos) * powf(freq_base, -2.0f * float(p0) / 64.0f);
            float th1 = float(pos) * powf(freq_base, -2.0f * float(p1) / 64.0f);
            float c0 = cosf(th0), s0 = sinf(th0);
            float c1 = cosf(th1), s1 = sinf(th1);
            r0 = (i0 < 32) ? (smem[p0] * c0 - smem[p0 + 32] * s0) : (smem[p0] * s0 + smem[p0 + 32] * c0);
            r1 = (i1 < 32) ? (smem[p1] * c1 - smem[p1 + 32] * s1) : (smem[p1] * s1 + smem[p1 + 32] * c1);
        }
        float2 vf = *reinterpret_cast<const float2*>(vsrc + i0);
        size_t dst_off = (size_t(pos) * 2 + hk) * 256 + i0;
        __half2 kh = __floats2half2_rn(r0, r1);
        __half2 vh = __floats2half2_rn(vf.x, vf.y);
        uint32_t ku, vu; memcpy(&ku, &kh, 4); memcpy(&vu, &vh, 4);
        *reinterpret_cast<uint32_t*>(k_cache + dst_off) = ku;
        *reinterpret_cast<uint32_t*>(v_cache + dst_off) = vu;
    }

    });
}

// Per-32-element Q8_0 KV cache store (native SIMD16: 1 subgroup = 1 exact 32-elem Q8_0 block!)
template<typename QT = float>
inline void k_qsa_qk_norm_rope_store_q8(sycl::queue& _q, dim3 _grid, dim3 _block,
    const QT* q_full, const float* k_in,
    const float* v_in, const float* w_qnorm,
    const float* w_knorm, float* q_out,
    float* gate_out,
    int8_t* k_q8, __half* k_sc,
    int8_t* v_q8, __half* v_sc,
    const int32_t* d_pos0, int pos0_imm, float freq_base, float eps, int n_qh = 16) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int b = blockIdx.x, t = blockIdx.y, tid = threadIdx.x, pos = pos0 + t;
    int sg_id = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
    int i0 = tid * 2, i1 = i0 + 1;
    int q_dim = n_qh * 256, qfull_dim = n_qh * 512;
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[256]>(_it.get_group());
    auto& rbuf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());

    auto block_rsqrt = [&](float v0, float v1) {
        float ss = v0 * v0 + v1 * v1;
        ss += sycl::permute_group_by_xor(sg, ss, 8);
        ss += sycl::permute_group_by_xor(sg, ss, 4);
        ss += sycl::permute_group_by_xor(sg, ss, 2);
        ss += sycl::permute_group_by_xor(sg, ss, 1);
        if (lane == 0) rbuf[sg_id] = ss;
        __syncthreads();
        if (tid == 0) {
            float tot = 0.0f;
            #pragma unroll
            for (int w = 0; w < 8; ++w) tot += rbuf[w];
            rbuf[0] = rsqrtf(tot / 256.0f + eps);
        }
        __syncthreads();
        return rbuf[0];
    };

    if (b < n_qh) {
        const QT* qsrc = q_full + size_t(t) * qfull_dim + b * 512;
        float q0, q1;
        if constexpr (std::is_same_v<QT, __half>) {
            uint32_t u = *reinterpret_cast<const uint32_t*>(qsrc + i0);
            __half2 h; memcpy(&h, &u, 4);
            float2 f = __half22float2(h);
            q0 = f.x; q1 = f.y;
        } else {
            float2 f = *reinterpret_cast<const float2*>(qsrc + i0);
            q0 = f.x; q1 = f.y;
        }
        if (gate_out) {
            float g0, g1;
            if constexpr (std::is_same_v<QT, __half>) {
                uint32_t u = *reinterpret_cast<const uint32_t*>(qsrc + 256 + i0);
                __half2 h; memcpy(&h, &u, 4);
                float2 f = __half22float2(h);
                g0 = f.x; g1 = f.y;
            } else {
                float2 f = *reinterpret_cast<const float2*>(qsrc + 256 + i0);
                g0 = f.x; g1 = f.y;
            }
            *reinterpret_cast<float2*>(gate_out + size_t(t) * q_dim + b * 256 + i0) = make_float2(g0, g1);
        }
        float inv_rms = block_rsqrt(q0, q1);
        float2 wq = *reinterpret_cast<const float2*>(w_qnorm + i0);
        float r0 = q0 * inv_rms * wq.x;
        float r1 = q1 * inv_rms * wq.y;
        if (i0 < 64) { smem[i0] = r0; smem[i1] = r1; }
        __syncthreads();
        if (i0 < 64) {
            int p0 = i0 & 31, p1 = i1 & 31;
            float th0 = float(pos) * powf(freq_base, -2.0f * float(p0) / 64.0f);
            float th1 = float(pos) * powf(freq_base, -2.0f * float(p1) / 64.0f);
            float c0 = cosf(th0), s0 = sinf(th0);
            float c1 = cosf(th1), s1 = sinf(th1);
            r0 = (i0 < 32) ? (smem[p0] * c0 - smem[p0 + 32] * s0) : (smem[p0] * s0 + smem[p0 + 32] * c0);
            r1 = (i1 < 32) ? (smem[p1] * c1 - smem[p1 + 32] * s1) : (smem[p1] * s1 + smem[p1 + 32] * c1);
        }
        *reinterpret_cast<float2*>(q_out + size_t(t) * q_dim + b * 256 + i0) = make_float2(r0, r1);
    } else {
        int hk = b - n_qh;
        const float* ksrc = k_in + size_t(t) * 512 + hk * 256;
        const float* vsrc = v_in + size_t(t) * 512 + hk * 256;
        float2 kf = *reinterpret_cast<const float2*>(ksrc + i0);
        float inv_rms = block_rsqrt(kf.x, kf.y);
        float2 wk = *reinterpret_cast<const float2*>(w_knorm + i0);
        float r0 = kf.x * inv_rms * wk.x;
        float r1 = kf.y * inv_rms * wk.y;
        if (i0 < 64) { smem[i0] = r0; smem[i1] = r1; }
        __syncthreads();
        if (i0 < 64) {
            int p0 = i0 & 31, p1 = i1 & 31;
            float th0 = float(pos) * powf(freq_base, -2.0f * float(p0) / 64.0f);
            float th1 = float(pos) * powf(freq_base, -2.0f * float(p1) / 64.0f);
            float c0 = cosf(th0), s0 = sinf(th0);
            float c1 = cosf(th1), s1 = sinf(th1);
            r0 = (i0 < 32) ? (smem[p0] * c0 - smem[p0 + 32] * s0) : (smem[p0] * s0 + smem[p0 + 32] * c0);
            r1 = (i1 < 32) ? (smem[p1] * c1 - smem[p1 + 32] * s1) : (smem[p1] * s1 + smem[p1 + 32] * c1);
        }
        float2 vf = *reinterpret_cast<const float2*>(vsrc + i0);
        float kamax = fmaxf(fabsf(r0), fabsf(r1));
        kamax = fmaxf(kamax, sycl::permute_group_by_xor(sg, kamax, 8));
        kamax = fmaxf(kamax, sycl::permute_group_by_xor(sg, kamax, 4));
        kamax = fmaxf(kamax, sycl::permute_group_by_xor(sg, kamax, 2));
        kamax = fmaxf(kamax, sycl::permute_group_by_xor(sg, kamax, 1));
        float kd = kamax * (1.0f / 127.0f);
        float kid = (kd > 0.0f) ? (1.0f / kd) : 0.0f;
        uint16_t kq0 = uint16_t(uint8_t(static_cast<int8_t>(max(-127, min(127, __float2int_rn(r0 * kid))))));
        uint16_t kq1 = uint16_t(uint8_t(static_cast<int8_t>(max(-127, min(127, __float2int_rn(r1 * kid))))));

        float vamax = fmaxf(fabsf(vf.x), fabsf(vf.y));
        vamax = fmaxf(vamax, sycl::permute_group_by_xor(sg, vamax, 8));
        vamax = fmaxf(vamax, sycl::permute_group_by_xor(sg, vamax, 4));
        vamax = fmaxf(vamax, sycl::permute_group_by_xor(sg, vamax, 2));
        vamax = fmaxf(vamax, sycl::permute_group_by_xor(sg, vamax, 1));
        float vd = vamax * (1.0f / 127.0f);
        float vid = (vd > 0.0f) ? (1.0f / vd) : 0.0f;
        uint16_t vq0 = uint16_t(uint8_t(static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf.x * vid))))));
        uint16_t vq1 = uint16_t(uint8_t(static_cast<int8_t>(max(-127, min(127, __float2int_rn(vf.y * vid))))));

        size_t head_idx = size_t(pos) * 2 + hk;
        *reinterpret_cast<uint16_t*>(k_q8 + head_idx * 256 + i0) = uint16_t(kq0 | (kq1 << 8));
        *reinterpret_cast<uint16_t*>(v_q8 + head_idx * 256 + i0) = uint16_t(vq0 | (vq1 << 8));
        if (lane == 0) {
            k_sc[head_idx * 8 + sg_id] = __float2half(kd);
            v_sc[head_idx * 8 + sg_id] = __float2half(vd);
        }
    }

    });
}

inline void k_qsa_idx_store_and_pool(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  k_raw, float*  idx_raw_cache, const int32_t*  d_pos0, int pos0_imm, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int t = blockIdx.x, i = threadIdx.x;
    if (t < T) idx_raw_cache[size_t(pos0 + t) * 128 + i] = k_raw[size_t(t) * 128 + i];

    });
}

inline void k_qsa_idx_build_pools(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  idx_raw_cache, const float*  w_knorm,
    float*  idx_pool_cache, const int32_t*  d_pos0, int pos0_imm, int T, float freq_base, float eps) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(_it.get_group());
    auto& rbuf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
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

    });
}

inline void k_qsa_idx_q_norm_rope(sycl::queue& _q, dim3 _grid, dim3 _block, 
    float*  q_idx, const float*  w_qnorm, const int32_t*  d_pos0, int pos0_imm, float freq_base, float eps) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int h = blockIdx.x, t = blockIdx.y, i = threadIdx.x, pos = pos0 + t;
    float* qp = q_idx + size_t(t) * 512 + h * 128;
    float v = qp[i];
    float ss = warp_sum32(v * v);
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(_it.get_group());
    auto& rbuf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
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

    });
}

inline void k_qsa_idx_score(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  q_idx, const float*  idx_pool_cache,
    float*  scores, const int32_t*  d_pos0, int pos0_imm, int T, int score_stride) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

inline void k_qsa_select_top512_pools(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  scores, int32_t*  top_pools, int score_stride, const int32_t*  d_pos0, int pos0_imm) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int t = blockIdx.x, tid = threadIdx.x;
    const float* sc = scores + size_t(t) * score_stride;
    int32_t* out = top_pools + size_t(t) * 512;
    int vis_pools = (pos0 + t + 1) / 4;
    if (vis_pools <= 512) { for (int i = tid; i < 512; i += blockDim.x) out[i] = (i < vis_pools) ? i : -1; return; }
    auto& s_min = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
    auto& s_max = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
    auto& lo = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(_it.get_group());
    auto& hi = *sycl::ext::oneapi::group_local_memory_for_overwrite<float>(_it.get_group());
    auto& cnt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(_it.get_group());
    auto& s_hist = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[256]>(_it.get_group());
    auto& s_above = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(_it.get_group());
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
    auto& s_wcnt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(_it.get_group());
    auto& s_woff = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(_it.get_group());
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

    });
}

// Dense QSA Tensor-Core Prefill Helpers + GQA-8/12 Sparse Attention (8x less KV DRAM traffic!)
inline void k_qsa_pack_q_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  q_in, __half*  q_out, int T, int n_qh = 16) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    // q_in: [T, n_qh, 256] -> q_out: [n_qh, T, 256] (head-major for strided-batched GEMM!)
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y, h = blockIdx.z;
    if (d < 256 && t < T) {
        q_out[(size_t(h) * T + t) * 256 + d] = __float2half(q_in[(size_t(t) * n_qh + h) * 256 + d]);
    }

    });
}

inline void k_qsa_pack_kv_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const __half*  k_cache, const __half*  v_cache,
    __half*  k_out, __half*  v_out, int kv_len) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    // k_cache: [kv_len, 2, 256] -> k_out: [2, kv_len, 256]
    int d = blockIdx.x * blockDim.x + threadIdx.x;
    int pos = blockIdx.y, hk = blockIdx.z;
    if (d < 256 && pos < kv_len) {
        size_t src = (size_t(pos) * 2 + hk) * 256 + d;
        size_t dst = (size_t(hk) * kv_len + pos) * 256 + d;
        k_out[dst] = k_cache[src];
        v_out[dst] = v_cache[src];
    }

    });
}

// 1-pass register-cached causal softmax on S_fp16 [8, T, kv_len] (kv_len <= 2048 -> 8 elems/thread in regs!)
inline void k_qsa_causal_softmax_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, __half*  S, int kv_len, int pos0, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int t = blockIdx.x, h = blockIdx.y, tid = threadIdx.x;
    __half* row = S + (size_t(h) * T + t) * kv_len;
    int max_k = pos0 + t;
    auto& rbuf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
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

    });
}

// Unpack O_fp16 [gqa, T, 256] for KV-head group hk (heads hk*gqa .. hk*gqa+gqa-1) + apply sigmoid gate -> out_buf [T, n_qh, 256] FP32
inline void k_qsa_unpack_gate_f32(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const __half*  O_fp16, const float*  gate_in,
    float*  out_buf, int hk, int T, int n_qh = 16) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = threadIdx.x, h_loc = blockIdx.x, t = blockIdx.y;
    int gqa = n_qh >> 1;
    int q_dim = n_qh * 256;
    int h = hk * gqa + h_loc;
    float o = __half2float(O_fp16[(size_t(h_loc) * T + t) * 256 + d]);
    float g = gate_in[size_t(t) * q_dim + h * 256 + d];
    out_buf[size_t(t) * q_dim + h * 256 + d] = o / (1.0f + expf(-g));

    });
}

// GQA Sparse Attention (Native Xe3 SIMD16: block=128 = 8 SIMD16 subgroups = up to 8 Q-heads/WG, grid.x = 2 * ((gqa+7)/8))
inline void k_qsa_sparse_gqa8(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  q_in, const float*  gate_in,
    const __half*  k_cache, const __half*  v_cache,
    const int32_t*  top_pools, float*  out_buf,
    block_q8_1_act*  out_q8,
    const int32_t*  d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1, g_blks = (gqa + 7) >> 3;
    int hk = blockIdx.x / g_blks, sub_g = blockIdx.x % g_blks, t = blockIdx.y;
    int tid = threadIdx.x, wave = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
    int h_loc = sub_g * 8 + wave;
    bool active = (h_loc < gqa);
    int h = hk * gqa + (active ? h_loc : 0);
    int q_dim = n_qh * 256, q_nb = n_qh * 8;
    int pos = pos0 + t;

    float q0[8], q1[8], acc0[8], acc1[8];
    const float* qp = q_in + size_t(t) * q_dim + h * 256;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float2 qf = *reinterpret_cast<const float2*>(qp + r * 32 + lane * 2);
        q0[r] = qf.x * 0.0625f; q1[r] = qf.y * 0.0625f;
        acc0[r] = 0.0f; acc1[r] = 0.0f;
    }
    float m_i = -1e30f, l_i = 0.0f;

    auto& sK = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[4][256]>(_it.get_group());
    auto& sV = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[4][256]>(_it.get_group());

    auto sg_sum = [&](float v) {
        v += sycl::permute_group_by_xor(sg, v, 8);
        v += sycl::permute_group_by_xor(sg, v, 4);
        v += sycl::permute_group_by_xor(sg, v, 2);
        v += sycl::permute_group_by_xor(sg, v, 1);
        return v;
    };

    auto attend_pool4 = [&](int c0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t o = (size_t(c0 + j) * 2 + hk) * 256 + tid * 2;
            *reinterpret_cast<uint32_t*>(&sK[j][tid * 2]) = *reinterpret_cast<const uint32_t*>(k_cache + o);
            *reinterpret_cast<uint32_t*>(&sV[j][tid * 2]) = *reinterpret_cast<const uint32_t*>(v_cache + o);
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane * 2;
            float qa = q0[r], qb = q1[r];
            float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&sK[0][idx]));
            float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&sK[1][idx]));
            float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&sK[2][idx]));
            float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&sK[3][idx]));
            s0 += qa * k0.x + qb * k0.y;
            s1 += qa * k1.x + qb * k1.y;
            s2 += qa * k2.x + qb * k2.y;
            s3 += qa * k3.x + qb * k3.y;
        }
        s0 = sg_sum(s0); s1 = sg_sum(s1); s2 = sg_sum(s2); s3 = sg_sum(s3);
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane * 2;
            float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&sV[0][idx]));
            float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&sV[1][idx]));
            float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&sV[2][idx]));
            float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&sV[3][idx]));
            acc0[r] = acc0[r] * alpha + p0 * v0.x + p1 * v1.x + p2 * v2.x + p3 * v3.x;
            acc1[r] = acc1[r] * alpha + p0 * v0.y + p1 * v1.y + p2 * v2.y + p3 * v3.y;
        }
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
        __syncthreads();
    };
    auto attend_one = [&](int cell) {
        size_t o = (size_t(cell) * 2 + hk) * 256 + tid * 2;
        *reinterpret_cast<uint32_t*>(&sK[0][tid * 2]) = *reinterpret_cast<const uint32_t*>(k_cache + o);
        *reinterpret_cast<uint32_t*>(&sV[0][tid * 2]) = *reinterpret_cast<const uint32_t*>(v_cache + o);
        __syncthreads();
        float s0 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&sK[0][r * 32 + lane * 2]));
            s0 += q0[r] * k0.x + q1[r] * k0.y;
        }
        s0 = sg_sum(s0);
        float m_new = fmaxf(m_i, s0);
        float alpha = expf(m_i - m_new), p0 = expf(s0 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&sV[0][r * 32 + lane * 2]));
            acc0[r] = acc0[r] * alpha + p0 * v0.x;
            acc1[r] = acc1[r] * alpha + p0 * v0.y;
        }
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
            int idx = r * 32 + lane * 2;
            float2 gf = *reinterpret_cast<const float2*>(gp + idx);
            float v0 = (acc0[r] * inv_l) / (1.0f + expf(-gf.x));
            float v1 = (acc1[r] * inv_l) / (1.0f + expf(-gf.y));
            *reinterpret_cast<float2*>(op + idx) = make_float2(v0, v1);
            if (out_q8) store_q8_1_pair_s16(sg, out_q8[size_t(t) * q_nb + h * 8 + r], v0, v1, lane);
        }
    }

    });
}

// Flash-Decoding Split-KV GQA QSA Attention (Native Xe3 SIMD16: block=128!)
template<int NS>
inline void k_qsa_sparse_gqa8_split(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  q_in,
    const __half*  k_cache, const __half*  v_cache,
    const int32_t*  top_pools,
    float*  part_o, float*  part_ml,
    const int32_t*  d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1, g_blks = (gqa + 7) >> 3;
    int hk = blockIdx.x / g_blks, sub_g = blockIdx.x % g_blks, sp = blockIdx.y, t = blockIdx.z;
    int tid = threadIdx.x, wave = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
    int h_loc = sub_g * 8 + wave;
    bool active = (h_loc < gqa);
    int h = hk * gqa + (active ? h_loc : 0);
    int q_dim = n_qh * 256;
    int pos = pos0 + t;

    float q0[8], q1[8], acc0[8], acc1[8];
    const float* qp = q_in + size_t(t) * q_dim + h * 256;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float2 qf = *reinterpret_cast<const float2*>(qp + r * 32 + lane * 2);
        q0[r] = qf.x * 0.0625f; q1[r] = qf.y * 0.0625f;
        acc0[r] = 0.0f; acc1[r] = 0.0f;
    }
    float m_i = -1e30f, l_i = 0.0f;

    auto& sK = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[4][256]>(_it.get_group());
    auto& sV = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[4][256]>(_it.get_group());

    auto sg_sum = [&](float v) {
        v += sycl::permute_group_by_xor(sg, v, 8);
        v += sycl::permute_group_by_xor(sg, v, 4);
        v += sycl::permute_group_by_xor(sg, v, 2);
        v += sycl::permute_group_by_xor(sg, v, 1);
        return v;
    };

    auto attend_pool4 = [&](int c0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t o = (size_t(c0 + j) * 2 + hk) * 256 + tid * 2;
            *reinterpret_cast<uint32_t*>(&sK[j][tid * 2]) = *reinterpret_cast<const uint32_t*>(k_cache + o);
            *reinterpret_cast<uint32_t*>(&sV[j][tid * 2]) = *reinterpret_cast<const uint32_t*>(v_cache + o);
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane * 2;
            float qa = q0[r], qb = q1[r];
            float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&sK[0][idx]));
            float2 k1 = __half22float2(*reinterpret_cast<const __half2*>(&sK[1][idx]));
            float2 k2 = __half22float2(*reinterpret_cast<const __half2*>(&sK[2][idx]));
            float2 k3 = __half22float2(*reinterpret_cast<const __half2*>(&sK[3][idx]));
            s0 += qa * k0.x + qb * k0.y;
            s1 += qa * k1.x + qb * k1.y;
            s2 += qa * k2.x + qb * k2.y;
            s3 += qa * k3.x + qb * k3.y;
        }
        s0 = sg_sum(s0); s1 = sg_sum(s1); s2 = sg_sum(s2); s3 = sg_sum(s3);
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane * 2;
            float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&sV[0][idx]));
            float2 v1 = __half22float2(*reinterpret_cast<const __half2*>(&sV[1][idx]));
            float2 v2 = __half22float2(*reinterpret_cast<const __half2*>(&sV[2][idx]));
            float2 v3 = __half22float2(*reinterpret_cast<const __half2*>(&sV[3][idx]));
            acc0[r] = acc0[r] * alpha + p0 * v0.x + p1 * v1.x + p2 * v2.x + p3 * v3.x;
            acc1[r] = acc1[r] * alpha + p0 * v0.y + p1 * v1.y + p2 * v2.y + p3 * v3.y;
        }
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
        __syncthreads();
    };
    auto attend_one = [&](int cell) {
        size_t o = (size_t(cell) * 2 + hk) * 256 + tid * 2;
        *reinterpret_cast<uint32_t*>(&sK[0][tid * 2]) = *reinterpret_cast<const uint32_t*>(k_cache + o);
        *reinterpret_cast<uint32_t*>(&sV[0][tid * 2]) = *reinterpret_cast<const uint32_t*>(v_cache + o);
        __syncthreads();
        float s0 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float2 k0 = __half22float2(*reinterpret_cast<const __half2*>(&sK[0][r * 32 + lane * 2]));
            s0 += q0[r] * k0.x + q1[r] * k0.y;
        }
        s0 = sg_sum(s0);
        float m_new = fmaxf(m_i, s0);
        float alpha = expf(m_i - m_new), p0 = expf(s0 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float2 v0 = __half22float2(*reinterpret_cast<const __half2*>(&sV[0][r * 32 + lane * 2]));
            acc0[r] = acc0[r] * alpha + p0 * v0.x;
            acc1[r] = acc1[r] * alpha + p0 * v0.y;
        }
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
            for (int r = 0; r < 8; ++r) *reinterpret_cast<float2*>(po + r * 32 + lane * 2) = make_float2(acc0[r], acc1[r]);
        }
    }

    });
}

// Q8_0 KV Cache variant of GQA Sparse Attention (Native Xe3 SIMD16: block=128!)
inline void k_qsa_sparse_gqa8_q8(sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* q_in, const float* gate_in,
    const int8_t* k_q8, const __half* k_sc,
    const int8_t* v_q8, const __half* v_sc,
    const int32_t* top_pools, float* out_buf,
    block_q8_1_act* out_q8,
    const int32_t* d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1, g_blks = (gqa + 7) >> 3;
    int hk = blockIdx.x / g_blks, sub_g = blockIdx.x % g_blks, t = blockIdx.y;
    int tid = threadIdx.x, wave = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
    int h_loc = sub_g * 8 + wave;
    bool active = (h_loc < gqa);
    int h = hk * gqa + (active ? h_loc : 0);
    int q_dim = n_qh * 256, q_nb = n_qh * 8;
    int pos = pos0 + t;

    float q0[8], q1[8], acc0[8], acc1[8];
    const float* qp = q_in + size_t(t) * q_dim + h * 256;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float2 qf = *reinterpret_cast<const float2*>(qp + r * 32 + lane * 2);
        q0[r] = qf.x * 0.0625f; q1[r] = qf.y * 0.0625f;
        acc0[r] = 0.0f; acc1[r] = 0.0f;
    }
    float m_i = -1e30f, l_i = 0.0f;

    auto& sK = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][256]>(_it.get_group());
    auto& sV = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][256]>(_it.get_group());
    int sc_g = wave; // tid*2 lies strictly inside 32-elem block wave (0..7)!

    auto sg_sum = [&](float v) {
        v += sycl::permute_group_by_xor(sg, v, 8);
        v += sycl::permute_group_by_xor(sg, v, 4);
        v += sycl::permute_group_by_xor(sg, v, 2);
        v += sycl::permute_group_by_xor(sg, v, 1);
        return v;
    };

    auto attend_pool4 = [&](int c0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t hidx = size_t(c0 + j) * 2 + hk;
            float kd = __half2float(k_sc[hidx * 8 + sc_g]);
            float vd = __half2float(v_sc[hidx * 8 + sc_g]);
            uint16_t kp = *reinterpret_cast<const uint16_t*>(k_q8 + hidx * 256 + tid * 2);
            uint16_t vp = *reinterpret_cast<const uint16_t*>(v_q8 + hidx * 256 + tid * 2);
            *reinterpret_cast<float2*>(&sK[j][tid * 2]) = make_float2(float(int8_t(kp & 0xFFu)) * kd, float(int8_t(kp >> 8)) * kd);
            *reinterpret_cast<float2*>(&sV[j][tid * 2]) = make_float2(float(int8_t(vp & 0xFFu)) * vd, float(int8_t(vp >> 8)) * vd);
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane * 2;
            float qa = q0[r], qb = q1[r];
            float2 k0 = *reinterpret_cast<const float2*>(&sK[0][idx]);
            float2 k1 = *reinterpret_cast<const float2*>(&sK[1][idx]);
            float2 k2 = *reinterpret_cast<const float2*>(&sK[2][idx]);
            float2 k3 = *reinterpret_cast<const float2*>(&sK[3][idx]);
            s0 += qa * k0.x + qb * k0.y;
            s1 += qa * k1.x + qb * k1.y;
            s2 += qa * k2.x + qb * k2.y;
            s3 += qa * k3.x + qb * k3.y;
        }
        s0 = sg_sum(s0); s1 = sg_sum(s1); s2 = sg_sum(s2); s3 = sg_sum(s3);
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane * 2;
            float2 v0 = *reinterpret_cast<const float2*>(&sV[0][idx]);
            float2 v1 = *reinterpret_cast<const float2*>(&sV[1][idx]);
            float2 v2 = *reinterpret_cast<const float2*>(&sV[2][idx]);
            float2 v3 = *reinterpret_cast<const float2*>(&sV[3][idx]);
            acc0[r] = acc0[r] * alpha + p0 * v0.x + p1 * v1.x + p2 * v2.x + p3 * v3.x;
            acc1[r] = acc1[r] * alpha + p0 * v0.y + p1 * v1.y + p2 * v2.y + p3 * v3.y;
        }
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
        __syncthreads();
    };
    auto attend_one = [&](int cell) {
        size_t hidx = size_t(cell) * 2 + hk;
        float kd = __half2float(k_sc[hidx * 8 + sc_g]);
        float vd = __half2float(v_sc[hidx * 8 + sc_g]);
        uint16_t kp = *reinterpret_cast<const uint16_t*>(k_q8 + hidx * 256 + tid * 2);
        uint16_t vp = *reinterpret_cast<const uint16_t*>(v_q8 + hidx * 256 + tid * 2);
        *reinterpret_cast<float2*>(&sK[0][tid * 2]) = make_float2(float(int8_t(kp & 0xFFu)) * kd, float(int8_t(kp >> 8)) * kd);
        *reinterpret_cast<float2*>(&sV[0][tid * 2]) = make_float2(float(int8_t(vp & 0xFFu)) * vd, float(int8_t(vp >> 8)) * vd);
        __syncthreads();
        float s0 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float2 k0 = *reinterpret_cast<const float2*>(&sK[0][r * 32 + lane * 2]);
            s0 += q0[r] * k0.x + q1[r] * k0.y;
        }
        s0 = sg_sum(s0);
        float m_new = fmaxf(m_i, s0);
        float alpha = expf(m_i - m_new), p0 = expf(s0 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float2 v0 = *reinterpret_cast<const float2*>(&sV[0][r * 32 + lane * 2]);
            acc0[r] = acc0[r] * alpha + p0 * v0.x;
            acc1[r] = acc1[r] * alpha + p0 * v0.y;
        }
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
            int idx = r * 32 + lane * 2;
            float2 gf = *reinterpret_cast<const float2*>(gp + idx);
            float v0 = (acc0[r] * inv_l) / (1.0f + expf(-gf.x));
            float v1 = (acc1[r] * inv_l) / (1.0f + expf(-gf.y));
            *reinterpret_cast<float2*>(op + idx) = make_float2(v0, v1);
            if (out_q8) store_q8_1_pair_s16(sg, out_q8[size_t(t) * q_nb + h * 8 + r], v0, v1, lane);
        }
    }

    });
}

template<int NS>
inline void k_qsa_sparse_gqa8_split_q8(sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* q_in,
    const int8_t* k_q8, const __half* k_sc,
    const int8_t* v_q8, const __half* v_sc,
    const int32_t* top_pools,
    float* part_o, float* part_ml,
    const int32_t* d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1, g_blks = (gqa + 7) >> 3;
    int hk = blockIdx.x / g_blks, sub_g = blockIdx.x % g_blks, sp = blockIdx.y, t = blockIdx.z;
    int tid = threadIdx.x, wave = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
    int h_loc = sub_g * 8 + wave;
    bool active = (h_loc < gqa);
    int h = hk * gqa + (active ? h_loc : 0);
    int q_dim = n_qh * 256;
    int pos = pos0 + t;

    float q0[8], q1[8], acc0[8], acc1[8];
    const float* qp = q_in + size_t(t) * q_dim + h * 256;
    #pragma unroll
    for (int r = 0; r < 8; ++r) {
        float2 qf = *reinterpret_cast<const float2*>(qp + r * 32 + lane * 2);
        q0[r] = qf.x * 0.0625f; q1[r] = qf.y * 0.0625f;
        acc0[r] = 0.0f; acc1[r] = 0.0f;
    }
    float m_i = -1e30f, l_i = 0.0f;

    auto& sK = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][256]>(_it.get_group());
    auto& sV = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][256]>(_it.get_group());
    int sc_g = wave;

    auto sg_sum = [&](float v) {
        v += sycl::permute_group_by_xor(sg, v, 8);
        v += sycl::permute_group_by_xor(sg, v, 4);
        v += sycl::permute_group_by_xor(sg, v, 2);
        v += sycl::permute_group_by_xor(sg, v, 1);
        return v;
    };

    auto attend_pool4 = [&](int c0) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            size_t hidx = size_t(c0 + j) * 2 + hk;
            float kd = __half2float(k_sc[hidx * 8 + sc_g]);
            float vd = __half2float(v_sc[hidx * 8 + sc_g]);
            uint16_t kp = *reinterpret_cast<const uint16_t*>(k_q8 + hidx * 256 + tid * 2);
            uint16_t vp = *reinterpret_cast<const uint16_t*>(v_q8 + hidx * 256 + tid * 2);
            *reinterpret_cast<float2*>(&sK[j][tid * 2]) = make_float2(float(int8_t(kp & 0xFFu)) * kd, float(int8_t(kp >> 8)) * kd);
            *reinterpret_cast<float2*>(&sV[j][tid * 2]) = make_float2(float(int8_t(vp & 0xFFu)) * vd, float(int8_t(vp >> 8)) * vd);
        }
        __syncthreads();
        float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane * 2;
            float qa = q0[r], qb = q1[r];
            float2 k0 = *reinterpret_cast<const float2*>(&sK[0][idx]);
            float2 k1 = *reinterpret_cast<const float2*>(&sK[1][idx]);
            float2 k2 = *reinterpret_cast<const float2*>(&sK[2][idx]);
            float2 k3 = *reinterpret_cast<const float2*>(&sK[3][idx]);
            s0 += qa * k0.x + qb * k0.y;
            s1 += qa * k1.x + qb * k1.y;
            s2 += qa * k2.x + qb * k2.y;
            s3 += qa * k3.x + qb * k3.y;
        }
        s0 = sg_sum(s0); s1 = sg_sum(s1); s2 = sg_sum(s2); s3 = sg_sum(s3);
        float m_new = fmaxf(m_i, fmaxf(fmaxf(s0, s1), fmaxf(s2, s3)));
        float alpha = expf(m_i - m_new);
        float p0 = expf(s0 - m_new), p1 = expf(s1 - m_new), p2 = expf(s2 - m_new), p3 = expf(s3 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            int idx = r * 32 + lane * 2;
            float2 v0 = *reinterpret_cast<const float2*>(&sV[0][idx]);
            float2 v1 = *reinterpret_cast<const float2*>(&sV[1][idx]);
            float2 v2 = *reinterpret_cast<const float2*>(&sV[2][idx]);
            float2 v3 = *reinterpret_cast<const float2*>(&sV[3][idx]);
            acc0[r] = acc0[r] * alpha + p0 * v0.x + p1 * v1.x + p2 * v2.x + p3 * v3.x;
            acc1[r] = acc1[r] * alpha + p0 * v0.y + p1 * v1.y + p2 * v2.y + p3 * v3.y;
        }
        l_i = l_i * alpha + p0 + p1 + p2 + p3;
        m_i = m_new;
        __syncthreads();
    };
    auto attend_one = [&](int cell) {
        size_t hidx = size_t(cell) * 2 + hk;
        float kd = __half2float(k_sc[hidx * 8 + sc_g]);
        float vd = __half2float(v_sc[hidx * 8 + sc_g]);
        uint16_t kp = *reinterpret_cast<const uint16_t*>(k_q8 + hidx * 256 + tid * 2);
        uint16_t vp = *reinterpret_cast<const uint16_t*>(v_q8 + hidx * 256 + tid * 2);
        *reinterpret_cast<float2*>(&sK[0][tid * 2]) = make_float2(float(int8_t(kp & 0xFFu)) * kd, float(int8_t(kp >> 8)) * kd);
        *reinterpret_cast<float2*>(&sV[0][tid * 2]) = make_float2(float(int8_t(vp & 0xFFu)) * vd, float(int8_t(vp >> 8)) * vd);
        __syncthreads();
        float s0 = 0.0f;
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float2 k0 = *reinterpret_cast<const float2*>(&sK[0][r * 32 + lane * 2]);
            s0 += q0[r] * k0.x + q1[r] * k0.y;
        }
        s0 = sg_sum(s0);
        float m_new = fmaxf(m_i, s0);
        float alpha = expf(m_i - m_new), p0 = expf(s0 - m_new);
        #pragma unroll
        for (int r = 0; r < 8; ++r) {
            float2 v0 = *reinterpret_cast<const float2*>(&sV[0][r * 32 + lane * 2]);
            acc0[r] = acc0[r] * alpha + p0 * v0.x;
            acc1[r] = acc1[r] * alpha + p0 * v0.y;
        }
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
            for (int r = 0; r < 8; ++r) *reinterpret_cast<float2*>(po + r * 32 + lane * 2) = make_float2(acc0[r], acc1[r]);
        }
    }

    });
}

template<int NS>
inline void k_qsa_gqa8_reduce(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  part_o, const float*  part_ml,
    const float*  gate_in, float*  out_buf,
    block_q8_1_act*  out_q8, int n_qh = 16) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    auto sg = _it.get_sub_group();
    int h = blockIdx.x, t = blockIdx.y;
    int tid = threadIdx.x, wave = int(sg.get_group_linear_id()), lane = int(sg.get_local_linear_id());
    int q_dim = n_qh * 256, q_nb = n_qh * 8;
    size_t base = (size_t(t) * n_qh + h) * NS;
    float m_arr[NS], l_arr[NS];
    float m_max = -1e30f;
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        m_arr[s] = part_ml[(base + s) * 2 + 0];
        l_arr[s] = part_ml[(base + s) * 2 + 1];
        if (l_arr[s] > 0.0f) m_max = fmaxf(m_max, m_arr[s]);
    }
    float acc0 = 0.0f, acc1 = 0.0f, l_tot = 0.0f;
    #pragma unroll
    for (int s = 0; s < NS; ++s) {
        if (l_arr[s] > 0.0f) {
            float w = expf(m_arr[s] - m_max);
            l_tot += w * l_arr[s];
            float2 pf = *reinterpret_cast<const float2*>(part_o + (base + s) * 256 + tid * 2);
            acc0 += w * pf.x;
            acc1 += w * pf.y;
        }
    }
    float inv_l = 1.0f / l_tot;
    size_t o_idx = size_t(t) * q_dim + h * 256 + tid * 2;
    float2 gf = *reinterpret_cast<const float2*>(gate_in + o_idx);
    float v0 = (acc0 * inv_l) / (1.0f + expf(-gf.x));
    float v1 = (acc1 * inv_l) / (1.0f + expf(-gf.y));
    *reinterpret_cast<float2*>(out_buf + o_idx) = make_float2(v0, v1);
    if (out_q8) store_q8_1_pair_s16(sg, out_q8[size_t(t) * q_nb + h * 8 + wave], v0, v1, lane);

    });
}

inline void k_qsa_attn_and_gate(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  q_in, const float*  gate_in,
    const __half*  k_cache, const __half*  v_cache,
    const int32_t*  top_pools, float*  out_buf,
    block_q8_1_act*  out_q8,
    const int32_t*  d_pos0, int pos0_imm, bool use_sparse, int n_qh = 16) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int pos0 = d_pos0 ? *d_pos0 : pos0_imm;
    int gqa = n_qh >> 1, q_dim = n_qh * 256, q_nb = n_qh * 8;
    int h = blockIdx.x, hk = h / gqa, t = blockIdx.y, d = threadIdx.x, pos = pos0 + t;
    float q_d = q_in[size_t(t) * q_dim + h * 256 + d] * 0.0625f;
    auto& rbuf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][8]>(_it.get_group());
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
        store_q8_1_lane(out_q8[size_t(t) * q_nb + h * 8 + wave], val, lane);
    }

    });
}

// ============================================================================
// MoE Router + Decode (fast coalesced Q4_K/Q5_K + sudot4 Q8_0!) + Prefill hipBLASLt
// ============================================================================
// Zero-barrier single-subgroup SIMD16 Top-K Softmax Router (16 lanes x (N_EXP/16) experts/lane, 0 barriers, 0 SLM!)
template<typename XT = float, int N_EXP = 256, int TOP_K = 8>
inline void k_moe_top8_softmax(sycl::queue& _q, dim3 _grid, dim3 _block,
    const float*  logits, const XT*  X,
    const float*  W_sh_gate, int32_t*  top_idx,
    float*  top_w, float*  sh_gate_out, int D = 2048) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        auto sg = _it.get_sub_group();
        const int t    = int(_it.get_group(2));
        const int lane = int(sg.get_local_linear_id()); // 0..15
        constexpr int PER_LANE = N_EXP / 16;
        const float* lrow = logits + size_t(t) * N_EXP;

        float lv[PER_LANE];
        float lmax = -1e30f;
        #pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            lv[i] = lrow[i * 16 + lane];
            lmax = fmaxf(lmax, lv[i]);
        }
        lmax = fmaxf(lmax, sycl::permute_group_by_xor(sg, lmax, 8u));
        lmax = fmaxf(lmax, sycl::permute_group_by_xor(sg, lmax, 4u));
        lmax = fmaxf(lmax, sycl::permute_group_by_xor(sg, lmax, 2u));
        lmax = fmaxf(lmax, sycl::permute_group_by_xor(sg, lmax, 1u));

        float p[PER_LANE];
        float lsum = 0.0f;
        #pragma unroll
        for (int i = 0; i < PER_LANE; ++i) {
            p[i] = expf(lv[i] - lmax);
            lsum += p[i];
        }
        lsum += sycl::permute_group_by_xor(sg, lsum, 8u);
        lsum += sycl::permute_group_by_xor(sg, lsum, 4u);
        lsum += sycl::permute_group_by_xor(sg, lsum, 2u);
        lsum += sycl::permute_group_by_xor(sg, lsum, 1u);
        const float inv_sum = 1.0f / lsum;
        #pragma unroll
        for (int i = 0; i < PER_LANE; ++i) p[i] *= inv_sum;

        // Shared expert sigmoid gate dot product in parallel (16 lanes x float4 = D)
        const int n4 = D >> 2;
        const float4* wg4 = reinterpret_cast<const float4*>(W_sh_gate);
        float sdot = 0.0f;
        if constexpr (std::is_same_v<XT, __half>) {
            const uint2* xh = reinterpret_cast<const uint2*>(X + size_t(t) * D);
            #pragma unroll 4
            for (int k = lane; k < n4; k += 16) {
                float4 w = wg4[k];
                uint2 u = xh[k];
                __half2 h01, h23;
                std::memcpy(&h01, &u.x, 4);
                std::memcpy(&h23, &u.y, 4);
                float2 f01 = __half22float2(h01);
                float2 f23 = __half22float2(h23);
                sdot += w.x * f01.x + w.y * f01.y + w.z * f23.x + w.w * f23.y;
            }
        } else {
            const float4* xf = reinterpret_cast<const float4*>(X + size_t(t) * D);
            #pragma unroll 4
            for (int k = lane; k < n4; k += 16) {
                float4 w = wg4[k];
                float4 x = xf[k];
                sdot += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
            }
        }
        sdot += sycl::permute_group_by_xor(sg, sdot, 8u);
        sdot += sycl::permute_group_by_xor(sg, sdot, 4u);
        sdot += sycl::permute_group_by_xor(sg, sdot, 2u);
        sdot += sycl::permute_group_by_xor(sg, sdot, 1u);
        if (lane == 0) sh_gate_out[t] = 1.0f / (1.0f + expf(-sdot));

        // Zero-barrier Top-K selection via TOP_K in-subgroup XOR butterfly argmax passes!
        float topw[TOP_K];
        int   topi[TOP_K];
        #pragma unroll
        for (int r = 0; r < TOP_K; ++r) {
            float bv = p[0]; int bi = lane;
            #pragma unroll
            for (int i = 1; i < PER_LANE; ++i) {
                int e = i * 16 + lane;
                if (p[i] > bv || (p[i] == bv && e < bi)) { bv = p[i]; bi = e; }
            }
            #pragma unroll
            for (unsigned off = 8; off > 0; off >>= 1) {
                float ov = sycl::permute_group_by_xor(sg, bv, off);
                int   oi = sycl::permute_group_by_xor(sg, bi, off);
                if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
            }
            topw[r] = bv;
            topi[r] = bi;
            if ((bi & 15) == lane) {
                int slot = bi >> 4;
                #pragma unroll
                for (int i = 0; i < PER_LANE; ++i) {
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
    });
}

// Quantize ALL (top_k + 1) MoE intermediate slots (0..top_k-1 routed + top_k shared) -> Q8_1 [T, top_k+1, FF/32]
inline void k_quantize_moe_all_q8_1(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  inter_buf, block_q8_1_act*  moe_q8, int FF = 512, int top_k = 8) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
    int b = (blockIdx.x << 2) + wave, slot = blockIdx.y, t = blockIdx.z;
    int nb = FF >> 5, nslots = top_k + 1;
    if (b >= nb) return;
    const float* x = inter_buf + (size_t(t) * nslots + slot) * FF;
    float2 v = reinterpret_cast<const float2*>(x + (b << 5))[lane];
    store_q8_1_pair_s16(sg, moe_q8[(size_t(t) * nslots + slot) * nb + b], v.x, v.y, lane);

    });
}

// Quantize shared-expert intermediate slot top_k for all T tokens (Native SIMD16, Block=64!)
inline void k_quantize_moe_sh_q8_1(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  inter_buf, block_q8_1_act*  sh_q8, int FF = 512, int top_k = 8) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
    auto sg = _it.get_sub_group();

    int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
    int b = (blockIdx.x << 2) + wave, t = blockIdx.y;
    int nb = FF >> 5, nslots = top_k + 1;
    if (b >= nb) return;
    const float* x = inter_buf + (size_t(t) * nslots + top_k) * FF;
    float2 v = reinterpret_cast<const float2*>(x + (b << 5))[lane];
    store_q8_1_pair_s16(sg, sh_q8[size_t(t) * nb + b], v.x, v.y, lane);

    });
}

// Compact GPU Unique-Expert Deduplicator for T=2..6 (1 wave, 0 CPU sync, 100% Graph compatible!)
inline void k_moe_dedup_small_t(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const int32_t*  top_idx,
    int32_t*  uniq_exp, int8_t*  uniq_cnt,
    int8_t*  uniq_toks, int8_t*  uniq_slots,
    int32_t*  n_uniq_out, int T, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

// Multi-token register-reused Shared Expert Gate+Up+SiLU (reads shared expert weights ONCE for all T<=6 tokens!)
template<int MT>
inline void k_moe_shexp_gate_up_silu_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const block_q8_1_act*  Xq,
    const uint8_t*  W_gate_sh, uint32_t t_gsh, size_t rb_gsh,
    const uint8_t*  W_up_sh,   uint32_t t_ush, size_t rb_ush,
    float*  inter_buf, int T, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= FF) return;
    float g[MT], u[MT];
    dot_row_dispatch_mt<MT>(W_gate_sh, t_gsh, rb_gsh, row, X, Xq, D, T, lane, g);
    dot_row_dispatch_mt<MT>(W_up_sh,   t_ush, rb_ush, row, X, Xq, D, T, lane, u);
    if (lane == 0) {
        int nslots = top_k + 1;
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T)
            inter_buf[(size_t(m) * nslots + top_k) * FF + row] = (g[m] / (1.0f + expf(-g[m]))) * u[m];
    }

    });
}

// Fused Gate+Up single-pass dot product for Q4_K / Q5_K / Q8_0 (compile-time unrolled, exact FP32!)
inline void dot_pair_gate_up_1(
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
            int32_t dg8 = HALO_SUDOT4(true, int32_t((qg >> 4) & 0x0F0F0F0Fu), true, xhi, HALO_SUDOT4(true, int32_t(qg & 0x0F0F0F0Fu), true, xlo, 0));
            int32_t du8 = HALO_SUDOT4(true, int32_t((qu >> 4) & 0x0F0F0F0Fu), true, xhi, HALO_SUDOT4(true, int32_t(qu & 0x0F0F0F0Fu), true, xlo, 0));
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
            ag += d_fp16_to_f32(rg[b].d) * dx * float(HALO_SUDOT4(true, wg4, true, x4, 0));
            au += d_fp16_to_f32(ru[b].d) * dx * float(HALO_SUDOT4(true, wu4, true, x4, 0));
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
inline void k_moe_gate_up_silu_t1(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const block_q8_1_act*  Xq,
    const int32_t*  top_idx,
    const uint8_t*  W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t*  W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    const uint8_t*  W_gate_sh,   uint32_t t_gsh,  size_t rb_gsh,
    const uint8_t*  W_up_sh,     uint32_t t_ush,  size_t rb_ush,
    float*  inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

// Fast single-launch T=1 Down+Reduce (exact FP32 Q5_K/Q5_1/Q6_K routed + Q8_1 sudot4 shared!)
inline void k_moe_down_reduce_t1(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  inter_buf, const block_q8_1_act*  inter_sh_q,
    const int32_t*  top_idx, const float*  top_w,
    const float*  sh_gate,
    const uint8_t*  W_down_exps, uint32_t t_down, size_t rb_down, size_t exp_stride_down,
    const uint8_t*  W_down_sh,   uint32_t t_dsh,  size_t rb_dsh,
    float*  out_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

// Count-specialized 2-token and 3-token branch-free Gate+Up helpers (Q4_K & Q5_K -> 100% of 40 layers!)
inline void dot_pair_gate_up_2(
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

inline void dot_pair_gate_up_3(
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

// Count-specialized branch-free Deduplicated Routed Gate+Up+SiLU for T=2..5 (100% of Q4_K + Q5_K layers!)
inline void k_moe_gate_up_dedup_fast(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const block_q8_1_act*  Xq,
    const int32_t*  uniq_exp, const int8_t*  uniq_cnt,
    const int8_t*  uniq_toks, const int8_t*  uniq_slots,
    const uint8_t*  W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t*  W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    float*  inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int u_idx = blockIdx.y;
    int e = uniq_exp[u_idx];
    if (e < 0) return;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= FF) return;

    int cnt = uniq_cnt[u_idx];
    int nslots = top_k + 1, nb_d = D >> 5;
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
                inter_buf[(size_t(t0)*nslots + slots[k])  *FF + row] = (g0 / (1.0f + expf(-g0))) * u0;
                inter_buf[(size_t(t1)*nslots + slots[k+1])*FF + row] = (g1 / (1.0f + expf(-g1))) * u1;
                inter_buf[(size_t(t2)*nslots + slots[k+2])*FF + row] = (g2 / (1.0f + expf(-g2))) * u2;
            }
            k += 3;
        } else if (rem >= 2 && (t_gate == GGML_Q4_K || t_gate == GGML_Q5_K) && t_gate == t_up) {
            int t0 = toks[k], t1 = toks[k+1];
            float g0, u0, g1, u1;
            dot_pair_gate_up_2(Wg, t_gate, rb_gate, Wu, t_up, rb_up, row,
                               X + size_t(t0)*D, X + size_t(t1)*D,
                               D, lane, g0, u0, g1, u1);
            if (lane == 0) {
                inter_buf[(size_t(t0)*nslots + slots[k])  *FF + row] = (g0 / (1.0f + expf(-g0))) * u0;
                inter_buf[(size_t(t1)*nslots + slots[k+1])*FF + row] = (g1 / (1.0f + expf(-g1))) * u1;
            }
            k += 2;
        } else {
            int t0 = toks[k];
            float g0, u0;
            dot_pair_gate_up_1(Wg, t_gate, rb_gate, Wu, t_up, rb_up, row,
                               X + size_t(t0)*D, Xq + size_t(t0)*nb_d, D, lane, g0, u0);
            if (lane == 0) inter_buf[(size_t(t0)*nslots + slots[k])*FF + row] = (g0 / (1.0f + expf(-g0))) * u0;
            k += 1;
        }
    }

    });
}

// Count-specialized 2-token and 3-token Down helpers (Q6_K & Q5_K -> 100% of 40 layers!)
inline void dot_row_down_2(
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

inline void dot_row_down_3(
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

// Fused Count-Specialized Deduplicated Down + Shared Expert Reduce for T=2..5
template<int MT>
inline void k_moe_down_dedup_fast(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  inter_buf, const block_q8_1_act*  sh_q8,
    const int32_t*  uniq_exp, const int8_t*  uniq_cnt,
    const int8_t*  uniq_toks, const int8_t*  uniq_slots, const int32_t*  n_uniq_ptr,
    const float*  top_w, const float*  sh_gate,
    const uint8_t*  W_down_exps, uint32_t t_down, size_t rb_down, size_t exp_stride_down,
    const uint8_t*  W_down_sh,   uint32_t t_dsh,  size_t rb_dsh,
    float*  out_buf, int T, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= D) return;

    int n_u = n_uniq_ptr[0];
    int nslots = top_k + 1, nb_ff = FF >> 5;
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
                               inter_buf + (size_t(t0)*nslots + s0)*FF,
                               inter_buf + (size_t(t1)*nslots + s1)*FF,
                               inter_buf + (size_t(t2)*nslots + s2)*FF,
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
                               inter_buf + (size_t(t0)*nslots + s0)*FF,
                               inter_buf + (size_t(t1)*nslots + s1)*FF,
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
                                       inter_buf + (size_t(t0)*nslots + s0)*FF, nullptr, FF, 1, lane, v);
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
                v_sh[m] += dw * xb.d * float(HALO_SUDOT4(true, w4, true, x4, 0));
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
                                       inter_buf + (size_t(m) * nslots + top_k) * FF,
                                       sh_q8 + size_t(m) * nb_ff, FF, 1, lane, tmp);
                v_sh[m] = tmp[0];
            }
        }
    }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) out_buf[size_t(m) * D + row] = __fmul_rn(sh_gate[m], v_sh[m]) + acc[m];
    }

    });
}

// Fast dedicated Q6_K x Q8_1 sudot4 GEMV for LM head (2 rows/wave + signed-shifted sudot4 -> 2x faster at T=3..6!)
template<int MT>
inline void k_gemv_q6_K_q8_1_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const block_q6_K*  W, const block_q8_1_act*  Xq,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
            a0[m] += slo0 * d1x * float(HALO_SUDOT4(true, vlo0, true, x1_4, 0))
                   + shi0 * d2x * float(HALO_SUDOT4(true, vhi0, true, x2_4, 0));
            a1[m] += slo1 * d1x * float(HALO_SUDOT4(true, vlo1, true, x1_4, 0))
                   + shi1 * d2x * float(HALO_SUDOT4(true, vhi1, true, x2_4, 0));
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

    });
}

// Fast 1-row-per-wave zero-barrier F16 GEMV for MoE router (N=256, K=2048 -> 256 waves, uint4 coalesced!)
template<int MT>
inline void k_gemv_f16_1row_mt(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const __half*  W, const float*  X,
    float*  Y, int K, int N, int T, float scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= N) return;
    float acc[MT];
    dot_row_f16_mt<MT>(W + size_t(row) * K, X, K, T, lane, acc);
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) Y[size_t(m) * N + row] = acc[m] * scale;
    }

    });
}

// ============================================================================
// High-Bandwidth uint32 sudot4 (Q8_1) MoE Decode Kernels (T=1 and Deduplicated T=2..6!)
// Handles Q4_K / Q5_K Gate+Up and Q6_K (signed-shifted!) / Q5_K Down in 1 weight read for cnt=1..6!
// ============================================================================
inline void dot_pair_gu_q4k_q8_1_cnt(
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
            ag[k] += dg1 * d1 * float(HALO_SUDOT4(true, qgl, true, x1_4, 0))
                   + dg2 * d2 * float(HALO_SUDOT4(true, qgh, true, x2_4, 0))
                   + mg1s * s1 + mg2s * s2;
            au[k] += du1 * d1 * float(HALO_SUDOT4(true, qul, true, x1_4, 0))
                   + du2 * d2 * float(HALO_SUDOT4(true, quh, true, x2_4, 0))
                   + mu1s * s1 + mu2s * s2;
        }
    }
    for (int k = 0; k < cnt; ++k) { ag[k] = warp_sum32(ag[k]); au[k] = warp_sum32(au[k]); }
}

inline void dot_pair_gu_q5k_q8_1_cnt(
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
            ag[k] += dg1 * d1 * float(HALO_SUDOT4(true, qgl, true, x1_4, 0))
                   + dg2 * d2 * float(HALO_SUDOT4(true, qgh, true, x2_4, 0))
                   + mg1s * s1 + mg2s * s2;
            au[k] += du1 * d1 * float(HALO_SUDOT4(true, qul, true, x1_4, 0))
                   + du2 * d2 * float(HALO_SUDOT4(true, quh, true, x2_4, 0))
                   + mu1s * s1 + mu2s * s2;
        }
    }
    for (int k = 0; k < cnt; ++k) { ag[k] = warp_sum32(ag[k]); au[k] = warp_sum32(au[k]); }
}

inline void k_moe_gate_up_silu_t1_q8_1(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const block_q8_1_act*  Xq,
    const int32_t*  top_idx,
    const uint8_t*  W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t*  W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    const uint8_t*  W_gate_sh,   uint32_t t_gsh,  size_t rb_gsh,
    const uint8_t*  W_up_sh,     uint32_t t_ush,  size_t rb_ush,
    float*  inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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

    });
}

// ============================================================================
// Ultra-Fast HALO_Q4_1 / HALO_Q4_0 MoE Decode Kernels (uint2 256B qs + 64B dm!)
// ============================================================================
template<int QMODE>
inline void k_moe_gate_up_silu_t1_halo_q4(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const block_q8_1_act*  Xq,
    const int32_t*  top_idx,
    const uint8_t*  W_gate_exps, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t*  W_up_exps,   size_t rb_up,   size_t exp_stride_up,
    const uint8_t*  W_gate_sh,   size_t rb_gsh,
    const uint8_t*  W_up_sh,     size_t rb_ush,
    float*  inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
    int nb_d = D >> 5;
    int sub_blk = lane >> 1, sub_i = (lane & 1) << 3;
    size_t SC_OFF = size_t(nb_d) * 16;
    float ag = 0.0f, au = 0.0f;
    for (int b = sub_blk; b < nb_d; b += 16) {
        const block_q8_1_act& xb = Xq[b];
        int2 xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 8); memcpy(&xhi, xb.qs + 16 + sub_i, 8);
        float dx = xb.d, xs = xb.s;
        int qoff = (b << 4) + sub_i;
        uint2 qg = *reinterpret_cast<const uint2*>(rg + qoff);
        uint2 qu = *reinterpret_cast<const uint2*>(ru + qoff);
        int32_t dg = HALO_SUDOT4(true, int32_t(qg.x & 0x0F0F0F0Fu), true, xlo.x, 0);
        dg = HALO_SUDOT4(true, int32_t((qg.x >> 4) & 0x0F0F0F0Fu), true, xhi.x, dg);
        dg = HALO_SUDOT4(true, int32_t(qg.y & 0x0F0F0F0Fu), true, xlo.y, dg);
        dg = HALO_SUDOT4(true, int32_t((qg.y >> 4) & 0x0F0F0F0Fu), true, xhi.y, dg);
        int32_t du = HALO_SUDOT4(true, int32_t(qu.x & 0x0F0F0F0Fu), true, xlo.x, 0);
        du = HALO_SUDOT4(true, int32_t((qu.x >> 4) & 0x0F0F0F0Fu), true, xhi.x, du);
        du = HALO_SUDOT4(true, int32_t(qu.y & 0x0F0F0F0Fu), true, xlo.y, du);
        du = HALO_SUDOT4(true, int32_t((qu.y >> 4) & 0x0F0F0F0Fu), true, xhi.y, du);
        if constexpr (QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 2) ? (b >> 1) : b;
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
    if (lane == 0) inter_buf[size_t(slot) * FF + row] = (ag / (1.0f + expf(-ag))) * au;

    });
}

// 2-rows-per-wave HALO_Q4 MoE Gate+Up+SiLU for deduplicated T=2..6:
template<int MC, int QMODE>
inline void k_moe_gate_up_dedup_halo_q4(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const block_q8_1_act*  Xq,
    const int32_t*  uniq_exp, const int8_t*  uniq_cnt,
    const int8_t*  uniq_toks, const int8_t*  uniq_slots,
    const uint8_t*  W_gate_exps, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t*  W_up_exps,   size_t rb_up,   size_t exp_stride_up,
    float*  inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int u_idx = blockIdx.y;
    int e = uniq_exp[u_idx];
    if (e < 0) return;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= FF) return;
    int cnt = uniq_cnt[u_idx];
    int nb_d = D >> 5, nslots = top_k + 1;
    const int8_t* toks  = uniq_toks  + u_idx * 8;
    const int8_t* slots = uniq_slots + u_idx * 8;

    const uint8_t* rg0 = W_gate_exps + size_t(e) * exp_stride_gate + size_t(row0) * rb_gate;
    const uint8_t* rg1 = rg0 + rb_gate;
    const uint8_t* ru0 = W_up_exps   + size_t(e) * exp_stride_up   + size_t(row0) * rb_up;
    const uint8_t* ru1 = ru0 + rb_up;
    int sub_blk = lane >> 1, sub_i = (lane & 1) << 3;
    size_t SC_OFF = size_t(nb_d) * 16;

    auto dot16_u = [](int32_t qlx, int32_t qhx, int32_t qly, int32_t qhy, int2 xlo, int2 xhi) -> int32_t {
        int32_t d = HALO_SUDOT4(true, qlx, true, xlo.x, 0);
        d = HALO_SUDOT4(true, qhx, true, xhi.x, d);
        d = HALO_SUDOT4(true, qly, true, xlo.y, d);
        d = HALO_SUDOT4(true, qhy, true, xhi.y, d);
        return d;
    };

    if (cnt == 1) {
        int t0 = toks[0], sl0 = slots[0];
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int b = sub_blk; b < nb_d; b += 16) {
            const block_q8_1_act& xb = Xq[size_t(t0) * nb_d + b];
            int2 xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 8); memcpy(&xhi, xb.qs + 16 + sub_i, 8);
            float dx = xb.d, xs = xb.s;
            int qoff = (b << 4) + sub_i;
            uint2 qg0 = *reinterpret_cast<const uint2*>(rg0 + qoff);
            uint2 qu0 = *reinterpret_cast<const uint2*>(ru0 + qoff);
            uint2 qg1 = *reinterpret_cast<const uint2*>(rg1 + qoff);
            uint2 qu1 = *reinterpret_cast<const uint2*>(ru1 + qoff);
            int32_t pg0 = dot16_u(int32_t(qg0.x & 0x0F0F0F0Fu), int32_t((qg0.x >> 4) & 0x0F0F0F0Fu),
                                  int32_t(qg0.y & 0x0F0F0F0Fu), int32_t((qg0.y >> 4) & 0x0F0F0F0Fu), xlo, xhi);
            int32_t pu0 = dot16_u(int32_t(qu0.x & 0x0F0F0F0Fu), int32_t((qu0.x >> 4) & 0x0F0F0F0Fu),
                                  int32_t(qu0.y & 0x0F0F0F0Fu), int32_t((qu0.y >> 4) & 0x0F0F0F0Fu), xlo, xhi);
            int32_t pg1 = dot16_u(int32_t(qg1.x & 0x0F0F0F0Fu), int32_t((qg1.x >> 4) & 0x0F0F0F0Fu),
                                  int32_t(qg1.y & 0x0F0F0F0Fu), int32_t((qg1.y >> 4) & 0x0F0F0F0Fu), xlo, xhi);
            int32_t pu1 = dot16_u(int32_t(qu1.x & 0x0F0F0F0Fu), int32_t((qu1.x >> 4) & 0x0F0F0F0Fu),
                                  int32_t(qu1.y & 0x0F0F0F0Fu), int32_t((qu1.y >> 4) & 0x0F0F0F0Fu), xlo, xhi);
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
                float2 sg0 = __half22float2(reinterpret_cast<const __half2*>(rg0 + SC_OFF)[sb]);
                float2 su0 = __half22float2(reinterpret_cast<const __half2*>(ru0 + SC_OFF)[sb]);
                float2 sg1 = __half22float2(reinterpret_cast<const __half2*>(rg1 + SC_OFF)[sb]);
                float2 su1 = __half22float2(reinterpret_cast<const __half2*>(ru1 + SC_OFF)[sb]);
                ag0 += sg0.x * dx * float(pg0) + 0.5f * sg0.y * xs;
                au0 += su0.x * dx * float(pu0) + 0.5f * su0.y * xs;
                ag1 += sg1.x * dx * float(pg1) + 0.5f * sg1.y * xs;
                au1 += su1.x * dx * float(pu1) + 0.5f * su1.y * xs;
            } else {
                int sb = (QMODE == 3) ? (b >> 1) : b;
                float sg0 = __half2float(reinterpret_cast<const __half*>(rg0 + SC_OFF)[sb]);
                float su0 = __half2float(reinterpret_cast<const __half*>(ru0 + SC_OFF)[sb]);
                float sg1 = __half2float(reinterpret_cast<const __half*>(rg1 + SC_OFF)[sb]);
                float su1 = __half2float(reinterpret_cast<const __half*>(ru1 + SC_OFF)[sb]);
                ag0 += sg0 * (dx * float(pg0) - 4.0f * xs);
                au0 += su0 * (dx * float(pu0) - 4.0f * xs);
                ag1 += sg1 * (dx * float(pg1) - 4.0f * xs);
                au1 += su1 * (dx * float(pu1) - 4.0f * xs);
            }
        }
        ag0 = warp_sum32(ag0); au0 = warp_sum32(au0);
        ag1 = warp_sum32(ag1); au1 = warp_sum32(au1);
        if (lane == 0) {
            size_t base = (size_t(t0) * nslots + sl0) * FF;
            inter_buf[base + row0] = (ag0 / (1.0f + expf(-ag0))) * au0;
            inter_buf[base + row1] = (ag1 / (1.0f + expf(-ag1))) * au1;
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

    for (int b = sub_blk; b < nb_d; b += 16) {
        int qoff = (b << 4) + sub_i;
        uint2 qg0 = *reinterpret_cast<const uint2*>(rg0 + qoff);
        uint2 qu0 = *reinterpret_cast<const uint2*>(ru0 + qoff);
        uint2 qg1 = *reinterpret_cast<const uint2*>(rg1 + qoff);
        uint2 qu1 = *reinterpret_cast<const uint2*>(ru1 + qoff);
        int32_t g0lx = int32_t(qg0.x & 0x0F0F0F0Fu), g0hx = int32_t((qg0.x >> 4) & 0x0F0F0F0Fu);
        int32_t g0ly = int32_t(qg0.y & 0x0F0F0F0Fu), g0hy = int32_t((qg0.y >> 4) & 0x0F0F0F0Fu);
        int32_t u0lx = int32_t(qu0.x & 0x0F0F0F0Fu), u0hx = int32_t((qu0.x >> 4) & 0x0F0F0F0Fu);
        int32_t u0ly = int32_t(qu0.y & 0x0F0F0F0Fu), u0hy = int32_t((qu0.y >> 4) & 0x0F0F0F0Fu);
        int32_t g1lx = int32_t(qg1.x & 0x0F0F0F0Fu), g1hx = int32_t((qg1.x >> 4) & 0x0F0F0F0Fu);
        int32_t g1ly = int32_t(qg1.y & 0x0F0F0F0Fu), g1hy = int32_t((qg1.y >> 4) & 0x0F0F0F0Fu);
        int32_t u1lx = int32_t(qu1.x & 0x0F0F0F0Fu), u1hx = int32_t((qu1.x >> 4) & 0x0F0F0F0Fu);
        int32_t u1ly = int32_t(qu1.y & 0x0F0F0F0Fu), u1hy = int32_t((qu1.y >> 4) & 0x0F0F0F0Fu);
        float dg0, mg0, du0, mu0, dg1, mg1, du1, mu1;
        if constexpr (QMODE == 2 || QMODE == 1) {
            int sb = (QMODE == 2) ? (b >> 1) : b;
            float2 sg0 = __half22float2(reinterpret_cast<const __half2*>(rg0 + SC_OFF)[sb]);
            float2 su0 = __half22float2(reinterpret_cast<const __half2*>(ru0 + SC_OFF)[sb]);
            float2 sg1 = __half22float2(reinterpret_cast<const __half2*>(rg1 + SC_OFF)[sb]);
            float2 su1 = __half22float2(reinterpret_cast<const __half2*>(ru1 + SC_OFF)[sb]);
            dg0 = sg0.x; mg0 = 0.5f * sg0.y; du0 = su0.x; mu0 = 0.5f * su0.y;
            dg1 = sg1.x; mg1 = 0.5f * sg1.y; du1 = su1.x; mu1 = 0.5f * su1.y;
        } else {
            int sb = (QMODE == 3) ? (b >> 1) : b;
            dg0 = __half2float(reinterpret_cast<const __half*>(rg0 + SC_OFF)[sb]); mg0 = -4.0f * dg0;
            du0 = __half2float(reinterpret_cast<const __half*>(ru0 + SC_OFF)[sb]); mu0 = -4.0f * du0;
            dg1 = __half2float(reinterpret_cast<const __half*>(rg1 + SC_OFF)[sb]); mg1 = -4.0f * dg1;
            du1 = __half2float(reinterpret_cast<const __half*>(ru1 + SC_OFF)[sb]); mu1 = -4.0f * du1;
        }
        #pragma unroll
        for (int k = 0; k < MC; ++k) if (k < cnt) {
            const block_q8_1_act& xb = Xq[size_t(t_arr[k]) * nb_d + b];
            int2 xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 8); memcpy(&xhi, xb.qs + 16 + sub_i, 8);
            float dx = xb.d, xs = xb.s;
            ag0[k] += dg0 * dx * float(dot16_u(g0lx, g0hx, g0ly, g0hy, xlo, xhi)) + mg0 * xs;
            au0[k] += du0 * dx * float(dot16_u(u0lx, u0hx, u0ly, u0hy, xlo, xhi)) + mu0 * xs;
            ag1[k] += dg1 * dx * float(dot16_u(g1lx, g1hx, g1ly, g1hy, xlo, xhi)) + mg1 * xs;
            au1[k] += du1 * dx * float(dot16_u(u1lx, u1hx, u1ly, u1hy, xlo, xhi)) + mu1 * xs;
        }
    }
    #pragma unroll
    for (int k = 0; k < MC; ++k) if (k < cnt) {
        float g0 = warp_sum32(ag0[k]), u0 = warp_sum32(au0[k]);
        float g1 = warp_sum32(ag1[k]), u1 = warp_sum32(au1[k]);
        if (lane == 0) {
            size_t base = (size_t(t_arr[k]) * nslots + s_arr[k]) * FF;
            inter_buf[base + row0] = (g0 / (1.0f + expf(-g0))) * u0;
            inter_buf[base + row1] = (g1 / (1.0f + expf(-g1))) * u1;
        }
    }

    });
}

// 2-rows-per-wave HALO_Q4 MoE Down + Reduce (K=FF -> nb=FF/32: 1 shot for FF=512, 2 iters for FF=640!)
template<int MT, int QMODE>
inline void k_moe_down_dedup_halo_q4(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const block_q8_1_act*  moe_q8,
    const int32_t*  uniq_exp, const int8_t*  uniq_cnt,
    const int8_t*  uniq_toks, const int8_t*  uniq_slots,
    const int32_t*  n_uniq_ptr,
    const float*  top_w, const float*  sh_gate,
    const uint8_t*  W_down_exps, size_t rb_down, size_t exp_stride_down,
    const uint8_t*  W_down_sh,   uint32_t t_dsh, size_t rb_dsh,
    float*  out_buf, int T, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= D) return;
    int n_uniq = n_uniq_ptr[0];
    int nb_ff = FF >> 5, nslots = top_k + 1;
    int b0 = lane >> 1, sub_i = (lane & 1) << 3;
    size_t SC_OFF = size_t(nb_ff) * 16;

    auto dot16_u = [](int32_t qlx, int32_t qhx, int32_t qly, int32_t qhy, int2 xlo, int2 xhi) -> int32_t {
        int32_t d = HALO_SUDOT4(true, qlx, true, xlo.x, 0);
        d = HALO_SUDOT4(true, qhx, true, xhi.x, d);
        d = HALO_SUDOT4(true, qly, true, xlo.y, d);
        d = HALO_SUDOT4(true, qhy, true, xhi.y, d);
        return d;
    };

    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    for (int u = 0; u < n_uniq; ++u) {
        int e = uniq_exp[u], cnt = uniq_cnt[u];
        const int8_t* toks  = uniq_toks  + u * 8;
        const int8_t* slots = uniq_slots + u * 8;
        const uint8_t* r0 = W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down;
        const uint8_t* r1 = r0 + rb_down;
        for (int b = b0; b < nb_ff; b += 16) {
            int qoff = (b << 4) + sub_i;
            uint2 q0 = *reinterpret_cast<const uint2*>(r0 + qoff);
            uint2 q1 = *reinterpret_cast<const uint2*>(r1 + qoff);
            int32_t ql0x = int32_t(q0.x & 0x0F0F0F0Fu), qh0x = int32_t((q0.x >> 4) & 0x0F0F0F0Fu);
            int32_t ql0y = int32_t(q0.y & 0x0F0F0F0Fu), qh0y = int32_t((q0.y >> 4) & 0x0F0F0F0Fu);
            int32_t ql1x = int32_t(q1.x & 0x0F0F0F0Fu), qh1x = int32_t((q1.x >> 4) & 0x0F0F0F0Fu);
            int32_t ql1y = int32_t(q1.y & 0x0F0F0F0Fu), qh1y = int32_t((q1.y >> 4) & 0x0F0F0F0Fu);
            float d0, mq0, d1, mq1;
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
                float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + SC_OFF)[sb]);
                float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + SC_OFF)[sb]);
                d0 = s0.x; mq0 = 0.5f * s0.y; d1 = s1.x; mq1 = 0.5f * s1.y;
            } else {
                int sb = (QMODE == 3) ? (b >> 1) : b;
                d0 = __half2float(reinterpret_cast<const __half*>(r0 + SC_OFF)[sb]); mq0 = -4.0f * d0;
                d1 = __half2float(reinterpret_cast<const __half*>(r1 + SC_OFF)[sb]); mq1 = -4.0f * d1;
            }
            for (int k = 0; k < cnt; ++k) {
                int t = toks[k], sl = slots[k];
                const block_q8_1_act& xb = moe_q8[(size_t(t) * nslots + sl) * nb_ff + b];
                int2 xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 8); memcpy(&xhi, xb.qs + 16 + sub_i, 8);
                float dx = xb.d, xs = xb.s;
                float w = top_w[t * top_k + sl];
                float p0 = w * (d0 * dx * float(dot16_u(ql0x, qh0x, ql0y, qh0y, xlo, xhi)) + mq0 * xs);
                float p1 = w * (d1 * dx * float(dot16_u(ql1x, qh1x, ql1y, qh1y, xlo, xhi)) + mq1 * xs);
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

    // Shared expert Down
    const uint8_t* rsh0 = W_down_sh + size_t(row0) * rb_dsh;
    const uint8_t* rsh1 = rsh0 + rb_dsh;
    if (t_dsh == GGML_Q8_0) {
        int off16 = (lane & 1) << 4;
        for (int b = b0; b < nb_ff; b += 16) {
            const auto* b0p = reinterpret_cast<const block_q8_0*>(rsh0) + b;
            const auto* b1p = reinterpret_cast<const block_q8_0*>(rsh1) + b;
            int4 w0, w1;
            memcpy(&w0, b0p->qs + off16, 16);
            memcpy(&w1, b1p->qs + off16, 16);
            float dw0 = d_fp16_to_f32(b0p->d);
            float dw1 = d_fp16_to_f32(b1p->d);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * nslots + top_k) * nb_ff + b];
                int4 x4; memcpy(&x4, xb.qs + off16, 16);
                int32_t d0 = HALO_SUDOT4(true, w0.x, true, x4.x, 0);
                d0 = HALO_SUDOT4(true, w0.y, true, x4.y, d0);
                d0 = HALO_SUDOT4(true, w0.z, true, x4.z, d0);
                d0 = HALO_SUDOT4(true, w0.w, true, x4.w, d0);
                int32_t d1 = HALO_SUDOT4(true, w1.x, true, x4.x, 0);
                d1 = HALO_SUDOT4(true, w1.y, true, x4.y, d1);
                d1 = HALO_SUDOT4(true, w1.z, true, x4.z, d1);
                d1 = HALO_SUDOT4(true, w1.w, true, x4.w, d1);
                float g = sh_gate[m];
                acc0[m] += g * (dw0 * xb.d * float(d0));
                acc1[m] += g * (dw1 * xb.d * float(d1));
            }
        }
    } else if (t_dsh == GGML_HALO_Q8_0) {
        int off16 = (lane & 1) << 4;
        const __half* ds0 = reinterpret_cast<const __half*>(rsh0 + size_t(nb_ff) * 32);
        const __half* ds1 = reinterpret_cast<const __half*>(rsh1 + size_t(nb_ff) * 32);
        for (int b = b0; b < nb_ff; b += 16) {
            int4 w0, w1;
            memcpy(&w0, rsh0 + (b << 5) + off16, 16);
            memcpy(&w1, rsh1 + (b << 5) + off16, 16);
            float dw0 = __half2float(ds0[b]);
            float dw1 = __half2float(ds1[b]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * nslots + top_k) * nb_ff + b];
                int4 x4; memcpy(&x4, xb.qs + off16, 16);
                int32_t d0 = HALO_SUDOT4(true, w0.x, true, x4.x, 0);
                d0 = HALO_SUDOT4(true, w0.y, true, x4.y, d0);
                d0 = HALO_SUDOT4(true, w0.z, true, x4.z, d0);
                d0 = HALO_SUDOT4(true, w0.w, true, x4.w, d0);
                int32_t d1 = HALO_SUDOT4(true, w1.x, true, x4.x, 0);
                d1 = HALO_SUDOT4(true, w1.y, true, x4.y, d1);
                d1 = HALO_SUDOT4(true, w1.z, true, x4.z, d1);
                d1 = HALO_SUDOT4(true, w1.w, true, x4.w, d1);
                float g = sh_gate[m];
                acc0[m] += g * (dw0 * xb.d * float(d0));
                acc1[m] += g * (dw1 * xb.d * float(d1));
            }
        }
    } else {
        for (int b = b0; b < nb_ff; b += 16) {
            int qoff = (b << 4) + sub_i;
            uint2 qs0 = *reinterpret_cast<const uint2*>(rsh0 + qoff);
            uint2 qs1 = *reinterpret_cast<const uint2*>(rsh1 + qoff);
            int32_t qsl0x = int32_t(qs0.x & 0x0F0F0F0Fu), qsh0x = int32_t((qs0.x >> 4) & 0x0F0F0F0Fu);
            int32_t qsl0y = int32_t(qs0.y & 0x0F0F0F0Fu), qsh0y = int32_t((qs0.y >> 4) & 0x0F0F0F0Fu);
            int32_t qsl1x = int32_t(qs1.x & 0x0F0F0F0Fu), qsh1x = int32_t((qs1.x >> 4) & 0x0F0F0F0Fu);
            int32_t qsl1y = int32_t(qs1.y & 0x0F0F0F0Fu), qsh1y = int32_t((qs1.y >> 4) & 0x0F0F0F0Fu);
            float ds0, ms0, ds1, ms1;
            if (t_dsh == GGML_HALO_Q4_1 || t_dsh == GGML_HALO_Q4_1_64) {
                int sb = (t_dsh == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
                float2 s0 = __half22float2(reinterpret_cast<const __half2*>(rsh0 + SC_OFF)[sb]);
                float2 s1 = __half22float2(reinterpret_cast<const __half2*>(rsh1 + SC_OFF)[sb]);
                ds0 = s0.x; ms0 = 0.5f * s0.y; ds1 = s1.x; ms1 = 0.5f * s1.y;
            } else {
                int sb = (t_dsh == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
                ds0 = __half2float(reinterpret_cast<const __half*>(rsh0 + SC_OFF)[sb]); ms0 = -4.0f * ds0;
                ds1 = __half2float(reinterpret_cast<const __half*>(rsh1 + SC_OFF)[sb]); ms1 = -4.0f * ds1;
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * nslots + top_k) * nb_ff + b];
                int2 xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 8); memcpy(&xhi, xb.qs + 16 + sub_i, 8);
                float dx = xb.d, xs = xb.s;
                float g = sh_gate[m];
                acc0[m] += g * (ds0 * dx * float(dot16_u(qsl0x, qsh0x, qsl0y, qsh0y, xlo, xhi)) + ms0 * xs);
                acc1[m] += g * (ds1 * dx * float(dot16_u(qsl1x, qsh1x, qsl1y, qsh1y, xlo, xhi)) + ms1 * xs);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) if (m < T) {
        float v0 = warp_sum32(acc0[m]);
        float v1 = warp_sum32(acc1[m]);
        if (lane == 0) {
            out_buf[size_t(m) * D + row0] = v0;
            out_buf[size_t(m) * D + row1] = v1;
        }
    }

    });
}

// 2-rows-per-wave Q8_1 sudot4 MoE Gate+Up+SiLU for deduplicated T=2..6 (halves Xq reads, 2x DRAM MLP!)
template<int MC>
inline void k_moe_gate_up_dedup_q8_1_2row(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const block_q8_1_act*  Xq,
    const int32_t*  uniq_exp, const int8_t*  uniq_cnt,
    const int8_t*  uniq_toks, const int8_t*  uniq_slots,
    const uint8_t*  W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t*  W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    float*  inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int u_idx = blockIdx.y;
    int e = uniq_exp[u_idx];
    if (e < 0) return;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= FF) return;
    int cnt = uniq_cnt[u_idx];
    int nb_k = D >> 8, nb_q8 = D >> 5, nslots = top_k + 1;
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
                ag0[k] += dg01 * d1 * float(HALO_SUDOT4(true, g0l, true, x1_4, 0)) + dg02 * d2 * float(HALO_SUDOT4(true, g0h, true, x2_4, 0)) + mg01 * sx1 + mg02 * sx2;
                au0[k] += du01 * d1 * float(HALO_SUDOT4(true, u0l, true, x1_4, 0)) + du02 * d2 * float(HALO_SUDOT4(true, u0h, true, x2_4, 0)) + mu01 * sx1 + mu02 * sx2;
                ag1[k] += dg11 * d1 * float(HALO_SUDOT4(true, g1l, true, x1_4, 0)) + dg12 * d2 * float(HALO_SUDOT4(true, g1h, true, x2_4, 0)) + mg11 * sx1 + mg12 * sx2;
                au1[k] += du11 * d1 * float(HALO_SUDOT4(true, u1l, true, x1_4, 0)) + du12 * d2 * float(HALO_SUDOT4(true, u1h, true, x2_4, 0)) + mu11 * sx1 + mu12 * sx2;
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
                ag0[k] += dg0 * dx * float(HALO_SUDOT4(true, wg0, true, x4, 0));
                au0[k] += du0 * dx * float(HALO_SUDOT4(true, wu0, true, x4, 0));
                ag1[k] += dg1 * dx * float(HALO_SUDOT4(true, wg1, true, x4, 0));
                au1[k] += du1 * dx * float(HALO_SUDOT4(true, wu1, true, x4, 0));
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
                ag0[k] += dg01 * d1 * float(HALO_SUDOT4(true, g0l, true, x1_4, 0)) + dg02 * d2 * float(HALO_SUDOT4(true, g0h, true, x2_4, 0)) + mg01 * sx1 + mg02 * sx2;
                au0[k] += du01 * d1 * float(HALO_SUDOT4(true, u0l, true, x1_4, 0)) + du02 * d2 * float(HALO_SUDOT4(true, u0h, true, x2_4, 0)) + mu01 * sx1 + mu02 * sx2;
                ag1[k] += dg11 * d1 * float(HALO_SUDOT4(true, g1l, true, x1_4, 0)) + dg12 * d2 * float(HALO_SUDOT4(true, g1h, true, x2_4, 0)) + mg11 * sx1 + mg12 * sx2;
                au1[k] += du11 * d1 * float(HALO_SUDOT4(true, u1l, true, x1_4, 0)) + du12 * d2 * float(HALO_SUDOT4(true, u1h, true, x2_4, 0)) + mu11 * sx1 + mu12 * sx2;
            }
        }
    }
    for (int k = 0; k < cnt; ++k) {
        float g0 = warp_sum32(ag0[k]), u0 = warp_sum32(au0[k]);
        float g1 = warp_sum32(ag1[k]), u1 = warp_sum32(au1[k]);
        if (lane == 0) {
            size_t base = (size_t(toks[k]) * nslots + slots[k]) * FF;
            inter_buf[base + row0] = (g0 / (1.0f + expf(-g0))) * u0;
            inter_buf[base + row1] = (g1 / (1.0f + expf(-g1))) * u1;
        }
    }

    });
}

inline void k_moe_gate_up_dedup_q8_1(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const block_q8_1_act*  Xq,
    const int32_t*  uniq_exp, const int8_t*  uniq_cnt,
    const int8_t*  uniq_toks, const int8_t*  uniq_slots,
    const uint8_t*  W_gate_exps, uint32_t t_gate, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t*  W_up_exps,   uint32_t t_up,   size_t rb_up,   size_t exp_stride_up,
    float*  inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int u_idx = blockIdx.y;
    int e = uniq_exp[u_idx];
    if (e < 0) return;
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row = (blockIdx.x << 2) + wave;
    if (row >= FF) return;
    int cnt = uniq_cnt[u_idx];
    int nslots = top_k + 1;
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
            inter_buf[(size_t(toks[k]) * nslots + slots[k]) * FF + row] = (g / (1.0f + expf(-g))) * u;
        }
    }

    });
}

// 2-rows-per-wave Q8_1 sudot4 MoE Down + Reduce (T=1 and deduplicated T=2..6, 1 weight pass for cnt=1..6!)
template<int MT>
inline void k_moe_down_dedup_q8_1(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const block_q8_1_act*  moe_q8,
    const int32_t*  uniq_exp, const int8_t*  uniq_cnt,
    const int8_t*  uniq_toks, const int8_t*  uniq_slots,
    const int32_t*  n_uniq_ptr,
    const float*  top_w, const float*  sh_gate,
    const uint8_t*  W_down_exps, uint32_t t_down, size_t rb_down, size_t exp_stride_down,
    const uint8_t*  W_down_sh,   uint32_t t_dsh,  size_t rb_dsh,
    float*  out_buf, int T, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    int row1 = row0 + 1;
    if (row0 >= D) return;
    int n_uniq = n_uniq_ptr[0];
    int nb_ff = FF >> 5, nb_k = FF >> 8, nslots = top_k + 1;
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
                    size_t xb_base = (size_t(toks[k]) * nslots + slots[k]) * nb_ff;
                    const block_q8_1_act& x1 = moe_q8[xb_base + q8_lo];
                    const block_q8_1_act& x2 = moe_q8[xb_base + q8_hi];
                    int32_t x1_4, x2_4;
                    memcpy(&x1_4, x1.qs + off, 4); memcpy(&x2_4, x2.qs + off, 4);
                    float d1x = x1.d, d2x = x2.d;
                    p0[k] += slo0 * d1x * float(HALO_SUDOT4(true, vlo0, true, x1_4, 0))
                           + shi0 * d2x * float(HALO_SUDOT4(true, vhi0, true, x2_4, 0));
                    p1[k] += slo1 * d1x * float(HALO_SUDOT4(true, vlo1, true, x1_4, 0))
                           + shi1 * d2x * float(HALO_SUDOT4(true, vhi1, true, x2_4, 0));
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
            for (int b = sub_blk; b < nb_ff; b += 4) {
                int32_t w0, w1;
                memcpy(&w0, r0[b].qs + sub_i, 4); memcpy(&w1, r1[b].qs + sub_i, 4);
                float d0 = d_fp16_to_f32(r0[b].d), d1 = d_fp16_to_f32(r1[b].d);
                for (int k = 0; k < cnt; ++k) {
                    const block_q8_1_act& xb = moe_q8[(size_t(toks[k]) * nslots + slots[k]) * nb_ff + b];
                    int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                    p0[k] += d0 * xb.d * float(HALO_SUDOT4(true, w0, true, x4, 0));
                    p1[k] += d1 * xb.d * float(HALO_SUDOT4(true, w1, true, x4, 0));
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
        int q_i = lane & 15;
        for (int u = 0; u < n_uniq; ++u) {
            int e = uniq_exp[u], cnt = uniq_cnt[u];
            const int8_t* toks = uniq_toks + u * 8;
            const int8_t* slots = uniq_slots + u * 8;
            const block_q5_1* r0 = reinterpret_cast<const block_q5_1*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down);
            const block_q5_1* r1 = reinterpret_cast<const block_q5_1*>(W_down_exps + size_t(e) * exp_stride_down + size_t(row1) * rb_down);
            float p0[MT], p1[MT];
            #pragma unroll
            for (int k = 0; k < MT; ++k) { p0[k] = 0.0f; p1[k] = 0.0f; }
            for (int b = 0; b < nb_ff; ++b) {
                const block_q5_1& b0 = r0[b]; const block_q5_1& b1 = r1[b];
                uint32_t qh0, qh1; memcpy(&qh0, b0.qh, 4); memcpy(&qh1, b1.qh, 4);
                int q0 = ((lane < 16) ? (b0.qs[q_i] & 0xF) : (b0.qs[q_i] >> 4)) | (((qh0 >> lane) & 1u) << 4);
                int q1 = ((lane < 16) ? (b1.qs[q_i] & 0xF) : (b1.qs[q_i] >> 4)) | (((qh1 >> lane) & 1u) << 4);
                float w0 = d_fp16_to_f32(b0.d) * float(q0) + d_fp16_to_f32(b0.m);
                float w1 = d_fp16_to_f32(b1.d) * float(q1) + d_fp16_to_f32(b1.m);
                for (int k = 0; k < cnt; ++k) {
                    const block_q8_1_act& xb = moe_q8[(size_t(toks[k]) * nslots + slots[k]) * nb_ff + b];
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
                    size_t xb_base = (size_t(toks[k]) * nslots + slots[k]) * nb_ff;
                    const block_q8_1_act& x1 = moe_q8[xb_base + q8_base];
                    const block_q8_1_act& x2 = moe_q8[xb_base + q8_base + 1];
                    int32_t x1_4, x2_4;
                    memcpy(&x1_4, x1.qs + off, 4); memcpy(&x2_4, x2.qs + off, 4);
                    float dx1 = x1.d, dx2 = x2.d, sx1 = x1.s, sx2 = x2.s;
                    p0[k] += d01 * dx1 * float(HALO_SUDOT4(true, ql0, true, x1_4, 0))
                           + d02 * dx2 * float(HALO_SUDOT4(true, qh_0, true, x2_4, 0))
                           + mm01 * sx1 + mm02 * sx2;
                    p1[k] += d11 * dx1 * float(HALO_SUDOT4(true, ql1, true, x1_4, 0))
                           + d12 * dx2 * float(HALO_SUDOT4(true, qh_1, true, x2_4, 0))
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

    // Shared expert Down (slot top_k inside moe_q8!)
    float sh0[MT], sh1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { sh0[m] = 0.0f; sh1[m] = 0.0f; }
    size_t sc_off_sh = size_t(nb_ff) * 16;
    if (t_dsh == GGML_HALO_Q4_1 || t_dsh == GGML_HALO_Q4_0 || t_dsh == GGML_HALO_Q4_1_64 || t_dsh == GGML_HALO_Q4_0_64) {
        int sub_blk = lane >> 2, sub_i = (lane & 3) << 2;
        const uint8_t* r0 = W_down_sh + size_t(row0) * rb_dsh;
        const uint8_t* r1 = W_down_sh + size_t(row1) * rb_dsh;
        for (int b = sub_blk; b < nb_ff; b += 8) {
            int qoff = (b << 4) + sub_i;
            uint32_t q0 = *reinterpret_cast<const uint32_t*>(r0 + qoff);
            uint32_t q1 = *reinterpret_cast<const uint32_t*>(r1 + qoff);
            int32_t ql0 = int32_t(q0 & 0x0F0F0F0Fu), qh0 = int32_t((q0 >> 4) & 0x0F0F0F0Fu);
            int32_t ql1 = int32_t(q1 & 0x0F0F0F0Fu), qh1 = int32_t((q1 >> 4) & 0x0F0F0F0Fu);
            float d0, mq0, d1, mq1;
            if (t_dsh == GGML_HALO_Q4_1 || t_dsh == GGML_HALO_Q4_1_64) {
                int sb = (t_dsh == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
                float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off_sh)[sb]);
                float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off_sh)[sb]);
                d0 = s0.x; mq0 = 0.25f * s0.y; d1 = s1.x; mq1 = 0.25f * s1.y;
            } else {
                int sb = (t_dsh == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
                d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off_sh)[sb]); mq0 = -2.0f * d0;
                d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off_sh)[sb]); mq1 = -2.0f * d1;
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * nslots + top_k) * nb_ff + b];
                int32_t xlo, xhi; memcpy(&xlo, xb.qs + sub_i, 4); memcpy(&xhi, xb.qs + 16 + sub_i, 4);
                int32_t dot0 = HALO_SUDOT4(true, qh0, true, xhi, HALO_SUDOT4(true, ql0, true, xlo, 0));
                int32_t dot1 = HALO_SUDOT4(true, qh1, true, xhi, HALO_SUDOT4(true, ql1, true, xlo, 0));
                sh0[m] += d0 * xb.d * float(dot0) + mq0 * xb.s;
                sh1[m] += d1 * xb.d * float(dot1) + mq1 * xb.s;
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) { sh0[m] = warp_sum32(sh0[m]); sh1[m] = warp_sum32(sh1[m]); }
    } else if (t_dsh == GGML_HALO_Q8_0) {
        int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
        const uint8_t* r0 = W_down_sh + size_t(row0) * rb_dsh;
        const uint8_t* r1 = W_down_sh + size_t(row1) * rb_dsh;
        const __half* ds0 = reinterpret_cast<const __half*>(r0 + size_t(nb_ff) * 32);
        const __half* ds1 = reinterpret_cast<const __half*>(r1 + size_t(nb_ff) * 32);
        for (int b = sub_blk; b < nb_ff; b += 4) {
            int32_t w0, w1; memcpy(&w0, r0 + (b << 5) + sub_i, 4); memcpy(&w1, r1 + (b << 5) + sub_i, 4);
            float d0 = __half2float(ds0[b]), d1 = __half2float(ds1[b]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * nslots + top_k) * nb_ff + b];
                int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                sh0[m] += d0 * xb.d * float(HALO_SUDOT4(true, w0, true, x4, 0));
                sh1[m] += d1 * xb.d * float(HALO_SUDOT4(true, w1, true, x4, 0));
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) { sh0[m] = warp_sum32(sh0[m]); sh1[m] = warp_sum32(sh1[m]); }
    } else if (t_dsh == GGML_Q8_0) {
        int sub_blk = lane >> 3, sub_i = (lane & 7) << 2;
        const block_q8_0* r0 = reinterpret_cast<const block_q8_0*>(W_down_sh + size_t(row0) * rb_dsh);
        const block_q8_0* r1 = reinterpret_cast<const block_q8_0*>(W_down_sh + size_t(row1) * rb_dsh);
        for (int b = sub_blk; b < nb_ff; b += 4) {
            int32_t w0, w1; memcpy(&w0, r0[b].qs + sub_i, 4); memcpy(&w1, r1[b].qs + sub_i, 4);
            float d0 = d_fp16_to_f32(r0[b].d), d1 = d_fp16_to_f32(r1[b].d);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = moe_q8[(size_t(m) * nslots + top_k) * nb_ff + b];
                int32_t x4; memcpy(&x4, xb.qs + sub_i, 4);
                sh0[m] += d0 * xb.d * float(HALO_SUDOT4(true, w0, true, x4, 0));
                sh1[m] += d1 * xb.d * float(HALO_SUDOT4(true, w1, true, x4, 0));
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

    });
}

// Hybrid M_TILE=128 / 64 / 32 padded bucket builder:
inline void k_moe_build_padded_buckets(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const int32_t*  top_idx, int32_t*  exp_pad_offsets,
    int32_t*  pad_to_pair, int32_t*  pair_to_pad, int T, int n_experts = 256, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int total = top_k * T;
    auto& s_cnt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[512]>(_it.get_group());
    auto& s_pad = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[512]>(_it.get_group());
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        int cnt = 0;
        for (int i = 0; i < total; ++i) if (top_idx[i] == e) cnt++;
        s_cnt[e] = cnt;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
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
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        int cnt = s_cnt[e];
        int wp = s_pad[e];
        int p = (cnt == 0) ? 0 : ((cnt <= 16) ? 16 : ((cnt <= 32) ? 32 : ((cnt <= 64) ? 64 : ((cnt + 127) & ~127))));
        int end_pad = wp + p;
        for (int i = 0; i < total; ++i) {
            if (top_idx[i] == e) { pad_to_pair[wp] = i; pair_to_pad[i] = wp; wp++; }
        }
        while (wp < end_pad) { pad_to_pair[wp] = -1; wp++; }
    }

    });
}

inline void k_moe_gather_x_padded_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const int32_t*  pad_to_pair,
    __half*  X_pad_fp16, int total_pad, int D = 2048, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d4 = (blockIdx.x * blockDim.x + threadIdx.x) * 4, p = blockIdx.y;
    if (d4 >= D || p >= total_pad) return;
    int pair = pad_to_pair[p];
    __half2* dst2 = reinterpret_cast<__half2*>(X_pad_fp16 + size_t(p) * D + d4);
    if (pair >= 0) {
        float4 v = *reinterpret_cast<const float4*>(X + size_t(pair / top_k) * D + d4);
        dst2[0] = __floats2half2_rn(v.x, v.y);
        dst2[1] = __floats2half2_rn(v.z, v.w);
    } else {
        __half2 z = __floats2half2_rn(0.0f, 0.0f);
        dst2[0] = z; dst2[1] = z;
    }

    });
}

// Fused SiLU * Up on interleaved [gate(FF), up(FF)] FP16 rows -> inter[FF] FP16!
inline void k_silu_mul_gu_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, const __half*  gu_fp16, __half*  inter_fp16, int n_rows, int FF = 512) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, r = blockIdx.y;
    if (d >= FF || r >= n_rows) return;
    const __half* row = gu_fp16 + size_t(r) * (2 * FF);
    float g = __half2float(row[d]);
    float u = __half2float(row[FF + d]);
    inter_fp16[size_t(r) * FF + d] = __float2half((g / (1.0f + expf(-g))) * u);

    });
}

inline void k_moe_unpermute_reduce_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const __half*  down_pad_fp16, const int32_t*  pair_to_pad,
    const float*  top_w, const float*  sh_out,
    const float*  sh_gate, float*  out_buf, int T, int D = 2048, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float acc = sh_out[size_t(t) * D + d] * sh_gate[t];
    for (int slot = 0; slot < top_k; ++slot) {
        int pair = t * top_k + slot;
        acc += top_w[pair] * __half2float(down_pad_fp16[size_t(pair_to_pad[pair]) * D + d]);
    }
    out_buf[size_t(t) * D + d] = acc;

    });
}

inline void k_moe_build_buckets(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const int32_t*  top_idx, int32_t*  exp_offsets,
    int32_t*  sorted_pairs, int32_t*  pair_to_sorted, int T, int n_experts = 256, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int total = top_k * T;
    auto& s_cnt = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[512]>(_it.get_group());
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        int cnt = 0;
        for (int i = 0; i < total; ++i) if (top_idx[i] == e) cnt++;
        s_cnt[e] = cnt;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        int acc = 0;
        for (int i = 0; i < n_experts; ++i) { int c = s_cnt[i]; s_cnt[i] = acc; exp_offsets[i] = acc; acc += c; }
        exp_offsets[n_experts] = acc;
    }
    __syncthreads();
    for (int e = threadIdx.x; e < n_experts; e += blockDim.x) {
        int wp = s_cnt[e];
        for (int i = 0; i < total; ++i) {
            if (top_idx[i] == e) { sorted_pairs[wp] = i; pair_to_sorted[i] = wp; wp++; }
        }
    }

    });
}

inline void k_moe_gather_x_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const int32_t*  sorted_pairs,
    __half*  X_sorted_fp16, int n_pairs, int D = 2048, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, p = blockIdx.y;
    if (d >= D || p >= n_pairs) return;
    X_sorted_fp16[size_t(p) * D + d] = __float2half(X[size_t(sorted_pairs[p] / top_k) * D + d]);

    });
}

inline void k_silu_mul_to_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  g, const float*  u, __half*  out_fp16, size_t n) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { float gv = g[i]; out_fp16[i] = __float2half((gv / (1.0f + expf(-gv))) * u[i]); }

    });
}

inline void k_moe_unpermute_reduce(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  down_sorted, const int32_t*  pair_to_sorted,
    const float*  top_w, const float*  sh_out,
    const float*  sh_gate, float*  out_buf, int T, int D = 2048, int top_k = 8) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, t = blockIdx.y;
    if (d >= D) return;
    float acc = sh_out[size_t(t) * D + d] * sh_gate[t];
    for (int slot = 0; slot < top_k; ++slot) {
        int pair = t * top_k + slot;
        acc += top_w[pair] * down_sorted[size_t(pair_to_sorted[pair]) * D + d];
    }
    out_buf[size_t(t) * D + d] = acc;

    });
}

inline void k_silu_mul_inplace(sycl::queue& _q, dim3 _grid, dim3 _block, float*  g, const float*  u, size_t n) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) { float gv = g[i]; g[i] = (gv / (1.0f + expf(-gv))) * u[i]; }

    });
}

// ============================================================================
// MTP Helpers (blk.40) + Batched Argmax!
// ============================================================================
inline void k_rmsnorm_1d(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  X, const float*  W, float*  Y, int D, float eps) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int t = blockIdx.x;
    const float* x = X + size_t(t) * D;
    float* y = Y + size_t(t) * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += x[i] * x[i];
    ss = warp_sum32(ss);
    auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
    if ((threadIdx.x & 31) == 0) smem[threadIdx.x >> 5] = ss;
    __syncthreads();
    if (threadIdx.x == 0) { float tot = 0.0f; for (int w = 0; w < 8; ++w) tot += smem[w]; smem[0] = rsqrtf(tot / float(D) + eps); }
    __syncthreads();
    float inv = smem[0];
    for (int i = threadIdx.x; i < D; i += blockDim.x) y[i] = x[i] * inv * W[i];

    });
}

inline void k_mtp_concat(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  e_norm, const float*  h_norm,
    float*  eh_cat, int D, int hc, int T) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int d = blockIdx.x * blockDim.x + threadIdx.x, s = blockIdx.y, t = blockIdx.z;
    if (d >= D) return;
    size_t dst_off = (size_t(t) * hc + s) * (2 * D);
    eh_cat[dst_off + d]     = e_norm[size_t(t) * D + d];
    eh_cat[dst_off + D + d] = h_norm[(size_t(t) * hc + s) * D + d];

    });
}

inline void k_argmax_batch(sycl::queue& _q, dim3 _grid, dim3 _block, const float*  logits, int V, int32_t*  out_idx) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int t = blockIdx.x;
    const float* row = logits + size_t(t) * V;
    auto& s_val = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
    auto& s_idx = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(_it.get_group());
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

    });
}

// Single-pass GPU Top-32 logit extractor (0.02 ms, eliminates 1 MB full-vocab CPU sort!)
// Grid: T, Block: 256. Outputs top-32 (val, idx) per token sorted descending!
inline void k_topk32_batch(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  logits, int V,
    float*  out_val, int32_t*  out_idx) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
    auto& s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(_it.get_group());
    auto& w_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
    auto& s_i = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[1024]>(_it.get_group());
    auto& w_i = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(_it.get_group());
    auto& best_slot = *sycl::ext::oneapi::group_local_memory_for_overwrite<int>(_it.get_group());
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

    });
}

// Multi-block parallel GPU Top-32 extractor (32 CUs scan V in parallel -> 0.02ms instead of 0.35ms!)
// Stage 1: Grid = dim3(32, T), Block = 256 -> writes 32*32 = 1024 candidates per token to tmp_val/tmp_idx.
inline void k_topk32_stage1(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  logits, int V,
    float*  tmp_val, int32_t*  tmp_idx) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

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
    auto& s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
    auto& w_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
    auto& s_i = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[512]>(_it.get_group());
    auto& w_i = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(_it.get_group());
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

    });
}

// Stage 2: Grid = T, Block = 256 -> merges 1024 candidates into final sorted top-32!
inline void k_topk32_stage2(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  tmp_val, const int32_t*  tmp_idx,
    float*  out_val, int32_t*  out_idx) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int t = blockIdx.x, tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    auto& s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(_it.get_group());
    auto& w_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
    auto& s_i = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[1024]>(_it.get_group());
    auto& w_i = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[8]>(_it.get_group());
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

    });
}

// ============================================================================
// Runtime LoRA Low-Rank Projection Kernels: Y[t, n] += eff_scale * (X @ A^T) @ B^T
// ============================================================================
// Step 1: tmp[t, r] = sum_k A[r, k] * X[t, k], Grid = dim3(R, T), Block = 256
inline void k_lora_down(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  X, const float*  A,
    float*  tmp, int K, int R) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int r = blockIdx.x, t = blockIdx.y, tid = threadIdx.x;
    const float* xt = X + size_t(t) * size_t(K);
    const float* ar = A + size_t(r) * size_t(K);
    float acc = 0.0f;
    for (int k = tid; k < K; k += 256) acc += ar[k] * xt[k];
    acc = warp_sum32(acc);
    auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
    if ((tid & 31) == 0) sm[tid >> 5] = acc;
    __syncthreads();
    if (tid == 0) {
        float s = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) s += sm[w];
        tmp[size_t(t) * size_t(R) + r] = s;
    }

    });
}

// Step 2: Y[t, n] += eff_scale * sum_r B[n, r] * tmp[t, r], Grid = dim3((N + 255) / 256, T), Block = 256
inline void k_lora_up_add(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  tmp, const float*  B,
    float*  Y, int N, int R, float eff_scale) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int n = blockIdx.x * 256 + threadIdx.x;
    int t = blockIdx.y;
    if (n >= N) return;
    const float* tt = tmp + size_t(t) * size_t(R);
    const float* bn = B + size_t(n) * size_t(R);
    float acc = 0.0f;
    for (int r = 0; r < R; ++r) acc += bn[r] * tt[r];
    Y[size_t(t) * size_t(N) + n] += eff_scale * acc;

    });
}


// ============================================================================
// Fused Register-Resident GDN Prefill Kernel (ported from wmma_kernels.cuh)
// ============================================================================
template<bool Z_IS_FP16 = false>
inline void k_gdn_prefill_fused_fp16(sycl::queue& _q, dim3 _grid, dim3 _block, 
    const float*  qkv_conv,     // [T, qkv_dim]: Q[0..2047], K[2048..4095], V[4096..qkv_dim-1]
    const void*   qkvz_raw,     // [T, qkvz_dim] float (or __half when Z_IS_FP16=true): Z at +qkv_dim
    const float*  ba,           // [T, 2*n_vh]: beta_raw[0..n_vh-1], alpha_raw[n_vh..2*n_vh-1]
    const float*  ssm_a,        // [n_vh]
    const float*  ssm_dt,       // [n_vh]
    const float*  ssm_norm,     // [128]
    StateSlot*  slot,
    __half*  out_fp16,          // [T, z_dim] direct FP16 output for ssm_out!
    int T, float eps, int n_vh = 32) {
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    constexpr int D = 128;
    constexpr int K_ROWS = 2;       // 2 state rows per lane -> 8 waves * 16 = 128 rows
    constexpr int K_VEC = 8;        // 8 float4 = 32 keys per lane
    constexpr int K_LANES = 4;      // 4 lanes per row -> 4 * 32 = 128 keys
    constexpr int K_W = 4;          // 4 tokens per window
    constexpr int K_AHEAD = 3;      // 3 windows prefetched ahead
    constexpr float Q_SCALE = 0.08838834764831845f; // 1/sqrt(128)

    const int hv = blockIdx.x;
    const int hk = hv & 15;
    const int qkv_dim  = (32 + n_vh) * 128;
    const int z_dim    = n_vh * 128;
    const int qkvz_dim = qkv_dim + z_dim;
    const int ba_dim   = 2 * n_vh;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int segment = lane & 3;     // 0..3
    const int row_group = lane >> 2;  // 0..7
    const int vec0 = segment * K_VEC; // 0, 8, 16, 24
    const int last = T - 1;
    const int n_windows = (T + K_W - 1) / K_W;

    auto row_local = [&](int rr) { return wave * 16 + rr * 8 + row_group; };

    auto& s_qk = *sycl::ext::oneapi::group_local_memory_for_overwrite<float4[2][2][K_W][D / 4]>(_it.get_group()); //  8,192 B
    auto& s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float4[2][K_W][D / 4]>(_it.get_group()); //  4,096 B
    auto& s_misc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][K_W][5]>(_it.get_group()); //    160 B
    auto& s_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][K_W][D]>(_it.get_group()); //  4,096 B
    auto& s_z = *sycl::ext::oneapi::group_local_memory_for_overwrite<float4[3][K_W][D / 4]>(_it.get_group()); //  6,144 B -> 22,688 B total!

    float* S_gmem = slot->cur + size_t(hv) * (D * D);
    float4 s[K_ROWS][K_VEC];
    #pragma unroll
    for (int rr = 0; rr < K_ROWS; ++rr) {
        const float4* st4 = reinterpret_cast<const float4*>(S_gmem + size_t(row_local(rr)) * D);
        #pragma unroll
        for (int i = 0; i < K_VEC; ++i) s[rr][i] = st4[vec0 + i];
    }

    const bool qk_wave = (wave < K_W);
    const int load_tok = wave & (K_W - 1);
    const float* src0 = qkv_conv + (qk_wave ? (hk * D) : (4096 + hv * D)) + lane * 4;
    const float* k_src = qkv_conv + 2048 + hk * D + lane * 4;
    const float* z_f32 = reinterpret_cast<const float*>(qkvz_raw) + qkv_dim + hv * D + lane * 4;
    const __half* z_f16 = reinterpret_cast<const __half*>(qkvz_raw) + qkv_dim + hv * D + lane * 4;
    // Even lanes load alpha_raw (col n_vh+hv), odd lanes load beta_raw (col hv)
    const float* gate_src = ba + hv + ((lane & 1) == 0 ? n_vh : 0);
    const float a_h = ssm_a[hv];
    const float dt_h = ssm_dt[hv];
    const int qk_slot = ((lane & 7) * K_LANES) + (lane >> 3);

    struct Win { float4 x0, x1; float gate; };
    Win r0, r1, r2;

    auto load_win = [&](int w, Win& r) {
        size_t t = size_t(min(w * K_W + load_tok, last));
        r.x0 = *reinterpret_cast<const float4*>(src0 + t * qkv_dim);
        if (qk_wave) {
            r.x1 = *reinterpret_cast<const float4*>(k_src + t * qkv_dim);
        } else if constexpr (Z_IS_FP16) {
            uint2 zu = *reinterpret_cast<const uint2*>(z_f16 + t * qkvz_dim);
            __half2 h01, h23; memcpy(&h01, &zu.x, 4); memcpy(&h23, &zu.y, 4);
            float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            r.x1 = make_float4(f01.x, f01.y, f23.x, f23.y);
        } else {
            r.x1 = *reinterpret_cast<const float4*>(z_f32 + t * qkvz_dim);
        }
        r.gate = gate_src[t * ba_dim];
    };

    auto commit_win = [&](const Win& r, int lds, int zslot) {
        if (qk_wave) {
            float4 q4 = r.x0, k4 = r.x1;
            s_qk[lds][0][load_tok][qk_slot] = q4;
            s_qk[lds][1][load_tok][qk_slot] = k4;
            float qs = q4.x*q4.x + q4.y*q4.y + q4.z*q4.z + q4.w*q4.w;
            float ks = k4.x*k4.x + k4.y*k4.y + k4.z*k4.z + k4.w*k4.w;
            float kq = k4.x*q4.x + k4.y*q4.y + k4.z*q4.z + k4.w*q4.w;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                qs += wmma_xor_lane_f(qs, off);
                ks += wmma_xor_lane_f(ks, off);
                kq += wmma_xor_lane_f(kq, off);
            }
            if (lane == 0) {
                s_misc[lds][load_tok][0] = rsqrtf(fmaxf(ks, eps * eps));
                s_misc[lds][load_tok][1] = rsqrtf(fmaxf(qs, eps * eps)) * Q_SCALE;
                s_misc[lds][load_tok][2] = kq;
            }
        } else {
            s_v[lds][load_tok][lane]   = r.x0;
            s_z[zslot][load_tok][lane] = r.x1;
            if (lane == 0) {
                float ar = r.gate + dt_h;
                float sp = (ar > 20.0f) ? ar : log1pf(expf(ar));
                s_misc[lds][load_tok][3] = expf(sp * a_h);
            } else if (lane == 1) {
                s_misc[lds][load_tok][4] = 1.0f / (1.0f + expf(-r.gate));
            }
        }
    };

    const int epi_grp = wave >> 2;
    float nw[4];
    #pragma unroll
    for (int r = 0; r < 4; ++r) nw[r] = ssm_norm[r * 32 + lane];

    auto run_epilogue = [&](int w, int zslot) {
        int t = w * K_W + load_tok;
        if (t >= T) return;
        const float* zrow = reinterpret_cast<const float*>(s_z[zslot][load_tok]);
        float v[4], zv[4];
        float ss = 0.0f;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int idx = r * 32 + lane;
            v[r] = s_o[w & 1][load_tok][idx];
            zv[r] = zrow[idx];
            ss = __builtin_fmaf(v[r], v[r], ss);
        }
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) ss += wmma_xor_lane_f(ss, off);
        float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
        __half* dst = out_fp16 + size_t(t) * z_dim + hv * 128;
        #pragma unroll
        for (int r = 0; r < 4; ++r) {
            int idx = r * 32 + lane;
            float val = (v[r] * inv * nw[r]) / (1.0f + expf(-zv[r]));
            dst[idx] = __float2half_rn(val);
        }
    };

    auto lds_barrier = []() {
        
        __syncthreads();
        
    };

    load_win(0, r0);
    load_win(1, r1);
    load_win(2, r2);
    commit_win(r0, 0, 0);
    lds_barrier();

    auto run_window = [&](int w, int k_slot, Win& cur, const Win& nxt) {
        if (w >= n_windows) return;
        int lds = w & 1;
        load_win(w + K_AHEAD, cur);
        int t_end = min(K_W, T - w * K_W);
        for (int tl = 0; tl < t_end; ++tl) {
            const float4* q4 = s_qk[lds][0][tl];
            const float4* k4 = s_qk[lds][1][tl];
            float decay = __builtin_bit_cast(float, __shfl(__builtin_bit_cast(int, s_misc[lds][tl][3]), 0, 32));
            float u[K_ROWS], p[K_ROWS];
            float4 kc[K_VEC];
            #pragma unroll
            for (int i = 0; i < K_VEC; ++i) {
                float4 qv = q4[i * K_LANES + segment];
                kc[i]     = k4[i * K_LANES + segment];
                #pragma unroll
                for (int rr = 0; rr < K_ROWS; ++rr) {
                    s[rr][i].x *= decay;
                    s[rr][i].y *= decay;
                    s[rr][i].z *= decay;
                    s[rr][i].w *= decay;
                    if (i == 0) {
                        u[rr] = s[rr][i].x * kc[i].x;
                        p[rr] = s[rr][i].x * qv.x;
                    } else {
                        u[rr] = __builtin_fmaf(s[rr][i].x, kc[i].x, u[rr]);
                        p[rr] = __builtin_fmaf(s[rr][i].x, qv.x, p[rr]);
                    }
                    u[rr] = __builtin_fmaf(s[rr][i].y, kc[i].y, u[rr]);
                    p[rr] = __builtin_fmaf(s[rr][i].y, qv.y, p[rr]);
                    u[rr] = __builtin_fmaf(s[rr][i].z, kc[i].z, u[rr]);
                    p[rr] = __builtin_fmaf(s[rr][i].z, qv.z, p[rr]);
                    u[rr] = __builtin_fmaf(s[rr][i].w, kc[i].w, u[rr]);
                    p[rr] = __builtin_fmaf(s[rr][i].w, qv.w, p[rr]);
                }
            }
            float inv_k = s_misc[lds][tl][0];
            float q_sc  = s_misc[lds][tl][1];
            float kq    = s_misc[lds][tl][2];
            float beta  = s_misc[lds][tl][4];
            #pragma unroll
            for (int rr = 0; rr < K_ROWS; ++rr) {
                u[rr] += wmma_xor_lane_f(u[rr], 1);
                u[rr] += wmma_xor_lane_f(u[rr], 2);
                p[rr] += wmma_xor_lane_f(p[rr], 1);
                p[rr] += wmma_xor_lane_f(p[rr], 2);
                int row = row_local(rr);
                float vv = reinterpret_cast<const float*>(s_v[lds][tl])[row];
                float delta = __builtin_fmaf(-u[rr], inv_k, vv) * beta;
                float upd = delta * inv_k;
                s_o[lds][tl][row] = __builtin_fmaf(kq, upd, p[rr]) * q_sc;
                #pragma unroll
                for (int i = 0; i < K_VEC; ++i) {
                    s[rr][i].x = __builtin_fmaf(upd, kc[i].x, s[rr][i].x);
                    s[rr][i].y = __builtin_fmaf(upd, kc[i].y, s[rr][i].y);
                    s[rr][i].z = __builtin_fmaf(upd, kc[i].z, s[rr][i].z);
                    s[rr][i].w = __builtin_fmaf(upd, kc[i].w, s[rr][i].w);
                }
            }
        }
        if (w + 1 < n_windows) commit_win(nxt, lds ^ 1, (k_slot + 1) % 3);
        lds_barrier();
        if (epi_grp == lds) run_epilogue(w, k_slot);
    };

    for (int w = 0; w < n_windows; w += K_AHEAD) {
        run_window(w,     0, r0, r1);
        run_window(w + 1, 1, r1, r2);
        run_window(w + 2, 2, r2, r0);
    }

    #pragma unroll
    for (int rr = 0; rr < K_ROWS; ++rr) {
        float4* st4 = reinterpret_cast<float4*>(S_gmem + size_t(row_local(rr)) * D);
        #pragma unroll
        for (int i = 0; i < K_VEC; ++i) st4[vec0 + i] = s[rr][i];
    }

    });
}

// ============================================================================
// Native SIMD16 Register-Resident GDN Prefill Kernel (Block=512 = 32 SIMD16 sg!)
// 4x less GRF pressure (32 state floats/lane = 64 GRFs vs 256 GRFs in SIMD32!)
// + 4x more HW threads/workgroup + zero extra DRAM traffic + bit-exact FP32!
// ============================================================================
template<bool Z_IS_FP16 = false>
inline void k_gdn_prefill_fused_fp16_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const float*  qkv_conv,     // [T, qkv_dim]: Q[0..2047], K[2048..4095], V[4096..qkv_dim-1]
    const void*   qkvz_raw,     // [T, qkvz_dim] float (or __half when Z_IS_FP16=true): Z at +qkv_dim
    const float*  ba,           // [T, 2*n_vh]: beta_raw[0..n_vh-1], alpha_raw[n_vh..2*n_vh-1]
    const float*  ssm_a,        // [n_vh]
    const float*  ssm_dt,       // [n_vh]
    const float*  ssm_norm,     // [128]
    StateSlot*    slot,
    __half*       out_fp16,     // [T, z_dim] direct FP16 output for ssm_out!
    int T, float eps, int n_vh = 32) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        constexpr int D = 128;
        constexpr int K_VEC = 8;
        constexpr int K_LANES = 4;
        constexpr int K_W = 8; // 8-token window -> 2x fewer barriers, 2x load/epilogue parallelism!
        constexpr int K_AHEAD = 3;
        constexpr float Q_SCALE = 0.08838834764831845f; // 1/sqrt(128)

        const int hv        = int(it.get_group(2));    // 0..n_vh-1
        const int hk        = hv & 15;
        const int qkv_dim   = (32 + n_vh) * 128;
        const int z_dim     = n_vh * 128;
        const int qkvz_dim  = qkv_dim + z_dim;
        const int ba_dim    = 2 * n_vh;
        const int tid       = int(it.get_local_id(2)); // 0..511
        const int sg_id     = tid >> 4;                // 0..31
        const int lane      = tid & 15;                // 0..15
        const int segment   = lane & 3;                // 0..3
        const int row_group = lane >> 2;               // 0..3
        const int row       = sg_id * 4 + row_group;   // 0..127 (1 state row/lane!)
        const int vec0      = segment * K_VEC;         // 0, 8, 16, 24
        const int last      = T - 1;
        const int n_windows = (T + K_W - 1) / K_W;

        auto& s_qk   = *sycl::ext::oneapi::group_local_memory_for_overwrite<float4[2][2][K_W][D / 4]>(it.get_group()); // 16,384 B
        auto& s_v    = *sycl::ext::oneapi::group_local_memory_for_overwrite<float4[2][K_W][D / 4]>(it.get_group());    //  8,192 B
        auto& s_misc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][K_W][5]>(it.get_group());         //    320 B
        auto& s_o    = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][K_W][D]>(it.get_group());         //  8,192 B
        auto& s_z    = *sycl::ext::oneapi::group_local_memory_for_overwrite<float4[3][K_W][D / 4]>(it.get_group());    // 12,288 B -> 44.3 KB

        float* S_gmem = slot->cur + size_t(hv) * (D * D);
        float4 s[K_VEC];
        {
            const float4* st4 = reinterpret_cast<const float4*>(S_gmem + size_t(row) * D);
            #pragma unroll
            for (int i = 0; i < K_VEC; ++i) s[i] = st4[vec0 + i];
        }

        const bool qk_sg    = (sg_id < 8);
        const bool vz_sg    = (sg_id >= 8 && sg_id < 16);
        const int  load_tok = sg_id & 7;
        const float*  src0    = qkv_conv + (qk_sg ? (hk * D) : (4096 + hv * D)) + lane * 4;
        const float*  k_src   = qkv_conv + 2048 + hk * D + lane * 4;
        const float*  z_f32   = reinterpret_cast<const float*>(qkvz_raw) + qkv_dim + hv * D + lane * 4;
        const __half* z_f16   = reinterpret_cast<const __half*>(qkvz_raw) + qkv_dim + hv * D + lane * 4;
        const float* gate_src = ba + hv + ((lane & 1) == 0 ? n_vh : 0);
        const float a_h  = ssm_a[hv];
        const float dt_h = ssm_dt[hv];
        const int qk_slot0 = ((lane & 7) * K_LANES) + (lane >> 3);
        const int qk_slot1 = qk_slot0 + 2;

        // Keep FP32 qkv_conv (zero conversion ALU overhead on Xe3!) while deferring z_f16
        // uint2 -> float4 unpack from load_win() to commit_win() for pure non-blocking loads!
        struct Win { float4 a0, a1, b0, b1; float gate; };
        Win r0, r1, r2;

        auto sg16_sum = [&](float v) -> float {
            v += sycl::permute_group_by_xor(sg, v, 8u);
            v += sycl::permute_group_by_xor(sg, v, 4u);
            v += sycl::permute_group_by_xor(sg, v, 2u);
            v += sycl::permute_group_by_xor(sg, v, 1u);
            return v;
        };

        auto unpack_f4 = [](uint2 zu) -> float4 {
            __half2 h01, h23; memcpy(&h01, &zu.x, 4); memcpy(&h23, &zu.y, 4);
            float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
            return make_float4(f01.x, f01.y, f23.x, f23.y);
        };

        auto load_win = [&](int w, Win& r) {
            if (!qk_sg && !vz_sg) return;
            const size_t t = size_t(min(w * K_W + load_tok, last));
            r.a0 = *reinterpret_cast<const float4*>(src0 + t * qkv_dim);
            r.a1 = *reinterpret_cast<const float4*>(src0 + t * qkv_dim + 64);
            if (qk_sg) {
                r.b0 = *reinterpret_cast<const float4*>(k_src + t * qkv_dim);
                r.b1 = *reinterpret_cast<const float4*>(k_src + t * qkv_dim + 64);
            } else if constexpr (Z_IS_FP16) {
                uint2 zu0 = *reinterpret_cast<const uint2*>(z_f16 + t * qkvz_dim);
                uint2 zu1 = *reinterpret_cast<const uint2*>(z_f16 + t * qkvz_dim + 64);
                memcpy(&r.b0.x, &zu0, 8);
                memcpy(&r.b0.z, &zu1, 8);
                r.gate = gate_src[t * ba_dim];
            } else {
                r.b0 = *reinterpret_cast<const float4*>(z_f32 + t * qkvz_dim);
                r.b1 = *reinterpret_cast<const float4*>(z_f32 + t * qkvz_dim + 64);
                r.gate = gate_src[t * ba_dim];
            }
        };

        auto commit_win = [&](const Win& r, int lds, int zslot) {
            if (qk_sg) {
                const float4 q0 = r.a0, q1 = r.a1, k0 = r.b0, k1 = r.b1;
                s_qk[lds][0][load_tok][qk_slot0] = q0;
                s_qk[lds][0][load_tok][qk_slot1] = q1;
                s_qk[lds][1][load_tok][qk_slot0] = k0;
                s_qk[lds][1][load_tok][qk_slot1] = k1;
                float qs = q0.x*q0.x + q0.y*q0.y + q0.z*q0.z + q0.w*q0.w
                         + q1.x*q1.x + q1.y*q1.y + q1.z*q1.z + q1.w*q1.w;
                float ks = k0.x*k0.x + k0.y*k0.y + k0.z*k0.z + k0.w*k0.w
                         + k1.x*k1.x + k1.y*k1.y + k1.z*k1.z + k1.w*k1.w;
                float kq = k0.x*q0.x + k0.y*q0.y + k0.z*q0.z + k0.w*q0.w
                         + k1.x*q1.x + k1.y*q1.y + k1.z*q1.z + k1.w*q1.w;
                qs = sg16_sum(qs);
                ks = sg16_sum(ks);
                kq = sg16_sum(kq);
                if (lane == 0) {
                    s_misc[lds][load_tok][0] = rsqrtf(fmaxf(ks, eps * eps));
                    s_misc[lds][load_tok][1] = rsqrtf(fmaxf(qs, eps * eps)) * Q_SCALE;
                    s_misc[lds][load_tok][2] = kq;
                }
            } else if (vz_sg) {
                s_v[lds][load_tok][lane]      = r.a0;
                s_v[lds][load_tok][lane + 16] = r.a1;
                if constexpr (Z_IS_FP16) {
                    uint2 zu0, zu1;
                    memcpy(&zu0, &r.b0.x, 8);
                    memcpy(&zu1, &r.b0.z, 8);
                    s_z[zslot][load_tok][lane]      = unpack_f4(zu0);
                    s_z[zslot][load_tok][lane + 16] = unpack_f4(zu1);
                } else {
                    s_z[zslot][load_tok][lane]      = r.b0;
                    s_z[zslot][load_tok][lane + 16] = r.b1;
                }
                if (lane == 0) {
                    const float ar = r.gate + dt_h;
                    const float sp = (ar > 20.0f) ? ar : log1pf(sycl::native::exp(ar));
                    s_misc[lds][load_tok][3] = sycl::native::exp(sp * a_h);
                } else if (lane == 1) {
                    s_misc[lds][load_tok][4] = 1.0f / (1.0f + sycl::native::exp(-r.gate));
                }
            }
        };

        float nw[8];
        if (sg_id >= 16) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) nw[r] = ssm_norm[r * 16 + lane];
        }

        auto run_epilogue = [&](int w, int zslot) {
            const int t = w * K_W + load_tok;
            if (t >= T) return;
            const float* zrow = reinterpret_cast<const float*>(s_z[zslot][load_tok]);
            float v[8], zv[8];
            float ss = 0.0f;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int idx = r * 16 + lane;
                v[r]  = s_o[w & 1][load_tok][idx];
                zv[r] = zrow[idx];
                ss = __builtin_fmaf(v[r], v[r], ss);
            }
            ss = sg16_sum(ss);
            const float inv = rsqrtf(ss * (1.0f / 128.0f) + eps);
            __half* dst = out_fp16 + size_t(t) * z_dim + hv * 128;
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int idx = r * 16 + lane;
                const float val = (v[r] * inv * nw[r]) / (1.0f + sycl::native::exp(-zv[r]));
                dst[idx] = __float2half_rn(val);
            }
        };

        load_win(0, r0);
        load_win(1, r1);
        load_win(2, r2);
        commit_win(r0, 0, 0);
        sycl::group_barrier(it.get_group());

        const bool is_epi = (sg_id >= 16);
        const int epi_grp = (sg_id - 16) >> 3; // 0 for sg 16..23, 1 for sg 24..31

        auto run_window = [&](int w, int k_slot, Win& cur, const Win& nxt) {
            if (w >= n_windows) return;
            const int lds = w & 1;
            load_win(w + K_AHEAD, cur);
            const int t_end = min(K_W, T - w * K_W);
            for (int tl = 0; tl < t_end; ++tl) {
                const float4* q4 = s_qk[lds][0][tl];
                const float4* k4 = s_qk[lds][1][tl];
                const float decay = s_misc[lds][tl][3];
                float u = 0.0f, p = 0.0f;
                float4 kc[K_VEC];
                #pragma unroll
                for (int i = 0; i < K_VEC; ++i) {
                    const float4 qv = q4[i * K_LANES + segment];
                    kc[i]           = k4[i * K_LANES + segment];
                    s[i].x *= decay; s[i].y *= decay; s[i].z *= decay; s[i].w *= decay;
                    if (i == 0) {
                        u = s[i].x * kc[i].x;
                        p = s[i].x * qv.x;
                    } else {
                        u = __builtin_fmaf(s[i].x, kc[i].x, u);
                        p = __builtin_fmaf(s[i].x, qv.x,    p);
                    }
                    u = __builtin_fmaf(s[i].y, kc[i].y, u);
                    p = __builtin_fmaf(s[i].y, qv.y,    p);
                    u = __builtin_fmaf(s[i].z, kc[i].z, u);
                    p = __builtin_fmaf(s[i].z, qv.z,    p);
                    u = __builtin_fmaf(s[i].w, kc[i].w, u);
                    p = __builtin_fmaf(s[i].w, qv.w,    p);
                }
                u += sycl::permute_group_by_xor(sg, u, 1u);
                u += sycl::permute_group_by_xor(sg, u, 2u);
                p += sycl::permute_group_by_xor(sg, p, 1u);
                p += sycl::permute_group_by_xor(sg, p, 2u);

                const float inv_k = s_misc[lds][tl][0];
                const float q_sc  = s_misc[lds][tl][1];
                const float kq    = s_misc[lds][tl][2];
                const float beta  = s_misc[lds][tl][4];
                const float vv    = reinterpret_cast<const float*>(s_v[lds][tl])[row];
                const float delta = __builtin_fmaf(-u, inv_k, vv) * beta;
                const float upd   = delta * inv_k;
                if (segment == 0) s_o[lds][tl][row] = __builtin_fmaf(kq, upd, p) * q_sc;
                #pragma unroll
                for (int i = 0; i < K_VEC; ++i) {
                    s[i].x = __builtin_fmaf(upd, kc[i].x, s[i].x);
                    s[i].y = __builtin_fmaf(upd, kc[i].y, s[i].y);
                    s[i].z = __builtin_fmaf(upd, kc[i].z, s[i].z);
                    s[i].w = __builtin_fmaf(upd, kc[i].w, s[i].w);
                }
            }
            if (w + 1 < n_windows) commit_win(nxt, lds ^ 1, (k_slot + 1) % 3);
            sycl::group_barrier(it.get_group());
            if (is_epi && epi_grp == lds) run_epilogue(w, k_slot);
        };

        for (int w = 0; w < n_windows; w += K_AHEAD) {
            run_window(w,     0, r0, r1);
            run_window(w + 1, 1, r1, r2);
            run_window(w + 2, 2, r2, r0);
        }

        {
            float4* st4 = reinterpret_cast<float4*>(S_gmem + size_t(row) * D);
            #pragma unroll
            for (int i = 0; i < K_VEC; ++i) st4[vec0 + i] = s[i];
        }
    });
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
    float u[4];
};

inline void k_mtp_pick_and_embed(sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* topk_val, const int32_t* topk_idx,
    const MtpChainParams* params, int step,
    int32_t* out_picked,
    const uint8_t* draft_tok_emb, uint32_t emb_type, size_t emb_row_bytes,
    float* out_emb, int n_embd)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

    int b = blockIdx.x;
    int tid = threadIdx.x;
    auto& smem_picked = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t>(_it.get_group());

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
        // 4 threads per 32-elem block (256 threads cover 64 blocks = 2048 floats in 1 pass)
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
        // GGML_Q8_0: 34 bytes per 32-elem block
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

    });
}

// ============================================================================
// Native DFlash2 Parallel Block-Diffusion Drafter Kernels (SYCL, exact FP32/BF16)
// ============================================================================

inline float dflash_bf16_to_f32(uint16_t b) {
    return __uint_as_float(uint32_t(b) << 16);
}

inline uint16_t dflash_f32_to_bf16(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}

inline void k_dflash_capture_aux(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* src, float* dst,
    int T, int H, int n_slots, int slot_idx)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int c = blockIdx.x * blockDim.x + threadIdx.x;
        int t = blockIdx.y;
        if (c < H && t < T) {
            dst[(size_t(t) * n_slots + slot_idx) * H + c] = src[size_t(t) * H + c];
        }
    });
}

inline void k_dflash_rmsnorm_f32(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* x, const float* w, float* y, int T, int H, float eps)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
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
    });
}

inline void k_dflash_ctx_kv_store(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* k_in, const float* v_in, const float* k_norm_w,
    uint16_t* k_cache, uint16_t* v_cache,
    int pos0, int N, int n_kv_heads, int head_dim, int swa_window,
    float eps, float rope_theta)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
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
        float inv_freq = powf(rope_theta, -2.0f * float(i) / float(head_dim));
        float ang = float(pos) * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        float rk0 = k0 * c - k1 * s;
        float rk1 = k1 * c + k0 * s;

        int slot = pos % swa_window;
        size_t out_off = (size_t(slot) * n_kv_heads + h) * head_dim;
        k_cache[out_off + i]          = dflash_f32_to_bf16(rk0);
        k_cache[out_off + i + half_d] = dflash_f32_to_bf16(rk1);
        v_cache[out_off + i]          = dflash_f32_to_bf16(vr[i]);
        v_cache[out_off + i + half_d] = dflash_f32_to_bf16(vr[i + half_d]);
    });
}

inline void k_dflash_block_qk_norm_rope(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    float* q_buf, float* k_buf,
    const float* q_norm_w, const float* k_norm_w,
    const int32_t* d_pos0, int B, int n_q_heads, int n_kv_heads, int head_dim,
    float eps, float rope_theta)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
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
        float inv_freq = powf(rope_theta, -2.0f * float(i) / float(head_dim));
        float ang = float(pos) * inv_freq;
        float c = cosf(ang);
        float s = sinf(ang);
        row[i]          = x0 * c - x1 * s;
        row[i + half_d] = x1 * c + x0 * s;
    });
}

inline void k_dflash_conv_prepare(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* coeff, const float* x, const float* base0, float* y,
    int B, int H, int taps, int G)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
                d0 = dflash_bf16_to_f32(dflash_f32_to_bf16(d0));
                float coef = base0[size_t(j) * H + c] + d0;
                acc += coef * x[size_t(t - j) * H + c];
            }
        }
        y[size_t(t) * H + c] = dflash_bf16_to_f32(dflash_f32_to_bf16(acc));
    });
}

inline void k_dflash_conv_finish_add_rmsnorm(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* x, const float* coeff, const float* base1,
    const float* residual, const float* norm_w,
    float* y_norm, float* res_out,
    int B, int H, int taps, int G, float eps)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int t = blockIdx.x;
        if (t >= B) return;
        int tid = threadIdx.x;
        int wave = tid >> 5, lane = tid & 31;
        int gs = H / G;
        int nc = 2 * taps * G;

        float s_reg[16];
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
        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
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
    });
}

inline void k_dflash_attn_causal_swa(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* q_buf, const uint16_t* k_cache, const uint16_t* v_cache,
    const float* k_blk, const float* v_blk, float* out_buf,
    const int32_t* d_ctx_len, int B, int n_q_heads, int n_kv_heads, int swa_window)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int qh = blockIdx.x;
        int t  = blockIdx.y;
        if (qh >= n_q_heads || t >= B) return;

        int ctx_len = d_ctx_len[0];
        int kvh = qh / (n_q_heads / n_kv_heads);
        int tid = threadIdx.x;
        int wave = tid >> 5;
        int lane = tid & 31;
        int d0 = lane * 4;
        const float scale = 0.08838834764831845f;

        const float* qr = q_buf + (size_t(t) * n_q_heads + qh) * 128 + d0;
        float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];

        int q_pos = ctx_len + t;
        int c_start = q_pos - swa_window + 1;
        if (c_start < 0) c_start = 0;
        int n_ctx = ctx_len - c_start;
        if (n_ctx < 0) n_ctx = 0;
        int n_blk = t + 1;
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
                uint2 kv = *reinterpret_cast<const uint2*>(k_cache + off);
                uint2 vv = *reinterpret_cast<const uint2*>(v_cache + off);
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

        auto& smem_m = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto& smem_l = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto& smem_o = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][128]>(_it.get_group());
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
    });
}

inline void k_dflash_swiglu(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    const float* gate, const float* up, float* out, int n)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int i = blockIdx.x * blockDim.x + threadIdx.x;
        if (i < n) {
            float g = gate[i];
            out[i] = (g / (1.0f + expf(-g))) * up[i];
        }
    });
}

inline void k_repack_bf16_to_halo_q8_0(
    sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint16_t* src, uint8_t* dst, size_t dst_rb, int K, int N)
{
    sycl_launch_sg32(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
    });
}

} // namespace halo
