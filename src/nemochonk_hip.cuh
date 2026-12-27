#pragma once
// ============================================================================
// Helios Native HIP Engine for Mistral 5 Nano / NemoChonk (95B-A7B + MTP)
// - 40L Hybrid: 32L Rank-3 Gated Delta Product (h=24, d=128, v=64, r=3)
//               + 8L NoPE MQA (16Q / 1KV, hd=256) w/ Lightning Indexer (top-2048)
// - Static 3-Stream Hyper-Connections (hc=3)
// - 28L Latent 512-Expert Native MXFP4 MoE (top-10 + shared, ReLU-tanh-16^2)
//   + 4L Dense ReLU^2 FFN
// - Native MTP Layer (blk.40) for Speculative Decoding w/ Exact GDP State Rollback
// - HIP Graph Capture for T=1 Decode & T=2 MTP Verify
// ============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.hpp"
#include "kernels.cuh"
#include "tokenizer.hpp"
#include "server.hpp"
#include "sampling_utils.hpp"
#include "json_schema_constraint.hpp"
#include "speculative_policy.hpp"

namespace halo {

#ifndef HELIOS_NC_HIP_CHECK
#define HELIOS_NC_HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "[helios-nemochonk] HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)
#endif

namespace nemochonk {

// Portable 2-instruction BF16 helpers (exact FP32 exponent range +-3.4e38, 2x less HC stream DRAM!)
__device__ __forceinline__ float bf16_to_f32(uint16_t h) {
    return __uint_as_float(uint32_t(h) << 16);
}
__device__ __forceinline__ uint16_t f32_to_bf16_rn(float f) {
    uint32_t u = __float_as_uint(f);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return uint16_t(u >> 16);
}
__device__ __forceinline__ float4 bf16x4_to_f32x4(uint2 v) {
    return make_float4(
        __uint_as_float((v.x & 0xFFFFu) << 16),
        __uint_as_float(v.x & 0xFFFF0000u),
        __uint_as_float((v.y & 0xFFFFu) << 16),
        __uint_as_float(v.y & 0xFFFF0000u));
}
__device__ __forceinline__ uint2 f32x4_to_bf16x4(float4 f) {
    uint32_t lo = uint32_t(f32_to_bf16_rn(f.x)) | (uint32_t(f32_to_bf16_rn(f.y)) << 16);
    uint32_t hi = uint32_t(f32_to_bf16_rn(f.z)) | (uint32_t(f32_to_bf16_rn(f.w)) << 16);
    return make_uint2(lo, hi);
}

// Gather T embeddings from HALO_Q8_0 or HALO_Q4_1 into [T, D] and optionally init SoA 3-stream BF16 HC [T, 3, D]!
// Grid: T, Block: 256.
__global__ void k_nc_gather_embd(
    const uint8_t* __restrict__ tok_embd, uint32_t type, size_t rb,
    const int32_t* __restrict__ d_toks,
    float* __restrict__ out_1d,        // optional [T, D]
    uint16_t* __restrict__ out_streams,// optional [T, 3, D] BF16 (SoA coalesced!)
    int T, int D)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int32_t tok_id = d_toks[t];
    if (tok_id < 0) tok_id = 0;

    const uint8_t* row = tok_embd + size_t(tok_id) * rb;
    int nb = D >> 5;
    uint16_t* s0 = out_streams ? (out_streams + (size_t(t) * 3 + 0) * D) : nullptr;
    uint16_t* s1 = out_streams ? (out_streams + (size_t(t) * 3 + 1) * D) : nullptr;
    uint16_t* s2 = out_streams ? (out_streams + (size_t(t) * 3 + 2) * D) : nullptr;
    for (int c = tid; c < D; c += 256) {
        int b = c >> 5;
        int j = c & 31;
        float v = 0.0f;
        if (type == GGML_HALO_Q8_0) {
            const int8_t* qs = reinterpret_cast<const int8_t*>(row);
            const __half* ds = reinterpret_cast<const __half*>(row + size_t(nb) * 32);
            v = __half2float(ds[b]) * float(qs[c]);
        } else if (type == GGML_HALO_Q4_1) {
            const uint8_t* qs = row;
            const __half2* dm = reinterpret_cast<const __half2*>(row + size_t(nb) * 16);
            uint8_t qb = qs[(b << 4) + (j & 15)];
            int q = (j >= 16) ? (qb >> 4) : (qb & 0xF);
            float2 dmf = __half22float2(dm[b]);
            v = dmf.x * float(q) + dmf.y;
        }
        if (out_1d) out_1d[size_t(t) * D + c] = v;
        if (s0) { uint16_t hb = f32_to_bf16_rn(v); s0[c] = hb; s1[c] = hb; s2[c] = hb; }
    }
}

// Static 3-stream BF16 Hyper-Connection Read + RMSNorm + optional Q8_1 quantization!
// SoA streams layout: [T, 3, D] BF16 -> 100% coalesced uint2 loads (2x less DRAM)!
// Grid: T, Block: 256.
__global__ void k_nc_hc_read_norm(
    const uint16_t* __restrict__ streams,
    const float* __restrict__ hc_read_w, // [3]
    const float* __restrict__ norm_w,    // [D]
    float* __restrict__ out_f32,
    block_q8_1_act* __restrict__ out_q8,
    int T, int D, float eps,
    float* __restrict__ out_raw = nullptr)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    float w0 = hc_read_w[0], w1 = hc_read_w[1], w2 = hc_read_w[2];
    const uint16_t* s0 = streams + (size_t(t) * 3 + 0) * D;
    const uint16_t* s1 = streams + (size_t(t) * 3 + 1) * D;
    const uint16_t* s2 = streams + (size_t(t) * 3 + 2) * D;

    int d4 = D >> 2;
    const uint2* s0_4 = reinterpret_cast<const uint2*>(s0);
    const uint2* s1_4 = reinterpret_cast<const uint2*>(s1);
    const uint2* s2_4 = reinterpret_cast<const uint2*>(s2);
    float ss = 0.0f;
    for (int i = tid; i < d4; i += 256) {
        float4 a = bf16x4_to_f32x4(s0_4[i]), b = bf16x4_to_f32x4(s1_4[i]), c = bf16x4_to_f32x4(s2_4[i]);
        float vx = w0 * a.x + w1 * b.x + w2 * c.x;
        float vy = w0 * a.y + w1 * b.y + w2 * c.y;
        float vz = w0 * a.z + w1 * b.z + w2 * c.z;
        float vw = w0 * a.w + w1 * b.w + w2 * c.w;
        ss += vx * vx + vy * vy + vz * vz + vw * vw;
    }
    ss = warp_sum32(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    int nb = D >> 5;
    float* yr = out_f32 + size_t(t) * D;
    float* rr = out_raw ? (out_raw + size_t(t) * D) : nullptr;
    block_q8_1_act* qr = out_q8 ? (out_q8 + size_t(t) * nb) : nullptr;
    if (!qr) {
        float4* y4 = reinterpret_cast<float4*>(yr);
        float4* r4 = rr ? reinterpret_cast<float4*>(rr) : nullptr;
        const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
        for (int i = tid; i < d4; i += 256) {
            float4 a = bf16x4_to_f32x4(s0_4[i]), b = bf16x4_to_f32x4(s1_4[i]), c = bf16x4_to_f32x4(s2_4[i]);
            float4 nw = nw4[i];
            float4 raw = make_float4(
                w0 * a.x + w1 * b.x + w2 * c.x,
                w0 * a.y + w1 * b.y + w2 * c.y,
                w0 * a.z + w1 * b.z + w2 * c.z,
                w0 * a.w + w1 * b.w + w2 * c.w);
            if (r4) r4[i] = raw;
            y4[i] = make_float4(raw.x * inv * nw.x, raw.y * inv * nw.y, raw.z * inv * nw.z, raw.w * inv * nw.w);
        }
    } else {
        for (int b = wave; b < nb; b += 8) {
            int c = (b << 5) + lane;
            float raw = w0 * bf16_to_f32(s0[c]) + w1 * bf16_to_f32(s1[c]) + w2 * bf16_to_f32(s2[c]);
            if (rr) rr[c] = raw;
            float v = raw * inv * norm_w[c];
            yr[c] = v;
            store_q8_1_lane(qr[b], v, lane);
        }
    }
}

// Static 3-stream BF16 Hyper-Connection Write (SoA [T, 3, D], 100% coalesced uint2!):
// Grid: dim3(((D / 4) + 255) / 256, T), Block: 256.
__global__ void k_nc_hc_write(
    uint16_t* __restrict__ streams,      // [T, 3, D] BF16
    const float* __restrict__ hc_mix,    // [3, 3]
    const float* __restrict__ hc_write,  // [3]
    const float* __restrict__ update,    // [T, D]
    int T, int D)
{
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    int d4 = D >> 2;
    if (i4 >= d4 || t >= T) return;
    uint2* s0 = reinterpret_cast<uint2*>(streams + (size_t(t) * 3 + 0) * D);
    uint2* s1 = reinterpret_cast<uint2*>(streams + (size_t(t) * 3 + 1) * D);
    uint2* s2 = reinterpret_cast<uint2*>(streams + (size_t(t) * 3 + 2) * D);
    float4 a = bf16x4_to_f32x4(s0[i4]), b = bf16x4_to_f32x4(s1[i4]), c = bf16x4_to_f32x4(s2[i4]);
    float4 u = reinterpret_cast<const float4*>(update + size_t(t) * D)[i4];
    float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2], w0 = hc_write[0];
    float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5], w1 = hc_write[1];
    float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8], w2 = hc_write[2];
    s0[i4] = f32x4_to_bf16x4(make_float4(m00*a.x + m01*b.x + m02*c.x + w0*u.x, m00*a.y + m01*b.y + m02*c.y + w0*u.y,
                                         m00*a.z + m01*b.z + m02*c.z + w0*u.z, m00*a.w + m01*b.w + m02*c.w + w0*u.w));
    s1[i4] = f32x4_to_bf16x4(make_float4(m10*a.x + m11*b.x + m12*c.x + w1*u.x, m10*a.y + m11*b.y + m12*c.y + w1*u.y,
                                         m10*a.z + m11*b.z + m12*c.z + w1*u.z, m10*a.w + m11*b.w + m12*c.w + w1*u.w));
    s2[i4] = f32x4_to_bf16x4(make_float4(m20*a.x + m21*b.x + m22*c.x + w2*u.x, m20*a.y + m21*b.y + m22*c.y + w2*u.y,
                                         m20*a.z + m21*b.z + m22*c.z + w2*u.z, m20*a.w + m21*b.w + m22*c.w + w2*u.w));
}

// Fused BF16 HC Write (+ optional u1+u2 add) + Next HC Read/RMSNorm (+ optional MoE shortcut Read/RMSNorm + Q8_1)!
// Cuts HC DRAM traffic 3.5x (BF16 streams + zero re-reads) & eliminates ~108 launches on decode!
// Grid: T, Block: 256 (supports D <= 4096; Q8_1 path uses 12 KB LDS for D <= 3072).
__global__ void k_nc_hc_write_read_norm(
    uint16_t* __restrict__ streams,       // [T, 3, D] BF16
    const float* __restrict__ hc_mix,     // [3, 3]
    const float* __restrict__ hc_write,   // [3]
    const float* __restrict__ u1,         // [T, D]
    const float* __restrict__ u2,         // optional [T, D] (fused MoE sh_out + lat_up_out!)
    const float* __restrict__ rw1,        // [3] next primary hc_read
    const float* __restrict__ nw1,        // [D] next primary norm
    float* __restrict__ out1_f32,         // [T, D]
    block_q8_1_act* __restrict__ out1_q8, // optional [T, D/32]
    float* __restrict__ out1_raw,         // optional [T, D] (unnormalized hc_head_read)
    const float* __restrict__ rw2,        // optional [3] next hc_moe_read
    const float* __restrict__ nw2,        // optional [D] next ffn_pre_exp_norm
    float* __restrict__ out2_f32,         // optional [T, D]
    block_q8_1_act* __restrict__ out2_q8, // optional [T, D/32]
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    int d4 = D >> 2;

    float m00 = hc_mix[0], m01 = hc_mix[1], m02 = hc_mix[2], w0 = hc_write[0];
    float m10 = hc_mix[3], m11 = hc_mix[4], m12 = hc_mix[5], w1 = hc_write[1];
    float m20 = hc_mix[6], m21 = hc_mix[7], m22 = hc_mix[8], w2 = hc_write[2];
    float r10 = rw1[0], r11 = rw1[1], r12 = rw1[2];
    bool has2 = (rw2 != nullptr && out2_f32 != nullptr);
    float r20 = has2 ? rw2[0] : 0.0f;
    float r21 = has2 ? rw2[1] : 0.0f;
    float r22 = has2 ? rw2[2] : 0.0f;

    uint2* s0_4 = reinterpret_cast<uint2*>(streams + (size_t(t) * 3 + 0) * D);
    uint2* s1_4 = reinterpret_cast<uint2*>(streams + (size_t(t) * 3 + 1) * D);
    uint2* s2_4 = reinterpret_cast<uint2*>(streams + (size_t(t) * 3 + 2) * D);
    const float4* u1_4 = reinterpret_cast<const float4*>(u1 + size_t(t) * D);
    const float4* u2_4 = u2 ? reinterpret_cast<const float4*>(u2 + size_t(t) * D) : nullptr;

    float4 raw1[4], raw2[4];
    float ss1 = 0.0f, ss2 = 0.0f;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * 256;
        if (i < d4) {
            float4 a = bf16x4_to_f32x4(s0_4[i]), b = bf16x4_to_f32x4(s1_4[i]), c = bf16x4_to_f32x4(s2_4[i]);
            float4 u = u1_4[i];
            if (u2_4) {
                float4 v = u2_4[i];
                u.x += v.x; u.y += v.y; u.z += v.z; u.w += v.w;
            }
            float4 ns0 = make_float4(m00*a.x + m01*b.x + m02*c.x + w0*u.x, m00*a.y + m01*b.y + m02*c.y + w0*u.y,
                                     m00*a.z + m01*b.z + m02*c.z + w0*u.z, m00*a.w + m01*b.w + m02*c.w + w0*u.w);
            float4 ns1 = make_float4(m10*a.x + m11*b.x + m12*c.x + w1*u.x, m10*a.y + m11*b.y + m12*c.y + w1*u.y,
                                     m10*a.z + m11*b.z + m12*c.z + w1*u.z, m10*a.w + m11*b.w + m12*c.w + w1*u.w);
            float4 ns2 = make_float4(m20*a.x + m21*b.x + m22*c.x + w2*u.x, m20*a.y + m21*b.y + m22*c.y + w2*u.y,
                                     m20*a.z + m21*b.z + m22*c.z + w2*u.z, m20*a.w + m21*b.w + m22*c.w + w2*u.w);
            s0_4[i] = f32x4_to_bf16x4(ns0); s1_4[i] = f32x4_to_bf16x4(ns1); s2_4[i] = f32x4_to_bf16x4(ns2);

            float4 q1 = make_float4(r10*ns0.x + r11*ns1.x + r12*ns2.x, r10*ns0.y + r11*ns1.y + r12*ns2.y,
                                    r10*ns0.z + r11*ns1.z + r12*ns2.z, r10*ns0.w + r11*ns1.w + r12*ns2.w);
            raw1[k] = q1;
            ss1 += q1.x*q1.x + q1.y*q1.y + q1.z*q1.z + q1.w*q1.w;
            if (has2) {
                float4 q2 = make_float4(r20*ns0.x + r21*ns1.x + r22*ns2.x, r20*ns0.y + r21*ns1.y + r22*ns2.y,
                                        r20*ns0.z + r21*ns1.z + r22*ns2.z, r20*ns0.w + r21*ns1.w + r22*ns2.w);
                raw2[k] = q2;
                ss2 += q2.x*q2.x + q2.y*q2.y + q2.z*q2.z + q2.w*q2.w;
            }
        }
    }

    ss1 = warp_sum32(ss1);
    if (has2) ss2 = warp_sum32(ss2);
    __shared__ float sm1[8], sm2[8];
    __shared__ float s_tmp[3072];
    if (lane == 0) { sm1[wave] = ss1; if (has2) sm2[wave] = ss2; }
    __syncthreads();
    if (tid == 0) {
        float t1 = 0.0f, t2 = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) { t1 += sm1[w]; if (has2) t2 += sm2[w]; }
        sm1[0] = rsqrtf(t1 / float(D) + eps);
        if (has2) sm2[0] = rsqrtf(t2 / float(D) + eps);
    }
    __syncthreads();
    float inv1 = sm1[0];
    float inv2 = has2 ? sm2[0] : 0.0f;

    const float4* nw1_4 = reinterpret_cast<const float4*>(nw1);
    float4* y1_4 = reinterpret_cast<float4*>(out1_f32 + size_t(t) * D);
    float4* r1_4 = out1_raw ? reinterpret_cast<float4*>(out1_raw + size_t(t) * D) : nullptr;
    float4* st_4 = reinterpret_cast<float4*>(s_tmp);
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int i = tid + k * 256;
        if (i < d4) {
            if (r1_4) r1_4[i] = raw1[k];
            float4 nw = nw1_4[i];
            float4 y = make_float4(raw1[k].x * inv1 * nw.x, raw1[k].y * inv1 * nw.y,
                                   raw1[k].z * inv1 * nw.z, raw1[k].w * inv1 * nw.w);
            y1_4[i] = y;
            if (out1_q8) st_4[i] = y;
        }
    }
    int nb = D >> 5;
    if (out1_q8) {
        __syncthreads();
        block_q8_1_act* qr1 = out1_q8 + size_t(t) * nb;
        for (int b = wave; b < nb; b += 8) {
            store_q8_1_lane(qr1[b], s_tmp[(b << 5) + lane], lane);
        }
        if (has2 && out2_q8) __syncthreads();
    }
    if (has2) {
        const float4* nw2_4 = reinterpret_cast<const float4*>(nw2);
        float4* y2_4 = reinterpret_cast<float4*>(out2_f32 + size_t(t) * D);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            int i = tid + k * 256;
            if (i < d4) {
                float4 nw = nw2_4[i];
                float4 y = make_float4(raw2[k].x * inv2 * nw.x, raw2[k].y * inv2 * nw.y,
                                       raw2[k].z * inv2 * nw.z, raw2[k].w * inv2 * nw.w);
                y2_4[i] = y;
                if (out2_q8) st_4[i] = y;
            }
        }
        if (out2_q8) {
            __syncthreads();
            block_q8_1_act* qr2 = out2_q8 + size_t(t) * nb;
            for (int b = wave; b < nb; b += 8) {
                store_q8_1_lane(qr2[b], s_tmp[(b << 5) + lane], lane);
            }
        }
    }
}

// Fused FP16 ReLU-tanh-16^2 + Q8 tile64 quantizer for W4A8 INT8-WMMA!
// Eliminates F32 mid-buffer write + read-modify-write + second quantize pass (6.8x less DRAM!).
// Grid: dim3(K / 64, (T + 15) / 16), Block: 64.
__global__ void k_nc_relu_clamp_sqr_fp16_to_q8_tile64(
    const __half* __restrict__ X_fp16,
    uint8_t* __restrict__ out,
    int T, int K, float clamp_lim)
{
    int tid = threadIdx.x;
    int tt  = blockIdx.y;
    int kb  = blockIdx.x;
    int nb  = K >> 6;
    if (kb >= nb) return;

    int tl = tid >> 2;
    int q  = tid & 3;
    uint8_t* tp = out + (size_t(tt) * size_t(nb) + size_t(kb)) * 1152;

    int tok = tt * 16 + tl;
    float f[16];
    float mx = 0.0f, sx = 0.0f;
    if (tok < T) {
        const uint4* src = reinterpret_cast<const uint4*>(X_fp16 + size_t(tok) * K + kb * 64 + q * 16);
        uint4 u0 = src[0], u1 = src[1];
        __half2 h[8];
        memcpy(&h[0], &u0, 16);
        memcpy(&h[4], &u1, 16);
        const float inv_lim = (clamp_lim > 0.0f) ? (1.0f / clamp_lim) : 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 p = __half22float2(h[i]);
            float y0 = (clamp_lim > 0.0f) ? (clamp_lim * tanhf(p.x * inv_lim)) : p.x;
            float y1 = (clamp_lim > 0.0f) ? (clamp_lim * tanhf(p.y * inv_lim)) : p.y;
            float v0 = (y0 > 0.0f) ? (y0 * y0) : 0.0f;
            float v1 = (y1 > 0.0f) ? (y1 * y1) : 0.0f;
            f[2 * i + 0] = v0;
            f[2 * i + 1] = v1;
            mx = fmaxf(mx, fmaxf(v0, v1));
            sx += v0 + v1;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }

    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1));
    sx += wmma_xor_lane_f(sx, 1);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 2));
    sx += wmma_xor_lane_f(sx, 2);

    float dx    = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + 1024)[tl]      = dx;
        reinterpret_cast<float*>(tp + 1024 + 64)[tl] = sx;
    }
}

// Direct F32-input x F16-weight WMMA GEMM (32x64 tile, 6.9 KB LDS) for gdp_ab (N=96) & router (N=512)!
// Eliminates ALL k_f32_to_fp16 & rocBLAS launches on prefill!
// Grid: dim3((N + 31) / 32, (T + 63) / 64), Block: 128 (4 waves).
__global__ void __launch_bounds__(128, 4) k_nc_gemm_f16_in_f32_wmma(
    const __half* __restrict__ W,
    const float* __restrict__ X,
    float* __restrict__ Y_a,
    float* __restrict__ Y_b, // optional split output for fused gdp_alpha(24) + gdp_beta(72)
    int split_n,
    int K, int N, int T)
{
    int bn = blockIdx.x << 5; // 32 rows
    int bt = blockIdx.y << 6; // 64 tokens
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int ln15 = lane & 15, hi = lane >> 4;
    int wn = wave >> 1; // 0..1 (16 rows each)
    int wt = wave & 1;  // 0..1 (32 tokens each -> 2 16x16 tiles)

    __shared__ __half sW[32][36]; // 2,304 B
    __shared__ __half sX[64][36]; // 4,608 B -> 6.9 KB

    f32x8 acc0 = {}, acc1 = {};
    int wr = tid >> 2, wc = (tid & 3) * 8;   // 32 rows x 4 uint4 = 128 threads
    int xr = tid >> 1, xc = (tid & 1) * 16;  // 64 toks x 2 chunks of 16 floats = 128 threads

    for (int k0 = 0; k0 < K; k0 += 32) {
        if (bn + wr < N) {
            *reinterpret_cast<uint4*>(&sW[wr][wc]) =
                *reinterpret_cast<const uint4*>(W + size_t(bn + wr) * K + k0 + wc);
        } else {
            *reinterpret_cast<uint4*>(&sW[wr][wc]) = make_uint4(0, 0, 0, 0);
        }
        if (bt + xr < T) {
            const float4* xs = reinterpret_cast<const float4*>(X + size_t(bt + xr) * K + k0 + xc);
            __half2* xd = reinterpret_cast<__half2*>(&sX[xr][xc]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 v = xs[i];
                xd[2 * i + 0] = __floats2half2_rn(v.x, v.y);
                xd[2 * i + 1] = __floats2half2_rn(v.z, v.w);
            }
        } else {
            uint4* xd = reinterpret_cast<uint4*>(&sX[xr][xc]);
            xd[0] = make_uint4(0, 0, 0, 0);
            xd[1] = make_uint4(0, 0, 0, 0);
        }
        __syncthreads();
        #pragma unroll
        for (int dk = 0; dk < 32; dk += 16) {
            f16x16 a  = lds_load_f16x16(&sW[wn * 16 + ln15][dk]);
            f16x16 b0 = lds_load_f16x16(&sX[wt * 32 + ln15][dk]);
            f16x16 b1 = lds_load_f16x16(&sX[wt * 32 + 16 + ln15][dk]);
            acc0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, acc0);
            acc1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, acc1);
        }
        __syncthreads();
    }

    int t0 = bt + wt * 32 + ln15;
    int t1 = t0 + 16;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = bn + wn * 16 + 2 * i + hi;
        if (r < N) {
            if (!Y_b) {
                if (t0 < T) Y_a[size_t(t0) * N + r] = acc0[i];
                if (t1 < T) Y_a[size_t(t1) * N + r] = acc1[i];
            } else if (r < split_n) {
                if (t0 < T) Y_a[size_t(t0) * split_n + r] = acc0[i];
                if (t1 < T) Y_a[size_t(t1) * split_n + r] = acc1[i];
            } else {
                int nb_n = N - split_n;
                if (t0 < T) Y_b[size_t(t0) * nb_n + (r - split_n)] = acc0[i];
                if (t1 < T) Y_b[size_t(t1) * nb_n + (r - split_n)] = acc1[i];
            }
        }
    }
}

// Fused F16 GEMV for gdp_alpha (24) + gdp_beta (72) on decode T=1..MAX_VERIFY (1 launch instead of 2!)
template<int MT>
__global__ void k_nc_gemv_f16_ab_mt(
    const __half* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y_a, float* __restrict__ Y_b,
    int K, int T)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    if (row0 >= 96) return;
    int n8 = K >> 3;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + size_t(row0) * K);
    const uint4* w1 = reinterpret_cast<const uint4*>(W + size_t(row0 + 1) * K);
    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    for (int i = lane; i < n8; i += 32) {
        uint4 u0 = w0[i], u1 = w1[i];
        __half2 h0[4], h1[4];
        memcpy(h0, &u0, 16); memcpy(h1, &u1, 16);
        float2 f00 = __half22float2(h0[0]), f01 = __half22float2(h0[1]), f02 = __half22float2(h0[2]), f03 = __half22float2(h0[3]);
        float2 f10 = __half22float2(h1[0]), f11 = __half22float2(h1[1]), f12 = __half22float2(h1[2]), f13 = __half22float2(h1[3]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const float4* xp = reinterpret_cast<const float4*>(X + size_t(m) * K + i * 8);
            float4 b0 = xp[0], b1 = xp[1];
            a0[m] += f00.x*b0.x + f00.y*b0.y + f01.x*b0.z + f01.y*b0.w + f02.x*b1.x + f02.y*b1.y + f03.x*b1.z + f03.y*b1.w;
            a1[m] += f10.x*b0.x + f10.y*b0.y + f11.x*b0.z + f11.y*b0.w + f12.x*b1.x + f12.y*b1.y + f13.x*b1.z + f13.y*b1.w;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = warp_sum32(a0[m]); a1[m] = warp_sum32(a1[m]); }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            if (row0 < 24) {
                Y_a[size_t(m) * 24 + row0]     = a0[m];
                Y_a[size_t(m) * 24 + row0 + 1] = a1[m];
            } else {
                Y_b[size_t(m) * 72 + (row0 - 24)]     = a0[m];
                Y_b[size_t(m) * 72 + (row0 - 24) + 1] = a1[m];
            }
        }
    }
}

// Direct F32 -> Q8 tile64 quantizer for W4A8 INT8-WMMA (eliminates F32->FP16 roundtrip!)
// Grid: dim3(K / 64, (T + 15) / 16), Block: 64.
__global__ void k_nc_quantize_f32_to_q8_tile64(
    const float* __restrict__ X,
    uint8_t* __restrict__ out,
    int T, int K)
{
    int tid = threadIdx.x; // 64 threads
    int tt  = blockIdx.y;
    int kb  = blockIdx.x;
    int nb  = K >> 6;
    if (kb >= nb) return;

    int tl = tid >> 2; // 0..15
    int q  = tid & 3;  // 0..3 (16 elements per thread)
    uint8_t* tp = out + (size_t(tt) * size_t(nb) + size_t(kb)) * 1152;

    int tok = tt * 16 + tl;
    float f[16];
    float mx = 0.0f, sx = 0.0f;
    if (tok < T) {
        const float4* src = reinterpret_cast<const float4*>(X + size_t(tok) * K + kb * 64 + q * 16);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 v = src[i];
            f[4 * i + 0] = v.x; f[4 * i + 1] = v.y; f[4 * i + 2] = v.z; f[4 * i + 3] = v.w;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
            sx += v.x + v.y + v.z + v.w;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }

    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1));
    sx += wmma_xor_lane_f(sx, 1);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 2));
    sx += wmma_xor_lane_f(sx, 2);

    float dx    = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + 1024)[tl]      = dx;
        reinterpret_cast<float*>(tp + 1024 + 64)[tl] = sx;
    }
}

// Fast 2-row/wave F16 GEMV for MoE Router (N=512, K=3072 -> 2x less DRAM than F32!)
template<int MT>
__global__ void k_nc_gemv_f16_2row_mt(
    const __half* __restrict__ W, const float* __restrict__ X,
    float* __restrict__ Y, int K, int N, int T)
{
    int wave = threadIdx.x >> 5, lane = threadIdx.x & 31;
    int row0 = (blockIdx.x << 3) + (wave << 1);
    if (row0 >= N) return;
    bool has1 = (row0 + 1 < N);
    int n8 = K >> 3;
    const uint4* w0 = reinterpret_cast<const uint4*>(W + size_t(row0) * K);
    const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(W + size_t(row0 + 1) * K) : w0;
    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }
    for (int i = lane; i < n8; i += 32) {
        uint4 u0 = w0[i], u1 = w1[i];
        __half2 h0[4], h1[4];
        memcpy(h0, &u0, 16); memcpy(h1, &u1, 16);
        float2 f00 = __half22float2(h0[0]), f01 = __half22float2(h0[1]), f02 = __half22float2(h0[2]), f03 = __half22float2(h0[3]);
        float2 f10 = __half22float2(h1[0]), f11 = __half22float2(h1[1]), f12 = __half22float2(h1[2]), f13 = __half22float2(h1[3]);
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const float4* xp = reinterpret_cast<const float4*>(X + size_t(m) * K + i * 8);
            float4 b0 = xp[0], b1 = xp[1];
            a0[m] += f00.x*b0.x + f00.y*b0.y + f01.x*b0.z + f01.y*b0.w + f02.x*b1.x + f02.y*b1.y + f03.x*b1.z + f03.y*b1.w;
            a1[m] += f10.x*b0.x + f10.y*b0.y + f11.x*b0.z + f11.y*b0.w + f12.x*b1.x + f12.y*b1.y + f13.x*b1.z + f13.y*b1.w;
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = warp_sum32(a0[m]); a1[m] = warp_sum32(a1[m]); }
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            Y[size_t(m) * N + row0] = a0[m];
            if (has1) Y[size_t(m) * N + row0 + 1] = a1[m];
        }
    }
}

// RMSNorm + optional Q8_1 (for MTP & routed_norm)
// Grid: T, Block: 256.
__global__ void k_nc_rmsnorm_q8(
    const float* __restrict__ X, const float* __restrict__ W,
    float* __restrict__ Y, block_q8_1_act* __restrict__ Yq,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    const float* xr = X + size_t(t) * D;
    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) { float v = xr[c]; ss += v * v; }
    ss = warp_sum32(ss);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    int nb = D >> 5;
    float* yr = Y + size_t(t) * D;
    block_q8_1_act* qr = Yq ? (Yq + size_t(t) * nb) : nullptr;
    for (int b = wave; b < nb; b += 8) {
        int c = (b << 5) + lane;
        float v = xr[c] * inv * W[c];
        yr[c] = v;
        if (qr) store_q8_1_lane(qr[b], v, lane);
    }
}

// Standard LayerNorm (mean + var + weight + bias, eps=1e-6) for Lightning Indexer Q & K!
// Grid: T, Block: 256 (works for both D=128 and D=3072).
__global__ void k_nc_layernorm(
    const float* __restrict__ X,
    const float* __restrict__ W,
    const float* __restrict__ B,
    float* __restrict__ Y,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    const float* xr = X + size_t(t) * D;
    float* yr = Y + size_t(t) * D;

    float sum = 0.0f;
    for (int c = tid; c < D; c += 256) sum += xr[c];
    sum = warp_sum32(sum);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = tot / float(D);
    }
    __syncthreads();
    float mean = smem[0];

    float var = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float d = xr[c] - mean;
        var += d * d;
    }
    var = warp_sum32(var);
    if (lane == 0) smem[wave] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int c = tid; c < D; c += 256) {
        yr[c] = (xr[c] - mean) * inv * W[c] + B[c];
    }
}

// Quantize arbitrary [T, K] FP32 -> [T, K/32] Q8_1
__global__ void k_nc_quantize_q8(const float* __restrict__ X, block_q8_1_act* __restrict__ Xq, int T, int K) {
    int t = blockIdx.y;
    int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int nb = K >> 5;
    if (t >= T || b >= nb) return;
    store_q8_1_lane(Xq[size_t(t) * nb + b], X[size_t(t) * K + (b << 5) + lane], lane);
}

// ReLU-tanh-16 squared activation: y = (max(0, 16 * tanh(x / 16)))^2 (+ optional Q8_1)
__global__ void k_nc_relu_clamp_sqr_q8(
    const float* __restrict__ X,
    float* __restrict__ Y,
    block_q8_1_act* __restrict__ Yq,
    int T, int FF, float clamp_lim)
{
    int t = blockIdx.y;
    int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int nb = FF >> 5;
    if (t >= T || b >= nb) return;
    int col = (b << 5) + lane;
    float x = X[size_t(t) * FF + col];
    float y = (clamp_lim > 0.0f) ? (clamp_lim * tanhf(x / clamp_lim)) : x;
    float v = (y > 0.0f) ? (y * y) : 0.0f;
    Y[size_t(t) * FF + col] = v;
    if (Yq) store_q8_1_lane(Yq[size_t(t) * nb + b], v, lane);
}

// ============================================================================
// Rank-3 Gated Delta Product (GDP) Kernels (h=24, d=128, v=64, r=3, k_conv=4)
// ============================================================================

// Causal Conv1D (k=4) + SiLU over T tokens for all 16896 channels!
// qkv_raw layout: [T, C] where C = 16896 ([Q(3072) | K(9216) | V(4608)]).
// conv_state: [3, C] (oldest at 0, newest at 2).
// conv_w: [C, 4] (GGML ne[0]=4, ne[1]=16896 -> w[c*4 + j]).
// Also optionally saves snapshot of conv_state after token 0 for MTP rollback!
// Grid: (C + 255) / 256, Block: 256.
// When conv_snaps != nullptr, saves post-token-t conv state [3, C] into conv_snaps + t*(3*C) for t < max_snaps!
__global__ void k_nc_gdp_conv_silu(
    const float* __restrict__ qkv_raw, // [T, C]
    const float* __restrict__ conv_w,  // [C, 4]
    float* __restrict__ conv_state,    // [3, C]
    float* __restrict__ conv_snaps,    // optional [max_snaps, 3, C]
    float* __restrict__ mixed_out,     // [T, C]
    int T, int C, int max_snaps = 1)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float w0 = conv_w[size_t(c) * 4 + 0];
    float w1 = conv_w[size_t(c) * 4 + 1];
    float w2 = conv_w[size_t(c) * 4 + 2];
    float w3 = conv_w[size_t(c) * 4 + 3];

    float s0 = conv_state[0 * size_t(C) + c];
    float s1 = conv_state[1 * size_t(C) + c];
    float s2 = conv_state[2 * size_t(C) + c];

    for (int t = 0; t < T; ++t) {
        float x = qkv_raw[size_t(t) * C + c];
        float acc = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        mixed_out[size_t(t) * C + c] = acc / (1.0f + expf(-acc));
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (conv_snaps && t < max_snaps) {
            float* dst = conv_snaps + size_t(t) * 3 * size_t(C);
            dst[0 * size_t(C) + c] = s0;
            dst[1 * size_t(C) + c] = s1;
            dst[2 * size_t(C) + c] = s2;
        }
    }
    conv_state[0 * size_t(C) + c] = s0;
    conv_state[1 * size_t(C) + c] = s1;
    conv_state[2 * size_t(C) + c] = s2;
}

// L2-normalize Q (h=24, steps=1) and K (h=24, steps=3) in-place inside mixed[T, 16896] (eps=1e-6)!
// Total vectors per token: 24 + 72 = 96 vectors of length d=128.
// Grid: dim3(96, T), Block: 32 (1 warp, 4 dims/lane).
__global__ void k_nc_gdp_l2_norm(float* __restrict__ mixed, int T, int C) {
    int vec = blockIdx.x; // 0..95 (0..23 = Q, 24..95 = K)
    int t   = blockIdx.y;
    int lane = threadIdx.x;
    if (t >= T || vec >= 96) return;
    float* ptr = mixed + size_t(t) * C + size_t(vec) * 128 + lane * 4;
    float4 v = *reinterpret_cast<const float4*>(ptr);
    float ss = v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    ss = __shfl(warp_sum32(ss), 0, 32);
    float inv = rsqrtf(ss + 1e-6f);
    v.x *= inv; v.y *= inv; v.z *= inv; v.w *= inv;
    *reinterpret_cast<float4*>(ptr) = v;
}

// Rank-3 Gated Delta Product Recurrent Kernel!
// State per head: S[head, j=0..63, i=0..127] (row j = 128 floats, contiguous!).
// Grid: dim3(24, 16) -> 24 heads x 16 row-groups of 4 rows each = 384 CTAs!
// Block: 128 threads (4 waves x 32 lanes; each wave handles 1 row j of length 128 = 4 floats/lane in registers!).
// ENTIRE state stays in registers across all T tokens & all 3 Householder steps!!
__global__ void k_nc_gdp_recurrent(
    const float* __restrict__ mixed,      // [T, 16896] (Q[0..3072), K[3072..12288), V[12288..16896))
    const float* __restrict__ alpha_raw,  // [T, 24]
    const float* __restrict__ beta_raw,   // [T, 72]
    const float* __restrict__ ssm_a,      // [24]
    const float* __restrict__ ssm_dt_b,   // [24]
    const float* __restrict__ gate_raw,   // [T, 1536]
    float* __restrict__ state,            // [24, 64, 128]
    float* __restrict__ state_snaps,      // optional [max_snaps, 24, 64, 128]
    float* __restrict__ out_gated,        // [T, 24, 64] (already multiplied by silu(gate)!)
    int T, int max_snaps = 1)
{
    int head = blockIdx.x;                // 0..23
    int wave = threadIdx.x >> 5;          // 0..3
    int lane = threadIdx.x & 31;          // 0..31
    int j    = blockIdx.y * 4 + wave;     // 0..63
    if (head >= 24 || j >= 64) return;

    float* srow = state + (size_t(head) * 64 + j) * 128 + lane * 4;
    float4 sv = *reinterpret_cast<const float4*>(srow);
    float a_h = ssm_a[head];
    float dt_b = ssm_dt_b[head];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)
    constexpr size_t STATE_STRIDE = size_t(24) * 64 * 128;

    for (int t = 0; t < T; ++t) {
        const float* mrow = mixed + size_t(t) * 16896;
        // 1. Decay on step 0: g = softplus(alpha + dt_b) * ssm_a
        float z = alpha_raw[size_t(t) * 24 + head] + dt_b;
        float sp = (z > 20.0f) ? z : log1pf(expf(z));
        float dec = expf(sp * a_h);
        sv.x *= dec; sv.y *= dec; sv.z *= dec; sv.w *= dec;

        // 2. Three sequential rank-1 Householder delta updates
        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            const float* kptr = mrow + 3072 + size_t(r * 24 + head) * 128 + lane * 4;
            float4 kv = *reinterpret_cast<const float4*>(kptr);
            float pred = sv.x * kv.x + sv.y * kv.y + sv.z * kv.z + sv.w * kv.w;
            pred = __shfl(warp_sum32(pred), 0, 32);
            float v_val = mrow[12288 + size_t(r * 24 + head) * 64 + j];
            float b_raw = beta_raw[size_t(t) * 72 + r * 24 + head];
            float beta  = 1.0f / (1.0f + expf(-b_raw));
            float delta = (v_val - pred) * beta;
            sv.x += delta * kv.x;
            sv.y += delta * kv.y;
            sv.z += delta * kv.z;
            sv.w += delta * kv.w;
        }

        // 3. Read output with q * (1 / sqrt(128)) and apply silu(gate)
        const float* qptr = mrow + size_t(head) * 128 + lane * 4;
        float4 qv = *reinterpret_cast<const float4*>(qptr);
        float dot = sv.x * qv.x + sv.y * qv.y + sv.z * qv.z + sv.w * qv.w;
        dot = warp_sum32(dot);
        if (lane == 0) {
            float gv = gate_raw[size_t(t) * 1536 + head * 64 + j];
            float g_silu = gv / (1.0f + expf(-gv));
            out_gated[size_t(t) * 1536 + head * 64 + j] = (dot * scale) * g_silu;
        }

        if (state_snaps && t < max_snaps) {
            float* snap = state_snaps + size_t(t) * STATE_STRIDE + (size_t(head) * 64 + j) * 128 + lane * 4;
            *reinterpret_cast<float4*>(snap) = sv;
        }
    }
    *reinterpret_cast<float4*>(srow) = sv;
}

// Fused 2D Parallel Prefill Conv1D (k=4) + SiLU + L2-Norm(Q,K) reading FP16 qkv_raw -> FP16 mixed!
// Halves d_gdp_qkv DRAM traffic (8.8 GB -> 4.4 GB across 32 layers)!
// Grid: dim3(33, T), Block: 128.
__global__ void k_nc_gdp_conv_silu_l2_prefill_fp16(
    const __half* __restrict__ qkv_fp16,  // [T, 16896]
    const float* __restrict__ conv_w,     // [16896, 4]
    const float* __restrict__ conv_state, // [3, 16896]
    __half* __restrict__ mixed_fp16,      // [T, 16896]
    int T)
{
    constexpr int C = 16896;
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int vec  = blockIdx.x * 4 + wave; // 0..131
    int t    = blockIdx.y;
    if (vec >= 132 || t >= T) return;

    int c0 = vec * 128 + lane * 4;
    auto ld_h4 = [&](const __half* p) -> float4 {
        uint2 u = *reinterpret_cast<const uint2*>(p);
        __half2 h0, h1;
        memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };
    float4 x3 = ld_h4(qkv_fp16 + size_t(t) * C + c0);
    float4 x2 = (t >= 1) ? ld_h4(qkv_fp16 + size_t(t - 1) * C + c0)
                         : *reinterpret_cast<const float4*>(conv_state + 2 * size_t(C) + c0);
    float4 x1 = (t >= 2) ? ld_h4(qkv_fp16 + size_t(t - 2) * C + c0)
                         : *reinterpret_cast<const float4*>(conv_state + size_t(t + 1) * C + c0);
    float4 x0 = (t >= 3) ? ld_h4(qkv_fp16 + size_t(t - 3) * C + c0)
                         : *reinterpret_cast<const float4*>(conv_state + size_t(t) * C + c0);

    const float4* cw = reinterpret_cast<const float4*>(conv_w + size_t(c0) * 4);
    float4 w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    float a0 = w0.x * x0.x + w0.y * x1.x + w0.z * x2.x + w0.w * x3.x;
    float a1 = w1.x * x0.y + w1.y * x1.y + w1.z * x2.y + w1.w * x3.y;
    float a2 = w2.x * x0.z + w2.y * x1.z + w2.z * x2.z + w2.w * x3.z;
    float a3 = w3.x * x0.w + w3.y * x1.w + w3.z * x2.w + w3.w * x3.w;
    a0 = a0 / (1.0f + __expf(-a0));
    a1 = a1 / (1.0f + __expf(-a1));
    a2 = a2 / (1.0f + __expf(-a2));
    a3 = a3 / (1.0f + __expf(-a3));

    if (vec < 96) {
        float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        ss = __shfl(warp_sum32(ss), 0, 32);
        float inv = rsqrtf(ss + 1e-6f);
        a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
    }
    uint2 out_u2;
    __half2 h0 = __floats2half2_rn(a0, a1);
    __half2 h1 = __floats2half2_rn(a2, a3);
    memcpy(&out_u2.x, &h0, 4);
    memcpy(&out_u2.y, &h1, 4);
    *reinterpret_cast<uint2*>(mixed_fp16 + size_t(t) * C + c0) = out_u2;
}

__global__ void k_nc_gdp_conv_state_update_fp16(
    const __half* __restrict__ qkv_fp16, float* __restrict__ conv_state, int T)
{
    constexpr int C = 16896;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= (C >> 2)) return;
    auto ld_h4 = [&](const __half* p) -> float4 {
        uint2 u = *reinterpret_cast<const uint2*>(p);
        __half2 h0, h1;
        memcpy(&h0, &u.x, 4); memcpy(&h1, &u.y, 4);
        float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
        return make_float4(f0.x, f0.y, f1.x, f1.y);
    };
    reinterpret_cast<float4*>(conv_state + 0 * size_t(C))[i4] = ld_h4(qkv_fp16 + size_t(T - 3) * C + i4 * 4);
    reinterpret_cast<float4*>(conv_state + 1 * size_t(C))[i4] = ld_h4(qkv_fp16 + size_t(T - 2) * C + i4 * 4);
    reinterpret_cast<float4*>(conv_state + 2 * size_t(C))[i4] = ld_h4(qkv_fp16 + size_t(T - 1) * C + i4 * 4);
}

// Fused 2D Parallel Prefill Conv1D (k=4) + SiLU + L2-Norm(Q,K) -> FP16 mixed [T, 16896]!
// Eliminates sequential T-loop, eliminates separate L2-norm pass, halves mixed DRAM traffic!
// Grid: dim3(33, T), Block: 128 (4 warps = 4 vectors of 128 floats; 0..95 = Q/K normalized, 96..131 = V).
__global__ void k_nc_gdp_conv_silu_l2_prefill(
    const float* __restrict__ qkv_raw,    // [T, 16896]
    const float* __restrict__ conv_w,     // [16896, 4]
    const float* __restrict__ conv_state, // [3, 16896]
    __half* __restrict__ mixed_fp16,      // [T, 16896]
    int T)
{
    constexpr int C = 16896;
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int vec  = blockIdx.x * 4 + wave; // 0..131
    int t    = blockIdx.y;
    if (vec >= 132 || t >= T) return;

    int c0 = vec * 128 + lane * 4;
    float4 x3 = *reinterpret_cast<const float4*>(qkv_raw + size_t(t) * C + c0);
    float4 x2 = (t >= 1) ? *reinterpret_cast<const float4*>(qkv_raw + size_t(t - 1) * C + c0)
                         : *reinterpret_cast<const float4*>(conv_state + 2 * size_t(C) + c0);
    float4 x1 = (t >= 2) ? *reinterpret_cast<const float4*>(qkv_raw + size_t(t - 2) * C + c0)
                         : *reinterpret_cast<const float4*>(conv_state + size_t(t + 1) * C + c0);
    float4 x0 = (t >= 3) ? *reinterpret_cast<const float4*>(qkv_raw + size_t(t - 3) * C + c0)
                         : *reinterpret_cast<const float4*>(conv_state + size_t(t) * C + c0);

    const float4* cw = reinterpret_cast<const float4*>(conv_w + size_t(c0) * 4);
    float4 w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];
    float a0 = w0.x * x0.x + w0.y * x1.x + w0.z * x2.x + w0.w * x3.x;
    float a1 = w1.x * x0.y + w1.y * x1.y + w1.z * x2.y + w1.w * x3.y;
    float a2 = w2.x * x0.z + w2.y * x1.z + w2.z * x2.z + w2.w * x3.z;
    float a3 = w3.x * x0.w + w3.y * x1.w + w3.z * x2.w + w3.w * x3.w;
    a0 = a0 / (1.0f + __expf(-a0));
    a1 = a1 / (1.0f + __expf(-a1));
    a2 = a2 / (1.0f + __expf(-a2));
    a3 = a3 / (1.0f + __expf(-a3));

    if (vec < 96) {
        float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
        ss = __shfl(warp_sum32(ss), 0, 32);
        float inv = rsqrtf(ss + 1e-6f);
        a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
    }
    uint2 out_u2;
    __half2 h0 = __floats2half2_rn(a0, a1);
    __half2 h1 = __floats2half2_rn(a2, a3);
    memcpy(&out_u2.x, &h0, 4);
    memcpy(&out_u2.y, &h1, 4);
    *reinterpret_cast<uint2*>(mixed_fp16 + size_t(t) * C + c0) = out_u2;
}

// Race-free conv_state update after parallel prefill conv1d (requires T >= 3).
__global__ void k_nc_gdp_conv_state_update(
    const float* __restrict__ qkv_raw, float* __restrict__ conv_state, int T)
{
    constexpr int C = 16896;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= (C >> 2)) return;
    reinterpret_cast<float4*>(conv_state + 0 * size_t(C))[i4] = reinterpret_cast<const float4*>(qkv_raw + size_t(T - 3) * C)[i4];
    reinterpret_cast<float4*>(conv_state + 1 * size_t(C))[i4] = reinterpret_cast<const float4*>(qkv_raw + size_t(T - 2) * C)[i4];
    reinterpret_cast<float4*>(conv_state + 2 * size_t(C))[i4] = reinterpret_cast<const float4*>(qkv_raw + size_t(T - 1) * C)[i4];
}

// High-Reuse Prefill Rank-3 GDP Recurrent Kernel (2 CTAs/head = 48 CTAs, 8 waves x 4 rows/wave)!
// Shares FP16 Q/K/V in LDS across 32 rows -> 16x less DRAM traffic (25.8 GB -> 1.6 GB) & 32x fewer expf!
// Grid: dim3(24, 2), Block: 256.
__global__ void __launch_bounds__(256, 2) k_nc_gdp_recurrent_prefill(
    const __half* __restrict__ mixed_fp16, // [T, 16896]
    const float* __restrict__ alpha_raw,   // [T, 24]
    const float* __restrict__ beta_raw,    // [T, 72]
    const float* __restrict__ ssm_a,       // [24]
    const float* __restrict__ ssm_dt_b,    // [24]
    const float* __restrict__ gate_raw,    // [T, 1536]
    float* __restrict__ state,             // [24, 64, 128]
    float* __restrict__ out_gated,         // [T, 24, 64]
    int T)
{
    int head   = blockIdx.x;           // 0..23
    int j_base = blockIdx.y * 32;      // 0 or 32
    int tid    = threadIdx.x;
    int wave   = tid >> 5;             // 0..7
    int lane   = tid & 31;             // 0..31
    int j0     = j_base + wave * 4;    // 4 rows per wave!

    float4 sv[4];
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        sv[rr] = *reinterpret_cast<const float4*>(state + (size_t(head) * 64 + j0 + rr) * 128 + lane * 4);
    }
    float a_h  = ssm_a[head];
    float dt_b = ssm_dt_b[head];
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    __shared__ float s_qk[4][128]; // [0]=Q, [1..3]=K0..K2
    __shared__ float s_v[3][32];   // V0..V2 for rows j_base..j_base+31
    __shared__ float s_meta[4];    // [0]=dec, [1..3]=beta0..beta2

    int which = tid >> 6;         // 0..3
    int c2    = (tid & 63) * 2;   // 0..126 step 2
    size_t qk_off = (which == 0)
        ? (size_t(head) * 128 + c2)
        : (3072 + size_t((which - 1) * 24 + head) * 128 + c2);

    for (int t = 0; t < T; ++t) {
        const __half* mrow = mixed_fp16 + size_t(t) * 16896;
        float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(mrow + qk_off));
        s_qk[which][c2 + 0] = f2.x;
        s_qk[which][c2 + 1] = f2.y;
        if (tid < 96) {
            int r  = tid >> 5;
            int jj = tid & 31;
            s_v[r][jj] = __half2float(mrow[12288 + size_t(r * 24 + head) * 64 + j_base + jj]);
        }
        if (tid == 0) {
            float z = alpha_raw[size_t(t) * 24 + head] + dt_b;
            float sp = (z > 20.0f) ? z : log1pf(__expf(z));
            s_meta[0] = __expf(sp * a_h);
        } else if (tid <= 3) {
            int r = tid - 1;
            float br = beta_raw[size_t(t) * 72 + r * 24 + head];
            s_meta[1 + r] = 1.0f / (1.0f + __expf(-br));
        }
        __syncthreads();

        float dec = s_meta[0];
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            sv[rr].x *= dec; sv[rr].y *= dec; sv[rr].z *= dec; sv[rr].w *= dec;
        }

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float4 kv = *reinterpret_cast<const float4*>(&s_qk[1 + r][lane * 4]);
            float beta = s_meta[1 + r];
            #pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                float pred = sv[rr].x * kv.x + sv[rr].y * kv.y + sv[rr].z * kv.z + sv[rr].w * kv.w;
                pred = __shfl(warp_sum32(pred), 0, 32);
                float delta = (s_v[r][wave * 4 + rr] - pred) * beta;
                sv[rr].x = fmaf(delta, kv.x, sv[rr].x);
                sv[rr].y = fmaf(delta, kv.y, sv[rr].y);
                sv[rr].z = fmaf(delta, kv.z, sv[rr].z);
                sv[rr].w = fmaf(delta, kv.w, sv[rr].w);
            }
        }

        float4 qv = *reinterpret_cast<const float4*>(&s_qk[0][lane * 4]);
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            float dot = sv[rr].x * qv.x + sv[rr].y * qv.y + sv[rr].z * qv.z + sv[rr].w * qv.w;
            dot = warp_sum32(dot);
            if (lane == 0) {
                int j = j0 + rr;
                float gv = gate_raw[size_t(t) * 1536 + head * 64 + j];
                float g_silu = gv / (1.0f + __expf(-gv));
                out_gated[size_t(t) * 1536 + head * 64 + j] = (dot * scale) * g_silu;
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        *reinterpret_cast<float4*>(state + (size_t(head) * 64 + j0 + rr) * 128 + lane * 4) = sv[rr];
    }
}

// ============================================================================
// Chunked WY WMMA Flash-GDP (C=16 tokens = 48 rank-1 sub-steps = 3x16 WMMA tiles!)
// Parallelizes across all (24 heads x T/16 chunks) in Phase 1, and reduces Phase 2
// from 6,144 sequential warp_sum32 steps to 128 WMMA chunk steps (6-8x faster!).
// ============================================================================

// Phase 1: Parallel per-(head, chunk) WY factorization:
//   M[i,j] = beta[i] * exp(G[i]-G[j]) * (K[i] . K[j]) for j < i (48x48 via WMMA)
//   A = (I + M)^-1 (exact 48-row forward substitution)
//   U = A @ (beta * V) [48, 64], W = A @ (beta * exp(G) * K) [48, 128]
//   QK_causal[16, 48] = causal (1/sqrt(128)) * exp(G[3*tau+2] - G[j]) * (Q[tau] . K[j])
// Grid: dim3(24, n_chunks), Block: 128 (4 waves).
__global__ void __launch_bounds__(128, 2) k_nc_gdp_wy_phase1(
    const __half* __restrict__ mixed_fp16, // [T, 16896]
    const float* __restrict__ alpha_raw,   // [T, 24]
    const float* __restrict__ beta_raw,    // [T, 72]
    const float* __restrict__ ssm_a,       // [24]
    const float* __restrict__ ssm_dt_b,    // [24]
    __half* __restrict__ wy_U,             // [24 * n_chunks, 48, 64]
    __half* __restrict__ wy_W,             // [24 * n_chunks, 48, 128]
    __half* __restrict__ wy_Kdec,          // [24 * n_chunks, 48, 128]
    __half* __restrict__ wy_Qdec,          // [24 * n_chunks, 16, 128]
    __half* __restrict__ wy_QK,            // [24 * n_chunks, 16, 48]
    float* __restrict__ wy_gend,           // [24 * n_chunks]
    int n_chunks)
{
    int head = blockIdx.x;
    int ch   = blockIdx.y;
    int cid  = head * n_chunks + ch;
    int t0   = ch * 16;

    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int ln15 = lane & 15;
    int hi   = lane >> 4;

    __shared__ float  s_g[16], s_G[16], s_beta[48];
    __shared__ float  s_kdec_sc[16], s_qdec_sc[16], s_w_sc[48], s_row[48];
    __shared__ __half sK[48][136];    // 13,056 B
    __shared__ __half sA_h[48][56];   //  5,376 B
    __shared__ union {
        float  sA[48][48];            //  9,216 B
        __half sQ[16][136];           //  4,352 B
        __half sVT[64][56];           //  7,168 B
    } u;                              // total ~28.5 KB <= 32 KB (2 blocks/CU!)

    // 1. Compute token decays g[0..15], cumsum G[0..15], precomputed exp scales, and beta[0..47]
    if (tid < 16) {
        float a_h  = ssm_a[head];
        float dt_b = ssm_dt_b[head];
        float z = alpha_raw[size_t(t0 + tid) * 24 + head] + dt_b;
        float sp = (z > 20.0f) ? z : log1pf(__expf(z));
        s_g[tid] = sp * a_h;
    }
    if (tid < 48) {
        int tau = tid / 3, r = tid % 3;
        float br = beta_raw[size_t(t0 + tau) * 72 + r * 24 + head];
        s_beta[tid] = 1.0f / (1.0f + __expf(-br));
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 16; ++i) { acc += s_g[i]; s_G[i] = acc; }
        wy_gend[cid] = __expf(acc);
    }
    __syncthreads();
    const float q_scale = 0.08838834764831845f; // 1 / sqrt(128)
    if (tid < 16) {
        s_kdec_sc[tid] = __expf(s_G[15] - s_G[tid]);
        s_qdec_sc[tid] = q_scale * __expf(s_G[tid]);
    }
    if (tid < 48) {
        s_w_sc[tid] = s_beta[tid] * __expf(s_G[tid / 3]);
    }
    __syncthreads();

    // 2. Load K[48, 128] into sK[48][128] & write K_dec[48, 128] = exp(G[15] - G[tau]) * K
    __half* kdec_base = wy_Kdec + size_t(cid) * (48 * 128);
    for (int idx = tid; idx < 48 * 64; idx += 128) {
        int s   = idx >> 6;          // 0..47
        int d2  = (idx & 63) * 2;    // 0..126 step 2
        int tau = s / 3, r = s % 3;
        const __half2* src = reinterpret_cast<const __half2*>(
            mixed_fp16 + size_t(t0 + tau) * 16896 + 3072 + size_t(r * 24 + head) * 128 + d2);
        __half2 kh = *src;
        *reinterpret_cast<__half2*>(&sK[s][d2]) = kh;
        float dec = s_kdec_sc[tau];
        float2 kf = __half22float2(kh);
        *reinterpret_cast<__half2*>(kdec_base + size_t(s) * 128 + d2) = __floats2half2_rn(kf.x * dec, kf.y * dec);
    }
    __syncthreads();

    // 3. Compute lower-triangular KK = K @ K^T [48, 48] via FP16 WMMA into u.sA[48][48]
    static constexpr int tile_i[6] = {0, 1, 1, 2, 2, 2};
    static constexpr int tile_j[6] = {0, 0, 1, 0, 1, 2};
    for (int tk = wave; tk < 6; tk += 4) {
        int ti = tile_i[tk], tj = tile_j[tk];
        f32x8 c = {};
        #pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            f16x16 a = lds_load_f16x16(&sK[ti * 16 + ln15][dk]);
            f16x16 b = lds_load_f16x16(&sK[tj * 16 + ln15][dk]);
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u.sA[ti * 16 + i * 2 + hi][tj * 16 + ln15] = c[i];
        }
    }
    __syncthreads();

    // 4. Form M[i,j] = beta[i]*exp(G[i/3]-G[j/3])*KK[i,j] for j<i, identity on diag, 0 above
    for (int idx = tid; idx < 48 * 48; idx += 128) {
        int i = idx / 48, j = idx % 48;
        if (j < i) {
            u.sA[i][j] = s_beta[i] * __expf(s_G[i / 3] - s_G[j / 3]) * u.sA[i][j];
        } else {
            u.sA[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // 5. Exact race-free unit lower-triangular inversion A = (I + M)^-1 (single barrier per row via s_row!)
    for (int i = 1; i < 48; ++i) {
        if (tid < i) s_row[tid] = u.sA[i][tid];
        __syncthreads();
        if (tid < i) {
            float val = -s_row[tid];
            for (int k = tid + 1; k < i; ++k) {
                val = fmaf(-s_row[k], u.sA[k][tid], val);
            }
            u.sA[i][tid] = val;
        }
        __syncthreads();
    }

    // Store A as FP16 in sA_h[48][48]
    for (int idx = tid; idx < 48 * 48; idx += 128) {
        int i = idx / 48, j = idx % 48;
        sA_h[i][j] = __float2half_rn(u.sA[i][j]);
    }
    __syncthreads();

    // 6. Load Q[16, 128] into u.sQ, write Q_dec, and compute QK_causal[16, 48] via WMMA
    __half* qdec_base = wy_Qdec + size_t(cid) * (16 * 128);
    for (int idx = tid; idx < 16 * 64; idx += 128) {
        int tau = idx >> 6;
        int d2  = (idx & 63) * 2;
        __half2 qh = *reinterpret_cast<const __half2*>(
            mixed_fp16 + size_t(t0 + tau) * 16896 + size_t(head) * 128 + d2);
        *reinterpret_cast<__half2*>(&u.sQ[tau][d2]) = qh;
        float sc = s_qdec_sc[tau];
        float2 qf = __half22float2(qh);
        *reinterpret_cast<__half2*>(qdec_base + size_t(tau) * 128 + d2) = __floats2half2_rn(qf.x * sc, qf.y * sc);
    }
    __syncthreads();

    if (wave < 3) {
        int tj = wave; // 0..2 (cols 0..47)
        f32x8 qk = {};
        #pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            f16x16 a = lds_load_f16x16(&u.sQ[ln15][dk]);
            f16x16 b = lds_load_f16x16(&sK[tj * 16 + ln15][dk]);
            qk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, qk);
        }
        __half* qk_dst = wy_QK + size_t(cid) * (16 * 48);
        int col = tj * 16 + ln15;
        int col_tau = col / 3;
        float G_col = s_G[col_tau];
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int tau = i * 2 + hi;
            float v = (col <= 3 * tau + 2) ? (qk[i] * q_scale * __expf(s_G[tau] - G_col)) : 0.0f;
            qk_dst[tau * 48 + col] = __float2half_rn(v);
        }
    }
    __syncthreads();

    // 7. Compute U[48, 64] = A @ (beta * V) via WMMA (transpose V[48, 64] -> u.sVT[64][48])
    for (int idx = tid; idx < 48 * 64; idx += 128) {
        int s   = idx >> 6;
        int j   = idx & 63;
        int tau = s / 3, r = s % 3;
        float vv = __half2float(mixed_fp16[size_t(t0 + tau) * 16896 + 12288 + size_t(r * 24 + head) * 64 + j]);
        u.sVT[j][s] = __float2half_rn(vv * s_beta[s]);
    }
    __syncthreads();

    __half* u_dst = wy_U + size_t(cid) * (48 * 64);
    for (int tile = wave; tile < 12; tile += 4) {
        int ti = tile >> 2; // 0..2
        int tj = tile & 3;  // 0..3
        f32x8 c = {};
        #pragma unroll
        for (int rk = 0; rk < 48; rk += 16) {
            f16x16 a = lds_load_f16x16(&sA_h[ti * 16 + ln15][rk]);
            f16x16 b = lds_load_f16x16(&u.sVT[tj * 16 + ln15][rk]);
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u_dst[(ti * 16 + i * 2 + hi) * 64 + tj * 16 + ln15] = __float2half_rn(c[i]);
        }
    }
    __syncthreads();

    // 8. Compute W[48, 128] = A @ (beta * exp(G) * K) in 2 halves of 64 cols via WMMA
    __half* w_dst = wy_W + size_t(cid) * (48 * 128);
    #pragma unroll
    for (int dh = 0; dh < 2; ++dh) {
        int d0 = dh * 64;
        for (int idx = tid; idx < 48 * 64; idx += 128) {
            int s = idx >> 6, j = idx & 63;
            u.sVT[j][s] = __float2half_rn(__half2float(sK[s][d0 + j]) * s_w_sc[s]);
        }
        __syncthreads();
        for (int tile = wave; tile < 12; tile += 4) {
            int ti = tile >> 2;
            int tj = tile & 3;
            f32x8 c = {};
            #pragma unroll
            for (int rk = 0; rk < 48; rk += 16) {
                f16x16 a = lds_load_f16x16(&sA_h[ti * 16 + ln15][rk]);
                f16x16 b = lds_load_f16x16(&u.sVT[tj * 16 + ln15][rk]);
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                w_dst[(ti * 16 + i * 2 + hi) * 128 + d0 + tj * 16 + ln15] = __float2half_rn(c[i]);
            }
        }
        __syncthreads();
    }
}

// Phase 2: Sequential across n_chunks (ONLY 128 WMMA steps for T=2048!)
// State S[32, 128] lives 100% in FP32 registers (16 VGPRs/lane across 8 waves)!
// Grid: dim3(24, 2), Block: 256 (8 waves).
__global__ void __launch_bounds__(256, 2) k_nc_gdp_wy_phase2(
    const __half* __restrict__ wy_U,       // [24 * n_chunks, 48, 64]
    const __half* __restrict__ wy_W,       // [24 * n_chunks, 48, 128]
    const __half* __restrict__ wy_Kdec,    // [24 * n_chunks, 48, 128]
    const __half* __restrict__ wy_Qdec,    // [24 * n_chunks, 16, 128]
    const __half* __restrict__ wy_QK,      // [24 * n_chunks, 16, 48]
    const float* __restrict__ wy_gend,     // [24 * n_chunks]
    const float* __restrict__ gate_raw,    // [T, 1536]
    float* __restrict__ state,             // [24, 64, 128]
    float* __restrict__ out_gated,         // [T, 24, 64]
    int n_chunks)
{
    int head   = blockIdx.x;
    int j_base = blockIdx.y * 32; // 0 or 32
    int tid    = threadIdx.x;
    int wave   = tid >> 5;        // 0..7
    int lane   = tid & 31;
    int ln15   = lane & 15;
    int hi     = lane >> 4;

    int r_tile  = wave >> 2;      // 0..1 (rows 0..15 or 16..31)
    int c_tile0 = (wave & 3) * 2; // 0, 2, 4, 6 (2 16x16 col-tiles per wave!)

    // Load S[32, 128] into FP32 WMMA registers S0, S1
    f32x8 S0, S1;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = j_base + r_tile * 16 + i * 2 + hi;
        S0[i] = state[(size_t(head) * 64 + r) * 128 + c_tile0 * 16 + ln15];
        S1[i] = state[(size_t(head) * 64 + r) * 128 + (c_tile0 + 1) * 16 + ln15];
    }

    __shared__ __half sVT[32][56]; // 3,584 B (V_corr^T, persists across O & S update!)
    __shared__ union {
        struct {
            __half sS[32][136];    //  8,704 B
            __half sW[48][136];    // 13,056 B
            __half sQ[16][136];    //  4,352 B
            __half sQK[16][56];    //  1,792 B -> 27,904 B
        } p;
        __half sKT[128][56];       // 14,336 B (K_dec^T for S update!)
    } sh;                          // Total LDS = 31,488 B <= 32 KB (2 blocks/CU!)

    for (int ch = 0; ch < n_chunks; ++ch) {
        int cid = head * n_chunks + ch;
        int t0  = ch * 16;

        // 1. Spill S (FP32 -> FP16) into sh.p.sS[32][128], and load W[48, 128], Q_dec[16, 128], QK[16, 48]
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = r_tile * 16 + i * 2 + hi;
            sh.p.sS[r][c_tile0 * 16 + ln15]       = __float2half_rn(S0[i]);
            sh.p.sS[r][(c_tile0 + 1) * 16 + ln15] = __float2half_rn(S1[i]);
        }
        const uint4* w_src = reinterpret_cast<const uint4*>(wy_W + size_t(cid) * (48 * 128));
        for (int idx = tid; idx < 48 * 16; idx += 256) {
            int r = idx >> 4, c8 = (idx & 15) * 8;
            *reinterpret_cast<uint4*>(&sh.p.sW[r][c8]) = w_src[idx];
        }
        const uint4* q_src = reinterpret_cast<const uint4*>(wy_Qdec + size_t(cid) * (16 * 128));
        *reinterpret_cast<uint4*>(&sh.p.sQ[tid >> 4][(tid & 15) * 8]) = q_src[tid];
        if (tid < 96) {
            const uint4* qk_src = reinterpret_cast<const uint4*>(wy_QK + size_t(cid) * (16 * 48));
            int r = tid / 6, c8 = (tid % 6) * 8;
            *reinterpret_cast<uint4*>(&sh.p.sQK[r][c8]) = qk_src[tid];
        }
        __syncthreads();

        // 2. Overlap V_corr = U - W @ S^T (waves 0..5) AND Q_dec @ S^T (waves 6..7) — 100% wave utilization!
        f32x8 o_reg = {};
        if (wave < 6) {
            int ti = wave >> 1; // 0..2
            int tj = wave & 1;  // 0..1
            f32x8 ws = {};
            #pragma unroll
            for (int dk = 0; dk < 128; dk += 16) {
                f16x16 a = lds_load_f16x16(&sh.p.sW[ti * 16 + ln15][dk]);
                f16x16 b = lds_load_f16x16(&sh.p.sS[tj * 16 + ln15][dk]);
                ws = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, ws);
            }
            const __half* u_src = wy_U + size_t(cid) * (48 * 64) + j_base;
            int col = tj * 16 + ln15;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int row = ti * 16 + i * 2 + hi;
                float vc = __half2float(u_src[row * 64 + col]) - ws[i];
                sVT[col][row] = __float2half_rn(vc);
            }
        } else {
            int tj = wave - 6; // 0..1
            #pragma unroll
            for (int dk = 0; dk < 128; dk += 16) {
                f16x16 a = lds_load_f16x16(&sh.p.sQ[ln15][dk]);
                f16x16 b = lds_load_f16x16(&sh.p.sS[tj * 16 + ln15][dk]);
                o_reg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o_reg);
            }
        }
        __syncthreads();

        // 3. Finish O[16, 32] += QK_causal @ V_corr on waves 6..7 (only 3 WMMAs instead of 11!)
        if (wave >= 6) {
            int tj = wave - 6;
            #pragma unroll
            for (int rk = 0; rk < 48; rk += 16) {
                f16x16 a = lds_load_f16x16(&sh.p.sQK[ln15][rk]);
                f16x16 b = lds_load_f16x16(&sVT[tj * 16 + ln15][rk]);
                o_reg = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, o_reg);
            }
            int j = j_base + tj * 16 + ln15;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tau = i * 2 + hi;
                float gv = gate_raw[size_t(t0 + tau) * 1536 + head * 64 + j];
                float g_silu = gv / (1.0f + __expf(-gv));
                out_gated[size_t(t0 + tau) * 1536 + head * 64 + j] = o_reg[i] * g_silu;
            }
        }
        __syncthreads();

        // 4. Load K_dec[48, 128] transposed into sh.sKT[128][48] & update S = g_end * S + V_corr^T @ K_dec!
        const __half* kd_src = wy_Kdec + size_t(cid) * (48 * 128);
        for (int idx = tid; idx < 48 * 16; idx += 256) {
            int k  = idx >> 4;
            int d8 = (idx & 15) * 8;
            __half buf[8];
            *reinterpret_cast<uint4*>(buf) = *reinterpret_cast<const uint4*>(kd_src + k * 128 + d8);
            #pragma unroll
            for (int q = 0; q < 8; ++q) sh.sKT[d8 + q][k] = buf[q];
        }
        __syncthreads();

        float g_end = wy_gend[cid];
        #pragma unroll
        for (int i = 0; i < 8; ++i) { S0[i] *= g_end; S1[i] *= g_end; }
        #pragma unroll
        for (int rk = 0; rk < 48; rk += 16) {
            f16x16 a  = lds_load_f16x16(&sVT[r_tile * 16 + ln15][rk]);
            f16x16 b0 = lds_load_f16x16(&sh.sKT[c_tile0 * 16 + ln15][rk]);
            f16x16 b1 = lds_load_f16x16(&sh.sKT[(c_tile0 + 1) * 16 + ln15][rk]);
            S0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, S0);
            S1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, S1);
        }
        __syncthreads();
    }

    // Store updated FP32 state S[32, 128] back to global memory
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = j_base + r_tile * 16 + i * 2 + hi;
        state[(size_t(head) * 64 + r) * 128 + c_tile0 * 16 + ln15]       = S0[i];
        state[(size_t(head) * 64 + r) * 128 + (c_tile0 + 1) * 16 + ln15] = S1[i];
    }
}

// Per-head RMSNorm (v=64, h=24, eps=1e-5) * ssm_norm[1536] + optional Q8_1!
// Grid: dim3(24, T), Block: 32 (2 elements per lane).
__global__ void k_nc_gdp_head_norm_q8(
    float* __restrict__ X,               // [T, 24, 64] in-place
    const float* __restrict__ ssm_norm,  // [1536]
    block_q8_1_act* __restrict__ Xq,     // optional [T, 48]
    int T, float eps)
{
    int head = blockIdx.x;
    int t    = blockIdx.y;
    int lane = threadIdx.x;
    if (head >= 24 || t >= T) return;
    float* row = X + size_t(t) * 1536 + head * 64;
    const float* nw = ssm_norm + head * 64;
    float v0 = row[lane];
    float v1 = row[lane + 32];
    float ss = __shfl(warp_sum32(v0 * v0 + v1 * v1), 0, 32);
    float inv = rsqrtf(ss * (1.0f / 64.0f) + eps);
    v0 = v0 * inv * nw[lane];
    v1 = v1 * inv * nw[lane + 32];
    row[lane]      = v0;
    row[lane + 32] = v1;
    if (Xq) {
        store_q8_1_lane(Xq[size_t(t) * 48 + head * 2 + 0], v0, lane);
        store_q8_1_lane(Xq[size_t(t) * 48 + head * 2 + 1], v1, lane);
    }
}

// ============================================================================
// NoPE MQA (16Q / 1KV, hd=256) + Lightning Sparse Indexer (top_k=2048) Kernels
// ============================================================================

// Split fused MQA QKV [T, 4608] into contiguous Q [T, 4096], K [T, 256], V [T, 256] (HIP Graph safe!)
__global__ void k_nc_split_mqa_qkv(
    const float* __restrict__ qkv, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out, int T)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || i >= 4608) return;
    float val = qkv[size_t(t) * 4608 + i];
    if (i < 4096) q_out[size_t(t) * 4096 + i] = val;
    else if (i < 4352) k_out[size_t(t) * 256 + (i - 4096)] = val;
    else v_out[size_t(t) * 256 + (i - 4352)] = val;
}

// Store KV (1 KV head, hd=256) and Indexer K (hd=128) into FP16 caches!
// Grid: T, Block: 256.
__global__ void k_nc_mqa_store_kv(
    const float* __restrict__ k_in,     // [T, 256]
    const float* __restrict__ v_in,     // [T, 256]
    const float* __restrict__ idx_k_in, // [T, 128] (post-LayerNorm!)
    __half* __restrict__ k_cache,       // [max_ctx, 256]
    __half* __restrict__ v_cache,       // [max_ctx, 256]
    __half* __restrict__ idx_k_cache,   // [max_ctx, 128]
    const int32_t* __restrict__ d_pos0, int pos0_imm, int T)
{
    int t = blockIdx.x;
    int i = threadIdx.x; // 0..255
    if (t >= T) return;
    int pos = (d_pos0 ? d_pos0[0] : pos0_imm) + t;
    k_cache[size_t(pos) * 256 + i] = __float2half(k_in[size_t(t) * 256 + i]);
    v_cache[size_t(pos) * 256 + i] = __float2half(v_in[size_t(t) * 256 + i]);
    if (i < 128 && idx_k_in && idx_k_cache) {
        idx_k_cache[size_t(pos) * 128 + i] = __float2half(idx_k_in[size_t(t) * 128 + i]);
    }
}

// Compute Lightning Indexer scores: score[t, ik] = sum_{h=0..3} max(dot(q[t,h], k[ik]), 0) * w[t,h] / sqrt(512)
// Grid: dim3((kv_max + 255) / 256, T), Block: 256? Better: 1 warp per key (4 keys/CTA), 32 lanes x 4 dims = 128!
// Grid: dim3((kv_max + 3) / 4, T), Block: 128.
__global__ void k_nc_idx_score(
    const float* __restrict__ idx_q,     // [T, 4, 128]
    const float* __restrict__ idx_w,     // [T, 4] (unscaled proj output)
    const __half* __restrict__ idx_kc,   // [max_ctx, 128]
    float* __restrict__ scores,          // [T, kv_stride]
    int kv_stride,
    const int32_t* __restrict__ d_pos0, int pos0_imm, int T)
{
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int ik = blockIdx.x * 4 + wave;
    int t  = blockIdx.y;
    if (t >= T) return;
    int pos0 = d_pos0 ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + t;
    if (ik >= kv_stride) return;
    if (ik > q_pos) {
        if (lane == 0) scores[size_t(t) * kv_stride + ik] = -1e30f;
        return;
    }

    const float w_scale = 0.04419417382415922f; // 1 / sqrt(4 * 128 = 512)
    int d0 = lane * 4;
    uint2 kv = *reinterpret_cast<const uint2*>(idx_kc + size_t(ik) * 128 + d0);
    __half2 kh0, kh1;
    memcpy(&kh0, &kv.x, 4); memcpy(&kh1, &kv.y, 4);
    float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);

    float tot = 0.0f;
    #pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float* qr = idx_q + (size_t(t) * 4 + h) * 128 + d0;
        float dot = qr[0] * kf0.x + qr[1] * kf0.y + qr[2] * kf1.x + qr[3] * kf1.y;
        dot = warp_sum32(dot);
        if (lane == 0) {
            float r = (dot > 0.0f) ? dot : 0.0f;
            tot += r * (idx_w[size_t(t) * 4 + h] * w_scale);
        }
    }
    if (lane == 0) scores[size_t(t) * kv_stride + ik] = tot;
}

// Fast GPU top-K (K=2048) selection via threshold binary search / bucketed scan per token!
// Finds exact k-th largest threshold in 16 iterations of parallel histogram/count, then gathers top-2048 indices!
// Grid: T, Block: 256.
__global__ void k_nc_idx_select_top2048(
    const float* __restrict__ scores, int kv_stride,
    int32_t* __restrict__ out_indices, int top_k,
    const int32_t* __restrict__ d_pos0, int pos0_imm, int T)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    if (t >= T) return;
    int pos0 = d_pos0 ? d_pos0[0] : pos0_imm;
    int n_kv = pos0 + t + 1;
    const float* srow = scores + size_t(t) * kv_stride;
    int32_t* irow = out_indices + size_t(t) * top_k;

    // 1. Find min/max valid score
    float lo = 1e30f, hi = -1e30f;
    for (int i = tid; i < n_kv; i += 256) {
        float v = srow[i];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    lo = warp_min32(lo); hi = warp_max32(hi);
    __shared__ float sm_lo[8], sm_hi[8];
    __shared__ int sm_cnt[8], sm_write_pos;
    if (lane == 0) { sm_lo[wave] = lo; sm_hi[wave] = hi; }
    __syncthreads();
    if (tid == 0) {
        float glo = sm_lo[0], ghi = sm_hi[0];
        for (int w = 1; w < 8; ++w) { glo = fminf(glo, sm_lo[w]); ghi = fmaxf(ghi, sm_hi[w]); }
        sm_lo[0] = glo; sm_hi[0] = ghi;
    }
    __syncthreads();
    lo = sm_lo[0]; hi = sm_hi[0];

    // 2. Binary search threshold (22 iterations -> ~2e-7 relative precision)
    for (int it = 0; it < 22; ++it) {
        float mid = 0.5f * (lo + hi);
        int cnt = 0;
        for (int i = tid; i < n_kv; i += 256) {
            if (srow[i] >= mid) cnt++;
        }
        cnt = int(warp_sum32(float(cnt)));
        if (lane == 0) sm_cnt[wave] = cnt;
        __syncthreads();
        if (tid == 0) {
            int tot = 0;
            for (int w = 0; w < 8; ++w) tot += sm_cnt[w];
            sm_cnt[0] = tot;
        }
        __syncthreads();
        if (sm_cnt[0] >= top_k) lo = mid;
        else hi = mid;
    }
    float thresh = lo;

    // 3. Gather strictly-greater keys first, then equal keys up to top_k
    if (tid == 0) sm_write_pos = 0;
    __syncthreads();
    for (int i = tid; i < n_kv; i += 256) {
        if (srow[i] > thresh) {
            int p = atomicAdd(&sm_write_pos, 1);
            if (p < top_k) irow[p] = i;
        }
    }
    __syncthreads();
    for (int i = tid; i < n_kv; i += 256) {
        if (srow[i] == thresh) {
            int p = atomicAdd(&sm_write_pos, 1);
            if (p < top_k) irow[p] = i;
        }
    }
    __syncthreads();
    int filled = sm_write_pos;
    for (int p = filled + tid; p < top_k; p += 256) {
        irow[p] = -1;
    }
}

// ============================================================================
// WMMA Lightning Indexer Scorer (64x64 FP16 WMMA -> 30x faster at 20K-40K ctx!)
// Grid: dim3((kv_stride + 63) / 64, (T + 63) / 64), Block: 128 (4 waves).
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_nc_idx_score_wmma(
    const float* __restrict__ idx_q,     // [T, 4, 128]
    const float* __restrict__ idx_w,     // [T, 4]
    const __half* __restrict__ idx_kc,   // [max_ctx, 128]
    float* __restrict__ scores,          // [T, kv_stride]
    int kv_stride, int pos0, int T)
{
    int bk = blockIdx.x << 6, bt = blockIdx.y << 6;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int w_k = (wave & 1) * 32, w_t = (wave >> 1) * 32;
    int ln15 = lane & 15, hi = lane >> 4;

    int t_max = min(T - 1, bt + 63);
    if (bk > pos0 + t_max) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) for (int i = 0; i < 8; ++i) {
            int t = bt + w_t + it * 16 + i * 2 + hi;
            if (t < T) {
                int k0 = bk + w_k + ln15, k1 = k0 + 16;
                if (k0 < kv_stride) scores[size_t(t) * kv_stride + k0] = -1e30f;
                if (k1 < kv_stride) scores[size_t(t) * kv_stride + k1] = -1e30f;
            }
        }
        return;
    }

    __shared__ __half sK[64][136]; // 17,408 B
    __shared__ __half sQ[64][72];  //  9,216 B -> 26.6 KB (2 blocks/CU!)

    // Load 64 keys [bk..bk+63, 0..127] ONCE directly as FP16 uint4!
    {
        int kr = tid >> 1, kc = (tid & 1) * 64;
        uint4* kd = reinterpret_cast<uint4*>(&sK[kr][kc]);
        if (bk + kr < kv_stride) {
            const uint4* ks = reinterpret_cast<const uint4*>(idx_kc + size_t(bk + kr) * 128 + kc);
            #pragma unroll
            for (int i = 0; i < 8; ++i) kd[i] = ks[i];
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) kd[i] = {0, 0, 0, 0};
        }
    }

    f32x8 tot[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) tot[i][j] = {};

    const float w_scale = 0.04419417382415922f; // 1 / sqrt(512)
    int qr = tid >> 1, qc = (tid & 1) * 32;
    for (int h = 0; h < 4; ++h) {
        f32x8 dot[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) dot[i][j] = {};
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int k0_base = kh * 64;
            if (bt + qr < T) {
                const float4* qs = reinterpret_cast<const float4*>(idx_q + size_t(bt + qr) * 512 + h * 128 + k0_base + qc);
                __half2* qd = reinterpret_cast<__half2*>(&sQ[qr][qc]);
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float4 v = qs[i];
                    qd[2 * i]     = __floats2half2_rn(v.x, v.y);
                    qd[2 * i + 1] = __floats2half2_rn(v.z, v.w);
                }
            } else {
                uint4* qd = reinterpret_cast<uint4*>(&sQ[qr][qc]);
                qd[0] = {0,0,0,0}; qd[1] = {0,0,0,0}; qd[2] = {0,0,0,0}; qd[3] = {0,0,0,0};
            }
            __syncthreads();
            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                f16x16 a0 = lds_load_f16x16(&sQ[w_t + ln15][kk]);
                f16x16 a1 = lds_load_f16x16(&sQ[w_t + 16 + ln15][kk]);
                f16x16 b0 = lds_load_f16x16(&sK[w_k + ln15][k0_base + kk]);
                f16x16 b1 = lds_load_f16x16(&sK[w_k + 16 + ln15][k0_base + kk]);
                dot[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, dot[0][0]);
                dot[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, dot[0][1]);
                dot[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, dot[1][0]);
                dot[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, dot[1][1]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int t = bt + w_t + it * 16 + i * 2 + hi;
                float wh = (t < T) ? (idx_w[size_t(t) * 4 + h] * w_scale) : 0.0f;
                tot[it][0][i] = fmaf(fmaxf(0.0f, dot[it][0][i]), wh, tot[it][0][i]);
                tot[it][1][i] = fmaf(fmaxf(0.0f, dot[it][1][i]), wh, tot[it][1][i]);
            }
        }
    }

    #pragma unroll
    for (int it = 0; it < 2; ++it) for (int i = 0; i < 8; ++i) {
        int t = bt + w_t + it * 16 + i * 2 + hi;
        if (t < T) {
            int k0 = bk + w_k + ln15, k1 = k0 + 16;
            int q_pos = pos0 + t;
            if (k0 < kv_stride) scores[size_t(t) * kv_stride + k0] = (k0 > q_pos) ? -1e30f : tot[it][0][i];
            if (k1 < kv_stride) scores[size_t(t) * kv_stride + k1] = (k1 > q_pos) ? -1e30f : tot[it][1][i];
        }
    }
}

// 2-Level 256-Bin Histogram Top-2048 Selector (4 passes instead of 24 -> 6x faster!)
// Grid: T, Block: 256.
__global__ void k_nc_idx_select_top2048_fast(
    const float* __restrict__ scores, int kv_stride,
    int32_t* __restrict__ out_indices, int top_k,
    int pos0, int T)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    if (t >= T) return;
    int n_kv = pos0 + t + 1;
    const float* srow = scores + size_t(t) * kv_stride;
    int32_t* irow = out_indices + size_t(t) * top_k;

    if (n_kv <= top_k) {
        for (int i = tid; i < top_k; i += 256) irow[i] = (i < n_kv) ? i : -1;
        return;
    }

    __shared__ float sm_lo[8], sm_hi[8];
    __shared__ int   sm_hist[256];
    __shared__ int   sm_write_pos, sm_bcut, sm_rem;

    // Pass 1: min/max
    float lo = 1e30f, hi = -1e30f;
    for (int i = tid; i < n_kv; i += 256) {
        float v = srow[i];
        lo = fminf(lo, v);
        hi = fmaxf(hi, v);
    }
    lo = warp_min32(lo); hi = warp_max32(hi);
    if (lane == 0) { sm_lo[wave] = lo; sm_hi[wave] = hi; }
    __syncthreads();
    if (tid == 0) {
        float glo = sm_lo[0], ghi = sm_hi[0];
        for (int w = 1; w < 8; ++w) { glo = fminf(glo, sm_lo[w]); ghi = fmaxf(ghi, sm_hi[w]); }
        sm_lo[0] = glo; sm_hi[0] = ghi;
    }
    __syncthreads();
    lo = sm_lo[0]; hi = sm_hi[0];
    if (hi <= lo + 1e-12f) {
        for (int i = tid; i < top_k; i += 256) irow[i] = i;
        return;
    }

    // Pass 2: Coarse 256-bin histogram
    sm_hist[tid] = 0;
    __syncthreads();
    float inv_span1 = 255.0f / (hi - lo);
    for (int i = tid; i < n_kv; i += 256) {
        int b = __float2int_rd((srow[i] - lo) * inv_span1);
        b = max(0, min(255, b));
        atomicAdd(&sm_hist[b], 1);
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0, bc = 0;
        for (int b = 255; b >= 0; --b) {
            if (cum + sm_hist[b] >= top_k) { bc = b; break; }
            cum += sm_hist[b];
        }
        sm_bcut = bc;
        sm_rem  = top_k - cum;
    }
    __syncthreads();
    int bc1 = sm_bcut;
    int rem1 = sm_rem;
    float step1 = (hi - lo) / 255.0f;
    float lo2 = lo + float(bc1) * step1;
    float hi2 = (bc1 == 255) ? hi : (lo + float(bc1 + 1) * step1);

    // Pass 3: Fine 256-bin histogram inside [lo2, hi2]
    sm_hist[tid] = 0;
    __syncthreads();
    float inv_span2 = (hi2 > lo2 + 1e-12f) ? (255.0f / (hi2 - lo2)) : 0.0f;
    if (inv_span2 > 0.0f) {
        for (int i = tid; i < n_kv; i += 256) {
            float v = srow[i];
            if (v >= lo2 && v <= hi2) {
                int b = __float2int_rd((v - lo2) * inv_span2);
                b = max(0, min(255, b));
                atomicAdd(&sm_hist[b], 1);
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        int cum = 0, bc = 0;
        for (int b = 255; b >= 0; --b) {
            if (cum + sm_hist[b] >= rem1) { bc = b; break; }
            cum += sm_hist[b];
        }
        sm_bcut = bc;
        sm_write_pos = 0;
    }
    __syncthreads();
    float step2 = (hi2 - lo2) / 255.0f;
    float thresh = (inv_span2 > 0.0f) ? (lo2 + float(sm_bcut) * step2) : lo2;
    float thresh_hi = thresh + step2;

    // Pass 4: Gather strictly above fine bucket first, then boundary elements up to top_k
    for (int i = tid; i < n_kv; i += 256) {
        if (srow[i] > thresh_hi) {
            int p = atomicAdd(&sm_write_pos, 1);
            if (p < top_k) irow[p] = i;
        }
    }
    __syncthreads();
    if (sm_write_pos < top_k) {
        for (int i = tid; i < n_kv; i += 256) {
            float v = srow[i];
            if (v >= thresh && v <= thresh_hi) {
                int p = atomicAdd(&sm_write_pos, 1);
                if (p < top_k) irow[p] = i;
            }
        }
        __syncthreads();
    }
    if (sm_write_pos < top_k) {
        for (int i = tid; i < n_kv; i += 256) {
            if (srow[i] < thresh && srow[i] >= lo2) {
                int p = atomicAdd(&sm_write_pos, 1);
                if (p < top_k) irow[p] = i;
            }
        }
        __syncthreads();
    }
    int filled = sm_write_pos;
    for (int p = filled + tid; p < top_k; p += 256) irow[p] = -1;
}

// ============================================================================
// WMMA FlashAttention-2 for NoPE MQA (16Q / 1KV, hd=256, dense & sparse top-2048!)
// Loads K/V ONCE for all 16 Q heads -> 16x less KV DRAM traffic + FP16 WMMA Tensor Cores!
// Grid: T, Block: 128 (4 waves), LDS: 32.7 KB (2 blocks/CU!).
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_nc_mqa_flash2_wmma(
    const float* __restrict__ q_buf,       // [T, 16, 256]
    const __half* __restrict__ k_cache,    // [max_ctx, 256]
    const __half* __restrict__ v_cache,    // [max_ctx, 256]
    const int32_t* __restrict__ idx_list,  // optional [T, top_k]
    int top_k,
    float* __restrict__ out_buf,           // [T, 16, 256]
    int pos0, int T)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int q_pos = pos0 + t;
    bool sparse = (idx_list != nullptr) && (q_pos + 1 > top_k);
    int total_k = sparse ? top_k : (q_pos + 1);
    int n_iters = (total_k + 63) >> 6;

    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int ln15 = lane & 15, hi = lane >> 4;

    __shared__ __half sQ[16][264];    //  8,448 B (all 16 Q heads!)
    __shared__ union {
        struct {
            __half sK[64][136];       // 17,408 B
            float  sS[16][64];        //  4,096 B
        } qk;                         // 21,504 B
        __half sVT[128][72];          // 18,432 B
    } sh;
    __shared__ __half  sP[16][72];    //  2,304 B
    __shared__ int32_t s_kv[64];      //    256 B
    __shared__ float   s_m[16], s_l[16], s_alpha[16]; // 192 B -> 32,704 B <= 32 KB!

    // Load all 16 Q heads * (1/sqrt(256)=0.0625) into sQ[16][256]
    {
        int qr = tid >> 3, qc = (tid & 7) * 32; // 16 rows x 8 threads/row x 32 floats
        const float4* qs = reinterpret_cast<const float4*>(q_buf + (size_t(t) * 16 + qr) * 256 + qc);
        __half2* qd = reinterpret_cast<__half2*>(&sQ[qr][qc]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 v = qs[i];
            qd[2 * i]     = __floats2half2_rn(v.x * 0.0625f, v.y * 0.0625f);
            qd[2 * i + 1] = __floats2half2_rn(v.z * 0.0625f, v.w * 0.0625f);
        }
        if (tid < 16) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    }
    __syncthreads();

    f32x8 O_acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) O_acc[j] = {};

    const int32_t* ilist = sparse ? (idx_list + size_t(t) * top_k) : nullptr;
    int kr = tid >> 1, kc_off = (tid & 1) * 64;

    for (int it = 0; it < n_iters; ++it) {
        if (tid < 64) {
            int idx = it * 64 + tid;
            int kp = -1;
            if (idx < total_k) {
                kp = sparse ? ilist[idx] : idx;
                if (kp < 0 || kp > q_pos) kp = -1;
            }
            s_kv[tid] = kp;
        }
        __syncthreads();

        int kv_pos_load = s_kv[kr];
        const uint4* ks_base = (kv_pos_load >= 0) ? reinterpret_cast<const uint4*>(k_cache + size_t(kv_pos_load) * 256 + kc_off) : nullptr;
        uint4 k_pf[8];
        {
            uint4* kd = reinterpret_cast<uint4*>(&sh.qk.sK[kr][kc_off]);
            if (ks_base) {
                #pragma unroll
                for (int q = 0; q < 8; ++q) kd[q] = ks_base[q];
            } else {
                #pragma unroll
                for (int q = 0; q < 8; ++q) kd[q] = {0, 0, 0, 0};
            }
        }
        __syncthreads();
        if (ks_base) {
            const uint4* ks1 = ks_base + 16;
            #pragma unroll
            for (int q = 0; q < 8; ++q) k_pf[q] = ks1[q];
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) k_pf[q] = {0, 0, 0, 0};
        }

        f32x8 sc = {};
        int col0 = wave * 16;
        #pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            f16x16 qa = lds_load_f16x16(&sQ[ln15][dk]);
            f16x16 kb = lds_load_f16x16(&sh.qk.sK[col0 + ln15][dk]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, sc);
        }
        __syncthreads();
        {
            uint4* kd = reinterpret_cast<uint4*>(&sh.qk.sK[kr][kc_off]);
            #pragma unroll
            for (int q = 0; q < 8; ++q) kd[q] = k_pf[q];
        }
        __syncthreads();
        #pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            f16x16 qa = lds_load_f16x16(&sQ[ln15][128 + dk]);
            f16x16 kb = lds_load_f16x16(&sh.qk.sK[col0 + ln15][dk]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, sc);
        }
        __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh.qk.sS[i * 2 + hi][wave * 16 + ln15] = sc[i];
        }
        __syncthreads();

        // 128-thread parallel softmax across all 16 Q heads (4 waves x 4 heads)
        bool v0_ok = (s_kv[lane] >= 0), v1_ok = (s_kv[lane + 32] >= 0);
        #pragma unroll
        for (int kh = 0; kh < 4; ++kh) {
            int r = wave * 4 + kh;
            float v0 = v0_ok ? sh.qk.sS[r][lane]      : -1e30f;
            float v1 = v1_ok ? sh.qk.sS[r][lane + 32] : -1e30f;
            float m_blk = fmaxf(v0, v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) m_blk = fmaxf(m_blk, __shfl_xor(m_blk, off, 32));
            float m_old = s_m[r], m_cur = fmaxf(m_old, m_blk);
            float p0 = v0_ok ? __expf(v0 - m_cur) : 0.0f;
            float p1 = v1_ok ? __expf(v1 - m_cur) : 0.0f;
            float l_add = p0 + p1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) l_add += __shfl_xor(l_add, off, 32);
            sP[r][lane]      = __float2half(p0);
            sP[r][lane + 32] = __float2half(p1);
            if (lane == 0) {
                float alpha = (m_old > -1e29f) ? __expf(m_old - m_cur) : 0.0f;
                s_m[r] = m_cur;
                s_l[r] = s_l[r] * alpha + l_add;
                s_alpha[r] = alpha;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = s_alpha[i * 2 + hi];
            #pragma unroll
            for (int j = 0; j < 4; ++j) O_acc[j][i] *= a;
        }

        #pragma unroll
        for (int d_half = 0; d_half < 2; ++d_half) {
            int d0 = d_half * 128;
            if (kv_pos_load >= 0) {
                const uint4* vs = reinterpret_cast<const uint4*>(v_cache + size_t(kv_pos_load) * 256 + d0 + kc_off);
                #pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    __half buf[32];
                    *reinterpret_cast<uint4*>(buf + 0)  = vs[sub * 4 + 0];
                    *reinterpret_cast<uint4*>(buf + 8)  = vs[sub * 4 + 1];
                    *reinterpret_cast<uint4*>(buf + 16) = vs[sub * 4 + 2];
                    *reinterpret_cast<uint4*>(buf + 24) = vs[sub * 4 + 3];
                    int base_d = kc_off + sub * 32;
                    #pragma unroll
                    for (int i = 0; i < 32; ++i) sh.sVT[base_d + i][kr] = buf[i];
                }
            } else {
                #pragma unroll
                for (int i = 0; i < 64; ++i) sh.sVT[kc_off + i][kr] = __float2half(0.0f);
            }
            __syncthreads();
            if (d_half == (wave >> 1)) {
                int dl0 = (wave & 1) * 64;
                #pragma unroll
                for (int rk = 0; rk < 64; rk += 16) {
                    f16x16 pa = lds_load_f16x16(&sP[ln15][rk]);
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        f16x16 vb = lds_load_f16x16(&sh.sVT[dl0 + j * 16 + ln15][rk]);
                        O_acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, O_acc[j]);
                    }
                }
            }
            __syncthreads();
        }
    }

    int w_d = wave * 64;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = i * 2 + hi;
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        float* out_r = out_buf + (size_t(t) * 16 + r) * 256 + w_d;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            out_r[j * 16 + ln15] = O_acc[j][i] * inv_l;
        }
    }
}

// NoPE MQA Attention (16 Q heads, 1 KV head, hd=256, scale=1/sqrt(256)=0.0625)
// Supports both dense [0..q_pos] (when idx_indices == nullptr) and sparse top-2048!
// 4 waves x 32 lanes (128 threads) per (qh, t): each lane owns 8 contiguous dims (256/32 = 8)!
// Grid: dim3(16, T), Block: 128.
__global__ void k_nc_mqa_attn(
    const float* __restrict__ q_buf,       // [T, 16, 256]
    const __half* __restrict__ k_cache,    // [max_ctx, 256]
    const __half* __restrict__ v_cache,    // [max_ctx, 256]
    const int32_t* __restrict__ idx_list,  // optional [T, top_k]
    int top_k,
    float* __restrict__ out_buf,           // [T, 16, 256]
    const int32_t* __restrict__ d_pos0, int pos0_imm, int T)
{
    int qh = blockIdx.x;
    int t  = blockIdx.y;
    if (qh >= 16 || t >= T) return;

    int pos0 = d_pos0 ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + t;
    bool sparse = (idx_list != nullptr) && (q_pos + 1 > top_k);
    int total_k = sparse ? top_k : (q_pos + 1);

    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int d0 = lane * 8;
    const float scale = 0.0625f; // 1 / sqrt(256)

    const float* qr = q_buf + (size_t(t) * 16 + qh) * 256 + d0;
    float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];
    float q4 = qr[4], q5 = qr[5], q6 = qr[6], q7 = qr[7];

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0, o1 = 0, o2 = 0, o3 = 0, o4 = 0, o5 = 0, o6 = 0, o7 = 0;

    for (int idx = wave; idx < total_k; idx += 4) {
        int kpos = sparse ? idx_list[size_t(t) * top_k + idx] : idx;
        if (kpos < 0 || kpos > q_pos) continue;
        size_t off = size_t(kpos) * 256 + d0;
        uint4 kv = *reinterpret_cast<const uint4*>(k_cache + off);
        uint4 vv = *reinterpret_cast<const uint4*>(v_cache + off);
        __half2 kh0, kh1, kh2, kh3, vh0, vh1, vh2, vh3;
        memcpy(&kh0, &kv.x, 4); memcpy(&kh1, &kv.y, 4); memcpy(&kh2, &kv.z, 4); memcpy(&kh3, &kv.w, 4);
        memcpy(&vh0, &vv.x, 4); memcpy(&vh1, &vv.y, 4); memcpy(&vh2, &vv.z, 4); memcpy(&vh3, &vv.w, 4);
        float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1), kf2 = __half22float2(kh2), kf3 = __half22float2(kh3);
        float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1), vf2 = __half22float2(vh2), vf3 = __half22float2(vh3);

        float dot = q0*kf0.x + q1*kf0.y + q2*kf1.x + q3*kf1.y + q4*kf2.x + q5*kf2.y + q6*kf3.x + q7*kf3.y;
        dot = __shfl(warp_sum32(dot), 0, 32) * scale;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float beta  = expf(dot - m_new);
        o0 = o0 * alpha + beta * vf0.x; o1 = o1 * alpha + beta * vf0.y;
        o2 = o2 * alpha + beta * vf1.x; o3 = o3 * alpha + beta * vf1.y;
        o4 = o4 * alpha + beta * vf2.x; o5 = o5 * alpha + beta * vf2.y;
        o6 = o6 * alpha + beta * vf3.x; o7 = o7 * alpha + beta * vf3.y;
        l_w = l_w * alpha + beta;
        m_w = m_new;
    }

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][256];
    if (lane == 0) { sm_m[wave] = m_w; sm_l[wave] = l_w; }
    sm_o[wave][d0 + 0] = o0; sm_o[wave][d0 + 1] = o1; sm_o[wave][d0 + 2] = o2; sm_o[wave][d0 + 3] = o3;
    sm_o[wave][d0 + 4] = o4; sm_o[wave][d0 + 5] = o5; sm_o[wave][d0 + 6] = o6; sm_o[wave][d0 + 7] = o7;
    __syncthreads();

    if (wave == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - mg) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - mg) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - mg) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - mg) : 0.0f;
        float lg = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;

        float* dst = out_buf + (size_t(t) * 16 + qh) * 256 + d0;
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            dst[k] = (w0 * sm_o[0][d0 + k] + w1 * sm_o[1][d0 + k] +
                      w2 * sm_o[2][d0 + k] + w3 * sm_o[3][d0 + k]) * inv_l;
        }
    }
}

// ============================================================================
// Latent 512-Expert Native MXFP4 MoE Kernels (top-10, d_lat=768, f_exp=4096)
// ============================================================================

// Warp-parallel Sigmoid router + score-space bias top-10 selection + normalization!
// 1 warp (32 lanes) per token, 16 experts/lane in registers -> ZERO LDS, ZERO __syncthreads(), 32x faster!
// Grid: T, Block: 32.
__global__ void k_nc_moe_top10_sigmoid(
    const float* __restrict__ logits,  // [T, 512]
    const float* __restrict__ bias,    // [512]
    int32_t* __restrict__ out_ids,     // [T, 10]
    float* __restrict__ out_w,         // [T, 10]
    int T, int n_exp, int top_k, float w_scale, bool bias_on_logits)
{
    int t = blockIdx.x;
    int lane = threadIdx.x;
    if (t >= T) return;

    const float* lrow = logits + size_t(t) * n_exp;
    float sc[16], pr[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        int e = lane + i * 32;
        if (e < n_exp) {
            float l = lrow[e];
            float b = bias ? bias[e] : 0.0f;
            float p = 1.0f / (1.0f + __expf(-l));
            pr[i] = p;
            sc[i] = bias_on_logits ? (1.0f / (1.0f + __expf(-(l + b)))) : (p + b);
        } else {
            pr[i] = 0.0f;
            sc[i] = -1e30f;
        }
    }

    int32_t sel_id[16];
    float   sel_p[16];
    float   p_sum = 0.0f;
    for (int k = 0; k < top_k; ++k) {
        float best_s = sc[0];
        int   best_i = 0;
        #pragma unroll
        for (int i = 1; i < 16; ++i) {
            if (sc[i] > best_s) { best_s = sc[i]; best_i = i; }
        }
        int   best_e = lane + best_i * 32;
        float best_p = pr[best_i];
        #pragma unroll
        for (int off = 16; off > 0; off >>= 1) {
            float os = __shfl_xor(best_s, off, 32);
            int   oe = __shfl_xor(best_e, off, 32);
            float op = __shfl_xor(best_p, off, 32);
            if (os > best_s || (os == best_s && oe < best_e)) {
                best_s = os; best_e = oe; best_p = op;
            }
        }
        if ((best_e & 31) == lane) {
            sc[best_e >> 5] = -1e30f;
        }
        sel_id[k] = best_e;
        sel_p[k]  = best_p;
        p_sum += best_p;
    }

    float inv_sum = (p_sum > 1e-20f) ? (w_scale / p_sum) : 0.0f;
    if (lane < top_k) {
        out_ids[size_t(t) * top_k + lane] = sel_id[lane];
        out_w[size_t(t) * top_k + lane]   = sel_p[lane] * inv_sum;
    }
}

// Native GPU MXFP4 Expert Up Projection + ReLU-tanh-16 Squared Activation!
// Optimized for Strix Halo (gfx1151):
// Bit-exact register MXFP4 nibble decode: {0,1,2,3,4,6,8,12} * (-1)^(q>>3).
// ZERO LDS lookups, ZERO bank conflicts, 4 single-cycle VALU instructions!
__device__ __forceinline__ float decode_mxfp4_nibble(uint32_t q) {
    uint32_t mag = (0xC8643210u >> ((q & 7u) << 2)) & 0xFu;
    uint32_t bits = __float_as_uint(float(mag)) ^ ((q & 8u) << 28);
    return __uint_as_float(bits);
}

// 4-byte aligned load of a 17-byte MXFP4 block (1B e8m0 scale + 16B packed nibbles).
__device__ __forceinline__ void load_mxfp4_blk_aligned(
    const uint8_t* bp, uint8_t& e_out, uint4& q_out)
{
    uintptr_t addr = reinterpret_cast<uintptr_t>(bp);
    uint32_t off = uint32_t(addr & 3u);
    const uint32_t* p4 = reinterpret_cast<const uint32_t*>(addr - off);
    uint32_t u0 = p4[0], u1 = p4[1], u2 = p4[2], u3 = p4[3], u4 = p4[4];
    e_out = uint8_t((u0 >> (off * 8u)) & 0xFFu);
    if (off == 3u) {
        q_out = make_uint4(u1, u2, u3, u4);
    } else {
        uint32_t sh  = (off + 1u) * 8u;
        uint32_t rsh = 32u - sh;
        q_out.x = (u0 >> sh) | (u1 << rsh);
        q_out.y = (u1 >> sh) | (u2 << rsh);
        q_out.z = (u2 >> sh) | (u3 << rsh);
        q_out.w = (u3 >> sh) | (u4 << rsh);
    }
}

// Exact e8m0 scale 2^(x - 127) in FP16 for E2M1 {0, 0.5, 1, 1.5, 2, 3, 4, 6}!
__device__ __forceinline__ __half d_e8m0_to_fp16_full(uint8_t x) {
    float f = (x == 0) ? 5.877471754111438e-39f : __uint_as_float(uint32_t(x) << 23);
    return __float2half(f);
}

// 6-instruction RDNA3.5 v_perm_b32 E2M1 FP16 decode for 4 MXFP4 nibbles in a uint32_t -> 2 x __half2!
// 6.3x fewer VALU ops than scalar FP32 nibble decode; ZERO LDS, ZERO bank conflicts!
__device__ __forceinline__ void mxfp4_unpack_4_half2(
    uint32_t word, uint32_t sh, __half2 scale2, __half2& h_lo, __half2& h_hi)
{
    uint32_t n  = (word >> sh) & 0x0F0F0F0Fu;
    uint32_t m  = n & 0x07070707u;
    uint32_t s4 = (n & 0x08080808u) << 4;
    uint32_t hb = __builtin_amdgcn_perm(0x46444240u, 0x3E3C3800u, m) | s4;
    uint32_t p0 = __builtin_amdgcn_perm(0u, hb, 0x01040004u);
    uint32_t p1 = __builtin_amdgcn_perm(0u, hb, 0x03040204u);
    h_lo = __hmul2(__builtin_bit_cast(__half2, p0), scale2);
    h_hi = __hmul2(__builtin_bit_cast(__half2, p1), scale2);
}

// Decode one K16 half of an MXFP4 block in VGPRs via v_perm_b32 + 1-cycle v_permlanex16 swap!
__device__ __forceinline__ void wmma_decode_mxfp4_pair_reg(
    uint4 q16, uint8_t e_byte, int f_c, f16x16& a_lo, f16x16& a_hi)
{
    const __half2 scale2 = __half2half2(d_e8m0_to_fp16_full(e_byte));
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
    const uint32_t sh = 4u * uint32_t(f_c);
    __half2 h[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        mxfp4_unpack_4_half2(words[i], sh, scale2, h[2 * i + 0], h[2 * i + 1]);
    }
    using v8u = uint32_t __attribute__((ext_vector_type(8)));
    v8u own, peer;
    memcpy(&own, &h[0], 32);
    #pragma unroll
    for (int i = 0; i < 8; ++i) peer[i] = wmma_swap_halves(own[i]);
    a_lo = __builtin_bit_cast(f16x16, own);
    a_hi = __builtin_bit_cast(f16x16, peer);
}

// Native GPU MXFP4 Expert Up Projection + ReLU-tanh-16 Squared:
// - 8 rows/CTA (2 rows/wave), bank-conflict-free sm_x[32*33], register MXFP4 decode!
// Grid: dim3((FF + 7) / 8, top_k, T), Block: 128.
__global__ void k_nc_moe_up_mxfp4(
    const uint8_t* __restrict__ W_exps, // [n_exp, FF, K_lat] MXFP4
    size_t exp_stride_bytes, size_t row_bytes,
    const float* __restrict__ latent,   // [T, K_lat]
    const int32_t* __restrict__ exp_ids,// [T, top_k]
    float* __restrict__ inter_out,      // [T, top_k, FF]
    int T, int top_k, int K_lat, int FF, float clamp_lim)
{
    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int row0 = blockIdx.x * 8 + wave * 2;
    int slot = blockIdx.y;
    int t    = blockIdx.z;
    if (slot >= top_k || t >= T) return;

    // Padded 33-float stride per 32-float block eliminates 24-way LDS bank conflicts!
    __shared__ float sm_x[32 * 33];
    const float* xrow = latent + size_t(t) * K_lat;
    for (int i = tid; i < K_lat; i += 128) {
        sm_x[(i >> 5) * 33 + (i & 31)] = xrow[i];
    }

    int eid = exp_ids[size_t(t) * top_k + slot];
    int nb = K_lat >> 5; // 24 for K_lat=768
    int n_u32 = int(row_bytes >> 2); // 102 for K_lat=768 (408B)
    const uint8_t* ebase = W_exps + size_t(eid) * exp_stride_bytes;

    __shared__ uint32_t s_w32[4][136];
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < 2; ++rr) {
        int row = row0 + rr;
        if (row >= FF) break;
        const uint32_t* w32 = reinterpret_cast<const uint32_t*>(ebase + size_t(row) * row_bytes);
        for (int i = lane; i < n_u32; i += 32) s_w32[wave][i] = w32[i];
        __syncwarp();
        float acc = 0.0f;
        if (lane < nb) {
            uint8_t eb; uint4 q16;
            load_mxfp4_blk_aligned(reinterpret_cast<const uint8_t*>(s_w32[wave]) + lane * 17, eb, q16);
            float d = d_e8m0_to_fp32_half(eb);
            const float* xb = sm_x + lane * 33;
            const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
            float sb = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t w = words[i];
                int j0 = i * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t qb = (w >> (k * 8)) & 0xFFu;
                    sb = fmaf(decode_mxfp4_nibble(qb & 0xFu), xb[j0 + k],      sb);
                    sb = fmaf(decode_mxfp4_nibble(qb >> 4),   xb[j0 + k + 16], sb);
                }
            }
            acc = d * sb;
        }
        acc = warp_sum32(acc);
        if (lane == 0) {
            float y = (clamp_lim > 0.0f) ? (clamp_lim * tanhf(acc / clamp_lim)) : acc;
            inter_out[(size_t(t) * top_k + slot) * FF + row] = (y > 0.0f) ? (y * y) : 0.0f;
        }
    }
}

// Native GPU MXFP4 Expert Down Projection — 8 rows/CTA, bank-conflict-free sm_x[32*33], register decode!
// Grid: dim3((K_lat + 7) / 8, top_k, T), Block: 128.
__global__ void k_nc_moe_down_mxfp4_split(
    const uint8_t* __restrict__ W_exps, // [n_exp, K_lat, FF] MXFP4
    size_t exp_stride_bytes, size_t row_bytes,
    const float* __restrict__ inter,    // [T, top_k, FF]
    const int32_t* __restrict__ exp_ids,// [T, top_k]
    const float* __restrict__ exp_w,    // [T, top_k]
    float* __restrict__ part_out,       // [T, top_k, K_lat]
    int T, int top_k, int K_lat, int FF)
{
    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int row0 = blockIdx.x * 8 + wave * 2;
    int slot = blockIdx.y;
    int t    = blockIdx.z;
    if (slot >= top_k || t >= T) return;

    int eid = exp_ids[size_t(t) * top_k + slot];
    float wt = exp_w[size_t(t) * top_k + slot];
    const uint8_t* ebase = W_exps + size_t(eid) * exp_stride_bytes;
    const uint8_t* wrow0 = (row0 < K_lat)     ? (ebase + size_t(row0) * row_bytes)     : nullptr;
    const uint8_t* wrow1 = (row0 + 1 < K_lat) ? (ebase + size_t(row0 + 1) * row_bytes) : nullptr;
    const float* xrow = inter + (size_t(t) * top_k + slot) * FF;

    __shared__ float sm_x[32 * 33];
    __shared__ uint32_t s_w32[4][136];

    int nb = FF >> 5; // 128 for FF=4096
    float acc0 = 0.0f, acc1 = 0.0f;
    for (int c = 0; c < nb; c += 32) {
        int chunk_blks = min(32, nb - c);
        int chunk_el = chunk_blks << 5;
        const float* xsrc = xrow + (c << 5);
        for (int i = tid; i < chunk_el; i += 128) {
            sm_x[(i >> 5) * 33 + (i & 31)] = xsrc[i];
        }
        int n_u32 = (chunk_blks * 17 + 3) >> 2;
        if (wrow0) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(wrow0 + size_t(c) * 17);
            for (int i = lane; i < n_u32; i += 32) s_w32[wave][i] = w32[i];
        }
        __syncthreads();
        if (wrow0 && lane < chunk_blks) {
            uint8_t eb; uint4 q16;
            load_mxfp4_blk_aligned(reinterpret_cast<const uint8_t*>(s_w32[wave]) + lane * 17, eb, q16);
            float d = d_e8m0_to_fp32_half(eb);
            const float* xb = sm_x + lane * 33;
            const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
            float sb = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t w = words[i];
                int j0 = i * 4;
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    uint32_t qb = (w >> (k * 8)) & 0xFFu;
                    sb = fmaf(decode_mxfp4_nibble(qb & 0xFu), xb[j0 + k],      sb);
                    sb = fmaf(decode_mxfp4_nibble(qb >> 4),   xb[j0 + k + 16], sb);
                }
            }
            acc0 += d * sb;
        }
        if (wrow1) {
            const uint32_t* w32 = reinterpret_cast<const uint32_t*>(wrow1 + size_t(c) * 17);
            for (int i = lane; i < n_u32; i += 32) s_w32[wave][i] = w32[i];
            __syncwarp();
            if (lane < chunk_blks) {
                uint8_t eb; uint4 q16;
                load_mxfp4_blk_aligned(reinterpret_cast<const uint8_t*>(s_w32[wave]) + lane * 17, eb, q16);
                float d = d_e8m0_to_fp32_half(eb);
                const float* xb = sm_x + lane * 33;
                const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
                float sb = 0.0f;
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    uint32_t w = words[i];
                    int j0 = i * 4;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        uint32_t qb = (w >> (k * 8)) & 0xFFu;
                        sb = fmaf(decode_mxfp4_nibble(qb & 0xFu), xb[j0 + k],      sb);
                        sb = fmaf(decode_mxfp4_nibble(qb >> 4),   xb[j0 + k + 16], sb);
                    }
                }
                acc1 += d * sb;
            }
        }
        __syncthreads();
    }
    if (wrow0) {
        acc0 = warp_sum32(acc0);
        if (lane == 0) part_out[(size_t(t) * top_k + slot) * K_lat + row0] = wt * acc0;
    }
    if (wrow1) {
        acc1 = warp_sum32(acc1);
        if (lane == 0) part_out[(size_t(t) * top_k + slot) * K_lat + row0 + 1] = wt * acc1;
    }
}

// ============================================================================
// Double-Buffered Software-Pipelined Register-Weight MXFP4 -> FP16 WMMA MoE!
// - BN=64  -> 128(N) x  64(T): optimal for T <= 2560 (all 8 waves busy!)
// - BN=128 ->  64(N) x 128(T): optimal for T > 2560 (reads 48GB MXFP4 weights ONCE!)
// - Full fetch<1-S> / compute<S> overlap, 18.4 KB LDS (3 blocks/CU), 0 spills!
// Grid: dim3(N_out / BM, n_tasks), Block: 256 (8 waves)
// ============================================================================
template<bool APPLY_ACT, int BN>
__global__ void __launch_bounds__(256) k_nc_moe_wmma_mxfp4(
    const uint8_t* __restrict__ W_exps, size_t rb, size_t exp_stride,
    const __half* __restrict__ X_fp16,
    const int32_t* __restrict__ pad_to_pair,
    const MoETask* __restrict__ tasks, int n_tasks,
    __half* __restrict__ Y_pad_fp16,
    int K_in, int N_out, int top_k, float clamp_lim)
{
    constexpr int BM = (BN == 128) ? 64 : 128;
    constexpr int BK = 2;
    constexpr int A_ITERS = BN >> 5;                 // 2 for BN=64, 4 for BN=128
    const int NB = K_in >> 5;
    constexpr int ACT_STRIDE = BN + 1;               // 65 or 129 uint4
    constexpr int ACT_U4     = BK * 4 * ACT_STRIDE;  // 8,320 B (BN=64) or 16,512 B (BN=128)
    constexpr int EPI_STRIDE = BM + 8;               // 136 (BN=64) or 72 (BN=128) halfs
    constexpr int EPI_HALFS  = BN * EPI_STRIDE;      // 17,408 B (BN=64) or 18,432 B (BN=128)

    int tidx = blockIdx.y;
    if (tidx >= n_tasks) return;
    MoETask tk = tasks[tidx];
    int e = tk.exp_id, t0 = tk.start, m = tk.count;
    int bn = blockIdx.x * BM;

    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int f_c = half_id ^ (sub_lane & 1);
    int wave_n = (BN == 128) ? (wave & 3) : wave;
    int wave_t = (BN == 128) ? (wave >> 2) : 0;
    int w_t0   = wave_t * 64;
    int live_tok_tiles = min(4, max(0, (m - w_t0 + 15) >> 4));

    __shared__ int32_t s_tok[BN];
    __shared__ __attribute__((aligned(16))) union {
        uint4  s_act[ACT_U4];
        __half s_out[EPI_HALFS];
    } sh;

    if constexpr (APPLY_ACT) {
        if (tid < BN) {
            s_tok[tid] = (tid < m) ? (pad_to_pair[t0 + tid] / top_k) : -1;
        }
        __syncthreads();
    }

    const uint8_t* w_row = W_exps + size_t(e) * exp_stride + size_t(bn + wave_n * 16 + sub_lane) * rb;
    int x_t0  = tid >> 3; // 0..31
    int x_sub = tid & 7;  // 0..7
    int tok_idx[A_ITERS];
    if constexpr (APPLY_ACT) {
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) tok_idx[i] = s_tok[x_t0 + i * 32];
    }

    uint4   w_q[2][BK];
    uint8_t w_e[2][BK];
    uint4   a_data[A_ITERS];

    auto fetch_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int b = 0; b < BK; ++b) {
            load_mxfp4_blk_aligned(w_row + size_t(kb0 + b) * 17, w_e[S][b], w_q[S][b]);
        }
        int x_koff = kb0 * 32 + x_sub * 8;
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) {
            if constexpr (APPLY_ACT) {
                int tk_i = tok_idx[i];
                a_data[i] = (tk_i >= 0)
                    ? *reinterpret_cast<const uint4*>(X_fp16 + size_t(tk_i) * K_in + x_koff)
                    : make_uint4(0, 0, 0, 0);
            } else {
                int tr = x_t0 + i * 32;
                a_data[i] = (tr < m)
                    ? *reinterpret_cast<const uint4*>(X_fp16 + size_t(t0 + tr) * K_in + x_koff)
                    : make_uint4(0, 0, 0, 0);
            }
        }
    };

    f32x8 acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) acc[j] = {};

    auto compute_stage = [&]<int S>() {
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            f16x16 a_lo, a_hi;
            wmma_decode_mxfp4_pair_reg(w_q[S][kb], w_e[S][kb], f_c, a_lo, a_hi);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) continue;
                const uint4* frag = sh.s_act + (kb * 4) * ACT_STRIDE + w_t0 + j * 16 + sub_lane;
                uint4 bv[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) bv[q] = frag[q * ACT_STRIDE];
                f16x16 b_lo, b_hi;
                memcpy(&b_lo, &bv[0], 32);
                memcpy(&b_hi, &bv[2], 32);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b_lo, acc[j]);
                acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b_hi, acc[j]);
            }
        }
    };

    auto run_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int i = 0; i < A_ITERS; ++i) sh.s_act[x_sub * ACT_STRIDE + x_t0 + i * 32] = a_data[i];
        __syncthreads();
        if (kb0 + BK < NB) fetch_stage.template operator()<1 - S>(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage.template operator()<S>();
        __syncthreads();
    };

    fetch_stage.template operator()<0>(0);
    for (int kb0 = 0; kb0 < NB; kb0 += 2 * BK) {
        run_stage.template operator()<0>(kb0);
        run_stage.template operator()<1>(kb0 + BK);
    }

    // Epilogue: optional ReLU-tanh-16^2 + coalesced 16-byte uint4 stores!
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= live_tok_tiles) break;
        int tr = w_t0 + j * 16 + sub_lane;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[j][i];
            if constexpr (APPLY_ACT) {
                float y = (clamp_lim > 0.0f) ? (clamp_lim * tanhf(v / clamp_lim)) : v;
                v = (y > 0.0f) ? (y * y) : 0.0f;
            }
            sh.s_out[tr * EPI_STRIDE + wave_n * 16 + 2 * i + half_id] = __float2half_rn(v);
        }
    }
    __syncthreads();
    // Both 64*16 and 128*8 = 1024 uint4 -> 4 uint4/thread!
    constexpr int U4_SHIFT = (BN == 128) ? 3 : 4;
    constexpr int U4_MASK  = (1 << U4_SHIFT) - 1;
    #pragma unroll
    for (int unit = 0; unit < 4; ++unit) {
        int flat = unit * 256 + tid;
        int tr = flat >> U4_SHIFT;
        int c8 = (flat & U4_MASK) * 8;
        if (tr < m) {
            *reinterpret_cast<uint4*>(Y_pad_fp16 + size_t(t0 + tr) * N_out + bn + c8) =
                *reinterpret_cast<const uint4*>(sh.s_out + tr * EPI_STRIDE + c8);
        }
    }
}

// ============================================================================
// Ultra-Fast MXFP4 Decode & Verify (T=1..MAX_VERIFY, HIP-graph safe!)
// ============================================================================

// 16-row/CTA (4 rows/warp, 8 lanes/row, v_perm_b32 E2M1 decode, ZERO spills!) T=1..MAX_VERIFY MXFP4 UP!
// Requires K_lat == 768 (nb = 24 = 8 * 3).
// Grid: dim3((FF + 15) / 16, top_k, T), Block: 128.
__global__ void k_nc_moe_up_mxfp4_t1(
    const uint8_t* __restrict__ W_exps, size_t exp_stride_bytes, size_t row_bytes,
    const float* __restrict__ latent, const int32_t* __restrict__ exp_ids,
    float* __restrict__ inter_out, int top_k, int FF, float clamp_lim)
{
    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int sub  = lane >> 3; // 0..3 (4 rows per warp!)
    int sl   = lane & 7;  // 0..7 (8 lanes per row x 3 blocks = 24 blocks = 768!)
    int row  = blockIdx.x * 16 + wave * 4 + sub;
    int slot = blockIdx.y;
    int t    = blockIdx.z;
    if (slot >= top_k) return;

    __shared__ float sm_x[24 * 33];
    const float* xrow = latent + size_t(t) * 768;
    for (int i = tid; i < 768; i += 128) {
        sm_x[(i >> 5) * 33 + (i & 31)] = xrow[i];
    }
    __syncthreads();
    if (row >= FF) return;

    int pair = t * top_k + slot;
    int eid = exp_ids[pair];
    const uint8_t* wrow = W_exps + size_t(eid) * exp_stride_bytes + size_t(row) * row_bytes;
    const __half2 one2 = __floats2half2_rn(1.0f, 1.0f);
    float acc = 0.0f;
    #pragma unroll
    for (int bi = 0; bi < 3; ++bi) {
        int b = sl + bi * 8;
        uint8_t eb; uint4 q16;
        load_mxfp4_blk_aligned(wrow + size_t(b) * 17, eb, q16);
        float d = (eb == 0) ? 5.877471754111438e-39f : __uint_as_float(uint32_t(eb) << 23);
        const float* xb = sm_x + b * 33;
        const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
        float sb = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            __half2 lo0, lo1, hi0, hi1;
            mxfp4_unpack_4_half2(words[i], 0u, one2, lo0, lo1);
            mxfp4_unpack_4_half2(words[i], 4u, one2, hi0, hi1);
            float2 f0 = __half22float2(lo0), f1 = __half22float2(lo1);
            float2 g0 = __half22float2(hi0), g1 = __half22float2(hi1);
            int j0 = i * 4;
            sb = fmaf(f0.x, xb[j0 + 0], sb); sb = fmaf(f0.y, xb[j0 + 1], sb);
            sb = fmaf(f1.x, xb[j0 + 2], sb); sb = fmaf(f1.y, xb[j0 + 3], sb);
            sb = fmaf(g0.x, xb[j0 + 16], sb); sb = fmaf(g0.y, xb[j0 + 17], sb);
            sb = fmaf(g1.x, xb[j0 + 18], sb); sb = fmaf(g1.y, xb[j0 + 19], sb);
        }
        acc = fmaf(d, sb, acc);
    }
    acc += __shfl_xor(acc, 4, 32);
    acc += __shfl_xor(acc, 2, 32);
    acc += __shfl_xor(acc, 1, 32);
    if (sl == 0) {
        float y = (clamp_lim > 0.0f) ? (clamp_lim * tanhf(acc / clamp_lim)) : acc;
        inter_out[size_t(pair) * FF + row] = (y > 0.0f) ? (y * y) : 0.0f;
    }
}

// 16-row/CTA (4 rows/warp, 32 lanes/row, v_perm_b32 E2M1 decode, ZERO spills!) T=1..6 MXFP4 DOWN!
// Grid: dim3((K_lat + 15) / 16, top_k, T), Block: 128.
__global__ void k_nc_moe_down_mxfp4_t1(
    const uint8_t* __restrict__ W_exps, size_t exp_stride_bytes, size_t row_bytes,
    const float* __restrict__ inter, const int32_t* __restrict__ exp_ids,
    const float* __restrict__ exp_w, float* __restrict__ part_out,
    int top_k, int K_lat, int FF)
{
    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int row0 = blockIdx.x * 16 + wave * 4;
    int slot = blockIdx.y;
    int t    = blockIdx.z;
    if (slot >= top_k) return;

    int pair = t * top_k + slot;
    int eid = exp_ids[pair];
    float wt = exp_w[pair];
    const uint8_t* ebase = W_exps + size_t(eid) * exp_stride_bytes;
    const float* xrow = inter + size_t(pair) * FF;
    const __half2 one2 = __floats2half2_rn(1.0f, 1.0f);

    __shared__ float sm_x[32 * 33];
    int nb = FF >> 5;
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int c = 0; c < nb; c += 32) {
        const float* xsrc = xrow + (c << 5);
        for (int i = tid; i < 1024; i += 128) {
            sm_x[(i >> 5) * 33 + (i & 31)] = xsrc[i];
        }
        __syncthreads();
        const float* xb = sm_x + lane * 33;
        #pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            int row = row0 + rr;
            if (row >= K_lat) break;
            uint8_t eb; uint4 q16;
            load_mxfp4_blk_aligned(ebase + size_t(row) * row_bytes + size_t(c + lane) * 17, eb, q16);
            float d = (eb == 0) ? 5.877471754111438e-39f : __uint_as_float(uint32_t(eb) << 23);
            const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
            float sb = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                __half2 lo0, lo1, hi0, hi1;
                mxfp4_unpack_4_half2(words[i], 0u, one2, lo0, lo1);
                mxfp4_unpack_4_half2(words[i], 4u, one2, hi0, hi1);
                float2 f0 = __half22float2(lo0), f1 = __half22float2(lo1);
                float2 g0 = __half22float2(hi0), g1 = __half22float2(hi1);
                int j0 = i * 4;
                sb = fmaf(f0.x, xb[j0 + 0], sb); sb = fmaf(f0.y, xb[j0 + 1], sb);
                sb = fmaf(f1.x, xb[j0 + 2], sb); sb = fmaf(f1.y, xb[j0 + 3], sb);
                sb = fmaf(g0.x, xb[j0 + 16], sb); sb = fmaf(g0.y, xb[j0 + 17], sb);
                sb = fmaf(g1.x, xb[j0 + 18], sb); sb = fmaf(g1.y, xb[j0 + 19], sb);
            }
            acc[rr] = fmaf(d, sb, acc[rr]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int rr = 0; rr < 4; ++rr) {
        int row = row0 + rr;
        if (row < K_lat) {
            float s = warp_sum32(acc[rr]);
            if (lane == 0) part_out[size_t(pair) * K_lat + row] = wt * s;
        }
    }
}

// Unpermute & weighted-reduce FP16 down outputs [total_pairs, K_lat] -> F32 [T, K_lat]
// Grid: dim3((K_lat + 255) / 256, T), Block: 256.
__global__ void k_nc_moe_unpermute_reduce_fp16(
    const __half* __restrict__ down_pad_fp16,
    const int32_t* __restrict__ pair_to_pad,
    const float* __restrict__ exp_w,
    float* __restrict__ out_lat,
    int T, int top_k, int K_lat)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || c >= K_lat) return;
    float s = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        int p = pair_to_pad[size_t(t) * top_k + slot];
        float w = exp_w[size_t(t) * top_k + slot];
        s = fmaf(w, __half2float(down_pad_fp16[size_t(p) * K_lat + c]), s);
    }
    out_lat[size_t(t) * K_lat + c] = s;
}

// Deterministic reduction across top_k expert partials: out_lat[t, c] = sum_{slot=0..top_k-1} part[t, slot, c]
// Grid: dim3((K_lat + 255) / 256, T), Block: 256.
__global__ void k_nc_moe_reduce_sum(
    const float* __restrict__ part_in, float* __restrict__ out_lat,
    int T, int top_k, int K_lat)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || c >= K_lat) return;
    float s = 0.0f;
    for (int slot = 0; slot < top_k; ++slot) {
        s += part_in[(size_t(t) * top_k + slot) * K_lat + c];
    }
    out_lat[size_t(t) * K_lat + c] = s;
}

// Elementwise add: dst[i] = a[i] + b[i]
__global__ void k_nc_add(const float* __restrict__ a, const float* __restrict__ b, float* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = a[i] + b[i];
}

// MTP concat: out[t, 0..D-1] = e[t], out[t, D..2D-1] = h[t]
__global__ void k_nc_mtp_concat(const float* __restrict__ e, const float* __restrict__ h, float* __restrict__ out, int T, int D) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (t >= T || c >= D) return;
    out[size_t(t) * (2 * D) + c]     = e[size_t(t) * D + c];
    out[size_t(t) * (2 * D) + D + c] = h[size_t(t) * D + c];
}

} // namespace nemochonk

struct NemoChonkHipEngine {
    static constexpr int MAX_VERIFY    = 6;     // 1 anchor + up to 5 draft tokens!
    static constexpr int MAX_SNAPS     = MAX_VERIFY - 1; // 5 GDP/conv snapshots (t=0..4)
    static constexpr int MAX_MOE_PAD   = 51200; // max_batch(5120) * top_k(10) exact pairs (zero padding!)
    static constexpr int MAX_MOE_TASKS = 2048;  // <= 512 experts + 51200/64 chunks
    static constexpr int IDX_TILE_T    = 512;   // tiled indexer score buffer [512, max_ctx] (256 MiB)

    struct WRef {
        void*    d_ptr = nullptr;
        uint32_t type  = GGML_HALO_Q8_0;
        size_t   rb    = 0;
        int      K     = 0;
        int      N     = 0;
    };

    struct Layer {
        bool is_recr = true;
        bool has_ffn = false;
        bool is_moe  = false;
        int  ff_dim  = 0;

        float* attn_norm = nullptr;
        float* hc_attn_read = nullptr;
        float* hc_attn_write = nullptr;
        float* hc_attn_mix = nullptr;

        // Recurrent GDP weights & states
        WRef   gdp_qkv;      // fused [D -> 3072 + 9216 + 4608 = 16896]
        WRef   gdp_wg;       // [D -> 1536]
        WRef   gdp_wo;       // [1536 -> D]
        WRef   gdp_ab;       // fused lossless F16 [D -> 24 + 72 = 96] (alpha + beta!)
        float* ssm_a = nullptr;
        float* ssm_dt_b = nullptr;
        float* ssm_conv1d = nullptr;
        float* ssm_norm = nullptr;
        float* conv_state = nullptr;      // [3, 16896]
        float* conv_snap0 = nullptr;      // [3, 16896]
        float* gdp_state = nullptr;       // [24, 64, 128]
        float* gdp_snap0 = nullptr;       // [24, 64, 128]

        // MQA + Indexer weights & caches
        WRef    mqa_qkv;     // fused [D -> 4096 + 256 + 256 = 4608]
        WRef    mqa_wo;      // [4096 -> D]
        float*  idx_q_norm = nullptr;
        float*  idx_q_norm_b = nullptr;
        float*  idx_k_norm = nullptr;
        float*  idx_k_norm_b = nullptr;
        WRef    idx_q_b;     // [D -> 512]
        WRef    idx_k;       // [D -> 128]
        WRef    idx_proj;    // [D -> 4] F32
        __half* k_cache = nullptr;     // [max_ctx, 256]
        __half* v_cache = nullptr;     // [max_ctx, 256]
        __half* idx_k_cache = nullptr; // [max_ctx, 128]

        // FFN / MoE weights
        float* ffn_norm = nullptr;
        float* hc_ffn_read = nullptr;
        float* hc_ffn_write = nullptr;
        float* hc_ffn_mix = nullptr;
        WRef   ffn_up;       // dense [D -> 12288]
        WRef   ffn_down;     // dense [12288 -> D]

        // Latent MoE weights
        float*   hc_moe_read = nullptr;
        float*   ffn_pre_exp_norm = nullptr;
        WRef     ffn_gate_inp;     // [D -> 512] F32
        float*   exp_probs_b = nullptr;
        WRef     ffn_latent_down;  // [D -> 768]
        WRef     ffn_latent_up;    // [768 -> D]
        float*   ffn_routed_norm = nullptr;
        uint8_t* ffn_up_exps = nullptr;   // [512, 4096, 768] native MXFP4
        size_t   up_exp_stride = 0, up_row_bytes = 0;
        uint8_t* ffn_down_exps = nullptr; // [512, 768, 4096] native MXFP4
        size_t   down_exp_stride = 0, down_row_bytes = 0;
        WRef     ffn_up_shexp;     // [D -> 4096]
        WRef     ffn_down_shexp;   // [4096 -> D]
    };

    struct MtpLayer {
        bool   loaded = false;
        float* enorm = nullptr;
        float* hnorm = nullptr;
        WRef   eh_proj;          // [6144 -> 3072]
        float* shared_head_norm = nullptr;
        Layer  blk;              // blk.40 (MQA + Indexer + Latent MoE)
    };

    GGUFFile gguf;
    Qwen4Tokenizer tokenizer;
    hipStream_t stream = nullptr;
    rocblas_handle rb_handle = nullptr;

    int    n_layer = 40;
    int    n_embd = 3072;
    int    n_stream = 3;
    int    n_head = 16;
    int    head_dim = 256;
    int    n_expert = 512;
    int    n_expert_used = 10;
    int    moe_latent_size = 768;
    int    idx_n_head = 4;
    int    idx_dim = 128;
    int    idx_top_k = 2048;
    int    n_vocab = 262144;
    int    max_ctx = 131072;
    int    max_batch = 5120;
    int    draft_n_vocab = 65536;
    float  rms_eps = 1e-5f;
    float  ln_eps = 1e-6f;
    float  relu_clamp = 16.0f;
    float  expert_weights_scale = 3.16f;
    bool   router_bias_on_logits = false;
    bool   use_q4_dense = false; // default lossless HALO_Q8_0 for dense weights (or q4 if requested)

    WRef   tok_embd;
    float* hc_head_read = nullptr;
    float* output_norm = nullptr;
    WRef   lm_head;
    std::vector<Layer> layers;
    MtpLayer mtp;
    std::vector<void*> gpu_allocs;
    size_t total_gpu_bytes = 0;

    // Runtime scratch buffers
    int32_t*        d_tok_ids = nullptr;
    int32_t*        d_pos0 = nullptr;
    int32_t*        d_mtp_pos0 = nullptr;
    uint16_t*       d_streams = nullptr;    // [max_batch, 3, D] BF16 SoA!
    float*          d_cur = nullptr;        // [max_batch, D]
    float*          d_shortcut = nullptr;   // [max_batch, D]
    block_q8_1_act* d_x_q8 = nullptr;       // [max_batch, max_k/32]
    block_q8_1_act* d_shortcut_q8 = nullptr;// [MAX_VERIFY, D/32] pre-quantized MoE shortcut!
    float*          d_gdp_qkv = nullptr;    // [max_batch, 16896]
    float*          d_gdp_mixed = nullptr;  // [max_batch, 16896]
    float*          d_gdp_alpha = nullptr;  // [max_batch, 24]
    float*          d_gdp_beta = nullptr;   // [max_batch, 72]
    float*          d_gdp_gate = nullptr;   // [max_batch, 1536]
    float*          d_gdp_out = nullptr;    // [max_batch, 1536]
    float*          d_mqa_qkv = nullptr;    // [max_batch, 4608]
    float*          d_mqa_out = nullptr;    // [max_batch, 4096]
    float*          d_idx_q_ln = nullptr;   // [max_batch, D]
    float*          d_idx_q = nullptr;      // [max_batch, 512]
    float*          d_idx_k_raw = nullptr;  // [max_batch, 128]
    float*          d_idx_k = nullptr;      // [max_batch, 128]
    float*          d_idx_w = nullptr;      // [max_batch, 4]
    float*          d_idx_scores = nullptr; // [max_batch, max_ctx]
    int32_t*        d_idx_top = nullptr;    // [max_batch, 2048]
    float*          d_sub_out = nullptr;    // [max_batch, D]
    float*          d_ffn_mid = nullptr;    // [max_batch, 12288]
    float*          d_router_logits = nullptr; // [max_batch, 512]
    int32_t*        d_exp_ids = nullptr;    // [max_batch, 10]
    float*          d_exp_w = nullptr;      // [max_batch, 10]
    float*          d_latent = nullptr;     // [max_batch, 768]
    float*          d_moe_inter = nullptr;  // [max_batch, 10, 4096]
    float*          d_moe_down_part = nullptr; // [max_batch, 10, 768]
    float*          d_moe_lat_out = nullptr;// [max_batch, 768]
    float*          d_sh_mid = nullptr;     // [max_batch, 4096]
    float*          d_sh_out = nullptr;     // [max_batch, D]
    float*          d_lat_up_out = nullptr; // [max_batch, D]
    float*          d_trunk_h = nullptr;    // [MAX_VERIFY, D] unnormalized hc_head_read saved for MTP!
    float*          d_mtp_prev_h = nullptr; // [D] chunk-boundary unnormalized h for prefill MTP KV catchup
    float*          d_mtp_e = nullptr;      // [D]
    float*          d_mtp_h = nullptr;      // [D]
    float*          d_mtp_eh = nullptr;     // [2*D]
    float*          d_mtp_x = nullptr;      // [D]
    float*          d_mtp_res = nullptr;    // [D]
    float*          d_logits = nullptr;     // [MAX_VERIFY, V]
    __half*         d_w_fp16 = nullptr;     // 64 MiB prefill weight scratch
    __half*         d_x_fp16 = nullptr;
    uint8_t*        d_x_q8t = nullptr;      // W4A8 INT8-WMMA tiled Q8 activations
    // Fused MXFP4 WMMA grouped MoE prefill buffers (zero weight materialization!)
    __half*         d_moe_inter_pad_fp16 = nullptr; // [MAX_MOE_PAD, 4096]
    __half*         d_moe_down_pad_fp16  = nullptr; // [MAX_MOE_PAD, 768]
    int32_t*        d_moe_pad_to_pair    = nullptr; // [MAX_MOE_PAD]
    int32_t*        d_moe_pair_to_pad    = nullptr; // [max_batch * 10]
    MoETask*        d_moe_tasks          = nullptr; // [MAX_MOE_TASKS]
    int32_t*        h_exp_ids            = nullptr; // pinned [max_batch * 10]
    int32_t*        h_moe_pad_to_pair    = nullptr; // pinned [MAX_MOE_PAD]
    int32_t*        h_moe_pair_to_pad    = nullptr; // pinned [max_batch * 10]
    MoETask*        h_moe_tasks          = nullptr; // pinned [MAX_MOE_TASKS]
    float*          d_topk_tmp_val = nullptr;
    int32_t*        d_topk_tmp_idx = nullptr;
    float*          d_topk_val = nullptr;
    int32_t*        d_topk_idx = nullptr;
    float*          h_topk_val = nullptr;
    int32_t*        h_topk_idx = nullptr;

    hipGraphExec_t  graph_t1 = nullptr;
    hipGraphExec_t  graph_verify[MAX_VERIFY + 1] = {};
    hipGraphExec_t  graph_mtp_trunk[MAX_VERIFY] = {};
    hipGraphExec_t  graph_mtp_chain = nullptr;
    hipGraphExec_t  graph_mtp_catchup[MAX_VERIFY] = {};
    hipGraphExec_t  graph_rollback[MAX_SNAPS] = {};
    DraftCostModel  draft_cost_model;

    std::mutex mu;
    int cur_pos = 0;
    int mtp_pos = 0;
    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_gen_tokens{0};
    double last_decode_tps = 0.0;
    double last_draft_accept = 0.0;
    std::vector<float> h_full_logits;

    void* gpu_alloc(size_t bytes) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        HELIOS_NC_HIP_CHECK(hipMalloc(&p, bytes));
        gpu_allocs.push_back(p);
        total_gpu_bytes += bytes;
        return p;
    }

    ~NemoChonkHipEngine() {
        if (graph_t1) (void)hipGraphExecDestroy(graph_t1);
        for (int i = 0; i <= MAX_VERIFY; ++i) if (graph_verify[i]) (void)hipGraphExecDestroy(graph_verify[i]);
        for (int i = 0; i < MAX_VERIFY; ++i) {
            if (graph_mtp_trunk[i]) (void)hipGraphExecDestroy(graph_mtp_trunk[i]);
            if (graph_mtp_catchup[i]) (void)hipGraphExecDestroy(graph_mtp_catchup[i]);
        }
        if (graph_mtp_chain) (void)hipGraphExecDestroy(graph_mtp_chain);
        for (int i = 0; i < MAX_SNAPS; ++i) if (graph_rollback[i]) (void)hipGraphExecDestroy(graph_rollback[i]);
        for (void* p : gpu_allocs) if (p) (void)hipFree(p);
        if (h_topk_val) (void)hipHostFree(h_topk_val);
        if (h_topk_idx) (void)hipHostFree(h_topk_idx);
        if (h_exp_ids) (void)hipHostFree(h_exp_ids);
        if (h_moe_pad_to_pair) (void)hipHostFree(h_moe_pad_to_pair);
        if (h_moe_pair_to_pad) (void)hipHostFree(h_moe_pair_to_pad);
        if (h_moe_tasks) (void)hipHostFree(h_moe_tasks);
        if (rb_handle) rocblas_destroy_handle(rb_handle);
        if (stream) (void)hipStreamDestroy(stream);
    }

    float* upload_f32(const GGUFFile& g, const std::string& name) {
        const auto& tv = g.get(name);
        size_t n = size_t(tv.ne[0]) * size_t(tv.ne[1]) * size_t(tv.ne[2]) * size_t(tv.ne[3]);
        float* d = reinterpret_cast<float*>(gpu_alloc(n * sizeof(float)));
        HELIOS_NC_HIP_CHECK(hipMemcpy(d, tv.data, n * sizeof(float), hipMemcpyHostToDevice));
        return d;
    }

    WRef upload_f32_wref(const GGUFFile& g, const std::string& name) {
        const auto& tv = g.get(name);
        int K = int(tv.ne[0]), N = int(tv.ne[1]);
        size_t rb = size_t(K) * sizeof(float);
        void* d = gpu_alloc(size_t(N) * rb);
        HELIOS_NC_HIP_CHECK(hipMemcpy(d, tv.data, size_t(N) * rb, hipMemcpyHostToDevice));
        return WRef{d, GGML_F32, rb, K, N};
    }

    WRef upload_f16_concat(const GGUFFile& g, const std::vector<std::string>& names, void* d_stage, size_t stage_bytes) {
        int K = 0, N_tot = 0;
        for (const auto& nm : names) {
            const auto& tv = g.get(nm);
            if (K == 0) K = int(tv.ne[0]);
            N_tot += int(tv.ne[1]);
        }
        size_t dst_rb = size_t(K) * sizeof(__half);
        __half* dst = reinterpret_cast<__half*>(gpu_alloc(size_t(N_tot) * dst_rb));
        int row_off = 0;
        for (const auto& nm : names) {
            const auto& tv = g.get(nm);
            int N = int(tv.ne[1]);
            size_t src_rb = ggml_row_bytes(tv.type, K);
            int chunk_rows = std::max(1, int(stage_bytes / std::max<size_t>(1, src_rb)));
            for (int r0 = 0; r0 < N; r0 += chunk_rows) {
                int nr = std::min(chunk_rows, N - r0);
                HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_stage,
                    reinterpret_cast<const uint8_t*>(tv.data) + size_t(r0) * src_rb,
                    size_t(nr) * src_rb, hipMemcpyHostToDevice, stream));
                k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb,
                    dst + size_t(row_off + r0) * K, K, nr);
            }
            row_off += N;
        }
        HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
        return WRef{dst, GGML_F16, dst_rb, K, N_tot};
    }

    WRef upload_f16_wref(const GGUFFile& g, const std::string& name, void* d_stage, size_t stage_bytes) {
        return upload_f16_concat(g, {name}, d_stage, stage_bytes);
    }

    // Universal repacker: supports ANY GGUF quant (Q8_0, Q6_K, Q5_K, Q4_K, F16, BF16, F32)!
    // to_q4=true -> HALO_Q4_1_64 (GS=64, 4.50 bpw, 2x faster W4A8 INT8-WMMA & 10% smaller!)
    WRef upload_repack_dense(const GGUFFile& g, const std::vector<std::string>& names, bool to_q4, void* d_stage, size_t stage_bytes) {
        int K = 0, N_tot = 0;
        for (const auto& nm : names) {
            const auto& tv = g.get(nm);
            if (K == 0) K = int(tv.ne[0]);
            N_tot += int(tv.ne[1]);
        }
        bool use_q4_64 = to_q4 && ((K % 64) == 0);
        uint32_t dst_type = use_q4_64 ? GGML_HALO_Q4_1_64 : (to_q4 ? GGML_HALO_Q4_1 : GGML_HALO_Q8_0);
        size_t dst_rb = ggml_row_bytes(dst_type, K);
        uint8_t* dst = reinterpret_cast<uint8_t*>(gpu_alloc(size_t(N_tot) * dst_rb));
        size_t half_stage = stage_bytes >> 1;
        uint8_t* raw_buf  = reinterpret_cast<uint8_t*>(d_stage);
        __half*  fp16_buf = reinterpret_cast<__half*>(raw_buf + half_stage);
        int row_off = 0;
        for (const auto& nm : names) {
            const auto& tv = g.get(nm);
            int N = int(tv.ne[1]);
            size_t src_rb = ggml_row_bytes(tv.type, K);
            int chunk_raw  = std::max(1, int(half_stage / std::max<size_t>(1, src_rb)));
            int chunk_fp16 = std::max(1, int(half_stage / std::max<size_t>(1, size_t(K) * sizeof(__half))));
            int chunk_rows = std::min(chunk_raw, chunk_fp16);
            for (int r0 = 0; r0 < N; r0 += chunk_rows) {
                int nr = std::min(chunk_rows, N - r0);
                HELIOS_NC_HIP_CHECK(hipMemcpyAsync(raw_buf,
                    reinterpret_cast<const uint8_t*>(tv.data) + size_t(r0) * src_rb,
                    size_t(nr) * src_rb, hipMemcpyHostToDevice, stream));
                if (use_q4_64) {
                    k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                        raw_buf, tv.type, src_rb, fp16_buf, K, nr);
                    k_repack_to_halo_q4_64<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(fp16_buf), GGML_F16, size_t(K) * sizeof(__half),
                        dst + size_t(row_off + r0) * dst_rb, dst_rb, K, nr);
                } else if (to_q4) {
                    k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                        raw_buf, tv.type, src_rb, fp16_buf, K, nr);
                    k_repack_to_halo_q4<true><<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(fp16_buf), GGML_F16, size_t(K) * sizeof(__half),
                        dst + size_t(row_off + r0) * dst_rb, dst_rb, K, nr);
                } else {
                    k_repack_to_halo_q8_0<<<(nr + 3) / 4, 128, 0, stream>>>(
                        raw_buf, src_rb,
                        dst + size_t(row_off + r0) * dst_rb, dst_rb, K, nr);
                }
            }
            row_off += N;
        }
        HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
        return WRef{dst, dst_type, dst_rb, K, N_tot};
    }

    uint8_t* upload_raw_mxfp4(const GGUFFile& g, const std::string& name, size_t& exp_stride, size_t& row_bytes) {
        const auto& tv = g.get(name);
        row_bytes = ggml_row_bytes(tv.type, tv.ne[0]);
        exp_stride = row_bytes * size_t(tv.ne[1]);
        size_t total_bytes = exp_stride * size_t(tv.ne[2]);
        uint8_t* d = reinterpret_cast<uint8_t*>(gpu_alloc(total_bytes));
        HELIOS_NC_HIP_CHECK(hipMemcpy(d, tv.data, total_bytes, hipMemcpyHostToDevice));
        return d;
    }

    void linear(const WRef& W, const float* X_f32, const block_q8_1_act* X_q8, float* Y_f32, int T, bool reuse_q8t = false, __half* Y_fp16 = nullptr) {
        if (W.type == GGML_F16) {
            if (T == 1) {
                nemochonk::k_nc_gemv_f16_2row_mt<1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const __half*>(W.d_ptr), X_f32, Y_f32, W.K, W.N, 1);
            } else if (T == 2) {
                nemochonk::k_nc_gemv_f16_2row_mt<2><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const __half*>(W.d_ptr), X_f32, Y_f32, W.K, W.N, 2);
            } else if (T <= 4) {
                nemochonk::k_nc_gemv_f16_2row_mt<4><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const __half*>(W.d_ptr), X_f32, Y_f32, W.K, W.N, T);
            } else if (T <= MAX_VERIFY) {
                nemochonk::k_nc_gemv_f16_2row_mt<MAX_VERIFY><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const __half*>(W.d_ptr), X_f32, Y_f32, W.K, W.N, T);
            } else {
                // Direct F32-input x F16-weight WMMA (ZERO k_f32_to_fp16, ZERO rocBLAS!)
                nemochonk::k_nc_gemm_f16_in_f32_wmma<<<dim3((W.N + 31) / 32, (T + 63) / 64), 128, 0, stream>>>(
                    reinterpret_cast<const __half*>(W.d_ptr), X_f32, Y_f32, nullptr, 0, W.K, W.N, T);
            }
            return;
        }
        if (W.type == GGML_F32) {
            if (T == 1) {
                k_gemv_f32_2row_mt<1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const float*>(W.d_ptr), X_f32, Y_f32, W.K, W.N, 1, 1.0f);
            } else if (T == 2) {
                k_gemv_f32_2row_mt<2><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const float*>(W.d_ptr), X_f32, Y_f32, W.K, W.N, 2, 1.0f);
            } else if (T <= 4) {
                k_gemv_f32_2row_mt<4><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const float*>(W.d_ptr), X_f32, Y_f32, W.K, W.N, T, 1.0f);
            } else if (T <= MAX_VERIFY) {
                k_gemv_f32_2row_mt<MAX_VERIFY><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const float*>(W.d_ptr), X_f32, Y_f32, W.K, W.N, T, 1.0f);
            } else {
                if (!reuse_q8t) k_f32_to_fp16<<<(size_t(T) * W.K + 255) / 256, 256, 0, stream>>>(X_f32, d_x_fp16, size_t(T) * W.K);
                k_dequant_to_fp16<<<(W.N + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), GGML_F32, W.rb, d_w_fp16, W.K, W.N);
                const float alpha = 1.0f, beta = 0.0f;
                rocblas_gemm_ex(rb_handle, rocblas_operation_transpose, rocblas_operation_none,
                    W.N, T, W.K, &alpha, d_w_fp16, rocblas_datatype_f16_r, W.K,
                    d_x_fp16, rocblas_datatype_f16_r, W.K, &beta,
                    Y_f32, rocblas_datatype_f32_r, W.N, Y_f32, rocblas_datatype_f32_r, W.N,
                    rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            }
            return;
        }
        if (W.type == GGML_HALO_Q4_1_64) {
            if (T == 1) {
                k_gemv_halo_q4_4row_t1<2><<<(W.N + 15) / 16, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                return;
            } else if (T == 2) {
                if (W.N >= 1024) k_gemv_halo_q4_4row_mt<2, 2><<<(W.N + 15) / 16, 128, 0, stream>>>(reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                else             k_gemv_halo_q4_2row_mt<2, 2><<<(W.N + 7) / 8, 128, 0, stream>>>(reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 2, 1.0f);
                return;
            } else if (T == 3) {
                if (W.N >= 1024) k_gemv_halo_q4_4row_mt<3, 2><<<(W.N + 15) / 16, 128, 0, stream>>>(reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                else             k_gemv_halo_q4_2row_mt<3, 2><<<(W.N + 7) / 8, 128, 0, stream>>>(reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 3, 1.0f);
                return;
            } else if (T == 4) {
                if (W.N >= 1024) k_gemv_halo_q4_4row_mt<4, 2><<<(W.N + 15) / 16, 128, 0, stream>>>(reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                else             k_gemv_halo_q4_2row_mt<4, 2><<<(W.N + 7) / 8, 128, 0, stream>>>(reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 4, 1.0f);
                return;
            } else if (T == 5) {
                k_gemv_halo_q4_2row_mt<5, 2><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 5, 1.0f);
                return;
            } else if (T <= MAX_VERIFY) {
                k_gemv_halo_q4_2row_mt<MAX_VERIFY, 2><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, T, 1.0f);
                return;
            } else {
                // Fast N_GRP=1 W4A8 INT8-WMMA (GS=64 -> 2x RDNA3.5 matrix-core rate, direct F32->Q8!)
                if (W.N >= 128 && (W.K % 64) == 0 && T >= 64) {
                    if (!reuse_q8t) {
                        int n_tt = (T + 15) >> 4;
                        nemochonk::k_nc_quantize_f32_to_q8_tile64<<<dim3(W.K >> 6, n_tt), 64, 0, stream>>>(
                            X_f32, d_x_q8t, T, W.K);
                    }
                    dim3 grid((W.N + 127) / 128, (T + 127) / 128);
                    if (Y_fp16) {
                        k_gemm_halo_q4_w4a8_128x128<2, true><<<grid, 256, 0, stream>>>(
                            reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, nullptr, Y_fp16, W.N, T, W.K, 1.0f);
                    } else {
                        k_gemm_halo_q4_w4a8_128x128<2, false><<<grid, 256, 0, stream>>>(
                            reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, Y_f32, nullptr, W.N, T, W.K, 1.0f);
                    }
                } else {
                    if (!reuse_q8t) {
                        k_f32_to_fp16<<<(size_t(T) * W.K + 255) / 256, 256, 0, stream>>>(X_f32, d_x_fp16, size_t(T) * W.K);
                    }
                    dim3 grid((W.N + 63) / 64, (T + 63) / 64);
                    k_gemm_halo_q4_wmma_64x64<2><<<grid, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_fp16, Y_f32, W.N, T, W.K, 1.0f);
                }
                return;
            }
        }
        if (W.type == GGML_HALO_Q4_1) {
            if (T == 1) {
                k_gemv_halo_q4_4row_t1<1><<<(W.N + 15) / 16, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                return;
            } else if (T == 2) {
                if (W.N >= 1024) {
                    k_gemv_halo_q4_4row_mt<2, 1><<<(W.N + 15) / 16, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                } else {
                    k_gemv_halo_q4_2row_mt<2, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 2, 1.0f);
                }
                return;
            } else if (T == 3) {
                if (W.N >= 1024) {
                    k_gemv_halo_q4_4row_mt<3, 1><<<(W.N + 15) / 16, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                } else {
                    k_gemv_halo_q4_2row_mt<3, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 3, 1.0f);
                }
                return;
            } else if (T == 4) {
                if (W.N >= 1024) {
                    k_gemv_halo_q4_4row_mt<4, 1><<<(W.N + 15) / 16, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                } else {
                    k_gemv_halo_q4_2row_mt<4, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 4, 1.0f);
                }
                return;
            } else if (T <= MAX_VERIFY) {
                k_gemv_halo_q4_2row_mt<MAX_VERIFY, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, T, 1.0f);
                return;
            } else {
                // Fused W4A8 INT8-WMMA (2x RDNA 3.5 matrix-core rate!) with optional activation reuse!
                if (!reuse_q8t) {
                    k_f32_to_fp16<<<(size_t(T) * W.K + 255) / 256, 256, 0, stream>>>(X_f32, d_x_fp16, size_t(T) * W.K);
                }
                if (W.N >= 128 && (W.K % 64) == 0 && T >= 64) {
                    if (!reuse_q8t) {
                        int n_tt = (T + 15) >> 4;
                        k_quantize_fp16_to_q8_tile<32><<<dim3(((W.K >> 5) + 1) >> 1, n_tt), 64, 0, stream>>>(
                            d_x_fp16, d_x_q8t, T, W.K);
                    }
                    dim3 grid((W.N + 127) / 128, (T + 127) / 128);
                    k_gemm_halo_q4_w4a8_128x128<1, false><<<grid, 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, Y_f32, nullptr, W.N, T, W.K, 1.0f);
                } else {
                    dim3 grid((W.N + 63) / 64, (T + 63) / 64);
                    k_gemm_halo_q4_wmma_64x64<1><<<grid, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_fp16, Y_f32, W.N, T, W.K, 1.0f);
                }
                return;
            }
        } else if (W.type == GGML_HALO_Q8_0) {
            if (T == 1) {
                k_gemv_halo_q8_2row_ksplit_mt<1><<<(W.N + 1) / 2, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1, 1.0f);
                return;
            } else if (T == 2) {
                k_gemv_halo_q8_2row_ksplit_mt<2><<<(W.N + 1) / 2, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 2, 1.0f);
                return;
            } else if (T <= 4) {
                k_gemv_halo_q8_2row_ksplit_mt<4><<<(W.N + 1) / 2, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, T, 1.0f);
                return;
            } else if (T <= MAX_VERIFY) {
                k_gemv_halo_q8_2row_ksplit_mt<MAX_VERIFY><<<(W.N + 1) / 2, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, T, 1.0f);
                return;
            }
        }
        // Prefill GEMM via FP16 dequant + rocBLAS WMMA
        if (!reuse_q8t) k_f32_to_fp16<<<(size_t(T) * W.K + 255) / 256, 256, 0, stream>>>(X_f32, d_x_fp16, size_t(T) * W.K);
        const int max_n_tile = std::max(256, int((size_t(64ULL << 20) / 2) / std::max(1, W.K)));
        const float alpha = 1.0f, beta = 0.0f;
        for (int n0 = 0; n0 < W.N; n0 += max_n_tile) {
            int nt = std::min(max_n_tile, W.N - n0);
            k_dequant_to_fp16<<<(nt + 3) / 4, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.d_ptr) + size_t(n0) * W.rb, W.type, W.rb, d_w_fp16, W.K, nt);
            rocblas_gemm_ex(rb_handle, rocblas_operation_transpose, rocblas_operation_none,
                nt, T, W.K, &alpha, d_w_fp16, rocblas_datatype_f16_r, W.K,
                d_x_fp16, rocblas_datatype_f16_r, W.K, &beta,
                Y_f32 + n0, rocblas_datatype_f32_r, W.N, Y_f32 + n0, rocblas_datatype_f32_r, W.N,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        }
    }

    void load_layer_common(const GGUFFile& g, Layer& L, int il, bool is_draft, void* d_stage, size_t stage_bytes) {
        std::string p = "blk." + std::to_string(il) + ".";
        L.attn_norm = upload_f32(g, p + "attn_norm.weight");
        if (!is_draft) {
            L.hc_attn_read  = upload_f32(g, p + "hc_attn_read.weight");
            L.hc_attn_write = upload_f32(g, p + "hc_attn_write.weight");
            L.hc_attn_mix   = upload_f32(g, p + "hc_attn_mix.weight");
        }
        if (L.is_recr) {
            L.gdp_qkv = upload_repack_dense(g, {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.gdp_wg  = upload_repack_dense(g, {p + "attn_gate.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.gdp_wo  = upload_repack_dense(g, {p + "attn_output.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.gdp_ab  = upload_f16_concat(g, {p + "ssm_alpha.weight", p + "ssm_beta.weight"}, d_stage, stage_bytes);
            L.ssm_a      = upload_f32(g, p + "ssm_a.weight");
            L.ssm_dt_b   = upload_f32(g, p + "ssm_dt.bias");
            L.ssm_conv1d = upload_f32(g, p + "ssm_conv1d.weight");
            L.ssm_norm   = upload_f32(g, p + "ssm_norm.weight");
            L.conv_state = reinterpret_cast<float*>(gpu_alloc(3 * size_t(16896) * sizeof(float)));
            L.conv_snap0 = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_SNAPS) * 3 * size_t(16896) * sizeof(float)));
            L.gdp_state  = reinterpret_cast<float*>(gpu_alloc(size_t(24) * 64 * 128 * sizeof(float)));
            L.gdp_snap0  = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_SNAPS) * size_t(24) * 64 * 128 * sizeof(float)));
        } else {
            L.mqa_qkv      = upload_repack_dense(g, {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.mqa_wo       = upload_repack_dense(g, {p + "attn_output.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.idx_q_norm   = upload_f32(g, p + "indexer.q_norm.weight");
            L.idx_q_norm_b = upload_f32(g, p + "indexer.q_norm.bias");
            L.idx_k_norm   = upload_f32(g, p + "indexer.k_norm.weight");
            L.idx_k_norm_b = upload_f32(g, p + "indexer.k_norm.bias");
            L.idx_q_b      = upload_f16_wref(g, p + "indexer.attn_q_b.weight", d_stage, stage_bytes);
            L.idx_k        = upload_f16_wref(g, p + "indexer.attn_k.weight",   d_stage, stage_bytes);
            L.idx_proj     = upload_f16_wref(g, p + "indexer.proj.weight",     d_stage, stage_bytes);
            L.k_cache      = reinterpret_cast<__half*>(gpu_alloc(size_t(max_ctx) * 256 * sizeof(__half)));
            L.v_cache      = reinterpret_cast<__half*>(gpu_alloc(size_t(max_ctx) * 256 * sizeof(__half)));
            L.idx_k_cache  = reinterpret_cast<__half*>(gpu_alloc(size_t(max_ctx) * 128 * sizeof(__half)));
        }

        if (!L.has_ffn) return;
        L.ffn_norm = upload_f32(g, p + "ffn_norm.weight");
        if (!is_draft) {
            L.hc_ffn_read  = upload_f32(g, p + "hc_ffn_read.weight");
            L.hc_ffn_write = upload_f32(g, p + "hc_ffn_write.weight");
            L.hc_ffn_mix   = upload_f32(g, p + "hc_ffn_mix.weight");
        }
        if (!L.is_moe) {
            L.ffn_up   = upload_repack_dense(g, {p + "ffn_up.weight"},   use_q4_dense, d_stage, stage_bytes);
            L.ffn_down = upload_repack_dense(g, {p + "ffn_down.weight"}, use_q4_dense, d_stage, stage_bytes);
        } else {
            if (!is_draft) L.hc_moe_read = upload_f32(g, p + "hc_moe_read.weight");
            if (g.has(p + "ffn_pre_exp_norm.weight")) L.ffn_pre_exp_norm = upload_f32(g, p + "ffn_pre_exp_norm.weight");
            L.ffn_gate_inp    = upload_f16_wref(g, p + "ffn_gate_inp.weight", d_stage, stage_bytes);
            L.exp_probs_b     = upload_f32(g, p + "exp_probs_b.bias");
            L.ffn_latent_down = upload_repack_dense(g, {p + "ffn_latent_down.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.ffn_latent_up   = upload_repack_dense(g, {p + "ffn_latent_up.weight"},   use_q4_dense, d_stage, stage_bytes);
            L.ffn_routed_norm = upload_f32(g, p + "ffn_routed_norm.weight");
            L.ffn_up_exps     = upload_raw_mxfp4(g, p + "ffn_up_exps.weight",   L.up_exp_stride,   L.up_row_bytes);
            L.ffn_down_exps   = upload_raw_mxfp4(g, p + "ffn_down_exps.weight", L.down_exp_stride, L.down_row_bytes);
            L.ffn_up_shexp    = upload_repack_dense(g, {p + "ffn_up_shexp.weight"},   use_q4_dense, d_stage, stage_bytes);
            L.ffn_down_shexp  = upload_repack_dense(g, {p + "ffn_down_shexp.weight"}, use_q4_dense, d_stage, stage_bytes);
        }
    }

    void load(const std::string& gguf_path, int ctx_len = 131072, const std::string& mtp_path = "", bool q4_dense = false) {
        auto t0 = std::chrono::steady_clock::now();
        use_q4_dense = q4_dense;
        HELIOS_NC_HIP_CHECK(hipStreamCreate(&stream));
        rocblas_create_handle(&rb_handle);
        rocblas_set_stream(rb_handle, stream);

        gguf.open(gguf_path, /*load_vocab=*/true, /*map_data=*/true, false);
        tokenizer.init(gguf.vocab, gguf.merges, gguf.token_type);
        tokenizer.configure_from_kv(gguf.kv_u64, gguf.kv_str);

        n_layer              = int(gguf.kv_u64.at("nemochonk.block_count"));
        n_embd               = int(gguf.kv_u64.at("nemochonk.embedding_length"));
        n_stream             = int(gguf.kv_u64.at("nemochonk.hyper_connection.count"));
        n_head               = int(gguf.kv_u64.at("nemochonk.attention.head_count"));
        head_dim             = int(gguf.kv_u64.at("nemochonk.attention.key_length"));
        n_expert             = int(gguf.kv_u64.at("nemochonk.expert_count"));
        n_expert_used        = int(gguf.kv_u64.at("nemochonk.expert_used_count"));
        moe_latent_size      = int(gguf.kv_u64.at("nemochonk.moe_latent_size"));
        idx_n_head           = int(gguf.kv_u64.at("nemochonk.attention.indexer.head_count"));
        idx_dim              = int(gguf.kv_u64.at("nemochonk.attention.indexer.key_length"));
        idx_top_k            = int(gguf.kv_u64.at("nemochonk.attention.indexer.top_k"));
        n_vocab              = int(gguf.get("token_embd.weight").ne[1]);
        rms_eps              = float(gguf.kv_f64.at("nemochonk.attention.layer_norm_rms_epsilon"));
        ln_eps               = float(gguf.kv_f64.at("nemochonk.attention.layer_norm_epsilon"));
        expert_weights_scale = float(gguf.kv_f64.at("nemochonk.expert_weights_scale"));
        if (gguf.kv_str.count("nemochonk.router_bias_space")) {
            router_bias_on_logits = (gguf.kv_str.at("nemochonk.router_bias_space") == "logit");
        }
        max_ctx = std::max(4096, ctx_len);

        const auto& kv_heads_arr = gguf.kv_u64_arr.at("nemochonk.attention.head_count_kv");
        const auto& ff_arr       = gguf.kv_u64_arr.at("nemochonk.feed_forward_length");
        const auto& exp_ff_arr   = gguf.kv_u64_arr.at("nemochonk.expert_feed_forward_length");

        fprintf(stderr, "[helios-nemochonk] Loading Mistral 5 Nano (%dL, D=%d, hc=%d, %dE/%dA lat=%d, V=%d, ctx=%d, dense=%s)...\n",
                n_layer, n_embd, n_stream, n_expert, n_expert_used, moe_latent_size, n_vocab, max_ctx,
                use_q4_dense ? "HALO_Q4_1" : "HALO_Q8_0");

        const size_t stage_bytes = 128ULL << 20;
        void* d_stage = nullptr;
        HELIOS_NC_HIP_CHECK(hipMalloc(&d_stage, stage_bytes));

        tok_embd     = upload_repack_dense(gguf, {"token_embd.weight"}, false, d_stage, stage_bytes);
        hc_head_read = upload_f32(gguf, "hc_head_read.weight");
        output_norm  = upload_f32(gguf, "output_norm.weight");
        lm_head      = upload_repack_dense(gguf, {"output.weight"}, use_q4_dense, d_stage, stage_bytes);

        layers.resize(size_t(n_layer));
        for (int i = 0; i < n_layer; ++i) {
            auto& L = layers[size_t(i)];
            L.is_recr = (kv_heads_arr[size_t(i)] == 0);
            int ff = int(ff_arr[size_t(i)]);
            int ef = int(exp_ff_arr[size_t(i)]);
            L.has_ffn = (ff > 0 || ef > 0);
            L.is_moe  = (ef > 0);
            L.ff_dim  = L.is_moe ? ef : ff;
            load_layer_common(gguf, L, i, false, d_stage, stage_bytes);
        }

        // Optional MTP layer (blk.40)
        if (!mtp_path.empty() && mtp_path != "none") {
            GGUFFile mg;
            mg.open(mtp_path, false, true, false);
            std::string p = "blk." + std::to_string(n_layer) + ".";
            if (mg.has(p + "nextn.eh_proj.weight")) {
                mtp.enorm            = upload_f32(mg, p + "nextn.enorm.weight");
                mtp.hnorm            = upload_f32(mg, p + "nextn.hnorm.weight");
                mtp.eh_proj          = upload_repack_dense(mg, {p + "nextn.eh_proj.weight"}, use_q4_dense, d_stage, stage_bytes);
                mtp.shared_head_norm = upload_f32(mg, p + "nextn.shared_head_norm.weight");
                mtp.blk.is_recr = false;
                mtp.blk.has_ffn = true;
                mtp.blk.is_moe  = true;
                mtp.blk.ff_dim  = 4096;
                load_layer_common(mg, mtp.blk, n_layer, true, d_stage, stage_bytes);
                mtp.loaded = true;
                fprintf(stderr, "[helios-nemochonk] Loaded native MTP layer blk.%d (MQA + 512E MXFP4 Latent MoE)\n", n_layer);
            }
        }

        // Runtime scratch buffers
        d_tok_ids       = reinterpret_cast<int32_t*>(gpu_alloc(size_t(max_batch) * sizeof(int32_t)));
        d_pos0          = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_mtp_pos0      = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_streams       = reinterpret_cast<uint16_t*>(gpu_alloc(size_t(max_batch) * n_embd * 3 * sizeof(uint16_t)));
        d_cur           = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_shortcut      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_x_q8          = reinterpret_cast<block_q8_1_act*>(gpu_alloc(size_t(max_batch) * (12288 / 32) * sizeof(block_q8_1_act)));
        d_shortcut_q8   = reinterpret_cast<block_q8_1_act*>(gpu_alloc(size_t(MAX_VERIFY) * (n_embd / 32) * sizeof(block_q8_1_act)));
        d_gdp_qkv       = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 16896 * sizeof(float)));
        d_gdp_mixed     = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 16896 * sizeof(float)));
        d_gdp_alpha     = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 24 * sizeof(float)));
        d_gdp_beta      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 72 * sizeof(float)));
        d_gdp_gate      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 1536 * sizeof(float)));
        d_gdp_out       = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 1536 * sizeof(float)));
        d_mqa_qkv       = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 4608 * sizeof(float)));
        d_mqa_out       = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 4096 * sizeof(float)));
        d_idx_q_ln      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_idx_q         = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 512 * sizeof(float)));
        d_idx_k_raw     = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 128 * sizeof(float)));
        d_idx_k         = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 128 * sizeof(float)));
        d_idx_w         = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 4 * sizeof(float)));
        d_idx_scores    = reinterpret_cast<float*>(gpu_alloc(std::max<size_t>(128ULL << 20, size_t(IDX_TILE_T) * max_ctx * sizeof(float))));
        d_idx_top       = reinterpret_cast<int32_t*>(gpu_alloc(size_t(max_batch) * idx_top_k * sizeof(int32_t)));
        d_sub_out       = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_ffn_mid       = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 12288 * sizeof(float)));
        d_router_logits = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_expert * sizeof(float)));
        d_exp_ids       = reinterpret_cast<int32_t*>(gpu_alloc(size_t(max_batch) * n_expert_used * sizeof(int32_t)));
        d_exp_w         = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_expert_used * sizeof(float)));
        d_latent        = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * moe_latent_size * sizeof(float)));
        d_moe_inter     = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * n_expert_used * 4096 * sizeof(float)));
        d_moe_down_part = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * n_expert_used * moe_latent_size * sizeof(float)));
        d_moe_lat_out   = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * moe_latent_size * sizeof(float)));
        d_sh_mid        = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 4096 * sizeof(float)));
        d_sh_out        = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_lat_up_out    = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_trunk_h       = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * n_embd * sizeof(float)));
        d_mtp_prev_h    = reinterpret_cast<float*>(gpu_alloc(size_t(n_embd) * sizeof(float)));
        d_mtp_e         = reinterpret_cast<float*>(gpu_alloc(size_t(n_embd) * sizeof(float)));
        d_mtp_h         = reinterpret_cast<float*>(gpu_alloc(size_t(n_embd) * sizeof(float)));
        d_mtp_eh        = reinterpret_cast<float*>(gpu_alloc(size_t(2 * n_embd) * sizeof(float)));
        d_mtp_x         = reinterpret_cast<float*>(gpu_alloc(size_t(n_embd) * sizeof(float)));
        d_mtp_res       = reinterpret_cast<float*>(gpu_alloc(size_t(n_embd) * sizeof(float)));
        d_logits        = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * n_vocab * sizeof(float)));
        d_w_fp16        = reinterpret_cast<__half*>(gpu_alloc(64ULL << 20));
        d_x_fp16        = reinterpret_cast<__half*>(gpu_alloc(size_t(max_batch) * 12288 * sizeof(__half)));
        d_x_q8t         = reinterpret_cast<uint8_t*>(gpu_alloc(size_t((max_batch + 15) / 16) * (12288 / 32) * 640));
        // Fused MXFP4 WMMA grouped MoE prefill buffers
        d_moe_inter_pad_fp16 = reinterpret_cast<__half*>(gpu_alloc(size_t(MAX_MOE_PAD) * 4096 * sizeof(__half)));
        d_moe_down_pad_fp16  = reinterpret_cast<__half*>(gpu_alloc(size_t(MAX_MOE_PAD) * moe_latent_size * sizeof(__half)));
        d_moe_pad_to_pair    = reinterpret_cast<int32_t*>(gpu_alloc(size_t(MAX_MOE_PAD) * sizeof(int32_t)));
        d_moe_pair_to_pad    = reinterpret_cast<int32_t*>(gpu_alloc(size_t(max_batch) * n_expert_used * sizeof(int32_t)));
        d_moe_tasks          = reinterpret_cast<MoETask*>(gpu_alloc(size_t(MAX_MOE_TASKS) * sizeof(MoETask)));
        HELIOS_NC_HIP_CHECK(hipHostMalloc(&h_exp_ids,         size_t(max_batch) * n_expert_used * sizeof(int32_t)));
        HELIOS_NC_HIP_CHECK(hipHostMalloc(&h_moe_pad_to_pair, size_t(MAX_MOE_PAD) * sizeof(int32_t)));
        HELIOS_NC_HIP_CHECK(hipHostMalloc(&h_moe_pair_to_pad, size_t(max_batch) * n_expert_used * sizeof(int32_t)));
        HELIOS_NC_HIP_CHECK(hipHostMalloc(&h_moe_tasks,       size_t(MAX_MOE_TASKS) * sizeof(MoETask)));
        d_topk_tmp_val  = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * 32 * 32 * sizeof(float)));
        d_topk_tmp_idx  = reinterpret_cast<int32_t*>(gpu_alloc(size_t(MAX_VERIFY) * 32 * 32 * sizeof(int32_t)));
        d_topk_val      = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * 32 * sizeof(float)));
        d_topk_idx      = reinterpret_cast<int32_t*>(gpu_alloc(size_t(MAX_VERIFY) * 32 * sizeof(int32_t)));
        HELIOS_NC_HIP_CHECK(hipHostMalloc(&h_topk_val, size_t(MAX_VERIFY) * 32 * sizeof(float)));
        HELIOS_NC_HIP_CHECK(hipHostMalloc(&h_topk_idx, size_t(MAX_VERIFY) * 32 * sizeof(int32_t)));

        (void)hipFree(d_stage);
        gguf.release_data_mmaps();
        reset_state();

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-nemochonk] Ready in %.1fs (%.2f GiB GPU, mtp=%s)\n",
                ms / 1000.0, double(total_gpu_bytes) / double(1ULL << 30), mtp.loaded ? "ON" : "OFF");
    }

    void reset_state() {
        cur_pos = 0;
        mtp_pos = 0;
        for (auto& L : layers) {
            if (L.is_recr) {
                HELIOS_NC_HIP_CHECK(hipMemsetAsync(L.conv_state, 0, 3 * size_t(16896) * sizeof(float), stream));
                HELIOS_NC_HIP_CHECK(hipMemsetAsync(L.gdp_state, 0, size_t(24) * 64 * 128 * sizeof(float), stream));
            }
        }
        HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
    }

    void rollback_gdp_to_snap(int snap_idx) {
        if (snap_idx < 0 || snap_idx >= MAX_SNAPS) return;
        if (!graph_rollback[snap_idx]) {
            HELIOS_NC_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            const size_t conv_elems = 3 * size_t(16896);
            const size_t gdp_elems  = size_t(24) * 64 * 128;
            for (auto& L : layers) {
                if (L.is_recr) {
                    HELIOS_NC_HIP_CHECK(hipMemcpyAsync(L.conv_state, L.conv_snap0 + size_t(snap_idx) * conv_elems, conv_elems * sizeof(float), hipMemcpyDeviceToDevice, stream));
                    HELIOS_NC_HIP_CHECK(hipMemcpyAsync(L.gdp_state,  L.gdp_snap0  + size_t(snap_idx) * gdp_elems,  gdp_elems  * sizeof(float), hipMemcpyDeviceToDevice, stream));
                }
            }
            hipGraph_t g = nullptr;
            HELIOS_NC_HIP_CHECK(hipStreamEndCapture(stream, &g));
            HELIOS_NC_HIP_CHECK(hipGraphInstantiate(&graph_rollback[snap_idx], g, nullptr, nullptr, 0));
            HELIOS_NC_HIP_CHECK(hipGraphDestroy(g));
        }
        HELIOS_NC_HIP_CHECK(hipGraphLaunch(graph_rollback[snap_idx], stream));
    }

    void enqueue_mqa_block(const Layer& L, const float* x_f32, const block_q8_1_act* x_q8, float* out_f32,
                           int T, const int32_t* d_p0, int pos0_imm, bool run_sparse_idx, int kv_len_hint) {
        // 1. QKV projection (4096 + 256 + 256 = 4608)
        linear(L.mqa_qkv, x_f32, x_q8, d_mqa_qkv, T);
        // 2. Indexer K projection + LayerNorm (Q8_0 needs d_x_fp16 when mqa_qkv took direct F32->Q8 path!)
        bool reuse_fp16 = (T > MAX_VERIFY && !(L.mqa_qkv.type == GGML_HALO_Q4_1_64 && T >= 64));
        linear(L.idx_k, x_f32, x_q8, d_idx_k_raw, T, reuse_fp16);
        nemochonk::k_nc_layernorm<<<T, 256, 0, stream>>>(d_idx_k_raw, L.idx_k_norm, L.idx_k_norm_b, d_idx_k, T, idx_dim, ln_eps);

        const float* q_ptr = d_mqa_qkv;
        if (T == 1) {
            nemochonk::k_nc_mqa_store_kv<<<1, 256, 0, stream>>>(
                d_mqa_qkv + 4096, d_mqa_qkv + 4352, d_idx_k, L.k_cache, L.v_cache, L.idx_k_cache, d_p0, pos0_imm, 1);
        } else {
            nemochonk::k_nc_split_mqa_qkv<<<dim3((4608 + 255) / 256, T), 256, 0, stream>>>(
                d_mqa_qkv, d_mqa_out, d_sh_out, d_lat_up_out, T);
            nemochonk::k_nc_mqa_store_kv<<<T, 256, 0, stream>>>(
                d_sh_out, d_lat_up_out, d_idx_k, L.k_cache, L.v_cache, L.idx_k_cache, d_p0, pos0_imm, T);
            q_ptr = d_mqa_out;
        }

        const int32_t* sparse_list = nullptr;
        if (run_sparse_idx && kv_len_hint > idx_top_k) {
            nemochonk::k_nc_layernorm<<<T, 256, 0, stream>>>(x_f32, L.idx_q_norm, L.idx_q_norm_b, d_idx_q_ln, T, n_embd, ln_eps);
            if (T <= MAX_VERIFY) nemochonk::k_nc_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, T), 256, 0, stream>>>(d_idx_q_ln, d_x_q8, T, n_embd);
            linear(L.idx_q_b, d_idx_q_ln, d_x_q8, d_idx_q, T);
            linear(L.idx_proj, x_f32, nullptr, d_idx_w, T);
            if (T > MAX_VERIFY && !d_p0) {
                // Tiled WMMA Indexer Scorer (30x faster) + 2-level 256-bin histogram Top-2048 (6x faster)!
                for (int t0 = 0; t0 < T; t0 += IDX_TILE_T) {
                    int nt = std::min(IDX_TILE_T, T - t0);
                    int p0 = pos0_imm + t0;
                    int kv_stride = std::min(max_ctx, p0 + nt);
                    nemochonk::k_nc_idx_score_wmma<<<dim3((kv_stride + 63) / 64, (nt + 63) / 64), 128, 0, stream>>>(
                        d_idx_q + size_t(t0) * 512, d_idx_w + size_t(t0) * 4,
                        L.idx_k_cache, d_idx_scores, kv_stride, p0, nt);
                    nemochonk::k_nc_idx_select_top2048_fast<<<nt, 256, 0, stream>>>(
                        d_idx_scores, kv_stride, d_idx_top + size_t(t0) * idx_top_k, idx_top_k, p0, nt);
                }
            } else {
                int kv_stride = std::min(max_ctx, kv_len_hint + T);
                nemochonk::k_nc_idx_score<<<dim3((kv_stride + 3) / 4, T), 128, 0, stream>>>(
                    d_idx_q, d_idx_w, L.idx_k_cache, d_idx_scores, kv_stride, d_p0, pos0_imm, T);
                nemochonk::k_nc_idx_select_top2048<<<T, 256, 0, stream>>>(
                    d_idx_scores, kv_stride, d_idx_top, idx_top_k, d_p0, pos0_imm, T);
            }
            sparse_list = d_idx_top;
        }

        float* attn_dst = (T == 1) ? d_mqa_out : d_mqa_qkv;
        if (T > MAX_VERIFY && !d_p0) {
            // WMMA FlashAttention-2 (all 16 Q heads share 1 KV load -> 12x faster!)
            nemochonk::k_nc_mqa_flash2_wmma<<<T, 128, 0, stream>>>(
                q_ptr, L.k_cache, L.v_cache, sparse_list, idx_top_k, attn_dst, pos0_imm, T);
        } else {
            nemochonk::k_nc_mqa_attn<<<dim3(16, T), 128, 0, stream>>>(
                q_ptr, L.k_cache, L.v_cache, sparse_list, idx_top_k, attn_dst, d_p0, pos0_imm, T);
        }

        if (T <= MAX_VERIFY) {
            nemochonk::k_nc_quantize_q8<<<dim3(((4096 / 32) + 7) / 8, T), 256, 0, stream>>>(attn_dst, d_x_q8, T, 4096);
        }
        linear(L.mqa_wo, attn_dst, d_x_q8, out_f32, T);
    }

    void linear_gdp_ab(const WRef& W_ab, const float* X_f32, float* Y_a, float* Y_b, int T) {
        const __half* wp = reinterpret_cast<const __half*>(W_ab.d_ptr);
        if (T == 1) {
            nemochonk::k_nc_gemv_f16_ab_mt<1><<<12, 128, 0, stream>>>(wp, X_f32, Y_a, Y_b, W_ab.K, 1);
        } else if (T == 2) {
            nemochonk::k_nc_gemv_f16_ab_mt<2><<<12, 128, 0, stream>>>(wp, X_f32, Y_a, Y_b, W_ab.K, 2);
        } else if (T <= 4) {
            nemochonk::k_nc_gemv_f16_ab_mt<4><<<12, 128, 0, stream>>>(wp, X_f32, Y_a, Y_b, W_ab.K, T);
        } else if (T <= MAX_VERIFY) {
            nemochonk::k_nc_gemv_f16_ab_mt<MAX_VERIFY><<<12, 128, 0, stream>>>(wp, X_f32, Y_a, Y_b, W_ab.K, T);
        } else {
            nemochonk::k_nc_gemm_f16_in_f32_wmma<<<dim3(3, (T + 63) / 64), 128, 0, stream>>>(
                wp, X_f32, Y_a, Y_b, 24, W_ab.K, 96, T);
        }
    }

    void run_moe_prefill_wmma(const Layer& L, int T) {
        const int total_pairs = T * n_expert_used;
        if (total_pairs <= 0 || total_pairs > MAX_MOE_PAD ||
            (L.ff_dim % 128) != 0 || (moe_latent_size % 128) != 0) {
            for (int t0 = 0; t0 < T; t0 += MAX_VERIFY) {
                int nt = std::min(MAX_VERIFY, T - t0);
                nemochonk::k_nc_moe_up_mxfp4<<<dim3((L.ff_dim + 7) / 8, n_expert_used, nt), 128, 0, stream>>>(
                    L.ffn_up_exps, L.up_exp_stride, L.up_row_bytes,
                    d_latent + size_t(t0) * moe_latent_size, d_exp_ids + size_t(t0) * n_expert_used,
                    d_moe_inter, nt, n_expert_used, moe_latent_size, L.ff_dim, relu_clamp);
                nemochonk::k_nc_moe_down_mxfp4_split<<<dim3((moe_latent_size + 7) / 8, n_expert_used, nt), 128, 0, stream>>>(
                    L.ffn_down_exps, L.down_exp_stride, L.down_row_bytes,
                    d_moe_inter, d_exp_ids + size_t(t0) * n_expert_used, d_exp_w + size_t(t0) * n_expert_used,
                    d_moe_down_part, nt, n_expert_used, moe_latent_size, L.ff_dim);
                nemochonk::k_nc_moe_reduce_sum<<<dim3((moe_latent_size + 255) / 256, nt), 256, 0, stream>>>(
                    d_moe_down_part, d_moe_lat_out + size_t(t0) * moe_latent_size, nt, n_expert_used, moe_latent_size);
            }
            return;
        }

        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_exp_ids, d_exp_ids, size_t(total_pairs) * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));

        // Zero-padding expert bucketing + adaptive 64/128-token task emission on CPU (~25 us)
        const bool use_bn128 = (T > 2560);
        const int task_bn = use_bn128 ? 128 : 64;
        int exp_cnt[512] = {};
        for (int i = 0; i < total_pairs; ++i) {
            int e = h_exp_ids[i];
            if (e >= 0 && e < n_expert) exp_cnt[e]++;
        }
        int exp_cur[512] = {};
        int off = 0;
        int n_tasks = 0;
        for (int e = 0; e < n_expert; ++e) {
            int c = exp_cnt[e];
            if (c <= 0) continue;
            exp_cur[e] = off;
            for (int k = 0; k < c; k += task_bn) {
                if (n_tasks < MAX_MOE_TASKS) {
                    h_moe_tasks[n_tasks++] = MoETask{e, off + k, std::min(task_bn, c - k), 0};
                }
            }
            off += c;
        }
        for (int i = 0; i < total_pairs; ++i) {
            int e = h_exp_ids[i];
            int p = exp_cur[e]++;
            h_moe_pad_to_pair[p] = i;
            h_moe_pair_to_pad[i] = p;
        }

        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_moe_pad_to_pair, h_moe_pad_to_pair, size_t(total_pairs) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_moe_pair_to_pad, h_moe_pair_to_pad, size_t(total_pairs) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_moe_tasks,       h_moe_tasks,       size_t(n_tasks) * sizeof(MoETask),     hipMemcpyHostToDevice, stream));

        // 1. Convert latent [T, 768] F32 -> FP16 once
        size_t lat_n = size_t(T) * size_t(moe_latent_size);
        k_f32_to_fp16<<<(lat_n + 255) / 256, 256, 0, stream>>>(d_latent, d_x_fp16, lat_n);

        // 2 & 3. Double-buffered MXFP4 -> FP16 WMMA UP & DOWN (64x128 for T>2560 reads each expert ONCE!)
        if (use_bn128) {
            nemochonk::k_nc_moe_wmma_mxfp4<true, 128><<<dim3(L.ff_dim / 64, n_tasks), 256, 0, stream>>>(
                L.ffn_up_exps, L.up_row_bytes, L.up_exp_stride,
                d_x_fp16, d_moe_pad_to_pair, d_moe_tasks, n_tasks,
                d_moe_inter_pad_fp16, moe_latent_size, L.ff_dim, n_expert_used, relu_clamp);
            nemochonk::k_nc_moe_wmma_mxfp4<false, 128><<<dim3(moe_latent_size / 64, n_tasks), 256, 0, stream>>>(
                L.ffn_down_exps, L.down_row_bytes, L.down_exp_stride,
                d_moe_inter_pad_fp16, nullptr, d_moe_tasks, n_tasks,
                d_moe_down_pad_fp16, L.ff_dim, moe_latent_size, n_expert_used, 0.0f);
        } else {
            nemochonk::k_nc_moe_wmma_mxfp4<true, 64><<<dim3(L.ff_dim / 128, n_tasks), 256, 0, stream>>>(
                L.ffn_up_exps, L.up_row_bytes, L.up_exp_stride,
                d_x_fp16, d_moe_pad_to_pair, d_moe_tasks, n_tasks,
                d_moe_inter_pad_fp16, moe_latent_size, L.ff_dim, n_expert_used, relu_clamp);
            nemochonk::k_nc_moe_wmma_mxfp4<false, 64><<<dim3(moe_latent_size / 128, n_tasks), 256, 0, stream>>>(
                L.ffn_down_exps, L.down_row_bytes, L.down_exp_stride,
                d_moe_inter_pad_fp16, nullptr, d_moe_tasks, n_tasks,
                d_moe_down_pad_fp16, L.ff_dim, moe_latent_size, n_expert_used, 0.0f);
        }

        // 4. Weighted unpermute & reduce -> d_moe_lat_out [T, 768] F32
        nemochonk::k_nc_moe_unpermute_reduce_fp16<<<dim3((moe_latent_size + 255) / 256, T), 256, 0, stream>>>(
            d_moe_down_pad_fp16, d_moe_pair_to_pad, d_exp_w, d_moe_lat_out, T, n_expert_used, moe_latent_size);
    }

    void enqueue_moe_block(const Layer& L, const float* x_f32, const float* routed_f32, float* out_f32, int T,
                           const block_q8_1_act* x_q8_in = nullptr, const block_q8_1_act* routed_q8_in = nullptr,
                           bool defer_add = false) {
        // 1. Router logits (F16 weight) + warp-parallel top-10 sigmoid selection (32x faster!)
        linear(L.ffn_gate_inp, routed_f32, nullptr, d_router_logits, T);
        nemochonk::k_nc_moe_top10_sigmoid<<<T, 32, 0, stream>>>(
            d_router_logits, L.exp_probs_b, d_exp_ids, d_exp_w,
            T, n_expert, n_expert_used, expert_weights_scale, router_bias_on_logits);

        // 2. Latent down projection [3072 -> 768] (reuses pre-quantized d_shortcut_q8 on decode!)
        const block_q8_1_act* rq8 = routed_q8_in;
        if (T <= MAX_VERIFY && !rq8) {
            nemochonk::k_nc_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, T), 256, 0, stream>>>(routed_f32, d_shortcut_q8, T, n_embd);
            rq8 = d_shortcut_q8;
        }
        linear(L.ffn_latent_down, routed_f32, rq8, d_latent, T);

        // 3. Native MXFP4 top-10 experts:
        //    - Prefill (T > MAX_VERIFY): Single-launch coalesced LDS-staged MXFP4 -> FP16 WMMA!
        //    - Decode / Verify (T <= MAX_VERIFY): 16-row/CTA 8-lane/row v_perm_b32 MXFP4 (0 spills, HIP-graph safe!)
        if (T > MAX_VERIFY) {
            run_moe_prefill_wmma(L, T);
        } else if (moe_latent_size == 768) {
            nemochonk::k_nc_moe_up_mxfp4_t1<<<dim3((L.ff_dim + 15) / 16, n_expert_used, T), 128, 0, stream>>>(
                L.ffn_up_exps, L.up_exp_stride, L.up_row_bytes,
                d_latent, d_exp_ids, d_moe_inter, n_expert_used, L.ff_dim, relu_clamp);
            nemochonk::k_nc_moe_down_mxfp4_t1<<<dim3((moe_latent_size + 15) / 16, n_expert_used, T), 128, 0, stream>>>(
                L.ffn_down_exps, L.down_exp_stride, L.down_row_bytes,
                d_moe_inter, d_exp_ids, d_exp_w, d_moe_down_part, n_expert_used, moe_latent_size, L.ff_dim);
            nemochonk::k_nc_moe_reduce_sum<<<dim3((moe_latent_size + 255) / 256, T), 256, 0, stream>>>(
                d_moe_down_part, d_moe_lat_out, T, n_expert_used, moe_latent_size);
        } else {
            nemochonk::k_nc_moe_up_mxfp4<<<dim3((L.ff_dim + 7) / 8, n_expert_used, T), 128, 0, stream>>>(
                L.ffn_up_exps, L.up_exp_stride, L.up_row_bytes,
                d_latent, d_exp_ids, d_moe_inter, T, n_expert_used, moe_latent_size, L.ff_dim, relu_clamp);
            nemochonk::k_nc_moe_down_mxfp4_split<<<dim3((moe_latent_size + 7) / 8, n_expert_used, T), 128, 0, stream>>>(
                L.ffn_down_exps, L.down_exp_stride, L.down_row_bytes,
                d_moe_inter, d_exp_ids, d_exp_w, d_moe_down_part, T, n_expert_used, moe_latent_size, L.ff_dim);
            nemochonk::k_nc_moe_reduce_sum<<<dim3((moe_latent_size + 255) / 256, T), 256, 0, stream>>>(
                d_moe_down_part, d_moe_lat_out, T, n_expert_used, moe_latent_size);
        }

        // 4. Routed norm [768] + latent up [768 -> 3072] (uses d_shortcut_q8 so d_x_q8 stays intact for shared expert!)
        nemochonk::k_nc_rmsnorm_q8<<<T, 256, 0, stream>>>(
            d_moe_lat_out, L.ffn_routed_norm, d_latent, (T <= MAX_VERIFY) ? d_shortcut_q8 : nullptr, T, moe_latent_size, rms_eps);
        linear(L.ffn_latent_up, d_latent, d_shortcut_q8, d_lat_up_out, T);

        // 5. Shared expert: fused FP16 UP -> ReLU-tanh-16^2-Q8_tile64 -> W4A8 DOWN on prefill!
        const block_q8_1_act* xq8 = x_q8_in;
        if (T <= MAX_VERIFY && !xq8) {
            nemochonk::k_nc_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, T), 256, 0, stream>>>(x_f32, d_x_q8, T, n_embd);
            xq8 = d_x_q8;
        }
        if (T >= 64 && L.ffn_up_shexp.type == GGML_HALO_Q4_1_64 && L.ffn_down_shexp.type == GGML_HALO_Q4_1_64 && (L.ff_dim % 64) == 0) {
            __half* mid_fp16 = reinterpret_cast<__half*>(d_sh_mid);
            linear(L.ffn_up_shexp, x_f32, xq8, nullptr, T, false, mid_fp16);
            nemochonk::k_nc_relu_clamp_sqr_fp16_to_q8_tile64<<<dim3(L.ff_dim >> 6, (T + 15) >> 4), 64, 0, stream>>>(
                mid_fp16, d_x_q8t, T, L.ff_dim, relu_clamp);
            linear(L.ffn_down_shexp, nullptr, nullptr, d_sh_out, T, /*reuse_q8t=*/true);
        } else {
            linear(L.ffn_up_shexp, x_f32, xq8, d_sh_mid, T);
            nemochonk::k_nc_relu_clamp_sqr_q8<<<dim3(((L.ff_dim / 32) + 7) / 8, T), 256, 0, stream>>>(
                d_sh_mid, d_sh_mid, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, L.ff_dim, relu_clamp);
            linear(L.ffn_down_shexp, d_sh_mid, d_x_q8, d_sh_out, T);
        }

        // 6. Sum shared + routed (deferred into fused k_nc_hc_write_read_norm on trunk layers!)
        if (!defer_add) {
            size_t tot = size_t(T) * n_embd;
            nemochonk::k_nc_add<<<(tot + 255) / 256, 256, 0, stream>>>(d_sh_out, d_lat_up_out, out_f32, tot);
        }
    }

    // Helper: Chunked WY WMMA Flash-GDP tiled in <=2048-token sub-chunks + exact recurrent tail!
    // Reuses d_idx_scores (256 MiB) with ZERO extra VRAM even at max_batch=5120!
    void run_gdp_wy_or_rec_prefill(const Layer& L, const __half* mixed_fp16, int T) {
        constexpr int WY_SUB_T = 2048;
        int t_done = 0;
        while (T - t_done >= 16) {
            int nt = std::min(WY_SUB_T, ((T - t_done) / 16) * 16);
            int n_chunks = nt / 16;
            size_t n_tot = size_t(24) * size_t(n_chunks);
            uint8_t* base = reinterpret_cast<uint8_t*>(d_idx_scores);
            size_t off = 0;
            auto bump = [&](size_t bytes) -> void* {
                size_t a = (off + 255ULL) & ~255ULL;
                off = a + bytes;
                return base + a;
            };
            __half* wy_U    = reinterpret_cast<__half*>(bump(n_tot * 48 * 64  * sizeof(__half)));
            __half* wy_W    = reinterpret_cast<__half*>(bump(n_tot * 48 * 128 * sizeof(__half)));
            __half* wy_Kdec = reinterpret_cast<__half*>(bump(n_tot * 48 * 128 * sizeof(__half)));
            __half* wy_Qdec = reinterpret_cast<__half*>(bump(n_tot * 16 * 128 * sizeof(__half)));
            __half* wy_QK   = reinterpret_cast<__half*>(bump(n_tot * 16 * 48  * sizeof(__half)));
            float*  wy_gend = reinterpret_cast<float*>(bump(n_tot * sizeof(float)));

            nemochonk::k_nc_gdp_wy_phase1<<<dim3(24, n_chunks), 128, 0, stream>>>(
                mixed_fp16  + size_t(t_done) * 16896,
                d_gdp_alpha + size_t(t_done) * 24,
                d_gdp_beta  + size_t(t_done) * 72,
                L.ssm_a, L.ssm_dt_b,
                wy_U, wy_W, wy_Kdec, wy_Qdec, wy_QK, wy_gend, n_chunks);
            nemochonk::k_nc_gdp_wy_phase2<<<dim3(24, 2), 256, 0, stream>>>(
                wy_U, wy_W, wy_Kdec, wy_Qdec, wy_QK, wy_gend,
                d_gdp_gate + size_t(t_done) * 1536,
                L.gdp_state,
                d_gdp_out  + size_t(t_done) * 1536,
                n_chunks);
            t_done += nt;
        }
        int t_rem = T - t_done;
        if (t_rem > 0) {
            nemochonk::k_nc_gdp_recurrent_prefill<<<dim3(24, 2), 256, 0, stream>>>(
                mixed_fp16  + size_t(t_done) * 16896,
                d_gdp_alpha + size_t(t_done) * 24,
                d_gdp_beta  + size_t(t_done) * 72,
                L.ssm_a, L.ssm_dt_b,
                d_gdp_gate  + size_t(t_done) * 1536,
                L.gdp_state,
                d_gdp_out   + size_t(t_done) * 1536,
                t_rem);
        }
    }

    void enqueue_trunk_body(int T, int pos0_imm, bool use_d_pos0, bool compute_all_logits, bool compute_last_logit,
                            bool save_snaps, bool run_sparse_idx, int kv_len_hint, bool save_prefill_h = false) {
        const int32_t* d_p0 = use_d_pos0 ? d_pos0 : nullptr;
        float* raw_h_dst = compute_all_logits ? d_trunk_h : ((save_prefill_h || compute_last_logit) ? d_lat_up_out : nullptr);
        block_q8_1_act* final_q8 = (compute_all_logits || compute_last_logit) ? d_x_q8 : nullptr;

        nemochonk::k_nc_gather_embd<<<T, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.type, tok_embd.rb,
            d_tok_ids, nullptr, d_streams, T, n_embd);

        // Initial HC read for layer 0 (all subsequent reads are fused into the preceding HC write!)
        {
            const auto& L0 = layers[0];
            if (L0.is_moe && L0.hc_moe_read) {
                nemochonk::k_nc_hc_read_norm<<<T, 256, 0, stream>>>(
                    d_streams, L0.hc_moe_read, L0.ffn_pre_exp_norm, d_shortcut, (T <= MAX_VERIFY) ? d_shortcut_q8 : nullptr, T, n_embd, rms_eps);
            }
            nemochonk::k_nc_hc_read_norm<<<T, 256, 0, stream>>>(
                d_streams, L0.hc_attn_read, L0.attn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, n_embd, rms_eps);
        }

        for (int il = 0; il < n_layer; ++il) {
            const auto& L = layers[size_t(il)];
            const Layer* nextL = (il + 1 < n_layer) ? &layers[size_t(il + 1)] : nullptr;

            if (L.is_recr) {
                bool use_fp16_qkv = (T >= 64 && !save_snaps && L.gdp_qkv.type == GGML_HALO_Q4_1_64);
                bool reuse_q4     = (T >= 64 && L.gdp_qkv.type == GGML_HALO_Q4_1_64);
                if (use_fp16_qkv) {
                    __half* qkv_fp16 = reinterpret_cast<__half*>(d_gdp_qkv);
                    linear(L.gdp_qkv, d_cur, d_x_q8, nullptr,    T, false, qkv_fp16);
                    linear(L.gdp_wg,  d_cur, d_x_q8, d_gdp_gate, T, reuse_q4);
                    linear_gdp_ab(L.gdp_ab, d_cur, d_gdp_alpha, d_gdp_beta, T);
                    __half* mixed_fp16 = reinterpret_cast<__half*>(d_gdp_mixed);
                    nemochonk::k_nc_gdp_conv_silu_l2_prefill_fp16<<<dim3(33, T), 128, 0, stream>>>(
                        qkv_fp16, L.ssm_conv1d, L.conv_state, mixed_fp16, T);
                    nemochonk::k_nc_gdp_conv_state_update_fp16<<<((16896 / 4) + 255) / 256, 256, 0, stream>>>(
                        qkv_fp16, L.conv_state, T);
                    run_gdp_wy_or_rec_prefill(L, mixed_fp16, T);
                } else {
                    bool reuse_cur = (T > MAX_VERIFY && !reuse_q4);
                    linear(L.gdp_qkv, d_cur, d_x_q8, d_gdp_qkv,  T, false);
                    linear(L.gdp_wg,  d_cur, d_x_q8, d_gdp_gate, T, reuse_q4 || reuse_cur);
                    linear_gdp_ab(L.gdp_ab, d_cur, d_gdp_alpha, d_gdp_beta, T);
                    if (T > MAX_VERIFY && !save_snaps) {
                        __half* mixed_fp16 = reinterpret_cast<__half*>(d_gdp_mixed);
                        nemochonk::k_nc_gdp_conv_silu_l2_prefill<<<dim3(33, T), 128, 0, stream>>>(
                            d_gdp_qkv, L.ssm_conv1d, L.conv_state, mixed_fp16, T);
                        nemochonk::k_nc_gdp_conv_state_update<<<((16896 / 4) + 255) / 256, 256, 0, stream>>>(
                            d_gdp_qkv, L.conv_state, T);
                        run_gdp_wy_or_rec_prefill(L, mixed_fp16, T);
                    } else {
                        nemochonk::k_nc_gdp_conv_silu<<<(16896 + 255) / 256, 256, 0, stream>>>(
                            d_gdp_qkv, L.ssm_conv1d, L.conv_state, save_snaps ? L.conv_snap0 : nullptr, d_gdp_mixed, T, 16896, MAX_SNAPS);
                        nemochonk::k_nc_gdp_l2_norm<<<dim3(96, T), 32, 0, stream>>>(d_gdp_mixed, T, 16896);
                        nemochonk::k_nc_gdp_recurrent<<<dim3(24, 16), 128, 0, stream>>>(
                            d_gdp_mixed, d_gdp_alpha, d_gdp_beta, L.ssm_a, L.ssm_dt_b, d_gdp_gate,
                            L.gdp_state, save_snaps ? L.gdp_snap0 : nullptr, d_gdp_out, T, MAX_SNAPS);
                    }
                }
                nemochonk::k_nc_gdp_head_norm_q8<<<dim3(24, T), 32, 0, stream>>>(
                    d_gdp_out, L.ssm_norm, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, rms_eps);
                linear(L.gdp_wo, d_gdp_out, d_x_q8, d_sub_out, T);
            } else {
                enqueue_mqa_block(L, d_cur, d_x_q8, d_sub_out, T, d_p0, pos0_imm, run_sparse_idx, kv_len_hint);
            }

            if (L.has_ffn) {
                // Fused attn HC write + FFN HC read/norm!
                nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                    d_streams, L.hc_attn_mix, L.hc_attn_write, d_sub_out, nullptr,
                    L.hc_ffn_read, L.ffn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, nullptr,
                    nullptr, nullptr, nullptr, nullptr, T, n_embd, rms_eps);

                const float* ffn_u1 = d_sub_out;
                const float* ffn_u2 = nullptr;
                if (L.is_moe) {
                    enqueue_moe_block(L, d_cur, d_shortcut, d_sub_out, T,
                                      (T <= MAX_VERIFY) ? d_x_q8 : nullptr,
                                      (T <= MAX_VERIFY && L.hc_moe_read) ? d_shortcut_q8 : nullptr,
                                      /*defer_add=*/true);
                    ffn_u1 = d_sh_out;
                    ffn_u2 = d_lat_up_out;
                } else {
                    if (T >= 64 && L.ffn_up.type == GGML_HALO_Q4_1_64 && L.ffn_down.type == GGML_HALO_Q4_1_64 && (L.ff_dim % 64) == 0) {
                        __half* mid_fp16 = reinterpret_cast<__half*>(d_ffn_mid);
                        linear(L.ffn_up, d_cur, d_x_q8, nullptr, T, false, mid_fp16);
                        nemochonk::k_nc_relu_clamp_sqr_fp16_to_q8_tile64<<<dim3(L.ff_dim >> 6, (T + 15) >> 4), 64, 0, stream>>>(
                            mid_fp16, d_x_q8t, T, L.ff_dim, relu_clamp);
                        linear(L.ffn_down, nullptr, nullptr, d_sub_out, T, /*reuse_q8t=*/true);
                    } else {
                        linear(L.ffn_up, d_cur, d_x_q8, d_ffn_mid, T);
                        nemochonk::k_nc_relu_clamp_sqr_q8<<<dim3(((L.ff_dim / 32) + 7) / 8, T), 256, 0, stream>>>(
                            d_ffn_mid, d_ffn_mid, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, L.ff_dim, relu_clamp);
                        linear(L.ffn_down, d_ffn_mid, d_x_q8, d_sub_out, T);
                    }
                }
                // Fused FFN HC write (+ sh_out+lat_up_out add!) + next layer's attn & MoE HC reads (or final head read)!
                if (nextL) {
                    bool next_moe = (nextL->is_moe && nextL->hc_moe_read != nullptr);
                    nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                        d_streams, L.hc_ffn_mix, L.hc_ffn_write, ffn_u1, ffn_u2,
                        nextL->hc_attn_read, nextL->attn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, nullptr,
                        next_moe ? nextL->hc_moe_read : nullptr, next_moe ? nextL->ffn_pre_exp_norm : nullptr,
                        next_moe ? d_shortcut : nullptr, (next_moe && T <= MAX_VERIFY) ? d_shortcut_q8 : nullptr,
                        T, n_embd, rms_eps);
                } else {
                    nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                        d_streams, L.hc_ffn_mix, L.hc_ffn_write, ffn_u1, ffn_u2,
                        hc_head_read, output_norm, d_cur, final_q8, raw_h_dst,
                        nullptr, nullptr, nullptr, nullptr, T, n_embd, rms_eps);
                }
            } else {
                if (nextL) {
                    bool next_moe = (nextL->is_moe && nextL->hc_moe_read != nullptr);
                    nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                        d_streams, L.hc_attn_mix, L.hc_attn_write, d_sub_out, nullptr,
                        nextL->hc_attn_read, nextL->attn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, nullptr,
                        next_moe ? nextL->hc_moe_read : nullptr, next_moe ? nextL->ffn_pre_exp_norm : nullptr,
                        next_moe ? d_shortcut : nullptr, (next_moe && T <= MAX_VERIFY) ? d_shortcut_q8 : nullptr,
                        T, n_embd, rms_eps);
                } else {
                    nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                        d_streams, L.hc_attn_mix, L.hc_attn_write, d_sub_out, nullptr,
                        hc_head_read, output_norm, d_cur, final_q8, raw_h_dst,
                        nullptr, nullptr, nullptr, nullptr, T, n_embd, rms_eps);
                }
            }
        }

        if (compute_all_logits) {
            linear(lm_head, d_cur, d_x_q8, d_logits, T);
            k_topk32_stage1<<<dim3(32, T), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<T, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        } else if (compute_last_logit) {
            const float* last_h = d_cur + size_t(T - 1) * n_embd;
            const float* last_raw_h = d_lat_up_out + size_t(T - 1) * n_embd;
            const block_q8_1_act* last_q8 = d_x_q8 + size_t(T - 1) * (n_embd / 32);
            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_trunk_h, last_raw_h, size_t(n_embd) * sizeof(float), hipMemcpyDeviceToDevice, stream));
            linear(lm_head, last_h, last_q8, d_logits, 1);
            k_topk32_stage1<<<dim3(32, 1), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<1, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        }
    }

    // Batched MTP MQA KV + Indexer-K prefill catchup (zero attention, zero MoE, zero LM head!)
    // Expects token IDs in d_tok_ids[0..m_nt-1] and matching unnormalized h in d_gdp_mixed[0..m_nt-1].
    void enqueue_mtp_kv_prefill(int m_nt, int pos0_mtp) {
        if (m_nt <= 0) return;
        nemochonk::k_nc_gather_embd<<<m_nt, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.type, tok_embd.rb,
            d_tok_ids, d_sh_out, nullptr, m_nt, n_embd);
        nemochonk::k_nc_rmsnorm_q8<<<m_nt, 256, 0, stream>>>(d_sh_out,    mtp.enorm, d_sh_out, nullptr, m_nt, n_embd, rms_eps);
        nemochonk::k_nc_rmsnorm_q8<<<m_nt, 256, 0, stream>>>(d_gdp_mixed, mtp.hnorm, d_cur,    nullptr, m_nt, n_embd, rms_eps);
        nemochonk::k_nc_mtp_concat<<<dim3((n_embd + 255) / 256, m_nt), 256, 0, stream>>>(d_sh_out, d_cur, d_gdp_qkv, m_nt, n_embd);
        if (m_nt <= MAX_VERIFY) {
            nemochonk::k_nc_quantize_q8<<<dim3(((2 * n_embd / 32) + 7) / 8, m_nt), 256, 0, stream>>>(d_gdp_qkv, d_x_q8, m_nt, 2 * n_embd);
        }
        linear(mtp.eh_proj, d_gdp_qkv, d_x_q8, d_shortcut, m_nt);
        nemochonk::k_nc_rmsnorm_q8<<<m_nt, 256, 0, stream>>>(
            d_shortcut, mtp.blk.attn_norm, d_cur, (m_nt <= MAX_VERIFY) ? d_x_q8 : nullptr, m_nt, n_embd, rms_eps);
        linear(mtp.blk.mqa_qkv, d_cur, d_x_q8, d_mqa_qkv, m_nt);
        linear(mtp.blk.idx_k,   d_cur, d_x_q8, d_idx_k_raw, m_nt);
        nemochonk::k_nc_layernorm<<<m_nt, 256, 0, stream>>>(d_idx_k_raw, mtp.blk.idx_k_norm, mtp.blk.idx_k_norm_b, d_idx_k, m_nt, idx_dim, ln_eps);
        if (m_nt == 1) {
            nemochonk::k_nc_mqa_store_kv<<<1, 256, 0, stream>>>(
                d_mqa_qkv + 4096, d_mqa_qkv + 4352, d_idx_k,
                mtp.blk.k_cache, mtp.blk.v_cache, mtp.blk.idx_k_cache, nullptr, pos0_mtp, 1);
        } else {
            nemochonk::k_nc_split_mqa_qkv<<<dim3((4608 + 255) / 256, m_nt), 256, 0, stream>>>(
                d_mqa_qkv, d_mqa_out, d_sh_out, d_lat_up_out, m_nt);
            nemochonk::k_nc_mqa_store_kv<<<m_nt, 256, 0, stream>>>(
                d_sh_out, d_lat_up_out, d_idx_k,
                mtp.blk.k_cache, mtp.blk.v_cache, mtp.blk.idx_k_cache, nullptr, pos0_mtp, m_nt);
        }
    }

    void enqueue_mtp_body(int h_slot, bool from_mtp_res, bool compute_logits, bool run_sparse, int pos_imm) {
        const float* h_src = from_mtp_res ? d_mtp_res : (d_trunk_h + size_t(h_slot) * n_embd);
        nemochonk::k_nc_gather_embd<<<1, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.type, tok_embd.rb,
            d_tok_ids, d_mtp_e, nullptr, 1, n_embd);
        nemochonk::k_nc_rmsnorm_q8<<<1, 256, 0, stream>>>(d_mtp_e, mtp.enorm, d_mtp_e, nullptr, 1, n_embd, rms_eps);
        nemochonk::k_nc_rmsnorm_q8<<<1, 256, 0, stream>>>(h_src,   mtp.hnorm, d_mtp_h, nullptr, 1, n_embd, rms_eps);
        nemochonk::k_nc_mtp_concat<<<dim3((n_embd + 255) / 256, 1), 256, 0, stream>>>(d_mtp_e, d_mtp_h, d_mtp_eh, 1, n_embd);
        nemochonk::k_nc_quantize_q8<<<dim3(((2 * n_embd / 32) + 7) / 8, 1), 256, 0, stream>>>(d_mtp_eh, d_x_q8, 1, 2 * n_embd);
        linear(mtp.eh_proj, d_mtp_eh, d_x_q8, d_mtp_x, 1);

        nemochonk::k_nc_rmsnorm_q8<<<1, 256, 0, stream>>>(d_mtp_x, mtp.blk.attn_norm, d_cur, d_x_q8, 1, n_embd, rms_eps);
        enqueue_mqa_block(mtp.blk, d_cur, d_x_q8, d_sub_out, 1, d_mtp_pos0, pos_imm, run_sparse, run_sparse ? (pos_imm + 1) : idx_top_k);
        nemochonk::k_nc_add<<<(n_embd + 255) / 256, 256, 0, stream>>>(d_mtp_x, d_sub_out, d_mtp_res, size_t(n_embd));

        if (!compute_logits) return; // KV catchup only needs MQA KV cache populated!

        nemochonk::k_nc_rmsnorm_q8<<<1, 256, 0, stream>>>(d_mtp_res, mtp.blk.ffn_norm, d_cur, nullptr, 1, n_embd, rms_eps);
        if (mtp.blk.ffn_pre_exp_norm) {
            nemochonk::k_nc_rmsnorm_q8<<<1, 256, 0, stream>>>(d_mtp_x, mtp.blk.ffn_pre_exp_norm, d_shortcut, nullptr, 1, n_embd, rms_eps);
        } else {
            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_shortcut, d_cur, size_t(n_embd) * sizeof(float), hipMemcpyDeviceToDevice, stream));
        }
        enqueue_moe_block(mtp.blk, d_cur, d_shortcut, d_sub_out, 1);
        nemochonk::k_nc_add<<<(n_embd + 255) / 256, 256, 0, stream>>>(d_mtp_res, d_sub_out, d_mtp_res, size_t(n_embd));

        nemochonk::k_nc_rmsnorm_q8<<<1, 256, 0, stream>>>(d_mtp_res, mtp.shared_head_norm, d_cur, d_x_q8, 1, n_embd, rms_eps);
        // Zero-copy 65,536-vocab draft LM head (Tekken IDs 0..65535 cover all 1000 control tokens + 256 bytes + top 64K BPE!)
        int dv = (draft_n_vocab > 0 && draft_n_vocab < n_vocab) ? draft_n_vocab : n_vocab;
        WRef draft_lm = lm_head;
        draft_lm.N = dv;
        linear(draft_lm, d_cur, d_x_q8, d_logits, 1);
        k_topk32_stage1<<<dim3(32, 1), 256, 0, stream>>>(d_logits, dv, d_topk_tmp_val, d_topk_tmp_idx);
        k_topk32_stage2<<<1, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
    }

    // Run 1-token MTP draft given (tok_id, d_trunk_h[h_slot] or d_mtp_res) at pos_for_mtp! (HIP-graphed!)
    int32_t run_mtp_step(int32_t tok_id, int h_slot, bool from_mtp_res, int pos_for_mtp) {
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_tok_ids, &tok_id, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_mtp_pos0, &pos_for_mtp, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        bool need_sparse = (pos_for_mtp >= idx_top_k);
        if (!need_sparse && (from_mtp_res || (h_slot >= 0 && h_slot < MAX_VERIFY))) {
            hipGraphExec_t& gx = from_mtp_res ? graph_mtp_chain : graph_mtp_trunk[h_slot];
            if (!gx) {
                HELIOS_NC_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                enqueue_mtp_body(h_slot, from_mtp_res, true, false, 0);
                hipGraph_t g = nullptr;
                HELIOS_NC_HIP_CHECK(hipStreamEndCapture(stream, &g));
                HELIOS_NC_HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
                HELIOS_NC_HIP_CHECK(hipGraphDestroy(g));
            }
            HELIOS_NC_HIP_CHECK(hipGraphLaunch(gx, stream));
        } else {
            enqueue_mtp_body(h_slot, from_mtp_res, true, need_sparse, pos_for_mtp);
        }
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
        return h_topk_idx[0];
    }

    // Fast MTP KV-only catchup (skips MoE + LM head!)
    void run_mtp_kv_catchup(int32_t tok_id, int h_slot, int pos_for_mtp) {
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_tok_ids, &tok_id, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_mtp_pos0, &pos_for_mtp, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        bool need_sparse = (pos_for_mtp >= idx_top_k);
        if (!need_sparse && h_slot >= 0 && h_slot < MAX_VERIFY) {
            hipGraphExec_t& gx = graph_mtp_catchup[h_slot];
            if (!gx) {
                HELIOS_NC_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                enqueue_mtp_body(h_slot, false, false, false, 0);
                hipGraph_t g = nullptr;
                HELIOS_NC_HIP_CHECK(hipStreamEndCapture(stream, &g));
                HELIOS_NC_HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
                HELIOS_NC_HIP_CHECK(hipGraphDestroy(g));
            }
            HELIOS_NC_HIP_CHECK(hipGraphLaunch(gx, stream));
        } else {
            enqueue_mtp_body(h_slot, false, false, need_sparse, pos_for_mtp);
        }
    }

    void forward_prefill(const int32_t* toks, int n, bool need_last_logit) {
        for (int off = 0; off < n; off += max_batch) {
            int nt = std::min(max_batch, n - off);
            bool is_last = (off + nt == n);
            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_tok_ids, toks + off, size_t(nt) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            enqueue_trunk_body(nt, cur_pos, false, false, (need_last_logit && is_last), false,
                               (cur_pos + nt > idx_top_k), cur_pos + nt, /*save_prefill_h=*/mtp.loaded);
            if (mtp.loaded) {
                if (off == 0) {
                    int m_nt = nt - 1;
                    if (m_nt > 0) {
                        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_gdp_mixed, d_lat_up_out, size_t(m_nt) * n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream));
                        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_tok_ids, toks + 1, size_t(m_nt) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                    }
                    HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_mtp_prev_h, d_lat_up_out + size_t(nt - 1) * n_embd, size_t(n_embd) * sizeof(float), hipMemcpyDeviceToDevice, stream));
                    if (m_nt > 0) {
                        enqueue_mtp_kv_prefill(m_nt, 0);
                        mtp_pos += m_nt;
                    }
                } else {
                    HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_gdp_mixed, d_mtp_prev_h, size_t(n_embd) * sizeof(float), hipMemcpyDeviceToDevice, stream));
                    if (nt > 1) {
                        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_gdp_mixed + n_embd, d_lat_up_out, size_t(nt - 1) * n_embd * sizeof(float), hipMemcpyDeviceToDevice, stream));
                    }
                    HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_mtp_prev_h, d_lat_up_out + size_t(nt - 1) * n_embd, size_t(n_embd) * sizeof(float), hipMemcpyDeviceToDevice, stream));
                    enqueue_mtp_kv_prefill(nt, mtp_pos);
                    mtp_pos += nt;
                }
            }
            cur_pos += nt;
        }
        if (need_last_logit) {
            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        }
        HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
    }

    void forward_decode_t1(int32_t tok) {
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_tok_ids, &tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_pos0, &cur_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        bool need_sparse = (cur_pos >= idx_top_k);
        if (!need_sparse) {
            if (!graph_t1) {
                HELIOS_NC_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                enqueue_trunk_body(1, 0, true, true, false, false, false, idx_top_k);
                hipGraph_t g = nullptr;
                HELIOS_NC_HIP_CHECK(hipStreamEndCapture(stream, &g));
                HELIOS_NC_HIP_CHECK(hipGraphInstantiate(&graph_t1, g, nullptr, nullptr, 0));
                HELIOS_NC_HIP_CHECK(hipGraphDestroy(g));
            }
            HELIOS_NC_HIP_CHECK(hipGraphLaunch(graph_t1, stream));
        } else {
            enqueue_trunk_body(1, cur_pos, false, true, false, false, true, cur_pos + 1);
        }
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
        cur_pos += 1;
    }

    bool forward_verify_t(const int32_t* batch, int T) {
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_tok_ids, batch, size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_pos0, &cur_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        bool need_sparse = (cur_pos + T > idx_top_k);
        bool captured = false;
        if (!need_sparse && T >= 2 && T <= MAX_VERIFY) {
            hipGraphExec_t& gx = graph_verify[T];
            if (!gx) {
                captured = true;
                HELIOS_NC_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                enqueue_trunk_body(T, 0, true, true, false, /*save_snaps=*/true, false, idx_top_k);
                hipGraph_t g = nullptr;
                HELIOS_NC_HIP_CHECK(hipStreamEndCapture(stream, &g));
                HELIOS_NC_HIP_CHECK(hipGraphInstantiate(&gx, g, nullptr, nullptr, 0));
                HELIOS_NC_HIP_CHECK(hipGraphDestroy(g));
            }
            HELIOS_NC_HIP_CHECK(hipGraphLaunch(gx, stream));
        } else {
            enqueue_trunk_body(T, cur_pos, false, true, false, /*save_snaps=*/true, need_sparse, cur_pos + T);
        }
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, size_t(T) * 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, size_t(T) * 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
        return captured;
    }

    int32_t sample_from_slot(int slot_idx, const GenRequest& req, std::mt19937_64& rng,
                             const JsonSchemaState& jsc, bool enforce_json,
                             const std::unordered_map<int32_t, int>& gen_counts,
                             TokenLogprobInfo* lp_out = nullptr) {
        const float* vals = h_topk_val + slot_idx * 32;
        const int32_t* idxs = h_topk_idx + slot_idx * 32;
        float adj[32];
        int32_t cids[32];
        int n_valid = 0;
        for (int k = 0; k < 32; ++k) {
            int32_t tid = idxs[k];
            if (tid < 0 || tid >= n_vocab) continue;
            if (enforce_json) {
                if (tokenizer.is_stop(tid)) {
                    if (!jsc.can_stop()) continue;
                } else if (!tokenizer.is_special(tid)) {
                    if (!jsc.can_accept(tokenizer.decode_token(tid))) continue;
                }
            }
            float l = vals[k];
            if (req.has_penalties()) {
                auto it = gen_counts.find(tid);
                int cnt = (it != gen_counts.end()) ? it->second : 0;
                if (cnt > 0) {
                    if (req.repetition_penalty > 0.0f && std::fabs(req.repetition_penalty - 1.0f) > 1e-5f) {
                        l = (l > 0.0f) ? (l / req.repetition_penalty) : (l * req.repetition_penalty);
                    }
                    l -= req.frequency_penalty * float(cnt) + req.presence_penalty;
                }
            }
            adj[n_valid] = l;
            cids[n_valid] = tid;
            n_valid++;
        }
        if (n_valid == 0 && enforce_json) {
            if (h_full_logits.size() < size_t(n_vocab)) h_full_logits.resize(size_t(n_vocab));
            HELIOS_NC_HIP_CHECK(hipMemcpy(h_full_logits.data(), d_logits + size_t(slot_idx) * n_vocab,
                                          size_t(n_vocab) * sizeof(float), hipMemcpyDeviceToHost));
            int32_t best_id = idxs[0];
            float best_l = -1e30f;
            for (int32_t tid = 0; tid < n_vocab; ++tid) {
                if (tokenizer.is_stop(tid)) {
                    if (!jsc.can_stop()) continue;
                } else {
                    if (tokenizer.is_special(tid)) continue;
                    if (!jsc.can_accept(tokenizer.decode_token(tid))) continue;
                }
                if (h_full_logits[size_t(tid)] > best_l) {
                    best_l = h_full_logits[size_t(tid)];
                    best_id = tid;
                }
            }
            return best_id;
        }
        if (n_valid == 0) return idxs[0];

        if (req.temperature <= 1e-5f) {
            int bi = 0;
            for (int i = 1; i < n_valid; ++i) if (adj[i] > adj[bi]) bi = i;
            if (lp_out) { lp_out->token = tokenizer.decode_token(cids[bi]); lp_out->logprob = 0.0f; }
            return cids[bi];
        }
        float mx = adj[0];
        for (int i = 1; i < n_valid; ++i) if (adj[i] > mx) mx = adj[i];
        float inv_t = 1.0f / req.temperature;
        std::vector<std::pair<float, int32_t>> cand;
        cand.reserve(size_t(n_valid));
        float sum_p = 0.0f;
        for (int i = 0; i < n_valid; ++i) {
            float p = std::exp((adj[i] - mx) * inv_t);
            cand.push_back({p, cids[i]});
            sum_p += p;
        }
        std::sort(cand.begin(), cand.end(), [](const auto& a, const auto& b) { return a.first > b.first; });
        int eff_k = (req.top_k > 0) ? std::min(req.top_k, int(cand.size())) : int(cand.size());
        cand.resize(size_t(eff_k));
        float p_max = cand[0].first / std::max(sum_p, 1e-12f);
        float kept_sum = 0.0f;
        std::vector<std::pair<float, int32_t>> filt;
        for (const auto& kv : cand) {
            float pn = kv.first / std::max(sum_p, 1e-12f);
            if (req.min_p > 0.0f && pn < req.min_p * p_max && !filt.empty()) break;
            filt.push_back({pn, kv.second});
            kept_sum += pn;
            if (req.top_p > 0.0f && req.top_p < 1.0f && kept_sum >= req.top_p) break;
        }
        std::uniform_real_distribution<float> dist(0.0f, kept_sum);
        float u = dist(rng), acc = 0.0f;
        int32_t chosen = filt[0].second;
        float chosen_p = filt[0].first / std::max(kept_sum, 1e-12f);
        for (const auto& kv : filt) {
            acc += kv.first;
            if (u <= acc) { chosen = kv.second; chosen_p = kv.first / std::max(kept_sum, 1e-12f); break; }
        }
        if (lp_out) {
            lp_out->token = tokenizer.decode_token(chosen);
            lp_out->logprob = std::log(std::max(chosen_p, 1e-12f));
        }
        return chosen;
    }

    GenStats generate(const GenRequest& req, std::function<void(const std::string&, const std::string&)> on_delta) {
        std::lock_guard<std::mutex> lk(mu);
        GenStats st{};
        total_requests.fetch_add(1, std::memory_order_relaxed);

        std::string schema_str;
        if (req.response_format_type == "json_schema" && req.response_format_schema.type == JsonVal::J_OBJ) {
            schema_str = json_stringify(req.response_format_schema);
        }
        std::string prompt;
        if (req.raw_prompt_mode) {
            prompt = req.raw_prompt;
        } else {
            prompt = format_nemochonk_prompt(
                req.messages, req.enable_thinking, req.tools, req.tool_choice, req.tool_choice_name,
                req.reasoning_effort, schema_str);
        }
        std::vector<int32_t> prompt_ids = tokenizer.encode(prompt, true);
        if (prompt_ids.empty()) prompt_ids.push_back(tokenizer.id_bos >= 0 ? tokenizer.id_bos : 1);
        if (int(prompt_ids.size()) >= max_ctx - 16) prompt_ids.resize(size_t(max_ctx - 16));
        st.prompt_n = int(prompt_ids.size());
        total_prompt_tokens.fetch_add(uint64_t(st.prompt_n), std::memory_order_relaxed);

        reset_state();
        auto tp0 = std::chrono::steady_clock::now();
        forward_prefill(prompt_ids.data(), int(prompt_ids.size()), /*need_last_logit=*/true);
        st.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();

        JsonSchemaState jsc;
        if (req.response_format_type == "json_object") {
            jsc = JsonSchemaState(JsonSchemaCompiled::compile_json_object());
        } else if (req.response_format_type == "json_schema") {
            jsc = JsonSchemaState(JsonSchemaCompiled::compile_schema(req.response_format_schema));
        } else if (req.response_format_type == "regex" && !req.response_format_regex.empty()) {
            jsc = JsonSchemaState::from_regex(req.response_format_regex);
        }
        StopSequenceFilter stop_filter;
        stop_filter.reset(req.stop);
        std::unordered_map<int32_t, int> gen_counts;
        std::mt19937_64 rng(req.seed ? req.seed : 42ULL);

        bool in_think = false;
        int max_new = std::clamp(req.max_tokens > 0 ? req.max_tokens : 2048, 1, std::max(1, max_ctx - cur_pos - 16));

        auto emit_tok = [&](int32_t tid) -> bool {
            if (tokenizer.is_stop(tid)) { st.finish_reason = "stop"; return false; }
            st.pred_n++;
            if (tid == tokenizer.id_think_s) { in_think = true;  return true; }
            if (tid == tokenizer.id_think_e) { in_think = false; return true; }
            std::string piece = tokenizer.decode_token(tid);
            // Allow [TOOL_CALLS] and [ARGS] special tokens through into content for StreamingToolCallParser!
            if (tokenizer.is_special(tid) && piece != "[TOOL_CALLS]" && piece != "[ARGS]") {
                return true;
            }
            if (in_think) {
                st.reasoning += piece;
                if (on_delta && !piece.empty()) on_delta("", piece);
                return true;
            }
            if (req.has_penalties()) gen_counts[tid]++;
            if (stop_filter.active()) {
                auto sr = stop_filter.push(piece);
                if (sr.stopped) {
                    if (!sr.emit.empty()) { st.content += sr.emit; if (on_delta) on_delta(sr.emit, ""); }
                    st.finish_reason = "stop";
                    return false;
                }
                if (jsc.active() && !piece.empty()) jsc.advance(piece);
                if (!sr.emit.empty()) { st.content += sr.emit; if (on_delta) on_delta(sr.emit, ""); }
            } else {
                if (jsc.active() && !piece.empty()) jsc.advance(piece);
                st.content += piece;
                if (on_delta && !piece.empty()) on_delta(piece, "");
            }
            return true;
        };

        auto tg0 = std::chrono::steady_clock::now();
        int32_t cur_tok = sample_from_slot(0, req, rng, jsc, jsc.active() && !in_think, gen_counts);
        std::vector<int32_t> hist = prompt_ids;
        ResumePromptLookup lookup;
        lookup.begin_request(prompt_ids.size());
        AdaptiveDraftController draft_ctrl;
        draft_ctrl.set_cost_model(&draft_cost_model);
        draft_ctrl.reset();
        const bool is_greedy = (req.temperature <= 1e-5f);

        bool keep_going = emit_tok(cur_tok);
        int last_h_slot = 0; // d_trunk_h[last_h_slot] corresponds to the token that produced cur_tok
        int n_draft_tot = 0, n_accept_tot = 0;

        auto build_slot_probs = [&](int slot, float temp, int top_k, float top_p, float min_p, float* out_p, int32_t* out_id) -> int {
            const float* vals = h_topk_val + size_t(slot) * 32;
            const int32_t* idxs = h_topk_idx + size_t(slot) * 32;
            float mx = vals[0];
            float inv_t = (temp > 1e-5f) ? (1.0f / temp) : 1.0f;
            float raw[32];
            float sum = 0.0f;
            int eff_k = (top_k > 0) ? std::min(top_k, 32) : 32;
            for (int k = 0; k < eff_k; ++k) {
                raw[k] = std::exp((vals[k] - mx) * inv_t);
                sum += raw[k];
            }
            float inv_s = 1.0f / std::max(sum, 1e-12f);
            float p_max = raw[0] * inv_s;
            float kept = 0.0f;
            int n = 0;
            for (int k = 0; k < eff_k; ++k) {
                float pn = raw[k] * inv_s;
                if (min_p > 0.0f && pn < min_p * p_max && n > 0) break;
                out_p[n]  = pn;
                out_id[n] = idxs[k];
                kept += pn;
                n++;
                if (top_p > 0.0f && top_p < 1.0f && kept >= top_p) break;
            }
            float inv_k = 1.0f / std::max(kept, 1e-12f);
            for (int k = 0; k < n; ++k) out_p[k] *= inv_k;
            return n;
        };

        auto sample_from_dist = [&](const float* probs, const int32_t* ids, int K) -> int32_t {
            std::uniform_real_distribution<float> dist(0.0f, 1.0f);
            float u = dist(rng), acc = 0.0f;
            for (int k = 0; k < K; ++k) {
                acc += probs[k];
                if (u <= acc) return ids[k];
            }
            return ids[std::max(0, K - 1)];
        };

        while (keep_going && st.pred_n < max_new && cur_pos < max_ctx - MAX_VERIFY) {
            if (req.is_cancelled && req.is_cancelled()) { st.cancelled = true; st.finish_reason = "cancelled"; break; }
            int rem = max_new - st.pred_n;
            bool can_spec = !jsc.active() && !req.has_penalties() && !req.logprobs && rem >= 2;
            if (can_spec) {
                auto ts0 = std::chrono::steady_clock::now();
                int32_t batch[MAX_VERIFY];
                batch[0] = cur_tok;
                float   q_probs[MAX_VERIFY][32];
                int32_t q_ids[MAX_VERIFY][32];
                int     q_K[MAX_VERIFY] = {};
                int n_draft = 0;
                bool from_lookup = false;
                size_t matched_start = ResumePromptLookup::kNoResume;
                int saved_mtp = mtp_pos;

                // 1. Zero-GPU-cost O(1) prompt/history lookup (up to 5 tokens!)
                int max_d = std::min(MAX_VERIFY - 1, rem - 1);
                int lk = lookup.propose(hist, cur_tok, is_greedy, max_d, batch + 1, matched_start);
                if (lk >= 2) {
                    from_lookup = true;
                    n_draft = lk;
                    for (int d = 0; d < n_draft; ++d) { q_probs[d][0] = 1.0f; q_ids[d][0] = batch[1 + d]; q_K[d] = 1; }
                } else if (mtp.loaded) {
                    // 2. Adaptive multi-step MTP drafting (up to d=5 tokens!)
                    int target_d = draft_ctrl.choose_depth(max_d, false);
                    int32_t prev_dt = cur_tok;
                    float cum_conf = 1.0f;
                    const float step_floor = is_greedy ? 0.34f : 0.36f;
                    const float cum_floor  = is_greedy ? 0.18f : 0.22f;
                    for (int d = 0; d < target_d; ++d) {
                        int32_t dt = run_mtp_step(prev_dt, last_h_slot, (d > 0), saved_mtp + d);
                        float conf = 1.0f;
                        if (is_greedy) {
                            int k = build_slot_probs(0, 0.7f, 32, 1.0f, 0.0f, q_probs[d], q_ids[d]);
                            (void)k;
                            conf = q_probs[d][0];
                            q_probs[d][0] = 1.0f; q_ids[d][0] = dt; q_K[d] = 1;
                        } else {
                            q_K[d] = build_slot_probs(0, req.temperature, req.top_k, req.top_p, req.min_p, q_probs[d], q_ids[d]);
                            dt = sample_from_dist(q_probs[d], q_ids[d], q_K[d]);
                            conf = 0.0f;
                            for (int k = 0; k < q_K[d]; ++k) if (q_ids[d][k] == dt) { conf = q_probs[d][k]; break; }
                        }
                        batch[1 + d] = dt;
                        n_draft = d + 1;
                        prev_dt = dt;
                        cum_conf *= conf;
                        if (conf < step_floor || (d >= 1 && cum_conf < cum_floor)) break;
                    }
                }

                if (n_draft > 0) {
                    if (from_lookup && mtp.loaded) {
                        // Populate MTP KV for batch[0] while d_trunk_h[last_h_slot] still holds previous step's h!
                        run_mtp_kv_catchup(batch[0], last_h_slot, saved_mtp);
                    }
                    n_draft_tot += n_draft;
                    int T = 1 + n_draft;
                    bool cap = forward_verify_t(batch, T);

                    int acc = 0;
                    int32_t bonus = 0;
                    bool rejected = false;
                    for (int d = 0; d < n_draft; ++d) {
                        if (is_greedy) {
                            int32_t target = sample_from_slot(d, req, rng, jsc, false, gen_counts);
                            if (target == batch[1 + d]) {
                                acc++;
                            } else {
                                bonus = target;
                                rejected = true;
                                break;
                            }
                        } else {
                            float pp[32]; int32_t pi[32];
                            int p_K = build_slot_probs(d, req.temperature, req.top_k, req.top_p, req.min_p, pp, pi);
                            int32_t cand = batch[1 + d];
                            float p_d = 0.0f, q_d = 0.0f;
                            for (int k = 0; k < p_K; ++k) if (pi[k] == cand) { p_d = pp[k]; break; }
                            for (int k = 0; k < q_K[d]; ++k) if (q_ids[d][k] == cand) { q_d = q_probs[d][k]; break; }
                            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                            float alpha_acc = (q_d > 0.0f) ? std::min(1.0f, p_d / q_d) : (p_d > 0.0f ? 1.0f : 0.0f);
                            if (u01(rng) <= alpha_acc) {
                                acc++;
                            } else {
                                // Exact lossless residual sampling: norm(max(0, p - q))
                                float res_p[32], rsum = 0.0f;
                                for (int k = 0; k < p_K; ++k) {
                                    float qv = 0.0f;
                                    for (int j = 0; j < q_K[d]; ++j) if (q_ids[d][j] == pi[k]) { qv = q_probs[d][j]; break; }
                                    res_p[k] = std::max(0.0f, pp[k] - qv);
                                    rsum += res_p[k];
                                }
                                if (rsum > 1e-8f) {
                                    for (int k = 0; k < p_K; ++k) res_p[k] /= rsum;
                                    bonus = sample_from_dist(res_p, pi, p_K);
                                } else {
                                    bonus = sample_from_dist(pp, pi, p_K);
                                }
                                rejected = true;
                                break;
                            }
                        }
                    }
                    if (!rejected) {
                        bonus = sample_from_slot(n_draft, req, rng, jsc, false, gen_counts);
                    }

                    n_accept_tot += acc;
                    if (acc < n_draft) {
                        rollback_gdp_to_snap(acc);
                    }
                    cur_pos += (acc + 1);
                    for (int d = 0; d <= acc; ++d) hist.push_back(batch[d]);

                    if (from_lookup) {
                        lookup.observe(matched_start, n_draft, acc);
                        if (mtp.loaded) {
                            for (int c = 1; c <= acc; ++c) {
                                run_mtp_kv_catchup(batch[c], c - 1, saved_mtp + c);
                            }
                            mtp_pos = saved_mtp + acc + 1;
                        }
                    } else if (mtp.loaded) {
                        draft_ctrl.observe(n_draft, acc);
                        if (acc == n_draft && n_draft > 0) {
                            run_mtp_kv_catchup(batch[n_draft], n_draft - 1, saved_mtp + n_draft);
                        }
                        mtp_pos = saved_mtp + acc + 1;
                    }

                    double step_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ts0).count();
                    if (!cap && !from_lookup && mtp.loaded && n_draft <= DraftCostModel::kMaxSingleDepth) {
                        draft_cost_model.observe_step(false, n_draft, float(step_ms));
                    }

                    last_h_slot = acc;
                    for (int d = 0; d < acc; ++d) {
                        if (!emit_tok(batch[1 + d])) { keep_going = false; break; }
                        if (st.pred_n >= max_new) { keep_going = false; break; }
                    }
                    if (keep_going && st.pred_n < max_new) {
                        cur_tok = bonus;
                        keep_going = emit_tok(cur_tok);
                    }
                    continue;
                }
            }

            hist.push_back(cur_tok);
            forward_decode_t1(cur_tok);
            last_h_slot = 0;
            TokenLogprobInfo lp{};
            cur_tok = sample_from_slot(0, req, rng, jsc, jsc.active() && !in_think, gen_counts, req.logprobs ? &lp : nullptr);
            if (req.logprobs && !in_think) st.logprobs.push_back(lp);
            keep_going = emit_tok(cur_tok);
        }

        if (!st.cancelled && !stop_filter.pending().empty()) {
            std::string rem = stop_filter.flush();
            if (!rem.empty()) { st.content += rem; if (on_delta) on_delta(rem, ""); }
        }
        if (st.finish_reason.empty()) st.finish_reason = (st.pred_n >= max_new) ? "length" : "stop";
        st.pred_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        st.draft_n = n_draft_tot;
        st.draft_accepted = n_accept_tot;
        total_gen_tokens.fetch_add(uint64_t(st.pred_n), std::memory_order_relaxed);
        if (st.pred_ms > 0.0 && st.pred_n > 0) last_decode_tps = st.pred_n * 1000.0 / st.pred_ms;
        if (n_draft_tot > 0) last_draft_accept = double(n_accept_tot) / double(n_draft_tot);

        fprintf(stderr, "[helios-nemochonk] prompt=%d %.1f t/s (%.0fms) | gen=%d %.1f t/s (%.0fms) | mtp %d/%d (%.1f%%) | %s\n",
                st.prompt_n, st.prompt_ms > 0 ? st.prompt_n * 1000.0 / st.prompt_ms : 0.0, st.prompt_ms,
                st.pred_n, st.pred_ms > 0 ? st.pred_n * 1000.0 / st.pred_ms : 0.0, st.pred_ms,
                n_accept_tot, n_draft_tot, n_draft_tot > 0 ? 100.0 * n_accept_tot / n_draft_tot : 0.0,
                st.finish_reason.c_str());
        return st;
    }

    void run_microprof() {
        fprintf(stderr, "\n=== [helios-nemochonk] MICROPROF START ===\n");
        hipEvent_t ev0, ev1;
        HELIOS_NC_HIP_CHECK(hipEventCreate(&ev0));
        HELIOS_NC_HIP_CHECK(hipEventCreate(&ev1));
        auto time_gpu = [&](auto&& fn) -> double {
            HELIOS_NC_HIP_CHECK(hipEventRecord(ev0, stream));
            fn();
            HELIOS_NC_HIP_CHECK(hipEventRecord(ev1, stream));
            HELIOS_NC_HIP_CHECK(hipEventSynchronize(ev1));
            float ms = 0.0f;
            HELIOS_NC_HIP_CHECK(hipEventElapsedTime(&ms, ev0, ev1));
            return double(ms);
        };

        // 1. Warmup + Timed Prefill T=2048 & T=5120
        std::vector<int32_t> toks(5120, 1000);
        for (int i = 0; i < 5120; ++i) toks[i] = 1000 + (i % 500);
        reset_state();
        forward_prefill(toks.data(), 1024, true); // warmup

        auto profile_pass = [&](int T, int pos_sim, bool run_sparse, const char* tag) {
            reset_state();
            cur_pos = pos_sim;
            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_tok_ids, toks.data(), size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            double t_hc = 0, t_gdp_proj = 0, t_gdp_core = 0, t_mqa_proj = 0, t_idx_score = 0, t_idx_sel = 0, t_mqa_attn = 0;
            double t_moe_dense = 0, t_moe_sync = 0, t_moe_up = 0, t_moe_dn = 0, t_moe_unp = 0, t_dffn = 0, t_lm = 0;

            t_hc += time_gpu([&]() {
                nemochonk::k_nc_gather_embd<<<T, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.type, tok_embd.rb,
                    d_tok_ids, nullptr, d_streams, T, n_embd);
                const auto& L0 = layers[0];
                if (L0.is_moe && L0.hc_moe_read) {
                    nemochonk::k_nc_hc_read_norm<<<T, 256, 0, stream>>>(
                        d_streams, L0.hc_moe_read, L0.ffn_pre_exp_norm, d_shortcut, (T <= MAX_VERIFY) ? d_shortcut_q8 : nullptr, T, n_embd, rms_eps);
                }
                nemochonk::k_nc_hc_read_norm<<<T, 256, 0, stream>>>(
                    d_streams, L0.hc_attn_read, L0.attn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, n_embd, rms_eps);
            });

            for (int il = 0; il < n_layer; ++il) {
                const auto& L = layers[size_t(il)];
                const Layer* nextL = (il + 1 < n_layer) ? &layers[size_t(il + 1)] : nullptr;

                if (L.is_recr) {
                    bool use_fp16_qkv = (T >= 64 && L.gdp_qkv.type == GGML_HALO_Q4_1_64);
                    bool reuse_q4     = (T >= 64 && L.gdp_qkv.type == GGML_HALO_Q4_1_64);
                    if (use_fp16_qkv) {
                        __half* qkv_fp16 = reinterpret_cast<__half*>(d_gdp_qkv);
                        t_gdp_proj += time_gpu([&]() {
                            linear(L.gdp_qkv, d_cur, d_x_q8, nullptr,    T, false, qkv_fp16);
                            linear(L.gdp_wg,  d_cur, d_x_q8, d_gdp_gate, T, reuse_q4);
                            linear_gdp_ab(L.gdp_ab, d_cur, d_gdp_alpha, d_gdp_beta, T);
                        });
                        t_gdp_core += time_gpu([&]() {
                            __half* mixed_fp16 = reinterpret_cast<__half*>(d_gdp_mixed);
                            nemochonk::k_nc_gdp_conv_silu_l2_prefill_fp16<<<dim3(33, T), 128, 0, stream>>>(
                                qkv_fp16, L.ssm_conv1d, L.conv_state, mixed_fp16, T);
                            nemochonk::k_nc_gdp_conv_state_update_fp16<<<((16896 / 4) + 255) / 256, 256, 0, stream>>>(
                                qkv_fp16, L.conv_state, T);
                            run_gdp_wy_or_rec_prefill(L, mixed_fp16, T);
                            nemochonk::k_nc_gdp_head_norm_q8<<<dim3(24, T), 32, 0, stream>>>(
                                d_gdp_out, L.ssm_norm, nullptr, T, rms_eps);
                        });
                    } else {
                        bool reuse_cur = (T > MAX_VERIFY && !reuse_q4);
                        t_gdp_proj += time_gpu([&]() {
                            linear(L.gdp_qkv, d_cur, d_x_q8, d_gdp_qkv,  T, false);
                            linear(L.gdp_wg,  d_cur, d_x_q8, d_gdp_gate, T, reuse_q4 || reuse_cur);
                            linear_gdp_ab(L.gdp_ab, d_cur, d_gdp_alpha, d_gdp_beta, T);
                        });
                        t_gdp_core += time_gpu([&]() {
                            if (T > MAX_VERIFY) {
                                __half* mixed_fp16 = reinterpret_cast<__half*>(d_gdp_mixed);
                                nemochonk::k_nc_gdp_conv_silu_l2_prefill<<<dim3(33, T), 128, 0, stream>>>(
                                    d_gdp_qkv, L.ssm_conv1d, L.conv_state, mixed_fp16, T);
                                nemochonk::k_nc_gdp_conv_state_update<<<((16896 / 4) + 255) / 256, 256, 0, stream>>>(
                                    d_gdp_qkv, L.conv_state, T);
                                run_gdp_wy_or_rec_prefill(L, mixed_fp16, T);
                            } else {
                                nemochonk::k_nc_gdp_conv_silu<<<(16896 + 255) / 256, 256, 0, stream>>>(
                                    d_gdp_qkv, L.ssm_conv1d, L.conv_state, nullptr, d_gdp_mixed, T, 16896, MAX_SNAPS);
                                nemochonk::k_nc_gdp_l2_norm<<<dim3(96, T), 32, 0, stream>>>(d_gdp_mixed, T, 16896);
                                nemochonk::k_nc_gdp_recurrent<<<dim3(24, 16), 128, 0, stream>>>(
                                    d_gdp_mixed, d_gdp_alpha, d_gdp_beta, L.ssm_a, L.ssm_dt_b, d_gdp_gate,
                                    L.gdp_state, nullptr, d_gdp_out, T, MAX_SNAPS);
                            }
                            nemochonk::k_nc_gdp_head_norm_q8<<<dim3(24, T), 32, 0, stream>>>(
                                d_gdp_out, L.ssm_norm, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, rms_eps);
                        });
                    }
                    t_gdp_proj += time_gpu([&]() {
                        linear(L.gdp_wo, d_gdp_out, d_x_q8, d_sub_out, T);
                    });
                } else {
                    const float* q_ptr = d_mqa_qkv;
                    t_mqa_proj += time_gpu([&]() {
                        linear(L.mqa_qkv, d_cur, d_x_q8, d_mqa_qkv, T);
                        bool reuse_fp16 = (T > MAX_VERIFY && !(L.mqa_qkv.type == GGML_HALO_Q4_1_64 && T >= 64));
                        linear(L.idx_k,   d_cur, d_x_q8, d_idx_k_raw, T, reuse_fp16);
                        nemochonk::k_nc_layernorm<<<T, 256, 0, stream>>>(d_idx_k_raw, L.idx_k_norm, L.idx_k_norm_b, d_idx_k, T, idx_dim, ln_eps);
                        if (T == 1) {
                            nemochonk::k_nc_mqa_store_kv<<<1, 256, 0, stream>>>(
                                d_mqa_qkv + 4096, d_mqa_qkv + 4352, d_idx_k, L.k_cache, L.v_cache, L.idx_k_cache, nullptr, pos_sim, 1);
                        } else {
                            nemochonk::k_nc_split_mqa_qkv<<<dim3((4608 + 255) / 256, T), 256, 0, stream>>>(
                                d_mqa_qkv, d_mqa_out, d_sh_out, d_lat_up_out, T);
                            nemochonk::k_nc_mqa_store_kv<<<T, 256, 0, stream>>>(
                                d_sh_out, d_lat_up_out, d_idx_k, L.k_cache, L.v_cache, L.idx_k_cache, nullptr, pos_sim, T);
                            q_ptr = d_mqa_out;
                        }
                    });
                    const int32_t* sparse_list = nullptr;
                    if (run_sparse && (pos_sim + T) > idx_top_k) {
                        t_mqa_proj += time_gpu([&]() {
                            nemochonk::k_nc_layernorm<<<T, 256, 0, stream>>>(d_cur, L.idx_q_norm, L.idx_q_norm_b, d_idx_q_ln, T, n_embd, ln_eps);
                            if (T <= MAX_VERIFY) nemochonk::k_nc_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, T), 256, 0, stream>>>(d_idx_q_ln, d_x_q8, T, n_embd);
                            linear(L.idx_q_b, d_idx_q_ln, d_x_q8, d_idx_q, T);
                            linear(L.idx_proj, d_cur, nullptr, d_idx_w, T);
                        });
                        for (int t0 = 0; t0 < T; t0 += IDX_TILE_T) {
                            int nt = std::min(IDX_TILE_T, T - t0);
                            int p0 = pos_sim + t0;
                            int kv_stride = std::min(max_ctx, p0 + nt);
                            t_idx_score += time_gpu([&]() {
                                nemochonk::k_nc_idx_score_wmma<<<dim3((kv_stride + 63) / 64, (nt + 63) / 64), 128, 0, stream>>>(
                                    d_idx_q + size_t(t0) * 512, d_idx_w + size_t(t0) * 4,
                                    L.idx_k_cache, d_idx_scores, kv_stride, p0, nt);
                            });
                            t_idx_sel += time_gpu([&]() {
                                nemochonk::k_nc_idx_select_top2048_fast<<<nt, 256, 0, stream>>>(
                                    d_idx_scores, kv_stride, d_idx_top + size_t(t0) * idx_top_k, idx_top_k, p0, nt);
                            });
                        }
                        sparse_list = d_idx_top;
                    }
                    float* attn_dst = (T == 1) ? d_mqa_out : d_mqa_qkv;
                    t_mqa_attn += time_gpu([&]() {
                        if (T > MAX_VERIFY) {
                            nemochonk::k_nc_mqa_flash2_wmma<<<T, 128, 0, stream>>>(
                                q_ptr, L.k_cache, L.v_cache, sparse_list, idx_top_k, attn_dst, pos_sim, T);
                        } else {
                            nemochonk::k_nc_mqa_attn<<<dim3(16, T), 128, 0, stream>>>(
                                q_ptr, L.k_cache, L.v_cache, sparse_list, idx_top_k, attn_dst, nullptr, pos_sim, T);
                        }
                    });
                    t_mqa_proj += time_gpu([&]() {
                        if (T <= MAX_VERIFY) nemochonk::k_nc_quantize_q8<<<dim3(((4096 / 32) + 7) / 8, T), 256, 0, stream>>>(attn_dst, d_x_q8, T, 4096);
                        linear(L.mqa_wo, attn_dst, d_x_q8, d_sub_out, T);
                    });
                }

                if (L.has_ffn) {
                    t_hc += time_gpu([&]() {
                        nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                            d_streams, L.hc_attn_mix, L.hc_attn_write, d_sub_out, nullptr,
                            L.hc_ffn_read, L.ffn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, nullptr,
                            nullptr, nullptr, nullptr, nullptr, T, n_embd, rms_eps);
                    });
                    const float* ffn_u1 = d_sub_out;
                    const float* ffn_u2 = nullptr;
                    if (L.is_moe) {
                        t_moe_dense += time_gpu([&]() {
                            linear(L.ffn_gate_inp, d_shortcut, nullptr, d_router_logits, T);
                            nemochonk::k_nc_moe_top10_sigmoid<<<T, 32, 0, stream>>>(
                                d_router_logits, L.exp_probs_b, d_exp_ids, d_exp_w,
                                T, n_expert, n_expert_used, expert_weights_scale, router_bias_on_logits);
                            linear(L.ffn_latent_down, d_shortcut, d_shortcut_q8, d_latent, T);
                        });
                        if (T > MAX_VERIFY) {
                            const int total_pairs = T * n_expert_used;
                            const bool use_bn128 = (T > 2560);
                            const int task_bn = use_bn128 ? 128 : 64;
                            auto c0 = std::chrono::steady_clock::now();
                            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(h_exp_ids, d_exp_ids, size_t(total_pairs) * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
                            HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
                            int exp_cnt[512] = {}, exp_cur[512] = {};
                            for (int i = 0; i < total_pairs; ++i) { int e = h_exp_ids[i]; if (e >= 0 && e < n_expert) exp_cnt[e]++; }
                            int off = 0, n_tasks = 0;
                            for (int e = 0; e < n_expert; ++e) {
                                int c = exp_cnt[e]; if (c <= 0) continue;
                                exp_cur[e] = off;
                                for (int k = 0; k < c; k += task_bn) if (n_tasks < MAX_MOE_TASKS) h_moe_tasks[n_tasks++] = MoETask{e, off + k, std::min(task_bn, c - k), 0};
                                off += c;
                            }
                            for (int i = 0; i < total_pairs; ++i) { int e = h_exp_ids[i]; int p = exp_cur[e]++; h_moe_pad_to_pair[p] = i; h_moe_pair_to_pad[i] = p; }
                            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_moe_pad_to_pair, h_moe_pad_to_pair, size_t(total_pairs) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_moe_pair_to_pad, h_moe_pair_to_pad, size_t(total_pairs) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
                            HELIOS_NC_HIP_CHECK(hipMemcpyAsync(d_moe_tasks,       h_moe_tasks,       size_t(n_tasks) * sizeof(MoETask),     hipMemcpyHostToDevice, stream));
                            HELIOS_NC_HIP_CHECK(hipStreamSynchronize(stream));
                            t_moe_sync += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - c0).count();

                            t_moe_up += time_gpu([&]() {
                                size_t lat_n = size_t(T) * size_t(moe_latent_size);
                                k_f32_to_fp16<<<(lat_n + 255) / 256, 256, 0, stream>>>(d_latent, d_x_fp16, lat_n);
                                if (use_bn128) {
                                    nemochonk::k_nc_moe_wmma_mxfp4<true, 128><<<dim3(L.ff_dim / 64, n_tasks), 256, 0, stream>>>(
                                        L.ffn_up_exps, L.up_row_bytes, L.up_exp_stride,
                                        d_x_fp16, d_moe_pad_to_pair, d_moe_tasks, n_tasks,
                                        d_moe_inter_pad_fp16, moe_latent_size, L.ff_dim, n_expert_used, relu_clamp);
                                } else {
                                    nemochonk::k_nc_moe_wmma_mxfp4<true, 64><<<dim3(L.ff_dim / 128, n_tasks), 256, 0, stream>>>(
                                        L.ffn_up_exps, L.up_row_bytes, L.up_exp_stride,
                                        d_x_fp16, d_moe_pad_to_pair, d_moe_tasks, n_tasks,
                                        d_moe_inter_pad_fp16, moe_latent_size, L.ff_dim, n_expert_used, relu_clamp);
                                }
                            });
                            t_moe_dn += time_gpu([&]() {
                                if (use_bn128) {
                                    nemochonk::k_nc_moe_wmma_mxfp4<false, 128><<<dim3(moe_latent_size / 64, n_tasks), 256, 0, stream>>>(
                                        L.ffn_down_exps, L.down_row_bytes, L.down_exp_stride,
                                        d_moe_inter_pad_fp16, nullptr, d_moe_tasks, n_tasks,
                                        d_moe_down_pad_fp16, L.ff_dim, moe_latent_size, n_expert_used, 0.0f);
                                } else {
                                    nemochonk::k_nc_moe_wmma_mxfp4<false, 64><<<dim3(moe_latent_size / 128, n_tasks), 256, 0, stream>>>(
                                        L.ffn_down_exps, L.down_row_bytes, L.down_exp_stride,
                                        d_moe_inter_pad_fp16, nullptr, d_moe_tasks, n_tasks,
                                        d_moe_down_pad_fp16, L.ff_dim, moe_latent_size, n_expert_used, 0.0f);
                                }
                            });
                            t_moe_unp += time_gpu([&]() {
                                nemochonk::k_nc_moe_unpermute_reduce_fp16<<<dim3((moe_latent_size + 255) / 256, T), 256, 0, stream>>>(
                                    d_moe_down_pad_fp16, d_moe_pair_to_pad, d_exp_w, d_moe_lat_out, T, n_expert_used, moe_latent_size);
                            });
                        } else {
                            t_moe_up += time_gpu([&]() {
                                nemochonk::k_nc_moe_up_mxfp4_t1<<<dim3((L.ff_dim + 15) / 16, n_expert_used, T), 128, 0, stream>>>(
                                    L.ffn_up_exps, L.up_exp_stride, L.up_row_bytes,
                                    d_latent, d_exp_ids, d_moe_inter, n_expert_used, L.ff_dim, relu_clamp);
                            });
                            t_moe_dn += time_gpu([&]() {
                                nemochonk::k_nc_moe_down_mxfp4_t1<<<dim3((moe_latent_size + 15) / 16, n_expert_used, T), 128, 0, stream>>>(
                                    L.ffn_down_exps, L.down_exp_stride, L.down_row_bytes,
                                    d_moe_inter, d_exp_ids, d_exp_w, d_moe_down_part, n_expert_used, moe_latent_size, L.ff_dim);
                                nemochonk::k_nc_moe_reduce_sum<<<dim3((moe_latent_size + 255) / 256, T), 256, 0, stream>>>(
                                    d_moe_down_part, d_moe_lat_out, T, n_expert_used, moe_latent_size);
                            });
                        }
                        t_moe_dense += time_gpu([&]() {
                            nemochonk::k_nc_rmsnorm_q8<<<T, 256, 0, stream>>>(
                                d_moe_lat_out, L.ffn_routed_norm, d_latent, (T <= MAX_VERIFY) ? d_shortcut_q8 : nullptr, T, moe_latent_size, rms_eps);
                            linear(L.ffn_latent_up, d_latent, d_shortcut_q8, d_lat_up_out, T);
                            if (T >= 64 && L.ffn_up_shexp.type == GGML_HALO_Q4_1_64 && L.ffn_down_shexp.type == GGML_HALO_Q4_1_64) {
                                __half* mid_fp16 = reinterpret_cast<__half*>(d_sh_mid);
                                linear(L.ffn_up_shexp, d_cur, d_x_q8, nullptr, T, false, mid_fp16);
                                nemochonk::k_nc_relu_clamp_sqr_fp16_to_q8_tile64<<<dim3(L.ff_dim >> 6, (T + 15) >> 4), 64, 0, stream>>>(
                                    mid_fp16, d_x_q8t, T, L.ff_dim, relu_clamp);
                                linear(L.ffn_down_shexp, nullptr, nullptr, d_sh_out, T, true);
                            } else {
                                linear(L.ffn_up_shexp, d_cur, d_x_q8, d_sh_mid, T);
                                nemochonk::k_nc_relu_clamp_sqr_q8<<<dim3(((L.ff_dim / 32) + 7) / 8, T), 256, 0, stream>>>(
                                    d_sh_mid, d_sh_mid, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, L.ff_dim, relu_clamp);
                                linear(L.ffn_down_shexp, d_sh_mid, d_x_q8, d_sh_out, T);
                            }
                        });
                        ffn_u1 = d_sh_out;
                        ffn_u2 = d_lat_up_out;
                    } else {
                        t_dffn += time_gpu([&]() {
                            if (T >= 64 && L.ffn_up.type == GGML_HALO_Q4_1_64 && L.ffn_down.type == GGML_HALO_Q4_1_64) {
                                __half* mid_fp16 = reinterpret_cast<__half*>(d_ffn_mid);
                                linear(L.ffn_up, d_cur, d_x_q8, nullptr, T, false, mid_fp16);
                                nemochonk::k_nc_relu_clamp_sqr_fp16_to_q8_tile64<<<dim3(L.ff_dim >> 6, (T + 15) >> 4), 64, 0, stream>>>(
                                    mid_fp16, d_x_q8t, T, L.ff_dim, relu_clamp);
                                linear(L.ffn_down, nullptr, nullptr, d_sub_out, T, true);
                            } else {
                                linear(L.ffn_up, d_cur, d_x_q8, d_ffn_mid, T);
                                nemochonk::k_nc_relu_clamp_sqr_q8<<<dim3(((L.ff_dim / 32) + 7) / 8, T), 256, 0, stream>>>(
                                    d_ffn_mid, d_ffn_mid, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, L.ff_dim, relu_clamp);
                                linear(L.ffn_down, d_ffn_mid, d_x_q8, d_sub_out, T);
                            }
                        });
                    }
                    t_hc += time_gpu([&]() {
                        if (nextL) {
                            bool next_moe = (nextL->is_moe && nextL->hc_moe_read != nullptr);
                            nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                                d_streams, L.hc_ffn_mix, L.hc_ffn_write, ffn_u1, ffn_u2,
                                nextL->hc_attn_read, nextL->attn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, nullptr,
                                next_moe ? nextL->hc_moe_read : nullptr, next_moe ? nextL->ffn_pre_exp_norm : nullptr,
                                next_moe ? d_shortcut : nullptr, (next_moe && T <= MAX_VERIFY) ? d_shortcut_q8 : nullptr,
                                T, n_embd, rms_eps);
                        } else {
                            nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                                d_streams, L.hc_ffn_mix, L.hc_ffn_write, ffn_u1, ffn_u2,
                                hc_head_read, output_norm, d_cur, d_x_q8, d_lat_up_out,
                                nullptr, nullptr, nullptr, nullptr, T, n_embd, rms_eps);
                        }
                    });
                } else {
                    t_hc += time_gpu([&]() {
                        if (nextL) {
                            bool next_moe = (nextL->is_moe && nextL->hc_moe_read != nullptr);
                            nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                                d_streams, L.hc_attn_mix, L.hc_attn_write, d_sub_out, nullptr,
                                nextL->hc_attn_read, nextL->attn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, nullptr,
                                next_moe ? nextL->hc_moe_read : nullptr, next_moe ? nextL->ffn_pre_exp_norm : nullptr,
                                next_moe ? d_shortcut : nullptr, (next_moe && T <= MAX_VERIFY) ? d_shortcut_q8 : nullptr,
                                T, n_embd, rms_eps);
                        } else {
                            nemochonk::k_nc_hc_write_read_norm<<<T, 256, 0, stream>>>(
                                d_streams, L.hc_attn_mix, L.hc_attn_write, d_sub_out, nullptr,
                                hc_head_read, output_norm, d_cur, d_x_q8, d_lat_up_out,
                                nullptr, nullptr, nullptr, nullptr, T, n_embd, rms_eps);
                        }
                    });
                }
            }
            t_lm += time_gpu([&]() {
                if (T <= MAX_VERIFY) linear(lm_head, d_cur, d_x_q8, d_logits, T);
                else linear(lm_head, d_cur + size_t(T - 1) * n_embd, d_x_q8 + size_t(T - 1) * (n_embd / 32), d_logits, 1);
            });
            double tot = t_hc + t_gdp_proj + t_gdp_core + t_mqa_proj + t_idx_score + t_idx_sel + t_mqa_attn
                       + t_moe_dense + t_moe_sync + t_moe_up + t_moe_dn + t_moe_unp + t_dffn + t_lm;
            fprintf(stderr,
                "\n[MICROPROF %s] T=%d pos=%d | TOTAL=%.2f ms (%.1f tok/s)\n"
                "  GDP_proj   : %7.2f ms (%4.1f%%)\n"
                "  GDP_core   : %7.2f ms (%4.1f%%)\n"
                "  MQA_proj   : %7.2f ms (%4.1f%%)\n"
                "  Idx_score  : %7.2f ms (%4.1f%%)\n"
                "  Idx_select : %7.2f ms (%4.1f%%)\n"
                "  MQA_attn   : %7.2f ms (%4.1f%%)\n"
                "  MoE_dense  : %7.2f ms (%4.1f%%)\n"
                "  MoE_sync   : %7.2f ms (%4.1f%%)\n"
                "  MoE_up     : %7.2f ms (%4.1f%%)\n"
                "  MoE_dn     : %7.2f ms (%4.1f%%)\n"
                "  MoE_unperm : %7.2f ms (%4.1f%%)\n"
                "  Dense_FFN  : %7.2f ms (%4.1f%%)\n"
                "  HC_rw      : %7.2f ms (%4.1f%%)\n"
                "  LM_head    : %7.2f ms (%4.1f%%)\n",
                tag, T, pos_sim, tot, T * 1000.0 / tot,
                t_gdp_proj,  100*t_gdp_proj/tot,
                t_gdp_core,  100*t_gdp_core/tot,
                t_mqa_proj,  100*t_mqa_proj/tot,
                t_idx_score, 100*t_idx_score/tot,
                t_idx_sel,   100*t_idx_sel/tot,
                t_mqa_attn,  100*t_mqa_attn/tot,
                t_moe_dense, 100*t_moe_dense/tot,
                t_moe_sync,  100*t_moe_sync/tot,
                t_moe_up,    100*t_moe_up/tot,
                t_moe_dn,    100*t_moe_dn/tot,
                t_moe_unp,   100*t_moe_unp/tot,
                t_dffn,      100*t_dffn/tot,
                t_hc,        100*t_hc/tot,
                t_lm,        100*t_lm/tot);
        };

        profile_pass(2048, 0,     false, "PREFILL_2K_POS0");
        profile_pass(5120, 0,     true,  "PREFILL_5K_POS0");
        profile_pass(2048, 20480, true,  "PREFILL_2K_POS20K");
        profile_pass(1,    512,   false, "DECODE_T1_POS512");
        profile_pass(4,    512,   false, "VERIFY_T4_POS512");

        // 2. Graphed Verify T=1..MAX_VERIFY + MTP step wall-clock latency
        reset_state();
        cur_pos = 512;
        int32_t b8[8] = {100, 101, 102, 103, 104, 105, 106, 107};
        for (int rep = 0; rep < 2; ++rep) {
            cur_pos = 512;
            forward_decode_t1(100);
            for (int T = 2; T <= MAX_VERIFY; ++T) {
                cur_pos = 512;
                forward_verify_t(b8, T);
            }
            if (mtp.loaded) {
                run_mtp_step(100, 0, false, 512);
                run_mtp_step(101, 0, true,  513);
            }
        }
        auto wall_ms = [&](auto&& fn, int iters) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < iters; ++i) fn();
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / iters;
        };
        fprintf(stderr, "\n[MICROPROF GRAPHED WALL-CLOCK]\n");
        double ms_t1 = wall_ms([&](){ cur_pos=512; forward_decode_t1(100); }, 10);
        fprintf(stderr, "  decode T=1 : %.2f ms (%.1f t/s)\n", ms_t1, 1000.0 / ms_t1);
        for (int T = 2; T <= MAX_VERIFY; ++T) {
            double ms = wall_ms([&](){ cur_pos=512; forward_verify_t(b8, T); }, 8);
            fprintf(stderr, "  verify T=%d : %.2f ms (%.2f ms/tok)\n", T, ms, ms / T);
        }
        if (mtp.loaded) {
            double ms_m0 = wall_ms([&](){ run_mtp_step(100, 0, false, 512); }, 10);
            double ms_m1 = wall_ms([&](){ run_mtp_step(101, 0, true,  513); }, 10);
            fprintf(stderr, "  mtp step0  : %.2f ms | chain: %.2f ms\n", ms_m0, ms_m1);
        }

        // 3. Live 160-token code generation with MTP (draft_vocab = 65536)
        draft_n_vocab = 65536;
        GenRequest req{};
        ChatMessage m; m.role = "user";
        m.content = "Write a complete Python implementation of a thread-safe LRU cache with TTL expiration using a doubly linked list and dictionary. Output only Python code.";
        req.messages = {m};
        req.enable_thinking = false;
        req.reasoning_effort = "off";
        req.temperature = 0.0f;
        req.max_tokens = 160;
        fprintf(stderr, "\n[MICROPROF LIVE CODE GEN (MTP=%s, draft_vocab=%d)]\n", mtp.loaded ? "ON" : "OFF", draft_n_vocab);
        auto st = generate(req, nullptr);
        fprintf(stderr, "  content  : %.120s\n", st.content.c_str());

        HELIOS_NC_HIP_CHECK(hipEventDestroy(ev0));
        HELIOS_NC_HIP_CHECK(hipEventDestroy(ev1));
        fprintf(stderr, "=== [helios-nemochonk] MICROPROF DONE ===\n\n");
    }

    std::string memory_json() const {
        std::ostringstream o;
        o << "{\"arch\":\"nemochonk\",\"backend\":\"hip\",\"gpu_bytes\":" << total_gpu_bytes
          << ",\"ctx_pos\":" << cur_pos << ",\"max_ctx\":" << max_ctx
          << ",\"mtp\":" << (mtp.loaded ? "true" : "false")
          << ",\"last_decode_tps\":" << last_decode_tps
          << ",\"last_draft_accept\":" << last_draft_accept << "}";
        return o.str();
    }

    std::string metrics_prometheus() const {
        std::ostringstream o;
        o << "helios_decode_tokens_per_second " << last_decode_tps << "\n"
          << "helios_speculative_accept_rate " << last_draft_accept << "\n"
          << "helios_requests_total " << total_requests.load() << "\n"
          << "helios_prompt_tokens_total " << total_prompt_tokens.load() << "\n"
          << "helios_generation_tokens_total " << total_gen_tokens.load() << "\n";
        return o.str();
    }
};

} // namespace halo
