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

// Gather T embeddings from HALO_Q8_0 or HALO_Q4_1 into [T, D] and optionally init 3-stream HC [T, D, 3]!
// Grid: T, Block: 256.
__global__ void k_nc_gather_embd(
    const uint8_t* __restrict__ tok_embd, uint32_t type, size_t rb,
    const int32_t* __restrict__ d_toks,
    float* __restrict__ out_1d,      // optional [T, D]
    float* __restrict__ out_streams, // optional [T, D, 3]
    int T, int D)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int32_t tok_id = d_toks[t];
    if (tok_id < 0) tok_id = 0;

    const uint8_t* row = tok_embd + size_t(tok_id) * rb;
    int nb = D >> 5;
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
        if (out_streams) {
            size_t base = (size_t(t) * D + c) * 3;
            out_streams[base + 0] = v;
            out_streams[base + 1] = v;
            out_streams[base + 2] = v;
        }
    }
}

// Static 3-stream Hyper-Connection Read + RMSNorm + optional Q8_1 quantization!
// streams layout: [T, D, 3]. sum[t, c] = w[0]*s0 + w[1]*s1 + w[2]*s2; y = RMSNorm(sum, norm_w, eps).
// Grid: T, Block: 256.
__global__ void k_nc_hc_read_norm(
    const float* __restrict__ streams,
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
    const float* sbase = streams + size_t(t) * D * 3;

    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        size_t o = size_t(c) * 3;
        float v = w0 * sbase[o + 0] + w1 * sbase[o + 1] + w2 * sbase[o + 2];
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
        smem[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    int nb = D >> 5;
    float* yr = out_f32 + size_t(t) * D;
    float* rr = out_raw ? (out_raw + size_t(t) * D) : nullptr;
    block_q8_1_act* qr = out_q8 ? (out_q8 + size_t(t) * nb) : nullptr;
    for (int b = wave; b < nb; b += 8) {
        int c = (b << 5) + lane;
        size_t o = size_t(c) * 3;
        float raw = w0 * sbase[o + 0] + w1 * sbase[o + 1] + w2 * sbase[o + 2];
        if (rr) rr[c] = raw;
        float v = raw * inv * norm_w[c];
        yr[c] = v;
        if (qr) store_q8_1_lane(qr[b], v, lane);
    }
}

// Static 3-stream Hyper-Connection Write:
// new_s[j] = sum_{i=0..2} mix[j*3 + i] * old_s[i] + write_w[j] * update[t, c]
// Grid: dim3((D + 255) / 256, T), Block: 256.
__global__ void k_nc_hc_write(
    float* __restrict__ streams,         // [T, D, 3]
    const float* __restrict__ hc_mix,    // [3, 3] (GGML [ne0=3 (src), ne1=3 (dst)])
    const float* __restrict__ hc_write,  // [3]
    const float* __restrict__ update,    // [T, D]
    int T, int D)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (c >= D || t >= T) return;
    size_t o = (size_t(t) * D + c) * 3;
    float s0 = streams[o + 0], s1 = streams[o + 1], s2 = streams[o + 2];
    float u = update[size_t(t) * D + c];
    float n0 = hc_mix[0] * s0 + hc_mix[1] * s1 + hc_mix[2] * s2 + hc_write[0] * u;
    float n1 = hc_mix[3] * s0 + hc_mix[4] * s1 + hc_mix[5] * s2 + hc_write[1] * u;
    float n2 = hc_mix[6] * s0 + hc_mix[7] * s1 + hc_mix[8] * s2 + hc_write[2] * u;
    streams[o + 0] = n0;
    streams[o + 1] = n1;
    streams[o + 2] = n2;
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

// Sigmoid router + score-space bias top-10 selection + normalization * expert_weights_scale!
// Grid: T, Block: 256 (each thread handles 2 experts out of 512).
__global__ void k_nc_moe_top10_sigmoid(
    const float* __restrict__ logits,  // [T, 512]
    const float* __restrict__ bias,    // [512]
    int32_t* __restrict__ out_ids,     // [T, 10]
    float* __restrict__ out_w,         // [T, 10]
    int T, int n_exp, int top_k, float w_scale, bool bias_on_logits)
{
    int t = blockIdx.x;
    int tid = threadIdx.x;
    if (t >= T) return;

    __shared__ float sm_score[512];
    __shared__ float sm_prob[512];
    const float* lrow = logits + size_t(t) * n_exp;
    for (int e = tid; e < n_exp; e += 256) {
        float l = lrow[e];
        float b = bias ? bias[e] : 0.0f;
        float p = 1.0f / (1.0f + expf(-l));
        sm_prob[e] = p;
        sm_score[e] = bias_on_logits ? (1.0f / (1.0f + expf(-(l + b)))) : (p + b);
    }
    __syncthreads();

    if (tid == 0) {
        int32_t sel_id[16];
        float sel_p[16];
        float p_sum = 0.0f;
        for (int k = 0; k < top_k; ++k) {
            int best_e = 0;
            float best_s = -1e30f;
            for (int e = 0; e < n_exp; ++e) {
                if (sm_score[e] > best_s) {
                    best_s = sm_score[e];
                    best_e = e;
                }
            }
            sel_id[k] = best_e;
            sel_p[k] = sm_prob[best_e];
            p_sum += sel_p[k];
            sm_score[best_e] = -1e30f;
        }
        float inv_sum = (p_sum > 1e-20f) ? (w_scale / p_sum) : 0.0f;
        for (int k = 0; k < top_k; ++k) {
            out_ids[size_t(t) * top_k + k] = sel_id[k];
            out_w[size_t(t) * top_k + k]   = sel_p[k] * inv_sum;
        }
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

// Decode one K16 half of an MXFP4 block in VGPRs + 1-cycle v_permlanex16 swap!
__device__ __forceinline__ void wmma_decode_mxfp4_pair_reg(
    uint4 q16, uint8_t e_byte, int f_c, f16x16& a_lo, f16x16& a_hi)
{
    const float d = d_e8m0_to_fp32_half(e_byte);
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
    const uint32_t sh = 4u * uint32_t(f_c);
    __half2 h[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t w = words[i] >> sh;
        float v0 = d * decode_mxfp4_nibble(w & 0xFu);
        float v1 = d * decode_mxfp4_nibble((w >> 8) & 0xFu);
        float v2 = d * decode_mxfp4_nibble((w >> 16) & 0xFu);
        float v3 = d * decode_mxfp4_nibble((w >> 24) & 0xFu);
        h[2 * i + 0] = __floats2half2_rn(v0, v1);
        h[2 * i + 1] = __floats2half2_rn(v2, v3);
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
// Single-Kernel Fused MXFP4 -> RDNA3.5 FP16 WMMA Grouped MoE Prefill!
// - ZERO global FP16 weight materialization (eliminates 172 GB/chunk DRAM/MALL traffic!)
// - ONE launch per layer for UP (fused gather + ReLU-tanh-16^2) & ONE for DOWN!
// - 128(N) x 64(T), BK=2 double-buffered, 17.7 KB LDS (3 blocks/CU), 0 spills!
// Grid: dim3(N_out / 128, n_tasks), Block: 256 (8 waves)
// ============================================================================
template<bool APPLY_ACT>
__global__ void __launch_bounds__(256) k_nc_moe_wmma_mxfp4(
    const uint8_t* __restrict__ W_exps, size_t rb, size_t exp_stride,
    const __half* __restrict__ X_fp16,
    const int32_t* __restrict__ pad_to_pair, // used when APPLY_ACT (UP gathers from X_fp16[tok])
    const MoETask* __restrict__ tasks, int n_tasks,
    __half* __restrict__ Y_pad_fp16,
    int K_in, int N_out, int top_k, float clamp_lim)
{
    constexpr int BN = 64;
    constexpr int BK = 2;
    const int NB = K_in >> 5;
    constexpr int ACT_STRIDE = BN + 1;              // 65 uint4
    constexpr int ACT_U4     = BK * 4 * ACT_STRIDE; // 520 uint4 = 8,320 B
    constexpr int EPI_STRIDE = 128 + 8;             // 136 halfs
    constexpr int EPI_HALFS  = BN * EPI_STRIDE;     // 17,408 B

    int tidx = blockIdx.y;
    if (tidx >= n_tasks) return;
    MoETask tk = tasks[tidx];
    int e = tk.exp_id, t0 = tk.start, m = tk.count;
    int live_tok_tiles = (m + 15) >> 4; // 1..4
    int bn = blockIdx.x << 7;           // 128 N-cols per block

    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int f_c = half_id ^ (sub_lane & 1);

    __shared__ int32_t s_tok[64];
    __shared__ __attribute__((aligned(16))) union {
        uint4  s_act[ACT_U4];
        __half s_out[EPI_HALFS];
    } sh;

    if constexpr (APPLY_ACT) {
        if (tid < 64) {
            s_tok[tid] = (tid < m) ? (pad_to_pair[t0 + tid] / top_k) : -1;
        }
        __syncthreads();
    }

    const uint8_t* w_row = W_exps + size_t(e) * exp_stride + size_t(bn + wave * 16 + sub_lane) * rb;
    int x_t0  = tid >> 3; // 0..31
    int x_sub = tid & 7;  // 0..7
    int tok_idx[2];
    if constexpr (APPLY_ACT) {
        tok_idx[0] = s_tok[x_t0];
        tok_idx[1] = s_tok[x_t0 + 32];
    }

    uint4   w_q[2][BK];
    uint8_t w_e[2][BK];
    uint4   a_data[2];

    auto fetch_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int b = 0; b < BK; ++b) {
            int kb = kb0 + b;
            load_mxfp4_blk_aligned(w_row + size_t(kb) * 17, w_e[S][b], w_q[S][b]);
        }
        int x_koff = kb0 * 32 + x_sub * 8;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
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
                const uint4* frag = sh.s_act + (kb * 4) * ACT_STRIDE + j * 16 + sub_lane;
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
        for (int i = 0; i < 2; ++i) sh.s_act[x_sub * ACT_STRIDE + x_t0 + i * 32] = a_data[i];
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
        int tr = j * 16 + sub_lane;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = acc[j][i];
            if constexpr (APPLY_ACT) {
                float y = (clamp_lim > 0.0f) ? (clamp_lim * tanhf(v / clamp_lim)) : v;
                v = (y > 0.0f) ? (y * y) : 0.0f;
            }
            sh.s_out[tr * EPI_STRIDE + wave * 16 + 2 * i + half_id] = __float2half_rn(v);
        }
    }
    __syncthreads();
    // 64 tokens * (128 / 8 = 16 uint4) = 1024 uint4 -> 4 uint4/thread
    #pragma unroll
    for (int unit = 0; unit < 4; ++unit) {
        int flat = unit * 256 + tid;
        int tr = flat >> 4;        // 0..63
        int c8 = (flat & 15) * 8;  // 0..120 step 8
        if (tr < m) {
            *reinterpret_cast<uint4*>(Y_pad_fp16 + size_t(t0 + tr) * N_out + bn + c8) =
                *reinterpret_cast<const uint4*>(sh.s_out + tr * EPI_STRIDE + c8);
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
    static constexpr int MAX_MOE_PAD   = 10240; // max_batch(1024) * top_k(10) exact pairs (zero padding!)
    static constexpr int MAX_MOE_TASKS = 1024;  // <= 512 experts + 10240/64 chunks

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
        WRef   gdp_alpha;    // [D -> 24]
        WRef   gdp_beta;     // [D -> 72]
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
    int    max_batch = 1024;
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
    float*          d_streams = nullptr;    // [max_batch, D, 3]
    float*          d_cur = nullptr;        // [max_batch, D]
    float*          d_shortcut = nullptr;   // [max_batch, D]
    block_q8_1_act* d_x_q8 = nullptr;       // [max_batch, max_k/32]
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

    // Repack 1 or more row-stacked Q8_0 matrices into HALO_Q8_0 (lossless) or HALO_Q4_1!
    WRef upload_repack_dense(const GGUFFile& g, const std::vector<std::string>& names, bool to_q4, void* d_stage, size_t stage_bytes) {
        int K = 0, N_tot = 0;
        for (const auto& nm : names) {
            const auto& tv = g.get(nm);
            if (K == 0) K = int(tv.ne[0]);
            N_tot += int(tv.ne[1]);
        }
        uint32_t dst_type = to_q4 ? GGML_HALO_Q4_1 : GGML_HALO_Q8_0;
        size_t dst_rb = ggml_row_bytes(dst_type, K);
        uint8_t* dst = reinterpret_cast<uint8_t*>(gpu_alloc(size_t(N_tot) * dst_rb));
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
                if (to_q4) {
                    k_repack_to_halo_q4<true><<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb,
                        dst + size_t(row_off + r0) * dst_rb, dst_rb, K, nr);
                } else {
                    k_repack_to_halo_q8_0<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_stage), src_rb,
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

    void linear(const WRef& W, const float* X_f32, const block_q8_1_act* X_q8, float* Y_f32, int T) {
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
                k_f32_to_fp16<<<(size_t(T) * W.K + 255) / 256, 256, 0, stream>>>(X_f32, d_x_fp16, size_t(T) * W.K);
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
        if (W.type == GGML_HALO_Q4_1) {
            if (T == 1) {
                k_gemv_halo_q4_4row_t1<1><<<(W.N + 15) / 16, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                return;
            } else if (T == 2) {
                if (W.N >= 2048) {
                    k_gemv_halo_q4_4row_mt<2, 1><<<(W.N + 15) / 16, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
                } else {
                    k_gemv_halo_q4_2row_mt<2, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 2, 1.0f);
                }
                return;
            } else if (T <= 4) {
                k_gemv_halo_q4_2row_mt<4, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, T, 1.0f);
                return;
            } else if (T <= MAX_VERIFY) {
                k_gemv_halo_q4_2row_mt<MAX_VERIFY, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, T, 1.0f);
                return;
            } else {
                // Fused HALO_Q4_1 -> RDNA 3.5 WMMA Tensor Cores for prefill!
                k_f32_to_fp16<<<(size_t(T) * W.K + 255) / 256, 256, 0, stream>>>(X_f32, d_x_fp16, size_t(T) * W.K);
                if (W.N >= 512 && T >= 128) {
                    dim3 grid((W.N + 127) / 128, (T + 127) / 128);
                    k_gemm_halo_q4_wmma_128x128<1><<<grid, 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_fp16, Y_f32, W.N, T, W.K, 1.0f);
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
        k_f32_to_fp16<<<(size_t(T) * W.K + 255) / 256, 256, 0, stream>>>(X_f32, d_x_fp16, size_t(T) * W.K);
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
            L.gdp_qkv   = upload_repack_dense(g, {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.gdp_wg    = upload_repack_dense(g, {p + "attn_gate.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.gdp_wo    = upload_repack_dense(g, {p + "attn_output.weight"}, use_q4_dense, d_stage, stage_bytes);
            L.gdp_alpha = upload_repack_dense(g, {p + "ssm_alpha.weight"}, false, d_stage, stage_bytes); // keep tiny gates lossless Q8
            L.gdp_beta  = upload_repack_dense(g, {p + "ssm_beta.weight"},  false, d_stage, stage_bytes);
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
            L.idx_q_b      = upload_repack_dense(g, {p + "indexer.attn_q_b.weight"}, false, d_stage, stage_bytes);
            L.idx_k        = upload_repack_dense(g, {p + "indexer.attn_k.weight"},   false, d_stage, stage_bytes);
            L.idx_proj     = upload_f32_wref(g, p + "indexer.proj.weight");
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
            L.ffn_gate_inp    = upload_f32_wref(g, p + "ffn_gate_inp.weight");
            L.exp_probs_b     = upload_f32(g, p + "exp_probs_b.bias");
            L.ffn_latent_down = upload_repack_dense(g, {p + "ffn_latent_down.weight"}, false, d_stage, stage_bytes);
            L.ffn_latent_up   = upload_repack_dense(g, {p + "ffn_latent_up.weight"},   false, d_stage, stage_bytes);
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
        d_streams       = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * 3 * sizeof(float)));
        d_cur           = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_shortcut      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_x_q8          = reinterpret_cast<block_q8_1_act*>(gpu_alloc(size_t(max_batch) * (12288 / 32) * sizeof(block_q8_1_act)));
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
        d_idx_scores    = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * max_ctx * sizeof(float)));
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
        // 2. Indexer K projection + LayerNorm (always updated so KV cache stays consistent across long contexts!)
        linear(L.idx_k, x_f32, x_q8, d_idx_k_raw, T);
        nemochonk::k_nc_layernorm<<<T, 256, 0, stream>>>(d_idx_k_raw, L.idx_k_norm, L.idx_k_norm_b, d_idx_k, T, idx_dim, ln_eps);

        // Extract K (at offset 4096) and V (at offset 4352) per token and store into FP16 cache
        // Note: d_mqa_qkv has stride 4608 -> copy K and V for T>1 or handle directly.
        // For simplicity & speed, when T==1 offset is contiguous; for T>1 pack K,V into d_idx_q_ln (temp) or store strided!
        // Let's pass strided pointers? Better: reuse a tiny strided store or pack!
        // Actually d_mqa_qkv is [T, 4608]: K[t] is at t*4608 + 4096, V[t] is at t*4608 + 4352, Q[t] is at t*4608!
        // Pack Q [T, 4096], K [T, 256], V [T, 256] when T > 1, or zero-copy when T == 1!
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
            int kv_stride = std::min(max_ctx, kv_len_hint + T);
            nemochonk::k_nc_idx_score<<<dim3((kv_stride + 3) / 4, T), 128, 0, stream>>>(
                d_idx_q, d_idx_w, L.idx_k_cache, d_idx_scores, kv_stride, d_p0, pos0_imm, T);
            nemochonk::k_nc_idx_select_top2048<<<T, 256, 0, stream>>>(
                d_idx_scores, kv_stride, d_idx_top, idx_top_k, d_p0, pos0_imm, T);
            sparse_list = d_idx_top;
        }

        float* attn_dst = (T == 1) ? d_mqa_out : d_mqa_qkv;
        nemochonk::k_nc_mqa_attn<<<dim3(16, T), 128, 0, stream>>>(
            q_ptr, L.k_cache, L.v_cache, sparse_list, idx_top_k, attn_dst, d_p0, pos0_imm, T);

        if (T <= MAX_VERIFY) {
            nemochonk::k_nc_quantize_q8<<<dim3(((4096 / 32) + 7) / 8, T), 256, 0, stream>>>(attn_dst, d_x_q8, T, 4096);
        }
        linear(L.mqa_wo, attn_dst, d_x_q8, out_f32, T);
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

        // Zero-padding expert bucketing + 64-token task emission on CPU (~25 us)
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
            for (int k = 0; k < c; k += 64) {
                if (n_tasks < MAX_MOE_TASKS) {
                    h_moe_tasks[n_tasks++] = MoETask{e, off + k, std::min(64, c - k), 0};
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

        // 2. Single-launch Fused MXFP4 WMMA UP + ReLU-tanh-16^2!
        nemochonk::k_nc_moe_wmma_mxfp4<true><<<dim3(L.ff_dim / 128, n_tasks), 256, 0, stream>>>(
            L.ffn_up_exps, L.up_row_bytes, L.up_exp_stride,
            d_x_fp16, d_moe_pad_to_pair, d_moe_tasks, n_tasks,
            d_moe_inter_pad_fp16, moe_latent_size, L.ff_dim, n_expert_used, relu_clamp);

        // 3. Single-launch Fused MXFP4 WMMA DOWN!
        nemochonk::k_nc_moe_wmma_mxfp4<false><<<dim3(moe_latent_size / 128, n_tasks), 256, 0, stream>>>(
            L.ffn_down_exps, L.down_row_bytes, L.down_exp_stride,
            d_moe_inter_pad_fp16, nullptr, d_moe_tasks, n_tasks,
            d_moe_down_pad_fp16, L.ff_dim, moe_latent_size, n_expert_used, 0.0f);

        // 4. Weighted unpermute & reduce -> d_moe_lat_out [T, 768] F32
        nemochonk::k_nc_moe_unpermute_reduce_fp16<<<dim3((moe_latent_size + 255) / 256, T), 256, 0, stream>>>(
            d_moe_down_pad_fp16, d_moe_pair_to_pad, d_exp_w, d_moe_lat_out, T, n_expert_used, moe_latent_size);
    }

    void enqueue_moe_block(const Layer& L, const float* x_f32, const float* routed_f32, float* out_f32, int T) {
        // 1. Router logits (F32 weight) + top-10 sigmoid selection
        linear(L.ffn_gate_inp, routed_f32, nullptr, d_router_logits, T);
        nemochonk::k_nc_moe_top10_sigmoid<<<T, 256, 0, stream>>>(
            d_router_logits, L.exp_probs_b, d_exp_ids, d_exp_w,
            T, n_expert, n_expert_used, expert_weights_scale, router_bias_on_logits);

        // 2. Latent down projection [3072 -> 768]
        if (T <= MAX_VERIFY) nemochonk::k_nc_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, T), 256, 0, stream>>>(routed_f32, d_x_q8, T, n_embd);
        linear(L.ffn_latent_down, routed_f32, d_x_q8, d_latent, T);

        // 3. Native MXFP4 top-10 experts:
        //    - Prefill (T > MAX_VERIFY): Grouped MXFP4->FP16 + MALL-tiled rocBLAS WMMA Tensor Cores!
        //    - Decode  (T <= MAX_VERIFY): 8-row/CTA LDS-LUT MXFP4 kernels (HIP-graph safe)!
        if (T > MAX_VERIFY) {
            run_moe_prefill_wmma(L, T);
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

        // 4. Routed norm [768] + latent up [768 -> 3072]
        nemochonk::k_nc_rmsnorm_q8<<<T, 256, 0, stream>>>(
            d_moe_lat_out, L.ffn_routed_norm, d_latent, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, moe_latent_size, rms_eps);
        linear(L.ffn_latent_up, d_latent, d_x_q8, d_lat_up_out, T);

        // 5. Shared expert: up [3072 -> 4096] -> ReLU-tanh-16^2 -> down [4096 -> 3072]
        if (T <= MAX_VERIFY) nemochonk::k_nc_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, T), 256, 0, stream>>>(x_f32, d_x_q8, T, n_embd);
        linear(L.ffn_up_shexp, x_f32, d_x_q8, d_sh_mid, T);
        nemochonk::k_nc_relu_clamp_sqr_q8<<<dim3(((L.ff_dim / 32) + 7) / 8, T), 256, 0, stream>>>(
            d_sh_mid, d_sh_mid, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, L.ff_dim, relu_clamp);
        linear(L.ffn_down_shexp, d_sh_mid, d_x_q8, d_sh_out, T);

        // 6. Sum shared + routed
        size_t tot = size_t(T) * n_embd;
        nemochonk::k_nc_add<<<(tot + 255) / 256, 256, 0, stream>>>(d_sh_out, d_lat_up_out, out_f32, tot);
    }

    void enqueue_trunk_body(int T, int pos0_imm, bool use_d_pos0, bool compute_all_logits, bool compute_last_logit,
                            bool save_snaps, bool run_sparse_idx, int kv_len_hint, bool save_prefill_h = false) {
        const int32_t* d_p0 = use_d_pos0 ? d_pos0 : nullptr;
        nemochonk::k_nc_gather_embd<<<T, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.type, tok_embd.rb,
            d_tok_ids, nullptr, d_streams, T, n_embd);

        for (int il = 0; il < n_layer; ++il) {
            const auto& L = layers[size_t(il)];
            // Read pre-attention shortcut for MoE BEFORE attention writes to streams! (ref_nemochonk.cpp:255)
            if (L.is_moe && L.hc_moe_read) {
                nemochonk::k_nc_hc_read_norm<<<T, 256, 0, stream>>>(
                    d_streams, L.hc_moe_read, L.ffn_pre_exp_norm, d_shortcut, nullptr, T, n_embd, rms_eps);
            }
            nemochonk::k_nc_hc_read_norm<<<T, 256, 0, stream>>>(
                d_streams, L.hc_attn_read, L.attn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, n_embd, rms_eps);

            if (L.is_recr) {
                // Rank-3 Gated Delta Product
                linear(L.gdp_qkv,   d_cur, d_x_q8, d_gdp_qkv,   T);
                linear(L.gdp_wg,    d_cur, d_x_q8, d_gdp_gate,  T);
                linear(L.gdp_alpha, d_cur, d_x_q8, d_gdp_alpha, T);
                linear(L.gdp_beta,  d_cur, d_x_q8, d_gdp_beta,  T);
                nemochonk::k_nc_gdp_conv_silu<<<(16896 + 255) / 256, 256, 0, stream>>>(
                    d_gdp_qkv, L.ssm_conv1d, L.conv_state, save_snaps ? L.conv_snap0 : nullptr, d_gdp_mixed, T, 16896, MAX_SNAPS);
                nemochonk::k_nc_gdp_l2_norm<<<dim3(96, T), 32, 0, stream>>>(d_gdp_mixed, T, 16896);
                nemochonk::k_nc_gdp_recurrent<<<dim3(24, 16), 128, 0, stream>>>(
                    d_gdp_mixed, d_gdp_alpha, d_gdp_beta, L.ssm_a, L.ssm_dt_b, d_gdp_gate,
                    L.gdp_state, save_snaps ? L.gdp_snap0 : nullptr, d_gdp_out, T, MAX_SNAPS);
                nemochonk::k_nc_gdp_head_norm_q8<<<dim3(24, T), 32, 0, stream>>>(
                    d_gdp_out, L.ssm_norm, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, rms_eps);
                linear(L.gdp_wo, d_gdp_out, d_x_q8, d_sub_out, T);
            } else {
                enqueue_mqa_block(L, d_cur, d_x_q8, d_sub_out, T, d_p0, pos0_imm, run_sparse_idx, kv_len_hint);
            }

            nemochonk::k_nc_hc_write<<<dim3((n_embd + 255) / 256, T), 256, 0, stream>>>(
                d_streams, L.hc_attn_mix, L.hc_attn_write, d_sub_out, T, n_embd);

            if (L.has_ffn) {
                nemochonk::k_nc_hc_read_norm<<<T, 256, 0, stream>>>(
                    d_streams, L.hc_ffn_read, L.ffn_norm, d_cur, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, n_embd, rms_eps);
                if (L.is_moe) {
                    enqueue_moe_block(L, d_cur, d_shortcut, d_sub_out, T);
                } else {
                    linear(L.ffn_up, d_cur, d_x_q8, d_ffn_mid, T);
                    nemochonk::k_nc_relu_clamp_sqr_q8<<<dim3(((L.ff_dim / 32) + 7) / 8, T), 256, 0, stream>>>(
                        d_ffn_mid, d_ffn_mid, (T <= MAX_VERIFY) ? d_x_q8 : nullptr, T, L.ff_dim, relu_clamp);
                    linear(L.ffn_down, d_ffn_mid, d_x_q8, d_sub_out, T);
                }
                nemochonk::k_nc_hc_write<<<dim3((n_embd + 255) / 256, T), 256, 0, stream>>>(
                    d_streams, L.hc_ffn_mix, L.hc_ffn_write, d_sub_out, T, n_embd);
            }
        }

        // Final head read + output_norm (also output unnormalized hc_head_read for MTP hnorm!)
        float* raw_h_dst = compute_all_logits ? d_trunk_h : ((save_prefill_h || compute_last_logit) ? d_lat_up_out : nullptr);
        nemochonk::k_nc_hc_read_norm<<<T, 256, 0, stream>>>(
            d_streams, hc_head_read, output_norm, d_cur, (compute_all_logits || compute_last_logit) ? d_x_q8 : nullptr,
            T, n_embd, rms_eps, raw_h_dst);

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
        linear(lm_head, d_cur, d_x_q8, d_logits, 1);
        k_topk32_stage1<<<dim3(32, 1), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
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

        auto build_slot_probs = [&](int slot, float temp, float* out_p, int32_t* out_id) -> int {
            const float* vals = h_topk_val + size_t(slot) * 32;
            const int32_t* idxs = h_topk_idx + size_t(slot) * 32;
            float mx = vals[0];
            float inv_t = (temp > 1e-5f) ? (1.0f / temp) : 1.0f;
            float sum = 0.0f;
            for (int k = 0; k < 32; ++k) {
                out_id[k] = idxs[k];
                out_p[k]  = std::exp((vals[k] - mx) * inv_t);
                sum += out_p[k];
            }
            float inv_s = 1.0f / std::max(sum, 1e-12f);
            for (int k = 0; k < 32; ++k) out_p[k] *= inv_s;
            return 32;
        };

        while (keep_going && st.pred_n < max_new && cur_pos < max_ctx - MAX_VERIFY) {
            if (req.is_cancelled && req.is_cancelled()) { st.cancelled = true; st.finish_reason = "cancelled"; break; }
            int rem = max_new - st.pred_n;
            bool can_spec = !jsc.active() && !req.has_penalties() && !req.logprobs && rem >= 2;
            if (can_spec) {
                auto ts0 = std::chrono::steady_clock::now();
                int32_t batch[MAX_VERIFY];
                batch[0] = cur_tok;
                float q_prob_d[MAX_VERIFY] = {};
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
                    for (int d = 0; d < n_draft; ++d) q_prob_d[d] = 1.0f;
                } else if (mtp.loaded) {
                    // 2. Adaptive multi-step MTP drafting (up to d=5 tokens!)
                    int target_d = draft_ctrl.choose_depth(max_d, false);
                    int32_t prev_dt = cur_tok;
                    float cum_conf = 1.0f;
                    const float step_floor = is_greedy ? 0.25f : 0.34f;
                    const float cum_floor  = is_greedy ? 0.12f : 0.20f;
                    for (int d = 0; d < target_d; ++d) {
                        int32_t dt = run_mtp_step(prev_dt, last_h_slot, (d > 0), saved_mtp + d);
                        float qp[32]; int32_t qi[32];
                        build_slot_probs(0, is_greedy ? 0.7f : req.temperature, qp, qi);
                        float conf = qp[0];
                        if (!is_greedy) {
                            dt = sample_from_slot(0, req, rng, jsc, false, gen_counts);
                            conf = 0.0f;
                            for (int k = 0; k < 32; ++k) if (qi[k] == dt) { conf = qp[k]; break; }
                        }
                        batch[1 + d] = dt;
                        q_prob_d[d]  = is_greedy ? 1.0f : conf;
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
                            build_slot_probs(d, req.temperature, pp, pi);
                            float p_d = 0.0f;
                            for (int k = 0; k < 32; ++k) if (pi[k] == batch[1 + d]) { p_d = pp[k]; break; }
                            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                            if (q_prob_d[d] > 0.0f && u01(rng) <= std::min(1.0f, p_d / q_prob_d[d])) {
                                acc++;
                            } else {
                                bonus = sample_from_slot(d, req, rng, jsc, false, gen_counts);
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
