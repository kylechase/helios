#pragma once
// ============================================================================
// Helios Native HIP Engine for Meta Muse Glimmer 1.5 (30B Dense + DFlash2)
// - 52L Dense GQA (32Q / 2KV, hd=128) with iSWA (3:1 SWA=2048 + Full NoPE)
// - Fused QKV+Gate HALO_Q4_1 GEMV (T<=16) + rocBLAS FP16 WMMA Prefill (T>16)
// - Post-Attn & Post-FFN RMSNorm (eps=1e-8) fused with Residual + Next Norm
// - Native DFlash2 GGUF Block-Diffusion Drafter (B=16, CandidateSelector)
// - HIP Graph Capture for T=1 Decode, Batched Verify, and DFlash2 Draft
// - Built-in Channel Parser (to=self -> reasoning, to=user/tool -> content)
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
#include "dflash.hpp"
#include "tokenizer.hpp"
#include "server.hpp"
#include "sampling_utils.hpp"
#include "json_schema_constraint.hpp"

namespace halo {

#ifndef HELIOS_MG_HIP_CHECK
#define HELIOS_MG_HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "[helios-muse] HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)
#endif

namespace muse {

// Gather T token rows from HALO_Q4_1 token_embd on GPU; optionally apply unweighted RMSNorm (eps).
// Grid: T, Block: 256 (handles up to D=8192 via 32 regs/thread).
__global__ void k_mg_gather_embd(
    const uint8_t* __restrict__ tok_embd_q4, size_t row_bytes,
    const int32_t* __restrict__ d_toks,
    float* __restrict__ out,
    int T, int D, float eps, bool apply_rmsnorm)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    int32_t tok_id = d_toks[t];
    if (tok_id < 0) tok_id = 0;

    const uint8_t* row = tok_embd_q4 + size_t(tok_id) * row_bytes;
    int nb = D >> 5;
    const uint8_t* qs = row;
    const __half2* dm = reinterpret_cast<const __half2*>(row + size_t(nb) * 16);

    float vals[32];
    int k_idx = 0;
    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        int b = c >> 5;
        int j = c & 31;
        uint8_t qb = qs[(b << 4) + (j & 15)];
        int q = (j >= 16) ? (qb >> 4) : (qb & 0xF);
        float2 dmf = __half22float2(dm[b]);
        float v = dmf.x * float(q) + dmf.y;
        vals[k_idx++] = v;
        ss += v * v;
    }

    float inv = 1.0f;
    if (apply_rmsnorm) {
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
        inv = smem[0];
    }

    k_idx = 0;
    float* dst = out + size_t(t) * D;
    for (int c = tid; c < D; c += 256) {
        dst[c] = vals[k_idx++] * inv;
    }
}

// RMSNorm(X, W, eps) -> Y (FP32) AND optionally quantize Y -> block_q8_1_act!
// Grid: T, Block: 256.
__global__ void k_mg_rmsnorm_q8(
    const float* __restrict__ X, const float* __restrict__ W,
    float* __restrict__ Y, block_q8_1_act* __restrict__ Yq,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    const float* xr = X + size_t(t) * D;
    float* yr = Y + size_t(t) * D;

    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = xr[c];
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
    block_q8_1_act* qrow = Yq ? (Yq + size_t(t) * nb) : nullptr;
    // Process in 32-element blocks so each warp quantizes 1 Q8_1 block cleanly
    for (int b = wave; b < nb; b += 8) {
        int c = (b << 5) + lane;
        float v = xr[c] * inv * W[c];
        yr[c] = v;
        if (qrow) store_q8_1_lane(qrow[b], v, lane);
    }
}

// Fused Post-Sublayer RMSNorm (eps=1e-8) + Residual Add + Next Pre-Norm (eps) + Q8_1!
// res[t] += rms_norm(sub_out[t], post_w, post_eps)
// If next_w != nullptr: y_next[t] = rms_norm(res[t], next_w, next_eps) (+ q8_1)
// Grid: T, Block: 256.
__global__ void k_mg_postnorm_res_nextnorm_q8(
    const float* __restrict__ sub_out,
    const float* __restrict__ post_w,
    float* __restrict__ res,
    const float* __restrict__ next_w,
    float* __restrict__ y_next,
    block_q8_1_act* __restrict__ y_next_q8,
    int T, int D, float post_eps, float next_eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    const float* sr = sub_out + size_t(t) * D;
    float* rr = res + size_t(t) * D;

    float ss1 = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = sr[c];
        ss1 += v * v;
    }
    ss1 = warp_sum32(ss1);
    __shared__ float smem[8];
    if (lane == 0) smem[wave] = ss1;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / float(D) + post_eps);
    }
    __syncthreads();
    float inv1 = smem[0];

    float ss2 = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float r = rr[c] + sr[c] * inv1 * post_w[c];
        rr[c] = r;
        ss2 += r * r;
    }
    if (!next_w) return;

    ss2 = warp_sum32(ss2);
    if (lane == 0) smem[wave] = ss2;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f;
        #pragma unroll
        for (int i = 0; i < 8; ++i) tot += smem[i];
        smem[0] = rsqrtf(tot / float(D) + next_eps);
    }
    __syncthreads();
    float inv2 = smem[0];

    int nb = D >> 5;
    float* yr = y_next + size_t(t) * D;
    block_q8_1_act* qrow = y_next_q8 ? (y_next_q8 + size_t(t) * nb) : nullptr;
    for (int b = wave; b < nb; b += 8) {
        int c = (b << 5) + lane;
        float v = rr[c] * inv2 * next_w[c];
        yr[c] = v;
        if (qrow) store_q8_1_lane(qrow[b], v, lane);
    }
}

// Muse Glimmer QK-RMSNorm + Conditional Normal Interleaved RoPE + FP16 KV Cache Store!
// Input qkvg layout per token: [Q (q_dim) | K (kv_dim) | V (kv_dim) | Gate (q_dim)] (stride = 2*q_dim + 2*kv_dim).
// Grid: dim3(n_q_heads + n_kv_heads, T), Block: head_dim / 2 (64 threads for hd=128).
__global__ void k_mg_qkv_norm_rope_store(
    const float* __restrict__ qkvg, int qkvg_stride,
    const float* __restrict__ q_norm_w,
    const float* __restrict__ k_norm_w,
    float* __restrict__ q_out,        // [T, n_q_heads, hd]
    __half* __restrict__ k_cache,     // [kv_cap, n_kv_heads, hd]
    __half* __restrict__ v_cache,     // [kv_cap, n_kv_heads, hd]
    const int32_t* __restrict__ d_pos0, int pos0_imm,
    int T, int n_q_heads, int n_kv_heads, int hd, int kv_cap,
    bool is_swa, bool use_rope, float eps, double rope_base)
{
    int bh = blockIdx.x;
    int t  = blockIdx.y;
    int i  = threadIdx.x; // 0 .. hd/2 - 1
    int half_d = hd >> 1;
    if (t >= T || i >= half_d) return;

    int q_dim = n_q_heads * hd;
    int kv_dim = n_kv_heads * hd;
    int pos = (d_pos0 ? d_pos0[0] : pos0_imm) + t;
    const float* base_row = qkvg + size_t(t) * qkvg_stride;

    bool is_q = (bh < n_q_heads);
    int h = is_q ? bh : (bh - n_q_heads);
    const float* src = is_q ? (base_row + h * hd) : (base_row + q_dim + h * hd);
    const float* nw  = is_q ? q_norm_w : k_norm_w;

    // Normal (interleaved) RoPE pairs: (2*i, 2*i + 1)
    int i0 = i * 2;
    int i1 = i0 + 1;
    float x0 = src[i0];
    float x1 = src[i1];

    float ss = x0 * x0 + x1 * x1;
    ss = warp_sum32(ss);
    __shared__ float smem[4];
    int wave = i >> 5, lane = i & 31;
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    int n_waves = (half_d + 31) >> 5;
    float tot = 0.0f;
    for (int w = 0; w < n_waves; ++w) tot += smem[w];
    float inv = rsqrtf(tot / float(hd) + eps);

    x0 = x0 * inv * nw[i0];
    x1 = x1 * inv * nw[i1];

    if (use_rope) {
        double inv_freq = pow(rope_base, -2.0 * double(i) / double(hd));
        double ang = double(pos) * inv_freq;
        float c = float(cos(ang));
        float s = float(sin(ang));
        float r0 = x0 * c - x1 * s;
        float r1 = x0 * s + x1 * c;
        x0 = r0;
        x1 = r1;
    }

    if (is_q) {
        float* dst = q_out + (size_t(t) * n_q_heads + h) * hd;
        dst[i0] = x0;
        dst[i1] = x1;
    } else {
        int slot = is_swa ? (pos % kv_cap) : pos;
        size_t off = (size_t(slot) * n_kv_heads + h) * hd;
        k_cache[off + i0] = __float2half(x0);
        k_cache[off + i1] = __float2half(x1);
        const float* vsrc = base_row + q_dim + kv_dim + h * hd;
        v_cache[off + i0] = __float2half(vsrc[i0]);
        v_cache[off + i1] = __float2half(vsrc[i1]);
    }
}

// Muse Glimmer GQA SDPA (32Q / 2KV, hd=128) + Sigmoid Gate from qkvg buffer!
// 4 waves x 32 lanes (128 threads) per (qh, t): each lane owns 4 contiguous dims.
// Supports both SWA (ring buffer of kv_cap, window=swa_window) and Full Attention!
// Grid: dim3(n_q_heads, T), Block: 128.
__global__ void k_mg_gqa_attn_gate(
    const float* __restrict__ q_buf,      // [T, n_q_heads, 128]
    const float* __restrict__ qkvg,       // [T, qkvg_stride] (gate at offset q_dim + 2*kv_dim)
    int qkvg_stride,
    const __half* __restrict__ k_cache,   // [kv_cap, n_kv_heads, 128]
    const __half* __restrict__ v_cache,   // [kv_cap, n_kv_heads, 128]
    float* __restrict__ out_buf,          // [T, n_q_heads, 128]
    const int32_t* __restrict__ d_pos0, int pos0_imm,
    int T, int n_q_heads, int n_kv_heads, int kv_cap, int swa_window, bool is_swa)
{
    int qh = blockIdx.x;
    int t  = blockIdx.y;
    if (qh >= n_q_heads || t >= T) return;

    int pos0 = d_pos0 ? d_pos0[0] : pos0_imm;
    int q_pos = pos0 + t;
    int k_start = is_swa ? max(0, q_pos - swa_window + 1) : 0;
    int total_k = q_pos - k_start + 1;

    int kvh = qh / (n_q_heads / n_kv_heads);
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int d0 = lane * 4;
    const float scale = 0.08838834764831845f; // 1 / sqrt(128)

    const float* qr = q_buf + (size_t(t) * n_q_heads + qh) * 128 + d0;
    float q0 = qr[0], q1 = qr[1], q2 = qr[2], q3 = qr[3];

    float m_w = -1e30f;
    float l_w = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int idx = wave; idx < total_k; idx += 4) {
        int kpos = k_start + idx;
        int slot = is_swa ? (kpos % kv_cap) : kpos;
        size_t off = (size_t(slot) * n_kv_heads + kvh) * 128 + d0;
        uint2 kv = *reinterpret_cast<const uint2*>(k_cache + off);
        uint2 vv = *reinterpret_cast<const uint2*>(v_cache + off);
        __half2 kh0, kh1, vh0, vh1;
        memcpy(&kh0, &kv.x, 4); memcpy(&kh1, &kv.y, 4);
        memcpy(&vh0, &vv.x, 4); memcpy(&vh1, &vv.y, 4);
        float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);
        float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);

        float dot = q0 * kf0.x + q1 * kf0.y + q2 * kf1.x + q3 * kf1.y;
        dot = __shfl(warp_sum32(dot), 0, 32) * scale;

        float m_new = fmaxf(m_w, dot);
        float alpha = (l_w > 0.0f) ? expf(m_w - m_new) : 0.0f;
        float beta  = expf(dot - m_new);
        o0 = o0 * alpha + beta * vf0.x;
        o1 = o1 * alpha + beta * vf0.y;
        o2 = o2 * alpha + beta * vf1.x;
        o3 = o3 * alpha + beta * vf1.y;
        l_w = l_w * alpha + beta;
        m_w = m_new;
    }

    __shared__ float sm_m[4], sm_l[4];
    __shared__ float sm_o[4][128];
    if (lane == 0) { sm_m[wave] = m_w; sm_l[wave] = l_w; }
    sm_o[wave][d0 + 0] = o0;
    sm_o[wave][d0 + 1] = o1;
    sm_o[wave][d0 + 2] = o2;
    sm_o[wave][d0 + 3] = o3;
    __syncthreads();

    if (wave == 0) {
        float mg = fmaxf(fmaxf(sm_m[0], sm_m[1]), fmaxf(sm_m[2], sm_m[3]));
        float w0 = (sm_l[0] > 0.0f) ? expf(sm_m[0] - mg) : 0.0f;
        float w1 = (sm_l[1] > 0.0f) ? expf(sm_m[1] - mg) : 0.0f;
        float w2 = (sm_l[2] > 0.0f) ? expf(sm_m[2] - mg) : 0.0f;
        float w3 = (sm_l[3] > 0.0f) ? expf(sm_m[3] - mg) : 0.0f;
        float lg = w0 * sm_l[0] + w1 * sm_l[1] + w2 * sm_l[2] + w3 * sm_l[3];
        float inv_l = (lg > 0.0f) ? (1.0f / lg) : 0.0f;

        int gate_off = n_q_heads * 128 + 2 * n_kv_heads * 128 + qh * 128 + d0;
        const float* gr = qkvg + size_t(t) * qkvg_stride + gate_off;
        float* dst = out_buf + (size_t(t) * n_q_heads + qh) * 128 + d0;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float v = (w0 * sm_o[0][d0 + k] + w1 * sm_o[1][d0 + k] +
                       w2 * sm_o[2][d0 + k] + w3 * sm_o[3][d0 + k]) * inv_l;
            float g = 1.0f / (1.0f + expf(-gr[k]));
            dst[k] = v * g;
        }
    }
}

// Fused SwiGLU (silu(gate) * up) + Q8_1 quantization!
// gate and up are stored as [T, FF] each (or interleaved [T, 2*FF] if fused).
// Grid: dim3(FF / 256, T), Block: 256 (8 waves x 32 lanes = 8 Q8_1 blocks per CTA).
__global__ void k_mg_swiglu_q8(
    const float* __restrict__ gate_up, int gu_stride, // gate at [0..FF), up at [FF..2*FF)
    float* __restrict__ mid_f32,
    block_q8_1_act* __restrict__ mid_q8,
    int T, int FF)
{
    int t = blockIdx.y;
    int blk_idx = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int nb = FF >> 5;
    if (t >= T || blk_idx >= nb) return;
    int col = (blk_idx << 5) + lane;
    const float* row = gate_up + size_t(t) * gu_stride;
    float g = row[col];
    float u = row[FF + col];
    float v = (g / (1.0f + expf(-g))) * u;
    mid_f32[size_t(t) * FF + col] = v;
    if (mid_q8) store_q8_1_lane(mid_q8[size_t(t) * nb + blk_idx], v, lane);
}

// Final logit scaling + tanh softcap: y = softcap * tanh((x * scale) / softcap)
__global__ void k_mg_logit_scale_softcap(float* __restrict__ logits, size_t n, float scale, float softcap) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    float v = logits[i] * scale;
    if (softcap > 0.0f) {
        v = softcap * tanhf(v / softcap);
    }
    logits[i] = v;
}

// Quantize arbitrary [T, K] FP32 matrix into [T, K/32] Q8_1 blocks (for T=1 GEMV).
// Grid: dim3((K/32 + 7)/8, T), Block: 256.
__global__ void k_mg_quantize_q8(const float* __restrict__ X, block_q8_1_act* __restrict__ Xq, int T, int K) {
    int t = blockIdx.y;
    int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int nb = K >> 5;
    if (t >= T || b >= nb) return;
    float v = X[size_t(t) * K + (b << 5) + lane];
    store_q8_1_lane(Xq[size_t(t) * nb + b], v, lane);
}

// ============================================================================
// HALO_Q4_1_128 (GS=128) & HALO_Q4_1_64 (GS=64) Repack, Quantize & W4A8 WMMA
// ============================================================================

// Repack FP16 [N, K] -> HALO_Q4_1_128: [nb32*16 uint8_t nibbles | nb128*__half2(d, m)]
__global__ void k_mg_repack_fp16_to_q4_1_128(
    const __half* __restrict__ src_fp16,
    uint8_t* __restrict__ dst, size_t dst_rb,
    int K, int N)
{
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wave;
    if (row >= N) return;
    int nb32  = K >> 5;
    int nb128 = K >> 7;
    const __half* xr = src_fp16 + size_t(row) * K;
    uint8_t* dqs = dst + size_t(row) * dst_rb;
    __half2* ddm = reinterpret_cast<__half2*>(dqs + size_t(nb32) * 16);

    for (int g = 0; g < nb128; ++g) {
        int base_k = g << 7;
        float v0 = __half2float(xr[base_k +  0 + lane]);
        float v1 = __half2float(xr[base_k + 32 + lane]);
        float v2 = __half2float(xr[base_k + 64 + lane]);
        float v3 = __half2float(xr[base_k + 96 + lane]);
        float mn = fminf(fminf(v0, v1), fminf(v2, v3));
        float mx = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        mn = __shfl(warp_min32(mn), 0, 32);
        mx = __shfl(warp_max32(mx), 0, 32);
        float rng = mx - mn;
        float d   = rng * (1.0f / 15.0f);
        float inv = (rng > 0.0f) ? (15.0f / rng) : 0.0f;
        float vs[4] = {v0, v1, v2, v3};
        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            int q    = max(0, min(15, __float2int_rn((vs[sub] - mn) * inv)));
            int q_hi = __shfl_down(q, 16, 32);
            if (lane < 16) {
                dqs[((g * 4 + sub) << 4) + lane] = uint8_t((q & 0xF) | ((q_hi & 0xF) << 4));
            }
        }
        if (lane == 0) ddm[g] = __floats2half2_rn(d, mn);
    }
}

// Repack FP16 [N, K] -> HALO_Q4_1_64: [nb32*16 uint8_t nibbles | nb64*__half2(d, m)]
__global__ void k_mg_repack_fp16_to_q4_1_64(
    const __half* __restrict__ src_fp16,
    uint8_t* __restrict__ dst, size_t dst_rb,
    int K, int N)
{
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wave;
    if (row >= N) return;
    int nb32 = K >> 5;
    int nb64 = K >> 6;
    const __half* xr = src_fp16 + size_t(row) * K;
    uint8_t* dqs = dst + size_t(row) * dst_rb;
    __half2* ddm = reinterpret_cast<__half2*>(dqs + size_t(nb32) * 16);

    for (int g = 0; g < nb64; ++g) {
        int base_k = g << 6;
        float v0 = __half2float(xr[base_k +  0 + lane]);
        float v1 = __half2float(xr[base_k + 32 + lane]);
        float mn = fminf(v0, v1);
        float mx = fmaxf(v0, v1);
        mn = __shfl(warp_min32(mn), 0, 32);
        mx = __shfl(warp_max32(mx), 0, 32);
        float rng = mx - mn;
        float d   = rng * (1.0f / 15.0f);
        float inv = (rng > 0.0f) ? (15.0f / rng) : 0.0f;
        float vs[2] = {v0, v1};
        #pragma unroll
        for (int sub = 0; sub < 2; ++sub) {
            int q    = max(0, min(15, __float2int_rn((vs[sub] - mn) * inv)));
            int q_hi = __shfl_down(q, 16, 32);
            if (lane < 16) {
                dqs[((g * 2 + sub) << 4) + lane] = uint8_t((q & 0xF) | ((q_hi & 0xF) << 4));
            }
        }
        if (lane == 0) ddm[g] = __floats2half2_rn(d, mn);
    }
}

// Direct F32 -> tile128 Q8 quantizer (2,176 B/tile: 16 toks x 128 int8 + 16 dx + 16 sx)
// Grid: dim3(K / 128, (T + 15) / 16), Block: 128 (16 tokens x 8 threads/token).
__global__ void k_mg_quantize_f32_to_q8_tile128(
    const float* __restrict__ X,
    uint8_t* __restrict__ out,
    int T, int K)
{
    int tid = threadIdx.x;
    int tt  = blockIdx.y;
    int kb  = blockIdx.x;
    int nb  = K >> 7;
    if (kb >= nb) return;

    int tl = tid >> 3; // 0..15
    int q  = tid & 7;  // 0..7
    uint8_t* tp = out + (size_t(tt) * size_t(nb) + size_t(kb)) * 2176;

    int tok = tt * 16 + tl;
    float f[16];
    float mx = 0.0f, sx = 0.0f;
    if (tok < T) {
        const float4* src = reinterpret_cast<const float4*>(X + size_t(tok) * K + kb * 128 + q * 16);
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

    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 4)); sx += wmma_xor_lane_f(sx, 4);

    float dx    = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + 2048)[tl] = dx;
        reinterpret_cast<float*>(tp + 2112)[tl] = sx;
    }
}

// Direct F32 -> tile64 Q8 quantizer (1,152 B/tile: 16 toks x 64 int8 + 16 dx + 16 sx)
// Grid: dim3(K / 64, (T + 15) / 16), Block: 64 (16 tokens x 4 threads/token).
__global__ void k_mg_quantize_f32_to_q8_tile64(
    const float* __restrict__ X,
    uint8_t* __restrict__ out,
    int T, int K)
{
    int tid = threadIdx.x;
    int tt  = blockIdx.y;
    int kb  = blockIdx.x;
    int nb  = K >> 6;
    if (kb >= nb) return;

    int tl = tid >> 2; // 0..15
    int q  = tid & 3;  // 0..3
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

    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);

    float dx    = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + 1024)[tl] = dx;
        reinterpret_cast<float*>(tp + 1088)[tl] = sx;
    }
}

// Ultra-fast 64x16 W4A8 INT8-WMMA Verify & Draft GEMM for T = 2..16!
// QMODE == 4: HALO_Q4_1_128 (tile128, 2 sub-stages x 8 WMMAs/chunk);
// QMODE == 2: HALO_Q4_1_64  (tile64,  4 sub-stages x 4 WMMAs/chunk).
// 100% 128-byte coalesced DRAM loads (8 lanes x uint4 = 1 full cache line per row!),
// per-wave LDS transpose (padded stride 9 -> 0 bank conflicts, 10 KB LDS -> 4+ CTAs/CU),
// register software pipelining, and ZERO __syncthreads() inside the K-loop!
// Grid: dim3((N + 63) / 64, 1), Block: 128 (4 independent waves x 16 N-rows x 16 M-tokens).
template<int QMODE>
__global__ void __launch_bounds__(128, 4) k_mg_gemm_q4_w4a8_64x16(
    const uint8_t* __restrict__ W, size_t w_rb,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    int N, int T, int K, float scale)
{
    int bn       = blockIdx.x << 6;
    int tid      = threadIdx.x;
    int wave     = tid >> 5;
    int lane     = tid & 31;
    int sub_lane = lane & 15;
    int half_id  = lane >> 4;
    int g_row    = lane >> 3; // 0..3 (4 rows per uint4 load)
    int g_col    = lane & 7;  // 0..7 (8 x 16B = 128B contiguous cache line per row!)

    int nb32 = K >> 5;
    int n_stages = (QMODE == 4) ? (K >> 7) : (K >> 6);
    constexpr int SUB_STAGES    = (QMODE == 4) ? 2    : 4;
    constexpr int N_U4          = (QMODE == 4) ? 4    : 2;
    constexpr size_t TILE_BYTES = (QMODE == 4) ? 2176 : 1152;
    constexpr size_t DX_OFF     = (QMODE == 4) ? 2048 : 1024;
    constexpr size_t SX_OFF     = (QMODE == 4) ? 2112 : 1088;
    int n_chunks = (n_stages + SUB_STAGES - 1) / SUB_STAGES;
    size_t sc_off = size_t(nb32) * 16;

    int r0 = bn + (wave << 4);
    const uint8_t* w_q_ptr[4];
    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        int gr = r0 + rb * 4 + g_row;
        if (gr >= N) gr = N - 1;
        w_q_ptr[rb] = W + size_t(gr) * w_rb + size_t(g_col) * 16;
    }

    int r_abs = r0 + sub_lane;
    bool r_live = (r_abs < N);
    int r_clamped = r_live ? r_abs : (N - 1);
    int sc_idx = ((sub_lane & 1) << 3) | (sub_lane >> 1);
    const __half2* w_s_ptr = reinterpret_cast<const __half2*>(W + size_t(r_clamped) * w_rb + sc_off);

    __shared__ __attribute__((aligned(16))) union {
        struct {
            uint4     s_a[4][16][9];   // 9,216 B (padded stride 9 -> 0 bank conflicts!)
            int32x4_t s_b[16][16];     // 4,096 B (256 K-elements of X_q8 shared by all 4 waves -> 4x less L1/L2 traffic!)
            __half2   s_dm[4][4][16];  // 1,024 B
            float     s_dx[4][16];     //   256 B
            float     s_sx[4][16];     //   256 B (total 14,848 B -> 4 CTAs/CU!)
        } st;
        float s_out[4][256];           // 4,096 B (epilogue transpose)
    } sh;

    uint4     r_q[4];
    __half2   r_dm[SUB_STAGES];
    int32x4_t r_b0, r_b1;
    float     r_dx = 0.0f, r_sx = 0.0f;

    auto fetch_chunk = [&](int ch) {
        int ks0 = ch * SUB_STAGES;
        size_t q_off = size_t(ch) * 128;
        if (ks0 + SUB_STAGES <= n_stages) {
            #pragma unroll
            for (int rb = 0; rb < 4; ++rb) {
                r_q[rb] = *reinterpret_cast<const uint4*>(w_q_ptr[rb] + q_off);
            }
            if (half_id == 0) {
                #pragma unroll
                for (int st = 0; st < SUB_STAGES; ++st) {
                    r_dm[st] = r_live ? w_s_ptr[ks0 + st] : __floats2half2_rn(0.0f, 0.0f);
                }
            }
            if constexpr (QMODE == 4) {
                const uint8_t* tp0 = X_q8 + size_t(ks0 + 0) * TILE_BYTES;
                const uint8_t* tp1 = X_q8 + size_t(ks0 + 1) * TILE_BYTES;
                r_b0 = reinterpret_cast<const int32x4_t*>(tp0)[tid];
                r_b1 = reinterpret_cast<const int32x4_t*>(tp1)[tid];
                if (tid < 32) {
                    const uint8_t* tps = (tid < 16) ? tp0 : tp1;
                    r_dx = reinterpret_cast<const float*>(tps + DX_OFF)[tid & 15];
                    r_sx = reinterpret_cast<const float*>(tps + SX_OFF)[tid & 15];
                }
            } else {
                int st_a = tid >> 6;
                int idx  = tid & 63;
                const uint8_t* tp0 = X_q8 + size_t(ks0 + st_a) * TILE_BYTES;
                const uint8_t* tp1 = X_q8 + size_t(ks0 + 2 + st_a) * TILE_BYTES;
                r_b0 = reinterpret_cast<const int32x4_t*>(tp0)[idx];
                r_b1 = reinterpret_cast<const int32x4_t*>(tp1)[idx];
                if (tid < 64) {
                    const uint8_t* tps = X_q8 + size_t(ks0 + (tid >> 4)) * TILE_BYTES;
                    r_dx = reinterpret_cast<const float*>(tps + DX_OFF)[tid & 15];
                    r_sx = reinterpret_cast<const float*>(tps + SX_OFF)[tid & 15];
                }
            }
        } else {
            int valid_u4 = (n_stages - ks0) * N_U4;
            #pragma unroll
            for (int rb = 0; rb < 4; ++rb) {
                r_q[rb] = (g_col < valid_u4)
                    ? *reinterpret_cast<const uint4*>(w_q_ptr[rb] + q_off)
                    : uint4{0, 0, 0, 0};
            }
            if (half_id == 0) {
                #pragma unroll
                for (int st = 0; st < SUB_STAGES; ++st) {
                    r_dm[st] = (r_live && ks0 + st < n_stages)
                        ? w_s_ptr[ks0 + st] : __floats2half2_rn(0.0f, 0.0f);
                }
            }
            if constexpr (QMODE == 4) {
                const uint8_t* tp0 = X_q8 + size_t(ks0) * TILE_BYTES;
                r_b0 = reinterpret_cast<const int32x4_t*>(tp0)[tid];
                r_b1 = {0, 0, 0, 0};
                if (tid < 16) {
                    r_dx = reinterpret_cast<const float*>(tp0 + DX_OFF)[tid];
                    r_sx = reinterpret_cast<const float*>(tp0 + SX_OFF)[tid];
                } else { r_dx = 0.0f; r_sx = 0.0f; }
            } else {
                int st_a = tid >> 6;
                int idx  = tid & 63;
                r_b0 = (ks0 + st_a < n_stages) ? reinterpret_cast<const int32x4_t*>(X_q8 + size_t(ks0 + st_a) * TILE_BYTES)[idx] : int32x4_t{0, 0, 0, 0};
                r_b1 = (ks0 + 2 + st_a < n_stages) ? reinterpret_cast<const int32x4_t*>(X_q8 + size_t(ks0 + 2 + st_a) * TILE_BYTES)[idx] : int32x4_t{0, 0, 0, 0};
                if (tid < 64 && ks0 + (tid >> 4) < n_stages) {
                    const uint8_t* tps = X_q8 + size_t(ks0 + (tid >> 4)) * TILE_BYTES;
                    r_dx = reinterpret_cast<const float*>(tps + DX_OFF)[tid & 15];
                    r_sx = reinterpret_cast<const float*>(tps + SX_OFF)[tid & 15];
                } else { r_dx = 0.0f; r_sx = 0.0f; }
            }
        }
    };

    auto commit_chunk = [&]() {
        #pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            sh.st.s_a[wave][rb * 4 + g_row][g_col] = r_q[rb];
        }
        if (half_id == 0) {
            #pragma unroll
            for (int st = 0; st < SUB_STAGES; ++st) {
                sh.st.s_dm[wave][st][sc_idx] = r_dm[st];
            }
        }
        if constexpr (QMODE == 4) {
            sh.st.s_b[0 + (tid >> 4)][tid & 15] = r_b0;
            sh.st.s_b[8 + (tid >> 4)][tid & 15] = r_b1;
            if (tid < 32) {
                sh.st.s_dx[tid >> 4][tid & 15] = r_dx;
                sh.st.s_sx[tid >> 4][tid & 15] = r_sx;
            }
        } else {
            int st_a = tid >> 6;
            int idx  = tid & 63;
            sh.st.s_b[st_a * 4 + (idx >> 4)][idx & 15]       = r_b0;
            sh.st.s_b[(2 + st_a) * 4 + (idx >> 4)][idx & 15] = r_b1;
            if (tid < 64) {
                sh.st.s_dx[tid >> 4][tid & 15] = r_dx;
                sh.st.s_sx[tid >> 4][tid & 15] = r_sx;
            }
        }
        __syncthreads();
    };

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    if (n_chunks > 0) fetch_chunk(0);
    for (int ch = 0; ch < n_chunks; ++ch) {
        commit_chunk();
        if (ch + 1 < n_chunks) fetch_chunk(ch + 1);
        __builtin_amdgcn_sched_barrier(0);

        int ks0 = ch * SUB_STAGES;
        #pragma unroll
        for (int st = 0; st < SUB_STAGES; ++st) {
            int ks = ks0 + st;
            if (ks >= n_stages) break;
            int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
            #pragma unroll
            for (int k = 0; k < N_U4; ++k) {
                uint4 qk = sh.st.s_a[wave][sub_lane][st * N_U4 + k];
                int32x4_t a0 = { int(qk.x & 0x0F0F0F0Fu), int(qk.y & 0x0F0F0F0Fu),
                                 int(qk.z & 0x0F0F0F0Fu), int(qk.w & 0x0F0F0F0Fu) };
                int32x4_t a1 = { int((qk.x >> 4) & 0x0F0F0F0Fu), int((qk.y >> 4) & 0x0F0F0F0Fu),
                                 int((qk.z >> 4) & 0x0F0F0F0Fu), int((qk.w >> 4) & 0x0F0F0F0Fu) };
                int b_idx = (st * N_U4 + k) * 2;
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a0, true, sh.st.s_b[b_idx + 0][sub_lane], c, false);
                c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a1, true, sh.st.s_b[b_idx + 1][sub_lane], c, false);
            }
            uint4 dm_lo = *reinterpret_cast<const uint4*>(&sh.st.s_dm[wave][st][half_id * 8]);
            uint4 dm_hi = *reinterpret_cast<const uint4*>(&sh.st.s_dm[wave][st][half_id * 8 + 4]);
            __half2 dm_h[8];
            memcpy(&dm_h[0], &dm_lo, 16);
            memcpy(&dm_h[4], &dm_hi, 16);
            float dx = sh.st.s_dx[st][sub_lane];
            float sx = sh.st.s_sx[st][sub_lane];
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                float2 p = __half22float2(dm_h[l]);
                acc[l] = fmaf(p.x * dx, float(c[l]), fmaf(p.y, sx, acc[l]));
            }
        }
        __syncthreads();
    }

    float* ts_buf = sh.s_out[wave];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        ts_buf[sub_lane * 16 + 2 * l + half_id] = acc[l] * scale;
    }
    __builtin_amdgcn_wave_barrier();

    int tok_l = lane >> 2;
    int q_r   = (lane & 3) * 4;
    if (r0 + 16 <= N) {
        if (tok_l < T) {
            *reinterpret_cast<float4*>(Y_f32 + size_t(tok_l) * N + r0 + q_r) =
                *reinterpret_cast<const float4*>(ts_buf + tok_l * 16 + q_r);
        }
        if (tok_l + 8 < T) {
            *reinterpret_cast<float4*>(Y_f32 + size_t(tok_l + 8) * N + r0 + q_r) =
                *reinterpret_cast<const float4*>(ts_buf + (tok_l + 8) * 16 + q_r);
        }
    } else {
        for (int tr = tok_l; tr < T; tr += 8) {
            for (int c = 0; c < 4; ++c) {
                if (r0 + q_r + c < N) Y_f32[size_t(tr) * N + r0 + q_r + c] = ts_buf[tr * 16 + q_r + c];
            }
        }
    }
}

// 128x128 W4A8 INT8-WMMA Prefill GEMM for HALO_Q4_1_128 (T > 16, 8 back-to-back WMMAs/scale!)
// Grid: dim3((N + 127) / 128, (T + 127) / 128), Block: 256.
__global__ void __launch_bounds__(256, 1) k_mg_gemm_q4_128_w4a8_128x128(
    const uint8_t* __restrict__ W, size_t w_rb,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    int N, int T, int K, float scale)
{
    int n_tiles = (N + 127) >> 7;
    int t_tiles = (T + 127) >> 7;
    int bid = blockIdx.x + blockIdx.y * n_tiles;
    int sw = 8;
    int panel_blocks = sw * n_tiles;
    int panel = bid / panel_blocks;
    int rem = bid % panel_blocks;
    int first_t = panel * sw;
    int cur_sw = min(sw, t_tiles - first_t);
    int bn = (rem / cur_sw) << 7;
    int bt = (first_t + (rem % cur_sw)) << 7;

    int tid      = threadIdx.x;
    int wave_id  = tid >> 5;
    int lane_id  = tid & 31;
    int sub_lane = lane_id & 15;
    int half_id  = lane_id >> 4;
    int wave_row = wave_id >> 1;
    int wave_tok = wave_id & 1;

    int nb32  = K >> 5;
    int nb128 = K >> 7;
    size_t sc_off = size_t(nb32) * 16;

    __shared__ __attribute__((aligned(16))) union {
        struct {
            uint4     s_a[8][4][16];
            int32x4_t s_b[8][8][16];
            __half2   s_dm[8][16];
            float     s_dx[8][16];
            float     s_sx[8][16];
        } st;
        float s_out[8][256];
    } sh;

    int w_rr     = tid >> 1;
    int w_h      = tid & 1;
    int w_rs     = w_rr >> 4;
    int w_rl     = w_rr & 15;
    int w_sc_idx = ((w_rl & 1) << 3) | (w_rl >> 1);
    int r_abs     = bn + w_rr;
    int r_clamped = (r_abs < N) ? r_abs : (N - 1);
    bool r_live_b = (r_abs < N);
    const uint8_t* w_q_base = W + size_t(r_clamped) * w_rb + size_t(w_h) * 32;
    const uint8_t* w_s_base = W + size_t(r_clamped) * w_rb + sc_off;

    int b_tile     = wave_id;
    int n_tt       = (T + 15) >> 4;
    int tt_abs     = (bt >> 4) + b_tile;
    int tt_clamped = (tt_abs < n_tt) ? tt_abs : (n_tt - 1);
    float b_live   = (tt_abs < n_tt) ? 1.0f : 0.0f;
    const uint8_t* b_base = X_q8 + size_t(tt_clamped) * size_t(nb128) * 2176;

    uint4     r_q0, r_q1;
    __half2   r_dm = __floats2half2_rn(0.0f, 0.0f);
    int32x4_t r_b0, r_b1, r_b2, r_b3;
    float     r_dx = 0.0f, r_sx = 0.0f;

    auto fetch_stage = [&](int ks) {
        const uint8_t* wp = w_q_base + size_t(ks) * 64;
        r_q0 = *reinterpret_cast<const uint4*>(wp + 0);
        r_q1 = *reinterpret_cast<const uint4*>(wp + 16);
        if (w_h == 0) r_dm = reinterpret_cast<const __half2*>(w_s_base)[ks];
        const uint8_t* tp = b_base + size_t(ks) * 2176;
        r_b0 = reinterpret_cast<const int32x4_t*>(tp)[lane_id];
        r_b1 = reinterpret_cast<const int32x4_t*>(tp)[lane_id + 32];
        r_b2 = reinterpret_cast<const int32x4_t*>(tp)[lane_id + 64];
        r_b3 = reinterpret_cast<const int32x4_t*>(tp)[lane_id + 96];
        if (half_id == 0) {
            r_dx = reinterpret_cast<const float*>(tp + 2048)[sub_lane] * b_live;
            r_sx = reinterpret_cast<const float*>(tp + 2112)[sub_lane] * b_live;
        }
    };

    auto commit_stage = [&]() {
        sh.st.s_a[w_rs][w_h * 2 + 0][w_rl] = r_q0;
        sh.st.s_a[w_rs][w_h * 2 + 1][w_rl] = r_q1;
        if (w_h == 0) sh.st.s_dm[w_rs][w_sc_idx] = r_live_b ? r_dm : __floats2half2_rn(0.0f, 0.0f);
        sh.st.s_b[b_tile][0 + half_id][sub_lane] = r_b0;
        sh.st.s_b[b_tile][2 + half_id][sub_lane] = r_b1;
        sh.st.s_b[b_tile][4 + half_id][sub_lane] = r_b2;
        sh.st.s_b[b_tile][6 + half_id][sub_lane] = r_b3;
        if (half_id == 0) {
            sh.st.s_dx[b_tile][sub_lane] = r_dx;
            sh.st.s_sx[b_tile][sub_lane] = r_sx;
        }
    };

    float acc[2][4][8];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[i][j][l] = 0.0f;

    fetch_stage(0);
    for (int ks = 0; ks < nb128; ++ks) {
        commit_stage();
        __syncthreads();
        if (ks + 1 < nb128) fetch_stage(ks + 1);
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int rs = wave_row * 2 + i;
            int32x4_t a0[4], a1[4];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                uint4 qk = sh.st.s_a[rs][k][sub_lane];
                a0[k] = { int(qk.x & 0x0F0F0F0Fu), int(qk.y & 0x0F0F0F0Fu), int(qk.z & 0x0F0F0F0Fu), int(qk.w & 0x0F0F0F0Fu) };
                a1[k] = { int((qk.x >> 4) & 0x0F0F0F0Fu), int((qk.y >> 4) & 0x0F0F0F0Fu), int((qk.z >> 4) & 0x0F0F0F0Fu), int((qk.w >> 4) & 0x0F0F0F0Fu) };
            }
            uint4 dm_lo = *reinterpret_cast<const uint4*>(&sh.st.s_dm[rs][half_id * 8]);
            uint4 dm_hi = *reinterpret_cast<const uint4*>(&sh.st.s_dm[rs][half_id * 8 + 4]);
            __half2 dm_h[8];
            memcpy(&dm_h[0], &dm_lo, 16);
            memcpy(&dm_h[4], &dm_hi, 16);
            float dw[8], mw[8];
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                float2 p = __half22float2(dm_h[l]);
                dw[l] = p.x; mw[l] = p.y;
            }

            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int ts = wave_tok * 4 + j;
                int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a0[k], true, sh.st.s_b[ts][k * 2 + 0][sub_lane], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a1[k], true, sh.st.s_b[ts][k * 2 + 1][sub_lane], c, false);
                }
                float dx = sh.st.s_dx[ts][sub_lane];
                float sx = sh.st.s_sx[ts][sub_lane];
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    acc[i][j][l] = fmaf(dw[l] * dx, float(c[l]), fmaf(mw[l], sx, acc[i][j][l]));
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    float* ts_buf = sh.s_out[wave_id];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int r0 = bn + (wave_row * 2 + i) * 16;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int t0 = bt + (wave_tok * 4 + j) * 16;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                ts_buf[sub_lane * 16 + 2 * l + half_id] = acc[i][j][l] * scale;
            }
            __builtin_amdgcn_wave_barrier();
            if (t0 + 16 <= T && r0 + 16 <= N) {
                int tok_l = lane_id >> 2;
                int q_r   = (lane_id & 3) * 4;
                *reinterpret_cast<float4*>(Y_f32 + size_t(t0 + tok_l) * N + r0 + q_r) =
                    *reinterpret_cast<const float4*>(ts_buf + tok_l * 16 + q_r);
                *reinterpret_cast<float4*>(Y_f32 + size_t(t0 + tok_l + 8) * N + r0 + q_r) =
                    *reinterpret_cast<const float4*>(ts_buf + (tok_l + 8) * 16 + q_r);
            } else {
                for (int idx = lane_id; idx < 256; idx += 32) {
                    int tok = t0 + (idx >> 4);
                    int r   = r0 + (idx & 15);
                    if (tok < T && r < N) Y_f32[size_t(tok) * N + r] = ts_buf[idx];
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
}

// ============================================================================
// FlashAttention-2 RDNA 3.5 WMMA Prefill for Muse Glimmer (hd=128, 32Q/2KV)
// Supports SWA=2048 ring buffer AND Full NoPE linear cache + Fused Sigmoid Gate!
// BM=32 Q tokens x BN=32 KV tokens, 128 threads (4 waves), 24.4 KB LDS -> 2 CTAs/CU!
// Grid: dim3((T + 31) / 32, n_q_heads), Block: 128.
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_mg_flash2_wmma(
    const float* __restrict__ q_buf,      // [T, n_q_heads, 128]
    const float* __restrict__ qkvg,       // [T, qkvg_stride] (gate at q_dim + 2*kv_dim)
    int qkvg_stride,
    const __half* __restrict__ k_cache,   // [kv_cap, n_kv_heads, 128]
    const __half* __restrict__ v_cache,   // [kv_cap, n_kv_heads, 128]
    float* __restrict__ out_buf,          // [T, n_q_heads, 128]
    int pos0, int T, int n_q_heads, int n_kv_heads, int kv_cap, int swa_window, bool is_swa)
{
    int qb = blockIdx.x;
    int hq = blockIdx.y;
    int q0 = qb * 32;
    if (q0 >= T || hq >= n_q_heads) return;

    int hk   = hq / (n_q_heads / n_kv_heads);
    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int ln15 = lane & 15;
    int hi   = lane >> 4;
    int w_q  = (wave >> 1) * 16; // 0 or 16
    int w_d  = (wave & 1) * 64;  // 0 or 64

    __shared__ __half sQ[32][136]; // 8,704 B
    __shared__ union {
        struct {
            __half sKV[32][136];   // 8,704 B
            float  sS[32][32];     // 4,096 B
        } qk;                      // 12,800 B
        __half sVT[128][40];       // 10,240 B
    } sh;
    __shared__ __half sP[32][40];  // 2,560 B
    __shared__ float s_m[32], s_l[32], s_alpha[32]; // 384 B -> 24,448 B total!

    // 1. Load Q[32, 128] pre-scaled by 1/sqrt(128) into sQ[32][136]
    constexpr float SCALE = 0.08838834764831845f;
    const size_t q_dim = size_t(n_q_heads) * 128;
    int qr = tid >> 2;
    int qc = (tid & 3) * 32;
    if (q0 + qr < T) {
        const float4* qs = reinterpret_cast<const float4*>(q_buf + size_t(q0 + qr) * q_dim + hq * 128 + qc);
        __half2* qd = reinterpret_cast<__half2*>(&sQ[qr][qc]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float4 v = qs[i];
            qd[2 * i]     = __floats2half2_rn(v.x * SCALE, v.y * SCALE);
            qd[2 * i + 1] = __floats2half2_rn(v.z * SCALE, v.w * SCALE);
        }
    } else {
        uint4* qd = reinterpret_cast<uint4*>(&sQ[qr][qc]);
        #pragma unroll
        for (int i = 0; i < 4; ++i) qd[i] = {0, 0, 0, 0};
    }
    if (tid < 32) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    f32x8 O_acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) O_acc[j] = {};

    int q_pos_min = pos0 + q0;
    int q_pos_max = pos0 + min(T - 1, q0 + 31);
    int kv_start  = is_swa ? max(0, q_pos_min - swa_window + 1) : 0;
    int kv_end    = q_pos_max + 1;

    int kr = tid >> 2, kc_off = (tid & 3) * 32;
    int v_key   = lane & 15;
    int v_slice = (tid >> 4) * 16; // 8 slices x 16 halfs = 128 dims!
    bool v_odd  = (v_key & 1) != 0;

    for (int kv0 = kv_start; kv0 < kv_end; kv0 += 32) {
        // --- A. S[32, 32] = Q[32, 128] @ K[32, 128]^T ---
        if (kv0 + kr < kv_end) {
            int kpos = kv0 + kr;
            int slot = is_swa ? (kpos % kv_cap) : kpos;
            const uint4* ks = reinterpret_cast<const uint4*>(
                k_cache + (size_t(slot) * n_kv_heads + hk) * 128 + kc_off);
            uint4* kd = reinterpret_cast<uint4*>(&sh.qk.sKV[kr][kc_off]);
            kd[0] = ks[0]; kd[1] = ks[1]; kd[2] = ks[2]; kd[3] = ks[3];
        } else {
            uint4* kd = reinterpret_cast<uint4*>(&sh.qk.sKV[kr][kc_off]);
            kd[0] = {0,0,0,0}; kd[1] = {0,0,0,0}; kd[2] = {0,0,0,0}; kd[3] = {0,0,0,0};
        }
        __syncthreads();

        int col_off = (wave & 1) * 16;
        f32x8 sc = {};
        #pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            f16x16 qa = lds_load_f16x16(&sQ[w_q + ln15][dk]);
            f16x16 kb = lds_load_f16x16(&sh.qk.sKV[col_off + ln15][dk]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, sc);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh.qk.sS[w_q + i * 2 + hi][col_off + ln15] = sc[i];
        }
        __syncthreads();

        // --- B. 4-Wave Online Causal + SWA Softmax ---
        {
            int r = tid >> 2;
            int seg = tid & 3;
            int c0 = seg * 8;
            int q_pos = pos0 + q0 + r;
            int k_min = is_swa ? max(0, q_pos - swa_window + 1) : 0;
            bool full_valid = (kv0 >= k_min) && (kv0 + 31 <= q_pos) && (kv0 + 31 < kv_end);

            float4 s_lo = *reinterpret_cast<const float4*>(&sh.qk.sS[r][c0]);
            float4 s_hi = *reinterpret_cast<const float4*>(&sh.qk.sS[r][c0 + 4]);
            float vals[8] = {s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
            float m_loc;
            if (full_valid) {
                m_loc = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                              fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
            } else {
                m_loc = -1e30f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kv_pos = kv0 + c0 + i;
                    if (kv_pos < k_min || kv_pos > q_pos || kv_pos >= kv_end) vals[i] = -1e30f;
                    m_loc = fmaxf(m_loc, vals[i]);
                }
            }
            m_loc = fmaxf(m_loc, wmma_xor_lane_f(m_loc, 1));
            m_loc = fmaxf(m_loc, wmma_xor_lane_f(m_loc, 2));

            float m_old = s_m[r];
            float l_old = s_l[r];
            float m_new = fmaxf(m_old, m_loc);
            float alpha = (l_old > 0.0f) ? __expf(m_old - m_new) : 0.0f;

            float p[8];
            float l_loc = 0.0f;
            if (full_valid) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { p[i] = __expf(vals[i] - m_new); l_loc += p[i]; }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { p[i] = (vals[i] > -1e20f) ? __expf(vals[i] - m_new) : 0.0f; l_loc += p[i]; }
            }
            l_loc += wmma_xor_lane_f(l_loc, 1);
            l_loc += wmma_xor_lane_f(l_loc, 2);

            if (seg == 0) {
                s_m[r]     = m_new;
                s_l[r]     = l_old * alpha + l_loc;
                s_alpha[r] = alpha;
            }
            __half2* pd = reinterpret_cast<__half2*>(&sP[r][c0]);
            pd[0] = __floats2half2_rn(p[0], p[1]);
            pd[1] = __floats2half2_rn(p[2], p[3]);
            pd[2] = __floats2half2_rn(p[4], p[5]);
            pd[3] = __floats2half2_rn(p[6], p[7]);
        }
        __syncthreads();

        // Rescale O_acc + load V[32, 128] transposed into sh.sVT[128][40]
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = s_alpha[w_q + i * 2 + hi];
            #pragma unroll
            for (int j = 0; j < 4; ++j) O_acc[j][i] *= a;
        }

        #pragma unroll
        for (int vh = 0; vh < 2; ++vh) {
            uint4 vr[2];
            int kpos = kv0 + vh * 16 + v_key;
            if (kpos < kv_end) {
                int slot = is_swa ? (kpos % kv_cap) : kpos;
                const uint4* vs = reinterpret_cast<const uint4*>(
                    v_cache + (size_t(slot) * n_kv_heads + hk) * 128 + v_slice);
                vr[0] = vs[0]; vr[1] = vs[1];
            } else {
                vr[0] = {0,0,0,0}; vr[1] = {0,0,0,0};
            }
            #pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t words[4] = {vr[j].x, vr[j].y, vr[j].z, vr[j].w};
                #pragma unroll
                for (int w = 0; w < 4; ++w) {
                    uint32_t own = words[w];
                    uint32_t partner = static_cast<uint32_t>(
                        __builtin_amdgcn_mov_dpp(static_cast<int>(own), 0xB1, 0xF, 0xF, false));
                    uint32_t pair = v_odd ? __builtin_amdgcn_perm(partner, own, 0x03020706u)
                                          : __builtin_amdgcn_perm(partner, own, 0x05040100u);
                    int dim = v_slice + j * 8 + w * 2 + (v_odd ? 1 : 0);
                    *reinterpret_cast<uint32_t*>(&sh.sVT[dim][vh * 16 + (v_key & ~1)]) = pair;
                }
            }
        }
        __syncthreads();

        // --- C. O[32, 128] += P[32, 32] @ V[32, 128] ---
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            f16x16 pa = lds_load_f16x16(&sP[w_q + ln15][kh * 16]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                f16x16 vb = lds_load_f16x16(&sh.sVT[w_d + j * 16 + ln15][kh * 16]);
                O_acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, O_acc[j]);
            }
        }
        __syncthreads();
    }

    // --- D. Epilogue: Normalize by 1/l * sigmoid(gate) -> out_buf ---
    int gate_base = n_q_heads * 128 + 2 * n_kv_heads * 128 + hq * 128;
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = w_q + i * 2 + hi;
        int tok = q0 + r;
        if (tok < T) {
            float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
            const float* gr = qkvg + size_t(tok) * qkvg_stride + gate_base;
            float* dst = out_buf + (size_t(tok) * n_q_heads + hq) * 128;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d_col = w_d + j * 16 + ln15;
                float g = 1.0f / (1.0f + __expf(-gr[d_col]));
                dst[d_col] = (O_acc[j][i] * inv_l) * g;
            }
        }
    }
}

// Fused SwiGLU + Direct tile128 Q8 Quantizer (eliminates d_ffn_mid F32 R/W = 133 MB/step + 52 launches!)
// Works for both packed [gate | up] (stride = 2*I) and split gate/up buffers (stride = I).
// Grid: dim3(I / 128, (T + 15) / 16), Block: 128 (16 tokens x 8 threads/token).
__global__ void k_mg_swiglu_to_q8_tile128(
    const float* __restrict__ gate_base,
    const float* __restrict__ up_base,
    size_t row_stride,
    uint8_t* __restrict__ out,
    int T, int I)
{
    int tid = threadIdx.x;
    int tt  = blockIdx.y;
    int kb  = blockIdx.x;
    int nb  = I >> 7;
    if (kb >= nb) return;

    int tl = tid >> 3;
    int q  = tid & 7;
    uint8_t* tp = out + (size_t(tt) * size_t(nb) + size_t(kb)) * 2176;

    int tok = tt * 16 + tl;
    float f[16];
    float mx = 0.0f, sx = 0.0f;
    if (tok < T) {
        size_t off = size_t(tok) * row_stride + size_t(kb) * 128 + size_t(q) * 16;
        const float4* gp = reinterpret_cast<const float4*>(gate_base + off);
        const float4* up = reinterpret_cast<const float4*>(up_base + off);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 g = gp[i], u = up[i];
            float v0 = (g.x / (1.0f + __expf(-g.x))) * u.x;
            float v1 = (g.y / (1.0f + __expf(-g.y))) * u.y;
            float v2 = (g.z / (1.0f + __expf(-g.z))) * u.z;
            float v3 = (g.w / (1.0f + __expf(-g.w))) * u.w;
            f[4 * i + 0] = v0; f[4 * i + 1] = v1; f[4 * i + 2] = v2; f[4 * i + 3] = v3;
            mx = fmaxf(mx, fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            sx += v0 + v1 + v2 + v3;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }

    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 4)); sx += wmma_xor_lane_f(sx, 4);

    float dx    = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + 2048)[tl] = dx;
        reinterpret_cast<float*>(tp + 2112)[tl] = sx;
    }
}

// Fast 64x16 Coalesced WMMA GEMM for BF16 weights x F32 activations (T = 2..16, K % 64 == 0)!
// Replaces scalar k_gemv_quant_mt<16> on DFlash2 conv_proj + selector_hidden (~5.5 ms saved/step!).
// Grid: dim3((N + 63) / 64, 1), Block: 128 (4 waves x 16 N-rows x 16 M-tokens).
__global__ void __launch_bounds__(128, 4) k_mg_gemm_bf16_w16a16_64x16(
    const uint16_t* __restrict__ W_bf16,
    const float* __restrict__ X_f32,
    float* __restrict__ Y_f32,
    int N, int T, int K)
{
    int bn       = blockIdx.x << 6;
    int tid      = threadIdx.x;
    int wave     = tid >> 5;
    int lane     = tid & 31;
    int sub_lane = lane & 15;
    int half_id  = lane >> 4;
    int g_row    = lane >> 3; // 0..3
    int g_col    = lane & 7;  // 0..7 (8 x uint4 = 128B contiguous cache line = 64 bf16/row!)
    int xt       = tid >> 3;  // 0..15 (token)
    int xc       = (tid & 7) * 8; // 0, 8, ..., 56

    int r0 = bn + (wave << 4);
    const uint8_t* w_ptr[4];
    #pragma unroll
    for (int rb = 0; rb < 4; ++rb) {
        int gr = r0 + rb * 4 + g_row;
        if (gr >= N) gr = N - 1;
        w_ptr[rb] = reinterpret_cast<const uint8_t*>(W_bf16 + size_t(gr) * K) + size_t(g_col) * 16;
    }

    __shared__ __attribute__((aligned(16))) union {
        struct {
            __half s_a[4][16][72]; // 9,216 B (padded stride 72 -> 0 bank conflicts!)
            __half s_b[16][72];    // 2,304 B (total 11,520 B -> 4+ CTAs/CU!)
        } st;
        float s_out[4][256];       // 4,096 B
    } sh;

    uint4  r_w[4];
    float4 r_x0, r_x1;
    int n_chunks = K >> 6;

    auto bf16x2_to_h2 = [](uint32_t u) -> __half2 {
        return __floats2half2_rn(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
    };

    auto fetch_chunk = [&](int ch) {
        size_t w_off = size_t(ch) * 128;
        #pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            r_w[rb] = *reinterpret_cast<const uint4*>(w_ptr[rb] + w_off);
        }
        if (xt < T) {
            const float* xp = X_f32 + size_t(xt) * K + size_t(ch) * 64 + xc;
            r_x0 = *reinterpret_cast<const float4*>(xp + 0);
            r_x1 = *reinterpret_cast<const float4*>(xp + 4);
        } else {
            r_x0 = {0.0f, 0.0f, 0.0f, 0.0f};
            r_x1 = {0.0f, 0.0f, 0.0f, 0.0f};
        }
    };

    auto commit_chunk = [&]() {
        #pragma unroll
        for (int rb = 0; rb < 4; ++rb) {
            __half2* dst = reinterpret_cast<__half2*>(&sh.st.s_a[wave][rb * 4 + g_row][g_col * 8]);
            dst[0] = bf16x2_to_h2(r_w[rb].x);
            dst[1] = bf16x2_to_h2(r_w[rb].y);
            dst[2] = bf16x2_to_h2(r_w[rb].z);
            dst[3] = bf16x2_to_h2(r_w[rb].w);
        }
        __half2* xdst = reinterpret_cast<__half2*>(&sh.st.s_b[xt][xc]);
        xdst[0] = __floats2half2_rn(r_x0.x, r_x0.y);
        xdst[1] = __floats2half2_rn(r_x0.z, r_x0.w);
        xdst[2] = __floats2half2_rn(r_x1.x, r_x1.y);
        xdst[3] = __floats2half2_rn(r_x1.z, r_x1.w);
        __syncthreads();
    };

    f32x8 acc = {};
    if (n_chunks > 0) fetch_chunk(0);
    for (int ch = 0; ch < n_chunks; ++ch) {
        commit_chunk();
        if (ch + 1 < n_chunks) fetch_chunk(ch + 1);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            f16x16 a = lds_load_f16x16(&sh.st.s_a[wave][sub_lane][k * 16]);
            f16x16 b = lds_load_f16x16(&sh.st.s_b[sub_lane][k * 16]);
            acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, acc);
        }
        __syncthreads();
    }

    float* ts_buf = sh.s_out[wave];
    #pragma unroll
    for (int l = 0; l < 8; ++l) {
        ts_buf[sub_lane * 16 + 2 * l + half_id] = acc[l];
    }
    __builtin_amdgcn_wave_barrier();

    int tok_l = lane >> 2;
    int q_r   = (lane & 3) * 4;
    if (r0 + 16 <= N) {
        if (tok_l < T) {
            *reinterpret_cast<float4*>(Y_f32 + size_t(tok_l) * N + r0 + q_r) =
                *reinterpret_cast<const float4*>(ts_buf + tok_l * 16 + q_r);
        }
        if (tok_l + 8 < T) {
            *reinterpret_cast<float4*>(Y_f32 + size_t(tok_l + 8) * N + r0 + q_r) =
                *reinterpret_cast<const float4*>(ts_buf + (tok_l + 8) * 16 + q_r);
        }
    } else {
        for (int tr = tok_l; tr < T; tr += 8) {
            for (int c = 0; c < 4; ++c) {
                if (r0 + q_r + c < N) Y_f32[size_t(tr) * N + r0 + q_r + c] = ts_buf[tr * 16 + q_r + c];
            }
        }
    }
}

} // namespace muse

struct MuseGlimmerHipEngine {
    static constexpr int MAX_VERIFY = 16;
    static constexpr int VERIFY_CAP = 16; // Full B=16 DFlash2 block verified in ONE weight read via 64x16 W4A8 WMMA!

    struct WRef {
        void*    d_ptr = nullptr;
        uint32_t type  = GGML_HALO_Q4_1;
        size_t   rb    = 0;
        int      K     = 0;
        int      N     = 0;
    };

    struct Layer {
        bool   is_swa = true;
        bool   has_rope = true;
        float* attn_norm = nullptr;
        float* q_norm = nullptr;
        float* k_norm = nullptr;
        float* post_attn_norm = nullptr;
        float* ffn_norm = nullptr;
        float* post_ffw_norm = nullptr;
        WRef   wqkvg;     // fused [D -> q_dim + 2*kv_dim + q_dim]
        WRef   wo;        // [q_dim -> D]
        WRef   ffn_gu;    // fused [D -> 2*FF]
        WRef   ffn_down;  // [FF -> D]
        __half* k_cache = nullptr;
        __half* v_cache = nullptr;
        int     kv_cap  = 0;
    };

    struct DFlashLayer {
        float*    input_ln = nullptr;
        float*    post_attn_ln = nullptr;
        float*    q_norm = nullptr;
        float*    k_norm = nullptr;
        float*    attn_conv_base = nullptr;
        float*    mlp_conv_base = nullptr;
        uint16_t* attn_conv_proj = nullptr; // BF16
        uint16_t* mlp_conv_proj  = nullptr; // BF16
        WRef      q_proj, k_proj, v_proj, o_proj;
        WRef      gate_proj, up_proj, down_proj;
        uint16_t* k_cache = nullptr; // [swa, n_kv, hd] BF16
        uint16_t* v_cache = nullptr;
    };

    GGUFFile gguf;
    Qwen4Tokenizer tokenizer;
    hipStream_t stream = nullptr;
    rocblas_handle rb_handle = nullptr;

    int    n_layer = 52;
    int    n_embd = 6656;
    int    n_ff = 19968;
    int    n_head = 32;
    int    n_head_kv = 2;
    int    head_dim = 128;
    int    q_dim = 4096;
    int    kv_dim = 256;
    int    qkvg_dim = 8704;
    int    n_vocab = 202048;
    int    swa_window = 2048;
    int    max_ctx = 131072;
    int    max_batch = 1024;
    float  eps = 1e-5f;
    float  post_norm_eps = 1e-8f;
    double freq_base = 500000.0;
    float  logit_scale = 1.0f;
    float  final_logit_softcap = 20.0f;

    WRef   tok_embd;
    float* output_norm = nullptr;
    WRef   lm_head;
    std::vector<Layer> layers;
    std::vector<void*> gpu_allocs;
    size_t total_gpu_bytes = 0;

    // Runtime activations
    int32_t*        d_tok_ids = nullptr;
    int32_t*        d_pos0 = nullptr;
    float*          d_res = nullptr;      // [max_batch, D]
    float*          d_h = nullptr;        // [max_batch, D]
    block_q8_1_act* d_x_q8 = nullptr;     // [MAX_VERIFY, max(D, FF)/32] for T=1 GEMV
    uint8_t*        d_x_q8t = nullptr;    // tile128 / tile64 Q8 scratch for T>=2 W4A8 WMMA
    float*          d_qkvg = nullptr;     // [max_batch, qkvg_dim]
    float*          d_q = nullptr;        // [max_batch, q_dim]
    float*          d_attn_out = nullptr; // [max_batch, q_dim]
    float*          d_tmp = nullptr;      // [max_batch, D]
    float*          d_ffn_gu = nullptr;   // [max_batch, 2*FF]
    float*          d_ffn_mid = nullptr;  // [max_batch, FF]
    float*          d_logits = nullptr;   // [MAX_VERIFY, n_vocab]
    __half*         d_w_fp16 = nullptr;   // unused (kept null)
    __half*         d_x_fp16 = nullptr;   // unused (kept null)
    float*          d_topk_tmp_val = nullptr;
    int32_t*        d_topk_tmp_idx = nullptr;
    float*          d_topk_val = nullptr;
    int32_t*        d_topk_idx = nullptr;
    float*          h_topk_val = nullptr;
    int32_t*        h_topk_idx = nullptr;

    // HIP Graphs: graph_decode[T] for T=1 and T=verify_B
    hipGraphExec_t  graph_t1 = nullptr;
    hipGraphExec_t  graph_verify = nullptr;
    int             graph_verify_T = 0;
    hipGraphExec_t  graph_dflash = nullptr;

    // DFlash2 state
    bool              dflash_enabled = false;
    DFlashConfig      df_cfg;
    std::vector<int>  df_capture_slot; // [n_layer] -> -1 or 0..num_ctx-1
    WRef              df_fc_w;
    float*            df_enc_norm = nullptr;
    float*            df_out_norm = nullptr;
    uint16_t*         df_sel_hidden_gpu = nullptr; // BF16 [R, H]
    std::vector<uint16_t> df_sel_pred_host;        // BF16 [V, R]
    std::vector<uint16_t> df_sel_succ_host;        // BF16 [V, R]
    std::vector<DFlashLayer> df_layers;
    float*            d_df_aux = nullptr;          // [max_batch, num_ctx * H]
    float*            d_df_ctx_proj = nullptr;     // [max_batch, H]
    float*            d_df_ctx_h = nullptr;        // [max_batch, H]
    float*            d_df_ctx_k = nullptr;        // [max_batch, df_kv_dim]
    float*            d_df_ctx_v = nullptr;        // [max_batch, df_kv_dim]
    float*            d_df_res = nullptr;          // [B, H]
    float*            d_df_h = nullptr;            // [B, H]
    float*            d_df_hconv = nullptr;        // [B, H]
    float*            d_df_coeff = nullptr;        // [B, NC]
    float*            d_df_q = nullptr;            // [B, q_dim]
    float*            d_df_k = nullptr;            // [B, df_kv_dim]
    float*            d_df_v = nullptr;            // [B, df_kv_dim]
    float*            d_df_attn = nullptr;         // [B, q_dim]
    float*            d_df_o = nullptr;            // [B, H]
    float*            d_df_gate = nullptr;         // [B, FF]
    float*            d_df_up = nullptr;           // [B, FF]
    float*            d_df_mid = nullptr;          // [B, FF]
    float*            d_df_proj_h = nullptr;       // [B-1, R]
    float*            h_df_proj_h = nullptr;       // pinned [B-1, R]
    int32_t*          d_df_cpos = nullptr;
    int32_t*          d_df_toks = nullptr;
    int               df_kv_pos = 0;
    bool              df_softcap_post = false;
    float             dflash_conf_thresh = 0.0f;

    // Session state
    std::mutex mu;
    int cur_pos = 0;
    std::vector<int32_t> cached_prompt_ids;
    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_gen_tokens{0};
    double last_decode_tps = 0.0;
    double last_draft_accept = 0.0;
    std::vector<float> h_full_logits;

    void* gpu_alloc(size_t bytes) {
        if (bytes == 0) return nullptr;
        void* p = nullptr;
        HELIOS_MG_HIP_CHECK(hipMalloc(&p, bytes));
        gpu_allocs.push_back(p);
        total_gpu_bytes += bytes;
        return p;
    }

    ~MuseGlimmerHipEngine() {
        if (graph_t1) (void)hipGraphExecDestroy(graph_t1);
        if (graph_verify) (void)hipGraphExecDestroy(graph_verify);
        if (graph_dflash) (void)hipGraphExecDestroy(graph_dflash);
        for (void* p : gpu_allocs) if (p) (void)hipFree(p);
        if (h_topk_val) (void)hipHostFree(h_topk_val);
        if (h_topk_idx) (void)hipHostFree(h_topk_idx);
        if (h_df_proj_h) (void)hipHostFree(h_df_proj_h);
        if (rb_handle) rocblas_destroy_handle(rb_handle);
        if (stream) (void)hipStreamDestroy(stream);
    }

    float* upload_f32(const GGUFFile& g, const std::string& name) {
        const auto& tv = g.get(name);
        size_t n = size_t(tv.ne[0]) * size_t(tv.ne[1]) * size_t(tv.ne[2]) * size_t(tv.ne[3]);
        float* d = reinterpret_cast<float*>(gpu_alloc(n * sizeof(float)));
        if (tv.type == GGML_F32) {
            HELIOS_MG_HIP_CHECK(hipMemcpy(d, tv.data, n * sizeof(float), hipMemcpyHostToDevice));
        } else {
            std::vector<float> tmp(n);
            if (tv.type == GGML_BF16) dequant_row_bf16_host(tv.data, tmp.data(), int64_t(n));
            else if (tv.type == GGML_F16) {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(tv.data);
                for (size_t i = 0; i < n; ++i) tmp[i] = fp16_to_fp32_host(h[i]);
            }
            HELIOS_MG_HIP_CHECK(hipMemcpy(d, tmp.data(), n * sizeof(float), hipMemcpyHostToDevice));
        }
        return d;
    }

    uint16_t* upload_bf16(const GGUFFile& g, const std::string& name) {
        const auto& tv = g.get(name);
        size_t n = size_t(tv.ne[0]) * size_t(tv.ne[1]) * size_t(tv.ne[2]) * size_t(tv.ne[3]);
        uint16_t* d = reinterpret_cast<uint16_t*>(gpu_alloc(n * sizeof(uint16_t)));
        if (tv.type == GGML_BF16) {
            HELIOS_MG_HIP_CHECK(hipMemcpy(d, tv.data, n * sizeof(uint16_t), hipMemcpyHostToDevice));
        } else {
            std::vector<uint16_t> tmp(n);
            const float* fp = reinterpret_cast<const float*>(tv.data);
            for (size_t i = 0; i < n; ++i) {
                uint32_t u; std::memcpy(&u, &fp[i], 4);
                tmp[i] = uint16_t((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
            }
            HELIOS_MG_HIP_CHECK(hipMemcpy(d, tmp.data(), n * sizeof(uint16_t), hipMemcpyHostToDevice));
        }
        return d;
    }

    // Repack 1 or more row-stacked tensors (all same K) on GPU into HALO_Q4_1_128, HALO_Q4_1_64, or HALO_Q4_1!
    WRef upload_repack_q4(const GGUFFile& g, const std::vector<std::string>& names,
                          void* d_stage, size_t stage_bytes,
                          uint32_t target_type = GGML_HALO_Q4_1_128,
                          __half* d_fp16_stage = nullptr, size_t fp16_stage_bytes = 0) {
        int K = 0, N_tot = 0;
        for (const auto& nm : names) {
            const auto& tv = g.get(nm);
            if (K == 0) K = int(tv.ne[0]);
            N_tot += int(tv.ne[1]);
        }
        // Fallback to HALO_Q4_1 if K is not divisible by target group size
        if (target_type == GGML_HALO_Q4_1_128 && (K & 127) != 0) target_type = GGML_HALO_Q4_1_64;
        if (target_type == GGML_HALO_Q4_1_64  && (K & 63)  != 0) target_type = GGML_HALO_Q4_1;

        size_t dst_rb = ggml_row_bytes(target_type, K);
        uint8_t* dst = reinterpret_cast<uint8_t*>(gpu_alloc(size_t(N_tot) * dst_rb));
        int row_off = 0;
        for (const auto& nm : names) {
            const auto& tv = g.get(nm);
            int N = int(tv.ne[1]);
            size_t src_rb = ggml_row_bytes(tv.type, K);
            int chunk_rows = std::max(1, int(stage_bytes / std::max<size_t>(1, src_rb)));
            if (target_type != GGML_HALO_Q4_1 && fp16_stage_bytes > 0) {
                int fp16_rows = std::max(1, int(fp16_stage_bytes / (size_t(K) * sizeof(__half))));
                chunk_rows = std::min(chunk_rows, fp16_rows);
            }
            for (int r0 = 0; r0 < N; r0 += chunk_rows) {
                int nr = std::min(chunk_rows, N - r0);
                HELIOS_MG_HIP_CHECK(hipMemcpyAsync(d_stage,
                    reinterpret_cast<const uint8_t*>(tv.data) + size_t(r0) * src_rb,
                    size_t(nr) * src_rb, hipMemcpyHostToDevice, stream));
                if (target_type == GGML_HALO_Q4_1_128 && d_fp16_stage) {
                    k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb, d_fp16_stage, K, nr);
                    muse::k_mg_repack_fp16_to_q4_1_128<<<(nr + 3) / 4, 128, 0, stream>>>(
                        d_fp16_stage, dst + size_t(row_off + r0) * dst_rb, dst_rb, K, nr);
                } else if (target_type == GGML_HALO_Q4_1_64 && d_fp16_stage) {
                    k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb, d_fp16_stage, K, nr);
                    muse::k_mg_repack_fp16_to_q4_1_64<<<(nr + 3) / 4, 128, 0, stream>>>(
                        d_fp16_stage, dst + size_t(row_off + r0) * dst_rb, dst_rb, K, nr);
                } else {
                    k_repack_to_halo_q4<true><<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb,
                        dst + size_t(row_off + r0) * dst_rb, dst_rb, K, nr);
                }
            }
            row_off += N;
        }
        HELIOS_MG_HIP_CHECK(hipStreamSynchronize(stream));
        return WRef{dst, target_type, dst_rb, K, N_tot};
    }

    void quantize_tile128(const float* X_f32, int T, int K) {
        muse::k_mg_quantize_f32_to_q8_tile128<<<dim3(K >> 7, (T + 15) >> 4), 128, 0, stream>>>(X_f32, d_x_q8t, T, K);
    }

    void linear(const WRef& W, const float* X_f32, const block_q8_1_act* X_q8, float* Y_f32, int T,
                bool prequant_tile128 = false) {
        if (W.type == GGML_HALO_Q4_1_128) {
            if (T == 1) {
                k_gemv_halo_q4_4row_t1<4><<<(W.N + 15) / 16, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
            } else if (T <= 16) {
                if (!prequant_tile128) quantize_tile128(X_f32, T, W.K);
                muse::k_mg_gemm_q4_w4a8_64x16<4><<<(W.N + 63) / 64, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, Y_f32, W.N, T, W.K, 1.0f);
            } else {
                if (!prequant_tile128) quantize_tile128(X_f32, T, W.K);
                dim3 grid((W.N + 127) / 128, (T + 127) / 128);
                muse::k_mg_gemm_q4_128_w4a8_128x128<<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, Y_f32, W.N, T, W.K, 1.0f);
            }
            return;
        }
        if (W.type == GGML_HALO_Q4_1_64) {
            if (T == 1) {
                k_gemv_halo_q4_4row_t1<2><<<(W.N + 15) / 16, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
            } else if (T <= 16) {
                muse::k_mg_quantize_f32_to_q8_tile64<<<dim3(W.K >> 6, (T + 15) >> 4), 64, 0, stream>>>(X_f32, d_x_q8t, T, W.K);
                muse::k_mg_gemm_q4_w4a8_64x16<2><<<(W.N + 63) / 64, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, Y_f32, W.N, T, W.K, 1.0f);
            } else {
                muse::k_mg_quantize_f32_to_q8_tile64<<<dim3(W.K >> 6, (T + 15) >> 4), 64, 0, stream>>>(X_f32, d_x_q8t, T, W.K);
                dim3 grid((W.N + 127) / 128, (T + 127) / 128);
                k_gemm_halo_q4_w4a8_128x128<2, false><<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, Y_f32, nullptr, W.N, T, W.K, 1.0f);
            }
            return;
        }
        // Legacy HALO_Q4_1 fallback
        if (T == 1) {
            k_gemv_halo_q4_4row_t1<1><<<(W.N + 15) / 16, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1.0f);
        } else if (T <= 8) {
            k_gemv_halo_q4_2row_mt<8, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, T, 1.0f);
        } else {
            k_gemv_halo_q4_2row_mt<16, 1><<<(W.N + 7) / 8, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, T, 1.0f);
        }
    }

    void linear_bf16(const uint16_t* W_bf16, const float* X_f32, float* Y_f32, int N, int K, int T) {
        if (T >= 2 && T <= 16 && (K & 63) == 0) {
            muse::k_mg_gemm_bf16_w16a16_64x16<<<(N + 63) / 64, 128, 0, stream>>>(W_bf16, X_f32, Y_f32, N, T, K);
            return;
        }
        if (T <= 16) {
            if (T <= 8) {
                k_gemv_quant_mt<8><<<(N + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W_bf16), GGML_BF16, size_t(K) * 2, X_f32, nullptr, Y_f32, K, N, T, 1.0f);
            } else {
                k_gemv_quant_mt<16><<<(N + 3) / 4, 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W_bf16), GGML_BF16, size_t(K) * 2, X_f32, nullptr, Y_f32, K, N, T, 1.0f);
            }
        } else {
            k_f32_to_fp16<<<(size_t(T) * K + 255) / 256, 256, 0, stream>>>(X_f32, d_x_fp16, size_t(T) * K);
            k_dequant_to_fp16<<<(N + 3) / 4, 128, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W_bf16), GGML_BF16, size_t(K) * 2, d_w_fp16, K, N);
            const float alpha = 1.0f, beta = 0.0f;
            rocblas_gemm_ex(rb_handle,
                rocblas_operation_transpose, rocblas_operation_none,
                N, T, K,
                &alpha,
                d_w_fp16, rocblas_datatype_f16_r, K,
                d_x_fp16, rocblas_datatype_f16_r, K,
                &beta,
                Y_f32, rocblas_datatype_f32_r, N,
                Y_f32, rocblas_datatype_f32_r, N,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        }
    }

    void load(const std::string& gguf_path, int ctx_len = 131072, const std::string& dflash_gguf_path = "") {
        auto t0 = std::chrono::steady_clock::now();
        HELIOS_MG_HIP_CHECK(hipStreamCreate(&stream));
        rocblas_create_handle(&rb_handle);
        rocblas_set_stream(rb_handle, stream);

        gguf.open(gguf_path, /*load_vocab=*/true, /*map_data=*/true, false);
        tokenizer.init(gguf.vocab, gguf.merges, gguf.token_type);
        tokenizer.configure_from_kv(gguf.kv_u64, gguf.kv_str);

        n_layer    = int(gguf.kv_u64.at("muse-glimmer.block_count"));
        n_embd     = int(gguf.kv_u64.at("muse-glimmer.embedding_length"));
        n_ff       = int(gguf.kv_u64.at("muse-glimmer.feed_forward_length"));
        n_head     = int(gguf.kv_u64.at("muse-glimmer.attention.head_count"));
        n_head_kv  = int(gguf.kv_u64.at("muse-glimmer.attention.head_count_kv"));
        head_dim   = int(gguf.kv_u64.at("muse-glimmer.attention.key_length"));
        q_dim      = n_head * head_dim;
        kv_dim     = n_head_kv * head_dim;
        qkvg_dim   = 2 * q_dim + 2 * kv_dim;
        n_vocab    = int(gguf.get("token_embd.weight").ne[1]);
        eps        = float(gguf.kv_f64.at("muse-glimmer.attention.layer_norm_rms_epsilon"));
        freq_base  = gguf.kv_f64.count("muse-glimmer.rope.freq_base") ? gguf.kv_f64.at("muse-glimmer.rope.freq_base") : 500000.0;
        swa_window = gguf.kv_u64.count("muse-glimmer.attention.sliding_window") ? int(gguf.kv_u64.at("muse-glimmer.attention.sliding_window")) : 2048;
        logit_scale = gguf.kv_f64.count("muse-glimmer.logit_scale") ? float(gguf.kv_f64.at("muse-glimmer.logit_scale")) : 1.0f;
        final_logit_softcap = gguf.kv_f64.count("muse-glimmer.final_logit_softcapping") ? float(gguf.kv_f64.at("muse-glimmer.final_logit_softcapping")) : 0.0f;
        max_ctx    = std::max(4096, ctx_len);

        fprintf(stderr, "[helios-muse] Loading Muse Glimmer 1.5 (%dL, D=%d, FF=%d, %dQ/%dKV hd=%d, V=%d, ctx=%d, swa=%d, scale=%.6f, softcap=%.1f)...\n",
                n_layer, n_embd, n_ff, n_head, n_head_kv, head_dim, n_vocab, max_ctx, swa_window, logit_scale, final_logit_softcap);

        std::vector<bool> swa_pat(size_t(n_layer), true);
        if (gguf.kv_u64_arr.count("muse-glimmer.attention.sliding_window_pattern")) {
            const auto& arr = gguf.kv_u64_arr.at("muse-glimmer.attention.sliding_window_pattern");
            for (int i = 0; i < n_layer && i < int(arr.size()); ++i) swa_pat[size_t(i)] = (arr[size_t(i)] != 0);
        } else {
            for (int i = 0; i < n_layer; ++i) swa_pat[size_t(i)] = ((i + 1) % 4 != 0);
        }

        // Temporary staging buffers for GPU repacking (Q4_1_128 for trunk/DFlash, Q4_1_64 for lm_head, Q4_1 for tok_embd)
        const size_t stage_bytes = 128ULL << 20;
        const size_t fp16_stage_bytes = 128ULL << 20;
        void* d_stage = nullptr;
        __half* d_fp16_stage = nullptr;
        HELIOS_MG_HIP_CHECK(hipMalloc(&d_stage, stage_bytes));
        HELIOS_MG_HIP_CHECK(hipMalloc(&d_fp16_stage, fp16_stage_bytes));

        tok_embd    = upload_repack_q4(gguf, {"token_embd.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1);
        output_norm = upload_f32(gguf, "output_norm.weight");
        lm_head     = upload_repack_q4(gguf, {"output.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_64, d_fp16_stage, fp16_stage_bytes);

        layers.resize(size_t(n_layer));
        int swa_cap = swa_window + max_batch;
        for (int i = 0; i < n_layer; ++i) {
            auto& L = layers[size_t(i)];
            std::string p = "blk." + std::to_string(i) + ".";
            L.is_swa   = swa_pat[size_t(i)];
            L.has_rope = L.is_swa; // Muse Glimmer iRoPE: SWA layers use RoPE, Full layers are NoPE!
            L.attn_norm      = upload_f32(gguf, p + "attn_norm.weight");
            L.q_norm         = upload_f32(gguf, p + "attn_q_norm.weight");
            L.k_norm         = upload_f32(gguf, p + "attn_k_norm.weight");
            L.post_attn_norm = upload_f32(gguf, p + "post_attention_norm.weight");
            L.ffn_norm       = upload_f32(gguf, p + "ffn_norm.weight");
            L.post_ffw_norm  = upload_f32(gguf, p + "post_ffw_norm.weight");

            L.wqkvg    = upload_repack_q4(gguf, {p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight", p + "attn_gate.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            L.wo       = upload_repack_q4(gguf, {p + "attn_output.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            L.ffn_gu   = upload_repack_q4(gguf, {p + "ffn_gate.weight", p + "ffn_up.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            L.ffn_down = upload_repack_q4(gguf, {p + "ffn_down.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);

            L.kv_cap  = L.is_swa ? swa_cap : max_ctx;
            size_t kv_elems = size_t(L.kv_cap) * size_t(kv_dim);
            L.k_cache = reinterpret_cast<__half*>(gpu_alloc(kv_elems * sizeof(__half)));
            L.v_cache = reinterpret_cast<__half*>(gpu_alloc(kv_elems * sizeof(__half)));
        }

        // Runtime scratch buffers
        d_tok_ids  = reinterpret_cast<int32_t*>(gpu_alloc(size_t(max_batch) * sizeof(int32_t)));
        d_pos0     = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_res      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_h        = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        int max_k  = std::max({n_embd, n_ff, q_dim, 5 * n_embd});
        d_x_q8     = reinterpret_cast<block_q8_1_act*>(gpu_alloc(size_t(MAX_VERIFY) * (max_k / 32) * sizeof(block_q8_1_act)));
        size_t q8t_bytes = std::max(
            size_t((max_batch + 15) / 16) * size_t((max_k + 127) / 128) * 2176,
            size_t((max_batch + 15) / 16) * size_t((max_k + 63)  / 64)  * 1152);
        d_x_q8t    = reinterpret_cast<uint8_t*>(gpu_alloc(q8t_bytes));
        d_qkvg     = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * qkvg_dim * sizeof(float)));
        d_q        = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * q_dim * sizeof(float)));
        d_attn_out = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * q_dim * sizeof(float)));
        d_tmp      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_ffn_gu   = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 2 * n_ff * sizeof(float)));
        d_ffn_mid  = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_ff * sizeof(float)));
        d_logits   = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * n_vocab * sizeof(float)));
        d_topk_tmp_val = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * 32 * 32 * sizeof(float)));
        d_topk_tmp_idx = reinterpret_cast<int32_t*>(gpu_alloc(size_t(MAX_VERIFY) * 32 * 32 * sizeof(int32_t)));
        d_topk_val     = reinterpret_cast<float*>(gpu_alloc(size_t(MAX_VERIFY) * 32 * sizeof(float)));
        d_topk_idx     = reinterpret_cast<int32_t*>(gpu_alloc(size_t(MAX_VERIFY) * 32 * sizeof(int32_t)));
        HELIOS_MG_HIP_CHECK(hipHostMalloc(&h_topk_val, size_t(MAX_VERIFY) * 32 * sizeof(float)));
        HELIOS_MG_HIP_CHECK(hipHostMalloc(&h_topk_idx, size_t(MAX_VERIFY) * 32 * sizeof(int32_t)));

        if (!dflash_gguf_path.empty() && dflash_gguf_path != "none") {
            load_dflash_gguf(dflash_gguf_path, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
        }

        (void)hipFree(d_fp16_stage);
        (void)hipFree(d_stage);
        gguf.release_data_mmaps();

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-muse] Ready in %.1fs (%.2f GiB GPU, Q4_1_128 + Flash2 WMMA, dflash=%s)\n",
                ms / 1000.0, double(total_gpu_bytes) / double(1ULL << 30),
                dflash_enabled ? "ON (B=16)" : "OFF");
    }

    void load_dflash_gguf(const std::string& path, void* d_stage, size_t stage_bytes,
                          __half* d_fp16_stage, size_t fp16_stage_bytes) {
        GGUFFile df;
        df.open(path, false, true, false);
        df_cfg.hidden_size         = int(df.kv_u64.at("dflash.embedding_length"));
        df_cfg.intermediate_size   = int(df.kv_u64.at("dflash.feed_forward_length"));
        df_cfg.num_hidden_layers   = int(df.kv_u64.at("dflash.block_count"));
        df_cfg.num_attention_heads = int(df.kv_u64.at("dflash.attention.head_count"));
        df_cfg.num_key_value_heads = int(df.kv_u64.at("dflash.attention.head_count_kv"));
        df_cfg.head_dim            = int(df.kv_u64.at("dflash.attention.key_length"));
        df_cfg.vocab_size          = n_vocab;
        df_cfg.rms_norm_eps        = float(df.kv_f64.at("dflash.attention.layer_norm_rms_epsilon"));
        df_cfg.rope_theta          = float(df.kv_f64.at("dflash.rope.freq_base"));
        df_cfg.sliding_window      = df.kv_u64.count("dflash.attention.sliding_window") ? int(df.kv_u64.at("dflash.attention.sliding_window")) : 2048;
        df_cfg.is_causal           = df.kv_u64.count("dflash.attention.causal") ? (df.kv_u64.at("dflash.attention.causal") != 0) : false;
        df_cfg.block_size          = df.kv_u64.count("dflash.block_size") ? int(df.kv_u64.at("dflash.block_size")) : 16;
        df_cfg.conv_kernel_size    = df.kv_u64.count("dflash.conv_kernel_size") ? int(df.kv_u64.at("dflash.conv_kernel_size")) : 2;
        df_cfg.conv_group_size     = df.kv_u64.count("dflash.conv_group_size") ? int(df.kv_u64.at("dflash.conv_group_size")) : 16;
        df_cfg.selector_rank       = df.kv_u64.count("dflash.selector_rank") ? int(df.kv_u64.at("dflash.selector_rank")) : 256;
        df_cfg.selector_top_k      = df.kv_u64.count("dflash.selector_top_k") ? int(df.kv_u64.at("dflash.selector_top_k")) : 16;
        df_cfg.mask_token_id       = df.kv_u64.count("tokenizer.ggml.mask_token_id") ? int(df.kv_u64.at("tokenizer.ggml.mask_token_id")) : 201818;
        // DFlash2 drafter's output_norm (RMS ~0.50 vs target RMS ~3.04) already absorbs target logit_scale (~0.196):
        // when dflash.logit_scale / dflash.final_logit_softcapping are absent from GGUF, raw (lm_head + corr) is
        // already in target post-scale/post-softcap logit space (scale=1.0, softcap=disabled)!
        df_cfg.output_multiplier   = df.kv_f64.count("dflash.logit_scale") ? float(df.kv_f64.at("dflash.logit_scale")) : 1.0f;
        df_cfg.final_logit_softcap = df.kv_f64.count("dflash.final_logit_softcapping") ? float(df.kv_f64.at("dflash.final_logit_softcapping")) : 0.0f;
        df_softcap_post            = df.kv_u64.count("dflash.selector_softcap_after_correction") ? (df.kv_u64.at("dflash.selector_softcap_after_correction") != 0) : false;
        df_cfg.target_layer_ids.clear();
        if (df.kv_i64_arr.count("dflash.target_layers")) {
            for (int64_t x : df.kv_i64_arr.at("dflash.target_layers")) df_cfg.target_layer_ids.push_back(int(x));
        } else if (df.kv_u64_arr.count("dflash.target_layers")) {
            for (uint64_t x : df.kv_u64_arr.at("dflash.target_layers")) df_cfg.target_layer_ids.push_back(int(x));
        }
        if (df_cfg.target_layer_ids.empty()) {
            df_cfg.target_layer_ids = {2, 14, 26, 38, 50};
        }

        df_capture_slot.assign(size_t(n_layer), -1);
        for (int i = 0; i < int(df_cfg.target_layer_ids.size()); ++i) {
            int lid = df_cfg.target_layer_ids[size_t(i)];
            if (lid >= 0 && lid < n_layer) df_capture_slot[size_t(lid)] = i;
        }

        df_fc_w     = upload_repack_q4(df, {"fc.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
        df_enc_norm = upload_f32(df, "enc.output_norm.weight");
        df_out_norm = upload_f32(df, "output_norm.weight");

        // Selector weights: hidden [H, R] on GPU; predecessor & successor [R, V] on host for ultra-fast top-16 lattice!
        df_sel_hidden_gpu = upload_bf16(df, "selector_hidden.weight");
        {
            const auto& tp = df.get("selector_predecessor.weight");
            const auto& ts = df.get("selector_successor.weight");
            size_t n_el = size_t(df_cfg.selector_rank) * size_t(n_vocab);
            df_sel_pred_host.resize(n_el);
            df_sel_succ_host.resize(n_el);
            std::memcpy(df_sel_pred_host.data(), tp.data, n_el * sizeof(uint16_t));
            std::memcpy(df_sel_succ_host.data(), ts.data, n_el * sizeof(uint16_t));
        }

        int B = df_cfg.block_size;
        int H = df_cfg.hidden_size;
        int I = df_cfg.intermediate_size;
        int df_kv_dim = df_cfg.num_key_value_heads * df_cfg.head_dim;
        int df_q_dim  = df_cfg.num_attention_heads * df_cfg.head_dim;
        int NC = 2 * df_cfg.conv_kernel_size * df_cfg.conv_num_groups();

        df_layers.resize(size_t(df_cfg.num_hidden_layers));
        for (int l = 0; l < df_cfg.num_hidden_layers; ++l) {
            auto& DL = df_layers[size_t(l)];
            std::string p = "blk." + std::to_string(l) + ".";
            DL.input_ln       = upload_f32(df, p + "attn_norm.weight");
            DL.post_attn_ln   = upload_f32(df, p + "ffn_norm.weight");
            DL.q_norm         = upload_f32(df, p + "attn_q_norm.weight");
            DL.k_norm         = upload_f32(df, p + "attn_k_norm.weight");
            DL.attn_conv_base = upload_f32(df, p + "attn_conv_base");
            DL.mlp_conv_base  = upload_f32(df, p + "ffn_conv_base");
            DL.attn_conv_proj = upload_bf16(df, p + "attn_conv_proj.weight");
            DL.mlp_conv_proj  = upload_bf16(df, p + "ffn_conv_proj.weight");
            DL.q_proj    = upload_repack_q4(df, {p + "attn_q.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            DL.k_proj    = upload_repack_q4(df, {p + "attn_k.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            DL.v_proj    = upload_repack_q4(df, {p + "attn_v.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            DL.o_proj    = upload_repack_q4(df, {p + "attn_output.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            DL.gate_proj = upload_repack_q4(df, {p + "ffn_gate.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            DL.up_proj   = upload_repack_q4(df, {p + "ffn_up.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            DL.down_proj = upload_repack_q4(df, {p + "ffn_down.weight"}, d_stage, stage_bytes, GGML_HALO_Q4_1_128, d_fp16_stage, fp16_stage_bytes);
            size_t kv_sz = size_t(df_cfg.sliding_window) * size_t(df_kv_dim);
            DL.k_cache   = reinterpret_cast<uint16_t*>(gpu_alloc(kv_sz * sizeof(uint16_t)));
            DL.v_cache   = reinterpret_cast<uint16_t*>(gpu_alloc(kv_sz * sizeof(uint16_t)));
        }

        int num_ctx = int(df_cfg.target_layer_ids.size());
        d_df_aux      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * num_ctx * H * sizeof(float)));
        d_df_ctx_proj = reinterpret_cast<float*>(gpu_alloc(size_t(256) * H * sizeof(float)));
        d_df_ctx_h    = reinterpret_cast<float*>(gpu_alloc(size_t(256) * H * sizeof(float)));
        d_df_ctx_k    = reinterpret_cast<float*>(gpu_alloc(size_t(256) * df_kv_dim * sizeof(float)));
        d_df_ctx_v    = reinterpret_cast<float*>(gpu_alloc(size_t(256) * df_kv_dim * sizeof(float)));
        d_df_res      = reinterpret_cast<float*>(gpu_alloc(size_t(B) * H * sizeof(float)));
        d_df_h        = reinterpret_cast<float*>(gpu_alloc(size_t(B) * H * sizeof(float)));
        d_df_hconv    = reinterpret_cast<float*>(gpu_alloc(size_t(B) * H * sizeof(float)));
        d_df_coeff    = reinterpret_cast<float*>(gpu_alloc(size_t(B) * NC * sizeof(float)));
        d_df_q        = reinterpret_cast<float*>(gpu_alloc(size_t(B) * df_q_dim * sizeof(float)));
        d_df_k        = reinterpret_cast<float*>(gpu_alloc(size_t(B) * df_kv_dim * sizeof(float)));
        d_df_v        = reinterpret_cast<float*>(gpu_alloc(size_t(B) * df_kv_dim * sizeof(float)));
        d_df_attn     = reinterpret_cast<float*>(gpu_alloc(size_t(B) * df_q_dim * sizeof(float)));
        d_df_o        = reinterpret_cast<float*>(gpu_alloc(size_t(B) * H * sizeof(float)));
        d_df_gate     = reinterpret_cast<float*>(gpu_alloc(size_t(B) * I * sizeof(float)));
        d_df_up       = reinterpret_cast<float*>(gpu_alloc(size_t(B) * I * sizeof(float)));
        d_df_mid      = reinterpret_cast<float*>(gpu_alloc(size_t(B) * I * sizeof(float)));
        d_df_proj_h   = reinterpret_cast<float*>(gpu_alloc(size_t(B - 1) * df_cfg.selector_rank * sizeof(float)));
        HELIOS_MG_HIP_CHECK(hipHostMalloc(&h_df_proj_h, size_t(B - 1) * df_cfg.selector_rank * sizeof(float)));
        d_df_cpos     = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_df_toks     = reinterpret_cast<int32_t*>(gpu_alloc(size_t(B) * sizeof(int32_t)));

        dflash_enabled = true;
        fprintf(stderr, "[helios-muse] DFlash2 loaded: %dL, B=%d, causal=%d, mask=%d, swa=%d, rank=%d, topk=%d\n",
                df_cfg.num_hidden_layers, B, int(df_cfg.is_causal), df_cfg.mask_token_id,
                df_cfg.sliding_window, df_cfg.selector_rank, df_cfg.selector_top_k);
    }

    void reset_state() {
        cur_pos = 0;
        df_kv_pos = 0;
        cached_prompt_ids.clear();
    }

    // Core GPU forward body (graph-capturable when T <= MAX_VERIFY and use_d_pos0 == true!)
    void enqueue_forward_body(int T, int pos0_imm, bool use_d_pos0, bool compute_all_logits, bool compute_last_logit, bool capture_dflash) {
        const int32_t* p0_ptr = use_d_pos0 ? d_pos0 : nullptr;
        muse::k_mg_gather_embd<<<T, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.rb,
            d_tok_ids, d_res, T, n_embd, eps, /*apply_rmsnorm=*/true);

        // Pre-attention norm for layer 0 (Q8_1 only needed for T==1!)
        muse::k_mg_rmsnorm_q8<<<T, 256, 0, stream>>>(d_res, layers[0].attn_norm, d_h, (T == 1) ? d_x_q8 : nullptr, T, n_embd, eps);

        int num_ctx = dflash_enabled ? int(df_cfg.target_layer_ids.size()) : 0;
        for (int il = 0; il < n_layer; ++il) {
            const auto& L = layers[size_t(il)];
            if (capture_dflash && dflash_enabled && df_capture_slot[size_t(il)] >= 0) {
                k_dflash_capture_aux<<<dim3((n_embd + 255) / 256, T), 256, 0, stream>>>(
                    d_res, d_df_aux, T, n_embd, num_ctx, df_capture_slot[size_t(il)]);
            }

            // Fused QKV + Gate
            linear(L.wqkvg, d_h, d_x_q8, d_qkvg, T);

            // QK-Norm + Conditional Normal RoPE + KV Cache Store
            muse::k_mg_qkv_norm_rope_store<<<dim3(n_head + n_head_kv, T), head_dim / 2, 0, stream>>>(
                d_qkvg, qkvg_dim, L.q_norm, L.k_norm, d_q, L.k_cache, L.v_cache,
                p0_ptr, pos0_imm, T, n_head, n_head_kv, head_dim, L.kv_cap,
                L.is_swa, L.has_rope, eps, freq_base);

            // GQA SDPA + Sigmoid Gate (FlashAttention-2 WMMA for prefill T > 16!)
            if (T > MAX_VERIFY && !use_d_pos0) {
                muse::k_mg_flash2_wmma<<<dim3((T + 31) / 32, n_head), 128, 0, stream>>>(
                    d_q, d_qkvg, qkvg_dim, L.k_cache, L.v_cache, d_attn_out,
                    pos0_imm, T, n_head, n_head_kv, L.kv_cap, swa_window, L.is_swa);
            } else {
                muse::k_mg_gqa_attn_gate<<<dim3(n_head, T), 128, 0, stream>>>(
                    d_q, d_qkvg, qkvg_dim, L.k_cache, L.v_cache, d_attn_out,
                    p0_ptr, pos0_imm, T, n_head, n_head_kv, L.kv_cap, swa_window, L.is_swa);
            }

            // Quantize attn_out for wo if T==1
            if (T == 1) {
                muse::k_mg_quantize_q8<<<dim3(((q_dim / 32) + 7) / 8, 1), 256, 0, stream>>>(d_attn_out, d_x_q8, 1, q_dim);
            }
            linear(L.wo, d_attn_out, d_x_q8, d_tmp, T);

            // Fused Post-Attn Norm (1e-8) + Residual + Pre-FFN Norm (eps) + Q8_1 (T==1)
            muse::k_mg_postnorm_res_nextnorm_q8<<<T, 256, 0, stream>>>(
                d_tmp, L.post_attn_norm, d_res, L.ffn_norm, d_h, (T == 1) ? d_x_q8 : nullptr,
                T, n_embd, post_norm_eps, eps);

            // Fused FFN Gate+Up -> SwiGLU (+ direct tile128 Q8 quant for T>1!) -> FFN Down
            linear(L.ffn_gu, d_h, d_x_q8, d_ffn_gu, T);
            if (T > 1 && L.ffn_down.type == GGML_HALO_Q4_1_128) {
                muse::k_mg_swiglu_to_q8_tile128<<<dim3(n_ff >> 7, (T + 15) >> 4), 128, 0, stream>>>(
                    d_ffn_gu, d_ffn_gu + n_ff, size_t(2 * n_ff), d_x_q8t, T, n_ff);
                linear(L.ffn_down, d_ffn_mid, d_x_q8, d_tmp, T, /*prequant_tile128=*/true);
            } else {
                muse::k_mg_swiglu_q8<<<dim3(((n_ff / 32) + 7) / 8, T), 256, 0, stream>>>(
                    d_ffn_gu, 2 * n_ff, d_ffn_mid, (T == 1) ? d_x_q8 : nullptr, T, n_ff);
                linear(L.ffn_down, d_ffn_mid, d_x_q8, d_tmp, T);
            }

            // Fused Post-FFN Norm (1e-8) + Residual + Next Layer Pre-Attn Norm (or output_norm on last layer!)
            const float* next_nw = (il + 1 < n_layer) ? layers[size_t(il + 1)].attn_norm : output_norm;
            bool need_q8 = (il + 1 < n_layer) ? (T == 1) : ((T == 1) && (compute_all_logits || compute_last_logit));
            muse::k_mg_postnorm_res_nextnorm_q8<<<T, 256, 0, stream>>>(
                d_tmp, L.post_ffw_norm, d_res, next_nw, d_h, need_q8 ? d_x_q8 : nullptr,
                T, n_embd, post_norm_eps, eps);
        }

        // Note: logit_scale + tanh softcap is strictly monotonic, so top-32 selection runs directly
        // on raw d_logits (saving 26 MB DRAM R/W per verify!) and scale+softcap is applied to the 32 values on CPU.
        if (compute_all_logits) {
            linear(lm_head, d_h, d_x_q8, d_logits, T);
            k_topk32_stage1<<<dim3(32, T), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<T, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        } else if (compute_last_logit) {
            const float* last_h = d_h + size_t(T - 1) * n_embd;
            muse::k_mg_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, 1), 256, 0, stream>>>(last_h, d_x_q8, 1, n_embd);
            linear(lm_head, last_h, d_x_q8, d_logits, 1);
            k_topk32_stage1<<<dim3(32, 1), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<1, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        }
    }

    void dflash_inject_ctx(int pos0, int N) {
        if (!dflash_enabled || N <= 0) return;
        const int H = df_cfg.hidden_size;
        const int SWA = df_cfg.sliding_window;
        const int CF = int(df_cfg.target_layer_ids.size()) * H;
        int eff_off = (N > SWA) ? (N - SWA) : 0;
        int eff_N   = N - eff_off;
        int eff_pos0 = pos0 + eff_off;

        for (int off = 0; off < eff_N; off += 256) {
            int nt = std::min(256, eff_N - off);
            const float* aux_ptr = d_df_aux + size_t(eff_off + off) * CF;
            if (nt == 1) {
                muse::k_mg_quantize_q8<<<dim3(((CF / 32) + 7) / 8, 1), 256, 0, stream>>>(aux_ptr, d_x_q8, 1, CF);
            }
            linear(df_fc_w, aux_ptr, d_x_q8, d_df_ctx_proj, nt);
            k_dflash_rmsnorm_f32<<<nt, 256, 0, stream>>>(d_df_ctx_proj, df_enc_norm, d_df_ctx_h, nt, H, df_cfg.rms_norm_eps);
            if (nt == 1) {
                muse::k_mg_quantize_q8<<<dim3(((H / 32) + 7) / 8, 1), 256, 0, stream>>>(d_df_ctx_h, d_x_q8, 1, H);
            } else {
                quantize_tile128(d_df_ctx_h, nt, H);
            }
            for (int l = 0; l < df_cfg.num_hidden_layers; ++l) {
                const auto& DL = df_layers[size_t(l)];
                linear(DL.k_proj, d_df_ctx_h, d_x_q8, d_df_ctx_k, nt, /*prequant_tile128=*/(nt > 1));
                linear(DL.v_proj, d_df_ctx_h, d_x_q8, d_df_ctx_v, nt, /*prequant_tile128=*/(nt > 1));
                k_dflash_ctx_kv_store<<<dim3(df_cfg.num_key_value_heads, nt), df_cfg.head_dim / 2, 0, stream>>>(
                    d_df_ctx_k, d_df_ctx_v, DL.k_norm, DL.k_cache, DL.v_cache,
                    eff_pos0 + off, nt, df_cfg.num_key_value_heads, df_cfg.head_dim, SWA,
                    df_cfg.rms_norm_eps, double(df_cfg.rope_theta));
            }
        }
        df_kv_pos = pos0 + N;
    }

    void enqueue_dflash_draft_body() {
        const int B    = df_cfg.block_size;
        const int n_pr = std::min(B - 1, VERIFY_CAP - 1);
        const int H    = df_cfg.hidden_size;
        const int I    = df_cfg.intermediate_size;
        const int n_qh = df_cfg.num_attention_heads;
        const int n_kv = df_cfg.num_key_value_heads;
        const int hd   = df_cfg.head_dim;
        const int taps = df_cfg.conv_kernel_size;
        const int G    = df_cfg.conv_num_groups();
        const int NC   = 2 * taps * G;
        const int R    = df_cfg.selector_rank;
        const int SWA  = df_cfg.sliding_window;

        // Raw target embeddings (no embd_norm!) for [anchor, MASK, ..., MASK]
        muse::k_mg_gather_embd<<<B, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.rb,
            d_df_toks, d_df_res, B, H, df_cfg.rms_norm_eps, /*apply_rmsnorm=*/false);
        k_dflash_rmsnorm_f32<<<B, 256, 0, stream>>>(d_df_res, df_layers[0].input_ln, d_df_h, B, H, df_cfg.rms_norm_eps);

        for (int l = 0; l < df_cfg.num_hidden_layers; ++l) {
            const auto& DL = df_layers[size_t(l)];
            linear_bf16(DL.attn_conv_proj, d_df_h, d_df_coeff, NC, H, B);
            k_dflash_conv_prepare<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
                d_df_coeff, d_df_h, DL.attn_conv_base, d_df_hconv, B, H, taps, G);
            quantize_tile128(d_df_hconv, B, H);
            linear(DL.q_proj, d_df_hconv, d_x_q8, d_df_q, B, true);
            linear(DL.k_proj, d_df_hconv, d_x_q8, d_df_k, B, true);
            linear(DL.v_proj, d_df_hconv, d_x_q8, d_df_v, B, true);
            k_dflash_block_qk_norm_rope<<<dim3(n_qh + n_kv, B), hd / 2, 0, stream>>>(
                d_df_q, d_df_k, DL.q_norm, DL.k_norm, d_df_cpos, B, n_qh, n_kv, hd, df_cfg.rms_norm_eps, double(df_cfg.rope_theta));
            k_dflash_attn_causal_swa<<<dim3(n_qh, B), 128, 0, stream>>>(
                d_df_q, DL.k_cache, DL.v_cache, d_df_k, d_df_v, d_df_attn,
                d_df_cpos, B, n_qh, n_kv, SWA, df_cfg.is_causal);
            linear(DL.o_proj, d_df_attn, d_x_q8, d_df_o, B);
            k_dflash_conv_finish_add_rmsnorm<<<B, 256, 0, stream>>>(
                d_df_o, d_df_coeff, DL.attn_conv_base + size_t(taps) * H,
                d_df_res, DL.post_attn_ln, d_df_h, d_df_res, B, H, taps, G, df_cfg.rms_norm_eps);

            linear_bf16(DL.mlp_conv_proj, d_df_h, d_df_coeff, NC, H, B);
            k_dflash_conv_prepare<<<dim3((H + 255) / 256, B), 256, 0, stream>>>(
                d_df_coeff, d_df_h, DL.mlp_conv_base, d_df_hconv, B, H, taps, G);
            quantize_tile128(d_df_hconv, B, H);
            linear(DL.gate_proj, d_df_hconv, d_x_q8, d_df_gate, B, true);
            linear(DL.up_proj,   d_df_hconv, d_x_q8, d_df_up,   B, true);
            if (DL.down_proj.type == GGML_HALO_Q4_1_128) {
                muse::k_mg_swiglu_to_q8_tile128<<<dim3(I >> 7, (B + 15) >> 4), 128, 0, stream>>>(
                    d_df_gate, d_df_up, size_t(I), d_x_q8t, B, I);
                linear(DL.down_proj, d_df_mid, d_x_q8, d_df_o, B, /*prequant_tile128=*/true);
            } else {
                k_dflash_swiglu<<<(B * I + 255) / 256, 256, 0, stream>>>(d_df_gate, d_df_up, d_df_mid, B * I);
                linear(DL.down_proj, d_df_mid, d_x_q8, d_df_o, B);
            }
            const float* next_nw = (l + 1 < df_cfg.num_hidden_layers) ? df_layers[size_t(l + 1)].input_ln : df_out_norm;
            k_dflash_conv_finish_add_rmsnorm<<<B, 256, 0, stream>>>(
                d_df_o, d_df_coeff, DL.mlp_conv_base + size_t(taps) * H,
                d_df_res, next_nw, d_df_h, d_df_res, B, H, taps, G, df_cfg.rms_norm_eps);
        }

        const float* pred_h = d_df_h + H;
        linear(lm_head, pred_h, d_x_q8, d_logits, n_pr);
        k_topk32_stage1<<<dim3(32, n_pr), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
        k_topk32_stage2<<<n_pr, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        linear_bf16(df_sel_hidden_gpu, pred_h, d_df_proj_h, R, H, n_pr);
    }

    void apply_scale_softcap_cpu(float* vals, int count) const {
        float sc = logit_scale;
        float cap = final_logit_softcap;
        for (int i = 0; i < count; ++i) {
            float v = vals[i] * sc;
            if (cap > 0.0f) v = cap * std::tanh(v / cap);
            vals[i] = v;
        }
    }

    // Build filtered sampling distribution (temperature + top_k + min_p + top_p) over K sorted/unsorted logits.
    static int build_filtered_probs(const float* logits, const int32_t* ids, int K,
                                    const GenRequest& req, int32_t out_ids[32], float out_probs[32]) {
        if (K <= 0) return 0;
        float mx = logits[0];
        for (int i = 1; i < K; ++i) if (logits[i] > mx) mx = logits[i];
        float inv_t = 1.0f / std::max(req.temperature, 1e-5f);
        std::pair<float, int32_t> cand[32];
        float sum_p = 0.0f;
        for (int i = 0; i < K; ++i) {
            float p = std::exp((logits[i] - mx) * inv_t);
            cand[i] = {p, ids[i]};
            sum_p += p;
        }
        std::sort(cand, cand + K, [](const auto& a, const auto& b) { return a.first > b.first; });
        int eff_k = (req.top_k > 0) ? std::min(req.top_k, K) : K;
        float inv_sum = 1.0f / std::max(sum_p, 1e-12f);
        float p_max = cand[0].first * inv_sum;
        int nf = 0;
        float kept_sum = 0.0f;
        for (int i = 0; i < eff_k; ++i) {
            float pn = cand[i].first * inv_sum;
            if (req.min_p > 0.0f && pn < req.min_p * p_max && nf > 0) break;
            out_ids[nf] = cand[i].second;
            out_probs[nf] = pn;
            kept_sum += pn;
            nf++;
            if (req.top_p > 0.0f && req.top_p < 1.0f && kept_sum >= req.top_p) break;
        }
        float norm = 1.0f / std::max(kept_sum, 1e-12f);
        for (int i = 0; i < nf; ++i) out_probs[i] *= norm;
        return nf;
    }

    int dflash_draft(int32_t anchor_tok, int max_draft, const GenRequest& req, std::mt19937_64& rng,
                     int32_t* draft_out, float q_probs_out[][32], int32_t q_ids_out[][32], int q_K_out[]) {
        const int B = df_cfg.block_size;
        const int n_pr = std::min(B - 1, VERIFY_CAP - 1);
        const int R = df_cfg.selector_rank;
        const int Ksel = std::min(32, df_cfg.selector_top_k);
        const float temperature = req.temperature;

        int32_t block_ids[MAX_VERIFY];
        block_ids[0] = anchor_tok;
        for (int i = 1; i < B; ++i) block_ids[i] = df_cfg.mask_token_id;
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(d_df_toks, block_ids, size_t(B) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(d_df_cpos, &cur_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));

        if (!graph_dflash) {
            HELIOS_MG_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            enqueue_dflash_draft_body();
            hipGraph_t g = nullptr;
            HELIOS_MG_HIP_CHECK(hipStreamEndCapture(stream, &g));
            HELIOS_MG_HIP_CHECK(hipGraphInstantiate(&graph_dflash, g, nullptr, nullptr, 0));
            HELIOS_MG_HIP_CHECK(hipGraphDestroy(g));
        }
        HELIOS_MG_HIP_CHECK(hipGraphLaunch(graph_dflash, stream));
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, size_t(n_pr) * 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, size_t(n_pr) * 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_df_proj_h, d_df_proj_h, size_t(n_pr) * R * sizeof(float), hipMemcpyDeviceToHost, stream));
        HELIOS_MG_HIP_CHECK(hipStreamSynchronize(stream));

        auto bf16_f = [](uint16_t b) -> float {
            uint32_t u = uint32_t(b) << 16;
            float f; std::memcpy(&f, &u, 4);
            return f;
        };

        int limit = std::min(max_draft, n_pr);
        int32_t prev_tok = anchor_tok;
        float cum_conf = 1.0f;
        int n_emitted = 0;
        const float df_sc = (df_cfg.output_multiplier != 0.0f) ? df_cfg.output_multiplier : 1.0f;
        const float df_cap = df_cfg.final_logit_softcap;

        for (int s = 0; s < limit; ++s) {
            const float* ph = h_df_proj_h + size_t(s) * R;
            const uint16_t* pred_row = (prev_tok >= 0 && prev_tok < n_vocab)
                ? (df_sel_pred_host.data() + size_t(prev_tok) * R) : nullptr;
            float comb[256];
            for (int r = 0; r < R; ++r) {
                comb[r] = ph[r] * (pred_row ? bf16_f(pred_row[r]) : 0.0f);
            }

            float adj[32];
            int32_t ids[32];
            int best_k = 0;
            for (int k = 0; k < Ksel; ++k) {
                int32_t tid = h_topk_idx[s * 32 + k];
                ids[k] = tid;
                float raw_base = h_topk_val[s * 32 + k];
                float corr = 0.0f;
                if (tid >= 0 && tid < n_vocab) {
                    const uint16_t* succ_row = df_sel_succ_host.data() + size_t(tid) * R;
                    for (int r = 0; r < R; ++r) corr += comb[r] * bf16_f(succ_row[r]);
                }
                float sc;
                if (df_softcap_post) {
                    sc = (raw_base + corr) * df_sc;
                    if (df_cap > 0.0f) sc = df_cap * std::tanh(sc / df_cap);
                } else {
                    float u = raw_base * df_sc;
                    if (df_cap > 0.0f) u = df_cap * std::tanh(u / df_cap);
                    sc = u + corr;
                }
                adj[k] = sc;
                if (adj[k] > adj[best_k]) best_k = k;
            }

            int32_t picked_tok = ids[best_k];
            float picked_p = 1.0f;
            if (temperature <= 1e-5f) {
                q_K_out[s] = 1;
                q_ids_out[s][0] = picked_tok;
                q_probs_out[s][0] = 1.0f;
            } else {
                int nf = build_filtered_probs(adj, ids, Ksel, req, q_ids_out[s], q_probs_out[s]);
                q_K_out[s] = nf;
                std::uniform_real_distribution<float> dist(0.0f, 1.0f);
                float u = dist(rng), acc = 0.0f;
                int pk = 0;
                for (int k = 0; k < nf; ++k) {
                    acc += q_probs_out[s][k];
                    if (u <= acc) { pk = k; break; }
                }
                picked_tok = q_ids_out[s][pk];
                picked_p = q_probs_out[s][pk];
            }

            draft_out[s] = picked_tok;
            n_emitted = s + 1;
            prev_tok = picked_tok;
            if (tokenizer.is_stop(prev_tok)) break;
            cum_conf *= picked_p;
            if (dflash_conf_thresh > 0.0f && s >= 1 && cum_conf < dflash_conf_thresh) break;
        }
        return n_emitted;
    }

    void forward_prefill(const int32_t* toks, int n, bool need_last_logit) {
        const int final_pos = cur_pos + n;
        const int df_win_start = dflash_enabled ? std::max(0, final_pos - df_cfg.sliding_window) : final_pos;
        for (int off = 0; off < n; off += max_batch) {
            int nt = std::min(max_batch, n - off);
            bool is_last = (off + nt == n);
            bool need_df = dflash_enabled && (cur_pos + nt > df_win_start);
            HELIOS_MG_HIP_CHECK(hipMemcpyAsync(d_tok_ids, toks + off, size_t(nt) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            enqueue_forward_body(nt, cur_pos, /*use_d_pos0=*/false, /*compute_all_logits=*/false,
                                 /*compute_last_logit=*/(need_last_logit && is_last), /*capture_dflash=*/need_df);
            if (need_df) dflash_inject_ctx(cur_pos, nt);
            cur_pos += nt;
        }
        if (need_last_logit) {
            HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
            HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        }
        HELIOS_MG_HIP_CHECK(hipStreamSynchronize(stream));
        if (need_last_logit) apply_scale_softcap_cpu(h_topk_val, 32);
    }

    void forward_decode_t1(int32_t tok) {
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(d_tok_ids, &tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(d_pos0, &cur_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!graph_t1) {
            HELIOS_MG_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            enqueue_forward_body(1, 0, true, true, false, dflash_enabled);
            hipGraph_t g = nullptr;
            HELIOS_MG_HIP_CHECK(hipStreamEndCapture(stream, &g));
            HELIOS_MG_HIP_CHECK(hipGraphInstantiate(&graph_t1, g, nullptr, nullptr, 0));
            HELIOS_MG_HIP_CHECK(hipGraphDestroy(g));
        }
        HELIOS_MG_HIP_CHECK(hipGraphLaunch(graph_t1, stream));
        if (dflash_enabled) dflash_inject_ctx(cur_pos, 1);
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HELIOS_MG_HIP_CHECK(hipStreamSynchronize(stream));
        apply_scale_softcap_cpu(h_topk_val, 32);
        cur_pos += 1;
    }

    void forward_verify_batch(const int32_t* toks, int T) {
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(d_tok_ids, toks, size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(d_pos0, &cur_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (T == 1) {
            forward_decode_t1(toks[0]);
            return;
        }
        if (T == std::min(df_cfg.block_size, VERIFY_CAP)) {
            if (!graph_verify || graph_verify_T != T) {
                if (graph_verify) (void)hipGraphExecDestroy(graph_verify);
                HELIOS_MG_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
                enqueue_forward_body(T, 0, true, true, false, dflash_enabled);
                hipGraph_t g = nullptr;
                HELIOS_MG_HIP_CHECK(hipStreamEndCapture(stream, &g));
                HELIOS_MG_HIP_CHECK(hipGraphInstantiate(&graph_verify, g, nullptr, nullptr, 0));
                HELIOS_MG_HIP_CHECK(hipGraphDestroy(g));
                graph_verify_T = T;
            }
            HELIOS_MG_HIP_CHECK(hipGraphLaunch(graph_verify, stream));
        } else {
            enqueue_forward_body(T, cur_pos, false, true, false, dflash_enabled);
        }
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, size_t(T) * 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HELIOS_MG_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, size_t(T) * 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HELIOS_MG_HIP_CHECK(hipStreamSynchronize(stream));
        apply_scale_softcap_cpu(h_topk_val, T * 32);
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
            HELIOS_MG_HIP_CHECK(hipMemcpy(h_full_logits.data(), d_logits + size_t(slot_idx) * n_vocab,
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

        // Temperature + top_k + min_p + top_p sampling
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
            prompt = format_muse_glimmer_prompt(
                req.messages, req.enable_thinking, req.tools, req.tool_choice, req.tool_choice_name,
                req.reasoning_effort, schema_str);
        }
        std::vector<int32_t> prompt_ids = tokenizer.encode(prompt, true);
        if (prompt_ids.empty()) prompt_ids.push_back(tokenizer.id_bos >= 0 ? tokenizer.id_bos : 1);
        if (int(prompt_ids.size()) >= max_ctx - 16) {
            prompt_ids.resize(size_t(max_ctx - 16));
        }
        st.prompt_n = int(prompt_ids.size());
        total_prompt_tokens.fetch_add(uint64_t(st.prompt_n), std::memory_order_relaxed);

        // Safe prefix reuse (preserve SWA ring buffer integrity!)
        int match = 0;
        int max_m = std::min(int(cached_prompt_ids.size()), int(prompt_ids.size()) - 1);
        while (match < max_m && cached_prompt_ids[size_t(match)] == prompt_ids[size_t(match)]) match++;
        bool can_reuse = (match > 0) && (cur_pos < swa_window || (!dflash_enabled && (cur_pos - match) < 512) || match == cur_pos);
        if (!can_reuse) {
            reset_state();
            match = 0;
        } else {
            cur_pos = match;
            df_kv_pos = match;
        }
        st.cached_n = match;

        auto tp0 = std::chrono::steady_clock::now();
        forward_prefill(prompt_ids.data() + match, int(prompt_ids.size()) - match, /*need_last_logit=*/true);
        st.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        cached_prompt_ids = prompt_ids;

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

        // Muse Glimmer channel state machine:
        // Prompt ends with `<|start|>assistant`, so model begins with ` to=self<|message|>` or ` to=user<|message|>`.
        enum class ChanState { IN_HEADER, IN_SELF, IN_CONTENT, WAIT_START };
        ChanState cstate = req.raw_prompt_mode ? ChanState::IN_CONTENT : ChanState::IN_HEADER;
        std::string header_buf;
        int max_new = std::clamp(req.max_tokens > 0 ? req.max_tokens : 2048, 1, std::max(1, max_ctx - cur_pos - 16));

        auto emit_tok = [&](int32_t tid) -> bool {
            if (tokenizer.is_stop(tid)) { st.finish_reason = "stop"; return false; }
            st.pred_n++;
            if (tid == tokenizer.id_msg_start) {
                cstate = ChanState::IN_HEADER;
                header_buf.clear();
                return true;
            }
            if (tid == tokenizer.id_eom) {
                cstate = ChanState::WAIT_START;
                header_buf.clear();
                return true;
            }
            if (tid == tokenizer.id_msg_sep) {
                if (header_buf.find("to=self") != std::string::npos) {
                    cstate = ChanState::IN_SELF;
                } else {
                    cstate = ChanState::IN_CONTENT;
                }
                header_buf.clear();
                return true;
            }
            if (tokenizer.is_special(tid)) return true;

            std::string piece = tokenizer.decode_token(tid);
            if (cstate == ChanState::WAIT_START) return true;
            if (cstate == ChanState::IN_HEADER) {
                header_buf += piece;
                return true;
            }
            if (cstate == ChanState::IN_SELF) {
                st.reasoning += piece;
                if (on_delta && !piece.empty()) on_delta("", piece);
                return true;
            }
            if (req.has_penalties()) gen_counts[tid]++;
            if (stop_filter.active()) {
                auto sr = stop_filter.push(piece);
                if (sr.stopped) {
                    if (!sr.emit.empty()) {
                        st.content += sr.emit;
                        if (on_delta) on_delta(sr.emit, "");
                    }
                    st.finish_reason = "stop";
                    return false;
                }
                if (jsc.active() && !piece.empty()) jsc.advance(piece);
                if (!sr.emit.empty()) {
                    st.content += sr.emit;
                    if (on_delta) on_delta(sr.emit, "");
                }
            } else {
                if (jsc.active() && !piece.empty()) jsc.advance(piece);
                st.content += piece;
                if (on_delta && !piece.empty()) on_delta(piece, "");
            }
            return true;
        };

        auto tg0 = std::chrono::steady_clock::now();
        bool enforce_json = (jsc.active() && cstate == ChanState::IN_CONTENT);
        int32_t cur_tok = sample_from_slot(0, req, rng, jsc, enforce_json, gen_counts);
        bool keep_going = emit_tok(cur_tok);

        int n_draft_tot = 0, n_accept_tot = 0, n_spec_steps = 0;
        double df_draft_ms = 0.0, df_verify_ms = 0.0, df_inject_ms = 0.0;
        while (keep_going && st.pred_n < max_new && cur_pos < max_ctx - MAX_VERIFY) {
            if (req.is_cancelled && req.is_cancelled()) { st.cancelled = true; st.finish_reason = "cancelled"; break; }
            bool use_spec = dflash_enabled && !jsc.active() && !req.has_penalties() && !req.logprobs && (max_new - st.pred_n) >= 2;
            if (use_spec) {
                int32_t draft_ids[MAX_VERIFY];
                float q_probs[MAX_VERIFY][32];
                int32_t q_ids[MAX_VERIFY][32];
                int q_K[MAX_VERIFY];
                int max_d = std::min(std::min(df_cfg.block_size, VERIFY_CAP) - 1, max_new - st.pred_n - 1);
                auto td0 = std::chrono::steady_clock::now();
                int nd = dflash_draft(cur_tok, max_d, req, rng, draft_ids, q_probs, q_ids, q_K);
                df_draft_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - td0).count();
                if (nd > 0) {
                    int32_t ver_ids[MAX_VERIFY];
                    ver_ids[0] = cur_tok;
                    for (int i = 0; i < nd; ++i) ver_ids[i + 1] = draft_ids[i];
                    int vT = nd + 1;
                    int pos_before = cur_pos;
                    auto tv0 = std::chrono::steady_clock::now();
                    forward_verify_batch(ver_ids, vT);
                    df_verify_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tv0).count();
                    n_spec_steps++;

                    int accepted = 0;
                    int32_t next_tok = -1;
                    for (int i = 0; i < nd; ++i) {
                        if (req.temperature <= 1e-5f) {
                            int32_t target_tok = sample_from_slot(i, req, rng, jsc, false, gen_counts);
                            if (target_tok == draft_ids[i]) {
                                accepted++;
                                if (!emit_tok(draft_ids[i])) { keep_going = false; break; }
                            } else {
                                next_tok = target_tok;
                                break;
                            }
                        } else {
                            // Exact lossless speculative rejection sampling with matched top_k/min_p/top_p + residual max(0, p-q)
                            int32_t p_ids[32];
                            float p_probs[32];
                            int np = build_filtered_probs(h_topk_val + i * 32, h_topk_idx + i * 32, 32, req, p_ids, p_probs);
                            float p_d = 0.0f, q_d = 0.0f;
                            for (int k = 0; k < np; ++k) if (p_ids[k] == draft_ids[i]) { p_d = p_probs[k]; break; }
                            for (int k = 0; k < q_K[i]; ++k) if (q_ids[i][k] == draft_ids[i]) { q_d = q_probs[i][k]; break; }
                            std::uniform_real_distribution<float> u01(0.0f, 1.0f);
                            if (q_d > 0.0f && u01(rng) <= std::min(1.0f, p_d / q_d)) {
                                accepted++;
                                if (!emit_tok(draft_ids[i])) { keep_going = false; break; }
                            } else {
                                // Sample correction token from normalized residual max(0, p - q)
                                float res_p[32], res_sum = 0.0f;
                                for (int k = 0; k < np; ++k) {
                                    float qk = 0.0f;
                                    for (int j = 0; j < q_K[i]; ++j) if (q_ids[i][j] == p_ids[k]) { qk = q_probs[i][j]; break; }
                                    res_p[k] = std::max(0.0f, p_probs[k] - qk);
                                    res_sum += res_p[k];
                                }
                                if (res_sum > 1e-12f) {
                                    float u = u01(rng) * res_sum, acc = 0.0f;
                                    next_tok = p_ids[0];
                                    for (int k = 0; k < np; ++k) {
                                        acc += res_p[k];
                                        if (u <= acc) { next_tok = p_ids[k]; break; }
                                    }
                                } else {
                                    next_tok = sample_from_slot(i, req, rng, jsc, false, gen_counts);
                                }
                                break;
                            }
                        }
                    }
                    n_draft_tot += nd;
                    n_accept_tot += accepted;
                    int n_committed = accepted + 1; // anchor + accepted draft tokens
                    if (dflash_enabled) {
                        auto ti0 = std::chrono::steady_clock::now();
                        dflash_inject_ctx(pos_before, n_committed);
                        df_inject_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - ti0).count();
                    }
                    cur_pos = pos_before + n_committed;

                    if (!keep_going) break;
                    if (next_tok < 0) {
                        // All nd draft tokens accepted! Sample bonus token from slot nd!
                        next_tok = sample_from_slot(nd, req, rng, jsc, false, gen_counts);
                    }
                    cur_tok = next_tok;
                    keep_going = emit_tok(cur_tok);
                    continue;
                }
            }

            // Standard T=1 decode step (HIP-graphed!)
            forward_decode_t1(cur_tok);
            enforce_json = (jsc.active() && cstate == ChanState::IN_CONTENT);
            TokenLogprobInfo lp{};
            cur_tok = sample_from_slot(0, req, rng, jsc, enforce_json, gen_counts, req.logprobs ? &lp : nullptr);
            if (req.logprobs && cstate == ChanState::IN_CONTENT) st.logprobs.push_back(lp);
            keep_going = emit_tok(cur_tok);
        }

        if (!st.cancelled && !stop_filter.pending().empty()) {
            std::string rem = stop_filter.flush();
            if (!rem.empty()) {
                st.content += rem;
                if (on_delta) on_delta(rem, "");
            }
        }
        if (st.finish_reason.empty()) {
            st.finish_reason = (st.pred_n >= max_new) ? "length" : "stop";
        }
        st.pred_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        st.draft_n = n_draft_tot;
        st.draft_accepted = n_accept_tot;
        total_gen_tokens.fetch_add(uint64_t(st.pred_n), std::memory_order_relaxed);
        if (st.pred_ms > 0.0 && st.pred_n > 0) last_decode_tps = st.pred_n * 1000.0 / st.pred_ms;
        if (n_draft_tot > 0) last_draft_accept = double(n_accept_tot) / double(n_draft_tot);

        fprintf(stderr, "[helios-muse] prompt=%d (cached=%d) %.1f t/s (%.0fms) | gen=%d %.1f t/s (%.0fms) | dflash %d/%d (%.1f%%, steps=%d draft=%.0fms ver=%.0fms inj=%.0fms) | %s\n",
                st.prompt_n, st.cached_n,
                st.prompt_ms > 0 ? (st.prompt_n - st.cached_n) * 1000.0 / st.prompt_ms : 0.0, st.prompt_ms,
                st.pred_n, st.pred_ms > 0 ? st.pred_n * 1000.0 / st.pred_ms : 0.0, st.pred_ms,
                n_accept_tot, n_draft_tot, n_draft_tot > 0 ? 100.0 * n_accept_tot / n_draft_tot : 0.0,
                n_spec_steps, df_draft_ms, df_verify_ms, df_inject_ms,
                st.finish_reason.c_str());
        return st;
    }

    std::string memory_json() const {
        std::ostringstream o;
        o << "{\"arch\":\"muse-glimmer\",\"backend\":\"hip\",\"gpu_bytes\":" << total_gpu_bytes
          << ",\"ctx_pos\":" << cur_pos << ",\"max_ctx\":" << max_ctx
          << ",\"dflash\":" << (dflash_enabled ? "true" : "false")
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
