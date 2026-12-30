#pragma once
// ============================================================================
// Helios Native HIP Engine for NVIDIA Nemotron-Labs Dory 2.0 (4B Looped Hybrid)
// - Elastic Latent Recurrence: 14 Input + 24 Recurrent x k_loops (1..4) + 14 Output
//   (up to 124 virtual layers from 52 physical layers)
// - Precomputed Loop Conditioning (sinusoidal progress/budget -> eff_scale,
//   eff_beta, eff_gate, eff_adapter_gate, entry/exit seams -> ZERO runtime cond matmuls!)
// - Hybrid Mixers:
//     'M' = Rank-3 Gated DeltaProduct (GDP: sk=64, sv=32, hk=8, hv=96, m=3, d_conv=4)
//           Fused VQKZ + lossless HALO_Q8_0 AB, Fused Conv+SiLU+L2Norm,
//           Chunked WY WMMA Flash-GDP Prefill (C=16 -> 48 steps) + Register-Resident T=1 Decode
//     '*' = NoPE GQA Attention (24Q / 8KV, hd=128, NO RoPE)
//           FlashAttention-2 WMMA Prefill + Split-K Online-Softmax Decode (per_loop & last_loop)
//     '-' = ReLU^2 MLP (3072 -> 12288 -> 3072, fused ReLU^2 -> Q8_1 / tile128)
// - Dual Quantization Profiles:
//     HALO_Q8_0 (100% lossless Q8_0 + W8A8 WMMA) & HALO_Q4_1_128 (4.25 bpw + W4A8 128x128 WMMA)
// - Full 124-virtual-layer HIP Graph Capture for T=1 Decode (1 launch/token!)
// - Dynamic Loop Control (n_loops = 1..max_loops) & Exact Prefix Reuse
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
#include "muse_glimmer_hip.cuh"
#include "nemochonk_hip.cuh"
#include "tokenizer.hpp"
#include "server.hpp"
#include "sampling_utils.hpp"
#include "json_schema_constraint.hpp"

namespace halo {

#ifndef HELIOS_D2_HIP_CHECK
#define HELIOS_D2_HIP_CHECK(call) do { \
    hipError_t _e = (call); \
    if (_e != hipSuccess) { \
        fprintf(stderr, "[helios-dory2] HIP error %s:%d: %s\n", __FILE__, __LINE__, hipGetErrorString(_e)); \
        std::abort(); \
    } \
} while (0)
#endif

namespace dory2 {

// ============================================================================
// Pure CPU Conditioning Precomputation (exact match to dory2.cpp:178-226)
// ============================================================================
struct LinearF32Host {
    int in_dim = 0;
    int out_dim = 0;
    std::vector<float> w; // [out_dim, in_dim]
    std::vector<float> b; // [out_dim]

    std::vector<float> apply(const std::vector<float>& x) const {
        std::vector<float> y(size_t(out_dim), 0.0f);
        for (int o = 0; o < out_dim; ++o) {
            const float* wr = w.data() + size_t(o) * in_dim;
            double acc = b.empty() ? 0.0 : double(b[size_t(o)]);
            for (int i = 0; i < in_dim; ++i) acc += double(wr[i]) * double(x[size_t(i)]);
            y[size_t(o)] = float(acc);
        }
        return y;
    }
};

inline std::vector<float> compute_loop_condition_vec(
    float progress, float budget, int n_cond,
    const LinearF32Host& cond_up, const LinearF32Host& cond_down)
{
    const int half = n_cond / 2;
    std::vector<float> freq(static_cast<size_t>(half));
    const float k_step = -std::log(100.0f) / float(half);
    for (int i = 0; i < half; ++i) freq[size_t(i)] = std::exp(k_step * float(i));

    std::vector<float> emb(size_t(2 * n_cond));
    auto fill_embed = [&](float val, float* dst) {
        const float s = 100.0f * val;
        for (int i = 0; i < half; ++i) {
            float a = s * freq[size_t(i)];
            dst[i]        = std::cos(a);
            dst[half + i] = std::sin(a);
        }
    };
    fill_embed(progress, emb.data());
    fill_embed(budget,   emb.data() + n_cond);

    std::vector<float> h = cond_up.apply(emb);
    for (float& v : h) v = v / (1.0f + std::exp(-v)); // SiLU
    return cond_down.apply(h);
}

// ============================================================================
// Embedding Gather (supports HALO_Q8_0 and HALO_Q4_1)
// Grid: T, Block: 256.
// ============================================================================
__global__ void k_d2_gather_embd(
    const uint8_t* __restrict__ tok_embd, uint32_t type, size_t row_bytes,
    const int32_t* __restrict__ d_toks,
    float* __restrict__ out,
    int T, int D)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int32_t tok_id = d_toks[t];
    if (tok_id < 0) tok_id = 0;

    const uint8_t* row = tok_embd + size_t(tok_id) * row_bytes;
    int nb = D >> 5;
    float* dst = out + size_t(t) * D;

    if (type == GGML_HALO_Q8_0) {
        const int8_t* qs = reinterpret_cast<const int8_t*>(row);
        const __half* sc = reinterpret_cast<const __half*>(row + size_t(nb) * 32);
        for (int c = tid; c < D; c += 256) {
            dst[c] = __half2float(sc[c >> 5]) * float(qs[c]);
        }
    } else {
        const uint8_t* qs = row;
        const __half2* dm = reinterpret_cast<const __half2*>(row + size_t(nb) * 16);
        for (int c = tid; c < D; c += 256) {
            int b = c >> 5, j = c & 31;
            uint8_t qb = qs[(b << 4) + (j & 15)];
            int q = (j >= 16) ? (qb >> 4) : (qb & 0xF);
            float2 dmf = __half22float2(dm[b]);
            dst[c] = dmf.x * float(q) + dmf.y;
        }
    }
}

// ============================================================================
// Fused RMSNorm * eff_scale (+ optional eff_beta) + optional Q8_1 quantization!
// Computes: y = rms_norm(x, eps) * eff_scale + (eff_beta ? eff_beta : 0)
// Note: eff_scale already fuses attn_norm * (1 + loop_gamma(c))!
// Grid: T, Block: 256.
// ============================================================================
__global__ void k_d2_rmsnorm_cond_q8(
    const float* __restrict__ X,
    const float* __restrict__ eff_scale,
    const float* __restrict__ eff_beta,
    float* __restrict__ Y,
    block_q8_1_act* __restrict__ Yq,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    const float* xr = X + size_t(t) * D;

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
    float* yr = Y + size_t(t) * D;
    block_q8_1_act* qr = Yq ? (Yq + size_t(t) * nb) : nullptr;
    for (int b = wave; b < nb; b += 8) {
        int c = (b << 5) + lane;
        float v = xr[c] * inv * eff_scale[c];
        if (eff_beta) v += eff_beta[c];
        yr[c] = v;
        if (qr) store_q8_1_lane(qr[b], v, lane);
    }
}

// Fused Residual Add + Next Pre-Norm (+ optional Q8_1 for T=1 OR direct tile128 for T>1)!
// Computes:
//   if (prev_sub != nullptr): res[t, c] += prev_sub[t, c] * (prev_gate ? prev_gate[c] : 1)
//   Y[t, c] = rms_norm(res[t], eps) * next_scale[c] + (next_beta ? next_beta[c] : 0)
//   if (Yq != nullptr): store Q8_1 (T=1)
//   if (Yq8t != nullptr): store tile128 directly (T>1, eliminates separate quantize_tile128 pass!)
// Grid: T, Block: 256.
__global__ void k_d2_res_next_norm_q8(
    float* __restrict__ res,
    const float* __restrict__ prev_sub,
    const float* __restrict__ prev_gate,
    const float* __restrict__ next_scale,
    const float* __restrict__ next_beta,
    float* __restrict__ Y,
    block_q8_1_act* __restrict__ Yq,
    uint8_t* __restrict__ Yq8t,
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    float* rr = res + size_t(t) * D;
    const float* sr = prev_sub ? (prev_sub + size_t(t) * D) : nullptr;

    float ss = 0.0f;
    int D4 = D >> 2;
    float4* rr4 = reinterpret_cast<float4*>(rr);
    const float4* sr4 = reinterpret_cast<const float4*>(sr);
    const float4* pg4 = reinterpret_cast<const float4*>(prev_gate);
    for (int i = tid; i < D4; i += 256) {
        float4 r = rr4[i];
        if (sr4) {
            float4 s = sr4[i];
            if (pg4) {
                float4 g = pg4[i];
                r.x += s.x * g.x; r.y += s.y * g.y; r.z += s.z * g.z; r.w += s.w * g.w;
            } else {
                r.x += s.x; r.y += s.y; r.z += s.z; r.w += s.w;
            }
            rr4[i] = r;
        }
        ss += r.x * r.x + r.y * r.y + r.z * r.z + r.w * r.w;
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

    float* yr = Y + size_t(t) * D;
    if (Yq8t) {
        // Direct tile128 output: each warp handles 128-element kb blocks (4 floats/lane = 128 floats/warp!)
        int nb128 = D >> 7;
        int tt = t >> 4;
        int tl = t & 15;
        int q  = lane >> 2; // 0..7 (16-elem chunk within 128)
        int w4 = lane & 3;  // 0..3 (4-elem sub-chunk within 16)
        bool pad_tail = (t == T - 1) && ((T & 15) != 0);
        for (int kb = wave; kb < nb128; kb += 8) {
            int c0 = kb * 128 + lane * 4;
            float4 rv = *reinterpret_cast<const float4*>(rr + c0);
            float4 sc = *reinterpret_cast<const float4*>(next_scale + c0);
            float4 ov = make_float4(rv.x * inv * sc.x, rv.y * inv * sc.y, rv.z * inv * sc.z, rv.w * inv * sc.w);
            if (next_beta) {
                float4 bt = *reinterpret_cast<const float4*>(next_beta + c0);
                ov.x += bt.x; ov.y += bt.y; ov.z += bt.z; ov.w += bt.w;
            }
            *reinterpret_cast<float4*>(yr + c0) = ov;

            float mx = fmaxf(fmaxf(fabsf(ov.x), fabsf(ov.y)), fmaxf(fabsf(ov.z), fabsf(ov.w)));
            float sx = ov.x + ov.y + ov.z + ov.w;
            mx = __shfl(warp_max32(mx), 0, 32);
            sx = __shfl(warp_sum32(sx), 0, 32);
            float dx = mx * (1.0f / 127.0f);
            float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            int32_t pk = int(wmma_pack_i8x4(ov.x, ov.y, ov.z, ov.w, inv_d));

            uint8_t* tp = Yq8t + (size_t(tt) * nb128 + size_t(kb)) * 2176;
            reinterpret_cast<int32_t*>(tp)[(q * 16 + tl) * 4 + w4] = pk;
            if (lane == 0) {
                reinterpret_cast<float*>(tp + 2048)[tl] = dx;
                reinterpret_cast<float*>(tp + 2112)[tl] = sx;
                if (pad_tail) {
                    for (int pt = tl + 1; pt < 16; ++pt) {
                        reinterpret_cast<float*>(tp + 2048)[pt] = 0.0f;
                        reinterpret_cast<float*>(tp + 2112)[pt] = 0.0f;
                    }
                }
            }
        }
        return;
    }

    int nb = D >> 5;
    block_q8_1_act* qr = Yq ? (Yq + size_t(t) * nb) : nullptr;
    for (int b = wave; b < nb; b += 8) {
        int c = (b << 5) + lane;
        float v = rr[c] * inv * next_scale[c];
        if (next_beta) v += next_beta[c];
        yr[c] = v;
        if (qr) store_q8_1_lane(qr[b], v, lane);
    }
}

// High-Occupancy Fused T=1 Adapter Down + Gate (Grid: (R+3)/4 = 64 CTAs on 40 CUs, Block: 128)!
// 1 wave per row -> 4x more CTAs than 4row_t1 (eliminates 60% idle CUs!) + fuses * eff_adapter_gate!
template<bool IS_Q4_128>
__global__ void k_d2_adapter_down_gate_t1(
    const uint8_t* __restrict__ W, size_t w_rb,
    const block_q8_1_act* __restrict__ Xq,
    const float* __restrict__ agate,
    float* __restrict__ Y,
    int K, int R)
{
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int row  = blockIdx.x * 4 + wave;
    if (row >= R) return;

    const uint8_t* wrow = W + size_t(row) * w_rb;
    int nb32 = K >> 5;
    float acc = 0.0f;

    if constexpr (IS_Q4_128) {
        const uint8_t* qs = wrow;
        const __half2* dm = reinterpret_cast<const __half2*>(wrow + size_t(nb32) * 16);
        int nb128 = K >> 7;
        for (int b4 = lane; b4 < nb128 * 4; b4 += 32) {
            // b4 is a 32-elem block index 0..nb32-1
            const uint4 wq = reinterpret_cast<const uint4*>(qs)[b4];
            const block_q8_1_act& xb = Xq[b4];
            const int* xq = reinterpret_cast<const int*>(xb.qs);
            int dsum = 0;
            uint32_t words[4] = {wq.x, wq.y, wq.z, wq.w};
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                int lo = int(words[k] & 0x0F0F0F0Fu);
                int hi = int((words[k] >> 4) & 0x0F0F0F0Fu);
                dsum = __builtin_amdgcn_sudot4(false, lo, true, xq[k],     dsum, false);
                dsum = __builtin_amdgcn_sudot4(false, hi, true, xq[k + 4], dsum, false);
            }
            float2 dmf = __half22float2(dm[b4 >> 2]);
            acc = fmaf(dmf.x * xb.d, float(dsum), fmaf(dmf.y, xb.s, acc));
        }
    } else {
        const int8_t* qs = reinterpret_cast<const int8_t*>(wrow);
        const __half* sc = reinterpret_cast<const __half*>(wrow + size_t(nb32) * 32);
        for (int b = lane; b < nb32; b += 32) {
            const int* wq = reinterpret_cast<const int*>(qs + size_t(b) * 32);
            const block_q8_1_act& xb = Xq[b];
            const int* xq = reinterpret_cast<const int*>(xb.qs);
            int dsum = 0;
            #pragma unroll
            for (int k = 0; k < 8; ++k) {
                dsum = __builtin_amdgcn_sudot4(true, wq[k], true, xq[k], dsum, false);
            }
            acc = fmaf(__half2float(sc[b]) * xb.d, float(dsum), acc);
        }
    }

    acc = warp_sum32(acc);
    if (lane == 0) {
        Y[row] = acc * agate[row];
    }
}

// High-Occupancy Fused T=1 Adapter Up + Residual Add to d_norm + Q8_1 Quantize!
// Grid: D / 32 = 96 CTAs (1 CTA = 32 output rows = 1 Q8_1 block!), Block: 128 (4 waves x 8 rows/wave).
// Loads ENTIRE 256-float gated adapter vector (1 KB) into LDS -> ZERO d_adapt_o DRAM roundtrip & ZERO extra Q8 launch!
template<bool IS_Q4_128>
__global__ void k_d2_adapter_up_add_q8_t1(
    const uint8_t* __restrict__ W, size_t w_rb,
    const float* __restrict__ A,        // [256] (already gated!)
    float* __restrict__ norm_io,        // [3072] in-place += W @ A
    block_q8_1_act* __restrict__ norm_q8, // [96]
    int D)
{
    int cta  = blockIdx.x; // 0..95
    int tid  = threadIdx.x;
    int wave = tid >> 5;   // 0..3
    int lane = tid & 31;
    int r0   = cta * 32;
    if (r0 >= D) return;

    __shared__ float s_a[256];
    __shared__ float s_out[32];
    s_a[tid]       = A[tid];
    s_a[tid + 128] = A[tid + 128];
    __syncthreads();

    #pragma unroll
    for (int rr = 0; rr < 8; ++rr) {
        int r = r0 + wave * 8 + rr;
        const uint8_t* wrow = W + size_t(r) * w_rb;
        float acc = 0.0f;
        if constexpr (IS_Q4_128) {
            // K=256: 8 blocks of 32 = 128 bytes qs + 2 __half2 dm (at +128)
            const uint8_t* qs = wrow;
            const __half2* dm = reinterpret_cast<const __half2*>(wrow + 128);
            float2 dm0 = __half22float2(dm[0]);
            float2 dm1 = __half22float2(dm[1]);
            // lane 0..15 handles low nibbles (c = b*32 + lane), lane 16..31 handles high nibbles (c = b*32 + lane)
            int j_lo = lane & 15;
            bool hi  = (lane >= 16);
            #pragma unroll
            for (int b = 0; b < 4; ++b) {
                uint8_t qb = qs[b * 16 + j_lo];
                int q = hi ? (qb >> 4) : (qb & 0xF);
                acc = fmaf(dm0.x * float(q) + dm0.y, s_a[b * 32 + lane], acc);
            }
            #pragma unroll
            for (int b = 4; b < 8; ++b) {
                uint8_t qb = qs[b * 16 + j_lo];
                int q = hi ? (qb >> 4) : (qb & 0xF);
                acc = fmaf(dm1.x * float(q) + dm1.y, s_a[b * 32 + lane], acc);
            }
        } else {
            // K=256 HALO_Q8_0: 256 int8 + 8 __half scales (at +256)
            const int8_t* qs = reinterpret_cast<const int8_t*>(wrow);
            const __half* sc = reinterpret_cast<const __half*>(wrow + 256);
            #pragma unroll
            for (int b = 0; b < 8; ++b) {
                float d = __half2float(sc[b]);
                acc = fmaf(d * float(qs[b * 32 + lane]), s_a[b * 32 + lane], acc);
            }
        }
        acc = warp_sum32(acc);
        if (lane == 0) s_out[wave * 8 + rr] = acc;
    }
    __syncthreads();

    if (wave == 0) {
        int c = r0 + lane;
        float v = norm_io[c] + s_out[lane];
        norm_io[c] = v;
        store_q8_1_lane(norm_q8[cta], v, lane);
    }
}

// ============================================================================
// 128x128 W8A8 INT8-WMMA Prefill GEMM for Lossless HALO_Q8_0 x tile128 (T > 64)!
// Supports FUSED_RELU2_Q8T=true: applies ReLU^2 + quantizes directly to tile128 in epilogue
// -> COMPLETELY eliminates d_ffn_mid FP32 write (2.65 GB) + k_d2_relu2_to_q8_tile128 (2.65 GB)!
// Grid: dim3((N + 127) / 128, (T + 127) / 128), Block: 256 (8 waves).
// ============================================================================
template<bool FUSED_RELU2_Q8T = false>
__global__ void __launch_bounds__(256, 2) k_d2_gemm_q8_w8a8_128x128(
    const uint8_t* __restrict__ W, size_t w_rb,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    uint8_t* __restrict__ Y_q8t,
    int N, int T, int K)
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
    int wave_row = wave_id >> 1; // 0..3 (2 x 16 = 32 rows/wave)
    int wave_tok = wave_id & 1;  // 0..1 (4 x 16 = 64 toks/wave)

    int nb32  = K >> 5;
    int nb64  = K >> 6;
    int nb128 = K >> 7;
    size_t sc_off = size_t(nb32) * 32;

    __shared__ __attribute__((aligned(16))) union {
        struct {
            int32x4_t s_a[8][4][16];  // 8,192 B
            int32x4_t s_b[8][4][16];  // 8,192 B
            float     s_dw[8][2][16]; // 1,024 B
            float     s_dx[8][16];    //   512 B -> 17,920 B total!
        } st;
        float s_out[8][256];          // 8,192 B
        float s_tile[2][16][128];     // 16,384 B (for fused ReLU^2 -> tile128!)
    } sh;

    int w_r    = tid >> 1;
    int w_g    = tid & 1;
    int w_rs   = w_r >> 4;
    int w_rl   = w_r & 15;
    int w_sc   = ((w_rl & 1) << 3) | (w_rl >> 1);
    int r_abs  = bn + w_r;
    bool r_ok  = (r_abs < N);
    int r_clmp = r_ok ? r_abs : (N - 1);
    const uint8_t* w_row = W + size_t(r_clmp) * w_rb;

    int b_tile = wave_id;
    int n_tt   = (T + 15) >> 4;
    int tt_abs = (bt >> 4) + b_tile;
    bool t_ok  = (tt_abs < n_tt);
    int tt_cl  = t_ok ? tt_abs : (n_tt - 1);
    const uint8_t* b_base = X_q8 + size_t(tt_cl) * size_t(nb128) * 2176;

    int32x4_t r_a0, r_a1, r_b0, r_b1;
    float r_dw = 0.0f, r_dx = 0.0f;

    auto fetch_stage = [&](int ks64) {
        const int32x4_t* wp = reinterpret_cast<const int32x4_t*>(w_row + size_t(ks64) * 64 + size_t(w_g) * 32);
        r_a0 = wp[0];
        r_a1 = wp[1];
        r_dw = r_ok ? __half2float(reinterpret_cast<const __half*>(w_row + sc_off)[ks64 * 2 + w_g]) : 0.0f;

        const uint8_t* tp = b_base + size_t(ks64 >> 1) * 2176;
        int off_q = (ks64 & 1) * 64;
        r_b0 = reinterpret_cast<const int32x4_t*>(tp)[off_q + lane_id];
        r_b1 = reinterpret_cast<const int32x4_t*>(tp)[off_q + 32 + lane_id];
        if (half_id == 0) r_dx = t_ok ? reinterpret_cast<const float*>(tp + 2048)[sub_lane] : 0.0f;
    };

    auto commit_stage = [&]() {
        sh.st.s_a[w_rs][w_g * 2 + 0][w_rl] = r_a0;
        sh.st.s_a[w_rs][w_g * 2 + 1][w_rl] = r_a1;
        sh.st.s_dw[w_rs][w_g][w_sc] = r_dw;
        sh.st.s_b[b_tile][half_id][sub_lane]     = r_b0;
        sh.st.s_b[b_tile][2 + half_id][sub_lane] = r_b1;
        if (half_id == 0) sh.st.s_dx[b_tile][sub_lane] = r_dx;
    };

    float acc[2][4][8];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[i][j][l] = 0.0f;

    fetch_stage(0);
    for (int ks64 = 0; ks64 < nb64; ++ks64) {
        commit_stage();
        __syncthreads();
        if (ks64 + 1 < nb64) fetch_stage(ks64 + 1);
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int rs = wave_row * 2 + i;
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                int32x4_t a0 = sh.st.s_a[rs][g * 2 + 0][sub_lane];
                int32x4_t a1 = sh.st.s_a[rs][g * 2 + 1][sub_lane];
                float dw[8];
                #pragma unroll
                for (int l = 0; l < 8; ++l) dw[l] = sh.st.s_dw[rs][g][half_id * 8 + l];

                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int ts = wave_tok * 4 + j;
                    int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, sh.st.s_b[ts][g * 2 + 0][sub_lane], c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, sh.st.s_b[ts][g * 2 + 1][sub_lane], c, false);
                    float dx = sh.st.s_dx[ts][sub_lane];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        acc[i][j][l] = fmaf(dw[l] * dx, float(c[l]), acc[i][j][l]);
                    }
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    if constexpr (FUSED_RELU2_Q8T) {
        int kb = bn >> 7;
        int nb_out = N >> 7;
        int wt = tid >> 7;        // 0..1
        int tl = (tid >> 3) & 15; // 0..15
        int q  = tid & 7;         // 0..7
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int r_loc0 = (wave_row * 2 + i) * 16;
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    float v = acc[i][j][l];
                    sh.s_tile[wave_tok][sub_lane][r_loc0 + 2 * l + half_id] = (v > 0.0f) ? (v * v) : 0.0f;
                }
            }
            __syncthreads();
            int tt = (bt >> 4) + wt * 4 + j;
            if (tt < n_tt) {
                int tok = tt * 16 + tl;
                float f[16];
                float mx = 0.0f, sx = 0.0f;
                if (tok < T) {
                    const float4* sp = reinterpret_cast<const float4*>(&sh.s_tile[wt][tl][q * 16]);
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        float4 a = sp[k];
                        f[k * 4 + 0] = a.x; f[k * 4 + 1] = a.y; f[k * 4 + 2] = a.z; f[k * 4 + 3] = a.w;
                        mx = fmaxf(mx, fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)));
                        sx += a.x + a.y + a.z + a.w;
                    }
                } else {
                    #pragma unroll
                    for (int k = 0; k < 16; ++k) f[k] = 0.0f;
                }
                mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
                mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);
                mx = fmaxf(mx, wmma_xor_lane_f(mx, 4)); sx += wmma_xor_lane_f(sx, 4);
                float dx = mx * (1.0f / 127.0f);
                float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
                int32x4_t packed;
                packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
                packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
                packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
                packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));
                uint8_t* tp = Y_q8t + (size_t(tt) * nb_out + size_t(kb)) * 2176;
                reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
                if (q == 0) {
                    reinterpret_cast<float*>(tp + 2048)[tl] = dx;
                    reinterpret_cast<float*>(tp + 2112)[tl] = sx;
                }
            }
            __syncthreads();
        }
        return;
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
                ts_buf[sub_lane * 16 + 2 * l + half_id] = acc[i][j][l];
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

// 128x128 W4A8 INT8-WMMA Prefill GEMM with FUSED ReLU^2 -> Direct tile128 Output for ffn_up!
// Eliminates d_ffn_mid write (2.65 GB) + k_d2_relu2_to_q8_tile128 (2.65 GB + 53 launches)!
// Grid: dim3((N + 127) / 128, (T + 127) / 128), Block: 256.
__global__ void __launch_bounds__(256, 1) k_d2_gemm_q4_128_relu2_q8t_128x128(
    const uint8_t* __restrict__ W, size_t w_rb,
    const uint8_t* __restrict__ X_q8,
    uint8_t* __restrict__ Y_q8t,
    int N, int T, int K)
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
        float s_tile[2][16][128]; // 16,384 B <= sizeof(st)!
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

    int kb = bn >> 7;
    int nb_out = N >> 7;
    int wt = tid >> 7;
    int tl = (tid >> 3) & 15;
    int q  = tid & 7;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            int r_loc0 = (wave_row * 2 + i) * 16;
            #pragma unroll
            for (int l = 0; l < 8; ++l) {
                float v = acc[i][j][l];
                sh.s_tile[wave_tok][sub_lane][r_loc0 + 2 * l + half_id] = (v > 0.0f) ? (v * v) : 0.0f;
            }
        }
        __syncthreads();
        int tt = (bt >> 4) + wt * 4 + j;
        if (tt < n_tt) {
            int tok = tt * 16 + tl;
            float f[16];
            float mx = 0.0f, sx = 0.0f;
            if (tok < T) {
                const float4* sp = reinterpret_cast<const float4*>(&sh.s_tile[wt][tl][q * 16]);
                #pragma unroll
                for (int k = 0; k < 4; ++k) {
                    float4 a = sp[k];
                    f[k * 4 + 0] = a.x; f[k * 4 + 1] = a.y; f[k * 4 + 2] = a.z; f[k * 4 + 3] = a.w;
                    mx = fmaxf(mx, fmaxf(fmaxf(a.x, a.y), fmaxf(a.z, a.w)));
                    sx += a.x + a.y + a.z + a.w;
                }
            } else {
                #pragma unroll
                for (int k = 0; k < 16; ++k) f[k] = 0.0f;
            }
            mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
            mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);
            mx = fmaxf(mx, wmma_xor_lane_f(mx, 4)); sx += wmma_xor_lane_f(sx, 4);
            float dx = mx * (1.0f / 127.0f);
            float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
            int32x4_t packed;
            packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
            packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
            packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
            packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));
            uint8_t* tp = Y_q8t + (size_t(tt) * nb_out + size_t(kb)) * 2176;
            reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
            if (q == 0) {
                reinterpret_cast<float*>(tp + 2048)[tl] = dx;
                reinterpret_cast<float*>(tp + 2112)[tl] = sx;
            }
        }
        __syncthreads();
    }
}

// Multiply [T, R] by gate[R] + optional Q8_1 (T=1) or tile128 (T>1, R must be mult of 128)!
// For T=1: Grid: 1, Block: 256 (R=256 -> 8 warps = 8 Q8_1 blocks!).
__global__ void k_d2_adapter_gate_q8_t1(
    float* __restrict__ A,
    const float* __restrict__ gate,
    block_q8_1_act* __restrict__ Aq,
    int R)
{
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb = R >> 5;
    for (int b = wave; b < nb; b += 8) {
        int c = (b << 5) + lane;
        float v = A[c] * gate[c];
        A[c] = v;
        if (Aq) store_q8_1_lane(Aq[b], v, lane);
    }
}

// Prefill fused adapter_mid * gate -> direct tile128 Q8 activation!
// Grid: dim3(R / 128, (T + 15) / 16), Block: 128.
__global__ void k_d2_adapter_gate_to_q8_tile128(
    const float* __restrict__ A,
    const float* __restrict__ gate,
    uint8_t* __restrict__ out,
    int T, int R)
{
    int tid = threadIdx.x;
    int tt  = blockIdx.y;
    int kb  = blockIdx.x;
    int nb  = R >> 7;
    if (kb >= nb) return;

    int tl = tid >> 3;
    int q  = tid & 7;
    int tok = tt * 16 + tl;
    int k0  = kb * 128 + q * 16;

    float f[16];
    float mx = 0.0f, sx = 0.0f;
    if (tok < T) {
        const float4* ap = reinterpret_cast<const float4*>(A + size_t(tok) * R + k0);
        const float4* gp = reinterpret_cast<const float4*>(gate + k0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 a = ap[i], g = gp[i];
            f[i * 4 + 0] = a.x * g.x;
            f[i * 4 + 1] = a.y * g.y;
            f[i * 4 + 2] = a.z * g.z;
            f[i * 4 + 3] = a.w * g.w;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            mx = fmaxf(mx, fabsf(f[i]));
            sx += f[i];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }

    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 4)); sx += wmma_xor_lane_f(sx, 4);

    float dx = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));

    uint8_t* tp = out + (size_t(tt) * nb + size_t(kb)) * 2176;
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + 2048)[tl] = dx;
        reinterpret_cast<float*>(tp + 2112)[tl] = sx;
    }
}

// Fused cur += add_in + Q8_1 quantization (T=1)!
// Grid: T, Block: 256.
__global__ void k_d2_add_inplace_q8(
    float* __restrict__ cur,
    const float* __restrict__ add_in,
    block_q8_1_act* __restrict__ cur_q8,
    int T, int D)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int nb = D >> 5;
    float* cr = cur + size_t(t) * D;
    const float* ar = add_in + size_t(t) * D;
    block_q8_1_act* qr = cur_q8 ? (cur_q8 + size_t(t) * nb) : nullptr;
    for (int b = wave; b < nb; b += 8) {
        int c = (b << 5) + lane;
        float v = cr[c] + ar[c];
        cr[c] = v;
        if (qr) store_q8_1_lane(qr[b], v, lane);
    }
}

// Prefill fused cur += add_in -> direct tile128 Q8 activation (eliminates extra quantize)!
// Grid: dim3(D / 128, (T + 15) / 16), Block: 128.
__global__ void k_d2_add_to_q8_tile128(
    float* __restrict__ cur,
    const float* __restrict__ add_in,
    uint8_t* __restrict__ out,
    int T, int D)
{
    int tid = threadIdx.x;
    int tt  = blockIdx.y;
    int kb  = blockIdx.x;
    int nb  = D >> 7;
    if (kb >= nb) return;

    int tl = tid >> 3;
    int q  = tid & 7;
    int tok = tt * 16 + tl;
    int k0  = kb * 128 + q * 16;

    float f[16];
    float mx = 0.0f, sx = 0.0f;
    if (tok < T) {
        float4* cp = reinterpret_cast<float4*>(cur + size_t(tok) * D + k0);
        const float4* ap = reinterpret_cast<const float4*>(add_in + size_t(tok) * D + k0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 c = cp[i], a = ap[i];
            float4 s = make_float4(c.x + a.x, c.y + a.y, c.z + a.z, c.w + a.w);
            cp[i] = s;
            f[i * 4 + 0] = s.x; f[i * 4 + 1] = s.y; f[i * 4 + 2] = s.z; f[i * 4 + 3] = s.w;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            mx = fmaxf(mx, fabsf(f[i]));
            sx += f[i];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }

    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 4)); sx += wmma_xor_lane_f(sx, 4);

    float dx = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));

    uint8_t* tp = out + (size_t(tt) * nb + size_t(kb)) * 2176;
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + 2048)[tl] = dx;
        reinterpret_cast<float*>(tp + 2112)[tl] = sx;
    }
}

// Fused residual += sub_out * (eff_gate ? eff_gate : 1)!
// Grid: (T * D + 255) / 256, Block: 256.
__global__ void k_d2_gate_res_add(
    float* __restrict__ res,
    const float* __restrict__ sub_out,
    const float* __restrict__ eff_gate,
    int T, int D)
{
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(T) * D;
    if (idx >= total) return;
    float v = sub_out[idx];
    if (eff_gate) v *= eff_gate[idx % size_t(D)];
    res[idx] += v;
}

// ============================================================================
// ReLU^2 Activation Kernels (T=1 -> Q8_1, Prefill -> direct tile128 Q8!)
// ============================================================================
__global__ void k_d2_relu2_q8(
    const float* __restrict__ X,
    block_q8_1_act* __restrict__ Yq,
    int T, int FF)
{
    int t = blockIdx.y;
    int b = blockIdx.x * 8 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int nb = FF >> 5;
    if (t >= T || b >= nb) return;
    float x = X[size_t(t) * FF + (b << 5) + lane];
    float v = (x > 0.0f) ? (x * x) : 0.0f;
    store_q8_1_lane(Yq[size_t(t) * nb + b], v, lane);
}

// Grid: dim3(FF / 128, (T + 15) / 16), Block: 128.
__global__ void k_d2_relu2_to_q8_tile128(
    const float* __restrict__ X,
    uint8_t* __restrict__ out,
    int T, int FF)
{
    int tid = threadIdx.x;
    int tt  = blockIdx.y;
    int kb  = blockIdx.x;
    int nb  = FF >> 7;
    if (kb >= nb) return;

    int tl = tid >> 3;
    int q  = tid & 7;
    int tok = tt * 16 + tl;
    int k0  = kb * 128 + q * 16;

    float f[16];
    float mx = 0.0f, sx = 0.0f;
    if (tok < T) {
        const float4* xp = reinterpret_cast<const float4*>(X + size_t(tok) * FF + k0);
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float4 a = xp[i];
            f[i * 4 + 0] = (a.x > 0.0f) ? (a.x * a.x) : 0.0f;
            f[i * 4 + 1] = (a.y > 0.0f) ? (a.y * a.y) : 0.0f;
            f[i * 4 + 2] = (a.z > 0.0f) ? (a.z * a.z) : 0.0f;
            f[i * 4 + 3] = (a.w > 0.0f) ? (a.w * a.w) : 0.0f;
        }
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            mx = fmaxf(mx, f[i]);
            sx += f[i];
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }

    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 4)); sx += wmma_xor_lane_f(sx, 4);

    float dx = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));

    uint8_t* tp = out + (size_t(tt) * nb + size_t(kb)) * 2176;
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + 2048)[tl] = dx;
        reinterpret_cast<float*>(tp + 2112)[tl] = sx;
    }
}

// ============================================================================
// Elastic Recurrence Loop Entry & Exit Seams (exact match to dory2.cpp:207-226)
// ============================================================================
// Entry:
//   loop_input = state + input_h
//   if (k == 0): cur = loop_input
//   if (k > 0):  cur = rmsnorm(loop_input, eps) * entry_scale + entry_beta + (input_mix ? input_h * input_mix : 0)
// Grid: T, Block: 256.
__global__ void k_d2_loop_entry(
    const float* __restrict__ state,
    const float* __restrict__ input_h,
    float* __restrict__ loop_input,
    float* __restrict__ cur,
    const float* __restrict__ entry_scale, // nullptr if k == 0; else entry_norm * (1 + entry_gamma(c))
    const float* __restrict__ entry_beta,
    const float* __restrict__ input_mix,   // nullptr if !input_mixing or k == 0
    int T, int D, float eps)
{
    int t = blockIdx.x;
    if (t >= T) return;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;

    const float* sr = state   + size_t(t) * D;
    const float* ir = input_h + size_t(t) * D;
    float* lr       = loop_input + size_t(t) * D;
    float* cr       = cur        + size_t(t) * D;

    if (!entry_scale) {
        for (int c = tid; c < D; c += 256) {
            float v = sr[c] + ir[c];
            lr[c] = v;
            cr[c] = v;
        }
        return;
    }

    float ss = 0.0f;
    for (int c = tid; c < D; c += 256) {
        float v = sr[c] + ir[c];
        lr[c] = v;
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

    for (int c = tid; c < D; c += 256) {
        float y = lr[c] * inv * entry_scale[c] + entry_beta[c];
        if (input_mix) y += ir[c] * input_mix[c];
        cr[c] = y;
    }
}

// Exit seam:
//   beta = sigmoid(su_out + su_bias) * alpha
//   state = state + (beta * exit_gate) * (cur - state)
// Grid: (T * D + 255) / 256, Block: 256.
__global__ void k_d2_loop_exit(
    float* __restrict__ state,
    const float* __restrict__ cur,
    const float* __restrict__ su_out,
    const float* __restrict__ su_bias,
    const float* __restrict__ alpha,
    const float* __restrict__ exit_gate,
    int T, int D)
{
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    size_t total = size_t(T) * D;
    if (idx >= total) return;
    int d = int(idx % size_t(D));
    float su = su_out[idx] + su_bias[d];
    float sig = 1.0f / (1.0f + expf(-su));
    float beta = sig * alpha[d];
    float st = state[idx];
    float new_st = st + beta * (cur[idx] - st);
    state[idx] = st + (new_st - st) * exit_gate[d];
}

// ============================================================================
// Rank-3 Gated DeltaProduct (GDP) Kernels for Dory 2.0
// Fixed Dory2 geometry: sk=64, sv=32, hk=8, hv=96 (hv/hk=12), m=3, d_conv=4
// Fused VQKZ stride = 14336: V[0..9216), K[9216..10752), Q[10752..11264), Z[11264..14336)
// Conv channels cd = 11264 = 176 vectors of 64 floats (0..143 = V, 144..175 = K & Q!)
// ============================================================================

// Single-token (or small T) Fused Conv1D (k=4) + SiLU + L2-Norm(K, Q)!
// Grid: 44 (44 x 4 warps = 176 vectors of 64 floats), Block: 128 (4 warps x 32 lanes, 2 floats/lane).
__global__ void k_d2_gdp_conv_silu_l2_small(
    const float* __restrict__ vqkz,     // [T, 14336]
    const float* __restrict__ conv_w,   // [11264, 4]
    float* __restrict__ conv_state,     // [3, 11264]
    float* __restrict__ mixed_out,      // [T, 11264]
    int T)
{
    constexpr int CD = 11264;
    constexpr int VQKZ_STRIDE = 14336;
    int wave = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int vec  = blockIdx.x * 4 + wave; // 0..175
    if (vec >= 176) return;

    int c0 = vec * 64 + lane * 2;
    int c1 = c0 + 1;

    float4 w0 = *reinterpret_cast<const float4*>(conv_w + size_t(c0) * 4);
    float4 w1 = *reinterpret_cast<const float4*>(conv_w + size_t(c1) * 4);

    float s0_0 = conv_state[0 * size_t(CD) + c0], s0_1 = conv_state[0 * size_t(CD) + c1];
    float s1_0 = conv_state[1 * size_t(CD) + c0], s1_1 = conv_state[1 * size_t(CD) + c1];
    float s2_0 = conv_state[2 * size_t(CD) + c0], s2_1 = conv_state[2 * size_t(CD) + c1];

    bool do_l2 = (vec >= 144); // K (144..167) and Q (168..175)

    for (int t = 0; t < T; ++t) {
        const float* xr = vqkz + size_t(t) * VQKZ_STRIDE;
        float x0 = xr[c0], x1 = xr[c1];
        float a0 = w0.x * s0_0 + w0.y * s1_0 + w0.z * s2_0 + w0.w * x0;
        float a1 = w1.x * s0_1 + w1.y * s1_1 + w1.z * s2_1 + w1.w * x1;
        s0_0 = s1_0; s1_0 = s2_0; s2_0 = x0;
        s0_1 = s1_1; s1_1 = s2_1; s2_1 = x1;

        a0 = a0 / (1.0f + expf(-a0));
        a1 = a1 / (1.0f + expf(-a1));

        if (do_l2) {
            float ss = __shfl(warp_sum32(a0 * a0 + a1 * a1), 0, 32);
            float inv = rsqrtf(ss + 1e-6f);
            a0 *= inv;
            a1 *= inv;
        }
        float* dst = mixed_out + size_t(t) * CD;
        dst[c0] = a0;
        dst[c1] = a1;
    }

    conv_state[0 * size_t(CD) + c0] = s0_0; conv_state[0 * size_t(CD) + c1] = s0_1;
    conv_state[1 * size_t(CD) + c0] = s1_0; conv_state[1 * size_t(CD) + c1] = s1_1;
    conv_state[2 * size_t(CD) + c0] = s2_0; conv_state[2 * size_t(CD) + c1] = s2_1;
}

// 16-Token Register-Sliding Prefill Conv1D (k=4) + SiLU + L2-Norm(K, Q) -> FP16 mixed [T, 11264]!
// Vectorized float4 loads: 16 lanes per 64-float vector (2 vectors/wave -> 8 vectors/CTA)!
// Grid: dim3(22, (T + 15) / 16), Block: 128 (4 warps x 2 half-warps = 8 vectors/CTA, 22*8 = 176!).
__global__ void k_d2_gdp_conv_silu_l2_prefill(
    const float* __restrict__ vqkz,       // [T, 14336]
    const float* __restrict__ conv_w,     // [11264, 4]
    const float* __restrict__ conv_state, // [3, 11264]
    __half* __restrict__ mixed_fp16,      // [T, 11264]
    int T)
{
    constexpr int CD = 11264;
    constexpr int VQKZ_STRIDE = 14336;
    int hwave = threadIdx.x >> 4;         // 0..7 (half-warp of 16 lanes = 64 floats!)
    int hlane = threadIdx.x & 15;         // 0..15 (4 floats/lane!)
    int vec   = blockIdx.x * 8 + hwave;   // 0..175
    int t0    = blockIdx.y * 16;
    if (vec >= 176 || t0 >= T) return;

    int c0 = vec * 64 + hlane * 4;
    const float4* cw = reinterpret_cast<const float4*>(conv_w + size_t(c0) * 4);
    float4 w0 = cw[0], w1 = cw[1], w2 = cw[2], w3 = cw[3];

    auto ld4 = [&](int tok) -> float4 {
        if (tok >= 0) {
            return *reinterpret_cast<const float4*>(vqkz + size_t(tok) * VQKZ_STRIDE + c0);
        }
        return *reinterpret_cast<const float4*>(conv_state + size_t(tok + 3) * CD + c0);
    };

    float4 x0 = ld4(t0 - 3);
    float4 x1 = ld4(t0 - 2);
    float4 x2 = ld4(t0 - 1);
    bool do_l2 = (vec >= 144);

    int t_end = min(T, t0 + 16);
    for (int t = t0; t < t_end; ++t) {
        float4 x3 = *reinterpret_cast<const float4*>(vqkz + size_t(t) * VQKZ_STRIDE + c0);
        float a0 = w0.x * x0.x + w0.y * x1.x + w0.z * x2.x + w0.w * x3.x;
        float a1 = w1.x * x0.y + w1.y * x1.y + w1.z * x2.y + w1.w * x3.y;
        float a2 = w2.x * x0.z + w2.y * x1.z + w2.z * x2.z + w2.w * x3.z;
        float a3 = w3.x * x0.w + w3.y * x1.w + w3.z * x2.w + w3.w * x3.w;
        x0 = x1; x1 = x2; x2 = x3;

        a0 = a0 / (1.0f + __expf(-a0));
        a1 = a1 / (1.0f + __expf(-a1));
        a2 = a2 / (1.0f + __expf(-a2));
        a3 = a3 / (1.0f + __expf(-a3));

        if (do_l2) {
            float ss = a0 * a0 + a1 * a1 + a2 * a2 + a3 * a3;
            ss += wmma_xor_lane_f(ss, 1);
            ss += wmma_xor_lane_f(ss, 2);
            ss += wmma_xor_lane_f(ss, 4);
            ss += wmma_xor_lane_f(ss, 8);
            float inv = rsqrtf(ss + 1e-6f);
            a0 *= inv; a1 *= inv; a2 *= inv; a3 *= inv;
        }
        uint2 u2;
        __half2 h0 = __floats2half2_rn(a0, a1);
        __half2 h1 = __floats2half2_rn(a2, a3);
        memcpy(&u2.x, &h0, 4);
        memcpy(&u2.y, &h1, 4);
        *reinterpret_cast<uint2*>(mixed_fp16 + size_t(t) * CD + c0) = u2;
    }
}

// Update conv_state [3, 11264] after prefill of T >= 3 tokens
// Grid: (11264 / 4 + 255) / 256, Block: 256.
__global__ void k_d2_gdp_conv_state_update(
    const float* __restrict__ vqkz, float* __restrict__ conv_state, int T)
{
    constexpr int CD = 11264;
    constexpr int VQKZ_STRIDE = 14336;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    if (i4 >= (CD >> 2)) return;
    int c = i4 * 4;
    if (T >= 3) {
        *reinterpret_cast<float4*>(conv_state + 0 * size_t(CD) + c) =
            *reinterpret_cast<const float4*>(vqkz + size_t(T - 3) * VQKZ_STRIDE + c);
        *reinterpret_cast<float4*>(conv_state + 1 * size_t(CD) + c) =
            *reinterpret_cast<const float4*>(vqkz + size_t(T - 2) * VQKZ_STRIDE + c);
        *reinterpret_cast<float4*>(conv_state + 2 * size_t(CD) + c) =
            *reinterpret_cast<const float4*>(vqkz + size_t(T - 1) * VQKZ_STRIDE + c);
    } else if (T == 2) {
        float4 prev2 = *reinterpret_cast<const float4*>(conv_state + 2 * size_t(CD) + c);
        *reinterpret_cast<float4*>(conv_state + 0 * size_t(CD) + c) = prev2;
        *reinterpret_cast<float4*>(conv_state + 1 * size_t(CD) + c) =
            *reinterpret_cast<const float4*>(vqkz + 0 * size_t(VQKZ_STRIDE) + c);
        *reinterpret_cast<float4*>(conv_state + 2 * size_t(CD) + c) =
            *reinterpret_cast<const float4*>(vqkz + 1 * size_t(VQKZ_STRIDE) + c);
    } else if (T == 1) {
        float4 prev1 = *reinterpret_cast<const float4*>(conv_state + 1 * size_t(CD) + c);
        float4 prev2 = *reinterpret_cast<const float4*>(conv_state + 2 * size_t(CD) + c);
        *reinterpret_cast<float4*>(conv_state + 0 * size_t(CD) + c) = prev1;
        *reinterpret_cast<float4*>(conv_state + 1 * size_t(CD) + c) = prev2;
        *reinterpret_cast<float4*>(conv_state + 2 * size_t(CD) + c) =
            *reinterpret_cast<const float4*>(vqkz + c);
    }
}

// Register-Resident Rank-3 GDP Recurrent Kernel (1-CTA-per-head = 96 CTAs, 8 waves x 4 rows/wave = 32 rows!)
// Loads K[3], Q, alpha, beta[3] ONCE per head instead of 4x!
// Grid: dim3(96, 1), Block: 256.
template<bool FROM_FP16 = false>
__global__ void k_d2_gdp_recurrent(
    const void* __restrict__ mixed_ptr,   // [T, 11264] (float or __half)
    const float* __restrict__ vqkz_raw,   // [T, 14336] (for z at offset 11264)
    const float* __restrict__ alpha_raw,  // [T, 96] (stride = a_stride)
    const float* __restrict__ beta_raw,   // [T, 288] (stride = b_stride)
    int a_stride, int b_stride,
    const float* __restrict__ ssm_a,      // [96]
    const float* __restrict__ ssm_dt_b,   // [96]
    float* __restrict__ state,            // [96, 32, 64]
    float* __restrict__ out_gated,        // [T, 3072] (out * silu(z))
    int T)
{
    int head = blockIdx.x;                // 0..95
    int wave = threadIdx.x >> 5;          // 0..7
    int lane = threadIdx.x & 31;          // 0..31
    if (head >= 96) return;

    int hk = head / 12;                   // 0..7
    int j0 = wave * 4;                    // 4 rows/wave -> 32 rows/CTA!
    float2 sv[4];
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        sv[u] = *reinterpret_cast<const float2*>(state + (size_t(head) * 32 + j0 + u) * 64 + lane * 2);
    }

    float a_h  = ssm_a[head];
    float dt_b = ssm_dt_b[head];
    constexpr float Q_SCALE = 0.125f;     // 1 / sqrt(64)
    constexpr int CD = 11264;
    constexpr int VQKZ_STRIDE = 14336;

    auto ld_m2 = [&](int t, int off) -> float2 {
        if constexpr (FROM_FP16) {
            const __half* p = reinterpret_cast<const __half*>(mixed_ptr) + size_t(t) * CD + off;
            return __half22float2(*reinterpret_cast<const __half2*>(p));
        } else {
            const float* p = reinterpret_cast<const float*>(mixed_ptr) + size_t(t) * CD + off;
            return *reinterpret_cast<const float2*>(p);
        }
    };
    auto ld_m4 = [&](int t, int off) -> float4 {
        if constexpr (FROM_FP16) {
            const uint2 u2 = *reinterpret_cast<const uint2*>(reinterpret_cast<const __half*>(mixed_ptr) + size_t(t) * CD + off);
            __half2 h0, h1;
            memcpy(&h0, &u2.x, 4); memcpy(&h1, &u2.y, 4);
            float2 f0 = __half22float2(h0), f1 = __half22float2(h1);
            return make_float4(f0.x, f0.y, f1.x, f1.y);
        } else {
            return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(mixed_ptr) + size_t(t) * CD + off);
        }
    };

    for (int t = 0; t < T; ++t) {
        float z_a = alpha_raw[size_t(t) * a_stride + head] + dt_b;
        float sp  = (z_a > 20.0f) ? z_a : log1pf(expf(z_a));
        float dec = expf(sp * a_h);
        #pragma unroll
        for (int u = 0; u < 4; ++u) { sv[u].x *= dec; sv[u].y *= dec; }

        #pragma unroll
        for (int r = 0; r < 3; ++r) {
            float2 kv = ld_m2(t, 9216 + r * 512 + hk * 64 + lane * 2);
            float4 vv = ld_m4(t, r * 3072 + head * 32 + j0);
            float v_arr[4] = {vv.x, vv.y, vv.z, vv.w};
            float b_raw = beta_raw[size_t(t) * b_stride + r * 96 + head];
            float beta  = 1.0f / (1.0f + expf(-b_raw));
            #pragma unroll
            for (int u = 0; u < 4; ++u) {
                float pred = __shfl(warp_sum32(sv[u].x * kv.x + sv[u].y * kv.y), 0, 32);
                float delta = (v_arr[u] - pred) * beta;
                sv[u].x += delta * kv.x;
                sv[u].y += delta * kv.y;
            }
        }

        float2 qv = ld_m2(t, 10752 + hk * 64 + lane * 2);
        float dots[4];
        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            dots[u] = warp_sum32(sv[u].x * qv.x + sv[u].y * qv.y);
        }
        if (lane == 0) {
            float4 zv = *reinterpret_cast<const float4*>(vqkz_raw + size_t(t) * VQKZ_STRIDE + 11264 + head * 32 + j0);
            float4 ov;
            ov.x = (dots[0] * Q_SCALE) * (zv.x / (1.0f + expf(-zv.x)));
            ov.y = (dots[1] * Q_SCALE) * (zv.y / (1.0f + expf(-zv.y)));
            ov.z = (dots[2] * Q_SCALE) * (zv.z / (1.0f + expf(-zv.z)));
            ov.w = (dots[3] * Q_SCALE) * (zv.w / (1.0f + expf(-zv.w)));
            *reinterpret_cast<float4*>(out_gated + size_t(t) * 3072 + head * 32 + j0) = ov;
        }
    }
    #pragma unroll
    for (int u = 0; u < 4; ++u) {
        *reinterpret_cast<float2*>(state + (size_t(head) * 32 + j0 + u) * 64 + lane * 2) = sv[u];
    }
}

// ============================================================================
// Shared-Key-Head Chunked WY WMMA Flash-GDP for Dory 2.0 (C=16 -> 48 steps!)
// Exploits hk=8, hv=96 (12 value heads share K & Q!):
//   Phase 0 (8*n_chunks CTAs): computes KK = K@K^T & QK_raw = Q@K^T ONCE per key head (12x less work!)
//   Phase 1 (96*n_chunks CTAs): reads shared KK/QK_raw, inverts A, computes U, W, QK, G (NO Kdec/Qdec writes!)
//   Phase 2 (96 CTAs): reads shared mixed_fp16 directly (12-way L2/MALL hit!), scales on-the-fly -> 5.6 GB saved!
// ============================================================================
__global__ void __launch_bounds__(128, 3) k_d2_gdp_wy_phase0_kk(
    const __half* __restrict__ mixed_fp16, // [T, 11264]
    float* __restrict__ wy_KK,             // [8 * n_chunks, 48, 48] (FP32 for exact parity!)
    float* __restrict__ wy_QKraw,          // [8 * n_chunks, 16, 48]
    int n_chunks)
{
    constexpr int CD = 11264;
    int hk   = blockIdx.x; // 0..7
    int ch   = blockIdx.y;
    int kcid = hk * n_chunks + ch;
    int t0   = ch * 16;

    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int ln15 = lane & 15;
    int hi   = lane >> 4;

    __shared__ __half sK[48][72]; // 6,912 B
    __shared__ __half sQ[16][72]; // 2,304 B -> 9.2 KB total (4 blocks/CU!)

    for (int idx = tid; idx < 48 * 32; idx += 128) {
        int s = idx >> 5, d2 = (idx & 31) * 2;
        int tau = s / 3, r = s % 3;
        *reinterpret_cast<__half2*>(&sK[s][d2]) = *reinterpret_cast<const __half2*>(
            mixed_fp16 + size_t(t0 + tau) * CD + 9216 + r * 512 + hk * 64 + d2);
    }
    for (int idx = tid; idx < 16 * 32; idx += 128) {
        int tau = idx >> 5, d2 = (idx & 31) * 2;
        *reinterpret_cast<__half2*>(&sQ[tau][d2]) = *reinterpret_cast<const __half2*>(
            mixed_fp16 + size_t(t0 + tau) * CD + 10752 + hk * 64 + d2);
    }
    __syncthreads();

    static constexpr int tile_i[6] = {0, 1, 1, 2, 2, 2};
    static constexpr int tile_j[6] = {0, 0, 1, 0, 1, 2};
    float* kk_dst = wy_KK    + size_t(kcid) * (48 * 48);
    float* qk_dst = wy_QKraw + size_t(kcid) * (16 * 48);

    for (int tk = wave; tk < 9; tk += 4) {
        if (tk < 6) {
            int ti = tile_i[tk], tj = tile_j[tk];
            f32x8 c = {};
            #pragma unroll
            for (int dk = 0; dk < 64; dk += 16) {
                f16x16 a = lds_load_f16x16(&sK[ti * 16 + ln15][dk]);
                f16x16 b = lds_load_f16x16(&sK[tj * 16 + ln15][dk]);
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                kk_dst[(ti * 16 + i * 2 + hi) * 48 + tj * 16 + ln15] = c[i];
            }
        } else {
            int tj = tk - 6;
            f32x8 c = {};
            #pragma unroll
            for (int dk = 0; dk < 64; dk += 16) {
                f16x16 a = lds_load_f16x16(&sQ[ln15][dk]);
                f16x16 b = lds_load_f16x16(&sK[tj * 16 + ln15][dk]);
                c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
            }
            int col = tj * 16 + ln15;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tau = i * 2 + hi;
                qk_dst[tau * 48 + col] = (col <= 3 * tau + 2) ? c[i] : 0.0f;
            }
        }
    }
}

__global__ void __launch_bounds__(128, 2) k_d2_gdp_wy_phase1(
    const __half* __restrict__ mixed_fp16, // [T, 11264]
    const float* __restrict__ wy_KK,       // [8 * n_chunks, 48, 48]
    const float* __restrict__ wy_QKraw,    // [8 * n_chunks, 16, 48]
    const float* __restrict__ alpha_raw,   // [T, 96]
    const float* __restrict__ beta_raw,    // [T, 288]
    const float* __restrict__ ssm_a,       // [96]
    const float* __restrict__ ssm_dt_b,    // [96]
    __half* __restrict__ wy_U,             // [96 * n_chunks, 48, 32]
    __half* __restrict__ wy_W,             // [96 * n_chunks, 48, 64]
    __half* __restrict__ wy_QK,            // [96 * n_chunks, 16, 48]
    float* __restrict__ wy_G,              // [96 * n_chunks, 16] (cumsum G[0..15]!)
    int n_chunks)
{
    constexpr int CD = 11264;
    int head = blockIdx.x;
    int hk   = head / 12;
    int ch   = blockIdx.y;
    int cid  = head * n_chunks + ch;
    int kcid = hk * n_chunks + ch;
    int t0   = ch * 16;

    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int ln15 = lane & 15;
    int hi   = lane >> 4;

    __shared__ float  s_g[16], s_G[16], s_beta[48], s_w_sc[48], s_row[48];
    __shared__ __half sA_h[48][56];
    __shared__ union {
        float  sA[48][48];
        __half sVT[64][56];
    } u;

    if (tid < 16) {
        float a_h  = ssm_a[head];
        float dt_b = ssm_dt_b[head];
        float z = alpha_raw[size_t(t0 + tid) * 96 + head] + dt_b;
        float sp = (z > 20.0f) ? z : log1pf(__expf(z));
        s_g[tid] = sp * a_h;
    }
    if (tid < 48) {
        int tau = tid / 3, r = tid % 3;
        float br = beta_raw[size_t(t0 + tau) * 288 + r * 96 + head];
        s_beta[tid] = 1.0f / (1.0f + __expf(-br));
    }
    __syncthreads();
    if (tid == 0) {
        float acc = 0.0f;
        for (int i = 0; i < 16; ++i) {
            acc += s_g[i];
            s_G[i] = acc;
            wy_G[size_t(cid) * 16 + i] = acc;
        }
    }
    __syncthreads();
    if (tid < 48) {
        s_w_sc[tid] = s_beta[tid] * __expf(s_G[tid / 3]);
    }
    __syncthreads();

    constexpr float Q_SCALE = 0.125f;
    const float* qkr_src = wy_QKraw + size_t(kcid) * (16 * 48);
    __half* qk_dst       = wy_QK    + size_t(cid)  * (16 * 48);
    for (int idx = tid; idx < 16 * 48; idx += 128) {
        int tau = idx / 48, col = idx % 48;
        float v = (col <= 3 * tau + 2) ? (qkr_src[idx] * Q_SCALE * __expf(s_G[tau] - s_G[col / 3])) : 0.0f;
        qk_dst[idx] = __float2half_rn(v);
    }

    const float* kk_src = wy_KK + size_t(kcid) * (48 * 48);
    for (int idx = tid; idx < 48 * 48; idx += 128) {
        int i = idx / 48, j = idx % 48;
        if (j < i) {
            u.sA[i][j] = s_beta[i] * __expf(s_G[i / 3] - s_G[j / 3]) * kk_src[idx];
        } else {
            u.sA[i][j] = (i == j) ? 1.0f : 0.0f;
        }
    }
    __syncthreads();

    // 3. 3-Block 16x16 WMMA Unit Lower-Triangular Inversion A = (I + M)^-1
    if (wave < 3) {
        int b0 = wave * 16;
        float* sr = s_row + b0;
        for (int i = 1; i < 16; ++i) {
            if (lane < 16) sr[lane] = u.sA[b0 + i][b0 + lane];
            __syncwarp();
            if (lane < i) {
                float v = -sr[lane];
                for (int k = lane + 1; k < i; ++k) {
                    v = fmaf(-sr[k], u.sA[b0 + k][b0 + lane], v);
                }
                u.sA[b0 + i][b0 + lane] = v;
            }
            __syncwarp();
        }
    }
    __syncthreads();
    for (int idx = tid; idx < 256; idx += 128) {
        int r = idx >> 4, c = idx & 15;
        sA_h[0  + c][0  + r] = __float2half_rn(u.sA[0  + r][0  + c]);
        sA_h[16 + c][0  + r] = __float2half_rn(u.sA[16 + r][16 + c]);
        sA_h[32 + c][0  + r] = __float2half_rn(u.sA[32 + r][32 + c]);
        sA_h[0  + r][16 + c] = __float2half_rn(u.sA[16 + r][0  + c]);
        sA_h[16 + r][16 + c] = __float2half_rn(u.sA[32 + r][16 + c]);
        sA_h[32 + r][16 + c] = __float2half_rn(u.sA[32 + r][0  + c]);
        sA_h[0  + r][32 + c] = __float2half_rn(u.sA[16 + r][16 + c]);
        sA_h[16 + r][32 + c] = __float2half_rn(u.sA[32 + r][32 + c]);
    }
    __syncthreads();
    f32x8 t_blk = {};
    if (wave < 3) {
        int d_off = (wave == 1) ? 16 : 0;
        f16x16 a = lds_load_f16x16(&sA_h[wave * 16 + ln15][16]);
        f16x16 b = lds_load_f16x16(&sA_h[d_off + ln15][0]);
        t_blk = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, t_blk);
    }
    __syncthreads();
    if (wave < 3) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sA_h[wave * 16 + ln15][16 + i * 2 + hi] = __float2half_rn(t_blk[i]);
        }
    }
    __syncthreads();
    if (wave < 2) {
        f16x16 a = lds_load_f16x16(&sA_h[wave * 16 + ln15][32]);
        f16x16 b = lds_load_f16x16(&sA_h[wave * 16 + ln15][16]);
        f32x8 c = {};
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        int dst_r = (wave == 0) ? 16 : 32;
        int dst_c = (wave == 0) ? 0  : 16;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v = -c[i];
            u.sA[dst_r + i * 2 + hi][dst_c + ln15] = v;
            if (wave == 1) sA_h[32 + i * 2 + hi][32 + ln15] = __float2half_rn(v);
        }
    }
    __syncthreads();
    if (wave == 0) {
        f32x8 c = {};
        f16x16 a0 = lds_load_f16x16(&sA_h[16 + ln15][32]);
        f16x16 b0 = lds_load_f16x16(&sA_h[32 + ln15][16]);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c);
        f16x16 a1 = lds_load_f16x16(&sA_h[32 + ln15][32]);
        f16x16 b1 = lds_load_f16x16(&sA_h[0  + ln15][16]);
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u.sA[32 + i * 2 + hi][ln15] = -c[i];
        }
    }
    __syncthreads();

    for (int idx = tid; idx < 48 * 48; idx += 128) {
        int i = idx / 48, j = idx % 48;
        sA_h[i][j] = __float2half_rn(u.sA[i][j]);
    }
    __syncthreads();

    // 4. Compute U[48, 32] = A @ (beta * V) via WMMA
    for (int idx = tid; idx < 48 * 32; idx += 128) {
        int s = idx >> 5, j = idx & 31;
        int tau = s / 3, r = s % 3;
        float vv = __half2float(mixed_fp16[size_t(t0 + tau) * CD + r * 3072 + head * 32 + j]);
        u.sVT[j][s] = __float2half_rn(vv * s_beta[s]);
    }
    __syncthreads();

    __half* u_dst = wy_U + size_t(cid) * (48 * 32);
    for (int tile = wave; tile < 6; tile += 4) {
        int ti = tile >> 1, tj = tile & 1;
        f32x8 c = {};
        #pragma unroll
        for (int rk = 0; rk < 48; rk += 16) {
            f16x16 a = lds_load_f16x16(&sA_h[ti * 16 + ln15][rk]);
            f16x16 b = lds_load_f16x16(&u.sVT[tj * 16 + ln15][rk]);
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            u_dst[(ti * 16 + i * 2 + hi) * 32 + tj * 16 + ln15] = __float2half_rn(c[i]);
        }
    }
    __syncthreads();

    // 5. Compute W[48, 64] = A @ (beta * exp(G) * K) reading shared mixed_fp16 directly!
    for (int idx = tid; idx < 48 * 32; idx += 128) {
        int s = idx >> 5, d2 = (idx & 31) * 2;
        int tau = s / 3, r = s % 3;
        float2 kf = __half22float2(*reinterpret_cast<const __half2*>(
            mixed_fp16 + size_t(t0 + tau) * CD + 9216 + r * 512 + hk * 64 + d2));
        float sc = s_w_sc[s];
        u.sVT[d2 + 0][s] = __float2half_rn(kf.x * sc);
        u.sVT[d2 + 1][s] = __float2half_rn(kf.y * sc);
    }
    __syncthreads();

    __half* w_dst = wy_W + size_t(cid) * (48 * 64);
    for (int tile = wave; tile < 12; tile += 4) {
        int ti = tile >> 2, tj = tile & 3;
        f32x8 c = {};
        #pragma unroll
        for (int rk = 0; rk < 48; rk += 16) {
            f16x16 a = lds_load_f16x16(&sA_h[ti * 16 + ln15][rk]);
            f16x16 b = lds_load_f16x16(&u.sVT[tj * 16 + ln15][rk]);
            c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
        }
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            w_dst[(ti * 16 + i * 2 + hi) * 64 + tj * 16 + ln15] = __float2half_rn(c[i]);
        }
    }
}

// Phase 2: 1-CTA-per-head across ALL 96 heads, reading shared mixed_fp16 directly (ZERO wy_Kdec/wy_Qdec!)
// Grid: dim3(96, 1), Block: 128 (4 waves).
__global__ void __launch_bounds__(128, 3) k_d2_gdp_wy_phase2(
    const __half* __restrict__ mixed_fp16, // [T, 11264] (12-way L2/MALL hit for K & Q!)
    const __half* __restrict__ wy_U,       // [96 * n_chunks, 48, 32]
    const __half* __restrict__ wy_W,       // [96 * n_chunks, 48, 64]
    const __half* __restrict__ wy_QK,      // [96 * n_chunks, 16, 48]
    const float* __restrict__ wy_G,        // [96 * n_chunks, 16]
    const float* __restrict__ vqkz_raw,    // [T, 14336] (z at +11264)
    float* __restrict__ state,             // [96, 32, 64]
    float* __restrict__ out_gated,         // [T, 3072]
    int n_chunks)
{
    constexpr int CD = 11264;
    constexpr int VQKZ_STRIDE = 14336;
    constexpr float Q_SCALE = 0.125f;
    int head = blockIdx.x;
    int hk   = head / 12;
    int tid  = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int ln15 = lane & 15;
    int hi   = lane >> 4;

    int r_tile = wave >> 1;
    int c_base = (wave & 1) * 2;

    f32x8 S[2];
    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = r_tile * 16 + i * 2 + hi;
            S[c][i] = state[(size_t(head) * 32 + r) * 64 + (c_base + c) * 16 + ln15];
        }
    }

    __shared__ float  s_qsc[16], s_ksc[16];
    __shared__ __half sVT[32][56];
    __shared__ union {
        struct {
            __half sS[32][72];
            __half sW[48][72];
            __half sQ[16][72];
            __half sQK[16][56];
        } p;
        __half sKT[64][56];
    } sh;

    for (int ch = 0; ch < n_chunks; ++ch) {
        int cid = head * n_chunks + ch;
        int t0  = ch * 16;

        // 0. Load G[0..15] -> precompute qsc = 0.125*exp(G[tau]) and ksc = exp(G[15]-G[tau])
        const float* gp = wy_G + size_t(cid) * 16;
        float g_end_val = gp[15];
        if (tid < 16) {
            float gt = gp[tid];
            s_qsc[tid] = Q_SCALE * __expf(gt);
            s_ksc[tid] = __expf(g_end_val - gt);
        }
        __syncthreads();

        // 1. Spill S (FP32 -> FP16) into sh.p.sS, load W, QK, and on-the-fly scaled Q from mixed_fp16!
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = r_tile * 16 + i * 2 + hi;
                sh.p.sS[r][(c_base + c) * 16 + ln15] = __float2half_rn(S[c][i]);
            }
        }
        const uint4* w_src = reinterpret_cast<const uint4*>(wy_W + size_t(cid) * (48 * 64));
        for (int idx = tid; idx < 48 * 8; idx += 128) {
            int r = idx >> 3, c8 = (idx & 7) * 8;
            *reinterpret_cast<uint4*>(&sh.p.sW[r][c8]) = w_src[idx];
        }
        // Load Q[16, 64] from shared mixed_fp16 (128 threads x 8 halfs = 1024 halfs!) & scale by s_qsc[tau]!
        {
            int tau = tid >> 3, c8 = (tid & 7) * 8;
            uint4 uq = *reinterpret_cast<const uint4*>(mixed_fp16 + size_t(t0 + tau) * CD + 10752 + hk * 64 + c8);
            __half2 h[4];
            memcpy(h, &uq, 16);
            float sc = s_qsc[tau];
            #pragma unroll
            for (int k = 0; k < 4; ++k) {
                float2 f = __half22float2(h[k]);
                h[k] = __floats2half2_rn(f.x * sc, f.y * sc);
            }
            memcpy(&sh.p.sQ[tau][c8], h, 16);
        }
        if (tid < 96) {
            const uint4* qk_src = reinterpret_cast<const uint4*>(wy_QK + size_t(cid) * (16 * 48));
            int r = tid / 6, c8 = (tid % 6) * 8;
            *reinterpret_cast<uint4*>(&sh.p.sQK[r][c8]) = qk_src[tid];
        }
        __syncthreads();

        // 2. V_corr = U - W @ S^T (waves 0..2) + O = Q_dec @ S^T (wave 3)
        f32x8 o0 = {}, o1 = {};
        if (wave < 3) {
            int ti = wave;
            f32x8 ws0 = {}, ws1 = {};
            #pragma unroll
            for (int dk = 0; dk < 64; dk += 16) {
                f16x16 a  = lds_load_f16x16(&sh.p.sW[ti * 16 + ln15][dk]);
                f16x16 b0 = lds_load_f16x16(&sh.p.sS[0  + ln15][dk]);
                f16x16 b1 = lds_load_f16x16(&sh.p.sS[16 + ln15][dk]);
                ws0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, ws0);
                ws1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, ws1);
            }
            const __half* u_src = wy_U + size_t(cid) * (48 * 32);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int row = ti * 16 + i * 2 + hi;
                sVT[0  + ln15][row] = __float2half_rn(__half2float(u_src[row * 32 + 0  + ln15]) - ws0[i]);
                sVT[16 + ln15][row] = __float2half_rn(__half2float(u_src[row * 32 + 16 + ln15]) - ws1[i]);
            }
        } else {
            #pragma unroll
            for (int dk = 0; dk < 64; dk += 16) {
                f16x16 a  = lds_load_f16x16(&sh.p.sQ[ln15][dk]);
                f16x16 b0 = lds_load_f16x16(&sh.p.sS[0  + ln15][dk]);
                f16x16 b1 = lds_load_f16x16(&sh.p.sS[16 + ln15][dk]);
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, o0);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, o1);
            }
        }
        __syncthreads();

        // 3. O += QK @ V_corr -> * silu(Z) -> out_gated
        if (wave == 3) {
            #pragma unroll
            for (int rk = 0; rk < 48; rk += 16) {
                f16x16 a  = lds_load_f16x16(&sh.p.sQK[ln15][rk]);
                f16x16 b0 = lds_load_f16x16(&sVT[0  + ln15][rk]);
                f16x16 b1 = lds_load_f16x16(&sVT[16 + ln15][rk]);
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, o0);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, o1);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int tau = i * 2 + hi;
                const float* zr = vqkz_raw + size_t(t0 + tau) * VQKZ_STRIDE + 11264 + head * 32;
                float* dst      = out_gated + size_t(t0 + tau) * 3072 + head * 32;
                float z0 = zr[0  + ln15];
                float z1 = zr[16 + ln15];
                dst[0  + ln15] = o0[i] * (z0 / (1.0f + __expf(-z0)));
                dst[16 + ln15] = o1[i] * (z1 / (1.0f + __expf(-z1)));
            }
        }
        __syncthreads();

        // 4. Load K[48, 64] from shared mixed_fp16, scale by s_ksc[tau], transpose into sh.sKT[64][48]!
        for (int idx = tid; idx < 48 * 8; idx += 128) {
            int k  = idx >> 3;
            int d8 = (idx & 7) * 8;
            int tau = k / 3, r = k % 3;
            uint4 uk = *reinterpret_cast<const uint4*>(
                mixed_fp16 + size_t(t0 + tau) * CD + 9216 + r * 512 + hk * 64 + d8);
            __half2 h[4];
            memcpy(h, &uk, 16);
            float sc = s_ksc[tau];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                float2 f = __half22float2(h[q]);
                sh.sKT[d8 + q * 2 + 0][k] = __float2half_rn(f.x * sc);
                sh.sKT[d8 + q * 2 + 1][k] = __float2half_rn(f.y * sc);
            }
        }
        __syncthreads();

        float g_end = __expf(g_end_val);
        #pragma unroll
        for (int c = 0; c < 2; ++c)
            #pragma unroll
            for (int i = 0; i < 8; ++i) S[c][i] *= g_end;
        #pragma unroll
        for (int rk = 0; rk < 48; rk += 16) {
            f16x16 a = lds_load_f16x16(&sVT[r_tile * 16 + ln15][rk]);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                f16x16 b = lds_load_f16x16(&sh.sKT[(c_base + c) * 16 + ln15][rk]);
                S[c] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, S[c]);
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int c = 0; c < 2; ++c) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int r = r_tile * 16 + i * 2 + hi;
            state[(size_t(head) * 32 + r) * 64 + (c_base + c) * 16 + ln15] = S[c][i];
        }
    }
}

// ============================================================================
// GDP Group RMSNorm (8 groups x 384 elems = 3072) * ssm_norm + Q8_1 or tile128!
// ============================================================================
// T=1 / small T: Grid dim3(8, T), Block 128 (4 warps x 3 Q8_1 blocks = 12 blocks = 384 elems!)
__global__ void k_d2_gdp_group_norm_q8(
    float* __restrict__ X,              // [T, 3072] in-place
    const float* __restrict__ ssm_norm, // [3072]
    block_q8_1_act* __restrict__ Xq,    // [T, 96]
    int T, float eps)
{
    int grp  = blockIdx.x; // 0..7
    int t    = blockIdx.y;
    int tid  = threadIdx.x;
    int wave = tid >> 5;   // 0..3
    int lane = tid & 31;
    if (grp >= 8 || t >= T) return;

    float* row = X + size_t(t) * 3072 + grp * 384;
    const float* nw = ssm_norm + grp * 384;

    float v0 = row[(wave * 3 + 0) * 32 + lane];
    float v1 = row[(wave * 3 + 1) * 32 + lane];
    float v2 = row[(wave * 3 + 2) * 32 + lane];
    float ss = warp_sum32(v0 * v0 + v1 * v1 + v2 * v2);
    __shared__ float smem[4];
    if (lane == 0) smem[wave] = ss;
    __syncthreads();
    if (tid == 0) {
        smem[0] = rsqrtf((smem[0] + smem[1] + smem[2] + smem[3]) * (1.0f / 384.0f) + eps);
    }
    __syncthreads();
    float inv = smem[0];

    int b0 = grp * 12 + wave * 3;
    v0 = v0 * inv * nw[(wave * 3 + 0) * 32 + lane];
    v1 = v1 * inv * nw[(wave * 3 + 1) * 32 + lane];
    v2 = v2 * inv * nw[(wave * 3 + 2) * 32 + lane];
    row[(wave * 3 + 0) * 32 + lane] = v0;
    row[(wave * 3 + 1) * 32 + lane] = v1;
    row[(wave * 3 + 2) * 32 + lane] = v2;
    if (Xq) {
        block_q8_1_act* qr = Xq + size_t(t) * 96;
        store_q8_1_lane(qr[b0 + 0], v0, lane);
        store_q8_1_lane(qr[b0 + 1], v1, lane);
        store_q8_1_lane(qr[b0 + 2], v2, lane);
    }
}

// Prefill Fused Group RMSNorm (384 = 3 x 128) * ssm_norm -> DIRECT tile128 Q8 activation!
// Grid: dim3(8, (T + 15) / 16), Block: 128 (16 tokens x 8 threads/token = 128 threads, 3 x 16 = 48 elems/thread!).
__global__ void k_d2_gdp_group_norm_to_q8_tile128(
    const float* __restrict__ X,        // [T, 3072]
    const float* __restrict__ ssm_norm, // [3072]
    uint8_t* __restrict__ out,          // tile128 [T/16, 24, 2176]
    int T, float eps)
{
    int grp = blockIdx.x; // 0..7 -> kb = grp*3 + {0,1,2}
    int tt  = blockIdx.y;
    int tid = threadIdx.x;
    int tl  = tid >> 3;   // 0..15 (token in tile)
    int q   = tid & 7;    // 0..7 (16-elem chunk within each 128-block)
    int tok = tt * 16 + tl;

    float f[3][16];
    float ss = 0.0f;
    if (tok < T) {
        const float* xr = X + size_t(tok) * 3072 + grp * 384;
        #pragma unroll
        for (int b = 0; b < 3; ++b) {
            const float4* xp = reinterpret_cast<const float4*>(xr + b * 128 + q * 16);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 a = xp[i];
                f[b][i * 4 + 0] = a.x; f[b][i * 4 + 1] = a.y;
                f[b][i * 4 + 2] = a.z; f[b][i * 4 + 3] = a.w;
                ss += a.x * a.x + a.y * a.y + a.z * a.z + a.w * a.w;
            }
        }
    } else {
        #pragma unroll
        for (int b = 0; b < 3; ++b)
            #pragma unroll
            for (int i = 0; i < 16; ++i) f[b][i] = 0.0f;
    }

    // Reduce ss across the 8 threads owning the same token (XOR 1, 2, 4 within wave32!)
    ss += wmma_xor_lane_f(ss, 1);
    ss += wmma_xor_lane_f(ss, 2);
    ss += wmma_xor_lane_f(ss, 4);
    float inv = rsqrtf(ss * (1.0f / 384.0f) + eps);

    #pragma unroll
    for (int b = 0; b < 3; ++b) {
        const float4* np = reinterpret_cast<const float4*>(ssm_norm + grp * 384 + b * 128 + q * 16);
        float mx = 0.0f, sx = 0.0f;
        if (tok < T) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float4 w = np[i];
                f[b][i * 4 + 0] *= inv * w.x;
                f[b][i * 4 + 1] *= inv * w.y;
                f[b][i * 4 + 2] *= inv * w.z;
                f[b][i * 4 + 3] *= inv * w.w;
            }
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                mx = fmaxf(mx, fabsf(f[b][i]));
                sx += f[b][i];
            }
        }
        mx = fmaxf(mx, wmma_xor_lane_f(mx, 1)); sx += wmma_xor_lane_f(sx, 1);
        mx = fmaxf(mx, wmma_xor_lane_f(mx, 2)); sx += wmma_xor_lane_f(sx, 2);
        mx = fmaxf(mx, wmma_xor_lane_f(mx, 4)); sx += wmma_xor_lane_f(sx, 4);

        float dx = mx * (1.0f / 127.0f);
        float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        int32x4_t packed;
        packed[0] = int(wmma_pack_i8x4(f[b][0],  f[b][1],  f[b][2],  f[b][3],  inv_d));
        packed[1] = int(wmma_pack_i8x4(f[b][4],  f[b][5],  f[b][6],  f[b][7],  inv_d));
        packed[2] = int(wmma_pack_i8x4(f[b][8],  f[b][9],  f[b][10], f[b][11], inv_d));
        packed[3] = int(wmma_pack_i8x4(f[b][12], f[b][13], f[b][14], f[b][15], inv_d));

        int kb = grp * 3 + b;
        uint8_t* tp = out + (size_t(tt) * 24 + size_t(kb)) * 2176;
        reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
        if (q == 0) {
            reinterpret_cast<float*>(tp + 2048)[tl] = dx;
            reinterpret_cast<float*>(tp + 2112)[tl] = sx;
        }
    }
}

// ============================================================================
// NoPE GQA Attention Kernels (24Q / 8KV, hd=128, NO RoPE!)
// ============================================================================
// Store FP16 K & V from fused QKV [T, 5120] (Q[0..3072), K[3072..4096), V[4096..5120))
// Reads pos0 from d_pos0 when d_pos0 != nullptr (HIP Graph safe!).
// Grid: dim3(8, T), Block: 128.
__global__ void k_d2_kv_store(
    const float* __restrict__ qkv,       // [T, 5120]
    __half* __restrict__ k_cache,        // [kv_cap, 8, 128]
    __half* __restrict__ v_cache,        // [kv_cap, 8, 128]
    int pos0_val, const int32_t* __restrict__ d_pos0,
    int T, int n_kv_heads, int q_dim, int kv_dim)
{
    int hk = blockIdx.x;
    int t  = blockIdx.y;
    int d  = threadIdx.x;
    if (hk >= n_kv_heads || t >= T || d >= 128) return;
    int pos = (d_pos0 ? *d_pos0 : pos0_val) + t;
    const float* row = qkv + size_t(t) * (q_dim + 2 * kv_dim);
    k_cache[(size_t(pos) * n_kv_heads + hk) * 128 + d] = __float2half_rn(row[q_dim + hk * 128 + d]);
    v_cache[(size_t(pos) * n_kv_heads + hk) * 128 + d] = __float2half_rn(row[q_dim + kv_dim + hk * 128 + d]);
}

// T=1 Decode NoPE GQA Attention (24Q / 8KV, hd=128) — HIP Graph safe (reads d_pos0)!
// Grid: dim3(24, 1), Block: 256 (8 waves split KV positions -> online softmax merge in LDS!).
// Also writes Q8_1 directly when out_q8 != nullptr!
__global__ void k_d2_attn_decode_t1(
    const float* __restrict__ qkv,       // [1, 5120] (Q at [0..3072))
    const __half* __restrict__ k_cache,  // [kv_cap, 8, 128]
    const __half* __restrict__ v_cache,  // [kv_cap, 8, 128]
    float* __restrict__ out_buf,         // [3072]
    block_q8_1_act* __restrict__ out_q8, // optional [96]
    int pos0_val, const int32_t* __restrict__ d_pos0,
    int n_q_heads, int n_kv_heads)
{
    int hq   = blockIdx.x;
    int tid  = threadIdx.x;
    int wave = tid >> 5; // 0..7
    int lane = tid & 31; // 0..31 (4 dims/lane = 128!)
    if (hq >= n_q_heads) return;

    int hk    = hq / (n_q_heads / n_kv_heads);
    int kvlen = (d_pos0 ? *d_pos0 : pos0_val) + 1;
    constexpr float SCALE = 0.08838834764831845f; // 1 / sqrt(128)

    float4 qv = *reinterpret_cast<const float4*>(qkv + hq * 128 + lane * 4);
    qv.x *= SCALE; qv.y *= SCALE; qv.z *= SCALE; qv.w *= SCALE;

    float m = -1e30f;
    float l = 0.0f;
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;

    for (int p = wave; p < kvlen; p += 8) {
        size_t off = (size_t(p) * n_kv_heads + hk) * 128 + lane * 4;
        uint2 ku = *reinterpret_cast<const uint2*>(k_cache + off);
        __half2 kh0, kh1;
        memcpy(&kh0, &ku.x, 4); memcpy(&kh1, &ku.y, 4);
        float2 kf0 = __half22float2(kh0), kf1 = __half22float2(kh1);
        float sc = qv.x * kf0.x + qv.y * kf0.y + qv.z * kf1.x + qv.w * kf1.y;
        sc = __shfl(warp_sum32(sc), 0, 32);

        float m_new = fmaxf(m, sc);
        float alpha = (l > 0.0f) ? expf(m - m_new) : 0.0f;
        float w = expf(sc - m_new);
        l = l * alpha + w;
        m = m_new;

        uint2 vu = *reinterpret_cast<const uint2*>(v_cache + off);
        __half2 vh0, vh1;
        memcpy(&vh0, &vu.x, 4); memcpy(&vh1, &vu.y, 4);
        float2 vf0 = __half22float2(vh0), vf1 = __half22float2(vh1);
        o0 = o0 * alpha + w * vf0.x;
        o1 = o1 * alpha + w * vf0.y;
        o2 = o2 * alpha + w * vf1.x;
        o3 = o3 * alpha + w * vf1.y;
    }

    // Merge 8 waves via LDS
    __shared__ float sm_m[8];
    __shared__ float sm_l[8];
    __shared__ float sm_o[8][128];
    if (lane == 0) { sm_m[wave] = m; sm_l[wave] = l; }
    sm_o[wave][lane * 4 + 0] = o0;
    sm_o[wave][lane * 4 + 1] = o1;
    sm_o[wave][lane * 4 + 2] = o2;
    sm_o[wave][lane * 4 + 3] = o3;
    __syncthreads();

    // First 4 waves (128 threads) reduce 128 output dims AND quantize 4 Q8_1 blocks!
    if (tid < 128) {
        float gm = -1e30f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) if (sm_l[w] > 0.0f) gm = fmaxf(gm, sm_m[w]);
        float gl = 0.0f;
        float go = 0.0f;
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (sm_l[w] > 0.0f) {
                float sc = expf(sm_m[w] - gm);
                gl += sm_l[w] * sc;
                go += sm_o[w][tid] * sc;
            }
        }
        float val = (gl > 0.0f) ? (go / gl) : 0.0f;
        out_buf[hq * 128 + tid] = val;
        if (out_q8) {
            store_q8_1_lane(out_q8[hq * 4 + wave], val, lane);
        }
    }
}

// FlashAttention-2 RDNA 3.5 WMMA Prefill for Dory2 NoPE GQA (24Q / 8KV, hd=128)
// Grid: dim3((T + 31) / 32, n_q_heads), Block: 128.
__global__ void __launch_bounds__(128, 2) k_d2_flash2_wmma(
    const float* __restrict__ qkv,        // [T, qkv_stride] (Q at [0..q_dim))
    int qkv_stride,
    const __half* __restrict__ k_cache,   // [kv_cap, n_kv_heads, 128]
    const __half* __restrict__ v_cache,   // [kv_cap, n_kv_heads, 128]
    float* __restrict__ out_buf,          // [T, n_q_heads, 128]
    int pos0, int T, int n_q_heads, int n_kv_heads)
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
    int w_q  = (wave >> 1) * 16;
    int w_d  = (wave & 1) * 64;

    __shared__ __half sQ[32][136];
    __shared__ union {
        struct {
            __half sKV[32][136];
            float  sS[32][32];
        } qk;
        __half sVT[128][40];
    } sh;
    __shared__ __half sP[32][40];
    __shared__ float s_m[32], s_l[32], s_alpha[32];

    constexpr float SCALE = 0.08838834764831845f;
    int qr = tid >> 2;
    int qc = (tid & 3) * 32;
    if (q0 + qr < T) {
        const float4* qs = reinterpret_cast<const float4*>(qkv + size_t(q0 + qr) * qkv_stride + hq * 128 + qc);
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

    int q_pos_max = pos0 + min(T - 1, q0 + 31);
    int kv_end    = q_pos_max + 1;

    int kr = tid >> 2, kc_off = (tid & 3) * 32;
    int v_key   = lane & 15;
    int v_slice = (tid >> 4) * 16;
    bool v_odd  = (v_key & 1) != 0;

    for (int kv0 = 0; kv0 < kv_end; kv0 += 32) {
        if (kv0 + kr < kv_end) {
            int kpos = kv0 + kr;
            const uint4* ks = reinterpret_cast<const uint4*>(
                k_cache + (size_t(kpos) * n_kv_heads + hk) * 128 + kc_off);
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

        {
            int r = tid >> 2;
            int seg = tid & 3;
            int c0 = seg * 8;
            int q_pos = pos0 + q0 + r;
            bool full_valid = (kv0 + 31 <= q_pos) && (kv0 + 31 < kv_end);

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
                    if (kv_pos > q_pos || kv_pos >= kv_end) vals[i] = -1e30f;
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
                const uint4* vs = reinterpret_cast<const uint4*>(
                    v_cache + (size_t(kpos) * n_kv_heads + hk) * 128 + v_slice);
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

    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = w_q + i * 2 + hi;
        int tok = q0 + r;
        if (tok < T) {
            float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
            float* dst = out_buf + (size_t(tok) * n_q_heads + hq) * 128;
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int d_col = w_d + j * 16 + ln15;
                dst[d_col] = O_acc[j][i] * inv_l;
            }
        }
    }
}

} // namespace dory2

// ============================================================================
// Dory2HipEngine: Complete Native HIP Inference Engine for Dory 2.0
// ============================================================================
struct Dory2HipEngine {
    struct WRef {
        void*    d_ptr = nullptr;
        uint32_t type  = GGML_HALO_Q8_0;
        size_t   rb    = 0;
        int      K     = 0;
        int      N     = 0;
    };

    struct PhysicalLayer {
        char   kind = '-'; // 'M', '*', '-'
        float* attn_norm = nullptr; // [D]

        // Optional loop adapter (p >= n_input)
        WRef adapter_down; // [256, D]
        WRef adapter_up;   // [D, 256]

        // '-' ReLU^2 MLP
        WRef ffn_up;       // [FF, D]
        WRef ffn_down;     // [D, FF]

        // '*' NoPE GQA Attention
        WRef wqkv;         // [Q+K+V = 5120, D]
        WRef wo;           // [D, 3072]

        // 'M' Gated DeltaProduct (GDP)
        WRef   gdp_vqkz;   // [9216+1536+512+3072 = 14336, D]
        WRef   gdp_ab;     // [96+288 = 384, D] (always lossless HALO_Q8_0!)
        WRef   gdp_out;    // [D, 3072]
        float* ssm_a       = nullptr; // [96]
        float* ssm_dt      = nullptr; // [96]
        float* ssm_conv1d  = nullptr; // [11264, 4]
        float* ssm_norm    = nullptr; // [3072]
    };

    // Precomputed loop conditioning vectors on GPU for a specific n_loops configuration!
    struct LoopPlan {
        int n_loops = 4;
        int n_virtual = 124;
        std::vector<int> physical;    // [n_virtual] -> physical layer 0..51
        std::vector<int> kv_slot;     // [n_virtual] -> KV cache slot index (-1 if not '*')
        std::vector<int> gdp_slot;    // [n_virtual] -> GDP state slot index (-1 if not 'M')

        // Entry seams for k = 1..n_loops-1 (index 0 unused)
        std::vector<float*> entry_scale; // [n_loops] -> [D] = entry_norm * (1 + entry_gamma(c))
        std::vector<float*> entry_beta;  // [n_loops] -> [D]
        std::vector<float*> input_mix;   // [n_loops] -> [D] (nullptr if !input_mixing)
        // Exit seams for k = 0..n_loops-1
        std::vector<float*> exit_gate;   // [n_loops] -> [D] = exit_gate(c) + (k==0 ? 1 : 0)

        // Per virtual layer conditioning (nullptr for input block 0..n_input-1)
        std::vector<float*> eff_scale;        // [n_virtual] -> [D] = attn_norm[p] * (1 + gamma(c))
        std::vector<float*> eff_beta;         // [n_virtual] -> [D]
        std::vector<float*> eff_gate;         // [n_virtual] -> [D] = 1 + gate(c)
        std::vector<float*> eff_adapter_gate; // [n_virtual] -> [adapter_rank]
    };

    struct KvCacheSlot {
        __half* k = nullptr; // [max_ctx, n_kv_heads, hd]
        __half* v = nullptr; // [max_ctx, n_kv_heads, hd]
    };

    struct GdpStateSlot {
        float* conv_state = nullptr; // [3, 11264]
        float* ssm_state  = nullptr; // [96, 32, 64]
    };

    GGUFFile gguf;
    Qwen4Tokenizer tokenizer;
    hipStream_t stream = nullptr;
    rocblas_handle rb_handle = nullptr;

    // Model hyperparameters
    int n_input = 14, n_recurrent = 24, n_output = 14, n_physical = 52;
    int default_n_loops = 4, active_n_loops = 4, max_loops = 4;
    int n_embd = 3072, n_ff = 12288, n_vocab = 131072;
    int n_head = 24, n_kv_head = 8, head_dim = 128;
    int n_cond = 256, adapter_rank = 256;
    bool input_mixing = true;
    int ssm_d_conv = 4, ssm_d_inner = 3072, ssm_d_state = 64;
    int ssm_dt_rank = 96, ssm_n_group = 8, ssm_householder = 3;
    std::string pattern;
    std::string kv_cache_mode = "per_loop"; // "per_loop" or "last_loop"
    float eps = 1e-5f;
    int max_ctx = 65536;
    int max_batch = 2048;
    bool use_q4_trunk = false;

    // Weights
    WRef   tok_embd;
    WRef   lm_head;
    WRef   state_update_w;
    float* state_update_b = nullptr; // [D]
    float* state_alpha    = nullptr; // [D] precomputed softplus(state_alpha.weight)!
    float* output_norm    = nullptr; // [D]
    std::vector<PhysicalLayer> phys_layers;
    std::vector<LoopPlan>      loop_plans; // indexed by n_loops (1..max_loops)

    // States (allocated for max_loops so dynamic loop changes need ZERO realloc!)
    std::vector<KvCacheSlot>  kv_slots;
    std::vector<GdpStateSlot> gdp_slots;

    // Scratch buffers
    int32_t*        d_tok_ids = nullptr;
    int32_t*        d_pos0    = nullptr;
    float*          d_h       = nullptr; // [max_batch, D] (residual stream / cur)
    float*          d_input_h = nullptr; // [max_batch, D]
    float*          d_state   = nullptr; // [max_batch, D]
    float*          d_loop_in = nullptr; // [max_batch, D]
    float*          d_norm    = nullptr; // [max_batch, D]
    float*          d_tmp     = nullptr; // [max_batch, D]
    float*          d_adapt_m = nullptr; // [max_batch, 256]
    float*          d_adapt_o = nullptr; // [max_batch, D]
    float*          d_qkv     = nullptr; // [max_batch, 5120]
    float*          d_attn_o  = nullptr; // [max_batch, 3072]
    float*          d_ffn_mid = nullptr; // [max_batch, 12288]
    float*          d_gdp_vqkz = nullptr; // [max_batch, 14336]
    float*          d_gdp_ab   = nullptr; // [max_batch, 384]
    float*          d_gdp_a    = nullptr; // [max_batch, 96]
    float*          d_gdp_b    = nullptr; // [max_batch, 288]
    float*          d_gdp_mix_f32  = nullptr; // [16, 11264] (small T / T=1)
    __half*         d_gdp_mix_fp16 = nullptr; // [max_batch, 11264] (prefill)
    float*          d_gdp_out      = nullptr; // [max_batch, 3072]
    // Shared-key-head Chunked WY Flash-GDP workspaces (ZERO wy_Kdec/wy_Qdec!)
    float*          d_wy_KK    = nullptr; // [8 * max_chunks, 48, 48] (FP32!)
    float*          d_wy_QKraw = nullptr; // [8 * max_chunks, 16, 48]
    __half*         d_wy_U     = nullptr; // [96 * max_chunks, 48, 32]
    __half*         d_wy_W     = nullptr; // [96 * max_chunks, 48, 64]
    __half*         d_wy_QK    = nullptr; // [96 * max_chunks, 16, 48]
    float*          d_wy_G     = nullptr; // [96 * max_chunks, 16]
    uint8_t*        d_ffn_q8t  = nullptr; // dedicated tile128 output buffer for fused ffn_up -> ReLU^2 -> tile128!

    block_q8_1_act* d_x_q8    = nullptr; // [max_batch, max(D, FF)/32]
    uint8_t*        d_x_q8t   = nullptr; // tile128 activation buffer
    float*          d_logits  = nullptr; // [n_vocab]
    float*          d_topk_tmp_val = nullptr;
    int32_t*        d_topk_tmp_idx = nullptr;
    float*          d_topk_val     = nullptr;
    int32_t*        d_topk_idx     = nullptr;
    float           h_topk_val[32] = {};
    int32_t         h_topk_idx[32] = {};
    std::vector<float> h_full_logits;

    // HIP Graph per active_n_loops (1..max_loops)
    std::vector<hipGraphExec_t> graph_t1;

    // Runtime state
    int cur_pos = 0;
    int cached_n_loops = 0;
    std::vector<int32_t> cached_prompt_ids;
    std::vector<void*> gpu_allocs;
    size_t total_gpu_bytes = 0;
    std::mutex mu;

    // Telemetry
    std::atomic<uint64_t> total_requests{0};
    std::atomic<uint64_t> total_prompt_tokens{0};
    std::atomic<uint64_t> total_gen_tokens{0};

    ~Dory2HipEngine() {
        for (auto& g : graph_t1) {
            if (g) (void)hipGraphExecDestroy(g);
        }
        for (void* p : gpu_allocs) (void)hipFree(p);
        if (rb_handle) (void)rocblas_destroy_handle(rb_handle);
        if (stream) (void)hipStreamDestroy(stream);
    }

    void* gpu_alloc(size_t bytes) {
        bytes = (bytes + 255ULL) & ~255ULL;
        if (bytes == 0) bytes = 256;
        void* p = nullptr;
        HELIOS_D2_HIP_CHECK(hipMalloc(&p, bytes));
        gpu_allocs.push_back(p);
        total_gpu_bytes += bytes;
        return p;
    }

    float* upload_f32_vec(const std::vector<float>& v) {
        float* d = reinterpret_cast<float*>(gpu_alloc(v.size() * sizeof(float)));
        HELIOS_D2_HIP_CHECK(hipMemcpy(d, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice));
        return d;
    }

    static void get_scale_min_k4_host(int j, const uint8_t* q, uint8_t& d, uint8_t& m) {
        if (j < 4) {
            d = q[j] & 63;
            m = q[j + 4] & 63;
        } else {
            d = (q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4);
            m = (q[j + 4] >> 4)  | ((q[j]     >> 6) << 4);
        }
    }

    static void dequant_row_q4_k_host(const void* src, float* dst, int64_t k) {
        const auto* blks = reinterpret_cast<const block_q4_K*>(src);
        int64_t nb = k / 256;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(blks[i].d);
            float dmin = fp16_to_fp32_host(blks[i].dmin);
            const uint8_t* q = blks[i].qs;
            int is = 0;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4_host(is + 0, blks[i].scales, sc, m);
                float d1 = d * float(sc), m1 = dmin * float(m);
                get_scale_min_k4_host(is + 1, blks[i].scales, sc, m);
                float d2 = d * float(sc), m2 = dmin * float(m);
                for (int l = 0; l < 32; ++l) dst[i * 256 + j + l]      = d1 * float(q[l] & 0xF) - m1;
                for (int l = 0; l < 32; ++l) dst[i * 256 + j + 32 + l] = d2 * float(q[l] >> 4)  - m2;
                q += 32;
                is += 2;
            }
        }
    }

    static void dequant_row_q5_k_host(const void* src, float* dst, int64_t k) {
        const auto* blks = reinterpret_cast<const block_q5_K*>(src);
        int64_t nb = k / 256;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(blks[i].d);
            float dmin = fp16_to_fp32_host(blks[i].dmin);
            const uint8_t* ql = blks[i].qs;
            const uint8_t* qh = blks[i].qh;
            int is = 0;
            uint8_t u1 = 1, u2 = 2;
            for (int j = 0; j < 256; j += 64) {
                uint8_t sc, m;
                get_scale_min_k4_host(is + 0, blks[i].scales, sc, m);
                float d1 = d * float(sc), m1 = dmin * float(m);
                get_scale_min_k4_host(is + 1, blks[i].scales, sc, m);
                float d2 = d * float(sc), m2 = dmin * float(m);
                for (int l = 0; l < 32; ++l) {
                    int v1 = int(ql[l] & 0xF) + ((qh[l] & u1) ? 16 : 0);
                    int v2 = int(ql[l] >> 4)  + ((qh[l] & u2) ? 16 : 0);
                    dst[i * 256 + j + l]      = d1 * float(v1) - m1;
                    dst[i * 256 + j + 32 + l] = d2 * float(v2) - m2;
                }
                ql += 32;
                is += 2;
                u1 <<= 2;
                u2 <<= 2;
            }
        }
    }

    static void dequant_row_q6_k_host(const void* src, float* dst, int64_t k) {
        const auto* blks = reinterpret_cast<const block_q6_K*>(src);
        int64_t nb = k / 256;
        for (int64_t i = 0; i < nb; ++i) {
            float d = fp16_to_fp32_host(blks[i].d);
            const uint8_t* ql = blks[i].ql;
            const uint8_t* qh = blks[i].qh;
            const int8_t*  sc = blks[i].scales;
            float* y = dst + i * 256;
            for (int n = 0; n < 256; n += 128) {
                for (int l = 0; l < 32; ++l) {
                    int is = l / 16;
                    int q1 = int((ql[l +  0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                    int q2 = int((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                    int q3 = int((ql[l +  0] >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                    int q4 = int((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                    y[l +  0] = d * float(sc[is + 0]) * float(q1);
                    y[l + 32] = d * float(sc[is + 2]) * float(q2);
                    y[l + 64] = d * float(sc[is + 4]) * float(q3);
                    y[l + 96] = d * float(sc[is + 6]) * float(q4);
                }
                y  += 128;
                ql += 64;
                qh += 32;
                sc += 8;
            }
        }
    }

    static void dequant_tensor_to_f32_host(const TensorView& tv, std::vector<float>& out) {
        int64_t K = tv.ne[0];
        int64_t N = (tv.n_dims >= 2) ? tv.ne[1] : 1;
        out.resize(size_t(K * N));
        size_t rb = ggml_row_bytes(tv.type, K);
        for (int64_t r = 0; r < N; ++r) {
            const uint8_t* src = reinterpret_cast<const uint8_t*>(tv.data) + size_t(r) * rb;
            float* dst = out.data() + size_t(r) * K;
            if (tv.type == GGML_F32) {
                std::memcpy(dst, src, size_t(K) * 4);
            } else if (tv.type == GGML_F16) {
                const uint16_t* h = reinterpret_cast<const uint16_t*>(src);
                for (int64_t i = 0; i < K; ++i) dst[i] = fp16_to_fp32_host(h[i]);
            } else if (tv.type == GGML_BF16) {
                dequant_row_bf16_host(src, dst, K);
            } else if (tv.type == GGML_Q8_0) {
                dequant_row_q8_0_host(src, dst, K);
            } else if (tv.type == GGML_Q4_0) {
                dequant_row_q4_0_host(src, dst, K);
            } else if (tv.type == GGML_Q5_1) {
                dequant_row_q5_1_host(src, dst, K);
            } else if (tv.type == GGML_IQ4_NL) {
                dequant_row_iq4_nl_host(src, dst, K);
            } else if (tv.type == GGML_MXFP4) {
                dequant_row_mxfp4_host(src, dst, K);
            } else if (tv.type == GGML_Q4_K) {
                dequant_row_q4_k_host(src, dst, K);
            } else if (tv.type == GGML_Q5_K) {
                dequant_row_q5_k_host(src, dst, K);
            } else if (tv.type == GGML_Q6_K) {
                dequant_row_q6_k_host(src, dst, K);
            } else {
                throw std::runtime_error("Dory2 CPU dequant unsupported type " + std::to_string(tv.type) + " for " + tv.name);
            }
        }
    }

    static dory2::LinearF32Host load_linear_host(const GGUFFile& g, const std::string& base) {
        dory2::LinearF32Host L;
        const auto& tw = g.get(base + ".weight");
        L.in_dim  = int(tw.ne[0]);
        L.out_dim = int(tw.ne[1]);
        dequant_tensor_to_f32_host(tw, L.w);
        if (g.has(base + ".bias")) {
            dequant_tensor_to_f32_host(g.get(base + ".bias"), L.b);
        }
        return L;
    }

    float* upload_f32_tensor(const GGUFFile& g, const std::string& name) {
        std::vector<float> tmp;
        dequant_tensor_to_f32_host(g.get(name), tmp);
        return upload_f32_vec(tmp);
    }

    // Repack 1 or more row-stacked tensors (same K) -> HALO_Q8_0, HALO_Q4_1_128, HALO_Q4_1_64, or HALO_Q4_1!
    WRef upload_repack(const GGUFFile& g, const std::vector<std::string>& names,
                       uint32_t target_type, void* d_stage, size_t stage_bytes,
                       __half* d_fp16_stage, size_t fp16_stage_bytes) {
        int K = 0, N_tot = 0;
        for (const auto& nm : names) {
            const auto& tv = g.get(nm);
            if (K == 0) K = int(tv.ne[0]);
            N_tot += int(tv.ne[1]);
        }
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
            if (fp16_stage_bytes > 0) {
                int fp16_rows = std::max(1, int(fp16_stage_bytes / (size_t(K) * sizeof(__half))));
                chunk_rows = std::min(chunk_rows, fp16_rows);
            }
            for (int r0 = 0; r0 < N; r0 += chunk_rows) {
                int nr = std::min(chunk_rows, N - r0);
                HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_stage,
                    reinterpret_cast<const uint8_t*>(tv.data) + size_t(r0) * src_rb,
                    size_t(nr) * src_rb, hipMemcpyHostToDevice, stream));
                uint8_t* dst_ptr = dst + size_t(row_off + r0) * dst_rb;
                if (target_type == GGML_HALO_Q8_0) {
                    if (tv.type == GGML_Q8_0) {
                        k_repack_to_halo_q8_0<<<(nr + 3) / 4, 128, 0, stream>>>(
                            reinterpret_cast<const uint8_t*>(d_stage), src_rb, dst_ptr, dst_rb, K, nr);
                    } else {
                        k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                            reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb, d_fp16_stage, K, nr);
                        nemochonk::k_nc_repack_fp16_to_halo_q8_0<<<(nr + 3) / 4, 128, 0, stream>>>(
                            d_fp16_stage, dst_ptr, dst_rb, K, nr);
                    }
                } else if (target_type == GGML_HALO_Q4_1_128) {
                    k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb, d_fp16_stage, K, nr);
                    muse::k_mg_repack_fp16_to_q4_1_128<<<(nr + 3) / 4, 128, 0, stream>>>(
                        d_fp16_stage, dst_ptr, dst_rb, K, nr);
                } else if (target_type == GGML_HALO_Q4_1_64) {
                    k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb, d_fp16_stage, K, nr);
                    muse::k_mg_repack_fp16_to_q4_1_64<<<(nr + 3) / 4, 128, 0, stream>>>(
                        d_fp16_stage, dst_ptr, dst_rb, K, nr);
                } else {
                    k_dequant_to_fp16<<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_stage), tv.type, src_rb, d_fp16_stage, K, nr);
                    k_repack_to_halo_q4<true><<<(nr + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(d_fp16_stage), GGML_F16, size_t(K) * sizeof(__half),
                        dst_ptr, dst_rb, K, nr);
                }
            }
            row_off += N;
        }
        HELIOS_D2_HIP_CHECK(hipStreamSynchronize(stream));
        return WRef{dst, target_type, dst_rb, K, N_tot};
    }

    void quantize_tile128(const float* X_f32, int T, int K) {
        muse::k_mg_quantize_f32_to_q8_tile128<<<dim3(K >> 7, (T + 15) >> 4), 128, 0, stream>>>(X_f32, d_x_q8t, T, K);
    }

    void linear(const WRef& W, const float* X_f32, const block_q8_1_act* X_q8, float* Y_f32, int T,
                bool prequant_tile128 = false, float* Y_b = nullptr, int split_n = 0) {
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
        // Lossless HALO_Q8_0
        if (T == 1) {
            k_gemv_halo_q8_2row_ksplit_mt<1><<<(W.N + 1) / 2, 256, 0, stream>>>(
                reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, X_q8, Y_f32, W.K, W.N, 1, 1.0f);
        } else {
            if (!prequant_tile128) quantize_tile128(X_f32, T, W.K);
            if (T > 64 && W.N >= 1024 && Y_b == nullptr) {
                dim3 grid((W.N + 127) / 128, (T + 127) / 128);
                dory2::k_d2_gemm_q8_w8a8_128x128<false><<<grid, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, Y_f32, nullptr, W.N, T, W.K);
            } else {
                nemochonk::k_nc_gemm_q8_w8a8_wmma<true><<<dim3((W.N + 31) / 32, (T + 63) / 64), 128, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(W.d_ptr), W.rb, d_x_q8t, Y_f32, Y_b, split_n, W.K, W.N, T);
            }
        }
    }

    void load(const std::string& gguf_path, int ctx_len = 65536,
              const std::string& quant_profile = "", int loops_override = 0,
              const std::string& kv_mode_override = "") {
        auto t0 = std::chrono::steady_clock::now();
        HELIOS_D2_HIP_CHECK(hipStreamCreate(&stream));
        rocblas_create_handle(&rb_handle);
        rocblas_set_stream(rb_handle, stream);

        gguf.open(gguf_path, /*load_vocab=*/true, /*map_data=*/true);
        tokenizer.init(gguf.vocab, gguf.merges, gguf.token_type);
        tokenizer.configure_from_kv(gguf.kv_u64, gguf.kv_str);

        n_input     = int(gguf.kv_u64.at("dory2.input_layer_count"));
        n_recurrent = int(gguf.kv_u64.at("dory2.recurrent_layer_count"));
        n_output    = int(gguf.kv_u64.at("dory2.output_layer_count"));
        n_physical  = n_input + n_recurrent + n_output;
        default_n_loops = int(gguf.kv_u64.at("dory2.num_loops"));
        max_loops   = int(gguf.kv_u64.at("dory2.loop_conditioning.max_loops"));
        if (loops_override >= 1 && loops_override <= max_loops) default_n_loops = loops_override;
        active_n_loops = default_n_loops;

        n_embd      = int(gguf.kv_u64.at("dory2.embedding_length"));
        n_ff        = int(gguf.kv_u64.at("dory2.feed_forward_length"));
        n_head      = int(gguf.kv_u64.at("dory2.attention.head_count"));
        n_kv_head   = int(gguf.kv_u64.at("dory2.attention.head_count_kv"));
        head_dim    = int(gguf.kv_u64.at("dory2.attention.key_length"));
        n_cond      = int(gguf.kv_u64.at("dory2.loop_conditioning.hidden_size"));
        adapter_rank = int(gguf.kv_u64.at("dory2.loop_adapter_rank"));
        input_mixing = gguf.kv_u64.count("dory2.loop_input_mixing") ? (gguf.kv_u64.at("dory2.loop_input_mixing") != 0) : true;
        eps         = float(gguf.kv_f64.at("dory2.attention.layer_norm_rms_epsilon"));
        pattern     = gguf.kv_str.at("dory2.layer_pattern");
        kv_cache_mode = gguf.kv_str.count("dory2.recurrent_kv_cache_mode")
                      ? gguf.kv_str.at("dory2.recurrent_kv_cache_mode") : std::string("per_loop");
        if (kv_mode_override == "per_loop" || kv_mode_override == "last_loop") {
            kv_cache_mode = kv_mode_override;
        }
        ssm_d_conv      = int(gguf.kv_u64.at("dory2.ssm.conv_kernel"));
        ssm_d_inner     = int(gguf.kv_u64.at("dory2.ssm.inner_size"));
        ssm_d_state     = int(gguf.kv_u64.at("dory2.ssm.state_size"));
        ssm_dt_rank     = int(gguf.kv_u64.at("dory2.ssm.time_step_rank"));
        ssm_n_group     = int(gguf.kv_u64.at("dory2.ssm.group_count"));
        ssm_householder = int(gguf.kv_u64.at("dory2.ssm.householder_count"));
        n_vocab         = int(gguf.get("token_embd.weight").ne[1]);
        max_ctx         = std::max(2048, std::min(ctx_len, 262144));

        // Sanity checks on Dory2 geometry
        if (n_embd != 3072 || ssm_d_state != 64 || ssm_dt_rank != 96 || ssm_n_group != 8 ||
            ssm_d_inner != 3072 || ssm_householder != 3 || ssm_d_conv != 4 || head_dim != 128) {
            throw std::runtime_error("[helios-dory2] Unexpected Dory2 tensor geometry!");
        }

        // Auto-select HALO_Q8_0 vs HALO_Q4_1_128 from quant_profile + source GGUF tensor type
        uint32_t sample_type = gguf.get("blk.1.ffn_up.weight").type;
        if (quant_profile == "q4" || quant_profile == "q4-fast") {
            use_q4_trunk = true;
        } else if (quant_profile == "q8") {
            use_q4_trunk = false;
        } else {
            // Auto: lossless HALO_Q8_0 for Q8_0/F16/BF16 GGUFs, HALO_Q4_1_128 for Q4/Q5/Q6 GGUFs!
            use_q4_trunk = (sample_type != GGML_Q8_0 && sample_type != GGML_F16 && sample_type != GGML_BF16 && sample_type != GGML_F32);
        }
        uint32_t trunk_type = use_q4_trunk ? GGML_HALO_Q4_1_128 : GGML_HALO_Q8_0;
        uint32_t head_type  = use_q4_trunk ? GGML_HALO_Q4_1_64  : GGML_HALO_Q8_0;
        uint32_t embd_type  = use_q4_trunk ? GGML_HALO_Q4_1     : GGML_HALO_Q8_0;

        fprintf(stderr, "[helios-dory2] Loading Dory 2.0 4B: phys=%d (%d+%dx%d+%d=%d virtual), D=%d FF=%d Q=%d/KV=%d, "
                        "GDP(sk=%d,sv=%d,hk=%d,hv=%d,m=%d), kv=%s, quant=%s, ctx=%d\n",
                n_physical, n_input, n_recurrent, default_n_loops, n_output,
                n_input + n_recurrent * default_n_loops + n_output,
                n_embd, n_ff, n_head, n_kv_head,
                ssm_d_state, ssm_d_inner / ssm_dt_rank, ssm_n_group, ssm_dt_rank, ssm_householder,
                kv_cache_mode.c_str(), use_q4_trunk ? "HALO_Q4_1_128" : "HALO_Q8_0", max_ctx);

        // Temporary staging buffers for GPU repacking
        const size_t stage_bytes      = 64ULL << 20;
        const size_t fp16_stage_bytes = 64ULL << 20;
        void*   d_stage = nullptr;
        __half* d_fp16_stage = nullptr;
        HELIOS_D2_HIP_CHECK(hipMalloc(&d_stage, stage_bytes));
        HELIOS_D2_HIP_CHECK(hipMalloc(&d_fp16_stage, fp16_stage_bytes));

        tok_embd = upload_repack(gguf, {"token_embd.weight"}, embd_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
        if (gguf.has("output.weight")) {
            lm_head = upload_repack(gguf, {"output.weight"}, head_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
        } else {
            lm_head = upload_repack(gguf, {"token_embd.weight"}, head_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
        }
        output_norm    = upload_f32_tensor(gguf, "output_norm.weight");
        state_update_w = upload_repack(gguf, {"state_update.weight"}, trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
        state_update_b = upload_f32_tensor(gguf, "state_update.bias");

        // Precompute alpha = softplus(state_alpha.weight) on CPU once!
        {
            std::vector<float> sa;
            dequant_tensor_to_f32_host(gguf.get("state_alpha.weight"), sa);
            for (float& v : sa) v = (v > 20.0f) ? v : std::log1p(std::exp(v));
            state_alpha = upload_f32_vec(sa);
        }

        // Load global loop conditioning linears on CPU for precomputation
        auto cond_up_h     = load_linear_host(gguf, "loop_cond_up");
        auto cond_down_h   = load_linear_host(gguf, "loop_cond_down");
        auto entry_gamma_h = load_linear_host(gguf, "loop_entry_gamma");
        auto entry_beta_h  = load_linear_host(gguf, "loop_entry_beta");
        auto exit_gate_h   = load_linear_host(gguf, "loop_exit_gate");
        dory2::LinearF32Host input_mix_h;
        if (input_mixing) input_mix_h = load_linear_host(gguf, "loop_input_mix");
        std::vector<float> entry_norm_h;
        dequant_tensor_to_f32_host(gguf.get("loop_entry_norm.weight"), entry_norm_h);

        // Load physical layers + host conditioning linears
        phys_layers.resize(size_t(n_physical));
        std::vector<std::vector<float>> phys_attn_norm_h(static_cast<size_t>(n_physical));
        std::vector<dory2::LinearF32Host> phys_gamma_h(static_cast<size_t>(n_physical));
        std::vector<dory2::LinearF32Host> phys_beta_h(static_cast<size_t>(n_physical));
        std::vector<dory2::LinearF32Host> phys_gate_h(static_cast<size_t>(n_physical));
        std::vector<dory2::LinearF32Host> phys_agate_h(static_cast<size_t>(n_physical));

        for (int p = 0; p < n_physical; ++p) {
            std::string px = "blk." + std::to_string(p) + ".";
            auto& L = phys_layers[size_t(p)];
            L.kind = pattern[size_t(p)];

            dequant_tensor_to_f32_host(gguf.get(px + "attn_norm.weight"), phys_attn_norm_h[size_t(p)]);
            L.attn_norm = upload_f32_vec(phys_attn_norm_h[size_t(p)]);

            if (p >= n_input) {
                phys_gamma_h[size_t(p)] = load_linear_host(gguf, px + "loop_gamma");
                phys_beta_h[size_t(p)]  = load_linear_host(gguf, px + "loop_beta");
                phys_gate_h[size_t(p)]  = load_linear_host(gguf, px + "loop_gate");
                if (adapter_rank > 0) {
                    phys_agate_h[size_t(p)] = load_linear_host(gguf, px + "loop_adapter_gate");
                    L.adapter_down = upload_repack(gguf, {px + "loop_adapter_down.weight"}, trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
                    L.adapter_up   = upload_repack(gguf, {px + "loop_adapter_up.weight"},   trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
                }
            }

            if (L.kind == '-') {
                L.ffn_up   = upload_repack(gguf, {px + "ffn_up.weight"},   trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
                L.ffn_down = upload_repack(gguf, {px + "ffn_down.weight"}, trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
            } else if (L.kind == '*') {
                L.wqkv = upload_repack(gguf, {px + "attn_q.weight", px + "attn_k.weight", px + "attn_v.weight"},
                                       trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
                L.wo   = upload_repack(gguf, {px + "attn_output.weight"}, trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
            } else { // 'M' GDP
                L.gdp_vqkz = upload_repack(gguf, {px + "attn_v.weight", px + "attn_k.weight", px + "attn_q.weight", px + "attn_gate.weight"},
                                           trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
                // Keep alpha + beta ALWAYS lossless HALO_Q8_0 (only 1.25 MB/layer, zero gate distortion!)
                L.gdp_ab   = upload_repack(gguf, {px + "ssm_alpha.weight", px + "ssm_beta.weight"},
                                           GGML_HALO_Q8_0, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
                L.gdp_out  = upload_repack(gguf, {px + "ssm_out.weight"}, trunk_type, d_stage, stage_bytes, d_fp16_stage, fp16_stage_bytes);
                L.ssm_a      = upload_f32_tensor(gguf, px + "ssm_a");
                L.ssm_dt     = upload_f32_tensor(gguf, px + "ssm_dt.bias");
                L.ssm_conv1d = upload_f32_tensor(gguf, px + "ssm_conv1d.weight");
                L.ssm_norm   = upload_f32_tensor(gguf, px + "ssm_norm.weight");
            }
        }

        HELIOS_D2_HIP_CHECK(hipFree(d_stage));
        HELIOS_D2_HIP_CHECK(hipFree(d_fp16_stage));
        gguf.release_data_mmaps();

        // Precompute ALL loop plans (n_loops = 1 .. max_loops) so runtime loop count switching is instant!
        loop_plans.resize(size_t(max_loops + 1));
        graph_t1.assign(size_t(max_loops + 1), nullptr);

        int max_kv_slots = 0, max_gdp_slots = 0;
        for (int nl = 1; nl <= max_loops; ++nl) {
            auto& plan = loop_plans[size_t(nl)];
            plan.n_loops = nl;
            plan.n_virtual = n_input + n_recurrent * nl + n_output;
            plan.physical.reserve(size_t(plan.n_virtual));
            for (int i = 0; i < n_input; ++i) plan.physical.push_back(i);
            for (int k = 0; k < nl; ++k)
                for (int i = 0; i < n_recurrent; ++i) plan.physical.push_back(n_input + i);
            for (int i = 0; i < n_output; ++i) plan.physical.push_back(n_input + n_recurrent + i);

            // Map virtual layers -> KV slots & GDP slots
            plan.kv_slot.assign(size_t(plan.n_virtual), -1);
            plan.gdp_slot.assign(size_t(plan.n_virtual), -1);
            std::vector<int> first_kv_for_phys(size_t(n_physical), -1);
            int next_kv = 0, next_gdp = 0;
            for (int vl = 0; vl < plan.n_virtual; ++vl) {
                int p = plan.physical[size_t(vl)];
                char kind = pattern[size_t(p)];
                if (kind == '*') {
                    bool is_recr_attn = (p >= n_input && p < n_input + n_recurrent);
                    if (is_recr_attn && kv_cache_mode == "last_loop" && first_kv_for_phys[size_t(p)] >= 0) {
                        plan.kv_slot[size_t(vl)] = first_kv_for_phys[size_t(p)];
                    } else {
                        int s = next_kv++;
                        if (first_kv_for_phys[size_t(p)] < 0) first_kv_for_phys[size_t(p)] = s;
                        plan.kv_slot[size_t(vl)] = s;
                    }
                } else if (kind == 'M') {
                    plan.gdp_slot[size_t(vl)] = next_gdp++;
                }
            }
            max_kv_slots  = std::max(max_kv_slots, next_kv);
            max_gdp_slots = std::max(max_gdp_slots, next_gdp);

            // Precompute conditioning vectors for k = 0 .. nl - 1
            float budget = float(std::min(nl, max_loops)) / float(max_loops);
            std::vector<std::vector<float>> conds(static_cast<size_t>(nl));
            plan.entry_scale.assign(size_t(nl), nullptr);
            plan.entry_beta.assign(size_t(nl), nullptr);
            plan.input_mix.assign(size_t(nl), nullptr);
            plan.exit_gate.assign(size_t(nl), nullptr);

            for (int k = 0; k < nl; ++k) {
                float progress = float(k + 1) / float(nl);
                conds[size_t(k)] = dory2::compute_loop_condition_vec(progress, budget, n_cond, cond_up_h, cond_down_h);
                if (k > 0) {
                    auto eg = entry_gamma_h.apply(conds[size_t(k)]);
                    for (int d = 0; d < n_embd; ++d) eg[size_t(d)] = entry_norm_h[size_t(d)] * (1.0f + eg[size_t(d)]);
                    plan.entry_scale[size_t(k)] = upload_f32_vec(eg);
                    plan.entry_beta[size_t(k)]  = upload_f32_vec(entry_beta_h.apply(conds[size_t(k)]));
                    if (input_mixing) {
                        plan.input_mix[size_t(k)] = upload_f32_vec(input_mix_h.apply(conds[size_t(k)]));
                    }
                }
                auto ex = exit_gate_h.apply(conds[size_t(k)]);
                if (k == 0) {
                    for (float& v : ex) v += 1.0f;
                }
                plan.exit_gate[size_t(k)] = upload_f32_vec(ex);
            }

            plan.eff_scale.assign(size_t(plan.n_virtual), nullptr);
            plan.eff_beta.assign(size_t(plan.n_virtual), nullptr);
            plan.eff_gate.assign(size_t(plan.n_virtual), nullptr);
            plan.eff_adapter_gate.assign(size_t(plan.n_virtual), nullptr);

            for (int vl = 0; vl < plan.n_virtual; ++vl) {
                int p = plan.physical[size_t(vl)];
                if (vl < n_input) {
                    plan.eff_scale[size_t(vl)] = phys_layers[size_t(p)].attn_norm;
                    continue;
                }
                int k_idx = (vl < n_input + nl * n_recurrent) ? ((vl - n_input) / n_recurrent) : (nl - 1);
                const auto& c = conds[size_t(k_idx)];

                auto sc = phys_gamma_h[size_t(p)].apply(c);
                for (int d = 0; d < n_embd; ++d) sc[size_t(d)] = phys_attn_norm_h[size_t(p)][size_t(d)] * (1.0f + sc[size_t(d)]);
                plan.eff_scale[size_t(vl)] = upload_f32_vec(sc);
                plan.eff_beta[size_t(vl)]  = upload_f32_vec(phys_beta_h[size_t(p)].apply(c));

                auto gt = phys_gate_h[size_t(p)].apply(c);
                for (float& v : gt) v += 1.0f;
                plan.eff_gate[size_t(vl)] = upload_f32_vec(gt);

                if (adapter_rank > 0) {
                    plan.eff_adapter_gate[size_t(vl)] = upload_f32_vec(phys_agate_h[size_t(p)].apply(c));
                }
            }
        }

        // Allocate KV caches & GDP states
        kv_slots.resize(size_t(max_kv_slots));
        for (int i = 0; i < max_kv_slots; ++i) {
            size_t kv_bytes = size_t(max_ctx) * n_kv_head * head_dim * sizeof(__half);
            kv_slots[size_t(i)].k = reinterpret_cast<__half*>(gpu_alloc(kv_bytes));
            kv_slots[size_t(i)].v = reinterpret_cast<__half*>(gpu_alloc(kv_bytes));
        }
        gdp_slots.resize(size_t(max_gdp_slots));
        for (int i = 0; i < max_gdp_slots; ++i) {
            gdp_slots[size_t(i)].conv_state = reinterpret_cast<float*>(gpu_alloc(size_t(3) * 11264 * sizeof(float)));
            gdp_slots[size_t(i)].ssm_state  = reinterpret_cast<float*>(gpu_alloc(size_t(96) * 32 * 64 * sizeof(float)));
        }

        // Allocate scratch buffers
        int max_chunks = max_batch / 16;
        d_tok_ids  = reinterpret_cast<int32_t*>(gpu_alloc(size_t(max_batch) * sizeof(int32_t)));
        d_pos0     = reinterpret_cast<int32_t*>(gpu_alloc(sizeof(int32_t)));
        d_h        = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_input_h  = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_state    = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_loop_in  = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_norm     = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_tmp      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_adapt_m  = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * std::max(256, adapter_rank) * sizeof(float)));
        d_adapt_o  = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_embd * sizeof(float)));
        d_qkv      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * (n_head + 2 * n_kv_head) * head_dim * sizeof(float)));
        d_attn_o   = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_head * head_dim * sizeof(float)));
        d_ffn_mid  = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * n_ff * sizeof(float)));
        d_gdp_vqkz = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 14336 * sizeof(float)));
        d_gdp_ab   = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 384 * sizeof(float)));
        d_gdp_a    = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 96 * sizeof(float)));
        d_gdp_b    = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 288 * sizeof(float)));
        d_gdp_mix_f32  = reinterpret_cast<float*>(gpu_alloc(size_t(16) * 11264 * sizeof(float)));
        d_gdp_mix_fp16 = reinterpret_cast<__half*>(gpu_alloc(size_t(max_batch) * 11264 * sizeof(__half)));
        d_gdp_out      = reinterpret_cast<float*>(gpu_alloc(size_t(max_batch) * 3072 * sizeof(float)));
        d_wy_KK    = reinterpret_cast<float*>(gpu_alloc(size_t(8) * max_chunks * 48 * 48 * sizeof(float)));
        d_wy_QKraw = reinterpret_cast<float*>(gpu_alloc(size_t(8) * max_chunks * 16 * 48 * sizeof(float)));
        d_wy_U     = reinterpret_cast<__half*>(gpu_alloc(size_t(96) * max_chunks * 48 * 32 * sizeof(__half)));
        d_wy_W     = reinterpret_cast<__half*>(gpu_alloc(size_t(96) * max_chunks * 48 * 64 * sizeof(__half)));
        d_wy_QK    = reinterpret_cast<__half*>(gpu_alloc(size_t(96) * max_chunks * 16 * 48 * sizeof(__half)));
        d_wy_G     = reinterpret_cast<float*>(gpu_alloc(size_t(96) * max_chunks * 16 * sizeof(float)));
        d_ffn_q8t  = reinterpret_cast<uint8_t*>(gpu_alloc(size_t((max_batch + 15) / 16) * (n_ff / 128) * 2176ULL));

        int max_k = std::max(n_embd, n_ff);
        d_x_q8  = reinterpret_cast<block_q8_1_act*>(gpu_alloc(size_t(max_batch) * (max_k / 32) * sizeof(block_q8_1_act)));
        d_x_q8t = reinterpret_cast<uint8_t*>(gpu_alloc(size_t((max_batch + 15) / 16) * (max_k / 128) * 2176ULL));
        d_logits       = reinterpret_cast<float*>(gpu_alloc(size_t(n_vocab) * sizeof(float)));
        d_topk_tmp_val = reinterpret_cast<float*>(gpu_alloc(32ULL * 32 * sizeof(float)));
        d_topk_tmp_idx = reinterpret_cast<int32_t*>(gpu_alloc(32ULL * 32 * sizeof(int32_t)));
        d_topk_val     = reinterpret_cast<float*>(gpu_alloc(32ULL * sizeof(float)));
        d_topk_idx     = reinterpret_cast<int32_t*>(gpu_alloc(32ULL * sizeof(int32_t)));

        reset_state();
        double load_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-dory2] Loaded in %.2fs (GPU=%.2f GiB, kv_slots=%d, gdp_slots=%d)\n",
                load_s, double(total_gpu_bytes) / (1024.0 * 1024.0 * 1024.0), max_kv_slots, max_gdp_slots);
    }

    void reset_state() {
        cur_pos = 0;
        cached_n_loops = 0;
        cached_prompt_ids.clear();
        for (auto& g : gdp_slots) {
            HELIOS_D2_HIP_CHECK(hipMemsetAsync(g.conv_state, 0, size_t(3) * 11264 * sizeof(float), stream));
            HELIOS_D2_HIP_CHECK(hipMemsetAsync(g.ssm_state,  0, size_t(96) * 32 * 64 * sizeof(float), stream));
        }
        HELIOS_D2_HIP_CHECK(hipStreamSynchronize(stream));
    }

    void enqueue_layer(const LoopPlan& plan, int vl, int T, int pos0, bool use_d_pos0, bool skip_prenorm = false,
                       const float* next_scale = nullptr, const float* next_beta = nullptr) {
        const int p = plan.physical[size_t(vl)];
        const auto& L = phys_layers[size_t(p)];
        const bool is_cond = (vl >= n_input);
        const bool has_adapter = is_cond && (adapter_rank > 0);

        // 1. Pre-norm (+ fused loop conditioning scale & beta + direct tile128 for T>1!)
        if (!skip_prenorm) {
            dory2::k_d2_res_next_norm_q8<<<T, 256, 0, stream>>>(
                d_h, nullptr, nullptr, plan.eff_scale[size_t(vl)], plan.eff_beta[size_t(vl)],
                d_norm, (T == 1) ? d_x_q8 : nullptr, (T > 1) ? d_x_q8t : nullptr, T, n_embd, eps);
        }

        // 2. Optional rank-256 residual loop adapter (d_x_q8t is ALREADY ready for T > 1!)
        bool q8t_ready = (T > 1);
        if (has_adapter) {
            if (T == 1) {
                if (L.adapter_down.type == GGML_HALO_Q4_1_128) {
                    dory2::k_d2_adapter_down_gate_t1<true><<<(adapter_rank + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(L.adapter_down.d_ptr), L.adapter_down.rb,
                        d_x_q8, plan.eff_adapter_gate[size_t(vl)], d_adapt_m, n_embd, adapter_rank);
                    dory2::k_d2_adapter_up_add_q8_t1<true><<<n_embd / 32, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(L.adapter_up.d_ptr), L.adapter_up.rb,
                        d_adapt_m, d_norm, d_x_q8, n_embd);
                } else {
                    dory2::k_d2_adapter_down_gate_t1<false><<<(adapter_rank + 3) / 4, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(L.adapter_down.d_ptr), L.adapter_down.rb,
                        d_x_q8, plan.eff_adapter_gate[size_t(vl)], d_adapt_m, n_embd, adapter_rank);
                    dory2::k_d2_adapter_up_add_q8_t1<false><<<n_embd / 32, 128, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(L.adapter_up.d_ptr), L.adapter_up.rb,
                        d_adapt_m, d_norm, d_x_q8, n_embd);
                }
            } else {
                linear(L.adapter_down, d_norm, d_x_q8, d_adapt_m, T, /*prequant_tile128=*/true);
                dory2::k_d2_adapter_gate_to_q8_tile128<<<dim3(adapter_rank >> 7, (T + 15) >> 4), 128, 0, stream>>>(
                    d_adapt_m, plan.eff_adapter_gate[size_t(vl)], d_x_q8t, T, adapter_rank);
                linear(L.adapter_up, d_adapt_m, d_x_q8, d_adapt_o, T, /*prequant_tile128=*/true);
                dory2::k_d2_add_to_q8_tile128<<<dim3(n_embd >> 7, (T + 15) >> 4), 128, 0, stream>>>(
                    d_norm, d_adapt_o, d_x_q8t, T, n_embd);
                q8t_ready = true;
            }
        }

        // 3. Mixer ('-', '*', or 'M')
        if (L.kind == '-') {
            if (T > 64 && (L.ffn_up.type == GGML_HALO_Q4_1_128 || L.ffn_up.type == GGML_HALO_Q8_0)) {
                // FUSED ffn_up -> ReLU^2 -> d_ffn_q8t -> ffn_down (ZERO d_ffn_mid FP32 R/W, ZERO act launch!)
                dim3 g_up((L.ffn_up.N + 127) / 128, (T + 127) / 128);
                dim3 g_dn((L.ffn_down.N + 127) / 128, (T + 127) / 128);
                if (L.ffn_up.type == GGML_HALO_Q4_1_128) {
                    dory2::k_d2_gemm_q4_128_relu2_q8t_128x128<<<g_up, 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(L.ffn_up.d_ptr), L.ffn_up.rb, d_x_q8t, d_ffn_q8t, L.ffn_up.N, T, L.ffn_up.K);
                    muse::k_mg_gemm_q4_128_w4a8_128x128<<<g_dn, 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(L.ffn_down.d_ptr), L.ffn_down.rb, d_ffn_q8t, d_tmp, L.ffn_down.N, T, L.ffn_down.K, 1.0f);
                } else {
                    dory2::k_d2_gemm_q8_w8a8_128x128<true><<<g_up, 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(L.ffn_up.d_ptr), L.ffn_up.rb, d_x_q8t, nullptr, d_ffn_q8t, L.ffn_up.N, T, L.ffn_up.K);
                    dory2::k_d2_gemm_q8_w8a8_128x128<false><<<g_dn, 256, 0, stream>>>(
                        reinterpret_cast<const uint8_t*>(L.ffn_down.d_ptr), L.ffn_down.rb, d_ffn_q8t, d_tmp, nullptr, L.ffn_down.N, T, L.ffn_down.K);
                }
            } else {
                linear(L.ffn_up, d_norm, d_x_q8, d_ffn_mid, T, q8t_ready);
                if (T == 1) {
                    dory2::k_d2_relu2_q8<<<dim3(((n_ff / 32) + 7) / 8, 1), 256, 0, stream>>>(d_ffn_mid, d_x_q8, 1, n_ff);
                    linear(L.ffn_down, d_ffn_mid, d_x_q8, d_tmp, 1);
                } else {
                    dory2::k_d2_relu2_to_q8_tile128<<<dim3(n_ff >> 7, (T + 15) >> 4), 128, 0, stream>>>(d_ffn_mid, d_x_q8t, T, n_ff);
                    linear(L.ffn_down, d_ffn_mid, d_x_q8, d_tmp, T, /*prequant_tile128=*/true);
                }
            }
        } else if (L.kind == '*') {
            int q_dim  = n_head * head_dim;
            int kv_dim = n_kv_head * head_dim;
            int kv_s   = plan.kv_slot[size_t(vl)];
            auto& KVC  = kv_slots[size_t(kv_s)];

            linear(L.wqkv, d_norm, d_x_q8, d_qkv, T, q8t_ready);
            dory2::k_d2_kv_store<<<dim3(n_kv_head, T), head_dim, 0, stream>>>(
                d_qkv, KVC.k, KVC.v, pos0, use_d_pos0 ? d_pos0 : nullptr, T, n_kv_head, q_dim, kv_dim);
            if (T == 1) {
                dory2::k_d2_attn_decode_t1<<<n_head, 256, 0, stream>>>(
                    d_qkv, KVC.k, KVC.v, d_attn_o, d_x_q8,
                    pos0, use_d_pos0 ? d_pos0 : nullptr, n_head, n_kv_head);
                linear(L.wo, d_attn_o, d_x_q8, d_tmp, 1);
            } else {
                dory2::k_d2_flash2_wmma<<<dim3((T + 31) / 32, n_head), 128, 0, stream>>>(
                    d_qkv, q_dim + 2 * kv_dim, KVC.k, KVC.v, d_attn_o, pos0, T, n_head, n_kv_head);
                linear(L.wo, d_attn_o, d_x_q8, d_tmp, T);
            }
        } else { // 'M' Gated DeltaProduct
            int gs = plan.gdp_slot[size_t(vl)];
            auto& GS = gdp_slots[size_t(gs)];

            if (T > 1 && !q8t_ready) {
                quantize_tile128(d_norm, T, n_embd);
                q8t_ready = true;
            }
            linear(L.gdp_vqkz, d_norm, d_x_q8, d_gdp_vqkz, T, q8t_ready);
            if (T == 1) {
                linear(L.gdp_ab, d_norm, d_x_q8, d_gdp_ab, 1);
                dory2::k_d2_gdp_conv_silu_l2_small<<<44, 128, 0, stream>>>(
                    d_gdp_vqkz, L.ssm_conv1d, GS.conv_state, d_gdp_mix_f32, 1);
                dory2::k_d2_gdp_recurrent<false><<<96, 256, 0, stream>>>(
                    d_gdp_mix_f32, d_gdp_vqkz, d_gdp_ab, d_gdp_ab + 96, 384, 384,
                    L.ssm_a, L.ssm_dt, GS.ssm_state, d_gdp_out, 1);
                dory2::k_d2_gdp_group_norm_q8<<<dim3(8, 1), 128, 0, stream>>>(
                    d_gdp_out, L.ssm_norm, d_x_q8, 1, eps);
                linear(L.gdp_out, d_gdp_out, d_x_q8, d_tmp, 1);
            } else {
                // Split W8A8 WMMA directly into d_gdp_a [T, 96] and d_gdp_b [T, 288] reusing d_x_q8t!
                linear(L.gdp_ab, d_norm, d_x_q8, d_gdp_a, T, /*prequant_tile128=*/true, d_gdp_b, 96);

                if (T >= 16) {
                    int n_chunks = T / 16;
                    int n_wy = n_chunks * 16;
                    dory2::k_d2_gdp_conv_silu_l2_prefill<<<dim3(22, (T + 15) / 16), 128, 0, stream>>>(
                        d_gdp_vqkz, L.ssm_conv1d, GS.conv_state, d_gdp_mix_fp16, T);
                    dory2::k_d2_gdp_conv_state_update<<<(11264 / 4 + 255) / 256, 256, 0, stream>>>(
                        d_gdp_vqkz, GS.conv_state, T);

                    dory2::k_d2_gdp_wy_phase0_kk<<<dim3(8, n_chunks), 128, 0, stream>>>(
                        d_gdp_mix_fp16, d_wy_KK, d_wy_QKraw, n_chunks);
                    dory2::k_d2_gdp_wy_phase1<<<dim3(96, n_chunks), 128, 0, stream>>>(
                        d_gdp_mix_fp16, d_wy_KK, d_wy_QKraw, d_gdp_a, d_gdp_b, L.ssm_a, L.ssm_dt,
                        d_wy_U, d_wy_W, d_wy_QK, d_wy_G, n_chunks);
                    dory2::k_d2_gdp_wy_phase2<<<96, 128, 0, stream>>>(
                        d_gdp_mix_fp16, d_wy_U, d_wy_W, d_wy_QK, d_wy_G,
                        d_gdp_vqkz, GS.ssm_state, d_gdp_out, n_chunks);

                    int rem = T - n_wy;
                    if (rem > 0) {
                        dory2::k_d2_gdp_recurrent<true><<<96, 256, 0, stream>>>(
                            d_gdp_mix_fp16 + size_t(n_wy) * 11264,
                            d_gdp_vqkz + size_t(n_wy) * 14336,
                            d_gdp_a + size_t(n_wy) * 96,
                            d_gdp_b + size_t(n_wy) * 288,
                            96, 288, L.ssm_a, L.ssm_dt, GS.ssm_state,
                            d_gdp_out + size_t(n_wy) * 3072, rem);
                    }
                } else {
                    dory2::k_d2_gdp_conv_silu_l2_small<<<44, 128, 0, stream>>>(
                        d_gdp_vqkz, L.ssm_conv1d, GS.conv_state, d_gdp_mix_f32, T);
                    dory2::k_d2_gdp_recurrent<false><<<96, 256, 0, stream>>>(
                        d_gdp_mix_f32, d_gdp_vqkz, d_gdp_a, d_gdp_b, 96, 288,
                        L.ssm_a, L.ssm_dt, GS.ssm_state, d_gdp_out, T);
                }

                // Fused 384-elem group RMSNorm * ssm_norm -> DIRECT tile128 Q8 activation!
                dory2::k_d2_gdp_group_norm_to_q8_tile128<<<dim3(8, (T + 15) >> 4), 128, 0, stream>>>(
                    d_gdp_out, L.ssm_norm, d_x_q8t, T, eps);
                linear(L.gdp_out, d_gdp_out, d_x_q8, d_tmp, T, /*prequant_tile128=*/true);
            }
        }

        // 4. Residual add (+ fused next layer's RMSNorm + direct tile128 when consecutive!)
        if (next_scale) {
            dory2::k_d2_res_next_norm_q8<<<T, 256, 0, stream>>>(
                d_h, d_tmp, plan.eff_gate[size_t(vl)], next_scale, next_beta,
                d_norm, (T == 1) ? d_x_q8 : nullptr, (T > 1) ? d_x_q8t : nullptr, T, n_embd, eps);
        } else {
            dory2::k_d2_gate_res_add<<<(size_t(T) * n_embd + 255) / 256, 256, 0, stream>>>(
                d_h, d_tmp, plan.eff_gate[size_t(vl)], T, n_embd);
        }
    }

    void enqueue_forward_body(int n_loops_use, int T, int pos0, bool use_d_pos0, bool compute_last_logit) {
        const auto& plan = loop_plans[size_t(n_loops_use)];
        const size_t h_bytes = size_t(T) * n_embd * sizeof(float);

        // 0. Token embeddings
        dory2::k_d2_gather_embd<<<T, 256, 0, stream>>>(
            reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.type, tok_embd.rb,
            d_tok_ids, d_h, T, n_embd);

        // 1. Input block (0 .. n_input - 1) with fused res + next_norm!
        int vl = 0;
        for (int i = 0; i < n_input; ++i) {
            bool has_next = (i + 1 < n_input);
            enqueue_layer(plan, vl, T, pos0, use_d_pos0, /*skip_prenorm=*/(i > 0),
                          has_next ? plan.eff_scale[size_t(vl + 1)] : nullptr,
                          has_next ? plan.eff_beta[size_t(vl + 1)]  : nullptr);
            vl++;
        }

        // Save input_h and init state = input_h
        HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_input_h, d_h, h_bytes, hipMemcpyDeviceToDevice, stream));
        HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_state,   d_h, h_bytes, hipMemcpyDeviceToDevice, stream));

        // 2. Elastic Recurrent Loop (k = 0 .. n_loops - 1)
        for (int k = 0; k < n_loops_use; ++k) {
            dory2::k_d2_loop_entry<<<T, 256, 0, stream>>>(
                d_state, d_input_h, d_loop_in, d_h,
                plan.entry_scale[size_t(k)], plan.entry_beta[size_t(k)], plan.input_mix[size_t(k)],
                T, n_embd, eps);

            for (int i = 0; i < n_recurrent; ++i) {
                bool has_next = (i + 1 < n_recurrent);
                enqueue_layer(plan, vl, T, pos0, use_d_pos0, /*skip_prenorm=*/(i > 0),
                              has_next ? plan.eff_scale[size_t(vl + 1)] : nullptr,
                              has_next ? plan.eff_beta[size_t(vl + 1)]  : nullptr);
                vl++;
            }

            // State update seam: state_update(loop_input) + bias -> sigmoid * alpha -> exit_gate
            if (T == 1) {
                muse::k_mg_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, 1), 256, 0, stream>>>(d_loop_in, d_x_q8, 1, n_embd);
                linear(state_update_w, d_loop_in, d_x_q8, d_tmp, 1);
            } else {
                linear(state_update_w, d_loop_in, d_x_q8, d_tmp, T);
            }
            dory2::k_d2_loop_exit<<<(size_t(T) * n_embd + 255) / 256, 256, 0, stream>>>(
                d_state, d_h, d_tmp, state_update_b, state_alpha, plan.exit_gate[size_t(k)], T, n_embd);
        }

        // 3. Output block (n_output layers, starting from cur = state)
        HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_h, d_state, h_bytes, hipMemcpyDeviceToDevice, stream));
        for (int i = 0; i < n_output; ++i) {
            bool has_next = (i + 1 < n_output);
            bool fuse_out_norm = (!has_next && compute_last_logit && T == 1);
            enqueue_layer(plan, vl, T, pos0, use_d_pos0, /*skip_prenorm=*/(i > 0),
                          has_next ? plan.eff_scale[size_t(vl + 1)] : (fuse_out_norm ? output_norm : nullptr),
                          has_next ? plan.eff_beta[size_t(vl + 1)]  : nullptr);
            vl++;
        }

        // 4. Final RMSNorm + LM Head + Top-32 selection (last token only!)
        if (compute_last_logit) {
            if (T > 1) {
                const float* last_h = d_h + size_t(T - 1) * n_embd;
                dory2::k_d2_res_next_norm_q8<<<1, 256, 0, stream>>>(
                    const_cast<float*>(last_h), nullptr, nullptr, output_norm, nullptr, d_norm, d_x_q8, nullptr, 1, n_embd, eps);
            }
            linear(lm_head, d_norm, d_x_q8, d_logits, 1);
            k_topk32_stage1<<<dim3(32, 1), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
            k_topk32_stage2<<<1, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
        }
    }

    void forward_prefill(const int32_t* toks, int n, int n_loops_use, bool need_last_logit) {
        for (int off = 0; off < n; off += max_batch) {
            int nt = std::min(max_batch, n - off);
            bool is_last = (off + nt == n);
            HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_tok_ids, toks + off, size_t(nt) * sizeof(int32_t), hipMemcpyHostToDevice, stream));
            enqueue_forward_body(n_loops_use, nt, cur_pos, /*use_d_pos0=*/false, need_last_logit && is_last);
            cur_pos += nt;
        }
        if (need_last_logit) {
            HELIOS_D2_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
            HELIOS_D2_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        }
        HELIOS_D2_HIP_CHECK(hipStreamSynchronize(stream));
    }

    void forward_decode_t1(int32_t tok, int n_loops_use) {
        HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_tok_ids, &tok, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_pos0, &cur_pos, sizeof(int32_t), hipMemcpyHostToDevice, stream));
        if (!graph_t1[size_t(n_loops_use)]) {
            HELIOS_D2_HIP_CHECK(hipStreamBeginCapture(stream, hipStreamCaptureModeGlobal));
            enqueue_forward_body(n_loops_use, 1, 0, /*use_d_pos0=*/true, /*compute_last_logit=*/true);
            hipGraph_t g = nullptr;
            HELIOS_D2_HIP_CHECK(hipStreamEndCapture(stream, &g));
            HELIOS_D2_HIP_CHECK(hipGraphInstantiate(&graph_t1[size_t(n_loops_use)], g, nullptr, nullptr, 0));
            HELIOS_D2_HIP_CHECK(hipGraphDestroy(g));
        }
        HELIOS_D2_HIP_CHECK(hipGraphLaunch(graph_t1[size_t(n_loops_use)], stream));
        HELIOS_D2_HIP_CHECK(hipMemcpyAsync(h_topk_val, d_topk_val, 32 * sizeof(float), hipMemcpyDeviceToHost, stream));
        HELIOS_D2_HIP_CHECK(hipMemcpyAsync(h_topk_idx, d_topk_idx, 32 * sizeof(int32_t), hipMemcpyDeviceToHost, stream));
        HELIOS_D2_HIP_CHECK(hipStreamSynchronize(stream));
        cur_pos += 1;
    }

    int32_t sample_top32(const GenRequest& req, std::mt19937_64& rng,
                         const JsonSchemaState& jsc, bool enforce_json,
                         const std::unordered_map<int32_t, int>& gen_counts,
                         TokenLogprobInfo* lp_out = nullptr) {
        float adj[32];
        int32_t cids[32];
        int n_valid = 0;
        for (int k = 0; k < 32; ++k) {
            int32_t tid = h_topk_idx[k];
            if (tid < 0 || tid >= n_vocab) continue;
            if (enforce_json) {
                if (tokenizer.is_stop(tid)) {
                    if (!jsc.can_stop()) continue;
                } else if (!tokenizer.is_special(tid)) {
                    if (!jsc.can_accept(tokenizer.decode_token(tid))) continue;
                }
            }
            float l = h_topk_val[k];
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
            HELIOS_D2_HIP_CHECK(hipMemcpy(h_full_logits.data(), d_logits,
                                          size_t(n_vocab) * sizeof(float), hipMemcpyDeviceToHost));
            int32_t best_id = h_topk_idx[0];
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
        if (n_valid == 0) return h_topk_idx[0];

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

        const int n_loops_use = active_n_loops;
        std::string schema_str;
        if (req.response_format_type == "json_schema" && req.response_format_schema.type == JsonVal::J_OBJ) {
            schema_str = json_stringify(req.response_format_schema);
        }

        std::string prompt;
        if (req.raw_prompt_mode) {
            prompt = req.raw_prompt;
        } else {
            prompt = format_dory2_prompt(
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

        // Exact prefix reuse (only when entire cached state is a strict prefix, because GDP states cannot be rolled back!)
        int match = 0;
        if (cached_n_loops == n_loops_use && !cached_prompt_ids.empty() &&
            cur_pos == int(cached_prompt_ids.size()) &&
            prompt_ids.size() > cached_prompt_ids.size() &&
            std::equal(cached_prompt_ids.begin(), cached_prompt_ids.end(), prompt_ids.begin())) {
            match = cur_pos;
        } else {
            reset_state();
            match = 0;
        }
        st.cached_n = match;

        auto tp0 = std::chrono::steady_clock::now();
        forward_prefill(prompt_ids.data() + match, int(prompt_ids.size()) - match, n_loops_use, /*need_last_logit=*/true);
        st.prompt_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tp0).count();
        cached_prompt_ids = prompt_ids;
        cached_n_loops = n_loops_use;

        JsonSchemaState jsc;
        if (req.response_format_type == "json_object") {
            jsc = JsonSchemaState(JsonSchemaCompiled::compile_json_object());
        } else if (req.response_format_type == "json_schema" && req.response_format_schema.type == JsonVal::J_OBJ) {
            jsc = JsonSchemaState(JsonSchemaCompiled::compile_schema(req.response_format_schema));
        } else if (req.response_format_type == "regex" && !req.response_format_regex.empty()) {
            jsc = JsonSchemaState::from_regex(req.response_format_regex);
        }
        StopSequenceFilter stop_filter;
        stop_filter.reset(req.stop);

        std::mt19937_64 rng(req.seed ? req.seed : 42ULL);
        std::unordered_map<int32_t, int> gen_counts;
        bool in_think = (!req.raw_prompt_mode && req.enable_thinking);
        const int max_new = std::clamp(req.max_tokens > 0 ? req.max_tokens : 2048, 1, std::max(1, max_ctx - cur_pos - 1));

        auto tg0 = std::chrono::steady_clock::now();
        for (int step = 0; step < max_new; ++step) {
            if (req.is_cancelled && req.is_cancelled()) {
                st.cancelled = true;
                st.finish_reason = "cancelled";
                break;
            }
            bool enforce_now = jsc.active() && !in_think;
            TokenLogprobInfo lp;
            int32_t tok = sample_top32(req, rng, jsc, enforce_now, gen_counts, req.logprobs ? &lp : nullptr);
            if (req.logprobs) st.logprobs.push_back(std::move(lp));

            if (tokenizer.is_stop(tok)) {
                st.finish_reason = "stop";
                break;
            }
            st.pred_n++;
            total_gen_tokens.fetch_add(1, std::memory_order_relaxed);
            if (req.has_penalties()) gen_counts[tok]++;

            bool hit_stop = false;
            if (!req.raw_prompt_mode && tok == tokenizer.id_think_e) {
                in_think = false;
            } else if (!req.raw_prompt_mode && tok == tokenizer.id_think_s) {
                in_think = true;
            } else if (!tokenizer.is_special(tok) ||
                       tok == tokenizer.id_tool_call_s ||
                       tok == tokenizer.id_tool_call_e) {
                std::string piece = tokenizer.decode_token(tok);
                if (in_think) {
                    st.reasoning += piece;
                    if (on_delta && !piece.empty()) on_delta("", piece);
                } else {
                    if (stop_filter.active()) {
                        auto sr = stop_filter.push(piece);
                        if (jsc.active() && !piece.empty()) jsc.advance(piece);
                        if (!sr.emit.empty()) {
                            st.content += sr.emit;
                            if (on_delta) on_delta(sr.emit, "");
                        }
                        if (sr.stopped) {
                            st.finish_reason = "stop";
                            hit_stop = true;
                        }
                    } else {
                        if (jsc.active() && !piece.empty()) jsc.advance(piece);
                        st.content += piece;
                        if (on_delta && !piece.empty()) on_delta(piece, "");
                    }
                }
            }
            if (hit_stop) break;

            if (step + 1 < max_new) {
                forward_decode_t1(tok, n_loops_use);
                cached_prompt_ids.push_back(tok);
            }
        }
        if (stop_filter.active() && st.finish_reason != "stop") {
            std::string rem = stop_filter.flush();
            if (!rem.empty()) {
                st.content += rem;
                if (on_delta) on_delta(rem, "");
            }
        }
        st.pred_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count();
        if (st.finish_reason.empty()) st.finish_reason = "length";
        return st;
    }

    // Verification & Micro-benchmark suite (parity between WY prefill and T=1 serial decode + speeds across loops!)
    void run_verify_and_bench() {
        std::lock_guard<std::mutex> lk(mu);
        fprintf(stderr, "\n=== Dory 2.0 4B Native HIP Verification & Benchmark ===\n");

        // 1. Exact numerical parity check: 64-token WY Flash-GDP prefill vs 64x(T=1) serial decode!
        auto p_ids = tokenizer.encode("The capital of France is Paris, and the square root of 144 is 12. Let us verify that 17 times 23 equals 391, while 29 times 31 equals 899. In physics, F equals m times a, and E equals m times c squared.", false);
        while (p_ids.size() < 64) p_ids.push_back(p_ids[p_ids.size() % 10]);
        p_ids.resize(64);

        reset_state();
        for (int i = 0; i < 64; ++i) {
            forward_decode_t1(p_ids[size_t(i)], active_n_loops);
        }
        std::vector<float> logits_ser(static_cast<size_t>(n_vocab));
        HELIOS_D2_HIP_CHECK(hipMemcpy(logits_ser.data(), d_logits, size_t(n_vocab) * sizeof(float), hipMemcpyDeviceToHost));
        int32_t tok_ser = h_topk_idx[0];

        reset_state();
        forward_prefill(p_ids.data(), 64, active_n_loops, /*need_last_logit=*/true);
        std::vector<float> logits_pf(static_cast<size_t>(n_vocab));
        HELIOS_D2_HIP_CHECK(hipMemcpy(logits_pf.data(), d_logits, size_t(n_vocab) * sizeof(float), hipMemcpyDeviceToHost));
        int32_t tok_pf = h_topk_idx[0];

        float max_diff = 0.0f;
        double sum_sq = 0.0;
        for (int i = 0; i < n_vocab; ++i) {
            float d = std::fabs(logits_ser[size_t(i)] - logits_pf[size_t(i)]);
            if (d > max_diff) max_diff = d;
            sum_sq += double(d) * double(d);
        }
        double rmse = std::sqrt(sum_sq / double(n_vocab));
        fprintf(stderr, "[dory2 parity64 k=%d] ser_tok=%d ('%s') pf64_tok=%d ('%s') match=%s max_diff=%.4f rmse=%.5f\n",
                active_n_loops, tok_ser, tokenizer.decode_token(tok_ser).c_str(),
                tok_pf, tokenizer.decode_token(tok_pf).c_str(),
                (tok_ser == tok_pf) ? "EXACT" : "DIFF", max_diff, rmse);

        // 2. Benchmark decode (tg128) & prefill (pp1024, pp4096) for k = 1, 2, 4!
        std::vector<int32_t> p4k(4096);
        for (int i = 0; i < 4096; ++i) p4k[size_t(i)] = 100 + ((i * 7919 + 13) % 50000);

        for (int nl : {1, 2, 4}) {
            if (nl > max_loops) continue;
            // Warmup HIP graph
            reset_state();
            forward_prefill(p_ids.data(), 16, nl, true);
            int32_t tok = h_topk_idx[0];
            forward_decode_t1(tok, nl);
            tok = h_topk_idx[0];

            auto td0 = std::chrono::steady_clock::now();
            for (int s = 0; s < 128; ++s) {
                forward_decode_t1(tok, nl);
                tok = h_topk_idx[0];
            }
            double dts = std::chrono::duration<double>(std::chrono::steady_clock::now() - td0).count();

            reset_state();
            auto tp1 = std::chrono::steady_clock::now();
            forward_prefill(p4k.data(), 1024, nl, true);
            double dt_p1 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp1).count();

            reset_state();
            auto tp4 = std::chrono::steady_clock::now();
            forward_prefill(p4k.data(), 4096, nl, true);
            double dt_p4 = std::chrono::duration<double>(std::chrono::steady_clock::now() - tp4).count();

            fprintf(stderr, "[dory2 bench k=%d (%3dL)] tg128=%.2f tok/s (%.2f ms/tok) | pp1024=%.1f tok/s | pp4096=%.1f tok/s\n",
                    nl, n_input + nl * n_recurrent + n_output,
                    128.0 / dts, 1000.0 * dts / 128.0, 1024.0 / dt_p1, 4096.0 / dt_p4);
        }
        reset_state();
    }

    // Fine-grained HIP-event microprofiler for both T=1 decode (k=4) and T=1024 prefill (k=4)
    void run_microprof() {
        std::lock_guard<std::mutex> lk(mu);
        const int nl = active_n_loops;
        const auto& plan = loop_plans[size_t(nl)];
        auto profile_pass = [&](const char* label, int T) {
            reset_state();
            std::vector<int32_t> toks(static_cast<size_t>(T), 500);
            HELIOS_D2_HIP_CHECK(hipMemcpy(d_tok_ids, toks.data(), size_t(T) * sizeof(int32_t), hipMemcpyHostToDevice));
            int zpos = (T == 1) ? 128 : 0;
            HELIOS_D2_HIP_CHECK(hipMemcpy(d_pos0, &zpos, sizeof(int32_t), hipMemcpyHostToDevice));

            // Warmup once
            enqueue_forward_body(nl, T, zpos, T == 1, true);
            HELIOS_D2_HIP_CHECK(hipStreamSynchronize(stream));

            double ms_embd = 0, ms_norm = 0, ms_adapt = 0, ms_mlp_up = 0, ms_mlp_act = 0, ms_mlp_dn = 0;
            double ms_attn_qkv = 0, ms_attn_core = 0, ms_attn_wo = 0;
            double ms_gdp_vqkz = 0, ms_gdp_ab = 0, ms_gdp_conv = 0, ms_gdp_core = 0, ms_gdp_norm = 0, ms_gdp_out = 0;
            double ms_res = 0, ms_seam = 0, ms_head = 0;

            hipEvent_t e0, e1;
            HELIOS_D2_HIP_CHECK(hipEventCreate(&e0));
            HELIOS_D2_HIP_CHECK(hipEventCreate(&e1));
            auto timed = [&](double& acc, auto fn) {
                HELIOS_D2_HIP_CHECK(hipEventRecord(e0, stream));
                fn();
                HELIOS_D2_HIP_CHECK(hipEventRecord(e1, stream));
                HELIOS_D2_HIP_CHECK(hipEventSynchronize(e1));
                float dt = 0.0f;
                HELIOS_D2_HIP_CHECK(hipEventElapsedTime(&dt, e0, e1));
                acc += double(dt);
            };

            const size_t h_bytes = size_t(T) * n_embd * sizeof(float);
            timed(ms_embd, [&]() {
                dory2::k_d2_gather_embd<<<T, 256, 0, stream>>>(
                    reinterpret_cast<const uint8_t*>(tok_embd.d_ptr), tok_embd.type, tok_embd.rb,
                    d_tok_ids, d_h, T, n_embd);
            });

            auto run_layer_prof = [&](int vl, bool skip_prenorm, const float* next_scale, const float* next_beta) {
                const int p = plan.physical[size_t(vl)];
                const auto& L = phys_layers[size_t(p)];
                const bool has_adapter = (vl >= n_input) && (adapter_rank > 0);
                if (!skip_prenorm) {
                    timed(ms_norm, [&]() {
                        dory2::k_d2_res_next_norm_q8<<<T, 256, 0, stream>>>(
                            d_h, nullptr, nullptr, plan.eff_scale[size_t(vl)], plan.eff_beta[size_t(vl)],
                            d_norm, (T == 1) ? d_x_q8 : nullptr, (T > 1) ? d_x_q8t : nullptr, T, n_embd, eps);
                    });
                }
                bool q8t_ready = (T > 1);
                if (has_adapter) {
                    timed(ms_adapt, [&]() {
                        if (T == 1) {
                            if (L.adapter_down.type == GGML_HALO_Q4_1_128) {
                                dory2::k_d2_adapter_down_gate_t1<true><<<(adapter_rank + 3) / 4, 128, 0, stream>>>(
                                    reinterpret_cast<const uint8_t*>(L.adapter_down.d_ptr), L.adapter_down.rb,
                                    d_x_q8, plan.eff_adapter_gate[size_t(vl)], d_adapt_m, n_embd, adapter_rank);
                                dory2::k_d2_adapter_up_add_q8_t1<true><<<n_embd / 32, 128, 0, stream>>>(
                                    reinterpret_cast<const uint8_t*>(L.adapter_up.d_ptr), L.adapter_up.rb,
                                    d_adapt_m, d_norm, d_x_q8, n_embd);
                            } else {
                                dory2::k_d2_adapter_down_gate_t1<false><<<(adapter_rank + 3) / 4, 128, 0, stream>>>(
                                    reinterpret_cast<const uint8_t*>(L.adapter_down.d_ptr), L.adapter_down.rb,
                                    d_x_q8, plan.eff_adapter_gate[size_t(vl)], d_adapt_m, n_embd, adapter_rank);
                                dory2::k_d2_adapter_up_add_q8_t1<false><<<n_embd / 32, 128, 0, stream>>>(
                                    reinterpret_cast<const uint8_t*>(L.adapter_up.d_ptr), L.adapter_up.rb,
                                    d_adapt_m, d_norm, d_x_q8, n_embd);
                            }
                        } else {
                            linear(L.adapter_down, d_norm, d_x_q8, d_adapt_m, T, true);
                            dory2::k_d2_adapter_gate_to_q8_tile128<<<dim3(adapter_rank >> 7, (T + 15) >> 4), 128, 0, stream>>>(
                                d_adapt_m, plan.eff_adapter_gate[size_t(vl)], d_x_q8t, T, adapter_rank);
                            linear(L.adapter_up, d_adapt_m, d_x_q8, d_adapt_o, T, true);
                            dory2::k_d2_add_to_q8_tile128<<<dim3(n_embd >> 7, (T + 15) >> 4), 128, 0, stream>>>(
                                d_norm, d_adapt_o, d_x_q8t, T, n_embd);
                            q8t_ready = true;
                        }
                    });
                }
                if (L.kind == '-') {
                    if (T > 64 && (L.ffn_up.type == GGML_HALO_Q4_1_128 || L.ffn_up.type == GGML_HALO_Q8_0)) {
                        dim3 g_up((L.ffn_up.N + 127) / 128, (T + 127) / 128);
                        dim3 g_dn((L.ffn_down.N + 127) / 128, (T + 127) / 128);
                        if (L.ffn_up.type == GGML_HALO_Q4_1_128) {
                            timed(ms_mlp_up, [&]() { dory2::k_d2_gemm_q4_128_relu2_q8t_128x128<<<g_up, 256, 0, stream>>>(reinterpret_cast<const uint8_t*>(L.ffn_up.d_ptr), L.ffn_up.rb, d_x_q8t, d_ffn_q8t, L.ffn_up.N, T, L.ffn_up.K); });
                            timed(ms_mlp_dn, [&]() { muse::k_mg_gemm_q4_128_w4a8_128x128<<<g_dn, 256, 0, stream>>>(reinterpret_cast<const uint8_t*>(L.ffn_down.d_ptr), L.ffn_down.rb, d_ffn_q8t, d_tmp, L.ffn_down.N, T, L.ffn_down.K, 1.0f); });
                        } else {
                            timed(ms_mlp_up, [&]() { dory2::k_d2_gemm_q8_w8a8_128x128<true><<<g_up, 256, 0, stream>>>(reinterpret_cast<const uint8_t*>(L.ffn_up.d_ptr), L.ffn_up.rb, d_x_q8t, nullptr, d_ffn_q8t, L.ffn_up.N, T, L.ffn_up.K); });
                            timed(ms_mlp_dn, [&]() { dory2::k_d2_gemm_q8_w8a8_128x128<false><<<g_dn, 256, 0, stream>>>(reinterpret_cast<const uint8_t*>(L.ffn_down.d_ptr), L.ffn_down.rb, d_ffn_q8t, d_tmp, nullptr, L.ffn_down.N, T, L.ffn_down.K); });
                        }
                    } else {
                        timed(ms_mlp_up, [&]() { linear(L.ffn_up, d_norm, d_x_q8, d_ffn_mid, T, q8t_ready); });
                        if (T == 1) {
                            timed(ms_mlp_act, [&]() { dory2::k_d2_relu2_q8<<<dim3(((n_ff / 32) + 7) / 8, 1), 256, 0, stream>>>(d_ffn_mid, d_x_q8, 1, n_ff); });
                            timed(ms_mlp_dn,  [&]() { linear(L.ffn_down, d_ffn_mid, d_x_q8, d_tmp, 1); });
                        } else {
                            timed(ms_mlp_act, [&]() { dory2::k_d2_relu2_to_q8_tile128<<<dim3(n_ff >> 7, (T + 15) >> 4), 128, 0, stream>>>(d_ffn_mid, d_x_q8t, T, n_ff); });
                            timed(ms_mlp_dn,  [&]() { linear(L.ffn_down, d_ffn_mid, d_x_q8, d_tmp, T, true); });
                        }
                    }
                } else if (L.kind == '*') {
                    int q_dim = n_head * head_dim, kv_dim = n_kv_head * head_dim;
                    auto& KVC = kv_slots[size_t(plan.kv_slot[size_t(vl)])];
                    timed(ms_attn_qkv, [&]() { linear(L.wqkv, d_norm, d_x_q8, d_qkv, T, q8t_ready); });
                    timed(ms_attn_core, [&]() {
                        dory2::k_d2_kv_store<<<dim3(n_kv_head, T), head_dim, 0, stream>>>(
                            d_qkv, KVC.k, KVC.v, zpos, (T == 1) ? d_pos0 : nullptr, T, n_kv_head, q_dim, kv_dim);
                        if (T == 1) {
                            dory2::k_d2_attn_decode_t1<<<n_head, 256, 0, stream>>>(
                                d_qkv, KVC.k, KVC.v, d_attn_o, d_x_q8, zpos, d_pos0, n_head, n_kv_head);
                        } else {
                            dory2::k_d2_flash2_wmma<<<dim3((T + 31) / 32, n_head), 128, 0, stream>>>(
                                d_qkv, q_dim + 2 * kv_dim, KVC.k, KVC.v, d_attn_o, zpos, T, n_head, n_kv_head);
                        }
                    });
                    timed(ms_attn_wo, [&]() { linear(L.wo, d_attn_o, d_x_q8, d_tmp, T); });
                } else {
                    auto& GS = gdp_slots[size_t(plan.gdp_slot[size_t(vl)])];
                    timed(ms_gdp_vqkz, [&]() {
                        if (T > 1 && !q8t_ready) { quantize_tile128(d_norm, T, n_embd); q8t_ready = true; }
                        linear(L.gdp_vqkz, d_norm, d_x_q8, d_gdp_vqkz, T, q8t_ready);
                    });
                    if (T == 1) {
                        timed(ms_gdp_ab,   [&]() { linear(L.gdp_ab, d_norm, d_x_q8, d_gdp_ab, 1); });
                        timed(ms_gdp_conv, [&]() { dory2::k_d2_gdp_conv_silu_l2_small<<<44, 128, 0, stream>>>(d_gdp_vqkz, L.ssm_conv1d, GS.conv_state, d_gdp_mix_f32, 1); });
                        timed(ms_gdp_core, [&]() { dory2::k_d2_gdp_recurrent<false><<<96, 256, 0, stream>>>(d_gdp_mix_f32, d_gdp_vqkz, d_gdp_ab, d_gdp_ab + 96, 384, 384, L.ssm_a, L.ssm_dt, GS.ssm_state, d_gdp_out, 1); });
                        timed(ms_gdp_norm, [&]() { dory2::k_d2_gdp_group_norm_q8<<<dim3(8, 1), 128, 0, stream>>>(d_gdp_out, L.ssm_norm, d_x_q8, 1, eps); });
                        timed(ms_gdp_out,  [&]() { linear(L.gdp_out, d_gdp_out, d_x_q8, d_tmp, 1); });
                    } else {
                        int n_chunks = T / 16;
                        timed(ms_gdp_ab,   [&]() { linear(L.gdp_ab, d_norm, d_x_q8, d_gdp_a, T, true, d_gdp_b, 96); });
                        timed(ms_gdp_conv, [&]() {
                            dory2::k_d2_gdp_conv_silu_l2_prefill<<<dim3(22, (T + 15) / 16), 128, 0, stream>>>(d_gdp_vqkz, L.ssm_conv1d, GS.conv_state, d_gdp_mix_fp16, T);
                            dory2::k_d2_gdp_conv_state_update<<<(11264 / 4 + 255) / 256, 256, 0, stream>>>(d_gdp_vqkz, GS.conv_state, T);
                        });
                        timed(ms_gdp_core, [&]() {
                            dory2::k_d2_gdp_wy_phase0_kk<<<dim3(8, n_chunks), 128, 0, stream>>>(
                                d_gdp_mix_fp16, d_wy_KK, d_wy_QKraw, n_chunks);
                            dory2::k_d2_gdp_wy_phase1<<<dim3(96, n_chunks), 128, 0, stream>>>(
                                d_gdp_mix_fp16, d_wy_KK, d_wy_QKraw, d_gdp_a, d_gdp_b, L.ssm_a, L.ssm_dt,
                                d_wy_U, d_wy_W, d_wy_QK, d_wy_G, n_chunks);
                            dory2::k_d2_gdp_wy_phase2<<<96, 128, 0, stream>>>(
                                d_gdp_mix_fp16, d_wy_U, d_wy_W, d_wy_QK, d_wy_G,
                                d_gdp_vqkz, GS.ssm_state, d_gdp_out, n_chunks);
                        });
                        timed(ms_gdp_norm, [&]() { dory2::k_d2_gdp_group_norm_to_q8_tile128<<<dim3(8, (T + 15) >> 4), 128, 0, stream>>>(d_gdp_out, L.ssm_norm, d_x_q8t, T, eps); });
                        timed(ms_gdp_out,  [&]() { linear(L.gdp_out, d_gdp_out, d_x_q8, d_tmp, T, true); });
                    }
                }
                timed(ms_res, [&]() {
                    if (next_scale) {
                        dory2::k_d2_res_next_norm_q8<<<T, 256, 0, stream>>>(
                            d_h, d_tmp, plan.eff_gate[size_t(vl)], next_scale, next_beta,
                            d_norm, (T == 1) ? d_x_q8 : nullptr, (T > 1) ? d_x_q8t : nullptr, T, n_embd, eps);
                    } else {
                        dory2::k_d2_gate_res_add<<<(size_t(T) * n_embd + 255) / 256, 256, 0, stream>>>(
                            d_h, d_tmp, plan.eff_gate[size_t(vl)], T, n_embd);
                    }
                });
            };

            int vl = 0;
            for (int i = 0; i < n_input; ++i) {
                bool hn = (i + 1 < n_input);
                run_layer_prof(vl, i > 0, hn ? plan.eff_scale[size_t(vl + 1)] : nullptr, hn ? plan.eff_beta[size_t(vl + 1)] : nullptr);
                vl++;
            }
            timed(ms_seam, [&]() {
                HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_input_h, d_h, h_bytes, hipMemcpyDeviceToDevice, stream));
                HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_state,   d_h, h_bytes, hipMemcpyDeviceToDevice, stream));
            });
            for (int k = 0; k < nl; ++k) {
                timed(ms_seam, [&]() {
                    dory2::k_d2_loop_entry<<<T, 256, 0, stream>>>(
                        d_state, d_input_h, d_loop_in, d_h,
                        plan.entry_scale[size_t(k)], plan.entry_beta[size_t(k)], plan.input_mix[size_t(k)],
                        T, n_embd, eps);
                });
                for (int i = 0; i < n_recurrent; ++i) {
                    bool hn = (i + 1 < n_recurrent);
                    run_layer_prof(vl, i > 0, hn ? plan.eff_scale[size_t(vl + 1)] : nullptr, hn ? plan.eff_beta[size_t(vl + 1)] : nullptr);
                    vl++;
                }
                timed(ms_seam, [&]() {
                    if (T == 1) {
                        muse::k_mg_quantize_q8<<<dim3(((n_embd / 32) + 7) / 8, 1), 256, 0, stream>>>(d_loop_in, d_x_q8, 1, n_embd);
                        linear(state_update_w, d_loop_in, d_x_q8, d_tmp, 1);
                    } else {
                        linear(state_update_w, d_loop_in, d_x_q8, d_tmp, T);
                    }
                    dory2::k_d2_loop_exit<<<(size_t(T) * n_embd + 255) / 256, 256, 0, stream>>>(
                        d_state, d_h, d_tmp, state_update_b, state_alpha, plan.exit_gate[size_t(k)], T, n_embd);
                });
            }
            timed(ms_seam, [&]() { HELIOS_D2_HIP_CHECK(hipMemcpyAsync(d_h, d_state, h_bytes, hipMemcpyDeviceToDevice, stream)); });
            for (int i = 0; i < n_output; ++i) {
                bool hn = (i + 1 < n_output);
                bool fo = (!hn && T == 1);
                run_layer_prof(vl, i > 0, hn ? plan.eff_scale[size_t(vl + 1)] : (fo ? output_norm : nullptr), hn ? plan.eff_beta[size_t(vl + 1)] : nullptr);
                vl++;
            }
            timed(ms_head, [&]() {
                if (T > 1) {
                    const float* last_h = d_h + size_t(T - 1) * n_embd;
                    dory2::k_d2_res_next_norm_q8<<<1, 256, 0, stream>>>(
                        const_cast<float*>(last_h), nullptr, nullptr, output_norm, nullptr, d_norm, d_x_q8, nullptr, 1, n_embd, eps);
                }
                linear(lm_head, d_norm, d_x_q8, d_logits, 1);
                k_topk32_stage1<<<dim3(32, 1), 256, 0, stream>>>(d_logits, n_vocab, d_topk_tmp_val, d_topk_tmp_idx);
                k_topk32_stage2<<<1, 256, 0, stream>>>(d_topk_tmp_val, d_topk_tmp_idx, d_topk_val, d_topk_idx);
            });

            HELIOS_D2_HIP_CHECK(hipEventDestroy(e0));
            HELIOS_D2_HIP_CHECK(hipEventDestroy(e1));

            double tot = ms_embd + ms_norm + ms_adapt + ms_mlp_up + ms_mlp_act + ms_mlp_dn +
                         ms_attn_qkv + ms_attn_core + ms_attn_wo +
                         ms_gdp_vqkz + ms_gdp_ab + ms_gdp_conv + ms_gdp_core + ms_gdp_norm + ms_gdp_out +
                         ms_res + ms_seam + ms_head;
            fprintf(stderr, "\n[dory2 microprof %s (T=%d, k=%d, %s)] total=%.2f ms (%.1f tok/s):\n",
                    label, T, nl, use_q4_trunk ? "HALO_Q4_1_128" : "HALO_Q8_0", tot, 1000.0 * T / tot);
            fprintf(stderr, "  GDP (56L):   vqkz=%6.2f  ab=%5.2f  conv=%5.2f  core=%6.2f  norm=%5.2f  out=%5.2f  (sum=%6.2f ms, %4.1f%%)\n",
                    ms_gdp_vqkz, ms_gdp_ab, ms_gdp_conv, ms_gdp_core, ms_gdp_norm, ms_gdp_out,
                    ms_gdp_vqkz+ms_gdp_ab+ms_gdp_conv+ms_gdp_core+ms_gdp_norm+ms_gdp_out,
                    100.0*(ms_gdp_vqkz+ms_gdp_ab+ms_gdp_conv+ms_gdp_core+ms_gdp_norm+ms_gdp_out)/tot);
            fprintf(stderr, "  MLP (53L):   up=%6.2f  act=%5.2f  down=%6.2f  (sum=%6.2f ms, %4.1f%%)\n",
                    ms_mlp_up, ms_mlp_act, ms_mlp_dn, ms_mlp_up+ms_mlp_act+ms_mlp_dn, 100.0*(ms_mlp_up+ms_mlp_act+ms_mlp_dn)/tot);
            fprintf(stderr, "  ATTN (15L):  qkv=%5.2f  core=%5.2f  wo=%5.2f  (sum=%6.2f ms, %4.1f%%)\n",
                    ms_attn_qkv, ms_attn_core, ms_attn_wo, ms_attn_qkv+ms_attn_core+ms_attn_wo, 100.0*(ms_attn_qkv+ms_attn_core+ms_attn_wo)/tot);
            fprintf(stderr, "  LOOP/MISC:   adapt=%5.2f  norm=%5.2f  res=%5.2f  seam=%5.2f  head=%5.2f  embd=%4.2f\n",
                    ms_adapt, ms_norm, ms_res, ms_seam, ms_head, ms_embd);
        };
        profile_pass("decode", 1);
        profile_pass("prefill", 1024);
        reset_state();
    }

    std::string memory_json() const {
        std::ostringstream o;
        o << "{\"architecture\":\"dory2\",\"quant\":\"" << (use_q4_trunk ? "HALO_Q4_1_128" : "HALO_Q8_0")
          << "\",\"n_loops\":" << active_n_loops
          << ",\"max_loops\":" << max_loops
          << ",\"n_virtual_layers\":" << (n_input + active_n_loops * n_recurrent + n_output)
          << ",\"kv_cache_mode\":\"" << kv_cache_mode << "\""
          << ",\"max_ctx\":" << max_ctx
          << ",\"cur_pos\":" << cur_pos
          << ",\"gpu_bytes\":" << total_gpu_bytes << "}";
        return o.str();
    }

    std::string metrics_prometheus() const {
        std::ostringstream o;
        o << "# HELP helios_dory2_requests_total Total Dory 2.0 requests served.\n"
          << "# TYPE helios_dory2_requests_total counter\n"
          << "helios_dory2_requests_total " << total_requests.load() << "\n"
          << "# HELP helios_dory2_prompt_tokens_total Total Dory 2.0 prompt tokens processed.\n"
          << "# TYPE helios_dory2_prompt_tokens_total counter\n"
          << "helios_dory2_prompt_tokens_total " << total_prompt_tokens.load() << "\n"
          << "# HELP helios_dory2_generated_tokens_total Total Dory 2.0 generated tokens.\n"
          << "# TYPE helios_dory2_generated_tokens_total counter\n"
          << "helios_dory2_generated_tokens_total " << total_gen_tokens.load() << "\n"
          << "# HELP helios_dory2_gpu_bytes Allocated GPU memory bytes for Dory 2.0.\n"
          << "# TYPE helios_dory2_gpu_bytes gauge\n"
          << "helios_dory2_gpu_bytes " << total_gpu_bytes << "\n";
        return o.str();
    }
};

} // namespace halo
