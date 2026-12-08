#pragma once
// ============================================================================
// Native AMD Framework Desktop / Strix Halo (gfx1151 Radeon 8060S)
// HIP + rocBLAS RDNA 3.5 FP16 WMMA + HIP Graph Backend for
// Cactus Compute Mirage (51.3M) Vision Engine inside Helios
// ============================================================================

#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "mirage_common.hpp"

namespace halo {
namespace mirage {

__device__ __forceinline__ __half hip_store_f16(float x) {
    return __float2half(fminf(fmaxf(x, -65000.0f), 65000.0f));
}

__device__ __forceinline__ uint32_t hip_bitrev9(uint32_t v) {
    uint32_t r = 0u;
    r |= ((v >> 0u) & 1u) << 8u;
    r |= ((v >> 1u) & 1u) << 7u;
    r |= ((v >> 2u) & 1u) << 6u;
    r |= ((v >> 3u) & 1u) << 5u;
    r |= ((v >> 4u) & 1u) << 4u;
    r |= ((v >> 5u) & 1u) << 3u;
    r |= ((v >> 6u) & 1u) << 2u;
    r |= ((v >> 7u) & 1u) << 1u;
    r |= ((v >> 8u) & 1u) << 0u;
    return r;
}

__device__ __forceinline__ uint32_t hip_seq_idx(uint32_t j) {
    return hip_bitrev9(j ^ (j >> 1u));
}

__device__ __forceinline__ float hip_gelu_tanh(float z) {
    float c = 0.7978845608028654f * (z + 0.044715f * z * z * z);
    return 0.5f * z * (1.0f + tanhf(c));
}

// 0. GPU Bilinear Letterbox + Normalization (u8 RGB -> FP32 512x512 [-1, 1], top-left black-0 pad)
__global__ void k_mirage_letterbox_u8_to_f32_hip(
    const uint8_t* __restrict__ src_rgb, float* __restrict__ dst_rgb,
    int orig_w, int orig_h, int resized_w, int resized_h, int pad_x, int pad_y, int canvas_size)
{
    int pix = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
    int total_pix = canvas_size * canvas_size;
    if (pix >= total_pix) return;
    int row_y = pix / canvas_size;
    int col_x = pix % canvas_size;
    size_t out_off = size_t(pix) * 3;
    const float pad_val = -1.0f;
    if (row_y < pad_y || row_y >= pad_y + resized_h || col_x < pad_x || col_x >= pad_x + resized_w) {
        dst_rgb[out_off + 0] = pad_val;
        dst_rgb[out_off + 1] = pad_val;
        dst_rgb[out_off + 2] = pad_val;
        return;
    }
    float x_ratio = float(orig_w) / float(resized_w);
    float y_ratio = float(orig_h) / float(resized_h);
    const float inv_127_5 = 1.0f / 127.5f;
    int dy = row_y - pad_y;
    int dx = col_x - pad_x;
    float sy = fminf(fmaxf((float(dy) + 0.5f) * y_ratio - 0.5f, 0.0f), float(orig_h - 1));
    float sx = fminf(fmaxf((float(dx) + 0.5f) * x_ratio - 0.5f, 0.0f), float(orig_w - 1));
    int y0 = int(floorf(sy));
    int x0 = int(floorf(sx));
    int y1 = (y0 + 1 < orig_h) ? (y0 + 1) : (orig_h - 1);
    int x1 = (x0 + 1 < orig_w) ? (x0 + 1) : (orig_w - 1);
    float fy = sy - float(y0), inv_fy = 1.0f - fy;
    float fx = sx - float(x0), inv_fx = 1.0f - fx;
    float w00 = inv_fx * inv_fy, w01 = fx * inv_fy, w10 = inv_fx * fy, w11 = fx * fy;
    size_t p00 = (size_t(y0) * orig_w + x0) * 3;
    size_t p01 = (size_t(y0) * orig_w + x1) * 3;
    size_t p10 = (size_t(y1) * orig_w + x0) * 3;
    size_t p11 = (size_t(y1) * orig_w + x1) * 3;
    for (int c = 0; c < 3; ++c) {
        float v = w00 * float(src_rgb[p00 + c]) + w01 * float(src_rgb[p01 + c])
                + w10 * float(src_rgb[p10 + c]) + w11 * float(src_rgb[p11 + c]);
        dst_rgb[out_off + c] = v * inv_127_5 - 1.0f;
    }
}

// 1. Fused RGB 3x3 Stride-2 Stem Conv + ZCRMSNorm + SiLU (FP32 RGB -> FP16)
__global__ void k_mirage_rgb_3x3_norm_silu_hip(
    const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ scale,
    __half* __restrict__ outp,
    int batch, int in_h, int in_w, int out_h, int out_w, int out_c, float eps)
{
    int oc = threadIdx.x;
    int ox = blockIdx.y;
    int by = blockIdx.z;
    int b = by / out_h;
    int oy = by % out_h;
    if (oc >= out_c || ox >= out_w || b >= batch) return;

    int iy_base = oy * 2 - 1;
    int ix_base = ox * 2 - 1;
    size_t in_img_base = size_t(b) * in_h * in_w * 3;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int iy = iy_base + kh;
        if (iy < 0 || iy >= in_h) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int ix = ix_base + kw;
            if (ix < 0 || ix >= in_w) continue;
            size_t p_off = in_img_base + (size_t(iy) * in_w + ix) * 3;
            size_t k_off = size_t(kh * 3 + kw) * 3 * out_c;
            acc += inp[p_off + 0] * w[k_off + 0 * out_c + oc]
                 + inp[p_off + 1] * w[k_off + 1 * out_c + oc]
                 + inp[p_off + 2] * w[k_off + 2 * out_c + oc];
        }
    }
    float sq = acc * acc;
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
    float inv_rms = rsqrtf(sq / float(out_c) + eps);
    float v = acc * inv_rms * (1.0f + scale[oc]);
    v = v / (1.0f + expf(-v));
    outp[((size_t(b) * out_h + oy) * out_w + ox) * out_c + oc] = hip_store_f16(v);
}

// 2. Coalesced 3x3 Depthwise Conv (FP16 -> FP16, optional residual add)
__global__ void k_mirage_dw_3x3_hip(
    const __half* __restrict__ inp, const float* __restrict__ w, __half* __restrict__ outp,
    int batch, int in_h, int in_w, int out_h, int out_w, int channels,
    int stride_h, int stride_w, int add_res)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int ox = blockIdx.y;
    int by = blockIdx.z;
    int b = by / out_h;
    int oy = by % out_h;
    if (c >= channels || ox >= out_w || b >= batch) return;

    int iy_base = oy * stride_h - 1;
    int ix_base = ox * stride_w - 1;
    size_t in_img_base = size_t(b) * in_h * in_w * channels;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int iy = iy_base + kh;
        if (iy < 0 || iy >= in_h) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int ix = ix_base + kw;
            if (ix < 0 || ix >= in_w) continue;
            float v = __half2float(inp[in_img_base + (size_t(iy) * in_w + ix) * channels + c]);
            acc += v * w[(kh * 3 + kw) * channels + c];
        }
    }
    size_t out_idx = ((size_t(b) * out_h + oy) * out_w + ox) * channels + c;
    if (add_res) {
        outp[out_idx] = hip_store_f16(__half2float(outp[out_idx]) + acc);
    } else {
        outp[out_idx] = hip_store_f16(acc);
    }
}

// 3. Zero-Centered RMSNorm + Optional SiLU (FP16 -> FP16)
__global__ void k_mirage_zc_rmsnorm_hip(
    const __half* __restrict__ x, const float* __restrict__ s, __half* __restrict__ y,
    int num_rows, int dim, float eps, int apply_silu)
{
    int row = blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= num_rows) return;
    int tid = threadIdx.x;
    size_t base = size_t(row) * dim;

    __shared__ float sm[4];
    float sq = 0.0f;
    for (int c = tid; c < dim; c += 128) {
        float v = __half2float(x[base + c]);
        sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3];
    float inv_rms = rsqrtf(tot / float(dim) + eps);
    for (int c = tid; c < dim; c += 128) {
        float v = __half2float(x[base + c]) * inv_rms * (1.0f + s[c]);
        if (apply_silu) v = v / (1.0f + expf(-v));
        y[base + c] = hip_store_f16(v);
    }
}

// 4. Fused Body Spatial Mixer: SiLU(dw_gate(x) + bg) * (dw_value(x) + bv)
__global__ void k_mirage_body_gated_dw_3x3_hip(
    const __half* __restrict__ inp,
    const float* __restrict__ wg, const float* __restrict__ bg,
    const float* __restrict__ wv, const float* __restrict__ bv,
    __half* __restrict__ outp, int batch, int h, int w, int channels)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int ox = blockIdx.y;
    int by = blockIdx.z;
    int b = by / h;
    int oy = by % h;
    if (c >= channels || ox >= w || b >= batch) return;

    size_t img_base = size_t(b) * h * w * channels;
    float acc_g = bg[c];
    float acc_v = bv[c];
    for (int kh = 0; kh < 3; ++kh) {
        int iy = oy - 1 + kh;
        if (iy < 0 || iy >= h) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int ix = ox - 1 + kw;
            if (ix < 0 || ix >= w) continue;
            float x = __half2float(inp[img_base + (size_t(iy) * w + ix) * channels + c]);
            size_t k_off = size_t(kh * 3 + kw) * channels + c;
            acc_g += x * wg[k_off];
            acc_v += x * wv[k_off];
        }
    }
    float out_v = (acc_g / (1.0f + expf(-acc_g))) * acc_v;
    outp[((size_t(b) * h + oy) * w + ox) * channels + c] = hip_store_f16(out_v);
}

// 5. Wave32 Subgroup-Accelerated 2-Token FP16-Weight HConvGLU with Optional Residual Add
__device__ __forceinline__ void hip_fwht512_fast(uint32_t tid, float v0, float v1, float* s_a, float* s_tmp) {
    float t0 = v0 + v1;
    float t1 = v0 - v1;
    v0 = t0; v1 = t1;
    for (uint32_t mask = 1u; mask <= 8u; mask <<= 1u) {
        float p0 = __shfl_xor(v0, int(mask), 32);
        float p1 = __shfl_xor(v1, int(mask), 32);
        bool lo = (tid & mask) == 0u;
        v0 = lo ? (v0 + p0) : (p0 - v0);
        v1 = lo ? (v1 + p1) : (p1 - v1);
    }
    s_a[tid * 2u]      = v0;
    s_a[tid * 2u + 1u] = v1;
    __syncthreads();

    { uint32_t i0 = (tid >> 5u) * 64u + (tid & 31u), i1 = i0 + 32u; float a = s_a[i0], b = s_a[i1]; s_tmp[i0] = a + b; s_tmp[i1] = a - b; }
    __syncthreads();
    { uint32_t i0 = (tid >> 6u) * 128u + (tid & 63u), i1 = i0 + 64u; float a = s_tmp[i0], b = s_tmp[i1]; s_a[i0] = a + b; s_a[i1] = a - b; }
    __syncthreads();
    { uint32_t i0 = (tid >> 7u) * 256u + (tid & 127u), i1 = i0 + 128u; float a = s_a[i0], b = s_a[i1]; s_tmp[i0] = a + b; s_tmp[i1] = a - b; }
    __syncthreads();
    { float a = s_tmp[tid], b = s_tmp[tid + 256u]; s_a[tid] = a + b; s_a[tid + 256u] = a - b; }
    __syncthreads();
}

__global__ void k_mirage_hconvglu_2tok_hip(
    const __half* __restrict__ x_in,
    const __half* __restrict__ w_gate, const float* __restrict__ b_gate,
    const __half* __restrict__ w_val, const __half* __restrict__ w_out,
    __half* __restrict__ y_io, int num_tokens, int add_residual)
{
    int tok0 = int(blockIdx.x) * 2;
    if (tok0 >= num_tokens) return;
    bool has1 = (tok0 + 1) < num_tokens;

    uint32_t tid = threadIdx.x;
    uint32_t c0 = tid * 2u;
    uint32_t c1 = c0 + 1u;
    uint32_t seq0 = hip_seq_idx(c0);
    uint32_t seq1 = hip_seq_idx(c1);
    const float inv_sqrt_512 = 0.04419417382415922f;

    __shared__ float s_a[512];
    __shared__ float s_tmp[512];
    __shared__ float s_u0[512];
    __shared__ float s_u1[512];

    size_t base0 = size_t(tok0) * 512;
    hip_fwht512_fast(tid, __half2float(x_in[base0 + c0]), __half2float(x_in[base0 + c1]), s_a, s_tmp);
    s_u0[c0] = s_a[seq0] * inv_sqrt_512;
    s_u0[c1] = s_a[seq1] * inv_sqrt_512;

    size_t base1 = size_t(tok0 + 1) * 512;
    if (has1) {
        __syncthreads();
        hip_fwht512_fast(tid, __half2float(x_in[base1 + c0]), __half2float(x_in[base1 + c1]), s_a, s_tmp);
        s_u1[c0] = s_a[seq0] * inv_sqrt_512;
        s_u1[c1] = s_a[seq1] * inv_sqrt_512;
    }
    __syncthreads();

    float bg0 = b_gate[c0], bg1 = b_gate[c1];
    float ag0_0 = bg0, ag1_0 = bg1, av0_0 = 0.0f, av1_0 = 0.0f;
    float ag0_1 = bg0, ag1_1 = bg1, av0_1 = 0.0f, av1_1 = 0.0f;
    int j0 = int(c0), j1 = int(c1);

    for (int tap = 0; tap < 65; ++tap) {
        int t = tap - 32;
        size_t w0 = size_t(tap) * 512 + c0;
        float wg0 = __half2float(w_gate[w0]), wg1 = __half2float(w_gate[w0 + 1]);
        float wv0 = __half2float(w_val[w0]),  wv1 = __half2float(w_val[w0 + 1]);

        int idx0 = j0 + t;
        if (idx0 >= 0 && idx0 < 512) {
            float u0 = s_u0[idx0];
            ag0_0 += wg0 * u0; av0_0 += wv0 * u0;
            if (has1) { float u1 = s_u1[idx0]; ag0_1 += wg0 * u1; av0_1 += wv0 * u1; }
        }
        int idx1 = j1 + t;
        if (idx1 >= 0 && idx1 < 512) {
            float u0 = s_u0[idx1];
            ag1_0 += wg1 * u0; av1_0 += wv1 * u0;
            if (has1) { float u1 = s_u1[idx1]; ag1_1 += wg1 * u1; av1_1 += wv1 * u1; }
        }
    }

    __syncthreads();
    s_u0[c0] = hip_gelu_tanh(ag0_0) * av0_0;
    s_u0[c1] = hip_gelu_tanh(ag1_0) * av1_0;
    if (has1) {
        s_u1[c0] = hip_gelu_tanh(ag0_1) * av0_1;
        s_u1[c1] = hip_gelu_tanh(ag1_1) * av1_1;
    }
    __syncthreads();

    float o0_0 = 0.0f, o1_0 = 0.0f, o0_1 = 0.0f, o1_1 = 0.0f;
    for (int tap = 0; tap < 65; ++tap) {
        int t = tap - 32;
        size_t w0 = size_t(tap) * 512 + c0;
        float wo0 = __half2float(w_out[w0]), wo1 = __half2float(w_out[w0 + 1]);
        int idx0 = j0 + t;
        if (idx0 >= 0 && idx0 < 512) {
            o0_0 += wo0 * s_u0[idx0];
            if (has1) o0_1 += wo0 * s_u1[idx0];
        }
        int idx1 = j1 + t;
        if (idx1 >= 0 && idx1 < 512) {
            o1_0 += wo1 * s_u0[idx1];
            if (has1) o1_1 += wo1 * s_u1[idx1];
        }
    }

    s_tmp[seq0] = o0_0;
    s_tmp[seq1] = o1_0;
    __syncthreads();
    hip_fwht512_fast(tid, s_tmp[c0], s_tmp[c1], s_a, s_tmp);
    float y0_0 = s_a[c0] * inv_sqrt_512;
    float y0_1 = s_a[c1] * inv_sqrt_512;
    if (add_residual) {
        y_io[base0 + c0] = hip_store_f16(__half2float(y_io[base0 + c0]) + y0_0);
        y_io[base0 + c1] = hip_store_f16(__half2float(y_io[base0 + c1]) + y0_1);
    } else {
        y_io[base0 + c0] = hip_store_f16(y0_0);
        y_io[base0 + c1] = hip_store_f16(y0_1);
    }

    if (has1) {
        __syncthreads();
        s_tmp[seq0] = o0_1;
        s_tmp[seq1] = o1_1;
        __syncthreads();
        hip_fwht512_fast(tid, s_tmp[c0], s_tmp[c1], s_a, s_tmp);
        float y1_0 = s_a[c0] * inv_sqrt_512;
        float y1_1 = s_a[c1] * inv_sqrt_512;
        if (add_residual) {
            y_io[base1 + c0] = hip_store_f16(__half2float(y_io[base1 + c0]) + y1_0);
            y_io[base1 + c1] = hip_store_f16(__half2float(y_io[base1 + c1]) + y1_1);
        } else {
            y_io[base1 + c0] = hip_store_f16(y1_0);
            y_io[base1 + c1] = hip_store_f16(y1_1);
        }
    }
}

// 6. Fused ConvNeXt-V2 GRN + Residual Add
__global__ void k_mirage_grn_residual_hip(
    const __half* __restrict__ x, const float* __restrict__ gamma, const float* __restrict__ beta,
    __half* __restrict__ res, int batch, int pixels_per_img, int channels)
{
    int b = blockIdx.x;
    if (b >= batch) return;
    int tid = threadIdx.x;
    int c0 = tid, c1 = tid + 256;
    size_t img_base = size_t(b) * pixels_per_img * channels;

    float sq0 = 0.0f, sq1 = 0.0f;
    for (int p = 0; p < pixels_per_img; ++p) {
        size_t off = img_base + size_t(p) * channels;
        float v0 = __half2float(x[off + c0]);
        float v1 = __half2float(x[off + c1]);
        sq0 += v0 * v0;
        sq1 += v1 * v1;
    }
    float g0 = sqrtf(sq0 + 1e-6f);
    float g1 = sqrtf(sq1 + 1e-6f);

    __shared__ float sm[8];
    float s = g0 + g1;
    for (int mask = 16; mask > 0; mask >>= 1) s += __shfl_xor(s, mask, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = s;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];

    float inv_mean = 1.0f / (tot / float(channels) + 1e-6f);
    float nx0 = g0 * inv_mean, nx1 = g1 * inv_mean;
    float gm0 = gamma[c0], gm1 = gamma[c1];
    float bt0 = beta[c0],  bt1 = beta[c1];

    for (int p = 0; p < pixels_per_img; ++p) {
        size_t off = img_base + size_t(p) * channels;
        float v0 = __half2float(x[off + c0]);
        float v1 = __half2float(x[off + c1]);
        res[off + c0] = hip_store_f16(__half2float(res[off + c0]) + v0 + gm0 * (v0 * nx0) + bt0);
        res[off + c1] = hip_store_f16(__half2float(res[off + c1]) + v1 + gm1 * (v1 * nx1) + bt1);
    }
}

// 7. Pack Top-12 Sequence + Registers & Zero Level Memory
__global__ void k_mirage_pack_top_seq_hip(
    const __half* __restrict__ x, const float* __restrict__ regs,
    __half* __restrict__ seq, __half* __restrict__ level_acc,
    int batch, int n_reg, int dim)
{
    int n_tok = 256 + n_reg;
    size_t total = size_t(batch) * n_tok * dim;
    size_t idx = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (idx >= total) return;
    int c = int(idx % dim);
    size_t t_all = idx / dim;
    int b = int(t_all / n_tok);
    int t = int(t_all % n_tok);
    if (t < 256) {
        size_t x_idx = (size_t(b) * 256 + t) * dim + c;
        seq[idx] = x[x_idx];
        level_acc[x_idx] = __float2half(0.0f);
    } else {
        seq[idx] = hip_store_f16(regs[(t - 256) * dim + c]);
    }
}

// 8. In-Place Q/K ZCRMSNorm + Exact 32-dim Split-Half 2D Axial RoPE
__global__ void k_mirage_top_qk_norm_rope_hip(
    __half* __restrict__ q_buf, __half* __restrict__ k_buf,
    const float* __restrict__ q_scale, const float* __restrict__ k_scale,
    int batch, int n_tok, float rope_theta, float eps)
{
    int row = blockIdx.x;
    if (row >= batch * n_tok) return;
    int tid = threadIdx.x;
    int tok = row % n_tok;
    bool do_rope = (tok < 256);
    float py = float(tok / 16);
    float px = float(tok % 16);

    __shared__ float s_buf[32];
    auto norm_rope = [&](float v, float sc) -> float {
        float sq = v * v;
        for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
        float inv_rms = rsqrtf(sq / 32.0f + eps);
        s_buf[tid] = v * inv_rms * (1.0f + sc);
        __syncthreads();
        if (do_rope) {
            if (tid < 16) {
                int local_i = tid & 7;
                float pos = (tid < 8) ? py : px;
                float freq = powf(rope_theta, -float(2 * local_i) / 16.0f);
                float ang = pos * freq;
                float cs = cosf(ang), sn = sinf(ang);
                float x0 = s_buf[tid], x1 = s_buf[tid + 16];
                s_buf[tid]      = x0 * cs - x1 * sn;
                s_buf[tid + 16] = x0 * sn + x1 * cs;
            }
            __syncthreads();
        }
        return s_buf[tid];
    };

    float qs = q_scale[tid];
    for (int h = 0; h < 4; ++h) {
        size_t base = size_t(row) * 128 + h * 32;
        q_buf[base + tid] = hip_store_f16(norm_rope(__half2float(q_buf[base + tid]), qs));
    }
    size_t kbase = size_t(row) * 32;
    k_buf[kbase + tid] = hip_store_f16(norm_rope(__half2float(k_buf[kbase + tid]), k_scale[tid]));
}

// 9. Top-12 Bidirectional 4-Head / 1-KV-Head GQA + Sigmoid Gate
__global__ void k_mirage_top_gqa_attn_hip(
    const __half* __restrict__ q_buf, const __half* __restrict__ k_buf,
    const __half* __restrict__ v_buf, const __half* __restrict__ gate_buf,
    __half* __restrict__ outp, int batch, int n_tok, float scale)
{
    int head = blockIdx.x;
    int ti = blockIdx.y;
    int b = blockIdx.z;
    if (b >= batch || ti >= n_tok || head >= 4) return;
    int tid = threadIdx.x;

    __shared__ float s_q[32];
    __shared__ float s_scores[264];
    __shared__ float s_red[2];

    size_t q_base = (size_t(b) * n_tok + ti) * 128 + head * 32;
    if (tid < 32) s_q[tid] = __half2float(q_buf[q_base + tid]);
    __syncthreads();

    size_t k_img_base = size_t(b) * n_tok * 32;
    float local_max = -3.402823e38f;
    for (int tj = tid; tj < n_tok; tj += 64) {
        size_t ko = k_img_base + size_t(tj) * 32;
        float dot = 0.0f;
        for (int d = 0; d < 32; ++d) dot += s_q[d] * __half2float(k_buf[ko + d]);
        float sc = dot * scale;
        s_scores[tj] = sc;
        local_max = fmaxf(local_max, sc);
    }
    for (int mask = 16; mask > 0; mask >>= 1) local_max = fmaxf(local_max, __shfl_xor(local_max, mask, 32));
    if ((tid & 31) == 0) s_red[tid >> 5] = local_max;
    __syncthreads();
    float max_s = fmaxf(s_red[0], s_red[1]);

    float local_sum = 0.0f;
    for (int tj = tid; tj < n_tok; tj += 64) {
        float e = expf(s_scores[tj] - max_s);
        s_scores[tj] = e;
        local_sum += e;
    }
    for (int mask = 16; mask > 0; mask >>= 1) local_sum += __shfl_xor(local_sum, mask, 32);
    if ((tid & 31) == 0) s_red[tid >> 5] = local_sum;
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(s_red[0] + s_red[1], 1e-12f);

    size_t v_img_base = size_t(b) * n_tok * 64;
    float acc = 0.0f;
    for (int tj = 0; tj < n_tok; ++tj) {
        acc += (s_scores[tj] * inv_sum) * __half2float(v_buf[v_img_base + size_t(tj) * 64 + tid]);
    }
    size_t out_idx = (size_t(b) * n_tok + ti) * 256 + head * 64 + tid;
    float g = 1.0f / (1.0f + expf(-__half2float(gate_buf[out_idx])));
    outp[out_idx] = hip_store_f16(acc * g);
}

// 10. Scaled In-Place Residual Add
__global__ void k_mirage_scaled_add_hip(
    __half* __restrict__ dst, const __half* __restrict__ src, size_t len, float scale)
{
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= len) return;
    dst[i] = hip_store_f16(__half2float(dst[i]) + scale * __half2float(src[i]));
}

// 11. Top-12 Level Memory Accumulation (layer_idx = 0..11 or -1 for final enc_norm)
__global__ void k_mirage_top_level_accum_hip(
    const __half* __restrict__ seq, const float* __restrict__ l_norm,
    const float* __restrict__ l_gates, __half* __restrict__ level_acc,
    int batch, int n_tok, int layer_idx, float eps)
{
    int gp = blockIdx.x;
    if (gp >= batch * 256) return;
    int b = gp / 256;
    int p = gp % 256;
    int tid = threadIdx.x;
    size_t seq_base = (size_t(b) * n_tok + p) * 512;
    size_t acc_base = size_t(gp) * 512;

    __shared__ float sm[4];
    float sq = 0.0f;
    for (int c = tid; c < 512; c += 128) {
        float v = __half2float(seq[seq_base + c]);
        sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + eps);

    if (layer_idx < 0) {
        for (int c = tid; c < 512; c += 128) {
            float normed = __half2float(seq[seq_base + c]) * inv_rms * (1.0f + l_norm[c]);
            level_acc[acc_base + c] = hip_store_f16(__half2float(level_acc[acc_base + c]) + normed);
        }
    } else {
        size_t gate_base = size_t(layer_idx) * 512;
        for (int c = tid; c < 512; c += 128) {
            float normed = __half2float(seq[seq_base + c]) * inv_rms * (1.0f + l_norm[c]);
            float w = l_gates[gate_base + c];
            level_acc[acc_base + c] = hip_store_f16(__half2float(level_acc[acc_base + c]) + w * normed);
        }
    }
}

// 12. Generic 2x Nearest Upsample + Skip Fuse + Valid Mask (16->32, 32->64, 64->128)
__global__ void k_mirage_upsample2x_fuse_hip(
    const __half* __restrict__ coarse, const __half* __restrict__ fine,
    const float* __restrict__ valid, __half* __restrict__ out_feat,
    int batch, int out_h)
{
    int out_pix = out_h * out_h;
    int pix = blockIdx.y * gridDim.x + blockIdx.x;
    if (pix >= batch * out_pix) return;
    int c = threadIdx.x;
    int b = pix / out_pix;
    int rem = pix % out_pix;
    int y = rem / out_h;
    int x = rem % out_h;
    int coarse_h = out_h >> 1;
    int coarse_pix = coarse_h * coarse_h;

    float m = valid[pix];
    size_t src_c = (size_t(b) * coarse_pix + (y >> 1) * coarse_h + (x >> 1)) * 128 + c;
    size_t dst = size_t(pix) * 128 + c;
    out_feat[dst] = hip_store_f16(m * (__half2float(coarse[src_c]) + __half2float(fine[dst])));
}

// 13. Masked In-Place Residual Add
__global__ void k_mirage_masked_residual_hip(
    __half* __restrict__ feat, const __half* __restrict__ delta, const float* __restrict__ mask,
    int total_pixels, int channels)
{
    int p = blockIdx.y * gridDim.x + blockIdx.x;
    if (p >= total_pixels) return;
    int c = threadIdx.x;
    if (c >= channels) return;
    size_t idx = size_t(p) * channels + c;
    feat[idx] = hip_store_f16(mask[p] * (__half2float(feat[idx]) + __half2float(delta[idx])));
}

// ============================================================================
// Native GPU 8-Layer Autoregressive Scene-Graph Decoder Kernels (HIP Wave32)
// ============================================================================
struct alignas(8) HipHalf4 {
    __half2 lo, hi;
};

struct MirageHipSlotDesc {
    int cy, cx, slot_tid;
    float x0, y0, x1, y1;
};

struct MirageHipDecStepArgs {
    int tok0;
    int tok1;
    int tok2;
    int pos;
    int M;
    int n_obj;
    int n_txt;
    int pad;
};

// D1. Vectorized 64-bit FP16 Matrix-Vector multiply: y[M] = W[M, K] @ x[K]
// 1 Wave32 per output row, 4 waves per block (128 threads/block), K must be multiple of 4.
__global__ void k_mirage_dec_gemv_f16_hip(
    const __half* __restrict__ w_mk, const float* __restrict__ x_k, float* __restrict__ y_m, int M, int K)
{
    int tid = threadIdx.x;
    int wave = tid >> 5;
    int lane = tid & 31;
    int row = int(blockIdx.x) * 4 + wave;
    if (row >= M) return;
    const HipHalf4* wr4 = reinterpret_cast<const HipHalf4*>(w_mk + size_t(row) * K);
    const float4* x4 = reinterpret_cast<const float4*>(x_k);
    int k4 = K >> 2;
    float acc = 0.0f;
    for (int k = lane; k < k4; k += 32) {
        HipHalf4 wv = wr4[k];
        float2 wl = __half22float2(wv.lo);
        float2 wh = __half22float2(wv.hi);
        float4 xv = x4[k];
        acc += wl.x * xv.x + wl.y * xv.y + wh.x * xv.z + wh.y * xv.w;
    }
    for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor(acc, m, 32);
    if (lane == 0) y_m[row] = acc;
}

// D2. Build 256 coarse visual memory cells: mem[p, c] = level_acc[p, c] + pe[p, c]
__global__ void k_mirage_dec_build_cells_hip(
    const __half* __restrict__ level_acc, const float* __restrict__ pe_table, __half* __restrict__ mem_out)
{
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i >= 256 * 512) return;
    mem_out[i] = hip_store_f16(__half2float(level_acc[i]) + pe_table[i]);
}

// D3. Prepare K proposal slot raw features: feat192[K, 192] & ebar[K, 512] (FP16)
__global__ void k_mirage_dec_prep_slots_hip(
    const __half* __restrict__ det_norm, const __half* __restrict__ level_acc,
    const float* __restrict__ v16, const MirageHipSlotDesc* __restrict__ descs, int K,
    __half* __restrict__ out_feat192, __half* __restrict__ out_ebar512)
{
    int k = int(blockIdx.x);
    if (k >= K) return;
    int tid = int(threadIdx.x);
    MirageHipSlotDesc d = descs[k];

    if (tid < 128) {
        out_feat192[size_t(k) * 192 + tid] = det_norm[(size_t(d.cy) * 64 + d.cx) * 128 + tid];
    } else if (tid < 192) {
        int r = tid - 128;
        int ci = r / 16;
        int rem = r % 16;
        bool is_cos = (rem >= 8);
        int fi = rem & 7;
        float coord = (ci == 0) ? d.x0 : ((ci == 1) ? d.y0 : ((ci == 2) ? d.x1 : d.y1));
        float freq = float(1 << fi) * 3.14159265358979323846f;
        float ang = coord * freq;
        out_feat192[size_t(k) * 192 + tid] = hip_store_f16(is_cos ? cosf(ang) : sinf(ang));
    }

    int gx0 = max(0, min(15, int(floorf(d.x0 * 16.0f))));
    int gy0 = max(0, min(15, int(floorf(d.y0 * 16.0f))));
    int gx1 = max(gx0, min(15, int(floorf(d.x1 * 16.0f))));
    int gy1 = max(gy0, min(15, int(floorf(d.y1 * 16.0f))));

    for (int c = tid; c < 512; c += 256) {
        float sum = 0.0f;
        int cnt = 0;
        for (int gy = gy0; gy <= gy1; ++gy) {
            for (int gx = gx0; gx <= gx1; ++gx) {
                if (v16[gy * 16 + gx] > 0.5f) {
                    sum += __half2float(level_acc[size_t(gy * 16 + gx) * 512 + c]);
                    ++cnt;
                }
            }
        }
        if (cnt == 0) {
            int cy16 = max(0, min(15, d.cy / 4));
            int cx16 = max(0, min(15, d.cx / 4));
            sum = __half2float(level_acc[size_t(cy16 * 16 + cx16) * 512 + c]);
            cnt = 1;
        }
        out_ebar512[size_t(k) * 512 + c] = hip_store_f16(sum / float(cnt));
    }
}

// D4. Finalize K slots: mem[256+k] = ZCRMSNorm(proj_a + pool_b, slot_norm) + sqrt(512) * emb[slot_tid]
__global__ void k_mirage_dec_finalize_slots_hip(
    const __half* __restrict__ proj_a, const __half* __restrict__ pool_b, const float* __restrict__ slot_norm,
    const __half* __restrict__ emb_table, const MirageHipSlotDesc* __restrict__ descs, int K,
    __half* __restrict__ mem_slots_out)
{
    int k = int(blockIdx.x);
    if (k >= K) return;
    int tid = int(threadIdx.x);
    int slot_tid = descs[k].slot_tid;
    __shared__ float sm[4];

    float vals[4];
    float sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 128;
        float v = __half2float(proj_a[size_t(k) * 512 + c]) + __half2float(pool_b[size_t(k) * 512 + c]);
        vals[i] = v;
        sq += v * v;
    }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
    const float sqrt512 = 22.627416997969522f;
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 128;
        float normed = vals[i] * inv_rms * (1.0f + slot_norm[c]);
        float e = __half2float(emb_table[size_t(slot_tid) * 512 + c]) * sqrt512;
        mem_slots_out[size_t(k) * 512 + c] = hip_store_f16(normed + e);
    }
}

// D5. In-place Cross-Attn K ZCRMSNorm ([M, 8, 48] FP16)
__global__ void k_mirage_dec_ca_knorm_hip(
    __half* __restrict__ ck_buf, const float* __restrict__ k_norm, int M)
{
    int m = int(blockIdx.x);
    int h = int(blockIdx.y);
    if (m >= M) return;
    int tid = int(threadIdx.x);
    __shared__ float sm[2];
    size_t base = (size_t(m) * 8 + h) * 48;
    float v = (tid < 48) ? __half2float(ck_buf[base + tid]) : 0.0f;
    float sq = v * v;
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
    if (tid < 48) {
        ck_buf[base + tid] = hip_store_f16(v * inv_rms * (1.0f + k_norm[tid]));
    }
}

// D6. Init 4-lane stream from tok0 + gather 2x512 engram rows (FNV-1a orders 2,3 x 2 heads)
__global__ void k_mirage_dec_init_stream_engram_hip(
    const __half* __restrict__ emb_table, const __half* __restrict__ engram_tbl0, const __half* __restrict__ engram_tbl1,
    const MirageHipDecStepArgs* __restrict__ d_args,
    float* __restrict__ stream_4x512, float* __restrict__ engram_e0, float* __restrict__ engram_e1)
{
    int tid = int(threadIdx.x);
    int tok0 = d_args->tok0, tok1 = d_args->tok1, tok2 = d_args->tok2, pos = d_args->pos;
    const float sqrt512 = 22.627416997969522f;
    for (int c = tid; c < 512; c += 256) {
        float v = __half2float(emb_table[size_t(tok0) * 512 + c]) * sqrt512;
        stream_4x512[0 * 512 + c] = v;
        stream_4x512[1 * 512 + c] = v;
        stream_4x512[2 * 512 + c] = v;
        stream_4x512[3 * 512 + c] = v;
    }
    const uint32_t SEED = 0x9E3779B9u;
    const uint32_t PRIME = 0x01000193u;
    uint32_t u0 = uint32_t(tok0), u1 = uint32_t(tok1), u2 = uint32_t(tok2);
    for (int c = tid; c < 512; c += 256) {
        int ti = c / 128;
        int d  = c % 128;
        int order = (ti < 2) ? 2 : 3;
        if (pos < order - 1) {
            engram_e0[c] = 0.0f;
            engram_e1[c] = 0.0f;
        } else {
            uint32_t acc = SEED * uint32_t(ti + 1);
            acc = (acc ^ u0) * PRIME;
            acc = (acc ^ u1) * PRIME;
            if (order == 3) acc = (acc ^ u2) * PRIME;
            acc ^= (acc >> 15u);
            uint32_t row = acc % 18432u;
            size_t off = (size_t(ti) * 18432 + row) * 128 + d;
            engram_e0[c] = __half2float(engram_tbl0[off]);
            engram_e1[c] = __half2float(engram_tbl1[off]);
        }
    }
}

// D7. mHC Pre: nx[2048] = rms_unit(stream), u = sum_n hpre[n] * stream[n], x = u
__global__ void k_mirage_dec_mhc_pre_hip(
    const float* __restrict__ stream_4x512,
    const float* __restrict__ phi_pre_4x2048, const float* __restrict__ b_pre_4, float a_pre, int layer_idx,
    float* __restrict__ nx_2048, float* __restrict__ u_512, float* __restrict__ x_512)
{
    int tid = int(threadIdx.x);
    int wave = tid >> 5;
    int lane = tid & 31;
    __shared__ float sm[8];
    __shared__ float s_hpre[4];

    float sq = 0.0f;
    for (int i = tid; i < 2048; i += 256) {
        float v = stream_4x512[i];
        sq += v * v;
    }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if (lane == 0) sm[wave] = sq;
    __syncthreads();
    float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
    float inv_rms = rsqrtf(tot / 2048.0f + 1e-6f);
    for (int i = tid; i < 2048; i += 256) nx_2048[i] = stream_4x512[i] * inv_rms;
    __syncthreads();

    // Parallel across waves 0..3 (each wave computes 1 of the 4 rows with float4 loads)
    if (wave < 4) {
        const float4* nx4 = reinterpret_cast<const float4*>(nx_2048);
        const float4* pr4 = reinterpret_cast<const float4*>(phi_pre_4x2048 + size_t(wave) * 2048);
        float dot = 0.0f;
        for (int i = lane; i < 512; i += 32) {
            float4 a = nx4[i], b = pr4[i];
            dot += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor(dot, m, 32);
        if (lane == 0) {
            float off = (wave == (layer_idx & 3)) ? 4.0f : -4.0f;
            float z = a_pre * dot + b_pre_4[wave] + off;
            s_hpre[wave] = 1.0f / (1.0f + expf(-z));
        }
    }
    __syncthreads();

    float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
    for (int c = tid; c < 512; c += 256) {
        float uv = h0 * stream_4x512[0 * 512 + c] + h1 * stream_4x512[1 * 512 + c]
                 + h2 * stream_4x512[2 * 512 + c] + h3 * stream_4x512[3 * 512 + c];
        u_512[c] = uv;
        x_512[c] = uv;
    }
}

// D8. Engram apply (at layers 3 and 7)
__global__ void k_mirage_dec_engram_apply_hip(
    float* __restrict__ x_512, const float* __restrict__ ek_512, const float* __restrict__ ev0_cur_512,
    float* __restrict__ ev0_ring_10x512, const float* __restrict__ taps_4x512, const MirageHipDecStepArgs* __restrict__ d_args)
{
    int tid = int(threadIdx.x);
    int pos = d_args->pos;
    int cur_slot = pos % 10;
    for (int c = tid; c < 512; c += 128) ev0_ring_10x512[cur_slot * 512 + c] = ev0_cur_512[c];
    __syncthreads();

    __shared__ float sm[12];
    float sx = 0.0f, sk = 0.0f, dot = 0.0f;
    for (int c = tid; c < 512; c += 128) {
        float xv = x_512[c], kv = ek_512[c];
        sx += xv * xv; sk += kv * kv; dot += xv * kv;
    }
    for (int m = 16; m > 0; m >>= 1) {
        sx += __shfl_xor(sx, m, 32);
        sk += __shfl_xor(sk, m, 32);
        dot += __shfl_xor(dot, m, 32);
    }
    if ((tid & 31) == 0) {
        int w = tid >> 5;
        sm[w] = sx; sm[4 + w] = sk; sm[8 + w] = dot;
    }
    __syncthreads();
    float inv_x = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
    float inv_k = rsqrtf((sm[4] + sm[5] + sm[6] + sm[7]) / 512.0f + 1e-6f);
    float dsum  = sm[8] + sm[9] + sm[10] + sm[11];
    float z = (dsum * inv_x * inv_k) / 22.627416997969522f;
    float alpha = 1.0f / (1.0f + expf(-z));

    for (int c = tid; c < 512; c += 128) {
        float ev = 0.0f;
        for (int j = 0; j < 4; ++j) {
            int off = j * 3;
            if (pos >= off) {
                int slot = (pos - off) % 10;
                ev += taps_4x512[j * 512 + c] * ev0_ring_10x512[slot * 512 + c];
            }
        }
        x_512[c] += alpha * ev;
    }
}

// D9. Single-vector FP32 ZCRMSNorm (dim=512)
__global__ void k_mirage_dec_zc_rmsnorm_f32_hip(
    const float* __restrict__ x, const float* __restrict__ scale, float* __restrict__ y)
{
    int tid = int(threadIdx.x);
    __shared__ float sm[4];
    float sq = 0.0f;
    for (int c = tid; c < 512; c += 128) { float v = x[c]; sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
    for (int c = tid; c < 512; c += 128) y[c] = x[c] * inv * (1.0f + scale[c]);
}

// D10. Self-Attention 3-tap causal conv + QK-norm + RoPE(100000) + KV cache append
__global__ void k_mirage_dec_sa_taps_rope_cache_hip(
    const float* __restrict__ qkvg_1120, float* __restrict__ qkv_ring_3x608,
    const float* __restrict__ q_taps_3x384, const float* __restrict__ k_taps_3x96, const float* __restrict__ v_taps_3x128,
    const float* __restrict__ q_norm_48, const float* __restrict__ k_norm_48,
    float* __restrict__ q_rot_384, __half* __restrict__ k_cache_T_96, __half* __restrict__ v_cache_T_128,
    const MirageHipDecStepArgs* __restrict__ d_args)
{
    int blk = int(blockIdx.x);
    int tid = int(threadIdx.x);
    int pos = d_args->pos;
    int cur = pos % 3;
    int prev1 = (pos + 2) % 3;
    int prev2 = (pos + 1) % 3;
    __shared__ float s_v[64];
    __shared__ float sm[2];

    if (blk < 8) {
        int c = blk * 48 + tid;
        float val = 0.0f;
        if (tid < 48) {
            float cur_v = qkvg_1120[c];
            qkv_ring_3x608[cur * 608 + c] = cur_v;
            val = q_taps_3x384[0 * 384 + c] * cur_v;
            if (pos >= 1) val += q_taps_3x384[1 * 384 + c] * qkv_ring_3x608[prev1 * 608 + c];
            if (pos >= 2) val += q_taps_3x384[2 * 384 + c] * qkv_ring_3x608[prev2 * 608 + c];
        }
        float sq = val * val;
        for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
        if (tid < 48) s_v[tid] = val * inv * (1.0f + q_norm_48[tid]);
        __syncthreads();
        if (tid < 24) {
            float freq = powf(100000.0f, -float(2 * tid) / 48.0f);
            float ang = float(pos) * freq;
            float cs = cosf(ang), sn = sinf(ang);
            float x0 = s_v[tid], x1 = s_v[tid + 24];
            q_rot_384[blk * 48 + tid]      = x0 * cs - x1 * sn;
            q_rot_384[blk * 48 + tid + 24] = x1 * cs + x0 * sn;
        }
    } else {
        int kvh = blk - 8;
        int kc = kvh * 48 + tid;
        float kval = 0.0f;
        if (tid < 48) {
            float cur_k = qkvg_1120[384 + kc];
            qkv_ring_3x608[cur * 608 + 384 + kc] = cur_k;
            kval = k_taps_3x96[0 * 96 + kc] * cur_k;
            if (pos >= 1) kval += k_taps_3x96[1 * 96 + kc] * qkv_ring_3x608[prev1 * 608 + 384 + kc];
            if (pos >= 2) kval += k_taps_3x96[2 * 96 + kc] * qkv_ring_3x608[prev2 * 608 + 384 + kc];
        }
        float sq = kval * kval;
        for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
        if (tid < 48) s_v[tid] = kval * inv * (1.0f + k_norm_48[tid]);
        __syncthreads();
        if (tid < 24) {
            float freq = powf(100000.0f, -float(2 * tid) / 48.0f);
            float ang = float(pos) * freq;
            float cs = cosf(ang), sn = sinf(ang);
            float x0 = s_v[tid], x1 = s_v[tid + 24];
            size_t kbase = size_t(pos) * 96 + kvh * 48;
            k_cache_T_96[kbase + tid]      = hip_store_f16(x0 * cs - x1 * sn);
            k_cache_T_96[kbase + tid + 24] = hip_store_f16(x1 * cs + x0 * sn);
        }
        int vc = kvh * 64 + tid;
        float cur_v = qkvg_1120[480 + vc];
        qkv_ring_3x608[cur * 608 + 480 + vc] = cur_v;
        float vval = v_taps_3x128[0 * 128 + vc] * cur_v;
        if (pos >= 1) vval += v_taps_3x128[1 * 128 + vc] * qkv_ring_3x608[prev1 * 608 + 480 + vc];
        if (pos >= 2) vval += v_taps_3x128[2 * 128 + vc] * qkv_ring_3x608[prev2 * 608 + 480 + vc];
        v_cache_T_128[size_t(pos) * 128 + vc] = hip_store_f16(vval);
    }
}

// D11. Self-Attention GQA (8Q / 2KV, qk=48, v=64) over t=0..pos + sigmoid gate
__global__ void k_mirage_dec_sa_gqa_hip(
    const float* __restrict__ q_rot_384, const __half* __restrict__ k_cache_T_96, const __half* __restrict__ v_cache_T_128,
    const float* __restrict__ gate_512, float* __restrict__ out_512, const MirageHipDecStepArgs* __restrict__ d_args)
{
    int h = int(blockIdx.x);
    int kvh = h >> 2;
    int tid = int(threadIdx.x);
    int seq_len = d_args->pos + 1;
    __shared__ float s_q[48];
    __shared__ float s_sc[1024];
    __shared__ float sm[2];

    if (tid < 48) s_q[tid] = q_rot_384[h * 48 + tid];
    __syncthreads();

    const float scale = 0.14433756729740643f;
    float lmax = -3.402823e38f;
    for (int t = tid; t < seq_len; t += 64) {
        const __half* kt = k_cache_T_96 + size_t(t) * 96 + kvh * 48;
        float dot = 0.0f;
        for (int d = 0; d < 48; ++d) dot += s_q[d] * __half2float(kt[d]);
        float sc = dot * scale;
        s_sc[t] = sc;
        lmax = fmaxf(lmax, sc);
    }
    for (int m = 16; m > 0; m >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, m, 32));
    if ((tid & 31) == 0) sm[tid >> 5] = lmax;
    __syncthreads();
    float gmax = fmaxf(sm[0], sm[1]);

    float lsum = 0.0f;
    for (int t = tid; t < seq_len; t += 64) {
        float e = expf(s_sc[t] - gmax);
        s_sc[t] = e;
        lsum += e;
    }
    for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor(lsum, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = lsum;
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(sm[0] + sm[1], 1e-12f);

    float acc = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        acc += (s_sc[t] * inv_sum) * __half2float(v_cache_T_128[size_t(t) * 128 + kvh * 64 + tid]);
    }
    int out_c = h * 64 + tid;
    float g = 1.0f / (1.0f + expf(-gate_512[out_c]));
    out_512[out_c] = acc * g;
}

// D12. Cross-Attention (8 heads, qk=48, v=64) over M <= 352 visual memory tokens + q_norm + gate
__global__ void k_mirage_dec_ca_attn_hip(
    const float* __restrict__ cqg_896, const float* __restrict__ q_norm_48,
    const __half* __restrict__ ck_M_384, const __half* __restrict__ cv_M_512,
    float* __restrict__ out_512, const MirageHipDecStepArgs* __restrict__ d_args)
{
    int h = int(blockIdx.x);
    int tid = int(threadIdx.x);
    int M = d_args->M;
    __shared__ float s_q[48];
    __shared__ float s_sc[384];
    __shared__ float sm[2];

    float qv = (tid < 48) ? cqg_896[h * 48 + tid] : 0.0f;
    float sq = qv * qv;
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv_q = rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
    if (tid < 48) s_q[tid] = qv * inv_q * (1.0f + q_norm_48[tid]);
    __syncthreads();

    const float scale = 0.14433756729740643f;
    float lmax = -3.402823e38f;
    for (int mi = tid; mi < M; mi += 64) {
        const __half* km = ck_M_384 + size_t(mi) * 384 + h * 48;
        float dot = 0.0f;
        for (int d = 0; d < 48; ++d) dot += s_q[d] * __half2float(km[d]);
        float sc = dot * scale;
        s_sc[mi] = sc;
        lmax = fmaxf(lmax, sc);
    }
    for (int m = 16; m > 0; m >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, m, 32));
    if ((tid & 31) == 0) sm[tid >> 5] = lmax;
    __syncthreads();
    float gmax = fmaxf(sm[0], sm[1]);

    float lsum = 0.0f;
    for (int mi = tid; mi < M; mi += 64) {
        float e = expf(s_sc[mi] - gmax);
        s_sc[mi] = e;
        lsum += e;
    }
    for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor(lsum, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = lsum;
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(sm[0] + sm[1], 1e-12f);

    float acc = 0.0f;
    for (int mi = 0; mi < M; ++mi) {
        acc += (s_sc[mi] * inv_sum) * __half2float(cv_M_512[size_t(mi) * 512 + h * 64 + tid]);
    }
    int out_c = h * 64 + tid;
    float g = 1.0f / (1.0f + expf(-cqg_896[384 + out_c]));
    out_512[out_c] = acc * g;
}

// D13. Post-Attn/Cross ZCRMSNorm + Sigmoid-Gated Residual Add into x[512]
__global__ void k_mirage_dec_post_norm_gated_add_hip(
    float* __restrict__ x_512, const float* __restrict__ delta_512, const float* __restrict__ post_norm_512, float gate_sig)
{
    int tid = int(threadIdx.x);
    __shared__ float sm[4];
    float sq = 0.0f;
    for (int c = tid; c < 512; c += 128) { float v = delta_512[c]; sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
    for (int c = tid; c < 512; c += 128) {
        float n = delta_512[c] * inv * (1.0f + post_norm_512[c]);
        x_512[c] += gate_sig * n;
    }
}

// D14. Entire Fused Hadamard MLP in 1 Workgroup (256 threads)
__global__ void k_mirage_dec_hadamard_mlp_hip(
    float* __restrict__ x_512, const float* __restrict__ pre_norm_512,
    const float* __restrict__ cond_v_512x8, const float* __restrict__ cond_u_8x512,
    const float* __restrict__ d1, const float* __restrict__ d2, const float* __restrict__ b2,
    const float* __restrict__ d3, const float* __restrict__ d4,
    const float* __restrict__ w1a, const float* __restrict__ w1b,
    const float* __restrict__ w2a, const float* __restrict__ w2b,
    const float* __restrict__ w3a, const float* __restrict__ w3b,
    const uint16_t* __restrict__ p1_512, const uint16_t* __restrict__ p2_512)
{
    int tid = int(threadIdx.x);
    __shared__ float s_a[512];
    __shared__ float s_b[512];
    __shared__ float s_sm[8];
    __shared__ float s_c8[8];

    int c0 = tid, c1 = tid + 256;
    float x0 = x_512[c0], x1 = x_512[c1];
    float sq = x0 * x0 + x1 * x1;
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) s_sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sm[0]+s_sm[1]+s_sm[2]+s_sm[3]+s_sm[4]+s_sm[5]+s_sm[6]+s_sm[7]) / 512.0f + 1e-6f);
    float h0 = x0 * inv * (1.0f + pre_norm_512[c0]);
    float h1 = x1 * inv * (1.0f + pre_norm_512[c1]);

    for (int r = 0; r < 8; ++r) {
        float dot = h0 * cond_v_512x8[c0 * 8 + r] + h1 * cond_v_512x8[c1 * 8 + r];
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor(dot, m, 32);
        if ((tid & 31) == 0) s_sm[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) s_c8[r] = s_sm[0]+s_sm[1]+s_sm[2]+s_sm[3]+s_sm[4]+s_sm[5]+s_sm[6]+s_sm[7];
        __syncthreads();
    }
    if (tid == 0) {
        float mx = s_c8[0];
        for (int r = 1; r < 8; ++r) mx = fmaxf(mx, s_c8[r]);
        float sm8 = 0.0f;
        for (int r = 0; r < 8; ++r) { s_c8[r] = expf(s_c8[r] - mx); sm8 += s_c8[r]; }
        float inv8 = 1.0f / sm8;
        for (int r = 0; r < 8; ++r) s_c8[r] *= inv8;
    }
    __syncthreads();

    float cond0 = 1.0f, cond1 = 1.0f;
    for (int r = 0; r < 8; ++r) {
        float w = s_c8[r];
        cond0 += w * cond_u_8x512[r * 512 + c0];
        cond1 += w * cond_u_8x512[r * 512 + c1];
    }

    auto kron_stage = [&](const float* wa, const float* wb) {
        int i0 = c0 >> 5, l0 = c0 & 31;
        int i1 = c1 >> 5, l1 = c1 & 31;
        float t0 = 0.0f, t1 = 0.0f;
        for (int j = 0; j < 32; ++j) {
            t0 += s_a[i0 * 32 + j] * wb[j * 32 + l0];
            t1 += s_a[i1 * 32 + j] * wb[j * 32 + l1];
        }
        s_b[c0] = t0; s_b[c1] = t1;
        __syncthreads();
        float o0 = 0.0f, o1 = 0.0f;
        for (int i = 0; i < 16; ++i) {
            o0 += wa[i * 16 + i0] * s_b[i * 32 + l0];
            o1 += wa[i * 16 + i1] * s_b[i * 32 + l1];
        }
        s_a[c0] = o0; s_a[c1] = o1;
        __syncthreads();
    };

    s_a[c0] = d1[c0] * h0;
    s_a[c1] = d1[c1] * h1;
    __syncthreads();
    kron_stage(w1a, w1b);
    float z1_0 = s_a[p1_512[c0]];
    float z1_1 = s_a[p1_512[c1]];
    __syncthreads();

    float u0 = d2[c0] * cond0 * z1_0 + b2[c0];
    float u1 = d2[c1] * cond1 * z1_1 + b2[c1];
    s_a[c0] = u0 / (1.0f + expf(-u0));
    s_a[c1] = u1 / (1.0f + expf(-u1));
    __syncthreads();
    kron_stage(w2a, w2b);
    float z2_0 = s_a[p2_512[c0]];
    float z2_1 = s_a[p2_512[c1]];
    __syncthreads();

    s_a[c0] = d3[c0] * z2_0;
    s_a[c1] = d3[c1] * z2_1;
    __syncthreads();
    kron_stage(w3a, w3b);
    x_512[c0] = x0 + d4[c0] * s_a[c0];
    x_512[c1] = x1 + d4[c1] * s_a[c1];
}

// D15. mHC Post + 20-iter Log-Space Sinkhorn + 4-Lane Stream Update (parallel across 8 Wave32s!)
__global__ void k_mirage_dec_mhc_post_hip(
    float* __restrict__ stream_4x512, const float* __restrict__ nx_2048,
    const float* __restrict__ u_512, const float* __restrict__ x_512,
    const float* __restrict__ phi_post_4x2048, const float* __restrict__ b_post_4, float a_post,
    const float* __restrict__ phi_res_16x2048, const float* __restrict__ b_res_16, float a_res, int layer_idx)
{
    int tid = int(threadIdx.x);
    int wave = tid >> 5;
    int lane = tid & 31;
    __shared__ float s_hpost[4];
    __shared__ float s_hres[16];

    const float4* nx4 = reinterpret_cast<const float4*>(nx_2048);
    for (int row = wave; row < 20; row += 8) {
        const float4* pr4 = (row < 4)
            ? reinterpret_cast<const float4*>(phi_post_4x2048 + size_t(row) * 2048)
            : reinterpret_cast<const float4*>(phi_res_16x2048 + size_t(row - 4) * 2048);
        float dot = 0.0f;
        for (int i = lane; i < 512; i += 32) {
            float4 a = nx4[i], b = pr4[i];
            dot += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor(dot, m, 32);
        if (lane == 0) {
            if (row < 4) {
                float off = (row == (layer_idx & 3)) ? 0.0f : -4.0f;
                s_hpost[row] = 2.0f / (1.0f + expf(-(a_post * dot + b_post_4[row] + off)));
            } else {
                int k = row - 4;
                s_hres[k] = a_res * dot + b_res_16[k];
            }
        }
    }
    __syncthreads();

    if (tid == 0) {
        float lk[16];
        for (int k = 0; k < 16; ++k) lk[k] = s_hres[k];
        for (int it = 0; it < 20; ++it) {
            for (int r = 0; r < 4; ++r) {
                float mx = fmaxf(fmaxf(lk[r*4+0], lk[r*4+1]), fmaxf(lk[r*4+2], lk[r*4+3]));
                float lse = mx + logf(expf(lk[r*4+0]-mx) + expf(lk[r*4+1]-mx)
                                    + expf(lk[r*4+2]-mx) + expf(lk[r*4+3]-mx));
                for (int c = 0; c < 4; ++c) lk[r*4+c] -= lse;
            }
            for (int c = 0; c < 4; ++c) {
                float mx = fmaxf(fmaxf(lk[0*4+c], lk[1*4+c]), fmaxf(lk[2*4+c], lk[3*4+c]));
                float lse = mx + logf(expf(lk[0*4+c]-mx) + expf(lk[1*4+c]-mx)
                                    + expf(lk[2*4+c]-mx) + expf(lk[3*4+c]-mx));
                for (int r = 0; r < 4; ++r) lk[r*4+c] -= lse;
            }
        }
        for (int k = 0; k < 16; ++k) s_hres[k] = expf(lk[k]);
    }
    __syncthreads();

    for (int c = tid; c < 512; c += 256) {
        float s0 = stream_4x512[0*512+c], s1 = stream_4x512[1*512+c];
        float s2 = stream_4x512[2*512+c], s3 = stream_4x512[3*512+c];
        float y = x_512[c] - u_512[c];
        for (int i = 0; i < 4; ++i) {
            stream_4x512[i*512+c] = s_hres[i*4+0]*s0 + s_hres[i*4+1]*s1
                                  + s_hres[i*4+2]*s2 + s_hres[i*4+3]*s3 + s_hpost[i]*y;
        }
    }
}

// D16. Final Lane Mean + ZCRMSNorm -> h[512]
__global__ void k_mirage_dec_final_norm_hip(
    const float* __restrict__ stream_4x512, const float* __restrict__ final_norm_512, float* __restrict__ out_512)
{
    int tid = int(threadIdx.x);
    __shared__ float sm[4];
    float vals[4];
    float sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 128;
        float m = 0.25f * (stream_4x512[0*512+c] + stream_4x512[1*512+c]
                         + stream_4x512[2*512+c] + stream_4x512[3*512+c]);
        vals[i] = m;
        sq += m * m;
    }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 128;
        out_512[c] = vals[i] * inv * (1.0f + final_norm_512[c]);
    }
}

// D17a. Vectorized 64-bit LM Head ([8299, 512] FP16) + Slot Mask + Block Argmax (260 blocks x 128 threads)
__global__ void k_mirage_dec_lm_head_pass1_hip(
    const __half* __restrict__ emb_8299x512, const float* __restrict__ h_512,
    const MirageHipDecStepArgs* __restrict__ d_args,
    float* __restrict__ blk_vals_260, int* __restrict__ blk_idxs_260)
{
    int blk = int(blockIdx.x);
    int tid = int(threadIdx.x);
    int wave = tid >> 5;
    int lane = tid & 31;
    int num_obj_slots = d_args->n_obj;
    int num_txt_slots = d_args->n_txt;
    __shared__ float4 s_h[128];
    __shared__ float s_bv[4];
    __shared__ int s_bi[4];

    const float4* h4 = reinterpret_cast<const float4*>(h_512);
    s_h[tid] = h4[tid];
    __syncthreads();

    float best_v = -3.402823e38f;
    int best_i = 0;
    int base_row = blk * 32 + wave * 8;
    for (int r = 0; r < 8; ++r) {
        int row = base_row + r;
        if (row >= MIRAGE_FULL_VOCAB) break;
        bool ok = (row < MIRAGE_OBJ_SLOT_BASE)
               || (row >= MIRAGE_OBJ_SLOT_BASE && row < MIRAGE_OBJ_SLOT_BASE + num_obj_slots)
               || (row >= MIRAGE_TXT_SLOT_BASE && row < MIRAGE_TXT_SLOT_BASE + num_txt_slots);
        if (!ok) continue;
        const HipHalf4* wr4 = reinterpret_cast<const HipHalf4*>(emb_8299x512 + size_t(row) * 512);
        float acc = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            HipHalf4 wv = wr4[idx];
            float2 wl = __half22float2(wv.lo);
            float2 wh = __half22float2(wv.hi);
            float4 xv = s_h[idx];
            acc += wl.x * xv.x + wl.y * xv.y + wh.x * xv.z + wh.y * xv.w;
        }
        for (int m = 16; m > 0; m >>= 1) acc += __shfl_xor(acc, m, 32);
        if (lane == 0 && acc > best_v) { best_v = acc; best_i = row; }
    }
    if (lane == 0) { s_bv[wave] = best_v; s_bi[wave] = best_i; }
    __syncthreads();
    if (tid == 0) {
        float bv = s_bv[0]; int bi = s_bi[0];
        for (int w = 1; w < 4; ++w) {
            if (s_bv[w] > bv) { bv = s_bv[w]; bi = s_bi[w]; }
        }
        blk_vals_260[blk] = bv;
        blk_idxs_260[blk] = bi;
    }
}

// D17b. Final 260-block Argmax Reduce (1 block x 32 threads)
__global__ void k_mirage_dec_lm_head_pass2_hip(
    const float* __restrict__ blk_vals_260, const int* __restrict__ blk_idxs_260, int* __restrict__ out_next_tok)
{
    int tid = int(threadIdx.x);
    float bv = -3.402823e38f;
    int bi = 0;
    for (int i = tid; i < 260; i += 32) {
        float v = blk_vals_260[i];
        int idx = blk_idxs_260[i];
        if (v > bv) { bv = v; bi = idx; }
    }
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor(bv, m, 32);
        int oi = __shfl_xor(bi, m, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (tid == 0) out_next_tok[0] = bi;
}

// ============================================================================
// GPU Batched CTC OCR Kernels (`reader/*`, HIP — pure FP32 to prevent FP16 saturation;
// reader activations exceed 1e5 in s3 and 1e8 in 1D blocks!)
// ============================================================================
__global__ void k_mirage_ocr_rgb_3x3_norm_silu_f32_hip(
    const float* __restrict__ inp, const float* __restrict__ w, const float* __restrict__ scale,
    float* __restrict__ outp,
    int batch, int in_h, int in_w, int out_h, int out_w, int out_c, float eps)
{
    int oc = threadIdx.x;
    int ox = blockIdx.y;
    int by = blockIdx.z;
    int b = by / out_h;
    int oy = by % out_h;
    if (oc >= out_c || ox >= out_w || b >= batch) return;

    int iy_base = oy * 2 - 1;
    int ix_base = ox * 2 - 1;
    size_t in_img_base = size_t(b) * in_h * in_w * 3;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int iy = iy_base + kh;
        if (iy < 0 || iy >= in_h) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int ix = ix_base + kw;
            if (ix < 0 || ix >= in_w) continue;
            size_t p_off = in_img_base + (size_t(iy) * in_w + ix) * 3;
            size_t k_off = size_t(kh * 3 + kw) * 3 * out_c;
            acc += inp[p_off + 0] * w[k_off + 0 * out_c + oc]
                 + inp[p_off + 1] * w[k_off + 1 * out_c + oc]
                 + inp[p_off + 2] * w[k_off + 2 * out_c + oc];
        }
    }
    float sq = acc * acc;
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
    float inv_rms = rsqrtf(sq / float(out_c) + eps);
    float v = acc * inv_rms * (1.0f + scale[oc]);
    v = (v >= -80.0f) ? (v / (1.0f + expf(-v))) : 0.0f;
    outp[((size_t(b) * out_h + oy) * out_w + ox) * out_c + oc] = v;
}

__global__ void k_mirage_ocr_dw_3x3_f32_hip(
    const float* __restrict__ inp, const float* __restrict__ w, float* __restrict__ outp,
    int batch, int in_h, int in_w, int out_h, int out_w, int channels,
    int stride_h, int stride_w)
{
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int ox = blockIdx.y;
    int by = blockIdx.z;
    int b = by / out_h;
    int oy = by % out_h;
    if (c >= channels || ox >= out_w || b >= batch) return;

    int iy_base = oy * stride_h - 1;
    int ix_base = ox * stride_w - 1;
    size_t in_img_base = size_t(b) * in_h * in_w * channels;
    float acc = 0.0f;
    for (int kh = 0; kh < 3; ++kh) {
        int iy = iy_base + kh;
        if (iy < 0 || iy >= in_h) continue;
        for (int kw = 0; kw < 3; ++kw) {
            int ix = ix_base + kw;
            if (ix < 0 || ix >= in_w) continue;
            acc += inp[in_img_base + (size_t(iy) * in_w + ix) * channels + c] * w[(kh * 3 + kw) * channels + c];
        }
    }
    outp[((size_t(b) * out_h + oy) * out_w + ox) * channels + c] = acc;
}

__global__ void k_mirage_ocr_zc_rmsnorm_f32_hip(
    const float* __restrict__ x, const float* __restrict__ s, float* __restrict__ y,
    int num_rows, int dim, float eps, int apply_silu)
{
    int row = blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= num_rows) return;
    int tid = threadIdx.x;
    size_t base = size_t(row) * dim;

    __shared__ float sm[4];
    float sq = 0.0f;
    for (int c = tid; c < dim; c += 128) {
        float v = x[base + c];
        sq += v * v;
    }
    for (int mask = 16; mask > 0; mask >>= 1) sq += __shfl_xor(sq, mask, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(dim) + eps);
    for (int c = tid; c < dim; c += 128) {
        float v = x[base + c] * inv_rms * (1.0f + s[c]);
        if (apply_silu) v = (v >= -80.0f) ? (v / (1.0f + expf(-v))) : 0.0f;
        y[base + c] = v;
    }
}

__global__ void k_mirage_ocr_pool_h3_hip(
    const float* __restrict__ inp_n_3_80_384, float* __restrict__ out_n_80_384, int N)
{
    size_t total = size_t(N) * 80 * 384;
    size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    int c = int(idx % 384);
    size_t nt = idx / 384;
    int n = int(nt / 80), t = int(nt % 80);
    size_t base = size_t(n) * 3 * 80 * 384;
    float a = inp_n_3_80_384[base + (size_t(0) * 80 + t) * 384 + c];
    float b = inp_n_3_80_384[base + (size_t(1) * 80 + t) * 384 + c];
    float d = inp_n_3_80_384[base + (size_t(2) * 80 + t) * 384 + c];
    out_n_80_384[idx] = (a + b + d) * (1.0f / 3.0f);
}

__global__ void k_mirage_ocr_dw1d_5_hip(
    const float* __restrict__ inp_n_80_384, const float* __restrict__ w_5x384,
    float* __restrict__ out_n_80_384, int N)
{
    size_t total = size_t(N) * 80 * 384;
    size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    int c = int(idx % 384);
    size_t nt = idx / 384;
    int n = int(nt / 80), t = int(nt % 80);
    size_t base = size_t(n) * 80 * 384;
    float acc = 0.0f;
    for (int dt = -2; dt <= 2; ++dt) {
        int tt = t + dt;
        if (tt >= 0 && tt < 80) {
            acc += inp_n_80_384[base + size_t(tt) * 384 + c] * w_5x384[(dt + 2) * 384 + c];
        }
    }
    out_n_80_384[idx] = acc;
}

__global__ void k_mirage_ocr_swiglu_hip(
    const float* __restrict__ up_n_80_768, float* __restrict__ out_n_80_384, int N)
{
    size_t total = size_t(N) * 80 * 384;
    size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (idx >= total) return;
    int c = int(idx % 384);
    size_t row = idx / 384;
    float u0 = up_n_80_768[row * 768 + c];
    float u1 = up_n_80_768[row * 768 + 384 + c];
    float g = (u1 >= -80.0f) ? (u1 / (1.0f + expf(-u1))) : 0.0f;
    out_n_80_384[idx] = u0 * g;
}

__global__ void k_mirage_ocr_add_hip(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
    if (i < n) dst[i] += src[i];
}

__global__ void k_mirage_ocr_ctc_argmax_hip(
    const float* __restrict__ logits_n80_307, const float* __restrict__ bias_307,
    int* __restrict__ out_ids_n80, int total_frames)
{
    int f = int(blockIdx.x);
    if (f >= total_frames) return;
    int lane = int(threadIdx.x);
    const float* row = logits_n80_307 + size_t(f) * 307;
    float bv = -3.402823e38f;
    int bi = 0;
    for (int c = lane; c < 307; c += 32) {
        float v = row[c] + bias_307[c];
        if (v > bv) { bv = v; bi = c; }
    }
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor(bv, m, 32);
        int oi = __shfl_xor(bi, m, 32);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_ids_n80[f] = bi;
}

// ============================================================================
// Native GPU 2-Token Speculative Verify + 1-Layer MTP Draft Kernels (HIP Wave32)
// ============================================================================
struct MirageHipDec2TokArgs {
    int tok_a, tok_b, tok_m1, tok_m2, pos, M, n_obj, n_txt;
};

struct MirageHipMtpStepArgs {
    int h_slot, tok, pos, M, n_obj, n_txt, pad0, pad1;
};

// M1. Weight-Reuse 2-Token Vectorized 64-bit FP16 GEMV (reads W ONCE for both tokens!)
__global__ void k_mirage_dec_gemv2_f16_hip(
    const __half* __restrict__ w_mk, const float* __restrict__ x_2k, float* __restrict__ y_2m, int M, int K)
{
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    int row = int(blockIdx.x) * 4 + wave;
    if (row >= M) return;
    const HipHalf4* wr4 = reinterpret_cast<const HipHalf4*>(w_mk + size_t(row) * K);
    const float4* x0_4 = reinterpret_cast<const float4*>(x_2k);
    const float4* x1_4 = reinterpret_cast<const float4*>(x_2k + K);
    int k4 = K >> 2;
    float a0 = 0.0f, a1 = 0.0f;
    for (int k = lane; k < k4; k += 32) {
        HipHalf4 wv = wr4[k];
        float2 wl = __half22float2(wv.lo);
        float2 wh = __half22float2(wv.hi);
        float4 u0 = x0_4[k], u1 = x1_4[k];
        a0 += wl.x * u0.x + wl.y * u0.y + wh.x * u0.z + wh.y * u0.w;
        a1 += wl.x * u1.x + wl.y * u1.y + wh.x * u1.z + wh.y * u1.w;
    }
    for (int m = 16; m > 0; m >>= 1) {
        a0 += __shfl_xor(a0, m, 32);
        a1 += __shfl_xor(a1, m, 32);
    }
    if (lane == 0) {
        y_2m[row] = a0;
        y_2m[M + row] = a1;
    }
}

__global__ void k_mirage_dec_init_stream_engram_2tok_hip(
    const __half* __restrict__ emb_table, const __half* __restrict__ engram_tbl0, const __half* __restrict__ engram_tbl1,
    const MirageHipDec2TokArgs* __restrict__ d_args,
    float* __restrict__ stream_2x4x512, float* __restrict__ engram_e0_2x512, float* __restrict__ engram_e1_2x512)
{
    int bi = int(blockIdx.x);
    int tid = int(threadIdx.x);
    int tok0 = (bi == 0) ? d_args->tok_a : d_args->tok_b;
    int tok1 = (bi == 0) ? d_args->tok_m1 : d_args->tok_a;
    int tok2 = (bi == 0) ? d_args->tok_m2 : d_args->tok_m1;
    int pos  = d_args->pos + bi;
    float* st = stream_2x4x512 + size_t(bi) * 2048;
    float* e0 = engram_e0_2x512 + size_t(bi) * 512;
    float* e1 = engram_e1_2x512 + size_t(bi) * 512;

    const float sqrt512 = 22.627416997969522f;
    for (int c = tid; c < 512; c += 256) {
        float v = __half2float(emb_table[size_t(tok0) * 512 + c]) * sqrt512;
        st[0*512+c] = v; st[1*512+c] = v; st[2*512+c] = v; st[3*512+c] = v;
    }
    const uint32_t SEED = 0x9E3779B9u, PRIME = 0x01000193u;
    uint32_t u0 = uint32_t(tok0), u1 = uint32_t(tok1), u2 = uint32_t(tok2);
    for (int c = tid; c < 512; c += 256) {
        int ti = c / 128, d = c % 128, order = (ti < 2) ? 2 : 3;
        if (pos < order - 1) { e0[c] = 0.0f; e1[c] = 0.0f; }
        else {
            uint32_t acc = SEED * uint32_t(ti + 1);
            acc = (acc ^ u0) * PRIME; acc = (acc ^ u1) * PRIME;
            if (order == 3) acc = (acc ^ u2) * PRIME;
            acc ^= (acc >> 15u);
            size_t off = (size_t(ti) * 18432 + (acc % 18432u)) * 128 + d;
            e0[c] = __half2float(engram_tbl0[off]);
            e1[c] = __half2float(engram_tbl1[off]);
        }
    }
}

__global__ void k_mirage_dec_mhc_pre_2tok_hip(
    const float* __restrict__ stream_2x4x512,
    const float* __restrict__ phi_pre_4x2048, const float* __restrict__ b_pre_4, float a_pre, int layer_idx,
    float* __restrict__ nx_2x2048, float* __restrict__ u_2x512, float* __restrict__ x_2x512)
{
    int bi = int(blockIdx.x);
    int tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    const float* st = stream_2x4x512 + size_t(bi) * 2048;
    float* nx = nx_2x2048 + size_t(bi) * 2048;
    float* u  = u_2x512 + size_t(bi) * 512;
    float* x  = x_2x512 + size_t(bi) * 512;
    __shared__ float sm[8];
    __shared__ float s_hpre[4];

    float sq = 0.0f;
    for (int i = tid; i < 2048; i += 256) { float v = st[i]; sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if (lane == 0) sm[wave] = sq;
    __syncthreads();
    float inv_rms = rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7]) / 2048.0f + 1e-6f);
    for (int i = tid; i < 2048; i += 256) nx[i] = st[i] * inv_rms;
    __syncthreads();

    if (wave < 4) {
        const float4* nx4 = reinterpret_cast<const float4*>(nx);
        const float4* pr4 = reinterpret_cast<const float4*>(phi_pre_4x2048 + size_t(wave) * 2048);
        float dot = 0.0f;
        for (int i = lane; i < 512; i += 32) {
            float4 a = nx4[i], b = pr4[i];
            dot += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor(dot, m, 32);
        if (lane == 0) {
            float off = (wave == (layer_idx & 3)) ? 4.0f : -4.0f;
            s_hpre[wave] = 1.0f / (1.0f + expf(-(a_pre * dot + b_pre_4[wave] + off)));
        }
    }
    __syncthreads();
    float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
    for (int c = tid; c < 512; c += 256) {
        float uv = h0*st[0*512+c] + h1*st[1*512+c] + h2*st[2*512+c] + h3*st[3*512+c];
        u[c] = uv; x[c] = uv;
    }
}

__global__ void k_mirage_dec_engram_apply_2tok_hip(
    float* __restrict__ x_2x512, const float* __restrict__ ek_2x512, const float* __restrict__ ev0_cur_2x512,
    float* __restrict__ ev0_ring_10x512, const float* __restrict__ taps_4x512, const MirageHipDec2TokArgs* __restrict__ d_args)
{
    int tid = int(threadIdx.x);
    __shared__ float sm[12];
    for (int bi = 0; bi < 2; ++bi) {
        int pos = d_args->pos + bi;
        float* x = x_2x512 + size_t(bi) * 512;
        const float* ek = ek_2x512 + size_t(bi) * 512;
        const float* ev0 = ev0_cur_2x512 + size_t(bi) * 512;
        int cur_slot = pos % 10;
        for (int c = tid; c < 512; c += 128) ev0_ring_10x512[cur_slot * 512 + c] = ev0[c];
        __syncthreads();
        float sx = 0.0f, sk = 0.0f, dot = 0.0f;
        for (int c = tid; c < 512; c += 128) {
            float xv = x[c], kv = ek[c];
            sx += xv*xv; sk += kv*kv; dot += xv*kv;
        }
        for (int m = 16; m > 0; m >>= 1) {
            sx += __shfl_xor(sx, m, 32); sk += __shfl_xor(sk, m, 32); dot += __shfl_xor(dot, m, 32);
        }
        if ((tid & 31) == 0) {
            int w = tid >> 5;
            sm[w] = sx; sm[4+w] = sk; sm[8+w] = dot;
        }
        __syncthreads();
        float inv_x = rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
        float inv_k = rsqrtf((sm[4]+sm[5]+sm[6]+sm[7]) / 512.0f + 1e-6f);
        float alpha = 1.0f / (1.0f + expf(-((sm[8]+sm[9]+sm[10]+sm[11]) * inv_x * inv_k) / 22.627416997969522f));
        for (int c = tid; c < 512; c += 128) {
            float ev = 0.0f;
            for (int j = 0; j < 4; ++j) {
                int off = j * 3;
                if (pos >= off) ev += taps_4x512[j * 512 + c] * ev0_ring_10x512[((pos - off) % 10) * 512 + c];
            }
            x[c] += alpha * ev;
        }
        __syncthreads();
    }
}

__global__ void k_mirage_dec_zc_rmsnorm_2tok_hip(
    const float* __restrict__ x_2x512, const float* __restrict__ scale_512, float* __restrict__ y_2x512)
{
    int bi = int(blockIdx.x), tid = int(threadIdx.x);
    const float* x = x_2x512 + size_t(bi) * 512;
    float* y = y_2x512 + size_t(bi) * 512;
    __shared__ float sm[4];
    float sq = 0.0f;
    for (int c = tid; c < 512; c += 128) { float v = x[c]; sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
    for (int c = tid; c < 512; c += 128) y[c] = x[c] * inv * (1.0f + scale_512[c]);
}

__global__ void k_mirage_dec_sa_taps_rope_cache_2tok_hip(
    const float* __restrict__ qkvg_2x1120, float* __restrict__ qkv_ring_3x608,
    const float* __restrict__ q_taps_3x384, const float* __restrict__ k_taps_3x96, const float* __restrict__ v_taps_3x128,
    const float* __restrict__ q_norm_48, const float* __restrict__ k_norm_48,
    float* __restrict__ q_rot_2x384, __half* __restrict__ k_cache_T_96, __half* __restrict__ v_cache_T_128,
    const MirageHipDec2TokArgs* __restrict__ d_args)
{
    int blk = int(blockIdx.x), tid = int(threadIdx.x);
    __shared__ float s_v[64];
    __shared__ float sm[2];
    for (int bi = 0; bi < 2; ++bi) {
        int pos = d_args->pos + bi;
        int cur = pos % 3, prev1 = (pos + 2) % 3, prev2 = (pos + 1) % 3;
        const float* qkvg = qkvg_2x1120 + size_t(bi) * 1120;
        float* qrot = q_rot_2x384 + size_t(bi) * 384;
        if (blk < 8) {
            int c = blk * 48 + tid;
            float val = 0.0f;
            if (tid < 48) {
                float cur_v = qkvg[c];
                qkv_ring_3x608[cur * 608 + c] = cur_v;
                val = q_taps_3x384[0 * 384 + c] * cur_v;
                if (pos >= 1) val += q_taps_3x384[1 * 384 + c] * qkv_ring_3x608[prev1 * 608 + c];
                if (pos >= 2) val += q_taps_3x384[2 * 384 + c] * qkv_ring_3x608[prev2 * 608 + c];
            }
            float sq = val * val;
            for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
            if ((tid & 31) == 0) sm[tid >> 5] = sq;
            __syncthreads();
            float inv = rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
            if (tid < 48) s_v[tid] = val * inv * (1.0f + q_norm_48[tid]);
            __syncthreads();
            if (tid < 24) {
                float ang = float(pos) * powf(100000.0f, -float(2 * tid) / 48.0f);
                float cs = cosf(ang), sn = sinf(ang);
                float x0 = s_v[tid], x1 = s_v[tid + 24];
                qrot[blk * 48 + tid]      = x0 * cs - x1 * sn;
                qrot[blk * 48 + tid + 24] = x1 * cs + x0 * sn;
            }
        } else {
            int kvh = blk - 8;
            int kc = kvh * 48 + tid;
            float kval = 0.0f;
            if (tid < 48) {
                float cur_k = qkvg[384 + kc];
                qkv_ring_3x608[cur * 608 + 384 + kc] = cur_k;
                kval = k_taps_3x96[0 * 96 + kc] * cur_k;
                if (pos >= 1) kval += k_taps_3x96[1 * 96 + kc] * qkv_ring_3x608[prev1 * 608 + 384 + kc];
                if (pos >= 2) kval += k_taps_3x96[2 * 96 + kc] * qkv_ring_3x608[prev2 * 608 + 384 + kc];
            }
            float sq = kval * kval;
            for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
            if ((tid & 31) == 0) sm[tid >> 5] = sq;
            __syncthreads();
            float inv = rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
            if (tid < 48) s_v[tid] = kval * inv * (1.0f + k_norm_48[tid]);
            __syncthreads();
            if (tid < 24) {
                float ang = float(pos) * powf(100000.0f, -float(2 * tid) / 48.0f);
                float cs = cosf(ang), sn = sinf(ang);
                float x0 = s_v[tid], x1 = s_v[tid + 24];
                size_t kbase = size_t(pos) * 96 + kvh * 48;
                k_cache_T_96[kbase + tid]      = hip_store_f16(x0 * cs - x1 * sn);
                k_cache_T_96[kbase + tid + 24] = hip_store_f16(x1 * cs + x0 * sn);
            }
            int vc = kvh * 64 + tid;
            float cur_v = qkvg[480 + vc];
            qkv_ring_3x608[cur * 608 + 480 + vc] = cur_v;
            float vval = v_taps_3x128[0 * 128 + vc] * cur_v;
            if (pos >= 1) vval += v_taps_3x128[1 * 128 + vc] * qkv_ring_3x608[prev1 * 608 + 480 + vc];
            if (pos >= 2) vval += v_taps_3x128[2 * 128 + vc] * qkv_ring_3x608[prev2 * 608 + 480 + vc];
            v_cache_T_128[size_t(pos) * 128 + vc] = hip_store_f16(vval);
        }
        __syncthreads();
    }
}

__global__ void k_mirage_dec_sa_gqa_2tok_hip(
    const float* __restrict__ q_rot_2x384, const __half* __restrict__ k_cache_T_96, const __half* __restrict__ v_cache_T_128,
    const float* __restrict__ qkvg_2x1120, float* __restrict__ out_2x512, const MirageHipDec2TokArgs* __restrict__ d_args)
{
    int h = int(blockIdx.x), bi = int(blockIdx.y), kvh = h >> 2, tid = int(threadIdx.x);
    int seq_len = d_args->pos + bi + 1;
    __shared__ float s_q[48];
    __shared__ float s_sc[1024];
    __shared__ float sm[2];
    if (tid < 48) s_q[tid] = q_rot_2x384[size_t(bi) * 384 + h * 48 + tid];
    __syncthreads();

    const float scale = 0.14433756729740643f;
    float lmax = -3.402823e38f;
    for (int t = tid; t < seq_len; t += 64) {
        const __half* kt = k_cache_T_96 + size_t(t) * 96 + kvh * 48;
        float dot = 0.0f;
        for (int d = 0; d < 48; ++d) dot += s_q[d] * __half2float(kt[d]);
        float sc = dot * scale;
        s_sc[t] = sc; lmax = fmaxf(lmax, sc);
    }
    for (int m = 16; m > 0; m >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, m, 32));
    if ((tid & 31) == 0) sm[tid >> 5] = lmax;
    __syncthreads();
    float gmax = fmaxf(sm[0], sm[1]);

    float lsum = 0.0f;
    for (int t = tid; t < seq_len; t += 64) {
        float e = expf(s_sc[t] - gmax);
        s_sc[t] = e; lsum += e;
    }
    for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor(lsum, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = lsum;
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(sm[0] + sm[1], 1e-12f);

    float acc = 0.0f;
    for (int t = 0; t < seq_len; ++t) {
        acc += (s_sc[t] * inv_sum) * __half2float(v_cache_T_128[size_t(t) * 128 + kvh * 64 + tid]);
    }
    int out_c = h * 64 + tid;
    float g = 1.0f / (1.0f + expf(-qkvg_2x1120[size_t(bi) * 1120 + 608 + out_c]));
    out_2x512[size_t(bi) * 512 + out_c] = acc * g;
}

__global__ void k_mirage_dec_ca_attn_2tok_hip(
    const float* __restrict__ cqg_2x896, const float* __restrict__ q_norm_48,
    const __half* __restrict__ ck_M_384, const __half* __restrict__ cv_M_512,
    float* __restrict__ out_2x512, const MirageHipDec2TokArgs* __restrict__ d_args)
{
    int h = int(blockIdx.x), bi = int(blockIdx.y), tid = int(threadIdx.x);
    int M = d_args->M;
    const float* cqg = cqg_2x896 + size_t(bi) * 896;
    __shared__ float s_q[48];
    __shared__ float s_sc[384];
    __shared__ float sm[2];

    float qv = (tid < 48) ? cqg[h * 48 + tid] : 0.0f;
    float sq = qv * qv;
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv_q = rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
    if (tid < 48) s_q[tid] = qv * inv_q * (1.0f + q_norm_48[tid]);
    __syncthreads();

    const float scale = 0.14433756729740643f;
    float lmax = -3.402823e38f;
    for (int mi = tid; mi < M; mi += 64) {
        const __half* km = ck_M_384 + size_t(mi) * 384 + h * 48;
        float dot = 0.0f;
        for (int d = 0; d < 48; ++d) dot += s_q[d] * __half2float(km[d]);
        float sc = dot * scale;
        s_sc[mi] = sc; lmax = fmaxf(lmax, sc);
    }
    for (int m = 16; m > 0; m >>= 1) lmax = fmaxf(lmax, __shfl_xor(lmax, m, 32));
    if ((tid & 31) == 0) sm[tid >> 5] = lmax;
    __syncthreads();
    float gmax = fmaxf(sm[0], sm[1]);

    float lsum = 0.0f;
    for (int mi = tid; mi < M; mi += 64) {
        float e = expf(s_sc[mi] - gmax);
        s_sc[mi] = e; lsum += e;
    }
    for (int m = 16; m > 0; m >>= 1) lsum += __shfl_xor(lsum, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = lsum;
    __syncthreads();
    float inv_sum = 1.0f / fmaxf(sm[0] + sm[1], 1e-12f);

    float acc = 0.0f;
    for (int mi = 0; mi < M; ++mi) {
        acc += (s_sc[mi] * inv_sum) * __half2float(cv_M_512[size_t(mi) * 512 + h * 64 + tid]);
    }
    int out_c = h * 64 + tid;
    float g = 1.0f / (1.0f + expf(-cqg[384 + out_c]));
    out_2x512[size_t(bi) * 512 + out_c] = acc * g;
}

__global__ void k_mirage_dec_post_norm_gated_add_2tok_hip(
    float* __restrict__ x_2x512, const float* __restrict__ delta_2x512, const float* __restrict__ post_norm_512, float gate_sig)
{
    int bi = int(blockIdx.x), tid = int(threadIdx.x);
    float* x = x_2x512 + size_t(bi) * 512;
    const float* d = delta_2x512 + size_t(bi) * 512;
    __shared__ float sm[4];
    float sq = 0.0f;
    for (int c = tid; c < 512; c += 128) { float v = d[c]; sq += v * v; }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
    for (int c = tid; c < 512; c += 128) x[c] += gate_sig * (d[c] * inv * (1.0f + post_norm_512[c]));
}

__global__ void k_mirage_dec_hadamard_mlp_2tok_hip(
    float* __restrict__ x_2x512, const float* __restrict__ pre_norm_512,
    const float* __restrict__ cond_v_512x8, const float* __restrict__ cond_u_8x512,
    const float* __restrict__ d1, const float* __restrict__ d2, const float* __restrict__ b2,
    const float* __restrict__ d3, const float* __restrict__ d4,
    const float* __restrict__ w1a, const float* __restrict__ w1b,
    const float* __restrict__ w2a, const float* __restrict__ w2b,
    const float* __restrict__ w3a, const float* __restrict__ w3b,
    const uint16_t* __restrict__ p1_512, const uint16_t* __restrict__ p2_512)
{
    int bi = int(blockIdx.x), tid = int(threadIdx.x);
    float* x = x_2x512 + size_t(bi) * 512;
    __shared__ float s_a[512];
    __shared__ float s_b[512];
    __shared__ float s_sm[8];
    __shared__ float s_c8[8];

    int c0 = tid, c1 = tid + 256;
    float x0 = x[c0], x1 = x[c1];
    float sq = x0 * x0 + x1 * x1;
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) s_sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((s_sm[0]+s_sm[1]+s_sm[2]+s_sm[3]+s_sm[4]+s_sm[5]+s_sm[6]+s_sm[7]) / 512.0f + 1e-6f);
    float h0 = x0 * inv * (1.0f + pre_norm_512[c0]);
    float h1 = x1 * inv * (1.0f + pre_norm_512[c1]);

    for (int r = 0; r < 8; ++r) {
        float dot = h0 * cond_v_512x8[c0 * 8 + r] + h1 * cond_v_512x8[c1 * 8 + r];
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor(dot, m, 32);
        if ((tid & 31) == 0) s_sm[tid >> 5] = dot;
        __syncthreads();
        if (tid == 0) s_c8[r] = s_sm[0]+s_sm[1]+s_sm[2]+s_sm[3]+s_sm[4]+s_sm[5]+s_sm[6]+s_sm[7];
        __syncthreads();
    }
    if (tid == 0) {
        float mx = s_c8[0];
        for (int r = 1; r < 8; ++r) mx = fmaxf(mx, s_c8[r]);
        float sm8 = 0.0f;
        for (int r = 0; r < 8; ++r) { s_c8[r] = expf(s_c8[r] - mx); sm8 += s_c8[r]; }
        float inv8 = 1.0f / sm8;
        for (int r = 0; r < 8; ++r) s_c8[r] *= inv8;
    }
    __syncthreads();

    float cond0 = 1.0f, cond1 = 1.0f;
    for (int r = 0; r < 8; ++r) {
        float w = s_c8[r];
        cond0 += w * cond_u_8x512[r * 512 + c0];
        cond1 += w * cond_u_8x512[r * 512 + c1];
    }
    auto kron_stage = [&](const float* wa, const float* wb) {
        int i0 = c0 >> 5, l0 = c0 & 31, i1 = c1 >> 5, l1 = c1 & 31;
        float t0 = 0.0f, t1 = 0.0f;
        for (int j = 0; j < 32; ++j) {
            t0 += s_a[i0 * 32 + j] * wb[j * 32 + l0];
            t1 += s_a[i1 * 32 + j] * wb[j * 32 + l1];
        }
        s_b[c0] = t0; s_b[c1] = t1;
        __syncthreads();
        float o0 = 0.0f, o1 = 0.0f;
        for (int i = 0; i < 16; ++i) {
            o0 += wa[i * 16 + i0] * s_b[i * 32 + l0];
            o1 += wa[i * 16 + i1] * s_b[i * 32 + l1];
        }
        s_a[c0] = o0; s_a[c1] = o1;
        __syncthreads();
    };
    s_a[c0] = d1[c0] * h0; s_a[c1] = d1[c1] * h1;
    __syncthreads();
    kron_stage(w1a, w1b);
    float z1_0 = s_a[p1_512[c0]], z1_1 = s_a[p1_512[c1]];
    __syncthreads();
    float u0 = d2[c0] * cond0 * z1_0 + b2[c0], u1 = d2[c1] * cond1 * z1_1 + b2[c1];
    s_a[c0] = u0 / (1.0f + expf(-u0)); s_a[c1] = u1 / (1.0f + expf(-u1));
    __syncthreads();
    kron_stage(w2a, w2b);
    float z2_0 = s_a[p2_512[c0]], z2_1 = s_a[p2_512[c1]];
    __syncthreads();
    s_a[c0] = d3[c0] * z2_0; s_a[c1] = d3[c1] * z2_1;
    __syncthreads();
    kron_stage(w3a, w3b);
    x[c0] = x0 + d4[c0] * s_a[c0];
    x[c1] = x1 + d4[c1] * s_a[c1];
}

__global__ void k_mirage_dec_mhc_post_2tok_hip(
    float* __restrict__ stream_2x4x512, const float* __restrict__ nx_2x2048,
    const float* __restrict__ u_2x512, const float* __restrict__ x_2x512,
    const float* __restrict__ phi_post_4x2048, const float* __restrict__ b_post_4, float a_post,
    const float* __restrict__ phi_res_16x2048, const float* __restrict__ b_res_16, float a_res, int layer_idx)
{
    int bi = int(blockIdx.x), tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    float* st = stream_2x4x512 + size_t(bi) * 2048;
    const float* nx = nx_2x2048 + size_t(bi) * 2048;
    const float* u  = u_2x512 + size_t(bi) * 512;
    const float* x  = x_2x512 + size_t(bi) * 512;
    __shared__ float s_hpost[4];
    __shared__ float s_hres[16];

    const float4* nx4 = reinterpret_cast<const float4*>(nx);
    for (int row = wave; row < 20; row += 8) {
        const float4* pr4 = (row < 4)
            ? reinterpret_cast<const float4*>(phi_post_4x2048 + size_t(row) * 2048)
            : reinterpret_cast<const float4*>(phi_res_16x2048 + size_t(row - 4) * 2048);
        float dot = 0.0f;
        for (int i = lane; i < 512; i += 32) {
            float4 a = nx4[i], b = pr4[i];
            dot += a.x*b.x + a.y*b.y + a.z*b.z + a.w*b.w;
        }
        for (int m = 16; m > 0; m >>= 1) dot += __shfl_xor(dot, m, 32);
        if (lane == 0) {
            if (row < 4) {
                float off = (row == (layer_idx & 3)) ? 0.0f : -4.0f;
                s_hpost[row] = 2.0f / (1.0f + expf(-(a_post * dot + b_post_4[row] + off)));
            } else {
                s_hres[row - 4] = a_res * dot + b_res_16[row - 4];
            }
        }
    }
    __syncthreads();
    if (tid == 0) {
        float lk[16];
        for (int k = 0; k < 16; ++k) lk[k] = s_hres[k];
        for (int it = 0; it < 20; ++it) {
            for (int r = 0; r < 4; ++r) {
                float mx = fmaxf(fmaxf(lk[r*4+0], lk[r*4+1]), fmaxf(lk[r*4+2], lk[r*4+3]));
                float lse = mx + logf(expf(lk[r*4+0]-mx) + expf(lk[r*4+1]-mx) + expf(lk[r*4+2]-mx) + expf(lk[r*4+3]-mx));
                for (int c = 0; c < 4; ++c) lk[r*4+c] -= lse;
            }
            for (int c = 0; c < 4; ++c) {
                float mx = fmaxf(fmaxf(lk[0*4+c], lk[1*4+c]), fmaxf(lk[2*4+c], lk[3*4+c]));
                float lse = mx + logf(expf(lk[0*4+c]-mx) + expf(lk[1*4+c]-mx) + expf(lk[2*4+c]-mx) + expf(lk[3*4+c]-mx));
                for (int r = 0; r < 4; ++r) lk[r*4+c] -= lse;
            }
        }
        for (int k = 0; k < 16; ++k) s_hres[k] = expf(lk[k]);
    }
    __syncthreads();
    for (int c = tid; c < 512; c += 256) {
        float s0 = st[0*512+c], s1 = st[1*512+c], s2 = st[2*512+c], s3 = st[3*512+c];
        float y = x[c] - u[c];
        for (int i = 0; i < 4; ++i) {
            st[i*512+c] = s_hres[i*4+0]*s0 + s_hres[i*4+1]*s1 + s_hres[i*4+2]*s2 + s_hres[i*4+3]*s3 + s_hpost[i]*y;
        }
    }
}

__global__ void k_mirage_dec_final_norm_2tok_hip(
    const float* __restrict__ stream_2x4x512, const float* __restrict__ final_norm_512, float* __restrict__ out_2x512)
{
    int bi = int(blockIdx.x), tid = int(threadIdx.x);
    const float* st = stream_2x4x512 + size_t(bi) * 2048;
    float* out = out_2x512 + size_t(bi) * 512;
    __shared__ float sm[4];
    float vals[4], sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 128;
        float m = 0.25f * (st[0*512+c] + st[1*512+c] + st[2*512+c] + st[3*512+c]);
        vals[i] = m; sq += m * m;
    }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 128;
        out[c] = vals[i] * inv * (1.0f + final_norm_512[c]);
    }
}

__global__ void k_mirage_dec_lm_head_pass1_2tok_hip(
    const __half* __restrict__ emb_8299x512, const float* __restrict__ h_2x512,
    const MirageHipDec2TokArgs* __restrict__ d_args,
    float* __restrict__ blk_vals_520, int* __restrict__ blk_idxs_520)
{
    int blk = int(blockIdx.x), tid = int(threadIdx.x), wave = tid >> 5, lane = tid & 31;
    int num_obj_slots = d_args->n_obj, num_txt_slots = d_args->n_txt;
    __shared__ float4 s_h0[128];
    __shared__ float4 s_h1[128];
    __shared__ float s_bv0[4], s_bv1[4];
    __shared__ int s_bi0[4], s_bi1[4];

    s_h0[tid] = reinterpret_cast<const float4*>(h_2x512)[tid];
    s_h1[tid] = reinterpret_cast<const float4*>(h_2x512 + 512)[tid];
    __syncthreads();

    float bv0 = -3.402823e38f, bv1 = -3.402823e38f;
    int bi0 = 0, bi1 = 0;
    int base_row = blk * 32 + wave * 8;
    for (int r = 0; r < 8; ++r) {
        int row = base_row + r;
        if (row >= MIRAGE_FULL_VOCAB) break;
        bool ok = (row < MIRAGE_OBJ_SLOT_BASE)
               || (row >= MIRAGE_OBJ_SLOT_BASE && row < MIRAGE_OBJ_SLOT_BASE + num_obj_slots)
               || (row >= MIRAGE_TXT_SLOT_BASE && row < MIRAGE_TXT_SLOT_BASE + num_txt_slots);
        if (!ok) continue;
        const HipHalf4* wr4 = reinterpret_cast<const HipHalf4*>(emb_8299x512 + size_t(row) * 512);
        float a0 = 0.0f, a1 = 0.0f;
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            int idx = lane + c * 32;
            HipHalf4 wv = wr4[idx];
            float2 wl = __half22float2(wv.lo), wh = __half22float2(wv.hi);
            float4 u0 = s_h0[idx], u1 = s_h1[idx];
            a0 += wl.x*u0.x + wl.y*u0.y + wh.x*u0.z + wh.y*u0.w;
            a1 += wl.x*u1.x + wl.y*u1.y + wh.x*u1.z + wh.y*u1.w;
        }
        for (int m = 16; m > 0; m >>= 1) {
            a0 += __shfl_xor(a0, m, 32);
            a1 += __shfl_xor(a1, m, 32);
        }
        if (lane == 0) {
            if (a0 > bv0) { bv0 = a0; bi0 = row; }
            if (a1 > bv1) { bv1 = a1; bi1 = row; }
        }
    }
    if (lane == 0) { s_bv0[wave] = bv0; s_bi0[wave] = bi0; s_bv1[wave] = bv1; s_bi1[wave] = bi1; }
    __syncthreads();
    if (tid == 0) {
        float v0 = s_bv0[0], v1 = s_bv1[0]; int i0 = s_bi0[0], i1 = s_bi1[0];
        for (int w = 1; w < 4; ++w) {
            if (s_bv0[w] > v0) { v0 = s_bv0[w]; i0 = s_bi0[w]; }
            if (s_bv1[w] > v1) { v1 = s_bv1[w]; i1 = s_bi1[w]; }
        }
        blk_vals_520[blk] = v0; blk_idxs_520[blk] = i0;
        blk_vals_520[260 + blk] = v1; blk_idxs_520[260 + blk] = i1;
    }
}

__global__ void k_mirage_dec_lm_head_pass2_2tok_hip(
    const float* __restrict__ blk_vals_520, const int* __restrict__ blk_idxs_520, int* __restrict__ out_next_tok_2)
{
    int bi = int(blockIdx.x), lane = int(threadIdx.x);
    const float* bvals = blk_vals_520 + bi * 260;
    const int* bidxs = blk_idxs_520 + bi * 260;
    float bv = -3.402823e38f; int idx = 0;
    for (int i = lane; i < 260; i += 32) {
        float v = bvals[i];
        if (v > bv) { bv = v; idx = bidxs[i]; }
    }
    for (int m = 16; m > 0; m >>= 1) {
        float ov = __shfl_xor(bv, m, 32);
        int oi = __shfl_xor(idx, m, 32);
        if (ov > bv || (ov == bv && oi < idx)) { bv = ov; idx = oi; }
    }
    if (lane == 0) out_next_tok_2[bi] = idx;
}

__global__ void k_mirage_mtp_combine_prep_hip(
    const float* __restrict__ h_src_2x512, const __half* __restrict__ emb_table, const float* __restrict__ mtp_emb_norm_512,
    const MirageHipMtpStepArgs* __restrict__ d_mtp_args, MirageHipDecStepArgs* __restrict__ d_mtp_dec_args,
    float* __restrict__ out_cat_1024)
{
    int tid = int(threadIdx.x);
    int h_slot = d_mtp_args->h_slot;
    int tok    = d_mtp_args->tok;
    if (tid == 0) {
        d_mtp_dec_args->tok0  = tok;
        d_mtp_dec_args->tok1  = 0;
        d_mtp_dec_args->tok2  = 0;
        d_mtp_dec_args->pos   = d_mtp_args->pos;
        d_mtp_dec_args->M     = d_mtp_args->M;
        d_mtp_dec_args->n_obj = d_mtp_args->n_obj;
        d_mtp_dec_args->n_txt = d_mtp_args->n_txt;
        d_mtp_dec_args->pad   = 0;
    }
    __shared__ float sm[4];
    const float* h_ptr = h_src_2x512 + size_t(h_slot) * 512;
    float ev[4], sq = 0.0f;
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 128;
        out_cat_1024[c] = h_ptr[c];
        float e = __half2float(emb_table[size_t(tok) * 512 + c]);
        ev[i] = e; sq += e * e;
    }
    for (int m = 16; m > 0; m >>= 1) sq += __shfl_xor(sq, m, 32);
    if ((tid & 31) == 0) sm[tid >> 5] = sq;
    __syncthreads();
    float inv = rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
    for (int i = 0; i < 4; ++i) {
        int c = tid + i * 128;
        out_cat_1024[512 + c] = ev[i] * inv * (1.0f + mtp_emb_norm_512[c]);
    }
}

// ============================================================================
// Persistent HIP GPU Mirage Engine (RDNA 3.5 WMMA via rocBLAS + HIP Graphs)
// ============================================================================
struct MirageHipEngine {
    bool loaded = false;
    hipStream_t stream = nullptr;
    rocblas_handle blas = nullptr;
    bool owns_stream = false;
    bool owns_blas = false;
    std::mutex exec_mu;
    std::atomic<uint64_t> frames_total{0};
    std::vector<void*> gpu_allocs;

    // GPU-resident weights
    float *w_stem_w0 = nullptr, *w_stem_n0 = nullptr;
    float *w_stem_dw1 = nullptr, *w_stem_n1 = nullptr; __half *w_stem_pw1 = nullptr;
    float *w_stem_dw2 = nullptr, *w_stem_n2 = nullptr; __half *w_stem_pw2 = nullptr;
    float *w_stem_dw3 = nullptr, *w_stem_n3 = nullptr; __half *w_stem_pw3 = nullptr;
    float *w_stem_dw4 = nullptr, *w_stem_n4 = nullptr; __half *w_stem_pw4 = nullptr;

    struct BodyGpu {
        float *mix_norm, *dw_gate, *b_gate, *dw_val, *b_val, *dw_down, *grn_g, *grn_b, *hc_norm, *hc_gb;
        __half *hc_g, *hc_v, *hc_o;
    };
    std::vector<BodyGpu> body;

    struct TopGpu {
        float *attn_norm, *q_norm, *k_norm, *post_attn_norm, *hc_norm, *hc_gb, *level_norm;
        __half *q_proj, *k_proj, *v_proj, *gate_proj, *out_proj, *hc_g, *hc_v, *hc_o;
        float attn_gate_sig;
    };
    std::vector<TopGpu> top;

    float *w_registers = nullptr, *w_level_gates = nullptr, *w_enc_norm = nullptr;

    struct DenseBlkGpu {
        float *norm, *dw;
        __half *pw;
    };
    __half *w_coarse = nullptr, *w_mid = nullptr, *w_fine = nullptr, *w_neck_pw = nullptr;
    float *w_neck_norm = nullptr, *w_neck_dw = nullptr;
    std::vector<DenseBlkGpu> det_blks, proto_blks, coef_blks;
    float *w_final_norm = nullptr, *w_proto_fn = nullptr, *w_coef_fn = nullptr;
    __half *w_out_k = nullptr, *w_edge = nullptr, *w_protos_k = nullptr, *w_coef_k = nullptr;
    std::vector<float> h_dense_bias;

    MirageCpuOcrReader ocr;
    MirageNameHeadMatcher name_matcher;

    // Native GPU Batched CTC OCR Reader Weights (`reader/*`, 30 tensors, pure FP32)
    struct OcrBlkGpu {
        float *norm = nullptr, *mix = nullptr, *up = nullptr, *down = nullptr;
    };
    float *w_r_w0 = nullptr, *w_r_sn0 = nullptr, *w_r_dw0 = nullptr, *w_r_sn1 = nullptr;
    float *w_r_dw1 = nullptr, *w_r_sn2 = nullptr, *w_r_dw2 = nullptr, *w_r_sn3 = nullptr;
    float *w_r_fn = nullptr, *w_r_out_b = nullptr;
    float *w_r_pw0 = nullptr, *w_r_pw1 = nullptr, *w_r_pw2 = nullptr, *w_r_out_k = nullptr;
    std::vector<OcrBlkGpu> r_blks;

    struct OcrWs {
        int cap = 0;
        float *in_rgb = nullptr, *logits = nullptr;
        float *buf_a = nullptr, *buf_b = nullptr, *seq = nullptr, *up = nullptr;
        int *out_ids = nullptr;
    } ocr_ws;

    bool has_name_head = false;
    __half *w_name_head = nullptr;

    bool has_mtp = false;
    __half *w_mtp_combine_T = nullptr;
    float *w_mtp_emb_norm = nullptr, *w_mtp_final_norm = nullptr;

    // 8-Layer Autoregressive Scene-Graph Decoder GPU Weights
    bool has_decoder = false;
    __half *w_dec_emb = nullptr;           // [8299, 512] FP16
    float  *w_dec_final_norm = nullptr;    // [512] FP32
    float  *w_dec_pe_table = nullptr;      // [256, 512] FP32 (precomputed sigmoid(pe_gate) * sin_1d)
    __half *w_dec_slot_proj = nullptr;     // [192, 512] FP16 (for rocBLAS pw_f16)
    __half *w_dec_slot_pool = nullptr;     // [512, 512] FP16 (for rocBLAS pw_f16)
    float  *w_dec_slot_norm = nullptr;     // [512] FP32
    uint16_t *w_dec_p1 = nullptr, *w_dec_p2 = nullptr;

    struct DecLayerGpu {
        float *phi_pre_T, *b_pre, *phi_post_T, *b_post, *phi_res_T, *b_res;
        float a_pre, a_post, a_res;
        float *norm0, *q_taps, *k_taps, *v_taps, *sa_q_norm, *sa_k_norm, *post_attn_norm;
        __half *sa_qkvg_T, *sa_out_T;
        float attn_gate_sig;
        float *cross_norm, *ca_q_norm, *ca_k_norm, *post_cross_norm;
        __half *ca_qg_T, *ca_k_proj, *ca_v_proj, *ca_out_T;
        float cross_gate_sig;
        float *pre_hada_norm, *cond_v, *cond_u, *d1, *d2, *b2, *d3, *d4;
        float *w1a, *w1b, *w2a, *w2b, *w3a, *w3b;
    };
    DecLayerGpu dec_layers[8]{};
    DecLayerGpu mtp_layer{};

    struct EngramGpu {
        __half *tbl;        // [4, 18432, 128] FP16
        __half *key_proj_T; // [512, 512] FP16 transposed
        __half *val_proj_T; // [512, 512] FP16 transposed
        float  *taps;       // [4, 512] FP32
    };
    EngramGpu dec_engram[2]{};

    struct DecWs {
        static constexpr int MAX_M = 352;
        static constexpr int MAX_T = 1024;
        bool allocated = false;
        float* d_v16 = nullptr;
        MirageHipSlotDesc* d_slot_descs = nullptr;
        __half *d_mem = nullptr, *d_slot_f192 = nullptr, *d_slot_ebar = nullptr, *d_slot_pa = nullptr, *d_slot_pb = nullptr;
        __half *d_cross_k[8]{}, *d_cross_v[8]{};
        __half *d_k_cache[8]{}, *d_v_cache[8]{};
        float  *d_sa_ring[8]{};
        float  *d_eng_v0_ring[2]{};
        float  *d_stream = nullptr, *d_nx = nullptr, *d_u = nullptr, *d_x = nullptr, *d_h = nullptr;
        float  *d_eng_e0 = nullptr, *d_eng_e1 = nullptr, *d_eng_k = nullptr, *d_eng_v0_cur = nullptr;
        float  *d_qkvg = nullptr, *d_qrot = nullptr, *d_tmp512 = nullptr, *d_out512 = nullptr;
        float  *d_blk_vals = nullptr;
        int    *d_blk_idxs = nullptr, *d_next_tok = nullptr;
        MirageHipDecStepArgs* d_step_args = nullptr;
        MirageHipDec2TokArgs* d_2tok_args = nullptr;
        MirageHipMtpStepArgs* d_mtp_args = nullptr;
        MirageHipDecStepArgs* d_mtp_dec_args = nullptr;
        float  *d_name_proj = nullptr;
        __half *d_mtp_cross_k = nullptr, *d_mtp_cross_v = nullptr;
        __half *d_mtp_k_cache = nullptr, *d_mtp_v_cache = nullptr;
        float  *d_mtp_sa_ring = nullptr;
        float  *d_mtp_cat = nullptr, *d_mtp_x = nullptr, *d_mtp_h = nullptr;
        float  *d_mtp_qkvg = nullptr, *d_mtp_qrot = nullptr, *d_mtp_tmp512 = nullptr, *d_mtp_out512 = nullptr;
        float  *d_mtp_blk_vals = nullptr;
        int    *d_mtp_blk_idxs = nullptr, *d_mtp_next_tok = nullptr;
        hipGraphExec_t step_graph = nullptr;
        hipGraphExec_t verify2_graph = nullptr;
        hipGraphExec_t mtp_graph = nullptr;
        bool step_graph_attempted = false;
        bool verify2_graph_attempted = false;
        bool mtp_graph_attempted = false;
    } dec_ws;

    struct BatchWs {
        int batch = 0;
        uint8_t* d_raw_u8 = nullptr;
        size_t d_raw_cap = 0;
        float *in_rgb = nullptr, *v32 = nullptr, *v64 = nullptr, *v128 = nullptr;
        float *det_out = nullptr, *protos = nullptr, *coefs = nullptr;
        __half *s2_a = nullptr, *s2_b = nullptr, *s4_act = nullptr, *s8_act = nullptr, *s16_act = nullptr;
        __half *x_out = nullptr, *tmp0 = nullptr, *tmp1 = nullptr, *tmp2 = nullptr;
        __half *seq = nullptr, *level_acc = nullptr;
        __half *top_q = nullptr, *top_k = nullptr, *top_v = nullptr, *top_gate = nullptr, *top_attn = nullptr;
        __half *d_grid = nullptr, *det_feat = nullptr, *det_norm = nullptr, *u128_tmp = nullptr;
        std::vector<float> h_v32, h_v64, h_v128, h_det_out, h_protos, h_coefs;
        hipGraphExec_t det_graph = nullptr;
        hipGraphExec_t mask_graph = nullptr;
        bool det_graph_attempted = false;
        bool mask_graph_attempted = false;
    };
    std::unordered_map<int, BatchWs> workspaces;

    void free_all() {
        if (stream) (void)hipStreamSynchronize(stream);
        if (dec_ws.step_graph)    { (void)hipGraphExecDestroy(dec_ws.step_graph);    dec_ws.step_graph = nullptr; }
        if (dec_ws.verify2_graph) { (void)hipGraphExecDestroy(dec_ws.verify2_graph); dec_ws.verify2_graph = nullptr; }
        if (dec_ws.mtp_graph)     { (void)hipGraphExecDestroy(dec_ws.mtp_graph);     dec_ws.mtp_graph = nullptr; }
        dec_ws = DecWs{};
        if (ocr_ws.cap > 0) {
            auto fd = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
            fd(ocr_ws.in_rgb); fd(ocr_ws.logits);
            fd(ocr_ws.buf_a); fd(ocr_ws.buf_b); fd(ocr_ws.seq); fd(ocr_ws.up); fd(ocr_ws.out_ids);
            ocr_ws.cap = 0;
        }
        for (auto& kv : workspaces) {
            auto& w = kv.second;
            if (w.det_graph)  (void)hipGraphExecDestroy(w.det_graph);
            if (w.mask_graph) (void)hipGraphExecDestroy(w.mask_graph);
            auto fd = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
            fd(w.d_raw_u8); w.d_raw_cap = 0;
            fd(w.in_rgb); fd(w.v32); fd(w.v64); fd(w.v128); fd(w.det_out); fd(w.protos); fd(w.coefs);
            fd(w.s2_a); fd(w.s2_b); fd(w.s4_act); fd(w.s8_act); fd(w.s16_act);
            fd(w.x_out); fd(w.tmp0); fd(w.tmp1); fd(w.tmp2);
            fd(w.seq); fd(w.level_acc);
            fd(w.top_q); fd(w.top_k); fd(w.top_v); fd(w.top_gate); fd(w.top_attn);
            fd(w.d_grid); fd(w.det_feat); fd(w.det_norm); fd(w.u128_tmp);
        }
        workspaces.clear();
        for (void* p : gpu_allocs) (void)hipFree(p);
        gpu_allocs.clear();
        if (owns_blas && blas) { rocblas_destroy_handle(blas); blas = nullptr; owns_blas = false; }
        if (owns_stream && stream) { (void)hipStreamDestroy(stream); stream = nullptr; owns_stream = false; }
        has_decoder = false;
        has_name_head = false;
        has_mtp = false;
        loaded = false;
    }

    ~MirageHipEngine() { free_all(); }

    float* up_f32(const std::vector<float>& v) {
        float* d = nullptr;
        (void)hipMalloc(&d, v.size() * sizeof(float));
        gpu_allocs.push_back(d);
        (void)hipMemcpy(d, v.data(), v.size() * sizeof(float), hipMemcpyHostToDevice);
        return d;
    }
    float* up_f32_raw(const float* src, size_t n) {
        float* d = nullptr;
        (void)hipMalloc(&d, n * sizeof(float));
        gpu_allocs.push_back(d);
        (void)hipMemcpy(d, src, n * sizeof(float), hipMemcpyHostToDevice);
        return d;
    }
    float* up_f32_T(const float* src, int in_c, int out_c) {
        std::vector<float> t(size_t(out_c) * in_c);
        for (int o = 0; o < out_c; ++o)
            for (int i = 0; i < in_c; ++i)
                t[size_t(o) * in_c + i] = src[size_t(i) * out_c + o];
        return up_f32(t);
    }
    __half* up_f16(const std::vector<float>& v) {
        auto h16 = pack_f32_to_f16(v);
        __half* d = nullptr;
        (void)hipMalloc(&d, h16.size() * sizeof(__half));
        gpu_allocs.push_back(d);
        (void)hipMemcpy(d, h16.data(), h16.size() * sizeof(__half), hipMemcpyHostToDevice);
        return d;
    }
    __half* up_f16_raw(const float* src, size_t n) {
        std::vector<float> tmp(src, src + n);
        return up_f16(tmp);
    }
    __half* up_f16_T(const float* src, int in_c, int out_c) {
        auto h16 = pack_transpose_f16(src, in_c, out_c);
        __half* d = nullptr;
        (void)hipMalloc(&d, h16.size() * sizeof(__half));
        gpu_allocs.push_back(d);
        (void)hipMemcpy(d, h16.data(), h16.size() * sizeof(__half), hipMemcpyHostToDevice);
        return d;
    }
    __half* up_hconv_f16(const std::vector<float>& v) {
        auto h16 = pack_hconv_f16(v);
        __half* d = nullptr;
        (void)hipMalloc(&d, h16.size() * sizeof(__half));
        gpu_allocs.push_back(d);
        (void)hipMemcpy(d, h16.data(), h16.size() * sizeof(__half), hipMemcpyHostToDevice);
        return d;
    }
    uint16_t* up_u16(const uint16_t* src, size_t n) {
        uint16_t* d = nullptr;
        (void)hipMalloc(&d, n * sizeof(uint16_t));
        gpu_allocs.push_back(d);
        (void)hipMemcpy(d, src, n * sizeof(uint16_t), hipMemcpyHostToDevice);
        return d;
    }
    template <typename T>
    T* alloc_gpu(size_t n) {
        T* d = nullptr;
        (void)hipMalloc(&d, n * sizeof(T));
        gpu_allocs.push_back(d);
        return d;
    }

    bool load(const std::string& weights_path, hipStream_t ext_stream = nullptr, rocblas_handle ext_blas = nullptr) {
        free_all();
        if (ext_stream) {
            stream = ext_stream;
            owns_stream = false;
        } else {
            (void)hipStreamCreate(&stream);
            owns_stream = true;
        }
        if (ext_blas) {
            blas = ext_blas;
            owns_blas = false;
        } else {
            rocblas_create_handle(&blas);
            rocblas_set_stream(blas, stream);
            owns_blas = true;
        }

        MirageHostWeights hw;
        if (!hw.load(weights_path)) return false;

        w_stem_w0 = up_f32(hw.stem_w0); w_stem_n0 = up_f32(hw.stem_norm_0);
        w_stem_dw1 = up_f32(hw.stem_dw_1); w_stem_pw1 = up_f16(hw.stem_pw_1); w_stem_n1 = up_f32(hw.stem_norm_1);
        w_stem_dw2 = up_f32(hw.stem_dw_2); w_stem_pw2 = up_f16(hw.stem_pw_2); w_stem_n2 = up_f32(hw.stem_norm_2);
        w_stem_dw3 = up_f32(hw.stem_dw_3); w_stem_pw3 = up_f16(hw.stem_pw_3); w_stem_n3 = up_f32(hw.stem_norm_3);
        w_stem_dw4 = up_f32(hw.stem_dw_4); w_stem_pw4 = up_f16(hw.stem_pw_4); w_stem_n4 = up_f32(hw.stem_norm_4);

        body.resize(hw.body.size());
        for (size_t i = 0; i < hw.body.size(); ++i) {
            const auto& b = hw.body[i];
            body[i] = {
                up_f32(b.mix_norm), up_f32(b.dw_gate), up_f32(b.b_gate), up_f32(b.dw_value), up_f32(b.b_value),
                up_f32(b.dw_down), up_f32(b.grn_gamma), up_f32(b.grn_beta), up_f32(b.hconv_norm), up_f32(b.hc_gate_bias),
                up_hconv_f16(b.hc_gate_conv), up_hconv_f16(b.hc_val_conv), up_hconv_f16(b.hc_out_conv)
            };
        }

        top.resize(hw.top.size());
        for (size_t i = 0; i < hw.top.size(); ++i) {
            const auto& t = hw.top[i];
            top[i] = {
                up_f32(t.attn_norm), up_f32(t.q_norm), up_f32(t.k_norm), up_f32(t.post_attn_norm),
                up_f32(t.hconv_norm), up_f32(t.hc_gate_bias), up_f32(t.level_norm),
                up_f16(t.q_proj), up_f16(t.k_proj), up_f16(t.v_proj), up_f16(t.gate_proj), up_f16(t.out_proj),
                up_hconv_f16(t.hc_gate_conv), up_hconv_f16(t.hc_val_conv), up_hconv_f16(t.hc_out_conv),
                sigmoid_f32(t.attn_gate)
            };
        }

        w_registers = up_f32(hw.registers);
        w_level_gates = up_f32(hw.level_gates);
        w_enc_norm = up_f32(hw.enc_norm);

        w_coarse = up_f16(hw.dense_coarse);
        w_mid = up_f16(hw.dense_mid);
        w_fine = up_f16(hw.dense_fine);
        w_neck_norm = up_f32(hw.dense_neck_norm);
        w_neck_dw = up_f32(hw.dense_neck_dw);
        w_neck_pw = up_f16(hw.dense_neck_pw);

        det_blks.clear();
        for (const auto& db : hw.det_blocks) det_blks.push_back({up_f32(db.norm), up_f32(db.dw), up_f16(db.pw)});
        proto_blks.clear();
        for (const auto& db : hw.proto_blocks) proto_blks.push_back({up_f32(db.norm), up_f32(db.dw), up_f16(db.pw)});
        coef_blks.clear();
        for (const auto& db : hw.coef_blocks) coef_blks.push_back({up_f32(db.norm), up_f32(db.dw), up_f16(db.pw)});

        w_final_norm = up_f32(hw.dense_final_norm);
        w_out_k = up_f16(hw.dense_out_kernel);
        h_dense_bias = hw.dense_bias;
        w_edge = up_f16(hw.dense_edge);
        w_proto_fn = up_f32(hw.dense_proto_final_norm);
        w_protos_k = up_f16(hw.dense_protos_kernel);
        w_coef_fn = up_f32(hw.dense_coef_final_norm);
        w_coef_k = up_f16(hw.dense_coef_kernel);

        ocr.init_from(hw);
        name_matcher.init_from(hw);

        // Upload Native GPU CTC OCR Reader Weights (`reader/*`, 30 tensors, pure FP32)
        w_r_w0 = up_f32(hw.r_w0); w_r_sn0 = up_f32(hw.r_sn0);
        w_r_dw0 = up_f32(hw.r_dw0); w_r_pw0 = up_f32(hw.r_pw0); w_r_sn1 = up_f32(hw.r_sn1);
        w_r_dw1 = up_f32(hw.r_dw1); w_r_pw1 = up_f32(hw.r_pw1); w_r_sn2 = up_f32(hw.r_sn2);
        w_r_dw2 = up_f32(hw.r_dw2); w_r_pw2 = up_f32(hw.r_pw2); w_r_sn3 = up_f32(hw.r_sn3);
        w_r_fn = up_f32(hw.r_final_norm); w_r_out_k = up_f32(hw.r_out_kernel); w_r_out_b = up_f32(hw.r_out_bias);
        r_blks.resize(hw.r_blocks.size());
        for (size_t i = 0; i < hw.r_blocks.size(); ++i) {
            r_blks[i] = {
                up_f32(hw.r_blocks[i].norm), up_f32(hw.r_blocks[i].mix),
                up_f32(hw.r_blocks[i].up),   up_f32(hw.r_blocks[i].down)
            };
        }

        // Upload 8-Layer Autoregressive Scene-Graph Decoder Weights & Workspace
        has_decoder = hw.has_decoder;
        if (has_decoder) {
            w_dec_emb = up_f16(hw.dec_embedding);
            w_dec_final_norm = up_f32(hw.dec_final_norm);
            w_dec_slot_proj = up_f16(hw.dec_slot_proj);
            w_dec_slot_pool = up_f16(hw.dec_slot_pool);
            w_dec_slot_norm = up_f32(hw.dec_slot_norm);
            w_dec_p1 = up_u16(MIRAGE_HADA_P1, 512);
            w_dec_p2 = up_u16(MIRAGE_HADA_P2, 512);

            // Precompute 256x512 1D sinusoidal PE scaled by sigmoid(pe_gate)
            float pe_scale = sigmoid_f32(hw.dec_pe_gate);
            std::vector<float> pe_tab(256 * 512);
            for (int p = 0; p < 256; ++p) {
                for (int i = 0; i < 256; ++i) {
                    float ang = float(p) * std::exp(-std::log(10000.0f) / 255.0f * float(i));
                    pe_tab[size_t(p) * 512 + i]       = pe_scale * std::sin(ang);
                    pe_tab[size_t(p) * 512 + i + 256] = pe_scale * std::cos(ang);
                }
            }
            w_dec_pe_table = up_f32(pe_tab);

            for (int si = 0; si < 2; ++si) {
                dec_engram[si].tbl        = up_f16(hw.dec_engrams[si].embedding);
                dec_engram[si].key_proj_T = up_f16_T(hw.dec_engrams[si].key_proj.data(), 512, 512);
                dec_engram[si].val_proj_T = up_f16_T(hw.dec_engrams[si].value_proj.data(), 512, 512);
                dec_engram[si].taps       = up_f32(hw.dec_engrams[si].taps);
            }

            for (int l = 0; l < 8; ++l) {
                auto& dl = dec_layers[l];
                dl.phi_pre_T  = up_f32_T(hw.mhc_phi_pre.data()  + size_t(l) * 2048 * 4,  2048, 4);
                dl.b_pre      = up_f32_raw(hw.mhc_b_pre.data()  + size_t(l) * 4,         4);
                dl.a_pre      = hw.mhc_a_pre[l];
                dl.phi_post_T = up_f32_T(hw.mhc_phi_post.data() + size_t(l) * 2048 * 4,  2048, 4);
                dl.b_post     = up_f32_raw(hw.mhc_b_post.data() + size_t(l) * 4,         4);
                dl.a_post     = hw.mhc_a_post[l];
                dl.phi_res_T  = up_f32_T(hw.mhc_phi_res.data()  + size_t(l) * 2048 * 16, 2048, 16);
                dl.b_res      = up_f32_raw(hw.mhc_b_res.data()  + size_t(l) * 16,        16);
                dl.a_res      = hw.mhc_a_res[l];

                dl.norm0          = up_f32_raw(hw.dec_norm0.data()          + size_t(l) * 512, 512);
                dl.q_taps         = up_f32_raw(hw.dec_sa_q_taps.data()      + size_t(l) * 3 * 384, 3 * 384);
                dl.k_taps         = up_f32_raw(hw.dec_sa_k_taps.data()      + size_t(l) * 3 * 96,  3 * 96);
                dl.v_taps         = up_f32_raw(hw.dec_sa_v_taps.data()      + size_t(l) * 3 * 128, 3 * 128);
                dl.sa_q_norm      = up_f32_raw(hw.dec_sa_q_norm.data()      + size_t(l) * 48, 48);
                dl.sa_k_norm      = up_f32_raw(hw.dec_sa_k_norm.data()      + size_t(l) * 48, 48);
                dl.post_attn_norm = up_f32_raw(hw.dec_post_attn_norm.data() + size_t(l) * 512, 512);
                dl.attn_gate_sig  = sigmoid_f32(hw.dec_attn_gate[l]);

                // Fused Self-Attn QKVG transposed [1120, 512] FP16
                {
                    auto qt = pack_transpose_f16(hw.dec_sa_q_proj.data()    + size_t(l) * 512 * 384, 512, 384);
                    auto kt = pack_transpose_f16(hw.dec_sa_k_proj.data()    + size_t(l) * 512 * 96,  512, 96);
                    auto vt = pack_transpose_f16(hw.dec_sa_v_proj.data()    + size_t(l) * 512 * 128, 512, 128);
                    auto gt = pack_transpose_f16(hw.dec_sa_gate_proj.data() + size_t(l) * 512 * 512, 512, 512);
                    std::vector<uint16_t> cat;
                    cat.reserve(1120 * 512);
                    cat.insert(cat.end(), qt.begin(), qt.end());
                    cat.insert(cat.end(), kt.begin(), kt.end());
                    cat.insert(cat.end(), vt.begin(), vt.end());
                    cat.insert(cat.end(), gt.begin(), gt.end());
                    dl.sa_qkvg_T = alloc_gpu<__half>(cat.size());
                    (void)hipMemcpy(dl.sa_qkvg_T, cat.data(), cat.size() * sizeof(__half), hipMemcpyHostToDevice);
                }
                dl.sa_out_T = up_f16_T(hw.dec_sa_out_proj.data() + size_t(l) * 512 * 512, 512, 512);

                dl.cross_norm      = up_f32_raw(hw.dec_cross_norm.data()      + size_t(l) * 512, 512);
                dl.ca_q_norm       = up_f32_raw(hw.dec_ca_q_norm.data()       + size_t(l) * 48, 48);
                dl.ca_k_norm       = up_f32_raw(hw.dec_ca_k_norm.data()       + size_t(l) * 48, 48);
                dl.post_cross_norm = up_f32_raw(hw.dec_post_cross_norm.data() + size_t(l) * 512, 512);
                dl.cross_gate_sig  = sigmoid_f32(hw.dec_cross_gate[l]);
                dl.ca_k_proj       = up_f16_raw(hw.dec_ca_k_proj.data() + size_t(l) * 512 * 384, 512 * 384);
                dl.ca_v_proj       = up_f16_raw(hw.dec_ca_v_proj.data() + size_t(l) * 512 * 512, 512 * 512);

                // Fused Cross-Attn QG transposed [896, 512] FP16
                {
                    auto qt = pack_transpose_f16(hw.dec_ca_q_proj.data()    + size_t(l) * 512 * 384, 512, 384);
                    auto gt = pack_transpose_f16(hw.dec_ca_gate_proj.data() + size_t(l) * 512 * 512, 512, 512);
                    std::vector<uint16_t> cat;
                    cat.reserve(896 * 512);
                    cat.insert(cat.end(), qt.begin(), qt.end());
                    cat.insert(cat.end(), gt.begin(), gt.end());
                    dl.ca_qg_T = alloc_gpu<__half>(cat.size());
                    (void)hipMemcpy(dl.ca_qg_T, cat.data(), cat.size() * sizeof(__half), hipMemcpyHostToDevice);
                }
                dl.ca_out_T = up_f16_T(hw.dec_ca_out_proj.data() + size_t(l) * 512 * 512, 512, 512);

                dl.pre_hada_norm = up_f32_raw(hw.dec_pre_hada_norm.data() + size_t(l) * 512, 512);
                dl.cond_v        = up_f32_raw(hw.dec_hada_cond_v.data()   + size_t(l) * 512 * 8, 512 * 8);
                dl.cond_u        = up_f32_raw(hw.dec_hada_cond_u.data()   + size_t(l) * 8 * 512, 8 * 512);
                dl.d1            = up_f32_raw(hw.dec_hada_d1.data()       + size_t(l) * 512, 512);
                dl.d2            = up_f32_raw(hw.dec_hada_d2.data()       + size_t(l) * 512, 512);
                dl.b2            = up_f32_raw(hw.dec_hada_b2.data()       + size_t(l) * 512, 512);
                dl.d3            = up_f32_raw(hw.dec_hada_d3.data()       + size_t(l) * 512, 512);
                dl.d4            = up_f32_raw(hw.dec_hada_d4.data()       + size_t(l) * 512, 512);
                dl.w1a           = up_f32_raw(hw.dec_hada_w1a.data()      + size_t(l) * 256, 256);
                dl.w1b           = up_f32_raw(hw.dec_hada_w1b.data()      + size_t(l) * 1024, 1024);
                dl.w2a           = up_f32_raw(hw.dec_hada_w2a.data()      + size_t(l) * 256, 256);
                dl.w2b           = up_f32_raw(hw.dec_hada_w2b.data()      + size_t(l) * 1024, 1024);
                dl.w3a           = up_f32_raw(hw.dec_hada_w3a.data()      + size_t(l) * 256, 256);
                dl.w3b           = up_f32_raw(hw.dec_hada_w3b.data()      + size_t(l) * 1024, 1024);
            }

            // Persistent GPU decode workspace (2-token capacity for MTP speculative verify)
            dec_ws.d_v16        = alloc_gpu<float>(256);
            dec_ws.d_slot_descs = alloc_gpu<MirageHipSlotDesc>(96);
            dec_ws.d_mem        = alloc_gpu<__half>(size_t(DecWs::MAX_M) * 512);
            dec_ws.d_slot_f192  = alloc_gpu<__half>(size_t(96) * 192);
            dec_ws.d_slot_ebar  = alloc_gpu<__half>(size_t(96) * 512);
            dec_ws.d_slot_pa    = alloc_gpu<__half>(size_t(96) * 512);
            dec_ws.d_slot_pb    = alloc_gpu<__half>(size_t(96) * 512);
            for (int l = 0; l < 8; ++l) {
                dec_ws.d_cross_k[l] = alloc_gpu<__half>(size_t(DecWs::MAX_M) * 384);
                dec_ws.d_cross_v[l] = alloc_gpu<__half>(size_t(DecWs::MAX_M) * 512);
                dec_ws.d_k_cache[l] = alloc_gpu<__half>(size_t(DecWs::MAX_T) * 96);
                dec_ws.d_v_cache[l] = alloc_gpu<__half>(size_t(DecWs::MAX_T) * 128);
                dec_ws.d_sa_ring[l] = alloc_gpu<float>(size_t(3) * 608);
            }
            for (int si = 0; si < 2; ++si) dec_ws.d_eng_v0_ring[si] = alloc_gpu<float>(size_t(10) * 512);
            dec_ws.d_stream       = alloc_gpu<float>(2 * 2048);
            dec_ws.d_nx           = alloc_gpu<float>(2 * 2048);
            dec_ws.d_u            = alloc_gpu<float>(2 * 512);
            dec_ws.d_x            = alloc_gpu<float>(2 * 512);
            dec_ws.d_h            = alloc_gpu<float>(2 * 512);
            dec_ws.d_eng_e0       = alloc_gpu<float>(2 * 512);
            dec_ws.d_eng_e1       = alloc_gpu<float>(2 * 512);
            dec_ws.d_eng_k        = alloc_gpu<float>(2 * 512);
            dec_ws.d_eng_v0_cur   = alloc_gpu<float>(2 * 512);
            dec_ws.d_qkvg         = alloc_gpu<float>(2 * 1120);
            dec_ws.d_qrot         = alloc_gpu<float>(2 * 384);
            dec_ws.d_tmp512       = alloc_gpu<float>(2 * 512);
            dec_ws.d_out512       = alloc_gpu<float>(2 * 512);
            dec_ws.d_blk_vals     = alloc_gpu<float>(520);
            dec_ws.d_blk_idxs     = alloc_gpu<int>(520);
            dec_ws.d_next_tok     = alloc_gpu<int>(2);
            dec_ws.d_step_args    = alloc_gpu<MirageHipDecStepArgs>(1);
            dec_ws.d_2tok_args    = alloc_gpu<MirageHipDec2TokArgs>(1);
            dec_ws.d_mtp_args     = alloc_gpu<MirageHipMtpStepArgs>(1);
            dec_ws.d_mtp_dec_args = alloc_gpu<MirageHipDecStepArgs>(1);
            dec_ws.d_name_proj    = alloc_gpu<float>(64 * 512);

            if (hw.has_name_head) {
                w_name_head = up_f16(hw.name_head_kernel);
                has_name_head = true;
            }
            if (hw.has_mtp) {
                w_mtp_combine_T  = up_f16_T(hw.mtp_combine.data(), 1024, 512);
                w_mtp_emb_norm   = up_f32(hw.mtp_emb_norm);
                w_mtp_final_norm = up_f32(hw.mtp_final_norm);

                mtp_layer.norm0          = up_f32(hw.mtp_norm0);
                mtp_layer.q_taps         = up_f32(hw.mtp_sa_q_taps);
                mtp_layer.k_taps         = up_f32(hw.mtp_sa_k_taps);
                mtp_layer.v_taps         = up_f32(hw.mtp_sa_v_taps);
                mtp_layer.sa_q_norm      = up_f32(hw.mtp_sa_q_norm);
                mtp_layer.sa_k_norm      = up_f32(hw.mtp_sa_k_norm);
                mtp_layer.post_attn_norm = up_f32(hw.mtp_post_attn_norm);
                mtp_layer.attn_gate_sig  = sigmoid_f32(hw.mtp_attn_gate);
                {
                    auto qt = pack_transpose_f16(hw.mtp_sa_q_proj.data(),    512, 384);
                    auto kt = pack_transpose_f16(hw.mtp_sa_k_proj.data(),    512, 96);
                    auto vt = pack_transpose_f16(hw.mtp_sa_v_proj.data(),    512, 128);
                    auto gt = pack_transpose_f16(hw.mtp_sa_gate_proj.data(), 512, 512);
                    std::vector<uint16_t> cat; cat.reserve(1120 * 512);
                    cat.insert(cat.end(), qt.begin(), qt.end());
                    cat.insert(cat.end(), kt.begin(), kt.end());
                    cat.insert(cat.end(), vt.begin(), vt.end());
                    cat.insert(cat.end(), gt.begin(), gt.end());
                    mtp_layer.sa_qkvg_T = alloc_gpu<__half>(cat.size());
                    (void)hipMemcpy(mtp_layer.sa_qkvg_T, cat.data(), cat.size() * sizeof(__half), hipMemcpyHostToDevice);
                }
                mtp_layer.sa_out_T = up_f16_T(hw.mtp_sa_out_proj.data(), 512, 512);

                mtp_layer.cross_norm      = up_f32(hw.mtp_cross_norm);
                mtp_layer.ca_q_norm       = up_f32(hw.mtp_ca_q_norm);
                mtp_layer.ca_k_norm       = up_f32(hw.mtp_ca_k_norm);
                mtp_layer.post_cross_norm = up_f32(hw.mtp_post_cross_norm);
                mtp_layer.cross_gate_sig  = sigmoid_f32(hw.mtp_cross_gate);
                mtp_layer.ca_k_proj       = up_f16(hw.mtp_ca_k_proj);
                mtp_layer.ca_v_proj       = up_f16(hw.mtp_ca_v_proj);
                {
                    auto qt = pack_transpose_f16(hw.mtp_ca_q_proj.data(),    512, 384);
                    auto gt = pack_transpose_f16(hw.mtp_ca_gate_proj.data(), 512, 512);
                    std::vector<uint16_t> cat; cat.reserve(896 * 512);
                    cat.insert(cat.end(), qt.begin(), qt.end());
                    cat.insert(cat.end(), gt.begin(), gt.end());
                    mtp_layer.ca_qg_T = alloc_gpu<__half>(cat.size());
                    (void)hipMemcpy(mtp_layer.ca_qg_T, cat.data(), cat.size() * sizeof(__half), hipMemcpyHostToDevice);
                }
                mtp_layer.ca_out_T = up_f16_T(hw.mtp_ca_out_proj.data(), 512, 512);

                mtp_layer.pre_hada_norm = up_f32(hw.mtp_pre_hada_norm);
                mtp_layer.cond_v = up_f32(hw.mtp_hada_cond_v);
                mtp_layer.cond_u = up_f32(hw.mtp_hada_cond_u);
                mtp_layer.d1 = up_f32(hw.mtp_hada_d1); mtp_layer.d2 = up_f32(hw.mtp_hada_d2);
                mtp_layer.b2 = up_f32(hw.mtp_hada_b2); mtp_layer.d3 = up_f32(hw.mtp_hada_d3);
                mtp_layer.d4 = up_f32(hw.mtp_hada_d4);
                mtp_layer.w1a = up_f32(hw.mtp_hada_w1a); mtp_layer.w1b = up_f32(hw.mtp_hada_w1b);
                mtp_layer.w2a = up_f32(hw.mtp_hada_w2a); mtp_layer.w2b = up_f32(hw.mtp_hada_w2b);
                mtp_layer.w3a = up_f32(hw.mtp_hada_w3a); mtp_layer.w3b = up_f32(hw.mtp_hada_w3b);

                dec_ws.d_mtp_cross_k  = alloc_gpu<__half>(size_t(DecWs::MAX_M) * 384);
                dec_ws.d_mtp_cross_v  = alloc_gpu<__half>(size_t(DecWs::MAX_M) * 512);
                dec_ws.d_mtp_k_cache  = alloc_gpu<__half>(size_t(DecWs::MAX_T) * 96);
                dec_ws.d_mtp_v_cache  = alloc_gpu<__half>(size_t(DecWs::MAX_T) * 128);
                dec_ws.d_mtp_sa_ring  = alloc_gpu<float>(3 * 608);
                dec_ws.d_mtp_cat      = alloc_gpu<float>(1024);
                dec_ws.d_mtp_x        = alloc_gpu<float>(512);
                dec_ws.d_mtp_h        = alloc_gpu<float>(512);
                dec_ws.d_mtp_qkvg     = alloc_gpu<float>(1120);
                dec_ws.d_mtp_qrot     = alloc_gpu<float>(384);
                dec_ws.d_mtp_tmp512   = alloc_gpu<float>(512);
                dec_ws.d_mtp_out512   = alloc_gpu<float>(512);
                dec_ws.d_mtp_blk_vals = alloc_gpu<float>(260);
                dec_ws.d_mtp_blk_idxs = alloc_gpu<int>(260);
                dec_ws.d_mtp_next_tok = alloc_gpu<int>(1);
                has_mtp = true;
            }
            dec_ws.allocated    = true;
        }

        (void)hipStreamSynchronize(stream);
        loaded = true;
        fprintf(stderr, "[helios-mirage-hip] Loaded Cactus Mirage 54.1M onto AMD Strix Halo HIP+WMMA GPU (%s, scene=%s, mtp=%s, name_head=%s, gpu_ocr=ON)\n",
                weights_path.c_str(), has_decoder ? "ON" : "OFF", has_mtp ? "ON" : "OFF", has_name_head ? "ON" : "OFF");
        return true;
    }

    BatchWs& get_ws(int B) {
        auto it = workspaces.find(B);
        if (it != workspaces.end()) return it->second;
        BatchWs w;
        w.batch = B;
        constexpr int n_tok = 260;
        auto af = [](size_t n) { float* p = nullptr; (void)hipMalloc(&p, n * sizeof(float)); return p; };
        auto ad = [](size_t n) { __half* p = nullptr; (void)hipMalloc(&p, n * sizeof(__half)); return p; };
        w.in_rgb  = af(size_t(B) * 512 * 512 * 3);
        w.v32     = af(size_t(B) * 32 * 32);
        w.v64     = af(size_t(B) * 64 * 64);
        w.v128    = af(size_t(B) * 128 * 128);
        w.det_out = af(size_t(B) * 64 * 64 * 10);
        w.protos  = af(size_t(B) * 128 * 128 * 32);
        w.coefs   = af(size_t(B) * 64 * 64 * 32);
        w.h_v32.resize(size_t(B) * 32 * 32);
        w.h_v64.resize(size_t(B) * 64 * 64);
        w.h_v128.resize(size_t(B) * 128 * 128);
        w.h_det_out.resize(size_t(B) * 64 * 64 * 10);
        w.h_protos.resize(size_t(B) * 128 * 128 * 32);
        w.h_coefs.resize(size_t(B) * 64 * 64 * 32);

        w.s2_a     = ad(size_t(B) * 256 * 256 * 32);
        w.s2_b     = ad(size_t(B) * 256 * 256 * 32);
        w.s4_act   = ad(size_t(B) * 128 * 128 * 64);
        w.s8_act   = ad(size_t(B) * 64 * 64 * 128);
        w.s16_act  = ad(size_t(B) * 32 * 32 * 256);
        w.x_out    = ad(size_t(B) * 16 * 16 * 512);
        w.tmp0     = ad(size_t(B) * 16 * 16 * 512);
        w.tmp1     = ad(size_t(B) * 16 * 16 * 512);
        w.tmp2     = ad(size_t(B) * 16 * 16 * 512);
        w.seq      = ad(size_t(B) * n_tok * 512);
        w.level_acc= ad(size_t(B) * 256 * 512);
        w.top_q    = ad(size_t(B) * n_tok * 128);
        w.top_k    = ad(size_t(B) * n_tok * 32);
        w.top_v    = ad(size_t(B) * n_tok * 64);
        w.top_gate = ad(size_t(B) * n_tok * 256);
        w.top_attn = ad(size_t(B) * n_tok * 256);
        w.d_grid   = ad(size_t(B) * 64 * 64 * 128);
        w.det_feat = ad(size_t(B) * 64 * 64 * 128);
        w.det_norm = ad(size_t(B) * 64 * 64 * 128);
        w.u128_tmp = ad(size_t(B) * 128 * 128 * 128);
        return workspaces.emplace(B, std::move(w)).first->second;
    }

    void ensure_raw_cap(BatchWs& ws, size_t need) {
        if (need <= ws.d_raw_cap) return;
        if (ws.d_raw_u8) (void)hipFree(ws.d_raw_u8);
        ws.d_raw_cap = std::max(need, ws.d_raw_cap * 2);
        (void)hipMalloc(&ws.d_raw_u8, ws.d_raw_cap);
    }

    // Zero-transpose row-major PW GEMM via column-major rocBLAS RDNA 3.5 FP16 WMMA (FP32 accum!)
    void pw_f16(const __half* inp, const __half* w, __half* out, int N, int in_c, int out_c) {
        float alpha = 1.0f, beta = 0.0f;
        rocblas_gemm_ex(
            blas, rocblas_operation_none, rocblas_operation_none,
            out_c, N, in_c, &alpha,
            w,   rocblas_datatype_f16_r, out_c,
            inp, rocblas_datatype_f16_r, in_c,
            &beta,
            out, rocblas_datatype_f16_r, out_c,
            out, rocblas_datatype_f16_r, out_c,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    }
    void pw_f16_to_f32(const __half* inp, const __half* w, float* out, int N, int in_c, int out_c) {
        float alpha = 1.0f, beta = 0.0f;
        rocblas_gemm_ex(
            blas, rocblas_operation_none, rocblas_operation_none,
            out_c, N, in_c, &alpha,
            w,   rocblas_datatype_f16_r, out_c,
            inp, rocblas_datatype_f16_r, in_c,
            &beta,
            out, rocblas_datatype_f32_r, out_c,
            out, rocblas_datatype_f32_r, out_c,
            rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
    }
    void pw_f32(const float* inp, const float* w, float* out, int N, int in_c, int out_c) {
        float alpha = 1.0f, beta = 0.0f;
        rocblas_sgemm(
            blas, rocblas_operation_none, rocblas_operation_none,
            out_c, N, in_c, &alpha, w, out_c, inp, in_c, &beta, out, out_c);
    }

    static dim3 grid_rows_2d(int n) {
        uint32_t gx = uint32_t(std::min(n, 32768));
        uint32_t gy = uint32_t((n + 32767) / 32768);
        return dim3(gx, gy, 1);
    }

    void submit_detect_graph(BatchWs& ws) {
        const int B = ws.batch;
        constexpr int n_tok = 260;

        k_mirage_rgb_3x3_norm_silu_hip<<<dim3(1, 256, B * 256), 32, 0, stream>>>(
            ws.in_rgb, w_stem_w0, w_stem_n0, ws.s2_b, B, 512, 512, 256, 256, 32, 1e-6f);

        k_mirage_dw_3x3_hip<<<dim3(1, 128, B * 128), 32, 0, stream>>>(ws.s2_b, w_stem_dw1, ws.s2_a, B, 256, 256, 128, 128, 32, 2, 2, 0);
        pw_f16(ws.s2_a, w_stem_pw1, ws.s2_b, B * 128 * 128, 32, 64);
        k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 128 * 128), 128, 0, stream>>>(ws.s2_b, w_stem_n1, ws.s4_act, B * 128 * 128, 64, 1e-6f, 1);

        k_mirage_dw_3x3_hip<<<dim3(2, 64, B * 64), 32, 0, stream>>>(ws.s4_act, w_stem_dw2, ws.s2_a, B, 128, 128, 64, 64, 64, 2, 2, 0);
        pw_f16(ws.s2_a, w_stem_pw2, ws.s2_b, B * 64 * 64, 64, 128);
        k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 64 * 64), 128, 0, stream>>>(ws.s2_b, w_stem_n2, ws.s8_act, B * 64 * 64, 128, 1e-6f, 1);

        k_mirage_dw_3x3_hip<<<dim3(4, 32, B * 32), 32, 0, stream>>>(ws.s8_act, w_stem_dw3, ws.s2_a, B, 64, 64, 32, 32, 128, 2, 2, 0);
        pw_f16(ws.s2_a, w_stem_pw3, ws.s2_b, B * 32 * 32, 128, 256);
        k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 32 * 32), 128, 0, stream>>>(ws.s2_b, w_stem_n3, ws.s16_act, B * 32 * 32, 256, 1e-6f, 1);

        k_mirage_dw_3x3_hip<<<dim3(8, 16, B * 16), 32, 0, stream>>>(ws.s16_act, w_stem_dw4, ws.s2_a, B, 32, 32, 16, 16, 256, 2, 2, 0);
        pw_f16(ws.s2_a, w_stem_pw4, ws.s2_b, B * 16 * 16, 256, 512);
        k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 16 * 16), 128, 0, stream>>>(ws.s2_b, w_stem_n4, ws.x_out, B * 16 * 16, 512, 1e-6f, 1);

        const int body_toks = B * 256;
        for (const auto& blk : body) {
            k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(body_toks), 128, 0, stream>>>(ws.x_out, blk.mix_norm, ws.tmp0, body_toks, 512, 1e-6f, 0);
            k_mirage_body_gated_dw_3x3_hip<<<dim3(16, 16, B * 16), 32, 0, stream>>>(
                ws.tmp0, blk.dw_gate, blk.b_gate, blk.dw_val, blk.b_val, ws.tmp1, B, 16, 16, 512);
            k_mirage_dw_3x3_hip<<<dim3(16, 16, B * 16), 32, 0, stream>>>(ws.tmp1, blk.dw_down, ws.x_out, B, 16, 16, 16, 16, 512, 1, 1, 1);
            k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(body_toks), 128, 0, stream>>>(ws.x_out, blk.hc_norm, ws.tmp0, body_toks, 512, 1e-6f, 0);
            k_mirage_hconvglu_2tok_hip<<<(body_toks + 1) / 2, 256, 0, stream>>>(
                ws.tmp0, blk.hc_g, blk.hc_gb, blk.hc_v, blk.hc_o, ws.tmp1, body_toks, 0);
            k_mirage_grn_residual_hip<<<B, 256, 0, stream>>>(ws.tmp1, blk.grn_g, blk.grn_b, ws.x_out, B, 256, 512);
        }

        size_t pack_total = size_t(B) * n_tok * 512;
        k_mirage_pack_top_seq_hip<<<(pack_total + 255) / 256, 256, 0, stream>>>(ws.x_out, w_registers, ws.seq, ws.level_acc, B, 4, 512);

        const int top_rows = B * n_tok;
        const size_t top_elems = size_t(top_rows) * 512;
        const float attn_scale = 1.0f / std::sqrt(32.0f);
        for (int li = 0; li < int(top.size()); ++li) {
            const auto& blk = top[li];
            k_mirage_top_level_accum_hip<<<B * 256, 128, 0, stream>>>(ws.seq, blk.level_norm, w_level_gates, ws.level_acc, B, n_tok, li, 1e-6f);
            k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(top_rows), 128, 0, stream>>>(ws.seq, blk.attn_norm, ws.s2_a, top_rows, 512, 1e-6f, 0);
            pw_f16(ws.s2_a, blk.q_proj,    ws.top_q,    top_rows, 512, 128);
            pw_f16(ws.s2_a, blk.k_proj,    ws.top_k,    top_rows, 512, 32);
            pw_f16(ws.s2_a, blk.v_proj,    ws.top_v,    top_rows, 512, 64);
            pw_f16(ws.s2_a, blk.gate_proj, ws.top_gate, top_rows, 512, 256);
            k_mirage_top_qk_norm_rope_hip<<<top_rows, 32, 0, stream>>>(ws.top_q, ws.top_k, blk.q_norm, blk.k_norm, B, n_tok, 10000.0f, 1e-6f);
            k_mirage_top_gqa_attn_hip<<<dim3(4, n_tok, B), 64, 0, stream>>>(ws.top_q, ws.top_k, ws.top_v, ws.top_gate, ws.top_attn, B, n_tok, attn_scale);
            pw_f16(ws.top_attn, blk.out_proj, ws.s2_b, top_rows, 256, 512);
            k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(top_rows), 128, 0, stream>>>(ws.s2_b, blk.post_attn_norm, ws.s2_a, top_rows, 512, 1e-6f, 0);
            k_mirage_scaled_add_hip<<<(top_elems + 255) / 256, 256, 0, stream>>>(ws.seq, ws.s2_a, top_elems, blk.attn_gate_sig);
            k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(top_rows), 128, 0, stream>>>(ws.seq, blk.hc_norm, ws.s2_a, top_rows, 512, 1e-6f, 0);
            k_mirage_hconvglu_2tok_hip<<<(top_rows + 1) / 2, 256, 0, stream>>>(
                ws.s2_a, blk.hc_g, blk.hc_gb, blk.hc_v, blk.hc_o, ws.seq, top_rows, 1);
        }

        k_mirage_top_level_accum_hip<<<B * 256, 128, 0, stream>>>(ws.seq, w_enc_norm, w_level_gates, ws.level_acc, B, n_tok, -1, 1e-6f);
        pw_f16(ws.level_acc, w_coarse, ws.tmp0,     B * 16 * 16, 512, 128);
        pw_f16(ws.s16_act,   w_mid,    ws.tmp1,     B * 32 * 32, 256, 128);
        pw_f16(ws.s8_act,    w_fine,   ws.det_feat, B * 64 * 64, 128, 128);

        k_mirage_upsample2x_fuse_hip<<<grid_rows_2d(B * 32 * 32), 128, 0, stream>>>(ws.tmp0, ws.tmp1, ws.v32, ws.tmp2, B, 32);
        k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 32 * 32), 128, 0, stream>>>(ws.tmp2, w_neck_norm, ws.s2_a, B * 32 * 32, 128, 1e-6f, 1);
        k_mirage_dw_3x3_hip<<<dim3(4, 32, B * 32), 32, 0, stream>>>(ws.s2_a, w_neck_dw, ws.s2_b, B, 32, 32, 32, 32, 128, 1, 1, 0);
        pw_f16(ws.s2_b, w_neck_pw, ws.s2_a, B * 32 * 32, 128, 128);
        k_mirage_masked_residual_hip<<<grid_rows_2d(B * 32 * 32), 128, 0, stream>>>(ws.tmp2, ws.s2_a, ws.v32, B * 32 * 32, 128);

        k_mirage_upsample2x_fuse_hip<<<grid_rows_2d(B * 64 * 64), 128, 0, stream>>>(ws.tmp2, ws.det_feat, ws.v64, ws.d_grid, B, 64);
        (void)hipMemcpyAsync(ws.det_feat, ws.d_grid, size_t(B) * 64 * 64 * 128 * sizeof(__half), hipMemcpyDeviceToDevice, stream);

        for (const auto& blk : det_blks) {
            k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 64 * 64), 128, 0, stream>>>(ws.det_feat, blk.norm, ws.s2_a, B * 64 * 64, 128, 1e-6f, 1);
            k_mirage_dw_3x3_hip<<<dim3(4, 64, B * 64), 32, 0, stream>>>(ws.s2_a, blk.dw, ws.s2_b, B, 64, 64, 64, 64, 128, 1, 1, 0);
            pw_f16(ws.s2_b, blk.pw, ws.s2_a, B * 64 * 64, 128, 128);
            k_mirage_masked_residual_hip<<<grid_rows_2d(B * 64 * 64), 128, 0, stream>>>(ws.det_feat, ws.s2_a, ws.v64, B * 64 * 64, 128);
        }

        k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 64 * 64), 128, 0, stream>>>(ws.det_feat, w_final_norm, ws.det_norm, B * 64 * 64, 128, 1e-6f, 1);
        pw_f16_to_f32(ws.det_norm, w_out_k, ws.det_out, B * 64 * 64, 128, 10);
    }

    void submit_mask_graph(BatchWs& ws) {
        const int B = ws.batch;

        pw_f16(ws.s4_act, w_edge, ws.s2_a, B * 128 * 128, 64, 128);
        k_mirage_upsample2x_fuse_hip<<<grid_rows_2d(B * 128 * 128), 128, 0, stream>>>(ws.d_grid, ws.s2_a, ws.v128, ws.s2_b, B, 128);
        for (const auto& blk : proto_blks) {
            k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 128 * 128), 128, 0, stream>>>(ws.s2_b, blk.norm, ws.s2_a, B * 128 * 128, 128, 1e-6f, 1);
            k_mirage_dw_3x3_hip<<<dim3(4, 128, B * 128), 32, 0, stream>>>(ws.s2_a, blk.dw, ws.u128_tmp, B, 128, 128, 128, 128, 128, 1, 1, 0);
            pw_f16(ws.u128_tmp, blk.pw, ws.s2_a, B * 128 * 128, 128, 128);
            k_mirage_masked_residual_hip<<<grid_rows_2d(B * 128 * 128), 128, 0, stream>>>(ws.s2_b, ws.s2_a, ws.v128, B * 128 * 128, 128);
        }
        k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 128 * 128), 128, 0, stream>>>(ws.s2_b, w_proto_fn, ws.s2_a, B * 128 * 128, 128, 1e-6f, 1);
        pw_f16_to_f32(ws.s2_a, w_protos_k, ws.protos, B * 128 * 128, 128, 32);

        for (const auto& blk : coef_blks) {
            k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 64 * 64), 128, 0, stream>>>(ws.d_grid, blk.norm, ws.s2_a, B * 64 * 64, 128, 1e-6f, 1);
            k_mirage_dw_3x3_hip<<<dim3(4, 64, B * 64), 32, 0, stream>>>(ws.s2_a, blk.dw, ws.s2_b, B, 64, 64, 64, 64, 128, 1, 1, 0);
            pw_f16(ws.s2_b, blk.pw, ws.s2_a, B * 64 * 64, 128, 128);
            k_mirage_masked_residual_hip<<<grid_rows_2d(B * 64 * 64), 128, 0, stream>>>(ws.d_grid, ws.s2_a, ws.v64, B * 64 * 64, 128);
        }
        k_mirage_zc_rmsnorm_hip<<<grid_rows_2d(B * 64 * 64), 128, 0, stream>>>(ws.d_grid, w_coef_fn, ws.s2_a, B * 64 * 64, 128, 1e-6f, 1);
        pw_f16_to_f32(ws.s2_a, w_coef_k, ws.coefs, B * 64 * 64, 128, 32);
    }

    void run_detect(BatchWs& ws) {
        if (ws.det_graph) {
            (void)hipGraphLaunch(ws.det_graph, stream);
            (void)hipStreamSynchronize(stream);
            return;
        }
        if (!ws.det_graph_attempted) {
            ws.det_graph_attempted = true;
            // Warmup once so rocBLAS Tensile loads all GEMM kernels before HIP Graph capture!
            submit_detect_graph(ws);
            (void)hipStreamSynchronize(stream);
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess) {
                submit_detect_graph(ws);
                if (hipStreamEndCapture(stream, &g) == hipSuccess && g) {
                    if (hipGraphInstantiate(&ws.det_graph, g, nullptr, nullptr, 0) != hipSuccess) {
                        ws.det_graph = nullptr;
                    }
                    (void)hipGraphDestroy(g);
                }
            }
            return;
        }
        submit_detect_graph(ws);
        (void)hipStreamSynchronize(stream);
    }

    void run_masks(BatchWs& ws) {
        if (ws.mask_graph) {
            (void)hipGraphLaunch(ws.mask_graph, stream);
            (void)hipStreamSynchronize(stream);
            return;
        }
        if (!ws.mask_graph_attempted) {
            ws.mask_graph_attempted = true;
            submit_mask_graph(ws);
            (void)hipStreamSynchronize(stream);
            hipGraph_t g = nullptr;
            if (hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess) {
                submit_mask_graph(ws);
                if (hipStreamEndCapture(stream, &g) == hipSuccess && g) {
                    if (hipGraphInstantiate(&ws.mask_graph, g, nullptr, nullptr, 0) != hipSuccess) {
                        ws.mask_graph = nullptr;
                    }
                    (void)hipGraphDestroy(g);
                }
            }
            return;
        }
        submit_mask_graph(ws);
        (void)hipStreamSynchronize(stream);
    }

    // Native GPU 8-Layer Autoregressive Scene-Graph Decoder for batch item `bi`
    void decode_scene_graph_gpu(
        BatchWs& ws, int bi, const MirageLetterboxCanvas& canvas,
        const DecodedDetections& det, const MirageDescribeOptions& opts,
        MirageVisionRecord& rec, double& decode_ms, int& out_tok_count)
    {
        if (!has_decoder || !dec_ws.allocated) return;
        auto t0 = std::chrono::steady_clock::now();

        const __half* lvl_bi   = ws.level_acc + size_t(bi) * 256 * 512;
        const __half* dnorm_bi = ws.det_norm  + size_t(bi) * 64 * 64 * 128;

        // 1. Build visual memory M = [256 coarse cells, K_obj + K_txt proposal slots]
        float h_v16[256];
        canvas.fill_valid_mask(16, h_v16);
        (void)hipMemcpyAsync(dec_ws.d_v16, h_v16, 256 * sizeof(float), hipMemcpyHostToDevice, stream);

        std::vector<MirageHipSlotDesc> descs;
        int n_obj = std::min(int(det.obj_centers.size()), 64);
        int n_txt = std::min(int(det.txt_centers.size()), 32);
        descs.reserve(n_obj + n_txt);
        for (int i = 0; i < n_obj; ++i) {
            descs.push_back({det.obj_centers[i].first, det.obj_centers[i].second, MIRAGE_OBJ_SLOT_BASE + i,
                             det.obj_cboxes[i][0], det.obj_cboxes[i][1], det.obj_cboxes[i][2], det.obj_cboxes[i][3]});
        }
        for (int i = 0; i < n_txt; ++i) {
            descs.push_back({det.txt_centers[i].first, det.txt_centers[i].second, MIRAGE_TXT_SLOT_BASE + i,
                             det.txt_cboxes[i][0], det.txt_cboxes[i][1], det.txt_cboxes[i][2], det.txt_cboxes[i][3]});
        }
        int K = int(descs.size());
        int M = 256 + K;

        k_mirage_dec_build_cells_hip<<<512, 256, 0, stream>>>(lvl_bi, w_dec_pe_table, dec_ws.d_mem);
        if (K > 0) {
            (void)hipMemcpyAsync(dec_ws.d_slot_descs, descs.data(), size_t(K) * sizeof(MirageHipSlotDesc), hipMemcpyHostToDevice, stream);
            k_mirage_dec_prep_slots_hip<<<K, 256, 0, stream>>>(
                dnorm_bi, lvl_bi, dec_ws.d_v16, dec_ws.d_slot_descs, K, dec_ws.d_slot_f192, dec_ws.d_slot_ebar);
            pw_f16(dec_ws.d_slot_f192, w_dec_slot_proj, dec_ws.d_slot_pa, K, 192, 512);
            pw_f16(dec_ws.d_slot_ebar, w_dec_slot_pool, dec_ws.d_slot_pb, K, 512, 512);
            k_mirage_dec_finalize_slots_hip<<<K, 128, 0, stream>>>(
                dec_ws.d_slot_pa, dec_ws.d_slot_pb, w_dec_slot_norm,
                w_dec_emb, dec_ws.d_slot_descs, K, dec_ws.d_mem + size_t(256) * 512);
        }

        // 2. Precompute Cross-Attention K_mem & V_mem for all 8 layers (+ MTP layer if enabled) ONCE
        for (int l = 0; l < 8; ++l) {
            pw_f16(dec_ws.d_mem, dec_layers[l].ca_k_proj, dec_ws.d_cross_k[l], M, 512, 384);
            k_mirage_dec_ca_knorm_hip<<<dim3(uint32_t(M), 8, 1), 64, 0, stream>>>(
                dec_ws.d_cross_k[l], dec_layers[l].ca_k_norm, M);
            pw_f16(dec_ws.d_mem, dec_layers[l].ca_v_proj, dec_ws.d_cross_v[l], M, 512, 512);
        }
        const bool use_mtp = (opts.use_mtp && has_mtp);
        if (use_mtp) {
            pw_f16(dec_ws.d_mem, mtp_layer.ca_k_proj, dec_ws.d_mtp_cross_k, M, 512, 384);
            k_mirage_dec_ca_knorm_hip<<<dim3(uint32_t(M), 8, 1), 64, 0, stream>>>(
                dec_ws.d_mtp_cross_k, mtp_layer.ca_k_norm, M);
            pw_f16(dec_ws.d_mem, mtp_layer.ca_v_proj, dec_ws.d_mtp_cross_v, M, 512, 512);
        }

        // 3. Build prompt
        int lang_tok = mirage_lang_token(opts.language);
        std::vector<int> prompt;
        prompt.push_back(MIRAGE_TOK_BOS);
        prompt.push_back(lang_tok);
        if (!opts.include_reasoning) {
            prompt.push_back(MIRAGE_TOK_THINK_OPEN);
            prompt.push_back(MIRAGE_TOK_THINK_CLOSE);
        }

        int max_steps = std::clamp(opts.max_scene_tokens, 16, DecWs::MAX_T - 16);
        std::vector<int> seq;
        seq.reserve(prompt.size() + max_steps);

        auto submit_dec_step_graph = [&]() {
            k_mirage_dec_init_stream_engram_hip<<<1, 256, 0, stream>>>(
                w_dec_emb, dec_engram[0].tbl, dec_engram[1].tbl,
                dec_ws.d_step_args, dec_ws.d_stream, dec_ws.d_eng_e0, dec_ws.d_eng_e1);
            for (int l = 0; l < 8; ++l) {
                const auto& dl = dec_layers[l];
                k_mirage_dec_mhc_pre_hip<<<1, 256, 0, stream>>>(
                    dec_ws.d_stream, dl.phi_pre_T, dl.b_pre, dl.a_pre, l,
                    dec_ws.d_nx, dec_ws.d_u, dec_ws.d_x);
                if (l == 3 || l == 7) {
                    int si = (l == 3) ? 0 : 1;
                    const float* eng_e = (si == 0) ? dec_ws.d_eng_e0 : dec_ws.d_eng_e1;
                    k_mirage_dec_gemv_f16_hip<<<512 / 4, 128, 0, stream>>>(
                        dec_engram[si].key_proj_T, eng_e, dec_ws.d_eng_k, 512, 512);
                    k_mirage_dec_gemv_f16_hip<<<512 / 4, 128, 0, stream>>>(
                        dec_engram[si].val_proj_T, eng_e, dec_ws.d_eng_v0_cur, 512, 512);
                    k_mirage_dec_engram_apply_hip<<<1, 128, 0, stream>>>(
                        dec_ws.d_x, dec_ws.d_eng_k, dec_ws.d_eng_v0_cur,
                        dec_ws.d_eng_v0_ring[si], dec_engram[si].taps, dec_ws.d_step_args);
                }
                // Self-Attention
                k_mirage_dec_zc_rmsnorm_f32_hip<<<1, 128, 0, stream>>>(dec_ws.d_x, dl.norm0, dec_ws.d_h);
                k_mirage_dec_gemv_f16_hip<<<(1120 + 3) / 4, 128, 0, stream>>>(
                    dl.sa_qkvg_T, dec_ws.d_h, dec_ws.d_qkvg, 1120, 512);
                k_mirage_dec_sa_taps_rope_cache_hip<<<10, 64, 0, stream>>>(
                    dec_ws.d_qkvg, dec_ws.d_sa_ring[l],
                    dl.q_taps, dl.k_taps, dl.v_taps, dl.sa_q_norm, dl.sa_k_norm,
                    dec_ws.d_qrot, dec_ws.d_k_cache[l], dec_ws.d_v_cache[l], dec_ws.d_step_args);
                k_mirage_dec_sa_gqa_hip<<<8, 64, 0, stream>>>(
                    dec_ws.d_qrot, dec_ws.d_k_cache[l], dec_ws.d_v_cache[l],
                    dec_ws.d_qkvg + 608, dec_ws.d_tmp512, dec_ws.d_step_args);
                k_mirage_dec_gemv_f16_hip<<<512 / 4, 128, 0, stream>>>(
                    dl.sa_out_T, dec_ws.d_tmp512, dec_ws.d_out512, 512, 512);
                k_mirage_dec_post_norm_gated_add_hip<<<1, 128, 0, stream>>>(
                    dec_ws.d_x, dec_ws.d_out512, dl.post_attn_norm, dl.attn_gate_sig);

                // Cross-Attention
                k_mirage_dec_zc_rmsnorm_f32_hip<<<1, 128, 0, stream>>>(dec_ws.d_x, dl.cross_norm, dec_ws.d_h);
                k_mirage_dec_gemv_f16_hip<<<(896 + 3) / 4, 128, 0, stream>>>(
                    dl.ca_qg_T, dec_ws.d_h, dec_ws.d_qkvg, 896, 512);
                k_mirage_dec_ca_attn_hip<<<8, 64, 0, stream>>>(
                    dec_ws.d_qkvg, dl.ca_q_norm, dec_ws.d_cross_k[l], dec_ws.d_cross_v[l],
                    dec_ws.d_tmp512, dec_ws.d_step_args);
                k_mirage_dec_gemv_f16_hip<<<512 / 4, 128, 0, stream>>>(
                    dl.ca_out_T, dec_ws.d_tmp512, dec_ws.d_out512, 512, 512);
                k_mirage_dec_post_norm_gated_add_hip<<<1, 128, 0, stream>>>(
                    dec_ws.d_x, dec_ws.d_out512, dl.post_cross_norm, dl.cross_gate_sig);

                // Hadamard MLP
                k_mirage_dec_hadamard_mlp_hip<<<1, 256, 0, stream>>>(
                    dec_ws.d_x, dl.pre_hada_norm, dl.cond_v, dl.cond_u,
                    dl.d1, dl.d2, dl.b2, dl.d3, dl.d4,
                    dl.w1a, dl.w1b, dl.w2a, dl.w2b, dl.w3a, dl.w3b,
                    w_dec_p1, w_dec_p2);

                // mHC Post + Sinkhorn
                k_mirage_dec_mhc_post_hip<<<1, 256, 0, stream>>>(
                    dec_ws.d_stream, dec_ws.d_nx, dec_ws.d_u, dec_ws.d_x,
                    dl.phi_post_T, dl.b_post, dl.a_post,
                    dl.phi_res_T, dl.b_res, dl.a_res, l);
            }
            k_mirage_dec_final_norm_hip<<<1, 128, 0, stream>>>(dec_ws.d_stream, w_dec_final_norm, dec_ws.d_h);
            k_mirage_dec_lm_head_pass1_hip<<<260, 128, 0, stream>>>(
                w_dec_emb, dec_ws.d_h, dec_ws.d_step_args, dec_ws.d_blk_vals, dec_ws.d_blk_idxs);
            k_mirage_dec_lm_head_pass2_hip<<<1, 32, 0, stream>>>(
                dec_ws.d_blk_vals, dec_ws.d_blk_idxs, dec_ws.d_next_tok);
        };

        auto run_one_token = [&](int tok0, int pos, bool need_next_tok) -> int {
            MirageHipDecStepArgs args{
                tok0,
                (pos >= 1) ? seq[pos - 1] : 0,
                (pos >= 2) ? seq[pos - 2] : 0,
                pos, M, n_obj, n_txt, 0
            };
            (void)hipMemcpyAsync(dec_ws.d_step_args, &args, sizeof(MirageHipDecStepArgs), hipMemcpyHostToDevice, stream);
            if (dec_ws.step_graph) {
                (void)hipGraphLaunch(dec_ws.step_graph, stream);
            } else if (!dec_ws.step_graph_attempted) {
                dec_ws.step_graph_attempted = true;
                submit_dec_step_graph();
                (void)hipStreamSynchronize(stream);
                hipGraph_t g = nullptr;
                if (hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess) {
                    submit_dec_step_graph();
                    if (hipStreamEndCapture(stream, &g) == hipSuccess && g) {
                        if (hipGraphInstantiate(&dec_ws.step_graph, g, nullptr, nullptr, 0) != hipSuccess) {
                            dec_ws.step_graph = nullptr;
                        } else {
                            fprintf(stderr, "[helios-mirage-hip] Captured 8-layer decoder HIP Graph successfully\n");
                        }
                        (void)hipGraphDestroy(g);
                    }
                }
            } else {
                submit_dec_step_graph();
            }
            if (!need_next_tok) return -1;
            int next_tok = MIRAGE_TOK_EOS;
            (void)hipMemcpyAsync(&next_tok, dec_ws.d_next_tok, sizeof(int), hipMemcpyDeviceToHost, stream);
            (void)hipStreamSynchronize(stream);
            return next_tok;
        };

        auto submit_verify2_graph = [&]() {
            k_mirage_dec_init_stream_engram_2tok_hip<<<2, 256, 0, stream>>>(
                w_dec_emb, dec_engram[0].tbl, dec_engram[1].tbl,
                dec_ws.d_2tok_args, dec_ws.d_stream, dec_ws.d_eng_e0, dec_ws.d_eng_e1);
            for (int l = 0; l < 8; ++l) {
                const auto& dl = dec_layers[l];
                k_mirage_dec_mhc_pre_2tok_hip<<<2, 256, 0, stream>>>(
                    dec_ws.d_stream, dl.phi_pre_T, dl.b_pre, dl.a_pre, l,
                    dec_ws.d_nx, dec_ws.d_u, dec_ws.d_x);
                if (l == 3 || l == 7) {
                    int si = (l == 3) ? 0 : 1;
                    const float* eng_e = (si == 0) ? dec_ws.d_eng_e0 : dec_ws.d_eng_e1;
                    k_mirage_dec_gemv2_f16_hip<<<512 / 4, 128, 0, stream>>>(dec_engram[si].key_proj_T, eng_e, dec_ws.d_eng_k, 512, 512);
                    k_mirage_dec_gemv2_f16_hip<<<512 / 4, 128, 0, stream>>>(dec_engram[si].val_proj_T, eng_e, dec_ws.d_eng_v0_cur, 512, 512);
                    k_mirage_dec_engram_apply_2tok_hip<<<1, 128, 0, stream>>>(
                        dec_ws.d_x, dec_ws.d_eng_k, dec_ws.d_eng_v0_cur,
                        dec_ws.d_eng_v0_ring[si], dec_engram[si].taps, dec_ws.d_2tok_args);
                }
                k_mirage_dec_zc_rmsnorm_2tok_hip<<<2, 128, 0, stream>>>(dec_ws.d_x, dl.norm0, dec_ws.d_h);
                k_mirage_dec_gemv2_f16_hip<<<(1120 + 3) / 4, 128, 0, stream>>>(dl.sa_qkvg_T, dec_ws.d_h, dec_ws.d_qkvg, 1120, 512);
                k_mirage_dec_sa_taps_rope_cache_2tok_hip<<<10, 64, 0, stream>>>(
                    dec_ws.d_qkvg, dec_ws.d_sa_ring[l],
                    dl.q_taps, dl.k_taps, dl.v_taps, dl.sa_q_norm, dl.sa_k_norm,
                    dec_ws.d_qrot, dec_ws.d_k_cache[l], dec_ws.d_v_cache[l], dec_ws.d_2tok_args);
                k_mirage_dec_sa_gqa_2tok_hip<<<dim3(8, 2, 1), 64, 0, stream>>>(
                    dec_ws.d_qrot, dec_ws.d_k_cache[l], dec_ws.d_v_cache[l],
                    dec_ws.d_qkvg, dec_ws.d_tmp512, dec_ws.d_2tok_args);
                k_mirage_dec_gemv2_f16_hip<<<512 / 4, 128, 0, stream>>>(dl.sa_out_T, dec_ws.d_tmp512, dec_ws.d_out512, 512, 512);
                k_mirage_dec_post_norm_gated_add_2tok_hip<<<2, 128, 0, stream>>>(dec_ws.d_x, dec_ws.d_out512, dl.post_attn_norm, dl.attn_gate_sig);

                k_mirage_dec_zc_rmsnorm_2tok_hip<<<2, 128, 0, stream>>>(dec_ws.d_x, dl.cross_norm, dec_ws.d_h);
                k_mirage_dec_gemv2_f16_hip<<<(896 + 3) / 4, 128, 0, stream>>>(dl.ca_qg_T, dec_ws.d_h, dec_ws.d_qkvg, 896, 512);
                k_mirage_dec_ca_attn_2tok_hip<<<dim3(8, 2, 1), 64, 0, stream>>>(
                    dec_ws.d_qkvg, dl.ca_q_norm, dec_ws.d_cross_k[l], dec_ws.d_cross_v[l],
                    dec_ws.d_tmp512, dec_ws.d_2tok_args);
                k_mirage_dec_gemv2_f16_hip<<<512 / 4, 128, 0, stream>>>(dl.ca_out_T, dec_ws.d_tmp512, dec_ws.d_out512, 512, 512);
                k_mirage_dec_post_norm_gated_add_2tok_hip<<<2, 128, 0, stream>>>(dec_ws.d_x, dec_ws.d_out512, dl.post_cross_norm, dl.cross_gate_sig);

                k_mirage_dec_hadamard_mlp_2tok_hip<<<2, 256, 0, stream>>>(
                    dec_ws.d_x, dl.pre_hada_norm, dl.cond_v, dl.cond_u,
                    dl.d1, dl.d2, dl.b2, dl.d3, dl.d4,
                    dl.w1a, dl.w1b, dl.w2a, dl.w2b, dl.w3a, dl.w3b,
                    w_dec_p1, w_dec_p2);
                k_mirage_dec_mhc_post_2tok_hip<<<2, 256, 0, stream>>>(
                    dec_ws.d_stream, dec_ws.d_nx, dec_ws.d_u, dec_ws.d_x,
                    dl.phi_post_T, dl.b_post, dl.a_post,
                    dl.phi_res_T, dl.b_res, dl.a_res, l);
            }
            k_mirage_dec_final_norm_2tok_hip<<<2, 128, 0, stream>>>(dec_ws.d_stream, w_dec_final_norm, dec_ws.d_h);
            k_mirage_dec_lm_head_pass1_2tok_hip<<<260, 128, 0, stream>>>(
                w_dec_emb, dec_ws.d_h, dec_ws.d_2tok_args, dec_ws.d_blk_vals, dec_ws.d_blk_idxs);
            k_mirage_dec_lm_head_pass2_2tok_hip<<<2, 32, 0, stream>>>(
                dec_ws.d_blk_vals, dec_ws.d_blk_idxs, dec_ws.d_next_tok);
        };

        auto submit_mtp_step_graph = [&]() {
            k_mirage_mtp_combine_prep_hip<<<1, 128, 0, stream>>>(
                dec_ws.d_h, w_dec_emb, w_mtp_emb_norm,
                dec_ws.d_mtp_args, dec_ws.d_mtp_dec_args, dec_ws.d_mtp_cat);
            k_mirage_dec_gemv_f16_hip<<<512 / 4, 128, 0, stream>>>(w_mtp_combine_T, dec_ws.d_mtp_cat, dec_ws.d_mtp_x, 512, 1024);

            k_mirage_dec_zc_rmsnorm_f32_hip<<<1, 128, 0, stream>>>(dec_ws.d_mtp_x, mtp_layer.norm0, dec_ws.d_mtp_h);
            k_mirage_dec_gemv_f16_hip<<<(1120 + 3) / 4, 128, 0, stream>>>(mtp_layer.sa_qkvg_T, dec_ws.d_mtp_h, dec_ws.d_mtp_qkvg, 1120, 512);
            k_mirage_dec_sa_taps_rope_cache_hip<<<10, 64, 0, stream>>>(
                dec_ws.d_mtp_qkvg, dec_ws.d_mtp_sa_ring,
                mtp_layer.q_taps, mtp_layer.k_taps, mtp_layer.v_taps, mtp_layer.sa_q_norm, mtp_layer.sa_k_norm,
                dec_ws.d_mtp_qrot, dec_ws.d_mtp_k_cache, dec_ws.d_mtp_v_cache, dec_ws.d_mtp_dec_args);
            k_mirage_dec_sa_gqa_hip<<<8, 64, 0, stream>>>(
                dec_ws.d_mtp_qrot, dec_ws.d_mtp_k_cache, dec_ws.d_mtp_v_cache,
                dec_ws.d_mtp_qkvg + 608, dec_ws.d_mtp_tmp512, dec_ws.d_mtp_dec_args);
            k_mirage_dec_gemv_f16_hip<<<512 / 4, 128, 0, stream>>>(mtp_layer.sa_out_T, dec_ws.d_mtp_tmp512, dec_ws.d_mtp_out512, 512, 512);
            k_mirage_dec_post_norm_gated_add_hip<<<1, 128, 0, stream>>>(dec_ws.d_mtp_x, dec_ws.d_mtp_out512, mtp_layer.post_attn_norm, mtp_layer.attn_gate_sig);

            k_mirage_dec_zc_rmsnorm_f32_hip<<<1, 128, 0, stream>>>(dec_ws.d_mtp_x, mtp_layer.cross_norm, dec_ws.d_mtp_h);
            k_mirage_dec_gemv_f16_hip<<<(896 + 3) / 4, 128, 0, stream>>>(mtp_layer.ca_qg_T, dec_ws.d_mtp_h, dec_ws.d_mtp_qkvg, 896, 512);
            k_mirage_dec_ca_attn_hip<<<8, 64, 0, stream>>>(
                dec_ws.d_mtp_qkvg, mtp_layer.ca_q_norm, dec_ws.d_mtp_cross_k, dec_ws.d_mtp_cross_v,
                dec_ws.d_mtp_tmp512, dec_ws.d_mtp_dec_args);
            k_mirage_dec_gemv_f16_hip<<<512 / 4, 128, 0, stream>>>(mtp_layer.ca_out_T, dec_ws.d_mtp_tmp512, dec_ws.d_mtp_out512, 512, 512);
            k_mirage_dec_post_norm_gated_add_hip<<<1, 128, 0, stream>>>(dec_ws.d_mtp_x, dec_ws.d_mtp_out512, mtp_layer.post_cross_norm, mtp_layer.cross_gate_sig);

            k_mirage_dec_hadamard_mlp_hip<<<1, 256, 0, stream>>>(
                dec_ws.d_mtp_x, mtp_layer.pre_hada_norm, mtp_layer.cond_v, mtp_layer.cond_u,
                mtp_layer.d1, mtp_layer.d2, mtp_layer.b2, mtp_layer.d3, mtp_layer.d4,
                mtp_layer.w1a, mtp_layer.w1b, mtp_layer.w2a, mtp_layer.w2b, mtp_layer.w3a, mtp_layer.w3b,
                w_dec_p1, w_dec_p2);

            k_mirage_dec_zc_rmsnorm_f32_hip<<<1, 128, 0, stream>>>(dec_ws.d_mtp_x, w_mtp_final_norm, dec_ws.d_mtp_h);
            k_mirage_dec_lm_head_pass1_hip<<<260, 128, 0, stream>>>(
                w_dec_emb, dec_ws.d_mtp_h, dec_ws.d_mtp_dec_args, dec_ws.d_mtp_blk_vals, dec_ws.d_mtp_blk_idxs);
            k_mirage_dec_lm_head_pass2_hip<<<1, 32, 0, stream>>>(
                dec_ws.d_mtp_blk_vals, dec_ws.d_mtp_blk_idxs, dec_ws.d_mtp_next_tok);
        };

        auto run_mtp_step = [&](int h_slot, int tok, int mtp_pos, bool read_draft) -> int {
            MirageHipMtpStepArgs margs{h_slot, tok, mtp_pos, M, n_obj, n_txt, 0, 0};
            (void)hipMemcpyAsync(dec_ws.d_mtp_args, &margs, sizeof(MirageHipMtpStepArgs), hipMemcpyHostToDevice, stream);
            if (dec_ws.mtp_graph) {
                (void)hipGraphLaunch(dec_ws.mtp_graph, stream);
            } else if (!dec_ws.mtp_graph_attempted) {
                dec_ws.mtp_graph_attempted = true;
                submit_mtp_step_graph();
                (void)hipStreamSynchronize(stream);
                hipGraph_t g = nullptr;
                if (hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess) {
                    submit_mtp_step_graph();
                    if (hipStreamEndCapture(stream, &g) == hipSuccess && g) {
                        if (hipGraphInstantiate(&dec_ws.mtp_graph, g, nullptr, nullptr, 0) != hipSuccess) dec_ws.mtp_graph = nullptr;
                        else fprintf(stderr, "[helios-mirage-hip] Captured 1-layer MTP HIP Graph successfully\n");
                        (void)hipGraphDestroy(g);
                    }
                }
            } else {
                submit_mtp_step_graph();
            }
            if (!read_draft) return -1;
            int dt = MIRAGE_TOK_EOS;
            (void)hipMemcpyAsync(&dt, dec_ws.d_mtp_next_tok, sizeof(int), hipMemcpyDeviceToHost, stream);
            (void)hipStreamSynchronize(stream);
            return dt;
        };

        auto run_two_tokens = [&](int tok_a, int tok_b, int pos, int out2[2]) {
            MirageHipDec2TokArgs a2{
                tok_a, tok_b,
                (pos >= 1) ? seq[pos - 1] : 0,
                (pos >= 2) ? seq[pos - 2] : 0,
                pos, M, n_obj, n_txt
            };
            (void)hipMemcpyAsync(dec_ws.d_2tok_args, &a2, sizeof(MirageHipDec2TokArgs), hipMemcpyHostToDevice, stream);
            if (dec_ws.verify2_graph) {
                (void)hipGraphLaunch(dec_ws.verify2_graph, stream);
            } else if (!dec_ws.verify2_graph_attempted) {
                dec_ws.verify2_graph_attempted = true;
                submit_verify2_graph();
                (void)hipStreamSynchronize(stream);
                hipGraph_t g = nullptr;
                if (hipStreamBeginCapture(stream, hipStreamCaptureModeRelaxed) == hipSuccess) {
                    submit_verify2_graph();
                    if (hipStreamEndCapture(stream, &g) == hipSuccess && g) {
                        if (hipGraphInstantiate(&dec_ws.verify2_graph, g, nullptr, nullptr, 0) != hipSuccess) dec_ws.verify2_graph = nullptr;
                        else fprintf(stderr, "[helios-mirage-hip] Captured 2-token MTP Verify HIP Graph successfully\n");
                        (void)hipGraphDestroy(g);
                    }
                }
            } else {
                submit_verify2_graph();
            }
            (void)hipMemcpyAsync(out2, dec_ws.d_next_tok, 2 * sizeof(int), hipMemcpyDeviceToHost, stream);
            (void)hipStreamSynchronize(stream);
        };

        int next_tok = MIRAGE_TOK_EOS;
        for (size_t pi = 0; pi < prompt.size(); ++pi) {
            int pos = int(seq.size());
            if (use_mtp && pi > 0) {
                (void)run_mtp_step(0, prompt[pi], pos - 1, false);
            }
            seq.push_back(prompt[pi]);
            next_tok = run_one_token(prompt[pi], pos, pi + 1 == prompt.size());
        }
        int gen_toks = 0;
        if (use_mtp && next_tok != MIRAGE_TOK_EOS && max_steps >= 2 && int(seq.size()) < DecWs::MAX_T - 2) {
            int draft_tok = run_mtp_step(0, next_tok, int(seq.size()) - 1, true);
            while (gen_toks < max_steps && next_tok != MIRAGE_TOK_EOS && int(seq.size()) < DecWs::MAX_T - 2) {
                int pos = int(seq.size());
                int pred2[2] = {MIRAGE_TOK_EOS, MIRAGE_TOK_EOS};
                run_two_tokens(next_tok, draft_tok, pos, pred2);

                seq.push_back(next_tok);
                ++gen_toks;
                if (gen_toks < max_steps && draft_tok != MIRAGE_TOK_EOS && pred2[0] == draft_tok) {
                    seq.push_back(draft_tok);
                    ++gen_toks;
                    next_tok = pred2[1];
                    if (next_tok == MIRAGE_TOK_EOS || gen_toks >= max_steps) break;
                    (void)run_mtp_step(0, draft_tok, pos, false);
                    draft_tok = run_mtp_step(1, next_tok, pos + 1, true);
                } else {
                    next_tok = pred2[0];
                    if (next_tok == MIRAGE_TOK_EOS || gen_toks >= max_steps) break;
                    draft_tok = run_mtp_step(0, next_tok, pos, true);
                }
            }
        } else {
            while (gen_toks < max_steps && next_tok != MIRAGE_TOK_EOS && int(seq.size()) < DecWs::MAX_T - 1) {
                int pos = int(seq.size());
                seq.push_back(next_tok);
                ++gen_toks;
                next_tok = run_one_token(next_tok, pos, true);
            }
        }

        decode_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        out_tok_count = gen_toks;
        parse_mirage_scene_graph(seq, rec);
    }

    // Native GPU Instant Zero-Shot `name_head` Slot Classifier (< 0.15 ms!)
    void run_fast_name_head_gpu(
        BatchWs& ws, int bi, const MirageLetterboxCanvas& canvas,
        const DecodedDetections& det, const MirageDescribeOptions& opts,
        std::vector<MirageObject>& objs)
    {
        if (!has_name_head || !dec_ws.allocated || det.obj_centers.empty()) return;
        int K = std::min(int(det.obj_centers.size()), 64);
        std::vector<MirageHipSlotDesc> descs;
        descs.reserve(K);
        for (int i = 0; i < K; ++i) {
            descs.push_back({det.obj_centers[i].first, det.obj_centers[i].second, MIRAGE_OBJ_SLOT_BASE + i,
                             det.obj_cboxes[i][0], det.obj_cboxes[i][1], det.obj_cboxes[i][2], det.obj_cboxes[i][3]});
        }
        float h_v16[256];
        canvas.fill_valid_mask(16, h_v16);
        const __half* lvl_bi   = ws.level_acc + size_t(bi) * 256 * 512;
        const __half* dnorm_bi = ws.det_norm  + size_t(bi) * 64 * 64 * 128;
        (void)hipMemcpyAsync(dec_ws.d_v16, h_v16, 256 * sizeof(float), hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(dec_ws.d_slot_descs, descs.data(), size_t(K) * sizeof(MirageHipSlotDesc), hipMemcpyHostToDevice, stream);
        k_mirage_dec_prep_slots_hip<<<K, 256, 0, stream>>>(
            dnorm_bi, lvl_bi, dec_ws.d_v16, dec_ws.d_slot_descs, K, dec_ws.d_slot_f192, dec_ws.d_slot_ebar);
        pw_f16_to_f32(dec_ws.d_slot_ebar, w_name_head, dec_ws.d_name_proj, K, 512, 512);
        std::vector<float> h_proj(size_t(K) * 512);
        (void)hipMemcpyAsync(h_proj.data(), dec_ws.d_name_proj, h_proj.size() * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);
        name_matcher.score_and_filter(h_proj.data(), K, opts, objs);
    }

    // Native GPU Batched CTC Latin OCR Reader (`reader/*`, 30 tensors, pure FP32)
    void ensure_ocr_ws(int need_n) {
        if (need_n <= ocr_ws.cap) return;
        auto fd = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        fd(ocr_ws.in_rgb); fd(ocr_ws.logits);
        fd(ocr_ws.buf_a); fd(ocr_ws.buf_b); fd(ocr_ws.seq); fd(ocr_ws.up); fd(ocr_ws.out_ids);
        int cap = std::max(need_n, std::max(16, ocr_ws.cap * 2));
        (void)hipMalloc(&ocr_ws.in_rgb,  size_t(cap) * 48 * 320 * 3 * sizeof(float));
        (void)hipMalloc(&ocr_ws.buf_a,   size_t(cap) * 24 * 160 * 32 * sizeof(float));
        (void)hipMalloc(&ocr_ws.buf_b,   size_t(cap) * 24 * 160 * 32 * sizeof(float));
        (void)hipMalloc(&ocr_ws.seq,     size_t(cap) * 80 * 384 * sizeof(float));
        (void)hipMalloc(&ocr_ws.up,      size_t(cap) * 80 * 768 * sizeof(float));
        (void)hipMalloc(&ocr_ws.logits,  size_t(cap) * 80 * 307 * sizeof(float));
        (void)hipMalloc(&ocr_ws.out_ids, size_t(cap) * 80 * sizeof(int));
        ocr_ws.cap = cap;
    }

    void run_ocr_gpu_batch(const std::vector<MirageRgbImage>& imgs, std::vector<DecodedDetections>& decoded) {
        std::vector<float> h_wins;
        std::vector<MirageCpuOcrReader::GpuOcrWindowMeta> metas;
        for (size_t bi = 0; bi < imgs.size(); ++bi) {
            for (size_t ti = 0; ti < decoded[bi].raw_texts.size(); ++ti) {
                MirageCpuOcrReader::prepare_gpu_windows(imgs[bi], int(bi), int(ti),
                                                        decoded[bi].raw_texts[ti].bbox, h_wins, metas);
            }
        }
        int N = int(metas.size());
        if (N <= 0) return;

        ensure_ocr_ws(N);
        (void)hipMemcpyAsync(ocr_ws.in_rgb, h_wins.data(), h_wins.size() * sizeof(float), hipMemcpyHostToDevice, stream);

        k_mirage_ocr_rgb_3x3_norm_silu_f32_hip<<<dim3(1, 160, N * 24), 32, 0, stream>>>(
            ocr_ws.in_rgb, w_r_w0, w_r_sn0, ocr_ws.buf_a, N, 48, 320, 24, 160, 32, 1e-6f);
        k_mirage_ocr_dw_3x3_f32_hip<<<dim3(1, 80, N * 12), 32, 0, stream>>>(
            ocr_ws.buf_a, w_r_dw0, ocr_ws.buf_b, N, 24, 160, 12, 80, 32, 2, 2);
        pw_f32(ocr_ws.buf_b, w_r_pw0, ocr_ws.buf_a, N * 12 * 80, 32, 64);
        k_mirage_ocr_zc_rmsnorm_f32_hip<<<grid_rows_2d(N * 12 * 80), 128, 0, stream>>>(ocr_ws.buf_a, w_r_sn1, ocr_ws.buf_b, N * 12 * 80, 64, 1e-6f, 1);

        k_mirage_ocr_dw_3x3_f32_hip<<<dim3(2, 80, N * 6), 32, 0, stream>>>(
            ocr_ws.buf_b, w_r_dw1, ocr_ws.buf_a, N, 12, 80, 6, 80, 64, 2, 1);
        pw_f32(ocr_ws.buf_a, w_r_pw1, ocr_ws.buf_b, N * 6 * 80, 64, 128);
        k_mirage_ocr_zc_rmsnorm_f32_hip<<<grid_rows_2d(N * 6 * 80), 128, 0, stream>>>(ocr_ws.buf_b, w_r_sn2, ocr_ws.buf_a, N * 6 * 80, 128, 1e-6f, 1);

        k_mirage_ocr_dw_3x3_f32_hip<<<dim3(4, 80, N * 3), 32, 0, stream>>>(
            ocr_ws.buf_a, w_r_dw2, ocr_ws.buf_b, N, 6, 80, 3, 80, 128, 2, 1);
        pw_f32(ocr_ws.buf_b, w_r_pw2, ocr_ws.buf_a, N * 3 * 80, 128, 384);
        k_mirage_ocr_zc_rmsnorm_f32_hip<<<grid_rows_2d(N * 3 * 80), 128, 0, stream>>>(ocr_ws.buf_a, w_r_sn3, ocr_ws.buf_b, N * 3 * 80, 384, 1e-6f, 1);

        size_t seq_elems = size_t(N) * 80 * 384;
        k_mirage_ocr_pool_h3_hip<<<(seq_elems + 255) / 256, 256, 0, stream>>>(ocr_ws.buf_b, ocr_ws.seq, N);
        for (const auto& blk : r_blks) {
            k_mirage_ocr_zc_rmsnorm_f32_hip<<<grid_rows_2d(N * 80), 128, 0, stream>>>(ocr_ws.seq, blk.norm, ocr_ws.buf_a, N * 80, 384, 1e-6f, 0);
            k_mirage_ocr_dw1d_5_hip<<<(seq_elems + 255) / 256, 256, 0, stream>>>(ocr_ws.buf_a, blk.mix, ocr_ws.buf_b, N);
            pw_f32(ocr_ws.buf_b, blk.up, ocr_ws.up, N * 80, 384, 768);
            k_mirage_ocr_swiglu_hip<<<(seq_elems + 255) / 256, 256, 0, stream>>>(ocr_ws.up, ocr_ws.buf_a, N);
            pw_f32(ocr_ws.buf_a, blk.down, ocr_ws.buf_b, N * 80, 384, 384);
            k_mirage_ocr_add_hip<<<(seq_elems + 255) / 256, 256, 0, stream>>>(ocr_ws.seq, ocr_ws.buf_b, seq_elems);
        }
        k_mirage_ocr_zc_rmsnorm_f32_hip<<<grid_rows_2d(N * 80), 128, 0, stream>>>(ocr_ws.seq, w_r_fn, ocr_ws.buf_a, N * 80, 384, 1e-6f, 0);
        pw_f32(ocr_ws.buf_a, w_r_out_k, ocr_ws.logits, N * 80, 384, 307);
        k_mirage_ocr_ctc_argmax_hip<<<N * 80, 32, 0, stream>>>(ocr_ws.logits, w_r_out_b, ocr_ws.out_ids, N * 80);

        std::vector<int> h_ids(size_t(N) * 80);
        (void)hipMemcpyAsync(h_ids.data(), ocr_ws.out_ids, h_ids.size() * sizeof(int), hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);

        std::map<std::pair<int, int>, std::vector<int>> grouped;
        for (int wi = 0; wi < N; ++wi) {
            const auto& m = metas[wi];
            auto& dst = grouped[{m.batch_idx, m.text_idx}];
            for (int t = m.keep_start; t < m.keep_end; ++t) {
                dst.push_back(h_ids[size_t(wi) * 80 + t]);
            }
        }
        for (const auto& kv : grouped) {
            decoded[kv.first.first].raw_texts[kv.first.second].text = ocr.decode_ctc_ids(kv.second);
        }
    }

    std::vector<MirageVisionRecord> process_batch(
        const std::vector<MirageRgbImage>& imgs,
        const MirageDescribeOptions& opts)
    {
        std::lock_guard<std::mutex> lk(exec_mu);
        const int B = int(imgs.size());
        std::vector<MirageVisionRecord> out(B);
        if (B <= 0 || !loaded) return out;
        frames_total.fetch_add(uint64_t(B), std::memory_order_relaxed);

        BatchWs& ws = get_ws(B);
        auto t0 = std::chrono::steady_clock::now();
        std::vector<MirageLetterboxCanvas> canvases(B);
        size_t max_raw = 0;
        for (int bi = 0; bi < B; ++bi) max_raw = std::max(max_raw, imgs[bi].data.size());
        ensure_raw_cap(ws, max_raw);
        for (int bi = 0; bi < B; ++bi) {
            canvases[bi] = compute_letterbox_canvas(imgs[bi].width, imgs[bi].height, 512);
            canvases[bi].fill_valid_mask(32, ws.h_v32.data() + size_t(bi) * 1024);
            canvases[bi].fill_valid_mask(64, ws.h_v64.data() + size_t(bi) * 4096);
            if (opts.include_masks) canvases[bi].fill_valid_mask(128, ws.h_v128.data() + size_t(bi) * 16384);
            (void)hipMemcpyAsync(ws.d_raw_u8, imgs[bi].data.data(), imgs[bi].data.size(), hipMemcpyHostToDevice, stream);
            k_mirage_letterbox_u8_to_f32_hip<<<(512 * 512 + 255) / 256, 256, 0, stream>>>(
                ws.d_raw_u8, ws.in_rgb + size_t(bi) * 512 * 512 * 3,
                imgs[bi].width, imgs[bi].height, canvases[bi].resized_w, canvases[bi].resized_h,
                canvases[bi].pad_x, canvases[bi].pad_y, 512);
        }
        (void)hipMemcpyAsync(ws.v32, ws.h_v32.data(), ws.h_v32.size() * sizeof(float), hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(ws.v64, ws.h_v64.data(), ws.h_v64.size() * sizeof(float), hipMemcpyHostToDevice, stream);
        if (opts.include_masks) (void)hipMemcpyAsync(ws.v128, ws.h_v128.data(), ws.h_v128.size() * sizeof(float), hipMemcpyHostToDevice, stream);
        (void)hipStreamSynchronize(stream);
        double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        auto t1 = std::chrono::steady_clock::now();
        run_detect(ws);
        (void)hipMemcpyAsync(ws.h_det_out.data(), ws.det_out, ws.h_det_out.size() * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);
        double det_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

        double mask_ms = 0.0;
        if (opts.include_masks) {
            auto t2 = std::chrono::steady_clock::now();
            run_masks(ws);
            (void)hipMemcpyAsync(ws.h_protos.data(), ws.protos, ws.h_protos.size() * sizeof(float), hipMemcpyDeviceToHost, stream);
            (void)hipMemcpyAsync(ws.h_coefs.data(),  ws.coefs,  ws.h_coefs.size()  * sizeof(float), hipMemcpyDeviceToHost, stream);
            (void)hipStreamSynchronize(stream);
            mask_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t2).count();
        }

        auto t3 = std::chrono::steady_clock::now();
        for (int p = 0; p < B * 4096; ++p) {
            float* d = ws.h_det_out.data() + size_t(p) * 10;
            for (int c = 0; c < 10; ++c) d[c] += h_dense_bias[c];
        }
        std::vector<DecodedDetections> decoded(B);
        for (int bi = 0; bi < B; ++bi) {
            decoded[bi] = decode_centernet(ws.h_det_out.data() + size_t(bi) * 4096 * 10,
                                           ws.h_v64.data() + size_t(bi) * 4096, canvases[bi], opts);
            if (opts.include_masks) {
                const float* p128 = ws.h_protos.data() + size_t(bi) * 128 * 128 * 32;
                const float* c64  = ws.h_coefs.data()  + size_t(bi) * 64 * 64 * 32;
                for (size_t oi = 0; oi < decoded[bi].objects.size(); ++oi) {
                    auto [cy, cx] = decoded[bi].obj_centers[oi];
                    assemble_object_mask(c64 + (cy * 64 + cx) * 32, p128, decoded[bi].objects[oi], canvases[bi]);
                }
            }
        }
        double post_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t3).count();

        auto t4 = std::chrono::steady_clock::now();
        if (opts.include_ocr) {
            run_ocr_gpu_batch(imgs, decoded);
        }
        double ocr_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t4).count();

        double per_pre = pre_ms / B, per_det = det_ms / B, per_mask = mask_ms / B, per_post = post_ms / B, per_ocr = ocr_ms / B;
        for (int bi = 0; bi < B; ++bi) {
            out[bi].model = "cactus-mirage-51m";
            out[bi].image_width = imgs[bi].width;
            out[bi].image_height = imgs[bi].height;
            out[bi].objects = decoded[bi].objects;
            out[bi].text = decoded[bi].raw_texts;

            double scene_ms = 0.0;
            int scene_toks = 0;
            if (opts.include_scene && has_decoder) {
                decode_scene_graph_gpu(ws, bi, canvases[bi], decoded[bi], opts, out[bi], scene_ms, scene_toks);
            } else if (has_name_head && (opts.fast_names || !opts.watch_list.empty())) {
                auto tn0 = std::chrono::steady_clock::now();
                run_fast_name_head_gpu(ws, bi, canvases[bi], decoded[bi], opts, out[bi].objects);
                scene_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tn0).count();
            }
            double per_tot = per_pre + per_det + per_mask + scene_ms + per_post + per_ocr;
            out[bi].timing = {per_pre, per_det, per_mask, scene_ms, scene_toks, per_post, per_ocr,
                              per_tot, 1000.0 / std::max(per_tot, 0.001)};
        }
        return out;
    }

    MirageVisionRecord process_image(const MirageRgbImage& img, const MirageDescribeOptions& opts) {
        std::vector<MirageRgbImage> v = {img};
        return process_batch(v, opts)[0];
    }

    void run_benchmark(const MirageRgbImage& img, int frames = 10) {
        fprintf(stderr, "==========================================================================\n");
        fprintf(stderr, "HELIOS NATIVE HIP (RDNA 3.5 WMMA + GRAPH) — MIRAGE 51.3M BENCHMARK\n");
        fprintf(stderr, "==========================================================================\n");
        MirageDescribeOptions opts_fast; opts_fast.include_masks = false; opts_fast.include_ocr = false;
        MirageDescribeOptions opts_mask; opts_mask.include_masks = true;  opts_mask.include_ocr = false;
        MirageDescribeOptions opts_full; opts_full.include_masks = true;  opts_full.include_ocr = true;

        auto bench_mode = [&](const char* label, int B, const MirageDescribeOptions& opts, int reps) {
            std::vector<MirageRgbImage> batch(B, img);
            (void)process_batch(batch, opts); // warmup + capture HIP Graph!
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) (void)process_batch(batch, opts);
            double e2e_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / double(reps * B);

            // Pure GPU throughput (pre-uploaded canvas, apples-to-apples with mirage-vk bench)
            BatchWs& ws = get_ws(B);
            auto tg0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                run_detect(ws);
                if (opts.include_masks) run_masks(ws);
            }
            double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count() / double(reps * B);
            fprintf(stderr, "  %-34s : E2E %5.2f ms (%6.2f img/s) | GPU %5.2f ms (%6.2f img/s)%s\n",
                    label, e2e_ms, 1000.0 / e2e_ms, gpu_ms, 1000.0 / gpu_ms,
                    ws.det_graph ? " [graph]" : "");
        };

        bench_mode("Single-stream (B=1) Detect-only",     1,  opts_fast, frames);
        bench_mode("Single-stream (B=1) Detect+Masks",    1,  opts_mask, frames);
        bench_mode("Multi-cam Batch B=4 (Detect+Masks)",  4,  opts_mask, 4);
        bench_mode("Multi-cam Batch B=4 (Detect-only)",   4,  opts_fast, 5);
        bench_mode("Multi-cam Batch B=8 (Detect-only)",   8,  opts_fast, 5);
        bench_mode("Multi-cam Batch B=12 (Detect-only)", 12,  opts_fast, 4);

        (void)process_image(img, opts_full); // warmup GPU OCR workspace
        auto rec = process_image(img, opts_full);
        fprintf(stderr, "  Calibrated check: %zu objects, %zu text lines (GPU OCR %.2f ms)\n",
                rec.objects.size(), rec.text.size(), rec.timing.ocr_ms);
        if (!rec.objects.empty()) {
            const auto& o = rec.objects[0];
            fprintf(stderr, "    obj[0]  score=%.3f bbox=[%.1f, %.1f, %.1f, %.1f] mask_cov=%.3f\n",
                    o.score, o.bbox[0], o.bbox[1], o.bbox[2], o.bbox[3], o.mask_coverage);
        }
        for (size_t i = 0; i < std::min<size_t>(3, rec.text.size()); ++i) {
            fprintf(stderr, "    text[%zu] score=%.3f bbox=[%.1f, %.1f, %.1f, %.1f] text=\"%s\"\n",
                    i, rec.text[i].score, rec.text[i].bbox[0], rec.text[i].bbox[1],
                    rec.text[i].bbox[2], rec.text[i].bbox[3], rec.text[i].text.c_str());
        }
        if (has_name_head) {
            MirageDescribeOptions opts_nh;
            opts_nh.include_masks = true; opts_nh.include_ocr = false; opts_nh.fast_names = true;
            auto rec_nh = process_image(img, opts_nh);
            fprintf(stderr, "  GPU name_head (B=1, zero-decode) : E2E %5.2f ms (name_head %.2f ms) | top0=\"%s\" (cos=%.2f)\n",
                    rec_nh.timing.total_ms, rec_nh.timing.scene_decode_ms,
                    rec_nh.objects.empty() ? "-" : rec_nh.objects[0].name.c_str(),
                    rec_nh.objects.empty() ? 0.0f : rec_nh.objects[0].label_score);
        }
        if (has_decoder) {
            for (int use_mtp_flag : {0, 1}) {
                MirageDescribeOptions opts_sc;
                opts_sc.include_masks = true; opts_sc.include_ocr = false;
                opts_sc.include_scene = true; opts_sc.include_reasoning = true;
                opts_sc.use_mtp = (use_mtp_flag != 0);
                opts_sc.max_scene_tokens = 360;
                (void)process_image(img, opts_sc); // warmup + capture HIP graph
                auto sc_rec = process_image(img, opts_sc);
                double tps = sc_rec.timing.scene_tokens * 1000.0 / std::max(sc_rec.timing.scene_decode_ms, 0.001);
                fprintf(stderr, "  SceneGraph (think, MTP=%d)        : E2E %6.1f ms | Dec %6.1f ms (%d tok = %6.1f tok/s)%s | objs=%zu rels=%zu\n",
                        use_mtp_flag, sc_rec.timing.total_ms, sc_rec.timing.scene_decode_ms,
                        sc_rec.timing.scene_tokens, tps,
                        (use_mtp_flag ? (dec_ws.verify2_graph ? " [graph2]" : "") : (dec_ws.step_graph ? " [graph]" : "")),
                        sc_rec.objects.size(), sc_rec.relations.size());
                if (use_mtp_flag == 1) {
                    for (size_t i = 0; i < std::min<size_t>(5, sc_rec.objects.size()); ++i) {
                        const auto& o = sc_rec.objects[i];
                        fprintf(stderr, "    E%d %-14s @%-14s sc=%.2f\n", o.id, o.name.c_str(), o.position.c_str(), o.score);
                    }
                    for (size_t i = 0; i < std::min<size_t>(5, sc_rec.relations.size()); ++i) {
                        const auto& rl = sc_rec.relations[i];
                        fprintf(stderr, "    R E%d --%s--> E%d\n", rl.subject, rl.predicate.c_str(), rl.object);
                    }
                }
            }
        }
        fprintf(stderr, "==========================================================================\n");
    }
};

} // namespace mirage
} // namespace halo
