#pragma once
// ============================================================================
// Native Intel Panther Lake (Arc B390 Xe3) SYCL + oneMKL XMX Backend for
// Cactus Compute Mirage (51.3M) Vision Engine inside Helios
// ============================================================================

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

#include "sycl_runtime.hpp"
#include "mirage_common.hpp"

namespace halo {
namespace mirage {

inline __half sycl_store_f16(float x) {
    return __float2half(sycl_fminf(sycl_fmaxf(x, -65000.0f), 65000.0f));
}

inline uint32_t mirage_bitrev9(uint32_t v) {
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

inline uint32_t mirage_seq_idx(uint32_t j) {
    return mirage_bitrev9(j ^ (j >> 1u));
}

inline float sycl_gelu_tanh(float z) {
    float c = 0.7978845608028654f * (z + 0.044715f * z * z * z);
    return 0.5f * z * (1.0f + sycl_tanhf(c));
}

// 0. GPU Bilinear Letterbox + Normalization (u8 RGB -> FP32 512x512 [-1, 1], pad=-1.0 black)
inline void k_mirage_letterbox_u8_to_f32(
    sycl::queue& q, const uint8_t* src_rgb, float* dst_rgb,
    int orig_w, int orig_h, int resized_w, int resized_h, int pad_x, int pad_y, int canvas_size)
{
    const int total_pix = canvas_size * canvas_size;
    dim3 grid(uint32_t((total_pix + 255) / 256), 1, 1);
    dim3 block(256, 1, 1);
    const float pad_val = -1.0f;
    const float x_ratio = float(orig_w) / float(resized_w);
    const float y_ratio = float(orig_h) / float(resized_h);
    const float inv_127_5 = 1.0f / 127.5f;
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int pix = int(blockIdx.x) * int(blockDim.x) + int(threadIdx.x);
        if (pix >= total_pix) return;
        int row_y = pix / canvas_size;
        int col_x = pix % canvas_size;
        size_t out_off = size_t(pix) * 3;
        if (row_y < pad_y || row_y >= pad_y + resized_h || col_x < pad_x || col_x >= pad_x + resized_w) {
            dst_rgb[out_off + 0] = pad_val;
            dst_rgb[out_off + 1] = pad_val;
            dst_rgb[out_off + 2] = pad_val;
            return;
        }
        int dy = row_y - pad_y;
        int dx = col_x - pad_x;
        float sy = sycl_fminf(sycl_fmaxf((float(dy) + 0.5f) * y_ratio - 0.5f, 0.0f), float(orig_h - 1));
        float sx = sycl_fminf(sycl_fmaxf((float(dx) + 0.5f) * x_ratio - 0.5f, 0.0f), float(orig_w - 1));
        int y0 = int(sycl::floor(sy));
        int x0 = int(sycl::floor(sx));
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
    });
}

// 1. Fused RGB 3x3 Stride-2 Stem Conv + ZCRMSNorm + SiLU (FP32 RGB -> FP16 [B, 256, 256, 32])
inline void k_mirage_rgb_3x3_norm_silu(
    sycl::queue& q, const float* inp, const float* w, const float* scale, __half* outp,
    int batch, int in_h, int in_w, int out_h, int out_w, int out_c, float eps)
{
    dim3 grid(uint32_t((out_c + 31) / 32), uint32_t(out_w), uint32_t(batch * out_h));
    dim3 block(32, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int oc = int(threadIdx.x);
        int ox = int(blockIdx.y);
        int by = int(blockIdx.z);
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
        auto sg = _it.get_sub_group();
        float sq = acc * acc;
        for (int mask = 16; mask > 0; mask >>= 1) sq += sg_shfl_xor(sg, sq, mask);
        float inv_rms = sycl_rsqrtf(sq / float(out_c) + eps);
        float v = acc * inv_rms * (1.0f + scale[oc]);
        v = v / (1.0f + sycl_expf(-v));
        outp[((size_t(b) * out_h + oy) * out_w + ox) * out_c + oc] = sycl_store_f16(v);
    });
}

// 2. Coalesced 3x3 Depthwise Conv (FP16 -> FP16, optional residual add)
inline void k_mirage_dw_3x3(
    sycl::queue& q, const __half* inp, const float* w, __half* outp,
    int batch, int in_h, int in_w, int out_h, int out_w, int channels,
    int stride_h, int stride_w, bool add_res)
{
    dim3 grid(uint32_t((channels + 31) / 32), uint32_t(out_w), uint32_t(batch * out_h));
    dim3 block(32, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int c = int(blockIdx.x * blockDim.x + threadIdx.x);
        int ox = int(blockIdx.y);
        int by = int(blockIdx.z);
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
            outp[out_idx] = sycl_store_f16(__half2float(outp[out_idx]) + acc);
        } else {
            outp[out_idx] = sycl_store_f16(acc);
        }
    });
}

// 3. Zero-Centered RMSNorm + Optional SiLU (FP16 -> FP16)
inline void k_mirage_zc_rmsnorm(
    sycl::queue& q, const __half* x, const float* s, __half* y,
    int num_rows, int dim, float eps, bool apply_silu)
{
    uint32_t gx = uint32_t(std::min(num_rows, 32768));
    uint32_t gy = uint32_t((num_rows + 32767) / 32768);
    dim3 grid(gx, gy, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int row = int(blockIdx.y * gridDim.x + blockIdx.x);
        if (row >= num_rows) return;
        int tid = int(threadIdx.x);
        size_t base = size_t(row) * dim;

        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float sq = 0.0f;
        for (int c = tid; c < dim; c += 128) {
            float v = __half2float(x[base + c]);
            sq += v * v;
        }
        for (int mask = 16; mask > 0; mask >>= 1) sq += sg_shfl_xor(sg, sq, mask);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3];
        float inv_rms = sycl_rsqrtf(tot / float(dim) + eps);
        for (int c = tid; c < dim; c += 128) {
            float v = __half2float(x[base + c]) * inv_rms * (1.0f + s[c]);
            if (apply_silu) v = v / (1.0f + sycl_expf(-v));
            y[base + c] = sycl_store_f16(v);
        }
    });
}

// 4. Fused Body Spatial Mixer: SiLU(dw_gate(x) + bg) * (dw_value(x) + bv)
inline void k_mirage_body_gated_dw_3x3(
    sycl::queue& q, const __half* inp,
    const float* wg, const float* bg, const float* wv, const float* bv,
    __half* outp, int batch, int h, int w, int channels)
{
    dim3 grid(uint32_t((channels + 31) / 32), uint32_t(w), uint32_t(batch * h));
    dim3 block(32, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int c = int(blockIdx.x * blockDim.x + threadIdx.x);
        int ox = int(blockIdx.y);
        int by = int(blockIdx.z);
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
        float out_v = (acc_g / (1.0f + sycl_expf(-acc_g))) * acc_v;
        outp[((size_t(b) * h + oy) * w + ox) * channels + c] = sycl_store_f16(out_v);
    });
}

// 5. Subgroup-Accelerated 2-Token FP16-Weight HConvGLU with Optional Fused Residual Add
inline void k_mirage_hconvglu_2tok(
    sycl::queue& q, const __half* x_in,
    const __half* w_gate, const float* b_gate, const __half* w_val, const __half* w_out,
    __half* y_io, int num_tokens, bool add_residual)
{
    dim3 grid(uint32_t((num_tokens + 1) / 2), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tok0 = int(blockIdx.x) * 2;
        if (tok0 >= num_tokens) return;
        bool has1 = (tok0 + 1) < num_tokens;

        uint32_t tid = threadIdx.x;
        uint32_t c0 = tid * 2u;
        uint32_t c1 = c0 + 1u;
        uint32_t seq0 = mirage_seq_idx(c0);
        uint32_t seq1 = mirage_seq_idx(c1);
        const float inv_sqrt_512 = 0.04419417382415922f;

        auto& s_a   = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto& s_tmp = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto& s_u0  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto& s_u1  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto sg = _it.get_sub_group();

        auto fwht512 = [&](float v0, float v1) {
            float t0 = v0 + v1;
            float t1 = v0 - v1;
            v0 = t0; v1 = t1;
            for (uint32_t mask = 1u; mask <= 8u; mask <<= 1u) {
                float p0 = sg_shfl_xor(sg, v0, int(mask));
                float p1 = sg_shfl_xor(sg, v1, int(mask));
                bool lo = (tid & mask) == 0u;
                v0 = lo ? (v0 + p0) : (p0 - v0);
                v1 = lo ? (v1 + p1) : (p1 - v1);
            }
            s_a[c0] = v0;
            s_a[c1] = v1;
            __syncthreads();

            { uint32_t i0 = (tid >> 5u) * 64u + (tid & 31u), i1 = i0 + 32u; float a = s_a[i0], b = s_a[i1]; s_tmp[i0] = a + b; s_tmp[i1] = a - b; }
            __syncthreads();
            { uint32_t i0 = (tid >> 6u) * 128u + (tid & 63u), i1 = i0 + 64u; float a = s_tmp[i0], b = s_tmp[i1]; s_a[i0] = a + b; s_a[i1] = a - b; }
            __syncthreads();
            { uint32_t i0 = (tid >> 7u) * 256u + (tid & 127u), i1 = i0 + 128u; float a = s_a[i0], b = s_a[i1]; s_tmp[i0] = a + b; s_tmp[i1] = a - b; }
            __syncthreads();
            { float a = s_tmp[tid], b = s_tmp[tid + 256u]; s_a[tid] = a + b; s_a[tid + 256u] = a - b; }
            __syncthreads();
        };

        size_t base0 = size_t(tok0) * 512;
        fwht512(__half2float(x_in[base0 + c0]), __half2float(x_in[base0 + c1]));
        s_u0[c0] = s_a[seq0] * inv_sqrt_512;
        s_u0[c1] = s_a[seq1] * inv_sqrt_512;

        size_t base1 = size_t(tok0 + 1) * 512;
        if (has1) {
            __syncthreads();
            fwht512(__half2float(x_in[base1 + c0]), __half2float(x_in[base1 + c1]));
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
        s_u0[c0] = sycl_gelu_tanh(ag0_0) * av0_0;
        s_u0[c1] = sycl_gelu_tanh(ag1_0) * av1_0;
        if (has1) {
            s_u1[c0] = sycl_gelu_tanh(ag0_1) * av0_1;
            s_u1[c1] = sycl_gelu_tanh(ag1_1) * av1_1;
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
        fwht512(s_tmp[c0], s_tmp[c1]);
        float y0_0 = s_a[c0] * inv_sqrt_512;
        float y0_1 = s_a[c1] * inv_sqrt_512;
        if (add_residual) {
            y_io[base0 + c0] = sycl_store_f16(__half2float(y_io[base0 + c0]) + y0_0);
            y_io[base0 + c1] = sycl_store_f16(__half2float(y_io[base0 + c1]) + y0_1);
        } else {
            y_io[base0 + c0] = sycl_store_f16(y0_0);
            y_io[base0 + c1] = sycl_store_f16(y0_1);
        }

        if (has1) {
            __syncthreads();
            s_tmp[seq0] = o0_1;
            s_tmp[seq1] = o1_1;
            __syncthreads();
            fwht512(s_tmp[c0], s_tmp[c1]);
            float y1_0 = s_a[c0] * inv_sqrt_512;
            float y1_1 = s_a[c1] * inv_sqrt_512;
            if (add_residual) {
                y_io[base1 + c0] = sycl_store_f16(__half2float(y_io[base1 + c0]) + y1_0);
                y_io[base1 + c1] = sycl_store_f16(__half2float(y_io[base1 + c1]) + y1_1);
            } else {
                y_io[base1 + c0] = sycl_store_f16(y1_0);
                y_io[base1 + c1] = sycl_store_f16(y1_1);
            }
        }
    });
}

// 6. Fused ConvNeXt-V2 GRN + Residual Add
inline void k_mirage_grn_residual(
    sycl::queue& q, const __half* x, const float* gamma, const float* beta, __half* res,
    int batch, int pixels_per_img, int channels)
{
    dim3 grid(uint32_t(batch), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int b = int(blockIdx.x);
        if (b >= batch) return;
        int tid = int(threadIdx.x);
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
        float g0 = sycl_sqrtf(sq0 + 1e-6f);
        float g1 = sycl_sqrtf(sq1 + 1e-6f);

        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float s = g0 + g1;
        for (int mask = 16; mask > 0; mask >>= 1) s += sg_shfl_xor(sg, s, mask);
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
            res[off + c0] = sycl_store_f16(__half2float(res[off + c0]) + v0 + gm0 * (v0 * nx0) + bt0);
            res[off + c1] = sycl_store_f16(__half2float(res[off + c1]) + v1 + gm1 * (v1 * nx1) + bt1);
        }
    });
}

// 7. Pack Top-12 Sequence + Registers & Zero Level Memory
inline void k_mirage_pack_top_seq(
    sycl::queue& q, const __half* x, const float* regs, __half* seq, __half* level_acc,
    int batch, int n_reg, int dim)
{
    int n_tok = 256 + n_reg;
    size_t total = size_t(batch) * n_tok * dim;
    dim3 grid(uint32_t((total + 255) / 256), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
            seq[idx] = sycl_store_f16(regs[(t - 256) * dim + c]);
        }
    });
}

// 8. In-Place Q/K ZCRMSNorm + Exact 32-dim Split-Half 2D Axial RoPE
inline void k_mirage_top_qk_norm_rope(
    sycl::queue& q, __half* q_buf, __half* k_buf, const float* q_scale, const float* k_scale,
    int batch, int n_tok, float rope_theta, float eps)
{
    int total_rows = batch * n_tok;
    dim3 grid(uint32_t(total_rows), 1, 1);
    dim3 block(32, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int row = int(blockIdx.x);
        if (row >= total_rows) return;
        int tid = int(threadIdx.x);
        int tok = row % n_tok;
        bool do_rope = (tok < 256);
        float py = float(tok / 16);
        float px = float(tok % 16);

        auto& s_buf = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(_it.get_group());
        auto sg = _it.get_sub_group();

        auto norm_rope = [&](float v, float sc) -> float {
            float sq = v * v;
            for (int mask = 16; mask > 0; mask >>= 1) sq += sg_shfl_xor(sg, sq, mask);
            float inv_rms = sycl_rsqrtf(sq / 32.0f + eps);
            s_buf[tid] = v * inv_rms * (1.0f + sc);
            __syncthreads();
            if (do_rope) {
                if (tid < 16) {
                    int local_i = tid & 7;
                    float pos = (tid < 8) ? py : px;
                    float freq = sycl_powf(rope_theta, -float(2 * local_i) / 16.0f);
                    float ang = pos * freq;
                    float cs = sycl_cosf(ang), sn = sycl_sinf(ang);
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
            float out_v = norm_rope(__half2float(q_buf[base + tid]), qs);
            q_buf[base + tid] = sycl_store_f16(out_v);
        }
        size_t kbase = size_t(row) * 32;
        float k_out = norm_rope(__half2float(k_buf[kbase + tid]), k_scale[tid]);
        k_buf[kbase + tid] = sycl_store_f16(k_out);
    });
}

// 9. Top-12 Bidirectional 4-Head / 1-KV-Head GQA + Sigmoid Gate
inline void k_mirage_top_gqa_attn(
    sycl::queue& q, const __half* q_buf, const __half* k_buf, const __half* v_buf,
    const __half* gate_buf, __half* outp, int batch, int n_tok, float scale)
{
    dim3 grid(4, uint32_t(n_tok), uint32_t(batch));
    dim3 block(64, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int head = int(blockIdx.x);
        int ti = int(blockIdx.y);
        int b = int(blockIdx.z);
        if (b >= batch || ti >= n_tok || head >= 4) return;
        int tid = int(threadIdx.x);

        auto& s_q      = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(_it.get_group());
        auto& s_scores = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[264]>(_it.get_group());
        auto& s_red    = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(_it.get_group());
        auto sg = _it.get_sub_group();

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
            local_max = sycl_fmaxf(local_max, sc);
        }
        for (int mask = 16; mask > 0; mask >>= 1) local_max = sycl_fmaxf(local_max, sg_shfl_xor(sg, local_max, mask));
        if ((tid & 31) == 0) s_red[tid >> 5] = local_max;
        __syncthreads();
        float max_s = sycl_fmaxf(s_red[0], s_red[1]);

        float local_sum = 0.0f;
        for (int tj = tid; tj < n_tok; tj += 64) {
            float e = sycl_expf(s_scores[tj] - max_s);
            s_scores[tj] = e;
            local_sum += e;
        }
        for (int mask = 16; mask > 0; mask >>= 1) local_sum += sg_shfl_xor(sg, local_sum, mask);
        if ((tid & 31) == 0) s_red[tid >> 5] = local_sum;
        __syncthreads();
        float inv_sum = 1.0f / sycl_fmaxf(s_red[0] + s_red[1], 1e-12f);

        size_t v_img_base = size_t(b) * n_tok * 64;
        float acc = 0.0f;
        for (int tj = 0; tj < n_tok; ++tj) {
            acc += (s_scores[tj] * inv_sum) * __half2float(v_buf[v_img_base + size_t(tj) * 64 + tid]);
        }
        size_t out_idx = (size_t(b) * n_tok + ti) * 256 + head * 64 + tid;
        float g = 1.0f / (1.0f + sycl_expf(-__half2float(gate_buf[out_idx])));
        outp[out_idx] = sycl_store_f16(acc * g);
    });
}

// 10. Scaled In-Place Residual Add
inline void k_mirage_scaled_add(
    sycl::queue& q, __half* dst, const __half* src, size_t len, float scale)
{
    dim3 grid(uint32_t((len + 255) / 256), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
        if (i >= len) return;
        dst[i] = sycl_store_f16(__half2float(dst[i]) + scale * __half2float(src[i]));
    });
}

// 11. Top-12 Level Memory Accumulation (layer_idx = 0..11 or -1 for final enc_norm)
inline void k_mirage_top_level_accum(
    sycl::queue& q, const __half* seq, const float* l_norm, const float* l_gates,
    __half* level_acc, int batch, int n_tok, int layer_idx, float eps)
{
    int total_gp = batch * 256;
    dim3 grid(uint32_t(total_gp), 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int gp = int(blockIdx.x);
        if (gp >= total_gp) return;
        int b = gp / 256;
        int p = gp % 256;
        int tid = int(threadIdx.x);
        size_t seq_base = (size_t(b) * n_tok + p) * 512;
        size_t acc_base = size_t(gp) * 512;

        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float sq = 0.0f;
        for (int c = tid; c < 512; c += 128) {
            float v = __half2float(seq[seq_base + c]);
            sq += v * v;
        }
        for (int mask = 16; mask > 0; mask >>= 1) sq += sg_shfl_xor(sg, sq, mask);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = sycl_rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + eps);

        if (layer_idx < 0) {
            for (int c = tid; c < 512; c += 128) {
                float normed = __half2float(seq[seq_base + c]) * inv_rms * (1.0f + l_norm[c]);
                level_acc[acc_base + c] = sycl_store_f16(__half2float(level_acc[acc_base + c]) + normed);
            }
        } else {
            size_t gate_base = size_t(layer_idx) * 512;
            for (int c = tid; c < 512; c += 128) {
                float normed = __half2float(seq[seq_base + c]) * inv_rms * (1.0f + l_norm[c]);
                float w = l_gates[gate_base + c];
                level_acc[acc_base + c] = sycl_store_f16(__half2float(level_acc[acc_base + c]) + w * normed);
            }
        }
    });
}

// 12. Generic 2x Nearest Upsample + Skip Fuse + Valid Mask (16->32, 32->64, 64->128)
inline void k_mirage_upsample2x_fuse(
    sycl::queue& q, const __half* coarse, const __half* fine, const float* valid, __half* out_feat,
    int batch, int out_h)
{
    int out_pix = out_h * out_h;
    int total_pix = batch * out_pix;
    uint32_t gx = uint32_t(std::min(total_pix, 32768));
    uint32_t gy = uint32_t((total_pix + 32767) / 32768);
    dim3 grid(gx, gy, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int pix = int(blockIdx.y * gridDim.x + blockIdx.x);
        if (pix >= total_pix) return;
        int c = int(threadIdx.x);
        int b = pix / out_pix;
        int rem = pix % out_pix;
        int y = rem / out_h;
        int x = rem % out_h;
        int coarse_h = out_h >> 1;
        int coarse_pix = coarse_h * coarse_h;

        float m = valid[pix];
        size_t src_c = (size_t(b) * coarse_pix + (y >> 1) * coarse_h + (x >> 1)) * 128 + c;
        size_t dst = size_t(pix) * 128 + c;
        out_feat[dst] = sycl_store_f16(m * (__half2float(coarse[src_c]) + __half2float(fine[dst])));
    });
}

// 13. Masked In-Place Residual Add
inline void k_mirage_masked_residual(
    sycl::queue& q, __half* feat, const __half* delta, const float* mask,
    int total_pixels, int channels)
{
    uint32_t gx = uint32_t(std::min(total_pixels, 32768));
    uint32_t gy = uint32_t((total_pixels + 32767) / 32768);
    dim3 grid(gx, gy, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int p = int(blockIdx.y * gridDim.x + blockIdx.x);
        if (p >= total_pixels) return;
        int c = int(threadIdx.x);
        if (c >= channels) return;
        size_t idx = size_t(p) * channels + c;
        feat[idx] = sycl_store_f16(mask[p] * (__half2float(feat[idx]) + __half2float(delta[idx])));
    });
}

// ============================================================================
// Native GPU 8-Layer Autoregressive Mirage Scene-Graph Decoder Kernels (SYCL)
// ============================================================================

// D1. Vectorized 64-bit (4xFP16) Coalesced SG32 Row-Wise GEMV: y[N] = W[N, K]_f16 @ x[K]_f32
inline void k_mirage_dec_gemv_f16(
    sycl::queue& q, const __half* w_nk, const float* x, float* y, int N, int K)
{
    // 4 rows per 128-thread workgroup (1 SG32 per output row), K is multiple of 128 (512)
    dim3 grid(uint32_t((N + 3) / 4), 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        int sg_id = tid >> 5;
        int lane = tid & 31;
        int row = int(blockIdx.x) * 4 + sg_id;
        if (row >= N) return;
        const sycl::half4* wr4 = reinterpret_cast<const sycl::half4*>(w_nk + size_t(row) * K);
        const sycl::float4* x4 = reinterpret_cast<const sycl::float4*>(x);
        int K4 = K >> 2;
        float acc = 0.0f;
        for (int k = lane; k < K4; k += 32) {
            sycl::half4 wv = wr4[k];
            sycl::float4 xv = x4[k];
            acc += float(wv.x()) * xv.x() + float(wv.y()) * xv.y()
                 + float(wv.z()) * xv.z() + float(wv.w()) * xv.w();
        }
        auto sg = _it.get_sub_group();
        for (int m = 16; m > 0; m >>= 1) acc += sg_shfl_xor(sg, acc, m);
        if (lane == 0) y[row] = acc;
    });
}

// D2. Build 256 coarse visual memory cells: mem[p, c] = level_acc[p, c] + pe[p, c]
inline void k_mirage_dec_build_cells(
    sycl::queue& q, const __half* level_acc, const float* pe_table, __half* mem_out)
{
    dim3 grid(512, 1, 1); // 256*512 / 256 = 512
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
        if (i >= 256 * 512) return;
        mem_out[i] = sycl_store_f16(__half2float(level_acc[i]) + pe_table[i]);
    });
}

// D3. Prepare K proposal slot raw features: feat192[K, 192] & ebar[K, 512] (FP16)
struct MirageSlotDesc {
    int cy, cx, slot_tid;
    float x0, y0, x1, y1;
};

inline void k_mirage_dec_prep_slots(
    sycl::queue& q, const __half* det_norm, const __half* level_acc,
    const float* v16, const MirageSlotDesc* descs, int K,
    __half* out_feat192, __half* out_ebar512)
{
    if (K <= 0) return;
    dim3 grid(uint32_t(K), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int k = int(blockIdx.x);
        int tid = int(threadIdx.x);
        MirageSlotDesc d = descs[k];

        // 1) feat192: [0..127] = det_norm[cy, cx], [128..191] = corner_encoding(x0,y0,x1,y1)
        if (tid < 128) {
            out_feat192[size_t(k) * 192 + tid] = det_norm[(size_t(d.cy) * 64 + d.cx) * 128 + tid];
        } else if (tid < 192) {
            int r = tid - 128; // 4 coords * 16 (8 sin, 8 cos)
            int ci = r / 16;
            int rem = r % 16;
            bool is_cos = (rem >= 8);
            int fi = rem & 7;
            float coord = (ci == 0) ? d.x0 : ((ci == 1) ? d.y0 : ((ci == 2) ? d.x1 : d.y1));
            float freq = float(1 << fi) * 3.14159265358979323846f;
            float ang = coord * freq;
            out_feat192[size_t(k) * 192 + tid] = sycl_store_f16(is_cos ? sycl_cosf(ang) : sycl_sinf(ang));
        }

        // 2) ebar512: mean of valid 16x16 level_acc cells inside [x0,y0,x1,y1]
        int gx0 = sycl::clamp(int(sycl::floor(d.x0 * 16.0f)), 0, 15);
        int gy0 = sycl::clamp(int(sycl::floor(d.y0 * 16.0f)), 0, 15);
        int gx1 = sycl::clamp(int(sycl::floor(d.x1 * 16.0f)), gx0, 15);
        int gy1 = sycl::clamp(int(sycl::floor(d.y1 * 16.0f)), gy0, 15);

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
                int cy16 = sycl::clamp(d.cy / 4, 0, 15);
                int cx16 = sycl::clamp(d.cx / 4, 0, 15);
                sum = __half2float(level_acc[size_t(cy16 * 16 + cx16) * 512 + c]);
                cnt = 1;
            }
            out_ebar512[size_t(k) * 512 + c] = sycl_store_f16(sum / float(cnt));
        }
    });
}

// D4. Finalize K slots: mem[256+k] = ZCRMSNorm(proj_a + pool_b, slot_norm) + sqrt(512) * emb[slot_tid]
inline void k_mirage_dec_finalize_slots(
    sycl::queue& q, const __half* proj_a, const __half* pool_b, const float* slot_norm,
    const __half* emb_table, const MirageSlotDesc* descs, int K, __half* mem_slots_out)
{
    if (K <= 0) return;
    dim3 grid(uint32_t(K), 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int k = int(blockIdx.x);
        int tid = int(threadIdx.x);
        int slot_tid = descs[k].slot_tid;
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();

        float vals[4];
        float sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int c = tid + i * 128;
            float v = __half2float(proj_a[size_t(k) * 512 + c]) + __half2float(pool_b[size_t(k) * 512 + c]);
            vals[i] = v;
            sq += v * v;
        }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = sycl_rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
        const float sqrt512 = 22.627416997969522f;
        for (int i = 0; i < 4; ++i) {
            int c = tid + i * 128;
            float normed = vals[i] * inv_rms * (1.0f + slot_norm[c]);
            float e = __half2float(emb_table[size_t(slot_tid) * 512 + c]) * sqrt512;
            mem_slots_out[size_t(k) * 512 + c] = sycl_store_f16(normed + e);
        }
    });
}

// D5. In-place Cross-Attn K ZCRMSNorm ([M, 8, 48] FP16)
inline void k_mirage_dec_ca_knorm(
    sycl::queue& q, __half* ck_buf, const float* k_norm, int M)
{
    dim3 grid(uint32_t(M), 8, 1);
    dim3 block(64, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int m = int(blockIdx.x);
        int h = int(blockIdx.y);
        int tid = int(threadIdx.x);
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(_it.get_group());
        auto sg = _it.get_sub_group();
        size_t base = (size_t(m) * 8 + h) * 48;
        float v = (tid < 48) ? __half2float(ck_buf[base + tid]) : 0.0f;
        float sq = v * v;
        for (int mask = 16; mask > 0; mask >>= 1) sq += sg_shfl_xor(sg, sq, mask);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = sycl_rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
        if (tid < 48) {
            ck_buf[base + tid] = sycl_store_f16(v * inv_rms * (1.0f + k_norm[tid]));
        }
    });
}

struct MirageDecStepArgs {
    int tok0;
    int tok1;
    int tok2;
    int pos;
    int M;
    int n_obj;
    int n_txt;
    int pad;
};

// D6. Init 4-lane stream from tok0 + gather 2x512 engram rows (FNV-1a orders 2,3 x 2 heads)
inline void k_mirage_dec_init_stream_engram(
    sycl::queue& q, const __half* emb_table, const __half* engram_tbl0, const __half* engram_tbl1,
    const MirageDecStepArgs* d_args,
    float* stream_4x512, float* engram_e0, float* engram_e1)
{
    dim3 grid(1, 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
        // Compute 4 engram table indices
        const uint32_t SEED = 0x9E3779B9u;
        const uint32_t PRIME = 0x01000193u;
        uint32_t u0 = uint32_t(tok0), u1 = uint32_t(tok1), u2 = uint32_t(tok2);
        for (int c = tid; c < 512; c += 256) {
            int ti = c / 128; // 0,1 => order 2; 2,3 => order 3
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
    });
}

// D7. mHC Pre: nx[2048] = rms_unit(stream), u = sum_n hpre[n] * stream[n], x = u
inline void k_mirage_dec_mhc_pre(
    sycl::queue& q, const float* stream_4x512,
    const float* phi_pre_4x2048, const float* b_pre_4, float a_pre, int layer_idx,
    float* nx_2048, float* u_512, float* x_512)
{
    dim3 grid(1, 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
        auto& s_hpre = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();

        float sq = 0.0f;
        for (int i = tid; i < 2048; i += 256) {
            float v = stream_4x512[i];
            sq += v * v;
        }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float tot = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
        float inv_rms = sycl_rsqrtf(tot / 2048.0f + 1e-6f);
        for (int i = tid; i < 2048; i += 256) nx_2048[i] = stream_4x512[i] * inv_rms;
        __syncthreads();

        for (int n = 0; n < 4; ++n) {
            float dot = 0.0f;
            const float* pr = phi_pre_4x2048 + size_t(n) * 2048;
            for (int i = tid; i < 2048; i += 256) dot += nx_2048[i] * pr[i];
            for (int m = 16; m > 0; m >>= 1) dot += sg_shfl_xor(sg, dot, m);
            if ((tid & 31) == 0) sm[tid >> 5] = dot;
            __syncthreads();
            if (tid == 0) {
                float dsum = sm[0] + sm[1] + sm[2] + sm[3] + sm[4] + sm[5] + sm[6] + sm[7];
                float off = (n == (layer_idx & 3)) ? 4.0f : -4.0f;
                float z = a_pre * dsum + b_pre_4[n] + off;
                s_hpre[n] = 1.0f / (1.0f + sycl_expf(-z));
            }
            __syncthreads();
        }

        float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
        for (int c = tid; c < 512; c += 256) {
            float uv = h0 * stream_4x512[0 * 512 + c] + h1 * stream_4x512[1 * 512 + c]
                     + h2 * stream_4x512[2 * 512 + c] + h3 * stream_4x512[3 * 512 + c];
            u_512[c] = uv;
            x_512[c] = uv;
        }
    });
}

// D8. Engram apply (at layers 3 and 7): write ev0_cur into ev0_ring[pos%10] + stride-3 tap conv + gated add
inline void k_mirage_dec_engram_apply(
    sycl::queue& q, float* x_512, const float* ek_512, const float* ev0_cur_512,
    float* ev0_ring_10x512, const float* taps_4x512, const MirageDecStepArgs* d_args)
{
    dim3 grid(1, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        int pos = d_args->pos;
        int cur_slot = pos % 10;
        for (int c = tid; c < 512; c += 128) ev0_ring_10x512[cur_slot * 512 + c] = ev0_cur_512[c];
        __syncthreads();

        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[12]>(_it.get_group());
        auto sg = _it.get_sub_group();

        float sx = 0.0f, sk = 0.0f, dot = 0.0f;
        for (int c = tid; c < 512; c += 128) {
            float xv = x_512[c], kv = ek_512[c];
            sx += xv * xv; sk += kv * kv; dot += xv * kv;
        }
        for (int m = 16; m > 0; m >>= 1) {
            sx += sg_shfl_xor(sg, sx, m);
            sk += sg_shfl_xor(sg, sk, m);
            dot += sg_shfl_xor(sg, dot, m);
        }
        if ((tid & 31) == 0) {
            int w = tid >> 5;
            sm[w] = sx; sm[4 + w] = sk; sm[8 + w] = dot;
        }
        __syncthreads();
        float inv_x = sycl_rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
        float inv_k = sycl_rsqrtf((sm[4] + sm[5] + sm[6] + sm[7]) / 512.0f + 1e-6f);
        float dsum  = sm[8] + sm[9] + sm[10] + sm[11];
        float z = (dsum * inv_x * inv_k) / 22.627416997969522f;
        float alpha = 1.0f / (1.0f + sycl_expf(-z));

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
    });
}

// D9. Single-vector FP32 ZCRMSNorm (dim=512)
inline void k_mirage_dec_zc_rmsnorm_f32(
    sycl::queue& q, const float* x, const float* scale, float* y)
{
    dim3 grid(1, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float sq = 0.0f;
        for (int c = tid; c < 512; c += 128) { float v = x[c]; sq += v * v; }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
        for (int c = tid; c < 512; c += 128) y[c] = x[c] * inv * (1.0f + scale[c]);
    });
}

// D10. Self-Attention 3-tap causal conv + QK-norm + RoPE(100000) + KV cache append
inline void k_mirage_dec_sa_taps_rope_cache(
    sycl::queue& q, const float* qkvg_1120, float* qkv_ring_3x608,
    const float* q_taps_3x384, const float* k_taps_3x96, const float* v_taps_3x128,
    const float* q_norm_48, const float* k_norm_48,
    float* q_rot_384, __half* k_cache_T_96, __half* v_cache_T_128, const MirageDecStepArgs* d_args)
{
    // 10 blocks of 64 threads: blocks 0..7 = 8 Q heads (48d), blocks 8..9 = 2 KV heads (K 48d + V 64d)
    dim3 grid(10, 1, 1);
    dim3 block(64, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int blk = int(blockIdx.x);
        int tid = int(threadIdx.x);
        int pos = d_args->pos;
        int cur = pos % 3;
        int prev1 = (pos + 2) % 3;
        int prev2 = (pos + 1) % 3;
        auto& s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(_it.get_group());
        auto& sm  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(_it.get_group());
        auto sg = _it.get_sub_group();

        if (blk < 8) {
            // Q head blk (48 dims)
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
            for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
            if ((tid & 31) == 0) sm[tid >> 5] = sq;
            __syncthreads();
            float inv = sycl_rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
            if (tid < 48) s_v[tid] = val * inv * (1.0f + q_norm_48[tid]);
            __syncthreads();
            if (tid < 24) {
                float freq = sycl_powf(100000.0f, -float(2 * tid) / 48.0f);
                float ang = float(pos) * freq;
                float cs = sycl_cosf(ang), sn = sycl_sinf(ang);
                float x0 = s_v[tid], x1 = s_v[tid + 24];
                q_rot_384[blk * 48 + tid]      = x0 * cs - x1 * sn;
                q_rot_384[blk * 48 + tid + 24] = x1 * cs + x0 * sn;
            }
        } else {
            // KV head (blk - 8)
            int kvh = blk - 8;
            // K (48 dims)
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
            for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
            if ((tid & 31) == 0) sm[tid >> 5] = sq;
            __syncthreads();
            float inv = sycl_rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
            if (tid < 48) s_v[tid] = kval * inv * (1.0f + k_norm_48[tid]);
            __syncthreads();
            if (tid < 24) {
                float freq = sycl_powf(100000.0f, -float(2 * tid) / 48.0f);
                float ang = float(pos) * freq;
                float cs = sycl_cosf(ang), sn = sycl_sinf(ang);
                float x0 = s_v[tid], x1 = s_v[tid + 24];
                size_t kbase = size_t(pos) * 96 + kvh * 48;
                k_cache_T_96[kbase + tid]      = sycl_store_f16(x0 * cs - x1 * sn);
                k_cache_T_96[kbase + tid + 24] = sycl_store_f16(x1 * cs + x0 * sn);
            }
            // V (64 dims)
            int vc = kvh * 64 + tid;
            float cur_v = qkvg_1120[480 + vc];
            qkv_ring_3x608[cur * 608 + 480 + vc] = cur_v;
            float vval = v_taps_3x128[0 * 128 + vc] * cur_v;
            if (pos >= 1) vval += v_taps_3x128[1 * 128 + vc] * qkv_ring_3x608[prev1 * 608 + 480 + vc];
            if (pos >= 2) vval += v_taps_3x128[2 * 128 + vc] * qkv_ring_3x608[prev2 * 608 + 480 + vc];
            v_cache_T_128[size_t(pos) * 128 + vc] = sycl_store_f16(vval);
        }
    });
}

// D11. Self-Attention GQA (8Q / 2KV, qk=48, v=64) over t=0..pos + sigmoid gate
inline void k_mirage_dec_sa_gqa(
    sycl::queue& q, const float* q_rot_384, const __half* k_cache_T_96, const __half* v_cache_T_128,
    const float* gate_512, float* out_512, const MirageDecStepArgs* d_args)
{
    dim3 grid(8, 1, 1);
    dim3 block(64, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int h = int(blockIdx.x);
        int kvh = h >> 2;
        int tid = int(threadIdx.x);
        int seq_len = d_args->pos + 1;
        auto& s_q = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[48]>(_it.get_group());
        auto& s_sc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(_it.get_group());
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(_it.get_group());
        auto sg = _it.get_sub_group();

        if (tid < 48) s_q[tid] = q_rot_384[h * 48 + tid];
        __syncthreads();

        const float scale = 0.14433756729740643f; // 1/sqrt(48)
        float lmax = -3.402823e38f;
        for (int t = tid; t < seq_len; t += 64) {
            const __half* kt = k_cache_T_96 + size_t(t) * 96 + kvh * 48;
            float dot = 0.0f;
            for (int d = 0; d < 48; ++d) dot += s_q[d] * __half2float(kt[d]);
            float sc = dot * scale;
            s_sc[t] = sc;
            lmax = sycl_fmaxf(lmax, sc);
        }
        for (int m = 16; m > 0; m >>= 1) lmax = sycl_fmaxf(lmax, sg_shfl_xor(sg, lmax, m));
        if ((tid & 31) == 0) sm[tid >> 5] = lmax;
        __syncthreads();
        float gmax = sycl_fmaxf(sm[0], sm[1]);

        float lsum = 0.0f;
        for (int t = tid; t < seq_len; t += 64) {
            float e = sycl_expf(s_sc[t] - gmax);
            s_sc[t] = e;
            lsum += e;
        }
        for (int m = 16; m > 0; m >>= 1) lsum += sg_shfl_xor(sg, lsum, m);
        if ((tid & 31) == 0) sm[tid >> 5] = lsum;
        __syncthreads();
        float inv_sum = 1.0f / sycl_fmaxf(sm[0] + sm[1], 1e-12f);

        float acc = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            acc += (s_sc[t] * inv_sum) * __half2float(v_cache_T_128[size_t(t) * 128 + kvh * 64 + tid]);
        }
        int out_c = h * 64 + tid;
        float g = 1.0f / (1.0f + sycl_expf(-gate_512[out_c]));
        out_512[out_c] = acc * g;
    });
}

// D12. Cross-Attention (8 heads, qk=48, v=64) over M <= 352 visual memory tokens + q_norm + gate
inline void k_mirage_dec_ca_attn(
    sycl::queue& q, const float* cqg_896, const float* q_norm_48,
    const __half* ck_M_384, const __half* cv_M_512, float* out_512, const MirageDecStepArgs* d_args)
{
    dim3 grid(8, 1, 1);
    dim3 block(64, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int h = int(blockIdx.x);
        int tid = int(threadIdx.x);
        int M = d_args->M;
        auto& s_q  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[48]>(_it.get_group());
        auto& s_sc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[384]>(_it.get_group());
        auto& sm   = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(_it.get_group());
        auto sg = _it.get_sub_group();

        float qv = (tid < 48) ? cqg_896[h * 48 + tid] : 0.0f;
        float sq = qv * qv;
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv_q = sycl_rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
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
            lmax = sycl_fmaxf(lmax, sc);
        }
        for (int m = 16; m > 0; m >>= 1) lmax = sycl_fmaxf(lmax, sg_shfl_xor(sg, lmax, m));
        if ((tid & 31) == 0) sm[tid >> 5] = lmax;
        __syncthreads();
        float gmax = sycl_fmaxf(sm[0], sm[1]);

        float lsum = 0.0f;
        for (int mi = tid; mi < M; mi += 64) {
            float e = sycl_expf(s_sc[mi] - gmax);
            s_sc[mi] = e;
            lsum += e;
        }
        for (int m = 16; m > 0; m >>= 1) lsum += sg_shfl_xor(sg, lsum, m);
        if ((tid & 31) == 0) sm[tid >> 5] = lsum;
        __syncthreads();
        float inv_sum = 1.0f / sycl_fmaxf(sm[0] + sm[1], 1e-12f);

        float acc = 0.0f;
        for (int mi = 0; mi < M; ++mi) {
            acc += (s_sc[mi] * inv_sum) * __half2float(cv_M_512[size_t(mi) * 512 + h * 64 + tid]);
        }
        int out_c = h * 64 + tid;
        float g = 1.0f / (1.0f + sycl_expf(-cqg_896[384 + out_c]));
        out_512[out_c] = acc * g;
    });
}

// D13. Post-Attn/Cross ZCRMSNorm + Sigmoid-Gated Residual Add into x[512]
inline void k_mirage_dec_post_norm_gated_add(
    sycl::queue& q, float* x_512, const float* delta_512, const float* post_norm_512, float gate_sig)
{
    dim3 grid(1, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float sq = 0.0f;
        for (int c = tid; c < 512; c += 128) { float v = delta_512[c]; sq += v * v; }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
        for (int c = tid; c < 512; c += 128) {
            float n = delta_512[c] * inv * (1.0f + post_norm_512[c]);
            x_512[c] += gate_sig * n;
        }
    });
}

// D14. Entire Fused Hadamard MLP (pre_norm + rank-8 cond + 3x Kronecker 16x32 + P1/P2 + silu + residual) in 1 WG!
inline void k_mirage_dec_hadamard_mlp(
    sycl::queue& q, float* x_512, const float* pre_norm_512,
    const float* cond_v_512x8, const float* cond_u_8x512,
    const float* d1, const float* d2, const float* b2, const float* d3, const float* d4,
    const float* w1a, const float* w1b, const float* w2a, const float* w2b, const float* w3a, const float* w3b,
    const uint16_t* p1_512, const uint16_t* p2_512)
{
    dim3 grid(1, 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        auto& s_a = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto& s_b = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto& s_h = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto& s_sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
        auto& s_c8 = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
        auto sg = _it.get_sub_group();

        int c0 = tid, c1 = tid + 256;
        float x0 = x_512[c0], x1 = x_512[c1];
        float sq = x0 * x0 + x1 * x1;
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) s_sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((s_sm[0]+s_sm[1]+s_sm[2]+s_sm[3]+s_sm[4]+s_sm[5]+s_sm[6]+s_sm[7]) / 512.0f + 1e-6f);
        float h0 = x0 * inv * (1.0f + pre_norm_512[c0]);
        float h1 = x1 * inv * (1.0f + pre_norm_512[c1]);
        s_h[c0] = h0; s_h[c1] = h1;
        __syncthreads();

        // Rank-8 cond logits = h @ cond_v [512, 8]
        for (int r = 0; r < 8; ++r) {
            float dot = h0 * cond_v_512x8[c0 * 8 + r] + h1 * cond_v_512x8[c1 * 8 + r];
            for (int m = 16; m > 0; m >>= 1) dot += sg_shfl_xor(sg, dot, m);
            if ((tid & 31) == 0) s_sm[tid >> 5] = dot;
            __syncthreads();
            if (tid == 0) s_c8[r] = s_sm[0]+s_sm[1]+s_sm[2]+s_sm[3]+s_sm[4]+s_sm[5]+s_sm[6]+s_sm[7];
            __syncthreads();
        }
        if (tid == 0) {
            float mx = s_c8[0];
            for (int r = 1; r < 8; ++r) mx = sycl_fmaxf(mx, s_c8[r]);
            float sm8 = 0.0f;
            for (int r = 0; r < 8; ++r) { s_c8[r] = sycl_expf(s_c8[r] - mx); sm8 += s_c8[r]; }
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
            // s_a [16, 32] -> s_b[i, l] = sum_j s_a[i, j] * wb[j, l] -> s_a[k, l] = sum_i wa[i, k] * s_b[i, l]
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

        // Stage 1 + P1
        s_a[c0] = d1[c0] * h0;
        s_a[c1] = d1[c1] * h1;
        __syncthreads();
        kron_stage(w1a, w1b);
        float z1_0 = s_a[p1_512[c0]];
        float z1_1 = s_a[p1_512[c1]];
        __syncthreads();

        // Stage 2 + SiLU + P2
        float u0 = d2[c0] * cond0 * z1_0 + b2[c0];
        float u1 = d2[c1] * cond1 * z1_1 + b2[c1];
        s_a[c0] = u0 / (1.0f + sycl_expf(-u0));
        s_a[c1] = u1 / (1.0f + sycl_expf(-u1));
        __syncthreads();
        kron_stage(w2a, w2b);
        float z2_0 = s_a[p2_512[c0]];
        float z2_1 = s_a[p2_512[c1]];
        __syncthreads();

        // Stage 3 + residual
        s_a[c0] = d3[c0] * z2_0;
        s_a[c1] = d3[c1] * z2_1;
        __syncthreads();
        kron_stage(w3a, w3b);
        x_512[c0] = x0 + d4[c0] * s_a[c0];
        x_512[c1] = x1 + d4[c1] * s_a[c1];
    });
}

// D15. mHC Post + 20-iter Log-Space Sinkhorn + 4-Lane Stream Update in 1 WG (parallelized across 8 SG32s!)
inline void k_mirage_dec_mhc_post(
    sycl::queue& q, float* stream_4x512, const float* nx_2048, const float* u_512, const float* x_512,
    const float* phi_post_4x2048, const float* b_post_4, float a_post,
    const float* phi_res_16x2048, const float* b_res_16, float a_res, int layer_idx)
{
    dim3 grid(1, 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        int sg_id = tid >> 5;   // 0..7
        int lane  = tid & 31;   // 0..31
        auto& s_hpost = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto& s_hres  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());
        auto sg = _it.get_sub_group();

        // 8 subgroups compute all 20 dot products (4 post + 16 res) in just 3 parallel passes (ZERO inter-SG barriers!)
        const sycl::float4* nx4 = reinterpret_cast<const sycl::float4*>(nx_2048);
        for (int row = sg_id; row < 20; row += 8) {
            const sycl::float4* pr4 = (row < 4)
                ? reinterpret_cast<const sycl::float4*>(phi_post_4x2048 + size_t(row) * 2048)
                : reinterpret_cast<const sycl::float4*>(phi_res_16x2048 + size_t(row - 4) * 2048);
            float dot = 0.0f;
            for (int i = lane; i < 512; i += 32) {
                sycl::float4 a = nx4[i], b = pr4[i];
                dot += a.x()*b.x() + a.y()*b.y() + a.z()*b.z() + a.w()*b.w();
            }
            for (int m = 16; m > 0; m >>= 1) dot += sg_shfl_xor(sg, dot, m);
            if (lane == 0) {
                if (row < 4) {
                    float off = (row == (layer_idx & 3)) ? 0.0f : -4.0f;
                    s_hpost[row] = 2.0f / (1.0f + sycl_expf(-(a_post * dot + b_post_4[row] + off)));
                } else {
                    int k = row - 4;
                    s_hres[k] = a_res * dot + b_res_16[k];
                }
            }
        }
        __syncthreads();

        // 20 iterations of exact log-space Sinkhorn on 4x4 matrix
        if (tid == 0) {
            float lk[16];
            for (int k = 0; k < 16; ++k) lk[k] = s_hres[k];
            for (int it = 0; it < 20; ++it) {
                for (int r = 0; r < 4; ++r) {
                    float mx = sycl_fmaxf(sycl_fmaxf(lk[r*4+0], lk[r*4+1]), sycl_fmaxf(lk[r*4+2], lk[r*4+3]));
                    float lse = mx + sycl_logf(sycl_expf(lk[r*4+0]-mx) + sycl_expf(lk[r*4+1]-mx)
                                             + sycl_expf(lk[r*4+2]-mx) + sycl_expf(lk[r*4+3]-mx));
                    for (int c = 0; c < 4; ++c) lk[r*4+c] -= lse;
                }
                for (int c = 0; c < 4; ++c) {
                    float mx = sycl_fmaxf(sycl_fmaxf(lk[0*4+c], lk[1*4+c]), sycl_fmaxf(lk[2*4+c], lk[3*4+c]));
                    float lse = mx + sycl_logf(sycl_expf(lk[0*4+c]-mx) + sycl_expf(lk[1*4+c]-mx)
                                             + sycl_expf(lk[2*4+c]-mx) + sycl_expf(lk[3*4+c]-mx));
                    for (int r = 0; r < 4; ++r) lk[r*4+c] -= lse;
                }
            }
            for (int k = 0; k < 16; ++k) s_hres[k] = sycl_expf(lk[k]);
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
    });
}

// D16. Final Lane Mean + ZCRMSNorm -> h[512]
inline void k_mirage_dec_final_norm(
    sycl::queue& q, const float* stream_4x512, const float* final_norm_512, float* out_512)
{
    dim3 grid(1, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float vals[4];
        float sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int c = tid + i * 128;
            float m = 0.25f * (stream_4x512[0*512+c] + stream_4x512[1*512+c]
                             + stream_4x512[2*512+c] + stream_4x512[3*512+c]);
            vals[i] = m;
            sq += m * m;
        }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / 512.0f + 1e-6f);
        for (int i = 0; i < 4; ++i) {
            int c = tid + i * 128;
            out_512[c] = vals[i] * inv * (1.0f + final_norm_512[c]);
        }
    });
}

// D17. Vectorized 64-bit LM Head ([8299, 512] FP16) + Slot Mask + 2-Stage GPU Argmax
inline void k_mirage_dec_lm_head_argmax(
    sycl::queue& q, const __half* emb_8299x512, const float* h_512,
    const MirageDecStepArgs* d_args,
    float* blk_vals_260, int* blk_idxs_260, int* out_next_tok)
{
    // Pass 1: 260 workgroups x 128 threads (each SG32 evaluates 8 vocab rows => 32 rows/WG => 8320 >= 8299)
    dim3 grid1(260, 1, 1);
    dim3 block1(128, 1, 1);
    sycl_launch_sg32(q, grid1, block1, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int blk = int(blockIdx.x);
        int tid = int(threadIdx.x);
        int sg_id = tid >> 5;
        int lane = tid & 31;
        int num_obj_slots = d_args->n_obj;
        int num_txt_slots = d_args->n_txt;
        auto& s_h = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::float4[128]>(_it.get_group());
        auto& s_bv = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto& s_bi = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[4]>(_it.get_group());
        auto sg = _it.get_sub_group();

        const sycl::float4* h4 = reinterpret_cast<const sycl::float4*>(h_512);
        s_h[tid] = h4[tid];
        __syncthreads();

        float best_v = -3.402823e38f;
        int best_i = 0;
        int base_row = blk * 32 + sg_id * 8;
        for (int r = 0; r < 8; ++r) {
            int row = base_row + r;
            if (row >= MIRAGE_FULL_VOCAB) break;
            bool ok = (row < MIRAGE_OBJ_SLOT_BASE)
                   || (row >= MIRAGE_OBJ_SLOT_BASE && row < MIRAGE_OBJ_SLOT_BASE + num_obj_slots)
                   || (row >= MIRAGE_TXT_SLOT_BASE && row < MIRAGE_TXT_SLOT_BASE + num_txt_slots);
            if (!ok) continue;
            const sycl::half4* wr4 = reinterpret_cast<const sycl::half4*>(emb_8299x512 + size_t(row) * 512);
            float acc = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = lane + c * 32;
                sycl::half4 wv = wr4[idx];
                sycl::float4 xv = s_h[idx];
                acc += float(wv.x()) * xv.x() + float(wv.y()) * xv.y()
                     + float(wv.z()) * xv.z() + float(wv.w()) * xv.w();
            }
            for (int m = 16; m > 0; m >>= 1) acc += sg_shfl_xor(sg, acc, m);
            if (lane == 0 && acc > best_v) { best_v = acc; best_i = row; }
        }
        if (lane == 0) { s_bv[sg_id] = best_v; s_bi[sg_id] = best_i; }
        __syncthreads();
        if (tid == 0) {
            float bv = s_bv[0]; int bi = s_bi[0];
            for (int w = 1; w < 4; ++w) if (s_bv[w] > bv) { bv = s_bv[w]; bi = s_bi[w]; }
            blk_vals_260[blk] = bv;
            blk_idxs_260[blk] = bi;
        }
    });

    // Pass 2: Reduce 260 candidates -> 1 int32 in 1 SG32
    dim3 grid2(1, 1, 1);
    dim3 block2(32, 1, 1);
    sycl_launch_sg32(q, grid2, block2, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int lane = int(threadIdx.x);
        float bv = -3.402823e38f;
        int bi = 0;
        for (int i = lane; i < 260; i += 32) {
            float v = blk_vals_260[i];
            if (v > bv) { bv = v; bi = blk_idxs_260[i]; }
        }
        auto sg = _it.get_sub_group();
        for (int m = 16; m > 0; m >>= 1) {
            float ov = sg_shfl_xor(sg, bv, m);
            int oi = sg_shfl_xor(sg, bi, m);
            if (ov > bv) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_next_tok[0] = bi;
    });
}

// ============================================================================
// GPU Batched CTC OCR Kernels (`reader/*`, pure FP32 — activations exceed 1e5/1e8!)
// ============================================================================
inline void k_mirage_ocr_rgb_3x3_norm_silu_f32(
    sycl::queue& q, const float* inp, const float* w, const float* scale, float* outp,
    int batch, int in_h, int in_w, int out_h, int out_w, int out_c, float eps)
{
    dim3 grid(1, uint32_t(out_w), uint32_t(batch * out_h));
    dim3 block(32, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int oc = int(threadIdx.x);
        int ox = int(blockIdx.y);
        int by = int(blockIdx.z);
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
        auto sg = _it.get_sub_group();
        float sq = acc * acc;
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        float inv_rms = sycl_rsqrtf(sq / float(out_c) + eps);
        float v = acc * inv_rms * (1.0f + scale[oc]);
        v = (v >= -80.0f) ? (v / (1.0f + sycl_expf(-v))) : 0.0f;
        outp[((size_t(b) * out_h + oy) * out_w + ox) * out_c + oc] = v;
    });
}

inline void k_mirage_ocr_dw_3x3_f32(
    sycl::queue& q, const float* inp, const float* w, float* outp,
    int batch, int in_h, int in_w, int out_h, int out_w, int channels,
    int stride_h, int stride_w)
{
    dim3 grid(uint32_t((channels + 31) / 32), uint32_t(out_w), uint32_t(batch * out_h));
    dim3 block(32, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int c = int(blockIdx.x * blockDim.x + threadIdx.x);
        int ox = int(blockIdx.y);
        int by = int(blockIdx.z);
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
    });
}

inline void k_mirage_ocr_zc_rmsnorm_f32(
    sycl::queue& q, const float* x, const float* s, float* y,
    int num_rows, int dim, float eps, bool apply_silu)
{
    uint32_t gx = uint32_t(std::min(num_rows, 32768));
    uint32_t gy = uint32_t((num_rows + 32767) / 32768);
    dim3 grid(gx, gy, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int row = int(blockIdx.y * gridDim.x + blockIdx.x);
        if (row >= num_rows) return;
        int tid = int(threadIdx.x);
        size_t base = size_t(row) * dim;
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        float sq = 0.0f;
        for (int c = tid; c < dim; c += 128) {
            float v = x[base + c];
            sq += v * v;
        }
        auto sg = _it.get_sub_group();
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv_rms = sycl_rsqrtf((sm[0] + sm[1] + sm[2] + sm[3]) / float(dim) + eps);
        for (int c = tid; c < dim; c += 128) {
            float v = x[base + c] * inv_rms * (1.0f + s[c]);
            if (apply_silu) v = (v >= -80.0f) ? (v / (1.0f + sycl_expf(-v))) : 0.0f;
            y[base + c] = v;
        }
    });
}

inline void k_mirage_ocr_pool_h3(
    sycl::queue& q, const float* inp_n_3_80_384, float* out_n_80_384, int N)
{
    size_t total = size_t(N) * 80 * 384;
    dim3 grid(uint32_t((total + 255) / 256), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
        if (idx >= total) return;
        int c = int(idx % 384);
        size_t nt = idx / 384;
        int n = int(nt / 80);
        int t = int(nt % 80);
        size_t base = size_t(n) * 3 * 80 * 384;
        float a = inp_n_3_80_384[base + (size_t(0) * 80 + t) * 384 + c];
        float b = inp_n_3_80_384[base + (size_t(1) * 80 + t) * 384 + c];
        float d = inp_n_3_80_384[base + (size_t(2) * 80 + t) * 384 + c];
        out_n_80_384[idx] = (a + b + d) * (1.0f / 3.0f);
    });
}

inline void k_mirage_ocr_dw1d_5(
    sycl::queue& q, const float* inp_n_80_384, const float* w_5x384, float* out_n_80_384, int N)
{
    size_t total = size_t(N) * 80 * 384;
    dim3 grid(uint32_t((total + 255) / 256), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
        if (idx >= total) return;
        int c = int(idx % 384);
        size_t nt = idx / 384;
        int n = int(nt / 80);
        int t = int(nt % 80);
        size_t base = size_t(n) * 80 * 384;
        float acc = 0.0f;
        for (int dt = -2; dt <= 2; ++dt) {
            int tt = t + dt;
            if (tt >= 0 && tt < 80) {
                acc += inp_n_80_384[base + size_t(tt) * 384 + c] * w_5x384[(dt + 2) * 384 + c];
            }
        }
        out_n_80_384[idx] = acc;
    });
}

inline void k_mirage_ocr_swiglu(
    sycl::queue& q, const float* up_n_80_768, float* out_n_80_384, int N)
{
    size_t total = size_t(N) * 80 * 384;
    dim3 grid(uint32_t((total + 255) / 256), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        size_t idx = size_t(blockIdx.x) * 256 + threadIdx.x;
        if (idx >= total) return;
        int c = int(idx % 384);
        size_t row = idx / 384;
        float u0 = up_n_80_768[row * 768 + c];
        float u1 = up_n_80_768[row * 768 + 384 + c];
        float g = (u1 >= -80.0f) ? (u1 / (1.0f + sycl_expf(-u1))) : 0.0f;
        out_n_80_384[idx] = u0 * g;
    });
}

inline void k_mirage_ocr_add(
    sycl::queue& q, float* dst, const float* src, size_t n)
{
    dim3 grid(uint32_t((n + 255) / 256), 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        size_t i = size_t(blockIdx.x) * 256 + threadIdx.x;
        if (i < n) dst[i] += src[i];
    });
}

inline void k_mirage_ocr_ctc_argmax(
    sycl::queue& q, const float* logits_n80_307, const float* bias_307, int* out_ids_n80, int total_frames)
{
    dim3 grid(uint32_t(total_frames), 1, 1);
    dim3 block(32, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int f = int(blockIdx.x);
        int lane = int(threadIdx.x);
        const float* row = logits_n80_307 + size_t(f) * 307;
        float bv = -3.402823e38f;
        int bi = 0;
        for (int c = lane; c < 307; c += 32) {
            float v = row[c] + bias_307[c];
            if (v > bv) { bv = v; bi = c; }
        }
        auto sg = _it.get_sub_group();
        for (int m = 16; m > 0; m >>= 1) {
            float ov = sg_shfl_xor(sg, bv, m);
            int oi = sg_shfl_xor(sg, bi, m);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) out_ids_n80[f] = bi;
    });
}

// ============================================================================
// Native GPU 2-Token Speculative Verify + 1-Layer MTP Draft Kernels
// ============================================================================
struct MirageDec2TokArgs {
    int tok_a;
    int tok_b;
    int tok_m1;
    int tok_m2;
    int pos;
    int M;
    int n_obj;
    int n_txt;
};

struct MirageMtpStepArgs {
    int h_slot; // 0 or 1 in d_h_src
    int tok;
    int pos;
    int M;
    int n_obj;
    int n_txt;
    int pad0;
    int pad1;
};

// M1. Weight-Reuse 2-Token Vectorized FP16 GEMV: y[0,M] = W @ x[0,K], y[1,M] = W @ x[1,K] (reads W ONCE!)
inline void k_mirage_dec_gemv2_f16(
    sycl::queue& q, const __half* w_mk, const float* x_2k, float* y_2m, int M, int K)
{
    dim3 grid(uint32_t((M + 3) / 4), 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        int sg_id = tid >> 5;
        int lane = tid & 31;
        int row = int(blockIdx.x) * 4 + sg_id;
        if (row >= M) return;
        const sycl::half4* wr4 = reinterpret_cast<const sycl::half4*>(w_mk + size_t(row) * K);
        const sycl::float4* x0_4 = reinterpret_cast<const sycl::float4*>(x_2k);
        const sycl::float4* x1_4 = reinterpret_cast<const sycl::float4*>(x_2k + K);
        int k4 = K >> 2;
        float a0 = 0.0f, a1 = 0.0f;
        for (int k = lane; k < k4; k += 32) {
            sycl::half4 wv = wr4[k];
            float wx = float(wv.x()), wy = float(wv.y()), wz = float(wv.z()), ww = float(wv.w());
            sycl::float4 u0 = x0_4[k];
            sycl::float4 u1 = x1_4[k];
            a0 += wx * u0.x() + wy * u0.y() + wz * u0.z() + ww * u0.w();
            a1 += wx * u1.x() + wy * u1.y() + wz * u1.z() + ww * u1.w();
        }
        auto sg = _it.get_sub_group();
        for (int m = 16; m > 0; m >>= 1) {
            a0 += sg_shfl_xor(sg, a0, m);
            a1 += sg_shfl_xor(sg, a1, m);
        }
        if (lane == 0) {
            y_2m[row] = a0;
            y_2m[M + row] = a1;
        }
    });
}

// M2. 2-Token Init Stream + Engram Gather (grid=2: bi=0 -> tok_a@pos, bi=1 -> tok_b@pos+1)
inline void k_mirage_dec_init_stream_engram_2tok(
    sycl::queue& q, const __half* emb_table, const __half* engram_tbl0, const __half* engram_tbl1,
    const MirageDec2TokArgs* d_args,
    float* stream_2x4x512, float* engram_e0_2x512, float* engram_e1_2x512)
{
    dim3 grid(2, 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
            st[0 * 512 + c] = v; st[1 * 512 + c] = v; st[2 * 512 + c] = v; st[3 * 512 + c] = v;
        }
        const uint32_t SEED = 0x9E3779B9u;
        const uint32_t PRIME = 0x01000193u;
        uint32_t u0 = uint32_t(tok0), u1 = uint32_t(tok1), u2 = uint32_t(tok2);
        for (int c = tid; c < 512; c += 256) {
            int ti = c / 128, d = c % 128;
            int order = (ti < 2) ? 2 : 3;
            if (pos < order - 1) {
                e0[c] = 0.0f; e1[c] = 0.0f;
            } else {
                uint32_t acc = SEED * uint32_t(ti + 1);
                acc = (acc ^ u0) * PRIME;
                acc = (acc ^ u1) * PRIME;
                if (order == 3) acc = (acc ^ u2) * PRIME;
                acc ^= (acc >> 15u);
                uint32_t row = acc % 18432u;
                size_t off = (size_t(ti) * 18432 + row) * 128 + d;
                e0[c] = __half2float(engram_tbl0[off]);
                e1[c] = __half2float(engram_tbl1[off]);
            }
        }
    });
}

// M3. 2-Token mHC Pre (grid=2)
inline void k_mirage_dec_mhc_pre_2tok(
    sycl::queue& q, const float* stream_2x4x512,
    const float* phi_pre_4x2048, const float* b_pre_4, float a_pre, int layer_idx,
    float* nx_2x2048, float* u_2x512, float* x_2x512)
{
    dim3 grid(2, 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int bi = int(blockIdx.x);
        int tid = int(threadIdx.x);
        int sg_id = tid >> 5, lane = tid & 31;
        const float* st = stream_2x4x512 + size_t(bi) * 2048;
        float* nx = nx_2x2048 + size_t(bi) * 2048;
        float* u  = u_2x512 + size_t(bi) * 512;
        float* x  = x_2x512 + size_t(bi) * 512;
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
        auto& s_hpre = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();

        float sq = 0.0f;
        for (int i = tid; i < 2048; i += 256) { float v = st[i]; sq += v * v; }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if (lane == 0) sm[sg_id] = sq;
        __syncthreads();
        float inv_rms = sycl_rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]+sm[4]+sm[5]+sm[6]+sm[7]) / 2048.0f + 1e-6f);
        for (int i = tid; i < 2048; i += 256) nx[i] = st[i] * inv_rms;
        __syncthreads();

        if (sg_id < 4) {
            const sycl::float4* nx4 = reinterpret_cast<const sycl::float4*>(nx);
            const sycl::float4* pr4 = reinterpret_cast<const sycl::float4*>(phi_pre_4x2048 + size_t(sg_id) * 2048);
            float dot = 0.0f;
            for (int i = lane; i < 512; i += 32) {
                sycl::float4 a = nx4[i], b = pr4[i];
                dot += a.x()*b.x() + a.y()*b.y() + a.z()*b.z() + a.w()*b.w();
            }
            for (int m = 16; m > 0; m >>= 1) dot += sg_shfl_xor(sg, dot, m);
            if (lane == 0) {
                float off = (sg_id == (layer_idx & 3)) ? 4.0f : -4.0f;
                s_hpre[sg_id] = 1.0f / (1.0f + sycl_expf(-(a_pre * dot + b_pre_4[sg_id] + off)));
            }
        }
        __syncthreads();
        float h0 = s_hpre[0], h1 = s_hpre[1], h2 = s_hpre[2], h3 = s_hpre[3];
        for (int c = tid; c < 512; c += 256) {
            float uv = h0*st[0*512+c] + h1*st[1*512+c] + h2*st[2*512+c] + h3*st[3*512+c];
            u[c] = uv; x[c] = uv;
        }
    });
}

// M4. 2-Token Causal Engram Apply (1 WG: sequential bi=0 then bi=1 on shared 10-slot ring)
inline void k_mirage_dec_engram_apply_2tok(
    sycl::queue& q, float* x_2x512, const float* ek_2x512, const float* ev0_cur_2x512,
    float* ev0_ring_10x512, const float* taps_4x512, const MirageDec2TokArgs* d_args)
{
    dim3 grid(1, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int tid = int(threadIdx.x);
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[12]>(_it.get_group());
        auto sg = _it.get_sub_group();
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
                sx += xv * xv; sk += kv * kv; dot += xv * kv;
            }
            for (int m = 16; m > 0; m >>= 1) {
                sx += sg_shfl_xor(sg, sx, m);
                sk += sg_shfl_xor(sg, sk, m);
                dot += sg_shfl_xor(sg, dot, m);
            }
            if ((tid & 31) == 0) {
                int w = tid >> 5;
                sm[w] = sx; sm[4 + w] = sk; sm[8 + w] = dot;
            }
            __syncthreads();
            float inv_x = sycl_rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
            float inv_k = sycl_rsqrtf((sm[4]+sm[5]+sm[6]+sm[7]) / 512.0f + 1e-6f);
            float alpha = 1.0f / (1.0f + sycl_expf(-((sm[8]+sm[9]+sm[10]+sm[11]) * inv_x * inv_k) / 22.627416997969522f));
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
    });
}

// M5. 2-Token ZCRMSNorm (grid=2)
inline void k_mirage_dec_zc_rmsnorm_2tok(
    sycl::queue& q, const float* x_2x512, const float* scale_512, float* y_2x512)
{
    dim3 grid(2, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int bi = int(blockIdx.x);
        int tid = int(threadIdx.x);
        const float* x = x_2x512 + size_t(bi) * 512;
        float* y = y_2x512 + size_t(bi) * 512;
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float sq = 0.0f;
        for (int c = tid; c < 512; c += 128) { float v = x[c]; sq += v * v; }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
        for (int c = tid; c < 512; c += 128) y[c] = x[c] * inv * (1.0f + scale_512[c]);
    });
}

// M6. 2-Token Causal SA 3-Tap + QK-Norm + RoPE + KV Cache Append (10 WGs, sequential bi=0 then bi=1)
inline void k_mirage_dec_sa_taps_rope_cache_2tok(
    sycl::queue& q, const float* qkvg_2x1120, float* qkv_ring_3x608,
    const float* q_taps_3x384, const float* k_taps_3x96, const float* v_taps_3x128,
    const float* q_norm_48, const float* k_norm_48,
    float* q_rot_2x384, __half* k_cache_T_96, __half* v_cache_T_128, const MirageDec2TokArgs* d_args)
{
    dim3 grid(10, 1, 1);
    dim3 block(64, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int blk = int(blockIdx.x);
        int tid = int(threadIdx.x);
        auto& s_v = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(_it.get_group());
        auto& sm  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(_it.get_group());
        auto sg = _it.get_sub_group();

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
                for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
                if ((tid & 31) == 0) sm[tid >> 5] = sq;
                __syncthreads();
                float inv = sycl_rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
                if (tid < 48) s_v[tid] = val * inv * (1.0f + q_norm_48[tid]);
                __syncthreads();
                if (tid < 24) {
                    float ang = float(pos) * sycl_powf(100000.0f, -float(2 * tid) / 48.0f);
                    float cs = sycl_cosf(ang), sn = sycl_sinf(ang);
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
                for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
                if ((tid & 31) == 0) sm[tid >> 5] = sq;
                __syncthreads();
                float inv = sycl_rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
                if (tid < 48) s_v[tid] = kval * inv * (1.0f + k_norm_48[tid]);
                __syncthreads();
                if (tid < 24) {
                    float ang = float(pos) * sycl_powf(100000.0f, -float(2 * tid) / 48.0f);
                    float cs = sycl_cosf(ang), sn = sycl_sinf(ang);
                    float x0 = s_v[tid], x1 = s_v[tid + 24];
                    size_t kbase = size_t(pos) * 96 + kvh * 48;
                    k_cache_T_96[kbase + tid]      = sycl_store_f16(x0 * cs - x1 * sn);
                    k_cache_T_96[kbase + tid + 24] = sycl_store_f16(x1 * cs + x0 * sn);
                }
                int vc = kvh * 64 + tid;
                float cur_v = qkvg[480 + vc];
                qkv_ring_3x608[cur * 608 + 480 + vc] = cur_v;
                float vval = v_taps_3x128[0 * 128 + vc] * cur_v;
                if (pos >= 1) vval += v_taps_3x128[1 * 128 + vc] * qkv_ring_3x608[prev1 * 608 + 480 + vc];
                if (pos >= 2) vval += v_taps_3x128[2 * 128 + vc] * qkv_ring_3x608[prev2 * 608 + 480 + vc];
                v_cache_T_128[size_t(pos) * 128 + vc] = sycl_store_f16(vval);
            }
            __syncthreads();
        }
    });
}

// M7. 2-Token SA GQA (grid=(8, 2, 1): bi=0 attends 0..pos, bi=1 attends 0..pos+1)
inline void k_mirage_dec_sa_gqa_2tok(
    sycl::queue& q, const float* q_rot_2x384, const __half* k_cache_T_96, const __half* v_cache_T_128,
    const float* qkvg_2x1120, float* out_2x512, const MirageDec2TokArgs* d_args)
{
    dim3 grid(8, 2, 1);
    dim3 block(64, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int h = int(blockIdx.x);
        int bi = int(blockIdx.y);
        int kvh = h >> 2;
        int tid = int(threadIdx.x);
        int seq_len = d_args->pos + bi + 1;
        auto& s_q = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[48]>(_it.get_group());
        auto& s_sc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[1024]>(_it.get_group());
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(_it.get_group());
        auto sg = _it.get_sub_group();

        if (tid < 48) s_q[tid] = q_rot_2x384[size_t(bi) * 384 + h * 48 + tid];
        __syncthreads();

        const float scale = 0.14433756729740643f;
        float lmax = -3.402823e38f;
        for (int t = tid; t < seq_len; t += 64) {
            const __half* kt = k_cache_T_96 + size_t(t) * 96 + kvh * 48;
            float dot = 0.0f;
            for (int d = 0; d < 48; ++d) dot += s_q[d] * __half2float(kt[d]);
            float sc = dot * scale;
            s_sc[t] = sc;
            lmax = sycl_fmaxf(lmax, sc);
        }
        for (int m = 16; m > 0; m >>= 1) lmax = sycl_fmaxf(lmax, sg_shfl_xor(sg, lmax, m));
        if ((tid & 31) == 0) sm[tid >> 5] = lmax;
        __syncthreads();
        float gmax = sycl_fmaxf(sm[0], sm[1]);

        float lsum = 0.0f;
        for (int t = tid; t < seq_len; t += 64) {
            float e = sycl_expf(s_sc[t] - gmax);
            s_sc[t] = e;
            lsum += e;
        }
        for (int m = 16; m > 0; m >>= 1) lsum += sg_shfl_xor(sg, lsum, m);
        if ((tid & 31) == 0) sm[tid >> 5] = lsum;
        __syncthreads();
        float inv_sum = 1.0f / sycl_fmaxf(sm[0] + sm[1], 1e-12f);

        float acc = 0.0f;
        for (int t = 0; t < seq_len; ++t) {
            acc += (s_sc[t] * inv_sum) * __half2float(v_cache_T_128[size_t(t) * 128 + kvh * 64 + tid]);
        }
        int out_c = h * 64 + tid;
        float g = 1.0f / (1.0f + sycl_expf(-qkvg_2x1120[size_t(bi) * 1120 + 608 + out_c]));
        out_2x512[size_t(bi) * 512 + out_c] = acc * g;
    });
}

// M8. 2-Token Cross-Attention (grid=(8, 2, 1))
inline void k_mirage_dec_ca_attn_2tok(
    sycl::queue& q, const float* cqg_2x896, const float* q_norm_48,
    const __half* ck_M_384, const __half* cv_M_512, float* out_2x512, const MirageDec2TokArgs* d_args)
{
    dim3 grid(8, 2, 1);
    dim3 block(64, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int h = int(blockIdx.x);
        int bi = int(blockIdx.y);
        int tid = int(threadIdx.x);
        int M = d_args->M;
        const float* cqg = cqg_2x896 + size_t(bi) * 896;
        auto& s_q  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[48]>(_it.get_group());
        auto& s_sc = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[384]>(_it.get_group());
        auto& sm   = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2]>(_it.get_group());
        auto sg = _it.get_sub_group();

        float qv = (tid < 48) ? cqg[h * 48 + tid] : 0.0f;
        float sq = qv * qv;
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv_q = sycl_rsqrtf((sm[0] + sm[1]) / 48.0f + 1e-6f);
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
            lmax = sycl_fmaxf(lmax, sc);
        }
        for (int m = 16; m > 0; m >>= 1) lmax = sycl_fmaxf(lmax, sg_shfl_xor(sg, lmax, m));
        if ((tid & 31) == 0) sm[tid >> 5] = lmax;
        __syncthreads();
        float gmax = sycl_fmaxf(sm[0], sm[1]);

        float lsum = 0.0f;
        for (int mi = tid; mi < M; mi += 64) {
            float e = sycl_expf(s_sc[mi] - gmax);
            s_sc[mi] = e;
            lsum += e;
        }
        for (int m = 16; m > 0; m >>= 1) lsum += sg_shfl_xor(sg, lsum, m);
        if ((tid & 31) == 0) sm[tid >> 5] = lsum;
        __syncthreads();
        float inv_sum = 1.0f / sycl_fmaxf(sm[0] + sm[1], 1e-12f);

        float acc = 0.0f;
        for (int mi = 0; mi < M; ++mi) {
            acc += (s_sc[mi] * inv_sum) * __half2float(cv_M_512[size_t(mi) * 512 + h * 64 + tid]);
        }
        int out_c = h * 64 + tid;
        float g = 1.0f / (1.0f + sycl_expf(-cqg[384 + out_c]));
        out_2x512[size_t(bi) * 512 + out_c] = acc * g;
    });
}

// M9. 2-Token Post-Norm Gated Residual Add (grid=2)
inline void k_mirage_dec_post_norm_gated_add_2tok(
    sycl::queue& q, float* x_2x512, const float* delta_2x512, const float* post_norm_512, float gate_sig)
{
    dim3 grid(2, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int bi = int(blockIdx.x);
        int tid = int(threadIdx.x);
        float* x = x_2x512 + size_t(bi) * 512;
        const float* d = delta_2x512 + size_t(bi) * 512;
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float sq = 0.0f;
        for (int c = tid; c < 512; c += 128) { float v = d[c]; sq += v * v; }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
        for (int c = tid; c < 512; c += 128) x[c] += gate_sig * (d[c] * inv * (1.0f + post_norm_512[c]));
    });
}

// M10. 2-Token Fused Hadamard MLP (grid=2)
inline void k_mirage_dec_hadamard_mlp_2tok(
    sycl::queue& q, float* x_2x512, const float* pre_norm_512,
    const float* cond_v_512x8, const float* cond_u_8x512,
    const float* d1, const float* d2, const float* b2, const float* d3, const float* d4,
    const float* w1a, const float* w1b, const float* w2a, const float* w2b, const float* w3a, const float* w3b,
    const uint16_t* p1_512, const uint16_t* p2_512)
{
    dim3 grid(2, 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int bi = int(blockIdx.x);
        int tid = int(threadIdx.x);
        float* x = x_2x512 + size_t(bi) * 512;
        auto& s_a = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto& s_b = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[512]>(_it.get_group());
        auto& s_sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
        auto& s_c8 = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(_it.get_group());
        auto sg = _it.get_sub_group();

        int c0 = tid, c1 = tid + 256;
        float x0 = x[c0], x1 = x[c1];
        float sq = x0 * x0 + x1 * x1;
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) s_sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((s_sm[0]+s_sm[1]+s_sm[2]+s_sm[3]+s_sm[4]+s_sm[5]+s_sm[6]+s_sm[7]) / 512.0f + 1e-6f);
        float h0 = x0 * inv * (1.0f + pre_norm_512[c0]);
        float h1 = x1 * inv * (1.0f + pre_norm_512[c1]);

        for (int r = 0; r < 8; ++r) {
            float dot = h0 * cond_v_512x8[c0 * 8 + r] + h1 * cond_v_512x8[c1 * 8 + r];
            for (int m = 16; m > 0; m >>= 1) dot += sg_shfl_xor(sg, dot, m);
            if ((tid & 31) == 0) s_sm[tid >> 5] = dot;
            __syncthreads();
            if (tid == 0) s_c8[r] = s_sm[0]+s_sm[1]+s_sm[2]+s_sm[3]+s_sm[4]+s_sm[5]+s_sm[6]+s_sm[7];
            __syncthreads();
        }
        if (tid == 0) {
            float mx = s_c8[0];
            for (int r = 1; r < 8; ++r) mx = sycl_fmaxf(mx, s_c8[r]);
            float sm8 = 0.0f;
            for (int r = 0; r < 8; ++r) { s_c8[r] = sycl_expf(s_c8[r] - mx); sm8 += s_c8[r]; }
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
        s_a[c0] = u0 / (1.0f + sycl_expf(-u0)); s_a[c1] = u1 / (1.0f + sycl_expf(-u1));
        __syncthreads();
        kron_stage(w2a, w2b);
        float z2_0 = s_a[p2_512[c0]], z2_1 = s_a[p2_512[c1]];
        __syncthreads();
        s_a[c0] = d3[c0] * z2_0; s_a[c1] = d3[c1] * z2_1;
        __syncthreads();
        kron_stage(w3a, w3b);
        x[c0] = x0 + d4[c0] * s_a[c0];
        x[c1] = x1 + d4[c1] * s_a[c1];
    });
}

// M11. 2-Token mHC Post + Sinkhorn (grid=2)
inline void k_mirage_dec_mhc_post_2tok(
    sycl::queue& q, float* stream_2x4x512, const float* nx_2x2048, const float* u_2x512, const float* x_2x512,
    const float* phi_post_4x2048, const float* b_post_4, float a_post,
    const float* phi_res_16x2048, const float* b_res_16, float a_res, int layer_idx)
{
    dim3 grid(2, 1, 1);
    dim3 block(256, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int bi = int(blockIdx.x);
        int tid = int(threadIdx.x);
        int sg_id = tid >> 5, lane = tid & 31;
        float* st = stream_2x4x512 + size_t(bi) * 2048;
        const float* nx = nx_2x2048 + size_t(bi) * 2048;
        const float* u  = u_2x512 + size_t(bi) * 512;
        const float* x  = x_2x512 + size_t(bi) * 512;
        auto& s_hpost = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto& s_hres  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[16]>(_it.get_group());
        auto sg = _it.get_sub_group();

        const sycl::float4* nx4 = reinterpret_cast<const sycl::float4*>(nx);
        for (int row = sg_id; row < 20; row += 8) {
            const sycl::float4* pr4 = (row < 4)
                ? reinterpret_cast<const sycl::float4*>(phi_post_4x2048 + size_t(row) * 2048)
                : reinterpret_cast<const sycl::float4*>(phi_res_16x2048 + size_t(row - 4) * 2048);
            float dot = 0.0f;
            for (int i = lane; i < 512; i += 32) {
                sycl::float4 a = nx4[i], b = pr4[i];
                dot += a.x()*b.x() + a.y()*b.y() + a.z()*b.z() + a.w()*b.w();
            }
            for (int m = 16; m > 0; m >>= 1) dot += sg_shfl_xor(sg, dot, m);
            if (lane == 0) {
                if (row < 4) {
                    float off = (row == (layer_idx & 3)) ? 0.0f : -4.0f;
                    s_hpost[row] = 2.0f / (1.0f + sycl_expf(-(a_post * dot + b_post_4[row] + off)));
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
                    float mx = sycl_fmaxf(sycl_fmaxf(lk[r*4+0], lk[r*4+1]), sycl_fmaxf(lk[r*4+2], lk[r*4+3]));
                    float lse = mx + sycl_logf(sycl_expf(lk[r*4+0]-mx) + sycl_expf(lk[r*4+1]-mx)
                                             + sycl_expf(lk[r*4+2]-mx) + sycl_expf(lk[r*4+3]-mx));
                    for (int c = 0; c < 4; ++c) lk[r*4+c] -= lse;
                }
                for (int c = 0; c < 4; ++c) {
                    float mx = sycl_fmaxf(sycl_fmaxf(lk[0*4+c], lk[1*4+c]), sycl_fmaxf(lk[2*4+c], lk[3*4+c]));
                    float lse = mx + sycl_logf(sycl_expf(lk[0*4+c]-mx) + sycl_expf(lk[1*4+c]-mx)
                                             + sycl_expf(lk[2*4+c]-mx) + sycl_expf(lk[3*4+c]-mx));
                    for (int r = 0; r < 4; ++r) lk[r*4+c] -= lse;
                }
            }
            for (int k = 0; k < 16; ++k) s_hres[k] = sycl_expf(lk[k]);
        }
        __syncthreads();
        for (int c = tid; c < 512; c += 256) {
            float s0 = st[0*512+c], s1 = st[1*512+c], s2 = st[2*512+c], s3 = st[3*512+c];
            float y = x[c] - u[c];
            for (int i = 0; i < 4; ++i) {
                st[i*512+c] = s_hres[i*4+0]*s0 + s_hres[i*4+1]*s1 + s_hres[i*4+2]*s2 + s_hres[i*4+3]*s3 + s_hpost[i]*y;
            }
        }
    });
}

// M12. 2-Token Final Norm (grid=2)
inline void k_mirage_dec_final_norm_2tok(
    sycl::queue& q, const float* stream_2x4x512, const float* final_norm_512, float* out_2x512)
{
    dim3 grid(2, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int bi = int(blockIdx.x);
        int tid = int(threadIdx.x);
        const float* st = stream_2x4x512 + size_t(bi) * 2048;
        float* out = out_2x512 + size_t(bi) * 512;
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        float vals[4], sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int c = tid + i * 128;
            float m = 0.25f * (st[0*512+c] + st[1*512+c] + st[2*512+c] + st[3*512+c]);
            vals[i] = m; sq += m * m;
        }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
        for (int i = 0; i < 4; ++i) {
            int c = tid + i * 128;
            out[c] = vals[i] * inv * (1.0f + final_norm_512[c]);
        }
    });
}

// M13. Weight-Reuse 2-Token LM Head + Argmax (reads 8299x512 FP16 embedding ONCE for both tokens!)
inline void k_mirage_dec_lm_head_argmax_2tok(
    sycl::queue& q, const __half* emb_8299x512, const float* h_2x512,
    const MirageDec2TokArgs* d_args,
    float* blk_vals_520, int* blk_idxs_520, int* out_next_tok_2)
{
    dim3 grid1(260, 1, 1);
    dim3 block1(128, 1, 1);
    sycl_launch_sg32(q, grid1, block1, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int blk = int(blockIdx.x);
        int tid = int(threadIdx.x);
        int sg_id = tid >> 5, lane = tid & 31;
        int num_obj_slots = d_args->n_obj, num_txt_slots = d_args->n_txt;
        auto& s_h0 = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::float4[128]>(_it.get_group());
        auto& s_h1 = *sycl::ext::oneapi::group_local_memory_for_overwrite<sycl::float4[128]>(_it.get_group());
        auto& s_bv0 = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto& s_bi0 = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[4]>(_it.get_group());
        auto& s_bv1 = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto& s_bi1 = *sycl::ext::oneapi::group_local_memory_for_overwrite<int[4]>(_it.get_group());
        auto sg = _it.get_sub_group();

        s_h0[tid] = reinterpret_cast<const sycl::float4*>(h_2x512)[tid];
        s_h1[tid] = reinterpret_cast<const sycl::float4*>(h_2x512 + 512)[tid];
        __syncthreads();

        float bv0 = -3.402823e38f, bv1 = -3.402823e38f;
        int bi0 = 0, bi1 = 0;
        int base_row = blk * 32 + sg_id * 8;
        for (int r = 0; r < 8; ++r) {
            int row = base_row + r;
            if (row >= MIRAGE_FULL_VOCAB) break;
            bool ok = (row < MIRAGE_OBJ_SLOT_BASE)
                   || (row >= MIRAGE_OBJ_SLOT_BASE && row < MIRAGE_OBJ_SLOT_BASE + num_obj_slots)
                   || (row >= MIRAGE_TXT_SLOT_BASE && row < MIRAGE_TXT_SLOT_BASE + num_txt_slots);
            if (!ok) continue;
            const sycl::half4* wr4 = reinterpret_cast<const sycl::half4*>(emb_8299x512 + size_t(row) * 512);
            float a0 = 0.0f, a1 = 0.0f;
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                int idx = lane + c * 32;
                sycl::half4 wv = wr4[idx];
                float wx = float(wv.x()), wy = float(wv.y()), wz = float(wv.z()), ww = float(wv.w());
                sycl::float4 u0 = s_h0[idx], u1 = s_h1[idx];
                a0 += wx*u0.x() + wy*u0.y() + wz*u0.z() + ww*u0.w();
                a1 += wx*u1.x() + wy*u1.y() + wz*u1.z() + ww*u1.w();
            }
            for (int m = 16; m > 0; m >>= 1) {
                a0 += sg_shfl_xor(sg, a0, m);
                a1 += sg_shfl_xor(sg, a1, m);
            }
            if (lane == 0) {
                if (a0 > bv0) { bv0 = a0; bi0 = row; }
                if (a1 > bv1) { bv1 = a1; bi1 = row; }
            }
        }
        if (lane == 0) { s_bv0[sg_id] = bv0; s_bi0[sg_id] = bi0; s_bv1[sg_id] = bv1; s_bi1[sg_id] = bi1; }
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
    });

    dim3 grid2(2, 1, 1);
    dim3 block2(32, 1, 1);
    sycl_launch_sg32(q, grid2, block2, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
        int bi = int(blockIdx.x);
        int lane = int(threadIdx.x);
        const float* bvals = blk_vals_520 + bi * 260;
        const int* bidxs = blk_idxs_520 + bi * 260;
        float bv = -3.402823e38f; int idx = 0;
        for (int i = lane; i < 260; i += 32) {
            float v = bvals[i];
            if (v > bv) { bv = v; idx = bidxs[i]; }
        }
        auto sg = _it.get_sub_group();
        for (int m = 16; m > 0; m >>= 1) {
            float ov = sg_shfl_xor(sg, bv, m);
            int oi = sg_shfl_xor(sg, idx, m);
            if (ov > bv || (ov == bv && oi < idx)) { bv = ov; idx = oi; }
        }
        if (lane == 0) out_next_tok_2[bi] = idx;
    });
}

// M14. MTP Combine Prep: cat[0..511] = h_src[h_slot], cat[512..1023] = ZCRMSNorm(emb[tok], mtp_emb_norm)
// Also updates MirageDecStepArgs for the downstream 1-token MTP block kernels!
inline void k_mirage_mtp_combine_prep(
    sycl::queue& q, const float* h_src_2x512, const __half* emb_table, const float* mtp_emb_norm_512,
    const MirageMtpStepArgs* d_mtp_args, MirageDecStepArgs* d_mtp_dec_args, float* out_cat_1024)
{
    dim3 grid(1, 1, 1);
    dim3 block(128, 1, 1);
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);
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
        auto& sm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4]>(_it.get_group());
        auto sg = _it.get_sub_group();
        const float* h_ptr = h_src_2x512 + size_t(h_slot) * 512;
        float ev[4], sq = 0.0f;
        for (int i = 0; i < 4; ++i) {
            int c = tid + i * 128;
            out_cat_1024[c] = h_ptr[c];
            float e = __half2float(emb_table[size_t(tok) * 512 + c]);
            ev[i] = e; sq += e * e;
        }
        for (int m = 16; m > 0; m >>= 1) sq += sg_shfl_xor(sg, sq, m);
        if ((tid & 31) == 0) sm[tid >> 5] = sq;
        __syncthreads();
        float inv = sycl_rsqrtf((sm[0]+sm[1]+sm[2]+sm[3]) / 512.0f + 1e-6f);
        for (int i = 0; i < 4; ++i) {
            int c = tid + i * 128;
            out_cat_1024[512 + c] = ev[i] * inv * (1.0f + mtp_emb_norm_512[c]);
        }
    });
}

// ============================================================================
// Persistent SYCL GPU Mirage Engine (Xe3 XMX DPAS via oneMKL)
// ============================================================================
struct MirageSyclEngine {
    bool loaded = false;
    sycl::queue* q_ptr = nullptr;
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

    // Native GPU `name_head` (`[512, 512]` FP16)
    bool has_name_head = false;
    __half *w_name_head = nullptr;

    // Native GPU 1-Layer MTP Speculative Draft Head (`mtp_*`, 40 tensors)
    bool has_mtp = false;
    __half *w_mtp_combine_T = nullptr; // [512, 1024] FP16 transposed
    float *w_mtp_emb_norm = nullptr, *w_mtp_final_norm = nullptr;

    // Native GPU 8-Layer Autoregressive Scene-Graph Decoder Weights & Persistent Workspace
    bool has_decoder = false;
    __half *w_dec_emb = nullptr;            // [8299, 512] FP16
    __half *w_dec_slot_proj = nullptr;      // [192, 512] FP16 (row-major for pw_f16)
    __half *w_dec_slot_pool = nullptr;      // [512, 512] FP16 (row-major for pw_f16)
    float  *w_dec_slot_norm = nullptr;      // [512] FP32
    float  *w_dec_final_norm = nullptr;     // [512] FP32
    float  *w_dec_pe_table = nullptr;       // [256, 512] FP32 (sigmoid(pe_gate) * sinusoids)
    uint16_t *w_dec_p1 = nullptr, *w_dec_p2 = nullptr; // [512] Hadamard perms

    struct DecEngramGpu {
        __half *tbl = nullptr;        // [4, 18432, 128] FP16
        __half *key_proj_T = nullptr; // [512, 512] transposed FP16 for GEMV
        __half *val_proj_T = nullptr; // [512, 512] transposed FP16 for GEMV
        float  *taps = nullptr;       // [4, 512] FP32
    };
    DecEngramGpu dec_engram[2];

    struct DecLayerGpu {
        // mHC routing (transposed to [N, 2048] FP32)
        float *phi_pre_T = nullptr, *b_pre = nullptr, a_pre = 0.0f;
        float *phi_post_T = nullptr, *b_post = nullptr, a_post = 0.0f;
        float *phi_res_T = nullptr, *b_res = nullptr, a_res = 0.0f;
        // Self-Attention
        float *norm0 = nullptr, *q_taps = nullptr, *k_taps = nullptr, *v_taps = nullptr;
        float *sa_q_norm = nullptr, *sa_k_norm = nullptr, *post_attn_norm = nullptr;
        float attn_gate_sig = 0.5f;
        __half *sa_qkvg_T = nullptr; // fused [1120, 512] FP16 (384+96+128+512)
        __half *sa_out_T = nullptr;  // [512, 512] FP16
        // Cross-Attention
        float *cross_norm = nullptr, *ca_q_norm = nullptr, *ca_k_norm = nullptr, *post_cross_norm = nullptr;
        float cross_gate_sig = 0.5f;
        __half *ca_k_proj = nullptr; // [512, 384] FP16 (for pw_f16)
        __half *ca_v_proj = nullptr; // [512, 512] FP16 (for pw_f16)
        __half *ca_qg_T = nullptr;   // fused [896, 512] FP16 (384+512)
        __half *ca_out_T = nullptr;  // [512, 512] FP16
        // Hadamard MLP
        float *pre_hada_norm = nullptr, *cond_v = nullptr, *cond_u = nullptr;
        float *d1 = nullptr, *d2 = nullptr, *b2 = nullptr, *d3 = nullptr, *d4 = nullptr;
        float *w1a = nullptr, *w1b = nullptr, *w2a = nullptr, *w2b = nullptr, *w3a = nullptr, *w3b = nullptr;
    };
    DecLayerGpu dec_layers[8];
    DecLayerGpu mtp_layer;

    struct DecWs {
        static constexpr int MAX_M = 352;  // 256 + 64 obj + 32 txt
        static constexpr int MAX_T = 1024;
        bool allocated = false;
        MirageSlotDesc *d_slot_descs = nullptr; // [96]
        float *d_v16 = nullptr;                 // [256]
        __half *d_mem = nullptr;                // [MAX_M, 512]
        __half *d_slot_f192 = nullptr;          // [96, 192]
        __half *d_slot_ebar = nullptr;          // [96, 512]
        __half *d_slot_pa = nullptr;            // [96, 512]
        __half *d_slot_pb = nullptr;            // [96, 512]
        __half *d_cross_k[8] = {};              // [MAX_M, 384]
        __half *d_cross_v[8] = {};              // [MAX_M, 512]
        // Per-step activations
        float *d_stream = nullptr;              // [4, 512]
        float *d_nx = nullptr;                  // [2048]
        float *d_u = nullptr, *d_x = nullptr, *d_h = nullptr; // [512]
        float *d_qkvg = nullptr;                // [1120]
        float *d_qrot = nullptr;                // [384]
        float *d_tmp512 = nullptr, *d_out512 = nullptr; // [512]
        float *d_eng_e0 = nullptr, *d_eng_e1 = nullptr, *d_eng_k = nullptr, *d_eng_v0_cur = nullptr; // [512]
        float *d_eng_v0_ring[2] = {};           // [10, 512]
        float *d_sa_ring[8] = {};               // [3, 608]
        __half *d_k_cache[8] = {};              // [MAX_T, 96]
        __half *d_v_cache[8] = {};              // [MAX_T, 128]
        float *d_blk_vals = nullptr;            // [520] (2 x 260)
        int *d_blk_idxs = nullptr;              // [520] (2 x 260)
        int *d_next_tok = nullptr;              // [2]
        MirageDecStepArgs *d_step_args = nullptr;   // [1]
        MirageDec2TokArgs *d_2tok_args = nullptr;   // [1]
        MirageMtpStepArgs *d_mtp_args = nullptr;    // [1]
        MirageDecStepArgs *d_mtp_dec_args = nullptr;// [1]
        float *d_name_proj = nullptr;           // [64, 512] FP32
        // Dedicated 1-layer MTP state & scratch
        __half *d_mtp_cross_k = nullptr, *d_mtp_cross_v = nullptr;
        __half *d_mtp_k_cache = nullptr, *d_mtp_v_cache = nullptr;
        float *d_mtp_sa_ring = nullptr;
        float *d_mtp_cat = nullptr, *d_mtp_x = nullptr, *d_mtp_h = nullptr;
        float *d_mtp_qkvg = nullptr, *d_mtp_qrot = nullptr, *d_mtp_tmp512 = nullptr, *d_mtp_out512 = nullptr;
        float *d_mtp_blk_vals = nullptr;
        int *d_mtp_blk_idxs = nullptr, *d_mtp_next_tok = nullptr;
        SyclGraphExec step_graph, verify2_graph, mtp_graph;
        bool step_graph_attempted = false;
        bool verify2_graph_attempted = false;
        bool mtp_graph_attempted = false;
    };
    DecWs dec_ws;

    // Per-batch persistent device workspace + cached host I/O staging (zero malloc/free per frame!)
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
        SyclGraphExec det_graph, mask_graph;
        bool det_graph_attempted = false;
        bool mask_graph_attempted = false;
    };
    std::unordered_map<int, BatchWs> workspaces;

    void free_all() {
        if (!q_ptr) return;
        q_ptr->wait();
        for (auto& kv : workspaces) {
            auto& w = kv.second;
            w.det_graph.reset();
            w.mask_graph.reset();
            auto ff = [&](auto*& p) { if (p) { sycl::free(p, *q_ptr); p = nullptr; } };
            ff(w.d_raw_u8); w.d_raw_cap = 0;
            ff(w.in_rgb); ff(w.v32); ff(w.v64); ff(w.v128); ff(w.det_out); ff(w.protos); ff(w.coefs);
            ff(w.s2_a); ff(w.s2_b); ff(w.s4_act); ff(w.s8_act); ff(w.s16_act);
            ff(w.x_out); ff(w.tmp0); ff(w.tmp1); ff(w.tmp2);
            ff(w.seq); ff(w.level_acc);
            ff(w.top_q); ff(w.top_k); ff(w.top_v); ff(w.top_gate); ff(w.top_attn);
            ff(w.d_grid); ff(w.det_feat); ff(w.det_norm); ff(w.u128_tmp);
        }
        workspaces.clear();
        if (dec_ws.allocated) {
            dec_ws.step_graph.reset();
            dec_ws.verify2_graph.reset();
            dec_ws.mtp_graph.reset();
            dec_ws.step_graph_attempted = false;
            dec_ws.verify2_graph_attempted = false;
            dec_ws.mtp_graph_attempted = false;
            auto ff = [&](auto*& p) { if (p) { sycl::free(p, *q_ptr); p = nullptr; } };
            ff(dec_ws.d_slot_descs); ff(dec_ws.d_v16); ff(dec_ws.d_mem);
            ff(dec_ws.d_slot_f192); ff(dec_ws.d_slot_ebar); ff(dec_ws.d_slot_pa); ff(dec_ws.d_slot_pb);
            ff(dec_ws.d_stream); ff(dec_ws.d_nx); ff(dec_ws.d_u); ff(dec_ws.d_x); ff(dec_ws.d_h);
            ff(dec_ws.d_qkvg); ff(dec_ws.d_qrot); ff(dec_ws.d_tmp512); ff(dec_ws.d_out512);
            ff(dec_ws.d_eng_e0); ff(dec_ws.d_eng_e1); ff(dec_ws.d_eng_k); ff(dec_ws.d_eng_v0_cur);
            for (int i = 0; i < 2; ++i) ff(dec_ws.d_eng_v0_ring[i]);
            for (int l = 0; l < 8; ++l) {
                ff(dec_ws.d_cross_k[l]); ff(dec_ws.d_cross_v[l]);
                ff(dec_ws.d_sa_ring[l]); ff(dec_ws.d_k_cache[l]); ff(dec_ws.d_v_cache[l]);
            }
            ff(dec_ws.d_blk_vals); ff(dec_ws.d_blk_idxs); ff(dec_ws.d_next_tok);
            ff(dec_ws.d_step_args); ff(dec_ws.d_2tok_args); ff(dec_ws.d_mtp_args); ff(dec_ws.d_mtp_dec_args);
            ff(dec_ws.d_name_proj);
            ff(dec_ws.d_mtp_cross_k); ff(dec_ws.d_mtp_cross_v); ff(dec_ws.d_mtp_k_cache); ff(dec_ws.d_mtp_v_cache);
            ff(dec_ws.d_mtp_sa_ring); ff(dec_ws.d_mtp_cat); ff(dec_ws.d_mtp_x); ff(dec_ws.d_mtp_h);
            ff(dec_ws.d_mtp_qkvg); ff(dec_ws.d_mtp_qrot); ff(dec_ws.d_mtp_tmp512); ff(dec_ws.d_mtp_out512);
            ff(dec_ws.d_mtp_blk_vals); ff(dec_ws.d_mtp_blk_idxs); ff(dec_ws.d_mtp_next_tok);
            dec_ws.allocated = false;
        }
        if (ocr_ws.cap > 0) {
            auto ff = [&](auto*& p) { if (p) { sycl::free(p, *q_ptr); p = nullptr; } };
            ff(ocr_ws.in_rgb); ff(ocr_ws.logits);
            ff(ocr_ws.buf_a); ff(ocr_ws.buf_b); ff(ocr_ws.seq); ff(ocr_ws.up); ff(ocr_ws.out_ids);
            ocr_ws.cap = 0;
        }
        has_decoder = false;
        has_name_head = false;
        has_mtp = false;
        for (void* p : gpu_allocs) sycl::free(p, *q_ptr);
        gpu_allocs.clear();
        loaded = false;
    }

    ~MirageSyclEngine() { free_all(); }

    float* up_f32_raw(const float* src, size_t n) {
        float* d = sycl::malloc_device<float>(n, *q_ptr);
        gpu_allocs.push_back(d);
        q_ptr->memcpy(d, src, n * sizeof(float)).wait();
        return d;
    }
    float* up_f32_T(const float* src, int K_in, int N_out) {
        std::vector<float> t(size_t(N_out) * K_in);
        for (int n = 0; n < N_out; ++n)
            for (int k = 0; k < K_in; ++k)
                t[size_t(n) * K_in + k] = src[size_t(k) * N_out + n];
        return up_f32_raw(t.data(), t.size());
    }
    __half* up_f16_raw(const float* src, size_t n) {
        std::vector<uint16_t> h16(n);
        for (size_t i = 0; i < n; ++i) h16[i] = f32_to_f16_rtne(src[i]);
        __half* d = sycl::malloc_device<__half>(n, *q_ptr);
        gpu_allocs.push_back(d);
        q_ptr->memcpy(d, h16.data(), n * sizeof(__half)).wait();
        return d;
    }
    __half* up_f16_T(const float* src, int K_in, int N_out) {
        auto h16 = pack_transpose_f16(src, K_in, N_out);
        __half* d = sycl::malloc_device<__half>(h16.size(), *q_ptr);
        gpu_allocs.push_back(d);
        q_ptr->memcpy(d, h16.data(), h16.size() * sizeof(__half)).wait();
        return d;
    }

    float* up_f32(const std::vector<float>& v) {
        float* d = sycl::malloc_device<float>(v.size(), *q_ptr);
        gpu_allocs.push_back(d);
        q_ptr->memcpy(d, v.data(), v.size() * sizeof(float));
        return d;
    }
    __half* up_f16(const std::vector<float>& v) {
        auto h16 = pack_f32_to_f16(v);
        __half* d = sycl::malloc_device<__half>(h16.size(), *q_ptr);
        gpu_allocs.push_back(d);
        q_ptr->memcpy(d, h16.data(), h16.size() * sizeof(__half)).wait();
        return d;
    }
    __half* up_hconv_f16(const std::vector<float>& v) {
        auto h16 = pack_hconv_f16(v);
        __half* d = sycl::malloc_device<__half>(h16.size(), *q_ptr);
        gpu_allocs.push_back(d);
        q_ptr->memcpy(d, h16.data(), h16.size() * sizeof(__half)).wait();
        return d;
    }

    bool load(const std::string& weights_path, sycl::queue& q) {
        free_all();
        q_ptr = &q;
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

        // Upload 8-Layer Autoregressive Scene-Graph Decoder Weights (if present)
        has_decoder = hw.has_decoder;
        if (has_decoder) {
            w_dec_emb = up_f16(hw.dec_embedding);
            w_dec_slot_proj = up_f16(hw.dec_slot_proj);
            w_dec_slot_pool = up_f16(hw.dec_slot_pool);
            w_dec_slot_norm = up_f32(hw.dec_slot_norm);
            w_dec_final_norm = up_f32(hw.dec_final_norm);

            // Precompute pe_table[256, 512] = sigmoid(pe_gate) * sinusoids_1d(256, 512)
            float pe_sc = sigmoid_f32(hw.dec_pe_gate);
            std::vector<float> pe_tbl(256 * 512);
            for (int p = 0; p < 256; ++p) {
                for (int i = 0; i < 256; ++i) {
                    float ang = float(p) * std::exp(-std::log(10000.0f) / 255.0f * float(i));
                    pe_tbl[p * 512 + i]       = pe_sc * std::sin(ang);
                    pe_tbl[p * 512 + 256 + i] = pe_sc * std::cos(ang);
                }
            }
            w_dec_pe_table = up_f32(pe_tbl);

            w_dec_p1 = sycl::malloc_device<uint16_t>(512, q); gpu_allocs.push_back(w_dec_p1);
            w_dec_p2 = sycl::malloc_device<uint16_t>(512, q); gpu_allocs.push_back(w_dec_p2);
            q.memcpy(w_dec_p1, MIRAGE_HADA_P1, 512 * sizeof(uint16_t)).wait();
            q.memcpy(w_dec_p2, MIRAGE_HADA_P2, 512 * sizeof(uint16_t)).wait();

            for (int si = 0; si < 2; ++si) {
                dec_engram[si].tbl = up_f16(hw.dec_engrams[si].embedding);
                dec_engram[si].key_proj_T = up_f16_T(hw.dec_engrams[si].key_proj.data(), 512, 512);
                dec_engram[si].val_proj_T = up_f16_T(hw.dec_engrams[si].value_proj.data(), 512, 512);
                dec_engram[si].taps = up_f32(hw.dec_engrams[si].taps);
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
                    dl.sa_qkvg_T = sycl::malloc_device<__half>(cat.size(), q); gpu_allocs.push_back(dl.sa_qkvg_T);
                    q.memcpy(dl.sa_qkvg_T, cat.data(), cat.size() * sizeof(__half)).wait();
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
                    dl.ca_qg_T = sycl::malloc_device<__half>(cat.size(), q); gpu_allocs.push_back(dl.ca_qg_T);
                    q.memcpy(dl.ca_qg_T, cat.data(), cat.size() * sizeof(__half)).wait();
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

            // Persistent decoder device workspace (2-token capacity for MTP speculative verify)
            auto af = [&](size_t n) { return sycl::malloc_device<float>(n, q); };
            auto ad = [&](size_t n) { return sycl::malloc_device<__half>(n, q); };
            dec_ws.d_slot_descs = sycl::malloc_device<MirageSlotDesc>(96, q);
            dec_ws.d_v16        = af(256);
            dec_ws.d_mem        = ad(size_t(DecWs::MAX_M) * 512);
            dec_ws.d_slot_f192  = ad(96 * 192);
            dec_ws.d_slot_ebar  = ad(96 * 512);
            dec_ws.d_slot_pa    = ad(96 * 512);
            dec_ws.d_slot_pb    = ad(96 * 512);
            dec_ws.d_stream     = af(2 * 4 * 512);
            dec_ws.d_nx         = af(2 * 2048);
            dec_ws.d_u          = af(2 * 512);
            dec_ws.d_x          = af(2 * 512);
            dec_ws.d_h          = af(2 * 512);
            dec_ws.d_qkvg       = af(2 * 1120);
            dec_ws.d_qrot       = af(2 * 384);
            dec_ws.d_tmp512     = af(2 * 512);
            dec_ws.d_out512     = af(2 * 512);
            dec_ws.d_eng_e0     = af(2 * 512);
            dec_ws.d_eng_e1     = af(2 * 512);
            dec_ws.d_eng_k      = af(2 * 512);
            dec_ws.d_eng_v0_cur = af(2 * 512);
            for (int i = 0; i < 2; ++i) dec_ws.d_eng_v0_ring[i] = af(10 * 512);
            for (int l = 0; l < 8; ++l) {
                dec_ws.d_cross_k[l] = ad(size_t(DecWs::MAX_M) * 384);
                dec_ws.d_cross_v[l] = ad(size_t(DecWs::MAX_M) * 512);
                dec_ws.d_sa_ring[l] = af(3 * 608);
                dec_ws.d_k_cache[l] = ad(size_t(DecWs::MAX_T) * 96);
                dec_ws.d_v_cache[l] = ad(size_t(DecWs::MAX_T) * 128);
            }
            dec_ws.d_blk_vals     = af(520);
            dec_ws.d_blk_idxs     = sycl::malloc_device<int>(520, q);
            dec_ws.d_next_tok     = sycl::malloc_device<int>(2, q);
            dec_ws.d_step_args    = sycl::malloc_device<MirageDecStepArgs>(1, q);
            dec_ws.d_2tok_args    = sycl::malloc_device<MirageDec2TokArgs>(1, q);
            dec_ws.d_mtp_args     = sycl::malloc_device<MirageMtpStepArgs>(1, q);
            dec_ws.d_mtp_dec_args = sycl::malloc_device<MirageDecStepArgs>(1, q);
            dec_ws.d_name_proj    = af(64 * 512);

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
                    mtp_layer.sa_qkvg_T = sycl::malloc_device<__half>(cat.size(), q); gpu_allocs.push_back(mtp_layer.sa_qkvg_T);
                    q.memcpy(mtp_layer.sa_qkvg_T, cat.data(), cat.size() * sizeof(__half)).wait();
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
                    mtp_layer.ca_qg_T = sycl::malloc_device<__half>(cat.size(), q); gpu_allocs.push_back(mtp_layer.ca_qg_T);
                    q.memcpy(mtp_layer.ca_qg_T, cat.data(), cat.size() * sizeof(__half)).wait();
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

                dec_ws.d_mtp_cross_k  = ad(size_t(DecWs::MAX_M) * 384);
                dec_ws.d_mtp_cross_v  = ad(size_t(DecWs::MAX_M) * 512);
                dec_ws.d_mtp_k_cache  = ad(size_t(DecWs::MAX_T) * 96);
                dec_ws.d_mtp_v_cache  = ad(size_t(DecWs::MAX_T) * 128);
                dec_ws.d_mtp_sa_ring  = af(3 * 608);
                dec_ws.d_mtp_cat      = af(1024);
                dec_ws.d_mtp_x        = af(512);
                dec_ws.d_mtp_h        = af(512);
                dec_ws.d_mtp_qkvg     = af(1120);
                dec_ws.d_mtp_qrot     = af(384);
                dec_ws.d_mtp_tmp512   = af(512);
                dec_ws.d_mtp_out512   = af(512);
                dec_ws.d_mtp_blk_vals = af(260);
                dec_ws.d_mtp_blk_idxs = sycl::malloc_device<int>(260, q);
                dec_ws.d_mtp_next_tok = sycl::malloc_device<int>(1, q);
                has_mtp = true;
            }
            dec_ws.allocated = true;
        }

        q.wait();
        loaded = true;
        fprintf(stderr, "[helios-mirage-sycl] Loaded Cactus Mirage 54.1M onto Intel Xe3 XMX SYCL GPU (%s, scene=%s, mtp=%s, name_head=%s, gpu_ocr=ON)\n",
                weights_path.c_str(), has_decoder ? "ON" : "OFF", has_mtp ? "ON" : "OFF", has_name_head ? "ON" : "OFF");
        return true;
    }

    BatchWs& get_ws(int B) {
        auto it = workspaces.find(B);
        if (it != workspaces.end()) return it->second;
        BatchWs w;
        w.batch = B;
        constexpr int n_tok = 260;
        auto af = [&](size_t n) { return sycl::malloc_device<float>(n, *q_ptr); };
        auto ad = [&](size_t n) { return sycl::malloc_device<__half>(n, *q_ptr); };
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
        if (ws.d_raw_u8) sycl::free(ws.d_raw_u8, *q_ptr);
        ws.d_raw_cap = std::max(need, ws.d_raw_cap * 2);
        ws.d_raw_u8 = sycl::malloc_device<uint8_t>(ws.d_raw_cap, *q_ptr);
    }

    // Zero-transpose row-major PW GEMM via column-major oneMKL Xe3 XMX DPAS:
    // Out[N, C_out] = In[N, C_in] * W[C_in, C_out]  <=>  Out^T[C_out, N] = W^T[C_out, C_in] * In^T[C_in, N]
    void pw_f16(const __half* inp, const __half* w, __half* out, int N, int in_c, int out_c) {
        sycl_gemm_f16(*q_ptr, false, false, out_c, N, in_c, 1.0f, w, out_c, inp, in_c, 0.0f, out, out_c);
    }
    void pw_f16_to_f32(const __half* inp, const __half* w, float* out, int N, int in_c, int out_c) {
        sycl_gemm_f16_to_f32(*q_ptr, false, false, out_c, N, in_c, 1.0f, w, out_c, inp, in_c, 0.0f, out, out_c);
    }
    void pw_f32(const float* inp, const float* w, float* out, int N, int in_c, int out_c) {
        if (N <= 0 || in_c <= 0 || out_c <= 0) return;
        oneapi::mkl::blas::column_major::gemm(
            *q_ptr, oneapi::mkl::transpose::nontrans, oneapi::mkl::transpose::nontrans,
            int64_t(out_c), int64_t(N), int64_t(in_c),
            1.0f, w, int64_t(out_c), inp, int64_t(in_c), 0.0f, out, int64_t(out_c));
    }

    void submit_detect_graph(BatchWs& ws) {
        auto& q = *q_ptr;
        const int B = ws.batch;
        constexpr int n_tok = 260;

        // 5-Stage Conv Stem
        k_mirage_rgb_3x3_norm_silu(q, ws.in_rgb, w_stem_w0, w_stem_n0, ws.s2_b, B, 512, 512, 256, 256, 32, 1e-6f);

        k_mirage_dw_3x3(q, ws.s2_b, w_stem_dw1, ws.s2_a, B, 256, 256, 128, 128, 32, 2, 2, false);
        pw_f16(ws.s2_a, w_stem_pw1, ws.s2_b, B * 128 * 128, 32, 64);
        k_mirage_zc_rmsnorm(q, ws.s2_b, w_stem_n1, ws.s4_act, B * 128 * 128, 64, 1e-6f, true);

        k_mirage_dw_3x3(q, ws.s4_act, w_stem_dw2, ws.s2_a, B, 128, 128, 64, 64, 64, 2, 2, false);
        pw_f16(ws.s2_a, w_stem_pw2, ws.s2_b, B * 64 * 64, 64, 128);
        k_mirage_zc_rmsnorm(q, ws.s2_b, w_stem_n2, ws.s8_act, B * 64 * 64, 128, 1e-6f, true);

        k_mirage_dw_3x3(q, ws.s8_act, w_stem_dw3, ws.s2_a, B, 64, 64, 32, 32, 128, 2, 2, false);
        pw_f16(ws.s2_a, w_stem_pw3, ws.s2_b, B * 32 * 32, 128, 256);
        k_mirage_zc_rmsnorm(q, ws.s2_b, w_stem_n3, ws.s16_act, B * 32 * 32, 256, 1e-6f, true);

        k_mirage_dw_3x3(q, ws.s16_act, w_stem_dw4, ws.s2_a, B, 32, 32, 16, 16, 256, 2, 2, false);
        pw_f16(ws.s2_a, w_stem_pw4, ws.s2_b, B * 16 * 16, 256, 512);
        k_mirage_zc_rmsnorm(q, ws.s2_b, w_stem_n4, ws.x_out, B * 16 * 16, 512, 1e-6f, true);

        // 16 Fused Body Blocks
        const int body_toks = B * 256;
        for (const auto& blk : body) {
            k_mirage_zc_rmsnorm(q, ws.x_out, blk.mix_norm, ws.tmp0, body_toks, 512, 1e-6f, false);
            k_mirage_body_gated_dw_3x3(q, ws.tmp0, blk.dw_gate, blk.b_gate, blk.dw_val, blk.b_val, ws.tmp1, B, 16, 16, 512);
            k_mirage_dw_3x3(q, ws.tmp1, blk.dw_down, ws.x_out, B, 16, 16, 16, 16, 512, 1, 1, true);
            k_mirage_zc_rmsnorm(q, ws.x_out, blk.hc_norm, ws.tmp0, body_toks, 512, 1e-6f, false);
            k_mirage_hconvglu_2tok(q, ws.tmp0, blk.hc_g, blk.hc_gb, blk.hc_v, blk.hc_o, ws.tmp1, body_toks, false);
            k_mirage_grn_residual(q, ws.tmp1, blk.grn_g, blk.grn_b, ws.x_out, B, 256, 512);
        }

        // Pack Top-12 Sequence + Registers
        k_mirage_pack_top_seq(q, ws.x_out, w_registers, ws.seq, ws.level_acc, B, 4, 512);

        // 12 Top GQA + HConvGLU + Pre-Block Level Memory
        const int top_rows = B * n_tok;
        const size_t top_elems = size_t(top_rows) * 512;
        const float attn_scale = 1.0f / std::sqrt(32.0f);
        for (int li = 0; li < int(top.size()); ++li) {
            const auto& blk = top[li];
            k_mirage_top_level_accum(q, ws.seq, blk.level_norm, w_level_gates, ws.level_acc, B, n_tok, li, 1e-6f);
            k_mirage_zc_rmsnorm(q, ws.seq, blk.attn_norm, ws.s2_a, top_rows, 512, 1e-6f, false);
            pw_f16(ws.s2_a, blk.q_proj,    ws.top_q,    top_rows, 512, 128);
            pw_f16(ws.s2_a, blk.k_proj,    ws.top_k,    top_rows, 512, 32);
            pw_f16(ws.s2_a, blk.v_proj,    ws.top_v,    top_rows, 512, 64);
            pw_f16(ws.s2_a, blk.gate_proj, ws.top_gate, top_rows, 512, 256);
            k_mirage_top_qk_norm_rope(q, ws.top_q, ws.top_k, blk.q_norm, blk.k_norm, B, n_tok, 10000.0f, 1e-6f);
            k_mirage_top_gqa_attn(q, ws.top_q, ws.top_k, ws.top_v, ws.top_gate, ws.top_attn, B, n_tok, attn_scale);
            pw_f16(ws.top_attn, blk.out_proj, ws.s2_b, top_rows, 256, 512);
            k_mirage_zc_rmsnorm(q, ws.s2_b, blk.post_attn_norm, ws.s2_a, top_rows, 512, 1e-6f, false);
            k_mirage_scaled_add(q, ws.seq, ws.s2_a, top_elems, blk.attn_gate_sig);
            k_mirage_zc_rmsnorm(q, ws.seq, blk.hc_norm, ws.s2_a, top_rows, 512, 1e-6f, false);
            k_mirage_hconvglu_2tok(q, ws.s2_a, blk.hc_g, blk.hc_gb, blk.hc_v, blk.hc_o, ws.seq, top_rows, true);
        }

        // Final Enc Norm + 2-Stage FPN (32x32 Neck -> 64x64 Det)
        k_mirage_top_level_accum(q, ws.seq, w_enc_norm, w_level_gates, ws.level_acc, B, n_tok, -1, 1e-6f);
        pw_f16(ws.level_acc, w_coarse, ws.tmp0,     B * 16 * 16, 512, 128);
        pw_f16(ws.s16_act,   w_mid,    ws.tmp1,     B * 32 * 32, 256, 128);
        pw_f16(ws.s8_act,    w_fine,   ws.det_feat, B * 64 * 64, 128, 128);

        k_mirage_upsample2x_fuse(q, ws.tmp0, ws.tmp1, ws.v32, ws.tmp2, B, 32);
        k_mirage_zc_rmsnorm(q, ws.tmp2, w_neck_norm, ws.s2_a, B * 32 * 32, 128, 1e-6f, true);
        k_mirage_dw_3x3(q, ws.s2_a, w_neck_dw, ws.s2_b, B, 32, 32, 32, 32, 128, 1, 1, false);
        pw_f16(ws.s2_b, w_neck_pw, ws.s2_a, B * 32 * 32, 128, 128);
        k_mirage_masked_residual(q, ws.tmp2, ws.s2_a, ws.v32, B * 32 * 32, 128);

        k_mirage_upsample2x_fuse(q, ws.tmp2, ws.det_feat, ws.v64, ws.d_grid, B, 64);
        q.memcpy(ws.det_feat, ws.d_grid, size_t(B) * 64 * 64 * 128 * sizeof(__half));

        for (const auto& blk : det_blks) {
            k_mirage_zc_rmsnorm(q, ws.det_feat, blk.norm, ws.s2_a, B * 64 * 64, 128, 1e-6f, true);
            k_mirage_dw_3x3(q, ws.s2_a, blk.dw, ws.s2_b, B, 64, 64, 64, 64, 128, 1, 1, false);
            pw_f16(ws.s2_b, blk.pw, ws.s2_a, B * 64 * 64, 128, 128);
            k_mirage_masked_residual(q, ws.det_feat, ws.s2_a, ws.v64, B * 64 * 64, 128);
        }

        k_mirage_zc_rmsnorm(q, ws.det_feat, w_final_norm, ws.det_norm, B * 64 * 64, 128, 1e-6f, true);
        pw_f16_to_f32(ws.det_norm, w_out_k, ws.det_out, B * 64 * 64, 128, 10);
    }

    void submit_mask_graph(BatchWs& ws) {
        auto& q = *q_ptr;
        const int B = ws.batch;

        pw_f16(ws.s4_act, w_edge, ws.s2_a, B * 128 * 128, 64, 128);
        k_mirage_upsample2x_fuse(q, ws.d_grid, ws.s2_a, ws.v128, ws.s2_b, B, 128);
        for (const auto& blk : proto_blks) {
            k_mirage_zc_rmsnorm(q, ws.s2_b, blk.norm, ws.s2_a, B * 128 * 128, 128, 1e-6f, true);
            k_mirage_dw_3x3(q, ws.s2_a, blk.dw, ws.u128_tmp, B, 128, 128, 128, 128, 128, 1, 1, false);
            pw_f16(ws.u128_tmp, blk.pw, ws.s2_a, B * 128 * 128, 128, 128);
            k_mirage_masked_residual(q, ws.s2_b, ws.s2_a, ws.v128, B * 128 * 128, 128);
        }
        k_mirage_zc_rmsnorm(q, ws.s2_b, w_proto_fn, ws.s2_a, B * 128 * 128, 128, 1e-6f, true);
        pw_f16_to_f32(ws.s2_a, w_protos_k, ws.protos, B * 128 * 128, 128, 32);

        for (const auto& blk : coef_blks) {
            k_mirage_zc_rmsnorm(q, ws.d_grid, blk.norm, ws.s2_a, B * 64 * 64, 128, 1e-6f, true);
            k_mirage_dw_3x3(q, ws.s2_a, blk.dw, ws.s2_b, B, 64, 64, 64, 64, 128, 1, 1, false);
            pw_f16(ws.s2_b, blk.pw, ws.s2_a, B * 64 * 64, 128, 128);
            k_mirage_masked_residual(q, ws.d_grid, ws.s2_a, ws.v64, B * 64 * 64, 128);
        }
        k_mirage_zc_rmsnorm(q, ws.d_grid, w_coef_fn, ws.s2_a, B * 64 * 64, 128, 1e-6f, true);
        pw_f16_to_f32(ws.s2_a, w_coef_k, ws.coefs, B * 64 * 64, 128, 32);
    }

    void run_detect(BatchWs& ws) {
        auto& q = *q_ptr;
        if (ws.det_graph.valid()) {
            q.ext_oneapi_graph(*ws.det_graph.exec);
            return;
        }
        if (!ws.det_graph_attempted) {
            ws.det_graph_attempted = true;
            submit_detect_graph(ws);
            q.wait();
            auto dev = q.get_device();
            if (dev.has(sycl::aspect::ext_oneapi_graph) || dev.has(sycl::aspect::ext_oneapi_limited_graph)) {
                try {
                    sycl_exp::command_graph cg(q.get_context(), dev);
                    cg.begin_recording(q);
                    submit_detect_graph(ws);
                    cg.end_recording(q);
                    ws.det_graph.exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(cg.finalize());
                } catch (...) {
                    ws.det_graph.reset();
                }
            }
            return;
        }
        submit_detect_graph(ws);
    }

    void run_masks(BatchWs& ws) {
        auto& q = *q_ptr;
        if (ws.mask_graph.valid()) {
            q.ext_oneapi_graph(*ws.mask_graph.exec);
            return;
        }
        if (!ws.mask_graph_attempted) {
            ws.mask_graph_attempted = true;
            submit_mask_graph(ws);
            q.wait();
            auto dev = q.get_device();
            if (dev.has(sycl::aspect::ext_oneapi_graph) || dev.has(sycl::aspect::ext_oneapi_limited_graph)) {
                try {
                    sycl_exp::command_graph cg(q.get_context(), dev);
                    cg.begin_recording(q);
                    submit_mask_graph(ws);
                    cg.end_recording(q);
                    ws.mask_graph.exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(cg.finalize());
                } catch (...) {
                    ws.mask_graph.reset();
                }
            }
            return;
        }
        submit_mask_graph(ws);
    }

    // Native GPU 8-Layer Autoregressive Scene-Graph Decoder for batch item `bi`
    void decode_scene_graph_gpu(
        BatchWs& ws, int bi, const MirageLetterboxCanvas& canvas,
        const DecodedDetections& det, const MirageDescribeOptions& opts,
        MirageVisionRecord& rec, double& decode_ms, int& out_tok_count)
    {
        if (!has_decoder || !dec_ws.allocated) return;
        auto t0 = std::chrono::steady_clock::now();
        auto& q = *q_ptr;

        const __half* lvl_bi = ws.level_acc + size_t(bi) * 256 * 512;
        const __half* dnorm_bi = ws.det_norm + size_t(bi) * 64 * 64 * 128;

        // 1. Build visual memory M = [256 coarse cells, K_obj + K_txt proposal slots]
        float h_v16[256];
        canvas.fill_valid_mask(16, h_v16);
        q.memcpy(dec_ws.d_v16, h_v16, 256 * sizeof(float));

        std::vector<MirageSlotDesc> descs;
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

        k_mirage_dec_build_cells(q, lvl_bi, w_dec_pe_table, dec_ws.d_mem);
        if (K > 0) {
            q.memcpy(dec_ws.d_slot_descs, descs.data(), size_t(K) * sizeof(MirageSlotDesc));
            k_mirage_dec_prep_slots(q, dnorm_bi, lvl_bi, dec_ws.d_v16, dec_ws.d_slot_descs, K,
                                    dec_ws.d_slot_f192, dec_ws.d_slot_ebar);
            pw_f16(dec_ws.d_slot_f192, w_dec_slot_proj, dec_ws.d_slot_pa, K, 192, 512);
            pw_f16(dec_ws.d_slot_ebar, w_dec_slot_pool, dec_ws.d_slot_pb, K, 512, 512);
            k_mirage_dec_finalize_slots(q, dec_ws.d_slot_pa, dec_ws.d_slot_pb, w_dec_slot_norm,
                                        w_dec_emb, dec_ws.d_slot_descs, K, dec_ws.d_mem + size_t(256) * 512);
        }

        // 2. Precompute Cross-Attention K_mem & V_mem for all 8 layers (+ MTP layer if enabled) ONCE
        for (int l = 0; l < 8; ++l) {
            pw_f16(dec_ws.d_mem, dec_layers[l].ca_k_proj, dec_ws.d_cross_k[l], M, 512, 384);
            k_mirage_dec_ca_knorm(q, dec_ws.d_cross_k[l], dec_layers[l].ca_k_norm, M);
            pw_f16(dec_ws.d_mem, dec_layers[l].ca_v_proj, dec_ws.d_cross_v[l], M, 512, 512);
        }
        const bool use_mtp = (opts.use_mtp && has_mtp);
        if (use_mtp) {
            pw_f16(dec_ws.d_mem, mtp_layer.ca_k_proj, dec_ws.d_mtp_cross_k, M, 512, 384);
            k_mirage_dec_ca_knorm(q, dec_ws.d_mtp_cross_k, mtp_layer.ca_k_norm, M);
            pw_f16(dec_ws.d_mem, mtp_layer.ca_v_proj, dec_ws.d_mtp_cross_v, M, 512, 512);
        }

        // 3. Build prompt: [BOS, lang] (with reasoning) OR [BOS, lang, <think>, </think>] (fast mode)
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
            k_mirage_dec_init_stream_engram(q, w_dec_emb, dec_engram[0].tbl, dec_engram[1].tbl,
                                            dec_ws.d_step_args,
                                            dec_ws.d_stream, dec_ws.d_eng_e0, dec_ws.d_eng_e1);
            for (int l = 0; l < 8; ++l) {
                const auto& dl = dec_layers[l];
                k_mirage_dec_mhc_pre(q, dec_ws.d_stream, dl.phi_pre_T, dl.b_pre, dl.a_pre, l,
                                     dec_ws.d_nx, dec_ws.d_u, dec_ws.d_x);
                if (l == 3 || l == 7) {
                    int si = (l == 3) ? 0 : 1;
                    const float* eng_e = (si == 0) ? dec_ws.d_eng_e0 : dec_ws.d_eng_e1;
                    k_mirage_dec_gemv_f16(q, dec_engram[si].key_proj_T, eng_e, dec_ws.d_eng_k, 512, 512);
                    k_mirage_dec_gemv_f16(q, dec_engram[si].val_proj_T, eng_e, dec_ws.d_eng_v0_cur, 512, 512);
                    k_mirage_dec_engram_apply(q, dec_ws.d_x, dec_ws.d_eng_k, dec_ws.d_eng_v0_cur,
                                              dec_ws.d_eng_v0_ring[si], dec_engram[si].taps, dec_ws.d_step_args);
                }
                // Self-Attention
                k_mirage_dec_zc_rmsnorm_f32(q, dec_ws.d_x, dl.norm0, dec_ws.d_h);
                k_mirage_dec_gemv_f16(q, dl.sa_qkvg_T, dec_ws.d_h, dec_ws.d_qkvg, 1120, 512);
                k_mirage_dec_sa_taps_rope_cache(q, dec_ws.d_qkvg, dec_ws.d_sa_ring[l],
                                                dl.q_taps, dl.k_taps, dl.v_taps,
                                                dl.sa_q_norm, dl.sa_k_norm,
                                                dec_ws.d_qrot, dec_ws.d_k_cache[l], dec_ws.d_v_cache[l], dec_ws.d_step_args);
                k_mirage_dec_sa_gqa(q, dec_ws.d_qrot, dec_ws.d_k_cache[l], dec_ws.d_v_cache[l],
                                    dec_ws.d_qkvg + 608, dec_ws.d_tmp512, dec_ws.d_step_args);
                k_mirage_dec_gemv_f16(q, dl.sa_out_T, dec_ws.d_tmp512, dec_ws.d_out512, 512, 512);
                k_mirage_dec_post_norm_gated_add(q, dec_ws.d_x, dec_ws.d_out512, dl.post_attn_norm, dl.attn_gate_sig);

                // Cross-Attention
                k_mirage_dec_zc_rmsnorm_f32(q, dec_ws.d_x, dl.cross_norm, dec_ws.d_h);
                k_mirage_dec_gemv_f16(q, dl.ca_qg_T, dec_ws.d_h, dec_ws.d_qkvg, 896, 512);
                k_mirage_dec_ca_attn(q, dec_ws.d_qkvg, dl.ca_q_norm, dec_ws.d_cross_k[l], dec_ws.d_cross_v[l],
                                     dec_ws.d_tmp512, dec_ws.d_step_args);
                k_mirage_dec_gemv_f16(q, dl.ca_out_T, dec_ws.d_tmp512, dec_ws.d_out512, 512, 512);
                k_mirage_dec_post_norm_gated_add(q, dec_ws.d_x, dec_ws.d_out512, dl.post_cross_norm, dl.cross_gate_sig);

                // Hadamard MLP
                k_mirage_dec_hadamard_mlp(q, dec_ws.d_x, dl.pre_hada_norm, dl.cond_v, dl.cond_u,
                                          dl.d1, dl.d2, dl.b2, dl.d3, dl.d4,
                                          dl.w1a, dl.w1b, dl.w2a, dl.w2b, dl.w3a, dl.w3b,
                                          w_dec_p1, w_dec_p2);

                // mHC Post + Sinkhorn
                k_mirage_dec_mhc_post(q, dec_ws.d_stream, dec_ws.d_nx, dec_ws.d_u, dec_ws.d_x,
                                      dl.phi_post_T, dl.b_post, dl.a_post,
                                      dl.phi_res_T, dl.b_res, dl.a_res, l);
            }
            k_mirage_dec_final_norm(q, dec_ws.d_stream, w_dec_final_norm, dec_ws.d_h);
            k_mirage_dec_lm_head_argmax(q, w_dec_emb, dec_ws.d_h, dec_ws.d_step_args,
                                        dec_ws.d_blk_vals, dec_ws.d_blk_idxs, dec_ws.d_next_tok);
        };

        auto run_one_token = [&](int tok0, int pos, bool need_next_tok) -> int {
            MirageDecStepArgs args{
                tok0,
                (pos >= 1) ? seq[pos - 1] : 0,
                (pos >= 2) ? seq[pos - 2] : 0,
                pos, M, n_obj, n_txt, 0
            };
            q.memcpy(dec_ws.d_step_args, &args, sizeof(MirageDecStepArgs));
            if (dec_ws.step_graph.valid()) {
                q.ext_oneapi_graph(*dec_ws.step_graph.exec);
            } else if (!dec_ws.step_graph_attempted) {
                dec_ws.step_graph_attempted = true;
                submit_dec_step_graph();
                q.wait();
                auto dev = q.get_device();
                if (dev.has(sycl::aspect::ext_oneapi_graph) || dev.has(sycl::aspect::ext_oneapi_limited_graph)) {
                    try {
                        sycl_exp::command_graph cg(q.get_context(), dev);
                        cg.begin_recording(q);
                        submit_dec_step_graph();
                        cg.end_recording(q);
                        dec_ws.step_graph.exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(cg.finalize());
                        fprintf(stderr, "[helios-mirage-sycl] Captured 8-layer decoder SYCL Graph successfully\n");
                    } catch (const std::exception& e) {
                        fprintf(stderr, "[helios-mirage-sycl] Decoder SYCL Graph capture fallback: %s\n", e.what());
                        dec_ws.step_graph.reset();
                    } catch (...) {
                        dec_ws.step_graph.reset();
                    }
                }
            } else {
                submit_dec_step_graph();
            }
            if (!need_next_tok) return -1;
            int next_tok = MIRAGE_TOK_EOS;
            q.memcpy(&next_tok, dec_ws.d_next_tok, sizeof(int)).wait();
            return next_tok;
        };

        auto submit_verify2_graph = [&]() {
            k_mirage_dec_init_stream_engram_2tok(q, w_dec_emb, dec_engram[0].tbl, dec_engram[1].tbl,
                                                 dec_ws.d_2tok_args,
                                                 dec_ws.d_stream, dec_ws.d_eng_e0, dec_ws.d_eng_e1);
            for (int l = 0; l < 8; ++l) {
                const auto& dl = dec_layers[l];
                k_mirage_dec_mhc_pre_2tok(q, dec_ws.d_stream, dl.phi_pre_T, dl.b_pre, dl.a_pre, l,
                                          dec_ws.d_nx, dec_ws.d_u, dec_ws.d_x);
                if (l == 3 || l == 7) {
                    int si = (l == 3) ? 0 : 1;
                    const float* eng_e = (si == 0) ? dec_ws.d_eng_e0 : dec_ws.d_eng_e1;
                    k_mirage_dec_gemv2_f16(q, dec_engram[si].key_proj_T, eng_e, dec_ws.d_eng_k, 512, 512);
                    k_mirage_dec_gemv2_f16(q, dec_engram[si].val_proj_T, eng_e, dec_ws.d_eng_v0_cur, 512, 512);
                    k_mirage_dec_engram_apply_2tok(q, dec_ws.d_x, dec_ws.d_eng_k, dec_ws.d_eng_v0_cur,
                                                   dec_ws.d_eng_v0_ring[si], dec_engram[si].taps, dec_ws.d_2tok_args);
                }
                k_mirage_dec_zc_rmsnorm_2tok(q, dec_ws.d_x, dl.norm0, dec_ws.d_h);
                k_mirage_dec_gemv2_f16(q, dl.sa_qkvg_T, dec_ws.d_h, dec_ws.d_qkvg, 1120, 512);
                k_mirage_dec_sa_taps_rope_cache_2tok(q, dec_ws.d_qkvg, dec_ws.d_sa_ring[l],
                                                     dl.q_taps, dl.k_taps, dl.v_taps, dl.sa_q_norm, dl.sa_k_norm,
                                                     dec_ws.d_qrot, dec_ws.d_k_cache[l], dec_ws.d_v_cache[l], dec_ws.d_2tok_args);
                k_mirage_dec_sa_gqa_2tok(q, dec_ws.d_qrot, dec_ws.d_k_cache[l], dec_ws.d_v_cache[l],
                                         dec_ws.d_qkvg, dec_ws.d_tmp512, dec_ws.d_2tok_args);
                k_mirage_dec_gemv2_f16(q, dl.sa_out_T, dec_ws.d_tmp512, dec_ws.d_out512, 512, 512);
                k_mirage_dec_post_norm_gated_add_2tok(q, dec_ws.d_x, dec_ws.d_out512, dl.post_attn_norm, dl.attn_gate_sig);

                k_mirage_dec_zc_rmsnorm_2tok(q, dec_ws.d_x, dl.cross_norm, dec_ws.d_h);
                k_mirage_dec_gemv2_f16(q, dl.ca_qg_T, dec_ws.d_h, dec_ws.d_qkvg, 896, 512);
                k_mirage_dec_ca_attn_2tok(q, dec_ws.d_qkvg, dl.ca_q_norm, dec_ws.d_cross_k[l], dec_ws.d_cross_v[l],
                                          dec_ws.d_tmp512, dec_ws.d_2tok_args);
                k_mirage_dec_gemv2_f16(q, dl.ca_out_T, dec_ws.d_tmp512, dec_ws.d_out512, 512, 512);
                k_mirage_dec_post_norm_gated_add_2tok(q, dec_ws.d_x, dec_ws.d_out512, dl.post_cross_norm, dl.cross_gate_sig);

                k_mirage_dec_hadamard_mlp_2tok(q, dec_ws.d_x, dl.pre_hada_norm, dl.cond_v, dl.cond_u,
                                               dl.d1, dl.d2, dl.b2, dl.d3, dl.d4,
                                               dl.w1a, dl.w1b, dl.w2a, dl.w2b, dl.w3a, dl.w3b,
                                               w_dec_p1, w_dec_p2);
                k_mirage_dec_mhc_post_2tok(q, dec_ws.d_stream, dec_ws.d_nx, dec_ws.d_u, dec_ws.d_x,
                                           dl.phi_post_T, dl.b_post, dl.a_post,
                                           dl.phi_res_T, dl.b_res, dl.a_res, l);
            }
            k_mirage_dec_final_norm_2tok(q, dec_ws.d_stream, w_dec_final_norm, dec_ws.d_h);
            k_mirage_dec_lm_head_argmax_2tok(q, w_dec_emb, dec_ws.d_h, dec_ws.d_2tok_args,
                                             dec_ws.d_blk_vals, dec_ws.d_blk_idxs, dec_ws.d_next_tok);
        };

        auto submit_mtp_step_graph = [&]() {
            k_mirage_mtp_combine_prep(q, dec_ws.d_h, w_dec_emb, w_mtp_emb_norm,
                                      dec_ws.d_mtp_args, dec_ws.d_mtp_dec_args, dec_ws.d_mtp_cat);
            k_mirage_dec_gemv_f16(q, w_mtp_combine_T, dec_ws.d_mtp_cat, dec_ws.d_mtp_x, 512, 1024);

            k_mirage_dec_zc_rmsnorm_f32(q, dec_ws.d_mtp_x, mtp_layer.norm0, dec_ws.d_mtp_h);
            k_mirage_dec_gemv_f16(q, mtp_layer.sa_qkvg_T, dec_ws.d_mtp_h, dec_ws.d_mtp_qkvg, 1120, 512);
            k_mirage_dec_sa_taps_rope_cache(q, dec_ws.d_mtp_qkvg, dec_ws.d_mtp_sa_ring,
                                            mtp_layer.q_taps, mtp_layer.k_taps, mtp_layer.v_taps,
                                            mtp_layer.sa_q_norm, mtp_layer.sa_k_norm,
                                            dec_ws.d_mtp_qrot, dec_ws.d_mtp_k_cache, dec_ws.d_mtp_v_cache,
                                            dec_ws.d_mtp_dec_args);
            k_mirage_dec_sa_gqa(q, dec_ws.d_mtp_qrot, dec_ws.d_mtp_k_cache, dec_ws.d_mtp_v_cache,
                                dec_ws.d_mtp_qkvg + 608, dec_ws.d_mtp_tmp512, dec_ws.d_mtp_dec_args);
            k_mirage_dec_gemv_f16(q, mtp_layer.sa_out_T, dec_ws.d_mtp_tmp512, dec_ws.d_mtp_out512, 512, 512);
            k_mirage_dec_post_norm_gated_add(q, dec_ws.d_mtp_x, dec_ws.d_mtp_out512, mtp_layer.post_attn_norm, mtp_layer.attn_gate_sig);

            k_mirage_dec_zc_rmsnorm_f32(q, dec_ws.d_mtp_x, mtp_layer.cross_norm, dec_ws.d_mtp_h);
            k_mirage_dec_gemv_f16(q, mtp_layer.ca_qg_T, dec_ws.d_mtp_h, dec_ws.d_mtp_qkvg, 896, 512);
            k_mirage_dec_ca_attn(q, dec_ws.d_mtp_qkvg, mtp_layer.ca_q_norm, dec_ws.d_mtp_cross_k, dec_ws.d_mtp_cross_v,
                                 dec_ws.d_mtp_tmp512, dec_ws.d_mtp_dec_args);
            k_mirage_dec_gemv_f16(q, mtp_layer.ca_out_T, dec_ws.d_mtp_tmp512, dec_ws.d_mtp_out512, 512, 512);
            k_mirage_dec_post_norm_gated_add(q, dec_ws.d_mtp_x, dec_ws.d_mtp_out512, mtp_layer.post_cross_norm, mtp_layer.cross_gate_sig);

            k_mirage_dec_hadamard_mlp(q, dec_ws.d_mtp_x, mtp_layer.pre_hada_norm, mtp_layer.cond_v, mtp_layer.cond_u,
                                      mtp_layer.d1, mtp_layer.d2, mtp_layer.b2, mtp_layer.d3, mtp_layer.d4,
                                      mtp_layer.w1a, mtp_layer.w1b, mtp_layer.w2a, mtp_layer.w2b, mtp_layer.w3a, mtp_layer.w3b,
                                      w_dec_p1, w_dec_p2);

            k_mirage_dec_zc_rmsnorm_f32(q, dec_ws.d_mtp_x, w_mtp_final_norm, dec_ws.d_mtp_h);
            k_mirage_dec_lm_head_argmax(q, w_dec_emb, dec_ws.d_mtp_h, dec_ws.d_mtp_dec_args,
                                        dec_ws.d_mtp_blk_vals, dec_ws.d_mtp_blk_idxs, dec_ws.d_mtp_next_tok);
        };

        auto run_mtp_step = [&](int h_slot, int tok, int mtp_pos, bool read_draft) -> int {
            MirageMtpStepArgs margs{h_slot, tok, mtp_pos, M, n_obj, n_txt, 0, 0};
            q.memcpy(dec_ws.d_mtp_args, &margs, sizeof(MirageMtpStepArgs));
            if (dec_ws.mtp_graph.valid()) {
                q.ext_oneapi_graph(*dec_ws.mtp_graph.exec);
            } else if (!dec_ws.mtp_graph_attempted) {
                dec_ws.mtp_graph_attempted = true;
                submit_mtp_step_graph();
                q.wait();
                auto dev = q.get_device();
                if (dev.has(sycl::aspect::ext_oneapi_graph) || dev.has(sycl::aspect::ext_oneapi_limited_graph)) {
                    try {
                        sycl_exp::command_graph cg(q.get_context(), dev);
                        cg.begin_recording(q);
                        submit_mtp_step_graph();
                        cg.end_recording(q);
                        dec_ws.mtp_graph.exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(cg.finalize());
                        fprintf(stderr, "[helios-mirage-sycl] Captured 1-layer MTP SYCL Graph successfully\n");
                    } catch (...) { dec_ws.mtp_graph.reset(); }
                }
            } else {
                submit_mtp_step_graph();
            }
            if (!read_draft) return -1;
            int dt = MIRAGE_TOK_EOS;
            q.memcpy(&dt, dec_ws.d_mtp_next_tok, sizeof(int)).wait();
            return dt;
        };

        auto run_two_tokens = [&](int tok_a, int tok_b, int pos, int out2[2]) {
            MirageDec2TokArgs a2{
                tok_a, tok_b,
                (pos >= 1) ? seq[pos - 1] : 0,
                (pos >= 2) ? seq[pos - 2] : 0,
                pos, M, n_obj, n_txt
            };
            q.memcpy(dec_ws.d_2tok_args, &a2, sizeof(MirageDec2TokArgs));
            if (dec_ws.verify2_graph.valid()) {
                q.ext_oneapi_graph(*dec_ws.verify2_graph.exec);
            } else if (!dec_ws.verify2_graph_attempted) {
                dec_ws.verify2_graph_attempted = true;
                submit_verify2_graph();
                q.wait();
                auto dev = q.get_device();
                if (dev.has(sycl::aspect::ext_oneapi_graph) || dev.has(sycl::aspect::ext_oneapi_limited_graph)) {
                    try {
                        sycl_exp::command_graph cg(q.get_context(), dev);
                        cg.begin_recording(q);
                        submit_verify2_graph();
                        cg.end_recording(q);
                        dec_ws.verify2_graph.exec = std::make_unique<sycl_exp::command_graph<sycl_exp::graph_state::executable>>(cg.finalize());
                        fprintf(stderr, "[helios-mirage-sycl] Captured 2-token MTP Verify SYCL Graph successfully\n");
                    } catch (...) { dec_ws.verify2_graph.reset(); }
                }
            } else {
                submit_verify2_graph();
            }
            q.memcpy(out2, dec_ws.d_next_tok, 2 * sizeof(int)).wait();
        };

        int next_tok = MIRAGE_TOK_EOS;
        for (size_t pi = 0; pi < prompt.size(); ++pi) {
            int pos = int(seq.size());
            if (use_mtp && pi > 0) {
                // Advance MTP with previous main hidden state d_h[0] and current prompt token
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
                    // Speculative ACCEPT: emit drafted token too!
                    seq.push_back(draft_tok);
                    ++gen_toks;
                    next_tok = pred2[1];
                    if (next_tok == MIRAGE_TOK_EOS || gen_toks >= max_steps) break;
                    (void)run_mtp_step(0, draft_tok, pos, false);
                    draft_tok = run_mtp_step(1, next_tok, pos + 1, true);
                } else {
                    // Speculative REJECT: keep main model's pred2[0], draft next from pos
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

    // Native GPU Instant Zero-Shot `name_head` Slot Classifier (< 0.2 ms!)
    void run_fast_name_head_gpu(
        BatchWs& ws, int bi, const MirageLetterboxCanvas& canvas,
        const DecodedDetections& det, const MirageDescribeOptions& opts,
        std::vector<MirageObject>& objs)
    {
        if (!has_name_head || !dec_ws.allocated || det.obj_centers.empty()) return;
        auto& q = *q_ptr;
        int K = std::min(int(det.obj_centers.size()), 64);
        std::vector<MirageSlotDesc> descs;
        descs.reserve(K);
        for (int i = 0; i < K; ++i) {
            descs.push_back({det.obj_centers[i].first, det.obj_centers[i].second, MIRAGE_OBJ_SLOT_BASE + i,
                             det.obj_cboxes[i][0], det.obj_cboxes[i][1], det.obj_cboxes[i][2], det.obj_cboxes[i][3]});
        }
        float h_v16[256];
        canvas.fill_valid_mask(16, h_v16);
        const __half* lvl_bi   = ws.level_acc + size_t(bi) * 256 * 512;
        const __half* dnorm_bi = ws.det_norm  + size_t(bi) * 64 * 64 * 128;
        q.memcpy(dec_ws.d_v16, h_v16, 256 * sizeof(float));
        q.memcpy(dec_ws.d_slot_descs, descs.data(), size_t(K) * sizeof(MirageSlotDesc));
        k_mirage_dec_prep_slots(q, dnorm_bi, lvl_bi, dec_ws.d_v16, dec_ws.d_slot_descs, K,
                                dec_ws.d_slot_f192, dec_ws.d_slot_ebar);
        pw_f16_to_f32(dec_ws.d_slot_ebar, w_name_head, dec_ws.d_name_proj, K, 512, 512);
        std::vector<float> h_proj(size_t(K) * 512);
        q.memcpy(h_proj.data(), dec_ws.d_name_proj, h_proj.size() * sizeof(float)).wait();
        name_matcher.score_and_filter(h_proj.data(), K, opts, objs);
    }

    // Native GPU Batched CTC Latin OCR Reader (`reader/*`, 30 tensors, pure FP32)
    void ensure_ocr_ws(int need_n) {
        if (need_n <= ocr_ws.cap) return;
        auto& q = *q_ptr;
        auto ff = [&](auto*& p) { if (p) { sycl::free(p, q); p = nullptr; } };
        ff(ocr_ws.in_rgb); ff(ocr_ws.logits);
        ff(ocr_ws.buf_a); ff(ocr_ws.buf_b); ff(ocr_ws.seq); ff(ocr_ws.up); ff(ocr_ws.out_ids);
        int cap = std::max(need_n, std::max(16, ocr_ws.cap * 2));
        ocr_ws.in_rgb  = sycl::malloc_device<float>(size_t(cap) * 48 * 320 * 3, q);
        ocr_ws.buf_a   = sycl::malloc_device<float>(size_t(cap) * 24 * 160 * 32, q);
        ocr_ws.buf_b   = sycl::malloc_device<float>(size_t(cap) * 24 * 160 * 32, q);
        ocr_ws.seq     = sycl::malloc_device<float>(size_t(cap) * 80 * 384, q);
        ocr_ws.up      = sycl::malloc_device<float>(size_t(cap) * 80 * 768, q);
        ocr_ws.logits  = sycl::malloc_device<float>(size_t(cap) * 80 * 307, q);
        ocr_ws.out_ids = sycl::malloc_device<int>(size_t(cap) * 80, q);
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

        auto& q = *q_ptr;
        ensure_ocr_ws(N);
        q.memcpy(ocr_ws.in_rgb, h_wins.data(), h_wins.size() * sizeof(float));

        k_mirage_ocr_rgb_3x3_norm_silu_f32(q, ocr_ws.in_rgb, w_r_w0, w_r_sn0, ocr_ws.buf_a, N, 48, 320, 24, 160, 32, 1e-6f);
        k_mirage_ocr_dw_3x3_f32(q, ocr_ws.buf_a, w_r_dw0, ocr_ws.buf_b, N, 24, 160, 12, 80, 32, 2, 2);
        pw_f32(ocr_ws.buf_b, w_r_pw0, ocr_ws.buf_a, N * 12 * 80, 32, 64);
        k_mirage_ocr_zc_rmsnorm_f32(q, ocr_ws.buf_a, w_r_sn1, ocr_ws.buf_b, N * 12 * 80, 64, 1e-6f, true);

        k_mirage_ocr_dw_3x3_f32(q, ocr_ws.buf_b, w_r_dw1, ocr_ws.buf_a, N, 12, 80, 6, 80, 64, 2, 1);
        pw_f32(ocr_ws.buf_a, w_r_pw1, ocr_ws.buf_b, N * 6 * 80, 64, 128);
        k_mirage_ocr_zc_rmsnorm_f32(q, ocr_ws.buf_b, w_r_sn2, ocr_ws.buf_a, N * 6 * 80, 128, 1e-6f, true);

        k_mirage_ocr_dw_3x3_f32(q, ocr_ws.buf_a, w_r_dw2, ocr_ws.buf_b, N, 6, 80, 3, 80, 128, 2, 1);
        pw_f32(ocr_ws.buf_b, w_r_pw2, ocr_ws.buf_a, N * 3 * 80, 128, 384);
        k_mirage_ocr_zc_rmsnorm_f32(q, ocr_ws.buf_a, w_r_sn3, ocr_ws.buf_b, N * 3 * 80, 384, 1e-6f, true);

        k_mirage_ocr_pool_h3(q, ocr_ws.buf_b, ocr_ws.seq, N);
        for (const auto& blk : r_blks) {
            k_mirage_ocr_zc_rmsnorm_f32(q, ocr_ws.seq, blk.norm, ocr_ws.buf_a, N * 80, 384, 1e-6f, false);
            k_mirage_ocr_dw1d_5(q, ocr_ws.buf_a, blk.mix, ocr_ws.buf_b, N);
            pw_f32(ocr_ws.buf_b, blk.up, ocr_ws.up, N * 80, 384, 768);
            k_mirage_ocr_swiglu(q, ocr_ws.up, ocr_ws.buf_a, N);
            pw_f32(ocr_ws.buf_a, blk.down, ocr_ws.buf_b, N * 80, 384, 384);
            k_mirage_ocr_add(q, ocr_ws.seq, ocr_ws.buf_b, size_t(N) * 80 * 384);
        }
        k_mirage_ocr_zc_rmsnorm_f32(q, ocr_ws.seq, w_r_fn, ocr_ws.buf_a, N * 80, 384, 1e-6f, false);
        pw_f32(ocr_ws.buf_a, w_r_out_k, ocr_ws.logits, N * 80, 384, 307);
        k_mirage_ocr_ctc_argmax(q, ocr_ws.logits, w_r_out_b, ocr_ws.out_ids, N * 80);

        std::vector<int> h_ids(size_t(N) * 80);
        q.memcpy(h_ids.data(), ocr_ws.out_ids, h_ids.size() * sizeof(int)).wait();

        // Group frames back per (batch_idx, text_idx) and CTC-collapse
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

        auto& q = *q_ptr;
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
            q.memcpy(ws.d_raw_u8, imgs[bi].data.data(), imgs[bi].data.size());
            k_mirage_letterbox_u8_to_f32(q, ws.d_raw_u8, ws.in_rgb + size_t(bi) * 512 * 512 * 3,
                imgs[bi].width, imgs[bi].height, canvases[bi].resized_w, canvases[bi].resized_h,
                canvases[bi].pad_x, canvases[bi].pad_y, 512);
        }
        q.memcpy(ws.v32, ws.h_v32.data(), ws.h_v32.size() * sizeof(float));
        q.memcpy(ws.v64, ws.h_v64.data(), ws.h_v64.size() * sizeof(float));
        if (opts.include_masks) q.memcpy(ws.v128, ws.h_v128.data(), ws.h_v128.size() * sizeof(float));
        q.wait();
        double pre_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

        auto t1 = std::chrono::steady_clock::now();
        run_detect(ws);
        q.memcpy(ws.h_det_out.data(), ws.det_out, ws.h_det_out.size() * sizeof(float));
        q.wait();
        double det_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();

        double mask_ms = 0.0;
        if (opts.include_masks) {
            auto t2 = std::chrono::steady_clock::now();
            run_masks(ws);
            q.memcpy(ws.h_protos.data(), ws.protos, ws.h_protos.size() * sizeof(float));
            q.memcpy(ws.h_coefs.data(),  ws.coefs,  ws.h_coefs.size()  * sizeof(float));
            q.wait();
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
            out[bi].objects = std::move(decoded[bi].objects);
            out[bi].text = std::move(decoded[bi].raw_texts);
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
            out[bi].timing = {per_pre, per_det, per_mask, scene_ms, scene_toks, per_post, per_ocr, per_tot, 1000.0 / std::max(per_tot, 0.001)};
        }
        return out;
    }

    MirageVisionRecord process_image(const MirageRgbImage& img, const MirageDescribeOptions& opts) {
        std::vector<MirageRgbImage> v = {img};
        return process_batch(v, opts)[0];
    }

    void run_benchmark(const MirageRgbImage& img, int frames = 10) {
        fprintf(stderr, "==========================================================================\n");
        fprintf(stderr, "HELIOS NATIVE SYCL (Xe3 XMX) — CACTUS MIRAGE 51.3M BENCHMARK (IMAGES/SEC)\n");
        fprintf(stderr, "==========================================================================\n");
        MirageDescribeOptions opts_fast; opts_fast.include_masks = false; opts_fast.include_ocr = false;
        MirageDescribeOptions opts_mask; opts_mask.include_masks = true;  opts_mask.include_ocr = false;
        MirageDescribeOptions opts_full; opts_full.include_masks = true;  opts_full.include_ocr = true;

        auto bench_mode = [&](const char* label, int B, const MirageDescribeOptions& opts, int reps) {
            std::vector<MirageRgbImage> batch(B, img);
            (void)process_batch(batch, opts); // warmup + graph capture
            auto t0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) (void)process_batch(batch, opts);
            double e2e_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count() / double(reps * B);

            // Pure GPU throughput (pre-uploaded canvas, apples-to-apples with mirage-vk bench)
            BatchWs& ws = get_ws(B);
            auto tg0 = std::chrono::steady_clock::now();
            for (int r = 0; r < reps; ++r) {
                run_detect(ws);
                if (opts.include_masks) run_masks(ws);
                q_ptr->wait();
            }
            double gpu_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - tg0).count() / double(reps * B);
            fprintf(stderr, "  %-34s : E2E %5.2f ms (%6.2f img/s) | GPU %5.2f ms (%6.2f img/s)%s\n",
                    label, e2e_ms, 1000.0 / e2e_ms, gpu_ms, 1000.0 / gpu_ms,
                    ws.det_graph.valid() ? " [graph]" : "");
        };

        bench_mode("Single-stream (B=1) Detect-only",     1,  opts_fast, frames);
        bench_mode("Single-stream (B=1) Detect+Masks",    1,  opts_mask, frames);
        bench_mode("Multi-cam Batch B=4 (Detect+Masks)",  4,  opts_mask, 4);
        bench_mode("Multi-cam Batch B=4 (Detect-only)",   4,  opts_fast, 5);
        bench_mode("Multi-cam Batch B=8 (Detect-only)",   8,  opts_fast, 5);
        bench_mode("Multi-cam Batch B=12 (Detect-only)", 12,  opts_fast, 4);

        (void)process_image(img, opts_full); // warmup GPU OCR workspace + oneMKL SGEMM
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
        MirageDescribeOptions opts_nh;
        opts_nh.include_masks = true; opts_nh.include_ocr = false; opts_nh.fast_names = true;
        (void)process_image(img, opts_nh); // warmup oneMKL name_head
        auto rec_nh = process_image(img, opts_nh);
        fprintf(stderr, "  GPU name_head (B=1, zero-decode)   : E2E %5.2f ms (name_head %.2f ms) | top0=\"%s\" (cos=%.2f)\n",
                rec_nh.timing.total_ms, rec_nh.timing.scene_decode_ms,
                rec_nh.objects.empty() ? "-" : rec_nh.objects[0].name.c_str(),
                rec_nh.objects.empty() ? 0.0f : rec_nh.objects[0].label_score);
        for (int use_mtp_flag : {0, 1}) {
            MirageDescribeOptions opts_scene;
            opts_scene.include_masks = true; opts_scene.include_ocr = false; opts_scene.include_scene = true;
            opts_scene.include_reasoning = true; opts_scene.use_mtp = (use_mtp_flag != 0);
            opts_scene.max_scene_tokens = 360;
            (void)process_image(img, opts_scene); // warmup + capture graphs
            auto rec_scene = process_image(img, opts_scene);
            fprintf(stderr, "  Scene-Graph (think, MTP=%d)         : E2E %6.1f ms (decode %6.1f ms / %d toks = %6.1f tok/s)\n",
                    use_mtp_flag, rec_scene.timing.total_ms, rec_scene.timing.scene_decode_ms, rec_scene.timing.scene_tokens,
                    rec_scene.timing.scene_tokens * 1000.0 / std::max(rec_scene.timing.scene_decode_ms, 0.001));
            if (use_mtp_flag == 1) {
                fprintf(stderr, "    objects=%zu regions=%zu relations=%zu events=%zu\n",
                        rec_scene.objects.size(), rec_scene.regions.size(), rec_scene.relations.size(), rec_scene.events.size());
                for (size_t i = 0; i < std::min<size_t>(4, rec_scene.objects.size()); ++i) {
                    const auto& o = rec_scene.objects[i];
                    fprintf(stderr, "    E%d %-14s @%-14s score=%.3f\n", o.id, o.name.c_str(), o.position.c_str(), o.score);
                }
                for (const auto& rel : rec_scene.relations) {
                    fprintf(stderr, "    R E%d --%s--> E%d\n", rel.subject, rel.predicate.c_str(), rel.object);
                }
            }
        }
        fprintf(stderr, "==========================================================================\n");
    }
};

} // namespace mirage
} // namespace halo
