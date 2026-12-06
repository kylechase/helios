#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include <rocblas/rocblas.h>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <algorithm>
#include "gguf.hpp"

#define STB_IMAGE_IMPLEMENTATION
#define STBI_ONLY_PNG
#define STBI_ONLY_JPEG
#define STBI_ONLY_BMP
#include "stb_image.h"

namespace halo {

// ============================================================================
// Vision Transformer HIP Kernels for Qwen4-VL (qwen3vl_merger: D=1152, H=16, d=72, L=27)
// ============================================================================

__global__ void k_vit_bf16_to_fp16(const uint16_t* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        uint32_t u = uint32_t(src[i]) << 16;
        float f;
        memcpy(&f, &u, 4);
        dst[i] = __float2half(f);
    }
}

__global__ void k_vit_f32_to_fp16(const float* __restrict__ src, __half* __restrict__ dst, size_t n) {
    size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void k_vit_add_bias_pos(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pos_emb, int N, int D) {
    int p = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        size_t idx = size_t(p) * D + d;
        x[idx] += bias[d] + pos_emb[idx];
    }
}

__global__ void k_vit_layernorm_fp16(
    const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b,
    __half* __restrict__ out_fp16, float* __restrict__ out_f32, int D, float eps)
{
    int p = blockIdx.x, tid = threadIdx.x;
    const float* xr = x + size_t(p) * D;
    __shared__ float sm[8];
    int wave = tid >> 5, lane = tid & 31;

    float sum = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) sum += xr[d];
    for (int off = 16; off > 0; off >>= 1) sum += __shfl_down(sum, off, 32);
    if (lane == 0) sm[wave] = sum;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        sm[0] = tot / float(D);
    }
    __syncthreads();
    float mean = sm[0];

    float var = 0.0f;
    for (int d = tid; d < D; d += blockDim.x) { float v = xr[d] - mean; var += v * v; }
    for (int off = 16; off > 0; off >>= 1) var += __shfl_down(var, off, 32);
    if (lane == 0) sm[wave] = var;
    __syncthreads();
    if (tid == 0) {
        float tot = 0.0f; for (int i = 0; i < (blockDim.x >> 5); ++i) tot += sm[i];
        sm[0] = rsqrtf(tot / float(D) + eps);
    }
    __syncthreads();
    float inv_std = sm[0];

    __half* oh = out_fp16 ? (out_fp16 + size_t(p) * D) : nullptr;
    float*  of = out_f32  ? (out_f32  + size_t(p) * D) : nullptr;
    for (int d = tid; d < D; d += blockDim.x) {
        float y = (xr[d] - mean) * inv_std * w[d] + b[d];
        if (oh) oh[d] = __float2half(y);
        if (of) of[d] = y;
    }
}

__global__ void k_vit_add_bias_and_mrope_fp16(
    const float* __restrict__ qkv, const float* __restrict__ bias,
    const int32_t* __restrict__ pos_y, const int32_t* __restrict__ pos_x,
    __half* __restrict__ q_out, __half* __restrict__ k_out, __half* __restrict__ v_out,
    int n_pos, int n_head, int d_head)
{
    int p = blockIdx.x, h = blockIdx.y;
    int D = n_head * d_head; // 1152
    int half_d = d_head >> 1; // 36
    int sec = half_d >> 1;    // 18
    int k = threadIdx.x;      // 0..35
    if (k >= half_d) return;

    const float* base = qkv + size_t(p) * (3 * D);
    int h_off = h * d_head;
    float q0 = base[h_off + k]          + bias[h_off + k];
    float q1 = base[h_off + k + half_d] + bias[h_off + k + half_d];
    float k0 = base[D + h_off + k]          + bias[D + h_off + k];
    float k1 = base[D + h_off + k + half_d] + bias[D + h_off + k + half_d];
    float v0 = base[2 * D + h_off + k]          + bias[2 * D + h_off + k];
    float v1 = base[2 * D + h_off + k + half_d] + bias[2 * D + h_off + k + half_d];

    int coord = (k < sec) ? pos_y[p] : pos_x[p];
    int p_idx = (k < sec) ? k : (k - sec);
    float theta = float(coord) * powf(10000.0f, -float(p_idx) / float(sec));
    float ct = cosf(theta), st = sinf(theta);
    float q_scale = rsqrtf(float(d_head));

    // Output layout [h, n_pos, d_head] FP16 for RDNA 3.5 WMMA batched GEMM attention!
    size_t dst_off = (size_t(h) * n_pos + p) * d_head;
    q_out[dst_off + k]          = __float2half((q0 * ct - q1 * st) * q_scale);
    q_out[dst_off + k + half_d] = __float2half((q0 * st + q1 * ct) * q_scale);
    k_out[dst_off + k]          = __float2half(k0 * ct - k1 * st);
    k_out[dst_off + k + half_d] = __float2half(k0 * st + k1 * ct);
    v_out[dst_off + k]          = __float2half(v0);
    v_out[dst_off + k + half_d] = __float2half(v1);
}

// Fast fused row-softmax: FP32 scores [H, N, N] -> FP16 probs [H, N, N]
__global__ void k_vit_softmax_fp16(
    float* __restrict__ scores, __half* __restrict__ probs_fp16, int n_pos)
{
    int qp = blockIdx.x, h = blockIdx.y;
    int tid = threadIdx.x;
    int wave = tid >> 5, lane = tid & 31;
    __shared__ float sm[8];

    size_t row_off = (size_t(h) * n_pos + qp) * n_pos;
    float* row = scores + row_off;
    __half* dst = probs_fp16 + row_off;

    float lmax = -1e30f;
    for (int kp = tid; kp < n_pos; kp += blockDim.x) {
        lmax = fmaxf(lmax, row[kp]);
    }
    for (int off = 16; off > 0; off >>= 1) lmax = fmaxf(lmax, __shfl_down(lmax, off, 32));
    if (lane == 0) sm[wave] = lmax;
    __syncthreads();
    if (tid == 0) {
        float gmax = -1e30f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) gmax = fmaxf(gmax, sm[i]);
        sm[0] = gmax;
    }
    __syncthreads();
    float rmax = sm[0];

    float lsum = 0.0f;
    for (int kp = tid; kp < n_pos; kp += blockDim.x) {
        float e = expf(row[kp] - rmax);
        row[kp] = e;
        lsum += e;
    }
    for (int off = 16; off > 0; off >>= 1) lsum += __shfl_down(lsum, off, 32);
    if (lane == 0) sm[wave] = lsum;
    __syncthreads();
    if (tid == 0) {
        float gsum = 0.0f;
        for (int i = 0; i < (blockDim.x >> 5); ++i) gsum += sm[i];
        sm[0] = 1.0f / (gsum + 1e-12f);
    }
    __syncthreads();
    float inv_sum = sm[0];

    for (int kp = tid; kp < n_pos; kp += blockDim.x) {
        dst[kp] = __float2half(row[kp] * inv_sum);
    }
}

// Transpose [H, N, d_head] FP16 -> [N, H * d_head] FP16
__global__ void k_vit_transpose_heads_fp16(
    const __half* __restrict__ in_h, __half* __restrict__ out_fp16,
    int n_pos, int n_head, int d_head)
{
    int qp = blockIdx.x, h = blockIdx.y;
    int k = threadIdx.x;
    if (k < d_head) {
        out_fp16[size_t(qp) * (n_head * d_head) + h * d_head + k] =
            in_h[(size_t(h) * n_pos + qp) * d_head + k];
    }
}

__global__ void k_vit_add_bias_res(float* __restrict__ res, const float* __restrict__ y, const float* __restrict__ bias, int N, int D) {
    int p = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        size_t idx = size_t(p) * D + d;
        res[idx] += y[idx] + bias[d];
    }
}

__global__ void k_vit_add_bias_gelu_fp16(const float* __restrict__ y, const float* __restrict__ bias, __half* __restrict__ out_fp16, int N, int D) {
    int p = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        size_t idx = size_t(p) * D + d;
        float x = y[idx] + bias[d];
        // Exact GELU: 0.5 * x * (1 + erf(x / sqrt(2)))
        float g = 0.5f * x * (1.0f + erff(x * 0.7071067811865475f));
        out_fp16[idx] = __float2half(g);
    }
}

__global__ void k_vit_add_bias_f32(float* __restrict__ y, const float* __restrict__ bias, int N, int D) {
    int p = blockIdx.x;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        y[size_t(p) * D + d] += bias[d];
    }
}

// ============================================================================
// Base64 Decoder + Qwen4-VL Vision Encoder (mmproj-BF16.gguf)
// ============================================================================
inline std::vector<uint8_t> base64_decode(const std::string& in) {
    static int8_t T[256];
    static bool init = false;
    if (!init) {
        memset(T, -1, sizeof(T));
        for (int i = 0; i < 26; ++i) { T['A' + i] = i; T['a' + i] = 26 + i; }
        for (int i = 0; i < 10; ++i) T['0' + i] = 52 + i;
        T['+'] = 62; T['/'] = 63;
        init = true;
    }
    std::vector<uint8_t> out;
    out.reserve(in.size() * 3 / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c == '=') break;
        int8_t d = T[c];
        if (d < 0) continue;
        val = (val << 6) + d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(uint8_t((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

struct VisionLayer {
    const float* ln1_w = nullptr, *ln1_b = nullptr;
    __half* qkv_w = nullptr;
    const float* qkv_b = nullptr;
    __half* out_w = nullptr;
    const float* out_b = nullptr;
    const float* ln2_w = nullptr, *ln2_b = nullptr;
    __half* up_w = nullptr;
    const float* up_b = nullptr;
    __half* down_w = nullptr;
    const float* down_b = nullptr;
};

struct Qwen4VisionEncoder {
    bool loaded = false;
    GGUFFile gguf;
    int patch_size = 16;
    int merge_size = 2;
    int n_embd = 1152;
    int n_ff = 4304;
    int n_head = 16;
    int d_head = 72;
    int n_layer = 27;
    int proj_dim = 2048;
    int pos_grid = 48; // sqrt(2304)
    float eps = 1e-6f;
    float img_mean[3] = {0.5f, 0.5f, 0.5f};
    float img_std[3]  = {0.5f, 0.5f, 0.5f};

    std::vector<void*> gpu_allocs;
    __half* d_patch_w = nullptr; // [1152, 768] FP16 (w0 + w1 summed!)
    const float* d_patch_b = nullptr;
    std::vector<float> h_pos_embd; // [48*48, 1152] F32 on host for fast bilinear resize!
    std::vector<VisionLayer> layers;
    const float* d_post_ln_w = nullptr, *d_post_ln_b = nullptr;
    __half* d_mm0_w = nullptr;
    const float* d_mm0_b = nullptr;
    __half* d_mm2_w = nullptr;
    const float* d_mm2_b = nullptr;

    // Persistent GPU scratch buffers (eliminates 12x hipMalloc/hipFree stalls per image!)
    int cap_pos = 0;
    int cap_out_toks = 0;
    float *s_patches_f = nullptr, *s_pos = nullptr, *s_x = nullptr, *s_buf = nullptr;
    float *s_scores = nullptr, *s_out_f = nullptr;
    __half *s_qh = nullptr, *s_kh = nullptr, *s_vh = nullptr, *s_probs_h = nullptr, *s_attn_h = nullptr;
    __half *s_in_h = nullptr, *s_mid_h = nullptr;
    int32_t *s_py = nullptr, *s_px = nullptr;

    void free_scratch() {
        auto hf = [](auto*& p) { if (p) { (void)hipFree(p); p = nullptr; } };
        hf(s_patches_f); hf(s_pos); hf(s_x); hf(s_buf); hf(s_scores); hf(s_out_f);
        hf(s_qh); hf(s_kh); hf(s_vh); hf(s_probs_h); hf(s_attn_h);
        hf(s_in_h); hf(s_mid_h); hf(s_py); hf(s_px);
        cap_pos = 0; cap_out_toks = 0;
    }

    void ensure_scratch(int n_pos, int out_n_tokens, int patch_dim) {
        if (n_pos <= cap_pos && out_n_tokens <= cap_out_toks) return;
        free_scratch();
        cap_pos = n_pos;
        cap_out_toks = out_n_tokens;
        (void)hipMalloc(&s_patches_f, size_t(n_pos) * patch_dim * sizeof(float));
        (void)hipMalloc(&s_pos,       size_t(n_pos) * n_embd * sizeof(float));
        (void)hipMalloc(&s_x,         size_t(n_pos) * n_embd * sizeof(float));
        (void)hipMalloc(&s_buf,       size_t(n_pos) * std::max(3 * n_embd, n_ff) * sizeof(float));
        (void)hipMalloc(&s_scores,    size_t(n_head) * n_pos * n_pos * sizeof(float));
        (void)hipMalloc(&s_out_f,     size_t(out_n_tokens) * std::max(4 * n_embd, proj_dim) * sizeof(float));
        (void)hipMalloc(&s_qh,        size_t(n_pos) * n_embd * sizeof(__half));
        (void)hipMalloc(&s_kh,        size_t(n_pos) * n_embd * sizeof(__half));
        (void)hipMalloc(&s_vh,        size_t(n_pos) * n_embd * sizeof(__half));
        (void)hipMalloc(&s_probs_h,   size_t(n_head) * n_pos * n_pos * sizeof(__half));
        (void)hipMalloc(&s_attn_h,    size_t(n_pos) * n_embd * sizeof(__half));
        (void)hipMalloc(&s_in_h,      size_t(n_pos) * std::max(n_embd, n_ff) * sizeof(__half));
        (void)hipMalloc(&s_mid_h,     size_t(out_n_tokens) * 4 * n_embd * sizeof(__half));
        (void)hipMalloc(&s_py,        size_t(n_pos) * sizeof(int32_t));
        (void)hipMalloc(&s_px,        size_t(n_pos) * sizeof(int32_t));
    }

    ~Qwen4VisionEncoder() { free_scratch(); }

    float* alloc_f(size_t n) { float* p = nullptr; hipMalloc(&p, n * sizeof(float)); gpu_allocs.push_back(p); return p; }
    __half* alloc_h(size_t n) { __half* p = nullptr; hipMalloc(&p, n * sizeof(__half)); gpu_allocs.push_back(p); return p; }

    const float* upload_f32(const TensorView& tv, hipStream_t stream) {
        size_t n = tv.ne[0] * tv.ne[1] * tv.ne[2] * tv.ne[3];
        float* d = alloc_f(n);
        hipMemcpyAsync(d, tv.data, n * sizeof(float), hipMemcpyHostToDevice, stream);
        return d;
    }

    __half* upload_bf16_as_fp16(const TensorView& tv, hipStream_t stream) {
        size_t n = tv.ne[0] * tv.ne[1] * tv.ne[2] * tv.ne[3];
        __half* d = alloc_h(n);
        if (tv.type == GGML_BF16) {
            uint16_t* tmp = nullptr;
            hipMalloc(&tmp, n * sizeof(uint16_t));
            hipMemcpyAsync(tmp, tv.data, n * sizeof(uint16_t), hipMemcpyHostToDevice, stream);
            k_vit_bf16_to_fp16<<<(n + 255) / 256, 256, 0, stream>>>(tmp, d, n);
            hipStreamSynchronize(stream);
            hipFree(tmp);
        } else if (tv.type == GGML_F32) {
            float* tmp = nullptr;
            hipMalloc(&tmp, n * sizeof(float));
            hipMemcpyAsync(tmp, tv.data, n * sizeof(float), hipMemcpyHostToDevice, stream);
            k_vit_f32_to_fp16<<<(n + 255) / 256, 256, 0, stream>>>(tmp, d, n);
            hipStreamSynchronize(stream);
            hipFree(tmp);
        } else if (tv.type == GGML_F16) {
            hipMemcpyAsync(d, tv.data, n * sizeof(__half), hipMemcpyHostToDevice, stream);
        }
        return d;
    }

    bool load(const std::string& path, hipStream_t stream) {
        if (path.empty()) return false;
        struct stat st;
        if (stat(path.c_str(), &st) != 0) return false;
        gguf.open(path, false);

        if (gguf.kv_u64.count("clip.vision.patch_size"))         patch_size = int(gguf.kv_u64["clip.vision.patch_size"]);
        if (gguf.kv_u64.count("clip.vision.spatial_merge_size")) merge_size = int(gguf.kv_u64["clip.vision.spatial_merge_size"]);
        if (gguf.kv_u64.count("clip.vision.embedding_length"))   n_embd     = int(gguf.kv_u64["clip.vision.embedding_length"]);
        if (gguf.kv_u64.count("clip.vision.feed_forward_length")) n_ff      = int(gguf.kv_u64["clip.vision.feed_forward_length"]);
        if (gguf.kv_u64.count("clip.vision.attention.head_count")) n_head   = int(gguf.kv_u64["clip.vision.attention.head_count"]);
        if (gguf.kv_u64.count("clip.vision.block_count"))        n_layer    = int(gguf.kv_u64["clip.vision.block_count"]);
        if (gguf.kv_u64.count("clip.vision.projection_dim"))     proj_dim   = int(gguf.kv_u64["clip.vision.projection_dim"]);
        if (gguf.kv_f64.count("clip.vision.attention.layer_norm_epsilon")) eps = float(gguf.kv_f64["clip.vision.attention.layer_norm_epsilon"]);
        d_head = n_embd / n_head;

        // Pre-sum patch_embd.weight + patch_embd.weight.1 (still image duplicates temporal frame!) -> FP16 [1152, 768]
        const auto& pw0 = gguf.get("v.patch_embd.weight");
        const auto& pw1 = gguf.get("v.patch_embd.weight.1");
        size_t pw_n = size_t(n_embd) * 3 * patch_size * patch_size;
        std::vector<float> pw_sum(pw_n);
        const float* p0 = reinterpret_cast<const float*>(pw0.data);
        const float* p1 = reinterpret_cast<const float*>(pw1.data);
        for (size_t i = 0; i < pw_n; ++i) pw_sum[i] = p0[i] + p1[i];
        d_patch_w = alloc_h(pw_n);
        float* tmp_pw = nullptr;
        hipMalloc(&tmp_pw, pw_n * sizeof(float));
        hipMemcpyAsync(tmp_pw, pw_sum.data(), pw_n * sizeof(float), hipMemcpyHostToDevice, stream);
        k_vit_f32_to_fp16<<<(pw_n + 255) / 256, 256, 0, stream>>>(tmp_pw, d_patch_w, pw_n);
        hipStreamSynchronize(stream);
        hipFree(tmp_pw);

        d_patch_b = upload_f32(gguf.get("v.patch_embd.bias"), stream);

        const auto& pos_tv = gguf.get("v.position_embd.weight");
        pos_grid = int(std::round(std::sqrt(double(pos_tv.ne[1]))));
        size_t pos_n = pos_tv.ne[0] * pos_tv.ne[1];
        h_pos_embd.resize(pos_n);
        memcpy(h_pos_embd.data(), pos_tv.data, pos_n * sizeof(float));

        layers.resize(n_layer);
        for (int il = 0; il < n_layer; ++il) {
            std::string p = "v.blk." + std::to_string(il) + ".";
            auto& L = layers[il];
            L.ln1_w  = upload_f32(gguf.get(p + "ln1.weight"), stream);
            L.ln1_b  = upload_f32(gguf.get(p + "ln1.bias"), stream);
            L.qkv_w  = upload_bf16_as_fp16(gguf.get(p + "attn_qkv.weight"), stream);
            L.qkv_b  = upload_f32(gguf.get(p + "attn_qkv.bias"), stream);
            L.out_w  = upload_bf16_as_fp16(gguf.get(p + "attn_out.weight"), stream);
            L.out_b  = upload_f32(gguf.get(p + "attn_out.bias"), stream);
            L.ln2_w  = upload_f32(gguf.get(p + "ln2.weight"), stream);
            L.ln2_b  = upload_f32(gguf.get(p + "ln2.bias"), stream);
            L.up_w   = upload_bf16_as_fp16(gguf.get(p + "ffn_up.weight"), stream);
            L.up_b   = upload_f32(gguf.get(p + "ffn_up.bias"), stream);
            L.down_w = upload_bf16_as_fp16(gguf.get(p + "ffn_down.weight"), stream);
            L.down_b = upload_f32(gguf.get(p + "ffn_down.bias"), stream);
        }
        d_post_ln_w = upload_f32(gguf.get("v.post_ln.weight"), stream);
        d_post_ln_b = upload_f32(gguf.get("v.post_ln.bias"), stream);
        d_mm0_w = upload_bf16_as_fp16(gguf.get("mm.0.weight"), stream);
        d_mm0_b = upload_f32(gguf.get("mm.0.bias"), stream);
        d_mm2_w = upload_bf16_as_fp16(gguf.get("mm.2.weight"), stream);
        d_mm2_b = upload_f32(gguf.get("mm.2.bias"), stream);
        hipStreamSynchronize(stream);

        // Release host mmap pages immediately (all weights are now in GPU memory!)
        madvise(gguf.mapped, gguf.file_size, MADV_DONTNEED);
        loaded = true;
        fprintf(stderr, "[helios] loaded vision mmproj (%d ViT layers, D=%d, H=%d, proj=%d, %.1f MB)\n",
                n_layer, n_embd, n_head, proj_dim, gguf.file_size / 1e6);
        return true;
    }

    // Encode raw image bytes (PNG/JPEG/BMP) -> [n_vis_toks, proj_dim=2048] FP32 embeddings on host!
    bool encode_image_bytes(const std::vector<uint8_t>& raw_bytes, rocblas_handle blas, hipStream_t stream,
                            std::vector<float>& out_embs, int& out_n_tokens)
    {
        if (!loaded || raw_bytes.empty()) return false;
        int w0 = 0, h0 = 0, comp = 0;
        unsigned char* pix = stbi_load_from_memory(raw_bytes.data(), int(raw_bytes.size()), &w0, &h0, &comp, 3);
        if (!pix || w0 <= 0 || h0 <= 0) return false;

        // Target dimensions: multiples of patch_size * merge_size = 32, max edge 768
        int align = patch_size * merge_size; // 32
        float scale = 1.0f;
        int max_edge = std::max(w0, h0);
        if (max_edge > 768) scale = 768.0f / float(max_edge);
        int W = std::max(align, int(std::round(w0 * scale / align)) * align);
        int H = std::max(align, int(std::round(h0 * scale / align)) * align);

        // Bilinear resize + normalize to [-1, 1] into CHW float buffer
        std::vector<float> img(size_t(3) * H * W);
        for (int y = 0; y < H; ++y) {
            float fy = (H == h0) ? float(y) : ((y + 0.5f) * float(h0) / float(H) - 0.5f);
            fy = std::max(0.0f, std::min(float(h0 - 1), fy));
            int y0 = int(fy), y1 = std::min(h0 - 1, y0 + 1);
            float wy = fy - y0;
            for (int x = 0; x < W; ++x) {
                float fx = (W == w0) ? float(x) : ((x + 0.5f) * float(w0) / float(W) - 0.5f);
                fx = std::max(0.0f, std::min(float(w0 - 1), fx));
                int x0 = int(fx), x1 = std::min(w0 - 1, x0 + 1);
                float wx = fx - x0;
                const unsigned char* p00 = pix + (size_t(y0) * w0 + x0) * 3;
                const unsigned char* p01 = pix + (size_t(y0) * w0 + x1) * 3;
                const unsigned char* p10 = pix + (size_t(y1) * w0 + x0) * 3;
                const unsigned char* p11 = pix + (size_t(y1) * w0 + x1) * 3;
                for (int c = 0; c < 3; ++c) {
                    float v = (1.0f - wy) * ((1.0f - wx) * p00[c] + wx * p01[c])
                            + wy          * ((1.0f - wx) * p10[c] + wx * p11[c]);
                    img[(size_t(c) * H + y) * W + x] = (v / 255.0f - img_mean[c]) / img_std[c];
                }
            }
        }
        stbi_image_free(pix);

        int pw = W / patch_size, ph = H / patch_size;
        int n_pos = pw * ph;
        int patch_dim = 3 * patch_size * patch_size; // 768
        out_n_tokens = n_pos / (merge_size * merge_size);

        // Extract patches & bilinearly-resized position embeddings in 2x2 spatial-merge order!
        std::vector<float> h_patches(size_t(n_pos) * patch_dim);
        std::vector<float> h_pos(size_t(n_pos) * n_embd);
        std::vector<int32_t> h_py(n_pos), h_px(n_pos);
        int idx = 0;
        for (int my = 0; my < ph; my += merge_size) {
            for (int mx = 0; mx < pw; mx += merge_size) {
                for (int dy = 0; dy < merge_size; ++dy) {
                    for (int dx = 0; dx < merge_size; ++dx) {
                        int py = my + dy, px = mx + dx;
                        h_py[idx] = py;
                        h_px[idx] = px;
                        float* dst = h_patches.data() + size_t(idx) * patch_dim;
                        int k = 0;
                        for (int c = 0; c < 3; ++c) {
                            for (int ky = 0; ky < patch_size; ++ky) {
                                const float* row = img.data() + (size_t(c) * H + (py * patch_size + ky)) * W + px * patch_size;
                                memcpy(dst + k, row, patch_size * sizeof(float));
                                k += patch_size;
                            }
                        }
                        // Bilinear interpolation of pos_embd [pos_grid, pos_grid, n_embd] -> (py, px)
                        float fy = (py + 0.5f) * float(pos_grid) / float(ph) - 0.5f;
                        float fx = (px + 0.5f) * float(pos_grid) / float(pw) - 0.5f;
                        fy = std::max(0.0f, std::min(float(pos_grid - 1), fy));
                        fx = std::max(0.0f, std::min(float(pos_grid - 1), fx));
                        int y0 = int(fy), y1 = std::min(pos_grid - 1, y0 + 1);
                        int x0 = int(fx), x1 = std::min(pos_grid - 1, x0 + 1);
                        float wy = fy - y0, wx = fx - x0;
                        const float* e00 = h_pos_embd.data() + size_t(y0 * pos_grid + x0) * n_embd;
                        const float* e01 = h_pos_embd.data() + size_t(y0 * pos_grid + x1) * n_embd;
                        const float* e10 = h_pos_embd.data() + size_t(y1 * pos_grid + x0) * n_embd;
                        const float* e11 = h_pos_embd.data() + size_t(y1 * pos_grid + x1) * n_embd;
                        float* pd = h_pos.data() + size_t(idx) * n_embd;
                        float w00 = (1.0f - wy) * (1.0f - wx), w01 = (1.0f - wy) * wx;
                        float w10 = wy * (1.0f - wx),          w11 = wy * wx;
                        for (int d = 0; d < n_embd; ++d) {
                            pd[d] = w00 * e00[d] + w01 * e01[d] + w10 * e10[d] + w11 * e11[d];
                        }
                        idx++;
                    }
                }
            }
        }

        // Reuse persistent GPU activation buffers (zero hipMalloc/hipFree overhead!)
        ensure_scratch(n_pos, out_n_tokens, patch_dim);
        float *d_patches_f = s_patches_f, *d_pos = s_pos, *d_x = s_x, *d_buf = s_buf;
        float *d_scores = s_scores, *d_out_f = s_out_f;
        __half *d_qh = s_qh, *d_kh = s_kh, *d_vh = s_vh, *d_probs_h = s_probs_h, *d_attn_h = s_attn_h;
        __half *d_in_h = s_in_h, *d_mid_h = s_mid_h;
        int32_t *d_py = s_py, *d_px = s_px;

        (void)hipMemcpyAsync(d_patches_f, h_patches.data(), size_t(n_pos) * patch_dim * sizeof(float), hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_pos,       h_pos.data(),     size_t(n_pos) * n_embd * sizeof(float),    hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_py,        h_py.data(),      size_t(n_pos) * sizeof(int32_t),           hipMemcpyHostToDevice, stream);
        (void)hipMemcpyAsync(d_px,        h_px.data(),      size_t(n_pos) * sizeof(int32_t),           hipMemcpyHostToDevice, stream);

        auto gemm = [&](const __half* W_mat, const __half* X_mat, float* Y_f32, int N_out, int M_tok, int K_in) {
            float alpha = 1.0f, beta = 0.0f;
            rocblas_gemm_ex(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                N_out, M_tok, K_in, &alpha,
                W_mat, rocblas_datatype_f16_r, K_in,
                X_mat, rocblas_datatype_f16_r, K_in,
                &beta,
                Y_f32, rocblas_datatype_f32_r, N_out,
                Y_f32, rocblas_datatype_f32_r, N_out,
                rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
        };

        // 1. Patch embedding + bias + bilinear position embedding
        k_vit_f32_to_fp16<<<(size_t(n_pos) * patch_dim + 255) / 256, 256, 0, stream>>>(d_patches_f, d_in_h, size_t(n_pos) * patch_dim);
        gemm(d_patch_w, d_in_h, d_x, n_embd, n_pos, patch_dim);
        k_vit_add_bias_pos<<<n_pos, 256, 0, stream>>>(d_x, d_patch_b, d_pos, n_pos, n_embd);

        // 2. 27 ViT Transformer layers (RDNA 3.5 FP16 Tensor-Core Batched Self-Attention!)
        const float one_f = 1.0f, zero_f = 0.0f;
        const rocblas_stride stride_qkv = rocblas_stride(n_pos) * d_head;
        const rocblas_stride stride_sc  = rocblas_stride(n_pos) * n_pos;
        for (int il = 0; il < n_layer; ++il) {
            const auto& L = layers[il];
            // Self-Attention
            k_vit_layernorm_fp16<<<n_pos, 256, 0, stream>>>(d_x, L.ln1_w, L.ln1_b, d_in_h, nullptr, n_embd, eps);
            gemm(L.qkv_w, d_in_h, d_buf, 3 * n_embd, n_pos, n_embd);
            k_vit_add_bias_and_mrope_fp16<<<dim3(n_pos, n_head), 64, 0, stream>>>(
                d_buf, L.qkv_b, d_py, d_px, d_qh, d_kh, d_vh, n_pos, n_head, d_head);
            // Batched Q @ K^T -> FP32 scores [H, N, N]
            rocblas_gemm_strided_batched_ex(
                blas, rocblas_operation_transpose, rocblas_operation_none,
                n_pos, n_pos, d_head, &one_f,
                d_kh, rocblas_datatype_f16_r, d_head, stride_qkv,
                d_qh, rocblas_datatype_f16_r, d_head, stride_qkv,
                &zero_f,
                d_scores, rocblas_datatype_f32_r, n_pos, stride_sc,
                d_scores, rocblas_datatype_f32_r, n_pos, stride_sc,
                n_head, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            // Fused row-softmax -> FP16 probs [H, N, N]
            k_vit_softmax_fp16<<<dim3(n_pos, n_head), 256, 0, stream>>>(d_scores, d_probs_h, n_pos);
            // Batched P @ V -> FP16 attn_h [H, N, d_head]
            rocblas_gemm_strided_batched_ex(
                blas, rocblas_operation_none, rocblas_operation_none,
                d_head, n_pos, n_pos, &one_f,
                d_vh,      rocblas_datatype_f16_r, d_head, stride_qkv,
                d_probs_h, rocblas_datatype_f16_r, n_pos,  stride_sc,
                &zero_f,
                d_attn_h,  rocblas_datatype_f16_r, d_head, stride_qkv,
                d_attn_h,  rocblas_datatype_f16_r, d_head, stride_qkv,
                n_head, rocblas_datatype_f32_r, rocblas_gemm_algo_standard, 0, 0);
            k_vit_transpose_heads_fp16<<<dim3(n_pos, n_head), 128, 0, stream>>>(d_attn_h, d_in_h, n_pos, n_head, d_head);

            gemm(L.out_w, d_in_h, d_buf, n_embd, n_pos, n_embd);
            k_vit_add_bias_res<<<n_pos, 256, 0, stream>>>(d_x, d_buf, L.out_b, n_pos, n_embd);

            // FFN (GELU)
            k_vit_layernorm_fp16<<<n_pos, 256, 0, stream>>>(d_x, L.ln2_w, L.ln2_b, d_in_h, nullptr, n_embd, eps);
            gemm(L.up_w, d_in_h, d_buf, n_ff, n_pos, n_embd);
            k_vit_add_bias_gelu_fp16<<<n_pos, 256, 0, stream>>>(d_buf, L.up_b, d_in_h, n_pos, n_ff);
            gemm(L.down_w, d_in_h, d_buf, n_embd, n_pos, n_ff);
            k_vit_add_bias_res<<<n_pos, 256, 0, stream>>>(d_x, d_buf, L.down_b, n_pos, n_embd);
        }

        // 3. Post-LayerNorm + 2x2 Spatial Merger (mm.0 + GELU + mm.2 -> [out_n_tokens, 2048])
        // Since patches are already in 2x2 merge order, [n_pos, 1152] == [out_n_tokens, 4608]!
        k_vit_layernorm_fp16<<<n_pos, 256, 0, stream>>>(d_x, d_post_ln_w, d_post_ln_b, d_mid_h, nullptr, n_embd, eps);
        int merged_dim = 4 * n_embd; // 4608
        gemm(d_mm0_w, d_mid_h, d_out_f, merged_dim, out_n_tokens, merged_dim);
        k_vit_add_bias_gelu_fp16<<<out_n_tokens, 256, 0, stream>>>(d_out_f, d_mm0_b, d_mid_h, out_n_tokens, merged_dim);
        gemm(d_mm2_w, d_mid_h, d_out_f, proj_dim, out_n_tokens, merged_dim);
        k_vit_add_bias_f32<<<out_n_tokens, 256, 0, stream>>>(d_out_f, d_mm2_b, out_n_tokens, proj_dim);

        out_embs.resize(size_t(out_n_tokens) * proj_dim);
        (void)hipMemcpyAsync(out_embs.data(), d_out_f, out_embs.size() * sizeof(float), hipMemcpyDeviceToHost, stream);
        (void)hipStreamSynchronize(stream);
        return true;
    }
};

} // namespace halo
