#pragma once
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>
#include "gguf.hpp"

namespace halo {

typedef _Float16 f16x16    __attribute__((ext_vector_type(16)));
typedef float    f32x8     __attribute__((ext_vector_type(8)));
typedef int32_t  int32x4_t __attribute__((ext_vector_type(4)));
typedef int32_t  int32x8_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t wmma_pack_i8x4(float v0, float v1, float v2, float v3, float inv_d) {
    int q0 = __float2int_rn(v0 * inv_d);
    int q1 = __float2int_rn(v1 * inv_d);
    int q2 = __float2int_rn(v2 * inv_d);
    int q3 = __float2int_rn(v3 * inv_d);
    return (uint32_t(q0 & 0xFF))
         | (uint32_t(q1 & 0xFF) << 8)
         | (uint32_t(q2 & 0xFF) << 16)
         | (uint32_t(q3 & 0xFF) << 24);
}

struct StateSlot {
    float* cur;
    float* snap[8];
};

struct MoETask {
    int32_t exp_id;
    int32_t start;
    int32_t count;
    int32_t _pad;
};

__device__ __forceinline__ f16x16 lds_load_f16x16(const __half* p) {
    const uint4* q = reinterpret_cast<const uint4*>(p);
    uint4 v0 = q[0], v1 = q[1];
    f16x16 out;
    memcpy(&out, &v0, 16);
    memcpy(reinterpret_cast<char*>(&out) + 16, &v1, 16);
    return out;
}

// RDNA3.5 (gfx1151) wave32 DPP/permlanex16 XOR lane shuffle (1-cycle register move, no LDS!)
__device__ __forceinline__ int wmma_xor_lane_i(int v, int offset) {
    switch (offset) {
        case 1:  return __builtin_amdgcn_update_dpp(0, v, 0x161, 0xF, 0xF, false);
        case 2:  return __builtin_amdgcn_update_dpp(0, v, 0x162, 0xF, 0xF, false);
        case 4:  return __builtin_amdgcn_update_dpp(0, v, 0x164, 0xF, 0xF, false);
        case 8:  return __builtin_amdgcn_update_dpp(0, v, 0x168, 0xF, 0xF, false);
        case 16: return __builtin_amdgcn_permlanex16(v, v, 0x76543210, 0xfedcba98, false, false);
    }
    return __shfl_xor(v, offset, 32);
}

__device__ __forceinline__ float wmma_xor_lane_f(float v, int offset) {
    return __builtin_bit_cast(float, wmma_xor_lane_i(__builtin_bit_cast(int, v), offset));
}

// RDNA3.5 (gfx1151) wave32 half-wave swap & magic-F16 unpack helpers
// (adapted from Gufo's MIT-licensed SwapHalves / CodesToHalves).
__device__ __forceinline__ uint32_t wmma_swap_halves(uint32_t v) {
    uint32_t old;
    asm("" : "=v"(old));
    return static_cast<uint32_t>(
        __builtin_amdgcn_permlanex16(static_cast<int>(old), static_cast<int>(v),
                                     0x76543210, 0xfedcba98, false, false));
}

__device__ __forceinline__ void wmma_codes_to_halves(
    uint32_t codes, __half2 magic, __half2 scale2, __half2 bias2,
    __half2& lo, __half2& hi)
{
    const uint32_t p0 = __builtin_amdgcn_perm(codes, 0x64646464u, 0x01050004u);
    const uint32_t p1 = __builtin_amdgcn_perm(codes, 0x64646464u, 0x03070206u);
    lo = __hfma2(__hadd2(__builtin_bit_cast(__half2, p0), magic), scale2, bias2);
    hi = __hfma2(__hadd2(__builtin_bit_cast(__half2, p1), magic), scale2, bias2);
}

// Decode one K16 half of a HALO_Q4 block (16 bytes -> 16 FP16) in VGPRs,
// then exchange with lane^16 via v_permlanex16 so the reading lane holds both K16 halves!
__device__ __forceinline__ void wmma_decode_q4_pair_reg(
    uint4 q16, __half2 dm_or_d, int f_c, bool is_q4_1,
    f16x16& a_lo, f16x16& a_hi)
{
    __half2 scale2, bias2;
    if (is_q4_1) {
        scale2 = __half2half2(__low2half(dm_or_d));
        bias2  = __half2half2(__high2half(dm_or_d));
    } else {
        float d = __half2float(__low2half(dm_or_d));
        scale2 = __half2half2(__float2half(d));
        bias2  = __half2half2(__float2half(-8.0f * d));
    }
    const __half2 magic = __floats2half2_rn(-1024.0f, -1024.0f);
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
    __half2 h[8];
    const uint32_t sh = 4u * uint32_t(f_c);
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        uint32_t nib = (words[i] >> sh) & 0x0F0F0F0Fu;
        wmma_codes_to_halves(nib, magic, scale2, bias2, h[2 * i], h[2 * i + 1]);
    }
    using v8u = uint32_t __attribute__((ext_vector_type(8)));
    v8u own, peer;
    memcpy(&own, &h[0], 32);
    #pragma unroll
    for (int i = 0; i < 8; ++i) peer[i] = wmma_swap_halves(own[i]);
    a_lo = __builtin_bit_cast(f16x16, own);
    a_hi = __builtin_bit_cast(f16x16, peer);
}

// Decode one K16 half of a HALO_Q8_0 block (16 signed int8 bytes -> 16 FP16) in VGPRs + v_permlanex16!
__device__ __forceinline__ void wmma_decode_q8_pair_reg(
    uint4 q16, __half d_h, f16x16& a_lo, f16x16& a_hi)
{
    const __half2 scale2 = __half2half2(d_h);
    const __half2 zero2  = __floats2half2_rn(0.0f, 0.0f);
    const __half2 magic  = __floats2half2_rn(-1152.0f, -1152.0f);
    const uint32_t words[4] = {q16.x, q16.y, q16.z, q16.w};
    __half2 h[8];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        wmma_codes_to_halves(words[i] ^ 0x80808080u, magic, scale2, zero2, h[2 * i], h[2 * i + 1]);
    }
    using v8u = uint32_t __attribute__((ext_vector_type(8)));
    v8u own, peer;
    memcpy(&own, &h[0], 32);
    #pragma unroll
    for (int i = 0; i < 8; ++i) peer[i] = wmma_swap_halves(own[i]);
    a_lo = __builtin_bit_cast(f16x16, own);
    a_hi = __builtin_bit_cast(f16x16, peer);
}

template<bool IS_Q4_1>
__device__ __forceinline__ void wmma_unpack_q4_16(
    uint2 q8, __half2 dm_or_d, int lhi, __half* s_row)
{
    __half2 h_d, h_m;
    if constexpr (IS_Q4_1) {
        h_d = __half2half2(__low2half(dm_or_d));
        h_m = __half2half2(__high2half(dm_or_d));
    } else {
        float d = __half2float(__low2half(dm_or_d));
        h_d = __half2half2(__float2half(d));
        h_m = __half2half2(__float2half(-8.0f * d));
    }
    const __half2 h1024 = __floats2half2_rn(1024.0f, 1024.0f);
    auto cvt_pair = [&](uint32_t raw) -> __half2 {
        __half2 h;
        memcpy(&h, &raw, 4);
        return __hfma2(__hsub2(h, h1024), h_d, h_m);
    };
    uint32_t xl = q8.x & 0x0F0F0F0Fu, xh = (q8.x >> 4) & 0x0F0F0F0Fu;
    uint32_t yl = q8.y & 0x0F0F0F0Fu, yh = (q8.y >> 4) & 0x0F0F0F0Fu;
    __half2 lo_buf[4], hi_buf[4];
    lo_buf[0] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, xl, 0x05010500u));
    lo_buf[1] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, xl, 0x05030502u));
    lo_buf[2] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, yl, 0x05010500u));
    lo_buf[3] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, yl, 0x05030502u));
    hi_buf[0] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, xh, 0x05010500u));
    hi_buf[1] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, xh, 0x05030502u));
    hi_buf[2] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, yh, 0x05010500u));
    hi_buf[3] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, yh, 0x05030502u));
    *reinterpret_cast<uint4*>(s_row + lhi * 8)      = *reinterpret_cast<const uint4*>(lo_buf);
    *reinterpret_cast<uint4*>(s_row + 16 + lhi * 8) = *reinterpret_cast<const uint4*>(hi_buf);
}

__device__ __forceinline__ void wmma_unpack_q8_16(
    uint4 q16, __half d_h, int lhi, __half* s_row)
{
    const __half2 h_d = __half2half2(d_h);
    const __half2 h1152 = __floats2half2_rn(1152.0f, 1152.0f);
    auto cvt_pair = [&](uint32_t raw) -> __half2 {
        __half2 h;
        memcpy(&h, &raw, 4);
        return __hmul2(__hsub2(h, h1152), h_d);
    };
    uint32_t u0 = q16.x ^ 0x80808080u;
    uint32_t u1 = q16.y ^ 0x80808080u;
    uint32_t u2 = q16.z ^ 0x80808080u;
    uint32_t u3 = q16.w ^ 0x80808080u;
    __half2 b0[4], b1[4];
    b0[0] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, u0, 0x05010500u));
    b0[1] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, u0, 0x05030502u));
    b0[2] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, u1, 0x05010500u));
    b0[3] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, u1, 0x05030502u));
    b1[0] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, u2, 0x05010500u));
    b1[1] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, u2, 0x05030502u));
    b1[2] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, u3, 0x05010500u));
    b1[3] = cvt_pair(__builtin_amdgcn_perm(0x64006400u, u3, 0x05030502u));
    uint4* dst = reinterpret_cast<uint4*>(s_row + lhi * 16);
    dst[0] = *reinterpret_cast<const uint4*>(b0);
    dst[1] = *reinterpret_cast<const uint4*>(b1);
}

// ============================================================================
// 0. Tiled Dynamic Q8 Activation Quantizer for RDNA3.5 INT8 WMMA (2x Matrix-Core Rate!)
//    Adapted from Gufo's MIT-licensed tiled Q8 activation layout (gufo-org/gufo).
//    Tile (tt = tok/16, kb = k/GS):
//      GS=64: int32x4_t q[4][16] (1024B) + float dx[16] (64B) + float sx[16] (64B) = 1152 B/tile
//      GS=32: int32x4_t q[2][16] ( 512B) + float dx[16] (64B) + float sx[16] (64B) =  640 B/tile
// ============================================================================
template<int GS>
__global__ void k_quantize_fp16_to_q8_tile(
    const __half* __restrict__ X,
    uint8_t* __restrict__ out,
    int T, int K)
{
    static_assert(GS == 32 || GS == 64);
    int tid = threadIdx.x; // 64 threads
    int tt  = blockIdx.y;
    int nb  = K / GS;
    int kb, tl, q;
    if constexpr (GS == 64) {
        kb = blockIdx.x;
        tl = tid >> 2; // 0..15
        q  = tid & 3;  // 0..3 (16 elements per thread)
    } else {
        kb = blockIdx.x * 2 + (tid >> 5);
        tl = (tid >> 1) & 15; // 0..15
        q  = tid & 1;         // 0..1 (16 elements per thread)
    }
    if (kb >= nb) return;

    constexpr size_t TILE_BYTES = (GS == 64) ? 1152 : 640;
    constexpr size_t DX_OFF     = (GS == 64) ? 1024 : 512;
    uint8_t* tp = out + (size_t(tt) * size_t(nb) + size_t(kb)) * TILE_BYTES;

    int tok = tt * 16 + tl;
    float f[16];
    float mx = 0.0f, sx = 0.0f;
    if (tok < T) {
        const uint4* src = reinterpret_cast<const uint4*>(X + size_t(tok) * K + kb * GS + q * 16);
        uint4 v0 = src[0], v1 = src[1];
        __half2 h[8];
        memcpy(&h[0], &v0, 16);
        memcpy(&h[4], &v1, 16);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float2 p = __half22float2(h[i]);
            f[2 * i + 0] = p.x;
            f[2 * i + 1] = p.y;
            mx = fmaxf(mx, fmaxf(fabsf(p.x), fabsf(p.y)));
            sx += p.x + p.y;
        }
    } else {
        #pragma unroll
        for (int i = 0; i < 16; ++i) f[i] = 0.0f;
    }

    // Fast DPP XOR reduction across threads of the same (kb, tl) group
    mx = fmaxf(mx, wmma_xor_lane_f(mx, 1));
    sx += wmma_xor_lane_f(sx, 1);
    if constexpr (GS == 64) {
        mx = fmaxf(mx, wmma_xor_lane_f(mx, 2));
        sx += wmma_xor_lane_f(sx, 2);
    }

    float dx = mx * (1.0f / 127.0f);
    float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
    int32x4_t packed;
    packed[0] = int(wmma_pack_i8x4(f[0],  f[1],  f[2],  f[3],  inv_d));
    packed[1] = int(wmma_pack_i8x4(f[4],  f[5],  f[6],  f[7],  inv_d));
    packed[2] = int(wmma_pack_i8x4(f[8],  f[9],  f[10], f[11], inv_d));
    packed[3] = int(wmma_pack_i8x4(f[12], f[13], f[14], f[15], inv_d));
    reinterpret_cast<int32x4_t*>(tp)[q * 16 + tl] = packed;
    if (q == 0) {
        reinterpret_cast<float*>(tp + DX_OFF)[tl]      = dx;
        reinterpret_cast<float*>(tp + DX_OFF + 64)[tl] = sx;
    }
}

// ============================================================================
// 0b. Blocked W4A8 INT8-WMMA GEMM for HALO_Q4_{0,1,1_64} (128x128, K_STAGE=64)
//     Adapted from Gufo's MIT-licensed W8A8BlockedWmmaGEMMKernel (gufo-org/gufo)
//     for 4-bit HALO_Q4 weights (u4 -> u8) x dynamic int8 activations via
//     v_wmma_i32_16x16x16_iu8_w32 (~55 TOPS on gfx1151, 2x FP16 WMMA rate!).
//     Supports direct FP16 output (OUT_FP16=true) to eliminate FP32 roundtrips.
// ============================================================================
template<int QMODE, bool OUT_FP16>
__global__ void __launch_bounds__(256, 2) k_gemm_halo_q4_w4a8_128x128(
    const uint8_t* __restrict__ W, size_t w_rb,
    const uint8_t* __restrict__ X_q8,
    float* __restrict__ Y_f32,
    __half* __restrict__ Y_fp16,
    int N, int T, int K, float scale)
{
    constexpr bool IS_GS64 = (QMODE == 2 || QMODE == 3);
    constexpr bool IS_Q4_1 = (QMODE == 1 || QMODE == 2);
    constexpr int  N_GRP   = IS_GS64 ? 1 : 2;
    constexpr int  WM = 4, WN = 2; // 8 waves: 2 row-tiles x 4 tok-tiles per wave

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

    int tid = threadIdx.x;
    int wave_id  = tid >> 5;
    int lane_id  = tid & 31;
    int sub_lane = lane_id & 15;
    int half_id  = lane_id >> 4;
    int wave_row = wave_id >> 1; // 0..3
    int wave_tok = wave_id & 1;  // 0..1

    int nb32 = K >> 5;
    int nb64 = K >> 6;
    size_t sc_off = size_t(nb32) * 16;

    // Packed Q4 s_a (4,096 B) + __half2 s_dm (1,024/512 B) -> total LDS = 15,360 B (N_GRP=2) / 13,824 B (N_GRP=1)
    // <= 16,384 B -> 4 full blocks/WGP (2 blocks/CU) on RDNA3 + 50% less s_a LDS bandwidth!
    __shared__ __attribute__((aligned(16))) union {
        struct {
            uint4     s_a[8][2][16];          // 4,096 B (packed 32 nibbles per uint4!)
            int32x4_t s_b[8][4][16];          // 8,192 B
            __half2   s_dm[N_GRP][8][16];     // 1,024 B (N_GRP=2) / 512 B (N_GRP=1)
            float     s_dx[N_GRP][8][16];     // 1,024 B / 512 B
            float     s_sx[N_GRP][8][16];     // 1,024 B / 512 B
        } st;
        float s_out[8][256];
    } sh;

    // Weight loader: 256 threads = 128 rows x 2 K32-blocks (1 uint4 = 32 nibbles/thread!)
    int w_rr     = tid >> 1;
    int w_k32    = tid & 1;
    int w_rs     = w_rr >> 4;
    int w_rl     = w_rr & 15;
    int w_sc_idx = ((w_rl & 1) << 3) | (w_rl >> 1);
    int r_abs     = bn + w_rr;
    int r_clamped = (r_abs < N) ? r_abs : (N - 1);
    bool r_live_b = (r_abs < N);
    const uint8_t* w_q_base = W + size_t(r_clamped) * w_rb + size_t(w_k32) * 16;
    const uint8_t* w_s_base = W + size_t(r_clamped) * w_rb + sc_off;

    // Activation loader: wave_id owns token-tile wave_id (0..7)
    int b_tile     = wave_id;
    int n_tt       = (T + 15) >> 4;
    int tt_abs     = (bt >> 4) + b_tile;
    int tt_clamped = (tt_abs < n_tt) ? tt_abs : (n_tt - 1);
    float b_live   = (tt_abs < n_tt) ? 1.0f : 0.0f;
    const uint8_t* b_base = IS_GS64
        ? (X_q8 + size_t(tt_clamped) * size_t(nb64) * 1152)
        : (X_q8 + size_t(tt_clamped) * size_t(nb32) * 640);

    // Prefetch registers (packed __half2 for scales saves VGPRs!)
    uint4     r_q;
    __half2   r_dm = __floats2half2_rn(0.0f, 0.0f);
    int32x4_t r_b0, r_b1;
    float     r_dx0 = 0.0f, r_sx0 = 0.0f, r_dx1 = 0.0f, r_sx1 = 0.0f;

    auto fetch_stage = [&](int ks) {
        r_q = *reinterpret_cast<const uint4*>(w_q_base + size_t(ks) * 32);
        if constexpr (QMODE == 2) {
            if (w_k32 == 0) r_dm = reinterpret_cast<const __half2*>(w_s_base)[ks];
        } else if constexpr (QMODE == 3) {
            if (w_k32 == 0) {
                __half d = reinterpret_cast<const __half*>(w_s_base)[ks];
                r_dm = __halves2half2(d, d);
            }
        } else if constexpr (QMODE == 1) {
            r_dm = reinterpret_cast<const __half2*>(w_s_base)[ks * 2 + w_k32];
        } else {
            __half d = reinterpret_cast<const __half*>(w_s_base)[ks * 2 + w_k32];
            r_dm = __halves2half2(d, d);
        }

        if constexpr (IS_GS64) {
            const uint8_t* tp = b_base + size_t(ks) * 1152;
            r_b0 = reinterpret_cast<const int32x4_t*>(tp)[lane_id];
            r_b1 = reinterpret_cast<const int32x4_t*>(tp)[lane_id + 32];
            if (half_id == 0) {
                r_dx0 = reinterpret_cast<const float*>(tp + 1024)[sub_lane] * b_live;
                r_sx0 = reinterpret_cast<const float*>(tp + 1088)[sub_lane] * b_live;
            }
        } else {
            const uint8_t* tp0 = b_base + size_t(ks * 2) * 640;
            const uint8_t* tp1 = tp0 + 640;
            r_b0 = reinterpret_cast<const int32x4_t*>(tp0)[lane_id];
            r_b1 = reinterpret_cast<const int32x4_t*>(tp1)[lane_id];
            if (half_id == 0) {
                r_dx0 = reinterpret_cast<const float*>(tp0 + 512)[sub_lane] * b_live;
                r_sx0 = reinterpret_cast<const float*>(tp0 + 576)[sub_lane] * b_live;
                r_dx1 = reinterpret_cast<const float*>(tp1 + 512)[sub_lane] * b_live;
                r_sx1 = reinterpret_cast<const float*>(tp1 + 576)[sub_lane] * b_live;
            }
        }
    };

    auto commit_stage = [&]() {
        sh.st.s_a[w_rs][w_k32][w_rl] = r_q;
        __half2 dm_live = r_live_b ? r_dm : __floats2half2_rn(0.0f, 0.0f);
        if constexpr (IS_GS64) {
            if (w_k32 == 0) sh.st.s_dm[0][w_rs][w_sc_idx] = dm_live;
        } else {
            sh.st.s_dm[w_k32][w_rs][w_sc_idx] = dm_live;
        }
        sh.st.s_b[b_tile][half_id][sub_lane]     = r_b0;
        sh.st.s_b[b_tile][2 + half_id][sub_lane] = r_b1;
        if (half_id == 0) {
            sh.st.s_dx[0][b_tile][sub_lane] = r_dx0;
            sh.st.s_sx[0][b_tile][sub_lane] = r_sx0;
            if constexpr (!IS_GS64) {
                sh.st.s_dx[1][b_tile][sub_lane] = r_dx1;
                sh.st.s_sx[1][b_tile][sub_lane] = r_sx1;
            }
        }
    };

    float acc[2][4][8];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l)
                acc[i][j][l] = 0.0f;

    fetch_stage(0);
    for (int ks = 0; ks < nb64; ++ks) {
        commit_stage();
        __syncthreads();
        if (ks + 1 < nb64) fetch_stage(ks + 1);
        __builtin_amdgcn_sched_barrier(0);

        if constexpr (IS_GS64) {
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                int rs = wave_row * 2 + i;
                uint4 q0 = sh.st.s_a[rs][0][sub_lane];
                uint4 q1 = sh.st.s_a[rs][1][sub_lane];
                int32x4_t a0 = { int(q0.x & 0x0F0F0F0Fu), int(q0.y & 0x0F0F0F0Fu), int(q0.z & 0x0F0F0F0Fu), int(q0.w & 0x0F0F0F0Fu) };
                int32x4_t a1 = { int((q0.x >> 4) & 0x0F0F0F0Fu), int((q0.y >> 4) & 0x0F0F0F0Fu), int((q0.z >> 4) & 0x0F0F0F0Fu), int((q0.w >> 4) & 0x0F0F0F0Fu) };
                int32x4_t a2 = { int(q1.x & 0x0F0F0F0Fu), int(q1.y & 0x0F0F0F0Fu), int(q1.z & 0x0F0F0F0Fu), int(q1.w & 0x0F0F0F0Fu) };
                int32x4_t a3 = { int((q1.x >> 4) & 0x0F0F0F0Fu), int((q1.y >> 4) & 0x0F0F0F0Fu), int((q1.z >> 4) & 0x0F0F0F0Fu), int((q1.w >> 4) & 0x0F0F0F0Fu) };
                uint4 dm_lo = *reinterpret_cast<const uint4*>(&sh.st.s_dm[0][rs][half_id * 8]);
                uint4 dm_hi = *reinterpret_cast<const uint4*>(&sh.st.s_dm[0][rs][half_id * 8 + 4]);
                __half2 dm_h[8];
                memcpy(&dm_h[0], &dm_lo, 16);
                memcpy(&dm_h[4], &dm_hi, 16);
                float dw[8], mw[8];
                #pragma unroll
                for (int l = 0; l < 8; ++l) {
                    if constexpr (IS_Q4_1) {
                        float2 p = __half22float2(dm_h[l]);
                        dw[l] = p.x; mw[l] = p.y;
                    } else {
                        dw[l] = __low2float(dm_h[l]);
                    }
                }
                #pragma unroll
                for (int j = 0; j < 4; ++j) {
                    int ts = wave_tok * 4 + j;
                    int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
                    int32x4_t b0 = sh.st.s_b[ts][0][sub_lane];
                    int32x4_t b1 = sh.st.s_b[ts][1][sub_lane];
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a0, true, b0, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a1, true, b1, c, false);
                    int32x4_t b2 = sh.st.s_b[ts][2][sub_lane];
                    int32x4_t b3 = sh.st.s_b[ts][3][sub_lane];
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a2, true, b2, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a3, true, b3, c, false);
                    float dx = sh.st.s_dx[0][ts][sub_lane];
                    float sx = sh.st.s_sx[0][ts][sub_lane];
                    if constexpr (IS_Q4_1) {
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            acc[i][j][l] = fmaf(dw[l] * dx, float(c[l]), fmaf(mw[l], sx, acc[i][j][l]));
                        }
                    } else {
                        float neg8_sx = -8.0f * sx;
                        #pragma unroll
                        for (int l = 0; l < 8; ++l) {
                            acc[i][j][l] = fmaf(dw[l], fmaf(dx, float(c[l]), neg8_sx), acc[i][j][l]);
                        }
                    }
                }
                __builtin_amdgcn_sched_barrier(0);
            }
        } else {
            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    int rs = wave_row * 2 + i;
                    uint4 qg = sh.st.s_a[rs][g][sub_lane];
                    int32x4_t a0 = { int(qg.x & 0x0F0F0F0Fu), int(qg.y & 0x0F0F0F0Fu), int(qg.z & 0x0F0F0F0Fu), int(qg.w & 0x0F0F0F0Fu) };
                    int32x4_t a1 = { int((qg.x >> 4) & 0x0F0F0F0Fu), int((qg.y >> 4) & 0x0F0F0F0Fu), int((qg.z >> 4) & 0x0F0F0F0Fu), int((qg.w >> 4) & 0x0F0F0F0Fu) };
                    uint4 dm_lo = *reinterpret_cast<const uint4*>(&sh.st.s_dm[g][rs][half_id * 8]);
                    uint4 dm_hi = *reinterpret_cast<const uint4*>(&sh.st.s_dm[g][rs][half_id * 8 + 4]);
                    __half2 dm_h[8];
                    memcpy(&dm_h[0], &dm_lo, 16);
                    memcpy(&dm_h[4], &dm_hi, 16);
                    float dw[8], mw[8];
                    #pragma unroll
                    for (int l = 0; l < 8; ++l) {
                        if constexpr (IS_Q4_1) {
                            float2 p = __half22float2(dm_h[l]);
                            dw[l] = p.x; mw[l] = p.y;
                        } else {
                            dw[l] = __low2float(dm_h[l]);
                        }
                    }
                    #pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        int ts = wave_tok * 4 + j;
                        int32x4_t b0 = sh.st.s_b[ts][g * 2 + 0][sub_lane];
                        int32x4_t b1 = sh.st.s_b[ts][g * 2 + 1][sub_lane];
                        float dx = sh.st.s_dx[g][ts][sub_lane];
                        float sx = sh.st.s_sx[g][ts][sub_lane];
                        int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a0, true, b0, c, false);
                        c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(false, a1, true, b1, c, false);
                        if constexpr (IS_Q4_1) {
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                acc[i][j][l] = fmaf(dw[l] * dx, float(c[l]), fmaf(mw[l], sx, acc[i][j][l]));
                            }
                        } else {
                            float neg8_sx = -8.0f * sx;
                            #pragma unroll
                            for (int l = 0; l < 8; ++l) {
                                acc[i][j][l] = fmaf(dw[l], fmaf(dx, float(c[l]), neg8_sx), acc[i][j][l]);
                            }
                        }
                    }
                    __builtin_amdgcn_sched_barrier(0);
                }
            }
        }
        __syncthreads();
    }

    // Vectorized coalesced epilogue via LDS transpose (supports both FP32 and direct FP16!)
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
                if constexpr (OUT_FP16) {
                    int tok_l  = lane_id >> 1;      // 0..15
                    int half_r = (lane_id & 1) * 8; // 0 or 8
                    const float* sp = ts_buf + tok_l * 16 + half_r;
                    __half2 h0 = __floats2half2_rn(sp[0], sp[1]);
                    __half2 h1 = __floats2half2_rn(sp[2], sp[3]);
                    __half2 h2 = __floats2half2_rn(sp[4], sp[5]);
                    __half2 h3 = __floats2half2_rn(sp[6], sp[7]);
                    uint4 u;
                    memcpy(&u.x, &h0, 4); memcpy(&u.y, &h1, 4);
                    memcpy(&u.z, &h2, 4); memcpy(&u.w, &h3, 4);
                    *reinterpret_cast<uint4*>(Y_fp16 + size_t(t0 + tok_l) * N + r0 + half_r) = u;
                } else {
                    int tok_l = lane_id >> 2;      // 0..7
                    int q_r   = (lane_id & 3) * 4; // 0, 4, 8, 12
                    *reinterpret_cast<float4*>(Y_f32 + size_t(t0 + tok_l) * N + r0 + q_r) =
                        *reinterpret_cast<const float4*>(ts_buf + tok_l * 16 + q_r);
                    *reinterpret_cast<float4*>(Y_f32 + size_t(t0 + tok_l + 8) * N + r0 + q_r) =
                        *reinterpret_cast<const float4*>(ts_buf + (tok_l + 8) * 16 + q_r);
                }
            } else {
                #pragma unroll
                for (int s = 0; s < 8; ++s) {
                    int flat = s * 32 + lane_id;
                    int tok  = t0 + (flat >> 4);
                    int r    = r0 + (flat & 15);
                    if (tok < T && r < N) {
                        if constexpr (OUT_FP16) Y_fp16[size_t(tok) * N + r] = __float2half(ts_buf[flat]);
                        else                    Y_f32[size_t(tok) * N + r]  = ts_buf[flat];
                    }
                }
            }
            __builtin_amdgcn_wave_barrier();
        }
    }
}

// ============================================================================
// 0c. Single-Pass FUSED W8A8 INT8-WMMA HC down_inject + SiLU (HALO_Q8_0, N=256+4, K=8192)
//     LDS-staged prefetched weights + on-the-fly 2-cycle DPP Q8 activation quantization,
//     r-outer inner loop (halves s_a/s_dw LDS reads!), 0 spills, 2 blocks/CU!
// ============================================================================
__global__ void __launch_bounds__(256) k_hc_down_inj_w8a8_256x32(
    const uint8_t* __restrict__ W, size_t w_rb,
    const __half* __restrict__ X,
    __half* __restrict__ lo_silu_fp16,
    float* __restrict__ lo_inj_f32,
    int T, int K, float inv_hc, bool has_inj)
{
    constexpr int BK = 2;
    constexpr int EPI_STRIDE = 256 + 8;
    constexpr int EPI_HALFS  = 32 * EPI_STRIDE; // 16,896 B

    int bt = blockIdx.x << 5; // 32 tokens/block
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 32;

    __shared__ __attribute__((aligned(16))) union {
        struct {
            int32x4_t s_a[BK][16][2][16]; // [kb][row_tile][k16][rl]   = 16,384 B
            int32x4_t s_a_inj[BK][2][16]; // [kb][k16][rl]             =  1,024 B
            int32x4_t s_b[BK][2][2][16];  // [kb][tok_tile][k16][tl]   =  2,048 B
            float     s_dw[BK][16][16];   // [kb][row_tile][sc_idx]    =  2,048 B
            float     s_dw_inj[BK][16];   // [kb][sc_idx]              =    128 B
            float     s_dx[BK][2][16];    // [kb][tok_tile][tl]        =    256 B
        } st;
        __half s_out[EPI_HALFS];
    } sh;

    int w_rr0    = tid >> 1;
    int w_k32    = tid & 1;
    int w_rs0    = w_rr0 >> 4;
    int w_rl     = w_rr0 & 15;
    int w_sc_idx = ((w_rl & 1) << 3) | (w_rl >> 1);
    const uint8_t* w_p0 = W + size_t(w_rr0) * w_rb;
    const uint8_t* w_p1 = W + size_t(w_rr0 + 128) * w_rb;
    const uint8_t* w_pi = (has_inj && w_rr0 < 4) ? (W + size_t(256 + w_rr0) * w_rb) : nullptr;
    if (tid < 32) {
        sh.st.s_dw_inj[tid >> 4][tid & 15] = 0.0f;
    }

    int x_t   = tid >> 3;
    int x_kb  = (tid >> 2) & 1;
    int x_q   = tid & 3;
    int x_tt  = x_t >> 4;
    int x_tl  = x_t & 15;
    int x_k16 = x_q >> 1;
    int x_h8  = x_q & 1;
    const __half* x_src = (bt + x_t < T) ? (X + size_t(bt + x_t) * K + x_kb * 32 + x_q * 8) : nullptr;

    int32x4_t r_q0_lo, r_q0_hi, r_q1_lo, r_q1_hi;
    __half    r_d0 = __float2half(0.0f), r_d1 = __float2half(0.0f);
    uint4     x_raw;

    auto fetch_stage = [&](int kb0) {
        int kb = kb0 + w_k32;
        size_t qoff = size_t(kb) << 5;
        r_q0_lo = *reinterpret_cast<const int32x4_t*>(w_p0 + qoff);
        r_q0_hi = *reinterpret_cast<const int32x4_t*>(w_p0 + qoff + 16);
        r_d0    = reinterpret_cast<const __half*>(w_p0 + sc_off)[kb];
        r_q1_lo = *reinterpret_cast<const int32x4_t*>(w_p1 + qoff);
        r_q1_hi = *reinterpret_cast<const int32x4_t*>(w_p1 + qoff + 16);
        r_d1    = reinterpret_cast<const __half*>(w_p1 + sc_off)[kb];
        x_raw = x_src ? *reinterpret_cast<const uint4*>(x_src + kb0 * 32) : make_uint4(0, 0, 0, 0);
    };

    auto commit_stage = [&](int kb0) {
        sh.st.s_a[w_k32][w_rs0][0][w_rl]       = r_q0_lo;
        sh.st.s_a[w_k32][w_rs0][1][w_rl]       = r_q0_hi;
        sh.st.s_dw[w_k32][w_rs0][w_sc_idx]     = __half2float(r_d0);
        sh.st.s_a[w_k32][w_rs0 + 8][0][w_rl]   = r_q1_lo;
        sh.st.s_a[w_k32][w_rs0 + 8][1][w_rl]   = r_q1_hi;
        sh.st.s_dw[w_k32][w_rs0 + 8][w_sc_idx] = __half2float(r_d1);
        if (w_pi) {
            int kb = kb0 + w_k32;
            size_t qoff = size_t(kb) << 5;
            sh.st.s_a_inj[w_k32][0][w_rl]  = *reinterpret_cast<const int32x4_t*>(w_pi + qoff);
            sh.st.s_a_inj[w_k32][1][w_rl]  = *reinterpret_cast<const int32x4_t*>(w_pi + qoff + 16);
            sh.st.s_dw_inj[w_k32][w_sc_idx] = __half2float(reinterpret_cast<const __half*>(w_pi + sc_off)[kb]);
        }
        __half2 h[4];
        memcpy(h, &x_raw, 16);
        float f[8];
        float mx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p = __half22float2(h[i]);
            f[2 * i + 0] = p.x;
            f[2 * i + 1] = p.y;
            mx = fmaxf(mx, fmaxf(fabsf(p.x), fabsf(p.y)));
        }
        mx = fmaxf(mx, wmma_xor_lane_f(mx, 1));
        mx = fmaxf(mx, wmma_xor_lane_f(mx, 2));
        float dx    = mx * (1.0f / 127.0f);
        float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        uint2 u;
        u.x = wmma_pack_i8x4(f[0], f[1], f[2], f[3], inv_d);
        u.y = wmma_pack_i8x4(f[4], f[5], f[6], f[7], inv_d);
        reinterpret_cast<uint2*>(&sh.st.s_b[x_kb][x_tt][x_k16][x_tl])[x_h8] = u;
        if (x_q == 0) sh.st.s_dx[x_kb][x_tt][x_tl] = dx;
    };

    float acc[2][2][8];
    float acci[2][2];
    #pragma unroll
    for (int r = 0; r < 2; ++r)
        #pragma unroll
        for (int j = 0; j < 2; ++j)
            #pragma unroll
            for (int l = 0; l < 8; ++l) acc[r][j][l] = 0.0f;
    acci[0][0] = 0.0f; acci[0][1] = 0.0f; acci[1][0] = 0.0f; acci[1][1] = 0.0f;

    fetch_stage(0);
    for (int kb0 = 0; kb0 < nb; kb0 += BK) {
        commit_stage(kb0);
        __syncthreads();
        if (kb0 + BK < nb) fetch_stage(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);

        // r-outer loop: reads s_a & s_dw ONCE per row-tile and reuses across BOTH token tiles j=0,1!
        #pragma unroll 1
        for (int kb = 0; kb < BK; ++kb) {
            #pragma unroll
            for (int r = 0; r < 2; ++r) {
                int rs = wave * 2 + r;
                int32x4_t a0 = sh.st.s_a[kb][rs][0][sub_lane];
                int32x4_t a1 = sh.st.s_a[kb][rs][1][sub_lane];
                float4 d_lo = *reinterpret_cast<const float4*>(&sh.st.s_dw[kb][rs][half_id * 8]);
                float4 d_hi = *reinterpret_cast<const float4*>(&sh.st.s_dw[kb][rs][half_id * 8 + 4]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int32x4_t b0 = sh.st.s_b[kb][j][0][sub_lane];
                    int32x4_t b1 = sh.st.s_b[kb][j][1][sub_lane];
                    float dx = sh.st.s_dx[kb][j][sub_lane];
                    int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, c, false);
                    acc[r][j][0] = fmaf(d_lo.x * dx, float(c[0]), acc[r][j][0]);
                    acc[r][j][1] = fmaf(d_lo.y * dx, float(c[1]), acc[r][j][1]);
                    acc[r][j][2] = fmaf(d_lo.z * dx, float(c[2]), acc[r][j][2]);
                    acc[r][j][3] = fmaf(d_lo.w * dx, float(c[3]), acc[r][j][3]);
                    acc[r][j][4] = fmaf(d_hi.x * dx, float(c[4]), acc[r][j][4]);
                    acc[r][j][5] = fmaf(d_hi.y * dx, float(c[5]), acc[r][j][5]);
                    acc[r][j][6] = fmaf(d_hi.z * dx, float(c[6]), acc[r][j][6]);
                    acc[r][j][7] = fmaf(d_hi.w * dx, float(c[7]), acc[r][j][7]);
                }
                __builtin_amdgcn_sched_barrier(0);
            }
            if (has_inj && wave == 0) {
                int32x4_t ai0 = sh.st.s_a_inj[kb][0][sub_lane];
                int32x4_t ai1 = sh.st.s_a_inj[kb][1][sub_lane];
                float di0 = sh.st.s_dw_inj[kb][half_id * 8 + 0];
                float di1 = sh.st.s_dw_inj[kb][half_id * 8 + 1];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int32x4_t b0 = sh.st.s_b[kb][j][0][sub_lane];
                    int32x4_t b1 = sh.st.s_b[kb][j][1][sub_lane];
                    float dx = sh.st.s_dx[kb][j][sub_lane];
                    int32x8_t ci = {0, 0, 0, 0, 0, 0, 0, 0};
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ai0, true, b0, ci, false);
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ai1, true, b1, ci, false);
                    acci[j][0] = fmaf(di0 * dx, float(ci[0]), acci[j][0]);
                    acci[j][1] = fmaf(di1 * dx, float(ci[1]), acci[j][1]);
                }
            }
        }
        __syncthreads();
    }

    // Apply SiLU + transpose through LDS for coalesced 16B uint4 stores to lo_silu_fp16!
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int tr = j * 16 + sub_lane;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v0 = acc[0][j][i] * inv_hc;
            float v1 = acc[1][j][i] * inv_hc;
            sh.s_out[tr * EPI_STRIDE + wave * 32 + 2 * i + half_id]      = __float2half(v0 / (1.0f + __expf(-v0)));
            sh.s_out[tr * EPI_STRIDE + wave * 32 + 16 + 2 * i + half_id] = __float2half(v1 / (1.0f + __expf(-v1)));
        }
        if (has_inj && wave == 0 && lo_inj_f32 && bt + tr < T) {
            lo_inj_f32[size_t(bt + tr) * 260 + 256 + 0 + half_id] = acci[j][0] * inv_hc;
            lo_inj_f32[size_t(bt + tr) * 260 + 256 + 2 + half_id] = acci[j][1] * inv_hc;
        }
    }
    __syncthreads();
    #pragma unroll
    for (int unit = 0; unit < 4; ++unit) {
        int flat = unit * 256 + tid;
        int tr = flat >> 5;
        int c8 = (flat & 31) * 8;
        int tok = bt + tr;
        if (tok < T) {
            *reinterpret_cast<uint4*>(lo_silu_fp16 + size_t(tok) * 256 + c8) =
                *reinterpret_cast<const uint4*>(sh.s_out + tr * EPI_STRIDE + c8);
        }
    }
}

// ============================================================================
// 0c. Fused W8A8 INT8-WMMA HC Down+Inject+SiLU for hc_lr=320 (Qwen3.8-Flash-Next)
//     Grid: dim3((T + 31) / 32, 2), Block: 256 (8 waves).
//     by=0 computes rows 0..159; by=1 computes rows 160..319 (+ 4 inj rows 320..323).
//     LDS: ~15 KB (fits 4 blocks/CU), 32-row-per-wave max (0 spills), 2x INT8 WMMA rate!
// ============================================================================
__global__ void __launch_bounds__(256) k_hc_down_inj_w8a8_tile160x32(
    const uint8_t* __restrict__ W, size_t w_rb,
    const __half* __restrict__ X,
    __half* __restrict__ lo_silu_fp16,
    float* __restrict__ lo_inj_f32,
    int T, int K, float inv_hc, bool has_inj)
{
    constexpr int BK = 2;
    constexpr int EPI_STRIDE = 160 + 8;           // 168 halfs (16B aligned!)
    constexpr int EPI_HALFS  = 32 * EPI_STRIDE;   // 10,752 B

    int bt       = blockIdx.x << 5; // 32 tokens/block
    int by       = blockIdx.y;      // 0 -> rows 0..159, 1 -> rows 160..319 (+ inj)
    int row_base = by * 160;
    bool do_inj  = has_inj && (by == 1);

    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 32;

    __shared__ __attribute__((aligned(16))) union {
        struct {
            int32x4_t s_a[BK][10][2][16]; // [kb][row_tile 0..9][k16][rl] = 10,240 B
            int32x4_t s_a_inj[BK][2][16]; // [kb][k16][rl]                 =  1,024 B
            int32x4_t s_b[BK][2][2][16];  // [kb][tok_tile][k16][tl]       =  2,048 B
            float     s_dw[BK][10][16];   // [kb][row_tile][sc_idx]        =  1,280 B
            float     s_dw_inj[BK][16];   // [kb][sc_idx]                  =    128 B
            float     s_dx[BK][2][16];    // [kb][tok_tile][tl]            =    256 B
        } st;
        __half s_out[EPI_HALFS];
    } sh;

    int w_rr0    = tid >> 1; // 0..127
    int w_k32    = tid & 1;  // 0..1
    int w_rs0    = w_rr0 >> 4;
    int w_rl     = w_rr0 & 15;
    int w_sc_idx = ((w_rl & 1) << 3) | (w_rl >> 1);
    const uint8_t* w_p0 = W + size_t(row_base + w_rr0) * w_rb;
    const uint8_t* w_p1 = (w_rr0 < 32) ? (W + size_t(row_base + 128 + w_rr0) * w_rb) : nullptr;
    const uint8_t* w_pi = (do_inj && w_rr0 < 4) ? (W + size_t(320 + w_rr0) * w_rb) : nullptr;
    if (tid < 32) {
        sh.st.s_dw_inj[tid >> 4][tid & 15] = 0.0f;
    }

    int x_t   = tid >> 3;
    int x_kb  = (tid >> 2) & 1;
    int x_q   = tid & 3;
    int x_tt  = x_t >> 4;
    int x_tl  = x_t & 15;
    int x_k16 = x_q >> 1;
    int x_h8  = x_q & 1;
    const __half* x_src = (bt + x_t < T) ? (X + size_t(bt + x_t) * K + x_kb * 32 + x_q * 8) : nullptr;

    int32x4_t r_q0_lo, r_q0_hi, r_q1_lo = {}, r_q1_hi = {};
    __half    r_d0 = __float2half(0.0f), r_d1 = __float2half(0.0f);
    uint4     x_raw;

    auto fetch_stage = [&](int kb0) {
        int kb = kb0 + w_k32;
        size_t qoff = size_t(kb) << 5;
        r_q0_lo = *reinterpret_cast<const int32x4_t*>(w_p0 + qoff);
        r_q0_hi = *reinterpret_cast<const int32x4_t*>(w_p0 + qoff + 16);
        r_d0    = reinterpret_cast<const __half*>(w_p0 + sc_off)[kb];
        if (w_p1) {
            r_q1_lo = *reinterpret_cast<const int32x4_t*>(w_p1 + qoff);
            r_q1_hi = *reinterpret_cast<const int32x4_t*>(w_p1 + qoff + 16);
            r_d1    = reinterpret_cast<const __half*>(w_p1 + sc_off)[kb];
        }
        x_raw = x_src ? *reinterpret_cast<const uint4*>(x_src + kb0 * 32) : make_uint4(0, 0, 0, 0);
    };

    auto commit_stage = [&](int kb0) {
        sh.st.s_a[w_k32][w_rs0][0][w_rl]   = r_q0_lo;
        sh.st.s_a[w_k32][w_rs0][1][w_rl]   = r_q0_hi;
        sh.st.s_dw[w_k32][w_rs0][w_sc_idx] = __half2float(r_d0);
        if (w_p1) {
            sh.st.s_a[w_k32][w_rs0 + 8][0][w_rl]   = r_q1_lo;
            sh.st.s_a[w_k32][w_rs0 + 8][1][w_rl]   = r_q1_hi;
            sh.st.s_dw[w_k32][w_rs0 + 8][w_sc_idx] = __half2float(r_d1);
        }
        if (w_pi) {
            int kb = kb0 + w_k32;
            size_t qoff = size_t(kb) << 5;
            sh.st.s_a_inj[w_k32][0][w_rl]   = *reinterpret_cast<const int32x4_t*>(w_pi + qoff);
            sh.st.s_a_inj[w_k32][1][w_rl]   = *reinterpret_cast<const int32x4_t*>(w_pi + qoff + 16);
            sh.st.s_dw_inj[w_k32][w_sc_idx] = __half2float(reinterpret_cast<const __half*>(w_pi + sc_off)[kb]);
        }
        __half2 h[4];
        memcpy(h, &x_raw, 16);
        float f[8];
        float mx = 0.0f;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float2 p = __half22float2(h[i]);
            f[2 * i + 0] = p.x;
            f[2 * i + 1] = p.y;
            mx = fmaxf(mx, fmaxf(fabsf(p.x), fabsf(p.y)));
        }
        mx = fmaxf(mx, wmma_xor_lane_f(mx, 1));
        mx = fmaxf(mx, wmma_xor_lane_f(mx, 2));
        float dx    = mx * (1.0f / 127.0f);
        float inv_d = (mx > 0.0f) ? (127.0f / mx) : 0.0f;
        uint2 u;
        u.x = wmma_pack_i8x4(f[0], f[1], f[2], f[3], inv_d);
        u.y = wmma_pack_i8x4(f[4], f[5], f[6], f[7], inv_d);
        reinterpret_cast<uint2*>(&sh.st.s_b[x_kb][x_tt][x_k16][x_tl])[x_h8] = u;
        if (x_q == 0) sh.st.s_dx[x_kb][x_tt][x_tl] = dx;
    };

    float acc0[2][8], acc1[2][8];
    float acci[2][2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        #pragma unroll
        for (int l = 0; l < 8; ++l) { acc0[j][l] = 0.0f; acc1[j][l] = 0.0f; }
        acci[j][0] = 0.0f; acci[j][1] = 0.0f;
    }

    fetch_stage(0);
    for (int kb0 = 0; kb0 < nb; kb0 += BK) {
        commit_stage(kb0);
        __syncthreads();
        if (kb0 + BK < nb) fetch_stage(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);

        #pragma unroll 1
        for (int kb = 0; kb < BK; ++kb) {
            {
                int rs = wave; // 0..7
                int32x4_t a0 = sh.st.s_a[kb][rs][0][sub_lane];
                int32x4_t a1 = sh.st.s_a[kb][rs][1][sub_lane];
                float4 d_lo = *reinterpret_cast<const float4*>(&sh.st.s_dw[kb][rs][half_id * 8]);
                float4 d_hi = *reinterpret_cast<const float4*>(&sh.st.s_dw[kb][rs][half_id * 8 + 4]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int32x4_t b0 = sh.st.s_b[kb][j][0][sub_lane];
                    int32x4_t b1 = sh.st.s_b[kb][j][1][sub_lane];
                    float dx = sh.st.s_dx[kb][j][sub_lane];
                    int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, c, false);
                    acc0[j][0] = fmaf(d_lo.x * dx, float(c[0]), acc0[j][0]);
                    acc0[j][1] = fmaf(d_lo.y * dx, float(c[1]), acc0[j][1]);
                    acc0[j][2] = fmaf(d_lo.z * dx, float(c[2]), acc0[j][2]);
                    acc0[j][3] = fmaf(d_lo.w * dx, float(c[3]), acc0[j][3]);
                    acc0[j][4] = fmaf(d_hi.x * dx, float(c[4]), acc0[j][4]);
                    acc0[j][5] = fmaf(d_hi.y * dx, float(c[5]), acc0[j][5]);
                    acc0[j][6] = fmaf(d_hi.z * dx, float(c[6]), acc0[j][6]);
                    acc0[j][7] = fmaf(d_hi.w * dx, float(c[7]), acc0[j][7]);
                }
            }
            if (wave < 2) {
                int rs = 8 + wave; // 8..9
                int32x4_t a0 = sh.st.s_a[kb][rs][0][sub_lane];
                int32x4_t a1 = sh.st.s_a[kb][rs][1][sub_lane];
                float4 d_lo = *reinterpret_cast<const float4*>(&sh.st.s_dw[kb][rs][half_id * 8]);
                float4 d_hi = *reinterpret_cast<const float4*>(&sh.st.s_dw[kb][rs][half_id * 8 + 4]);
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int32x4_t b0 = sh.st.s_b[kb][j][0][sub_lane];
                    int32x4_t b1 = sh.st.s_b[kb][j][1][sub_lane];
                    float dx = sh.st.s_dx[kb][j][sub_lane];
                    int32x8_t c = {0, 0, 0, 0, 0, 0, 0, 0};
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a0, true, b0, c, false);
                    c = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, a1, true, b1, c, false);
                    acc1[j][0] = fmaf(d_lo.x * dx, float(c[0]), acc1[j][0]);
                    acc1[j][1] = fmaf(d_lo.y * dx, float(c[1]), acc1[j][1]);
                    acc1[j][2] = fmaf(d_lo.z * dx, float(c[2]), acc1[j][2]);
                    acc1[j][3] = fmaf(d_lo.w * dx, float(c[3]), acc1[j][3]);
                    acc1[j][4] = fmaf(d_hi.x * dx, float(c[4]), acc1[j][4]);
                    acc1[j][5] = fmaf(d_hi.y * dx, float(c[5]), acc1[j][5]);
                    acc1[j][6] = fmaf(d_hi.z * dx, float(c[6]), acc1[j][6]);
                    acc1[j][7] = fmaf(d_hi.w * dx, float(c[7]), acc1[j][7]);
                }
            } else if (do_inj && wave == 2) {
                int32x4_t ai0 = sh.st.s_a_inj[kb][0][sub_lane];
                int32x4_t ai1 = sh.st.s_a_inj[kb][1][sub_lane];
                float di0 = sh.st.s_dw_inj[kb][half_id * 8 + 0];
                float di1 = sh.st.s_dw_inj[kb][half_id * 8 + 1];
                #pragma unroll
                for (int j = 0; j < 2; ++j) {
                    int32x4_t b0 = sh.st.s_b[kb][j][0][sub_lane];
                    int32x4_t b1 = sh.st.s_b[kb][j][1][sub_lane];
                    float dx = sh.st.s_dx[kb][j][sub_lane];
                    int32x8_t ci = {0, 0, 0, 0, 0, 0, 0, 0};
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ai0, true, b0, ci, false);
                    ci = __builtin_amdgcn_wmma_i32_16x16x16_iu8_w32(true, ai1, true, b1, ci, false);
                    acci[j][0] = fmaf(di0 * dx, float(ci[0]), acci[j][0]);
                    acci[j][1] = fmaf(di1 * dx, float(ci[1]), acci[j][1]);
                }
            }
            __builtin_amdgcn_sched_barrier(0);
        }
        __syncthreads();
    }

    // Apply SiLU + transpose through LDS for coalesced 16B uint4 stores to lo_silu_fp16[tok, row_base..row_base+159]
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int tr = j * 16 + sub_lane;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float v0 = acc0[j][i] * inv_hc;
            sh.s_out[tr * EPI_STRIDE + wave * 16 + 2 * i + half_id] = __float2half(v0 / (1.0f + __expf(-v0)));
            if (wave < 2) {
                float v1 = acc1[j][i] * inv_hc;
                sh.s_out[tr * EPI_STRIDE + (8 + wave) * 16 + 2 * i + half_id] = __float2half(v1 / (1.0f + __expf(-v1)));
            }
        }
        if (do_inj && wave == 2 && lo_inj_f32 && bt + tr < T) {
            lo_inj_f32[size_t(bt + tr) * 324 + 320 + 0 + half_id] = acci[j][0] * inv_hc;
            lo_inj_f32[size_t(bt + tr) * 324 + 320 + 2 + half_id] = acci[j][1] * inv_hc;
        }
    }
    __syncthreads();
    // 32 tokens * (160/8 = 20 uint4) = 640 uint4 stores
    for (int flat = tid; flat < 640; flat += 256) {
        int tr = flat / 20;
        int c8 = (flat - tr * 20) * 8;
        int tok = bt + tr;
        if (tok < T) {
            *reinterpret_cast<uint4*>(lo_silu_fp16 + size_t(tok) * 320 + row_base + c8) =
                *reinterpret_cast<const uint4*>(sh.s_out + tr * EPI_STRIDE + c8);
        }
    }
}

// ============================================================================
// 1. Register-Weight HALO_Q4_{0,1,1_64} -> FP16 WMMA GEMM (128x128, BK=2, 0 spills!)
//    Fallback for N > 12288 (e.g. lm_head) or T < 256.
// ============================================================================
template<int QMODE>
__global__ void __launch_bounds__(256) k_gemm_halo_q4_wmma_128x128(
    const uint8_t* __restrict__ W, size_t w_rb,
    const __half* __restrict__ X,
    float* __restrict__ Y, int N, int T, int K, float scale)
{
    constexpr bool IS_Q4_1 = (QMODE == 1 || QMODE == 2);
    constexpr int BN = 128;
    constexpr int BK = 2;
    constexpr int ACT_STRIDE = BN + 1;
    constexpr int ACT_U4 = BK * 4 * ACT_STRIDE;
    constexpr int EPI_TOKENS = 32;
    constexpr int EPI_STRIDE = 128 + 4;
    constexpr int EPI_FLOATS = EPI_TOKENS * EPI_STRIDE;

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

    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int f_c = half_id ^ (sub_lane & 1);
    int w_n = (wave & 3) * 32;
    int w_t = (wave >> 2) * 64;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 16;

    __shared__ __attribute__((aligned(16))) union {
        uint4 s_act[ACT_U4];
        float s_out[EPI_FLOATS];
    } sh;

    int row0 = bn + w_n + sub_lane;
    int row1 = row0 + 16;
    const uint8_t* w_r0 = (row0 < N) ? (W + size_t(row0) * w_rb) : nullptr;
    const uint8_t* w_r1 = (row1 < N) ? (W + size_t(row1) * w_rb) : nullptr;
    int live_tok_tiles = min(4, max(0, (T - (bt + w_t) + 15) >> 4));

    int x_t0 = tid >> 3;
    int x_sub = tid & 7;
    int x_kb = x_sub >> 2;

    auto load_dm = [&](const uint8_t* rp, int b) -> __half2 {
        if (!rp) return __floats2half2_rn(0.0f, 0.0f);
        if constexpr (QMODE == 2) return reinterpret_cast<const __half2*>(rp + sc_off)[b >> 1];
        else if constexpr (QMODE == 1) return reinterpret_cast<const __half2*>(rp + sc_off)[b];
        else { int sb = (QMODE == 3) ? (b >> 1) : b; __half d = reinterpret_cast<const __half*>(rp + sc_off)[sb]; return __halves2half2(d, d); }
    };

    uint4   wq0[2][BK], wq1[2][BK];
    __half2 dm0[2][BK], dm1[2][BK];
    uint4   a_data[4];

    auto fetch_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int b = 0; b < BK; ++b) {
            int kb = kb0 + b;
            if (w_r0 && kb < nb) {
                wq0[S][b] = *reinterpret_cast<const uint4*>(w_r0 + (kb << 4));
                if constexpr (QMODE == 2 || QMODE == 3) { if (b == 0) dm0[S][0] = load_dm(w_r0, kb); dm0[S][b] = dm0[S][0]; }
                else dm0[S][b] = load_dm(w_r0, kb);
            } else { wq0[S][b] = make_uint4(0,0,0,0); dm0[S][b] = __floats2half2_rn(0.0f, 0.0f); }
            if (w_r1 && kb < nb) {
                wq1[S][b] = *reinterpret_cast<const uint4*>(w_r1 + (kb << 4));
                if constexpr (QMODE == 2 || QMODE == 3) { if (b == 0) dm1[S][0] = load_dm(w_r1, kb); dm1[S][b] = dm1[S][0]; }
                else dm1[S][b] = load_dm(w_r1, kb);
            } else { wq1[S][b] = make_uint4(0,0,0,0); dm1[S][b] = __floats2half2_rn(0.0f, 0.0f); }
        }
        bool k_ok = (kb0 + x_kb < nb);
        int x_koff = kb0 * 32 + x_sub * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int t = bt + x_t0 + i * 32;
            a_data[i] = (k_ok && t < T)
                ? *reinterpret_cast<const uint4*>(X + size_t(t) * K + x_koff)
                : make_uint4(0, 0, 0, 0);
        }
    };

    f32x8 acc[2][4];
    #pragma unroll
    for (int ir = 0; ir < 2; ++ir) for (int j = 0; j < 4; ++j) acc[ir][j] = {};

    auto compute_stage = [&]<int S>() {
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            f16x16 a0_lo, a0_hi, a1_lo, a1_hi;
            wmma_decode_q4_pair_reg(wq0[S][kb], dm0[S][kb], f_c, IS_Q4_1, a0_lo, a0_hi);
            wmma_decode_q4_pair_reg(wq1[S][kb], dm1[S][kb], f_c, IS_Q4_1, a1_lo, a1_hi);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) continue;
                const uint4* frag = sh.s_act + (kb * 4) * ACT_STRIDE + w_t + j * 16 + sub_lane;
                uint4 bv[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) bv[q] = frag[q * ACT_STRIDE];
                f16x16 b_lo, b_hi;
                memcpy(&b_lo, &bv[0], 32);
                memcpy(&b_hi, &bv[2], 32);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0_lo, b_lo, acc[0][j]);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0_hi, b_hi, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1_lo, b_lo, acc[1][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1_hi, b_hi, acc[1][j]);
            }
        }
    };

    auto run_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sh.s_act[x_sub * ACT_STRIDE + x_t0 + i * 32] = a_data[i];
        __syncthreads();
        if (kb0 + BK < nb) fetch_stage.template operator()<1 - S>(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage.template operator()<S>();
        __syncthreads();
    };

    fetch_stage.template operator()<0>(0);
    for (int kb0 = 0; kb0 < nb; kb0 += 2 * BK) {
        run_stage.template operator()<0>(kb0);
        if (kb0 + BK < nb) run_stage.template operator()<1>(kb0 + BK);
    }

    int wt_grp = wave >> 2;
    #pragma unroll
    for (int tg = 0; tg < 2; ++tg) {
        #pragma unroll
        for (int p = 0; p < 2; ++p) {
            int tok_base = bt + tg * 64 + p * 32;
            if (tok_base >= T) break;
            if (tg > 0 || p > 0) __syncthreads();
            if (wt_grp == tg) {
                #pragma unroll
                for (int jj = 0; jj < 2; ++jj) {
                    int j = p * 2 + jj;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        sh.s_out[(jj * 16 + sub_lane) * EPI_STRIDE + w_n + 2 * i + half_id]      = acc[0][j][i] * scale;
                        sh.s_out[(jj * 16 + sub_lane) * EPI_STRIDE + w_n + 16 + 2 * i + half_id] = acc[1][j][i] * scale;
                    }
                }
            }
            __syncthreads();
            #pragma unroll
            for (int unit = 0; unit < 4; ++unit) {
                int flat = unit * 256 + tid;
                int tr = flat >> 5;
                int c4 = flat & 31;
                int tok = tok_base + tr;
                int col = bn + c4 * 4;
                if (tok < T && col < N) {
                    const float* src = sh.s_out + tr * EPI_STRIDE + c4 * 4;
                    float* dst = Y + size_t(tok) * N + col;
                    if (col + 4 <= N) {
                        *reinterpret_cast<float4*>(dst) = *reinterpret_cast<const float4*>(src);
                    } else {
                        for (int e = 0; e < 4 && col + e < N; ++e) dst[e] = src[e];
                    }
                }
            }
        }
    }
}

// 64x64 variant for smaller N (<= 512) or smaller T (<= 128): 128 threads (4 waves, 2x2 WMMA = 32x32/wave)
template<int QMODE>
__global__ void __launch_bounds__(128, 4) k_gemm_halo_q4_wmma_64x64(
    const uint8_t* __restrict__ W, size_t w_rb,
    const __half* __restrict__ X,
    float* __restrict__ Y, int N, int T, int K, float scale)
{
    constexpr bool IS_Q4_1 = (QMODE == 1 || QMODE == 2);
    int bn = blockIdx.x << 6, bt = blockIdx.y << 6;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int w_n = (wave & 1) * 32, w_t = (wave >> 1) * 32;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 16;

    __shared__ __half sW[64][40], sX[64][40];
    f32x8 c[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) c[i][j] = {};

    int lr = tid >> 1, lhi = tid & 1, ln15 = lane & 15;
    const uint8_t* w_row = (bn + lr < N) ? (W + size_t(bn + lr) * w_rb) : nullptr;
    const __half*  x_row = (bt + lr < T) ? (X + size_t(bt + lr) * K)    : nullptr;

    auto load_dm = [&](const uint8_t* rp, int b) -> __half2 {
        if (!rp) return __floats2half2_rn(0.0f, 0.0f);
        if constexpr (QMODE == 2) return reinterpret_cast<const __half2*>(rp + sc_off)[b >> 1];
        else if constexpr (QMODE == 1) return reinterpret_cast<const __half2*>(rp + sc_off)[b];
        else { int sb = (QMODE == 3) ? (b >> 1) : b; __half d = reinterpret_cast<const __half*>(rp + sc_off)[sb]; return __halves2half2(d, d); }
    };

    uint2   q8_cur = w_row ? *reinterpret_cast<const uint2*>(w_row + (lhi << 3)) : make_uint2(0, 0);
    __half2 dm_cur = load_dm(w_row, 0);
    uint4   x0_cur = x_row ? reinterpret_cast<const uint4*>(x_row + lhi * 16)[0] : make_uint4(0,0,0,0);
    uint4   x1_cur = x_row ? reinterpret_cast<const uint4*>(x_row + lhi * 16)[1] : make_uint4(0,0,0,0);

    for (int b = 0; b < nb; ++b) {
        if (w_row) wmma_unpack_q4_16<IS_Q4_1>(q8_cur, dm_cur, lhi, &sW[lr][0]);
        else { uint4* wd = reinterpret_cast<uint4*>(&sW[lr][lhi * 16]); wd[0] = {0,0,0,0}; wd[1] = {0,0,0,0}; }
        { uint4* xd = reinterpret_cast<uint4*>(&sX[lr][lhi * 16]); xd[0] = x0_cur; xd[1] = x1_cur; }
        __syncthreads();

        int bnxt = b + 1;
        if (bnxt < nb) {
            if (w_row) { q8_cur = *reinterpret_cast<const uint2*>(w_row + (bnxt << 4) + (lhi << 3)); dm_cur = load_dm(w_row, bnxt); }
            if (x_row) { const uint4* xs = reinterpret_cast<const uint4*>(x_row + (bnxt << 5) + lhi * 16); x0_cur = xs[0]; x1_cur = xs[1]; }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k0 = ks * 16;
            f16x16 b0 = lds_load_f16x16(&sW[w_n + ln15][k0]);
            f16x16 b1 = lds_load_f16x16(&sW[w_n + 16 + ln15][k0]);
            f16x16 a0 = lds_load_f16x16(&sX[w_t + ln15][k0]);
            f16x16 a1 = lds_load_f16x16(&sX[w_t + 16 + ln15][k0]);
            c[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c[0][0]);
            c[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c[0][1]);
            c[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c[1][0]);
            c[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c[1][1]);
        }
        __syncthreads();
    }

    int hi = lane >> 4;
    #pragma unroll
    for (int it = 0; it < 2; ++it) for (int i = 0; i < 8; ++i) {
        int t = bt + w_t + it * 16 + i * 2 + hi;
        if (t < T) {
            float* yr = Y + size_t(t) * N;
            int n0 = bn + w_n + ln15, n1 = n0 + 16;
            if (n0 < N) yr[n0] = c[it][0][i] * scale;
            if (n1 < N) yr[n1] = c[it][1][i] * scale;
        }
    }
}

// ============================================================================
// 2. Fused HC Prefill WMMA Kernels (HALO_Q8_0 -> zero d_w_fp16, zero 33MB d_y_fp16!)
// ============================================================================

// HC down_inject (HALO_Q8_0, N=260 or 256, K=8192): writes FP16 directly to Y16 [T, N]!
__global__ void __launch_bounds__(128, 4) k_gemm_halo_q8_wmma_64x64_fp16(
    const uint8_t* __restrict__ W, size_t w_rb,
    const __half* __restrict__ X,
    __half* __restrict__ Y16, int N, int T, int K, float scale)
{
    int bn = blockIdx.x << 6, bt = blockIdx.y << 6;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int w_n = (wave & 1) * 32, w_t = (wave >> 1) * 32;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 32;

    __shared__ __half sW[64][40], sX[64][40];
    f32x8 c[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) c[i][j] = {};

    int lr = tid >> 1, lhi = tid & 1, ln15 = lane & 15;
    const uint8_t* w_row = (bn + lr < N) ? (W + size_t(bn + lr) * w_rb) : nullptr;
    const __half*  x_row = (bt + lr < T) ? (X + size_t(bt + lr) * K)    : nullptr;

    uint4  q16_cur = w_row ? *reinterpret_cast<const uint4*>(w_row + lhi * 16) : make_uint4(0,0,0,0);
    __half d_cur   = w_row ? reinterpret_cast<const __half*>(w_row + sc_off)[0] : __float2half(0.0f);
    uint4  x0_cur  = x_row ? reinterpret_cast<const uint4*>(x_row + lhi * 16)[0] : make_uint4(0,0,0,0);
    uint4  x1_cur  = x_row ? reinterpret_cast<const uint4*>(x_row + lhi * 16)[1] : make_uint4(0,0,0,0);

    for (int b = 0; b < nb; ++b) {
        if (w_row) wmma_unpack_q8_16(q16_cur, d_cur, lhi, &sW[lr][0]);
        else { uint4* wd = reinterpret_cast<uint4*>(&sW[lr][lhi * 16]); wd[0] = {0,0,0,0}; wd[1] = {0,0,0,0}; }
        { uint4* xd = reinterpret_cast<uint4*>(&sX[lr][lhi * 16]); xd[0] = x0_cur; xd[1] = x1_cur; }
        __syncthreads();

        int bnxt = b + 1;
        if (bnxt < nb) {
            if (w_row) {
                q16_cur = *reinterpret_cast<const uint4*>(w_row + (bnxt << 5) + lhi * 16);
                d_cur   = reinterpret_cast<const __half*>(w_row + sc_off)[bnxt];
            }
            if (x_row) {
                const uint4* xs = reinterpret_cast<const uint4*>(x_row + (bnxt << 5) + lhi * 16);
                x0_cur = xs[0]; x1_cur = xs[1];
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k0 = ks * 16;
            f16x16 b0 = lds_load_f16x16(&sW[w_n + ln15][k0]);
            f16x16 b1 = lds_load_f16x16(&sW[w_n + 16 + ln15][k0]);
            f16x16 a0 = lds_load_f16x16(&sX[w_t + ln15][k0]);
            f16x16 a1 = lds_load_f16x16(&sX[w_t + 16 + ln15][k0]);
            c[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, c[0][0]);
            c[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, c[0][1]);
            c[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, c[1][0]);
            c[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, c[1][1]);
        }
        __syncthreads();
    }
    int hi = lane >> 4;
    #pragma unroll
    for (int it = 0; it < 2; ++it) for (int i = 0; i < 8; ++i) {
        int t = bt + w_t + it * 16 + i * 2 + hi;
        if (t < T) {
            __half* yr = Y16 + size_t(t) * N;
            int n0 = bn + w_n + ln15, n1 = n0 + 16;
            if (n0 < N) yr[n0] = __float2half(c[it][0][i] * scale);
            if (n1 < N) yr[n1] = __float2half(c[it][1][i] * scale);
        }
    }
}

// HC down_inject (HALO_Q8_0, N=260 or 256, K=8192): 128x128 WMMA -> writes FP16 directly to Y16 [T, N]!
__global__ void __launch_bounds__(256, 2) k_gemm_halo_q8_wmma_128x128_fp16(
    const uint8_t* __restrict__ W, size_t w_rb,
    const __half* __restrict__ X,
    __half* __restrict__ Y16, int N, int T, int K, float scale)
{
    int bn = blockIdx.x << 7, bt = blockIdx.y << 7;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int w_n = (wave & 3) * 32, w_t = (wave >> 2) * 64;
    int nb = K >> 5;
    size_t sc_off = size_t(nb) * 32;

    __shared__ __half sW[128][40], sX[128][40];
    f32x8 c[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) for (int j = 0; j < 2; ++j) c[i][j] = {};

    int lr = tid >> 1, lhi = tid & 1, ln15 = lane & 15;
    const uint8_t* w_row = (bn + lr < N) ? (W + size_t(bn + lr) * w_rb) : nullptr;
    const __half*  x_row = (bt + lr < T) ? (X + size_t(bt + lr) * K)    : nullptr;

    uint4  q16_cur = w_row ? *reinterpret_cast<const uint4*>(w_row + lhi * 16) : make_uint4(0,0,0,0);
    __half d_cur   = w_row ? reinterpret_cast<const __half*>(w_row + sc_off)[0] : __float2half(0.0f);
    uint4  x0_cur  = x_row ? reinterpret_cast<const uint4*>(x_row + lhi * 16)[0] : make_uint4(0,0,0,0);
    uint4  x1_cur  = x_row ? reinterpret_cast<const uint4*>(x_row + lhi * 16)[1] : make_uint4(0,0,0,0);

    for (int b = 0; b < nb; ++b) {
        if (w_row) wmma_unpack_q8_16(q16_cur, d_cur, lhi, &sW[lr][0]);
        else { uint4* wd = reinterpret_cast<uint4*>(&sW[lr][lhi * 16]); wd[0] = {0,0,0,0}; wd[1] = {0,0,0,0}; }
        { uint4* xd = reinterpret_cast<uint4*>(&sX[lr][lhi * 16]); xd[0] = x0_cur; xd[1] = x1_cur; }
        __syncthreads();

        int bnxt = b + 1;
        if (bnxt < nb) {
            if (w_row) {
                q16_cur = *reinterpret_cast<const uint4*>(w_row + (bnxt << 5) + lhi * 16);
                d_cur   = reinterpret_cast<const __half*>(w_row + sc_off)[bnxt];
            }
            if (x_row) {
                const uint4* xs = reinterpret_cast<const uint4*>(x_row + (bnxt << 5) + lhi * 16);
                x0_cur = xs[0]; x1_cur = xs[1];
            }
        }
        #pragma unroll
        for (int ks = 0; ks < 2; ++ks) {
            int k0 = ks * 16;
            f16x16 b0 = lds_load_f16x16(&sW[w_n + ln15][k0]);
            f16x16 b1 = lds_load_f16x16(&sW[w_n + 16 + ln15][k0]);
            #pragma unroll
            for (int it = 0; it < 4; ++it) {
                f16x16 a = lds_load_f16x16(&sX[w_t + it * 16 + ln15][k0]);
                c[it][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, c[it][0]);
                c[it][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, c[it][1]);
            }
        }
        __syncthreads();
    }
    int hi = lane >> 4;
    #pragma unroll
    for (int it = 0; it < 4; ++it) for (int i = 0; i < 8; ++i) {
        int t = bt + w_t + it * 16 + i * 2 + hi;
        if (t < T) {
            __half* yr = Y16 + size_t(t) * N;
            int n0 = bn + w_n + ln15, n1 = n0 + 16;
            if (n0 < N) yr[n0] = __float2half(c[it][0][i] * scale);
            if (n1 < N) yr[n1] = __float2half(c[it][1][i] * scale);
        }
    }
}

// FUSED Single-Pass Interleaved 4-Stream HC Up + Sigmoid + Gated Mean (HALO_Q8_0):
// Grid: dim3(D/64, (T+63)/64), Block: 256 (8 waves). Supports HC_LR = 256 (Qwen4) and 320 (Qwen3.8-FN).
// Loads lo_fp16 ONCE across all 4 streams (4x less lo_fp16 traffic!), ZERO sW LDS, BK=2,
// vectorized uint2 xn_fp16 reads, vectorized float4/uint2 outputs!
template<int HC_LR = 256>
__global__ void __launch_bounds__(256, 2) k_hc_up_gated_mean_wmma_q8_tiled(
    const uint8_t* __restrict__ W_up, size_t w_rb,
    const __half* __restrict__ lo_fp16,
    const __half* __restrict__ xn_fp16,
    float* __restrict__ mixed_f32,
    __half* __restrict__ mixed_fp16,
    int D, int T)
{
    constexpr int NB = HC_LR / 32;               // 8 for 256, 10 for 320
    constexpr int BN = 64;
    constexpr int BK = 2;
    constexpr int ACT_STRIDE = BN + 1;           // 65 uint4
    constexpr int ACT_U4 = BK * 4 * ACT_STRIDE;  // 520 uint4 = 8,320 B
    constexpr int G_STRIDE = 257;                // 16 * 257 floats = 16,448 B (zero bank conflicts!)
    constexpr size_t SC_OFF = size_t(NB) * 32;   // K=HC_LR -> nb=NB

    int bd = blockIdx.x << 6, bt = blockIdx.y << 6;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int f_c = half_id ^ (sub_lane & 1);
    int live_tok_tiles = min(4, (T - bt + 15) >> 4);

    __shared__ __attribute__((aligned(16))) union {
        uint4 s_act[2][ACT_U4]; // Double-buffered 16,640 B (same footprint as s_g -> 0 extra LDS!)
        float s_g[16 * G_STRIDE];
    } sh;

    // Interleaved 4 streams: r_inter = h_local*4 + s (256 rows = 64 hidden cols x 4 streams)
    int r0_i = wave * 32 + sub_lane;
    int r1_i = r0_i + 16;
    const uint8_t* w_r0 = W_up + size_t((r0_i & 3) * D + bd + (r0_i >> 2)) * w_rb;
    const uint8_t* w_r1 = W_up + size_t((r1_i & 3) * D + bd + (r1_i >> 2)) * w_rb;

    // 64 tokens * 2 K32-blocks * 4 uint4 / 256 threads = 2 uint4 per thread
    const __half* a_src[2];
    int a_slot[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int chunk = tid + i * 256;
        int t = chunk >> 3;
        int sub = chunk & 7;
        a_src[i] = (bt + t < T) ? (lo_fp16 + size_t(bt + t) * HC_LR + sub * 8) : nullptr;
        a_slot[i] = sub * ACT_STRIDE + t;
    }

    uint4  q0[2][BK], q1[2][BK];
    __half d0[2][BK], d1[2][BK];
    uint4  a_data[2];

    auto fetch_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int b = 0; b < BK; ++b) {
            int kb = kb0 + b;
            size_t qoff = (size_t(kb) << 5) + size_t(f_c) * 16;
            q0[S][b] = *reinterpret_cast<const uint4*>(w_r0 + qoff);
            q1[S][b] = *reinterpret_cast<const uint4*>(w_r1 + qoff);
            d0[S][b] = reinterpret_cast<const __half*>(w_r0 + SC_OFF)[kb];
            d1[S][b] = reinterpret_cast<const __half*>(w_r1 + SC_OFF)[kb];
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            a_data[i] = a_src[i] ? *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32) : make_uint4(0, 0, 0, 0);
        }
    };

    f32x8 acc[2][4];
    #pragma unroll
    for (int ir = 0; ir < 2; ++ir) for (int j = 0; j < 4; ++j) acc[ir][j] = {};

    auto compute_stage = [&]<int S>() {
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            f16x16 a0_lo, a0_hi, a1_lo, a1_hi;
            wmma_decode_q8_pair_reg(q0[S][kb], d0[S][kb], a0_lo, a0_hi);
            wmma_decode_q8_pair_reg(q1[S][kb], d1[S][kb], a1_lo, a1_hi);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) continue;
                const uint4* frag = sh.s_act[S] + (kb * 4) * ACT_STRIDE + j * 16 + sub_lane;
                uint4 bv[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) bv[q] = frag[q * ACT_STRIDE];
                f16x16 b_lo, b_hi;
                memcpy(&b_lo, &bv[0], 32);
                memcpy(&b_hi, &bv[2], 32);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0_lo, b_lo, acc[0][j]);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0_hi, b_hi, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1_lo, b_lo, acc[1][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1_hi, b_hi, acc[1][j]);
            }
        }
    };

    auto run_stage = [&]<int S>(int kb0) {
        sh.s_act[S][a_slot[0]] = a_data[0];
        sh.s_act[S][a_slot[1]] = a_data[1];
        __syncthreads();
        if (kb0 + BK < NB) fetch_stage.template operator()<1 - S>(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage.template operator()<S>();
    };

    fetch_stage.template operator()<0>(0);
    run_stage.template operator()<0>(0);
    run_stage.template operator()<1>(2);
    run_stage.template operator()<0>(4);
    run_stage.template operator()<1>(6);
    if constexpr (NB == 10) {
        run_stage.template operator()<0>(8);
    }
    __syncthreads();

    // Vectorized epilogue: 4 token tiles of 16 tokens -> 256 threads = 16 tokens x 16 float4-cols!
    int tok_l = tid >> 4;
    int h4 = (tid & 15) * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= live_tok_tiles) break;
        if (j > 0) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh.s_g[sub_lane * G_STRIDE + wave * 32 + 2 * i + half_id]      = acc[0][j][i];
            sh.s_g[sub_lane * G_STRIDE + wave * 32 + 16 + 2 * i + half_id] = acc[1][j][i];
        }
        __syncthreads();
        int tok = bt + j * 16 + tok_l;
        if (tok < T) {
            const float* g_row = sh.s_g + tok_l * G_STRIDE + h4 * 4;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint2 xu = *reinterpret_cast<const uint2*>(xn_fp16 + (size_t(tok) * 4 + s) * D + bd + h4);
                __half2 x01, x23;
                memcpy(&x01, &xu.x, 4); memcpy(&x23, &xu.y, 4);
                float2 f01 = __half22float2(x01), f23 = __half22float2(x23);
                v0 += f01.x / (1.0f + __expf(-g_row[0 * 4 + s]));
                v1 += f01.y / (1.0f + __expf(-g_row[1 * 4 + s]));
                v2 += f23.x / (1.0f + __expf(-g_row[2 * 4 + s]));
                v3 += f23.y / (1.0f + __expf(-g_row[3 * 4 + s]));
            }
            v0 *= 0.25f; v1 *= 0.25f; v2 *= 0.25f; v3 *= 0.25f;
            if (mixed_f32) {
                *reinterpret_cast<float4*>(mixed_f32 + size_t(tok) * D + bd + h4) = make_float4(v0, v1, v2, v3);
            }
            if (mixed_fp16) {
                __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
                uint2 ou; memcpy(&ou.x, &o01, 4); memcpy(&ou.y, &o23, 4);
                *reinterpret_cast<uint2*>(mixed_fp16 + size_t(tok) * D + bd + h4) = ou;
            }
        }
    }
}

// HALO_Q4_{0,1,1_64} Single-Pass Interleaved 4-Stream HC Up + Sigmoid + Gated Mean!
// Grid: dim3(D/64, (T+63)/64), Block: 256 (8 waves). Supports HC_LR = 256 (Qwen4) and 320 (Qwen3.8-FN).
template<int QMODE, int HC_LR = 256>
__global__ void __launch_bounds__(256, 2) k_hc_up_gated_mean_wmma_q4_tiled(
    const uint8_t* __restrict__ W_up, size_t w_rb,
    const __half* __restrict__ lo_fp16,
    const __half* __restrict__ xn_fp16,
    float* __restrict__ mixed_f32,
    __half* __restrict__ mixed_fp16,
    int D, int T)
{
    constexpr bool IS_Q4_1 = (QMODE == 1 || QMODE == 2);
    constexpr int NB = HC_LR / 32;               // 8 for 256, 10 for 320
    constexpr int BN = 64;
    constexpr int BK = 2;
    constexpr int ACT_STRIDE = BN + 1;
    constexpr int ACT_U4 = BK * 4 * ACT_STRIDE; // 8,320 B
    constexpr int G_STRIDE = 257;               // 16,448 B (zero bank conflicts!)
    constexpr size_t SC_OFF = size_t(NB) * 16;  // K=HC_LR -> NB blocks of 16 bytes

    int bd = blockIdx.x << 6, bt = blockIdx.y << 6;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int f_c = half_id ^ (sub_lane & 1);
    int live_tok_tiles = min(4, (T - bt + 15) >> 4);

    __shared__ __attribute__((aligned(16))) union {
        uint4 s_act[2][ACT_U4]; // Double-buffered 16,640 B (same footprint as s_g -> 0 extra LDS!)
        float s_g[16 * G_STRIDE];
    } sh;

    int r0_i = wave * 32 + sub_lane;
    int r1_i = r0_i + 16;
    const uint8_t* w_r0 = W_up + size_t((r0_i & 3) * D + bd + (r0_i >> 2)) * w_rb;
    const uint8_t* w_r1 = W_up + size_t((r1_i & 3) * D + bd + (r1_i >> 2)) * w_rb;

    const __half* a_src[2];
    int a_slot[2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        int chunk = tid + i * 256;
        int t = chunk >> 3;
        int sub = chunk & 7;
        a_src[i] = (bt + t < T) ? (lo_fp16 + size_t(bt + t) * HC_LR + sub * 8) : nullptr;
        a_slot[i] = sub * ACT_STRIDE + t;
    }

    auto load_dm = [&](const uint8_t* rp, int b) -> __half2 {
        if constexpr (QMODE == 2) return reinterpret_cast<const __half2*>(rp + SC_OFF)[b >> 1];
        else if constexpr (QMODE == 1) return reinterpret_cast<const __half2*>(rp + SC_OFF)[b];
        else { int sb = (QMODE == 3) ? (b >> 1) : b; __half d = reinterpret_cast<const __half*>(rp + SC_OFF)[sb]; return __halves2half2(d, d); }
    };

    uint4   q0[2][BK], q1[2][BK];
    __half2 d0[2][BK], d1[2][BK];
    uint4   a_data[2];

    auto fetch_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int b = 0; b < BK; ++b) {
            int kb = kb0 + b;
            q0[S][b] = *reinterpret_cast<const uint4*>(w_r0 + (kb << 4));
            q1[S][b] = *reinterpret_cast<const uint4*>(w_r1 + (kb << 4));
            if constexpr (QMODE == 2 || QMODE == 3) {
                if (b == 0) { d0[S][0] = load_dm(w_r0, kb); d1[S][0] = load_dm(w_r1, kb); }
                d0[S][b] = d0[S][0]; d1[S][b] = d1[S][0];
            } else {
                d0[S][b] = load_dm(w_r0, kb);
                d1[S][b] = load_dm(w_r1, kb);
            }
        }
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            a_data[i] = a_src[i] ? *reinterpret_cast<const uint4*>(a_src[i] + kb0 * 32) : make_uint4(0, 0, 0, 0);
        }
    };

    f32x8 acc[2][4];
    #pragma unroll
    for (int ir = 0; ir < 2; ++ir) for (int j = 0; j < 4; ++j) acc[ir][j] = {};

    auto compute_stage = [&]<int S>() {
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            f16x16 a0_lo, a0_hi, a1_lo, a1_hi;
            wmma_decode_q4_pair_reg(q0[S][kb], d0[S][kb], f_c, IS_Q4_1, a0_lo, a0_hi);
            wmma_decode_q4_pair_reg(q1[S][kb], d1[S][kb], f_c, IS_Q4_1, a1_lo, a1_hi);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                asm volatile("" ::: "memory");
                if (j >= live_tok_tiles) continue;
                const uint4* frag = sh.s_act[S] + (kb * 4) * ACT_STRIDE + j * 16 + sub_lane;
                uint4 bv[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) bv[q] = frag[q * ACT_STRIDE];
                f16x16 b_lo, b_hi;
                memcpy(&b_lo, &bv[0], 32);
                memcpy(&b_hi, &bv[2], 32);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0_lo, b_lo, acc[0][j]);
                acc[0][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0_hi, b_hi, acc[0][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1_lo, b_lo, acc[1][j]);
                acc[1][j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1_hi, b_hi, acc[1][j]);
            }
        }
    };

    auto run_stage = [&]<int S>(int kb0) {
        sh.s_act[S][a_slot[0]] = a_data[0];
        sh.s_act[S][a_slot[1]] = a_data[1];
        __syncthreads();
        if (kb0 + BK < NB) fetch_stage.template operator()<1 - S>(kb0 + BK);
        __builtin_amdgcn_sched_barrier(0);
        compute_stage.template operator()<S>();
    };

    fetch_stage.template operator()<0>(0);
    run_stage.template operator()<0>(0);
    run_stage.template operator()<1>(2);
    run_stage.template operator()<0>(4);
    run_stage.template operator()<1>(6);
    if constexpr (NB == 10) {
        run_stage.template operator()<0>(8);
    }
    __syncthreads();

    int tok_l = tid >> 4;
    int h4 = (tid & 15) * 4;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        if (j >= live_tok_tiles) break;
        if (j > 0) __syncthreads();
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh.s_g[sub_lane * G_STRIDE + wave * 32 + 2 * i + half_id]      = acc[0][j][i];
            sh.s_g[sub_lane * G_STRIDE + wave * 32 + 16 + 2 * i + half_id] = acc[1][j][i];
        }
        __syncthreads();
        int tok = bt + j * 16 + tok_l;
        if (tok < T) {
            const float* g_row = sh.s_g + tok_l * G_STRIDE + h4 * 4;
            float v0 = 0.0f, v1 = 0.0f, v2 = 0.0f, v3 = 0.0f;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                uint2 xu = *reinterpret_cast<const uint2*>(xn_fp16 + (size_t(tok) * 4 + s) * D + bd + h4);
                __half2 x01, x23;
                memcpy(&x01, &xu.x, 4); memcpy(&x23, &xu.y, 4);
                float2 f01 = __half22float2(x01), f23 = __half22float2(x23);
                v0 += f01.x / (1.0f + __expf(-g_row[0 * 4 + s]));
                v1 += f01.y / (1.0f + __expf(-g_row[1 * 4 + s]));
                v2 += f23.x / (1.0f + __expf(-g_row[2 * 4 + s]));
                v3 += f23.y / (1.0f + __expf(-g_row[3 * 4 + s]));
            }
            v0 *= 0.25f; v1 *= 0.25f; v2 *= 0.25f; v3 *= 0.25f;
            if (mixed_f32) {
                *reinterpret_cast<float4*>(mixed_f32 + size_t(tok) * D + bd + h4) = make_float4(v0, v1, v2, v3);
            }
            if (mixed_fp16) {
                __half2 o01 = __floats2half2_rn(v0, v1), o23 = __floats2half2_rn(v2, v3);
                uint2 ou; memcpy(&ou.x, &o01, 4); memcpy(&ou.y, &o23, 4);
                *reinterpret_cast<uint2*>(mixed_fp16 + size_t(tok) * D + bd + h4) = ou;
            }
        }
    }
}

// ============================================================================
// 3. Zero-Sync Parallel Grouped Fused HALO_Q4 MoE Prefill WMMA Kernels (128-Token Tasks!)
// ============================================================================

// Pass 1: Parallel 64-block histogram of top_idx[0..top_k*T-1] into g_cnt[0..n_experts-1] (~5 us!)
__global__ void k_moe_hist_64(
    const int32_t* __restrict__ top_idx, int32_t* __restrict__ g_cnt, int total, int n_experts = 256)
{
    __shared__ int s_h[512];
    int tid = threadIdx.x;
    for (int e = tid; e < n_experts; e += blockDim.x) s_h[e] = 0;
    __syncthreads();
    int stride = gridDim.x * blockDim.x;
    for (int i = blockIdx.x * blockDim.x + tid; i < total; i += stride) {
        atomicAdd(&s_h[top_idx[i]], 1);
    }
    __syncthreads();
    for (int e = tid; e < n_experts; e += blockDim.x) {
        if (s_h[e] > 0) atomicAdd(&g_cnt[e], s_h[e]);
    }
}

// Pass 2: Prefix sum + MoETask list build + reset g_cnt[0..n_experts-1] to 0 (~3 us!)
__global__ void k_moe_prefix_and_tasks(
    int32_t* __restrict__ g_cnt, int32_t* __restrict__ g_cur,
    MoETask* __restrict__ tasks, int32_t* __restrict__ n_tasks_out, int n_experts = 256)
{
    int tid = threadIdx.x;
    __shared__ int s_cnt[512], s_off[513], s_nt[512], s_toff[513];
    for (int e = tid; e < n_experts; e += blockDim.x) {
        int cnt = g_cnt[e];
        g_cnt[e] = 0; // reset for next layer (zero hipMemsetAsync!)
        s_cnt[e] = cnt;
        s_nt[e]  = (cnt + 127) >> 7;
    }
    __syncthreads();
    if (tid == 0) {
        int acc = 0, tacc = 0;
        for (int i = 0; i < n_experts; ++i) {
            s_off[i] = acc; acc += s_cnt[i];
            s_toff[i] = tacc; tacc += s_nt[i];
        }
        s_off[n_experts] = acc;
        s_toff[n_experts] = tacc;
        n_tasks_out[0] = tacc;
    }
    __syncthreads();
    for (int e = tid; e < n_experts; e += blockDim.x) {
        int cnt = s_cnt[e];
        int n_t = s_nt[e];
        int base = s_off[e];
        g_cur[e] = base;
        int tbase = s_toff[e];
        for (int k = 0; k < n_t; ++k) {
            int st = base + k * 128;
            int len = min(128, cnt - k * 128);
            tasks[tbase + k] = {e, st, len, 0};
        }
    }
}

// Pass 3: Parallel scatter of pairs into grouped expert buckets (~8 us!)
__global__ void k_moe_scatter_pairs(
    const int32_t* __restrict__ top_idx, int32_t* __restrict__ g_cur,
    int32_t* __restrict__ pad_to_pair, int32_t* __restrict__ pair_to_pad, int total)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= total) return;
    int e = top_idx[i];
    int pos = atomicAdd(&g_cur[e], 1);
    pad_to_pair[pos] = i;
    pair_to_pad[i]   = pos;
}

// Single-Kernel Paired Register-Weight Grouped MoE Gate+Up+SiLU (HALO_Q4_{0,1,1_64} -> inter_pad_fp16)!
// Adapted from Gufo's MIT-licensed RoutedPairF16Kernel concept:
//   - Replaces BOTH k_moe_gu_silu_wmma_64 AND _128 with ONE kernel!
//   - Gathers directly from MALL-resident X_fp16[T, 2048] via pad_to_pair (deletes 67 MB X_pad copy/layer!)
//   - Each wave owns 8 Gate rows (sub_lane 0..7) + 8 matching Up rows (sub_lane 8..15) = ONE 16-row WMMA tile!
//   - In-register SwiGLU: acc[j][0..3] (Gate) & acc[j][4..7] (Up) sit in the EXACT same thread!
//   - ZERO sG/sU LDS, BK=2 double-buffered + sched_barrier(0), coalesced 16B uint4 stores!
// Grid: dim3(512/64, max_tasks), Block: 256 (8 waves)
template<int QMODE>
__global__ void __launch_bounds__(256) k_moe_gu_pair_wmma_128(
    const uint8_t* __restrict__ W_gate, const uint8_t* __restrict__ W_up,
    size_t rb, size_t exp_stride,
    const __half* __restrict__ X_fp16,
    const int32_t* __restrict__ pad_to_pair,
    const MoETask* __restrict__ tasks, const int32_t* __restrict__ n_tasks_ptr,
    __half* __restrict__ inter_pad_fp16,
    int D = 2048, int FF = 512, int top_k = 8)
{
    constexpr bool IS_Q4_1 = (QMODE == 1 || QMODE == 2);
    constexpr int BN = 128;
    constexpr int BK = 2;
    const int NB = D >> 5;
    const size_t SC_OFF = size_t(NB) * 16;
    constexpr int ACT_STRIDE = BN + 1;           // 129 uint4
    constexpr int ACT_U4 = BK * 4 * ACT_STRIDE;  // 16,512 B
    constexpr int EPI_STRIDE = 64 + 8;           // 72 halfs
    constexpr int EPI_HALFS = BN * EPI_STRIDE;   // 18,432 B

    int tidx = blockIdx.y;
    if (tidx >= n_tasks_ptr[0]) return;
    MoETask tk = tasks[tidx];
    int e = tk.exp_id, t0 = tk.start, m = tk.count;
    int live_tok_tiles = (m + 15) >> 4; // 1..8
    int bn = blockIdx.x << 6;           // 64 output cols (64 Gate + 64 Up)

    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int f_c = half_id ^ (sub_lane & 1);

    __shared__ int32_t s_tok[128];
    __shared__ __attribute__((aligned(16))) union {
        uint4  s_act[ACT_U4];
        __half s_out[EPI_HALFS];
    } sh;

    if (tid < 128) {
        s_tok[tid] = (tid < m) ? (pad_to_pair[t0 + tid] / top_k) : -1;
    }
    __syncthreads();

    // Tile rows 0..7 = Gate rows, 8..15 = matching Up rows!
    int row = bn + wave * 8 + (sub_lane & 7);
    const uint8_t* w_row = (sub_lane < 8 ? W_gate : W_up) + size_t(e) * exp_stride + size_t(row) * rb;

    int x_t0 = tid >> 3;   // 0..31
    int x_sub = tid & 7;   // 0..7
    int tok_idx[4];
    #pragma unroll
    for (int i = 0; i < 4; ++i) tok_idx[i] = s_tok[x_t0 + i * 32];

    auto load_dm = [&](int b) -> __half2 {
        if constexpr (QMODE == 2) return reinterpret_cast<const __half2*>(w_row + SC_OFF)[b >> 1];
        else if constexpr (QMODE == 1) return reinterpret_cast<const __half2*>(w_row + SC_OFF)[b];
        else { int sb = (QMODE == 3) ? (b >> 1) : b; __half d = reinterpret_cast<const __half*>(w_row + SC_OFF)[sb]; return __halves2half2(d, d); }
    };

    uint4   w_q[2][BK];
    __half2 w_dm[2][BK];
    uint4   a_data[4];

    auto fetch_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int b = 0; b < BK; ++b) {
            int kb = kb0 + b;
            w_q[S][b] = *reinterpret_cast<const uint4*>(w_row + (kb << 4));
            if constexpr (QMODE == 2 || QMODE == 3) { if (b == 0) w_dm[S][0] = load_dm(kb); w_dm[S][b] = w_dm[S][0]; }
            else w_dm[S][b] = load_dm(kb);
        }
        int x_koff = kb0 * 32 + x_sub * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int tk_i = tok_idx[i];
            a_data[i] = (tk_i >= 0)
                ? *reinterpret_cast<const uint4*>(X_fp16 + size_t(tk_i) * D + x_koff)
                : make_uint4(0, 0, 0, 0);
        }
    };

    f32x8 acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = {};

    auto compute_stage = [&]<int S>() {
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            f16x16 a_lo, a_hi;
            wmma_decode_q4_pair_reg(w_q[S][kb], w_dm[S][kb], f_c, IS_Q4_1, a_lo, a_hi);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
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
        for (int i = 0; i < 4; ++i) sh.s_act[x_sub * ACT_STRIDE + x_t0 + i * 32] = a_data[i];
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

    // In-register SwiGLU: acc[j][i] = Gate, acc[j][i+4] = matching Up in the SAME thread!
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        if (j >= live_tok_tiles) break;
        int tr = j * 16 + sub_lane;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float g = acc[j][i];
            float u = acc[j][i + 4];
            sh.s_out[tr * EPI_STRIDE + wave * 8 + 2 * i + half_id] =
                __float2half((g / (1.0f + __expf(-g))) * u);
        }
    }
    __syncthreads();
    // Coalesced 16-byte uint4 stores: 64 halfs = 8 uint4 per token
    #pragma unroll
    for (int unit = 0; unit < 4; ++unit) {
        int flat = unit * 256 + tid;
        int tr = flat >> 3;        // 0..127
        int c8 = (flat & 7) * 8;   // 0..56 step 8
        if (tr < m) {
            *reinterpret_cast<uint4*>(inter_pad_fp16 + size_t(t0 + tr) * FF + bn + c8) =
                *reinterpret_cast<const uint4*>(sh.s_out + tr * EPI_STRIDE + c8);
        }
    }
}

// Register-Weight Grouped MoE Down: 128(N) x 128(T), BK=2, ZERO sW LDS, coalesced uint4 stores!
// Grid: dim3(2048/128, max_tasks), Block: 256 (8 waves)
template<int QMODE>
__global__ void __launch_bounds__(256) k_moe_dn_wmma(
    const uint8_t* __restrict__ W_down, size_t rb, size_t exp_stride,
    const __half* __restrict__ inter_pad_fp16,
    const MoETask* __restrict__ tasks, const int32_t* __restrict__ n_tasks_ptr,
    __half* __restrict__ down_pad_fp16,
    int D = 2048, int FF = 512)
{
    constexpr bool IS_Q4_1 = (QMODE == 1 || QMODE == 2);
    constexpr int BN = 128;
    constexpr int BK = 2;
    const int NB = FF >> 5;
    const size_t SC_OFF = size_t(NB) * 16;
    constexpr int ACT_STRIDE = BN + 1;
    constexpr int ACT_U4 = BK * 4 * ACT_STRIDE; // 16,512 B
    constexpr int EPI_TOKENS = 64;
    constexpr int EPI_STRIDE = 128 + 8;         // 136 halfs
    constexpr int EPI_HALFS = EPI_TOKENS * EPI_STRIDE; // 17,408 B

    int tidx = blockIdx.y;
    if (tidx >= n_tasks_ptr[0]) return;
    MoETask tk = tasks[tidx];
    int e = tk.exp_id, t0 = tk.start, m = tk.count;
    int live_tok_tiles = (m + 15) >> 4;
    int bn = blockIdx.x << 7; // 128 N-cols per block

    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub_lane = lane & 15, half_id = lane >> 4;
    int f_c = half_id ^ (sub_lane & 1);

    __shared__ __attribute__((aligned(16))) union {
        uint4  s_act[ACT_U4];
        __half s_out[EPI_HALFS];
    } sh;

    const uint8_t* w_row = W_down + size_t(e) * exp_stride + size_t(bn + wave * 16 + sub_lane) * rb;
    int x_t0 = tid >> 3;
    int x_sub = tid & 7;

    auto load_dm = [&](int b) -> __half2 {
        if constexpr (QMODE == 2) return reinterpret_cast<const __half2*>(w_row + SC_OFF)[b >> 1];
        else if constexpr (QMODE == 1) return reinterpret_cast<const __half2*>(w_row + SC_OFF)[b];
        else { int sb = (QMODE == 3) ? (b >> 1) : b; __half d = reinterpret_cast<const __half*>(w_row + SC_OFF)[sb]; return __halves2half2(d, d); }
    };

    uint4   w_q[2][BK];
    __half2 w_dm[2][BK];
    uint4   a_data[4];

    auto fetch_stage = [&]<int S>(int kb0) {
        #pragma unroll
        for (int b = 0; b < BK; ++b) {
            int kb = kb0 + b;
            w_q[S][b] = *reinterpret_cast<const uint4*>(w_row + (kb << 4));
            if constexpr (QMODE == 2 || QMODE == 3) { if (b == 0) w_dm[S][0] = load_dm(kb); w_dm[S][b] = w_dm[S][0]; }
            else w_dm[S][b] = load_dm(kb);
        }
        int x_koff = kb0 * 32 + x_sub * 8;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            int tr = x_t0 + i * 32;
            a_data[i] = (tr < m)
                ? *reinterpret_cast<const uint4*>(inter_pad_fp16 + size_t(t0 + tr) * FF + x_koff)
                : make_uint4(0, 0, 0, 0);
        }
    };

    f32x8 acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) acc[j] = {};

    auto compute_stage = [&]<int S>() {
        #pragma unroll
        for (int kb = 0; kb < BK; ++kb) {
            f16x16 a_lo, a_hi;
            wmma_decode_q4_pair_reg(w_q[S][kb], w_dm[S][kb], f_c, IS_Q4_1, a_lo, a_hi);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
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
        for (int i = 0; i < 4; ++i) sh.s_act[x_sub * ACT_STRIDE + x_t0 + i * 32] = a_data[i];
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

    // Coalesced 16-byte uint4 stores: 2 parts of 64 tokens (64 * 128 / 8 = 1024 uint4 -> 4/thread)
    #pragma unroll
    for (int part = 0; part < 2; ++part) {
        if (part * 4 >= live_tok_tiles) break;
        if (part > 0) __syncthreads();
        #pragma unroll
        for (int jj = 0; jj < 4; ++jj) {
            int j = part * 4 + jj;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                sh.s_out[(jj * 16 + sub_lane) * EPI_STRIDE + wave * 16 + 2 * i + half_id] =
                    __float2half(acc[j][i]);
            }
        }
        __syncthreads();
        #pragma unroll
        for (int unit = 0; unit < 4; ++unit) {
            int flat = unit * 256 + tid;
            int tr = flat >> 4;        // 0..63
            int c8 = (flat & 15) * 8;  // 0..120 step 8
            int lt = part * 64 + tr;
            if (lt < m) {
                *reinterpret_cast<uint4*>(down_pad_fp16 + size_t(t0 + lt) * D + bn + c8) =
                    *reinterpret_cast<const uint4*>(sh.s_out + tr * EPI_STRIDE + c8);
            }
        }
    }
}

// ============================================================================
// 4a. Single-Kernel Fused WMMA Flash-GDN Phase 1 (replaces 4 rocBLAS GEMMs + invert!)
//     Zero d_gdn_KK / d_gdn_QK / d_gdn_M DRAM traffic! Packed FP32 sAM[64][65] (16.6 KB)!
//     Grid: dim3(32, n_chunks), Block: 128 (4 waves), LDS: 28.2 KB (2 blocks/CU!)
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_gdn_phase1_wmma(
    const __half* __restrict__ K_raw_all,
    const __half* __restrict__ Q_raw_all,
    const __half* __restrict__ K_bg_all,
    const __half* __restrict__ V_beta_all,
    const float*  __restrict__ beta_in,
    const float*  __restrict__ G_cum,
    __half* __restrict__ W_wy_all,
    __half* __restrict__ U_wy_all,
    __half* __restrict__ Attn_all)
{
    int hv = blockIdx.x, c = blockIdx.y;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int ln15 = lane & 15, hi = lane >> 4;
    int w_i = (wave >> 1) * 32, w_j = (wave & 1) * 32;

    size_t ch_off  = (size_t(c) * 32 + hv) * (64 * 128);
    size_t mat_off = (size_t(c) * 32 + hv) * (64 * 64);
    const __half* K_raw  = K_raw_all  + ch_off;
    const __half* Q_raw  = Q_raw_all  + ch_off;
    const __half* K_bg   = K_bg_all   + ch_off;
    const __half* V_beta = V_beta_all + ch_off;
    __half* W_wy   = W_wy_all + ch_off;
    __half* U_wy   = U_wy_all + ch_off;
    __half* Attn   = Attn_all + mat_off;

    __shared__ float sG[64], sB[64]; // 512 B
    __shared__ union {
        struct {
            __half sK[64][136];      // 17,408 B
            __half sQ[64][72];       //  9,216 B -> 26,624 B
        } kq;
        float sAM[64][65];           // 16,640 B (upper [j][i] = A[i][j], lower [i][j] = M[i][j]!)
        struct {
            __half sM16[64][72];     //  9,216 B
            __half sBT[128][72];     // 18,432 B -> 27,648 B
        } wy;
    } sh;

    if (tid < 64) {
        sG[tid] = G_cum[(size_t(c) * 32 + hv) * 64 + tid];
        sB[tid] = beta_in[size_t(c * 64 + tid) * 32 + hv];
    }

    // --- Step 1: Load K_raw[64][128] ONCE, compute KK = K@K^T & QK = Q@K^T via WMMA! ---
    int l_r = tid >> 1, l_h = tid & 1; // 64 rows x 2 threads/row x 64 halfs = 8 uint4
    {
        const uint4* ks = reinterpret_cast<const uint4*>(K_raw + size_t(l_r) * 128 + l_h * 64);
        uint4* kd = reinterpret_cast<uint4*>(&sh.kq.sK[l_r][l_h * 64]);
        #pragma unroll
        for (int q = 0; q < 8; ++q) kd[q] = ks[q];
    }
    __syncthreads();

    f32x8 kk[2][2], qk[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) { kk[i][j] = {}; qk[i][j] = {}; }

    #pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        int k_base = kh * 64;
        // Load Q_raw[64, k_base..k_base+63] (64 rows x 2 threads/row x 32 halfs = 4 uint4)
        {
            const uint4* qs = reinterpret_cast<const uint4*>(Q_raw + size_t(l_r) * 128 + k_base + l_h * 32);
            uint4* qd = reinterpret_cast<uint4*>(&sh.kq.sQ[l_r][l_h * 32]);
            qd[0] = qs[0]; qd[1] = qs[1]; qd[2] = qs[2]; qd[3] = qs[3];
        }
        __syncthreads();
        #pragma unroll
        for (int dk = 0; dk < 64; dk += 16) {
            f16x16 kb0 = lds_load_f16x16(&sh.kq.sK[w_j + ln15][k_base + dk]);
            f16x16 kb1 = lds_load_f16x16(&sh.kq.sK[w_j + 16 + ln15][k_base + dk]);
            f16x16 ka0 = lds_load_f16x16(&sh.kq.sK[w_i + ln15][k_base + dk]);
            f16x16 ka1 = lds_load_f16x16(&sh.kq.sK[w_i + 16 + ln15][k_base + dk]);
            kk[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka0, kb0, kk[0][0]);
            kk[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka0, kb1, kk[0][1]);
            kk[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka1, kb0, kk[1][0]);
            kk[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(ka1, kb1, kk[1][1]);
            f16x16 qa0 = lds_load_f16x16(&sh.kq.sQ[w_i + ln15][dk]);
            f16x16 qa1 = lds_load_f16x16(&sh.kq.sQ[w_i + 16 + ln15][dk]);
            qk[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa0, kb0, qk[0][0]);
            qk[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa0, kb1, qk[0][1]);
            qk[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa1, kb0, qk[1][0]);
            qk[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa1, kb1, qk[1][1]);
        }
        __syncthreads();
    }

    // Write Attn_all directly + populate upper triangle sh.sAM[j][i] = A[i][j] (j < i)!
    #pragma unroll
    for (int ii = 0; ii < 2; ++ii) for (int i = 0; i < 8; ++i) {
        int r = w_i + ii * 16 + i * 2 + hi;
        float gr = sG[r], br = sB[r];
        #pragma unroll
        for (int jj = 0; jj < 2; ++jj) {
            int col = w_j + jj * 16 + ln15;
            if (col < r) {
                float dec = expf(gr - sG[col]);
                Attn[r * 64 + col] = __float2half(dec * qk[ii][jj][i]);
                sh.sAM[col][r] = br * dec * kk[ii][jj][i]; // upper triangle stores A[r][col]!
            } else if (col == r) {
                Attn[r * 64 + col] = __float2half(qk[ii][jj][i]);
                sh.sAM[r][r] = 1.0f;
            } else {
                Attn[r * 64 + col] = __float2half(0.0f);
            }
        }
    }
    __syncthreads();

    // --- Step 2: Unit lower-triangular inversion M = (I + A)^-1 in-place into lower triangle sh.sAM[i][j] ---
    for (int i = 1; i < 64; ++i) {
        if (tid < i) {
            int j = tid;
            float sum = sh.sAM[j][i]; // k == j term: A[i][j] * M[j][j] (= 1.0f)
            for (int k = j + 1; k < i; ++k) sum += sh.sAM[k][i] * sh.sAM[k][j];
            sh.sAM[i][j] = -sum;
        }
        __syncthreads();
    }

    // Move M[64][64] from sh.sAM -> registers (32 halfs/thread) -> sh.wy.sM16[64][72]!
    __half m_reg[32];
    {
        int mr = tid >> 1, mc0 = (tid & 1) * 32;
        #pragma unroll
        for (int k = 0; k < 32; ++k) {
            int col = mc0 + k;
            float v = (col < mr) ? sh.sAM[mr][col] : ((col == mr) ? 1.0f : 0.0f);
            m_reg[k] = __float2half(v);
        }
    }
    __syncthreads();
    {
        int mr = tid >> 1, mc0 = (tid & 1) * 32;
        uint4* md = reinterpret_cast<uint4*>(&sh.wy.sM16[mr][mc0]);
        md[0] = *reinterpret_cast<uint4*>(m_reg + 0);
        md[1] = *reinterpret_cast<uint4*>(m_reg + 8);
        md[2] = *reinterpret_cast<uint4*>(m_reg + 16);
        md[3] = *reinterpret_cast<uint4*>(m_reg + 24);
    }

    // --- Step 3: W_wy = M @ K_bg and U_wy = M @ V_beta via WMMA (4 waves -> 32(r) x 64(dk)/wave)! ---
    int w_r = (wave >> 1) * 32, w_dk = (wave & 1) * 64;
    auto matmul_m_b = [&](const __half* B_in, __half* Out) {
        const uint4* bs = reinterpret_cast<const uint4*>(B_in + size_t(l_r) * 128 + l_h * 64);
        __half buf[64];
        #pragma unroll
        for (int q = 0; q < 8; ++q) *reinterpret_cast<uint4*>(buf + q * 8) = bs[q];
        #pragma unroll
        for (int d = 0; d < 64; ++d) sh.wy.sBT[l_h * 64 + d][l_r] = buf[d];
        __syncthreads();

        f32x8 acc[2][4];
        #pragma unroll
        for (int ir = 0; ir < 2; ++ir) for (int jd = 0; jd < 4; ++jd) acc[ir][jd] = {};
        #pragma unroll
        for (int rk = 0; rk < 64; rk += 16) {
            f16x16 a0 = lds_load_f16x16(&sh.wy.sM16[w_r + ln15][rk]);
            f16x16 a1 = lds_load_f16x16(&sh.wy.sM16[w_r + 16 + ln15][rk]);
            #pragma unroll
            for (int jd = 0; jd < 4; ++jd) {
                f16x16 b = lds_load_f16x16(&sh.wy.sBT[w_dk + jd * 16 + ln15][rk]);
                acc[0][jd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b, acc[0][jd]);
                acc[1][jd] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b, acc[1][jd]);
            }
        }
        #pragma unroll
        for (int ir = 0; ir < 2; ++ir) for (int i = 0; i < 8; ++i) {
            int r = w_r + ir * 16 + i * 2 + hi;
            __half* dst = Out + size_t(r) * 128 + w_dk;
            #pragma unroll
            for (int jd = 0; jd < 4; ++jd) dst[jd * 16 + ln15] = __float2half(acc[ir][jd][i]);
        }
        __syncthreads();
    };
    matmul_m_b(K_bg,   W_wy);
    matmul_m_b(V_beta, U_wy);
}

// ============================================================================
// 4b. Single-Kernel Fused WMMA Flash-GDN Phase 2 (replaces 4,800 rocBLAS launches with 30!)
//    Grid: dim3(4, 32) = 128 blocks (4 independent 32-col dv strips x 32 heads -> saturates 40 CUs!)
//    Block: 128 threads (4 waves). State S_f32 [32(dv), 128(dk)] stays 100% in VGPRs across ALL chunks!
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_gdn_phase2_wmma(
    StateSlot* __restrict__ slot,
    const __half* __restrict__ W_wy_all,
    const __half* __restrict__ U_wy_all,
    const __half* __restrict__ Q_dec_all,
    const __half* __restrict__ K_end_all,
    const __half* __restrict__ Attn_all,
    const float*  __restrict__ g_end_all,
    float* __restrict__ gdn_out,
    int n_chunks)
{
    int dv0 = blockIdx.x << 5; // 0, 32, 64, 96
    int hv  = blockIdx.y;      // 0..31
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int ln15 = lane & 15, hi = lane >> 4;

    // State S partition: wave owns 16(dv) x 64(dk) -> 4 WMMA 16x16 tiles = 32 VGPRs exact FP32!
    int s_dv = (wave & 1) * 16;
    int s_dk = (wave >> 1) * 64;
    float* S_gmem = slot->cur + size_t(hv) * (128 * 128);

    __shared__ __half sS[32][136];       // 8.7 KB: current FP16 S[dvl][dk]
    __shared__ __half sUT[32][72];       // 4.6 KB: transposed U_new[dvl][r]
    __shared__ __half sBuf[128 * 72];    // 18.4 KB: reused as sM[64][136] (W, Q), sA[64][72] (Attn), sKT[128][72] (K_end^T)
    __half (*sM)[136]  = reinterpret_cast<__half(*)[136]>(sBuf);
    __half (*sA)[72]   = reinterpret_cast<__half(*)[72]>(sBuf);
    __half (*sKT)[72]  = reinterpret_cast<__half(*)[72]>(sBuf);

    // 1. Load initial FP32 state S[dv0 + dvl, dk] into registers + cast to sS[32][136]
    f32x8 S_reg[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int dk = s_dk + j * 16 + ln15;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int dvl = s_dv + i * 2 + hi;
            float v = S_gmem[size_t(dv0 + dvl) * 128 + dk];
            S_reg[j][i] = v;
            sS[dvl][dk] = __float2half(v);
        }
    }
    __syncthreads();

    constexpr float Q_SCALE = 0.08838834764831845f; // 1/sqrt(128)
    // Helper: 128 threads load a [64][128] FP16 matrix into sM[64][136] (64*128/128 = 64 halfs = 8 uint4 per thread!)
    int l_r = tid >> 1, l_h = tid & 1; // 64 rows x 2 threads/row (each loads 64 halfs = 8 uint4!)

    for (int c = 0; c < n_chunks; ++c) {
        size_t ch_off  = (size_t(c) * 32 + hv) * (64 * 128);
        size_t mat_off = (size_t(c) * 32 + hv) * (64 * 64);
        const __half* Wc = W_wy_all  + ch_off;
        const __half* Uc = U_wy_all  + ch_off;
        const __half* Qc = Q_dec_all + ch_off;
        const __half* Kc = K_end_all + ch_off;
        const __half* Ac = Attn_all  + mat_off;
        float g_end = g_end_all[size_t(c) * 32 + hv];

        // --- Step 1: U_new[r, dvl] = Uc[r, dv0+dvl] - Wc[r, :] @ sS[dvl, :]^T ---
        {
            const uint4* src = reinterpret_cast<const uint4*>(Wc + size_t(l_r) * 128 + l_h * 64);
            uint4* dst = reinterpret_cast<uint4*>(&sM[l_r][l_h * 64]);
            #pragma unroll
            for (int q = 0; q < 8; ++q) dst[q] = src[q];
        }
        __syncthreads();
        {
            int r0 = wave * 16; // 4 waves cover all 64 rows r = 0..63!
            f32x8 u0 = {}, u1 = {};
            #pragma unroll
            for (int dk0 = 0; dk0 < 128; dk0 += 16) {
                f16x16 a  = lds_load_f16x16(&sM[r0 + ln15][dk0]);
                f16x16 b0 = lds_load_f16x16(&sS[ln15][dk0]);
                f16x16 b1 = lds_load_f16x16(&sS[16 + ln15][dk0]);
                u0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, u0);
                u1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, u1);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = r0 + i * 2 + hi;
                const __half* ur = Uc + size_t(r) * 128 + dv0;
                sUT[ln15][r]      = __float2half(__half2float(ur[ln15])      - u0[i]);
                sUT[16 + ln15][r] = __float2half(__half2float(ur[16 + ln15]) - u1[i]);
            }
        }
        __syncthreads();

        // --- Step 2: O[r, dvl] = Qc[r, :] @ sS[dvl, :]^T ---
        {
            const uint4* src = reinterpret_cast<const uint4*>(Qc + size_t(l_r) * 128 + l_h * 64);
            uint4* dst = reinterpret_cast<uint4*>(&sM[l_r][l_h * 64]);
            #pragma unroll
            for (int q = 0; q < 8; ++q) dst[q] = src[q];
        }
        __syncthreads();
        f32x8 o0 = {}, o1 = {};
        {
            int r0 = wave * 16;
            #pragma unroll
            for (int dk0 = 0; dk0 < 128; dk0 += 16) {
                f16x16 a  = lds_load_f16x16(&sM[r0 + ln15][dk0]);
                f16x16 b0 = lds_load_f16x16(&sS[ln15][dk0]);
                f16x16 b1 = lds_load_f16x16(&sS[16 + ln15][dk0]);
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, o0);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, o1);
            }
        }
        __syncthreads();

        // --- Step 3: O[r, dvl] += Ac[r, :] @ sUT[dvl, :]^T, scale by Q_SCALE & store directly to gdn_out! ---
        {
            const uint4* src = reinterpret_cast<const uint4*>(Ac + size_t(l_r) * 64 + l_h * 32);
            uint4* dst = reinterpret_cast<uint4*>(&sA[l_r][l_h * 32]);
            #pragma unroll
            for (int q = 0; q < 4; ++q) dst[q] = src[q];
        }
        __syncthreads();
        {
            int r0 = wave * 16;
            #pragma unroll
            for (int rk = 0; rk < 64; rk += 16) {
                f16x16 a  = lds_load_f16x16(&sA[r0 + ln15][rk]);
                f16x16 b0 = lds_load_f16x16(&sUT[ln15][rk]);
                f16x16 b1 = lds_load_f16x16(&sUT[16 + ln15][rk]);
                o0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b0, o0);
                o1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b1, o1);
            }
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int r = r0 + i * 2 + hi;
                float* dst_o = gdn_out + size_t(c * 64 + r) * 4096 + hv * 128 + dv0;
                dst_o[ln15]      = o0[i] * Q_SCALE;
                dst_o[16 + ln15] = o1[i] * Q_SCALE;
            }
        }
        __syncthreads();

        // --- Step 4: S_reg = g_end * S_reg + sUT[dvl, r] @ Kc[r, dk] -> update sS for next chunk! ---
        // Coalesced 8 x uint4 load of Kc[64][128] -> transposed store into sKT[128][72]!
        {
            const uint4* ks = reinterpret_cast<const uint4*>(Kc + size_t(l_r) * 128 + l_h * 64);
            __half buf[64];
            #pragma unroll
            for (int q = 0; q < 8; ++q) *reinterpret_cast<uint4*>(buf + q * 8) = ks[q];
            #pragma unroll
            for (int dk_i = 0; dk_i < 64; ++dk_i) sKT[l_h * 64 + dk_i][l_r] = buf[dk_i];
        }
        __syncthreads();
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            #pragma unroll
            for (int i = 0; i < 8; ++i) S_reg[j][i] *= g_end;
        }
        #pragma unroll
        for (int rk = 0; rk < 64; rk += 16) {
            f16x16 a = lds_load_f16x16(&sUT[s_dv + ln15][rk]);
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                f16x16 b = lds_load_f16x16(&sKT[s_dk + j * 16 + ln15][rk]);
                S_reg[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, S_reg[j]);
            }
        }
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int dk = s_dk + j * 16 + ln15;
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                int dvl = s_dv + i * 2 + hi;
                sS[dvl][dk] = __float2half(S_reg[j][i]);
            }
        }
        __syncthreads();
    }

    // 2. Write final exact FP32 state S back to global memory ONCE!
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int dk = s_dk + j * 16 + ln15;
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int dvl = s_dv + i * 2 + hi;
            S_gmem[size_t(dv0 + dvl) * 128 + dk] = S_reg[j][i];
        }
    }
}

// ============================================================================
// 4c. Single-Kernel Fused FP32 GDN Prefill (replaces chunk_prep + phase1 + phase2 + norm_gate!)
//     Adapted from Gufo's MIT-licensed GdnPrefillKernel (mikealanni/gufo f450218743bc, MIT).
//     Grid: 32 (one V-head per block), Block: 256 (8 waves).
//     State S[128, 128] lives 100% in VGPRs (64 floats/thread, exact FP32!) across ALL T tokens.
//     3-window async prefetch (kW=4, kAhead=3) with s_waitcnt lgkmcnt(0) + s_barrier hides DRAM.
//     Fuses: Q/K L2-norm + alpha/beta gates + FP32 recurrence + RMSNorm + Sigmoid(z) -> direct FP16!
// ============================================================================
template<bool Z_IS_FP16 = false>
__global__ void __launch_bounds__(256) k_gdn_prefill_fused_fp16(
    const void*  __restrict__ qkv_conv_raw, // [T, qkv_dim] float (or __half when Z_IS_FP16=true): Q, K, V
    const void*  __restrict__ qkvz_raw,     // [T, qkvz_dim] float (or __half when Z_IS_FP16=true): Z at +qkv_dim
    const float* __restrict__ ba,           // [T, 2*n_vh]: beta_raw[0..n_vh-1], alpha_raw[n_vh..2*n_vh-1]
    const float* __restrict__ ssm_a,        // [n_vh]
    const float* __restrict__ ssm_dt,       // [n_vh]
    const float* __restrict__ ssm_norm,     // [128]
    StateSlot* __restrict__ slot,
    __half* __restrict__ out_fp16,          // [T, z_dim] direct FP16 output for ssm_out!
    int T, float eps, int n_vh = 32)
{
    constexpr int D = 128;
    constexpr int K_ROWS = 2;       // 2 state rows per lane -> 8 waves * 16 = 128 rows
    constexpr int K_VEC = 8;        // 8 float4 = 32 keys per lane
    constexpr int K_LANES = 4;      // 4 lanes per row -> 4 * 32 = 128 keys
    constexpr int K_W = 4;          // 4 tokens per window
    constexpr int K_AHEAD = 3;      // 3 windows prefetched ahead
    constexpr float Q_SCALE = 0.08838834764831845f; // 1/sqrt(128)
    const size_t z_dim    = size_t(n_vh) * D;
    const size_t qkv_dim  = 4096 + z_dim;
    const size_t qkvz_dim = qkv_dim + z_dim;
    const size_t ba_dim   = size_t(n_vh) * 2;

    const int hv = blockIdx.x;
    const int hk = hv & 15;
    const int tid = threadIdx.x;
    const int lane = tid & 31;
    const int wave = tid >> 5;
    const int segment = lane & 3;     // 0..3
    const int row_group = lane >> 2;  // 0..7
    const int vec0 = segment * K_VEC; // 0, 8, 16, 24
    const int last = T - 1;
    const int n_windows = (T + K_W - 1) / K_W;

    auto row_local = [&](int rr) { return wave * 16 + rr * 8 + row_group; };

    __shared__ float4 s_qk[2][2][K_W][D / 4]; //  8,192 B
    __shared__ float4 s_v[2][K_W][D / 4];     //  4,096 B
    __shared__ float  s_misc[2][K_W][5];      //    160 B
    __shared__ float  s_o[2][K_W][D];         //  4,096 B
    __shared__ float4 s_z[3][K_W][D / 4];     //  6,144 B -> 22,688 B total!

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
    const size_t src0_off = size_t(qk_wave ? (hk * D) : (4096 + hv * D)) + lane * 4;
    const size_t k_off    = size_t(2048 + hk * D) + lane * 4;
    const float*  qkv_f32 = reinterpret_cast<const float*>(qkv_conv_raw);
    const __half* qkv_f16 = reinterpret_cast<const __half*>(qkv_conv_raw);
    const float*  z_f32   = reinterpret_cast<const float*>(qkvz_raw) + qkv_dim + hv * D + lane * 4;
    const __half* z_f16   = reinterpret_cast<const __half*>(qkvz_raw) + qkv_dim + hv * D + lane * 4;
    // Even lanes load alpha_raw (col n_vh+hv), odd lanes load beta_raw (col hv)
    const float* gate_src = ba + hv + ((lane & 1) == 0 ? n_vh : 0);
    const float a_h = ssm_a[hv];
    const float dt_h = ssm_dt[hv];
    const int qk_slot = ((lane & 7) * K_LANES) + (lane >> 3);

    struct WinH { uint2  x0, x1; float gate; };
    struct WinF { float4 x0, x1; float gate; };
    using Win = std::conditional_t<Z_IS_FP16, WinH, WinF>;
    Win r0, r1, r2;

    auto unpack_f4 = [](uint2 zu) -> float4 {
        __half2 h01, h23; memcpy(&h01, &zu.x, 4); memcpy(&h23, &zu.y, 4);
        float2 f01 = __half22float2(h01), f23 = __half22float2(h23);
        return make_float4(f01.x, f01.y, f23.x, f23.y);
    };

    auto load_win = [&](int w, Win& r) {
        size_t t = size_t(min(w * K_W + load_tok, last));
        if constexpr (Z_IS_FP16) {
            r.x0 = *reinterpret_cast<const uint2*>(qkv_f16 + t * qkv_dim + src0_off);
            if (qk_wave) r.x1 = *reinterpret_cast<const uint2*>(qkv_f16 + t * qkv_dim + k_off);
            else         r.x1 = *reinterpret_cast<const uint2*>(z_f16   + t * qkvz_dim);
        } else {
            r.x0 = *reinterpret_cast<const float4*>(qkv_f32 + t * qkv_dim + src0_off);
            if (qk_wave) r.x1 = *reinterpret_cast<const float4*>(qkv_f32 + t * qkv_dim + k_off);
            else         r.x1 = *reinterpret_cast<const float4*>(z_f32   + t * qkvz_dim);
        }
        r.gate = gate_src[t * ba_dim];
    };

    auto commit_win = [&](const Win& r, int lds, int zslot) {
        if (qk_wave) {
            float4 q4, k4;
            if constexpr (Z_IS_FP16) { q4 = unpack_f4(r.x0); k4 = unpack_f4(r.x1); }
            else                     { q4 = r.x0;            k4 = r.x1; }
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
            if constexpr (Z_IS_FP16) {
                s_v[lds][load_tok][lane]   = unpack_f4(r.x0);
                s_z[zslot][load_tok][lane] = unpack_f4(r.x1);
            } else {
                s_v[lds][load_tok][lane]   = r.x0;
                s_z[zslot][load_tok][lane] = r.x1;
            }
            if (lane == 0) {
                float ar = r.gate + dt_h;
                float sp = (ar > 20.0f) ? ar : log1pf(__expf(ar));
                s_misc[lds][load_tok][3] = __expf(sp * a_h);
            } else if (lane == 1) {
                s_misc[lds][load_tok][4] = 1.0f / (1.0f + __expf(-r.gate));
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
            float val = (v[r] * inv * nw[r]) / (1.0f + __expf(-zv[r]));
            dst[idx] = __float2half_rn(val);
        }
    };

    auto lds_barrier = []() {
        asm volatile("s_waitcnt lgkmcnt(0)" ::: "memory");
        __builtin_amdgcn_s_barrier();
        asm volatile("" ::: "memory");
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
            float decay = __builtin_bit_cast(float, __builtin_amdgcn_readfirstlane(
                __builtin_bit_cast(int, s_misc[lds][tl][3])));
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
}

// ============================================================================
// 5. Fused Causal WMMA FlashAttention-2 for Dense QSA Prefill (D=256, GQA-8!)
//    Grid: dim3((T+31)/32, 16), Block: 128 (4 waves -> 2 along Q x 2 along D -> 16(Q) x 128(D) per wave!)
//    Zero 64 MB d_attn_s_fp16 DRAM, causal skip 50% FLOPs, fused sigmoid output gate!
// ============================================================================
__device__ __forceinline__ uint4 wmma_dequant_kv_q8_8(const int8_t* src8, float sc) {
    uint2 q;
    memcpy(&q, src8, 8);
    __half2 h[4];
    h[0] = __floats2half2_rn(float(int8_t(q.x & 0xFFu)) * sc,         float(int8_t((q.x >> 8)  & 0xFFu)) * sc);
    h[1] = __floats2half2_rn(float(int8_t((q.x >> 16) & 0xFFu)) * sc, float(int8_t((q.x >> 24) & 0xFFu)) * sc);
    h[2] = __floats2half2_rn(float(int8_t(q.y & 0xFFu)) * sc,         float(int8_t((q.y >> 8)  & 0xFFu)) * sc);
    h[3] = __floats2half2_rn(float(int8_t((q.y >> 16) & 0xFFu)) * sc, float(int8_t((q.y >> 24) & 0xFFu)) * sc);
    uint4 out;
    memcpy(&out, h, 16);
    return out;
}

template <bool KV_Q8 = false, typename OT = float>
__global__ void __launch_bounds__(128, 2) k_qsa_flash2_wmma(
    const float* __restrict__ q_all,
    const float* __restrict__ gate_all,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    OT* __restrict__ attn_out,
    int pos0, int T,
    const __half* __restrict__ k_scales = nullptr,
    const __half* __restrict__ v_scales = nullptr,
    const __half* __restrict__ qfull_fp16 = nullptr,
    int n_qh = 16)
{
    const __half* k_cache = reinterpret_cast<const __half*>(k_cache_v);
    const __half* v_cache = reinterpret_cast<const __half*>(v_cache_v);
    const int8_t* k_q8    = reinterpret_cast<const int8_t*>(k_cache_v);
    const int8_t* v_q8    = reinterpret_cast<const int8_t*>(v_cache_v);
    const int gqa = n_qh >> 1;
    const size_t q_dim = size_t(n_qh) * 256;
    const size_t q_full_dim = size_t(n_qh) * 512;
    int qb = blockIdx.x, hq = blockIdx.y, hk = hq / gqa;
    int q0 = qb * 32;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int ln15 = lane & 15, hi = lane >> 4;
    int w_q = (wave >> 1) * 16;  // 0 or 16 (wave 0,1 -> Q 0..15; wave 2,3 -> Q 16..31)
    int w_d = (wave & 1) * 128;  // 0 or 128 (wave 0,2 -> D 0..127; wave 1,3 -> D 128..255)

    __shared__ __half sQ[32][264];    // 16,896 B
    __shared__ union {
        struct {
            __half sKV[32][136];      //  8,704 B (for K load, 128 dims at a time)
            float  sS[32][32];        //  4,096 B (scores for softmax)
        } qk;                         // 12,800 B total
        __half sVT[256][24];          // 12,288 B (ALL 256 D-dims x 16 KV tokens -> 4/4 waves active!)
    } sh;
    __shared__ __half sP[32][40];     //  2,560 B (FP16 softmax probs, padded to 40 for ds_read_b128!)
    __shared__ float  s_m[32], s_l[32], s_alpha[32]; // 384 B -> grand total 32,640 B <= 32,768 B (2 blocks/CU!)

    // 1. Load Q[32, 256] pre-scaled by 1/sqrt(256) = 0.0625f into sQ[32][264]!
    // 128 threads load 32 rows -> 4 threads per row, each loads 64 floats (16 float4)!
    int qr = tid >> 2, qc4 = (tid & 3) * 64;
    if (q0 + qr < T) {
        const float4* qs = reinterpret_cast<const float4*>(q_all + size_t(q0 + qr) * q_dim + hq * 256 + qc4);
        __half2* qd = reinterpret_cast<__half2*>(&sQ[qr][qc4]);
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            float4 v = qs[i];
            qd[2 * i]     = __floats2half2_rn(v.x * 0.0625f, v.y * 0.0625f);
            qd[2 * i + 1] = __floats2half2_rn(v.z * 0.0625f, v.w * 0.0625f);
        }
    } else {
        uint4* qd = reinterpret_cast<uint4*>(&sQ[qr][qc4]);
        #pragma unroll
        for (int i = 0; i < 8; ++i) qd[i] = {0,0,0,0};
    }
    if (tid < 32) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    __syncthreads();

    // Output accumulator: each wave owns 16(Q) x 128(D) = 8 WMMA tiles (64 VGPRs!)
    f32x8 O_acc[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) O_acc[j] = {};

    int max_kv = min(pos0 + T, pos0 + q0 + 32);
    // K load: 128 threads load 32 rows x 128 halfs -> 4 threads/row x 4 uint4
    int kr = tid >> 2, kc_off = (tid & 3) * 32;
    // V load: 128 threads load 16 KV rows x 256 halfs -> 8 half-waves x 16 lanes x 4 uint4 (DPP-transposed!)
    int v_key = lane & 15;
    int v_slice = (tid >> 4) * 32;
    bool v_odd = (v_key & 1) != 0;

    auto load_k_half = [&](int kv0, int d0, uint4 (&kd)[4]) {
        if (kv0 + kr < max_kv) {
            size_t hidx = size_t(kv0 + kr) * 2 + hk;
            if constexpr (KV_Q8) {
                const int8_t* ks8 = k_q8 + hidx * 256 + d0 + kc_off;
                float sc = __half2float(k_scales[hidx * 8 + ((d0 + kc_off) >> 5)]);
                kd[0] = wmma_dequant_kv_q8_8(ks8 + 0,  sc);
                kd[1] = wmma_dequant_kv_q8_8(ks8 + 8,  sc);
                kd[2] = wmma_dequant_kv_q8_8(ks8 + 16, sc);
                kd[3] = wmma_dequant_kv_q8_8(ks8 + 24, sc);
            } else {
                const uint4* ks = reinterpret_cast<const uint4*>(k_cache + hidx * 256 + d0 + kc_off);
                kd[0] = ks[0]; kd[1] = ks[1]; kd[2] = ks[2]; kd[3] = ks[3];
            }
        } else {
            kd[0] = {0,0,0,0}; kd[1] = {0,0,0,0}; kd[2] = {0,0,0,0}; kd[3] = {0,0,0,0};
        }
    };

    auto load_v_16 = [&](int kv_base, uint4 (&vr)[4]) {
        if (kv_base + v_key < max_kv) {
            size_t hidx = size_t(kv_base + v_key) * 2 + hk;
            if constexpr (KV_Q8) {
                const int8_t* vs8 = v_q8 + hidx * 256 + v_slice;
                float sc = __half2float(v_scales[hidx * 8 + (v_slice >> 5)]);
                vr[0] = wmma_dequant_kv_q8_8(vs8 + 0,  sc);
                vr[1] = wmma_dequant_kv_q8_8(vs8 + 8,  sc);
                vr[2] = wmma_dequant_kv_q8_8(vs8 + 16, sc);
                vr[3] = wmma_dequant_kv_q8_8(vs8 + 24, sc);
            } else {
                const uint4* vs = reinterpret_cast<const uint4*>(v_cache + hidx * 256 + v_slice);
                vr[0] = vs[0]; vr[1] = vs[1]; vr[2] = vs[2]; vr[3] = vs[3];
            }
        } else {
            vr[0] = {0,0,0,0}; vr[1] = {0,0,0,0}; vr[2] = {0,0,0,0}; vr[3] = {0,0,0,0};
        }
    };

    auto stage_v_16 = [&](const uint4 (&vr)[4]) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            const uint32_t words[4] = {vr[j].x, vr[j].y, vr[j].z, vr[j].w};
            #pragma unroll
            for (int w = 0; w < 4; ++w) {
                uint32_t own = words[w];
                uint32_t partner = static_cast<uint32_t>(
                    __builtin_amdgcn_mov_dpp(static_cast<int>(own), 0xB1, 0xF, 0xF, false));
                uint32_t pair = v_odd ? __builtin_amdgcn_perm(partner, own, 0x03020706u)
                                      : __builtin_amdgcn_perm(partner, own, 0x05040100u);
                int dim = v_slice + j * 8 + w * 2 + (v_odd ? 1 : 0);
                *reinterpret_cast<uint32_t*>(&sh.sVT[dim][v_key & ~1]) = pair;
            }
        }
    };

    for (int kv0 = 0; kv0 < max_kv; kv0 += 32) {
        // --- A. S[32, 32] = Q[32, 256] @ K[32, 256]^T (prefetched d_half=1 behind d_half=0 WMMAs!) ---
        int col_off = (wave & 1) * 16;
        f32x8 sc = {};
        uint4 k_reg[4];
        load_k_half(kv0, 0, k_reg);
        {
            uint4* kd = reinterpret_cast<uint4*>(&sh.qk.sKV[kr][kc_off]);
            kd[0] = k_reg[0]; kd[1] = k_reg[1]; kd[2] = k_reg[2]; kd[3] = k_reg[3];
        }
        __syncthreads();
        load_k_half(kv0, 128, k_reg);
        __builtin_amdgcn_sched_barrier(0);
        #pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            f16x16 qa = lds_load_f16x16(&sQ[w_q + ln15][dk]);
            f16x16 kb = lds_load_f16x16(&sh.qk.sKV[col_off + ln15][dk]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, sc);
        }
        __syncthreads();
        {
            uint4* kd = reinterpret_cast<uint4*>(&sh.qk.sKV[kr][kc_off]);
            kd[0] = k_reg[0]; kd[1] = k_reg[1]; kd[2] = k_reg[2]; kd[3] = k_reg[3];
        }
        __syncthreads();
        #pragma unroll
        for (int dk = 0; dk < 128; dk += 16) {
            f16x16 qa = lds_load_f16x16(&sQ[w_q + ln15][128 + dk]);
            f16x16 kb = lds_load_f16x16(&sh.qk.sKV[col_off + ln15][dk]);
            sc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa, kb, sc);
        }
        // Write 16x16 score tile into sh.qk.sS[32][32] (does not alias sKV -> no barrier before!)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            sh.qk.sS[w_q + i * 2 + hi][col_off + ln15] = sc[i];
        }
        __syncthreads();

        // --- B. 4-Wave Parallel Online Causal Softmax (128 threads = 32 rows x 4 lanes x 8 cols, __expf!) ---
        {
            int r = tid >> 2;
            int seg = tid & 3;
            int c0 = seg * 8;
            bool full_causal = (kv0 + 31 <= pos0 + q0) && (kv0 + 31 < max_kv);
            float4 s_lo = *reinterpret_cast<const float4*>(&sh.qk.sS[r][c0]);
            float4 s_hi = *reinterpret_cast<const float4*>(&sh.qk.sS[r][c0 + 4]);
            float vals[8] = {s_lo.x, s_lo.y, s_lo.z, s_lo.w, s_hi.x, s_hi.y, s_hi.z, s_hi.w};
            float m_loc;
            if (full_causal) {
                m_loc = fmaxf(fmaxf(fmaxf(vals[0], vals[1]), fmaxf(vals[2], vals[3])),
                              fmaxf(fmaxf(vals[4], vals[5]), fmaxf(vals[6], vals[7])));
            } else {
                int q_pos = pos0 + q0 + r;
                m_loc = -1e30f;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    int kv_pos = kv0 + c0 + i;
                    if (kv_pos > q_pos || kv_pos >= max_kv) vals[i] = -1e30f;
                    m_loc = fmaxf(m_loc, vals[i]);
                }
            }
            m_loc = fmaxf(m_loc, wmma_xor_lane_f(m_loc, 1));
            m_loc = fmaxf(m_loc, wmma_xor_lane_f(m_loc, 2));
            float m_old = s_m[r];
            float m_cur = fmaxf(m_old, m_loc);
            float p[8];
            float l_loc = 0.0f;
            if (full_causal) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { p[i] = __expf(vals[i] - m_cur); l_loc += p[i]; }
            } else {
                #pragma unroll
                for (int i = 0; i < 8; ++i) { p[i] = (vals[i] > -1e29f) ? __expf(vals[i] - m_cur) : 0.0f; l_loc += p[i]; }
            }
            __half2 ph[4];
            ph[0] = __floats2half2_rn(p[0], p[1]);
            ph[1] = __floats2half2_rn(p[2], p[3]);
            ph[2] = __floats2half2_rn(p[4], p[5]);
            ph[3] = __floats2half2_rn(p[6], p[7]);
            uint4 pu;
            memcpy(&pu, ph, 16);
            *reinterpret_cast<uint4*>(&sP[r][c0]) = pu;
            l_loc += wmma_xor_lane_f(l_loc, 1);
            l_loc += wmma_xor_lane_f(l_loc, 2);
            if (seg == 0) {
                float alpha = (m_old > -1e29f) ? __expf(m_old - m_cur) : 0.0f;
                s_m[r] = m_cur;
                s_l[r] = s_l[r] * alpha + l_loc;
                s_alpha[r] = alpha;
            }
        }
        // Prefetch first 16 V rows while softmax sync completes!
        uint4 v_cur[4], v_nxt[4];
        load_v_16(kv0, v_cur);
        __syncthreads();

        // Rescale O_acc by s_alpha[r]
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            float a = s_alpha[w_q + i * 2 + hi];
            #pragma unroll
            for (int j = 0; j < 8; ++j) O_acc[j][i] *= a;
        }

        // --- C. ALL-4-WAVES Parallel O_acc += P[32, 32] @ V[32, 256] (2 passes of KV=16, ALL 256 D-dims!) ---
        stage_v_16(v_cur);
        __syncthreads();
        if (kv0 + 16 < max_kv) load_v_16(kv0 + 16, v_nxt);
        __builtin_amdgcn_sched_barrier(0);
        {
            f16x16 pa = lds_load_f16x16(&sP[w_q + ln15][0]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                f16x16 vb = lds_load_f16x16(&sh.sVT[w_d + j * 16 + ln15][0]);
                O_acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, O_acc[j]);
            }
        }
        if (kv0 + 16 < max_kv) {
            __syncthreads();
            stage_v_16(v_nxt);
            __syncthreads();
            f16x16 pa = lds_load_f16x16(&sP[w_q + ln15][16]);
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                f16x16 vb = lds_load_f16x16(&sh.sVT[w_d + j * 16 + ln15][0]);
                O_acc[j] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, vb, O_acc[j]);
            }
        }
        __syncthreads();
    }

    // 3. Finalize: O_acc / s_l[r] * sigmoid(gate) -> direct write to attn_out[q, hq, d]!
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int r = w_q + i * 2 + hi;
        int q = q0 + r;
        if (q < T) {
            float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
            const float* gr   = gate_all   ? (gate_all   + size_t(q) * q_dim + hq * 256 + w_d)       : nullptr;
            const __half* grh = qfull_fp16 ? (qfull_fp16 + size_t(q) * q_full_dim + hq * 512 + 256 + w_d) : nullptr;
            OT* out_r       = attn_out + size_t(q) * q_dim + hq * 256 + w_d;
            #pragma unroll
            for (int j = 0; j < 8; ++j) {
                int d = j * 16 + ln15;
                float g = grh ? __half2float(grh[d]) : gr[d];
                float v = (O_acc[j][i] * inv_l) / (1.0f + __expf(-g));
                if constexpr (std::is_same_v<OT, __half>) out_r[d] = __float2half_rn(v);
                else                                      out_r[d] = v;
            }
        }
    }
}

// ============================================================================
// 6. 4-Query Union-Pool Sparse WMMA FlashAttention-2 for Long-Context QSA Prefill (GQA-8!)
//    Packs 4 consecutive queries x 8 GQA heads = 32 rows (2 FULL 16-row WMMA tiles!).
//    Dedups the 4 queries' top-512 pool lists in LDS (~800 unique pools vs 2048 -> 2.5x less KV DRAM!),
//    keeps Q 100% in VGPRs, overlaps next K load with PV and V load with QK, < 32 KB LDS (2 blocks/CU)!
//    Grid: dim3(2 * ((T + 3) / 4)), Block: 256 (8 waves)
// ============================================================================
template <bool KV_Q8 = false, typename OT = float, int G = 8>
__global__ void __launch_bounds__(256, 2) k_qsa_sparse_flash2_wmma_4q(
    const float* __restrict__ q_all,
    const float* __restrict__ gate_all,
    const void* __restrict__ k_cache_v,
    const void* __restrict__ v_cache_v,
    const int32_t* __restrict__ top_pools,
    OT* __restrict__ attn_out,
    int pos0, int T,
    const __half* __restrict__ k_scales = nullptr,
    const __half* __restrict__ v_scales = nullptr,
    const __half* __restrict__ qfull_fp16 = nullptr)
{
    constexpr int NQ        = (G == 8) ? 4 : 2;  // 4 queries x 8H = 32 rows (Qwen4), 2 queries x 12H = 24 rows (Qwen3.8-FN)
    constexpr int N_ROWS    = NQ * G;            // 32 or 24 active rows within 32-row WMMA tile
    constexpr int Q_DIM     = 2 * G * 256;       // 4096 (16Q) or 6144 (24Q)
    constexpr int QFULL_DIM = 4 * G * 256;       // 8192 (16Q) or 12288 (24Q)
    const __half* k_cache = reinterpret_cast<const __half*>(k_cache_v);
    const __half* v_cache = reinterpret_cast<const __half*>(v_cache_v);
    const int8_t* k_q8    = reinterpret_cast<const int8_t*>(k_cache_v);
    const int8_t* v_q8    = reinterpret_cast<const int8_t*>(v_cache_v);
    constexpr uint32_t HT_SIZE = 4096;
    constexpr uint32_t HT_MASK = HT_SIZE - 1;
    constexpr uint32_t MAX_UNION = 2056;
    constexpr int K_STRIDE = 264; // 16-byte aligned (33 uint4)
    constexpr int V_STRIDE = 24;  // 16-byte aligned (3 uint4)

    int q_grp = blockIdx.x >> 1;
    int hk = blockIdx.x & 1; // adjacent blocks cover both KV heads of the same NQ queries!
    int q0 = q_grp * NQ;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int sub = lane & 15, half_id = lane >> 4;

    __shared__ uint32_t s_union[MAX_UNION]; // 8,224 B (persistent across attention loop)
    __shared__ uint32_t s_wave_cnt[8];      //    32 B
    __shared__ __attribute__((aligned(16))) union {
        uint32_t ht[HT_SIZE];               // 16,384 B (build phase only)
        struct {
            union {
                __half k_lds[16 * K_STRIDE]; //  8,448 B
                __half v_lds[256 * V_STRIDE];// 12,288 B
            } kv;
            float  s_lds[4][2][16][17];     //  8,704 B (4 K-splits x 2 row-blocks x 16 x 17)
            __half p_lds[32][24];           //  1,536 B
            float  row_scale[32];           //    128 B
            float  row_sum[32];             //    128 B
        } attn;                             // 22,784 B total -> grand total 31,040 B <= 32 KB!
    } sh;

    // --- Phase 1: Deduplicate union of 4 queries' top-512 pools + tail pools in LDS hash table ---
    #pragma unroll
    for (int i = 0; i < 16; ++i) sh.ht[tid + i * 256] = 0xFFFFFFFFu;
    __syncthreads();

    auto ht_insert = [&](uint32_t pid, uint32_t m_bits) {
        uint32_t key = pid & 0x0FFFFFFFu;
        uint32_t slot = (key * 2654435761u) >> 20;
        for (;;) {
            uint32_t cur = sh.ht[slot];
            if (cur == 0xFFFFFFFFu) {
                uint32_t prev = atomicCAS(&sh.ht[slot], 0xFFFFFFFFu, key | m_bits);
                if (prev == 0xFFFFFFFFu) break;
                cur = prev;
            }
            if ((cur & 0x0FFFFFFFu) == key) {
                atomicOr(&sh.ht[slot], m_bits);
                break;
            }
            slot = (slot + 1u) & HT_MASK;
        }
    };

    #pragma unroll
    for (int it = 0; it < NQ * 2; ++it) {
        int idx = tid + it * 256;
        int ql = idx >> 9;   // 0..NQ-1
        int pi = idx & 511;  // 0..511
        int t = q0 + ql;
        if (t < T) {
            int pos = pos0 + t;
            int pid = (pos < 2048) ? ((pi < (pos + 1) / 4) ? pi : -1)
                                   : top_pools[size_t(t) * 512 + pi];
            if (pid >= 0) ht_insert(uint32_t(pid), 1u << (28 + ql));
        }
    }
    // Insert incomplete tail pools for the NQ queries (causal mask handles exact token visibility!)
    if (tid < NQ) {
        int t = q0 + tid;
        if (t < T) {
            int pos = pos0 + t;
            int tp_id = (pos + 1) / 4; // incomplete pool containing pos (if (pos+1)%4 != 0)
            if (tp_id * 4 <= pos) ht_insert(uint32_t(tp_id), 1u << (28 + tid));
        }
    }
    __syncthreads();

    // Compact occupied hash entries into s_union[0..n_union-1] via block prefix sum
    uint32_t my_cnt = 0;
    uint32_t local_entries[16];
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        uint32_t v = sh.ht[tid * 16 + i];
        local_entries[i] = v;
        if (v != 0xFFFFFFFFu) my_cnt++;
    }
    uint32_t scan = my_cnt;
    #pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        uint32_t b = __shfl_up(scan, off, 32);
        if (lane >= off) scan += b;
    }
    if (lane == 31) s_wave_cnt[wave] = scan;
    __syncthreads();
    uint32_t prefix = scan - my_cnt;
    uint32_t n_union = 0;
    #pragma unroll
    for (int w = 0; w < 8; ++w) {
        if (w < wave) prefix += s_wave_cnt[w];
        n_union += s_wave_cnt[w];
    }
    uint32_t dst_i = prefix;
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        if (local_entries[i] != 0xFFFFFFFFu && dst_i < MAX_UNION) {
            s_union[dst_i++] = local_entries[i];
        }
    }
    __syncthreads();
    if (n_union > MAX_UNION) n_union = MAX_UNION;

    // --- Phase 2: Load Q[N_ROWS, 256] directly into VGPRs (q_frag[4] per wave, 4 K-splits x 2 row-blocks!) ---
    int s_rb = wave & 1;   // 0 or 1
    int s_kh = wave >> 1;  // 0..3 (each owns 64 dims of D=256)
    int q_rg = s_rb * 16 + sub;
    int q_ql = (G == 8) ? (q_rg >> 3) : (q_rg / G);
    int q_hl = (G == 8) ? (q_rg & 7)  : (q_rg % G);
    int q_tok = q0 + q_ql;
    int q_hq  = hk * G + q_hl;
    f16x16 q_frag[4];
    {
        bool live = (q_rg < N_ROWS) && (q_tok < T);
        const float4* qp = live ? reinterpret_cast<const float4*>(
            q_all + size_t(q_tok) * Q_DIM + q_hq * 256 + s_kh * 64) : nullptr;
        #pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            #pragma unroll
            for (int v = 0; v < 4; ++v) {
                float4 f = live ? qp[ks * 4 + v] : make_float4(0.0f, 0.0f, 0.0f, 0.0f);
                q_frag[ks][v * 4 + 0] = static_cast<_Float16>(f.x * 0.0625f);
                q_frag[ks][v * 4 + 1] = static_cast<_Float16>(f.y * 0.0625f);
                q_frag[ks][v * 4 + 2] = static_cast<_Float16>(f.z * 0.0625f);
                q_frag[ks][v * 4 + 3] = static_cast<_Float16>(f.w * 0.0625f);
            }
        }
    }

    f32x8 o_acc[2][2];
    o_acc[0][0] = {}; o_acc[0][1] = {}; o_acc[1][0] = {}; o_acc[1][1] = {};
    float running_max = -1e30f;
    float running_sum = 0.0f;

    int max_ctx_pos = pos0 + min(T, q0 + NQ);
    int n_tiles = int((n_union + 3) >> 2); // 4 pools = 16 KV positions per tile!

    // Thread assignments for K load (256 threads x 2 uint4 = 512 uint4 = 16 * 256 halfs)
    // and V load (16 keys x 16 dim-slices of 16 halfs = 256 threads x 2 uint4, DPP-transposed!)
    int v_key = lane & 15;
    int v_slice = (tid >> 4) * 16; // 0, 16, ..., 240
    bool v_odd = (v_key & 1) != 0;

    struct Tile {
        uint32_t pool[4];
        uint32_t valid_cnt;
        uint32_t members; // 4 bits per pool (bits 0..15)
    };

    auto read_tile = [&](int it, Tile& tl) {
        int base = it * 4;
        tl.valid_cnt = min(4, int(n_union) - base);
        tl.members = 0;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            if (j < int(tl.valid_cnt)) {
                uint32_t ent = s_union[base + j];
                tl.pool[j] = ent & 0x0FFFFFFFu;
                tl.members |= (ent >> 28) << (j * 4);
            } else {
                tl.pool[j] = 0x0FFFFFFFu;
            }
        }
    };

    auto tile_kv_pos = [&](const Tile& tl, int r) -> int {
        int j = r >> 2;
        uint32_t p = (j == 0) ? tl.pool[0] : ((j == 1) ? tl.pool[1] : ((j == 2) ? tl.pool[2] : tl.pool[3]));
        if (p == 0x0FFFFFFFu) return max_ctx_pos;
        return int(p * 4 + (r & 3));
    };

    auto load_k = [&](const Tile& tl, uint4 (&kr)[2]) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            int idx = tid + n * 256;
            int krow = idx >> 5;       // 0..15
            int d8 = (idx & 31) * 8;   // 0..248 step 8
            int kp = tile_kv_pos(tl, krow);
            if (kp < max_ctx_pos) {
                size_t hidx = size_t(kp) * 2 + hk;
                if constexpr (KV_Q8) {
                    kr[n] = wmma_dequant_kv_q8_8(k_q8 + hidx * 256 + d8, __half2float(k_scales[hidx * 8 + (d8 >> 5)]));
                } else {
                    kr[n] = *reinterpret_cast<const uint4*>(k_cache + hidx * 256 + d8);
                }
            } else {
                kr[n] = make_uint4(0, 0, 0, 0);
            }
        }
    };

    auto stage_k = [&](const uint4 (&kr)[2]) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) {
            int idx = tid + n * 256;
            int krow = idx >> 5;
            int d8 = (idx & 31) * 8;
            *reinterpret_cast<uint4*>(&sh.attn.kv.k_lds[krow * K_STRIDE + d8]) = kr[n];
        }
    };

    auto load_v = [&](const Tile& tl, uint4 (&vr)[2]) {
        int kp = tile_kv_pos(tl, v_key);
        if (kp < max_ctx_pos) {
            size_t hidx = size_t(kp) * 2 + hk;
            if constexpr (KV_Q8) {
                float sc = __half2float(v_scales[hidx * 8 + (v_slice >> 5)]);
                vr[0] = wmma_dequant_kv_q8_8(v_q8 + hidx * 256 + v_slice + 0, sc);
                vr[1] = wmma_dequant_kv_q8_8(v_q8 + hidx * 256 + v_slice + 8, sc);
            } else {
                const uint4* vp = reinterpret_cast<const uint4*>(v_cache + hidx * 256 + v_slice);
                vr[0] = vp[0]; vr[1] = vp[1];
            }
        } else {
            vr[0] = make_uint4(0, 0, 0, 0); vr[1] = make_uint4(0, 0, 0, 0);
        }
    };

    auto stage_v = [&](const uint4 (&vr)[2]) {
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
                *reinterpret_cast<uint32_t*>(&sh.attn.kv.v_lds[dim * V_STRIDE + (v_key & ~1)]) = pair;
            }
        }
    };

    if (n_tiles > 0) {
        Tile cur_tl, nxt_tl;
        uint4 k_regs[2], v_regs[2];
        read_tile(0, cur_tl);
        load_k(cur_tl, k_regs);

        for (int it = 0; it < n_tiles; ++it) {
            stage_k(k_regs);
            __syncthreads();
            // Prefetch V of current tile while computing Q @ K^T!
            load_v(cur_tl, v_regs);
            __builtin_amdgcn_sched_barrier(0);
            {
                f32x8 s_acc = {};
                #pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    int d0 = s_kh * 64 + ks * 16;
                    f16x16 kf = lds_load_f16x16(&sh.attn.kv.k_lds[sub * K_STRIDE + d0]);
                    s_acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(q_frag[ks], kf, s_acc);
                }
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    sh.attn.s_lds[s_kh][s_rb][2 * i + half_id][sub] = s_acc[i];
                }
            }
            __syncthreads();

            // Online causal+sparse softmax (128 threads = 32 rows x 4 lanes; 1 lane = 1 pool = 4 keys!)
            if (tid < 128) {
                int rg = tid >> 2;
                int seg = tid & 3;
                int rb = rg >> 4;
                int row = rg & 15;
                int ql = (G == 8) ? (rg >> 3) : (rg / G);
                int q_tok_s = q0 + ql;
                bool live_row = (rg < N_ROWS) && (q_tok_s < T);
                int abs_q = pos0 + q_tok_s;
                int tail_start = ((abs_q + 1) / 4) * 4;
                uint32_t pid = (seg == 0) ? cur_tl.pool[0] : ((seg == 1) ? cur_tl.pool[1]
                              : ((seg == 2) ? cur_tl.pool[2] : cur_tl.pool[3]));
                bool pool_ok = live_row && (pid != 0x0FFFFFFFu) &&
                               (int(pid * 4) >= tail_start || (((cur_tl.members >> (seg * 4 + ql)) & 1u) != 0u));

                float vals[4];
                float pmax = -1e30f;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    int col = seg * 4 + m;
                    int kp = int(pid * 4) + m;
                    bool ok = pool_ok && (kp <= abs_q) && (kp < max_ctx_pos);
                    float sc = ok ? (sh.attn.s_lds[0][rb][row][col] + sh.attn.s_lds[1][rb][row][col] +
                                     sh.attn.s_lds[2][rb][row][col] + sh.attn.s_lds[3][rb][row][col]) : -1e30f;
                    vals[m] = sc;
                    pmax = fmaxf(pmax, sc);
                }
                pmax = fmaxf(pmax, wmma_xor_lane_f(pmax, 1));
                pmax = fmaxf(pmax, wmma_xor_lane_f(pmax, 2));
                float prev_max = running_max;
                float next_max = fmaxf(prev_max, pmax);
                float prior_scale = (prev_max > -1e29f) ? __expf(prev_max - next_max) : 0.0f;
                float psum = 0.0f;
                #pragma unroll
                for (int m = 0; m < 4; ++m) {
                    float w = (vals[m] > -1e29f) ? __expf(vals[m] - next_max) : 0.0f;
                    psum += w;
                    sh.attn.p_lds[rg][seg * 4 + m] = __float2half(w);
                }
                psum += wmma_xor_lane_f(psum, 1);
                psum += wmma_xor_lane_f(psum, 2);
                running_max = next_max;
                running_sum = __builtin_fmaf(prior_scale, running_sum, psum);
                if (seg == 0) sh.attn.row_scale[rg] = prior_scale;
            }
            // Stage V into kv.v_lds (k_lds is no longer needed!) while softmax runs!
            stage_v(v_regs);
            __syncthreads();

            // Prefetch next tile's K while computing O += P @ V!
            if (it + 1 < n_tiles) {
                read_tile(it + 1, nxt_tl);
                load_k(nxt_tl, k_regs);
            }
            __builtin_amdgcn_sched_barrier(0);
            #pragma unroll
            for (int rb = 0; rb < 2; ++rb) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    float sc = sh.attn.row_scale[rb * 16 + 2 * i + half_id];
                    o_acc[rb][0][i] *= sc;
                    o_acc[rb][1][i] *= sc;
                }
            }
            #pragma unroll
            for (int dt = 0; dt < 2; ++dt) {
                int dim_tile = wave + dt * 8; // 8 waves x 2 tiles = 16 tiles = 256 dims!
                f16x16 vf = lds_load_f16x16(&sh.attn.kv.v_lds[(dim_tile * 16 + sub) * V_STRIDE]);
                f16x16 pf0 = lds_load_f16x16(&sh.attn.p_lds[sub][0]);
                f16x16 pf1 = lds_load_f16x16(&sh.attn.p_lds[16 + sub][0]);
                o_acc[0][dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf0, vf, o_acc[0][dt]);
                o_acc[1][dt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pf1, vf, o_acc[1][dt]);
            }
            cur_tl = nxt_tl;
            __syncthreads();
        }
    }

    if (tid < 128 && (tid & 3) == 0) {
        sh.attn.row_sum[tid >> 2] = running_sum;
    }
    __syncthreads();

    // Finalize: O / row_sum * sigmoid(gate) -> direct write to attn_out[q, hq, d]!
    #pragma unroll
    for (int rb = 0; rb < 2; ++rb) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            int rg = rb * 16 + 2 * i + half_id;
            int ql = (G == 8) ? (rg >> 3) : (rg / G);
            int hl = (G == 8) ? (rg & 7)  : (rg % G);
            int t = q0 + ql;
            if (rg < N_ROWS && t < T) {
                int hq = hk * G + hl;
                float denom = sh.attn.row_sum[rg];
                float inv_l = (denom > 0.0f) ? (1.0f / denom) : 0.0f;
                const float* gr   = gate_all   ? (gate_all   + size_t(t) * Q_DIM + hq * 256)          : nullptr;
                const __half* grh = qfull_fp16 ? (qfull_fp16 + size_t(t) * QFULL_DIM + hq * 512 + 256) : nullptr;
                OT* out_r       = attn_out + size_t(t) * Q_DIM + hq * 256;
                int d0 = wave * 16 + sub;
                int d1 = (wave + 8) * 16 + sub;
                float g0 = grh ? __half2float(grh[d0]) : gr[d0];
                float g1 = grh ? __half2float(grh[d1]) : gr[d1];
                float v0 = (o_acc[rb][0][i] * inv_l) / (1.0f + __expf(-g0));
                float v1 = (o_acc[rb][1][i] * inv_l) / (1.0f + __expf(-g1));
                if constexpr (std::is_same_v<OT, __half>) {
                    out_r[d0] = __float2half_rn(v0);
                    out_r[d1] = __float2half_rn(v1);
                } else {
                    out_r[d0] = v0;
                    out_r[d1] = v1;
                }
            }
        }
    }
}

// ============================================================================
// 6b. Legacy 1-Query Sparse FlashAttention-2 (kept for fallback/comparison)
//    BKV=64 (16 pools/iter, 33 iters!), 128-thread parallel softmax (4 expf/thread!)
//    Grid: dim3(2, T), Block: 128 (4 waves), LDS: 30.5 KB (2 blocks/CU!)
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_qsa_sparse_flash2_wmma(
    const float* __restrict__ q_all,
    const float* __restrict__ gate_all,
    const __half* __restrict__ k_cache,
    const __half* __restrict__ v_cache,
    const int32_t* __restrict__ top_pools,
    float* __restrict__ attn_out,
    int pos0, int T)
{
    int t = blockIdx.x, hk = blockIdx.y; // dim3(T, 2): 40 consecutive tokens share same hk -> 2x higher MALL KV hit rate!
    int pos = pos0 + t;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int ln15 = lane & 15, hi = lane >> 4;

    __shared__ __half sQ[16][264];    //  8,448 B
    __shared__ union {
        struct {
            __half sK[64][136];       // 17,408 B
            float  sS[8][64];         //  2,048 B
        } qk;                         // 19,456 B
        __half sVT[128][72];          // 18,432 B
    } sh;
    __shared__ __half    sP[16][72];  //  2,304 B
    __shared__ int32_t   s_kv[64];    //    256 B
    __shared__ float     s_m[8], s_l[8], s_alpha[8]; // 96 B -> 30,560 B <= 32 KB!

    {
        int qr = tid >> 3, qc = (tid & 7) * 32;
        if (qr < 8) {
            const float4* qs = reinterpret_cast<const float4*>(q_all + size_t(t) * 4096 + (hk * 8 + qr) * 256 + qc);
            __half2* qd = reinterpret_cast<__half2*>(&sQ[qr][qc]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                float4 v = qs[i];
                qd[2 * i]     = __floats2half2_rn(v.x * 0.0625f, v.y * 0.0625f);
                qd[2 * i + 1] = __floats2half2_rn(v.z * 0.0625f, v.w * 0.0625f);
            }
        } else {
            uint4* qd = reinterpret_cast<uint4*>(&sQ[qr][qc]);
            qd[0] = {0,0,0,0}; qd[1] = {0,0,0,0}; qd[2] = {0,0,0,0}; qd[3] = {0,0,0,0};
        }
        if (tid < 64) {
            int pr = 8 + (tid >> 3), pc = (tid & 7) * 8;
            *reinterpret_cast<uint4*>(&sP[pr][pc]) = {0,0,0,0};
        }
        if (tid < 8) { s_m[tid] = -1e30f; s_l[tid] = 0.0f; }
    }
    __syncthreads();

    f32x8 O_acc[4];
    #pragma unroll
    for (int j = 0; j < 4; ++j) O_acc[j] = {};

    const int32_t* tp = top_pools + size_t(t) * 512;
    int tail_start = ((pos + 1) / 4) * 4;
    bool dense_low = (pos < 2048);
    int n_pools = dense_low ? ((pos + 1) / 4) : 512;
    int n_iters = (n_pools + 15) / 16 + (tail_start <= pos ? 1 : 0);

    int kr = tid >> 1, kc_off = (tid & 1) * 64;

    for (int it = 0; it < n_iters; ++it) {
        bool is_tail = (it == (n_pools + 15) / 16);
        if (tid < 64) {
            int kv_p = -1;
            if (is_tail) {
                if (tail_start + tid <= pos) kv_p = tail_start + tid;
            } else {
                int p_idx = it * 16 + (tid >> 2);
                if (p_idx < n_pools) {
                    int pid = dense_low ? p_idx : tp[p_idx];
                    if (pid >= 0) kv_p = pid * 4 + (tid & 3);
                }
            }
            s_kv[tid] = kv_p;
        }
        __syncthreads();

        int kv_pos_load = s_kv[kr];
        const uint4* ks_base = (kv_pos_load >= 0) ? reinterpret_cast<const uint4*>(k_cache + (size_t(kv_pos_load) * 2 + hk) * 256 + kc_off) : nullptr;
        uint4 k_pf[8];
        // Load d_half=0 of K into sh.qk.sK
        {
            uint4* kd = reinterpret_cast<uint4*>(&sh.qk.sK[kr][kc_off]);
            if (ks_base) {
                #pragma unroll
                for (int q = 0; q < 8; ++q) kd[q] = ks_base[q];
            } else {
                #pragma unroll
                for (int q = 0; q < 8; ++q) kd[q] = {0,0,0,0};
            }
        }
        __syncthreads();
        // Prefetch d_half=1 of K into VGPRs while computing d_half=0 WMMAs!
        if (ks_base) {
            const uint4* ks1 = ks_base + 16; // +128 halfs = +16 uint4
            #pragma unroll
            for (int q = 0; q < 8; ++q) k_pf[q] = ks1[q];
        } else {
            #pragma unroll
            for (int q = 0; q < 8; ++q) k_pf[q] = {0,0,0,0};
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
        for (int i = 0; i < 4; ++i) {
            sh.qk.sS[i * 2 + hi][wave * 16 + ln15] = sc[i];
        }
        __syncthreads();

        // 128-thread PARALLEL Softmax (4 waves x 2 Q-heads, each lane handles cols lane & lane+32!)
        bool v0_ok = (s_kv[lane] >= 0), v1_ok = (s_kv[lane + 32] >= 0);
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int r = wave * 2 + kh;
            float v0 = v0_ok ? sh.qk.sS[r][lane]      : -1e30f;
            float v1 = v1_ok ? sh.qk.sS[r][lane + 32] : -1e30f;
            float m_blk = fmaxf(v0, v1);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) m_blk = fmaxf(m_blk, __shfl_xor(m_blk, off, 32));
            float m_old = s_m[r], m_cur = fmaxf(m_old, m_blk);
            float p0 = v0_ok ? expf(v0 - m_cur) : 0.0f;
            float p1 = v1_ok ? expf(v1 - m_cur) : 0.0f;
            float l_add = p0 + p1;
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) l_add += __shfl_xor(l_add, off, 32);
            sP[r][lane]      = __float2half(p0);
            sP[r][lane + 32] = __float2half(p1);
            if (lane == 0) {
                float alpha = (m_old > -1e29f) ? expf(m_old - m_cur) : 0.0f;
                s_m[r] = m_cur;
                s_l[r] = s_l[r] * alpha + l_add;
                s_alpha[r] = alpha;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            float a = s_alpha[i * 2 + hi];
            #pragma unroll
            for (int j = 0; j < 4; ++j) O_acc[j][i] *= a;
        }

        #pragma unroll
        for (int d_half = 0; d_half < 2; ++d_half) {
            int d0 = d_half * 128;
            if (kv_pos_load >= 0) {
                const uint4* vs = reinterpret_cast<const uint4*>(v_cache + (size_t(kv_pos_load) * 2 + hk) * 256 + d0 + kc_off);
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
    for (int i = 0; i < 4; ++i) {
        int r = i * 2 + hi;
        float inv_l = (s_l[r] > 0.0f) ? (1.0f / s_l[r]) : 0.0f;
        const float* gr = gate_all + size_t(t) * 4096 + (hk * 8 + r) * 256 + w_d;
        float* out_r    = attn_out + size_t(t) * 4096 + (hk * 8 + r) * 256 + w_d;
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            int d = j * 16 + ln15;
            out_r[d] = (O_acc[j][i] * inv_l) / (1.0f + expf(-gr[d]));
        }
    }
}

// ============================================================================
// 7. WMMA Lightning Indexer Pool Scorer (64x64 tile -> 64x less DRAM at 50K ctx!)
//    Grid: dim3((n_pool + 63)/64, (T + 63)/64), Block: 128 (4 waves -> 32x32/wave)
// ============================================================================
__global__ void __launch_bounds__(128, 2) k_qsa_idx_score_wmma(
    const float* __restrict__ q_idx,
    const float* __restrict__ idx_pool_cache,
    float* __restrict__ scores,
    int pos0, int T, int score_stride)
{
    int n_pool = (pos0 + T) / 4;
    int bp = blockIdx.x << 6, bt = blockIdx.y << 6;
    int tid = threadIdx.x, wave = tid >> 5, lane = tid & 31;
    int w_p = (wave & 1) * 32, w_t = (wave >> 1) * 32;
    int ln15 = lane & 15, hi = lane >> 4;

    // Causal early-out: if even the earliest pool in this 64-pool tile is future for the latest token!
    int t_max = min(T - 1, bt + 63);
    if (bp * 4 + 3 > pos0 + t_max) {
        #pragma unroll
        for (int it = 0; it < 2; ++it) for (int i = 0; i < 8; ++i) {
            int t = bt + w_t + it * 16 + i * 2 + hi;
            if (t < T) {
                int p0 = bp + w_p + ln15, p1 = p0 + 16;
                if (p0 < n_pool) scores[size_t(t) * score_stride + p0] = -1e30f;
                if (p1 < n_pool) scores[size_t(t) * score_stride + p1] = -1e30f;
            }
        }
        return;
    }

    __shared__ __half sK[64][136]; // 17,408 B (loaded ONCE for all 4 indexer heads!)
    __shared__ __half sQ[64][72];  //  9,216 B (64 dims at a time -> total 26.6 KB -> 2 blocks/CU!)

    // Load idx_pool_cache[bp..bp+63, 0..127] ONCE (128 threads -> 2 threads/row x 64 floats = 16 float4!)
    {
        int kr = tid >> 1, kc = (tid & 1) * 64;
        if (bp + kr < n_pool) {
            const float4* ks = reinterpret_cast<const float4*>(idx_pool_cache + size_t(bp + kr) * 128 + kc);
            __half2* kd = reinterpret_cast<__half2*>(&sK[kr][kc]);
            #pragma unroll
            for (int i = 0; i < 16; ++i) {
                float4 v = ks[i];
                kd[2 * i]     = __floats2half2_rn(v.x, v.y);
                kd[2 * i + 1] = __floats2half2_rn(v.z, v.w);
            }
        } else {
            uint4* kd = reinterpret_cast<uint4*>(&sK[kr][kc]);
            #pragma unroll
            for (int i = 0; i < 8; ++i) kd[i] = {0,0,0,0};
        }
    }

    f32x8 tot[2][2];
    #pragma unroll
    for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) tot[i][j] = {};

    int qr = tid >> 1, qc = (tid & 1) * 32; // 64 rows x 2 threads/row x 32 floats = 8 float4
    for (int h = 0; h < 4; ++h) {
        f32x8 dot[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i) for (int j = 0; j < 2; ++j) dot[i][j] = {};
        #pragma unroll
        for (int kh = 0; kh < 2; ++kh) {
            int k0_base = kh * 64;
            if (bt + qr < T) {
                const float4* qs = reinterpret_cast<const float4*>(q_idx + size_t(bt + qr) * 512 + h * 128 + k0_base + qc);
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
                f16x16 b0 = lds_load_f16x16(&sK[w_p + ln15][k0_base + kk]);
                f16x16 b1 = lds_load_f16x16(&sK[w_p + 16 + ln15][k0_base + kk]);
                dot[0][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b0, dot[0][0]);
                dot[0][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a0, b1, dot[0][1]);
                dot[1][0] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b0, dot[1][0]);
                dot[1][1] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a1, b1, dot[1][1]);
            }
            __syncthreads();
        }
        #pragma unroll
        for (int it = 0; it < 2; ++it) for (int jp = 0; jp < 2; ++jp) for (int i = 0; i < 8; ++i) {
            tot[it][jp][i] += fmaxf(0.0f, dot[it][jp][i]);
        }
    }

    constexpr float INV_SQRT128 = 0.08838834764831845f;
    #pragma unroll
    for (int it = 0; it < 2; ++it) for (int i = 0; i < 8; ++i) {
        int t = bt + w_t + it * 16 + i * 2 + hi;
        if (t < T) {
            int p0 = bp + w_p + ln15, p1 = p0 + 16;
            int q_pos = pos0 + t;
            if (p0 < n_pool) scores[size_t(t) * score_stride + p0] = (p0 * 4 + 3 > q_pos) ? -1e30f : (tot[it][0][i] * INV_SQRT128);
            if (p1 < n_pool) scores[size_t(t) * score_stride + p1] = (p1 * 4 + 3 > q_pos) ? -1e30f : (tot[it][1][i] * INV_SQRT128);
        }
    }
}

} // namespace halo
