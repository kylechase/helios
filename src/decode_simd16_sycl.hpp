#pragma once
// Native Intel Panther Lake Xe3 SIMD16 decode GEMV & MoE kernels.
// Xe3's native hardware execution width is SIMD16 (16 lanes per XVE); forcing SIMD32
// doubles per-thread GRF pressure and splits each 32-element HALO_Q4 block across 2 lanes.
// In SIMD16:
//  - Lane `l` (0..15) owns an entire 32-element block `b = l + 16*iter`
//  - 1x 128-bit `uint4` coalesced weight load (16 lanes x 16B = 256B = 4 exact cachelines)
//  - 1x `__half2` scale load (no duplicate scale loads across half-blocks)
//  - 4-stage XOR subgroup reduction (vs 5-stage in SIMD32)
//  - 64-thread WGs (4 SIMD16 subgroups) preserve grid size while maximizing Xe-core occupancy

#include "sycl_runtime.hpp"
#include "kernels_sycl.hpp"

namespace halo {

inline float warp_sum16(float v) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    v += sycl::permute_group_by_xor(sg, v, 8u);
    v += sycl::permute_group_by_xor(sg, v, 4u);
    v += sycl::permute_group_by_xor(sg, v, 2u);
    v += sycl::permute_group_by_xor(sg, v, 1u);
    return v;
}

inline int32_t dot32_q4_u4(uint4 q, int4 xlo, int4 xhi) {
    int32_t d = HALO_SUDOT4(true, int32_t(q.x & 0x0F0F0F0Fu), true, xlo.x, 0);
    d = HALO_SUDOT4(true, int32_t((q.x >> 4) & 0x0F0F0F0Fu), true, xhi.x, d);
    d = HALO_SUDOT4(true, int32_t(q.y & 0x0F0F0F0Fu), true, xlo.y, d);
    d = HALO_SUDOT4(true, int32_t((q.y >> 4) & 0x0F0F0F0Fu), true, xhi.y, d);
    d = HALO_SUDOT4(true, int32_t(q.z & 0x0F0F0F0Fu), true, xlo.z, d);
    d = HALO_SUDOT4(true, int32_t((q.z >> 4) & 0x0F0F0F0Fu), true, xhi.z, d);
    d = HALO_SUDOT4(true, int32_t(q.w & 0x0F0F0F0Fu), true, xlo.w, d);
    d = HALO_SUDOT4(true, int32_t((q.w >> 4) & 0x0F0F0F0Fu), true, xhi.w, d);
    return d;
}

// 4-rows-per-subgroup SIMD16 HALO_Q4 GEMV for T=1 (block=64 -> 16 rows/WG, grid=(N+15)/16)
template<int QMODE>
inline void k_gemv_halo_q4_4row_t1_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W, size_t row_bytes,
    const block_q8_1_act* Xq,
    float* Y, int K, int N, float scale) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
        int row0 = (blockIdx.x << 4) + (wave << 2);
        if (row0 >= N) return;
        int nb = K >> 5;
        size_t sc_off = size_t(nb) * 16;
        const uint8_t* r0 = W + size_t(row0) * row_bytes;
        const uint8_t* r1 = (row0 + 1 < N) ? (W + size_t(row0 + 1) * row_bytes) : r0;
        const uint8_t* r2 = (row0 + 2 < N) ? (W + size_t(row0 + 2) * row_bytes) : r0;
        const uint8_t* r3 = (row0 + 3 < N) ? (W + size_t(row0 + 3) * row_bytes) : r0;

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (int b = lane; b < nb; b += 16) {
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
            int32_t d0 = dot32_q4_u4(q0, xlo, xhi);
            int32_t d1 = dot32_q4_u4(q1, xlo, xhi);
            int32_t d2 = dot32_q4_u4(q2, xlo, xhi);
            int32_t d3 = dot32_q4_u4(q3, xlo, xhi);
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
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
        a0 = warp_sum16(a0); a1 = warp_sum16(a1); a2 = warp_sum16(a2); a3 = warp_sum16(a3);
        if (lane == 0) {
            Y[row0] = a0 * scale;
            if (row0 + 1 < N) Y[row0 + 1] = a1 * scale;
            if (row0 + 2 < N) Y[row0 + 2] = a2 * scale;
            if (row0 + 3 < N) Y[row0 + 3] = a3 * scale;
        }
    });
}

// 4-rows-per-subgroup SIMD16 Multi-Token HALO_Q4 GEMV (T=2..4; block=64, grid=(N+15)/16)
template<int MT, int QMODE>
inline void k_gemv_halo_q4_4row_mt_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W, size_t row_bytes,
    const block_q8_1_act* Xq,
    float* Y, int K, int N, float scale) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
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

        for (int b = lane; b < nb; b += 16) {
            int qoff = b << 4;
            uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
            uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
            uint4 q2 = *reinterpret_cast<const uint4*>(r2 + qoff);
            uint4 q3 = *reinterpret_cast<const uint4*>(r3 + qoff);
            float d0, mq0, d1, mq1, d2, mq2, d3, mq3;
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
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
                a0[m] += d0 * dx * float(dot32_q4_u4(q0, xlo, xhi)) + mq0 * xs;
                a1[m] += d1 * dx * float(dot32_q4_u4(q1, xlo, xhi)) + mq1 * xs;
                a2[m] += d2 * dx * float(dot32_q4_u4(q2, xlo, xhi)) + mq2 * xs;
                a3[m] += d3 * dx * float(dot32_q4_u4(q3, xlo, xhi)) + mq3 * xs;
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            a0[m] = warp_sum16(a0[m]); a1[m] = warp_sum16(a1[m]);
            a2[m] = warp_sum16(a2[m]); a3[m] = warp_sum16(a3[m]);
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

// 2-rows-per-subgroup SIMD16 Multi-Token HALO_Q4 GEMV (T=5..8; block=64, grid=(N+7)/8)
template<int MT, int QMODE>
inline void k_gemv_halo_q4_2row_mt_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W, size_t row_bytes,
    const block_q8_1_act* Xq,
    float* Y, int K, int N, int T, float scale) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
        int row0 = (blockIdx.x << 3) + (wave << 1);
        if (row0 >= N) return;
        int nb = K >> 5;
        size_t sc_off = size_t(nb) * 16;
        const uint8_t* r0 = W + size_t(row0) * row_bytes;
        const uint8_t* r1 = (row0 + 1 < N) ? (W + size_t(row0 + 1) * row_bytes) : r0;

        float a0[MT], a1[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

        for (int b = lane; b < nb; b += 16) {
            int qoff = b << 4;
            uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
            uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
            float d0, mq0, d1, mq1;
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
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
                a0[m] += d0 * dx * float(dot32_q4_u4(q0, xlo, xhi)) + mq0 * xs;
                a1[m] += d1 * dx * float(dot32_q4_u4(q1, xlo, xhi)) + mq1 * xs;
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            a0[m] = warp_sum16(a0[m]);
            a1[m] = warp_sum16(a1[m]);
        }
        if (lane == 0) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                Y[size_t(m) * N + row0] = a0[m] * scale;
                if (row0 + 1 < N) Y[size_t(m) * N + row0 + 1] = a1[m] * scale;
            }
        }
    });
}

// 2-rows-per-subgroup SIMD16 MoE Gate+Up+SiLU for T=1 (block=64 -> 8 rows/WG, grid=(512/8, 9))
// Halves Xq loads vs 1-row while matching 4-uint4 MLP of k_gemv_halo_q4_4row_t1_s16!
template<int QMODE>
inline void k_moe_gate_up_silu_t1_halo_q4_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const block_q8_1_act* Xq,
    const int32_t* top_idx,
    const uint8_t* W_gate_exps, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* W_up_exps,   size_t rb_up,   size_t exp_stride_up,
    const uint8_t* W_gate_sh,   size_t rb_gsh,
    const uint8_t* W_up_sh,     size_t rb_ush,
    float* inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
        int row0 = (blockIdx.x << 3) + (wave << 1), slot = blockIdx.y;
        int row1 = row0 + 1;
        if (row0 >= FF) return;
        const uint8_t *rg0, *ru0;
        if (slot < top_k) {
            int e = top_idx[slot];
            rg0 = W_gate_exps + size_t(e) * exp_stride_gate + size_t(row0) * rb_gate;
            ru0 = W_up_exps   + size_t(e) * exp_stride_up   + size_t(row0) * rb_up;
        } else {
            rg0 = W_gate_sh + size_t(row0) * rb_gsh;
            ru0 = W_up_sh   + size_t(row0) * rb_ush;
        }
        const uint8_t* rg1 = rg0 + ((slot < top_k) ? rb_gate : rb_gsh);
        const uint8_t* ru1 = ru0 + ((slot < top_k) ? rb_up   : rb_ush);
        int nb = D >> 5;
        size_t sc_off = size_t(nb) * 16;
        float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
        for (int b = lane; b < nb; b += 16) {
            const block_q8_1_act& xb = Xq[b];
            int4 xlo, xhi;
            memcpy(&xlo, xb.qs, 16);
            memcpy(&xhi, xb.qs + 16, 16);
            float dx = xb.d, xs = xb.s;
            int qoff = b << 4;
            uint4 qg0 = *reinterpret_cast<const uint4*>(rg0 + qoff);
            uint4 qu0 = *reinterpret_cast<const uint4*>(ru0 + qoff);
            uint4 qg1 = *reinterpret_cast<const uint4*>(rg1 + qoff);
            uint4 qu1 = *reinterpret_cast<const uint4*>(ru1 + qoff);
            int32_t dg0 = dot32_q4_u4(qg0, xlo, xhi);
            int32_t du0 = dot32_q4_u4(qu0, xlo, xhi);
            int32_t dg1 = dot32_q4_u4(qg1, xlo, xhi);
            int32_t du1 = dot32_q4_u4(qu1, xlo, xhi);
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
                float2 sg0 = __half22float2(reinterpret_cast<const __half2*>(rg0 + sc_off)[sb]);
                float2 su0 = __half22float2(reinterpret_cast<const __half2*>(ru0 + sc_off)[sb]);
                float2 sg1 = __half22float2(reinterpret_cast<const __half2*>(rg1 + sc_off)[sb]);
                float2 su1 = __half22float2(reinterpret_cast<const __half2*>(ru1 + sc_off)[sb]);
                ag0 += sg0.x * dx * float(dg0) + sg0.y * xs;
                au0 += su0.x * dx * float(du0) + su0.y * xs;
                ag1 += sg1.x * dx * float(dg1) + sg1.y * xs;
                au1 += su1.x * dx * float(du1) + su1.y * xs;
            } else {
                int sb = (QMODE == 3) ? (b >> 1) : b;
                float sg0 = __half2float(reinterpret_cast<const __half*>(rg0 + sc_off)[sb]);
                float su0 = __half2float(reinterpret_cast<const __half*>(ru0 + sc_off)[sb]);
                float sg1 = __half2float(reinterpret_cast<const __half*>(rg1 + sc_off)[sb]);
                float su1 = __half2float(reinterpret_cast<const __half*>(ru1 + sc_off)[sb]);
                ag0 += sg0 * (dx * float(dg0) - 8.0f * xs);
                au0 += su0 * (dx * float(du0) - 8.0f * xs);
                ag1 += sg1 * (dx * float(dg1) - 8.0f * xs);
                au1 += su1 * (dx * float(du1) - 8.0f * xs);
            }
        }
        ag0 = warp_sum16(ag0); au0 = warp_sum16(au0);
        ag1 = warp_sum16(ag1); au1 = warp_sum16(au1);
        if (lane == 0) {
            size_t base = size_t(slot) * FF;
            inter_buf[base + row0] = (ag0 / (1.0f + expf(-ag0))) * au0;
            inter_buf[base + row1] = (ag1 / (1.0f + expf(-ag1))) * au1;
        }
    });
}

// 2-rows-per-subgroup SIMD16 MoE Gate+Up+SiLU for deduplicated T=2..8 (block=64, grid=(FF/8, top_k*T))
template<int MC, int QMODE>
inline void k_moe_gate_up_dedup_halo_q4_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const block_q8_1_act* Xq,
    const int32_t* uniq_exp, const int8_t* uniq_cnt,
    const int8_t* uniq_toks, const int8_t* uniq_slots,
    const uint8_t* W_gate_exps, size_t rb_gate, size_t exp_stride_gate,
    const uint8_t* W_up_exps,   size_t rb_up,   size_t exp_stride_up,
    float* inter_buf, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int u_idx = blockIdx.y;
        int e = uniq_exp[u_idx];
        if (e < 0) return;
        int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
        int row0 = (blockIdx.x << 3) + (wave << 1);
        int row1 = row0 + 1;
        if (row0 >= FF) return;
        int cnt = uniq_cnt[u_idx];
        const int8_t* toks  = uniq_toks  + u_idx * 8;
        const int8_t* slots = uniq_slots + u_idx * 8;

        const uint8_t* rg0 = W_gate_exps + size_t(e) * exp_stride_gate + size_t(row0) * rb_gate;
        const uint8_t* rg1 = rg0 + rb_gate;
        const uint8_t* ru0 = W_up_exps   + size_t(e) * exp_stride_up   + size_t(row0) * rb_up;
        const uint8_t* ru1 = ru0 + rb_up;
        int nb = D >> 5;
        size_t sc_off = size_t(nb) * 16;
        int n_slots = top_k + 1;

        if (cnt == 1) {
            int t0 = toks[0], sl0 = slots[0];
            float ag0 = 0.0f, au0 = 0.0f, ag1 = 0.0f, au1 = 0.0f;
            for (int b = lane; b < nb; b += 16) {
                const block_q8_1_act& xb = Xq[size_t(t0) * nb + b];
                int4 xlo, xhi;
                memcpy(&xlo, xb.qs, 16);
                memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d, xs = xb.s;
                int qoff = b << 4;
                uint4 qg0 = *reinterpret_cast<const uint4*>(rg0 + qoff);
                uint4 qu0 = *reinterpret_cast<const uint4*>(ru0 + qoff);
                uint4 qg1 = *reinterpret_cast<const uint4*>(rg1 + qoff);
                uint4 qu1 = *reinterpret_cast<const uint4*>(ru1 + qoff);
                int32_t pg0 = dot32_q4_u4(qg0, xlo, xhi);
                int32_t pu0 = dot32_q4_u4(qu0, xlo, xhi);
                int32_t pg1 = dot32_q4_u4(qg1, xlo, xhi);
                int32_t pu1 = dot32_q4_u4(qu1, xlo, xhi);
                if constexpr (QMODE == 2 || QMODE == 1) {
                    int sb = (QMODE == 2) ? (b >> 1) : b;
                    float2 sg0 = __half22float2(reinterpret_cast<const __half2*>(rg0 + sc_off)[sb]);
                    float2 su0 = __half22float2(reinterpret_cast<const __half2*>(ru0 + sc_off)[sb]);
                    float2 sg1 = __half22float2(reinterpret_cast<const __half2*>(rg1 + sc_off)[sb]);
                    float2 su1 = __half22float2(reinterpret_cast<const __half2*>(ru1 + sc_off)[sb]);
                    ag0 += sg0.x * dx * float(pg0) + sg0.y * xs;
                    au0 += su0.x * dx * float(pu0) + su0.y * xs;
                    ag1 += sg1.x * dx * float(pg1) + sg1.y * xs;
                    au1 += su1.x * dx * float(pu1) + su1.y * xs;
                } else {
                    int sb = (QMODE == 3) ? (b >> 1) : b;
                    float sg0 = __half2float(reinterpret_cast<const __half*>(rg0 + sc_off)[sb]);
                    float su0 = __half2float(reinterpret_cast<const __half*>(ru0 + sc_off)[sb]);
                    float sg1 = __half2float(reinterpret_cast<const __half*>(rg1 + sc_off)[sb]);
                    float su1 = __half2float(reinterpret_cast<const __half*>(ru1 + sc_off)[sb]);
                    ag0 += sg0 * (dx * float(pg0) - 8.0f * xs);
                    au0 += su0 * (dx * float(pu0) - 8.0f * xs);
                    ag1 += sg1 * (dx * float(pg1) - 8.0f * xs);
                    au1 += su1 * (dx * float(pu1) - 8.0f * xs);
                }
            }
            ag0 = warp_sum16(ag0); au0 = warp_sum16(au0);
            ag1 = warp_sum16(ag1); au1 = warp_sum16(au1);
            if (lane == 0) {
                size_t base = (size_t(t0) * n_slots + sl0) * FF;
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

        for (int b = lane; b < nb; b += 16) {
            int qoff = b << 4;
            uint4 qg0 = *reinterpret_cast<const uint4*>(rg0 + qoff);
            uint4 qu0 = *reinterpret_cast<const uint4*>(ru0 + qoff);
            uint4 qg1 = *reinterpret_cast<const uint4*>(rg1 + qoff);
            uint4 qu1 = *reinterpret_cast<const uint4*>(ru1 + qoff);
            float dg0, mg0, du0, mu0, dg1, mg1, du1, mu1;
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
                float2 sg0 = __half22float2(reinterpret_cast<const __half2*>(rg0 + sc_off)[sb]);
                float2 su0 = __half22float2(reinterpret_cast<const __half2*>(ru0 + sc_off)[sb]);
                float2 sg1 = __half22float2(reinterpret_cast<const __half2*>(rg1 + sc_off)[sb]);
                float2 su1 = __half22float2(reinterpret_cast<const __half2*>(ru1 + sc_off)[sb]);
                dg0 = sg0.x; mg0 = sg0.y; du0 = su0.x; mu0 = su0.y;
                dg1 = sg1.x; mg1 = sg1.y; du1 = su1.x; mu1 = su1.y;
            } else {
                int sb = (QMODE == 3) ? (b >> 1) : b;
                dg0 = __half2float(reinterpret_cast<const __half*>(rg0 + sc_off)[sb]); mg0 = -8.0f * dg0;
                du0 = __half2float(reinterpret_cast<const __half*>(ru0 + sc_off)[sb]); mu0 = -8.0f * du0;
                dg1 = __half2float(reinterpret_cast<const __half*>(rg1 + sc_off)[sb]); mg1 = -8.0f * dg1;
                du1 = __half2float(reinterpret_cast<const __half*>(ru1 + sc_off)[sb]); mu1 = -8.0f * du1;
            }
            #pragma unroll
            for (int k = 0; k < MC; ++k) if (k < cnt) {
                const block_q8_1_act& xb = Xq[size_t(t_arr[k]) * nb + b];
                int4 xlo, xhi;
                memcpy(&xlo, xb.qs, 16);
                memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d, xs = xb.s;
                ag0[k] += dg0 * dx * float(dot32_q4_u4(qg0, xlo, xhi)) + mg0 * xs;
                au0[k] += du0 * dx * float(dot32_q4_u4(qu0, xlo, xhi)) + mu0 * xs;
                ag1[k] += dg1 * dx * float(dot32_q4_u4(qg1, xlo, xhi)) + mg1 * xs;
                au1[k] += du1 * dx * float(dot32_q4_u4(qu1, xlo, xhi)) + mu1 * xs;
            }
        }
        #pragma unroll
        for (int k = 0; k < MC; ++k) if (k < cnt) {
            float g0 = warp_sum16(ag0[k]), u0 = warp_sum16(au0[k]);
            float g1 = warp_sum16(ag1[k]), u1 = warp_sum16(au1[k]);
            if (lane == 0) {
                size_t base = (size_t(t_arr[k]) * n_slots + s_arr[k]) * FF;
                inter_buf[base + row0] = (g0 / (1.0f + expf(-g0))) * u0;
                inter_buf[base + row1] = (g1 / (1.0f + expf(-g1))) * u1;
            }
        }
    });
}

// SIMD16 2-rows-per-subgroup MoE Down + Reduce (block=64 -> 8 rows/WG, grid=(D/8))
template<int MT, int QMODE>
inline void k_moe_down_dedup_halo_q4_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const block_q8_1_act* moe_q8,
    const int32_t* uniq_exp, const int8_t* uniq_cnt,
    const int8_t* uniq_toks, const int8_t* uniq_slots,
    const int32_t* n_uniq_ptr,
    const float* top_w, const float* sh_gate,
    const uint8_t* W_down_exps, size_t rb_down, size_t exp_stride_down,
    const uint8_t* W_down_sh,   uint32_t t_dsh, size_t rb_dsh,
    float* out_buf, int T, int D = 2048, int FF = 512, int top_k = 8) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int wave = threadIdx.x >> 4, lane = threadIdx.x & 15;
        int row0 = (blockIdx.x << 3) + (wave << 1);
        int row1 = row0 + 1;
        if (row0 >= D) return;
        int n_uniq = n_uniq_ptr[0];
        int nb = FF >> 5;
        int n_slots = top_k + 1;
        size_t sc_off = size_t(nb) * 16;

        float acc0[MT], acc1[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

        for (int b = lane; b < nb; b += 16) {
            int qoff = b << 4;
            if constexpr (MT == 1) {
                #pragma unroll 2
                for (int u = 0; u < n_uniq; ++u) {
                    int e = uniq_exp[u], sl = uniq_slots[u * 8];
                    const uint8_t* r0 = W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down;
                    const uint8_t* r1 = r0 + rb_down;
                    uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
                    uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
                    const block_q8_1_act& xb = moe_q8[size_t(sl) * nb + b];
                    int4 xlo, xhi;
                    memcpy(&xlo, xb.qs, 16);
                    memcpy(&xhi, xb.qs + 16, 16);
                    float dx = xb.d, xs = xb.s;
                    float w = top_w[sl];
                    if constexpr (QMODE == 2 || QMODE == 1) {
                        int sb = (QMODE == 2) ? (b >> 1) : b;
                        float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
                        float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
                        acc0[0] += w * (s0.x * dx * float(dot32_q4_u4(q0, xlo, xhi)) + s0.y * xs);
                        acc1[0] += w * (s1.x * dx * float(dot32_q4_u4(q1, xlo, xhi)) + s1.y * xs);
                    } else {
                        int sb = (QMODE == 3) ? (b >> 1) : b;
                        float d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]);
                        float d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]);
                        acc0[0] += w * d0 * (dx * float(dot32_q4_u4(q0, xlo, xhi)) - 8.0f * xs);
                        acc1[0] += w * d1 * (dx * float(dot32_q4_u4(q1, xlo, xhi)) - 8.0f * xs);
                    }
                }
            } else {
                for (int u = 0; u < n_uniq; ++u) {
                    int e = uniq_exp[u], cnt = uniq_cnt[u];
                    const int8_t* toks  = uniq_toks  + u * 8;
                    const int8_t* slots = uniq_slots + u * 8;
                    const uint8_t* r0 = W_down_exps + size_t(e) * exp_stride_down + size_t(row0) * rb_down;
                    const uint8_t* r1 = r0 + rb_down;
                    uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
                    uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
                    float d0, mq0, d1, mq1;
                    if constexpr (QMODE == 2 || QMODE == 1) {
                        int sb = (QMODE == 2) ? (b >> 1) : b;
                        float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
                        float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
                        d0 = s0.x; mq0 = s0.y; d1 = s1.x; mq1 = s1.y;
                    } else {
                        int sb = (QMODE == 3) ? (b >> 1) : b;
                        d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]); mq0 = -8.0f * d0;
                        d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]); mq1 = -8.0f * d1;
                    }
                    for (int k = 0; k < cnt; ++k) {
                        int t = toks[k], sl = slots[k];
                        const block_q8_1_act& xb = moe_q8[(size_t(t) * n_slots + sl) * nb + b];
                        int4 xlo, xhi;
                        memcpy(&xlo, xb.qs, 16);
                        memcpy(&xhi, xb.qs + 16, 16);
                        float dx = xb.d, xs = xb.s;
                        float w = top_w[t * top_k + sl];
                        float p0 = w * (d0 * dx * float(dot32_q4_u4(q0, xlo, xhi)) + mq0 * xs);
                        float p1 = w * (d1 * dx * float(dot32_q4_u4(q1, xlo, xhi)) + mq1 * xs);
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
            if (t_dsh == GGML_Q8_0 || t_dsh == GGML_HALO_Q8_0) {
                int4 w0l, w0h, w1l, w1h;
                float dw0, dw1;
                if (t_dsh == GGML_Q8_0) {
                    const auto* b0 = reinterpret_cast<const block_q8_0*>(rsh0) + b;
                    const auto* b1 = reinterpret_cast<const block_q8_0*>(rsh1) + b;
                    memcpy(&w0l, b0->qs, 16); memcpy(&w0h, b0->qs + 16, 16);
                    memcpy(&w1l, b1->qs, 16); memcpy(&w1h, b1->qs + 16, 16);
                    dw0 = d_fp16_to_f32(b0->d);
                    dw1 = d_fp16_to_f32(b1->d);
                } else {
                    size_t q8_sc_off = size_t(nb) * 32;
                    w0l = *reinterpret_cast<const int4*>(rsh0 + (b << 5));
                    w0h = *reinterpret_cast<const int4*>(rsh0 + (b << 5) + 16);
                    w1l = *reinterpret_cast<const int4*>(rsh1 + (b << 5));
                    w1h = *reinterpret_cast<const int4*>(rsh1 + (b << 5) + 16);
                    dw0 = __half2float(reinterpret_cast<const __half*>(rsh0 + q8_sc_off)[b]);
                    dw1 = __half2float(reinterpret_cast<const __half*>(rsh1 + q8_sc_off)[b]);
                }
                #pragma unroll
                for (int m = 0; m < MT; ++m) if (m < T) {
                    const block_q8_1_act& xb = moe_q8[(size_t(m) * n_slots + top_k) * nb + b];
                    int4 xlo, xhi;
                    memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
                    int32_t d0 = HALO_SUDOT4(true, w0l.x, true, xlo.x, 0);
                    d0 = HALO_SUDOT4(true, w0l.y, true, xlo.y, d0);
                    d0 = HALO_SUDOT4(true, w0l.z, true, xlo.z, d0);
                    d0 = HALO_SUDOT4(true, w0l.w, true, xlo.w, d0);
                    d0 = HALO_SUDOT4(true, w0h.x, true, xhi.x, d0);
                    d0 = HALO_SUDOT4(true, w0h.y, true, xhi.y, d0);
                    d0 = HALO_SUDOT4(true, w0h.z, true, xhi.z, d0);
                    d0 = HALO_SUDOT4(true, w0h.w, true, xhi.w, d0);
                    int32_t d1 = HALO_SUDOT4(true, w1l.x, true, xlo.x, 0);
                    d1 = HALO_SUDOT4(true, w1l.y, true, xlo.y, d1);
                    d1 = HALO_SUDOT4(true, w1l.z, true, xlo.z, d1);
                    d1 = HALO_SUDOT4(true, w1l.w, true, xlo.w, d1);
                    d1 = HALO_SUDOT4(true, w1h.x, true, xhi.x, d1);
                    d1 = HALO_SUDOT4(true, w1h.y, true, xhi.y, d1);
                    d1 = HALO_SUDOT4(true, w1h.z, true, xhi.z, d1);
                    d1 = HALO_SUDOT4(true, w1h.w, true, xhi.w, d1);
                    float g = sh_gate[m];
                    acc0[m] += g * (dw0 * xb.d * float(d0));
                    acc1[m] += g * (dw1 * xb.d * float(d1));
                }
            } else {
                uint4 qs0 = *reinterpret_cast<const uint4*>(rsh0 + qoff);
                uint4 qs1 = *reinterpret_cast<const uint4*>(rsh1 + qoff);
                float ds0, ms0, ds1, ms1;
                if (t_dsh == GGML_HALO_Q4_1 || t_dsh == GGML_HALO_Q4_1_64) {
                    int sb = (t_dsh == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
                    float2 s0 = __half22float2(reinterpret_cast<const __half2*>(rsh0 + sc_off)[sb]);
                    float2 s1 = __half22float2(reinterpret_cast<const __half2*>(rsh1 + sc_off)[sb]);
                    ds0 = s0.x; ms0 = s0.y; ds1 = s1.x; ms1 = s1.y;
                } else {
                    int sb = (t_dsh == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
                    ds0 = __half2float(reinterpret_cast<const __half*>(rsh0 + sc_off)[sb]); ms0 = -8.0f * ds0;
                    ds1 = __half2float(reinterpret_cast<const __half*>(rsh1 + sc_off)[sb]); ms1 = -8.0f * ds1;
                }
                #pragma unroll
                for (int m = 0; m < MT; ++m) if (m < T) {
                    const block_q8_1_act& xb = moe_q8[(size_t(m) * n_slots + top_k) * nb + b];
                    int4 xlo, xhi;
                    memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
                    float dx = xb.d, xs = xb.s;
                    float g = sh_gate[m];
                    acc0[m] += g * (ds0 * dx * float(dot32_q4_u4(qs0, xlo, xhi)) + ms0 * xs);
                    acc1[m] += g * (ds1 * dx * float(dot32_q4_u4(qs1, xlo, xhi)) + ms1 * xs);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            float v0 = warp_sum16(acc0[m]);
            float v1 = warp_sum16(acc1[m]);
            if (lane == 0) {
                out_buf[size_t(m) * D + row0] = v0;
                out_buf[size_t(m) * D + row1] = v1;
            }
        }
    });
}

// ============================================================================
// Native SIMD16 2-Row K-Split HALO_Q8_0 GEMV + 8-Lane-Block HC Up Decode
// Targets HC decode (#1 decode bottleneck: 21.7% of T=1, 20.0% of T=3 on Xe3)
// ============================================================================
inline int32_t dot32_q8_i4(int4 wlo, int4 whi, int4 xlo, int4 xhi) {
    int32_t d = HALO_SUDOT4(true, wlo.x, true, xlo.x, 0);
    d = HALO_SUDOT4(true, wlo.y, true, xlo.y, d);
    d = HALO_SUDOT4(true, wlo.z, true, xlo.z, d);
    d = HALO_SUDOT4(true, wlo.w, true, xlo.w, d);
    d = HALO_SUDOT4(true, whi.x, true, xhi.x, d);
    d = HALO_SUDOT4(true, whi.y, true, xhi.y, d);
    d = HALO_SUDOT4(true, whi.z, true, xhi.z, d);
    d = HALO_SUDOT4(true, whi.w, true, xhi.w, d);
    return d;
}

inline float warp_sum8_s16(float v) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    v += sycl::permute_group_by_xor(sg, v, 4u);
    v += sycl::permute_group_by_xor(sg, v, 2u);
    v += sycl::permute_group_by_xor(sg, v, 1u);
    return v;
}

inline float warp_max8_s16(float v) {
    auto sg = sycl::ext::oneapi::this_work_item::get_sub_group();
    v = fmaxf(v, sycl::permute_group_by_xor(sg, v, 4u));
    v = fmaxf(v, sycl::permute_group_by_xor(sg, v, 2u));
    v = fmaxf(v, sycl::permute_group_by_xor(sg, v, 1u));
    return v;
}

// 2-row K-split SIMD16 HALO_Q8_0 GEMV (Grid: (N+1)/2, Block: 128 = 8 SIMD16 subgroups)
// Doubles load width (int4 128b vs int2 64b) and halves X_q8 L2 reads across 2 output rows!
template<int MT>
inline void k_gemv_halo_q8_2row_ksplit_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W, size_t row_bytes,
    const block_q8_1_act* Xq,
    float* Y, int K, int N, int T, float scale) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int row0 = blockIdx.x << 1;
        if (row0 >= N) return;
        bool has1 = (row0 + 1 < N);
        int wave = threadIdx.x >> 4; // 0..7
        int lane = threadIdx.x & 15; // 0..15
        int nb = K >> 5;
        size_t sc_off = size_t(nb) * 32;

        const uint8_t* r0 = W + size_t(row0) * row_bytes;
        const uint8_t* r1 = has1 ? (W + size_t(row0 + 1) * row_bytes) : r0;
        const __half* ds0 = reinterpret_cast<const __half*>(r0 + sc_off);
        const __half* ds1 = reinterpret_cast<const __half*>(r1 + sc_off);

        float a0[MT], a1[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

        for (int b = (wave << 4) + lane; b < nb; b += 128) {
            int qoff = b << 5;
            int4 w0_lo = *reinterpret_cast<const int4*>(r0 + qoff);
            int4 w0_hi = *reinterpret_cast<const int4*>(r0 + qoff + 16);
            float dw0 = __half2float(ds0[b]);
            int4 w1_lo = *reinterpret_cast<const int4*>(r1 + qoff);
            int4 w1_hi = *reinterpret_cast<const int4*>(r1 + qoff + 16);
            float dw1 = __half2float(ds1[b]);

            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
                int4 xlo, xhi;
                memcpy(&xlo, xb.qs, 16);
                memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d;
                a0[m] += dw0 * dx * float(dot32_q8_i4(w0_lo, w0_hi, xlo, xhi));
                a1[m] += dw1 * dx * float(dot32_q8_i4(w1_lo, w1_hi, xlo, xhi));
            }
        }

        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][8][MT]>(_it.get_group());
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v0 = warp_sum16(a0[m]);
            float v1 = warp_sum16(a1[m]);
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
    });
}

// Native SIMD16 Fused HC Up + Sigmoid + Gated Mean (K=256, hc=4, Grid: D/8, Block: 64)
// Each SIMD16 subgroup handles 2 hidden dims (lanes 0..7 and 8..15), 128-bit uint4/int4 loads, 3-stage XOR!
template<int MT>
inline void k_hc_up_from_lo_inj_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W_up, uint32_t type_up, size_t rb_up,
    const float* lo_buf, int lo_stride,
    const float* xn, float* mixed,
    int D, int T) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        auto& s_lo_q8 = *sycl::ext::oneapi::group_local_memory_for_overwrite<block_q8_1_act[MT][8]>(_it.get_group());
        int tid  = threadIdx.x; // 0..63
        int blk  = tid >> 3;    // 0..7 (8 blocks of 32 floats)
        int sub  = tid & 7;     // 0..7 (4 floats/thread -> 32 floats/block)

        // Quantize SiLU(lo_buf[0..255]) into SLM using 8-lane half-subgroups (3-stage XOR!)
        #pragma unroll
        for (int m = 0; m < MT; ++m) if (m < T) {
            const float* src = lo_buf + size_t(m) * lo_stride + (blk << 5) + (sub << 2);
            float4 f4 = *reinterpret_cast<const float4*>(src);
            float v0 = f4.x / (1.0f + expf(-f4.x));
            float v1 = f4.y / (1.0f + expf(-f4.y));
            float v2 = f4.z / (1.0f + expf(-f4.z));
            float v3 = f4.w / (1.0f + expf(-f4.w));
            float amax = warp_max8_s16(fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3))));
            float d  = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            int32_t q0 = __float2int_rn(v0 * id);
            int32_t q1 = __float2int_rn(v1 * id);
            int32_t q2 = __float2int_rn(v2 * id);
            int32_t q3 = __float2int_rn(v3 * id);
            float qsum = warp_sum8_s16(float(q0 + q1 + q2 + q3));
            block_q8_1_act& dst = s_lo_q8[m][blk];
            dst.qs[(sub << 2) + 0] = static_cast<int8_t>(q0);
            dst.qs[(sub << 2) + 1] = static_cast<int8_t>(q1);
            dst.qs[(sub << 2) + 2] = static_cast<int8_t>(q2);
            dst.qs[(sub << 2) + 3] = static_cast<int8_t>(q3);
            if (sub == 0) { dst.d = d; dst.s = d * qsum; }
        }
        __syncthreads();

        int d = (blockIdx.x << 3) + blk; // 8 hidden dims per WG
        if (d >= D) return;
        int b = sub; // 0..7 -> covers all K=256 in 1 step!

        const uint8_t* r0 = W_up + size_t(0 * D + d) * rb_up;
        const uint8_t* r1 = W_up + size_t(1 * D + d) * rb_up;
        const uint8_t* r2 = W_up + size_t(2 * D + d) * rb_up;
        const uint8_t* r3 = W_up + size_t(3 * D + d) * rb_up;

        if (type_up == GGML_HALO_Q8_0) {
            int qoff = b << 5;
            int4 w0_lo = *reinterpret_cast<const int4*>(r0 + qoff), w0_hi = *reinterpret_cast<const int4*>(r0 + qoff + 16);
            int4 w1_lo = *reinterpret_cast<const int4*>(r1 + qoff), w1_hi = *reinterpret_cast<const int4*>(r1 + qoff + 16);
            int4 w2_lo = *reinterpret_cast<const int4*>(r2 + qoff), w2_hi = *reinterpret_cast<const int4*>(r2 + qoff + 16);
            int4 w3_lo = *reinterpret_cast<const int4*>(r3 + qoff), w3_hi = *reinterpret_cast<const int4*>(r3 + qoff + 16);
            float d0 = __half2float(reinterpret_cast<const __half*>(r0 + 256)[b]);
            float d1 = __half2float(reinterpret_cast<const __half*>(r1 + 256)[b]);
            float d2 = __half2float(reinterpret_cast<const __half*>(r2 + 256)[b]);
            float d3 = __half2float(reinterpret_cast<const __half*>(r3 + 256)[b]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = s_lo_q8[m][b];
                int4 xlo, xhi;
                memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d;
                float a0 = warp_sum8_s16(d0 * dx * float(dot32_q8_i4(w0_lo, w0_hi, xlo, xhi)));
                float a1 = warp_sum8_s16(d1 * dx * float(dot32_q8_i4(w1_lo, w1_hi, xlo, xhi)));
                float a2 = warp_sum8_s16(d2 * dx * float(dot32_q8_i4(w2_lo, w2_hi, xlo, xhi)));
                float a3 = warp_sum8_s16(d3 * dx * float(dot32_q8_i4(w3_lo, w3_hi, xlo, xhi)));
                if (b == 0) {
                    size_t base = size_t(m) * 4 * D + d;
                    float s = xn[base + 0 * D] / (1.0f + expf(-a0))
                            + xn[base + 1 * D] / (1.0f + expf(-a1))
                            + xn[base + 2 * D] / (1.0f + expf(-a2))
                            + xn[base + 3 * D] / (1.0f + expf(-a3));
                    mixed[size_t(m) * D + d] = s * 0.25f;
                }
            }
        } else {
            int qoff = b << 4;
            uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
            uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
            uint4 q2 = *reinterpret_cast<const uint4*>(r2 + qoff);
            uint4 q3 = *reinterpret_cast<const uint4*>(r3 + qoff);
            float d0, m0, d1, m1, d2, m2, d3, m3;
            if (type_up == GGML_HALO_Q4_1 || type_up == GGML_HALO_Q4_1_64) {
                int sb = (type_up == GGML_HALO_Q4_1_64) ? (b >> 1) : b;
                float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + 128)[sb]);
                float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + 128)[sb]);
                float2 s2 = __half22float2(reinterpret_cast<const __half2*>(r2 + 128)[sb]);
                float2 s3 = __half22float2(reinterpret_cast<const __half2*>(r3 + 128)[sb]);
                d0 = s0.x; m0 = s0.y; d1 = s1.x; m1 = s1.y;
                d2 = s2.x; m2 = s2.y; d3 = s3.x; m3 = s3.y;
            } else {
                int sb = (type_up == GGML_HALO_Q4_0_64) ? (b >> 1) : b;
                d0 = __half2float(reinterpret_cast<const __half*>(r0 + 128)[sb]); m0 = -8.0f * d0;
                d1 = __half2float(reinterpret_cast<const __half*>(r1 + 128)[sb]); m1 = -8.0f * d1;
                d2 = __half2float(reinterpret_cast<const __half*>(r2 + 128)[sb]); m2 = -8.0f * d2;
                d3 = __half2float(reinterpret_cast<const __half*>(r3 + 128)[sb]); m3 = -8.0f * d3;
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = s_lo_q8[m][b];
                int4 xlo, xhi;
                memcpy(&xlo, xb.qs, 16); memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d, xs = xb.s;
                float a0 = warp_sum8_s16(d0 * dx * float(dot32_q4_u4(q0, xlo, xhi)) + m0 * xs);
                float a1 = warp_sum8_s16(d1 * dx * float(dot32_q4_u4(q1, xlo, xhi)) + m1 * xs);
                float a2 = warp_sum8_s16(d2 * dx * float(dot32_q4_u4(q2, xlo, xhi)) + m2 * xs);
                float a3 = warp_sum8_s16(d3 * dx * float(dot32_q4_u4(q3, xlo, xhi)) + m3 * xs);
                if (b == 0) {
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

// 2-row K-split Native SIMD16 HALO_Q4 GEMV (Grid: (N+1)/2, Block: 64 = 4 SIMD16 subgroups!)
// Covers wk/wv (N=512, K=2048 -> 20 launches/step): 128-bit uint4 loads, 1 iter/K=2048, shares Xq across 2 rows!
template<int MT, int QMODE>
inline void k_gemv_halo_q4_2row_ksplit_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W, size_t row_bytes,
    const block_q8_1_act* Xq,
    float* Y, int K, int N, int T, float scale) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int row0 = blockIdx.x << 1;
        if (row0 >= N) return;
        bool has1 = (row0 + 1 < N);
        int wave = threadIdx.x >> 4; // 0..3
        int lane = threadIdx.x & 15; // 0..15
        int nb = K >> 5;
        size_t sc_off = size_t(nb) * 16;

        const uint8_t* r0 = W + size_t(row0) * row_bytes;
        const uint8_t* r1 = has1 ? (W + size_t(row0 + 1) * row_bytes) : r0;

        float a0[MT], a1[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

        for (int b = (wave << 4) + lane; b < nb; b += 64) {
            int qoff = b << 4;
            uint4 q0 = *reinterpret_cast<const uint4*>(r0 + qoff);
            uint4 q1 = *reinterpret_cast<const uint4*>(r1 + qoff);
            float d0, m0, d1, m1;
            if constexpr (QMODE == 2 || QMODE == 1) {
                int sb = (QMODE == 2) ? (b >> 1) : b;
                float2 s0 = __half22float2(reinterpret_cast<const __half2*>(r0 + sc_off)[sb]);
                float2 s1 = __half22float2(reinterpret_cast<const __half2*>(r1 + sc_off)[sb]);
                d0 = s0.x; m0 = s0.y; d1 = s1.x; m1 = s1.y;
            } else {
                int sb = (QMODE == 3) ? (b >> 1) : b;
                d0 = __half2float(reinterpret_cast<const __half*>(r0 + sc_off)[sb]); m0 = -8.0f * d0;
                d1 = __half2float(reinterpret_cast<const __half*>(r1 + sc_off)[sb]); m1 = -8.0f * d1;
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
                int4 xlo, xhi;
                memcpy(&xlo, xb.qs, 16);
                memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d, xs = xb.s;
                a0[m] += d0 * dx * float(dot32_q4_u4(q0, xlo, xhi)) + m0 * xs;
                a1[m] += d1 * dx * float(dot32_q4_u4(q1, xlo, xhi)) + m1 * xs;
            }
        }

        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][4][MT]>(_it.get_group());
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v0 = warp_sum16(a0[m]);
            float v1 = warp_sum16(a1[m]);
            if (lane == 0) { smem[0][wave][m] = v0; smem[1][wave][m] = v1; }
        }
        __syncthreads();
        if (threadIdx.x < T) {
            int m = threadIdx.x;
            float t0 = (smem[0][0][m] + smem[0][1][m]) + (smem[0][2][m] + smem[0][3][m]);
            Y[size_t(m) * N + row0] = t0 * scale;
            if (has1) {
                float t1 = (smem[1][0][m] + smem[1][1][m]) + (smem[1][2][m] + smem[1][3][m]);
                Y[size_t(m) * N + row0 + 1] = t1 * scale;
            }
        }
    });
}

// 2-row K-split Native SIMD16 F16 GEMV (Grid: (N+1)/2, Block: 64 = 4 SIMD16 subgroups!)
// Covers MoE router ffn_gate_inp (N=256, K=2048 -> 40 launches/step) + F16 ssm_beta_alpha!
template<int MT>
inline void k_gemv_f16_2row_ksplit_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W, size_t row_bytes,
    const float* X,
    float* Y, int K, int N, int T, float scale) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int row0 = blockIdx.x << 1;
        if (row0 >= N) return;
        bool has1 = (row0 + 1 < N);
        int wave = threadIdx.x >> 4; // 0..3
        int lane = threadIdx.x & 15; // 0..15
        int tid  = threadIdx.x;      // 0..63
        int n8   = K >> 3;

        const uint4* w0 = reinterpret_cast<const uint4*>(W + size_t(row0) * row_bytes);
        const uint4* w1 = has1 ? reinterpret_cast<const uint4*>(W + size_t(row0 + 1) * row_bytes) : w0;

        float a0[MT], a1[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

        for (int i8 = tid; i8 < n8; i8 += 64) {
            uint4 u0 = w0[i8];
            uint4 u1 = w1[i8];
            __half2 h0[4], h1[4];
            memcpy(h0, &u0, 16);
            memcpy(h1, &u1, 16);
            float2 f00 = __half22float2(h0[0]), f01 = __half22float2(h0[1]), f02 = __half22float2(h0[2]), f03 = __half22float2(h0[3]);
            float2 f10 = __half22float2(h1[0]), f11 = __half22float2(h1[1]), f12 = __half22float2(h1[2]), f13 = __half22float2(h1[3]);
            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const float4* x4 = reinterpret_cast<const float4*>(X + size_t(m) * K + (i8 << 3));
                float4 xa = x4[0], xb = x4[1];
                a0[m] += f00.x * xa.x + f00.y * xa.y + f01.x * xa.z + f01.y * xa.w
                       + f02.x * xb.x + f02.y * xb.y + f03.x * xb.z + f03.y * xb.w;
                a1[m] += f10.x * xa.x + f10.y * xa.y + f11.x * xa.z + f11.y * xa.w
                       + f12.x * xb.x + f12.y * xb.y + f13.x * xb.z + f13.y * xb.w;
            }
        }

        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][4][MT]>(_it.get_group());
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v0 = warp_sum16(a0[m]);
            float v1 = warp_sum16(a1[m]);
            if (lane == 0) { smem[0][wave][m] = v0; smem[1][wave][m] = v1; }
        }
        __syncthreads();
        if (threadIdx.x < T) {
            int m = threadIdx.x;
            float t0 = (smem[0][0][m] + smem[0][1][m]) + (smem[0][2][m] + smem[0][3][m]);
            Y[size_t(m) * N + row0] = t0 * scale;
            if (has1) {
                float t1 = (smem[1][0][m] + smem[1][1][m]) + (smem[1][2][m] + smem[1][3][m]);
                Y[size_t(m) * N + row0 + 1] = t1 * scale;
            }
        }
    });
}

// 2-row K-split Native SIMD16 Q8_0 GEMV (Grid: (N+1)/2, Block: 64 = 4 SIMD16 subgroups!)
// Covers ssm_beta_alpha (N=64, K=2048 -> 30 launches/step) in native SIMD16!
template<int MT>
inline void k_gemv_q8_0_2row_ksplit_s16(sycl::queue& _q, dim3 _grid, dim3 _block,
    const uint8_t* W, size_t row_bytes,
    const block_q8_1_act* Xq,
    float* Y, int K, int N, int T, float scale) {
    sycl_launch_sg16(_q, _grid, _block, [=](sycl::nd_item<3> _it) {
        HALO_SYCL_ITEM_PROLOGUE(_it);

        int row0 = blockIdx.x << 1;
        if (row0 >= N) return;
        bool has1 = (row0 + 1 < N);
        int wave = threadIdx.x >> 4; // 0..3
        int lane = threadIdx.x & 15; // 0..15
        int nb = K >> 5;

        const block_q8_0* r0 = reinterpret_cast<const block_q8_0*>(W + size_t(row0) * row_bytes);
        const block_q8_0* r1 = has1 ? reinterpret_cast<const block_q8_0*>(W + size_t(row0 + 1) * row_bytes) : r0;

        float a0[MT], a1[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

        for (int b = (wave << 4) + lane; b < nb; b += 64) {
            int4 w0_lo, w0_hi, w1_lo, w1_hi;
            memcpy(&w0_lo, r0[b].qs,      16);
            memcpy(&w0_hi, r0[b].qs + 16, 16);
            float dw0 = d_fp16_to_f32(r0[b].d);
            memcpy(&w1_lo, r1[b].qs,      16);
            memcpy(&w1_hi, r1[b].qs + 16, 16);
            float dw1 = d_fp16_to_f32(r1[b].d);

            #pragma unroll
            for (int m = 0; m < MT; ++m) if (m < T) {
                const block_q8_1_act& xb = Xq[size_t(m) * nb + b];
                int4 xlo, xhi;
                memcpy(&xlo, xb.qs, 16);
                memcpy(&xhi, xb.qs + 16, 16);
                float dx = xb.d;
                a0[m] += dw0 * dx * float(dot32_q8_i4(w0_lo, w0_hi, xlo, xhi));
                a1[m] += dw1 * dx * float(dot32_q8_i4(w1_lo, w1_hi, xlo, xhi));
            }
        }

        auto& smem = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][4][MT]>(_it.get_group());
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v0 = warp_sum16(a0[m]);
            float v1 = warp_sum16(a1[m]);
            if (lane == 0) { smem[0][wave][m] = v0; smem[1][wave][m] = v1; }
        }
        __syncthreads();
        if (threadIdx.x < T) {
            int m = threadIdx.x;
            float t0 = (smem[0][0][m] + smem[0][1][m]) + (smem[0][2][m] + smem[0][3][m]);
            Y[size_t(m) * N + row0] = t0 * scale;
            if (has1) {
                float t1 = (smem[1][0][m] + smem[1][1][m]) + (smem[1][2][m] + smem[1][3][m]);
                Y[size_t(m) * N + row0 + 1] = t1 * scale;
            }
        }
    });
}

} // namespace halo
