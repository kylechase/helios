#pragma once
#include "sycl_runtime.hpp"
#include "gguf.hpp"

namespace halo {

namespace sycl_m = sycl::ext::oneapi::experimental::matrix;

template <typename T>
inline auto xmx_local_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::local_space, sycl::access::decorated::no>(p);
}
template <typename T>
inline auto xmx_global_ptr(T* p) {
    return sycl::address_space_cast<sycl::access::address_space::global_space, sycl::access::decorated::no>(p);
}

template <typename JM, typename Fn>
inline void xmx_apply_coord(sycl::sub_group sg, JM& jm, Fn&& fn) {
    auto wi = sycl::ext::oneapi::detail::get_wi_data(sg, jm);
    #pragma unroll
    for (int i = 0; i < int(wi.length()); ++i) {
        float el = wi[i];
        auto [row, col] = wi[i].get_coord();
        fn(el, size_t(row), size_t(col));
        wi[i] = el;
    }
}

template <typename JM, typename Fn>
inline void xmx_apply_coord2(sycl::sub_group sg, JM& jm0, JM& jm1, Fn&& fn) {
    auto wi0 = sycl::ext::oneapi::detail::get_wi_data(sg, jm0);
    auto wi1 = sycl::ext::oneapi::detail::get_wi_data(sg, jm1);
    #pragma unroll
    for (int i = 0; i < int(wi0.length()); ++i) {
        float e0 = wi0[i];
        float e1 = wi1[i];
        auto [row, col] = wi0[i].get_coord();
        fn(e0, e1, size_t(row), size_t(col));
        wi0[i] = e0;
    }
}

// ============================================================================
// Helper: Dequantize 8 consecutive elements of a HALO_Q4 row into SLM FP16
// QMODE: 0 = HALO_Q4_0 (gs=32 sym), 1 = HALO_Q4_1 (gs=32 asym), 2 = HALO_Q4_1_64 (gs=64 asym)
// ============================================================================
template <int QMODE>
inline void xmx_dequant_halo_q4_8(
    const uint8_t* row_ptr, int K, int k_blk, int q_half, __half* dst8)
{
    const size_t sc_off = size_t(K >> 5) * 16;
    const int byte_off = (k_blk << 4) + ((q_half & 1) << 3);
    uint2 q8;
    std::memcpy(&q8, row_ptr + byte_off, 8);
    const uint32_t sh = (q_half >= 2) ? 4u : 0u;
    const uint32_t w0 = (q8.x >> sh) & 0x0F0F0F0Fu;
    const uint32_t w1 = (q8.y >> sh) & 0x0F0F0F0Fu;

    float d, m;
    if constexpr (QMODE == 2) {
        float2 dm = __half22float2(reinterpret_cast<const __half2*>(row_ptr + sc_off)[k_blk >> 1]);
        d = dm.x; m = dm.y;
    } else if constexpr (QMODE == 1) {
        float2 dm = __half22float2(reinterpret_cast<const __half2*>(row_ptr + sc_off)[k_blk]);
        d = dm.x; m = dm.y;
    } else {
        d = __half2float(reinterpret_cast<const __half*>(row_ptr + sc_off)[k_blk]);
        m = -8.0f * d;
    }

    dst8[0] = __float2half(float(w0 & 0xFFu)         * d + m);
    dst8[1] = __float2half(float((w0 >> 8)  & 0xFFu) * d + m);
    dst8[2] = __float2half(float((w0 >> 16) & 0xFFu) * d + m);
    dst8[3] = __float2half(float((w0 >> 24) & 0xFFu) * d + m);
    dst8[4] = __float2half(float(w1 & 0xFFu)         * d + m);
    dst8[5] = __float2half(float((w1 >> 8)  & 0xFFu) * d + m);
    dst8[6] = __float2half(float((w1 >> 16) & 0xFFu) * d + m);
    dst8[7] = __float2half(float((w1 >> 24) & 0xFFu) * d + m);
}

// ============================================================================
// 1. Zero-Sync GPU MoE Bucketing + Grouped Fused HALO_Q4 Xe3 XMX MoE Prefill
//    - 128-pair tasks (2x arithmetic intensity over 64-pair tasks!)
//    - Bank-conflict-free SLM stride (40 halfs = 80B)
//    - Zero-SLM-epilogue via joint_matrix_apply (SLM = 16 KB -> high occupancy!)
// ============================================================================
inline void k_moe_hist_64_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const int32_t* top_idx, int32_t* exp_counts, int total_pairs)
{
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> it) {
        const int tid = int(it.get_local_id(2));
        const int e = int(it.get_group(2)) * 4 + (tid >> 6);
        const int lane64 = tid & 63;
        auto& s_c = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[4][64]>(it.get_group());
        int c = 0;
        for (int i = lane64; i < total_pairs; i += 64) {
            if (top_idx[i] == e) c++;
        }
        s_c[tid >> 6][lane64] = c;
        sycl::group_barrier(it.get_group());
        if (lane64 == 0) {
            int sum = 0;
            for (int k = 0; k < 64; ++k) sum += s_c[tid >> 6][k];
            exp_counts[e] = sum;
        }
    });
}

inline void k_moe_prefix_and_tasks_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const int32_t* exp_counts, int32_t* exp_cursors,
    MoETask* tasks, int32_t* n_tasks_out)
{
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> it) {
        if (it.get_local_id(2) != 0) return;
        int off = 0;
        int nt = 0;
        for (int e = 0; e < 256; ++e) {
            int c = exp_counts[e];
            exp_cursors[e] = off;
            for (int p = 0; p < c; p += 128) {
                int cnt = (c - p < 128) ? (c - p) : 128;
                tasks[nt++] = MoETask{e, off + p, cnt, 0};
            }
            off += c;
        }
        *n_tasks_out = nt;
    });
}

inline void k_moe_scatter_pairs_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const int32_t* top_idx, int32_t* exp_cursors,
    int32_t* pad_to_pair, int32_t* pair_to_pad, int total_pairs)
{
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> it) {
        int i = int(it.get_group(2)) * int(it.get_local_range(2)) + int(it.get_local_id(2));
        if (i >= total_pairs) return;
        int e = top_idx[i];
        sycl::atomic_ref<int32_t, sycl::memory_order::relaxed, sycl::memory_scope::device,
                         sycl::access::address_space::global_space> cur(exp_cursors[e]);
        int pos = cur.fetch_add(1);
        pad_to_pair[pos] = i;
        pair_to_pad[i] = pos;
    });
}

// Fused MoE Gate + Up + SiLU*Up Xe3 XMX Kernel (HALO_Q4, K=2048, N=512, 128x64 tile)
// Grid: dim3(512 / 64, max_tasks), Block: 256 (16 subgroups of 16 -> 4 M-warps x 4 N-warps, 32x16/sg!)
template <int QMODE>
inline void k_moe_gu_pair_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_gate_exps, const uint8_t* W_up_exps,
    size_t rb_gu, size_t exp_stride_gu,
    const __half* X_fp16,
    const int32_t* pad_to_pair,
    const MoETask* tasks, const int32_t* n_tasks_ptr,
    __half* inter_pad_fp16)
{
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        const int task_id = int(it.get_group(1));
        if (task_id >= *n_tasks_ptr) return;
        const MoETask tk = tasks[task_id];
        const int cnt   = tk.count; // 1..128
        const int start = tk.start;
        const int e     = tk.exp_id;

        auto sg = it.get_sub_group();
        const int tid   = int(it.get_local_id(2));
        const int sg_id = int(sg.get_group_linear_id());
        const int sg_m  = sg_id >> 2; // 0..3 -> 32 rows each (128 total)
        const int sg_n  = sg_id & 3;  // 0..3 -> 16 cols each (64 total)
        const int n0    = int(it.get_group(2)) * 64;

        constexpr int LD_S = 40; // Bank-conflict-free stride (80 bytes, 16B-aligned)
        // Total SLM: sX(10KB) + sWg(5KB) + sWu(5KB) + sTok(0.5KB) = 20.5 KB!
        auto& sX   = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[128][LD_S]>(it.get_group());
        auto& sWg  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[64][LD_S]>(it.get_group());
        auto& sWu  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[64][LD_S]>(it.get_group());
        auto& sTok = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[128]>(it.get_group());

        if (tid < 128) {
            sTok[tid] = (tid < cnt) ? (pad_to_pair[start + tid] >> 3) : -1;
        }
        sycl::group_barrier(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> ag[4], au[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sycl_m::joint_matrix_fill(sg, ag[mi], 0.0f);
            sycl_m::joint_matrix_fill(sg, au[mi], 0.0f);
        }

        const int ld_row  = tid >> 2; // 0..63
        const int ld_half = tid & 3;  // 0..3
        const int tok_r0  = sTok[ld_row];
        const int tok_r1  = sTok[ld_row + 64];
        const __half* x_base0 = (tok_r0 >= 0) ? (X_fp16 + size_t(tok_r0) * 2048) : nullptr;
        const __half* x_base1 = (tok_r1 >= 0) ? (X_fp16 + size_t(tok_r1) * 2048) : nullptr;
        const uint8_t* wg_row = W_gate_exps + size_t(e) * exp_stride_gu + size_t(n0 + ld_row) * rb_gu;
        const uint8_t* wu_row = W_up_exps   + size_t(e) * exp_stride_gu + size_t(n0 + ld_row) * rb_gu;

        for (int kb = 0; kb < 64; ++kb) { // K = 2048 = 64 * 32
            const int k0 = kb << 5;
            __half* sx0 = &sX[ld_row][ld_half << 3];
            __half* sx1 = &sX[ld_row + 64][ld_half << 3];
            if (x_base0) *reinterpret_cast<uint4*>(sx0) = *reinterpret_cast<const uint4*>(x_base0 + k0 + (ld_half << 3));
            else         *reinterpret_cast<uint4*>(sx0) = uint4{0, 0, 0, 0};
            if (x_base1) *reinterpret_cast<uint4*>(sx1) = *reinterpret_cast<const uint4*>(x_base1 + k0 + (ld_half << 3));
            else         *reinterpret_cast<uint4*>(sx1) = uint4{0, 0, 0, 0};

            xmx_dequant_halo_q4_8<QMODE>(wg_row, 2048, kb, ld_half, &sWg[ld_row][ld_half << 3]);
            xmx_dequant_halo_q4_8<QMODE>(wu_row, 2048, kb, ld_half, &sWu[ld_row][ld_half << 3]);
            sycl::group_barrier(it.get_group());

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mBg, mBu;
                sycl_m::joint_matrix_load(sg, mBg, xmx_local_ptr(&sWg[sg_n * 16][kk]), LD_S);
                sycl_m::joint_matrix_load(sg, mBu, xmx_local_ptr(&sWu[sg_n * 16][kk]), LD_S);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mA;
                    sycl_m::joint_matrix_load(sg, mA, xmx_local_ptr(&sX[sg_m * 32 + mi * 8][kk]), LD_S);
                    sycl_m::joint_matrix_mad(sg, ag[mi], mA, mBg, ag[mi]);
                    sycl_m::joint_matrix_mad(sg, au[mi], mA, mBu, au[mi]);
                }
            }
            sycl::group_barrier(it.get_group());
        }

        // Zero-SLM register-only epilogue: SiLU(g)*u directly in joint_matrix registers -> store to global FP16!
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_base = sg_m * 32 + mi * 8;
            if (r_base >= cnt) break;
            xmx_apply_coord2(sg, ag[mi], au[mi], [&](float& g, float& u, size_t r, size_t c) {
                int rr = r_base + int(r);
                if (rr < cnt) {
                    inter_pad_fp16[size_t(start + rr) * 512 + n0 + sg_n * 16 + int(c)] =
                        __float2half((g / (1.0f + expf(-g))) * u);
                }
            });
        }
    });
}

// Fused MoE Down Xe3 XMX Kernel (HALO_Q4, K=512, N=2048, 128x64 tile, 15 KB SLM!)
// Grid: dim3(2048 / 64, max_tasks), Block: 256 (16 subgroups of 16 -> 32x16/sg!)
template <int QMODE>
inline void k_moe_dn_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_down_exps, size_t rb_dn, size_t exp_stride_dn,
    const __half* inter_pad_fp16,
    const MoETask* tasks, const int32_t* n_tasks_ptr,
    __half* down_pad_fp16)
{
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        const int task_id = int(it.get_group(1));
        if (task_id >= *n_tasks_ptr) return;
        const MoETask tk = tasks[task_id];
        const int cnt   = tk.count;
        const int start = tk.start;
        const int e     = tk.exp_id;

        auto sg = it.get_sub_group();
        const int tid   = int(it.get_local_id(2));
        const int sg_id = int(sg.get_group_linear_id());
        const int sg_m  = sg_id >> 2;
        const int sg_n  = sg_id & 3;
        const int n0    = int(it.get_group(2)) * 64;

        constexpr int LD_S = 40;
        // Total SLM: sX(10KB) + sW(5KB) = 15 KB!
        auto& sX = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[128][LD_S]>(it.get_group());
        auto& sW = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[64][LD_S]>(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> acc[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) sycl_m::joint_matrix_fill(sg, acc[mi], 0.0f);

        const int ld_row  = tid >> 2;
        const int ld_half = tid & 3;
        const __half* x_base0 = (ld_row < cnt)      ? (inter_pad_fp16 + size_t(start + ld_row) * 512)      : nullptr;
        const __half* x_base1 = (ld_row + 64 < cnt) ? (inter_pad_fp16 + size_t(start + ld_row + 64) * 512) : nullptr;
        const uint8_t* w_row_ptr = W_down_exps + size_t(e) * exp_stride_dn + size_t(n0 + ld_row) * rb_dn;

        for (int kb = 0; kb < 16; ++kb) { // K = 512 = 16 * 32
            const int k0 = kb << 5;
            __half* sx0 = &sX[ld_row][ld_half << 3];
            __half* sx1 = &sX[ld_row + 64][ld_half << 3];
            if (x_base0) *reinterpret_cast<uint4*>(sx0) = *reinterpret_cast<const uint4*>(x_base0 + k0 + (ld_half << 3));
            else         *reinterpret_cast<uint4*>(sx0) = uint4{0, 0, 0, 0};
            if (x_base1) *reinterpret_cast<uint4*>(sx1) = *reinterpret_cast<const uint4*>(x_base1 + k0 + (ld_half << 3));
            else         *reinterpret_cast<uint4*>(sx1) = uint4{0, 0, 0, 0};

            xmx_dequant_halo_q4_8<QMODE>(w_row_ptr, 512, kb, ld_half, &sW[ld_row][ld_half << 3]);
            sycl::group_barrier(it.get_group());

            #pragma unroll
            for (int kk = 0; kk < 32; kk += 16) {
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mB;
                sycl_m::joint_matrix_load(sg, mB, xmx_local_ptr(&sW[sg_n * 16][kk]), LD_S);
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mA;
                    sycl_m::joint_matrix_load(sg, mA, xmx_local_ptr(&sX[sg_m * 32 + mi * 8][kk]), LD_S);
                    sycl_m::joint_matrix_mad(sg, acc[mi], mA, mB, acc[mi]);
                }
            }
            sycl::group_barrier(it.get_group());
        }

        // Zero-SLM register-only store directly to global down_pad_fp16!
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_base = sg_m * 32 + mi * 8;
            if (r_base >= cnt) break;
            xmx_apply_coord(sg, acc[mi], [&](float& v, size_t r, size_t c) {
                int rr = r_base + int(r);
                if (rr < cnt) {
                    down_pad_fp16[size_t(start + rr) * 2048 + n0 + sg_n * 16 + int(c)] = __float2half(v);
                }
            });
        }
    });
}

// ============================================================================
// 2. 100%-Register-Resident Causal Xe3 XMX FlashAttention-2 (Dense QSA Prefill)
//    - Grid: dim3((T + 31) / 32, 16), Block: 128 (8 subgroups of 16 = 4 Q-groups x 2 D-halves!)
//    - Each subgroup holds ONLY 8 joint_matrix<8,16> accumulators (128 dims!) 100% in registers!
//    - ZERO sO SLM, ZERO sPV SLM, ZERO barriers inside the D-loop!
//    - Total SLM: sQ(16.5KB) + sK(16.5KB) + sV(16.5KB) + sS(4KB) + sP(2KB) = 55.5 KB!
// ============================================================================
inline void k_qsa_flash2_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const float* Q_in, const float* attn_gate,
    const __half* K_cache, const __half* V_cache,
    float* O_out, int pos0, int T)
{
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        const int tid   = int(it.get_local_id(2));       // 0..127
        const int sg_id = int(sg.get_group_linear_id()); // 0..7
        const int q_grp = sg_id >> 1;                    // 0..3 -> 8 Q rows each (32 total)
        const int d_hlf = sg_id & 1;                     // 0..1 -> D=0..127 or D=128..255!
        const int lane  = int(sg.get_local_linear_id()); // 0..15
        const int q0    = int(it.get_group(2)) * 32;
        const int h     = int(it.get_group(1));          // 0..15
        const int hkv   = h >> 3;                        // 0..1

        constexpr int LD_D = 264; // Bank-conflict-free stride (528B, 16B-aligned)
        auto& sQ = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[32][LD_D]>(it.get_group());
        auto& sK = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[32][LD_D]>(it.get_group());
        auto& sV = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[32][LD_D]>(it.get_group());
        auto& sS = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32][32]>(it.get_group());
        auto& sP = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[32][32]>(it.get_group());

        // Cooperative load Q[32, 256] FP32 -> sQ FP16
        for (int idx = tid; idx < 32 * 256; idx += 128) {
            int qr = idx >> 8;
            int d  = idx & 255;
            int qt = q0 + qr;
            sQ[qr][d] = (qt < T) ? __float2half(Q_in[(size_t(qt) * 16 + h) * 256 + d]) : __float2half(0.0f);
        }
        sycl::group_barrier(it.get_group());

        // 8 register-resident XMX accumulators for this subgroup's 128 output dims!
        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> accO[8];
        #pragma unroll
        for (int di = 0; di < 8; ++di) sycl_m::joint_matrix_fill(sg, accO[di], 0.0f);

        float m_row[8], l_row[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

        const int q_max_pos = pos0 + min(q0 + 31, T - 1);
        const int kv_limit  = q_max_pos + 1;
        const int qr0       = q_grp * 8;
        const int d_base    = d_hlf * 128;
        constexpr float ATTN_SCALE = 0.0625f;

        for (int kv0 = 0; kv0 < kv_limit; kv0 += 32) {
            // Cooperative load K[32, 256] & V[32, 256] FP16 (uint4 = 8 halfs/iter)
            for (int idx = tid; idx < 32 * 32; idx += 128) {
                int kr = idx >> 5;
                int d8 = (idx & 31) << 3;
                int kp = kv0 + kr;
                if (kp < kv_limit) {
                    size_t off = (size_t(kp) * 2 + hkv) * 256 + d8;
                    *reinterpret_cast<uint4*>(&sK[kr][d8]) = *reinterpret_cast<const uint4*>(K_cache + off);
                    *reinterpret_cast<uint4*>(&sV[kr][d8]) = *reinterpret_cast<const uint4*>(V_cache + off);
                } else {
                    *reinterpret_cast<uint4*>(&sK[kr][d8]) = uint4{0, 0, 0, 0};
                    *reinterpret_cast<uint4*>(&sV[kr][d8]) = uint4{0, 0, 0, 0};
                }
            }
            sycl::group_barrier(it.get_group());

            // 1. S[8, 32] = Q[8, 256] @ K[32, 256]^T (d_hlf==0 computes cols 0..15, d_hlf==1 computes cols 16..31!)
            sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> sc;
            sycl_m::joint_matrix_fill(sg, sc, 0.0f);
            const int kv_col = d_hlf * 16;
            for (int dk = 0; dk < 256; dk += 16) {
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mQ;
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mK;
                sycl_m::joint_matrix_load(sg, mQ, xmx_local_ptr(&sQ[qr0][dk]),    LD_D);
                sycl_m::joint_matrix_load(sg, mK, xmx_local_ptr(&sK[kv_col][dk]), LD_D);
                sycl_m::joint_matrix_mad(sg, sc, mQ, mK, sc);
            }
            sycl_m::joint_matrix_store(sg, sc, xmx_local_ptr(&sS[qr0][kv_col]), 32, sycl_m::layout::row_major);
            sycl::group_barrier(it.get_group());

            // 2. Online causal softmax over 32 KV columns (both d_hlf=0 and d_hlf=1 compute identical m/l/alpha!)
            float alpha_row[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                int qt = q0 + qr0 + r;
                int q_pos = pos0 + qt;
                int k0 = kv0 + lane;
                int k1 = kv0 + lane + 16;
                float v0 = (qt < T && k0 <= q_pos) ? (sS[qr0 + r][lane]      * ATTN_SCALE) : -1e30f;
                float v1 = (qt < T && k1 <= q_pos) ? (sS[qr0 + r][lane + 16] * ATTN_SCALE) : -1e30f;
                float rmax = sycl::reduce_over_group(sg, fmaxf(v0, v1), sycl::maximum<float>());
                float m_old = m_row[r];
                float m_new = fmaxf(m_old, rmax);
                float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
                float p0 = (qt < T && k0 <= q_pos) ? expf(v0 - m_new) : 0.0f;
                float p1 = (qt < T && k1 <= q_pos) ? expf(v1 - m_new) : 0.0f;
                float psum = sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>());
                m_row[r] = m_new;
                l_row[r] = l_row[r] * alpha + psum;
                alpha_row[r] = alpha;
                if (d_hlf == 0) {
                    sP[qr0 + r][lane]      = __float2half(p0);
                    sP[qr0 + r][lane + 16] = __float2half(p1);
                }
            }
            sycl::group_barrier(it.get_group());

            // 3. Register-resident O[8, 128] = alpha * O + P[8, 32] @ V[32, 128] (ZERO barriers inside D-loop!)
            sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mP0, mP1;
            sycl_m::joint_matrix_load(sg, mP0, xmx_local_ptr(&sP[qr0][0]),  32);
            sycl_m::joint_matrix_load(sg, mP1, xmx_local_ptr(&sP[qr0][16]), 32);
            #pragma unroll
            for (int di = 0; di < 8; ++di) {
                xmx_apply_coord(sg, accO[di], [&](float& x, size_t r, size_t /*c*/) {
                    x *= alpha_row[r];
                });
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::row_major> mV0, mV1;
                sycl_m::joint_matrix_load(sg, mV0, xmx_local_ptr(&sV[0][d_base + di * 16]),  LD_D);
                sycl_m::joint_matrix_load(sg, mV1, xmx_local_ptr(&sV[16][d_base + di * 16]), LD_D);
                sycl_m::joint_matrix_mad(sg, accO[di], mP0, mV0, accO[di]);
                sycl_m::joint_matrix_mad(sg, accO[di], mP1, mV1, accO[di]);
            }
            sycl::group_barrier(it.get_group());
        }

        // Epilogue: normalize by 1/l_row and apply sigmoid(attn_gate) directly from registers -> O_out!
        float inv_l[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) inv_l[r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        #pragma unroll
        for (int di = 0; di < 8; ++di) {
            xmx_apply_coord(sg, accO[di], [&](float& v, size_t r, size_t c) {
                int qt = q0 + qr0 + int(r);
                if (qt < T) {
                    size_t off = (size_t(qt) * 16 + h) * 256 + d_base + di * 16 + int(c);
                    float gv = attn_gate[off];
                    O_out[off] = v * inv_l[r] * (1.0f / (1.0f + expf(-gv)));
                }
            });
        }
    });
}

// ============================================================================
// 3. 100%-Register-Resident Sparse GQA-8 Xe3 XMX FlashAttention-2
//    - Grid: dim3(2, T), Block: 64 (4 subgroups of 16 split 512 pools -> 128 pools/sg!)
//    - Each subgroup holds accO[16] 100% in registers during the entire pool loop!
//    - Only writes partial O to sO ONCE at the very end for the 4-way merge!
// ============================================================================
inline void k_qsa_sparse_flash2_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const float* Q_in, const float* attn_gate,
    const __half* K_cache, const __half* V_cache,
    const int32_t* top_pools,
    float* O_out, int pos0, int T)
{
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        const int tid   = int(it.get_local_id(2));       // 0..63
        const int sg_id = int(sg.get_group_linear_id()); // 0..3
        const int lane  = int(sg.get_local_linear_id()); // 0..15
        const int hkv   = int(it.get_group(2));          // 0..1
        const int qt    = int(it.get_group(1));          // 0..T-1
        const int h0    = hkv * 8;
        const int q_pos = pos0 + qt;
        const int32_t* pools = top_pools + size_t(qt) * 512;

        constexpr int LD_D = 264;
        auto& sQ  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[8][LD_D]>(it.get_group());
        auto& sK  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[4][16][LD_D]>(it.get_group());
        auto& sV  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[4][16][LD_D]>(it.get_group());
        auto& sS  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][8][16]>(it.get_group());
        auto& sP  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[4][8][16]>(it.get_group());
        auto& sM  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][8]>(it.get_group());
        auto& sL  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][8]>(it.get_group());
        auto& sO  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][8][256]>(it.get_group());

        for (int idx = tid; idx < 8 * 256; idx += 64) {
            sQ[idx >> 8][idx & 255] = __float2half(Q_in[(size_t(qt) * 16 + h0 + (idx >> 8)) * 256 + (idx & 255)]);
        }
        sycl::group_barrier(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> accO[16];
        #pragma unroll
        for (int di = 0; di < 16; ++di) sycl_m::joint_matrix_fill(sg, accO[di], 0.0f);

        float m_row[8], l_row[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

        constexpr float ATTN_SCALE = 0.0625f;
        const int p_beg = sg_id * 128;
        const int n_full_dense = (q_pos + 1) / 4;
        const int tail_beg = n_full_dense * 4;
        const int tail_cnt = (q_pos + 1) - tail_beg;
        const int n_steps  = 32 + ((sg_id == 0 && tail_cnt > 0) ? 1 : 0);

        for (int st = 0; st < n_steps; ++st) {
            bool ok_lane = false;
            if (st < 32) {
                int pi = p_beg + st * 4;
                int kv_pos[4];
                bool any_valid = false;
                #pragma unroll
                for (int pp = 0; pp < 4; ++pp) {
                    int pid = (q_pos >= 2048) ? pools[pi + pp] : ((pi + pp < n_full_dense) ? (pi + pp) : -1);
                    kv_pos[pp] = pid;
                    if (pid >= 0) any_valid = true;
                }
                if (!any_valid) continue;
                #pragma unroll
                for (int pp = 0; pp < 4; ++pp) {
                    int pid = kv_pos[pp];
                    #pragma unroll
                    for (int sub = 0; sub < 4; ++sub) {
                        int kr = pp * 4 + sub;
                        int kp = (pid >= 0) ? (pid * 4 + sub) : -1;
                        if (kp >= 0 && kp <= q_pos) {
                            size_t base_off = (size_t(kp) * 2 + hkv) * 256;
                            *reinterpret_cast<uint4*>(&sK[sg_id][kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sK[sg_id][kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 8);
                            *reinterpret_cast<uint4*>(&sV[sg_id][kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sV[sg_id][kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 8);
                        } else {
                            *reinterpret_cast<uint4*>(&sK[sg_id][kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                            *reinterpret_cast<uint4*>(&sK[sg_id][kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                            *reinterpret_cast<uint4*>(&sV[sg_id][kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                            *reinterpret_cast<uint4*>(&sV[sg_id][kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                        }
                    }
                }
                int pid_lane = kv_pos[lane >> 2];
                int kp_lane  = (pid_lane >= 0) ? (pid_lane * 4 + (lane & 3)) : -1;
                ok_lane = (kp_lane >= 0 && kp_lane <= q_pos);
            } else {
                for (int kr = 0; kr < 16; ++kr) {
                    if (kr < tail_cnt) {
                        size_t base_off = (size_t(tail_beg + kr) * 2 + hkv) * 256;
                        *reinterpret_cast<uint4*>(&sK[0][kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 0);
                        *reinterpret_cast<uint4*>(&sK[0][kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 8);
                        *reinterpret_cast<uint4*>(&sV[0][kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 0);
                        *reinterpret_cast<uint4*>(&sV[0][kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 8);
                    } else {
                        *reinterpret_cast<uint4*>(&sK[0][kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sK[0][kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sV[0][kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sV[0][kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                    }
                }
                ok_lane = (lane < tail_cnt);
            }

            sycl::group_barrier(sg);
            sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> sc;
            sycl_m::joint_matrix_fill(sg, sc, 0.0f);
            for (int dk = 0; dk < 256; dk += 16) {
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mQ;
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mK;
                sycl_m::joint_matrix_load(sg, mQ, xmx_local_ptr(&sQ[0][dk]),        LD_D);
                sycl_m::joint_matrix_load(sg, mK, xmx_local_ptr(&sK[sg_id][0][dk]), LD_D);
                sycl_m::joint_matrix_mad(sg, sc, mQ, mK, sc);
            }
            sycl_m::joint_matrix_store(sg, sc, xmx_local_ptr(&sS[sg_id][0][0]), 16, sycl_m::layout::row_major);
            sycl::group_barrier(sg);

            float alpha_row[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float v = ok_lane ? (sS[sg_id][r][lane] * ATTN_SCALE) : -1e30f;
                float rmax = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                float m_old = m_row[r];
                float m_new = fmaxf(m_old, rmax);
                float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
                float p = ok_lane ? expf(v - m_new) : 0.0f;
                float psum = sycl::reduce_over_group(sg, p, sycl::plus<float>());
                m_row[r] = m_new;
                l_row[r] = l_row[r] * alpha + psum;
                alpha_row[r] = alpha;
                sP[sg_id][r][lane] = __float2half(p);
            }
            sycl::group_barrier(sg);

            sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mP;
            sycl_m::joint_matrix_load(sg, mP, xmx_local_ptr(&sP[sg_id][0][0]), 16);
            #pragma unroll
            for (int di = 0; di < 16; ++di) {
                xmx_apply_coord(sg, accO[di], [&](float& x, size_t r, size_t /*c*/) {
                    x *= alpha_row[r];
                });
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::row_major> mV;
                sycl_m::joint_matrix_load(sg, mV, xmx_local_ptr(&sV[sg_id][0][di * 16]), LD_D);
                sycl_m::joint_matrix_mad(sg, accO[di], mP, mV, accO[di]);
            }
        }

        // Single final store of accO[16] to sO for 4-way subgroup merge
        #pragma unroll
        for (int di = 0; di < 16; ++di) {
            sycl_m::joint_matrix_store(sg, accO[di], xmx_local_ptr(&sO[sg_id][0][di * 16]), 256, sycl_m::layout::row_major);
        }
        if (lane == 0) {
            #pragma unroll
            for (int r = 0; r < 8; ++r) { sM[sg_id][r] = m_row[r]; sL[sg_id][r] = l_row[r]; }
        }
        sycl::group_barrier(it.get_group());

        for (int idx = tid; idx < 8 * 256; idx += 64) {
            int r = idx >> 8;
            int d = idx & 255;
            float mg = fmaxf(fmaxf(sM[0][r], sM[1][r]), fmaxf(sM[2][r], sM[3][r]));
            float w0 = (sM[0][r] > -1e29f) ? expf(sM[0][r] - mg) : 0.0f;
            float w1 = (sM[1][r] > -1e29f) ? expf(sM[1][r] - mg) : 0.0f;
            float w2 = (sM[2][r] > -1e29f) ? expf(sM[2][r] - mg) : 0.0f;
            float w3 = (sM[3][r] > -1e29f) ? expf(sM[3][r] - mg) : 0.0f;
            float l_tot = w0 * sL[0][r] + w1 * sL[1][r] + w2 * sL[2][r] + w3 * sL[3][r];
            float o_tot = w0 * sO[0][r][d] + w1 * sO[1][r][d] + w2 * sO[2][r][d] + w3 * sO[3][r][d];
            float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
            size_t out_off = (size_t(qt) * 16 + h0 + r) * 256 + d;
            float gv = attn_gate[out_off];
            O_out[out_off] = o_tot * inv_l * (1.0f / (1.0f + expf(-gv)));
        }
    });
}

} // namespace halo
