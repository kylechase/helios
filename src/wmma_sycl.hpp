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

template <typename JMF, typename JMI, typename Fn>
inline void xmx_accum_i32_to_f32(sycl::sub_group sg, JMF& jf, const JMI& ji, Fn&& fn) {
    auto wif = sycl::ext::oneapi::detail::get_wi_data(sg, jf);
    auto wii = sycl::ext::oneapi::detail::get_wi_data(sg, const_cast<JMI&>(ji));
    #pragma unroll
    for (int i = 0; i < int(wif.length()); ++i) {
        float ef = wif[i];
        int32_t ei = wii[i];
        auto [row, col] = wif[i].get_coord();
        fn(ef, ei, size_t(row), size_t(col));
        wif[i] = ef;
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
        int sb = (QMODE == 3) ? (k_blk >> 1) : k_blk;
        d = __half2float(reinterpret_cast<const __half*>(row_ptr + sc_off)[sb]);
        m = -8.0f * d;
    }

    __half2 h01 = __floats2half2_rn(float(w0 & 0xFFu)         * d + m, float((w0 >> 8)  & 0xFFu) * d + m);
    __half2 h23 = __floats2half2_rn(float((w0 >> 16) & 0xFFu) * d + m, float((w0 >> 24) & 0xFFu) * d + m);
    __half2 h45 = __floats2half2_rn(float(w1 & 0xFFu)         * d + m, float((w1 >> 8)  & 0xFFu) * d + m);
    __half2 h67 = __floats2half2_rn(float((w1 >> 16) & 0xFFu) * d + m, float((w1 >> 24) & 0xFFu) * d + m);
    uint4 out;
    out.x = sycl::bit_cast<uint32_t>(h01);
    out.y = sycl::bit_cast<uint32_t>(h23);
    out.z = sycl::bit_cast<uint32_t>(h45);
    out.w = sycl::bit_cast<uint32_t>(h67);
    *reinterpret_cast<uint4*>(dst8) = out;
}

// Single-load K=64 dequantizer: reads each weight byte ONCE (unpacks both low & high nibbles!)
// Halves global weight loads, halves scale loads, and halves group_barriers across MoE & HC XMX!
template <int QMODE>
inline void xmx_dequant_halo_q4_16(
    const uint8_t* row_ptr, int K, int k64, int q_part, __half* dst_row)
{
    const size_t sc_off = size_t(K >> 5) * 16;
    const int k_blk = (k64 << 1) + (q_part >> 1);
    const int byte_off = (k_blk << 4) + ((q_part & 1) << 3);
    uint2 q8;
    std::memcpy(&q8, row_ptr + byte_off, 8);

    float d, m;
    if constexpr (QMODE == 2) {
        float2 dm = __half22float2(reinterpret_cast<const __half2*>(row_ptr + sc_off)[k64]);
        d = dm.x; m = dm.y;
    } else if constexpr (QMODE == 1) {
        float2 dm = __half22float2(reinterpret_cast<const __half2*>(row_ptr + sc_off)[k_blk]);
        d = dm.x; m = dm.y;
    } else {
        int sb = (QMODE == 3) ? k64 : k_blk;
        d = __half2float(reinterpret_cast<const __half*>(row_ptr + sc_off)[sb]);
        m = -8.0f * d;
    }

    const int dst_lo = ((q_part >> 1) << 5) + ((q_part & 1) << 3);
    {
        const uint32_t w0 = q8.x & 0x0F0F0F0Fu;
        const uint32_t w1 = q8.y & 0x0F0F0F0Fu;
        __half2 h01 = __floats2half2_rn(float(w0 & 0xFFu)         * d + m, float((w0 >> 8)  & 0xFFu) * d + m);
        __half2 h23 = __floats2half2_rn(float((w0 >> 16) & 0xFFu) * d + m, float((w0 >> 24) & 0xFFu) * d + m);
        __half2 h45 = __floats2half2_rn(float(w1 & 0xFFu)         * d + m, float((w1 >> 8)  & 0xFFu) * d + m);
        __half2 h67 = __floats2half2_rn(float((w1 >> 16) & 0xFFu) * d + m, float((w1 >> 24) & 0xFFu) * d + m);
        uint4 out{ sycl::bit_cast<uint32_t>(h01), sycl::bit_cast<uint32_t>(h23),
                   sycl::bit_cast<uint32_t>(h45), sycl::bit_cast<uint32_t>(h67) };
        *reinterpret_cast<uint4*>(dst_row + dst_lo) = out;
    }
    {
        const uint32_t w0 = (q8.x >> 4) & 0x0F0F0F0Fu;
        const uint32_t w1 = (q8.y >> 4) & 0x0F0F0F0Fu;
        __half2 h01 = __floats2half2_rn(float(w0 & 0xFFu)         * d + m, float((w0 >> 8)  & 0xFFu) * d + m);
        __half2 h23 = __floats2half2_rn(float((w0 >> 16) & 0xFFu) * d + m, float((w0 >> 24) & 0xFFu) * d + m);
        __half2 h45 = __floats2half2_rn(float(w1 & 0xFFu)         * d + m, float((w1 >> 8)  & 0xFFu) * d + m);
        __half2 h67 = __floats2half2_rn(float((w1 >> 16) & 0xFFu) * d + m, float((w1 >> 24) & 0xFFu) * d + m);
        uint4 out{ sycl::bit_cast<uint32_t>(h01), sycl::bit_cast<uint32_t>(h23),
                   sycl::bit_cast<uint32_t>(h45), sycl::bit_cast<uint32_t>(h67) };
        *reinterpret_cast<uint4*>(dst_row + dst_lo + 16) = out;
    }
}

// ============================================================================
// 1. Zero-Sync GPU MoE Bucketing + Grouped Fused HALO_Q4 Xe3 XMX MoE Prefill
//    - 128-pair tasks (2x arithmetic intensity over 64-pair tasks!)
//    - Bank-conflict-free SLM stride (40 halfs = 80B)
//    - Zero-SLM-epilogue via joint_matrix_apply (SLM = 16 KB -> high occupancy!)
// ============================================================================
inline void k_moe_hist_64_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const int32_t* top_idx, int32_t* exp_counts, int total_pairs, int n_experts = 256)
{
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> it) {
        const int tid = int(it.get_local_id(2));
        const int e = int(it.get_group(2)) * 4 + (tid >> 6);
        const int lane64 = tid & 63;
        auto& s_c = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[4][64]>(it.get_group());
        int c = 0;
        if (e < n_experts) {
            for (int i = lane64; i < total_pairs; i += 64) {
                if (top_idx[i] == e) c++;
            }
        }
        s_c[tid >> 6][lane64] = c;
        sycl::group_barrier(it.get_group());
        if (lane64 == 0 && e < n_experts) {
            int sum = 0;
            for (int k = 0; k < 64; ++k) sum += s_c[tid >> 6][k];
            exp_counts[e] = sum;
        }
    });
}

inline void k_moe_prefix_and_tasks_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const int32_t* exp_counts, int32_t* exp_cursors,
    MoETask* tasks, int32_t* n_tasks_out, int n_experts = 256)
{
    sycl_launch_sg32(q, grid, block, [=](sycl::nd_item<3> it) {
        if (it.get_local_id(2) != 0) return;
        int off = 0;
        int nt = 0;
        for (int e = 0; e < n_experts; ++e) {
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

// Fused MoE Gate + Up + SiLU*Up Xe3 XMX Kernel (HALO_Q4, K=2048, N=512, 128x64 tile + empty-row XMX skip!)
// Grid: dim3(512 / 64, max_tasks), Block: 256 (16 subgroups of 16 -> 4 M-warps x 4 N-warps, 32x16/sg!)
template <int QMODE>
inline void k_moe_gu_pair_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_gate_exps, const uint8_t* W_up_exps,
    size_t rb_gu, size_t exp_stride_gu,
    const __half* X_fp16,
    const int32_t* pad_to_pair,
    const MoETask* tasks, const int32_t* n_tasks_ptr,
    __half* inter_pad_fp16, int D = 2048, int FF = 512, int top_k = 8)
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
        const int m_base = sg_m * 32;
        const bool active_m = (m_base < cnt);

        constexpr int LD_S = 72; // Bank-conflict-free stride for K=64 (144 bytes, 16B-aligned)
        // Total SLM: sX(18.4KB) + sWg(9.2KB) + sWu(9.2KB) + sTok(0.5KB) = 37.3 KB (3 WGs/XeCore in 128 KB!)
        auto& sX   = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[128][LD_S]>(it.get_group());
        auto& sWg  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[64][LD_S]>(it.get_group());
        auto& sWu  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[64][LD_S]>(it.get_group());
        auto& sTok = *sycl::ext::oneapi::group_local_memory_for_overwrite<int32_t[128]>(it.get_group());

        if (tid < 128) {
            if (tid < cnt) {
                int pair = pad_to_pair[start + tid];
                sTok[tid] = (top_k == 8) ? (pair >> 3) : (pair / top_k);
            } else {
                sTok[tid] = -1;
            }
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
        const __half* x_base0 = (tok_r0 >= 0) ? (X_fp16 + size_t(tok_r0) * D) : nullptr;
        const __half* x_base1 = (tok_r1 >= 0) ? (X_fp16 + size_t(tok_r1) * D) : nullptr;
        const uint8_t* wg_row = W_gate_exps + size_t(e) * exp_stride_gu + size_t(n0 + ld_row) * rb_gu;
        const uint8_t* wu_row = W_up_exps   + size_t(e) * exp_stride_gu + size_t(n0 + ld_row) * rb_gu;
        const int nk64 = D >> 6;

        for (int k64 = 0; k64 < nk64; ++k64) {
            const int k0 = k64 << 6;
            const int xoff = ld_half << 4;
            __half* sx0 = &sX[ld_row][xoff];
            __half* sx1 = &sX[ld_row + 64][xoff];
            if (x_base0) {
                *reinterpret_cast<uint4*>(sx0 + 0) = *reinterpret_cast<const uint4*>(x_base0 + k0 + xoff + 0);
                *reinterpret_cast<uint4*>(sx0 + 8) = *reinterpret_cast<const uint4*>(x_base0 + k0 + xoff + 8);
            } else {
                *reinterpret_cast<uint4*>(sx0 + 0) = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(sx0 + 8) = uint4{0, 0, 0, 0};
            }
            if (x_base1) {
                *reinterpret_cast<uint4*>(sx1 + 0) = *reinterpret_cast<const uint4*>(x_base1 + k0 + xoff + 0);
                *reinterpret_cast<uint4*>(sx1 + 8) = *reinterpret_cast<const uint4*>(x_base1 + k0 + xoff + 8);
            } else {
                *reinterpret_cast<uint4*>(sx1 + 0) = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(sx1 + 8) = uint4{0, 0, 0, 0};
            }

            xmx_dequant_halo_q4_16<QMODE>(wg_row, D, k64, ld_half, sWg[ld_row]);
            xmx_dequant_halo_q4_16<QMODE>(wu_row, D, k64, ld_half, sWu[ld_row]);
            sycl::group_barrier(it.get_group());

            if (active_m) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mBg, mBu;
                    sycl_m::joint_matrix_load(sg, mBg, xmx_local_ptr(&sWg[sg_n * 16][kk]), LD_S);
                    sycl_m::joint_matrix_load(sg, mBu, xmx_local_ptr(&sWu[sg_n * 16][kk]), LD_S);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        if (m_base + mi * 8 >= cnt) break;
                        sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mA;
                        sycl_m::joint_matrix_load(sg, mA, xmx_local_ptr(&sX[m_base + mi * 8][kk]), LD_S);
                        sycl_m::joint_matrix_mad(sg, ag[mi], mA, mBg, ag[mi]);
                        sycl_m::joint_matrix_mad(sg, au[mi], mA, mBu, au[mi]);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        // Zero-SLM register-only epilogue: SiLU(g)*u directly in joint_matrix registers -> store to global FP16!
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_base = m_base + mi * 8;
            if (r_base >= cnt) break;
            xmx_apply_coord2(sg, ag[mi], au[mi], [&](float& g, float& u, size_t r, size_t c) {
                int rr = r_base + int(r);
                if (rr < cnt) {
                    inter_pad_fp16[size_t(start + rr) * FF + n0 + sg_n * 16 + int(c)] =
                        __float2half((g / (1.0f + expf(-g))) * u);
                }
            });
        }
    });
}

// Fused MoE Down Xe3 XMX Kernel (HALO_Q4, 128x128 4x2 tile + empty-row XMX skip!)
template <int QMODE>
inline void k_moe_dn_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_down_exps, size_t rb_dn, size_t exp_stride_dn,
    const __half* inter_pad_fp16,
    const MoETask* tasks, const int32_t* n_tasks_ptr,
    __half* down_pad_fp16, int D = 2048, int FF = 512)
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
        const int sg_m  = sg_id >> 2; // 0..3 -> 32 rows each (128 total)
        const int sg_n  = sg_id & 3;  // 0..3 -> 32 cols each (128 total)
        const int n0    = int(it.get_group(2)) * 128;
        const int m_base = sg_m * 32;
        const bool active_m = (m_base < cnt);

        constexpr int LD_S = 72; // Bank-conflict-free stride for K=64 (144 bytes, 16B-aligned)
        auto& sX = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[128][LD_S]>(it.get_group());
        auto& sW = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[128][LD_S]>(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> acc0[4], acc1[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sycl_m::joint_matrix_fill(sg, acc0[mi], 0.0f);
            sycl_m::joint_matrix_fill(sg, acc1[mi], 0.0f);
        }

        const int ld_row  = tid >> 2; // 0..63
        const int ld_half = tid & 3;  // 0..3
        const __half* x_base0 = (ld_row < cnt)      ? (inter_pad_fp16 + size_t(start + ld_row) * FF)      : nullptr;
        const __half* x_base1 = (ld_row + 64 < cnt) ? (inter_pad_fp16 + size_t(start + ld_row + 64) * FF) : nullptr;
        const uint8_t* w_row0 = W_down_exps + size_t(e) * exp_stride_dn + size_t(n0 + ld_row) * rb_dn;
        const uint8_t* w_row1 = W_down_exps + size_t(e) * exp_stride_dn + size_t(n0 + ld_row + 64) * rb_dn;
        const int nk64 = FF >> 6;

        for (int k64 = 0; k64 < nk64; ++k64) {
            const int k0 = k64 << 6;
            const int xoff = ld_half << 4;
            __half* sx0 = &sX[ld_row][xoff];
            __half* sx1 = &sX[ld_row + 64][xoff];
            if (x_base0) {
                *reinterpret_cast<uint4*>(sx0 + 0) = *reinterpret_cast<const uint4*>(x_base0 + k0 + xoff + 0);
                *reinterpret_cast<uint4*>(sx0 + 8) = *reinterpret_cast<const uint4*>(x_base0 + k0 + xoff + 8);
            } else {
                *reinterpret_cast<uint4*>(sx0 + 0) = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(sx0 + 8) = uint4{0, 0, 0, 0};
            }
            if (x_base1) {
                *reinterpret_cast<uint4*>(sx1 + 0) = *reinterpret_cast<const uint4*>(x_base1 + k0 + xoff + 0);
                *reinterpret_cast<uint4*>(sx1 + 8) = *reinterpret_cast<const uint4*>(x_base1 + k0 + xoff + 8);
            } else {
                *reinterpret_cast<uint4*>(sx1 + 0) = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(sx1 + 8) = uint4{0, 0, 0, 0};
            }

            xmx_dequant_halo_q4_16<QMODE>(w_row0, FF, k64, ld_half, sW[ld_row]);
            xmx_dequant_halo_q4_16<QMODE>(w_row1, FF, k64, ld_half, sW[ld_row + 64]);
            sycl::group_barrier(it.get_group());

            if (active_m) {
                #pragma unroll
                for (int kk = 0; kk < 64; kk += 16) {
                    sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mB0, mB1;
                    sycl_m::joint_matrix_load(sg, mB0, xmx_local_ptr(&sW[sg_n * 32 + 0][kk]),  LD_S);
                    sycl_m::joint_matrix_load(sg, mB1, xmx_local_ptr(&sW[sg_n * 32 + 16][kk]), LD_S);
                    #pragma unroll
                    for (int mi = 0; mi < 4; ++mi) {
                        if (m_base + mi * 8 >= cnt) break;
                        sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mA;
                        sycl_m::joint_matrix_load(sg, mA, xmx_local_ptr(&sX[m_base + mi * 8][kk]), LD_S);
                        sycl_m::joint_matrix_mad(sg, acc0[mi], mA, mB0, acc0[mi]);
                        sycl_m::joint_matrix_mad(sg, acc1[mi], mA, mB1, acc1[mi]);
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        // Zero-SLM register-only store directly to global down_pad_fp16!
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            const int r_base = m_base + mi * 8;
            if (r_base >= cnt) break;
            xmx_apply_coord(sg, acc0[mi], [&](float& v, size_t r, size_t c) {
                int rr = r_base + int(r);
                if (rr < cnt) {
                    down_pad_fp16[size_t(start + rr) * D + n0 + sg_n * 32 + int(c)] = __float2half(v);
                }
            });
            xmx_apply_coord(sg, acc1[mi], [&](float& v, size_t r, size_t c) {
                int rr = r_base + int(r);
                if (rr < cnt) {
                    down_pad_fp16[size_t(start + rr) * D + n0 + sg_n * 32 + 16 + int(c)] = __float2half(v);
                }
            });
        }
    });
}

// ============================================================================
// 1b. Pre-Quantize [n_rows, K] -> group-64 INT8 (d_i8, d_d64, d_s64) ONCE per layer
//     Eliminates 8x (GU) and 16x (DN) redundant on-the-fly quantization inside MoE XMX!
//     Grid: dim3(K / 512, n_rows), Block: 128 (8 SIMD16 subgroups = 8 K64-blocks/WG)
// ============================================================================
inline uint32_t xmx_u4_to_s8_x4(uint32_t nib) {
    return (nib + 0x78787878u) ^ 0x80808080u;
}

template <typename SrcT>
inline void k_quantize_rows_i8_64(
    sycl::queue& q, dim3 grid, dim3 block,
    const SrcT* src, int8_t* dst_i8, float* dst_d, float* dst_s,
    int K, int n_rows, bool write_sum = true)
{
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        const int sg_id = int(sg.get_group_linear_id()); // 0..7
        const int g64   = int(it.get_group(2)) * 8 + sg_id;
        const int row   = int(it.get_group(1));
        const int lane  = int(sg.get_local_linear_id()); // 0..15 -> 4 contiguous elements
        const int ng64  = K >> 6;
        if (row >= n_rows || g64 >= ng64) return;
        const size_t base = size_t(row) * K + size_t(g64 << 6) + size_t(lane << 2);
        float v0, v1, v2, v3;
        if constexpr (std::is_same_v<SrcT, float>) {
            float4 f4 = *reinterpret_cast<const float4*>(src + base);
            v0 = f4.x; v1 = f4.y; v2 = f4.z; v3 = f4.w;
        } else {
            uint2 h4 = *reinterpret_cast<const uint2*>(src + base);
            float2 p0 = __half22float2(sycl::bit_cast<__half2>(h4.x));
            float2 p1 = __half22float2(sycl::bit_cast<__half2>(h4.y));
            v0 = p0.x; v1 = p0.y; v2 = p1.x; v3 = p1.y;
        }
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
        float sum  = (v0 + v1) + (v2 + v3);
        amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 8));
        amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 4));
        amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 2));
        amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 1));
        if (write_sum) {
            sum += sycl::permute_group_by_xor(sg, sum, 8);
            sum += sycl::permute_group_by_xor(sg, sum, 4);
            sum += sycl::permute_group_by_xor(sg, sum, 2);
            sum += sycl::permute_group_by_xor(sg, sum, 1);
        }
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t b0 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v0 * inv_d))));
        uint32_t b1 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v1 * inv_d))));
        uint32_t b2 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v2 * inv_d))));
        uint32_t b3 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v3 * inv_d))));
        *reinterpret_cast<uint32_t*>(dst_i8 + base) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (lane == 0) {
            size_t sidx = size_t(row) * ng64 + g64;
            dst_d[sidx] = amax * (1.0f / 127.0f);
            if (write_sum) dst_s[sidx] = sum;
        }
    });
}

// ============================================================================
// 1c. W4A8 INT8 Xe3 XMX DPAS (8x16x32, K=64 per barrier!) MoE Gate+Up & Down
//     - Supports BOTH QMODE==3 (HALO_Q4_0_64, signed u4->s8 -> ZERO mw/sx!)
//       AND QMODE==2 (HALO_Q4_1_64, u4 in 0..15 with exact mw*sx correction!)
//     - Single-load weight unpack (each weight byte read ONCE!)
//     - Empty-row XMX skip (active_m + m_base + mi*8 >= cnt)
//     - Fused SwiGLU + group-64 INT8 epilogue in GU (ZERO inter_pad_fp16 write!)
//     - 128x128 Down tile + coalesced uint4 SLM epilogue (HALVES inter_i8 reads!)
// ============================================================================
template <int QMODE>
inline void k_moe_gu_pair_xmx_i8(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_gate_exps, const uint8_t* W_up_exps,
    size_t rb_gu, size_t exp_stride_gu,
    const int8_t* X_i8, const float* X_d64, const float* X_s64,
    const int32_t* pad_to_pair,
    const MoETask* tasks, const int32_t* n_tasks_ptr,
    int8_t* inter_i8, float* inter_d64, float* inter_s64,
    int D = 2048, int FF = 512, int top_k = 8)
{
    static_assert(QMODE == 2 || QMODE == 3);
    constexpr bool HAS_M = (QMODE == 2);
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        const int task_id = int(it.get_group(1));
        if (task_id >= *n_tasks_ptr) return;
        const MoETask tk = tasks[task_id];
        const int cnt   = tk.count; // 1..128
        const int start = tk.start;
        const int e     = tk.exp_id;

        auto sg = it.get_sub_group();
        const int tid   = int(it.get_local_id(2));       // 0..255
        const int sg_id = int(sg.get_group_linear_id()); // 0..15
        const int lane  = int(sg.get_local_linear_id()); // 0..15
        const int sg_m  = sg_id >> 2;                    // 0..3 -> 32 rows each
        const int sg_n  = sg_id & 3;                     // 0..3 -> 16 cols each
        const int g64_n = int(it.get_group(2));
        const int n0    = g64_n * 64;
        const int m_base = sg_m * 32;
        const bool active_m = (m_base < cnt);
        const int nk64_d  = D >> 6;
        const int nk64_ff = FF >> 6;

        constexpr int LD_I8 = 80; // 16B-aligned bank-conflict-free stride
        constexpr int EPI_STRIDE = 65;
        struct SmemUnion {
            union {
                struct {
                    int8_t sX[128][LD_I8];
                    int8_t sWg[64][LD_I8];
                    int8_t sWu[64][LD_I8];
                    float  sXd[128];
                    float  sXs[128];
                    float  sWgd[64];
                    float  sWgm[64];
                    float  sWud[64];
                    float  sWum[64];
                } st;
                float sOut[64][EPI_STRIDE]; // 16,640 B (< 22,528 B compute SLM!)
            };
            int32_t sTok[128];
        };
        auto& sh = *sycl::ext::oneapi::group_local_memory_for_overwrite<SmemUnion>(it.get_group());

        if (tid < 128) {
            if (tid < cnt) {
                int pair = pad_to_pair[start + tid];
                sh.sTok[tid] = (top_k == 8) ? (pair >> 3) : (pair / top_k);
            } else {
                sh.sTok[tid] = -1;
            }
        }
        sycl::group_barrier(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> ag[4], au[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sycl_m::joint_matrix_fill(sg, ag[mi], 0.0f);
            sycl_m::joint_matrix_fill(sg, au[mi], 0.0f);
        }

        // X loader: 2 threads per row (xr in 0..127, xh in 0..1 -> 32 int8 = 2x uint4)
        const int xr = tid >> 1;
        const int xh = tid & 1;
        const int tok_x = sh.sTok[xr];
        const int8_t* x_base  = (tok_x >= 0) ? (X_i8  + size_t(tok_x) * D)      : nullptr;
        const float*  xd_base = (tok_x >= 0) ? (X_d64 + size_t(tok_x) * nk64_d) : nullptr;
        const float*  xs_base = (tok_x >= 0 && HAS_M) ? (X_s64 + size_t(tok_x) * nk64_d) : nullptr;

        // Single-load weight unpacker: 4 threads per row -> 0,1 = W_gate (k32=0,1), 2,3 = W_up (k32=0,1)
        const int ld_row  = tid >> 2; // 0..63
        const int ld_q    = tid & 3;  // 0..3
        const int is_up   = ld_q >> 1;
        const int w_k32   = ld_q & 1;
        const uint8_t* w_row = (is_up ? W_up_exps : W_gate_exps) + size_t(e) * exp_stride_gu + size_t(n0 + ld_row) * rb_gu;
        int8_t* sw_dst_row   = is_up ? sh.st.sWu[ld_row] : sh.st.sWg[ld_row];
        float*  swd_dst      = is_up ? sh.st.sWud : sh.st.sWgd;
        float*  swm_dst      = is_up ? sh.st.sWum : sh.st.sWgm;
        const size_t sc_off = size_t(D >> 5) * 16;

        uint4 rx0{0, 0, 0, 0}, rx1{0, 0, 0, 0}, rw{0, 0, 0, 0};
        float rxd = 0.0f, rxs = 0.0f, rwd = 0.0f, rwm = 0.0f;

        auto fetch_k64 = [&](int k64) {
            if (x_base) {
                const int8_t* sx = x_base + (k64 << 6) + (xh << 5);
                rx0 = *reinterpret_cast<const uint4*>(sx + 0);
                rx1 = *reinterpret_cast<const uint4*>(sx + 16);
                if (xh == 0) {
                    rxd = xd_base[k64];
                    if constexpr (HAS_M) rxs = xs_base[k64];
                }
            }
            const int boff = ((k64 << 1) + w_k32) << 4;
            rw = *reinterpret_cast<const uint4*>(w_row + boff);
            if (w_k32 == 0) {
                if constexpr (HAS_M) {
                    float2 dm = __half22float2(reinterpret_cast<const __half2*>(w_row + sc_off)[k64]);
                    rwd = dm.x;
                    rwm = dm.y;
                } else {
                    rwd = __half2float(reinterpret_cast<const __half*>(w_row + sc_off)[k64]);
                }
            }
        };

        auto commit_k64 = [&](int k64) {
            if (x_base || k64 == 0) {
                int8_t* dx = &sh.st.sX[xr][xh << 5];
                *reinterpret_cast<uint4*>(dx + 0)  = rx0;
                *reinterpret_cast<uint4*>(dx + 16) = rx1;
                if (xh == 0) {
                    sh.st.sXd[xr] = rxd;
                    if constexpr (HAS_M) sh.st.sXs[xr] = rxs;
                }
            }
            uint32_t l0 = rw.x & 0x0F0F0F0Fu, l1 = rw.y & 0x0F0F0F0Fu, l2 = rw.z & 0x0F0F0F0Fu, l3 = rw.w & 0x0F0F0F0Fu;
            uint32_t h0 = (rw.x >> 4) & 0x0F0F0F0Fu, h1 = (rw.y >> 4) & 0x0F0F0F0Fu, h2 = (rw.z >> 4) & 0x0F0F0F0Fu, h3 = (rw.w >> 4) & 0x0F0F0F0Fu;
            uint4 ulo, uhi;
            if constexpr (HAS_M) {
                ulo = uint4{l0, l1, l2, l3};
                uhi = uint4{h0, h1, h2, h3};
            } else {
                ulo = uint4{xmx_u4_to_s8_x4(l0), xmx_u4_to_s8_x4(l1), xmx_u4_to_s8_x4(l2), xmx_u4_to_s8_x4(l3)};
                uhi = uint4{xmx_u4_to_s8_x4(h0), xmx_u4_to_s8_x4(h1), xmx_u4_to_s8_x4(h2), xmx_u4_to_s8_x4(h3)};
            }
            *reinterpret_cast<uint4*>(sw_dst_row + (w_k32 << 5) + 0)  = ulo;
            *reinterpret_cast<uint4*>(sw_dst_row + (w_k32 << 5) + 16) = uhi;
            if (w_k32 == 0) {
                swd_dst[ld_row] = rwd;
                if constexpr (HAS_M) swm_dst[ld_row] = rwm;
            }
        };

        const int c_col = int(std::get<1>(sycl::ext::oneapi::detail::get_wi_data(sg, ag[0])[0].get_coord()));
        const int cc_sg = sg_n * 16 + c_col;

        fetch_k64(0);
        for (int k64 = 0; k64 < nk64_d; ++k64) {
            commit_k64(k64);
            sycl::group_barrier(it.get_group());
            if (k64 + 1 < nk64_d) fetch_k64(k64 + 1);

            if (active_m) {
                sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::b, 32, 16, sycl_m::layout::col_major> mBg0, mBu0, mBg1, mBu1;
                sycl_m::joint_matrix_load(sg, mBg0, xmx_local_ptr(&sh.st.sWg[sg_n * 16][0]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mBu0, xmx_local_ptr(&sh.st.sWu[sg_n * 16][0]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mBg1, xmx_local_ptr(&sh.st.sWg[sg_n * 16][32]), LD_I8);
                sycl_m::joint_matrix_load(sg, mBu1, xmx_local_ptr(&sh.st.sWu[sg_n * 16][32]), LD_I8);

                const float wgd = sh.st.sWgd[cc_sg];
                const float wud = sh.st.sWud[cc_sg];
                float wgm = 0.0f, wum = 0.0f;
                if constexpr (HAS_M) {
                    wgm = sh.st.sWgm[cc_sg];
                    wum = sh.st.sWum[cc_sg];
                }

                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r_base = m_base + mi * 8;
                    if (r_base >= cnt) break;
                    sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::a, 8, 32, sycl_m::layout::row_major> mA;
                    sycl_m::joint_matrix<sycl::sub_group, int32_t, sycl_m::use::accumulator, 8, 16> cg, cu;
                    sycl_m::joint_matrix_fill(sg, cg, 0);
                    sycl_m::joint_matrix_fill(sg, cu, 0);
                    sycl_m::joint_matrix_load(sg, mA, xmx_local_ptr(&sh.st.sX[r_base][0]), LD_I8);
                    sycl_m::joint_matrix_mad(sg, cg, mA, mBg0, cg);
                    sycl_m::joint_matrix_mad(sg, cu, mA, mBu0, cu);
                    sycl_m::joint_matrix_load(sg, mA, xmx_local_ptr(&sh.st.sX[r_base][32]), LD_I8);
                    sycl_m::joint_matrix_mad(sg, cg, mA, mBg1, cg);
                    sycl_m::joint_matrix_mad(sg, cu, mA, mBu1, cu);

                    auto wig = sycl::ext::oneapi::detail::get_wi_data(sg, ag[mi]);
                    auto wiu = sycl::ext::oneapi::detail::get_wi_data(sg, au[mi]);
                    auto wcg = sycl::ext::oneapi::detail::get_wi_data(sg, cg);
                    auto wcu = sycl::ext::oneapi::detail::get_wi_data(sg, cu);
                    #pragma unroll
                    for (int i = 0; i < int(wig.length()); ++i) {
                        auto [r, c] = wig[i].get_coord();
                        const int rr = r_base + int(r);
                        const float xd = sh.st.sXd[rr];
                        float fg = wig[i];
                        float fu = wiu[i];
                        if constexpr (HAS_M) {
                            const float xs = sh.st.sXs[rr];
                            fg += wgd * xd * float(int32_t(wcg[i])) + wgm * xs;
                            fu += wud * xd * float(int32_t(wcu[i])) + wum * xs;
                        } else {
                            fg += wgd * xd * float(int32_t(wcg[i]));
                            fu += wud * xd * float(int32_t(wcu[i]));
                        }
                        wig[i] = fg;
                        wiu[i] = fu;
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        // Fused SwiGLU + Group-64 INT8 Quantization Epilogue (2 parts of 64 tokens -> 64B coalesced stores!)
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int p_row0 = part * 64;
            if (p_row0 >= cnt) break;
            if (part > 0) sycl::group_barrier(it.get_group());
            if (sg_m >= part * 2 && sg_m < part * 2 + 2) {
                const int local_m_base = (sg_m - part * 2) * 32;
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r_base = m_base + mi * 8;
                    if (r_base >= cnt) break;
                    xmx_apply_coord2(sg, ag[mi], au[mi], [&](float& g, float& u, size_t r, size_t c) {
                        if (r_base + int(r) < cnt) {
                            sh.sOut[local_m_base + mi * 8 + int(r)][sg_n * 16 + int(c)] =
                                (g / (1.0f + sycl::native::exp(-g))) * u;
                        }
                    });
                }
            }
            sycl::group_barrier(it.get_group());
            #pragma unroll
            for (int iter = 0; iter < 4; ++iter) {
                const int rr = iter * 16 + sg_id;
                const int lt = p_row0 + rr;
                if (lt < cnt) {
                    const float* sp = &sh.sOut[rr][lane * 4];
                    float v0 = sp[0], v1 = sp[1], v2 = sp[2], v3 = sp[3];
                    float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
                    float sum  = (v0 + v1) + (v2 + v3);
                    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 8));
                    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 4));
                    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 2));
                    amax = fmaxf(amax, sycl::permute_group_by_xor(sg, amax, 1));
                    if constexpr (HAS_M) {
                        sum += sycl::permute_group_by_xor(sg, sum, 8);
                        sum += sycl::permute_group_by_xor(sg, sum, 4);
                        sum += sycl::permute_group_by_xor(sg, sum, 2);
                        sum += sycl::permute_group_by_xor(sg, sum, 1);
                    }
                    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    uint32_t b0 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v0 * inv_d))));
                    uint32_t b1 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v1 * inv_d))));
                    uint32_t b2 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v2 * inv_d))));
                    uint32_t b3 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v3 * inv_d))));
                    *reinterpret_cast<uint32_t*>(inter_i8 + size_t(start + lt) * FF + n0 + lane * 4) =
                        b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
                    if (lane == 0) {
                        size_t sidx = size_t(start + lt) * nk64_ff + g64_n;
                        inter_d64[sidx] = amax * (1.0f / 127.0f);
                        if constexpr (HAS_M) inter_s64[sidx] = sum;
                    }
                }
            }
        }
    });
}

// Grid: dim3(D / 128, max_tasks), Block: 256 (16 subgroups of 16 -> 32x32/sg!)
template <int QMODE>
inline void k_moe_dn_xmx_i8(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_down_exps, size_t rb_dn, size_t exp_stride_dn,
    const int8_t* inter_i8, const float* inter_d64, const float* inter_s64,
    const MoETask* tasks, const int32_t* n_tasks_ptr,
    __half* down_pad_fp16, int D = 2048, int FF = 512)
{
    static_assert(QMODE == 2 || QMODE == 3);
    constexpr bool HAS_M = (QMODE == 2);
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
        const int sg_m  = sg_id >> 2; // 0..3 -> 32 rows
        const int sg_n  = sg_id & 3;  // 0..3 -> 32 cols
        const int n0    = int(it.get_group(2)) * 128;
        const int m_base = sg_m * 32;
        const bool active_m = (m_base < cnt);
        const int nk64_ff = FF >> 6;

        constexpr int LD_I8 = 80;
        constexpr int EPI_STRIDE = 136; // 128 + 8 halfs = 272 B
        union SmemUnion {
            struct {
                int8_t sX[128][LD_I8];
                int8_t sW[128][LD_I8];
                float  sXd[128];
                float  sXs[128];
                float  sWd[128];
                float  sWm[128];
            } st;
            __half sOut[64][EPI_STRIDE]; // 17,408 B (< 22,528 B compute SLM!)
        };
        auto& sh = *sycl::ext::oneapi::group_local_memory_for_overwrite<SmemUnion>(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> acc0[4], acc1[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) {
            sycl_m::joint_matrix_fill(sg, acc0[mi], 0.0f);
            sycl_m::joint_matrix_fill(sg, acc1[mi], 0.0f);
        }

        const int xr = tid >> 1;
        const int xh = tid & 1;
        const int8_t* x_base  = (xr < cnt) ? (inter_i8  + size_t(start + xr) * FF)      : nullptr;
        const float*  xd_base = (xr < cnt) ? (inter_d64 + size_t(start + xr) * nk64_ff) : nullptr;
        const float*  xs_base = (xr < cnt && HAS_M) ? (inter_s64 + size_t(start + xr) * nk64_ff) : nullptr;

        // Single-load weight unpacker: 2 threads per row x 128 rows = 256 threads!
        const int ld_row = tid >> 1; // 0..127
        const int w_k32  = tid & 1;  // 0..1
        const uint8_t* w_row_ptr = W_down_exps + size_t(e) * exp_stride_dn + size_t(n0 + ld_row) * rb_dn;
        const size_t sc_off = size_t(FF >> 5) * 16;

        uint4 rx0{0, 0, 0, 0}, rx1{0, 0, 0, 0}, rw{0, 0, 0, 0};
        float rxd = 0.0f, rxs = 0.0f, rwd = 0.0f, rwm = 0.0f;

        auto fetch_k64 = [&](int k64) {
            if (x_base) {
                const int8_t* sx = x_base + (k64 << 6) + (xh << 5);
                rx0 = *reinterpret_cast<const uint4*>(sx + 0);
                rx1 = *reinterpret_cast<const uint4*>(sx + 16);
                if (xh == 0) {
                    rxd = xd_base[k64];
                    if constexpr (HAS_M) rxs = xs_base[k64];
                }
            }
            const int boff = ((k64 << 1) + w_k32) << 4;
            rw = *reinterpret_cast<const uint4*>(w_row_ptr + boff);
            if (w_k32 == 0) {
                if constexpr (HAS_M) {
                    float2 dm = __half22float2(reinterpret_cast<const __half2*>(w_row_ptr + sc_off)[k64]);
                    rwd = dm.x;
                    rwm = dm.y;
                } else {
                    rwd = __half2float(reinterpret_cast<const __half*>(w_row_ptr + sc_off)[k64]);
                }
            }
        };

        auto commit_k64 = [&](int k64) {
            if (x_base || k64 == 0) {
                int8_t* dx = &sh.st.sX[xr][xh << 5];
                *reinterpret_cast<uint4*>(dx + 0)  = rx0;
                *reinterpret_cast<uint4*>(dx + 16) = rx1;
                if (xh == 0) {
                    sh.st.sXd[xr] = rxd;
                    if constexpr (HAS_M) sh.st.sXs[xr] = rxs;
                }
            }
            uint32_t l0 = rw.x & 0x0F0F0F0Fu, l1 = rw.y & 0x0F0F0F0Fu, l2 = rw.z & 0x0F0F0F0Fu, l3 = rw.w & 0x0F0F0F0Fu;
            uint32_t h0 = (rw.x >> 4) & 0x0F0F0F0Fu, h1 = (rw.y >> 4) & 0x0F0F0F0Fu, h2 = (rw.z >> 4) & 0x0F0F0F0Fu, h3 = (rw.w >> 4) & 0x0F0F0F0Fu;
            uint4 ulo, uhi;
            if constexpr (HAS_M) {
                ulo = uint4{l0, l1, l2, l3};
                uhi = uint4{h0, h1, h2, h3};
            } else {
                ulo = uint4{xmx_u4_to_s8_x4(l0), xmx_u4_to_s8_x4(l1), xmx_u4_to_s8_x4(l2), xmx_u4_to_s8_x4(l3)};
                uhi = uint4{xmx_u4_to_s8_x4(h0), xmx_u4_to_s8_x4(h1), xmx_u4_to_s8_x4(h2), xmx_u4_to_s8_x4(h3)};
            }
            *reinterpret_cast<uint4*>(&sh.st.sW[ld_row][(w_k32 << 5) + 0])  = ulo;
            *reinterpret_cast<uint4*>(&sh.st.sW[ld_row][(w_k32 << 5) + 16]) = uhi;
            if (w_k32 == 0) {
                sh.st.sWd[ld_row] = rwd;
                if constexpr (HAS_M) sh.st.sWm[ld_row] = rwm;
            }
        };

        const int c_col = int(std::get<1>(sycl::ext::oneapi::detail::get_wi_data(sg, acc0[0])[0].get_coord()));
        const int cc0_sg = sg_n * 32 + c_col;
        const int cc1_sg = cc0_sg + 16;

        fetch_k64(0);
        for (int k64 = 0; k64 < nk64_ff; ++k64) {
            commit_k64(k64);
            sycl::group_barrier(it.get_group());
            if (k64 + 1 < nk64_ff) fetch_k64(k64 + 1);

            if (active_m) {
                sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::b, 32, 16, sycl_m::layout::col_major> mB00, mB01, mB10, mB11;
                sycl_m::joint_matrix_load(sg, mB00, xmx_local_ptr(&sh.st.sW[sg_n * 32 + 0][0]),   LD_I8);
                sycl_m::joint_matrix_load(sg, mB01, xmx_local_ptr(&sh.st.sW[sg_n * 32 + 0][32]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mB10, xmx_local_ptr(&sh.st.sW[sg_n * 32 + 16][0]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mB11, xmx_local_ptr(&sh.st.sW[sg_n * 32 + 16][32]), LD_I8);

                const float wd0 = sh.st.sWd[cc0_sg];
                const float wd1 = sh.st.sWd[cc1_sg];
                float wm0 = 0.0f, wm1 = 0.0f;
                if constexpr (HAS_M) {
                    wm0 = sh.st.sWm[cc0_sg];
                    wm1 = sh.st.sWm[cc1_sg];
                }

                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r_base = m_base + mi * 8;
                    if (r_base >= cnt) break;
                    sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::a, 8, 32, sycl_m::layout::row_major> mA;
                    sycl_m::joint_matrix<sycl::sub_group, int32_t, sycl_m::use::accumulator, 8, 16> c0, c1;
                    sycl_m::joint_matrix_fill(sg, c0, 0);
                    sycl_m::joint_matrix_fill(sg, c1, 0);
                    sycl_m::joint_matrix_load(sg, mA, xmx_local_ptr(&sh.st.sX[r_base][0]), LD_I8);
                    sycl_m::joint_matrix_mad(sg, c0, mA, mB00, c0);
                    sycl_m::joint_matrix_mad(sg, c1, mA, mB10, c1);
                    sycl_m::joint_matrix_load(sg, mA, xmx_local_ptr(&sh.st.sX[r_base][32]), LD_I8);
                    sycl_m::joint_matrix_mad(sg, c0, mA, mB01, c0);
                    sycl_m::joint_matrix_mad(sg, c1, mA, mB11, c1);

                    auto w0 = sycl::ext::oneapi::detail::get_wi_data(sg, acc0[mi]);
                    auto w1 = sycl::ext::oneapi::detail::get_wi_data(sg, acc1[mi]);
                    auto wc0 = sycl::ext::oneapi::detail::get_wi_data(sg, c0);
                    auto wc1 = sycl::ext::oneapi::detail::get_wi_data(sg, c1);
                    #pragma unroll
                    for (int i = 0; i < int(w0.length()); ++i) {
                        auto [r, c] = w0[i].get_coord();
                        const int rr = r_base + int(r);
                        const float xd = sh.st.sXd[rr];
                        float f0 = w0[i];
                        float f1 = w1[i];
                        if constexpr (HAS_M) {
                            const float xs = sh.st.sXs[rr];
                            f0 += wd0 * xd * float(int32_t(wc0[i])) + wm0 * xs;
                            f1 += wd1 * xd * float(int32_t(wc1[i])) + wm1 * xs;
                        } else {
                            f0 += wd0 * xd * float(int32_t(wc0[i]));
                            f1 += wd1 * xd * float(int32_t(wc1[i]));
                        }
                        w0[i] = f0;
                        w1[i] = f1;
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        // Coalesced 16B uint4 FP16 Epilogue via SLM reuse (2 parts of 64 tokens!)
        #pragma unroll
        for (int part = 0; part < 2; ++part) {
            const int p_row0 = part * 64;
            if (p_row0 >= cnt) break;
            if (part > 0) sycl::group_barrier(it.get_group());
            if (sg_m >= part * 2 && sg_m < part * 2 + 2) {
                const int local_m_base = (sg_m - part * 2) * 32;
                #pragma unroll
                for (int mi = 0; mi < 4; ++mi) {
                    const int r_base = m_base + mi * 8;
                    if (r_base >= cnt) break;
                    xmx_apply_coord(sg, acc0[mi], [&](float& v, size_t r, size_t c) {
                        if (r_base + int(r) < cnt)
                            sh.sOut[local_m_base + mi * 8 + int(r)][sg_n * 32 + int(c)] = __float2half(v);
                    });
                    xmx_apply_coord(sg, acc1[mi], [&](float& v, size_t r, size_t c) {
                        if (r_base + int(r) < cnt)
                            sh.sOut[local_m_base + mi * 8 + int(r)][sg_n * 32 + 16 + int(c)] = __float2half(v);
                    });
                }
            }
            sycl::group_barrier(it.get_group());
            #pragma unroll
            for (int unit = 0; unit < 4; ++unit) {
                const int flat = unit * 256 + tid;
                const int tr = flat >> 4;        // 0..63
                const int c8 = (flat & 15) * 8;  // 0..120 step 8
                const int lt = p_row0 + tr;
                if (lt < cnt) {
                    *reinterpret_cast<uint4*>(down_pad_fp16 + size_t(start + lt) * D + n0 + c8) =
                        *reinterpret_cast<const uint4*>(&sh.sOut[tr][c8]);
                }
            }
        }
    });
}

// ============================================================================
// 2. 100%-Register-Resident Causal Xe3 XMX FlashAttention-2 (Dense QSA Prefill)
//    - Grid: dim3((T + 31) / 32, 16), Block: 128 (8 subgroups of 16 = 4 Q-groups x 2 D-halves!)
//    - Each subgroup holds ONLY 8 joint_matrix<8,16> accumulators (128 dims!) 100% in registers!
inline uint4 xmx_dequant_kv_q8_8_u2(uint2 q, float sc) {
    __half2 h[4];
    h[0] = __floats2half2_rn(float(int8_t(q.x & 0xFFu)) * sc,         float(int8_t((q.x >> 8)  & 0xFFu)) * sc);
    h[1] = __floats2half2_rn(float(int8_t((q.x >> 16) & 0xFFu)) * sc, float(int8_t((q.x >> 24) & 0xFFu)) * sc);
    h[2] = __floats2half2_rn(float(int8_t(q.y & 0xFFu)) * sc,         float(int8_t((q.y >> 8)  & 0xFFu)) * sc);
    h[3] = __floats2half2_rn(float(int8_t((q.y >> 16) & 0xFFu)) * sc, float(int8_t((q.y >> 24) & 0xFFu)) * sc);
    uint4 out;
    std::memcpy(&out, h, 16);
    return out;
}

inline uint4 xmx_dequant_kv_q8_8(const int8_t* src8, float sc) {
    uint2 q;
    std::memcpy(&q, src8, 8);
    return xmx_dequant_kv_q8_8_u2(q, sc);
}

inline float xmx_sg16_max(sycl::sub_group sg, float v) {
    v = fmaxf(v, sycl::permute_group_by_xor(sg, v, 8u));
    v = fmaxf(v, sycl::permute_group_by_xor(sg, v, 4u));
    v = fmaxf(v, sycl::permute_group_by_xor(sg, v, 2u));
    v = fmaxf(v, sycl::permute_group_by_xor(sg, v, 1u));
    return v;
}

inline float xmx_sg16_sum(sycl::sub_group sg, float v) {
    v += sycl::permute_group_by_xor(sg, v, 8u);
    v += sycl::permute_group_by_xor(sg, v, 4u);
    v += sycl::permute_group_by_xor(sg, v, 2u);
    v += sycl::permute_group_by_xor(sg, v, 1u);
    return v;
}

// ============================================================================
// 2. Register-Resident Dense Xe3 XMX FlashAttention-2 (256T, 4 accO/sg, 0 spills!)
//    - 16 SIMD16 subgroups (4 q_grp x 4 d_qtr -> 64 dims/sg = ONLY 4 accO tiles!)
//    - Reuses sKV[32][264] for K then V + union sOut[32][260] for coalesced uint4 epilogue
//    - 4-way split softmax across d_qtr (ONLY 2 Q-rows/sg vs 8 -> 4x less softmax ALU & GRFs!)
// ============================================================================
template <bool KV_Q8 = false, typename OT = float>
inline void k_qsa_flash2_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const float* Q_in, const float* attn_gate,
    const void* K_cache_v, const void* V_cache_v,
    OT* O_out, int pos0, int T,
    const __half* K_scales = nullptr, const __half* V_scales = nullptr,
    const __half* qfull_fp16 = nullptr, int n_qh = 16)
{
    const __half* K_cache = reinterpret_cast<const __half*>(K_cache_v);
    const __half* V_cache = reinterpret_cast<const __half*>(V_cache_v);
    const int8_t* K_q8    = reinterpret_cast<const int8_t*>(K_cache_v);
    const int8_t* V_q8    = reinterpret_cast<const int8_t*>(V_cache_v);
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        const int tid     = int(it.get_local_id(2));       // 0..255
        const int sg_id   = int(sg.get_group_linear_id()); // 0..15
        const int q_grp   = sg_id >> 2;                    // 0..3 -> 8 Q rows each (32 total)
        const int d_qtr   = sg_id & 3;                     // 0..3 -> 64 output dims each (256 total)
        const int kv_half = d_qtr >> 1;                    // 0..1 -> KV cols 0..15 or 16..31 in QK^T
        const int dk_half = d_qtr & 1;                     // 0..1 -> dk 0..127 or 128..255 in QK^T
        const int lane    = int(sg.get_local_linear_id()); // 0..15
        const int q0      = int(it.get_group(2)) * 32;
        const int h       = int(it.get_group(1));          // 0..n_qh-1
        const int gqa     = n_qh >> 1;
        const int hkv     = (gqa == 8) ? (h >> 3) : (h / gqa);

        constexpr int LD_D = 264; // Bank-conflict-free stride (528B, 16B-aligned)
        union QsaSmem {
            struct {
                __half sQ[32][LD_D];
                __half sKV[32][LD_D];
            } qkv;
            float sOut[32][260]; // 33,280 B < 33,792 B (zero extra SLM!)
        };
        auto& sh     = *sycl::ext::oneapi::group_local_memory_for_overwrite<QsaSmem>(it.get_group());
        auto& sS     = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][32][32]>(it.get_group());
        auto& sP     = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[32][32]>(it.get_group());
        auto& sAlpha = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(it.get_group());
        auto& sInvL  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[32]>(it.get_group());

        // Cooperative vectorized load Q[32, 256] FP32 -> sQ FP16 (256 threads x 8 float4 = 32*256!)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx4 = tid + i * 256; // 0..2047
            const int qr = idx4 >> 6;       // 0..31
            const int d4 = (idx4 & 63) << 2;
            const int qt = q0 + qr;
            if (qt < T) {
                const float4 fq = *reinterpret_cast<const float4*>(Q_in + (size_t(qt) * n_qh + h) * 256 + d4);
                __half2 h01 = __floats2half2_rn(fq.x, fq.y);
                __half2 h23 = __floats2half2_rn(fq.z, fq.w);
                uint2 u{ sycl::bit_cast<uint32_t>(h01), sycl::bit_cast<uint32_t>(h23) };
                *reinterpret_cast<uint2*>(&sh.qkv.sQ[qr][d4]) = u;
            } else {
                *reinterpret_cast<uint2*>(&sh.qkv.sQ[qr][d4]) = uint2{0, 0};
            }
        }
        sycl::group_barrier(it.get_group());

        // Only 4 register-resident XMX accumulators per subgroup -> ZERO GRF spilling!
        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> accO[4];
        #pragma unroll
        for (int di = 0; di < 4; ++di) sycl_m::joint_matrix_fill(sg, accO[di], 0.0f);

        // Each subgroup owns ONLY 2 Q-rows for softmax (4x less softmax ALU & GRFs!)
        float m_row[2] = {-1e30f, -1e30f};
        float l_row[2] = {0.0f, 0.0f};

        const int q_max_pos = pos0 + min(q0 + 31, T - 1);
        const int kv_limit  = q_max_pos + 1;
        const int qr0       = q_grp * 8;
        const int r_my0     = d_qtr * 2;
        const int d_base    = d_qtr * 64;
        const int kv_col    = kv_half * 16;
        const int dk_beg    = dk_half * 128;
        constexpr float ATTN_SCALE = 0.0625f;

        // Single raw-load prefetch buffer (10 regs for KV_Q8, 16 regs for FP16 -> 0 spills!)
        // Pure global loads in fetch_kv_raw() (zero ALU/scoreboard stalls) overlap with XMX DPAS;
        // dequant + SLM commit runs in commit_kv_tile() right before the barrier.
        uint2  pf_q8[4];
        __half pf_sc[4];
        uint4  pf_f16[4];

        auto fetch_kv_raw = [&](int kv_base, bool is_v) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 256;
                const int kr = idx >> 5;
                const int d8 = (idx & 31) << 3;
                const int kp = kv_base + kr;
                if (kp < kv_limit) {
                    const size_t hidx = size_t(kp) * 2 + hkv;
                    const size_t off  = hidx * 256 + d8;
                    if constexpr (KV_Q8) {
                        const int8_t* src_q8 = is_v ? V_q8     : K_q8;
                        const __half* src_sc = is_v ? V_scales : K_scales;
                        pf_q8[i] = *reinterpret_cast<const uint2*>(src_q8 + off);
                        pf_sc[i] = src_sc[hidx * 8 + (d8 >> 5)];
                    } else {
                        const __half* src_f16 = is_v ? V_cache : K_cache;
                        pf_f16[i] = *reinterpret_cast<const uint4*>(src_f16 + off);
                    }
                } else {
                    if constexpr (KV_Q8) {
                        pf_q8[i] = uint2{0, 0};
                        pf_sc[i] = __half(0.0f);
                    } else {
                        pf_f16[i] = uint4{0, 0, 0, 0};
                    }
                }
            }
        };

        auto commit_kv_tile = [&]() {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 256;
                const int kr = idx >> 5;
                const int d8 = (idx & 31) << 3;
                if constexpr (KV_Q8) {
                    *reinterpret_cast<uint4*>(&sh.qkv.sKV[kr][d8]) = xmx_dequant_kv_q8_8_u2(pf_q8[i], __half2float(pf_sc[i]));
                } else {
                    *reinterpret_cast<uint4*>(&sh.qkv.sKV[kr][d8]) = pf_f16[i];
                }
            }
        };

        if (kv_limit > 0) fetch_kv_raw(0, false);

        for (int kv0 = 0; kv0 < kv_limit; kv0 += 32) {
            // 1. Dequant & commit prefetched K[32, 256] into sKV
            commit_kv_tile();
            sycl::group_barrier(it.get_group());

            // Issue pure global loads for V[32, 256] behind Q @ K^T XMX DPAS!
            fetch_kv_raw(kv0, true);

            // 2. Cooperative split-K QK^T: 4 subgroups cover 32 KV cols x 256 D in 8 DPAS calls/sg!
            sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> sc;
            sycl_m::joint_matrix_fill(sg, sc, 0.0f);
            #pragma unroll
            for (int dk = 0; dk < 128; dk += 16) {
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mQ;
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mK;
                sycl_m::joint_matrix_load(sg, mQ, xmx_local_ptr(&sh.qkv.sQ[qr0][dk_beg + dk]),     LD_D);
                sycl_m::joint_matrix_load(sg, mK, xmx_local_ptr(&sh.qkv.sKV[kv_col][dk_beg + dk]), LD_D);
                sycl_m::joint_matrix_mad(sg, sc, mQ, mK, sc);
            }
            sycl_m::joint_matrix_store(sg, sc, xmx_local_ptr(&sS[dk_half][qr0][kv_col]), 32, sycl_m::layout::row_major);
            sycl::group_barrier(it.get_group());

            // 3. 4-way split online causal softmax (ONLY 2 rows/sg!) + dequant & commit prefetched V into sKV!
            const bool full_causal = (q0 + 31 < T) && (kv0 + 31 <= pos0 + q0);
            const int k0 = kv0 + lane;
            const int k1 = kv0 + lane + 16;
            #pragma unroll
            for (int rl = 0; rl < 2; ++rl) {
                const int row   = qr0 + r_my0 + rl;
                const int qt    = q0 + row;
                const int q_pos = pos0 + qt;
                float v0, v1;
                if (full_causal) {
                    v0 = (sS[0][row][lane]      + sS[1][row][lane])      * ATTN_SCALE;
                    v1 = (sS[0][row][lane + 16] + sS[1][row][lane + 16]) * ATTN_SCALE;
                } else {
                    v0 = (qt < T && k0 <= q_pos) ? ((sS[0][row][lane]      + sS[1][row][lane])      * ATTN_SCALE) : -1e30f;
                    v1 = (qt < T && k1 <= q_pos) ? ((sS[0][row][lane + 16] + sS[1][row][lane + 16]) * ATTN_SCALE) : -1e30f;
                }
                const float rmax  = xmx_sg16_max(sg, fmaxf(v0, v1));
                const float m_old = m_row[rl];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1e29f) ? sycl::native::exp(m_old - m_new) : 0.0f;
                float p0, p1;
                if (full_causal) {
                    p0 = sycl::native::exp(v0 - m_new);
                    p1 = sycl::native::exp(v1 - m_new);
                } else {
                    p0 = (qt < T && k0 <= q_pos) ? sycl::native::exp(v0 - m_new) : 0.0f;
                    p1 = (qt < T && k1 <= q_pos) ? sycl::native::exp(v1 - m_new) : 0.0f;
                }
                const float psum = xmx_sg16_sum(sg, p0 + p1);
                m_row[rl] = m_new;
                l_row[rl] = l_row[rl] * alpha + psum;
                sP[row][lane]      = __float2half(p0);
                sP[row][lane + 16] = __float2half(p1);
                if (lane == 0) sAlpha[row] = alpha;
            }
            commit_kv_tile();
            sycl::group_barrier(it.get_group());

            // Issue pure global loads for next K[kv0 + 32] behind P @ V XMX DPAS!
            if (kv0 + 32 < kv_limit) fetch_kv_raw(kv0 + 32, false);

            // 4. Register-resident O[8, 64] = alpha * O + P[8, 32] @ V[32, 64] (4 di iters/sg!)
            float alpha_row[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) alpha_row[r] = sAlpha[qr0 + r];
            sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mP0, mP1;
            sycl_m::joint_matrix_load(sg, mP0, xmx_local_ptr(&sP[qr0][0]),  32);
            sycl_m::joint_matrix_load(sg, mP1, xmx_local_ptr(&sP[qr0][16]), 32);
            #pragma unroll
            for (int di = 0; di < 4; ++di) {
                xmx_apply_coord(sg, accO[di], [&](float& x, size_t r, size_t /*c*/) {
                    x *= alpha_row[r];
                });
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::row_major> mV0, mV1;
                sycl_m::joint_matrix_load(sg, mV0, xmx_local_ptr(&sh.qkv.sKV[0][d_base + di * 16]),  LD_D);
                sycl_m::joint_matrix_load(sg, mV1, xmx_local_ptr(&sh.qkv.sKV[16][d_base + di * 16]), LD_D);
                sycl_m::joint_matrix_mad(sg, accO[di], mP0, mV0, accO[di]);
                sycl_m::joint_matrix_mad(sg, accO[di], mP1, mV1, accO[di]);
            }
            sycl::group_barrier(it.get_group());
        }

        // Coalesced 128-bit FP32-exact Epilogue via union SLM reuse (8x fewer global loads & stores!)
        #pragma unroll
        for (int rl = 0; rl < 2; ++rl) {
            if (lane == 0) sInvL[qr0 + r_my0 + rl] = (l_row[rl] > 0.0f) ? (1.0f / l_row[rl]) : 0.0f;
        }
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            xmx_apply_coord(sg, accO[di], [&](float& v, size_t r, size_t c) {
                sh.sOut[qr0 + int(r)][d_base + di * 16 + int(c)] = v;
            });
        }
        sycl::group_barrier(it.get_group());
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int qr  = idx >> 5;        // 0..31
            const int d8  = (idx & 31) << 3; // 0..248
            const int qt  = q0 + qr;
            if (qt < T) {
                const float inv = sInvL[qr];
                const float4 o0 = *reinterpret_cast<const float4*>(&sh.sOut[qr][d8]);
                const float4 o1 = *reinterpret_cast<const float4*>(&sh.sOut[qr][d8 + 4]);
                float4 g0, g1;
                if (qfull_fp16) {
                    const uint4 gu = *reinterpret_cast<const uint4*>(qfull_fp16 + (size_t(qt) * n_qh + h) * 512 + 256 + d8);
                    __half2 h0, h1, h2, h3;
                    std::memcpy(&h0, &gu.x, 4); std::memcpy(&h1, &gu.y, 4);
                    std::memcpy(&h2, &gu.z, 4); std::memcpy(&h3, &gu.w, 4);
                    float2 f0 = __half22float2(h0), f1 = __half22float2(h1), f2 = __half22float2(h2), f3 = __half22float2(h3);
                    g0 = float4{f0.x, f0.y, f1.x, f1.y};
                    g1 = float4{f2.x, f2.y, f3.x, f3.y};
                } else {
                    const size_t goff = (size_t(qt) * n_qh + h) * 256 + d8;
                    g0 = *reinterpret_cast<const float4*>(attn_gate + goff);
                    g1 = *reinterpret_cast<const float4*>(attn_gate + goff + 4);
                }
                const float r0 = o0.x * inv / (1.0f + sycl::native::exp(-g0.x));
                const float r1 = o0.y * inv / (1.0f + sycl::native::exp(-g0.y));
                const float r2 = o0.z * inv / (1.0f + sycl::native::exp(-g0.z));
                const float r3 = o0.w * inv / (1.0f + sycl::native::exp(-g0.w));
                const float r4 = o1.x * inv / (1.0f + sycl::native::exp(-g1.x));
                const float r5 = o1.y * inv / (1.0f + sycl::native::exp(-g1.y));
                const float r6 = o1.z * inv / (1.0f + sycl::native::exp(-g1.z));
                const float r7 = o1.w * inv / (1.0f + sycl::native::exp(-g1.w));
                const size_t off = (size_t(qt) * n_qh + h) * 256 + d8;
                if constexpr (std::is_same_v<OT, __half>) {
                    __half2 oh[4] = {
                        __floats2half2_rn(r0, r1), __floats2half2_rn(r2, r3),
                        __floats2half2_rn(r4, r5), __floats2half2_rn(r6, r7)
                    };
                    uint4 out; std::memcpy(&out, oh, 16);
                    *reinterpret_cast<uint4*>(O_out + off) = out;
                } else {
                    *reinterpret_cast<float4*>(O_out + off)     = float4{r0, r1, r2, r3};
                    *reinterpret_cast<float4*>(O_out + off + 4) = float4{r4, r5, r6, r7};
                }
            }
        }
    });
}

// ============================================================================
// 3. Compact-SLM Cooperative Sparse GQA-8 Xe3 XMX FlashAttention-2 (23.3 KB SLM!)
//    - Grid: dim3(2, T), Block: 64 (4 subgroups of 16 cooperate across D=256 -> 64 dims/sg!)
//    - 4-way split softmax (2 heads/sg) + coalesced uint4 epilogue via union SLM!
// ============================================================================
template <bool KV_Q8 = false, typename OT = float>
inline void k_qsa_sparse_flash2_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const float* Q_in, const float* attn_gate,
    const void* K_cache_v, const void* V_cache_v,
    const int32_t* top_pools,
    OT* O_out, int pos0, int T,
    const __half* K_scales = nullptr, const __half* V_scales = nullptr,
    const __half* qfull_fp16 = nullptr)
{
    const __half* K_cache = reinterpret_cast<const __half*>(K_cache_v);
    const __half* V_cache = reinterpret_cast<const __half*>(V_cache_v);
    const int8_t* K_q8    = reinterpret_cast<const int8_t*>(K_cache_v);
    const int8_t* V_q8    = reinterpret_cast<const int8_t*>(V_cache_v);
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        const int tid   = int(it.get_local_id(2));       // 0..63
        const int sg_id = int(sg.get_group_linear_id()); // 0..3 -> owns D = [sg_id*64 .. +64)
        const int lane  = int(sg.get_local_linear_id()); // 0..15
        const int hkv   = int(it.get_group(2));          // 0..1
        const int qt    = int(it.get_group(1));          // 0..T-1
        const int h0    = hkv * 8;
        const int q_pos = pos0 + qt;
        const int32_t* pools = top_pools + size_t(qt) * 512;

        constexpr int LD_D = 264;
        union SparseKV {
            struct {
                __half sK[16][LD_D];
                __half sV[16][LD_D];
            } kv;
            float sOut[8][260]; // 8,320 B < 16,896 B (zero extra SLM!)
        };
        auto& sQ      = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[8][LD_D]>(it.get_group());
        auto& sh      = *sycl::ext::oneapi::group_local_memory_for_overwrite<SparseKV>(it.get_group());
        auto& sS_part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][8][16]>(it.get_group());
        auto& sP      = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[8][16]>(it.get_group());
        auto& sAlpha  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(it.get_group());
        auto& sInvL   = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(it.get_group());

        // Vectorized float4 load of Q[8, 256] -> sQ FP16 (64 threads x 8 float4 = 8*256!)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx4 = tid + i * 64; // 0..511
            const int qr = idx4 >> 6;      // 0..7
            const int d4 = (idx4 & 63) << 2;
            const float4 fq = *reinterpret_cast<const float4*>(Q_in + (size_t(qt) * 16 + h0 + qr) * 256 + d4);
            __half2 h01 = __floats2half2_rn(fq.x, fq.y);
            __half2 h23 = __floats2half2_rn(fq.z, fq.w);
            *reinterpret_cast<uint2*>(&sQ[qr][d4]) = uint2{ sycl::bit_cast<uint32_t>(h01), sycl::bit_cast<uint32_t>(h23) };
        }
        sycl::group_barrier(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> accO[4];
        #pragma unroll
        for (int di = 0; di < 4; ++di) sycl_m::joint_matrix_fill(sg, accO[di], 0.0f);

        float m_row[2] = {-1e30f, -1e30f};
        float l_row[2] = {0.0f, 0.0f};
        const int r_my0 = sg_id * 2;

        constexpr float ATTN_SCALE = 0.0625f;
        const int n_full_dense = (q_pos + 1) / 4;
        const int tail_beg     = n_full_dense * 4;
        const int tail_cnt     = (q_pos + 1) - tail_beg;
        const int n_pool_steps = (q_pos >= 2048) ? 128 : ((n_full_dense + 3) / 4);
        const int n_steps      = n_pool_steps + ((tail_cnt > 0) ? 1 : 0);

        const int d_base = sg_id * 64;

        for (int st = 0; st < n_steps; ++st) {
            bool ok_lane = false;
            if (st < n_pool_steps) {
                int pi = st * 4;
                int kv_pos[4];
                bool any_valid = false;
                #pragma unroll
                for (int pp = 0; pp < 4; ++pp) {
                    int pid = (q_pos >= 2048) ? pools[pi + pp] : ((pi + pp < n_full_dense) ? (pi + pp) : -1);
                    kv_pos[pp] = pid;
                    if (pid >= 0) any_valid = true;
                }
                if (!any_valid) continue;
                int pid_my = kv_pos[sg_id];
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int kr = sg_id * 4 + sub;
                    int kp = (pid_my >= 0) ? (pid_my * 4 + sub) : -1;
                    if (kp >= 0 && kp <= q_pos) {
                        size_t hidx = size_t(kp) * 2 + hkv;
                        size_t base_off = hidx * 256;
                        if constexpr (KV_Q8) {
                            float ks = __half2float(K_scales[hidx * 8 + (lane >> 1)]);
                            float vs = __half2float(V_scales[hidx * 8 + (lane >> 1)]);
                            *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 0]) = xmx_dequant_kv_q8_8(K_q8 + base_off + lane * 16 + 0, ks);
                            *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 8]) = xmx_dequant_kv_q8_8(K_q8 + base_off + lane * 16 + 8, ks);
                            *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 0]) = xmx_dequant_kv_q8_8(V_q8 + base_off + lane * 16 + 0, vs);
                            *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 8]) = xmx_dequant_kv_q8_8(V_q8 + base_off + lane * 16 + 8, vs);
                        } else {
                            *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 8);
                            *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 8);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                    }
                }
                int pid_lane = kv_pos[lane >> 2];
                int kp_lane  = (pid_lane >= 0) ? (pid_lane * 4 + (lane & 3)) : -1;
                ok_lane = (kp_lane >= 0 && kp_lane <= q_pos);
            } else {
                #pragma unroll
                for (int sub = 0; sub < 4; ++sub) {
                    int kr = sg_id * 4 + sub;
                    if (kr < tail_cnt) {
                        size_t hidx = size_t(tail_beg + kr) * 2 + hkv;
                        size_t base_off = hidx * 256;
                        if constexpr (KV_Q8) {
                            float ks = __half2float(K_scales[hidx * 8 + (lane >> 1)]);
                            float vs = __half2float(V_scales[hidx * 8 + (lane >> 1)]);
                            *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 0]) = xmx_dequant_kv_q8_8(K_q8 + base_off + lane * 16 + 0, ks);
                            *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 8]) = xmx_dequant_kv_q8_8(K_q8 + base_off + lane * 16 + 8, ks);
                            *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 0]) = xmx_dequant_kv_q8_8(V_q8 + base_off + lane * 16 + 0, vs);
                            *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 8]) = xmx_dequant_kv_q8_8(V_q8 + base_off + lane * 16 + 8, vs);
                        } else {
                            *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 8);
                            *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 8);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sh.kv.sK[kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sh.kv.sV[kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                    }
                }
                ok_lane = (lane < tail_cnt);
            }
            sycl::group_barrier(it.get_group());

            // Cooperative QK^T: each subgroup computes 64 dims (4 XMX DPAS calls) -> sS_part[sg_id]
            sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> sc;
            sycl_m::joint_matrix_fill(sg, sc, 0.0f);
            #pragma unroll
            for (int dk = 0; dk < 64; dk += 16) {
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mQ;
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mK;
                sycl_m::joint_matrix_load(sg, mQ, xmx_local_ptr(&sQ[0][d_base + dk]), LD_D);
                sycl_m::joint_matrix_load(sg, mK, xmx_local_ptr(&sh.kv.sK[0][d_base + dk]), LD_D);
                sycl_m::joint_matrix_mad(sg, sc, mQ, mK, sc);
            }
            sycl_m::joint_matrix_store(sg, sc, xmx_local_ptr(&sS_part[sg_id][0][0]), 16, sycl_m::layout::row_major);
            sycl::group_barrier(it.get_group());

            // 4-way split online softmax across 8 heads (ONLY 2 heads/sg vs 8!)
            #pragma unroll
            for (int rl = 0; rl < 2; ++rl) {
                const int r = r_my0 + rl;
                float s_tot = sS_part[0][r][lane] + sS_part[1][r][lane] + sS_part[2][r][lane] + sS_part[3][r][lane];
                float v = ok_lane ? (s_tot * ATTN_SCALE) : -1e30f;
                float rmax = xmx_sg16_max(sg, v);
                float m_old = m_row[rl];
                float m_new = fmaxf(m_old, rmax);
                float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
                float p = ok_lane ? expf(v - m_new) : 0.0f;
                float psum = xmx_sg16_sum(sg, p);
                m_row[rl] = m_new;
                l_row[rl] = l_row[rl] * alpha + psum;
                sP[r][lane] = __float2half(p);
                if (lane == 0) sAlpha[r] = alpha;
            }
            sycl::group_barrier(it.get_group());

            // Cooperative PV: each subgroup updates its 4 accO tiles (64 D-dims, 100% register-resident!)
            float alpha_row[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) alpha_row[r] = sAlpha[r];
            sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mP;
            sycl_m::joint_matrix_load(sg, mP, xmx_local_ptr(&sP[0][0]), 16);
            #pragma unroll
            for (int di = 0; di < 4; ++di) {
                xmx_apply_coord(sg, accO[di], [&](float& x, size_t r, size_t /*c*/) {
                    x *= alpha_row[r];
                });
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::row_major> mV;
                sycl_m::joint_matrix_load(sg, mV, xmx_local_ptr(&sh.kv.sV[0][d_base + di * 16]), LD_D);
                sycl_m::joint_matrix_mad(sg, accO[di], mP, mV, accO[di]);
            }
            sycl::group_barrier(it.get_group());
        }

        // Coalesced 128-bit FP32-exact Epilogue via union SLM reuse (64 threads x 4 iters x 8 dims = 8*256!)
        #pragma unroll
        for (int rl = 0; rl < 2; ++rl) {
            if (lane == 0) sInvL[r_my0 + rl] = (l_row[rl] > 0.0f) ? (1.0f / l_row[rl]) : 0.0f;
        }
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            xmx_apply_coord(sg, accO[di], [&](float& v, size_t r, size_t c) {
                sh.sOut[int(r)][d_base + di * 16 + int(c)] = v;
            });
        }
        sycl::group_barrier(it.get_group());
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 64;    // 0..255
            const int r   = idx >> 5;        // 0..7
            const int d8  = (idx & 31) << 3; // 0..248
            const float inv = sInvL[r];
            const float4 o0 = *reinterpret_cast<const float4*>(&sh.sOut[r][d8]);
            const float4 o1 = *reinterpret_cast<const float4*>(&sh.sOut[r][d8 + 4]);
            float4 g0, g1;
            if (qfull_fp16) {
                const uint4 gu = *reinterpret_cast<const uint4*>(qfull_fp16 + (size_t(qt) * 16 + h0 + r) * 512 + 256 + d8);
                __half2 h0h, h1h, h2h, h3h;
                std::memcpy(&h0h, &gu.x, 4); std::memcpy(&h1h, &gu.y, 4);
                std::memcpy(&h2h, &gu.z, 4); std::memcpy(&h3h, &gu.w, 4);
                float2 f0 = __half22float2(h0h), f1 = __half22float2(h1h), f2 = __half22float2(h2h), f3 = __half22float2(h3h);
                g0 = float4{f0.x, f0.y, f1.x, f1.y};
                g1 = float4{f2.x, f2.y, f3.x, f3.y};
            } else {
                const size_t goff = (size_t(qt) * 16 + h0 + r) * 256 + d8;
                g0 = *reinterpret_cast<const float4*>(attn_gate + goff);
                g1 = *reinterpret_cast<const float4*>(attn_gate + goff + 4);
            }
            const float r0 = o0.x * inv / (1.0f + expf(-g0.x));
            const float r1 = o0.y * inv / (1.0f + expf(-g0.y));
            const float r2 = o0.z * inv / (1.0f + expf(-g0.z));
            const float r3 = o0.w * inv / (1.0f + expf(-g0.w));
            const float r4 = o1.x * inv / (1.0f + expf(-g1.x));
            const float r5 = o1.y * inv / (1.0f + expf(-g1.y));
            const float r6 = o1.z * inv / (1.0f + expf(-g1.z));
            const float r7 = o1.w * inv / (1.0f + expf(-g1.w));
            const size_t off = (size_t(qt) * 16 + h0 + r) * 256 + d8;
            if constexpr (std::is_same_v<OT, __half>) {
                __half2 oh[4] = {
                    __floats2half2_rn(r0, r1), __floats2half2_rn(r2, r3),
                    __floats2half2_rn(r4, r5), __floats2half2_rn(r6, r7)
                };
                uint4 out; std::memcpy(&out, oh, 16);
                *reinterpret_cast<uint4*>(O_out + off) = out;
            } else {
                *reinterpret_cast<float4*>(O_out + off)     = float4{r0, r1, r2, r3};
                *reinterpret_cast<float4*>(O_out + off + 4) = float4{r4, r5, r6, r7};
            }
        }
    });
}

// ============================================================================
// 4. Fused Xe3 XMX Hyper-Connection (HC) Up + Sigmoid + Gated Mean Prefill
//    - 64x128 tile (2x2 register tile/sg, 2x XMX DPAS/load reuse, 16.9 KB union SLM)
//    - Eliminates 33.5 MB d_y_fp16 DRAM round-trip, w_up FP16 dequant, and
//      16.8 MB unnecessary FP32 mixed_out writes when !write_f32!
// ============================================================================

inline void xmx_dequant_halo_q8_16(
    const uint8_t* row_ptr, int K, int k64, int q_part, __half* dst_row)
{
    const int k_blk = (k64 << 1) + (q_part >> 1);
    const float sc = __half2float(reinterpret_cast<const __half*>(row_ptr + K)[k_blk]);
    const int off = (k_blk << 5) + ((q_part & 1) << 4);
    const int8_t* src16 = reinterpret_cast<const int8_t*>(row_ptr) + off;
    const int dst_off = q_part << 4;
    *reinterpret_cast<uint4*>(dst_row + dst_off + 0) = xmx_dequant_kv_q8_8(src16 + 0, sc);
    *reinterpret_cast<uint4*>(dst_row + dst_off + 8) = xmx_dequant_kv_q8_8(src16 + 8, sc);
}

union HcUpSlm {
    struct {
        __half sX[64][72];   //  9,216 B
        __half sW[128][72];  // 18,432 B
    } m;                     // 27,648 B (4 WGs/XeCore in 128 KB!)
    float sG[32][132];       // 16,896 B (16B-aligned stride for joint_matrix_store)
};

// Single-Pass Interleaved 4-Stream Fused HC Up + Sigmoid + Gated Mean Xe3 XMX Kernel
// QMODE: 0=HALO_Q4_0, 1=HALO_Q4_1, 2=HALO_Q4_1_64, 3=HALO_Q4_0_64, 8=HALO_Q8_0
// Grid: dim3(D / 32, (T + 63) / 64), Block: 256 (16 SIMD16 subgroups, 2x2 register tile, K=64 -> 4 iters!)
template <int QMODE>
inline void k_hc_up_gated_mean_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_up, size_t w_rb,
    const __half* lo_fp16,
    const __half* xn_fp16,
    float* mixed_f32,
    __half* mixed_fp16,
    int D, int T)
{
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        const int tid   = int(it.get_local_id(2));
        const int sg_id = int(sg.get_group_linear_id());
        const int sg_m  = sg_id >> 2; // 0..3 -> 16 tokens/sg (64 total)
        const int sg_n  = sg_id & 3;  // 0..3 -> 32 interleaved rows = 8 hidden cols x 4 streams (128 total)
        const int bd    = int(it.get_group(2)) * 32;
        const int bt    = int(it.get_group(1)) * 64;

        constexpr int LD_S = 72;
        constexpr int G_STRIDE = 132;
        auto& sh = *sycl::ext::oneapi::group_local_memory_for_overwrite<HcUpSlm>(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> acc[2][2];
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi)
            #pragma unroll
            for (int ni = 0; ni < 2; ++ni)
                sycl_m::joint_matrix_fill(sg, acc[mi][ni], 0.0f);

        const int ld_row  = tid >> 2; // 0..63
        const int ld_half = tid & 3;  // 0..3
        const int t0 = bt + ld_row;
        const __half* x_base = (t0 < T) ? (lo_fp16 + size_t(t0) * 256) : nullptr;
        const int r0 = ld_row;
        const int r1 = ld_row + 64;
        const uint8_t* w_row0 = W_up + size_t((r0 & 3) * D + bd + (r0 >> 2)) * w_rb;
        const uint8_t* w_row1 = W_up + size_t((r1 & 3) * D + bd + (r1 >> 2)) * w_rb;

        for (int k64 = 0; k64 < 4; ++k64) { // K = 256 = 4 * 64 (ONLY 8 barriers, single-load weight dequant!)
            const int k0 = k64 << 6;
            const int xoff = ld_half << 4;
            __half* sx = &sh.m.sX[ld_row][xoff];
            if (x_base) {
                *reinterpret_cast<uint4*>(sx + 0) = *reinterpret_cast<const uint4*>(x_base + k0 + xoff + 0);
                *reinterpret_cast<uint4*>(sx + 8) = *reinterpret_cast<const uint4*>(x_base + k0 + xoff + 8);
            } else {
                *reinterpret_cast<uint4*>(sx + 0) = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(sx + 8) = uint4{0, 0, 0, 0};
            }

            if constexpr (QMODE == 8) {
                xmx_dequant_halo_q8_16(w_row0, 256, k64, ld_half, sh.m.sW[r0]);
                xmx_dequant_halo_q8_16(w_row1, 256, k64, ld_half, sh.m.sW[r1]);
            } else {
                xmx_dequant_halo_q4_16<QMODE>(w_row0, 256, k64, ld_half, sh.m.sW[r0]);
                xmx_dequant_halo_q4_16<QMODE>(w_row1, 256, k64, ld_half, sh.m.sW[r1]);
            }
            sycl::group_barrier(it.get_group());

            #pragma unroll
            for (int kk = 0; kk < 64; kk += 16) {
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mA0, mA1;
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mB0, mB1;
                sycl_m::joint_matrix_load(sg, mA0, xmx_local_ptr(&sh.m.sX[sg_m * 16 + 0][kk]),  LD_S);
                sycl_m::joint_matrix_load(sg, mA1, xmx_local_ptr(&sh.m.sX[sg_m * 16 + 8][kk]),  LD_S);
                sycl_m::joint_matrix_load(sg, mB0, xmx_local_ptr(&sh.m.sW[sg_n * 32 + 0][kk]),  LD_S);
                sycl_m::joint_matrix_load(sg, mB1, xmx_local_ptr(&sh.m.sW[sg_n * 32 + 16][kk]), LD_S);
                sycl_m::joint_matrix_mad(sg, acc[0][0], mA0, mB0, acc[0][0]);
                sycl_m::joint_matrix_mad(sg, acc[0][1], mA0, mB1, acc[0][1]);
                sycl_m::joint_matrix_mad(sg, acc[1][0], mA1, mB0, acc[1][0]);
                sycl_m::joint_matrix_mad(sg, acc[1][1], mA1, mB1, acc[1][1]);
            }
            sycl::group_barrier(it.get_group());
        }

        // Coalesced 2-pass __half2 epilogue (16 tokens/pass): 16 lanes x 4B = 64B FULL CACHELINE per SIMD16 sg!
        const int t_l = tid >> 4;        // 0..15 (16 tokens in parallel!)
        const int h0  = (tid & 15) * 2;  // 0, 2, ..., 30 (2 adjacent dims/thread)
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (mi > 0) sycl::group_barrier(it.get_group());
            sycl_m::joint_matrix_store(sg, acc[mi][0], xmx_local_ptr(&sh.sG[sg_m * 8][sg_n * 32 + 0]),  G_STRIDE, sycl_m::layout::row_major);
            sycl_m::joint_matrix_store(sg, acc[mi][1], xmx_local_ptr(&sh.sG[sg_m * 8][sg_n * 32 + 16]), G_STRIDE, sycl_m::layout::row_major);
            sycl::group_barrier(it.get_group());

            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int row32 = t_l + p * 16;
                const int tok = bt + (row32 >> 3) * 16 + mi * 8 + (row32 & 7);
                if (tok < T) {
                    const float* gA = &sh.sG[row32][h0 * 4];
                    const float* gB = gA + 4;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        uint32_t u = *reinterpret_cast<const uint32_t*>(xn_fp16 + (size_t(tok) * 4 + s) * D + bd + h0);
                        __half2 hx; std::memcpy(&hx, &u, 4);
                        float2 fx = __half22float2(hx);
                        sum0 += fx.x / (1.0f + expf(-gA[s]));
                        sum1 += fx.y / (1.0f + expf(-gB[s]));
                    }
                    const float out0 = sum0 * 0.25f;
                    const float out1 = sum1 * 0.25f;
                    if (mixed_f32) {
                        *reinterpret_cast<float2*>(mixed_f32 + size_t(tok) * D + bd + h0) = make_float2(out0, out1);
                    }
                    if (mixed_fp16) {
                        __half2 ho = __floats2half2_rn(out0, out1);
                        uint32_t uo; std::memcpy(&uo, &ho, 4);
                        *reinterpret_cast<uint32_t*>(mixed_fp16 + size_t(tok) * D + bd + h0) = uo;
                    }
                }
            }
        }
    });
}

// ============================================================================
// 4b. W4A8/W8A8 INT8 Xe3 XMX Fused HC Up + Sigmoid + Gated Mean Prefill
//     - 2x Xe3 XMX DPAS TOPS (8x16x32 INT8 vs 8x16x16 FP16), ZERO FP16 weight dequant!
//     - 18.4 KB SLM vs 27.6 KB -> higher occupancy (6 WGs/XeCore vs 4)!
//     - Consumes group-32 INT8 lo_i8/lo_d/lo_s produced directly by k_hc_split_silu_i8_32!
//     - QMODE: 0=HALO_Q4_0, 1=HALO_Q4_1, 2=HALO_Q4_1_64, 3=HALO_Q4_0_64, 8=HALO_Q8_0
// ============================================================================
union HcUpI8Slm {
    struct {
        int8_t sX[64][80];   //  5,120 B
        int8_t sW[128][80];  // 10,240 B
        float  sXd[2][64];   //    512 B
        float  sXs[2][64];   //    512 B
        float  sWd[2][128];  //  1,024 B
        float  sWm[2][128];  //  1,024 B
    } m;                     // 18,432 B (6 WGs/XeCore in 128 KB!)
    float sG[32][132];       // 16,896 B
};

template <int QMODE>
inline void k_hc_up_gated_mean_xmx_i8(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_up, size_t w_rb,
    const int8_t* lo_i8, const float* lo_d32, const float* lo_s32,
    const __half* xn_fp16,
    float* mixed_f32,
    __half* mixed_fp16,
    int D, int T)
{
    constexpr bool HAS_M   = (QMODE == 1 || QMODE == 2);
    constexpr bool IS_GS64 = (QMODE == 2 || QMODE == 3);
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        const int tid   = int(it.get_local_id(2));
        const int sg_id = int(sg.get_group_linear_id());
        const int sg_m  = sg_id >> 2; // 0..3 -> 16 tokens/sg (64 total)
        const int sg_n  = sg_id & 3;  // 0..3 -> 32 interleaved rows (128 total)
        const int bd    = int(it.get_group(2)) * 32;
        const int bt    = int(it.get_group(1)) * 64;

        constexpr int LD_I8 = 80;
        constexpr int G_STRIDE = 132;
        auto& sh = *sycl::ext::oneapi::group_local_memory_for_overwrite<HcUpI8Slm>(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> acc00, acc01, acc10, acc11;
        sycl_m::joint_matrix_fill(sg, acc00, 0.0f);
        sycl_m::joint_matrix_fill(sg, acc01, 0.0f);
        sycl_m::joint_matrix_fill(sg, acc10, 0.0f);
        sycl_m::joint_matrix_fill(sg, acc11, 0.0f);

        // X loader: 256 threads = 64 tokens x 4 threads/token (16 int8 = 1 uint4/thread!)
        const int x_t = tid >> 2; // 0..63
        const int x_q = tid & 3;  // 0..3
        const int tok_x = bt + x_t;
        const int8_t* x_base  = (tok_x < T) ? (lo_i8  + size_t(tok_x) * 256) : nullptr;
        const float*  xd_base = (tok_x < T) ? (lo_d32 + size_t(tok_x) * 8)   : nullptr;
        const float*  xs_base = (tok_x < T && HAS_M) ? (lo_s32 + size_t(tok_x) * 8) : nullptr;

        // Single-load weight loader: 256 threads = 128 rows x 2 K32-blocks!
        const int w_r   = tid >> 1; // 0..127
        const int w_k32 = tid & 1;  // 0..1
        const uint8_t* w_row = W_up + size_t((w_r & 3) * D + bd + (w_r >> 2)) * w_rb;

        uint4 rx{0, 0, 0, 0}, rw0{0, 0, 0, 0}, rw1{0, 0, 0, 0};
        float rxd = 0.0f, rxs = 0.0f, rwd = 0.0f, rwm = 0.0f;

        auto fetch_k64 = [&](int k64) {
            if (x_base) {
                rx = *reinterpret_cast<const uint4*>(x_base + (k64 << 6) + (x_q << 4));
                if (x_q < 2) {
                    rxd = xd_base[(k64 << 1) + x_q];
                    if constexpr (HAS_M) rxs = xs_base[(k64 << 1) + x_q];
                }
            }
            const int k_blk = (k64 << 1) + w_k32;
            if constexpr (QMODE == 8) {
                const int off = k_blk << 5;
                rw0 = *reinterpret_cast<const uint4*>(w_row + off + 0);
                rw1 = *reinterpret_cast<const uint4*>(w_row + off + 16);
                rwd = __half2float(reinterpret_cast<const __half*>(w_row + 256)[k_blk]);
            } else {
                const int off = k_blk << 4;
                rw0 = *reinterpret_cast<const uint4*>(w_row + off);
                const int sb = IS_GS64 ? k64 : k_blk;
                if constexpr (HAS_M) {
                    float2 dm = __half22float2(reinterpret_cast<const __half2*>(w_row + 128)[sb]);
                    rwd = dm.x;
                    rwm = dm.y;
                } else {
                    rwd = __half2float(reinterpret_cast<const __half*>(w_row + 128)[sb]);
                }
            }
        };

        auto commit_k64 = [&](int k64) {
            if (x_base || k64 == 0) {
                *reinterpret_cast<uint4*>(&sh.m.sX[x_t][x_q << 4]) = rx;
                if (x_q < 2) {
                    sh.m.sXd[x_q][x_t] = rxd;
                    if constexpr (HAS_M) sh.m.sXs[x_q][x_t] = rxs;
                }
            }
            if constexpr (QMODE == 8) {
                *reinterpret_cast<uint4*>(&sh.m.sW[w_r][(w_k32 << 5) + 0])  = rw0;
                *reinterpret_cast<uint4*>(&sh.m.sW[w_r][(w_k32 << 5) + 16]) = rw1;
                sh.m.sWd[w_k32][w_r] = rwd;
            } else {
                uint32_t l0 = rw0.x & 0x0F0F0F0Fu, l1 = rw0.y & 0x0F0F0F0Fu, l2 = rw0.z & 0x0F0F0F0Fu, l3 = rw0.w & 0x0F0F0F0Fu;
                uint32_t h0 = (rw0.x >> 4) & 0x0F0F0F0Fu, h1 = (rw0.y >> 4) & 0x0F0F0F0Fu, h2 = (rw0.z >> 4) & 0x0F0F0F0Fu, h3 = (rw0.w >> 4) & 0x0F0F0F0Fu;
                uint4 ulo, uhi;
                if constexpr (HAS_M) {
                    ulo = uint4{l0, l1, l2, l3};
                    uhi = uint4{h0, h1, h2, h3};
                } else {
                    ulo = uint4{xmx_u4_to_s8_x4(l0), xmx_u4_to_s8_x4(l1), xmx_u4_to_s8_x4(l2), xmx_u4_to_s8_x4(l3)};
                    uhi = uint4{xmx_u4_to_s8_x4(h0), xmx_u4_to_s8_x4(h1), xmx_u4_to_s8_x4(h2), xmx_u4_to_s8_x4(h3)};
                }
                *reinterpret_cast<uint4*>(&sh.m.sW[w_r][(w_k32 << 5) + 0])  = ulo;
                *reinterpret_cast<uint4*>(&sh.m.sW[w_r][(w_k32 << 5) + 16]) = uhi;
                sh.m.sWd[w_k32][w_r] = rwd;
                if constexpr (HAS_M) sh.m.sWm[w_k32][w_r] = rwm;
            }
        };

        const int c_col = int(std::get<1>(sycl::ext::oneapi::detail::get_wi_data(sg, acc00)[0].get_coord()));
        const int cc0_sg = sg_n * 32 + c_col;
        const int cc1_sg = cc0_sg + 16;

        fetch_k64(0);
        for (int k64 = 0; k64 < 4; ++k64) { // K = 256 = 4 * 64!
            commit_k64(k64);
            sycl::group_barrier(it.get_group());
            if (k64 + 1 < 4) fetch_k64(k64 + 1);

            #pragma unroll
            for (int g = 0; g < 2; ++g) {
                const int kk = g << 5;
                sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::a, 8, 32, sycl_m::layout::row_major> mA0, mA1;
                sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::b, 32, 16, sycl_m::layout::col_major> mB0, mB1;
                sycl_m::joint_matrix<sycl::sub_group, int32_t, sycl_m::use::accumulator, 8, 16> c00, c01, c10, c11;
                sycl_m::joint_matrix_fill(sg, c00, 0);
                sycl_m::joint_matrix_fill(sg, c01, 0);
                sycl_m::joint_matrix_fill(sg, c10, 0);
                sycl_m::joint_matrix_fill(sg, c11, 0);
                sycl_m::joint_matrix_load(sg, mA0, xmx_local_ptr(&sh.m.sX[sg_m * 16 + 0][kk]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mA1, xmx_local_ptr(&sh.m.sX[sg_m * 16 + 8][kk]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mB0, xmx_local_ptr(&sh.m.sW[sg_n * 32 + 0][kk]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mB1, xmx_local_ptr(&sh.m.sW[sg_n * 32 + 16][kk]), LD_I8);
                sycl_m::joint_matrix_mad(sg, c00, mA0, mB0, c00);
                sycl_m::joint_matrix_mad(sg, c01, mA0, mB1, c01);
                sycl_m::joint_matrix_mad(sg, c10, mA1, mB0, c10);
                sycl_m::joint_matrix_mad(sg, c11, mA1, mB1, c11);

                const float wd0 = sh.m.sWd[g][cc0_sg];
                const float wd1 = sh.m.sWd[g][cc1_sg];
                float wm0 = 0.0f, wm1 = 0.0f;
                if constexpr (HAS_M) {
                    wm0 = sh.m.sWm[g][cc0_sg];
                    wm1 = sh.m.sWm[g][cc1_sg];
                }

                {
                    auto w0 = sycl::ext::oneapi::detail::get_wi_data(sg, acc00);
                    auto w1 = sycl::ext::oneapi::detail::get_wi_data(sg, acc01);
                    auto u0 = sycl::ext::oneapi::detail::get_wi_data(sg, c00);
                    auto u1 = sycl::ext::oneapi::detail::get_wi_data(sg, c01);
                    #pragma unroll
                    for (int i = 0; i < int(w0.length()); ++i) {
                        auto [r, c] = w0[i].get_coord();
                        const int rr = sg_m * 16 + int(r);
                        const float xd = sh.m.sXd[g][rr];
                        float f0 = w0[i], f1 = w1[i];
                        if constexpr (HAS_M) {
                            const float xs = sh.m.sXs[g][rr];
                            f0 += wd0 * xd * float(int32_t(u0[i])) + wm0 * xs;
                            f1 += wd1 * xd * float(int32_t(u1[i])) + wm1 * xs;
                        } else {
                            f0 += wd0 * xd * float(int32_t(u0[i]));
                            f1 += wd1 * xd * float(int32_t(u1[i]));
                        }
                        w0[i] = f0;
                        w1[i] = f1;
                    }
                }
                {
                    auto w0 = sycl::ext::oneapi::detail::get_wi_data(sg, acc10);
                    auto w1 = sycl::ext::oneapi::detail::get_wi_data(sg, acc11);
                    auto u0 = sycl::ext::oneapi::detail::get_wi_data(sg, c10);
                    auto u1 = sycl::ext::oneapi::detail::get_wi_data(sg, c11);
                    #pragma unroll
                    for (int i = 0; i < int(w0.length()); ++i) {
                        auto [r, c] = w0[i].get_coord();
                        const int rr = sg_m * 16 + 8 + int(r);
                        const float xd = sh.m.sXd[g][rr];
                        float f0 = w0[i], f1 = w1[i];
                        if constexpr (HAS_M) {
                            const float xs = sh.m.sXs[g][rr];
                            f0 += wd0 * xd * float(int32_t(u0[i])) + wm0 * xs;
                            f1 += wd1 * xd * float(int32_t(u1[i])) + wm1 * xs;
                        } else {
                            f0 += wd0 * xd * float(int32_t(u0[i]));
                            f1 += wd1 * xd * float(int32_t(u1[i]));
                        }
                        w0[i] = f0;
                        w1[i] = f1;
                    }
                }
            }
            sycl::group_barrier(it.get_group());
        }

        // Coalesced 2-pass __half2 epilogue (16 tokens/pass): 16 lanes x 4B = 64B FULL CACHELINE per SIMD16 sg!
        const int t_l = tid >> 4;
        const int h0  = (tid & 15) * 2;
        #pragma unroll
        for (int mi = 0; mi < 2; ++mi) {
            if (mi > 0) sycl::group_barrier(it.get_group());
            if (mi == 0) {
                sycl_m::joint_matrix_store(sg, acc00, xmx_local_ptr(&sh.sG[sg_m * 8][sg_n * 32 + 0]),  G_STRIDE, sycl_m::layout::row_major);
                sycl_m::joint_matrix_store(sg, acc01, xmx_local_ptr(&sh.sG[sg_m * 8][sg_n * 32 + 16]), G_STRIDE, sycl_m::layout::row_major);
            } else {
                sycl_m::joint_matrix_store(sg, acc10, xmx_local_ptr(&sh.sG[sg_m * 8][sg_n * 32 + 0]),  G_STRIDE, sycl_m::layout::row_major);
                sycl_m::joint_matrix_store(sg, acc11, xmx_local_ptr(&sh.sG[sg_m * 8][sg_n * 32 + 16]), G_STRIDE, sycl_m::layout::row_major);
            }
            sycl::group_barrier(it.get_group());

            #pragma unroll
            for (int p = 0; p < 2; ++p) {
                const int row32 = t_l + p * 16;
                const int tok = bt + (row32 >> 3) * 16 + mi * 8 + (row32 & 7);
                if (tok < T) {
                    const float* gA = &sh.sG[row32][h0 * 4];
                    const float* gB = gA + 4;
                    float sum0 = 0.0f, sum1 = 0.0f;
                    #pragma unroll
                    for (int s = 0; s < 4; ++s) {
                        uint32_t u = *reinterpret_cast<const uint32_t*>(xn_fp16 + (size_t(tok) * 4 + s) * D + bd + h0);
                        __half2 hx; std::memcpy(&hx, &u, 4);
                        float2 fx = __half22float2(hx);
                        sum0 += fx.x / (1.0f + sycl::native::exp(-gA[s]));
                        sum1 += fx.y / (1.0f + sycl::native::exp(-gB[s]));
                    }
                    const float out0 = sum0 * 0.25f;
                    const float out1 = sum1 * 0.25f;
                    if (mixed_f32) {
                        *reinterpret_cast<float2*>(mixed_f32 + size_t(tok) * D + bd + h0) = make_float2(out0, out1);
                    }
                    if (mixed_fp16) {
                        __half2 ho = __floats2half2_rn(out0, out1);
                        uint32_t uo; std::memcpy(&uo, &ho, 4);
                        *reinterpret_cast<uint32_t*>(mixed_fp16 + size_t(tok) * D + bd + h0) = uo;
                    }
                }
            }
        }
    });
}

} // namespace halo
