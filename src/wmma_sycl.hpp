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
        const int m_base = sg_m * 32;
        const bool active_m = (m_base < cnt);

        constexpr int LD_S = 72; // Bank-conflict-free stride for K=64 (144 bytes, 16B-aligned)
        // Total SLM: sX(18.4KB) + sWg(9.2KB) + sWu(9.2KB) + sTok(0.5KB) = 37.3 KB (3 WGs/XeCore in 128 KB!)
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

        for (int k64 = 0; k64 < 32; ++k64) { // K = 2048 = 32 * 64 (HALF barriers, single-load weight dequant!)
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

            xmx_dequant_halo_q4_16<QMODE>(wg_row, 2048, k64, ld_half, sWg[ld_row]);
            xmx_dequant_halo_q4_16<QMODE>(wu_row, 2048, k64, ld_half, sWu[ld_row]);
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
                    inter_pad_fp16[size_t(start + rr) * 512 + n0 + sg_n * 16 + int(c)] =
                        __float2half((g / (1.0f + expf(-g))) * u);
                }
            });
        }
    });
}

// Fused MoE Down Xe3 XMX Kernel (HALO_Q4, K=512, N=2048, 128x128 4x2 tile, 20 KB SLM + empty-row XMX skip!)
// Halves inter_pad_fp16 reads, reads expert weights ONCE (128-pair tasks), and skips XMX on zero-padded rows!
// Grid: dim3(2048 / 128, max_tasks), Block: 256 (16 subgroups of 16 -> 32x32/sg!)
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
        const int sg_m  = sg_id >> 2; // 0..3 -> 32 rows each (128 total)
        const int sg_n  = sg_id & 3;  // 0..3 -> 32 cols each (128 total)
        const int n0    = int(it.get_group(2)) * 128;
        const int m_base = sg_m * 32;
        const bool active_m = (m_base < cnt);

        constexpr int LD_S = 72; // Bank-conflict-free stride for K=64 (144 bytes, 16B-aligned)
        // Total SLM: sX(18.4KB) + sW(18.4KB) = 36.8 KB (3 WGs/XeCore in 128 KB!)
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
        const __half* x_base0 = (ld_row < cnt)      ? (inter_pad_fp16 + size_t(start + ld_row) * 512)      : nullptr;
        const __half* x_base1 = (ld_row + 64 < cnt) ? (inter_pad_fp16 + size_t(start + ld_row + 64) * 512) : nullptr;
        const uint8_t* w_row0 = W_down_exps + size_t(e) * exp_stride_dn + size_t(n0 + ld_row) * rb_dn;
        const uint8_t* w_row1 = W_down_exps + size_t(e) * exp_stride_dn + size_t(n0 + ld_row + 64) * rb_dn;

        for (int k64 = 0; k64 < 8; ++k64) { // K = 512 = 8 * 64 (HALF barriers, single-load weight dequant!)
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

            xmx_dequant_halo_q4_16<QMODE>(w_row0, 512, k64, ld_half, sW[ld_row]);
            xmx_dequant_halo_q4_16<QMODE>(w_row1, 512, k64, ld_half, sW[ld_row + 64]);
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
                    down_pad_fp16[size_t(start + rr) * 2048 + n0 + sg_n * 32 + int(c)] = __float2half(v);
                }
            });
            xmx_apply_coord(sg, acc1[mi], [&](float& v, size_t r, size_t c) {
                int rr = r_base + int(r);
                if (rr < cnt) {
                    down_pad_fp16[size_t(start + rr) * 2048 + n0 + sg_n * 32 + 16 + int(c)] = __float2half(v);
                }
            });
        }
    });
}

// ============================================================================
// 1b. Pre-Quantize [n_rows, K] -> group-64 INT8 (d_i8, d_d64, d_s64) ONCE per layer
//     Eliminates 8x (GU) and 32x (DN) redundant on-the-fly quantization inside MoE XMX!
//     Grid: dim3(K / 64, n_rows), Block: 16 (1 SIMD16 subgroup = 64 elements, 4 elems/lane)
// ============================================================================
template <typename SrcT>
inline void k_quantize_rows_i8_64(
    sycl::queue& q, dim3 grid, dim3 block,
    const SrcT* src, int8_t* dst_i8, float* dst_d, float* dst_s,
    int K, int n_rows)
{
    sycl_launch_sg16(q, grid, block, [=](sycl::nd_item<3> it) {
        auto sg = it.get_sub_group();
        const int g64  = int(it.get_group(2)); // 0 .. K/64 - 1
        const int row  = int(it.get_group(1)); // 0 .. n_rows - 1
        const int lane = int(sg.get_local_linear_id()); // 0..15 -> 4 contiguous elements
        if (row >= n_rows) return;
        const int ng64 = K >> 6;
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
        amax = sycl::reduce_over_group(sg, amax, sycl::maximum<float>());
        sum  = sycl::reduce_over_group(sg, sum,  sycl::plus<float>());
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        uint32_t b0 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v0 * inv_d))));
        uint32_t b1 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v1 * inv_d))));
        uint32_t b2 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v2 * inv_d))));
        uint32_t b3 = uint32_t(uint8_t(static_cast<int8_t>(sycl::rint(v3 * inv_d))));
        *reinterpret_cast<uint32_t*>(dst_i8 + base) = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24);
        if (lane == 0) {
            size_t sidx = size_t(row) * ng64 + g64;
            dst_d[sidx] = amax * (1.0f / 127.0f);
            dst_s[sidx] = sum;
        }
    });
}

// ============================================================================
// 1c. W4A8 INT8 Xe3 XMX DPAS (8x16x32, K=64 per barrier!) MoE Gate+Up & Down
//     - Consumes pre-quantized group-64 INT8 activations (ZERO per-tile quantization!)
//     - 2x Xe3 XMX TOPS vs FP16 DPAS, ZERO FP16 weight dequant, HALF the barriers!
// ============================================================================
inline void k_moe_gu_pair_xmx_i8(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_gate_exps, const uint8_t* W_up_exps,
    size_t rb_gu, size_t exp_stride_gu,
    const int8_t* X_i8, const float* X_d64, const float* X_s64,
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
        const int tid   = int(it.get_local_id(2));       // 0..255
        const int sg_id = int(sg.get_group_linear_id()); // 0..15
        const int sg_m  = sg_id >> 2;                    // 0..3 -> 32 rows each
        const int sg_n  = sg_id & 3;                     // 0..3 -> 16 cols each
        const int n0    = int(it.get_group(2)) * 64;

        constexpr int LD_I8 = 80; // 16B-aligned bank-conflict-free stride
        auto& sX   = *sycl::ext::oneapi::group_local_memory_for_overwrite<int8_t[128][LD_I8]>(it.get_group());
        auto& sWg  = *sycl::ext::oneapi::group_local_memory_for_overwrite<int8_t[64][LD_I8]>(it.get_group());
        auto& sWu  = *sycl::ext::oneapi::group_local_memory_for_overwrite<int8_t[64][LD_I8]>(it.get_group());
        auto& sXd  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(it.get_group());
        auto& sXs  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(it.get_group());
        auto& sWgd = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(it.get_group());
        auto& sWgm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(it.get_group());
        auto& sWud = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(it.get_group());
        auto& sWum = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(it.get_group());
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

        // X loader mapping: 2 threads per row (xr in 0..127, xh in 0..1 -> 32 int8 = 2x uint4 loads!)
        const int xr = tid >> 1;
        const int xh = tid & 1;
        const int tok_x = sTok[xr];
        const int8_t* x_base  = (tok_x >= 0) ? (X_i8  + size_t(tok_x) * 2048) : nullptr;
        const float*  xd_base = (tok_x >= 0) ? (X_d64 + size_t(tok_x) * 32)   : nullptr;
        const float*  xs_base = (tok_x >= 0) ? (X_s64 + size_t(tok_x) * 32)   : nullptr;

        // Weight unpacker mapping: 4 threads per row (ld_row in 0..63, ld_q in 0..3 -> 16 int8 weights/thread)
        const int ld_row = tid >> 2;
        const int ld_q   = tid & 3;
        const int w_subb = ld_q >> 1;
        const uint32_t w_sh = (ld_q & 1) ? 4u : 0u;
        const int w_dst_off = (w_subb << 5) + ((ld_q & 1) << 4);
        const uint8_t* wg_row = W_gate_exps + size_t(e) * exp_stride_gu + size_t(n0 + ld_row) * rb_gu;
        const uint8_t* wu_row = W_up_exps   + size_t(e) * exp_stride_gu + size_t(n0 + ld_row) * rb_gu;
        constexpr size_t SC_OFF = 64 * 16; // 1024 B

        for (int k64 = 0; k64 < 32; ++k64) { // K = 2048 = 32 * 64!
            // 1. Direct 2x 128b coalesced INT8 load into SLM (ZERO FP math!)
            int8_t* dx = &sX[xr][xh << 5];
            if (x_base) {
                const int8_t* sx = x_base + (k64 << 6) + (xh << 5);
                *reinterpret_cast<uint4*>(dx + 0)  = *reinterpret_cast<const uint4*>(sx + 0);
                *reinterpret_cast<uint4*>(dx + 16) = *reinterpret_cast<const uint4*>(sx + 16);
                if (xh == 0) { sXd[xr] = xd_base[k64]; sXs[xr] = xs_base[k64]; }
            } else {
                *reinterpret_cast<uint4*>(dx + 0)  = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(dx + 16) = uint4{0, 0, 0, 0};
                if (xh == 0) { sXd[xr] = 0.0f; sXs[xr] = 0.0f; }
            }

            // 2. Bitwise-only Q4 -> int8 unpack into SLM (ZERO FP math!)
            const int boff = ((k64 << 1) + w_subb) << 4;
            uint4 qg = *reinterpret_cast<const uint4*>(wg_row + boff);
            uint4 qu = *reinterpret_cast<const uint4*>(wu_row + boff);
            uint4 ug{ (qg.x >> w_sh) & 0x0F0F0F0Fu, (qg.y >> w_sh) & 0x0F0F0F0Fu,
                      (qg.z >> w_sh) & 0x0F0F0F0Fu, (qg.w >> w_sh) & 0x0F0F0F0Fu };
            uint4 uu{ (qu.x >> w_sh) & 0x0F0F0F0Fu, (qu.y >> w_sh) & 0x0F0F0F0Fu,
                      (qu.z >> w_sh) & 0x0F0F0F0Fu, (qu.w >> w_sh) & 0x0F0F0F0Fu };
            *reinterpret_cast<uint4*>(&sWg[ld_row][w_dst_off]) = ug;
            *reinterpret_cast<uint4*>(&sWu[ld_row][w_dst_off]) = uu;
            if (ld_q == 0) {
                float2 dmg = __half22float2(reinterpret_cast<const __half2*>(wg_row + SC_OFF)[k64]);
                float2 dmu = __half22float2(reinterpret_cast<const __half2*>(wu_row + SC_OFF)[k64]);
                sWgd[ld_row] = dmg.x; sWgm[ld_row] = dmg.y;
                sWud[ld_row] = dmu.x; sWum[ld_row] = dmu.y;
            }
            sycl::group_barrier(it.get_group());

            // 3. 2x INT8 XMX DPAS (K=32 each -> K=64 total) into int32 accumulators, 1 rescale!
            sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::b, 32, 16, sycl_m::layout::col_major> mBg0, mBu0, mBg1, mBu1;
            sycl_m::joint_matrix_load(sg, mBg0, xmx_local_ptr(&sWg[sg_n * 16][0]),  LD_I8);
            sycl_m::joint_matrix_load(sg, mBu0, xmx_local_ptr(&sWu[sg_n * 16][0]),  LD_I8);
            sycl_m::joint_matrix_load(sg, mBg1, xmx_local_ptr(&sWg[sg_n * 16][32]), LD_I8);
            sycl_m::joint_matrix_load(sg, mBu1, xmx_local_ptr(&sWu[sg_n * 16][32]), LD_I8);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r_base = sg_m * 32 + mi * 8;
                sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::a, 8, 32, sycl_m::layout::row_major> mA0, mA1;
                sycl_m::joint_matrix<sycl::sub_group, int32_t, sycl_m::use::accumulator, 8, 16> cg, cu;
                sycl_m::joint_matrix_fill(sg, cg, 0);
                sycl_m::joint_matrix_fill(sg, cu, 0);
                sycl_m::joint_matrix_load(sg, mA0, xmx_local_ptr(&sX[r_base][0]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mA1, xmx_local_ptr(&sX[r_base][32]), LD_I8);
                sycl_m::joint_matrix_mad(sg, cg, mA0, mBg0, cg);
                sycl_m::joint_matrix_mad(sg, cu, mA0, mBu0, cu);
                sycl_m::joint_matrix_mad(sg, cg, mA1, mBg1, cg);
                sycl_m::joint_matrix_mad(sg, cu, mA1, mBu1, cu);

                xmx_accum_i32_to_f32(sg, ag[mi], cg, [&](float& af, int32_t ci, size_t r, size_t c) {
                    int rr = r_base + int(r);
                    int cc = sg_n * 16 + int(c);
                    af += sWgd[cc] * sXd[rr] * float(ci) + sWgm[cc] * sXs[rr];
                });
                xmx_accum_i32_to_f32(sg, au[mi], cu, [&](float& af, int32_t ci, size_t r, size_t c) {
                    int rr = r_base + int(r);
                    int cc = sg_n * 16 + int(c);
                    af += sWud[cc] * sXd[rr] * float(ci) + sWum[cc] * sXs[rr];
                });
            }
            sycl::group_barrier(it.get_group());
        }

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

inline void k_moe_dn_xmx_i8(
    sycl::queue& q, dim3 grid, dim3 block,
    const uint8_t* W_down_exps, size_t rb_dn, size_t exp_stride_dn,
    const int8_t* inter_i8, const float* inter_d64, const float* inter_s64,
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

        constexpr int LD_I8 = 80;
        auto& sX  = *sycl::ext::oneapi::group_local_memory_for_overwrite<int8_t[128][LD_I8]>(it.get_group());
        auto& sW  = *sycl::ext::oneapi::group_local_memory_for_overwrite<int8_t[64][LD_I8]>(it.get_group());
        auto& sXd = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(it.get_group());
        auto& sXs = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[128]>(it.get_group());
        auto& sWd = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(it.get_group());
        auto& sWm = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[64]>(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> acc[4];
        #pragma unroll
        for (int mi = 0; mi < 4; ++mi) sycl_m::joint_matrix_fill(sg, acc[mi], 0.0f);

        const int xr = tid >> 1;
        const int xh = tid & 1;
        const int8_t* x_base  = (xr < cnt) ? (inter_i8  + size_t(start + xr) * 512) : nullptr;
        const float*  xd_base = (xr < cnt) ? (inter_d64 + size_t(start + xr) * 8)   : nullptr;
        const float*  xs_base = (xr < cnt) ? (inter_s64 + size_t(start + xr) * 8)   : nullptr;

        const int ld_row = tid >> 2;
        const int ld_q   = tid & 3;
        const int w_subb = ld_q >> 1;
        const uint32_t w_sh = (ld_q & 1) ? 4u : 0u;
        const int w_dst_off = (w_subb << 5) + ((ld_q & 1) << 4);
        const uint8_t* w_row_ptr = W_down_exps + size_t(e) * exp_stride_dn + size_t(n0 + ld_row) * rb_dn;
        constexpr size_t SC_OFF = 16 * 16; // 256 B

        for (int k64 = 0; k64 < 8; ++k64) { // K = 512 = 8 * 64!
            int8_t* dx = &sX[xr][xh << 5];
            if (x_base) {
                const int8_t* sx = x_base + (k64 << 6) + (xh << 5);
                *reinterpret_cast<uint4*>(dx + 0)  = *reinterpret_cast<const uint4*>(sx + 0);
                *reinterpret_cast<uint4*>(dx + 16) = *reinterpret_cast<const uint4*>(sx + 16);
                if (xh == 0) { sXd[xr] = xd_base[k64]; sXs[xr] = xs_base[k64]; }
            } else {
                *reinterpret_cast<uint4*>(dx + 0)  = uint4{0, 0, 0, 0};
                *reinterpret_cast<uint4*>(dx + 16) = uint4{0, 0, 0, 0};
                if (xh == 0) { sXd[xr] = 0.0f; sXs[xr] = 0.0f; }
            }

            const int boff = ((k64 << 1) + w_subb) << 4;
            uint4 qw = *reinterpret_cast<const uint4*>(w_row_ptr + boff);
            uint4 uw{ (qw.x >> w_sh) & 0x0F0F0F0Fu, (qw.y >> w_sh) & 0x0F0F0F0Fu,
                      (qw.z >> w_sh) & 0x0F0F0F0Fu, (qw.w >> w_sh) & 0x0F0F0F0Fu };
            *reinterpret_cast<uint4*>(&sW[ld_row][w_dst_off]) = uw;
            if (ld_q == 0) {
                float2 dm = __half22float2(reinterpret_cast<const __half2*>(w_row_ptr + SC_OFF)[k64]);
                sWd[ld_row] = dm.x; sWm[ld_row] = dm.y;
            }
            sycl::group_barrier(it.get_group());

            sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::b, 32, 16, sycl_m::layout::col_major> mB0, mB1;
            sycl_m::joint_matrix_load(sg, mB0, xmx_local_ptr(&sW[sg_n * 16][0]),  LD_I8);
            sycl_m::joint_matrix_load(sg, mB1, xmx_local_ptr(&sW[sg_n * 16][32]), LD_I8);

            #pragma unroll
            for (int mi = 0; mi < 4; ++mi) {
                const int r_base = sg_m * 32 + mi * 8;
                sycl_m::joint_matrix<sycl::sub_group, int8_t, sycl_m::use::a, 8, 32, sycl_m::layout::row_major> mA0, mA1;
                sycl_m::joint_matrix<sycl::sub_group, int32_t, sycl_m::use::accumulator, 8, 16> ci;
                sycl_m::joint_matrix_fill(sg, ci, 0);
                sycl_m::joint_matrix_load(sg, mA0, xmx_local_ptr(&sX[r_base][0]),  LD_I8);
                sycl_m::joint_matrix_load(sg, mA1, xmx_local_ptr(&sX[r_base][32]), LD_I8);
                sycl_m::joint_matrix_mad(sg, ci, mA0, mB0, ci);
                sycl_m::joint_matrix_mad(sg, ci, mA1, mB1, ci);

                xmx_accum_i32_to_f32(sg, acc[mi], ci, [&](float& af, int32_t c_val, size_t r, size_t c) {
                    int rr = r_base + int(r);
                    int cc = sg_n * 16 + int(c);
                    af += sWd[cc] * sXd[rr] * float(c_val) + sWm[cc] * sXs[rr];
                });
            }
            sycl::group_barrier(it.get_group());
        }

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
inline uint4 xmx_dequant_kv_q8_8(const int8_t* src8, float sc) {
    uint2 q;
    std::memcpy(&q, src8, 8);
    __half2 h[4];
    h[0] = __floats2half2_rn(float(int8_t(q.x & 0xFFu)) * sc,         float(int8_t((q.x >> 8)  & 0xFFu)) * sc);
    h[1] = __floats2half2_rn(float(int8_t((q.x >> 16) & 0xFFu)) * sc, float(int8_t((q.x >> 24) & 0xFFu)) * sc);
    h[2] = __floats2half2_rn(float(int8_t(q.y & 0xFFu)) * sc,         float(int8_t((q.y >> 8)  & 0xFFu)) * sc);
    h[3] = __floats2half2_rn(float(int8_t((q.y >> 16) & 0xFFu)) * sc, float(int8_t((q.y >> 24) & 0xFFu)) * sc);
    uint4 out;
    std::memcpy(&out, h, 16);
    return out;
}

// ============================================================================
// 2. Register-Resident Dense Xe3 XMX FlashAttention-2 (256T, 4 accO/sg, 0 spills!)
//    - 16 SIMD16 subgroups (4 q_grp x 4 d_qtr -> 64 dims/sg = ONLY 4 accO tiles!)
//    - Reuses sKV[32][264] for K then V (43.8 KB SLM vs 56.7 KB, ZERO extra barriers!)
//    - 2x faster QK^T (split-K across d_qtr), 2x faster PV, 2x faster Q/K/V loads!
// ============================================================================
template <bool KV_Q8 = false, typename OT = float>
inline void k_qsa_flash2_xmx(
    sycl::queue& q, dim3 grid, dim3 block,
    const float* Q_in, const float* attn_gate,
    const void* K_cache_v, const void* V_cache_v,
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
        const int tid     = int(it.get_local_id(2));       // 0..255
        const int sg_id   = int(sg.get_group_linear_id()); // 0..15
        const int q_grp   = sg_id >> 2;                    // 0..3 -> 8 Q rows each (32 total)
        const int d_qtr   = sg_id & 3;                     // 0..3 -> 64 output dims each (256 total)
        const int kv_half = d_qtr >> 1;                    // 0..1 -> KV cols 0..15 or 16..31 in QK^T
        const int dk_half = d_qtr & 1;                     // 0..1 -> dk 0..127 or 128..255 in QK^T
        const int lane    = int(sg.get_local_linear_id()); // 0..15
        const int q0      = int(it.get_group(2)) * 32;
        const int h       = int(it.get_group(1));          // 0..15
        const int hkv     = h >> 3;                        // 0..1

        constexpr int LD_D = 264; // Bank-conflict-free stride (528B, 16B-aligned)
        auto& sQ  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[32][LD_D]>(it.get_group());
        auto& sKV = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[32][LD_D]>(it.get_group());
        auto& sS  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[2][32][32]>(it.get_group());
        auto& sP  = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[32][32]>(it.get_group());

        // Cooperative vectorized load Q[32, 256] FP32 -> sQ FP16 (256 threads x 8 float4 = 32*256!)
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int idx4 = tid + i * 256; // 0..2047
            const int qr = idx4 >> 6;       // 0..31
            const int d4 = (idx4 & 63) << 2;
            const int qt = q0 + qr;
            if (qt < T) {
                const float4 fq = *reinterpret_cast<const float4*>(Q_in + (size_t(qt) * 16 + h) * 256 + d4);
                __half2 h01 = __floats2half2_rn(fq.x, fq.y);
                __half2 h23 = __floats2half2_rn(fq.z, fq.w);
                uint2 u{ sycl::bit_cast<uint32_t>(h01), sycl::bit_cast<uint32_t>(h23) };
                *reinterpret_cast<uint2*>(&sQ[qr][d4]) = u;
            } else {
                *reinterpret_cast<uint2*>(&sQ[qr][d4]) = uint2{0, 0};
            }
        }
        sycl::group_barrier(it.get_group());

        // Only 4 register-resident XMX accumulators per subgroup -> ZERO GRF spilling!
        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> accO[4];
        #pragma unroll
        for (int di = 0; di < 4; ++di) sycl_m::joint_matrix_fill(sg, accO[di], 0.0f);

        float m_row[8], l_row[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

        const int q_max_pos = pos0 + min(q0 + 31, T - 1);
        const int kv_limit  = q_max_pos + 1;
        const int qr0       = q_grp * 8;
        const int d_base    = d_qtr * 64;
        const int kv_col    = kv_half * 16;
        const int dk_beg    = dk_half * 128;
        constexpr float ATTN_SCALE = 0.0625f;

        for (int kv0 = 0; kv0 < kv_limit; kv0 += 32) {
            // 1. Cooperative load K[32, 256] into sKV (256 threads x 4 uint4 = 32*256 halfs!)
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 256;
                const int kr = idx >> 5;
                const int d8 = (idx & 31) << 3;
                const int kp = kv0 + kr;
                if (kp < kv_limit) {
                    const size_t hidx = size_t(kp) * 2 + hkv;
                    const size_t off  = hidx * 256 + d8;
                    if constexpr (KV_Q8) {
                        *reinterpret_cast<uint4*>(&sKV[kr][d8]) = xmx_dequant_kv_q8_8(K_q8 + off, __half2float(K_scales[hidx * 8 + (d8 >> 5)]));
                    } else {
                        *reinterpret_cast<uint4*>(&sKV[kr][d8]) = *reinterpret_cast<const uint4*>(K_cache + off);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sKV[kr][d8]) = uint4{0, 0, 0, 0};
                }
            }
            sycl::group_barrier(it.get_group());

            // 2. Cooperative split-K QK^T: 4 subgroups cover 32 KV cols x 256 D in 8 DPAS calls/sg!
            sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> sc;
            sycl_m::joint_matrix_fill(sg, sc, 0.0f);
            #pragma unroll
            for (int dk = 0; dk < 128; dk += 16) {
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mQ;
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::col_major> mK;
                sycl_m::joint_matrix_load(sg, mQ, xmx_local_ptr(&sQ[qr0][dk_beg + dk]),     LD_D);
                sycl_m::joint_matrix_load(sg, mK, xmx_local_ptr(&sKV[kv_col][dk_beg + dk]), LD_D);
                sycl_m::joint_matrix_mad(sg, sc, mQ, mK, sc);
            }
            sycl_m::joint_matrix_store(sg, sc, xmx_local_ptr(&sS[dk_half][qr0][kv_col]), 32, sycl_m::layout::row_major);
            sycl::group_barrier(it.get_group());

            // 3. Online causal softmax over 32 KV columns + overlapped cooperative load of V into sKV!
            float alpha_row[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                const int qt = q0 + qr0 + r;
                const int q_pos = pos0 + qt;
                const int k0 = kv0 + lane;
                const int k1 = kv0 + lane + 16;
                const float v0 = (qt < T && k0 <= q_pos) ? ((sS[0][qr0 + r][lane]      + sS[1][qr0 + r][lane])      * ATTN_SCALE) : -1e30f;
                const float v1 = (qt < T && k1 <= q_pos) ? ((sS[0][qr0 + r][lane + 16] + sS[1][qr0 + r][lane + 16]) * ATTN_SCALE) : -1e30f;
                const float rmax = sycl::reduce_over_group(sg, fmaxf(v0, v1), sycl::maximum<float>());
                const float m_old = m_row[r];
                const float m_new = fmaxf(m_old, rmax);
                const float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
                const float p0 = (qt < T && k0 <= q_pos) ? expf(v0 - m_new) : 0.0f;
                const float p1 = (qt < T && k1 <= q_pos) ? expf(v1 - m_new) : 0.0f;
                const float psum = sycl::reduce_over_group(sg, p0 + p1, sycl::plus<float>());
                m_row[r] = m_new;
                l_row[r] = l_row[r] * alpha + psum;
                alpha_row[r] = alpha;
                if (d_qtr == 0) {
                    sP[qr0 + r][lane]      = __float2half(p0);
                    sP[qr0 + r][lane + 16] = __float2half(p1);
                }
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int idx = tid + i * 256;
                const int kr = idx >> 5;
                const int d8 = (idx & 31) << 3;
                const int kp = kv0 + kr;
                if (kp < kv_limit) {
                    const size_t hidx = size_t(kp) * 2 + hkv;
                    const size_t off  = hidx * 256 + d8;
                    if constexpr (KV_Q8) {
                        *reinterpret_cast<uint4*>(&sKV[kr][d8]) = xmx_dequant_kv_q8_8(V_q8 + off, __half2float(V_scales[hidx * 8 + (d8 >> 5)]));
                    } else {
                        *reinterpret_cast<uint4*>(&sKV[kr][d8]) = *reinterpret_cast<const uint4*>(V_cache + off);
                    }
                } else {
                    *reinterpret_cast<uint4*>(&sKV[kr][d8]) = uint4{0, 0, 0, 0};
                }
            }
            sycl::group_barrier(it.get_group());

            // 4. Register-resident O[8, 64] = alpha * O + P[8, 32] @ V[32, 64] (4 di iters/sg!)
            sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mP0, mP1;
            sycl_m::joint_matrix_load(sg, mP0, xmx_local_ptr(&sP[qr0][0]),  32);
            sycl_m::joint_matrix_load(sg, mP1, xmx_local_ptr(&sP[qr0][16]), 32);
            #pragma unroll
            for (int di = 0; di < 4; ++di) {
                xmx_apply_coord(sg, accO[di], [&](float& x, size_t r, size_t /*c*/) {
                    x *= alpha_row[r];
                });
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::row_major> mV0, mV1;
                sycl_m::joint_matrix_load(sg, mV0, xmx_local_ptr(&sKV[0][d_base + di * 16]),  LD_D);
                sycl_m::joint_matrix_load(sg, mV1, xmx_local_ptr(&sKV[16][d_base + di * 16]), LD_D);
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
        for (int di = 0; di < 4; ++di) {
            xmx_apply_coord(sg, accO[di], [&](float& v, size_t r, size_t c) {
                int qt = q0 + qr0 + int(r);
                if (qt < T) {
                    const int d = d_base + di * 16 + int(c);
                    const size_t off = (size_t(qt) * 16 + h) * 256 + d;
                    const float gv = qfull_fp16 ? __half2float(qfull_fp16[(size_t(qt) * 16 + h) * 512 + 256 + d]) : attn_gate[off];
                    const float ov = v * inv_l[r] * (1.0f / (1.0f + expf(-gv)));
                    if constexpr (std::is_same_v<OT, __half>) O_out[off] = __float2half_rn(ov);
                    else                                      O_out[off] = ov;
                }
            });
        }
    });
}

// ============================================================================
// 3. Compact-SLM Cooperative Sparse GQA-8 Xe3 XMX FlashAttention-2 (23.3 KB SLM!)
//    - Grid: dim3(2, T), Block: 64 (4 subgroups of 16 cooperate across D=256 -> 64 dims/sg!)
//    - Shared sK[16][264] (8.4KB) + sV[16][264] (8.4KB) + sQ[8][264] (4.2KB) + sS_part[4][8][16] (2KB) + sP[8][16] (0.25KB)
//    - ZERO sO SLM, ZERO final 4-way merge, only 4 accO tiles/sg (4x lower GRF pressure, 4-5 WGs/Xe-core!)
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
        auto& sQ      = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[8][LD_D]>(it.get_group());
        auto& sK      = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[16][LD_D]>(it.get_group());
        auto& sV      = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[16][LD_D]>(it.get_group());
        auto& sS_part = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[4][8][16]>(it.get_group());
        auto& sP      = *sycl::ext::oneapi::group_local_memory_for_overwrite<__half[8][16]>(it.get_group());
        auto& sAlpha  = *sycl::ext::oneapi::group_local_memory_for_overwrite<float[8]>(it.get_group());

        for (int idx = tid; idx < 8 * 256; idx += 64) {
            sQ[idx >> 8][idx & 255] = __float2half(Q_in[(size_t(qt) * 16 + h0 + (idx >> 8)) * 256 + (idx & 255)]);
        }
        sycl::group_barrier(it.get_group());

        sycl_m::joint_matrix<sycl::sub_group, float, sycl_m::use::accumulator, 8, 16> accO[4];
        #pragma unroll
        for (int di = 0; di < 4; ++di) sycl_m::joint_matrix_fill(sg, accO[di], 0.0f);

        float m_row[8], l_row[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) { m_row[r] = -1e30f; l_row[r] = 0.0f; }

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
                // All 4 subgroups load 4 KV rows each in parallel (4x faster global load!)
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
                            *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 0]) = xmx_dequant_kv_q8_8(K_q8 + base_off + lane * 16 + 0, ks);
                            *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 8]) = xmx_dequant_kv_q8_8(K_q8 + base_off + lane * 16 + 8, ks);
                            *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 0]) = xmx_dequant_kv_q8_8(V_q8 + base_off + lane * 16 + 0, vs);
                            *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 8]) = xmx_dequant_kv_q8_8(V_q8 + base_off + lane * 16 + 8, vs);
                        } else {
                            *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 8);
                            *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 8);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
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
                            *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 0]) = xmx_dequant_kv_q8_8(K_q8 + base_off + lane * 16 + 0, ks);
                            *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 8]) = xmx_dequant_kv_q8_8(K_q8 + base_off + lane * 16 + 8, ks);
                            *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 0]) = xmx_dequant_kv_q8_8(V_q8 + base_off + lane * 16 + 0, vs);
                            *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 8]) = xmx_dequant_kv_q8_8(V_q8 + base_off + lane * 16 + 8, vs);
                        } else {
                            *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(K_cache + base_off + lane * 16 + 8);
                            *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 0]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 0);
                            *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 8]) = *reinterpret_cast<const uint4*>(V_cache + base_off + lane * 16 + 8);
                        }
                    } else {
                        *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sK[kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 0]) = uint4{0, 0, 0, 0};
                        *reinterpret_cast<uint4*>(&sV[kr][lane * 16 + 8]) = uint4{0, 0, 0, 0};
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
                sycl_m::joint_matrix_load(sg, mK, xmx_local_ptr(&sK[0][d_base + dk]), LD_D);
                sycl_m::joint_matrix_mad(sg, sc, mQ, mK, sc);
            }
            sycl_m::joint_matrix_store(sg, sc, xmx_local_ptr(&sS_part[sg_id][0][0]), 16, sycl_m::layout::row_major);
            sycl::group_barrier(it.get_group());

            // Online softmax across 8 heads (all 4 subgroups compute identical m/l/alpha; sg 0 writes sP)
            float alpha_row[8];
            #pragma unroll
            for (int r = 0; r < 8; ++r) {
                float s_tot = sS_part[0][r][lane] + sS_part[1][r][lane] + sS_part[2][r][lane] + sS_part[3][r][lane];
                float v = ok_lane ? (s_tot * ATTN_SCALE) : -1e30f;
                float rmax = sycl::reduce_over_group(sg, v, sycl::maximum<float>());
                float m_old = m_row[r];
                float m_new = fmaxf(m_old, rmax);
                float alpha = (m_old > -1e29f) ? expf(m_old - m_new) : 0.0f;
                float p = ok_lane ? expf(v - m_new) : 0.0f;
                float psum = sycl::reduce_over_group(sg, p, sycl::plus<float>());
                m_row[r] = m_new;
                l_row[r] = l_row[r] * alpha + psum;
                alpha_row[r] = alpha;
                if (sg_id == 0) sP[r][lane] = __float2half(p);
            }
            sycl::group_barrier(it.get_group());

            // Cooperative PV: each subgroup updates its 4 accO tiles (64 D-dims, 100% register-resident!)
            sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::a, 8, 16, sycl_m::layout::row_major> mP;
            sycl_m::joint_matrix_load(sg, mP, xmx_local_ptr(&sP[0][0]), 16);
            #pragma unroll
            for (int di = 0; di < 4; ++di) {
                xmx_apply_coord(sg, accO[di], [&](float& x, size_t r, size_t /*c*/) {
                    x *= alpha_row[r];
                });
                sycl_m::joint_matrix<sycl::sub_group, __half, sycl_m::use::b, 16, 16, sycl_m::layout::row_major> mV;
                sycl_m::joint_matrix_load(sg, mV, xmx_local_ptr(&sV[0][d_base + di * 16]), LD_D);
                sycl_m::joint_matrix_mad(sg, accO[di], mP, mV, accO[di]);
            }
            sycl::group_barrier(it.get_group());
        }

        // Direct register-only epilogue: normalize + sigmoid gate -> global O_out (ZERO sO SLM!)
        float inv_l[8];
        #pragma unroll
        for (int r = 0; r < 8; ++r) inv_l[r] = (l_row[r] > 0.0f) ? (1.0f / l_row[r]) : 0.0f;
        #pragma unroll
        for (int di = 0; di < 4; ++di) {
            xmx_apply_coord(sg, accO[di], [&](float& v, size_t r, size_t c) {
                const int d = d_base + di * 16 + int(c);
                const size_t out_off = (size_t(qt) * 16 + h0 + r) * 256 + d;
                const float gv = qfull_fp16 ? __half2float(qfull_fp16[(size_t(qt) * 16 + h0 + r) * 512 + 256 + d]) : attn_gate[out_off];
                const float ov = v * inv_l[r] * (1.0f / (1.0f + expf(-gv)));
                if constexpr (std::is_same_v<OT, __half>) O_out[out_off] = __float2half_rn(ov);
                else                                      O_out[out_off] = ov;
            });
        }
        (void)sAlpha;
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

} // namespace halo
