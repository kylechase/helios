#pragma once
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "npu_device.hpp"
#include "npu_pool.hpp"

namespace halo::npu {

// ============================================================================
// Shared Pipelined XDNA2 ATB (BF16 x BFP16ebs8) & Legacy BF16 GEMM Engine
//
// Key insights measured on Strix Halo (RyzenAI-npu5, aie2p, 4x8 = 32 cores):
//  1. Asymmetric Tile Buffering (ATB, m=128 k=64 n=128, rho=4, B=bfp16ebs8)
//     hits 20.8 TFLOPS (1024x3072x3072 in 0.931 ms, cos=0.999975) and
//     10.6 TFLOPS (1024x1024x1024 in 0.203 ms, cos=0.999959) while cutting
//     NPU weight RAM by 44% (1.125 bytes/weight vs 2.0 bytes/weight).
//  2. Small-M (M <= 32 for 1024-tile, M <= 64 for 3072-tile) runs directly on
//     Zen 5 AVX-512 _mm512_dpbf16_ps reading the exact same ATB bfp16ebs8 BOs
//     (ZERO extra RAM, ZERO XRT launch floor -> ~10 ms embed_short!).
//  3. Slightly-over-bucket tails (e.g. M=520 = 512+8, FLUX2 M=1088 = 1024+64)
//     run concurrently on Zen 5 AVX-512 WHILE XDNA2 executes the main M_tile
//     rows -> ZERO hw_context switches and ~0 ms added tail latency!
// ============================================================================
struct Xdna1024Engine {
    static constexpr int TILE = 1024;
    static constexpr int TILE_3072 = 3072;
    static constexpr int PIPE_SLOTS = 16;
    static constexpr int MAX_INFLIGHT = 8;
    static constexpr int PIPE_SLOTS_3072 = 10;
    static constexpr int MAX_INFLIGHT_3072 = 9;

    NpuDevice* dev = nullptr;
    std::string kernels_dir;
    bool prefer_npu = true;
    uint64_t npu_dispatches = 0;
    uint64_t cpu_dispatches = 0;

    // Optional fine-grained profiler (enabled via HELIOS_NPU_PROFILE=1 or legacy HALO_NPU_PROFILE=1)
    bool profile_enabled = (std::getenv("HELIOS_NPU_PROFILE") != nullptr && std::getenv("HELIOS_NPU_PROFILE")[0] == '1')
                        || (std::getenv("HALO_NPU_PROFILE") != nullptr && std::getenv("HALO_NPU_PROFILE")[0] == '1');
    double prof_pack_a_ms = 0.0;
    double prof_sync_a_ms = 0.0;
    double prof_xrt_wait_ms = 0.0;
    double prof_sync_c_ms = 0.0;
    double prof_unpack_c_ms = 0.0;
    uint64_t prof_tiles = 0;
    int prof_last_bucket = 0;

    void reset_profile() {
        prof_pack_a_ms = prof_sync_a_ms = prof_xrt_wait_ms = prof_sync_c_ms = prof_unpack_c_ms = 0.0;
        prof_tiles = 0;
        prof_last_bucket = 0;
    }

#ifdef HALO_USE_XRT
    static constexpr int A_SLOTS = 4; // cross-K-block bo_a ring (eliminates drains on O-proj & Down-proj!)

    struct BucketKernel {
        int tile_dim = TILE;
        int M_tile = 0;
        bool is_atb = false;
        int pipe_slots = PIPE_SLOTS;
        int max_inflight = MAX_INFLIGHT;
        int dirty_m[A_SLOTS] = {};
        xrt::hw_context ctx;
        xrt::kernel krn;
        xrt::bo bo_instr;
        std::vector<xrt::bo> bo_a;   // [A_SLOTS], each M_tile x tile_dim BF16
        std::vector<xrt::bo> bo_c;   // [pipe_slots], each M_tile x tile_dim BF16
        std::vector<xrt::run> runs;  // [pipe_slots]
        size_t n_instr = 0;
        bool valid = false;
    };
    std::unordered_map<uint64_t, std::unique_ptr<BucketKernel>> buckets;

    struct PinnedMatrix {
        int N = 0;       // logical output cols
        int K = 0;       // logical input cols
        int kb = 0;      // ceil(K / tile_dim)
        int nb = 0;      // ceil(N / tile_dim)
        int tile_dim = TILE;
        bool is_atb = false;
        std::vector<xrt::bo> tiles;          // [kb * nb]
        std::vector<const uint8_t*> tile_ptrs; // cached host pointers (read-only after pin)
    };

    static uint64_t bucket_key(int tile_dim, int M_tile, bool is_atb) {
        return (uint64_t(tile_dim) << 32) | (uint64_t(M_tile) << 1) | uint64_t(is_atb ? 1u : 0u);
    }

    bool has_atb_kernel(int tile_dim, int M_tile) const {
        std::string base = kernels_dir + "/gemm_atb_" + std::to_string(M_tile)
                         + "x" + std::to_string(tile_dim) + "x" + std::to_string(tile_dim);
        return std::filesystem::exists(base + ".xclbin") && std::filesystem::exists(base + ".insts.bin");
    }

    BucketKernel* get_bucket_ex(int tile_dim, int M_tile, bool is_atb) {
        if (!dev || !dev->info.open_ok || !dev->xrt_dev || dev->breaker.is_open()) return nullptr;
        uint64_t key = bucket_key(tile_dim, M_tile, is_atb);
        auto it = buckets.find(key);
        if (it != buckets.end()) return it->second && it->second->valid ? it->second.get() : nullptr;

        std::string prefix = is_atb ? "/gemm_atb_" : "/gemm_bf16_";
        std::string base = kernels_dir + prefix + std::to_string(M_tile)
                         + "x" + std::to_string(tile_dim) + "x" + std::to_string(tile_dim);
        std::string xcl_path = base + ".xclbin";
        std::string ins_path = base + ".insts.bin";
        if (!std::filesystem::exists(xcl_path) || !std::filesystem::exists(ins_path)) {
            buckets[key] = nullptr;
            return nullptr;
        }
        auto insts = NpuDevice::load_insts_bin(ins_path);
        if (insts.empty()) { buckets[key] = nullptr; return nullptr; }
        try {
            auto bk = std::make_unique<BucketKernel>();
            bk->tile_dim = tile_dim;
            bk->M_tile = M_tile;
            bk->is_atb = is_atb;
            bk->pipe_slots   = (tile_dim >= TILE_3072) ? PIPE_SLOTS_3072 : PIPE_SLOTS;
            bk->max_inflight = (tile_dim >= TILE_3072) ? MAX_INFLIGHT_3072 : MAX_INFLIGHT;

            xrt::xclbin xcl(xcl_path);
            auto uuid = dev->xrt_dev->register_xclbin(xcl);
            bk->ctx = xrt::hw_context(*dev->xrt_dev, uuid);
            bk->krn = xrt::kernel(bk->ctx, "MLIR_AIE");
            bk->n_instr = insts.size();
            bk->bo_instr = xrt::bo(*dev->xrt_dev, insts.size() * sizeof(uint32_t), XCL_BO_FLAGS_CACHEABLE, bk->krn.group_id(1));
            std::memcpy(bk->bo_instr.map<void*>(), insts.data(), insts.size() * sizeof(uint32_t));
            bk->bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            bk->bo_a.reserve(A_SLOTS);
            for (int a = 0; a < A_SLOTS; ++a) {
                bk->bo_a.emplace_back(*dev->xrt_dev, size_t(M_tile) * tile_dim * sizeof(uint16_t), XRT_BO_FLAGS_HOST_ONLY, bk->krn.group_id(3));
                std::memset(bk->bo_a[a].map<void*>(), 0, size_t(M_tile) * tile_dim * sizeof(uint16_t));
                bk->bo_a[a].sync(XCL_BO_SYNC_BO_TO_DEVICE);
                bk->dirty_m[a] = 0;
            }

            bk->bo_c.reserve(static_cast<size_t>(bk->pipe_slots));
            bk->runs.reserve(static_cast<size_t>(bk->pipe_slots));
            for (int s = 0; s < bk->pipe_slots; ++s) {
                bk->bo_c.emplace_back(*dev->xrt_dev, size_t(M_tile) * tile_dim * sizeof(uint16_t), XRT_BO_FLAGS_HOST_ONLY, bk->krn.group_id(5));
                bk->runs.emplace_back(bk->krn);
                bk->runs[s].set_arg(0, 3u);
                bk->runs[s].set_arg(1, bk->bo_instr);
                bk->runs[s].set_arg(2, uint32_t(bk->n_instr));
                bk->runs[s].set_arg(3, bk->bo_a[0]);
                bk->runs[s].set_arg(5, bk->bo_c[s]);
            }
            bk->valid = true;
            BucketKernel* ptr = bk.get();
            buckets[key] = std::move(bk);
            fprintf(stderr, "[helios-npu] Shared pipelined XDNA2 %s context ready: %dx%dx%d (%d pipe slots)\n",
                    is_atb ? "ATB-BFP16" : "BF16", M_tile, tile_dim, tile_dim, ptr->pipe_slots);
            return ptr;
        } catch (const std::exception& e) {
            fprintf(stderr, "[helios-npu] Failed to init shared %s %dx%dx%d context: %s\n",
                    is_atb ? "ATB" : "BF16", M_tile, tile_dim, tile_dim, e.what());
            buckets[key] = nullptr;
            return nullptr;
        }
    }

    BucketKernel* get_bucket(int M_tile) {
        return get_bucket_ex(TILE, M_tile, false);
    }

    // Pin any [N, K] row-major BF16 weight matrix as tiled XRT BOs.
    // Auto-selects ATB BFP16ebs8 (44% smaller RAM, 20.8 TFLOPS on 3072 / 10.6 TFLOPS on 1024)
    // whenever the corresponding ATB kernel is present, falling back to legacy BF16 otherwise.
    std::unique_ptr<PinnedMatrix> pin_weight_padded(const std::vector<uint16_t>& w_nk, int N, int K,
                                                    bool prefer_tile3072 = false) {
        int tile_dim = TILE;
        bool use_atb = false;
        BucketKernel* bk = nullptr;

        if (prefer_tile3072 && (N % TILE_3072 == 0) && (K % TILE_3072 == 0) && has_atb_kernel(TILE_3072, 1024)) {
            bk = get_bucket_ex(TILE_3072, 1024, true);
            if (bk) { tile_dim = TILE_3072; use_atb = true; }
        }
        if (!bk && has_atb_kernel(TILE, 512)) {
            bk = get_bucket_ex(TILE, 512, true);
            if (bk) { tile_dim = TILE; use_atb = true; }
        }
        if (!bk) {
            bk = get_bucket_ex(TILE, 64, false);
            if (!bk) bk = get_bucket_ex(TILE, 256, false);
            if (!bk) bk = get_bucket_ex(TILE, 128, false);
            if (!bk) return nullptr;
        }

        auto pm = std::make_unique<PinnedMatrix>();
        pm->N = N; pm->K = K;
        pm->tile_dim = tile_dim;
        pm->is_atb = use_atb;
        pm->kb = (K + tile_dim - 1) / tile_dim;
        pm->nb = (N + tile_dim - 1) / tile_dim;
        pm->tiles.reserve(size_t(pm->kb) * pm->nb);
        pm->tile_ptrs.reserve(size_t(pm->kb) * pm->nb);

        const size_t tile_bytes = use_atb
            ? (size_t(tile_dim) * tile_dim * 9u / 8u)
            : (size_t(tile_dim) * tile_dim * sizeof(uint16_t));

        for (int ki = 0; ki < pm->kb; ++ki) {
            int k0 = ki * tile_dim;
            int k_valid = std::min(tile_dim, K - k0);
            for (int ni = 0; ni < pm->nb; ++ni) {
                int n0 = ni * tile_dim;
                int n_valid = std::min(tile_dim, N - n0);
                xrt::bo bo(*dev->xrt_dev, tile_bytes, XRT_BO_FLAGS_HOST_ONLY, bk->krn.group_id(4));
                if (use_atb) {
                    auto* dst = bo.map<uint8_t*>();
                    pack_bfp16ebs8_atb_tile(w_nk.data(), N, K, n0, k0, tile_dim, dst);
                    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                    pm->tile_ptrs.push_back(dst);
                } else {
                    auto* dst = bo.map<uint16_t*>();
                    if (k_valid < tile_dim || n_valid < tile_dim) std::memset(dst, 0, tile_bytes);
                    for (int n = 0; n < n_valid; ++n) {
                        const uint16_t* src_row = w_nk.data() + size_t(n0 + n) * K + k0;
                        for (int k = 0; k < k_valid; ++k) dst[size_t(k) * tile_dim + n] = src_row[k];
                    }
                    bo.sync(XCL_BO_SYNC_BO_TO_DEVICE);
                    pm->tile_ptrs.push_back(reinterpret_cast<const uint8_t*>(dst));
                }
                pm->tiles.push_back(std::move(bo));
            }
        }
        return pm;
    }

    // Helper: run pure Zen 5 AVX-512 _mm512_dpbf16_ps directly on ATB PinnedMatrix BOs (ZERO extra RAM!)
    bool gemm_atb_cpu_only(const float* A, int M, int K,
                           const std::vector<std::pair<PinnedMatrix*, float*>>& outs,
                           bool accum_out = false) {
        if (outs.empty()) return false;
        const int tile_dim = outs[0].first->tile_dim;
        const int kb = (K + tile_dim - 1) / tile_dim;

        std::vector<uint16_t> a_bf16(size_t(M) * tile_dim);
        std::vector<AtbCpuTileTask> cpu_tasks;
        cpu_tasks.reserve(16);

        for (int ki = 0; ki < kb; ++ki) {
            int k0 = ki * tile_dim;
            int k_valid = std::min(tile_dim, K - k0);
            for (int m = 0; m < M; ++m) {
                uint16_t* dst = a_bf16.data() + size_t(m) * tile_dim;
                fp32_to_bf16_vec(A + size_t(m) * K + k0, dst, k_valid);
                if (k_valid < tile_dim) std::memset(dst + k_valid, 0, size_t(tile_dim - k_valid) * sizeof(uint16_t));
            }
            cpu_tasks.clear();
            for (const auto& o : outs) {
                for (int ni = 0; ni < o.first->nb; ++ni) {
                    int n0 = ni * tile_dim;
                    int n_valid = std::min(tile_dim, o.first->N - n0);
                    cpu_tasks.push_back({
                        o.first->tile_ptrs[size_t(ki) * o.first->nb + ni],
                        o.second, o.first->N, n0, n_valid
                    });
                }
            }
            gemm_cpu_bfp16_atb_tasks(a_bf16.data(), M, tile_dim, cpu_tasks.data(), int(cpu_tasks.size()), accum_out || (ki > 0));
            cpu_dispatches += cpu_tasks.size();
        }
        return true;
    }

    // Async-pipelined multi-output GEMM with heterogeneous XDNA2 ATB + Zen 5 AVX-512 small-M & overlapped tail!
    bool gemm_pipelined_multi(const float* A, int M, int K,
                              const std::vector<std::pair<PinnedMatrix*, float*>>& outs,
                              bool accum_out = false) {
        if (!prefer_npu || outs.empty()) return false;
        const int tile_dim = outs[0].first ? outs[0].first->tile_dim : TILE;
        const bool is_atb  = outs[0].first ? outs[0].first->is_atb : false;
        for (const auto& o : outs) {
            if (!o.first || o.first->K != K || o.first->tile_dim != tile_dim || o.first->is_atb != is_atb) return false;
        }

        // Fast small-M Zen 5 AVX-512 path directly on ATB bfp16ebs8 BOs (also serves as fault fallback!)
        if (is_atb) {
            const int cpu_thresh = (tile_dim >= TILE_3072) ? 64 : 32;
            if (M <= cpu_thresh || !dev || !dev->info.open_ok || dev->breaker.is_open()) {
                return gemm_atb_cpu_only(A, M, K, outs, accum_out);
            }
        } else if (!dev || !dev->info.open_ok || dev->breaker.is_open()) {
            return false;
        }

        // Select optimal M bucket:
        // On 1024-tile ATB, 16 Zen 5 cores compute up to 160 tail rows concurrently in < 0.157ms/tile,
        // so M <= 672 uses 512 NPU + up to 160 overlapped CPU (zero hw_context switch & 20ms faster!).
        const int max_tail = (tile_dim >= TILE_3072) ? 64 : 160;
        BucketKernel* bk = nullptr;
        if (is_atb) {
            int m_bucket = (M <= 512 + max_tail) ? 512 : 1024;
            bk = get_bucket_ex(tile_dim, m_bucket, true);
            if (!bk && m_bucket == 1024) bk = get_bucket_ex(tile_dim, 512, true);
            if (!bk && m_bucket == 512)  bk = get_bucket_ex(tile_dim, 1024, true);
            if (!bk) return gemm_atb_cpu_only(A, M, K, outs, accum_out);
        } else {
            int m_bucket = (M <= 64) ? 64 : ((M <= 128) ? 128 : ((M <= 256) ? 256 : 512));
            bk = get_bucket_ex(TILE, m_bucket, false);
            if (!bk && m_bucket == 512) bk = get_bucket_ex(TILE, 256, false);
            if (!bk && m_bucket == 128) bk = get_bucket_ex(TILE, 256, false);
            if (!bk && m_bucket == 64)  bk = get_bucket_ex(TILE, 256, false);
            if (!bk && m_bucket == 256) bk = get_bucket_ex(TILE, 128, false);
            if (!bk) return false;
        }

        // Heterogeneous tail overlap: when ATB M slightly exceeds an exact multiple of M_tile
        // (e.g. embed_med 650 = 512 + 138, FLUX2 SingleBlock 1088 = 1024 + 64), run the tail
        // rows on Zen 5 AVX-512 CONCURRENTLY while XDNA2 executes the last NPU M_tile wave!
        int tail_m = 0;
        int npu_m = M;
        if (is_atb && M > bk->M_tile) {
            int rem = M % bk->M_tile;
            if (rem > 0 && rem <= max_tail) {
                tail_m = rem;
                npu_m = M - tail_m;
            }
        }

        const int kb = (K + tile_dim - 1) / tile_dim;
        const bool prof = profile_enabled;
        if (prof) prof_last_bucket = bk->M_tile;
        auto now_us = []() { return std::chrono::steady_clock::now(); };
        auto ms_since = [](std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        struct TaskRef { PinnedMatrix* pm; float* C; int ki; int a_slot; int ni; int slot; };
        std::vector<TaskRef> tasks;
        tasks.reserve(64);

        std::vector<uint16_t> a_tail_bf16;
        std::vector<AtbCpuTileTask> tail_cpu_tasks;
        if (tail_m > 0) {
            a_tail_bf16.resize(size_t(A_SLOTS) * tail_m * tile_dim);
            tail_cpu_tasks.reserve(64);
        }

        auto pack_and_sync_a = [&](int m0, int m_cur, int ki, int a_slot) {
            auto tp0 = prof ? now_us() : std::chrono::steady_clock::time_point{};
            auto* pa = bk->bo_a[a_slot].map<uint16_t*>();
            int k0 = ki * tile_dim;
            int k_valid = std::min(tile_dim, K - k0);
            if (m_cur >= 64) {
                NpuThreadPool::global().parallel_for(m_cur, [&](int r0, int r1) {
                    for (int m = r0; m < r1; ++m) {
                        const float* src = A + size_t(m0 + m) * K + k0;
                        uint16_t* dst = pa + size_t(m) * tile_dim;
                        fp32_to_bf16_vec(src, dst, k_valid);
                        if (k_valid < tile_dim) std::memset(dst + k_valid, 0, size_t(tile_dim - k_valid) * sizeof(uint16_t));
                    }
                });
            } else {
                for (int m = 0; m < m_cur; ++m) {
                    const float* src = A + size_t(m0 + m) * K + k0;
                    uint16_t* dst = pa + size_t(m) * tile_dim;
                    fp32_to_bf16_vec(src, dst, k_valid);
                    if (k_valid < tile_dim) std::memset(dst + k_valid, 0, size_t(tile_dim - k_valid) * sizeof(uint16_t));
                }
            }
            int sync_rows = m_cur;
            if (m_cur < bk->dirty_m[a_slot]) {
                std::memset(pa + size_t(m_cur) * tile_dim, 0, size_t(bk->dirty_m[a_slot] - m_cur) * tile_dim * sizeof(uint16_t));
                sync_rows = bk->dirty_m[a_slot];
            }
            bk->dirty_m[a_slot] = m_cur;
            if (prof) prof_pack_a_ms += ms_since(tp0);

            auto ts0 = prof ? now_us() : std::chrono::steady_clock::time_point{};
            bk->bo_a[a_slot].sync(XCL_BO_SYNC_BO_TO_DEVICE, size_t(sync_rows) * tile_dim * sizeof(uint16_t), 0);
            if (prof) prof_sync_a_ms += ms_since(ts0);
        };

        auto pack_tail_a = [&](int ki, int a_slot) {
            int k0 = ki * tile_dim;
            int k_valid = std::min(tile_dim, K - k0);
            uint16_t* base = a_tail_bf16.data() + size_t(a_slot) * tail_m * tile_dim;
            if (tail_m >= 32) {
                NpuThreadPool::global().parallel_for(tail_m, [&](int r0, int r1) {
                    for (int m = r0; m < r1; ++m) {
                        uint16_t* dst = base + size_t(m) * tile_dim;
                        fp32_to_bf16_vec(A + size_t(npu_m + m) * K + k0, dst, k_valid);
                        if (k_valid < tile_dim) std::memset(dst + k_valid, 0, size_t(tile_dim - k_valid) * sizeof(uint16_t));
                    }
                });
            } else {
                for (int m = 0; m < tail_m; ++m) {
                    uint16_t* dst = base + size_t(m) * tile_dim;
                    fp32_to_bf16_vec(A + size_t(npu_m + m) * K + k0, dst, k_valid);
                    if (k_valid < tile_dim) std::memset(dst + k_valid, 0, size_t(tile_dim - k_valid) * sizeof(uint16_t));
                }
            }
        };

        for (int m0 = 0; m0 < npu_m; m0 += bk->M_tile) {
            const int m_cur = std::min(bk->M_tile, npu_m - m0);
            const bool run_tail_now = (tail_m > 0 && (m0 + bk->M_tile >= npu_m));

            // Cross-K-block rolling pipeline in waves of up to A_SLOTS (4) K-blocks:
            // eliminates pipeline drains between K-blocks on O-proj (kb=2) and Down-proj (kb=3)!
            for (int kw = 0; kw < kb; kw += A_SLOTS) {
                const int k_cnt = std::min(A_SLOTS, kb - kw);
                tasks.clear();
                for (int a_slot = 0; a_slot < k_cnt; ++a_slot) {
                    int ki = kw + a_slot;
                    for (const auto& o : outs) {
                        for (int ni = 0; ni < o.first->nb; ++ni) {
                            tasks.push_back({o.first, o.second, ki, a_slot, ni, 0});
                        }
                    }
                }
                const size_t n_tasks = tasks.size();
                if (run_tail_now) {
                    tail_cpu_tasks.clear();
                    for (const auto& tr : tasks) {
                        int n0 = tr.ni * tile_dim;
                        int n_valid = std::min(tile_dim, tr.pm->N - n0);
                        tail_cpu_tasks.push_back({
                            tr.pm->tile_ptrs[size_t(tr.ki) * tr.pm->nb + tr.ni],
                            tr.C + size_t(npu_m) * tr.pm->N,
                            tr.pm->N, n0, n_valid
                        });
                    }
                }

                bool a_ready[A_SLOTS] = {};
                bool tail_a_ready[A_SLOTS] = {};
                size_t launched = 0;
                auto launch_one = [&](size_t ti) {
                    auto& tr = tasks[ti];
                    if (!a_ready[tr.a_slot]) {
                        pack_and_sync_a(m0, m_cur, tr.ki, tr.a_slot);
                        a_ready[tr.a_slot] = true;
                    }
                    int s = int(ti % size_t(bk->pipe_slots));
                    tr.slot = s;
                    bk->runs[s].set_arg(3, bk->bo_a[tr.a_slot]);
                    bk->runs[s].set_arg(4, tr.pm->tiles[size_t(tr.ki) * tr.pm->nb + tr.ni]);
                    bk->runs[s].start();
                };

                // Launch tile 0 first so XDNA2 starts executing immediately while we pack K-blocks 1..k_cnt-1!
                auto tw0 = prof ? now_us() : std::chrono::steady_clock::time_point{};
                while (launched < n_tasks && launched < size_t(bk->max_inflight)) {
                    launch_one(launched++);
                }
                if (prof) prof_xrt_wait_ms += ms_since(tw0);

                for (size_t done = 0; done < n_tasks; ++done) {
                    auto& tr = tasks[done];
                    int s = tr.slot;
                    if (run_tail_now) {
                        if (!tail_a_ready[tr.a_slot]) {
                            pack_tail_a(tr.ki, tr.a_slot);
                            tail_a_ready[tr.a_slot] = true;
                        }
                        const uint16_t* a_tail_ptr = a_tail_bf16.data() + size_t(tr.a_slot) * tail_m * tile_dim;
                        gemm_cpu_bfp16_atb_tasks(a_tail_ptr, tail_m, tile_dim,
                                                 &tail_cpu_tasks[done], 1, accum_out || (tr.ki > 0));
                        cpu_dispatches++;
                    }
                    auto tw1 = prof ? now_us() : std::chrono::steady_clock::time_point{};
                    auto st = bk->runs[s].wait(std::chrono::milliseconds(dev->default_wait_timeout_ms));
                    if (st != ERT_CMD_STATE_COMPLETED) {
                        std::string err = "Shared XDNA2 GEMM fault (state=" + std::to_string(int(st)) + ")";
                        if (dev->breaker.record_fault(err)) dev->close();
                        return is_atb ? gemm_atb_cpu_only(A, M, K, outs, accum_out) : false;
                    }
                    if (launched < n_tasks) launch_one(launched++);
                    if (prof) prof_xrt_wait_ms += ms_since(tw1);

                    auto tsc0 = prof ? now_us() : std::chrono::steady_clock::time_point{};
                    bk->bo_c[s].sync(XCL_BO_SYNC_BO_FROM_DEVICE, size_t(m_cur) * tile_dim * sizeof(uint16_t), 0);
                    if (prof) prof_sync_c_ms += ms_since(tsc0);

                    auto tu0 = prof ? now_us() : std::chrono::steady_clock::time_point{};
                    const uint16_t* pc = bk->bo_c[s].map<const uint16_t*>();
                    int n0 = tr.ni * tile_dim;
                    int n_valid = std::min(tile_dim, tr.pm->N - n0);
                    bool accum = accum_out || (tr.ki > 0);
                    if (m_cur >= 64) {
                        NpuThreadPool::global().parallel_for(m_cur, [&](int r0, int r1) {
                            for (int m = r0; m < r1; ++m) {
                                bf16_to_fp32_vec(pc + size_t(m) * tile_dim,
                                                 tr.C + size_t(m0 + m) * tr.pm->N + n0,
                                                 n_valid, accum);
                            }
                        });
                    } else {
                        for (int m = 0; m < m_cur; ++m) {
                            bf16_to_fp32_vec(pc + size_t(m) * tile_dim,
                                             tr.C + size_t(m0 + m) * tr.pm->N + n0,
                                             n_valid, accum);
                        }
                    }
                    if (prof) { prof_unpack_c_ms += ms_since(tu0); prof_tiles++; }
                    npu_dispatches++;
                }
            }
        }
        dev->breaker.record_success();
        return true;
    }

    bool gemm_pipelined(const float* A, PinnedMatrix* pm, float* C, int M, int K, bool accum_out = false) {
        return gemm_pipelined_multi(A, M, K, {{pm, C}}, accum_out);
    }
#elif defined(HALO_USE_INTEL_NPU)
    static constexpr int INTEL_PIPE_SLOTS = 4;

    struct IntelBucket {
        int tile_dim = TILE;
        int M_tile = 0;
        bool use_int8 = true;
        ov::CompiledModel compiled;
        std::vector<ov::InferRequest> reqs;
        bool valid = false;
    };
    std::unordered_map<uint64_t, std::unique_ptr<IntelBucket>> intel_buckets;

    struct PinnedMatrix {
        int N = 0;
        int K = 0;
        int kb = 0;
        int nb = 0;
        int tile_dim = TILE;
        bool is_atb = false;
        bool is_int8 = true;
        // Each tile is [tile_dim, tile_dim] INT8 (default, 2x faster on NPU 5 + 0.5x RAM) or FP16 backed by ov::Tensor
        std::vector<ov::Tensor> tiles;
        // Per-tile, per-row weight scales [kb * nb][tile_dim] (used when is_int8 == true)
        std::vector<std::vector<float>> row_scales;
    };

    static uint64_t intel_bucket_key(int tile_dim, int M_tile, bool use_int8) {
        return (uint64_t(use_int8 ? 1 : 0) << 62) | (uint64_t(tile_dim) << 32) | uint64_t(M_tile);
    }

    IntelBucket* get_intel_bucket(int tile_dim, int M_tile, bool use_int8) {
        if (!dev || !dev->info.open_ok || !dev->ov_core || dev->breaker.is_open()) return nullptr;
        uint64_t key = intel_bucket_key(tile_dim, M_tile, use_int8);
        auto it = intel_buckets.find(key);
        if (it != intel_buckets.end()) return (it->second && it->second->valid) ? it->second.get() : nullptr;

        try {
            auto bk = std::make_unique<IntelBucket>();
            bk->tile_dim = tile_dim;
            bk->M_tile = M_tile;
            bk->use_int8 = use_int8;
            std::shared_ptr<ov::Model> model;
            if (use_int8) {
                auto pA = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, ov::Shape{size_t(M_tile), size_t(tile_dim)});
                auto pB = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, ov::Shape{size_t(tile_dim), size_t(tile_dim)});
                auto cA = std::make_shared<ov::op::v0::Convert>(pA, ov::element::f16);
                auto cB = std::make_shared<ov::op::v0::Convert>(pB, ov::element::f16);
                auto c_lo = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {-127.0f});
                auto c_hi = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {127.0f});
                auto fqA = std::make_shared<ov::op::v0::FakeQuantize>(cA, c_lo, c_hi, c_lo, c_hi, 255);
                auto fqB = std::make_shared<ov::op::v0::FakeQuantize>(cB, c_lo, c_hi, c_lo, c_hi, 255);
                auto mm = std::make_shared<ov::op::v0::MatMul>(fqA, fqB, false, true);
                auto out = std::make_shared<ov::op::v0::Convert>(mm, ov::element::f32);
                auto rs = std::make_shared<ov::op::v0::Result>(out);
                model = std::make_shared<ov::Model>(
                    ov::ResultVector{rs}, ov::ParameterVector{pA, pB},
                    "helios_npu5_i8_" + std::to_string(M_tile) + "x" + std::to_string(tile_dim));
            } else {
                auto pA = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{size_t(M_tile), size_t(tile_dim)});
                auto pB = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{size_t(tile_dim), size_t(tile_dim)});
                auto mm = std::make_shared<ov::op::v0::MatMul>(pA, pB, false, true);
                auto rs = std::make_shared<ov::op::v0::Result>(mm);
                model = std::make_shared<ov::Model>(
                    ov::ResultVector{rs}, ov::ParameterVector{pA, pB},
                    "helios_npu5_f16_" + std::to_string(M_tile) + "x" + std::to_string(tile_dim));
            }
            bk->compiled = dev->ov_core->compile_model(
                model, "NPU", ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));
            bk->reqs.reserve(INTEL_PIPE_SLOTS);
            for (int s = 0; s < INTEL_PIPE_SLOTS; ++s) {
                bk->reqs.push_back(bk->compiled.create_infer_request());
            }
            bk->valid = true;
            IntelBucket* ptr = bk.get();
            intel_buckets[key] = std::move(bk);
            fprintf(stderr, "[helios-npu] Intel NPU 5 OpenVINO %s pipeline ready: %dx%dx%d (%d async slots)\n",
                    use_int8 ? "INT8" : "FP16", M_tile, tile_dim, tile_dim, INTEL_PIPE_SLOTS);
            return ptr;
        } catch (const std::exception& e) {
            fprintf(stderr, "[helios-npu] Failed to compile Intel NPU 5 bucket %dx%d (%s): %s\n",
                    M_tile, tile_dim, use_int8 ? "INT8" : "FP16", e.what());
            intel_buckets[key] = nullptr;
            return nullptr;
        }
    }

    std::unique_ptr<PinnedMatrix> pin_weight_padded(const std::vector<uint16_t>& w_nk, int N, int K,
                                                    bool prefer_tile3072 = false) {
        if (!dev || !dev->info.open_ok || !dev->ov_core) return nullptr;
        const bool use_int8 = (std::getenv("HELIOS_NPU_FP16") == nullptr);
        // Use 2048x2048 tiles on large projections (11.8+ TOPS INT8 vs 6.2 TOPS at 1024)
        const int tile_dim = (use_int8 && (prefer_tile3072 || (K >= 1536 && N >= 1536))) ? 2048 : TILE;
        auto pm = std::make_unique<PinnedMatrix>();
        pm->N = N;
        pm->K = K;
        pm->tile_dim = tile_dim;
        pm->is_int8 = use_int8;
        pm->kb = (K + tile_dim - 1) / tile_dim;
        pm->nb = (N + tile_dim - 1) / tile_dim;
        pm->tiles.reserve(size_t(pm->kb) * pm->nb);
        if (use_int8) pm->row_scales.reserve(size_t(pm->kb) * pm->nb);

        for (int ki = 0; ki < pm->kb; ++ki) {
            int k0 = ki * tile_dim;
            int k_valid = std::min(tile_dim, K - k0);
            for (int ni = 0; ni < pm->nb; ++ni) {
                int n0 = ni * tile_dim;
                int n_valid = std::min(tile_dim, N - n0);
                if (use_int8) {
                    ov::Tensor t(ov::element::i8, ov::Shape{size_t(tile_dim), size_t(tile_dim)});
                    auto* dst = t.data<int8_t>();
                    if (k_valid < tile_dim || n_valid < tile_dim) {
                        std::memset(dst, 0, size_t(tile_dim) * tile_dim);
                    }
                    std::vector<float> scales(static_cast<size_t>(tile_dim), 0.0f);
                    NpuThreadPool::global().parallel_for(n_valid, [&](int r0, int r1) {
                        std::vector<float> tmp(static_cast<size_t>(k_valid));
                        for (int n = r0; n < r1; ++n) {
                            const uint16_t* src_row = w_nk.data() + size_t(n0 + n) * K + k0;
                            float amax = 0.0f;
                            for (int k = 0; k < k_valid; ++k) {
                                uint32_t u = uint32_t(src_row[k]) << 16;
                                float f = 0.0f;
                                std::memcpy(&f, &u, 4);
                                tmp[k] = f;
                                float af = std::abs(f);
                                if (af > amax) amax = af;
                            }
                            float sc = amax / 127.0f;
                            float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                            scales[n] = sc;
                            int8_t* dst_row = dst + size_t(n) * tile_dim;
                            for (int k = 0; k < k_valid; ++k) {
                                int qv = int(std::lrintf(tmp[k] * inv_sc));
                                dst_row[k] = int8_t(std::clamp(qv, -127, 127));
                            }
                        }
                    });
                    pm->tiles.push_back(std::move(t));
                    pm->row_scales.push_back(std::move(scales));
                } else {
                    ov::Tensor t(ov::element::f16, ov::Shape{size_t(tile_dim), size_t(tile_dim)});
                    auto* dst = t.data<ov::float16>();
                    if (k_valid < tile_dim || n_valid < tile_dim) {
                        std::memset(dst, 0, size_t(tile_dim) * tile_dim * sizeof(uint16_t));
                    }
                    NpuThreadPool::global().parallel_for(n_valid, [&](int r0, int r1) {
                        for (int n = r0; n < r1; ++n) {
                            const uint16_t* src_row = w_nk.data() + size_t(n0 + n) * K + k0;
                            ov::float16* dst_row = dst + size_t(n) * tile_dim;
                            for (int k = 0; k < k_valid; ++k) {
                                uint32_t u = uint32_t(src_row[k]) << 16;
                                float f = 0.0f;
                                std::memcpy(&f, &u, 4);
                                dst_row[k] = ov::float16(f);
                            }
                        }
                    });
                    pm->tiles.push_back(std::move(t));
                }
            }
        }
        return pm;
    }

    // Small-M CPU fast path reading directly from PinnedMatrix INT8 or FP16 tiles (AVX2+FMA via NpuThreadPool!)
    bool gemm_intel_cpu_tiles(const float* A, int M, int K,
                              const std::vector<std::pair<PinnedMatrix*, float*>>& outs,
                              bool accum_out) {
        if (outs.empty()) return false;
        const int tile_dim = outs[0].first->tile_dim;
        const int kb = (K + tile_dim - 1) / tile_dim;
        for (const auto& kv : outs) {
            PinnedMatrix* pm = kv.first;
            float* C = kv.second;
            if (!pm || !C) continue;
            if (!accum_out) std::memset(C, 0, size_t(M) * pm->N * sizeof(float));
            NpuThreadPool::global().parallel_for(pm->N, [&](int n0, int n1) {
                std::vector<float> w_row(static_cast<size_t>(tile_dim));
                for (int n = n0; n < n1; ++n) {
                    int ni = n / tile_dim;
                    int nl = n % tile_dim;
                    for (int ki = 0; ki < kb; ++ki) {
                        int k0 = ki * tile_dim;
                        int k_valid = std::min(tile_dim, K - k0);
                        size_t tidx = size_t(ki) * pm->nb + ni;
                        if (pm->is_int8) {
                            const int8_t* src = pm->tiles[tidx].data<const int8_t>() + size_t(nl) * tile_dim;
                            float sc = pm->row_scales[tidx][nl];
                            for (int k = 0; k < k_valid; ++k) w_row[k] = float(src[k]) * sc;
                        } else {
                            const ov::float16* src = pm->tiles[tidx].data<const ov::float16>() + size_t(nl) * tile_dim;
                            for (int k = 0; k < k_valid; ++k) w_row[k] = float(src[k]);
                        }
                        for (int m = 0; m < M; ++m) {
                            C[size_t(m) * pm->N + n] += dot_f32_simd(A + size_t(m) * K + k0, w_row.data(), k_valid);
                        }
                    }
                }
            });
            cpu_dispatches++;
        }
        return true;
    }

    bool gemm_pipelined_multi(const float* A, int M, int K,
                              const std::vector<std::pair<PinnedMatrix*, float*>>& outs,
                              bool accum_out = false) {
        if (outs.empty() || !outs[0].first) return false;
        if (!prefer_npu || !dev || !dev->info.open_ok || !dev->ov_core || dev->breaker.is_open()) {
            return gemm_intel_cpu_tiles(A, M, K, outs, accum_out);
        }
        if (M < 16) {
            return gemm_intel_cpu_tiles(A, M, K, outs, accum_out);
        }
        const int tile_dim = outs[0].first->tile_dim;
        const bool use_int8 = outs[0].first->is_int8;
        int M_tile = (M >= 384) ? 512 : ((M >= 192) ? 256 : ((M >= 96) ? 128 : ((M >= 48) ? 64 : ((M >= 24) ? 32 : 16))));
        IntelBucket* bk = get_intel_bucket(tile_dim, M_tile, use_int8);
        if (!bk) return gemm_intel_cpu_tiles(A, M, K, outs, accum_out);

        const int kb = (K + tile_dim - 1) / tile_dim;
        struct TileTask { PinnedMatrix* pm; float* C; int ki; int ni; int slot; };
        try {
            for (int m0 = 0; m0 < M; m0 += M_tile) {
                int m_cur = std::min(M_tile, M - m0);
                std::vector<ov::Tensor> a_kbufs;
                std::vector<std::vector<float>> a_scales;
                a_kbufs.reserve(size_t(kb));
                if (use_int8) a_scales.reserve(size_t(kb));

                for (int ki = 0; ki < kb; ++ki) {
                    int k0 = ki * tile_dim;
                    int k_valid = std::min(tile_dim, K - k0);
                    if (use_int8) {
                        ov::Tensor ta(ov::element::i8, ov::Shape{size_t(M_tile), size_t(tile_dim)});
                        auto* dst = ta.data<int8_t>();
                        if (m_cur < M_tile || k_valid < tile_dim) {
                            std::memset(dst, 0, size_t(M_tile) * tile_dim);
                        }
                        std::vector<float> asc(static_cast<size_t>(M_tile), 0.0f);
                        NpuThreadPool::global().parallel_for(m_cur, [&](int r0, int r1) {
                            for (int m = r0; m < r1; ++m) {
                                const float* src_row = A + size_t(m0 + m) * K + k0;
                                float amax = 0.0f;
                                for (int k = 0; k < k_valid; ++k) {
                                    float af = std::abs(src_row[k]);
                                    if (af > amax) amax = af;
                                }
                                asc[m] = amax / 127.0f;
                                float inv_sc = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                                int8_t* dst_row = dst + size_t(m) * tile_dim;
                                for (int k = 0; k < k_valid; ++k) {
                                    int qv = int(std::lrintf(src_row[k] * inv_sc));
                                    dst_row[k] = int8_t(std::clamp(qv, -127, 127));
                                }
                            }
                        });
                        a_kbufs.push_back(std::move(ta));
                        a_scales.push_back(std::move(asc));
                    } else {
                        ov::Tensor ta(ov::element::f16, ov::Shape{size_t(M_tile), size_t(tile_dim)});
                        auto* dst = ta.data<ov::float16>();
                        if (m_cur < M_tile || k_valid < tile_dim) {
                            std::memset(dst, 0, size_t(M_tile) * tile_dim * sizeof(uint16_t));
                        }
                        NpuThreadPool::global().parallel_for(m_cur, [&](int r0, int r1) {
                            for (int m = r0; m < r1; ++m) {
                                const float* src_row = A + size_t(m0 + m) * K + k0;
                                ov::float16* dst_row = dst + size_t(m) * tile_dim;
                                for (int k = 0; k < k_valid; ++k) dst_row[k] = ov::float16(src_row[k]);
                            }
                        });
                        a_kbufs.push_back(std::move(ta));
                    }
                }

                std::vector<TileTask> tasks;
                for (int ki = 0; ki < kb; ++ki) {
                    for (const auto& kv : outs) {
                        if (!kv.first || !kv.second) continue;
                        for (int ni = 0; ni < kv.first->nb; ++ni) {
                            tasks.push_back({kv.first, kv.second, ki, ni, -1});
                        }
                    }
                }
                const size_t n_tasks = tasks.size();
                size_t launched = 0;
                auto launch_one = [&](size_t idx) {
                    int s = int(idx % INTEL_PIPE_SLOTS);
                    auto& tr = tasks[idx];
                    tr.slot = s;
                    bk->reqs[s].set_input_tensor(0, a_kbufs[size_t(tr.ki)]);
                    bk->reqs[s].set_input_tensor(1, tr.pm->tiles[size_t(tr.ki) * tr.pm->nb + tr.ni]);
                    bk->reqs[s].start_async();
                };
                while (launched < n_tasks && launched < size_t(INTEL_PIPE_SLOTS)) {
                    launch_one(launched++);
                }
                for (size_t done = 0; done < n_tasks; ++done) {
                    auto& tr = tasks[done];
                    int s = tr.slot;
                    bk->reqs[s].wait();
                    auto tC = bk->reqs[s].get_output_tensor(0);
                    int n0 = tr.ni * tile_dim;
                    int n_valid = std::min(tile_dim, tr.pm->N - n0);
                    bool accum = accum_out || (tr.ki > 0);
                    size_t tidx = size_t(tr.ki) * tr.pm->nb + tr.ni;

                    if (use_int8) {
                        const float* pc = tC.data<const float>();
                        const float* wsc = tr.pm->row_scales[tidx].data();
                        const float* asc = a_scales[size_t(tr.ki)].data();
                        auto copy_rows = [&](int r0, int r1) {
                            for (int m = r0; m < r1; ++m) {
                                const float* src_row = pc + size_t(m) * tile_dim;
                                float* dst_row = tr.C + size_t(m0 + m) * tr.pm->N + n0;
                                float sa = asc[m];
                                if (accum) {
                                    for (int n = 0; n < n_valid; ++n) dst_row[n] += src_row[n] * (sa * wsc[n]);
                                } else {
                                    for (int n = 0; n < n_valid; ++n) dst_row[n] = src_row[n] * (sa * wsc[n]);
                                }
                            }
                        };
                        if (m_cur >= 32) NpuThreadPool::global().parallel_for(m_cur, copy_rows);
                        else copy_rows(0, m_cur);
                    } else {
                        const auto* pc = tC.data<const ov::float16>();
                        auto copy_rows = [&](int r0, int r1) {
                            for (int m = r0; m < r1; ++m) {
                                const ov::float16* src_row = pc + size_t(m) * tile_dim;
                                float* dst_row = tr.C + size_t(m0 + m) * tr.pm->N + n0;
                                if (accum) {
                                    for (int n = 0; n < n_valid; ++n) dst_row[n] += float(src_row[n]);
                                } else {
                                    for (int n = 0; n < n_valid; ++n) dst_row[n] = float(src_row[n]);
                                }
                            }
                        };
                        if (m_cur >= 32) NpuThreadPool::global().parallel_for(m_cur, copy_rows);
                        else copy_rows(0, m_cur);
                    }
                    npu_dispatches++;
                    if (launched < n_tasks) launch_one(launched++);
                }
            }
            dev->breaker.record_success();
            return true;
        } catch (const std::exception& e) {
            std::string err = std::string("Intel NPU 5 GEMM fault: ") + e.what();
            if (dev->breaker.record_fault(err)) dev->close();
            return gemm_intel_cpu_tiles(A, M, K, outs, accum_out);
        }
    }

    bool gemm_pipelined(const float* A, PinnedMatrix* pm, float* C, int M, int K, bool accum_out = false) {
        return gemm_pipelined_multi(A, M, K, {{pm, C}}, accum_out);
    }
#endif

    // Parallel CPU BF16 reference GEMM using persistent Zen 5 thread pool + AVX-512
    void gemm_cpu(const float* A, const uint16_t* W_bf16, float* C, int M, int K, int N) {
        cpu_dispatches++;
        if (size_t(M) * N * K < 65536) {
            for (int m = 0; m < M; ++m) {
                const float* a_row = A + size_t(m) * K;
                float* c_row = C + size_t(m) * N;
                for (int n = 0; n < N; ++n) {
                    const uint16_t* w_row = W_bf16 + size_t(n) * K;
                    float acc = 0.0f;
                    for (int k = 0; k < K; ++k) {
                        uint32_t u = uint32_t(w_row[k]) << 16;
                        float wf = 0.0f; std::memcpy(&wf, &u, 4);
                        acc += a_row[k] * wf;
                    }
                    c_row[n] = acc;
                }
            }
            return;
        }
        NpuThreadPool::global().parallel_for(N, [&](int n0, int n1) {
            std::vector<float> wf(static_cast<size_t>(K));
            for (int n = n0; n < n1; ++n) {
                bf16_to_fp32_vec(W_bf16 + size_t(n) * K, wf.data(), K, false);
                for (int m = 0; m < M; ++m) {
                    C[size_t(m) * N + n] = dot_f32_simd(A + size_t(m) * K, wf.data(), K);
                }
            }
        });
    }
};

} // namespace halo::npu
