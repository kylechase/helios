#pragma once
#include "gguf.hpp"
#include "io_uring_lite.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <functional>
#include <stdexcept>
#include <string>
#include <sys/stat.h>
#include <unistd.h>
#include <vector>

namespace halo {

static constexpr char     HALO_MOE_MAGIC[8] = {'H','A','L','O','M','O','E','1'};
static constexpr uint32_t HALO_MOE_VERSION  = 1;
static constexpr int      HALO_MOE_MAX_LAYERS = 64;

struct HaloMoeLayerMeta {
    uint32_t type_gate     = 0;
    uint32_t type_up       = 0;
    uint32_t type_down     = 0;
    uint32_t reserved      = 0;
    uint64_t gate_rb       = 0;
    uint64_t up_rb         = 0;
    uint64_t down_rb       = 0;
    uint64_t gate_bytes    = 0;
    uint64_t up_bytes      = 0;
    uint64_t down_bytes    = 0;
    uint64_t gate_off      = 0; // offset inside slab slot / bundle
    uint64_t up_off        = 0;
    uint64_t down_off      = 0;
    uint64_t bundle_bytes  = 0; // 4096-aligned total bytes per expert in file
    uint64_t layer_file_off = 0; // 4096-aligned byte offset of expert 0 of this layer in .halo_moe file
};

struct HaloMoeFileHeader {
    char             magic[8];
    uint32_t         version        = HALO_MOE_VERSION;
    uint32_t         n_layers       = 0;
    uint32_t         n_experts      = 256;
    uint32_t         moe_q4_mode    = 0;
    uint64_t         src_file_size  = 0;
    uint64_t         slot_stride    = 0; // 4096-aligned max bundle_bytes across all layers
    HaloMoeLayerMeta layers[HALO_MOE_MAX_LAYERS];
};

static_assert(sizeof(HaloMoeFileHeader) <= 8192, "HaloMoeFileHeader fits in 8KB");
static constexpr size_t HALO_MOE_HEADER_DISK_BYTES = 8192; // 2x 4K pages

// Mode 3: Global Unified Zero-Copy UMA MoE Expert LRU Slab backed by NVMe (.halo_moe O_DIRECT io_uring).
// Each slot holds one contiguous 4K-aligned [gate | up | down] bundle so a cold expert loads in 1 single
// NVMe DMA transfer directly into GPU-mapped UMA memory (zero host->device staging copy!).
class MoeExpertCache {
public:
    AsyncBlockReader reader;
    HaloMoeFileHeader hdr{};

    uint8_t* slab_ptr   = nullptr;
    size_t   slab_bytes = 0;
    int      num_slots  = 0;
    int      n_layers   = 0;
    int      n_experts  = 256;
    size_t   slot_stride = 0;
    bool     enabled    = false;
    bool     prefetch_enabled = true;
    int      pinned_layer = -1; // e.g., blk.40 (MTP) pinned resident

    // Telemetry counters
    uint64_t total_lookups    = 0;
    uint64_t total_hits       = 0;
    uint64_t total_misses     = 0;
    uint64_t total_evictions  = 0;
    uint64_t total_prefetches = 0;
    uint64_t prefetch_hits    = 0;
    double   total_io_ms      = 0.0;
    std::function<void(uint8_t*)> custom_slab_free_;

    MoeExpertCache() = default;
    ~MoeExpertCache() { shutdown(); }
    MoeExpertCache(const MoeExpertCache&) = delete;
    MoeExpertCache& operator=(const MoeExpertCache&) = delete;

    void shutdown() {
        wait_prefetch();
        reader.close_all();
        if (slab_ptr) {
            if (custom_slab_free_) custom_slab_free_(slab_ptr);
            else std::free(slab_ptr);
            slab_ptr = nullptr;
        }
        custom_slab_free_ = nullptr;
        slab_bytes = 0;
        num_slots  = 0;
        enabled    = false;
        expert_to_slot_.clear();
        slot_owner_.clear();
        slot_ref_.clear();
        slot_pinned_.clear();
        slot_epoch_.clear();
        last_layer_exps_.clear();
    }

    static size_t align4k(size_t n) { return (n + 4095ULL) & ~4095ULL; }

    // Check if an existing .halo_moe backing cache file matches source GGUF size, layer count, and quant mode.
    static bool validate_cache_file(const std::string& path,
                                    uint64_t expected_src_size,
                                    int expected_layers,
                                    int expected_experts,
                                    int expected_q4_mode,
                                    HaloMoeFileHeader& out_hdr) {
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0 || size_t(st.st_size) < HALO_MOE_HEADER_DISK_BYTES) {
            ::close(fd);
            return false;
        }
        HaloMoeFileHeader tmp{};
        ssize_t n = ::pread(fd, &tmp, sizeof(tmp), 0);
        ::close(fd);
        if (n != ssize_t(sizeof(tmp))) return false;
        if (std::memcmp(tmp.magic, HALO_MOE_MAGIC, 8) != 0) return false;
        if (tmp.version != HALO_MOE_VERSION) return false;
        if (int(tmp.n_layers) != expected_layers || int(tmp.n_experts) != expected_experts) return false;
        if (int(tmp.moe_q4_mode) != expected_q4_mode || tmp.src_file_size != expected_src_size) return false;
        uint64_t expect_end = HALO_MOE_HEADER_DISK_BYTES;
        for (int il = 0; il < expected_layers; ++il) {
            uint64_t end = tmp.layers[il].layer_file_off + tmp.layers[il].bundle_bytes * uint64_t(expected_experts);
            expect_end = std::max(expect_end, end);
        }
        if (uint64_t(st.st_size) < expect_end) return false;
        out_hdr = tmp;
        return true;
    }

    // Write 1 layer's 256 interleaved [gate|up|down] bundles into an open .halo_moe fd.
    static void write_layer_bundles(int fd,
                                    const HaloMoeLayerMeta& meta,
                                    int n_exp,
                                    const uint8_t* gate_base,
                                    const uint8_t* up_base,
                                    const uint8_t* down_base) {
        std::vector<uint8_t> buf(meta.bundle_bytes, 0);
        for (int e = 0; e < n_exp; ++e) {
            std::memcpy(buf.data() + meta.gate_off, gate_base + size_t(e) * meta.gate_bytes, meta.gate_bytes);
            std::memcpy(buf.data() + meta.up_off,   up_base   + size_t(e) * meta.up_bytes,   meta.up_bytes);
            std::memcpy(buf.data() + meta.down_off, down_base + size_t(e) * meta.down_bytes, meta.down_bytes);
            uint64_t off = meta.layer_file_off + uint64_t(e) * meta.bundle_bytes;
            size_t done = 0;
            while (done < meta.bundle_bytes) {
                ssize_t w = ::pwrite(fd, buf.data() + done, meta.bundle_bytes - done, off_t(off + done));
                if (w < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error("pwrite .halo_moe failed: errno=" + std::to_string(errno));
                }
                done += size_t(w);
            }
        }
    }

    static void write_header(int fd, const HaloMoeFileHeader& h) {
        std::vector<uint8_t> page(HALO_MOE_HEADER_DISK_BYTES, 0);
        std::memcpy(page.data(), &h, sizeof(h));
        size_t done = 0;
        while (done < page.size()) {
            ssize_t w = ::pwrite(fd, page.data() + done, page.size() - done, off_t(done));
            if (w < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pwrite .halo_moe header failed");
            }
            done += size_t(w);
        }
    }

    // Initialize slab + backing reader from a validated .halo_moe file.
    // Caller should hipHostRegister(slab_ptr, slab_bytes, hipHostRegisterMapped) on GPU builds.
    bool init_from_file(const std::string& cache_path,
                        double budget_gb,
                        bool want_uring = true,
                        bool want_direct = true,
                        bool enable_prefetch = true,
                        int pin_layer_idx = -1,
                        int max_slots_override = 0,
                        std::function<uint8_t*(size_t)> custom_alloc = nullptr,
                        std::function<void(uint8_t*)> custom_free = nullptr) {
        shutdown();
        int fd = ::open(cache_path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        HaloMoeFileHeader tmp{};
        ssize_t n = ::pread(fd, &tmp, sizeof(tmp), 0);
        ::close(fd);
        if (n != ssize_t(sizeof(tmp)) || std::memcmp(tmp.magic, HALO_MOE_MAGIC, 8) != 0) return false;
        hdr = tmp;
        n_layers = int(hdr.n_layers);
        n_experts = int(hdr.n_experts);
        slot_stride = size_t(hdr.slot_stride);
        prefetch_enabled = enable_prefetch;

        if (!reader.open(cache_path, want_direct, want_uring, 256)) {
            return false;
        }

        int total_experts = n_layers * n_experts;
        if (max_slots_override > 0) {
            num_slots = std::clamp(max_slots_override, std::min(total_experts, n_experts), total_experts);
        } else {
            size_t req_bytes = size_t(std::max(0.5, budget_gb) * double(1024ULL * 1024ULL * 1024ULL));
            int min_slots = std::min(total_experts, std::max(300, n_experts + 64));
            int calc_slots = int(req_bytes / slot_stride);
            num_slots = std::clamp(calc_slots, min_slots, total_experts);
        }
        slab_bytes = size_t(num_slots) * slot_stride;

        if (custom_alloc) {
            slab_ptr = custom_alloc(slab_bytes);
            if (!slab_ptr) {
                shutdown();
                return false;
            }
            custom_slab_free_ = std::move(custom_free);
        } else if (posix_memalign(reinterpret_cast<void**>(&slab_ptr), 4096, slab_bytes) != 0) {
            shutdown();
            return false;
        }
        // Touch first byte of each 2MB region so OS commits pages cleanly before hipHostRegister
        for (size_t off = 0; off < slab_bytes; off += (2ULL << 20)) slab_ptr[off] = 0;

        expert_to_slot_.assign(size_t(total_experts), -1);
        slot_owner_.assign(size_t(num_slots), -1);
        slot_ref_.assign(size_t(num_slots), 0);
        slot_pinned_.assign(size_t(num_slots), 0);
        slot_epoch_.assign(size_t(num_slots), 0);
        last_layer_exps_.assign(size_t(n_layers), {});
        clock_hand_ = 0;
        free_cursor_ = 0;
        cur_epoch_ = 1;
        pinned_layer = -1;
        enabled = true;

        // Optionally pin MTP draft layer (blk.40) permanently in RAM when slab has plenty of headroom
        if (pin_layer_idx >= 0 && pin_layer_idx < n_layers && num_slots >= n_experts * 2) {
            pin_entire_layer(pin_layer_idx);
        }
        return true;
    }

    // Pin all 256 experts of a single layer permanently resident (e.g., MTP draft layer blk.40)
    void pin_entire_layer(int il) {
        if (!enabled || il < 0 || il >= n_layers) return;
        std::vector<int32_t> all_e(static_cast<size_t>(n_experts));
        std::vector<int32_t> slots(static_cast<size_t>(n_experts));
        for (int e = 0; e < n_experts; ++e) all_e[e] = e;
        resolve_experts(il, all_e.data(), n_experts, slots.data(), /*is_prefill=*/false);
        for (int e = 0; e < n_experts; ++e) {
            slot_pinned_[slots[e]] = 1;
        }
        pinned_layer = il;
        // Don't distort runtime hit/miss stats with startup pin
        total_lookups = total_hits = total_misses = total_evictions = 0;
        total_io_ms = 0.0;
    }

    inline uint8_t* layer_gate_base(int il) const { return slab_ptr + hdr.layers[il].gate_off; }
    inline uint8_t* layer_up_base(int il)   const { return slab_ptr + hdr.layers[il].up_off; }
    inline uint8_t* layer_down_base(int il) const { return slab_ptr + hdr.layers[il].down_off; }

    void wait_prefetch() {
        if (prefetch_inflight_ > 0) {
            reader.wait_async(prefetch_inflight_, prefetch_ops_.data());
            for (int i = 0; i < prefetch_inflight_; ++i) {
                int s = prefetch_slots_[i];
                int eid = prefetch_eids_[i];
                slot_owner_[s] = eid;
                expert_to_slot_[eid] = s;
                slot_ref_[s] = 1;
                slot_prefetch_busy_[s] = 0;
            }
            prefetch_inflight_ = 0;
        }
    }

    // Resolve `count` unique experts in layer `il` into `out_slots[0..count-1]`.
    // Guarantees all `count` experts are resident in UMA slab memory upon return, with zero intra-batch eviction.
    // `is_prefill`: inserts new experts at probation ref=0 so long prefills don't evict hot decode experts!
    void resolve_experts(int il, const int32_t* exp_ids, int count, int32_t* out_slots, bool is_prefill = false) {
        if (count <= 0) return;
        wait_prefetch();

        cur_epoch_++;
        total_lookups += uint64_t(count);
        const auto& meta = hdr.layers[il];

        // Pass 1: mark hits and pin them for cur_epoch_ so misses can never evict them
        miss_indices_.clear();
        for (int i = 0; i < count; ++i) {
            int e = exp_ids[i];
            int gid = il * n_experts + e;
            int s = expert_to_slot_[gid];
            if (s >= 0) {
                out_slots[i] = s;
                slot_epoch_[s] = cur_epoch_;
                if (!is_prefill && slot_ref_[s] < 2) slot_ref_[s]++;
                total_hits++;
            } else {
                out_slots[i] = -1;
                miss_indices_.push_back(i);
                total_misses++;
            }
        }

        // Pass 2: allocate victim slots & batch-read all misses in 1 io_uring call
        if (!miss_indices_.empty()) {
            auto t0 = std::chrono::steady_clock::now();
            read_ops_.clear();
            read_ops_.reserve(miss_indices_.size());

            for (int idx : miss_indices_) {
                int e = exp_ids[idx];
                int gid = il * n_experts + e;
                int s = alloc_slot();
                if (slot_owner_[s] >= 0) {
                    expert_to_slot_[slot_owner_[s]] = -1;
                    total_evictions++;
                }
                slot_owner_[s] = gid;
                expert_to_slot_[gid] = s;
                slot_epoch_[s] = cur_epoch_;
                slot_ref_[s] = is_prefill ? 0 : 1;
                out_slots[idx] = s;

                BlockReadOp op;
                op.dst    = slab_ptr + size_t(s) * slot_stride;
                op.len    = size_t(meta.bundle_bytes);
                op.offset = meta.layer_file_off + uint64_t(e) * meta.bundle_bytes;
                read_ops_.push_back(op);
            }

            reader.read_batch(read_ops_.data(), int(read_ops_.size()));
            total_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }

        // Record recent decode experts for layer il (caller triggers prefetch_next_layer AFTER GPU kernel launch!)
        if (!is_prefill) {
            auto& hist = last_layer_exps_[il];
            hist.assign(exp_ids, exp_ids + std::min(count, 8));
        }
    }

    // Launch non-blocking async io_uring prefetch for next_il while current layer's GPU MoE kernels execute.
    // Safe because current layer's active slots have slot_epoch_ == cur_epoch_ and prior layers already synced!
    void prefetch_next_layer(int next_il) {
        if (!enabled || !prefetch_enabled || !reader.using_uring) return;
        if (next_il < 0 || next_il >= n_layers || next_il == pinned_layer) return;
        if (prefetch_inflight_ > 0) return;
        issue_next_layer_prefetch(next_il);
    }

    int resident_count() const {
        int c = 0;
        for (int s : slot_owner_) if (s >= 0) c++;
        return c;
    }

    double hit_rate() const {
        return total_lookups ? (double(total_hits) / double(total_lookups)) : 0.0;
    }

private:
    std::vector<int32_t>  expert_to_slot_;
    std::vector<int32_t>  slot_owner_;
    std::vector<uint8_t>  slot_ref_;
    std::vector<uint8_t>  slot_pinned_;
    std::vector<uint8_t>  slot_prefetch_busy_;
    std::vector<uint64_t> slot_epoch_;
    int                   clock_hand_  = 0;
    int                   free_cursor_ = 0;
    uint64_t              cur_epoch_   = 1;

    std::vector<int>                   miss_indices_;
    std::vector<BlockReadOp>           read_ops_;
    std::vector<std::vector<int32_t>>  last_layer_exps_;

    // Async prefetch tracking
    int                      prefetch_inflight_ = 0;
    std::vector<BlockReadOp> prefetch_ops_;
    std::vector<int>         prefetch_slots_;
    std::vector<int>         prefetch_eids_;

    int alloc_slot() {
        while (free_cursor_ < num_slots) {
            int s = free_cursor_++;
            if (slot_owner_[s] < 0 && !slot_pinned_[s] &&
                (slot_prefetch_busy_.empty() || !slot_prefetch_busy_[s])) {
                return s;
            }
        }
        // 2Q / Clock-Pro sweep: prefers ref==0 (probation/prefill) before cooling ref==1..2
        int scanned = 0;
        int limit = num_slots * 4;
        while (scanned < limit) {
            int s = clock_hand_;
            clock_hand_ = (clock_hand_ + 1 < num_slots) ? (clock_hand_ + 1) : 0;
            scanned++;
            if (slot_pinned_[s]) continue;
            if (slot_epoch_[s] == cur_epoch_) continue;
            if (!slot_prefetch_busy_.empty() && slot_prefetch_busy_[s]) continue;
            if (slot_ref_[s] == 0) return s;
            slot_ref_[s]--;
        }
        throw std::runtime_error("MoeExpertCache: no evictable slot available (slab too small for active batch)");
    }

    void issue_next_layer_prefetch(int next_il) {
        const auto& cand = last_layer_exps_[next_il];
        if (cand.empty()) return;
        if (slot_prefetch_busy_.size() != size_t(num_slots)) {
            slot_prefetch_busy_.assign(size_t(num_slots), 0);
        }
        prefetch_ops_.clear();
        prefetch_slots_.clear();
        prefetch_eids_.clear();
        const auto& meta = hdr.layers[next_il];
        constexpr int MAX_PREFETCH = 4;
        for (int e : cand) {
            if (int(prefetch_ops_.size()) >= MAX_PREFETCH) break;
            int gid = next_il * n_experts + e;
            if (expert_to_slot_[gid] >= 0) continue;
            int s = alloc_slot();
            if (slot_owner_[s] >= 0) {
                expert_to_slot_[slot_owner_[s]] = -1;
                slot_owner_[s] = -1;
                total_evictions++;
            }
            slot_prefetch_busy_[s] = 1;
            BlockReadOp op;
            op.dst    = slab_ptr + size_t(s) * slot_stride;
            op.len    = size_t(meta.bundle_bytes);
            op.offset = meta.layer_file_off + uint64_t(e) * meta.bundle_bytes;
            prefetch_ops_.push_back(op);
            prefetch_slots_.push_back(s);
            prefetch_eids_.push_back(gid);
        }
        if (!prefetch_ops_.empty()) {
            int nsub = reader.submit_async(prefetch_ops_.data(), int(prefetch_ops_.size()));
            if (nsub > 0) {
                prefetch_inflight_ = nsub;
                total_prefetches += uint64_t(nsub);
            } else {
                // Synchronous fallback already completed in submit_async
                for (size_t i = 0; i < prefetch_slots_.size(); ++i) {
                    int s = prefetch_slots_[i];
                    int eid = prefetch_eids_[i];
                    slot_owner_[s] = eid;
                    expert_to_slot_[eid] = s;
                    slot_ref_[s] = 1;
                    slot_prefetch_busy_[s] = 0;
                }
            }
        }
    }
};

} // namespace halo
