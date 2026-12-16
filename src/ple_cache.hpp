#pragma once
#include "gguf.hpp"
#include "io_uring_lite.hpp"
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

namespace halo {

// Mode 1: Bounded-RAM 4-way set-associative hot row LRU cache + O_DIRECT io_uring NVMe reader
// for Qwen4's 20.27 GiB per_layer_token_embd (Engram/PLE) n-gram table.
class PleRowCache {
public:
    static constexpr int WAYS = 4;
    static constexpr int MAX_BATCH_IO = 256;
    static constexpr size_t BOUNCE_SLOT_BYTES = 8192; // 2x 4K pages handles any row straddling a 4K boundary

    AsyncBlockReader reader;
    uint64_t base_file_offset = 0;
    uint32_t row_type         = GGML_Q8_0;
    size_t   row_bytes        = 136;
    int      head_dim         = 128;

    size_t   budget_bytes     = 0;
    size_t   num_sets         = 0;
    bool     cache_enabled    = false;

    // Telemetry counters
    uint64_t total_lookups    = 0;
    uint64_t total_hits       = 0;
    uint64_t total_misses     = 0;
    uint64_t total_nvme_reads = 0;
    double   total_io_ms      = 0.0;

    PleRowCache() = default;
    ~PleRowCache() { shutdown(); }
    PleRowCache(const PleRowCache&) = delete;
    PleRowCache& operator=(const PleRowCache&) = delete;

    void shutdown() {
        reader.close_all();
        if (bounce_buf_) {
            std::free(bounce_buf_);
            bounce_buf_ = nullptr;
        }
        tags_.clear();
        data_.clear();
        plru_.clear();
        num_sets = 0;
        cache_enabled = false;
    }

    bool init(const std::string& path,
              uint64_t tensor_file_offset,
              uint32_t tensor_type,
              int ple_head_dim,
              size_t cache_mb,
              bool want_uring = true,
              bool want_direct = true) {
        shutdown();
        base_file_offset = tensor_file_offset;
        row_type         = tensor_type;
        head_dim         = ple_head_dim;
        row_bytes        = ggml_row_bytes(tensor_type, ple_head_dim);
        if (row_bytes == 0 || row_bytes > 4096) return false;

        if (!reader.open(path, want_direct, want_uring, MAX_BATCH_IO)) {
            return false;
        }

        if (posix_memalign(reinterpret_cast<void**>(&bounce_buf_), 4096, size_t(MAX_BATCH_IO) * BOUNCE_SLOT_BYTES) != 0) {
            shutdown();
            return false;
        }

        budget_bytes = cache_mb * (1024ULL * 1024ULL);
        size_t bytes_per_set = size_t(WAYS) * (sizeof(uint64_t) + row_bytes) + 1;
        if (budget_bytes >= bytes_per_set * 64) {
            num_sets = budget_bytes / bytes_per_set;
            tags_.assign(num_sets * WAYS, UINT64_MAX);
            data_.resize(num_sets * WAYS * row_bytes);
            plru_.assign(num_sets, 0);
            cache_enabled = true;
        } else {
            num_sets = 0;
            cache_enabled = false;
        }
        return true;
    }

    static inline uint64_t mix64(uint64_t x) {
        x ^= x >> 30;
        x *= 0xbf58476d1ce4e5b9ULL;
        x ^= x >> 27;
        x *= 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return x;
    }

    inline size_t set_index(uint64_t row_id) const {
        return size_t((__uint128_t(mix64(row_id)) * __uint128_t(num_sets)) >> 64);
    }

    static inline void touch_plru(uint8_t& bits, int way) {
        // 3-bit tree PLRU for 4 ways:
        // bit 0: 0 => left (0,1) is LRU, 1 => right (2,3) is LRU
        // bit 1: 0 => way 0 is LRU, 1 => way 1 is LRU
        // bit 2: 0 => way 2 is LRU, 1 => way 3 is LRU
        if (way < 2) {
            bits |= 1u; // right half becomes LRU
            if (way == 0) bits |= 2u; else bits &= ~uint8_t(2u);
        } else {
            bits &= ~uint8_t(1u); // left half becomes LRU
            if (way == 2) bits |= 4u; else bits &= ~uint8_t(4u);
        }
    }

    static inline int pick_plru_victim(uint8_t bits) {
        if ((bits & 1u) == 0) {
            return (bits & 2u) ? 1 : 0;
        } else {
            return (bits & 4u) ? 3 : 2;
        }
    }

    inline void dequant_row(const uint8_t* src, float* dst) const {
        if (row_type == GGML_Q4_0) {
            dequant_row_q4_0_host(src, dst, head_dim);
        } else if (row_type == GGML_Q5_1) {
            dequant_row_q5_1_host(src, dst, head_dim);
        } else if (row_type == GGML_IQ4_NL) {
            dequant_row_iq4_nl_host(src, dst, head_dim);
        } else if (row_type == GGML_BF16) {
            dequant_row_bf16_host(src, dst, head_dim);
        } else {
            dequant_row_q8_0_host(src, dst, head_dim);
        }
    }

    struct RowReq {
        uint64_t row_id;
        float*   dst;
    };

    // Resolves a batch of row lookups, issuing batched io_uring reads only for unique misses.
    void fetch_and_dequant_batch(const RowReq* reqs, int n_reqs) {
        if (n_reqs <= 0) return;
        total_lookups += uint64_t(n_reqs);

        miss_refs_.clear();
        uniq_rows_.clear();
        uniq_map_.clear();

        if (cache_enabled) {
            for (int i = 0; i < n_reqs; ++i) {
                uint64_t rid = reqs[i].row_id;
                size_t s = set_index(rid);
                size_t base_w = s * WAYS;
                int hit_w = -1;
                for (int w = 0; w < WAYS; ++w) {
                    if (tags_[base_w + w] == rid) { hit_w = w; break; }
                }
                if (hit_w >= 0) {
                    touch_plru(plru_[s], hit_w);
                    dequant_row(data_.data() + (base_w + hit_w) * row_bytes, reqs[i].dst);
                    total_hits++;
                } else {
                    total_misses++;
                    int uidx = -1;
                    auto it = uniq_map_.find(rid);
                    if (it != uniq_map_.end()) {
                        uidx = it->second;
                    } else {
                        uidx = int(uniq_rows_.size());
                        uniq_rows_.push_back(rid);
                        uniq_map_.emplace(rid, uidx);
                    }
                    miss_refs_.push_back({rid, reqs[i].dst, uidx});
                }
            }
        } else {
            total_misses += uint64_t(n_reqs);
            for (int i = 0; i < n_reqs; ++i) {
                uint64_t rid = reqs[i].row_id;
                int uidx = -1;
                auto it = uniq_map_.find(rid);
                if (it != uniq_map_.end()) {
                    uidx = it->second;
                } else {
                    uidx = int(uniq_rows_.size());
                    uniq_rows_.push_back(rid);
                    uniq_map_.emplace(rid, uidx);
                }
                miss_refs_.push_back({rid, reqs[i].dst, uidx});
            }
        }

        if (uniq_rows_.empty()) return;

        // Read all unique misses in MAX_BATCH_IO-deep io_uring waves
        int n_uniq = int(uniq_rows_.size());
        total_nvme_reads += uint64_t(n_uniq);
        auto t0 = std::chrono::steady_clock::now();

        // Map each uniq_idx -> index in miss_refs_ via compact buckets (fast for both T=1 and T=2048)
        uniq_head_.assign(size_t(n_uniq), -1);
        miss_next_.assign(miss_refs_.size(), -1);
        for (int i = 0; i < int(miss_refs_.size()); ++i) {
            int u = miss_refs_[i].uniq_idx;
            miss_next_[i] = uniq_head_[u];
            uniq_head_[u] = i;
        }

        BlockReadOp ops[MAX_BATCH_IO];
        uint32_t in_page_off[MAX_BATCH_IO];
        for (int u0 = 0; u0 < n_uniq; u0 += MAX_BATCH_IO) {
            int nu = std::min<int>(MAX_BATCH_IO, n_uniq - u0);
            for (int i = 0; i < nu; ++i) {
                uint64_t rid = uniq_rows_[u0 + i];
                uint64_t foff = base_file_offset + rid * row_bytes;
                uint64_t aoff = foff & ~4095ULL;
                uint32_t ipo  = uint32_t(foff - aoff);
                size_t   rlen = (size_t(ipo) + row_bytes + 4095ULL) & ~4095ULL;
                ops[i].dst    = bounce_buf_ + size_t(i) * BOUNCE_SLOT_BYTES;
                ops[i].len    = rlen;
                ops[i].offset = aoff;
                in_page_off[i] = ipo;
            }
            reader.read_batch(ops, nu);

            for (int i = 0; i < nu; ++i) {
                uint64_t rid = uniq_rows_[u0 + i];
                const uint8_t* raw = bounce_buf_ + size_t(i) * BOUNCE_SLOT_BYTES + in_page_off[i];
                if (cache_enabled) {
                    size_t s = set_index(rid);
                    size_t base_w = s * WAYS;
                    int victim = -1;
                    for (int w = 0; w < WAYS; ++w) {
                        if (tags_[base_w + w] == UINT64_MAX) { victim = w; break; }
                    }
                    if (victim < 0) victim = pick_plru_victim(plru_[s]);
                    tags_[base_w + victim] = rid;
                    std::memcpy(data_.data() + (base_w + victim) * row_bytes, raw, row_bytes);
                    touch_plru(plru_[s], victim);
                }
                for (int mi = uniq_head_[u0 + i]; mi >= 0; mi = miss_next_[mi]) {
                    dequant_row(raw, miss_refs_[mi].dst);
                }
            }
        }

        total_io_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }

    size_t resident_ram_bytes() const {
        return tags_.size() * sizeof(uint64_t) + data_.size() + plru_.size() +
               (bounce_buf_ ? size_t(MAX_BATCH_IO) * BOUNCE_SLOT_BYTES : 0);
    }

    double hit_rate() const {
        return total_lookups ? (double(total_hits) / double(total_lookups)) : 0.0;
    }

private:
    uint8_t*               bounce_buf_ = nullptr;
    std::vector<uint64_t>  tags_;
    std::vector<uint8_t>   data_;
    std::vector<uint8_t>   plru_;

    struct MissRefInternal {
        uint64_t row_id;
        float*   dst;
        int      uniq_idx;
    };
    std::vector<MissRefInternal>         miss_refs_;
    std::vector<uint64_t>                uniq_rows_;
    std::unordered_map<uint64_t, int>    uniq_map_;
    std::vector<int>                     uniq_head_;
    std::vector<int>                     miss_next_;
};

} // namespace halo
