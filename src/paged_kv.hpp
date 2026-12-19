#pragma once
// ============================================================================
// Helios Multi-Slot Paged KV Block Pool with Content-Addressed Prefix Sharing
// Supports up to 8 concurrent logical slots sharing immutable system-prompt /
// conversation prefix blocks via copy-on-write refcounting + LRU eviction.
// ============================================================================

#include <algorithm>
#include <array>
#include <cstdint>
#include <list>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace halo {

struct PagedKvBlock {
    int32_t  phys_id = -1;
    uint64_t prefix_hash = 0; // FNV-1a chain hash of all tokens up to and including this full block
    int32_t  token_count = 0; // 0..block_size
    int32_t  ref_count = 0;   // number of active slots referencing this physical block
    bool     sealed = false;  // true once full (token_count == block_size) -> eligible for sharing!
    std::list<int32_t>::iterator lru_it;
    bool     in_lru = false;
};

struct PagedKvStats {
    int32_t  block_size = 64;
    int32_t  total_blocks = 0;
    int32_t  used_blocks = 0;
    int32_t  shared_blocks = 0;   // physical blocks with ref_count >= 2
    int32_t  cached_blocks = 0;   // unreferenced sealed prefix blocks retained in LRU
    int32_t  active_slots = 0;
    uint64_t prefix_block_hits = 0;
    uint64_t prefix_block_misses = 0;
    uint64_t cow_splits = 0;
    uint64_t evictions = 0;
    double   memory_saved_ratio = 0.0;
};

class PagedKvBlockPool {
public:
    static constexpr int kMaxLogicalSlots = 8;

    explicit PagedKvBlockPool(int32_t num_blocks = 2048, int32_t block_size = 64)
        : block_size_(std::max<int32_t>(16, block_size)) {
        init(num_blocks, block_size_);
    }

    void init(int32_t num_blocks, int32_t block_size = 64) {
        std::lock_guard<std::mutex> lk(mu_);
        block_size_ = std::max<int32_t>(16, block_size);
        blocks_.clear();
        blocks_.resize(size_t(std::max<int32_t>(1, num_blocks)));
        free_list_.clear();
        lru_unreferenced_.clear();
        hash_to_block_.clear();
        for (auto& st : slot_tables_) st.clear();
        for (int32_t i = 0; i < int32_t(blocks_.size()); ++i) {
            blocks_[size_t(i)].phys_id = i;
            free_list_.push_back(i);
        }
        hits_ = misses_ = cow_splits_ = evictions_ = 0;
    }

    int32_t block_size() const { return block_size_; }
    int32_t total_blocks() const { return int32_t(blocks_.size()); }

    // Hash a full block chained with the parent prefix hash (collision-resistant 64-bit FNV-1a + splitmix)
    static uint64_t hash_block(uint64_t parent_hash, const int32_t* tokens, int32_t count) {
        uint64_t h = parent_hash ^ 0xCBF29CE484222325ULL;
        for (int32_t i = 0; i < count; ++i) {
            uint64_t x = uint64_t(uint32_t(tokens[i])) + 0x9E3779B97F4A7C15ULL;
            x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ULL;
            x = (x ^ (x >> 27)) * 0x94D049BB133111EBULL;
            h ^= x ^ (x >> 31);
            h *= 0x100000001B3ULL;
        }
        return h ? h : 1ULL;
    }

    struct BindResult {
        bool     ok = false;
        int32_t  cached_tokens = 0;       // tokens satisfied directly from shared/cached prefix blocks!
        int32_t  allocated_blocks = 0;    // total blocks now mapped to this slot
        std::vector<int32_t> block_table; // physical block IDs in logical order
    };

    // Bind a logical slot (0..kMaxLogicalSlots-1) to `prompt_ids`, reusing any matching sealed
    // prefix blocks across all active slots AND cached LRU blocks, allocating fresh blocks for the tail.
    BindResult bind_slot_prompt(int slot_id, const std::vector<int32_t>& prompt_ids) {
        std::lock_guard<std::mutex> lk(mu_);
        BindResult res;
        if (slot_id < 0 || slot_id >= kMaxLogicalSlots) return res;

        release_slot_locked(slot_id);

        const int32_t n_tok = int32_t(prompt_ids.size());
        const int32_t n_full = n_tok / block_size_;
        const int32_t rem = n_tok % block_size_;
        const int32_t total_needed = n_full + (rem > 0 ? 1 : 0);

        auto& tbl = slot_tables_[size_t(slot_id)];
        tbl.reserve(size_t(total_needed));

        uint64_t chain_h = 0;
        bool prefix_matching = true;

        for (int32_t b = 0; b < n_full; ++b) {
            chain_h = hash_block(chain_h, prompt_ids.data() + size_t(b) * size_t(block_size_), block_size_);
            if (prefix_matching) {
                auto it = hash_to_block_.find(chain_h);
                if (it != hash_to_block_.end()) {
                    int32_t pid = it->second;
                    auto& blk = blocks_[size_t(pid)];
                    if (blk.in_lru) {
                        lru_unreferenced_.erase(blk.lru_it);
                        blk.in_lru = false;
                    }
                    blk.ref_count++;
                    tbl.push_back(pid);
                    res.cached_tokens += block_size_;
                    hits_++;
                    continue;
                }
                prefix_matching = false;
            }
            misses_++;
            int32_t pid = alloc_block_locked();
            if (pid < 0) {
                release_slot_locked(slot_id);
                return BindResult{};
            }
            auto& blk = blocks_[size_t(pid)];
            blk.prefix_hash = chain_h;
            blk.token_count = block_size_;
            blk.ref_count = 1;
            blk.sealed = true;
            hash_to_block_[chain_h] = pid;
            tbl.push_back(pid);
        }

        if (rem > 0) {
            int32_t pid = alloc_block_locked();
            if (pid < 0) {
                release_slot_locked(slot_id);
                return BindResult{};
            }
            auto& blk = blocks_[size_t(pid)];
            blk.prefix_hash = 0;
            blk.token_count = rem;
            blk.ref_count = 1;
            blk.sealed = false;
            tbl.push_back(pid);
        }

        res.ok = true;
        res.allocated_blocks = int32_t(tbl.size());
        res.block_table = tbl;
        return res;
    }

    // Append a generated token to `slot_id`: performs Copy-on-Write if the tail block is shared,
    // or allocates a new physical block when crossing a block boundary.
    int32_t append_token(int slot_id, int32_t token_id, int32_t* cow_src_phys_out = nullptr) {
        (void)token_id;
        std::lock_guard<std::mutex> lk(mu_);
        if (cow_src_phys_out) *cow_src_phys_out = -1;
        if (slot_id < 0 || slot_id >= kMaxLogicalSlots) return -1;
        auto& tbl = slot_tables_[size_t(slot_id)];
        if (tbl.empty() || blocks_[size_t(tbl.back())].token_count >= block_size_) {
            int32_t pid = alloc_block_locked();
            if (pid < 0) return -1;
            auto& blk = blocks_[size_t(pid)];
            blk.prefix_hash = 0;
            blk.token_count = 1;
            blk.ref_count = 1;
            blk.sealed = false;
            tbl.push_back(pid);
            return pid;
        }
        int32_t tail_id = tbl.back();
        auto& tail = blocks_[size_t(tail_id)];
        if (tail.ref_count > 1) {
            // Copy-on-Write split for shared tail block
            int32_t npid = alloc_block_locked();
            if (npid < 0) return -1;
            if (cow_src_phys_out) *cow_src_phys_out = tail_id;
            tail.ref_count--;
            auto& nblk = blocks_[size_t(npid)];
            nblk.prefix_hash = 0;
            nblk.token_count = tail.token_count + 1;
            nblk.ref_count = 1;
            nblk.sealed = false;
            tbl.back() = npid;
            cow_splits_++;
            return npid;
        }
        tail.token_count++;
        return tail_id;
    }

    // Release a logical slot when its request finishes; sealed prefix blocks remain cached in LRU!
    void release_slot(int slot_id) {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id >= 0 && slot_id < kMaxLogicalSlots) {
            release_slot_locked(slot_id);
        }
    }

    std::vector<int32_t> get_block_table(int slot_id) const {
        std::lock_guard<std::mutex> lk(mu_);
        if (slot_id < 0 || slot_id >= kMaxLogicalSlots) return {};
        return slot_tables_[size_t(slot_id)];
    }

    // Find another active slot sharing the longest full-block prefix with `prompt_ids`.
    // Returns {peer_slot_id, matched_tokens} (or {-1, 0} if none).
    std::pair<int, int32_t> find_best_peer_slot(int exclude_slot, const std::vector<int32_t>& prompt_ids) const {
        std::lock_guard<std::mutex> lk(mu_);
        const int32_t n_full = int32_t(prompt_ids.size()) / block_size_;
        if (n_full <= 0) return {-1, 0};
        std::vector<uint64_t> hashes(static_cast<size_t>(n_full));
        uint64_t ch = 0;
        for (int32_t b = 0; b < n_full; ++b) {
            ch = hash_block(ch, prompt_ids.data() + size_t(b) * size_t(block_size_), block_size_);
            hashes[size_t(b)] = ch;
        }
        int best_slot = -1;
        int32_t best_blocks = 0;
        for (int s = 0; s < kMaxLogicalSlots; ++s) {
            if (s == exclude_slot) continue;
            const auto& tbl = slot_tables_[size_t(s)];
            if (tbl.empty()) continue;
            int32_t matched = 0;
            const int32_t lim = std::min<int32_t>(n_full, int32_t(tbl.size()));
            for (int32_t b = 0; b < lim; ++b) {
                const auto& blk = blocks_[size_t(tbl[size_t(b)])];
                if (!blk.sealed || blk.prefix_hash != hashes[size_t(b)]) break;
                matched++;
            }
            if (matched > best_blocks) {
                best_blocks = matched;
                best_slot = s;
            }
        }
        return {best_slot, best_blocks * block_size_};
    }

    std::string render_prometheus() const {
        auto s = stats();
        std::ostringstream o;
        o << "# HELP helios_paged_kv_blocks_total Total physical KV blocks in PagedKvBlockPool.\n"
          << "# TYPE helios_paged_kv_blocks_total gauge\n"
          << "helios_paged_kv_blocks_total " << s.total_blocks << "\n"
          << "# HELP helios_paged_kv_blocks_used Active physical KV blocks currently referenced.\n"
          << "# TYPE helios_paged_kv_blocks_used gauge\n"
          << "helios_paged_kv_blocks_used " << s.used_blocks << "\n"
          << "# HELP helios_paged_kv_blocks_shared Physical KV blocks shared across >=2 slots.\n"
          << "# TYPE helios_paged_kv_blocks_shared gauge\n"
          << "helios_paged_kv_blocks_shared " << s.shared_blocks << "\n"
          << "# HELP helios_paged_kv_prefix_hits_total Content-addressed prefix block hits.\n"
          << "# TYPE helios_paged_kv_prefix_hits_total counter\n"
          << "helios_paged_kv_prefix_hits_total " << s.prefix_block_hits << "\n"
          << "# HELP helios_paged_kv_memory_saved_ratio Fraction of KV blocks saved via prefix sharing.\n"
          << "# TYPE helios_paged_kv_memory_saved_ratio gauge\n"
          << "helios_paged_kv_memory_saved_ratio " << s.memory_saved_ratio << "\n";
        return o.str();
    }

    PagedKvStats stats() const {
        std::lock_guard<std::mutex> lk(mu_);
        PagedKvStats st;
        st.block_size = block_size_;
        st.total_blocks = int32_t(blocks_.size());
        st.prefix_block_hits = hits_;
        st.prefix_block_misses = misses_;
        st.cow_splits = cow_splits_;
        st.evictions = evictions_;

        int64_t logical_refs = 0;
        for (const auto& t : slot_tables_) {
            if (!t.empty()) {
                st.active_slots++;
                logical_refs += int64_t(t.size());
            }
        }
        for (const auto& b : blocks_) {
            if (b.ref_count > 0) {
                st.used_blocks++;
                if (b.ref_count >= 2) st.shared_blocks++;
            } else if (b.in_lru) {
                st.cached_blocks++;
            }
        }
        if (logical_refs > 0 && st.used_blocks <= logical_refs) {
            st.memory_saved_ratio = double(logical_refs - st.used_blocks) / double(logical_refs);
        }
        return st;
    }

    std::string stats_json() const {
        auto s = stats();
        std::ostringstream o;
        o << "{\"block_size\":" << s.block_size
          << ",\"total_blocks\":" << s.total_blocks
          << ",\"used_blocks\":" << s.used_blocks
          << ",\"shared_blocks\":" << s.shared_blocks
          << ",\"cached_blocks\":" << s.cached_blocks
          << ",\"active_slots\":" << s.active_slots
          << ",\"prefix_block_hits\":" << s.prefix_block_hits
          << ",\"prefix_block_misses\":" << s.prefix_block_misses
          << ",\"cow_splits\":" << s.cow_splits
          << ",\"evictions\":" << s.evictions
          << ",\"memory_saved_ratio\":" << s.memory_saved_ratio << "}";
        return o.str();
    }

private:
    int32_t alloc_block_locked() {
        if (!free_list_.empty()) {
            int32_t pid = free_list_.back();
            free_list_.pop_back();
            return pid;
        }
        if (!lru_unreferenced_.empty()) {
            int32_t pid = lru_unreferenced_.back();
            lru_unreferenced_.pop_back();
            auto& blk = blocks_[size_t(pid)];
            blk.in_lru = false;
            if (blk.sealed && blk.prefix_hash != 0) {
                auto it = hash_to_block_.find(blk.prefix_hash);
                if (it != hash_to_block_.end() && it->second == pid) hash_to_block_.erase(it);
            }
            blk.prefix_hash = 0;
            blk.token_count = 0;
            blk.sealed = false;
            evictions_++;
            return pid;
        }
        return -1;
    }

    void release_slot_locked(int slot_id) {
        auto& tbl = slot_tables_[size_t(slot_id)];
        for (int32_t pid : tbl) {
            auto& blk = blocks_[size_t(pid)];
            if (blk.ref_count > 0) blk.ref_count--;
            if (blk.ref_count == 0) {
                if (blk.sealed && blk.prefix_hash != 0) {
                    lru_unreferenced_.push_front(pid);
                    blk.lru_it = lru_unreferenced_.begin();
                    blk.in_lru = true;
                } else {
                    blk.prefix_hash = 0;
                    blk.token_count = 0;
                    blk.sealed = false;
                    free_list_.push_back(pid);
                }
            }
        }
        tbl.clear();
    }

    mutable std::mutex mu_;
    int32_t block_size_ = 64;
    std::vector<PagedKvBlock> blocks_;
    std::vector<int32_t> free_list_;
    std::list<int32_t> lru_unreferenced_;
    std::unordered_map<uint64_t, int32_t> hash_to_block_;
    std::array<std::vector<int32_t>, kMaxLogicalSlots> slot_tables_;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t cow_splits_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace halo
