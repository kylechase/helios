#pragma once
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <filesystem>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

namespace halo {

// ============================================================================
// Persistent NVMe Multi-Checkpoint Prefix Cache (DiskStore)
//
// Inspired by gufo-org/gufo's DiskStore retention & checkpoint architecture
// (MIT License), tailored to Helios's hybrid Qwen4-35B-A3B state layout:
//   - Recurrent state snapshot: PLE conv + 30 GDN (conv+ssm) + MTP hidden (~63.3 MiB)
//   - Attention KV/indexer caches: 10 QSA + blk.40 MTP (~28.2 KiB / token)
//
// Key properties:
//   1. Survives container restarts and llama-swap model evictions.
//   2. Stores multiple conversations & mid-prompt checkpoints (e.g. shared system
//      prompt, every 16K tokens, and end-of-prefill).
//   3. Asynchronous background writer with atomic tmp->rename (zero response stall).
//   4. Frontier-preserving LRU byte-budget eviction: superseded ancestor checkpoints
//      are evicted before active conversation frontiers.
// ============================================================================
struct PrefixDiskCache {
    static constexpr char kMagic[8] = {'H', 'E', 'L', 'I', 'O', 'S', 'C', 'K'};
    static constexpr uint32_t kVersion = 1;

    struct Header {
        char     magic[8];
        uint32_t version;
        uint32_t n_tokens;
        uint32_t mtp_kv_len;
        uint32_t n_recr_layers;
        uint32_t n_attn_layers;
        uint32_t kv_quant_mode; // 0 = FP16 KV (backwards-compatible with reserved=0), 1 = Q8_0 KV
        uint64_t model_fp;
        uint64_t token_hash;
        uint64_t payload_bytes;
    };
    static_assert(sizeof(Header) == 56, "Checkpoint Header size check");

    struct Entry {
        std::string path;
        uint64_t    token_hash = 0;
        uint32_t    n_tokens = 0;
        uint32_t    mtp_kv_len = 0;
        uint32_t    kv_quant_mode = 0;
        uint64_t    payload_bytes = 0;
        uint64_t    file_bytes = 0;
        uint64_t    last_used = 0;
        std::vector<int32_t> tokens;
    };

    struct PendingWrite {
        uint64_t token_hash = 0;
        uint32_t mtp_kv_len = 0;
        uint32_t n_recr_layers = 0;
        uint32_t n_attn_layers = 0;
        uint32_t kv_quant_mode = 0;
        std::vector<int32_t> tokens;
        std::shared_ptr<const std::vector<uint8_t>> payload;
    };

    bool        enabled = false;
    std::string dir;
    uint64_t    max_bytes = 32ULL * 1024ULL * 1024ULL * 1024ULL; // 32 GiB default
    uint64_t    model_fp = 0;
    uint32_t    active_kv_quant_mode = 0;

    mutable std::mutex mu;
    std::vector<Entry> entries;
    uint64_t total_bytes = 0;
    uint64_t lru_clock = 1;

    // Telemetry
    uint64_t total_hits = 0;
    uint64_t total_saves = 0;
    uint64_t total_evictions = 0;
    uint64_t total_tokens_restored = 0;
    double   total_load_ms = 0.0;
    double   total_save_ms = 0.0;

    // Async background writer thread
    std::mutex              wq_mu;
    std::condition_variable wq_cv;
    std::deque<PendingWrite> write_queue;
    std::atomic<bool>       writer_running{false};
    std::thread             writer_thread;
    static constexpr size_t kMaxPendingWrites = 2;

    ~PrefixDiskCache() { shutdown(); }

    static uint64_t fnv1a_bytes(const void* data, size_t n, uint64_t seed = 14695981039346656037ULL) {
        const auto* p = static_cast<const uint8_t*>(data);
        uint64_t h = seed;
        for (size_t i = 0; i < n; ++i) {
            h ^= uint64_t(p[i]);
            h *= 1099511628211ULL;
        }
        return h;
    }

    static uint64_t hash_tokens(const std::vector<int32_t>& toks) {
        return fnv1a_bytes(toks.data(), toks.size() * sizeof(int32_t));
    }

    static uint64_t compute_model_fp(const std::string& model_name, uint64_t file_size,
                                     int n_layer, int n_vocab, int max_ctx) {
        uint64_t h = fnv1a_bytes(model_name.data(), model_name.size());
        h = fnv1a_bytes(&file_size, sizeof(file_size), h);
        h = fnv1a_bytes(&n_layer, sizeof(n_layer), h);
        h = fnv1a_bytes(&n_vocab, sizeof(n_vocab), h);
        h = fnv1a_bytes(&max_ctx, sizeof(max_ctx), h);
        return h;
    }

    static bool write_all_fd(int fd, const void* data, size_t len) {
        const auto* p = static_cast<const uint8_t*>(data);
        size_t off = 0;
        while (off < len) {
            ssize_t n = ::write(fd, p + off, len - off);
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            off += size_t(n);
        }
        return true;
    }

    static bool pread_all_fd(int fd, void* data, size_t len, off_t offset) {
        auto* p = static_cast<uint8_t*>(data);
        size_t off = 0;
        while (off < len) {
            ssize_t n = ::pread(fd, p + off, len - off, offset + off_t(off));
            if (n < 0) {
                if (errno == EINTR) continue;
                return false;
            }
            if (n == 0) return false;
            off += size_t(n);
        }
        return true;
    }

    bool init(const std::string& cache_dir, uint64_t budget_bytes, uint64_t fp, uint32_t kv_quant_mode = 0) {
        shutdown();
        if (cache_dir.empty() || budget_bytes == 0) {
            enabled = false;
            return false;
        }
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::create_directories(cache_dir, ec);
        if (ec) {
            fprintf(stderr, "[helios-cache] Failed to create disk cache dir %s: %s\n",
                    cache_dir.c_str(), ec.message().c_str());
            enabled = false;
            return false;
        }
        dir = cache_dir;
        max_bytes = budget_bytes;
        model_fp = fp;
        active_kv_quant_mode = kv_quant_mode;

        {
            std::lock_guard<std::mutex> lk(mu);
            entries.clear();
            total_bytes = 0;
            lru_clock = 1;
            for (const auto& de : fs::directory_iterator(dir, ec)) {
                if (!de.is_regular_file(ec)) continue;
                auto p = de.path();
                if (p.extension() == ".tmp") {
                    fs::remove(p, ec);
                    continue;
                }
                if (p.extension() != ".hck") continue;
                Entry e;
                if (inspect_file(p.string(), e)) {
                    total_bytes += e.file_bytes;
                    entries.push_back(std::move(e));
                } else {
                    // Remove incompatible/corrupt checkpoint file cleanly
                    fs::remove(p, ec);
                }
            }
            // Assign monotonic LRU timestamps ordered by mtime (or file order)
            for (auto& e : entries) e.last_used = lru_clock++;
            evict_to_budget_locked(0);
        }

        writer_running.store(true);
        writer_thread = std::thread([this]() { writer_loop(); });
        enabled = true;
        fprintf(stderr, "[helios-cache] NVMe DiskStore ready: dir=%s budget=%.1f GiB recovered=%zu checkpoints (%.2f GiB)\n",
                dir.c_str(), max_bytes / (1024.0 * 1024.0 * 1024.0),
                entries.size(), total_bytes / (1024.0 * 1024.0 * 1024.0));
        return true;
    }

    void shutdown() {
        if (writer_running.exchange(false)) {
            {
                std::lock_guard<std::mutex> lk(wq_mu);
                wq_cv.notify_all();
            }
            if (writer_thread.joinable()) writer_thread.join();
        }
        enabled = false;
    }

    // Wait for any in-flight async writes to finish (useful for tests & clean shutdown)
    void flush_writes() {
        while (true) {
            {
                std::lock_guard<std::mutex> lk(wq_mu);
                if (write_queue.empty()) break;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
    }

    bool inspect_file(const std::string& path, Entry& out) const {
        struct stat st{};
        if (::stat(path.c_str(), &st) != 0 || st.st_size < off_t(sizeof(Header))) return false;
        int fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        Header hdr{};
        bool ok = pread_all_fd(fd, &hdr, sizeof(hdr), 0);
        if (!ok || std::memcmp(hdr.magic, kMagic, 8) != 0 || hdr.version != kVersion ||
            hdr.model_fp != model_fp || hdr.kv_quant_mode != active_kv_quant_mode) {
            ::close(fd);
            return false;
        }
        uint64_t tok_bytes = uint64_t(hdr.n_tokens) * sizeof(int32_t);
        uint64_t expected_size = sizeof(Header) + tok_bytes + hdr.payload_bytes;
        if (uint64_t(st.st_size) != expected_size || hdr.n_tokens == 0) {
            ::close(fd);
            return false;
        }
        out.tokens.resize(hdr.n_tokens);
        ok = pread_all_fd(fd, out.tokens.data(), size_t(tok_bytes), off_t(sizeof(Header)));
        ::close(fd);
        if (!ok || hash_tokens(out.tokens) != hdr.token_hash) return false;

        out.path = path;
        out.token_hash = hdr.token_hash;
        out.n_tokens = hdr.n_tokens;
        out.mtp_kv_len = hdr.mtp_kv_len;
        out.kv_quant_mode = hdr.kv_quant_mode;
        out.payload_bytes = hdr.payload_bytes;
        out.file_bytes = expected_size;
        return true;
    }

    // Find the longest strict-prefix checkpoint on disk strictly longer than `min_len`.
    // Returns true and populates `out_entry` if found (updates LRU recency).
    bool find_best_prefix(const std::vector<int32_t>& prompt_ids, size_t min_len, Entry& out_entry) {
        if (!enabled) return false;
        std::lock_guard<std::mutex> lk(mu);
        int best_idx = -1;
        size_t best_len = min_len;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (e.tokens.size() <= best_len || e.tokens.size() >= prompt_ids.size()) continue;
            if (std::equal(e.tokens.begin(), e.tokens.end(), prompt_ids.begin())) {
                best_len = e.tokens.size();
                best_idx = int(i);
            }
        }
        if (best_idx < 0) return false;
        entries[size_t(best_idx)].last_used = lru_clock++;
        out_entry = entries[size_t(best_idx)];
        return true;
    }

    // Load the binary payload of a matched checkpoint into `out_payload`.
    bool load_payload(const Entry& entry, std::vector<uint8_t>& out_payload) {
        auto t0 = std::chrono::steady_clock::now();
        int fd = ::open(entry.path.c_str(), O_RDONLY);
        if (fd < 0) return false;
        off_t payload_off = off_t(sizeof(Header)) + off_t(size_t(entry.n_tokens) * sizeof(int32_t));
        out_payload.resize(size_t(entry.payload_bytes));
        bool ok = pread_all_fd(fd, out_payload.data(), size_t(entry.payload_bytes), payload_off);
        ::close(fd);
        if (!ok) {
            out_payload.clear();
            return false;
        }
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(mu);
            total_hits++;
            total_tokens_restored += entry.n_tokens;
            total_load_ms += ms;
        }
        return true;
    }

    bool has_exact_prefix(const std::vector<int32_t>& tokens) const {
        if (!enabled) return false;
        uint64_t h = hash_tokens(tokens);
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& e : entries) {
            if (e.token_hash == h && e.tokens == tokens) return true;
        }
        return false;
    }

    // Enqueue a checkpoint payload (shared_ptr avoids copying when also stored in Tier-1.5 RAM cache).
    bool enqueue_save_shared(std::vector<int32_t> tokens, uint32_t mtp_kv_len,
                             uint32_t n_recr_layers, uint32_t n_attn_layers,
                             std::shared_ptr<const std::vector<uint8_t>> payload) {
        if (!enabled || tokens.empty() || !payload || payload->empty()) return false;
        uint64_t th = hash_tokens(tokens);
        {
            std::lock_guard<std::mutex> lk(mu);
            for (auto& e : entries) {
                if (e.token_hash == th && e.tokens == tokens) {
                    e.last_used = lru_clock++;
                    return false; // already persisted on disk!
                }
            }
        }
        uint64_t est_bytes = sizeof(Header) + tokens.size() * sizeof(int32_t) + payload->size();
        if (est_bytes > max_bytes) return false; // single checkpoint exceeds total disk budget

        PendingWrite pw;
        pw.token_hash = th;
        pw.mtp_kv_len = mtp_kv_len;
        pw.n_recr_layers = n_recr_layers;
        pw.n_attn_layers = n_attn_layers;
        pw.kv_quant_mode = active_kv_quant_mode;
        pw.tokens = std::move(tokens);
        pw.payload = std::move(payload);

        {
            std::lock_guard<std::mutex> lk(wq_mu);
            // If an older shorter prefix of this same conversation is still queued, supersede it!
            for (auto it = write_queue.begin(); it != write_queue.end(); ) {
                if (it->tokens.size() <= pw.tokens.size() &&
                    std::equal(it->tokens.begin(), it->tokens.end(), pw.tokens.begin())) {
                    it = write_queue.erase(it);
                } else {
                    ++it;
                }
            }
            while (write_queue.size() >= kMaxPendingWrites) {
                write_queue.pop_front();
            }
            write_queue.push_back(std::move(pw));
        }
        wq_cv.notify_one();
        return true;
    }

    // Backwards-compatible wrapper accepting an owned payload vector.
    bool enqueue_save(std::vector<int32_t> tokens, uint32_t mtp_kv_len,
                      uint32_t n_recr_layers, uint32_t n_attn_layers,
                      std::vector<uint8_t> payload) {
        return enqueue_save_shared(std::move(tokens), mtp_kv_len, n_recr_layers, n_attn_layers,
                                   std::make_shared<std::vector<uint8_t>>(std::move(payload)));
    }

    std::string stats_json() const {
        std::lock_guard<std::mutex> lk(mu);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "{\"enabled\":%s,\"entries\":%zu,\"used_gb\":%.3f,\"budget_gb\":%.2f,"
            "\"hits\":%llu,\"saves\":%llu,\"evictions\":%llu,"
            "\"tokens_restored\":%llu,\"load_ms\":%.1f,\"save_ms\":%.1f}",
            enabled ? "true" : "false",
            entries.size(),
            total_bytes / (1024.0 * 1024.0 * 1024.0),
            max_bytes / (1024.0 * 1024.0 * 1024.0),
            (unsigned long long)total_hits,
            (unsigned long long)total_saves,
            (unsigned long long)total_evictions,
            (unsigned long long)total_tokens_restored,
            total_load_ms, total_save_ms);
        return buf;
    }

private:
    // Check if entries[idx] is a strict prefix of any other stored checkpoint (superseded ancestor).
    bool is_superseded_locked(size_t idx) const {
        const auto& a = entries[idx].tokens;
        for (size_t j = 0; j < entries.size(); ++j) {
            if (j == idx) continue;
            const auto& b = entries[j].tokens;
            if (b.size() > a.size() && std::equal(a.begin(), a.end(), b.begin())) {
                return true;
            }
        }
        return false;
    }

    // Frontier-preserving LRU eviction: evict superseded ancestors before active conversation frontiers!
    void evict_to_budget_locked(uint64_t incoming_bytes) {
        namespace fs = std::filesystem;
        std::error_code ec;
        while (!entries.empty() && (total_bytes + incoming_bytes > max_bytes)) {
            int victim = -1;
            bool victim_superseded = false;
            uint64_t victim_lru = UINT64_MAX;
            for (size_t i = 0; i < entries.size(); ++i) {
                bool sup = is_superseded_locked(i);
                if (victim < 0 ||
                    (sup && !victim_superseded) ||
                    (sup == victim_superseded && entries[i].last_used < victim_lru)) {
                    victim = int(i);
                    victim_superseded = sup;
                    victim_lru = entries[i].last_used;
                }
            }
            if (victim < 0) break;
            fs::remove(entries[size_t(victim)].path, ec);
            total_bytes -= entries[size_t(victim)].file_bytes;
            entries.erase(entries.begin() + victim);
            total_evictions++;
        }
    }

    void write_one(PendingWrite&& pw) {
        auto t0 = std::chrono::steady_clock::now();
        char fname[96];
        std::snprintf(fname, sizeof(fname), "%016llx_%u.hck",
                      (unsigned long long)pw.token_hash, unsigned(pw.tokens.size()));
        std::string final_path = dir + "/" + fname;
        std::string tmp_path = final_path + ".tmp";

        Header hdr{};
        std::memcpy(hdr.magic, kMagic, 8);
        hdr.version = kVersion;
        hdr.n_tokens = uint32_t(pw.tokens.size());
        hdr.mtp_kv_len = pw.mtp_kv_len;
        hdr.n_recr_layers = pw.n_recr_layers;
        hdr.n_attn_layers = pw.n_attn_layers;
        hdr.kv_quant_mode = pw.kv_quant_mode;
        hdr.model_fp = model_fp;
        hdr.token_hash = pw.token_hash;
        hdr.payload_bytes = uint64_t(pw.payload->size());
        uint64_t fbytes = sizeof(Header) + uint64_t(pw.tokens.size()) * sizeof(int32_t) + hdr.payload_bytes;

        {
            std::lock_guard<std::mutex> lk(mu);
            evict_to_budget_locked(fbytes);
        }

        int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        if (fd < 0) return;
        bool ok = write_all_fd(fd, &hdr, sizeof(hdr)) &&
                  write_all_fd(fd, pw.tokens.data(), pw.tokens.size() * sizeof(int32_t)) &&
                  write_all_fd(fd, pw.payload->data(), pw.payload->size());
        ::close(fd);
        if (!ok || ::rename(tmp_path.c_str(), final_path.c_str()) != 0) {
            ::unlink(tmp_path.c_str());
            return;
        }

        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        {
            std::lock_guard<std::mutex> lk(mu);
            Entry e;
            e.path = final_path;
            e.token_hash = pw.token_hash;
            e.n_tokens = hdr.n_tokens;
            e.mtp_kv_len = hdr.mtp_kv_len;
            e.payload_bytes = hdr.payload_bytes;
            e.file_bytes = fbytes;
            e.last_used = lru_clock++;
            e.tokens = std::move(pw.tokens);
            total_bytes += fbytes;
            total_saves++;
            total_save_ms += ms;
            entries.push_back(std::move(e));
        }
        fprintf(stderr, "[helios-cache] Saved checkpoint %u tok (%.1f MiB) in %.1f ms -> %s\n",
                hdr.n_tokens, fbytes / (1024.0 * 1024.0), ms, fname);
    }

    void writer_loop() {
        while (true) {
            PendingWrite pw;
            {
                std::unique_lock<std::mutex> lk(wq_mu);
                wq_cv.wait(lk, [&]() { return !writer_running.load() || !write_queue.empty(); });
                if (write_queue.empty()) {
                    if (!writer_running.load()) break;
                    continue;
                }
                pw = std::move(write_queue.front());
                write_queue.pop_front();
            }
            write_one(std::move(pw));
        }
    }
};

// ============================================================================
// Tier-1.5 In-RAM Multi-Session Prefix Snapshot Cache (PrefixRamCache)
//
// Sits between Tier-1 GPU hot slots (2 slots) and Tier-2 NVMe DiskStore.
// Eliminates Tier-1 thrashing when 3+ concurrent/alternating sessions or system
// prompts share the server, restoring multi-thousand-token recurrent+KV states
// from host RAM in a few milliseconds with zero NVMe I/O.
// Uses the same frontier-preserving LRU eviction policy as PrefixDiskCache.
// ============================================================================
struct PrefixRamCache {
    struct Entry {
        uint64_t token_hash = 0;
        uint32_t n_tokens = 0;
        uint32_t mtp_kv_len = 0;
        uint32_t kv_quant_mode = 0;
        uint64_t last_used = 0;
        std::vector<int32_t> tokens;
        std::shared_ptr<const std::vector<uint8_t>> payload;
    };

    bool     enabled = false;
    uint64_t max_bytes = 1024ULL * 1024ULL * 1024ULL; // 1 GiB default
    uint32_t active_kv_quant_mode = 0;

    mutable std::mutex mu;
    std::vector<Entry> entries;
    uint64_t total_bytes = 0;
    uint64_t lru_clock = 1;

    uint64_t total_hits = 0;
    uint64_t total_saves = 0;
    uint64_t total_evictions = 0;
    uint64_t total_tokens_restored = 0;
    double   total_restore_ms = 0.0;

    bool init(uint64_t budget_bytes, uint32_t kv_quant_mode = 0) {
        std::lock_guard<std::mutex> lk(mu);
        entries.clear();
        total_bytes = 0;
        lru_clock = 1;
        active_kv_quant_mode = kv_quant_mode;
        max_bytes = budget_bytes;
        enabled = (budget_bytes > 0);
        if (enabled) {
            fprintf(stderr, "[helios-cache] Tier-1.5 RAM prefix cache ready: budget=%.0f MiB (kv=%s)\n",
                    max_bytes / (1024.0 * 1024.0), kv_quant_mode ? "q8_0" : "fp16");
        }
        return enabled;
    }

    bool has_exact_prefix(const std::vector<int32_t>& tokens) const {
        if (!enabled) return false;
        uint64_t h = PrefixDiskCache::hash_tokens(tokens);
        std::lock_guard<std::mutex> lk(mu);
        for (const auto& e : entries) {
            if (e.token_hash == h && e.tokens == tokens && e.kv_quant_mode == active_kv_quant_mode) return true;
        }
        return false;
    }

    // Find the longest strict-prefix snapshot in RAM strictly longer than `min_len`.
    bool find_best_prefix(const std::vector<int32_t>& prompt_ids, size_t min_len, Entry& out_entry) {
        if (!enabled) return false;
        std::lock_guard<std::mutex> lk(mu);
        int best_idx = -1;
        size_t best_len = min_len;
        for (size_t i = 0; i < entries.size(); ++i) {
            const auto& e = entries[i];
            if (e.kv_quant_mode != active_kv_quant_mode) continue;
            if (e.tokens.size() <= best_len || e.tokens.size() >= prompt_ids.size()) continue;
            if (std::equal(e.tokens.begin(), e.tokens.end(), prompt_ids.begin())) {
                best_len = e.tokens.size();
                best_idx = int(i);
            }
        }
        if (best_idx < 0) return false;
        entries[size_t(best_idx)].last_used = lru_clock++;
        out_entry = entries[size_t(best_idx)];
        return true;
    }

    void record_restore(uint32_t n_tokens, double ms) {
        std::lock_guard<std::mutex> lk(mu);
        total_hits++;
        total_tokens_restored += n_tokens;
        total_restore_ms += ms;
    }

    bool put(std::vector<int32_t> tokens, uint32_t mtp_kv_len,
             std::shared_ptr<const std::vector<uint8_t>> payload) {
        if (!enabled || tokens.empty() || !payload || payload->empty()) return false;
        const uint64_t pbytes = uint64_t(payload->size());
        if (pbytes > max_bytes) return false;
        uint64_t th = PrefixDiskCache::hash_tokens(tokens);
        std::lock_guard<std::mutex> lk(mu);
        for (auto& e : entries) {
            if (e.token_hash == th && e.tokens == tokens && e.kv_quant_mode == active_kv_quant_mode) {
                e.last_used = lru_clock++;
                return false;
            }
        }
        evict_to_budget_locked(pbytes);
        Entry e;
        e.token_hash = th;
        e.n_tokens = uint32_t(tokens.size());
        e.mtp_kv_len = mtp_kv_len;
        e.kv_quant_mode = active_kv_quant_mode;
        e.last_used = lru_clock++;
        e.tokens = std::move(tokens);
        e.payload = std::move(payload);
        total_bytes += pbytes;
        total_saves++;
        entries.push_back(std::move(e));
        return true;
    }

    std::string stats_json() const {
        std::lock_guard<std::mutex> lk(mu);
        char buf[512];
        std::snprintf(buf, sizeof(buf),
            "{\"enabled\":%s,\"entries\":%zu,\"used_mb\":%.1f,\"budget_mb\":%.1f,"
            "\"hits\":%llu,\"saves\":%llu,\"evictions\":%llu,"
            "\"tokens_restored\":%llu,\"restore_ms\":%.1f}",
            enabled ? "true" : "false",
            entries.size(),
            total_bytes / (1024.0 * 1024.0),
            max_bytes / (1024.0 * 1024.0),
            (unsigned long long)total_hits,
            (unsigned long long)total_saves,
            (unsigned long long)total_evictions,
            (unsigned long long)total_tokens_restored,
            total_restore_ms);
        return buf;
    }

private:
    bool is_superseded_locked(size_t idx) const {
        const auto& a = entries[idx].tokens;
        for (size_t j = 0; j < entries.size(); ++j) {
            if (j == idx) continue;
            const auto& b = entries[j].tokens;
            if (b.size() > a.size() && std::equal(a.begin(), a.end(), b.begin())) {
                return true;
            }
        }
        return false;
    }

    void evict_to_budget_locked(uint64_t incoming_bytes) {
        while (!entries.empty() && (total_bytes + incoming_bytes > max_bytes)) {
            int victim = -1;
            bool victim_superseded = false;
            uint64_t victim_lru = UINT64_MAX;
            for (size_t i = 0; i < entries.size(); ++i) {
                bool sup = is_superseded_locked(i);
                if (victim < 0 ||
                    (sup && !victim_superseded) ||
                    (sup == victim_superseded && entries[i].last_used < victim_lru)) {
                    victim = int(i);
                    victim_superseded = sup;
                    victim_lru = entries[i].last_used;
                }
            }
            if (victim < 0) break;
            total_bytes -= uint64_t(entries[size_t(victim)].payload->size());
            entries.erase(entries.begin() + victim);
            total_evictions++;
        }
    }
};

} // namespace halo
