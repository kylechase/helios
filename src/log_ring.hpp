#pragma once
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <functional>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace halo {

struct LogEntry {
    uint64_t    seq = 0;
    int64_t     ts_ms = 0;
    std::string source; // "hub", model_id, "npu", etc.
    std::string level;  // "info", "warn", "error"
    std::string line;
};

struct LoadProgressUpdate {
    bool        matched = false;
    int         pct = 0;
    std::string stage;
};

// Parse Helios / llama-server stderr lines into structured load progress milestones.
inline LoadProgressUpdate parse_worker_load_progress(const std::string& line) {
    LoadProgressUpdate u;
    if (line.find("Skipping absent split shard") != std::string::npos ||
        line.find("Mode 1 PLE NVMe cache") != std::string::npos) {
        u.matched = true; u.pct = 15; u.stage = "Opening GGUF & PLE NVMe cache";
    } else if (line.find("repacked dense weights") != std::string::npos) {
        u.matched = true; u.pct = 30; u.stage = "Repacked dense projections";
    } else if (line.find("repacked full LM head") != std::string::npos) {
        u.matched = true; u.pct = 40; u.stage = "Repacked LM head";
    } else if (line.find("built fast draft LM head") != std::string::npos) {
        u.matched = true; u.pct = 45; u.stage = "Repacking MoE experts...";
    } else if (line.find("repacked") != std::string::npos && line.find("MoE experts") != std::string::npos) {
        u.matched = true; u.pct = 82; u.stage = "Repacked MoE experts";
    } else if (line.find("released") != std::string::npos && line.find("old mmap") != std::string::npos) {
        u.matched = true; u.pct = 88; u.stage = "Released source mmaps";
    } else if (line.find("loaded") != std::string::npos && line.find("layers") != std::string::npos) {
        u.matched = true; u.pct = 92; u.stage = "Core model loaded";
    } else if (line.find("helios-dflash") != std::string::npos && line.find("Loaded") != std::string::npos) {
        u.matched = true; u.pct = 95; u.stage = "Loaded DFlash2 drafter";
    } else if (line.find("loaded vision mmproj") != std::string::npos) {
        u.matched = true; u.pct = 97; u.stage = "Loaded Vision encoder";
    } else if (line.find("OpenAI server listening") != std::string::npos ||
               line.find("server is listening on") != std::string::npos) {
        u.matched = true; u.pct = 100; u.stage = "Ready";
    }
    return u;
}

class LogRingBuffer {
public:
    using ListenerFn = std::function<void(const LogEntry&)>;

    explicit LogRingBuffer(size_t max_per_source = 1500, size_t max_global = 4000)
        : max_per_source_(max_per_source), max_global_(max_global) {}

    uint64_t push(const std::string& source, const std::string& raw_line, const std::string& level_hint = "") {
        std::string line = raw_line;
        while (!line.empty() && (line.back() == '\r' || line.back() == '\n')) line.pop_back();
        if (line.empty()) return 0;

        std::string lvl = level_hint;
        if (lvl.empty()) {
            if (line.find("FATAL") != std::string::npos || line.find("ERROR") != std::string::npos ||
                line.find("error:") != std::string::npos) {
                lvl = "error";
            } else if (line.find("WARN") != std::string::npos || line.find("warning:") != std::string::npos) {
                lvl = "warn";
            } else {
                lvl = "info";
            }
        }

        LogEntry e;
        e.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::system_clock::now().time_since_epoch()).count();
        e.source = source;
        e.level = std::move(lvl);
        e.line = std::move(line);

        std::vector<ListenerFn> cbs;
        {
            std::lock_guard<std::mutex> lk(mu_);
            e.seq = ++seq_;
            global_.push_back(e);
            while (global_.size() > max_global_) global_.pop_front();
            auto& dq = by_source_[source];
            dq.push_back(e);
            while (dq.size() > max_per_source_) dq.pop_front();
            cbs.reserve(listeners_.size());
            for (const auto& kv : listeners_) cbs.push_back(kv.second);
        }
        for (const auto& cb : cbs) {
            if (cb) cb(e);
        }
        return e.seq;
    }

    std::vector<LogEntry> recent(const std::string& source = "", size_t limit = 200, uint64_t since_seq = 0) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<LogEntry> out;
        const std::deque<LogEntry>* src = &global_;
        if (!source.empty() && source != "all") {
            auto it = by_source_.find(source);
            if (it == by_source_.end()) return out;
            src = &it->second;
        }
        for (const auto& e : *src) {
            if (e.seq > since_seq) out.push_back(e);
        }
        if (limit > 0 && out.size() > limit) {
            out.erase(out.begin(), out.end() - ptrdiff_t(limit));
        }
        return out;
    }

    std::vector<std::string> sources() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> out;
        out.reserve(by_source_.size());
        for (const auto& kv : by_source_) out.push_back(kv.first);
        std::sort(out.begin(), out.end());
        return out;
    }

    uint64_t add_listener(ListenerFn fn) {
        std::lock_guard<std::mutex> lk(mu_);
        uint64_t id = ++next_listener_id_;
        listeners_[id] = std::move(fn);
        return id;
    }

    void remove_listener(uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        listeners_.erase(id);
    }

private:
    size_t max_per_source_;
    size_t max_global_;
    mutable std::mutex mu_;
    uint64_t seq_ = 0;
    uint64_t next_listener_id_ = 0;
    std::deque<LogEntry> global_;
    std::unordered_map<std::string, std::deque<LogEntry>> by_source_;
    std::unordered_map<uint64_t, ListenerFn> listeners_;
};

} // namespace halo
