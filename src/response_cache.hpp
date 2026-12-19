#pragma once
// ============================================================================
// Helios Exact Deterministic Response Cache & Cache Inspector
// - Caches non-streaming temperature==0 (or X-Helios-Cache: true) JSON responses
// - LRU eviction with per-entry pin protection, TTL expiration, and SHA-256 keys
// - Persists settings in <data_dir>/cache_config.json
// ============================================================================

#include "auth_audit.hpp"
#include "server.hpp"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <list>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <unordered_map>

namespace halo {

struct ResponseCacheConfig {
    bool enabled = false;
    bool cache_temp_zero_only = true;
    int  ttl_seconds = 3600;
    int  max_entries = 256;
    int  max_body_kb = 512;
};

struct ResponseCacheEntry {
    std::string key;
    std::string model;
    std::string endpoint;
    std::string prompt_preview;
    std::string response_json;
    int         status_code = 200;
    int64_t     created_ms = 0;
    int64_t     last_hit_ms = 0;
    int64_t     expires_ms = 0;
    uint64_t    hits = 0;
    bool        pinned = false;
    std::list<std::string>::iterator lru_it;
};

class ResponseCache {
public:
    void init(const std::string& data_dir) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_path_ = (data_dir.empty() ? "." : data_dir) + "/cache_config.json";
        load_cfg_locked();
    }

    ResponseCacheConfig get_config() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_;
    }

    std::string config_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        return config_json_locked();
    }

    bool update_config_from_json(const JsonVal& j) {
        if (j.type != JsonVal::J_OBJ) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (j.has("enabled") && j.at("enabled").type == JsonVal::J_BOOL) cfg_.enabled = j.at("enabled").b;
        if (j.has("cache_temp_zero_only") && j.at("cache_temp_zero_only").type == JsonVal::J_BOOL) {
            cfg_.cache_temp_zero_only = j.at("cache_temp_zero_only").b;
        }
        if (j.has("ttl_seconds") && j.at("ttl_seconds").type == JsonVal::J_NUM) {
            cfg_.ttl_seconds = std::clamp(int(j.at("ttl_seconds").num), 10, 86400 * 7);
        }
        if (j.has("max_entries") && j.at("max_entries").type == JsonVal::J_NUM) {
            cfg_.max_entries = std::clamp(int(j.at("max_entries").num), 1, 4096);
        }
        if (j.has("max_body_kb") && j.at("max_body_kb").type == JsonVal::J_NUM) {
            cfg_.max_body_kb = std::clamp(int(j.at("max_body_kb").num), 16, 4096);
        }
        evict_to_cap_locked();
        save_cfg_locked();
        return true;
    }

    // Check if an incoming /v1/* JSON request is eligible for exact response caching.
    bool compute_cache_key(const std::string& endpoint,
                           const std::string& req_body,
                           const std::map<std::string, std::string>& headers_lower,
                           std::string& key_out,
                           std::string& model_out,
                           std::string& preview_out) const {
        ResponseCacheConfig cfg;
        {
            std::lock_guard<std::mutex> lk(mu_);
            cfg = cfg_;
        }
        auto ch = headers_lower.find("x-helios-cache");
        bool force_on = (ch != headers_lower.end() && (ch->second == "true" || ch->second == "1" || ch->second == "force"));
        bool force_off = (ch != headers_lower.end() && (ch->second == "false" || ch->second == "no-store" || ch->second == "bypass"));
        if (force_off) return false;
        if (!cfg.enabled && !force_on) return false;
        if (endpoint != "/v1/chat/completions" && endpoint != "/v1/completions" && endpoint != "/v1/embeddings") return false;
        if (req_body.empty() || req_body[0] != '{') return false;

        JsonParser jp{req_body, 0};
        JsonVal root = jp.parse();
        if (root.type != JsonVal::J_OBJ) return false;
        if (root.has("stream") && root.at("stream").type == JsonVal::J_BOOL && root.at("stream").b) return false;

        if (endpoint != "/v1/embeddings" && cfg.cache_temp_zero_only && !force_on) {
            if (!root.has("temperature") || root.at("temperature").type != JsonVal::J_NUM || root.at("temperature").num > 0.0) {
                return false;
            }
        }
        if (root.has("model") && root.at("model").type == JsonVal::J_STR) model_out = root.at("model").str;
        preview_out = extract_preview(root);
        std::string canonical = endpoint + "\n" + model_out + "\n" + req_body;
        key_out = sha256_hex(canonical).substr(0, 24);
        return true;
    }

    bool lookup(const std::string& key, std::string& response_out, int& status_out) {
        std::lock_guard<std::mutex> lk(mu_);
        int64_t now = now_ms();
        auto it = map_.find(key);
        if (it == map_.end()) {
            misses_++;
            return false;
        }
        if (!it->second.pinned && it->second.expires_ms > 0 && now > it->second.expires_ms) {
            total_bytes_ -= it->second.response_json.size();
            lru_.erase(it->second.lru_it);
            map_.erase(it);
            misses_++;
            return false;
        }
        hits_++;
        it->second.hits++;
        it->second.last_hit_ms = now;
        lru_.splice(lru_.begin(), lru_, it->second.lru_it);
        response_out = it->second.response_json;
        status_out = it->second.status_code;
        return true;
    }

    void store(const std::string& key,
               const std::string& model,
               const std::string& endpoint,
               const std::string& preview,
               int status_code,
               const std::string& response_json) {
        if (status_code != 200 || response_json.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        if (response_json.size() > size_t(cfg_.max_body_kb) * 1024ULL) return;
        int64_t now = now_ms();
        auto it = map_.find(key);
        if (it != map_.end()) {
            total_bytes_ -= it->second.response_json.size();
            it->second.response_json = response_json;
            it->second.status_code = status_code;
            it->second.created_ms = now;
            it->second.expires_ms = now + int64_t(cfg_.ttl_seconds) * 1000LL;
            total_bytes_ += response_json.size();
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            return;
        }
        lru_.push_front(key);
        ResponseCacheEntry e;
        e.key = key;
        e.model = model;
        e.endpoint = endpoint;
        e.prompt_preview = preview;
        e.response_json = response_json;
        e.status_code = status_code;
        e.created_ms = now;
        e.last_hit_ms = now;
        e.expires_ms = now + int64_t(cfg_.ttl_seconds) * 1000LL;
        e.lru_it = lru_.begin();
        total_bytes_ += response_json.size();
        map_[key] = std::move(e);
        evict_to_cap_locked();
    }

    bool set_pin(const std::string& key, bool pinned) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        it->second.pinned = pinned;
        return true;
    }

    bool erase(const std::string& key) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(key);
        if (it == map_.end()) return false;
        total_bytes_ -= it->second.response_json.size();
        lru_.erase(it->second.lru_it);
        map_.erase(it);
        return true;
    }

    size_t clear(bool include_pinned = false) {
        std::lock_guard<std::mutex> lk(mu_);
        size_t removed = 0;
        for (auto it = lru_.begin(); it != lru_.end(); ) {
            auto mi = map_.find(*it);
            if (mi != map_.end() && (include_pinned || !mi->second.pinned)) {
                total_bytes_ -= mi->second.response_json.size();
                map_.erase(mi);
                it = lru_.erase(it);
                removed++;
            } else {
                ++it;
            }
        }
        return removed;
    }

    std::string entries_json(size_t limit = 100) const {
        std::lock_guard<std::mutex> lk(mu_);
        double total = double(hits_ + misses_);
        double hit_rate = total > 0.0 ? (double(hits_) / total) : 0.0;
        std::ostringstream o;
        o << "{\"config\":" << config_json_locked()
          << ",\"stats\":{\"entries\":" << map_.size()
          << ",\"bytes\":" << total_bytes_
          << ",\"hits\":" << hits_
          << ",\"misses\":" << misses_
          << ",\"evictions\":" << evictions_
          << ",\"hit_rate\":" << hit_rate << "},\"entries\":[";
        size_t count = 0;
        for (const auto& k : lru_) {
            if (count >= limit) break;
            auto it = map_.find(k);
            if (it == map_.end()) continue;
            if (count++) o << ",";
            const auto& e = it->second;
            o << "{\"key\":\"" << json_escape(e.key)
              << "\",\"model\":\"" << json_escape(e.model)
              << "\",\"endpoint\":\"" << json_escape(e.endpoint)
              << "\",\"prompt_preview\":\"" << json_escape(e.prompt_preview)
              << "\",\"bytes\":" << e.response_json.size()
              << ",\"hits\":" << e.hits
              << ",\"pinned\":" << (e.pinned ? "true" : "false")
              << ",\"created_ms\":" << e.created_ms
              << ",\"last_hit_ms\":" << e.last_hit_ms
              << ",\"expires_ms\":" << e.expires_ms << "}";
        }
        o << "]}";
        return o.str();
    }

private:
    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch()).count();
    }

    static std::string extract_preview(const JsonVal& root) {
        if (root.has("prompt") && root.at("prompt").type == JsonVal::J_STR) {
            return root.at("prompt").str.substr(0, 120);
        }
        if (root.has("input") && root.at("input").type == JsonVal::J_STR) {
            return root.at("input").str.substr(0, 120);
        }
        if (root.has("messages") && root.at("messages").type == JsonVal::J_ARR && !root.at("messages").arr.empty()) {
            for (auto it = root.at("messages").arr.rbegin(); it != root.at("messages").arr.rend(); ++it) {
                if (it->type == JsonVal::J_OBJ && it->has("content") && it->at("content").type == JsonVal::J_STR) {
                    return it->at("content").str.substr(0, 120);
                }
            }
        }
        return "(request)";
    }

    std::string config_json_locked() const {
        std::ostringstream o;
        o << "{\"enabled\":" << (cfg_.enabled ? "true" : "false")
          << ",\"cache_temp_zero_only\":" << (cfg_.cache_temp_zero_only ? "true" : "false")
          << ",\"ttl_seconds\":" << cfg_.ttl_seconds
          << ",\"max_entries\":" << cfg_.max_entries
          << ",\"max_body_kb\":" << cfg_.max_body_kb << "}";
        return o.str();
    }

    void evict_to_cap_locked() {
        while (int(map_.size()) > cfg_.max_entries && !lru_.empty()) {
            // Prefer evicting oldest unpinned entry
            auto victim = lru_.end();
            for (auto rit = lru_.rbegin(); rit != lru_.rend(); ++rit) {
                auto mi = map_.find(*rit);
                if (mi != map_.end() && !mi->second.pinned) {
                    victim = std::next(rit).base();
                    break;
                }
            }
            if (victim == lru_.end()) break; // all remaining entries are pinned
            auto mi = map_.find(*victim);
            if (mi != map_.end()) {
                total_bytes_ -= mi->second.response_json.size();
                map_.erase(mi);
                evictions_++;
            }
            lru_.erase(victim);
        }
    }

    void load_cfg_locked() {
        if (cfg_path_.empty()) return;
        std::ifstream ifs(cfg_path_);
        if (!ifs) return;
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (raw.empty()) return;
        JsonParser jp{raw, 0};
        JsonVal j = jp.parse();
        if (j.type != JsonVal::J_OBJ) return;
        if (j.has("enabled") && j.at("enabled").type == JsonVal::J_BOOL) cfg_.enabled = j.at("enabled").b;
        if (j.has("cache_temp_zero_only") && j.at("cache_temp_zero_only").type == JsonVal::J_BOOL) {
            cfg_.cache_temp_zero_only = j.at("cache_temp_zero_only").b;
        }
        if (j.has("ttl_seconds") && j.at("ttl_seconds").type == JsonVal::J_NUM) cfg_.ttl_seconds = int(j.at("ttl_seconds").num);
        if (j.has("max_entries") && j.at("max_entries").type == JsonVal::J_NUM) cfg_.max_entries = int(j.at("max_entries").num);
        if (j.has("max_body_kb") && j.at("max_body_kb").type == JsonVal::J_NUM) cfg_.max_body_kb = int(j.at("max_body_kb").num);
    }

    void save_cfg_locked() const {
        if (cfg_path_.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(cfg_path_).parent_path(), ec);
        std::string tmp = cfg_path_ + ".tmp";
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return;
        ofs << config_json_locked();
        ofs.close();
        std::filesystem::rename(tmp, cfg_path_, ec);
    }

    mutable std::mutex mu_;
    std::string cfg_path_;
    ResponseCacheConfig cfg_;
    std::list<std::string> lru_;
    std::unordered_map<std::string, ResponseCacheEntry> map_;
    size_t   total_bytes_ = 0;
    uint64_t hits_ = 0;
    uint64_t misses_ = 0;
    uint64_t evictions_ = 0;
};

} // namespace halo
