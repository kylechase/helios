#pragma once
#include "config_store.hpp"
#include "http_proxy.hpp"
#include "log_ring.hpp"

#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/types.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace halo {

enum class ModelRunState {
    UNLOADED,
    EVICTING,
    COMPACTING,
    LOADING,
    READY,
    UNLOADING,
    ERROR
};

inline bool model_state_is_transitioning(ModelRunState s) {
    return s == ModelRunState::EVICTING ||
           s == ModelRunState::COMPACTING ||
           s == ModelRunState::LOADING ||
           s == ModelRunState::UNLOADING;
}

inline const char* model_state_str(ModelRunState s) {
    switch (s) {
        case ModelRunState::UNLOADED:   return "unloaded";
        case ModelRunState::EVICTING:   return "evicting";
        case ModelRunState::COMPACTING: return "compacting";
        case ModelRunState::LOADING:    return "loading";
        case ModelRunState::READY:      return "ready";
        case ModelRunState::UNLOADING:  return "unloading";
        case ModelRunState::ERROR:      return "error";
    }
    return "unknown";
}

// Read live host RAM stats from /proc/meminfo (in GiB)
struct HostMemInfo {
    double total_gb = 0.0;
    double available_gb = 0.0;
    double used_gb = 0.0;
    double swap_total_gb = 0.0;
    double swap_used_gb = 0.0;
};

inline HostMemInfo read_host_meminfo() {
    HostMemInfo info;
    std::ifstream f("/proc/meminfo");
    std::string k;
    uint64_t val_kb = 0;
    std::string unit;
    uint64_t mem_tot = 0, mem_avail = 0, swap_tot = 0, swap_free = 0;
    while (f >> k >> val_kb) {
        std::getline(f, unit);
        if (k == "MemTotal:")          mem_tot = val_kb;
        else if (k == "MemAvailable:") mem_avail = val_kb;
        else if (k == "SwapTotal:")    swap_tot = val_kb;
        else if (k == "SwapFree:")     swap_free = val_kb;
    }
    constexpr double KB_TO_GB = 1.0 / (1024.0 * 1024.0);
    info.total_gb      = double(mem_tot) * KB_TO_GB;
    info.available_gb  = double(mem_avail) * KB_TO_GB;
    info.used_gb       = std::max(0.0, info.total_gb - info.available_gb);
    info.swap_total_gb = double(swap_tot) * KB_TO_GB;
    info.swap_used_gb  = double(swap_tot > swap_free ? (swap_tot - swap_free) : 0) * KB_TO_GB;
    return info;
}

// Read live RSS of a process in GiB from /proc/<pid>/status
inline double read_pid_rss_gb(pid_t pid) {
    if (pid <= 0) return 0.0;
    std::ifstream f("/proc/" + std::to_string(pid) + "/status");
    std::string line;
    while (std::getline(f, line)) {
        long long kb = 0;
        if (std::sscanf(line.c_str(), "VmRSS: %lld kB", &kb) == 1) {
            return double(std::max(0LL, kb)) / (1024.0 * 1024.0);
        }
    }
    return 0.0;
}

struct ManagedModelSlot {
    ModelProfile  profile;
    ModelRunState state = ModelRunState::UNLOADED;
    pid_t         pid = -1;
    int           port = 0;
    std::string   upstream_host = "127.0.0.1";
    int           upstream_port = 0;

    int           load_pct = 0;
    std::string   load_stage;
    std::string   last_error;
    double        observed_rss_gb = 0.0;
    double        observed_gpu_delta_gb = 0.0;
    int64_t       last_used_ms = 0;
    int64_t       loaded_at_ms = 0;
    int           active_requests = 0;
    uint64_t      total_requests = 0;

    // Optional cached telemetry polled from native Helios worker (/v1/memory & /metrics)
    std::string   last_memory_json;
    double        last_decode_tps = 0.0;
    double        last_draft_accept = 0.0;
    uint64_t      prev_gen_toks = 0;
    double        prev_decode_sec = 0.0;
    uint64_t      prev_draft_tot = 0;
    uint64_t      prev_draft_acc = 0;
    uint64_t      disk_cache_entries = 0;
    uint64_t      disk_cache_hits = 0;
    double        disk_cache_gb = 0.0;

    std::thread   log_reader_thr;
};

// Pure scheduling helper (unit-testable without spawning processes!)
struct EvictionCandidate {
    std::string id;
    std::string tier;
    std::string exclusive_group;
    double      ram_gb = 0.0;
    int64_t     last_used_ms = 0;
    bool        pinned = false;
};

inline std::vector<std::string> compute_eviction_plan(
    const ModelProfile& incoming,
    const std::vector<EvictionCandidate>& resident,
    double host_available_gb,
    double ram_headroom_gb)
{
    std::vector<std::string> to_evict;
    auto already_evicting = [&](const std::string& id) {
        return std::find(to_evict.begin(), to_evict.end(), id) != to_evict.end();
    };
    double reclaimed_gb = 0.0;

    // 1. Always evict exclusive_group conflicts (even if plenty of RAM, unless pinned)
    if (!incoming.exclusive_group.empty()) {
        for (const auto& r : resident) {
            if (r.id == incoming.id || r.tier == "cpu_npu") continue;
            if (r.exclusive_group == incoming.exclusive_group && !r.pinned) {
                to_evict.push_back(r.id);
                reclaimed_gb += r.ram_gb;
            }
        }
    }

    // 2. Heavy tier evicts other heavy/standard GPU tiers (coexists with cpu_npu and light if RAM allows)
    if (incoming.tier == "heavy") {
        for (const auto& r : resident) {
            if (r.id == incoming.id || r.tier == "cpu_npu" || r.pinned || already_evicting(r.id)) continue;
            if (r.tier == "heavy" || r.tier == "standard") {
                to_evict.push_back(r.id);
                reclaimed_gb += r.ram_gb;
            }
        }
    } else if (incoming.tier == "standard") {
        // Standard tier evicts heavy models
        for (const auto& r : resident) {
            if (r.id == incoming.id || r.tier == "cpu_npu" || r.pinned || already_evicting(r.id)) continue;
            if (r.tier == "heavy") {
                to_evict.push_back(r.id);
                reclaimed_gb += r.ram_gb;
            }
        }
    }

    // 3. Memory-budget LRU eviction until host_available_gb + reclaimed_gb >= needed_gb + headroom
    double needed_gb = incoming.estimated_ram_gb + ram_headroom_gb;
    if (host_available_gb + reclaimed_gb < needed_gb) {
        std::vector<EvictionCandidate> lru;
        for (const auto& r : resident) {
            if (r.id == incoming.id || r.tier == "cpu_npu" || r.pinned || already_evicting(r.id)) continue;
            lru.push_back(r);
        }
        std::sort(lru.begin(), lru.end(), [](const EvictionCandidate& a, const EvictionCandidate& b) {
            return a.last_used_ms < b.last_used_ms;
        });
        for (const auto& r : lru) {
            if (host_available_gb + reclaimed_gb >= needed_gb) break;
            to_evict.push_back(r.id);
            reclaimed_gb += r.ram_gb;
        }
    }
    return to_evict;
}

class ModelOrchestrator {
public:
    using StateChangeCb = std::function<void()>;

    std::string   self_exe;
    std::string   config_path;
    LogRingBuffer logs;
    StateChangeCb on_state_change;

    // Injectable host mem reader for deterministic unit testing
    std::function<HostMemInfo()> mem_reader = read_host_meminfo;

    ModelOrchestrator() = default;
    ~ModelOrchestrator() { shutdown(); }

    void init(const std::string& exe_path, const std::string& cfg_path, const HubConfig& cfg) {
        self_exe = exe_path;
        config_path = cfg_path;
        {
            std::lock_guard<std::mutex> lk(mu_);
            config_ = cfg;
            rebuild_slots_locked(cfg);
        }
        stop_flag_.store(false);
        monitor_thr_ = std::thread([this]() { monitor_loop(); });
        logs.push("hub", "[helios-hub] Orchestrator initialized with " + std::to_string(cfg.models.size()) + " model profile(s)");

        // Kick off preload models asynchronously so HTTP server & UI are instant!
        std::vector<std::string> preloads;
        for (const auto& m : cfg.models) if (m.preload) preloads.push_back(m.id);
        if (!preloads.empty()) {
            std::thread([this, preloads]() {
                for (const auto& id : preloads) {
                    if (stop_flag_.load()) break;
                    std::string err;
                    ensure_loaded(id, err);
                }
            }).detach();
        }
    }

    void shutdown() {
        stop_flag_.store(true);
        cv_.notify_all();
        if (monitor_thr_.joinable()) monitor_thr_.join();
        unload_all(true);
        // Move all reader threads out under mu_, then join OUTSIDE mu_ to prevent ABBA deadlock
        // (read_worker_pipe acquires mu_ when parsing progress lines).
        std::vector<std::thread> to_join;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& kv : slots_) {
                if (kv.second->log_reader_thr.joinable()) {
                    to_join.push_back(std::move(kv.second->log_reader_thr));
                }
            }
            for (auto& t : retired_readers_) {
                if (t.joinable()) to_join.push_back(std::move(t));
            }
            retired_readers_.clear();
        }
        for (auto& t : to_join) {
            if (t.joinable()) t.join();
        }
    }

    HubConfig get_config() const {
        std::lock_guard<std::mutex> lk(mu_);
        return config_;
    }

    bool reload_config(const HubConfig& new_cfg, bool save_to_disk, std::string& err) {
        if (!new_cfg.validate(err)) return false;
        if (save_to_disk && !config_path.empty()) {
            if (!save_hub_config_file_atomic(config_path, new_cfg, err)) return false;
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            config_ = new_cfg;
            rebuild_slots_locked(new_cfg);
        }
        logs.push("hub", "[helios-hub] Configuration hot-reloaded (" + std::to_string(new_cfg.models.size()) + " model profiles)");
        notify_ui();
        return true;
    }

    std::string resolve_model_id(const std::string& name_or_alias) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto chain = config_.resolve_candidate_chain(name_or_alias);
        return chain.empty() ? "" : chain[0];
    }

    std::vector<std::string> resolve_candidates(const std::string& name_or_route, std::string* strategy_out = nullptr) const {
        std::lock_guard<std::mutex> lk(mu_);
        return config_.resolve_candidate_chain(name_or_route, strategy_out);
    }

    // Pick the first currently READY non-NPU model (great for /v1/tokenize & default routing without swapping)
    std::string find_ready_chat_model() const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& m : config_.models) {
            if (m.runner == "npu") continue;
            auto it = slots_.find(m.id);
            if (it != slots_.end() && it->second->state == ModelRunState::READY) return m.id;
        }
        return "";
    }

    struct ReadyEndpoint {
        bool        ready = false;
        std::string model_id;
        std::string runner;
        std::string host;
        int         port = 0;
    };

    ReadyEndpoint get_ready_endpoint(const std::string& name_or_route) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto chain = config_.resolve_candidate_chain(name_or_route);
        for (const auto& id : chain) {
            auto it = slots_.find(id);
            if (it != slots_.end() && it->second->state == ModelRunState::READY && it->second->upstream_port > 0) {
                return {true, id, it->second->profile.runner, it->second->upstream_host, it->second->upstream_port};
            }
        }
        return {};
    }

    struct AdvertisedModelInfo {
        std::string              id;
        std::string              kind;              // "chat" | "classifier" | "image" | "embedding" | "rerank" | "asr" | "tts" | "diarize" | "ocr"
        int                      context_window = 0;
        int                      max_tokens = 0;
        bool                     reasoning = false;
        std::vector<std::string> reasoning_efforts;
        std::vector<std::string> input_modalities;
        bool                     loaded = false;
        std::string              state;
    };

    static std::string infer_profile_kind(const ModelProfile& m) {
        if (m.cap_image_gen) return "image";
        if (m.cap_embed) return "embedding";
        if (m.cap_audio) {
            std::string low = m.id + " " + m.display_name + " " + m.description;
            for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (low.find("tts") != std::string::npos || low.find("speech") != std::string::npos) return "tts";
            if (low.find("diarize") != std::string::npos) return "diarize";
            return "asr";
        }
        return "chat";
    }

    std::vector<AdvertisedModelInfo> list_advertised_entries() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<AdvertisedModelInfo> out;
        std::set<std::string> seen;
        auto fill_from_profile = [&](AdvertisedModelInfo& info, const ModelProfile& m) {
            info.kind = infer_profile_kind(m);
            info.context_window = m.context_length;
            info.reasoning = m.cap_reasoning;
            if (m.cap_reasoning && info.kind == "chat") {
                info.reasoning_efforts = {"off", "low", "high", "xhigh"};
            }
            if (info.kind == "asr" || info.kind == "diarize") {
                info.input_modalities = {"audio"};
            } else if (m.cap_vision) {
                info.input_modalities = {"text", "image"};
            } else {
                info.input_modalities = {"text"};
            }
            auto it = slots_.find(m.id);
            if (it != slots_.end() && it->second) {
                info.loaded = (it->second->state == ModelRunState::READY);
                info.state = model_state_str(it->second->state);
            } else {
                info.loaded = false;
                info.state = "unloaded";
            }
        };
        auto push_info = [&](AdvertisedModelInfo info) {
            if (info.id.empty() || !seen.insert(info.id).second) return;
            out.push_back(std::move(info));
        };
        for (const auto& m : config_.models) {
            AdvertisedModelInfo base;
            fill_from_profile(base, m);
            AdvertisedModelInfo primary = base;
            primary.id = m.id;
            push_info(std::move(primary));
            for (const auto& a : m.aliases) {
                AdvertisedModelInfo alias_info = base;
                alias_info.id = a;
                push_info(std::move(alias_info));
            }
        }
        for (const auto& r : config_.routes) {
            AdvertisedModelInfo ri;
            ri.id = r.name;
            ri.kind = "chat";
            ri.input_modalities = {"text"};
            if (!r.targets.empty()) {
                for (const auto& m : config_.models) {
                    if (m.id == r.targets[0]) { fill_from_profile(ri, m); break; }
                }
            }
            push_info(std::move(ri));
        }
        return out;
    }

    std::vector<std::string> list_advertised_names() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<std::string> out;
        auto push_u = [&](const std::string& s) {
            if (s.empty()) return;
            for (const auto& ex : out) if (ex == s) return;
            out.push_back(s);
        };
        for (const auto& m : config_.models) {
            push_u(m.id);
            for (const auto& a : m.aliases) push_u(a);
        }
        for (const auto& r : config_.routes) {
            push_u(r.name);
        }
        return out;
    }

    struct Lease {
        bool        ok = false;
        std::string model_id;
        std::string host;
        int         port = 0;
        std::string error;
        bool        used_fallback = false;
    };

    // Acquire a ready upstream endpoint for model_id or virtual route with automatic fallback & multi-node pooling.
    Lease acquire(const std::string& name_or_alias) {
        std::string strategy = "fallback";
        auto candidates = resolve_candidates(name_or_alias, &strategy);
        if (candidates.empty()) {
            return {false, "", "", 0, "Unknown model: " + name_or_alias, false};
        }
        if (strategy == "round_robin" && candidates.size() > 1) {
            size_t shift = size_t(rr_counter_.fetch_add(1, std::memory_order_relaxed)) % candidates.size();
            std::rotate(candidates.begin(), candidates.begin() + std::ptrdiff_t(shift), candidates.end());
        }

        std::string last_err;
        for (size_t ci = 0; ci < candidates.size(); ++ci) {
            const std::string& id = candidates[ci];
            std::string err;
            if (!ensure_loaded(id, err)) {
                last_err = err;
                if (ci + 1 < candidates.size()) {
                    logs.push("hub", "[helios-hub] Falling back from '" + id + "' to '" + candidates[ci + 1] + "' (" + err + ")", "warn");
                }
                continue;
            }
            std::lock_guard<std::mutex> lk(mu_);
            auto it = slots_.find(id);
            if (it == slots_.end() || it->second->state != ModelRunState::READY) {
                last_err = "Model became unavailable after load";
                continue;
            }
            auto& s = *it->second;
            std::string h = s.upstream_host;
            int p = s.upstream_port;
            // Multi-node remote worker pool round-robin selection for proxy runners with multiple URLs
            if (s.profile.runner == "proxy") {
                auto urls = s.profile.effective_proxy_urls();
                if (urls.size() > 1) {
                    int64_t now = now_ms();
                    size_t start_i = size_t(rr_counter_.fetch_add(1, std::memory_order_relaxed)) % urls.size();
                    for (size_t k = 0; k < urls.size(); ++k) {
                        const std::string& ustr = urls[(start_i + k) % urls.size()];
                        auto fi = node_cooldown_until_ms_.find(ustr);
                        if (fi != node_cooldown_until_ms_.end() && now < fi->second) continue;
                        ParsedUrl pu = parse_http_url(ustr);
                        if (pu.valid) { h = pu.host; p = pu.port; break; }
                    }
                }
            }
            s.active_requests++;
            s.total_requests++;
            s.last_used_ms = now_ms();
            return {true, id, h, p, "", ci > 0};
        }
        return {false, candidates[0], "", 0, last_err.empty() ? "No candidate model available" : last_err, false};
    }

    void mark_remote_node_unhealthy(const std::string& host, int port, int cooldown_ms = 15000) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string key = "http://" + host + ":" + std::to_string(port);
        node_cooldown_until_ms_[key] = now_ms() + cooldown_ms;
        logs.push("hub", "[helios-hub] Marking remote node " + key + " unhealthy for " + std::to_string(cooldown_ms / 1000) + "s", "warn");
    }

    void mark_remote_node_healthy(const std::string& host, int port) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string key = "http://" + host + ":" + std::to_string(port);
        node_cooldown_until_ms_.erase(key);
    }

    bool update_routes(const std::vector<ModelRoute>& new_routes, bool save_to_disk, std::string& err) {
        HubConfig next = get_config();
        next.routes = new_routes;
        return reload_config(next, save_to_disk, err);
    }

    std::string routes_and_pools_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        int64_t now = now_ms();
        std::ostringstream o;
        o << "{\"hub_mode\":true,\"routes\":[";
        for (size_t i = 0; i < config_.routes.size(); ++i) {
            if (i) o << ",";
            const auto& r = config_.routes[i];
            o << "{\"name\":\"" << json_escape(r.name)
              << "\",\"strategy\":\"" << json_escape(r.strategy.empty() ? "fallback" : r.strategy)
              << "\",\"targets\":[";
            for (size_t j = 0; j < r.targets.size(); ++j) {
                if (j) o << ",";
                o << "\"" << json_escape(r.targets[j]) << "\"";
            }
            o << "]}";
        }
        o << "],\"remote_pools\":[";
        bool first_pool = true;
        for (const auto& m : config_.models) {
            auto urls = m.effective_proxy_urls();
            if (urls.empty()) continue;
            if (!first_pool) o << ",";
            first_pool = false;
            o << "{\"model_id\":\"" << json_escape(m.id)
              << "\",\"display_name\":\"" << json_escape(m.display_name.empty() ? m.id : m.display_name)
              << "\",\"health_path\":\"" << json_escape(m.health_path.empty() ? "/health" : m.health_path)
              << "\",\"nodes\":[";
            for (size_t j = 0; j < urls.size(); ++j) {
                if (j) o << ",";
                const std::string& u = urls[j];
                ParsedUrl pu = parse_http_url(u);
                std::string key = pu.valid ? ("http://" + pu.host + ":" + std::to_string(pu.port)) : u;
                int cd_s = 0;
                auto fi = node_cooldown_until_ms_.find(key);
                if (fi != node_cooldown_until_ms_.end() && fi->second > now) {
                    cd_s = int((fi->second - now + 999) / 1000);
                }
                auto pi = node_last_probe_.find(key);
                double lat_ms = (pi != node_last_probe_.end()) ? pi->second.latency_ms : -1.0;
                std::string last_err = (pi != node_last_probe_.end()) ? pi->second.error : "";
                bool healthy = (cd_s == 0) && (pi == node_last_probe_.end() || pi->second.ok);
                o << "{\"url\":\"" << json_escape(u)
                  << "\",\"healthy\":" << (healthy ? "true" : "false")
                  << ",\"cooldown_remaining_s\":" << cd_s
                  << ",\"latency_ms\":" << lat_ms
                  << ",\"last_error\":\"" << json_escape(last_err) << "\"}";
            }
            o << "]}";
        }
        o << "],\"models\":[";
        for (size_t i = 0; i < config_.models.size(); ++i) {
            if (i) o << ",";
            o << "\"" << json_escape(config_.models[i].id) << "\"";
        }
        o << "]}";
        return o.str();
    }

    std::string probe_remote_pools_json(const std::string& filter_model_id = "") {
        struct Target { std::string model_id; std::string url; std::string health_path; };
        std::vector<Target> targets;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& m : config_.models) {
                if (!filter_model_id.empty() && m.id != filter_model_id) continue;
                auto urls = m.effective_proxy_urls();
                std::string hp = m.health_path.empty() ? "/health" : m.health_path;
                for (const auto& u : urls) targets.push_back({m.id, u, hp});
            }
        }
        std::ostringstream o;
        o << "{\"ok\":true,\"results\":[";
        for (size_t i = 0; i < targets.size(); ++i) {
            if (i) o << ",";
            const auto& t = targets[i];
            ParsedUrl pu = parse_http_url(t.url);
            bool ok = false;
            int status = 0;
            std::string err;
            auto t0 = std::chrono::steady_clock::now();
            if (!pu.valid) {
                err = "Invalid URL";
            } else {
                std::string hurl = "http://" + pu.host + ":" + std::to_string(pu.port) + t.health_path;
                auto r = http_request_simple("GET", hurl, "", 2500);
                ok = r.ok && r.status >= 200 && r.status < 400;
                status = r.status;
                err = ok ? "" : (r.error.empty() ? ("HTTP " + std::to_string(r.status)) : r.error);
            }
            double lat_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            if (pu.valid) {
                std::string key = "http://" + pu.host + ":" + std::to_string(pu.port);
                if (ok) mark_remote_node_healthy(pu.host, pu.port);
                else    mark_remote_node_unhealthy(pu.host, pu.port, 15000);
                std::lock_guard<std::mutex> lk(mu_);
                node_last_probe_[key] = NodeProbeInfo{ok, lat_ms, err, now_ms()};
            }
            o << "{\"model_id\":\"" << json_escape(t.model_id)
              << "\",\"url\":\"" << json_escape(t.url)
              << "\",\"healthy\":" << (ok ? "true" : "false")
              << ",\"status\":" << status
              << ",\"latency_ms\":" << lat_ms
              << ",\"error\":\"" << json_escape(err) << "\"}";
        }
        o << "],\"snapshot\":" << routes_and_pools_json() << "}";
        notify_ui();
        return o.str();
    }

    void release(const std::string& model_id) {
        bool changed = false;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = slots_.find(model_id);
            if (it != slots_.end()) {
                if (it->second->active_requests > 0) it->second->active_requests--;
                it->second->last_used_ms = now_ms();
                changed = true;
            }
        }
        if (changed) cv_.notify_all();
    }

    bool ensure_loaded(const std::string& id, std::string& err_out) {
        std::unique_lock<std::mutex> lk(mu_);
        auto it = slots_.find(id);
        if (it == slots_.end()) { err_out = "Unknown model: " + id; return false; }

        // Coalesce concurrent callers waiting on an in-progress transition on this slot
        // OR any sibling in the same exclusive_group (prevents concurrent double-spawns & cross-eviction races).
        auto has_active_transition_locked = [&]() -> bool {
            auto sit = slots_.find(id);
            if (sit == slots_.end()) return false;
            const auto& sl = *sit->second;
            if (model_state_is_transitioning(sl.state)) return true;
            if (!sl.profile.exclusive_group.empty()) {
                for (const auto& kv : slots_) {
                    if (kv.first == id) continue;
                    const auto& o = *kv.second;
                    if (o.profile.exclusive_group == sl.profile.exclusive_group &&
                        model_state_is_transitioning(o.state)) {
                        return true;
                    }
                }
            }
            return false;
        };

        while (has_active_transition_locked()) {
            cv_.wait(lk);
            if (stop_flag_.load()) { err_out = "Hub shutting down"; return false; }
        }
        it = slots_.find(id);
        if (it == slots_.end()) { err_out = "Unknown model: " + id; return false; }
        auto* slot = it->second.get();

        if (slot->state == ModelRunState::READY) {
            slot->last_used_ms = now_ms();
            return true;
        }
        if (slot->profile.runner == "npu") {
            slot->state = ModelRunState::READY;
            return true;
        }

        // Mark ourselves as loader so concurrent callers wait on cv_
        slot->state = ModelRunState::EVICTING;
        slot->load_pct = 2;
        slot->load_stage = "Checking memory budget...";
        slot->last_error.clear();
        pid_t stale_pid = slot->pid;
        slot->pid = -1;
        ModelProfile prof = slot->profile;
        double headroom = config_.ram_headroom_gb;
        std::string compact_dir = config_.compact_dir;

        // Build resident snapshot for eviction planning
        std::vector<EvictionCandidate> resident;
        for (const auto& kv : slots_) {
            const auto& o = *kv.second;
            if (o.profile.id == id) continue;
            if (o.state == ModelRunState::READY || o.state == ModelRunState::LOADING) {
                double r_gb = (o.observed_rss_gb > 0.5) ? o.observed_rss_gb : o.profile.estimated_ram_gb;
                resident.push_back({o.profile.id, o.profile.tier, o.profile.exclusive_group, r_gb, o.last_used_ms, o.profile.pinned});
            }
        }
        lk.unlock();
        notify_ui();

        if (stale_pid > 0) {
            terminate_pid(stale_pid, 5);
        }

        HostMemInfo mem = mem_reader();
        auto evict_ids = compute_eviction_plan(prof, resident, mem.available_gb, headroom);
        for (const auto& eid : evict_ids) {
            logs.push("hub", "[helios-hub] Evicting '" + eid + "' to make room for '" + id + "'");
            unload_model(eid, false);
        }

        // Optional host memory compaction for heavy models (same helper as halogen-compact)
        if (prof.compact_before_load && !compact_dir.empty()) {
            set_slot_progress(id, ModelRunState::COMPACTING, 6, "Compacting host memory...");
            trigger_host_compaction(compact_dir);
        }

        set_slot_progress(id, ModelRunState::LOADING, 10, "Starting worker...");

        // Proxy runner: single URL or multi-node remote worker pool with health probe + failover
        if (prof.runner == "proxy") {
            auto urls = prof.effective_proxy_urls();
            if (urls.empty()) {
                fail_slot(id, "No proxy_url or proxy_urls configured");
                err_out = "No proxy_url configured";
                return false;
            }
            if (prof.start_hook.active()) {
                auto sr = http_request_simple(prof.start_hook.method, prof.start_hook.url, prof.start_hook.body, 30000);
                if (!sr.ok) logs.push(id, "[helios-hub] start_hook warning: " + sr.error, "warn");
            }
            ParsedUrl chosen;
            std::string probe_err;
            for (const auto& ustr : urls) {
                ParsedUrl pu = parse_http_url(ustr);
                if (!pu.valid) { probe_err = "Invalid proxy_url: " + ustr; continue; }
                std::string hurl = "http://" + pu.host + ":" + std::to_string(pu.port) + prof.health_path;
                int probe_timeout = (urls.size() > 1) ? std::min(prof.startup_timeout_s, 5) : prof.startup_timeout_s;
                if (wait_for_health(id, -1, hurl, probe_timeout, probe_err)) {
                    chosen = pu;
                    break;
                }
                mark_remote_node_unhealthy(pu.host, pu.port, 15000);
                logs.push(id, "[helios-hub] Remote node " + ustr + " failed health check: " + probe_err, "warn");
            }
            if (!chosen.valid) {
                err_out = probe_err.empty() ? "No healthy remote worker node found" : probe_err;
                fail_slot(id, err_out);
                return false;
            }
            {
                std::lock_guard<std::mutex> lk2(mu_);
                auto it2 = slots_.find(id);
                if (it2 == slots_.end()) {
                    err_out = "Model removed during load";
                    cv_.notify_all();
                    return false;
                }
                auto& s = *it2->second;
                s.upstream_host = chosen.host;
                s.upstream_port = chosen.port;
                s.state = ModelRunState::READY;
                s.load_pct = 100;
                s.load_stage = (urls.size() > 1) ? ("Pool ready (" + std::to_string(urls.size()) + " nodes)") : "Ready";
                s.loaded_at_ms = now_ms();
                s.last_used_ms = s.loaded_at_ms;
            }
            cv_.notify_all();
            notify_ui();
            return true;
        }

        // Spawn local worker ("helios" or "command") on ephemeral loopback port
        int port = alloc_ephemeral_port();
        if (port <= 0) {
            err_out = "Failed to allocate ephemeral loopback port";
            fail_slot(id, err_out);
            return false;
        }

        int pipe_fds[2] = {-1, -1};
        if (::pipe2(pipe_fds, O_CLOEXEC) != 0) {
            err_out = "pipe2() failed";
            fail_slot(id, err_out);
            return false;
        }

        double mem_used_before = mem_reader().used_gb;
        std::vector<std::string> argv_str = build_worker_argv(prof, port);
        pid_t pid = ::fork();
        if (pid < 0) {
            ::close(pipe_fds[0]);
            ::close(pipe_fds[1]);
            err_out = "fork() failed";
            fail_slot(id, err_out);
            return false;
        }
        if (pid == 0) {
            // Child process: own process group so unload cleanly kills entire tree
            ::setpgid(0, 0);
            ::dup2(pipe_fds[1], STDOUT_FILENO);
            ::dup2(pipe_fds[1], STDERR_FILENO);
            // Close all inherited FDs >= 3 (Hub listening socket, client HTTP/SSE sockets, pipes)
            long max_fd = ::sysconf(_SC_OPEN_MAX);
            if (max_fd < 0 || max_fd > 4096) max_fd = 4096;
            for (int f = 3; f < int(max_fd); ++f) ::close(f);
            if (!prof.cwd.empty()) { (void)::chdir(prof.cwd.c_str()); }
            if (prof.runner == "helios") {
                // Prevent native Helios GPU workers from inheriting Hub coordinator env vars
                // (never recurse into Hub mode or duplicate NPU/Mirage ownership!).
                const char* scrub_vars[] = {
                    "HELIOS_CONFIG", "HALO_CONFIG",
                    "HELIOS_NPU_MODELS", "HALO_NPU_MODELS",
                    "HELIOS_NPU_TTL", "HALO_NPU_TTL",
                    "HELIOS_NPU_ISOLATED", "HALO_NPU_ISOLATED",
                    "HELIOS_NPU_PIN_FCLK", "HALO_NPU_PIN_FCLK",
                    "HELIOS_MIRAGE_WEIGHTS", "HALO_MIRAGE_WEIGHTS",
                    "HELIOS_DFLASH_DIR", "HALO_DFLASH_DIR",
                    "HELIOS_MTP_PATH", "HALO_MTP_PATH",
                    "HELIOS_QUANT_PROFILE", "HALO_QUANT_PROFILE",
                    "HELIOS_PLE_MODE", "HALO_PLE_MODE",
                    "HELIOS_KV_QUANT", "HALO_KV_QUANT",
                    "HELIOS_CACHE_DISK", "HALO_CACHE_DISK",
                    "HELIOS_CACHE_DISK_GB", "HALO_CACHE_DISK_GB",
                    "HELIOS_CACHE_RAM_MB", "HALO_CACHE_RAM_MB",
                    "HELIOS_REPACK_CACHE", "HALO_REPACK_CACHE",
                    "HELIOS_LORA", "HALO_LORA"
                };
                for (const char* v : scrub_vars) ::unsetenv(v);
                ::setenv("HELIOS_HUB_WORKER", "1", 1);
            }
            for (const auto& kv : prof.env) {
                ::setenv(kv.first.c_str(), kv.second.c_str(), 1);
            }
            std::vector<char*> cargv;
            cargv.reserve(argv_str.size() + 1);
            for (auto& s : argv_str) cargv.push_back(s.data());
            cargv.push_back(nullptr);
            ::execvp(cargv[0], cargv.data());
            ::perror("execvp");
            ::_exit(127);
        }

        ::close(pipe_fds[1]);
        bool slot_present = true;
        {
            std::lock_guard<std::mutex> lk2(mu_);
            auto it2 = slots_.find(id);
            if (it2 == slots_.end()) {
                slot_present = false;
            } else {
                auto& s = *it2->second;
                // NEVER call s.log_reader_thr.join() while holding mu_ (ABBA / pipe-read deadlock!).
                // Move any prior reader into retired_readers_ to be joined outside mu_ at shutdown.
                if (s.log_reader_thr.joinable()) {
                    retired_readers_.push_back(std::move(s.log_reader_thr));
                }
                s.pid = pid;
                s.port = port;
                s.upstream_host = "127.0.0.1";
                s.upstream_port = port;
                s.log_reader_thr = std::thread([this, id, rfd = pipe_fds[0]]() {
                    read_worker_pipe(id, rfd);
                });
            }
        }
        if (!slot_present) {
            ::close(pipe_fds[0]);
            terminate_pid(pid, 5);
            err_out = "Model removed during spawn";
            cv_.notify_all();
            return false;
        }
        logs.push("hub", "[helios-hub] Spawned '" + id + "' (runner=" + prof.runner + ", pid=" + std::to_string(pid) + ", port=" + std::to_string(port) + ")");

        std::string hurl = "http://127.0.0.1:" + std::to_string(port) + prof.health_path;
        if (!wait_for_health(id, pid, hurl, prof.startup_timeout_s, err_out)) {
            terminate_pid(pid, 5);
            fail_slot(id, err_out);
            return false;
        }

        double rss = read_pid_rss_gb(pid);
        double delta_gb = std::max(0.0, mem_reader().used_gb - mem_used_before);
        double footprint_gb = std::max(rss, delta_gb);
        bool marked_ready = true;
        {
            std::lock_guard<std::mutex> lk2(mu_);
            auto it2 = slots_.find(id);
            if (it2 == slots_.end()) {
                marked_ready = false;
            } else {
                auto& s = *it2->second;
                s.state = ModelRunState::READY;
                s.load_pct = 100;
                s.load_stage = "Ready";
                s.observed_gpu_delta_gb = delta_gb;
                s.observed_rss_gb = footprint_gb;
                if (footprint_gb > 1.0) s.profile.estimated_ram_gb = footprint_gb;
                s.loaded_at_ms = now_ms();
                s.last_used_ms = s.loaded_at_ms;
            }
        }
        if (!marked_ready) {
            terminate_pid(pid, 5);
            err_out = "Model removed during health wait";
            cv_.notify_all();
            return false;
        }
        logs.push("hub", "[helios-hub] Model '" + id + "' READY (pid=" + std::to_string(pid) + ", footprint=" + fmt_gb(footprint_gb) + " GiB, rss=" + fmt_gb(rss) + " GiB)");
        cv_.notify_all();
        notify_ui();
        return true;
    }

    bool unload_model(const std::string& id, bool force = false) {
        pid_t pid = -1;
        ModelProfile prof;
        {
            std::unique_lock<std::mutex> lk(mu_);
            // Wait for any in-flight load/evict/unload transition on this slot to finish
            // so we never clobber an in-progress fork() and orphan a running worker.
            while (!stop_flag_.load()) {
                auto it = slots_.find(id);
                if (it == slots_.end()) return false;
                if (!model_state_is_transitioning(it->second->state)) break;
                cv_.wait(lk);
            }
            auto it = slots_.find(id);
            if (it == slots_.end()) return false;
            auto& s = *it->second;
            if (s.state == ModelRunState::UNLOADED && s.pid <= 0) return true;
            if (s.profile.runner == "npu") return false;
            s.state = ModelRunState::UNLOADING;
            s.load_stage = "Unloading...";
            // Wait briefly for in-flight requests to drain unless forced
            if (!force && s.active_requests > 0) {
                auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(std::min(15, s.profile.stop_grace_s));
                cv_.wait_until(lk, deadline, [&]() { return s.active_requests == 0 || stop_flag_.load(); });
            }
            pid = s.pid;
            s.pid = -1;
            prof = s.profile;
        }
        notify_ui();

        if (prof.evict_hook.active()) {
            auto r = http_request_simple(prof.evict_hook.method, prof.evict_hook.url, prof.evict_hook.body, 15000);
            logs.push("hub", "[helios-hub] Ran evict_hook for '" + id + "' (status=" + std::to_string(r.status) + ")");
        }
        if (pid > 0) {
            terminate_pid(pid, prof.stop_grace_s);
        }

        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = slots_.find(id);
            if (it != slots_.end()) {
                auto& s = *it->second;
                s.pid = -1;
                s.port = 0;
                s.upstream_port = 0;
                s.observed_rss_gb = 0.0;
                s.observed_gpu_delta_gb = 0.0;
                s.last_decode_tps = 0.0;
                s.last_draft_accept = 0.0;
                s.prev_gen_toks = 0;
                s.prev_decode_sec = 0.0;
                s.prev_draft_tot = 0;
                s.prev_draft_acc = 0;
                s.state = ModelRunState::UNLOADED;
                s.load_pct = 0;
                s.load_stage.clear();
            }
        }
        logs.push("hub", "[helios-hub] Unloaded '" + id + "'");
        cv_.notify_all();
        notify_ui();
        return true;
    }

    int unload_all(bool include_pinned = false) {
        std::vector<std::string> ids;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (const auto& kv : slots_) {
                const auto& s = *kv.second;
                if (s.profile.runner == "npu") continue;
                if (s.state != ModelRunState::UNLOADED && (include_pinned || !s.profile.pinned)) {
                    ids.push_back(kv.first);
                }
            }
        }
        int n = 0;
        for (const auto& id : ids) {
            if (unload_model(id, include_pinned)) n++;
        }
        return n;
    }

    bool set_pin_and_ttl(const std::string& id, bool set_pin, bool pinned, bool set_ttl, int ttl_s) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = slots_.find(id);
            if (it == slots_.end()) return false;
            if (set_pin) it->second->profile.pinned = pinned;
            if (set_ttl) it->second->profile.ttl_seconds = std::max(0, ttl_s);
            for (auto& m : config_.models) {
                if (m.id == id) {
                    if (set_pin) m.pinned = pinned;
                    if (set_ttl) m.ttl_seconds = std::max(0, ttl_s);
                }
            }
        }
        notify_ui();
        return true;
    }

    bool trigger_host_compaction(const std::string& compact_dir_override = "") {
        std::string cdir = compact_dir_override;
        if (cdir.empty()) {
            std::lock_guard<std::mutex> lk(mu_);
            cdir = config_.compact_dir;
        }
        std::string en = cdir + "/enabled";
        struct stat st{};
        if (::stat(en.c_str(), &st) != 0) return false;
        std::string token = "helios-" + std::to_string(now_ms());
        {
            std::ofstream rf(cdir + "/request");
            if (!rf.is_open()) return false;
            rf << token << "\n";
        }
        for (int i = 0; i < 60 && !stop_flag_.load(); ++i) {
            std::ifstream df(cdir + "/done");
            std::string line;
            while (std::getline(df, line)) {
                if (line.rfind(token + " ", 0) == 0) {
                    logs.push("hub", "[helios-hub] Host memory compacted: " + line.substr(token.size() + 1));
                    return true;
                }
            }
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        return false;
    }

    std::string models_status_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        int64_t now = now_ms();
        std::ostringstream oss;
        oss << "{\"models\":[";
        bool first = true;
        for (const auto& m : config_.models) {
            auto it = slots_.find(m.id);
            if (it == slots_.end()) continue;
            const auto& s = *it->second;
            if (!first) oss << ",";
            first = false;
            int ttl_rem = -1;
            if (s.state == ModelRunState::READY && s.profile.ttl_seconds > 0 && !s.profile.pinned && s.active_requests == 0) {
                int64_t idle_s = (now - s.last_used_ms) / 1000;
                ttl_rem = std::max(0, s.profile.ttl_seconds - int(idle_s));
            }
            oss << "{\"id\":\"" << json_escape(s.profile.id) << "\""
                << ",\"display_name\":\"" << json_escape(s.profile.display_name.empty() ? s.profile.id : s.profile.display_name) << "\""
                << ",\"description\":\"" << json_escape(s.profile.description) << "\""
                << ",\"runner\":\"" << json_escape(s.profile.runner) << "\""
                << ",\"tier\":\"" << json_escape(s.profile.tier) << "\""
                << ",\"exclusive_group\":\"" << json_escape(s.profile.exclusive_group) << "\""
                << ",\"state\":\"" << model_state_str(s.state) << "\""
                << ",\"load_pct\":" << s.load_pct
                << ",\"load_stage\":\"" << json_escape(s.load_stage) << "\""
                << ",\"last_error\":\"" << json_escape(s.last_error) << "\""
                << ",\"pid\":" << s.pid
                << ",\"port\":" << s.upstream_port
                << ",\"estimated_ram_gb\":" << s.profile.estimated_ram_gb
                << ",\"rss_gb\":" << s.observed_rss_gb
                << ",\"pinned\":" << (s.profile.pinned ? "true" : "false")
                << ",\"preload\":" << (s.profile.preload ? "true" : "false")
                << ",\"ttl_seconds\":" << s.profile.ttl_seconds
                << ",\"ttl_remaining_s\":" << ttl_rem
                << ",\"active_requests\":" << s.active_requests
                << ",\"total_requests\":" << s.total_requests
                << ",\"context_length\":" << s.profile.context_length
                << ",\"quant_profile\":\"" << json_escape(s.profile.quant_profile) << "\""
                << ",\"kv_quant\":\"" << json_escape(s.profile.kv_quant) << "\""
                << ",\"ple_mode\":\"" << json_escape(s.profile.ple_mode) << "\""
                << ",\"reasoning_effort\":\"" << json_escape(s.profile.reasoning_effort) << "\""
                << ",\"decode_tps\":" << s.last_decode_tps
                << ",\"draft_accept_pct\":" << s.last_draft_accept
                << ",\"disk_cache_entries\":" << s.disk_cache_entries
                << ",\"disk_cache_hits\":" << s.disk_cache_hits
                << ",\"disk_cache_gb\":" << s.disk_cache_gb
                << ",\"aliases\":[";
            for (size_t i = 0; i < s.profile.aliases.size(); ++i) {
                if (i) oss << ",";
                oss << "\"" << json_escape(s.profile.aliases[i]) << "\"";
            }
            oss << "],\"fallback_models\":[";
            for (size_t i = 0; i < s.profile.fallback_models.size(); ++i) {
                if (i) oss << ",";
                oss << "\"" << json_escape(s.profile.fallback_models[i]) << "\"";
            }
            auto eff_urls = s.profile.effective_proxy_urls();
            oss << "],\"proxy_urls\":[";
            for (size_t i = 0; i < eff_urls.size(); ++i) {
                if (i) oss << ",";
                oss << "\"" << json_escape(eff_urls[i]) << "\"";
            }
            oss << "],\"capabilities\":{"
                << "\"vision\":" << (s.profile.cap_vision ? "true" : "false")
                << ",\"tools\":" << (s.profile.cap_tools ? "true" : "false")
                << ",\"reasoning\":" << (s.profile.cap_reasoning ? "true" : "false")
                << ",\"image_gen\":" << (s.profile.cap_image_gen ? "true" : "false")
                << ",\"audio\":" << (s.profile.cap_audio ? "true" : "false")
                << ",\"embed\":" << (s.profile.cap_embed ? "true" : "false")
                << "}";
            if (!s.last_memory_json.empty()) {
                oss << ",\"memory\":" << s.last_memory_json;
            }
            oss << "}";
        }
        oss << "]}";
        return oss.str();
    }

private:
    mutable std::mutex mu_;
    std::condition_variable cv_;
    HubConfig config_;
    std::unordered_map<std::string, std::unique_ptr<ManagedModelSlot>> slots_;
    struct NodeProbeInfo {
        bool ok = true;
        double latency_ms = -1.0;
        std::string error;
        int64_t ts_ms = 0;
    };
    std::atomic<uint64_t> rr_counter_{0};
    std::unordered_map<std::string, int64_t> node_cooldown_until_ms_;
    std::unordered_map<std::string, NodeProbeInfo> node_last_probe_;
    std::atomic<bool> stop_flag_{false};
    std::thread monitor_thr_;
    std::vector<std::thread> retired_readers_;

    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::steady_clock::now().time_since_epoch()).count();
    }

    static std::string fmt_gb(double g) {
        char b[32];
        std::snprintf(b, sizeof(b), "%.2f", g);
        return b;
    }

    void notify_ui() {
        if (on_state_change) on_state_change();
    }

    void rebuild_slots_locked(const HubConfig& cfg) {
        std::unordered_map<std::string, std::unique_ptr<ManagedModelSlot>> next;
        for (const auto& m : cfg.models) {
            auto it = slots_.find(m.id);
            if (it != slots_.end()) {
                it->second->profile = m;
                next[m.id] = std::move(it->second);
            } else {
                auto sl = std::make_unique<ManagedModelSlot>();
                sl->profile = m;
                if (m.runner == "npu") sl->state = ModelRunState::READY;
                next[m.id] = std::move(sl);
            }
        }
        // Preserve any joinable reader threads from removed slots so ~std::thread() never calls std::terminate().
        for (auto& kv : slots_) {
            if (kv.second && kv.second->log_reader_thr.joinable()) {
                retired_readers_.push_back(std::move(kv.second->log_reader_thr));
            }
        }
        slots_ = std::move(next);
    }

    void set_slot_progress(const std::string& id, ModelRunState st, int pct, const std::string& stage) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = slots_.find(id);
            if (it != slots_.end()) {
                it->second->state = st;
                it->second->load_pct = pct;
                it->second->load_stage = stage;
            }
        }
        notify_ui();
    }

    void fail_slot(const std::string& id, const std::string& err) {
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = slots_.find(id);
            if (it != slots_.end()) {
                it->second->state = ModelRunState::ERROR;
                it->second->pid = -1;
                it->second->port = 0;
                it->second->upstream_port = 0;
                it->second->last_error = err;
                it->second->load_stage = "Error";
            }
        }
        logs.push(id, "[helios-hub] ERROR loading '" + id + "': " + err, "error");
        cv_.notify_all();
        notify_ui();
    }

    static int alloc_ephemeral_port() {
        int s = ::socket(AF_INET, SOCK_STREAM, 0);
        if (s < 0) return -1;
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = 0;
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        if (::bind(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(s);
            return -1;
        }
        socklen_t len = sizeof(addr);
        int port = -1;
        if (::getsockname(s, reinterpret_cast<sockaddr*>(&addr), &len) == 0) {
            port = ntohs(addr.sin_port);
        }
        ::close(s);
        return port;
    }

    std::vector<std::string> build_worker_argv(const ModelProfile& p, int port) const {
        if (p.runner == "helios") {
            std::vector<std::string> a = {
                self_exe, "--serve", "--host", "127.0.0.1", "--port", std::to_string(port),
                "--ctx", std::to_string(p.context_length),
                "--alias", p.id,
                "--model", p.model_path,
                "--quant-profile", p.quant_profile,
                "--ple-mode", p.ple_mode,
                "--ple-cache-mb", std::to_string(p.ple_cache_mb),
                "--kv-quant", p.kv_quant,
                "--reasoning-effort", p.reasoning_effort,
                "--cache-ram-mb", std::to_string(p.cache_ram_mb)
            };
            if (!p.ple_path.empty())    { a.push_back("--ple"); a.push_back(p.ple_path); }
            if (!p.mtp_path.empty())    { a.push_back("--mtp"); a.push_back(p.mtp_path); }
            if (!p.mmproj_path.empty()) { a.push_back("--mmproj"); a.push_back(p.mmproj_path); }
            else                        { a.push_back("--mmproj"); a.push_back("none"); }
            if (!p.dflash_dir.empty())  { a.push_back("--dflash"); a.push_back(p.dflash_dir); }
            if (!p.cache_disk_dir.empty()) {
                a.push_back("--cache-disk"); a.push_back(p.cache_disk_dir);
                a.push_back("--cache-disk-gb"); a.push_back(std::to_string(int(p.cache_disk_gb)));
            }
            if (!p.repack_cache_dir.empty()) {
                a.push_back("--repack-cache"); a.push_back(p.repack_cache_dir);
            }
            for (const auto& l : p.loras) { a.push_back("--lora"); a.push_back(l); }
            for (const auto& x : p.extra_args) a.push_back(x);
            return a;
        }
        // Generic external command runner: substitute ${PORT} and execute via /bin/sh -c "exec ..."
        std::string cmd = p.command;
        std::string ps = std::to_string(port);
        for (size_t pos = 0; (pos = cmd.find("${PORT}", pos)) != std::string::npos; ) {
            cmd.replace(pos, 7, ps);
            pos += ps.size();
        }
        return {"/bin/sh", "-c", "exec " + cmd};
    }

    void read_worker_pipe(const std::string& id, int fd) {
        char buf[4096];
        std::string carry;
        while (!stop_flag_.load()) {
            pollfd pfd{fd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 500);
            if (pr == 0) continue;
            if (pr < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (!(pfd.revents & (POLLIN | POLLHUP | POLLERR))) continue;
            ssize_t n = ::read(fd, buf, sizeof(buf));
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            carry.append(buf, size_t(n));
            size_t nl = 0;
            while ((nl = carry.find('\n')) != std::string::npos) {
                std::string line = carry.substr(0, nl);
                carry.erase(0, nl + 1);
                logs.push(id, line);
                auto upd = parse_worker_load_progress(line);
                if (upd.matched) {
                    std::lock_guard<std::mutex> lk(mu_);
                    auto it = slots_.find(id);
                    if (it != slots_.end() && it->second->state == ModelRunState::LOADING && upd.pct >= it->second->load_pct) {
                        it->second->load_pct = std::min(99, upd.pct);
                        it->second->load_stage = upd.stage;
                    }
                }
            }
        }
        if (!carry.empty()) logs.push(id, carry);
        ::close(fd);
    }

    bool wait_for_health(const std::string& /*id*/, pid_t pid, const std::string& url, int timeout_s, std::string& err_out) {
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(timeout_s);
        while (!stop_flag_.load() && std::chrono::steady_clock::now() < deadline) {
            if (pid > 0) {
                int st = 0;
                pid_t r = ::waitpid(pid, &st, WNOHANG);
                if (r == pid) {
                    err_out = "Worker exited prematurely during startup (status=" + std::to_string(st) + ")";
                    return false;
                }
            }
            auto resp = http_request_simple("GET", url, "", 2000);
            if (resp.ok) return true;
            std::this_thread::sleep_for(std::chrono::milliseconds(400));
        }
        err_out = "Timed out waiting for model health endpoint: " + url;
        return false;
    }

    static void terminate_pid(pid_t pid, int grace_s) {
        if (pid <= 0) return;
        ::kill(-pid, SIGTERM);
        ::kill(pid, SIGTERM);
        auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(std::max(1, grace_s));
        while (std::chrono::steady_clock::now() < deadline) {
            int st = 0;
            pid_t r = ::waitpid(pid, &st, WNOHANG);
            if (r == pid || (r < 0 && errno == ECHILD)) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(100));
        }
        ::kill(-pid, SIGKILL);
        ::kill(pid, SIGKILL);
        int st = 0;
        (void)::waitpid(pid, &st, 0);
    }

    void monitor_loop() {
        while (!stop_flag_.load()) {
            std::this_thread::sleep_for(std::chrono::seconds(2));
            if (stop_flag_.load()) break;

            std::vector<std::string> ttl_evict;
            std::vector<std::pair<std::string, int>> poll_mem;
            bool changed = false;
            int64_t now = now_ms();

            {
                std::lock_guard<std::mutex> lk(mu_);
                for (auto& kv : slots_) {
                    auto& s = *kv.second;
                    if (s.pid > 0 && s.state == ModelRunState::READY) {
                        int st = 0;
                        pid_t r = ::waitpid(s.pid, &st, WNOHANG);
                        if (r == s.pid) {
                            logs.push("hub", "[helios-hub] Worker '" + s.profile.id + "' exited unexpectedly (status=" + std::to_string(st) + ")", "error");
                            s.pid = -1;
                            s.port = 0;
                            s.upstream_port = 0;
                            s.observed_rss_gb = 0.0;
                            s.state = ModelRunState::ERROR;
                            s.last_error = "Worker exited unexpectedly";
                            changed = true;
                            continue;
                        }
                        s.observed_rss_gb = std::max(read_pid_rss_gb(s.pid), s.observed_gpu_delta_gb);
                        if (s.profile.runner == "helios" && s.upstream_port > 0) {
                            poll_mem.push_back({s.profile.id, s.upstream_port});
                        }
                        int eff_ttl = (s.profile.ttl_seconds > 0) ? s.profile.ttl_seconds : config_.default_ttl_seconds;
                        if (eff_ttl > 0 && !s.profile.pinned && s.active_requests == 0 &&
                            (now - s.last_used_ms) >= int64_t(eff_ttl) * 1000LL) {
                            ttl_evict.push_back(s.profile.id);
                        }
                    }
                }
            }

            // Poll /v1/memory & /metrics on running native Helios workers outside lock
            auto parse_prom_metric = [](const std::string& text, const char* name, double& out_val) -> bool {
                size_t nlen = std::strlen(name);
                size_t pos = 0;
                while (pos < text.size()) {
                    size_t nl = text.find('\n', pos);
                    if (nl == std::string::npos) nl = text.size();
                    if (nl - pos > nlen + 1 && text[pos] != '#' &&
                        text.compare(pos, nlen, name) == 0 &&
                        (text[pos + nlen] == ' ' || text[pos + nlen] == '\t')) {
                        out_val = std::strtod(text.c_str() + pos + nlen + 1, nullptr);
                        return true;
                    }
                    pos = nl + 1;
                }
                return false;
            };
            for (const auto& pm : poll_mem) {
                auto mr = http_request_simple("GET", "http://127.0.0.1:" + std::to_string(pm.second) + "/v1/memory", "", 1000);
                auto pr = http_request_simple("GET", "http://127.0.0.1:" + std::to_string(pm.second) + "/metrics", "", 1000);
                std::lock_guard<std::mutex> lk(mu_);
                auto it = slots_.find(pm.first);
                if (it == slots_.end()) continue;
                auto& s = *it->second;
                if (mr.ok && !mr.body.empty()) s.last_memory_json = mr.body;
                if (pr.ok && !pr.body.empty()) {
                    double gen_toks = 0, dec_s = 0, dr_tot = 0, dr_acc = 0, dc_ent = 0, dc_bytes = 0, dc_hits = 0;
                    bool has_g = parse_prom_metric(pr.body, "helios_generated_tokens_total", gen_toks);
                    bool has_s = parse_prom_metric(pr.body, "helios_generation_seconds_total", dec_s);
                    if (has_g && has_s) {
                        uint64_t gt = uint64_t(std::max(0.0, gen_toks));
                        double dt = dec_s - s.prev_decode_sec;
                        if (gt > s.prev_gen_toks && dt > 1e-4) {
                            s.last_decode_tps = double(gt - s.prev_gen_toks) / dt;
                        } else if (gt > 0 && dec_s > 1e-4 && s.last_decode_tps <= 0.0) {
                            s.last_decode_tps = double(gt) / dec_s;
                        }
                        s.prev_gen_toks = gt;
                        s.prev_decode_sec = dec_s;
                    }
                    if (parse_prom_metric(pr.body, "helios_speculative_draft_tokens_total", dr_tot) &&
                        parse_prom_metric(pr.body, "helios_speculative_draft_accepted_total", dr_acc)) {
                        uint64_t dtn = uint64_t(std::max(0.0, dr_tot));
                        uint64_t dan = uint64_t(std::max(0.0, dr_acc));
                        if (dtn > s.prev_draft_tot) {
                            s.last_draft_accept = 100.0 * double(dan - s.prev_draft_acc) / double(dtn - s.prev_draft_tot);
                        } else if (dtn > 0 && s.last_draft_accept <= 0.0) {
                            s.last_draft_accept = 100.0 * double(dan) / double(dtn);
                        }
                        s.prev_draft_tot = dtn;
                        s.prev_draft_acc = dan;
                    }
                    if (parse_prom_metric(pr.body, "helios_disk_cache_entries", dc_ent)) s.disk_cache_entries = uint64_t(std::max(0.0, dc_ent));
                    if (parse_prom_metric(pr.body, "helios_disk_cache_hits_total", dc_hits)) s.disk_cache_hits = uint64_t(std::max(0.0, dc_hits));
                    if (parse_prom_metric(pr.body, "helios_disk_cache_bytes", dc_bytes)) s.disk_cache_gb = dc_bytes / (1024.0 * 1024.0 * 1024.0);
                }
            }

            for (const auto& id : ttl_evict) {
                logs.push("hub", "[helios-hub] Idle TTL expired for '" + id + "' — unloading");
                unload_model(id, false);
            }
            if (changed) notify_ui();
        }
    }
};

} // namespace halo
