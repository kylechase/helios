#pragma once
#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <filesystem>
#include <functional>
#include <iomanip>
#include <map>
#include <memory>
#include <mutex>
#include <set>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "fabric_guard.hpp"
#include "model_asr.hpp"
#include "model_cohere_asr.hpp"
#include "model_diarize.hpp"
#include "model_flux2.hpp"
#include "model_qwen3.hpp"
#include "model_qwen35.hpp"
#include "model_tts.hpp"
#include "npu_device.hpp"
#include "npu_pool.hpp"
#include "npu_scheduler.hpp"
#include "xdna_engine.hpp"

namespace halo::npu {

enum class NpuModelKind {
    EMBEDDING,
    RERANKER,
    DECIDER,
    CHAT,
    ASR,
    TTS,
    IMAGE_GEN
};

struct NpuModelSpec {
    std::string id;               // Canonical Halogen/OpenAI model ID
    std::string kernel_family;    // Shared compiled XDNA2 kernel family
    NpuModelKind kind;
    NpuPriority priority;
    int target_phase;             // Implementation phase (1..4)
    std::string endpoint;         // Primary HTTP endpoint
    std::string upstream_hf;      // Open Apache-2.0 / MIT upstream repo
};

struct NpuModelTtl {
    int ttl_sec = 0;   // 0 => pinned (never auto-unload)
    bool lazy = false; // true => defer loading until first request
};

struct NpuConfig {
    std::vector<std::string> requested_models; // Empty => NPU disabled
    std::map<std::string, NpuModelTtl> model_ttls; // Per-model idle unload TTL + lazy flag
    int ttl_poll_ms = 2000;                    // Background reaper poll interval (ms)
    std::string models_dir = "/models/npu";
    std::string kernels_dir = "/opt/helios/npu_kernels/build";
    std::string device_path = "/dev/accel/accel0";
    bool pin_fclk = false;
    bool require_fclk_lock = true;
    bool allow_without_hw = false; // For local tests / dry-run inspection
};

struct NpuHttpResponse {
    int status = 200;
    std::string content_type = "application/json";
    std::string body;
};

struct NpuManager {
    NpuConfig cfg;
    FabricStatus fabric;
    NpuDevice device;
    Xdna1024Engine shared_xdna;
    NpuScheduler scheduler;
    std::vector<NpuModelSpec> active_models;
    std::set<std::string> active_ids;
    std::unique_ptr<Qwen3NpuModel> embed_model;
    std::unique_ptr<Qwen3NpuModel> rerank_model;
    std::unique_ptr<Qwen35NpuModel> decider_model;
    std::unique_ptr<Qwen35NpuModel> chat2b_model;
    std::unique_ptr<Qwen3AsrNpuModel> asr_model;
    std::unique_ptr<Qwen3AsrNpuModel> asr_17b_model;
    std::unique_ptr<CohereAsrV2NpuModel> cohere_asr_model;
    std::unique_ptr<EcapaTdnnModel> diarize_model;
    std::unique_ptr<Qwen3TtsNpuModel> tts_model;
    std::unique_ptr<Flux2KleinNpuModel> flux2_model;

    // Per-model TTL & idle tracking (guarded by ttl_mu; load/unload happens on scheduler thread)
    mutable std::mutex ttl_mu;
    std::condition_variable ttl_cv;
    std::map<std::string, std::chrono::steady_clock::time_point> last_used;
    std::set<std::string> in_use;
    std::atomic<bool> reaper_running{false};
    std::thread reaper_thread;
    uint64_t unload_count = 0;
    uint64_t reload_count = 0;
    bool initialized = false;

    static const std::vector<NpuModelSpec>& catalog() {
        static const std::vector<NpuModelSpec> kCatalog = {
            {"qwen3-embedding-0.6b", "qwen3_0.6b", NpuModelKind::EMBEDDING, NpuPriority::HIGH,            1, "/v1/embeddings",           "Qwen/Qwen3-Embedding-0.6B"},
            {"qwen3-reranker-0.6b",  "qwen3_0.6b", NpuModelKind::RERANKER,  NpuPriority::HIGH,            1, "/v1/rerank",               "Qwen/Qwen3-Reranker-0.6B"},
            {"decider-0.8b",         "qwen35",     NpuModelKind::DECIDER,   NpuPriority::HIGH,            2, "/v1/systemone",            "Mapika/decider-0.8b"},
            {"qwen3.5-2b",           "qwen35",     NpuModelKind::CHAT,      NpuPriority::NORMAL,          2, "/v1/chat/completions",     "Qwen/Qwen3.5-2B"},
            {"cohere-transcribe-2-nano", "cohere_asr_v2", NpuModelKind::ASR,       NpuPriority::NORMAL,          3, "/v1/audio/transcriptions", "CohereLabs/cohere-transcribe-2.0-nano"},
            {"qwen3-asr-1.7b",           "qwen3_asr",     NpuModelKind::ASR,       NpuPriority::NORMAL,          3, "/v1/audio/transcriptions", "Qwen/Qwen3-ASR-1.7B"},
            {"qwen3-asr-0.6b",           "qwen3_asr",     NpuModelKind::ASR,       NpuPriority::NORMAL,          3, "/v1/audio/transcriptions", "Qwen/Qwen3-ASR-0.6B"},
            {"ecapa-tdnn-diarize",       "ecapa_tdnn",    NpuModelKind::ASR,       NpuPriority::NORMAL,          3, "/v1/audio/transcriptions", "kjarni-ai/ecapa-voxceleb"},
            {"qwen3-tts",            "qwen3_tts",  NpuModelKind::TTS,       NpuPriority::NORMAL,          3, "/v1/audio/speech",         "Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"},
            {"flux2-klein-4b",       "flux2_dit",  NpuModelKind::IMAGE_GEN, NpuPriority::LOW_PREEMPTIBLE, 4, "/v1/images/generations",   "black-forest-labs/FLUX.2-klein-4B"},
        };
        return kCatalog;
    }

    static std::string to_lower_trim(std::string s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        return s;
    }

    static std::vector<std::string> parse_model_list(const std::string& csv) {
        std::vector<std::string> out;
        std::set<std::string> seen;
        std::istringstream iss(csv);
        std::string item;
        while (std::getline(iss, item, ',')) {
            item = to_lower_trim(item);
            if (item.empty() || item == "none" || item == "off" || item == "0") continue;
            if (item == "all") {
                for (const auto& spec : catalog()) {
                    if (seen.insert(spec.id).second) out.push_back(spec.id);
                }
                continue;
            }
            if (seen.insert(item).second) out.push_back(item);
        }
        return out;
    }

    static const NpuModelSpec* find_spec(const std::string& id) {
        std::string key = to_lower_trim(id);
        for (const auto& spec : catalog()) {
            if (spec.id == key) return &spec;
        }
        return nullptr;
    }

    bool enabled() const { return !active_models.empty(); }
    bool has_model(const std::string& id) const { return active_ids.count(to_lower_trim(id)) > 0; }

    static std::string find_gguf_in_candidates(const std::vector<std::string>& paths) {
        namespace fs = std::filesystem;
        for (const auto& p : paths) {
            std::error_code ec;
            if (fs::is_regular_file(p, ec)) return p;
            if (fs::is_directory(p, ec)) {
                for (const auto& e : fs::directory_iterator(p, ec)) {
                    if (e.is_regular_file(ec) && e.path().extension() == ".gguf") {
                        return e.path().string();
                    }
                }
            }
        }
        return {};
    }

    // Parse per-model TTL specification (supports named presets + per-model overrides):
    //   Presets: "off" (all pinned), "balanced" (pin tiny 0.6B/0.8B; lazy+TTL heavy flux2/asr/2b),
    //            "aggressive" (all 6 models 2m:lazy).
    //   Custom:  "flux2-klein-4b=300,qwen3-asr-0.6b=10m"
    //            "balanced,qwen3.5-2b=0"
    //            "default=5m,qwen3-embedding-0.6b=0,flux2-klein-4b=180s:lazy"
    // Units: s (default), m (minutes), h (hours), or 0/never/pin/off (pinned forever).
    // Optional ":lazy" suffix defers loading until the first request.
    static bool parse_duration_sec(const std::string& raw, int& sec_out) {
        std::string v = to_lower_trim(raw);
        if (v.empty()) return false;
        if (v == "0" || v == "never" || v == "off" || v == "pin" || v == "none") {
            sec_out = 0;
            return true;
        }
        int mult = 1;
        if (v.back() == 's') { mult = 1; v.pop_back(); }
        else if (v.back() == 'm') { mult = 60; v.pop_back(); }
        else if (v.back() == 'h') { mult = 3600; v.pop_back(); }
        if (v.empty()) return false;
        for (char c : v) if (!std::isdigit(static_cast<unsigned char>(c))) return false;
        long long n = std::atoll(v.c_str()) * mult;
        if (n < 0 || n > 30LL * 86400LL) return false;
        sec_out = int(n);
        return true;
    }

    static std::map<std::string, NpuModelTtl> parse_ttl_spec(const std::string& csv, bool* ok_out = nullptr) {
        std::map<std::string, NpuModelTtl> out;
        bool ok = true;
        std::istringstream iss(csv);
        std::string item;
        NpuModelTtl def_ttl;
        bool has_default = false;
        std::map<std::string, NpuModelTtl> preset_map;
        std::map<std::string, NpuModelTtl> explicit_map;

        while (std::getline(iss, item, ',')) {
            item = to_lower_trim(item);
            if (item.empty()) continue;
            size_t eq = item.find('=');
            if (eq == std::string::npos) {
                if (item == "off" || item == "none" || item == "pin" || item == "disabled") {
                    preset_map.clear();
                    has_default = false;
                    for (const auto& spec : catalog()) preset_map[spec.id] = NpuModelTtl{0, false};
                    continue;
                }
                if (item == "balanced" || item == "auto") {
                    preset_map["qwen3-embedding-0.6b"] = NpuModelTtl{0, false};
                    preset_map["qwen3-reranker-0.6b"]  = NpuModelTtl{0, false};
                    preset_map["decider-0.8b"]         = NpuModelTtl{0, false};
                    preset_map["qwen3.5-2b"]           = NpuModelTtl{600, true};
                    preset_map["qwen3-asr-0.6b"]           = NpuModelTtl{300, true};
                    preset_map["qwen3-asr-1.7b"]           = NpuModelTtl{300, true};
                    preset_map["cohere-transcribe-2-nano"] = NpuModelTtl{300, true};
                    preset_map["ecapa-tdnn-diarize"]       = NpuModelTtl{300, true};
                    preset_map["qwen3-tts"]            = NpuModelTtl{300, true};
                    preset_map["flux2-klein-4b"]       = NpuModelTtl{300, true};
                    continue;
                }
                if (item == "aggressive") {
                    for (const auto& spec : catalog()) preset_map[spec.id] = NpuModelTtl{120, true};
                    continue;
                }
                ok = false;
                continue;
            }
            std::string key = to_lower_trim(item.substr(0, eq));
            std::string val = to_lower_trim(item.substr(eq + 1));
            bool lazy = false;
            size_t colon = val.find(':');
            if (colon != std::string::npos) {
                std::string flag = to_lower_trim(val.substr(colon + 1));
                val = to_lower_trim(val.substr(0, colon));
                if (flag == "lazy") lazy = true;
                else if (flag == "eager") lazy = false;
                else { ok = false; continue; }
            }
            int sec = 0;
            if (!parse_duration_sec(val, sec)) { ok = false; continue; }
            NpuModelTtl t{sec, lazy};
            if (key == "default" || key == "*" || key == "all") {
                def_ttl = t;
                has_default = true;
            } else if (find_spec(key) != nullptr) {
                explicit_map[key] = t;
            } else {
                ok = false;
            }
        }
        if (has_default) {
            for (const auto& spec : catalog()) out[spec.id] = def_ttl;
        }
        for (const auto& kv : preset_map) out[kv.first] = kv.second;
        for (const auto& kv : explicit_map) out[kv.first] = kv.second;
        if (ok_out) *ok_out = ok;
        return out;
    }

    NpuModelTtl ttl_for(const std::string& id) const {
        auto it = cfg.model_ttls.find(to_lower_trim(id));
        return (it != cfg.model_ttls.end()) ? it->second : NpuModelTtl{};
    }

    bool is_model_loaded(const std::string& id) const {
        if (id == "qwen3-embedding-0.6b") return embed_model && embed_model->loaded;
        if (id == "qwen3-reranker-0.6b")  return rerank_model && rerank_model->loaded;
        if (id == "decider-0.8b")         return decider_model && decider_model->loaded;
        if (id == "qwen3.5-2b")           return chat2b_model && chat2b_model->loaded;
        if (id == "qwen3-asr-0.6b")           return asr_model && asr_model->loaded;
        if (id == "qwen3-asr-1.7b")           return asr_17b_model && asr_17b_model->loaded;
        if (id == "cohere-transcribe-2-nano") return cohere_asr_model && cohere_asr_model->loaded;
        if (id == "ecapa-tdnn-diarize")       return diarize_model && diarize_model->loaded;
        if (id == "qwen3-tts")            return tts_model && tts_model->loaded;
        if (id == "flux2-klein-4b")       return flux2_model && flux2_model->loaded;
        return false;
    }

    bool has_weights_on_disk(const std::string& id) const {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (id == "qwen3-embedding-0.6b") {
            return !find_gguf_in_candidates({
                cfg.models_dir + "/qwen3-embedding-0.6b",
                "/models/Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-f16.gguf",
                "/models/Qwen/Qwen3-Embedding-0.6B-GGUF"
            }).empty();
        }
        if (id == "qwen3-reranker-0.6b") {
            return !find_gguf_in_candidates({
                cfg.models_dir + "/qwen3-reranker-0.6b",
                "/models/Qwen/Qwen3-Reranker-0.6B-GGUF/Qwen3-Reranker-0.6B-f16.gguf",
                "/models/Qwen/Qwen3-Reranker-0.6B-GGUF"
            }).empty();
        }
        if (id == "decider-0.8b") {
            return !find_gguf_in_candidates({cfg.models_dir + "/decider-0.8b", "/models/decider-0.8b"}).empty();
        }
        if (id == "qwen3.5-2b") {
            return !find_gguf_in_candidates({cfg.models_dir + "/qwen3.5-2b", "/models/unsloth/Qwen3.5-2B-GGUF"}).empty();
        }
        if (id == "qwen3-asr-0.6b") {
            for (const std::string& cand : {cfg.models_dir + "/qwen3-asr-0.6b",
                                            std::string("/models/Qwen/Qwen3-ASR-0.6B"),
                                            std::string("/models/qwen3-asr-0.6b")}) {
                if (fs::is_regular_file(cand + "/model.safetensors", ec) ||
                    fs::is_regular_file(cand + "/model-00001-of-00002.safetensors", ec)) return true;
            }
            return false;
        }
        if (id == "qwen3-asr-1.7b") {
            for (const std::string& cand : {cfg.models_dir + "/qwen3-asr-1.7b",
                                            std::string("/models/Qwen/Qwen3-ASR-1.7B"),
                                            std::string("/models/qwen3-asr-1.7b")}) {
                if (fs::is_regular_file(cand + "/model.safetensors", ec) ||
                    fs::is_regular_file(cand + "/model-00001-of-00002.safetensors", ec)) return true;
            }
            return false;
        }
        if (id == "cohere-transcribe-2-nano") {
            for (const std::string& cand : {cfg.models_dir + "/cohere-transcribe-2-nano",
                                            cfg.models_dir + "/cohere-transcribe-2.0-nano",
                                            std::string("/models/CohereLabs/cohere-transcribe-2.0-nano"),
                                            std::string("/models/cohere-transcribe-2-nano")}) {
                if (fs::is_regular_file(cand + "/model.safetensors", ec) &&
                    fs::is_regular_file(cand + "/tokenizer.json", ec)) return true;
            }
            return false;
        }
        if (id == "ecapa-tdnn-diarize") {
            for (const std::string& cand : {cfg.models_dir + "/ecapa-tdnn-diarize",
                                            cfg.models_dir + "/ecapa-voxceleb",
                                            std::string("/models/npu/ecapa-tdnn-diarize"),
                                            std::string("/models/ecapa-voxceleb")}) {
                if (fs::is_regular_file(cand + "/model.safetensors", ec)) return true;
            }
            return false;
        }
        if (id == "qwen3-tts") {
            for (const std::string& cand : {cfg.models_dir + "/qwen3-tts",
                                            cfg.models_dir + "/qwen3-tts-0.6b",
                                            cfg.models_dir + "/qwen3-tts-1.7b",
                                            std::string("/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"),
                                            std::string("/models/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"),
                                            std::string("/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
                                            std::string("/models/qwen3-tts")}) {
                if (fs::is_regular_file(cand + "/model.safetensors", ec) &&
                    fs::is_regular_file(cand + "/speech_tokenizer/model.safetensors", ec)) return true;
            }
            return false;
        }
        if (id == "flux2-klein-4b") {
            for (const std::string& cand : {cfg.models_dir + "/flux2-klein-4b",
                                            std::string("/models/black-forest-labs/FLUX.2-klein-4B"),
                                            std::string("/models/flux2-klein-4b")}) {
                if (fs::is_regular_file(cand + "/taef2.safetensors", ec) &&
                    fs::is_directory(cand + "/transformer", ec)) return true;
            }
            return false;
        }
        return false;
    }

    bool can_serve_model(const std::string& id) const {
        return has_model(id) && (is_model_loaded(id) || has_weights_on_disk(id));
    }

    void touch_model(const std::string& id) {
        std::lock_guard<std::mutex> lk(ttl_mu);
        last_used[id] = std::chrono::steady_clock::now();
    }

    void mark_in_use(const std::string& id, bool busy) {
        std::lock_guard<std::mutex> lk(ttl_mu);
        if (busy) {
            in_use.insert(id);
            last_used[id] = std::chrono::steady_clock::now();
        } else {
            in_use.erase(id);
            last_used[id] = std::chrono::steady_clock::now();
        }
    }

    bool load_model_by_id(const std::string& id, bool is_reload = false) {
        shared_xdna.dev = &device;
        shared_xdna.kernels_dir = cfg.kernels_dir;
        bool ok = false;
        if (id == "qwen3-embedding-0.6b") {
            if (embed_model && embed_model->loaded) return true;
            std::string p = find_gguf_in_candidates({
                cfg.models_dir + "/qwen3-embedding-0.6b",
                "/models/Qwen/Qwen3-Embedding-0.6B-GGUF/Qwen3-Embedding-0.6B-f16.gguf",
                "/models/Qwen/Qwen3-Embedding-0.6B-GGUF"
            });
            if (!p.empty()) {
                auto m = std::make_unique<Qwen3NpuModel>();
                if (m->load_gguf(p, false, &shared_xdna)) { embed_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: qwen3-embedding-0.6b GGUF not found under %s or /models/Qwen/\n", cfg.models_dir.c_str());
            }
        } else if (id == "qwen3-reranker-0.6b") {
            if (rerank_model && rerank_model->loaded) return true;
            std::string p = find_gguf_in_candidates({
                cfg.models_dir + "/qwen3-reranker-0.6b",
                "/models/Qwen/Qwen3-Reranker-0.6B-GGUF/Qwen3-Reranker-0.6B-f16.gguf",
                "/models/Qwen/Qwen3-Reranker-0.6B-GGUF"
            });
            if (!p.empty()) {
                auto m = std::make_unique<Qwen3NpuModel>();
                if (m->load_gguf(p, true, &shared_xdna)) { rerank_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: qwen3-reranker-0.6b GGUF not found under %s or /models/Qwen/\n", cfg.models_dir.c_str());
            }
        } else if (id == "decider-0.8b") {
            if (decider_model && decider_model->loaded) return true;
            std::string p = find_gguf_in_candidates({cfg.models_dir + "/decider-0.8b", "/models/decider-0.8b"});
            if (!p.empty()) {
                auto m = std::make_unique<Qwen35NpuModel>();
                if (m->load_gguf(p, true, &shared_xdna)) { decider_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: decider-0.8b GGUF not found under %s\n", cfg.models_dir.c_str());
            }
        } else if (id == "qwen3.5-2b") {
            if (chat2b_model && chat2b_model->loaded) return true;
            std::string p = find_gguf_in_candidates({cfg.models_dir + "/qwen3.5-2b", "/models/unsloth/Qwen3.5-2B-GGUF"});
            if (!p.empty()) {
                auto m = std::make_unique<Qwen35NpuModel>();
                if (m->load_gguf(p, false, &shared_xdna)) { chat2b_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: qwen3.5-2b GGUF not found under %s\n", cfg.models_dir.c_str());
            }
        } else if (id == "qwen3-asr-0.6b") {
            if (asr_model && asr_model->loaded) return true;
            namespace fs = std::filesystem;
            std::string dir;
            for (const std::string& cand : {cfg.models_dir + "/qwen3-asr-0.6b",
                                            std::string("/models/Qwen/Qwen3-ASR-0.6B"),
                                            std::string("/models/qwen3-asr-0.6b")}) {
                std::error_code ec;
                if (fs::is_regular_file(cand + "/model.safetensors", ec) ||
                    fs::is_regular_file(cand + "/model-00001-of-00002.safetensors", ec)) { dir = cand; break; }
            }
            if (!dir.empty()) {
                auto m = std::make_unique<Qwen3AsrNpuModel>();
                if (m->load_dir(dir, &shared_xdna)) { asr_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: qwen3-asr-0.6b safetensors not found under %s/qwen3-asr-0.6b\n", cfg.models_dir.c_str());
            }
        } else if (id == "qwen3-asr-1.7b") {
            if (asr_17b_model && asr_17b_model->loaded) return true;
            namespace fs = std::filesystem;
            std::string dir;
            for (const std::string& cand : {cfg.models_dir + "/qwen3-asr-1.7b",
                                            std::string("/models/Qwen/Qwen3-ASR-1.7B"),
                                            std::string("/models/qwen3-asr-1.7b")}) {
                std::error_code ec;
                if (fs::is_regular_file(cand + "/model.safetensors", ec) ||
                    fs::is_regular_file(cand + "/model-00001-of-00002.safetensors", ec)) { dir = cand; break; }
            }
            if (!dir.empty()) {
                auto m = std::make_unique<Qwen3AsrNpuModel>();
                if (m->load_dir(dir, &shared_xdna)) { asr_17b_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: qwen3-asr-1.7b safetensors not found under %s/qwen3-asr-1.7b\n", cfg.models_dir.c_str());
            }
        } else if (id == "cohere-transcribe-2-nano") {
            if (cohere_asr_model && cohere_asr_model->loaded) return true;
            namespace fs = std::filesystem;
            std::string dir;
            for (const std::string& cand : {cfg.models_dir + "/cohere-transcribe-2-nano",
                                            cfg.models_dir + "/cohere-transcribe-2.0-nano",
                                            std::string("/models/CohereLabs/cohere-transcribe-2.0-nano"),
                                            std::string("/models/cohere-transcribe-2-nano")}) {
                std::error_code ec;
                if (fs::is_regular_file(cand + "/model.safetensors", ec) &&
                    fs::is_regular_file(cand + "/tokenizer.json", ec)) { dir = cand; break; }
            }
            if (!dir.empty()) {
                auto m = std::make_unique<CohereAsrV2NpuModel>();
                if (m->load_dir(dir, &shared_xdna)) { cohere_asr_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: cohere-transcribe-2-nano safetensors not found under %s/cohere-transcribe-2-nano\n", cfg.models_dir.c_str());
            }
        } else if (id == "ecapa-tdnn-diarize") {
            if (diarize_model && diarize_model->loaded) return true;
            namespace fs = std::filesystem;
            std::string dir;
            for (const std::string& cand : {cfg.models_dir + "/ecapa-tdnn-diarize",
                                            cfg.models_dir + "/ecapa-voxceleb",
                                            std::string("/models/npu/ecapa-tdnn-diarize"),
                                            std::string("/models/ecapa-voxceleb")}) {
                std::error_code ec;
                if (fs::is_regular_file(cand + "/model.safetensors", ec)) { dir = cand; break; }
            }
            if (!dir.empty()) {
                auto m = std::make_unique<EcapaTdnnModel>();
                if (m->load_dir(dir)) { diarize_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: ecapa-tdnn-diarize safetensors not found under %s/ecapa-tdnn-diarize\n", cfg.models_dir.c_str());
            }
        } else if (id == "qwen3-tts") {
            if (tts_model && tts_model->loaded) return true;
            namespace fs = std::filesystem;
            std::string dir;
            for (const std::string& cand : {cfg.models_dir + "/qwen3-tts",
                                            cfg.models_dir + "/qwen3-tts-0.6b",
                                            cfg.models_dir + "/qwen3-tts-1.7b",
                                            std::string("/models/Qwen/Qwen3-TTS-12Hz-1.7B-CustomVoice"),
                                            std::string("/models/Qwen/Qwen3-TTS-12Hz-0.6B-CustomVoice"),
                                            std::string("/models/Qwen/Qwen3-TTS-12Hz-1.7B-Base"),
                                            std::string("/models/qwen3-tts")}) {
                std::error_code ec;
                if (fs::is_regular_file(cand + "/model.safetensors", ec) &&
                    fs::is_regular_file(cand + "/speech_tokenizer/model.safetensors", ec)) { dir = cand; break; }
            }
            if (!dir.empty()) {
                auto m = std::make_unique<Qwen3TtsNpuModel>();
                if (m->load_dir(dir, &shared_xdna)) { tts_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: qwen3-tts safetensors not found under %s/qwen3-tts\n", cfg.models_dir.c_str());
            }
        } else if (id == "flux2-klein-4b") {
            if (flux2_model && flux2_model->loaded) return true;
            namespace fs = std::filesystem;
            std::string dir;
            for (const std::string& cand : {cfg.models_dir + "/flux2-klein-4b",
                                            std::string("/models/black-forest-labs/FLUX.2-klein-4B"),
                                            std::string("/models/flux2-klein-4b")}) {
                std::error_code ec;
                if (fs::is_regular_file(cand + "/taef2.safetensors", ec) &&
                    fs::is_directory(cand + "/transformer", ec)) { dir = cand; break; }
            }
            if (!dir.empty()) {
                auto m = std::make_unique<Flux2KleinNpuModel>();
                if (m->load_dir(dir, &shared_xdna)) { flux2_model = std::move(m); ok = true; }
            } else {
                fprintf(stderr, "[helios-npu] Note: flux2-klein-4b safetensors not found under %s/flux2-klein-4b\n", cfg.models_dir.c_str());
            }
        }
        if (ok) {
            touch_model(id);
            if (is_reload) {
                reload_count++;
                fprintf(stderr, "[helios-npu] On-demand loaded %s (reloads=%llu)\n", id.c_str(), (unsigned long long)reload_count);
            }
        }
        return ok;
    }

    bool unload_model_by_id(const std::string& id, double idle_sec = 0.0) {
        bool did = false;
        if (id == "qwen3-embedding-0.6b" && embed_model) { embed_model.reset(); did = true; }
        else if (id == "qwen3-reranker-0.6b" && rerank_model) { rerank_model.reset(); did = true; }
        else if (id == "decider-0.8b" && decider_model) { decider_model.reset(); did = true; }
        else if (id == "qwen3.5-2b" && chat2b_model) { chat2b_model.reset(); did = true; }
        else if (id == "qwen3-asr-0.6b" && asr_model) { asr_model.reset(); did = true; }
        else if (id == "qwen3-asr-1.7b" && asr_17b_model) { asr_17b_model.reset(); did = true; }
        else if (id == "cohere-transcribe-2-nano" && cohere_asr_model) { cohere_asr_model.reset(); did = true; }
        else if (id == "ecapa-tdnn-diarize" && diarize_model) { diarize_model.reset(); did = true; }
        else if (id == "qwen3-tts" && tts_model) { tts_model.reset(); did = true; }
        else if (id == "flux2-klein-4b" && flux2_model) { flux2_model.reset(); did = true; }
        if (did) {
            unload_count++;
            fprintf(stderr, "[helios-npu] Unloaded %s after %.1fs idle (ttl=%ds, unloads=%llu)\n",
                    id.c_str(), idle_sec, ttl_for(id).ttl_sec, (unsigned long long)unload_count);
        }
        return did;
    }

    // Must be called on the NPU scheduler thread; checks all configured TTLs and unloads expired models.
    void reap_expired_models_on_worker() {
        auto now = std::chrono::steady_clock::now();
        for (const auto& spec : active_models) {
            int ttl = ttl_for(spec.id).ttl_sec;
            if (ttl <= 0 || !is_model_loaded(spec.id)) continue;
            double idle_s = 0.0;
            bool expired = false;
            {
                std::lock_guard<std::mutex> lk(ttl_mu);
                if (in_use.count(spec.id)) continue;
                auto it = last_used.find(spec.id);
                if (it != last_used.end()) {
                    idle_s = std::chrono::duration<double>(now - it->second).count();
                    expired = (idle_s >= double(ttl));
                }
            }
            if (expired) unload_model_by_id(spec.id, idle_s);
        }
    }

    void start_ttl_reaper() {
        bool any_ttl = false;
        for (const auto& spec : active_models) {
            if (ttl_for(spec.id).ttl_sec > 0) { any_ttl = true; break; }
        }
        if (!any_ttl) return;
        bool expected = false;
        if (!reaper_running.compare_exchange_strong(expected, true)) return;
        reaper_thread = std::thread([this]() {
            while (reaper_running.load()) {
                {
                    std::unique_lock<std::mutex> lk(ttl_mu);
                    ttl_cv.wait_for(lk, std::chrono::milliseconds(std::max(25, cfg.ttl_poll_ms)),
                                    [&]() { return !reaper_running.load(); });
                }
                if (!reaper_running.load()) break;
                // Quick lock-checked scan before submitting a scheduler job
                auto now = std::chrono::steady_clock::now();
                bool need_reap = false;
                {
                    std::lock_guard<std::mutex> lk(ttl_mu);
                    for (const auto& spec : active_models) {
                        int ttl = ttl_for(spec.id).ttl_sec;
                        if (ttl <= 0 || in_use.count(spec.id)) continue;
                        auto it = last_used.find(spec.id);
                        if (it != last_used.end() &&
                            std::chrono::duration<double>(now - it->second).count() >= double(ttl)) {
                            need_reap = true;
                            break;
                        }
                    }
                }
                if (need_reap && reaper_running.load()) {
                    try {
                        scheduler.submit_once(NpuPriority::LOW_PREEMPTIBLE, "ttl-reap", [this]() {
                            reap_expired_models_on_worker();
                        }).get();
                    } catch (...) {}
                }
            }
        });
    }

    void stop_ttl_reaper() {
        bool expected = true;
        if (!reaper_running.compare_exchange_strong(expected, false)) return;
        {
            std::lock_guard<std::mutex> lk(ttl_mu);
            ttl_cv.notify_all();
        }
        if (reaper_thread.joinable()) reaper_thread.join();
    }

    // Load all non-lazy enabled models at startup (lazy models defer until first request!)
    void load_phase1_models() {
        shared_xdna.dev = &device;
        shared_xdna.kernels_dir = cfg.kernels_dir;
        for (const auto& spec : active_models) {
            auto t = ttl_for(spec.id);
            if (t.lazy) {
                fprintf(stderr, "[helios-npu] Deferring %s (lazy load enabled, ttl=%ds)\n", spec.id.c_str(), t.ttl_sec);
                continue;
            }
            load_model_by_id(spec.id, false);
        }
    }

    bool init(const NpuConfig& c,
              const std::vector<std::string>& drm_roots = {"/host/sys/class/drm", "/sys/class/drm"},
              const std::vector<std::string>& sys_roots = {"/host/sys", "/sys"}) {
        cfg = c;
        active_models.clear();
        active_ids.clear();
        embed_model.reset();
        rerank_model.reset();
        decider_model.reset();
        chat2b_model.reset();
        asr_model.reset();
        asr_17b_model.reset();
        diarize_model.reset();
        tts_model.reset();
        flux2_model.reset();

        if (cfg.requested_models.empty()) {
            initialized = true;
            return true;
        }

        for (const auto& id : cfg.requested_models) {
            const NpuModelSpec* spec = find_spec(id);
            if (!spec) {
                fprintf(stderr, "[helios-npu] ERROR: unknown NPU model '%s'. Valid models:", id.c_str());
                for (const auto& s : catalog()) fprintf(stderr, " %s", s.id.c_str());
                fprintf(stderr, "\n");
                return false;
            }
            active_models.push_back(*spec);
            active_ids.insert(spec->id);
        }

        // 1. Strix Halo GPU fabric clock safety check (prevents hard hangs under concurrent AMD GPU+XDNA2 load).
        //    On non-AMD hosts (e.g., Intel Panther Lake NPU 5), pp_dpm_fclk does not exist and is not required.
        fabric = FabricGuard::ensure_locked(cfg.pin_fclk, drm_roots);
#ifdef HALO_USE_INTEL_NPU
        if (!fabric.found) {
            fabric.locked = true;
            fabric.message = "Intel host detected (AMD Strix Halo pp_dpm_fclk guard disabled)";
        }
#endif
        fprintf(stderr, "[helios-npu] FabricGuard: %s\n", fabric.message.c_str());
        if (cfg.require_fclk_lock && !fabric.locked && !cfg.allow_without_hw) {
            fprintf(stderr, "[helios-npu] REFUSING to enable NPU while GPU fabric clock is unlocked!\n");
            return false;
        }

        // 2. Open NPU device (AMD XDNA2 via XRT or Intel NPU 5 via Level Zero + OpenVINO)
        bool dev_ok = device.open(cfg.device_path, sys_roots);
        if (dev_ok) {
            fprintf(stderr, "[helios-npu] Opened %s (backend=%s, fw=%s)\n",
                    device.info.device_path.c_str(),
                    device.info.backend_name.c_str(),
                    device.info.fw_version.empty() ? "unknown" : device.info.fw_version.c_str());
        } else {
            fprintf(stderr, "[helios-npu] Device open status: %s\n", device.info.error.c_str());
            if (!cfg.allow_without_hw) return false;
        }

        // 3. Load Phase 1 GGUF weights (embedding / reranker) if present
        load_phase1_models();

        // 4. Start dedicated NPU scheduler thread + optional per-model TTL reaper
        scheduler.start();
        start_ttl_reaper();
        initialized = true;
        fprintf(stderr, "[helios-npu] Ready with %zu configured supporting model(s):", active_models.size());
        for (const auto& m : active_models) {
            auto t = ttl_for(m.id);
            if (t.ttl_sec > 0 || t.lazy) {
                fprintf(stderr, " %s(ttl=%ds%s)", m.id.c_str(), t.ttl_sec, t.lazy ? ",lazy" : "");
            } else {
                fprintf(stderr, " %s", m.id.c_str());
            }
        }
        fprintf(stderr, "\n");
        return true;
    }

    void shutdown() {
        stop_ttl_reaper();
        scheduler.stop();
        device.close();
        initialized = false;
    }

    std::vector<std::string> model_ids() const {
        std::vector<std::string> ids;
        ids.reserve(active_models.size());
        for (const auto& m : active_models) ids.push_back(m.id);
        return ids;
    }

    static std::string esc(const std::string& s) {
        std::string out;
        out.reserve(s.size() + 16);
        const size_t n = s.size();
        size_t i = 0;
        while (i < n) {
            unsigned char c = static_cast<unsigned char>(s[i]);
            if (c < 0x80) {
                if (c == '"') out += "\\\"";
                else if (c == '\\') out += "\\\\";
                else if (c == '\b') out += "\\b";
                else if (c == '\f') out += "\\f";
                else if (c == '\n') out += "\\n";
                else if (c == '\r') out += "\\r";
                else if (c == '\t') out += "\\t";
                else if (c < 0x20) { char buf[8]; std::snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
                else out.push_back(char(c));
                i += 1;
            } else if (c >= 0xC2 && c <= 0xDF && i + 2 <= n &&
                       (static_cast<unsigned char>(s[i + 1]) & 0xC0) == 0x80) {
                out.append(s, i, 2); i += 2;
            } else if (c >= 0xE0 && c <= 0xEF && i + 3 <= n) {
                unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
                unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
                if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 &&
                    !(c == 0xE0 && b1 < 0xA0) && !(c == 0xED && b1 > 0x9F)) {
                    out.append(s, i, 3); i += 3;
                } else { out += "\xEF\xBF\xBD"; i += 1; }
            } else if (c >= 0xF0 && c <= 0xF4 && i + 4 <= n) {
                unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
                unsigned char b2 = static_cast<unsigned char>(s[i + 2]);
                unsigned char b3 = static_cast<unsigned char>(s[i + 3]);
                if ((b1 & 0xC0) == 0x80 && (b2 & 0xC0) == 0x80 && (b3 & 0xC0) == 0x80 &&
                    !(c == 0xF0 && b1 < 0x90) && !(c == 0xF4 && b1 > 0x8F)) {
                    out.append(s, i, 4); i += 4;
                } else { out += "\xEF\xBF\xBD"; i += 1; }
            } else {
                out += "\xEF\xBF\xBD";
                i += 1;
            }
        }
        return out;
    }

    struct ScopedModelUse {
        NpuManager* mgr = nullptr;
        std::string id;
        ScopedModelUse(NpuManager* m, const std::string& mid) : mgr(m), id(mid) {
            if (mgr) mgr->mark_in_use(id, true);
        }
        ~ScopedModelUse() {
            if (mgr) mgr->mark_in_use(id, false);
        }
    };

    std::string health_json_fragment() const {
        auto now = std::chrono::steady_clock::now();
        std::ostringstream oss;
        oss << "{\"enabled\":" << (enabled() ? "true" : "false")
            << ",\"device\":\"" << esc(device.info.device_path) << "\""
            << ",\"device_open\":" << (device.info.open_ok ? "true" : "false")
            << ",\"backend\":\"" << esc(device.info.backend_name) << "\""
            << ",\"xrt_compiled\":" << (device.info.xrt_compiled ? "true" : "false")
            << ",\"intel_npu_compiled\":" << (device.info.intel_npu_compiled ? "true" : "false")
            << ",\"fw_version\":\"" << esc(device.info.fw_version) << "\""
            << ",\"fclk_locked\":" << (fabric.locked ? "true" : "false")
            << ",\"fclk_mhz\":" << fabric.active_mhz
            << ",\"circuit_open\":" << (device.breaker.is_open() ? "true" : "false")
            << ",\"unloads\":" << unload_count
            << ",\"reloads\":" << reload_count
            << ",\"models\":[";
        for (size_t i = 0; i < active_models.size(); ++i) {
            if (i) oss << ",";
            oss << "\"" << esc(active_models[i].id) << "\"";
        }
        oss << "],\"model_states\":{";
        {
            std::lock_guard<std::mutex> lk(ttl_mu);
            for (size_t i = 0; i < active_models.size(); ++i) {
                if (i) oss << ",";
                const auto& mid = active_models[i].id;
                auto t = ttl_for(mid);
                bool ld = is_model_loaded(mid);
                long idle_s = 0;
                auto it = last_used.find(mid);
                if (ld && it != last_used.end()) {
                    idle_s = std::chrono::duration_cast<std::chrono::seconds>(now - it->second).count();
                }
                oss << "\"" << esc(mid) << "\":{\"loaded\":" << (ld ? "true" : "false")
                    << ",\"ttl_sec\":" << t.ttl_sec
                    << ",\"lazy\":" << (t.lazy ? "true" : "false")
                    << ",\"idle_sec\":" << idle_s << "}";
            }
        }
        oss << "}}";
        return oss.str();
    }

    // Report a hardware/XRT fault from any NPU executor; trips the circuit breaker after
    // max_consecutive_faults and tears down NPU contexts so GPU serving remains unaffected.
    void record_npu_fault(const std::string& reason) {
        if (device.breaker.record_fault(reason)) {
            fprintf(stderr, "[helios-npu] CIRCUIT BREAKER TRIPPED (%s) — isolating NPU, GPU serving unaffected\n",
                    reason.c_str());
            device.close();
        }
    }

    // Execute Phase 1 OpenAI /v1/embeddings on HIGH-priority NPU queue when weights are loaded
    NpuHttpResponse execute_embeddings(const std::string& requested_model,
                                       const std::vector<std::string>& inputs,
                                       int dimensions) {
        if (device.breaker.is_open()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_circuit_open\",\"message\":\"NPU isolated after repeated hardware faults (GPU serving unaffected): " +
                    esc(device.breaker.last_error()) + "\"}}"};
        }
        std::string target = requested_model.empty() ? "qwen3-embedding-0.6b" : requested_model;
        if (!has_model(target) || target != "qwen3-embedding-0.6b") {
            return dispatch_endpoint("/v1/embeddings", target, NpuModelKind::EMBEDDING);
        }
        if (inputs.empty()) {
            return {400, "application/json", "{\"error\":{\"message\":\"Missing or empty 'input'\"}}"};
        }

        ScopedModelUse use_guard(this, target);
        std::vector<std::vector<float>> vecs;
        int total_toks = 0;
        bool ready = false;
        scheduler.run_sync(NpuPriority::HIGH, "embed", [&]() {
            if (!embed_model || !embed_model->loaded) load_model_by_id(target, true);
            if (!embed_model || !embed_model->loaded) return;
            ready = true;
            vecs = embed_model->embed_batch(inputs, dimensions, total_toks);
        });
        if (!ready) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"weights_not_loaded\",\"model\":\"qwen3-embedding-0.6b\",\"message\":\"qwen3-embedding-0.6b GGUF weights not found under --npu-dir or /models/Qwen/\"}}"};
        }

        std::ostringstream oss;
        oss << std::setprecision(7);
        oss << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < vecs.size(); ++i) {
            if (i) oss << ",";
            oss << "{\"object\":\"embedding\",\"index\":" << i << ",\"embedding\":[";
            for (size_t j = 0; j < vecs[i].size(); ++j) {
                if (j) oss << ",";
                oss << vecs[i][j];
            }
            oss << "]}";
        }
        oss << "],\"model\":\"qwen3-embedding-0.6b\",\"usage\":{\"prompt_tokens\":" << total_toks
            << ",\"total_tokens\":" << total_toks << "}}";
        return {200, "application/json", oss.str()};
    }

    // Execute Phase 1 Cohere/Jina /v1/rerank on HIGH-priority NPU queue when weights are loaded
    NpuHttpResponse execute_rerank(const std::string& requested_model,
                                   const std::string& query,
                                   const std::vector<std::string>& documents,
                                   const std::string& instruction,
                                   int top_n,
                                   bool return_documents) {
        if (device.breaker.is_open()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_circuit_open\",\"message\":\"NPU isolated after repeated hardware faults (GPU serving unaffected): " +
                    esc(device.breaker.last_error()) + "\"}}"};
        }
        std::string target = requested_model.empty() ? "qwen3-reranker-0.6b" : requested_model;
        if (!has_model(target) || target != "qwen3-reranker-0.6b") {
            return dispatch_endpoint("/v1/rerank", target, NpuModelKind::RERANKER);
        }
        if (query.empty() || documents.empty()) {
            return {400, "application/json", "{\"error\":{\"message\":\"Missing 'query' or 'documents'\"}}"};
        }

        ScopedModelUse use_guard(this, target);
        struct ScoredDoc { int index; float score; };
        std::vector<ScoredDoc> scored(documents.size());
        int total_toks = 0;
        bool ready = false;
        scheduler.run_sync(NpuPriority::HIGH, "rerank", [&]() {
            if (!rerank_model || !rerank_model->loaded) load_model_by_id(target, true);
            if (!rerank_model || !rerank_model->loaded) return;
            ready = true;
            auto scs = rerank_model->rerank_batch(query, documents, instruction, total_toks);
            for (size_t i = 0; i < documents.size(); ++i) scored[i] = {int(i), scs[i]};
        });
        if (!ready) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"weights_not_loaded\",\"model\":\"qwen3-reranker-0.6b\",\"message\":\"qwen3-reranker-0.6b GGUF weights not found under --npu-dir or /models/Qwen/\"}}"};
        }

        std::sort(scored.begin(), scored.end(), [](const ScoredDoc& a, const ScoredDoc& b) {
            return a.score > b.score;
        });
        int limit = (top_n > 0 && top_n < int(scored.size())) ? top_n : int(scored.size());

        std::ostringstream oss;
        oss << std::setprecision(7);
        oss << "{\"model\":\"qwen3-reranker-0.6b\",\"results\":[";
        for (int i = 0; i < limit; ++i) {
            if (i) oss << ",";
            oss << "{\"index\":" << scored[size_t(i)].index
                << ",\"relevance_score\":" << scored[size_t(i)].score;
            if (return_documents) {
                oss << ",\"document\":{\"text\":\"" << esc(documents[size_t(scored[size_t(i)].index)]) << "\"}";
            }
            oss << "}";
        }
        oss << "],\"usage\":{\"prompt_tokens\":" << total_toks << ",\"total_tokens\":" << total_toks << "}}";
        return {200, "application/json", oss.str()};
    }

    // Structured question representation for POST /v1/systemone (decider-0.8b)
    struct SystemOneQuestion {
        std::string id;
        std::string type;          // "choice" | "noul" | "score"
        std::string instructions;
        std::vector<std::string> names;   // choice names or score level labels
        std::vector<std::string> options; // rendered option descriptions
    };

    NpuHttpResponse execute_systemone(const std::string& requested_model,
                                      const std::string& state_text,
                                      const std::vector<SystemOneQuestion>& questions) {
        if (device.breaker.is_open()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_circuit_open\",\"message\":\"NPU isolated after repeated hardware faults: " +
                    esc(device.breaker.last_error()) + "\"}}"};
        }
        std::string target = requested_model.empty() ? "decider-0.8b" : requested_model;
        if (!has_model(target) || target != "decider-0.8b") {
            return dispatch_endpoint("/v1/systemone", target, NpuModelKind::DECIDER);
        }
        if (questions.empty()) {
            return {400, "application/json", "{\"error\":{\"message\":\"Missing 'questions'\"}}"};
        }

        // Expand questions into decider rows (isolated yes/no rows for score questions)
        std::vector<Qwen35NpuModel::DeciderRow> rows;
        struct RowMap { size_t q_idx; bool isolated_score; size_t row_start; size_t row_cnt; };
        std::vector<RowMap> rmap;
        for (size_t qi = 0; qi < questions.size(); ++qi) {
            const auto& q = questions[qi];
            if (q.type == "score" && q.options.size() >= 2) {
                rmap.push_back({qi, true, rows.size(), q.options.size()});
                for (const auto& lvl : q.options) {
                    rows.push_back({q.instructions + "\nProposed answer: " + lvl + "\nDoes the proposed answer fit?",
                                    {"no", "yes"}});
                }
            } else if (q.type == "noul" || q.type == "bool") {
                rmap.push_back({qi, false, rows.size(), 1});
                std::vector<std::string> opts = q.options.size() == 2 ? q.options : std::vector<std::string>{"no", "yes"};
                rows.push_back({q.instructions.empty() ? "Which answer fits the context?" : q.instructions, opts});
            } else {
                rmap.push_back({qi, false, rows.size(), 1});
                rows.push_back({q.instructions, q.options});
            }
        }

        ScopedModelUse use_guard(this, target);
        std::vector<std::vector<float>> probs;
        int n_toks = 0;
        bool ready = false;
        scheduler.run_sync(NpuPriority::HIGH, "decider", [&]() {
            if (!decider_model || !decider_model->loaded) load_model_by_id(target, true);
            if (!decider_model || !decider_model->loaded) return;
            ready = true;
            probs = decider_model->decide_rows(state_text, rows, n_toks);
        });
        if (!ready) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"weights_not_loaded\",\"model\":\"decider-0.8b\",\"message\":\"decider-0.8b GGUF weights not found under --npu-dir\"}}"};
        }

        std::ostringstream oss;
        oss << std::setprecision(6);
        oss << "{\"model\":\"decider-0.8b\",\"answers\":{";
        for (size_t i = 0; i < rmap.size(); ++i) {
            if (i) oss << ",";
            const auto& rm = rmap[i];
            const auto& q = questions[rm.q_idx];
            oss << "\"" << esc(q.id) << "\":{";
            if (q.type == "noul" || q.type == "bool") {
                float p_yes = (probs[rm.row_start].size() >= 2) ? probs[rm.row_start][1] : 0.0f;
                oss << "\"type\":\"noul\",\"noul\":" << p_yes << ",\"value\":" << (p_yes >= 0.5f ? "true" : "false");
            } else if (rm.isolated_score) {
                std::vector<float> py(rm.row_cnt);
                float tot = 0.0f;
                for (size_t j = 0; j < rm.row_cnt; ++j) {
                    py[j] = (probs[rm.row_start + j].size() >= 2) ? probs[rm.row_start + j][1] : 0.0f;
                    tot += py[j];
                }
                if (tot < 1e-9f) tot = 1e-9f;
                float expected = 0.0f;
                float max_py = 0.0f;
                for (size_t j = 0; j < rm.row_cnt; ++j) {
                    py[j] /= tot;
                    expected += float(j) * py[j];
                    if (py[j] > max_py) max_py = py[j];
                }
                float norm_score = (rm.row_cnt > 1) ? (expected / float(rm.row_cnt - 1)) : expected;
                oss << "\"type\":\"score\",\"score\":" << norm_score << ",\"confidence\":" << max_py
                    << ",\"expected_level\":" << expected << ",\"probabilities\":{";
                for (size_t j = 0; j < rm.row_cnt; ++j) {
                    if (j) oss << ",";
                    std::string nm = (j < q.names.size()) ? q.names[j] : std::to_string(j);
                    oss << "\"" << esc(nm) << "\":" << py[j];
                }
                oss << "}";
            } else {
                const auto& pr = probs[rm.row_start];
                size_t best = 0;
                for (size_t j = 1; j < pr.size(); ++j) if (pr[j] > pr[best]) best = j;
                std::string best_nm = (best < q.names.size()) ? q.names[best] : std::to_string(best);
                oss << "\"type\":\"choice\",\"choice\":\"" << esc(best_nm) << "\",\"confidence\":" << (pr.empty() ? 0.0f : pr[best])
                    << ",\"probabilities\":{";
                for (size_t j = 0; j < pr.size(); ++j) {
                    if (j) oss << ",";
                    std::string nm = (j < q.names.size()) ? q.names[j] : std::to_string(j);
                    oss << "\"" << esc(nm) << "\":" << pr[j];
                }
                oss << "}";
            }
            oss << "}";
        }
        oss << "},\"usage\":{\"prompt_tokens\":" << n_toks << ",\"completion_tokens\":0,\"total_tokens\":" << n_toks << "}}";
        return {200, "application/json", oss.str()};
    }

    // Execute Phase 2 OpenAI /v1/chat/completions for qwen3.5-2b on NORMAL-priority NPU queue
    // Optional on_token callback enables live token-by-token SSE streaming!
    NpuHttpResponse execute_npu_chat(const std::string& requested_model,
                                     const std::string& prompt_text,
                                     int max_tokens, float temperature,
                                     int top_k, float top_p, uint64_t seed,
                                     const std::function<void(const std::string&)>& on_token = nullptr) {
        if (device.breaker.is_open()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_circuit_open\",\"message\":\"NPU isolated after repeated hardware faults: " +
                    esc(device.breaker.last_error()) + "\"}}"};
        }
        std::string target = requested_model.empty() ? "qwen3.5-2b" : requested_model;
        if (!has_model(target) || target != "qwen3.5-2b") {
            return dispatch_endpoint("/v1/chat/completions", target, NpuModelKind::CHAT);
        }

        ScopedModelUse use_guard(this, target);
        Qwen35NpuModel::ChatOut co;
        bool ready = false;
        scheduler.run_sync(NpuPriority::NORMAL, "qwen35-chat", [&]() {
            if (!chat2b_model || !chat2b_model->loaded) load_model_by_id(target, true);
            if (!chat2b_model || !chat2b_model->loaded) return;
            ready = true;
            co = chat2b_model->generate_chat(prompt_text, max_tokens, temperature, top_k, top_p, seed, on_token);
        });
        if (!ready) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"weights_not_loaded\",\"model\":\"qwen3.5-2b\",\"message\":\"qwen3.5-2b GGUF weights not found under --npu-dir\"}}"};
        }
        double pp_tps = co.prompt_ms > 0 ? (co.prompt_tokens * 1000.0 / co.prompt_ms) : 0.0;
        double tg_tps = co.pred_ms   > 0 ? (co.completion_tokens * 1000.0 / co.pred_ms) : 0.0;

        std::ostringstream oss;
        oss << "{\"id\":\"chatcmpl-npu\",\"object\":\"chat.completion\",\"model\":\"qwen3.5-2b\","
            << "\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",\"content\":\"" << esc(co.content)
            << "\"},\"finish_reason\":\"" << co.finish_reason << "\"}],"
            << "\"usage\":{\"prompt_tokens\":" << co.prompt_tokens
            << ",\"completion_tokens\":" << co.completion_tokens
            << ",\"total_tokens\":" << (co.prompt_tokens + co.completion_tokens) << "},"
            << "\"timings\":{\"prompt_n\":" << co.prompt_tokens << ",\"prompt_ms\":" << co.prompt_ms
            << ",\"prompt_per_second\":" << pp_tps
            << ",\"predicted_n\":" << co.completion_tokens << ",\"predicted_ms\":" << co.pred_ms
            << ",\"predicted_per_second\":" << tg_tps << "}}";
        return {200, "application/json", oss.str()};
    }

    std::string preferred_asr_model() const {
        if (can_serve_model("cohere-transcribe-2-nano")) return "cohere-transcribe-2-nano";
        if (can_serve_model("qwen3-asr-1.7b")) return "qwen3-asr-1.7b";
        if (can_serve_model("qwen3-asr-0.6b")) return "qwen3-asr-0.6b";
        if (has_model("cohere-transcribe-2-nano")) return "cohere-transcribe-2-nano";
        if (has_model("qwen3-asr-1.7b")) return "qwen3-asr-1.7b";
        return "qwen3-asr-0.6b";
    }

    // Execute OpenAI /v1/audio/transcriptions for cohere-transcribe-2-nano / qwen3-asr-1.7b / qwen3-asr-0.6b
    // with optional native ECAPA-TDNN speaker diarization (diarize=true or response_format=diarized_json)
    NpuHttpResponse execute_transcriptions(const std::string& requested_model,
                                           const std::string& wav_bytes,
                                           const std::string& language,
                                           const std::string& prompt,
                                           const std::string& response_format,
                                           bool diarize = false,
                                           int num_speakers = 0,
                                           int min_speakers = 1,
                                           int max_speakers = 8,
                                           const std::string& transcript_mode = "") {
        if (device.breaker.is_open()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_circuit_open\",\"message\":\"NPU isolated after repeated hardware faults: " +
                    esc(device.breaker.last_error()) + "\"}}"};
        }
        if (response_format == "diarized_json") diarize = true;

        std::string target = requested_model.empty() ? preferred_asr_model() : to_lower_trim(requested_model);
        if (target == "default" || target == "asr" || target == "whisper-1" ||
            target == "gpt-4o-transcribe" || target == "gpt-4o-mini-transcribe") {
            target = preferred_asr_model();
        }
        if (target == "qwen3-asr") target = can_serve_model("qwen3-asr-1.7b") ? "qwen3-asr-1.7b" : "qwen3-asr-0.6b";
        if (target == "cohere-transcribe-2.0-nano" || target == "cohere-transcribe" || target == "cohere-asr") {
            target = "cohere-transcribe-2-nano";
        }
        if (target != "qwen3-asr-0.6b" && target != "qwen3-asr-1.7b" && target != "cohere-transcribe-2-nano") {
            return dispatch_endpoint("/v1/audio/transcriptions", target, NpuModelKind::ASR);
        }
        if (!has_model(target)) {
            return dispatch_endpoint("/v1/audio/transcriptions", target, NpuModelKind::ASR);
        }
        if (wav_bytes.empty()) {
            return {400, "application/json", "{\"error\":{\"message\":\"Missing 'file' audio payload\"}}"};
        }
        if (wav_bytes.size() > 26u * 1024u * 1024u) {
            return {400, "application/json", "{\"error\":{\"message\":\"Audio payload exceeds 25 MiB limit\"}}"};
        }

        ScopedModelUse use_guard(this, target);
        std::unique_ptr<ScopedModelUse> diar_guard;
        if (diarize && has_model("ecapa-tdnn-diarize")) {
            diar_guard = std::make_unique<ScopedModelUse>(this, "ecapa-tdnn-diarize");
        }

        Qwen3AsrNpuModel::TranscribeResult tr;
        struct DiarizedTurn {
            int         id = 0;
            std::string speaker;
            double      start = 0.0;
            double      end = 0.0;
            std::string text;
        };
        std::vector<DiarizedTurn> turns;
        std::vector<std::string> speakers;
        double diarize_ms = 0.0;
        bool used_neural_diarize = false;
        std::string err;
        bool ready = false;
        bool ok = false;

        scheduler.run_sync(NpuPriority::NORMAL, target.c_str(), [&]() {
            Qwen3AsrNpuModel* qwen_mdl = nullptr;
            CohereAsrV2NpuModel* cohere_mdl = nullptr;
            if (target == "cohere-transcribe-2-nano") {
                if (!cohere_asr_model || !cohere_asr_model->loaded) load_model_by_id("cohere-transcribe-2-nano", true);
                cohere_mdl = (cohere_asr_model && cohere_asr_model->loaded) ? cohere_asr_model.get() : nullptr;
            } else if (target == "qwen3-asr-1.7b") {
                if (!asr_17b_model || !asr_17b_model->loaded) load_model_by_id("qwen3-asr-1.7b", true);
                qwen_mdl = (asr_17b_model && asr_17b_model->loaded) ? asr_17b_model.get() : nullptr;
            } else {
                if (!asr_model || !asr_model->loaded) load_model_by_id("qwen3-asr-0.6b", true);
                qwen_mdl = (asr_model && asr_model->loaded) ? asr_model.get() : nullptr;
            }
            if (!qwen_mdl && !cohere_mdl) return;
            ready = true;

            const std::string cohere_mode = !transcript_mode.empty() ? transcript_mode : prompt;
            auto run_pcm = [&](const float* pcm_ptr, int pcm_len, Qwen3AsrNpuModel::TranscribeResult& out_r) -> bool {
                if (cohere_mdl) return cohere_mdl->transcribe_pcm16k(pcm_ptr, pcm_len, language, cohere_mode, out_r);
                return qwen_mdl->transcribe_pcm16k(pcm_ptr, pcm_len, language, prompt, out_r);
            };

            if (!diarize) {
                if (cohere_mdl) {
                    ok = cohere_mdl->transcribe_audio(reinterpret_cast<const uint8_t*>(wav_bytes.data()),
                                                      wav_bytes.size(), language, cohere_mode, tr, err);
                } else {
                    ok = qwen_mdl->transcribe_audio(reinterpret_cast<const uint8_t*>(wav_bytes.data()),
                                                    wav_bytes.size(), language, prompt, tr, err);
                }
                return;
            }

            // Native speaker diarization pipeline: decode once -> VAD + ECAPA-TDNN -> transcribe per speaker turn
            std::vector<float> pcm;
            double dur = 0.0;
            if (!Qwen3AsrNpuModel::decode_audio_to_pcm16k(
                    reinterpret_cast<const uint8_t*>(wav_bytes.data()), wav_bytes.size(), pcm, dur, err)) {
                return;
            }

            if (!diarize_model || !diarize_model->loaded) {
                load_model_by_id("ecapa-tdnn-diarize", true);
            }
            EcapaTdnnModel fallback_diar;
            if (!diarize_model || !diarize_model->loaded) {
                fallback_diar.init_tables();
            }
            const EcapaTdnnModel& dmod = (diarize_model && diarize_model->loaded) ? *diarize_model : fallback_diar;

            DiarizeOptions dopts;
            dopts.num_speakers = std::max(0, num_speakers);
            dopts.min_speakers = std::max(1, min_speakers);
            dopts.max_speakers = std::max(dopts.min_speakers, max_speakers);
            auto dres = dmod.diarize_pcm16k(pcm.data(), int(pcm.size()), dopts);
            diarize_ms = dres.diarize_ms;
            used_neural_diarize = dres.used_neural_embeddings;
            speakers = dres.speakers;

            tr = Qwen3AsrNpuModel::TranscribeResult{};
            tr.duration_sec = dur;
            int seg_id = 0;
            for (const auto& seg : dres.segments) {
                int len = seg.end_sample - seg.start_sample;
                if (len <= 0) continue;
                Qwen3AsrNpuModel::TranscribeResult sr;
                run_pcm(pcm.data() + seg.start_sample, len, sr);
                if (tr.language.empty() && !sr.language.empty()) tr.language = sr.language;
                tr.enc_ms += sr.enc_ms;
                tr.prefill_ms += sr.prefill_ms;
                tr.decode_ms += sr.decode_ms;
                tr.audio_tokens += sr.audio_tokens;
                tr.decoded_tokens += sr.decoded_tokens;
                if (sr.text.empty()) continue;

                // Merge consecutive transcribed turns if same speaker after dropping empty silence turns
                if (!turns.empty() && turns.back().speaker == seg.speaker && (seg.start_sec - turns.back().end) < 1.5) {
                    turns.back().end = seg.end_sec;
                    turns.back().text += " " + sr.text;
                } else {
                    turns.push_back({seg_id++, seg.speaker, seg.start_sec, seg.end_sec, sr.text});
                }
            }
            // Build full concatenated text & refresh active speakers list from non-empty turns
            std::vector<std::string> active_spk;
            for (const auto& t : turns) {
                if (!tr.text.empty()) tr.text += "\n";
                tr.text += t.speaker + ": " + t.text;
                if (std::find(active_spk.begin(), active_spk.end(), t.speaker) == active_spk.end()) {
                    active_spk.push_back(t.speaker);
                }
            }
            if (!active_spk.empty()) speakers = std::move(active_spk);
            ok = true;
        });

        if (!ready) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"weights_not_loaded\",\"model\":\"" + esc(target) +
                    "\",\"message\":\"" + esc(target) + " safetensors not found under --npu-dir\"}}"};
        }
        if (!ok) {
            return {400, "application/json", "{\"error\":{\"message\":\"" + esc(err) + "\"}}"};
        }

        if (response_format == "text") {
            return {200, "text/plain; charset=utf-8", tr.text + "\n"};
        }

        std::ostringstream oss;
        oss << std::fixed << std::setprecision(3);
        if (diarize) {
            oss << "{\"task\":\"transcribe\",\"model\":\"" << esc(target)
                << "\",\"language\":\"" << esc(tr.language)
                << "\",\"duration\":" << tr.duration_sec
                << ",\"diarized\":true,\"diarizer\":\"" << (used_neural_diarize ? "ecapa-tdnn-voxceleb" : "spectral-fallback") << "\""
                << ",\"speakers\":[";
            for (size_t i = 0; i < speakers.size(); ++i) {
                if (i) oss << ",";
                oss << "\"" << esc(speakers[i]) << "\"";
            }
            oss << "],\"segments\":[";
            for (size_t i = 0; i < turns.size(); ++i) {
                if (i) oss << ",";
                oss << "{\"id\":" << turns[i].id
                    << ",\"speaker\":\"" << esc(turns[i].speaker)
                    << "\",\"start\":" << turns[i].start
                    << ",\"end\":" << turns[i].end
                    << ",\"text\":\"" << esc(turns[i].text) << "\"}";
            }
            oss << "],\"text\":\"" << esc(tr.text) << "\""
                << ",\"timings\":{\"diarize_ms\":" << diarize_ms
                << ",\"enc_ms\":" << tr.enc_ms
                << ",\"prefill_ms\":" << tr.prefill_ms
                << ",\"decode_ms\":" << tr.decode_ms
                << ",\"audio_tokens\":" << tr.audio_tokens
                << ",\"decoded_tokens\":" << tr.decoded_tokens << "}}";
        } else if (response_format == "verbose_json") {
            oss << "{\"task\":\"transcribe\",\"model\":\"" << esc(target)
                << "\",\"language\":\"" << esc(tr.language)
                << "\",\"duration\":" << tr.duration_sec
                << ",\"text\":\"" << esc(tr.text) << "\""
                << ",\"timings\":{\"enc_ms\":" << tr.enc_ms
                << ",\"prefill_ms\":" << tr.prefill_ms
                << ",\"decode_ms\":" << tr.decode_ms
                << ",\"audio_tokens\":" << tr.audio_tokens
                << ",\"decoded_tokens\":" << tr.decoded_tokens << "}}";
        } else {
            oss << "{\"text\":\"" << esc(tr.text) << "\",\"model\":\"" << esc(target) << "\"}";
        }
        return {200, "application/json", oss.str()};
    }

    // Execute OpenAI POST /v1/audio/speech for local Qwen3-TTS (24 kHz WAV / PCM)
    NpuHttpResponse execute_speech(const std::string& requested_model,
                                   const std::string& input,
                                   const std::string& voice,
                                   const std::string& language,
                                   const std::string& instructions,
                                   const std::string& response_format,
                                   float speed,
                                   int max_frames,
                                   uint32_t seed) {
        if (device.breaker.is_open()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_circuit_open\",\"message\":\"NPU isolated after repeated hardware faults: " +
                    esc(device.breaker.last_error()) + "\"}}"};
        }
        std::string target = requested_model.empty() ? "qwen3-tts" : requested_model;
        if (!has_model("qwen3-tts")) {
            return dispatch_endpoint("/v1/audio/speech", target, NpuModelKind::TTS);
        }
        if (input.empty()) {
            return {400, "application/json", "{\"error\":{\"message\":\"Missing 'input' text\"}}"};
        }

        ScopedModelUse use_guard(this, "qwen3-tts");
        Qwen3TtsResult tr;
        std::string err;
        bool ready = false;
        bool ok = false;
        scheduler.run_sync(NpuPriority::NORMAL, "qwen3-tts", [&]() {
            if (!tts_model || !tts_model->loaded) load_model_by_id("qwen3-tts", true);
            if (!tts_model || !tts_model->loaded) return;
            ready = true;
            ok = tts_model->synthesize(input, voice, language, instructions, speed, max_frames, seed, tr, err);
        });

        if (!ready) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"weights_not_loaded\",\"model\":\"qwen3-tts\",\"message\":\"qwen3-tts safetensors not found under --npu-dir\"}}"};
        }
        if (!ok) {
            return {400, "application/json", "{\"error\":{\"message\":\"" + esc(err) + "\"}}"};
        }
        if (response_format == "pcm") {
            return {200, "audio/pcm", Qwen3TtsNpuModel::encode_raw_pcm16(tr.samples)};
        }
        return {200, "audio/wav", Qwen3TtsNpuModel::encode_wav_pcm16(tr.samples, tr.sample_rate)};
    }

    NpuHttpResponse execute_voices() {
        std::vector<std::string> vs;
        if (tts_model && tts_model->loaded) {
            vs = tts_model->list_voices();
        } else if (has_model("qwen3-tts")) {
            vs = {"default"};
        }
        std::ostringstream oss;
        oss << "{\"object\":\"list\",\"data\":[";
        for (size_t i = 0; i < vs.size(); ++i) {
            if (i) oss << ",";
            oss << "{\"id\":\"" << esc(vs[i]) << "\",\"object\":\"voice\",\"model\":\"qwen3-tts\"}";
        }
        oss << "]}";
        return {200, "application/json", oss.str()};
    }

    // Execute Phase 4 OpenAI /v1/images/generations for flux2-klein-4b with LOW_PREEMPTIBLE step preemption
    NpuHttpResponse execute_image_generation(const std::string& requested_model,
                                             const std::string& prompt,
                                             int width, int height,
                                             int num_steps, int n_images,
                                             uint64_t seed) {
        if (device.breaker.is_open()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_circuit_open\",\"message\":\"NPU isolated after repeated hardware faults: " +
                    esc(device.breaker.last_error()) + "\"}}"};
        }
        std::string target = requested_model.empty() ? "flux2-klein-4b" : requested_model;
        if (!has_model(target) || target != "flux2-klein-4b") {
            return dispatch_endpoint("/v1/images/generations", target, NpuModelKind::IMAGE_GEN);
        }
        if (prompt.empty()) {
            return {400, "application/json", "{\"error\":{\"message\":\"Missing 'prompt'\"}}"};
        }

        ScopedModelUse use_guard(this, target);
        bool ready = false;
        Flux2KleinNpuModel::GenState st;
        int cur_step = 0;
        int total_steps = 0;
        scheduler.submit_stepped(NpuPriority::LOW_PREEMPTIBLE, "flux2-klein-4b", [&]() -> bool {
            if (!ready) {
                if (!flux2_model || !flux2_model->loaded) load_model_by_id(target, true);
                if (!flux2_model || !flux2_model->loaded) return false;
                ready = true;
                flux2_model->prepare_gen_state(st, prompt, width, height, num_steps, n_images, seed);
                total_steps = flux2_model->total_preemptible_steps(st);
            }
            flux2_model->run_preemptible_step(st, cur_step);
            cur_step++;
            return cur_step < total_steps;
        }).get();
        if (!ready) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"weights_not_loaded\",\"model\":\"flux2-klein-4b\",\"message\":\"flux2-klein-4b safetensors not found under --npu-dir\"}}"};
        }

        auto now_s = std::chrono::duration_cast<std::chrono::seconds>(
            std::chrono::system_clock::now().time_since_epoch()).count();
        std::ostringstream oss;
        oss << std::setprecision(4);
        oss << "{\"created\":" << now_s
            << ",\"size\":\"" << st.width << "x" << st.height << "\""
            << ",\"output_format\":\"png\""
            << ",\"data\":[";
        for (size_t i = 0; i < st.png_b64.size(); ++i) {
            if (i) oss << ",";
            oss << "{\"b64_json\":\"" << st.png_b64[i] << "\"}";
        }
        oss << "],\"timings\":{\"text_ms\":" << st.text_ms
            << ",\"dit_ms\":" << st.dit_ms
            << ",\"vae_ms\":" << st.vae_ms
            << ",\"steps\":" << st.num_steps << "}}";
        return {200, "application/json", oss.str()};
    }

    // Phase 0 endpoint dispatchers: validate requested model is enabled & circuit breaker is healthy,
    // returning clean JSON errors until Phases 1-4 plug in the compiled XDNA2 model executors.
    NpuHttpResponse dispatch_endpoint(const std::string& endpoint,
                                      const std::string& requested_model,
                                      NpuModelKind expected_kind) {
        if (device.breaker.is_open()) {
            NpuHttpResponse r;
            r.status = 503;
            r.body = "{\"error\":{\"type\":\"npu_circuit_open\",\"message\":\"NPU isolated after repeated hardware faults (GPU serving unaffected): " +
                     esc(device.breaker.last_error()) + "\"}}";
            return r;
        }
        std::string target = requested_model;
        if (target.empty()) {
            for (const auto& m : active_models) {
                if (m.kind == expected_kind) { target = m.id; break; }
            }
        }
        const NpuModelSpec* spec = find_spec(target);
        if (!spec || !has_model(spec->id) || spec->kind != expected_kind) {
            NpuHttpResponse r;
            r.status = 404;
            r.body = "{\"error\":{\"type\":\"model_not_enabled\",\"message\":\"NPU model '" +
                     esc(target.empty() ? "(none)" : target) + "' is not enabled for " +
                     esc(endpoint) + ". Pass --npu-models or HELIOS_NPU_MODELS to enable it.\"}}";
            return r;
        }
        NpuHttpResponse r;
        r.status = 501;
        r.body = "{\"error\":{\"type\":\"weights_not_found\",\"model\":\"" + esc(spec->id) +
                 "\",\"kernel_family\":\"" + esc(spec->kernel_family) +
                 "\",\"phase\":" + std::to_string(spec->target_phase) +
                 ",\"message\":\"Model weights for '" + esc(spec->id) +
                 "' were not found under --npu-dir (" + esc(cfg.models_dir) +
                 "). Place GGUF/safetensors weights there to enable this NPU model.\"}}";
        return r;
    }
};

} // namespace halo::npu
