#pragma once
#include "server.hpp"

#include <algorithm>
#include <cctype>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include <fcntl.h>
#include <unistd.h>

namespace halo {

struct HttpHookSpec {
    std::string method; // e.g. "POST"
    std::string url;
    std::string body;

    bool active() const { return !method.empty() && !url.empty(); }
};

struct ModelProfile {
    std::string id;
    std::string display_name;
    std::string description;
    std::vector<std::string> aliases;

    // "helios" | "command" | "proxy" | "npu"
    std::string runner = "helios";
    // "heavy" | "standard" | "light" | "cpu_npu"
    std::string tier = "standard";
    std::string exclusive_group = "chat-llm";

    double estimated_ram_gb = 28.0;
    int    ttl_seconds = 0;         // 0 = stay loaded until evicted
    bool   pinned = false;
    bool   preload = false;
    bool   compact_before_load = false;
    int    startup_timeout_s = 300;
    int    stop_grace_s = 30;

    // Capabilities & advertised context
    int  context_length = 262144;
    bool cap_vision = false;
    bool cap_tools = true;
    bool cap_reasoning = true;
    bool cap_image_gen = false;
    bool cap_audio = false;
    bool cap_embed = false;

    // Native Helios runner fields
    std::string model_path;
    std::string ple_path;
    std::string mtp_path;
    std::string mmproj_path;
    std::string dflash_dir;
    std::string quant_profile = "q4-fast";
    std::string ple_mode = "nvme";
    int         ple_cache_mb = 512;
    std::string kv_quant = "q8_0";
    std::string reasoning_effort = "low";
    std::string cache_disk_dir;
    double      cache_disk_gb = 32.0;
    int         cache_ram_mb = 1024;
    std::string repack_cache_dir;
    std::vector<std::string> loras;
    std::vector<std::string> extra_args;

    // External command runner fields
    std::string command;
    std::string cwd;
    std::map<std::string, std::string> env;

    // Proxy / multi-node remote worker pool & shared health/lifecycle hooks
    std::string  proxy_url;
    std::vector<std::string> proxy_urls; // optional multi-node remote worker endpoints (load-balanced + failover)
    std::string  health_path = "/health";
    HttpHookSpec start_hook;
    HttpHookSpec evict_hook;

    // Optional per-model fallback chain (ordered model IDs to try if load/upstream fails)
    std::vector<std::string> fallback_models;

    // Request rewriting & sampling overrides (llama-swap parity: useModelName / stripParams / setParams)
    std::string use_model_name;
    std::vector<std::string> strip_params;
    std::map<std::string, JsonVal> override_params;

    std::vector<std::string> effective_proxy_urls() const {
        if (!proxy_urls.empty()) return proxy_urls;
        if (!proxy_url.empty()) return {proxy_url};
        return {};
    }
};

struct ModelRoute {
    std::string name;                  // virtual alias e.g. "default", "fast", "coding", "claude-sonnet-4-5", "gpt-4o"
    std::vector<std::string> targets;  // ordered candidate model IDs
    std::string strategy = "fallback"; // "fallback" | "round_robin"
};

struct HubConfig {
    int         version = 1;
    double      ram_headroom_gb = 6.0;
    int         default_ttl_seconds = 0;
    std::string compact_dir = "/run/halogen-compact";
    std::string models_scan_dir = "/models";
    std::vector<ModelProfile> models;
    std::vector<ModelRoute>   routes;

    const ModelProfile* find_by_id_or_alias(const std::string& name) const {
        for (const auto& m : models) {
            if (m.id == name) return &m;
        }
        for (const auto& m : models) {
            for (const auto& a : m.aliases) {
                if (a == name) return &m;
            }
        }
        return nullptr;
    }

    const ModelRoute* find_route(const std::string& name) const {
        for (const auto& r : routes) {
            if (r.name == name) return &r;
        }
        return nullptr;
    }

    // Resolve a requested model name, alias, or virtual route into an ordered list of candidate model IDs.
    std::vector<std::string> resolve_candidate_chain(const std::string& name, std::string* strategy_out = nullptr) const {
        std::vector<std::string> out;
        auto push_unique = [&](const std::string& id) {
            if (id.empty()) return;
            for (const auto& ex : out) if (ex == id) return;
            out.push_back(id);
        };
        auto expand_profile = [&](const ModelProfile* m) {
            if (!m) return;
            push_unique(m->id);
            for (const auto& fb : m->fallback_models) {
                if (const auto* fm = find_by_id_or_alias(fb)) push_unique(fm->id);
            }
        };

        if (const auto* r = find_route(name)) {
            if (strategy_out) *strategy_out = r->strategy.empty() ? "fallback" : r->strategy;
            for (const auto& t : r->targets) {
                expand_profile(find_by_id_or_alias(t));
            }
            return out;
        }
        if (const auto* m = find_by_id_or_alias(name)) {
            if (strategy_out) *strategy_out = "fallback";
            expand_profile(m);
            return out;
        }
        if (name == "default") {
            if (strategy_out) *strategy_out = "fallback";
            for (const auto& m : models) {
                if (m.runner != "npu") push_unique(m.id);
            }
        }
        return out;
    }

    bool validate(std::string& err_out) const {
        std::set<std::string> seen;
        for (const auto& m : models) {
            if (m.id.empty()) {
                err_out = "Model profile has empty id";
                return false;
            }
            for (char c : m.id) {
                if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.')) {
                    err_out = "Invalid character in model id: " + m.id;
                    return false;
                }
            }
            if (!seen.insert(m.id).second) {
                err_out = "Duplicate model id or alias: " + m.id;
                return false;
            }
            for (const auto& a : m.aliases) {
                if (!a.empty() && !seen.insert(a).second) {
                    err_out = "Duplicate alias '" + a + "' on model '" + m.id + "'";
                    return false;
                }
            }
            if (m.runner != "helios" && m.runner != "command" && m.runner != "proxy" && m.runner != "npu") {
                err_out = "Invalid runner '" + m.runner + "' on model '" + m.id + "'";
                return false;
            }
            if (m.tier != "heavy" && m.tier != "standard" && m.tier != "light" && m.tier != "cpu_npu") {
                err_out = "Invalid tier '" + m.tier + "' on model '" + m.id + "'";
                return false;
            }
            if (m.runner == "helios" && m.model_path.empty()) {
                err_out = "Helios model '" + m.id + "' requires model_path";
                return false;
            }
            if (m.runner == "command" && m.command.empty()) {
                err_out = "Command model '" + m.id + "' requires command";
                return false;
            }
            if (m.runner == "proxy" && m.proxy_url.empty() && m.proxy_urls.empty()) {
                err_out = "Proxy model '" + m.id + "' requires proxy_url or proxy_urls";
                return false;
            }
            if (m.context_length < 2048) {
                err_out = "Model '" + m.id + "' context_length must be >= 2048";
                return false;
            }
        }
        return true;
    }
};

inline JsonVal hook_to_json(const HttpHookSpec& h) {
    JsonVal v; v.type = JsonVal::J_OBJ;
    if (h.active()) {
        JsonVal m; m.type = JsonVal::J_STR; m.str = h.method; v.obj["method"] = m;
        JsonVal u; u.type = JsonVal::J_STR; u.str = h.url;    v.obj["url"] = u;
        if (!h.body.empty()) { JsonVal b; b.type = JsonVal::J_STR; b.str = h.body; v.obj["body"] = b; }
    }
    return v;
}

inline HttpHookSpec hook_from_json(const JsonVal& v) {
    HttpHookSpec h;
    if (v.type == JsonVal::J_OBJ) {
        if (v.has("method") && v.at("method").type == JsonVal::J_STR) h.method = v.at("method").str;
        if (v.has("url")    && v.at("url").type == JsonVal::J_STR)    h.url    = v.at("url").str;
        if (v.has("body")   && v.at("body").type == JsonVal::J_STR)   h.body   = v.at("body").str;
    }
    return h;
}

inline JsonVal model_profile_to_json(const ModelProfile& m) {
    auto jstr = [](const std::string& s) { JsonVal v; v.type = JsonVal::J_STR; v.str = s; return v; };
    auto jnum = [](double d) { JsonVal v; v.type = JsonVal::J_NUM; v.num = d; return v; };
    auto jbool = [](bool b) { JsonVal v; v.type = JsonVal::J_BOOL; v.b = b; return v; };
    auto jarr = [&](const std::vector<std::string>& xs) {
        JsonVal v; v.type = JsonVal::J_ARR;
        for (const auto& s : xs) v.arr.push_back(jstr(s));
        return v;
    };

    JsonVal o; o.type = JsonVal::J_OBJ;
    o.obj["id"] = jstr(m.id);
    o.obj["display_name"] = jstr(m.display_name.empty() ? m.id : m.display_name);
    o.obj["description"] = jstr(m.description);
    o.obj["aliases"] = jarr(m.aliases);
    o.obj["runner"] = jstr(m.runner);
    o.obj["tier"] = jstr(m.tier);
    o.obj["exclusive_group"] = jstr(m.exclusive_group);
    o.obj["estimated_ram_gb"] = jnum(m.estimated_ram_gb);
    o.obj["ttl_seconds"] = jnum(m.ttl_seconds);
    o.obj["pinned"] = jbool(m.pinned);
    o.obj["preload"] = jbool(m.preload);
    o.obj["compact_before_load"] = jbool(m.compact_before_load);
    o.obj["startup_timeout_s"] = jnum(m.startup_timeout_s);
    o.obj["stop_grace_s"] = jnum(m.stop_grace_s);
    o.obj["context_length"] = jnum(m.context_length);

    JsonVal caps; caps.type = JsonVal::J_OBJ;
    caps.obj["vision"] = jbool(m.cap_vision);
    caps.obj["tools"] = jbool(m.cap_tools);
    caps.obj["reasoning"] = jbool(m.cap_reasoning);
    caps.obj["image_gen"] = jbool(m.cap_image_gen);
    caps.obj["audio"] = jbool(m.cap_audio);
    caps.obj["embed"] = jbool(m.cap_embed);
    o.obj["capabilities"] = caps;

    if (!m.model_path.empty()) o.obj["model_path"] = jstr(m.model_path);
    if (!m.ple_path.empty()) o.obj["ple_path"] = jstr(m.ple_path);
    if (!m.mtp_path.empty()) o.obj["mtp_path"] = jstr(m.mtp_path);
    if (!m.mmproj_path.empty()) o.obj["mmproj_path"] = jstr(m.mmproj_path);
    if (!m.dflash_dir.empty()) o.obj["dflash_dir"] = jstr(m.dflash_dir);
    if (m.runner == "helios") {
        o.obj["quant_profile"] = jstr(m.quant_profile);
        o.obj["ple_mode"] = jstr(m.ple_mode);
        o.obj["ple_cache_mb"] = jnum(m.ple_cache_mb);
        o.obj["kv_quant"] = jstr(m.kv_quant);
        o.obj["reasoning_effort"] = jstr(m.reasoning_effort);
        if (!m.cache_disk_dir.empty()) o.obj["cache_disk_dir"] = jstr(m.cache_disk_dir);
        o.obj["cache_disk_gb"] = jnum(m.cache_disk_gb);
        o.obj["cache_ram_mb"] = jnum(m.cache_ram_mb);
        if (!m.repack_cache_dir.empty()) o.obj["repack_cache_dir"] = jstr(m.repack_cache_dir);
        if (!m.loras.empty()) o.obj["loras"] = jarr(m.loras);
        if (!m.extra_args.empty()) o.obj["extra_args"] = jarr(m.extra_args);
    }
    if (!m.command.empty()) o.obj["command"] = jstr(m.command);
    if (!m.cwd.empty()) o.obj["cwd"] = jstr(m.cwd);
    if (!m.env.empty()) {
        JsonVal ev; ev.type = JsonVal::J_OBJ;
        for (const auto& kv : m.env) ev.obj[kv.first] = jstr(kv.second);
        o.obj["env"] = ev;
    }
    if (!m.proxy_url.empty()) o.obj["proxy_url"] = jstr(m.proxy_url);
    if (!m.proxy_urls.empty()) o.obj["proxy_urls"] = jarr(m.proxy_urls);
    if (!m.fallback_models.empty()) o.obj["fallback_models"] = jarr(m.fallback_models);
    o.obj["health_path"] = jstr(m.health_path);
    if (m.start_hook.active()) o.obj["start_hook"] = hook_to_json(m.start_hook);
    if (m.evict_hook.active()) o.obj["evict_hook"] = hook_to_json(m.evict_hook);
    if (!m.use_model_name.empty()) o.obj["use_model_name"] = jstr(m.use_model_name);
    if (!m.strip_params.empty()) o.obj["strip_params"] = jarr(m.strip_params);
    if (!m.override_params.empty()) {
        JsonVal ov; ov.type = JsonVal::J_OBJ;
        for (const auto& kv : m.override_params) ov.obj[kv.first] = kv.second;
        o.obj["override_params"] = ov;
    }
    return o;
}

inline ModelProfile model_profile_from_json(const JsonVal& o) {
    ModelProfile m;
    if (o.type != JsonVal::J_OBJ) return m;
    auto gs = [&](const char* k, const std::string& def = "") -> std::string {
        return (o.has(k) && o.at(k).type == JsonVal::J_STR) ? o.at(k).str : def;
    };
    auto gn = [&](const char* k, double def = 0.0) -> double {
        return (o.has(k) && o.at(k).type == JsonVal::J_NUM) ? o.at(k).num : def;
    };
    auto gb = [&](const char* k, bool def = false) -> bool {
        return (o.has(k) && o.at(k).type == JsonVal::J_BOOL) ? o.at(k).b : def;
    };
    auto ga = [&](const char* k) -> std::vector<std::string> {
        std::vector<std::string> out;
        if (o.has(k) && o.at(k).type == JsonVal::J_ARR) {
            for (const auto& el : o.at(k).arr) if (el.type == JsonVal::J_STR) out.push_back(el.str);
        }
        return out;
    };

    m.id = gs("id");
    m.display_name = gs("display_name", m.id);
    m.description = gs("description");
    m.aliases = ga("aliases");
    m.runner = gs("runner", "helios");
    m.tier = gs("tier", "standard");
    m.exclusive_group = gs("exclusive_group", m.tier == "cpu_npu" ? "" : "chat-llm");
    m.estimated_ram_gb = gn("estimated_ram_gb", 28.0);
    m.ttl_seconds = int(gn("ttl_seconds", 0));
    m.pinned = gb("pinned", false);
    m.preload = gb("preload", false);
    m.compact_before_load = gb("compact_before_load", m.tier == "heavy");
    m.startup_timeout_s = std::max(10, int(gn("startup_timeout_s", 300)));
    m.stop_grace_s = std::max(1, int(gn("stop_grace_s", 30)));
    m.context_length = std::max(2048, int(gn("context_length", 262144)));

    if (o.has("capabilities") && o.at("capabilities").type == JsonVal::J_OBJ) {
        const auto& c = o.at("capabilities");
        if (c.has("vision")    && c.at("vision").type == JsonVal::J_BOOL)    m.cap_vision = c.at("vision").b;
        if (c.has("tools")     && c.at("tools").type == JsonVal::J_BOOL)     m.cap_tools = c.at("tools").b;
        if (c.has("reasoning") && c.at("reasoning").type == JsonVal::J_BOOL) m.cap_reasoning = c.at("reasoning").b;
        if (c.has("image_gen") && c.at("image_gen").type == JsonVal::J_BOOL) m.cap_image_gen = c.at("image_gen").b;
        if (c.has("audio")     && c.at("audio").type == JsonVal::J_BOOL)     m.cap_audio = c.at("audio").b;
        if (c.has("embed")     && c.at("embed").type == JsonVal::J_BOOL)     m.cap_embed = c.at("embed").b;
    }

    m.model_path = gs("model_path");
    m.ple_path = gs("ple_path");
    m.mtp_path = gs("mtp_path");
    m.mmproj_path = gs("mmproj_path");
    m.dflash_dir = gs("dflash_dir");
    if (!m.mmproj_path.empty()) m.cap_vision = true;
    m.quant_profile = gs("quant_profile", "q4-fast");
    m.ple_mode = gs("ple_mode", "nvme");
    m.ple_cache_mb = std::max(0, int(gn("ple_cache_mb", 512)));
    m.kv_quant = gs("kv_quant", "q8_0");
    m.reasoning_effort = gs("reasoning_effort", "low");
    m.cache_disk_dir = gs("cache_disk_dir");
    m.cache_disk_gb = gn("cache_disk_gb", 32.0);
    m.cache_ram_mb = std::max(0, int(gn("cache_ram_mb", 1024)));
    m.repack_cache_dir = gs("repack_cache_dir");
    m.loras = ga("loras");
    m.extra_args = ga("extra_args");

    m.command = gs("command");
    m.cwd = gs("cwd");
    if (o.has("env") && o.at("env").type == JsonVal::J_OBJ) {
        for (const auto& kv : o.at("env").obj) {
            if (kv.second.type == JsonVal::J_STR) m.env[kv.first] = kv.second.str;
        }
    }
    m.proxy_url = gs("proxy_url");
    m.proxy_urls = ga("proxy_urls");
    m.fallback_models = ga("fallback_models");
    m.health_path = gs("health_path", "/health");
    if (o.has("start_hook")) m.start_hook = hook_from_json(o.at("start_hook"));
    if (o.has("evict_hook")) m.evict_hook = hook_from_json(o.at("evict_hook"));
    m.use_model_name = gs("use_model_name");
    m.strip_params = ga("strip_params");
    if (o.has("override_params") && o.at("override_params").type == JsonVal::J_OBJ) {
        m.override_params = o.at("override_params").obj;
    }
    return m;
}

inline JsonVal hub_config_to_json(const HubConfig& cfg) {
    auto jstr = [](const std::string& s) { JsonVal v; v.type = JsonVal::J_STR; v.str = s; return v; };
    auto jnum = [](double d) { JsonVal v; v.type = JsonVal::J_NUM; v.num = d; return v; };

    JsonVal o; o.type = JsonVal::J_OBJ;
    o.obj["version"] = jnum(cfg.version);
    o.obj["ram_headroom_gb"] = jnum(cfg.ram_headroom_gb);
    o.obj["default_ttl_seconds"] = jnum(cfg.default_ttl_seconds);
    o.obj["compact_dir"] = jstr(cfg.compact_dir);
    o.obj["models_scan_dir"] = jstr(cfg.models_scan_dir);
    JsonVal arr; arr.type = JsonVal::J_ARR;
    for (const auto& m : cfg.models) arr.arr.push_back(model_profile_to_json(m));
    o.obj["models"] = arr;
    if (!cfg.routes.empty()) {
        JsonVal rarr; rarr.type = JsonVal::J_ARR;
        for (const auto& r : cfg.routes) {
            JsonVal ro; ro.type = JsonVal::J_OBJ;
            ro.obj["name"] = jstr(r.name);
            ro.obj["strategy"] = jstr(r.strategy.empty() ? "fallback" : r.strategy);
            JsonVal tarr; tarr.type = JsonVal::J_ARR;
            for (const auto& t : r.targets) tarr.arr.push_back(jstr(t));
            ro.obj["targets"] = std::move(tarr);
            rarr.arr.push_back(std::move(ro));
        }
        o.obj["routes"] = std::move(rarr);
    }
    return o;
}

inline bool hub_config_from_json_str(const std::string& raw, HubConfig& out, std::string& err) {
    JsonParser p{raw};
    JsonVal root = p.parse();
    if (root.type != JsonVal::J_OBJ) {
        err = "Config root must be a JSON object";
        return false;
    }
    HubConfig cfg;
    if (root.has("version") && root.at("version").type == JsonVal::J_NUM) cfg.version = int(root.at("version").num);
    if (root.has("ram_headroom_gb") && root.at("ram_headroom_gb").type == JsonVal::J_NUM) cfg.ram_headroom_gb = root.at("ram_headroom_gb").num;
    if (root.has("default_ttl_seconds") && root.at("default_ttl_seconds").type == JsonVal::J_NUM) cfg.default_ttl_seconds = int(root.at("default_ttl_seconds").num);
    if (root.has("compact_dir") && root.at("compact_dir").type == JsonVal::J_STR) cfg.compact_dir = root.at("compact_dir").str;
    if (root.has("models_scan_dir") && root.at("models_scan_dir").type == JsonVal::J_STR) cfg.models_scan_dir = root.at("models_scan_dir").str;
    if (root.has("models") && root.at("models").type == JsonVal::J_ARR) {
        for (const auto& item : root.at("models").arr) {
            cfg.models.push_back(model_profile_from_json(item));
        }
    }
    if (root.has("routes") && root.at("routes").type == JsonVal::J_ARR) {
        for (const auto& item : root.at("routes").arr) {
            if (item.type != JsonVal::J_OBJ) continue;
            ModelRoute r;
            if (item.has("name") && item.at("name").type == JsonVal::J_STR) r.name = item.at("name").str;
            if (item.has("strategy") && item.at("strategy").type == JsonVal::J_STR && !item.at("strategy").str.empty()) {
                r.strategy = item.at("strategy").str;
            }
            if (item.has("targets") && item.at("targets").type == JsonVal::J_ARR) {
                for (const auto& t : item.at("targets").arr) {
                    if (t.type == JsonVal::J_STR && !t.str.empty()) r.targets.push_back(t.str);
                }
            }
            if (!r.name.empty() && !r.targets.empty()) cfg.routes.push_back(std::move(r));
        }
    }
    if (!cfg.validate(err)) return false;
    out = std::move(cfg);
    return true;
}

inline bool load_hub_config_file(const std::string& path, HubConfig& out, std::string& err) {
    std::ifstream f(path);
    if (!f.is_open()) {
        err = "Cannot open config file: " + path;
        return false;
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return hub_config_from_json_str(ss.str(), out, err);
}

inline bool save_hub_config_file_atomic(const std::string& path, const HubConfig& cfg, std::string& err) {
    if (!cfg.validate(err)) return false;
    namespace fs = std::filesystem;
    fs::path p(path);
    if (p.has_parent_path()) {
        std::error_code ec;
        fs::create_directories(p.parent_path(), ec);
    }
    std::string body = json_stringify(hub_config_to_json(cfg)) + "\n";
    std::string tmp = path + ".tmp." + std::to_string(::getpid());
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        err = "Cannot create temp config file: " + tmp;
        return false;
    }
    size_t off = 0;
    while (off < body.size()) {
        ssize_t w = ::write(fd, body.data() + off, body.size() - off);
        if (w <= 0) { ::close(fd); ::unlink(tmp.c_str()); err = "Write failed"; return false; }
        off += size_t(w);
    }
    ::fsync(fd);
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        err = "Atomic rename failed for: " + path;
        return false;
    }
    return true;
}

// ============================================================================
// Auto-Scanner for /models Directory (GGUF, Engram/PLE, MTP, mmproj, DFlash2, LoRA)
// ============================================================================
struct DiscoveredModelBundle {
    std::string suggested_id;
    std::string arch_hint; // "qwen4exp" | "muse-glimmer" | "nemochonk" | "gguf" | "dflash" | "lora"
    std::string model_path;
    std::string ple_path;
    std::string mtp_path;
    std::string mmproj_path;
    std::string dflash_dir;
    std::string dflash_gguf_path;
    double      total_size_gb = 0.0;
    bool        is_qwen38 = false;
};

inline std::string detect_gguf_arch_hint(const std::string& path_or_name) {
    std::string low = path_or_name;
    for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (low.find("qwen4") != std::string::npos || low.find("qwen3.8") != std::string::npos || low.find("qwen38") != std::string::npos) {
        return "qwen4exp";
    }
    if (low.find("glimmer") != std::string::npos || low.find("muse-glimmer") != std::string::npos || low.find("muse_glimmer") != std::string::npos) {
        return "muse-glimmer";
    }
    if (low.find("nemochonk") != std::string::npos || low.find("mistral-5") != std::string::npos || low.find("mistral5") != std::string::npos) {
        return "nemochonk";
    }
    if (low.find("dory2") != std::string::npos || low.find("dory-2") != std::string::npos || low.find("dory_2") != std::string::npos) {
        return "dory2";
    }
    return "gguf";
}

inline std::string build_llama_server_command(const std::string& model_path,
                                              const std::string& arch_hint,
                                              const std::string& mmproj_path,
                                              const std::string& dflash_gguf_path,
                                              const std::string& mtp_path,
                                              int context_length) {
    std::string cmd = "/usr/local/bin/llama-server -m \"" + model_path +
                      "\" --host 127.0.0.1 --port ${PORT} -ngl 999 -fa on -c " +
                      std::to_string(context_length > 0 ? context_length : 65536) + " --jinja";
    if (!mmproj_path.empty()) {
        cmd += " --mmproj \"" + mmproj_path + "\"";
    }
    if (arch_hint == "muse-glimmer" && !dflash_gguf_path.empty()) {
        cmd += " --spec-draft-model \"" + dflash_gguf_path + "\" --spec-draft-n-max 8";
    } else if (arch_hint == "nemochonk" && !mtp_path.empty()) {
        cmd += " --spec-type draft-mtp --spec-draft-model \"" + mtp_path + "\"";
    } else if (!dflash_gguf_path.empty()) {
        cmd += " --spec-draft-model \"" + dflash_gguf_path + "\"";
    } else if (!mtp_path.empty()) {
        cmd += " --spec-type draft-mtp --spec-draft-model \"" + mtp_path + "\"";
    }
    return cmd;
}

inline std::vector<DiscoveredModelBundle> scan_models_directory(const std::string& root_dir) {
    namespace fs = std::filesystem;
    std::vector<DiscoveredModelBundle> out;
    std::error_code ec;
    if (root_dir.empty() || !fs::exists(root_dir, ec) || !fs::is_directory(root_dir, ec)) return out;

    std::vector<fs::path> ggufs;
    std::vector<fs::path> dflash_dirs;
    std::vector<fs::path> dflash_ggufs;
    std::vector<fs::path> engram_files;
    std::vector<fs::path> mtp_files;
    std::vector<fs::path> mmproj_files;

    auto walk_opts = fs::directory_options::skip_permission_denied;
    for (auto it = fs::recursive_directory_iterator(root_dir, walk_opts, ec);
         it != fs::recursive_directory_iterator(); it.increment(ec)) {
        if (ec) { ec.clear(); continue; }
        if (it.depth() > 4) { it.disable_recursion_pending(); continue; }
        const fs::path& p = it->path();
        std::string fname = p.filename().string();
        std::string low = fname;
        for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));

        if (it->is_directory(ec)) {
            if (low.find("dflash") != std::string::npos && fs::exists(p / "config.json", ec)) {
                dflash_dirs.push_back(p);
            }
            continue;
        }
        if (!it->is_regular_file(ec)) continue;
        if (low.find("engram") != std::string::npos && (low.ends_with(".gguf") || low.ends_with(".gguf_file"))) {
            engram_files.push_back(p);
        } else if (low.find("mtp") != std::string::npos && low.ends_with(".gguf")) {
            mtp_files.push_back(p);
        } else if (low.find("dflash") != std::string::npos && low.ends_with(".gguf")) {
            dflash_ggufs.push_back(p);
        } else if (low.find("mmproj") != std::string::npos && low.ends_with(".gguf")) {
            mmproj_files.push_back(p);
        } else if (low.ends_with(".gguf")) {
            // Skip trailing split shards (-00002-of-..., -00003-of-..., etc.)
            bool trailing_shard = false;
            size_t of_pos = low.rfind("-of-");
            if (of_pos != std::string::npos && of_pos >= 6) {
                std::string idx_str = low.substr(of_pos - 5, 5);
                if (idx_str != "00001" && std::all_of(idx_str.begin(), idx_str.end(), ::isdigit)) {
                    trailing_shard = true;
                }
            }
            if (!trailing_shard) ggufs.push_back(p);
        }
    }

    auto slugify = [](const std::string& s) {
        std::string r;
        for (char c : s) {
            if (std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.') {
                r.push_back(char(std::tolower(static_cast<unsigned char>(c))));
            } else if (!r.empty() && r.back() != '-') {
                r.push_back('-');
            }
        }
        while (!r.empty() && r.back() == '-') r.pop_back();
        return r;
    };

    for (const auto& g : ggufs) {
        DiscoveredModelBundle b;
        b.model_path = g.string();
        std::string path_s = g.string();
        std::string low = path_s;
        for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));

        fs::path family_dir = g.parent_path();
        if (family_dir.filename().string().find("UD-") == 0 || family_dir.filename().string().find("Q") == 0) {
            family_dir = family_dir.parent_path();
        }
        std::string fam_prefix = family_dir.string();

        // Sum size of shard group
        uint64_t sz = fs::file_size(g, ec);
        size_t of_pos = g.filename().string().rfind("-00001-of-");
        if (of_pos != std::string::npos) {
            std::string prefix = g.filename().string().substr(0, of_pos);
            for (const auto& e : fs::directory_iterator(g.parent_path(), ec)) {
                std::string fn = e.path().filename().string();
                if (fn != g.filename().string() && fn.rfind(prefix, 0) == 0 && fn.ends_with(".gguf")) {
                    sz += fs::file_size(e.path(), ec);
                }
            }
        }
        b.total_size_gb = double(sz) / 1e9;

        for (const auto& e : engram_files) {
            if (e.string().rfind(fam_prefix, 0) == 0) { b.ple_path = e.string(); break; }
        }
        for (const auto& m : mtp_files) {
            if (m.string().rfind(fam_prefix, 0) == 0) { b.mtp_path = m.string(); break; }
        }
        for (const auto& mm : mmproj_files) {
            if (mm.string().rfind(fam_prefix, 0) == 0) { b.mmproj_path = mm.string(); break; }
        }
        for (const auto& dfg : dflash_ggufs) {
            if (dfg.string().rfind(fam_prefix, 0) == 0) { b.dflash_gguf_path = dfg.string(); break; }
        }

        std::string rel_name = family_dir.filename().string() + "/" + g.filename().string();
        std::string low_rel = rel_name;
        for (char& c : low_rel) c = char(std::tolower(static_cast<unsigned char>(c)));
        bool is_q4 = (low_rel.find("qwen4") != std::string::npos);
        bool is_q38 = (low_rel.find("qwen3.8") != std::string::npos || low_rel.find("qwen38") != std::string::npos);
        b.is_qwen38 = is_q38;
        b.arch_hint = detect_gguf_arch_hint(low_rel);
        if (is_q4 || is_q38 || !b.ple_path.empty()) {
            b.arch_hint = "qwen4exp";
            if (is_q4) {
                for (const auto& df : dflash_dirs) {
                    std::string dl = df.string();
                    for (char& c : dl) c = char(std::tolower(static_cast<unsigned char>(c)));
                    if (dl.find("qwen4") != std::string::npos) { b.dflash_dir = df.string(); break; }
                }
            }
        }
        std::string base = family_dir.filename().string();
        if (base.empty() || base == "models") base = g.stem().string();
        b.suggested_id = slugify(base);
        out.push_back(std::move(b));
    }
    return out;
}

// ============================================================================
// Pragmatic Importer for llama-swap/config.yaml -> HubConfig
// ============================================================================
inline HubConfig import_llama_swap_yaml(const std::string& yaml_text) {
    HubConfig cfg;
    std::istringstream iss(yaml_text);
    std::string line;
    bool in_models = false;
    ModelProfile cur;
    bool has_cur = false;
    bool in_aliases = false;
    bool in_cmd_block = false;
    int  cmd_indent = 0;

    auto trim = [](std::string s) {
        size_t a = 0;
        while (a < s.size() && std::isspace(static_cast<unsigned char>(s[a]))) a++;
        size_t b = s.size();
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;
        return s.substr(a, b - a);
    };
    auto unquote = [&](std::string s) {
        s = trim(s);
        if (s.size() >= 2 && ((s.front() == '"' && s.back() == '"') || (s.front() == '\'' && s.back() == '\''))) {
            return s.substr(1, s.size() - 2);
        }
        return s;
    };
    auto flush_cur = [&]() {
        if (!has_cur || cur.id.empty()) return;
        cur.display_name = cur.id;
        // Classify runner & tier smartly
        if (!cur.proxy_url.empty()) {
            cur.runner = "proxy";
            if (cur.id.find("halogen") != std::string::npos || cur.id.find("qwen38") != std::string::npos) {
                cur.tier = "heavy"; cur.estimated_ram_gb = 84.0; cur.compact_before_load = true;
            } else if (cur.id.find("comfy") != std::string::npos) {
                cur.tier = "standard"; cur.exclusive_group = "image-gen"; cur.estimated_ram_gb = 38.0;
                cur.cap_image_gen = true; cur.cap_tools = false; cur.cap_reasoning = false;
            }
        } else if (!cur.command.empty()) {
            cur.runner = "command";
            std::string lc = cur.command;
            for (char& c : lc) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (lc.find("sd-server") != std::string::npos) {
                cur.tier = "light"; cur.exclusive_group = "image-gen"; cur.estimated_ram_gb = 12.0;
                cur.cap_image_gen = true; cur.cap_tools = false; cur.cap_reasoning = false;
            } else if (lc.find("fermion") != std::string::npos || lc.find("whisper") != std::string::npos) {
                cur.tier = "cpu_npu"; cur.exclusive_group = ""; cur.estimated_ram_gb = 1.5;
                cur.cap_audio = true; cur.cap_tools = false; cur.cap_reasoning = false;
            } else if (lc.find("embed") != std::string::npos) {
                cur.tier = "light"; cur.exclusive_group = ""; cur.estimated_ram_gb = 2.0;
                cur.cap_embed = true; cur.cap_tools = false; cur.cap_reasoning = false;
            } else if (cur.id.find("e4b") != std::string::npos || cur.id.find("9b") != std::string::npos) {
                cur.tier = "light"; cur.exclusive_group = ""; cur.estimated_ram_gb = 10.0;
            } else {
                cur.tier = "standard"; cur.exclusive_group = "chat-llm"; cur.estimated_ram_gb = 24.0;
            }
        }
        if (cur.runner == "proxy" || !cur.command.empty()) {
            cfg.models.push_back(cur);
        }
        cur = ModelProfile{};
        has_cur = false;
    };

    while (std::getline(iss, line)) {
        // Strip full-line comments
        std::string t = trim(line);
        if (t.empty() || t[0] == '#') continue;
        int indent = 0;
        while (indent < int(line.size()) && line[indent] == ' ') indent++;

        if (indent == 0) {
            in_aliases = false;
            in_cmd_block = false;
            if (t == "models:") { in_models = true; continue; }
            if (in_models) { flush_cur(); in_models = false; }
            continue;
        }
        if (!in_models) continue;

        if (in_cmd_block) {
            if (indent > cmd_indent) {
                if (!cur.command.empty()) cur.command += " ";
                cur.command += t;
                continue;
            }
            in_cmd_block = false;
        }

        if (indent == 2 && t.back() == ':') {
            flush_cur();
            cur = ModelProfile{};
            cur.id = t.substr(0, t.size() - 1);
            has_cur = true;
            in_aliases = false;
            continue;
        }
        if (!has_cur) continue;

        if (in_aliases && indent >= 6 && t.rfind("- ", 0) == 0) {
            cur.aliases.push_back(unquote(t.substr(2)));
            continue;
        } else if (indent <= 4) {
            in_aliases = false;
        }

        size_t col = t.find(':');
        if (col == std::string::npos) continue;
        std::string key = trim(t.substr(0, col));
        std::string val = trim(t.substr(col + 1));

        if (key == "aliases") { in_aliases = true; }
        else if (key == "proxy") { cur.proxy_url = unquote(val); }
        else if (key == "useModelName") { cur.use_model_name = unquote(val); }
        else if (key == "ttl") { try { cur.ttl_seconds = std::stoi(val); } catch (...) {} }
        else if (key == "checkEndpoint") { cur.health_path = unquote(val); }
        else if (key == "context") { try { cur.context_length = std::stoi(val); } catch (...) {} }
        else if (key == "cmd") {
            if (val == ">" || val == ">-" || val == "|" || val == "|-") {
                in_cmd_block = true;
                cmd_indent = indent;
                cur.command.clear();
            } else {
                cur.command = unquote(val);
            }
        }
    }
    flush_cur();
    return cfg;
}

} // namespace halo
