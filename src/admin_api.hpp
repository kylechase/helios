#pragma once
#include "auth_audit.hpp"
#include "batch_manager.hpp"
#include "bench_runner.hpp"
#include "config_store.hpp"
#include "gguf_tokenizer_cache.hpp"
#include "http_proxy.hpp"
#include "log_ring.hpp"
#include "model_orchestrator.hpp"
#include "model_puller.hpp"
#include "observability.hpp"
#include "openapi_docs.hpp"
#include "realtime_ws.hpp"
#include "response_cache.hpp"
#include "server.hpp"
#include "sys_telemetry.hpp"
#include "web_assets.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace halo {

inline std::map<std::string, std::string> parse_query_params(const std::string& qs) {
    std::map<std::string, std::string> out;
    size_t pos = 0;
    auto url_decode = [](const std::string& s) {
        std::string r;
        r.reserve(s.size());
        for (size_t i = 0; i < s.size(); ++i) {
            if (s[i] == '+') r.push_back(' ');
            else if (s[i] == '%' && i + 2 < s.size()) {
                char hex[3] = {s[i + 1], s[i + 2], 0};
                char* ep = nullptr;
                unsigned long v = std::strtoul(hex, &ep, 16);
                if (ep == hex + 2) { r.push_back(char(v)); i += 2; }
                else r.push_back(s[i]);
            } else {
                r.push_back(s[i]);
            }
        }
        return r;
    };
    while (pos < qs.size()) {
        size_t amp = qs.find('&', pos);
        if (amp == std::string::npos) amp = qs.size();
        std::string part = qs.substr(pos, amp - pos);
        size_t eq = part.find('=');
        if (eq != std::string::npos) {
            out[url_decode(part.substr(0, eq))] = url_decode(part.substr(eq + 1));
        } else if (!part.empty()) {
            out[url_decode(part)] = "";
        }
        pos = amp + 1;
    }
    return out;
}

inline const char* guess_mime_type(const std::string& path) {
    auto ew = [&](const char* suf) {
        size_t sl = std::strlen(suf);
        return path.size() >= sl && path.compare(path.size() - sl, sl, suf) == 0;
    };
    if (ew(".html")) return "text/html; charset=utf-8";
    if (ew(".js") || ew(".mjs")) return "application/javascript; charset=utf-8";
    if (ew(".css"))  return "text/css; charset=utf-8";
    if (ew(".json")) return "application/json; charset=utf-8";
    if (ew(".svg"))  return "image/svg+xml";
    if (ew(".png"))  return "image/png";
    if (ew(".jpg") || ew(".jpeg")) return "image/jpeg";
    if (ew(".webp")) return "image/webp";
    if (ew(".ico"))  return "image/x-icon";
    if (ew(".woff2")) return "font/woff2";
    if (ew(".woff")) return "font/woff";
    if (ew(".wasm")) return "application/wasm";
    if (ew(".txt"))  return "text/plain; charset=utf-8";
    return "application/octet-stream";
}

class HeliosAdminController {
public:
    ModelOrchestrator*      orchestrator = nullptr; // non-null in Hub mode
    SystemTelemetryCollector telemetry;
    LogRingBuffer           local_logs;
    AuthStore               auth;
    AuditLogStore           audit;
    ServerMetrics           metrics;
    GgufTokenizerCache      tok_cache;
    ModelPullManager        puller;
    ObservabilityManager    obs;
    BatchManager            batches;
    BenchmarkManager        bench;
    ResponseCache           resp_cache;
    std::string             data_dir;
    std::string             ui_dir;                 // optional --ui-dir live override
    std::string             version_str = "helios-2.0";

    // Standalone (--serve without --config) metadata hooks
    std::string             standalone_model_id;
    std::string             standalone_quant_profile;
    std::string             standalone_kv_quant;
    std::string             standalone_ple_mode;
    int                     standalone_ctx = 0;
    bool                    standalone_vision = false;
    std::function<std::string()> standalone_memory_json;
    std::function<std::string()> npu_health_fragment;
    std::function<std::vector<std::string>()> npu_model_ids_provider;
    std::function<bool()>        mirage_enabled_provider;
    std::function<bool()>        clear_prefix_cache_cb;

    explicit HeliosAdminController(const std::string& backend_name = "cpu")
        : telemetry(backend_name) {}

    void init_auth_audit(const std::string& dir) {
        data_dir = dir.empty() ? "." : dir;
        while (data_dir.size() > 1 && data_dir.back() == '/') data_dir.pop_back();
        auth.init(data_dir + "/users.json");
        auto st = auth.get_settings();
        audit.init(data_dir + "/audit_logs.jsonl", size_t(st.log_max_entries),
                   st.log_max_file_mb, st.log_max_backups, st.log_retention_days);
        obs.init(data_dir);
        puller.init(data_dir);
        batches.init(data_dir, batches.local_port);
        bench.init(data_dir, bench.local_port > 0 ? bench.local_port : batches.local_port);
        resp_cache.init(data_dir);
        puller.on_completed = [this](const PullJob& j) {
            if (!orchestrator || !j.auto_register) return;
            if (!ModelPullManager::is_sidecar_gguf(j.filename)) {
                auto cfg = orchestrator->get_config();
                auto prof = ModelPullManager::build_profile_for_pull(j);
                bool exists = false;
                for (const auto& m : cfg.models) {
                    if (m.id == prof.id || m.model_path == prof.model_path) { exists = true; break; }
                }
                if (!exists) {
                    cfg.models.push_back(std::move(prof));
                    std::string err;
                    orchestrator->reload_config(cfg, true, err);
                }
            }
            obs.trigger_alert("pull_completed", "info", "Helios Model Pull Complete",
                              "Downloaded " + j.repo_id + "/" + j.filename);
        };
    }

    // Gate /v1/* inference requests: validates API token / UI session, model allowlists, RPM/TPM & quotas.
    // Returns true if rejected (HTTP error response already written to fd).
    bool check_v1_auth(int fd,
                       const std::string& /*method*/,
                       const std::string& path,
                       const std::map<std::string, std::string>& headers_lower,
                       const std::string& body = "") {
        std::string req_model;
        if (path == "/v1/vision/infer" || path == "/vision/infer" ||
            path == "/v1/vision/infer_batch" || path == "/vision/infer_batch") {
            req_model = "cactus-mirage-51m";
        } else if (!body.empty() && body[0] == '{') {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type == JsonVal::J_OBJ && root.has("model") && root.at("model").type == JsonVal::J_STR) {
                req_model = root.at("model").str;
            }
        } else if (path == "/v1/audio/transcriptions" || path == "/audio/transcriptions") {
            req_model = OpenAIServer::extract_multipart_field(body, "model");
        }
        std::string resolved_model;
        if (orchestrator) {
            if (req_model.empty() && (path == "/v1/chat/completions" || path == "/chat/completions" ||
                                      path == "/v1/completions" || path == "/completions" ||
                                      path == "/v1/responses" || path == "/responses" ||
                                      path == "/v1/messages" || path == "/messages" ||
                                      path == "/api/chat" || path == "/api/generate")) {
                req_model = orchestrator->find_ready_chat_model();
                if (req_model.empty()) {
                    auto cfg = orchestrator->get_config();
                    for (const auto& m : cfg.models) {
                        if (m.runner != "npu") { req_model = m.id; break; }
                    }
                }
            }
            if (!req_model.empty()) {
                resolved_model = orchestrator->resolve_model_id(req_model);
            }
        } else if (req_model.empty() && !standalone_model_id.empty()) {
            req_model = standalone_model_id;
        }

        // Tokenize / count_tokens / files / batches shouldn't consume an RPM slot
        bool count_rpm = (path != "/v1/messages/count_tokens" && path != "/messages/count_tokens" &&
                          path != "/v1/tokenize" && path != "/tokenize" &&
                          path != "/v1/detokenize" && path != "/detokenize" &&
                          path != "/v1/files" && path.rfind("/v1/files/", 0) != 0 &&
                          path != "/v1/batches" && path.rfind("/v1/batches/", 0) != 0);
        auto chk = auth.authenticate_v1(headers_lower, req_model, resolved_model, count_rpm);
        if (chk.allowed) return false;

        auto st = auth.get_settings();
        if (st.log_prompts) {
            AuditLogEntry e;
            e.ts_ms = now_epoch_ms();
            e.endpoint = path;
            e.model = !resolved_model.empty() ? resolved_model : req_model;
            e.status = chk.http_status;
            e.error_message = chk.error_message;
            e.username = chk.identity.username.empty() ? "anonymous" : chk.identity.username;
            e.user_id = chk.identity.user_id;
            e.token_id = chk.identity.token_id;
            e.token_name = chk.identity.token_name;
            e.token_prefix = chk.identity.token_prefix;
            auto cip = headers_lower.find("x-helios-client-ip");
            if (cip != headers_lower.end()) e.client_ip = cip->second;
            audit.append(std::move(e));
        }

        std::ostringstream extra;
        if (chk.retry_after_sec > 0) extra << "Retry-After: " << chk.retry_after_sec << "\r\n";
        if (chk.limit_rpm > 0) {
            extra << "X-RateLimit-Limit-Requests: " << chk.limit_rpm << "\r\n";
            if (chk.remaining_rpm >= 0) extra << "X-RateLimit-Remaining-Requests: " << chk.remaining_rpm << "\r\n";
        }
        if (chk.limit_tpm > 0) {
            extra << "X-RateLimit-Limit-Tokens: " << chk.limit_tpm << "\r\n";
            if (chk.remaining_tpm >= 0) extra << "X-RateLimit-Remaining-Tokens: " << chk.remaining_tpm << "\r\n";
        }
        auto xrid = headers_lower.find("x-request-id");
        if (xrid != headers_lower.end() && !xrid->second.empty()) {
            extra << "X-Request-Id: " << xrid->second << "\r\n";
        }

        bool is_anthropic = (path == "/v1/messages" || path == "/messages" ||
                             path == "/v1/messages/count_tokens" || path == "/messages/count_tokens");
        std::string err_json = is_anthropic
            ? anthropic_error_json(chk.error_type, chk.error_message)
            : ("{\"error\":{\"type\":\"" + json_escape(chk.error_type) +
               "\",\"message\":\"" + json_escape(chk.error_message) + "\"}}");
        send_api_json(fd, chk.http_status, err_json, extra.str());
        return true;
    }

    // Record standalone / local NPU / Mirage /v1/* requests into AuthStore usage + AuditLogStore.
    void record_local_v1_audit(const std::map<std::string, std::string>& headers_lower,
                               const OpenAIServer::LocalAuditRecord& rec) {
        auto id = auth.resolve_request_identity(headers_lower);
        auth.record_usage(id, rec.prompt_tokens, rec.completion_tokens);
        metrics.record_http_request(rec.model, rec.endpoint, rec.status, id.username,
                                    rec.duration_ms, 0.0, rec.prompt_tokens, rec.completion_tokens);
        {
            TraceSpan sp;
            auto tpit = headers_lower.find("traceparent");
            if (tpit != headers_lower.end()) parse_w3c_traceparent(tpit->second, sp.trace_id, sp.parent_span_id);
            sp.name = "POST " + rec.endpoint;
            sp.endpoint = rec.endpoint;
            sp.model = rec.model;
            sp.user = id.username.empty() ? "anonymous" : id.username;
            sp.http_status = rec.status;
            sp.duration_ms = rec.duration_ms;
            sp.prompt_tokens = rec.prompt_tokens;
            sp.completion_tokens = rec.completion_tokens;
            obs.record_span(std::move(sp));
        }

        auto st = auth.get_settings();
        if (!st.log_prompts) return;

        AuditLogEntry e;
        e.ts_ms              = now_epoch_ms();
        e.user_id            = id.user_id;
        e.username           = id.username.empty() ? "anonymous" : id.username;
        e.token_id           = id.token_id;
        e.token_name         = id.token_name;
        e.token_prefix       = id.token_prefix;
        e.model              = rec.model;
        e.stream             = rec.stream;
        e.status             = rec.status;
        e.duration_ms        = rec.duration_ms;
        e.prompt_tokens      = rec.prompt_tokens;
        e.completion_tokens  = rec.completion_tokens;
        e.total_tokens       = rec.prompt_tokens + rec.completion_tokens;
        e.cached_tokens      = rec.cached_tokens;
        e.tg_tps             = rec.tg_tps;
        e.pp_tps             = rec.pp_tps;
        e.response_content   = truncate_utf8_safe(rec.resp_content, size_t(st.log_max_body_chars));
        e.response_reasoning = truncate_utf8_safe(rec.resp_reasoning, size_t(st.log_max_body_chars));
        e.error_message      = rec.error_message;
        auto cip = headers_lower.find("x-helios-client-ip");
        if (cip != headers_lower.end()) e.client_ip = cip->second;
        extract_request_audit_fields(rec.endpoint, rec.req_body, st.log_max_body_chars, e);
        audit.append(std::move(e));
    }

    void attach_orchestrator(ModelOrchestrator* orch) {
        orchestrator = orch;
        if (orchestrator) {
            orchestrator->on_state_change = [this]() {
                state_epoch_.fetch_add(1, std::memory_order_relaxed);
                sse_cv_.notify_all();
            };
        }
    }

    LogRingBuffer& active_logs() {
        return orchestrator ? orchestrator->logs : local_logs;
    }

    std::string build_system_json() {
        auto snap = telemetry.sample();
        obs.check_telemetry_thresholds(snap.gpu_temp_c, snap.ram_used_gb, snap.ram_total_gb);
        std::string npu_frag = npu_health_fragment ? npu_health_fragment() : "";
        return SystemTelemetryCollector::to_json(snap, orchestrator != nullptr, version_str, npu_frag);
    }

    std::string build_models_json() {
        if (orchestrator) {
            // Merge orchestrator models + live always-on NPU/Mirage models not explicitly in config
            std::string base = orchestrator->models_status_json();
            std::vector<std::string> extra;
            auto cfg = orchestrator->get_config();
            if (mirage_enabled_provider && mirage_enabled_provider() && !cfg.find_by_id_or_alias("cactus-mirage-51m")) {
                extra.push_back(
                    "{\"id\":\"cactus-mirage-51m\",\"display_name\":\"Cactus Mirage 51M\",\"description\":\"GPU Vision Detection, Masks & OCR\","
                    "\"runner\":\"npu\",\"tier\":\"cpu_npu\",\"exclusive_group\":\"\",\"state\":\"ready\",\"load_pct\":100,\"load_stage\":\"Ready\","
                    "\"last_error\":\"\",\"pid\":0,\"port\":0,\"estimated_ram_gb\":0.25,\"rss_gb\":0.25,\"pinned\":true,\"preload\":true,"
                    "\"ttl_seconds\":0,\"ttl_remaining_s\":-1,\"active_requests\":0,\"total_requests\":0,\"context_length\":0,"
                    "\"quant_profile\":\"fp16\",\"kv_quant\":\"\",\"ple_mode\":\"\",\"reasoning_effort\":\"off\",\"aliases\":[\"mirage\"],"
                    "\"capabilities\":{\"vision\":true,\"tools\":false,\"reasoning\":false,\"image_gen\":false,\"audio\":false,\"embed\":false}}");
            }
            if (npu_model_ids_provider) {
                for (const auto& nid : npu_model_ids_provider()) {
                    if (cfg.find_by_id_or_alias(nid)) continue;
                    bool is_img = (nid.find("flux") != std::string::npos);
                    bool is_aud = (nid.find("asr") != std::string::npos || nid.find("tts") != std::string::npos);
                    bool is_emb = (nid.find("embed") != std::string::npos || nid.find("rerank") != std::string::npos);
                    std::ostringstream e;
                    e << "{\"id\":\"" << json_escape(nid) << "\",\"display_name\":\"" << json_escape(nid)
                      << "\",\"description\":\"Always-on NPU supporting model\",\"runner\":\"npu\",\"tier\":\"cpu_npu\","
                      << "\"exclusive_group\":\"\",\"state\":\"ready\",\"load_pct\":100,\"load_stage\":\"Ready\","
                      << "\"last_error\":\"\",\"pid\":0,\"port\":0,\"estimated_ram_gb\":1.2,\"rss_gb\":1.2,\"pinned\":true,\"preload\":true,"
                      << "\"ttl_seconds\":0,\"ttl_remaining_s\":-1,\"active_requests\":0,\"total_requests\":0,\"context_length\":4096,"
                      << "\"quant_profile\":\"npu\",\"kv_quant\":\"\",\"ple_mode\":\"\",\"reasoning_effort\":\"off\",\"aliases\":[],"
                      << "\"capabilities\":{\"vision\":false,\"tools\":false,\"reasoning\":false,"
                      << "\"image_gen\":" << (is_img ? "true" : "false")
                      << ",\"audio\":" << (is_aud ? "true" : "false")
                      << ",\"embed\":" << (is_emb ? "true" : "false") << "}}";
                    extra.push_back(e.str());
                }
            }
            if (extra.empty()) return base;
            // Insert before trailing "]}"
            if (base.size() >= 2 && base.compare(base.size() - 2, 2, "]}") == 0) {
                bool empty_arr = (base.size() >= 3 && base[base.size() - 3] == '[');
                std::ostringstream out;
                out << base.substr(0, base.size() - 2);
                for (size_t i = 0; i < extra.size(); ++i) {
                    if (!empty_arr || i > 0) out << ",";
                    out << extra[i];
                }
                out << "]}";
                return out.str();
            }
            return base;
        }

        // Standalone single-model --serve mode
        std::ostringstream o;
        o << "{\"models\":[";
        bool first = true;
        if (!standalone_model_id.empty() && standalone_model_id != "none") {
            double rss = read_pid_rss_gb(::getpid());
            std::string mem = standalone_memory_json ? standalone_memory_json() : "";
            o << "{\"id\":\"" << json_escape(standalone_model_id) << "\""
              << ",\"display_name\":\"" << json_escape(standalone_model_id) << "\""
              << ",\"description\":\"Resident Helios GPU engine (standalone --serve mode)\""
              << ",\"runner\":\"helios\",\"tier\":\"standard\",\"exclusive_group\":\"chat-llm\""
              << ",\"state\":\"ready\",\"load_pct\":100,\"load_stage\":\"Ready\",\"last_error\":\"\""
              << ",\"pid\":" << ::getpid() << ",\"port\":0"
              << ",\"estimated_ram_gb\":" << rss << ",\"rss_gb\":" << rss
              << ",\"pinned\":true,\"preload\":true,\"ttl_seconds\":0,\"ttl_remaining_s\":-1"
              << ",\"active_requests\":0,\"total_requests\":0"
              << ",\"context_length\":" << standalone_ctx
              << ",\"quant_profile\":\"" << json_escape(standalone_quant_profile) << "\""
              << ",\"kv_quant\":\"" << json_escape(standalone_kv_quant) << "\""
              << ",\"ple_mode\":\"" << json_escape(standalone_ple_mode) << "\""
              << ",\"reasoning_effort\":\"low\",\"aliases\":[]"
              << ",\"capabilities\":{\"vision\":" << (standalone_vision ? "true" : "false")
              << ",\"tools\":true,\"reasoning\":true,\"image_gen\":false,\"audio\":false,\"embed\":false}";
            if (!mem.empty()) o << ",\"memory\":" << mem;
            o << "}";
            first = false;
        }
        if (mirage_enabled_provider && mirage_enabled_provider()) {
            if (!first) o << ",";
            first = false;
            o << "{\"id\":\"cactus-mirage-51m\",\"display_name\":\"Cactus Mirage 51M\",\"description\":\"GPU Vision Detection, Masks & OCR\","
              << "\"runner\":\"npu\",\"tier\":\"cpu_npu\",\"exclusive_group\":\"\",\"state\":\"ready\",\"load_pct\":100,\"load_stage\":\"Ready\","
              << "\"last_error\":\"\",\"pid\":0,\"port\":0,\"estimated_ram_gb\":0.25,\"rss_gb\":0.25,\"pinned\":true,\"preload\":true,"
              << "\"ttl_seconds\":0,\"ttl_remaining_s\":-1,\"active_requests\":0,\"total_requests\":0,\"context_length\":0,"
              << "\"quant_profile\":\"fp16\",\"kv_quant\":\"\",\"ple_mode\":\"\",\"reasoning_effort\":\"off\",\"aliases\":[\"mirage\"],"
              << "\"capabilities\":{\"vision\":true,\"tools\":false,\"reasoning\":false,\"image_gen\":false,\"audio\":false,\"embed\":false}}";
        }
        if (npu_model_ids_provider) {
            for (const auto& nid : npu_model_ids_provider()) {
                if (!first) o << ",";
                first = false;
                bool is_img = (nid.find("flux") != std::string::npos);
                bool is_aud = (nid.find("asr") != std::string::npos || nid.find("tts") != std::string::npos);
                bool is_emb = (nid.find("embed") != std::string::npos || nid.find("rerank") != std::string::npos);
                o << "{\"id\":\"" << json_escape(nid) << "\",\"display_name\":\"" << json_escape(nid)
                  << "\",\"description\":\"Always-on NPU supporting model\",\"runner\":\"npu\",\"tier\":\"cpu_npu\","
                  << "\"exclusive_group\":\"\",\"state\":\"ready\",\"load_pct\":100,\"load_stage\":\"Ready\","
                  << "\"last_error\":\"\",\"pid\":0,\"port\":0,\"estimated_ram_gb\":1.2,\"rss_gb\":1.2,\"pinned\":true,\"preload\":true,"
                  << "\"ttl_seconds\":0,\"ttl_remaining_s\":-1,\"active_requests\":0,\"total_requests\":0,\"context_length\":4096,"
                  << "\"quant_profile\":\"npu\",\"kv_quant\":\"\",\"ple_mode\":\"\",\"reasoning_effort\":\"off\",\"aliases\":[],"
                  << "\"capabilities\":{\"vision\":false,\"tools\":false,\"reasoning\":false,"
                  << "\"image_gen\":" << (is_img ? "true" : "false")
                  << ",\"audio\":" << (is_aud ? "true" : "false")
                  << ",\"embed\":" << (is_emb ? "true" : "false") << "}}";
            }
        }
        o << "]}";
        return o.str();
    }

    // Handle /api/* REST endpoints. Returns true if handled (response already sent to fd).
    bool handle_admin_http(int fd,
                           const std::string& method,
                           const std::string& path,
                           const std::string& query,
                           const std::map<std::string, std::string>& headers_lower,
                           const std::string& body) {
        if (path.rfind("/api/", 0) != 0) return false;

        // Pass Ollama inference endpoints through to v1_auth_gate -> Hub proxy / standalone handler
        if (path == "/api/chat" || path == "/api/generate" ||
            path == "/api/embed" || path == "/api/embeddings") {
            return false;
        }
        // Ollama discovery endpoints (/api/version, /api/tags, /api/show)
        if (method == "GET" && path == "/api/version") {
            send_api_json(fd, 200, "{\"version\":\"0.6.0-helios\"}");
            return true;
        }
        if (method == "GET" && path == "/api/tags") {
            if (!orchestrator) return false;
            auto cfg = orchestrator->get_config();
            std::ostringstream o;
            o << "{\"models\":[";
            bool first = true;
            auto emit = [&](const std::string& id, double ram_gb, const std::string& quant) {
                if (id.empty()) return;
                if (!first) o << ",";
                first = false;
                uint64_t bytes = uint64_t(std::max(0.0, ram_gb) * 1024.0 * 1024.0 * 1024.0);
                o << "{\"name\":\"" << json_escape(id) << "\",\"model\":\"" << json_escape(id)
                  << "\",\"modified_at\":\"" << ollama_iso_timestamp()
                  << "\",\"size\":" << bytes << ",\"digest\":\"\",\"details\":{\"format\":\"gguf\",\"family\":\"helios\",\"quantization_level\":\""
                  << json_escape(quant) << "\"}}";
            };
            for (const auto& m : cfg.models) {
                emit(m.id, m.estimated_ram_gb, m.quant_profile);
                for (const auto& a : m.aliases) emit(a, m.estimated_ram_gb, m.quant_profile);
            }
            for (const auto& r : cfg.routes) emit(r.name, 0.0, "route");
            if (npu_model_ids_provider) {
                for (const auto& nid : npu_model_ids_provider()) {
                    if (!cfg.find_by_id_or_alias(nid)) emit(nid, 1.2, "npu");
                }
            }
            o << "]}";
            send_api_json(fd, 200, o.str());
            return true;
        }
        if (method == "POST" && path == "/api/show") {
            if (!orchestrator) return false;
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string nm;
            if (root.type == JsonVal::J_OBJ) {
                if (root.has("model") && root.at("model").type == JsonVal::J_STR) nm = root.at("model").str;
                else if (root.has("name") && root.at("name").type == JsonVal::J_STR) nm = root.at("name").str;
            }
            std::string res_id = orchestrator->resolve_model_id(nm);
            auto cfg = orchestrator->get_config();
            const auto* prof = res_id.empty() ? nullptr : cfg.find_by_id_or_alias(res_id);
            if (!prof) {
                send_api_json(fd, 404, "{\"error\":\"model '" + json_escape(nm) + "' not found\"}");
                return true;
            }
            std::ostringstream o;
            o << "{\"modelfile\":\"\",\"parameters\":\"num_ctx " << prof->context_length << "\",\"template\":\"\","
              << "\"details\":{\"format\":\"gguf\",\"family\":\"helios\",\"quantization_level\":\"" << json_escape(prof->quant_profile) << "\"},"
              << "\"model_info\":{\"general.name\":\"" << json_escape(prof->id) << "\",\"helios.context_length\":" << prof->context_length << "}}";
            send_api_json(fd, 200, o.str());
            return true;
        }

        // ---- Public Auth endpoints (always accessible even when require_ui_auth is enabled) ----
        AuthIdentity caller = auth.resolve_request_identity(headers_lower);
        AuthSettings auth_cfg = auth.get_settings();

        if (method == "GET" && path == "/api/auth/status") {
            send_api_json(fd, 200, auth.auth_status_json(caller));
            return true;
        }
        if (method == "POST" && path == "/api/auth/login") {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string uname = (root.type == JsonVal::J_OBJ && root.has("username") && root.at("username").type == JsonVal::J_STR)
                                    ? root.at("username").str : "";
            std::string pass  = (root.type == JsonVal::J_OBJ && root.has("password") && root.at("password").type == JsonVal::J_STR)
                                    ? root.at("password").str : "";
            std::string sess_tok, err;
            AuthIdentity logged_in;
            if (!auth.login(uname, pass, sess_tok, logged_in, err)) {
                send_api_json(fd, 401, "{\"error\":{\"type\":\"invalid_credentials\",\"message\":\"" + json_escape(err) + "\"}}");
                return true;
            }
            std::string cookie_hdr = "Set-Cookie: helios_session=" + sess_tok +
                                     "; Path=/; HttpOnly; SameSite=Lax; Max-Age=604800\r\n";
            std::string resp = "{\"ok\":true,\"token\":\"" + json_escape(sess_tok) +
                               "\",\"status\":" + auth.auth_status_json(logged_in) + "}";
            send_api_json(fd, 200, resp, cookie_hdr);
            return true;
        }
        if (method == "POST" && path == "/api/auth/logout") {
            auth.logout(headers_lower);
            std::string clear_cookie = "Set-Cookie: helios_session=; Path=/; HttpOnly; SameSite=Lax; Max-Age=0\r\n";
            send_api_json(fd, 200, "{\"ok\":true}", clear_cookie);
            return true;
        }

        // ---- Enforce Web UI Auth gate when enabled ----
        const bool ui_auth_on = auth_cfg.require_ui_auth;
        if (ui_auth_on && !caller.authenticated) {
            send_api_json(fd, 401, "{\"error\":{\"type\":\"authentication_required\",\"message\":\"Sign in required to access Helios Control Plane.\"}}");
            return true;
        }
        auto require_admin = [&]() -> bool {
            if (!ui_auth_on) return true;
            if (caller.authenticated && caller.is_admin) return true;
            send_api_json(fd, 403, "{\"error\":{\"type\":\"forbidden\",\"message\":\"Administrator role required.\"}}");
            return false;
        };

        // ---- Self-Service Account: Credentials & Personal API Tokens (/api/me*) ----
        if (path == "/api/me" || path.rfind("/api/me/", 0) == 0) {
            if (!caller.authenticated) {
                send_api_json(fd, 401, "{\"error\":{\"type\":\"authentication_required\",\"message\":\"Sign in to manage your account and API tokens.\"}}");
                return true;
            }
            if (method == "GET" && path == "/api/me") {
                UserRecord me;
                if (!auth.get_user_by_id(caller.user_id, me)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"User not found\"}}");
                    return true;
                }
                send_api_json(fd, 200, "{\"user\":" + AuthStore::user_public_json(me) + "}");
                return true;
            }
            if ((method == "PUT" || method == "PATCH") && path == "/api/me") {
                JsonParser jp{body, 0};
                JsonVal root = jp.parse();
                if (root.type != JsonVal::J_OBJ) {
                    send_api_json(fd, 400, "{\"error\":{\"message\":\"Body must be a JSON object\"}}");
                    return true;
                }
                UserRecord updated;
                std::string err;
                if (!auth.update_self_credentials(caller.user_id, root, updated, err)) {
                    send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                    return true;
                }
                AuthIdentity refreshed = auth.resolve_request_identity(headers_lower);
                send_api_json(fd, 200, "{\"ok\":true,\"user\":" + AuthStore::user_public_json(updated) +
                                       ",\"status\":" + auth.auth_status_json(refreshed) + "}");
                return true;
            }
            if (method == "POST" && path == "/api/me/tokens") {
                JsonParser jp{body, 0};
                JsonVal root = body.empty() ? JsonVal{} : jp.parse();
                ApiTokenRecord tok;
                std::string plaintext, err;
                if (!auth.create_token(caller.user_id, root, tok, plaintext, err)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                    return true;
                }
                send_api_json(fd, 200, "{\"ok\":true,\"plaintext_token\":\"" + json_escape(plaintext) +
                                       "\",\"token\":" + AuthStore::token_public_json(tok) + "}");
                return true;
            }
            const std::string me_tok_pref = "/api/me/tokens/";
            if (path.rfind(me_tok_pref, 0) == 0) {
                std::string rest = path.substr(me_tok_pref.size());
                size_t sl = rest.find('/');
                std::string tid = (sl == std::string::npos) ? rest : rest.substr(0, sl);
                std::string act = (sl == std::string::npos) ? "" : rest.substr(sl + 1);
                if (!tid.empty() && act.empty() && method == "DELETE") {
                    std::string err;
                    if (!auth.delete_token(caller.user_id, tid, err)) {
                        send_api_json(fd, 404, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                        return true;
                    }
                    send_api_json(fd, 200, "{\"ok\":true}");
                    return true;
                }
                if (!tid.empty() && act == "toggle" && method == "POST") {
                    bool set_en = false, en_val = false;
                    if (!body.empty()) {
                        JsonParser jp{body, 0};
                        JsonVal r = jp.parse();
                        if (r.type == JsonVal::J_OBJ && r.has("enabled") && r.at("enabled").type == JsonVal::J_BOOL) {
                            set_en = true; en_val = r.at("enabled").b;
                        }
                    }
                    ApiTokenRecord tok;
                    std::string err;
                    if (!auth.toggle_token(caller.user_id, tid, set_en, en_val, tok, err)) {
                        send_api_json(fd, 404, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                        return true;
                    }
                    send_api_json(fd, 200, "{\"ok\":true,\"token\":" + AuthStore::token_public_json(tok) + "}");
                    return true;
                }
            }
            send_api_json(fd, 404, "{\"error\":{\"message\":\"Unknown /api/me endpoint\"}}");
            return true;
        }

        // ---- Auth Settings ----
        if (method == "PUT" && path == "/api/auth/settings") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Settings body must be a JSON object\"}}");
                return true;
            }
            std::string err;
            if (!auth.update_settings(root, err)) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                return true;
            }
            auto next_st = auth.get_settings();
            audit.configure_rotation(size_t(next_st.log_max_entries), next_st.log_max_file_mb,
                                     next_st.log_max_backups, next_st.log_retention_days);
            send_api_json(fd, 200, "{\"ok\":true,\"status\":" + auth.auth_status_json(caller) + "}");
            return true;
        }

        // ---- Users & Per-User Tokens ----
        if (method == "GET" && path == "/api/users") {
            std::string only_uid = (ui_auth_on && !caller.is_admin) ? caller.user_id : "";
            send_api_json(fd, 200, auth.list_users_json(only_uid));
            return true;
        }
        if (method == "POST" && path == "/api/users") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"User body must be a JSON object\"}}");
                return true;
            }
            UserRecord created;
            std::string err;
            if (!auth.create_user(root, created, err)) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                return true;
            }
            send_api_json(fd, 200, "{\"ok\":true,\"user\":" + AuthStore::user_public_json(created) + "}");
            return true;
        }
        const std::string users_pref = "/api/users/";
        if (path.rfind(users_pref, 0) == 0) {
            std::string rest = path.substr(users_pref.size());
            std::vector<std::string> segs;
            size_t pos = 0;
            while (pos < rest.size()) {
                size_t sl = rest.find('/', pos);
                if (sl == std::string::npos) sl = rest.size();
                if (sl > pos) segs.push_back(rest.substr(pos, sl - pos));
                pos = sl + 1;
            }
            if (segs.size() == 1) {
                const std::string& uid = segs[0];
                if (method == "PUT") {
                    if (!require_admin()) return true;
                    JsonParser jp{body, 0};
                    JsonVal root = jp.parse();
                    UserRecord updated;
                    std::string err;
                    if (!auth.update_user(uid, root, updated, err)) {
                        send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                        return true;
                    }
                    send_api_json(fd, 200, "{\"ok\":true,\"user\":" + AuthStore::user_public_json(updated) + "}");
                    return true;
                }
                if (method == "DELETE") {
                    if (!require_admin()) return true;
                    std::string err;
                    if (!auth.delete_user(uid, err)) {
                        send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                        return true;
                    }
                    send_api_json(fd, 200, "{\"ok\":true}");
                    return true;
                }
            } else if (segs.size() == 2 && segs[1] == "reset-usage" && method == "POST") {
                if (!require_admin()) return true;
                std::string err;
                if (!auth.reset_user_usage(segs[0], err)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                    return true;
                }
                send_api_json(fd, 200, "{\"ok\":true}");
                return true;
            } else if (segs.size() == 2 && segs[1] == "tokens" && method == "POST") {
                const std::string& uid = segs[0];
                if (ui_auth_on && !caller.is_admin && caller.user_id != uid) {
                    send_api_json(fd, 403, "{\"error\":{\"message\":\"Cannot create tokens for another user.\"}}");
                    return true;
                }
                JsonParser jp{body, 0};
                JsonVal root = body.empty() ? JsonVal{} : jp.parse();
                ApiTokenRecord tok;
                std::string plaintext, err;
                if (!auth.create_token(uid, root, tok, plaintext, err)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                    return true;
                }
                send_api_json(fd, 200, "{\"ok\":true,\"plaintext_token\":\"" + json_escape(plaintext) +
                                       "\",\"token\":" + AuthStore::token_public_json(tok) + "}");
                return true;
            } else if (segs.size() == 3 && segs[1] == "tokens" && method == "DELETE") {
                const std::string& uid = segs[0];
                if (ui_auth_on && !caller.is_admin && caller.user_id != uid) {
                    send_api_json(fd, 403, "{\"error\":{\"message\":\"Cannot delete another user's token.\"}}");
                    return true;
                }
                std::string err;
                if (!auth.delete_token(uid, segs[2], err)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                    return true;
                }
                send_api_json(fd, 200, "{\"ok\":true}");
                return true;
            } else if (segs.size() == 4 && segs[1] == "tokens" && segs[3] == "toggle" && method == "POST") {
                const std::string& uid = segs[0];
                if (ui_auth_on && !caller.is_admin && caller.user_id != uid) {
                    send_api_json(fd, 403, "{\"error\":{\"message\":\"Cannot modify another user's token.\"}}");
                    return true;
                }
                bool set_en = false, en_val = false;
                if (!body.empty()) {
                    JsonParser jp{body, 0};
                    JsonVal r = jp.parse();
                    if (r.type == JsonVal::J_OBJ && r.has("enabled") && r.at("enabled").type == JsonVal::J_BOOL) {
                        set_en = true; en_val = r.at("enabled").b;
                    }
                }
                ApiTokenRecord tok;
                std::string err;
                if (!auth.toggle_token(uid, segs[2], set_en, en_val, tok, err)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                    return true;
                }
                send_api_json(fd, 200, "{\"ok\":true,\"token\":" + AuthStore::token_public_json(tok) + "}");
                return true;
            }
        }

        // ---- Prompt Request & Response Audit Logs + Review ----
        auto build_audit_filter = [&]() {
            auto qp = parse_query_params(query);
            AuditFilter f;
            if (qp.count("user_id"))       f.user_id       = qp["user_id"];
            if (qp.count("token_id"))      f.token_id      = qp["token_id"];
            if (qp.count("model"))         f.model         = qp["model"];
            if (qp.count("review_status")) f.review_status = qp["review_status"];
            if (qp.count("status"))        f.status_filter = qp["status"];
            if (qp.count("q"))             f.query         = qp["q"];
            if (qp.count("limit"))         f.limit         = size_t(std::max(1, std::atoi(qp["limit"].c_str())));
            if (qp.count("offset"))        f.offset        = size_t(std::max(0, std::atoi(qp["offset"].c_str())));
            if (ui_auth_on && !caller.is_admin) {
                f.user_id = caller.user_id;
            }
            return f;
        };

        if (method == "GET" && path == "/api/metrics/summary") {
            send_api_json(fd, 200, metrics.summary_json());
            return true;
        }
        if (method == "GET" && path == "/api/audit/logs") {
            send_api_json(fd, 200, audit.query_json(build_audit_filter()));
            return true;
        }
        if (method == "POST" && path == "/api/audit/rotate") {
            if (!require_admin()) return true;
            send_api_json(fd, 200, audit.rotate_now_json());
            return true;
        }
        if (method == "GET" && path == "/api/audit/logs/export") {
            auto qp = parse_query_params(query);
            std::string fmt = qp.count("format") ? qp["format"] : "json";
            auto f = build_audit_filter();
            if (fmt == "csv") {
                send_download(fd, "text/csv; charset=utf-8", "helios-audit-logs.csv", audit.export_csv(f));
            } else {
                send_download(fd, "application/json; charset=utf-8", "helios-audit-logs.json", audit.export_json(f));
            }
            return true;
        }
        if (method == "POST" && path == "/api/audit/logs/clear") {
            if (!require_admin()) return true;
            size_t removed = audit.clear_all();
            send_api_json(fd, 200, "{\"ok\":true,\"cleared\":" + std::to_string(removed) + "}");
            return true;
        }
        const std::string audit_pref = "/api/audit/logs/";
        if (path.rfind(audit_pref, 0) == 0) {
            std::string rest = path.substr(audit_pref.size());
            size_t sl = rest.find('/');
            std::string id_str = (sl == std::string::npos) ? rest : rest.substr(0, sl);
            std::string action = (sl == std::string::npos) ? "" : rest.substr(sl + 1);
            uint64_t eid = std::strtoull(id_str.c_str(), nullptr, 10);
            std::string restrict_uid = (ui_auth_on && !caller.is_admin) ? caller.user_id : "";

            if (eid > 0 && action.empty() && method == "GET") {
                std::string detail;
                if (!audit.get_detail_json(eid, restrict_uid, detail)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"Audit log entry not found\"}}");
                    return true;
                }
                send_api_json(fd, 200, detail);
                return true;
            }
            if (eid > 0 && action.empty() && method == "DELETE") {
                if (!require_admin()) return true;
                if (!audit.delete_entry(eid)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"Audit log entry not found\"}}");
                    return true;
                }
                send_api_json(fd, 200, "{\"ok\":true}");
                return true;
            }
            if (eid > 0 && action == "review" && (method == "POST" || method == "PATCH" || method == "PUT")) {
                JsonParser jp{body, 0};
                JsonVal root = jp.parse();
                std::string rstat = (root.type == JsonVal::J_OBJ && root.has("review_status") && root.at("review_status").type == JsonVal::J_STR)
                                        ? root.at("review_status").str : "unreviewed";
                std::string rnote = (root.type == JsonVal::J_OBJ && root.has("review_note") && root.at("review_note").type == JsonVal::J_STR)
                                        ? root.at("review_note").str : "";
                std::string updated_json;
                if (!audit.update_review(eid, rstat, rnote, restrict_uid, updated_json)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"Audit log entry not found\"}}");
                    return true;
                }
                send_api_json(fd, 200, "{\"ok\":true,\"entry\":" + updated_json + "}");
                return true;
            }
        }

        if (method == "GET" && path == "/api/events") {
            handle_sse_events(fd);
            return true;
        }
        if (method == "GET" && path == "/api/system") {
            send_api_json(fd, 200, build_system_json());
            return true;
        }
        if (method == "GET" && path == "/api/models") {
            send_api_json(fd, 200, build_models_json());
            return true;
        }
        if (method == "GET" && path == "/api/logs") {
            auto qp = parse_query_params(query);
            std::string src = qp.count("source") ? qp["source"] : "";
            size_t limit = qp.count("limit") ? size_t(std::max(1, std::atoi(qp["limit"].c_str()))) : 250;
            uint64_t since = qp.count("since") ? std::strtoull(qp["since"].c_str(), nullptr, 10) : 0;
            auto entries = active_logs().recent(src, std::min<size_t>(limit, 2000), since);
            auto srcs = active_logs().sources();
            std::ostringstream o;
            o << "{\"sources\":[";
            for (size_t i = 0; i < srcs.size(); ++i) {
                if (i) o << ",";
                o << "\"" << json_escape(srcs[i]) << "\"";
            }
            o << "],\"entries\":[";
            for (size_t i = 0; i < entries.size(); ++i) {
                if (i) o << ",";
                o << log_entry_to_json(entries[i]);
            }
            o << "]}";
            send_api_json(fd, 200, o.str());
            return true;
        }
        if (method == "GET" && path == "/api/files/scan") {
            auto qp = parse_query_params(query);
            std::string dir = qp.count("dir") ? qp["dir"] : "";
            if (dir.empty()) {
                dir = orchestrator ? orchestrator->get_config().models_scan_dir : "/models";
            }
            auto found = scan_models_directory(dir);
            std::ostringstream o;
            o << "{\"dir\":\"" << json_escape(dir) << "\",\"discovered\":[";
            for (size_t i = 0; i < found.size(); ++i) {
                if (i) o << ",";
                const auto& b = found[i];
                std::string tier = (b.is_qwen38 || b.total_size_gb > 40.0) ? "heavy" : (b.total_size_gb > 12.0 ? "standard" : "light");
                ModelProfile suggested;
                suggested.id = b.suggested_id;
                suggested.display_name = b.suggested_id;
                suggested.runner = (b.arch_hint == "qwen4exp" || b.arch_hint == "muse-glimmer" || b.arch_hint == "nemochonk" || b.arch_hint == "dory2") ? "helios" : "command";
                suggested.tier = tier;
                suggested.exclusive_group = "chat-llm";
                suggested.estimated_ram_gb = std::max(4.0, std::round((b.total_size_gb + 6.0) * 10.0) / 10.0);
                suggested.context_length = (b.arch_hint == "qwen4exp") ? 262144 : ((b.arch_hint == "muse-glimmer" || b.arch_hint == "nemochonk" || b.arch_hint == "dory2") ? 131072 : 65536);
                suggested.model_path = b.model_path;
                suggested.ple_path = b.ple_path;
                suggested.mtp_path = b.mtp_path;
                suggested.mmproj_path = b.mmproj_path;
                suggested.dflash_dir = !b.dflash_dir.empty() ? b.dflash_dir : b.dflash_gguf_path;
                suggested.cap_vision = !b.mmproj_path.empty();
                suggested.cap_tools = true;
                suggested.cap_reasoning = true;
                if (b.arch_hint == "muse-glimmer") {
                    suggested.estimated_ram_gb = std::max(24.0, std::round((b.total_size_gb + 8.0) * 10.0) / 10.0);
                    suggested.startup_timeout_s = 240;
                } else if (b.arch_hint == "nemochonk") {
                    suggested.tier = "heavy";
                    suggested.estimated_ram_gb = std::max(58.0, std::round((b.total_size_gb + 12.0) * 10.0) / 10.0);
                    suggested.quant_profile = "q8";
                    suggested.compact_before_load = true;
                    suggested.startup_timeout_s = 300;
                } else if (b.arch_hint == "dory2") {
                    suggested.tier = "light";
                    suggested.estimated_ram_gb = std::max(10.0, std::round((b.total_size_gb + 8.0) * 10.0) / 10.0);
                    suggested.startup_timeout_s = 120;
                }
                if (suggested.runner == "command") {
                    suggested.command = build_llama_server_command(
                        b.model_path, b.arch_hint, b.mmproj_path, b.dflash_gguf_path, b.mtp_path, suggested.context_length);
                }
                o << "{\"suggested_id\":\"" << json_escape(b.suggested_id) << "\""
                  << ",\"arch_hint\":\"" << json_escape(b.arch_hint) << "\""
                  << ",\"model_path\":\"" << json_escape(b.model_path) << "\""
                  << ",\"ple_path\":\"" << json_escape(b.ple_path) << "\""
                  << ",\"mtp_path\":\"" << json_escape(b.mtp_path) << "\""
                  << ",\"mmproj_path\":\"" << json_escape(b.mmproj_path) << "\""
                  << ",\"dflash_dir\":\"" << json_escape(b.dflash_dir) << "\""
                  << ",\"dflash_gguf_path\":\"" << json_escape(b.dflash_gguf_path) << "\""
                  << ",\"total_size_gb\":" << b.total_size_gb
                  << ",\"suggested_tier\":\"" << tier << "\""
                  << ",\"profile\":" << json_stringify(model_profile_to_json(suggested))
                  << "}";
            }
            o << "]}";
            send_api_json(fd, 200, o.str());
            return true;
        }
        if (method == "GET" && path == "/api/cache/status") {
            if (standalone_memory_json) {
                send_api_json(fd, 200, standalone_memory_json());
            } else {
                send_api_json(fd, 200, "{\"mode\":\"hub\",\"models\":" + build_models_json() + "}");
            }
            return true;
        }
        if (method == "POST" && path == "/api/cache/prefix/clear") {
            bool ok = clear_prefix_cache_cb ? clear_prefix_cache_cb() : false;
            send_api_json(fd, 200, std::string("{\"ok\":") + (ok ? "true" : "false") + "}");
            return true;
        }
        if (method == "POST" && path == "/api/system/compact") {
            bool ok = orchestrator ? orchestrator->trigger_host_compaction() : false;
            send_api_json(fd, 200, std::string("{\"ok\":") + (ok ? "true" : "false") + "}");
            return true;
        }
        // --- Observability: ntfy / Webhook Alerting & W3C OTLP Traces ---
        if (method == "GET" && path == "/api/alerts/config") {
            send_api_json(fd, 200, obs.config_json());
            return true;
        }
        if (method == "PUT" && path == "/api/alerts/config") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (!obs.update_config_from_json(root)) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Invalid alert config JSON\"}}");
                return true;
            }
            send_api_json(fd, 200, obs.config_json());
            return true;
        }
        if (method == "GET" && path == "/api/alerts/history") {
            auto qp = parse_query_params(query);
            size_t lim = qp.count("limit") ? size_t(std::clamp(std::atoi(qp["limit"].c_str()), 1, 200)) : 50;
            send_api_json(fd, 200, obs.alerts_history_json(lim));
            return true;
        }
        if (method == "POST" && path == "/api/alerts/test") {
            if (!require_admin()) return true;
            auto ent = obs.trigger_alert("test", "info", "Helios Test Alert",
                                         "Test notification from Helios Control Plane.", /*force=*/true, /*sync=*/true);
            send_api_json(fd, 200, std::string("{\"ok\":") + (ent.delivered ? "true" : "false") +
                                   ",\"target\":\"" + json_escape(ent.target) +
                                   "\",\"error\":\"" + json_escape(ent.error) + "\"}");
            return true;
        }
        if (method == "GET" && path == "/api/traces") {
            auto qp = parse_query_params(query);
            size_t lim = qp.count("limit") ? size_t(std::clamp(std::atoi(qp["limit"].c_str()), 1, 500)) : 100;
            send_api_json(fd, 200, obs.traces_json(lim));
            return true;
        }
        // --- Hugging Face GGUF Model Puller ---
        if (method == "GET" && path == "/api/models/hf/search") {
            auto qp = parse_query_params(query);
            std::string qstr = qp.count("q") ? qp["q"] : "";
            int lim = qp.count("limit") ? std::atoi(qp["limit"].c_str()) : 15;
            send_api_json(fd, 200, puller.search_hf_json(qstr, lim));
            return true;
        }
        if (method == "GET" && path == "/api/models/hf/files") {
            auto qp = parse_query_params(query);
            std::string repo = qp.count("repo") ? qp["repo"] : "";
            send_api_json(fd, 200, puller.list_hf_files_json(repo));
            return true;
        }
        if (method == "GET" && path == "/api/models/pulls") {
            std::string mdir = orchestrator ? orchestrator->get_config().models_scan_dir : "/models";
            send_api_json(fd, 200, puller.jobs_json(mdir));
            return true;
        }
        if (method == "POST" && path == "/api/models/pull") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ || !root.has("repo_id") || !root.has("filename")) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Missing 'repo_id' or 'filename'\"}}");
                return true;
            }
            std::string repo = root.at("repo_id").str;
            std::string fn = root.at("filename").str;
            uint64_t exp_bytes = (root.has("size_bytes") && root.at("size_bytes").type == JsonVal::J_NUM)
                                     ? uint64_t(std::max(0.0, root.at("size_bytes").num)) : 0;
            bool auto_reg = !(root.has("auto_register") && root.at("auto_register").type == JsonVal::J_BOOL && !root.at("auto_register").b);
            std::string hf_tok = (root.has("hf_token") && root.at("hf_token").type == JsonVal::J_STR) ? root.at("hf_token").str : "";
            std::string mdir = (root.has("models_dir") && root.at("models_dir").type == JsonVal::J_STR && !root.at("models_dir").str.empty())
                                   ? root.at("models_dir").str
                                   : (orchestrator ? orchestrator->get_config().models_scan_dir : "/models");
            std::string err;
            std::string jid = puller.start_pull(repo, fn, mdir, exp_bytes, auto_reg, hf_tok, err);
            if (jid.empty()) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                return true;
            }
            send_api_json(fd, 202, "{\"ok\":true,\"job_id\":\"" + json_escape(jid) + "\"}");
            return true;
        }
        if (method == "POST" && path.rfind("/api/models/pulls/", 0) == 0 && path.size() > 25 &&
            path.compare(path.size() - 7, 7, "/cancel") == 0) {
            if (!require_admin()) return true;
            std::string jid = path.substr(18, path.size() - 18 - 7);
            bool ok = puller.cancel_pull(jid);
            send_api_json(fd, ok ? 200 : 404, std::string("{\"ok\":") + (ok ? "true" : "false") + "}");
            return true;
        }
        // --- Benchmark & Model Comparison Suite ---
        if (method == "GET" && path == "/api/bench/runs") {
            send_api_json(fd, 200, bench.runs_json());
            return true;
        }
        if (method == "POST" && path == "/api/bench/run") {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string model = (root.type == JsonVal::J_OBJ && root.has("model") && root.at("model").type == JsonVal::J_STR)
                                    ? root.at("model").str : "";
            if (model.empty() && orchestrator) model = orchestrator->find_ready_chat_model();
            if (model.empty()) model = standalone_model_id;
            if (model.empty()) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Missing 'model' to benchmark\"}}");
                return true;
            }
            std::string suite = (root.type == JsonVal::J_OBJ && root.has("suite") && root.at("suite").type == JsonVal::J_STR)
                                    ? root.at("suite").str : "quick";
            int max_tok = (root.type == JsonVal::J_OBJ && root.has("max_tokens") && root.at("max_tokens").type == JsonVal::J_NUM)
                              ? int(root.at("max_tokens").num) : 96;
            std::string auth_hdr;
            auto ait = headers_lower.find("authorization");
            if (ait != headers_lower.end()) auth_hdr = ait->second;
            else {
                auto cit = headers_lower.find("cookie");
                if (cit != headers_lower.end()) {
                    size_t sp = cit->second.find("helios_session=");
                    if (sp != std::string::npos) {
                        size_t se = cit->second.find(';', sp);
                        std::string st = cit->second.substr(sp + 15, se == std::string::npos ? std::string::npos : se - sp - 15);
                        if (!st.empty()) auth_hdr = "Bearer " + st;
                    }
                }
            }
            std::string rid = bench.start_run(model, suite, max_tok, auth_hdr);
            std::string run_json;
            if (bench.get_run_json(rid, run_json)) {
                send_api_json(fd, 202, run_json);
            } else {
                send_api_json(fd, 202, "{\"id\":\"" + json_escape(rid) + "\",\"status\":\"running\"}");
            }
            return true;
        }
        if (method == "DELETE" && path.rfind("/api/bench/runs/", 0) == 0 && path.size() > 16) {
            std::string rid = path.substr(16);
            bool ok = bench.delete_run(rid);
            send_api_json(fd, ok ? 200 : 404, std::string("{\"ok\":") + (ok ? "true" : "false") + "}");
            return true;
        }
        // --- Exact Deterministic Response Cache & Inspector ---
        if (method == "GET" && path == "/api/cache/config") {
            send_api_json(fd, 200, resp_cache.config_json());
            return true;
        }
        if (method == "PUT" && path == "/api/cache/config") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            if (!resp_cache.update_config_from_json(jp.parse())) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Invalid cache config JSON\"}}");
                return true;
            }
            send_api_json(fd, 200, resp_cache.config_json());
            return true;
        }
        if (method == "GET" && path == "/api/cache/entries") {
            send_api_json(fd, 200, resp_cache.entries_json());
            return true;
        }
        if (method == "POST" && path == "/api/cache/clear") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            JsonVal j = jp.parse();
            bool inc_pinned = (j.type == JsonVal::J_OBJ && j.has("include_pinned") && j.at("include_pinned").type == JsonVal::J_BOOL && j.at("include_pinned").b);
            size_t removed = resp_cache.clear(inc_pinned);
            send_api_json(fd, 200, "{\"ok\":true,\"removed\":" + std::to_string(removed) + "}");
            return true;
        }
        if (path.rfind("/api/cache/entries/", 0) == 0 && path.size() > 19) {
            std::string rest = path.substr(19);
            size_t sl = rest.find('/');
            std::string key = (sl == std::string::npos) ? rest : rest.substr(0, sl);
            std::string act = (sl == std::string::npos) ? "" : rest.substr(sl + 1);
            if (method == "POST" && act == "pin") {
                if (!require_admin()) return true;
                JsonParser jp{body, 0};
                JsonVal j = jp.parse();
                bool pin = !(j.type == JsonVal::J_OBJ && j.has("pinned") && j.at("pinned").type == JsonVal::J_BOOL && !j.at("pinned").b);
                bool ok = resp_cache.set_pin(key, pin);
                send_api_json(fd, ok ? 200 : 404, std::string("{\"ok\":") + (ok ? "true" : "false") + ",\"pinned\":" + (pin ? "true" : "false") + "}");
                return true;
            }
            if (method == "DELETE" && act.empty()) {
                if (!require_admin()) return true;
                bool ok = resp_cache.erase(key);
                send_api_json(fd, ok ? 200 : 404, std::string("{\"ok\":") + (ok ? "true" : "false") + "}");
                return true;
            }
        }
        // --- Ops Backup & Restore ---
        if (method == "GET" && path == "/api/ops/backup") {
            if (!require_admin()) return true;
            std::ostringstream o;
            o << "{\"version\":\"helios-backup-1\",\"exported_ms\":"
              << std::chrono::duration_cast<std::chrono::milliseconds>(
                     std::chrono::system_clock::now().time_since_epoch()).count()
              << ",\"alerts\":" << obs.config_json()
              << ",\"response_cache\":" << resp_cache.config_json()
              << ",\"benchmarks\":" << bench.runs_json();
            if (orchestrator) {
                o << ",\"hub_config\":" << json_stringify(hub_config_to_json(orchestrator->get_config()));
            }
            o << "}";
            send_api_json(fd, 200, o.str(), "Content-Disposition: attachment; filename=\"helios-backup.json\"\r\n");
            return true;
        }
        if (method == "POST" && path == "/api/ops/restore") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Invalid backup JSON\"}}");
                return true;
            }
            bool restored_alerts = false, restored_cache = false, restored_bench = false, restored_hub = false;
            std::string hub_err;
            if (root.has("alerts") && root.at("alerts").type == JsonVal::J_OBJ) {
                restored_alerts = obs.update_config_from_json(root.at("alerts"));
            }
            if (root.has("response_cache") && root.at("response_cache").type == JsonVal::J_OBJ) {
                restored_cache = resp_cache.update_config_from_json(root.at("response_cache"));
            }
            if (root.has("benchmarks") && root.at("benchmarks").type == JsonVal::J_OBJ) {
                bench.import_runs_from_json(root.at("benchmarks"));
                restored_bench = true;
            }
            if (orchestrator && root.has("hub_config") && root.at("hub_config").type == JsonVal::J_OBJ) {
                HubConfig nc;
                if (hub_config_from_json_str(json_stringify(root.at("hub_config")), nc, hub_err)) {
                    restored_hub = orchestrator->reload_config(nc, true, hub_err);
                }
            }
            std::ostringstream o;
            o << "{\"ok\":true,\"restored\":{\"alerts\":" << (restored_alerts ? "true" : "false")
              << ",\"response_cache\":" << (restored_cache ? "true" : "false")
              << ",\"benchmarks\":" << (restored_bench ? "true" : "false")
              << ",\"hub_config\":" << (restored_hub ? "true" : "false") << "}";
            if (!hub_err.empty()) o << ",\"hub_error\":\"" << json_escape(hub_err) << "\"";
            o << "}";
            send_api_json(fd, 200, o.str());
            return true;
        }

        // Hub-only management endpoints below
        if (!orchestrator) {
            if (path == "/api/config" && method == "GET") {
                HubConfig empty;
                send_api_json(fd, 200, "{\"hub_mode\":false,\"config\":" + json_stringify(hub_config_to_json(empty)) + "}");
                return true;
            }
            if (path == "/api/routes" && method == "GET") {
                send_api_json(fd, 200, "{\"hub_mode\":false,\"routes\":[],\"remote_pools\":[],\"models\":[]}");
                return true;
            }
            send_api_json(fd, 409, "{\"error\":{\"message\":\"Helios is running in single-model --serve mode. Start with --config <helios.json> to enable multi-model Hub orchestration.\"}}");
            return true;
        }

        if (method == "GET" && path == "/api/routes") {
            send_api_json(fd, 200, orchestrator->routes_and_pools_json());
            return true;
        }
        if (method == "PUT" && path == "/api/routes") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ || !root.has("routes") || root.at("routes").type != JsonVal::J_ARR) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Body must be a JSON object with a 'routes' array\"}}");
                return true;
            }
            std::vector<ModelRoute> routes;
            for (const auto& item : root.at("routes").arr) {
                if (item.type != JsonVal::J_OBJ) continue;
                ModelRoute r;
                if (item.has("name") && item.at("name").type == JsonVal::J_STR) r.name = trim_ws(item.at("name").str);
                if (item.has("strategy") && item.at("strategy").type == JsonVal::J_STR && !item.at("strategy").str.empty()) {
                    r.strategy = item.at("strategy").str;
                }
                if (item.has("targets") && item.at("targets").type == JsonVal::J_ARR) {
                    for (const auto& t : item.at("targets").arr) {
                        if (t.type == JsonVal::J_STR && !t.str.empty()) r.targets.push_back(trim_ws(t.str));
                    }
                }
                if (!r.name.empty() && !r.targets.empty()) routes.push_back(std::move(r));
            }
            std::string err;
            if (!orchestrator->update_routes(routes, true, err)) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                return true;
            }
            send_api_json(fd, 200, orchestrator->routes_and_pools_json());
            return true;
        }
        if (method == "POST" && path == "/api/routes/probe") {
            if (!require_admin()) return true;
            std::string mid;
            if (!body.empty() && body[0] == '{') {
                JsonParser jp{body, 0};
                JsonVal root = jp.parse();
                if (root.type == JsonVal::J_OBJ && root.has("model_id") && root.at("model_id").type == JsonVal::J_STR) {
                    mid = root.at("model_id").str;
                }
            }
            send_api_json(fd, 200, orchestrator->probe_remote_pools_json(mid));
            return true;
        }

        if (method == "GET" && path == "/api/config") {
            send_api_json(fd, 200, "{\"hub_mode\":true,\"config_path\":\"" + json_escape(orchestrator->config_path) +
                                   "\",\"config\":" + json_stringify(hub_config_to_json(orchestrator->get_config())) + "}");
            return true;
        }
        if (method == "PUT" && path == "/api/config") {
            if (!require_admin()) return true;
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Config body must be a JSON object\"}}");
                return true;
            }
            std::string cfg_raw = (root.has("config") && root.at("config").type == JsonVal::J_OBJ)
                                      ? json_stringify(root.at("config"))
                                      : body;
            HubConfig new_cfg;
            std::string err;
            if (!hub_config_from_json_str(cfg_raw, new_cfg, err)) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                return true;
            }
            if (!orchestrator->reload_config(new_cfg, true, err)) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                return true;
            }
            send_api_json(fd, 200, "{\"ok\":true,\"config\":" + json_stringify(hub_config_to_json(orchestrator->get_config())) + "}");
            return true;
        }
        if (method == "POST" && path == "/api/config/import-llama-swap") {
            if (!require_admin()) return true;
            std::string yaml_txt = body;
            bool apply = false;
            bool merge = true;
            if (!body.empty() && body[0] == '{') {
                JsonParser jp{body, 0};
                JsonVal root = jp.parse();
                if (root.type == JsonVal::J_OBJ) {
                    if (root.has("yaml") && root.at("yaml").type == JsonVal::J_STR) yaml_txt = root.at("yaml").str;
                    if (root.has("apply") && root.at("apply").type == JsonVal::J_BOOL) apply = root.at("apply").b;
                    if (root.has("merge") && root.at("merge").type == JsonVal::J_BOOL) merge = root.at("merge").b;
                }
            }
            HubConfig imp = import_llama_swap_yaml(yaml_txt);
            if (apply) {
                HubConfig target = merge ? orchestrator->get_config() : imp;
                if (merge) {
                    for (const auto& m : imp.models) {
                        if (!target.find_by_id_or_alias(m.id)) target.models.push_back(m);
                    }
                }
                std::string err;
                if (!orchestrator->reload_config(target, true, err)) {
                    send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                    return true;
                }
            }
            send_api_json(fd, 200, "{\"ok\":true,\"imported_count\":" + std::to_string(imp.models.size()) +
                                   ",\"config\":" + json_stringify(hub_config_to_json(imp)) + "}");
            return true;
        }
        if (method == "POST" && path == "/api/models/unload-all") {
            bool include_pinned = false;
            if (!body.empty()) {
                JsonParser jp{body, 0};
                JsonVal r = jp.parse();
                if (r.type == JsonVal::J_OBJ && r.has("include_pinned") && r.at("include_pinned").type == JsonVal::J_BOOL) {
                    include_pinned = r.at("include_pinned").b;
                }
            }
            int n = orchestrator->unload_all(include_pinned);
            send_api_json(fd, 200, "{\"ok\":true,\"unloaded\":" + std::to_string(n) + "}");
            return true;
        }

        // POST /api/models/{id}/{load|unload|pin}
        const std::string pref = "/api/models/";
        if (method == "POST" && path.rfind(pref, 0) == 0) {
            std::string rest = path.substr(pref.size());
            size_t sl = rest.rfind('/');
            if (sl != std::string::npos) {
                std::string id_or_alias = rest.substr(0, sl);
                std::string action = rest.substr(sl + 1);
                std::string id = orchestrator->resolve_model_id(id_or_alias);
                if (id.empty()) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"Model not found: " + json_escape(id_or_alias) + "\"}}");
                    return true;
                }
                if (action == "load") {
                    bool sync = false;
                    if (!body.empty()) {
                        JsonParser jp{body, 0};
                        JsonVal r = jp.parse();
                        if (r.type == JsonVal::J_OBJ && r.has("sync") && r.at("sync").type == JsonVal::J_BOOL) sync = r.at("sync").b;
                    }
                    if (sync) {
                        std::string err;
                        if (!orchestrator->ensure_loaded(id, err)) {
                            send_api_json(fd, 500, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                            return true;
                        }
                        send_api_json(fd, 200, "{\"ok\":true,\"id\":\"" + json_escape(id) + "\",\"state\":\"ready\"}");
                        return true;
                    }
                    std::thread([orch = orchestrator, id]() {
                        std::string err;
                        orch->ensure_loaded(id, err);
                    }).detach();
                    send_api_json(fd, 202, "{\"ok\":true,\"id\":\"" + json_escape(id) + "\",\"state\":\"loading\"}");
                    return true;
                }
                if (action == "unload") {
                    bool force = false;
                    if (!body.empty()) {
                        JsonParser jp{body, 0};
                        JsonVal r = jp.parse();
                        if (r.type == JsonVal::J_OBJ && r.has("force") && r.at("force").type == JsonVal::J_BOOL) force = r.at("force").b;
                    }
                    bool ok = orchestrator->unload_model(id, force);
                    send_api_json(fd, 200, std::string("{\"ok\":") + (ok ? "true" : "false") + ",\"id\":\"" + json_escape(id) + "\"}");
                    return true;
                }
                if (action == "pin") {
                    bool set_pin = false, pinned = false, set_ttl = false;
                    int ttl_s = 0;
                    if (!body.empty()) {
                        JsonParser jp{body, 0};
                        JsonVal r = jp.parse();
                        if (r.type == JsonVal::J_OBJ) {
                            if (r.has("pinned") && r.at("pinned").type == JsonVal::J_BOOL) { set_pin = true; pinned = r.at("pinned").b; }
                            if (r.has("ttl_seconds") && r.at("ttl_seconds").type == JsonVal::J_NUM) { set_ttl = true; ttl_s = int(r.at("ttl_seconds").num); }
                        }
                    }
                    bool ok = orchestrator->set_pin_and_ttl(id, set_pin, pinned, set_ttl, ttl_s);
                    send_api_json(fd, 200, std::string("{\"ok\":") + (ok ? "true" : "false") + ",\"id\":\"" + json_escape(id) + "\"}");
                    return true;
                }
            }
        }

        send_api_json(fd, 404, "{\"error\":{\"message\":\"Unknown /api endpoint\"}}");
        return true;
    }

    // Intercept /v1/* inference requests in Hub mode and route to managed models via zero-buffering proxy.
    // Returns true if the request was handled (proxied or error sent), false to fall through to local NPU/engine.
    bool maybe_proxy_v1(int fd,
                        const std::string& method,
                        const std::string& path,
                        const std::map<std::string, std::string>& headers_lower,
                        const std::string& body) {
        if (!orchestrator) return false;
        if (method != "POST") return false;
        if (path != "/v1/chat/completions" && path != "/chat/completions" &&
            path != "/v1/completions" && path != "/completions" &&
            path != "/v1/responses" && path != "/responses" &&
            path != "/v1/messages" && path != "/messages" &&
            path != "/v1/messages/count_tokens" && path != "/messages/count_tokens" &&
            path != "/v1/tokenize" && path != "/tokenize" &&
            path != "/v1/detokenize" && path != "/detokenize" &&
            path != "/v1/embeddings" && path != "/embeddings" &&
            path != "/v1/rerank" && path != "/rerank" &&
            path != "/v1/images/generations" && path != "/images/generations" &&
            path != "/v1/audio/speech" && path != "/audio/speech" &&
            path != "/v1/audio/transcriptions" && path != "/audio/transcriptions" &&
            path != "/api/chat" && path != "/api/generate" &&
            path != "/api/embed" && path != "/api/embeddings") {
            return false;
        }

        // Helper: resolve a GGUF header tokenizer for exact cold/hot counting without swapping GPU models
        auto resolve_gguf_tok = [&](const std::string& requested) -> std::pair<std::string, std::shared_ptr<const Qwen4Tokenizer>> {
            auto cfg = orchestrator->get_config();
            std::string target = requested;
            if (target.empty()) target = orchestrator->find_ready_chat_model();
            if (target.empty()) {
                for (const auto& m : cfg.models) { if (m.runner != "npu") { target = m.id; break; } }
            }
            std::string res_id = target.empty() ? "" : orchestrator->resolve_model_id(target);
            const auto* prof = res_id.empty() ? nullptr : cfg.find_by_id_or_alias(res_id);
            if (!prof) return {target, nullptr};
            std::string gp = GgufTokenizerCache::extract_gguf_path(prof->model_path, prof->command);
            return {prof->id, tok_cache.get_or_load(gp)};
        };

        // Fast-path /v1/tokenize & /v1/detokenize in Hub mode (loaded worker -> GGUF header cache -> estimate)
        if (path == "/v1/tokenize" || path == "/tokenize" || path == "/v1/detokenize" || path == "/detokenize") {
            bool is_detok = (path == "/v1/detokenize" || path == "/detokenize");
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ) {
                send_api_json(fd, 400, "{\"error\":{\"message\":\"Request body must be a JSON object\"}}");
                return true;
            }
            std::string req_m = (root.has("model") && root.at("model").type == JsonVal::J_STR) ? root.at("model").str : "";
            if (req_m.empty()) req_m = orchestrator->find_ready_chat_model();
            auto ready = req_m.empty() ? ModelOrchestrator::ReadyEndpoint{} : orchestrator->get_ready_endpoint(req_m);

            // 1. Loaded native helios worker -> forward directly to worker /v1/tokenize or /v1/detokenize
            if (ready.ready && ready.runner == "helios") {
                std::string url = "http://" + ready.host + ":" + std::to_string(ready.port) +
                                  (is_detok ? "/v1/detokenize" : "/v1/tokenize");
                auto r = http_request_simple("POST", url, body, 10000);
                if (r.ok) { send_api_json(fd, 200, r.body); return true; }
            }
            // 2. Loaded llama-server / command worker -> translate to /tokenize or /detokenize
            if (ready.ready && ready.runner == "command") {
                if (!is_detok) {
                    std::string text;
                    if (root.has("prompt") && root.at("prompt").type == JsonVal::J_STR) text = root.at("prompt").str;
                    else if (root.has("text") && root.at("text").type == JsonVal::J_STR) text = root.at("text").str;
                    else if (root.has("content") && root.at("content").type == JsonVal::J_STR) text = root.at("content").str;
                    else if (root.has("messages") && root.at("messages").type == JsonVal::J_ARR) {
                        text = format_qwen4_prompt(OpenAIServer::parse_chat_messages(root.at("messages")), false);
                    }
                    bool add_sp = !(root.has("add_special") && root.at("add_special").type == JsonVal::J_BOOL && !root.at("add_special").b);
                    std::string lbody = "{\"content\":\"" + json_escape(text) + "\",\"add_special\":" + (add_sp ? "true" : "false") + "}";
                    auto r = http_request_simple("POST", "http://" + ready.host + ":" + std::to_string(ready.port) + "/tokenize", lbody, 10000);
                    if (r.ok) {
                        JsonParser rjp{r.body, 0};
                        JsonVal rr = rjp.parse();
                        if (rr.type == JsonVal::J_OBJ && rr.has("tokens") && rr.at("tokens").type == JsonVal::J_ARR) {
                            std::ostringstream o;
                            o << "{\"model\":\"" << json_escape(ready.model_id) << "\",\"exact\":true,\"count\":"
                              << rr.at("tokens").arr.size() << ",\"tokens\":" << json_stringify(rr.at("tokens")) << "}";
                            send_api_json(fd, 200, o.str());
                            return true;
                        }
                    }
                } else {
                    auto r = http_request_simple("POST", "http://" + ready.host + ":" + std::to_string(ready.port) + "/detokenize", body, 10000);
                    if (r.ok) {
                        JsonParser rjp{r.body, 0};
                        JsonVal rr = rjp.parse();
                        std::string txt = (rr.type == JsonVal::J_OBJ && rr.has("content") && rr.at("content").type == JsonVal::J_STR)
                                              ? rr.at("content").str : "";
                        send_api_json(fd, 200, "{\"model\":\"" + json_escape(ready.model_id) + "\",\"exact\":true,\"text\":\"" + json_escape(txt) + "\"}");
                        return true;
                    }
                }
            }
            // 3. Cold GGUF header tokenizer cache (zero GPU weight loading!)
            auto [resolved_m, tok] = resolve_gguf_tok(req_m);
            if (!is_detok) {
                std::string text;
                if (root.has("prompt") && root.at("prompt").type == JsonVal::J_STR) text = root.at("prompt").str;
                else if (root.has("text") && root.at("text").type == JsonVal::J_STR) text = root.at("text").str;
                else if (root.has("content") && root.at("content").type == JsonVal::J_STR) text = root.at("content").str;
                else if (root.has("messages") && root.at("messages").type == JsonVal::J_ARR) {
                    text = format_qwen4_prompt(OpenAIServer::parse_chat_messages(root.at("messages")), false);
                }
                bool add_sp = !(root.has("add_special") && root.at("add_special").type == JsonVal::J_BOOL && !root.at("add_special").b);
                if (tok) {
                    auto ids = tok->encode(text, add_sp);
                    std::ostringstream o;
                    o << "{\"model\":\"" << json_escape(resolved_m) << "\",\"exact\":true,\"count\":" << ids.size() << ",\"tokens\":[";
                    for (size_t i = 0; i < ids.size(); ++i) { if (i) o << ","; o << ids[i]; }
                    o << "]}";
                    send_api_json(fd, 200, o.str());
                } else {
                    size_t approx = text.empty() ? 0 : std::max<size_t>(1, (text.size() * 10 + 36) / 37);
                    send_api_json(fd, 200, "{\"model\":\"" + json_escape(resolved_m.empty() ? req_m : resolved_m) +
                                           "\",\"exact\":false,\"approximate\":true,\"count\":" + std::to_string(approx) + ",\"tokens\":[]}");
                }
            } else {
                if (!root.has("tokens") || root.at("tokens").type != JsonVal::J_ARR) {
                    send_api_json(fd, 400, "{\"error\":{\"message\":\"Missing 'tokens' array\"}}");
                    return true;
                }
                if (!tok) {
                    send_api_json(fd, 503, "{\"error\":{\"message\":\"No local GGUF tokenizer available for detokenization\"}}");
                    return true;
                }
                std::string txt;
                for (const auto& t : root.at("tokens").arr) {
                    if (t.type == JsonVal::J_NUM) txt += tok->decode_token(int32_t(t.num));
                }
                send_api_json(fd, 200, "{\"model\":\"" + json_escape(resolved_m) + "\",\"exact\":true,\"text\":\"" + json_escape(txt) + "\"}");
            }
            return true;
        }

        // Fast-path Anthropic token counting in Hub mode (uses exact GGUF header tokenizer when available!)
        if (path == "/v1/messages/count_tokens" || path == "/messages/count_tokens") {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ || !root.has("messages")) {
                send_api_json(fd, 400, anthropic_error_json("invalid_request_error", "Missing 'messages' field"));
                return true;
            }
            std::string req_m = (root.has("model") && root.at("model").type == JsonVal::J_STR) ? root.at("model").str : "";
            auto [_, tok] = resolve_gguf_tok(req_m);
            std::function<int(const std::string&)> counter = nullptr;
            if (tok) counter = [tok](const std::string& s) { return int(tok->encode(s, true).size()); };
            int64_t toks = estimate_anthropic_input_tokens(root, counter);
            send_api_json(fd, 200, "{\"input_tokens\":" + std::to_string(toks) + "}");
            return true;
        }

        // Ollama /api/embed & /api/embeddings -> fall through to local NPU handler if targeting NPU embed model
        if (path == "/api/embed" || path == "/api/embeddings") {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string req_m = (root.type == JsonVal::J_OBJ && root.has("model") && root.at("model").type == JsonVal::J_STR)
                                    ? root.at("model").str : "qwen3-embedding-0.6b";
            std::string res_m = orchestrator->resolve_model_id(req_m);
            auto cfg_e = orchestrator->get_config();
            const auto* p_e = res_m.empty() ? nullptr : cfg_e.find_by_id_or_alias(res_m);
            if (!p_e || p_e->runner == "npu") return false; // let standalone/NPU Ollama handler serve it!
        }

        const bool is_ollama_chat = (path == "/api/chat" || path == "/api/generate");
        const bool is_ollama_gen  = (path == "/api/generate");
        const bool is_anthropic_msg = (path == "/v1/messages" || path == "/messages");

        // Extract "model" from JSON body OR multipart form-data (e.g. /v1/audio/transcriptions for phonon-2.5-en)
        std::string req_model;
        bool is_json_body = (!body.empty() && body[0] == '{');
        if (is_json_body) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type == JsonVal::J_OBJ && root.has("model") && root.at("model").type == JsonVal::J_STR) {
                req_model = root.at("model").str;
            }
        } else if (path == "/v1/audio/transcriptions" || path == "/audio/transcriptions") {
            req_model = OpenAIServer::extract_multipart_field(body, "model");
        }
        // If no model specified on chat/completions/messages/ollama, default to currently loaded or first configured model
        if (req_model.empty() && (path == "/v1/chat/completions" || path == "/chat/completions" ||
                                  path == "/v1/completions" || path == "/completions" ||
                                  path == "/v1/responses" || path == "/responses" ||
                                  is_anthropic_msg || is_ollama_chat)) {
            req_model = orchestrator->find_ready_chat_model();
            if (req_model.empty()) {
                auto cfg = orchestrator->get_config();
                for (const auto& m : cfg.models) {
                    if (m.runner != "npu") { req_model = m.id; break; }
                }
            }
        }
        if (req_model.empty()) return false;

        // Exact Deterministic Response Cache lookup (serves instantly before waking/swapping GPU workers!)
        std::string rcache_key, rcache_model, rcache_preview;
        bool rcache_eligible = resp_cache.compute_cache_key(path, body, headers_lower, rcache_key, rcache_model, rcache_preview);
        if (rcache_eligible) {
            std::string cached_resp;
            int cached_status = 200;
            if (resp_cache.lookup(rcache_key, cached_resp, cached_status)) {
                send_api_json(fd, cached_status, cached_resp, "X-Helios-Cache: HIT\r\n");
                metrics.record_http_request(req_model, path, cached_status, "cache", 0.1, 0.1, 0, 0);
                TraceSpan sp;
                auto tpit = headers_lower.find("traceparent");
                if (tpit != headers_lower.end()) parse_w3c_traceparent(tpit->second, sp.trace_id, sp.parent_span_id);
                sp.name = method + " " + path + " [cache-hit]";
                sp.endpoint = path;
                sp.model = req_model;
                sp.remote_node = "response-cache";
                sp.http_status = cached_status;
                sp.duration_ms = 0.1;
                obs.record_span(std::move(sp));
                return true;
            }
        }

        std::string resolved = orchestrator->resolve_model_id(req_model);
        if (resolved.empty()) {
            // Let local NPU or Mirage handle it if not in orchestrator config; otherwise if it's chat/completions return 404
            if (npu_model_ids_provider) {
                for (const auto& nid : npu_model_ids_provider()) {
                    if (nid == req_model) return false;
                }
            }
            if (path == "/v1/chat/completions" || path == "/chat/completions" ||
                path == "/v1/completions" || path == "/completions" ||
                path == "/v1/responses" || path == "/responses" ||
                is_anthropic_msg || is_ollama_chat) {
                std::string err = is_anthropic_msg
                    ? anthropic_error_json("not_found_error", "Model '" + req_model + "' not configured in Helios Hub")
                    : ("{\"error\":{\"type\":\"model_not_found\",\"message\":\"Model '" + json_escape(req_model) + "' not configured in Helios Hub\"}}");
                send_api_json(fd, 404, err);
                return true;
            }
            return false;
        }

        // Check if this managed profile is an in-process NPU model -> fall through to local NPU handler
        auto cfg = orchestrator->get_config();
        const auto* prof = cfg.find_by_id_or_alias(resolved);
        if (prof && prof->runner == "npu") return false;

        // Acquire upstream (auto-loads + smart eviction + coalescing)
        auto caller_id = auth.resolve_request_identity(headers_lower);
        auto auth_st   = auth.get_settings();
        AuditLogEntry audit_entry;
        audit_entry.ts_ms        = now_epoch_ms();
        audit_entry.user_id      = caller_id.user_id;
        audit_entry.username     = caller_id.username.empty() ? "anonymous" : caller_id.username;
        audit_entry.token_id     = caller_id.token_id;
        audit_entry.token_name   = caller_id.token_name;
        audit_entry.token_prefix = caller_id.token_prefix;
        audit_entry.model        = resolved;
        auto cip_it = headers_lower.find("x-helios-client-ip");
        if (cip_it != headers_lower.end()) audit_entry.client_ip = cip_it->second;
        extract_request_audit_fields(path, body, auth_st.log_max_body_chars, audit_entry);

        // Ollama /api/chat and /api/generate in Hub mode -> translate to upstream OpenAI /v1/chat/completions
        if (is_ollama_chat) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string oai_body, perr;
            bool want_stream = true;
            std::string upstream_model = (prof && !prof->use_model_name.empty()) ? prof->use_model_name : resolved;
            if (!ollama_request_to_openai_json(root, is_ollama_gen, upstream_model, oai_body, want_stream, perr)) {
                send_api_json(fd, 400, "{\"error\":\"" + json_escape(perr) + "\"}");
                return true;
            }
            auto lease = orchestrator->acquire(req_model);
            if (!lease.ok) {
                audit_entry.status = 503;
                audit_entry.error_message = lease.error;
                if (auth_st.log_prompts) audit.append(std::move(audit_entry));
                send_api_json(fd, 503, "{\"error\":\"" + json_escape(lease.error) + "\"}");
                return true;
            }
            auto t0 = std::chrono::steady_clock::now();
            std::string req_id_hdr;
            auto xrid = headers_lower.find("x-request-id");
            if (xrid != headers_lower.end() && !xrid->second.empty()) req_id_hdr = "X-Request-Id: " + xrid->second + "\r\n";

            if (want_stream) {
                OpenAIToOllamaNdjsonTranslator tr(
                    req_model, is_ollama_gen,
                    [fd](const std::string& frame) -> bool { return OpenAIServer::send_str(fd, frame); },
                    req_id_hdr);
                bool ok = http_proxy_consume(
                    fd, lease.host, lease.port, "POST", "/v1/chat/completions",
                    headers_lower, oai_body,
                    [&](const char* data, size_t len) -> bool { tr.feed(data, len); return !tr.broken; });
                orchestrator->release(lease.model_id);
                tr.finish();
                audit_entry.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                if (!ok) {
                    audit_entry.status = 502;
                    audit_entry.error_message = "Upstream proxy error";
                    send_api_json(fd, 502, "{\"error\":\"Upstream proxy error\"}", req_id_hdr);
                } else {
                    audit_entry.status = tr.http_status;
                    audit_entry.prompt_tokens = tr.prompt_tokens;
                    audit_entry.completion_tokens = tr.completion_tokens;
                    audit_entry.total_tokens = tr.prompt_tokens + tr.completion_tokens;
                    audit_entry.response_content = truncate_utf8_safe(tr.resp_content, size_t(auth_st.log_max_body_chars));
                    audit_entry.response_reasoning = truncate_utf8_safe(tr.resp_reasoning, size_t(auth_st.log_max_body_chars));
                }
            } else {
                std::string raw_resp;
                bool ok = http_proxy_consume(
                    fd, lease.host, lease.port, "POST", "/v1/chat/completions",
                    headers_lower, oai_body,
                    [&](const char* data, size_t len) -> bool {
                        if (raw_resp.size() < 16ULL * 1024ULL * 1024ULL) raw_resp.append(data, len);
                        return true;
                    });
                orchestrator->release(lease.model_id);
                audit_entry.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                int64_t dur_ns = int64_t(audit_entry.duration_ms * 1e6);
                if (!ok) {
                    audit_entry.status = 502;
                    send_api_json(fd, 502, "{\"error\":\"Upstream proxy error\"}", req_id_hdr);
                } else {
                    size_t sep = raw_resp.find("\r\n\r\n");
                    std::string up_body = (sep != std::string::npos) ? raw_resp.substr(sep + 4) : raw_resp;
                    JsonParser rjp{up_body, 0};
                    JsonVal rj = rjp.parse();
                    std::string c_txt, r_txt, fin = "stop";
                    int64_t pt = 0, ct = 0;
                    if (rj.type == JsonVal::J_OBJ && rj.has("choices") && !rj.at("choices").arr.empty()) {
                        const auto& ch = rj.at("choices").arr[0];
                        if (ch.has("finish_reason") && ch.at("finish_reason").type == JsonVal::J_STR) fin = ch.at("finish_reason").str;
                        if (ch.has("message") && ch.at("message").type == JsonVal::J_OBJ) {
                            const auto& m = ch.at("message");
                            if (m.has("content") && m.at("content").type == JsonVal::J_STR) c_txt = m.at("content").str;
                            if (m.has("reasoning_content") && m.at("reasoning_content").type == JsonVal::J_STR) r_txt = m.at("reasoning_content").str;
                        }
                    }
                    if (rj.type == JsonVal::J_OBJ && rj.has("usage") && rj.at("usage").type == JsonVal::J_OBJ) {
                        if (rj.at("usage").has("prompt_tokens")) pt = int64_t(rj.at("usage").at("prompt_tokens").num);
                        if (rj.at("usage").has("completion_tokens")) ct = int64_t(rj.at("usage").at("completion_tokens").num);
                    }
                    send_api_json(fd, 200, build_ollama_chunk_json(req_model, is_ollama_gen, c_txt, r_txt, true, fin, pt, ct, dur_ns), req_id_hdr);
                    audit_entry.status = 200;
                    audit_entry.prompt_tokens = pt;
                    audit_entry.completion_tokens = ct;
                    audit_entry.total_tokens = pt + ct;
                    audit_entry.response_content = truncate_utf8_safe(c_txt, size_t(auth_st.log_max_body_chars));
                    audit_entry.response_reasoning = truncate_utf8_safe(r_txt, size_t(auth_st.log_max_body_chars));
                }
            }
            auth.record_usage(caller_id, audit_entry.prompt_tokens, audit_entry.completion_tokens);
            metrics.record_http_request(audit_entry.model, path, audit_entry.status, caller_id.username,
                                        audit_entry.duration_ms, 0.0, audit_entry.prompt_tokens, audit_entry.completion_tokens);
            if (auth_st.log_prompts) audit.append(std::move(audit_entry));
            return true;
        }

        // If /v1/messages targets a non-helios runner (e.g. llama-server / external), translate Anthropic <-> OpenAI seamlessly!
        if (is_anthropic_msg && (!prof || prof->runner != "helios")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string oai_body, parse_err;
            bool want_stream = false;
            std::string upstream_model = (prof && !prof->use_model_name.empty()) ? prof->use_model_name : resolved;
            if (!anthropic_request_to_openai_json(root, upstream_model, oai_body, want_stream, parse_err)) {
                send_api_json(fd, 400, anthropic_error_json("invalid_request_error", parse_err));
                return true;
            }
            if (prof && (!prof->strip_params.empty() || !prof->override_params.empty())) {
                JsonParser ojp{oai_body, 0};
                JsonVal oroot = ojp.parse();
                if (oroot.type == JsonVal::J_OBJ) {
                    for (const auto& k : prof->strip_params) oroot.obj.erase(k);
                    for (const auto& kv : prof->override_params) oroot.obj[kv.first] = kv.second;
                    oai_body = json_stringify(oroot);
                }
            }

            auto lease = orchestrator->acquire(req_model);
            if (!lease.ok) {
                audit_entry.status = 503;
                audit_entry.error_message = lease.error;
                if (auth_st.log_prompts) audit.append(std::move(audit_entry));
                send_api_json(fd, 503, anthropic_error_json("overloaded_error", lease.error));
                return true;
            }

            auto t0 = std::chrono::steady_clock::now();
            std::string msg_id = "msg_" + std::to_string(now_epoch_ms());
            std::string req_id_hdr;
            auto xrid = headers_lower.find("x-request-id");
            if (xrid != headers_lower.end() && !xrid->second.empty()) {
                req_id_hdr = "X-Request-Id: " + xrid->second + "\r\n";
            }

            if (want_stream) {
                OpenAIToAnthropicSseTranslator tr(
                    msg_id, req_model,
                    [fd](const std::string& frame) -> bool { return OpenAIServer::send_str(fd, frame); },
                    req_id_hdr);
                bool ok = http_proxy_consume(
                    fd, lease.host, lease.port, "POST", "/v1/chat/completions",
                    headers_lower, oai_body,
                    [&](const char* data, size_t len) -> bool {
                        tr.feed(data, len);
                        return !tr.writer.broken;
                    });
                orchestrator->release(lease.model_id);
                tr.finish();

                if (!ok) {
                    audit_entry.status = 502;
                    audit_entry.error_message = "Failed to proxy request to worker for '" + lease.model_id + "'";
                    send_api_json(fd, 502, anthropic_error_json("api_error", audit_entry.error_message), req_id_hdr);
                } else if (tr.http_status != 200 || !tr.is_sse) {
                    audit_entry.status = tr.http_status;
                    audit_entry.error_message = tr.raw_error_body.empty() ? "Upstream worker error" : tr.raw_error_body;
                    send_api_json(fd, tr.http_status >= 400 ? tr.http_status : 502,
                                  anthropic_error_json("api_error", audit_entry.error_message), req_id_hdr);
                } else {
                    audit_entry.status = 200;
                    audit_entry.prompt_tokens = tr.prompt_tokens;
                    audit_entry.completion_tokens = tr.completion_tokens;
                    audit_entry.total_tokens = tr.prompt_tokens + tr.completion_tokens;
                    audit_entry.cached_tokens = tr.cached_tokens;
                    audit_entry.response_content = truncate_utf8_safe(tr.resp_content, size_t(auth_st.log_max_body_chars));
                    audit_entry.response_reasoning = truncate_utf8_safe(tr.resp_reasoning, size_t(auth_st.log_max_body_chars));
                }
                audit_entry.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            } else {
                std::string raw_resp;
                bool ok = http_proxy_consume(
                    fd, lease.host, lease.port, "POST", "/v1/chat/completions",
                    headers_lower, oai_body,
                    [&](const char* data, size_t len) -> bool {
                        if (raw_resp.size() < 16ULL * 1024ULL * 1024ULL) raw_resp.append(data, len);
                        return true;
                    });
                orchestrator->release(lease.model_id);
                audit_entry.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();

                if (!ok) {
                    audit_entry.status = 502;
                    audit_entry.error_message = "Failed to proxy request to worker for '" + lease.model_id + "'";
                    send_api_json(fd, 502, anthropic_error_json("api_error", audit_entry.error_message), req_id_hdr);
                } else {
                    size_t sep = raw_resp.find("\r\n\r\n");
                    int up_status = 200;
                    std::string up_body;
                    if (sep != std::string::npos) {
                        std::string hdrs = raw_resp.substr(0, sep);
                        size_t sp1 = hdrs.find(' ');
                        if (sp1 != std::string::npos) {
                            try { up_status = std::stoi(hdrs.substr(sp1 + 1)); } catch (...) { up_status = 200; }
                        }
                        up_body = raw_resp.substr(sep + 4);
                        std::string low_h = to_lower_copy(hdrs);
                        if (low_h.find("transfer-encoding:") != std::string::npos && low_h.find("chunked") != std::string::npos) {
                            // Decode chunked non-streaming body
                            std::string dec;
                            size_t p = 0;
                            while (p < up_body.size()) {
                                size_t crlf = up_body.find("\r\n", p);
                                if (crlf == std::string::npos) break;
                                size_t csz = 0;
                                try { csz = std::stoull(up_body.substr(p, crlf - p), nullptr, 16); } catch (...) { break; }
                                if (csz == 0) break;
                                p = crlf + 2;
                                if (p + csz > up_body.size()) break;
                                dec.append(up_body, p, csz);
                                p += csz + 2;
                            }
                            up_body = std::move(dec);
                        }
                    }
                    std::string anth_out, c_txt, r_txt;
                    int64_t pt = 0, ct = 0, cached = 0;
                    if (up_status == 200 &&
                        openai_response_to_anthropic_json(up_body, req_model, anth_out, pt, ct, cached, c_txt, r_txt)) {
                        send_api_json(fd, 200, anth_out, req_id_hdr);
                        audit_entry.status = 200;
                        audit_entry.prompt_tokens = pt;
                        audit_entry.completion_tokens = ct;
                        audit_entry.total_tokens = pt + ct;
                        audit_entry.cached_tokens = cached;
                        audit_entry.response_content = truncate_utf8_safe(c_txt, size_t(auth_st.log_max_body_chars));
                        audit_entry.response_reasoning = truncate_utf8_safe(r_txt, size_t(auth_st.log_max_body_chars));
                    } else {
                        int err_code = (up_status >= 400) ? up_status : 502;
                        audit_entry.status = err_code;
                        audit_entry.error_message = up_body.empty() ? "Upstream worker error" : truncate_utf8_safe(up_body, 512);
                        send_api_json(fd, err_code,
                                      anth_out.empty() ? anthropic_error_json("api_error", audit_entry.error_message) : anth_out,
                                      req_id_hdr);
                    }
                }
            }
            auth.record_usage(caller_id, audit_entry.prompt_tokens, audit_entry.completion_tokens);
            metrics.record_http_request(audit_entry.model, path, audit_entry.status, caller_id.username,
                                        audit_entry.duration_ms, audit_entry.ttft_ms,
                                        audit_entry.prompt_tokens, audit_entry.completion_tokens);
            if (auth_st.log_prompts) audit.append(std::move(audit_entry));
            return true;
        }

        // Apply optional request rewrites (use_model_name / strip_params / override_params)
        std::string fwd_body = body;
        if (prof && (!prof->use_model_name.empty() || !prof->strip_params.empty() || !prof->override_params.empty())) {
            if (is_json_body) {
                JsonParser jp{body, 0};
                JsonVal root = jp.parse();
                if (root.type == JsonVal::J_OBJ) {
                    if (!prof->use_model_name.empty()) {
                        JsonVal mv; mv.type = JsonVal::J_STR; mv.str = prof->use_model_name;
                        root.obj["model"] = std::move(mv);
                    }
                    for (const auto& k : prof->strip_params) root.obj.erase(k);
                    for (const auto& kv : prof->override_params) root.obj[kv.first] = kv.second;
                    fwd_body = json_stringify(root);
                }
            } else if (!prof->use_model_name.empty() && !req_model.empty() && req_model != prof->use_model_name) {
                // Rewrite multipart model field value in place
                size_t p = fwd_body.find("name=\"model\"");
                if (p != std::string::npos) {
                    size_t sep = fwd_body.find("\r\n\r\n", p);
                    if (sep != std::string::npos) {
                        size_t val_pos = fwd_body.find(req_model, sep + 4);
                        if (val_pos != std::string::npos && val_pos < sep + 64) {
                            fwd_body.replace(val_pos, req_model.size(), prof->use_model_name);
                        }
                    }
                }
            }
        }

        auto lease = orchestrator->acquire(req_model);
        if (!lease.ok) {
            audit_entry.status = 503;
            audit_entry.error_message = lease.error;
            if (auth_st.log_prompts) audit.append(std::move(audit_entry));
            send_api_json(fd, 503, is_anthropic_msg
                ? anthropic_error_json("overloaded_error", lease.error)
                : ("{\"error\":{\"type\":\"model_load_failed\",\"message\":\"" + json_escape(lease.error) + "\"}}"));
            return true;
        }

        HttpResponseTap tap(size_t(auth_st.log_max_body_chars));
        std::string rcache_raw;
        bool ok = http_proxy_stream(
            fd, lease.host, lease.port, method, path, headers_lower, fwd_body,
            5000, 600000,
            [&](const char* data, size_t len) {
                tap.feed(data, len);
                if (rcache_eligible && rcache_raw.size() < 600000ULL) {
                    rcache_raw.append(data, len);
                }
            });
        orchestrator->release(lease.model_id);

        tap.apply_to(audit_entry);
        if (ok && rcache_eligible && audit_entry.status == 200 && !rcache_raw.empty()) {
            size_t sep = rcache_raw.find("\r\n\r\n");
            if (sep != std::string::npos) {
                std::string hdrs = to_lower_copy(rcache_raw.substr(0, sep));
                std::string up_body = rcache_raw.substr(sep + 4);
                if (hdrs.find("transfer-encoding:") != std::string::npos && hdrs.find("chunked") != std::string::npos) {
                    std::string dec;
                    size_t p = 0;
                    while (p < up_body.size()) {
                        size_t crlf = up_body.find("\r\n", p);
                        if (crlf == std::string::npos) break;
                        size_t csz = 0;
                        try { csz = std::stoull(up_body.substr(p, crlf - p), nullptr, 16); } catch (...) { break; }
                        if (csz == 0) break;
                        p = crlf + 2;
                        if (p + csz > up_body.size()) break;
                        dec.append(up_body, p, csz);
                        p += csz + 2;
                    }
                    up_body = std::move(dec);
                }
                if (!up_body.empty() && up_body[0] == '{') {
                    resp_cache.store(rcache_key, rcache_model.empty() ? lease.model_id : rcache_model,
                                     path, rcache_preview, 200, up_body);
                }
            }
        }
        if (!ok) {
            if (prof && prof->runner == "proxy") {
                orchestrator->mark_remote_node_unhealthy(lease.host, lease.port);
                obs.trigger_alert("failover", "warn", "Helios Remote Node Unhealthy",
                                  "Proxy node " + lease.host + ":" + std::to_string(lease.port) + " failed for model " + lease.model_id);
            } else {
                obs.trigger_alert("worker_crash", "critical", "Helios Worker Proxy Failure",
                                  "Worker failed to respond for model '" + lease.model_id + "' on " + path);
            }
            audit_entry.status = 502;
            if (audit_entry.error_message.empty()) {
                audit_entry.error_message = "Failed to proxy request to worker for '" + lease.model_id + "'";
            }
            send_api_json(fd, 502, is_anthropic_msg
                ? anthropic_error_json("api_error", audit_entry.error_message)
                : ("{\"error\":{\"type\":\"upstream_error\",\"message\":\"Failed to proxy request to worker for '" + json_escape(lease.model_id) + "'\"}}"));
        } else if (lease.used_fallback) {
            obs.trigger_alert("failover", "warn", "Helios Route Failover Triggered",
                              "Request for '" + req_model + "' failed over to '" + lease.model_id + "'");
        }
        auth.record_usage(caller_id, audit_entry.prompt_tokens, audit_entry.completion_tokens);
        metrics.record_http_request(audit_entry.model, path, audit_entry.status, caller_id.username,
                                    audit_entry.duration_ms, audit_entry.ttft_ms,
                                    audit_entry.prompt_tokens, audit_entry.completion_tokens);
        {
            TraceSpan sp;
            auto tpit = headers_lower.find("traceparent");
            if (tpit != headers_lower.end()) parse_w3c_traceparent(tpit->second, sp.trace_id, sp.parent_span_id);
            sp.name = method + " " + path;
            sp.endpoint = path;
            sp.model = lease.model_id;
            sp.user = caller_id.username.empty() ? "anonymous" : caller_id.username;
            sp.remote_node = lease.host + ":" + std::to_string(lease.port);
            sp.http_status = audit_entry.status;
            sp.fallback_used = lease.used_fallback;
            sp.duration_ms = audit_entry.duration_ms;
            sp.ttft_ms = audit_entry.ttft_ms;
            sp.prompt_tokens = audit_entry.prompt_tokens;
            sp.completion_tokens = audit_entry.completion_tokens;
            obs.record_span(std::move(sp));
        }
        if (auth_st.log_prompts) {
            audit.append(std::move(audit_entry));
        }
        return true;
    }

    // Serve static Web UI assets (live --ui-dir override OR embedded gzipped src/web_assets.hpp) with SPA fallback.
    bool serve_ui(int fd,
                  const std::string& method,
                  const std::string& path,
                  const std::map<std::string, std::string>& headers_lower) {
        if (method != "GET" && method != "HEAD") return false;
        if (path == "/openapi.json") {
            std::string spec = build_openapi_31_json();
            OpenAIServer::send_response(fd, 200, "application/json; charset=utf-8", method == "HEAD" ? "" : spec, false);
            return true;
        }
        if (path == "/docs" || path == "/docs/") {
            std::string html = build_interactive_docs_html();
            OpenAIServer::send_response(fd, 200, "text/html; charset=utf-8", method == "HEAD" ? "" : html, false);
            return true;
        }
        if (path.rfind("/api/", 0) == 0 || path.rfind("/v1/", 0) == 0) return false;
        if (path.find("..") != std::string::npos) return false;

        std::string lookup = (path == "/" || path.empty()) ? "/index.html" : path;
        bool has_ext = false;
        {
            size_t slash = lookup.rfind('/');
            size_t dot = lookup.rfind('.');
            has_ext = (dot != std::string::npos && (slash == std::string::npos || dot > slash));
        }

        // 1. Live --ui-dir disk override (great for Vite dev/preview iteration)
        if (!ui_dir.empty()) {
            namespace fs = std::filesystem;
            std::error_code ec;
            fs::path target = fs::path(ui_dir) / lookup.substr(1);
            if (!fs::is_regular_file(target, ec) && !has_ext) {
                target = fs::path(ui_dir) / "index.html";
                lookup = "/index.html";
            }
            if (fs::is_regular_file(target, ec)) {
                std::ifstream ifs(target, std::ios::binary);
                std::string data((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
                std::ostringstream hdr;
                hdr << "HTTP/1.1 200 OK\r\n"
                    << "Content-Type: " << guess_mime_type(lookup) << "\r\n"
                    << "Cache-Control: no-cache\r\n"
                    << "Content-Length: " << data.size() << "\r\n"
                    << "Connection: close\r\n\r\n";
                std::string hs = hdr.str();
                OpenAIServer::send_str(fd, hs);
                if (method != "HEAD" && !data.empty()) {
                    send_all_raw(fd, reinterpret_cast<const uint8_t*>(data.data()), data.size());
                }
                return true;
            }
            return false;
        }

        // 2. Embedded asset bundle from src/web_assets.hpp
        const EmbeddedWebAsset* asset = find_embedded_web_asset(lookup.c_str());
        if (!asset && !has_ext) {
            asset = find_embedded_web_asset("/index.html");
        }
        if (!asset) return false;

        auto inm = headers_lower.find("if-none-match");
        if (inm != headers_lower.end() && asset->etag && inm->second == asset->etag) {
            std::string r = "HTTP/1.1 304 Not Modified\r\nETag: " + std::string(asset->etag) + "\r\nConnection: close\r\n\r\n";
            OpenAIServer::send_str(fd, r);
            return true;
        }

        bool is_hashed_asset = (std::strncmp(asset->path, "/assets/", 8) == 0);
        std::ostringstream hdr;
        hdr << "HTTP/1.1 200 OK\r\n"
            << "Content-Type: " << asset->mime << "\r\n"
            << "ETag: " << asset->etag << "\r\n"
            << "Cache-Control: " << (is_hashed_asset ? "public, max-age=31536000, immutable" : "no-cache") << "\r\n";
        if (asset->gzipped) {
            hdr << "Content-Encoding: gzip\r\n"
                << "Vary: Accept-Encoding\r\n";
        }
        hdr << "Content-Length: " << asset->size << "\r\n"
            << "Connection: close\r\n\r\n";
        OpenAIServer::send_str(fd, hdr.str());
        if (method != "HEAD" && asset->size > 0) {
            send_all_raw(fd, asset->data, asset->size);
        }
        return true;
    }

private:
    std::atomic<uint64_t> state_epoch_{0};
    std::mutex            sse_mu_;
    std::condition_variable sse_cv_;

    static void send_all_raw(int fd, const uint8_t* ptr, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, ptr + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) return;
            sent += size_t(n);
        }
    }

    static void send_api_json(int fd, int code, const std::string& body, const std::string& extra_headers = "") {
        const char* reason = (code == 200) ? "OK" : (code == 202) ? "Accepted" : (code == 400) ? "Bad Request" :
                             (code == 401) ? "Unauthorized" : (code == 403) ? "Forbidden" :
                             (code == 404) ? "Not Found" : (code == 409) ? "Conflict" :
                             (code == 429) ? "Too Many Requests" :
                             (code == 502) ? "Bad Gateway" : (code == 503) ? "Service Unavailable" : "Internal Server Error";
        std::ostringstream o;
        o << "HTTP/1.1 " << code << " " << reason << "\r\n"
          << "Content-Type: application/json\r\n"
          << "Access-Control-Allow-Origin: *\r\n"
          << "Access-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, OPTIONS\r\n"
          << "Access-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key, anthropic-version, anthropic-beta, X-Request-Id\r\n"
          << "Access-Control-Expose-Headers: X-Request-Id, Retry-After, X-RateLimit-Limit-Requests, X-RateLimit-Remaining-Requests, X-RateLimit-Limit-Tokens, X-RateLimit-Remaining-Tokens\r\n"
          << "Cache-Control: no-store\r\n"
          << extra_headers
          << "Content-Length: " << body.size() << "\r\n"
          << "Connection: close\r\n\r\n"
          << body;
        OpenAIServer::send_str(fd, o.str());
    }

    static void send_download(int fd, const std::string& mime, const std::string& filename, const std::string& data) {
        std::ostringstream o;
        o << "HTTP/1.1 200 OK\r\n"
          << "Content-Type: " << mime << "\r\n"
          << "Content-Disposition: attachment; filename=\"" << filename << "\"\r\n"
          << "Cache-Control: no-store\r\n"
          << "Content-Length: " << data.size() << "\r\n"
          << "Connection: close\r\n\r\n";
        OpenAIServer::send_str(fd, o.str());
        if (!data.empty()) {
            send_all_raw(fd, reinterpret_cast<const uint8_t*>(data.data()), data.size());
        }
    }

    static std::string log_entry_to_json(const LogEntry& e) {
        std::ostringstream o;
        o << "{\"seq\":" << e.seq
          << ",\"ts_ms\":" << e.ts_ms
          << ",\"source\":\"" << json_escape(e.source) << "\""
          << ",\"level\":\"" << json_escape(e.level) << "\""
          << ",\"line\":\"" << json_escape(e.line) << "\"}";
        return o.str();
    }

    void handle_sse_events(int fd) {
        std::string hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Access-Control-Allow-Origin: *\r\n"
            "X-Accel-Buffering: no\r\n"
            "Connection: close\r\n\r\n";
        if (!OpenAIServer::send_str(fd, hdr)) return;

        auto send_ev = [&](const char* ev_name, const std::string& payload) -> bool {
            std::string frame = std::string("event: ") + ev_name + "\ndata: " + payload + "\n\n";
            return OpenAIServer::send_str(fd, frame);
        };

        // Initial snapshot immediately
        uint64_t last_epoch = state_epoch_.load(std::memory_order_relaxed);
        if (!send_ev("system", build_system_json())) return;
        if (!send_ev("models", build_models_json())) return;

        // Subscribe to live log stream
        std::mutex qmu;
        std::deque<LogEntry> log_q;
        uint64_t lid = active_logs().add_listener([&](const LogEntry& e) {
            std::lock_guard<std::mutex> lk(qmu);
            if (log_q.size() < 256) log_q.push_back(e);
        });

        auto last_tick = std::chrono::steady_clock::now();
        while (!socket_is_disconnected(fd)) {
            std::this_thread::sleep_for(std::chrono::milliseconds(150));
            if (socket_is_disconnected(fd)) break;

            // Flush any queued logs immediately
            std::deque<LogEntry> batch;
            {
                std::lock_guard<std::mutex> lk(qmu);
                batch.swap(log_q);
            }
            bool broken = false;
            for (const auto& le : batch) {
                if (!send_ev("log", log_entry_to_json(le))) { broken = true; break; }
            }
            if (broken) break;

            // Push models update immediately on state transitions
            uint64_t cur_epoch = state_epoch_.load(std::memory_order_relaxed);
            if (cur_epoch != last_epoch) {
                last_epoch = cur_epoch;
                if (!send_ev("models", build_models_json())) break;
            }

            // Periodic 1 Hz telemetry + models heartbeat
            auto now = std::chrono::steady_clock::now();
            if (std::chrono::duration_cast<std::chrono::milliseconds>(now - last_tick).count() >= 1000) {
                last_tick = now;
                if (!send_ev("system", build_system_json())) break;
                if (!send_ev("models", build_models_json())) break;
            }
        }
        active_logs().remove_listener(lid);
    }

public:
    // Handle GET /v1/realtime WebSocket upgrade (ASR + Chat LLM + TTS bidirectional pipeline)
    bool handle_realtime_ws(OpenAIServer& srv,
                            int fd,
                            const std::string& query_str,
                            const std::map<std::string, std::string>& headers_lower) {
        RealtimeCallbacks cb;
        if (orchestrator) {
            cb.default_model = orchestrator->find_ready_chat_model();
            if (cb.default_model.empty()) {
                auto cfg = orchestrator->get_config();
                for (const auto& m : cfg.models) {
                    if (m.runner != "npu") { cb.default_model = m.id; break; }
                }
            }
        } else {
            cb.default_model = standalone_model_id.empty() ? srv.model_name : standalone_model_id;
        }

        cb.transcribe_wav = [&](const std::string& wav_bytes, const std::string& asr_model) -> std::string {
            auto r = srv.route_npu("POST", "/v1/audio/transcriptions", build_wav_multipart_body(wav_bytes, asr_model));
            if (r.status != 200) return {};
            JsonParser jp{r.body, 0};
            JsonVal j = jp.parse();
            if (j.type == JsonVal::J_OBJ && j.has("text") && j.at("text").type == JsonVal::J_STR) {
                return j.at("text").str;
            }
            return {};
        };

        cb.synthesize_wav = [&](const std::string& text, const std::string& voice) -> std::string {
            std::string body = "{\"model\":\"qwen3-tts\",\"input\":\"" + json_escape(text) +
                               "\",\"voice\":\"" + json_escape(voice) + "\",\"response_format\":\"wav\"}";
            auto r = srv.route_npu("POST", "/v1/audio/speech", body);
            if (r.status != 200) return {};
            return r.body;
        };

        cb.stream_chat_cancel = [&](const std::string& model,
                                    const std::vector<ChatMessage>& messages,
                                    std::function<void(const std::string&)> on_delta,
                                    std::function<bool()> is_cancelled) -> std::string {
            if (orchestrator) {
                std::string target = model.empty() ? cb.default_model : model;
                if (target.empty()) return {};
                auto lease = orchestrator->acquire(target);
                if (!lease.ok) return "[Error: " + lease.error + "]";
                auto cfg = orchestrator->get_config();
                const auto* prof = cfg.find_by_id_or_alias(lease.model_id);
                std::string up_model = (prof && !prof->use_model_name.empty()) ? prof->use_model_name : lease.model_id;

                std::ostringstream req;
                req << "{\"model\":\"" << json_escape(up_model)
                    << "\",\"stream\":true,\"max_tokens\":512,\"temperature\":0.7,\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[";
                for (size_t i = 0; i < messages.size(); ++i) {
                    if (i) req << ",";
                    req << "{\"role\":\"" << json_escape(messages[i].role)
                        << "\",\"content\":\"" << json_escape(messages[i].content) << "\"}";
                }
                req << "]}";

                std::string full_text;
                std::string buf;
                bool headers_done = false;
                std::map<std::string, std::string> fwd_hdrs;
                fwd_hdrs["content-type"] = "application/json";
                http_proxy_consume(
                    fd, lease.host, lease.port, "POST", "/v1/chat/completions", fwd_hdrs, req.str(),
                    [&](const char* data, size_t len) -> bool {
                        if (is_cancelled && is_cancelled()) return false;
                        buf.append(data, len);
                        if (!headers_done) {
                            size_t sep = buf.find("\r\n\r\n");
                            if (sep == std::string::npos) return true;
                            buf.erase(0, sep + 4);
                            headers_done = true;
                        }
                        size_t nl = 0;
                        while ((nl = buf.find('\n')) != std::string::npos) {
                            if (is_cancelled && is_cancelled()) return false;
                            std::string line = buf.substr(0, nl);
                            buf.erase(0, nl + 1);
                            if (!line.empty() && line.back() == '\r') line.pop_back();
                            if (line.rfind("data:", 0) != 0) continue;
                            std::string pl = trim_ws(line.substr(5));
                            if (pl.empty() || pl == "[DONE]") continue;
                            JsonParser sjp{pl, 0};
                            JsonVal sj = sjp.parse();
                            if (sj.type == JsonVal::J_OBJ && sj.has("choices") && !sj.at("choices").arr.empty()) {
                                const auto& ch = sj.at("choices").arr[0];
                                if (ch.has("delta") && ch.at("delta").type == JsonVal::J_OBJ &&
                                    ch.at("delta").has("content") && ch.at("delta").at("content").type == JsonVal::J_STR) {
                                    const std::string& d = ch.at("delta").at("content").str;
                                    if (!d.empty()) {
                                        full_text += d;
                                        if (on_delta) on_delta(d);
                                    }
                                }
                            }
                        }
                        return true;
                    }, 5000, 600000, is_cancelled);
                orchestrator->release(lease.model_id);
                return full_text;
            }
            if (srv.handler) {
                GenRequest gr;
                gr.model = model.empty() ? cb.default_model : model;
                gr.messages = messages;
                gr.max_tokens = 512;
                gr.temperature = 0.7f;
                gr.enable_thinking = false;
                gr.reasoning_effort = "off";
                gr.stream = true;
                gr.priority = 2; // Realtime voice gets high priority!
                gr.is_cancelled = is_cancelled;
                std::string full_text;
                std::string utf8_pend;
                auto st = srv.handler(gr, [&](const std::string& dc, const std::string&) {
                    if (dc.empty() || (is_cancelled && is_cancelled())) return;
                    utf8_pend += dc;
                    std::string out = utf8_extract_complete(utf8_pend);
                    if (!out.empty()) {
                        full_text += out;
                        if (on_delta) on_delta(out);
                    }
                });
                if (!utf8_pend.empty() && !(is_cancelled && is_cancelled())) {
                    full_text += utf8_pend;
                    if (on_delta) on_delta(utf8_pend);
                }
                return full_text.empty() ? st.content : full_text;
            }
            return {};
        };

        return run_realtime_ws_session(fd, query_str, headers_lower, cb);
    }

    // Handle OpenAI-compatible /v1/files and /v1/batches endpoints
    bool handle_v1_files_batches(int fd,
                                 const std::string& method,
                                 const std::string& path,
                                 const std::string& query,
                                 const std::map<std::string, std::string>& headers_lower,
                                 const std::string& body) {
        if (path == "/v1/files") {
            if (method == "GET") {
                send_api_json(fd, 200, batches.list_files_json());
                return true;
            }
            if (method == "POST") {
                std::string content = body;
                std::string purpose = "batch";
                std::string filename = "batch_input.jsonl";
                auto ctit = headers_lower.find("content-type");
                bool is_mp = (ctit != headers_lower.end() && ctit->second.find("multipart/form-data") != std::string::npos);
                if (is_mp) {
                    std::string p = OpenAIServer::extract_multipart_field(body, "purpose");
                    if (!p.empty()) purpose = trim_ws(p);
                    std::string f = OpenAIServer::extract_multipart_field(body, "file");
                    if (!f.empty()) content = std::move(f);
                    size_t fn_p = body.find("filename=\"");
                    if (fn_p != std::string::npos) {
                        size_t fn_e = body.find('"', fn_p + 10);
                        if (fn_e != std::string::npos && fn_e > fn_p + 10) filename = body.substr(fn_p + 10, fn_e - fn_p - 10);
                    }
                } else {
                    auto qp = parse_query_params(query);
                    if (qp.count("purpose") && !qp["purpose"].empty()) purpose = qp["purpose"];
                    if (qp.count("filename") && !qp["filename"].empty()) filename = qp["filename"];
                    if (!body.empty() && body[0] == '{') {
                        JsonParser jp{body, 0};
                        JsonVal j = jp.parse();
                        if (j.type == JsonVal::J_OBJ && j.has("content") && j.at("content").type == JsonVal::J_STR) {
                            content = j.at("content").str;
                            if (j.has("purpose") && j.at("purpose").type == JsonVal::J_STR) purpose = j.at("purpose").str;
                            if (j.has("filename") && j.at("filename").type == JsonVal::J_STR) filename = j.at("filename").str;
                        }
                    }
                }
                if (content.empty()) {
                    send_api_json(fd, 400, "{\"error\":{\"message\":\"Uploaded file content is empty\"}}");
                    return true;
                }
                auto rec = batches.store_file(filename, purpose, content);
                send_api_json(fd, 200, BatchManager::file_to_json(rec));
                return true;
            }
        }
        if (path.rfind("/v1/files/", 0) == 0 && path.size() > 10) {
            std::string rest = path.substr(10);
            size_t sl = rest.find('/');
            std::string fid = (sl == std::string::npos) ? rest : rest.substr(0, sl);
            std::string act = (sl == std::string::npos) ? "" : rest.substr(sl + 1);
            if (act == "content" && method == "GET") {
                std::string raw;
                if (!batches.read_file_content(fid, raw)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"File not found\"}}");
                    return true;
                }
                OpenAIServer::send_response(fd, 200, "application/x-ndjson; charset=utf-8", raw, false);
                return true;
            }
            if (act.empty() && method == "GET") {
                StoredFileRecord rec;
                if (!batches.get_file(fid, rec)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"File not found\"}}");
                    return true;
                }
                send_api_json(fd, 200, BatchManager::file_to_json(rec));
                return true;
            }
            if (act.empty() && method == "DELETE") {
                bool ok = batches.delete_file(fid);
                send_api_json(fd, ok ? 200 : 404,
                              std::string("{\"id\":\"") + json_escape(fid) + "\",\"object\":\"file\",\"deleted\":" + (ok ? "true" : "false") + "}");
                return true;
            }
        }
        if (path == "/v1/batches") {
            if (method == "GET") {
                send_api_json(fd, 200, batches.list_batches_json());
                return true;
            }
            if (method == "POST") {
                JsonParser jp{body, 0};
                JsonVal root = jp.parse();
                if (root.type != JsonVal::J_OBJ || !root.has("input_file_id") || root.at("input_file_id").type != JsonVal::J_STR) {
                    send_api_json(fd, 400, "{\"error\":{\"message\":\"Missing 'input_file_id'\"}}");
                    return true;
                }
                std::string fid = root.at("input_file_id").str;
                std::string ep = (root.has("endpoint") && root.at("endpoint").type == JsonVal::J_STR) ? root.at("endpoint").str : "/v1/chat/completions";
                std::string cw = (root.has("completion_window") && root.at("completion_window").type == JsonVal::J_STR) ? root.at("completion_window").str : "24h";
                std::string auth_hdr;
                auto ait = headers_lower.find("authorization");
                if (ait != headers_lower.end()) auth_hdr = ait->second;
                std::string err;
                auto job = batches.create_batch(fid, ep, cw, auth_hdr, err);
                if (!job) {
                    send_api_json(fd, 400, "{\"error\":{\"message\":\"" + json_escape(err) + "\"}}");
                    return true;
                }
                send_api_json(fd, 200, BatchManager::batch_to_json(*job));
                return true;
            }
        }
        if (path.rfind("/v1/batches/", 0) == 0 && path.size() > 12) {
            std::string rest = path.substr(12);
            size_t sl = rest.find('/');
            std::string bid = (sl == std::string::npos) ? rest : rest.substr(0, sl);
            std::string act = (sl == std::string::npos) ? "" : rest.substr(sl + 1);
            if (act.empty() && method == "GET") {
                std::string out;
                if (!batches.get_batch_json(bid, out)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"Batch not found\"}}");
                    return true;
                }
                send_api_json(fd, 200, out);
                return true;
            }
            if (act == "cancel" && method == "POST") {
                std::string out;
                if (!batches.cancel_batch(bid, out)) {
                    send_api_json(fd, 404, "{\"error\":{\"message\":\"Batch not found\"}}");
                    return true;
                }
                send_api_json(fd, 200, out);
                return true;
            }
        }
        return false;
    }
};

} // namespace halo
