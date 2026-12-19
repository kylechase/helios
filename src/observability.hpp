#pragma once
// ============================================================================
// Helios Native Alerting (ntfy + Webhook) & W3C Traceparent / OTLP Span Store
// - Persists AlertConfig in <data_dir>/alerts.json
// - Cooldown-protected ntfy & webhook delivery via execvp("curl") (zero TLS deps)
// - W3C traceparent parser/generator + 500-span ring + optional OTLP HTTP export
// ============================================================================

#include "server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/wait.h>
#include <unistd.h>

namespace halo {

struct AlertConfig {
    bool        enabled = false;
    std::string ntfy_url;          // e.g. "https://ntfy.thundranos.com/claude"
    std::string webhook_url;       // optional generic JSON POST webhook
    std::string otlp_endpoint;     // optional OTLP/HTTP traces URL e.g. "http://tempo:4318/v1/traces"
    int         gpu_temp_threshold_c = 90;
    int         ram_used_pct_threshold = 95;
    bool        alert_on_worker_crash = true;
    bool        alert_on_npu_circuit = true;
    bool        alert_on_failover = true;
    int         cooldown_seconds = 120;
};

struct AlertHistoryEntry {
    uint64_t    id = 0;
    int64_t     ts_ms = 0;
    std::string kind;     // worker_crash, npu_circuit, failover, gpu_temp, ram_pressure, test
    std::string severity; // info, warn, critical
    std::string title;
    std::string message;
    bool        delivered = false;
    std::string target;
    std::string error;
};

struct TraceSpan {
    std::string trace_id;       // 32 lowercase hex chars
    std::string span_id;        // 16 lowercase hex chars
    std::string parent_span_id; // 16 lowercase hex chars or empty
    std::string name;           // e.g. "POST /v1/chat/completions"
    std::string endpoint;
    std::string model;
    std::string user;
    std::string remote_node;
    int         http_status = 200;
    bool        fallback_used = false;
    int64_t     start_unix_ns = 0;
    double      duration_ms = 0.0;
    double      ttft_ms = 0.0;
    int64_t     prompt_tokens = 0;
    int64_t     completion_tokens = 0;
};

inline std::string gen_random_hex(size_t n_hex_chars) {
    static constexpr char kHex[] = "0123456789abcdef";
    thread_local std::mt19937_64 rng(std::random_device{}() ^
        uint64_t(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::string out;
    out.reserve(n_hex_chars);
    while (out.size() < n_hex_chars) {
        uint64_t v = rng();
        for (int i = 0; i < 16 && out.size() < n_hex_chars; ++i) {
            out.push_back(kHex[(v >> (i * 4)) & 0xFu]);
        }
    }
    return out;
}

// Parse W3C traceparent: "00-<32hex>-<16hex>-<2hex>" -> (trace_id, parent_span_id)
inline bool parse_w3c_traceparent(const std::string& hdr, std::string& trace_id_out, std::string& parent_span_out) {
    auto is_hex = [](const std::string& s) {
        if (s.empty()) return false;
        for (char c : s) {
            if (!((c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F'))) return false;
        }
        return true;
    };
    std::string h = trim_ws(hdr);
    size_t p1 = h.find('-');
    if (p1 == std::string::npos) return false;
    size_t p2 = h.find('-', p1 + 1);
    if (p2 == std::string::npos) return false;
    size_t p3 = h.find('-', p2 + 1);
    if (p3 == std::string::npos) return false;
    std::string tid = h.substr(p1 + 1, p2 - p1 - 1);
    std::string sid = h.substr(p2 + 1, p3 - p2 - 1);
    if (tid.size() != 32 || sid.size() != 16 || !is_hex(tid) || !is_hex(sid)) return false;
    for (char& c : tid) c = char(std::tolower(static_cast<unsigned char>(c)));
    for (char& c : sid) c = char(std::tolower(static_cast<unsigned char>(c)));
    trace_id_out = std::move(tid);
    parent_span_out = std::move(sid);
    return true;
}

inline std::string format_w3c_traceparent(const std::string& trace_id, const std::string& span_id) {
    return "00-" + trace_id + "-" + span_id + "-01";
}

class ObservabilityManager {
public:
    // Optional custom delivery hook for deterministic offline unit tests
    std::function<bool(const std::string& url, const std::string& title, const std::string& body, std::string& err)> test_deliver_hook;

    void init(const std::string& data_dir) {
        std::lock_guard<std::mutex> lk(mu_);
        cfg_path_ = (data_dir.empty() ? "." : data_dir) + "/alerts.json";
        load_locked();
    }

    AlertConfig get_config() const {
        std::lock_guard<std::mutex> lk(mu_);
        return cfg_;
    }

    std::string config_json() const {
        auto c = get_config();
        std::ostringstream o;
        o << "{\"enabled\":" << (c.enabled ? "true" : "false")
          << ",\"ntfy_url\":\"" << json_escape(c.ntfy_url)
          << "\",\"webhook_url\":\"" << json_escape(c.webhook_url)
          << "\",\"otlp_endpoint\":\"" << json_escape(c.otlp_endpoint)
          << "\",\"gpu_temp_threshold_c\":" << c.gpu_temp_threshold_c
          << ",\"ram_used_pct_threshold\":" << c.ram_used_pct_threshold
          << ",\"alert_on_worker_crash\":" << (c.alert_on_worker_crash ? "true" : "false")
          << ",\"alert_on_npu_circuit\":" << (c.alert_on_npu_circuit ? "true" : "false")
          << ",\"alert_on_failover\":" << (c.alert_on_failover ? "true" : "false")
          << ",\"cooldown_seconds\":" << c.cooldown_seconds << "}";
        return o.str();
    }

    bool update_config_from_json(const JsonVal& j) {
        if (j.type != JsonVal::J_OBJ) return false;
        std::lock_guard<std::mutex> lk(mu_);
        if (j.has("enabled") && j.at("enabled").type == JsonVal::J_BOOL) cfg_.enabled = j.at("enabled").b;
        if (j.has("ntfy_url") && j.at("ntfy_url").type == JsonVal::J_STR) cfg_.ntfy_url = trim_ws(j.at("ntfy_url").str);
        if (j.has("webhook_url") && j.at("webhook_url").type == JsonVal::J_STR) cfg_.webhook_url = trim_ws(j.at("webhook_url").str);
        if (j.has("otlp_endpoint") && j.at("otlp_endpoint").type == JsonVal::J_STR) cfg_.otlp_endpoint = trim_ws(j.at("otlp_endpoint").str);
        if (j.has("gpu_temp_threshold_c") && j.at("gpu_temp_threshold_c").type == JsonVal::J_NUM) {
            cfg_.gpu_temp_threshold_c = std::clamp(int(j.at("gpu_temp_threshold_c").num), 50, 120);
        }
        if (j.has("ram_used_pct_threshold") && j.at("ram_used_pct_threshold").type == JsonVal::J_NUM) {
            cfg_.ram_used_pct_threshold = std::clamp(int(j.at("ram_used_pct_threshold").num), 50, 100);
        }
        if (j.has("alert_on_worker_crash") && j.at("alert_on_worker_crash").type == JsonVal::J_BOOL) cfg_.alert_on_worker_crash = j.at("alert_on_worker_crash").b;
        if (j.has("alert_on_npu_circuit") && j.at("alert_on_npu_circuit").type == JsonVal::J_BOOL) cfg_.alert_on_npu_circuit = j.at("alert_on_npu_circuit").b;
        if (j.has("alert_on_failover") && j.at("alert_on_failover").type == JsonVal::J_BOOL) cfg_.alert_on_failover = j.at("alert_on_failover").b;
        if (j.has("cooldown_seconds") && j.at("cooldown_seconds").type == JsonVal::J_NUM) {
            cfg_.cooldown_seconds = std::clamp(int(j.at("cooldown_seconds").num), 5, 3600);
        }
        save_locked();
        return true;
    }

    // Dispatch an alert (async unless sync=true), respecting per-key cooldown unless force=true
    AlertHistoryEntry trigger_alert(const std::string& kind,
                                    const std::string& severity,
                                    const std::string& title,
                                    const std::string& message,
                                    bool force = false,
                                    bool sync = false) {
        AlertConfig cfg;
        int64_t now = now_ms();
        {
            std::lock_guard<std::mutex> lk(mu_);
            cfg = cfg_;
            if (!force) {
                if (!cfg.enabled) return {};
                if (kind == "worker_crash" && !cfg.alert_on_worker_crash) return {};
                if (kind == "npu_circuit" && !cfg.alert_on_npu_circuit) return {};
                if (kind == "failover" && !cfg.alert_on_failover) return {};
                auto it = last_alert_ms_.find(kind + ":" + title);
                if (it != last_alert_ms_.end() && (now - it->second) < int64_t(cfg.cooldown_seconds) * 1000LL) {
                    return {};
                }
                last_alert_ms_[kind + ":" + title] = now;
            }
        }

        AlertHistoryEntry entry;
        entry.id = ++alert_seq_;
        entry.ts_ms = now;
        entry.kind = kind;
        entry.severity = severity;
        entry.title = title;
        entry.message = message;

        auto do_send = [this, cfg, entry]() mutable -> AlertHistoryEntry {
            bool any_ok = false;
            std::string errs;
            std::string targets;
            if (!cfg.ntfy_url.empty()) {
                targets += cfg.ntfy_url;
                std::string e;
                bool ok = deliver_ntfy(cfg.ntfy_url, entry.title, entry.message, entry.severity, e);
                if (ok) any_ok = true;
                else errs += (errs.empty() ? "" : "; ") + ("ntfy: " + e);
            }
            if (!cfg.webhook_url.empty()) {
                if (!targets.empty()) targets += ", ";
                targets += cfg.webhook_url;
                std::string payload = "{\"event\":\"" + json_escape(entry.kind) +
                                      "\",\"severity\":\"" + json_escape(entry.severity) +
                                      "\",\"title\":\"" + json_escape(entry.title) +
                                      "\",\"message\":\"" + json_escape(entry.message) +
                                      "\",\"ts_ms\":" + std::to_string(entry.ts_ms) + "}";
                std::string e;
                bool ok = deliver_webhook(cfg.webhook_url, payload, e);
                if (ok) any_ok = true;
                else errs += (errs.empty() ? "" : "; ") + ("webhook: " + e);
            }
            if (targets.empty()) {
                errs = "No ntfy_url or webhook_url configured";
            }
            entry.target = targets;
            entry.delivered = any_ok;
            entry.error = errs;
            {
                std::lock_guard<std::mutex> lk(mu_);
                alert_history_.push_front(entry);
                while (alert_history_.size() > 200) alert_history_.pop_back();
            }
            return entry;
        };

        if (sync) return do_send();
        std::thread([do_send]() mutable { (void)do_send(); }).detach();
        return entry;
    }

    // Evaluate GPU temp & RAM thresholds periodically (called from telemetry checks)
    void check_telemetry_thresholds(double gpu_temp_c, double ram_used_gb, double ram_total_gb) {
        auto cfg = get_config();
        if (!cfg.enabled) return;
        if (gpu_temp_c > 0 && gpu_temp_c >= double(cfg.gpu_temp_threshold_c)) {
            trigger_alert("gpu_temp", "critical", "Helios GPU Temperature High",
                          "GPU temperature reached " + std::to_string(int(gpu_temp_c)) + "°C (threshold " +
                          std::to_string(cfg.gpu_temp_threshold_c) + "°C)");
        }
        if (ram_total_gb > 0) {
            int pct = int(100.0 * ram_used_gb / ram_total_gb);
            if (pct >= cfg.ram_used_pct_threshold) {
                trigger_alert("ram_pressure", "warn", "Helios Memory Pressure",
                              "Host RAM usage at " + std::to_string(pct) + "% (" +
                              std::to_string(int(ram_used_gb)) + "/" + std::to_string(int(ram_total_gb)) + " GiB)");
            }
        }
    }

    std::string alerts_history_json(size_t limit = 100) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "{\"alerts\":[";
        size_t n = std::min(limit, alert_history_.size());
        for (size_t i = 0; i < n; ++i) {
            if (i) o << ",";
            const auto& a = alert_history_[i];
            o << "{\"id\":" << a.id
              << ",\"ts_ms\":" << a.ts_ms
              << ",\"kind\":\"" << json_escape(a.kind)
              << "\",\"severity\":\"" << json_escape(a.severity)
              << "\",\"title\":\"" << json_escape(a.title)
              << "\",\"message\":\"" << json_escape(a.message)
              << "\",\"delivered\":" << (a.delivered ? "true" : "false")
              << ",\"target\":\"" << json_escape(a.target)
              << "\",\"error\":\"" << json_escape(a.error) << "\"}";
        }
        o << "]}";
        return o.str();
    }

    // Record a completed inference span + asynchronously export to OTLP/HTTP JSON if configured
    void record_span(TraceSpan sp) {
        if (sp.trace_id.empty()) sp.trace_id = gen_random_hex(32);
        if (sp.span_id.empty())  sp.span_id  = gen_random_hex(16);
        if (sp.start_unix_ns == 0) {
            sp.start_unix_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                                   std::chrono::system_clock::now().time_since_epoch()).count();
        }
        std::string otlp_url;
        {
            std::lock_guard<std::mutex> lk(mu_);
            otlp_url = cfg_.otlp_endpoint;
            spans_.push_front(sp);
            while (spans_.size() > 500) spans_.pop_back();
        }
        if (!otlp_url.empty()) {
            std::string body = build_otlp_span_json(sp);
            std::thread([this, otlp_url, body]() {
                std::string e;
                (void)deliver_webhook(otlp_url, body, e);
            }).detach();
        }
    }

    static std::string build_otlp_span_json(const TraceSpan& s) {
        int64_t end_ns = s.start_unix_ns + int64_t(std::max(0.0, s.duration_ms) * 1e6);
        std::ostringstream o;
        o << "{\"resourceSpans\":[{\"resource\":{\"attributes\":[{\"key\":\"service.name\",\"value\":{\"stringValue\":\"helios\"}}]},"
          << "\"scopeSpans\":[{\"scope\":{\"name\":\"helios.inference\"},\"spans\":[{"
          << "\"traceId\":\"" << s.trace_id << "\",\"spanId\":\"" << s.span_id << "\"";
        if (!s.parent_span_id.empty()) o << ",\"parentSpanId\":\"" << s.parent_span_id << "\"";
        o << ",\"name\":\"" << json_escape(s.name)
          << "\",\"kind\":2,\"startTimeUnixNano\":\"" << s.start_unix_ns
          << "\",\"endTimeUnixNano\":\"" << end_ns << "\",\"attributes\":["
          << "{\"key\":\"http.route\",\"value\":{\"stringValue\":\"" << json_escape(s.endpoint) << "\"}},"
          << "{\"key\":\"gen_ai.request.model\",\"value\":{\"stringValue\":\"" << json_escape(s.model) << "\"}},"
          << "{\"key\":\"http.status_code\",\"value\":{\"intValue\":" << s.http_status << "}},"
          << "{\"key\":\"gen_ai.usage.input_tokens\",\"value\":{\"intValue\":" << s.prompt_tokens << "}},"
          << "{\"key\":\"gen_ai.usage.output_tokens\",\"value\":{\"intValue\":" << s.completion_tokens << "}},"
          << "{\"key\":\"helios.ttft_ms\",\"value\":{\"doubleValue\":" << s.ttft_ms << "}},"
          << "{\"key\":\"helios.fallback_used\",\"value\":{\"boolValue\":" << (s.fallback_used ? "true" : "false") << "}}"
          << "],\"status\":{\"code\":" << (s.http_status >= 500 ? 2 : 1) << "}}]}]}]}";
        return o.str();
    }

    std::string traces_json(size_t limit = 100) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "{\"otlp_endpoint\":\"" << json_escape(cfg_.otlp_endpoint) << "\",\"spans\":[";
        size_t n = std::min(limit, spans_.size());
        for (size_t i = 0; i < n; ++i) {
            if (i) o << ",";
            const auto& s = spans_[i];
            o << "{\"trace_id\":\"" << s.trace_id
              << "\",\"span_id\":\"" << s.span_id
              << "\",\"parent_span_id\":\"" << s.parent_span_id
              << "\",\"name\":\"" << json_escape(s.name)
              << "\",\"endpoint\":\"" << json_escape(s.endpoint)
              << "\",\"model\":\"" << json_escape(s.model)
              << "\",\"user\":\"" << json_escape(s.user)
              << "\",\"remote_node\":\"" << json_escape(s.remote_node)
              << "\",\"http_status\":" << s.http_status
              << ",\"fallback_used\":" << (s.fallback_used ? "true" : "false")
              << ",\"start_ms\":" << (s.start_unix_ns / 1000000LL)
              << ",\"duration_ms\":" << s.duration_ms
              << ",\"ttft_ms\":" << s.ttft_ms
              << ",\"prompt_tokens\":" << s.prompt_tokens
              << ",\"completion_tokens\":" << s.completion_tokens << "}";
        }
        o << "]}";
        return o.str();
    }

private:
    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch()).count();
    }

    bool deliver_ntfy(const std::string& url, const std::string& title, const std::string& msg,
                      const std::string& severity, std::string& err) {
        if (test_deliver_hook) return test_deliver_hook(url, title, msg, err);
        std::string prio = (severity == "critical") ? "urgent" : (severity == "warn" ? "high" : "default");
        std::string tags = (severity == "critical") ? "rotating_light" : (severity == "warn" ? "warning" : "bell");
        std::vector<std::string> args = {
            "curl", "-fsS", "--max-time", "8",
            "-H", "Title: " + title,
            "-H", "Priority: " + prio,
            "-H", "Tags: " + tags,
            "-d", msg, url
        };
        return run_curl_post(args, err);
    }

    bool deliver_webhook(const std::string& url, const std::string& json_body, std::string& err) {
        if (test_deliver_hook) return test_deliver_hook(url, "webhook", json_body, err);
        std::vector<std::string> args = {
            "curl", "-fsS", "--max-time", "8",
            "-H", "Content-Type: application/json",
            "-d", json_body, url
        };
        return run_curl_post(args, err);
    }

    static bool run_curl_post(const std::vector<std::string>& args, std::string& err) {
        pid_t pid = ::fork();
        if (pid < 0) { err = "fork() failed"; return false; }
        if (pid == 0) {
            int dn = ::open("/dev/null", O_RDWR);
            if (dn >= 0) { ::dup2(dn, STDIN_FILENO); ::dup2(dn, STDOUT_FILENO); ::dup2(dn, STDERR_FILENO); ::close(dn); }
            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
            argv.push_back(nullptr);
            ::execvp(argv[0], argv.data());
            ::_exit(127);
        }
        int st = 0;
        ::waitpid(pid, &st, 0);
        if (WIFEXITED(st) && WEXITSTATUS(st) == 0) return true;
        err = "HTTP POST failed (curl exit " + std::to_string(WIFEXITED(st) ? WEXITSTATUS(st) : -1) + ")";
        return false;
    }

    void load_locked() {
        if (cfg_path_.empty() || !std::filesystem::exists(cfg_path_)) return;
        std::ifstream ifs(cfg_path_);
        if (!ifs) return;
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        JsonParser jp{raw, 0};
        JsonVal j = jp.parse();
        if (j.type != JsonVal::J_OBJ) return;
        if (j.has("enabled") && j.at("enabled").type == JsonVal::J_BOOL) cfg_.enabled = j.at("enabled").b;
        if (j.has("ntfy_url") && j.at("ntfy_url").type == JsonVal::J_STR) cfg_.ntfy_url = j.at("ntfy_url").str;
        if (j.has("webhook_url") && j.at("webhook_url").type == JsonVal::J_STR) cfg_.webhook_url = j.at("webhook_url").str;
        if (j.has("otlp_endpoint") && j.at("otlp_endpoint").type == JsonVal::J_STR) cfg_.otlp_endpoint = j.at("otlp_endpoint").str;
        if (j.has("gpu_temp_threshold_c") && j.at("gpu_temp_threshold_c").type == JsonVal::J_NUM) cfg_.gpu_temp_threshold_c = int(j.at("gpu_temp_threshold_c").num);
        if (j.has("ram_used_pct_threshold") && j.at("ram_used_pct_threshold").type == JsonVal::J_NUM) cfg_.ram_used_pct_threshold = int(j.at("ram_used_pct_threshold").num);
        if (j.has("alert_on_worker_crash") && j.at("alert_on_worker_crash").type == JsonVal::J_BOOL) cfg_.alert_on_worker_crash = j.at("alert_on_worker_crash").b;
        if (j.has("alert_on_npu_circuit") && j.at("alert_on_npu_circuit").type == JsonVal::J_BOOL) cfg_.alert_on_npu_circuit = j.at("alert_on_npu_circuit").b;
        if (j.has("alert_on_failover") && j.at("alert_on_failover").type == JsonVal::J_BOOL) cfg_.alert_on_failover = j.at("alert_on_failover").b;
        if (j.has("cooldown_seconds") && j.at("cooldown_seconds").type == JsonVal::J_NUM) cfg_.cooldown_seconds = int(j.at("cooldown_seconds").num);
    }

    void save_locked() {
        if (cfg_path_.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(cfg_path_).parent_path(), ec);
        std::string tmp = cfg_path_ + ".tmp";
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return;
        ofs << "{\"enabled\":" << (cfg_.enabled ? "true" : "false")
            << ",\"ntfy_url\":\"" << json_escape(cfg_.ntfy_url)
            << "\",\"webhook_url\":\"" << json_escape(cfg_.webhook_url)
            << "\",\"otlp_endpoint\":\"" << json_escape(cfg_.otlp_endpoint)
            << "\",\"gpu_temp_threshold_c\":" << cfg_.gpu_temp_threshold_c
            << ",\"ram_used_pct_threshold\":" << cfg_.ram_used_pct_threshold
            << ",\"alert_on_worker_crash\":" << (cfg_.alert_on_worker_crash ? "true" : "false")
            << ",\"alert_on_npu_circuit\":" << (cfg_.alert_on_npu_circuit ? "true" : "false")
            << ",\"alert_on_failover\":" << (cfg_.alert_on_failover ? "true" : "false")
            << ",\"cooldown_seconds\":" << cfg_.cooldown_seconds << "}\n";
        ofs.close();
        std::filesystem::rename(tmp, cfg_path_, ec);
    }

    mutable std::mutex mu_;
    std::string cfg_path_;
    AlertConfig cfg_;
    std::atomic<uint64_t> alert_seq_{0};
    std::unordered_map<std::string, int64_t> last_alert_ms_;
    std::deque<AlertHistoryEntry> alert_history_;
    std::deque<TraceSpan> spans_;
};

} // namespace halo
