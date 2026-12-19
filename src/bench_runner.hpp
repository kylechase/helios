#pragma once
// ============================================================================
// Helios In-UI Benchmark & Model Regression Suite
// - Measures TTFT, decode tok/s, total latency across prompt length tiers
// - Validates strict JSON Schema structured output & tool-calling accuracy
// - Persists run history to <data_dir>/benchmarks.json for side-by-side compare
// ============================================================================

#include "http_proxy.hpp"
#include "server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

namespace halo {

struct BenchCaseResult {
    std::string name;
    int         prompt_tokens = 0;
    int         completion_tokens = 0;
    double      ttft_ms = 0.0;
    double      decode_tps = 0.0;
    double      total_ms = 0.0;
    bool        passed = false;
    std::string detail;
};

struct BenchmarkRun {
    std::string id;
    int64_t     ts_ms = 0;
    std::string model;
    std::string suite = "quick"; // quick | full | quality
    std::string status = "running"; // running | completed | error
    std::string error;
    double      ttft_ms = 0.0;
    double      decode_tps = 0.0;
    double      total_ms = 0.0;
    int         prompt_tokens = 0;
    int         completion_tokens = 0;
    int         json_schema_pass = -1; // -1=skipped, 0=fail, 1=pass
    int         tool_call_pass = -1;   // -1=skipped, 0=fail, 1=pass
    std::vector<BenchCaseResult> cases;
};

class BenchmarkManager {
public:
    std::string local_host = "127.0.0.1";
    int         local_port = 8080;

    // Optional executor hook for deterministic offline unit tests:
    // (endpoint, req_json) -> (http_status, resp_json, ttft_ms, total_ms)
    struct ExecOut {
        int         status = 0;
        std::string body;
        double      ttft_ms = 0.0;
        double      total_ms = 0.0;
    };
    using ExecutorFn = std::function<ExecOut(const std::string& endpoint, const std::string& req_json)>;
    ExecutorFn custom_executor;

    void init(const std::string& data_dir, int port = 8080) {
        std::lock_guard<std::mutex> lk(mu_);
        store_path_ = (data_dir.empty() ? "." : data_dir) + "/benchmarks.json";
        local_port = port > 0 ? port : 8080;
        load_locked();
    }

    std::string start_run(const std::string& model,
                          const std::string& suite,
                          int max_tokens,
                          const std::string& auth_header,
                          bool sync_for_test = false) {
        auto run = std::make_shared<BenchmarkRun>();
        run->id = "bench_" + std::to_string(now_ms()) + "_" + std::to_string(++seq_);
        run->ts_ms = now_ms();
        run->model = model;
        run->suite = (suite == "full" || suite == "quality") ? suite : "quick";
        run->status = "running";
        int clamped_max = std::clamp(max_tokens > 0 ? max_tokens : 96, 16, 1024);

        {
            std::lock_guard<std::mutex> lk(mu_);
            runs_.push_front(run);
            while (runs_.size() > 100) runs_.pop_back();
        }

        if (sync_for_test) {
            execute_run(run, clamped_max, auth_header);
        } else {
            std::thread([this, run, clamped_max, auth_header]() {
                execute_run(run, clamped_max, auth_header);
            }).detach();
        }
        return run->id;
    }

    bool delete_run(const std::string& id) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto it = runs_.begin(); it != runs_.end(); ++it) {
            if ((*it)->id == id) {
                runs_.erase(it);
                save_locked();
                return true;
            }
        }
        return false;
    }

    std::string runs_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "{\"runs\":[";
        for (size_t i = 0; i < runs_.size(); ++i) {
            if (i) o << ",";
            o << run_to_json(*runs_[i]);
        }
        o << "]}";
        return o.str();
    }

    bool get_run_json(const std::string& id, std::string& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& r : runs_) {
            if (r->id == id) {
                out = run_to_json(*r);
                return true;
            }
        }
        return false;
    }

    static std::string run_to_json(const BenchmarkRun& r) {
        std::ostringstream o;
        o << "{\"id\":\"" << json_escape(r.id)
          << "\",\"ts_ms\":" << r.ts_ms
          << ",\"model\":\"" << json_escape(r.model)
          << "\",\"suite\":\"" << json_escape(r.suite)
          << "\",\"status\":\"" << json_escape(r.status)
          << "\",\"error\":\"" << json_escape(r.error)
          << "\",\"ttft_ms\":" << r.ttft_ms
          << ",\"decode_tps\":" << r.decode_tps
          << ",\"total_ms\":" << r.total_ms
          << ",\"prompt_tokens\":" << r.prompt_tokens
          << ",\"completion_tokens\":" << r.completion_tokens
          << ",\"json_schema_pass\":" << r.json_schema_pass
          << ",\"tool_call_pass\":" << r.tool_call_pass
          << ",\"cases\":[";
        for (size_t i = 0; i < r.cases.size(); ++i) {
            if (i) o << ",";
            const auto& c = r.cases[i];
            o << "{\"name\":\"" << json_escape(c.name)
              << "\",\"prompt_tokens\":" << c.prompt_tokens
              << ",\"completion_tokens\":" << c.completion_tokens
              << ",\"ttft_ms\":" << c.ttft_ms
              << ",\"decode_tps\":" << c.decode_tps
              << ",\"total_ms\":" << c.total_ms
              << ",\"passed\":" << (c.passed ? "true" : "false")
              << ",\"detail\":\"" << json_escape(c.detail) << "\"}";
        }
        o << "]}";
        return o.str();
    }

    void import_runs_from_json(const JsonVal& root) {
        if (root.type != JsonVal::J_OBJ || !root.has("runs") || root.at("runs").type != JsonVal::J_ARR) return;
        std::lock_guard<std::mutex> lk(mu_);
        runs_.clear();
        for (const auto& item : root.at("runs").arr) {
            auto r = parse_run_json(item);
            if (r) runs_.push_back(std::move(r));
            if (runs_.size() >= 100) break;
        }
        save_locked();
    }

private:
    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch()).count();
    }

    static std::string repeat_context(int approx_words) {
        static const char* kBlock =
            "Helios inference server schedules hybrid attention and recurrent state blocks across unified memory. ";
        std::string out;
        out.reserve(size_t(approx_words) * 7);
        int words = 0;
        while (words < approx_words) {
            out += kBlock;
            words += 13;
        }
        return out;
    }

    ExecOut call_chat(const std::string& req_json, const std::string& auth_header) const {
        if (custom_executor) return custom_executor("/v1/chat/completions", req_json);
        std::map<std::string, std::string> hdrs;
        hdrs["content-type"] = "application/json";
        hdrs["x-helios-cache"] = "no-store";
        if (!auth_header.empty()) hdrs["authorization"] = auth_header;
        std::string raw_resp;
        auto t0 = std::chrono::steady_clock::now();
        bool ok = http_proxy_consume(
            -1, local_host, local_port, "POST", "/v1/chat/completions", hdrs, req_json,
            [&](const char* data, size_t len) -> bool {
                if (raw_resp.size() < 4ULL * 1024ULL * 1024ULL) raw_resp.append(data, len);
                return true;
            }, 5000, 180000);
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        ExecOut out;
        out.total_ms = ms;
        out.ttft_ms = ms;
        if (!ok) {
            out.status = 502;
            out.body = "Failed to connect to local Helios server";
            return out;
        }
        size_t sep = raw_resp.find("\r\n\r\n");
        if (sep != std::string::npos) {
            std::string h0 = raw_resp.substr(0, raw_resp.find("\r\n"));
            size_t sp1 = h0.find(' ');
            out.status = (sp1 != std::string::npos) ? std::atoi(h0.c_str() + sp1 + 1) : 200;
            std::string hdrs_low = to_lower_copy(raw_resp.substr(0, sep));
            std::string up = raw_resp.substr(sep + 4);
            if (hdrs_low.find("transfer-encoding:") != std::string::npos && hdrs_low.find("chunked") != std::string::npos) {
                std::string dec;
                size_t p = 0;
                while (p < up.size()) {
                    size_t crlf = up.find("\r\n", p);
                    if (crlf == std::string::npos) break;
                    size_t csz = 0;
                    try { csz = std::stoull(up.substr(p, crlf - p), nullptr, 16); } catch (...) { break; }
                    if (csz == 0) break;
                    p = crlf + 2;
                    if (p + csz > up.size()) break;
                    dec.append(up, p, csz);
                    p += csz + 2;
                }
                up = std::move(dec);
            }
            out.body = std::move(up);
        } else {
            out.status = 502;
            out.body = raw_resp;
        }
        return out;
    }

    static void extract_usage_and_content(const std::string& body,
                                          int& pt, int& ct,
                                          std::string& content,
                                          bool& has_tool_call,
                                          std::string& tool_name,
                                          std::string* finish_reason = nullptr,
                                          bool* has_reasoning = nullptr) {
        pt = ct = 0;
        content.clear();
        has_tool_call = false;
        tool_name.clear();
        if (finish_reason) finish_reason->clear();
        if (has_reasoning) *has_reasoning = false;
        JsonParser jp{body, 0};
        JsonVal root = jp.parse();
        if (root.type != JsonVal::J_OBJ) return;
        if (root.has("usage") && root.at("usage").type == JsonVal::J_OBJ) {
            const auto& u = root.at("usage");
            if (u.has("prompt_tokens") && u.at("prompt_tokens").type == JsonVal::J_NUM) pt = int(u.at("prompt_tokens").num);
            if (u.has("completion_tokens") && u.at("completion_tokens").type == JsonVal::J_NUM) ct = int(u.at("completion_tokens").num);
        }
        if (root.has("choices") && root.at("choices").type == JsonVal::J_ARR && !root.at("choices").arr.empty()) {
            const auto& ch = root.at("choices").arr[0];
            if (ch.type == JsonVal::J_OBJ) {
                if (finish_reason && ch.has("finish_reason") && ch.at("finish_reason").type == JsonVal::J_STR) {
                    *finish_reason = ch.at("finish_reason").str;
                }
                if (ch.has("message") && ch.at("message").type == JsonVal::J_OBJ) {
                    const auto& msg = ch.at("message");
                    if (msg.has("content") && msg.at("content").type == JsonVal::J_STR) content = msg.at("content").str;
                    if (has_reasoning && msg.has("reasoning_content") && msg.at("reasoning_content").type == JsonVal::J_STR &&
                        !msg.at("reasoning_content").str.empty()) {
                        *has_reasoning = true;
                    }
                    if (msg.has("tool_calls") && msg.at("tool_calls").type == JsonVal::J_ARR && !msg.at("tool_calls").arr.empty()) {
                        has_tool_call = true;
                        const auto& tc = msg.at("tool_calls").arr[0];
                        if (tc.has("function") && tc.at("function").type == JsonVal::J_OBJ &&
                            tc.at("function").has("name") && tc.at("function").at("name").type == JsonVal::J_STR) {
                            tool_name = tc.at("function").at("name").str;
                        }
                    }
                }
            }
        }
    }

    void execute_run(std::shared_ptr<BenchmarkRun> run, int max_tokens, const std::string& auth_header) {
        std::vector<BenchCaseResult> results;
        std::string first_err;
        double sum_ttft = 0.0, sum_tps = 0.0, sum_total = 0.0;
        int perf_cases = 0;
        int sum_pt = 0, sum_ct = 0;
        int json_pass = -1, tool_pass = -1;

        auto run_perf_case = [&](const std::string& name, const std::string& prompt) {
            std::string body =
                "{\"model\":\"" + json_escape(run->model) +
                "\",\"stream\":false,\"temperature\":0,\"max_tokens\":" + std::to_string(max_tokens) +
                ",\"messages\":[{\"role\":\"user\",\"content\":\"" + json_escape(prompt) + "\"}]}";
            auto res = call_chat(body, auth_header);
            BenchCaseResult c;
            c.name = name;
            c.total_ms = std::round(res.total_ms * 10.0) / 10.0;
            c.ttft_ms = std::round(res.ttft_ms * 10.0) / 10.0;
            if (res.status == 200) {
                std::string content, tname;
                bool has_tc = false;
                extract_usage_and_content(res.body, c.prompt_tokens, c.completion_tokens, content, has_tc, tname);
                if (c.completion_tokens <= 0 && !content.empty()) {
                    c.completion_tokens = std::max(1, int(content.size() / 4));
                }
                double sec = std::max(0.001, res.total_ms / 1000.0);
                c.decode_tps = std::round((double(c.completion_tokens) / sec) * 10.0) / 10.0;
                c.passed = true;
                c.detail = std::to_string(c.completion_tokens) + " tok @ " + std::to_string(int(c.decode_tps)) + " tok/s";
                sum_ttft += c.ttft_ms;
                sum_tps += c.decode_tps;
                sum_total += c.total_ms;
                sum_pt += c.prompt_tokens;
                sum_ct += c.completion_tokens;
                perf_cases++;
            } else {
                c.passed = false;
                c.detail = "HTTP " + std::to_string(res.status) + ": " + res.body.substr(0, 120);
                if (first_err.empty()) first_err = c.detail;
            }
            results.push_back(std::move(c));
        };

        const int quality_max_tokens = std::max(max_tokens, 1024);

        auto run_json_schema_case = [&]() {
            std::string body =
                "{\"model\":\"" + json_escape(run->model) +
                "\",\"stream\":false,\"temperature\":0,\"max_tokens\":" + std::to_string(quality_max_tokens) + ","
                "\"response_format\":{\"type\":\"json_schema\",\"json_schema\":{\"name\":\"bench_check\",\"strict\":true,"
                "\"schema\":{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"},\"score\":{\"type\":\"integer\"}},\"required\":[\"ok\",\"score\"],\"additionalProperties\":false}}},"
                "\"messages\":[{\"role\":\"user\",\"content\":\"Return JSON with ok=true and score=42.\"}]}";
            auto res = call_chat(body, auth_header);
            BenchCaseResult c;
            c.name = "json_schema";
            c.total_ms = std::round(res.total_ms * 10.0) / 10.0;
            c.ttft_ms = std::round(res.ttft_ms * 10.0) / 10.0;
            if (res.status == 200) {
                std::string content, tname, finish_reason;
                bool has_tc = false, has_reasoning = false;
                extract_usage_and_content(res.body, c.prompt_tokens, c.completion_tokens, content, has_tc, tname, &finish_reason, &has_reasoning);
                // Strip optional markdown code fences if a backend wrapped JSON
                std::string trimmed = trim_ws(content);
                if (trimmed.rfind("```", 0) == 0) {
                    size_t nl = trimmed.find('\n');
                    size_t end = trimmed.rfind("```");
                    if (nl != std::string::npos && end != std::string::npos && end > nl) {
                        trimmed = trim_ws(trimmed.substr(nl + 1, end - nl - 1));
                    }
                }
                JsonParser jp{trimmed, 0};
                JsonVal parsed = jp.parse();
                bool ok = (parsed.type == JsonVal::J_OBJ &&
                           parsed.has("ok") && parsed.at("ok").type == JsonVal::J_BOOL &&
                           parsed.has("score") && parsed.at("score").type == JsonVal::J_NUM);
                c.passed = ok;
                json_pass = ok ? 1 : 0;
                if (ok) {
                    c.detail = "Valid schema JSON";
                } else if (trimmed.empty() && has_reasoning && finish_reason == "length") {
                    c.detail = "Truncated during reasoning (max_tokens=" + std::to_string(quality_max_tokens) + ")";
                } else {
                    c.detail = "Invalid schema output: " + trimmed.substr(0, 80);
                }
            } else {
                c.passed = false;
                json_pass = 0;
                c.detail = "HTTP " + std::to_string(res.status);
            }
            results.push_back(std::move(c));
        };

        auto run_tool_call_case = [&]() {
            std::string body =
                "{\"model\":\"" + json_escape(run->model) +
                "\",\"stream\":false,\"temperature\":0,\"max_tokens\":" + std::to_string(quality_max_tokens) + ","
                "\"tools\":[{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get city weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}],"
                "\"tool_choice\":\"auto\","
                "\"messages\":[{\"role\":\"user\",\"content\":\"Call get_weather for Seattle.\"}]}";
            auto res = call_chat(body, auth_header);
            BenchCaseResult c;
            c.name = "tool_calling";
            c.total_ms = std::round(res.total_ms * 10.0) / 10.0;
            c.ttft_ms = std::round(res.ttft_ms * 10.0) / 10.0;
            if (res.status == 200) {
                std::string content, tname, finish_reason;
                bool has_tc = false, has_reasoning = false;
                extract_usage_and_content(res.body, c.prompt_tokens, c.completion_tokens, content, has_tc, tname, &finish_reason, &has_reasoning);
                bool ok = has_tc && (tname == "get_weather");
                c.passed = ok;
                tool_pass = ok ? 1 : 0;
                if (ok) {
                    c.detail = "Called get_weather()";
                } else if (has_tc) {
                    c.detail = "Wrong tool: " + tname;
                } else if (has_reasoning && finish_reason == "length") {
                    c.detail = "Truncated during reasoning (max_tokens=" + std::to_string(quality_max_tokens) + ")";
                } else {
                    c.detail = "No tool call emitted";
                }
            } else {
                c.passed = false;
                tool_pass = 0;
                c.detail = "HTTP " + std::to_string(res.status);
            }
            results.push_back(std::move(c));
        };

        if (run->suite == "quick") {
            run_perf_case("short_64", "List 5 key design principles for low-latency LLM inference servers.");
            run_json_schema_case();
        } else if (run->suite == "full") {
            run_perf_case("short_64", "List 5 key design principles for low-latency LLM inference servers.");
            run_perf_case("medium_512", "Summarize this technical note in 3 concise bullets:\n\n" + repeat_context(380));
            run_perf_case("long_1536", "Extract the top 3 architectural bottlenecks described below:\n\n" + repeat_context(1150));
            run_json_schema_case();
            run_tool_call_case();
        } else {
            run_json_schema_case();
            run_tool_call_case();
        }

        std::lock_guard<std::mutex> lk(mu_);
        run->cases = std::move(results);
        run->prompt_tokens = sum_pt;
        run->completion_tokens = sum_ct;
        run->json_schema_pass = json_pass;
        run->tool_call_pass = tool_pass;
        if (perf_cases > 0) {
            run->ttft_ms = std::round((sum_ttft / double(perf_cases)) * 10.0) / 10.0;
            run->decode_tps = std::round((sum_tps / double(perf_cases)) * 10.0) / 10.0;
            run->total_ms = std::round(sum_total * 10.0) / 10.0;
        }
        bool any_ok = false;
        for (const auto& c : run->cases) if (c.passed) any_ok = true;
        run->status = (any_ok || first_err.empty()) ? "completed" : "error";
        run->error = any_ok ? "" : first_err;
        save_locked();
    }

    static std::shared_ptr<BenchmarkRun> parse_run_json(const JsonVal& j) {
        if (j.type != JsonVal::J_OBJ || !j.has("id") || j.at("id").type != JsonVal::J_STR) return nullptr;
        auto r = std::make_shared<BenchmarkRun>();
        r->id = j.at("id").str;
        if (j.has("ts_ms") && j.at("ts_ms").type == JsonVal::J_NUM) r->ts_ms = int64_t(j.at("ts_ms").num);
        if (j.has("model") && j.at("model").type == JsonVal::J_STR) r->model = j.at("model").str;
        if (j.has("suite") && j.at("suite").type == JsonVal::J_STR) r->suite = j.at("suite").str;
        if (j.has("status") && j.at("status").type == JsonVal::J_STR) r->status = j.at("status").str;
        if (j.has("error") && j.at("error").type == JsonVal::J_STR) r->error = j.at("error").str;
        if (j.has("ttft_ms") && j.at("ttft_ms").type == JsonVal::J_NUM) r->ttft_ms = j.at("ttft_ms").num;
        if (j.has("decode_tps") && j.at("decode_tps").type == JsonVal::J_NUM) r->decode_tps = j.at("decode_tps").num;
        if (j.has("total_ms") && j.at("total_ms").type == JsonVal::J_NUM) r->total_ms = j.at("total_ms").num;
        if (j.has("prompt_tokens") && j.at("prompt_tokens").type == JsonVal::J_NUM) r->prompt_tokens = int(j.at("prompt_tokens").num);
        if (j.has("completion_tokens") && j.at("completion_tokens").type == JsonVal::J_NUM) r->completion_tokens = int(j.at("completion_tokens").num);
        if (j.has("json_schema_pass") && j.at("json_schema_pass").type == JsonVal::J_NUM) r->json_schema_pass = int(j.at("json_schema_pass").num);
        if (j.has("tool_call_pass") && j.at("tool_call_pass").type == JsonVal::J_NUM) r->tool_call_pass = int(j.at("tool_call_pass").num);
        if (j.has("cases") && j.at("cases").type == JsonVal::J_ARR) {
            for (const auto& cj : j.at("cases").arr) {
                if (cj.type != JsonVal::J_OBJ) continue;
                BenchCaseResult c;
                if (cj.has("name") && cj.at("name").type == JsonVal::J_STR) c.name = cj.at("name").str;
                if (cj.has("prompt_tokens") && cj.at("prompt_tokens").type == JsonVal::J_NUM) c.prompt_tokens = int(cj.at("prompt_tokens").num);
                if (cj.has("completion_tokens") && cj.at("completion_tokens").type == JsonVal::J_NUM) c.completion_tokens = int(cj.at("completion_tokens").num);
                if (cj.has("ttft_ms") && cj.at("ttft_ms").type == JsonVal::J_NUM) c.ttft_ms = cj.at("ttft_ms").num;
                if (cj.has("decode_tps") && cj.at("decode_tps").type == JsonVal::J_NUM) c.decode_tps = cj.at("decode_tps").num;
                if (cj.has("total_ms") && cj.at("total_ms").type == JsonVal::J_NUM) c.total_ms = cj.at("total_ms").num;
                if (cj.has("passed") && cj.at("passed").type == JsonVal::J_BOOL) c.passed = cj.at("passed").b;
                if (cj.has("detail") && cj.at("detail").type == JsonVal::J_STR) c.detail = cj.at("detail").str;
                r->cases.push_back(std::move(c));
            }
        }
        return r;
    }

    void load_locked() {
        if (store_path_.empty()) return;
        std::ifstream ifs(store_path_);
        if (!ifs) return;
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (raw.empty()) return;
        JsonParser jp{raw, 0};
        JsonVal root = jp.parse();
        if (root.type != JsonVal::J_OBJ || !root.has("runs") || root.at("runs").type != JsonVal::J_ARR) return;
        runs_.clear();
        for (const auto& item : root.at("runs").arr) {
            auto r = parse_run_json(item);
            if (r) {
                if (r->status == "running") {
                    r->status = "error";
                    r->error = "Interrupted by server restart";
                }
                runs_.push_back(std::move(r));
            }
        }
    }

    void save_locked() const {
        if (store_path_.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(store_path_).parent_path(), ec);
        std::string tmp = store_path_ + ".tmp";
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return;
        ofs << "{\"runs\":[";
        for (size_t i = 0; i < runs_.size(); ++i) {
            if (i) ofs << ",";
            ofs << run_to_json(*runs_[i]);
        }
        ofs << "]}";
        ofs.close();
        std::filesystem::rename(tmp, store_path_, ec);
    }

    mutable std::mutex mu_;
    std::string store_path_;
    std::deque<std::shared_ptr<BenchmarkRun>> runs_;
    std::atomic<uint64_t> seq_{0};
};

} // namespace halo
