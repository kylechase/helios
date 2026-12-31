#pragma once
#include <arpa/inet.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <random>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include "npu/npu_manager.hpp"
#include "npu/npu_supervisor.hpp"

namespace halo {

// ============================================================================
// Minimal Zero-Dependency JSON Parser + Serializer
// ============================================================================
struct JsonVal {
    enum Type { J_NULL, J_BOOL, J_NUM, J_STR, J_ARR, J_OBJ } type = J_NULL;
    bool b = false;
    double num = 0.0;
    std::string str;
    std::vector<JsonVal> arr;
    std::map<std::string, JsonVal> obj;

    bool has(const std::string& k) const { return type == J_OBJ && obj.count(k) > 0; }
    const JsonVal& at(const std::string& k) const { static JsonVal nil; auto it = obj.find(k); return (it != obj.end()) ? it->second : nil; }
};

struct JsonParser {
    const std::string& s;
    size_t p = 0;
    void ws() { while (p < s.size() && (s[p]==' '||s[p]=='\t'||s[p]=='\r'||s[p]=='\n')) p++; }
    JsonVal parse() {
        ws();
        if (p >= s.size()) return {};
        char c = s[p];
        if (c == '{') return parse_obj();
        if (c == '[') return parse_arr();
        if (c == '"') { JsonVal v; v.type = JsonVal::J_STR; v.str = parse_str(); return v; }
        if (c == 't' && s.compare(p, 4, "true") == 0) { p += 4; JsonVal v; v.type = JsonVal::J_BOOL; v.b = true; return v; }
        if (c == 'f' && s.compare(p, 5, "false") == 0) { p += 5; JsonVal v; v.type = JsonVal::J_BOOL; v.b = false; return v; }
        if (c == 'n' && s.compare(p, 4, "null") == 0) { p += 4; return {}; }
        return parse_num();
    }
    std::string parse_str() {
        std::string out;
        if (p >= s.size() || s[p] != '"') return out;
        p++;
        while (p < s.size()) {
            char c = s[p++];
            if (c == '"') break;
            if (c == '\\' && p < s.size()) {
                char e = s[p++];
                switch (e) {
                    case '"': out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/': out.push_back('/'); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u': {
                        if (p + 4 <= s.size()) {
                            uint32_t cp = std::stoul(s.substr(p, 4), nullptr, 16);
                            p += 4;
                            if (cp >= 0xD800 && cp <= 0xDBFF && p + 6 <= s.size() && s[p] == '\\' && s[p+1] == 'u') {
                                uint32_t lo = std::stoul(s.substr(p + 2, 4), nullptr, 16);
                                p += 6;
                                cp = 0x10000 + (((cp - 0xD800) << 10) | (lo - 0xDC00));
                            }
                            if (cp < 0x80) out.push_back(char(cp));
                            else if (cp < 0x800) { out.push_back(char(0xC0 | (cp >> 6))); out.push_back(char(0x80 | (cp & 0x3F))); }
                            else if (cp < 0x10000) { out.push_back(char(0xE0 | (cp >> 12))); out.push_back(char(0x80 | ((cp >> 6) & 0x3F))); out.push_back(char(0x80 | (cp & 0x3F))); }
                            else { out.push_back(char(0xF0 | (cp >> 18))); out.push_back(char(0x80 | ((cp >> 12) & 0x3F))); out.push_back(char(0x80 | ((cp >> 6) & 0x3F))); out.push_back(char(0x80 | (cp & 0x3F))); }
                        }
                        break;
                    }
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return out;
    }
    JsonVal parse_num() {
        size_t start = p;
        if (p < s.size() && (s[p] == '-' || s[p] == '+')) p++;
        while (p < s.size() && ((s[p] >= '0' && s[p] <= '9') || s[p] == '.' || s[p] == 'e' || s[p] == 'E' || s[p] == '+' || s[p] == '-')) p++;
        JsonVal v; v.type = JsonVal::J_NUM;
        try { v.num = std::stod(s.substr(start, p - start)); } catch (...) { v.num = 0.0; }
        return v;
    }
    JsonVal parse_arr() {
        JsonVal v; v.type = JsonVal::J_ARR; p++;
        ws();
        if (p < s.size() && s[p] == ']') { p++; return v; }
        while (p < s.size()) {
            v.arr.push_back(parse());
            ws();
            if (p < s.size() && s[p] == ',') { p++; continue; }
            if (p < s.size() && s[p] == ']') { p++; break; }
            break;
        }
        return v;
    }
    JsonVal parse_obj() {
        JsonVal v; v.type = JsonVal::J_OBJ; p++;
        ws();
        if (p < s.size() && s[p] == '}') { p++; return v; }
        while (p < s.size()) {
            ws();
            std::string k = parse_str();
            ws();
            if (p < s.size() && s[p] == ':') p++;
            v.obj[k] = parse();
            ws();
            if (p < s.size() && s[p] == ',') { p++; continue; }
            if (p < s.size() && s[p] == '}') { p++; break; }
            break;
        }
        return v;
    }
};

// Extract all complete valid UTF-8 codepoints from `pending`, replacing truly invalid
// byte sequences with U+FFFD and leaving any incomplete trailing multi-byte sequence
// (1..3 bytes) in `pending` until subsequent streaming tokens arrive.
inline std::string utf8_extract_complete(std::string& pending) {
    std::string out;
    out.reserve(pending.size());
    const size_t n = pending.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(pending[i]);
        if (c < 0x80) {
            out.push_back(char(c));
            i += 1;
        } else if (c >= 0xC2 && c <= 0xDF) {
            if (i + 2 > n) break;
            unsigned char b1 = static_cast<unsigned char>(pending[i + 1]);
            if ((b1 & 0xC0) != 0x80) { out += "\xEF\xBF\xBD"; i += 1; continue; }
            out.append(pending, i, 2);
            i += 2;
        } else if (c >= 0xE0 && c <= 0xEF) {
            if (i + 2 > n) break;
            unsigned char b1 = static_cast<unsigned char>(pending[i + 1]);
            if ((b1 & 0xC0) != 0x80 || (c == 0xE0 && b1 < 0xA0) || (c == 0xED && b1 > 0x9F)) {
                out += "\xEF\xBF\xBD"; i += 1; continue;
            }
            if (i + 3 > n) break;
            unsigned char b2 = static_cast<unsigned char>(pending[i + 2]);
            if ((b2 & 0xC0) != 0x80) { out += "\xEF\xBF\xBD"; i += 1; continue; }
            out.append(pending, i, 3);
            i += 3;
        } else if (c >= 0xF0 && c <= 0xF4) {
            if (i + 2 > n) break;
            unsigned char b1 = static_cast<unsigned char>(pending[i + 1]);
            if ((b1 & 0xC0) != 0x80 || (c == 0xF0 && b1 < 0x90) || (c == 0xF4 && b1 > 0x8F)) {
                out += "\xEF\xBF\xBD"; i += 1; continue;
            }
            if (i + 3 > n) break;
            unsigned char b2 = static_cast<unsigned char>(pending[i + 2]);
            if ((b2 & 0xC0) != 0x80) { out += "\xEF\xBF\xBD"; i += 1; continue; }
            if (i + 4 > n) break;
            unsigned char b3 = static_cast<unsigned char>(pending[i + 3]);
            if ((b3 & 0xC0) != 0x80) { out += "\xEF\xBF\xBD"; i += 1; continue; }
            out.append(pending, i, 4);
            i += 4;
        } else {
            out += "\xEF\xBF\xBD";
            i += 1;
        }
    }
    pending.erase(0, i);
    return out;
}

inline std::string json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 16);
    const size_t n = s.size();
    size_t i = 0;
    while (i < n) {
        unsigned char c = static_cast<unsigned char>(s[i]);
        if (c < 0x80) {
            switch (c) {
                case '"':  out += "\\\""; break;
                case '\\': out += "\\\\"; break;
                case '\b': out += "\\b"; break;
                case '\f': out += "\\f"; break;
                case '\n': out += "\\n"; break;
                case '\r': out += "\\r"; break;
                case '\t': out += "\\t"; break;
                default:
                    if (c < 0x20) { char buf[8]; snprintf(buf, sizeof(buf), "\\u%04x", c); out += buf; }
                    else out.push_back(char(c));
            }
            i += 1;
        } else if (c >= 0xC2 && c <= 0xDF && i + 2 <= n) {
            unsigned char b1 = static_cast<unsigned char>(s[i + 1]);
            if ((b1 & 0xC0) == 0x80) { out.append(s, i, 2); i += 2; }
            else { out += "\xEF\xBF\xBD"; i += 1; }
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

inline std::string json_stringify(const JsonVal& v) {
    switch (v.type) {
        case JsonVal::J_NULL: return "null";
        case JsonVal::J_BOOL: return v.b ? "true" : "false";
        case JsonVal::J_NUM: {
            if (std::isfinite(v.num) && std::floor(v.num) == v.num && std::fabs(v.num) < 9007199254740992.0) {
                return std::to_string(static_cast<int64_t>(v.num));
            }
            std::ostringstream oss;
            oss.precision(15);
            oss << v.num;
            return oss.str();
        }
        case JsonVal::J_STR: return "\"" + json_escape(v.str) + "\"";
        case JsonVal::J_ARR: {
            std::string out = "[";
            for (size_t i = 0; i < v.arr.size(); ++i) {
                if (i) out += ",";
                out += json_stringify(v.arr[i]);
            }
            return out + "]";
        }
        case JsonVal::J_OBJ: {
            std::string out = "{";
            bool first = true;
            for (const auto& kv : v.obj) {
                if (!first) out += ",";
                first = false;
                out += "\"" + json_escape(kv.first) + "\":" + json_stringify(kv.second);
            }
            return out + "}";
        }
    }
    return "null";
}

// ============================================================================
// Chat Request / Generation Interface + Native Qwen4 OpenAI Tool Calling
// ============================================================================
struct ToolCall {
    std::string id;
    std::string name;
    std::string arguments; // JSON object string
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::string reasoning;
    std::vector<std::string> image_urls;
    std::vector<ToolCall> tool_calls;
    std::string tool_call_id;
};

struct GenRequest {
    std::string model = "helios";
    std::vector<ChatMessage> messages;
    std::vector<JsonVal> tools;
    std::string tool_choice = "auto"; // "auto", "none", "required", or "function"
    std::string tool_choice_name;     // set when tool_choice == "function"
    int max_tokens = 2048;
    float temperature = 0.7f;
    float top_p = 0.95f;
    int top_k = 20;
    float min_p = 0.0f;
    float presence_penalty = 0.0f;
    float frequency_penalty = 0.0f;
    float repetition_penalty = 1.0f;
    bool logprobs = false;
    int top_logprobs = 0; // 0..20
    uint64_t seed = 42;
    bool stream = false;
    bool enable_thinking = true;
    std::string reasoning_effort = "low"; // Qwen4 native: "off", "low", "high", "xhigh"
    bool cache_prompt = true;
    bool cache_persist = true;
    bool raw_prompt_mode = false; // true for /v1/completions (bypass chat template)
    std::string raw_prompt;
    std::vector<std::string> stop;
    std::string response_format_type; // "", "text", "json_object", "json_schema", "regex"
    JsonVal response_format_schema;   // schema object when response_format_type == "json_schema"
    std::string response_format_regex; // regex pattern when response_format_type == "regex"
    std::string lora_name;            // optional per-request LoRA adapter name ("none" disables default)
    float lora_scale = -1.0f;         // <0 uses adapter default_scale; 0 disables
    int priority = 1;                 // 2 = high/interactive, 1 = normal, 0 = low/background
    int timeout_ms = 0;               // 0 = no per-request deadline; >0 cancels generation after timeout_ms
    std::function<bool()> is_cancelled;

    bool has_penalties() const {
        return presence_penalty != 0.0f || frequency_penalty != 0.0f ||
               (repetition_penalty > 0.0f && std::fabs(repetition_penalty - 1.0f) > 1e-5f);
    }
};

// Fast non-blocking peer disconnect detector (<1 us via poll + MSG_PEEK).
// Returns true if the remote peer has closed/reset the TCP connection.
inline bool socket_is_disconnected(int fd) {
    if (fd < 0) return true;
    struct pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN | POLLRDHUP;
    int r = ::poll(&pfd, 1, 0);
    if (r < 0) return false; // transient EINTR
    if (r == 0) return false;
    if (pfd.revents & (POLLERR | POLLHUP | POLLNVAL | POLLRDHUP)) return true;
    if (pfd.revents & POLLIN) {
        char b = 0;
        ssize_t n = ::recv(fd, &b, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true; // clean EOF from peer
    }
    return false;
}

// Normalize OpenAI/vLLM/Qwen4 reasoning_effort values into Qwen4's trained levels:
// ("off", "low", "high", "xhigh"). Maps OpenAI "none"->"off", "minimal"/"medium"->"low".
inline std::string normalize_qwen4_reasoning_effort(const std::string& raw) {
    std::string s;
    for (unsigned char c : raw) {
        if (!std::isspace(c)) s.push_back(char(std::tolower(c)));
    }
    if (s.empty()) return {};
    if (s == "off" || s == "none" || s == "disabled" || s == "false" || s == "0") return "off";
    if (s == "low" || s == "minimal" || s == "medium" || s == "med") return "low";
    if (s == "high") return "high";
    if (s == "xhigh" || s == "max" || s == "very_high" || s == "veryhigh") return "xhigh";
    return {};
}

// Prefix-aware free-slot selector for 2-slot continuous batching:
//  1. Prefer a free slot whose cached prefix matches prompt_ids (longest match wins -> 100% KV/GDN hit!).
//  2. On a miss, pick the free slot with the SMALLEST cached prefix (empty slot first),
//     so tiny/unrelated requests never evict a long active session (e.g. 110K Hermes context).
inline int select_best_free_slot(const std::vector<int32_t>& prompt_ids,
                                 bool has_images,
                                 const bool slot_active[2],
                                 const std::vector<int32_t> cached_prefix[2],
                                 int n_slots) {
    int best_hit_sid = -1;
    size_t best_hit_len = 0;
    int best_evict_sid = -1;
    size_t smallest_cached_len = SIZE_MAX;
    for (int sid = 0; sid < n_slots; ++sid) {
        if (slot_active[sid]) continue;
        const auto& cp = cached_prefix[sid];
        if (!has_images && !cp.empty() && prompt_ids.size() > cp.size() &&
            std::equal(cp.begin(), cp.end(), prompt_ids.begin())) {
            if (cp.size() > best_hit_len) {
                best_hit_len = cp.size();
                best_hit_sid = sid;
            }
        }
        if (cp.size() < smallest_cached_len) {
            smallest_cached_len = cp.size();
            best_evict_sid = sid;
        }
    }
    return (best_hit_sid >= 0) ? best_hit_sid : best_evict_sid;
}

struct TopLogprobEntry {
    std::string token;
    float logprob = 0.0f;
};

struct TokenLogprobInfo {
    std::string token;
    float logprob = 0.0f;
    std::vector<TopLogprobEntry> top_logprobs;
};

struct GenStats {
    std::string content;
    std::string reasoning;
    std::string finish_reason; // "", "stop", "length", "tool_calls", "cancelled"
    int prompt_n = 0;
    int cached_n = 0;
    int pred_n = 0;
    double prompt_ms = 0.0;
    double pred_ms = 0.0;
    int draft_n = 0;
    int draft_accepted = 0;
    bool cancelled = false;
    bool overloaded = false;
    bool timed_out = false;
    std::vector<TokenLogprobInfo> logprobs;
};

// Bounded priority request queue (higher priority first, FIFO among equal priorities)
template <typename T>
struct PriorityRequestQueue {
    std::deque<std::pair<int, T>> items;
    size_t max_size = 64;

    bool try_push(int priority, T item) {
        if (max_size > 0 && items.size() >= max_size) return false;
        items.emplace_back(priority, std::move(item));
        return true;
    }
    bool empty() const { return items.empty(); }
    size_t size() const { return items.size(); }
    bool pop_highest(T& out) {
        if (items.empty()) return false;
        size_t best_idx = 0;
        int best_pri = items[0].first;
        for (size_t i = 1; i < items.size(); ++i) {
            if (items[i].first > best_pri) {
                best_pri = items[i].first;
                best_idx = i;
            }
        }
        out = std::move(items[best_idx].second);
        items.erase(items.begin() + ptrdiff_t(best_idx));
        return true;
    }
};

inline std::string serialize_bytes_array_json(const std::string& s) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < s.size(); ++i) {
        if (i) oss << ",";
        oss << int(uint8_t(s[i]));
    }
    oss << "]";
    return oss.str();
}

inline std::string serialize_chat_logprobs_json(const std::vector<TokenLogprobInfo>& lps) {
    std::ostringstream oss;
    oss << "{\"content\":[";
    for (size_t i = 0; i < lps.size(); ++i) {
        if (i) oss << ",";
        const auto& e = lps[i];
        oss << "{\"token\":\"" << json_escape(e.token) << "\",\"logprob\":" << e.logprob
            << ",\"bytes\":" << serialize_bytes_array_json(e.token) << ",\"top_logprobs\":[";
        for (size_t j = 0; j < e.top_logprobs.size(); ++j) {
            if (j) oss << ",";
            oss << "{\"token\":\"" << json_escape(e.top_logprobs[j].token)
                << "\",\"logprob\":" << e.top_logprobs[j].logprob
                << ",\"bytes\":" << serialize_bytes_array_json(e.top_logprobs[j].token) << "}";
        }
        oss << "]}";
    }
    oss << "]}";
    return oss.str();
}

inline std::string serialize_completion_logprobs_json(const std::vector<TokenLogprobInfo>& lps) {
    std::ostringstream oss;
    oss << "{\"tokens\":[";
    for (size_t i = 0; i < lps.size(); ++i) {
        if (i) oss << ",";
        oss << "\"" << json_escape(lps[i].token) << "\"";
    }
    oss << "],\"token_logprobs\":[";
    for (size_t i = 0; i < lps.size(); ++i) {
        if (i) oss << ",";
        oss << lps[i].logprob;
    }
    oss << "],\"top_logprobs\":[";
    for (size_t i = 0; i < lps.size(); ++i) {
        if (i) oss << ",";
        oss << "{";
        for (size_t j = 0; j < lps[i].top_logprobs.size(); ++j) {
            if (j) oss << ",";
            oss << "\"" << json_escape(lps[i].top_logprobs[j].token) << "\":" << lps[i].top_logprobs[j].logprob;
        }
        oss << "}";
    }
    oss << "]}";
    return oss.str();
}

// Lock-protected Prometheus Histogram with quantile (p50/p95/p99) interpolation
struct PromHistogram {
    std::vector<double> bounds;
    std::vector<uint64_t> counts;
    uint64_t total_count = 0;
    double   total_sum = 0.0;

    explicit PromHistogram(std::vector<double> b)
        : bounds(std::move(b)), counts(bounds.size() + 1, 0) {}

    void observe(double val) {
        if (val < 0.0 || !std::isfinite(val)) return;
        total_count++;
        total_sum += val;
        size_t idx = bounds.size();
        for (size_t i = 0; i < bounds.size(); ++i) {
            if (val <= bounds[i]) { idx = i; break; }
        }
        counts[idx]++;
    }

    double quantile(double q) const {
        if (total_count == 0) return 0.0;
        double target = q * double(total_count);
        uint64_t cum = 0;
        double prev_b = 0.0;
        for (size_t i = 0; i < bounds.size(); ++i) {
            uint64_t next_cum = cum + counts[i];
            if (double(next_cum) >= target) {
                double frac = (counts[i] > 0) ? ((target - double(cum)) / double(counts[i])) : 0.0;
                return prev_b + frac * (bounds[i] - prev_b);
            }
            cum = next_cum;
            prev_b = bounds[i];
        }
        return bounds.empty() ? (total_sum / double(total_count)) : bounds.back();
    }

    void render_prometheus(std::ostringstream& oss, const char* name, const char* help) const {
        oss << "# HELP " << name << " " << help << "\n"
            << "# TYPE " << name << " histogram\n";
        uint64_t cum = 0;
        for (size_t i = 0; i < bounds.size(); ++i) {
            cum += counts[i];
            oss << name << "_bucket{le=\"" << bounds[i] << "\"} " << cum << "\n";
        }
        cum += counts.back();
        oss << name << "_bucket{le=\"+Inf\"} " << cum << "\n"
            << name << "_sum " << total_sum << "\n"
            << name << "_count " << total_count << "\n";
    }

    std::string summary_ms_json() const {
        double avg_ms = (total_count > 0) ? (total_sum * 1000.0 / double(total_count)) : 0.0;
        std::ostringstream o;
        o << "{\"count\":" << total_count
          << ",\"avg_ms\":" << avg_ms
          << ",\"p50_ms\":" << (quantile(0.50) * 1000.0)
          << ",\"p95_ms\":" << (quantile(0.95) * 1000.0)
          << ",\"p99_ms\":" << (quantile(0.99) * 1000.0) << "}";
        return o.str();
    }
};

// Thread-safe Prometheus operational metrics accumulator (counters + latency histograms + label dimensions)
struct ServerMetrics {
    std::atomic<uint64_t> requests_total{0};
    std::atomic<uint64_t> requests_completed{0};
    std::atomic<uint64_t> requests_cancelled{0};
    std::atomic<uint64_t> requests_overloaded{0};
    std::atomic<int64_t>  active_slots{0};
    std::atomic<int64_t>  queued_requests{0};
    std::atomic<uint64_t> prompt_tokens_total{0};
    std::atomic<uint64_t> cached_tokens_total{0};
    std::atomic<uint64_t> generated_tokens_total{0};
    std::atomic<uint64_t> prompt_time_us_total{0};
    std::atomic<uint64_t> gen_time_us_total{0};
    std::atomic<uint64_t> draft_tokens_total{0};
    std::atomic<uint64_t> draft_accepted_total{0};

    struct LabelKey {
        std::string model;
        std::string endpoint;
        int         status = 200;
        std::string user;
        bool operator<(const LabelKey& o) const {
            if (model != o.model) return model < o.model;
            if (endpoint != o.endpoint) return endpoint < o.endpoint;
            if (status != o.status) return status < o.status;
            return user < o.user;
        }
    };
    struct LabelVal {
        uint64_t requests = 0;
        uint64_t prompt_tokens = 0;
        uint64_t completion_tokens = 0;
    };

    mutable std::mutex hist_mu;
    PromHistogram ttft_hist{{0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0}};
    PromHistogram tpot_hist{{0.005, 0.01, 0.02, 0.05, 0.1, 0.25, 0.5}};
    PromHistogram e2e_hist{{0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0, 30.0, 60.0, 120.0}};
    std::map<LabelKey, LabelVal> labeled_counts;

    void record_completion(const GenStats& st) {
        if (st.cancelled) requests_cancelled.fetch_add(1, std::memory_order_relaxed);
        else              requests_completed.fetch_add(1, std::memory_order_relaxed);
        int eval_n = std::max(0, st.prompt_n - st.cached_n);
        prompt_tokens_total.fetch_add(uint64_t(eval_n), std::memory_order_relaxed);
        cached_tokens_total.fetch_add(uint64_t(std::max(0, st.cached_n)), std::memory_order_relaxed);
        generated_tokens_total.fetch_add(uint64_t(std::max(0, st.pred_n)), std::memory_order_relaxed);
        prompt_time_us_total.fetch_add(uint64_t(std::max(0.0, st.prompt_ms * 1000.0)), std::memory_order_relaxed);
        gen_time_us_total.fetch_add(uint64_t(std::max(0.0, st.pred_ms * 1000.0)), std::memory_order_relaxed);
        draft_tokens_total.fetch_add(uint64_t(std::max(0, st.draft_n)), std::memory_order_relaxed);
        draft_accepted_total.fetch_add(uint64_t(std::max(0, st.draft_accepted)), std::memory_order_relaxed);

        std::lock_guard<std::mutex> lk(hist_mu);
        if (st.prompt_ms > 0.0) ttft_hist.observe(st.prompt_ms * 1e-3);
        if (st.pred_n > 0 && st.pred_ms > 0.0) tpot_hist.observe((st.pred_ms / double(st.pred_n)) * 1e-3);
        if (st.prompt_ms + st.pred_ms > 0.0) e2e_hist.observe((st.prompt_ms + st.pred_ms) * 1e-3);
    }

    void record_http_request(const std::string& model,
                             const std::string& endpoint,
                             int status,
                             const std::string& user,
                             double e2e_ms,
                             double ttft_ms,
                             int64_t prompt_toks,
                             int64_t comp_toks) {
        requests_total.fetch_add(1, std::memory_order_relaxed);
        if (status >= 200 && status < 400) requests_completed.fetch_add(1, std::memory_order_relaxed);
        if (prompt_toks > 0) prompt_tokens_total.fetch_add(uint64_t(prompt_toks), std::memory_order_relaxed);
        if (comp_toks > 0)   generated_tokens_total.fetch_add(uint64_t(comp_toks), std::memory_order_relaxed);

        std::lock_guard<std::mutex> lk(hist_mu);
        if (e2e_ms > 0.0) e2e_hist.observe(e2e_ms * 1e-3);
        if (ttft_ms > 0.0) ttft_hist.observe(ttft_ms * 1e-3);
        if (comp_toks > 0 && e2e_ms > 0.0) {
            double gen_ms = (ttft_ms > 0.0 && e2e_ms > ttft_ms) ? (e2e_ms - ttft_ms) : e2e_ms;
            if (gen_ms > 0.0) tpot_hist.observe((gen_ms / double(comp_toks)) * 1e-3);
        }
        LabelKey k{model.empty() ? "unknown" : model, endpoint, status, user.empty() ? "anonymous" : user};
        if (labeled_counts.size() < 2048 || labeled_counts.count(k)) {
            auto& v = labeled_counts[k];
            v.requests++;
            if (prompt_toks > 0) v.prompt_tokens += uint64_t(prompt_toks);
            if (comp_toks > 0)   v.completion_tokens += uint64_t(comp_toks);
        }
    }

    std::string summary_json() const {
        std::lock_guard<std::mutex> lk(hist_mu);
        std::map<std::string, LabelVal> by_model;
        for (const auto& kv : labeled_counts) {
            auto& m = by_model[kv.first.model];
            m.requests += kv.second.requests;
            m.prompt_tokens += kv.second.prompt_tokens;
            m.completion_tokens += kv.second.completion_tokens;
        }
        std::ostringstream o;
        o << "{\"requests_total\":" << requests_total.load(std::memory_order_relaxed)
          << ",\"requests_completed\":" << requests_completed.load(std::memory_order_relaxed)
          << ",\"requests_cancelled\":" << requests_cancelled.load(std::memory_order_relaxed)
          << ",\"ttft\":" << ttft_hist.summary_ms_json()
          << ",\"tpot\":" << tpot_hist.summary_ms_json()
          << ",\"e2e\":" << e2e_hist.summary_ms_json()
          << ",\"by_model\":[";
        bool first = true;
        for (const auto& kv : by_model) {
            if (!first) o << ",";
            first = false;
            o << "{\"model\":\"" << json_escape(kv.first) << "\""
              << ",\"requests\":" << kv.second.requests
              << ",\"prompt_tokens\":" << kv.second.prompt_tokens
              << ",\"completion_tokens\":" << kv.second.completion_tokens << "}";
        }
        o << "]}";
        return o.str();
    }

    std::string render_prometheus(const std::string& extra_lines = "") const {
        uint64_t req_tot = requests_total.load(std::memory_order_relaxed);
        uint64_t req_ok  = requests_completed.load(std::memory_order_relaxed);
        uint64_t req_can = requests_cancelled.load(std::memory_order_relaxed);
        int64_t  act     = active_slots.load(std::memory_order_relaxed);
        int64_t  queued  = queued_requests.load(std::memory_order_relaxed);
        uint64_t p_tok   = prompt_tokens_total.load(std::memory_order_relaxed);
        uint64_t c_tok   = cached_tokens_total.load(std::memory_order_relaxed);
        uint64_t g_tok   = generated_tokens_total.load(std::memory_order_relaxed);
        double   p_sec   = prompt_time_us_total.load(std::memory_order_relaxed) * 1e-6;
        double   g_sec   = gen_time_us_total.load(std::memory_order_relaxed) * 1e-6;
        uint64_t d_tot   = draft_tokens_total.load(std::memory_order_relaxed);
        uint64_t d_acc   = draft_accepted_total.load(std::memory_order_relaxed);

        std::ostringstream oss;
        oss << "# HELP helios_requests_total Total text generation requests received.\n"
            << "# TYPE helios_requests_total counter\n"
            << "helios_requests_total " << req_tot << "\n"
            << "# HELP helios_requests_completed_total Total completed text generation requests.\n"
            << "# TYPE helios_requests_completed_total counter\n"
            << "helios_requests_completed_total " << req_ok << "\n"
            << "# HELP helios_requests_cancelled_total Total client-cancelled text generation requests.\n"
            << "# TYPE helios_requests_cancelled_total counter\n"
            << "helios_requests_cancelled_total " << req_can << "\n"
            << "# HELP helios_requests_overloaded_total Total requests rejected due to queue backpressure.\n"
            << "# TYPE helios_requests_overloaded_total counter\n"
            << "helios_requests_overloaded_total " << requests_overloaded.load(std::memory_order_relaxed) << "\n"
            << "# HELP helios_active_slots Current active GPU decode/prefill slots.\n"
            << "# TYPE helios_active_slots gauge\n"
            << "helios_active_slots " << act << "\n"
            << "# HELP helios_queued_requests Current queued text generation requests.\n"
            << "# TYPE helios_queued_requests gauge\n"
            << "helios_queued_requests " << queued << "\n"
            << "# HELP helios_prompt_tokens_evaluated_total Total non-cached prompt tokens evaluated.\n"
            << "# TYPE helios_prompt_tokens_evaluated_total counter\n"
            << "helios_prompt_tokens_evaluated_total " << p_tok << "\n"
            << "# HELP helios_prompt_tokens_cached_total Total prompt tokens served from prefix cache.\n"
            << "# TYPE helios_prompt_tokens_cached_total counter\n"
            << "helios_prompt_tokens_cached_total " << c_tok << "\n"
            << "# HELP helios_generated_tokens_total Total output tokens generated.\n"
            << "# TYPE helios_generated_tokens_total counter\n"
            << "helios_generated_tokens_total " << g_tok << "\n"
            << "# HELP helios_prompt_seconds_total Total seconds spent in prompt evaluation.\n"
            << "# TYPE helios_prompt_seconds_total counter\n"
            << "helios_prompt_seconds_total " << p_sec << "\n"
            << "# HELP helios_generation_seconds_total Total seconds spent in token generation.\n"
            << "# TYPE helios_generation_seconds_total counter\n"
            << "helios_generation_seconds_total " << g_sec << "\n"
            << "# HELP helios_speculative_draft_tokens_total Total speculative draft tokens proposed.\n"
            << "# TYPE helios_speculative_draft_tokens_total counter\n"
            << "helios_speculative_draft_tokens_total " << d_tot << "\n"
            << "# HELP helios_speculative_draft_accepted_total Total speculative draft tokens accepted.\n"
            << "# TYPE helios_speculative_draft_accepted_total counter\n"
            << "helios_speculative_draft_accepted_total " << d_acc << "\n";

        {
            std::lock_guard<std::mutex> lk(hist_mu);
            ttft_hist.render_prometheus(oss, "helios_ttft_seconds", "Time to first token in seconds.");
            tpot_hist.render_prometheus(oss, "helios_tpot_seconds", "Time per output token in seconds.");
            e2e_hist.render_prometheus(oss, "helios_request_duration_seconds", "End-to-end HTTP inference request duration in seconds.");
            if (!labeled_counts.empty()) {
                oss << "# HELP helios_http_requests_total Inference HTTP requests by model, endpoint, status, and user.\n"
                    << "# TYPE helios_http_requests_total counter\n";
                for (const auto& kv : labeled_counts) {
                    oss << "helios_http_requests_total{model=\"" << json_escape(kv.first.model)
                        << "\",endpoint=\"" << json_escape(kv.first.endpoint)
                        << "\",status=\"" << kv.first.status
                        << "\",user=\"" << json_escape(kv.first.user) << "\"} " << kv.second.requests << "\n";
                }
                oss << "# HELP helios_http_tokens_total Inference tokens by model, user, and type.\n"
                    << "# TYPE helios_http_tokens_total counter\n";
                for (const auto& kv : labeled_counts) {
                    if (kv.second.prompt_tokens > 0) {
                        oss << "helios_http_tokens_total{model=\"" << json_escape(kv.first.model)
                            << "\",user=\"" << json_escape(kv.first.user) << "\",type=\"prompt\"} " << kv.second.prompt_tokens << "\n";
                    }
                    if (kv.second.completion_tokens > 0) {
                        oss << "helios_http_tokens_total{model=\"" << json_escape(kv.first.model)
                            << "\",user=\"" << json_escape(kv.first.user) << "\",type=\"completion\"} " << kv.second.completion_tokens << "\n";
                    }
                }
            }
        }
        if (!extra_lines.empty()) oss << extra_lines;
        return oss.str();
    }
};

inline std::string trim_ws(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) a++;
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) b--;
    return s.substr(a, b - a);
}

inline std::string strip_outer_newlines(const std::string& s) {
    size_t a = 0, b = s.size();
    if (a < b && s[a] == '\r') a++;
    if (a < b && s[a] == '\n') a++;
    if (b > a && s[b - 1] == '\n') b--;
    if (b > a && s[b - 1] == '\r') b--;
    return s.substr(a, b - a);
}

inline bool is_strict_json_number(const std::string& s) {
    if (s.empty()) return false;
    size_t i = 0, n = s.size();
    if (s[i] == '-') { i++; if (i >= n) return false; }
    if (s[i] == '0') {
        i++;
    } else if (s[i] >= '1' && s[i] <= '9') {
        while (i < n && s[i] >= '0' && s[i] <= '9') i++;
    } else {
        return false;
    }
    if (i < n && s[i] == '.') {
        i++;
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        while (i < n && s[i] >= '0' && s[i] <= '9') i++;
    }
    if (i < n && (s[i] == 'e' || s[i] == 'E')) {
        i++;
        if (i < n && (s[i] == '+' || s[i] == '-')) i++;
        if (i >= n || s[i] < '0' || s[i] > '9') return false;
        while (i < n && s[i] >= '0' && s[i] <= '9') i++;
    }
    return i == n;
}

inline void parse_tools_and_choice(const JsonVal& root,
                                   std::vector<JsonVal>& tools_out,
                                   std::string& tool_choice_out,
                                   std::string& tool_choice_name_out) {
    tools_out.clear();
    tool_choice_out = "auto";
    tool_choice_name_out.clear();
    if (root.has("tools") && root.at("tools").type == JsonVal::J_ARR) {
        for (const auto& t : root.at("tools").arr) {
            if (t.type != JsonVal::J_OBJ) continue;
            if (t.has("type") && t.at("type").str == "function" && t.has("function")) {
                tools_out.push_back(t);
            } else {
                JsonVal wrapped;
                wrapped.type = JsonVal::J_OBJ;
                JsonVal tp; tp.type = JsonVal::J_STR; tp.str = "function";
                wrapped.obj["type"] = std::move(tp);
                wrapped.obj["function"] = t.has("function") ? t.at("function") : t;
                tools_out.push_back(std::move(wrapped));
            }
        }
    }
    if (root.has("tool_choice")) {
        const auto& tc = root.at("tool_choice");
        if (tc.type == JsonVal::J_STR && !tc.str.empty()) {
            tool_choice_out = tc.str;
        } else if (tc.type == JsonVal::J_OBJ) {
            if (tc.has("function") && tc.at("function").has("name")) {
                tool_choice_out = "function";
                tool_choice_name_out = tc.at("function").at("name").str;
            } else if (tc.has("name")) {
                tool_choice_out = "function";
                tool_choice_name_out = tc.at("name").str;
            }
        }
    }
}

inline std::string render_qwen4_tool_calls_xml(const std::vector<ToolCall>& calls) {
    std::string out;
    for (const auto& tc : calls) {
        out += "<tool_call>\n<function=" + tc.name + ">\n";
        std::string args_str = trim_ws(tc.arguments);
        if (!args_str.empty() && args_str[0] == '{') {
            JsonParser jp{args_str, 0};
            JsonVal obj = jp.parse();
            if (obj.type == JsonVal::J_OBJ) {
                for (const auto& kv : obj.obj) {
                    out += "<parameter=" + kv.first + ">\n";
                    if (kv.second.type == JsonVal::J_STR) out += kv.second.str;
                    else out += json_stringify(kv.second);
                    out += "\n</parameter>\n";
                }
            }
        }
        out += "</function>\n</tool_call>";
    }
    return out;
}

inline std::string coerce_tool_param_json(const std::string& func_name,
                                          const std::string& param_name,
                                          const std::string& raw_val,
                                          const std::vector<JsonVal>& tools) {
    bool has_schema = false;
    bool allow_str = false, allow_num = false, allow_bool = false, allow_null = false, allow_container = false;
    auto record_type = [&](const std::string& t) {
        has_schema = true;
        if (t == "string") allow_str = true;
        else if (t == "number" || t == "integer") allow_num = true;
        else if (t == "boolean") allow_bool = true;
        else if (t == "null") allow_null = true;
        else if (t == "object" || t == "array") allow_container = true;
    };
    for (const auto& t : tools) {
        if (!t.has("function")) continue;
        const auto& fn = t.at("function");
        if (!fn.has("name") || fn.at("name").str != func_name) continue;
        if (fn.has("parameters") && fn.at("parameters").has("properties")) {
            const auto& props = fn.at("parameters").at("properties");
            if (props.has(param_name)) {
                const auto& pspec = props.at(param_name);
                if (pspec.has("type")) {
                    const auto& tv = pspec.at("type");
                    if (tv.type == JsonVal::J_STR) record_type(tv.str);
                    else if (tv.type == JsonVal::J_ARR) {
                        for (const auto& it : tv.arr) if (it.type == JsonVal::J_STR) record_type(it.str);
                    }
                }
            }
        }
        break;
    }

    std::string tr = trim_ws(raw_val);
    if (has_schema && allow_str && !allow_num && !allow_bool && !allow_null && !allow_container) {
        return "\"" + json_escape(raw_val) + "\"";
    }
    if ((!has_schema || allow_bool) && (tr == "true" || tr == "false")) {
        return tr;
    }
    if ((!has_schema || allow_null) && tr == "null") {
        return "null";
    }
    if ((!has_schema || allow_num) && is_strict_json_number(tr)) {
        return tr;
    }
    if ((!has_schema || allow_container) && !tr.empty() && (tr[0] == '{' || tr[0] == '[')) {
        JsonParser jp{tr, 0};
        JsonVal parsed = jp.parse();
        jp.ws();
        if (jp.p == tr.size() && (parsed.type == JsonVal::J_OBJ || parsed.type == JsonVal::J_ARR)) {
            return json_stringify(parsed);
        }
    }
    return "\"" + json_escape(raw_val) + "\"";
}

inline std::string next_tool_call_id(size_t idx) {
    static std::atomic<uint64_t> seq{1};
    static const uint64_t boot_ms = static_cast<uint64_t>(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    uint64_t n = seq.fetch_add(1, std::memory_order_relaxed);
    return "call_" + std::to_string(boot_ms) + "_" + std::to_string(n) + "_" + std::to_string(idx);
}

inline std::vector<ToolCall> parse_atem_tool_calls(const std::string& raw_content,
                                                   const std::vector<JsonVal>& tools,
                                                   std::string& cleaned_content) {
    std::vector<ToolCall> calls;
    cleaned_content.clear();
    const std::string open_tag  = "<atem:function_calls>";
    const std::string close_tag = "</atem:function_calls>";
    size_t pos = 0;
    while (pos < raw_content.size()) {
        size_t s = raw_content.find(open_tag, pos);
        if (s == std::string::npos) {
            cleaned_content.append(raw_content, pos, raw_content.size() - pos);
            break;
        }
        cleaned_content.append(raw_content, pos, s - pos);
        size_t body_start = s + open_tag.size();
        size_t e = raw_content.find(close_tag, body_start);
        size_t next_pos = (e == std::string::npos) ? raw_content.size() : (e + close_tag.size());
        std::string block = raw_content.substr(body_start, (e == std::string::npos ? raw_content.size() : e) - body_start);

        bool parsed_any = false;
        size_t icur = 0;
        while (icur < block.size()) {
            size_t is = block.find("<atem:invoke", icur);
            if (is == std::string::npos) break;
            size_t igt = block.find('>', is);
            if (igt == std::string::npos) break;
            std::string header = block.substr(is, igt - is);
            std::string fname;
            size_t np = header.find("name=\"");
            if (np != std::string::npos) {
                size_t ne = header.find('"', np + 6);
                if (ne != std::string::npos) fname = header.substr(np + 6, ne - (np + 6));
            }
            size_t ie = block.find("</atem:invoke>", igt + 1);
            if (ie == std::string::npos) ie = block.size();
            if (!fname.empty()) {
                std::string args_json = "{";
                bool first_arg = true;
                size_t pcur = igt + 1;
                while (pcur < ie) {
                    size_t ps = block.find("<atem:parameter", pcur);
                    if (ps == std::string::npos || ps >= ie) break;
                    size_t pgt = block.find('>', ps);
                    if (pgt == std::string::npos || pgt >= ie) break;
                    std::string phead = block.substr(ps, pgt - ps);
                    std::string pname;
                    size_t pnp = phead.find("name=\"");
                    if (pnp != std::string::npos) {
                        size_t pne = phead.find('"', pnp + 6);
                        if (pne != std::string::npos) pname = phead.substr(pnp + 6, pne - (pnp + 6));
                    }
                    size_t pe = block.find("</atem:parameter>", pgt + 1);
                    if (pe == std::string::npos || pe > ie) break;
                    std::string pval = block.substr(pgt + 1, pe - (pgt + 1));
                    if (!pname.empty()) {
                        if (!first_arg) args_json += ",";
                        first_arg = false;
                        args_json += "\"" + json_escape(pname) + "\":" +
                                     coerce_tool_param_json(fname, pname, pval, tools);
                    }
                    pcur = pe + 17;
                }
                args_json += "}";
                ToolCall tc;
                tc.id = next_tool_call_id(calls.size());
                tc.name = std::move(fname);
                tc.arguments = std::move(args_json);
                calls.push_back(std::move(tc));
                parsed_any = true;
            }
            icur = (ie < block.size()) ? (ie + 14) : block.size();
        }
        if (!parsed_any) cleaned_content.append(raw_content, s, next_pos - s);
        pos = next_pos;
    }
    if (!calls.empty()) cleaned_content = trim_ws(cleaned_content);
    return calls;
}

inline std::vector<ToolCall> parse_mistral_tool_calls(const std::string& raw_content,
                                                      std::string& cleaned_content) {
    std::vector<ToolCall> calls;
    cleaned_content.clear();
    const std::string tag = "[TOOL_CALLS]";
    const std::string args_tag = "[ARGS]";
    size_t pos = 0;
    while (pos < raw_content.size()) {
        size_t s = raw_content.find(tag, pos);
        if (s == std::string::npos) {
            cleaned_content.append(raw_content, pos, raw_content.size() - pos);
            break;
        }
        cleaned_content.append(raw_content, pos, s - pos);
        size_t name_start = s + tag.size();
        size_t ap = raw_content.find(args_tag, name_start);
        if (ap == std::string::npos) {
            cleaned_content.append(raw_content, s, raw_content.size() - s);
            break;
        }
        std::string fname = trim_ws(raw_content.substr(name_start, ap - name_start));
        size_t jstart = ap + args_tag.size();
        while (jstart < raw_content.size() && std::isspace((unsigned char)raw_content[jstart])) jstart++;
        size_t jend = jstart;
        if (jstart < raw_content.size() && (raw_content[jstart] == '{' || raw_content[jstart] == '[')) {
            int depth = 0;
            bool in_str = false, esc = false;
            for (; jend < raw_content.size(); ++jend) {
                char c = raw_content[jend];
                if (in_str) {
                    if (esc) esc = false;
                    else if (c == '\\') esc = true;
                    else if (c == '"') in_str = false;
                } else {
                    if (c == '"') in_str = true;
                    else if (c == '{' || c == '[') depth++;
                    else if (c == '}' || c == ']') {
                        depth--;
                        if (depth == 0) { jend++; break; }
                    }
                }
            }
        } else {
            size_t nxt = raw_content.find(tag, jstart);
            jend = (nxt == std::string::npos) ? raw_content.size() : nxt;
        }
        std::string args = trim_ws(raw_content.substr(jstart, jend - jstart));
        if (args.empty()) args = "{}";
        if (!fname.empty()) {
            ToolCall tc;
            tc.id = next_tool_call_id(calls.size());
            tc.name = std::move(fname);
            tc.arguments = std::move(args);
            calls.push_back(std::move(tc));
        }
        pos = jend;
    }
    if (!calls.empty()) cleaned_content = trim_ws(cleaned_content);
    return calls;
}

inline std::vector<ToolCall> parse_qwen_tool_calls(const std::string& raw_content,
                                                   const std::vector<JsonVal>& tools,
                                                   std::string& cleaned_content) {
    if (raw_content.find("<atem:function_calls>") != std::string::npos) {
        return parse_atem_tool_calls(raw_content, tools, cleaned_content);
    }
    if (raw_content.find("[TOOL_CALLS]") != std::string::npos) {
        return parse_mistral_tool_calls(raw_content, cleaned_content);
    }
    std::vector<ToolCall> calls;
    cleaned_content.clear();
    const std::string open_tag = "<tool_call>";
    const std::string close_tag = "</tool_call>";

    size_t pos = 0;
    while (pos < raw_content.size()) {
        size_t s = raw_content.find(open_tag, pos);
        if (s == std::string::npos) {
            cleaned_content.append(raw_content, pos, raw_content.size() - pos);
            break;
        }
        cleaned_content.append(raw_content, pos, s - pos);
        size_t body_start = s + open_tag.size();
        size_t e = raw_content.find(close_tag, body_start);
        size_t next_pos = (e == std::string::npos) ? raw_content.size() : (e + close_tag.size());
        std::string block = raw_content.substr(body_start, (e == std::string::npos ? raw_content.size() : e) - body_start);
        std::string tr_block = trim_ws(block);

        bool parsed_one = false;
        // Format 1: Native Qwen4 XML: <function=NAME> <parameter=K>V</parameter> </function>
        size_t fpos = block.find("<function=");
        if (fpos != std::string::npos) {
            size_t fn_gt = block.find('>', fpos + 10);
            if (fn_gt != std::string::npos) {
                std::string func_name = trim_ws(block.substr(fpos + 10, fn_gt - (fpos + 10)));
                size_t fn_end = block.find("</function>", fn_gt + 1);
                if (fn_end == std::string::npos) fn_end = block.size();
                if (!func_name.empty()) {
                    std::string args_json = "{";
                    bool first_arg = true;
                    size_t pcur = fn_gt + 1;
                    while (pcur < fn_end) {
                        size_t ps = block.find("<parameter=", pcur);
                        if (ps == std::string::npos || ps >= fn_end) break;
                        size_t pgt = block.find('>', ps + 11);
                        if (pgt == std::string::npos || pgt >= fn_end) break;
                        std::string pname = trim_ws(block.substr(ps + 11, pgt - (ps + 11)));
                        size_t pe = block.find("</parameter>", pgt + 1);
                        if (pe == std::string::npos || pe > fn_end) break;
                        std::string pval = strip_outer_newlines(block.substr(pgt + 1, pe - (pgt + 1)));
                        if (!pname.empty()) {
                            if (!first_arg) args_json += ",";
                            first_arg = false;
                            args_json += "\"" + json_escape(pname) + "\":" +
                                         coerce_tool_param_json(func_name, pname, pval, tools);
                        }
                        pcur = pe + 12;
                    }
                    args_json += "}";
                    ToolCall tc;
                    tc.id = next_tool_call_id(calls.size());
                    tc.name = std::move(func_name);
                    tc.arguments = std::move(args_json);
                    calls.push_back(std::move(tc));
                    parsed_one = true;
                }
            }
        }
        // Format 2: Qwen3 JSON fallback: {"name":"...", "arguments":{...}}
        if (!parsed_one && !tr_block.empty() && tr_block[0] == '{') {
            JsonParser jp{tr_block, 0};
            JsonVal obj = jp.parse();
            if (obj.type == JsonVal::J_OBJ && obj.has("name") && !obj.at("name").str.empty()) {
                ToolCall tc;
                tc.id = next_tool_call_id(calls.size());
                tc.name = obj.at("name").str;
                if (obj.has("arguments")) {
                    const auto& av = obj.at("arguments");
                    if (av.type == JsonVal::J_STR) tc.arguments = av.str.empty() ? "{}" : av.str;
                    else if (av.type == JsonVal::J_OBJ) tc.arguments = json_stringify(av);
                    else tc.arguments = "{}";
                } else {
                    tc.arguments = "{}";
                }
                calls.push_back(std::move(tc));
                parsed_one = true;
            }
        }
        if (!parsed_one) {
            // Unrecognized block: preserve raw text so nothing is silently lost
            cleaned_content.append(raw_content, s, next_pos - s);
        }
        pos = next_pos;
    }

    if (!calls.empty()) {
        cleaned_content = trim_ws(cleaned_content);
    }
    return calls;
}

inline std::string serialize_tool_calls_json(const std::vector<ToolCall>& calls, bool include_index) {
    std::ostringstream oss;
    oss << "[";
    for (size_t i = 0; i < calls.size(); ++i) {
        if (i) oss << ",";
        oss << "{";
        if (include_index) oss << "\"index\":" << i << ",";
        oss << "\"id\":\"" << json_escape(calls[i].id) << "\","
            << "\"type\":\"function\","
            << "\"function\":{\"name\":\"" << json_escape(calls[i].name) << "\","
            << "\"arguments\":\"" << json_escape(calls[i].arguments) << "\"}}";
    }
    oss << "]";
    return oss.str();
}

inline bool is_tool_param_string_only(const std::string& func_name,
                                      const std::string& param_name,
                                      const std::vector<JsonVal>& tools) {
    for (const auto& t : tools) {
        if (!t.has("function")) continue;
        const auto& fn = t.at("function");
        if (!fn.has("name") || fn.at("name").str != func_name) continue;
        if (fn.has("parameters") && fn.at("parameters").has("properties")) {
            const auto& props = fn.at("parameters").at("properties");
            if (props.has(param_name) && props.at(param_name).has("type")) {
                const auto& tv = props.at(param_name).at("type");
                if (tv.type == JsonVal::J_STR) return tv.str == "string";
                if (tv.type == JsonVal::J_ARR && tv.arr.size() == 1 && tv.arr[0].type == JsonVal::J_STR) {
                    return tv.arr[0].str == "string";
                }
            }
        }
        break;
    }
    return false;
}

// Real-time incremental parser for Qwen4 XML & Qwen3 JSON <tool_call> blocks.
// Emits text deltas, tool_start (id+name), and incremental JSON argument deltas as tokens stream in.
class StreamingToolCallParser {
public:
    std::function<void(const std::string&)> on_text;
    std::function<void(size_t, const std::string&, const std::string&)> on_tool_start;
    std::function<void(size_t, const std::string&)> on_tool_args_delta;
    std::function<void(size_t)> on_tool_end;

    std::vector<ToolCall> completed_calls;
    std::string emitted_text;

    explicit StreamingToolCallParser(const std::vector<JsonVal>& tools, std::string id_prefix = "call_")
        : tools_(tools), id_prefix_(std::move(id_prefix)) {}

    void feed(const std::string& chunk) {
        if (chunk.empty()) return;
        buf_ += chunk;
        process();
    }

    void finish() {
        process();
        if (state_ == State::TEXT) {
            if (!buf_.empty()) emit_text(buf_);
            buf_.clear();
        } else if (state_ == State::XML_PARAM_VAL_STR) {
            // Strip up to one trailing newline and close string + object
            if (!buf_.empty() && buf_.back() == '\n') buf_.pop_back();
            if (!buf_.empty()) emit_args(json_escape(buf_));
            buf_.clear();
            emit_args("\"}");
            finish_current_tool();
        } else if (state_ == State::XML_PARAM_VAL_BUF) {
            std::string coerced = coerce_tool_param_json(cur_call_.name, cur_param_, strip_outer_newlines(buf_), tools_);
            buf_.clear();
            std::string frag = (first_param_ ? "" : ",") + std::string("\"") + json_escape(cur_param_) + "\":" + coerced;
            first_param_ = false;
            emit_args(frag);
            emit_args("}");
            finish_current_tool();
        } else if (state_ == State::XML_WAIT_PARAM || state_ == State::XML_PARAM_NAME) {
            emit_args("}");
            finish_current_tool();
        } else if (state_ == State::JSON_BODY) {
            flush_json_block(buf_);
            buf_.clear();
        } else if (state_ == State::ATEM_BODY) {
            flush_atem_block(buf_);
            buf_.clear();
        } else if (state_ == State::MISTRAL_NAME) {
            if (!buf_.empty()) emit_text("[TOOL_CALLS]" + buf_);
            buf_.clear();
        } else if (state_ == State::MISTRAL_ARGS) {
            if (!buf_.empty()) emit_args(buf_);
            buf_.clear();
            finish_current_tool();
        } else if (state_ == State::IN_CALL_DETECT || state_ == State::XML_FUNC_NAME) {
            if (!buf_.empty()) emit_text("<tool_call>" + buf_);
            buf_.clear();
        }
        state_ = State::TEXT;
    }

    bool has_tool_calls() const { return !completed_calls.empty(); }

private:
    enum class State {
        TEXT,
        IN_CALL_DETECT,
        XML_FUNC_NAME,
        XML_WAIT_PARAM,
        XML_PARAM_NAME,
        XML_PARAM_VAL_STR,
        XML_PARAM_VAL_BUF,
        XML_AFTER_FUNC,
        JSON_BODY,
        JSON_STREAM_ARGS,
        ATEM_BODY,
        MISTRAL_NAME,
        MISTRAL_ARGS
    };

    const std::vector<JsonVal>& tools_;
    std::string id_prefix_;
    State state_ = State::TEXT;
    std::string buf_;
    ToolCall cur_call_;
    size_t cur_index_ = 0;
    bool first_param_ = true;
    bool param_leading_nl_done_ = false;
    std::string cur_param_;
    int json_brace_depth_ = 0;
    bool json_in_str_ = false;
    bool json_esc_ = false;

    static size_t trailing_prefix_len(const std::string& s, const std::string& tag) {
        size_t max_k = std::min(s.size(), tag.size() - 1);
        for (size_t k = max_k; k >= 1; --k) {
            if (s.compare(s.size() - k, k, tag, 0, k) == 0) return k;
        }
        return 0;
    }

    std::string make_id(size_t idx) const {
        std::string raw = next_tool_call_id(idx);
        if (id_prefix_ != "call_" && raw.rfind("call_", 0) == 0) {
            return id_prefix_ + raw.substr(5);
        }
        return raw;
    }

    void emit_text(const std::string& t) {
        if (t.empty()) return;
        emitted_text += t;
        if (on_text) on_text(t);
    }

    void start_tool(const std::string& name) {
        cur_index_ = completed_calls.size();
        cur_call_ = ToolCall{};
        cur_call_.id = make_id(cur_index_);
        cur_call_.name = name;
        cur_call_.arguments.clear();
        first_param_ = true;
        if (on_tool_start) on_tool_start(cur_index_, cur_call_.id, cur_call_.name);
    }

    void emit_args(const std::string& delta) {
        if (delta.empty()) return;
        cur_call_.arguments += delta;
        if (on_tool_args_delta) on_tool_args_delta(cur_index_, delta);
    }

    void finish_current_tool() {
        completed_calls.push_back(cur_call_);
        if (on_tool_end) on_tool_end(cur_index_);
        cur_call_ = ToolCall{};
    }

    void flush_json_block(const std::string& block) {
        std::string tr = trim_ws(block);
        if (!tr.empty() && tr[0] == '{') {
            JsonParser jp{tr, 0};
            JsonVal obj = jp.parse();
            if (obj.type == JsonVal::J_OBJ && obj.has("name") && !obj.at("name").str.empty()) {
                start_tool(obj.at("name").str);
                std::string args = "{}";
                if (obj.has("arguments")) {
                    const auto& av = obj.at("arguments");
                    if (av.type == JsonVal::J_STR) args = av.str.empty() ? "{}" : av.str;
                    else if (av.type == JsonVal::J_OBJ) args = json_stringify(av);
                }
                emit_args(args);
                finish_current_tool();
                return;
            }
        }
        // Unrecognized block: preserve raw text
        emit_text("<tool_call>" + block + "</tool_call>");
    }

    void flush_atem_block(const std::string& block) {
        std::string wrapped = "<atem:function_calls>" + block + "</atem:function_calls>";
        std::string cleaned;
        auto parsed = parse_atem_tool_calls(wrapped, tools_, cleaned);
        if (!parsed.empty()) {
            for (const auto& tc : parsed) {
                start_tool(tc.name);
                emit_args(tc.arguments);
                finish_current_tool();
            }
            return;
        }
        emit_text(wrapped);
    }

    void process() {
        static const std::string kOpenTag      = "<tool_call>";
        static const std::string kCloseTag     = "</tool_call>";
        static const std::string kAtemOpen     = "<atem:function_calls>";
        static const std::string kAtemClose    = "</atem:function_calls>";
        static const std::string kMistralOpen  = "[TOOL_CALLS]";
        static const std::string kMistralArgs  = "[ARGS]";
        static const std::string kFuncOpen     = "<function=";
        static const std::string kFuncClose    = "</function>";
        static const std::string kParamOpen    = "<parameter=";
        static const std::string kParamClose   = "</parameter>";

        while (true) {
            if (state_ == State::TEXT) {
                size_t p_qwen = buf_.find(kOpenTag);
                size_t p_atem = buf_.find(kAtemOpen);
                size_t p_mist = buf_.find(kMistralOpen);
                size_t p = std::min({p_qwen, p_atem, p_mist});
                if (p != std::string::npos) {
                    if (p > 0) emit_text(buf_.substr(0, p));
                    if (p == p_qwen) {
                        buf_.erase(0, p + kOpenTag.size());
                        state_ = State::IN_CALL_DETECT;
                    } else if (p == p_atem) {
                        buf_.erase(0, p + kAtemOpen.size());
                        state_ = State::ATEM_BODY;
                    } else {
                        buf_.erase(0, p + kMistralOpen.size());
                        state_ = State::MISTRAL_NAME;
                    }
                    continue;
                }
                size_t hold = std::max({trailing_prefix_len(buf_, kOpenTag),
                                        trailing_prefix_len(buf_, kAtemOpen),
                                        trailing_prefix_len(buf_, kMistralOpen)});
                if (buf_.size() > hold) {
                    emit_text(buf_.substr(0, buf_.size() - hold));
                    buf_.erase(0, buf_.size() - hold);
                }
                break;
            }
            if (state_ == State::ATEM_BODY) {
                size_t ce = buf_.find(kAtemClose);
                if (ce == std::string::npos) break;
                std::string blk = buf_.substr(0, ce);
                buf_.erase(0, ce + kAtemClose.size());
                flush_atem_block(blk);
                state_ = State::TEXT;
                continue;
            }
            if (state_ == State::MISTRAL_NAME) {
                size_t ap = buf_.find(kMistralArgs);
                if (ap == std::string::npos) break;
                std::string fname = trim_ws(buf_.substr(0, ap));
                buf_.erase(0, ap + kMistralArgs.size());
                start_tool(fname);
                json_brace_depth_ = 0;
                json_in_str_ = false;
                json_esc_ = false;
                state_ = State::MISTRAL_ARGS;
                continue;
            }
            if (state_ == State::MISTRAL_ARGS) {
                size_t i = 0;
                if (json_brace_depth_ == 0) {
                    while (i < buf_.size() && std::isspace((unsigned char)buf_[i])) i++;
                    if (i > 0) buf_.erase(0, i);
                    if (buf_.empty()) break;
                }
                size_t emit_end = 0;
                bool done = false;
                for (size_t k = 0; k < buf_.size(); ++k) {
                    char c = buf_[k];
                    if (json_in_str_) {
                        if (json_esc_) json_esc_ = false;
                        else if (c == '\\') json_esc_ = true;
                        else if (c == '"') json_in_str_ = false;
                    } else {
                        if (c == '"') json_in_str_ = true;
                        else if (c == '{' || c == '[') json_brace_depth_++;
                        else if (c == '}' || c == ']') {
                            json_brace_depth_--;
                            if (json_brace_depth_ <= 0) {
                                emit_end = k + 1;
                                done = true;
                                break;
                            }
                        }
                    }
                    emit_end = k + 1;
                }
                if (emit_end > 0) {
                    emit_args(buf_.substr(0, emit_end));
                    buf_.erase(0, emit_end);
                }
                if (done) {
                    finish_current_tool();
                    state_ = State::TEXT;
                    continue;
                }
                break;
            }
            if (state_ == State::IN_CALL_DETECT) {
                size_t i = 0;
                while (i < buf_.size() && std::isspace(static_cast<unsigned char>(buf_[i]))) i++;
                if (i > 0) buf_.erase(0, i);
                if (buf_.empty()) break;
                if (buf_[0] == '{') {
                    state_ = State::JSON_BODY;
                    continue;
                }
                if (buf_.rfind(kFuncOpen, 0) == 0) {
                    buf_.erase(0, kFuncOpen.size());
                    state_ = State::XML_FUNC_NAME;
                    continue;
                }
                if (buf_.size() < kFuncOpen.size() && kFuncOpen.rfind(buf_, 0) == 0) {
                    break; // wait for more bytes of "<function="
                }
                size_t close_p = buf_.find(kCloseTag);
                if (close_p != std::string::npos) {
                    emit_text(kOpenTag + buf_.substr(0, close_p + kCloseTag.size()));
                    buf_.erase(0, close_p + kCloseTag.size());
                    state_ = State::TEXT;
                    continue;
                }
                break;
            }
            if (state_ == State::XML_FUNC_NAME) {
                size_t gt = buf_.find('>');
                if (gt == std::string::npos) break;
                std::string fname = trim_ws(buf_.substr(0, gt));
                buf_.erase(0, gt + 1);
                start_tool(fname);
                emit_args("{");
                state_ = State::XML_WAIT_PARAM;
                continue;
            }
            if (state_ == State::XML_WAIT_PARAM) {
                size_t pp = buf_.find(kParamOpen);
                size_t fp = buf_.find(kFuncClose);
                size_t cp = buf_.find(kCloseTag);
                size_t first_pos = std::min({pp, fp, cp});
                if (first_pos == std::string::npos) {
                    // Drop leading whitespace while keeping enough tail for partial tags
                    size_t keep = std::max({trailing_prefix_len(buf_, kParamOpen),
                                            trailing_prefix_len(buf_, kFuncClose),
                                            trailing_prefix_len(buf_, kCloseTag)});
                    if (buf_.size() > keep) buf_.erase(0, buf_.size() - keep);
                    break;
                }
                if (pp == first_pos) {
                    buf_.erase(0, pp + kParamOpen.size());
                    state_ = State::XML_PARAM_NAME;
                    continue;
                }
                if (fp == first_pos) {
                    buf_.erase(0, fp + kFuncClose.size());
                    emit_args("}");
                    finish_current_tool();
                    state_ = State::XML_AFTER_FUNC;
                    continue;
                }
                // cp == first_pos
                buf_.erase(0, cp + kCloseTag.size());
                emit_args("}");
                finish_current_tool();
                state_ = State::TEXT;
                continue;
            }
            if (state_ == State::XML_PARAM_NAME) {
                size_t gt = buf_.find('>');
                if (gt == std::string::npos) break;
                cur_param_ = trim_ws(buf_.substr(0, gt));
                buf_.erase(0, gt + 1);
                param_leading_nl_done_ = false;
                if (is_tool_param_string_only(cur_call_.name, cur_param_, tools_)) {
                    std::string pfx = (first_param_ ? "" : ",") + std::string("\"") + json_escape(cur_param_) + "\":\"";
                    first_param_ = false;
                    emit_args(pfx);
                    state_ = State::XML_PARAM_VAL_STR;
                } else {
                    state_ = State::XML_PARAM_VAL_BUF;
                }
                continue;
            }
            if (state_ == State::XML_PARAM_VAL_STR) {
                if (!param_leading_nl_done_) {
                    if (buf_.empty()) break;
                    if (buf_[0] == '\r') {
                        if (buf_.size() < 2) break;
                        if (buf_[1] == '\n') buf_.erase(0, 2);
                    } else if (buf_[0] == '\n') {
                        buf_.erase(0, 1);
                    }
                    param_leading_nl_done_ = true;
                }
                size_t pe = buf_.find(kParamClose);
                if (pe != std::string::npos) {
                    std::string tail = buf_.substr(0, pe);
                    if (!tail.empty() && tail.back() == '\n') {
                        tail.pop_back();
                        if (!tail.empty() && tail.back() == '\r') tail.pop_back();
                    }
                    if (!tail.empty()) emit_args(json_escape(tail));
                    emit_args("\"");
                    buf_.erase(0, pe + kParamClose.size());
                    state_ = State::XML_WAIT_PARAM;
                    continue;
                }
                // Hold back trailing prefix of "</parameter>" PLUS up to 2 bytes ("\r\n") in case a newline precedes "</parameter>"
                size_t hold = trailing_prefix_len(buf_, kParamClose);
                if (hold == 0 && !buf_.empty() && (buf_.back() == '\n' || buf_.back() == '\r')) {
                    hold = (buf_.size() >= 2 && buf_[buf_.size() - 2] == '\r' && buf_.back() == '\n') ? 2 : 1;
                } else if (hold > 0 && buf_.size() > hold) {
                    size_t before = buf_.size() - hold - 1;
                    if (buf_[before] == '\n') {
                        hold += 1;
                        if (before > 0 && buf_[before - 1] == '\r') hold += 1;
                    }
                }
                if (buf_.size() > hold) {
                    emit_args(json_escape(buf_.substr(0, buf_.size() - hold)));
                    buf_.erase(0, buf_.size() - hold);
                }
                break;
            }
            if (state_ == State::XML_PARAM_VAL_BUF) {
                size_t pe = buf_.find(kParamClose);
                if (pe == std::string::npos) break;
                std::string raw_val = strip_outer_newlines(buf_.substr(0, pe));
                buf_.erase(0, pe + kParamClose.size());
                if (!cur_param_.empty()) {
                    std::string coerced = coerce_tool_param_json(cur_call_.name, cur_param_, raw_val, tools_);
                    std::string frag = (first_param_ ? "" : ",") + std::string("\"") + json_escape(cur_param_) + "\":" + coerced;
                    first_param_ = false;
                    emit_args(frag);
                }
                state_ = State::XML_WAIT_PARAM;
                continue;
            }
            if (state_ == State::XML_AFTER_FUNC) {
                size_t cp = buf_.find(kCloseTag);
                if (cp == std::string::npos) {
                    size_t hold = trailing_prefix_len(buf_, kCloseTag);
                    if (buf_.size() > hold) buf_.erase(0, buf_.size() - hold);
                    break;
                }
                buf_.erase(0, cp + kCloseTag.size());
                state_ = State::TEXT;
                continue;
            }
            if (state_ == State::JSON_BODY) {
                // Opportunistically start streaming once `"name": "..."` and `"arguments": {` appear
                size_t name_k = buf_.find("\"name\"");
                size_t args_k = (name_k != std::string::npos) ? buf_.find("\"arguments\"", name_k + 6) : std::string::npos;
                if (args_k != std::string::npos) {
                    size_t colon = buf_.find(':', args_k + 11);
                    if (colon != std::string::npos) {
                        size_t j = colon + 1;
                        while (j < buf_.size() && std::isspace(static_cast<unsigned char>(buf_[j]))) j++;
                        if (j < buf_.size() && buf_[j] == '{') {
                            // Extract tool name cleanly via JsonParser
                            size_t nc = buf_.find(':', name_k + 6);
                            if (nc != std::string::npos && nc < args_k) {
                                JsonParser np{buf_, nc + 1};
                                JsonVal nv = np.parse();
                                if (nv.type == JsonVal::J_STR && !nv.str.empty()) {
                                    start_tool(nv.str);
                                    buf_.erase(0, j);
                                    json_brace_depth_ = 0;
                                    json_in_str_ = false;
                                    json_esc_ = false;
                                    state_ = State::JSON_STREAM_ARGS;
                                    continue;
                                }
                            }
                        }
                    }
                }
                size_t cp = buf_.find(kCloseTag);
                if (cp == std::string::npos) break;
                std::string blk = buf_.substr(0, cp);
                buf_.erase(0, cp + kCloseTag.size());
                flush_json_block(blk);
                state_ = State::TEXT;
                continue;
            }
            if (state_ == State::JSON_STREAM_ARGS) {
                size_t emit_end = 0;
                bool closed = false;
                for (size_t i = 0; i < buf_.size(); ++i) {
                    char c = buf_[i];
                    if (json_in_str_) {
                        if (json_esc_) json_esc_ = false;
                        else if (c == '\\') json_esc_ = true;
                        else if (c == '"') json_in_str_ = false;
                    } else {
                        if (c == '"') json_in_str_ = true;
                        else if (c == '{') json_brace_depth_++;
                        else if (c == '}') {
                            json_brace_depth_--;
                            if (json_brace_depth_ == 0) {
                                emit_end = i + 1;
                                closed = true;
                                break;
                            }
                        }
                    }
                    emit_end = i + 1;
                }
                if (emit_end > 0) {
                    emit_args(buf_.substr(0, emit_end));
                    buf_.erase(0, emit_end);
                }
                if (closed) {
                    finish_current_tool();
                    state_ = State::XML_AFTER_FUNC;
                    continue;
                }
                break;
            }
        }
    }
};

inline std::string format_qwen4_prompt(const std::vector<ChatMessage>& msgs,
                                       bool enable_thinking,
                                       const std::vector<JsonVal>& tools = {},
                                       const std::string& tool_choice = "auto",
                                       const std::string& tool_choice_name = "",
                                       const std::string& reasoning_effort = "",
                                       bool emit_effort_header = true,
                                       size_t* sys_boundary_byte_out = nullptr) {
    std::string out;
    bool active_tools = !tools.empty() && tool_choice != "none";
    std::string eff = normalize_qwen4_reasoning_effort(reasoning_effort);
    if (!enable_thinking) {
        eff = "off";
    } else if (eff.empty() || eff == "off") {
        eff = "low";
    }
    if (emit_effort_header || active_tools) {
        // Match native Qwen4-35B-A3B GGUF Jinja chat_template verbatim:
        // always emit "Reasoning effort is set to <effort>." followed by optional tools block.
        out += "<|im_start|>system\n";
        if (emit_effort_header) {
            out += "Reasoning effort is set to " + eff + ".";
            if (active_tools) out += "\n\n";
        }
        if (active_tools) {
            out += "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
                   "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n";
            bool filtered = false;
            if (tool_choice == "function" && !tool_choice_name.empty()) {
                for (const auto& t : tools) {
                    if (t.has("function") && t.at("function").has("name") &&
                        t.at("function").at("name").str == tool_choice_name) {
                        out += json_stringify(t) + "\n";
                        filtered = true;
                    }
                }
            }
            if (!filtered) {
                for (const auto& t : tools) {
                    out += json_stringify(t) + "\n";
                }
            }
            out += "</tools>\n\nIf you choose to call a function, use exactly this format:\n"
                   "<tool_call>\n<function={function-name}>\n<parameter={parameter-name}>\n"
                   "{parameter-value}\n</parameter>\n</function>\n</tool_call>";
            if (tool_choice == "required") {
                out += "\n\nYou MUST call at least one of the provided functions to assist with the user query.";
            } else if (tool_choice == "function" && !tool_choice_name.empty()) {
                out += "\n\nYou MUST call the function " + tool_choice_name + ".";
            }
        }
        out += "<|im_end|>\n";
    }

    // Reorder consecutive text-only tool-result runs to match assistant tool_calls[].id order (Qwen4 template)
    std::vector<const ChatMessage*> ordered;
    ordered.reserve(msgs.size());
    std::vector<std::string> last_call_ids;
    std::vector<std::pair<int, const ChatMessage*>> pending_tools;
    bool pending_unresolved = false;
    auto flush_pending = [&]() {
        if (pending_tools.empty()) return;
        if (!pending_unresolved) {
            std::stable_sort(pending_tools.begin(), pending_tools.end(),
                             [](const auto& a, const auto& b) { return a.first < b.first; });
        }
        for (const auto& p : pending_tools) ordered.push_back(p.second);
        pending_tools.clear();
        pending_unresolved = false;
    };
    for (const auto& m : msgs) {
        if (m.role != "tool") {
            flush_pending();
            if (m.role == "assistant") {
                last_call_ids.clear();
                for (const auto& tc : m.tool_calls) {
                    if (!tc.id.empty()) last_call_ids.push_back(tc.id);
                }
            }
            ordered.push_back(&m);
        } else {
            int pos_idx = -1;
            if (!m.tool_call_id.empty()) {
                for (size_t i = 0; i < last_call_ids.size(); ++i) {
                    if (last_call_ids[i] == m.tool_call_id) { pos_idx = int(i); break; }
                }
            }
            if (pos_idx < 0 || !m.image_urls.empty()) pending_unresolved = true;
            pending_tools.push_back({pos_idx, &m});
        }
    }
    flush_pending();

    size_t sys_boundary_byte = out.size();
    bool in_leading_sys = true;
    for (const ChatMessage* mp : ordered) {
        const auto& m = *mp;
        if (m.role == "system" || m.role == "developer") {
            out += "<|im_start|>system\n" + m.content + "<|im_end|>\n";
            if (in_leading_sys) sys_boundary_byte = out.size();
        } else if (m.role == "user") {
            in_leading_sys = false;
            out += "<|im_start|>user\n" + m.content + "<|im_end|>\n";
        } else if (m.role == "assistant") {
            in_leading_sys = false;
            out += "<|im_start|>assistant\n<think>" + m.reasoning + "</think>" + m.content;
            if (!m.tool_calls.empty()) {
                out += render_qwen4_tool_calls_xml(m.tool_calls);
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            in_leading_sys = false;
            out += "<|im_start|>tool\n" + m.content + "\n<|im_end|>\n";
        }
    }
    if (sys_boundary_byte_out) *sys_boundary_byte_out = sys_boundary_byte;
    out += "<|im_start|>assistant\n<think>";
    if (!enable_thinking) out += "</think>";
    return out;
}

enum class ChatFormat {
    QWEN4        = 0,
    MUSE_GLIMMER = 1,
    NEMOCHONK    = 2,
    DORY2        = 3
};

inline std::string muse_glimmer_esc(const std::string& v) {
    std::string out;
    out.reserve(v.size());
    for (size_t i = 0; i < v.size(); ++i) {
        if (i + 1 < v.size() && v[i] == '<' && v[i + 1] == '|') {
            out += "< |";
            i++;
        } else {
            out.push_back(v[i]);
        }
    }
    return out;
}

inline std::string format_muse_glimmer_prompt(const std::vector<ChatMessage>& msgs,
                                              bool enable_thinking,
                                              const std::vector<JsonVal>& tools = {},
                                              const std::string& tool_choice = "auto",
                                              const std::string& tool_choice_name = "",
                                              const std::string& reasoning_effort = "",
                                              const std::string& json_schema_str = "",
                                              size_t* sys_boundary_byte_out = nullptr) {
    std::string out = "<|begin_of_text|>";
    bool active_tools = !tools.empty() && tool_choice != "none";
    int strength = 32; // medium default
    std::string eff = reasoning_effort;
    for (char& c : eff) c = char(std::tolower((unsigned char)c));
    if (!enable_thinking || eff == "off" || eff == "none" || eff == "low" || eff == "minimal") strength = 8;
    else if (eff == "medium") strength = 32;
    else if (eff == "high") strength = 256;
    else if (eff == "xhigh" || eff == "max") strength = 512;

    std::vector<std::string> sys_parts;
    sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
    sys_parts.push_back("Knowledge cutoff: 2026-02-28.");
    size_t start_idx = 0;
    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        if (!msgs[0].content.empty()) sys_parts.push_back(muse_glimmer_esc(msgs[0].content));
        start_idx = 1;
    }
    if (active_tools) {
        std::string td =
            "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
            "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
            "<atem:function_calls>\n<atem:invoke name=\"$FUNCTION_NAME\">\n"
            "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n...\n"
            "</atem:invoke>\n</atem:function_calls>\n\n"
            "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
            "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is parsed with regular expressions.\n"
            "Here are the functions available in JSONSchema format:\n// Tool metadata\n{\"name\": \"\", \"description\": \"\"}\n// Function schemas";
        for (const auto& t : tools) {
            const JsonVal& fn = t.has("function") ? t.at("function") : t;
            std::string name = fn.has("name") ? fn.at("name").str : "";
            if (tool_choice == "function" && !tool_choice_name.empty() && name != tool_choice_name) continue;
            std::string desc = fn.has("description") ? fn.at("description").str : "";
            std::string pstr = fn.has("parameters") ? json_stringify(fn.at("parameters"))
                                                    : "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
            td += "\n{\"name\": \"" + json_escape(name) + "\", \"description\": \"" + json_escape(desc) +
                  "\", \"parameters\": " + muse_glimmer_esc(pstr) + "}";
        }
        td += "\n\nTool Use Constraints:\nYou can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across separate messages in the same assistant turn, one per message.";
        if (tool_choice == "required") td += "\nYou MUST call at least one tool.";
        else if (tool_choice == "function" && !tool_choice_name.empty()) td += "\nYou MUST call the function " + tool_choice_name + ".";
        sys_parts.push_back(std::move(td));
    }
    if (!json_schema_str.empty()) {
        sys_parts.push_back("In your final response to the user's latest message the output must adhere to the following json schema: " + muse_glimmer_esc(json_schema_str));
    }
    sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
    {
        std::string vr = "Use the appropriate recipient for each message:\n\n"
                         "- \"self\": private reasoning and tool planning.\n"
                         "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including messages sent to the user before or between tool calls.\n";
        std::string rec = "\"self\", \"commentary\"";
        if (active_tools) {
            std::string first_fn;
            if (!tools.empty()) {
                const JsonVal& fn = tools[0].has("function") ? tools[0].at("function") : tools[0];
                if (fn.has("name")) first_fn = fn.at("name").str;
            }
            vr += "- \"tool\" or \"[tool name]\": the name of the tool to call.\n";
            rec += ", \"[func_name] (e.g., " + (first_fn.empty() ? std::string("tool") : first_fn) + ")\"";
        }
        vr += "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that waits for the user's reply; do not use for pre-tool updates or partial responses.\n\n"
              "# Valid recipients: " + rec + ", \"user\".";
        sys_parts.push_back(std::move(vr));
    }

    out += "<|start|>system<|message|>";
    for (size_t i = 0; i < sys_parts.size(); ++i) {
        if (i) out += "\n\n";
        out += sys_parts[i];
    }
    out += "<|eot|>";
    if (sys_boundary_byte_out) *sys_boundary_byte_out = out.size();

    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        bool same_next = (i + 1 < msgs.size() && msgs[i + 1].role == m.role);
        std::string end_tok = same_next ? "<|eom|>" : "<|eot|>";
        if (m.role == "system" || m.role == "developer") {
            out += "<|start|>" + m.role + "<|message|>" + muse_glimmer_esc(m.content) + "<|eot|>";
        } else if (m.role == "user") {
            out += "<|start|>user<|message|>" + muse_glimmer_esc(m.content) + "<|eot|>";
        } else if (m.role == "tool") {
            std::string tname = m.tool_call_id;
            for (size_t j = 0; j < i; ++j) {
                for (const auto& tc : msgs[j].tool_calls) {
                    if (!m.tool_call_id.empty() && tc.id == m.tool_call_id) tname = tc.name;
                }
            }
            if (tname.empty()) tname = "tool";
            out += "<|start|>tool " + tname + "<|message|><tool_output name=\"" + tname + "\">\n" +
                   muse_glimmer_esc(m.content) + "\n</tool_output><|eot|>";
        } else if (m.role == "assistant") {
            if (!m.reasoning.empty()) {
                out += "<|start|>assistant to=self<|message|>" + muse_glimmer_esc(m.reasoning) + "<|eom|>";
            }
            if (!m.tool_calls.empty()) {
                if (!m.content.empty()) {
                    out += "<|start|>assistant to=commentary<|message|>" + muse_glimmer_esc(m.content) + "<|eom|>";
                }
                for (size_t ti = 0; ti < m.tool_calls.size(); ++ti) {
                    const auto& tc = m.tool_calls[ti];
                    out += "<|start|>assistant to=" + tc.name + "<|message|><atem:function_calls>\n<atem:invoke name=\"" + tc.name + "\">\n";
                    JsonParser jp{tc.arguments, 0};
                    JsonVal obj = jp.parse();
                    if (obj.type == JsonVal::J_OBJ) {
                        for (const auto& kv : obj.obj) {
                            out += "<atem:parameter name=\"" + kv.first + "\">";
                            if (kv.second.type == JsonVal::J_STR) out += muse_glimmer_esc(kv.second.str);
                            else out += muse_glimmer_esc(json_stringify(kv.second));
                            out += "</atem:parameter>\n";
                        }
                    }
                    out += "</atem:invoke>\n</atem:function_calls>";
                    out += (ti + 1 == m.tool_calls.size()) ? end_tok : "<|eom|>";
                }
            } else {
                out += "<|start|>assistant to=user<|message|>" + muse_glimmer_esc(m.content) + "<|eot|>";
            }
        }
    }
    out += "<|start|>assistant";
    return out;
}

inline std::string format_nemochonk_prompt(const std::vector<ChatMessage>& msgs,
                                           bool enable_thinking,
                                           const std::vector<JsonVal>& tools = {},
                                           const std::string& tool_choice = "auto",
                                           const std::string& tool_choice_name = "",
                                           const std::string& reasoning_effort = "",
                                           const std::string& json_schema_str = "",
                                           size_t* sys_boundary_byte_out = nullptr) {
    std::string out = "<s>";
    bool active_tools = !tools.empty() && tool_choice != "none";
    std::string eff = reasoning_effort;
    for (char& c : eff) c = char(std::tolower((unsigned char)c));
    if (!enable_thinking || eff == "off" || eff == "none") eff = "none";
    else if (eff == "low" || eff == "minimal" || eff.empty()) eff = "low";
    else if (eff == "xhigh" || eff == "max") eff = "max";
    else eff = "high";

    bool first_user = true;
    size_t sys_boundary = out.size();
    for (size_t i = 0; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        if (m.role == "system" || m.role == "developer") {
            out += "[SYSTEM_PROMPT]" + m.content + "[/SYSTEM_PROMPT]";
            if (first_user) sys_boundary = out.size();
        } else if (m.role == "user") {
            if (first_user) {
                first_user = false;
                if (active_tools) {
                    out += "[AVAILABLE_TOOLS][";
                    bool first_t = true;
                    for (const auto& t : tools) {
                        const JsonVal& fn = t.has("function") ? t.at("function") : t;
                        std::string name = fn.has("name") ? fn.at("name").str : "";
                        if (tool_choice == "function" && !tool_choice_name.empty() && name != tool_choice_name) continue;
                        if (!first_t) out += ", ";
                        first_t = false;
                        out += json_stringify(t);
                    }
                    out += "][/AVAILABLE_TOOLS]";
                }
                out += "[MODEL_SETTINGS]{";
                if (!json_schema_str.empty()) {
                    out += "\"json_schema\":" + json_schema_str + ",";
                }
                out += "\"reasoning_effort\":\"" + eff + "\"}[/MODEL_SETTINGS]";
                sys_boundary = out.size();
            }
            out += "[INST]" + m.content + "[/INST]";
        } else if (m.role == "assistant") {
            if (!m.reasoning.empty()) out += "[THINK]" + m.reasoning + "[/THINK]";
            out += m.content;
            for (const auto& tc : m.tool_calls) {
                out += "[TOOL_CALLS]" + tc.name + "[ARGS]" + (tc.arguments.empty() ? std::string("{}") : tc.arguments);
            }
            out += "</s>";
        } else if (m.role == "tool") {
            out += "[TOOL_RESULTS]" + m.content + "[/TOOL_RESULTS]";
        }
    }
    if (sys_boundary_byte_out) *sys_boundary_byte_out = sys_boundary;
    return out;
}

inline std::string format_dory2_prompt(const std::vector<ChatMessage>& msgs,
                                       bool enable_thinking,
                                       const std::vector<JsonVal>& tools = {},
                                       const std::string& tool_choice = "auto",
                                       const std::string& tool_choice_name = "",
                                       const std::string& reasoning_effort = "",
                                       const std::string& json_schema_str = "",
                                       size_t* sys_boundary_byte_out = nullptr) {
    auto trim_ws = [](const std::string& s) -> std::string {
        size_t a = 0, b = s.size();
        while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) a++;
        while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) b--;
        return s.substr(a, b - a);
    };
    auto render_extra_keys = [&](const JsonVal& obj, const std::vector<std::string>& handled) -> std::string {
        std::string r;
        if (obj.type != JsonVal::J_OBJ) return r;
        for (const auto& kv : obj.obj) {
            bool skip = false;
            for (const auto& h : handled) { if (kv.first == h) { skip = true; break; } }
            if (skip) continue;
            r += "\n<" + kv.first + ">";
            if (kv.second.type == JsonVal::J_STR) r += kv.second.str;
            else r += json_stringify(kv.second);
            r += "</" + kv.first + ">";
        }
        return r;
    };

    std::string eff = reasoning_effort;
    for (char& c : eff) c = char(std::tolower(static_cast<unsigned char>(c)));
    if (eff == "off" || eff == "none" || eff == "disabled") enable_thinking = false;
    bool medium_effort = enable_thinking && (eff == "medium" || eff == "med" || eff == "low" || eff == "minimal" || eff == "efficient");

    std::string system_message;
    size_t start_idx = 0;
    if (!msgs.empty() && (msgs[0].role == "system" || msgs[0].role == "developer")) {
        system_message = msgs[0].content;
        start_idx = 1;
    }
    if (!json_schema_str.empty()) {
        if (!system_message.empty()) system_message += "\n\n";
        system_message += "You MUST respond with valid JSON matching this JSON schema:\n" + json_schema_str;
    }

    int last_user_idx = -1;
    for (size_t i = start_idx; i < msgs.size(); ++i) {
        if (msgs[i].role == "user") last_user_idx = int(i - start_idx);
    }

    bool active_tools = !tools.empty() && tool_choice != "none";
    std::string out = "<|im_start|>system\n" + system_message;
    if (active_tools) {
        if (!system_message.empty()) out += "\n\n";
        out += "# Tools\n\nYou have access to the following functions:\n\n<tools>";
        for (const auto& t : tools) {
            const JsonVal& fn = t.has("function") ? t.at("function") : t;
            std::string name = fn.has("name") ? fn.at("name").str : "";
            if (tool_choice == "function" && !tool_choice_name.empty() && name != tool_choice_name) continue;
            out += "\n<function>\n<name>" + name + "</name>";
            if (fn.has("description") && fn.at("description").type == JsonVal::J_STR) {
                out += "\n<description>" + trim_ws(fn.at("description").str) + "</description>";
            }
            out += "\n<parameters>";
            if (fn.has("parameters") && fn.at("parameters").type == JsonVal::J_OBJ) {
                const JsonVal& params = fn.at("parameters");
                if (params.has("properties") && params.at("properties").type == JsonVal::J_OBJ) {
                    for (const auto& pk : params.at("properties").obj) {
                        const JsonVal& pf = pk.second;
                        out += "\n<parameter>\n<name>" + pk.first + "</name>";
                        if (pf.has("type")) {
                            out += "\n<type>" + (pf.at("type").type == JsonVal::J_STR ? pf.at("type").str : json_stringify(pf.at("type"))) + "</type>";
                        }
                        if (pf.has("description") && pf.at("description").type == JsonVal::J_STR) {
                            out += "\n<description>" + trim_ws(pf.at("description").str) + "</description>";
                        }
                        if (pf.has("enum")) {
                            out += "\n<enum>" + json_stringify(pf.at("enum")) + "</enum>";
                        }
                        out += render_extra_keys(pf, {"name", "type", "description", "enum"});
                        out += "\n</parameter>";
                    }
                }
                out += render_extra_keys(params, {"type", "properties", "required"});
                if (params.has("required")) {
                    out += "\n<required>" + json_stringify(params.at("required")) + "</required>";
                }
            }
            out += "\n</parameters>";
            out += render_extra_keys(fn, {"type", "name", "description", "parameters"});
            out += "\n</function>";
        }
        out += "\n</tools>\n\nIf you choose to call a function ONLY reply in the following format with NO suffix:\n\n"
               "<tool_call>\n<function=example_function_name>\n<parameter=example_parameter_1>\nvalue_1\n</parameter>\n"
               "<parameter=example_parameter_2>\nThis is the value for the second parameter\nthat can span\nmultiple lines\n</parameter>\n"
               "</function>\n</tool_call>\n\n<IMPORTANT>\nReminder:\n"
               "- Function calls MUST follow the specified format: an inner <function=...></function> block must be nested within <tool_call></tool_call> XML tags\n"
               "- Required parameters MUST be specified\n"
               "- You may provide optional reasoning for your function call in natural language BEFORE the function call, but NOT after\n"
               "- If there is no function call available, answer the question like normal with your current knowledge and do not tell the user about function calls\n"
               "</IMPORTANT>";
        if (tool_choice == "required") {
            out += "\nYou MUST call at least one function.";
        } else if (tool_choice == "function" && !tool_choice_name.empty()) {
            out += "\nYou MUST call the function " + tool_choice_name + ".";
        }
    }
    out += "<|im_end|>\n";
    if (sys_boundary_byte_out) *sys_boundary_byte_out = out.size();

    for (size_t i = start_idx; i < msgs.size(); ++i) {
        const auto& m = msgs[i];
        int rel_idx = int(i - start_idx);
        bool trunc_think = (rel_idx < last_user_idx);

        if (m.role == "assistant") {
            std::string content;
            if (!m.reasoning.empty()) {
                content = "<think>\n" + m.reasoning + "</think>" + m.content;
            } else {
                content = m.content;
                if (content.find("<think>") == std::string::npos && content.find("</think>") == std::string::npos) {
                    content = "<think></think>" + content;
                }
            }
            if (!m.tool_calls.empty()) {
                out += "<|im_start|>assistant\n";
                std::string tc_body = trim_ws(content);
                if (!tc_body.empty()) {
                    if (!trunc_think) {
                        out += tc_body + "\n";
                    } else {
                        std::string c = content;
                        size_t ep = c.rfind("</think>");
                        if (ep != std::string::npos) c = c.substr(ep + 8);
                        else {
                            size_t sp = c.find("<think>");
                            if (sp != std::string::npos) c = c.substr(0, sp);
                        }
                        out += "<think></think>" + c + "\n";
                    }
                } else {
                    out += "<think></think>";
                }
                for (const auto& tc : m.tool_calls) {
                    out += "<tool_call>\n<function=" + tc.name + ">\n";
                    JsonParser jp{tc.arguments, 0};
                    JsonVal obj = jp.parse();
                    if (obj.type == JsonVal::J_OBJ) {
                        for (const auto& kv : obj.obj) {
                            out += "<parameter=" + kv.first + ">\n";
                            if (kv.second.type == JsonVal::J_STR) out += kv.second.str;
                            else out += json_stringify(kv.second);
                            out += "\n</parameter>\n";
                        }
                    }
                    out += "</function>\n</tool_call>\n";
                }
                out += "<|im_end|>\n";
            } else {
                if (!trunc_think) {
                    out += "<|im_start|>assistant\n" + trim_ws(content) + "<|im_end|>\n";
                } else {
                    std::string c = content;
                    size_t sp = c.find("<think>");
                    size_t ep = c.rfind("</think>");
                    if (sp != std::string::npos && ep != std::string::npos && ep > sp) {
                        c = "<think></think>" + c.substr(ep + 8);
                    }
                    c = trim_ws(c);
                    out += "<|im_start|>assistant\n" + c + "<|im_end|>\n";
                }
            }
        } else if (m.role == "user" || m.role == "system" || m.role == "developer") {
            std::string role = (m.role == "developer") ? "system" : m.role;
            out += "<|im_start|>" + role + "\n" + m.content;
            if (role == "user" && rel_idx == last_user_idx && medium_effort) {
                out += "\n\n{reasoning effort: efficient}";
            }
            out += "<|im_end|>\n";
        } else if (m.role == "tool") {
            bool prev_is_tool = (i > start_idx && msgs[i - 1].role == "tool");
            bool next_is_tool = (i + 1 < msgs.size() && msgs[i + 1].role == "tool");
            if (!prev_is_tool) out += "<|im_start|>user\n";
            out += "<tool_response>\n" + m.content + "\n</tool_response>\n";
            if (!next_is_tool) out += "<|im_end|>\n";
        } else {
            out += "<|im_start|>" + m.role + "\n" + m.content + "<|im_end|>\n";
        }
    }

    if (enable_thinking) {
        out += "<|im_start|>assistant\n<think>\n";
    } else {
        out += "<|im_start|>assistant\n<think></think>";
    }
    return out;
}

inline std::string format_chat_prompt(ChatFormat fmt,
                                      const std::vector<ChatMessage>& msgs,
                                      bool enable_thinking,
                                      const std::vector<JsonVal>& tools = {},
                                      const std::string& tool_choice = "auto",
                                      const std::string& tool_choice_name = "",
                                      const std::string& reasoning_effort = "",
                                      const std::string& json_schema_str = "",
                                      size_t* sys_boundary_byte_out = nullptr) {
    if (fmt == ChatFormat::MUSE_GLIMMER) {
        return format_muse_glimmer_prompt(msgs, enable_thinking, tools, tool_choice, tool_choice_name, reasoning_effort, json_schema_str, sys_boundary_byte_out);
    }
    if (fmt == ChatFormat::NEMOCHONK) {
        return format_nemochonk_prompt(msgs, enable_thinking, tools, tool_choice, tool_choice_name, reasoning_effort, json_schema_str, sys_boundary_byte_out);
    }
    if (fmt == ChatFormat::DORY2) {
        return format_dory2_prompt(msgs, enable_thinking, tools, tool_choice, tool_choice_name, reasoning_effort, json_schema_str, sys_boundary_byte_out);
    }
    return format_qwen4_prompt(msgs, enable_thinking, tools, tool_choice, tool_choice_name, reasoning_effort, true, sys_boundary_byte_out);
}

} // namespace halo

#include "anthropic_compat.hpp"
#include "ollama_compat.hpp"

namespace halo {

// ============================================================================
// Multi-Threaded POSIX HTTP/1.1 OpenAI / Anthropic Server
// ============================================================================
struct OpenAIServer {
    using HandlerFn = std::function<GenStats(const GenRequest&, std::function<void(const std::string&, const std::string&)>)>;
    HandlerFn handler;
    std::function<std::string()> memory_json_provider;
    std::function<std::string()> metrics_provider;
    std::function<std::string()> loras_json_provider;
    using VisionHandlerFn = std::function<halo::npu::NpuHttpResponse(
        const std::string& path,
        const std::map<std::string, std::string>& headers_lower,
        const std::string& body)>;
    VisionHandlerFn mirage_vision_handler;
    bool mirage_enabled = false;
    std::string model_name = "helios";
    ChatFormat  chat_format = ChatFormat::QWEN4;
    std::string default_reasoning_effort = "low"; // Qwen4 native: "off", "low", "high", "xhigh"
    halo::npu::NpuManager* npu = nullptr;
    halo::npu::NpuSupervisor* npu_sup = nullptr;
    std::mutex gpu_mu;
    std::atomic<bool> stop_flag{false};

    // Optional Hub / Admin Control Plane & Embedded Web UI hooks (decoupled to avoid circular includes)
    std::function<bool(int, const std::string&, const std::string&, const std::string&,
                       const std::map<std::string, std::string>&, const std::string&)> admin_http_handler;
    std::function<bool(int, const std::string&, const std::string&,
                       const std::map<std::string, std::string>&, const std::string&)> hub_proxy_handler;
    std::function<bool(int, const std::string&, const std::string&,
                       const std::map<std::string, std::string>&)> ui_asset_handler;
    struct ModelListEntry {
        std::string              id;
        std::string              backend;           // "hub" | "gpu" | "npu"
        std::string              kind = "chat";     // "chat" | "classifier" | "image" | "embedding" | "rerank" | "asr" | "tts" | "diarize" | "ocr"
        int                      context_window = 0;
        int                      max_tokens = 0;
        bool                     has_reasoning = false;
        bool                     reasoning = false;
        std::vector<std::string> reasoning_efforts;
        std::vector<std::string> input_modalities;
        bool                     has_loaded = false;
        bool                     loaded = false;
        std::string              state;
    };

    std::function<std::vector<std::string>()>    hub_models_provider;
    std::function<std::vector<ModelListEntry>()> hub_model_entries_provider;

    // HTTP transport hardening & keep-alive limits
    int    max_connections          = 128;
    int    header_read_timeout_ms   = 15000;
    int    body_read_timeout_ms     = 60000;
    int    keep_alive_timeout_ms    = 15000;
    int    max_keep_alive_requests  = 100;
    size_t max_header_bytes         = 64ULL * 1024ULL;
    size_t max_body_bytes           = 64ULL * 1024ULL * 1024ULL;
    std::atomic<int>      active_connections{0};
    std::atomic<uint64_t> request_seq{0};

    // Optional token-counting / tokenize / detokenize hooks (wired by native engine for exact GGUF BPE)
    std::function<int(const std::string&)> count_tokens_fn;
    std::function<std::vector<int32_t>(const std::string&, bool)> tokenize_fn;
    std::function<std::string(const std::vector<int32_t>&)> detokenize_fn;

    // Optional Realtime WebSocket handler hook (wired for /v1/realtime voice pipeline)
    std::function<bool(int, const std::string&, const std::map<std::string, std::string>&)> realtime_ws_handler;
    // Optional OpenAI /v1/files & /v1/batches handler hook
    std::function<bool(int, const std::string&, const std::string&, const std::string&,
                       const std::map<std::string, std::string>&, const std::string&)> v1_files_batches_handler;

    // Stateful /v1/responses storage (previous_response_id, GET/DELETE, background: true + cancel)
    struct StoredResponse {
        std::string id;
        std::string model;
        std::string status = "completed"; // "in_progress" | "completed" | "incomplete" | "cancelled" | "failed"
        std::string response_json;
        std::vector<ChatMessage> conversation;
        std::shared_ptr<std::atomic<bool>> cancel_flag;
        int64_t created_at = 0;
    };
    mutable std::mutex resp_store_mu_;
    std::unordered_map<std::string, StoredResponse> resp_store_;
    std::deque<std::string> resp_order_;
    static constexpr size_t kMaxStoredResponses = 256;

    void put_stored_response(StoredResponse sr) {
        std::lock_guard<std::mutex> lk(resp_store_mu_);
        std::string id = sr.id;
        bool existed = (resp_store_.count(id) > 0);
        resp_store_[id] = std::move(sr);
        if (!existed) {
            resp_order_.push_back(id);
            while (resp_order_.size() > kMaxStoredResponses) {
                resp_store_.erase(resp_order_.front());
                resp_order_.pop_front();
            }
        }
    }

    static void parse_priority_and_timeout(const JsonVal& root, GenRequest& gr) {
        if (root.has("priority")) {
            const auto& pv = root.at("priority");
            if (pv.type == JsonVal::J_STR) {
                if (pv.str == "high" || pv.str == "interactive") gr.priority = 2;
                else if (pv.str == "low" || pv.str == "background" || pv.str == "batch") gr.priority = 0;
                else gr.priority = 1;
            } else if (pv.type == JsonVal::J_NUM) {
                gr.priority = std::clamp(int(pv.num), 0, 2);
            }
        }
        if (root.has("timeout_ms") && root.at("timeout_ms").type == JsonVal::J_NUM && root.at("timeout_ms").num > 0) {
            gr.timeout_ms = std::clamp(int(root.at("timeout_ms").num), 100, 3600000);
        } else if (root.has("timeout") && root.at("timeout").type == JsonVal::J_NUM && root.at("timeout").num > 0) {
            gr.timeout_ms = std::clamp(int(root.at("timeout").num * 1000.0), 100, 3600000);
        }
    }

    // Optional Auth & Prompt Audit hooks (applied to /v1/* inference requests in both Hub and standalone mode)
    // v1_auth_gate returns true if the request was rejected (HTTP 401/403/429 already written to fd).
    std::function<bool(int, const std::string&, const std::string&,
                       const std::map<std::string, std::string>&, const std::string&)> v1_auth_gate;
    struct LocalAuditRecord {
        std::string endpoint;
        std::string model;
        int         status = 200;
        bool        stream = false;
        std::string req_body;
        std::string resp_content;
        std::string resp_reasoning;
        std::string error_message;
        int64_t     prompt_tokens = 0;
        int64_t     completion_tokens = 0;
        int64_t     cached_tokens = 0;
        double      duration_ms = 0.0;
        double      tg_tps = 0.0;
        double      pp_tps = 0.0;
    };
    std::function<void(const std::map<std::string, std::string>&, const LocalAuditRecord&)> v1_local_audit;

    static std::string read_proc_mem_json() {
        long long vm_rss_kb = 0, rss_anon_kb = 0, rss_file_kb = 0, rss_shmem_kb = 0;
        if (FILE* f = std::fopen("/proc/self/status", "r")) {
            char line[256];
            while (std::fgets(line, sizeof(line), f)) {
                long long v = 0;
                if (std::sscanf(line, "VmRSS: %lld kB", &v) == 1) vm_rss_kb = v;
                else if (std::sscanf(line, "RssAnon: %lld kB", &v) == 1) rss_anon_kb = v;
                else if (std::sscanf(line, "RssFile: %lld kB", &v) == 1) rss_file_kb = v;
                else if (std::sscanf(line, "RssShmem: %lld kB", &v) == 1) rss_shmem_kb = v;
            }
            std::fclose(f);
        }
        char buf[256];
        std::snprintf(buf, sizeof(buf),
                      "{\"vm_rss_mib\":%.1f,\"rss_anon_mib\":%.1f,\"rss_file_mib\":%.1f,\"rss_shmem_mib\":%.1f}",
                      vm_rss_kb / 1024.0, rss_anon_kb / 1024.0, rss_file_kb / 1024.0, rss_shmem_kb / 1024.0);
        return buf;
    }

    std::string build_memory_json() {
        std::ostringstream oss;
        oss << "{\"process\":" << read_proc_mem_json();
        if (memory_json_provider) {
            oss << ",\"engine\":" << memory_json_provider();
        }
        if (npu_sup) {
            auto hr = npu_sup->forward("GET", "/health", "", 1500);
            if (hr.status == 200) oss << ",\"npu\":" << hr.body;
            else oss << ",\"npu\":{\"enabled\":true,\"worker_ready\":false}";
        } else if (npu) {
            oss << ",\"npu\":" << npu->health_json_fragment();
        }
        oss << "}";
        return oss.str();
    }

    // Shared HTTP->NpuManager dispatcher used by both in-process mode and isolated --npu-worker child
    static halo::npu::NpuHttpResponse handle_npu_request(halo::npu::NpuManager& mgr,
                                                         const std::string& method,
                                                         const std::string& path,
                                                         const std::string& body) {
        if (path == "/health") {
            return {200, "application/json", mgr.health_json_fragment()};
        }
        if (method == "GET" && (path == "/v1/audio/voices" || path == "/audio/voices")) {
            return mgr.execute_voices();
        }
        if (method != "POST") {
            return {404, "application/json", "{\"error\":{\"message\":\"Not found\"}}"};
        }
        if (!mgr.enabled()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_disabled\",\"message\":\"No NPU supporting models enabled.\"}}"};
        }
        if (path == "/v1/audio/transcriptions" || path == "/audio/transcriptions") {
            std::string req_model   = extract_multipart_field(body, "model");
            std::string lang        = extract_multipart_field(body, "language");
            std::string prompt      = extract_multipart_field(body, "prompt");
            std::string fmt         = extract_multipart_field(body, "response_format");
            std::string file_data   = extract_multipart_field(body, "file");
            std::string diar_str    = extract_multipart_field(body, "diarize");
            std::string nspk_str    = extract_multipart_field(body, "num_speakers");
            std::string minspk_str  = extract_multipart_field(body, "min_speakers");
            std::string maxspk_str  = extract_multipart_field(body, "max_speakers");
            std::string tmode_str   = extract_multipart_field(body, "transcript_mode");
            if (req_model.empty() && !body.empty() && body[0] == '{') {
                JsonParser jp{body, 0};
                JsonVal root = jp.parse();
                if (root.has("model")) req_model = root.at("model").str;
            }
            bool diarize = (fmt == "diarized_json" || diar_str == "true" || diar_str == "1" || diar_str == "yes");
            int num_spk = nspk_str.empty() ? 0 : std::atoi(nspk_str.c_str());
            int min_spk = minspk_str.empty() ? 1 : std::atoi(minspk_str.c_str());
            int max_spk = maxspk_str.empty() ? 8 : std::atoi(maxspk_str.c_str());
            if ((mgr.can_serve_model("cohere-transcribe-2-nano") ||
                 mgr.can_serve_model("qwen3-asr-1.7b") ||
                 mgr.can_serve_model("qwen3-asr-0.6b")) && !file_data.empty()) {
                return mgr.execute_transcriptions(req_model, file_data, lang, prompt, fmt, diarize, num_spk, min_spk, max_spk, tmode_str);
            }
            return mgr.dispatch_endpoint("/v1/audio/transcriptions", req_model, halo::npu::NpuModelKind::ASR);
        }

        JsonParser jp{body, 0};
        JsonVal root = jp.parse();
        if (root.type != JsonVal::J_OBJ) {
            return {400, "application/json", "{\"error\":{\"message\":\"Invalid JSON object\"}}"};
        }
        std::string req_model = root.has("model") ? root.at("model").str : "";

        if (path == "/v1/embeddings" || path == "/embeddings") {
            std::vector<std::string> inputs;
            if (root.has("input")) {
                const auto& inp = root.at("input");
                if (inp.type == JsonVal::J_STR) inputs.push_back(inp.str);
                else if (inp.type == JsonVal::J_ARR) {
                    for (const auto& it : inp.arr) {
                        if (it.type == JsonVal::J_STR) inputs.push_back(it.str);
                    }
                }
            }
            int dims = root.has("dimensions") ? int(root.at("dimensions").num) : 0;
            if (mgr.can_serve_model("qwen3-embedding-0.6b")) {
                return mgr.execute_embeddings(req_model, inputs, dims);
            }
            return mgr.dispatch_endpoint("/v1/embeddings", req_model, halo::npu::NpuModelKind::EMBEDDING);
        }
        if (path == "/v1/rerank" || path == "/rerank") {
            std::string query = root.has("query") ? root.at("query").str : "";
            std::string instruction = root.has("instruction") ? root.at("instruction").str : "";
            int top_n = root.has("top_n") ? int(root.at("top_n").num) : 0;
            bool ret_docs = root.has("return_documents") ? root.at("return_documents").b : false;
            std::vector<std::string> docs;
            if (root.has("documents") && root.at("documents").type == JsonVal::J_ARR) {
                for (const auto& d : root.at("documents").arr) {
                    if (d.type == JsonVal::J_STR) docs.push_back(d.str);
                    else if (d.type == JsonVal::J_OBJ && d.has("text")) docs.push_back(d.at("text").str);
                }
            }
            if (mgr.can_serve_model("qwen3-reranker-0.6b")) {
                return mgr.execute_rerank(req_model, query, docs, instruction, top_n, ret_docs);
            }
            return mgr.dispatch_endpoint("/v1/rerank", req_model, halo::npu::NpuModelKind::RERANKER);
        }
        if (path == "/v1/systemone" || path == "/systemone") {
            if (mgr.can_serve_model("decider-0.8b")) {
                std::string state_str;
                if (root.has("state")) {
                    const auto& sv = root.at("state");
                    state_str = (sv.type == JsonVal::J_STR) ? sv.str : json_stringify(sv);
                }
                std::vector<halo::npu::NpuManager::SystemOneQuestion> qs;
                if (root.has("questions") && root.at("questions").type == JsonVal::J_OBJ) {
                    for (const auto& kv : root.at("questions").obj) {
                        halo::npu::NpuManager::SystemOneQuestion q;
                        q.id = kv.first;
                        const auto& spec = kv.second;
                        q.type = spec.has("type") ? spec.at("type").str : "choice";
                        if (spec.has("instructions")) q.instructions = spec.at("instructions").str;
                        else if (spec.has("question")) q.instructions = spec.at("question").str;
                        const JsonVal* opt_src = spec.has("criteria") ? &spec.at("criteria")
                                               : (spec.has("options") ? &spec.at("options") : nullptr);
                        if (opt_src) {
                            if (opt_src->type == JsonVal::J_ARR) {
                                for (const auto& o : opt_src->arr) {
                                    q.names.push_back(o.str);
                                    q.options.push_back(o.str);
                                }
                            } else if (opt_src->type == JsonVal::J_OBJ) {
                                if (q.type == "noul" || q.type == "bool") {
                                    std::string fd = opt_src->has("false") ? opt_src->at("false").str : "";
                                    std::string td = opt_src->has("true")  ? opt_src->at("true").str  : "";
                                    q.options = {fd.empty() ? "no" : ("no: " + fd),
                                                 td.empty() ? "yes" : ("yes: " + td)};
                                } else {
                                    for (const auto& okv : opt_src->obj) {
                                        q.names.push_back(okv.first);
                                        if (okv.second.type == JsonVal::J_STR && !okv.second.str.empty())
                                            q.options.push_back(okv.first + ": " + okv.second.str);
                                        else
                                            q.options.push_back(okv.first);
                                    }
                                }
                            }
                        }
                        qs.push_back(std::move(q));
                    }
                }
                return mgr.execute_systemone(req_model, state_str, qs);
            }
            return mgr.dispatch_endpoint("/v1/systemone", req_model, halo::npu::NpuModelKind::DECIDER);
        }
        if (path == "/v1/audio/speech" || path == "/audio/speech") {
            std::string input = root.has("input") ? root.at("input").str : "";
            std::string voice = root.has("voice") ? root.at("voice").str : "default";
            std::string lang  = root.has("language") ? root.at("language").str : "auto";
            std::string instr = root.has("instructions") ? root.at("instructions").str : "";
            std::string fmt   = root.has("response_format") ? root.at("response_format").str : "wav";
            float speed       = root.has("speed") ? float(root.at("speed").num) : 1.0f;
            int max_frames    = root.has("max_frames") ? int(root.at("max_frames").num) : 360;
            uint32_t seed     = root.has("seed") ? uint32_t(root.at("seed").num) : 42u;
            if (mgr.has_model("qwen3-tts")) {
                return mgr.execute_speech(req_model, input, voice, lang, instr, fmt, speed, max_frames, seed);
            }
            return mgr.dispatch_endpoint("/v1/audio/speech", req_model, halo::npu::NpuModelKind::TTS);
        }
        if (path == "/v1/images/generations" || path == "/images/generations") {
            if (mgr.can_serve_model("flux2-klein-4b")) {
                std::string prompt = root.has("prompt") ? root.at("prompt").str : "";
                int width = 512, height = 512;
                if (root.has("size") && root.at("size").type == JsonVal::J_STR) {
                    const std::string& sz = root.at("size").str;
                    size_t xpos = sz.find('x');
                    if (xpos == std::string::npos) xpos = sz.find('X');
                    if (xpos != std::string::npos) {
                        int w = std::atoi(sz.substr(0, xpos).c_str());
                        int h = std::atoi(sz.substr(xpos + 1).c_str());
                        if (w >= 256 && h >= 256) { width = w; height = h; }
                    }
                }
                if (root.has("width"))  width  = int(root.at("width").num);
                if (root.has("height")) height = int(root.at("height").num);
                int n_img = root.has("n") ? int(root.at("n").num) : 1;
                int steps = root.has("num_inference_steps") ? int(root.at("num_inference_steps").num)
                          : (root.has("steps") ? int(root.at("steps").num) : 4);
                uint64_t seed = root.has("seed") ? uint64_t(root.at("seed").num)
                              : uint64_t(std::chrono::steady_clock::now().time_since_epoch().count());
                return mgr.execute_image_generation(req_model, prompt, width, height, steps, n_img, seed);
            }
            return mgr.dispatch_endpoint("/v1/images/generations", req_model, halo::npu::NpuModelKind::IMAGE_GEN);
        }
        if (path == "/v1/chat/completions" || path == "/chat/completions") {
            if (mgr.can_serve_model("qwen3.5-2b") && root.has("messages")) {
                std::vector<ChatMessage> msgs = parse_chat_messages(root.at("messages"));
                std::vector<JsonVal> tools;
                std::string tool_choice = "auto", tool_choice_name;
                parse_tools_and_choice(root, tools, tool_choice, tool_choice_name);
                bool thinking = false; // Qwen3.5-2B NPU defaults to thinking off (matches halogen)
                if (root.has("chat_template_kwargs") && root.at("chat_template_kwargs").has("enable_thinking")) {
                    thinking = root.at("chat_template_kwargs").at("enable_thinking").b;
                }
                std::string prompt = format_qwen4_prompt(msgs, thinking, tools, tool_choice, tool_choice_name, "", false);
                int max_tok = root.has("max_tokens") ? int(root.at("max_tokens").num)
                            : (root.has("max_completion_tokens") ? int(root.at("max_completion_tokens").num) : 512);
                float temp  = root.has("temperature") ? float(root.at("temperature").num) : 0.7f;
                int top_k   = root.has("top_k") ? int(root.at("top_k").num) : 20;
                float top_p = root.has("top_p") ? float(root.at("top_p").num) : 0.95f;
                uint64_t seed = root.has("seed") ? uint64_t(root.at("seed").num) : 42;
                return mgr.execute_npu_chat(req_model, prompt, max_tok, temp, top_k, top_p, seed);
            }
            return mgr.dispatch_endpoint("/v1/chat/completions", req_model, halo::npu::NpuModelKind::CHAT);
        }
        return {404, "application/json", "{\"error\":{\"message\":\"Not found\"}}"};
    }

    bool npu_has_model(const std::string& id) const {
        if (npu) return npu->has_model(id);
        if (npu_sup) {
            std::string key = halo::npu::NpuManager::to_lower_trim(id);
            for (const auto& m : npu_sup->configured_models) {
                if (m == key) return true;
            }
        }
        return false;
    }

    halo::npu::NpuHttpResponse route_npu(const std::string& method,
                                         const std::string& path,
                                         const std::string& body) {
        if (npu_sup) return npu_sup->forward(method, path, body);
        if (npu) return handle_npu_request(*npu, method, path, body);
        return {503, "application/json",
                "{\"error\":{\"type\":\"npu_disabled\",\"message\":\"No NPU supporting models enabled. Start helios with --npu-models or HELIOS_NPU_MODELS.\"}}"};
    }

    static bool send_all(int fd, const char* data, size_t len) {
        size_t sent = 0;
        while (sent < len) {
            ssize_t n = ::send(fd, data + sent, len - sent, MSG_NOSIGNAL);
            if (n <= 0) return false;
            sent += size_t(n);
        }
        return true;
    }
    static bool send_str(int fd, const std::string& s) { return send_all(fd, s.data(), s.size()); }

    static void send_response(int fd, int status, const std::string& content_type, const std::string& body,
                              bool keep_alive = false, const std::string& extra_headers = "") {
        const char* st = "200 OK";
        switch (status) {
            case 200: st = "200 OK"; break;
            case 204: st = "204 No Content"; break;
            case 400: st = "400 Bad Request"; break;
            case 401: st = "401 Unauthorized"; break;
            case 403: st = "403 Forbidden"; break;
            case 404: st = "404 Not Found"; break;
            case 408: st = "408 Request Timeout"; break;
            case 413: st = "413 Content Too Large"; break;
            case 426: st = "426 Upgrade Required"; break;
            case 429: st = "429 Too Many Requests"; break;
            case 431: st = "431 Request Header Fields Too Large"; break;
            case 501: st = "501 Not Implemented"; break;
            case 502: st = "502 Bad Gateway"; break;
            case 503: st = "503 Service Unavailable"; break;
            case 504: st = "504 Gateway Timeout"; break;
            default:  st = "500 Internal Server Error"; break;
        }
        std::ostringstream oss;
        oss << "HTTP/1.1 " << st << "\r\n"
            << "Content-Type: " << (content_type.empty() ? "application/json" : content_type) << "\r\n"
            << "Access-Control-Allow-Origin: *\r\n"
            << "Access-Control-Expose-Headers: X-Request-Id, Retry-After, X-RateLimit-Limit-Requests, X-RateLimit-Remaining-Requests, X-RateLimit-Limit-Tokens, X-RateLimit-Remaining-Tokens\r\n"
            << extra_headers
            << "Content-Length: " << body.size() << "\r\n"
            << "Connection: " << (keep_alive ? "keep-alive" : "close") << "\r\n\r\n"
            << body;
        send_str(fd, oss.str());
    }

    static void send_json(int fd, int status, const std::string& body,
                          bool keep_alive = false, const std::string& extra_headers = "") {
        send_response(fd, status, "application/json", body, keep_alive, extra_headers);
    }

    static std::string make_request_id(uint64_t seq) {
        static const uint64_t boot_ms = static_cast<uint64_t>(
            std::chrono::duration_cast<std::chrono::milliseconds>(
                std::chrono::system_clock::now().time_since_epoch()).count());
        return "req_" + std::to_string(boot_ms) + "_" + std::to_string(seq);
    }

    static std::string extract_multipart_field(const std::string& body, const std::string& field_name) {
        // Use exact multipart boundary from first line so binary WAV/PNG payloads are never truncated
        std::string boundary_delim = "\r\n--";
        if (body.size() >= 4 && body[0] == '-' && body[1] == '-') {
            size_t eol = body.find("\r\n");
            if (eol != std::string::npos && eol > 2 && eol < 128) {
                boundary_delim = "\r\n" + body.substr(0, eol);
            }
        }
        std::string needle = "name=\"" + field_name + "\"";
        size_t p = body.find(needle);
        if (p == std::string::npos) return {};
        size_t sep = body.find("\r\n\r\n", p);
        if (sep == std::string::npos) return {};
        size_t start = sep + 4;
        size_t end = body.find(boundary_delim, start);
        if (end == std::string::npos) end = body.size();
        return body.substr(start, end - start);
    }

    static void extract_message_content(const JsonVal& c, std::string& text_out, std::vector<std::string>& imgs_out) {
        if (c.type == JsonVal::J_STR) { text_out = c.str; return; }
        if (c.type == JsonVal::J_ARR) {
            for (const auto& part : c.arr) {
                if (!part.has("type")) continue;
                const std::string& tp = part.at("type").str;
                if (tp == "image_url" && part.has("image_url")) {
                    const auto& iu = part.at("image_url");
                    std::string url = (iu.type == JsonVal::J_STR) ? iu.str : (iu.has("url") ? iu.at("url").str : "");
                    if (!url.empty()) {
                        imgs_out.push_back(std::move(url));
                        text_out += "<|vision_pad|>"; // placeholder replaced with <|vision_start|> + N*<|image_pad|> + <|vision_end|>
                    }
                } else if (tp == "text" && part.has("text")) {
                    text_out += part.at("text").str;
                }
            }
        }
    }

    static void parse_lora_fields(const JsonVal& root, GenRequest& gr) {
        if (root.has("lora")) {
            const auto& lv = root.at("lora");
            if (lv.type == JsonVal::J_STR) {
                gr.lora_name = lv.str;
            } else if (lv.type == JsonVal::J_OBJ) {
                if (lv.has("name") && lv.at("name").type == JsonVal::J_STR) gr.lora_name = lv.at("name").str;
                if (lv.has("scale") && lv.at("scale").type == JsonVal::J_NUM) gr.lora_scale = float(lv.at("scale").num);
                if (lv.has("strength") && lv.at("strength").type == JsonVal::J_NUM) gr.lora_scale = float(lv.at("strength").num);
            }
        }
        if (root.has("lora_scale") && root.at("lora_scale").type == JsonVal::J_NUM) {
            gr.lora_scale = float(root.at("lora_scale").num);
        }
    }

    static std::function<bool()> make_cancel_checker(int fd, int timeout_ms,
                                                     const std::shared_ptr<std::atomic<bool>>& cancelled_flag,
                                                     const std::shared_ptr<std::atomic<bool>>& timed_out_flag) {
        bool has_to = (timeout_ms > 0);
        auto deadline = has_to
            ? (std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms))
            : std::chrono::steady_clock::time_point::max();
        return [fd, cancelled_flag, timed_out_flag, deadline, has_to]() -> bool {
            if (cancelled_flag->load(std::memory_order_relaxed)) return true;
            if (has_to && std::chrono::steady_clock::now() >= deadline) {
                timed_out_flag->store(true, std::memory_order_relaxed);
                cancelled_flag->store(true, std::memory_order_relaxed);
                return true;
            }
            if (socket_is_disconnected(fd)) {
                cancelled_flag->store(true, std::memory_order_relaxed);
                return true;
            }
            return false;
        };
    }

    static std::vector<ChatMessage> parse_chat_messages(const JsonVal& arr) {
        std::vector<ChatMessage> msgs;
        if (arr.type != JsonVal::J_ARR) return msgs;
        msgs.reserve(arr.arr.size());
        for (const auto& m : arr.arr) {
            ChatMessage cm;
            cm.role = m.at("role").str;
            if (m.has("content")) {
                extract_message_content(m.at("content"), cm.content, cm.image_urls);
            }
            if (m.has("reasoning_content") && m.at("reasoning_content").type == JsonVal::J_STR) {
                cm.reasoning = m.at("reasoning_content").str;
            } else if (m.has("reasoning") && m.at("reasoning").type == JsonVal::J_STR) {
                cm.reasoning = m.at("reasoning").str;
            }
            if (m.has("tool_call_id") && m.at("tool_call_id").type == JsonVal::J_STR) {
                cm.tool_call_id = m.at("tool_call_id").str;
            }
            if (m.has("tool_calls") && m.at("tool_calls").type == JsonVal::J_ARR) {
                for (const auto& tc_val : m.at("tool_calls").arr) {
                    if (tc_val.type != JsonVal::J_OBJ) continue;
                    ToolCall tc;
                    if (tc_val.has("id") && tc_val.at("id").type == JsonVal::J_STR) tc.id = tc_val.at("id").str;
                    const JsonVal& fn = tc_val.has("function") ? tc_val.at("function") : tc_val;
                    if (fn.has("name") && fn.at("name").type == JsonVal::J_STR) tc.name = fn.at("name").str;
                    if (fn.has("arguments")) {
                        const auto& av = fn.at("arguments");
                        if (av.type == JsonVal::J_STR) tc.arguments = av.str;
                        else if (av.type == JsonVal::J_OBJ) tc.arguments = json_stringify(av);
                    }
                    if (!tc.name.empty()) cm.tool_calls.push_back(std::move(tc));
                }
            }
            msgs.push_back(std::move(cm));
        }
        return msgs;
    }

    void handle_client(int fd) {
        struct ConnGuard {
            std::atomic<int>& active;
            int sock;
            bool tracked;
            ~ConnGuard() {
                if (sock >= 0) ::close(sock);
                if (tracked) active.fetch_sub(1, std::memory_order_relaxed);
            }
        } guard{active_connections, fd, true};

        int one = 1;
        setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));

        auto try_decode_chunked = [&](const std::string& raw, size_t start, std::string& decoded, size_t& consumed_end, bool& too_large) -> bool {
            decoded.clear();
            consumed_end = start;
            too_large = false;
            size_t pos = start;
            while (true) {
                size_t line_end = raw.find("\r\n", pos);
                if (line_end == std::string::npos) return false;
                std::string sz_str = raw.substr(pos, line_end - pos);
                size_t semi = sz_str.find(';');
                if (semi != std::string::npos) sz_str.resize(semi);
                char* endp = nullptr;
                unsigned long long chunk_sz = std::strtoull(sz_str.c_str(), &endp, 16);
                if (endp == sz_str.c_str()) return false;
                pos = line_end + 2;
                if (chunk_sz == 0) {
                    if (raw.size() < pos + 2) return false;
                    consumed_end = pos + 2;
                    return true;
                }
                if (decoded.size() + size_t(chunk_sz) > max_body_bytes) {
                    too_large = true;
                    return false;
                }
                if (raw.size() < pos + size_t(chunk_sz) + 2) return false;
                decoded.append(raw, pos, size_t(chunk_sz));
                pos += size_t(chunk_sz) + 2; // skip trailing \r\n
            }
        };

        std::string read_buf;
        read_buf.reserve(65536);
        char buf[16384];

        for (int ka_idx = 0; ka_idx < max_keep_alive_requests && !stop_flag.load(std::memory_order_relaxed); ++ka_idx) {
            size_t header_end = std::string::npos;
            size_t content_len = 0;
            bool is_chunked = false;
            std::string chunked_body;
            size_t total_consumed = 0;
            bool timed_out = false;
            bool hdr_too_large = false;
            bool body_too_large = false;
            bool peer_closed = false;

            auto t_start = std::chrono::steady_clock::now();
            auto t_hdr_done = t_start;
            int hdr_timeout = (ka_idx == 0) ? header_read_timeout_ms : keep_alive_timeout_ms;

            while (true) {
                if (header_end == std::string::npos) {
                    header_end = read_buf.find("\r\n\r\n");
                    if (header_end == std::string::npos && read_buf.size() > max_header_bytes) {
                        hdr_too_large = true;
                        break;
                    }
                    if (header_end != std::string::npos) {
                        if (header_end > max_header_bytes) {
                            hdr_too_large = true;
                            break;
                        }
                        t_hdr_done = std::chrono::steady_clock::now();
                        std::string hdr = read_buf.substr(0, header_end);
                        std::string low = hdr;
                        for (char& ch : low) ch = char(std::tolower((unsigned char)ch));
                        if (low.find("expect:") != std::string::npos && low.find("100-continue") != std::string::npos) {
                            send_str(fd, "HTTP/1.1 100 Continue\r\n\r\n");
                        }
                        if (low.find("transfer-encoding:") != std::string::npos && low.find("chunked") != std::string::npos) {
                            is_chunked = true;
                        } else {
                            size_t cl = low.find("content-length:");
                            if (cl != std::string::npos) {
                                size_t eol = low.find("\r\n", cl);
                                std::string v = hdr.substr(cl + 15, (eol == std::string::npos ? hdr.size() : eol) - (cl + 15));
                                content_len = size_t(std::strtoull(v.c_str(), nullptr, 10));
                                if (content_len > max_body_bytes) {
                                    body_too_large = true;
                                    break;
                                }
                            }
                        }
                    }
                }
                if (header_end != std::string::npos) {
                    if (is_chunked) {
                        bool too_big = false;
                        size_t cend = 0;
                        if (try_decode_chunked(read_buf, header_end + 4, chunked_body, cend, too_big)) {
                            total_consumed = cend;
                            break;
                        }
                        if (too_big || (read_buf.size() > header_end + 4 + max_body_bytes + 65536)) {
                            body_too_large = true;
                            break;
                        }
                    } else if (read_buf.size() >= header_end + 4 + content_len) {
                        total_consumed = header_end + 4 + content_len;
                        break;
                    }
                }

                // Wait for next bytes with strict header/body read timeout
                auto now = std::chrono::steady_clock::now();
                int elapsed_ms = int(std::chrono::duration_cast<std::chrono::milliseconds>(
                    now - (header_end == std::string::npos ? t_start : t_hdr_done)).count());
                int limit_ms = (header_end == std::string::npos) ? hdr_timeout : body_read_timeout_ms;
                int remain_ms = limit_ms - elapsed_ms;
                if (remain_ms <= 0) {
                    timed_out = true;
                    break;
                }
                pollfd pfd{fd, POLLIN, 0};
                int pr = ::poll(&pfd, 1, std::min(remain_ms, 1000));
                if (pr < 0) {
                    if (errno == EINTR) continue;
                    peer_closed = true;
                    break;
                }
                if (pr == 0) {
                    if (stop_flag.load(std::memory_order_relaxed)) { peer_closed = true; break; }
                    continue;
                }
                ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
                if (n < 0) {
                    if (errno == EINTR) continue;
                    peer_closed = true;
                    break;
                }
                if (n == 0) {
                    peer_closed = true;
                    break;
                }
                read_buf.append(buf, size_t(n));
            }

            if (hdr_too_large) {
                send_json(fd, 431, "{\"error\":{\"type\":\"header_too_large\",\"message\":\"HTTP request headers exceed maximum allowed size.\"}}");
                return;
            }
            if (body_too_large) {
                send_json(fd, 413, "{\"error\":{\"type\":\"request_too_large\",\"message\":\"HTTP request body exceeds maximum allowed size (" +
                                   std::to_string(max_body_bytes / (1024ULL * 1024ULL)) + " MiB).\"}}");
                return;
            }
            if (timed_out) {
                // Idle keep-alive socket closing silently is normal HTTP/1.1 behavior
                if (ka_idx == 0 || !read_buf.empty()) {
                    send_json(fd, 408, "{\"error\":{\"type\":\"request_timeout\",\"message\":\"Timed out while reading HTTP request.\"}}");
                }
                return;
            }
            if (peer_closed || header_end == std::string::npos) {
                return;
            }

            // Extract current request and preserve any pipelined trailing bytes in read_buf
            std::string req = read_buf.substr(0, total_consumed);
            read_buf.erase(0, total_consumed);

            size_t sp1 = req.find(' ');
            size_t sp2 = (sp1 != std::string::npos) ? req.find(' ', sp1 + 1) : std::string::npos;
            size_t rl_end = req.find("\r\n");
            if (sp1 == std::string::npos || sp2 == std::string::npos || rl_end == std::string::npos || sp2 > rl_end) {
                send_json(fd, 400, "{\"error\":{\"type\":\"invalid_request_error\",\"message\":\"Malformed HTTP request line.\"}}");
                return;
            }
            std::string method  = req.substr(0, sp1);
            std::string path    = req.substr(sp1 + 1, sp2 - sp1 - 1);
            std::string httpver = req.substr(sp2 + 1, rl_end - sp2 - 1);
            std::string query_str;
            size_t qpos = path.find('?');
            if (qpos != std::string::npos) {
                query_str = path.substr(qpos + 1);
                path.resize(qpos);
            }
            std::string body = is_chunked ? std::move(chunked_body) : req.substr(header_end + 4, content_len);
            std::map<std::string, std::string> headers_lower;
            {
                size_t lp = rl_end;
                while (lp != std::string::npos && lp + 2 < header_end) {
                    size_t start = lp + 2;
                    size_t nl = req.find("\r\n", start);
                    if (nl == std::string::npos || nl > header_end) nl = header_end;
                    size_t colon = req.find(':', start);
                    if (colon != std::string::npos && colon < nl) {
                        std::string hk = req.substr(start, colon - start);
                        for (char& ch : hk) ch = char(std::tolower((unsigned char)ch));
                        size_t vs = colon + 1;
                        while (vs < nl && (req[vs] == ' ' || req[vs] == '\t')) vs++;
                        size_t ve = nl;
                        while (ve > vs && (req[ve - 1] == ' ' || req[ve - 1] == '\t')) ve--;
                        headers_lower[hk] = req.substr(vs, ve - vs);
                    }
                    if (nl >= header_end) break;
                    lp = nl;
                }
            }

            // Determine keep-alive eligibility
            bool want_ka = (httpver.find("1.1") != std::string::npos) && (ka_idx + 1 < max_keep_alive_requests);
            auto conn_it = headers_lower.find("connection");
            if (conn_it != headers_lower.end()) {
                std::string cv = conn_it->second;
                for (char& ch : cv) ch = char(std::tolower((unsigned char)ch));
                if (cv.find("close") != std::string::npos) want_ka = false;
                else if (cv.find("keep-alive") != std::string::npos && ka_idx + 1 < max_keep_alive_requests) want_ka = true;
            }

            // Generate or sanitize X-Request-Id for correlation
            std::string x_req_id;
            auto xrid_it = headers_lower.find("x-request-id");
            if (xrid_it != headers_lower.end() && !xrid_it->second.empty() && xrid_it->second.size() <= 128) {
                bool ok_id = true;
                for (unsigned char c : xrid_it->second) {
                    if (c < 0x21 || c > 0x7E) { ok_id = false; break; }
                }
                if (ok_id) x_req_id = xrid_it->second;
            }
            if (x_req_id.empty()) {
                x_req_id = make_request_id(request_seq.fetch_add(1, std::memory_order_relaxed) + 1);
            }
            headers_lower["x-request-id"] = x_req_id;
            std::string req_id_hdr = "X-Request-Id: " + x_req_id + "\r\n";

            // Attach client IP (X-Forwarded-For first hop or peer socket IP) for audit attribution
            {
                std::string cip;
                auto xff = headers_lower.find("x-forwarded-for");
                if (xff != headers_lower.end() && !xff->second.empty()) {
                    size_t comma = xff->second.find(',');
                    cip = (comma == std::string::npos) ? xff->second : xff->second.substr(0, comma);
                    while (!cip.empty() && cip.front() == ' ') cip.erase(cip.begin());
                    while (!cip.empty() && cip.back() == ' ') cip.pop_back();
                }
                if (cip.empty()) {
                    sockaddr_storage ss{};
                    socklen_t slen = sizeof(ss);
                    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&ss), &slen) == 0) {
                        char ipbuf[INET6_ADDRSTRLEN] = {};
                        if (ss.ss_family == AF_INET) {
                            ::inet_ntop(AF_INET, &reinterpret_cast<sockaddr_in*>(&ss)->sin_addr, ipbuf, sizeof(ipbuf));
                        } else if (ss.ss_family == AF_INET6) {
                            ::inet_ntop(AF_INET6, &reinterpret_cast<sockaddr_in6*>(&ss)->sin6_addr, ipbuf, sizeof(ipbuf));
                        }
                        cip = ipbuf;
                    }
                }
                if (!cip.empty()) headers_lower["x-helios-client-ip"] = cip;
            }

            if (!handle_single_request(fd, method, path, query_str, headers_lower, body, want_ka, req_id_hdr)) {
                return;
            }
        }
    }

    // Returns true if the socket may stay open for HTTP/1.1 keep-alive; false to close immediately.
    bool handle_single_request(int fd,
                               const std::string& method,
                               const std::string& path,
                               const std::string& query_str,
                               std::map<std::string, std::string>& headers_lower,
                               const std::string& body,
                               bool want_ka,
                               const std::string& req_id_hdr) {
        if (method == "OPTIONS") {
            std::string pre =
                "HTTP/1.1 204 No Content\r\n"
                "Access-Control-Allow-Origin: *\r\n"
                "Access-Control-Allow-Methods: GET, POST, PUT, PATCH, DELETE, OPTIONS\r\n"
                "Access-Control-Allow-Headers: Content-Type, Authorization, X-Api-Key, anthropic-version, anthropic-beta, X-Request-Id\r\n"
                "Access-Control-Max-Age: 86400\r\n" +
                req_id_hdr +
                "Content-Length: 0\r\n"
                "Connection: " + std::string(want_ka ? "keep-alive" : "close") + "\r\n\r\n";
            return send_str(fd, pre) && want_ka;
        }
        // WebSocket upgrade for /v1/realtime (bidirectional voice pipeline)
        if (method == "GET" && (path == "/v1/realtime" || path == "/realtime")) {
            if (v1_auth_gate) {
                auto auth_hdrs = headers_lower;
                if (auth_hdrs.find("authorization") == auth_hdrs.end()) {
                    // Extract optional ?api_key=... or Sec-WebSocket-Protocol: openai-insecure-api-key.<token>
                    size_t qp = query_str.find("api_key=");
                    if (qp != std::string::npos) {
                        size_t qe = query_str.find('&', qp + 8);
                        std::string tok = query_str.substr(qp + 8, qe == std::string::npos ? std::string::npos : qe - (qp + 8));
                        if (!tok.empty()) auth_hdrs["authorization"] = "Bearer " + tok;
                    } else {
                        auto pit = auth_hdrs.find("sec-websocket-protocol");
                        if (pit != auth_hdrs.end()) {
                            const std::string pfx = "openai-insecure-api-key.";
                            size_t pp = pit->second.find(pfx);
                            if (pp != std::string::npos) {
                                size_t pe = pit->second.find_first_of(", ", pp + pfx.size());
                                std::string tok = pit->second.substr(pp + pfx.size(), pe == std::string::npos ? std::string::npos : pe - (pp + pfx.size()));
                                if (!tok.empty()) auth_hdrs["authorization"] = "Bearer " + tok;
                            }
                        }
                    }
                }
                if (v1_auth_gate(fd, method, path, auth_hdrs, "")) {
                    return false;
                }
            }
            if (realtime_ws_handler && realtime_ws_handler(fd, query_str, headers_lower)) {
                return false;
            }
        }
        if (admin_http_handler && path.rfind("/api/", 0) == 0) {
            if (admin_http_handler(fd, method, path, query_str, headers_lower, body)) {
                return false;
            }
        }
        if (path == "/health" || path == "/v1/health") {
            std::ostringstream hj;
            hj << "{\"status\":\"ok\"";
            if (mirage_enabled) {
                hj << ",\"mirage\":{\"enabled\":true,\"model\":\"cactus-mirage-51m\"}";
            }
            if (memory_json_provider) {
                hj << ",\"process\":" << read_proc_mem_json()
                   << ",\"engine\":" << memory_json_provider();
            }
            if (npu_sup) {
                auto hr = npu_sup->forward("GET", "/health", "", 1500);
                if (hr.status == 200) {
                    hj << ",\"npu_isolated\":true,\"npu\":" << hr.body;
                } else {
                    hj << ",\"npu_isolated\":true,\"npu\":{\"enabled\":true,\"worker_ready\":false}";
                }
            } else if (npu) {
                hj << ",\"npu\":" << npu->health_json_fragment();
            }
            hj << "}";
            send_json(fd, 200, hj.str(), want_ka, req_id_hdr);
            return want_ka;
        }
        if (method == "GET" && (path == "/v1/memory" || path == "/memory")) {
            send_json(fd, 200, build_memory_json(), want_ka, req_id_hdr);
            return want_ka;
        }
        if (method == "GET" && path == "/metrics") {
            std::string body_prom;
            if (metrics_provider) {
                body_prom = metrics_provider();
            } else {
                ServerMetrics empty;
                body_prom = empty.render_prometheus();
            }
            send_response(fd, 200, "text/plain; version=0.0.4; charset=utf-8", body_prom, want_ka, req_id_hdr);
            return want_ka;
        }
        if (method == "GET" && (path == "/v1/loras" || path == "/loras")) {
            std::string body_l = loras_json_provider ? loras_json_provider() : "{\"object\":\"list\",\"data\":[]}";
            send_json(fd, 200, body_l, want_ka, req_id_hdr);
            return want_ka;
        }
        if (path == "/v1/models" || (method == "GET" && path.rfind("/v1/models/", 0) == 0 && path.size() > 11)) {
            auto fill_npu_meta = [](ModelListEntry& e) {
                e.backend = "npu";
                if (e.id == "qwen3-embedding-0.6b") {
                    e.kind = "embedding"; e.context_window = 32768; e.has_reasoning = true; e.reasoning = false; e.input_modalities = {"text"};
                } else if (e.id == "qwen3-reranker-0.6b") {
                    e.kind = "rerank"; e.context_window = 32768; e.has_reasoning = true; e.reasoning = false; e.input_modalities = {"text"};
                } else if (e.id == "decider-0.8b") {
                    e.kind = "classifier"; e.context_window = 32768; e.has_reasoning = true; e.reasoning = false; e.input_modalities = {"text"};
                } else if (e.id == "qwen3.5-2b") {
                    e.kind = "chat"; e.context_window = 32768; e.has_reasoning = true; e.reasoning = true;
                    e.reasoning_efforts = {"off", "low", "high", "xhigh"}; e.input_modalities = {"text"};
                } else if (e.id == "cohere-transcribe-2-nano" || e.id == "qwen3-asr-1.7b" || e.id == "qwen3-asr-0.6b") {
                    e.kind = "asr"; e.has_reasoning = true; e.reasoning = false; e.input_modalities = {"audio"};
                } else if (e.id == "ecapa-tdnn-diarize") {
                    e.kind = "diarize"; e.has_reasoning = true; e.reasoning = false; e.input_modalities = {"audio"};
                } else if (e.id == "qwen3-tts") {
                    e.kind = "tts"; e.has_reasoning = true; e.reasoning = false; e.input_modalities = {"text"};
                } else if (e.id == "flux2-klein-4b") {
                    e.kind = "image"; e.has_reasoning = true; e.reasoning = false; e.input_modalities = {"text"};
                } else {
                    e.kind = "chat"; e.input_modalities = {"text"};
                }
            };
            auto append_entry_json = [&](std::ostringstream& o, const ModelListEntry& e, bool include_owned_by) {
                o << "{\"id\":\"" << json_escape(e.id)
                  << "\",\"object\":\"model\"";
                if (include_owned_by) o << ",\"owned_by\":\"helios\"";
                o << ",\"backend\":\"" << json_escape(e.backend) << "\""
                  << ",\"kind\":\"" << json_escape(e.kind.empty() ? "chat" : e.kind) << "\"";
                if (e.context_window > 0) o << ",\"context_window\":" << e.context_window;
                if (e.max_tokens > 0) o << ",\"max_tokens\":" << e.max_tokens;
                if (e.has_reasoning) o << ",\"reasoning\":" << (e.reasoning ? "true" : "false");
                if (!e.reasoning_efforts.empty()) {
                    o << ",\"reasoning_effort\":[";
                    for (size_t ri = 0; ri < e.reasoning_efforts.size(); ++ri) {
                        if (ri) o << ",";
                        o << "\"" << json_escape(e.reasoning_efforts[ri]) << "\"";
                    }
                    o << "]";
                }
                if (!e.input_modalities.empty()) {
                    o << ",\"input_modalities\":[";
                    for (size_t mi = 0; mi < e.input_modalities.size(); ++mi) {
                        if (mi) o << ",";
                        o << "\"" << json_escape(e.input_modalities[mi]) << "\"";
                    }
                    o << "]";
                }
                if (e.has_loaded) {
                    o << ",\"loaded\":" << (e.loaded ? "true" : "false");
                    if (!e.state.empty()) o << ",\"state\":\"" << json_escape(e.state) << "\"";
                }
                o << "}";
            };

            std::vector<ModelListEntry> entries;
            std::vector<std::string> emitted_ids;
            auto push_entry = [&](ModelListEntry e) {
                if (e.id.empty() || e.id == "none") return;
                for (const auto& ex : emitted_ids) if (ex == e.id) return;
                emitted_ids.push_back(e.id);
                entries.push_back(std::move(e));
            };
            if (hub_model_entries_provider) {
                for (auto e : hub_model_entries_provider()) {
                    if (e.backend.empty()) e.backend = "hub";
                    push_entry(std::move(e));
                }
            } else if (hub_models_provider) {
                for (const auto& hid : hub_models_provider()) {
                    ModelListEntry e; e.id = hid; e.backend = "hub"; e.kind = "chat"; e.input_modalities = {"text"};
                    push_entry(std::move(e));
                }
            }
            if (!model_name.empty() && model_name != "none") {
                ModelListEntry e;
                e.id = model_name; e.backend = "gpu"; e.kind = "chat";
                e.has_reasoning = true; e.reasoning = true;
                e.reasoning_efforts = {"off", "low", "high", "xhigh"};
                e.input_modalities = {"text"};
                e.has_loaded = true; e.loaded = true; e.state = "ready";
                push_entry(std::move(e));
            }
            if (mirage_enabled) {
                ModelListEntry e;
                e.id = "cactus-mirage-51m"; e.backend = "gpu"; e.kind = "ocr";
                e.has_reasoning = true; e.reasoning = false;
                e.input_modalities = {"image"};
                e.has_loaded = true; e.loaded = true; e.state = "ready";
                push_entry(std::move(e));
            }
            if (npu_sup) {
                for (const auto& nid : npu_sup->configured_models) {
                    ModelListEntry e; e.id = nid; fill_npu_meta(e);
                    push_entry(std::move(e));
                }
            } else if (npu) {
                for (const auto& nid : npu->model_ids()) {
                    ModelListEntry e; e.id = nid; fill_npu_meta(e);
                    push_entry(std::move(e));
                }
            }

            if (path == "/v1/models") {
                std::ostringstream j;
                j << "{\"object\":\"list\",\"data\":[";
                for (size_t i = 0; i < entries.size(); ++i) {
                    if (i) j << ",";
                    append_entry_json(j, entries[i], false);
                }
                j << "]}";
                send_json(fd, 200, j.str(), want_ka, req_id_hdr);
                return want_ka;
            }
            std::string target = path.substr(11);
            for (const auto& e : entries) {
                if (e.id == target) {
                    std::ostringstream j;
                    append_entry_json(j, e, true);
                    send_json(fd, 200, j.str(), want_ka, req_id_hdr);
                    return want_ka;
                }
            }
            send_json(fd, 404, "{\"error\":{\"type\":\"model_not_found\",\"message\":\"Model '" + json_escape(target) + "' not found\"}}", want_ka, req_id_hdr);
            return want_ka;
        }
        // GET / DELETE / POST cancel on stateful /v1/responses/{id}
        if (path.rfind("/v1/responses/", 0) == 0 || path.rfind("/responses/", 0) == 0) {
            std::string rest = (path.rfind("/v1/responses/", 0) == 0) ? path.substr(14) : path.substr(11);
            size_t sl = rest.find('/');
            std::string rid = (sl == std::string::npos) ? rest : rest.substr(0, sl);
            std::string act = (sl == std::string::npos) ? "" : rest.substr(sl + 1);
            if (!rid.empty() && act.empty() && method == "GET") {
                std::string json_out;
                {
                    std::lock_guard<std::mutex> lk(resp_store_mu_);
                    auto it = resp_store_.find(rid);
                    if (it != resp_store_.end()) json_out = it->second.response_json;
                }
                if (json_out.empty()) {
                    send_json(fd, 404, "{\"error\":{\"type\":\"not_found\",\"message\":\"Response '" + json_escape(rid) + "' not found\"}}", want_ka, req_id_hdr);
                } else {
                    send_json(fd, 200, json_out, want_ka, req_id_hdr);
                }
                return want_ka;
            }
            if (!rid.empty() && act.empty() && method == "DELETE") {
                bool removed = false;
                {
                    std::lock_guard<std::mutex> lk(resp_store_mu_);
                    auto it = resp_store_.find(rid);
                    if (it != resp_store_.end()) {
                        if (it->second.cancel_flag) it->second.cancel_flag->store(true, std::memory_order_relaxed);
                        resp_store_.erase(it);
                        removed = true;
                    }
                }
                if (!removed) {
                    send_json(fd, 404, "{\"error\":{\"type\":\"not_found\",\"message\":\"Response '" + json_escape(rid) + "' not found\"}}", want_ka, req_id_hdr);
                } else {
                    send_json(fd, 200, "{\"id\":\"" + json_escape(rid) + "\",\"object\":\"response.deleted\",\"deleted\":true}", want_ka, req_id_hdr);
                }
                return want_ka;
            }
            if (!rid.empty() && act == "cancel" && method == "POST") {
                std::string json_out;
                {
                    std::lock_guard<std::mutex> lk(resp_store_mu_);
                    auto it = resp_store_.find(rid);
                    if (it != resp_store_.end()) {
                        if (it->second.cancel_flag) it->second.cancel_flag->store(true, std::memory_order_relaxed);
                        if (it->second.status == "in_progress" || it->second.status == "queued") {
                            it->second.status = "cancelled";
                            it->second.response_json = "{\"id\":\"" + json_escape(rid) + "\",\"object\":\"response\",\"status\":\"cancelled\",\"model\":\"" + json_escape(it->second.model) + "\",\"output\":[],\"output_text\":\"\"}";
                        }
                        json_out = it->second.response_json;
                    }
                }
                if (json_out.empty()) {
                    send_json(fd, 404, "{\"error\":{\"type\":\"not_found\",\"message\":\"Response '" + json_escape(rid) + "' not found\"}}", want_ka, req_id_hdr);
                } else {
                    send_json(fd, 200, json_out, want_ka, req_id_hdr);
                }
                return want_ka;
            }
        }
        // OpenAI /v1/files and /v1/batches endpoints (idle-priority async batch jobs)
        if (v1_files_batches_handler &&
            (path == "/v1/files" || path.rfind("/v1/files/", 0) == 0 ||
             path == "/v1/batches" || path.rfind("/v1/batches/", 0) == 0)) {
            if (v1_auth_gate && v1_auth_gate(fd, method, path, headers_lower, "")) {
                return false;
            }
            if (v1_files_batches_handler(fd, method, path, query_str, headers_lower, body)) {
                return false;
            }
        }
        // Enforce user/token authentication, model allowlists, RPM/TPM rate limits, and quotas on all /v1/* inference POST requests
        if (v1_auth_gate && method == "POST" &&
            (path == "/v1/chat/completions" || path == "/chat/completions" ||
             path == "/v1/completions" || path == "/completions" ||
             path == "/v1/responses" || path == "/responses" ||
             path == "/v1/messages" || path == "/messages" ||
             path == "/v1/messages/count_tokens" || path == "/messages/count_tokens" ||
             path == "/v1/tokenize" || path == "/tokenize" ||
             path == "/v1/detokenize" || path == "/detokenize" ||
             path == "/v1/embeddings" || path == "/embeddings" ||
             path == "/v1/rerank" || path == "/rerank" ||
             path == "/v1/systemone" || path == "/systemone" ||
             path == "/v1/images/generations" || path == "/images/generations" ||
             path == "/v1/audio/speech" || path == "/audio/speech" ||
             path == "/v1/audio/transcriptions" || path == "/audio/transcriptions" ||
             path == "/v1/vision/infer" || path == "/vision/infer" ||
             path == "/v1/vision/infer_batch" || path == "/vision/infer_batch" ||
             path == "/api/chat" || path == "/api/generate" ||
             path == "/api/embed" || path == "/api/embeddings")) {
            if (v1_auth_gate(fd, method, path, headers_lower, body)) {
                return false;
            }
        }
        // In Hub mode, route managed model requests via ModelOrchestrator before local NPU/engine dispatch
        if (hub_proxy_handler && hub_proxy_handler(fd, method, path, headers_lower, body)) {
            return false;
        }
        // --- Standalone / Native Worker /v1/tokenize & /v1/detokenize ---
        if (method == "POST" && (path == "/v1/tokenize" || path == "/tokenize")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ) {
                send_json(fd, 400, "{\"error\":{\"message\":\"Request body must be a JSON object\"}}", want_ka, req_id_hdr);
                return want_ka;
            }
            bool add_special = !(root.has("add_special") && root.at("add_special").type == JsonVal::J_BOOL && !root.at("add_special").b);
            std::string text;
            if (root.has("prompt") && root.at("prompt").type == JsonVal::J_STR) text = root.at("prompt").str;
            else if (root.has("text") && root.at("text").type == JsonVal::J_STR) text = root.at("text").str;
            else if (root.has("content") && root.at("content").type == JsonVal::J_STR) text = root.at("content").str;
            else if (root.has("messages") && root.at("messages").type == JsonVal::J_ARR) {
                auto msgs = parse_chat_messages(root.at("messages"));
                text = format_chat_prompt(chat_format, msgs, false);
            }
            std::string mdl = (root.has("model") && root.at("model").type == JsonVal::J_STR && !root.at("model").str.empty())
                                  ? root.at("model").str : model_name;
            if (tokenize_fn) {
                auto ids = tokenize_fn(text, add_special);
                std::ostringstream o;
                o << "{\"model\":\"" << json_escape(mdl) << "\",\"exact\":true,\"count\":" << ids.size() << ",\"tokens\":[";
                for (size_t i = 0; i < ids.size(); ++i) { if (i) o << ","; o << ids[i]; }
                o << "]}";
                send_json(fd, 200, o.str(), want_ka, req_id_hdr);
            } else {
                size_t approx = text.empty() ? 0 : std::max<size_t>(1, (text.size() * 10 + 36) / 37);
                send_json(fd, 200,
                          "{\"model\":\"" + json_escape(mdl) + "\",\"exact\":false,\"approximate\":true,\"count\":" +
                          std::to_string(approx) + ",\"tokens\":[]}",
                          want_ka, req_id_hdr);
            }
            return want_ka;
        }
        if (method == "POST" && (path == "/v1/detokenize" || path == "/detokenize")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ || !root.has("tokens") || root.at("tokens").type != JsonVal::J_ARR) {
                send_json(fd, 400, "{\"error\":{\"message\":\"Missing 'tokens' array\"}}", want_ka, req_id_hdr);
                return want_ka;
            }
            std::vector<int32_t> ids;
            for (const auto& t : root.at("tokens").arr) {
                if (t.type == JsonVal::J_NUM) ids.push_back(int32_t(t.num));
            }
            std::string mdl = (root.has("model") && root.at("model").type == JsonVal::J_STR && !root.at("model").str.empty())
                                  ? root.at("model").str : model_name;
            if (detokenize_fn) {
                std::string txt = detokenize_fn(ids);
                send_json(fd, 200, "{\"model\":\"" + json_escape(mdl) + "\",\"exact\":true,\"text\":\"" + json_escape(txt) + "\"}", want_ka, req_id_hdr);
            } else {
                send_json(fd, 503, "{\"error\":{\"message\":\"Detokenizer unavailable for this model\"}}", want_ka, req_id_hdr);
            }
            return want_ka;
        }
        // --- Standalone Ollama Compatibility API (/api/version, /api/tags, /api/show, /api/chat, /api/generate, /api/embed) ---
        if (method == "GET" && path == "/api/version") {
            send_json(fd, 200, "{\"version\":\"0.6.0-helios\"}", want_ka, req_id_hdr);
            return want_ka;
        }
        if (method == "GET" && path == "/api/tags") {
            std::ostringstream o;
            o << "{\"models\":[";
            bool first = true;
            auto emit = [&](const std::string& id) {
                if (id.empty() || id == "none") return;
                if (!first) o << ",";
                first = false;
                o << "{\"name\":\"" << json_escape(id) << "\",\"model\":\"" << json_escape(id)
                  << "\",\"modified_at\":\"" << ollama_iso_timestamp()
                  << "\",\"size\":0,\"digest\":\"\",\"details\":{\"format\":\"gguf\",\"family\":\"helios\"}}";
            };
            emit(model_name);
            if (npu_sup) { for (const auto& nid : npu_sup->configured_models) emit(nid); }
            else if (npu) { for (const auto& nid : npu->model_ids()) emit(nid); }
            o << "]}";
            send_json(fd, 200, o.str(), want_ka, req_id_hdr);
            return want_ka;
        }
        if (method == "POST" && path == "/api/show") {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string nm = model_name;
            if (root.type == JsonVal::J_OBJ) {
                if (root.has("model") && root.at("model").type == JsonVal::J_STR) nm = root.at("model").str;
                else if (root.has("name") && root.at("name").type == JsonVal::J_STR) nm = root.at("name").str;
            }
            send_json(fd, 200,
                      "{\"modelfile\":\"\",\"parameters\":\"\",\"template\":\"\",\"details\":{\"format\":\"gguf\",\"family\":\"helios\"},\"model_info\":{\"general.name\":\"" +
                      json_escape(nm) + "\"}}",
                      want_ka, req_id_hdr);
            return want_ka;
        }
        if (method == "POST" && (path == "/api/embed" || path == "/api/embeddings")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string oai_req = body;
            std::string mdl = "qwen3-embedding-0.6b";
            if (root.type == JsonVal::J_OBJ) {
                if (root.has("model") && root.at("model").type == JsonVal::J_STR && !root.at("model").str.empty()) mdl = root.at("model").str;
                JsonVal req_o; req_o.type = JsonVal::J_OBJ;
                JsonVal mv; mv.type = JsonVal::J_STR; mv.str = mdl; req_o.obj["model"] = mv;
                if (root.has("input")) req_o.obj["input"] = root.at("input");
                else if (root.has("prompt")) req_o.obj["input"] = root.at("prompt");
                oai_req = json_stringify(req_o);
            }
            auto r = route_npu("POST", "/v1/embeddings", oai_req);
            if (r.status != 200) {
                send_response(fd, r.status, r.content_type, r.body, want_ka, req_id_hdr);
                return want_ka;
            }
            JsonParser rjp{r.body, 0};
            JsonVal rroot = rjp.parse();
            std::ostringstream o;
            o << "{\"model\":\"" << json_escape(mdl) << "\",\"embeddings\":[";
            std::string first_emb = "[]";
            if (rroot.type == JsonVal::J_OBJ && rroot.has("data") && rroot.at("data").type == JsonVal::J_ARR) {
                for (size_t i = 0; i < rroot.at("data").arr.size(); ++i) {
                    if (i) o << ",";
                    std::string es = rroot.at("data").arr[i].has("embedding") ? json_stringify(rroot.at("data").arr[i].at("embedding")) : "[]";
                    if (i == 0) first_emb = es;
                    o << es;
                }
            }
            o << "],\"embedding\":" << first_emb << "}";
            send_json(fd, 200, o.str(), want_ka, req_id_hdr);
            return want_ka;
        }
        if (method == "POST" && (path == "/api/chat" || path == "/api/generate")) {
            bool is_gen = (path == "/api/generate");
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            std::string oai_body, perr;
            bool want_stream = true;
            if (!ollama_request_to_openai_json(root, is_gen, "", oai_body, want_stream, perr)) {
                send_json(fd, 400, "{\"error\":\"" + json_escape(perr) + "\"}", want_ka, req_id_hdr);
                return want_ka;
            }
            JsonParser ojp{oai_body, 0};
            JsonVal oroot = ojp.parse();
            GenRequest gr;
            gr.model = (oroot.has("model") && oroot.at("model").type == JsonVal::J_STR && !oroot.at("model").str.empty())
                           ? oroot.at("model").str : model_name;
            gr.stream = want_stream;
            if (oroot.has("max_tokens")) gr.max_tokens = int(oroot.at("max_tokens").num);
            if (oroot.has("temperature")) gr.temperature = float(oroot.at("temperature").num);
            if (oroot.has("top_p")) gr.top_p = float(oroot.at("top_p").num);
            if (oroot.has("top_k")) gr.top_k = int(oroot.at("top_k").num);
            if (oroot.has("min_p")) gr.min_p = float(oroot.at("min_p").num);
            if (oroot.has("seed")) gr.seed = uint64_t(oroot.at("seed").num);
            if (oroot.has("messages")) gr.messages = parse_chat_messages(oroot.at("messages"));
            parse_tools_and_choice(oroot, gr.tools, gr.tool_choice, gr.tool_choice_name);
            parse_priority_and_timeout(root, gr);
            auto cancelled_flag = std::make_shared<std::atomic<bool>>(false);
            auto timed_out_flag = std::make_shared<std::atomic<bool>>(false);
            gr.is_cancelled = make_cancel_checker(fd, gr.timeout_ms, cancelled_flag, timed_out_flag);
            auto t0 = std::chrono::steady_clock::now();
            if (gr.stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/x-ndjson\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n" +
                    req_id_hdr +
                    "Connection: close\r\n\r\n";
                if (!send_str(fd, hdr)) return false;
                std::string uc, ur;
                auto st = handler(gr, [&](const std::string& dc, const std::string& dr) {
                    std::string oc, or_;
                    if (!dc.empty()) { uc += dc; oc = utf8_extract_complete(uc); }
                    if (!dr.empty()) { ur += dr; or_ = utf8_extract_complete(ur); }
                    if ((!oc.empty() || !or_.empty()) && !cancelled_flag->load(std::memory_order_relaxed)) {
                        std::string ln = build_ollama_chunk_json(gr.model, is_gen, oc, or_, false) + "\n";
                        if (!send_str(fd, ln)) cancelled_flag->store(true, std::memory_order_relaxed);
                    }
                });
                if (!st.cancelled && !cancelled_flag->load(std::memory_order_relaxed)) {
                    if (!uc.empty() || !ur.empty()) {
                        send_str(fd, build_ollama_chunk_json(gr.model, is_gen, uc, ur, false) + "\n");
                    }
                    int64_t dur_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                    send_str(fd, build_ollama_chunk_json(gr.model, is_gen, "", "", true, st.finish_reason, st.prompt_n, st.pred_n, dur_ns) + "\n");
                }
                return false;
            } else {
                auto st = handler(gr, nullptr);
                if (st.overloaded) {
                    send_json(fd, 503, "{\"error\":\"Server queue overloaded; retry shortly\"}", want_ka, req_id_hdr + "Retry-After: 2\r\n");
                    return want_ka;
                }
                if (st.timed_out || timed_out_flag->load(std::memory_order_relaxed)) {
                    send_json(fd, 504, "{\"error\":\"Request timed out\"}", want_ka, req_id_hdr);
                    return want_ka;
                }
                if (st.cancelled || cancelled_flag->load(std::memory_order_relaxed)) return false;
                int64_t dur_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - t0).count();
                send_json(fd, 200,
                          build_ollama_chunk_json(gr.model, is_gen, st.content, st.reasoning, true, st.finish_reason, st.prompt_n, st.pred_n, dur_ns),
                          want_ka, req_id_hdr);
                return want_ka;
            }
        }
        // --- Native GPU Cactus Mirage 51.3M Vision Detection / Masks / OCR Endpoints ---
        if (method == "POST" && (path == "/v1/vision/infer" || path == "/vision/infer" ||
                                 path == "/v1/vision/infer_batch" || path == "/vision/infer_batch")) {
            auto t0 = std::chrono::steady_clock::now();
            int st_code = 503;
            std::string resp_preview;
            if (mirage_vision_handler) {
                auto r = mirage_vision_handler(path, headers_lower, body);
                st_code = r.status;
                resp_preview = r.body;
                send_response(fd, r.status, r.content_type, r.body, want_ka, req_id_hdr);
            } else {
                send_json(fd, 503, "{\"error\":{\"type\":\"mirage_disabled\",\"message\":\"Mirage vision detector not enabled. Start helios with --mirage-weights or HELIOS_MIRAGE_WEIGHTS.\"}}", want_ka, req_id_hdr);
            }
            if (v1_local_audit) {
                LocalAuditRecord rec;
                rec.endpoint = path;
                rec.model = "cactus-mirage-51m";
                rec.status = st_code;
                rec.req_body = body;
                rec.resp_content = resp_preview;
                rec.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                v1_local_audit(headers_lower, rec);
            }
            return want_ka;
        }
        // --- Embedded NPU Supporting-Model Endpoints (in-process OR isolated supervised child) ---
        if ((method == "GET" && (path == "/v1/audio/voices" || path == "/audio/voices")) ||
            (method == "POST" && (path == "/v1/embeddings" || path == "/embeddings" ||
                                  path == "/v1/rerank" || path == "/rerank" ||
                                  path == "/v1/systemone" || path == "/systemone" ||
                                  path == "/v1/audio/transcriptions" || path == "/audio/transcriptions" ||
                                  path == "/v1/audio/speech" || path == "/audio/speech" ||
                                  path == "/v1/images/generations" || path == "/images/generations"))) {
            auto t0 = std::chrono::steady_clock::now();
            auto r = route_npu(method, path, body);
            send_response(fd, r.status, r.content_type, r.body, want_ka, req_id_hdr);
            if (method == "POST" && v1_local_audit) {
                LocalAuditRecord rec;
                rec.endpoint = path;
                rec.status = r.status;
                rec.req_body = body;
                rec.resp_content = (r.content_type.find("json") != std::string::npos) ? r.body : ("[" + r.content_type + " " + std::to_string(r.body.size()) + " bytes]");
                rec.duration_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                v1_local_audit(headers_lower, rec);
            }
            return want_ka;
        }
        if (method == "POST" && (path == "/v1/chat/completions" || path == "/chat/completions")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ || !root.has("messages")) {
                send_json(fd, 400, "{\"error\":{\"message\":\"Missing messages\"}}", want_ka, req_id_hdr);
                return want_ka;
            }
            GenRequest gr;
            gr.model = root.has("model") ? root.at("model").str : model_name;
            if (npu_has_model(gr.model)) {
                bool want_stream = root.has("stream") && root.at("stream").b;
                if (want_stream && npu && npu->can_serve_model("qwen3.5-2b")) {
                    std::vector<ChatMessage> msgs = parse_chat_messages(root.at("messages"));
                    std::vector<JsonVal> tools;
                    std::string tool_choice = "auto", tool_choice_name;
                    parse_tools_and_choice(root, tools, tool_choice, tool_choice_name);
                    bool thinking = false;
                    if (root.has("chat_template_kwargs") && root.at("chat_template_kwargs").has("enable_thinking")) {
                        thinking = root.at("chat_template_kwargs").at("enable_thinking").b;
                    }
                    std::string prompt = format_qwen4_prompt(msgs, thinking, tools, tool_choice, tool_choice_name, "", false);
                    int max_tok = root.has("max_tokens") ? int(root.at("max_tokens").num)
                                : (root.has("max_completion_tokens") ? int(root.at("max_completion_tokens").num) : 512);
                    float temp  = root.has("temperature") ? float(root.at("temperature").num) : 0.7f;
                    int top_k   = root.has("top_k") ? int(root.at("top_k").num) : 20;
                    float top_p = root.has("top_p") ? float(root.at("top_p").num) : 0.95f;
                    uint64_t seed = root.has("seed") ? uint64_t(root.at("seed").num) : 42;
                    long created = long(std::time(nullptr));

                    std::string hdr =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n"
                        "Connection: close\r\n\r\n";
                    send_str(fd, hdr);
                    std::string role_ev = "data: {\"id\":\"chatcmpl-npu\",\"object\":\"chat.completion.chunk\",\"created\":"
                        + std::to_string(created) + ",\"model\":\"qwen3.5-2b\","
                        "\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\"},\"finish_reason\":null}]}\n\n";
                    send_str(fd, role_ev);

                    std::string npu_utf8_pending;
                    auto r = npu->execute_npu_chat(gr.model, prompt, max_tok, temp, top_k, top_p, seed,
                        [&](const std::string& piece) {
                            npu_utf8_pending += piece;
                            std::string ready = utf8_extract_complete(npu_utf8_pending);
                            if (ready.empty()) return;
                            std::string ev = "data: {\"id\":\"chatcmpl-npu\",\"object\":\"chat.completion.chunk\",\"created\":"
                                + std::to_string(created) + ",\"model\":\"qwen3.5-2b\","
                                "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(ready) + "\"},\"finish_reason\":null}]}\n\n";
                            send_str(fd, ev);
                        });
                    if (!npu_utf8_pending.empty()) {
                        std::string ev = "data: {\"id\":\"chatcmpl-npu\",\"object\":\"chat.completion.chunk\",\"created\":"
                            + std::to_string(created) + ",\"model\":\"qwen3.5-2b\","
                            "\"choices\":[{\"index\":0,\"delta\":{\"content\":\"" + json_escape(npu_utf8_pending) + "\"},\"finish_reason\":null}]}\n\n";
                        send_str(fd, ev);
                        npu_utf8_pending.clear();
                    }
                    std::string fin = "stop";
                    if (r.body.find("\"finish_reason\":\"length\"") != std::string::npos) fin = "length";
                    std::string end_ev = "data: {\"id\":\"chatcmpl-npu\",\"object\":\"chat.completion.chunk\",\"created\":"
                        + std::to_string(created) + ",\"model\":\"qwen3.5-2b\","
                        "\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fin + "\"}]}\n\ndata: [DONE]\n\n";
                    send_str(fd, end_ev);
                    return false;
                }
                auto r = route_npu(method, path, body);
                if (want_stream && r.status == 200) {
                    // Isolated worker SSE fallback: emit valid OpenAI SSE chunks + [DONE]
                    JsonParser rjp{r.body, 0};
                    JsonVal rroot = rjp.parse();
                    std::string content, fin = "stop";
                    if (rroot.type == JsonVal::J_OBJ && rroot.has("choices") && !rroot.at("choices").arr.empty()) {
                        const auto& c0 = rroot.at("choices").arr[0];
                        if (c0.has("message") && c0.at("message").has("content")) content = c0.at("message").at("content").str;
                        if (c0.has("finish_reason")) fin = c0.at("finish_reason").str;
                    }
                    long created = long(std::time(nullptr));
                    std::string sse =
                        "HTTP/1.1 200 OK\r\n"
                        "Content-Type: text/event-stream\r\n"
                        "Cache-Control: no-cache\r\n" +
                        req_id_hdr +
                        "Connection: close\r\n\r\n"
                        "data: {\"id\":\"chatcmpl-npu\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"qwen3.5-2b\",\"choices\":[{\"index\":0,\"delta\":{\"role\":\"assistant\",\"content\":\"" + json_escape(content) +
                        "\"},\"finish_reason\":null}]}\n\n"
                        "data: {\"id\":\"chatcmpl-npu\",\"object\":\"chat.completion.chunk\",\"created\":" + std::to_string(created) +
                        ",\"model\":\"qwen3.5-2b\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"" + fin + "\"}]}\n\n"
                        "data: [DONE]\n\n";
                    send_str(fd, sse);
                    return false;
                } else {
                    send_json(fd, r.status, r.body, want_ka, req_id_hdr);
                    return want_ka;
                }
            }
            if (root.has("max_tokens"))            gr.max_tokens = int(root.at("max_tokens").num);
            if (root.has("max_completion_tokens")) gr.max_tokens = int(root.at("max_completion_tokens").num);
            if (root.has("temperature"))           gr.temperature = float(root.at("temperature").num);
            if (root.has("top_p"))                 gr.top_p = float(root.at("top_p").num);
            if (root.has("top_k"))                 gr.top_k = int(root.at("top_k").num);
            if (root.has("min_p"))                 gr.min_p = std::clamp(float(root.at("min_p").num), 0.0f, 1.0f);
            if (root.has("presence_penalty"))      gr.presence_penalty = std::clamp(float(root.at("presence_penalty").num), -2.0f, 2.0f);
            if (root.has("frequency_penalty"))     gr.frequency_penalty = std::clamp(float(root.at("frequency_penalty").num), -2.0f, 2.0f);
            if (root.has("repetition_penalty"))    gr.repetition_penalty = std::clamp(float(root.at("repetition_penalty").num), 0.05f, 10.0f);
            if (root.has("repeat_penalty"))        gr.repetition_penalty = std::clamp(float(root.at("repeat_penalty").num), 0.05f, 10.0f);
            if (root.has("logprobs") && root.at("logprobs").type == JsonVal::J_BOOL) {
                gr.logprobs = root.at("logprobs").b;
            }
            if (root.has("top_logprobs") && root.at("top_logprobs").type == JsonVal::J_NUM) {
                gr.top_logprobs = std::clamp(int(root.at("top_logprobs").num), 0, 20);
                if (gr.top_logprobs > 0) gr.logprobs = true;
            }
            if (root.has("stop")) {
                const auto& sv = root.at("stop");
                if (sv.type == JsonVal::J_STR && !sv.str.empty()) {
                    gr.stop.push_back(sv.str);
                } else if (sv.type == JsonVal::J_ARR) {
                    for (const auto& item : sv.arr) {
                        if (item.type == JsonVal::J_STR && !item.str.empty()) gr.stop.push_back(item.str);
                    }
                }
            }
            if (root.has("seed"))                  gr.seed = uint64_t(root.at("seed").num);
            if (root.has("stream"))                gr.stream = root.at("stream").b;
            if (root.has("cache_prompt") && root.at("cache_prompt").type == JsonVal::J_BOOL) {
                gr.cache_prompt = root.at("cache_prompt").b;
            }
            if (root.has("cache_persist") && root.at("cache_persist").type == JsonVal::J_BOOL) {
                gr.cache_persist = root.at("cache_persist").b;
            }
            parse_lora_fields(root, gr);
            parse_priority_and_timeout(root, gr);
            // Resolve reasoning_effort / enable_thinking (server default -> per-request overrides)
            std::string eff = normalize_qwen4_reasoning_effort(default_reasoning_effort);
            if (eff.empty()) eff = "low";
            bool has_explicit_thinking = false;
            bool explicit_thinking = true;
            if (root.has("reasoning_effort") && root.at("reasoning_effort").type == JsonVal::J_STR) {
                std::string req_eff = normalize_qwen4_reasoning_effort(root.at("reasoning_effort").str);
                if (!req_eff.empty()) eff = req_eff;
            }
            if (root.has("reasoning") && root.at("reasoning").type == JsonVal::J_OBJ &&
                root.at("reasoning").has("effort") && root.at("reasoning").at("effort").type == JsonVal::J_STR) {
                std::string req_eff = normalize_qwen4_reasoning_effort(root.at("reasoning").at("effort").str);
                if (!req_eff.empty()) eff = req_eff;
            }
            if (root.has("chat_template_kwargs")) {
                const auto& ctk = root.at("chat_template_kwargs");
                if (ctk.has("reasoning_effort") && ctk.at("reasoning_effort").type == JsonVal::J_STR) {
                    std::string req_eff = normalize_qwen4_reasoning_effort(ctk.at("reasoning_effort").str);
                    if (!req_eff.empty()) eff = req_eff;
                }
                if (ctk.has("enable_thinking") && ctk.at("enable_thinking").type == JsonVal::J_BOOL) {
                    has_explicit_thinking = true;
                    explicit_thinking = ctk.at("enable_thinking").b;
                }
            }
            if (has_explicit_thinking) {
                if (!explicit_thinking) {
                    eff = "off";
                } else if (eff == "off") {
                    eff = "low";
                }
            }
            gr.reasoning_effort = eff;
            gr.enable_thinking = (eff != "off");
            gr.messages = parse_chat_messages(root.at("messages"));
            parse_tools_and_choice(root, gr.tools, gr.tool_choice, gr.tool_choice_name);
            if (root.has("response_format") && root.at("response_format").type != JsonVal::J_NULL) {
                const auto& rf = root.at("response_format");
                if (rf.type != JsonVal::J_OBJ || !rf.has("type") || rf.at("type").type != JsonVal::J_STR) {
                    send_json(fd, 400, "{\"error\":{\"message\":\"response_format must be an object with a string 'type'\"}}", want_ka, req_id_hdr);
                    return want_ka;
                }
                const std::string& rft = rf.at("type").str;
                if (rft == "text") {
                    gr.response_format_type = "text";
                } else if (rft == "json_object") {
                    gr.response_format_type = "json_object";
                } else if (rft == "json_schema") {
                    if (!rf.has("json_schema") || rf.at("json_schema").type != JsonVal::J_OBJ ||
                        !rf.at("json_schema").has("schema") || rf.at("json_schema").at("schema").type != JsonVal::J_OBJ) {
                        send_json(fd, 400, "{\"error\":{\"message\":\"response_format.json_schema.schema must be a JSON object\"}}", want_ka, req_id_hdr);
                        return want_ka;
                    }
                    gr.response_format_type = "json_schema";
                    gr.response_format_schema = rf.at("json_schema").at("schema");
                } else if (rft == "regex") {
                    std::string pat;
                    if (rf.has("pattern") && rf.at("pattern").type == JsonVal::J_STR) pat = rf.at("pattern").str;
                    else if (rf.has("regex") && rf.at("regex").type == JsonVal::J_STR) pat = rf.at("regex").str;
                    else if (rf.has("regex") && rf.at("regex").type == JsonVal::J_OBJ && rf.at("regex").has("pattern")) pat = rf.at("regex").at("pattern").str;
                    if (pat.empty()) {
                        send_json(fd, 400, "{\"error\":{\"message\":\"response_format.type='regex' requires a non-empty 'pattern'\"}}", want_ka, req_id_hdr);
                        return want_ka;
                    }
                    gr.response_format_type = "regex";
                    gr.response_format_regex = std::move(pat);
                } else {
                    send_json(fd, 400, "{\"error\":{\"message\":\"response_format.type must be text, json_object, json_schema, or regex\"}}", want_ka, req_id_hdr);
                    return want_ka;
                }
            }
            if (gr.response_format_type.empty() && root.has("regex") && root.at("regex").type == JsonVal::J_STR && !root.at("regex").str.empty()) {
                gr.response_format_type = "regex";
                gr.response_format_regex = root.at("regex").str;
            }
            auto cancelled_flag = std::make_shared<std::atomic<bool>>(false);
            auto timed_out_flag = std::make_shared<std::atomic<bool>>(false);
            gr.is_cancelled = make_cancel_checker(fd, gr.timeout_ms, cancelled_flag, timed_out_flag);
            bool active_tools = !gr.tools.empty() && gr.tool_choice != "none";

            std::string req_id = "chatcmpl-" + std::to_string(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());
            long created = long(std::time(nullptr));

            if (gr.stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n" +
                    req_id_hdr +
                    "Connection: close\r\n\r\n";
                if (!send_str(fd, hdr)) { return false; }
                std::string utf8_pending_content;
                std::string utf8_pending_reason;
                auto send_delta_raw = [&](const std::string& dc, const std::string& dr) {
                    if ((dc.empty() && dr.empty()) || cancelled_flag->load(std::memory_order_relaxed)) return;
                    std::ostringstream ev;
                    ev << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                       << ",\"model\":\"" << json_escape(gr.model) << "\",\"choices\":[{\"index\":0,\"delta\":{";
                    bool first = true;
                    if (!dr.empty()) { ev << "\"reasoning_content\":\"" << json_escape(dr) << "\""; first = false; }
                    if (!dc.empty()) { if (!first) ev << ","; ev << "\"content\":\"" << json_escape(dc) << "\""; }
                    ev << "},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, ev.str())) {
                        cancelled_flag->store(true, std::memory_order_relaxed);
                    }
                };
                auto send_tool_start = [&](size_t idx, const std::string& tid, const std::string& tname) {
                    if (cancelled_flag->load(std::memory_order_relaxed)) return;
                    std::ostringstream ev;
                    ev << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                       << ",\"model\":\"" << json_escape(gr.model) << "\",\"choices\":[{\"index\":0,\"delta\":{"
                       << "\"tool_calls\":[{\"index\":" << idx << ",\"id\":\"" << json_escape(tid)
                       << "\",\"type\":\"function\",\"function\":{\"name\":\"" << json_escape(tname)
                       << "\",\"arguments\":\"\"}}]},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, ev.str())) {
                        cancelled_flag->store(true, std::memory_order_relaxed);
                    }
                };
                auto send_tool_args_delta = [&](size_t idx, const std::string& args_delta) {
                    if (args_delta.empty() || cancelled_flag->load(std::memory_order_relaxed)) return;
                    std::ostringstream ev;
                    ev << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                       << ",\"model\":\"" << json_escape(gr.model) << "\",\"choices\":[{\"index\":0,\"delta\":{"
                       << "\"tool_calls\":[{\"index\":" << idx << ",\"function\":{\"arguments\":\""
                       << json_escape(args_delta) << "\"}}]},\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, ev.str())) {
                        cancelled_flag->store(true, std::memory_order_relaxed);
                    }
                };

                StreamingToolCallParser tool_parser(gr.tools, "call_");
                if (active_tools) {
                    tool_parser.on_text = [&](const std::string& txt) { send_delta_raw(txt, ""); };
                    tool_parser.on_tool_start = send_tool_start;
                    tool_parser.on_tool_args_delta = send_tool_args_delta;
                }

                auto st = handler(gr, [&](const std::string& d_content, const std::string& d_reason) {
                    std::string out_c, out_r;
                    if (!d_content.empty()) {
                        utf8_pending_content += d_content;
                        out_c = utf8_extract_complete(utf8_pending_content);
                    }
                    if (!d_reason.empty()) {
                        utf8_pending_reason += d_reason;
                        out_r = utf8_extract_complete(utf8_pending_reason);
                    }
                    if (!active_tools) {
                        send_delta_raw(out_c, out_r);
                        return;
                    }
                    if (!out_r.empty()) send_delta_raw("", out_r);
                    if (!out_c.empty()) tool_parser.feed(out_c);
                });

                if (!st.cancelled && !cancelled_flag->load(std::memory_order_relaxed)) {
                    if (!utf8_pending_reason.empty()) {
                        send_delta_raw("", utf8_pending_reason);
                        utf8_pending_reason.clear();
                    }
                    if (active_tools) {
                        if (!utf8_pending_content.empty()) {
                            tool_parser.feed(utf8_pending_content);
                            utf8_pending_content.clear();
                        }
                        tool_parser.finish();
                        if (tool_parser.has_tool_calls()) {
                            st.finish_reason = "tool_calls";
                            st.content = trim_ws(tool_parser.emitted_text);
                        }
                    } else if (!utf8_pending_content.empty()) {
                        send_delta_raw(utf8_pending_content, "");
                        utf8_pending_content.clear();
                    }

                    int eval_n = std::max(0, st.prompt_n - st.cached_n);
                    double pp_tps = st.prompt_ms > 0 ? (eval_n * 1000.0 / st.prompt_ms) : 0.0;
                    double tg_tps = st.pred_ms   > 0 ? (st.pred_n * 1000.0 / st.pred_ms)   : 0.0;
                    std::ostringstream fin;
                    fin << "data: {\"id\":\"" << req_id << "\",\"object\":\"chat.completion.chunk\",\"created\":" << created
                        << ",\"model\":\"" << json_escape(gr.model) << "\",\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\""
                        << st.finish_reason << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_n
                        << ",\"completion_tokens\":" << st.pred_n << ",\"total_tokens\":" << (st.prompt_n + st.pred_n)
                        << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_n << "}"
                        << "},\"timings\":{\"cache_n\":" << st.cached_n << ",\"prompt_n\":" << eval_n
                        << ",\"prompt_ms\":" << st.prompt_ms
                        << ",\"prompt_per_second\":" << pp_tps << ",\"predicted_n\":" << st.pred_n
                        << ",\"predicted_ms\":" << st.pred_ms << ",\"predicted_per_second\":" << tg_tps
                        << ",\"draft_n\":" << st.draft_n << ",\"draft_n_accepted\":" << st.draft_accepted << "}}\n\n"
                        << "data: [DONE]\n\n";
                    send_str(fd, fin.str());
                }
                if (v1_local_audit) {
                    int eval_n = std::max(0, st.prompt_n - st.cached_n);
                    LocalAuditRecord rec;
                    rec.endpoint = path;
                    rec.model = gr.model;
                    rec.status = 200;
                    rec.stream = true;
                    rec.req_body = body;
                    rec.resp_content = st.content;
                    if (rec.resp_content.empty() && active_tools && tool_parser.has_tool_calls()) {
                        rec.resp_content = serialize_tool_calls_json(tool_parser.completed_calls, false);
                    }
                    rec.resp_reasoning = st.reasoning;
                    rec.prompt_tokens = st.prompt_n;
                    rec.completion_tokens = st.pred_n;
                    rec.cached_tokens = st.cached_n;
                    rec.duration_ms = st.prompt_ms + st.pred_ms;
                    rec.pp_tps = st.prompt_ms > 0 ? (eval_n * 1000.0 / st.prompt_ms) : 0.0;
                    rec.tg_tps = st.pred_ms > 0 ? (st.pred_n * 1000.0 / st.pred_ms) : 0.0;
                    v1_local_audit(headers_lower, rec);
                }
                return false;
            } else {
                GenStats st = handler(gr, nullptr);
                if (st.overloaded) {
                    send_json(fd, 503, "{\"error\":{\"type\":\"server_overloaded\",\"message\":\"Inference queue full; retry shortly\"}}",
                              want_ka, req_id_hdr + "Retry-After: 2\r\n");
                    return want_ka;
                }
                if (st.timed_out || timed_out_flag->load(std::memory_order_relaxed)) {
                    send_json(fd, 504, "{\"error\":{\"type\":\"timeout\",\"message\":\"Inference request exceeded timeout\"}}", want_ka, req_id_hdr);
                    return want_ka;
                }
                if (st.cancelled || cancelled_flag->load(std::memory_order_relaxed)) {
                    return false;
                }
                std::vector<ToolCall> calls;
                if (active_tools) {
                    std::string cleaned;
                    calls = parse_qwen_tool_calls(st.content, gr.tools, cleaned);
                    if (!calls.empty()) {
                        st.content = std::move(cleaned);
                        st.finish_reason = "tool_calls";
                    }
                }
                int eval_n = std::max(0, st.prompt_n - st.cached_n);
                double pp_tps = st.prompt_ms > 0 ? (eval_n * 1000.0 / st.prompt_ms) : 0.0;
                double tg_tps = st.pred_ms   > 0 ? (st.pred_n * 1000.0 / st.pred_ms)   : 0.0;
                std::ostringstream resp;
                resp << "{\"id\":\"" << req_id << "\",\"object\":\"chat.completion\",\"created\":" << created
                     << ",\"model\":\"" << json_escape(gr.model) << "\",\"choices\":[{\"index\":0,\"message\":{\"role\":\"assistant\",";
                if (!calls.empty() && st.content.empty()) {
                    resp << "\"content\":null";
                } else {
                    resp << "\"content\":\"" << json_escape(st.content) << "\"";
                }
                if (!calls.empty()) {
                    resp << ",\"tool_calls\":" << serialize_tool_calls_json(calls, false);
                }
                if (!st.reasoning.empty()) {
                    resp << ",\"reasoning_content\":\"" << json_escape(st.reasoning) << "\"";
                }
                resp << "}";
                if (gr.logprobs) {
                    resp << ",\"logprobs\":" << serialize_chat_logprobs_json(st.logprobs);
                }
                resp << ",\"finish_reason\":\"" << st.finish_reason << "\"}],"
                     << "\"usage\":{\"prompt_tokens\":" << st.prompt_n
                     << ",\"completion_tokens\":" << st.pred_n
                     << ",\"total_tokens\":" << (st.prompt_n + st.pred_n)
                     << ",\"prompt_tokens_details\":{\"cached_tokens\":" << st.cached_n << "}},"
                     << "\"timings\":{\"cache_n\":" << st.cached_n
                     << ",\"prompt_n\":" << eval_n
                     << ",\"prompt_ms\":" << st.prompt_ms
                     << ",\"prompt_per_second\":" << pp_tps
                     << ",\"predicted_n\":" << st.pred_n
                     << ",\"predicted_ms\":" << st.pred_ms
                     << ",\"predicted_per_second\":" << tg_tps
                     << ",\"draft_n\":" << st.draft_n
                     << ",\"draft_n_accepted\":" << st.draft_accepted << "}}";
                send_json(fd, 200, resp.str(), want_ka, req_id_hdr);
                if (v1_local_audit) {
                    LocalAuditRecord rec;
                    rec.endpoint = path;
                    rec.model = gr.model;
                    rec.status = 200;
                    rec.stream = false;
                    rec.req_body = body;
                    rec.resp_content = st.content;
                    if (rec.resp_content.empty() && !calls.empty()) {
                        rec.resp_content = serialize_tool_calls_json(calls, false);
                    }
                    rec.resp_reasoning = st.reasoning;
                    rec.prompt_tokens = st.prompt_n;
                    rec.completion_tokens = st.pred_n;
                    rec.cached_tokens = st.cached_n;
                    rec.duration_ms = st.prompt_ms + st.pred_ms;
                    rec.pp_tps = pp_tps;
                    rec.tg_tps = tg_tps;
                    v1_local_audit(headers_lower, rec);
                }
                return want_ka;
            }
        }
        // ====================================================================
        // POST /v1/completions (OpenAI legacy raw text completion endpoint)
        // ====================================================================
        if (method == "POST" && (path == "/v1/completions" || path == "/completions")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ || !root.has("prompt")) {
                send_json(fd, 400, "{\"error\":{\"message\":\"Missing 'prompt' field\"}}", want_ka, req_id_hdr);
                return want_ka;
            }
            GenRequest gr;
            gr.model = root.has("model") ? root.at("model").str : model_name;
            gr.raw_prompt_mode = true;
            gr.enable_thinking = false;
            gr.reasoning_effort = "off";
            if (root.at("prompt").type == JsonVal::J_STR) {
                gr.raw_prompt = root.at("prompt").str;
            } else if (root.at("prompt").type == JsonVal::J_ARR && !root.at("prompt").arr.empty() &&
                       root.at("prompt").arr[0].type == JsonVal::J_STR) {
                gr.raw_prompt = root.at("prompt").arr[0].str;
            } else {
                send_json(fd, 400, "{\"error\":{\"message\":\"'prompt' must be a string or string array\"}}", want_ka, req_id_hdr);
                return want_ka;
            }
            gr.max_tokens = root.has("max_tokens") ? int(root.at("max_tokens").num) : 256;
            if (root.has("temperature"))        gr.temperature = float(root.at("temperature").num);
            if (root.has("top_p"))              gr.top_p = float(root.at("top_p").num);
            if (root.has("top_k"))              gr.top_k = int(root.at("top_k").num);
            if (root.has("min_p"))              gr.min_p = std::clamp(float(root.at("min_p").num), 0.0f, 1.0f);
            if (root.has("presence_penalty"))   gr.presence_penalty = std::clamp(float(root.at("presence_penalty").num), -2.0f, 2.0f);
            if (root.has("frequency_penalty"))  gr.frequency_penalty = std::clamp(float(root.at("frequency_penalty").num), -2.0f, 2.0f);
            if (root.has("repetition_penalty")) gr.repetition_penalty = std::clamp(float(root.at("repetition_penalty").num), 0.05f, 10.0f);
            if (root.has("repeat_penalty"))     gr.repetition_penalty = std::clamp(float(root.at("repeat_penalty").num), 0.05f, 10.0f);
            if (root.has("seed"))               gr.seed = uint64_t(root.at("seed").num);
            if (root.has("stream"))             gr.stream = root.at("stream").b;
            bool echo = root.has("echo") && root.at("echo").type == JsonVal::J_BOOL && root.at("echo").b;
            if (root.has("logprobs") && root.at("logprobs").type == JsonVal::J_NUM) {
                int lp = std::clamp(int(root.at("logprobs").num), 0, 20);
                gr.logprobs = true;
                gr.top_logprobs = lp;
            } else if (root.has("logprobs") && root.at("logprobs").type == JsonVal::J_BOOL && root.at("logprobs").b) {
                gr.logprobs = true;
                gr.top_logprobs = 1;
            }
            if (root.has("stop")) {
                const auto& sv = root.at("stop");
                if (sv.type == JsonVal::J_STR && !sv.str.empty()) gr.stop.push_back(sv.str);
                else if (sv.type == JsonVal::J_ARR) {
                    for (const auto& it : sv.arr) if (it.type == JsonVal::J_STR && !it.str.empty()) gr.stop.push_back(it.str);
                }
            }
            if (root.has("cache_prompt") && root.at("cache_prompt").type == JsonVal::J_BOOL) gr.cache_prompt = root.at("cache_prompt").b;
            if (root.has("cache_persist") && root.at("cache_persist").type == JsonVal::J_BOOL) gr.cache_persist = root.at("cache_persist").b;
            parse_lora_fields(root, gr);
            parse_priority_and_timeout(root, gr);

            auto cancelled_flag = std::make_shared<std::atomic<bool>>(false);
            auto timed_out_flag = std::make_shared<std::atomic<bool>>(false);
            gr.is_cancelled = make_cancel_checker(fd, gr.timeout_ms, cancelled_flag, timed_out_flag);

            std::string req_id = "cmpl-" + std::to_string(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());
            long created = long(std::time(nullptr));

            if (gr.stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n" +
                    req_id_hdr +
                    "Connection: close\r\n\r\n";
                if (!send_str(fd, hdr)) { return false; }
                std::string utf8_pend;
                auto send_txt = [&](const std::string& t) {
                    if (t.empty() || cancelled_flag->load(std::memory_order_relaxed)) return;
                    std::ostringstream ev;
                    ev << "data: {\"id\":\"" << req_id << "\",\"object\":\"text_completion\",\"created\":" << created
                       << ",\"model\":\"" << json_escape(gr.model) << "\",\"choices\":[{\"index\":0,\"text\":\""
                       << json_escape(t) << "\",\"logprobs\":null,\"finish_reason\":null}]}\n\n";
                    if (!send_str(fd, ev.str())) cancelled_flag->store(true, std::memory_order_relaxed);
                };
                if (echo && !gr.raw_prompt.empty()) send_txt(gr.raw_prompt);
                auto st = handler(gr, [&](const std::string& dc, const std::string&) {
                    if (dc.empty()) return;
                    utf8_pend += dc;
                    std::string ready = utf8_extract_complete(utf8_pend);
                    send_txt(ready);
                });
                if (!st.cancelled && !cancelled_flag->load(std::memory_order_relaxed)) {
                    if (!utf8_pend.empty()) send_txt(utf8_pend);
                    std::ostringstream fin;
                    fin << "data: {\"id\":\"" << req_id << "\",\"object\":\"text_completion\",\"created\":" << created
                        << ",\"model\":\"" << json_escape(gr.model) << "\",\"choices\":[{\"index\":0,\"text\":\"\",\"logprobs\":null,\"finish_reason\":\""
                        << st.finish_reason << "\"}],\"usage\":{\"prompt_tokens\":" << st.prompt_n
                        << ",\"completion_tokens\":" << st.pred_n << ",\"total_tokens\":" << (st.prompt_n + st.pred_n) << "}}\n\n"
                        << "data: [DONE]\n\n";
                    send_str(fd, fin.str());
                }
                if (v1_local_audit) {
                    LocalAuditRecord rec;
                    rec.endpoint = path;
                    rec.model = gr.model;
                    rec.status = 200;
                    rec.stream = true;
                    rec.req_body = body;
                    rec.resp_content = st.content;
                    rec.prompt_tokens = st.prompt_n;
                    rec.completion_tokens = st.pred_n;
                    rec.cached_tokens = st.cached_n;
                    rec.duration_ms = st.prompt_ms + st.pred_ms;
                    rec.tg_tps = st.pred_ms > 0 ? (st.pred_n * 1000.0 / st.pred_ms) : 0.0;
                    v1_local_audit(headers_lower, rec);
                }
            } else {
                GenStats st = handler(gr, nullptr);
                if (st.overloaded) {
                    send_json(fd, 503, "{\"error\":{\"type\":\"server_overloaded\",\"message\":\"Inference queue full; retry shortly\"}}",
                              want_ka, req_id_hdr + "Retry-After: 2\r\n");
                    return want_ka;
                }
                if (st.timed_out || timed_out_flag->load(std::memory_order_relaxed)) {
                    send_json(fd, 504, "{\"error\":{\"type\":\"timeout\",\"message\":\"Inference request exceeded timeout\"}}", want_ka, req_id_hdr);
                    return want_ka;
                }
                if (st.cancelled || cancelled_flag->load(std::memory_order_relaxed)) { return false; }
                std::string out_txt = echo ? (gr.raw_prompt + st.content) : st.content;
                std::ostringstream resp;
                resp << "{\"id\":\"" << req_id << "\",\"object\":\"text_completion\",\"created\":" << created
                     << ",\"model\":\"" << json_escape(gr.model) << "\",\"choices\":[{\"index\":0,\"text\":\""
                     << json_escape(out_txt) << "\",\"logprobs\":"
                     << (gr.logprobs ? serialize_completion_logprobs_json(st.logprobs) : "null")
                     << ",\"finish_reason\":\"" << st.finish_reason << "\"}],\"usage\":{\"prompt_tokens\":"
                     << st.prompt_n << ",\"completion_tokens\":" << st.pred_n
                     << ",\"total_tokens\":" << (st.prompt_n + st.pred_n) << "}}";
                send_json(fd, 200, resp.str(), want_ka, req_id_hdr);
                if (v1_local_audit) {
                    LocalAuditRecord rec;
                    rec.endpoint = path;
                    rec.model = gr.model;
                    rec.status = 200;
                    rec.stream = false;
                    rec.req_body = body;
                    rec.resp_content = out_txt;
                    rec.prompt_tokens = st.prompt_n;
                    rec.completion_tokens = st.pred_n;
                    rec.cached_tokens = st.cached_n;
                    rec.duration_ms = st.prompt_ms + st.pred_ms;
                    rec.tg_tps = st.pred_ms > 0 ? (st.pred_n * 1000.0 / st.pred_ms) : 0.0;
                    v1_local_audit(headers_lower, rec);
                }
                return want_ka;
            }
            return false;
        }
        // ====================================================================
        // POST /v1/responses (OpenAI Responses API: input/instructions/tools/text.format/SSE)
        // ====================================================================
        if (method == "POST" && (path == "/v1/responses" || path == "/responses")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ || !root.has("input")) {
                send_json(fd, 400, "{\"error\":{\"message\":\"Missing 'input' field\"}}", want_ka, req_id_hdr);
                return want_ka;
            }
            GenRequest gr;
            gr.model = root.has("model") ? root.at("model").str : model_name;
            if (root.has("max_output_tokens"))  gr.max_tokens = int(root.at("max_output_tokens").num);
            else if (root.has("max_tokens"))    gr.max_tokens = int(root.at("max_tokens").num);
            if (root.has("temperature"))        gr.temperature = float(root.at("temperature").num);
            if (root.has("top_p"))              gr.top_p = float(root.at("top_p").num);
            if (root.has("top_k"))              gr.top_k = int(root.at("top_k").num);
            if (root.has("min_p"))              gr.min_p = std::clamp(float(root.at("min_p").num), 0.0f, 1.0f);
            if (root.has("presence_penalty"))   gr.presence_penalty = std::clamp(float(root.at("presence_penalty").num), -2.0f, 2.0f);
            if (root.has("frequency_penalty"))  gr.frequency_penalty = std::clamp(float(root.at("frequency_penalty").num), -2.0f, 2.0f);
            if (root.has("repetition_penalty")) gr.repetition_penalty = std::clamp(float(root.at("repetition_penalty").num), 0.05f, 10.0f);
            if (root.has("seed"))               gr.seed = uint64_t(root.at("seed").num);
            if (root.has("stream"))             gr.stream = root.at("stream").b;
            if (root.has("cache_prompt") && root.at("cache_prompt").type == JsonVal::J_BOOL) gr.cache_prompt = root.at("cache_prompt").b;
            if (root.has("cache_persist") && root.at("cache_persist").type == JsonVal::J_BOOL) gr.cache_persist = root.at("cache_persist").b;
            parse_lora_fields(root, gr);
            parse_priority_and_timeout(root, gr);

            // Stateful Responses API: previous_response_id, store (default true), background (async job)
            bool want_store = !(root.has("store") && root.at("store").type == JsonVal::J_BOOL && !root.at("store").b);
            bool want_bg    = (root.has("background") && root.at("background").type == JsonVal::J_BOOL && root.at("background").b);
            if (root.has("previous_response_id") && root.at("previous_response_id").type == JsonVal::J_STR &&
                !root.at("previous_response_id").str.empty()) {
                std::string prev_id = root.at("previous_response_id").str;
                bool found_prev = false;
                {
                    std::lock_guard<std::mutex> lk(resp_store_mu_);
                    auto it = resp_store_.find(prev_id);
                    if (it != resp_store_.end()) {
                        gr.messages = it->second.conversation;
                        found_prev = true;
                    }
                }
                if (!found_prev) {
                    send_json(fd, 404, "{\"error\":{\"type\":\"not_found\",\"message\":\"previous_response_id '" + json_escape(prev_id) + "' not found\"}}", want_ka, req_id_hdr);
                    return want_ka;
                }
            }

            std::string eff = normalize_qwen4_reasoning_effort(default_reasoning_effort);
            if (eff.empty()) eff = "low";
            if (root.has("reasoning") && root.at("reasoning").type == JsonVal::J_OBJ &&
                root.at("reasoning").has("effort") && root.at("reasoning").at("effort").type == JsonVal::J_STR) {
                std::string re = normalize_qwen4_reasoning_effort(root.at("reasoning").at("effort").str);
                if (!re.empty()) eff = re;
            }
            gr.reasoning_effort = eff;
            gr.enable_thinking  = (eff != "off");

            if (root.has("instructions") && root.at("instructions").type == JsonVal::J_STR && !root.at("instructions").str.empty()) {
                ChatMessage sm; sm.role = "system"; sm.content = root.at("instructions").str;
                gr.messages.push_back(std::move(sm));
            }
            const auto& inp = root.at("input");
            if (inp.type == JsonVal::J_STR) {
                ChatMessage um; um.role = "user"; um.content = inp.str;
                gr.messages.push_back(std::move(um));
            } else if (inp.type == JsonVal::J_ARR) {
                for (const auto& item : inp.arr) {
                    if (item.type != JsonVal::J_OBJ) continue;
                    std::string itype = item.has("type") ? item.at("type").str : "";
                    if (itype == "function_call_output") {
                        ChatMessage tm;
                        tm.role = "tool";
                        tm.tool_call_id = item.has("call_id") ? item.at("call_id").str : "";
                        tm.content = item.has("output") ? item.at("output").str : "";
                        gr.messages.push_back(std::move(tm));
                    } else if (itype == "function_call") {
                        ChatMessage am; am.role = "assistant";
                        ToolCall tc;
                        tc.id = item.has("call_id") ? item.at("call_id").str : (item.has("id") ? item.at("id").str : "");
                        tc.name = item.has("name") ? item.at("name").str : "";
                        tc.arguments = item.has("arguments") ? item.at("arguments").str : "{}";
                        if (!tc.name.empty()) am.tool_calls.push_back(std::move(tc));
                        gr.messages.push_back(std::move(am));
                    } else {
                        // Standard message item ({role, content})
                        ChatMessage cm;
                        cm.role = item.has("role") ? item.at("role").str : "user";
                        if (item.has("content")) {
                            const auto& c = item.at("content");
                            if (c.type == JsonVal::J_STR) {
                                cm.content = c.str;
                            } else if (c.type == JsonVal::J_ARR) {
                                for (const auto& part : c.arr) {
                                    if (part.type != JsonVal::J_OBJ) continue;
                                    std::string pt = part.has("type") ? part.at("type").str : "";
                                    if ((pt == "input_text" || pt == "output_text" || pt == "text") && part.has("text")) {
                                        cm.content += part.at("text").str;
                                    } else if (pt == "input_image" && part.has("image_url") && part.at("image_url").type == JsonVal::J_STR) {
                                        cm.content += "<|vision_pad|>";
                                        cm.image_urls.push_back(part.at("image_url").str);
                                    }
                                }
                            }
                        }
                        gr.messages.push_back(std::move(cm));
                    }
                }
            }

            // Normalize Responses API tools (accepts both flat {type:"function", name, parameters} and nested {type:"function", function:{...}})
            if (root.has("tools") && root.at("tools").type == JsonVal::J_ARR) {
                for (const auto& t : root.at("tools").arr) {
                    if (t.type != JsonVal::J_OBJ) continue;
                    if (t.has("function")) {
                        gr.tools.push_back(t);
                    } else if (t.has("name")) {
                        JsonVal wrap; wrap.type = JsonVal::J_OBJ;
                        JsonVal tp; tp.type = JsonVal::J_STR; tp.str = "function";
                        wrap.obj["type"] = tp;
                        JsonVal fn; fn.type = JsonVal::J_OBJ;
                        fn.obj["name"] = t.at("name");
                        if (t.has("description")) fn.obj["description"] = t.at("description");
                        if (t.has("parameters"))  fn.obj["parameters"]  = t.at("parameters");
                        wrap.obj["function"] = std::move(fn);
                        gr.tools.push_back(std::move(wrap));
                    }
                }
            }
            if (root.has("tool_choice")) {
                const auto& tc = root.at("tool_choice");
                if (tc.type == JsonVal::J_STR) gr.tool_choice = tc.str;
                else if (tc.type == JsonVal::J_OBJ && tc.has("name")) {
                    gr.tool_choice = "function";
                    gr.tool_choice_name = tc.at("name").str;
                }
            }
            // Responses API structured output: text.format = {type: "text"|"json_object"|"json_schema", name, schema, strict}
            if (root.has("text") && root.at("text").type == JsonVal::J_OBJ &&
                root.at("text").has("format") && root.at("text").at("format").type == JsonVal::J_OBJ) {
                const auto& fmt = root.at("text").at("format");
                std::string ft = fmt.has("type") ? fmt.at("type").str : "";
                if (ft == "json_object") {
                    gr.response_format_type = "json_object";
                } else if (ft == "json_schema" && fmt.has("schema") && fmt.at("schema").type == JsonVal::J_OBJ) {
                    gr.response_format_type = "json_schema";
                    gr.response_format_schema = fmt.at("schema");
                } else if (ft == "regex" && fmt.has("pattern") && fmt.at("pattern").type == JsonVal::J_STR) {
                    gr.response_format_type = "regex";
                    gr.response_format_regex = fmt.at("pattern").str;
                } else if (ft != "" && ft != "text") {
                    send_json(fd, 400, "{\"error\":{\"message\":\"text.format.type must be text, json_object, json_schema, or regex\"}}", want_ka, req_id_hdr);
                    return want_ka;
                }
            }

            parse_priority_and_timeout(root, gr);
            auto cancelled_flag = std::make_shared<std::atomic<bool>>(false);
            auto timed_out_flag = std::make_shared<std::atomic<bool>>(false);
            gr.is_cancelled = make_cancel_checker(fd, gr.timeout_ms, cancelled_flag, timed_out_flag);
            bool active_tools = !gr.tools.empty() && gr.tool_choice != "none";
            long created = long(std::time(nullptr));
            std::string resp_id = "resp-" + std::to_string(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());
            std::string msg_id = "msg-" + resp_id.substr(5);

            auto build_response_json = [&](const GenStats& st, const std::vector<ToolCall>& calls, const std::string& status_str) {
                std::ostringstream o;
                o << "{\"id\":\"" << resp_id << "\",\"object\":\"response\",\"created_at\":" << created
                  << ",\"status\":\"" << status_str << "\",\"model\":\"" << json_escape(gr.model) << "\",\"output\":[";
                bool first_item = true;
                if (!st.reasoning.empty()) {
                    o << "{\"id\":\"rs-" << resp_id.substr(5) << "\",\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\""
                      << json_escape(st.reasoning) << "\"}]}";
                    first_item = false;
                }
                if (!st.content.empty() || calls.empty()) {
                    if (!first_item) o << ",";
                    o << "{\"id\":\"" << msg_id << "\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\","
                      << "\"content\":[{\"type\":\"output_text\",\"text\":\"" << json_escape(st.content) << "\",\"annotations\":[]}]}";
                    first_item = false;
                }
                for (const auto& tc : calls) {
                    if (!first_item) o << ",";
                    o << "{\"id\":\"fc-" << json_escape(tc.id) << "\",\"type\":\"function_call\",\"status\":\"completed\","
                      << "\"call_id\":\"" << json_escape(tc.id) << "\",\"name\":\"" << json_escape(tc.name)
                      << "\",\"arguments\":\"" << json_escape(tc.arguments) << "\"}";
                    first_item = false;
                }
                o << "],\"output_text\":\"" << json_escape(st.content)
                  << "\",\"usage\":{\"input_tokens\":" << st.prompt_n
                  << ",\"output_tokens\":" << st.pred_n
                  << ",\"total_tokens\":" << (st.prompt_n + st.pred_n)
                  << ",\"input_tokens_details\":{\"cached_tokens\":" << st.cached_n << "}}}";
                return o.str();
            };

            if (want_bg && !gr.stream) {
                // Async background response: store immediately as in_progress and execute in detached worker thread
                GenStats init_st{};
                std::string init_json = build_response_json(init_st, {}, "in_progress");
                StoredResponse sr;
                sr.id = resp_id;
                sr.model = gr.model;
                sr.status = "in_progress";
                sr.response_json = init_json;
                sr.conversation = gr.messages;
                sr.cancel_flag = cancelled_flag;
                sr.created_at = created;
                put_stored_response(sr);

                GenRequest bg_req = gr;
                bg_req.priority = std::min(bg_req.priority, 0); // background jobs default to low priority
                bg_req.is_cancelled = [cancelled_flag]() -> bool {
                    return cancelled_flag->load(std::memory_order_relaxed);
                };
                std::thread([this, bg_req = std::move(bg_req), resp_id, msg_id, created, active_tools, cancelled_flag]() mutable {
                    GenStats st = handler(bg_req, nullptr);
                    std::vector<ToolCall> calls;
                    if (active_tools) {
                        std::string cleaned;
                        calls = parse_qwen_tool_calls(st.content, bg_req.tools, cleaned);
                        if (!calls.empty()) st.content = std::move(cleaned);
                    }
                    std::string final_status = (st.cancelled || cancelled_flag->load(std::memory_order_relaxed))
                        ? "cancelled" : (st.finish_reason == "length" ? "incomplete" : "completed");
                    std::ostringstream o;
                    o << "{\"id\":\"" << resp_id << "\",\"object\":\"response\",\"created_at\":" << created
                      << ",\"status\":\"" << final_status << "\",\"model\":\"" << json_escape(bg_req.model) << "\",\"output\":[";
                    bool first_item = true;
                    if (!st.reasoning.empty()) {
                        o << "{\"id\":\"rs-" << resp_id.substr(5) << "\",\"type\":\"reasoning\",\"summary\":[{\"type\":\"summary_text\",\"text\":\""
                          << json_escape(st.reasoning) << "\"}]}";
                        first_item = false;
                    }
                    if (!st.content.empty() || calls.empty()) {
                        if (!first_item) o << ",";
                        o << "{\"id\":\"" << msg_id << "\",\"type\":\"message\",\"status\":\"completed\",\"role\":\"assistant\","
                          << "\"content\":[{\"type\":\"output_text\",\"text\":\"" << json_escape(st.content) << "\",\"annotations\":[]}]}";
                        first_item = false;
                    }
                    for (const auto& tc : calls) {
                        if (!first_item) o << ",";
                        o << "{\"id\":\"fc-" << json_escape(tc.id) << "\",\"type\":\"function_call\",\"status\":\"completed\","
                          << "\"call_id\":\"" << json_escape(tc.id) << "\",\"name\":\"" << json_escape(tc.name)
                          << "\",\"arguments\":\"" << json_escape(tc.arguments) << "\"}";
                        first_item = false;
                    }
                    o << "],\"output_text\":\"" << json_escape(st.content)
                      << "\",\"usage\":{\"input_tokens\":" << st.prompt_n
                      << ",\"output_tokens\":" << st.pred_n
                      << ",\"total_tokens\":" << (st.prompt_n + st.pred_n)
                      << ",\"input_tokens_details\":{\"cached_tokens\":" << st.cached_n << "}}}";
                    std::lock_guard<std::mutex> lk(resp_store_mu_);
                    auto it = resp_store_.find(resp_id);
                    if (it != resp_store_.end()) {
                        it->second.status = final_status;
                        it->second.response_json = o.str();
                        if (final_status == "completed" || final_status == "incomplete") {
                            ChatMessage am; am.role = "assistant"; am.content = st.content; am.reasoning = st.reasoning; am.tool_calls = calls;
                            it->second.conversation.push_back(std::move(am));
                        }
                    }
                }).detach();

                send_json(fd, 200, init_json, want_ka, req_id_hdr);
                return want_ka;
            }

            if (gr.stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n" +
                    req_id_hdr +
                    "Connection: close\r\n\r\n";
                if (!send_str(fd, hdr)) { return false; }
                {
                    GenStats empty_st{};
                    std::string ev = "event: response.created\ndata: {\"type\":\"response.created\",\"response\":"
                                   + build_response_json(empty_st, {}, "in_progress") + "}\n\n";
                    if (!send_str(fd, ev)) { return false; }
                }
                std::string utf8_pend;
                auto send_r_delta = [&](const std::string& dc) {
                    if (dc.empty() || cancelled_flag->load(std::memory_order_relaxed)) return;
                    std::string ev = "event: response.output_text.delta\ndata: {\"type\":\"response.output_text.delta\",\"item_id\":\""
                                   + msg_id + "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" + json_escape(dc) + "\"}\n\n";
                    if (!send_str(fd, ev)) cancelled_flag->store(true, std::memory_order_relaxed);
                };
                GenStats st = handler(gr, [&](const std::string& dc, const std::string&) {
                    if (dc.empty() || active_tools) return;
                    utf8_pend += dc;
                    send_r_delta(utf8_extract_complete(utf8_pend));
                });
                if (!st.cancelled && !cancelled_flag->load(std::memory_order_relaxed)) {
                    std::vector<ToolCall> calls;
                    if (active_tools) {
                        std::string cleaned;
                        calls = parse_qwen_tool_calls(st.content, gr.tools, cleaned);
                        if (!calls.empty()) st.content = std::move(cleaned);
                        if (!st.content.empty()) send_r_delta(st.content);
                    } else if (!utf8_pend.empty()) {
                        send_r_delta(utf8_pend);
                    }
                    std::string done_json = build_response_json(st, calls, st.finish_reason == "length" ? "incomplete" : "completed");
                    if (want_store) {
                        StoredResponse sr;
                        sr.id = resp_id; sr.model = gr.model; sr.status = (st.finish_reason == "length" ? "incomplete" : "completed");
                        sr.response_json = done_json; sr.conversation = gr.messages; sr.created_at = created;
                        ChatMessage am; am.role = "assistant"; am.content = st.content; am.reasoning = st.reasoning; am.tool_calls = calls;
                        sr.conversation.push_back(std::move(am));
                        put_stored_response(std::move(sr));
                    }
                    std::string fin = "event: response.completed\ndata: {\"type\":\"response.completed\",\"response\":"
                                    + done_json + "}\n\n";
                    send_str(fd, fin);
                }
                if (v1_local_audit) {
                    LocalAuditRecord rec;
                    rec.endpoint = path;
                    rec.model = gr.model;
                    rec.status = 200;
                    rec.stream = true;
                    rec.req_body = body;
                    rec.resp_content = st.content;
                    rec.resp_reasoning = st.reasoning;
                    rec.prompt_tokens = st.prompt_n;
                    rec.completion_tokens = st.pred_n;
                    rec.cached_tokens = st.cached_n;
                    rec.duration_ms = st.prompt_ms + st.pred_ms;
                    rec.tg_tps = st.pred_ms > 0 ? (st.pred_n * 1000.0 / st.pred_ms) : 0.0;
                    v1_local_audit(headers_lower, rec);
                }
            } else {
                GenStats st = handler(gr, nullptr);
                if (st.overloaded) {
                    send_json(fd, 503, "{\"error\":{\"type\":\"server_overloaded\",\"message\":\"Inference queue full; retry shortly\"}}",
                              want_ka, req_id_hdr + "Retry-After: 2\r\n");
                    return want_ka;
                }
                if (st.timed_out || timed_out_flag->load(std::memory_order_relaxed)) {
                    send_json(fd, 504, "{\"error\":{\"type\":\"timeout\",\"message\":\"Inference request exceeded timeout\"}}", want_ka, req_id_hdr);
                    return want_ka;
                }
                if (st.cancelled || cancelled_flag->load(std::memory_order_relaxed)) { return false; }
                std::vector<ToolCall> calls;
                if (active_tools) {
                    std::string cleaned;
                    calls = parse_qwen_tool_calls(st.content, gr.tools, cleaned);
                    if (!calls.empty()) st.content = std::move(cleaned);
                }
                std::string done_json = build_response_json(st, calls, st.finish_reason == "length" ? "incomplete" : "completed");
                if (want_store) {
                    StoredResponse sr;
                    sr.id = resp_id; sr.model = gr.model; sr.status = (st.finish_reason == "length" ? "incomplete" : "completed");
                    sr.response_json = done_json; sr.conversation = gr.messages; sr.created_at = created;
                    ChatMessage am; am.role = "assistant"; am.content = st.content; am.reasoning = st.reasoning; am.tool_calls = calls;
                    sr.conversation.push_back(std::move(am));
                    put_stored_response(std::move(sr));
                }
                send_json(fd, 200, done_json, want_ka, req_id_hdr);
                if (v1_local_audit) {
                    LocalAuditRecord rec;
                    rec.endpoint = path;
                    rec.model = gr.model;
                    rec.status = 200;
                    rec.stream = false;
                    rec.req_body = body;
                    rec.resp_content = st.content;
                    rec.resp_reasoning = st.reasoning;
                    rec.prompt_tokens = st.prompt_n;
                    rec.completion_tokens = st.pred_n;
                    rec.cached_tokens = st.cached_n;
                    rec.duration_ms = st.prompt_ms + st.pred_ms;
                    rec.tg_tps = st.pred_ms > 0 ? (st.pred_n * 1000.0 / st.pred_ms) : 0.0;
                    v1_local_audit(headers_lower, rec);
                }
                return want_ka;
            }
            return false;
        }
        // ====================================================================
        // POST /v1/messages/count_tokens (Anthropic token counting endpoint)
        // ====================================================================
        if (method == "POST" && (path == "/v1/messages/count_tokens" || path == "/messages/count_tokens")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            if (root.type != JsonVal::J_OBJ || !root.has("messages")) {
                send_json(fd, 400, anthropic_error_json("invalid_request_error", "Missing 'messages' field"), want_ka, req_id_hdr);
                return want_ka;
            }
            int64_t toks = estimate_anthropic_input_tokens(root, count_tokens_fn);
            send_json(fd, 200, "{\"input_tokens\":" + std::to_string(toks) + "}", want_ka, req_id_hdr);
            return want_ka;
        }
        // ====================================================================
        // POST /v1/messages (Anthropic Messages API: streaming + tools + thinking + vision)
        // ====================================================================
        if (method == "POST" && (path == "/v1/messages" || path == "/messages")) {
            JsonParser jp{body, 0};
            JsonVal root = jp.parse();
            GenRequest gr;
            std::string parse_err;
            if (!anthropic_parse_to_gen_request(root, model_name, default_reasoning_effort, gr, parse_err)) {
                send_json(fd, 400, anthropic_error_json("invalid_request_error", parse_err), want_ka, req_id_hdr);
                return want_ka;
            }
            parse_priority_and_timeout(root, gr);
            auto cancelled_flag = std::make_shared<std::atomic<bool>>(false);
            auto timed_out_flag = std::make_shared<std::atomic<bool>>(false);
            gr.is_cancelled = make_cancel_checker(fd, gr.timeout_ms, cancelled_flag, timed_out_flag);
            bool active_tools = !gr.tools.empty() && gr.tool_choice != "none";
            std::string msg_id = "msg_" + std::to_string(
                std::chrono::duration_cast<std::chrono::milliseconds>(
                    std::chrono::system_clock::now().time_since_epoch()).count());

            if (gr.stream) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n" +
                    req_id_hdr +
                    "Connection: close\r\n\r\n";
                if (!send_str(fd, hdr)) return false;

                AnthropicSseWriter sse(msg_id, gr.model, [&](const std::string& frame) -> bool {
                    if (cancelled_flag->load(std::memory_order_relaxed)) return false;
                    if (!send_str(fd, frame)) {
                        cancelled_flag->store(true, std::memory_order_relaxed);
                        return false;
                    }
                    return true;
                });
                sse.start_message();

                std::string utf8_c, utf8_r;
                StreamingToolCallParser tool_parser(gr.tools, "toolu_");
                if (active_tools) {
                    tool_parser.on_text = [&](const std::string& txt) { sse.emit_text(txt); };
                    tool_parser.on_tool_start = [&](size_t idx, const std::string& tid, const std::string& name) {
                        sse.start_tool_use(idx, tid, name);
                    };
                    tool_parser.on_tool_args_delta = [&](size_t idx, const std::string& delta) {
                        sse.emit_tool_json_delta(idx, delta);
                    };
                    tool_parser.on_tool_end = [&](size_t idx) { sse.end_tool_use(idx); };
                }

                GenStats st = handler(gr, [&](const std::string& dc, const std::string& dr) {
                    std::string out_c, out_r;
                    if (!dc.empty()) { utf8_c += dc; out_c = utf8_extract_complete(utf8_c); }
                    if (!dr.empty()) { utf8_r += dr; out_r = utf8_extract_complete(utf8_r); }
                    if (!out_r.empty()) sse.emit_thinking(out_r);
                    if (!out_c.empty()) {
                        if (active_tools) tool_parser.feed(out_c);
                        else sse.emit_text(out_c);
                    }
                });

                if (!st.cancelled && !cancelled_flag->load(std::memory_order_relaxed)) {
                    if (!utf8_r.empty()) { sse.emit_thinking(utf8_r); utf8_r.clear(); }
                    if (active_tools) {
                        if (!utf8_c.empty()) { tool_parser.feed(utf8_c); utf8_c.clear(); }
                        tool_parser.finish();
                        if (tool_parser.has_tool_calls()) {
                            st.finish_reason = "tool_calls";
                            st.content = trim_ws(tool_parser.emitted_text);
                        }
                    } else if (!utf8_c.empty()) {
                        sse.emit_text(utf8_c);
                        utf8_c.clear();
                    }
                    sse.finish(st.finish_reason, st.prompt_n, st.pred_n, st.cached_n);
                }
                if (v1_local_audit) {
                    int eval_n = std::max(0, st.prompt_n - st.cached_n);
                    LocalAuditRecord rec;
                    rec.endpoint = path;
                    rec.model = gr.model;
                    rec.status = 200;
                    rec.stream = true;
                    rec.req_body = body;
                    rec.resp_content = st.content;
                    if (rec.resp_content.empty() && active_tools && tool_parser.has_tool_calls()) {
                        rec.resp_content = serialize_tool_calls_json(tool_parser.completed_calls, false);
                    }
                    rec.resp_reasoning = st.reasoning;
                    rec.prompt_tokens = st.prompt_n;
                    rec.completion_tokens = st.pred_n;
                    rec.cached_tokens = st.cached_n;
                    rec.duration_ms = st.prompt_ms + st.pred_ms;
                    rec.pp_tps = st.prompt_ms > 0 ? (eval_n * 1000.0 / st.prompt_ms) : 0.0;
                    rec.tg_tps = st.pred_ms > 0 ? (st.pred_n * 1000.0 / st.pred_ms) : 0.0;
                    v1_local_audit(headers_lower, rec);
                }
                return false;
            } else {
                GenStats st = handler(gr, nullptr);
                if (st.overloaded) {
                    send_json(fd, 503, anthropic_error_json("overloaded_error", "Inference queue full; retry shortly"),
                              want_ka, req_id_hdr + "Retry-After: 2\r\n");
                    return want_ka;
                }
                if (st.timed_out || timed_out_flag->load(std::memory_order_relaxed)) {
                    send_json(fd, 504, anthropic_error_json("timeout_error", "Inference request exceeded timeout"), want_ka, req_id_hdr);
                    return want_ka;
                }
                if (st.cancelled || cancelled_flag->load(std::memory_order_relaxed)) return false;
                std::vector<ToolCall> calls;
                if (active_tools) {
                    std::string cleaned;
                    calls = parse_qwen_tool_calls(st.content, gr.tools, cleaned);
                    if (!calls.empty()) {
                        st.content = std::move(cleaned);
                        st.finish_reason = "tool_calls";
                    }
                }
                std::string resp = build_anthropic_message_json(
                    msg_id, gr.model, st.content, st.reasoning, calls,
                    st.finish_reason, st.prompt_n, st.pred_n, st.cached_n);
                send_json(fd, 200, resp, want_ka, req_id_hdr);
                if (v1_local_audit) {
                    int eval_n = std::max(0, st.prompt_n - st.cached_n);
                    LocalAuditRecord rec;
                    rec.endpoint = path;
                    rec.model = gr.model;
                    rec.status = 200;
                    rec.stream = false;
                    rec.req_body = body;
                    rec.resp_content = st.content;
                    if (rec.resp_content.empty() && !calls.empty()) {
                        rec.resp_content = serialize_tool_calls_json(calls, false);
                    }
                    rec.resp_reasoning = st.reasoning;
                    rec.prompt_tokens = st.prompt_n;
                    rec.completion_tokens = st.pred_n;
                    rec.cached_tokens = st.cached_n;
                    rec.duration_ms = st.prompt_ms + st.pred_ms;
                    rec.pp_tps = st.prompt_ms > 0 ? (eval_n * 1000.0 / st.prompt_ms) : 0.0;
                    rec.tg_tps = st.pred_ms > 0 ? (st.pred_n * 1000.0 / st.pred_ms) : 0.0;
                    v1_local_audit(headers_lower, rec);
                }
                return want_ka;
            }
        }
        if (ui_asset_handler && ui_asset_handler(fd, method, path, headers_lower)) {
            return false;
        }
        send_json(fd, 404, "{\"error\":{\"message\":\"Not found\"}}", want_ka, req_id_hdr);
        return want_ka;
    }

    void serve(const std::string& host, int port) {
        if (const char* mc = std::getenv("HELIOS_MAX_CONNECTIONS")) {
            int v = std::atoi(mc);
            if (v >= 4 && v <= 4096) max_connections = v;
        }
        if (const char* mb = std::getenv("HELIOS_MAX_BODY_MB")) {
            long long v = std::atoll(mb);
            if (v >= 1 && v <= 1024) max_body_bytes = size_t(v) * 1024ULL * 1024ULL;
        }
        int sfd = ::socket(AF_INET, SOCK_STREAM | SOCK_CLOEXEC, 0);
        int opt = 1;
        setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, host.c_str(), &addr.sin_addr);
        if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            perror("bind");
            std::abort();
        }
        ::listen(sfd, std::min(max_connections, 256));
        fprintf(stderr, "[helios] OpenAI/Anthropic server listening on http://%s:%d (model=%s, reasoning_effort=%s, max_conn=%d, max_body_mb=%zu)\n",
                host.c_str(), port, model_name.c_str(), default_reasoning_effort.c_str(),
                max_connections, size_t(max_body_bytes / (1024ULL * 1024ULL)));
        while (!stop_flag.load(std::memory_order_relaxed)) {
            pollfd pfd{sfd, POLLIN, 0};
            if (::poll(&pfd, 1, 200) <= 0) continue;
            int cfd = ::accept4(sfd, nullptr, nullptr, SOCK_CLOEXEC);
            if (cfd < 0) continue;
            int cur = active_connections.fetch_add(1, std::memory_order_relaxed) + 1;
            if (cur > max_connections) {
                active_connections.fetch_sub(1, std::memory_order_relaxed);
                send_json(cfd, 503,
                          "{\"error\":{\"type\":\"server_overloaded\",\"message\":\"Too many concurrent connections. Please retry shortly.\"}}",
                          false, "Retry-After: 2\r\n");
                ::close(cfd);
                continue;
            }
            std::thread([this, cfd]() { handle_client(cfd); }).detach();
        }
        ::close(sfd);
        // Graceful drain of in-flight connections (up to 5s)
        auto drain_deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (active_connections.load(std::memory_order_relaxed) > 0 &&
               std::chrono::steady_clock::now() < drain_deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(25));
        }
    }
};

} // namespace halo
