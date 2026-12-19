#pragma once
// ============================================================================
// Ollama API Compatibility Layer
// Supports: GET /api/version, GET /api/tags, POST /api/show,
//           POST /api/chat, POST /api/generate, POST /api/embed, POST /api/embeddings
// Works in both standalone Helios mode and Hub proxy mode (translating to/from
// OpenAI /v1/chat/completions & /v1/embeddings with NDJSON streaming).
// ============================================================================

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <ctime>
#include <functional>
#include <sstream>
#include <string>
#include <vector>

namespace halo {

inline std::string ollama_iso_timestamp() {
    std::time_t now = std::time(nullptr);
    std::tm tm_utc{};
    ::gmtime_r(&now, &tm_utc);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02dT%02d:%02d:%02dZ",
                  tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday,
                  tm_utc.tm_hour, tm_utc.tm_min, tm_utc.tm_sec);
    return std::string(buf);
}

// Convert Ollama /api/chat or /api/generate JSON into an OpenAI /v1/chat/completions JSON body.
inline bool ollama_request_to_openai_json(const JsonVal& root,
                                          bool is_generate,
                                          const std::string& model_override,
                                          std::string& openai_body_out,
                                          bool& stream_out,
                                          std::string& err_out) {
    if (root.type != JsonVal::J_OBJ) {
        err_out = "Request body must be a JSON object";
        return false;
    }
    // Ollama defaults to stream=true unless explicitly set to false
    stream_out = !(root.has("stream") && root.at("stream").type == JsonVal::J_BOOL && !root.at("stream").b);

    auto mk_str  = [](const std::string& s) { JsonVal v; v.type = JsonVal::J_STR;  v.str = s; return v; };
    auto mk_num  = [](double n)             { JsonVal v; v.type = JsonVal::J_NUM;  v.num = n; return v; };
    auto mk_bool = [](bool b)               { JsonVal v; v.type = JsonVal::J_BOOL; v.b = b;   return v; };

    JsonVal oai; oai.type = JsonVal::J_OBJ;
    std::string mdl = !model_override.empty()
                          ? model_override
                          : ((root.has("model") && root.at("model").type == JsonVal::J_STR) ? root.at("model").str : "");
    if (!mdl.empty()) oai.obj["model"] = mk_str(mdl);
    oai.obj["stream"] = mk_bool(stream_out);
    if (stream_out) {
        JsonVal so; so.type = JsonVal::J_OBJ;
        so.obj["include_usage"] = mk_bool(true);
        oai.obj["stream_options"] = std::move(so);
    }

    JsonVal msgs; msgs.type = JsonVal::J_ARR;
    if (is_generate) {
        if (root.has("system") && root.at("system").type == JsonVal::J_STR && !root.at("system").str.empty()) {
            JsonVal sm; sm.type = JsonVal::J_OBJ;
            sm.obj["role"] = mk_str("system");
            sm.obj["content"] = mk_str(root.at("system").str);
            msgs.arr.push_back(std::move(sm));
        }
        std::string prompt = (root.has("prompt") && root.at("prompt").type == JsonVal::J_STR) ? root.at("prompt").str : "";
        JsonVal um; um.type = JsonVal::J_OBJ;
        um.obj["role"] = mk_str("user");
        if (root.has("images") && root.at("images").type == JsonVal::J_ARR && !root.at("images").arr.empty()) {
            JsonVal parts; parts.type = JsonVal::J_ARR;
            for (const auto& img : root.at("images").arr) {
                if (img.type != JsonVal::J_STR || img.str.empty()) continue;
                JsonVal ip; ip.type = JsonVal::J_OBJ;
                ip.obj["type"] = mk_str("image_url");
                JsonVal iu; iu.type = JsonVal::J_OBJ;
                iu.obj["url"] = mk_str(img.str.rfind("data:", 0) == 0 ? img.str : ("data:image/png;base64," + img.str));
                ip.obj["image_url"] = std::move(iu);
                parts.arr.push_back(std::move(ip));
            }
            JsonVal tp; tp.type = JsonVal::J_OBJ;
            tp.obj["type"] = mk_str("text");
            tp.obj["text"] = mk_str(prompt);
            parts.arr.push_back(std::move(tp));
            um.obj["content"] = std::move(parts);
        } else {
            um.obj["content"] = mk_str(prompt);
        }
        msgs.arr.push_back(std::move(um));
    } else {
        if (!root.has("messages") || root.at("messages").type != JsonVal::J_ARR) {
            err_out = "Missing 'messages' array";
            return false;
        }
        for (const auto& m : root.at("messages").arr) {
            if (m.type != JsonVal::J_OBJ) continue;
            JsonVal om = m;
            // Convert Ollama message.images[] to OpenAI content parts if present
            if (m.has("images") && m.at("images").type == JsonVal::J_ARR && !m.at("images").arr.empty()) {
                std::string txt = (m.has("content") && m.at("content").type == JsonVal::J_STR) ? m.at("content").str : "";
                JsonVal parts; parts.type = JsonVal::J_ARR;
                for (const auto& img : m.at("images").arr) {
                    if (img.type != JsonVal::J_STR || img.str.empty()) continue;
                    JsonVal ip; ip.type = JsonVal::J_OBJ;
                    ip.obj["type"] = mk_str("image_url");
                    JsonVal iu; iu.type = JsonVal::J_OBJ;
                    iu.obj["url"] = mk_str(img.str.rfind("data:", 0) == 0 ? img.str : ("data:image/png;base64," + img.str));
                    ip.obj["image_url"] = std::move(iu);
                    parts.arr.push_back(std::move(ip));
                }
                JsonVal tp; tp.type = JsonVal::J_OBJ;
                tp.obj["type"] = mk_str("text");
                tp.obj["text"] = mk_str(txt);
                parts.arr.push_back(std::move(tp));
                om.obj["content"] = std::move(parts);
                om.obj.erase("images");
            }
            msgs.arr.push_back(std::move(om));
        }
    }
    oai.obj["messages"] = std::move(msgs);

    // Ollama options -> OpenAI sampling params
    if (root.has("options") && root.at("options").type == JsonVal::J_OBJ) {
        const auto& opt = root.at("options");
        if (opt.has("temperature") && opt.at("temperature").type == JsonVal::J_NUM) oai.obj["temperature"] = opt.at("temperature");
        if (opt.has("top_p")       && opt.at("top_p").type == JsonVal::J_NUM)       oai.obj["top_p"] = opt.at("top_p");
        if (opt.has("top_k")       && opt.at("top_k").type == JsonVal::J_NUM)       oai.obj["top_k"] = opt.at("top_k");
        if (opt.has("min_p")       && opt.at("min_p").type == JsonVal::J_NUM)       oai.obj["min_p"] = opt.at("min_p");
        if (opt.has("num_predict") && opt.at("num_predict").type == JsonVal::J_NUM && opt.at("num_predict").num > 0) {
            oai.obj["max_tokens"] = mk_num(opt.at("num_predict").num);
        }
        if (opt.has("seed")        && opt.at("seed").type == JsonVal::J_NUM)        oai.obj["seed"] = opt.at("seed");
        if (opt.has("stop"))                                                         oai.obj["stop"] = opt.at("stop");
        if (opt.has("repeat_penalty") && opt.at("repeat_penalty").type == JsonVal::J_NUM) {
            oai.obj["repetition_penalty"] = opt.at("repeat_penalty");
        }
    }
    if (root.has("tools") && root.at("tools").type == JsonVal::J_ARR && !root.at("tools").arr.empty()) {
        oai.obj["tools"] = root.at("tools");
    }
    if (root.has("think") && root.at("think").type == JsonVal::J_BOOL) {
        JsonVal ctk; ctk.type = JsonVal::J_OBJ;
        ctk.obj["enable_thinking"] = mk_bool(root.at("think").b);
        oai.obj["chat_template_kwargs"] = std::move(ctk);
    }
    if (root.has("format")) {
        const auto& f = root.at("format");
        if (f.type == JsonVal::J_STR && f.str == "json") {
            JsonVal rf; rf.type = JsonVal::J_OBJ;
            rf.obj["type"] = mk_str("json_object");
            oai.obj["response_format"] = std::move(rf);
        } else if (f.type == JsonVal::J_OBJ) {
            JsonVal rf; rf.type = JsonVal::J_OBJ;
            rf.obj["type"] = mk_str("json_schema");
            JsonVal js; js.type = JsonVal::J_OBJ;
            js.obj["name"] = mk_str("ollama_schema");
            js.obj["schema"] = f;
            rf.obj["json_schema"] = std::move(js);
            oai.obj["response_format"] = std::move(rf);
        }
    }

    openai_body_out = json_stringify(oai);
    return true;
}

inline std::string build_ollama_chunk_json(const std::string& model,
                                           bool is_generate,
                                           const std::string& content,
                                           const std::string& thinking,
                                           bool done,
                                           const std::string& done_reason = "",
                                           int64_t prompt_eval_count = 0,
                                           int64_t eval_count = 0,
                                           int64_t total_duration_ns = 0) {
    std::ostringstream o;
    o << "{\"model\":\"" << json_escape(model) << "\",\"created_at\":\"" << ollama_iso_timestamp() << "\"";
    if (is_generate) {
        o << ",\"response\":\"" << json_escape(content) << "\"";
        if (!thinking.empty()) o << ",\"thinking\":\"" << json_escape(thinking) << "\"";
    } else {
        o << ",\"message\":{\"role\":\"assistant\",\"content\":\"" << json_escape(content) << "\"";
        if (!thinking.empty()) o << ",\"thinking\":\"" << json_escape(thinking) << "\"";
        o << "}";
    }
    o << ",\"done\":" << (done ? "true" : "false");
    if (done) {
        o << ",\"done_reason\":\"" << json_escape(done_reason.empty() ? "stop" : done_reason) << "\""
          << ",\"total_duration\":" << total_duration_ns
          << ",\"prompt_eval_count\":" << prompt_eval_count
          << ",\"eval_count\":" << eval_count;
    }
    o << "}";
    return o.str();
}

// Stream translator: consumes raw OpenAI HTTP/1.1 SSE from upstream and emits Ollama NDJSON frames.
class OpenAIToOllamaNdjsonTranslator {
public:
    int http_status = 200;
    bool headers_parsed = false;
    bool is_chunked = false;
    bool is_sse = false;
    bool broken = false;
    std::string raw_error_body;
    std::string resp_content;
    std::string resp_reasoning;
    int64_t prompt_tokens = 0;
    int64_t completion_tokens = 0;
    std::string finish_reason = "stop";

    OpenAIToOllamaNdjsonTranslator(std::string model,
                                   bool is_generate,
                                   std::function<bool(const std::string&)> send_client_fn,
                                   std::string req_id_hdr = "")
        : model_(std::move(model)),
          is_generate_(is_generate),
          send_client_(std::move(send_client_fn)),
          req_id_hdr_(std::move(req_id_hdr)),
          t0_(std::chrono::steady_clock::now()) {}

    void feed(const char* data, size_t len) {
        if (!headers_parsed) {
            hdr_buf_.append(data, len);
            size_t sep = hdr_buf_.find("\r\n\r\n");
            if (sep == std::string::npos) return;
            parse_headers(hdr_buf_.substr(0, sep));
            headers_parsed = true;
            std::string rest = hdr_buf_.substr(sep + 4);
            hdr_buf_.clear();
            if (http_status == 200 && is_sse) {
                std::string hdr =
                    "HTTP/1.1 200 OK\r\n"
                    "Content-Type: application/x-ndjson\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n" +
                    req_id_hdr_ +
                    "Connection: close\r\n\r\n";
                if (!send_client_(hdr)) broken = true;
            }
            if (!rest.empty()) feed_body(rest.data(), rest.size());
        } else {
            feed_body(data, len);
        }
    }

    void finish() {
        if (http_status == 200 && is_sse && !broken) {
            if (!line_buf_.empty()) {
                process_line(line_buf_);
                line_buf_.clear();
            }
            int64_t dur_ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
                std::chrono::steady_clock::now() - t0_).count();
            std::string fin = build_ollama_chunk_json(
                model_, is_generate_, "", "", true, finish_reason,
                prompt_tokens, completion_tokens, dur_ns) + "\n";
            if (!send_client_(fin)) broken = true;
        }
    }

private:
    std::string model_;
    bool is_generate_ = false;
    std::function<bool(const std::string&)> send_client_;
    std::string req_id_hdr_;
    std::chrono::steady_clock::time_point t0_;
    std::string hdr_buf_;
    std::string chunk_buf_;
    std::string line_buf_;

    void parse_headers(const std::string& raw) {
        size_t nl = raw.find("\r\n");
        std::string sl = (nl == std::string::npos) ? raw : raw.substr(0, nl);
        size_t sp1 = sl.find(' ');
        if (sp1 != std::string::npos) {
            try { http_status = std::stoi(sl.substr(sp1 + 1)); } catch (...) { http_status = 200; }
        }
        std::string low = raw;
        for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (low.find("text/event-stream") != std::string::npos) is_sse = true;
        if (low.find("transfer-encoding:") != std::string::npos && low.find("chunked") != std::string::npos) is_chunked = true;
    }

    void feed_body(const char* data, size_t len) {
        if (!is_chunked) { feed_decoded(data, len); return; }
        chunk_buf_.append(data, len);
        while (true) {
            size_t crlf = chunk_buf_.find("\r\n");
            if (crlf == std::string::npos) break;
            std::string hex_s = chunk_buf_.substr(0, crlf);
            size_t semi = hex_s.find(';');
            if (semi != std::string::npos) hex_s.resize(semi);
            size_t csz = 0;
            try { csz = std::stoull(hex_s, nullptr, 16); } catch (...) { chunk_buf_.clear(); break; }
            if (csz == 0) { chunk_buf_.clear(); break; }
            if (chunk_buf_.size() < crlf + 2 + csz + 2) break;
            feed_decoded(chunk_buf_.data() + crlf + 2, csz);
            chunk_buf_.erase(0, crlf + 2 + csz + 2);
        }
    }

    void feed_decoded(const char* data, size_t len) {
        if (http_status != 200 || !is_sse) {
            if (raw_error_body.size() < 262144) raw_error_body.append(data, len);
            return;
        }
        line_buf_.append(data, len);
        size_t pos = 0;
        while (true) {
            size_t nl = line_buf_.find('\n', pos);
            if (nl == std::string::npos) break;
            std::string ln = line_buf_.substr(pos, nl - pos);
            if (!ln.empty() && ln.back() == '\r') ln.pop_back();
            process_line(ln);
            pos = nl + 1;
        }
        if (pos > 0) line_buf_.erase(0, pos);
    }

    void process_line(const std::string& line) {
        if (broken || line.rfind("data:", 0) != 0) return;
        std::string payload = line.substr(5);
        while (!payload.empty() && payload.front() == ' ') payload.erase(payload.begin());
        if (payload.empty() || payload == "[DONE]") return;
        JsonParser jp{payload, 0};
        JsonVal ev = jp.parse();
        if (ev.type != JsonVal::J_OBJ) return;
        if (ev.has("usage") && ev.at("usage").type == JsonVal::J_OBJ) {
            const auto& u = ev.at("usage");
            if (u.has("prompt_tokens"))     prompt_tokens = int64_t(u.at("prompt_tokens").num);
            if (u.has("completion_tokens")) completion_tokens = int64_t(u.at("completion_tokens").num);
        }
        if (!ev.has("choices") || ev.at("choices").type != JsonVal::J_ARR || ev.at("choices").arr.empty()) return;
        const auto& ch = ev.at("choices").arr[0];
        if (ch.has("finish_reason") && ch.at("finish_reason").type == JsonVal::J_STR && !ch.at("finish_reason").str.empty()) {
            finish_reason = ch.at("finish_reason").str;
        }
        if (!ch.has("delta") || ch.at("delta").type != JsonVal::J_OBJ) return;
        const auto& d = ch.at("delta");
        std::string dc, dr;
        if (d.has("content") && d.at("content").type == JsonVal::J_STR) dc = d.at("content").str;
        if (d.has("reasoning_content") && d.at("reasoning_content").type == JsonVal::J_STR) dr = d.at("reasoning_content").str;
        if (!dc.empty()) resp_content += dc;
        if (!dr.empty()) resp_reasoning += dr;
        if (!dc.empty() || !dr.empty()) {
            std::string frame = build_ollama_chunk_json(model_, is_generate_, dc, dr, false) + "\n";
            if (!send_client_(frame)) broken = true;
        }
    }
};

} // namespace halo
