#pragma once
// ============================================================================
// Anthropic Messages API (/v1/messages & /v1/messages/count_tokens)
// Bidirectional translation between Anthropic Messages API and Helios/OpenAI
// for both standalone native execution and Hub upstream proxying.
// ============================================================================
// Note: included by server.hpp after JsonVal, GenRequest, ToolCall, and StreamingToolCallParser.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace halo {

inline std::string anthropic_error_json(const std::string& error_type, const std::string& message) {
    // Map Helios/OpenAI error types to Anthropic's standard error types
    std::string atype = error_type;
    if (atype == "invalid_api_key" || atype == "authentication_required" || atype == "token_expired") {
        atype = "authentication_error";
    } else if (atype == "user_disabled" || atype == "model_not_allowed") {
        atype = "permission_error";
    } else if (atype == "rate_limit_exceeded") {
        atype = "rate_limit_error";
    } else if (atype == "model_not_found") {
        atype = "not_found_error";
    } else if (atype == "server_overloaded" || atype == "model_load_failed") {
        atype = "overloaded_error";
    } else if (atype.empty()) {
        atype = "api_error";
    }
    return "{\"type\":\"error\",\"error\":{\"type\":\"" + json_escape(atype) +
           "\",\"message\":\"" + json_escape(message) + "\"}}";
}

inline std::string anthropic_map_stop_reason(const std::string& openai_finish_reason, bool has_tools) {
    if (has_tools || openai_finish_reason == "tool_calls") return "tool_use";
    if (openai_finish_reason == "length") return "max_tokens";
    if (openai_finish_reason == "stop_sequence") return "stop_sequence";
    return "end_turn";
}

inline std::string anthropic_flatten_text_blocks(const JsonVal& v) {
    if (v.type == JsonVal::J_STR) return v.str;
    if (v.type == JsonVal::J_ARR) {
        std::string out;
        for (const auto& blk : v.arr) {
            if (blk.type != JsonVal::J_OBJ) continue;
            if (blk.has("text") && blk.at("text").type == JsonVal::J_STR) {
                if (!out.empty()) out += "\n";
                out += blk.at("text").str;
            }
        }
        return out;
    }
    return "";
}

inline std::string anthropic_image_block_to_url(const JsonVal& blk) {
    if (!blk.has("source") || blk.at("source").type != JsonVal::J_OBJ) return "";
    const auto& src = blk.at("source");
    std::string st = (src.has("type") && src.at("type").type == JsonVal::J_STR) ? src.at("type").str : "";
    if (st == "base64" && src.has("data") && src.at("data").type == JsonVal::J_STR) {
        std::string mt = (src.has("media_type") && src.at("media_type").type == JsonVal::J_STR && !src.at("media_type").str.empty())
                             ? src.at("media_type").str : "image/png";
        return "data:" + mt + ";base64," + src.at("data").str;
    }
    if (st == "url" && src.has("url") && src.at("url").type == JsonVal::J_STR) {
        return src.at("url").str;
    }
    return "";
}

inline std::string anthropic_reasoning_effort_from_root(const JsonVal& root, const std::string& default_effort) {
    std::string eff = normalize_qwen4_reasoning_effort(default_effort);
    if (eff.empty()) eff = "low";
    if (root.has("thinking") && root.at("thinking").type == JsonVal::J_OBJ) {
        const auto& th = root.at("thinking");
        std::string tt = (th.has("type") && th.at("type").type == JsonVal::J_STR) ? th.at("type").str : "";
        if (tt == "disabled") {
            eff = "off";
        } else if (tt == "enabled" || tt == "adaptive") {
            int budget = (th.has("budget_tokens") && th.at("budget_tokens").type == JsonVal::J_NUM)
                             ? int(th.at("budget_tokens").num) : 4096;
            if (budget > 16384) eff = "xhigh";
            else if (budget > 4096) eff = "high";
            else eff = "low";
        }
    }
    return eff;
}

// Parse an Anthropic /v1/messages JSON payload into a native Helios GenRequest.
inline bool anthropic_parse_to_gen_request(const JsonVal& root,
                                           const std::string& default_model,
                                           const std::string& default_reasoning_effort,
                                           GenRequest& gr,
                                           std::string& err_out) {
    if (root.type != JsonVal::J_OBJ || !root.has("messages") || root.at("messages").type != JsonVal::J_ARR) {
        err_out = "Missing or invalid 'messages' array.";
        return false;
    }
    gr.model = (root.has("model") && root.at("model").type == JsonVal::J_STR && !root.at("model").str.empty())
                   ? root.at("model").str : default_model;
    gr.max_tokens = (root.has("max_tokens") && root.at("max_tokens").type == JsonVal::J_NUM)
                        ? std::max(1, int(root.at("max_tokens").num)) : 4096;
    if (root.has("temperature") && root.at("temperature").type == JsonVal::J_NUM) gr.temperature = float(root.at("temperature").num);
    if (root.has("top_p") && root.at("top_p").type == JsonVal::J_NUM)             gr.top_p = float(root.at("top_p").num);
    if (root.has("top_k") && root.at("top_k").type == JsonVal::J_NUM)             gr.top_k = int(root.at("top_k").num);
    if (root.has("stream") && root.at("stream").type == JsonVal::J_BOOL)          gr.stream = root.at("stream").b;
    if (root.has("stop_sequences") && root.at("stop_sequences").type == JsonVal::J_ARR) {
        for (const auto& s : root.at("stop_sequences").arr) {
            if (s.type == JsonVal::J_STR && !s.str.empty()) gr.stop.push_back(s.str);
        }
    }
    gr.reasoning_effort = anthropic_reasoning_effort_from_root(root, default_reasoning_effort);
    gr.enable_thinking = (gr.reasoning_effort != "off");

    // System prompt (string or array of text blocks)
    if (root.has("system")) {
        std::string sys = anthropic_flatten_text_blocks(root.at("system"));
        if (!sys.empty()) {
            ChatMessage sm;
            sm.role = "system";
            sm.content = std::move(sys);
            gr.messages.push_back(std::move(sm));
        }
    }

    // Messages
    for (const auto& m : root.at("messages").arr) {
        if (m.type != JsonVal::J_OBJ) continue;
        std::string role = (m.has("role") && m.at("role").type == JsonVal::J_STR) ? m.at("role").str : "user";
        if (!m.has("content")) continue;
        const auto& c = m.at("content");
        if (c.type == JsonVal::J_STR) {
            ChatMessage cm;
            cm.role = role;
            cm.content = c.str;
            gr.messages.push_back(std::move(cm));
            continue;
        }
        if (c.type != JsonVal::J_ARR) continue;

        if (role == "assistant") {
            ChatMessage am;
            am.role = "assistant";
            for (const auto& blk : c.arr) {
                if (blk.type != JsonVal::J_OBJ) continue;
                std::string bt = (blk.has("type") && blk.at("type").type == JsonVal::J_STR) ? blk.at("type").str : "";
                if (bt == "text" && blk.has("text") && blk.at("text").type == JsonVal::J_STR) {
                    am.content += blk.at("text").str;
                } else if (bt == "thinking" && blk.has("thinking") && blk.at("thinking").type == JsonVal::J_STR) {
                    am.reasoning += blk.at("thinking").str;
                } else if (bt == "tool_use" && blk.has("name") && blk.at("name").type == JsonVal::J_STR) {
                    ToolCall tc;
                    tc.id = (blk.has("id") && blk.at("id").type == JsonVal::J_STR) ? blk.at("id").str : next_tool_call_id(am.tool_calls.size());
                    tc.name = blk.at("name").str;
                    tc.arguments = blk.has("input") ? json_stringify(blk.at("input")) : "{}";
                    am.tool_calls.push_back(std::move(tc));
                }
            }
            gr.messages.push_back(std::move(am));
        } else {
            // User turn may contain tool_result blocks (emitted as role="tool") plus text/image blocks
            ChatMessage um;
            um.role = role;
            bool has_user_content = false;
            for (const auto& blk : c.arr) {
                if (blk.type != JsonVal::J_OBJ) continue;
                std::string bt = (blk.has("type") && blk.at("type").type == JsonVal::J_STR) ? blk.at("type").str : "";
                if (bt == "tool_result") {
                    ChatMessage tm;
                    tm.role = "tool";
                    tm.tool_call_id = (blk.has("tool_use_id") && blk.at("tool_use_id").type == JsonVal::J_STR)
                                          ? blk.at("tool_use_id").str : "";
                    if (blk.has("content")) {
                        const auto& rc = blk.at("content");
                        if (rc.type == JsonVal::J_STR) {
                            tm.content = rc.str;
                        } else if (rc.type == JsonVal::J_ARR) {
                            for (const auto& rb : rc.arr) {
                                if (rb.type != JsonVal::J_OBJ) continue;
                                std::string rbt = (rb.has("type") && rb.at("type").type == JsonVal::J_STR) ? rb.at("type").str : "";
                                if (rbt == "text" && rb.has("text") && rb.at("text").type == JsonVal::J_STR) {
                                    if (!tm.content.empty()) tm.content += "\n";
                                    tm.content += rb.at("text").str;
                                } else if (rbt == "image") {
                                    std::string url = anthropic_image_block_to_url(rb);
                                    if (!url.empty()) {
                                        tm.image_urls.push_back(std::move(url));
                                        tm.content += "<|vision_pad|>";
                                    }
                                }
                            }
                        }
                    }
                    gr.messages.push_back(std::move(tm));
                } else if (bt == "text" && blk.has("text") && blk.at("text").type == JsonVal::J_STR) {
                    if (!um.content.empty()) um.content += "\n";
                    um.content += blk.at("text").str;
                    has_user_content = true;
                } else if (bt == "image") {
                    std::string url = anthropic_image_block_to_url(blk);
                    if (!url.empty()) {
                        um.image_urls.push_back(std::move(url));
                        um.content += "<|vision_pad|>";
                        has_user_content = true;
                    }
                }
            }
            if (has_user_content) gr.messages.push_back(std::move(um));
        }
    }

    // Tools: {name, description, input_schema} -> OpenAI {type:"function", function:{name, description, parameters}}
    if (root.has("tools") && root.at("tools").type == JsonVal::J_ARR) {
        for (const auto& t : root.at("tools").arr) {
            if (t.type != JsonVal::J_OBJ || !t.has("name") || t.at("name").type != JsonVal::J_STR) continue;
            JsonVal wrap; wrap.type = JsonVal::J_OBJ;
            JsonVal tp; tp.type = JsonVal::J_STR; tp.str = "function";
            wrap.obj["type"] = std::move(tp);
            JsonVal fn; fn.type = JsonVal::J_OBJ;
            fn.obj["name"] = t.at("name");
            if (t.has("description")) fn.obj["description"] = t.at("description");
            if (t.has("input_schema")) fn.obj["parameters"] = t.at("input_schema");
            else if (t.has("parameters")) fn.obj["parameters"] = t.at("parameters");
            wrap.obj["function"] = std::move(fn);
            gr.tools.push_back(std::move(wrap));
        }
    }

    // tool_choice: {type: "auto"|"any"|"none"|"tool", name?}
    if (root.has("tool_choice") && root.at("tool_choice").type == JsonVal::J_OBJ) {
        const auto& tc = root.at("tool_choice");
        std::string tt = (tc.has("type") && tc.at("type").type == JsonVal::J_STR) ? tc.at("type").str : "auto";
        if (tt == "any") gr.tool_choice = "required";
        else if (tt == "none") gr.tool_choice = "none";
        else if (tt == "tool" && tc.has("name") && tc.at("name").type == JsonVal::J_STR) {
            gr.tool_choice = "function";
            gr.tool_choice_name = tc.at("name").str;
        } else {
            gr.tool_choice = "auto";
        }
    }
    return true;
}

// Convert an Anthropic /v1/messages JSON request into an OpenAI /v1/chat/completions JSON body (for Hub upstream proxying).
inline bool anthropic_request_to_openai_json(const JsonVal& root,
                                             const std::string& model_override,
                                             std::string& openai_body_out,
                                             bool& stream_out,
                                             std::string& err_out) {
    if (root.type != JsonVal::J_OBJ || !root.has("messages") || root.at("messages").type != JsonVal::J_ARR) {
        err_out = "Missing or invalid 'messages' array.";
        return false;
    }
    stream_out = (root.has("stream") && root.at("stream").type == JsonVal::J_BOOL && root.at("stream").b);

    JsonVal oai; oai.type = JsonVal::J_OBJ;
    auto mk_str = [](const std::string& s) { JsonVal v; v.type = JsonVal::J_STR; v.str = s; return v; };
    auto mk_num = [](double n) { JsonVal v; v.type = JsonVal::J_NUM; v.num = n; return v; };
    auto mk_bool = [](bool b) { JsonVal v; v.type = JsonVal::J_BOOL; v.b = b; return v; };

    std::string mdl = !model_override.empty()
                          ? model_override
                          : ((root.has("model") && root.at("model").type == JsonVal::J_STR) ? root.at("model").str : "");
    if (!mdl.empty()) oai.obj["model"] = mk_str(mdl);
    oai.obj["max_tokens"] = mk_num((root.has("max_tokens") && root.at("max_tokens").type == JsonVal::J_NUM)
                                       ? std::max(1.0, root.at("max_tokens").num) : 4096.0);
    oai.obj["stream"] = mk_bool(stream_out);
    if (stream_out) {
        JsonVal so; so.type = JsonVal::J_OBJ;
        so.obj["include_usage"] = mk_bool(true);
        oai.obj["stream_options"] = std::move(so);
    }
    if (root.has("temperature") && root.at("temperature").type == JsonVal::J_NUM) oai.obj["temperature"] = root.at("temperature");
    if (root.has("top_p") && root.at("top_p").type == JsonVal::J_NUM)             oai.obj["top_p"] = root.at("top_p");
    if (root.has("top_k") && root.at("top_k").type == JsonVal::J_NUM)             oai.obj["top_k"] = root.at("top_k");
    if (root.has("stop_sequences") && root.at("stop_sequences").type == JsonVal::J_ARR && !root.at("stop_sequences").arr.empty()) {
        oai.obj["stop"] = root.at("stop_sequences");
    }
    if (root.has("thinking") && root.at("thinking").type == JsonVal::J_OBJ) {
        std::string eff = anthropic_reasoning_effort_from_root(root, "low");
        oai.obj["reasoning_effort"] = mk_str(eff);
        JsonVal ctk; ctk.type = JsonVal::J_OBJ;
        ctk.obj["enable_thinking"] = mk_bool(eff != "off");
        oai.obj["chat_template_kwargs"] = std::move(ctk);
    }

    JsonVal msgs; msgs.type = JsonVal::J_ARR;
    if (root.has("system")) {
        std::string sys = anthropic_flatten_text_blocks(root.at("system"));
        if (!sys.empty()) {
            JsonVal sm; sm.type = JsonVal::J_OBJ;
            sm.obj["role"] = mk_str("system");
            sm.obj["content"] = mk_str(sys);
            msgs.arr.push_back(std::move(sm));
        }
    }

    for (const auto& m : root.at("messages").arr) {
        if (m.type != JsonVal::J_OBJ || !m.has("content")) continue;
        std::string role = (m.has("role") && m.at("role").type == JsonVal::J_STR) ? m.at("role").str : "user";
        const auto& c = m.at("content");
        if (c.type == JsonVal::J_STR) {
            JsonVal om; om.type = JsonVal::J_OBJ;
            om.obj["role"] = mk_str(role);
            om.obj["content"] = mk_str(c.str);
            msgs.arr.push_back(std::move(om));
            continue;
        }
        if (c.type != JsonVal::J_ARR) continue;

        if (role == "assistant") {
            JsonVal om; om.type = JsonVal::J_OBJ;
            om.obj["role"] = mk_str("assistant");
            std::string txt, rsn;
            JsonVal tcs; tcs.type = JsonVal::J_ARR;
            for (const auto& blk : c.arr) {
                if (blk.type != JsonVal::J_OBJ) continue;
                std::string bt = (blk.has("type") && blk.at("type").type == JsonVal::J_STR) ? blk.at("type").str : "";
                if (bt == "text" && blk.has("text") && blk.at("text").type == JsonVal::J_STR) {
                    txt += blk.at("text").str;
                } else if (bt == "thinking" && blk.has("thinking") && blk.at("thinking").type == JsonVal::J_STR) {
                    rsn += blk.at("thinking").str;
                } else if (bt == "tool_use" && blk.has("name") && blk.at("name").type == JsonVal::J_STR) {
                    JsonVal tc; tc.type = JsonVal::J_OBJ;
                    std::string id = (blk.has("id") && blk.at("id").type == JsonVal::J_STR)
                                         ? blk.at("id").str : next_tool_call_id(tcs.arr.size());
                    tc.obj["id"] = mk_str(id);
                    tc.obj["type"] = mk_str("function");
                    JsonVal fn; fn.type = JsonVal::J_OBJ;
                    fn.obj["name"] = mk_str(blk.at("name").str);
                    fn.obj["arguments"] = mk_str(blk.has("input") ? json_stringify(blk.at("input")) : "{}");
                    tc.obj["function"] = std::move(fn);
                    tcs.arr.push_back(std::move(tc));
                }
            }
            om.obj["content"] = mk_str(txt);
            if (!rsn.empty()) om.obj["reasoning_content"] = mk_str(rsn);
            if (!tcs.arr.empty()) om.obj["tool_calls"] = std::move(tcs);
            msgs.arr.push_back(std::move(om));
        } else {
            JsonVal parts; parts.type = JsonVal::J_ARR;
            bool has_img = false;
            std::string plain_txt;
            for (const auto& blk : c.arr) {
                if (blk.type != JsonVal::J_OBJ) continue;
                std::string bt = (blk.has("type") && blk.at("type").type == JsonVal::J_STR) ? blk.at("type").str : "";
                if (bt == "tool_result") {
                    JsonVal tm; tm.type = JsonVal::J_OBJ;
                    tm.obj["role"] = mk_str("tool");
                    tm.obj["tool_call_id"] = mk_str((blk.has("tool_use_id") && blk.at("tool_use_id").type == JsonVal::J_STR)
                                                        ? blk.at("tool_use_id").str : "");
                    std::string rc = blk.has("content") ? anthropic_flatten_text_blocks(blk.at("content")) : "";
                    tm.obj["content"] = mk_str(rc);
                    msgs.arr.push_back(std::move(tm));
                } else if (bt == "text" && blk.has("text") && blk.at("text").type == JsonVal::J_STR) {
                    if (!plain_txt.empty()) plain_txt += "\n";
                    plain_txt += blk.at("text").str;
                    JsonVal tp; tp.type = JsonVal::J_OBJ;
                    tp.obj["type"] = mk_str("text");
                    tp.obj["text"] = mk_str(blk.at("text").str);
                    parts.arr.push_back(std::move(tp));
                } else if (bt == "image") {
                    std::string url = anthropic_image_block_to_url(blk);
                    if (!url.empty()) {
                        has_img = true;
                        JsonVal ip; ip.type = JsonVal::J_OBJ;
                        ip.obj["type"] = mk_str("image_url");
                        JsonVal iu; iu.type = JsonVal::J_OBJ;
                        iu.obj["url"] = mk_str(url);
                        ip.obj["image_url"] = std::move(iu);
                        parts.arr.push_back(std::move(ip));
                    }
                }
            }
            if (!parts.arr.empty()) {
                JsonVal um; um.type = JsonVal::J_OBJ;
                um.obj["role"] = mk_str(role);
                if (has_img) um.obj["content"] = std::move(parts);
                else um.obj["content"] = mk_str(plain_txt);
                msgs.arr.push_back(std::move(um));
            }
        }
    }
    oai.obj["messages"] = std::move(msgs);

    if (root.has("tools") && root.at("tools").type == JsonVal::J_ARR && !root.at("tools").arr.empty()) {
        JsonVal otools; otools.type = JsonVal::J_ARR;
        for (const auto& t : root.at("tools").arr) {
            if (t.type != JsonVal::J_OBJ || !t.has("name") || t.at("name").type != JsonVal::J_STR) continue;
            JsonVal wrap; wrap.type = JsonVal::J_OBJ;
            wrap.obj["type"] = mk_str("function");
            JsonVal fn; fn.type = JsonVal::J_OBJ;
            fn.obj["name"] = t.at("name");
            if (t.has("description")) fn.obj["description"] = t.at("description");
            if (t.has("input_schema")) fn.obj["parameters"] = t.at("input_schema");
            else if (t.has("parameters")) fn.obj["parameters"] = t.at("parameters");
            wrap.obj["function"] = std::move(fn);
            otools.arr.push_back(std::move(wrap));
        }
        if (!otools.arr.empty()) oai.obj["tools"] = std::move(otools);
    }

    if (root.has("tool_choice") && root.at("tool_choice").type == JsonVal::J_OBJ) {
        const auto& tc = root.at("tool_choice");
        std::string tt = (tc.has("type") && tc.at("type").type == JsonVal::J_STR) ? tc.at("type").str : "auto";
        if (tt == "any") oai.obj["tool_choice"] = mk_str("required");
        else if (tt == "none") oai.obj["tool_choice"] = mk_str("none");
        else if (tt == "tool" && tc.has("name") && tc.at("name").type == JsonVal::J_STR) {
            JsonVal otc; otc.type = JsonVal::J_OBJ;
            otc.obj["type"] = mk_str("function");
            JsonVal fn; fn.type = JsonVal::J_OBJ;
            fn.obj["name"] = mk_str(tc.at("name").str);
            otc.obj["function"] = std::move(fn);
            oai.obj["tool_choice"] = std::move(otc);
        } else {
            oai.obj["tool_choice"] = mk_str("auto");
        }
    }

    openai_body_out = json_stringify(oai);
    return true;
}

// Build a non-streaming Anthropic Messages JSON response from Helios generation stats + tool calls.
inline std::string build_anthropic_message_json(const std::string& msg_id,
                                                const std::string& model,
                                                const std::string& content_text,
                                                const std::string& reasoning_text,
                                                const std::vector<ToolCall>& calls,
                                                const std::string& finish_reason,
                                                int64_t input_tokens,
                                                int64_t output_tokens,
                                                int64_t cached_tokens) {
    std::ostringstream o;
    o << "{\"id\":\"" << json_escape(msg_id) << "\""
      << ",\"type\":\"message\",\"role\":\"assistant\""
      << ",\"model\":\"" << json_escape(model) << "\""
      << ",\"content\":[";
    bool first = true;
    if (!reasoning_text.empty()) {
        o << "{\"type\":\"thinking\",\"thinking\":\"" << json_escape(reasoning_text) << "\"}";
        first = false;
    }
    if (!content_text.empty() || (calls.empty() && reasoning_text.empty())) {
        if (!first) o << ",";
        o << "{\"type\":\"text\",\"text\":\"" << json_escape(content_text) << "\"}";
        first = false;
    }
    for (const auto& tc : calls) {
        if (!first) o << ",";
        first = false;
        std::string tid = tc.id;
        if (tid.rfind("call_", 0) == 0) tid = "toolu_" + tid.substr(5);
        else if (tid.empty()) tid = "toolu_" + next_tool_call_id(0).substr(5);
        // Parse tc.arguments as JSON object so `input` is an actual object (Anthropic spec requirement)
        std::string input_json = "{}";
        std::string tr = trim_ws(tc.arguments);
        if (!tr.empty() && tr[0] == '{') {
            JsonParser jp{tr, 0};
            JsonVal iv = jp.parse();
            if (iv.type == JsonVal::J_OBJ) input_json = json_stringify(iv);
        }
        o << "{\"type\":\"tool_use\",\"id\":\"" << json_escape(tid) << "\""
          << ",\"name\":\"" << json_escape(tc.name) << "\""
          << ",\"input\":" << input_json << "}";
    }
    std::string sr = anthropic_map_stop_reason(finish_reason, !calls.empty());
    o << "],\"stop_reason\":\"" << sr << "\",\"stop_sequence\":null"
      << ",\"usage\":{\"input_tokens\":" << input_tokens
      << ",\"output_tokens\":" << output_tokens
      << ",\"cache_read_input_tokens\":" << cached_tokens
      << ",\"cache_creation_input_tokens\":0}}";
    return o.str();
}

// Translate a non-streaming OpenAI /v1/chat/completions JSON body to Anthropic /v1/messages JSON.
inline bool openai_response_to_anthropic_json(const std::string& openai_body,
                                              const std::string& req_model,
                                              std::string& anthropic_body_out,
                                              int64_t& prompt_toks_out,
                                              int64_t& comp_toks_out,
                                              int64_t& cached_toks_out,
                                              std::string& content_out,
                                              std::string& reasoning_out) {
    JsonParser jp{openai_body, 0};
    JsonVal root = jp.parse();
    if (root.type != JsonVal::J_OBJ) return false;
    if (root.has("error") && root.at("error").type == JsonVal::J_OBJ) {
        std::string et = root.at("error").has("type") ? root.at("error").at("type").str : "api_error";
        std::string em = root.at("error").has("message") ? root.at("error").at("message").str : "Upstream error";
        anthropic_body_out = anthropic_error_json(et, em);
        return false;
    }

    std::string msg_id = "msg_" + std::to_string(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    std::string finish_reason = "stop";
    std::vector<ToolCall> calls;
    content_out.clear();
    reasoning_out.clear();

    if (root.has("choices") && root.at("choices").type == JsonVal::J_ARR && !root.at("choices").arr.empty()) {
        const auto& ch = root.at("choices").arr[0];
        if (ch.has("finish_reason") && ch.at("finish_reason").type == JsonVal::J_STR) {
            finish_reason = ch.at("finish_reason").str;
        }
        if (ch.has("message") && ch.at("message").type == JsonVal::J_OBJ) {
            const auto& m = ch.at("message");
            if (m.has("content") && m.at("content").type == JsonVal::J_STR) content_out = m.at("content").str;
            if (m.has("reasoning_content") && m.at("reasoning_content").type == JsonVal::J_STR) reasoning_out = m.at("reasoning_content").str;
            else if (m.has("reasoning") && m.at("reasoning").type == JsonVal::J_STR) reasoning_out = m.at("reasoning").str;
            if (m.has("tool_calls") && m.at("tool_calls").type == JsonVal::J_ARR) {
                for (const auto& tcv : m.at("tool_calls").arr) {
                    if (tcv.type != JsonVal::J_OBJ) continue;
                    ToolCall tc;
                    if (tcv.has("id") && tcv.at("id").type == JsonVal::J_STR) tc.id = tcv.at("id").str;
                    const auto& fn = tcv.has("function") ? tcv.at("function") : tcv;
                    if (fn.has("name") && fn.at("name").type == JsonVal::J_STR) tc.name = fn.at("name").str;
                    if (fn.has("arguments")) {
                        if (fn.at("arguments").type == JsonVal::J_STR) tc.arguments = fn.at("arguments").str;
                        else if (fn.at("arguments").type == JsonVal::J_OBJ) tc.arguments = json_stringify(fn.at("arguments"));
                    }
                    if (!tc.name.empty()) calls.push_back(std::move(tc));
                }
            }
        }
    }

    prompt_toks_out = 0; comp_toks_out = 0; cached_toks_out = 0;
    if (root.has("usage") && root.at("usage").type == JsonVal::J_OBJ) {
        const auto& u = root.at("usage");
        if (u.has("prompt_tokens"))     prompt_toks_out = int64_t(u.at("prompt_tokens").num);
        if (u.has("completion_tokens")) comp_toks_out   = int64_t(u.at("completion_tokens").num);
        if (u.has("prompt_tokens_details") && u.at("prompt_tokens_details").has("cached_tokens")) {
            cached_toks_out = int64_t(u.at("prompt_tokens_details").at("cached_tokens").num);
        }
    }

    anthropic_body_out = build_anthropic_message_json(
        msg_id, req_model, content_out, reasoning_out, calls, finish_reason,
        prompt_toks_out, comp_toks_out, cached_toks_out);
    return true;
}

// Reusable Anthropic SSE emitter (drives both native generation and OpenAI-to-Anthropic Hub stream translation).
class AnthropicSseWriter {
public:
    std::string msg_id;
    std::string model;
    std::function<bool(const std::string&)> emit_fn;
    bool broken = false;

    AnthropicSseWriter(std::string id, std::string mdl, std::function<bool(const std::string&)> fn)
        : msg_id(std::move(id)), model(std::move(mdl)), emit_fn(std::move(fn)) {}

    void start_message(int64_t input_tokens = 0, int64_t cached_tokens = 0) {
        if (started_ || broken) return;
        started_ = true;
        std::ostringstream o;
        o << "event: message_start\ndata: {\"type\":\"message_start\",\"message\":{"
          << "\"id\":\"" << json_escape(msg_id) << "\",\"type\":\"message\",\"role\":\"assistant\","
          << "\"content\":[],\"model\":\"" << json_escape(model) << "\",\"stop_reason\":null,\"stop_sequence\":null,"
          << "\"usage\":{\"input_tokens\":" << input_tokens << ",\"output_tokens\":0,"
          << "\"cache_read_input_tokens\":" << cached_tokens << ",\"cache_creation_input_tokens\":0}}}\n\n";
        send(o.str());
    }

    void emit_thinking(const std::string& delta) {
        if (delta.empty() || broken) return;
        if (!started_) start_message();
        if (open_kind_ != BlockKind::THINKING) {
            close_block();
            open_kind_ = BlockKind::THINKING;
            open_index_ = next_index_++;
            std::ostringstream s;
            s << "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
              << open_index_ << ",\"content_block\":{\"type\":\"thinking\",\"thinking\":\"\"}}\n\n";
            send(s.str());
        }
        std::ostringstream d;
        d << "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
          << open_index_ << ",\"delta\":{\"type\":\"thinking_delta\",\"thinking\":\""
          << json_escape(delta) << "\"}}\n\n";
        send(d.str());
    }

    void emit_text(const std::string& delta) {
        if (delta.empty() || broken) return;
        if (!started_) start_message();
        if (open_kind_ != BlockKind::TEXT) {
            close_block();
            open_kind_ = BlockKind::TEXT;
            open_index_ = next_index_++;
            std::ostringstream s;
            s << "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
              << open_index_ << ",\"content_block\":{\"type\":\"text\",\"text\":\"\"}}\n\n";
            send(s.str());
        }
        std::ostringstream d;
        d << "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
          << open_index_ << ",\"delta\":{\"type\":\"text_delta\",\"text\":\""
          << json_escape(delta) << "\"}}\n\n";
        send(d.str());
    }

    void start_tool_use(size_t tool_idx, const std::string& raw_id, const std::string& name) {
        if (broken) return;
        if (!started_) start_message();
        close_block();
        std::string tid = raw_id;
        if (tid.rfind("call_", 0) == 0) tid = "toolu_" + tid.substr(5);
        else if (tid.empty()) tid = "toolu_" + std::to_string(tool_idx);
        open_kind_ = BlockKind::TOOL_USE;
        open_index_ = next_index_++;
        open_tool_idx_ = tool_idx;
        has_tools_ = true;
        std::ostringstream s;
        s << "event: content_block_start\ndata: {\"type\":\"content_block_start\",\"index\":"
          << open_index_ << ",\"content_block\":{\"type\":\"tool_use\",\"id\":\""
          << json_escape(tid) << "\",\"name\":\"" << json_escape(name) << "\",\"input\":{}}}\n\n";
        send(s.str());
    }

    void emit_tool_json_delta(size_t tool_idx, const std::string& partial_json) {
        if (partial_json.empty() || broken) return;
        if (open_kind_ != BlockKind::TOOL_USE || open_tool_idx_ != tool_idx) return;
        std::ostringstream d;
        d << "event: content_block_delta\ndata: {\"type\":\"content_block_delta\",\"index\":"
          << open_index_ << ",\"delta\":{\"type\":\"input_json_delta\",\"partial_json\":\""
          << json_escape(partial_json) << "\"}}\n\n";
        send(d.str());
    }

    void end_tool_use(size_t tool_idx) {
        if (open_kind_ == BlockKind::TOOL_USE && open_tool_idx_ == tool_idx) {
            close_block();
        }
    }

    void finish(const std::string& openai_finish_reason,
                int64_t input_tokens,
                int64_t output_tokens,
                int64_t cached_tokens) {
        if (finished_ || broken) return;
        finished_ = true;
        if (!started_) start_message(input_tokens, cached_tokens);
        close_block();
        std::string sr = anthropic_map_stop_reason(openai_finish_reason, has_tools_);
        std::ostringstream md;
        md << "event: message_delta\ndata: {\"type\":\"message_delta\",\"delta\":{\"stop_reason\":\""
           << sr << "\",\"stop_sequence\":null},\"usage\":{\"input_tokens\":" << input_tokens
           << ",\"output_tokens\":" << output_tokens
           << ",\"cache_read_input_tokens\":" << cached_tokens << "}}\n\n"
           << "event: message_stop\ndata: {\"type\":\"message_stop\"}\n\n";
        send(md.str());
    }

    bool has_tool_calls() const { return has_tools_; }

private:
    enum class BlockKind { NONE, THINKING, TEXT, TOOL_USE };
    bool started_ = false;
    bool finished_ = false;
    bool has_tools_ = false;
    BlockKind open_kind_ = BlockKind::NONE;
    size_t open_index_ = 0;
    size_t open_tool_idx_ = 0;
    size_t next_index_ = 0;

    void send(const std::string& s) {
        if (broken || !emit_fn) return;
        if (!emit_fn(s)) broken = true;
    }

    void close_block() {
        if (open_kind_ == BlockKind::NONE) return;
        std::ostringstream e;
        e << "event: content_block_stop\ndata: {\"type\":\"content_block_stop\",\"index\":"
          << open_index_ << "}\n\n";
        send(e.str());
        open_kind_ = BlockKind::NONE;
    }
};

// Stream translator: consumes raw OpenAI HTTP/1.1 SSE response from an upstream worker
// and emits Anthropic Messages SSE frames in real time.
class OpenAIToAnthropicSseTranslator {
public:
    AnthropicSseWriter writer;
    int http_status = 200;
    bool headers_parsed = false;
    bool is_chunked = false;
    bool is_sse = false;
    std::string raw_error_body;
    std::string resp_content;
    std::string resp_reasoning;
    int64_t prompt_tokens = 0;
    int64_t completion_tokens = 0;
    int64_t cached_tokens = 0;
    std::string finish_reason = "stop";

    OpenAIToAnthropicSseTranslator(const std::string& msg_id,
                                   const std::string& model,
                                   std::function<bool(const std::string&)> send_client_fn,
                                   std::string req_id_hdr = "")
        : writer(msg_id, model, send_client_fn),
          send_client_(std::move(send_client_fn)),
          req_id_hdr_(std::move(req_id_hdr)) {}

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
                    "Content-Type: text/event-stream\r\n"
                    "Cache-Control: no-cache\r\n"
                    "Access-Control-Allow-Origin: *\r\n" +
                    req_id_hdr_ +
                    "Connection: close\r\n\r\n";
                if (!send_client_(hdr)) writer.broken = true;
                writer.start_message();
            }
            if (!rest.empty()) feed_body(rest.data(), rest.size());
        } else {
            feed_body(data, len);
        }
    }

    void finish() {
        if (http_status == 200 && is_sse) {
            if (!line_buf_.empty()) {
                process_line(line_buf_);
                line_buf_.clear();
            }
            writer.finish(finish_reason, prompt_tokens, completion_tokens, cached_tokens);
        }
    }

private:
    std::function<bool(const std::string&)> send_client_;
    std::string req_id_hdr_;
    std::string hdr_buf_;
    std::string chunk_buf_;
    std::string line_buf_;
    std::map<size_t, bool> opened_tools_;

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
        if (!is_chunked) {
            feed_decoded(data, len);
            return;
        }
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
        if (line.rfind("data:", 0) != 0) return;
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
            if (u.has("prompt_tokens_details") && u.at("prompt_tokens_details").has("cached_tokens")) {
                cached_tokens = int64_t(u.at("prompt_tokens_details").at("cached_tokens").num);
            }
        }
        if (!ev.has("choices") || ev.at("choices").type != JsonVal::J_ARR || ev.at("choices").arr.empty()) return;
        const auto& ch = ev.at("choices").arr[0];
        if (ch.has("finish_reason") && ch.at("finish_reason").type == JsonVal::J_STR && !ch.at("finish_reason").str.empty()) {
            finish_reason = ch.at("finish_reason").str;
        }
        if (!ch.has("delta") || ch.at("delta").type != JsonVal::J_OBJ) return;
        const auto& d = ch.at("delta");
        if (d.has("reasoning_content") && d.at("reasoning_content").type == JsonVal::J_STR && !d.at("reasoning_content").str.empty()) {
            resp_reasoning += d.at("reasoning_content").str;
            writer.emit_thinking(d.at("reasoning_content").str);
        } else if (d.has("reasoning") && d.at("reasoning").type == JsonVal::J_STR && !d.at("reasoning").str.empty()) {
            resp_reasoning += d.at("reasoning").str;
            writer.emit_thinking(d.at("reasoning").str);
        }
        if (d.has("content") && d.at("content").type == JsonVal::J_STR && !d.at("content").str.empty()) {
            resp_content += d.at("content").str;
            writer.emit_text(d.at("content").str);
        }
        if (d.has("tool_calls") && d.at("tool_calls").type == JsonVal::J_ARR) {
            for (const auto& tcd : d.at("tool_calls").arr) {
                if (tcd.type != JsonVal::J_OBJ) continue;
                size_t idx = (tcd.has("index") && tcd.at("index").type == JsonVal::J_NUM) ? size_t(tcd.at("index").num) : 0;
                std::string tid = (tcd.has("id") && tcd.at("id").type == JsonVal::J_STR) ? tcd.at("id").str : "";
                std::string fname, fargs;
                if (tcd.has("function") && tcd.at("function").type == JsonVal::J_OBJ) {
                    const auto& fn = tcd.at("function");
                    if (fn.has("name") && fn.at("name").type == JsonVal::J_STR) fname = fn.at("name").str;
                    if (fn.has("arguments") && fn.at("arguments").type == JsonVal::J_STR) fargs = fn.at("arguments").str;
                }
                if (!opened_tools_[idx] && !fname.empty()) {
                    opened_tools_[idx] = true;
                    writer.start_tool_use(idx, tid, fname);
                }
                if (!fargs.empty()) {
                    resp_content += fargs;
                    writer.emit_tool_json_delta(idx, fargs);
                }
            }
        }
    }
};

// Estimate Anthropic input tokens cleanly when exact tokenizer isn't available in Hub proxy process.
inline int64_t estimate_anthropic_input_tokens(const JsonVal& root,
                                               const std::function<int(const std::string&)>& exact_counter = nullptr) {
    GenRequest gr;
    std::string err;
    if (anthropic_parse_to_gen_request(root, "model", "off", gr, err)) {
        std::string formatted = format_qwen4_prompt(gr.messages, gr.enable_thinking, gr.tools,
                                                    gr.tool_choice, gr.tool_choice_name, gr.reasoning_effort, false);
        int64_t img_tokens = 0;
        for (const auto& m : gr.messages) img_tokens += int64_t(m.image_urls.size()) * 256;
        if (exact_counter) {
            return int64_t(exact_counter(formatted)) + img_tokens;
        }
        // Calibrated heuristic (~3.7 UTF-8 bytes/token for English/code + message framing)
        int64_t est = std::max<int64_t>(1, int64_t((formatted.size() * 10 + 36) / 37));
        return est + img_tokens;
    }
    return 1;
}

} // namespace halo
