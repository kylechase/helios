#pragma once
// Helios RFC 6455 WebSocket + OpenAI Realtime Voice API (/v1/realtime)
// Pure C++20: zero external dependencies (built-in SHA-1, Base64, WAV/PCM16 framing).
// Bridges NPU ASR + Chat LLM (local or Hub upstream) + NPU TTS over bidirectional WebSocket.

#include "server.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <functional>
#include <map>
#include <mutex>
#include <sstream>
#include <string>
#include <vector>

#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

namespace halo {

// ---------------------------------------------------------------------------
// Minimal FIPS 180-4 SHA-1 (used solely for RFC 6455 Sec-WebSocket-Accept)
// ---------------------------------------------------------------------------
inline std::array<uint8_t, 20> ws_sha1(const uint8_t* data, size_t len) {
    uint32_t h0 = 0x67452301u;
    uint32_t h1 = 0xEFCDAB89u;
    uint32_t h2 = 0x98BADCFEu;
    uint32_t h3 = 0x10325476u;
    uint32_t h4 = 0xC3D2E1F0u;

    uint64_t bit_len = uint64_t(len) * 8ULL;
    size_t padded_len = ((len + 9 + 63) / 64) * 64;
    std::vector<uint8_t> buf(padded_len, 0);
    if (len > 0) std::memcpy(buf.data(), data, len);
    buf[len] = 0x80;
    for (int i = 0; i < 8; ++i) {
        buf[padded_len - 1 - i] = uint8_t((bit_len >> (i * 8)) & 0xFFu);
    }

    auto rol = [](uint32_t v, unsigned bits) -> uint32_t {
        return (v << bits) | (v >> (32u - bits));
    };

    uint32_t w[80];
    for (size_t off = 0; off < padded_len; off += 64) {
        for (int i = 0; i < 16; ++i) {
            w[i] = (uint32_t(buf[off + i * 4]) << 24) |
                   (uint32_t(buf[off + i * 4 + 1]) << 16) |
                   (uint32_t(buf[off + i * 4 + 2]) << 8) |
                   uint32_t(buf[off + i * 4 + 3]);
        }
        for (int i = 16; i < 80; ++i) {
            w[i] = rol(w[i - 3] ^ w[i - 8] ^ w[i - 14] ^ w[i - 16], 1);
        }
        uint32_t a = h0, b = h1, c = h2, d = h3, e = h4;
        for (int i = 0; i < 80; ++i) {
            uint32_t f = 0, k = 0;
            if (i < 20)      { f = (b & c) | ((~b) & d);           k = 0x5A827999u; }
            else if (i < 40) { f = b ^ c ^ d;                      k = 0x6ED9EBA1u; }
            else if (i < 60) { f = (b & c) | (b & d) | (c & d);    k = 0x8F1BBCDCu; }
            else             { f = b ^ c ^ d;                      k = 0xCA62C1D6u; }
            uint32_t tmp = rol(a, 5) + f + e + k + w[i];
            e = d; d = c; c = rol(b, 30); b = a; a = tmp;
        }
        h0 += a; h1 += b; h2 += c; h3 += d; h4 += e;
    }

    std::array<uint8_t, 20> out{};
    uint32_t hs[5] = {h0, h1, h2, h3, h4};
    for (int i = 0; i < 5; ++i) {
        out[i * 4 + 0] = uint8_t((hs[i] >> 24) & 0xFFu);
        out[i * 4 + 1] = uint8_t((hs[i] >> 16) & 0xFFu);
        out[i * 4 + 2] = uint8_t((hs[i] >> 8) & 0xFFu);
        out[i * 4 + 3] = uint8_t(hs[i] & 0xFFu);
    }
    return out;
}

inline std::string ws_base64_encode(const uint8_t* data, size_t len) {
    static constexpr char kTab[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
    std::string out;
    out.reserve(((len + 2) / 3) * 4);
    for (size_t i = 0; i < len; i += 3) {
        uint32_t v = uint32_t(data[i]) << 16;
        if (i + 1 < len) v |= uint32_t(data[i + 1]) << 8;
        if (i + 2 < len) v |= uint32_t(data[i + 2]);
        out.push_back(kTab[(v >> 18) & 0x3Fu]);
        out.push_back(kTab[(v >> 12) & 0x3Fu]);
        out.push_back((i + 1 < len) ? kTab[(v >> 6) & 0x3Fu] : '=');
        out.push_back((i + 2 < len) ? kTab[v & 0x3Fu] : '=');
    }
    return out;
}

inline std::string ws_base64_decode_str(const std::string& in) {
    static const int8_t kDec[128] = {
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,
        -1,-1,-1,-1,-1,-1,-1,-1,-1,-1,-1,62,-1,-1,-1,63,
        52,53,54,55,56,57,58,59,60,61,-1,-1,-1,-2,-1,-1,
        -1, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9,10,11,12,13,14,
        15,16,17,18,19,20,21,22,23,24,25,-1,-1,-1,-1,-1,
        -1,26,27,28,29,30,31,32,33,34,35,36,37,38,39,40,
        41,42,43,44,45,46,47,48,49,50,51,-1,-1,-1,-1,-1
    };
    std::string out;
    out.reserve((in.size() * 3) / 4);
    int val = 0, valb = -8;
    for (unsigned char c : in) {
        if (c >= 128) continue;
        int8_t d = kDec[c];
        if (d == -2) break;
        if (d < 0) continue;
        val = (val << 6) | d;
        valb += 6;
        if (valb >= 0) {
            out.push_back(char((val >> valb) & 0xFF));
            valb -= 8;
        }
    }
    return out;
}

inline std::string ws_compute_accept_key(const std::string& client_key) {
    std::string concat = trim_ws(client_key) + "258EAFA5-E914-47DA-95CA-C5AB0DC85B11";
    auto digest = ws_sha1(reinterpret_cast<const uint8_t*>(concat.data()), concat.size());
    return ws_base64_encode(digest.data(), digest.size());
}

// ---------------------------------------------------------------------------
// PCM16 <-> WAV helpers for ASR / TTS bridge
// ---------------------------------------------------------------------------
inline std::string pcm16_to_wav(const std::string& pcm_bytes, int sample_rate = 16000) {
    if (sample_rate <= 0) sample_rate = 16000;
    uint32_t data_sz = uint32_t(pcm_bytes.size());
    uint32_t riff_sz = 36u + data_sz;
    uint16_t audio_fmt = 1, num_ch = 1, bits_per_sample = 16;
    uint32_t sr = uint32_t(sample_rate);
    uint32_t byte_rate = sr * num_ch * (bits_per_sample / 8);
    uint16_t block_align = num_ch * (bits_per_sample / 8);

    std::string wav;
    wav.reserve(44 + pcm_bytes.size());
    auto put16 = [&](uint16_t v) { wav.push_back(char(v & 0xFF)); wav.push_back(char((v >> 8) & 0xFF)); };
    auto put32 = [&](uint32_t v) {
        wav.push_back(char(v & 0xFF)); wav.push_back(char((v >> 8) & 0xFF));
        wav.push_back(char((v >> 16) & 0xFF)); wav.push_back(char((v >> 24) & 0xFF));
    };
    wav.append("RIFF", 4); put32(riff_sz);
    wav.append("WAVE", 4);
    wav.append("fmt ", 4); put32(16u); put16(audio_fmt); put16(num_ch); put32(sr);
    put32(byte_rate); put16(block_align); put16(bits_per_sample);
    wav.append("data", 4); put32(data_sz);
    wav.append(pcm_bytes);
    return wav;
}

inline std::string wav_extract_pcm16(const std::string& wav_bytes, int& sample_rate_out) {
    sample_rate_out = 24000;
    if (wav_bytes.size() < 44 || wav_bytes.compare(0, 4, "RIFF") != 0 || wav_bytes.compare(8, 4, "WAVE") != 0) {
        return wav_bytes;
    }
    auto rd32 = [&](size_t off) -> uint32_t {
        return uint32_t(uint8_t(wav_bytes[off])) |
               (uint32_t(uint8_t(wav_bytes[off + 1])) << 8) |
               (uint32_t(uint8_t(wav_bytes[off + 2])) << 16) |
               (uint32_t(uint8_t(wav_bytes[off + 3])) << 24);
    };
    size_t pos = 12;
    while (pos + 8 <= wav_bytes.size()) {
        std::string cid = wav_bytes.substr(pos, 4);
        uint32_t csz = rd32(pos + 4);
        pos += 8;
        if (cid == "fmt " && csz >= 16 && pos + 8 <= wav_bytes.size()) {
            sample_rate_out = int(rd32(pos + 4));
        } else if (cid == "data") {
            size_t avail = std::min<size_t>(csz, wav_bytes.size() - pos);
            return wav_bytes.substr(pos, avail);
        }
        pos += csz + (csz & 1u);
    }
    return wav_bytes.substr(44);
}

inline std::string build_wav_multipart_body(const std::string& wav_bytes, const std::string& model_name = "qwen3-asr-0.6b") {
    const std::string b = "----HeliosRealtimeBoundary7e2a";
    std::string out;
    out.reserve(wav_bytes.size() + 512);
    out += "--" + b + "\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n" + model_name + "\r\n";
    out += "--" + b + "\r\nContent-Disposition: form-data; name=\"file\"; filename=\"audio.wav\"\r\nContent-Type: audio/wav\r\n\r\n";
    out += wav_bytes;
    out += "\r\n--" + b + "--\r\n";
    return out;
}

// ---------------------------------------------------------------------------
// RFC 6455 Frame I/O
// ---------------------------------------------------------------------------
inline bool ws_recv_exact(int fd, void* dst, size_t len, int timeout_ms = 60000) {
    char* p = static_cast<char*>(dst);
    size_t got = 0;
    while (got < len) {
        struct pollfd pfd{};
        pfd.fd = fd;
        pfd.events = POLLIN;
        int pr = ::poll(&pfd, 1, timeout_ms);
        if (pr <= 0) return false;
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n <= 0) return false;
        got += size_t(n);
    }
    return true;
}

inline bool ws_send_frame(int fd, uint8_t opcode, const void* data, size_t len) {
    uint8_t hdr[10];
    size_t hlen = 0;
    hdr[0] = uint8_t(0x80u | (opcode & 0x0Fu)); // FIN=1
    if (len < 126) {
        hdr[1] = uint8_t(len);
        hlen = 2;
    } else if (len <= 0xFFFFu) {
        hdr[1] = 126;
        hdr[2] = uint8_t((len >> 8) & 0xFFu);
        hdr[3] = uint8_t(len & 0xFFu);
        hlen = 4;
    } else {
        hdr[1] = 127;
        uint64_t ulen = uint64_t(len);
        for (int i = 0; i < 8; ++i) hdr[2 + i] = uint8_t((ulen >> ((7 - i) * 8)) & 0xFFu);
        hlen = 10;
    }
    if (!OpenAIServer::send_all(fd, reinterpret_cast<const char*>(hdr), hlen)) return false;
    if (len > 0 && !OpenAIServer::send_all(fd, reinterpret_cast<const char*>(data), len)) return false;
    return true;
}

inline bool ws_read_message(int fd, uint8_t& opcode_out, std::string& payload_out, size_t max_len = 16ULL * 1024ULL * 1024ULL) {
    payload_out.clear();
    opcode_out = 0;
    bool first_frag = true;
    while (true) {
        uint8_t h[2];
        if (!ws_recv_exact(fd, h, 2, 120000)) return false;
        bool fin = (h[0] & 0x80u) != 0;
        uint8_t op = h[0] & 0x0Fu;
        bool masked = (h[1] & 0x80u) != 0;
        uint64_t plen = h[1] & 0x7Fu;
        if (plen == 126) {
            uint8_t ext[2];
            if (!ws_recv_exact(fd, ext, 2, 10000)) return false;
            plen = (uint64_t(ext[0]) << 8) | uint64_t(ext[1]);
        } else if (plen == 127) {
            uint8_t ext[8];
            if (!ws_recv_exact(fd, ext, 8, 10000)) return false;
            plen = 0;
            for (int i = 0; i < 8; ++i) plen = (plen << 8) | uint64_t(ext[i]);
        }
        if (payload_out.size() + plen > max_len) return false;
        uint8_t mask[4] = {0, 0, 0, 0};
        if (masked && !ws_recv_exact(fd, mask, 4, 10000)) return false;
        size_t old_sz = payload_out.size();
        payload_out.resize(old_sz + size_t(plen));
        if (plen > 0 && !ws_recv_exact(fd, payload_out.data() + old_sz, size_t(plen), 30000)) return false;
        if (masked) {
            for (size_t i = 0; i < size_t(plen); ++i) {
                payload_out[old_sz + i] = char(uint8_t(payload_out[old_sz + i]) ^ mask[i & 3u]);
            }
        }
        // Control frames (ping/pong/close) may appear unfragmented between data frames
        if (op >= 0x8u) {
            opcode_out = op;
            return true;
        }
        if (first_frag) {
            opcode_out = op;
            first_frag = false;
        }
        if (fin) return true;
    }
}

inline bool ws_perform_handshake(int fd, const std::map<std::string, std::string>& headers_lower) {
    auto kit = headers_lower.find("sec-websocket-key");
    if (kit == headers_lower.end() || kit->second.empty()) {
        OpenAIServer::send_json(fd, 426, "{\"error\":{\"message\":\"Upgrade Required: expected WebSocket handshake (Sec-WebSocket-Key)\"}}");
        return false;
    }
    std::string accept = ws_compute_accept_key(kit->second);
    std::string proto_hdr;
    auto pit = headers_lower.find("sec-websocket-protocol");
    if (pit != headers_lower.end() && pit->second.find("realtime") != std::string::npos) {
        proto_hdr = "Sec-WebSocket-Protocol: realtime\r\n";
    }
    std::string resp =
        "HTTP/1.1 101 Switching Protocols\r\n"
        "Upgrade: websocket\r\n"
        "Connection: Upgrade\r\n"
        "Sec-WebSocket-Accept: " + accept + "\r\n" +
        proto_hdr + "\r\n";
    return OpenAIServer::send_str(fd, resp);
}

// ---------------------------------------------------------------------------
// OpenAI Realtime Voice Session Driver
// ---------------------------------------------------------------------------
struct RealtimeCallbacks {
    std::string default_model = "helios";
    std::string default_voice = "default";
    std::string default_asr_model = "qwen3-asr-0.6b";
    std::function<std::string(const std::string& wav_bytes, const std::string& asr_model)> transcribe_wav;
    std::function<std::string(const std::string& model,
                              const std::vector<ChatMessage>& messages,
                              std::function<void(const std::string&)> on_delta)> stream_chat;
    std::function<std::string(const std::string& text, const std::string& voice)> synthesize_wav;
};

inline std::string query_param_get(const std::string& query, const std::string& key) {
    size_t pos = 0;
    while (pos < query.size()) {
        size_t amp = query.find('&', pos);
        std::string pair = (amp == std::string::npos) ? query.substr(pos) : query.substr(pos, amp - pos);
        size_t eq = pair.find('=');
        if (eq != std::string::npos && pair.substr(0, eq) == key) {
            return pair.substr(eq + 1);
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return {};
}

inline bool run_realtime_ws_session(int fd,
                                    const std::string& query_str,
                                    const std::map<std::string, std::string>& headers_lower,
                                    const RealtimeCallbacks& cb) {
    if (!ws_perform_handshake(fd, headers_lower)) return true;

    // Disable short read timeout on upgraded WebSocket socket (poll handles timeouts)
    struct timeval tv{};
    tv.tv_sec = 0;
    tv.tv_usec = 0;
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));

    std::string model = query_param_get(query_str, "model");
    if (model.empty()) model = cb.default_model;
    std::string voice = cb.default_voice;
    std::string instructions = "You are Helios, a helpful, concise voice assistant. Respond naturally in 1 to 3 clear spoken sentences.";
    int input_sample_rate = 16000;
    bool want_audio_out = true;

    std::string sess_id = "sess_" + std::to_string(
        std::chrono::duration_cast<std::chrono::milliseconds>(
            std::chrono::system_clock::now().time_since_epoch()).count());
    std::string audio_pcm_buf;
    std::vector<ChatMessage> history;
    int item_seq = 0;
    int resp_seq = 0;

    std::mutex send_mu;
    auto send_event = [&](const std::string& json_body) -> bool {
        std::lock_guard<std::mutex> lk(send_mu);
        return ws_send_frame(fd, 0x1u, json_body.data(), json_body.size());
    };

    auto session_json = [&]() {
        return "{\"id\":\"" + json_escape(sess_id) + "\",\"model\":\"" + json_escape(model) +
               "\",\"voice\":\"" + json_escape(voice) + "\",\"instructions\":\"" + json_escape(instructions) +
               "\",\"modalities\":" + std::string(want_audio_out ? "[\"text\",\"audio\"]" : "[\"text\"]") +
               ",\"input_audio_format\":\"pcm16\",\"output_audio_format\":\"pcm16\"" +
               ",\"input_audio_sample_rate\":" + std::to_string(input_sample_rate) + "}";
    };

    if (!send_event("{\"type\":\"session.created\",\"session\":" + session_json() + "}")) {
        return true;
    }

    auto emit_tts_chunk = [&](const std::string& resp_id, const std::string& item_id, const std::string& text_chunk) {
        std::string trimmed = trim_ws(text_chunk);
        if (!want_audio_out || trimmed.empty() || !cb.synthesize_wav) return;
        std::string wav = cb.synthesize_wav(trimmed, voice);
        if (wav.empty()) return;
        int sr = 24000;
        std::string pcm = wav_extract_pcm16(wav, sr);
        constexpr size_t kChunkBytes = 16384;
        for (size_t off = 0; off < pcm.size(); off += kChunkBytes) {
            size_t n = std::min(kChunkBytes, pcm.size() - off);
            std::string b64 = ws_base64_encode(reinterpret_cast<const uint8_t*>(pcm.data() + off), n);
            send_event("{\"type\":\"response.audio.delta\",\"response_id\":\"" + resp_id +
                       "\",\"item_id\":\"" + item_id + "\",\"output_index\":0,\"content_index\":0" +
                       ",\"sample_rate\":" + std::to_string(sr) + ",\"delta\":\"" + b64 + "\"}");
        }
    };

    auto run_response = [&](const std::string& override_instructions) {
        std::string rid = "resp_" + std::to_string(++resp_seq);
        std::string iid = "item_" + std::to_string(++item_seq);
        send_event("{\"type\":\"response.created\",\"response\":{\"id\":\"" + rid +
                   "\",\"status\":\"in_progress\",\"model\":\"" + json_escape(model) + "\"}}");

        std::vector<ChatMessage> msgs;
        std::string sys_prompt = override_instructions.empty() ? instructions : override_instructions;
        if (!sys_prompt.empty()) {
            ChatMessage sm; sm.role = "system"; sm.content = sys_prompt;
            msgs.push_back(std::move(sm));
        }
        for (const auto& h : history) msgs.push_back(h);

        std::string full_text;
        std::string tts_pending;
        if (cb.stream_chat) {
            full_text = cb.stream_chat(model, msgs, [&](const std::string& delta) {
                if (delta.empty()) return;
                send_event("{\"type\":\"response.audio_transcript.delta\",\"response_id\":\"" + rid +
                           "\",\"item_id\":\"" + iid + "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" +
                           json_escape(delta) + "\"}");
                tts_pending += delta;
                // Stream sentence-level TTS chunks once a sentence boundary is reached
                if (want_audio_out && cb.synthesize_wav && tts_pending.size() >= 28) {
                    size_t cut = std::string::npos;
                    for (size_t i = 0; i < tts_pending.size(); ++i) {
                        char c = tts_pending[i];
                        if ((c == '.' || c == '!' || c == '?' || c == '\n') && i >= 12) {
                            cut = i + 1;
                            break;
                        }
                    }
                    if (cut != std::string::npos) {
                        std::string sent = tts_pending.substr(0, cut);
                        tts_pending.erase(0, cut);
                        emit_tts_chunk(rid, iid, sent);
                    }
                }
            });
            if (tts_pending.empty() && !full_text.empty() && want_audio_out && cb.synthesize_wav) {
                // Non-streaming fallback where stream_chat returned full_text without deltas
                send_event("{\"type\":\"response.audio_transcript.delta\",\"response_id\":\"" + rid +
                           "\",\"item_id\":\"" + iid + "\",\"output_index\":0,\"content_index\":0,\"delta\":\"" +
                           json_escape(full_text) + "\"}");
                tts_pending = full_text;
            }
        }
        if (!tts_pending.empty()) {
            emit_tts_chunk(rid, iid, tts_pending);
        }

        ChatMessage am; am.role = "assistant"; am.content = full_text;
        history.push_back(std::move(am));
        if (history.size() > 40) history.erase(history.begin(), history.begin() + 2);

        send_event("{\"type\":\"response.audio_transcript.done\",\"response_id\":\"" + rid +
                   "\",\"item_id\":\"" + iid + "\",\"transcript\":\"" + json_escape(full_text) + "\"}");
        send_event("{\"type\":\"response.audio.done\",\"response_id\":\"" + rid +
                   "\",\"item_id\":\"" + iid + "\"}");
        send_event("{\"type\":\"response.done\",\"response\":{\"id\":\"" + rid +
                   "\",\"status\":\"completed\",\"output\":[{\"id\":\"" + iid +
                   "\",\"type\":\"message\",\"role\":\"assistant\",\"content\":[{\"type\":\"audio\",\"transcript\":\"" +
                   json_escape(full_text) + "\"}]}]}}");
    };

    uint8_t opcode = 0;
    std::string payload;
    while (ws_read_message(fd, opcode, payload)) {
        if (opcode == 0x8u) {
            std::lock_guard<std::mutex> lk(send_mu);
            ws_send_frame(fd, 0x8u, nullptr, 0);
            break;
        }
        if (opcode == 0x9u) { // Ping -> Pong
            std::lock_guard<std::mutex> lk(send_mu);
            ws_send_frame(fd, 0xAu, payload.data(), payload.size());
            continue;
        }
        if (opcode == 0xAu) continue; // Pong
        if (opcode == 0x2u) {
            // Raw binary PCM16 shortcut
            if (audio_pcm_buf.size() + payload.size() <= 32ULL * 1024ULL * 1024ULL) {
                audio_pcm_buf.append(payload);
            }
            continue;
        }
        if (opcode != 0x1u) continue;

        JsonParser jp{payload, 0};
        JsonVal ev = jp.parse();
        if (ev.type != JsonVal::J_OBJ || !ev.has("type") || ev.at("type").type != JsonVal::J_STR) {
            send_event("{\"type\":\"error\",\"error\":{\"message\":\"Invalid realtime event JSON\"}}");
            continue;
        }
        const std::string& et = ev.at("type").str;

        if (et == "session.update" && ev.has("session") && ev.at("session").type == JsonVal::J_OBJ) {
            const auto& s = ev.at("session");
            if (s.has("model") && s.at("model").type == JsonVal::J_STR && !s.at("model").str.empty()) model = s.at("model").str;
            if (s.has("voice") && s.at("voice").type == JsonVal::J_STR && !s.at("voice").str.empty()) voice = s.at("voice").str;
            if (s.has("instructions") && s.at("instructions").type == JsonVal::J_STR) instructions = s.at("instructions").str;
            if (s.has("input_audio_sample_rate") && s.at("input_audio_sample_rate").type == JsonVal::J_NUM) {
                input_sample_rate = std::clamp(int(s.at("input_audio_sample_rate").num), 8000, 48000);
            }
            if (s.has("modalities") && s.at("modalities").type == JsonVal::J_ARR) {
                want_audio_out = false;
                for (const auto& m : s.at("modalities").arr) {
                    if (m.type == JsonVal::J_STR && m.str == "audio") want_audio_out = true;
                }
            }
            send_event("{\"type\":\"session.updated\",\"session\":" + session_json() + "}");
        } else if (et == "input_audio_buffer.append") {
            if (ev.has("audio") && ev.at("audio").type == JsonVal::J_STR) {
                std::string dec = ws_base64_decode_str(ev.at("audio").str);
                if (audio_pcm_buf.size() + dec.size() <= 32ULL * 1024ULL * 1024ULL) {
                    audio_pcm_buf.append(dec);
                }
            }
        } else if (et == "input_audio_buffer.clear") {
            audio_pcm_buf.clear();
            send_event("{\"type\":\"input_audio_buffer.cleared\"}");
        } else if (et == "input_audio_buffer.commit") {
            std::string iid = "item_" + std::to_string(++item_seq);
            std::string transcript;
            if (!audio_pcm_buf.empty() && cb.transcribe_wav) {
                std::string wav = pcm16_to_wav(audio_pcm_buf, input_sample_rate);
                transcript = trim_ws(cb.transcribe_wav(wav, cb.default_asr_model));
            }
            audio_pcm_buf.clear();
            send_event("{\"type\":\"input_audio_buffer.committed\",\"item_id\":\"" + iid + "\"}");
            if (!transcript.empty()) {
                ChatMessage um; um.role = "user"; um.content = transcript;
                history.push_back(std::move(um));
            }
            send_event("{\"type\":\"conversation.item.created\",\"item\":{\"id\":\"" + iid +
                       "\",\"type\":\"message\",\"role\":\"user\",\"content\":[{\"type\":\"input_audio\",\"transcript\":\"" +
                       json_escape(transcript) + "\"}]}}");
            send_event("{\"type\":\"conversation.item.input_audio_transcription.completed\",\"item_id\":\"" + iid +
                       "\",\"content_index\":0,\"transcript\":\"" + json_escape(transcript) + "\"}");
        } else if (et == "conversation.item.create" && ev.has("item") && ev.at("item").type == JsonVal::J_OBJ) {
            const auto& it = ev.at("item");
            std::string iid = (it.has("id") && it.at("id").type == JsonVal::J_STR && !it.at("id").str.empty())
                                  ? it.at("id").str : ("item_" + std::to_string(++item_seq));
            std::string role = (it.has("role") && it.at("role").type == JsonVal::J_STR) ? it.at("role").str : "user";
            std::string text;
            if (it.has("content") && it.at("content").type == JsonVal::J_ARR) {
                for (const auto& p : it.at("content").arr) {
                    if (p.type == JsonVal::J_OBJ && p.has("text") && p.at("text").type == JsonVal::J_STR) {
                        text += p.at("text").str;
                    }
                }
            } else if (it.has("content") && it.at("content").type == JsonVal::J_STR) {
                text = it.at("content").str;
            }
            if (!text.empty()) {
                ChatMessage cm; cm.role = role; cm.content = text;
                history.push_back(std::move(cm));
            }
            send_event("{\"type\":\"conversation.item.created\",\"item\":{\"id\":\"" + json_escape(iid) +
                       "\",\"type\":\"message\",\"role\":\"" + json_escape(role) +
                       "\",\"content\":[{\"type\":\"input_text\",\"text\":\"" + json_escape(text) + "\"}]}}");
        } else if (et == "response.create") {
            std::string override_inst;
            if (ev.has("response") && ev.at("response").type == JsonVal::J_OBJ &&
                ev.at("response").has("instructions") && ev.at("response").at("instructions").type == JsonVal::J_STR) {
                override_inst = ev.at("response").at("instructions").str;
            }
            run_response(override_inst);
        } else if (et == "response.cancel") {
            send_event("{\"type\":\"response.cancelled\"}");
        } else {
            send_event("{\"type\":\"error\",\"error\":{\"message\":\"Unsupported realtime event type: " + json_escape(et) + "\"}}");
        }
    }
    return true;
}

} // namespace halo
