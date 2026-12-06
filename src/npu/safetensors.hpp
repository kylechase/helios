#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fcntl.h>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "../tokenizer.hpp"

namespace halo::npu {

// ============================================================================
// Minimal Zero-Dependency Safetensors Reader (mmap, single & multi-shard)
// Supports BF16, F16, F32 tensors + HuggingFace vocab.json/merges.txt loader
// ============================================================================

inline uint16_t f32_to_bf16_rtne(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    uint32_t lsb = (u >> 16) & 1u;
    uint32_t bias = 0x7FFFu + lsb;
    return uint16_t((u + bias) >> 16);
}

inline float bf16_to_f32_scalar(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

inline float f16_to_f32_scalar(uint16_t h) {
    uint32_t s = uint32_t(h >> 15) << 31;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t out = 0;
    if (e == 0) {
        if (m == 0) {
            out = s;
        } else {
            e = 127 - 14;
            while ((m & 0x400u) == 0) { m <<= 1; e--; }
            m &= 0x3FFu;
            out = s | (e << 23) | (m << 13);
        }
    } else if (e == 31) {
        out = s | (0xFFu << 23) | (m << 13);
    } else {
        out = s | ((e + 127 - 15) << 23) | (m << 13);
    }
    float f = 0.0f;
    std::memcpy(&f, &out, 4);
    return f;
}

// Fast JSON string parser supporting \uXXXX and UTF-16 surrogate pairs
struct MiniJsonCursor {
    const char* s = nullptr;
    size_t len = 0;
    size_t pos = 0;

    void skip_ws() {
        while (pos < len && (s[pos] == ' ' || s[pos] == '\t' || s[pos] == '\r' || s[pos] == '\n')) pos++;
    }
    bool peek(char c) { skip_ws(); return pos < len && s[pos] == c; }
    bool consume(char c) { skip_ws(); if (pos < len && s[pos] == c) { pos++; return true; } return false; }

    static uint32_t parse_hex4(const char* p) {
        uint32_t v = 0;
        for (int i = 0; i < 4; ++i) {
            char c = p[i];
            v <<= 4;
            if (c >= '0' && c <= '9') v |= uint32_t(c - '0');
            else if (c >= 'a' && c <= 'f') v |= uint32_t(c - 'a' + 10);
            else if (c >= 'A' && c <= 'F') v |= uint32_t(c - 'A' + 10);
        }
        return v;
    }

    bool parse_string(std::string& out) {
        skip_ws();
        if (pos >= len || s[pos] != '"') return false;
        pos++;
        out.clear();
        while (pos < len) {
            char c = s[pos++];
            if (c == '"') return true;
            if (c == '\\' && pos < len) {
                char e = s[pos++];
                switch (e) {
                    case '"':  out.push_back('"'); break;
                    case '\\': out.push_back('\\'); break;
                    case '/':  out.push_back('/'); break;
                    case 'b':  out.push_back('\b'); break;
                    case 'f':  out.push_back('\f'); break;
                    case 'n':  out.push_back('\n'); break;
                    case 'r':  out.push_back('\r'); break;
                    case 't':  out.push_back('\t'); break;
                    case 'u':
                        if (pos + 4 <= len) {
                            uint32_t cp = parse_hex4(s + pos);
                            pos += 4;
                            if (cp >= 0xD800 && cp <= 0xDBFF && pos + 6 <= len && s[pos] == '\\' && s[pos + 1] == 'u') {
                                uint32_t lo = parse_hex4(s + pos + 2);
                                if (lo >= 0xDC00 && lo <= 0xDFFF) {
                                    pos += 6;
                                    cp = 0x10000u + (((cp - 0xD800u) << 10) | (lo - 0xDC00u));
                                }
                            }
                            halo::Qwen4Tokenizer::append_utf8(out, cp);
                        }
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }

    bool parse_u64(uint64_t& out) {
        skip_ws();
        if (pos >= len || (s[pos] < '0' || s[pos] > '9')) return false;
        uint64_t v = 0;
        while (pos < len && s[pos] >= '0' && s[pos] <= '9') {
            v = v * 10 + uint64_t(s[pos] - '0');
            pos++;
        }
        out = v;
        return true;
    }

    void skip_value() {
        skip_ws();
        if (pos >= len) return;
        char c = s[pos];
        if (c == '"') {
            std::string dummy;
            parse_string(dummy);
        } else if (c == '{') {
            pos++;
            while (pos < len) {
                skip_ws();
                if (pos < len && s[pos] == '}') { pos++; return; }
                std::string k;
                if (!parse_string(k)) return;
                consume(':');
                skip_value();
                consume(',');
            }
        } else if (c == '[') {
            pos++;
            while (pos < len) {
                skip_ws();
                if (pos < len && s[pos] == ']') { pos++; return; }
                skip_value();
                consume(',');
            }
        } else {
            while (pos < len && s[pos] != ',' && s[pos] != '}' && s[pos] != ']' &&
                   s[pos] != ' ' && s[pos] != '\n' && s[pos] != '\r' && s[pos] != '\t') {
                pos++;
            }
        }
    }
};

struct SafetensorsShard {
    int fd = -1;
    uint8_t* map = nullptr;
    size_t map_size = 0;
    size_t data_base = 0;

    ~SafetensorsShard() { close(); }
    void close() {
        if (map && map != MAP_FAILED) munmap(map, map_size);
        map = nullptr;
        map_size = 0;
        if (fd >= 0) ::close(fd);
        fd = -1;
    }
};

struct SafetensorsTensor {
    std::string dtype; // "BF16", "F16", "F32", "I64", ...
    std::vector<int64_t> shape;
    const uint8_t* data = nullptr;
    size_t nbytes = 0;

    size_t numel() const {
        size_t n = 1;
        for (int64_t d : shape) n *= size_t(d);
        return n;
    }
};

struct SafetensorsArchive {
    std::vector<std::unique_ptr<SafetensorsShard>> shards;
    std::unordered_map<std::string, SafetensorsTensor> tensors;

    bool add_file(const std::string& path) {
        auto sh = std::make_unique<SafetensorsShard>();
        sh->fd = ::open(path.c_str(), O_RDONLY);
        if (sh->fd < 0) return false;
        struct stat st {};
        if (fstat(sh->fd, &st) != 0 || st.st_size < 16) return false;
        sh->map_size = size_t(st.st_size);
        sh->map = static_cast<uint8_t*>(mmap(nullptr, sh->map_size, PROT_READ, MAP_PRIVATE, sh->fd, 0));
        if (sh->map == MAP_FAILED) { sh->map = nullptr; return false; }

        uint64_t hdr_len = 0;
        std::memcpy(&hdr_len, sh->map, 8);
        if (8 + hdr_len > sh->map_size) return false;
        sh->data_base = 8 + size_t(hdr_len);

        MiniJsonCursor cur{reinterpret_cast<const char*>(sh->map + 8), size_t(hdr_len), 0};
        if (!cur.consume('{')) return false;
        while (cur.pos < cur.len) {
            if (cur.consume('}')) break;
            std::string name;
            if (!cur.parse_string(name)) return false;
            if (!cur.consume(':')) return false;
            if (name == "__metadata__") {
                cur.skip_value();
                cur.consume(',');
                continue;
            }
            if (!cur.consume('{')) return false;
            SafetensorsTensor t;
            uint64_t off0 = 0, off1 = 0;
            while (cur.pos < cur.len) {
                if (cur.consume('}')) break;
                std::string k;
                if (!cur.parse_string(k)) return false;
                if (!cur.consume(':')) return false;
                if (k == "dtype") {
                    cur.parse_string(t.dtype);
                } else if (k == "shape") {
                    cur.consume('[');
                    while (!cur.consume(']')) {
                        uint64_t d = 0;
                        if (!cur.parse_u64(d)) break;
                        t.shape.push_back(int64_t(d));
                        cur.consume(',');
                    }
                } else if (k == "data_offsets") {
                    cur.consume('[');
                    cur.parse_u64(off0);
                    cur.consume(',');
                    cur.parse_u64(off1);
                    cur.consume(']');
                } else {
                    cur.skip_value();
                }
                cur.consume(',');
            }
            if (sh->data_base + off1 <= sh->map_size && off1 >= off0) {
                t.data = sh->map + sh->data_base + off0;
                t.nbytes = size_t(off1 - off0);
                tensors[name] = std::move(t);
            }
            cur.consume(',');
        }
        shards.push_back(std::move(sh));
        return true;
    }

    // Load either a single .safetensors file or all .safetensors files in a directory
    bool load_path(const std::string& path) {
        namespace fs = std::filesystem;
        std::error_code ec;
        if (fs::is_regular_file(path, ec)) return add_file(path);
        if (!fs::is_directory(path, ec)) return false;
        std::vector<std::string> files;
        for (const auto& e : fs::directory_iterator(path, ec)) {
            if (e.is_regular_file(ec) && e.path().extension() == ".safetensors") {
                files.push_back(e.path().string());
            }
        }
        std::sort(files.begin(), files.end());
        if (files.empty()) return false;
        for (const auto& f : files) {
            if (!add_file(f)) return false;
        }
        return !tensors.empty();
    }

    const SafetensorsTensor* find(const std::string& name) const {
        auto it = tensors.find(name);
        return (it == tensors.end()) ? nullptr : &it->second;
    }

    bool read_f32(const std::string& name, std::vector<float>& out) const {
        const auto* t = find(name);
        if (!t) return false;
        size_t n = t->numel();
        out.resize(n);
        if (t->dtype == "F32") {
            std::memcpy(out.data(), t->data, n * sizeof(float));
        } else if (t->dtype == "BF16") {
            const auto* src = reinterpret_cast<const uint16_t*>(t->data);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_f32_scalar(src[i]);
        } else if (t->dtype == "F16") {
            const auto* src = reinterpret_cast<const uint16_t*>(t->data);
            for (size_t i = 0; i < n; ++i) out[i] = f16_to_f32_scalar(src[i]);
        } else {
            return false;
        }
        return true;
    }

    bool read_bf16(const std::string& name, std::vector<uint16_t>& out) const {
        const auto* t = find(name);
        if (!t) return false;
        size_t n = t->numel();
        out.resize(n);
        if (t->dtype == "BF16") {
            std::memcpy(out.data(), t->data, n * sizeof(uint16_t));
        } else if (t->dtype == "F32") {
            const auto* src = reinterpret_cast<const float*>(t->data);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rtne(src[i]);
        } else if (t->dtype == "F16") {
            const auto* src = reinterpret_cast<const uint16_t*>(t->data);
            for (size_t i = 0; i < n; ++i) out[i] = f32_to_bf16_rtne(f16_to_f32_scalar(src[i]));
        } else {
            return false;
        }
        return true;
    }
};

// Load HuggingFace GPT-2/Qwen Byte-Level BPE tokenizer from vocab.json + merges.txt + tokenizer_config.json
inline bool load_hf_bpe_tokenizer(const std::string& dir, halo::Qwen4Tokenizer& tok) {
    auto read_all = [](const std::string& p, std::string& dst) -> bool {
        std::ifstream ifs(p, std::ios::binary);
        if (!ifs) return false;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        dst = oss.str();
        return !dst.empty();
    };

    std::string vocab_str;
    if (!read_all(dir + "/vocab.json", vocab_str)) return false;

    std::vector<std::pair<int32_t, std::string>> entries;
    entries.reserve(160000);
    int32_t max_id = 0;
    {
        MiniJsonCursor cur{vocab_str.data(), vocab_str.size(), 0};
        if (!cur.consume('{')) return false;
        while (cur.pos < cur.len) {
            if (cur.consume('}')) break;
            std::string piece;
            uint64_t id = 0;
            if (!cur.parse_string(piece)) break;
            if (!cur.consume(':')) break;
            if (!cur.parse_u64(id)) break;
            entries.push_back({int32_t(id), std::move(piece)});
            if (int32_t(id) > max_id) max_id = int32_t(id);
            cur.consume(',');
        }
    }

    // Also parse added_tokens_decoder from tokenizer_config.json for special tokens (<|im_start|>, <asr_text>, etc.)
    std::vector<std::pair<int32_t, std::string>> added;
    std::string tc_str;
    if (read_all(dir + "/tokenizer_config.json", tc_str)) {
        size_t p = tc_str.find("\"added_tokens_decoder\"");
        if (p != std::string::npos) {
            size_t brace = tc_str.find('{', p);
            if (brace != std::string::npos) {
                MiniJsonCursor cur{tc_str.data(), tc_str.size(), brace};
                if (cur.consume('{')) {
                    while (cur.pos < cur.len) {
                        if (cur.consume('}')) break;
                        std::string id_str;
                        if (!cur.parse_string(id_str)) break;
                        if (!cur.consume(':')) break;
                        int32_t tid = std::atoi(id_str.c_str());
                        std::string content;
                        if (cur.consume('{')) {
                            while (cur.pos < cur.len) {
                                if (cur.consume('}')) break;
                                std::string k;
                                if (!cur.parse_string(k)) break;
                                cur.consume(':');
                                if (k == "content") cur.parse_string(content);
                                else cur.skip_value();
                                cur.consume(',');
                            }
                        }
                        if (!content.empty()) {
                            added.push_back({tid, content});
                            if (tid > max_id) max_id = tid;
                        }
                        cur.consume(',');
                    }
                }
            }
        }
    }

    std::vector<std::string> vocab(static_cast<size_t>(max_id + 1));
    std::vector<int32_t> token_type(static_cast<size_t>(max_id + 1), 1);
    for (auto& e : entries) {
        if (e.first >= 0 && e.first <= max_id) vocab[size_t(e.first)] = std::move(e.second);
    }
    for (auto& a : added) {
        if (a.first >= 0 && a.first <= max_id) {
            vocab[size_t(a.first)] = a.second;
            token_type[size_t(a.first)] = 3; // control/special token
        }
    }

    std::vector<std::string> merges;
    {
        std::ifstream ifs(dir + "/merges.txt");
        if (!ifs) return false;
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty() || line[0] == '#') continue;
            merges.push_back(std::move(line));
        }
    }

    tok.init(vocab, merges, token_type);
    return !vocab.empty();
}

} // namespace halo::npu
