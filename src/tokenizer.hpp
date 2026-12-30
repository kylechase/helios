#pragma once
#include <algorithm>
#include <cctype>
#include <cstdint>
#include <cstring>
#include <limits>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace halo {

// Fast, zero-dependency GPT-2 / Qwen4 Byte-Level BPE Tokenizer directly from GGUF metadata!
struct Qwen4Tokenizer {
    std::vector<std::string> id_to_piece;
    std::vector<std::string> id_to_bytes; // decoded raw UTF-8 bytes per token
    std::vector<uint8_t>     is_special_id;
    std::unordered_map<std::string, int32_t> piece_to_id;
    std::unordered_map<std::string, int32_t> special_to_id;
    std::vector<std::pair<std::string, int32_t>> special_sorted; // longest-first
    uint8_t special_first_char[256] = {};
    std::unordered_map<std::string, int32_t> merge_rank;
    mutable std::unordered_map<std::string, std::vector<int32_t>> bpe_cache;

    std::string byte_to_utf8[256];
    std::unordered_map<uint32_t, uint8_t> cp_to_byte;

    int32_t id_bos          = -1;
    int32_t id_eos          = 248046; // <|im_end|>
    int32_t id_eot          = 248044; // <|endoftext|>
    int32_t id_im_start     = 248045; // <|im_start|>
    int32_t id_im_end       = 248046; // <|im_end|>
    int32_t id_think_s      = 248068; // <think> / [THINK]
    int32_t id_think_e      = 248069; // </think> / [/THINK]
    int32_t id_tool_call_s  = 248058; // <tool_call> / [TOOL_CALLS]
    int32_t id_tool_call_e  = 248059; // </tool_call>
    int32_t id_eom          = -1;     // Muse Glimmer <|eom|>
    int32_t id_msg_start    = -1;     // Muse Glimmer <|start|>
    int32_t id_msg_sep      = -1;     // Muse Glimmer <|message|>
    int32_t id_mask         = -1;     // Optional DFlash mask token
    int     digit_group_max = 1;      // 1 for Qwen, 3 for tekken-num3 / inkling2
    bool    add_bos         = false;

    static void append_utf8(std::string& s, uint32_t cp) {
        if (cp < 0x80) { s.push_back(char(cp)); }
        else if (cp < 0x800) { s.push_back(char(0xC0 | (cp >> 6))); s.push_back(char(0x80 | (cp & 0x3F))); }
        else if (cp < 0x10000) {
            s.push_back(char(0xE0 | (cp >> 12)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        } else {
            s.push_back(char(0xF0 | (cp >> 18)));
            s.push_back(char(0x80 | ((cp >> 12) & 0x3F)));
            s.push_back(char(0x80 | ((cp >> 6) & 0x3F)));
            s.push_back(char(0x80 | (cp & 0x3F)));
        }
    }

    static uint32_t next_utf8(const std::string& s, size_t& i) {
        uint8_t c = uint8_t(s[i]);
        if (c < 0x80) { i += 1; return c; }
        if ((c & 0xE0) == 0xC0 && i + 1 < s.size()) {
            uint32_t cp = ((c & 0x1F) << 6) | (uint8_t(s[i+1]) & 0x3F);
            i += 2; return cp;
        }
        if ((c & 0xF0) == 0xE0 && i + 2 < s.size()) {
            uint32_t cp = ((c & 0x0F) << 12) | ((uint8_t(s[i+1]) & 0x3F) << 6) | (uint8_t(s[i+2]) & 0x3F);
            i += 3; return cp;
        }
        if ((c & 0xF8) == 0xF0 && i + 3 < s.size()) {
            uint32_t cp = ((c & 0x07) << 18) | ((uint8_t(s[i+1]) & 0x3F) << 12) | ((uint8_t(s[i+2]) & 0x3F) << 6) | (uint8_t(s[i+3]) & 0x3F);
            i += 4; return cp;
        }
        i += 1; return c;
    }

    void init(const std::vector<std::string>& vocab,
              const std::vector<std::string>& merges,
              const std::vector<int32_t>& token_type)
    {
        // Standard GPT-2 bytes_to_unicode mapping
        bool direct[256] = {};
        for (int b = '!'; b <= '~'; ++b) direct[b] = true;
        for (int b = 0xA1; b <= 0xAC; ++b) direct[b] = true;
        for (int b = 0xAE; b <= 0xFF; ++b) direct[b] = true;
        uint32_t next_cp = 256;
        for (int b = 0; b < 256; ++b) {
            uint32_t cp = direct[b] ? uint32_t(b) : next_cp++;
            byte_to_utf8[b].clear();
            append_utf8(byte_to_utf8[b], cp);
            cp_to_byte[cp] = uint8_t(b);
        }

        id_to_piece = vocab;
        id_to_bytes.resize(vocab.size());
        is_special_id.assign(vocab.size(), 0);
        piece_to_id.clear();
        special_to_id.clear();
        special_sorted.clear();
        merge_rank.clear();
        bpe_cache.clear();
        std::memset(special_first_char, 0, sizeof(special_first_char));
        piece_to_id.reserve(vocab.size() * 2);

        const bool has_tt = !token_type.empty();
        for (size_t i = 0; i < vocab.size(); ++i) {
            const std::string& p = vocab[i];
            piece_to_id[p] = int32_t(i);
            bool is_ctrl = (i < token_type.size() && (token_type[i] == 3 || token_type[i] == 4));
            if (is_ctrl || (!has_tt && i >= 248044)) {
                is_special_id[i] = 1;
                id_to_bytes[i] = p;
                if (!p.empty() && p.find("[PAD") != 0 && p.find("<|reserved_special_token_") != 0 && p.find("<SPECIAL_") != 0) {
                    special_to_id[p] = int32_t(i);
                    special_sorted.push_back({p, int32_t(i)});
                    special_first_char[(unsigned char)p[0]] = 1;
                }
            } else {
                std::string raw;
                raw.reserve(p.size());
                size_t pos = 0;
                while (pos < p.size()) {
                    uint32_t cp = next_utf8(p, pos);
                    auto it = cp_to_byte.find(cp);
                    if (it != cp_to_byte.end()) raw.push_back(char(it->second));
                    else append_utf8(raw, cp);
                }
                id_to_bytes[i] = std::move(raw);
            }
        }
        std::sort(special_sorted.begin(), special_sorted.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });

        merge_rank.reserve(merges.size() * 2);
        for (size_t r = 0; r < merges.size(); ++r) {
            merge_rank[merges[r]] = int32_t(r);
        }

        // Reset defaults before probing known special tokens
        id_bos = -1;
        id_eos = -1;
        id_eot = -1;
        id_im_start = -1;
        id_im_end = -1;
        id_think_s = -1;
        id_think_e = -1;
        id_tool_call_s = -1;
        id_tool_call_e = -1;
        id_eom = -1;
        id_msg_start = -1;
        id_msg_sep = -1;
        id_mask = -1;

        if (auto it = special_to_id.find("<|im_start|>"); it != special_to_id.end()) id_im_start = it->second;
        if (auto it = special_to_id.find("<|im_end|>");   it != special_to_id.end()) { id_im_end = it->second; id_eos = it->second; }
        if (auto it = special_to_id.find("<|endoftext|>");it != special_to_id.end()) id_eot = it->second;
        if (auto it = special_to_id.find("<think>");      it != special_to_id.end()) id_think_s = it->second;
        if (auto it = special_to_id.find("</think>");     it != special_to_id.end()) id_think_e = it->second;
        if (auto it = special_to_id.find("<tool_call>");  it != special_to_id.end()) id_tool_call_s = it->second;
        if (auto it = special_to_id.find("</tool_call>"); it != special_to_id.end()) id_tool_call_e = it->second;
        // Muse Glimmer special tokens
        if (auto it = special_to_id.find("<|begin_of_text|>"); it != special_to_id.end()) id_bos = it->second;
        if (auto it = special_to_id.find("<|eot|>");           it != special_to_id.end()) { id_eot = it->second; if (id_eos < 0) id_eos = it->second; }
        if (auto it = special_to_id.find("<|eom|>");           it != special_to_id.end()) id_eom = it->second;
        if (auto it = special_to_id.find("<|start|>");         it != special_to_id.end()) id_msg_start = it->second;
        if (auto it = special_to_id.find("<|message|>");       it != special_to_id.end()) id_msg_sep = it->second;
        // Mistral / NemoChonk special tokens (only if ChatML/XML special tokens weren't already matched!)
        if (auto it = special_to_id.find("<s>");          it != special_to_id.end()) { if (id_bos < 0) id_bos = it->second; }
        if (auto it = special_to_id.find("</s>");         it != special_to_id.end()) { if (id_eos < 0) id_eos = it->second; if (id_eot < 0) id_eot = it->second; }
        if (auto it = special_to_id.find("[THINK]");      it != special_to_id.end()) { if (id_think_s < 0) id_think_s = it->second; }
        if (auto it = special_to_id.find("[/THINK]");     it != special_to_id.end()) { if (id_think_e < 0) id_think_e = it->second; }
        if (auto it = special_to_id.find("[TOOL_CALLS]"); it != special_to_id.end()) { if (id_tool_call_s < 0) id_tool_call_s = it->second; }
    }

    void configure_from_kv(const std::unordered_map<std::string, uint64_t>& kv_u64,
                           const std::unordered_map<std::string, std::string>& kv_str) {
        if (auto it = kv_u64.find("tokenizer.ggml.bos_token_id"); it != kv_u64.end()) id_bos = int32_t(it->second);
        if (auto it = kv_u64.find("tokenizer.ggml.eos_token_id"); it != kv_u64.end()) id_eos = int32_t(it->second);
        if (auto it = kv_u64.find("tokenizer.ggml.eot_token_id"); it != kv_u64.end()) id_eot = int32_t(it->second);
        if (auto it = kv_u64.find("tokenizer.ggml.add_bos_token"); it != kv_u64.end()) add_bos = (it->second != 0);
        if (auto it = kv_u64.find("tokenizer.ggml.mask_token_id"); it != kv_u64.end()) id_mask = int32_t(it->second);
        if (auto it = kv_str.find("tokenizer.ggml.pre"); it != kv_str.end()) {
            if (it->second == "tekken-num3" || it->second == "inkling2") {
                digit_group_max = 3;
            }
        }
        // Ensure BOS/EOS/EOT are always recognized as special tokens during encode()
        auto register_id = [&](int32_t tid) {
            if (tid >= 0 && size_t(tid) < id_to_piece.size()) {
                is_special_id[size_t(tid)] = 1;
                const std::string& p = id_to_piece[size_t(tid)];
                if (!p.empty() && special_to_id.find(p) == special_to_id.end()) {
                    special_to_id[p] = tid;
                    special_sorted.push_back({p, tid});
                    special_first_char[(unsigned char)p[0]] = 1;
                }
            }
        };
        register_id(id_bos);
        register_id(id_eos);
        register_id(id_eot);
        std::sort(special_sorted.begin(), special_sorted.end(),
                  [](const auto& a, const auto& b) { return a.first.size() > b.first.size(); });
    }

    static bool is_ascii_letter(unsigned char c) { return (c >= 'A' && c <= 'Z') || (c >= 'a' && c <= 'z'); }
    static bool is_ascii_digit(unsigned char c)  { return (c >= '0' && c <= '9'); }
    static bool is_unicode_letter_start(const std::string& s, size_t i) {
        unsigned char c = (unsigned char)s[i];
        if (c < 0x80) return is_ascii_letter(c);
        return true; // treat non-ASCII UTF-8 letters/CJK as letter-like
    }
    static size_t utf8_char_len(unsigned char c) {
        if (c < 0x80) return 1;
        if ((c & 0xE0) == 0xC0) return 2;
        if ((c & 0xF0) == 0xE0) return 3;
        if ((c & 0xF8) == 0xF0) return 4;
        return 1;
    }

    // Qwen2/Qwen3/Qwen4 GPT-4 style pre-tokenizer:
    // (?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+
    static void pretokenize(const std::string& text, std::vector<std::string>& chunks, int max_digits = 1) {
        size_t n = text.size(), i = 0;
        auto is_letter_at = [&](size_t p) -> bool {
            if (p >= n) return false;
            unsigned char c = (unsigned char)text[p];
            if (c < 0x80) return is_ascii_letter(c);
            return true;
        };
        auto is_digit_at = [&](size_t p) -> bool {
            return p < n && is_ascii_digit((unsigned char)text[p]);
        };
        auto is_ws_at = [&](size_t p) -> bool {
            if (p >= n) return false;
            unsigned char c = (unsigned char)text[p];
            return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\f' || c == '\v';
        };
        auto match_contraction = [&](size_t p) -> size_t {
            if (p >= n || text[p] != '\'') return 0;
            if (p + 2 < n) {
                char a = std::tolower((unsigned char)text[p+1]);
                char b = std::tolower((unsigned char)text[p+2]);
                if ((a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l')) return 3;
            }
            if (p + 1 < n) {
                char a = std::tolower((unsigned char)text[p+1]);
                if (a == 's' || a == 't' || a == 'm' || a == 'd') return 2;
            }
            return 0;
        };

        while (i < n) {
            // 1. Contractions ('s, 't, 're, 've, 'm, 'll, 'd)
            if (size_t cl = match_contraction(i)) {
                chunks.emplace_back(text, i, cl);
                i += cl;
                continue;
            }
            unsigned char c = (unsigned char)text[i];

            // 2. Digit run \p{N}{1,max_digits} (1 for Qwen, 3 for tekken-num3/inkling2)
            if (is_ascii_digit(c)) {
                size_t j = i + 1;
                while (j < n && int(j - i) < max_digits && is_ascii_digit((unsigned char)text[j])) j++;
                chunks.emplace_back(text, i, j - i);
                i = j;
                continue;
            }

            // 3. Optional non-\r\n\p{L}\p{N} prefix + \p{L}+
            if (is_letter_at(i)) {
                size_t j = i;
                while (j < n && is_letter_at(j)) j += utf8_char_len((unsigned char)text[j]);
                chunks.emplace_back(text, i, j - i);
                i = j;
                continue;
            }
            if (c != '\r' && c != '\n' && !is_digit_at(i)) {
                size_t step = utf8_char_len(c);
                if (i + step < n && is_letter_at(i + step)) {
                    size_t j = i + step;
                    while (j < n && is_letter_at(j)) j += utf8_char_len((unsigned char)text[j]);
                    chunks.emplace_back(text, i, j - i);
                    i = j;
                    continue;
                }
            }

            // 4. Optional single space + [^\s\p{L}\p{N}]+ + [\r\n]*
            bool starts_sp_punct = (c == ' ' && i + 1 < n && !is_ws_at(i + 1) && !is_letter_at(i + 1) && !is_digit_at(i + 1));
            bool starts_punct = (!is_ws_at(i) && !is_letter_at(i) && !is_digit_at(i));
            if (starts_sp_punct || starts_punct) {
                size_t j = starts_sp_punct ? (i + 1) : i;
                while (j < n && !is_ws_at(j) && !is_letter_at(j) && !is_digit_at(j)) {
                    if (match_contraction(j)) break;
                    j += utf8_char_len((unsigned char)text[j]);
                }
                while (j < n && (text[j] == '\r' || text[j] == '\n')) j++;
                chunks.emplace_back(text, i, j - i);
                i = j;
                continue;
            }

            // 5. Whitespace runs: \s*[\r\n]+ or \s+(?!\S) or \s+
            if (is_ws_at(i)) {
                size_t j = i;
                size_t last_nl = std::string::npos;
                while (j < n && is_ws_at(j)) {
                    if (text[j] == '\r' || text[j] == '\n') last_nl = j;
                    j++;
                }
                if (last_nl != std::string::npos) {
                    chunks.emplace_back(text, i, last_nl + 1 - i);
                    i = last_nl + 1;
                } else if (j < n && j - i > 1) {
                    // \s+(?!\S): leave last space attached to next word/punct!
                    chunks.emplace_back(text, i, (j - 1) - i);
                    i = j - 1;
                } else {
                    chunks.emplace_back(text, i, j - i);
                    i = j;
                }
                continue;
            }

            // Fallback single byte
            chunks.emplace_back(text, i, 1);
            i += 1;
        }
    }

    void bpe_encode_chunk(const std::string& raw, std::vector<int32_t>& out) const {
        if (raw.empty()) return;
        if (auto it = bpe_cache.find(raw); it != bpe_cache.end()) {
            out.insert(out.end(), it->second.begin(), it->second.end());
            return;
        }
        // Fast path: whole mapped string already in vocab
        std::string mapped;
        mapped.reserve(raw.size() * 2);
        std::vector<std::string> syms;
        syms.reserve(raw.size());
        for (unsigned char b : raw) {
            mapped += byte_to_utf8[b];
            syms.push_back(byte_to_utf8[b]);
        }
        if (auto it = piece_to_id.find(mapped); it != piece_to_id.end()) {
            std::vector<int32_t> res = {it->second};
            if (bpe_cache.size() < 200000) bpe_cache[raw] = res;
            out.push_back(it->second);
            return;
        }

        // Standard BPE lowest-rank pair merge
        while (syms.size() > 1) {
            int32_t best_rank = std::numeric_limits<int32_t>::max();
            size_t best_idx = std::string::npos;
            for (size_t i = 0; i + 1 < syms.size(); ++i) {
                std::string key;
                key.reserve(syms[i].size() + 1 + syms[i+1].size());
                key += syms[i]; key.push_back(' '); key += syms[i+1];
                auto it = merge_rank.find(key);
                if (it != merge_rank.end() && it->second < best_rank) {
                    best_rank = it->second;
                    best_idx = i;
                }
            }
            if (best_idx == std::string::npos) break;
            std::string merged = syms[best_idx] + syms[best_idx + 1];
            std::string a = syms[best_idx], b = syms[best_idx + 1];
            std::vector<std::string> next_syms;
            next_syms.reserve(syms.size());
            for (size_t i = 0; i < syms.size(); ) {
                if (i + 1 < syms.size() && syms[i] == a && syms[i+1] == b) {
                    next_syms.push_back(merged);
                    i += 2;
                } else {
                    next_syms.push_back(std::move(syms[i]));
                    i += 1;
                }
            }
            syms = std::move(next_syms);
        }

        std::vector<int32_t> res;
        res.reserve(syms.size());
        for (const auto& s : syms) {
            auto it = piece_to_id.find(s);
            if (it != piece_to_id.end()) res.push_back(it->second);
        }
        if (bpe_cache.size() < 200000) bpe_cache[raw] = res;
        out.insert(out.end(), res.begin(), res.end());
    }

    std::vector<int32_t> encode(const std::string& text, bool parse_special = true) const {
        std::vector<int32_t> out;
        if (text.empty()) return out;
        auto encode_plain = [&](const std::string& sub) {
            std::vector<std::string> chunks;
            pretokenize(sub, chunks, digit_group_max);
            for (const auto& ch : chunks) bpe_encode_chunk(ch, out);
        };
        if (!parse_special) { encode_plain(text); return out; }

        size_t pos = 0, last = 0;
        while (pos < text.size()) {
            bool matched = false;
            if (special_first_char[(unsigned char)text[pos]]) {
                for (const auto& sp : special_sorted) {
                    if (pos + sp.first.size() <= text.size() &&
                        std::memcmp(text.data() + pos, sp.first.data(), sp.first.size()) == 0) {
                        if (pos > last) encode_plain(text.substr(last, pos - last));
                        out.push_back(sp.second);
                        pos += sp.first.size();
                        last = pos;
                        matched = true;
                        break;
                    }
                }
            }
            if (!matched) pos++;
        }
        if (last < text.size()) encode_plain(text.substr(last));
        return out;
    }

    std::string decode_token(int32_t id) const {
        if (id < 0 || size_t(id) >= id_to_bytes.size()) return "";
        return id_to_bytes[id];
    }

    bool is_special(int32_t id) const {
        return id >= 0 && size_t(id) < is_special_id.size() && is_special_id[size_t(id)] != 0;
    }

    std::string decode(const std::vector<int32_t>& ids, bool skip_special = true) const {
        std::string s;
        for (int32_t id : ids) {
            if (skip_special && is_special(id)) continue;
            s += decode_token(id);
        }
        return s;
    }

    bool is_stop(int32_t id) const {
        return (id_eos >= 0 && id == id_eos) ||
               (id_eot >= 0 && id == id_eot) ||
               (id_im_end >= 0 && id == id_im_end);
    }
};

} // namespace halo
