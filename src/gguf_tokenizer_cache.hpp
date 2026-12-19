#pragma once
// ============================================================================
// Lightweight GGUF Header-Only Tokenizer Cache (Zero GPU Weight Mapping)
// Lazily reads ONLY tokenizer metadata from a .gguf header via GGUFFile::open(..., true, false)
// so /v1/tokenize, /v1/detokenize, and /v1/messages/count_tokens return exact token IDs
// even for cold/unloaded models without triggering a model swap.
// ============================================================================
#include "gguf.hpp"
#include "tokenizer.hpp"

#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

namespace halo {

class GgufTokenizerCache {
public:
    explicit GgufTokenizerCache(size_t max_cached = 6) : max_cached_(max_cached) {}

    // Extract a .gguf path from either profile.model_path or a command string (e.g. `llama-server -m /models/foo.gguf`)
    static std::string extract_gguf_path(const std::string& model_path, const std::string& command) {
        if (!model_path.empty() && model_path.size() >= 5 &&
            model_path.compare(model_path.size() - 5, 5, ".gguf") == 0) {
            return model_path;
        }
        // Scan shell-style command tokens (preserving quoted paths with spaces) for any path ending in .gguf
        size_t pos = 0;
        while (pos < command.size()) {
            while (pos < command.size() && (command[pos] == ' ' || command[pos] == '\t')) pos++;
            if (pos >= command.size()) break;
            std::string tok;
            if (command[pos] == '"' || command[pos] == '\'') {
                char q = command[pos++];
                size_t start = pos;
                while (pos < command.size() && command[pos] != q) pos++;
                tok = command.substr(start, pos - start);
                if (pos < command.size()) pos++;
            } else {
                size_t start = pos;
                while (pos < command.size() && command[pos] != ' ' && command[pos] != '\t') pos++;
                tok = command.substr(start, pos - start);
            }
            if (tok.size() >= 5 && tok.compare(tok.size() - 5, 5, ".gguf") == 0) {
                return tok;
            }
        }
        return "";
    }

    std::shared_ptr<const Qwen4Tokenizer> get_or_load(const std::string& gguf_path) {
        if (gguf_path.empty()) return nullptr;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = map_.find(gguf_path);
            if (it != map_.end()) {
                lru_.splice(lru_.begin(), lru_, it->second.lru_it);
                return it->second.tok;
            }
        }
        // Load outside mutex so concurrent lookups don't block
        auto tok = std::make_shared<Qwen4Tokenizer>();
        try {
            GGUFFile gf;
            gf.open(gguf_path, /*load_vocab=*/true, /*map_data=*/false);
            if (gf.vocab.empty()) return nullptr;
            tok->init(gf.vocab, gf.merges, gf.token_type);
        } catch (...) {
            return nullptr;
        }

        std::lock_guard<std::mutex> lk(mu_);
        auto it = map_.find(gguf_path);
        if (it != map_.end()) {
            lru_.splice(lru_.begin(), lru_, it->second.lru_it);
            return it->second.tok;
        }
        lru_.push_front(gguf_path);
        map_[gguf_path] = Entry{tok, lru_.begin()};
        while (lru_.size() > max_cached_) {
            std::string evict = lru_.back();
            lru_.pop_back();
            map_.erase(evict);
        }
        return tok;
    }

private:
    struct Entry {
        std::shared_ptr<const Qwen4Tokenizer> tok;
        std::list<std::string>::iterator lru_it;
    };
    mutable std::mutex mu_;
    size_t max_cached_ = 6;
    std::list<std::string> lru_;
    std::unordered_map<std::string, Entry> map_;
};

} // namespace halo
