#pragma once
// Runtime LoRA Adapter Loader (HuggingFace PEFT Safetensors + llama.cpp GGUF)
// Architecture & schema mapping inspired by Gufo (MIT License, github.com/gufo-org/gufo).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "gguf.hpp"
#include "npu/safetensors.hpp"

namespace halo {

struct LoraModule {
    std::string target;   // Canonical Helios GGUF tensor name (e.g. "blk.0.attn_q.weight")
    int rank    = 0;
    int in_dim  = 0;
    int out_dim = 0;
    float alpha = 0.0f;
    float scale = 1.0f;   // alpha / rank
    std::vector<float> A; // [rank, in_dim] row-major
    std::vector<float> B; // [out_dim, rank] row-major

    // CPU reference forward: Y[t, n] += (strength * scale) * sum_r B[n, r] * (sum_k A[r, k] * X[t, k])
    void apply_cpu(const float* X, float* Y, int T, float strength = 1.0f) const {
        if (rank <= 0 || in_dim <= 0 || out_dim <= 0) return;
        float eff = strength * scale;
        if (std::fabs(eff) < 1e-9f) return;
        std::vector<float> tmp(size_t(rank), 0.0f);
        for (int t = 0; t < T; ++t) {
            const float* xt = X + size_t(t) * size_t(in_dim);
            float* yt = Y + size_t(t) * size_t(out_dim);
            for (int r = 0; r < rank; ++r) {
                const float* ar = A.data() + size_t(r) * size_t(in_dim);
                float acc = 0.0f;
                for (int k = 0; k < in_dim; ++k) acc += ar[k] * xt[k];
                tmp[size_t(r)] = acc;
            }
            for (int n = 0; n < out_dim; ++n) {
                const float* bn = B.data() + size_t(n) * size_t(rank);
                float acc = 0.0f;
                for (int r = 0; r < rank; ++r) acc += bn[r] * tmp[size_t(r)];
                yt[n] += eff * acc;
            }
        }
    }
};

struct LoraAdapter {
    std::string name;
    std::string path;
    std::string format; // "safetensors" or "gguf"
    float default_scale = 1.0f;
    int min_rank = 0;
    int max_rank = 0;
    std::vector<LoraModule> modules;
    std::unordered_map<std::string, size_t> by_target;

    // Normalize HuggingFace PEFT / Qwen3 / Qwen4 / Kohya / GGUF module names to Helios GGUF tensor names
    static std::string normalize_target(std::string s) {
        auto strip_prefix = [&](const std::string& p) {
            if (s.rfind(p, 0) == 0) s.erase(0, p.size());
        };
        auto strip_suffix = [&](const std::string& suf) {
            if (s.size() >= suf.size() && s.compare(s.size() - suf.size(), suf.size(), suf) == 0) {
                s.erase(s.size() - suf.size());
            }
        };
        strip_prefix("base_model.model.");
        strip_prefix("model.language_model.");
        strip_prefix("language_model.");
        strip_prefix("model.");
        strip_suffix(".default");
        strip_suffix(".weight");

        // Already a GGUF name? (e.g. "blk.0.attn_q" or "output")
        if (s.rfind("blk.", 0) == 0 || s == "output" || s == "token_embd") {
            return s + ".weight";
        }
        if (s == "lm_head") return "output.weight";

        // Map HF layers.<N>.<subpath> -> blk.<N>.<gguf_name>.weight
        if (s.rfind("layers.", 0) == 0) {
            size_t dot = s.find('.', 7);
            if (dot != std::string::npos) {
                std::string idx = s.substr(7, dot - 7);
                std::string sub = s.substr(dot + 1);
                if (sub == "self_attn.q_proj") return "blk." + idx + ".attn_q.weight";
                if (sub == "self_attn.k_proj") return "blk." + idx + ".attn_k.weight";
                if (sub == "self_attn.v_proj") return "blk." + idx + ".attn_v.weight";
                if (sub == "self_attn.o_proj") return "blk." + idx + ".attn_output.weight";
                if (sub == "linear_attn.in_proj_qkv" || sub == "linear_attn.in_proj_qkvz")
                    return "blk." + idx + ".ssm_in.weight";
                if (sub == "linear_attn.in_proj_ba" || sub == "linear_attn.in_proj_b")
                    return "blk." + idx + ".ssm_ba.weight";
                if (sub == "linear_attn.out_proj") return "blk." + idx + ".ssm_out.weight";
                if (sub == "mlp.shared_expert.gate_proj" || sub == "mlp.gate_proj")
                    return "blk." + idx + ".ffn_gate_shexp.weight";
                if (sub == "mlp.shared_expert.up_proj" || sub == "mlp.up_proj")
                    return "blk." + idx + ".ffn_up_shexp.weight";
                if (sub == "mlp.shared_expert.down_proj" || sub == "mlp.down_proj")
                    return "blk." + idx + ".ffn_down_shexp.weight";
            }
        }
        return s + ".weight";
    }

    static bool decode_safetensors_f32(const halo::npu::SafetensorsTensor& t, std::vector<float>& out) {
        size_t n = t.numel();
        out.resize(n);
        if (t.dtype == "F32") {
            if (t.nbytes < n * 4) return false;
            std::memcpy(out.data(), t.data, n * 4);
            return true;
        }
        if (t.dtype == "BF16") {
            if (t.nbytes < n * 2) return false;
            const auto* p = reinterpret_cast<const uint16_t*>(t.data);
            for (size_t i = 0; i < n; ++i) out[i] = halo::npu::bf16_to_f32_scalar(p[i]);
            return true;
        }
        if (t.dtype == "F16") {
            if (t.nbytes < n * 2) return false;
            const auto* p = reinterpret_cast<const uint16_t*>(t.data);
            for (size_t i = 0; i < n; ++i) out[i] = halo::npu::f16_to_f32_scalar(p[i]);
            return true;
        }
        return false;
    }

    static bool decode_gguf_f32(const TensorView& tv, std::vector<float>& out) {
        size_t n = 1;
        for (uint32_t d = 0; d < tv.n_dims && d < 4; ++d) n *= size_t(tv.ne[d]);
        out.resize(n);
        if (tv.type == GGML_F32) {
            std::memcpy(out.data(), tv.data, n * 4);
            return true;
        }
        if (tv.type == GGML_F16) {
            const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
            for (size_t i = 0; i < n; ++i) out[i] = halo::npu::f16_to_f32_scalar(p[i]);
            return true;
        }
        if (tv.type == GGML_BF16) {
            const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
            for (size_t i = 0; i < n; ++i) out[i] = halo::npu::bf16_to_f32_scalar(p[i]);
            return true;
        }
        return false;
    }

    static bool parse_adapter_config_json(const std::filesystem::path& cfg_path, float& alpha_out, int& r_out) {
        std::ifstream ifs(cfg_path);
        if (!ifs) return false;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string text = oss.str();
        auto find_num = [&](const std::string& key, double& val) -> bool {
            std::string pat = "\"" + key + "\"";
            size_t p = text.find(pat);
            if (p == std::string::npos) return false;
            p = text.find(':', p + pat.size());
            if (p == std::string::npos) return false;
            p++;
            while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r')) p++;
            char* endptr = nullptr;
            val = std::strtod(text.c_str() + p, &endptr);
            return endptr != text.c_str() + p;
        };
        double v = 0.0;
        if (find_num("lora_alpha", v) && v > 0.0) alpha_out = float(v);
        if (find_num("r", v) && v > 0.0) r_out = int(v);
        return true;
    }

    bool load_safetensors(const std::filesystem::path& st_path, std::string* err = nullptr) {
        halo::npu::SafetensorsArchive ar;
        if (!ar.add_file(st_path.string())) {
            if (err) *err = "failed to open safetensors: " + st_path.string();
            return false;
        }
        float cfg_alpha = 0.0f;
        int cfg_r = 0;
        auto cfg_path = st_path.parent_path() / "adapter_config.json";
        if (std::filesystem::exists(cfg_path)) {
            parse_adapter_config_json(cfg_path, cfg_alpha, cfg_r);
        }

        struct Pair {
            const halo::npu::SafetensorsTensor* a = nullptr;
            const halo::npu::SafetensorsTensor* b = nullptr;
            const halo::npu::SafetensorsTensor* alpha_t = nullptr;
        };
        std::map<std::string, Pair> pairs;
        for (const auto& kv : ar.tensors) {
            const std::string& k = kv.first;
            auto match_sfx = [&](const std::string& sfx, std::string& base) -> bool {
                if (k.size() > sfx.size() && k.compare(k.size() - sfx.size(), sfx.size(), sfx) == 0) {
                    base = k.substr(0, k.size() - sfx.size());
                    return true;
                }
                return false;
            };
            std::string base;
            if (match_sfx(".lora_A.default.weight", base) || match_sfx(".lora_A.weight", base) ||
                match_sfx(".lora_down.weight", base)      || match_sfx(".lora_a", base)) {
                pairs[normalize_target(base)].a = &kv.second;
            } else if (match_sfx(".lora_B.default.weight", base) || match_sfx(".lora_B.weight", base) ||
                       match_sfx(".lora_up.weight", base)        || match_sfx(".lora_b", base)) {
                pairs[normalize_target(base)].b = &kv.second;
            } else if (match_sfx(".alpha", base)) {
                pairs[normalize_target(base)].alpha_t = &kv.second;
            }
        }

        modules.clear();
        by_target.clear();
        min_rank = 0;
        max_rank = 0;
        for (const auto& kv : pairs) {
            const auto& pr = kv.second;
            if (!pr.a || !pr.b) continue;
            if (pr.a->shape.size() != 2 || pr.b->shape.size() != 2) continue;
            int rank = int(pr.a->shape[0]);
            int in_d = int(pr.a->shape[1]);
            int out_d = int(pr.b->shape[0]);
            int rank_b = int(pr.b->shape[1]);
            if (rank <= 0 || rank != rank_b || in_d <= 0 || out_d <= 0) continue;

            LoraModule mod;
            mod.target = kv.first;
            mod.rank = rank;
            mod.in_dim = in_d;
            mod.out_dim = out_d;
            if (!decode_safetensors_f32(*pr.a, mod.A) || !decode_safetensors_f32(*pr.b, mod.B)) continue;

            float alpha = float(rank);
            if (pr.alpha_t) {
                std::vector<float> av;
                if (decode_safetensors_f32(*pr.alpha_t, av) && !av.empty() && av[0] > 0.0f) alpha = av[0];
            } else if (cfg_alpha > 0.0f) {
                alpha = cfg_alpha;
            }
            mod.alpha = alpha;
            mod.scale = alpha / float(rank);
            if (min_rank == 0 || rank < min_rank) min_rank = rank;
            if (rank > max_rank) max_rank = rank;
            by_target[mod.target] = modules.size();
            modules.push_back(std::move(mod));
        }
        format = "safetensors";
        if (modules.empty()) {
            if (err) *err = "no valid LoRA A/B pairs found in " + st_path.string();
            return false;
        }
        return true;
    }

    bool load_gguf(const std::filesystem::path& gguf_path, std::string* err = nullptr) {
        GGUFFile gf;
        try {
            gf.open(gguf_path.string(), false);
        } catch (const std::exception& ex) {
            if (err) *err = std::string("failed to open GGUF LoRA: ") + ex.what();
            return false;
        }
        float global_alpha = 0.0f;
        auto it_a = gf.kv_f64.find("adapter.lora.alpha");
        if (it_a != gf.kv_f64.end() && it_a->second > 0.0) global_alpha = float(it_a->second);

        struct Pair {
            const TensorView* a = nullptr;
            const TensorView* b = nullptr;
        };
        std::map<std::string, Pair> pairs;
        for (const auto& kv : gf.tensors) {
            const std::string& k = kv.first;
            if (k.size() > 7 && k.compare(k.size() - 7, 7, ".lora_a") == 0) {
                pairs[normalize_target(k.substr(0, k.size() - 7))].a = &kv.second;
            } else if (k.size() > 7 && k.compare(k.size() - 7, 7, ".lora_b") == 0) {
                pairs[normalize_target(k.substr(0, k.size() - 7))].b = &kv.second;
            }
        }

        modules.clear();
        by_target.clear();
        min_rank = 0;
        max_rank = 0;
        for (const auto& kv : pairs) {
            const auto& pr = kv.second;
            if (!pr.a || !pr.b) continue;
            if (pr.a->n_dims != 2 || pr.b->n_dims != 2) continue;
            // GGUF dims are column-major [ne0, ne1]:
            // lora_a has ne0 = in_dim, ne1 = rank -> row-major [rank, in_dim]
            // lora_b has ne0 = rank, ne1 = out_dim -> row-major [out_dim, rank]
            int in_d   = int(pr.a->ne[0]);
            int rank   = int(pr.a->ne[1]);
            int rank_b = int(pr.b->ne[0]);
            int out_d  = int(pr.b->ne[1]);
            if (rank <= 0 || rank != rank_b || in_d <= 0 || out_d <= 0) continue;

            LoraModule mod;
            mod.target  = kv.first;
            mod.rank    = rank;
            mod.in_dim  = in_d;
            mod.out_dim = out_d;
            if (!decode_gguf_f32(*pr.a, mod.A) || !decode_gguf_f32(*pr.b, mod.B)) continue;
            mod.alpha = (global_alpha > 0.0f) ? global_alpha : float(rank);
            mod.scale = mod.alpha / float(rank);
            if (min_rank == 0 || rank < min_rank) min_rank = rank;
            if (rank > max_rank) max_rank = rank;
            by_target[mod.target] = modules.size();
            modules.push_back(std::move(mod));
        }
        format = "gguf";
        if (modules.empty()) {
            if (err) *err = "no valid GGUF LoRA A/B pairs found in " + gguf_path.string();
            return false;
        }
        return true;
    }

    bool load(const std::string& p_in, float scale_in = 1.0f, const std::string& name_in = "", std::string* err = nullptr) {
        std::filesystem::path p(p_in);
        default_scale = scale_in;
        path = p_in;
        if (!name_in.empty()) {
            name = name_in;
        } else {
            name = p.stem().string();
            if (name == "adapter_model" && p.has_parent_path()) name = p.parent_path().filename().string();
        }
        if (std::filesystem::is_directory(p)) {
            auto st = p / "adapter_model.safetensors";
            if (std::filesystem::exists(st)) return load_safetensors(st, err);
            for (const auto& entry : std::filesystem::directory_iterator(p)) {
                auto ext = entry.path().extension().string();
                if (ext == ".safetensors") return load_safetensors(entry.path(), err);
                if (ext == ".gguf") return load_gguf(entry.path(), err);
            }
            if (err) *err = "no .safetensors or .gguf adapter found in directory " + p_in;
            return false;
        }
        std::string ext = p.extension().string();
        if (ext == ".gguf") return load_gguf(p, err);
        return load_safetensors(p, err);
    }
};

struct LoraCliSpec {
    std::string path;
    float scale = 1.0f;
    std::string name;
};

// Parse "path[:scale[:name]]" (safe against Windows-free Linux paths)
inline LoraCliSpec parse_lora_cli_spec(const std::string& raw) {
    LoraCliSpec sp;
    size_t c1 = raw.find(':');
    if (c1 == std::string::npos) {
        sp.path = raw;
        return sp;
    }
    sp.path = raw.substr(0, c1);
    size_t c2 = raw.find(':', c1 + 1);
    std::string sc_str = (c2 == std::string::npos) ? raw.substr(c1 + 1) : raw.substr(c1 + 1, c2 - c1 - 1);
    if (!sc_str.empty()) sp.scale = float(std::atof(sc_str.c_str()));
    if (c2 != std::string::npos) sp.name = raw.substr(c2 + 1);
    return sp;
}

} // namespace halo
