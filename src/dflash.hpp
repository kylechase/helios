#pragma once
// Native DFlash2 Parallel Block-Diffusion Speculative Drafter (shared across HIP & SYCL)
// Supports RadixArk/Qwen4-35B-A3B-Dflash2 (SGLang DFlash2DraftModel format, BF16 safetensors).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "npu/safetensors.hpp"

namespace halo {

struct DFlashConfig {
    int   hidden_size           = 2048;
    int   intermediate_size     = 6144;
    int   num_hidden_layers     = 5;
    int   num_attention_heads   = 16;
    int   num_key_value_heads   = 2;
    int   head_dim              = 128;
    int   vocab_size            = 248320;
    float rms_norm_eps          = 1e-6f;
    float rope_theta            = 10000000.0f;
    int   sliding_window        = 2048;
    bool  is_causal             = true;
    bool  rope_is_neox_style    = true;
    bool  use_gemma_norm        = false;

    // dflash_config fields
    int   block_size            = 8;
    int   mask_token_id         = 248077;
    int   conv_kernel_size      = 2;
    int   conv_group_size       = 16;
    int   selector_rank         = 256;
    int   selector_top_k        = 16;
    float output_multiplier     = 1.0f;
    float final_logit_softcap   = 0.0f; // <= 0 means disabled
    std::vector<int> target_layer_ids;  // e.g. {19, 23, 27, 31, 35}

    int conv_num_groups() const { return hidden_size / std::max(1, conv_group_size); }
    int num_context_features() const { return int(target_layer_ids.size()); }
    int num_predict() const { return std::max(0, block_size - 1); }

    // In SGLang Qwen4Exp (via Qwen3VLForConditionalGeneration::set_dflash_layers_to_capture),
    // target_layer_ids[i] taps the attention-stage input (post-PLE + post-attn_hc_mix) of
    // target layer (target_layer_ids[i] + 1).
    std::vector<int> capture_layer_ids() const {
        std::vector<int> out;
        out.reserve(target_layer_ids.size());
        for (int id : target_layer_ids) out.push_back(id + 1);
        return out;
    }

    static bool parse_json_file(const std::filesystem::path& path, DFlashConfig& cfg, std::string* err = nullptr) {
        std::ifstream ifs(path);
        if (!ifs) {
            if (err) *err = "failed to open " + path.string();
            return false;
        }
        std::ostringstream oss;
        oss << ifs.rdbuf();
        return parse_json_str(oss.str(), cfg, err);
    }

    static bool parse_json_str(const std::string& text, DFlashConfig& cfg, std::string* err = nullptr) {
        auto skip_ws = [&](size_t& p) {
            while (p < text.size() && (text[p] == ' ' || text[p] == '\t' || text[p] == '\n' || text[p] == '\r')) p++;
        };
        auto find_key_pos = [&](const std::string& scope, const std::string& key, size_t start = 0) -> size_t {
            std::string pat = "\"" + key + "\"";
            size_t p = scope.find(pat, start);
            if (p == std::string::npos) return std::string::npos;
            p = scope.find(':', p + pat.size());
            if (p == std::string::npos) return std::string::npos;
            p++;
            while (p < scope.size() && (scope[p] == ' ' || scope[p] == '\t' || scope[p] == '\n' || scope[p] == '\r')) p++;
            return p;
        };
        auto read_num = [&](const std::string& scope, const std::string& key, double& out) -> bool {
            size_t p = find_key_pos(scope, key);
            if (p == std::string::npos || p >= scope.size()) return false;
            if (scope.compare(p, 4, "null") == 0) return false;
            char* endptr = nullptr;
            out = std::strtod(scope.c_str() + p, &endptr);
            return endptr != scope.c_str() + p;
        };
        auto read_bool = [&](const std::string& scope, const std::string& key, bool& out) -> bool {
            size_t p = find_key_pos(scope, key);
            if (p == std::string::npos) return false;
            if (scope.compare(p, 4, "true") == 0)  { out = true;  return true; }
            if (scope.compare(p, 5, "false") == 0) { out = false; return true; }
            return false;
        };
        auto read_int_array = [&](const std::string& scope, const std::string& key, std::vector<int>& out) -> bool {
            size_t p = find_key_pos(scope, key);
            if (p == std::string::npos || p >= scope.size() || scope[p] != '[') return false;
            size_t end = scope.find(']', p);
            if (end == std::string::npos) return false;
            out.clear();
            const char* cur = scope.c_str() + p + 1;
            const char* lim = scope.c_str() + end;
            while (cur < lim) {
                while (cur < lim && (*cur == ' ' || *cur == '\t' || *cur == '\n' || *cur == '\r' || *cur == ',')) cur++;
                if (cur >= lim) break;
                char* nxt = nullptr;
                long v = std::strtol(cur, &nxt, 10);
                if (nxt == cur) break;
                out.push_back(int(v));
                cur = nxt;
            }
            return !out.empty();
        };

        // Extract dflash_config sub-object if present
        std::string dsub = text;
        size_t dp = find_key_pos(text, "dflash_config");
        if (dp != std::string::npos && dp < text.size() && text[dp] == '{') {
            int depth = 0;
            size_t q = dp;
            for (; q < text.size(); ++q) {
                if (text[q] == '{') depth++;
                else if (text[q] == '}') {
                    depth--;
                    if (depth == 0) { q++; break; }
                }
            }
            dsub = text.substr(dp, q - dp);
        }

        double v = 0.0;
        if (read_num(text, "hidden_size", v))         cfg.hidden_size = int(v);
        if (read_num(text, "intermediate_size", v))   cfg.intermediate_size = int(v);
        if (read_num(text, "num_hidden_layers", v))   cfg.num_hidden_layers = int(v);
        if (read_num(text, "num_attention_heads", v)) cfg.num_attention_heads = int(v);
        if (read_num(text, "num_key_value_heads", v)) cfg.num_key_value_heads = int(v);
        if (read_num(text, "head_dim", v))            cfg.head_dim = int(v);
        if (read_num(text, "vocab_size", v))          cfg.vocab_size = int(v);
        if (read_num(text, "rms_norm_eps", v))        cfg.rms_norm_eps = float(v);
        if (read_num(text, "rope_theta", v))          cfg.rope_theta = float(v);
        if (read_num(text, "sliding_window", v))      cfg.sliding_window = int(v);
        read_bool(text, "is_causal", cfg.is_causal);
        read_bool(text, "rope_is_neox_style", cfg.rope_is_neox_style);
        read_bool(text, "use_gemma_norm", cfg.use_gemma_norm);

        if (read_num(dsub, "block_size", v))              cfg.block_size = int(v);
        else if (read_num(text, "block_size", v))         cfg.block_size = int(v);
        if (read_num(dsub, "mask_token_id", v))           cfg.mask_token_id = int(v);
        if (read_num(dsub, "conv_kernel_size", v))        cfg.conv_kernel_size = int(v);
        if (read_num(dsub, "conv_group_size", v))         cfg.conv_group_size = int(v);
        if (read_num(dsub, "selector_rank", v))           cfg.selector_rank = int(v);
        if (read_num(dsub, "selector_top_k", v))          cfg.selector_top_k = int(v);
        if (read_num(dsub, "output_multiplier", v))       cfg.output_multiplier = float(v);
        if (read_num(dsub, "final_logit_softcapping", v)) cfg.final_logit_softcap = float(v);
        read_int_array(dsub, "target_layer_ids", cfg.target_layer_ids);

        if (cfg.target_layer_ids.empty()) {
            if (err) *err = "dflash_config.target_layer_ids missing or empty";
            return false;
        }
        if (cfg.block_size < 2 || cfg.block_size > 16) {
            if (err) *err = "unsupported dflash block_size=" + std::to_string(cfg.block_size);
            return false;
        }
        if (cfg.hidden_size % cfg.conv_group_size != 0) {
            if (err) *err = "hidden_size not divisible by conv_group_size";
            return false;
        }
        (void)skip_ws;
        return true;
    }
};

struct DFlashLayerHostPtrs {
    const uint16_t* input_layernorm       = nullptr; // [H]
    const uint16_t* attn_conv_base        = nullptr; // [2, taps, H]
    const uint16_t* attn_conv_proj        = nullptr; // [2*taps*G, H]
    const uint16_t* q_proj                = nullptr; // [n_heads*head_dim, H]
    const uint16_t* k_proj                = nullptr; // [n_kv*head_dim, H]
    const uint16_t* v_proj                = nullptr; // [n_kv*head_dim, H]
    const uint16_t* o_proj                = nullptr; // [H, n_heads*head_dim]
    const uint16_t* q_norm                = nullptr; // [head_dim]
    const uint16_t* k_norm                = nullptr; // [head_dim]
    const uint16_t* post_attn_layernorm   = nullptr; // [H]
    const uint16_t* mlp_conv_base         = nullptr; // [2, taps, H]
    const uint16_t* mlp_conv_proj         = nullptr; // [2*taps*G, H]
    const uint16_t* gate_proj             = nullptr; // [I, H]
    const uint16_t* up_proj               = nullptr; // [I, H]
    const uint16_t* down_proj             = nullptr; // [H, I]
};

struct DFlashCheckpoint {
    DFlashConfig cfg;
    halo::npu::SafetensorsArchive st;
    std::string dir_path;

    const uint16_t* fc_weight             = nullptr; // [H, num_ctx * H]
    const uint16_t* hidden_norm           = nullptr; // [H]
    const uint16_t* final_norm            = nullptr; // [H]
    const uint16_t* sel_hidden_proj       = nullptr; // [rank, H]
    const uint16_t* sel_pred_codebook     = nullptr; // [V, rank] (kept in host RAM!)
    const uint16_t* sel_succ_codebook     = nullptr; // [V, rank] (kept in host RAM!)
    std::vector<DFlashLayerHostPtrs> layers;

    static const uint16_t* require_bf16(const halo::npu::SafetensorsArchive& sf,
                                        const std::string& name,
                                        const std::vector<int64_t>& shape) {
        auto it = sf.tensors.find(name);
        if (it == sf.tensors.end()) throw std::runtime_error("DFlash2 missing tensor: " + name);
        const auto* t = &it->second;
        if (t->dtype != "BF16") throw std::runtime_error("DFlash2 tensor " + name + " expected BF16, got " + t->dtype);
        if (t->shape.size() != shape.size()) {
            throw std::runtime_error("DFlash2 tensor " + name + " rank mismatch");
        }
        for (size_t i = 0; i < shape.size(); ++i) {
            if (t->shape[i] != shape[i]) {
                throw std::runtime_error("DFlash2 tensor " + name + " shape mismatch at dim " + std::to_string(i));
            }
        }
        return reinterpret_cast<const uint16_t*>(t->data);
    }

    void open(const std::string& dir) {
        dir_path = dir;
        std::filesystem::path base(dir);
        std::filesystem::path cfg_p = base / "config.json";
        std::filesystem::path st_p  = base / "model.safetensors";
        std::string err;
        if (!DFlashConfig::parse_json_file(cfg_p, cfg, &err)) {
            throw std::runtime_error("DFlash2 config error: " + err);
        }
        if (!st.add_file(st_p.string())) {
            throw std::runtime_error("DFlash2 safetensors open error: " + st_p.string());
        }

        const int64_t H   = cfg.hidden_size;
        const int64_t I   = cfg.intermediate_size;
        const int64_t Q   = int64_t(cfg.num_attention_heads) * cfg.head_dim;
        const int64_t KV  = int64_t(cfg.num_key_value_heads) * cfg.head_dim;
        const int64_t HD  = cfg.head_dim;
        const int64_t T   = cfg.conv_kernel_size;
        const int64_t G   = cfg.conv_num_groups();
        const int64_t NC  = 2 * T * G;
        const int64_t R   = cfg.selector_rank;
        const int64_t V   = cfg.vocab_size;
        const int64_t CF  = int64_t(cfg.num_context_features()) * H;

        fc_weight         = require_bf16(st, "fc.weight", {H, CF});
        hidden_norm       = require_bf16(st, "hidden_norm.weight", {H});
        final_norm        = require_bf16(st, "norm.weight", {H});
        sel_hidden_proj   = require_bf16(st, "candidate_selector.hidden_projection.weight", {R, H});
        sel_pred_codebook = require_bf16(st, "candidate_selector.predecessor_codebook", {V, R});
        sel_succ_codebook = require_bf16(st, "candidate_selector.successor_codebook", {V, R});

        layers.resize(cfg.num_hidden_layers);
        for (int l = 0; l < cfg.num_hidden_layers; ++l) {
            std::string p = "layers." + std::to_string(l) + ".";
            auto& L = layers[l];
            L.input_layernorm     = require_bf16(st, p + "input_layernorm.weight", {H});
            L.attn_conv_base      = require_bf16(st, p + "attention_conv.base_kernel", {2, T, H});
            L.attn_conv_proj      = require_bf16(st, p + "attention_conv.kernel_projection.weight", {NC, H});
            L.q_proj              = require_bf16(st, p + "self_attn.q_proj.weight", {Q, H});
            L.k_proj              = require_bf16(st, p + "self_attn.k_proj.weight", {KV, H});
            L.v_proj              = require_bf16(st, p + "self_attn.v_proj.weight", {KV, H});
            L.o_proj              = require_bf16(st, p + "self_attn.o_proj.weight", {H, Q});
            L.q_norm              = require_bf16(st, p + "self_attn.q_norm.weight", {HD});
            L.k_norm              = require_bf16(st, p + "self_attn.k_norm.weight", {HD});
            L.post_attn_layernorm = require_bf16(st, p + "post_attention_layernorm.weight", {H});
            L.mlp_conv_base       = require_bf16(st, p + "mlp_conv.base_kernel", {2, T, H});
            L.mlp_conv_proj       = require_bf16(st, p + "mlp_conv.kernel_projection.weight", {NC, H});
            L.gate_proj           = require_bf16(st, p + "mlp.gate_proj.weight", {I, H});
            L.up_proj             = require_bf16(st, p + "mlp.up_proj.weight", {I, H});
            L.down_proj           = require_bf16(st, p + "mlp.down_proj.weight", {H, I});
        }
    }

    static std::vector<float> bf16_to_f32_vec(const uint16_t* src, size_t n) {
        std::vector<float> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = halo::npu::bf16_to_f32_scalar(src[i]);
        return out;
    }

    // Exact FP32 DFlash2 CandidateSelector path walk (matches SGLang CandidateSelector.build_lattice + sample_path).
    // Computes only the realized predecessor row per slot (16x less work than full KxK lattice, bit-identical path & q_probs!).
    //   cand_ids:     [n_slots * cand_stride] (first K entries per slot are top-K token IDs)
    //   unary_logits: [n_slots * cand_stride] (raw FP32 logits from lm_head)
    //   proj_h:       [n_slots * rank]        (FP32 hidden[1..n_slots] @ hidden_projection.weight^T)
    //   draft_out:    [n_slots]               selected draft token IDs
    //   q_probs_out:  [n_slots][32]           exact proposal distribution over q_ids_out (for lossless rejection sampling)
    //   q_ids_out:    [n_slots][32]           candidate token IDs (K entries per slot)
    //   q_K_out:      [n_slots]               K per slot
    void select_candidates_cpu(
        int32_t anchor_tok, int n_slots,
        const int32_t* cand_ids, const float* unary_logits, int cand_stride,
        const float* proj_h,
        float temperature, std::mt19937_64& rng,
        int32_t* draft_out,
        float q_probs_out[][32], int32_t q_ids_out[][32], int q_K_out[],
        float* conf_out = nullptr) const
    {
        const int K = std::min(cfg.selector_top_k, 32);
        const int R = cfg.selector_rank;
        const int V = cfg.vocab_size;
        const bool greedy = (temperature <= 0.0f);
        const float inv_temp = greedy ? 1.0f : (1.0f / temperature);
        std::uniform_real_distribution<float> udist(0.0f, 1.0f);

        std::vector<float> pred_mul(static_cast<size_t>(R));
        float scores[32];
        float probs[32];

        int32_t prev_tok = anchor_tok;
        for (int e = 0; e < n_slots; ++e) {
            const int32_t* cids = cand_ids + size_t(e) * cand_stride;
            const float*   ulog = unary_logits + size_t(e) * cand_stride;
            const float*   ph   = proj_h + size_t(e) * R;

            int32_t ptok = (prev_tok >= 0 && prev_tok < V) ? prev_tok : 0;
            const uint16_t* p_row = sel_pred_codebook + size_t(ptok) * R;
            for (int r = 0; r < R; ++r) {
                pred_mul[r] = halo::npu::bf16_to_f32_scalar(p_row[r]) * ph[r];
            }

            float max_s = -1e30f;
            int best_c = 0;
            for (int c = 0; c < K; ++c) {
                int32_t cid = cids[c];
                float u = ulog[c];
                if (cfg.output_multiplier != 1.0f) u *= cfg.output_multiplier;
                if (cfg.final_logit_softcap > 0.0f) {
                    u = std::tanh(u / cfg.final_logit_softcap) * cfg.final_logit_softcap;
                }
                int32_t ctok = (cid >= 0 && cid < V) ? cid : 0;
                const uint16_t* s_row = sel_succ_codebook + size_t(ctok) * R;
                float dot = 0.0f;
                for (int r = 0; r < R; ++r) {
                    dot += pred_mul[r] * halo::npu::bf16_to_f32_scalar(s_row[r]);
                }
                float sc = u + dot;
                scores[c] = sc;
                if (sc > max_s) { max_s = sc; best_c = c; }
            }

            int chosen_c = best_c;
            if (greedy) {
                if (conf_out) {
                    float sum_e = 0.0f;
                    for (int c = 0; c < K; ++c) sum_e += std::exp(scores[c] - max_s);
                    conf_out[e] = (sum_e > 0.0f) ? (1.0f / sum_e) : 0.0f;
                }
                if (q_probs_out && q_ids_out && q_K_out) {
                    q_K_out[e] = K;
                    for (int c = 0; c < K; ++c) {
                        q_ids_out[e][c] = cids[c];
                        q_probs_out[e][c] = (c == chosen_c) ? 1.0f : 0.0f;
                    }
                }
            } else {
                float sum_e = 0.0f;
                for (int c = 0; c < K; ++c) {
                    float ex = std::exp((scores[c] - max_s) * inv_temp);
                    probs[c] = ex;
                    sum_e += ex;
                }
                float inv_s = (sum_e > 0.0f) ? (1.0f / sum_e) : (1.0f / float(K));
                for (int c = 0; c < K; ++c) probs[c] *= inv_s;

                float u = udist(rng);
                float cdf = 0.0f;
                chosen_c = K - 1;
                for (int c = 0; c < K; ++c) {
                    cdf += probs[c];
                    if (u < cdf) { chosen_c = c; break; }
                }
                if (conf_out) conf_out[e] = probs[chosen_c];
                if (q_probs_out && q_ids_out && q_K_out) {
                    q_K_out[e] = K;
                    for (int c = 0; c < K; ++c) {
                        q_ids_out[e][c] = cids[c];
                        q_probs_out[e][c] = probs[c];
                    }
                }
            }

            int32_t chosen_tok = cids[chosen_c];
            draft_out[e] = chosen_tok;
            prev_tok = chosen_tok;
        }
    }

    // CPU reference grouped dynamic conv (for unit testing GPU kernels).
    // side=0: reads coeff[t, j * G + g], base[0, j, c], writes y[t, c]
    // side=1: reads coeff[t, (taps + j) * G + g], base[1, j, c], writes y[t, c]
    static void grouped_conv_cpu(
        const float* x, const float* coeff, const float* base,
        float* y, int M, int H, int taps, int G, int side)
    {
        const int GS = H / G;
        const int NC = 2 * taps * G;
        const int side_off_c = side * taps * G;
        const int side_off_b = side * taps * H;
        for (int t = 0; t < M; ++t) {
            for (int g = 0; g < G; ++g) {
                for (int s = 0; s < GS; ++s) {
                    int c = g * GS + s;
                    float acc = 0.0f;
                    for (int j = 0; j < taps; ++j) {
                        if (t < j) continue;
                        float d = coeff[size_t(t) * NC + side_off_c + j * G + g];
                        float b = base[size_t(side_off_b) + size_t(j) * H + c];
                        acc += (b + d) * x[size_t(t - j) * H + c];
                    }
                    y[size_t(t) * H + c] = acc;
                }
            }
        }
    }
};

} // namespace halo
