#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "../gguf.hpp"
#include "../tokenizer.hpp"
#include "model_qwen3.hpp"
#include "npu_device.hpp"
#include "npu_pool.hpp"
#include "xdna_engine.hpp"

namespace halo::npu {

// ============================================================================
// Shared Qwen3.5 Hybrid Architecture (decider-0.8b & qwen3.5-2b)
// 24 layers: 3:1 Gated DeltaNet (linear_attention) + Gated Full Attention
//
// Optimizations:
//  1. Shared pipelined 1024x1024 XDNA2 engine (decider-0.8b 3584->4096 padded:
//     4x fewer XRT launches + 8-slot async overlap -> ~85-110 ms!)
//  2. Persistent 16-core Zen 5 AVX-512 thread pool for Conv1D, 16-head GDN,
//     full gated attention, and zero-spawn T=1 decode!
//  3. Q4_0 (4.5 bpw) AVX-512 decode GEMV for qwen3.5-2b including lm_head
//     (cuts decode memory traffic 3.8x: ~4 GB -> ~1.05 GB/tok -> 45-70+ tok/s!)
// ============================================================================
struct Qwen35Config {
    int n_layers     = 24;
    int d_model      = 1024;
    int ffn_dim      = 3584;
    int n_q_heads    = 8;
    int n_kv_heads   = 2;
    int head_dim     = 256;
    int rope_dim     = 64;
    int full_attn_interval = 4;
    int ssm_conv_k   = 4;
    int ssm_heads    = 16;
    int ssm_head_dim = 128;
    int vocab_size   = 248320;
    int max_seq      = 16384;
    float rms_eps    = 1e-6f;
    float rope_theta = 10000000.0f;
};

struct Qwen35LayerWeights {
    bool is_full_attn = false;
    std::vector<float> attn_norm;
    std::vector<float> post_attn_norm;

    // GDN linear_attention weights
    std::vector<uint16_t> w_qkv, w_gate, w_alpha, w_beta, w_ssm_out;
    std::vector<float> conv1d_w, ssm_a, ssm_dt_bias, ssm_norm;
    std::vector<float> conv_w0, conv_w1, conv_w2, conv_w3; // transposed [qkv_dim] for AVX-512 Conv1D

    // Full gated attention weights
    std::vector<uint16_t> wq, wk, wv, wo;
    std::vector<float> q_norm, k_norm;

    // FFN SwiGLU weights
    std::vector<uint16_t> w_ffn_gate, w_ffn_up, w_ffn_down;

    // Fast Q4_0 AVX-512 decode matrices (populated for chat models like qwen3.5-2b)
    Q4DecodeMatrix q4_qkv, q4_gate, q4_ssm_out;
    Q4DecodeMatrix q4_wq, q4_wk, q4_wv, q4_wo;
    Q4DecodeMatrix q4_ffn_gate, q4_ffn_up, q4_ffn_down;

#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
    std::unique_ptr<Xdna1024Engine::PinnedMatrix> p_qkv, p_gate, p_ssm_out;
    std::unique_ptr<Xdna1024Engine::PinnedMatrix> p_wq, p_wk, p_wv, p_wo;
    std::unique_ptr<Xdna1024Engine::PinnedMatrix> p_ffn_gate, p_ffn_up, p_ffn_down;
#endif
};

struct Qwen35State {
    int pos = 0;
    std::vector<std::vector<float>> conv_buf;
    std::vector<std::vector<float>> ssm_s;
    std::vector<std::vector<float>> k_cache;
    std::vector<std::vector<float>> v_cache;

    void reset(const Qwen35Config& cfg) {
        pos = 0;
        conv_buf.assign(size_t(cfg.n_layers), {});
        ssm_s.assign(size_t(cfg.n_layers), {});
        k_cache.assign(size_t(cfg.n_layers), {});
        v_cache.assign(size_t(cfg.n_layers), {});
        int inner = cfg.ssm_heads * cfg.ssm_head_dim;
        int qkv_dim = inner * 3;
        for (int l = 0; l < cfg.n_layers; ++l) {
            bool is_full = (((l + 1) % cfg.full_attn_interval) == 0);
            if (!is_full) {
                conv_buf[size_t(l)].assign(size_t(cfg.ssm_conv_k - 1) * qkv_dim, 0.0f);
                ssm_s[size_t(l)].assign(size_t(cfg.ssm_heads) * cfg.ssm_head_dim * cfg.ssm_head_dim, 0.0f);
            }
        }
    }
};

struct Qwen35NpuModel {
    Qwen35Config cfg;
    halo::Qwen4Tokenizer tokenizer;
    std::vector<uint16_t> tok_embd;
    std::vector<uint16_t> lm_head;
    Q4DecodeMatrix q4_lm_head; // Fast 4.5-bpw AVX-512 LM head for T=1 decode (~285 MB vs 1017 MB BF16!)
    std::vector<float> output_norm;
    std::vector<Qwen35LayerWeights> layers;
    std::vector<float> rope_cos, rope_sin; // Precomputed [max_seq * (rope_dim/2)]
    Xdna1024Engine owned_engine;
    Xdna1024Engine* xdna = &owned_engine;
    int npu_min_m = 4;
    bool loaded = false;
    bool is_decider = false;
    bool use_q4_decode = false;
    float decider_temperature = 1.03f;
    std::string model_path;

    std::vector<std::string> label_names;
    std::vector<int32_t> label_ids;

    void init_label_table() {
        label_names.clear();
        label_ids.clear();
        std::string U = "ABCDEFGHIJKLMNOPQRSTUVWXYZ";
        std::vector<std::string> cands;
        for (char c : U) cands.emplace_back(1, c);
        for (char a : U) for (char b : U) cands.push_back(std::string() + a + b);
        for (const auto& s : cands) {
            auto ids = tokenizer.encode(s, false);
            if (ids.size() == 1) {
                label_names.push_back(s);
                label_ids.push_back(ids[0]);
                if (label_ids.size() == 255) break;
            }
        }
    }

    bool load_gguf(const std::string& path, bool decider, Xdna1024Engine* shared_eng) {
        model_path = path;
        is_decider = decider;
        use_q4_decode = !decider;
        if (shared_eng) xdna = shared_eng;
        try {
            halo::GGUFFile gf;
            gf.open(path, true);
            auto get_i = [&](const char* k, int def) {
                auto it = gf.kv_i64.find(k);
                return (it != gf.kv_i64.end()) ? int(it->second) : def;
            };
            auto get_f = [&](const char* k, float def) {
                auto it = gf.kv_f64.find(k);
                return (it != gf.kv_f64.end()) ? float(it->second) : def;
            };

            cfg.n_layers           = get_i("qwen35.block_count", 24);
            cfg.d_model            = get_i("qwen35.embedding_length", 1024);
            cfg.ffn_dim            = get_i("qwen35.feed_forward_length", 3584);
            cfg.n_q_heads          = get_i("qwen35.attention.head_count", 8);
            cfg.n_kv_heads         = get_i("qwen35.attention.head_count_kv", 2);
            cfg.head_dim           = get_i("qwen35.attention.key_length", 256);
            cfg.rope_dim           = get_i("qwen35.rope.dimension_count", 64);
            cfg.full_attn_interval = get_i("qwen35.full_attention_interval", 4);
            cfg.ssm_conv_k         = get_i("qwen35.ssm.conv_kernel", 4);
            cfg.ssm_head_dim       = get_i("qwen35.ssm.state_size", 128);
            cfg.ssm_heads          = get_i("qwen35.ssm.group_count", 16);
            cfg.rms_eps            = get_f("qwen35.attention.layer_norm_rms_epsilon", 1e-6f);
            cfg.rope_theta         = get_f("qwen35.rope.freq_base", 10000000.0f);

            tokenizer.init(gf.vocab, gf.merges, gf.token_type);
            cfg.vocab_size = int(gf.vocab.size());
            if (is_decider) init_label_table();

            tok_embd = Qwen3NpuModel::read_tensor_bf16(gf.get("token_embd.weight"));
            output_norm = Qwen3NpuModel::read_tensor_f32(gf.get("output_norm.weight"));
            if (gf.tensors.count("output.weight")) {
                lm_head = Qwen3NpuModel::read_tensor_bf16(gf.get("output.weight"));
            }
            if (use_q4_decode) {
                const auto& head_src = lm_head.empty() ? tok_embd : lm_head;
                q4_lm_head.pack_from_bf16(head_src, cfg.vocab_size, cfg.d_model);
            }

            const int inner = cfg.ssm_heads * cfg.ssm_head_dim;
            const int qkv_dim = inner * 3;
            const int Q_full = cfg.n_q_heads * cfg.head_dim * 2;
            const int KV_dim = cfg.n_kv_heads * cfg.head_dim;
            const int Q_dim = cfg.n_q_heads * cfg.head_dim;

            layers.resize(size_t(cfg.n_layers));
            for (int l = 0; l < cfg.n_layers; ++l) {
                std::string p = "blk." + std::to_string(l) + ".";
                auto& lw = layers[size_t(l)];
                lw.is_full_attn = (((l + 1) % cfg.full_attn_interval) == 0);
                lw.attn_norm = Qwen3NpuModel::read_tensor_f32(gf.get(p + "attn_norm.weight"));
                lw.post_attn_norm = Qwen3NpuModel::read_tensor_f32(gf.get(p + "post_attention_norm.weight"));

                if (!lw.is_full_attn) {
                    lw.w_qkv       = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "attn_qkv.weight"));
                    lw.w_gate      = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "attn_gate.weight"));
                    lw.w_alpha     = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "ssm_alpha.weight"));
                    lw.w_beta      = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "ssm_beta.weight"));
                    lw.w_ssm_out   = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "ssm_out.weight"));
                    lw.conv1d_w    = Qwen3NpuModel::read_tensor_f32(gf.get(p + "ssm_conv1d.weight"));
                    lw.conv_w0.resize(static_cast<size_t>(qkv_dim));
                    lw.conv_w1.resize(static_cast<size_t>(qkv_dim));
                    lw.conv_w2.resize(static_cast<size_t>(qkv_dim));
                    lw.conv_w3.resize(static_cast<size_t>(qkv_dim));
                    for (int c = 0; c < qkv_dim; ++c) {
                        lw.conv_w0[size_t(c)] = lw.conv1d_w[size_t(c) * 4 + 0];
                        lw.conv_w1[size_t(c)] = lw.conv1d_w[size_t(c) * 4 + 1];
                        lw.conv_w2[size_t(c)] = lw.conv1d_w[size_t(c) * 4 + 2];
                        lw.conv_w3[size_t(c)] = lw.conv1d_w[size_t(c) * 4 + 3];
                    }
                    lw.ssm_a       = Qwen3NpuModel::read_tensor_f32(gf.get(p + "ssm_a"));
                    lw.ssm_dt_bias = Qwen3NpuModel::read_tensor_f32(gf.get(p + "ssm_dt.bias"));
                    lw.ssm_norm    = Qwen3NpuModel::read_tensor_f32(gf.get(p + "ssm_norm.weight"));
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                    lw.p_qkv     = xdna->pin_weight_padded(lw.w_qkv, qkv_dim, cfg.d_model);
                    lw.p_gate    = xdna->pin_weight_padded(lw.w_gate, inner, cfg.d_model);
                    lw.p_ssm_out = xdna->pin_weight_padded(lw.w_ssm_out, cfg.d_model, inner);
#endif
                    if (use_q4_decode) {
                        lw.q4_qkv.pack_from_bf16(lw.w_qkv, qkv_dim, cfg.d_model);
                        lw.q4_gate.pack_from_bf16(lw.w_gate, inner, cfg.d_model);
                        lw.q4_ssm_out.pack_from_bf16(lw.w_ssm_out, cfg.d_model, inner);
                        lw.w_qkv.clear(); lw.w_qkv.shrink_to_fit();
                        lw.w_gate.clear(); lw.w_gate.shrink_to_fit();
                        lw.w_ssm_out.clear(); lw.w_ssm_out.shrink_to_fit();
                    }
                } else {
                    lw.wq = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "attn_q.weight"));
                    lw.wk = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "attn_k.weight"));
                    lw.wv = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "attn_v.weight"));
                    lw.wo = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "attn_output.weight"));
                    lw.q_norm = Qwen3NpuModel::read_tensor_f32(gf.get(p + "attn_q_norm.weight"));
                    lw.k_norm = Qwen3NpuModel::read_tensor_f32(gf.get(p + "attn_k_norm.weight"));
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                    lw.p_wq = xdna->pin_weight_padded(lw.wq, Q_full, cfg.d_model);
                    lw.p_wk = xdna->pin_weight_padded(lw.wk, KV_dim, cfg.d_model);
                    lw.p_wv = xdna->pin_weight_padded(lw.wv, KV_dim, cfg.d_model);
                    lw.p_wo = xdna->pin_weight_padded(lw.wo, cfg.d_model, Q_dim);
#endif
                    if (use_q4_decode) {
                        lw.q4_wq.pack_from_bf16(lw.wq, Q_full, cfg.d_model);
                        lw.q4_wk.pack_from_bf16(lw.wk, KV_dim, cfg.d_model);
                        lw.q4_wv.pack_from_bf16(lw.wv, KV_dim, cfg.d_model);
                        lw.q4_wo.pack_from_bf16(lw.wo, cfg.d_model, Q_dim);
                        lw.wq.clear(); lw.wq.shrink_to_fit();
                        lw.wk.clear(); lw.wk.shrink_to_fit();
                        lw.wv.clear(); lw.wv.shrink_to_fit();
                        lw.wo.clear(); lw.wo.shrink_to_fit();
                    }
                }

                lw.w_ffn_gate = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "ffn_gate.weight"));
                lw.w_ffn_up   = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "ffn_up.weight"));
                lw.w_ffn_down = Qwen3NpuModel::read_tensor_bf16(gf.get(p + "ffn_down.weight"));
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                lw.p_ffn_gate = xdna->pin_weight_padded(lw.w_ffn_gate, cfg.ffn_dim, cfg.d_model);
                lw.p_ffn_up   = xdna->pin_weight_padded(lw.w_ffn_up,   cfg.ffn_dim, cfg.d_model);
                lw.p_ffn_down = xdna->pin_weight_padded(lw.w_ffn_down, cfg.d_model, cfg.ffn_dim);
#endif
                if (use_q4_decode) {
                    lw.q4_ffn_gate.pack_from_bf16(lw.w_ffn_gate, cfg.ffn_dim, cfg.d_model);
                    lw.q4_ffn_up.pack_from_bf16(lw.w_ffn_up, cfg.ffn_dim, cfg.d_model);
                    lw.q4_ffn_down.pack_from_bf16(lw.w_ffn_down, cfg.d_model, cfg.ffn_dim);
                    lw.w_ffn_gate.clear(); lw.w_ffn_gate.shrink_to_fit();
                    lw.w_ffn_up.clear();   lw.w_ffn_up.shrink_to_fit();
                    lw.w_ffn_down.clear(); lw.w_ffn_down.shrink_to_fit();
                }
            }

            init_rope_table();
            loaded = true;
            fprintf(stderr, "[helios-npu] Loaded Qwen3.5 %s (%dL, d=%d, ffn=%d, q4_dec=%s, vocab=%d) from %s\n",
                    is_decider ? "decider-0.8b" : "qwen3.5-2b", cfg.n_layers, cfg.d_model,
                    cfg.ffn_dim, use_q4_decode ? "yes" : "no", cfg.vocab_size, path.c_str());
            return true;
        } catch (const std::exception& e) {
            fprintf(stderr, "[helios-npu] Failed to load Qwen3.5 GGUF %s: %s\n", path.c_str(), e.what());
            loaded = false;
            return false;
        }
    }

    static inline float silu(float x) { return x / (1.0f + std::exp(-x)); }
    static inline float sigmoid(float x) { return 1.0f / (1.0f + std::exp(-x)); }
    static inline float softplus(float x) { return (x > 20.0f) ? x : std::log1p(std::exp(x)); }

    static void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
        float ss = dot_f32_simd(x, x, n);
        float inv = 1.0f / std::sqrt(ss / float(n) + eps);
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    void init_rope_table() {
        int half = cfg.rope_dim / 2;
        rope_cos.resize(size_t(cfg.max_seq) * half);
        rope_sin.resize(size_t(cfg.max_seq) * half);
        std::vector<float> inv_freq(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) {
            inv_freq[size_t(i)] = std::pow(cfg.rope_theta, -2.0f * float(i) / float(cfg.rope_dim));
        }
        for (int pos = 0; pos < cfg.max_seq; ++pos) {
            float* rc = rope_cos.data() + size_t(pos) * half;
            float* rs = rope_sin.data() + size_t(pos) * half;
            for (int i = 0; i < half; ++i) {
                float ang = float(pos) * inv_freq[size_t(i)];
                rc[i] = std::cos(ang);
                rs[i] = std::sin(ang);
            }
        }
    }

    inline void apply_partial_rope_fast(float* v, int pos) const {
        int half = cfg.rope_dim / 2;
        int p = std::min(pos, cfg.max_seq - 1);
        const float* rc = rope_cos.data() + size_t(p) * half;
        const float* rs = rope_sin.data() + size_t(p) * half;
        for (int i = 0; i < half; ++i) {
            float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * rc[i] - x1 * rs[i];
            v[i + half] = x0 * rs[i] + x1 * rc[i];
        }
    }

    void linear_proj(const float* A, int T, int K, int N,
                     const std::vector<uint16_t>& w_bf16,
                     const Q4DecodeMatrix& w_q4,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                     Xdna1024Engine::PinnedMatrix* pm,
#endif
                     float* C) {
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        if (T >= npu_min_m && pm && xdna->gemm_pipelined(A, pm, C, T, K)) return;
#endif
        if (T == 1 && use_q4_decode && w_q4.rows == N) {
            xdna->cpu_dispatches++;
            w_q4.gemv(A, C);
            return;
        }
        if (use_q4_decode && w_q4.rows == N) {
            xdna->cpu_dispatches++;
            for (int t = 0; t < T; ++t) w_q4.gemv(A + size_t(t) * K, C + size_t(t) * N);
            return;
        }
        xdna->gemm_cpu(A, w_bf16.data(), C, T, K, N);
    }

    std::vector<float> forward_tokens(const std::vector<int32_t>& tokens, Qwen35State& st) {
        const int T = int(tokens.size());
        const int D = cfg.d_model;
        const int F = cfg.ffn_dim;
        const int H = cfg.ssm_heads;
        const int SD = cfg.ssm_head_dim;
        const int inner = H * SD;
        const int qkv_dim = inner * 3;
        const int Q_dim = cfg.n_q_heads * cfg.head_dim;
        const int Q_full = Q_dim * 2;
        const int KV_dim = cfg.n_kv_heads * cfg.head_dim;
        const int gqa = cfg.n_q_heads / cfg.n_kv_heads;
        const int pos0 = st.pos;
        const float q_gdn_scale = 1.0f / std::sqrt(float(SD));
        const float attn_scale = 1.0f / std::sqrt(float(cfg.head_dim));
        auto& pool = NpuThreadPool::global();

        std::vector<float> x(size_t(T) * D);
        for (int t = 0; t < T; ++t) {
            int32_t tid = std::clamp(tokens[size_t(t)], 0, cfg.vocab_size - 1);
            bf16_to_fp32_vec(tok_embd.data() + size_t(tid) * D, x.data() + size_t(t) * D, D, false);
        }

        std::vector<float> xn(size_t(T) * D);
        std::vector<float> qkv(size_t(T) * qkv_dim);
        std::vector<float> qkv_conv(size_t(T) * qkv_dim);
        std::vector<float> z_gate(size_t(T) * inner);
        std::vector<float> alpha(size_t(T) * H);
        std::vector<float> beta(size_t(T) * H);
        std::vector<float> gdn_y(size_t(T) * inner);
        std::vector<float> q_full(size_t(T) * Q_full);
        std::vector<float> k_new(size_t(T) * KV_dim);
        std::vector<float> v_new(size_t(T) * KV_dim);
        std::vector<float> attn_out(size_t(T) * Q_dim);
        std::vector<float> proj(size_t(T) * D);
        std::vector<float> gate(size_t(T) * F);
        std::vector<float> up(size_t(T) * F);

        const bool prof = (xdna && xdna->profile_enabled && T > 1);
        if (prof) xdna->reset_profile();
        double t_gemm = 0, t_ab = 0, t_conv = 0, t_gdn = 0, t_attn = 0, t_misc = 0;
        auto t_start = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto ms_since = [](std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = layers[size_t(l)];
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            if (T >= 16) {
                pool.parallel_for(T, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        rms_norm(x.data() + size_t(t) * D, lw.attn_norm.data(), xn.data() + size_t(t) * D, D, cfg.rms_eps);
                    }
                });
            } else {
                for (int t = 0; t < T; ++t) {
                    rms_norm(x.data() + size_t(t) * D, lw.attn_norm.data(), xn.data() + size_t(t) * D, D, cfg.rms_eps);
                }
            }
            if (prof) { t_misc += ms_since(t0); t0 = std::chrono::steady_clock::now(); }

            if (!lw.is_full_attn) {
                // --- Gated DeltaNet ---
                bool npu_ok = false;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                if (T >= npu_min_m && lw.p_qkv && lw.p_gate) {
                    npu_ok = xdna->gemm_pipelined_multi(xn.data(), T, D,
                        {{lw.p_qkv.get(), qkv.data()}, {lw.p_gate.get(), z_gate.data()}});
                }
#endif
                if (!npu_ok) {
                    linear_proj(xn.data(), T, D, qkv_dim, lw.w_qkv, lw.q4_qkv,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                                nullptr,
#endif
                                qkv.data());
                    linear_proj(xn.data(), T, D, inner, lw.w_gate, lw.q4_gate,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                                nullptr,
#endif
                                z_gate.data());
                }
                if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
                xdna->gemm_cpu(xn.data(), lw.w_alpha.data(), alpha.data(), T, D, H);
                xdna->gemm_cpu(xn.data(), lw.w_beta.data(),  beta.data(),  T, D, H);
                if (prof) { t_ab += ms_since(t0); t0 = std::chrono::steady_clock::now(); }

                // Cache-contiguous AVX-512 Causal Depthwise Conv1D (k=4) + SiLU (parallel over t!)
                auto& cbuf = st.conv_buf[size_t(l)];
                const int Kconv = cfg.ssm_conv_k;
                const float* w0p = lw.conv_w0.data();
                const float* w1p = lw.conv_w1.data();
                const float* w2p = lw.conv_w2.data();
                const float* w3p = lw.conv_w3.data();
                auto conv_row_simd = [&](const float* r0, const float* r1, const float* r2, const float* r3, float* dst) {
#if defined(__AVX512F__)
                    const __m512 one = _mm512_set1_ps(1.0f);
                    const __m512 zero = _mm512_setzero_ps();
                    int c = 0;
                    for (; c + 15 < qkv_dim; c += 16) {
                        __m512 s = _mm512_mul_ps(_mm512_loadu_ps(r0 + c), _mm512_loadu_ps(w0p + c));
                        s = _mm512_fmadd_ps(_mm512_loadu_ps(r1 + c), _mm512_loadu_ps(w1p + c), s);
                        s = _mm512_fmadd_ps(_mm512_loadu_ps(r2 + c), _mm512_loadu_ps(w2p + c), s);
                        s = _mm512_fmadd_ps(_mm512_loadu_ps(r3 + c), _mm512_loadu_ps(w3p + c), s);
                        __m512 e = fast_exp_avx512(_mm512_sub_ps(zero, s));
                        _mm512_storeu_ps(dst + c, _mm512_div_ps(s, _mm512_add_ps(one, e)));
                    }
                    for (; c < qkv_dim; ++c) {
                        dst[c] = silu(r0[c] * w0p[c] + r1[c] * w1p[c] + r2[c] * w2p[c] + r3[c] * w3p[c]);
                    }
#else
                    for (int c = 0; c < qkv_dim; ++c) {
                        dst[c] = silu(r0[c] * w0p[c] + r1[c] * w1p[c] + r2[c] * w2p[c] + r3[c] * w3p[c]);
                    }
#endif
                };
                if (T == 1) {
                    const float* cur_in = qkv.data();
                    conv_row_simd(cbuf.data(), cbuf.data() + qkv_dim, cbuf.data() + 2 * qkv_dim, cur_in, qkv_conv.data());
                    std::memmove(cbuf.data(), cbuf.data() + qkv_dim, size_t(2 * qkv_dim) * sizeof(float));
                    std::memcpy(cbuf.data() + 2 * qkv_dim, cur_in, size_t(qkv_dim) * sizeof(float));
                } else {
                    auto row_ptr = [&](int t_idx) -> const float* {
                        if (t_idx < 0) return cbuf.data() + size_t(t_idx + 3) * qkv_dim;
                        return qkv.data() + size_t(t_idx) * qkv_dim;
                    };
                    pool.parallel_for(T, [&](int t0, int t1) {
                        for (int t = t0; t < t1; ++t) {
                            conv_row_simd(row_ptr(t - 3), row_ptr(t - 2), row_ptr(t - 1), row_ptr(t),
                                          qkv_conv.data() + size_t(t) * qkv_dim);
                        }
                    });
                    if (T >= Kconv - 1) {
                        std::memcpy(cbuf.data(), qkv.data() + size_t(T - (Kconv - 1)) * qkv_dim,
                                    size_t(Kconv - 1) * qkv_dim * sizeof(float));
                    } else {
                        int keep = (Kconv - 1) - T;
                        std::memmove(cbuf.data(), cbuf.data() + size_t(T) * qkv_dim, size_t(keep) * qkv_dim * sizeof(float));
                        std::memcpy(cbuf.data() + size_t(keep) * qkv_dim, qkv.data(), size_t(T) * qkv_dim * sizeof(float));
                    }
                }

                // Fused 8-Register AVX-512 16-head GDN Recurrence (2 passes over S instead of 4!)
                if (prof) { t_conv += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
                auto& s_all = st.ssm_s[size_t(l)];
                pool.parallel_for(H, [&](int h0, int h1) {
                    float qh[128], kh[128], yh[128], pred[128];
                    for (int h = h0; h < h1; ++h) {
                        float* S = s_all.data() + size_t(h) * SD * SD;
                        for (int t = 0; t < T; ++t) {
                            const float* row = qkv_conv.data() + size_t(t) * qkv_dim;
                            const float* q_src = row + h * SD;
                            const float* k_src = row + inner + h * SD;
                            const float* v_src = row + 2 * inner + h * SD;

                            float qn2 = dot_f32_simd(q_src, q_src, SD);
                            float kn2 = dot_f32_simd(k_src, k_src, SD);
                            float qinv = q_gdn_scale / std::sqrt(qn2 + 1e-6f);
                            float kinv = 1.0f / std::sqrt(kn2 + 1e-6f);
                            for (int i = 0; i < SD; ++i) { qh[i] = q_src[i] * qinv; kh[i] = k_src[i] * kinv; }

                            float g = std::exp(lw.ssm_a[size_t(h)] * softplus(alpha[size_t(t) * H + h] + lw.ssm_dt_bias[size_t(h)]));
                            float b = sigmoid(beta[size_t(t) * H + h]);

#if defined(__AVX512F__)
                            // Pass 1: S = S * g AND pred = k^T S in ONE register-resident pass (SD=128 = 8 ZMM regs)
                            __m512 vg = _mm512_set1_ps(g);
                            __m512 p0 = _mm512_setzero_ps(), p1 = _mm512_setzero_ps(), p2 = _mm512_setzero_ps(), p3 = _mm512_setzero_ps();
                            __m512 p4 = _mm512_setzero_ps(), p5 = _mm512_setzero_ps(), p6 = _mm512_setzero_ps(), p7 = _mm512_setzero_ps();
                            for (int ki = 0; ki < 128; ++ki) {
                                float* Sk = S + ki * 128;
                                __m512 vk = _mm512_set1_ps(kh[ki]);
                                __m512 s0 = _mm512_mul_ps(_mm512_loadu_ps(Sk + 0),   vg); _mm512_storeu_ps(Sk + 0,   s0); p0 = _mm512_fmadd_ps(vk, s0, p0);
                                __m512 s1 = _mm512_mul_ps(_mm512_loadu_ps(Sk + 16),  vg); _mm512_storeu_ps(Sk + 16,  s1); p1 = _mm512_fmadd_ps(vk, s1, p1);
                                __m512 s2 = _mm512_mul_ps(_mm512_loadu_ps(Sk + 32),  vg); _mm512_storeu_ps(Sk + 32,  s2); p2 = _mm512_fmadd_ps(vk, s2, p2);
                                __m512 s3 = _mm512_mul_ps(_mm512_loadu_ps(Sk + 48),  vg); _mm512_storeu_ps(Sk + 48,  s3); p3 = _mm512_fmadd_ps(vk, s3, p3);
                                __m512 s4 = _mm512_mul_ps(_mm512_loadu_ps(Sk + 64),  vg); _mm512_storeu_ps(Sk + 64,  s4); p4 = _mm512_fmadd_ps(vk, s4, p4);
                                __m512 s5 = _mm512_mul_ps(_mm512_loadu_ps(Sk + 80),  vg); _mm512_storeu_ps(Sk + 80,  s5); p5 = _mm512_fmadd_ps(vk, s5, p5);
                                __m512 s6 = _mm512_mul_ps(_mm512_loadu_ps(Sk + 96),  vg); _mm512_storeu_ps(Sk + 96,  s6); p6 = _mm512_fmadd_ps(vk, s6, p6);
                                __m512 s7 = _mm512_mul_ps(_mm512_loadu_ps(Sk + 112), vg); _mm512_storeu_ps(Sk + 112, s7); p7 = _mm512_fmadd_ps(vk, s7, p7);
                            }
                            __m512 vb = _mm512_set1_ps(b);
                            p0 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v_src + 0),   p0), vb);
                            p1 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v_src + 16),  p1), vb);
                            p2 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v_src + 32),  p2), vb);
                            p3 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v_src + 48),  p3), vb);
                            p4 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v_src + 64),  p4), vb);
                            p5 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v_src + 80),  p5), vb);
                            p6 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v_src + 96),  p6), vb);
                            p7 = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(v_src + 112), p7), vb);

                            // Pass 2: S += k * delta^T AND yh = q^T S in ONE register-resident pass!
                            __m512 y0 = _mm512_setzero_ps(), y1 = _mm512_setzero_ps(), y2 = _mm512_setzero_ps(), y3 = _mm512_setzero_ps();
                            __m512 y4 = _mm512_setzero_ps(), y5 = _mm512_setzero_ps(), y6 = _mm512_setzero_ps(), y7 = _mm512_setzero_ps();
                            for (int ki = 0; ki < 128; ++ki) {
                                float* Sk = S + ki * 128;
                                __m512 vk = _mm512_set1_ps(kh[ki]);
                                __m512 vq = _mm512_set1_ps(qh[ki]);
                                __m512 s0 = _mm512_fmadd_ps(vk, p0, _mm512_loadu_ps(Sk + 0));   _mm512_storeu_ps(Sk + 0,   s0); y0 = _mm512_fmadd_ps(vq, s0, y0);
                                __m512 s1 = _mm512_fmadd_ps(vk, p1, _mm512_loadu_ps(Sk + 16));  _mm512_storeu_ps(Sk + 16,  s1); y1 = _mm512_fmadd_ps(vq, s1, y1);
                                __m512 s2 = _mm512_fmadd_ps(vk, p2, _mm512_loadu_ps(Sk + 32));  _mm512_storeu_ps(Sk + 32,  s2); y2 = _mm512_fmadd_ps(vq, s2, y2);
                                __m512 s3 = _mm512_fmadd_ps(vk, p3, _mm512_loadu_ps(Sk + 48));  _mm512_storeu_ps(Sk + 48,  s3); y3 = _mm512_fmadd_ps(vq, s3, y3);
                                __m512 s4 = _mm512_fmadd_ps(vk, p4, _mm512_loadu_ps(Sk + 64));  _mm512_storeu_ps(Sk + 64,  s4); y4 = _mm512_fmadd_ps(vq, s4, y4);
                                __m512 s5 = _mm512_fmadd_ps(vk, p5, _mm512_loadu_ps(Sk + 80));  _mm512_storeu_ps(Sk + 80,  s5); y5 = _mm512_fmadd_ps(vq, s5, y5);
                                __m512 s6 = _mm512_fmadd_ps(vk, p6, _mm512_loadu_ps(Sk + 96));  _mm512_storeu_ps(Sk + 96,  s6); y6 = _mm512_fmadd_ps(vq, s6, y6);
                                __m512 s7 = _mm512_fmadd_ps(vk, p7, _mm512_loadu_ps(Sk + 112)); _mm512_storeu_ps(Sk + 112, s7); y7 = _mm512_fmadd_ps(vq, s7, y7);
                            }
                            _mm512_storeu_ps(yh + 0,   y0); _mm512_storeu_ps(yh + 16,  y1);
                            _mm512_storeu_ps(yh + 32,  y2); _mm512_storeu_ps(yh + 48,  y3);
                            _mm512_storeu_ps(yh + 64,  y4); _mm512_storeu_ps(yh + 80,  y5);
                            _mm512_storeu_ps(yh + 96,  y6); _mm512_storeu_ps(yh + 112, y7);
                            (void)pred;
#else
                            std::memset(pred, 0, sizeof(pred));
                            for (int ki = 0; ki < SD; ++ki) {
                                float* Sk = S + ki * SD;
                                for (int vi = 0; vi < SD; ++vi) Sk[vi] *= g;
                                axpy_f32_simd(pred, Sk, kh[ki], SD);
                            }
                            for (int vi = 0; vi < SD; ++vi) pred[vi] = (v_src[vi] - pred[vi]) * b;
                            std::memset(yh, 0, sizeof(yh));
                            for (int ki = 0; ki < SD; ++ki) {
                                float* Sk = S + ki * SD;
                                axpy_f32_simd(Sk, pred, kh[ki], SD);
                                axpy_f32_simd(yh, Sk, qh[ki], SD);
                            }
#endif

                            float ss = dot_f32_simd(yh, yh, SD);
                            float inv_r = 1.0f / std::sqrt(ss / float(SD) + cfg.rms_eps);
                            const float* z_src = z_gate.data() + size_t(t) * inner + h * SD;
                            float* y_dst = gdn_y.data() + size_t(t) * inner + h * SD;
                            for (int vi = 0; vi < SD; ++vi) {
                                y_dst[vi] = yh[vi] * inv_r * lw.ssm_norm[size_t(vi)];
                            }
                            float z_tmp[128];
                            std::memcpy(z_tmp, z_src, size_t(SD) * sizeof(float));
                            silu_mul_vec_simd(z_tmp, y_dst, SD);
                            std::memcpy(y_dst, z_tmp, size_t(SD) * sizeof(float));
                        }
                    }
                });

                if (prof) { t_gdn += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
                linear_proj(gdn_y.data(), T, inner, D, lw.w_ssm_out, lw.q4_ssm_out,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                            lw.p_ssm_out.get(),
#endif
                            proj.data());
                if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
                if (T >= 16) {
                    pool.parallel_for(T, [&](int t0, int t1) {
                        add_vec_simd(x.data() + size_t(t0) * D, proj.data() + size_t(t0) * D, (t1 - t0) * D);
                    });
                } else {
                    add_vec_simd(x.data(), proj.data(), T * D);
                }
                if (prof) t_misc += ms_since(t0);
            } else {
                // --- Full Gated Attention ---
                bool npu_ok = false;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                if (T >= npu_min_m && lw.p_wq && lw.p_wk && lw.p_wv) {
                    npu_ok = xdna->gemm_pipelined_multi(xn.data(), T, D,
                        {{lw.p_wq.get(), q_full.data()}, {lw.p_wk.get(), k_new.data()}, {lw.p_wv.get(), v_new.data()}});
                }
#endif
                if (!npu_ok) {
                    linear_proj(xn.data(), T, D, Q_full, lw.wq, lw.q4_wq,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                                nullptr,
#endif
                                q_full.data());
                    linear_proj(xn.data(), T, D, KV_dim, lw.wk, lw.q4_wk,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                                nullptr,
#endif
                                k_new.data());
                    linear_proj(xn.data(), T, D, KV_dim, lw.wv, lw.q4_wv,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                                nullptr,
#endif
                                v_new.data());
                }

                if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
                auto& kc = st.k_cache[size_t(l)];
                auto& vc = st.v_cache[size_t(l)];
                kc.resize(size_t(pos0 + T) * KV_dim);
                vc.resize(size_t(pos0 + T) * KV_dim);
                for (int t = 0; t < T; ++t) {
                    int pos = pos0 + t;
                    for (int h = 0; h < cfg.n_kv_heads; ++h) {
                        float* kdst = kc.data() + (size_t(pos) * cfg.n_kv_heads + h) * cfg.head_dim;
                        rms_norm(k_new.data() + (size_t(t) * cfg.n_kv_heads + h) * cfg.head_dim,
                                 lw.k_norm.data(), kdst, cfg.head_dim, cfg.rms_eps);
                        apply_partial_rope_fast(kdst, pos);
                    }
                    std::memcpy(vc.data() + size_t(pos) * KV_dim,
                                v_new.data() + size_t(t) * KV_dim, size_t(KV_dim) * sizeof(float));
                }

                // Parallel AVX-512 Gated Attention across Q heads
                pool.parallel_for(cfg.n_q_heads, [&](int h0, int h1) {
                    std::vector<float> scores(static_cast<size_t>(pos0 + T));
                    for (int h = h0; h < h1; ++h) {
                        int kvh = h / gqa;
                        for (int t = 0; t < T; ++t) {
                            int pos = pos0 + t;
                            float* qh = q_full.data() + size_t(t) * Q_full + size_t(h) * (cfg.head_dim * 2);
                            const float* gh = qh + cfg.head_dim;
                            rms_norm(qh, lw.q_norm.data(), qh, cfg.head_dim, cfg.rms_eps);
                            apply_partial_rope_fast(qh, pos);

                            float max_s = -1e30f;
                            for (int s = 0; s <= pos; ++s) {
                                const float* ks = kc.data() + (size_t(s) * cfg.n_kv_heads + kvh) * cfg.head_dim;
                                float sc = dot_f32_simd(qh, ks, cfg.head_dim) * attn_scale;
                                scores[size_t(s)] = sc;
                                if (sc > max_s) max_s = sc;
                            }
                            float sum_e = exp_sub_max_sum_simd(scores.data(), pos + 1, max_s);
                            float inv_s = 1.0f / sum_e;
                            float* ot = attn_out.data() + (size_t(t) * cfg.n_q_heads + h) * cfg.head_dim;
                            std::memset(ot, 0, size_t(cfg.head_dim) * sizeof(float));
                            for (int s = 0; s <= pos; ++s) {
                                const float* vs = vc.data() + (size_t(s) * cfg.n_kv_heads + kvh) * cfg.head_dim;
                                axpy_f32_simd(ot, vs, scores[size_t(s)] * inv_s, cfg.head_dim);
                            }
                            for (int i = 0; i < cfg.head_dim; ++i) ot[i] *= sigmoid(gh[i]);
                        }
                    }
                });

                if (prof) { t_attn += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
                linear_proj(attn_out.data(), T, Q_dim, D, lw.wo, lw.q4_wo,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                            lw.p_wo.get(),
#endif
                            proj.data());
                if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
                if (T >= 16) {
                    pool.parallel_for(T, [&](int t0, int t1) {
                        add_vec_simd(x.data() + size_t(t0) * D, proj.data() + size_t(t0) * D, (t1 - t0) * D);
                    });
                } else {
                    add_vec_simd(x.data(), proj.data(), T * D);
                }
                if (prof) t_misc += ms_since(t0);
            }

            // 2. Post-attention RMSNorm + SwiGLU FFN (parallel AVX-512!)
            if (prof) t0 = std::chrono::steady_clock::now();
            if (T >= 16) {
                pool.parallel_for(T, [&](int t0, int t1) {
                    for (int t = t0; t < t1; ++t) {
                        rms_norm(x.data() + size_t(t) * D, lw.post_attn_norm.data(), xn.data() + size_t(t) * D, D, cfg.rms_eps);
                    }
                });
            } else {
                for (int t = 0; t < T; ++t) {
                    rms_norm(x.data() + size_t(t) * D, lw.post_attn_norm.data(), xn.data() + size_t(t) * D, D, cfg.rms_eps);
                }
            }
            if (prof) { t_misc += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
            bool ffn_npu_ok = false;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
            if (T >= npu_min_m && lw.p_ffn_gate && lw.p_ffn_up) {
                ffn_npu_ok = xdna->gemm_pipelined_multi(xn.data(), T, D,
                    {{lw.p_ffn_gate.get(), gate.data()}, {lw.p_ffn_up.get(), up.data()}});
            }
#endif
            if (!ffn_npu_ok) {
                linear_proj(xn.data(), T, D, F, lw.w_ffn_gate, lw.q4_ffn_gate,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                            nullptr,
#endif
                            gate.data());
                linear_proj(xn.data(), T, D, F, lw.w_ffn_up, lw.q4_ffn_up,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                            nullptr,
#endif
                            up.data());
            }
            if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
            if (T >= 16) {
                pool.parallel_for(T, [&](int t0, int t1) {
                    silu_mul_vec_simd(gate.data() + size_t(t0) * F, up.data() + size_t(t0) * F, (t1 - t0) * F);
                });
            } else {
                silu_mul_vec_simd(gate.data(), up.data(), T * F);
            }
            if (prof) { t_misc += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
            linear_proj(gate.data(), T, F, D, lw.w_ffn_down, lw.q4_ffn_down,
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                        lw.p_ffn_down.get(),
#endif
                        proj.data());
            if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
            if (T >= 16) {
                pool.parallel_for(T, [&](int t0, int t1) {
                    add_vec_simd(x.data() + size_t(t0) * D, proj.data() + size_t(t0) * D, (t1 - t0) * D);
                });
            } else {
                add_vec_simd(x.data(), proj.data(), T * D);
            }
            if (prof) t_misc += ms_since(t0);
        }

        if (prof) {
            double tot = ms_since(t_start);
            fprintf(stderr,
                    "[PROF Qwen35 %s] T=%d (bucket=%d, tiles=%llu) total=%.1fms | "
                    "gemm=%.1fms (packA=%.1f syncA=%.1f xrtWait=%.1f syncC=%.1f unpackC=%.1f) | "
                    "ab=%.1fms conv=%.1fms gdn=%.1fms attn=%.1fms misc(norm+silu)=%.1fms\n",
                    is_decider ? "decider" : "chat2b", T, xdna->prof_last_bucket,
                    (unsigned long long)xdna->prof_tiles, tot, t_gemm,
                    xdna->prof_pack_a_ms, xdna->prof_sync_a_ms, xdna->prof_xrt_wait_ms,
                    xdna->prof_sync_c_ms, xdna->prof_unpack_c_ms,
                    t_ab, t_conv, t_gdn, t_attn, t_misc);
        }

        st.pos += T;
        std::vector<float> h_out(size_t(T) * D);
        for (int t = 0; t < T; ++t) {
            rms_norm(x.data() + size_t(t) * D, output_norm.data(), h_out.data() + size_t(t) * D, D, cfg.rms_eps);
        }
        return h_out;
    }

    std::vector<float> logits_for_ids(const float* h, const std::vector<int32_t>& cand_ids) const {
        const uint16_t* head_w = lm_head.empty() ? tok_embd.data() : lm_head.data();
        const int D = cfg.d_model;
        std::vector<float> out(cand_ids.size());
        std::vector<float> wf(static_cast<size_t>(D));
        for (size_t c = 0; c < cand_ids.size(); ++c) {
            int32_t tid = std::clamp(cand_ids[c], 0, cfg.vocab_size - 1);
            bf16_to_fp32_vec(head_w + size_t(tid) * D, wf.data(), D, false);
            out[c] = dot_f32_simd(h, wf.data(), D);
        }
        return out;
    }

    int32_t sample_next(const float* h, float temperature, int top_k, float top_p, std::mt19937_64& rng) {
        const int V = cfg.vocab_size;
        const int D = cfg.d_model;
        std::vector<float> logits(static_cast<size_t>(V));
        if (use_q4_decode && q4_lm_head.rows == V) {
            q4_lm_head.gemv(h, logits.data());
        } else {
            const uint16_t* head_w = lm_head.empty() ? tok_embd.data() : lm_head.data();
            xdna->gemm_cpu(h, head_w, logits.data(), 1, D, V);
        }

        if (temperature <= 1e-5f) {
            int32_t best = 0;
            float bv = logits[0];
            for (int i = 1; i < V; ++i) {
                if (logits[size_t(i)] > bv) { bv = logits[size_t(i)]; best = i; }
            }
            return best;
        }
        int K = (top_k > 0 && top_k < V) ? top_k : std::min(V, 64);
        std::vector<int32_t> idx(static_cast<size_t>(V));
        std::iota(idx.begin(), idx.end(), 0);
        std::partial_sort(idx.begin(), idx.begin() + K, idx.end(),
                          [&](int32_t a, int32_t b) { return logits[size_t(a)] > logits[size_t(b)]; });
        float max_l = logits[size_t(idx[0])];
        std::vector<float> probs(static_cast<size_t>(K));
        float sum = 0.0f;
        for (int i = 0; i < K; ++i) {
            probs[size_t(i)] = std::exp((logits[size_t(idx[size_t(i)])] - max_l) / temperature);
            sum += probs[size_t(i)];
        }
        for (float& p : probs) p /= sum;
        float cum = 0.0f;
        int keep = K;
        for (int i = 0; i < K; ++i) {
            cum += probs[size_t(i)];
            if (cum >= top_p) { keep = i + 1; break; }
        }
        std::uniform_real_distribution<float> dist(0.0f, cum);
        float r = dist(rng), acc = 0.0f;
        for (int i = 0; i < keep; ++i) {
            acc += probs[size_t(i)];
            if (r <= acc) return idx[size_t(i)];
        }
        return idx[size_t(keep - 1)];
    }

    struct DeciderRow {
        std::string question;
        std::vector<std::string> options;
    };

    std::vector<std::vector<float>> decide_rows(const std::string& state_text,
                                                const std::vector<DeciderRow>& rows,
                                                int& out_n_tokens) {
        std::vector<int32_t> ids = tokenizer.encode("Context:\n" + state_text, false);
        for (size_t qi = 0; qi < rows.size(); ++qi) {
            std::string qhdr = "\n\nQuestion " + std::to_string(qi + 1) + ": " + rows[qi].question + "\nOptions:";
            auto qtok = tokenizer.encode(qhdr, false);
            ids.insert(ids.end(), qtok.begin(), qtok.end());
            for (size_t oi = 0; oi < rows[qi].options.size() && oi < label_names.size(); ++oi) {
                std::string opt = "\n(" + label_names[oi] + ") " + rows[qi].options[oi];
                auto otok = tokenizer.encode(opt, false);
                ids.insert(ids.end(), otok.begin(), otok.end());
            }
        }
        std::vector<int> slot_positions;
        slot_positions.reserve(rows.size());
        for (size_t qi = 0; qi < rows.size(); ++qi) {
            std::string slot = (qi == 0 ? "\n\nAnswer 1: (" : ("\nAnswer " + std::to_string(qi + 1) + ": ("));
            auto stok = tokenizer.encode(slot, false);
            ids.insert(ids.end(), stok.begin(), stok.end());
            slot_positions.push_back(int(ids.size()) - 1);
        }
        if (int(ids.size()) > cfg.max_seq) ids.resize(size_t(cfg.max_seq));
        out_n_tokens = int(ids.size());

        Qwen35State st;
        st.reset(cfg);
        auto h_all = forward_tokens(ids, st);

        std::vector<std::vector<float>> probs(rows.size());
        for (size_t qi = 0; qi < rows.size(); ++qi) {
            int sp = std::min(slot_positions[qi], int(ids.size()) - 1);
            size_t nopt = std::min(rows[qi].options.size(), label_ids.size());
            std::vector<int32_t> cands(label_ids.begin(), label_ids.begin() + ptrdiff_t(nopt));
            auto lg = logits_for_ids(h_all.data() + size_t(sp) * cfg.d_model, cands);
            float max_l = -1e30f;
            for (float v : lg) if (v > max_l) max_l = v;
            float sum = 0.0f;
            probs[qi].resize(nopt);
            for (size_t j = 0; j < nopt; ++j) {
                probs[qi][j] = std::exp((lg[j] - max_l) / decider_temperature);
                sum += probs[qi][j];
            }
            for (float& p : probs[qi]) p /= sum;
        }
        return probs;
    }

    struct ChatOut {
        std::string content;
        std::string finish_reason = "stop";
        int prompt_tokens = 0;
        int completion_tokens = 0;
        double prompt_ms = 0.0;
        double pred_ms = 0.0;
    };

    ChatOut generate_chat(const std::string& prompt_text, int max_tokens,
                          float temperature, int top_k, float top_p, uint64_t seed,
                          const std::function<void(const std::string&)>& on_token = nullptr) {
        ChatOut out;
        auto prompt_ids = tokenizer.encode(prompt_text, true);
        if (int(prompt_ids.size()) > cfg.max_seq - 16) prompt_ids.resize(size_t(cfg.max_seq - 16));
        out.prompt_tokens = int(prompt_ids.size());

        Qwen35State st;
        st.reset(cfg);
        auto t0 = std::chrono::steady_clock::now();
        auto h_pf = forward_tokens(prompt_ids, st);
        auto t1 = std::chrono::steady_clock::now();
        out.prompt_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        std::mt19937_64 rng(seed);
        int32_t tok = sample_next(h_pf.data() + size_t(prompt_ids.size() - 1) * cfg.d_model,
                                  temperature, top_k, top_p, rng);

        auto t2 = std::chrono::steady_clock::now();
        out.finish_reason = "length";
        for (int step = 0; step < max_tokens; ++step) {
            if (tok == tokenizer.id_im_end || tok == tokenizer.id_eot || tok == tokenizer.id_eos) {
                out.finish_reason = "stop";
                break;
            }
            if (tok >= 0 && tok < int32_t(tokenizer.id_to_bytes.size())) {
                const std::string& piece = tokenizer.id_to_bytes[size_t(tok)];
                out.content += piece;
                if (on_token && !piece.empty()) on_token(piece);
            }
            out.completion_tokens++;
            if (step + 1 >= max_tokens) break;
            std::vector<int32_t> one = {tok};
            auto h1 = forward_tokens(one, st);
            tok = sample_next(h1.data(), temperature, top_k, top_p, rng);
        }
        auto t3 = std::chrono::steady_clock::now();
        out.pred_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        return out;
    }
};

} // namespace halo::npu
