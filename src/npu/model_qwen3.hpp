#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <string>
#include <vector>

#include "../gguf.hpp"
#include "../tokenizer.hpp"
#include "npu_device.hpp"
#include "npu_pool.hpp"
#include "xdna_engine.hpp"

namespace halo::npu {

// ============================================================================
// BF16 Conversion Helpers (exact IEEE round-to-nearest-even)
// ============================================================================
inline uint16_t fp32_to_bf16(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    uint32_t lsb = (u >> 16) & 1u;
    u += 0x7FFFu + lsb;
    return uint16_t(u >> 16);
}

inline float bf16_to_fp32(uint16_t b) {
    uint32_t u = uint32_t(b) << 16;
    float f = 0.0f;
    std::memcpy(&f, &u, 4);
    return f;
}

// ============================================================================
// Shared Qwen3-0.6B Backbone (qwen3-embedding-0.6b & qwen3-reranker-0.6b)
// Features:
//  - Shared pipelined 1024x1024 XDNA2 NPU engine (zero hw_context thrashing)
//  - Packed multi-document batching (amortizes NPU GEMMs across batch8 / 5-doc rerank!)
//  - Parallel Zen 5 AVX-512 causal GQA attention, QK-Norm, RoPE, and SwiGLU
// ============================================================================
struct Qwen3Config {
    int n_layers   = 28;
    int d_model    = 1024;
    int n_q_heads  = 16;
    int n_kv_heads = 8;
    int head_dim   = 128;
    int ffn_dim    = 3072;
    int vocab_size = 151936;
    int max_seq    = 4096;
    float rms_eps  = 1e-6f;
    float rope_theta = 1000000.0f;
};

struct Qwen3LayerWeights {
    std::vector<float> attn_norm;    // [d_model]
    std::vector<float> ffn_norm;     // [d_model]
    std::vector<float> q_norm;       // [head_dim]
    std::vector<float> k_norm;       // [head_dim]

    // Row-major [N, K] BF16 for CPU ref & unit tests
    std::vector<uint16_t> wq, wk, wv, wo, wgate, wup, wdown;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
    std::unique_ptr<Xdna1024Engine::PinnedMatrix> pq, pk, pv, po, pgate, pup, pdown;
#endif
};

struct Qwen3NpuModel {
    Qwen3Config cfg;
    halo::Qwen4Tokenizer tokenizer;
    std::vector<uint16_t> tok_embd;   // [vocab, d_model] BF16
    std::vector<uint16_t> lm_head;    // optional untied [vocab, d_model] BF16
    std::vector<float> output_norm;   // [d_model]
    std::vector<Qwen3LayerWeights> layers;
    std::vector<float> rope_cos, rope_sin; // Precomputed [max_seq * (head_dim/2)]
    Xdna1024Engine owned_engine;      // fallback if no external shared engine provided
    Xdna1024Engine* xdna = &owned_engine;
    bool loaded = false;
    bool is_reranker = false;
    int32_t id_yes = -1;
    int32_t id_no = -1;
    std::string model_path;

    // Persistent grow-only activation scratch buffers (eliminates ~14K Linux minor page faults per embed_med!)
    struct QHeadScratch {
        std::vector<uint16_t> q_bf, wbf0, wbf1, wbf2, wbf3;
        std::vector<float> sc0, sc1, sc2, sc3;
    };
    std::vector<float> s_x, s_xn, s_q, s_k, s_v, s_attn_out, s_proj, s_gate, s_up;
    std::vector<uint16_t> s_shared_k_bf, s_shared_vp_bf;
    std::vector<QHeadScratch> s_q_scratch;

    static void ensure_cap(std::vector<float>& v, size_t n) { if (v.size() < n) v.resize(n); }
    static void ensure_cap_u16(std::vector<uint16_t>& v, size_t n) { if (v.size() < n) v.resize(n); }

    static std::vector<float> read_tensor_f32(const halo::TensorView& tv) {
        size_t n = size_t(tv.ne[0]) * size_t(tv.ne[1]) * size_t(tv.ne[2]) * size_t(tv.ne[3]);
        std::vector<float> out(n);
        if (tv.type == halo::GGML_F32) {
            std::memcpy(out.data(), tv.data, n * sizeof(float));
        } else if (tv.type == halo::GGML_F16) {
            const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
            for (size_t i = 0; i < n; ++i) out[i] = halo::fp16_to_fp32_host(p[i]);
        } else if (tv.type == halo::GGML_BF16) {
            const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
            for (size_t i = 0; i < n; ++i) out[i] = bf16_to_fp32(p[i]);
        } else {
            throw std::runtime_error("Unsupported 1D/norm GGML tensor type: " + std::to_string(tv.type));
        }
        return out;
    }

    static std::vector<uint16_t> read_tensor_bf16(const halo::TensorView& tv) {
        size_t n = size_t(tv.ne[0]) * size_t(tv.ne[1]) * size_t(tv.ne[2]) * size_t(tv.ne[3]);
        std::vector<uint16_t> out(n);
        if (tv.type == halo::GGML_BF16) {
            std::memcpy(out.data(), tv.data, n * sizeof(uint16_t));
        } else if (tv.type == halo::GGML_F16) {
            const auto* p = reinterpret_cast<const uint16_t*>(tv.data);
            for (size_t i = 0; i < n; ++i) out[i] = fp32_to_bf16(halo::fp16_to_fp32_host(p[i]));
        } else if (tv.type == halo::GGML_F32) {
            const auto* p = reinterpret_cast<const float*>(tv.data);
            for (size_t i = 0; i < n; ++i) out[i] = fp32_to_bf16(p[i]);
        } else if (tv.type == halo::GGML_Q8_0) {
            const size_t nb = n / 32;
            const auto* blk = reinterpret_cast<const halo::block_q8_0*>(tv.data);
            for (size_t b = 0; b < nb; ++b) {
                float d = halo::fp16_to_fp32_host(blk[b].d);
                for (int j = 0; j < 32; ++j) out[b * 32 + j] = fp32_to_bf16(d * float(blk[b].qs[j]));
            }
        } else {
            throw std::runtime_error("Unsupported 2D GGML tensor type for Qwen3 NPU: " + std::to_string(tv.type));
        }
        return out;
    }

    bool load_gguf(const std::string& path, bool reranker, Xdna1024Engine* shared_eng) {
        model_path = path;
        is_reranker = reranker;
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

            cfg.n_layers   = get_i("qwen3.block_count", 28);
            cfg.d_model    = get_i("qwen3.embedding_length", 1024);
            cfg.n_q_heads  = get_i("qwen3.attention.head_count", 16);
            cfg.n_kv_heads = get_i("qwen3.attention.head_count_kv", 8);
            cfg.head_dim   = get_i("qwen3.attention.key_length", 128);
            cfg.ffn_dim    = get_i("qwen3.feed_forward_length", 3072);
            cfg.rms_eps    = get_f("qwen3.attention.layer_norm_rms_epsilon", 1e-6f);
            cfg.rope_theta = get_f("qwen3.rope.freq_base", 1000000.0f);

            tokenizer.init(gf.vocab, gf.merges, gf.token_type);
            cfg.vocab_size = int(gf.vocab.size());

            tok_embd = read_tensor_bf16(gf.get("token_embd.weight"));
            output_norm = read_tensor_f32(gf.get("output_norm.weight"));
            if (gf.tensors.count("output.weight")) {
                lm_head = read_tensor_bf16(gf.get("output.weight"));
            }

            layers.resize(size_t(cfg.n_layers));
            for (int l = 0; l < cfg.n_layers; ++l) {
                std::string p = "blk." + std::to_string(l) + ".";
                auto& lw = layers[size_t(l)];
                lw.attn_norm = read_tensor_f32(gf.get(p + "attn_norm.weight"));
                lw.ffn_norm  = read_tensor_f32(gf.get(p + "ffn_norm.weight"));
                lw.q_norm    = read_tensor_f32(gf.get(p + "attn_q_norm.weight"));
                lw.k_norm    = read_tensor_f32(gf.get(p + "attn_k_norm.weight"));

                lw.wq    = read_tensor_bf16(gf.get(p + "attn_q.weight"));
                lw.wk    = read_tensor_bf16(gf.get(p + "attn_k.weight"));
                lw.wv    = read_tensor_bf16(gf.get(p + "attn_v.weight"));
                lw.wo    = read_tensor_bf16(gf.get(p + "attn_output.weight"));
                lw.wgate = read_tensor_bf16(gf.get(p + "ffn_gate.weight"));
                lw.wup   = read_tensor_bf16(gf.get(p + "ffn_up.weight"));
                lw.wdown = read_tensor_bf16(gf.get(p + "ffn_down.weight"));

#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
                lw.pq    = xdna->pin_weight_padded(lw.wq, cfg.n_q_heads * cfg.head_dim, cfg.d_model);
                lw.pk    = xdna->pin_weight_padded(lw.wk, cfg.n_kv_heads * cfg.head_dim, cfg.d_model);
                lw.pv    = xdna->pin_weight_padded(lw.wv, cfg.n_kv_heads * cfg.head_dim, cfg.d_model);
                lw.po    = xdna->pin_weight_padded(lw.wo, cfg.d_model, cfg.n_q_heads * cfg.head_dim);
                lw.pgate = xdna->pin_weight_padded(lw.wgate, cfg.ffn_dim, cfg.d_model);
                lw.pup   = xdna->pin_weight_padded(lw.wup,   cfg.ffn_dim, cfg.d_model);
                lw.pdown = xdna->pin_weight_padded(lw.wdown, cfg.d_model, cfg.ffn_dim);
                // ATB PinnedMatrix supports BOTH XDNA2 NPU and CPU AVX-512 fallback directly from
                // the host-mapped bfp16ebs8 BOs — release duplicate BF16 copies to save ~1.2 GB/model!
                if (lw.pq && lw.pq->is_atb && lw.pk && lw.pv && lw.po && lw.pgate && lw.pup && lw.pdown) {
                    lw.wq.clear();    lw.wq.shrink_to_fit();
                    lw.wk.clear();    lw.wk.shrink_to_fit();
                    lw.wv.clear();    lw.wv.shrink_to_fit();
                    lw.wo.clear();    lw.wo.shrink_to_fit();
                    lw.wgate.clear(); lw.wgate.shrink_to_fit();
                    lw.wup.clear();   lw.wup.shrink_to_fit();
                    lw.wdown.clear(); lw.wdown.shrink_to_fit();
                }
#endif
            }

            if (is_reranker) {
                auto enc_yes = tokenizer.encode("yes", false);
                auto enc_no  = tokenizer.encode("no", false);
                if (!enc_yes.empty()) id_yes = enc_yes.back();
                if (!enc_no.empty())  id_no  = enc_no.back();
            }

            init_rope_table();
            loaded = true;
            fprintf(stderr, "[helios-npu] Loaded Qwen3 %s (%dL, d=%d, ffn=%d, vocab=%d) from %s\n",
                    is_reranker ? "reranker" : "embedding", cfg.n_layers, cfg.d_model,
                    cfg.ffn_dim, cfg.vocab_size, path.c_str());
            return true;
        } catch (const std::exception& e) {
            fprintf(stderr, "[helios-npu] Failed to load Qwen3 GGUF %s: %s\n", path.c_str(), e.what());
            loaded = false;
            return false;
        }
    }

    static void rms_norm(const float* x, const float* w, float* y, int n, float eps) {
        float ss = dot_f32_simd(x, x, n);
        float inv = 1.0f / std::sqrt(ss / float(n) + eps);
        for (int i = 0; i < n; ++i) y[i] = x[i] * inv * w[i];
    }

    void init_rope_table() {
        int half = cfg.head_dim / 2;
        rope_cos.resize(size_t(cfg.max_seq) * half);
        rope_sin.resize(size_t(cfg.max_seq) * half);
        std::vector<float> inv_freq(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) {
            inv_freq[size_t(i)] = std::pow(cfg.rope_theta, -2.0f * float(i) / float(cfg.head_dim));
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

    static void apply_rope_fast(float* v, int head_dim, const float* rc, const float* rs) {
        int half = head_dim / 2;
        for (int i = 0; i < half; ++i) {
            float x0 = v[i], x1 = v[i + half];
            v[i]        = x0 * rc[i] - x1 * rs[i];
            v[i + half] = x0 * rs[i] + x1 * rc[i];
        }
    }

    // Packed multi-sequence forward pass with automatic shared-prefix tree attention!
    // When n_seqs >= 2 share a common token prefix of length P_len >= 16 (e.g. /v1/rerank!),
    // the prefix is computed ONCE at [0..P_len-1] and each sequence's suffix attends causally
    // to [shared prefix | its own suffix] — cutting XDNA2 tiles in half with 100% exact parity!
    std::vector<std::vector<float>> forward_batch_last_hidden(const std::vector<std::vector<int32_t>>& seqs) {
        const int n_seqs = int(seqs.size());
        int prefix_len = 0;
        if (n_seqs >= 2) {
            int min_len = int(seqs[0].size());
            for (int s = 1; s < n_seqs; ++s) min_len = std::min(min_len, int(seqs[size_t(s)].size()));
            while (prefix_len + 1 < min_len) {
                int32_t tok0 = seqs[0][size_t(prefix_len)];
                bool all_eq = true;
                for (int s = 1; s < n_seqs; ++s) {
                    if (seqs[size_t(s)][size_t(prefix_len)] != tok0) { all_eq = false; break; }
                }
                if (!all_eq) break;
                prefix_len++;
            }
            if (prefix_len < 16) prefix_len = 0; // only enable shared-prefix when worthwhile
        }

        std::vector<int> offsets(static_cast<size_t>(n_seqs));
        std::vector<int> lengths(static_cast<size_t>(n_seqs)); // suffix length per seq
        int T = prefix_len;
        for (int s = 0; s < n_seqs; ++s) {
            offsets[size_t(s)] = T;
            lengths[size_t(s)] = int(seqs[size_t(s)].size()) - prefix_len;
            T += lengths[size_t(s)];
        }
        std::vector<int> tok_pos(static_cast<size_t>(T));

        const int D = cfg.d_model;
        const int Q_dim = cfg.n_q_heads * cfg.head_dim;
        const int KV_dim = cfg.n_kv_heads * cfg.head_dim;
        const int F = cfg.ffn_dim;
        const int hd = cfg.head_dim;
        const int gqa = cfg.n_q_heads / cfg.n_kv_heads;
        const float attn_scale = 1.0f / std::sqrt(float(hd));

        ensure_cap(s_x, size_t(T) * D);
        auto& x = s_x;
        for (int t = 0; t < prefix_len; ++t) {
            tok_pos[size_t(t)] = t;
            int32_t tid = std::clamp(seqs[0][size_t(t)], 0, cfg.vocab_size - 1);
            bf16_to_fp32_vec(tok_embd.data() + size_t(tid) * D, x.data() + size_t(t) * D, D, false);
        }
        for (int s = 0; s < n_seqs; ++s) {
            int off = offsets[size_t(s)];
            for (int t = 0; t < lengths[size_t(s)]; ++t) {
                tok_pos[size_t(off + t)] = prefix_len + t;
                int32_t tid = std::clamp(seqs[size_t(s)][size_t(prefix_len + t)], 0, cfg.vocab_size - 1);
                bf16_to_fp32_vec(tok_embd.data() + size_t(tid) * D, x.data() + size_t(off + t) * D, D, false);
            }
        }

        ensure_cap(s_xn,       size_t(T) * D);
        ensure_cap(s_q,        size_t(T) * Q_dim);
        ensure_cap(s_k,        size_t(T) * KV_dim);
        ensure_cap(s_v,        size_t(T) * KV_dim);
        ensure_cap(s_attn_out, size_t(T) * Q_dim);
        ensure_cap(s_proj,     size_t(T) * D);
        ensure_cap(s_gate,     size_t(T) * F);
        ensure_cap(s_up,       size_t(T) * F);
        auto& xn = s_xn; auto& q = s_q; auto& k = s_k; auto& v = s_v;
        auto& attn_out = s_attn_out; auto& proj = s_proj; auto& gate = s_gate; auto& up = s_up;

        auto& pool = NpuThreadPool::global();
        const bool prof = (xdna && xdna->profile_enabled);
        if (prof) xdna->reset_profile();
        double t_norm_rope = 0, t_attn = 0, t_gemm = 0, t_act_res = 0;
        auto t_start = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        auto ms_since = [](std::chrono::steady_clock::time_point t0) {
            return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        };

        // Helper: 4-query L2-packed AVX-512 causal attention over contiguous Kh/Vh of length [kv_base + q_len]
        auto run_causal_head = [&](const float* Q_src, int q_stride, int q_len, int kv_base,
                                   const float* Kh, const float* Vh, float* O_dst, int o_stride,
                                   std::vector<float>& sc0, std::vector<float>& sc1,
                                   std::vector<float>& sc2, std::vector<float>& sc3) {
            const int max_kv = kv_base + q_len;
            if (int(sc0.size()) < max_kv) {
                sc0.resize(static_cast<size_t>(max_kv));
                sc1.resize(static_cast<size_t>(max_kv));
                sc2.resize(static_cast<size_t>(max_kv));
                sc3.resize(static_cast<size_t>(max_kv));
            }
            float o0[128], o1[128], o2[128], o3[128];
            int t = 0;
            for (; t + 3 < q_len; t += 4) {
                const float* q0 = Q_src + size_t(t + 0) * q_stride;
                const float* q1 = Q_src + size_t(t + 1) * q_stride;
                const float* q2 = Q_src + size_t(t + 2) * q_stride;
                const float* q3 = Q_src + size_t(t + 3) * q_stride;
                const int k_shared = kv_base + t + 1;
                float m0 = -1e30f, m1 = -1e30f, m2 = -1e30f, m3 = -1e30f;
                for (int s = 0; s < k_shared; ++s) {
                    const float* ks = Kh + size_t(s) * hd;
#if defined(__AVX512F__)
                    __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps();
                    __m512 d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
                    for (int i = 0; i < hd; i += 16) {
                        __m512 vk = _mm512_loadu_ps(ks + i);
                        d0 = _mm512_fmadd_ps(_mm512_loadu_ps(q0 + i), vk, d0);
                        d1 = _mm512_fmadd_ps(_mm512_loadu_ps(q1 + i), vk, d1);
                        d2 = _mm512_fmadd_ps(_mm512_loadu_ps(q2 + i), vk, d2);
                        d3 = _mm512_fmadd_ps(_mm512_loadu_ps(q3 + i), vk, d3);
                    }
                    float r0 = _mm512_reduce_add_ps(d0) * attn_scale;
                    float r1 = _mm512_reduce_add_ps(d1) * attn_scale;
                    float r2 = _mm512_reduce_add_ps(d2) * attn_scale;
                    float r3 = _mm512_reduce_add_ps(d3) * attn_scale;
#else
                    float r0 = dot_f32_simd(q0, ks, hd) * attn_scale;
                    float r1 = dot_f32_simd(q1, ks, hd) * attn_scale;
                    float r2 = dot_f32_simd(q2, ks, hd) * attn_scale;
                    float r3 = dot_f32_simd(q3, ks, hd) * attn_scale;
#endif
                    sc0[size_t(s)] = r0; if (r0 > m0) m0 = r0;
                    sc1[size_t(s)] = r1; if (r1 > m1) m1 = r1;
                    sc2[size_t(s)] = r2; if (r2 > m2) m2 = r2;
                    sc3[size_t(s)] = r3; if (r3 > m3) m3 = r3;
                }
                // Causal upper triangle for the 3 extra positions
                {
                    const float* ks = Kh + size_t(k_shared) * hd;
                    float r1 = dot_f32_simd(q1, ks, hd) * attn_scale; sc1[size_t(k_shared)] = r1; if (r1 > m1) m1 = r1;
                    float r2 = dot_f32_simd(q2, ks, hd) * attn_scale; sc2[size_t(k_shared)] = r2; if (r2 > m2) m2 = r2;
                    float r3 = dot_f32_simd(q3, ks, hd) * attn_scale; sc3[size_t(k_shared)] = r3; if (r3 > m3) m3 = r3;
                }
                {
                    const float* ks = Kh + size_t(k_shared + 1) * hd;
                    float r2 = dot_f32_simd(q2, ks, hd) * attn_scale; sc2[size_t(k_shared + 1)] = r2; if (r2 > m2) m2 = r2;
                    float r3 = dot_f32_simd(q3, ks, hd) * attn_scale; sc3[size_t(k_shared + 1)] = r3; if (r3 > m3) m3 = r3;
                }
                {
                    const float* ks = Kh + size_t(k_shared + 2) * hd;
                    float r3 = dot_f32_simd(q3, ks, hd) * attn_scale; sc3[size_t(k_shared + 2)] = r3; if (r3 > m3) m3 = r3;
                }
                float iv0 = 1.0f / exp_sub_max_sum_simd(sc0.data(), k_shared + 0, m0);
                float iv1 = 1.0f / exp_sub_max_sum_simd(sc1.data(), k_shared + 1, m1);
                float iv2 = 1.0f / exp_sub_max_sum_simd(sc2.data(), k_shared + 2, m2);
                float iv3 = 1.0f / exp_sub_max_sum_simd(sc3.data(), k_shared + 3, m3);
                std::memset(o0, 0, sizeof(o0)); std::memset(o1, 0, sizeof(o1));
                std::memset(o2, 0, sizeof(o2)); std::memset(o3, 0, sizeof(o3));
                for (int s = 0; s < k_shared; ++s) {
                    const float* vs = Vh + size_t(s) * hd;
                    float w0 = sc0[size_t(s)] * iv0, w1 = sc1[size_t(s)] * iv1;
                    float w2 = sc2[size_t(s)] * iv2, w3 = sc3[size_t(s)] * iv3;
#if defined(__AVX512F__)
                    __m512 vw0 = _mm512_set1_ps(w0), vw1 = _mm512_set1_ps(w1);
                    __m512 vw2 = _mm512_set1_ps(w2), vw3 = _mm512_set1_ps(w3);
                    for (int i = 0; i < hd; i += 16) {
                        __m512 vv = _mm512_loadu_ps(vs + i);
                        _mm512_storeu_ps(o0 + i, _mm512_fmadd_ps(vw0, vv, _mm512_loadu_ps(o0 + i)));
                        _mm512_storeu_ps(o1 + i, _mm512_fmadd_ps(vw1, vv, _mm512_loadu_ps(o1 + i)));
                        _mm512_storeu_ps(o2 + i, _mm512_fmadd_ps(vw2, vv, _mm512_loadu_ps(o2 + i)));
                        _mm512_storeu_ps(o3 + i, _mm512_fmadd_ps(vw3, vv, _mm512_loadu_ps(o3 + i)));
                    }
#else
                    axpy_f32_simd(o0, vs, w0, hd); axpy_f32_simd(o1, vs, w1, hd);
                    axpy_f32_simd(o2, vs, w2, hd); axpy_f32_simd(o3, vs, w3, hd);
#endif
                }
                axpy_f32_simd(o1, Vh + size_t(k_shared) * hd, sc1[size_t(k_shared)] * iv1, hd);
                axpy_f32_simd(o2, Vh + size_t(k_shared) * hd, sc2[size_t(k_shared)] * iv2, hd);
                axpy_f32_simd(o3, Vh + size_t(k_shared) * hd, sc3[size_t(k_shared)] * iv3, hd);
                axpy_f32_simd(o2, Vh + size_t(k_shared + 1) * hd, sc2[size_t(k_shared + 1)] * iv2, hd);
                axpy_f32_simd(o3, Vh + size_t(k_shared + 1) * hd, sc3[size_t(k_shared + 1)] * iv3, hd);
                axpy_f32_simd(o3, Vh + size_t(k_shared + 2) * hd, sc3[size_t(k_shared + 2)] * iv3, hd);
                std::memcpy(O_dst + size_t(t + 0) * o_stride, o0, size_t(hd) * sizeof(float));
                std::memcpy(O_dst + size_t(t + 1) * o_stride, o1, size_t(hd) * sizeof(float));
                std::memcpy(O_dst + size_t(t + 2) * o_stride, o2, size_t(hd) * sizeof(float));
                std::memcpy(O_dst + size_t(t + 3) * o_stride, o3, size_t(hd) * sizeof(float));
            }
            for (; t < q_len; ++t) {
                const float* qt = Q_src + size_t(t) * q_stride;
                const int kl = kv_base + t + 1;
                float mx = -1e30f;
                for (int s = 0; s < kl; ++s) {
                    float r = dot_f32_simd(qt, Kh + size_t(s) * hd, hd) * attn_scale;
                    sc0[size_t(s)] = r; if (r > mx) mx = r;
                }
                float iv = 1.0f / exp_sub_max_sum_simd(sc0.data(), kl, mx);
                std::memset(o0, 0, sizeof(o0));
                for (int s = 0; s < kl; ++s) axpy_f32_simd(o0, Vh + size_t(s) * hd, sc0[size_t(s)] * iv, hd);
                std::memcpy(O_dst + size_t(t) * o_stride, o0, size_t(hd) * sizeof(float));
            }
        };

        // Reuse persistent GQA-shared KV & per-Q-head attention scratch (0 heap allocs!)
#if defined(__AVX512F__) && defined(__AVX512BF16__)
        const bool fast_single_bf16 = (n_seqs == 1 && prefix_len == 0 && hd == 128);
        const int single_pairs = (T + 1) / 2;
        const int single_kv_pad = single_pairs * 2;
        if (fast_single_bf16) {
            ensure_cap_u16(s_shared_k_bf,  size_t(cfg.n_kv_heads) * single_kv_pad * 128);
            ensure_cap_u16(s_shared_vp_bf, size_t(cfg.n_kv_heads) * single_pairs * 256);
            if (int(s_q_scratch.size()) < cfg.n_q_heads) s_q_scratch.resize(static_cast<size_t>(cfg.n_q_heads));
        }
        auto& shared_k_bf = s_shared_k_bf;
        auto& shared_vp_bf = s_shared_vp_bf;
        auto& q_scratch = s_q_scratch;
#endif

        for (int l = 0; l < cfg.n_layers; ++l) {
            const auto& lw = layers[size_t(l)];
            auto t0 = prof ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};

            // 1. Pre-attention RMSNorm (parallel over tokens)
            pool.parallel_for(T, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    rms_norm(x.data() + size_t(t) * D, lw.attn_norm.data(), xn.data() + size_t(t) * D, D, cfg.rms_eps);
                }
            });
            if (prof) { t_norm_rope += ms_since(t0); t0 = std::chrono::steady_clock::now(); }

            // 2. Fused async-pipelined Q+K+V on XDNA2 NPU (4 overlapped tiles, 1 bo_a sync!)
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
            if (!xdna->gemm_pipelined_multi(xn.data(), T, D,
                    {{lw.pq.get(), q.data()}, {lw.pk.get(), k.data()}, {lw.pv.get(), v.data()}})) {
                xdna->gemm_cpu(xn.data(), lw.wq.data(), q.data(), T, D, Q_dim);
                xdna->gemm_cpu(xn.data(), lw.wk.data(), k.data(), T, D, KV_dim);
                xdna->gemm_cpu(xn.data(), lw.wv.data(), v.data(), T, D, KV_dim);
            }
#else
            xdna->gemm_cpu(xn.data(), lw.wq.data(), q.data(), T, D, Q_dim);
            xdna->gemm_cpu(xn.data(), lw.wk.data(), k.data(), T, D, KV_dim);
            xdna->gemm_cpu(xn.data(), lw.wv.data(), v.data(), T, D, KV_dim);
#endif
            if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }

            // 3. Per-head QK-Norm + Precomputed NeoX RoPE (parallel over tokens)
            if (rope_cos.empty()) init_rope_table();
            const int half_hd = hd / 2;
            pool.parallel_for(T, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    int pos = std::min(tok_pos[size_t(t)], cfg.max_seq - 1);
                    const float* rc = rope_cos.data() + size_t(pos) * half_hd;
                    const float* rs = rope_sin.data() + size_t(pos) * half_hd;
                    for (int h = 0; h < cfg.n_q_heads; ++h) {
                        float* qh = q.data() + (size_t(t) * cfg.n_q_heads + h) * hd;
                        rms_norm(qh, lw.q_norm.data(), qh, hd, cfg.rms_eps);
                        apply_rope_fast(qh, hd, rc, rs);
                    }
                    for (int h = 0; h < cfg.n_kv_heads; ++h) {
                        float* kh = k.data() + (size_t(t) * cfg.n_kv_heads + h) * hd;
                        rms_norm(kh, lw.k_norm.data(), kh, hd, cfg.rms_eps);
                        apply_rope_fast(kh, hd, rc, rs);
                    }
                }
            });
            if (prof) { t_norm_rope += ms_since(t0); t0 = std::chrono::steady_clock::now(); }

            // 4. Zen 5 AVX-512 BF16 Per-Sequence Causal GQA Attention (with shared-prefix support!)
#if defined(__AVX512F__) && defined(__AVX512BF16__)
            if (fast_single_bf16) {
                // Pack each KV head ONCE directly from strided k/v (2x less work for GQA=2, zero Kh/Vh copies!)
                pool.parallel_for(cfg.n_kv_heads, [&](int h0, int h1) {
                    for (int kvh = h0; kvh < h1; ++kvh) {
                        pack_kv_bf16_128(
                            k.data() + size_t(kvh) * hd, KV_dim,
                            v.data() + size_t(kvh) * hd, KV_dim,
                            T,
                            shared_k_bf.data() + size_t(kvh) * single_kv_pad * 128,
                            shared_vp_bf.data() + size_t(kvh) * single_pairs * 256);
                    }
                });
                pool.parallel_for(cfg.n_q_heads, [&](int h0, int h1) {
                    for (int h = h0; h < h1; ++h) {
                        int kvh = h / gqa;
                        auto& qs = q_scratch[static_cast<size_t>(h)];
                        attn_head_bf16_128_prepacked(
                            q.data() + size_t(h) * hd, Q_dim, T,
                            shared_k_bf.data() + size_t(kvh) * single_kv_pad * 128,
                            shared_vp_bf.data() + size_t(kvh) * single_pairs * 256,
                            T,
                            attn_out.data() + size_t(h) * hd, Q_dim,
                            attn_scale, true, 0,
                            qs.q_bf, qs.sc0, qs.sc1, qs.sc2, qs.sc3,
                            qs.wbf0, qs.wbf1, qs.wbf2, qs.wbf3);
                    }
                });
            } else
#endif
            {
                const int total_jobs = (prefix_len > 0 ? (n_seqs + 1) : n_seqs) * cfg.n_q_heads;
                pool.parallel_for(total_jobs, [&](int j0, int j1) {
                    std::vector<float> Kh, Vh, sc0, sc1, sc2, sc3;
                    std::vector<uint16_t> q_bf, k_bf, vp_bf;
                    for (int job = j0; job < j1; ++job) {
                        int h  = job % cfg.n_q_heads;
                        int si = job / cfg.n_q_heads;
                        int kvh = h / gqa;
                        if (prefix_len > 0 && si == n_seqs) {
                            Kh.resize(size_t(prefix_len) * hd);
                            Vh.resize(size_t(prefix_len) * hd);
                            for (int s = 0; s < prefix_len; ++s) {
                                std::memcpy(Kh.data() + size_t(s) * hd, k.data() + (size_t(s) * cfg.n_kv_heads + kvh) * hd, size_t(hd) * sizeof(float));
                                std::memcpy(Vh.data() + size_t(s) * hd, v.data() + (size_t(s) * cfg.n_kv_heads + kvh) * hd, size_t(hd) * sizeof(float));
                            }
                            if (hd == 128) {
                                attn_head_bf16_128(q.data() + size_t(h) * hd, Q_dim, prefix_len,
                                                   Kh.data(), Vh.data(), prefix_len,
                                                   attn_out.data() + size_t(h) * hd, Q_dim,
                                                   attn_scale, true, 0,
                                                   q_bf, k_bf, vp_bf, sc0, sc1, sc2, sc3);
                            } else {
                                run_causal_head(q.data() + size_t(h) * hd, Q_dim, prefix_len, 0,
                                                Kh.data(), Vh.data(), attn_out.data() + size_t(h) * hd, Q_dim,
                                                sc0, sc1, sc2, sc3);
                            }
                        } else {
                            int off = offsets[size_t(si)];
                            int len = lengths[size_t(si)];
                            int tot_kv = prefix_len + len;
                            Kh.resize(size_t(tot_kv) * hd);
                            Vh.resize(size_t(tot_kv) * hd);
                            for (int s = 0; s < prefix_len; ++s) {
                                std::memcpy(Kh.data() + size_t(s) * hd, k.data() + (size_t(s) * cfg.n_kv_heads + kvh) * hd, size_t(hd) * sizeof(float));
                                std::memcpy(Vh.data() + size_t(s) * hd, v.data() + (size_t(s) * cfg.n_kv_heads + kvh) * hd, size_t(hd) * sizeof(float));
                            }
                            for (int s = 0; s < len; ++s) {
                                std::memcpy(Kh.data() + size_t(prefix_len + s) * hd, k.data() + (size_t(off + s) * cfg.n_kv_heads + kvh) * hd, size_t(hd) * sizeof(float));
                                std::memcpy(Vh.data() + size_t(prefix_len + s) * hd, v.data() + (size_t(off + s) * cfg.n_kv_heads + kvh) * hd, size_t(hd) * sizeof(float));
                            }
                            if (hd == 128) {
                                attn_head_bf16_128(q.data() + size_t(off) * Q_dim + size_t(h) * hd, Q_dim, len,
                                                   Kh.data(), Vh.data(), tot_kv,
                                                   attn_out.data() + size_t(off) * Q_dim + size_t(h) * hd, Q_dim,
                                                   attn_scale, true, prefix_len,
                                                   q_bf, k_bf, vp_bf, sc0, sc1, sc2, sc3);
                            } else {
                                run_causal_head(q.data() + size_t(off) * Q_dim + size_t(h) * hd, Q_dim, len, prefix_len,
                                                Kh.data(), Vh.data(), attn_out.data() + size_t(off) * Q_dim + size_t(h) * hd, Q_dim,
                                                sc0, sc1, sc2, sc3);
                            }
                        }
                    }
                });
            }
            if (prof) { t_attn += ms_since(t0); t0 = std::chrono::steady_clock::now(); }

            // 5. O projection on XDNA2 + residual
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
            if (!xdna->gemm_pipelined(attn_out.data(), lw.po.get(), proj.data(), T, Q_dim)) {
                xdna->gemm_cpu(attn_out.data(), lw.wo.data(), proj.data(), T, Q_dim, D);
            }
#else
            xdna->gemm_cpu(attn_out.data(), lw.wo.data(), proj.data(), T, Q_dim, D);
#endif
            if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
            pool.parallel_for(T, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* xt = x.data() + size_t(t) * D;
                    add_vec_simd(xt, proj.data() + size_t(t) * D, D);
                    rms_norm(xt, lw.ffn_norm.data(), xn.data() + size_t(t) * D, D, cfg.rms_eps);
                }
            });
            if (prof) { t_act_res += ms_since(t0); t0 = std::chrono::steady_clock::now(); }

            // 6. Fused async-pipelined Gate+Up on XDNA2 (6 overlapped tiles, 1 bo_a sync!)
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
            if (!xdna->gemm_pipelined_multi(xn.data(), T, D,
                    {{lw.pgate.get(), gate.data()}, {lw.pup.get(), up.data()}})) {
                xdna->gemm_cpu(xn.data(), lw.wgate.data(), gate.data(), T, D, F);
                xdna->gemm_cpu(xn.data(), lw.wup.data(),   up.data(),   T, D, F);
            }
#else
            xdna->gemm_cpu(xn.data(), lw.wgate.data(), gate.data(), T, D, F);
            xdna->gemm_cpu(xn.data(), lw.wup.data(),   up.data(),   T, D, F);
#endif
            if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
            pool.parallel_for(T, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    silu_mul_vec_simd(gate.data() + size_t(t) * F, up.data() + size_t(t) * F, F);
                }
            });
            if (prof) { t_act_res += ms_since(t0); t0 = std::chrono::steady_clock::now(); }

            // 7. Down projection on XDNA2 + residual
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
            if (!xdna->gemm_pipelined(gate.data(), lw.pdown.get(), proj.data(), T, F)) {
                xdna->gemm_cpu(gate.data(), lw.wdown.data(), proj.data(), T, F, D);
            }
#else
            xdna->gemm_cpu(gate.data(), lw.wdown.data(), proj.data(), T, F, D);
#endif
            if (prof) { t_gemm += ms_since(t0); t0 = std::chrono::steady_clock::now(); }
            pool.parallel_for(T, [&](int t0, int t1) {
                add_vec_simd(x.data() + size_t(t0) * D, proj.data() + size_t(t0) * D, (t1 - t0) * D);
            });
            if (prof) t_act_res += ms_since(t0);
        }

        if (prof) {
            double tot = ms_since(t_start);
            fprintf(stderr,
                    "[PROF Qwen3 %s] T=%d (n_seqs=%d, prefix=%d, bucket=%d, tiles=%llu) total=%.1fms | "
                    "gemm=%.1fms (packA=%.1f syncA=%.1f xrtWait=%.1f syncC=%.1f unpackC=%.1f) | "
                    "attn=%.1fms normRope=%.1fms actRes=%.1fms\n",
                    is_reranker ? "rerank" : "embed", T, n_seqs, prefix_len, xdna->prof_last_bucket,
                    (unsigned long long)xdna->prof_tiles, tot, t_gemm,
                    xdna->prof_pack_a_ms, xdna->prof_sync_a_ms, xdna->prof_xrt_wait_ms,
                    xdna->prof_sync_c_ms, xdna->prof_unpack_c_ms,
                    t_attn, t_norm_rope, t_act_res);
        }

        // 8. Final RMSNorm on each sequence's last token only
        std::vector<std::vector<float>> out(static_cast<size_t>(n_seqs));
        for (int s = 0; s < n_seqs; ++s) {
            int last_idx = offsets[size_t(s)] + lengths[size_t(s)] - 1;
            out[size_t(s)].resize(static_cast<size_t>(D));
            rms_norm(x.data() + size_t(last_idx) * D, output_norm.data(), out[size_t(s)].data(), D, cfg.rms_eps);
        }
        return out;
    }

    std::vector<float> forward_last_hidden(const std::vector<int32_t>& tokens) {
        return forward_batch_last_hidden({tokens})[0];
    }

    // Batched OpenAI /v1/embeddings: packs all inputs into ONE XDNA2 pass!
    std::vector<std::vector<float>> embed_batch(const std::vector<std::string>& texts, int dimensions, int& out_total_tokens) {
        std::vector<std::vector<int32_t>> seqs(texts.size());
        out_total_tokens = 0;
        for (size_t i = 0; i < texts.size(); ++i) {
            auto toks = tokenizer.encode(texts[i], true);
            if (toks.empty() || toks.back() != tokenizer.id_eot) toks.push_back(tokenizer.id_eot);
            if (int(toks.size()) > cfg.max_seq) toks.resize(size_t(cfg.max_seq));
            out_total_tokens += int(toks.size());
            seqs[i] = std::move(toks);
        }
        auto h_list = forward_batch_last_hidden(seqs);
        int dim = (dimensions > 0 && dimensions < cfg.d_model) ? dimensions : cfg.d_model;
        for (auto& h : h_list) {
            h.resize(size_t(dim));
            double norm2 = 0.0;
            for (float v : h) norm2 += double(v) * double(v);
            float inv = (norm2 > 1e-18) ? float(1.0 / std::sqrt(norm2)) : 0.0f;
            for (float& v : h) v *= inv;
        }
        return h_list;
    }

    std::vector<float> embed_text(const std::string& text, int dimensions, int& out_n_tokens) {
        return embed_batch({text}, dimensions, out_n_tokens)[0];
    }

    // Batched Cohere/Jina /v1/rerank: packs all query+doc pairs into ONE XDNA2 pass!
    std::vector<float> rerank_batch(const std::string& query,
                                    const std::vector<std::string>& documents,
                                    const std::string& instruction,
                                    int& out_total_tokens) {
        std::string inst = instruction.empty()
            ? "Given a web search query, retrieve relevant passages that answer the query"
            : instruction;
        std::vector<std::vector<int32_t>> seqs(documents.size());
        out_total_tokens = 0;
        for (size_t i = 0; i < documents.size(); ++i) {
            std::string prompt =
                "<|im_start|>system\n"
                "Judge whether the Document meets the requirements based on the Query and the Instruct provided. "
                "Note that the answer can only be \"yes\" or \"no\".<|im_end|>\n"
                "<|im_start|>user\n"
                "<Instruct>: " + inst + "\n"
                "<Query>: " + query + "\n"
                "<Document>: " + documents[i] + "<|im_end|>\n"
                "<|im_start|>assistant\n<think>\n\n</think>\n\n";
            auto toks = tokenizer.encode(prompt, true);
            if (int(toks.size()) > cfg.max_seq) toks.resize(size_t(cfg.max_seq));
            out_total_tokens += int(toks.size());
            seqs[i] = std::move(toks);
        }
        auto h_list = forward_batch_last_hidden(seqs);
        const uint16_t* head_w = lm_head.empty() ? tok_embd.data() : lm_head.data();
        const int D = cfg.d_model;
        int32_t iy = (id_yes >= 0 && id_yes < cfg.vocab_size) ? id_yes : 0;
        int32_t in = (id_no  >= 0 && id_no  < cfg.vocab_size) ? id_no  : 1;
        std::vector<float> wy(static_cast<size_t>(D)), wn(static_cast<size_t>(D));
        bf16_to_fp32_vec(head_w + size_t(iy) * D, wy.data(), D, false);
        bf16_to_fp32_vec(head_w + size_t(in) * D, wn.data(), D, false);

        std::vector<float> scores(documents.size());
        for (size_t i = 0; i < documents.size(); ++i) {
            float z_yes = dot_f32_simd(h_list[i].data(), wy.data(), D);
            float z_no  = dot_f32_simd(h_list[i].data(), wn.data(), D);
            float diff = z_yes - z_no;
            scores[i] = (diff > 40.0f) ? 1.0f : ((diff < -40.0f) ? 0.0f : 1.0f / (1.0f + std::exp(-diff)));
        }
        return scores;
    }

    float rerank_pair(const std::string& query, const std::string& document,
                      const std::string& instruction, int& out_n_tokens) {
        return rerank_batch(query, {document}, instruction, out_n_tokens)[0];
    }
};

} // namespace halo::npu
