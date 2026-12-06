#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <functional>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <vector>
#ifdef HALO_USE_ZLIB
#include <zlib.h>
#endif

#include "../tokenizer.hpp"
#include "npu_pool.hpp"
#include "safetensors.hpp"
#include "xdna_engine.hpp"

namespace halo::npu {

// ============================================================================
// Phase 4: Embedded FLUX.2-klein-4B Image Generation on Shared XDNA2 NPU
//
// 100% open-source weights (Apache-2.0 black-forest-labs/FLUX.2-klein-4B +
// MIT madebyollin/taef2):
//  - Qwen3-4B text encoder (layers 0..26 -> concat hidden states [9, 18, 27]
//    into [512, 7680]) on Shared Xdna1024Engine
//  - FLUX.2-klein-4B DiT (5 double-stream + 20 single-stream blocks, d=3072,
//    24H, hd=128, ffn=9216, 4D interleaved RoPE, 4-step distilled rectified
//    flow, ZERO padding waste on Xdna1024Engine!)
//  - Step-level preemption hook (yields to HIGH/NORMAL NPU work between steps)
//  - TAEF2 tiny latent decoder (NHWC AVX-512 FMA Conv3x3) + zero-dep PNG/Base64
// ============================================================================
struct Flux2KleinNpuModel {
    // Qwen3-4B text encoder (only layers 0..26 needed for [9, 18, 27]!)
    static constexpr int TXT_LAYERS   = 27;
    static constexpr int TXT_DIM      = 2560;
    static constexpr int TXT_Q_HEADS  = 32;
    static constexpr int TXT_KV_HEADS = 8;
    static constexpr int TXT_HD       = 128;
    static constexpr int TXT_FFN      = 9728;
    static constexpr int TXT_SEQ_LEN  = 512;
    static constexpr float TXT_EPS    = 1e-6f;
    static constexpr float TXT_ROPE   = 1000000.0f;
    static constexpr int32_t TXT_PAD_ID = 151643; // <|endoftext|>

    // FLUX.2-klein-4B DiT
    static constexpr int DIT_DIM      = 3072;
    static constexpr int DIT_HEADS    = 24;
    static constexpr int DIT_HD       = 128;
    static constexpr int DIT_FFN      = 9216;
    static constexpr int DIT_DOUBLE   = 5;
    static constexpr int DIT_SINGLE   = 20;
    static constexpr int DIT_IN_CH    = 128;  // 32 * 2 * 2 patchified
    static constexpr int DIT_JOINT    = 7680; // 3 * 2560
    static constexpr float DIT_EPS    = 1e-6f;
    static constexpr float DIT_ROPE   = 2000.0f;

    Xdna1024Engine* xdna = nullptr;
    halo::Qwen4Tokenizer tok;
    int txt_vocab = 151936;
    bool loaded = false;

    struct WeightMat {
        int N = 0, K = 0;
        std::vector<uint16_t> bf16;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        std::unique_ptr<Xdna1024Engine::PinnedMatrix> xdna_pm;
#endif
    };

    // --- Qwen3-4B Text Encoder ---
    std::vector<uint16_t> txt_embed_bf16; // [vocab, 2560]
    std::vector<float> txt_rope_cos, txt_rope_sin; // [512, 64]
    struct TxtLayer {
        std::vector<float> in_norm, post_norm, q_norm, k_norm;
        WeightMat q_w, k_w, v_w, o_w, gate_w, up_w, down_w;
    };
    std::vector<TxtLayer> txt_layers;

    // --- FLUX.2-klein-4B DiT ---
    std::vector<float> t_lin1_w; // [3072, 256]
    std::vector<float> t_lin2_w; // [3072, 3072]
    std::vector<float> mod_img_w; // [18432, 3072]
    std::vector<float> mod_txt_w; // [18432, 3072]
    std::vector<float> mod_sng_w; // [9216, 3072]
    std::vector<float> norm_out_w; // [6144, 3072]
    std::vector<float> x_emb_w;    // [3072, 128]
    std::vector<float> proj_out_w; // [128, 3072]
    WeightMat ctx_emb_w;           // [3072, 7680]

    struct DoubleBlock {
        WeightMat to_q, to_k, to_v, to_out;
        WeightMat add_q, add_k, add_v, add_out;
        std::vector<float> norm_q, norm_k, norm_add_q, norm_add_k;
        WeightMat ff_in, ff_out;
        WeightMat ff_ctx_in, ff_ctx_out;
    };
    std::vector<DoubleBlock> double_blocks;

    struct SingleBlock {
        // Split qkv_mlp [27648, 3072] into 5 direct projections & to_out [3072, 12288] into 2
        // (zero extra BOs, eliminates 120MB qkv_mlp_out + 53MB cat_out + all memcpy passes!)
        WeightMat w_q, w_k, w_v, w_gate, w_up;
        WeightMat w_out_attn, w_out_mlp;
        std::vector<float> norm_q, norm_k;
    };
    std::vector<SingleBlock> single_blocks;

    // --- TAEF2 Tiny Decoder (NHWC-friendly weights) ---
    struct TaefConv3 {
        int cin = 0, cout = 0;
        // Transposed layout [9][cin][cout] for pure AVX-512 FMA accumulation!
        std::vector<float> w_kio;
        std::vector<float> b;
    };
    struct TaefBlock {
        bool has_pool = false;
        std::vector<float> p0_w; // [64][256] (in->256)
        std::vector<float> gn_w, gn_b; // [256]
        std::vector<float> p3_w; // [256][64] (256->64)
        TaefConv3 c0, c2, c4;
    };
    TaefConv3 tae_in;             // decoder.layers.0 (32 -> 64)
    TaefBlock tae_b0[3];          // decoder.layers.2,3,4 (with pool)
    TaefConv3 tae_up1;            // decoder.layers.6 (64 -> 64, no bias)
    TaefBlock tae_b1[3];          // decoder.layers.7,8,9
    TaefConv3 tae_up2;            // decoder.layers.11 (64 -> 64, no bias)
    TaefBlock tae_b2[3];          // decoder.layers.12,13,14
    TaefConv3 tae_up3;            // decoder.layers.16 (64 -> 64, no bias)
    TaefBlock tae_b3;             // decoder.layers.17
    TaefConv3 tae_out;            // decoder.layers.18 (64 -> 3)

    static inline float silu_f32(float x) { return x / (1.0f + std::exp(-x)); }

    bool pin_raw_bf16(std::vector<uint16_t>&& tmp, WeightMat& wm, int N, int K, bool prefer_tile3072) {
        (void)prefer_tile3072;
        wm.N = N;
        wm.K = K;
        bool pinned = false;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        if (xdna && xdna->dev && xdna->dev->info.open_ok) {
            wm.xdna_pm = xdna->pin_weight_padded(tmp, N, K, prefer_tile3072);
            pinned = (wm.xdna_pm != nullptr);
        }
#endif
        if (!pinned) wm.bf16 = std::move(tmp);
        return true;
    }

    bool load_weight_mat(const SafetensorsArchive& st, const std::string& name, WeightMat& wm,
                         int expected_N, int expected_K, bool prefer_tile3072 = false) {
        std::vector<uint16_t> tmp;
        if (!st.read_bf16(name, tmp) || int(tmp.size()) != expected_N * expected_K) {
            fprintf(stderr, "[helios-npu] FLUX2 missing/bad tensor: %s (got %zu, exp %d*%d)\n",
                    name.c_str(), tmp.size(), expected_N, expected_K);
            return false;
        }
        return pin_raw_bf16(std::move(tmp), wm, expected_N, expected_K, prefer_tile3072);
    }

    static bool load_taef_conv3(const SafetensorsArchive& st, const std::string& prefix,
                                int cin, int cout, bool has_bias, TaefConv3& c) {
        std::vector<float> w;
        if (!st.read_f32(prefix + ".weight", w) || int(w.size()) != cout * cin * 9) return false;
        c.cin = cin; c.cout = cout;
        c.w_kio.resize(size_t(9) * cin * cout);
        for (int oc = 0; oc < cout; ++oc) {
            for (int ic = 0; ic < cin; ++ic) {
                for (int k = 0; k < 9; ++k) {
                    c.w_kio[(size_t(k) * cin + ic) * cout + oc] = w[(size_t(oc) * cin + ic) * 9 + k];
                }
            }
        }
        if (has_bias) {
            if (!st.read_f32(prefix + ".bias", c.b) || int(c.b.size()) != cout) return false;
        } else {
            c.b.assign(static_cast<size_t>(cout), 0.0f);
        }
        return true;
    }

    static bool load_taef_block(const SafetensorsArchive& st, int layer_idx, bool has_pool, TaefBlock& blk) {
        std::string p = "decoder.layers." + std::to_string(layer_idx);
        blk.has_pool = has_pool;
        if (!load_taef_conv3(st, p + ".conv.0", 64, 64, true, blk.c0) ||
            !load_taef_conv3(st, p + ".conv.2", 64, 64, true, blk.c2) ||
            !load_taef_conv3(st, p + ".conv.4", 64, 64, true, blk.c4)) {
            return false;
        }
        if (has_pool) {
            std::vector<float> w0, w3;
            if (!st.read_f32(p + ".pool.0.weight", w0) ||
                !st.read_f32(p + ".pool.1.weight", blk.gn_w) ||
                !st.read_f32(p + ".pool.1.bias",   blk.gn_b) ||
                !st.read_f32(p + ".pool.3.weight", w3)) {
                return false;
            }
            // Transpose [256, 64] -> [64, 256] and [64, 256] -> [256, 64]
            blk.p0_w.resize(64 * 256);
            for (int o = 0; o < 256; ++o)
                for (int i = 0; i < 64; ++i) blk.p0_w[size_t(i) * 256 + o] = w0[size_t(o) * 64 + i];
            blk.p3_w.resize(256 * 64);
            for (int o = 0; o < 64; ++o)
                for (int i = 0; i < 256; ++i) blk.p3_w[size_t(i) * 64 + o] = w3[size_t(o) * 256 + i];
        }
        return true;
    }

    bool load_dir(const std::string& model_dir, Xdna1024Engine* engine) {
        xdna = engine;
        auto t0 = std::chrono::steady_clock::now();

        // 1. Tokenizer
        if (!load_hf_bpe_tokenizer(model_dir + "/tokenizer", tok)) {
            fprintf(stderr, "[helios-npu] FLUX2 failed to load tokenizer from %s/tokenizer\n", model_dir.c_str());
            return false;
        }

        // Precompute Qwen3-4B RoPE table [512, 64]
        constexpr int HALF = TXT_HD / 2;
        txt_rope_cos.resize(size_t(TXT_SEQ_LEN) * HALF);
        txt_rope_sin.resize(size_t(TXT_SEQ_LEN) * HALF);
        for (int p = 0; p < TXT_SEQ_LEN; ++p) {
            for (int i = 0; i < HALF; ++i) {
                double f = 1.0 / std::pow(double(TXT_ROPE), double(2 * i) / double(TXT_HD));
                double a = double(p) * f;
                txt_rope_cos[size_t(p) * HALF + i] = float(std::cos(a));
                txt_rope_sin[size_t(p) * HALF + i] = float(std::sin(a));
            }
        }

        // 2. Qwen3-4B Text Encoder (layers 0..26 only!)
        {
            SafetensorsArchive te;
            if (!te.load_path(model_dir + "/text_encoder")) {
                fprintf(stderr, "[helios-npu] FLUX2 failed to load text_encoder safetensors\n");
                return false;
            }
            if (!te.read_bf16("model.embed_tokens.weight", txt_embed_bf16)) return false;
            txt_vocab = int(txt_embed_bf16.size() / TXT_DIM);
            txt_layers.resize(TXT_LAYERS);
            for (int i = 0; i < TXT_LAYERS; ++i) {
                std::string p = "model.layers." + std::to_string(i) + ".";
                auto& L = txt_layers[size_t(i)];
                if (!te.read_f32(p + "input_layernorm.weight",          L.in_norm) ||
                    !te.read_f32(p + "post_attention_layernorm.weight", L.post_norm) ||
                    !te.read_f32(p + "self_attn.q_norm.weight",         L.q_norm) ||
                    !te.read_f32(p + "self_attn.k_norm.weight",         L.k_norm)) return false;
                if (!load_weight_mat(te, p + "self_attn.q_proj.weight", L.q_w,    TXT_Q_HEADS * TXT_HD, TXT_DIM) ||
                    !load_weight_mat(te, p + "self_attn.k_proj.weight", L.k_w,    TXT_KV_HEADS * TXT_HD, TXT_DIM) ||
                    !load_weight_mat(te, p + "self_attn.v_proj.weight", L.v_w,    TXT_KV_HEADS * TXT_HD, TXT_DIM) ||
                    !load_weight_mat(te, p + "self_attn.o_proj.weight", L.o_w,    TXT_DIM, TXT_Q_HEADS * TXT_HD) ||
                    !load_weight_mat(te, p + "mlp.gate_proj.weight",    L.gate_w, TXT_FFN, TXT_DIM) ||
                    !load_weight_mat(te, p + "mlp.up_proj.weight",      L.up_w,   TXT_FFN, TXT_DIM) ||
                    !load_weight_mat(te, p + "mlp.down_proj.weight",    L.down_w, TXT_DIM, TXT_FFN)) return false;
            }
        }

        // 3. FLUX.2-klein-4B DiT Transformer
        {
            SafetensorsArchive dt;
            if (!dt.load_path(model_dir + "/transformer")) {
                fprintf(stderr, "[helios-npu] FLUX2 failed to load transformer safetensors\n");
                return false;
            }
            if (!dt.read_f32("time_guidance_embed.timestep_embedder.linear_1.weight", t_lin1_w) ||
                !dt.read_f32("time_guidance_embed.timestep_embedder.linear_2.weight", t_lin2_w) ||
                !dt.read_f32("double_stream_modulation_img.linear.weight", mod_img_w) ||
                !dt.read_f32("double_stream_modulation_txt.linear.weight", mod_txt_w) ||
                !dt.read_f32("single_stream_modulation.linear.weight",     mod_sng_w) ||
                !dt.read_f32("norm_out.linear.weight",                     norm_out_w) ||
                !dt.read_f32("x_embedder.weight",                          x_emb_w) ||
                !dt.read_f32("proj_out.weight",                            proj_out_w) ||
                !load_weight_mat(dt, "context_embedder.weight", ctx_emb_w, DIT_DIM, DIT_JOINT)) return false;

            double_blocks.resize(DIT_DOUBLE);
            for (int i = 0; i < DIT_DOUBLE; ++i) {
                std::string p = "transformer_blocks." + std::to_string(i) + ".";
                auto& B = double_blocks[size_t(i)];
                if (!dt.read_f32(p + "attn.norm_q.weight",       B.norm_q) ||
                    !dt.read_f32(p + "attn.norm_k.weight",       B.norm_k) ||
                    !dt.read_f32(p + "attn.norm_added_q.weight", B.norm_add_q) ||
                    !dt.read_f32(p + "attn.norm_added_k.weight", B.norm_add_k)) return false;
                if (!load_weight_mat(dt, p + "attn.to_q.weight",       B.to_q,       DIT_DIM, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "attn.to_k.weight",       B.to_k,       DIT_DIM, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "attn.to_v.weight",       B.to_v,       DIT_DIM, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "attn.to_out.0.weight",   B.to_out,     DIT_DIM, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "attn.add_q_proj.weight", B.add_q,      DIT_DIM, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "attn.add_k_proj.weight", B.add_k,      DIT_DIM, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "attn.add_v_proj.weight", B.add_v,      DIT_DIM, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "attn.to_add_out.weight", B.add_out,    DIT_DIM, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "ff.linear_in.weight",         B.ff_in,      DIT_FFN * 2, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "ff.linear_out.weight",        B.ff_out,     DIT_DIM, DIT_FFN, true) ||
                    !load_weight_mat(dt, p + "ff_context.linear_in.weight", B.ff_ctx_in,  DIT_FFN * 2, DIT_DIM, true) ||
                    !load_weight_mat(dt, p + "ff_context.linear_out.weight",B.ff_ctx_out, DIT_DIM, DIT_FFN, true)) return false;
            }

            single_blocks.resize(DIT_SINGLE);
            for (int i = 0; i < DIT_SINGLE; ++i) {
                std::string p = "single_transformer_blocks." + std::to_string(i) + ".";
                auto& B = single_blocks[size_t(i)];
                if (!dt.read_f32(p + "attn.norm_q.weight", B.norm_q) ||
                    !dt.read_f32(p + "attn.norm_k.weight", B.norm_k)) return false;

                // Split fused qkv_mlp [27648, 3072] into Q, K, V, gate, up
                std::vector<uint16_t> qm;
                if (!dt.read_bf16(p + "attn.to_qkv_mlp_proj.weight", qm) ||
                    int(qm.size()) != (3 * DIT_DIM + 2 * DIT_FFN) * DIT_DIM) return false;
                auto slice_rows = [&](int r0, int nr) {
                    return std::vector<uint16_t>(qm.begin() + size_t(r0) * DIT_DIM,
                                                 qm.begin() + size_t(r0 + nr) * DIT_DIM);
                };
                if (!pin_raw_bf16(slice_rows(0 * DIT_DIM, DIT_DIM), B.w_q, DIT_DIM, DIT_DIM, true) ||
                    !pin_raw_bf16(slice_rows(1 * DIT_DIM, DIT_DIM), B.w_k, DIT_DIM, DIT_DIM, true) ||
                    !pin_raw_bf16(slice_rows(2 * DIT_DIM, DIT_DIM), B.w_v, DIT_DIM, DIT_DIM, true) ||
                    !pin_raw_bf16(slice_rows(3 * DIT_DIM, DIT_FFN), B.w_gate, DIT_FFN, DIT_DIM, true) ||
                    !pin_raw_bf16(slice_rows(3 * DIT_DIM + DIT_FFN, DIT_FFN), B.w_up, DIT_FFN, DIT_DIM, true)) return false;
                qm.clear(); qm.shrink_to_fit();

                // Split fused to_out [3072, 12288] into w_out_attn [3072, 3072] + w_out_mlp [3072, 9216]
                std::vector<uint16_t> to;
                if (!dt.read_bf16(p + "attn.to_out.weight", to) ||
                    int(to.size()) != DIT_DIM * (DIT_DIM + DIT_FFN)) return false;
                std::vector<uint16_t> oa(size_t(DIT_DIM) * DIT_DIM);
                std::vector<uint16_t> om(size_t(DIT_DIM) * DIT_FFN);
                constexpr int K_TOT = DIT_DIM + DIT_FFN;
                for (int r = 0; r < DIT_DIM; ++r) {
                    const uint16_t* src = to.data() + size_t(r) * K_TOT;
                    std::memcpy(oa.data() + size_t(r) * DIT_DIM, src, size_t(DIT_DIM) * sizeof(uint16_t));
                    std::memcpy(om.data() + size_t(r) * DIT_FFN, src + DIT_DIM, size_t(DIT_FFN) * sizeof(uint16_t));
                }
                to.clear(); to.shrink_to_fit();
                if (!pin_raw_bf16(std::move(oa), B.w_out_attn, DIT_DIM, DIT_DIM, true) ||
                    !pin_raw_bf16(std::move(om), B.w_out_mlp,  DIT_DIM, DIT_FFN, true)) return false;
            }
        }

        // 4. TAEF2 Tiny Decoder
        {
            SafetensorsArchive vae;
            if (!vae.add_file(model_dir + "/taef2.safetensors")) {
                fprintf(stderr, "[helios-npu] FLUX2 failed to load taef2.safetensors\n");
                return false;
            }
            if (!load_taef_conv3(vae, "decoder.layers.0", 32, 64, true, tae_in) ||
                !load_taef_block(vae, 2, true,  tae_b0[0]) ||
                !load_taef_block(vae, 3, true,  tae_b0[1]) ||
                !load_taef_block(vae, 4, true,  tae_b0[2]) ||
                !load_taef_conv3(vae, "decoder.layers.6", 64, 64, false, tae_up1) ||
                !load_taef_block(vae, 7, false, tae_b1[0]) ||
                !load_taef_block(vae, 8, false, tae_b1[1]) ||
                !load_taef_block(vae, 9, false, tae_b1[2]) ||
                !load_taef_conv3(vae, "decoder.layers.11", 64, 64, false, tae_up2) ||
                !load_taef_block(vae, 12, false, tae_b2[0]) ||
                !load_taef_block(vae, 13, false, tae_b2[1]) ||
                !load_taef_block(vae, 14, false, tae_b2[2]) ||
                !load_taef_conv3(vae, "decoder.layers.16", 64, 64, false, tae_up3) ||
                !load_taef_block(vae, 17, false, tae_b3) ||
                !load_taef_conv3(vae, "decoder.layers.18", 64, 3, true, tae_out)) {
                fprintf(stderr, "[helios-npu] FLUX2 failed to load taef2 decoder layers\n");
                return false;
            }
        }

        loaded = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-npu] Loaded flux2-klein-4b (Qwen3-4B 27L + DiT 5D+20S + TAEF2) in %.1f ms\n", ms);
        return true;
    }

    // ---- Shared XDNA2 Linear Helpers ----
    void linear_multi(const float* A, int M, int K,
                      const std::vector<std::pair<WeightMat*, float*>>& outs,
                      bool accum_out = false) {
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        if (xdna && M >= 2) {
            std::vector<std::pair<Xdna1024Engine::PinnedMatrix*, float*>> xouts;
            bool all_ok = true;
            for (const auto& o : outs) {
                if (!o.first || !o.first->xdna_pm) { all_ok = false; break; }
                xouts.push_back({o.first->xdna_pm.get(), o.second});
            }
            if (all_ok && xdna->gemm_pipelined_multi(A, M, K, xouts, accum_out)) return;
        }
#endif
        for (const auto& o : outs) {
            if (xdna && !o.first->bf16.empty()) {
                if (!accum_out) {
                    xdna->gemm_cpu(A, o.first->bf16.data(), o.second, M, K, o.first->N);
                } else {
                    std::vector<float> tmp(size_t(M) * o.first->N);
                    xdna->gemm_cpu(A, o.first->bf16.data(), tmp.data(), M, K, o.first->N);
                    add_vec_simd(o.second, tmp.data(), M * o.first->N);
                }
            }
        }
    }

    void linear_one(const float* A, int M, WeightMat& W, float* C, bool accum_out = false) {
        linear_multi(A, M, W.K, {{&W, C}}, accum_out);
    }

    static void linear_f32_cpu(const float* x, const float* W, float* y, int M, int N, int K) {
        NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float* xr = x + size_t(m) * K;
                float* yr = y + size_t(m) * N;
                for (int n = 0; n < N; ++n) {
                    yr[n] = dot_f32_simd(xr, W + size_t(n) * K, K);
                }
            }
        });
    }

    static void rms_norm_rows(const float* x, float* y, int M, int D, const float* w, float eps) {
        NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float* xr = x + size_t(m) * D;
                float* yr = y + size_t(m) * D;
                float ss = dot_f32_simd(xr, xr, D);
                float inv = 1.0f / std::sqrt(ss / float(D) + eps);
                for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
            }
        });
    }

    // LayerNorm(elementwise_affine=False) + AdaLN modulation: (1 + scale) * LN(x) + shift
    static void adaln_rows(const float* x, float* y, int M, int D,
                           const float* scale, const float* shift, float eps) {
        NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float* xr = x + size_t(m) * D;
                float* yr = y + size_t(m) * D;
#if defined(__AVX512F__)
                __m512 vsum = _mm512_setzero_ps();
                int i = 0;
                for (; i + 15 < D; i += 16) vsum = _mm512_add_ps(vsum, _mm512_loadu_ps(xr + i));
                float mean = _mm512_reduce_add_ps(vsum);
                for (; i < D; ++i) mean += xr[i];
                mean /= float(D);
                __m512 vmean = _mm512_set1_ps(mean);
                __m512 vvar = _mm512_setzero_ps();
                i = 0;
                for (; i + 15 < D; i += 16) {
                    __m512 d = _mm512_sub_ps(_mm512_loadu_ps(xr + i), vmean);
                    vvar = _mm512_fmadd_ps(d, d, vvar);
                }
                float var = _mm512_reduce_add_ps(vvar);
                for (; i < D; ++i) { float d = xr[i] - mean; var += d * d; }
                float inv = 1.0f / std::sqrt(var / float(D) + eps);
                __m512 vinv = _mm512_set1_ps(inv);
                __m512 vone = _mm512_set1_ps(1.0f);
                i = 0;
                for (; i + 15 < D; i += 16) {
                    __m512 xn = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(xr + i), vmean), vinv);
                    __m512 sc = _mm512_add_ps(vone, _mm512_loadu_ps(scale + i));
                    _mm512_storeu_ps(yr + i, _mm512_fmadd_ps(xn, sc, _mm512_loadu_ps(shift + i)));
                }
                for (; i < D; ++i) yr[i] = ((xr[i] - mean) * inv) * (1.0f + scale[i]) + shift[i];
#else
                double mean = 0.0;
                for (int i = 0; i < D; ++i) mean += xr[i];
                mean /= double(D);
                double var = 0.0;
                for (int i = 0; i < D; ++i) { double d = xr[i] - mean; var += d * d; }
                float inv = float(1.0 / std::sqrt(var / double(D) + double(eps)));
                for (int i = 0; i < D; ++i) {
                    yr[i] = float((xr[i] - mean) * inv) * (1.0f + scale[i]) + shift[i];
                }
#endif
            }
        });
    }

    static void gated_add_rows(float* H, const float* P, const float* gate, int M, int D) {
        NpuThreadPool::global().parallel_for(M, [&](int s0, int s1) {
            for (int s = s0; s < s1; ++s) {
                float* h = H + size_t(s) * D;
                const float* p = P + size_t(s) * D;
#if defined(__AVX512F__)
                int d = 0;
                for (; d + 15 < D; d += 16) {
                    __m512 vh = _mm512_loadu_ps(h + d);
                    __m512 vp = _mm512_loadu_ps(p + d);
                    __m512 vg = _mm512_loadu_ps(gate + d);
                    _mm512_storeu_ps(h + d, _mm512_fmadd_ps(vg, vp, vh));
                }
                for (; d < D; ++d) h[d] += gate[d] * p[d];
#else
                for (int d = 0; d < D; ++d) h[d] += gate[d] * p[d];
#endif
            }
        });
    }

    // ========================================================================
    // 1. Qwen3-4B Text Encoder (layers 0..26 -> concat [9, 18, 27] => [S_txt, 7680])
    // ========================================================================
    int encode_prompt(const std::string& prompt, std::vector<float>& out_embeds) {
        std::string templated = "<|im_start|>user\n" + prompt + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n";
        std::vector<int32_t> ids = tok.encode(templated);
        int real_len = std::min(int(ids.size()), TXT_SEQ_LEN);
        int S = std::min(TXT_SEQ_LEN, std::max(4, ((real_len + 3) / 4) * 4));
        ids.resize(static_cast<size_t>(S), TXT_PAD_ID);
        const int q_dim  = TXT_Q_HEADS * TXT_HD;  // 4096
        const int kv_dim = TXT_KV_HEADS * TXT_HD; // 1024
        const int kv_grp = TXT_Q_HEADS / TXT_KV_HEADS; // 4
        const float scale = 1.0f / std::sqrt(float(TXT_HD));
        constexpr int HALF = TXT_HD / 2;

        std::vector<float> H(size_t(S) * TXT_DIM);
        for (int t = 0; t < S; ++t) {
            int tid = std::max(0, std::min(int(ids[size_t(t)]), txt_vocab - 1));
            bf16_to_fp32_vec(txt_embed_bf16.data() + size_t(tid) * TXT_DIM, H.data() + size_t(t) * TXT_DIM, TXT_DIM, false);
        }

        out_embeds.resize(size_t(S) * DIT_JOINT);
        std::vector<float> norm(size_t(S) * TXT_DIM);
        std::vector<float> Q(size_t(S) * q_dim);
        std::vector<float> K(size_t(S) * kv_dim);
        std::vector<float> V(size_t(S) * kv_dim);
        std::vector<float> att(size_t(S) * q_dim);
        std::vector<float> o_out(size_t(S) * TXT_DIM);
        std::vector<float> gate(size_t(S) * TXT_FFN);
        std::vector<float> up(size_t(S) * TXT_FFN);

        auto qk_norm_rope = [&](float* vec, int n_heads, const float* nw, int pos) {
            const float* c = txt_rope_cos.data() + size_t(pos) * HALF;
            const float* s = txt_rope_sin.data() + size_t(pos) * HALF;
            for (int h = 0; h < n_heads; ++h) {
                float* v = vec + size_t(h) * TXT_HD;
                float ss = dot_f32_simd(v, v, TXT_HD);
                float inv = 1.0f / std::sqrt(ss / float(TXT_HD) + TXT_EPS);
                for (int i = 0; i < TXT_HD; ++i) v[i] = v[i] * inv * nw[i];
                for (int i = 0; i < HALF; ++i) {
                    float x0 = v[i], x1 = v[i + HALF];
                    v[i]        = x0 * c[i] - x1 * s[i];
                    v[i + HALF] = x1 * c[i] + x0 * s[i];
                }
            }
        };

        for (int li = 0; li < TXT_LAYERS; ++li) {
            auto& L = txt_layers[size_t(li)];
            rms_norm_rows(H.data(), norm.data(), S, TXT_DIM, L.in_norm.data(), TXT_EPS);
            linear_multi(norm.data(), S, TXT_DIM, {{&L.q_w, Q.data()}, {&L.k_w, K.data()}, {&L.v_w, V.data()}});

            NpuThreadPool::global().parallel_for(S, [&](int p0, int p1) {
                for (int p = p0; p < p1; ++p) {
                    qk_norm_rope(Q.data() + size_t(p) * q_dim,  TXT_Q_HEADS,  L.q_norm.data(), p);
                    qk_norm_rope(K.data() + size_t(p) * kv_dim, TXT_KV_HEADS, L.k_norm.data(), p);
                }
            });

            // Causal GQA with right-padding attention_mask (pad tokens attend only to 0..real_len-1)
            NpuThreadPool::global().parallel_for(TXT_Q_HEADS, [&](int h0, int h1) {
                std::vector<float> sc(static_cast<size_t>(S));
                for (int h = h0; h < h1; ++h) {
                    int kh = h / kv_grp;
                    for (int t = 0; t < S; ++t) {
                        int kend = std::min(t + 1, real_len);
                        const float* qv = Q.data() + size_t(t) * q_dim + size_t(h) * TXT_HD;
                        float mx = -1e30f;
                        for (int k = 0; k < kend; ++k) {
                            float s = dot_f32_simd(qv, K.data() + size_t(k) * kv_dim + size_t(kh) * TXT_HD, TXT_HD) * scale;
                            sc[size_t(k)] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (int k = 0; k < kend; ++k) { sc[size_t(k)] = std::exp(sc[size_t(k)] - mx); sum += sc[size_t(k)]; }
                        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        float* dst = att.data() + size_t(t) * q_dim + size_t(h) * TXT_HD;
                        std::memset(dst, 0, TXT_HD * sizeof(float));
                        for (int k = 0; k < kend; ++k) {
                            axpy_f32_simd(dst, V.data() + size_t(k) * kv_dim + size_t(kh) * TXT_HD, sc[size_t(k)] * inv, TXT_HD);
                        }
                    }
                }
            });

            linear_one(att.data(), S, L.o_w, o_out.data());
            for (size_t i = 0; i < H.size(); ++i) H[i] += o_out[i];

            rms_norm_rows(H.data(), norm.data(), S, TXT_DIM, L.post_norm.data(), TXT_EPS);
            linear_multi(norm.data(), S, TXT_DIM, {{&L.gate_w, gate.data()}, {&L.up_w, up.data()}});
            NpuThreadPool::global().parallel_for(S, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    silu_mul_vec_simd(gate.data() + size_t(t) * TXT_FFN, up.data() + size_t(t) * TXT_FFN, TXT_FFN);
                }
            });
            linear_one(gate.data(), S, L.down_w, o_out.data());
            for (size_t i = 0; i < H.size(); ++i) H[i] += o_out[i];

            // Capture hidden_states[9], [18], [27] (= outputs after 0-based layers 8, 17, 26)
            int slot = (li == 8) ? 0 : ((li == 17) ? 1 : ((li == 26) ? 2 : -1));
            if (slot >= 0) {
                for (int t = 0; t < S; ++t) {
                    std::memcpy(out_embeds.data() + size_t(t) * DIT_JOINT + size_t(slot) * TXT_DIM,
                                H.data() + size_t(t) * TXT_DIM, TXT_DIM * sizeof(float));
                }
            }
        }
        return S;
    }

    // ========================================================================
    // 2. FLUX.2-klein-4B DiT Single Denoising Step (5 double + 20 single blocks)
    // ========================================================================
    // Compute 4D interleaved RoPE [S_tot, 64] (cos, sin) for [txt_ids; img_ids]
    // axes_dims = [32, 32, 32, 32] -> 16 freqs per axis (T, H, W, L), theta = 2000
    static void build_flux2_rope(int S_txt, int H_p, int W_p,
                                 std::vector<float>& cos_out, std::vector<float>& sin_out) {
        const int S_img = H_p * W_p;
        const int S_tot = S_txt + S_img;
        constexpr int HALF = DIT_HD / 2; // 64 (16 per axis)
        cos_out.resize(size_t(S_tot) * HALF);
        sin_out.resize(size_t(S_tot) * HALF);
        double inv_f[16];
        for (int j = 0; j < 16; ++j) inv_f[j] = 1.0 / std::pow(double(DIT_ROPE), double(2 * j) / 32.0);

        auto fill_row = [&](int row, double t, double h, double w, double l) {
            float* c = cos_out.data() + size_t(row) * HALF;
            float* s = sin_out.data() + size_t(row) * HALF;
            double coords[4] = {t, h, w, l};
            for (int ax = 0; ax < 4; ++ax) {
                for (int j = 0; j < 16; ++j) {
                    double a = coords[ax] * inv_f[j];
                    c[ax * 16 + j] = float(std::cos(a));
                    s[ax * 16 + j] = float(std::sin(a));
                }
            }
        };
        // Text IDs: (0, 0, 0, l) for l in 0..S_txt-1
        for (int l = 0; l < S_txt; ++l) fill_row(l, 0.0, 0.0, 0.0, double(l));
        // Image IDs: (0, h, w, 0) for h in 0..H_p-1, w in 0..W_p-1
        for (int y = 0; y < H_p; ++y)
            for (int x = 0; x < W_p; ++x)
                fill_row(S_txt + y * W_p + x, 0.0, double(y), double(x), 0.0);
    }

    // Apply per-head RMSNorm + FLUX.2 interleaved adjacent-pair RoPE (2i, 2i+1)
    static void dit_qk_norm_rope(float* vec, int S, const float* nw,
                                 const float* rope_cos, const float* rope_sin, int rope_row_off) {
        constexpr int HALF = DIT_HD / 2;
        NpuThreadPool::global().parallel_for(S, [&](int s0, int s1) {
            for (int s = s0; s < s1; ++s) {
                const float* c = rope_cos + size_t(rope_row_off + s) * HALF;
                const float* sn = rope_sin + size_t(rope_row_off + s) * HALF;
                for (int h = 0; h < DIT_HEADS; ++h) {
                    float* v = vec + size_t(s) * DIT_DIM + size_t(h) * DIT_HD;
                    float ss = dot_f32_simd(v, v, DIT_HD);
                    float inv = 1.0f / std::sqrt(ss / float(DIT_HD) + DIT_EPS);
                    for (int i = 0; i < DIT_HD; ++i) v[i] = v[i] * inv * nw[i];
                    for (int i = 0; i < HALF; ++i) {
                        float x0 = v[2 * i], x1 = v[2 * i + 1];
                        v[2 * i]     = x0 * c[i] - x1 * sn[i];
                        v[2 * i + 1] = x1 * c[i] + x0 * sn[i];
                    }
                }
            }
        });
    }

    // Zen 5 AVX-512 BF16 bidirectional 24-head attention (S_tot tokens, hd=128)
    // Uses _mm512_dpbf16_ps for BOTH Q@K^T and pair-packed P@V (~3-4x faster than FP32!)
    static void dit_full_attention(const float* Q, const float* K, const float* V, float* out, int S_tot) {
        const float scale = 1.0f / std::sqrt(float(DIT_HD));
        NpuThreadPool::global().parallel_for(DIT_HEADS, [&](int h0, int h1) {
            std::vector<float> Kh(static_cast<size_t>(S_tot) * DIT_HD);
            std::vector<float> Vh(static_cast<size_t>(S_tot) * DIT_HD);
            std::vector<float> sc0, sc1, sc2, sc3;
            std::vector<uint16_t> q_bf, k_bf, vp_bf;
            for (int h = h0; h < h1; ++h) {
                int hoff = h * DIT_HD;
                for (int s = 0; s < S_tot; ++s) {
                    std::memcpy(Kh.data() + size_t(s) * DIT_HD, K + size_t(s) * DIT_DIM + hoff, DIT_HD * sizeof(float));
                    std::memcpy(Vh.data() + size_t(s) * DIT_HD, V + size_t(s) * DIT_DIM + hoff, DIT_HD * sizeof(float));
                }
                attn_head_bf16_128(Q + hoff, DIT_DIM, S_tot,
                                   Kh.data(), Vh.data(), S_tot,
                                   out + hoff, DIT_DIM,
                                   scale, false, 0,
                                   q_bf, k_bf, vp_bf, sc0, sc1, sc2, sc3);
            }
        });
    }

    void run_dit_step(const std::vector<float>& latents_in, int H_p, int W_p,
                      const std::vector<float>& txt_ctx_3072, int S_txt,
                      float sigma,
                      const std::vector<float>& rope_cos, const std::vector<float>& rope_sin,
                      std::vector<float>& noise_pred_out) {
        const int S_img = H_p * W_p;
        const int S_tot = S_txt + S_img;

        // 1. Timestep embedding: Timesteps(256, flip_sin_to_cos=True, downscale_freq_shift=0)
        float t_scaled = sigma * 1000.0f;
        float t_proj[256];
        for (int i = 0; i < 128; ++i) {
            double f = std::exp(-std::log(10000.0) * double(i) / 128.0);
            double a = double(t_scaled) * f;
            t_proj[i]       = float(std::cos(a));
            t_proj[128 + i] = float(std::sin(a));
        }
        std::vector<float> temb1(DIT_DIM), temb(DIT_DIM), temb_silu(DIT_DIM);
        linear_f32_cpu(t_proj, t_lin1_w.data(), temb1.data(), 1, DIT_DIM, 256);
        for (int i = 0; i < DIT_DIM; ++i) temb1[size_t(i)] = silu_f32(temb1[size_t(i)]);
        linear_f32_cpu(temb1.data(), t_lin2_w.data(), temb.data(), 1, DIT_DIM, DIT_DIM);
        for (int i = 0; i < DIT_DIM; ++i) temb_silu[size_t(i)] = silu_f32(temb[size_t(i)]);

        // Global shared modulations
        std::vector<float> m_img(6 * DIT_DIM), m_txt(6 * DIT_DIM), m_sng(3 * DIT_DIM);
        linear_f32_cpu(temb_silu.data(), mod_img_w.data(), m_img.data(), 1, 6 * DIT_DIM, DIT_DIM);
        linear_f32_cpu(temb_silu.data(), mod_txt_w.data(), m_txt.data(), 1, 6 * DIT_DIM, DIT_DIM);
        linear_f32_cpu(temb_silu.data(), mod_sng_w.data(), m_sng.data(), 1, 3 * DIT_DIM, DIT_DIM);

        const float* img_sh_msa = m_img.data() + 0 * DIT_DIM;
        const float* img_sc_msa = m_img.data() + 1 * DIT_DIM;
        const float* img_gt_msa = m_img.data() + 2 * DIT_DIM;
        const float* img_sh_mlp = m_img.data() + 3 * DIT_DIM;
        const float* img_sc_mlp = m_img.data() + 4 * DIT_DIM;
        const float* img_gt_mlp = m_img.data() + 5 * DIT_DIM;

        const float* txt_sh_msa = m_txt.data() + 0 * DIT_DIM;
        const float* txt_sc_msa = m_txt.data() + 1 * DIT_DIM;
        const float* txt_gt_msa = m_txt.data() + 2 * DIT_DIM;
        const float* txt_sh_mlp = m_txt.data() + 3 * DIT_DIM;
        const float* txt_sc_mlp = m_txt.data() + 4 * DIT_DIM;
        const float* txt_gt_mlp = m_txt.data() + 5 * DIT_DIM;

        const float* sng_sh = m_sng.data() + 0 * DIT_DIM;
        const float* sng_sc = m_sng.data() + 1 * DIT_DIM;
        const float* sng_gt = m_sng.data() + 2 * DIT_DIM;

        // 2. Embed image latents [S_img, 128] -> [S_img, 3072]; copy pre-embedded txt [S_txt, 3072]
        std::vector<float> img_h(size_t(S_img) * DIT_DIM);
        linear_f32_cpu(latents_in.data(), x_emb_w.data(), img_h.data(), S_img, DIT_DIM, DIT_IN_CH);
        std::vector<float> txt_h = txt_ctx_3072;

        // Scratch buffers for double blocks
        std::vector<float> n_img(size_t(S_img) * DIT_DIM), n_txt(size_t(S_txt) * DIT_DIM);
        std::vector<float> Q_all(size_t(S_tot) * DIT_DIM), K_all(size_t(S_tot) * DIT_DIM), V_all(size_t(S_tot) * DIT_DIM);
        std::vector<float> att_all(size_t(S_tot) * DIT_DIM);
        std::vector<float> proj_img(size_t(S_img) * DIT_DIM), proj_txt(size_t(S_txt) * DIT_DIM);
        std::vector<float> ff_buf(size_t(std::max(S_img, S_txt)) * (2 * DIT_FFN));
        std::vector<float> ff_act(size_t(std::max(S_img, S_txt)) * DIT_FFN);

        // 3. 5 Double-Stream Blocks
        for (int bi = 0; bi < DIT_DOUBLE; ++bi) {
            auto& B = double_blocks[size_t(bi)];
            adaln_rows(img_h.data(), n_img.data(), S_img, DIT_DIM, img_sc_msa, img_sh_msa, DIT_EPS);
            adaln_rows(txt_h.data(), n_txt.data(), S_txt, DIT_DIM, txt_sc_msa, txt_sh_msa, DIT_EPS);

            // Text QKV goes into [0..S_txt-1], Image QKV goes into [S_txt..S_tot-1]
            linear_multi(n_txt.data(), S_txt, DIT_DIM, {
                {&B.add_q, Q_all.data()}, {&B.add_k, K_all.data()}, {&B.add_v, V_all.data()}
            });
            linear_multi(n_img.data(), S_img, DIT_DIM, {
                {&B.to_q, Q_all.data() + size_t(S_txt) * DIT_DIM},
                {&B.to_k, K_all.data() + size_t(S_txt) * DIT_DIM},
                {&B.to_v, V_all.data() + size_t(S_txt) * DIT_DIM}
            });

            dit_qk_norm_rope(Q_all.data(), S_txt, B.norm_add_q.data(), rope_cos.data(), rope_sin.data(), 0);
            dit_qk_norm_rope(K_all.data(), S_txt, B.norm_add_k.data(), rope_cos.data(), rope_sin.data(), 0);
            dit_qk_norm_rope(Q_all.data() + size_t(S_txt) * DIT_DIM, S_img, B.norm_q.data(), rope_cos.data(), rope_sin.data(), S_txt);
            dit_qk_norm_rope(K_all.data() + size_t(S_txt) * DIT_DIM, S_img, B.norm_k.data(), rope_cos.data(), rope_sin.data(), S_txt);

            dit_full_attention(Q_all.data(), K_all.data(), V_all.data(), att_all.data(), S_tot);

            linear_one(att_all.data() + size_t(S_txt) * DIT_DIM, S_img, B.to_out, proj_img.data());
            linear_one(att_all.data(), S_txt, B.add_out, proj_txt.data());

            gated_add_rows(img_h.data(), proj_img.data(), img_gt_msa, S_img, DIT_DIM);
            gated_add_rows(txt_h.data(), proj_txt.data(), txt_gt_msa, S_txt, DIT_DIM);

            // Image FF (SwiGLU: silu(first 9216) * second 9216)
            adaln_rows(img_h.data(), n_img.data(), S_img, DIT_DIM, img_sc_mlp, img_sh_mlp, DIT_EPS);
            linear_one(n_img.data(), S_img, B.ff_in, ff_buf.data());
            NpuThreadPool::global().parallel_for(S_img, [&](int s0, int s1) {
                for (int s = s0; s < s1; ++s) {
                    const float* src = ff_buf.data() + size_t(s) * (2 * DIT_FFN);
                    float* dst = ff_act.data() + size_t(s) * DIT_FFN;
                    std::memcpy(dst, src, DIT_FFN * sizeof(float));
                    silu_mul_vec_simd(dst, src + DIT_FFN, DIT_FFN);
                }
            });
            linear_one(ff_act.data(), S_img, B.ff_out, proj_img.data());
            gated_add_rows(img_h.data(), proj_img.data(), img_gt_mlp, S_img, DIT_DIM);

            // Text FF
            adaln_rows(txt_h.data(), n_txt.data(), S_txt, DIT_DIM, txt_sc_mlp, txt_sh_mlp, DIT_EPS);
            linear_one(n_txt.data(), S_txt, B.ff_ctx_in, ff_buf.data());
            NpuThreadPool::global().parallel_for(S_txt, [&](int s0, int s1) {
                for (int s = s0; s < s1; ++s) {
                    const float* src = ff_buf.data() + size_t(s) * (2 * DIT_FFN);
                    float* dst = ff_act.data() + size_t(s) * DIT_FFN;
                    std::memcpy(dst, src, DIT_FFN * sizeof(float));
                    silu_mul_vec_simd(dst, src + DIT_FFN, DIT_FFN);
                }
            });
            linear_one(ff_act.data(), S_txt, B.ff_ctx_out, proj_txt.data());
            gated_add_rows(txt_h.data(), proj_txt.data(), txt_gt_mlp, S_txt, DIT_DIM);
        }

        // 4. Concatenate [txt_h; img_h] -> 20 Single-Stream Parallel Blocks
        std::vector<float> H(size_t(S_tot) * DIT_DIM);
        std::memcpy(H.data(), txt_h.data(), size_t(S_txt) * DIT_DIM * sizeof(float));
        std::memcpy(H.data() + size_t(S_txt) * DIT_DIM, img_h.data(), size_t(S_img) * DIT_DIM * sizeof(float));
        txt_h.clear(); img_h.clear();

        std::vector<float> n_all(size_t(S_tot) * DIT_DIM);
        std::vector<float> mlp_gate(size_t(S_tot) * DIT_FFN);
        std::vector<float> mlp_up(size_t(S_tot) * DIT_FFN);
        std::vector<float> sng_proj(size_t(S_tot) * DIT_DIM);

        for (int bi = 0; bi < DIT_SINGLE; ++bi) {
            auto& B = single_blocks[size_t(bi)];
            adaln_rows(H.data(), n_all.data(), S_tot, DIT_DIM, sng_sc, sng_sh, DIT_EPS);

            // Direct zero-copy multi-output XDNA2 ATB GEMM into Q, K, V, mlp_gate, mlp_up!
            linear_multi(n_all.data(), S_tot, DIT_DIM, {
                {&B.w_q, Q_all.data()},
                {&B.w_k, K_all.data()},
                {&B.w_v, V_all.data()},
                {&B.w_gate, mlp_gate.data()},
                {&B.w_up, mlp_up.data()}
            });

            // In-place AVX-512 SwiGLU directly on mlp_gate (zero memcpy!)
            NpuThreadPool::global().parallel_for(S_tot, [&](int s0, int s1) {
                for (int s = s0; s < s1; ++s) {
                    silu_mul_vec_simd(mlp_gate.data() + size_t(s) * DIT_FFN,
                                      mlp_up.data() + size_t(s) * DIT_FFN, DIT_FFN);
                }
            });

            dit_qk_norm_rope(Q_all.data(), S_tot, B.norm_q.data(), rope_cos.data(), rope_sin.data(), 0);
            dit_qk_norm_rope(K_all.data(), S_tot, B.norm_k.data(), rope_cos.data(), rope_sin.data(), 0);
            dit_full_attention(Q_all.data(), K_all.data(), V_all.data(), att_all.data(), S_tot);

            // Direct zero-copy out projection: sng_proj = att_all @ w_out_attn^T + mlp_gate @ w_out_mlp^T
            linear_one(att_all.data(), S_tot, B.w_out_attn, sng_proj.data(), false);
            linear_one(mlp_gate.data(), S_tot, B.w_out_mlp, sng_proj.data(), true);
            gated_add_rows(H.data(), sng_proj.data(), sng_gt, S_tot, DIT_DIM);
        }

        // 5. Final AdaLayerNormContinuous(scale, shift) + proj_out on image slice [S_txt..S_tot-1]
        std::vector<float> no_mod(2 * DIT_DIM);
        linear_f32_cpu(temb_silu.data(), norm_out_w.data(), no_mod.data(), 1, 2 * DIT_DIM, DIT_DIM);
        const float* out_scale = no_mod.data();
        const float* out_shift = no_mod.data() + DIT_DIM;

        std::vector<float> final_h(size_t(S_img) * DIT_DIM);
        adaln_rows(H.data() + size_t(S_txt) * DIT_DIM, final_h.data(), S_img, DIT_DIM, out_scale, out_shift, DIT_EPS);
        noise_pred_out.resize(size_t(S_img) * DIT_IN_CH);
        linear_f32_cpu(final_h.data(), proj_out_w.data(), noise_pred_out.data(), S_img, DIT_IN_CH, DIT_DIM);
    }

    // ========================================================================
    // 3. TAEF2 Tiny Decoder (NHWC AVX-512 FMA Conv3x3 -> RGB [H, W, 3] in [0,1])
    // ========================================================================
    static void taef_conv3_nhwc(const float* in, float* out, int H, int W, const TaefConv3& c, bool relu) {
        const int cin = c.cin, cout = c.cout;
        NpuThreadPool::global().parallel_for(H, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                for (int x = 0; x < W; ++x) {
                    float* dst = out + (size_t(y) * W + x) * cout;
                    if (cout == 64) {
#if defined(__AVX512F__)
                        __m512 a0 = _mm512_loadu_ps(c.b.data() + 0);
                        __m512 a1 = _mm512_loadu_ps(c.b.data() + 16);
                        __m512 a2 = _mm512_loadu_ps(c.b.data() + 32);
                        __m512 a3 = _mm512_loadu_ps(c.b.data() + 48);
                        for (int ky = -1; ky <= 1; ++ky) {
                            int iy = y + ky;
                            if (iy < 0 || iy >= H) continue;
                            for (int kx = -1; kx <= 1; ++kx) {
                                int ix = x + kx;
                                if (ix < 0 || ix >= W) continue;
                                int kidx = (ky + 1) * 3 + (kx + 1);
                                const float* src = in + (size_t(iy) * W + ix) * cin;
                                const float* wk = c.w_kio.data() + size_t(kidx) * cin * 64;
                                for (int ic = 0; ic < cin; ++ic) {
                                    __m512 vx = _mm512_set1_ps(src[ic]);
                                    const float* w = wk + size_t(ic) * 64;
                                    a0 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w + 0),  a0);
                                    a1 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w + 16), a1);
                                    a2 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w + 32), a2);
                                    a3 = _mm512_fmadd_ps(vx, _mm512_loadu_ps(w + 48), a3);
                                }
                            }
                        }
                        if (relu) {
                            __m512 z = _mm512_setzero_ps();
                            a0 = _mm512_max_ps(a0, z); a1 = _mm512_max_ps(a1, z);
                            a2 = _mm512_max_ps(a2, z); a3 = _mm512_max_ps(a3, z);
                        }
                        _mm512_storeu_ps(dst + 0,  a0); _mm512_storeu_ps(dst + 16, a1);
                        _mm512_storeu_ps(dst + 32, a2); _mm512_storeu_ps(dst + 48, a3);
                        continue;
#endif
                    }
                    std::memcpy(dst, c.b.data(), size_t(cout) * sizeof(float));
                    for (int ky = -1; ky <= 1; ++ky) {
                        int iy = y + ky;
                        if (iy < 0 || iy >= H) continue;
                        for (int kx = -1; kx <= 1; ++kx) {
                            int ix = x + kx;
                            if (ix < 0 || ix >= W) continue;
                            int kidx = (ky + 1) * 3 + (kx + 1);
                            const float* src = in + (size_t(iy) * W + ix) * cin;
                            const float* wk = c.w_kio.data() + size_t(kidx) * cin * cout;
                            for (int ic = 0; ic < cin; ++ic) {
                                float vx = src[ic];
                                const float* w = wk + size_t(ic) * cout;
                                for (int oc = 0; oc < cout; ++oc) dst[oc] += vx * w[oc];
                            }
                        }
                    }
                    if (relu) for (int oc = 0; oc < cout; ++oc) if (dst[oc] < 0.0f) dst[oc] = 0.0f;
                }
            }
        });
    }

    static void taef_block_nhwc(std::vector<float>& x, int H, int W, const TaefBlock& blk) {
        const size_t npix = size_t(H) * W;
        if (blk.has_pool) {
            // pool: Conv1x1(64->256) -> GroupNorm(4 groups of 64 ch over H*W) -> ReLU -> Conv1x1(256->64) -> residual
            std::vector<float> mid(npix * 256, 0.0f);
            NpuThreadPool::global().parallel_for(int(npix), [&](int p0, int p1) {
                for (int p = p0; p < p1; ++p) {
                    const float* s = x.data() + size_t(p) * 64;
                    float* d = mid.data() + size_t(p) * 256;
                    for (int ic = 0; ic < 64; ++ic) {
                        axpy_f32_simd(d, blk.p0_w.data() + size_t(ic) * 256, s[ic], 256);
                    }
                }
            });
            // GroupNorm(4, 256, eps=1e-5)
            for (int g = 0; g < 4; ++g) {
                int c0 = g * 64;
                double mean = 0.0;
                for (size_t p = 0; p < npix; ++p) {
                    const float* m = mid.data() + p * 256 + c0;
                    for (int c = 0; c < 64; ++c) mean += m[c];
                }
                mean /= double(npix * 64);
                double var = 0.0;
                for (size_t p = 0; p < npix; ++p) {
                    const float* m = mid.data() + p * 256 + c0;
                    for (int c = 0; c < 64; ++c) { double d = m[c] - mean; var += d * d; }
                }
                float inv = float(1.0 / std::sqrt(var / double(npix * 64) + 1e-5));
                for (size_t p = 0; p < npix; ++p) {
                    float* m = mid.data() + p * 256 + c0;
                    for (int c = 0; c < 64; ++c) {
                        float v = float((m[c] - mean) * inv) * blk.gn_w[size_t(c0 + c)] + blk.gn_b[size_t(c0 + c)];
                        m[c] = (v > 0.0f) ? v : 0.0f;
                    }
                }
            }
            NpuThreadPool::global().parallel_for(int(npix), [&](int p0, int p1) {
                for (int p = p0; p < p1; ++p) {
                    const float* s = mid.data() + size_t(p) * 256;
                    float* d = x.data() + size_t(p) * 64;
                    for (int ic = 0; ic < 256; ++ic) {
                        axpy_f32_simd(d, blk.p3_w.data() + size_t(ic) * 64, s[ic], 64);
                    }
                }
            });
        }
        std::vector<float> t1(npix * 64), t2(npix * 64);
        taef_conv3_nhwc(x.data(), t1.data(), H, W, blk.c0, true);
        taef_conv3_nhwc(t1.data(), t2.data(), H, W, blk.c2, true);
        taef_conv3_nhwc(t2.data(), t1.data(), H, W, blk.c4, false);
        NpuThreadPool::global().parallel_for(H, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                float* row = x.data() + size_t(y) * W * 64;
                const float* tr = t1.data() + size_t(y) * W * 64;
                const int n = W * 64;
                for (int i = 0; i < n; ++i) {
                    float v = row[i] + tr[i];
                    row[i] = (v > 0.0f) ? v : 0.0f;
                }
            }
        });
    }

    static std::vector<float> upsample2x_nhwc(const std::vector<float>& in, int H, int W, int C) {
        std::vector<float> out(size_t(H * 2) * (W * 2) * C);
        NpuThreadPool::global().parallel_for(H, [&](int y0, int y1) {
            for (int y = y0; y < y1; ++y) {
                for (int x = 0; x < W; ++x) {
                    const float* s = in.data() + (size_t(y) * W + x) * C;
                    for (int dy = 0; dy < 2; ++dy) {
                        for (int dx = 0; dx < 2; ++dx) {
                            std::memcpy(out.data() + (size_t(y * 2 + dy) * (W * 2) + (x * 2 + dx)) * C, s, size_t(C) * sizeof(float));
                        }
                    }
                }
            }
        });
        return out;
    }

    void decode_latents_taef2(const std::vector<float>& packed_latents, int H_p, int W_p,
                              std::vector<uint8_t>& rgb_out) const {
        const int Hl = H_p * 2, Wl = W_p * 2; // H/8, W/8
        // Unpatchify [H_p*W_p, 128] -> NHWC [Hl, Wl, 32] + Clamp(tanh(x/3)*3)
        // Channel mapping: ch = c*4 + ph*2 + pw
        std::vector<float> lat(size_t(Hl) * Wl * 32);
        for (int y = 0; y < H_p; ++y) {
            for (int x = 0; x < W_p; ++x) {
                const float* src = packed_latents.data() + (size_t(y) * W_p + x) * 128;
                for (int c = 0; c < 32; ++c) {
                    for (int ph = 0; ph < 2; ++ph) {
                        for (int pw = 0; pw < 2; ++pw) {
                            float v = src[c * 4 + ph * 2 + pw];
                            lat[(size_t(y * 2 + ph) * Wl + (x * 2 + pw)) * 32 + c] = std::tanh(v / 3.0f) * 3.0f;
                        }
                    }
                }
            }
        }

        int H = Hl, W = Wl;
        std::vector<float> cur(size_t(H) * W * 64);
        taef_conv3_nhwc(lat.data(), cur.data(), H, W, tae_in, true);
        for (int i = 0; i < 3; ++i) taef_block_nhwc(cur, H, W, tae_b0[i]);

        auto up = upsample2x_nhwc(cur, H, W, 64); H *= 2; W *= 2;
        cur.resize(size_t(H) * W * 64);
        taef_conv3_nhwc(up.data(), cur.data(), H, W, tae_up1, false);
        for (int i = 0; i < 3; ++i) taef_block_nhwc(cur, H, W, tae_b1[i]);

        up = upsample2x_nhwc(cur, H, W, 64); H *= 2; W *= 2;
        cur.resize(size_t(H) * W * 64);
        taef_conv3_nhwc(up.data(), cur.data(), H, W, tae_up2, false);
        for (int i = 0; i < 3; ++i) taef_block_nhwc(cur, H, W, tae_b2[i]);

        up = upsample2x_nhwc(cur, H, W, 64); H *= 2; W *= 2;
        cur.resize(size_t(H) * W * 64);
        taef_conv3_nhwc(up.data(), cur.data(), H, W, tae_up3, false);
        taef_block_nhwc(cur, H, W, tae_b3);

        std::vector<float> rgb_f(size_t(H) * W * 3);
        taef_conv3_nhwc(cur.data(), rgb_f.data(), H, W, tae_out, false);
        rgb_out.resize(size_t(H) * W * 3);
        for (size_t i = 0; i < rgb_f.size(); ++i) {
            float v = std::clamp(rgb_f[i], 0.0f, 1.0f);
            rgb_out[i] = uint8_t(std::lrintf(v * 255.0f));
        }
    }

    // ========================================================================
    // 4. Zero-Dependency Spec-Compliant PNG + Base64 Encoder
    // ========================================================================
    static std::vector<uint8_t> encode_png_rgb(const uint8_t* rgb, int W, int H) {
        auto crc32_fn = [](const uint8_t* p, size_t n) -> uint32_t {
            uint32_t c = 0xFFFFFFFFu;
            for (size_t i = 0; i < n; ++i) {
                c ^= p[i];
                for (int b = 0; b < 8; ++b) c = (c & 1u) ? (0xEDB88320u ^ (c >> 1)) : (c >> 1);
            }
            return c ^ 0xFFFFFFFFu;
        };
        auto put_be32 = [](std::vector<uint8_t>& v, uint32_t x) {
            v.push_back(uint8_t(x >> 24)); v.push_back(uint8_t(x >> 16));
            v.push_back(uint8_t(x >> 8));  v.push_back(uint8_t(x));
        };
        auto add_chunk = [&](std::vector<uint8_t>& out, const char type[4], const uint8_t* data, size_t len) {
            put_be32(out, uint32_t(len));
            size_t tpos = out.size();
            out.insert(out.end(), type, type + 4);
            if (len > 0) out.insert(out.end(), data, data + len);
            put_be32(out, crc32_fn(out.data() + tpos, 4 + len));
        };

        // Raw scanlines: with zlib use PNG Sub filter (type 1) for ~2.7x smaller PNGs;
        // without zlib use filter type 0 (None) + stored DEFLATE blocks.
        const size_t row_bytes = size_t(W) * 3;
        std::vector<uint8_t> raw;
        raw.reserve(size_t(H) * (1 + row_bytes));
#ifdef HALO_USE_ZLIB
        for (int y = 0; y < H; ++y) {
            raw.push_back(1); // filter type 1 (Sub)
            const uint8_t* row = rgb + size_t(y) * row_bytes;
            for (size_t x = 0; x < row_bytes; ++x) {
                uint8_t left = (x >= 3) ? row[x - 3] : 0;
                raw.push_back(uint8_t(row[x] - left));
            }
        }
        uLongf zlen = compressBound(uLong(raw.size()));
        std::vector<uint8_t> zbuf(static_cast<size_t>(zlen));
        if (compress2(zbuf.data(), &zlen, raw.data(), uLong(raw.size()), Z_BEST_SPEED) == Z_OK) {
            zbuf.resize(static_cast<size_t>(zlen));
        } else {
            // Fallback to uncompressed stored stream if compress2 ever fails
            zbuf.clear();
            zbuf.push_back(0x78); zbuf.push_back(0x01);
            uint32_t s1 = 1, s2 = 0;
            for (uint8_t b : raw) { s1 = (s1 + b) % 65521u; s2 = (s2 + s1) % 65521u; }
            size_t pos = 0;
            while (pos < raw.size()) {
                size_t blk = std::min<size_t>(65535u, raw.size() - pos);
                zbuf.push_back((pos + blk >= raw.size()) ? 0x01 : 0x00);
                uint16_t len16 = uint16_t(blk), nlen16 = uint16_t(~len16);
                zbuf.push_back(uint8_t(len16 & 0xFF)); zbuf.push_back(uint8_t(len16 >> 8));
                zbuf.push_back(uint8_t(nlen16 & 0xFF)); zbuf.push_back(uint8_t(nlen16 >> 8));
                zbuf.insert(zbuf.end(), raw.data() + pos, raw.data() + pos + blk);
                pos += blk;
            }
            put_be32(zbuf, (s2 << 16) | s1);
        }
#else
        for (int y = 0; y < H; ++y) {
            raw.push_back(0); // filter type 0 (None)
            raw.insert(raw.end(), rgb + size_t(y) * row_bytes, rgb + size_t(y + 1) * row_bytes);
        }

        // Wrap raw scanlines in valid zlib stream (stored DEFLATE blocks <= 65535B + Adler32)
        std::vector<uint8_t> zbuf;
        zbuf.reserve(raw.size() + (raw.size() / 65535 + 2) * 5 + 8);
        zbuf.push_back(0x78); zbuf.push_back(0x01); // zlib header (deflate, 32K, no preset dict)
        uint32_t s1 = 1, s2 = 0;
        for (uint8_t b : raw) { s1 = (s1 + b) % 65521u; s2 = (s2 + s1) % 65521u; }
        size_t pos = 0;
        while (pos < raw.size()) {
            size_t blk = std::min<size_t>(65535u, raw.size() - pos);
            uint8_t hdr = (pos + blk >= raw.size()) ? 0x01 : 0x00; // BFINAL | BTYPE=00 (stored)
            zbuf.push_back(hdr);
            uint16_t len16 = uint16_t(blk), nlen16 = uint16_t(~len16);
            zbuf.push_back(uint8_t(len16 & 0xFF)); zbuf.push_back(uint8_t(len16 >> 8));
            zbuf.push_back(uint8_t(nlen16 & 0xFF)); zbuf.push_back(uint8_t(nlen16 >> 8));
            zbuf.insert(zbuf.end(), raw.data() + pos, raw.data() + pos + blk);
            pos += blk;
        }
        put_be32(zbuf, (s2 << 16) | s1);
#endif

        std::vector<uint8_t> png = {137, 80, 78, 71, 13, 10, 26, 10};
        std::vector<uint8_t> ihdr;
        put_be32(ihdr, uint32_t(W));
        put_be32(ihdr, uint32_t(H));
        ihdr.push_back(8); // bit depth
        ihdr.push_back(2); // color type 2 = RGB
        ihdr.push_back(0); ihdr.push_back(0); ihdr.push_back(0);
        add_chunk(png, "IHDR", ihdr.data(), ihdr.size());
        add_chunk(png, "IDAT", zbuf.data(), zbuf.size());
        add_chunk(png, "IEND", nullptr, 0);
        return png;
    }

    static std::string base64_encode(const uint8_t* data, size_t len) {
        static constexpr char T[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
        std::string out;
        out.reserve(((len + 2) / 3) * 4);
        for (size_t i = 0; i < len; i += 3) {
            uint32_t v = uint32_t(data[i]) << 16;
            if (i + 1 < len) v |= uint32_t(data[i + 1]) << 8;
            if (i + 2 < len) v |= uint32_t(data[i + 2]);
            out.push_back(T[(v >> 18) & 63]);
            out.push_back(T[(v >> 12) & 63]);
            out.push_back((i + 1 < len) ? T[(v >> 6) & 63] : '=');
            out.push_back((i + 2 < len) ? T[v & 63] : '=');
        }
        return out;
    }

    static float compute_empirical_mu(int image_seq_len, int num_steps) {
        constexpr double a1 = 8.73809524e-05, b1 = 1.89833333;
        constexpr double a2 = 0.00016927,     b2 = 0.45666666;
        if (image_seq_len > 4300) return float(a2 * image_seq_len + b2);
        double m200 = a2 * image_seq_len + b2;
        double m10  = a1 * image_seq_len + b1;
        double a = (m200 - m10) / 190.0;
        double b = m200 - 200.0 * a;
        return float(a * num_steps + b);
    }

    struct GenState {
        std::string prompt;
        int width = 512, height = 512;
        int H_p = 32, W_p = 32;
        int num_steps = 4;
        int n_images = 1;
        int S_txt = TXT_SEQ_LEN;
        uint64_t seed = 42;
        std::vector<float> sigmas;
        std::vector<float> rope_cos, rope_sin;
        std::vector<float> txt_ctx_3072; // [S_txt, 3072] (shared across all steps & images!)
        std::vector<std::vector<float>> latents; // [n_images][H_p*W_p*128]
        std::vector<std::string> png_b64;
        double text_ms = 0.0, dit_ms = 0.0, vae_ms = 0.0;
    };

    // Total preemptible steps = 1 (text enc) + n_images * num_steps (DiT) + n_images (VAE+PNG)
    void prepare_gen_state(GenState& st, const std::string& prompt, int width, int height,
                           int num_steps, int n_images, uint64_t seed) const {
        st.prompt = prompt;
        st.width  = std::clamp((width  / 16) * 16, 256, 1024);
        st.height = std::clamp((height / 16) * 16, 256, 1024);
        st.H_p = st.height / 16;
        st.W_p = st.width  / 16;
        st.num_steps = std::clamp(num_steps, 1, 50);
        st.n_images  = std::clamp(n_images, 1, 4);
        st.seed = seed;

        // FlowMatchEulerDiscreteScheduler exponential shift schedule
        const int S_img = st.H_p * st.W_p;
        double mu = double(compute_empirical_mu(S_img, st.num_steps));
        double emu = std::exp(mu);
        st.sigmas.resize(static_cast<size_t>(st.num_steps + 1));
        for (int i = 0; i < st.num_steps; ++i) {
            double t_lin = (st.num_steps == 1)
                ? 1.0
                : (1.0 - double(i) * (1.0 - 1.0 / double(st.num_steps)) / double(st.num_steps - 1));
            st.sigmas[size_t(i)] = float(emu / (emu + (1.0 / t_lin - 1.0)));
        }
        st.sigmas[size_t(st.num_steps)] = 0.0f;

        build_flux2_rope(TXT_SEQ_LEN, st.H_p, st.W_p, st.rope_cos, st.rope_sin);

        // Initialize Gaussian noise latents [H_p*W_p, 128] per image
        st.latents.resize(static_cast<size_t>(st.n_images));
        std::mt19937_64 rng(st.seed);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int im = 0; im < st.n_images; ++im) {
            st.latents[size_t(im)].resize(size_t(S_img) * DIT_IN_CH);
            for (float& v : st.latents[size_t(im)]) v = nd(rng);
        }
        st.png_b64.clear();
        st.png_b64.resize(static_cast<size_t>(st.n_images));
    }

    int total_preemptible_steps(const GenState& st) const {
        return 1 + st.n_images * st.num_steps + st.n_images;
    }

    void run_preemptible_step(GenState& st, int step_idx) {
        auto t0 = std::chrono::steady_clock::now();
        if (step_idx == 0) {
            std::vector<float> txt_7680;
            st.S_txt = encode_prompt(st.prompt, txt_7680);
            build_flux2_rope(st.S_txt, st.H_p, st.W_p, st.rope_cos, st.rope_sin);
            st.txt_ctx_3072.resize(size_t(st.S_txt) * DIT_DIM);
            linear_one(txt_7680.data(), st.S_txt, ctx_emb_w, st.txt_ctx_3072.data());
            st.text_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        int dit_total = st.n_images * st.num_steps;
        if (step_idx <= dit_total) {
            int k = step_idx - 1;
            int im = k / st.num_steps;
            int ds = k % st.num_steps;
            std::vector<float> noise_pred;
            run_dit_step(st.latents[size_t(im)], st.H_p, st.W_p,
                         st.txt_ctx_3072, st.S_txt, st.sigmas[size_t(ds)],
                         st.rope_cos, st.rope_sin, noise_pred);
            float dt = st.sigmas[size_t(ds + 1)] - st.sigmas[size_t(ds)];
            auto& lat = st.latents[size_t(im)];
            for (size_t i = 0; i < lat.size(); ++i) lat[i] += dt * noise_pred[i];
            st.dit_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            return;
        }
        int im = step_idx - 1 - dit_total;
        if (im >= 0 && im < st.n_images) {
            std::vector<uint8_t> rgb;
            decode_latents_taef2(st.latents[size_t(im)], st.H_p, st.W_p, rgb);
            auto png = encode_png_rgb(rgb.data(), st.width, st.height);
            st.png_b64[size_t(im)] = base64_encode(png.data(), png.size());
            st.vae_ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
    }
};

} // namespace halo::npu
