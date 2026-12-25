#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <sstream>
#include <string>
#include <sys/wait.h>
#include <unistd.h>
#include <unordered_map>
#include <vector>

#include "../tokenizer.hpp"
#include "npu_pool.hpp"
#include "safetensors.hpp"
#include "xdna_engine.hpp"

namespace halo::npu {

// ============================================================================
// Phase 3: Embedded Qwen3-ASR (0.6B & 1.7B) on Shared XDNA2 NPU + Zen 5 AVX-512
//
// 100% open-source weights (Qwen/Qwen3-ASR-0.6B & Qwen/Qwen3-ASR-1.7B Apache-2.0):
//  - Built-in WAV parser (16/24/32-bit PCM & 32-bit IEEE float, mono/stereo)
//    + Hann-windowed sinc resampler to 16 kHz (+ ffmpeg fallback for MP3/M4A/OGG/FLAC)
//  - Exact Whisper 128-mel spectrogram (n_fft=400, hop=160, Slaney mel bank)
//  - 3-layer Conv2D downsampler (480 ch, k=3, s=2, p=1) accelerated on XDNA2
//  - 18L (0.6B, d=896) or 24L (1.7B, d=1024) AuT audio encoder on XDNA2
//  - 28L Qwen3 decoder (d=1024/2048; prefill on XDNA2, T=1 decode on Q4_0 AVX-512)
// ============================================================================
struct Qwen3AsrNpuModel {
    static constexpr int SR           = 16000;
    static constexpr int N_FFT        = 400;
    static constexpr int HOP_LEN      = 160;
    static constexpr int N_MELS       = 128;
    static constexpr int N_FREQ       = N_FFT / 2 + 1; // 201
    static constexpr int CONV_CH      = 480;
    static constexpr int ENC_HD       = 64;
    static constexpr int N_WINDOW     = 50;
    static constexpr int N_WIN_INFER  = 800;
    static constexpr int MAX_SRC_POS  = 1500;

    static constexpr int DEC_HD       = 128;
    static constexpr float DEC_EPS    = 1e-6f;
    static constexpr float ROPE_THETA = 1000000.0f;

    // Runtime dimensions auto-detected from safetensors shapes (0.6B or 1.7B)
    int ENC_LAYERS   = 18;
    int ENC_DIM      = 896;
    int ENC_HEADS    = 14;
    int ENC_FFN      = 3584;
    int DEC_LAYERS   = 28;
    int DEC_DIM      = 1024;
    int DEC_Q_HEADS  = 16;
    int DEC_KV_HEADS = 8;
    int DEC_FFN      = 3072;
    std::string model_label = "qwen3-asr-0.6b";

    static constexpr int32_t TOK_EOT         = 151643;
    static constexpr int32_t TOK_IM_START    = 151644;
    static constexpr int32_t TOK_IM_END      = 151645;
    static constexpr int32_t TOK_AUDIO_START = 151669;
    static constexpr int32_t TOK_AUDIO_END   = 151670;
    static constexpr int32_t TOK_AUDIO_PAD   = 151676;
    static constexpr int32_t TOK_ASR_TEXT    = 151704;

    Xdna1024Engine* xdna = nullptr;
    halo::Qwen4Tokenizer tok;
    int vocab_size = 151936;
    bool loaded = false;

    // Precomputed Whisper mel/STFT tables
    std::vector<float> hann_win;      // [400]
    std::vector<float> dft_cos;       // [201 * 400]
    std::vector<float> dft_sin;       // [201 * 400]
    std::vector<float> mel_filters;   // [128 * 201]
    std::vector<float> enc_sin_pe;    // [1500 * 896]
    std::vector<float> dec_rope_cos;  // [4096 * 64]
    std::vector<float> dec_rope_sin;  // [4096 * 64]

    struct WeightMat {
        int N = 0, K = 0;
        std::vector<uint16_t> bf16;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        std::unique_ptr<Xdna1024Engine::PinnedMatrix> xdna_pm;
#endif
    };

    // Conv2D stack
    std::vector<float> conv1_w; // [480, 9]
    std::vector<float> conv1_b; // [480]
    WeightMat conv2_w;          // [480, 4320]
    std::vector<float> conv2_b; // [480]
    WeightMat conv3_w;          // [480, 4320]
    std::vector<float> conv3_b; // [480]
    WeightMat conv_out_w;       // [896, 7680]

    struct EncLayer {
        std::vector<float> ln1_w, ln1_b;
        WeightMat q_w, k_w, v_w, o_w;
        std::vector<float> q_b, k_b, v_b, o_b;
        std::vector<float> ln2_w, ln2_b;
        WeightMat fc1_w, fc2_w;
        std::vector<float> fc1_b, fc2_b;
    };
    std::vector<EncLayer> enc_layers;
    std::vector<float> ln_post_w, ln_post_b;
    WeightMat proj1_w, proj2_w;
    std::vector<float> proj1_b, proj2_b;

    // Text decoder (Qwen3-0.6B)
    std::vector<uint16_t> embed_bf16; // [vocab, 1024]
    Q4DecodeMatrix lm_head_q4;        // [vocab, 1024] (tied or separate)
    std::vector<float> dec_final_norm;

    struct DecLayer {
        std::vector<float> in_norm, post_norm, q_norm, k_norm;
        WeightMat q_w, k_w, v_w, o_w, gate_w, up_w, down_w;
        Q4DecodeMatrix q_q4, k_q4, v_q4, o_q4, gate_q4, up_q4, down_q4;
    };
    std::vector<DecLayer> dec_layers;

    static inline float gelu_exact(float x) {
        return 0.5f * x * (1.0f + std::erff(x * 0.70710678118654752440f));
    }

    static inline float silu_f32(float x) {
        return x / (1.0f + std::exp(-x));
    }

    static int feat_extract_out_len(int in_len) {
        if (in_len <= 0) return 0;
        int leave = in_len % 100;
        int out = (in_len / 100) * 13;
        if (leave > 0) {
            int f1 = (leave - 1) / 2 + 1;
            int f2 = (f1 - 1) / 2 + 1;
            int f3 = (f2 - 1) / 2 + 1;
            out += f3;
        }
        return out;
    }

    static double hz_to_mel_slaney(double hz) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        constexpr double min_log_mel = min_log_hz / f_sp;
        constexpr double logstep = 0.06875177742094912; // ln(6.4) / 27.0
        if (hz >= min_log_hz) return min_log_mel + std::log(hz / min_log_hz) / logstep;
        return hz / f_sp;
    }

    static double mel_to_hz_slaney(double mel) {
        constexpr double f_sp = 200.0 / 3.0;
        constexpr double min_log_hz = 1000.0;
        constexpr double min_log_mel = min_log_hz / f_sp;
        constexpr double logstep = 0.06875177742094912;
        if (mel >= min_log_mel) return min_log_hz * std::exp(logstep * (mel - min_log_mel));
        return mel * f_sp;
    }

    void init_tables() {
        constexpr double PI = 3.14159265358979323846;
        // Periodic Hann window (matches torch.hann_window(400))
        hann_win.resize(N_FFT);
        for (int n = 0; n < N_FFT; ++n) {
            hann_win[size_t(n)] = float(0.5 * (1.0 - std::cos(2.0 * PI * n / double(N_FFT))));
        }
        // Pre-windowed DFT cosine/sine tables [N_FREQ, N_FFT]
        dft_cos.resize(size_t(N_FREQ) * N_FFT);
        dft_sin.resize(size_t(N_FREQ) * N_FFT);
        for (int k = 0; k < N_FREQ; ++k) {
            for (int n = 0; n < N_FFT; ++n) {
                double ang = 2.0 * PI * double(k) * double(n) / double(N_FFT);
                dft_cos[size_t(k) * N_FFT + n] = float(std::cos(ang) * hann_win[size_t(n)]);
                dft_sin[size_t(k) * N_FFT + n] = float(-std::sin(ang) * hann_win[size_t(n)]);
            }
        }
        // Slaney 128-mel filterbank [128, 201] (matches WhisperFeatureExtractor / librosa)
        mel_filters.assign(size_t(N_MELS) * N_FREQ, 0.0f);
        double m_min = hz_to_mel_slaney(0.0);
        double m_max = hz_to_mel_slaney(double(SR) * 0.5);
        std::vector<double> f_pts(N_MELS + 2);
        for (int i = 0; i < N_MELS + 2; ++i) {
            double m = m_min + (m_max - m_min) * double(i) / double(N_MELS + 1);
            f_pts[size_t(i)] = mel_to_hz_slaney(m);
        }
        for (int m = 0; m < N_MELS; ++m) {
            double f_left = f_pts[size_t(m)];
            double f_mid  = f_pts[size_t(m + 1)];
            double f_right = f_pts[size_t(m + 2)];
            double enorm = 2.0 / (f_right - f_left);
            for (int k = 0; k < N_FREQ; ++k) {
                double fk = double(k) * double(SR) / double(N_FFT);
                double lo = (fk - f_left) / (f_mid - f_left);
                double hi = (f_right - fk) / (f_right - f_mid);
                double w = std::max(0.0, std::min(lo, hi)) * enorm;
                mel_filters[size_t(m) * N_FREQ + k] = float(w);
            }
        }
        // SinusoidsPositionEmbedding(1500, 896, max_timescale=10000)
        enc_sin_pe.resize(size_t(MAX_SRC_POS) * ENC_DIM);
        int half = ENC_DIM / 2;
        double log_inc = std::log(10000.0) / double(half - 1);
        std::vector<double> inv_ts(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) inv_ts[size_t(i)] = std::exp(-log_inc * double(i));
        for (int pos = 0; pos < MAX_SRC_POS; ++pos) {
            float* dst = enc_sin_pe.data() + size_t(pos) * ENC_DIM;
            for (int i = 0; i < half; ++i) {
                double v = double(pos) * inv_ts[size_t(i)];
                dst[i]        = float(std::sin(v));
                dst[half + i] = float(std::cos(v));
            }
        }
        // Decoder 1D RoPE table (4096 positions, hd=128 -> 64 freqs, theta=1e6)
        constexpr int MAX_DEC_POS = 4096;
        constexpr int DEC_HALF = DEC_HD / 2;
        dec_rope_cos.resize(size_t(MAX_DEC_POS) * DEC_HALF);
        dec_rope_sin.resize(size_t(MAX_DEC_POS) * DEC_HALF);
        std::vector<double> freqs(DEC_HALF);
        for (int i = 0; i < DEC_HALF; ++i) {
            freqs[size_t(i)] = 1.0 / std::pow(double(ROPE_THETA), double(2 * i) / double(DEC_HD));
        }
        for (int p = 0; p < MAX_DEC_POS; ++p) {
            for (int i = 0; i < DEC_HALF; ++i) {
                double a = double(p) * freqs[size_t(i)];
                dec_rope_cos[size_t(p) * DEC_HALF + i] = float(std::cos(a));
                dec_rope_sin[size_t(p) * DEC_HALF + i] = float(std::sin(a));
            }
        }
    }

    bool load_weight_mat(const SafetensorsArchive& st, const std::string& name, WeightMat& wm,
                         int expected_N, int expected_K, bool pin_npu = true, bool keep_bf16 = false) {
        std::vector<uint16_t> tmp;
        if (!st.read_bf16(name, tmp)) {
            fprintf(stderr, "[helios-npu] ASR missing tensor: %s\n", name.c_str());
            return false;
        }
        if (int(tmp.size()) != expected_N * expected_K) {
            fprintf(stderr, "[helios-npu] ASR tensor %s size mismatch: got %zu, expected %d*%d\n",
                    name.c_str(), tmp.size(), expected_N, expected_K);
            return false;
        }
        wm.N = expected_N;
        wm.K = expected_K;
        bool pinned = false;
        (void)pin_npu;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        if (pin_npu && xdna && xdna->dev && xdna->dev->info.open_ok) {
            wm.xdna_pm = xdna->pin_weight_padded(tmp, expected_N, expected_K);
            pinned = (wm.xdna_pm != nullptr);
        }
#endif
        if (!pinned || keep_bf16) wm.bf16 = std::move(tmp);
        return true;
    }

    bool detect_dims_from_safetensors(const SafetensorsArchive& st) {
        auto get_shape = [&](const std::string& k) -> const std::vector<int64_t>* {
            auto it = st.tensors.find(k);
            return (it != st.tensors.end()) ? &it->second.shape : nullptr;
        };
        const auto* co = get_shape("thinker.audio_tower.conv_out.weight");
        const auto* e0 = get_shape("thinker.audio_tower.layers.0.fc1.weight");
        const auto* em = get_shape("thinker.model.embed_tokens.weight");
        const auto* dq = get_shape("thinker.model.layers.0.self_attn.q_proj.weight");
        const auto* dk = get_shape("thinker.model.layers.0.self_attn.k_proj.weight");
        const auto* dg = get_shape("thinker.model.layers.0.mlp.gate_proj.weight");
        if (!co || co->size() < 2 || !e0 || e0->size() < 2 || !em || em->size() < 2 ||
            !dq || dq->size() < 2 || !dk || dk->size() < 2 || !dg || dg->size() < 2) {
            return false;
        }
        ENC_DIM      = int((*co)[0]);
        ENC_HEADS    = std::max(1, ENC_DIM / ENC_HD);
        ENC_FFN      = int((*e0)[0]);
        DEC_DIM      = int((*em)[1]);
        DEC_Q_HEADS  = std::max(1, int((*dq)[0]) / DEC_HD);
        DEC_KV_HEADS = std::max(1, int((*dk)[0]) / DEC_HD);
        DEC_FFN      = int((*dg)[0]);

        int nl_enc = 0;
        while (st.tensors.count("thinker.audio_tower.layers." + std::to_string(nl_enc) + ".fc1.weight")) nl_enc++;
        int nl_dec = 0;
        while (st.tensors.count("thinker.model.layers." + std::to_string(nl_dec) + ".input_layernorm.weight")) nl_dec++;
        if (nl_enc <= 0 || nl_dec <= 0) return false;
        ENC_LAYERS = nl_enc;
        DEC_LAYERS = nl_dec;
        model_label = (DEC_DIM >= 2048 || ENC_LAYERS >= 24) ? "qwen3-asr-1.7b" : "qwen3-asr-0.6b";
        return true;
    }

    bool load_dir(const std::string& model_dir, Xdna1024Engine* engine) {
        xdna = engine;
        auto t0 = std::chrono::steady_clock::now();

        if (!load_hf_bpe_tokenizer(model_dir, tok)) {
            fprintf(stderr, "[helios-npu] ASR failed to load tokenizer from %s\n", model_dir.c_str());
            return false;
        }
        SafetensorsArchive st;
        if (!st.load_path(model_dir)) {
            fprintf(stderr, "[helios-npu] ASR failed to load safetensors from %s\n", model_dir.c_str());
            return false;
        }
        if (!detect_dims_from_safetensors(st)) {
            fprintf(stderr, "[helios-npu] ASR could not detect encoder/decoder dimensions from %s\n", model_dir.c_str());
            return false;
        }
        init_tables();

        // 1. Conv2D downsampler + conv_out
        if (!st.read_f32("thinker.audio_tower.conv2d1.weight", conv1_w) ||
            !st.read_f32("thinker.audio_tower.conv2d1.bias", conv1_b) ||
            !st.read_f32("thinker.audio_tower.conv2d2.bias", conv2_b) ||
            !st.read_f32("thinker.audio_tower.conv2d3.bias", conv3_b)) {
            return false;
        }
        if (!load_weight_mat(st, "thinker.audio_tower.conv2d2.weight", conv2_w, CONV_CH, CONV_CH * 9, true, false) ||
            !load_weight_mat(st, "thinker.audio_tower.conv2d3.weight", conv3_w, CONV_CH, CONV_CH * 9, true, false) ||
            !load_weight_mat(st, "thinker.audio_tower.conv_out.weight", conv_out_w, ENC_DIM, CONV_CH * 16, true, false)) {
            return false;
        }

        // 2. 18-layer AuT audio encoder
        enc_layers.resize(ENC_LAYERS);
        for (int i = 0; i < ENC_LAYERS; ++i) {
            std::string p = "thinker.audio_tower.layers." + std::to_string(i) + ".";
            auto& L = enc_layers[size_t(i)];
            if (!st.read_f32(p + "self_attn_layer_norm.weight", L.ln1_w) ||
                !st.read_f32(p + "self_attn_layer_norm.bias",   L.ln1_b) ||
                !st.read_f32(p + "self_attn.q_proj.bias",       L.q_b) ||
                !st.read_f32(p + "self_attn.k_proj.bias",       L.k_b) ||
                !st.read_f32(p + "self_attn.v_proj.bias",       L.v_b) ||
                !st.read_f32(p + "self_attn.out_proj.bias",     L.o_b) ||
                !st.read_f32(p + "final_layer_norm.weight",     L.ln2_w) ||
                !st.read_f32(p + "final_layer_norm.bias",       L.ln2_b) ||
                !st.read_f32(p + "fc1.bias",                    L.fc1_b) ||
                !st.read_f32(p + "fc2.bias",                    L.fc2_b)) {
                return false;
            }
            if (!load_weight_mat(st, p + "self_attn.q_proj.weight",   L.q_w,   ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "self_attn.k_proj.weight",   L.k_w,   ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "self_attn.v_proj.weight",   L.v_w,   ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "self_attn.out_proj.weight", L.o_w,   ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "fc1.weight",                L.fc1_w, ENC_FFN, ENC_DIM) ||
                !load_weight_mat(st, p + "fc2.weight",                L.fc2_w, ENC_DIM, ENC_FFN)) {
                return false;
            }
        }
        if (!st.read_f32("thinker.audio_tower.ln_post.weight", ln_post_w) ||
            !st.read_f32("thinker.audio_tower.ln_post.bias",   ln_post_b) ||
            !st.read_f32("thinker.audio_tower.proj1.bias",     proj1_b) ||
            !st.read_f32("thinker.audio_tower.proj2.bias",     proj2_b) ||
            !load_weight_mat(st, "thinker.audio_tower.proj1.weight", proj1_w, ENC_DIM, ENC_DIM) ||
            !load_weight_mat(st, "thinker.audio_tower.proj2.weight", proj2_w, DEC_DIM, ENC_DIM)) {
            return false;
        }

        // 3. 28-layer Qwen3-0.6B text decoder (pinned XDNA2 for prefill + Q4_0 AVX-512 for T=1 decode)
        if (!st.read_bf16("thinker.model.embed_tokens.weight", embed_bf16) ||
            !st.read_f32("thinker.model.norm.weight", dec_final_norm)) {
            return false;
        }
        vocab_size = int(embed_bf16.size() / DEC_DIM);
        std::vector<uint16_t> lm_bf16;
        if (st.read_bf16("thinker.lm_head.weight", lm_bf16)) {
            lm_head_q4.pack_from_bf16(lm_bf16, vocab_size, DEC_DIM);
        } else {
            lm_head_q4.pack_from_bf16(embed_bf16, vocab_size, DEC_DIM);
        }

        dec_layers.resize(DEC_LAYERS);
        auto load_dec_mat = [&](const std::string& name, WeightMat& wm, Q4DecodeMatrix& q4, int N, int K) -> bool {
            std::vector<uint16_t> tmp;
            if (!st.read_bf16(name, tmp) || int(tmp.size()) != N * K) return false;
            wm.N = N; wm.K = K;
            q4.pack_from_bf16(tmp, N, K);
            bool pinned = false;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
            if (xdna && xdna->dev && xdna->dev->info.open_ok) {
                wm.xdna_pm = xdna->pin_weight_padded(tmp, N, K);
                pinned = (wm.xdna_pm != nullptr);
            }
#endif
            if (!pinned) wm.bf16 = std::move(tmp);
            return true;
        };

        for (int i = 0; i < DEC_LAYERS; ++i) {
            std::string p = "thinker.model.layers." + std::to_string(i) + ".";
            auto& L = dec_layers[size_t(i)];
            if (!st.read_f32(p + "input_layernorm.weight",          L.in_norm) ||
                !st.read_f32(p + "post_attention_layernorm.weight", L.post_norm) ||
                !st.read_f32(p + "self_attn.q_norm.weight",         L.q_norm) ||
                !st.read_f32(p + "self_attn.k_norm.weight",         L.k_norm)) {
                return false;
            }
            if (!load_dec_mat(p + "self_attn.q_proj.weight", L.q_w,    L.q_q4,    DEC_Q_HEADS * DEC_HD, DEC_DIM) ||
                !load_dec_mat(p + "self_attn.k_proj.weight", L.k_w,    L.k_q4,    DEC_KV_HEADS * DEC_HD, DEC_DIM) ||
                !load_dec_mat(p + "self_attn.v_proj.weight", L.v_w,    L.v_q4,    DEC_KV_HEADS * DEC_HD, DEC_DIM) ||
                !load_dec_mat(p + "self_attn.o_proj.weight", L.o_w,    L.o_q4,    DEC_DIM, DEC_Q_HEADS * DEC_HD) ||
                !load_dec_mat(p + "mlp.gate_proj.weight",    L.gate_w, L.gate_q4, DEC_FFN, DEC_DIM) ||
                !load_dec_mat(p + "mlp.up_proj.weight",      L.up_w,   L.up_q4,   DEC_FFN, DEC_DIM) ||
                !load_dec_mat(p + "mlp.down_proj.weight",    L.down_w, L.down_q4, DEC_DIM, DEC_FFN)) {
                return false;
            }
        }

        loaded = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-npu] Loaded %s (%dL AuT d=%d + %dL Qwen3 d=%d, vocab=%d) in %.1f ms\n",
                model_label.c_str(), ENC_LAYERS, ENC_DIM, DEC_LAYERS, DEC_DIM, vocab_size, ms);
        return true;
    }

    // ---- Linear Dispatch Helpers ----
    void linear_multi(const float* A, int M, int K,
                      const std::vector<std::pair<WeightMat*, float*>>& outs) {
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        if (xdna && M >= 2) {
            std::vector<std::pair<Xdna1024Engine::PinnedMatrix*, float*>> xouts;
            bool all_ok = true;
            for (const auto& o : outs) {
                if (!o.first || !o.first->xdna_pm) { all_ok = false; break; }
                xouts.push_back({o.first->xdna_pm.get(), o.second});
            }
            if (all_ok && xdna->gemm_pipelined_multi(A, M, K, xouts)) return;
        }
#endif
        for (const auto& o : outs) {
            if (xdna && !o.first->bf16.empty()) {
                xdna->gemm_cpu(A, o.first->bf16.data(), o.second, M, K, o.first->N);
            }
        }
    }

    void linear_one(const float* A, int M, WeightMat& W, float* C, const float* bias = nullptr) {
        linear_multi(A, M, W.K, {{&W, C}});
        if (bias) {
            const int N = W.N;
            for (int m = 0; m < M; ++m) {
                float* row = C + size_t(m) * N;
                for (int n = 0; n < N; ++n) row[n] += bias[n];
            }
        }
    }

    static void layer_norm(const float* x, float* y, int M, int D, const float* w, const float* b, float eps = 1e-5f) {
        NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
            for (int m = m0; m < m1; ++m) {
                const float* xr = x + size_t(m) * D;
                float* yr = y + size_t(m) * D;
                double mean = 0.0;
                for (int i = 0; i < D; ++i) mean += xr[i];
                mean /= double(D);
                double var = 0.0;
                for (int i = 0; i < D; ++i) { double d = xr[i] - mean; var += d * d; }
                float inv = float(1.0 / std::sqrt(var / double(D) + double(eps)));
                for (int i = 0; i < D; ++i) yr[i] = float((xr[i] - mean) * inv) * w[i] + b[i];
            }
        });
    }

    static void rms_norm(const float* x, float* y, int M, int D, const float* w, float eps = 1e-6f) {
        for (int m = 0; m < M; ++m) {
            const float* xr = x + size_t(m) * D;
            float* yr = y + size_t(m) * D;
            float ss = dot_f32_simd(xr, xr, D);
            float inv = 1.0f / std::sqrt(ss / float(D) + eps);
            for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
        }
    }

    // ---- WAV Parser + Resampler to 16 kHz Mono Float32 ----
    static bool decode_wav_16k(const uint8_t* data, size_t len, std::vector<float>& pcm_out,
                               double& duration_sec, std::string& err) {
        if (len < 44 || std::memcmp(data, "RIFF", 4) != 0 || std::memcmp(data + 8, "WAVE", 4) != 0) {
            err = "Unsupported audio format: expected RIFF/WAVE (.wav)";
            return false;
        }
        auto rd16 = [&](size_t off) -> uint16_t { uint16_t v; std::memcpy(&v, data + off, 2); return v; };
        auto rd32 = [&](size_t off) -> uint32_t { uint32_t v; std::memcpy(&v, data + off, 4); return v; };

        uint16_t audio_fmt = 0, channels = 0, bits = 0;
        uint32_t sr = 0;
        const uint8_t* pcm_ptr = nullptr;
        size_t pcm_bytes = 0;

        size_t pos = 12;
        while (pos + 8 <= len) {
            uint32_t ck_sz = rd32(pos + 4);
            size_t body = pos + 8;
            if (body > len) break;
            size_t avail = std::min(size_t(ck_sz), len - body);
            if (std::memcmp(data + pos, "fmt ", 4) == 0 && avail >= 16) {
                audio_fmt = rd16(body + 0);
                channels  = rd16(body + 2);
                sr        = rd32(body + 4);
                bits      = rd16(body + 14);
                if (audio_fmt == 0xFFFE && avail >= 40) {
                    audio_fmt = rd16(body + 24); // SubFormat GUID first 2 bytes (1=PCM, 3=float)
                }
            } else if (std::memcmp(data + pos, "data", 4) == 0) {
                pcm_ptr = data + body;
                pcm_bytes = avail;
                break;
            }
            pos = body + ck_sz + (ck_sz & 1u);
        }

        if (!pcm_ptr || pcm_bytes == 0 || channels == 0 || sr == 0) {
            err = "Invalid or empty WAV file";
            return false;
        }
        if (!((audio_fmt == 1 && (bits == 16 || bits == 24 || bits == 32)) ||
              (audio_fmt == 3 && bits == 32))) {
            err = "Unsupported WAV encoding (fmt=" + std::to_string(audio_fmt) + ", bits=" + std::to_string(bits) + ")";
            return false;
        }

        size_t bps = bits / 8;
        size_t frame_bytes = bps * channels;
        size_t n_frames = pcm_bytes / frame_bytes;
        std::vector<float> mono(n_frames, 0.0f);
        float inv_ch = 1.0f / float(channels);

        for (size_t f = 0; f < n_frames; ++f) {
            double acc = 0.0;
            const uint8_t* fp = pcm_ptr + f * frame_bytes;
            for (int c = 0; c < channels; ++c) {
                const uint8_t* sp = fp + size_t(c) * bps;
                float val = 0.0f;
                if (audio_fmt == 3 && bits == 32) {
                    std::memcpy(&val, sp, 4);
                } else if (bits == 16) {
                    int16_t s = 0; std::memcpy(&s, sp, 2);
                    val = float(s) / 32768.0f;
                } else if (bits == 24) {
                    int32_t s = (int32_t(sp[0]) | (int32_t(sp[1]) << 8) | (int32_t(sp[2]) << 16));
                    if (s & 0x800000) s |= ~0xFFFFFF;
                    val = float(s) / 8388608.0f;
                } else if (bits == 32) {
                    int32_t s = 0; std::memcpy(&s, sp, 4);
                    val = float(double(s) / 2147483648.0);
                }
                acc += val;
            }
            mono[f] = float(acc * inv_ch);
        }

        duration_sec = double(n_frames) / double(sr);
        if (sr == SR) {
            pcm_out = std::move(mono);
        } else {
            // Windowed-sinc resampler to 16 kHz
            double ratio = double(SR) / double(sr);
            size_t out_n = size_t(std::llround(double(n_frames) * ratio));
            pcm_out.resize(out_n);
            constexpr int TAPS = 16;
            constexpr double PI = 3.14159265358979323846;
            double cutoff = std::min(1.0, ratio);
            NpuThreadPool::global().parallel_for(int(out_n), [&](int i0, int i1) {
                for (int i = i0; i < i1; ++i) {
                    double center = double(i) / ratio;
                    int j0 = int(std::floor(center)) - TAPS + 1;
                    int j1 = int(std::floor(center)) + TAPS;
                    double sum = 0.0, wsum = 0.0;
                    for (int j = j0; j <= j1; ++j) {
                        if (j < 0 || j >= int(n_frames)) continue;
                        double x = center - double(j);
                        double sinc = (std::abs(x) < 1e-9) ? 1.0 : std::sin(PI * cutoff * x) / (PI * cutoff * x);
                        double win = 0.5 * (1.0 + std::cos(PI * x / double(TAPS)));
                        double w = sinc * win;
                        sum += mono[size_t(j)] * w;
                        wsum += w;
                    }
                    pcm_out[size_t(i)] = (wsum > 1e-9) ? float(sum / wsum) : 0.0f;
                }
            });
        }

        // Conservative float range normalize (matches Qwen3-ASR float_range_normalize)
        float peak = 0.0f;
        for (float v : pcm_out) peak = std::max(peak, std::abs(v));
        if (peak > 1.0f) {
            float inv = 1.0f / peak;
            for (float& v : pcm_out) v *= inv;
        }
        return !pcm_out.empty();
    }

    // ---- Exact Whisper 128-Mel Spectrogram [128, T_mel] ----
    int compute_mel_spectrogram(const float* wav, int n_samples, std::vector<float>& mel_out) const {
        if (n_samples < HOP_LEN) return 0;
        const int pad = N_FFT / 2; // 200
        const int T_mel = n_samples / HOP_LEN;

        // Reflect-pad waveform by 200 samples on both ends (matches torch.stft center=True)
        std::vector<float> padded(size_t(n_samples + 2 * pad), 0.0f);
        auto reflect_idx = [&](int idx) -> int {
            if (n_samples <= 1) return 0;
            while (idx < 0 || idx >= n_samples) {
                if (idx < 0) idx = -idx;
                if (idx >= n_samples) idx = 2 * n_samples - 2 - idx;
            }
            return idx;
        };
        for (int i = 0; i < pad; ++i) padded[size_t(i)] = wav[reflect_idx(i - pad)];
        std::memcpy(padded.data() + pad, wav, size_t(n_samples) * sizeof(float));
        for (int i = 0; i < pad; ++i) padded[size_t(pad + n_samples + i)] = wav[reflect_idx(n_samples + i)];

        mel_out.assign(size_t(N_MELS) * T_mel, 0.0f);
        std::vector<float> frame_max(size_t(T_mel), -1e30f);

        NpuThreadPool::global().parallel_for(T_mel, [&](int t0, int t1) {
            std::vector<float> mag2(N_FREQ);
            for (int t = t0; t < t1; ++t) {
                const float* seg = padded.data() + size_t(t) * HOP_LEN;
                for (int k = 0; k < N_FREQ; ++k) {
                    float re = dot_f32_simd(seg, dft_cos.data() + size_t(k) * N_FFT, N_FFT);
                    float im = dot_f32_simd(seg, dft_sin.data() + size_t(k) * N_FFT, N_FFT);
                    mag2[size_t(k)] = re * re + im * im;
                }
                float local_max = -1e30f;
                for (int m = 0; m < N_MELS; ++m) {
                    float e = dot_f32_simd(mel_filters.data() + size_t(m) * N_FREQ, mag2.data(), N_FREQ);
                    float lg = std::log10(std::max(e, 1e-10f));
                    mel_out[size_t(m) * T_mel + t] = lg;
                    if (lg > local_max) local_max = lg;
                }
                frame_max[size_t(t)] = local_max;
            }
        });

        float gmax = -1e30f;
        for (float v : frame_max) if (v > gmax) gmax = v;
        float floor_val = gmax - 8.0f;
        for (float& v : mel_out) {
            if (v < floor_val) v = floor_val;
            v = (v + 4.0f) * 0.25f;
        }
        return T_mel;
    }

    // ---- 3-Layer Conv2D Downsampler + 18-Layer AuT Encoder -> [T_enc, 1024] ----
    int run_audio_encoder(const std::vector<float>& mel, int T_mel, std::vector<float>& audio_emb_out) {
        const int chunk_sz = N_WINDOW * 2; // 100
        const int n_chunks = (T_mel + chunk_sz - 1) / chunk_sz;
        std::vector<int> chunk_lens(size_t(n_chunks), chunk_sz);
        if (T_mel % chunk_sz != 0) chunk_lens.back() = T_mel % chunk_sz;
        int T_pad = (n_chunks > 1) ? chunk_sz : chunk_lens[0];

        const int H1 = (N_MELS - 1) / 2 + 1; // 64
        const int T1 = (T_pad - 1) / 2 + 1;
        const int H2 = (H1 - 1) / 2 + 1;     // 32
        const int T2 = (T1 - 1) / 2 + 1;
        const int H3 = (H2 - 1) / 2 + 1;     // 16
        const int T3 = (T2 - 1) / 2 + 1;

        // 1. Conv2d1: [B, 1, 128, T_pad] -> [B, 64, T1, 480] (NHWC for fast im2col!)
        std::vector<float> c1(size_t(n_chunks) * H1 * T1 * CONV_CH, 0.0f);
        NpuThreadPool::global().parallel_for(n_chunks * H1, [&](int r0, int r1) {
            for (int row = r0; row < r1; ++row) {
                int b = row / H1;
                int oh = row % H1;
                int clen = chunk_lens[size_t(b)];
                int t_off = b * chunk_sz;
                for (int ot = 0; ot < T1; ++ot) {
                    float patch[9];
                    int idx = 0;
                    for (int kh = 0; kh < 3; ++kh) {
                        int ih = oh * 2 + kh - 1;
                        for (int kt = 0; kt < 3; ++kt) {
                            int it = ot * 2 + kt - 1;
                            if (ih >= 0 && ih < N_MELS && it >= 0 && it < clen) {
                                patch[idx++] = mel[size_t(ih) * T_mel + (t_off + it)];
                            } else {
                                patch[idx++] = 0.0f;
                            }
                        }
                    }
                    float* dst = c1.data() + (size_t(b) * H1 * T1 + size_t(oh) * T1 + ot) * CONV_CH;
                    for (int oc = 0; oc < CONV_CH; ++oc) {
                        const float* w = conv1_w.data() + size_t(oc) * 9;
                        float s = conv1_b[size_t(oc)];
                        for (int k = 0; k < 9; ++k) s += patch[k] * w[k];
                        dst[oc] = gelu_exact(s);
                    }
                }
            }
        });

        // Helper for Conv2d(480 -> 480, k=3, s=2, p=1) via im2col (layout [Cin, 3, 3]) + XDNA2!
        auto run_conv480 = [&](const std::vector<float>& in_nhwc, int Hin, int Tin,
                               int Hout, int Tout, WeightMat& W, const std::vector<float>& bias,
                               std::vector<float>& out_nhwc) {
            const int M = n_chunks * Hout * Tout;
            const int K = CONV_CH * 9; // 4320
            // Build im2col in PyTorch weight order [Cin, kh, kt] -> matches [Cout, Cin, 3, 3]!
            std::vector<float> col(size_t(M) * K, 0.0f);
            NpuThreadPool::global().parallel_for(n_chunks * Hout, [&](int r0, int r1) {
                for (int row = r0; row < r1; ++row) {
                    int b = row / Hout;
                    int oh = row % Hout;
                    const float* b_in = in_nhwc.data() + size_t(b) * Hin * Tin * CONV_CH;
                    for (int ot = 0; ot < Tout; ++ot) {
                        float* dst = col.data() + (size_t(b) * Hout * Tout + size_t(oh) * Tout + ot) * K;
                        for (int kh = 0; kh < 3; ++kh) {
                            int ih = oh * 2 + kh - 1;
                            if (ih < 0 || ih >= Hin) continue;
                            for (int kt = 0; kt < 3; ++kt) {
                                int it = ot * 2 + kt - 1;
                                if (it < 0 || it >= Tin) continue;
                                int kpos = kh * 3 + kt;
                                const float* src = b_in + (size_t(ih) * Tin + it) * CONV_CH;
                                for (int ic = 0; ic < CONV_CH; ++ic) {
                                    dst[size_t(ic) * 9 + kpos] = src[ic];
                                }
                            }
                        }
                    }
                }
            });
            out_nhwc.resize(size_t(M) * CONV_CH);
            linear_one(col.data(), M, W, out_nhwc.data(), bias.data());
            NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    float* row = out_nhwc.data() + size_t(m) * CONV_CH;
                    for (int c = 0; c < CONV_CH; ++c) row[c] = gelu_exact(row[c]);
                }
            });
        };

        std::vector<float> c2, c3;
        run_conv480(c1, H1, T1, H2, T2, conv2_w, conv2_b, c2);
        c1.clear(); c1.shrink_to_fit();
        run_conv480(c2, H2, T2, H3, T3, conv3_w, conv3_b, c3);
        c2.clear(); c2.shrink_to_fit();

        // 2. Permute c3 [B, H3=16, T3, C=480] -> [T_enc, C*H3=7680] (only valid frames per chunk!)
        // Note: PyTorch does permute(0, 3, 1, 2).view(b, t, c * f) => c outer (0..479), f inner (0..15)!
        std::vector<int> out_lens(static_cast<size_t>(n_chunks));
        int T_enc = 0;
        for (int b = 0; b < n_chunks; ++b) {
            out_lens[size_t(b)] = feat_extract_out_len(chunk_lens[size_t(b)]);
            T_enc += out_lens[size_t(b)];
        }
        std::vector<float> flat_in(static_cast<size_t>(T_enc) * (CONV_CH * H3));
        std::vector<int> enc_chunk_pos(static_cast<size_t>(T_enc));
        int cursor = 0;
        for (int b = 0; b < n_chunks; ++b) {
            int L = out_lens[size_t(b)];
            const float* b_c3 = c3.data() + size_t(b) * H3 * T3 * CONV_CH;
            for (int t = 0; t < L; ++t) {
                float* dst = flat_in.data() + size_t(cursor) * (CONV_CH * H3);
                for (int c = 0; c < CONV_CH; ++c) {
                    for (int f = 0; f < H3; ++f) {
                        dst[size_t(c) * H3 + f] = b_c3[(size_t(f) * T3 + t) * CONV_CH + c];
                    }
                }
                enc_chunk_pos[size_t(cursor)] = t;
                cursor++;
            }
        }
        c3.clear(); c3.shrink_to_fit();

        // conv_out: [T_enc, 7680] -> [T_enc, 896] + per-chunk SinusoidsPositionEmbedding
        std::vector<float> h(size_t(T_enc) * ENC_DIM);
        linear_one(flat_in.data(), T_enc, conv_out_w, h.data(), nullptr);
        for (int i = 0; i < T_enc; ++i) {
            int pos = std::min(enc_chunk_pos[size_t(i)], MAX_SRC_POS - 1);
            const float* pe = enc_sin_pe.data() + size_t(pos) * ENC_DIM;
            float* dst = h.data() + size_t(i) * ENC_DIM;
            for (int d = 0; d < ENC_DIM; ++d) dst[d] += pe[d];
        }

        // Build windowed attention boundaries (cu_seqlens)
        int win_aftercnn = T3 * (N_WIN_INFER / (N_WINDOW * 2));
        if (win_aftercnn <= 0) win_aftercnn = T_enc;
        std::vector<int> cu_seqlens;
        cu_seqlens.push_back(0);
        for (int s = 0; s < T_enc; s += win_aftercnn) {
            cu_seqlens.push_back(std::min(T_enc, s + win_aftercnn));
        }

        // 3. 18-Layer AuT Transformer Encoder on Shared XDNA2 NPU!
        std::vector<float> norm(size_t(T_enc) * ENC_DIM);
        std::vector<float> Q(size_t(T_enc) * ENC_DIM);
        std::vector<float> K(size_t(T_enc) * ENC_DIM);
        std::vector<float> V(size_t(T_enc) * ENC_DIM);
        std::vector<float> attn_out(size_t(T_enc) * ENC_DIM);
        std::vector<float> proj_out(size_t(T_enc) * ENC_DIM);
        std::vector<float> fc1_out(size_t(T_enc) * ENC_FFN);
        const float attn_scale = 1.0f / std::sqrt(float(ENC_HD));

        for (int li = 0; li < ENC_LAYERS; ++li) {
            auto& L = enc_layers[size_t(li)];
            layer_norm(h.data(), norm.data(), T_enc, ENC_DIM, L.ln1_w.data(), L.ln1_b.data(), 1e-5f);
            linear_multi(norm.data(), T_enc, ENC_DIM, {{&L.q_w, Q.data()}, {&L.k_w, K.data()}, {&L.v_w, V.data()}});
            NpuThreadPool::global().parallel_for(T_enc, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* qr = Q.data() + size_t(t) * ENC_DIM;
                    float* kr = K.data() + size_t(t) * ENC_DIM;
                    float* vr = V.data() + size_t(t) * ENC_DIM;
                    for (int d = 0; d < ENC_DIM; ++d) {
                        qr[d] += L.q_b[size_t(d)];
                        kr[d] += L.k_b[size_t(d)];
                        vr[d] += L.v_b[size_t(d)];
                    }
                }
            });

            // Windowed bidirectional multi-head attention (14 heads, hd=64)
            for (size_t wi = 0; wi + 1 < cu_seqlens.size(); ++wi) {
                int s0 = cu_seqlens[wi];
                int s1 = cu_seqlens[wi + 1];
                int wlen = s1 - s0;
                NpuThreadPool::global().parallel_for(ENC_HEADS, [&](int h0, int h1) {
                    std::vector<float> scores(static_cast<size_t>(wlen));
                    for (int hd = h0; hd < h1; ++hd) {
                        int hoff = hd * ENC_HD;
                        for (int q = s0; q < s1; ++q) {
                            const float* qv = Q.data() + size_t(q) * ENC_DIM + hoff;
                            float mx = -1e30f;
                            for (int k = 0; k < wlen; ++k) {
                                const float* kv = K.data() + size_t(s0 + k) * ENC_DIM + hoff;
                                float sc = dot_f32_simd(qv, kv, ENC_HD) * attn_scale;
                                scores[size_t(k)] = sc;
                                if (sc > mx) mx = sc;
                            }
                            float sum = 0.0f;
                            for (int k = 0; k < wlen; ++k) {
                                scores[size_t(k)] = std::exp(scores[size_t(k)] - mx);
                                sum += scores[size_t(k)];
                            }
                            float inv = 1.0f / sum;
                            float* dst = attn_out.data() + size_t(q) * ENC_DIM + hoff;
                            std::memset(dst, 0, ENC_HD * sizeof(float));
                            for (int k = 0; k < wlen; ++k) {
                                axpy_f32_simd(dst, V.data() + size_t(s0 + k) * ENC_DIM + hoff, scores[size_t(k)] * inv, ENC_HD);
                            }
                        }
                    }
                });
            }

            linear_one(attn_out.data(), T_enc, L.o_w, proj_out.data(), L.o_b.data());
            for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];

            layer_norm(h.data(), norm.data(), T_enc, ENC_DIM, L.ln2_w.data(), L.ln2_b.data(), 1e-5f);
            linear_one(norm.data(), T_enc, L.fc1_w, fc1_out.data(), L.fc1_b.data());
            NpuThreadPool::global().parallel_for(T_enc, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* r = fc1_out.data() + size_t(t) * ENC_FFN;
                    for (int j = 0; j < ENC_FFN; ++j) r[j] = gelu_exact(r[j]);
                }
            });
            linear_one(fc1_out.data(), T_enc, L.fc2_w, proj_out.data(), L.fc2_b.data());
            for (size_t i = 0; i < h.size(); ++i) h[i] += proj_out[i];
        }

        // 4. ln_post -> proj1 -> GELU -> proj2 -> [T_enc, 1024]
        layer_norm(h.data(), norm.data(), T_enc, ENC_DIM, ln_post_w.data(), ln_post_b.data(), 1e-5f);
        linear_one(norm.data(), T_enc, proj1_w, proj_out.data(), proj1_b.data());
        for (float& v : proj_out) v = gelu_exact(v);
        audio_emb_out.resize(size_t(T_enc) * DEC_DIM);
        linear_one(proj_out.data(), T_enc, proj2_w, audio_emb_out.data(), proj2_b.data());
        return T_enc;
    }

    // ---- RoPE & QK-Norm Helpers for Qwen3-0.6B Decoder ----
    void apply_qk_norm_rope(float* vec, int n_heads, const float* norm_w, int pos) const {
        const int half = DEC_HD / 2;
        const int p = std::min(pos, 4095);
        const float* c = dec_rope_cos.data() + size_t(p) * half;
        const float* s = dec_rope_sin.data() + size_t(p) * half;
        for (int h = 0; h < n_heads; ++h) {
            float* v = vec + size_t(h) * DEC_HD;
            float ss = dot_f32_simd(v, v, DEC_HD);
            float inv = 1.0f / std::sqrt(ss / float(DEC_HD) + DEC_EPS);
            for (int i = 0; i < DEC_HD; ++i) v[i] = v[i] * inv * norm_w[i];
            for (int i = 0; i < half; ++i) {
                float x0 = v[i], x1 = v[i + half];
                v[i]        = x0 * c[i] - x1 * s[i];
                v[i + half] = x1 * c[i] + x0 * s[i];
            }
        }
    }

    static std::string canonicalize_language(const std::string& lang_in) {
        std::string s = lang_in;
        while (!s.empty() && std::isspace((unsigned char)s.front())) s.erase(s.begin());
        while (!s.empty() && std::isspace((unsigned char)s.back())) s.pop_back();
        if (s.empty()) return {};
        std::string low = s;
        for (char& c : low) c = char(std::tolower((unsigned char)c));
        static const std::unordered_map<std::string, std::string> iso_map = {
            {"en", "English"}, {"zh", "Chinese"}, {"yue", "Cantonese"}, {"ar", "Arabic"},
            {"de", "German"},  {"fr", "French"},  {"es", "Spanish"},    {"pt", "Portuguese"},
            {"id", "Indonesian"}, {"it", "Italian"}, {"ko", "Korean"},  {"ru", "Russian"},
            {"th", "Thai"},    {"vi", "Vietnamese"}, {"ja", "Japanese"}, {"tr", "Turkish"},
            {"hi", "Hindi"},   {"ms", "Malay"},   {"nl", "Dutch"},      {"sv", "Swedish"},
            {"da", "Danish"},  {"fi", "Finnish"}, {"pl", "Polish"},     {"cs", "Czech"},
            {"tl", "Filipino"}, {"fa", "Persian"}, {"el", "Greek"},     {"ro", "Romanian"},
            {"hu", "Hungarian"}, {"mk", "Macedonian"}
        };
        auto it = iso_map.find(low);
        if (it != iso_map.end()) return it->second;
        low[0] = char(std::toupper((unsigned char)low[0]));
        return low;
    }

    struct TranscribeResult {
        std::string text;
        std::string language;
        double duration_sec = 0.0;
        double enc_ms = 0.0;
        double prefill_ms = 0.0;
        double decode_ms = 0.0;
        int audio_tokens = 0;
        int decoded_tokens = 0;
    };

    TranscribeResult transcribe_chunk(const float* wav, int n_samples,
                                      const std::string& forced_lang,
                                      const std::string& system_prompt,
                                      int max_new_tokens) {
        TranscribeResult res;
        auto t0 = std::chrono::steady_clock::now();

        // 1. Mel spectrogram + Audio Encoder (XDNA2)
        std::vector<float> mel;
        int T_mel = compute_mel_spectrogram(wav, n_samples, mel);
        if (T_mel <= 0) return res;
        std::vector<float> audio_emb;
        int T_enc = run_audio_encoder(mel, T_mel, audio_emb);
        res.audio_tokens = T_enc;
        auto t1 = std::chrono::steady_clock::now();
        res.enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 2. Build prompt tokens:
        // <|im_start|>system\n{system_prompt}<|im_end|>\n<|im_start|>user\n<|audio_start|>{T_enc * audio_pad}<|audio_end|><|im_end|>\n<|im_start|>assistant\n[language X<asr_text>]
        std::string prefix_str = "<|im_start|>system\n" + system_prompt + "<|im_end|>\n<|im_start|>user\n<|audio_start|>";
        std::string suffix_str = "<|audio_end|><|im_end|>\n<|im_start|>assistant\n";
        if (!forced_lang.empty()) suffix_str += "language " + forced_lang;

        std::vector<int32_t> prefix_ids = tok.encode(prefix_str);
        std::vector<int32_t> suffix_ids = tok.encode(suffix_str);
        if (!forced_lang.empty()) suffix_ids.push_back(TOK_ASR_TEXT);

        const int T_prompt = int(prefix_ids.size()) + T_enc + int(suffix_ids.size());
        const int max_ctx = T_prompt + max_new_tokens + 4;

        // Build prompt embeddings [T_prompt, 1024]
        std::vector<float> H(size_t(T_prompt) * DEC_DIM);
        auto copy_tok_emb = [&](int pos, int32_t tid) {
            int clamped = std::max(0, std::min(int(tid), vocab_size - 1));
            bf16_to_fp32_vec(embed_bf16.data() + size_t(clamped) * DEC_DIM, H.data() + size_t(pos) * DEC_DIM, DEC_DIM, false);
        };
        int cur_pos = 0;
        for (int32_t tid : prefix_ids) copy_tok_emb(cur_pos++, tid);
        std::memcpy(H.data() + size_t(cur_pos) * DEC_DIM, audio_emb.data(), size_t(T_enc) * DEC_DIM * sizeof(float));
        cur_pos += T_enc;
        for (int32_t tid : suffix_ids) copy_tok_emb(cur_pos++, tid);

        // Allocate KV cache [DEC_LAYERS][max_ctx * 1024]
        const int kv_dim = DEC_KV_HEADS * DEC_HD; // 1024
        const int q_dim  = DEC_Q_HEADS * DEC_HD;  // 2048
        const int kv_grp = DEC_Q_HEADS / DEC_KV_HEADS; // 2
        const float attn_scale = 1.0f / std::sqrt(float(DEC_HD));

        std::vector<std::vector<float>> K_cache(DEC_LAYERS, std::vector<float>(size_t(max_ctx) * kv_dim));
        std::vector<std::vector<float>> V_cache(DEC_LAYERS, std::vector<float>(size_t(max_ctx) * kv_dim));

        // 3. Prefill all T_prompt tokens through 28L Qwen3-0.6B on Shared XDNA2!
        std::vector<float> norm(size_t(T_prompt) * DEC_DIM);
        std::vector<float> Q(size_t(T_prompt) * q_dim);
        std::vector<float> attn_out(size_t(T_prompt) * q_dim);
        std::vector<float> o_out(size_t(T_prompt) * DEC_DIM);
        std::vector<float> gate(size_t(T_prompt) * DEC_FFN);
        std::vector<float> up(size_t(T_prompt) * DEC_FFN);

        for (int li = 0; li < DEC_LAYERS; ++li) {
            auto& L = dec_layers[size_t(li)];
            float* kc = K_cache[size_t(li)].data();
            float* vc = V_cache[size_t(li)].data();

            rms_norm(H.data(), norm.data(), T_prompt, DEC_DIM, L.in_norm.data(), DEC_EPS);
            linear_multi(norm.data(), T_prompt, DEC_DIM, {{&L.q_w, Q.data()}, {&L.k_w, kc}, {&L.v_w, vc}});

            NpuThreadPool::global().parallel_for(T_prompt, [&](int p0, int p1) {
                for (int p = p0; p < p1; ++p) {
                    apply_qk_norm_rope(Q.data() + size_t(p) * q_dim, DEC_Q_HEADS, L.q_norm.data(), p);
                    apply_qk_norm_rope(kc + size_t(p) * kv_dim, DEC_KV_HEADS, L.k_norm.data(), p);
                }
            });

            // Causal GQA attention across T_prompt tokens
            NpuThreadPool::global().parallel_for(DEC_Q_HEADS, [&](int h0, int h1) {
                std::vector<float> sc(static_cast<size_t>(T_prompt));
                for (int h = h0; h < h1; ++h) {
                    int kh = h / kv_grp;
                    for (int t = 0; t < T_prompt; ++t) {
                        const float* qv = Q.data() + size_t(t) * q_dim + size_t(h) * DEC_HD;
                        float mx = -1e30f;
                        for (int k = 0; k <= t; ++k) {
                            const float* kv = kc + size_t(k) * kv_dim + size_t(kh) * DEC_HD;
                            float s = dot_f32_simd(qv, kv, DEC_HD) * attn_scale;
                            sc[size_t(k)] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (int k = 0; k <= t; ++k) {
                            sc[size_t(k)] = std::exp(sc[size_t(k)] - mx);
                            sum += sc[size_t(k)];
                        }
                        float inv = 1.0f / sum;
                        float* dst = attn_out.data() + size_t(t) * q_dim + size_t(h) * DEC_HD;
                        std::memset(dst, 0, DEC_HD * sizeof(float));
                        for (int k = 0; k <= t; ++k) {
                            axpy_f32_simd(dst, vc + size_t(k) * kv_dim + size_t(kh) * DEC_HD, sc[size_t(k)] * inv, DEC_HD);
                        }
                    }
                }
            });

            linear_one(attn_out.data(), T_prompt, L.o_w, o_out.data());
            for (size_t i = 0; i < H.size(); ++i) H[i] += o_out[i];

            rms_norm(H.data(), norm.data(), T_prompt, DEC_DIM, L.post_norm.data(), DEC_EPS);
            linear_multi(norm.data(), T_prompt, DEC_DIM, {{&L.gate_w, gate.data()}, {&L.up_w, up.data()}});
            NpuThreadPool::global().parallel_for(T_prompt, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* gr = gate.data() + size_t(t) * DEC_FFN;
                    const float* ur = up.data() + size_t(t) * DEC_FFN;
                    for (int j = 0; j < DEC_FFN; ++j) gr[j] = silu_f32(gr[j]) * ur[j];
                }
            });
            linear_one(gate.data(), T_prompt, L.down_w, o_out.data());
            for (size_t i = 0; i < H.size(); ++i) H[i] += o_out[i];
        }

        // First token from last prefill hidden state
        std::vector<float> cur_h(DEC_DIM);
        std::memcpy(cur_h.data(), H.data() + size_t(T_prompt - 1) * DEC_DIM, DEC_DIM * sizeof(float));
        auto t2 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

        // 4. Autoregressive Greedy Decode on Q4_0 AVX-512 (~120+ tok/s on Zen 5!)
        std::vector<float> d_norm(DEC_DIM), d_q(q_dim), d_att(q_dim), d_o(DEC_DIM);
        std::vector<float> d_gate(DEC_FFN), d_up(DEC_FFN), logits(static_cast<size_t>(vocab_size));
        std::vector<int32_t> gen_ids;
        gen_ids.reserve(size_t(max_new_tokens));

        auto sample_greedy = [&]() -> int32_t {
            rms_norm(cur_h.data(), d_norm.data(), 1, DEC_DIM, dec_final_norm.data(), DEC_EPS);
            lm_head_q4.gemv(d_norm.data(), logits.data());
            int32_t best = 0;
            float best_v = logits[0];
            for (int i = 1; i < vocab_size; ++i) {
                if (logits[size_t(i)] > best_v) { best_v = logits[size_t(i)]; best = i; }
            }
            return best;
        };

        int32_t next_tok = sample_greedy();
        int kv_len = T_prompt;

        for (int step = 0; step < max_new_tokens; ++step) {
            if (next_tok == TOK_IM_END || next_tok == TOK_EOT) break;
            gen_ids.push_back(next_tok);

            // Simple repetition guard against runaway decoder loops
            if (gen_ids.size() >= 16) {
                bool rep = true;
                for (int r = 1; r <= 8; ++r) {
                    if (gen_ids[gen_ids.size() - size_t(r)] != gen_ids[gen_ids.size() - 8 - size_t(r)]) { rep = false; break; }
                }
                if (rep) break;
            }

            if (step + 1 >= max_new_tokens || kv_len >= max_ctx) break;
            bf16_to_fp32_vec(embed_bf16.data() + size_t(next_tok) * DEC_DIM, cur_h.data(), DEC_DIM, false);

            for (int li = 0; li < DEC_LAYERS; ++li) {
                auto& L = dec_layers[size_t(li)];
                float* kc = K_cache[size_t(li)].data();
                float* vc = V_cache[size_t(li)].data();
                float* k_cur = kc + size_t(kv_len) * kv_dim;
                float* v_cur = vc + size_t(kv_len) * kv_dim;

                rms_norm(cur_h.data(), d_norm.data(), 1, DEC_DIM, L.in_norm.data(), DEC_EPS);
                L.q_q4.gemv(d_norm.data(), d_q.data());
                L.k_q4.gemv(d_norm.data(), k_cur);
                L.v_q4.gemv(d_norm.data(), v_cur);

                apply_qk_norm_rope(d_q.data(), DEC_Q_HEADS, L.q_norm.data(), kv_len);
                apply_qk_norm_rope(k_cur, DEC_KV_HEADS, L.k_norm.data(), kv_len);

                int seq_len = kv_len + 1;
                NpuThreadPool::global().parallel_for(DEC_Q_HEADS, [&](int h0, int h1) {
                    std::vector<float> sc(static_cast<size_t>(seq_len));
                    for (int h = h0; h < h1; ++h) {
                        int kh = h / kv_grp;
                        const float* qv = d_q.data() + size_t(h) * DEC_HD;
                        float mx = -1e30f;
                        for (int k = 0; k < seq_len; ++k) {
                            float s = dot_f32_simd(qv, kc + size_t(k) * kv_dim + size_t(kh) * DEC_HD, DEC_HD) * attn_scale;
                            sc[size_t(k)] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (int k = 0; k < seq_len; ++k) { sc[size_t(k)] = std::exp(sc[size_t(k)] - mx); sum += sc[size_t(k)]; }
                        float inv = 1.0f / sum;
                        float* dst = d_att.data() + size_t(h) * DEC_HD;
                        std::memset(dst, 0, DEC_HD * sizeof(float));
                        for (int k = 0; k < seq_len; ++k) {
                            axpy_f32_simd(dst, vc + size_t(k) * kv_dim + size_t(kh) * DEC_HD, sc[size_t(k)] * inv, DEC_HD);
                        }
                    }
                });

                L.o_q4.gemv(d_att.data(), d_o.data());
                for (int i = 0; i < DEC_DIM; ++i) cur_h[size_t(i)] += d_o[size_t(i)];

                rms_norm(cur_h.data(), d_norm.data(), 1, DEC_DIM, L.post_norm.data(), DEC_EPS);
                L.gate_q4.gemv(d_norm.data(), d_gate.data());
                L.up_q4.gemv(d_norm.data(), d_up.data());
                for (int j = 0; j < DEC_FFN; ++j) d_gate[size_t(j)] = silu_f32(d_gate[size_t(j)]) * d_up[size_t(j)];
                L.down_q4.gemv(d_gate.data(), d_o.data());
                for (int i = 0; i < DEC_DIM; ++i) cur_h[size_t(i)] += d_o[size_t(i)];
            }
            kv_len++;
            next_tok = sample_greedy();
        }

        auto t3 = std::chrono::steady_clock::now();
        res.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        res.decoded_tokens = int(gen_ids.size());

        // 5. Parse output ("language English<asr_text>..." or pure text if forced_lang)
        if (!forced_lang.empty()) {
            res.language = forced_lang;
            std::string raw;
            for (int32_t id : gen_ids) if (id != TOK_ASR_TEXT) raw += tok.decode_token(id);
            res.text = raw;
        } else {
            size_t tag_idx = gen_ids.size();
            for (size_t i = 0; i < gen_ids.size(); ++i) {
                if (gen_ids[i] == TOK_ASR_TEXT) { tag_idx = i; break; }
            }
            if (tag_idx < gen_ids.size()) {
                std::string meta, txt;
                for (size_t i = 0; i < tag_idx; ++i) meta += tok.decode_token(gen_ids[i]);
                for (size_t i = tag_idx + 1; i < gen_ids.size(); ++i) txt += tok.decode_token(gen_ids[i]);
                size_t lp = meta.find("language ");
                if (lp != std::string::npos) {
                    std::string lv = meta.substr(lp + 9);
                    while (!lv.empty() && std::isspace((unsigned char)lv.back())) lv.pop_back();
                    if (lv != "None" && lv != "none") res.language = lv;
                }
                res.text = txt;
            } else {
                std::string raw;
                for (int32_t id : gen_ids) raw += tok.decode_token(id);
                res.text = raw;
            }
        }
        // Trim whitespace
        while (!res.text.empty() && std::isspace((unsigned char)res.text.front())) res.text.erase(res.text.begin());
        while (!res.text.empty() && std::isspace((unsigned char)res.text.back())) res.text.pop_back();
        return res;
    }

    // Transcode arbitrary audio formats (.mp3, .m4a, .ogg, .flac, .webm, .opus, ...)
    // to 16 kHz mono 16-bit WAV via fork/execvp("ffmpeg") (zero shell injection).
    static bool transcode_to_wav_ffmpeg(const uint8_t* raw_bytes, size_t raw_len,
                                        std::vector<uint8_t>& wav_out, std::string& err) {
        char in_tmpl[]  = "/tmp/halo_asr_in_XXXXXX";
        char out_tmpl[] = "/tmp/halo_asr_out_XXXXXX";
        int fd_in = ::mkstemp(in_tmpl);
        if (fd_in < 0) { err = "Failed to create temporary audio input file"; return false; }
        int fd_out = ::mkstemp(out_tmpl);
        if (fd_out < 0) { ::close(fd_in); ::unlink(in_tmpl); err = "Failed to create temporary audio output file"; return false; }

        std::string in_path(in_tmpl);
        std::string out_path(out_tmpl);
        struct Cleanup {
            std::string a, b;
            ~Cleanup() { ::unlink(a.c_str()); ::unlink(b.c_str()); }
        } cleanup{in_path, out_path};

        size_t written = 0;
        while (written < raw_len) {
            ssize_t n = ::write(fd_in, raw_bytes + written, raw_len - written);
            if (n <= 0) { ::close(fd_in); ::close(fd_out); err = "Failed writing temp audio input"; return false; }
            written += size_t(n);
        }
        ::close(fd_in);
        ::close(fd_out);

        pid_t pid = ::fork();
        if (pid < 0) { err = "fork() failed for ffmpeg audio transcoding"; return false; }
        if (pid == 0) {
            const char* argv[] = {
                "ffmpeg", "-y", "-nostdin", "-loglevel", "error",
                "-i", in_path.c_str(),
                "-ar", "16000", "-ac", "1", "-c:a", "pcm_s16le",
                "-f", "wav", out_path.c_str(), nullptr
            };
            ::execvp("ffmpeg", const_cast<char* const*>(argv));
            _exit(127);
        }
        int status = 0;
        if (::waitpid(pid, &status, 0) < 0 || !WIFEXITED(status) || WEXITSTATUS(status) != 0) {
            int code = WIFEXITED(status) ? WEXITSTATUS(status) : -1;
            err = (code == 127)
                ? "Unsupported non-WAV audio format and 'ffmpeg' is not installed"
                : ("ffmpeg failed to decode audio payload (exit=" + std::to_string(code) + ")");
            return false;
        }
        std::ifstream ifs(out_path, std::ios::binary | std::ios::ate);
        if (!ifs) { err = "Failed reading ffmpeg WAV output"; return false; }
        std::streamsize sz = ifs.tellg();
        if (sz < 44) { err = "ffmpeg produced empty WAV output"; return false; }
        ifs.seekg(0, std::ios::beg);
        wav_out.resize(static_cast<size_t>(sz));
        if (!ifs.read(reinterpret_cast<char*>(wav_out.data()), sz)) {
            err = "Failed reading ffmpeg WAV bytes";
            return false;
        }
        return true;
    }

    // Decode native WAV or ffmpeg-supported audio (.mp3/.m4a/.ogg/.flac/.webm) to 16 kHz mono float32 PCM
    static bool decode_audio_to_pcm16k(const uint8_t* audio_bytes, size_t audio_len,
                                       std::vector<float>& pcm_out, double& duration_sec,
                                       std::string& err) {
        if (audio_len >= 12 &&
            std::memcmp(audio_bytes, "RIFF", 4) == 0 &&
            std::memcmp(audio_bytes + 8, "WAVE", 4) == 0) {
            return decode_wav_16k(audio_bytes, audio_len, pcm_out, duration_sec, err);
        }
        std::vector<uint8_t> wav_buf;
        if (!transcode_to_wav_ffmpeg(audio_bytes, audio_len, wav_buf, err)) return false;
        return decode_wav_16k(wav_buf.data(), wav_buf.size(), pcm_out, duration_sec, err);
    }

    // Transcribe an arbitrary-length 16 kHz mono float32 PCM buffer (with automatic 30s chunking)
    bool transcribe_pcm16k(const float* pcm, int total_samples,
                           const std::string& language_hint,
                           const std::string& prompt_hint,
                           TranscribeResult& out) {
        std::string forced_lang = canonicalize_language(language_hint);
        out = TranscribeResult{};
        out.duration_sec = double(total_samples) / double(SR);
        if (total_samples <= 0) return true;

        const int max_chunk_samples = 30 * SR; // 30s chunks
        int offset = 0;
        while (offset < total_samples) {
            int end = std::min(total_samples, offset + max_chunk_samples);
            // If more audio remains, pick lowest-energy 100ms split point in [end - 2s, end]
            if (end < total_samples && end - offset > 4 * SR) {
                int search_lo = std::max(offset + 5 * SR, end - 2 * SR);
                int win = SR / 10; // 100ms
                float best_e = 1e30f;
                int best_pos = end;
                for (int p = search_lo; p + win <= end; p += win / 2) {
                    float e = dot_f32_simd(pcm + p, pcm + p, win);
                    if (e < best_e) { best_e = e; best_pos = p + win / 2; }
                }
                end = best_pos;
            }
            auto cr = transcribe_chunk(pcm + offset, end - offset, forced_lang, prompt_hint, 512);
            if (!cr.text.empty()) {
                if (!out.text.empty()) out.text += " ";
                out.text += cr.text;
            }
            if (out.language.empty() && !cr.language.empty()) out.language = cr.language;
            out.enc_ms += cr.enc_ms;
            out.prefill_ms += cr.prefill_ms;
            out.decode_ms += cr.decode_ms;
            out.audio_tokens += cr.audio_tokens;
            out.decoded_tokens += cr.decoded_tokens;
            offset = end;
        }
        return true;
    }

    // Accepts native WAV directly (zero overhead) OR any ffmpeg-supported format (.mp3/.m4a/.ogg/.flac/.webm)
    bool transcribe_audio(const uint8_t* audio_bytes, size_t audio_len,
                          const std::string& language_hint,
                          const std::string& prompt_hint,
                          TranscribeResult& out, std::string& err) {
        std::vector<float> pcm;
        double dur = 0.0;
        if (!decode_audio_to_pcm16k(audio_bytes, audio_len, pcm, dur, err)) return false;
        return transcribe_pcm16k(pcm.data(), int(pcm.size()), language_hint, prompt_hint, out);
    }

    // ---- Top-Level WAV Transcription (with automatic 30s chunking for long audio) ----
    bool transcribe_wav(const uint8_t* wav_bytes, size_t wav_len,
                        const std::string& language_hint,
                        const std::string& prompt_hint,
                        TranscribeResult& out, std::string& err) {
        std::vector<float> pcm;
        double dur = 0.0;
        if (!decode_wav_16k(wav_bytes, wav_len, pcm, dur, err)) return false;
        return transcribe_pcm16k(pcm.data(), int(pcm.size()), language_hint, prompt_hint, out);
    }
};

} // namespace halo::npu
