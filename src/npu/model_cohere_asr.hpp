#pragma once
#include <algorithm>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "model_asr.hpp"
#include "npu_pool.hpp"
#include "safetensors.hpp"
#include "xdna_engine.hpp"

namespace halo::npu {

// ============================================================================
// Cohere Transcribe 2 Nano (CohereLabs/cohere-transcribe-2.0-nano, Apache-2.0)
// Embedded on Shared XDNA2 NPU + Zen 5 AVX-512
//
// Architecture (CohereAsrV2ForConditionalGeneration, ~456M params):
//  - Front end: 16 kHz mono PCM -> deterministic dither (1e-5) -> pre-emphasis
//    (0.97) -> 512-FFT / 400-win symmetric Hann / 160-hop STFT -> 128 Slaney
//    log-mel filterbank -> per-feature zero-mean unit-variance normalization
//  - Subsampling: 8x depthwise-separable Conv2D (256 ch, k=3, s=2, p=1, SiLU)
//    + linear projection (4096 -> 768) accelerated on XDNA2
//  - Encoder: 24L FastConformer (d=768, 8 heads hd=96, FFN=2304, macaron 0.5x
//    SwiGLU, per-head QK RMSNorm + RoPE theta=10000, GLU + DW k=9 + folded BN
//    + SiLU conv module), all dense projections accelerated on XDNA2 ATB
//  - Bridge: Linear(768 -> 1024) + precomputed cross-attn K/V on XDNA2
//  - Decoder: 4L Transformer (d=1024, 8Q/4KV GQA self-attn with QK-norm + RoPE,
//    8H cross-attn with QK-norm, SwiGLU FFN=3072, tied 16384-vocab LM head)
//    running on Q4_0 AVX-512
// ============================================================================

struct CohereSpTokenizer {
    std::vector<std::string> id_to_piece;
    std::vector<uint8_t>     is_special;
    std::unordered_map<std::string, int32_t> piece_to_id;

    int32_t id_start       = 13764; // "▁" (decoder_start_token_id)
    int32_t id_start_ctx   = 7;     // "<|startofcontext|>"
    int32_t id_sot         = 4;     // "<|startoftranscript|>"
    int32_t id_pnc         = 5;     // "<|pnc|>"
    int32_t id_nopnc       = 6;     // "<|nopnc|>"
    int32_t id_verbatim    = 221;   // "<|verbatim|>"
    int32_t id_clean       = 222;   // "<|clean|>"
    int32_t id_unklang     = 21;    // "<|unklang|>"
    int32_t id_eos         = 3;     // "<|endoftext|>"
    int32_t id_nospeech    = 1;     // "<|nospeech|>"
    int32_t id_pad         = 2;     // "<pad>"

    int32_t find_id(const std::string& token, int32_t fallback = -1) const {
        auto it = piece_to_id.find(token);
        return (it != piece_to_id.end()) ? it->second : fallback;
    }

    bool load_tokenizer_json(const std::string& path) {
        std::ifstream ifs(path, std::ios::binary);
        if (!ifs) return false;
        std::ostringstream oss;
        oss << ifs.rdbuf();
        std::string txt = oss.str();
        if (txt.empty()) return false;

        std::vector<std::pair<int32_t, std::string>> entries;
        std::vector<int32_t> special_ids;
        int32_t max_id = 0;

        MiniJsonCursor cur{txt.data(), txt.size(), 0};
        if (!cur.consume('{')) return false;
        while (cur.pos < cur.len) {
            if (cur.consume('}')) break;
            std::string top_key;
            if (!cur.parse_string(top_key)) break;
            if (!cur.consume(':')) break;

            if (top_key == "added_tokens") {
                if (cur.consume('[')) {
                    while (cur.pos < cur.len) {
                        if (cur.consume(']')) break;
                        int32_t tid = -1;
                        std::string content;
                        bool spec = false;
                        if (cur.consume('{')) {
                            while (cur.pos < cur.len) {
                                if (cur.consume('}')) break;
                                std::string k;
                                if (!cur.parse_string(k)) break;
                                cur.consume(':');
                                if (k == "id") {
                                    uint64_t u = 0;
                                    if (cur.parse_u64(u)) tid = int32_t(u);
                                } else if (k == "content") {
                                    cur.parse_string(content);
                                } else if (k == "special") {
                                    cur.skip_ws();
                                    if (cur.pos + 4 <= cur.len && std::memcmp(cur.s + cur.pos, "true", 4) == 0) {
                                        spec = true;
                                        cur.pos += 4;
                                    } else {
                                        cur.skip_value();
                                    }
                                } else {
                                    cur.skip_value();
                                }
                                cur.consume(',');
                            }
                        }
                        if (tid >= 0 && !content.empty()) {
                            entries.push_back({tid, content});
                            if (tid > max_id) max_id = tid;
                            if (spec) special_ids.push_back(tid);
                        }
                        cur.consume(',');
                    }
                }
            } else if (top_key == "model") {
                if (cur.consume('{')) {
                    while (cur.pos < cur.len) {
                        if (cur.consume('}')) break;
                        std::string mk;
                        if (!cur.parse_string(mk)) break;
                        cur.consume(':');
                        if (mk == "vocab") {
                            if (cur.consume('{')) {
                                entries.reserve(entries.size() + 16500);
                                while (cur.pos < cur.len) {
                                    if (cur.consume('}')) break;
                                    std::string piece;
                                    uint64_t u = 0;
                                    if (!cur.parse_string(piece)) break;
                                    if (!cur.consume(':')) break;
                                    if (!cur.parse_u64(u)) break;
                                    int32_t tid = int32_t(u);
                                    entries.push_back({tid, std::move(piece)});
                                    if (tid > max_id) max_id = tid;
                                    cur.consume(',');
                                }
                            }
                        } else {
                            cur.skip_value();
                        }
                        cur.consume(',');
                    }
                }
            } else {
                cur.skip_value();
            }
            cur.consume(',');
        }

        if (entries.empty()) return false;
        id_to_piece.assign(size_t(max_id + 1), {});
        is_special.assign(size_t(max_id + 1), 0);
        piece_to_id.clear();
        piece_to_id.reserve(size_t(max_id + 1) * 2);

        for (auto& e : entries) {
            if (e.first >= 0 && e.first <= max_id) {
                id_to_piece[size_t(e.first)] = e.second;
                piece_to_id[e.second] = e.first;
            }
        }
        for (int32_t sid : special_ids) {
            if (sid >= 0 && sid <= max_id) is_special[size_t(sid)] = 1;
        }

        id_start     = find_id("\xE2\x96\x81", 13764);
        id_start_ctx = find_id("<|startofcontext|>", 7);
        id_sot       = find_id("<|startoftranscript|>", 4);
        id_pnc       = find_id("<|pnc|>", 5);
        id_nopnc     = find_id("<|nopnc|>", 6);
        id_verbatim  = find_id("<|verbatim|>", 221);
        id_clean     = find_id("<|clean|>", 222);
        id_unklang   = find_id("<|unklang|>", 21);
        id_eos       = find_id("<|endoftext|>", 3);
        id_nospeech  = find_id("<|nospeech|>", 1);
        id_pad       = find_id("<pad>", 2);
        return true;
    }

    static int hex_val(char c) {
        if (c >= '0' && c <= '9') return c - '0';
        if (c >= 'a' && c <= 'f') return c - 'a' + 10;
        if (c >= 'A' && c <= 'F') return c - 'A' + 10;
        return -1;
    }

    // Matches tokenizer.json decoder: Replace("▁" -> " "), ByteFallback(<0xXX>), Fuse, Strip leading space
    std::string decode_ids(const std::vector<int32_t>& ids, bool skip_special = true) const {
        std::string out;
        out.reserve(ids.size() * 4);
        for (int32_t id : ids) {
            if (id < 0 || size_t(id) >= id_to_piece.size()) continue;
            if (skip_special && is_special[size_t(id)]) continue;
            const std::string& p = id_to_piece[size_t(id)];
            if (p.size() == 6 && p[0] == '<' && p[1] == '0' && p[2] == 'x' && p[5] == '>') {
                int hi = hex_val(p[3]);
                int lo = hex_val(p[4]);
                if (hi >= 0 && lo >= 0) {
                    out.push_back(char((hi << 4) | lo));
                    continue;
                }
            }
            for (size_t i = 0; i < p.size(); ) {
                if (i + 2 < p.size() &&
                    uint8_t(p[i]) == 0xE2 && uint8_t(p[i + 1]) == 0x96 && uint8_t(p[i + 2]) == 0x81) {
                    out.push_back(' ');
                    i += 3;
                } else {
                    out.push_back(p[i]);
                    ++i;
                }
            }
        }
        // Strip leading and trailing whitespace (matches CohereAsrV2Processor.decode)
        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.front()))) out.erase(out.begin());
        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
        return out;
    }
};

struct CohereAsrV2NpuModel {
    static constexpr int   SR             = 16000;
    static constexpr int   N_FFT          = 512;
    static constexpr int   WIN_LEN        = 400;
    static constexpr int   HOP_LEN        = 160;
    static constexpr int   N_MELS         = 128;
    static constexpr int   N_FREQ         = N_FFT / 2 + 1; // 257
    static constexpr int   WIN_PAD_L      = (N_FFT - WIN_LEN) / 2; // 56
    static constexpr float PREEMPHASIS    = 0.97f;
    static constexpr float LOG_ZERO_GUARD = 5.960464477539063e-8f; // 2^-24
    static constexpr float MEL_NORM_EPS   = 1e-5f;
    static constexpr float DITHER         = 1e-5f;
    static constexpr float RMS_EPS        = 2.44140625e-10f; // 2^-32
    static constexpr float BN_EPS         = 1e-5f;
    static constexpr float ROPE_THETA     = 10000.0f;
    static constexpr int   MAX_POS        = 4096;

    // Runtime dimensions auto-detected from safetensors shapes
    int SUB_CH          = 256;
    int ENC_LAYERS      = 24;
    int ENC_DIM         = 768;
    int ENC_HEADS       = 8;
    int ENC_HD          = 96;
    int ENC_FFN         = 2304;
    int CONV_K          = 9;

    int DEC_LAYERS      = 4;
    int DEC_DIM         = 1024;
    int DEC_Q_HEADS     = 8;
    int DEC_KV_HEADS    = 4;
    int DEC_CROSS_HEADS = 8;
    int DEC_HD          = 128;
    int DEC_FFN         = 3072;
    int vocab_size      = 16384;
    std::string model_label = "cohere-transcribe-2-nano";

    Xdna1024Engine* xdna = nullptr;
    CohereSpTokenizer tok;
    bool loaded = false;

    // Audio frontend tables
    std::vector<float> hann_win;     // [400] (from safetensors or symmetric Hann)
    std::vector<float> dft_cos;      // [257 * 400]
    std::vector<float> dft_sin;      // [257 * 400]
    std::vector<float> mel_filters;  // [128 * 257] (from safetensors or Slaney)

    // RoPE tables
    std::vector<float> enc_rope_cos; // [MAX_POS * (ENC_HD/2)]
    std::vector<float> enc_rope_sin; // [MAX_POS * (ENC_HD/2)]
    std::vector<float> dec_rope_cos; // [MAX_POS * (DEC_HD/2)]
    std::vector<float> dec_rope_sin; // [MAX_POS * (DEC_HD/2)]

    struct WeightMat {
        int N = 0, K = 0;
        std::vector<uint16_t> bf16;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        std::unique_ptr<Xdna1024Engine::PinnedMatrix> xdna_pm;
#endif
    };

    // Subsampler Conv2D (encoder.pre_encode.*)
    std::vector<float> conv0_w, conv0_b; // [SUB_CH, 9], [SUB_CH]
    std::vector<float> conv2_w, conv2_b; // [SUB_CH, 9], [SUB_CH] (depthwise)
    WeightMat          conv3_w;          // [SUB_CH, SUB_CH] (pointwise)
    std::vector<float> conv3_b;          // [SUB_CH]
    std::vector<float> conv5_w, conv5_b; // [SUB_CH, 9], [SUB_CH] (depthwise)
    WeightMat          conv6_w;          // [SUB_CH, SUB_CH] (pointwise)
    std::vector<float> conv6_b;          // [SUB_CH]
    WeightMat          pre_out_w;        // [ENC_DIM, SUB_CH * 16]
    std::vector<float> pre_out_b;        // [ENC_DIM]

    struct EncLayer {
        std::vector<float> norm_ff1, norm_att, norm_conv, norm_ff2;

        // Macaron FFN1 (SwiGLU with bias)
        WeightMat          ff1_gate_w, ff1_up_w, ff1_down_w;
        std::vector<float> ff1_gate_b, ff1_up_b, ff1_down_b;

        // Bidirectional Self-Attention (no qkv bias, o_proj has bias, per-head QK RMSNorm + RoPE)
        WeightMat          q_w, k_w, v_w, o_w;
        std::vector<float> o_b, q_norm, k_norm;

        // Convolution Module (PW1 + GLU + DW k=9 with folded BatchNorm + SiLU + PW2)
        WeightMat          conv_pw1_w, conv_pw2_w;
        std::vector<float> conv_pw1_b, conv_pw2_b;
        std::vector<float> conv_dw_w; // [ENC_DIM * CONV_K] (BN folded)
        std::vector<float> conv_dw_b; // [ENC_DIM]          (BN folded)

        // Macaron FFN2 (SwiGLU with bias)
        WeightMat          ff2_gate_w, ff2_up_w, ff2_down_w;
        std::vector<float> ff2_gate_b, ff2_up_b, ff2_down_b;
    };
    std::vector<EncLayer> enc_layers;
    std::vector<float>    enc_final_norm; // [ENC_DIM]
    WeightMat             enc_bridge_w;   // [DEC_DIM, ENC_DIM]

    // 4-Layer Transformer Decoder (transf_decoder._decoder.*)
    std::vector<uint16_t> embed_bf16;     // [vocab_size, DEC_DIM]
    Q4DecodeMatrix        lm_head_q4;     // [vocab_size, DEC_DIM] (tied to embed_bf16)
    std::vector<float>    dec_final_norm; // [DEC_DIM]

    struct DecLayer {
        std::vector<float> self_norm, cross_norm, ffn_norm;
        std::vector<float> self_q_norm, self_k_norm;
        std::vector<float> cross_q_norm, cross_k_norm;

        // Self-attention (8Q/4KV GQA, no bias, Q4_0 AVX-512)
        Q4DecodeMatrix self_q_q4, self_k_q4, self_v_q4, self_o_q4;

        // Cross-attention (8Q/8KV, no bias; K/V precomputed over T_enc on XDNA2, Q/O on Q4_0)
        WeightMat      cross_k_w, cross_v_w;
        Q4DecodeMatrix cross_q_q4, cross_o_q4;

        // SwiGLU FFN (no bias, Q4_0 AVX-512)
        Q4DecodeMatrix gate_q4, up_q4, down_q4;
    };
    std::vector<DecLayer> dec_layers;

    static inline float silu_f32(float x) {
        return x / (1.0f + std::exp(-x));
    }

    static inline float sigmoid_f32(float x) {
        return 1.0f / (1.0f + std::exp(-x));
    }

    static int subsampling_out_len(int in_len) {
        if (in_len <= 0) return 0;
        int l = in_len;
        for (int i = 0; i < 3; ++i) l = (l - 1) / 2 + 1;
        return l;
    }

    void build_stft_tables() {
        constexpr double PI = 3.14159265358979323846;
        if (int(hann_win.size()) != WIN_LEN) {
            // Symmetric Hann window (matches torch.hann_window(400, periodic=False))
            hann_win.resize(WIN_LEN);
            for (int n = 0; n < WIN_LEN; ++n) {
                hann_win[size_t(n)] = float(0.5 * (1.0 - std::cos(2.0 * PI * double(n) / double(WIN_LEN - 1))));
            }
        }
        // Pre-windowed 512-pt DFT tables evaluated over the 400 non-zero centered window taps [56..455]
        dft_cos.resize(size_t(N_FREQ) * WIN_LEN);
        dft_sin.resize(size_t(N_FREQ) * WIN_LEN);
        for (int k = 0; k < N_FREQ; ++k) {
            for (int j = 0; j < WIN_LEN; ++j) {
                int n = j + WIN_PAD_L;
                double ang = 2.0 * PI * double(k) * double(n) / double(N_FFT);
                dft_cos[size_t(k) * WIN_LEN + j] = float(std::cos(ang) * double(hann_win[size_t(j)]));
                dft_sin[size_t(k) * WIN_LEN + j] = float(-std::sin(ang) * double(hann_win[size_t(j)]));
            }
        }
        if (int(mel_filters.size()) != N_MELS * N_FREQ) {
            // Slaney 128-mel filterbank [128, 257] fallback
            mel_filters.assign(size_t(N_MELS) * N_FREQ, 0.0f);
            double m_min = Qwen3AsrNpuModel::hz_to_mel_slaney(0.0);
            double m_max = Qwen3AsrNpuModel::hz_to_mel_slaney(double(SR) * 0.5);
            std::vector<double> f_pts(N_MELS + 2);
            for (int i = 0; i < N_MELS + 2; ++i) {
                double m = m_min + (m_max - m_min) * double(i) / double(N_MELS + 1);
                f_pts[size_t(i)] = Qwen3AsrNpuModel::mel_to_hz_slaney(m);
            }
            for (int m = 0; m < N_MELS; ++m) {
                double f_left  = f_pts[size_t(m)];
                double f_mid   = f_pts[size_t(m + 1)];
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
        }
    }

    static void build_rope_table(int hd, float theta, std::vector<float>& cos_out, std::vector<float>& sin_out) {
        int half = hd / 2;
        cos_out.resize(size_t(MAX_POS) * half);
        sin_out.resize(size_t(MAX_POS) * half);
        std::vector<double> inv_freq(static_cast<size_t>(half));
        for (int i = 0; i < half; ++i) {
            inv_freq[size_t(i)] = 1.0 / std::pow(double(theta), double(2 * i) / double(hd));
        }
        for (int p = 0; p < MAX_POS; ++p) {
            for (int i = 0; i < half; ++i) {
                double a = double(p) * inv_freq[size_t(i)];
                cos_out[size_t(p) * half + i] = float(std::cos(a));
                sin_out[size_t(p) * half + i] = float(std::sin(a));
            }
        }
    }

    void init_tables() {
        build_stft_tables();
        build_rope_table(ENC_HD, ROPE_THETA, enc_rope_cos, enc_rope_sin);
        build_rope_table(DEC_HD, ROPE_THETA, dec_rope_cos, dec_rope_sin);
    }

    bool load_weight_mat(const SafetensorsArchive& st, const std::string& name, WeightMat& wm,
                         int expected_N, int expected_K, bool pin_npu = true, bool keep_bf16 = false) {
        std::vector<uint16_t> tmp;
        if (!st.read_bf16(name, tmp)) {
            fprintf(stderr, "[helios-npu] Cohere ASR missing tensor: %s\n", name.c_str());
            return false;
        }
        if (int(tmp.size()) != expected_N * expected_K) {
            fprintf(stderr, "[helios-npu] Cohere ASR tensor %s size mismatch: got %zu, expected %d*%d\n",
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
        const auto* c0  = get_shape("encoder.pre_encode.conv.0.weight");
        const auto* eo  = get_shape("encoder.pre_encode.out.weight");
        const auto* eq  = get_shape("encoder.layers.0.self_attn.q_norm.weight");
        const auto* ef  = get_shape("encoder.layers.0.feed_forward1.gate_proj.weight");
        const auto* cdw = get_shape("encoder.layers.0.conv.depthwise_conv.weight");
        const auto* emb = get_shape("transf_decoder._decoder.embedding.token_embedding.weight");
        const auto* dq  = get_shape("transf_decoder._decoder.layers.0.self_attention.q_proj.weight");
        const auto* dk  = get_shape("transf_decoder._decoder.layers.0.self_attention.k_proj.weight");
        const auto* dqn = get_shape("transf_decoder._decoder.layers.0.self_attention.q_norm.weight");
        const auto* dck = get_shape("transf_decoder._decoder.layers.0.cross_attention.k_proj.weight");
        const auto* df  = get_shape("transf_decoder._decoder.layers.0.ffn.gate_proj.weight");

        if (!c0 || c0->size() < 1 || !eo || eo->size() < 2 || !eq || eq->size() < 1 ||
            !ef || ef->size() < 2 || !cdw || cdw->size() < 3 || !emb || emb->size() < 2 ||
            !dq || dq->size() < 2 || !dk || dk->size() < 2 || !dqn || dqn->size() < 1 ||
            !dck || dck->size() < 2 || !df || df->size() < 2) {
            return false;
        }

        SUB_CH          = int((*c0)[0]);
        ENC_DIM         = int((*eo)[0]);
        ENC_HD          = int((*eq)[0]);
        ENC_HEADS       = std::max(1, ENC_DIM / ENC_HD);
        ENC_FFN         = int((*ef)[0]);
        CONV_K          = int((*cdw)[2]);

        vocab_size      = int((*emb)[0]);
        DEC_DIM         = int((*emb)[1]);
        DEC_HD          = int((*dqn)[0]);
        DEC_Q_HEADS     = std::max(1, int((*dq)[0]) / DEC_HD);
        DEC_KV_HEADS    = std::max(1, int((*dk)[0]) / DEC_HD);
        DEC_CROSS_HEADS = std::max(1, int((*dck)[0]) / DEC_HD);
        DEC_FFN         = int((*df)[0]);

        int nl_enc = 0;
        while (st.tensors.count("encoder.layers." + std::to_string(nl_enc) + ".feed_forward1.gate_proj.weight")) nl_enc++;
        int nl_dec = 0;
        while (st.tensors.count("transf_decoder._decoder.layers." + std::to_string(nl_dec) + ".self_norm.weight")) nl_dec++;
        if (nl_enc <= 0 || nl_dec <= 0) return false;
        ENC_LAYERS = nl_enc;
        DEC_LAYERS = nl_dec;
        model_label = (ENC_LAYERS >= 40 || ENC_DIM >= 1200) ? "cohere-transcribe-2" : "cohere-transcribe-2-nano";
        return true;
    }

    bool load_dir(const std::string& model_dir, Xdna1024Engine* engine) {
        xdna = engine;
        auto t0 = std::chrono::steady_clock::now();

        if (!tok.load_tokenizer_json(model_dir + "/tokenizer.json")) {
            fprintf(stderr, "[helios-npu] Cohere ASR failed to load tokenizer.json from %s\n", model_dir.c_str());
            return false;
        }
        SafetensorsArchive st;
        if (!st.load_path(model_dir)) {
            fprintf(stderr, "[helios-npu] Cohere ASR failed to load safetensors from %s\n", model_dir.c_str());
            return false;
        }
        if (!detect_dims_from_safetensors(st)) {
            fprintf(stderr, "[helios-npu] Cohere ASR could not detect dimensions from %s\n", model_dir.c_str());
            return false;
        }

        // Load exact checkpoint Hann window & Slaney mel filterbank if present
        std::vector<float> tmp_win, tmp_fb;
        if (st.read_f32("preprocessor.featurizer.window", tmp_win) && int(tmp_win.size()) == WIN_LEN) {
            hann_win = std::move(tmp_win);
        }
        if (st.read_f32("preprocessor.featurizer.fb", tmp_fb) && int(tmp_fb.size()) == N_MELS * N_FREQ) {
            mel_filters = std::move(tmp_fb);
        }
        init_tables();

        // 1. Subsampling Conv2D (encoder.pre_encode.*)
        if (!st.read_f32("encoder.pre_encode.conv.0.weight", conv0_w) ||
            !st.read_f32("encoder.pre_encode.conv.0.bias",   conv0_b) ||
            !st.read_f32("encoder.pre_encode.conv.2.weight", conv2_w) ||
            !st.read_f32("encoder.pre_encode.conv.2.bias",   conv2_b) ||
            !st.read_f32("encoder.pre_encode.conv.3.bias",   conv3_b) ||
            !st.read_f32("encoder.pre_encode.conv.5.weight", conv5_w) ||
            !st.read_f32("encoder.pre_encode.conv.5.bias",   conv5_b) ||
            !st.read_f32("encoder.pre_encode.conv.6.bias",   conv6_b) ||
            !st.read_f32("encoder.pre_encode.out.bias",      pre_out_b)) {
            return false;
        }
        if (!load_weight_mat(st, "encoder.pre_encode.conv.3.weight", conv3_w, SUB_CH, SUB_CH) ||
            !load_weight_mat(st, "encoder.pre_encode.conv.6.weight", conv6_w, SUB_CH, SUB_CH) ||
            !load_weight_mat(st, "encoder.pre_encode.out.weight",    pre_out_w, ENC_DIM, SUB_CH * 16)) {
            return false;
        }

        // 2. 24-layer FastConformer Encoder
        enc_layers.resize(size_t(ENC_LAYERS));
        for (int i = 0; i < ENC_LAYERS; ++i) {
            std::string p = "encoder.layers." + std::to_string(i) + ".";
            auto& L = enc_layers[size_t(i)];
            if (!st.read_f32(p + "norm_feed_forward1.weight", L.norm_ff1) ||
                !st.read_f32(p + "norm_self_att.weight",      L.norm_att) ||
                !st.read_f32(p + "norm_conv.weight",          L.norm_conv) ||
                !st.read_f32(p + "norm_feed_forward2.weight", L.norm_ff2) ||
                !st.read_f32(p + "feed_forward1.gate_proj.bias", L.ff1_gate_b) ||
                !st.read_f32(p + "feed_forward1.up_proj.bias",   L.ff1_up_b) ||
                !st.read_f32(p + "feed_forward1.down_proj.bias", L.ff1_down_b) ||
                !st.read_f32(p + "self_attn.linear_out.bias",    L.o_b) ||
                !st.read_f32(p + "self_attn.q_norm.weight",      L.q_norm) ||
                !st.read_f32(p + "self_attn.k_norm.weight",      L.k_norm) ||
                !st.read_f32(p + "conv.pointwise_conv1.bias",    L.conv_pw1_b) ||
                !st.read_f32(p + "conv.pointwise_conv2.bias",    L.conv_pw2_b) ||
                !st.read_f32(p + "feed_forward2.gate_proj.bias", L.ff2_gate_b) ||
                !st.read_f32(p + "feed_forward2.up_proj.bias",   L.ff2_up_b) ||
                !st.read_f32(p + "feed_forward2.down_proj.bias", L.ff2_down_b)) {
                return false;
            }
            if (!load_weight_mat(st, p + "feed_forward1.gate_proj.weight", L.ff1_gate_w, ENC_FFN, ENC_DIM) ||
                !load_weight_mat(st, p + "feed_forward1.up_proj.weight",   L.ff1_up_w,   ENC_FFN, ENC_DIM) ||
                !load_weight_mat(st, p + "feed_forward1.down_proj.weight", L.ff1_down_w, ENC_DIM, ENC_FFN) ||
                !load_weight_mat(st, p + "self_attn.linear_q.weight",      L.q_w,        ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "self_attn.linear_k.weight",      L.k_w,        ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "self_attn.linear_v.weight",      L.v_w,        ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "self_attn.linear_out.weight",    L.o_w,        ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "conv.pointwise_conv1.weight",    L.conv_pw1_w, 2 * ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "conv.pointwise_conv2.weight",    L.conv_pw2_w, ENC_DIM, ENC_DIM) ||
                !load_weight_mat(st, p + "feed_forward2.gate_proj.weight", L.ff2_gate_w, ENC_FFN, ENC_DIM) ||
                !load_weight_mat(st, p + "feed_forward2.up_proj.weight",   L.ff2_up_w,   ENC_FFN, ENC_DIM) ||
                !load_weight_mat(st, p + "feed_forward2.down_proj.weight", L.ff2_down_w, ENC_DIM, ENC_FFN)) {
                return false;
            }

            // Load depthwise conv + fold BatchNorm1d into depthwise weights/bias (exact!)
            std::vector<float> bn_w, bn_b, bn_mean, bn_var;
            if (!st.read_f32(p + "conv.depthwise_conv.weight",   L.conv_dw_w) ||
                !st.read_f32(p + "conv.depthwise_conv.bias",     L.conv_dw_b) ||
                !st.read_f32(p + "conv.batch_norm.weight",       bn_w) ||
                !st.read_f32(p + "conv.batch_norm.bias",         bn_b) ||
                !st.read_f32(p + "conv.batch_norm.running_mean", bn_mean) ||
                !st.read_f32(p + "conv.batch_norm.running_var",  bn_var)) {
                return false;
            }
            for (int c = 0; c < ENC_DIM; ++c) {
                float sc = bn_w[size_t(c)] / std::sqrt(bn_var[size_t(c)] + BN_EPS);
                float* wrow = L.conv_dw_w.data() + size_t(c) * CONV_K;
                for (int k = 0; k < CONV_K; ++k) wrow[k] *= sc;
                L.conv_dw_b[size_t(c)] = (L.conv_dw_b[size_t(c)] - bn_mean[size_t(c)]) * sc + bn_b[size_t(c)];
            }
        }

        if (!st.read_f32("encoder.final_norm.weight", enc_final_norm) ||
            !load_weight_mat(st, "transf_decoder._decoder.encoder_bridge.weight", enc_bridge_w, DEC_DIM, ENC_DIM)) {
            return false;
        }

        // 3. 4-layer Transformer Decoder
        if (!st.read_bf16("transf_decoder._decoder.embedding.token_embedding.weight", embed_bf16) ||
            !st.read_f32("transf_decoder._decoder.final_norm.weight", dec_final_norm)) {
            return false;
        }
        vocab_size = int(embed_bf16.size() / DEC_DIM);
        lm_head_q4.pack_from_bf16(embed_bf16, vocab_size, DEC_DIM);

        auto load_q4 = [&](const std::string& name, Q4DecodeMatrix& q4, int N, int K) -> bool {
            std::vector<uint16_t> tmp;
            if (!st.read_bf16(name, tmp) || int(tmp.size()) != N * K) {
                fprintf(stderr, "[helios-npu] Cohere ASR missing/invalid decoder tensor: %s\n", name.c_str());
                return false;
            }
            q4.pack_from_bf16(tmp, N, K);
            return true;
        };

        dec_layers.resize(size_t(DEC_LAYERS));
        const int self_q_dim  = DEC_Q_HEADS * DEC_HD;
        const int self_kv_dim = DEC_KV_HEADS * DEC_HD;
        const int cross_dim   = DEC_CROSS_HEADS * DEC_HD;

        for (int i = 0; i < DEC_LAYERS; ++i) {
            std::string p = "transf_decoder._decoder.layers." + std::to_string(i) + ".";
            auto& L = dec_layers[size_t(i)];
            if (!st.read_f32(p + "self_norm.weight",               L.self_norm) ||
                !st.read_f32(p + "cross_norm.weight",              L.cross_norm) ||
                !st.read_f32(p + "ffn_norm.weight",                L.ffn_norm) ||
                !st.read_f32(p + "self_attention.q_norm.weight",   L.self_q_norm) ||
                !st.read_f32(p + "self_attention.k_norm.weight",   L.self_k_norm) ||
                !st.read_f32(p + "cross_attention.q_norm.weight",  L.cross_q_norm) ||
                !st.read_f32(p + "cross_attention.k_norm.weight",  L.cross_k_norm)) {
                return false;
            }
            if (!load_q4(p + "self_attention.q_proj.weight",  L.self_q_q4,  self_q_dim,  DEC_DIM) ||
                !load_q4(p + "self_attention.k_proj.weight",  L.self_k_q4,  self_kv_dim, DEC_DIM) ||
                !load_q4(p + "self_attention.v_proj.weight",  L.self_v_q4,  self_kv_dim, DEC_DIM) ||
                !load_q4(p + "self_attention.o_proj.weight",  L.self_o_q4,  DEC_DIM,     self_q_dim) ||
                !load_q4(p + "cross_attention.q_proj.weight", L.cross_q_q4, cross_dim,   DEC_DIM) ||
                !load_q4(p + "cross_attention.o_proj.weight", L.cross_o_q4, DEC_DIM,     cross_dim) ||
                !load_weight_mat(st, p + "cross_attention.k_proj.weight", L.cross_k_w, cross_dim, DEC_DIM) ||
                !load_weight_mat(st, p + "cross_attention.v_proj.weight", L.cross_v_w, cross_dim, DEC_DIM) ||
                !load_q4(p + "ffn.gate_proj.weight",          L.gate_q4,    DEC_FFN,     DEC_DIM) ||
                !load_q4(p + "ffn.up_proj.weight",            L.up_q4,      DEC_FFN,     DEC_DIM) ||
                !load_q4(p + "ffn.down_proj.weight",          L.down_q4,    DEC_DIM,     DEC_FFN)) {
                return false;
            }
        }

        loaded = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-npu] Loaded %s (%dL FastConformer d=%d + %dL Decoder d=%d, vocab=%d) in %.1f ms\n",
                model_label.c_str(), ENC_LAYERS, ENC_DIM, DEC_LAYERS, DEC_DIM, vocab_size, ms);
        return true;
    }

    // ---- Linear Dispatch Helpers (XDNA2 ATB + Zen 5 AVX-512) ----
    void linear_multi(const float* A, int M, int K,
                      const std::vector<std::pair<WeightMat*, float*>>& outs) const {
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
            if (o.first && !o.first->bf16.empty()) {
                if (xdna) {
                    xdna->gemm_cpu(A, o.first->bf16.data(), o.second, M, K, o.first->N);
                } else {
                    // Pure CPU fallback when xdna == nullptr (e.g. unit tests)
                    const int N = o.first->N;
                    NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
                        std::vector<float> w_row(static_cast<size_t>(K));
                        for (int m = m0; m < m1; ++m) {
                            const float* ar = A + size_t(m) * K;
                            float* cr = o.second + size_t(m) * N;
                            for (int n = 0; n < N; ++n) {
                                bf16_to_fp32_vec(o.first->bf16.data() + size_t(n) * K, w_row.data(), K, false);
                                cr[n] = dot_f32_simd(ar, w_row.data(), K);
                            }
                        }
                    });
                }
            }
        }
    }

    void linear_one(const float* A, int M, WeightMat& W, float* C, const float* bias = nullptr) const {
        linear_multi(A, M, W.K, {{&W, C}});
        if (bias) {
            const int N = W.N;
            NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    float* row = C + size_t(m) * N;
                    for (int n = 0; n < N; ++n) row[n] += bias[n];
                }
            });
        }
    }

    static void rms_norm(const float* x, float* y, int M, int D, const float* w, float eps = RMS_EPS) {
        if (M >= 8) {
            NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    const float* xr = x + size_t(m) * D;
                    float* yr = y + size_t(m) * D;
                    float ss = dot_f32_simd(xr, xr, D);
                    float inv = 1.0f / std::sqrt(ss / float(D) + eps);
                    for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
                }
            });
        } else {
            for (int m = 0; m < M; ++m) {
                const float* xr = x + size_t(m) * D;
                float* yr = y + size_t(m) * D;
                float ss = dot_f32_simd(xr, xr, D);
                float inv = 1.0f / std::sqrt(ss / float(D) + eps);
                for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
            }
        }
    }

    static void apply_per_head_norm(float* vec, int n_heads, int hd, const float* norm_w, float eps = RMS_EPS) {
        for (int h = 0; h < n_heads; ++h) {
            float* v = vec + size_t(h) * hd;
            float ss = dot_f32_simd(v, v, hd);
            float inv = 1.0f / std::sqrt(ss / float(hd) + eps);
            for (int i = 0; i < hd; ++i) v[i] = v[i] * inv * norm_w[i];
        }
    }

    static void apply_qk_norm_rope(float* vec, int n_heads, int hd, const float* norm_w,
                                   const float* rope_cos, const float* rope_sin, int pos) {
        const int half = hd / 2;
        const int p = std::min(std::max(0, pos), MAX_POS - 1);
        const float* c = rope_cos + size_t(p) * half;
        const float* s = rope_sin + size_t(p) * half;
        for (int h = 0; h < n_heads; ++h) {
            float* v = vec + size_t(h) * hd;
            float ss = dot_f32_simd(v, v, hd);
            float inv = 1.0f / std::sqrt(ss / float(hd) + RMS_EPS);
            for (int i = 0; i < hd; ++i) v[i] = v[i] * inv * norm_w[i];
            for (int i = 0; i < half; ++i) {
                float x0 = v[i], x1 = v[i + half];
                v[i]        = x0 * c[i] - x1 * s[i];
                v[i + half] = x1 * c[i] + x0 * s[i];
            }
        }
    }

    // ---- CohereAsrFeatureExtractor 128-Mel Spectrogram [T_mel, 128] ----
    int compute_mel_spectrogram(const float* wav, int n_samples, std::vector<float>& mel_out) const {
        if (n_samples < HOP_LEN) return 0;
        const int T_mel = n_samples / HOP_LEN; // floor((L + 512 - 512) / 160)
        if (T_mel <= 0) return 0;

        // 1. Copy + deterministic dither (1e-5) + pre-emphasis (0.97)
        std::vector<float> sig(static_cast<size_t>(n_samples));
        if (DITHER > 0.0f) {
            std::mt19937 rng(static_cast<uint32_t>(n_samples));
            std::normal_distribution<float> nd(0.0f, DITHER);
            for (int i = 0; i < n_samples; ++i) sig[size_t(i)] = wav[i] + nd(rng);
        } else {
            std::memcpy(sig.data(), wav, size_t(n_samples) * sizeof(float));
        }

        // Pre-emphasis: x[0] = s[0], x[i] = s[i] - 0.97 * s[i - 1]
        // Zero-padded by N_FFT/2 = 256 on both sides (center=True, pad_mode="constant")
        const int pad = N_FFT / 2; // 256
        std::vector<float> padded(size_t(n_samples + 2 * pad), 0.0f);
        padded[size_t(pad)] = sig[0];
        for (int i = 1; i < n_samples; ++i) {
            padded[size_t(pad + i)] = sig[size_t(i)] - PREEMPHASIS * sig[size_t(i - 1)];
        }

        // 2. STFT magnitude^2 -> Slaney 128-mel -> natural log(x + 2^-24), layout [T_mel, 128]
        mel_out.assign(size_t(T_mel) * N_MELS, 0.0f);
        NpuThreadPool::global().parallel_for(T_mel, [&](int t0, int t1) {
            std::vector<float> mag2(N_FREQ);
            for (int t = t0; t < t1; ++t) {
                // Non-zero window taps occupy [WIN_PAD_L .. WIN_PAD_L + WIN_LEN - 1] inside the 512-pt frame
                const float* seg = padded.data() + size_t(t) * HOP_LEN + WIN_PAD_L;
                for (int k = 0; k < N_FREQ; ++k) {
                    float re = dot_f32_simd(seg, dft_cos.data() + size_t(k) * WIN_LEN, WIN_LEN);
                    float im = dot_f32_simd(seg, dft_sin.data() + size_t(k) * WIN_LEN, WIN_LEN);
                    mag2[size_t(k)] = re * re + im * im;
                }
                float* dst = mel_out.data() + size_t(t) * N_MELS;
                for (int m = 0; m < N_MELS; ++m) {
                    float e = dot_f32_simd(mel_filters.data() + size_t(m) * N_FREQ, mag2.data(), N_FREQ);
                    dst[m] = std::log(std::max(0.0f, e) + LOG_ZERO_GUARD);
                }
            }
        });

        // 3. Per-feature normalization (unbiased variance across T_mel frames, eps = 1e-5)
        double denom_var = (T_mel > 1) ? double(T_mel - 1) : 1.0;
        for (int m = 0; m < N_MELS; ++m) {
            double sum = 0.0;
            for (int t = 0; t < T_mel; ++t) sum += mel_out[size_t(t) * N_MELS + m];
            double mean = sum / double(T_mel);
            double var = 0.0;
            for (int t = 0; t < T_mel; ++t) {
                double d = double(mel_out[size_t(t) * N_MELS + m]) - mean;
                var += d * d;
            }
            float inv_std = float(1.0 / (std::sqrt(var / denom_var) + double(MEL_NORM_EPS)));
            float mean_f  = float(mean);
            for (int t = 0; t < T_mel; ++t) {
                mel_out[size_t(t) * N_MELS + m] = (mel_out[size_t(t) * N_MELS + m] - mean_f) * inv_std;
            }
        }
        return T_mel;
    }

    // ---- Depthwise-Separable 8x Conv2D Subsampler + 24L FastConformer + Bridge -> [T_enc, DEC_DIM] ----
    int run_audio_encoder(const std::vector<float>& mel, int T_mel, std::vector<float>& enc_proj_out) {
        const int T1 = (T_mel - 1) / 2 + 1;
        const int F1 = N_MELS / 2; // 64
        const int T2 = (T1 - 1) / 2 + 1;
        const int F2 = F1 / 2;     // 32
        const int T3 = (T2 - 1) / 2 + 1;
        const int F3 = F2 / 2;     // 16

        // 1. conv.0: Conv2d(1 -> SUB_CH, k=3, s=2, p=1) + SiLU -> [T1, F1, SUB_CH]
        std::vector<float> c0(size_t(T1) * F1 * SUB_CH, 0.0f);
        NpuThreadPool::global().parallel_for(T1, [&](int t0, int t1) {
            for (int ot = t0; ot < t1; ++ot) {
                for (int of = 0; of < F1; ++of) {
                    float patch[9];
                    int pi = 0;
                    for (int kt = 0; kt < 3; ++kt) {
                        int it = ot * 2 + kt - 1;
                        for (int kf = 0; kf < 3; ++kf) {
                            int ifm = of * 2 + kf - 1;
                            if (it >= 0 && it < T_mel && ifm >= 0 && ifm < N_MELS) {
                                patch[pi++] = mel[size_t(it) * N_MELS + ifm];
                            } else {
                                patch[pi++] = 0.0f;
                            }
                        }
                    }
                    float* dst = c0.data() + (size_t(ot) * F1 + of) * SUB_CH;
                    for (int oc = 0; oc < SUB_CH; ++oc) {
                        const float* w = conv0_w.data() + size_t(oc) * 9;
                        float s = conv0_b[size_t(oc)];
                        for (int k = 0; k < 9; ++k) s += patch[k] * w[k];
                        dst[oc] = silu_f32(s);
                    }
                }
            }
        });

        // Helper for depthwise Conv2d(SUB_CH, k=3, s=2, p=1, groups=SUB_CH) + pointwise Conv2d(SUB_CH->SUB_CH, 1x1) + SiLU
        auto run_dw_pw = [&](const std::vector<float>& in_tfc, int Tin, int Fin, int Tout, int Fout,
                             const std::vector<float>& dw_w, const std::vector<float>& dw_b,
                             WeightMat& pw_w, const std::vector<float>& pw_b,
                             std::vector<float>& out_tfc) {
            std::vector<float> dw_out(size_t(Tout) * Fout * SUB_CH, 0.0f);
            NpuThreadPool::global().parallel_for(Tout, [&](int t0, int t1) {
                for (int ot = t0; ot < t1; ++ot) {
                    for (int of = 0; of < Fout; ++of) {
                        float* dst = dw_out.data() + (size_t(ot) * Fout + of) * SUB_CH;
                        std::memcpy(dst, dw_b.data(), size_t(SUB_CH) * sizeof(float));
                        for (int kt = 0; kt < 3; ++kt) {
                            int it = ot * 2 + kt - 1;
                            if (it < 0 || it >= Tin) continue;
                            for (int kf = 0; kf < 3; ++kf) {
                                int ifm = of * 2 + kf - 1;
                                if (ifm < 0 || ifm >= Fin) continue;
                                int kpos = kt * 3 + kf;
                                const float* src = in_tfc.data() + (size_t(it) * Fin + ifm) * SUB_CH;
                                for (int c = 0; c < SUB_CH; ++c) {
                                    dst[c] += src[c] * dw_w[size_t(c) * 9 + kpos];
                                }
                            }
                        }
                    }
                }
            });
            const int M = Tout * Fout;
            out_tfc.resize(size_t(M) * SUB_CH);
            linear_one(dw_out.data(), M, pw_w, out_tfc.data(), pw_b.data());
            NpuThreadPool::global().parallel_for(M, [&](int m0, int m1) {
                for (int m = m0; m < m1; ++m) {
                    float* row = out_tfc.data() + size_t(m) * SUB_CH;
                    for (int c = 0; c < SUB_CH; ++c) row[c] = silu_f32(row[c]);
                }
            });
        };

        std::vector<float> c1, c2;
        run_dw_pw(c0, T1, F1, T2, F2, conv2_w, conv2_b, conv3_w, conv3_b, c1);
        c0.clear(); c0.shrink_to_fit();
        run_dw_pw(c1, T2, F2, T3, F3, conv5_w, conv5_b, conv6_w, conv6_b, c2);
        c1.clear(); c1.shrink_to_fit();

        // Flatten [T3, F3=16, C=256] -> [T3, C*F3=4096] in [c outer, f inner] order
        const int T_enc = T3;
        const int flat_dim = SUB_CH * F3;
        std::vector<float> flat_in(size_t(T_enc) * flat_dim);
        for (int t = 0; t < T_enc; ++t) {
            float* dst = flat_in.data() + size_t(t) * flat_dim;
            for (int f = 0; f < F3; ++f) {
                const float* src = c2.data() + (size_t(t) * F3 + f) * SUB_CH;
                for (int c = 0; c < SUB_CH; ++c) {
                    dst[size_t(c) * F3 + f] = src[c];
                }
            }
        }
        c2.clear(); c2.shrink_to_fit();

        // pre_encode.out: [T_enc, 4096] -> [T_enc, ENC_DIM]
        std::vector<float> h(size_t(T_enc) * ENC_DIM);
        linear_one(flat_in.data(), T_enc, pre_out_w, h.data(), pre_out_b.data());
        flat_in.clear(); flat_in.shrink_to_fit();

        // 2. 24-Layer FastConformer Encoder on Shared XDNA2 NPU!
        std::vector<float> norm(size_t(T_enc) * ENC_DIM);
        std::vector<float> gate(size_t(T_enc) * ENC_FFN);
        std::vector<float> up(size_t(T_enc) * ENC_FFN);
        std::vector<float> tmp_out(size_t(T_enc) * ENC_DIM);
        std::vector<float> Q(size_t(T_enc) * ENC_DIM);
        std::vector<float> K(size_t(T_enc) * ENC_DIM);
        std::vector<float> V(size_t(T_enc) * ENC_DIM);
        std::vector<float> attn_out(size_t(T_enc) * ENC_DIM);
        std::vector<float> pw1_out(size_t(T_enc) * (2 * ENC_DIM));
        std::vector<float> glu_out(size_t(T_enc) * ENC_DIM);
        std::vector<float> dw_out(size_t(T_enc) * ENC_DIM);

        const float attn_scale = 1.0f / std::sqrt(float(ENC_HD));
        const int dw_pad = CONV_K / 2; // 4

        auto run_macaron_ffn = [&](const std::vector<float>& n_w,
                                   WeightMat& gw, const std::vector<float>& gb,
                                   WeightMat& uw, const std::vector<float>& ub,
                                   WeightMat& dw, const std::vector<float>& db) {
            rms_norm(h.data(), norm.data(), T_enc, ENC_DIM, n_w.data(), RMS_EPS);
            linear_multi(norm.data(), T_enc, ENC_DIM, {{&gw, gate.data()}, {&uw, up.data()}});
            NpuThreadPool::global().parallel_for(T_enc, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* gr = gate.data() + size_t(t) * ENC_FFN;
                    const float* ur = up.data() + size_t(t) * ENC_FFN;
                    for (int j = 0; j < ENC_FFN; ++j) {
                        gr[j] = silu_f32(gr[j] + gb[size_t(j)]) * (ur[j] + ub[size_t(j)]);
                    }
                }
            });
            linear_one(gate.data(), T_enc, dw, tmp_out.data(), db.data());
            for (size_t i = 0; i < h.size(); ++i) h[i] += 0.5f * tmp_out[i];
        };

        for (int li = 0; li < ENC_LAYERS; ++li) {
            auto& L = enc_layers[size_t(li)];

            // (a) Macaron FFN1 * 0.5
            run_macaron_ffn(L.norm_ff1, L.ff1_gate_w, L.ff1_gate_b, L.ff1_up_w, L.ff1_up_b, L.ff1_down_w, L.ff1_down_b);

            // (b) Bidirectional Self-Attention with per-head QK RMSNorm + RoPE
            rms_norm(h.data(), norm.data(), T_enc, ENC_DIM, L.norm_att.data(), RMS_EPS);
            linear_multi(norm.data(), T_enc, ENC_DIM, {{&L.q_w, Q.data()}, {&L.k_w, K.data()}, {&L.v_w, V.data()}});
            NpuThreadPool::global().parallel_for(T_enc, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    apply_qk_norm_rope(Q.data() + size_t(t) * ENC_DIM, ENC_HEADS, ENC_HD,
                                       L.q_norm.data(), enc_rope_cos.data(), enc_rope_sin.data(), t);
                    apply_qk_norm_rope(K.data() + size_t(t) * ENC_DIM, ENC_HEADS, ENC_HD,
                                       L.k_norm.data(), enc_rope_cos.data(), enc_rope_sin.data(), t);
                }
            });

            NpuThreadPool::global().parallel_for(ENC_HEADS, [&](int h0, int h1) {
                std::vector<float> scores(static_cast<size_t>(T_enc));
                for (int hd = h0; hd < h1; ++hd) {
                    int hoff = hd * ENC_HD;
                    for (int q = 0; q < T_enc; ++q) {
                        const float* qv = Q.data() + size_t(q) * ENC_DIM + hoff;
                        float mx = -1e30f;
                        for (int k = 0; k < T_enc; ++k) {
                            float sc = dot_f32_simd(qv, K.data() + size_t(k) * ENC_DIM + hoff, ENC_HD) * attn_scale;
                            scores[size_t(k)] = sc;
                            if (sc > mx) mx = sc;
                        }
                        float sum = 0.0f;
                        for (int k = 0; k < T_enc; ++k) {
                            scores[size_t(k)] = std::exp(scores[size_t(k)] - mx);
                            sum += scores[size_t(k)];
                        }
                        float inv = 1.0f / sum;
                        float* dst = attn_out.data() + size_t(q) * ENC_DIM + hoff;
                        std::memset(dst, 0, size_t(ENC_HD) * sizeof(float));
                        for (int k = 0; k < T_enc; ++k) {
                            axpy_f32_simd(dst, V.data() + size_t(k) * ENC_DIM + hoff, scores[size_t(k)] * inv, ENC_HD);
                        }
                    }
                }
            });
            linear_one(attn_out.data(), T_enc, L.o_w, tmp_out.data(), L.o_b.data());
            for (size_t i = 0; i < h.size(); ++i) h[i] += tmp_out[i];

            // (c) Convolution Module: RMSNorm -> PW1 -> GLU -> DW1D(k=9, BN folded) -> SiLU -> PW2
            rms_norm(h.data(), norm.data(), T_enc, ENC_DIM, L.norm_conv.data(), RMS_EPS);
            linear_one(norm.data(), T_enc, L.conv_pw1_w, pw1_out.data(), L.conv_pw1_b.data());
            NpuThreadPool::global().parallel_for(T_enc, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    const float* src = pw1_out.data() + size_t(t) * (2 * ENC_DIM);
                    float* dst = glu_out.data() + size_t(t) * ENC_DIM;
                    for (int c = 0; c < ENC_DIM; ++c) {
                        dst[c] = src[c] * sigmoid_f32(src[c + ENC_DIM]);
                    }
                }
            });
            NpuThreadPool::global().parallel_for(T_enc, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* dst = dw_out.data() + size_t(t) * ENC_DIM;
                    std::memcpy(dst, L.conv_dw_b.data(), size_t(ENC_DIM) * sizeof(float));
                    for (int k = 0; k < CONV_K; ++k) {
                        int it = t + k - dw_pad;
                        if (it < 0 || it >= T_enc) continue;
                        const float* src = glu_out.data() + size_t(it) * ENC_DIM;
                        for (int c = 0; c < ENC_DIM; ++c) {
                            dst[c] += src[c] * L.conv_dw_w[size_t(c) * CONV_K + k];
                        }
                    }
                    for (int c = 0; c < ENC_DIM; ++c) dst[c] = silu_f32(dst[c]);
                }
            });
            linear_one(dw_out.data(), T_enc, L.conv_pw2_w, tmp_out.data(), L.conv_pw2_b.data());
            for (size_t i = 0; i < h.size(); ++i) h[i] += tmp_out[i];

            // (d) Macaron FFN2 * 0.5
            run_macaron_ffn(L.norm_ff2, L.ff2_gate_w, L.ff2_gate_b, L.ff2_up_w, L.ff2_up_b, L.ff2_down_w, L.ff2_down_b);
        }

        // 3. Final RMSNorm + Encoder Bridge ([T_enc, 768] -> [T_enc, 1024])
        rms_norm(h.data(), norm.data(), T_enc, ENC_DIM, enc_final_norm.data(), RMS_EPS);
        enc_proj_out.resize(size_t(T_enc) * DEC_DIM);
        linear_one(norm.data(), T_enc, enc_bridge_w, enc_proj_out.data(), nullptr);
        return T_enc;
    }

    // Map ISO 639-1 codes or English language names to one of the 14 supported Cohere codes ("" => auto/<|unklang|>)
    static std::string canonicalize_language(const std::string& lang_in) {
        std::string s = lang_in;
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        if (s.empty()) return {};
        for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        static const std::unordered_map<std::string, std::string> lang_map = {
            {"ar", "ar"}, {"arabic", "ar"},
            {"de", "de"}, {"german", "de"},
            {"el", "el"}, {"greek", "el"},
            {"en", "en"}, {"english", "en"},
            {"es", "es"}, {"spanish", "es"},
            {"fr", "fr"}, {"french", "fr"},
            {"it", "it"}, {"italian", "it"},
            {"ja", "ja"}, {"japanese", "ja"},
            {"ko", "ko"}, {"korean", "ko"},
            {"nl", "nl"}, {"dutch", "nl"},
            {"pl", "pl"}, {"polish", "pl"},
            {"pt", "pt"}, {"portuguese", "pt"},
            {"vi", "vi"}, {"vietnamese", "vi"},
            {"zh", "zh"}, {"chinese", "zh"}, {"mandarin", "zh"}, {"cmn", "zh"},
        };
        auto it = lang_map.find(s);
        return (it != lang_map.end()) ? it->second : std::string{};
    }

    static std::string canonicalize_transcript_mode(const std::string& mode_in) {
        std::string s = mode_in;
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
        return (s == "clean") ? "clean" : "verbatim";
    }

    std::vector<int32_t> build_decoder_prompt(const std::string& lang_code, const std::string& mode) const {
        int32_t mode_id = (mode == "clean") ? tok.id_clean : tok.id_verbatim;
        int32_t lang_id = tok.id_unklang;
        if (!lang_code.empty()) {
            lang_id = tok.find_id("<|" + lang_code + "|>", tok.id_unklang);
        }
        return {tok.id_start, tok.id_start_ctx, tok.id_sot, tok.id_pnc, mode_id, lang_id};
    }

    // ---- Transcribe a single <= 35s audio chunk ----
    Qwen3AsrNpuModel::TranscribeResult transcribe_chunk(const float* wav, int n_samples,
                                                        const std::string& lang_code,
                                                        const std::string& transcript_mode,
                                                        int max_new_tokens = 512) {
        Qwen3AsrNpuModel::TranscribeResult res;
        auto t0 = std::chrono::steady_clock::now();

        // 1. Mel spectrogram + FastConformer Encoder + Bridge (XDNA2)
        std::vector<float> mel;
        int T_mel = compute_mel_spectrogram(wav, n_samples, mel);
        if (T_mel <= 0) return res;
        std::vector<float> enc_proj;
        int T_enc = run_audio_encoder(mel, T_mel, enc_proj);
        res.audio_tokens = T_enc;
        auto t1 = std::chrono::steady_clock::now();
        res.enc_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();

        // 2. Precompute cross-attention K (with per-head k_norm, NO RoPE) and V across all 4 decoder layers on XDNA2
        const int self_q_dim  = DEC_Q_HEADS * DEC_HD;
        const int self_kv_dim = DEC_KV_HEADS * DEC_HD;
        const int kv_grp      = std::max(1, DEC_Q_HEADS / DEC_KV_HEADS);
        const int cross_dim   = DEC_CROSS_HEADS * DEC_HD;
        const float attn_scale = 1.0f / std::sqrt(float(DEC_HD));

        std::vector<std::vector<float>> K_cross(size_t(DEC_LAYERS), std::vector<float>(size_t(T_enc) * cross_dim));
        std::vector<std::vector<float>> V_cross(size_t(DEC_LAYERS), std::vector<float>(size_t(T_enc) * cross_dim));
        for (int li = 0; li < DEC_LAYERS; ++li) {
            auto& L = dec_layers[size_t(li)];
            linear_multi(enc_proj.data(), T_enc, DEC_DIM,
                         {{&L.cross_k_w, K_cross[size_t(li)].data()}, {&L.cross_v_w, V_cross[size_t(li)].data()}});
            NpuThreadPool::global().parallel_for(T_enc, [&](int t0_i, int t1_i) {
                for (int t = t0_i; t < t1_i; ++t) {
                    apply_per_head_norm(K_cross[size_t(li)].data() + size_t(t) * cross_dim,
                                        DEC_CROSS_HEADS, DEC_HD, L.cross_k_norm.data(), RMS_EPS);
                }
            });
        }

        // 3. Build 6-token decoder prompt + allocate self-attention KV cache
        std::vector<int32_t> prompt_ids = build_decoder_prompt(lang_code, transcript_mode);
        const int max_ctx = int(prompt_ids.size()) + max_new_tokens + 4;
        std::vector<std::vector<float>> K_self(size_t(DEC_LAYERS), std::vector<float>(size_t(max_ctx) * self_kv_dim));
        std::vector<std::vector<float>> V_self(size_t(DEC_LAYERS), std::vector<float>(size_t(max_ctx) * self_kv_dim));

        std::vector<float> cur_h(static_cast<size_t>(DEC_DIM));
        std::vector<float> d_norm(static_cast<size_t>(DEC_DIM));
        std::vector<float> d_q(static_cast<size_t>(self_q_dim));
        std::vector<float> d_att(static_cast<size_t>(self_q_dim));
        std::vector<float> d_cq(static_cast<size_t>(cross_dim));
        std::vector<float> d_catt(static_cast<size_t>(cross_dim));
        std::vector<float> d_o(static_cast<size_t>(DEC_DIM));
        std::vector<float> d_gate(static_cast<size_t>(DEC_FFN));
        std::vector<float> d_up(static_cast<size_t>(DEC_FFN));
        std::vector<float> logits(static_cast<size_t>(vocab_size));

        auto decode_one_step = [&](int32_t tok_id, int pos) {
            int clamped = std::max(0, std::min(int(tok_id), vocab_size - 1));
            bf16_to_fp32_vec(embed_bf16.data() + size_t(clamped) * DEC_DIM, cur_h.data(), DEC_DIM, false);

            for (int li = 0; li < DEC_LAYERS; ++li) {
                auto& L = dec_layers[size_t(li)];
                float* kc = K_self[size_t(li)].data();
                float* vc = V_self[size_t(li)].data();
                float* k_cur = kc + size_t(pos) * self_kv_dim;
                float* v_cur = vc + size_t(pos) * self_kv_dim;

                // (a) Causal GQA Self-Attention (8Q/4KV, QK-norm + RoPE)
                rms_norm(cur_h.data(), d_norm.data(), 1, DEC_DIM, L.self_norm.data(), RMS_EPS);
                L.self_q_q4.gemv(d_norm.data(), d_q.data());
                L.self_k_q4.gemv(d_norm.data(), k_cur);
                L.self_v_q4.gemv(d_norm.data(), v_cur);

                apply_qk_norm_rope(d_q.data(), DEC_Q_HEADS, DEC_HD, L.self_q_norm.data(),
                                   dec_rope_cos.data(), dec_rope_sin.data(), pos);
                apply_qk_norm_rope(k_cur, DEC_KV_HEADS, DEC_HD, L.self_k_norm.data(),
                                   dec_rope_cos.data(), dec_rope_sin.data(), pos);

                int seq_len = pos + 1;
                for (int h = 0; h < DEC_Q_HEADS; ++h) {
                    int kh = h / kv_grp;
                    const float* qv = d_q.data() + size_t(h) * DEC_HD;
                    float mx = -1e30f;
                    std::vector<float> sc(static_cast<size_t>(seq_len));
                    for (int k = 0; k < seq_len; ++k) {
                        float s = dot_f32_simd(qv, kc + size_t(k) * self_kv_dim + size_t(kh) * DEC_HD, DEC_HD) * attn_scale;
                        sc[size_t(k)] = s;
                        if (s > mx) mx = s;
                    }
                    float sum = 0.0f;
                    for (int k = 0; k < seq_len; ++k) { sc[size_t(k)] = std::exp(sc[size_t(k)] - mx); sum += sc[size_t(k)]; }
                    float inv = 1.0f / sum;
                    float* dst = d_att.data() + size_t(h) * DEC_HD;
                    std::memset(dst, 0, size_t(DEC_HD) * sizeof(float));
                    for (int k = 0; k < seq_len; ++k) {
                        axpy_f32_simd(dst, vc + size_t(k) * self_kv_dim + size_t(kh) * DEC_HD, sc[size_t(k)] * inv, DEC_HD);
                    }
                }
                L.self_o_q4.gemv(d_att.data(), d_o.data());
                for (int i = 0; i < DEC_DIM; ++i) cur_h[size_t(i)] += d_o[size_t(i)];

                // (b) Cross-Attention over precomputed K_cross/V_cross (8H, QK-norm, NO RoPE)
                rms_norm(cur_h.data(), d_norm.data(), 1, DEC_DIM, L.cross_norm.data(), RMS_EPS);
                L.cross_q_q4.gemv(d_norm.data(), d_cq.data());
                apply_per_head_norm(d_cq.data(), DEC_CROSS_HEADS, DEC_HD, L.cross_q_norm.data(), RMS_EPS);

                const float* ckc = K_cross[size_t(li)].data();
                const float* cvc = V_cross[size_t(li)].data();
                NpuThreadPool::global().parallel_for(DEC_CROSS_HEADS, [&](int h0, int h1) {
                    std::vector<float> sc(static_cast<size_t>(T_enc));
                    for (int h = h0; h < h1; ++h) {
                        const float* qv = d_cq.data() + size_t(h) * DEC_HD;
                        float mx = -1e30f;
                        for (int k = 0; k < T_enc; ++k) {
                            float s = dot_f32_simd(qv, ckc + size_t(k) * cross_dim + size_t(h) * DEC_HD, DEC_HD) * attn_scale;
                            sc[size_t(k)] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (int k = 0; k < T_enc; ++k) { sc[size_t(k)] = std::exp(sc[size_t(k)] - mx); sum += sc[size_t(k)]; }
                        float inv = 1.0f / sum;
                        float* dst = d_catt.data() + size_t(h) * DEC_HD;
                        std::memset(dst, 0, size_t(DEC_HD) * sizeof(float));
                        for (int k = 0; k < T_enc; ++k) {
                            axpy_f32_simd(dst, cvc + size_t(k) * cross_dim + size_t(h) * DEC_HD, sc[size_t(k)] * inv, DEC_HD);
                        }
                    }
                });
                L.cross_o_q4.gemv(d_catt.data(), d_o.data());
                for (int i = 0; i < DEC_DIM; ++i) cur_h[size_t(i)] += d_o[size_t(i)];

                // (c) SwiGLU FFN
                rms_norm(cur_h.data(), d_norm.data(), 1, DEC_DIM, L.ffn_norm.data(), RMS_EPS);
                L.gate_q4.gemv(d_norm.data(), d_gate.data());
                L.up_q4.gemv(d_norm.data(), d_up.data());
                for (int j = 0; j < DEC_FFN; ++j) d_gate[size_t(j)] = silu_f32(d_gate[size_t(j)]) * d_up[size_t(j)];
                L.down_q4.gemv(d_gate.data(), d_o.data());
                for (int i = 0; i < DEC_DIM; ++i) cur_h[size_t(i)] += d_o[size_t(i)];
            }
        };

        auto sample_greedy = [&]() -> int32_t {
            rms_norm(cur_h.data(), d_norm.data(), 1, DEC_DIM, dec_final_norm.data(), RMS_EPS);
            lm_head_q4.gemv(d_norm.data(), logits.data());
            int32_t best = 0;
            float best_v = logits[0];
            for (int i = 1; i < vocab_size; ++i) {
                if (logits[size_t(i)] > best_v) { best_v = logits[size_t(i)]; best = i; }
            }
            return best;
        };

        // Run 6-token decoder prompt
        int pos = 0;
        for (int32_t pid : prompt_ids) {
            decode_one_step(pid, pos++);
        }
        auto t2 = std::chrono::steady_clock::now();
        res.prefill_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();

        // Autoregressive greedy decode
        std::vector<int32_t> gen_ids;
        gen_ids.reserve(size_t(max_new_tokens));
        int32_t next_tok = sample_greedy();

        for (int step = 0; step < max_new_tokens; ++step) {
            if (next_tok == tok.id_eos || next_tok == tok.id_nospeech || next_tok == tok.id_pad) break;
            gen_ids.push_back(next_tok);

            // Repetition guard against runaway loops
            if (gen_ids.size() >= 16) {
                bool rep = true;
                for (int r = 1; r <= 8; ++r) {
                    if (gen_ids[gen_ids.size() - size_t(r)] != gen_ids[gen_ids.size() - 8 - size_t(r)]) {
                        rep = false;
                        break;
                    }
                }
                if (rep) break;
            }

            if (step + 1 >= max_new_tokens || pos >= max_ctx) break;
            decode_one_step(next_tok, pos++);
            next_tok = sample_greedy();
        }

        auto t3 = std::chrono::steady_clock::now();
        res.decode_ms = std::chrono::duration<double, std::milli>(t3 - t2).count();
        res.decoded_tokens = int(gen_ids.size());
        res.language = lang_code;
        res.text = tok.decode_ids(gen_ids, true);
        return res;
    }

    // ---- Transcribe arbitrary-length 16 kHz mono float32 PCM (35s max clip / 5s quiet split search) ----
    bool transcribe_pcm16k(const float* pcm, int total_samples,
                           const std::string& language_hint,
                           const std::string& prompt_or_mode,
                           Qwen3AsrNpuModel::TranscribeResult& out) {
        std::string lang_code = canonicalize_language(language_hint);
        std::string mode = canonicalize_transcript_mode(prompt_or_mode);
        out = Qwen3AsrNpuModel::TranscribeResult{};
        out.duration_sec = double(total_samples) / double(SR);
        out.language = lang_code;
        if (total_samples <= 0) return true;

        const int max_clip_samples = 35 * SR;
        const int search_win_samples = 5 * SR;
        const int fast_thresh = max_clip_samples - search_win_samples; // 30s
        const bool no_space_lang = (lang_code == "ja" || lang_code == "zh");

        if (total_samples <= fast_thresh) {
            out = transcribe_chunk(pcm, total_samples, lang_code, mode, 512);
            out.duration_sec = double(total_samples) / double(SR);
            return true;
        }

        int offset = 0;
        while (offset < total_samples) {
            int end = std::min(total_samples, offset + max_clip_samples);
            if (end < total_samples) {
                int search_lo = std::max(offset, end - search_win_samples);
                int win = SR / 10; // 1600 samples = 100ms
                float best_e = 1e30f;
                int best_pos = end;
                for (int p = search_lo; p + win <= end; p += win) {
                    float e = dot_f32_simd(pcm + p, pcm + p, win);
                    if (e < best_e) { best_e = e; best_pos = p; }
                }
                end = std::max(offset + 1, best_pos);
            }
            auto cr = transcribe_chunk(pcm + offset, end - offset, lang_code, mode, 512);
            if (!cr.text.empty()) {
                if (!out.text.empty() && !no_space_lang) out.text += " ";
                out.text += cr.text;
            }
            out.enc_ms += cr.enc_ms;
            out.prefill_ms += cr.prefill_ms;
            out.decode_ms += cr.decode_ms;
            out.audio_tokens += cr.audio_tokens;
            out.decoded_tokens += cr.decoded_tokens;
            offset = end;
        }
        return true;
    }

    bool transcribe_audio(const uint8_t* audio_bytes, size_t audio_len,
                          const std::string& language_hint,
                          const std::string& prompt_or_mode,
                          Qwen3AsrNpuModel::TranscribeResult& out, std::string& err) {
        std::vector<float> pcm;
        double dur = 0.0;
        if (!Qwen3AsrNpuModel::decode_audio_to_pcm16k(audio_bytes, audio_len, pcm, dur, err)) return false;
        return transcribe_pcm16k(pcm.data(), int(pcm.size()), language_hint, prompt_or_mode, out);
    }
};

} // namespace halo::npu
