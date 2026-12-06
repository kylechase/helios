#pragma once
// Embedded Local Qwen3-TTS (12Hz 0.6B / 1.7B CustomVoice / VoiceDesign / Base)
// Runs on shared XDNA2 NPU + Zen 5 AVX-512 CPU concurrently with GPU LLM serving.
// Pipeline architecture & 12Hz SpeechTokenizer decoder adapted from Gufo (MIT License, github.com/gufo-org/gufo).

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <random>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "../tokenizer.hpp"
#include "npu_pool.hpp"
#include "safetensors.hpp"
#include "xdna_engine.hpp"

namespace halo::npu {

struct Qwen3TtsConfig {
    std::string tts_model_type = "custom_voice"; // custom_voice, voice_design, base
    uint32_t im_start_token_id = 151644;
    uint32_t im_end_token_id   = 151645;
    uint32_t tts_pad_token_id  = 151671;
    uint32_t tts_bos_token_id  = 151672;
    uint32_t tts_eos_token_id  = 151673;

    // Talker (main autoregressive codec LM)
    int talker_vocab      = 3072;
    int text_vocab        = 151936;
    int talker_hidden     = 1024; // 1024 (0.6B) or 2048 (1.7B)
    int text_hidden       = 2048;
    int talker_ffn        = 3072; // 3072 (0.6B) or 6144 (1.7B)
    int talker_layers     = 28;
    int talker_heads      = 16;
    int talker_kv_heads   = 8;
    int talker_hd         = 128;
    int num_code_groups   = 16;
    float talker_eps      = 1e-6f;
    float talker_rope     = 1000000.0f;

    uint32_t codec_eos_id       = 2150;
    uint32_t codec_bos_id       = 2149;
    uint32_t codec_pad_id       = 2148;
    uint32_t codec_think_id     = 2154;
    uint32_t codec_nothink_id   = 2155;
    uint32_t codec_think_bos_id = 2156;
    uint32_t codec_think_eos_id = 2157;

    std::map<std::string, uint32_t> spk_id;
    std::map<std::string, uint32_t> lang_id;

    // Code predictor (5-layer MTP sub-model predicting RVQ groups 1..15)
    int pred_vocab    = 2048;
    int pred_hidden   = 1024;
    int pred_ffn      = 3072;
    int pred_layers   = 5;
    int pred_heads    = 16;
    int pred_kv_heads = 8;
    int pred_hd       = 128;
    float pred_eps    = 1e-6f;
    float pred_rope   = 1000000.0f;

    // 12Hz SpeechTokenizer Decoder
    int sample_rate       = 24000;
    int codebook_size     = 2048;
    int codebook_dim      = 256; // half of config.codebook_dim (512)
    int dec_hidden        = 512;
    int dec_latent        = 1024;
    int dec_dim           = 1536;
    int dec_ffn           = 1024;
    int dec_layers        = 8;
    int dec_heads         = 16;
    int dec_hd            = 64;
    int dec_window        = 72;
    float dec_eps         = 1e-5f;
    float dec_rope        = 10000.0f;
    std::vector<int> upsample_ratios = {2, 2};
    std::vector<int> upsample_rates  = {8, 5, 4, 3};
};

struct Qwen3TtsResult {
    std::vector<float> samples; // mono float32 in [-1, 1] at 24 kHz
    int sample_rate = 24000;
    int frames = 0;
    double talker_ms = 0.0;
    double decoder_ms = 0.0;
};

struct Qwen3TtsNpuModel {
    Qwen3TtsConfig cfg;
    Xdna1024Engine* xdna = nullptr;
    halo::Qwen4Tokenizer tok;
    bool loaded = false;

    struct LinearMat {
        int N = 0, K = 0;
        std::vector<uint16_t> bf16;
        std::vector<float> bias;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        std::unique_ptr<Xdna1024Engine::PinnedMatrix> xdna_pm;
#endif
    };

    struct CausalConv1d {
        int in = 0, out = 0, kernel = 1, dilation = 1, stride = 1;
        bool transpose = false;
        std::vector<float> taps; // [kernel, in, out]
        std::vector<float> bias; // [out]

        static CausalConv1d make_conv(const std::vector<float>& w, const std::vector<float>& b,
                                      int in_c, int out_c, int k, int dil = 1) {
            CausalConv1d c;
            c.in = in_c; c.out = out_c; c.kernel = k; c.dilation = dil; c.stride = 1; c.transpose = false;
            c.taps.resize(size_t(k) * in_c * out_c);
            for (int o = 0; o < out_c; ++o)
                for (int i = 0; i < in_c; ++i)
                    for (int j = 0; j < k; ++j)
                        c.taps[(size_t(j) * in_c + i) * out_c + o] = w[(size_t(o) * in_c + i) * k + j];
            c.bias = b;
            return c;
        }

        static CausalConv1d make_transpose(const std::vector<float>& w, const std::vector<float>& b,
                                           int in_c, int out_c, int k, int st) {
            CausalConv1d c;
            c.in = in_c; c.out = out_c; c.kernel = k; c.dilation = 1; c.stride = st; c.transpose = true;
            c.taps.resize(size_t(k) * in_c * out_c);
            for (int i = 0; i < in_c; ++i)
                for (int o = 0; o < out_c; ++o)
                    for (int j = 0; j < k; ++j)
                        c.taps[(size_t(j) * in_c + i) * out_c + o] = w[(size_t(i) * out_c + o) * k + j];
            c.bias = b;
            return c;
        }

        void run(const float* x, int length, float* y) const {
            const int out_len = length * stride;
            NpuThreadPool::global().parallel_for(out_len, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    float* dst = y + size_t(t) * out;
                    if (bias.empty()) std::fill_n(dst, out, 0.0f);
                    else std::copy_n(bias.data(), out, dst);
                    for (int j = 0; j < kernel; ++j) {
                        int src = -1;
                        if (transpose) {
                            int num = t - j;
                            if (num < 0 || (num % stride) != 0) continue;
                            src = num / stride;
                            if (src >= length) continue;
                        } else {
                            src = t - (kernel - 1) * dilation + j * dilation;
                            if (src < 0 || src >= length) continue;
                        }
                        const float* xr = x + size_t(src) * in;
                        const float* wj = taps.data() + (size_t(j) * in) * out;
                        for (int i = 0; i < in; ++i) {
                            const float v = xr[i];
                            const float* w = wj + size_t(i) * out;
                            for (int o = 0; o < out; ++o) dst[o] += v * w[o];
                        }
                    }
                }
            });
        }
    };

    struct SnakeBeta {
        std::vector<float> alpha_exp;
        std::vector<float> inv_beta;
        void run(const float* x, float* y, int rows, int ch) const {
            NpuThreadPool::global().parallel_for(rows, [&](int r0, int r1) {
                for (int r = r0; r < r1; ++r) {
                    const float* xr = x + size_t(r) * ch;
                    float* yr = y + size_t(r) * ch;
                    for (int c = 0; c < ch; ++c) {
                        float s = std::sin(xr[c] * alpha_exp[size_t(c)]);
                        yr[c] = xr[c] + s * s * inv_beta[size_t(c)];
                    }
                }
            });
        }
    };

    struct QwenLayer {
        std::vector<float> in_norm, post_norm, q_norm, k_norm;
        LinearMat q_w, k_w, v_w, o_w, gate_w, up_w, down_w;
    };

    // Talker weights
    std::vector<uint16_t> text_emb_bf16;  // [text_vocab, text_hidden]
    std::vector<uint16_t> codec_emb_bf16; // [talker_vocab, talker_hidden]
    LinearMat text_fc1, text_fc2;
    std::vector<QwenLayer> talker_layers;
    std::vector<float> talker_final_norm;
    LinearMat codec_head;

    // Code Predictor weights
    bool has_mtp_proj = false;
    LinearMat mtp_proj; // [pred_hidden, talker_hidden]
    std::vector<QwenLayer> pred_layers;
    std::vector<float> pred_final_norm;
    std::vector<LinearMat> pred_heads;               // [num_code_groups - 1]
    std::vector<std::vector<uint16_t>> pred_embs;    // [num_code_groups - 1] each [pred_vocab, talker_hidden]

    // SpeechTokenizer 12Hz Decoder weights
    std::vector<float> sem_codebook;                 // [codebook_size, codebook_dim]
    std::vector<std::vector<float>> ac_codebooks;    // [num_code_groups - 1]
    LinearMat sem_proj, ac_proj;
    CausalConv1d pre_conv;
    LinearMat tr_in, tr_out;
    struct DecTrLayer {
        std::vector<float> in_norm, post_norm, attn_scale, mlp_scale;
        LinearMat q_w, k_w, v_w, o_w, gate_w, up_w, down_w;
    };
    std::vector<DecTrLayer> dec_tr_layers;
    std::vector<float> dec_tr_norm;

    struct UpsampleStage {
        CausalConv1d upsample;
        std::vector<float> dw_w, dw_b, ln_w, ln_b, gamma;
        LinearMat pw1, pw2;
    };
    std::vector<UpsampleStage> up_stages;
    CausalConv1d dec_in_conv;

    struct ResUnit {
        SnakeBeta act1, act2;
        CausalConv1d conv1, conv2;
    };
    struct DecBlock {
        SnakeBeta act;
        CausalConv1d upsample;
        std::array<ResUnit, 3> res;
    };
    std::vector<DecBlock> dec_blocks;
    SnakeBeta dec_out_act;
    CausalConv1d dec_out_conv;

    // ---- Audio Serialization (24 kHz 16-bit PCM WAV & raw PCM) ----
    static void append_u16(std::string& out, uint16_t v) {
        out.push_back(char(v & 0xFFu));
        out.push_back(char((v >> 8) & 0xFFu));
    }
    static void append_u32(std::string& out, uint32_t v) {
        for (int s = 0; s < 32; s += 8) out.push_back(char((v >> s) & 0xFFu));
    }
    static std::string encode_wav_pcm16(const std::vector<float>& samples, int sample_rate) {
        const uint32_t data_bytes = uint32_t(samples.size() * 2);
        std::string out;
        out.reserve(44 + data_bytes);
        out.append("RIFF", 4);
        append_u32(out, 36 + data_bytes);
        out.append("WAVEfmt ", 8);
        append_u32(out, 16);
        append_u16(out, 1); // PCM
        append_u16(out, 1); // mono
        append_u32(out, uint32_t(sample_rate));
        append_u32(out, uint32_t(sample_rate * 2));
        append_u16(out, 2);
        append_u16(out, 16);
        out.append("data", 4);
        append_u32(out, data_bytes);
        for (float s : samples) {
            float c = std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
            int16_t pcm = int16_t(c * 32767.0f);
            append_u16(out, uint16_t(pcm));
        }
        return out;
    }
    static std::string encode_raw_pcm16(const std::vector<float>& samples) {
        std::string out;
        out.reserve(samples.size() * 2);
        for (float s : samples) {
            float c = std::isfinite(s) ? std::clamp(s, -1.0f, 1.0f) : 0.0f;
            int16_t pcm = int16_t(c * 32767.0f);
            append_u16(out, uint16_t(pcm));
        }
        return out;
    }

    static std::vector<float> resample_speed(const std::vector<float>& in, float speed) {
        if (in.empty() || std::fabs(speed - 1.0f) < 1e-3f) return in;
        float sp = std::clamp(speed, 0.25f, 4.0f);
        size_t out_n = std::max<size_t>(1, size_t(double(in.size()) / double(sp)));
        std::vector<float> out(out_n);
        for (size_t i = 0; i < out_n; ++i) {
            double pos = double(i) * double(sp);
            size_t i0 = std::min(size_t(pos), in.size() - 1);
            size_t i1 = std::min(i0 + 1, in.size() - 1);
            float frac = float(pos - double(i0));
            out[i] = in[i0] * (1.0f - frac) + in[i1] * frac;
        }
        return out;
    }

    std::vector<std::string> list_voices() const {
        std::vector<std::string> v;
        for (const auto& kv : cfg.spk_id) v.push_back(kv.first);
        if (v.empty()) {
            if (cfg.tts_model_type == "voice_design") v.push_back("voice-design");
            else v.push_back("default");
        }
        return v;
    }

    // ---- Low-level math helpers ----
    void linear_run(const LinearMat& W, const float* X, int M, float* Y) const {
        if (M <= 0 || W.N <= 0 || W.K <= 0) return;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        if (W.xdna_pm && xdna && xdna->prefer_npu && M >= 8) {
            if (xdna->gemm_pipelined(X, W.xdna_pm.get(), Y, M, W.K)) {
                if (!W.bias.empty()) {
                    for (int m = 0; m < M; ++m)
                        for (int n = 0; n < W.N; ++n)
                            Y[size_t(m) * W.N + n] += W.bias[size_t(n)];
                }
                return;
            }
        }
#endif
        NpuThreadPool::global().parallel_for(W.N, [&](int n0, int n1) {
            for (int m = 0; m < M; ++m) {
                const float* xm = X + size_t(m) * W.K;
                float* ym = Y + size_t(m) * W.N;
                for (int n = n0; n < n1; ++n) {
                    const uint16_t* wn = W.bf16.data() + size_t(n) * W.K;
                    float acc = W.bias.empty() ? 0.0f : W.bias[size_t(n)];
                    for (int k = 0; k < W.K; ++k) acc += bf16_to_f32_scalar(wn[k]) * xm[k];
                    ym[n] = acc;
                }
            }
        });
    }

    static void rms_norm(const float* x, float* y, int M, int D, const float* w, float eps) {
        for (int m = 0; m < M; ++m) {
            const float* xr = x + size_t(m) * D;
            float* yr = y + size_t(m) * D;
            double ss = 0.0;
            for (int i = 0; i < D; ++i) ss += double(xr[i]) * double(xr[i]);
            float inv = float(1.0 / std::sqrt(ss / double(D) + double(eps)));
            for (int i = 0; i < D; ++i) yr[i] = xr[i] * inv * w[i];
        }
    }

    static void layer_norm(const float* x, float* y, int M, int D, const float* w, const float* b, float eps = 1e-6f) {
        for (int m = 0; m < M; ++m) {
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
    }

    static void rope_neox_inplace(float* v, int rows, int heads, int hd, int pos0, float theta) {
        const int half = hd / 2;
        for (int r = 0; r < rows; ++r) {
            int p = pos0 + r;
            for (int h = 0; h < heads; ++h) {
                float* ptr = v + (size_t(r) * heads + h) * hd;
                for (int i = 0; i < half; ++i) {
                    double freq = 1.0 / std::pow(double(theta), double(2 * i) / double(hd));
                    double ang = double(p) * freq;
                    float cs = float(std::cos(ang)), sn = float(std::sin(ang));
                    float x0 = ptr[i], x1 = ptr[i + half];
                    ptr[i]        = x0 * cs - x1 * sn;
                    ptr[i + half] = x1 * cs + x0 * sn;
                }
            }
        }
    }

    // ---- Weight Loaders ----
    bool load_mat(const SafetensorsArchive& st, const std::string& w_name, LinearMat& out,
                  int expected_N, int expected_K, const std::string& b_name = "", bool pin = true) {
        std::vector<uint16_t> bf;
        if (!st.read_bf16(w_name, bf)) return false;
        if (int(bf.size()) != expected_N * expected_K) return false;
        out.N = expected_N;
        out.K = expected_K;
        out.bias.clear();
        if (!b_name.empty()) {
            if (!st.read_f32(b_name, out.bias) || int(out.bias.size()) != expected_N) return false;
        }
        (void)pin;
#if defined(HALO_USE_XRT) || defined(HALO_USE_INTEL_NPU)
        if (pin && xdna && xdna->dev && xdna->dev->info.open_ok && expected_N >= 512 && expected_K >= 512) {
            out.xdna_pm = xdna->pin_weight_padded(bf, expected_N, expected_K);
        }
#endif
        out.bf16 = std::move(bf);
        return true;
    }

    static bool load_snake(const SafetensorsArchive& st, const std::string& pfx, SnakeBeta& s) {
        std::vector<float> a, b;
        if (!st.read_f32(pfx + ".alpha", a) || !st.read_f32(pfx + ".beta", b) || a.size() != b.size()) return false;
        s.alpha_exp.resize(a.size());
        s.inv_beta.resize(b.size());
        for (size_t i = 0; i < a.size(); ++i) {
            s.alpha_exp[i] = std::exp(a[i]);
            s.inv_beta[i]  = 1.0f / (std::exp(b[i]) + 1e-9f);
        }
        return true;
    }

    static bool load_codebook(const SafetensorsArchive& st, const std::string& pfx,
                              int cb_size, int cb_dim, std::vector<float>& out) {
        std::vector<float> sum, usage;
        if (!st.read_f32(pfx + "embedding_sum", sum) || !st.read_f32(pfx + "cluster_usage", usage)) return false;
        if (int(sum.size()) != cb_size * cb_dim || int(usage.size()) != cb_size) return false;
        out.resize(size_t(cb_size) * cb_dim);
        for (int c = 0; c < cb_size; ++c) {
            float d = std::max(usage[size_t(c)], 1e-5f);
            for (int i = 0; i < cb_dim; ++i) out[size_t(c) * cb_dim + i] = sum[size_t(c) * cb_dim + i] / d;
        }
        return true;
    }

    static bool parse_config_json(const std::string& dir, Qwen3TtsConfig& c) {
        auto read_all = [](const std::string& p) -> std::string {
            std::ifstream f(p);
            if (!f) return {};
            std::ostringstream ss; ss << f.rdbuf();
            return ss.str();
        };
        auto find_section = [](const std::string& j, const std::string& key) -> std::string {
            std::string pat = "\"" + key + "\"";
            size_t p = j.find(pat);
            if (p == std::string::npos) return {};
            size_t ob = j.find('{', p + pat.size());
            if (ob == std::string::npos) return {};
            int depth = 0;
            bool in_str = false;
            for (size_t i = ob; i < j.size(); ++i) {
                char ch = j[i];
                if (ch == '"' && (i == 0 || j[i - 1] != '\\')) in_str = !in_str;
                if (in_str) continue;
                if (ch == '{') depth++;
                else if (ch == '}') { if (--depth == 0) return j.substr(ob, i - ob + 1); }
            }
            return {};
        };
        auto get_num = [](const std::string& j, const std::string& key, double& out) -> bool {
            std::string pat = "\"" + key + "\"";
            size_t p = j.find(pat);
            if (p == std::string::npos) return false;
            p = j.find(':', p + pat.size());
            if (p == std::string::npos) return false;
            p++;
            while (p < j.size() && std::isspace(static_cast<unsigned char>(j[p]))) p++;
            char* ep = nullptr;
            out = std::strtod(j.c_str() + p, &ep);
            return ep != j.c_str() + p;
        };
        auto get_str = [](const std::string& j, const std::string& key, std::string& out) -> bool {
            std::string pat = "\"" + key + "\"";
            size_t p = j.find(pat);
            if (p == std::string::npos) return false;
            p = j.find(':', p + pat.size());
            if (p == std::string::npos) return false;
            size_t q1 = j.find('"', p + 1);
            if (q1 == std::string::npos) return false;
            size_t q2 = j.find('"', q1 + 1);
            if (q2 == std::string::npos) return false;
            out = j.substr(q1 + 1, q2 - q1 - 1);
            return true;
        };
        auto parse_u32_map = [](const std::string& sec, std::map<std::string, uint32_t>& m) {
            if (sec.empty()) return;
            size_t p = 0;
            while ((p = sec.find('"', p)) != std::string::npos) {
                size_t q2 = sec.find('"', p + 1);
                if (q2 == std::string::npos) break;
                std::string k = sec.substr(p + 1, q2 - p - 1);
                size_t col = sec.find(':', q2 + 1);
                if (col == std::string::npos) break;
                size_t v0 = col + 1;
                while (v0 < sec.size() && std::isspace(static_cast<unsigned char>(sec[v0]))) v0++;
                if (v0 < sec.size() && std::isdigit(static_cast<unsigned char>(sec[v0]))) {
                    char* ep = nullptr;
                    unsigned long val = std::strtoul(sec.c_str() + v0, &ep, 10);
                    for (char& ch : k) ch = char(std::tolower(static_cast<unsigned char>(ch)));
                    m[k] = uint32_t(val);
                    p = size_t(ep - sec.c_str());
                } else {
                    p = q2 + 1;
                }
            }
        };

        std::string main_j = read_all(dir + "/config.json");
        if (!main_j.empty()) {
            double v = 0;
            get_str(main_j, "tts_model_type", c.tts_model_type);
            if (get_num(main_j, "im_start_token_id", v)) c.im_start_token_id = uint32_t(v);
            if (get_num(main_j, "im_end_token_id", v))   c.im_end_token_id   = uint32_t(v);
            if (get_num(main_j, "tts_pad_token_id", v))  c.tts_pad_token_id  = uint32_t(v);
            if (get_num(main_j, "tts_bos_token_id", v))  c.tts_bos_token_id  = uint32_t(v);
            if (get_num(main_j, "tts_eos_token_id", v))  c.tts_eos_token_id  = uint32_t(v);

            std::string tc = find_section(main_j, "talker_config");
            if (!tc.empty()) {
                std::string pc = find_section(tc, "code_predictor_config");
                // Strip nested code_predictor_config before reading talker fields with overlapping names!
                std::string tc_flat = tc;
                if (!pc.empty()) {
                    size_t pos = tc_flat.find(pc);
                    if (pos != std::string::npos) tc_flat.erase(pos, pc.size());
                }
                if (get_num(tc_flat, "vocab_size", v))         c.talker_vocab    = int(v);
                if (get_num(tc_flat, "text_vocab_size", v))    c.text_vocab      = int(v);
                if (get_num(tc_flat, "hidden_size", v))        c.talker_hidden   = int(v);
                if (get_num(tc_flat, "text_hidden_size", v))   c.text_hidden     = int(v);
                if (get_num(tc_flat, "intermediate_size", v))  c.talker_ffn      = int(v);
                if (get_num(tc_flat, "num_hidden_layers", v))  c.talker_layers   = int(v);
                if (get_num(tc_flat, "num_attention_heads", v)) c.talker_heads   = int(v);
                if (get_num(tc_flat, "num_key_value_heads", v)) c.talker_kv_heads = int(v);
                if (get_num(tc_flat, "head_dim", v))           c.talker_hd       = int(v);
                if (get_num(tc_flat, "num_code_groups", v))    c.num_code_groups = int(v);
                if (get_num(tc_flat, "rms_norm_eps", v))       c.talker_eps      = float(v);
                if (get_num(tc_flat, "rope_theta", v))         c.talker_rope     = float(v);
                if (get_num(tc_flat, "codec_eos_token_id", v)) c.codec_eos_id    = uint32_t(v);
                if (get_num(tc_flat, "codec_bos_id", v))       c.codec_bos_id    = uint32_t(v);
                if (get_num(tc_flat, "codec_pad_id", v))       c.codec_pad_id    = uint32_t(v);
                if (get_num(tc_flat, "codec_think_id", v))     c.codec_think_id  = uint32_t(v);
                if (get_num(tc_flat, "codec_nothink_id", v))   c.codec_nothink_id = uint32_t(v);
                if (get_num(tc_flat, "codec_think_bos_id", v)) c.codec_think_bos_id = uint32_t(v);
                if (get_num(tc_flat, "codec_think_eos_id", v)) c.codec_think_eos_id = uint32_t(v);
                parse_u32_map(find_section(tc_flat, "spk_id"), c.spk_id);
                parse_u32_map(find_section(tc_flat, "codec_language_id"), c.lang_id);

                if (!pc.empty()) {
                    if (get_num(pc, "vocab_size", v))         c.pred_vocab    = int(v);
                    if (get_num(pc, "hidden_size", v))        c.pred_hidden   = int(v);
                    if (get_num(pc, "intermediate_size", v))  c.pred_ffn      = int(v);
                    if (get_num(pc, "num_hidden_layers", v))  c.pred_layers   = int(v);
                    if (get_num(pc, "num_attention_heads", v)) c.pred_heads   = int(v);
                    if (get_num(pc, "num_key_value_heads", v)) c.pred_kv_heads = int(v);
                    if (get_num(pc, "head_dim", v))           c.pred_hd       = int(v);
                    if (get_num(pc, "rms_norm_eps", v))       c.pred_eps      = float(v);
                    if (get_num(pc, "rope_theta", v))         c.pred_rope     = float(v);
                }
            }
        }
        std::string sp_j = read_all(dir + "/speech_tokenizer/config.json");
        if (!sp_j.empty()) {
            double v = 0;
            std::string dc = find_section(sp_j, "decoder_config");
            const std::string& src = dc.empty() ? sp_j : dc;
            if (get_num(sp_j, "output_sample_rate", v)) c.sample_rate   = int(v);
            if (get_num(src,  "codebook_size", v))      c.codebook_size = int(v);
            if (get_num(src,  "codebook_dim", v))       c.codebook_dim  = int(v) / 2;
            if (get_num(src,  "hidden_size", v))        c.dec_hidden    = int(v);
            if (get_num(src,  "latent_dim", v))         c.dec_latent    = int(v);
            if (get_num(src,  "decoder_dim", v))        c.dec_dim       = int(v);
            if (get_num(src,  "intermediate_size", v))  c.dec_ffn       = int(v);
            if (get_num(src,  "num_hidden_layers", v))  c.dec_layers    = int(v);
            if (get_num(src,  "num_attention_heads", v)) c.dec_heads    = int(v);
            if (get_num(src,  "head_dim", v))           c.dec_hd        = int(v);
            if (get_num(src,  "sliding_window", v))     c.dec_window    = int(v);
            if (get_num(src,  "rms_norm_eps", v))       c.dec_eps       = float(v);
            if (get_num(src,  "rope_theta", v))         c.dec_rope      = float(v);
        }
        return true;
    }

    bool load_dir(const std::string& dir, Xdna1024Engine* engine) {
        xdna = engine;
        auto t0 = std::chrono::steady_clock::now();
        cfg = Qwen3TtsConfig{};
        parse_config_json(dir, cfg);

        if (!load_hf_bpe_tokenizer(dir, tok)) {
            fprintf(stderr, "[helios-npu] TTS failed to load tokenizer from %s\n", dir.c_str());
            return false;
        }
        SafetensorsArchive st_main, st_dec;
        if (!st_main.load_path(dir)) {
            fprintf(stderr, "[helios-npu] TTS failed to load talker safetensors from %s\n", dir.c_str());
            return false;
        }
        if (!st_dec.load_path(dir + "/speech_tokenizer")) {
            fprintf(stderr, "[helios-npu] TTS failed to load speech_tokenizer safetensors from %s/speech_tokenizer\n", dir.c_str());
            return false;
        }

        // 1. Talker embeddings + text projection
        if (!st_main.read_bf16("talker.model.text_embedding.weight", text_emb_bf16) ||
            !st_main.read_bf16("talker.model.codec_embedding.weight", codec_emb_bf16) ||
            !load_mat(st_main, "talker.text_projection.linear_fc1.weight", text_fc1, cfg.text_hidden, cfg.text_hidden, "talker.text_projection.linear_fc1.bias") ||
            !load_mat(st_main, "talker.text_projection.linear_fc2.weight", text_fc2, cfg.talker_hidden, cfg.text_hidden, "talker.text_projection.linear_fc2.bias") ||
            !st_main.read_f32("talker.model.norm.weight", talker_final_norm) ||
            !load_mat(st_main, "talker.codec_head.weight", codec_head, cfg.talker_vocab, cfg.talker_hidden)) {
            fprintf(stderr, "[helios-npu] TTS missing talker core tensors\n");
            return false;
        }

        auto load_qwen_stack = [&](const SafetensorsArchive& ar, const std::string& pfx, int n_layers,
                                   int H, int F, int nH, int nKV, int HD, std::vector<QwenLayer>& layers) -> bool {
            layers.resize(size_t(n_layers));
            for (int l = 0; l < n_layers; ++l) {
                std::string p = pfx + std::to_string(l) + ".";
                auto& L = layers[size_t(l)];
                if (!ar.read_f32(p + "input_layernorm.weight", L.in_norm) ||
                    !ar.read_f32(p + "post_attention_layernorm.weight", L.post_norm) ||
                    !ar.read_f32(p + "self_attn.q_norm.weight", L.q_norm) ||
                    !ar.read_f32(p + "self_attn.k_norm.weight", L.k_norm) ||
                    !load_mat(ar, p + "self_attn.q_proj.weight", L.q_w, nH * HD, H) ||
                    !load_mat(ar, p + "self_attn.k_proj.weight", L.k_w, nKV * HD, H) ||
                    !load_mat(ar, p + "self_attn.v_proj.weight", L.v_w, nKV * HD, H) ||
                    !load_mat(ar, p + "self_attn.o_proj.weight", L.o_w, H, nH * HD) ||
                    !load_mat(ar, p + "mlp.gate_proj.weight", L.gate_w, F, H) ||
                    !load_mat(ar, p + "mlp.up_proj.weight", L.up_w, F, H) ||
                    !load_mat(ar, p + "mlp.down_proj.weight", L.down_w, H, F)) {
                    fprintf(stderr, "[helios-npu] TTS missing layer tensor under %s\n", p.c_str());
                    return false;
                }
            }
            return true;
        };

        if (!load_qwen_stack(st_main, "talker.model.layers.", cfg.talker_layers,
                             cfg.talker_hidden, cfg.talker_ffn, cfg.talker_heads, cfg.talker_kv_heads, cfg.talker_hd, talker_layers)) {
            return false;
        }

        // 2. Code Predictor
        has_mtp_proj = load_mat(st_main, "talker.code_predictor.small_to_mtp_projection.weight", mtp_proj,
                                cfg.pred_hidden, cfg.talker_hidden, "talker.code_predictor.small_to_mtp_projection.bias", false);
        if (!st_main.read_f32("talker.code_predictor.model.norm.weight", pred_final_norm) ||
            !load_qwen_stack(st_main, "talker.code_predictor.model.layers.", cfg.pred_layers,
                             cfg.pred_hidden, cfg.pred_ffn, cfg.pred_heads, cfg.pred_kv_heads, cfg.pred_hd, pred_layers)) {
            return false;
        }
        pred_heads.resize(size_t(cfg.num_code_groups - 1));
        pred_embs.resize(size_t(cfg.num_code_groups - 1));
        for (int g = 0; g + 1 < cfg.num_code_groups; ++g) {
            if (!load_mat(st_main, "talker.code_predictor.lm_head." + std::to_string(g) + ".weight",
                          pred_heads[size_t(g)], cfg.pred_vocab, cfg.pred_hidden, "", false) ||
                !st_main.read_bf16("talker.code_predictor.model.codec_embedding." + std::to_string(g) + ".weight",
                                   pred_embs[size_t(g)])) {
                fprintf(stderr, "[helios-npu] TTS missing code_predictor head/emb %d\n", g);
                return false;
            }
        }

        // 3. 12Hz SpeechTokenizer Decoder
        if (!load_codebook(st_dec, "decoder.quantizer.rvq_first.vq.layers.0._codebook.", cfg.codebook_size, cfg.codebook_dim, sem_codebook)) {
            fprintf(stderr, "[helios-npu] TTS missing semantic codebook\n");
            return false;
        }
        ac_codebooks.resize(size_t(cfg.num_code_groups - 1));
        for (int g = 0; g + 1 < cfg.num_code_groups; ++g) {
            if (!load_codebook(st_dec, "decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook.",
                               cfg.codebook_size, cfg.codebook_dim, ac_codebooks[size_t(g)])) {
                fprintf(stderr, "[helios-npu] TTS missing acoustic codebook %d\n", g);
                return false;
            }
        }
        if (!load_mat(st_dec, "decoder.quantizer.rvq_first.output_proj.weight", sem_proj, cfg.dec_hidden, cfg.codebook_dim, "", false) ||
            !load_mat(st_dec, "decoder.quantizer.rvq_rest.output_proj.weight",  ac_proj,  cfg.dec_hidden, cfg.codebook_dim, "", false)) {
            return false;
        }
        auto load_conv = [&](const std::string& pfx, int in_c, int out_c, int k, int dil, CausalConv1d& out) -> bool {
            std::vector<float> w, b;
            if (!st_dec.read_f32(pfx + ".weight", w) || !st_dec.read_f32(pfx + ".bias", b)) return false;
            out = CausalConv1d::make_conv(w, b, in_c, out_c, k, dil);
            return true;
        };
        auto load_tconv = [&](const std::string& pfx, int in_c, int out_c, int k, int st_r, CausalConv1d& out) -> bool {
            std::vector<float> w, b;
            if (!st_dec.read_f32(pfx + ".weight", w) || !st_dec.read_f32(pfx + ".bias", b)) return false;
            out = CausalConv1d::make_transpose(w, b, in_c, out_c, k, st_r);
            return true;
        };

        if (!load_conv("decoder.pre_conv.conv", cfg.dec_hidden, cfg.dec_latent, 3, 1, pre_conv) ||
            !load_mat(st_dec, "decoder.pre_transformer.input_proj.weight", tr_in, cfg.dec_hidden, cfg.dec_latent, "decoder.pre_transformer.input_proj.bias", false) ||
            !st_dec.read_f32("decoder.pre_transformer.norm.weight", dec_tr_norm) ||
            !load_mat(st_dec, "decoder.pre_transformer.output_proj.weight", tr_out, cfg.dec_latent, cfg.dec_hidden, "decoder.pre_transformer.output_proj.bias", false)) {
            return false;
        }
        dec_tr_layers.resize(size_t(cfg.dec_layers));
        int tr_w = cfg.dec_heads * cfg.dec_hd;
        for (int l = 0; l < cfg.dec_layers; ++l) {
            std::string p = "decoder.pre_transformer.layers." + std::to_string(l);
            auto& L = dec_tr_layers[size_t(l)];
            if (!st_dec.read_f32(p + ".input_layernorm.weight", L.in_norm) ||
                !st_dec.read_f32(p + ".post_attention_layernorm.weight", L.post_norm) ||
                !st_dec.read_f32(p + ".self_attn_layer_scale.scale", L.attn_scale) ||
                !st_dec.read_f32(p + ".mlp_layer_scale.scale", L.mlp_scale) ||
                !load_mat(st_dec, p + ".self_attn.q_proj.weight", L.q_w, tr_w, cfg.dec_hidden, "", false) ||
                !load_mat(st_dec, p + ".self_attn.k_proj.weight", L.k_w, tr_w, cfg.dec_hidden, "", false) ||
                !load_mat(st_dec, p + ".self_attn.v_proj.weight", L.v_w, tr_w, cfg.dec_hidden, "", false) ||
                !load_mat(st_dec, p + ".self_attn.o_proj.weight", L.o_w, cfg.dec_hidden, tr_w, "", false) ||
                !load_mat(st_dec, p + ".mlp.gate_proj.weight", L.gate_w, cfg.dec_ffn, cfg.dec_hidden, "", false) ||
                !load_mat(st_dec, p + ".mlp.up_proj.weight", L.up_w, cfg.dec_ffn, cfg.dec_hidden, "", false) ||
                !load_mat(st_dec, p + ".mlp.down_proj.weight", L.down_w, cfg.dec_hidden, cfg.dec_ffn, "", false)) {
                return false;
            }
        }
        up_stages.resize(cfg.upsample_ratios.size());
        for (size_t s = 0; s < cfg.upsample_ratios.size(); ++s) {
            std::string p = "decoder.upsample." + std::to_string(s);
            auto& stg = up_stages[s];
            int r = cfg.upsample_ratios[s];
            if (!load_tconv(p + ".0.conv", cfg.dec_latent, cfg.dec_latent, r, r, stg.upsample) ||
                !st_dec.read_f32(p + ".1.dwconv.conv.weight", stg.dw_w) ||
                !st_dec.read_f32(p + ".1.dwconv.conv.bias", stg.dw_b) ||
                !st_dec.read_f32(p + ".1.norm.weight", stg.ln_w) ||
                !st_dec.read_f32(p + ".1.norm.bias", stg.ln_b) ||
                !st_dec.read_f32(p + ".1.gamma", stg.gamma) ||
                !load_mat(st_dec, p + ".1.pwconv1.weight", stg.pw1, cfg.dec_latent * 4, cfg.dec_latent, p + ".1.pwconv1.bias", false) ||
                !load_mat(st_dec, p + ".1.pwconv2.weight", stg.pw2, cfg.dec_latent, cfg.dec_latent * 4, p + ".1.pwconv2.bias", false)) {
                return false;
            }
        }
        if (!load_conv("decoder.decoder.0.conv", cfg.dec_latent, cfg.dec_dim, 7, 1, dec_in_conv)) return false;
        dec_blocks.resize(cfg.upsample_rates.size());
        int ch = cfg.dec_dim;
        const int dils[3] = {1, 3, 9};
        for (size_t b = 0; b < cfg.upsample_rates.size(); ++b) {
            int out_c = ch / 2;
            int rate = cfg.upsample_rates[b];
            std::string p = "decoder.decoder." + std::to_string(b + 1) + ".block";
            auto& blk = dec_blocks[b];
            if (!load_snake(st_dec, p + ".0", blk.act) ||
                !load_tconv(p + ".1.conv", ch, out_c, rate * 2, rate, blk.upsample)) return false;
            for (int u = 0; u < 3; ++u) {
                std::string up = p + "." + std::to_string(u + 2);
                auto& ru = blk.res[size_t(u)];
                if (!load_snake(st_dec, up + ".act1", ru.act1) ||
                    !load_conv(up + ".conv1.conv", out_c, out_c, 7, dils[u], ru.conv1) ||
                    !load_snake(st_dec, up + ".act2", ru.act2) ||
                    !load_conv(up + ".conv2.conv", out_c, out_c, 1, 1, ru.conv2)) return false;
            }
            ch = out_c;
        }
        if (!load_snake(st_dec, "decoder.decoder." + std::to_string(cfg.upsample_rates.size() + 1), dec_out_act) ||
            !load_conv("decoder.decoder." + std::to_string(cfg.upsample_rates.size() + 2) + ".conv", ch, 1, 7, 1, dec_out_conv)) {
            return false;
        }

        loaded = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-npu] Loaded Qwen3-TTS (%s, talker=%dL/%dd, pred=%dL/%dd, dec=%dL, %zu voices) in %.1f ms\n",
                cfg.tts_model_type.c_str(), cfg.talker_layers, cfg.talker_hidden,
                cfg.pred_layers, cfg.pred_hidden, cfg.dec_layers, cfg.spk_id.size(), ms);
        return true;
    }

    // ---- Transformer Stack Forward with KV Cache ----
    struct KvCache {
        int layers = 0, kv_heads = 0, hd = 0, cap = 0;
        std::vector<float> k, v; // [layer][kv_head][cap][hd]
        void init(int L, int nKV, int HD, int C) {
            layers = L; kv_heads = nKV; hd = HD; cap = C;
            k.assign(size_t(L) * nKV * C * HD, 0.0f);
            v.assign(size_t(L) * nKV * C * HD, 0.0f);
        }
    };

    void run_qwen_stack(const std::vector<QwenLayer>& layers, const std::vector<float>& final_norm,
                        int H, int F, int nH, int nKV, int HD, float eps, float rope_theta,
                        const float* x_in, int M, int pos0, KvCache& kv, std::vector<float>& out_norm) const {
        std::vector<float> x(x_in, x_in + size_t(M) * H);
        std::vector<float> norm(size_t(M) * H), q(size_t(M) * nH * HD), k(size_t(M) * nKV * HD), v(size_t(M) * nKV * HD);
        std::vector<float> attn(size_t(M) * nH * HD), proj(size_t(M) * H);
        std::vector<float> gate(size_t(M) * F), up(size_t(M) * F);
        const int gqa = nH / nKV;
        const float scale = 1.0f / std::sqrt(float(HD));

        for (size_t l = 0; l < layers.size(); ++l) {
            const auto& L = layers[l];
            rms_norm(x.data(), norm.data(), M, H, L.in_norm.data(), eps);
            linear_run(L.q_w, norm.data(), M, q.data());
            linear_run(L.k_w, norm.data(), M, k.data());
            linear_run(L.v_w, norm.data(), M, v.data());
            // Per-head Q/K RMSNorm + Neox RoPE
            rms_norm(q.data(), q.data(), M * nH,  HD, L.q_norm.data(), eps);
            rms_norm(k.data(), k.data(), M * nKV, HD, L.k_norm.data(), eps);
            rope_neox_inplace(q.data(), M, nH,  HD, pos0, rope_theta);
            rope_neox_inplace(k.data(), M, nKV, HD, pos0, rope_theta);

            // Store K/V in cache
            for (int r = 0; r < M; ++r) {
                for (int kh = 0; kh < nKV; ++kh) {
                    size_t dst_off = ((l * size_t(nKV) + size_t(kh)) * size_t(kv.cap) + size_t(pos0 + r)) * size_t(HD);
                    std::copy_n(k.data() + (size_t(r) * nKV + kh) * HD, HD, kv.k.data() + dst_off);
                    std::copy_n(v.data() + (size_t(r) * nKV + kh) * HD, HD, kv.v.data() + dst_off);
                }
            }

            // Causal GQA attention
            NpuThreadPool::global().parallel_for(nH, [&](int h0, int h1) {
                std::vector<float> scores;
                for (int h = h0; h < h1; ++h) {
                    int kh = h / gqa;
                    const float* kc_base = kv.k.data() + (l * size_t(nKV) + size_t(kh)) * size_t(kv.cap) * HD;
                    const float* vc_base = kv.v.data() + (l * size_t(nKV) + size_t(kh)) * size_t(kv.cap) * HD;
                    for (int r = 0; r < M; ++r) {
                        int kv_len = pos0 + r + 1;
                        scores.resize(size_t(kv_len));
                        const float* qr = q.data() + (size_t(r) * nH + h) * HD;
                        float mx = -1e30f;
                        for (int p = 0; p < kv_len; ++p) {
                            const float* kp = kc_base + size_t(p) * HD;
                            float s = 0.0f;
                            for (int d = 0; d < HD; ++d) s += qr[d] * kp[d];
                            s *= scale;
                            scores[size_t(p)] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (int p = 0; p < kv_len; ++p) { scores[size_t(p)] = std::exp(scores[size_t(p)] - mx); sum += scores[size_t(p)]; }
                        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        float* ao = attn.data() + (size_t(r) * nH + h) * HD;
                        std::fill_n(ao, HD, 0.0f);
                        for (int p = 0; p < kv_len; ++p) {
                            float w = scores[size_t(p)] * inv;
                            const float* vp = vc_base + size_t(p) * HD;
                            for (int d = 0; d < HD; ++d) ao[d] += w * vp[d];
                        }
                    }
                }
            });

            linear_run(L.o_w, attn.data(), M, proj.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];

            rms_norm(x.data(), norm.data(), M, H, L.post_norm.data(), eps);
            linear_run(L.gate_w, norm.data(), M, gate.data());
            linear_run(L.up_w,   norm.data(), M, up.data());
            for (size_t i = 0; i < gate.size(); ++i) {
                float g = gate[i];
                gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            linear_run(L.down_w, gate.data(), M, proj.data());
            for (size_t i = 0; i < x.size(); ++i) x[i] += proj[i];
        }
        out_norm.resize(size_t(M) * H);
        rms_norm(x.data(), out_norm.data(), M, H, final_norm.data(), eps);
    }

    std::vector<float> project_text_ids(const std::vector<uint32_t>& ids) const {
        int M = int(ids.size());
        if (M == 0) return {};
        std::vector<float> x(size_t(M) * cfg.text_hidden, 0.0f);
        for (int r = 0; r < M; ++r) {
            uint32_t id = std::min<uint32_t>(ids[size_t(r)], uint32_t(cfg.text_vocab - 1));
            const uint16_t* src = text_emb_bf16.data() + size_t(id) * cfg.text_hidden;
            for (int d = 0; d < cfg.text_hidden; ++d) x[size_t(r) * cfg.text_hidden + d] = bf16_to_f32_scalar(src[d]);
        }
        std::vector<float> h1(size_t(M) * cfg.text_hidden), out(size_t(M) * cfg.talker_hidden);
        linear_run(text_fc1, x.data(), M, h1.data());
        for (float& v : h1) v = v / (1.0f + std::exp(-v));
        linear_run(text_fc2, h1.data(), M, out.data());
        return out;
    }

    std::vector<float> lookup_codec(const std::vector<uint32_t>& ids) const {
        std::vector<float> out(ids.size() * size_t(cfg.talker_hidden));
        for (size_t r = 0; r < ids.size(); ++r) {
            uint32_t id = std::min<uint32_t>(ids[r], uint32_t(cfg.talker_vocab - 1));
            const uint16_t* src = codec_emb_bf16.data() + size_t(id) * cfg.talker_hidden;
            for (int d = 0; d < cfg.talker_hidden; ++d) out[r * size_t(cfg.talker_hidden) + size_t(d)] = bf16_to_f32_scalar(src[d]);
        }
        return out;
    }

    static uint32_t sample_codec_logits(const float* logits, int n, float temp, int top_k, std::mt19937& rng,
                                        uint32_t eos_id = UINT32_MAX, bool allow_eos = true,
                                        const std::vector<uint8_t>* seen = nullptr, float rep_pen = 1.05f) {
        std::vector<std::pair<float, uint32_t>> cand;
        cand.reserve(size_t(n));
        for (int i = 0; i < n; ++i) {
            uint32_t id = uint32_t(i);
            if (eos_id != UINT32_MAX) {
                if (id >= 2048 && id != eos_id) continue;
                if (!allow_eos && id == eos_id) continue;
            }
            float s = logits[i];
            if (seen && id < seen->size() && (*seen)[id]) {
                s = (s > 0.0f) ? (s / rep_pen) : (s * rep_pen);
            }
            cand.push_back({s, id});
        }
        if (cand.empty()) return 0;
        if (temp <= 0.0f) {
            auto it = std::max_element(cand.begin(), cand.end(), [](auto& a, auto& b) { return a.first < b.first; });
            return it->second;
        }
        int K = (top_k > 0 && top_k < int(cand.size())) ? top_k : int(cand.size());
        std::partial_sort(cand.begin(), cand.begin() + K, cand.end(), [](auto& a, auto& b) { return a.first > b.first; });
        float mx = cand[0].first;
        double sum = 0.0;
        std::vector<double> probs(static_cast<size_t>(K));
        for (int i = 0; i < K; ++i) { probs[size_t(i)] = std::exp(double(cand[size_t(i)].first - mx) / double(temp)); sum += probs[size_t(i)]; }
        std::uniform_real_distribution<double> ud(0.0, sum);
        double u = ud(rng), acc = 0.0;
        for (int i = 0; i < K; ++i) { acc += probs[size_t(i)]; if (u <= acc) return cand[size_t(i)].second; }
        return cand[size_t(K - 1)].second;
    }

    // ---- 12Hz SpeechTokenizer Decoder: codes[frames, 16] -> 24 kHz mono float32 ----
    std::vector<float> decode_codes(const std::vector<uint32_t>& codes, int frames) const {
        if (frames <= 0) return {};
        const int G = cfg.num_code_groups;
        const int C = cfg.codebook_dim;
        std::vector<float> sem(size_t(frames) * C, 0.0f), ac(size_t(frames) * C, 0.0f);
        for (int f = 0; f < frames; ++f) {
            const uint32_t* fc = codes.data() + size_t(f) * G;
            uint32_t c0 = std::min<uint32_t>(fc[0], uint32_t(cfg.codebook_size - 1));
            std::copy_n(sem_codebook.data() + size_t(c0) * C, C, sem.data() + size_t(f) * C);
            for (int g = 1; g < G; ++g) {
                uint32_t cg = std::min<uint32_t>(fc[g], uint32_t(cfg.codebook_size - 1));
                const float* row = ac_codebooks[size_t(g - 1)].data() + size_t(cg) * C;
                for (int i = 0; i < C; ++i) ac[size_t(f) * C + i] += row[i];
            }
        }
        std::vector<float> hid(size_t(frames) * cfg.dec_hidden), ac_p(size_t(frames) * cfg.dec_hidden);
        linear_run(sem_proj, sem.data(), frames, hid.data());
        linear_run(ac_proj,  ac.data(),  frames, ac_p.data());
        for (size_t i = 0; i < hid.size(); ++i) hid[i] += ac_p[i];

        std::vector<float> pre(size_t(frames) * cfg.dec_latent);
        pre_conv.run(hid.data(), frames, pre.data());

        // Pre-transformer (sliding-window causal attention + layer scale)
        std::vector<float> x(size_t(frames) * cfg.dec_hidden), norm(size_t(frames) * cfg.dec_hidden);
        linear_run(tr_in, pre.data(), frames, x.data());
        const int W = cfg.dec_heads * cfg.dec_hd;
        const float attn_sc = 1.0f / std::sqrt(float(cfg.dec_hd));
        std::vector<float> q(size_t(frames) * W), k(size_t(frames) * W), v(size_t(frames) * W), ao(size_t(frames) * W);
        std::vector<float> proj(size_t(frames) * cfg.dec_hidden), gate(size_t(frames) * cfg.dec_ffn), up(size_t(frames) * cfg.dec_ffn);

        for (const auto& L : dec_tr_layers) {
            rms_norm(x.data(), norm.data(), frames, cfg.dec_hidden, L.in_norm.data(), cfg.dec_eps);
            linear_run(L.q_w, norm.data(), frames, q.data());
            linear_run(L.k_w, norm.data(), frames, k.data());
            linear_run(L.v_w, norm.data(), frames, v.data());
            rope_neox_inplace(q.data(), frames, cfg.dec_heads, cfg.dec_hd, 0, cfg.dec_rope);
            rope_neox_inplace(k.data(), frames, cfg.dec_heads, cfg.dec_hd, 0, cfg.dec_rope);
            NpuThreadPool::global().parallel_for(cfg.dec_heads, [&](int h0, int h1) {
                std::vector<float> sc(static_cast<size_t>(frames));
                for (int h = h0; h < h1; ++h) {
                    for (int r = 0; r < frames; ++r) {
                        int b = std::max(0, r + 1 - cfg.dec_window);
                        const float* qr = q.data() + (size_t(r) * cfg.dec_heads + h) * cfg.dec_hd;
                        float mx = -1e30f;
                        for (int p = b; p <= r; ++p) {
                            const float* kp = k.data() + (size_t(p) * cfg.dec_heads + h) * cfg.dec_hd;
                            float s = 0.0f;
                            for (int d = 0; d < cfg.dec_hd; ++d) s += qr[d] * kp[d];
                            s *= attn_sc;
                            sc[size_t(p)] = s;
                            if (s > mx) mx = s;
                        }
                        float sum = 0.0f;
                        for (int p = b; p <= r; ++p) { sc[size_t(p)] = std::exp(sc[size_t(p)] - mx); sum += sc[size_t(p)]; }
                        float inv = (sum > 0.0f) ? (1.0f / sum) : 0.0f;
                        float* dst = ao.data() + (size_t(r) * cfg.dec_heads + h) * cfg.dec_hd;
                        std::fill_n(dst, cfg.dec_hd, 0.0f);
                        for (int p = b; p <= r; ++p) {
                            float w = sc[size_t(p)] * inv;
                            const float* vp = v.data() + (size_t(p) * cfg.dec_heads + h) * cfg.dec_hd;
                            for (int d = 0; d < cfg.dec_hd; ++d) dst[d] += w * vp[d];
                        }
                    }
                }
            });
            linear_run(L.o_w, ao.data(), frames, proj.data());
            for (int r = 0; r < frames; ++r)
                for (int i = 0; i < cfg.dec_hidden; ++i)
                    x[size_t(r) * cfg.dec_hidden + i] += proj[size_t(r) * cfg.dec_hidden + i] * L.attn_scale[size_t(i)];

            rms_norm(x.data(), norm.data(), frames, cfg.dec_hidden, L.post_norm.data(), cfg.dec_eps);
            linear_run(L.gate_w, norm.data(), frames, gate.data());
            linear_run(L.up_w,   norm.data(), frames, up.data());
            for (size_t i = 0; i < gate.size(); ++i) {
                float g = gate[i];
                gate[i] = (g / (1.0f + std::exp(-g))) * up[i];
            }
            linear_run(L.down_w, gate.data(), frames, proj.data());
            for (int r = 0; r < frames; ++r)
                for (int i = 0; i < cfg.dec_hidden; ++i)
                    x[size_t(r) * cfg.dec_hidden + i] += proj[size_t(r) * cfg.dec_hidden + i] * L.mlp_scale[size_t(i)];
        }
        rms_norm(x.data(), norm.data(), frames, cfg.dec_hidden, dec_tr_norm.data(), cfg.dec_eps);
        std::vector<float> h(size_t(frames) * cfg.dec_latent);
        linear_run(tr_out, norm.data(), frames, h.data());

        // Upsampling stages + ConvNeXt
        int len = frames;
        for (const auto& stg : up_stages) {
            std::vector<float> up_b(size_t(len * stg.upsample.stride) * cfg.dec_latent);
            stg.upsample.run(h.data(), len, up_b.data());
            len *= stg.upsample.stride;
            std::vector<float> dw(size_t(len) * cfg.dec_latent), ln(size_t(len) * cfg.dec_latent);
            std::vector<float> wide(size_t(len) * cfg.dec_latent * 4), back(size_t(len) * cfg.dec_latent);
            // Causal depthwise Conv1d (k=7)
            NpuThreadPool::global().parallel_for(len, [&](int t0, int t1) {
                for (int t = t0; t < t1; ++t) {
                    for (int c = 0; c < cfg.dec_latent; ++c) {
                        float acc = stg.dw_b[size_t(c)];
                        for (int j = 0; j < 7; ++j) {
                            int s = t - 6 + j;
                            if (s >= 0) acc += up_b[size_t(s) * cfg.dec_latent + c] * stg.dw_w[size_t(c) * 7 + j];
                        }
                        dw[size_t(t) * cfg.dec_latent + c] = acc;
                    }
                }
            });
            layer_norm(dw.data(), ln.data(), len, cfg.dec_latent, stg.ln_w.data(), stg.ln_b.data(), 1e-6f);
            linear_run(stg.pw1, ln.data(), len, wide.data());
            for (float& v_el : wide) v_el = 0.5f * v_el * (1.0f + std::erff(v_el * 0.70710678f));
            linear_run(stg.pw2, wide.data(), len, back.data());
            for (int r = 0; r < len; ++r)
                for (int i = 0; i < cfg.dec_latent; ++i)
                    up_b[size_t(r) * cfg.dec_latent + i] += back[size_t(r) * cfg.dec_latent + i] * stg.gamma[size_t(i)];
            h = std::move(up_b);
        }

        // SnakeBeta + Transposed Conv Vocoder
        std::vector<float> hd(size_t(len) * cfg.dec_dim);
        dec_in_conv.run(h.data(), len, hd.data());
        int ch = cfg.dec_dim;
        for (const auto& blk : dec_blocks) {
            std::vector<float> act_b(size_t(len) * ch);
            blk.act.run(hd.data(), act_b.data(), len, ch);
            int next_len = len * blk.upsample.stride;
            int next_ch  = ch / 2;
            std::vector<float> up_b(size_t(next_len) * next_ch);
            blk.upsample.run(act_b.data(), len, up_b.data());
            len = next_len; ch = next_ch;
            std::vector<float> br(size_t(len) * ch), wk(size_t(len) * ch);
            for (const auto& ru : blk.res) {
                ru.act1.run(up_b.data(), br.data(), len, ch);
                ru.conv1.run(br.data(), len, wk.data());
                ru.act2.run(wk.data(), br.data(), len, ch);
                ru.conv2.run(br.data(), len, wk.data());
                for (size_t i = 0; i < up_b.size(); ++i) up_b[i] += wk[i];
            }
            hd = std::move(up_b);
        }
        std::vector<float> act_out(static_cast<size_t>(len) * ch), samples(static_cast<size_t>(len));
        dec_out_act.run(hd.data(), act_out.data(), len, ch);
        dec_out_conv.run(act_out.data(), len, samples.data());
        for (float& s : samples) s = std::clamp(s, -1.0f, 1.0f);
        return samples;
    }

    // ---- End-to-End Text-to-Speech Synthesis ----
    bool synthesize(const std::string& text, const std::string& voice, const std::string& language,
                    const std::string& instructions, float speed, int max_frames, uint32_t seed,
                    Qwen3TtsResult& out, std::string& err) const {
        if (!loaded) { err = "Qwen3-TTS weights not loaded"; return false; }
        if (text.empty()) { err = "Empty TTS input text"; return false; }
        auto t0 = std::chrono::steady_clock::now();

        // Build assistant chat prompt: <|im_start|>assistant\n{text}<|im_end|>\n<|im_start|>assistant\n
        auto text_toks_i32 = tok.encode(text, false);
        std::vector<uint32_t> role_ids = {cfg.im_start_token_id};
        auto asst_ids = tok.encode("assistant\n", false);
        for (int32_t id : asst_ids) role_ids.push_back(uint32_t(id));
        if (role_ids.size() > 3) role_ids.resize(3);

        std::vector<uint32_t> text_ids;
        text_ids.reserve(text_toks_i32.size());
        for (int32_t id : text_toks_i32) text_ids.push_back(uint32_t(id));

        std::vector<uint32_t> instr_ids;
        if (!instructions.empty()) {
            auto ii = tok.encode("<|im_start|>instruct\n" + instructions + "<|im_end|>\n", true);
            for (int32_t id : ii) instr_ids.push_back(uint32_t(id));
        }

        // Codec control prefix (language + speaker + pad + bos)
        std::string lang_lo = language;
        for (char& ch : lang_lo) ch = char(std::tolower(static_cast<unsigned char>(ch)));
        if (lang_lo.empty()) lang_lo = "auto";

        std::vector<uint32_t> codec_ids;
        auto lit = cfg.lang_id.find(lang_lo);
        if (lang_lo != "auto" && lit != cfg.lang_id.end()) {
            codec_ids = {cfg.codec_think_id, cfg.codec_think_bos_id, lit->second, cfg.codec_think_eos_id};
        } else {
            codec_ids = {cfg.codec_nothink_id, cfg.codec_think_bos_id, cfg.codec_think_eos_id};
        }
        if (!cfg.spk_id.empty()) {
            std::string v_lo = voice;
            for (char& ch : v_lo) ch = char(std::tolower(static_cast<unsigned char>(ch)));
            auto sit = cfg.spk_id.find(v_lo);
            if (sit != cfg.spk_id.end()) codec_ids.push_back(sit->second);
            else codec_ids.push_back(cfg.spk_id.begin()->second);
        }
        codec_ids.push_back(cfg.codec_pad_id);
        codec_ids.push_back(cfg.codec_bos_id);

        const int H = cfg.talker_hidden;
        auto spec_emb = project_text_ids({cfg.tts_bos_token_id, cfg.tts_eos_token_id, cfg.tts_pad_token_id});
        const float* tts_bos = spec_emb.data();
        const float* tts_eos = spec_emb.data() + H;
        const float* tts_pad = spec_emb.data() + 2 * H;

        auto instr_emb = project_text_ids(instr_ids);
        auto role_emb  = project_text_ids(role_ids);
        auto codec_emb = lookup_codec(codec_ids);
        auto text_emb  = project_text_ids(text_ids);
        auto cpad_emb  = lookup_codec({cfg.codec_pad_id});

        // Assemble non-ICL prompt embeddings
        std::vector<float> prompt_emb;
        auto add_row_sum = [&](const float* a, const float* b) {
            size_t off = prompt_emb.size();
            prompt_emb.resize(off + size_t(H));
            for (int d = 0; d < H; ++d) prompt_emb[off + size_t(d)] = a[d] + b[d];
        };
        prompt_emb.insert(prompt_emb.end(), instr_emb.begin(), instr_emb.end());
        prompt_emb.insert(prompt_emb.end(), role_emb.begin(), role_emb.end());
        size_t n_codec = codec_ids.size();
        for (size_t r = 0; r + 2 < n_codec; ++r) add_row_sum(tts_pad, codec_emb.data() + r * size_t(H));
        add_row_sum(tts_bos, codec_emb.data() + (n_codec - 2) * size_t(H));
        for (size_t r = 0; r < text_ids.size(); ++r) add_row_sum(text_emb.data() + r * size_t(H), cpad_emb.data());
        add_row_sum(tts_eos, cpad_emb.data());
        add_row_sum(tts_pad, codec_emb.data() + (n_codec - 1) * size_t(H));

        int prompt_toks = int(prompt_emb.size()) / H;
        int max_f = std::clamp(max_frames > 0 ? max_frames : 360, 1, 2048);

        KvCache talker_kv, pred_kv;
        talker_kv.init(cfg.talker_layers, cfg.talker_kv_heads, cfg.talker_hd, prompt_toks + max_f + 4);
        pred_kv.init(cfg.pred_layers, cfg.pred_kv_heads, cfg.pred_hd, cfg.num_code_groups + 2);

        std::mt19937 rng(seed);
        std::vector<uint8_t> seen_first(size_t(cfg.talker_vocab), 0);
        std::vector<uint32_t> all_codes;
        all_codes.reserve(size_t(max_f) * size_t(cfg.num_code_groups));

        std::vector<float> cur_x = std::move(prompt_emb);
        int cur_rows = prompt_toks;
        int pos = 0;
        std::vector<float> t_norm, logits(size_t(cfg.talker_vocab));
        std::vector<float> proj_h(size_t(cfg.pred_hidden)), pred_norm, plogits(size_t(cfg.pred_vocab));
        std::vector<float> next_emb(static_cast<size_t>(H));

        for (int step = 0; step < max_f; ++step) {
            run_qwen_stack(talker_layers, talker_final_norm, H, cfg.talker_ffn,
                           cfg.talker_heads, cfg.talker_kv_heads, cfg.talker_hd,
                           cfg.talker_eps, cfg.talker_rope, cur_x.data(), cur_rows, pos, talker_kv, t_norm);
            pos += cur_rows;
            const float* last_h = t_norm.data() + size_t(cur_rows - 1) * H;
            linear_run(codec_head, last_h, 1, logits.data());
            uint32_t c0 = sample_codec_logits(logits.data(), cfg.talker_vocab, 0.9f, 50, rng,
                                              cfg.codec_eos_id, step >= 2, &seen_first, 1.05f);
            if (c0 == cfg.codec_eos_id) break;
            if (c0 < seen_first.size()) seen_first[c0] = 1;

            // Expand c0 -> 16 codes via 5-layer Code Predictor
            if (has_mtp_proj) {
                linear_run(mtp_proj, last_h, 1, proj_h.data());
            } else {
                std::copy_n(last_h, cfg.pred_hidden, proj_h.data());
            }
            auto project_code_emb = [&](const uint16_t* tbl, uint32_t code, float* dst) {
                std::vector<float> raw(static_cast<size_t>(H));
                for (int d = 0; d < H; ++d) raw[size_t(d)] = bf16_to_f32_scalar(tbl[size_t(code) * H + d]);
                if (has_mtp_proj) linear_run(mtp_proj, raw.data(), 1, dst);
                else std::copy_n(raw.data(), cfg.pred_hidden, dst);
            };

            std::vector<uint32_t> frame(size_t(cfg.num_code_groups), 0);
            frame[0] = c0;
            std::vector<float> px(size_t(2 * cfg.pred_hidden));
            std::copy_n(proj_h.data(), cfg.pred_hidden, px.data());
            project_code_emb(codec_emb_bf16.data(), c0, px.data() + cfg.pred_hidden);
            int p_rows = 2, p_pos = 0;
            for (int g = 0; g + 1 < cfg.num_code_groups; ++g) {
                run_qwen_stack(pred_layers, pred_final_norm, cfg.pred_hidden, cfg.pred_ffn,
                               cfg.pred_heads, cfg.pred_kv_heads, cfg.pred_hd,
                               cfg.pred_eps, cfg.pred_rope, px.data(), p_rows, p_pos, pred_kv, pred_norm);
                p_pos += p_rows;
                linear_run(pred_heads[size_t(g)], pred_norm.data() + size_t(p_rows - 1) * cfg.pred_hidden, 1, plogits.data());
                uint32_t cg = sample_codec_logits(plogits.data(), cfg.pred_vocab, 0.9f, 50, rng);
                frame[size_t(g + 1)] = cg;
                if (g + 2 < cfg.num_code_groups) {
                    p_rows = 1;
                    px.resize(size_t(cfg.pred_hidden));
                    project_code_emb(pred_embs[size_t(g)].data(), cg, px.data());
                }
            }
            all_codes.insert(all_codes.end(), frame.begin(), frame.end());

            // Next talker input = sum of all 16 frame codec embeddings + tts_pad
            for (int d = 0; d < H; ++d) {
                float s = bf16_to_f32_scalar(codec_emb_bf16[size_t(frame[0]) * H + d]);
                for (int g = 1; g < cfg.num_code_groups; ++g) {
                    s += bf16_to_f32_scalar(pred_embs[size_t(g - 1)][size_t(frame[size_t(g)]) * H + d]);
                }
                next_emb[size_t(d)] = s + tts_pad[d];
            }
            cur_x = next_emb;
            cur_rows = 1;
        }
        auto t1 = std::chrono::steady_clock::now();

        int n_frames = int(all_codes.size()) / cfg.num_code_groups;
        std::vector<float> samples = decode_codes(all_codes, n_frames);
        if (std::fabs(speed - 1.0f) >= 1e-3f) samples = resample_speed(samples, speed);
        auto t2 = std::chrono::steady_clock::now();

        out.samples = std::move(samples);
        out.sample_rate = cfg.sample_rate;
        out.frames = n_frames;
        out.talker_ms  = std::chrono::duration<double, std::milli>(t1 - t0).count();
        out.decoder_ms = std::chrono::duration<double, std::milli>(t2 - t1).count();
        return true;
    }
};

} // namespace halo::npu
