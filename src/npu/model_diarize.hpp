#pragma once
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <string>
#include <unordered_map>
#include <vector>

#include "npu_pool.hpp"
#include "safetensors.hpp"
#include "xdna_engine.hpp"

namespace halo::npu {

// ============================================================================
// Native C++20 Speaker Diarization Engine (ECAPA-TDNN VoxCeleb, Apache-2.0)
//
// Zero Python/PyTorch dependencies. Runs on Zen 5 AVX-512 (NpuThreadPool):
//  - 16 kHz mono float32 -> 80-bin HTK/SpeechBrain log-mel FBANK + sentence CMN
//  - SpeechBrain ECAPA-TDNN (kjarni-ai/ecapa-voxceleb model.safetensors):
//      * blocks.0: TDNN Conv1d(80 -> 1024, k=5, d=1)
//      * blocks.1..3: SE-Res2Net (C=1024, scale=8, k=3, d=2/3/4, SE=128)
//      * mfa: Conv1d(3072 -> 3072, k=1)
//      * asp: Attentive Statistics Pooling (9216 -> 128 -> 3072 -> 6144 + BN)
//      * fc: Linear(6144 -> 192) -> L2-normalized 192-d speaker embedding
//  - Adaptive Energy VAD + sliding-window speaker-change slicing
//  - Average-linkage cosine Agglomerative Hierarchical Clustering
// ============================================================================

struct DiarizeSegment {
    int         speaker_idx = 0;
    std::string speaker;          // "SPEAKER_00", "SPEAKER_01", ...
    double      start_sec = 0.0;
    double      end_sec   = 0.0;
    int         start_sample = 0;
    int         end_sample   = 0;
};

struct DiarizeOptions {
    int    num_speakers = 0;      // 0 = auto-detect via similarity threshold
    int    min_speakers = 1;
    int    max_speakers = 8;
    float  sim_threshold = 0.30f; // Average-linkage cosine similarity merge floor (ECAPA-TDNN VoxCeleb calibrated)
    double max_turn_sec  = 25.0;  // Split very long single-speaker turns for ASR
};

struct DiarizeResult {
    std::vector<DiarizeSegment> segments;
    std::vector<std::string>    speakers;
    double diarize_ms = 0.0;
    bool   used_neural_embeddings = false;
};

struct EcapaTdnnModel {
    static constexpr int SR        = 16000;
    static constexpr int N_FFT     = 400;
    static constexpr int HOP_LEN   = 160;
    static constexpr int N_MELS    = 80;
    static constexpr int N_FREQ    = N_FFT / 2 + 1; // 201
    static constexpr int C_HIDDEN  = 1024;
    static constexpr int SCALE     = 8;
    static constexpr int SUB_CH    = C_HIDDEN / SCALE; // 128
    static constexpr int SE_CH     = 128;
    static constexpr int MFA_CH    = 3072;
    static constexpr int ASP_CH    = 128;
    static constexpr int EMB_DIM   = 192;

    bool loaded = false;
    std::string model_label = "ecapa-tdnn-diarize";

    // Precomputed Hamming-windowed DFT + 80-bin SpeechBrain/HTK mel filterbank
    std::vector<float> dft_cos;     // [N_FREQ * N_FFT]
    std::vector<float> dft_sin;     // [N_FREQ * N_FFT]
    std::vector<float> mel_filters; // [N_MELS * N_FREQ]

    // BatchNorm1d affine parameters precomputed at load: y = x * scale + shift
    struct BnAffine {
        int C = 0;
        std::vector<float> scale;
        std::vector<float> shift;
    };

    // Conv1d stored in [Cout, K * Cin] layout (k outer, cin inner) for contiguous SIMD dot
    struct Conv1dLayer {
        int Cout = 0, Cin = 0, K = 1, dil = 1;
        std::vector<float> w; // [Cout, K * Cin]
        std::vector<float> b; // [Cout]
    };

    struct TdnnBlock {
        Conv1dLayer conv;
        BnAffine    bn;
    };

    struct SeRes2NetBlock {
        TdnnBlock tdnn1;                    // 1024 -> 1024, k=1
        TdnnBlock res2net[SCALE - 1];       // 7 blocks: 128 -> 128, k=3, dil=2/3/4
        TdnnBlock tdnn2;                    // 1024 -> 1024, k=1
        Conv1dLayer se_conv1;               // 1024 -> 128, k=1
        Conv1dLayer se_conv2;               // 128 -> 1024, k=1
    };

    TdnnBlock      block0;                  // 80 -> 1024, k=5, d=1
    SeRes2NetBlock se_blocks[3];            // dil = 2, 3, 4
    TdnnBlock      mfa;                     // 3072 -> 3072, k=1
    TdnnBlock      asp_tdnn;                // 9216 -> 128, k=1
    Conv1dLayer    asp_conv;                // 128 -> 3072, k=1
    BnAffine       asp_bn;                  // 6144
    Conv1dLayer    fc;                      // 6144 -> 192, k=1

    static inline float hz_to_mel_htk(double hz) {
        return float(2595.0 * std::log10(1.0 + hz / 700.0));
    }
    static inline double mel_to_hz_htk(double mel) {
        return 700.0 * (std::pow(10.0, mel / 2595.0) - 1.0);
    }

    void init_tables() {
        constexpr double PI = 3.14159265358979323846;
        // Hamming window (matches SpeechBrain Fbank default)
        std::vector<float> win(N_FFT);
        for (int n = 0; n < N_FFT; ++n) {
            win[size_t(n)] = float(0.54 - 0.46 * std::cos(2.0 * PI * double(n) / double(N_FFT)));
        }
        dft_cos.resize(size_t(N_FREQ) * N_FFT);
        dft_sin.resize(size_t(N_FREQ) * N_FFT);
        for (int k = 0; k < N_FREQ; ++k) {
            for (int n = 0; n < N_FFT; ++n) {
                double ang = 2.0 * PI * double(k) * double(n) / double(N_FFT);
                dft_cos[size_t(k) * N_FFT + n] = float(std::cos(ang) * win[size_t(n)]);
                dft_sin[size_t(k) * N_FFT + n] = float(-std::sin(ang) * win[size_t(n)]);
            }
        }
        // 80-bin HTK triangular Mel filterbank (0..8000 Hz)
        mel_filters.assign(size_t(N_MELS) * N_FREQ, 0.0f);
        double m_min = hz_to_mel_htk(0.0);
        double m_max = hz_to_mel_htk(double(SR) * 0.5);
        std::vector<double> f_pts(N_MELS + 2);
        for (int i = 0; i < N_MELS + 2; ++i) {
            double m = m_min + (m_max - m_min) * double(i) / double(N_MELS + 1);
            f_pts[size_t(i)] = mel_to_hz_htk(m);
        }
        for (int m = 0; m < N_MELS; ++m) {
            double fl = f_pts[size_t(m)];
            double fm = f_pts[size_t(m + 1)];
            double fr = f_pts[size_t(m + 2)];
            for (int k = 0; k < N_FREQ; ++k) {
                double fk = double(k) * double(SR) / double(N_FFT);
                double lo = (fm > fl) ? (fk - fl) / (fm - fl) : 0.0;
                double hi = (fr > fm) ? (fr - fk) / (fr - fm) : 0.0;
                mel_filters[size_t(m) * N_FREQ + k] = float(std::max(0.0, std::min(lo, hi)));
            }
        }
    }

    static bool load_bn(const SafetensorsArchive& st, const std::string& prefix, BnAffine& out, int C) {
        std::vector<float> w, b, mean, var;
        if (!st.read_f32(prefix + ".weight", w) ||
            !st.read_f32(prefix + ".bias", b) ||
            !st.read_f32(prefix + ".running_mean", mean) ||
            !st.read_f32(prefix + ".running_var", var)) {
            fprintf(stderr, "[helios-diarize] Missing BN tensors for %s\n", prefix.c_str());
            return false;
        }
        if (int(w.size()) != C || int(b.size()) != C || int(mean.size()) != C || int(var.size()) != C) {
            fprintf(stderr, "[helios-diarize] BN size mismatch for %s (expected %d)\n", prefix.c_str(), C);
            return false;
        }
        out.C = C;
        out.scale.resize(size_t(C));
        out.shift.resize(size_t(C));
        for (int i = 0; i < C; ++i) {
            float sc = w[size_t(i)] / std::sqrt(var[size_t(i)] + 1e-5f);
            out.scale[size_t(i)] = sc;
            out.shift[size_t(i)] = b[size_t(i)] - mean[size_t(i)] * sc;
        }
        return true;
    }

    static bool load_conv1d(const SafetensorsArchive& st, const std::string& prefix,
                            Conv1dLayer& out, int Cout, int Cin, int K, int dil) {
        std::vector<float> raw_w, b;
        if (!st.read_f32(prefix + ".weight", raw_w) || !st.read_f32(prefix + ".bias", b)) {
            fprintf(stderr, "[helios-diarize] Missing Conv1d tensors for %s\n", prefix.c_str());
            return false;
        }
        if (int(raw_w.size()) != Cout * Cin * K || int(b.size()) != Cout) {
            fprintf(stderr, "[helios-diarize] Conv1d size mismatch for %s (got %zu, expected %d*%d*%d)\n",
                    prefix.c_str(), raw_w.size(), Cout, Cin, K);
            return false;
        }
        out.Cout = Cout;
        out.Cin  = Cin;
        out.K    = K;
        out.dil  = dil;
        out.b    = std::move(b);
        // Transpose [Cout, Cin, K] -> [Cout, K, Cin] for contiguous SIMD dot across Cin
        out.w.resize(size_t(Cout) * K * Cin);
        for (int oc = 0; oc < Cout; ++oc) {
            for (int k = 0; k < K; ++k) {
                for (int ic = 0; ic < Cin; ++ic) {
                    out.w[(size_t(oc) * K + k) * Cin + ic] = raw_w[(size_t(oc) * Cin + ic) * K + k];
                }
            }
        }
        return true;
    }

    static bool load_tdnn(const SafetensorsArchive& st, const std::string& prefix,
                          TdnnBlock& out, int Cout, int Cin, int K, int dil) {
        return load_conv1d(st, prefix + ".conv.conv", out.conv, Cout, Cin, K, dil) &&
               load_bn(st, prefix + ".norm.norm", out.bn, Cout);
    }

    bool load_dir(const std::string& model_dir) {
        auto t0 = std::chrono::steady_clock::now();
        init_tables();

        SafetensorsArchive st;
        if (!st.load_path(model_dir)) {
            fprintf(stderr, "[helios-diarize] Failed to load safetensors from %s\n", model_dir.c_str());
            return false;
        }

        if (!load_tdnn(st, "blocks.0", block0, C_HIDDEN, N_MELS, 5, 1)) return false;

        const int dils[3] = {2, 3, 4};
        for (int bi = 0; bi < 3; ++bi) {
            std::string bp = "blocks." + std::to_string(bi + 1);
            auto& sb = se_blocks[bi];
            if (!load_tdnn(st, bp + ".tdnn1", sb.tdnn1, C_HIDDEN, C_HIDDEN, 1, 1)) return false;
            for (int ri = 0; ri < SCALE - 1; ++ri) {
                std::string rp = bp + ".res2net_block.blocks." + std::to_string(ri);
                if (!load_tdnn(st, rp, sb.res2net[ri], SUB_CH, SUB_CH, 3, dils[bi])) return false;
            }
            if (!load_tdnn(st, bp + ".tdnn2", sb.tdnn2, C_HIDDEN, C_HIDDEN, 1, 1)) return false;
            if (!load_conv1d(st, bp + ".se_block.conv1.conv", sb.se_conv1, SE_CH, C_HIDDEN, 1, 1)) return false;
            if (!load_conv1d(st, bp + ".se_block.conv2.conv", sb.se_conv2, C_HIDDEN, SE_CH, 1, 1)) return false;
        }

        if (!load_tdnn(st, "mfa", mfa, MFA_CH, MFA_CH, 1, 1)) return false;
        if (!load_tdnn(st, "asp.tdnn", asp_tdnn, ASP_CH, MFA_CH * 3, 1, 1)) return false;
        if (!load_conv1d(st, "asp.conv.conv", asp_conv, MFA_CH, ASP_CH, 1, 1)) return false;
        if (!load_bn(st, "asp_bn.norm", asp_bn, MFA_CH * 2)) return false;
        if (!load_conv1d(st, "fc.conv", fc, EMB_DIM, MFA_CH * 2, 1, 1)) return false;

        loaded = true;
        double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        fprintf(stderr, "[helios-diarize] Loaded ECAPA-TDNN VoxCeleb (C=%d, emb=%d) in %.1f ms\n",
                C_HIDDEN, EMB_DIM, ms);
        return true;
    }

    // ---- SpeechBrain 80-bin Log-Mel FBANK + Utterance Mean Normalization [T, 80] ----
    int compute_fbank(const float* wav, int n_samples, std::vector<float>& out_tc) const {
        if (n_samples < HOP_LEN) return 0;
        const int pad = N_FFT / 2;
        const int T = n_samples / HOP_LEN;
        if (T <= 0) return 0;

        auto reflect_idx = [&](int idx) -> int {
            if (n_samples <= 1) return 0;
            while (idx < 0 || idx >= n_samples) {
                if (idx < 0) idx = -idx;
                if (idx >= n_samples) idx = 2 * n_samples - 2 - idx;
            }
            return idx;
        };
        std::vector<float> padded(size_t(n_samples + 2 * pad), 0.0f);
        for (int i = 0; i < pad; ++i) padded[size_t(i)] = wav[reflect_idx(i - pad)];
        std::memcpy(padded.data() + pad, wav, size_t(n_samples) * sizeof(float));
        for (int i = 0; i < pad; ++i) padded[size_t(pad + n_samples + i)] = wav[reflect_idx(n_samples + i)];

        out_tc.assign(size_t(T) * N_MELS, 0.0f);
        NpuThreadPool::global().parallel_for(T, [&](int t0, int t1) {
            std::vector<float> mag2(N_FREQ);
            for (int t = t0; t < t1; ++t) {
                const float* seg = padded.data() + size_t(t) * HOP_LEN;
                for (int k = 0; k < N_FREQ; ++k) {
                    float re = dot_f32_simd(seg, dft_cos.data() + size_t(k) * N_FFT, N_FFT);
                    float im = dot_f32_simd(seg, dft_sin.data() + size_t(k) * N_FFT, N_FFT);
                    mag2[size_t(k)] = re * re + im * im;
                }
                float* dst = out_tc.data() + size_t(t) * N_MELS;
                for (int m = 0; m < N_MELS; ++m) {
                    float e = dot_f32_simd(mel_filters.data() + size_t(m) * N_FREQ, mag2.data(), N_FREQ);
                    dst[m] = 10.0f * std::log10(std::max(e, 1e-10f));
                }
            }
        });

        // Utterance-level mean normalization per mel bin (SpeechBrain norm_type="sentence", std_norm=False)
        std::vector<double> mean(N_MELS, 0.0);
        for (int t = 0; t < T; ++t) {
            const float* row = out_tc.data() + size_t(t) * N_MELS;
            for (int m = 0; m < N_MELS; ++m) mean[size_t(m)] += row[m];
        }
        for (int m = 0; m < N_MELS; ++m) mean[size_t(m)] /= double(T);
        for (int t = 0; t < T; ++t) {
            float* row = out_tc.data() + size_t(t) * N_MELS;
            for (int m = 0; m < N_MELS; ++m) row[m] -= float(mean[size_t(m)]);
        }
        return T;
    }

    static inline int reflect_t(int idx, int T) {
        if (T <= 1) return 0;
        while (idx < 0 || idx >= T) {
            if (idx < 0) idx = -idx;
            if (idx >= T) idx = 2 * T - 2 - idx;
        }
        return idx;
    }

    // Run Conv1d on [T, Cin] -> [T, Cout] with reflect padding (and optional ReLU + BN)
    static void run_conv1d_tc(const Conv1dLayer& L, const BnAffine* bn, bool apply_relu,
                              const float* in_tc, int T, float* out_tc) {
        const int Cin = L.Cin;
        const int Cout = L.Cout;
        const int K = L.K;
        const int dil = L.dil;
        const int half = K / 2;
        const int KCin = K * Cin;

        NpuThreadPool::global().parallel_for(T, [&](int t0, int t1) {
            std::vector<float> patch;
            if (K > 1) patch.resize(size_t(KCin));
            for (int t = t0; t < t1; ++t) {
                const float* src = nullptr;
                if (K == 1) {
                    src = in_tc + size_t(t) * Cin;
                } else {
                    for (int k = 0; k < K; ++k) {
                        int it = reflect_t(t + (k - half) * dil, T);
                        std::memcpy(patch.data() + size_t(k) * Cin, in_tc + size_t(it) * Cin, size_t(Cin) * sizeof(float));
                    }
                    src = patch.data();
                }
                float* dst = out_tc + size_t(t) * Cout;
                for (int oc = 0; oc < Cout; ++oc) {
                    float v = L.b[size_t(oc)] + dot_f32_simd(src, L.w.data() + size_t(oc) * KCin, KCin);
                    if (apply_relu && v < 0.0f) v = 0.0f;
                    if (bn) v = v * bn->scale[size_t(oc)] + bn->shift[size_t(oc)];
                    dst[oc] = v;
                }
            }
        });
    }

    static void run_tdnn_tc(const TdnnBlock& tb, const float* in_tc, int T, float* out_tc) {
        run_conv1d_tc(tb.conv, &tb.bn, true, in_tc, T, out_tc);
    }

    // ---- Extract 192-d L2-normalized Speaker Embedding from 16 kHz Mono Float32 PCM ----
    std::vector<float> extract_embedding(const float* wav, int n_samples) const {
        std::vector<float> fbank;
        int T = compute_fbank(wav, n_samples, fbank);
        if (T < 3) return std::vector<float>(EMB_DIM, 0.0f);

        if (!loaded) {
            return extract_fallback_embedding(fbank, T);
        }

        // 1. block0: [T, 80] -> [T, 1024]
        std::vector<float> x0(size_t(T) * C_HIDDEN);
        run_tdnn_tc(block0, fbank.data(), T, x0.data());

        // 2. Three SE-Res2Net blocks
        std::vector<float> b_out[3];
        const float* cur_in = x0.data();
        std::vector<float> h1(size_t(T) * C_HIDDEN);
        std::vector<float> h2(size_t(T) * C_HIDDEN);
        std::vector<float> h3(size_t(T) * C_HIDDEN);
        std::vector<float> chunk_in(size_t(T) * SUB_CH);
        std::vector<float> chunk_out(size_t(T) * SUB_CH);

        for (int bi = 0; bi < 3; ++bi) {
            const auto& sb = se_blocks[bi];
            // tdnn1: [T, 1024] -> [T, 1024]
            run_tdnn_tc(sb.tdnn1, cur_in, T, h1.data());

            // Res2Net (scale=8, chunk=128): chunk 0 identity, chunks 1..7 dilated conv
            for (int t = 0; t < T; ++t) {
                std::memcpy(h2.data() + size_t(t) * C_HIDDEN, h1.data() + size_t(t) * C_HIDDEN, SUB_CH * sizeof(float));
            }
            for (int s = 1; s < SCALE; ++s) {
                const int coff = s * SUB_CH;
                if (s == 1) {
                    for (int t = 0; t < T; ++t) {
                        std::memcpy(chunk_in.data() + size_t(t) * SUB_CH,
                                    h1.data() + size_t(t) * C_HIDDEN + coff, SUB_CH * sizeof(float));
                    }
                } else {
                    for (int t = 0; t < T; ++t) {
                        const float* xs = h1.data() + size_t(t) * C_HIDDEN + coff;
                        const float* prev = chunk_out.data() + size_t(t) * SUB_CH;
                        float* dst = chunk_in.data() + size_t(t) * SUB_CH;
                        for (int c = 0; c < SUB_CH; ++c) dst[c] = xs[c] + prev[c];
                    }
                }
                run_tdnn_tc(sb.res2net[s - 1], chunk_in.data(), T, chunk_out.data());
                for (int t = 0; t < T; ++t) {
                    std::memcpy(h2.data() + size_t(t) * C_HIDDEN + coff,
                                chunk_out.data() + size_t(t) * SUB_CH, SUB_CH * sizeof(float));
                }
            }

            // tdnn2: [T, 1024] -> [T, 1024]
            run_tdnn_tc(sb.tdnn2, h2.data(), T, h3.data());

            // SE block: global mean [1024] -> conv1(ReLU) -> conv2(Sigmoid) -> scale
            std::vector<float> s_mean(C_HIDDEN, 0.0f);
            for (int t = 0; t < T; ++t) {
                const float* row = h3.data() + size_t(t) * C_HIDDEN;
                for (int c = 0; c < C_HIDDEN; ++c) s_mean[size_t(c)] += row[c];
            }
            float invT = 1.0f / float(T);
            for (float& v : s_mean) v *= invT;

            std::vector<float> se1(SE_CH);
            for (int oc = 0; oc < SE_CH; ++oc) {
                float v = sb.se_conv1.b[size_t(oc)] + dot_f32_simd(s_mean.data(), sb.se_conv1.w.data() + size_t(oc) * C_HIDDEN, C_HIDDEN);
                se1[size_t(oc)] = (v > 0.0f) ? v : 0.0f;
            }
            std::vector<float> se2(C_HIDDEN);
            for (int oc = 0; oc < C_HIDDEN; ++oc) {
                float v = sb.se_conv2.b[size_t(oc)] + dot_f32_simd(se1.data(), sb.se_conv2.w.data() + size_t(oc) * SE_CH, SE_CH);
                se2[size_t(oc)] = 1.0f / (1.0f + std::exp(-v));
            }

            b_out[bi].resize(size_t(T) * C_HIDDEN);
            for (int t = 0; t < T; ++t) {
                const float* xr = h3.data() + size_t(t) * C_HIDDEN;
                const float* rr = cur_in + size_t(t) * C_HIDDEN;
                float* dst = b_out[bi].data() + size_t(t) * C_HIDDEN;
                for (int c = 0; c < C_HIDDEN; ++c) dst[c] = xr[c] * se2[size_t(c)] + rr[c];
            }
            cur_in = b_out[bi].data();
        }

        // 3. MFA: concat [b_out[0], b_out[1], b_out[2]] -> [T, 3072] -> TDNN
        std::vector<float> mfa_in(size_t(T) * MFA_CH);
        for (int t = 0; t < T; ++t) {
            float* dst = mfa_in.data() + size_t(t) * MFA_CH;
            std::memcpy(dst + 0 * C_HIDDEN, b_out[0].data() + size_t(t) * C_HIDDEN, C_HIDDEN * sizeof(float));
            std::memcpy(dst + 1 * C_HIDDEN, b_out[1].data() + size_t(t) * C_HIDDEN, C_HIDDEN * sizeof(float));
            std::memcpy(dst + 2 * C_HIDDEN, b_out[2].data() + size_t(t) * C_HIDDEN, C_HIDDEN * sizeof(float));
        }
        std::vector<float> mfa_out(size_t(T) * MFA_CH);
        run_tdnn_tc(mfa, mfa_in.data(), T, mfa_out.data());

        // 4. Attentive Statistics Pooling (ASP)
        std::vector<float> g_mean(MFA_CH, 0.0f), g_std(MFA_CH, 0.0f);
        float invT = 1.0f / float(T);
        for (int t = 0; t < T; ++t) {
            const float* r = mfa_out.data() + size_t(t) * MFA_CH;
            for (int c = 0; c < MFA_CH; ++c) g_mean[size_t(c)] += r[c];
        }
        for (int c = 0; c < MFA_CH; ++c) g_mean[size_t(c)] *= invT;
        for (int t = 0; t < T; ++t) {
            const float* r = mfa_out.data() + size_t(t) * MFA_CH;
            for (int c = 0; c < MFA_CH; ++c) {
                float d = r[c] - g_mean[size_t(c)];
                g_std[size_t(c)] += d * d;
            }
        }
        for (int c = 0; c < MFA_CH; ++c) g_std[size_t(c)] = std::sqrt(std::max(g_std[size_t(c)] * invT, 1e-12f));

        std::vector<float> asp_in(size_t(T) * (MFA_CH * 3));
        for (int t = 0; t < T; ++t) {
            float* dst = asp_in.data() + size_t(t) * (MFA_CH * 3);
            std::memcpy(dst + 0 * MFA_CH, mfa_out.data() + size_t(t) * MFA_CH, MFA_CH * sizeof(float));
            std::memcpy(dst + 1 * MFA_CH, g_mean.data(), MFA_CH * sizeof(float));
            std::memcpy(dst + 2 * MFA_CH, g_std.data(),  MFA_CH * sizeof(float));
        }
        std::vector<float> asp_h(size_t(T) * ASP_CH);
        run_tdnn_tc(asp_tdnn, asp_in.data(), T, asp_h.data());
        for (float& v : asp_h) v = std::tanh(v);

        std::vector<float> attn_logits(size_t(T) * MFA_CH);
        run_conv1d_tc(asp_conv, nullptr, false, asp_h.data(), T, attn_logits.data());

        // Softmax across time per channel + weighted mean & weighted std -> [6144]
        std::vector<float> pooled(MFA_CH * 2, 0.0f);
        NpuThreadPool::global().parallel_for(MFA_CH, [&](int c0, int c1) {
            std::vector<float> w(static_cast<size_t>(T));
            for (int c = c0; c < c1; ++c) {
                float mx = -1e30f;
                for (int t = 0; t < T; ++t) mx = std::max(mx, attn_logits[size_t(t) * MFA_CH + c]);
                float sum = 0.0f;
                for (int t = 0; t < T; ++t) {
                    float e = std::exp(attn_logits[size_t(t) * MFA_CH + c] - mx);
                    w[size_t(t)] = e;
                    sum += e;
                }
                float inv = 1.0f / std::max(sum, 1e-12f);
                float mu = 0.0f;
                for (int t = 0; t < T; ++t) {
                    w[size_t(t)] *= inv;
                    mu += w[size_t(t)] * mfa_out[size_t(t) * MFA_CH + c];
                }
                float var = 0.0f;
                for (int t = 0; t < T; ++t) {
                    float d = mfa_out[size_t(t) * MFA_CH + c] - mu;
                    var += w[size_t(t)] * d * d;
                }
                pooled[size_t(c)]          = mu;
                pooled[size_t(MFA_CH + c)] = std::sqrt(std::max(var, 1e-12f));
            }
        });

        // asp_bn -> fc -> L2 normalize
        for (int i = 0; i < MFA_CH * 2; ++i) {
            pooled[size_t(i)] = pooled[size_t(i)] * asp_bn.scale[size_t(i)] + asp_bn.shift[size_t(i)];
        }
        std::vector<float> emb(EMB_DIM, 0.0f);
        for (int oc = 0; oc < EMB_DIM; ++oc) {
            emb[size_t(oc)] = fc.b[size_t(oc)] + dot_f32_simd(pooled.data(), fc.w.data() + size_t(oc) * (MFA_CH * 2), MFA_CH * 2);
        }
        l2_normalize(emb);
        return emb;
    }

    // Lightweight spectral-statistics fallback (80 mean + 80 std + 32 delta = 192d) when weights aren't present
    static std::vector<float> extract_fallback_embedding(const std::vector<float>& fbank, int T) {
        std::vector<float> emb(EMB_DIM, 0.0f);
        if (T <= 0) return emb;
        // Raw spectral profile (mean + std across mel bins + temporal modulation)
        std::vector<float> mean(N_MELS, 0.0f), sd(N_MELS, 0.0f);
        for (int t = 0; t < T; ++t) {
            const float* r = fbank.data() + size_t(t) * N_MELS;
            for (int m = 0; m < N_MELS; ++m) mean[size_t(m)] += r[m];
        }
        for (int m = 0; m < N_MELS; ++m) mean[size_t(m)] /= float(T);
        for (int t = 0; t < T; ++t) {
            const float* r = fbank.data() + size_t(t) * N_MELS;
            for (int m = 0; m < N_MELS; ++m) {
                float d = r[m] - mean[size_t(m)];
                sd[size_t(m)] += d * d;
            }
        }
        for (int m = 0; m < N_MELS; ++m) {
            emb[size_t(m)]          = mean[size_t(m)];
            emb[size_t(N_MELS + m)] = std::sqrt(sd[size_t(m)] / float(T) + 1e-6f);
        }
        for (int m = 0; m < 32; ++m) {
            int b = (m * N_MELS) / 32;
            float acc = 0.0f;
            for (int t = 1; t < T; ++t) {
                acc += std::abs(fbank[size_t(t) * N_MELS + b] - fbank[size_t(t - 1) * N_MELS + b]);
            }
            emb[size_t(160 + m)] = (T > 1) ? acc / float(T - 1) : 0.0f;
        }
        l2_normalize(emb);
        return emb;
    }

    static void l2_normalize(std::vector<float>& v) {
        float ss = dot_f32_simd(v.data(), v.data(), int(v.size()));
        float inv = (ss > 1e-12f) ? (1.0f / std::sqrt(ss)) : 0.0f;
        for (float& x : v) x *= inv;
    }

    static float cosine_sim(const std::vector<float>& a, const std::vector<float>& b) {
        if (a.size() != b.size() || a.empty()) return 0.0f;
        return dot_f32_simd(a.data(), b.data(), int(a.size()));
    }

    // ---- Adaptive Energy VAD + Sliding Window Speech Segmentation ----
    struct SpeechSpan {
        int start_sample = 0;
        int end_sample   = 0;
    };

    static std::vector<SpeechSpan> detect_speech_spans(const float* pcm, int n_samples) {
        std::vector<SpeechSpan> spans;
        if (n_samples <= 0) return spans;
        const int frame_len = SR / 50; // 20 ms = 320 samples
        const int n_frames = n_samples / frame_len;
        if (n_frames <= 0) {
            spans.push_back({0, n_samples});
            return spans;
        }

        std::vector<float> rms(static_cast<size_t>(n_frames), 0.0f);
        for (int f = 0; f < n_frames; ++f) {
            const float* p = pcm + size_t(f) * frame_len;
            float e = dot_f32_simd(p, p, frame_len) / float(frame_len);
            rms[size_t(f)] = std::sqrt(e);
        }

        std::vector<float> sorted = rms;
        std::sort(sorted.begin(), sorted.end());
        float noise_floor = sorted[size_t(n_frames * 0.15)];
        float peak_rms    = sorted[size_t(n_frames * 0.95)];
        float thresh      = std::max(0.006f, std::min(peak_rms * 0.25f, noise_floor * 3.0f + 0.004f));

        // Frame-level speech detection with 160ms hangover
        std::vector<bool> speech(size_t(n_frames), false);
        int hangover = 0;
        for (int f = 0; f < n_frames; ++f) {
            if (rms[size_t(f)] >= thresh) {
                speech[size_t(f)] = true;
                hangover = 8; // 160ms
            } else if (hangover > 0) {
                speech[size_t(f)] = true;
                hangover--;
            }
        }
        // Lead-in padding of 60ms (3 frames)
        for (int f = 1; f < n_frames; ++f) {
            if (speech[size_t(f)] && !speech[size_t(f - 1)]) {
                for (int k = std::max(0, f - 3); k < f; ++k) speech[size_t(k)] = true;
            }
        }

        // Extract raw spans
        int cur_start = -1;
        for (int f = 0; f < n_frames; ++f) {
            if (speech[size_t(f)] && cur_start < 0) cur_start = f;
            else if (!speech[size_t(f)] && cur_start >= 0) {
                spans.push_back({cur_start * frame_len, f * frame_len});
                cur_start = -1;
            }
        }
        if (cur_start >= 0) spans.push_back({cur_start * frame_len, n_samples});

        // Merge tiny silence gaps (< 180ms; combined with hangover+lead-in, splits turns separated by >= 400ms)
        std::vector<SpeechSpan> merged;
        for (const auto& sp : spans) {
            if (!merged.empty() && (sp.start_sample - merged.back().end_sample) < int(0.18 * SR)) {
                merged.back().end_sample = sp.end_sample;
            } else {
                merged.push_back(sp);
            }
        }
        std::vector<SpeechSpan> clean;
        for (const auto& sp : merged) {
            if (sp.end_sample - sp.start_sample >= int(0.22 * SR)) clean.push_back(sp);
        }
        if (clean.empty()) clean.push_back({0, n_samples});
        return clean;
    }

    // ---- Average-Linkage Agglomerative Hierarchical Clustering on L2-normalized Embeddings ----
    static std::vector<int> cluster_embeddings(const std::vector<std::vector<float>>& embs,
                                               const DiarizeOptions& opts) {
        const int N = int(embs.size());
        if (N == 0) return {};
        if (N == 1) return {0};

        // Precompute pairwise cosine similarity matrix
        std::vector<float> sim_mat(size_t(N) * N, 0.0f);
        for (int i = 0; i < N; ++i) {
            sim_mat[size_t(i) * N + i] = 1.0f;
            for (int j = i + 1; j < N; ++j) {
                float s = cosine_sim(embs[size_t(i)], embs[size_t(j)]);
                sim_mat[size_t(i) * N + j] = s;
                sim_mat[size_t(j) * N + i] = s;
            }
        }

        std::vector<std::vector<int>> clusters(static_cast<size_t>(N));
        for (int i = 0; i < N; ++i) clusters[size_t(i)].push_back(i);

        int target_k = (opts.num_speakers > 0) ? std::max(1, std::min(N, opts.num_speakers)) : 0;
        int min_k    = (target_k > 0) ? target_k : std::max(1, std::min(N, opts.min_speakers));
        int max_k    = (target_k > 0) ? target_k : std::max(min_k, std::min(N, opts.max_speakers));

        while (int(clusters.size()) > min_k) {
            int best_a = -1, best_b = -1;
            float best_sim = -2.0f;
            const int C = int(clusters.size());
            for (int a = 0; a < C; ++a) {
                for (int b = a + 1; b < C; ++b) {
                    // Average linkage cosine similarity
                    double sum = 0.0;
                    for (int ia : clusters[size_t(a)]) {
                        for (int ib : clusters[size_t(b)]) {
                            sum += sim_mat[size_t(ia) * N + ib];
                        }
                    }
                    float avg = float(sum / double(clusters[size_t(a)].size() * clusters[size_t(b)].size()));
                    if (avg > best_sim) {
                        best_sim = avg;
                        best_a = a;
                        best_b = b;
                    }
                }
            }
            if (best_a < 0) break;
            // Stop if auto-detect mode, already within max_k, and similarity is below threshold
            if (target_k == 0 && int(clusters.size()) <= max_k && best_sim < opts.sim_threshold) {
                break;
            }
            clusters[size_t(best_a)].insert(clusters[size_t(best_a)].end(),
                                            clusters[size_t(best_b)].begin(),
                                            clusters[size_t(best_b)].end());
            clusters.erase(clusters.begin() + best_b);
        }

        // Assign deterministic IDs in order of first temporal appearance
        std::vector<int> raw_label(static_cast<size_t>(N), 0);
        for (int c = 0; c < int(clusters.size()); ++c) {
            for (int idx : clusters[size_t(c)]) raw_label[size_t(idx)] = c;
        }
        std::unordered_map<int, int> remap;
        std::vector<int> out(static_cast<size_t>(N), 0);
        int next_id = 0;
        for (int i = 0; i < N; ++i) {
            auto it = remap.find(raw_label[size_t(i)]);
            if (it == remap.end()) {
                remap[raw_label[size_t(i)]] = next_id;
                out[size_t(i)] = next_id++;
            } else {
                out[size_t(i)] = it->second;
            }
        }
        return out;
    }

    // ---- End-to-End Diarization on 16 kHz Mono Float32 PCM ----
    DiarizeResult diarize_pcm16k(const float* pcm, int n_samples, const DiarizeOptions& opts = {}) const {
        auto t0 = std::chrono::steady_clock::now();
        DiarizeResult res;
        res.used_neural_embeddings = loaded;
        if (n_samples <= 0) return res;

        auto spans = detect_speech_spans(pcm, n_samples);

        // Slice long uninterrupted spans (> 3.2s) into 2.0s windows so speaker changes mid-turn are caught
        struct WinChunk {
            int span_idx = 0;
            int start_s  = 0;
            int end_s    = 0;
        };
        std::vector<WinChunk> chunks;
        const int max_single = int(3.2 * SR);
        const int win_len    = int(2.0 * SR);
        for (int si = 0; si < int(spans.size()); ++si) {
            int s0 = spans[size_t(si)].start_sample;
            int s1 = spans[size_t(si)].end_sample;
            if (s1 - s0 <= max_single) {
                chunks.push_back({si, s0, s1});
            } else {
                for (int p = s0; p < s1; p += win_len) {
                    int e = std::min(s1, p + win_len);
                    // Avoid tiny trailing tail (< 0.8s) by merging with previous chunk
                    if (e - p < int(0.8 * SR) && !chunks.empty() && chunks.back().span_idx == si) {
                        chunks.back().end_s = e;
                    } else {
                        chunks.push_back({si, p, e});
                    }
                }
            }
        }

        // Extract speaker embeddings for each chunk
        std::vector<std::vector<float>> embs(chunks.size());
        for (size_t i = 0; i < chunks.size(); ++i) {
            // Pad very short chunks (< 0.8s) slightly with neighboring context for stable embedding
            int c0 = chunks[i].start_s;
            int c1 = chunks[i].end_s;
            if (c1 - c0 < int(0.8 * SR)) {
                int need = (int(0.8 * SR) - (c1 - c0)) / 2;
                c0 = std::max(0, c0 - need);
                c1 = std::min(n_samples, c1 + need);
            }
            embs[i] = extract_embedding(pcm + c0, c1 - c0);
        }

        // Cluster embeddings into speakers
        std::vector<int> labels = cluster_embeddings(embs, opts);

        // Median smooth isolated 1-chunk speaker flickers inside the same uninterrupted speech span
        if (labels.size() >= 3) {
            std::vector<int> smoothed = labels;
            for (size_t i = 1; i + 1 < labels.size(); ++i) {
                if (chunks[i - 1].span_idx == chunks[i].span_idx &&
                    chunks[i + 1].span_idx == chunks[i].span_idx &&
                    labels[i - 1] == labels[i + 1] &&
                    labels[i] != labels[i - 1]) {
                    smoothed[i] = labels[i - 1];
                }
            }
            labels = std::move(smoothed);
        }

        // Re-compact speaker IDs densely (0, 1, 2, ...) in order of first appearance after smoothing
        {
            std::unordered_map<int, int> dense_map;
            int next_spk = 0;
            for (int& lbl : labels) {
                auto it = dense_map.find(lbl);
                if (it == dense_map.end()) {
                    dense_map[lbl] = next_spk;
                    lbl = next_spk++;
                } else {
                    lbl = it->second;
                }
            }
        }

        // Merge consecutive chunks belonging to the same speaker (up to opts.max_turn_sec)
        const int max_turn_samples = int(opts.max_turn_sec * SR);
        std::unordered_map<int, std::string> spk_names;
        for (size_t i = 0; i < chunks.size(); ++i) {
            int spk = labels[i];
            if (!res.segments.empty() &&
                res.segments.back().speaker_idx == spk &&
                (chunks[i].end_s - res.segments.back().start_sample) <= max_turn_samples &&
                (chunks[i].start_s - res.segments.back().end_sample) <= int(1.2 * SR)) {
                res.segments.back().end_sample = chunks[i].end_s;
                res.segments.back().end_sec    = double(chunks[i].end_s) / double(SR);
            } else {
                DiarizeSegment seg;
                seg.speaker_idx  = spk;
                char nb[32];
                std::snprintf(nb, sizeof(nb), "SPEAKER_%02d", spk);
                seg.speaker      = nb;
                seg.start_sample = chunks[i].start_s;
                seg.end_sample   = chunks[i].end_s;
                seg.start_sec    = double(chunks[i].start_s) / double(SR);
                seg.end_sec      = double(chunks[i].end_s) / double(SR);
                res.segments.push_back(std::move(seg));
            }
        }

        // Collect unique speakers in order of appearance
        for (const auto& seg : res.segments) {
            if (spk_names.find(seg.speaker_idx) == spk_names.end()) {
                spk_names[seg.speaker_idx] = seg.speaker;
                res.speakers.push_back(seg.speaker);
            }
        }

        res.diarize_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return res;
    }
};

} // namespace halo::npu
