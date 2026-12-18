#pragma once
// ============================================================================
// Shared Backend-Agnostic Core for Cactus Compute Mirage (51.3M) in Helios
// Used identically by:
//   - src/mirage_sycl.hpp (Intel Panther Lake Arc B390 — SYCL + Xe3 XMX DPAS)
//   - src/mirage_hip.cuh  (AMD Strix Halo gfx1151 8060S — HIP + RDNA 3.5 WMMA)
// ============================================================================

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <sstream>
#include <string>
#include <vector>

#include "npu/safetensors.hpp"
#include "mirage_vocab.hpp"

namespace halo {
namespace mirage {

struct MirageDescribeOptions {
    float conf = 0.25f;
    float text_conf = 0.30f;
    int max_objects = 64;
    int max_text_lines = 32;
    bool include_masks = true;
    bool include_ocr = true;
    bool include_scene = false;
    bool include_reasoning = false;
    bool use_mtp = true;
    bool fast_names = false;
    bool filter_watch = false;
    float watch_threshold = 0.24f;
    int max_scene_tokens = 320;
    std::string language = "en";
    std::vector<std::string> watch_list;
};

struct MirageObject {
    int id = 0;
    int entity_id = -1; // Semantic entity ID from Mirage 8-layer decoder (E1, E2, ...)
    float score = 0.0f;
    float label_score = 0.0f; // Native GPU name_head cosine similarity (when fast_names / watch_list active)
    float bbox[4] = {0, 0, 0, 0}; // [x0, y0, x1, y1] normalized [0, 1000]
    std::string name;
    std::string position;
    std::vector<std::pair<std::string, std::string>> description;
    bool has_mask = false;
    float mask_coverage = 0.0f;
    std::vector<uint8_t> mask_16x16;
};

struct MirageRegion {
    int id = 0;
    std::string name;
    std::string position;
    std::vector<std::pair<std::string, std::string>> description;
};

struct MirageRelation {
    int subject = 0;
    std::string predicate;
    int object = 0;
};

struct MirageEvent {
    int actor = 0;
    std::string action;
};

struct MirageText {
    float score = 0.0f;
    float bbox[4] = {0, 0, 0, 0};
    std::string text;
};

struct MirageTimings {
    double preprocess_ms = 0.0;
    double gpu_detect_ms = 0.0;
    double gpu_masks_ms = 0.0;
    double scene_decode_ms = 0.0;
    int scene_tokens = 0;
    double postprocess_ms = 0.0;
    double ocr_ms = 0.0;
    double total_ms = 0.0;
    double images_per_sec = 0.0;
};

struct MirageVisionRecord {
    std::string model = "cactus-mirage-51m";
    int image_width = 0;
    int image_height = 0;
    std::vector<std::pair<std::string, std::string>> scene;
    std::vector<MirageObject> objects;
    std::vector<MirageRegion> regions;
    std::vector<MirageText> text;
    std::vector<MirageRelation> relations;
    std::vector<MirageEvent> events;
    std::string reasoning;
    std::string raw_scene_graph;
    MirageTimings timing;
};

struct MirageRgbImage {
    int width = 0;
    int height = 0;
    std::vector<uint8_t> data; // NHWC RGB24 [height * width * 3]
};

inline bool decode_image_bytes(const uint8_t* bytes, size_t len, MirageRgbImage& out) {
    if (!bytes || len < 4) return false;
    int w = 0, h = 0, ch = 0;
    unsigned char* rgb = stbi_load_from_memory(bytes, int(len), &w, &h, &ch, 3);
    if (!rgb || w <= 0 || h <= 0) {
        if (rgb) stbi_image_free(rgb);
        return false;
    }
    out.width = w;
    out.height = h;
    out.data.assign(rgb, rgb + size_t(w) * size_t(h) * 3);
    stbi_image_free(rgb);
    return true;
}

inline bool load_image_file(const std::string& path, MirageRgbImage& out) {
    std::ifstream ifs(path, std::ios::binary);
    if (!ifs) return false;
    std::vector<uint8_t> raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
    return decode_image_bytes(raw.data(), raw.size(), out);
}

inline float sigmoid_f32(float x) {
    return 1.0f / (1.0f + std::exp(-x));
}

inline float silu_f32(float x) {
    return x / (1.0f + std::exp(-x));
}

// IEEE-754 float32 -> float16 (round-to-nearest-even)
inline uint16_t f32_to_f16_rtne(float v) {
    if (v > 65504.0f) v = 65504.0f;
    if (v < -65504.0f) v = -65504.0f;
    uint32_t x = 0;
    std::memcpy(&x, &v, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = int32_t((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        uint32_t round_bit = 1u << (shift - 1);
        uint32_t half_m = (mant + round_bit - 1 + ((mant >> shift) & 1u)) >> shift;
        return uint16_t(sign | half_m);
    }
    if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    uint32_t round_m = mant + 0x0FFFu + ((mant >> 13) & 1u);
    if (round_m & 0x800000u) {
        round_m = 0;
        exp += 1;
        if (exp >= 31) return uint16_t(sign | 0x7BFFu);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | (round_m >> 13));
}

// ============================================================================
// Letterbox Canvas (512x512 RGB normalized x/127.5 - 1.0, pad=127)
// ============================================================================
struct MirageLetterboxCanvas {
    int canvas_size = 512;
    int orig_width = 0;
    int orig_height = 0;
    int resized_w = 0;
    int resized_h = 0;
    int pad_x = 0;
    int pad_y = 0;
    float scale = 1.0f;

    void canvas_box_to_norm1000(float x0, float y0, float x1, float y1, float out[4]) const {
        float ow = float(std::max(1, orig_width));
        float oh = float(std::max(1, orig_height));
        float ox0 = std::clamp((x0 - float(pad_x)) / scale, 0.0f, ow);
        float oy0 = std::clamp((y0 - float(pad_y)) / scale, 0.0f, oh);
        float ox1 = std::clamp((x1 - float(pad_x)) / scale, 0.0f, ow);
        float oy1 = std::clamp((y1 - float(pad_y)) / scale, 0.0f, oh);
        out[0] = (ox0 / ow) * 1000.0f;
        out[1] = (oy0 / oh) * 1000.0f;
        out[2] = (ox1 / ow) * 1000.0f;
        out[3] = (oy1 / oh) * 1000.0f;
    }

    void fill_valid_mask(int grid, float* dst) const {
        float stride = float(canvas_size) / float(grid);
        float x_min = float(pad_x);
        float x_max = float(pad_x + resized_w);
        float y_min = float(pad_y);
        float y_max = float(pad_y + resized_h);
        for (int gy = 0; gy < grid; ++gy) {
            float cy = (float(gy) + 0.5f) * stride;
            bool vy = (cy >= y_min && cy < y_max);
            for (int gx = 0; gx < grid; ++gx) {
                float cx = (float(gx) + 0.5f) * stride;
                dst[gy * grid + gx] = (vy && cx >= x_min && cx < x_max) ? 1.0f : 0.0f;
            }
        }
    }
};

inline MirageLetterboxCanvas compute_letterbox_canvas(int orig_w, int orig_h, int canvas_size = 512) {
    float scale = std::min(float(canvas_size) / float(orig_w), float(canvas_size) / float(orig_h));
    int resized_w = std::clamp(int(std::lround(float(orig_w) * scale)), 1, canvas_size);
    int resized_h = std::clamp(int(std::lround(float(orig_h) * scale)), 1, canvas_size);
    // Top-left black padding matches Cactus Mirage landscape & portrait detection + scene-graph semantics
    int pad_x = 0;
    int pad_y = 0;
    return MirageLetterboxCanvas{canvas_size, orig_w, orig_h, resized_w, resized_h, pad_x, pad_y, scale};
}

inline MirageLetterboxCanvas letterbox_into_f32(const MirageRgbImage& img, int canvas_size, float* dst_pixels) {
    float scale = std::min(float(canvas_size) / float(img.width), float(canvas_size) / float(img.height));
    int resized_w = std::clamp(int(std::lround(float(img.width) * scale)), 1, canvas_size);
    int resized_h = std::clamp(int(std::lround(float(img.height) * scale)), 1, canvas_size);
    int pad_x = 0;
    int pad_y = 0;

    const float pad_val = -1.0f;
    const float x_ratio = float(img.width) / float(resized_w);
    const float y_ratio = float(img.height) / float(resized_h);
    const float inv_127_5 = 1.0f / 127.5f;

    for (int row_y = 0; row_y < canvas_size; ++row_y) {
        float* out_row = dst_pixels + size_t(row_y) * canvas_size * 3;
        if (row_y < pad_y || row_y >= pad_y + resized_h) {
            std::fill(out_row, out_row + canvas_size * 3, pad_val);
            continue;
        }
        std::fill(out_row, out_row + pad_x * 3, pad_val);
        std::fill(out_row + (pad_x + resized_w) * 3, out_row + canvas_size * 3, pad_val);

        int dy = row_y - pad_y;
        float sy = std::clamp((float(dy) + 0.5f) * y_ratio - 0.5f, 0.0f, float(img.height - 1));
        int y0 = int(std::floor(sy));
        int y1 = std::min(y0 + 1, img.height - 1);
        float fy = sy - float(y0);
        float inv_fy = 1.0f - fy;

        for (int dx = 0; dx < resized_w; ++dx) {
            float sx = std::clamp((float(dx) + 0.5f) * x_ratio - 0.5f, 0.0f, float(img.width - 1));
            int x0 = int(std::floor(sx));
            int x1 = std::min(x0 + 1, img.width - 1);
            float fx = sx - float(x0);
            float inv_fx = 1.0f - fx;

            size_t p00 = (size_t(y0) * img.width + x0) * 3;
            size_t p01 = (size_t(y0) * img.width + x1) * 3;
            size_t p10 = (size_t(y1) * img.width + x0) * 3;
            size_t p11 = (size_t(y1) * img.width + x1) * 3;

            float w00 = inv_fx * inv_fy;
            float w01 = fx * inv_fy;
            float w10 = inv_fx * fy;
            float w11 = fx * fy;

            float* dst = out_row + size_t(pad_x + dx) * 3;
            dst[0] = (img.data[p00 + 0] * w00 + img.data[p01 + 0] * w01 + img.data[p10 + 0] * w10 + img.data[p11 + 0] * w11) * inv_127_5 - 1.0f;
            dst[1] = (img.data[p00 + 1] * w00 + img.data[p01 + 1] * w01 + img.data[p10 + 1] * w10 + img.data[p11 + 1] * w11) * inv_127_5 - 1.0f;
            dst[2] = (img.data[p00 + 2] * w00 + img.data[p01 + 2] * w01 + img.data[p10 + 2] * w10 + img.data[p11 + 2] * w11) * inv_127_5 - 1.0f;
        }
    }

    MirageLetterboxCanvas c;
    c.canvas_size = canvas_size;
    c.orig_width = img.width;
    c.orig_height = img.height;
    c.resized_w = resized_w;
    c.resized_h = resized_h;
    c.pad_x = pad_x;
    c.pad_y = pad_y;
    c.scale = scale;
    return c;
}

// ============================================================================
// Host Weight Bundle loaded from `Cactus-Compute/mirage/mirage.safetensors`
// ============================================================================
struct MirageHostWeights {
    static constexpr int BODY_LAYERS = 16;
    static constexpr int TOP_LAYERS = 12;
    static constexpr int REGISTERS = 4;
    static constexpr int READER_BLOCKS = 4;
    static constexpr float ENC_ROPE = 10000.0f;

    // 5-Stage Stem
    std::vector<float> stem_w0, stem_norm_0;
    std::vector<float> stem_dw_1, stem_pw_1, stem_norm_1;
    std::vector<float> stem_dw_2, stem_pw_2, stem_norm_2;
    std::vector<float> stem_dw_3, stem_pw_3, stem_norm_3;
    std::vector<float> stem_dw_4, stem_pw_4, stem_norm_4;

    // 16 Body blocks
    struct BodyBlock {
        std::vector<float> mix_norm, dw_gate, b_gate, dw_value, b_value, dw_down;
        std::vector<float> grn_gamma, grn_beta, hconv_norm;
        std::vector<float> hc_gate_conv, hc_gate_bias, hc_val_conv, hc_out_conv;
    };
    std::vector<BodyBlock> body;

    // 12 Top blocks
    struct TopBlock {
        std::vector<float> attn_norm, q_proj, k_proj, v_proj, q_norm, k_norm;
        std::vector<float> gate_proj, out_proj, post_attn_norm;
        float attn_gate = 0.0f;
        std::vector<float> hconv_norm, hc_gate_conv, hc_gate_bias, hc_val_conv, hc_out_conv;
        std::vector<float> level_norm;
    };
    std::vector<TopBlock> top;

    std::vector<float> registers;   // [4, 512]
    std::vector<float> level_gates; // [12, 512]
    std::vector<float> enc_norm;    // [512]

    // 2-Stage FPN + CenterNet + Protos + Coefs
    struct DenseBlock {
        std::vector<float> norm, dw, pw;
    };
    std::vector<float> dense_coarse, dense_mid, dense_fine;
    std::vector<float> dense_neck_norm, dense_neck_dw, dense_neck_pw;
    std::vector<DenseBlock> det_blocks;   // 3
    std::vector<float> dense_final_norm, dense_out_kernel, dense_bias;
    std::vector<float> dense_edge;
    std::vector<DenseBlock> proto_blocks; // 2
    std::vector<float> dense_proto_final_norm, dense_protos_kernel;
    std::vector<DenseBlock> coef_blocks;  // 2
    std::vector<float> dense_coef_final_norm, dense_coef_kernel;

    // CTC Latin OCR Reader (CPU)
    struct ReaderBlock {
        std::vector<float> norm, mix, up, down;
    };
    std::vector<float> r_w0, r_sn0, r_dw0, r_pw0, r_sn1, r_dw1, r_pw1, r_sn2, r_dw2, r_pw2, r_sn3;
    std::vector<ReaderBlock> r_blocks;
    std::vector<float> r_final_norm, r_out_kernel, r_out_bias;

    // Native 8-Layer Autoregressive Scene-Graph Decoder (40.8M params)
    static constexpr int DEC_LAYERS = 8;
    static constexpr int DEC_DIM = 512;
    static constexpr int DEC_LANES = 4;
    static constexpr int DEC_HEADS = 8;
    static constexpr int DEC_KV_HEADS = 2;
    static constexpr int DEC_QK_DIM = 48;
    static constexpr int DEC_V_DIM = 64;
    static constexpr int ENGRAM_SLOTS = 18432;
    static constexpr int ENGRAM_TABLES = 4;
    static constexpr int ENGRAM_SUB_DIM = 128;

    bool has_decoder = false;
    std::vector<float> dec_embedding;   // [8299, 512]
    float dec_pe_gate = -4.425f;        // scalar
    std::vector<float> dec_slot_proj;   // [192, 512]
    std::vector<float> dec_slot_pool;   // [512, 512]
    std::vector<float> dec_slot_norm;   // [512]
    std::vector<float> dec_final_norm;  // [512]

    struct EngramSite {
        std::vector<float> embedding;   // [4, 18432, 128]
        std::vector<float> key_proj;    // [512, 512]
        std::vector<float> value_proj;  // [512, 512]
        std::vector<float> taps;        // [4, 512]
    };
    EngramSite dec_engrams[2]; // sites 0 (layer 3) and 1 (layer 7)

    // mHC 4-lane routing [8, ...]
    std::vector<float> mhc_phi_pre;     // [8, 2048, 4]
    std::vector<float> mhc_phi_post;    // [8, 2048, 4]
    std::vector<float> mhc_phi_res;     // [8, 2048, 16]
    std::vector<float> mhc_b_pre;       // [8, 4]
    std::vector<float> mhc_b_post;      // [8, 4]
    std::vector<float> mhc_b_res;       // [8, 4, 4]
    std::vector<float> mhc_a_pre;       // [8]
    std::vector<float> mhc_a_post;      // [8]
    std::vector<float> mhc_a_res;       // [8]

    // Stacked 8-layer decoder block tensors [8, ...]
    std::vector<float> dec_norm0;       // [8, 512]
    std::vector<float> dec_sa_q_proj;   // [8, 512, 384]
    std::vector<float> dec_sa_k_proj;   // [8, 512, 96]
    std::vector<float> dec_sa_v_proj;   // [8, 512, 128]
    std::vector<float> dec_sa_q_taps;   // [8, 3, 384]
    std::vector<float> dec_sa_k_taps;   // [8, 3, 96]
    std::vector<float> dec_sa_v_taps;   // [8, 3, 128]
    std::vector<float> dec_sa_q_norm;   // [8, 48]
    std::vector<float> dec_sa_k_norm;   // [8, 48]
    std::vector<float> dec_sa_gate_proj;// [8, 512, 512]
    std::vector<float> dec_sa_out_proj; // [8, 512, 512]
    std::vector<float> dec_post_attn_norm; // [8, 512]
    std::vector<float> dec_attn_gate;   // [8]

    std::vector<float> dec_cross_norm;  // [8, 512]
    std::vector<float> dec_ca_q_proj;   // [8, 512, 384]
    std::vector<float> dec_ca_k_proj;   // [8, 512, 384]
    std::vector<float> dec_ca_v_proj;   // [8, 512, 512]
    std::vector<float> dec_ca_q_norm;   // [8, 48]
    std::vector<float> dec_ca_k_norm;   // [8, 48]
    std::vector<float> dec_ca_gate_proj;// [8, 512, 512]
    std::vector<float> dec_ca_out_proj; // [8, 512, 512]
    std::vector<float> dec_post_cross_norm; // [8, 512]
    std::vector<float> dec_cross_gate;  // [8]

    std::vector<float> dec_pre_hada_norm; // [8, 512]
    std::vector<float> dec_hada_cond_v; // [8, 512, 8]
    std::vector<float> dec_hada_cond_u; // [8, 8, 512]
    std::vector<float> dec_hada_d1, dec_hada_d2, dec_hada_b2, dec_hada_d3, dec_hada_d4; // [8, 512]
    std::vector<float> dec_hada_w1a, dec_hada_w2a, dec_hada_w3a; // [8, 16, 16]
    std::vector<float> dec_hada_w1b, dec_hada_w2b, dec_hada_w3b; // [8, 32, 32]

    // Auxiliary Zero-Shot Slot Naming Head (`name_head/kernel`, 0.26M params)
    bool has_name_head = false;
    std::vector<float> name_head_kernel; // [512, 512]

    // 1-Layer Multi-Token Prediction Speculative Draft Head (`mtp_*`, 2.56M params)
    bool has_mtp = false;
    std::vector<float> mtp_combine;      // [1024, 512]
    std::vector<float> mtp_emb_norm;     // [512]
    std::vector<float> mtp_final_norm;   // [512]
    std::vector<float> mtp_norm0;        // [512]
    std::vector<float> mtp_sa_q_proj, mtp_sa_k_proj, mtp_sa_v_proj, mtp_sa_gate_proj, mtp_sa_out_proj;
    std::vector<float> mtp_sa_q_taps, mtp_sa_k_taps, mtp_sa_v_taps;
    std::vector<float> mtp_sa_q_norm, mtp_sa_k_norm, mtp_post_attn_norm;
    float mtp_attn_gate = 0.0f;
    std::vector<float> mtp_cross_norm;
    std::vector<float> mtp_ca_q_proj, mtp_ca_k_proj, mtp_ca_v_proj, mtp_ca_gate_proj, mtp_ca_out_proj;
    std::vector<float> mtp_ca_q_norm, mtp_ca_k_norm, mtp_post_cross_norm;
    float mtp_cross_gate = 0.0f;
    std::vector<float> mtp_pre_hada_norm, mtp_hada_cond_v, mtp_hada_cond_u;
    std::vector<float> mtp_hada_d1, mtp_hada_d2, mtp_hada_b2, mtp_hada_d3, mtp_hada_d4;
    std::vector<float> mtp_hada_w1a, mtp_hada_w1b, mtp_hada_w2a, mtp_hada_w2b, mtp_hada_w3a, mtp_hada_w3b;

    bool load(const std::string& path_or_dir) {
        namespace fs = std::filesystem;
        std::string sf_path = path_or_dir;
        std::error_code ec;
        if (fs::is_directory(path_or_dir, ec)) {
            sf_path = (fs::path(path_or_dir) / "mirage.safetensors").string();
        }
        halo::npu::SafetensorsArchive ar;
        if (!ar.add_file(sf_path)) {
            fprintf(stderr, "[helios-mirage] ERROR: failed to open %s\n", sf_path.c_str());
            return false;
        }
        auto req = [&](const std::string& name, std::vector<float>& dst) -> bool {
            if (!ar.read_f32(name, dst)) {
                fprintf(stderr, "[helios-mirage] ERROR: missing tensor '%s'\n", name.c_str());
                return false;
            }
            return true;
        };

        if (!req("stem/w0", stem_w0) || !req("stem/norm_0/scale", stem_norm_0) ||
            !req("stem/dw_1", stem_dw_1) || !req("stem/pw_1/kernel", stem_pw_1) || !req("stem/norm_1/scale", stem_norm_1) ||
            !req("stem/dw_2", stem_dw_2) || !req("stem/pw_2/kernel", stem_pw_2) || !req("stem/norm_2/scale", stem_norm_2) ||
            !req("stem/dw_3", stem_dw_3) || !req("stem/pw_3/kernel", stem_pw_3) || !req("stem/norm_3/scale", stem_norm_3) ||
            !req("stem/dw_4", stem_dw_4) || !req("stem/pw_4/kernel", stem_pw_4) || !req("stem/norm_4/scale", stem_norm_4))
            return false;

        body.resize(BODY_LAYERS);
        for (int i = 0; i < BODY_LAYERS; ++i) {
            std::string p = "body_" + std::to_string(i);
            auto& b = body[i];
            if (!req(p + "/mix_norm/scale", b.mix_norm) ||
                !req(p + "/mix/dw_gate", b.dw_gate) || !req(p + "/mix/b_gate", b.b_gate) ||
                !req(p + "/mix/dw_value", b.dw_value) || !req(p + "/mix/b_value", b.b_value) ||
                !req(p + "/mix/dw_down", b.dw_down) ||
                !req(p + "/grn/gamma", b.grn_gamma) || !req(p + "/grn/beta", b.grn_beta) ||
                !req(p + "/hconv_norm/scale", b.hconv_norm) ||
                !req(p + "/hconv/gate_conv", b.hc_gate_conv) || !req(p + "/hconv/gate_bias", b.hc_gate_bias) ||
                !req(p + "/hconv/value_conv", b.hc_val_conv) || !req(p + "/hconv/out_conv", b.hc_out_conv))
                return false;
        }

        top.resize(TOP_LAYERS);
        for (int i = 0; i < TOP_LAYERS; ++i) {
            std::string p = "top_" + std::to_string(i);
            auto& t = top[i];
            std::vector<float> ag;
            if (!req(p + "/attn_norm/scale", t.attn_norm) ||
                !req(p + "/self_attn/q_proj/kernel", t.q_proj) ||
                !req(p + "/self_attn/k_proj/kernel", t.k_proj) ||
                !req(p + "/self_attn/v_proj/kernel", t.v_proj) ||
                !req(p + "/self_attn/q_norm/scale", t.q_norm) ||
                !req(p + "/self_attn/k_norm/scale", t.k_norm) ||
                !req(p + "/self_attn/gate_proj/kernel", t.gate_proj) ||
                !req(p + "/self_attn/out_proj/kernel", t.out_proj) ||
                !req(p + "/post_attn_norm/scale", t.post_attn_norm) ||
                !req(p + "/attn_gate", ag) ||
                !req(p + "/hconv_norm/scale", t.hconv_norm) ||
                !req(p + "/hconv/gate_conv", t.hc_gate_conv) || !req(p + "/hconv/gate_bias", t.hc_gate_bias) ||
                !req(p + "/hconv/value_conv", t.hc_val_conv) || !req(p + "/hconv/out_conv", t.hc_out_conv) ||
                !req("level_norm_" + std::to_string(i) + "/scale", t.level_norm))
                return false;
            t.attn_gate = ag.empty() ? 0.0f : ag[0];
        }

        if (!req("registers", registers) || !req("level_gates", level_gates) || !req("enc_norm/scale", enc_norm))
            return false;

        if (!req("dense/coarse/kernel", dense_coarse) || !req("dense/mid/kernel", dense_mid) ||
            !req("dense/fine/kernel", dense_fine) || !req("dense/neck_norm/scale", dense_neck_norm) ||
            !req("dense/neck_dw", dense_neck_dw) || !req("dense/neck_pw/kernel", dense_neck_pw) ||
            !req("dense/final_norm/scale", dense_final_norm) || !req("dense/out/kernel", dense_out_kernel) ||
            !req("dense/bias", dense_bias) || !req("dense/edge/kernel", dense_edge) ||
            !req("dense/proto_final_norm/scale", dense_proto_final_norm) ||
            !req("dense/protos/kernel", dense_protos_kernel) ||
            !req("dense/coef_final_norm/scale", dense_coef_final_norm) ||
            !req("dense/coef/kernel", dense_coef_kernel))
            return false;

        det_blocks.resize(3);
        for (int i = 0; i < 3; ++i) {
            std::string si = std::to_string(i);
            if (!req("dense/block_norm_" + si + "/scale", det_blocks[i].norm) ||
                !req("dense/dw_" + si, det_blocks[i].dw) ||
                !req("dense/pw_" + si + "/kernel", det_blocks[i].pw))
                return false;
        }
        proto_blocks.resize(2);
        for (int i = 0; i < 2; ++i) {
            std::string si = std::to_string(i);
            if (!req("dense/proto_norm_" + si + "/scale", proto_blocks[i].norm) ||
                !req("dense/proto_dw_" + si, proto_blocks[i].dw) ||
                !req("dense/proto_pw_" + si + "/kernel", proto_blocks[i].pw))
                return false;
        }
        coef_blocks.resize(2);
        for (int i = 0; i < 2; ++i) {
            std::string si = std::to_string(i);
            if (!req("dense/coef_norm_" + si + "/scale", coef_blocks[i].norm) ||
                !req("dense/coef_dw_" + si, coef_blocks[i].dw) ||
                !req("dense/coef_pw_" + si + "/kernel", coef_blocks[i].pw))
                return false;
        }

        if (!req("reader/w0", r_w0) || !req("reader/stage_norm_0/scale", r_sn0) ||
            !req("reader/dw_0", r_dw0) || !req("reader/pw_0/kernel", r_pw0) || !req("reader/stage_norm_1/scale", r_sn1) ||
            !req("reader/dw_1", r_dw1) || !req("reader/pw_1/kernel", r_pw1) || !req("reader/stage_norm_2/scale", r_sn2) ||
            !req("reader/dw_2", r_dw2) || !req("reader/pw_2/kernel", r_pw2) || !req("reader/stage_norm_3/scale", r_sn3) ||
            !req("reader/final_norm/scale", r_final_norm) || !req("reader/out/kernel", r_out_kernel) ||
            !req("reader/out/bias", r_out_bias))
            return false;

        r_blocks.resize(READER_BLOCKS);
        for (int i = 0; i < READER_BLOCKS; ++i) {
            std::string si = std::to_string(i);
            if (!req("reader/norm_" + si + "/scale", r_blocks[i].norm) ||
                !req("reader/mix_" + si, r_blocks[i].mix) ||
                !req("reader/up_" + si + "/kernel", r_blocks[i].up) ||
                !req("reader/down_" + si + "/kernel", r_blocks[i].down))
                return false;
        }

        // Optional 8-layer autoregressive scene-graph decoder weights
        if (ar.read_f32("embedding/embedding", dec_embedding)) {
            std::vector<float> pe_v;
            bool ok = true;
            ok = ok && req("pe_gate", pe_v);
            if (!pe_v.empty()) dec_pe_gate = pe_v[0];
            ok = ok && req("slot_proj/kernel", dec_slot_proj);
            ok = ok && req("slot_pool/kernel", dec_slot_pool);
            ok = ok && req("slot_norm/scale", dec_slot_norm);
            ok = ok && req("stack/final_norm/scale", dec_final_norm);

            for (int si = 0; si < 2; ++si) {
                std::string p = "engrams_" + std::to_string(si);
                ok = ok && req(p + "/embedding", dec_engrams[si].embedding);
                ok = ok && req(p + "/key_proj/kernel", dec_engrams[si].key_proj);
                ok = ok && req(p + "/value_proj/kernel", dec_engrams[si].value_proj);
                ok = ok && req(p + "/taps", dec_engrams[si].taps);
            }
            ok = ok && req("stack/mhc_phi_pre", mhc_phi_pre);
            ok = ok && req("stack/mhc_phi_post", mhc_phi_post);
            ok = ok && req("stack/mhc_phi_res", mhc_phi_res);
            ok = ok && req("stack/mhc_b_pre", mhc_b_pre);
            ok = ok && req("stack/mhc_b_post", mhc_b_post);
            ok = ok && req("stack/mhc_b_res", mhc_b_res);
            ok = ok && req("stack/mhc_a_pre", mhc_a_pre);
            ok = ok && req("stack/mhc_a_post", mhc_a_post);
            ok = ok && req("stack/mhc_a_res", mhc_a_res);

            const std::string bp = "stack/layers/block/";
            ok = ok && req(bp + "ZCRMSNorm_0/scale", dec_norm0);
            ok = ok && req(bp + "self_attn/q_proj/kernel", dec_sa_q_proj);
            ok = ok && req(bp + "self_attn/k_proj/kernel", dec_sa_k_proj);
            ok = ok && req(bp + "self_attn/v_proj/kernel", dec_sa_v_proj);
            ok = ok && req(bp + "self_attn/q_taps", dec_sa_q_taps);
            ok = ok && req(bp + "self_attn/k_taps", dec_sa_k_taps);
            ok = ok && req(bp + "self_attn/v_taps", dec_sa_v_taps);
            ok = ok && req(bp + "self_attn/q_norm/scale", dec_sa_q_norm);
            ok = ok && req(bp + "self_attn/k_norm/scale", dec_sa_k_norm);
            ok = ok && req(bp + "self_attn/gate_proj/kernel", dec_sa_gate_proj);
            ok = ok && req(bp + "self_attn/out_proj/kernel", dec_sa_out_proj);
            ok = ok && req(bp + "post_attn_norm/scale", dec_post_attn_norm);
            ok = ok && req(bp + "attn_gate", dec_attn_gate);

            ok = ok && req(bp + "cross_norm/scale", dec_cross_norm);
            ok = ok && req(bp + "cross_attn/q_proj/kernel", dec_ca_q_proj);
            ok = ok && req(bp + "cross_attn/k_proj/kernel", dec_ca_k_proj);
            ok = ok && req(bp + "cross_attn/v_proj/kernel", dec_ca_v_proj);
            ok = ok && req(bp + "cross_attn/q_norm/scale", dec_ca_q_norm);
            ok = ok && req(bp + "cross_attn/k_norm/scale", dec_ca_k_norm);
            ok = ok && req(bp + "cross_attn/gate_proj/kernel", dec_ca_gate_proj);
            ok = ok && req(bp + "cross_attn/out_proj/kernel", dec_ca_out_proj);
            ok = ok && req(bp + "post_cross_norm/scale", dec_post_cross_norm);
            ok = ok && req(bp + "cross_gate", dec_cross_gate);

            ok = ok && req(bp + "pre_hada_norm/scale", dec_pre_hada_norm);
            ok = ok && req(bp + "hadamard_mlp/cond_v", dec_hada_cond_v);
            ok = ok && req(bp + "hadamard_mlp/cond_u", dec_hada_cond_u);
            ok = ok && req(bp + "hadamard_mlp/d1", dec_hada_d1);
            ok = ok && req(bp + "hadamard_mlp/d2", dec_hada_d2);
            ok = ok && req(bp + "hadamard_mlp/b2", dec_hada_b2);
            ok = ok && req(bp + "hadamard_mlp/d3", dec_hada_d3);
            ok = ok && req(bp + "hadamard_mlp/d4", dec_hada_d4);
            ok = ok && req(bp + "hadamard_mlp/w1a", dec_hada_w1a);
            ok = ok && req(bp + "hadamard_mlp/w1b", dec_hada_w1b);
            ok = ok && req(bp + "hadamard_mlp/w2a", dec_hada_w2a);
            ok = ok && req(bp + "hadamard_mlp/w2b", dec_hada_w2b);
            ok = ok && req(bp + "hadamard_mlp/w3a", dec_hada_w3a);
            ok = ok && req(bp + "hadamard_mlp/w3b", dec_hada_w3b);
            has_decoder = ok;

            if (ar.read_f32("name_head/kernel", name_head_kernel) && name_head_kernel.size() == 512 * 512) {
                has_name_head = true;
            }

            if (ar.read_f32("mtp_combine/kernel", mtp_combine)) {
                bool mok = true;
                std::vector<float> ag_v, cg_v;
                const std::string mp = "mtp_block/";
                mok = mok && req("mtp_emb_norm/scale", mtp_emb_norm);
                mok = mok && req("mtp_final_norm/scale", mtp_final_norm);
                mok = mok && req(mp + "ZCRMSNorm_0/scale", mtp_norm0);
                mok = mok && req(mp + "self_attn/q_proj/kernel", mtp_sa_q_proj);
                mok = mok && req(mp + "self_attn/k_proj/kernel", mtp_sa_k_proj);
                mok = mok && req(mp + "self_attn/v_proj/kernel", mtp_sa_v_proj);
                mok = mok && req(mp + "self_attn/q_taps", mtp_sa_q_taps);
                mok = mok && req(mp + "self_attn/k_taps", mtp_sa_k_taps);
                mok = mok && req(mp + "self_attn/v_taps", mtp_sa_v_taps);
                mok = mok && req(mp + "self_attn/q_norm/scale", mtp_sa_q_norm);
                mok = mok && req(mp + "self_attn/k_norm/scale", mtp_sa_k_norm);
                mok = mok && req(mp + "self_attn/gate_proj/kernel", mtp_sa_gate_proj);
                mok = mok && req(mp + "self_attn/out_proj/kernel", mtp_sa_out_proj);
                mok = mok && req(mp + "post_attn_norm/scale", mtp_post_attn_norm);
                mok = mok && req(mp + "attn_gate", ag_v);
                if (!ag_v.empty()) mtp_attn_gate = ag_v[0];

                mok = mok && req(mp + "cross_norm/scale", mtp_cross_norm);
                mok = mok && req(mp + "cross_attn/q_proj/kernel", mtp_ca_q_proj);
                mok = mok && req(mp + "cross_attn/k_proj/kernel", mtp_ca_k_proj);
                mok = mok && req(mp + "cross_attn/v_proj/kernel", mtp_ca_v_proj);
                mok = mok && req(mp + "cross_attn/q_norm/scale", mtp_ca_q_norm);
                mok = mok && req(mp + "cross_attn/k_norm/scale", mtp_ca_k_norm);
                mok = mok && req(mp + "cross_attn/gate_proj/kernel", mtp_ca_gate_proj);
                mok = mok && req(mp + "cross_attn/out_proj/kernel", mtp_ca_out_proj);
                mok = mok && req(mp + "post_cross_norm/scale", mtp_post_cross_norm);
                mok = mok && req(mp + "cross_gate", cg_v);
                if (!cg_v.empty()) mtp_cross_gate = cg_v[0];

                mok = mok && req(mp + "pre_hada_norm/scale", mtp_pre_hada_norm);
                mok = mok && req(mp + "hadamard_mlp/cond_v", mtp_hada_cond_v);
                mok = mok && req(mp + "hadamard_mlp/cond_u", mtp_hada_cond_u);
                mok = mok && req(mp + "hadamard_mlp/d1", mtp_hada_d1);
                mok = mok && req(mp + "hadamard_mlp/d2", mtp_hada_d2);
                mok = mok && req(mp + "hadamard_mlp/b2", mtp_hada_b2);
                mok = mok && req(mp + "hadamard_mlp/d3", mtp_hada_d3);
                mok = mok && req(mp + "hadamard_mlp/d4", mtp_hada_d4);
                mok = mok && req(mp + "hadamard_mlp/w1a", mtp_hada_w1a);
                mok = mok && req(mp + "hadamard_mlp/w1b", mtp_hada_w1b);
                mok = mok && req(mp + "hadamard_mlp/w2a", mtp_hada_w2a);
                mok = mok && req(mp + "hadamard_mlp/w2b", mtp_hada_w2b);
                mok = mok && req(mp + "hadamard_mlp/w3a", mtp_hada_w3a);
                mok = mok && req(mp + "hadamard_mlp/w3b", mtp_hada_w3b);
                has_mtp = mok;
            }
        }
        return true;
    }
};

// Transpose [K_in, N_out] FP32 -> [N_out, K_in] FP16 for 100% coalesced row-wise GPU GEMV
inline std::vector<uint16_t> pack_transpose_f16(const float* src, int K_in, int N_out) {
    std::vector<uint16_t> dst(size_t(N_out) * K_in);
    for (int n = 0; n < N_out; ++n) {
        for (int k = 0; k < K_in; ++k) {
            dst[size_t(n) * K_in + k] = f32_to_f16_rtne(src[size_t(k) * N_out + n]);
        }
    }
    return dst;
}

// Transpose HConvGLU weights [512, 65] -> [65, 512] FP16 for 100% coalesced GPU reads
inline std::vector<uint16_t> pack_hconv_f16(const std::vector<float>& src) {
    std::vector<uint16_t> dst(65 * 512);
    for (int tap = 0; tap < 65; ++tap) {
        for (int c = 0; c < 512; ++c) {
            dst[tap * 512 + c] = f32_to_f16_rtne(src[c * 65 + tap]);
        }
    }
    return dst;
}

inline std::vector<uint16_t> pack_f32_to_f16(const std::vector<float>& src) {
    std::vector<uint16_t> dst(src.size());
    for (size_t i = 0; i < src.size(); ++i) dst[i] = f32_to_f16_rtne(src[i]);
    return dst;
}

// ============================================================================
// CenterNet 3x3 Local-Max NMS Decoding + 128x128 Prototype Mask Assembly
// ============================================================================
inline bool is_local_max_3x3(const float* det_out, int y, int x, int ch) {
    float val = det_out[(y * 64 + x) * 10 + ch];
    int y0 = std::max(0, y - 1), y1 = std::min(63, y + 1);
    int x0 = std::max(0, x - 1), x1 = std::min(63, x + 1);
    for (int yy = y0; yy <= y1; ++yy) {
        for (int xx = x0; xx <= x1; ++xx) {
            if (det_out[(yy * 64 + xx) * 10 + ch] > val) return false;
        }
    }
    return true;
}

struct DecodedDetections {
    std::vector<MirageObject> objects;
    std::vector<std::pair<int, int>> obj_centers; // (cy, cx)
    std::vector<std::array<float, 4>> obj_cboxes; // [x0,y0,x1,y1] in canvas [0, 1]
    std::vector<MirageText> raw_texts;
    std::vector<std::pair<int, int>> txt_centers; // (cy, cx)
    std::vector<std::array<float, 4>> txt_cboxes; // [x0,y0,x1,y1] in canvas [0, 1]
};

inline DecodedDetections decode_centernet(
    const float* det_out,
    const float* valid_mask_64,
    const MirageLetterboxCanvas& canvas,
    const MirageDescribeOptions& opts)
{
    struct ObjCand { float score; int cy, cx; float bbox[4]; std::array<float, 4> cbox; };
    struct TxtCand { float score; int cy, cx; float bbox[4]; std::array<float, 4> cbox; };
    std::vector<ObjCand> obj_cands;
    std::vector<TxtCand> txt_cands;

    for (int y = 0; y < 64; ++y) {
        for (int x = 0; x < 64; ++x) {
            if (valid_mask_64[y * 64 + x] < 0.5f) continue;
            const float* d = det_out + (y * 64 + x) * 10;
            float obj_score = sigmoid_f32(d[0]);
            float txt_score = sigmoid_f32(d[1]);

            if (obj_score >= opts.conf && is_local_max_3x3(det_out, y, x, 0)) {
                float w = std::abs(d[2]) * 8.0f;
                float h = std::abs(d[3]) * 8.0f;
                float cx = (float(x) + d[6]) * 8.0f;
                float cy = (float(y) + d[7]) * 8.0f;
                float x0 = cx - w * 0.5f, y0 = cy - h * 0.5f, x1 = cx + w * 0.5f, y1 = cy + h * 0.5f;
                ObjCand c{obj_score, y, x, {0, 0, 0, 0}, {
                    std::clamp(x0 / 512.0f, 0.0f, 1.0f),
                    std::clamp(y0 / 512.0f, 0.0f, 1.0f),
                    std::clamp(x1 / 512.0f, 0.0f, 1.0f),
                    std::clamp(y1 / 512.0f, 0.0f, 1.0f)
                }};
                canvas.canvas_box_to_norm1000(x0, y0, x1, y1, c.bbox);
                obj_cands.push_back(c);
            }
            if (txt_score >= opts.text_conf && is_local_max_3x3(det_out, y, x, 1)) {
                float w = std::abs(d[4]) * 8.0f;
                float h = std::abs(d[5]) * 8.0f;
                float cx = (float(x) + d[8]) * 8.0f;
                float cy = (float(y) + d[9]) * 8.0f;
                float x0 = cx - w * 0.5f, y0 = cy - h * 0.5f, x1 = cx + w * 0.5f, y1 = cy + h * 0.5f;
                TxtCand tc{txt_score, y, x, {0, 0, 0, 0}, {
                    std::clamp(x0 / 512.0f, 0.0f, 1.0f),
                    std::clamp(y0 / 512.0f, 0.0f, 1.0f),
                    std::clamp(x1 / 512.0f, 0.0f, 1.0f),
                    std::clamp(y1 / 512.0f, 0.0f, 1.0f)
                }};
                canvas.canvas_box_to_norm1000(x0, y0, x1, y1, tc.bbox);
                txt_cands.push_back(tc);
            }
        }
    }

    std::sort(obj_cands.begin(), obj_cands.end(), [](const ObjCand& a, const ObjCand& b) { return a.score > b.score; });
    int max_o = std::min(opts.max_objects, 64);
    if (int(obj_cands.size()) > max_o) obj_cands.resize(max_o);
    std::sort(txt_cands.begin(), txt_cands.end(), [](const TxtCand& a, const TxtCand& b) { return a.score > b.score; });
    int max_t = std::min(opts.max_text_lines, 32);
    if (int(txt_cands.size()) > max_t) txt_cands.resize(max_t);

    DecodedDetections out;
    out.objects.reserve(obj_cands.size());
    out.obj_centers.reserve(obj_cands.size());
    out.obj_cboxes.reserve(obj_cands.size());
    for (int i = 0; i < int(obj_cands.size()); ++i) {
        MirageObject o;
        o.id = i;
        o.score = obj_cands[i].score;
        std::memcpy(o.bbox, obj_cands[i].bbox, sizeof(o.bbox));
        out.objects.push_back(std::move(o));
        out.obj_centers.push_back({obj_cands[i].cy, obj_cands[i].cx});
        out.obj_cboxes.push_back(obj_cands[i].cbox);
    }
    out.raw_texts.reserve(txt_cands.size());
    out.txt_centers.reserve(txt_cands.size());
    out.txt_cboxes.reserve(txt_cands.size());
    for (const auto& tc : txt_cands) {
        MirageText t;
        t.score = tc.score;
        std::memcpy(t.bbox, tc.bbox, sizeof(t.bbox));
        out.raw_texts.push_back(std::move(t));
        out.txt_centers.push_back({tc.cy, tc.cx});
        out.txt_cboxes.push_back(tc.cbox);
    }
    return out;
}

inline void assemble_object_mask(
    const float* coef32,
    const float* protos_128x128x32,
    MirageObject& obj,
    const MirageLetterboxCanvas& canvas)
{
    auto to_128 = [&](float nx, float ny, float& gx, float& gy) {
        float px = (nx / 1000.0f) * float(canvas.orig_width) * canvas.scale + float(canvas.pad_x);
        float py = (ny / 1000.0f) * float(canvas.orig_height) * canvas.scale + float(canvas.pad_y);
        gx = std::clamp(px / 4.0f, 0.0f, 127.0f);
        gy = std::clamp(py / 4.0f, 0.0f, 127.0f);
    };
    float gx0, gy0, gx1, gy1;
    to_128(obj.bbox[0], obj.bbox[1], gx0, gy0);
    to_128(obj.bbox[2], obj.bbox[3], gx1, gy1);
    float span_x = std::max(gx1 - gx0, 1.0f);
    float span_y = std::max(gy1 - gy0, 1.0f);

    obj.mask_16x16.resize(256);
    int hits = 0;
    for (int ry = 0; ry < 16; ++ry) {
        int py = int(std::clamp(gy0 + (float(ry) + 0.5f) / 16.0f * span_y, 0.0f, 127.0f));
        for (int rx = 0; rx < 16; ++rx) {
            int px = int(std::clamp(gx0 + (float(rx) + 0.5f) / 16.0f * span_x, 0.0f, 127.0f));
            const float* pv = protos_128x128x32 + (py * 128 + px) * 32;
            float logit = 0.0f;
            for (int r = 0; r < 32; ++r) logit += coef32[r] * pv[r];
            uint8_t on = (logit >= 0.0f) ? 1u : 0u;
            hits += on;
            obj.mask_16x16[ry * 16 + rx] = on;
        }
    }
    obj.has_mask = true;
    obj.mask_coverage = float(hits) / 256.0f;
}

// ============================================================================
// Calibrated Cactus Mirage CTC Latin OCR Reader (CPU, exact 306-char alphabet)
// ============================================================================
struct MirageCpuOcrReader {
    struct Block {
        std::vector<float> norm, mix, up_t, down_t;
    };
    std::vector<float> w0, sn0, dw0, pw0_t, sn1, dw1, pw1_t, sn2, dw2, pw2_t, sn3;
    std::vector<Block> blocks;
    std::vector<float> final_norm, out_kernel_t, out_bias;
    std::vector<std::string> alphabet;

    static std::vector<float> transpose_2d(const std::vector<float>& src, int in_c, int out_c) {
        std::vector<float> dst(size_t(out_c) * in_c);
        for (int ic = 0; ic < in_c; ++ic)
            for (int oc = 0; oc < out_c; ++oc)
                dst[size_t(oc) * in_c + ic] = src[size_t(ic) * out_c + oc];
        return dst;
    }

    static std::string cp_to_utf8(uint32_t cp) {
        std::string s;
        if (cp < 0x80u) {
            s.push_back(char(cp));
        } else if (cp < 0x800u) {
            s.push_back(char(0xC0u | (cp >> 6)));
            s.push_back(char(0x80u | (cp & 0x3Fu)));
        } else if (cp < 0x10000u) {
            s.push_back(char(0xE0u | (cp >> 12)));
            s.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(char(0x80u | (cp & 0x3Fu)));
        } else {
            s.push_back(char(0xF0u | (cp >> 18)));
            s.push_back(char(0x80u | ((cp >> 12) & 0x3Fu)));
            s.push_back(char(0x80u | ((cp >> 6) & 0x3Fu)));
            s.push_back(char(0x80u | (cp & 0x3Fu)));
        }
        return s;
    }

    void init_from(const MirageHostWeights& w) {
        w0 = w.r_w0; sn0 = w.r_sn0;
        dw0 = w.r_dw0; pw0_t = transpose_2d(w.r_pw0, 32, 64); sn1 = w.r_sn1;
        dw1 = w.r_dw1; pw1_t = transpose_2d(w.r_pw1, 64, 128); sn2 = w.r_sn2;
        dw2 = w.r_dw2; pw2_t = transpose_2d(w.r_pw2, 128, 384); sn3 = w.r_sn3;
        blocks.resize(w.r_blocks.size());
        for (size_t i = 0; i < w.r_blocks.size(); ++i) {
            blocks[i].norm = w.r_blocks[i].norm;
            blocks[i].mix = w.r_blocks[i].mix;
            blocks[i].up_t = transpose_2d(w.r_blocks[i].up, 384, 768);
            blocks[i].down_t = transpose_2d(w.r_blocks[i].down, 384, 384);
        }
        final_norm = w.r_final_norm;
        out_kernel_t = transpose_2d(w.r_out_kernel, 384, 307);
        out_bias = w.r_out_bias;

        // Exact 306-char Latin alphabet (blank = 0)
        alphabet.clear();
        alphabet.reserve(306);
        for (uint32_t c = '0'; c <= '9'; ++c) alphabet.push_back(cp_to_utf8(c));
        for (uint32_t c = 'a'; c <= 'z'; ++c) alphabet.push_back(cp_to_utf8(c));
        for (uint32_t c = 'A'; c <= 'Z'; ++c) alphabet.push_back(cp_to_utf8(c));
        for (uint32_t c = 0x20u; c <= 0x7Eu; ++c) {
            bool alnum = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z');
            if (!alnum) alphabet.push_back(cp_to_utf8(c));
        }
        for (uint32_t c = 0xC0u; c <= 0xFFu; ++c) {
            if (c == 0xD7u || c == 0xF7u) continue;
            alphabet.push_back(cp_to_utf8(c));
        }
        for (uint32_t c = 0x0100u; c <= 0x017Fu; ++c) alphabet.push_back(cp_to_utf8(c));
        static const uint32_t kExtra[] = {
            0x00A1, 0x00A3, 0x00A5, 0x00A7, 0x00A9, 0x00AB, 0x00AE, 0x00B0, 0x00B6, 0x00B7,
            0x00BB, 0x00BF, 0x20AC, 0x2022, 0x2026, 0x2013, 0x2014, 0x2018, 0x2019, 0x201C, 0x201D
        };
        for (uint32_t c : kExtra) alphabet.push_back(cp_to_utf8(c));
    }

    static void cpu_zc_rmsnorm(const float* x, const float* scale, int rows, int dim, bool do_silu, float* y) {
        for (int r = 0; r < rows; ++r) {
            const float* xr = x + size_t(r) * dim;
            float* yr = y + size_t(r) * dim;
            float sq = 0.0f;
            for (int c = 0; c < dim; ++c) sq += xr[c] * xr[c];
            float inv = 1.0f / std::sqrt(sq / float(dim) + 1e-6f);
            for (int c = 0; c < dim; ++c) {
                float v = xr[c] * inv * (1.0f + scale[c]);
                if (do_silu) v = silu_f32(v);
                yr[c] = v;
            }
        }
    }

    static void cpu_conv2d_rgb_3x3(const float* inp, const float* k, int in_h, int in_w, int out_c, int sh, int sw, float* out) {
        int out_h = (in_h + sh - 1) / sh;
        int out_w = (in_w + sw - 1) / sw;
        for (int oy = 0; oy < out_h; ++oy) {
            int iy_base = oy * sh - 1;
            for (int ox = 0; ox < out_w; ++ox) {
                int ix_base = ox * sw - 1;
                float* dst = out + (size_t(oy) * out_w + ox) * out_c;
                std::fill(dst, dst + out_c, 0.0f);
                for (int kh = 0; kh < 3; ++kh) {
                    int iy = iy_base + kh;
                    if (iy < 0 || iy >= in_h) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        int ix = ix_base + kw;
                        if (ix < 0 || ix >= in_w) continue;
                        const float* px = inp + (size_t(iy) * in_w + ix) * 3;
                        const float* kw_base = k + size_t(kh * 3 + kw) * 3 * out_c;
                        float r = px[0], g = px[1], b = px[2];
                        const float* kr = kw_base;
                        const float* kg = kw_base + out_c;
                        const float* kb = kw_base + 2 * out_c;
                        for (int oc = 0; oc < out_c; ++oc) dst[oc] += r * kr[oc] + g * kg[oc] + b * kb[oc];
                    }
                }
            }
        }
    }

    static void cpu_conv2d_dw_3x3(const float* inp, const float* k, int in_h, int in_w, int C, int sh, int sw, float* out) {
        int out_h = (in_h + sh - 1) / sh;
        int out_w = (in_w + sw - 1) / sw;
        for (int oy = 0; oy < out_h; ++oy) {
            int iy_base = oy * sh - 1;
            for (int ox = 0; ox < out_w; ++ox) {
                int ix_base = ox * sw - 1;
                float* dst = out + (size_t(oy) * out_w + ox) * C;
                std::fill(dst, dst + C, 0.0f);
                for (int kh = 0; kh < 3; ++kh) {
                    int iy = iy_base + kh;
                    if (iy < 0 || iy >= in_h) continue;
                    for (int kw = 0; kw < 3; ++kw) {
                        int ix = ix_base + kw;
                        if (ix < 0 || ix >= in_w) continue;
                        const float* px = inp + (size_t(iy) * in_w + ix) * C;
                        const float* kw_p = k + size_t(kh * 3 + kw) * C;
                        for (int c = 0; c < C; ++c) dst[c] += px[c] * kw_p[c];
                    }
                }
            }
        }
    }

    static void cpu_pw_t(const float* inp, const float* kt, int N, int in_c, int out_c, float* out) {
        for (int n = 0; n < N; ++n) {
            const float* x = inp + size_t(n) * in_c;
            float* y = out + size_t(n) * out_c;
            for (int oc = 0; oc < out_c; ++oc) {
                const float* w = kt + size_t(oc) * in_c;
                float acc = 0.0f;
                for (int ic = 0; ic < in_c; ++ic) acc += x[ic] * w[ic];
                y[oc] = acc;
            }
        }
    }

    static void cpu_conv1d_dw_5(const float* inp, const float* k, int T, int C, float* out) {
        for (int t = 0; t < T; ++t) {
            float* dst = out + size_t(t) * C;
            std::fill(dst, dst + C, 0.0f);
            for (int dt = -2; dt <= 2; ++dt) {
                int tt = t + dt;
                if (tt < 0 || tt >= T) continue;
                const float* src = inp + size_t(tt) * C;
                const float* kw = k + size_t(dt + 2) * C;
                for (int c = 0; c < C; ++c) dst[c] += src[c] * kw[c];
            }
        }
    }

    std::string read_text_crop(const MirageRgbImage& img, const float bbox[4]) const {
        int x0 = std::max(0, int(std::floor((bbox[0] / 1000.0f) * float(img.width))));
        int y0 = std::max(0, int(std::floor((bbox[1] / 1000.0f) * float(img.height))));
        int x1 = std::min(img.width, int(std::ceil((bbox[2] / 1000.0f) * float(img.width))));
        int y1 = std::min(img.height, int(std::ceil((bbox[3] / 1000.0f) * float(img.height))));
        int cw = std::max(1, x1 - x0);
        int ch = std::max(1, y1 - y0);

        const int target_h = 48;
        int strip_w = std::max(1, int(std::lround(48.0f * float(cw) / float(ch))));
        const float pad_val = 127.0f / 127.5f - 1.0f;

        std::vector<float> strip(size_t(target_h) * strip_w * 3, pad_val);
        float xr = float(cw) / float(strip_w);
        float yr = float(ch) / float(target_h);
        for (int dy = 0; dy < target_h; ++dy) {
            int iy = int(std::lround(std::clamp(float(y0) + (float(dy) + 0.5f) * yr - 0.5f, 0.0f, float(img.height - 1))));
            for (int dx = 0; dx < strip_w; ++dx) {
                int ix = int(std::lround(std::clamp(float(x0) + (float(dx) + 0.5f) * xr - 0.5f, 0.0f, float(img.width - 1))));
                const uint8_t* src = img.data.data() + (size_t(iy) * img.width + ix) * 3;
                float* dst = strip.data() + (size_t(dy) * strip_w + dx) * 3;
                dst[0] = float(src[0]) / 127.5f - 1.0f;
                dst[1] = float(src[1]) / 127.5f - 1.0f;
                dst[2] = float(src[2]) / 127.5f - 1.0f;
            }
        }

        std::vector<int> merged_frames;
        std::vector<float> win(48 * 320 * 3);
        std::vector<float> s0(24 * 160 * 32), s0n(24 * 160 * 32);
        std::vector<float> d0(12 * 80 * 32), s1(12 * 80 * 64), s1n(12 * 80 * 64);
        std::vector<float> d1(6 * 80 * 64), s2(6 * 80 * 128), s2n(6 * 80 * 128);
        std::vector<float> d2(3 * 80 * 128), s3(3 * 80 * 384), s3n(3 * 80 * 384);
        std::vector<float> seq(80 * 384), xn(80 * 384), hb(80 * 384), up(80 * 768), gated(80 * 384), down(80 * 384);
        std::vector<float> logits(80 * 307);

        int start_x = 0, win_idx = 0;
        while (true) {
            std::fill(win.begin(), win.end(), pad_val);
            int copy_w = std::min(320, std::max(0, strip_w - start_x));
            for (int y = 0; y < 48; ++y) {
                std::memcpy(win.data() + size_t(y) * 320 * 3,
                            strip.data() + (size_t(y) * strip_w + start_x) * 3,
                            size_t(copy_w) * 3 * sizeof(float));
            }
            int keep_start = (win_idx == 0) ? 0 : 12;
            int valid_frames = std::min(80, (copy_w + 3) / 4);
            bool is_last = (start_x + 320 >= strip_w);
            int keep_end = std::max(keep_start, is_last ? valid_frames : 68);

            cpu_conv2d_rgb_3x3(win.data(), w0.data(), 48, 320, 32, 2, 2, s0.data());
            cpu_zc_rmsnorm(s0.data(), sn0.data(), 24 * 160, 32, true, s0n.data());
            cpu_conv2d_dw_3x3(s0n.data(), dw0.data(), 24, 160, 32, 2, 2, d0.data());
            cpu_pw_t(d0.data(), pw0_t.data(), 12 * 80, 32, 64, s1.data());
            cpu_zc_rmsnorm(s1.data(), sn1.data(), 12 * 80, 64, true, s1n.data());
            cpu_conv2d_dw_3x3(s1n.data(), dw1.data(), 12, 80, 64, 2, 1, d1.data());
            cpu_pw_t(d1.data(), pw1_t.data(), 6 * 80, 64, 128, s2.data());
            cpu_zc_rmsnorm(s2.data(), sn2.data(), 6 * 80, 128, true, s2n.data());
            cpu_conv2d_dw_3x3(s2n.data(), dw2.data(), 6, 80, 128, 2, 1, d2.data());
            cpu_pw_t(d2.data(), pw2_t.data(), 3 * 80, 128, 384, s3.data());
            cpu_zc_rmsnorm(s3.data(), sn3.data(), 3 * 80, 384, true, s3n.data());

            for (int t = 0; t < 80; ++t) {
                for (int c = 0; c < 384; ++c) {
                    seq[t * 384 + c] = (s3n[(0 * 80 + t) * 384 + c] + s3n[(1 * 80 + t) * 384 + c] + s3n[(2 * 80 + t) * 384 + c]) / 3.0f;
                }
            }
            for (const auto& blk : blocks) {
                cpu_zc_rmsnorm(seq.data(), blk.norm.data(), 80, 384, false, xn.data());
                cpu_conv1d_dw_5(xn.data(), blk.mix.data(), 80, 384, hb.data());
                cpu_pw_t(hb.data(), blk.up_t.data(), 80, 384, 768, up.data());
                for (int t = 0; t < 80; ++t) {
                    const float* u = up.data() + t * 768;
                    float* g = gated.data() + t * 384;
                    for (int c = 0; c < 384; ++c) g[c] = u[c] * silu_f32(u[384 + c]);
                }
                cpu_pw_t(gated.data(), blk.down_t.data(), 80, 384, 384, down.data());
                for (int i = 0; i < 80 * 384; ++i) seq[i] += down[i];
            }
            cpu_zc_rmsnorm(seq.data(), final_norm.data(), 80, 384, false, xn.data());
            cpu_pw_t(xn.data(), out_kernel_t.data(), 80, 384, 307, logits.data());

            for (int t = keep_start; t < std::min(keep_end, 80); ++t) {
                const float* row = logits.data() + t * 307;
                int best_id = 0;
                float best_v = -1e30f;
                for (int c = 0; c < 307; ++c) {
                    float s = row[c] + out_bias[c];
                    if (s > best_v) { best_v = s; best_id = c; }
                }
                merged_frames.push_back(best_id);
            }

            if (is_last) break;
            start_x += 224;
            win_idx++;
        }

        std::string out;
        int prev = 0;
        for (int id : merged_frames) {
            if (id != 0 && id != prev && size_t(id - 1) < alphabet.size()) {
                out += alphabet[size_t(id - 1)];
            }
            prev = id;
        }
        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.front()))) out.erase(out.begin());
        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
        return out;
    }

    // Batched window preparation for Native GPU CTC OCR (all text boxes across a batch -> N x 48 x 320 x 3 FP32)
    struct GpuOcrWindowMeta {
        int batch_idx = 0;
        int text_idx = 0;
        int keep_start = 0;
        int keep_end = 0;
    };

    static void prepare_gpu_windows(
        const MirageRgbImage& img, int batch_idx, int text_idx, const float bbox[4],
        std::vector<float>& out_wins_rgb, std::vector<GpuOcrWindowMeta>& out_meta)
    {
        int x0 = std::max(0, int(std::floor((bbox[0] / 1000.0f) * float(img.width))));
        int y0 = std::max(0, int(std::floor((bbox[1] / 1000.0f) * float(img.height))));
        int x1 = std::min(img.width, int(std::ceil((bbox[2] / 1000.0f) * float(img.width))));
        int y1 = std::min(img.height, int(std::ceil((bbox[3] / 1000.0f) * float(img.height))));
        int cw = std::max(1, x1 - x0);
        int ch = std::max(1, y1 - y0);

        const int target_h = 48;
        int strip_w = std::max(1, int(std::lround(48.0f * float(cw) / float(ch))));
        const float pad_val = 127.0f / 127.5f - 1.0f;

        std::vector<float> strip(size_t(target_h) * strip_w * 3, pad_val);
        float xr = float(cw) / float(strip_w);
        float yr = float(ch) / float(target_h);
        for (int dy = 0; dy < target_h; ++dy) {
            int iy = int(std::lround(std::clamp(float(y0) + (float(dy) + 0.5f) * yr - 0.5f, 0.0f, float(img.height - 1))));
            for (int dx = 0; dx < strip_w; ++dx) {
                int ix = int(std::lround(std::clamp(float(x0) + (float(dx) + 0.5f) * xr - 0.5f, 0.0f, float(img.width - 1))));
                const uint8_t* src = img.data.data() + (size_t(iy) * img.width + ix) * 3;
                float* dst = strip.data() + (size_t(dy) * strip_w + dx) * 3;
                dst[0] = float(src[0]) / 127.5f - 1.0f;
                dst[1] = float(src[1]) / 127.5f - 1.0f;
                dst[2] = float(src[2]) / 127.5f - 1.0f;
            }
        }

        int start_x = 0, win_idx = 0;
        while (true) {
            size_t base = out_wins_rgb.size();
            out_wins_rgb.resize(base + 48 * 320 * 3, pad_val);
            int copy_w = std::min(320, std::max(0, strip_w - start_x));
            for (int y = 0; y < 48; ++y) {
                std::memcpy(out_wins_rgb.data() + base + size_t(y) * 320 * 3,
                            strip.data() + (size_t(y) * strip_w + start_x) * 3,
                            size_t(copy_w) * 3 * sizeof(float));
            }
            int keep_start = (win_idx == 0) ? 0 : 12;
            int valid_frames = std::min(80, (copy_w + 3) / 4);
            bool is_last = (start_x + 320 >= strip_w);
            int keep_end = std::max(keep_start, is_last ? valid_frames : 68);
            out_meta.push_back({batch_idx, text_idx, keep_start, std::min(keep_end, 80)});
            if (is_last) break;
            start_x += 224;
            win_idx++;
        }
    }

    std::string decode_ctc_ids(const std::vector<int>& merged_frames) const {
        std::string out;
        int prev = 0;
        for (int id : merged_frames) {
            if (id != 0 && id != prev && size_t(id - 1) < alphabet.size()) {
                out += alphabet[size_t(id - 1)];
            }
            prev = id;
        }
        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.front()))) out.erase(out.begin());
        while (!out.empty() && std::isspace(static_cast<unsigned char>(out.back()))) out.pop_back();
        return out;
    }
};

// ============================================================================
// Native Zero-Shot `name_head` Watch-List Matcher (using Mirage's own vocab)
// Scores GPU-projected slot vectors `e_bar @ name_head/kernel` ([K, 512])
// against L2-normalized mean SentencePiece embeddings of user watch-list terms!
// ============================================================================
struct MirageNameHeadMatcher {
    std::vector<float> emb_f32; // [8192, 512] host copy for instant phrase encoding

    void init_from(const MirageHostWeights& hw) {
        if (hw.dec_embedding.size() >= size_t(8192) * 512) {
            emb_f32.assign(hw.dec_embedding.begin(), hw.dec_embedding.begin() + size_t(8192) * 512);
        }
    }

    static const std::vector<std::string>& default_common_labels() {
        static const std::vector<std::string> kCommon = {
            "person", "man", "woman", "dog", "cat", "puppy", "bird",
            "car", "truck", "bus", "bicycle", "motorcycle",
            "stop sign", "traffic light", "sign", "pole",
            "tree", "bush", "grass", "building", "wall", "sidewalk", "road",
            "chair", "table", "couch", "bed", "blanket", "laptop", "monitor",
            "keyboard", "phone", "mug", "bottle", "book", "bag", "package",
            "watch", "tie", "suit jacket", "shirt", "hat", "shoes", "window", "door"
        };
        return kCommon;
    }

    void score_and_filter(
        const float* slot_proj_kx512, int K,
        const MirageDescribeOptions& opts,
        std::vector<MirageObject>& objs) const
    {
        if (emb_f32.empty() || K <= 0 || objs.empty()) return;
        const std::vector<std::string>& labels = opts.watch_list.empty() ? default_common_labels() : opts.watch_list;
        int L = int(labels.size());
        if (L <= 0) return;

        // Build L2-normalized mean token embedding [L, 512]
        std::vector<float> text_u(size_t(L) * 512, 0.0f);
        std::vector<uint8_t> valid_lbl(L, 0);
        for (int li = 0; li < L; ++li) {
            auto ids = mirage_tokenize_phrase(labels[li]);
            if (ids.empty()) continue;
            float* dst = text_u.data() + size_t(li) * 512;
            for (int tid : ids) {
                if (tid < 0 || tid >= 8192) continue;
                const float* row = emb_f32.data() + size_t(tid) * 512;
                for (int c = 0; c < 512; ++c) dst[c] += row[c];
            }
            float sq = 0.0f;
            for (int c = 0; c < 512; ++c) sq += dst[c] * dst[c];
            float inv = 1.0f / std::sqrt(sq + 1e-12f);
            for (int c = 0; c < 512; ++c) dst[c] *= inv;
            valid_lbl[li] = 1;
        }

        int n = std::min(K, int(objs.size()));
        std::vector<MirageObject> kept;
        kept.reserve(n);
        for (int k = 0; k < n; ++k) {
            const float* v = slot_proj_kx512 + size_t(k) * 512;
            float sq = 0.0f;
            for (int c = 0; c < 512; ++c) sq += v[c] * v[c];
            float inv = 1.0f / std::sqrt(sq + 1e-12f);

            int best_l = -1;
            float best_cos = -2.0f;
            for (int li = 0; li < L; ++li) {
                if (!valid_lbl[li]) continue;
                const float* t = text_u.data() + size_t(li) * 512;
                float dot = 0.0f;
                for (int c = 0; c < 512; ++c) dot += v[c] * t[c];
                float cs = dot * inv;
                if (cs > best_cos) { best_cos = cs; best_l = li; }
            }
            if (best_l >= 0 && best_cos >= opts.watch_threshold) {
                objs[k].name = labels[best_l];
                objs[k].label_score = best_cos;
                kept.push_back(std::move(objs[k]));
            } else if (!opts.filter_watch) {
                if (best_l >= 0) {
                    objs[k].name = labels[best_l];
                    objs[k].label_score = std::max(0.0f, best_cos);
                }
                kept.push_back(std::move(objs[k]));
            }
        }
        objs = std::move(kept);
    }
};

// ============================================================================
// Compact Mirage Scene-Graph Grammar Parser
// Parses: <think>...</think>, S k=v;..., E<id> <name> [@pos] [*<O0><O1>] [{k=v;...}],
//         R <subj> <pred> <obj>, V <actor> <action>
// ============================================================================
inline std::string mirage_trim(const std::string& s) {
    size_t a = 0, b = s.size();
    while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
    while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
    return s.substr(a, b - a);
}

inline std::vector<std::pair<std::string, std::string>> mirage_parse_kv_list(const std::string& body) {
    std::vector<std::pair<std::string, std::string>> out;
    size_t cur = 0;
    while (cur < body.size()) {
        size_t semi = body.find(';', cur);
        std::string item = mirage_trim(semi == std::string::npos ? body.substr(cur) : body.substr(cur, semi - cur));
        if (!item.empty()) {
            size_t eq = item.find('=');
            if (eq != std::string::npos) {
                std::string k = mirage_trim(item.substr(0, eq));
                std::string v = mirage_trim(item.substr(eq + 1));
                if (!k.empty() && !v.empty()) out.emplace_back(std::move(k), std::move(v));
            }
        }
        if (semi == std::string::npos) break;
        cur = semi + 1;
    }
    return out;
}

inline void parse_mirage_scene_graph(const std::vector<int>& tokens, MirageVisionRecord& rec) {
    std::string full;
    full.reserve(tokens.size() * 5);
    for (int t : tokens) {
        if (t == MIRAGE_TOK_PAD || t == MIRAGE_TOK_EOS || t == MIRAGE_TOK_BOS) continue;
        if (t >= 8192 && t < MIRAGE_TEXT_VOCAB) continue; // language tags
        full += mirage_decode_piece(t);
    }
    rec.raw_scene_graph = full;

    // Extract <think>...</think>
    std::string body = full;
    size_t t_open = body.find("<think>");
    size_t t_close = body.find("</think>");
    if (t_open != std::string::npos && t_close != std::string::npos && t_close > t_open) {
        rec.reasoning = mirage_trim(body.substr(t_open + 7, t_close - (t_open + 7)));
        body = body.substr(t_close + 8);
    } else if (t_close != std::string::npos) {
        body = body.substr(t_close + 8);
    }

    // Track entity_id -> valid flag, and keep original proposals to attach grounded names
    std::vector<MirageObject> orig_objs = rec.objects;
    std::vector<MirageObject> grounded_objs;
    std::vector<bool> slot_used(orig_objs.size(), false);
    std::map<int, bool> known_entities;

    std::istringstream iss(body);
    std::string raw_line;
    while (std::getline(iss, raw_line)) {
        std::string line = mirage_trim(raw_line);
        if (line.empty()) continue;

        if (line.size() >= 2 && line[0] == 'S' && line[1] == ' ') {
            auto kvs = mirage_parse_kv_list(line.substr(2));
            for (auto& kv : kvs) rec.scene.push_back(std::move(kv));
            continue;
        }

        if (line.size() >= 3 && line[0] == 'E' && std::isdigit(static_cast<unsigned char>(line[1]))) {
            size_t p = 1;
            int eid = 0;
            while (p < line.size() && std::isdigit(static_cast<unsigned char>(line[p]))) {
                eid = eid * 10 + (line[p] - '0');
                ++p;
            }
            if (p >= line.size() || line[p] != ' ') continue;
            std::string rest = mirage_trim(line.substr(p + 1));

            // Optional trailing {k=v; k=v}
            std::vector<std::pair<std::string, std::string>> desc;
            size_t lb = rest.find('{');
            if (lb != std::string::npos) {
                size_t rb = rest.find('}', lb);
                std::string kv_str = (rb != std::string::npos) ? rest.substr(lb + 1, rb - lb - 1) : rest.substr(lb + 1);
                desc = mirage_parse_kv_list(kv_str);
                rest = mirage_trim(rest.substr(0, lb));
            }

            // Optional slot refs *<O0><O1>... or #0 (ungrounded region)
            std::vector<int> obj_slots;
            size_t star = rest.find('*');
            if (star != std::string::npos) {
                std::string sref = rest.substr(star + 1);
                size_t cur = 0;
                while ((cur = sref.find("<O", cur)) != std::string::npos) {
                    size_t gt = sref.find('>', cur + 2);
                    if (gt == std::string::npos) break;
                    try {
                        int sidx = std::stoi(sref.substr(cur + 2, gt - (cur + 2)));
                        if (sidx >= 0 && sidx < int(orig_objs.size())) obj_slots.push_back(sidx);
                    } catch (...) {}
                    cur = gt + 1;
                }
                rest = mirage_trim(rest.substr(0, star));
            }
            size_t hash = rest.find('#');
            if (hash != std::string::npos) {
                rest = mirage_trim(rest.substr(0, hash));
            }

            // Optional @position
            std::string pos_str;
            size_t at = rest.find('@');
            if (at != std::string::npos) {
                pos_str = mirage_trim(rest.substr(at + 1));
                rest = mirage_trim(rest.substr(0, at));
            }
            std::string name = mirage_trim(rest);
            if (name.empty()) continue;

            known_entities[eid] = true;
            if (!obj_slots.empty()) {
                for (int sidx : obj_slots) {
                    MirageObject mo = orig_objs[sidx];
                    mo.id = eid;
                    mo.entity_id = eid;
                    mo.name = name;
                    mo.position = pos_str;
                    mo.description = desc;
                    grounded_objs.push_back(std::move(mo));
                    slot_used[sidx] = true;
                }
            } else {
                MirageRegion reg;
                reg.id = eid;
                reg.name = name;
                reg.position = pos_str;
                reg.description = desc;
                rec.regions.push_back(std::move(reg));
            }
            continue;
        }

        if (line.size() >= 5 && line[0] == 'R' && line[1] == ' ') {
            std::istringstream rss(line.substr(2));
            int subj = -1, obj = -1;
            std::string pred;
            if ((rss >> subj >> pred >> obj) && subj > 0 && obj > 0 && !pred.empty()) {
                // Avoid duplicate exact relations
                bool dup = false;
                for (const auto& ex : rec.relations) {
                    if (ex.subject == subj && ex.object == obj && ex.predicate == pred) { dup = true; break; }
                }
                if (!dup) rec.relations.push_back(MirageRelation{subj, pred, obj});
            }
            continue;
        }

        if (line.size() >= 4 && line[0] == 'V' && line[1] == ' ') {
            std::istringstream vss(line.substr(2));
            int actor = -1;
            if (vss >> actor) {
                std::string action;
                std::getline(vss, action);
                action = mirage_trim(action);
                if (actor > 0 && !action.empty()) {
                    rec.events.push_back(MirageEvent{actor, action});
                }
            }
            continue;
        }
    }

    if (!grounded_objs.empty()) {
        rec.objects = std::move(grounded_objs);
    }
}

// ============================================================================
// JSON Serialization (matches `mirage-vk` + Cactus Mirage Scene-Graph schema)
// ============================================================================
inline std::string mirage_json_escape(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 8);
    for (unsigned char c : s) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(char(c));
                }
                break;
        }
    }
    return out;
}

inline std::string serialize_vision_record_json(const MirageVisionRecord& r) {
    std::ostringstream o;
    o << std::fixed << std::setprecision(4);
    o << "{\"model\":\"" << mirage_json_escape(r.model)
      << "\",\"image_width\":" << r.image_width
      << ",\"image_height\":" << r.image_height;
    if (!r.scene.empty()) {
        o << ",\"scene\":{";
        for (size_t i = 0; i < r.scene.size(); ++i) {
            if (i) o << ",";
            o << "\"" << mirage_json_escape(r.scene[i].first) << "\":\"" << mirage_json_escape(r.scene[i].second) << "\"";
        }
        o << "}";
    }
    o << ",\"objects\":[";
    for (size_t i = 0; i < r.objects.size(); ++i) {
        const auto& obj = r.objects[i];
        if (i) o << ",";
        o << "{\"id\":" << obj.id
          << ",\"score\":" << obj.score
          << ",\"bbox\":[" << obj.bbox[0] << "," << obj.bbox[1] << "," << obj.bbox[2] << "," << obj.bbox[3] << "]";
        if (!obj.name.empty()) {
            o << ",\"name\":\"" << mirage_json_escape(obj.name) << "\"";
        }
        if (obj.label_score > 0.0f) {
            o << ",\"label\":\"" << mirage_json_escape(obj.name) << "\",\"label_score\":" << obj.label_score;
        }
        if (!obj.position.empty()) {
            o << ",\"position\":\"" << mirage_json_escape(obj.position) << "\"";
        }
        if (!obj.description.empty()) {
            o << ",\"description\":{";
            for (size_t d = 0; d < obj.description.size(); ++d) {
                if (d) o << ",";
                o << "\"" << mirage_json_escape(obj.description[d].first) << "\":\"" << mirage_json_escape(obj.description[d].second) << "\"";
            }
            o << "}";
        }
        if (obj.has_mask) {
            o << ",\"mask_coverage\":" << obj.mask_coverage << ",\"mask_16x16\":[";
            for (size_t m = 0; m < obj.mask_16x16.size(); ++m) {
                if (m) o << ",";
                o << int(obj.mask_16x16[m]);
            }
            o << "]";
        }
        o << "}";
    }
    o << "]";
    if (!r.regions.empty()) {
        o << ",\"regions\":[";
        for (size_t i = 0; i < r.regions.size(); ++i) {
            const auto& reg = r.regions[i];
            if (i) o << ",";
            o << "{\"id\":" << reg.id << ",\"name\":\"" << mirage_json_escape(reg.name) << "\"";
            if (!reg.position.empty()) o << ",\"position\":\"" << mirage_json_escape(reg.position) << "\"";
            if (!reg.description.empty()) {
                o << ",\"description\":{";
                for (size_t d = 0; d < reg.description.size(); ++d) {
                    if (d) o << ",";
                    o << "\"" << mirage_json_escape(reg.description[d].first) << "\":\"" << mirage_json_escape(reg.description[d].second) << "\"";
                }
                o << "}";
            }
            o << "}";
        }
        o << "]";
    }
    o << ",\"text\":[";
    std::string joined_text;
    for (size_t i = 0; i < r.text.size(); ++i) {
        const auto& t = r.text[i];
        if (i) o << ",";
        o << "{\"score\":" << t.score
          << ",\"bbox\":[" << t.bbox[0] << "," << t.bbox[1] << "," << t.bbox[2] << "," << t.bbox[3] << "]"
          << ",\"text\":\"" << mirage_json_escape(t.text) << "\"}";
        if (!t.text.empty()) {
            if (!joined_text.empty()) joined_text.push_back('\n');
            joined_text += t.text;
        }
    }
    o << "]";
    if (!joined_text.empty()) {
        o << ",\"detected_text\":\"" << mirage_json_escape(joined_text) << "\"";
    }
    if (!r.relations.empty()) {
        o << ",\"relations\":[";
        for (size_t i = 0; i < r.relations.size(); ++i) {
            if (i) o << ",";
            o << "{\"subject\":" << r.relations[i].subject
              << ",\"predicate\":\"" << mirage_json_escape(r.relations[i].predicate) << "\""
              << ",\"object\":" << r.relations[i].object << "}";
        }
        o << "]";
    }
    if (!r.events.empty()) {
        o << ",\"events\":[";
        for (size_t i = 0; i < r.events.size(); ++i) {
            if (i) o << ",";
            o << "{\"actor\":" << r.events[i].actor
              << ",\"action\":\"" << mirage_json_escape(r.events[i].action) << "\"}";
        }
        o << "]";
    }
    if (!r.reasoning.empty()) {
        o << ",\"reasoning\":\"" << mirage_json_escape(r.reasoning) << "\"";
    }
    o << ",\"timing\":{"
      << "\"preprocess_ms\":" << r.timing.preprocess_ms
      << ",\"gpu_detect_ms\":" << r.timing.gpu_detect_ms
      << ",\"gpu_masks_ms\":" << r.timing.gpu_masks_ms
      << ",\"scene_decode_ms\":" << r.timing.scene_decode_ms
      << ",\"scene_tokens\":" << r.timing.scene_tokens
      << ",\"postprocess_ms\":" << r.timing.postprocess_ms
      << ",\"ocr_ms\":" << r.timing.ocr_ms
      << ",\"total_ms\":" << r.timing.total_ms
      << ",\"images_per_sec\":" << r.timing.images_per_sec
      << "}}";
    return o.str();
}

inline std::string serialize_vision_batch_json(
    const std::vector<std::string>& cam_ids,
    const std::vector<MirageVisionRecord>& records,
    double total_ms)
{
    double ips = records.empty() ? 0.0 : (double(records.size()) * 1000.0 / std::max(total_ms, 0.001));
    std::ostringstream o;
    o << std::fixed << std::setprecision(3);
    o << "{\"batch_size\":" << records.size()
      << ",\"total_ms\":" << total_ms
      << ",\"images_per_sec\":" << ips
      << ",\"results\":[";
    for (size_t i = 0; i < records.size(); ++i) {
        if (i) o << ",";
        std::string cid = (i < cam_ids.size() && !cam_ids[i].empty()) ? cam_ids[i] : ("camera_" + std::to_string(i));
        o << "{\"camera_id\":\"" << mirage_json_escape(cid)
          << "\",\"vision\":" << serialize_vision_record_json(records[i]) << "}";
    }
    o << "]}";
    return o.str();
}

// ============================================================================
// Shared HTTP Dispatcher for /v1/vision/infer and /v1/vision/infer_batch
// Works identically with MirageSyclEngine (Intel) and MirageHipEngine (AMD)
// ============================================================================
template <typename MirageEngineT>
inline halo::npu::NpuHttpResponse handle_mirage_http_request(
    MirageEngineT& eng,
    const std::string& path,
    const std::map<std::string, std::string>& headers,
    const std::string& body)
{
    if (!eng.loaded) {
        return {503, "application/json",
                "{\"error\":{\"type\":\"mirage_disabled\",\"message\":\"Mirage vision model not loaded. Start helios with --mirage-weights or HELIOS_MIRAGE_WEIGHTS.\"}}"};
    }

    auto get_hdr = [&](const std::string& k) -> std::string {
        auto it = headers.find(k);
        return (it != headers.end()) ? it->second : std::string();
    };
    auto hdr_bool = [&](const std::string& k, bool def) -> bool {
        std::string v = get_hdr(k);
        if (v.empty()) return def;
        return (v == "1" || v == "true" || v == "TRUE" || v == "yes");
    };
    auto hdr_f32 = [&](const std::string& k, float def) -> float {
        std::string v = get_hdr(k);
        if (v.empty()) return def;
        try { return std::stof(v); } catch (...) { return def; }
    };

    auto parse_csv = [](const std::string& raw) -> std::vector<std::string> {
        std::vector<std::string> out;
        std::string cur;
        for (char c : raw) {
            if (c == ',' || c == '\n' || c == ';') {
                std::string t = mirage_trim(cur);
                if (!t.empty()) out.push_back(std::move(t));
                cur.clear();
            } else {
                cur.push_back(c);
            }
        }
        std::string t = mirage_trim(cur);
        if (!t.empty()) out.push_back(std::move(t));
        return out;
    };

    std::string ct = get_hdr("content-type");
    bool is_json = (ct.find("application/json") != std::string::npos) ||
                   (ct.empty() && !body.empty() && body[0] == '{');

    auto t0 = std::chrono::steady_clock::now();

    if (path == "/v1/vision/infer_batch" || path == "/vision/infer_batch") {
        MirageDescribeOptions opts;
        std::vector<std::string> cam_ids;
        std::vector<MirageRgbImage> imgs;

        if (is_json) {
            halo::JsonParser jp{body, 0};
            halo::JsonVal root = jp.parse();
            if (root.type != halo::JsonVal::J_OBJ || !root.has("frames") || root.at("frames").type != halo::JsonVal::J_ARR) {
                return {400, "application/json", "{\"error\":\"Expected JSON object with frames array\"}"};
            }
            if (root.has("include_masks"))     opts.include_masks     = root.at("include_masks").b;
            if (root.has("include_ocr"))       opts.include_ocr       = root.at("include_ocr").b;
            if (root.has("include_scene"))     opts.include_scene     = root.at("include_scene").b;
            if (root.has("include_reasoning")) opts.include_reasoning = root.at("include_reasoning").b;
            if (root.has("use_mtp"))           opts.use_mtp           = root.at("use_mtp").b;
            if (root.has("fast_names"))        opts.fast_names        = root.at("fast_names").b;
            if (root.has("filter_watch"))      opts.filter_watch      = root.at("filter_watch").b;
            if (root.has("watch_threshold"))   opts.watch_threshold   = float(root.at("watch_threshold").num);
            if (root.has("watch_list") && root.at("watch_list").type == halo::JsonVal::J_STR)
                opts.watch_list = parse_csv(root.at("watch_list").str);
            if (root.has("max_scene_tokens"))  opts.max_scene_tokens  = std::clamp(int(root.at("max_scene_tokens").num), 16, 1024);
            if (root.has("language"))          opts.language          = root.at("language").str;
            if (root.has("conf"))              opts.conf              = float(root.at("conf").num);
            if (root.has("text_conf"))         opts.text_conf         = float(root.at("text_conf").num);
            for (size_t i = 0; i < root.at("frames").arr.size(); ++i) {
                const auto& item = root.at("frames").arr[i];
                std::string cid = item.has("camera_id") ? item.at("camera_id").str : ("camera_" + std::to_string(i));
                std::string b64 = item.has("frame_base64") ? item.at("frame_base64").str : "";
                size_t comma = b64.find(',');
                if (comma != std::string::npos) b64 = b64.substr(comma + 1);
                auto raw = halo::base64_decode(b64);
                MirageRgbImage rgb;
                if (!decode_image_bytes(raw.data(), raw.size(), rgb)) {
                    return {400, "application/json", "{\"error\":\"Failed to decode base64 frame\"}"};
                }
                cam_ids.push_back(std::move(cid));
                imgs.push_back(std::move(rgb));
            }
        } else {
            // Binary framing: repeated [u32_le byte_len][jpeg/png bytes]
            opts.include_masks     = hdr_bool("x-include-masks", true);
            opts.include_ocr       = hdr_bool("x-include-ocr", true);
            opts.include_scene     = hdr_bool("x-include-scene", false);
            opts.include_reasoning = hdr_bool("x-include-reasoning", false);
            opts.use_mtp           = hdr_bool("x-use-mtp", true);
            opts.fast_names        = hdr_bool("x-fast-names", false);
            opts.filter_watch      = hdr_bool("x-filter-labels", false);
            opts.watch_threshold   = hdr_f32("x-label-threshold", 0.24f);
            {
                std::string wl = get_hdr("x-watch-list");
                if (wl.empty()) wl = get_hdr("x-labels");
                if (!wl.empty()) opts.watch_list = parse_csv(wl);
            }
            opts.max_scene_tokens  = std::clamp(int(hdr_f32("x-max-tokens", 320.0f)), 16, 1024);
            std::string lang = get_hdr("x-language");
            if (!lang.empty()) opts.language = lang;
            opts.conf              = hdr_f32("x-conf", 0.25f);
            opts.text_conf         = hdr_f32("x-text-conf", 0.30f);
            std::vector<std::string> hdr_cams;
            std::string ccsv = get_hdr("x-camera-ids");
            if (!ccsv.empty()) {
                std::stringstream ss(ccsv);
                std::string tok;
                while (std::getline(ss, tok, ',')) {
                    while (!tok.empty() && tok.front() == ' ') tok.erase(tok.begin());
                    while (!tok.empty() && tok.back() == ' ') tok.pop_back();
                    hdr_cams.push_back(tok);
                }
            }
            size_t cur = 0, idx = 0;
            while (cur + 4 <= body.size()) {
                uint32_t len = 0;
                std::memcpy(&len, body.data() + cur, 4);
                cur += 4;
                if (cur + len > body.size()) {
                    return {400, "application/json", "{\"error\":\"Truncated binary batch frame\"}"};
                }
                MirageRgbImage rgb;
                if (!decode_image_bytes(reinterpret_cast<const uint8_t*>(body.data() + cur), len, rgb)) {
                    return {400, "application/json", "{\"error\":\"Failed to decode binary batch frame\"}"};
                }
                std::string cid = (idx < hdr_cams.size() && !hdr_cams[idx].empty())
                                ? hdr_cams[idx] : ("camera_" + std::to_string(idx));
                cam_ids.push_back(std::move(cid));
                imgs.push_back(std::move(rgb));
                cur += len;
                idx++;
            }
        }

        if (imgs.empty()) {
            return {400, "application/json", "{\"error\":\"Empty frame batch\"}"};
        }
        auto records = eng.process_batch(imgs, opts);
        double total_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        return {200, "application/json", serialize_vision_batch_json(cam_ids, records, total_ms)};
    }

    // Single-frame /v1/vision/infer
    MirageDescribeOptions opts;
    std::string camera_id = "camera_0";
    MirageRgbImage rgb;

    if (is_json) {
        halo::JsonParser jp{body, 0};
        halo::JsonVal root = jp.parse();
        if (root.type != halo::JsonVal::J_OBJ || !root.has("frame_base64")) {
            return {400, "application/json", "{\"error\":\"Missing frame_base64\"}"};
        }
        if (root.has("camera_id"))         camera_id              = root.at("camera_id").str;
        if (root.has("include_masks"))     opts.include_masks     = root.at("include_masks").b;
        if (root.has("include_ocr"))       opts.include_ocr       = root.at("include_ocr").b;
        if (root.has("include_scene"))     opts.include_scene     = root.at("include_scene").b;
        if (root.has("include_reasoning")) opts.include_reasoning = root.at("include_reasoning").b;
        if (root.has("use_mtp"))           opts.use_mtp           = root.at("use_mtp").b;
        if (root.has("fast_names"))        opts.fast_names        = root.at("fast_names").b;
        if (root.has("filter_watch"))      opts.filter_watch      = root.at("filter_watch").b;
        if (root.has("watch_threshold"))   opts.watch_threshold   = float(root.at("watch_threshold").num);
        if (root.has("watch_list") && root.at("watch_list").type == halo::JsonVal::J_STR)
            opts.watch_list = parse_csv(root.at("watch_list").str);
        if (root.has("max_scene_tokens"))  opts.max_scene_tokens  = std::clamp(int(root.at("max_scene_tokens").num), 16, 1024);
        if (root.has("language"))          opts.language          = root.at("language").str;
        if (root.has("conf"))              opts.conf              = float(root.at("conf").num);
        if (root.has("text_conf"))         opts.text_conf         = float(root.at("text_conf").num);
        std::string b64 = root.at("frame_base64").str;
        size_t comma = b64.find(',');
        if (comma != std::string::npos) b64 = b64.substr(comma + 1);
        auto raw = halo::base64_decode(b64);
        if (!decode_image_bytes(raw.data(), raw.size(), rgb)) {
            return {400, "application/json", "{\"error\":\"Failed to decode base64 frame\"}"};
        }
    } else {
        std::string cid = get_hdr("x-camera-id");
        if (!cid.empty()) camera_id = cid;
        opts.include_masks     = hdr_bool("x-include-masks", true);
        opts.include_ocr       = hdr_bool("x-include-ocr", true);
        opts.include_scene     = hdr_bool("x-include-scene", false);
        opts.include_reasoning = hdr_bool("x-include-reasoning", false);
        opts.use_mtp           = hdr_bool("x-use-mtp", true);
        opts.fast_names        = hdr_bool("x-fast-names", false);
        opts.filter_watch      = hdr_bool("x-filter-labels", false);
        opts.watch_threshold   = hdr_f32("x-label-threshold", 0.24f);
        {
            std::string wl = get_hdr("x-watch-list");
            if (wl.empty()) wl = get_hdr("x-labels");
            if (!wl.empty()) opts.watch_list = parse_csv(wl);
        }
        opts.max_scene_tokens  = std::clamp(int(hdr_f32("x-max-tokens", 320.0f)), 16, 1024);
        std::string lang = get_hdr("x-language");
        if (!lang.empty()) opts.language = lang;
        opts.conf              = hdr_f32("x-conf", 0.25f);
        opts.text_conf         = hdr_f32("x-text-conf", 0.30f);
        if (!decode_image_bytes(reinterpret_cast<const uint8_t*>(body.data()), body.size(), rgb)) {
            return {400, "application/json", "{\"error\":\"Failed to decode raw image payload\"}"};
        }
    }

    auto rec = eng.process_image(rgb, opts);
    double lat_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    std::ostringstream o;
    o << std::fixed << std::setprecision(3);
    o << "{\"camera_id\":\"" << mirage_json_escape(camera_id)
      << "\",\"model\":\"cactus-mirage-51m\",\"latency_ms\":" << lat_ms
      << ",\"vision\":" << serialize_vision_record_json(rec) << "}";
    return {200, "application/json", o.str()};
}

} // namespace mirage
} // namespace halo
