#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>
#include <string>
#include <unordered_map>
#include <vector>
#include <stdexcept>

namespace halo {

enum GGMLType : uint32_t {
    GGML_F32       = 0,
    GGML_F16       = 1,
    GGML_Q4_0      = 2,
    GGML_Q5_1      = 7,
    GGML_Q8_0      = 8,
    GGML_Q4_K      = 12,
    GGML_Q5_K      = 13,
    GGML_Q6_K      = 14,
    GGML_IQ4_NL    = 20,
    GGML_BF16      = 30,
    GGML_MXFP4     = 39,
    GGML_HALO_Q4_1    = 100, // Per-row SoA group-32 asymmetric 4-bit: qs[nb*16] + dm(__half2)[nb] (20 B/32)
    GGML_HALO_Q4_0    = 101, // Per-row SoA group-32 symmetric  4-bit: qs[nb*16] + d (__half) [nb] (18 B/32)
    GGML_HALO_Q8_0    = 102, // Per-row SoA lossless group-32 8-bit:   qs[nb*32] + d (__half) [nb] (34 B/32, 16B+ aligned!)
    GGML_HALO_Q4_1_64 = 103, // Per-row SoA group-64 asymmetric 4-bit: qs[nb32*16] + dm(__half2)[nb32/2] (36 B/64 = 4.50 bpw!)
    GGML_HALO_Q4_0_64  = 104, // Per-row SoA group-64 symmetric  4-bit: qs[nb32*16] + d (__half) [nb32/2] (34 B/64 = 4.25 bpw!)
    GGML_HALO_Q4_1_128 = 105, // Per-row SoA group-128 asymmetric 4-bit: qs[nb32*16] + dm(__half2)[nb32/4] (68 B/128 = 4.25 bpw!)
};

inline bool ggml_is_halo_q4(uint32_t t) {
    return t == GGML_HALO_Q4_1 || t == GGML_HALO_Q4_0 || t == GGML_HALO_Q4_1_64 || t == GGML_HALO_Q4_0_64 || t == GGML_HALO_Q4_1_128;
}

inline bool ggml_uses_q8_1(uint32_t t) {
    return t == GGML_Q8_0 || t == GGML_HALO_Q4_1 || t == GGML_HALO_Q4_0 || t == GGML_HALO_Q8_0 || t == GGML_HALO_Q4_1_64 || t == GGML_HALO_Q4_0_64 || t == GGML_HALO_Q4_1_128;
}

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;
    uint8_t  qs[16];
};
struct block_q5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
struct block_q8_0 {
    uint16_t d;
    int8_t   qs[32];
};
struct block_q4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
struct block_q5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
struct block_q6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
struct block_iq4_nl {
    uint16_t d;
    uint8_t  qs[16];
};
struct block_mxfp4 {
    uint8_t  e;      // E8M0 shared exponent
    uint8_t  qs[16]; // 32 packed 4-bit E2M1 nibbles (low=0..15, high=16..31)
};
#pragma pack(pop)

static_assert(sizeof(block_q4_0)   == 18,  "block_q4_0 size");
static_assert(sizeof(block_q5_1)   == 24,  "block_q5_1 size");
static_assert(sizeof(block_q8_0)   == 34,  "block_q8_0 size");
static_assert(sizeof(block_q4_K)   == 144, "block_q4_K size");
static_assert(sizeof(block_q5_K)   == 176, "block_q5_K size");
static_assert(sizeof(block_q6_K)   == 210, "block_q6_K size");
static_assert(sizeof(block_iq4_nl) == 18,  "block_iq4_nl size");
static_assert(sizeof(block_mxfp4)  == 17,  "block_mxfp4 size");

inline size_t ggml_block_elems(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 1;
        case GGML_F16:    return 1;
        case GGML_BF16:   return 1;
        case GGML_Q4_0:      return 32;
        case GGML_Q5_1:      return 32;
        case GGML_Q8_0:      return 32;
        case GGML_IQ4_NL:    return 32;
        case GGML_MXFP4:     return 32;
        case GGML_HALO_Q4_1:    return 32;
        case GGML_HALO_Q4_0:    return 32;
        case GGML_HALO_Q8_0:    return 32;
        case GGML_HALO_Q4_1_64:  return 64;
        case GGML_HALO_Q4_0_64:  return 64;
        case GGML_HALO_Q4_1_128: return 128;
        case GGML_Q4_K:   return 256;
        case GGML_Q5_K:   return 256;
        case GGML_Q6_K:   return 256;
        default: throw std::runtime_error("Unsupported GGML type: " + std::to_string(t));
    }
}

inline size_t ggml_block_bytes(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 4;
        case GGML_F16:    return 2;
        case GGML_BF16:   return 2;
        case GGML_Q4_0:      return sizeof(block_q4_0);
        case GGML_Q5_1:      return sizeof(block_q5_1);
        case GGML_Q8_0:      return sizeof(block_q8_0);
        case GGML_IQ4_NL:    return sizeof(block_iq4_nl);
        case GGML_MXFP4:     return sizeof(block_mxfp4);
        case GGML_HALO_Q4_1:    return 20;
        case GGML_HALO_Q4_0:    return 18;
        case GGML_HALO_Q8_0:    return 34;
        case GGML_HALO_Q4_1_64:  return 36;
        case GGML_HALO_Q4_0_64:  return 34;
        case GGML_HALO_Q4_1_128: return 68;
        case GGML_Q4_K:   return sizeof(block_q4_K);
        case GGML_Q5_K:   return sizeof(block_q5_K);
        case GGML_Q6_K:   return sizeof(block_q6_K);
        default: throw std::runtime_error("Unsupported GGML type: " + std::to_string(t));
    }
}

inline size_t ggml_row_bytes(uint32_t t, int64_t ne0) {
    return (size_t(ne0) / ggml_block_elems(t)) * ggml_block_bytes(t);
}

inline float fp16_to_fp32_host(uint16_t h) {
    uint32_t sign = (uint32_t(h & 0x8000u)) << 16;
    uint32_t exp  = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t f;
    if (exp == 0) {
        if (mant == 0) {
            f = sign;
        } else {
            exp = 1;
            while ((mant & 0x400u) == 0) { mant <<= 1; exp--; }
            mant &= 0x3FFu;
            f = sign | ((exp + 112) << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        f = sign | 0x7F800000u | (mant << 13);
    } else {
        f = sign | ((exp + 112) << 23) | (mant << 13);
    }
    float out;
    std::memcpy(&out, &f, 4);
    return out;
}

static constexpr int8_t KVALUES_IQ4NL_HOST[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113
};

static constexpr int8_t KVALUES_MXFP4_HOST[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12
};

inline float e8m0_to_fp32_half_host(uint8_t x) {
    uint32_t bits = (x < 2) ? (0x00200000u << x) : (uint32_t(x - 1) << 23);
    float out;
    std::memcpy(&out, &bits, 4);
    return out;
}

inline void dequant_row_mxfp4_host(const void* src, float* dst, int64_t k) {
    const auto* b = reinterpret_cast<const block_mxfp4*>(src);
    int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        float d = e8m0_to_fp32_half_host(b[i].e);
        for (int j = 0; j < 16; ++j) {
            uint8_t q = b[i].qs[j];
            dst[i * 32 + j]      = d * float(KVALUES_MXFP4_HOST[q & 0x0Fu]);
            dst[i * 32 + j + 16] = d * float(KVALUES_MXFP4_HOST[q >> 4]);
        }
    }
}

inline void dequant_row_q8_0_host(const void* src, float* dst, int64_t k) {
    const auto* b = reinterpret_cast<const block_q8_0*>(src);
    int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32_host(b[i].d);
        for (int j = 0; j < 32; ++j) dst[i * 32 + j] = d * float(b[i].qs[j]);
    }
}

inline void dequant_row_q4_0_host(const void* src, float* dst, int64_t k) {
    const auto* b = reinterpret_cast<const block_q4_0*>(src);
    int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32_host(b[i].d);
        for (int j = 0; j < 16; ++j) {
            uint8_t q = b[i].qs[j];
            dst[i * 32 + j]      = d * float(int(q & 0xF) - 8);
            dst[i * 32 + j + 16] = d * float(int(q >> 4)  - 8);
        }
    }
}

inline void dequant_row_iq4_nl_host(const void* src, float* dst, int64_t k) {
    const auto* b = reinterpret_cast<const block_iq4_nl*>(src);
    int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32_host(b[i].d);
        for (int j = 0; j < 16; ++j) {
            uint8_t q = b[i].qs[j];
            dst[i * 32 + j]      = d * float(KVALUES_IQ4NL_HOST[q & 0xF]);
            dst[i * 32 + j + 16] = d * float(KVALUES_IQ4NL_HOST[q >> 4]);
        }
    }
}

inline void dequant_row_q5_1_host(const void* src, float* dst, int64_t k) {
    const auto* b = reinterpret_cast<const block_q5_1*>(src);
    int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        float d = fp16_to_fp32_host(b[i].d);
        float m = fp16_to_fp32_host(b[i].m);
        uint32_t qh = 0;
        std::memcpy(&qh, b[i].qh, 4);
        for (int j = 0; j < 16; ++j) {
            uint8_t q = b[i].qs[j];
            int x0 = int(q & 0x0Fu) | (int((qh >> j) & 1u) << 4);
            int x1 = int(q >> 4)    | (int((qh >> (j + 16)) & 1u) << 4);
            dst[i * 32 + j]      = d * float(x0) + m;
            dst[i * 32 + j + 16] = d * float(x1) + m;
        }
    }
}

inline void dequant_row_bf16_host(const void* src, float* dst, int64_t k) {
    const auto* b = reinterpret_cast<const uint16_t*>(src);
    for (int64_t i = 0; i < k; ++i) {
        uint32_t u = uint32_t(b[i]) << 16;
        std::memcpy(dst + i, &u, 4);
    }
}

inline uint16_t fp32_to_fp16_host(float f) {
    uint32_t x = 0;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return uint16_t(sign);
        mant = (mant | 0x00800000u) >> (1 - exp);
        return uint16_t(sign | ((mant + 0x00001000u) >> 13));
    } else if (exp >= 31) {
        return uint16_t(sign | 0x7C00u);
    }
    return uint16_t(sign | (uint32_t(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

inline void quantize_row_q8_0_host(const float* src, void* dst, int64_t k) {
    auto* out = reinterpret_cast<block_q8_0*>(dst);
    int64_t nb = k / 32;
    for (int64_t i = 0; i < nb; ++i) {
        const float* x = src + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) {
            float a = std::fabs(x[j]);
            if (a > amax) amax = a;
        }
        float d = amax / 127.0f;
        float id = (d > 0.0f) ? (1.0f / d) : 0.0f;
        out[i].d = fp32_to_fp16_host(d);
        for (int j = 0; j < 32; ++j) {
            int q = int(std::lrintf(x[j] * id));
            if (q < -127) q = -127;
            if (q >  127) q =  127;
            out[i].qs[j] = int8_t(q);
        }
    }
}

struct TensorView {
    std::string name;
    uint32_t    type = 0;
    uint32_t    n_dims = 0;
    int64_t     ne[4] = {1, 1, 1, 1};
    size_t      offset = 0;   // byte offset from data_base
    size_t      nbytes = 0;
    const void* data = nullptr;
};

struct GGUFFile {
    struct MappedPart {
        int    fd = -1;
        void*  mapped = nullptr;
        size_t file_size = 0;
        size_t data_offset = 0;
        std::string path;
    };

    int    fd = -1;
    void*  mapped = nullptr;
    size_t file_size = 0;
    const uint8_t* data_base = nullptr;
    size_t data_offset = 0;
    size_t alignment = 32;
    std::vector<MappedPart> parts;

    std::unordered_map<std::string, uint64_t> kv_u64;
    std::unordered_map<std::string, int64_t>  kv_i64;
    std::unordered_map<std::string, double>   kv_f64;
    std::unordered_map<std::string, std::string> kv_str;
    std::unordered_map<std::string, std::vector<uint64_t>> kv_u64_arr;
    std::unordered_map<std::string, std::vector<int64_t>>  kv_i64_arr;
    std::unordered_map<std::string, TensorView> tensors;
    std::vector<std::string> vocab;
    std::vector<std::string> merges;
    std::vector<int32_t>     token_type;

    GGUFFile() = default;
    ~GGUFFile() {
        close_all();
    }
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    void close_all() {
        for (auto& pt : parts) {
            if (pt.mapped && pt.mapped != MAP_FAILED) munmap(pt.mapped, pt.file_size);
            if (pt.fd >= 0) close(pt.fd);
            pt.mapped = nullptr;
            pt.fd = -1;
        }
        parts.clear();
        mapped = nullptr;
        fd = -1;
        data_base = nullptr;
    }

    void release_data_mmaps() {
        for (auto& pt : parts) {
            if (pt.mapped && pt.mapped != MAP_FAILED) {
                munmap(pt.mapped, pt.file_size);
                pt.mapped = nullptr;
            }
        }
        mapped = nullptr;
        data_base = nullptr;
    }

    static std::string make_split_path(const std::string& first_path, int part_idx, int split_count) {
        char pat[32], rep[32];
        std::snprintf(pat, sizeof(pat), "-00001-of-%05d.gguf", split_count);
        std::snprintf(rep, sizeof(rep), "-%05d-of-%05d.gguf", part_idx + 1, split_count);
        size_t pos = first_path.rfind(pat);
        if (pos == std::string::npos) return "";
        return first_path.substr(0, pos) + rep + first_path.substr(pos + std::strlen(pat));
    }

    void open_one_file(const std::string& path, bool load_vocab, bool map_data, bool merge_kv, bool skip_ple_only_shard = false) {
        int pfd = ::open(path.c_str(), O_RDONLY);
        if (pfd < 0) throw std::runtime_error("Cannot open GGUF: " + path);
        struct stat st{};
        if (fstat(pfd, &st) != 0) { close(pfd); throw std::runtime_error("fstat failed: " + path); }
        size_t psize = size_t(st.st_size);
        size_t map_len = map_data ? psize : std::min<size_t>(psize, 64ULL << 20);
        void* hdr_map = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, pfd, 0);
        if (hdr_map == MAP_FAILED) { close(pfd); throw std::runtime_error("mmap failed: " + path); }

        const uint8_t* base = reinterpret_cast<const uint8_t*>(hdr_map);
        const uint8_t* p = base;
        const uint8_t* end = base + map_len;
        auto read_bytes = [&](void* dst, size_t n) {
            if (p + n > end) throw std::runtime_error("Unexpected EOF in GGUF: " + path);
            std::memcpy(dst, p, n);
            p += n;
        };
        auto read_u32 = [&]() { uint32_t v; read_bytes(&v, 4); return v; };
        auto read_u64 = [&]() { uint64_t v; read_bytes(&v, 8); return v; };
        auto read_str = [&]() {
            uint64_t len = read_u64();
            if (p + len > end) throw std::runtime_error("String past EOF: " + path);
            std::string s(reinterpret_cast<const char*>(p), len);
            p += len;
            return s;
        };

        char magic[4];
        read_bytes(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Bad GGUF magic: " + path);
        uint32_t version = read_u32();
        if (version < 2 || version > 3) throw std::runtime_error("Unsupported GGUF version: " + path);
        uint64_t n_tensors = read_u64();
        uint64_t n_kv      = read_u64();
        size_t part_align  = 32;

        auto skip_scalar = [&](uint32_t vt) -> double {
            switch (vt) {
                case 0: { uint8_t  v; read_bytes(&v, 1); return double(v); }
                case 1: { int8_t   v; read_bytes(&v, 1); return double(v); }
                case 2: { uint16_t v; read_bytes(&v, 2); return double(v); }
                case 3: { int16_t  v; read_bytes(&v, 2); return double(v); }
                case 4: { uint32_t v; read_bytes(&v, 4); return double(v); }
                case 5: { int32_t  v; read_bytes(&v, 4); return double(v); }
                case 6: { float    v; read_bytes(&v, 4); return double(v); }
                case 7: { uint8_t  v; read_bytes(&v, 1); return double(v); }
                case 8: { uint64_t l = read_u64(); p += l; return 0.0; }
                case 10: { uint64_t v; read_bytes(&v, 8); return double(v); }
                case 11: { int64_t  v; read_bytes(&v, 8); return double(v); }
                case 12: { double   v; read_bytes(&v, 8); return v; }
                default: throw std::runtime_error("Unknown GGUF kv type " + std::to_string(vt));
            }
        };

        for (uint64_t i = 0; i < n_kv; ++i) {
            std::string key = read_str();
            uint32_t vt = read_u32();
            if (vt == 9) { // array
                uint32_t et = read_u32();
                uint64_t cnt = read_u64();
                if (load_vocab && key == "tokenizer.ggml.tokens" && et == 8) {
                    vocab.resize(cnt);
                    for (uint64_t j = 0; j < cnt; ++j) vocab[j] = read_str();
                } else if (load_vocab && key == "tokenizer.ggml.merges" && et == 8) {
                    merges.resize(cnt);
                    for (uint64_t j = 0; j < cnt; ++j) merges[j] = read_str();
                } else if (load_vocab && key == "tokenizer.ggml.token_type" && et == 5) {
                    token_type.resize(cnt);
                    read_bytes(token_type.data(), cnt * 4);
                } else if (et == 10 || et == 4 || et == 7) {
                    std::vector<uint64_t> arr;
                    std::vector<int64_t>  iarr;
                    if (cnt <= 1024) { arr.reserve(cnt); iarr.reserve(cnt); }
                    for (uint64_t j = 0; j < cnt; ++j) {
                        uint64_t v = 0;
                        if (et == 10) read_bytes(&v, 8);
                        else if (et == 4) { uint32_t t; read_bytes(&t, 4); v = t; }
                        else { uint8_t t; read_bytes(&t, 1); v = t; }
                        if (cnt <= 1024) { arr.push_back(v); iarr.push_back(int64_t(v)); }
                    }
                    if (cnt <= 1024 && merge_kv) {
                        kv_u64_arr[key] = std::move(arr);
                        kv_i64_arr[key] = std::move(iarr);
                    }
                } else if (et == 5 || et == 11) {
                    std::vector<int64_t>  arr;
                    std::vector<uint64_t> uarr;
                    if (cnt <= 1024) { arr.reserve(cnt); uarr.reserve(cnt); }
                    for (uint64_t j = 0; j < cnt; ++j) {
                        int64_t v = 0;
                        if (et == 11) read_bytes(&v, 8);
                        else { int32_t t; read_bytes(&t, 4); v = t; }
                        if (cnt <= 1024) { arr.push_back(v); uarr.push_back(uint64_t(v)); }
                    }
                    if (cnt <= 1024 && merge_kv) {
                        kv_i64_arr[key] = std::move(arr);
                        kv_u64_arr[key] = std::move(uarr);
                    }
                } else {
                    for (uint64_t j = 0; j < cnt; ++j) skip_scalar(et);
                }
            } else if (vt == 10 || vt == 4 || vt == 2 || vt == 0 || vt == 7) {
                uint64_t v = 0;
                if (vt == 10) read_bytes(&v, 8);
                else if (vt == 4) { uint32_t t; read_bytes(&t, 4); v = t; }
                else if (vt == 2) { uint16_t t; read_bytes(&t, 2); v = t; }
                else { uint8_t t; read_bytes(&t, 1); v = t; }
                if (key == "general.alignment") part_align = size_t(v);
                if (merge_kv) {
                    kv_u64[key] = v;
                    kv_i64[key] = int64_t(v);
                    kv_f64[key] = double(v);
                    if (key == "general.alignment") alignment = size_t(v);
                }
            } else if (vt == 11 || vt == 5 || vt == 3 || vt == 1) {
                int64_t v = 0;
                if (vt == 11) read_bytes(&v, 8);
                else if (vt == 5) { int32_t t; read_bytes(&t, 4); v = t; }
                else if (vt == 3) { int16_t t; read_bytes(&t, 2); v = t; }
                else { int8_t t; read_bytes(&t, 1); v = t; }
                if (merge_kv) {
                    kv_i64[key] = v;
                    kv_u64[key] = uint64_t(v);
                    kv_f64[key] = double(v);
                }
            } else if (vt == 6 || vt == 12) {
                double v = 0;
                if (vt == 6) { float t; read_bytes(&t, 4); v = t; }
                else read_bytes(&v, 8);
                if (merge_kv) kv_f64[key] = v;
            } else if (vt == 8) {
                std::string s = read_str();
                if (merge_kv && s.size() <= 65536) kv_str[key] = std::move(s);
            } else {
                skip_scalar(vt);
            }
        }

        std::vector<TensorView> list;
        list.reserve(n_tensors);
        bool only_ple = (n_tensors > 0);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorView tv;
            tv.name = read_str();
            tv.n_dims = read_u32();
            for (uint32_t d = 0; d < tv.n_dims; ++d) tv.ne[d] = int64_t(read_u64());
            tv.type = read_u32();
            tv.offset = size_t(read_u64());
            int64_t rows = tv.ne[1] * tv.ne[2] * tv.ne[3];
            tv.nbytes = ggml_row_bytes(tv.type, tv.ne[0]) * size_t(rows);
            if (tv.name != "per_layer_token_embd.weight") only_ple = false;
            list.push_back(std::move(tv));
        }

        if (skip_ple_only_shard && only_ple) {
            munmap(hdr_map, map_len);
            close(pfd);
            return;
        }

        size_t pos = size_t(p - base);
        size_t p_data_off = ((pos + part_align - 1) / part_align) * part_align;
        if (map_data) {
            const uint8_t* p_data_base = base + p_data_off;
            for (auto& tv : list) {
                if (skip_ple_only_shard && tv.name == "per_layer_token_embd.weight") continue;
                tv.data = p_data_base + tv.offset;
                tensors[tv.name] = tv;
            }
            MappedPart mp;
            mp.fd = pfd;
            mp.mapped = hdr_map;
            mp.file_size = psize;
            mp.data_offset = p_data_off;
            mp.path = path;
            if (parts.empty()) {
                fd = pfd;
                mapped = hdr_map;
                data_base = p_data_base;
                data_offset = p_data_off;
            }
            file_size += psize;
            parts.push_back(std::move(mp));
        } else {
            for (auto& tv : list) {
                tv.data = nullptr;
                tensors[tv.name] = tv;
            }
            if (parts.empty()) {
                fd = pfd;
                data_offset = p_data_off;
                file_size = psize;
            }
            munmap(hdr_map, map_len);
            MappedPart mp;
            mp.fd = pfd;
            mp.mapped = nullptr;
            mp.file_size = psize;
            mp.data_offset = p_data_off;
            mp.path = path;
            parts.push_back(std::move(mp));
        }
    }

    void open(const std::string& path, bool load_vocab = false, bool map_data = true, bool skip_ple_shard = false) {
        close_all();
        file_size = 0;
        open_one_file(path, load_vocab, map_data, true, false);
        int split_count = kv_u64.count("split.count") ? int(kv_u64["split.count"]) : 1;
        if (split_count > 1 && map_data) {
            for (int idx = 1; idx < split_count; ++idx) {
                std::string sp = make_split_path(path, idx, split_count);
                if (sp.empty()) break;
                struct stat st{};
                if (stat(sp.c_str(), &st) != 0) {
                    if (skip_ple_shard) {
                        fprintf(stderr, "[helios-gguf] Skipping absent split shard %s (using external --ple)\n", sp.c_str());
                        continue;
                    }
                    throw std::runtime_error("Missing split GGUF shard: " + sp);
                }
                open_one_file(sp, false, map_data, false, skip_ple_shard);
            }
        }
    }

    void open_merge(const std::string& path) {
        open_one_file(path, false, true, false, false);
    }

    static std::string peek_architecture(const std::string& path) {
        try {
            GGUFFile tmp;
            tmp.open_one_file(path, false, false, true, false);
            auto it = tmp.kv_str.find("general.architecture");
            return (it != tmp.kv_str.end()) ? it->second : "";
        } catch (...) {
            return "";
        }
    }

    bool has(const std::string& name) const {
        return tensors.find(name) != tensors.end();
    }

    const TensorView& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }
};

} // namespace halo
