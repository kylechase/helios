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
    GGML_Q8_0      = 8,
    GGML_Q4_K      = 12,
    GGML_Q5_K      = 13,
    GGML_Q6_K      = 14,
    GGML_IQ4_NL    = 20,
    GGML_BF16      = 30,
    GGML_HALO_Q4_1    = 100, // Per-row SoA group-32 asymmetric 4-bit: qs[nb*16] + dm(__half2)[nb] (20 B/32)
    GGML_HALO_Q4_0    = 101, // Per-row SoA group-32 symmetric  4-bit: qs[nb*16] + d (__half) [nb] (18 B/32)
    GGML_HALO_Q8_0    = 102, // Per-row SoA lossless group-32 8-bit:   qs[nb*32] + d (__half) [nb] (34 B/32, 16B+ aligned!)
    GGML_HALO_Q4_1_64 = 103, // Per-row SoA group-64 asymmetric 4-bit: qs[nb32*16] + dm(__half2)[nb32/2] (36 B/64 = 4.50 bpw!)
    GGML_HALO_Q4_0_64 = 104, // Per-row SoA group-64 symmetric  4-bit: qs[nb32*16] + d (__half) [nb32/2] (34 B/64 = 4.25 bpw!)
};

inline bool ggml_is_halo_q4(uint32_t t) {
    return t == GGML_HALO_Q4_1 || t == GGML_HALO_Q4_0 || t == GGML_HALO_Q4_1_64 || t == GGML_HALO_Q4_0_64;
}

inline bool ggml_uses_q8_1(uint32_t t) {
    return t == GGML_Q8_0 || t == GGML_HALO_Q4_1 || t == GGML_HALO_Q4_0 || t == GGML_HALO_Q8_0 || t == GGML_HALO_Q4_1_64 || t == GGML_HALO_Q4_0_64;
}

#pragma pack(push, 1)
struct block_q4_0 {
    uint16_t d;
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
#pragma pack(pop)

static_assert(sizeof(block_q4_0)   == 18,  "block_q4_0 size");
static_assert(sizeof(block_q8_0)   == 34,  "block_q8_0 size");
static_assert(sizeof(block_q4_K)   == 144, "block_q4_K size");
static_assert(sizeof(block_q5_K)   == 176, "block_q5_K size");
static_assert(sizeof(block_q6_K)   == 210, "block_q6_K size");
static_assert(sizeof(block_iq4_nl) == 18,  "block_iq4_nl size");

inline size_t ggml_block_elems(uint32_t t) {
    switch (t) {
        case GGML_F32:    return 1;
        case GGML_F16:    return 1;
        case GGML_BF16:   return 1;
        case GGML_Q4_0:      return 32;
        case GGML_Q8_0:      return 32;
        case GGML_IQ4_NL:    return 32;
        case GGML_HALO_Q4_1:    return 32;
        case GGML_HALO_Q4_0:    return 32;
        case GGML_HALO_Q8_0:    return 32;
        case GGML_HALO_Q4_1_64: return 64;
        case GGML_HALO_Q4_0_64: return 64;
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
        case GGML_Q8_0:      return sizeof(block_q8_0);
        case GGML_IQ4_NL:    return sizeof(block_iq4_nl);
        case GGML_HALO_Q4_1:    return 20;
        case GGML_HALO_Q4_0:    return 18;
        case GGML_HALO_Q8_0:    return 34;
        case GGML_HALO_Q4_1_64: return 36;
        case GGML_HALO_Q4_0_64: return 34;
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
    int    fd = -1;
    void*  mapped = nullptr;
    size_t file_size = 0;
    const uint8_t* data_base = nullptr;
    size_t data_offset = 0;
    size_t alignment = 32;

    std::unordered_map<std::string, uint64_t> kv_u64;
    std::unordered_map<std::string, int64_t>  kv_i64;
    std::unordered_map<std::string, double>   kv_f64;
    std::unordered_map<std::string, std::vector<uint64_t>> kv_u64_arr;
    std::unordered_map<std::string, std::vector<int64_t>>  kv_i64_arr;
    std::unordered_map<std::string, TensorView> tensors;
    std::vector<std::string> vocab;
    std::vector<std::string> merges;
    std::vector<int32_t>     token_type;

    GGUFFile() = default;
    ~GGUFFile() {
        if (mapped && mapped != MAP_FAILED) munmap(mapped, file_size);
        if (fd >= 0) close(fd);
    }
    GGUFFile(const GGUFFile&) = delete;
    GGUFFile& operator=(const GGUFFile&) = delete;

    void open(const std::string& path, bool load_vocab = false, bool map_data = true) {
        fd = ::open(path.c_str(), O_RDONLY);
        if (fd < 0) throw std::runtime_error("Cannot open GGUF: " + path);
        struct stat st{};
        if (fstat(fd, &st) != 0) throw std::runtime_error("fstat failed: " + path);
        file_size = size_t(st.st_size);
        size_t map_len = map_data ? file_size : std::min<size_t>(file_size, 64ULL << 20);
        void* hdr_map = mmap(nullptr, map_len, PROT_READ, MAP_PRIVATE, fd, 0);
        if (hdr_map == MAP_FAILED) throw std::runtime_error("mmap failed: " + path);
        mapped = map_data ? hdr_map : nullptr;

        const uint8_t* base = reinterpret_cast<const uint8_t*>(hdr_map);
        const uint8_t* p = base;
        const uint8_t* end = base + map_len;
        auto read_bytes = [&](void* dst, size_t n) {
            if (p + n > end) throw std::runtime_error("Unexpected EOF in GGUF");
            std::memcpy(dst, p, n);
            p += n;
        };
        auto read_u32 = [&]() { uint32_t v; read_bytes(&v, 4); return v; };
        auto read_u64 = [&]() { uint64_t v; read_bytes(&v, 8); return v; };
        auto read_str = [&]() {
            uint64_t len = read_u64();
            if (p + len > end) throw std::runtime_error("String past EOF");
            std::string s(reinterpret_cast<const char*>(p), len);
            p += len;
            return s;
        };

        char magic[4];
        read_bytes(magic, 4);
        if (std::memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error("Bad GGUF magic");
        uint32_t version = read_u32();
        if (version < 2 || version > 3) throw std::runtime_error("Unsupported GGUF version");
        uint64_t n_tensors = read_u64();
        uint64_t n_kv      = read_u64();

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
                    if (cnt <= 1024) arr.reserve(cnt);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        uint64_t v = 0;
                        if (et == 10) read_bytes(&v, 8);
                        else if (et == 4) { uint32_t t; read_bytes(&t, 4); v = t; }
                        else { uint8_t t; read_bytes(&t, 1); v = t; }
                        if (cnt <= 1024) arr.push_back(v);
                    }
                    if (cnt <= 1024) kv_u64_arr[key] = std::move(arr);
                } else if (et == 5 || et == 11) {
                    std::vector<int64_t> arr;
                    if (cnt <= 1024) arr.reserve(cnt);
                    for (uint64_t j = 0; j < cnt; ++j) {
                        int64_t v = 0;
                        if (et == 11) read_bytes(&v, 8);
                        else { int32_t t; read_bytes(&t, 4); v = t; }
                        if (cnt <= 1024) arr.push_back(v);
                    }
                    if (cnt <= 1024) kv_i64_arr[key] = std::move(arr);
                } else {
                    for (uint64_t j = 0; j < cnt; ++j) skip_scalar(et);
                }
            } else if (vt == 10 || vt == 4 || vt == 2 || vt == 0 || vt == 7) {
                uint64_t v = 0;
                if (vt == 10) read_bytes(&v, 8);
                else if (vt == 4) { uint32_t t; read_bytes(&t, 4); v = t; }
                else if (vt == 2) { uint16_t t; read_bytes(&t, 2); v = t; }
                else { uint8_t t; read_bytes(&t, 1); v = t; }
                kv_u64[key] = v;
                kv_i64[key] = int64_t(v);
                kv_f64[key] = double(v);
                if (key == "general.alignment") alignment = size_t(v);
            } else if (vt == 11 || vt == 5 || vt == 3 || vt == 1) {
                int64_t v = 0;
                if (vt == 11) read_bytes(&v, 8);
                else if (vt == 5) { int32_t t; read_bytes(&t, 4); v = t; }
                else if (vt == 3) { int16_t t; read_bytes(&t, 2); v = t; }
                else { int8_t t; read_bytes(&t, 1); v = t; }
                kv_i64[key] = v;
                kv_u64[key] = uint64_t(v);
                kv_f64[key] = double(v);
            } else if (vt == 6 || vt == 12) {
                double v = 0;
                if (vt == 6) { float t; read_bytes(&t, 4); v = t; }
                else read_bytes(&v, 8);
                kv_f64[key] = v;
            } else {
                skip_scalar(vt);
            }
        }

        std::vector<TensorView> list;
        list.reserve(n_tensors);
        for (uint64_t i = 0; i < n_tensors; ++i) {
            TensorView tv;
            tv.name = read_str();
            tv.n_dims = read_u32();
            for (uint32_t d = 0; d < tv.n_dims; ++d) tv.ne[d] = int64_t(read_u64());
            tv.type = read_u32();
            tv.offset = size_t(read_u64());
            int64_t rows = tv.ne[1] * tv.ne[2] * tv.ne[3];
            tv.nbytes = ggml_row_bytes(tv.type, tv.ne[0]) * size_t(rows);
            list.push_back(std::move(tv));
        }

        size_t pos = size_t(p - base);
        data_offset = ((pos + alignment - 1) / alignment) * alignment;
        if (map_data) {
            data_base = base + data_offset;
            for (auto& tv : list) {
                tv.data = data_base + tv.offset;
                tensors[tv.name] = tv;
            }
        } else {
            data_base = nullptr;
            for (auto& tv : list) {
                tv.data = nullptr;
                tensors[tv.name] = tv;
            }
            munmap(hdr_map, map_len);
        }
    }

    const TensorView& get(const std::string& name) const {
        auto it = tensors.find(name);
        if (it == tensors.end()) throw std::runtime_error("Missing tensor: " + name);
        return it->second;
    }
};

} // namespace halo
