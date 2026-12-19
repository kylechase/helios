#pragma once
#include "server.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <deque>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <mutex>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

namespace halo {

// ============================================================================
// Pure C++20 SHA-256 + CSPRNG + Constant-Time Compare + Password Hashing
// ============================================================================
struct Sha256 {
    uint32_t state[8];
    uint64_t bitlen = 0;
    uint8_t  data[64];
    size_t   datalen = 0;

    static constexpr uint32_t kRound[64] = {
        0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
        0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
        0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
        0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
        0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
        0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
        0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
        0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffaU, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u
    };

    static inline uint32_t rotr(uint32_t x, uint32_t n) { return (x >> n) | (x << (32 - n)); }

    Sha256() { reset(); }

    void reset() {
        state[0] = 0x6a09e667u; state[1] = 0xbb67ae85u; state[2] = 0x3c6ef372u; state[3] = 0xa54ff53au;
        state[4] = 0x510e527fu; state[5] = 0x9b05688cu; state[6] = 0x1f83d9abu; state[7] = 0x5be0cd19u;
        bitlen = 0;
        datalen = 0;
    }

    void transform() {
        uint32_t m[64];
        for (int i = 0; i < 16; ++i) {
            m[i] = (uint32_t(data[i * 4]) << 24) | (uint32_t(data[i * 4 + 1]) << 16) |
                   (uint32_t(data[i * 4 + 2]) << 8) | uint32_t(data[i * 4 + 3]);
        }
        for (int i = 16; i < 64; ++i) {
            uint32_t s0 = rotr(m[i - 15], 7) ^ rotr(m[i - 15], 18) ^ (m[i - 15] >> 3);
            uint32_t s1 = rotr(m[i - 2], 17) ^ rotr(m[i - 2], 19) ^ (m[i - 2] >> 10);
            m[i] = m[i - 16] + s0 + m[i - 7] + s1;
        }
        uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
        uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
        for (int i = 0; i < 64; ++i) {
            uint32_t S1 = rotr(e, 6) ^ rotr(e, 11) ^ rotr(e, 25);
            uint32_t ch = (e & f) ^ ((~e) & g);
            uint32_t t1 = h + S1 + ch + kRound[i] + m[i];
            uint32_t S0 = rotr(a, 2) ^ rotr(a, 13) ^ rotr(a, 22);
            uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
            uint32_t t2 = S0 + maj;
            h = g; g = f; f = e; e = d + t1;
            d = c; c = b; b = a; a = t1 + t2;
        }
        state[0] += a; state[1] += b; state[2] += c; state[3] += d;
        state[4] += e; state[5] += f; state[6] += g; state[7] += h;
    }

    void update(const uint8_t* ptr, size_t len) {
        for (size_t i = 0; i < len; ++i) {
            data[datalen++] = ptr[i];
            if (datalen == 64) {
                transform();
                bitlen += 512;
                datalen = 0;
            }
        }
    }

    std::array<uint8_t, 32> finish() {
        size_t i = datalen;
        if (datalen < 56) {
            data[i++] = 0x80;
            while (i < 56) data[i++] = 0x00;
        } else {
            data[i++] = 0x80;
            while (i < 64) data[i++] = 0x00;
            transform();
            std::memset(data, 0, 56);
        }
        bitlen += uint64_t(datalen) * 8ULL;
        for (int j = 0; j < 8; ++j) {
            data[63 - j] = uint8_t((bitlen >> (j * 8)) & 0xFFu);
        }
        transform();
        std::array<uint8_t, 32> out{};
        for (int j = 0; j < 8; ++j) {
            out[j * 4 + 0] = uint8_t((state[j] >> 24) & 0xFFu);
            out[j * 4 + 1] = uint8_t((state[j] >> 16) & 0xFFu);
            out[j * 4 + 2] = uint8_t((state[j] >> 8) & 0xFFu);
            out[j * 4 + 3] = uint8_t(state[j] & 0xFFu);
        }
        return out;
    }
};

inline std::string bytes_to_hex(const uint8_t* data, size_t len) {
    static constexpr char kHex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2]     = kHex[(data[i] >> 4) & 0xF];
        out[i * 2 + 1] = kHex[data[i] & 0xF];
    }
    return out;
}

inline std::string sha256_hex(const std::string& input) {
    Sha256 h;
    h.update(reinterpret_cast<const uint8_t*>(input.data()), input.size());
    auto dig = h.finish();
    return bytes_to_hex(dig.data(), dig.size());
}

inline bool ct_equal(const std::string& a, const std::string& b) {
    if (a.size() != b.size()) return false;
    unsigned char diff = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        diff |= static_cast<unsigned char>(a[i] ^ b[i]);
    }
    return diff == 0;
}

inline std::string random_hex(size_t n_bytes) {
    std::vector<uint8_t> buf(n_bytes);
    bool got = false;
    int rfd = ::open("/dev/urandom", O_RDONLY | O_CLOEXEC);
    if (rfd >= 0) {
        size_t off = 0;
        while (off < n_bytes) {
            ssize_t r = ::read(rfd, buf.data() + off, n_bytes - off);
            if (r <= 0) break;
            off += size_t(r);
        }
        ::close(rfd);
        got = (off == n_bytes);
    }
    if (!got) {
        std::random_device rd;
        for (size_t i = 0; i < n_bytes; ++i) buf[i] = uint8_t(rd() & 0xFFu);
    }
    return bytes_to_hex(buf.data(), buf.size());
}

inline std::string hash_password(const std::string& password) {
    if (password.empty()) return "";
    std::string salt = random_hex(16);
    std::array<uint8_t, 32> cur{};
    {
        Sha256 h;
        h.update(reinterpret_cast<const uint8_t*>(salt.data()), salt.size());
        h.update(reinterpret_cast<const uint8_t*>(":"), 1);
        h.update(reinterpret_cast<const uint8_t*>(password.data()), password.size());
        cur = h.finish();
    }
    constexpr int kRounds = 50000;
    for (int i = 0; i < kRounds; ++i) {
        Sha256 h;
        h.update(cur.data(), cur.size());
        h.update(reinterpret_cast<const uint8_t*>(salt.data()), salt.size());
        uint32_t r = uint32_t(i);
        h.update(reinterpret_cast<const uint8_t*>(&r), sizeof(r));
        cur = h.finish();
    }
    return "s256$" + salt + "$" + bytes_to_hex(cur.data(), cur.size());
}

inline bool verify_password(const std::string& password, const std::string& stored) {
    if (password.empty() || stored.rfind("s256$", 0) != 0) return false;
    size_t sep = stored.find('$', 5);
    if (sep == std::string::npos) return false;
    std::string salt = stored.substr(5, sep - 5);
    std::string expected = stored.substr(sep + 1);
    if (salt.empty() || expected.size() != 64) return false;

    std::array<uint8_t, 32> cur{};
    {
        Sha256 h;
        h.update(reinterpret_cast<const uint8_t*>(salt.data()), salt.size());
        h.update(reinterpret_cast<const uint8_t*>(":"), 1);
        h.update(reinterpret_cast<const uint8_t*>(password.data()), password.size());
        cur = h.finish();
    }
    constexpr int kRounds = 50000;
    for (int i = 0; i < kRounds; ++i) {
        Sha256 h;
        h.update(cur.data(), cur.size());
        h.update(reinterpret_cast<const uint8_t*>(salt.data()), salt.size());
        uint32_t r = uint32_t(i);
        h.update(reinterpret_cast<const uint8_t*>(&r), sizeof(r));
        cur = h.finish();
    }
    return ct_equal(bytes_to_hex(cur.data(), cur.size()), expected);
}

inline int64_t now_epoch_ms() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

inline std::string current_utc_day() {
    std::time_t t = std::time(nullptr);
    std::tm tm_utc{};
    ::gmtime_r(&t, &tm_utc);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%04d-%02d-%02d",
                  tm_utc.tm_year + 1900, tm_utc.tm_mon + 1, tm_utc.tm_mday);
    return std::string(buf);
}

inline std::string current_utc_month() {
    std::time_t t = std::time(nullptr);
    std::tm tm_utc{};
    ::gmtime_r(&t, &tm_utc);
    char buf[48];
    std::snprintf(buf, sizeof(buf), "%04d-%02d",
                  tm_utc.tm_year + 1900, tm_utc.tm_mon + 1);
    return std::string(buf);
}

inline bool write_file_atomic_secure(const std::string& path, const std::string& data) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::path p(path);
    if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
    std::string tmp = path + ".tmp." + std::to_string(::getpid());
    int fd = ::open(tmp.c_str(), O_WRONLY | O_CREAT | O_TRUNC | O_CLOEXEC, 0600);
    if (fd < 0) return false;
    size_t written = 0;
    while (written < data.size()) {
        ssize_t n = ::write(fd, data.data() + written, data.size() - written);
        if (n <= 0) { ::close(fd); ::unlink(tmp.c_str()); return false; }
        written += size_t(n);
    }
    ::fsync(fd);
    ::close(fd);
    if (::rename(tmp.c_str(), path.c_str()) != 0) {
        ::unlink(tmp.c_str());
        return false;
    }
    return true;
}

inline std::string extract_cookie_value(const std::map<std::string, std::string>& headers_lower,
                                        const std::string& name) {
    auto it = headers_lower.find("cookie");
    if (it == headers_lower.end()) return "";
    const std::string& hdr = it->second;
    size_t pos = 0;
    while (pos < hdr.size()) {
        while (pos < hdr.size() && (hdr[pos] == ' ' || hdr[pos] == ';')) pos++;
        size_t semi = hdr.find(';', pos);
        if (semi == std::string::npos) semi = hdr.size();
        size_t eq = hdr.find('=', pos);
        if (eq != std::string::npos && eq < semi) {
            std::string k = hdr.substr(pos, eq - pos);
            while (!k.empty() && k.back() == ' ') k.pop_back();
            if (k == name) {
                std::string v = hdr.substr(eq + 1, semi - eq - 1);
                while (!v.empty() && v.back() == ' ') v.pop_back();
                return v;
            }
        }
        pos = semi + 1;
    }
    return "";
}

inline std::string extract_bearer_or_apikey(const std::map<std::string, std::string>& headers_lower) {
    auto it = headers_lower.find("authorization");
    if (it != headers_lower.end() && !it->second.empty()) {
        const std::string& v = it->second;
        if (v.size() > 7) {
            std::string pfx = v.substr(0, 7);
            for (char& c : pfx) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (pfx == "bearer ") {
                std::string tok = v.substr(7);
                while (!tok.empty() && tok.front() == ' ') tok.erase(tok.begin());
                while (!tok.empty() && tok.back() == ' ') tok.pop_back();
                return tok;
            }
        }
        return v;
    }
    auto xk = headers_lower.find("x-api-key");
    if (xk != headers_lower.end() && !xk->second.empty()) {
        return xk->second;
    }
    return "";
}

inline std::string to_lower_copy(std::string s) {
    for (char& c : s) c = char(std::tolower(static_cast<unsigned char>(c)));
    return s;
}

inline std::string truncate_utf8_safe(const std::string& s, size_t max_bytes) {
    if (s.size() <= max_bytes) return s;
    size_t cut = max_bytes;
    while (cut > 0 && (static_cast<unsigned char>(s[cut]) & 0xC0u) == 0x80u) {
        cut--;
    }
    return s.substr(0, cut);
}

// ============================================================================
// AuthStore: Users, Multiple Revocable API Tokens per User, Quotas, Sessions
// ============================================================================
struct AuthSettings {
    bool require_api_auth   = false;
    bool require_ui_auth    = false;
    bool log_prompts        = true;
    int  log_max_entries    = 2000;
    int  log_max_body_chars = 65536;
    int  log_max_file_mb    = 50;   // Rotate active audit_logs.jsonl once it exceeds this size (1..2048 MB)
    int  log_max_backups    = 5;    // Rotated archive files to retain (audit_logs.jsonl.1 .. .N, 0..50)
    int  log_retention_days = 30;   // Prune entries & rotated archives older than N days (0 = keep forever)
};

struct UserQuota {
    int64_t daily_token_limit   = 0; // 0 = unlimited
    int64_t monthly_token_limit = 0; // 0 = unlimited
    int64_t total_token_limit   = 0; // 0 = unlimited
    int64_t rpm_limit           = 0; // 0 = unlimited (requests per 60s sliding window)
    int64_t tpm_limit           = 0; // 0 = unlimited (tokens per 60s sliding window)
};

struct UserUsage {
    int64_t     total_requests    = 0;
    int64_t     prompt_tokens     = 0;
    int64_t     completion_tokens = 0;
    int64_t     total_tokens      = 0;
    int64_t     daily_tokens      = 0;
    std::string daily_day;
    int64_t     monthly_tokens    = 0;
    std::string monthly_month;
    int64_t     last_used_ms      = 0;
};

struct ApiTokenRecord {
    std::string id;
    std::string name;
    std::string prefix;     // e.g. "hls_a1b2c3d4...9f0e"
    std::string token_hash; // sha256 hex
    bool        enabled           = true;
    int64_t     expires_at_ms     = 0; // 0 = never
    int64_t     created_at_ms     = 0;
    int64_t     last_used_ms      = 0;
    int64_t     total_requests    = 0;
    int64_t     prompt_tokens     = 0;
    int64_t     completion_tokens = 0;
    int64_t     total_tokens      = 0;
    int64_t     rpm_limit         = 0; // 0 = inherit user quota
    int64_t     tpm_limit         = 0; // 0 = inherit user quota
    std::vector<std::string> allowed_models; // empty = all models allowed (supports exact or prefix* glob)
};

struct UserRecord {
    std::string id;
    std::string username;
    std::string display_name;
    std::string role = "user"; // "admin" | "user"
    bool        enabled = true;
    std::string password_hash;
    std::string notes;
    UserQuota   quota;
    UserUsage   usage;
    int64_t     created_at_ms = 0;
    std::vector<std::string> allowed_models; // empty = all models allowed (supports exact or prefix* glob)
    std::vector<ApiTokenRecord> tokens;
};

struct UiSessionRecord {
    std::string token_hash;
    std::string user_id;
    int64_t     created_at_ms = 0;
    int64_t     expires_at_ms = 0;
};

struct AuthIdentity {
    bool        authenticated = false;
    bool        is_admin      = false;
    std::string auth_method;  // "api_token" | "session" | "anonymous"
    std::string user_id;
    std::string username = "anonymous";
    std::string display_name;
    std::string role;
    std::string token_id;
    std::string token_name;
    std::string token_prefix;
};

struct AuthCheckResult {
    bool         allowed         = true;
    int          http_status     = 200;
    std::string  error_type;
    std::string  error_message;
    int          retry_after_sec = 0;
    int64_t      limit_rpm       = 0;
    int64_t      remaining_rpm   = -1;
    int64_t      limit_tpm       = 0;
    int64_t      remaining_tpm   = -1;
    AuthIdentity identity;
};

class AuthStore {
public:
    std::string file_path;

    bool init(const std::string& users_json_path) {
        std::lock_guard<std::mutex> lk(mu_);
        file_path = users_json_path;
        return load_locked();
    }

    AuthSettings get_settings() const {
        std::lock_guard<std::mutex> lk(mu_);
        return settings_;
    }

    bool has_admin_with_password() const {
        std::lock_guard<std::mutex> lk(mu_);
        return has_admin_with_password_locked();
    }

    bool update_settings(const JsonVal& body, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        AuthSettings next = settings_;
        if (body.has("require_api_auth") && body.at("require_api_auth").type == JsonVal::J_BOOL) {
            next.require_api_auth = body.at("require_api_auth").b;
        }
        if (body.has("require_ui_auth") && body.at("require_ui_auth").type == JsonVal::J_BOOL) {
            next.require_ui_auth = body.at("require_ui_auth").b;
        }
        if (body.has("log_prompts") && body.at("log_prompts").type == JsonVal::J_BOOL) {
            next.log_prompts = body.at("log_prompts").b;
        }
        if (body.has("log_max_entries") && body.at("log_max_entries").type == JsonVal::J_NUM) {
            next.log_max_entries = std::clamp(int(body.at("log_max_entries").num), 50, 20000);
        }
        if (body.has("log_max_body_chars") && body.at("log_max_body_chars").type == JsonVal::J_NUM) {
            next.log_max_body_chars = std::clamp(int(body.at("log_max_body_chars").num), 2048, 524288);
        }
        if (body.has("log_max_file_mb") && body.at("log_max_file_mb").type == JsonVal::J_NUM) {
            next.log_max_file_mb = std::clamp(int(body.at("log_max_file_mb").num), 1, 2048);
        }
        if (body.has("log_max_backups") && body.at("log_max_backups").type == JsonVal::J_NUM) {
            next.log_max_backups = std::clamp(int(body.at("log_max_backups").num), 0, 50);
        }
        if (body.has("log_retention_days") && body.at("log_retention_days").type == JsonVal::J_NUM) {
            next.log_retention_days = std::clamp(int(body.at("log_retention_days").num), 0, 3650);
        }
        if (next.require_ui_auth && !has_admin_with_password_locked()) {
            err_out = "Create an enabled admin user with a password before enabling Web UI authentication.";
            return false;
        }
        settings_ = next;
        save_locked();
        return true;
    }

    // Resolve identity from either Cookie (helios_session), Bearer hlss_... session, or Bearer hls_... API token.
    AuthIdentity resolve_request_identity(const std::map<std::string, std::string>& headers_lower) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::string sess_tok = extract_cookie_value(headers_lower, "helios_session");
        std::string bearer = extract_bearer_or_apikey(headers_lower);

        if (sess_tok.empty() && bearer.rfind("hlss_", 0) == 0) {
            sess_tok = bearer;
        }
        if (!sess_tok.empty()) {
            AuthIdentity id = resolve_session_locked(sess_tok);
            if (id.authenticated) return id;
        }
        if (!bearer.empty() && bearer.rfind("hlss_", 0) != 0) {
            std::string h = sha256_hex(bearer);
            int64_t now = now_epoch_ms();
            for (const auto& u : users_) {
                if (!u.enabled) continue;
                for (const auto& t : u.tokens) {
                    if (!t.enabled) continue;
                    if (t.expires_at_ms > 0 && now > t.expires_at_ms) continue;
                    if (ct_equal(t.token_hash, h)) {
                        AuthIdentity id;
                        id.authenticated = true;
                        id.is_admin      = (u.role == "admin");
                        id.auth_method   = "api_token";
                        id.user_id       = u.id;
                        id.username      = u.username;
                        id.display_name  = u.display_name.empty() ? u.username : u.display_name;
                        id.role          = u.role;
                        id.token_id      = t.id;
                        id.token_name    = t.name;
                        id.token_prefix  = t.prefix;
                        return id;
                    }
                }
            }
        }
        AuthIdentity anon;
        anon.auth_method = "anonymous";
        anon.username = "anonymous";
        return anon;
    }

    static bool model_matches_allowlist(const std::vector<std::string>& allowlist,
                                        const std::string& requested_model,
                                        const std::string& resolved_model = "") {
        if (allowlist.empty()) return true;
        if (requested_model.empty() && resolved_model.empty()) return true;
        std::string req_l = to_lower_copy(requested_model);
        std::string res_l = to_lower_copy(resolved_model);
        auto matches_one = [](const std::string& pat_l, const std::string& target_l) -> bool {
            if (target_l.empty()) return false;
            if (pat_l == "*") return true;
            if (!pat_l.empty() && pat_l.back() == '*') {
                std::string pfx = pat_l.substr(0, pat_l.size() - 1);
                return target_l.rfind(pfx, 0) == 0;
            }
            return target_l == pat_l;
        };
        for (const auto& pat : allowlist) {
            std::string pl = to_lower_copy(pat);
            if (pl.empty()) continue;
            if (matches_one(pl, req_l) || matches_one(pl, res_l)) return true;
        }
        return false;
    }

    static std::vector<std::string> parse_allowed_models(const JsonVal& v) {
        std::vector<std::string> out;
        auto push_clean = [&](std::string s) {
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
            while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
            if (s.empty()) return;
            for (const auto& ex : out) {
                if (to_lower_copy(ex) == to_lower_copy(s)) return;
            }
            out.push_back(std::move(s));
        };
        if (v.type == JsonVal::J_ARR) {
            for (const auto& item : v.arr) {
                if (item.type == JsonVal::J_STR) push_clean(item.str);
            }
        } else if (v.type == JsonVal::J_STR) {
            size_t pos = 0;
            while (pos < v.str.size()) {
                size_t comma = v.str.find(',', pos);
                if (comma == std::string::npos) comma = v.str.size();
                push_clean(v.str.substr(pos, comma - pos));
                pos = comma + 1;
            }
        }
        return out;
    }

    // Authenticate, enforce model allowlist, and check sliding-window RPM/TPM + quotas on /v1/* calls.
    AuthCheckResult authenticate_v1(const std::map<std::string, std::string>& headers_lower,
                                    const std::string& requested_model = "",
                                    const std::string& resolved_model = "",
                                    bool record_rpm_hit = true) {
        std::lock_guard<std::mutex> lk(mu_);
        AuthCheckResult res;
        int64_t now = now_epoch_ms();

        std::string bearer = extract_bearer_or_apikey(headers_lower);
        std::string cookie_sess = extract_cookie_value(headers_lower, "helios_session");

        // 1. Try API token (Bearer / X-Api-Key)
        if (!bearer.empty() && bearer.rfind("hlss_", 0) != 0) {
            std::string h = sha256_hex(bearer);
            for (auto& u : users_) {
                for (const auto& t : u.tokens) {
                    if (ct_equal(t.token_hash, h)) {
                        res.identity.user_id      = u.id;
                        res.identity.username     = u.username;
                        res.identity.display_name = u.display_name.empty() ? u.username : u.display_name;
                        res.identity.role         = u.role;
                        res.identity.token_id     = t.id;
                        res.identity.token_name   = t.name;
                        res.identity.token_prefix = t.prefix;
                        if (!u.enabled) {
                            res.allowed = false;
                            res.http_status = 403;
                            res.error_type = "user_disabled";
                            res.error_message = "User account '" + u.username + "' is disabled.";
                            return res;
                        }
                        if (!t.enabled) {
                            res.allowed = false;
                            res.http_status = 401;
                            res.error_type = "invalid_api_key";
                            res.error_message = "API token '" + t.prefix + "' has been revoked.";
                            return res;
                        }
                        if (t.expires_at_ms > 0 && now > t.expires_at_ms) {
                            res.allowed = false;
                            res.http_status = 401;
                            res.error_type = "token_expired";
                            res.error_message = "API token '" + t.prefix + "' has expired.";
                            return res;
                        }
                        // Model allowlist check (user-level AND token-level)
                        if (!model_matches_allowlist(u.allowed_models, requested_model, resolved_model)) {
                            res.allowed = false;
                            res.http_status = 403;
                            res.error_type = "model_not_allowed";
                            res.error_message = "User '" + u.username + "' is not permitted to access model '" +
                                                (!resolved_model.empty() ? resolved_model : requested_model) + "'.";
                            return res;
                        }
                        if (!model_matches_allowlist(t.allowed_models, requested_model, resolved_model)) {
                            res.allowed = false;
                            res.http_status = 403;
                            res.error_type = "model_not_allowed";
                            res.error_message = "API token '" + t.name + "' is not permitted to access model '" +
                                                (!resolved_model.empty() ? resolved_model : requested_model) + "'.";
                            return res;
                        }
                        if (!check_quota_locked(u, res.error_message)) {
                            res.allowed = false;
                            res.http_status = 429;
                            res.error_type = "rate_limit_exceeded";
                            res.retry_after_sec = 60;
                            return res;
                        }
                        if (!check_rate_limits_locked(u, &t, now, record_rpm_hit, res)) {
                            return res;
                        }
                        res.allowed = true;
                        res.identity.authenticated = true;
                        res.identity.is_admin      = (u.role == "admin");
                        res.identity.auth_method   = "api_token";
                        return res;
                    }
                }
            }
            // Presented an hls_ key that wasn't found -> always 401 so revoked/typos are caught immediately!
            if (bearer.rfind("hls_", 0) == 0 || settings_.require_api_auth) {
                res.allowed = false;
                res.http_status = 401;
                res.error_type = "invalid_api_key";
                res.error_message = "Invalid API token.";
                return res;
            }
        }

        // 2. Try Web UI session (cookie or Bearer hlss_...) so built-in Playground/Studio works cleanly
        std::string sess_tok = (bearer.rfind("hlss_", 0) == 0) ? bearer : cookie_sess;
        if (!sess_tok.empty()) {
            AuthIdentity id = resolve_session_locked(sess_tok);
            if (id.authenticated) {
                res.identity = id;
                auto* u = find_user_locked(id.user_id);
                if (u) {
                    if (!model_matches_allowlist(u->allowed_models, requested_model, resolved_model)) {
                        res.allowed = false;
                        res.http_status = 403;
                        res.error_type = "model_not_allowed";
                        res.error_message = "User '" + u->username + "' is not permitted to access model '" +
                                            (!resolved_model.empty() ? resolved_model : requested_model) + "'.";
                        return res;
                    }
                    if (!check_quota_locked(*u, res.error_message)) {
                        res.allowed = false;
                        res.http_status = 429;
                        res.error_type = "rate_limit_exceeded";
                        res.retry_after_sec = 60;
                        return res;
                    }
                    if (!check_rate_limits_locked(*u, nullptr, now, record_rpm_hit, res)) {
                        return res;
                    }
                }
                res.allowed = true;
                return res;
            }
        }

        // 3. No valid credentials provided
        if (settings_.require_api_auth) {
            res.allowed = false;
            res.http_status = 401;
            res.error_type = "authentication_required";
            res.error_message = "Missing or invalid Authorization Bearer token. Create a token in Helios Access settings.";
            return res;
        }

        res.allowed = true;
        res.identity.auth_method = "anonymous";
        res.identity.username = "anonymous";
        return res;
    }

    void record_usage(const AuthIdentity& id, int64_t prompt_tokens, int64_t completion_tokens) {
        if (!id.authenticated || id.user_id.empty()) return;
        std::lock_guard<std::mutex> lk(mu_);
        auto* u = find_user_locked(id.user_id);
        if (!u) return;

        int64_t p = std::max<int64_t>(0, prompt_tokens);
        int64_t c = std::max<int64_t>(0, completion_tokens);
        int64_t tot = p + c;
        int64_t now = now_epoch_ms();
        std::string day = current_utc_day();
        std::string mon = current_utc_month();

        if (u->usage.daily_day != day) {
            u->usage.daily_day = day;
            u->usage.daily_tokens = 0;
        }
        if (u->usage.monthly_month != mon) {
            u->usage.monthly_month = mon;
            u->usage.monthly_tokens = 0;
        }
        u->usage.total_requests    += 1;
        u->usage.prompt_tokens     += p;
        u->usage.completion_tokens += c;
        u->usage.total_tokens      += tot;
        u->usage.daily_tokens      += tot;
        u->usage.monthly_tokens    += tot;
        u->usage.last_used_ms       = now;
        if (tot > 0) {
            auto& uw = user_windows_[u->id];
            uw.tok_events.push_back({now, tot});
            prune_window_locked(uw, now);
        }

        if (!id.token_id.empty()) {
            for (auto& t : u->tokens) {
                if (t.id == id.token_id) {
                    t.total_requests    += 1;
                    t.prompt_tokens     += p;
                    t.completion_tokens += c;
                    t.total_tokens      += tot;
                    t.last_used_ms       = now;
                    if (tot > 0) {
                        auto& tw = token_windows_[t.id];
                        tw.tok_events.push_back({now, tot});
                        prune_window_locked(tw, now);
                    }
                    break;
                }
            }
        }
        save_locked();
    }

    // Login with username + password, returning a new session token (hlss_...)
    bool login(const std::string& username, const std::string& password,
               std::string& session_token_out, AuthIdentity& identity_out, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string uname_l = to_lower_copy(username);
        for (const auto& u : users_) {
            if (to_lower_copy(u.username) == uname_l) {
                if (!u.enabled) {
                    err_out = "User account is disabled.";
                    return false;
                }
                if (u.password_hash.empty() || !verify_password(password, u.password_hash)) {
                    err_out = "Invalid username or password.";
                    return false;
                }
                prune_sessions_locked();
                session_token_out = "hlss_" + random_hex(32);
                UiSessionRecord s;
                s.token_hash = sha256_hex(session_token_out);
                s.user_id = u.id;
                s.created_at_ms = now_epoch_ms();
                s.expires_at_ms = s.created_at_ms + 7LL * 24LL * 3600LL * 1000LL;
                sessions_.push_back(std::move(s));
                save_locked();

                identity_out.authenticated = true;
                identity_out.is_admin      = (u.role == "admin");
                identity_out.auth_method   = "session";
                identity_out.user_id       = u.id;
                identity_out.username      = u.username;
                identity_out.display_name  = u.display_name.empty() ? u.username : u.display_name;
                identity_out.role          = u.role;
                return true;
            }
        }
        err_out = "Invalid username or password.";
        return false;
    }

    void logout(const std::map<std::string, std::string>& headers_lower) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string tok = extract_cookie_value(headers_lower, "helios_session");
        if (tok.empty()) {
            std::string b = extract_bearer_or_apikey(headers_lower);
            if (b.rfind("hlss_", 0) == 0) tok = b;
        }
        if (tok.empty()) return;
        std::string h = sha256_hex(tok);
        sessions_.erase(std::remove_if(sessions_.begin(), sessions_.end(),
                                       [&](const UiSessionRecord& s) { return ct_equal(s.token_hash, h); }),
                        sessions_.end());
        save_locked();
    }

    bool get_user_by_id(const std::string& user_id, UserRecord& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& u : users_) {
            if (u.id == user_id) {
                out = u;
                return true;
            }
        }
        return false;
    }

    // Self-service credential & profile update for an authenticated user.
    // Requires current_password verification whenever a password is already set.
    bool update_self_credentials(const std::string& user_id, const JsonVal& body,
                                 UserRecord& out, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* u = find_user_locked(user_id);
        if (!u) { err_out = "User not found."; return false; }

        if (body.has("username") && body.at("username").type == JsonVal::J_STR) {
            std::string uname = body.at("username").str;
            if (!validate_username_locked(uname, u->id, err_out)) return false;
            u->username = uname;
        }
        if (body.has("display_name") && body.at("display_name").type == JsonVal::J_STR) {
            u->display_name = body.at("display_name").str.empty() ? u->username : body.at("display_name").str;
        }
        if (body.has("notes") && body.at("notes").type == JsonVal::J_STR) {
            u->notes = body.at("notes").str;
        }
        std::string new_pw;
        if (body.has("new_password") && body.at("new_password").type == JsonVal::J_STR) {
            new_pw = body.at("new_password").str;
        } else if (body.has("password") && body.at("password").type == JsonVal::J_STR) {
            new_pw = body.at("password").str;
        }
        if (!new_pw.empty()) {
            if (new_pw.size() < 4) {
                err_out = "New password must be at least 4 characters.";
                return false;
            }
            if (!u->password_hash.empty()) {
                std::string cur_pw = (body.has("current_password") && body.at("current_password").type == JsonVal::J_STR)
                                         ? body.at("current_password").str : "";
                if (!verify_password(cur_pw, u->password_hash)) {
                    err_out = "Current password is incorrect.";
                    return false;
                }
            }
            u->password_hash = hash_password(new_pw);
        }
        out = *u;
        save_locked();
        return true;
    }

    // ---- User CRUD ----
    bool create_user(const JsonVal& body, UserRecord& out, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        std::string uname = (body.has("username") && body.at("username").type == JsonVal::J_STR) ? body.at("username").str : "";
        if (!validate_username_locked(uname, "", err_out)) return false;

        UserRecord u;
        u.id = "usr_" + random_hex(8);
        u.username = uname;
        u.display_name = (body.has("display_name") && body.at("display_name").type == JsonVal::J_STR && !body.at("display_name").str.empty())
                             ? body.at("display_name").str : uname;
        std::string role = (body.has("role") && body.at("role").type == JsonVal::J_STR) ? body.at("role").str : "user";
        u.role = (role == "admin") ? "admin" : "user";
        u.enabled = !(body.has("enabled") && body.at("enabled").type == JsonVal::J_BOOL) || body.at("enabled").b;
        if (body.has("password") && body.at("password").type == JsonVal::J_STR && !body.at("password").str.empty()) {
            u.password_hash = hash_password(body.at("password").str);
        }
        if (body.has("notes") && body.at("notes").type == JsonVal::J_STR) {
            u.notes = body.at("notes").str;
        }
        if (body.has("quota") && body.at("quota").type == JsonVal::J_OBJ) {
            const auto& q = body.at("quota");
            if (q.has("daily_token_limit")   && q.at("daily_token_limit").type == JsonVal::J_NUM)   u.quota.daily_token_limit   = std::max<int64_t>(0, int64_t(q.at("daily_token_limit").num));
            if (q.has("monthly_token_limit") && q.at("monthly_token_limit").type == JsonVal::J_NUM) u.quota.monthly_token_limit = std::max<int64_t>(0, int64_t(q.at("monthly_token_limit").num));
            if (q.has("total_token_limit")   && q.at("total_token_limit").type == JsonVal::J_NUM)   u.quota.total_token_limit   = std::max<int64_t>(0, int64_t(q.at("total_token_limit").num));
            if (q.has("rpm_limit")           && q.at("rpm_limit").type == JsonVal::J_NUM)           u.quota.rpm_limit           = std::max<int64_t>(0, int64_t(q.at("rpm_limit").num));
            if (q.has("tpm_limit")           && q.at("tpm_limit").type == JsonVal::J_NUM)           u.quota.tpm_limit           = std::max<int64_t>(0, int64_t(q.at("tpm_limit").num));
        }
        if (body.has("allowed_models")) {
            u.allowed_models = parse_allowed_models(body.at("allowed_models"));
        }
        u.created_at_ms = now_epoch_ms();
        u.usage.daily_day = current_utc_day();
        u.usage.monthly_month = current_utc_month();

        users_.push_back(u);
        out = u;
        save_locked();
        return true;
    }

    bool update_user(const std::string& user_id, const JsonVal& body, UserRecord& out, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* u = find_user_locked(user_id);
        if (!u) { err_out = "User not found."; return false; }

        UserRecord backup = *u;
        if (body.has("username") && body.at("username").type == JsonVal::J_STR && !body.at("username").str.empty()) {
            std::string uname = body.at("username").str;
            if (!validate_username_locked(uname, u->id, err_out)) return false;
            u->username = uname;
        }
        if (body.has("display_name") && body.at("display_name").type == JsonVal::J_STR) u->display_name = body.at("display_name").str;
        if (body.has("role") && body.at("role").type == JsonVal::J_STR) u->role = (body.at("role").str == "admin") ? "admin" : "user";
        if (body.has("enabled") && body.at("enabled").type == JsonVal::J_BOOL) u->enabled = body.at("enabled").b;
        if (body.has("notes") && body.at("notes").type == JsonVal::J_STR) u->notes = body.at("notes").str;
        if (body.has("password") && body.at("password").type == JsonVal::J_STR && !body.at("password").str.empty()) {
            u->password_hash = hash_password(body.at("password").str);
        }
        if (body.has("quota") && body.at("quota").type == JsonVal::J_OBJ) {
            const auto& q = body.at("quota");
            if (q.has("daily_token_limit")   && q.at("daily_token_limit").type == JsonVal::J_NUM)   u->quota.daily_token_limit   = std::max<int64_t>(0, int64_t(q.at("daily_token_limit").num));
            if (q.has("monthly_token_limit") && q.at("monthly_token_limit").type == JsonVal::J_NUM) u->quota.monthly_token_limit = std::max<int64_t>(0, int64_t(q.at("monthly_token_limit").num));
            if (q.has("total_token_limit")   && q.at("total_token_limit").type == JsonVal::J_NUM)   u->quota.total_token_limit   = std::max<int64_t>(0, int64_t(q.at("total_token_limit").num));
            if (q.has("rpm_limit")           && q.at("rpm_limit").type == JsonVal::J_NUM)           u->quota.rpm_limit           = std::max<int64_t>(0, int64_t(q.at("rpm_limit").num));
            if (q.has("tpm_limit")           && q.at("tpm_limit").type == JsonVal::J_NUM)           u->quota.tpm_limit           = std::max<int64_t>(0, int64_t(q.at("tpm_limit").num));
        }
        if (body.has("allowed_models")) {
            u->allowed_models = parse_allowed_models(body.at("allowed_models"));
        }
        if (settings_.require_ui_auth && !has_admin_with_password_locked()) {
            *u = backup;
            err_out = "Cannot remove or disable the last admin with a password while Web UI authentication is enabled.";
            return false;
        }
        if (!u->enabled) {
            sessions_.erase(std::remove_if(sessions_.begin(), sessions_.end(),
                                           [&](const UiSessionRecord& s) { return s.user_id == user_id; }),
                            sessions_.end());
        }
        out = *u;
        save_locked();
        return true;
    }

    bool delete_user(const std::string& user_id, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = std::find_if(users_.begin(), users_.end(), [&](const UserRecord& u) { return u.id == user_id; });
        if (it == users_.end()) { err_out = "User not found."; return false; }

        UserRecord removed = *it;
        users_.erase(it);
        if (settings_.require_ui_auth && !has_admin_with_password_locked()) {
            users_.push_back(std::move(removed));
            err_out = "Cannot delete the last admin user with a password while Web UI authentication is enabled.";
            return false;
        }
        sessions_.erase(std::remove_if(sessions_.begin(), sessions_.end(),
                                       [&](const UiSessionRecord& s) { return s.user_id == user_id; }),
                        sessions_.end());
        save_locked();
        return true;
    }

    bool reset_user_usage(const std::string& user_id, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* u = find_user_locked(user_id);
        if (!u) { err_out = "User not found."; return false; }
        u->usage = UserUsage{};
        u->usage.daily_day = current_utc_day();
        u->usage.monthly_month = current_utc_month();
        user_windows_.erase(u->id);
        for (auto& t : u->tokens) {
            t.total_requests = 0;
            t.prompt_tokens = 0;
            t.completion_tokens = 0;
            t.total_tokens = 0;
            token_windows_.erase(t.id);
        }
        save_locked();
        return true;
    }

    // ---- Token CRUD per User ----
    bool create_token(const std::string& user_id, const JsonVal& body,
                      ApiTokenRecord& tok_out, std::string& plaintext_out, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* u = find_user_locked(user_id);
        if (!u) { err_out = "User not found."; return false; }

        std::string name = (body.has("name") && body.at("name").type == JsonVal::J_STR && !body.at("name").str.empty())
                               ? body.at("name").str : "API Token";
        int64_t expires_at_ms = 0;
        if (body.has("expires_in_days") && body.at("expires_in_days").type == JsonVal::J_NUM && body.at("expires_in_days").num > 0) {
            expires_at_ms = now_epoch_ms() + int64_t(body.at("expires_in_days").num * 86400.0 * 1000.0);
        }

        std::string secret = "hls_" + random_hex(24); // 48 hex chars = 192 bits entropy
        ApiTokenRecord t;
        t.id            = "tok_" + random_hex(8);
        t.name          = name;
        t.prefix        = secret.substr(0, 12) + "..." + secret.substr(secret.size() - 4);
        t.token_hash    = sha256_hex(secret);
        t.enabled       = true;
        t.expires_at_ms = expires_at_ms;
        t.created_at_ms = now_epoch_ms();
        if (body.has("rpm_limit") && body.at("rpm_limit").type == JsonVal::J_NUM) {
            t.rpm_limit = std::max<int64_t>(0, int64_t(body.at("rpm_limit").num));
        }
        if (body.has("tpm_limit") && body.at("tpm_limit").type == JsonVal::J_NUM) {
            t.tpm_limit = std::max<int64_t>(0, int64_t(body.at("tpm_limit").num));
        }
        if (body.has("allowed_models")) {
            t.allowed_models = parse_allowed_models(body.at("allowed_models"));
        }

        u->tokens.push_back(t);
        tok_out = t;
        plaintext_out = secret;
        save_locked();
        return true;
    }

    bool toggle_token(const std::string& user_id, const std::string& token_id, bool set_enabled, bool enabled_val,
                      ApiTokenRecord& tok_out, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* u = find_user_locked(user_id);
        if (!u) { err_out = "User not found."; return false; }
        for (auto& t : u->tokens) {
            if (t.id == token_id) {
                t.enabled = set_enabled ? enabled_val : !t.enabled;
                tok_out = t;
                save_locked();
                return true;
            }
        }
        err_out = "Token not found.";
        return false;
    }

    bool delete_token(const std::string& user_id, const std::string& token_id, std::string& err_out) {
        std::lock_guard<std::mutex> lk(mu_);
        auto* u = find_user_locked(user_id);
        if (!u) { err_out = "User not found."; return false; }
        auto it = std::find_if(u->tokens.begin(), u->tokens.end(), [&](const ApiTokenRecord& t) { return t.id == token_id; });
        if (it == u->tokens.end()) { err_out = "Token not found."; return false; }
        u->tokens.erase(it);
        save_locked();
        return true;
    }

    static std::string str_array_json(const std::vector<std::string>& items) {
        std::ostringstream o;
        o << "[";
        for (size_t i = 0; i < items.size(); ++i) {
            if (i) o << ",";
            o << "\"" << json_escape(items[i]) << "\"";
        }
        o << "]";
        return o.str();
    }

    // ---- JSON Serialization (Public API views, NEVER expose hashes/secrets!) ----
    static std::string token_public_json(const ApiTokenRecord& t) {
        std::ostringstream o;
        o << "{\"id\":\"" << json_escape(t.id) << "\""
          << ",\"name\":\"" << json_escape(t.name) << "\""
          << ",\"prefix\":\"" << json_escape(t.prefix) << "\""
          << ",\"enabled\":" << (t.enabled ? "true" : "false")
          << ",\"expires_at_ms\":" << t.expires_at_ms
          << ",\"created_at_ms\":" << t.created_at_ms
          << ",\"last_used_ms\":" << t.last_used_ms
          << ",\"total_requests\":" << t.total_requests
          << ",\"prompt_tokens\":" << t.prompt_tokens
          << ",\"completion_tokens\":" << t.completion_tokens
          << ",\"total_tokens\":" << t.total_tokens
          << ",\"rpm_limit\":" << t.rpm_limit
          << ",\"tpm_limit\":" << t.tpm_limit
          << ",\"allowed_models\":" << str_array_json(t.allowed_models) << "}";
        return o.str();
    }

    static std::string user_public_json(const UserRecord& u) {
        std::string today = current_utc_day();
        std::string mon   = current_utc_month();
        int64_t daily_toks   = (u.usage.daily_day == today) ? u.usage.daily_tokens : 0;
        int64_t monthly_toks = (u.usage.monthly_month == mon) ? u.usage.monthly_tokens : 0;
        std::ostringstream o;
        o << "{\"id\":\"" << json_escape(u.id) << "\""
          << ",\"username\":\"" << json_escape(u.username) << "\""
          << ",\"display_name\":\"" << json_escape(u.display_name) << "\""
          << ",\"role\":\"" << json_escape(u.role) << "\""
          << ",\"enabled\":" << (u.enabled ? "true" : "false")
          << ",\"has_password\":" << (!u.password_hash.empty() ? "true" : "false")
          << ",\"notes\":\"" << json_escape(u.notes) << "\""
          << ",\"created_at_ms\":" << u.created_at_ms
          << ",\"allowed_models\":" << str_array_json(u.allowed_models)
          << ",\"quota\":{\"daily_token_limit\":" << u.quota.daily_token_limit
          << ",\"monthly_token_limit\":" << u.quota.monthly_token_limit
          << ",\"total_token_limit\":" << u.quota.total_token_limit
          << ",\"rpm_limit\":" << u.quota.rpm_limit
          << ",\"tpm_limit\":" << u.quota.tpm_limit << "}"
          << ",\"usage\":{\"total_requests\":" << u.usage.total_requests
          << ",\"prompt_tokens\":" << u.usage.prompt_tokens
          << ",\"completion_tokens\":" << u.usage.completion_tokens
          << ",\"total_tokens\":" << u.usage.total_tokens
          << ",\"daily_tokens\":" << daily_toks
          << ",\"monthly_tokens\":" << monthly_toks
          << ",\"last_used_ms\":" << u.usage.last_used_ms << "}"
          << ",\"tokens\":[";
        for (size_t i = 0; i < u.tokens.size(); ++i) {
            if (i) o << ",";
            o << token_public_json(u.tokens[i]);
        }
        o << "]}";
        return o.str();
    }

    std::string list_users_json(const std::string& only_user_id = "") const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "{\"users\":[";
        bool first = true;
        for (const auto& u : users_) {
            if (!only_user_id.empty() && u.id != only_user_id) continue;
            if (!first) o << ",";
            first = false;
            o << user_public_json(u);
        }
        o << "]}";
        return o.str();
    }

    std::string auth_status_json(const AuthIdentity& id) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "{\"require_api_auth\":" << (settings_.require_api_auth ? "true" : "false")
          << ",\"require_ui_auth\":" << (settings_.require_ui_auth ? "true" : "false")
          << ",\"log_prompts\":" << (settings_.log_prompts ? "true" : "false")
          << ",\"log_max_entries\":" << settings_.log_max_entries
          << ",\"log_max_body_chars\":" << settings_.log_max_body_chars
          << ",\"log_max_file_mb\":" << settings_.log_max_file_mb
          << ",\"log_max_backups\":" << settings_.log_max_backups
          << ",\"log_retention_days\":" << settings_.log_retention_days
          << ",\"has_admin_with_password\":" << (has_admin_with_password_locked() ? "true" : "false")
          << ",\"user_count\":" << users_.size()
          << ",\"authenticated\":" << (id.authenticated ? "true" : "false");
        if (id.authenticated) {
            o << ",\"user\":{\"id\":\"" << json_escape(id.user_id) << "\""
              << ",\"username\":\"" << json_escape(id.username) << "\""
              << ",\"display_name\":\"" << json_escape(id.display_name) << "\""
              << ",\"role\":\"" << json_escape(id.role) << "\""
              << ",\"auth_method\":\"" << json_escape(id.auth_method) << "\"}";
        } else {
            o << ",\"user\":null";
        }
        o << "}";
        return o.str();
    }

private:
    struct RateWindow {
        std::deque<int64_t> req_ts;
        std::deque<std::pair<int64_t, int64_t>> tok_events;
    };

    mutable std::mutex           mu_;
    AuthSettings                 settings_;
    std::vector<UserRecord>      users_;
    std::vector<UiSessionRecord> sessions_;
    std::unordered_map<std::string, RateWindow> user_windows_;
    std::unordered_map<std::string, RateWindow> token_windows_;

    static constexpr int64_t kRateWindowMs = 60000;

    static void prune_window_locked(RateWindow& w, int64_t now_ms) {
        int64_t cutoff = now_ms - kRateWindowMs;
        while (!w.req_ts.empty() && w.req_ts.front() <= cutoff) w.req_ts.pop_front();
        while (!w.tok_events.empty() && w.tok_events.front().first <= cutoff) w.tok_events.pop_front();
    }

    static int64_t sum_window_tokens(const RateWindow& w) {
        int64_t s = 0;
        for (const auto& ev : w.tok_events) s += ev.second;
        return s;
    }

    bool check_rate_limits_locked(const UserRecord& u, const ApiTokenRecord* tok,
                                  int64_t now_ms, bool record_rpm_hit, AuthCheckResult& res) {
        auto check_one = [&](RateWindow& w, int64_t rpm_lim, int64_t tpm_lim, const std::string& scope) -> bool {
            prune_window_locked(w, now_ms);
            if (rpm_lim > 0) {
                int64_t cur_rpm = int64_t(w.req_ts.size());
                if (cur_rpm >= rpm_lim) {
                    int64_t oldest = w.req_ts.empty() ? now_ms : w.req_ts.front();
                    int retry_s = int(std::max<int64_t>(1, (oldest + kRateWindowMs - now_ms + 999) / 1000));
                    res.allowed = false;
                    res.http_status = 429;
                    res.error_type = "rate_limit_exceeded";
                    res.retry_after_sec = retry_s;
                    res.limit_rpm = rpm_lim;
                    res.remaining_rpm = 0;
                    res.error_message = scope + " RPM limit exceeded (" + std::to_string(cur_rpm) +
                                        " / " + std::to_string(rpm_lim) + " requests per minute). Retry in " +
                                        std::to_string(retry_s) + "s.";
                    return false;
                }
                if (res.limit_rpm == 0 || rpm_lim < res.limit_rpm) {
                    res.limit_rpm = rpm_lim;
                    res.remaining_rpm = std::max<int64_t>(0, rpm_lim - cur_rpm - (record_rpm_hit ? 1 : 0));
                }
            }
            if (tpm_lim > 0) {
                int64_t cur_tpm = sum_window_tokens(w);
                if (cur_tpm >= tpm_lim) {
                    int64_t oldest = w.tok_events.empty() ? now_ms : w.tok_events.front().first;
                    int retry_s = int(std::max<int64_t>(1, (oldest + kRateWindowMs - now_ms + 999) / 1000));
                    res.allowed = false;
                    res.http_status = 429;
                    res.error_type = "rate_limit_exceeded";
                    res.retry_after_sec = retry_s;
                    res.limit_tpm = tpm_lim;
                    res.remaining_tpm = 0;
                    res.error_message = scope + " TPM limit exceeded (" + std::to_string(cur_tpm) +
                                        " / " + std::to_string(tpm_lim) + " tokens per minute). Retry in " +
                                        std::to_string(retry_s) + "s.";
                    return false;
                }
                if (res.limit_tpm == 0 || tpm_lim < res.limit_tpm) {
                    res.limit_tpm = tpm_lim;
                    res.remaining_tpm = std::max<int64_t>(0, tpm_lim - cur_tpm);
                }
            }
            return true;
        };

        auto& uw = user_windows_[u.id];
        if (!check_one(uw, u.quota.rpm_limit, u.quota.tpm_limit, "User '" + u.username + "'")) {
            return false;
        }
        if (tok && (tok->rpm_limit > 0 || tok->tpm_limit > 0)) {
            auto& tw = token_windows_[tok->id];
            if (!check_one(tw, tok->rpm_limit, tok->tpm_limit, "API token '" + tok->name + "'")) {
                return false;
            }
        }
        if (record_rpm_hit) {
            if (u.quota.rpm_limit > 0) uw.req_ts.push_back(now_ms);
            if (tok && tok->rpm_limit > 0) token_windows_[tok->id].req_ts.push_back(now_ms);
        }
        return true;
    }

    UserRecord* find_user_locked(const std::string& id) {
        for (auto& u : users_) if (u.id == id) return &u;
        return nullptr;
    }

    bool validate_username_locked(std::string& uname, const std::string& ignore_user_id, std::string& err_out) const {
        while (!uname.empty() && std::isspace(static_cast<unsigned char>(uname.front()))) uname.erase(uname.begin());
        while (!uname.empty() && std::isspace(static_cast<unsigned char>(uname.back()))) uname.pop_back();
        if (uname.empty() || uname.size() > 64) {
            err_out = "Username must be 1..64 characters.";
            return false;
        }
        for (char c : uname) {
            if (!(std::isalnum(static_cast<unsigned char>(c)) || c == '-' || c == '_' || c == '.' || c == '@')) {
                err_out = "Username may only contain letters, digits, and - _ . @";
                return false;
            }
        }
        std::string uname_l = to_lower_copy(uname);
        if (uname_l == "anonymous") {
            err_out = "Username 'anonymous' is reserved.";
            return false;
        }
        for (const auto& u : users_) {
            if (u.id != ignore_user_id && to_lower_copy(u.username) == uname_l) {
                err_out = "User '" + uname + "' already exists.";
                return false;
            }
        }
        return true;
    }

    bool has_admin_with_password_locked() const {
        for (const auto& u : users_) {
            if (u.enabled && u.role == "admin" && !u.password_hash.empty()) return true;
        }
        return false;
    }

    void prune_sessions_locked() {
        int64_t now = now_epoch_ms();
        sessions_.erase(std::remove_if(sessions_.begin(), sessions_.end(),
                                       [&](const UiSessionRecord& s) { return s.expires_at_ms > 0 && now > s.expires_at_ms; }),
                        sessions_.end());
        if (sessions_.size() > 128) {
            sessions_.erase(sessions_.begin(), sessions_.begin() + (sessions_.size() - 128));
        }
    }

    AuthIdentity resolve_session_locked(const std::string& session_tok) const {
        std::string h = sha256_hex(session_tok);
        int64_t now = now_epoch_ms();
        for (const auto& s : sessions_) {
            if (s.expires_at_ms > 0 && now > s.expires_at_ms) continue;
            if (ct_equal(s.token_hash, h)) {
                for (const auto& u : users_) {
                    if (u.id == s.user_id && u.enabled) {
                        AuthIdentity id;
                        id.authenticated = true;
                        id.is_admin      = (u.role == "admin");
                        id.auth_method   = "session";
                        id.user_id       = u.id;
                        id.username      = u.username;
                        id.display_name  = u.display_name.empty() ? u.username : u.display_name;
                        id.role          = u.role;
                        return id;
                    }
                }
            }
        }
        return {};
    }

    static bool check_quota_locked(UserRecord& u, std::string& err_out) {
        std::string day = current_utc_day();
        std::string mon = current_utc_month();
        if (u.usage.daily_day != day) {
            u.usage.daily_day = day;
            u.usage.daily_tokens = 0;
        }
        if (u.usage.monthly_month != mon) {
            u.usage.monthly_month = mon;
            u.usage.monthly_tokens = 0;
        }
        if (u.quota.daily_token_limit > 0 && u.usage.daily_tokens >= u.quota.daily_token_limit) {
            err_out = "Daily token quota exceeded (" + std::to_string(u.usage.daily_tokens) +
                      " / " + std::to_string(u.quota.daily_token_limit) + " tokens).";
            return false;
        }
        if (u.quota.monthly_token_limit > 0 && u.usage.monthly_tokens >= u.quota.monthly_token_limit) {
            err_out = "Monthly token quota exceeded (" + std::to_string(u.usage.monthly_tokens) +
                      " / " + std::to_string(u.quota.monthly_token_limit) + " tokens).";
            return false;
        }
        if (u.quota.total_token_limit > 0 && u.usage.total_tokens >= u.quota.total_token_limit) {
            err_out = "Total token quota exceeded (" + std::to_string(u.usage.total_tokens) +
                      " / " + std::to_string(u.quota.total_token_limit) + " tokens).";
            return false;
        }
        return true;
    }

    bool load_locked() {
        if (file_path.empty()) return false;
        std::ifstream ifs(file_path);
        if (!ifs) return true; // Fresh install — no users.json yet
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (raw.empty()) return true;

        JsonParser jp{raw, 0};
        JsonVal root = jp.parse();
        if (root.type != JsonVal::J_OBJ) return false;

        if (root.has("settings") && root.at("settings").type == JsonVal::J_OBJ) {
            const auto& st = root.at("settings");
            if (st.has("require_api_auth")   && st.at("require_api_auth").type == JsonVal::J_BOOL)   settings_.require_api_auth   = st.at("require_api_auth").b;
            if (st.has("require_ui_auth")    && st.at("require_ui_auth").type == JsonVal::J_BOOL)    settings_.require_ui_auth    = st.at("require_ui_auth").b;
            if (st.has("log_prompts")        && st.at("log_prompts").type == JsonVal::J_BOOL)        settings_.log_prompts        = st.at("log_prompts").b;
            if (st.has("log_max_entries")    && st.at("log_max_entries").type == JsonVal::J_NUM)     settings_.log_max_entries    = std::clamp(int(st.at("log_max_entries").num), 50, 20000);
            if (st.has("log_max_body_chars") && st.at("log_max_body_chars").type == JsonVal::J_NUM)  settings_.log_max_body_chars = std::clamp(int(st.at("log_max_body_chars").num), 2048, 524288);
            if (st.has("log_max_file_mb")    && st.at("log_max_file_mb").type == JsonVal::J_NUM)     settings_.log_max_file_mb    = std::clamp(int(st.at("log_max_file_mb").num), 1, 2048);
            if (st.has("log_max_backups")    && st.at("log_max_backups").type == JsonVal::J_NUM)     settings_.log_max_backups    = std::clamp(int(st.at("log_max_backups").num), 0, 50);
            if (st.has("log_retention_days") && st.at("log_retention_days").type == JsonVal::J_NUM)  settings_.log_retention_days = std::clamp(int(st.at("log_retention_days").num), 0, 3650);
        }

        users_.clear();
        if (root.has("users") && root.at("users").type == JsonVal::J_ARR) {
            for (const auto& uj : root.at("users").arr) {
                if (uj.type != JsonVal::J_OBJ) continue;
                UserRecord u;
                if (uj.has("id")            && uj.at("id").type == JsonVal::J_STR)            u.id            = uj.at("id").str;
                if (uj.has("username")      && uj.at("username").type == JsonVal::J_STR)      u.username      = uj.at("username").str;
                if (uj.has("display_name")  && uj.at("display_name").type == JsonVal::J_STR)  u.display_name  = uj.at("display_name").str;
                if (uj.has("role")          && uj.at("role").type == JsonVal::J_STR)          u.role          = uj.at("role").str;
                if (uj.has("enabled")       && uj.at("enabled").type == JsonVal::J_BOOL)      u.enabled       = uj.at("enabled").b;
                if (uj.has("password_hash") && uj.at("password_hash").type == JsonVal::J_STR) u.password_hash = uj.at("password_hash").str;
                if (uj.has("notes")         && uj.at("notes").type == JsonVal::J_STR)         u.notes         = uj.at("notes").str;
                if (uj.has("created_at_ms") && uj.at("created_at_ms").type == JsonVal::J_NUM) u.created_at_ms = int64_t(uj.at("created_at_ms").num);
                if (uj.has("quota") && uj.at("quota").type == JsonVal::J_OBJ) {
                    const auto& q = uj.at("quota");
                    if (q.has("daily_token_limit"))   u.quota.daily_token_limit   = int64_t(q.at("daily_token_limit").num);
                    if (q.has("monthly_token_limit")) u.quota.monthly_token_limit = int64_t(q.at("monthly_token_limit").num);
                    if (q.has("total_token_limit"))   u.quota.total_token_limit   = int64_t(q.at("total_token_limit").num);
                    if (q.has("rpm_limit"))           u.quota.rpm_limit           = int64_t(q.at("rpm_limit").num);
                    if (q.has("tpm_limit"))           u.quota.tpm_limit           = int64_t(q.at("tpm_limit").num);
                }
                if (uj.has("allowed_models")) {
                    u.allowed_models = parse_allowed_models(uj.at("allowed_models"));
                }
                if (uj.has("usage") && uj.at("usage").type == JsonVal::J_OBJ) {
                    const auto& us = uj.at("usage");
                    if (us.has("total_requests"))    u.usage.total_requests    = int64_t(us.at("total_requests").num);
                    if (us.has("prompt_tokens"))     u.usage.prompt_tokens     = int64_t(us.at("prompt_tokens").num);
                    if (us.has("completion_tokens")) u.usage.completion_tokens = int64_t(us.at("completion_tokens").num);
                    if (us.has("total_tokens"))      u.usage.total_tokens      = int64_t(us.at("total_tokens").num);
                    if (us.has("daily_tokens"))      u.usage.daily_tokens      = int64_t(us.at("daily_tokens").num);
                    if (us.has("daily_day"))         u.usage.daily_day         = us.at("daily_day").str;
                    if (us.has("monthly_tokens"))    u.usage.monthly_tokens    = int64_t(us.at("monthly_tokens").num);
                    if (us.has("monthly_month"))     u.usage.monthly_month     = us.at("monthly_month").str;
                    if (us.has("last_used_ms"))      u.usage.last_used_ms      = int64_t(us.at("last_used_ms").num);
                }
                if (uj.has("tokens") && uj.at("tokens").type == JsonVal::J_ARR) {
                    for (const auto& tj : uj.at("tokens").arr) {
                        if (tj.type != JsonVal::J_OBJ) continue;
                        ApiTokenRecord t;
                        if (tj.has("id"))                t.id                = tj.at("id").str;
                        if (tj.has("name"))              t.name              = tj.at("name").str;
                        if (tj.has("prefix"))            t.prefix            = tj.at("prefix").str;
                        if (tj.has("token_hash"))        t.token_hash        = tj.at("token_hash").str;
                        if (tj.has("enabled"))           t.enabled           = tj.at("enabled").b;
                        if (tj.has("expires_at_ms"))     t.expires_at_ms     = int64_t(tj.at("expires_at_ms").num);
                        if (tj.has("created_at_ms"))     t.created_at_ms     = int64_t(tj.at("created_at_ms").num);
                        if (tj.has("last_used_ms"))      t.last_used_ms      = int64_t(tj.at("last_used_ms").num);
                        if (tj.has("total_requests"))    t.total_requests    = int64_t(tj.at("total_requests").num);
                        if (tj.has("prompt_tokens"))     t.prompt_tokens     = int64_t(tj.at("prompt_tokens").num);
                        if (tj.has("completion_tokens")) t.completion_tokens = int64_t(tj.at("completion_tokens").num);
                        if (tj.has("total_tokens"))      t.total_tokens      = int64_t(tj.at("total_tokens").num);
                        if (tj.has("rpm_limit"))         t.rpm_limit         = int64_t(tj.at("rpm_limit").num);
                        if (tj.has("tpm_limit"))         t.tpm_limit         = int64_t(tj.at("tpm_limit").num);
                        if (tj.has("allowed_models"))    t.allowed_models    = parse_allowed_models(tj.at("allowed_models"));
                        if (!t.id.empty() && !t.token_hash.empty()) u.tokens.push_back(std::move(t));
                    }
                }
                if (!u.id.empty() && !u.username.empty()) users_.push_back(std::move(u));
            }
        }

        sessions_.clear();
        if (root.has("sessions") && root.at("sessions").type == JsonVal::J_ARR) {
            for (const auto& sj : root.at("sessions").arr) {
                if (sj.type != JsonVal::J_OBJ) continue;
                UiSessionRecord s;
                if (sj.has("token_hash"))    s.token_hash    = sj.at("token_hash").str;
                if (sj.has("user_id"))       s.user_id       = sj.at("user_id").str;
                if (sj.has("created_at_ms")) s.created_at_ms = int64_t(sj.at("created_at_ms").num);
                if (sj.has("expires_at_ms")) s.expires_at_ms = int64_t(sj.at("expires_at_ms").num);
                if (!s.token_hash.empty() && !s.user_id.empty()) sessions_.push_back(std::move(s));
            }
            prune_sessions_locked();
        }
        return true;
    }

    void save_locked() const {
        if (file_path.empty()) return;
        std::ostringstream o;
        o << "{\n  \"version\": 1,\n  \"settings\": {"
          << "\"require_api_auth\":" << (settings_.require_api_auth ? "true" : "false")
          << ",\"require_ui_auth\":" << (settings_.require_ui_auth ? "true" : "false")
          << ",\"log_prompts\":" << (settings_.log_prompts ? "true" : "false")
          << ",\"log_max_entries\":" << settings_.log_max_entries
          << ",\"log_max_body_chars\":" << settings_.log_max_body_chars
          << ",\"log_max_file_mb\":" << settings_.log_max_file_mb
          << ",\"log_max_backups\":" << settings_.log_max_backups
          << ",\"log_retention_days\":" << settings_.log_retention_days
          << "},\n  \"users\": [\n";
        for (size_t i = 0; i < users_.size(); ++i) {
            const auto& u = users_[i];
            if (i) o << ",\n";
            o << "    {\"id\":\"" << json_escape(u.id) << "\""
              << ",\"username\":\"" << json_escape(u.username) << "\""
              << ",\"display_name\":\"" << json_escape(u.display_name) << "\""
              << ",\"role\":\"" << json_escape(u.role) << "\""
              << ",\"enabled\":" << (u.enabled ? "true" : "false")
              << ",\"password_hash\":\"" << json_escape(u.password_hash) << "\""
              << ",\"notes\":\"" << json_escape(u.notes) << "\""
              << ",\"created_at_ms\":" << u.created_at_ms
              << ",\"allowed_models\":" << str_array_json(u.allowed_models)
              << ",\"quota\":{\"daily_token_limit\":" << u.quota.daily_token_limit
              << ",\"monthly_token_limit\":" << u.quota.monthly_token_limit
              << ",\"total_token_limit\":" << u.quota.total_token_limit
              << ",\"rpm_limit\":" << u.quota.rpm_limit
              << ",\"tpm_limit\":" << u.quota.tpm_limit << "}"
              << ",\"usage\":{\"total_requests\":" << u.usage.total_requests
              << ",\"prompt_tokens\":" << u.usage.prompt_tokens
              << ",\"completion_tokens\":" << u.usage.completion_tokens
              << ",\"total_tokens\":" << u.usage.total_tokens
              << ",\"daily_tokens\":" << u.usage.daily_tokens
              << ",\"daily_day\":\"" << json_escape(u.usage.daily_day) << "\""
              << ",\"monthly_tokens\":" << u.usage.monthly_tokens
              << ",\"monthly_month\":\"" << json_escape(u.usage.monthly_month) << "\""
              << ",\"last_used_ms\":" << u.usage.last_used_ms << "}"
              << ",\"tokens\":[";
            for (size_t j = 0; j < u.tokens.size(); ++j) {
                const auto& t = u.tokens[j];
                if (j) o << ",";
                o << "{\"id\":\"" << json_escape(t.id) << "\""
                  << ",\"name\":\"" << json_escape(t.name) << "\""
                  << ",\"prefix\":\"" << json_escape(t.prefix) << "\""
                  << ",\"token_hash\":\"" << json_escape(t.token_hash) << "\""
                  << ",\"enabled\":" << (t.enabled ? "true" : "false")
                  << ",\"expires_at_ms\":" << t.expires_at_ms
                  << ",\"created_at_ms\":" << t.created_at_ms
                  << ",\"last_used_ms\":" << t.last_used_ms
                  << ",\"total_requests\":" << t.total_requests
                  << ",\"prompt_tokens\":" << t.prompt_tokens
                  << ",\"completion_tokens\":" << t.completion_tokens
                  << ",\"total_tokens\":" << t.total_tokens
                  << ",\"rpm_limit\":" << t.rpm_limit
                  << ",\"tpm_limit\":" << t.tpm_limit
                  << ",\"allowed_models\":" << str_array_json(t.allowed_models) << "}";
            }
            o << "]}";
        }
        o << "\n  ],\n  \"sessions\": [";
        for (size_t i = 0; i < sessions_.size(); ++i) {
            const auto& s = sessions_[i];
            if (i) o << ",";
            o << "{\"token_hash\":\"" << json_escape(s.token_hash) << "\""
              << ",\"user_id\":\"" << json_escape(s.user_id) << "\""
              << ",\"created_at_ms\":" << s.created_at_ms
              << ",\"expires_at_ms\":" << s.expires_at_ms << "}";
        }
        o << "]\n}\n";
        write_file_atomic_secure(file_path, o.str());
    }
};

// ============================================================================
// AuditLogStore: Persistent JSONL Prompt Request & Response Logger + Review
// ============================================================================
struct AuditLogEntry {
    uint64_t    id = 0;
    int64_t     ts_ms = 0;
    std::string user_id;
    std::string username = "anonymous";
    std::string token_id;
    std::string token_name;
    std::string token_prefix;
    std::string endpoint;
    std::string model;
    std::string client_ip;
    bool        stream = false;
    int         status = 200;
    double      duration_ms = 0.0;
    double      ttft_ms = 0.0;
    int64_t     prompt_tokens = 0;
    int64_t     completion_tokens = 0;
    int64_t     total_tokens = 0;
    int64_t     cached_tokens = 0;
    double      tg_tps = 0.0;
    double      pp_tps = 0.0;
    std::string prompt_preview;
    std::string response_preview;
    std::string request_messages_json; // JSON array of {role, content}
    std::string request_params_json;   // JSON object of generation params
    std::string response_content;
    std::string response_reasoning;
    std::string error_message;
    std::string review_status = "unreviewed"; // "unreviewed" | "approved" | "flagged"
    std::string review_note;
    int64_t     reviewed_at_ms = 0;
};

struct AuditFilter {
    std::string user_id;
    std::string token_id;
    std::string model;
    std::string review_status;
    std::string status_filter; // "ok" | "error" | ""
    std::string query;
    size_t      limit  = 50;
    size_t      offset = 0;
};

inline JsonVal sanitize_json_for_audit(const JsonVal& v, size_t max_str_len = 32768) {
    if (v.type == JsonVal::J_STR) {
        JsonVal out;
        out.type = JsonVal::J_STR;
        if (v.str.rfind("data:image/", 0) == 0 && v.str.size() > 128) {
            out.str = "[image data URL omitted: " + std::to_string(v.str.size()) + " chars]";
        } else if (v.str.size() > max_str_len) {
            out.str = truncate_utf8_safe(v.str, max_str_len) + "... [truncated]";
        } else {
            out.str = v.str;
        }
        return out;
    }
    if (v.type == JsonVal::J_ARR) {
        JsonVal out;
        out.type = JsonVal::J_ARR;
        for (const auto& item : v.arr) out.arr.push_back(sanitize_json_for_audit(item, max_str_len));
        return out;
    }
    if (v.type == JsonVal::J_OBJ) {
        JsonVal out;
        out.type = JsonVal::J_OBJ;
        for (const auto& kv : v.obj) out.obj[kv.first] = sanitize_json_for_audit(kv.second, max_str_len);
        return out;
    }
    return v;
}

inline std::string flatten_message_content(const JsonVal& c) {
    if (c.type == JsonVal::J_STR) return c.str;
    if (c.type == JsonVal::J_ARR) {
        std::string out;
        for (const auto& p : c.arr) {
            if (p.type != JsonVal::J_OBJ) continue;
            std::string pt = (p.has("type") && p.at("type").type == JsonVal::J_STR) ? p.at("type").str : "";
            if (p.has("text") && p.at("text").type == JsonVal::J_STR) {
                if (!out.empty()) out += "\n";
                out += p.at("text").str;
            } else if (pt == "thinking" && p.has("thinking") && p.at("thinking").type == JsonVal::J_STR) {
                if (!out.empty()) out += "\n";
                out += "[thinking] " + p.at("thinking").str;
            } else if (pt == "tool_use" && p.has("name") && p.at("name").type == JsonVal::J_STR) {
                if (!out.empty()) out += "\n";
                out += "[tool_use:" + p.at("name").str + "] " + (p.has("input") ? json_stringify(p.at("input")) : "{}");
            } else if (pt == "tool_result") {
                if (!out.empty()) out += "\n";
                std::string rc = p.has("content") ? flatten_message_content(p.at("content")) : "";
                out += "[tool_result] " + rc;
            } else if (pt == "image_url" || pt == "image" || pt == "input_image") {
                if (!out.empty()) out += "\n";
                out += "[image]";
            }
        }
        return out;
    }
    return "";
}

inline void extract_request_audit_fields(const std::string& endpoint,
                                         const std::string& body,
                                         int max_body_chars,
                                         AuditLogEntry& entry) {
    entry.endpoint = endpoint;
    if (body.empty() || body[0] != '{') {
        entry.prompt_preview = (endpoint.find("audio") != std::string::npos) ? "[audio upload]" : "[binary/form request]";
        entry.request_messages_json = "[]";
        entry.request_params_json = "{}";
        return;
    }

    JsonParser jp{body, 0};
    JsonVal root = jp.parse();
    if (root.type != JsonVal::J_OBJ) {
        entry.request_messages_json = "[]";
        entry.request_params_json = "{}";
        return;
    }

    if (root.has("model") && root.at("model").type == JsonVal::J_STR && entry.model.empty()) {
        entry.model = root.at("model").str;
    }
    if (root.has("stream") && root.at("stream").type == JsonVal::J_BOOL) {
        entry.stream = root.at("stream").b;
    }

    // Extract structured messages or prompt/input
    JsonVal msgs_out;
    msgs_out.type = JsonVal::J_ARR;
    std::string last_user_text;
    std::string first_text;

    if (root.has("system")) {
        std::string sys_txt = flatten_message_content(sanitize_json_for_audit(root.at("system"), size_t(max_body_chars)));
        if (!sys_txt.empty()) {
            if (first_text.empty()) first_text = sys_txt;
            JsonVal mo; mo.type = JsonVal::J_OBJ;
            JsonVal rv; rv.type = JsonVal::J_STR; rv.str = "system"; mo.obj["role"] = std::move(rv);
            JsonVal cv; cv.type = JsonVal::J_STR; cv.str = truncate_utf8_safe(sys_txt, size_t(max_body_chars)); mo.obj["content"] = std::move(cv);
            msgs_out.arr.push_back(std::move(mo));
        }
    }

    if (root.has("messages") && root.at("messages").type == JsonVal::J_ARR) {
        for (const auto& m : root.at("messages").arr) {
            if (m.type != JsonVal::J_OBJ) continue;
            std::string role = (m.has("role") && m.at("role").type == JsonVal::J_STR) ? m.at("role").str : "user";
            std::string txt  = m.has("content") ? flatten_message_content(sanitize_json_for_audit(m.at("content"), size_t(max_body_chars))) : "";
            if (first_text.empty() && !txt.empty()) first_text = txt;
            if (role == "user" && !txt.empty()) last_user_text = txt;
            JsonVal mo; mo.type = JsonVal::J_OBJ;
            JsonVal rv; rv.type = JsonVal::J_STR; rv.str = role; mo.obj["role"] = std::move(rv);
            JsonVal cv; cv.type = JsonVal::J_STR; cv.str = truncate_utf8_safe(txt, size_t(max_body_chars)); mo.obj["content"] = std::move(cv);
            msgs_out.arr.push_back(std::move(mo));
        }
    } else if (root.has("prompt")) {
        std::string txt = (root.at("prompt").type == JsonVal::J_STR) ? root.at("prompt").str : json_stringify(sanitize_json_for_audit(root.at("prompt"), size_t(max_body_chars)));
        last_user_text = txt;
        JsonVal mo; mo.type = JsonVal::J_OBJ;
        JsonVal rv; rv.type = JsonVal::J_STR; rv.str = "user"; mo.obj["role"] = std::move(rv);
        JsonVal cv; cv.type = JsonVal::J_STR; cv.str = truncate_utf8_safe(txt, size_t(max_body_chars)); mo.obj["content"] = std::move(cv);
        msgs_out.arr.push_back(std::move(mo));
    } else if (root.has("input")) {
        std::string txt = (root.at("input").type == JsonVal::J_STR) ? root.at("input").str : json_stringify(sanitize_json_for_audit(root.at("input"), size_t(max_body_chars)));
        last_user_text = txt;
        JsonVal mo; mo.type = JsonVal::J_OBJ;
        JsonVal rv; rv.type = JsonVal::J_STR; rv.str = "user"; mo.obj["role"] = std::move(rv);
        JsonVal cv; cv.type = JsonVal::J_STR; cv.str = truncate_utf8_safe(txt, size_t(max_body_chars)); mo.obj["content"] = std::move(cv);
        msgs_out.arr.push_back(std::move(mo));
    } else if (root.has("query") && root.at("query").type == JsonVal::J_STR) {
        last_user_text = root.at("query").str;
        JsonVal mo; mo.type = JsonVal::J_OBJ;
        JsonVal rv; rv.type = JsonVal::J_STR; rv.str = "query"; mo.obj["role"] = std::move(rv);
        JsonVal cv; cv.type = JsonVal::J_STR; cv.str = truncate_utf8_safe(last_user_text, size_t(max_body_chars)); mo.obj["content"] = std::move(cv);
        msgs_out.arr.push_back(std::move(mo));
    }

    entry.request_messages_json = json_stringify(msgs_out);
    if (entry.request_messages_json.size() > size_t(max_body_chars) * 2) {
        // Keep last few messages if conversation is gigantic
        JsonVal slim; slim.type = JsonVal::J_ARR;
        size_t keep = std::min<size_t>(msgs_out.arr.size(), 6);
        for (size_t i = msgs_out.arr.size() - keep; i < msgs_out.arr.size(); ++i) slim.arr.push_back(msgs_out.arr[i]);
        entry.request_messages_json = json_stringify(slim);
    }

    std::string preview_src = !last_user_text.empty() ? last_user_text : first_text;
    for (char& c : preview_src) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
    entry.prompt_preview = truncate_utf8_safe(preview_src, 220);

    // Compact params object (excluding messages/prompt/input/image)
    JsonVal params; params.type = JsonVal::J_OBJ;
    static const char* kParamKeys[] = {
        "temperature", "top_p", "top_k", "min_p", "max_tokens", "max_completion_tokens",
        "reasoning_effort", "thinking", "stop_sequences", "seed", "size", "steps", "voice", "lora", "stream", "response_format"
    };
    for (const char* k : kParamKeys) {
        if (root.has(k)) params.obj[k] = sanitize_json_for_audit(root.at(k), 512);
    }
    entry.request_params_json = json_stringify(params);
}

class AuditLogStore {
public:
    std::string file_path;

    bool init(const std::string& jsonl_path, size_t max_entries = 2000,
              int max_file_mb = 50, int max_backups = 5, int retention_days = 30) {
        std::lock_guard<std::mutex> lk(mu_);
        file_path = jsonl_path;
        max_entries_    = std::clamp<size_t>(max_entries, 50, 20000);
        max_file_bytes_ = size_t(std::clamp(max_file_mb, 1, 2048)) * 1024ULL * 1024ULL;
        max_backups_    = std::clamp(max_backups, 0, 50);
        retention_days_ = std::clamp(retention_days, 0, 3650);
        bool ok = load_locked();
        prune_retention_locked();
        return ok;
    }

    void set_max_entries(size_t max_entries) {
        std::lock_guard<std::mutex> lk(mu_);
        max_entries_ = std::clamp<size_t>(max_entries, 50, 20000);
        while (entries_.size() > max_entries_) entries_.pop_front();
    }

    void configure_rotation(size_t max_entries, int max_file_mb, int max_backups, int retention_days) {
        std::lock_guard<std::mutex> lk(mu_);
        max_entries_    = std::clamp<size_t>(max_entries, 50, 20000);
        max_file_bytes_ = size_t(std::clamp(max_file_mb, 1, 2048)) * 1024ULL * 1024ULL;
        max_backups_    = std::clamp(max_backups, 0, 50);
        retention_days_ = std::clamp(retention_days, 0, 3650);
        while (entries_.size() > max_entries_) entries_.pop_front();
        prune_retention_locked();
    }

    // Override active size threshold directly (useful for unit tests)
    void set_max_file_bytes(size_t bytes) {
        std::lock_guard<std::mutex> lk(mu_);
        max_file_bytes_ = std::max<size_t>(bytes, 256);
    }

    std::string rotate_now_json() {
        std::lock_guard<std::mutex> lk(mu_);
        bool rotated = rotate_file_locked();
        prune_old_backups_locked();
        return "{\"ok\":true,\"rotated\":" + std::string(rotated ? "true" : "false") +
               ",\"storage\":" + storage_json_locked() + "}";
    }

    uint64_t append(AuditLogEntry e) {
        std::lock_guard<std::mutex> lk(mu_);
        e.id = ++next_id_;
        if (e.ts_ms == 0) e.ts_ms = now_epoch_ms();
        if (e.total_tokens == 0 && (e.prompt_tokens > 0 || e.completion_tokens > 0)) {
            e.total_tokens = e.prompt_tokens + e.completion_tokens;
        }
        if (e.response_preview.empty() && !e.response_content.empty()) {
            std::string p = e.response_content;
            for (char& c : p) if (c == '\n' || c == '\r' || c == '\t') c = ' ';
            e.response_preview = truncate_utf8_safe(p, 220);
        }
        entries_.push_back(e);
        while (entries_.size() > max_entries_) entries_.pop_front();
        if (retention_days_ > 0 && (entries_.size() % 64 == 0)) {
            prune_retention_locked();
        }

        if (!file_path.empty()) {
            size_t wrote = append_line_locked(e);
            current_file_bytes_ += wrote;
            disk_lines_++;
            if (max_file_bytes_ > 0 && current_file_bytes_ >= max_file_bytes_) {
                rotate_file_locked();
                prune_old_backups_locked();
            } else if (disk_lines_ > max_entries_ + (max_entries_ / 2)) {
                compact_file_locked();
            }
        }
        return e.id;
    }

    std::string query_json(const AuditFilter& f) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::vector<const AuditLogEntry*> matched;
        matched.reserve(entries_.size());

        int64_t sum_prompt = 0, sum_comp = 0, sum_total = 0;
        int64_t flagged = 0, approved = 0, errors = 0;
        double  tps_sum = 0.0;
        int64_t tps_cnt = 0;
        std::set<std::string> models_seen;

        // Iterate newest first
        for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
            const auto& e = *it;
            if (!e.model.empty()) models_seen.insert(e.model);
            if (!matches_filter(e, f)) continue;
            matched.push_back(&e);
            sum_prompt += e.prompt_tokens;
            sum_comp   += e.completion_tokens;
            sum_total  += e.total_tokens;
            if (e.review_status == "flagged")  flagged++;
            if (e.review_status == "approved") approved++;
            if (e.status >= 400)               errors++;
            if (e.tg_tps > 0.0) { tps_sum += e.tg_tps; tps_cnt++; }
        }

        size_t total = matched.size();
        size_t start = std::min(f.offset, total);
        size_t lim   = std::clamp<size_t>(f.limit == 0 ? 50 : f.limit, 1, 500);
        size_t end   = std::min(start + lim, total);

        std::ostringstream o;
        o << "{\"total\":" << total
          << ",\"offset\":" << start
          << ",\"limit\":" << lim
          << ",\"summary\":{"
          << "\"total_requests\":" << total
          << ",\"prompt_tokens\":" << sum_prompt
          << ",\"completion_tokens\":" << sum_comp
          << ",\"total_tokens\":" << sum_total
          << ",\"avg_tg_tps\":" << (tps_cnt > 0 ? (tps_sum / double(tps_cnt)) : 0.0)
          << ",\"flagged_count\":" << flagged
          << ",\"approved_count\":" << approved
          << ",\"error_count\":" << errors
          << "},\"models\":[";
        bool fm = true;
        for (const auto& m : models_seen) {
            if (!fm) o << ",";
            fm = false;
            o << "\"" << json_escape(m) << "\"";
        }
        o << "],\"storage\":" << storage_json_locked()
          << ",\"entries\":[";
        for (size_t i = start; i < end; ++i) {
            if (i > start) o << ",";
            o << entry_to_json(*matched[i], false);
        }
        o << "]}";
        return o.str();
    }

    bool get_detail_json(uint64_t id, const std::string& restrict_user_id, std::string& json_out) const {
        std::lock_guard<std::mutex> lk(mu_);
        for (const auto& e : entries_) {
            if (e.id == id) {
                if (!restrict_user_id.empty() && e.user_id != restrict_user_id) return false;
                json_out = entry_to_json(e, true);
                return true;
            }
        }
        return false;
    }

    bool update_review(uint64_t id, const std::string& review_status, const std::string& review_note,
                       const std::string& restrict_user_id, std::string& entry_json_out) {
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& e : entries_) {
            if (e.id == id) {
                if (!restrict_user_id.empty() && e.user_id != restrict_user_id) return false;
                if (review_status == "approved" || review_status == "flagged" || review_status == "unreviewed") {
                    e.review_status = review_status;
                }
                e.review_note = review_note;
                e.reviewed_at_ms = now_epoch_ms();
                entry_json_out = entry_to_json(e, true);
                compact_file_locked();
                return true;
            }
        }
        return false;
    }

    bool delete_entry(uint64_t id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = std::find_if(entries_.begin(), entries_.end(), [&](const AuditLogEntry& e) { return e.id == id; });
        if (it == entries_.end()) return false;
        entries_.erase(it);
        compact_file_locked();
        return true;
    }

    size_t clear_all() {
        std::lock_guard<std::mutex> lk(mu_);
        size_t n = entries_.size();
        entries_.clear();
        compact_file_locked();
        return n;
    }

    std::string export_json(const AuditFilter& f) const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "[";
        bool first = true;
        for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
            if (!matches_filter(*it, f)) continue;
            if (!first) o << ",\n";
            first = false;
            o << entry_to_json(*it, true);
        }
        o << "]";
        return o.str();
    }

    std::string export_csv(const AuditFilter& f) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto csv_esc = [](const std::string& s) {
            std::string out = "\"";
            for (char c : s) {
                if (c == '"') out += "\"\"";
                else if (c == '\r') continue;
                else out.push_back(c);
            }
            out.push_back('"');
            return out;
        };
        std::ostringstream o;
        o << "id,ts_ms,username,token_name,token_prefix,endpoint,model,status,duration_ms,ttft_ms,"
          << "prompt_tokens,completion_tokens,total_tokens,tg_tps,review_status,review_note,prompt_preview,response_preview\n";
        for (auto it = entries_.rbegin(); it != entries_.rend(); ++it) {
            const auto& e = *it;
            if (!matches_filter(e, f)) continue;
            o << e.id << "," << e.ts_ms << "," << csv_esc(e.username) << "," << csv_esc(e.token_name) << ","
              << csv_esc(e.token_prefix) << "," << csv_esc(e.endpoint) << "," << csv_esc(e.model) << ","
              << e.status << "," << e.duration_ms << "," << e.ttft_ms << ","
              << e.prompt_tokens << "," << e.completion_tokens << "," << e.total_tokens << ","
              << e.tg_tps << "," << csv_esc(e.review_status) << "," << csv_esc(e.review_note) << ","
              << csv_esc(e.prompt_preview) << "," << csv_esc(e.response_preview) << "\n";
        }
        return o.str();
    }

    static std::string entry_to_json(const AuditLogEntry& e, bool include_bodies) {
        std::ostringstream o;
        o << "{\"id\":" << e.id
          << ",\"ts_ms\":" << e.ts_ms
          << ",\"user_id\":\"" << json_escape(e.user_id) << "\""
          << ",\"username\":\"" << json_escape(e.username) << "\""
          << ",\"token_id\":\"" << json_escape(e.token_id) << "\""
          << ",\"token_name\":\"" << json_escape(e.token_name) << "\""
          << ",\"token_prefix\":\"" << json_escape(e.token_prefix) << "\""
          << ",\"endpoint\":\"" << json_escape(e.endpoint) << "\""
          << ",\"model\":\"" << json_escape(e.model) << "\""
          << ",\"client_ip\":\"" << json_escape(e.client_ip) << "\""
          << ",\"stream\":" << (e.stream ? "true" : "false")
          << ",\"status\":" << e.status
          << ",\"duration_ms\":" << e.duration_ms
          << ",\"ttft_ms\":" << e.ttft_ms
          << ",\"prompt_tokens\":" << e.prompt_tokens
          << ",\"completion_tokens\":" << e.completion_tokens
          << ",\"total_tokens\":" << e.total_tokens
          << ",\"cached_tokens\":" << e.cached_tokens
          << ",\"tg_tps\":" << e.tg_tps
          << ",\"pp_tps\":" << e.pp_tps
          << ",\"prompt_preview\":\"" << json_escape(e.prompt_preview) << "\""
          << ",\"response_preview\":\"" << json_escape(e.response_preview) << "\""
          << ",\"error_message\":\"" << json_escape(e.error_message) << "\""
          << ",\"review_status\":\"" << json_escape(e.review_status) << "\""
          << ",\"review_note\":\"" << json_escape(e.review_note) << "\""
          << ",\"reviewed_at_ms\":" << e.reviewed_at_ms;
        if (include_bodies) {
            o << ",\"request_messages\":" << (e.request_messages_json.empty() ? "[]" : e.request_messages_json)
              << ",\"request_params\":" << (e.request_params_json.empty() ? "{}" : e.request_params_json)
              << ",\"response_content\":\"" << json_escape(e.response_content) << "\""
              << ",\"response_reasoning\":\"" << json_escape(e.response_reasoning) << "\"";
        }
        o << "}";
        return o.str();
    }

private:
    mutable std::mutex        mu_;
    std::deque<AuditLogEntry> entries_;
    uint64_t                  next_id_ = 0;
    size_t                    max_entries_ = 2000;
    size_t                    disk_lines_ = 0;
    size_t                    max_file_bytes_ = 50ULL * 1024ULL * 1024ULL;
    size_t                    current_file_bytes_ = 0;
    int                       max_backups_ = 5;
    int                       retention_days_ = 30;

    static bool matches_filter(const AuditLogEntry& e, const AuditFilter& f) {
        if (!f.user_id.empty()) {
            if (f.user_id == "anonymous") {
                if (!e.user_id.empty()) return false;
            } else if (e.user_id != f.user_id) {
                return false;
            }
        }
        if (!f.token_id.empty() && e.token_id != f.token_id) return false;
        if (!f.model.empty() && e.model != f.model) return false;
        if (!f.review_status.empty() && f.review_status != "all" && e.review_status != f.review_status) return false;
        if (f.status_filter == "ok" && e.status >= 400) return false;
        if (f.status_filter == "error" && e.status < 400) return false;
        if (!f.query.empty()) {
            std::string ql = to_lower_copy(f.query);
            auto has = [&](const std::string& s) {
                return !s.empty() && to_lower_copy(s).find(ql) != std::string::npos;
            };
            if (!has(e.username) && !has(e.token_name) && !has(e.model) &&
                !has(e.prompt_preview) && !has(e.response_preview) &&
                !has(e.response_content) && !has(e.request_messages_json) &&
                !has(e.error_message) && !has(e.review_note)) {
                return false;
            }
        }
        return true;
    }

    static bool parse_entry_line(const std::string& line, AuditLogEntry& e) {
        if (line.empty() || line[0] != '{') return false;
        JsonParser jp{line, 0};
        JsonVal j = jp.parse();
        if (j.type != JsonVal::J_OBJ) return false;
        if (j.has("id"))                 e.id                 = uint64_t(j.at("id").num);
        if (j.has("ts_ms"))              e.ts_ms              = int64_t(j.at("ts_ms").num);
        if (j.has("user_id"))            e.user_id            = j.at("user_id").str;
        if (j.has("username"))           e.username           = j.at("username").str;
        if (j.has("token_id"))           e.token_id           = j.at("token_id").str;
        if (j.has("token_name"))         e.token_name         = j.at("token_name").str;
        if (j.has("token_prefix"))       e.token_prefix       = j.at("token_prefix").str;
        if (j.has("endpoint"))           e.endpoint           = j.at("endpoint").str;
        if (j.has("model"))              e.model              = j.at("model").str;
        if (j.has("client_ip"))          e.client_ip          = j.at("client_ip").str;
        if (j.has("stream"))             e.stream             = j.at("stream").b;
        if (j.has("status"))             e.status             = int(j.at("status").num);
        if (j.has("duration_ms"))        e.duration_ms        = j.at("duration_ms").num;
        if (j.has("ttft_ms"))            e.ttft_ms            = j.at("ttft_ms").num;
        if (j.has("prompt_tokens"))      e.prompt_tokens      = int64_t(j.at("prompt_tokens").num);
        if (j.has("completion_tokens"))  e.completion_tokens  = int64_t(j.at("completion_tokens").num);
        if (j.has("total_tokens"))       e.total_tokens       = int64_t(j.at("total_tokens").num);
        if (j.has("cached_tokens"))      e.cached_tokens      = int64_t(j.at("cached_tokens").num);
        if (j.has("tg_tps"))             e.tg_tps             = j.at("tg_tps").num;
        if (j.has("pp_tps"))             e.pp_tps             = j.at("pp_tps").num;
        if (j.has("prompt_preview"))     e.prompt_preview     = j.at("prompt_preview").str;
        if (j.has("response_preview"))   e.response_preview   = j.at("response_preview").str;
        if (j.has("request_messages"))   e.request_messages_json = json_stringify(j.at("request_messages"));
        if (j.has("request_params"))     e.request_params_json   = json_stringify(j.at("request_params"));
        if (j.has("response_content"))   e.response_content   = j.at("response_content").str;
        if (j.has("response_reasoning")) e.response_reasoning = j.at("response_reasoning").str;
        if (j.has("error_message"))      e.error_message      = j.at("error_message").str;
        if (j.has("review_status") && !j.at("review_status").str.empty()) e.review_status = j.at("review_status").str;
        if (j.has("review_note"))        e.review_note        = j.at("review_note").str;
        if (j.has("reviewed_at_ms"))     e.reviewed_at_ms     = int64_t(j.at("reviewed_at_ms").num);
        return e.id > 0;
    }

    bool load_locked() {
        entries_.clear();
        next_id_ = 0;
        disk_lines_ = 0;
        current_file_bytes_ = 0;
        if (file_path.empty()) return true;
        {
            struct stat st{};
            if (::stat(file_path.c_str(), &st) == 0 && st.st_size > 0) {
                current_file_bytes_ = size_t(st.st_size);
            }
        }
        std::ifstream ifs(file_path);
        if (!ifs) return true;
        std::string line;
        while (std::getline(ifs, line)) {
            if (!line.empty() && line.back() == '\r') line.pop_back();
            if (line.empty()) continue;
            disk_lines_++;
            AuditLogEntry e;
            if (parse_entry_line(line, e)) {
                if (e.id > next_id_) next_id_ = e.id;
                entries_.push_back(std::move(e));
                while (entries_.size() > max_entries_) entries_.pop_front();
            }
        }
        return true;
    }

    size_t append_line_locked(const AuditLogEntry& e) {
        if (file_path.empty()) return 0;
        namespace fs = std::filesystem;
        std::error_code ec;
        fs::path p(file_path);
        if (p.has_parent_path()) fs::create_directories(p.parent_path(), ec);
        int fd = ::open(file_path.c_str(), O_WRONLY | O_CREAT | O_APPEND | O_CLOEXEC, 0600);
        if (fd < 0) return 0;
        std::string line = entry_to_json(e, true) + "\n";
        size_t off = 0;
        while (off < line.size()) {
            ssize_t n = ::write(fd, line.data() + off, line.size() - off);
            if (n <= 0) break;
            off += size_t(n);
        }
        ::close(fd);
        return off;
    }

    void compact_file_locked() {
        if (file_path.empty()) return;
        std::ostringstream o;
        for (const auto& e : entries_) {
            o << entry_to_json(e, true) << "\n";
        }
        std::string data = o.str();
        write_file_atomic_secure(file_path, data);
        disk_lines_ = entries_.size();
        current_file_bytes_ = data.size();
    }

    bool rotate_file_locked() {
        if (file_path.empty()) return false;
        struct stat st{};
        if (::stat(file_path.c_str(), &st) != 0) {
            current_file_bytes_ = 0;
            disk_lines_ = 0;
            return false;
        }
        if (max_backups_ <= 0) {
            ::unlink(file_path.c_str());
        } else {
            // Delete oldest beyond max_backups_ and shift .k -> .(k+1)
            std::string oldest = file_path + "." + std::to_string(max_backups_);
            ::unlink(oldest.c_str());
            for (int k = max_backups_ - 1; k >= 1; --k) {
                std::string src = file_path + "." + std::to_string(k);
                std::string dst = file_path + "." + std::to_string(k + 1);
                ::rename(src.c_str(), dst.c_str());
            }
            std::string first_bak = file_path + ".1";
            ::rename(file_path.c_str(), first_bak.c_str());
        }
        current_file_bytes_ = 0;
        disk_lines_ = 0;
        return true;
    }

    void prune_old_backups_locked() {
        if (file_path.empty()) return;
        // Remove any numbered backups beyond max_backups_ (e.g. if user lowered max_backups_)
        for (int k = max_backups_ + 1; k <= 64; ++k) {
            std::string p = file_path + "." + std::to_string(k);
            if (::unlink(p.c_str()) != 0) break;
        }
        if (retention_days_ <= 0) return;
        std::time_t cutoff_s = std::time(nullptr) - std::time_t(retention_days_) * 86400;
        for (int k = 1; k <= max_backups_; ++k) {
            std::string p = file_path + "." + std::to_string(k);
            struct stat st{};
            if (::stat(p.c_str(), &st) == 0 && st.st_mtime < cutoff_s) {
                ::unlink(p.c_str());
            }
        }
    }

    void prune_retention_locked() {
        if (retention_days_ > 0) {
            int64_t cutoff_ms = now_epoch_ms() - int64_t(retention_days_) * 86400LL * 1000LL;
            bool removed = false;
            while (!entries_.empty() && entries_.front().ts_ms > 0 && entries_.front().ts_ms < cutoff_ms) {
                entries_.pop_front();
                removed = true;
            }
            if (removed && !file_path.empty()) {
                compact_file_locked();
            }
        }
        prune_old_backups_locked();
    }

    std::string storage_json_locked() const {
        uint64_t active_bytes = 0;
        uint64_t total_bytes = 0;
        int backup_count = 0;
        if (!file_path.empty()) {
            struct stat st{};
            if (::stat(file_path.c_str(), &st) == 0 && st.st_size > 0) {
                active_bytes = uint64_t(st.st_size);
                total_bytes += active_bytes;
            }
            for (int k = 1; k <= std::max(max_backups_, 50); ++k) {
                std::string p = file_path + "." + std::to_string(k);
                struct stat bst{};
                if (::stat(p.c_str(), &bst) == 0) {
                    backup_count++;
                    if (bst.st_size > 0) total_bytes += uint64_t(bst.st_size);
                }
            }
        }
        std::ostringstream o;
        o << "{\"active_bytes\":" << active_bytes
          << ",\"total_bytes\":" << total_bytes
          << ",\"backup_count\":" << backup_count
          << ",\"max_file_mb\":" << (max_file_bytes_ / (1024ULL * 1024ULL))
          << ",\"max_backups\":" << max_backups_
          << ",\"retention_days\":" << retention_days_ << "}";
        return o.str();
    }
};

// ============================================================================
// HttpResponseTap: Zero-latency parser for proxied HTTP/1.1 SSE & JSON bodies
// ============================================================================
class HttpResponseTap {
public:
    int         http_status = 200;
    bool        is_sse = false;
    bool        is_chunked = false;
    bool        is_binary = false;
    std::string response_content;
    std::string response_reasoning;
    std::string error_message;
    int64_t     prompt_tokens = 0;
    int64_t     completion_tokens = 0;
    int64_t     total_tokens = 0;
    int64_t     cached_tokens = 0;
    double      tg_tps = 0.0;
    double      pp_tps = 0.0;
    double      ttft_ms = 0.0;

    explicit HttpResponseTap(size_t max_body_chars = 65536)
        : max_body_(max_body_chars), t0_(std::chrono::steady_clock::now()) {}

    void feed(const char* data, size_t len) {
        if (!headers_done_) {
            hdr_buf_.append(data, len);
            size_t sep = hdr_buf_.find("\r\n\r\n");
            if (sep == std::string::npos) return;
            parse_headers(hdr_buf_.substr(0, sep));
            headers_done_ = true;
            std::string rest = hdr_buf_.substr(sep + 4);
            hdr_buf_.clear();
            if (!rest.empty()) feed_body(rest.data(), rest.size());
        } else {
            feed_body(data, len);
        }
    }

    void finish() {
        if (is_sse) {
            if (!sse_line_buf_.empty()) {
                process_sse_line(sse_line_buf_);
                sse_line_buf_.clear();
            }
        } else if (!is_binary && !json_body_.empty()) {
            parse_json_response(json_body_);
        }
        if (total_tokens == 0 && (prompt_tokens > 0 || completion_tokens > 0)) {
            total_tokens = prompt_tokens + completion_tokens;
        }
        if (response_content.size() > max_body_) {
            response_content = truncate_utf8_safe(response_content, max_body_) + "... [truncated]";
        }
        if (response_reasoning.size() > max_body_) {
            response_reasoning = truncate_utf8_safe(response_reasoning, max_body_) + "... [truncated]";
        }
    }

    void apply_to(AuditLogEntry& e) {
        finish();
        e.status             = http_status;
        e.response_content   = response_content;
        e.response_reasoning = response_reasoning;
        e.error_message      = error_message;
        e.prompt_tokens      = prompt_tokens;
        e.completion_tokens  = completion_tokens;
        e.total_tokens       = total_tokens;
        e.cached_tokens      = cached_tokens;
        e.tg_tps             = tg_tps;
        e.pp_tps             = pp_tps;
        e.ttft_ms            = ttft_ms;
        auto now = std::chrono::steady_clock::now();
        e.duration_ms = std::chrono::duration<double, std::milli>(now - t0_).count();
    }

private:
    size_t max_body_ = 65536;
    std::chrono::steady_clock::time_point t0_;
    bool headers_done_ = false;
    bool got_first_tok_ = false;
    std::string hdr_buf_;
    std::string chunk_buf_;
    std::string sse_line_buf_;
    std::string json_body_;

    void mark_first_tok() {
        if (!got_first_tok_) {
            got_first_tok_ = true;
            ttft_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0_).count();
        }
    }

    void parse_headers(const std::string& raw) {
        size_t nl = raw.find("\r\n");
        std::string status_line = (nl == std::string::npos) ? raw : raw.substr(0, nl);
        size_t sp1 = status_line.find(' ');
        if (sp1 != std::string::npos) {
            try { http_status = std::stoi(status_line.substr(sp1 + 1)); } catch (...) { http_status = 200; }
        }
        std::string lower = to_lower_copy(raw);
        if (lower.find("text/event-stream") != std::string::npos) is_sse = true;
        if (lower.find("transfer-encoding:") != std::string::npos && lower.find("chunked") != std::string::npos) is_chunked = true;
        if (lower.find("audio/") != std::string::npos || lower.find("image/") != std::string::npos ||
            lower.find("application/octet-stream") != std::string::npos) {
            is_binary = true;
        }
    }

    void feed_body(const char* data, size_t len) {
        if (is_binary) return;
        if (!is_chunked) {
            feed_decoded(data, len);
            return;
        }
        chunk_buf_.append(data, len);
        while (true) {
            size_t crlf = chunk_buf_.find("\r\n");
            if (crlf == std::string::npos) break;
            std::string hex_len = chunk_buf_.substr(0, crlf);
            size_t semi = hex_len.find(';');
            if (semi != std::string::npos) hex_len = hex_len.substr(0, semi);
            size_t csz = 0;
            try { csz = std::stoull(hex_len, nullptr, 16); } catch (...) { chunk_buf_.clear(); break; }
            if (csz == 0) {
                chunk_buf_.clear();
                break;
            }
            if (chunk_buf_.size() < crlf + 2 + csz + 2) break;
            feed_decoded(chunk_buf_.data() + crlf + 2, csz);
            chunk_buf_.erase(0, crlf + 2 + csz + 2);
        }
    }

    void feed_decoded(const char* data, size_t len) {
        if (is_sse) {
            sse_line_buf_.append(data, len);
            size_t pos = 0;
            while (true) {
                size_t nl = sse_line_buf_.find('\n', pos);
                if (nl == std::string::npos) break;
                std::string line = sse_line_buf_.substr(pos, nl - pos);
                if (!line.empty() && line.back() == '\r') line.pop_back();
                process_sse_line(line);
                pos = nl + 1;
            }
            if (pos > 0) sse_line_buf_.erase(0, pos);
        } else {
            if (json_body_.size() < max_body_ * 4 + 65536) {
                json_body_.append(data, len);
            }
        }
    }

    void extract_usage_and_timings(const JsonVal& j) {
        if (j.has("usage") && j.at("usage").type == JsonVal::J_OBJ) {
            const auto& u = j.at("usage");
            if (u.has("prompt_tokens") && u.at("prompt_tokens").type == JsonVal::J_NUM)
                prompt_tokens = int64_t(u.at("prompt_tokens").num);
            if (u.has("input_tokens") && u.at("input_tokens").type == JsonVal::J_NUM && prompt_tokens == 0)
                prompt_tokens = int64_t(u.at("input_tokens").num);
            if (u.has("completion_tokens") && u.at("completion_tokens").type == JsonVal::J_NUM)
                completion_tokens = int64_t(u.at("completion_tokens").num);
            if (u.has("output_tokens") && u.at("output_tokens").type == JsonVal::J_NUM && completion_tokens == 0)
                completion_tokens = int64_t(u.at("output_tokens").num);
            if (u.has("total_tokens") && u.at("total_tokens").type == JsonVal::J_NUM)
                total_tokens = int64_t(u.at("total_tokens").num);
            if (u.has("prompt_tokens_details") && u.at("prompt_tokens_details").has("cached_tokens"))
                cached_tokens = int64_t(u.at("prompt_tokens_details").at("cached_tokens").num);
            if (u.has("cache_read_input_tokens") && u.at("cache_read_input_tokens").type == JsonVal::J_NUM && cached_tokens == 0)
                cached_tokens = int64_t(u.at("cache_read_input_tokens").num);
        }
        if (j.has("timings") && j.at("timings").type == JsonVal::J_OBJ) {
            const auto& tm = j.at("timings");
            if (tm.has("prompt_n") && prompt_tokens == 0) prompt_tokens = int64_t(tm.at("prompt_n").num);
            if (tm.has("predicted_n") && completion_tokens == 0) completion_tokens = int64_t(tm.at("predicted_n").num);
            if (tm.has("cache_n") && cached_tokens == 0) cached_tokens = int64_t(tm.at("cache_n").num);
            if (tm.has("predicted_per_second")) tg_tps = tm.at("predicted_per_second").num;
            if (tm.has("prompt_per_second")) pp_tps = tm.at("prompt_per_second").num;
        }
    }

    void process_sse_line(const std::string& line) {
        if (line.rfind("data:", 0) != 0) return;
        std::string payload = line.substr(5);
        while (!payload.empty() && payload.front() == ' ') payload.erase(payload.begin());
        if (payload.empty() || payload == "[DONE]") return;

        JsonParser jp{payload, 0};
        JsonVal ev = jp.parse();
        if (ev.type != JsonVal::J_OBJ) return;

        extract_usage_and_timings(ev);
        if (ev.has("response") && ev.at("response").type == JsonVal::J_OBJ) {
            extract_usage_and_timings(ev.at("response"));
        }
        if (ev.has("message") && ev.at("message").type == JsonVal::J_OBJ) {
            extract_usage_and_timings(ev.at("message"));
        }
        if (ev.has("type") && ev.at("type").type == JsonVal::J_STR) {
            const std::string& et = ev.at("type").str;
            if (et == "response.output_text.delta") {
                if (ev.has("delta") && ev.at("delta").type == JsonVal::J_STR && !ev.at("delta").str.empty()) {
                    mark_first_tok();
                    if (response_content.size() < max_body_ + 1024) response_content += ev.at("delta").str;
                }
            } else if (et == "content_block_delta" && ev.has("delta") && ev.at("delta").type == JsonVal::J_OBJ) {
                const auto& d = ev.at("delta");
                std::string dt = (d.has("type") && d.at("type").type == JsonVal::J_STR) ? d.at("type").str : "";
                if (dt == "text_delta" && d.has("text") && d.at("text").type == JsonVal::J_STR && !d.at("text").str.empty()) {
                    mark_first_tok();
                    if (response_content.size() < max_body_ + 1024) response_content += d.at("text").str;
                } else if (dt == "thinking_delta" && d.has("thinking") && d.at("thinking").type == JsonVal::J_STR && !d.at("thinking").str.empty()) {
                    mark_first_tok();
                    if (response_reasoning.size() < max_body_ + 1024) response_reasoning += d.at("thinking").str;
                } else if (dt == "input_json_delta" && d.has("partial_json") && d.at("partial_json").type == JsonVal::J_STR && !d.at("partial_json").str.empty()) {
                    mark_first_tok();
                    if (response_content.size() < max_body_ + 1024) response_content += d.at("partial_json").str;
                }
            }
        }
        if (ev.has("choices") && ev.at("choices").type == JsonVal::J_ARR && !ev.at("choices").arr.empty()) {
            const auto& ch = ev.at("choices").arr[0];
            if (ch.type == JsonVal::J_OBJ) {
                if (ch.has("delta") && ch.at("delta").type == JsonVal::J_OBJ) {
                    const auto& d = ch.at("delta");
                    if (d.has("reasoning_content") && d.at("reasoning_content").type == JsonVal::J_STR && !d.at("reasoning_content").str.empty()) {
                        mark_first_tok();
                        if (response_reasoning.size() < max_body_ + 1024) response_reasoning += d.at("reasoning_content").str;
                    }
                    if (d.has("content") && d.at("content").type == JsonVal::J_STR && !d.at("content").str.empty()) {
                        mark_first_tok();
                        if (response_content.size() < max_body_ + 1024) response_content += d.at("content").str;
                    }
                } else if (ch.has("text") && ch.at("text").type == JsonVal::J_STR && !ch.at("text").str.empty()) {
                    mark_first_tok();
                    if (response_content.size() < max_body_ + 1024) response_content += ch.at("text").str;
                }
            }
        }
        if (ev.has("error") && ev.at("error").type == JsonVal::J_OBJ && ev.at("error").has("message")) {
            error_message = ev.at("error").at("message").str;
        }
    }

    void parse_json_response(const std::string& raw) {
        JsonParser jp{raw, 0};
        JsonVal j = jp.parse();
        if (j.type != JsonVal::J_OBJ) return;

        extract_usage_and_timings(j);

        if (j.has("error") && j.at("error").type == JsonVal::J_OBJ) {
            if (j.at("error").has("message") && j.at("error").at("message").type == JsonVal::J_STR) {
                error_message = j.at("error").at("message").str;
            }
            return;
        }
        if (j.has("choices") && j.at("choices").type == JsonVal::J_ARR && !j.at("choices").arr.empty()) {
            const auto& ch = j.at("choices").arr[0];
            if (ch.has("message") && ch.at("message").type == JsonVal::J_OBJ) {
                const auto& m = ch.at("message");
                if (m.has("content") && m.at("content").type == JsonVal::J_STR) response_content = m.at("content").str;
                if (m.has("reasoning_content") && m.at("reasoning_content").type == JsonVal::J_STR) response_reasoning = m.at("reasoning_content").str;
                if (response_content.empty() && m.has("tool_calls")) response_content = json_stringify(m.at("tool_calls"));
            } else if (ch.has("text") && ch.at("text").type == JsonVal::J_STR) {
                response_content = ch.at("text").str;
            }
        } else if (j.has("content") && j.at("content").type == JsonVal::J_ARR) {
            // Anthropic /v1/messages JSON response
            for (const auto& blk : j.at("content").arr) {
                if (blk.type != JsonVal::J_OBJ) continue;
                std::string bt = (blk.has("type") && blk.at("type").type == JsonVal::J_STR) ? blk.at("type").str : "";
                if (bt == "text" && blk.has("text") && blk.at("text").type == JsonVal::J_STR) {
                    if (!response_content.empty()) response_content += "\n";
                    response_content += blk.at("text").str;
                } else if (bt == "thinking" && blk.has("thinking") && blk.at("thinking").type == JsonVal::J_STR) {
                    if (!response_reasoning.empty()) response_reasoning += "\n";
                    response_reasoning += blk.at("thinking").str;
                } else if (bt == "tool_use" && blk.has("name") && blk.at("name").type == JsonVal::J_STR) {
                    if (!response_content.empty()) response_content += "\n";
                    response_content += "[tool_use:" + blk.at("name").str + "] " + (blk.has("input") ? json_stringify(blk.at("input")) : "{}");
                }
            }
        } else if (j.has("output_text") && j.at("output_text").type == JsonVal::J_STR) {
            response_content = j.at("output_text").str;
        } else if (j.has("text") && j.at("text").type == JsonVal::J_STR) {
            response_content = j.at("text").str; // ASR transcription
        } else if (j.has("data") && j.at("data").type == JsonVal::J_ARR) {
            response_content = "[" + std::to_string(j.at("data").arr.size()) + " data item(s) returned]";
        } else if (j.has("results") && j.at("results").type == JsonVal::J_ARR) {
            response_content = "[" + std::to_string(j.at("results").arr.size()) + " rerank result(s)]";
        }
    }
};

} // namespace halo
