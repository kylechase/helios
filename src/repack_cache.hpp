#pragma once
// Persistent NVMe cache for repacked HALO_Q4/Q8 GPU weights (Intel SYCL).
// Eliminates ~25s weight repack on subsequent starts by streaming pre-repacked
// weights directly into USM device memory via double-buffered pinned host DMA
// with POSIX_FADV_DONTNEED (zero page-cache bloat on unified-memory hosts).

#include <sycl/sycl.hpp>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <filesystem>
#include <chrono>
#include <fcntl.h>
#include <unistd.h>
#include <sys/stat.h>

namespace halo {

static constexpr char HALO_REPACK_MAGIC[8] = {'H','R','E','P','K','0','1','\0'};
static constexpr uint32_t HALO_REPACK_VERSION = 1;

struct RepackCacheHeader {
    char     magic[8];
    uint32_t version;
    uint32_t n_tensors;
    uint64_t src_file_size;
    uint32_t n_layer_all;
    uint32_t dense_q4_mode;
    uint32_t dense_mask;
    uint32_t draft_vocab_n;
    uint32_t moe_q4_mode;
    uint32_t lm_q4_mode;
    uint64_t data_start_offset;
    uint64_t total_data_bytes;
};

struct RepackTensorMeta {
    uint32_t type;
    uint32_t K;
    uint32_t N;
    uint32_t E;
    uint64_t row_bytes;
    uint64_t exp_stride;
    uint64_t data_offset;
    uint64_t data_bytes;
};

struct RepackTensorTarget {
    const uint8_t** ptr_slot;
    uint32_t*       type_slot;
    uint32_t        K;
    uint32_t        N;
    uint32_t        E;
    size_t*         row_bytes_slot;
    size_t*         exp_stride_slot;
};

inline bool read_exact_fd(int fd, void* dst, size_t nbytes, off_t off) {
    uint8_t* p = reinterpret_cast<uint8_t*>(dst);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t r = ::pread(fd, p + done, nbytes - done, off + off_t(done));
        if (r <= 0) return false;
        done += size_t(r);
    }
    return true;
}

inline bool write_exact_fd(int fd, const void* src, size_t nbytes, off_t off) {
    const uint8_t* p = reinterpret_cast<const uint8_t*>(src);
    size_t done = 0;
    while (done < nbytes) {
        ssize_t w = ::pwrite(fd, p + done, nbytes - done, off + off_t(done));
        if (w <= 0) return false;
        done += size_t(w);
    }
    return true;
}

inline std::string make_repack_cache_path(const std::string& cache_dir,
                                          const std::string& main_path,
                                          const RepackCacheHeader& h) {
    std::string bname = std::filesystem::path(main_path).filename().string();
    // FNV-1a hash of filename + params
    uint64_t fnv = 14695981039346656037ULL;
    auto mix = [&](const void* data, size_t n) {
        const uint8_t* b = reinterpret_cast<const uint8_t*>(data);
        for (size_t i = 0; i < n; ++i) { fnv ^= b[i]; fnv *= 1099511628211ULL; }
    };
    mix(bname.data(), bname.size());
    mix(&h.src_file_size, sizeof(h.src_file_size));
    mix(&h.dense_q4_mode, sizeof(h.dense_q4_mode));
    mix(&h.dense_mask, sizeof(h.dense_mask));
    mix(&h.draft_vocab_n, sizeof(h.draft_vocab_n));
    mix(&h.moe_q4_mode, sizeof(h.moe_q4_mode));
    mix(&h.lm_q4_mode, sizeof(h.lm_q4_mode));
    char buf[96];
    snprintf(buf, sizeof(buf), "repack_%016llx_v%u.bin",
             (unsigned long long)fnv, HALO_REPACK_VERSION);
    return (std::filesystem::path(cache_dir) / buf).string();
}

// Stream all repacked tensors directly from cache file -> GPU device USM via double-buffered pinned host DMA.
inline bool try_load_repack_cache(const std::string& path,
                                  const RepackCacheHeader& expect,
                                  const std::vector<RepackTensorTarget>& targets,
                                  sycl::queue& q,
                                  std::vector<void*>& allocs_out) {
    int fd = ::open(path.c_str(), O_RDONLY);
    if (fd < 0) return false;

    struct stat st{};
    if (::fstat(fd, &st) != 0 || size_t(st.st_size) < sizeof(RepackCacheHeader)) {
        ::close(fd);
        return false;
    }

    RepackCacheHeader hdr{};
    if (!read_exact_fd(fd, &hdr, sizeof(hdr), 0)) { ::close(fd); return false; }

    if (std::memcmp(hdr.magic, HALO_REPACK_MAGIC, 8) != 0 ||
        hdr.version != HALO_REPACK_VERSION ||
        hdr.n_tensors != targets.size() ||
        hdr.src_file_size != expect.src_file_size ||
        hdr.n_layer_all != expect.n_layer_all ||
        hdr.dense_q4_mode != expect.dense_q4_mode ||
        hdr.dense_mask != expect.dense_mask ||
        hdr.draft_vocab_n != expect.draft_vocab_n ||
        hdr.moe_q4_mode != expect.moe_q4_mode ||
        hdr.lm_q4_mode != expect.lm_q4_mode ||
        uint64_t(st.st_size) < hdr.data_start_offset + hdr.total_data_bytes) {
        ::close(fd);
        return false;
    }

    std::vector<RepackTensorMeta> metas(hdr.n_tensors);
    if (!read_exact_fd(fd, metas.data(), metas.size() * sizeof(RepackTensorMeta), sizeof(RepackCacheHeader))) {
        ::close(fd);
        return false;
    }
    for (size_t i = 0; i < targets.size(); ++i) {
        if (metas[i].K != targets[i].K || metas[i].N != targets[i].N || metas[i].E != targets[i].E) {
            ::close(fd);
            return false;
        }
    }

    auto t0 = std::chrono::steady_clock::now();
    posix_fadvise(fd, 0, 0, POSIX_FADV_SEQUENTIAL);

    // Pre-allocate device buffers
    std::vector<uint8_t*> dev_ptrs(targets.size(), nullptr);
    for (size_t i = 0; i < targets.size(); ++i) {
        if (metas[i].data_bytes > 0) {
            dev_ptrs[i] = sycl::malloc_device<uint8_t>(metas[i].data_bytes, q);
            if (!dev_ptrs[i]) {
                for (auto* p : dev_ptrs) if (p) sycl::free(p, q);
                ::close(fd);
                return false;
            }
        }
    }

    // Double-buffered 64 MiB pinned host ring: sequential reader thread overlaps NVMe read + GPU DMA
    constexpr size_t CHUNK_BYTES = 64ULL << 20;
    uint8_t* pin[2] = {
        sycl::malloc_host<uint8_t>(CHUNK_BYTES, q),
        sycl::malloc_host<uint8_t>(CHUNK_BYTES, q)
    };
    if (!pin[0] || !pin[1]) {
        if (pin[0]) sycl::free(pin[0], q);
        if (pin[1]) sycl::free(pin[1], q);
        for (auto* p : dev_ptrs) if (p) sycl::free(p, q);
        ::close(fd);
        return false;
    }

    struct CopyJob {
        int slot = 0;
        uint8_t* dst = nullptr;
        size_t bytes = 0;
        bool done = false;
        bool err = false;
    };
    std::mutex mtx;
    std::condition_variable cv;
    bool slot_full[2] = {false, false};
    CopyJob slot_job[2];
    bool reader_err = false;

    std::thread reader([&]() {
        int cur = 0;
        size_t fadv_drop_at = 0;
        for (size_t i = 0; i < targets.size(); ++i) {
            uint64_t rem = metas[i].data_bytes;
            uint64_t off = 0;
            while (rem > 0) {
                size_t take = size_t(std::min<uint64_t>(rem, CHUNK_BYTES));
                {
                    std::unique_lock<std::mutex> lk(mtx);
                    cv.wait(lk, [&]() { return !slot_full[cur]; });
                }
                off_t file_off = off_t(hdr.data_start_offset + metas[i].data_offset + off);
                if (!read_exact_fd(fd, pin[cur], take, file_off)) {
                    std::lock_guard<std::mutex> lk(mtx);
                    reader_err = true;
                    slot_job[cur] = {cur, nullptr, 0, true, true};
                    slot_full[cur] = true;
                    cv.notify_all();
                    return;
                }
                fadv_drop_at += take;
                if (fadv_drop_at >= (256ULL << 20)) {
                    posix_fadvise(fd, 0, file_off + off_t(take), POSIX_FADV_DONTNEED);
                    fadv_drop_at = 0;
                }
                {
                    std::lock_guard<std::mutex> lk(mtx);
                    slot_job[cur] = {cur, dev_ptrs[i] + off, take, false, false};
                    slot_full[cur] = true;
                }
                cv.notify_all();
                cur ^= 1;
                off += take;
                rem -= take;
            }
        }
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&]() { return !slot_full[cur]; });
            slot_job[cur] = {cur, nullptr, 0, true, false};
            slot_full[cur] = true;
        }
        cv.notify_all();
    });

    int cur = 0;
    bool ok = true;
    while (true) {
        CopyJob job;
        {
            std::unique_lock<std::mutex> lk(mtx);
            cv.wait(lk, [&]() { return slot_full[cur]; });
            job = slot_job[cur];
        }
        if (job.done) {
            if (job.err) ok = false;
            {
                std::lock_guard<std::mutex> lk(mtx);
                slot_full[cur] = false;
            }
            cv.notify_all();
            break;
        }
        // Reader is concurrently filling pin[cur ^ 1] from NVMe while GPU DMAs pin[cur]
        q.memcpy(job.dst, pin[cur], job.bytes).wait();
        {
            std::lock_guard<std::mutex> lk(mtx);
            slot_full[cur] = false;
        }
        cv.notify_all();
        cur ^= 1;
    }

    q.wait();
    reader.join();
    posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    ::close(fd);
    sycl::free(pin[0], q);
    sycl::free(pin[1], q);

    if (!ok || reader_err) {
        for (auto* p : dev_ptrs) if (p) sycl::free(p, q);
        return false;
    }

    for (size_t i = 0; i < targets.size(); ++i) {
        if (dev_ptrs[i]) allocs_out.push_back(dev_ptrs[i]);
        *targets[i].ptr_slot        = dev_ptrs[i];
        *targets[i].type_slot       = metas[i].type;
        *targets[i].row_bytes_slot  = size_t(metas[i].row_bytes);
        *targets[i].exp_stride_slot = size_t(metas[i].exp_stride);
    }

    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[helios] Repack cache HIT: loaded %zu tensors (%.2f GB) from %s in %.2fs (%.2f GB/s)\n",
            targets.size(), hdr.total_data_bytes / 1e9, path.c_str(), sec,
            (hdr.total_data_bytes / 1e9) / std::max(sec, 1e-6));
    return true;
}

inline bool save_repack_cache(const std::string& path,
                              RepackCacheHeader hdr,
                              const std::vector<RepackTensorTarget>& targets,
                              sycl::queue& q) {
    auto t0 = std::chrono::steady_clock::now();
    std::error_code ec;
    std::filesystem::create_directories(std::filesystem::path(path).parent_path(), ec);
    std::string tmp_path = path + ".tmp";
    int fd = ::open(tmp_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    if (fd < 0) {
        fprintf(stderr, "[helios] Repack cache: cannot open %s for write\n", tmp_path.c_str());
        return false;
    }

    std::memcpy(hdr.magic, HALO_REPACK_MAGIC, 8);
    hdr.version = HALO_REPACK_VERSION;
    hdr.n_tensors = uint32_t(targets.size());
    size_t table_bytes = sizeof(RepackCacheHeader) + targets.size() * sizeof(RepackTensorMeta);
    hdr.data_start_offset = (table_bytes + 4095ULL) & ~4095ULL;

    std::vector<RepackTensorMeta> metas(targets.size());
    uint64_t cur_off = 0;
    for (size_t i = 0; i < targets.size(); ++i) {
        auto& m = metas[i];
        m.type       = *targets[i].type_slot;
        m.K          = targets[i].K;
        m.N          = targets[i].N;
        m.E          = targets[i].E;
        m.row_bytes  = uint64_t(*targets[i].row_bytes_slot);
        m.exp_stride = uint64_t(*targets[i].exp_stride_slot);
        m.data_offset = cur_off;
        m.data_bytes  = uint64_t(*targets[i].exp_stride_slot) * uint64_t(targets[i].E);
        cur_off += (m.data_bytes + 63ULL) & ~63ULL;
    }
    hdr.total_data_bytes = cur_off;

    constexpr size_t CHUNK_BYTES = 32ULL << 20;
    uint8_t* pin = sycl::malloc_host<uint8_t>(CHUNK_BYTES, q);
    if (!pin) { ::close(fd); ::unlink(tmp_path.c_str()); return false; }

    bool ok = write_exact_fd(fd, &hdr, sizeof(hdr), 0) &&
              write_exact_fd(fd, metas.data(), metas.size() * sizeof(RepackTensorMeta), sizeof(RepackCacheHeader));

    size_t written_since_drop = 0;
    for (size_t i = 0; ok && i < targets.size(); ++i) {
        const uint8_t* src = *targets[i].ptr_slot;
        uint64_t rem = metas[i].data_bytes;
        uint64_t off = 0;
        while (rem > 0) {
            size_t take = size_t(std::min<uint64_t>(rem, CHUNK_BYTES));
            q.memcpy(pin, src + off, take).wait();
            off_t file_off = off_t(hdr.data_start_offset + metas[i].data_offset + off);
            if (!write_exact_fd(fd, pin, take, file_off)) { ok = false; break; }
            written_since_drop += take;
            if (written_since_drop >= (256ULL << 20)) {
                ::fdatasync(fd);
                posix_fadvise(fd, 0, file_off + off_t(take), POSIX_FADV_DONTNEED);
                written_since_drop = 0;
            }
            off += take;
            rem -= take;
        }
    }

    sycl::free(pin, q);
    if (ok) {
        ::fdatasync(fd);
        posix_fadvise(fd, 0, 0, POSIX_FADV_DONTNEED);
    }
    ::close(fd);
    if (!ok || ::rename(tmp_path.c_str(), path.c_str()) != 0) {
        ::unlink(tmp_path.c_str());
        fprintf(stderr, "[helios] Repack cache: failed saving %s\n", path.c_str());
        return false;
    }
    double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    fprintf(stderr, "[helios] Repack cache SAVED: %zu tensors (%.2f GB) -> %s in %.2fs (%.2f GB/s)\n",
            targets.size(), hdr.total_data_bytes / 1e9, path.c_str(), sec,
            (hdr.total_data_bytes / 1e9) / std::max(sec, 1e-6));
    return true;
}

} // namespace halo
