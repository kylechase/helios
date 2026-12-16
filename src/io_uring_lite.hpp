#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
#include <mutex>
#include <stdexcept>
#include <string>
#include <sys/mman.h>
#include <sys/stat.h>
#include <sys/syscall.h>
#include <thread>
#include <unistd.h>
#include <vector>

namespace halo {

struct BlockReadOp {
    void*    dst    = nullptr;
    size_t   len    = 0;
    uint64_t offset = 0;
};

// Zero-dependency Linux io_uring + O_DIRECT block reader with a persistent multi-thread striped
// O_DIRECT reader pool for large blocks (Mode 3 MoE expert bundles) and automatic pread() fallback.
// Shared by Mode 1 (Engram/PLE NVMe row cache) and Mode 3 (MoE expert NVMe LRU slab).
//
// Why striped multi-thread O_DIRECT for large (>= 256 KiB) blocks:
// On encrypted (LUKS2/dm-crypt) and CoW (btrfs) filesystems, single-ring io_uring serializes
// extent lookup + AES-NI decryption onto ~1 CPU core (~1.9 GB/s on PCIe Gen5 NVMe). Fanning out
// and 4K-striping large reads across a persistent 8-thread O_DIRECT pread pool unlocks multi-core
// decryption and full NVMe queue depth (>8 GB/s, 4x+ faster even for 1-2 missed experts).
class AsyncBlockReader {
public:
    int      fd         = -1;
    uint64_t file_size  = 0;
    bool     is_direct  = false;
    bool     using_uring = false;
    bool     using_pool  = false;
    int      pool_threads = 0;
    uint32_t queue_depth = 256;

    AsyncBlockReader() = default;
    ~AsyncBlockReader() { close_all(); }
    AsyncBlockReader(const AsyncBlockReader&) = delete;
    AsyncBlockReader& operator=(const AsyncBlockReader&) = delete;

    void close_all() {
        stop_pool();
        if (sqes_ && sqes_ != MAP_FAILED) {
            munmap(sqes_, sqes_size_);
            sqes_ = nullptr;
        }
        if (cq_ring_ && cq_ring_ != MAP_FAILED && cq_ring_ != sq_ring_) {
            munmap(cq_ring_, cq_ring_size_);
        }
        cq_ring_ = nullptr;
        if (sq_ring_ && sq_ring_ != MAP_FAILED) {
            munmap(sq_ring_, sq_ring_size_);
            sq_ring_ = nullptr;
        }
        if (ring_fd_ >= 0) {
            ::close(ring_fd_);
            ring_fd_ = -1;
        }
        if (fd >= 0) {
            ::close(fd);
            fd = -1;
        }
        using_uring = false;
        using_pool = false;
        pool_threads = 0;
        is_direct = false;
        file_size = 0;
    }

    bool open(const std::string& path, bool want_direct = true, bool want_uring = true, uint32_t qd = 256) {
        close_all();
        queue_depth = std::max<uint32_t>(16, std::min<uint32_t>(qd, 1024));
        if (want_direct) {
            fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
            if (fd >= 0) {
                is_direct = true;
            }
        }
        if (fd < 0) {
            fd = ::open(path.c_str(), O_RDONLY);
            is_direct = false;
        }
        if (fd < 0) return false;
        struct stat st{};
        if (fstat(fd, &st) != 0) {
            close_all();
            return false;
        }
        file_size = uint64_t(st.st_size);
        if (!is_direct) {
            posix_fadvise(fd, 0, 0, POSIX_FADV_RANDOM);
        }
        if (want_uring) {
            init_uring(queue_depth);
        }
        // Configure persistent multi-thread O_DIRECT pool for large (>= 256 KiB) block reads
        pool_enabled_ = true;
        if (const char* ep = std::getenv("HELIOS_IO_POOL")) {
            if (std::atoi(ep) == 0) pool_enabled_ = false;
        }
        int hw = int(std::thread::hardware_concurrency());
        desired_pool_threads_ = std::clamp(hw > 0 ? hw / 2 : 8, 2, 8);
        if (const char* et = std::getenv("HELIOS_IO_THREADS")) {
            int req = std::atoi(et);
            if (req >= 1 && req <= 32) desired_pool_threads_ = req;
        }
        return true;
    }

    // Blocking batched read:
    // - Large-block batches (Mode 3 MoE experts, max_len >= 256 KiB, total >= 512 KiB) use the
    //   persistent striped multi-thread O_DIRECT pread pool for 4x+ throughput on LUKS2/btrfs/Gen5.
    // - Small-block batches (Mode 1 PLE 4K-8K rows) stay on low-latency io_uring.
    void read_batch(const BlockReadOp* ops, int count) {
        if (count <= 0) return;
        if (pool_enabled_ && desired_pool_threads_ >= 2) {
            size_t total_b = 0;
            size_t max_b = 0;
            for (int i = 0; i < count; ++i) {
                total_b += ops[i].len;
                if (ops[i].len > max_b) max_b = ops[i].len;
            }
            if (max_b >= (256ULL << 10) && total_b >= (512ULL << 10)) {
                read_batch_parallel_striped(ops, count, total_b);
                return;
            }
        }
        if (using_uring) {
            read_batch_uring(ops, count);
        } else {
            read_batch_pread(ops, count);
        }
    }

    // Non-blocking async submit (used by Mode 3 lookahead prefetch).
    // Returns number of SQEs submitted; caller must call wait_async(n) before reusing buffers.
    int submit_async(const BlockReadOp* ops, int count) {
        if (count <= 0) return 0;
        if (!using_uring) {
            // In pread fallback mode, execute synchronously so buffers are valid immediately.
            read_batch_pread(ops, count);
            return 0;
        }
        int n = std::min<int>(count, int(sq_entries_));
        uint32_t tail = *sq_tail_;
        for (int i = 0; i < n; ++i) {
            uint32_t idx = tail & sq_mask_;
            io_uring_sqe& sqe = sqes_[idx];
            std::memset(&sqe, 0, sizeof(sqe));
            sqe.opcode    = IORING_OP_READ;
            sqe.fd        = fd;
            sqe.off       = ops[i].offset;
            sqe.addr      = reinterpret_cast<uint64_t>(ops[i].dst);
            sqe.len       = uint32_t(ops[i].len);
            sqe.user_data = uint64_t(i);
            sq_array_[idx] = idx;
            tail++;
        }
        std::atomic_thread_fence(std::memory_order_release);
        *sq_tail_ = tail;
        long ret = syscall(__NR_io_uring_enter, ring_fd_, uint32_t(n), 0u, 0u, nullptr, size_t(0));
        if (ret < 0) {
            // Fallback to synchronous pread if kernel rejects submit
            read_batch_pread(ops, n);
            return 0;
        }
        return n;
    }

    void wait_async(int expected, const BlockReadOp* ops = nullptr) {
        if (expected <= 0 || !using_uring) return;
        int done = 0;
        while (done < expected) {
            uint32_t head = *cq_head_;
            uint32_t tail = *cq_tail_;
            std::atomic_thread_fence(std::memory_order_acquire);
            if (head == tail) {
                uint32_t rem = uint32_t(expected - done);
                long r = syscall(__NR_io_uring_enter, ring_fd_, 0u, rem, IORING_ENTER_GETEVENTS, nullptr, size_t(0));
                if (r < 0 && errno == EINTR) continue;
                if (r < 0) throw std::runtime_error("io_uring_enter wait failed: errno=" + std::to_string(errno));
                continue;
            }
            while (head != tail && done < expected) {
                const io_uring_cqe& cqe = cqes_[head & cq_mask_];
                int32_t res = cqe.res;
                uint64_t ud = cqe.user_data;
                head++;
                done++;
                if (ops && ud < uint64_t(expected)) {
                    verify_or_finish_op(ops[ud], res);
                }
            }
            std::atomic_thread_fence(std::memory_order_release);
            *cq_head_ = head;
        }
    }

private:
    int             ring_fd_      = -1;
    void*           sq_ring_      = nullptr;
    size_t          sq_ring_size_ = 0;
    void*           cq_ring_      = nullptr;
    size_t          cq_ring_size_ = 0;
    io_uring_sqe*   sqes_         = nullptr;
    size_t          sqes_size_    = 0;
    uint32_t*       sq_head_      = nullptr;
    uint32_t*       sq_tail_      = nullptr;
    uint32_t*       sq_array_     = nullptr;
    uint32_t        sq_mask_      = 0;
    uint32_t        sq_entries_   = 0;
    uint32_t*       cq_head_      = nullptr;
    uint32_t*       cq_tail_      = nullptr;
    io_uring_cqe*   cqes_         = nullptr;
    uint32_t        cq_mask_      = 0;

    // Persistent multi-thread O_DIRECT pool (lazily initialized on first large-block batch)
    static constexpr size_t  kWorkerBounceBytes    = 3ULL << 20; // 3 MiB/thread (fits 1 whole 2.6 MiB expert in 1 O_DIRECT pread)
    bool                     pool_enabled_         = true;
    int                      desired_pool_threads_ = 8;
    std::vector<std::thread> workers_;
    std::vector<uint8_t*>    worker_bounce_;
    std::mutex               pool_mtx_;
    std::condition_variable  pool_cv_;
    std::condition_variable  done_cv_;
    bool                     pool_stop_            = false;
    uint64_t                 pool_gen_             = 0;
    std::atomic<int>         pool_next_{0};
    int                      pool_count_           = 0;
    int                      pool_remaining_       = 0;
    const BlockReadOp*       pool_ops_             = nullptr;
    int                      pool_errno_           = 0;
    std::vector<BlockReadOp> striped_ops_;

    void ensure_pool_started() {
        if (!workers_.empty() || desired_pool_threads_ < 2) return;
        pool_stop_ = false;
        pool_gen_  = 0;
        // Allocate per-worker 4K-aligned anonymous RAM bounce buffers so O_DIRECT never falls back
        // to locked buffered page-cache reads when op.dst is a DRM/GPU VM_PFNMAP|VM_IO mapping
        // (e.g. Intel Level Zero sycl::aligned_alloc_host /dev/dri/renderD128).
        worker_bounce_.assign(size_t(desired_pool_threads_), nullptr);
        for (int t = 0; t < desired_pool_threads_; ++t) {
            void* p = nullptr;
            if (posix_memalign(&p, 4096, kWorkerBounceBytes) == 0 && p != nullptr) {
                worker_bounce_[size_t(t)] = reinterpret_cast<uint8_t*>(p);
            }
        }
        int n_bg = desired_pool_threads_ - 1; // caller participates as worker 0
        workers_.reserve(size_t(n_bg));
        for (int t = 0; t < n_bg; ++t) {
            int wid = t + 1;
            workers_.emplace_back([this, wid]() { worker_loop(wid); });
        }
        using_pool = true;
        pool_threads = desired_pool_threads_;
    }

    void stop_pool() {
        if (!workers_.empty()) {
            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                pool_stop_ = true;
                pool_gen_++;
            }
            pool_cv_.notify_all();
            for (auto& w : workers_) {
                if (w.joinable()) w.join();
            }
            workers_.clear();
        }
        for (uint8_t* p : worker_bounce_) {
            if (p) ::free(p);
        }
        worker_bounce_.clear();
        using_pool = false;
        pool_threads = 0;
    }

    void pread_exact_with_bounce(const BlockReadOp& op, uint8_t* bounce) {
        if (!is_direct || !bounce || (op.offset & 4095ULL) != 0) {
            pread_exact(op);
            return;
        }
        if (op.offset >= file_size) return;
        size_t max_avail = size_t(file_size - op.offset);
        size_t target = std::min(op.len, max_avail);
        size_t done = 0;
        auto* dst = reinterpret_cast<uint8_t*>(op.dst);
        while (done < target) {
            size_t chunk_target = std::min(target - done, kWorkerBounceBytes);
            size_t chunk_req    = (chunk_target + 4095ULL) & ~4095ULL;
            size_t chunk_done   = 0;
            while (chunk_done < chunk_target) {
                size_t req = ((chunk_req - chunk_done) + 4095ULL) & ~4095ULL;
                ssize_t n = ::pread(fd, bounce + chunk_done, req, off_t(op.offset + done + chunk_done));
                if (n < 0) {
                    if (errno == EINTR) continue;
                    throw std::runtime_error("pread bounce failed: errno=" + std::to_string(errno));
                }
                if (n == 0) break;
                chunk_done += size_t(n);
            }
            size_t copy_n = std::min(chunk_done, chunk_target);
            if (copy_n == 0) break;
            std::memcpy(dst + done, bounce, copy_n);
            done += copy_n;
        }
    }

    void run_pool_work_stealing(int wid) {
        const BlockReadOp* ops = pool_ops_;
        int cnt = pool_count_;
        uint8_t* bounce = (wid >= 0 && size_t(wid) < worker_bounce_.size()) ? worker_bounce_[size_t(wid)] : nullptr;
        for (;;) {
            int i = pool_next_.fetch_add(1, std::memory_order_relaxed);
            if (i >= cnt) break;
            try {
                pread_exact_with_bounce(ops[i], bounce);
            } catch (...) {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                if (pool_errno_ == 0) pool_errno_ = (errno ? errno : EIO);
            }
        }
    }

    void worker_loop(int wid) {
        uint64_t my_gen = 0;
        for (;;) {
            {
                std::unique_lock<std::mutex> lk(pool_mtx_);
                pool_cv_.wait(lk, [&]() { return pool_stop_ || pool_gen_ != my_gen; });
                if (pool_stop_) return;
                my_gen = pool_gen_;
            }
            run_pool_work_stealing(wid);
            {
                std::lock_guard<std::mutex> lk(pool_mtx_);
                if (--pool_remaining_ == 0) {
                    done_cv_.notify_one();
                }
            }
        }
    }

    void read_batch_parallel_striped(const BlockReadOp* ops, int count, size_t /*total_b*/) {
        ensure_pool_started();
        if (workers_.empty()) {
            read_batch_pread(ops, count);
            return;
        }
        const int n_workers = int(workers_.size()) + 1;
        const BlockReadOp* run_ops = ops;
        int run_cnt = count;

        // When fewer ops than workers, stripe large 4K-aligned ops into >= 512 KiB sub-reads
        // so even 1-4 missed experts decrypt across all CPU AES-NI cores without tiny-chunk overhead!
        if (count < n_workers) {
            striped_ops_.clear();
            int slices_per_op = (n_workers + count - 1) / count;
            for (int i = 0; i < count; ++i) {
                const auto& op = ops[i];
                size_t stripe = std::max<size_t>(512ULL << 10, ((op.len / size_t(slices_per_op)) + 4095ULL) & ~4095ULL);
                stripe = (stripe + 4095ULL) & ~4095ULL;
                bool can_stripe = (op.len > stripe) &&
                                  ((op.offset & 4095ULL) == 0) &&
                                  (!is_direct || (op.len & 4095ULL) == 0);
                if (!can_stripe) {
                    striped_ops_.push_back(op);
                    continue;
                }
                size_t pos = 0;
                auto* base = reinterpret_cast<uint8_t*>(op.dst);
                while (pos < op.len) {
                    size_t rem = op.len - pos;
                    size_t take = (rem > stripe) ? stripe : rem;
                    if (is_direct && rem > stripe) take = (take & ~4095ULL);
                    striped_ops_.push_back(BlockReadOp{base + pos, take, op.offset + uint64_t(pos)});
                    pos += take;
                }
            }
            run_ops = striped_ops_.data();
            run_cnt = int(striped_ops_.size());
        }

        if (run_cnt <= 1) {
            uint8_t* bounce = worker_bounce_.empty() ? nullptr : worker_bounce_[0];
            pread_exact_with_bounce(run_ops[0], bounce);
            return;
        }

        {
            std::lock_guard<std::mutex> lk(pool_mtx_);
            pool_ops_       = run_ops;
            pool_count_     = run_cnt;
            pool_errno_     = 0;
            pool_remaining_ = int(workers_.size());
            pool_next_.store(0, std::memory_order_relaxed);
            pool_gen_++;
        }
        pool_cv_.notify_all();

        // Caller participates directly as worker 0
        run_pool_work_stealing(0);

        int err = 0;
        {
            std::unique_lock<std::mutex> lk(pool_mtx_);
            done_cv_.wait(lk, [&]() { return pool_remaining_ == 0; });
            err = pool_errno_;
        }
        if (err != 0) {
            throw std::runtime_error("parallel striped pread failed: errno=" + std::to_string(err));
        }
    }

    bool init_uring(uint32_t qd) {
        io_uring_params params{};
        int rfd = int(syscall(__NR_io_uring_setup, qd, &params));
        if (rfd < 0) {
            return false;
        }
        ring_fd_ = rfd;
        sq_ring_size_ = params.sq_off.array + params.sq_entries * sizeof(uint32_t);
        cq_ring_size_ = params.cq_off.cqes  + params.cq_entries * sizeof(io_uring_cqe);
        if (params.features & IORING_FEAT_SINGLE_MMAP) {
            size_t sz = std::max(sq_ring_size_, cq_ring_size_);
            sq_ring_size_ = cq_ring_size_ = sz;
        }
        sq_ring_ = mmap(nullptr, sq_ring_size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQ_RING);
        if (sq_ring_ == MAP_FAILED) { sq_ring_ = nullptr; teardown_uring(); return false; }
        if (params.features & IORING_FEAT_SINGLE_MMAP) {
            cq_ring_ = sq_ring_;
        } else {
            cq_ring_ = mmap(nullptr, cq_ring_size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_CQ_RING);
            if (cq_ring_ == MAP_FAILED) { cq_ring_ = nullptr; teardown_uring(); return false; }
        }
        sqes_size_ = params.sq_entries * sizeof(io_uring_sqe);
        sqes_ = reinterpret_cast<io_uring_sqe*>(
            mmap(nullptr, sqes_size_, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, ring_fd_, IORING_OFF_SQES));
        if (sqes_ == MAP_FAILED) { sqes_ = nullptr; teardown_uring(); return false; }

        auto* sqb = reinterpret_cast<uint8_t*>(sq_ring_);
        auto* cqb = reinterpret_cast<uint8_t*>(cq_ring_);
        sq_head_    = reinterpret_cast<uint32_t*>(sqb + params.sq_off.head);
        sq_tail_    = reinterpret_cast<uint32_t*>(sqb + params.sq_off.tail);
        sq_mask_    = *reinterpret_cast<uint32_t*>(sqb + params.sq_off.ring_mask);
        sq_entries_ = params.sq_entries;
        sq_array_   = reinterpret_cast<uint32_t*>(sqb + params.sq_off.array);

        cq_head_    = reinterpret_cast<uint32_t*>(cqb + params.cq_off.head);
        cq_tail_    = reinterpret_cast<uint32_t*>(cqb + params.cq_off.tail);
        cq_mask_    = *reinterpret_cast<uint32_t*>(cqb + params.cq_off.ring_mask);
        cqes_       = reinterpret_cast<io_uring_cqe*>(cqb + params.cq_off.cqes);
        using_uring = true;
        return true;
    }

    void teardown_uring() {
        if (sqes_ && sqes_ != MAP_FAILED) { munmap(sqes_, sqes_size_); sqes_ = nullptr; }
        if (cq_ring_ && cq_ring_ != MAP_FAILED && cq_ring_ != sq_ring_) munmap(cq_ring_, cq_ring_size_);
        cq_ring_ = nullptr;
        if (sq_ring_ && sq_ring_ != MAP_FAILED) { munmap(sq_ring_, sq_ring_size_); sq_ring_ = nullptr; }
        if (ring_fd_ >= 0) { ::close(ring_fd_); ring_fd_ = -1; }
        using_uring = false;
    }

    void pread_exact(const BlockReadOp& op) {
        size_t want = op.len;
        if (op.offset >= file_size) return;
        size_t max_avail = size_t(file_size - op.offset);
        size_t target = std::min(want, max_avail);
        size_t done = 0;
        while (done < target) {
            size_t req = is_direct ? ((want - done + 4095ULL) & ~4095ULL) : (target - done);
            ssize_t n = ::pread(fd, reinterpret_cast<uint8_t*>(op.dst) + done, req, off_t(op.offset + done));
            if (n < 0) {
                if (errno == EINTR) continue;
                throw std::runtime_error("pread failed: errno=" + std::to_string(errno));
            }
            if (n == 0) break;
            done += size_t(n);
        }
        if (!is_direct && target > 0) {
            posix_fadvise(fd, off_t(op.offset), off_t(target), POSIX_FADV_DONTNEED);
        }
    }

    void verify_or_finish_op(const BlockReadOp& op, int32_t res) {
        size_t expected = (op.offset < file_size) ? std::min<size_t>(op.len, size_t(file_size - op.offset)) : 0;
        if (res < 0 || size_t(res) < expected) {
            pread_exact(op);
        }
    }

    void read_batch_uring(const BlockReadOp* ops, int count) {
        int off = 0;
        while (off < count) {
            int n = std::min<int>(count - off, int(sq_entries_));
            uint32_t tail = *sq_tail_;
            for (int i = 0; i < n; ++i) {
                uint32_t idx = tail & sq_mask_;
                io_uring_sqe& sqe = sqes_[idx];
                std::memset(&sqe, 0, sizeof(sqe));
                sqe.opcode    = IORING_OP_READ;
                sqe.fd        = fd;
                sqe.off       = ops[off + i].offset;
                sqe.addr      = reinterpret_cast<uint64_t>(ops[off + i].dst);
                sqe.len       = uint32_t(ops[off + i].len);
                sqe.user_data = uint64_t(i);
                sq_array_[idx] = idx;
                tail++;
            }
            std::atomic_thread_fence(std::memory_order_release);
            *sq_tail_ = tail;

            int submitted = 0;
            while (submitted < n) {
                long r = syscall(__NR_io_uring_enter, ring_fd_, uint32_t(n - submitted),
                                 uint32_t(n - submitted), IORING_ENTER_GETEVENTS, nullptr, size_t(0));
                if (r < 0) {
                    if (errno == EINTR) continue;
                    // Fallback to pread for this chunk
                    read_batch_pread(ops + off, n);
                    submitted = n;
                    break;
                }
                submitted += int(r);
            }

            int completed = 0;
            while (completed < n) {
                uint32_t head = *cq_head_;
                uint32_t ctail = *cq_tail_;
                std::atomic_thread_fence(std::memory_order_acquire);
                if (head == ctail) {
                    long r = syscall(__NR_io_uring_enter, ring_fd_, 0u, uint32_t(n - completed),
                                     IORING_ENTER_GETEVENTS, nullptr, size_t(0));
                    if (r < 0 && errno == EINTR) continue;
                    if (r < 0) break;
                    continue;
                }
                while (head != ctail && completed < n) {
                    const io_uring_cqe& cqe = cqes_[head & cq_mask_];
                    int32_t res = cqe.res;
                    uint64_t ud = cqe.user_data;
                    head++;
                    completed++;
                    if (ud < uint64_t(n)) {
                        verify_or_finish_op(ops[off + int(ud)], res);
                    }
                }
                std::atomic_thread_fence(std::memory_order_release);
                *cq_head_ = head;
            }
            off += n;
        }
    }

    void read_batch_pread(const BlockReadOp* ops, int count) {
        if (count <= 4) {
            for (int i = 0; i < count; ++i) pread_exact(ops[i]);
            return;
        }
        int nth = std::min<int>(8, count);
        std::vector<std::thread> th;
        th.reserve(size_t(nth - 1));
        int chunk = (count + nth - 1) / nth;
        auto work = [&](int b, int e) {
            for (int i = b; i < e; ++i) pread_exact(ops[i]);
        };
        for (int t = 1; t < nth; ++t) {
            int b = t * chunk;
            int e = std::min(count, b + chunk);
            if (b < e) th.emplace_back(work, b, e);
        }
        work(0, std::min(count, chunk));
        for (auto& x : th) x.join();
    }
};

} // namespace halo
