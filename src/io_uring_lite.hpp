#pragma once
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fcntl.h>
#include <linux/io_uring.h>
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

// Zero-dependency Linux io_uring + O_DIRECT block reader with automatic pread() fallback.
// Shared by Mode 1 (Engram/PLE NVMe row cache) and Mode 3 (MoE expert NVMe LRU slab).
class AsyncBlockReader {
public:
    int      fd         = -1;
    uint64_t file_size  = 0;
    bool     is_direct  = false;
    bool     using_uring = false;
    uint32_t queue_depth = 256;

    AsyncBlockReader() = default;
    ~AsyncBlockReader() { close_all(); }
    AsyncBlockReader(const AsyncBlockReader&) = delete;
    AsyncBlockReader& operator=(const AsyncBlockReader&) = delete;

    void close_all() {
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
        return true;
    }

    // Blocking batched read: submits up to queue_depth concurrent NVMe reads per syscall.
    // All ops must satisfy O_DIRECT alignment when is_direct == true (4096-byte offset, addr, and len).
    void read_batch(const BlockReadOp* ops, int count) {
        if (count <= 0) return;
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
        for (auto& t : th) t.join();
    }
};

} // namespace halo
