#pragma once
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <queue>
#include <string>
#include <thread>
#include <vector>

namespace halo::npu {

// 3-tier priority ordering:
//   HIGH            : sub-50ms routing/RAG models (decider-0.8b, qwen3-embedding-0.6b, qwen3-reranker-0.6b)
//   NORMAL          : short chat & ASR chunks (qwen3.5-2b, qwen3-asr-0.6b)
//   LOW_PREEMPTIBLE : multi-step image generation (flux2-klein-4b) yielding between diffusion steps
enum class NpuPriority : int {
    HIGH = 0,
    NORMAL = 1,
    LOW_PREEMPTIBLE = 2
};

struct NpuJob {
    NpuPriority priority = NpuPriority::NORMAL;
    uint64_t seq_id = 0;
    std::string tag;
    // Returns true if another step remains (will be re-enqueued so higher-priority jobs can preempt);
    // returns false once the job has finished.
    std::function<bool()> step_fn;
    std::shared_ptr<std::promise<void>> done;
};

struct NpuJobCompare {
    // std::priority_queue puts the "largest" element on top, so invert comparison:
    // smaller priority enum wins; ties broken by smaller seq_id (FIFO).
    bool operator()(const NpuJob& a, const NpuJob& b) const {
        if (int(a.priority) != int(b.priority)) return int(a.priority) > int(b.priority);
        return a.seq_id > b.seq_id;
    }
};

// Dedicated NPU worker thread completely independent from the GPU ServerScheduler.
// Supports step-level preemption so high-priority micro-models preempt multi-step diffusion jobs.
struct NpuScheduler {
    std::mutex mu;
    std::condition_variable cv;
    std::priority_queue<NpuJob, std::vector<NpuJob>, NpuJobCompare> q;
    std::thread worker;
    std::atomic<bool> running{false};
    std::atomic<uint64_t> next_seq{1};
    std::atomic<uint64_t> steps_executed{0};

    NpuScheduler() = default;
    ~NpuScheduler() { stop(); }

    NpuScheduler(const NpuScheduler&) = delete;
    NpuScheduler& operator=(const NpuScheduler&) = delete;

    void start() {
        bool expected = false;
        if (!running.compare_exchange_strong(expected, true)) return;
        worker = std::thread([this]() { loop(); });
    }

    void stop() {
        bool expected = true;
        if (!running.compare_exchange_strong(expected, false)) return;
        {
            std::lock_guard<std::mutex> lk(mu);
            cv.notify_all();
        }
        if (worker.joinable()) worker.join();
        // Fail/unblock any remaining queued jobs cleanly
        std::lock_guard<std::mutex> lk(mu);
        while (!q.empty()) {
            auto job = q.top();
            q.pop();
            if (job.done) {
                try { job.done->set_value(); } catch (...) {}
            }
        }
    }

    // Submit a single-step job (non-preemptible atomic NPU call).
    std::future<void> submit_once(NpuPriority prio, std::string tag, std::function<void()> fn) {
        return submit_stepped(prio, std::move(tag), [f = std::move(fn)]() {
            f();
            return false;
        });
    }

    // Submit a multi-step job; step_fn returns true while more steps remain.
    std::future<void> submit_stepped(NpuPriority prio, std::string tag, std::function<bool()> step_fn) {
        auto p = std::make_shared<std::promise<void>>();
        auto fut = p->get_future();
        if (!running.load()) {
            p->set_exception(std::make_exception_ptr(std::runtime_error("NpuScheduler not running")));
            return fut;
        }
        NpuJob job;
        job.priority = prio;
        job.seq_id = next_seq.fetch_add(1);
        job.tag = std::move(tag);
        job.step_fn = std::move(step_fn);
        job.done = p;
        {
            std::lock_guard<std::mutex> lk(mu);
            q.push(std::move(job));
        }
        cv.notify_one();
        return fut;
    }

    void run_sync(NpuPriority prio, std::string tag, std::function<void()> fn) {
        submit_once(prio, std::move(tag), std::move(fn)).get();
    }

private:
    void loop() {
        while (true) {
            NpuJob job;
            {
                std::unique_lock<std::mutex> lk(mu);
                cv.wait(lk, [&]() { return !running.load() || !q.empty(); });
                if (!running.load() && q.empty()) return;
                job = q.top();
                q.pop();
            }

            bool more = false;
            std::exception_ptr ex = nullptr;
            try {
                more = job.step_fn();
                steps_executed.fetch_add(1);
            } catch (...) {
                ex = std::current_exception();
                more = false;
            }

            if (more && running.load()) {
                std::lock_guard<std::mutex> lk(mu);
                q.push(std::move(job));
                cv.notify_one();
            } else if (job.done) {
                if (ex) job.done->set_exception(ex);
                else job.done->set_value();
            }
        }
    }
};

} // namespace halo::npu
