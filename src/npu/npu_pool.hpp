#pragma once
#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__AVX512F__) || defined(__AVX2__)
#include <immintrin.h>
#endif

namespace halo::npu {

// ============================================================================
// Persistent Ultra-Low-Latency Zen 5 Thread Pool (~0.3 us spin-wake, 0% idle CPU)
// ============================================================================
struct NpuThreadPool {
    int n_threads = 1;
    std::vector<std::thread> workers;
    std::mutex mu;
    std::condition_variable cv_work;
    std::condition_variable cv_done;
    std::atomic<bool> stop_flag{false};
    const std::function<void(int, int)>* current_fn_ptr = nullptr;
    int current_n = 0;
    int current_nt = 1;
    std::atomic<uint64_t> generation{0};
    std::atomic<int> active_workers{0};
    std::atomic<int> sleeping_workers{0};
    std::atomic<bool> main_sleeping{false};
    std::mutex call_mu;

    explicit NpuThreadPool(int threads = 0) {
        int hw = int(std::thread::hardware_concurrency());
        if (threads <= 0) threads = std::clamp(hw / 2, 4, 16); // 16 physical Zen 5 cores on Strix Halo
        n_threads = std::max(1, threads);
        workers.reserve(size_t(n_threads - 1));
        for (int tid = 1; tid < n_threads; ++tid) {
            workers.emplace_back([this, tid]() { worker_loop(tid); });
        }
    }

    ~NpuThreadPool() {
        stop_flag.store(true, std::memory_order_release);
        {
            std::lock_guard<std::mutex> lk(mu);
            generation.fetch_add(1, std::memory_order_acq_rel);
        }
        cv_work.notify_all();
        for (auto& w : workers) if (w.joinable()) w.join();
    }

    static NpuThreadPool& global() {
        static NpuThreadPool pool(16);
        return pool;
    }

    void parallel_for(int n_items, const std::function<void(int, int)>& fn) {
        if (n_items <= 0) return;
        if (n_threads <= 1 || n_items == 1) {
            fn(0, n_items);
            return;
        }
        std::lock_guard<std::mutex> call_lk(call_mu);
        int nt = std::min(n_threads, n_items);
        if (nt <= 1) {
            fn(0, n_items);
            return;
        }

        current_fn_ptr = &fn;
        current_n = n_items;
        current_nt = nt;
        // Always synchronize ALL (n_threads - 1) workers on every generation!
        // If only (nt - 1) workers were counted, an unwaited worker (tid >= nt)
        // could lag behind, observe a subsequent generation's larger current_nt,
        // execute it twice / double-decrement active_workers, and let parallel_for
        // return while another worker still dereferences the caller's stack frame.
        active_workers.store(n_threads - 1, std::memory_order_release);
        main_sleeping.store(false, std::memory_order_relaxed);
        generation.fetch_add(1, std::memory_order_seq_cst);

        if (sleeping_workers.load(std::memory_order_seq_cst) > 0) {
            std::lock_guard<std::mutex> lk(mu);
            cv_work.notify_all();
        }

        // Main thread runs chunk 0
        int chunk = (n_items + nt - 1) / nt;
        int i0 = 0;
        int i1 = std::min(n_items, chunk);
        if (i0 < i1) fn(i0, i1);

        // Spin briefly (~250 us) before sleeping on CV so back-to-back calls avoid Linux futex wakeups!
        for (int spin = 0; spin < 20000; ++spin) {
            if (active_workers.load(std::memory_order_acquire) == 0) return;
#if defined(__x86_64__)
            __builtin_ia32_pause();
#endif
        }
        std::unique_lock<std::mutex> lk(mu);
        main_sleeping.exchange(true, std::memory_order_seq_cst);
        cv_done.wait(lk, [&]() { return active_workers.load(std::memory_order_seq_cst) == 0; });
        main_sleeping.store(false, std::memory_order_relaxed);
    }

private:
    void worker_loop(int tid) {
        uint64_t seen_gen = 0;
        while (true) {
            // Short adaptive spin (~250 us) before sleeping so bursty NPU/attention loops have <0.5 us wake!
            uint64_t cur_gen = generation.load(std::memory_order_acquire);
            if (cur_gen == seen_gen) {
                for (int spin = 0; spin < 20000; ++spin) {
                    cur_gen = generation.load(std::memory_order_acquire);
                    if (cur_gen != seen_gen || stop_flag.load(std::memory_order_acquire)) break;
#if defined(__x86_64__)
                    __builtin_ia32_pause();
#endif
                }
            }
            if (stop_flag.load(std::memory_order_acquire)) return;
            if (cur_gen == seen_gen) {
                std::unique_lock<std::mutex> lk(mu);
                sleeping_workers.fetch_add(1, std::memory_order_seq_cst);
                cv_work.wait(lk, [&]() {
                    return stop_flag.load(std::memory_order_acquire) ||
                           generation.load(std::memory_order_seq_cst) != seen_gen;
                });
                sleeping_workers.fetch_sub(1, std::memory_order_seq_cst);
                if (stop_flag.load(std::memory_order_acquire)) return;
                cur_gen = generation.load(std::memory_order_acquire);
            }
            seen_gen = cur_gen;
            int n_items = current_n;
            int nt = current_nt;
            if (tid < nt) {
                const auto& fn = *current_fn_ptr;
                int chunk = (n_items + nt - 1) / nt;
                int i0 = tid * chunk;
                int i1 = std::min(n_items, i0 + chunk);
                if (i0 < i1) fn(i0, i1);
            }
            if (active_workers.fetch_sub(1, std::memory_order_seq_cst) == 1) {
                if (main_sleeping.load(std::memory_order_seq_cst)) {
                    std::lock_guard<std::mutex> lk(mu);
                    cv_done.notify_one();
                }
            }
        }
    }
};

// ============================================================================
// Fast Vectorized Math Primitives (AVX-512 on Zen 5, AVX2+FMA on Intel, clean scalar fallback)
// ============================================================================
#if defined(__AVX2__) && !defined(__AVX512F__)
inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    __m128 shuf = _mm_movehdup_ps(s);
    __m128 sums = _mm_add_ps(s, shuf);
    shuf = _mm_movehl_ps(shuf, sums);
    sums = _mm_add_ss(sums, shuf);
    return _mm_cvtss_f32(sums);
}

inline __m256 fast_exp_avx2(__m256 x) {
    const __m256 max_x = _mm256_set1_ps(88.3762626647949f);
    const __m256 min_x = _mm256_set1_ps(-88.3762626647949f);
    x = _mm256_min_ps(_mm256_max_ps(x, min_x), max_x);
    const __m256 log2ef = _mm256_set1_ps(1.44269504088896341f);
    const __m256 ln2_hi = _mm256_set1_ps(0.693359375f);
    const __m256 ln2_lo = _mm256_set1_ps(-2.12194440e-4f);
    __m256 fx = _mm256_round_ps(_mm256_mul_ps(x, log2ef), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 r  = _mm256_fnmadd_ps(fx, ln2_lo, _mm256_fnmadd_ps(fx, ln2_hi, x));
    __m256 y  = _mm256_set1_ps(1.9875691500e-4f);
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.3981999507e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(8.3334519073e-3f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(4.1665795894e-2f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(1.6666665459e-1f));
    y = _mm256_fmadd_ps(y, r, _mm256_set1_ps(5.0000001201e-1f));
    y = _mm256_fmadd_ps(y, _mm256_mul_ps(r, r), _mm256_add_ps(r, _mm256_set1_ps(1.0f)));
    __m256i emm0 = _mm256_cvtps_epi32(fx);
    emm0 = _mm256_slli_epi32(_mm256_add_epi32(emm0, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(y, _mm256_castsi256_ps(emm0));
}
#endif

inline float dot_f32_simd(const float* a, const float* b, int n) {
#if defined(__AVX512F__)
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    int i = 0;
    for (; i + 31 < n; i += 32) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i),      _mm512_loadu_ps(b + i),      s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i + 16), _mm512_loadu_ps(b + i + 16), s1);
    }
    s0 = _mm512_add_ps(s0, s1);
    for (; i + 15 < n; i += 16) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + i), _mm512_loadu_ps(b + i), s0);
    }
    float acc = _mm512_reduce_add_ps(s0);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#elif defined(__AVX2__)
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i),     _mm256_loadu_ps(b + i),     s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8), s1);
    }
    s0 = _mm256_add_ps(s0, s1);
    for (; i + 7 < n; i += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i), s0);
    }
    float acc = hsum256_ps(s0);
    for (; i < n; ++i) acc += a[i] * b[i];
    return acc;
#else
    float acc = 0.0f;
    for (int i = 0; i < n; ++i) acc += a[i] * b[i];
    return acc;
#endif
}

inline void axpy_f32_simd(float* dst, const float* src, float alpha, int n) {
#if defined(__AVX512F__)
    __m512 va = _mm512_set1_ps(alpha);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 vd = _mm512_loadu_ps(dst + i);
        __m512 vs = _mm512_loadu_ps(src + i);
        _mm512_storeu_ps(dst + i, _mm512_fmadd_ps(va, vs, vd));
    }
    for (; i < n; ++i) dst[i] += alpha * src[i];
#elif defined(__AVX2__)
    __m256 va = _mm256_set1_ps(alpha);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 vd = _mm256_loadu_ps(dst + i);
        __m256 vs = _mm256_loadu_ps(src + i);
        _mm256_storeu_ps(dst + i, _mm256_fmadd_ps(va, vs, vd));
    }
    for (; i < n; ++i) dst[i] += alpha * src[i];
#else
    for (int i = 0; i < n; ++i) dst[i] += alpha * src[i];
#endif
}

inline void add_vec_simd(float* dst, const float* src, int n) {
#if defined(__AVX512F__)
    int i = 0;
    for (; i + 15 < n; i += 16) {
        _mm512_storeu_ps(dst + i, _mm512_add_ps(_mm512_loadu_ps(dst + i), _mm512_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
#elif defined(__AVX2__)
    int i = 0;
    for (; i + 7 < n; i += 8) {
        _mm256_storeu_ps(dst + i, _mm256_add_ps(_mm256_loadu_ps(dst + i), _mm256_loadu_ps(src + i)));
    }
    for (; i < n; ++i) dst[i] += src[i];
#else
    for (int i = 0; i < n; ++i) dst[i] += src[i];
#endif
}

#if defined(__AVX512F__)
// Fast AVX-512 expf(x): range-reduced degree-5 minimax polynomial, max rel err < 3e-7
inline __m512 fast_exp_avx512(__m512 x) {
    const __m512 max_x = _mm512_set1_ps(88.3762626647949f);
    const __m512 min_x = _mm512_set1_ps(-88.3762626647949f);
    x = _mm512_min_ps(_mm512_max_ps(x, min_x), max_x);
    const __m512 log2ef = _mm512_set1_ps(1.44269504088896341f);
    const __m512 ln2_hi = _mm512_set1_ps(0.693359375f);
    const __m512 ln2_lo = _mm512_set1_ps(-2.12194440e-4f);
    __m512 fx = _mm512_roundscale_ps(_mm512_mul_ps(x, log2ef), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m512 r  = _mm512_fnmadd_ps(fx, ln2_lo, _mm512_fnmadd_ps(fx, ln2_hi, x));
    __m512 y = _mm512_set1_ps(1.9875691500e-4f);
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.3981999507e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(8.3334519073e-3f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(4.1665795894e-2f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(1.6666665459e-1f));
    y = _mm512_fmadd_ps(y, r, _mm512_set1_ps(5.0000001201e-1f));
    y = _mm512_fmadd_ps(y, _mm512_mul_ps(r, r), _mm512_add_ps(r, _mm512_set1_ps(1.0f)));
    __m512i emm0 = _mm512_cvtps_epi32(fx);
    emm0 = _mm512_slli_epi32(_mm512_add_epi32(emm0, _mm512_set1_epi32(127)), 23);
    return _mm512_mul_ps(y, _mm512_castsi512_ps(emm0));
}
#endif

// Vectorized in-place softmax exp: x[i] = exp(x[i] - max_v), returns sum
inline float exp_sub_max_sum_simd(float* x, int n, float max_v) {
#if defined(__AVX512F__)
    __m512 vmax = _mm512_set1_ps(max_v);
    __m512 vsum = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 e = fast_exp_avx512(_mm512_sub_ps(_mm512_loadu_ps(x + i), vmax));
        _mm512_storeu_ps(x + i, e);
        vsum = _mm512_add_ps(vsum, e);
    }
    float sum = _mm512_reduce_add_ps(vsum);
    for (; i < n; ++i) { float e = std::exp(x[i] - max_v); x[i] = e; sum += e; }
    return sum;
#elif defined(__AVX2__)
    __m256 vmax = _mm256_set1_ps(max_v);
    __m256 vsum = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 e = fast_exp_avx2(_mm256_sub_ps(_mm256_loadu_ps(x + i), vmax));
        _mm256_storeu_ps(x + i, e);
        vsum = _mm256_add_ps(vsum, e);
    }
    float sum = hsum256_ps(vsum);
    for (; i < n; ++i) { float e = std::exp(x[i] - max_v); x[i] = e; sum += e; }
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; ++i) { float e = std::exp(x[i] - max_v); x[i] = e; sum += e; }
    return sum;
#endif
}

// Vectorized gate[i] = silu(gate[i]) * up[i]
inline void silu_mul_vec_simd(float* gate, const float* up, int n) {
#if defined(__AVX512F__)
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 g = _mm512_loadu_ps(gate + i);
        __m512 u = _mm512_loadu_ps(up + i);
        __m512 e = fast_exp_avx512(_mm512_sub_ps(zero, g));
        __m512 s = _mm512_div_ps(g, _mm512_add_ps(one, e));
        _mm512_storeu_ps(gate + i, _mm512_mul_ps(s, u));
    }
    for (; i < n; ++i) { float g = gate[i]; gate[i] = (g / (1.0f + std::exp(-g))) * up[i]; }
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 g = _mm256_loadu_ps(gate + i);
        __m256 u = _mm256_loadu_ps(up + i);
        __m256 e = fast_exp_avx2(_mm256_sub_ps(zero, g));
        __m256 s = _mm256_div_ps(g, _mm256_add_ps(one, e));
        _mm256_storeu_ps(gate + i, _mm256_mul_ps(s, u));
    }
    for (; i < n; ++i) { float g = gate[i]; gate[i] = (g / (1.0f + std::exp(-g))) * up[i]; }
#else
    for (int i = 0; i < n; ++i) { float g = gate[i]; gate[i] = (g / (1.0f + std::exp(-g))) * up[i]; }
#endif
}

// Vectorized in-place x[i] = silu(x[i])
inline void silu_vec_simd(float* x, int n) {
#if defined(__AVX512F__)
    const __m512 one = _mm512_set1_ps(1.0f);
    const __m512 zero = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 g = _mm512_loadu_ps(x + i);
        __m512 e = fast_exp_avx512(_mm512_sub_ps(zero, g));
        _mm512_storeu_ps(x + i, _mm512_div_ps(g, _mm512_add_ps(one, e)));
    }
    for (; i < n; ++i) { float g = x[i]; x[i] = g / (1.0f + std::exp(-g)); }
#elif defined(__AVX2__)
    const __m256 one = _mm256_set1_ps(1.0f);
    const __m256 zero = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 g = _mm256_loadu_ps(x + i);
        __m256 e = fast_exp_avx2(_mm256_sub_ps(zero, g));
        _mm256_storeu_ps(x + i, _mm256_div_ps(g, _mm256_add_ps(one, e)));
    }
    for (; i < n; ++i) { float g = x[i]; x[i] = g / (1.0f + std::exp(-g)); }
#else
    for (int i = 0; i < n; ++i) { float g = x[i]; x[i] = g / (1.0f + std::exp(-g)); }
#endif
}

inline void fp32_to_bf16_vec(const float* src, uint16_t* dst, int n) {
#if defined(__AVX512F__) && defined(__AVX512BF16__)
    int i = 0;
    for (; i + 31 < n; i += 32) {
        __m512 v0 = _mm512_loadu_ps(src + i);
        __m512 v1 = _mm512_loadu_ps(src + i + 16);
        __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
        _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), reinterpret_cast<__m512i>(bh));
    }
    for (; i < n; ++i) {
        uint32_t u = 0; std::memcpy(&u, src + i, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = uint16_t(u >> 16);
    }
#else
    for (int i = 0; i < n; ++i) {
        uint32_t u = 0; std::memcpy(&u, src + i, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        dst[i] = uint16_t(u >> 16);
    }
#endif
}

inline void bf16_to_fp32_vec(const uint16_t* src, float* dst, int n, bool accum = false) {
#if defined(__AVX512F__)
    int i = 0;
    if (!accum) {
        for (; i + 31 < n; i += 32) {
            __m512 vf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))), 16));
            __m512 vf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16))), 16));
            _mm512_storeu_ps(dst + i, vf0);
            _mm512_storeu_ps(dst + i + 16, vf1);
        }
    } else {
        for (; i + 31 < n; i += 32) {
            __m512 vf0 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i))), 16));
            __m512 vf1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i + 16))), 16));
            _mm512_storeu_ps(dst + i, _mm512_add_ps(vf0, _mm512_loadu_ps(dst + i)));
            _mm512_storeu_ps(dst + i + 16, _mm512_add_ps(vf1, _mm512_loadu_ps(dst + i + 16)));
        }
    }
    for (; i + 15 < n; i += 16) {
        __m256i v16 = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
        __m512i v32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(v16), 16);
        __m512 vf = _mm512_castsi512_ps(v32);
        if (accum) vf = _mm512_add_ps(vf, _mm512_loadu_ps(dst + i));
        _mm512_storeu_ps(dst + i, vf);
    }
    for (; i < n; ++i) {
        uint32_t u = uint32_t(src[i]) << 16;
        float f = 0.0f; std::memcpy(&f, &u, 4);
        if (accum) dst[i] += f; else dst[i] = f;
    }
#elif defined(__AVX2__)
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m128i v16 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
        __m256i v32 = _mm256_slli_epi32(_mm256_cvtepu16_epi32(v16), 16);
        __m256 vf = _mm256_castsi256_ps(v32);
        if (accum) vf = _mm256_add_ps(vf, _mm256_loadu_ps(dst + i));
        _mm256_storeu_ps(dst + i, vf);
    }
    for (; i < n; ++i) {
        uint32_t u = uint32_t(src[i]) << 16;
        float f = 0.0f; std::memcpy(&f, &u, 4);
        if (accum) dst[i] += f; else dst[i] = f;
    }
#else
    for (int i = 0; i < n; ++i) {
        uint32_t u = uint32_t(src[i]) << 16;
        float f = 0.0f; std::memcpy(&f, &u, 4);
        if (accum) dst[i] += f; else dst[i] = f;
    }
#endif
}

// ============================================================================
// Fast Q4_0 Symmetric Group-32 Packed Weight Matrix for T=1 Decode GEMV
// 18 bytes / 32 weights = 4.5 bpw (3.8x less memory bandwidth than BF16!)
// Layout per 32-weight block: float scale (4B) + 16 packed bytes (lo=elem 0..15, hi=elem 16..31)
// ============================================================================
struct Q4DecodeMatrix {
    int rows = 0;
    int cols = 0;
    int n_blocks_per_row = 0;
    std::vector<float> scales;   // [rows * n_blocks_per_row]
    std::vector<uint8_t> qs;     // [rows * n_blocks_per_row * 16] (lo nibble = [0..15], hi nibble = [16..31], biased +8)

    void pack_from_bf16(const std::vector<uint16_t>& w_bf16, int N, int K) {
        rows = N;
        cols = K;
        n_blocks_per_row = K / 32;
        scales.resize(size_t(N) * n_blocks_per_row);
        qs.resize(size_t(N) * n_blocks_per_row * 16);

        NpuThreadPool::global().parallel_for(N, [&](int r0, int r1) {
            float tmp[32];
            for (int r = r0; r < r1; ++r) {
                const uint16_t* src = w_bf16.data() + size_t(r) * K;
                for (int b = 0; b < n_blocks_per_row; ++b) {
                    float amax = 0.0f;
                    for (int j = 0; j < 32; ++j) {
                        uint32_t u = uint32_t(src[b * 32 + j]) << 16;
                        float f = 0.0f; std::memcpy(&f, &u, 4);
                        tmp[j] = f;
                        float a = std::fabs(f);
                        if (a > amax) amax = a;
                    }
                    float d = amax / 7.0f;
                    float id = (d > 1e-12f) ? (1.0f / d) : 0.0f;
                    scales[size_t(r) * n_blocks_per_row + b] = d;
                    uint8_t* dst = qs.data() + (size_t(r) * n_blocks_per_row + b) * 16;
                    for (int j = 0; j < 16; ++j) {
                        int q0 = std::clamp(int(std::lrintf(tmp[j] * id)) + 8, 0, 15);
                        int q1 = std::clamp(int(std::lrintf(tmp[j + 16] * id)) + 8, 0, 15);
                        dst[j] = uint8_t(q0 | (q1 << 4));
                    }
                }
            }
        });
    }

    // Parallel AVX-512 Q4_0 GEMV: y[rows] = W_q4[rows, cols] @ x[cols]
    void gemv(const float* x, float* y) const {
        const int nb = n_blocks_per_row;
        NpuThreadPool::global().parallel_for(rows, [&](int r0, int r1) {
#if defined(__AVX512F__)
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m512i bias8   = _mm512_set1_epi32(8);
#elif defined(__AVX2__)
            const __m128i mask_lo = _mm_set1_epi8(0x0F);
            const __m256i bias8   = _mm256_set1_epi32(8);
#endif
            for (int r = r0; r < r1; ++r) {
                const float* sc = scales.data() + size_t(r) * nb;
                const uint8_t* qptr = qs.data() + size_t(r) * nb * 16;
#if defined(__AVX512F__)
                __m512 acc0 = _mm512_setzero_ps();
                __m512 acc1 = _mm512_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr + b * 16));
                    __m128i lo8 = _mm_and_si128(packed, mask_lo);
                    __m128i hi8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
                    __m512 w0 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(lo8), bias8));
                    __m512 w1 = _mm512_cvtepi32_ps(_mm512_sub_epi32(_mm512_cvtepu8_epi32(hi8), bias8));
                    __m512 vd = _mm512_set1_ps(sc[b]);
                    __m512 x0 = _mm512_loadu_ps(x + b * 32);
                    __m512 x1 = _mm512_loadu_ps(x + b * 32 + 16);
                    acc0 = _mm512_fmadd_ps(_mm512_mul_ps(w0, vd), x0, acc0);
                    acc1 = _mm512_fmadd_ps(_mm512_mul_ps(w1, vd), x1, acc1);
                }
                y[r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1));
#elif defined(__AVX2__)
                __m256 acc0 = _mm256_setzero_ps();
                __m256 acc1 = _mm256_setzero_ps();
                for (int b = 0; b < nb; ++b) {
                    __m128i packed = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qptr + b * 16));
                    __m128i lo8 = _mm_and_si128(packed, mask_lo);
                    __m128i hi8 = _mm_and_si128(_mm_srli_epi16(packed, 4), mask_lo);
                    __m256 vd = _mm256_set1_ps(sc[b]);
                    __m256 w0 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(lo8), bias8));
                    __m256 w1 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(lo8, 8)), bias8));
                    __m256 w2 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(hi8), bias8));
                    __m256 w3 = _mm256_cvtepi32_ps(_mm256_sub_epi32(_mm256_cvtepu8_epi32(_mm_srli_si128(hi8, 8)), bias8));
                    const float* xp = x + b * 32;
                    acc0 = _mm256_fmadd_ps(_mm256_mul_ps(w0, vd), _mm256_loadu_ps(xp +  0), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_mul_ps(w1, vd), _mm256_loadu_ps(xp +  8), acc1);
                    acc0 = _mm256_fmadd_ps(_mm256_mul_ps(w2, vd), _mm256_loadu_ps(xp + 16), acc0);
                    acc1 = _mm256_fmadd_ps(_mm256_mul_ps(w3, vd), _mm256_loadu_ps(xp + 24), acc1);
                }
                y[r] = hsum256_ps(_mm256_add_ps(acc0, acc1));
#else
                float sum = 0.0f;
                for (int b = 0; b < nb; ++b) {
                    float d = sc[b];
                    const uint8_t* qp = qptr + b * 16;
                    const float* xp = x + b * 32;
                    float blk_s = 0.0f;
                    for (int j = 0; j < 16; ++j) {
                        int q0 = int(qp[j] & 0x0F) - 8;
                        int q1 = int(qp[j] >> 4) - 8;
                        blk_s += float(q0) * xp[j] + float(q1) * xp[j + 16];
                    }
                    sum += blk_s * d;
                }
                y[r] = sum;
#endif
            }
        });
    }
};

// ============================================================================
// Asymmetric Tile Buffering (ATB) BFP16ebs8 Weight Packing & Zen 5 AVX-512 GEMM
//
// Format matches AMD mlir-aie ATB config1 (A=bf16, B=bfp16ebs8, C=bf16):
//  - L1 tile: 64(K) x 128(N), outer column-major over L1 tiles.
//  - Inside each L1 tile: 8 super-block column pairs (16 cols each),
//    8 K-blocks of 8 rows, 16 cols -> each 9-byte v8bfp16ebs8 block holds
//    [shared_exp, int8_t mantissa[0..7]] for 8 contiguous K elements of 1 col!
//  - 1.125 bytes/weight (44% less RAM than BF16, cosine sim > 0.99995!).
//  - Used BOTH by XDNA2 ATB kernels (20.8 TFLOPS) AND directly by Zen 5
//    AVX-512 _mm512_dpbf16_ps for small-M & overlapped tail rows (ZERO extra RAM!).
// ============================================================================
inline const float* bfp16ebs8_exp_table() {
    static float tbl[256];
    static bool init = false;
    if (!init) {
        tbl[0] = 0.0f;
        for (int e = 1; e < 255; ++e) tbl[e] = std::ldexp(1.0f, e - 127 - 6);
        tbl[255] = 0.0f;
        init = true;
    }
    return tbl;
}

inline void encode_v8bfp16ebs8(const uint32_t u[8], uint8_t* dst) {
    uint32_t max_exp = 0;
    for (int j = 0; j < 8; ++j) {
        uint32_t e = (u[j] >> 23) & 0xFFu;
        if (e > max_exp) max_exp = e;
    }
    dst[0] = uint8_t(max_exp);
    for (int j = 0; j < 8; ++j) {
        uint32_t uj = u[j];
        if ((uj & 0x7FFFFFFFu) == 0u) {
            dst[1 + j] = 0u;
            continue;
        }
        uint32_t sign = uj & 0x80000000u;
        uint32_t e    = (uj >> 23) & 0xFFu;
        uint32_t m    = uj & 0x007FFFFFu;
        if (e) m |= 0x00800000u;
        if (e >= 255u) {
            dst[1 + j] = 0u;
            continue;
        }
        m = sign ? (~m + 1u) : m;
        uint8_t v = uint8_t(m >> 17);
        uint32_t diff = max_exp - e;
        if (diff >= 32u) v = sign ? 0xFFu : 0x00u;
        else v = uint8_t(int8_t(v) >> diff);
        dst[1 + j] = v;
    }
}

// Pack a [tile_dim x tile_dim] (K x N) ATB bfp16ebs8 tile from row-major [N_orig, K_orig] BF16 weights.
// tile_dim must be a multiple of 128 (e.g. 1024 or 3072). dst must hold tile_dim * tile_dim * 9 / 8 bytes.
inline void pack_bfp16ebs8_atb_tile(const uint16_t* w_nk, int N_orig, int K_orig,
                                    int n0, int k0, int tile_dim, uint8_t* dst) {
    const int n_l1_cols = tile_dim / 128;
    const int n_l1_rows = tile_dim / 64;
    constexpr size_t L1_BYTES = 64u * 128u * 9u / 8u; // 9216 bytes

    auto pack_col_range = [&](int c0, int c1) {
        uint32_t u[8];
        for (int l1c = c0; l1c < c1; ++l1c) {
            for (int l1r = 0; l1r < n_l1_rows; ++l1r) {
                uint8_t* out = dst + (size_t(l1c) * n_l1_rows + l1r) * L1_BYTES;
                for (int sp = 0; sp < 8; ++sp) {
                    for (int sbr = 0; sbr < 8; ++sbr) {
                        int r_base = k0 + l1r * 64 + sbr * 8;
                        for (int col = 0; col < 16; ++col) {
                            int c_glob = n0 + l1c * 128 + sp * 16 + col;
                            if (c_glob < N_orig) {
                                const uint16_t* wrow = w_nk + size_t(c_glob) * K_orig;
                                if (r_base + 8 <= K_orig) {
                                    for (int j = 0; j < 8; ++j) {
                                        uint32_t v = uint32_t(wrow[r_base + j]) << 16;
                                        u[j] = ((v & 0x7FFFFFFFu) == 0u) ? 0u : v;
                                    }
                                } else {
                                    for (int j = 0; j < 8; ++j) {
                                        int r = r_base + j;
                                        uint32_t v = (r < K_orig) ? (uint32_t(wrow[r]) << 16) : 0u;
                                        u[j] = ((v & 0x7FFFFFFFu) == 0u) ? 0u : v;
                                    }
                                }
                            } else {
                                for (int j = 0; j < 8; ++j) u[j] = 0u;
                            }
                            encode_v8bfp16ebs8(u, out);
                            out += 9;
                        }
                    }
                }
            }
        }
    };

    if (n_l1_cols >= 8) {
        NpuThreadPool::global().parallel_for(n_l1_cols, pack_col_range);
    } else {
        pack_col_range(0, n_l1_cols);
    }
}

// Descriptor for one tile in a multi-output CPU ATB BFP16ebs8 GEMM.
struct AtbCpuTileTask {
    const uint8_t* b_atb; // tile_dim x tile_dim packed ATB bfp16ebs8
    float* C;             // output base pointer for row 0 of this M-slice
    int C_stride;         // full logical N of output matrix
    int n0;               // starting output column for this tile
    int n_valid;          // valid columns in [1..tile_dim]
};

// Zen 5 AVX-512 (_mm512_dpbf16_ps) GEMM reading ATB bfp16ebs8 tiles directly!
// Computes C[0..M-1, n0..n0+n_valid-1] (= or +=) A_bf16[0..M-1, 0..tile_dim-1] @ B_atb.
// Ideal for M <= 64 (embed_short M=15 in ~10ms, FLUX2 64-row tail overlapped with XDNA2!).
inline void gemm_cpu_bfp16_atb_tasks(const uint16_t* A_bf16, int M, int tile_dim,
                                     const AtbCpuTileTask* tasks, int n_tasks, bool accum) {
    if (M <= 0 || n_tasks <= 0) return;
    const float* exp_tbl = bfp16ebs8_exp_table();
    const int n_l1_rows = tile_dim / 64;
    constexpr size_t L1_BYTES = 64u * 128u * 9u / 8u; // 9216 bytes
    constexpr size_t SP_BYTES = 8u * 16u * 9u;        // 1152 bytes

    // Build flat list of 16-column super-block work items (stack-allocated for <=512 items -> 0 heap allocs!)
    struct WorkItem { int ti; int l1c; int sp; int col_off; int col_cnt; };
    WorkItem stack_items[512];
    std::vector<WorkItem> heap_items;
    int cap_need = n_tasks * (tile_dim / 16);
    WorkItem* items = stack_items;
    if (cap_need > 512) {
        heap_items.resize(static_cast<size_t>(cap_need));
        items = heap_items.data();
    }
    int n_items = 0;
    for (int ti = 0; ti < n_tasks; ++ti) {
        int n_sp_valid = (tasks[ti].n_valid + 15) / 16;
        for (int gsp = 0; gsp < n_sp_valid; ++gsp) {
            int col_off = gsp * 16;
            int col_cnt = std::min(16, tasks[ti].n_valid - col_off);
            items[n_items++] = {ti, gsp / 8, gsp % 8, col_off, col_cnt};
        }
    }

#if defined(__AVX512F__) && defined(__AVX512BF16__)
    auto hsum4_avx512 = [](__m512 a, __m512 b, __m512 c, __m512 d) -> __m128 {
        __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(a), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1)));
        __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(b), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b), 1)));
        __m256 c2 = _mm256_add_ps(_mm512_castps512_ps256(c), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(c), 1)));
        __m256 d2 = _mm256_add_ps(_mm512_castps512_ps256(d), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(d), 1)));
        __m128 a1 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
        __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
        __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(c2), _mm256_extractf128_ps(c2, 1));
        __m128 d1 = _mm_add_ps(_mm256_castps256_ps128(d2), _mm256_extractf128_ps(d2, 1));
        __m128 t0 = _mm_unpacklo_ps(a1, b1);
        __m128 t1 = _mm_unpackhi_ps(a1, b1);
        __m128 t2 = _mm_unpacklo_ps(c1, d1);
        __m128 t3 = _mm_unpackhi_ps(c1, d1);
        __m128 r0 = _mm_movelh_ps(t0, t2);
        __m128 r1 = _mm_movehl_ps(t2, t0);
        __m128 r2 = _mm_movelh_ps(t1, t3);
        __m128 r3 = _mm_movehl_ps(t3, t1);
        return _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
    };
#endif

    NpuThreadPool::global().parallel_for(n_items, [&](int w0, int w1) {
        // 16 cols x 1024 K = 32 KB -> fits completely inside Zen 5 48 KB L1D cache!
        // Writes directly into C with hsum4_avx512 (zero acc_buf, zero heap allocs, 16x fewer reductions!)
        alignas(64) uint16_t W_bf16[16][1024];

        for (int wi = w0; wi < w1; ++wi) {
            const auto& it = items[wi];
            const auto& tk = tasks[it.ti];
            const int c_base = tk.n0 + it.col_off;

            for (int r0 = 0; r0 < n_l1_rows; r0 += 16) {
                const int r_blk = std::min(16, n_l1_rows - r0);
                const int k_len = r_blk * 64;
                const int k_start = r0 * 64;
                const bool do_accum = accum || (r0 > 0);

                // 1. Decode 16 cols x k_len BFP16ebs8 -> BF16 in L1 cache
                for (int rb = 0; rb < r_blk; ++rb) {
                    const uint8_t* sp_ptr = tk.b_atb
                        + (size_t(it.l1c) * n_l1_rows + (r0 + rb)) * L1_BYTES
                        + size_t(it.sp) * SP_BYTES;
                    for (int sbr = 0; sbr < 8; ++sbr) {
                        int ko = rb * 64 + sbr * 8;
                        const uint8_t* row_p = sp_ptr + size_t(sbr) * 16 * 9;
                        for (int col = 0; col < it.col_cnt; ++col) {
                            const uint8_t* p = row_p + size_t(col) * 9;
                            float mult = exp_tbl[p[0]];
#if defined(__AVX512F__) && defined(__AVX512VL__) && defined(__AVX512BF16__)
                            __m128i m8 = _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p + 1));
                            __m256i m32 = _mm256_cvtepi8_epi32(m8);
                            __m256 vf = _mm256_mul_ps(_mm256_cvtepi32_ps(m32), _mm256_set1_ps(mult));
                            __m128bh vbh = _mm256_cvtneps_pbh(vf);
                            _mm_storeu_si128(reinterpret_cast<__m128i*>(W_bf16[col] + ko), reinterpret_cast<__m128i>(vbh));
#else
                            for (int j = 0; j < 8; ++j) {
                                float f = float(int8_t(p[1 + j])) * mult;
                                uint32_t u = 0; std::memcpy(&u, &f, 4);
                                u += 0x7FFFu + ((u >> 16) & 1u);
                                W_bf16[col][ko + j] = uint16_t(u >> 16);
                            }
#endif
                        }
                    }
                }

                // 2. Multiply A_bf16[0..M-1][k_start..k_start+k_len-1] x W_bf16[0..col_cnt-1][0..k_len-1]
                // 4-row x 4-col (16 ZMM accumulator) Zen 5 AVX-512 BF16 microkernel with direct SIMD store!
#if defined(__AVX512F__) && defined(__AVX512BF16__)
                int c = 0;
                for (; c + 3 < it.col_cnt; c += 4) {
                    const uint16_t* wp0 = W_bf16[c + 0];
                    const uint16_t* wp1 = W_bf16[c + 1];
                    const uint16_t* wp2 = W_bf16[c + 2];
                    const uint16_t* wp3 = W_bf16[c + 3];
                    int m = 0;
                    for (; m + 3 < M; m += 4) {
                        const uint16_t* ap0 = A_bf16 + size_t(m + 0) * tile_dim + k_start;
                        const uint16_t* ap1 = A_bf16 + size_t(m + 1) * tile_dim + k_start;
                        const uint16_t* ap2 = A_bf16 + size_t(m + 2) * tile_dim + k_start;
                        const uint16_t* ap3 = A_bf16 + size_t(m + 3) * tile_dim + k_start;
                        __m512 d00 = _mm512_setzero_ps(), d01 = _mm512_setzero_ps(), d02 = _mm512_setzero_ps(), d03 = _mm512_setzero_ps();
                        __m512 d10 = _mm512_setzero_ps(), d11 = _mm512_setzero_ps(), d12 = _mm512_setzero_ps(), d13 = _mm512_setzero_ps();
                        __m512 d20 = _mm512_setzero_ps(), d21 = _mm512_setzero_ps(), d22 = _mm512_setzero_ps(), d23 = _mm512_setzero_ps();
                        __m512 d30 = _mm512_setzero_ps(), d31 = _mm512_setzero_ps(), d32 = _mm512_setzero_ps(), d33 = _mm512_setzero_ps();
                        for (int kk = 0; kk < k_len; kk += 32) {
                            __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_load_si512(wp0 + kk));
                            __m512bh w1 = reinterpret_cast<__m512bh>(_mm512_load_si512(wp1 + kk));
                            __m512bh w2 = reinterpret_cast<__m512bh>(_mm512_load_si512(wp2 + kk));
                            __m512bh w3 = reinterpret_cast<__m512bh>(_mm512_load_si512(wp3 + kk));
                            __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(ap0 + kk));
                            d00 = _mm512_dpbf16_ps(d00, a0, w0); d01 = _mm512_dpbf16_ps(d01, a0, w1);
                            d02 = _mm512_dpbf16_ps(d02, a0, w2); d03 = _mm512_dpbf16_ps(d03, a0, w3);
                            __m512bh a1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(ap1 + kk));
                            d10 = _mm512_dpbf16_ps(d10, a1, w0); d11 = _mm512_dpbf16_ps(d11, a1, w1);
                            d12 = _mm512_dpbf16_ps(d12, a1, w2); d13 = _mm512_dpbf16_ps(d13, a1, w3);
                            __m512bh a2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(ap2 + kk));
                            d20 = _mm512_dpbf16_ps(d20, a2, w0); d21 = _mm512_dpbf16_ps(d21, a2, w1);
                            d22 = _mm512_dpbf16_ps(d22, a2, w2); d23 = _mm512_dpbf16_ps(d23, a2, w3);
                            __m512bh a3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(ap3 + kk));
                            d30 = _mm512_dpbf16_ps(d30, a3, w0); d31 = _mm512_dpbf16_ps(d31, a3, w1);
                            d32 = _mm512_dpbf16_ps(d32, a3, w2); d33 = _mm512_dpbf16_ps(d33, a3, w3);
                        }
                        __m128 r0v = hsum4_avx512(d00, d01, d02, d03);
                        __m128 r1v = hsum4_avx512(d10, d11, d12, d13);
                        __m128 r2v = hsum4_avx512(d20, d21, d22, d23);
                        __m128 r3v = hsum4_avx512(d30, d31, d32, d33);
                        float* dst0 = tk.C + size_t(m + 0) * tk.C_stride + c_base + c;
                        float* dst1 = tk.C + size_t(m + 1) * tk.C_stride + c_base + c;
                        float* dst2 = tk.C + size_t(m + 2) * tk.C_stride + c_base + c;
                        float* dst3 = tk.C + size_t(m + 3) * tk.C_stride + c_base + c;
                        if (do_accum) {
                            _mm_storeu_ps(dst0, _mm_add_ps(_mm_loadu_ps(dst0), r0v));
                            _mm_storeu_ps(dst1, _mm_add_ps(_mm_loadu_ps(dst1), r1v));
                            _mm_storeu_ps(dst2, _mm_add_ps(_mm_loadu_ps(dst2), r2v));
                            _mm_storeu_ps(dst3, _mm_add_ps(_mm_loadu_ps(dst3), r3v));
                        } else {
                            _mm_storeu_ps(dst0, r0v);
                            _mm_storeu_ps(dst1, r1v);
                            _mm_storeu_ps(dst2, r2v);
                            _mm_storeu_ps(dst3, r3v);
                        }
                    }
                    for (; m < M; ++m) {
                        const uint16_t* ap = A_bf16 + size_t(m) * tile_dim + k_start;
                        __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps(), d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
                        for (int kk = 0; kk < k_len; kk += 32) {
                            __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(ap + kk));
                            d0 = _mm512_dpbf16_ps(d0, a0, reinterpret_cast<__m512bh>(_mm512_load_si512(wp0 + kk)));
                            d1 = _mm512_dpbf16_ps(d1, a0, reinterpret_cast<__m512bh>(_mm512_load_si512(wp1 + kk)));
                            d2 = _mm512_dpbf16_ps(d2, a0, reinterpret_cast<__m512bh>(_mm512_load_si512(wp2 + kk)));
                            d3 = _mm512_dpbf16_ps(d3, a0, reinterpret_cast<__m512bh>(_mm512_load_si512(wp3 + kk)));
                        }
                        __m128 rv = hsum4_avx512(d0, d1, d2, d3);
                        float* dst = tk.C + size_t(m) * tk.C_stride + c_base + c;
                        if (do_accum) _mm_storeu_ps(dst, _mm_add_ps(_mm_loadu_ps(dst), rv));
                        else _mm_storeu_ps(dst, rv);
                    }
                }
                for (; c < it.col_cnt; ++c) {
                    const uint16_t* wp0 = W_bf16[c];
                    for (int m = 0; m < M; ++m) {
                        const uint16_t* ap = A_bf16 + size_t(m) * tile_dim + k_start;
                        __m512 d0 = _mm512_setzero_ps();
                        for (int kk = 0; kk < k_len; kk += 32) {
                            __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(ap + kk));
                            d0 = _mm512_dpbf16_ps(d0, a0, reinterpret_cast<__m512bh>(_mm512_load_si512(wp0 + kk)));
                        }
                        float val = _mm512_reduce_add_ps(d0);
                        float& dst = tk.C[size_t(m) * tk.C_stride + c_base + c];
                        dst = do_accum ? (dst + val) : val;
                    }
                }
#else
                for (int c = 0; c < it.col_cnt; ++c) {
                    for (int m = 0; m < M; ++m) {
                        const uint16_t* ap = A_bf16 + size_t(m) * tile_dim + k_start;
                        float s = 0.0f;
                        for (int kk = 0; kk < k_len; ++kk) {
                            uint32_t ua = uint32_t(ap[kk]) << 16;
                            uint32_t uw = uint32_t(W_bf16[c][kk]) << 16;
                            float fa = 0.0f, fw = 0.0f;
                            std::memcpy(&fa, &ua, 4);
                            std::memcpy(&fw, &uw, 4);
                            s += fa * fw;
                        }
                        float& dst = tk.C[size_t(m) * tk.C_stride + c_base + c];
                        dst = do_accum ? (dst + s) : s;
                    }
                }
#endif
            }
        }
    });
}

// ============================================================================
// High-Throughput Zen 5 AVX-512 BF16 Attention Kernel (hd = 128)
//
// Uses _mm512_dpbf16_ps for BOTH Q@K^T (4-query x 2-key register blocking)
// AND P@V (pair-packed V with 128 output dims kept live in ZMM registers!),
// halving L2 memory footprint and delivering ~3-4x faster attention for
// qwen3-embedding-0.6b, qwen3-reranker-0.6b, and FLUX.2-klein-4B DiT!
// ============================================================================
// Pre-pack one KV head (strided or contiguous) into BF16 K [kv_pad, 128] and pair-packed BF16 V [n_pairs, 256].
// Shared across GQA Q-heads so KV conversion happens once per KV-head instead of once per Q-head!
inline void pack_kv_bf16_128(
    const float* K_src, int k_stride,
    const float* V_src, int v_stride,
    int kv_len,
    uint16_t* k_bf, uint16_t* vp_bf) {
    constexpr int HD = 128;
    const int n_pairs = (kv_len + 1) / 2;
    const int kv_pad = n_pairs * 2;
    for (int s = 0; s < kv_len; ++s) {
        fp32_to_bf16_vec(K_src + size_t(s) * k_stride, k_bf + size_t(s) * HD, HD);
    }
    if (kv_len < kv_pad) std::memset(k_bf + size_t(kv_len) * HD, 0, size_t(HD) * sizeof(uint16_t));

#if defined(__AVX512F__) && defined(__AVX512BF16__)
    alignas(64) uint16_t vr0[HD], vr1[HD];
    for (int kp = 0; kp < n_pairs; ++kp) {
        int r0 = kp * 2;
        int r1 = r0 + 1;
        fp32_to_bf16_vec(V_src + size_t(r0) * v_stride, vr0, HD);
        if (r1 < kv_len) fp32_to_bf16_vec(V_src + size_t(r1) * v_stride, vr1, HD);
        else std::memset(vr1, 0, sizeof(vr1));
        uint16_t* dst = vp_bf + size_t(kp) * (HD * 2);
        for (int d = 0; d < HD; d += 16) {
            __m512i a32 = _mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vr0 + d)));
            __m512i b32 = _mm512_slli_epi32(_mm512_cvtepu16_epi32(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(vr1 + d))), 16);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + d * 2), _mm512_or_si512(a32, b32));
        }
    }
#else
    (void)V_src; (void)v_stride; (void)vp_bf;
#endif
}

// High-throughput Zen 5 AVX-512 BF16 attention kernel using pre-packed KV buffers (4-query P@V microkernel!).
inline void attn_head_bf16_128_prepacked(
    const float* Q_src, int q_stride, int q_len,
    const uint16_t* k_bf, const uint16_t* vp_bf, int kv_len,
    float* O_dst, int o_stride,
    float scale, bool causal, int kv_base,
    std::vector<uint16_t>& q_bf,
    std::vector<float>& sc0, std::vector<float>& sc1,
    std::vector<float>& sc2, std::vector<float>& sc3,
    std::vector<uint16_t>& wbf0, std::vector<uint16_t>& wbf1,
    std::vector<uint16_t>& wbf2, std::vector<uint16_t>& wbf3) {

    constexpr int HD = 128;
    const int n_pairs = (kv_len + 1) / 2;
    const int kv_pad = n_pairs * 2;

    if (int(sc0.size()) < kv_pad) {
        sc0.resize(static_cast<size_t>(kv_pad));
        sc1.resize(static_cast<size_t>(kv_pad));
        sc2.resize(static_cast<size_t>(kv_pad));
        sc3.resize(static_cast<size_t>(kv_pad));
    }

#if defined(__AVX512F__) && defined(__AVX512BF16__)
    if (int(q_bf.size()) < q_len * HD) q_bf.resize(size_t(q_len) * HD);
    if (int(wbf0.size()) < kv_pad + 2) {
        wbf0.resize(static_cast<size_t>(kv_pad + 2), 0);
        wbf1.resize(static_cast<size_t>(kv_pad + 2), 0);
        wbf2.resize(static_cast<size_t>(kv_pad + 2), 0);
        wbf3.resize(static_cast<size_t>(kv_pad + 2), 0);
    }

    for (int t = 0; t < q_len; ++t) {
        fp32_to_bf16_vec(Q_src + size_t(t) * q_stride, q_bf.data() + size_t(t) * HD, HD);
    }

    auto scale_to_bf16 = [](const float* src, int len, float iv, uint16_t* dst, int pad_len) {
        __m512 viv = _mm512_set1_ps(iv);
        int i = 0;
        for (; i + 31 < len; i += 32) {
            __m512 v0 = _mm512_mul_ps(_mm512_loadu_ps(src + i), viv);
            __m512 v1 = _mm512_mul_ps(_mm512_loadu_ps(src + i + 16), viv);
            __m512bh bh = _mm512_cvtne2ps_pbh(v1, v0);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + i), reinterpret_cast<__m512i>(bh));
        }
        for (; i < len; ++i) {
            float f = src[i] * iv;
            uint32_t u = 0; std::memcpy(&u, &f, 4);
            u += 0x7FFFu + ((u >> 16) & 1u);
            dst[i] = uint16_t(u >> 16);
        }
        for (; i < pad_len; ++i) dst[i] = 0u;
    };

    // 4-query P@V microkernel: splits HD=128 into two 64-float halves (16 ZMM accumulators -> 0 spills, 2x less V bandwidth!)
    auto pv_4queries = [&](const float* w0, int len0, float iv0, float* dst0,
                           const float* w1, int len1, float iv1, float* dst1,
                           const float* w2, int len2, float iv2, float* dst2,
                           const float* w3, int len3, float iv3, float* dst3) {
        int max_len = std::max(std::max(len0, len1), std::max(len2, len3));
        int pairs = (max_len + 1) / 2;
        int pad_len = pairs * 2;
        scale_to_bf16(w0, len0, iv0, wbf0.data(), pad_len);
        scale_to_bf16(w1, len1, iv1, wbf1.data(), pad_len);
        scale_to_bf16(w2, len2, iv2, wbf2.data(), pad_len);
        scale_to_bf16(w3, len3, iv3, wbf3.data(), pad_len);
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(wbf0.data());
        const uint32_t* p1 = reinterpret_cast<const uint32_t*>(wbf1.data());
        const uint32_t* p2 = reinterpret_cast<const uint32_t*>(wbf2.data());
        const uint32_t* p3 = reinterpret_cast<const uint32_t*>(wbf3.data());

        // Half 0: d = 0..63 (4 ZMMs x 4 queries = 16 ZMM accumulators)
        __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps(), a2 = _mm512_setzero_ps(), a3 = _mm512_setzero_ps();
        __m512 b0 = _mm512_setzero_ps(), b1 = _mm512_setzero_ps(), b2 = _mm512_setzero_ps(), b3 = _mm512_setzero_ps();
        __m512 c0 = _mm512_setzero_ps(), c1 = _mm512_setzero_ps(), c2 = _mm512_setzero_ps(), c3 = _mm512_setzero_ps();
        __m512 d0 = _mm512_setzero_ps(), d1 = _mm512_setzero_ps(), d2 = _mm512_setzero_ps(), d3 = _mm512_setzero_ps();
        for (int kp = 0; kp < pairs; ++kp) {
            __m512bh vp0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p0[kp])));
            __m512bh vp1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p1[kp])));
            __m512bh vp2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p2[kp])));
            __m512bh vp3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p3[kp])));
            const uint16_t* vp = vp_bf + size_t(kp) * (HD * 2);
            __m512bh v0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp +  0));
            __m512bh v1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 32));
            __m512bh v2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 64));
            __m512bh v3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 96));
            a0 = _mm512_dpbf16_ps(a0, vp0, v0); b0 = _mm512_dpbf16_ps(b0, vp1, v0); c0 = _mm512_dpbf16_ps(c0, vp2, v0); d0 = _mm512_dpbf16_ps(d0, vp3, v0);
            a1 = _mm512_dpbf16_ps(a1, vp0, v1); b1 = _mm512_dpbf16_ps(b1, vp1, v1); c1 = _mm512_dpbf16_ps(c1, vp2, v1); d1 = _mm512_dpbf16_ps(d1, vp3, v1);
            a2 = _mm512_dpbf16_ps(a2, vp0, v2); b2 = _mm512_dpbf16_ps(b2, vp1, v2); c2 = _mm512_dpbf16_ps(c2, vp2, v2); d2 = _mm512_dpbf16_ps(d2, vp3, v2);
            a3 = _mm512_dpbf16_ps(a3, vp0, v3); b3 = _mm512_dpbf16_ps(b3, vp1, v3); c3 = _mm512_dpbf16_ps(c3, vp2, v3); d3 = _mm512_dpbf16_ps(d3, vp3, v3);
        }
        _mm512_storeu_ps(dst0 +  0, a0); _mm512_storeu_ps(dst0 + 16, a1); _mm512_storeu_ps(dst0 + 32, a2); _mm512_storeu_ps(dst0 + 48, a3);
        _mm512_storeu_ps(dst1 +  0, b0); _mm512_storeu_ps(dst1 + 16, b1); _mm512_storeu_ps(dst1 + 32, b2); _mm512_storeu_ps(dst1 + 48, b3);
        _mm512_storeu_ps(dst2 +  0, c0); _mm512_storeu_ps(dst2 + 16, c1); _mm512_storeu_ps(dst2 + 32, c2); _mm512_storeu_ps(dst2 + 48, c3);
        _mm512_storeu_ps(dst3 +  0, d0); _mm512_storeu_ps(dst3 + 16, d1); _mm512_storeu_ps(dst3 + 32, d2); _mm512_storeu_ps(dst3 + 48, d3);

        // Half 1: d = 64..127
        a0 = _mm512_setzero_ps(); a1 = _mm512_setzero_ps(); a2 = _mm512_setzero_ps(); a3 = _mm512_setzero_ps();
        b0 = _mm512_setzero_ps(); b1 = _mm512_setzero_ps(); b2 = _mm512_setzero_ps(); b3 = _mm512_setzero_ps();
        c0 = _mm512_setzero_ps(); c1 = _mm512_setzero_ps(); c2 = _mm512_setzero_ps(); c3 = _mm512_setzero_ps();
        d0 = _mm512_setzero_ps(); d1 = _mm512_setzero_ps(); d2 = _mm512_setzero_ps(); d3 = _mm512_setzero_ps();
        for (int kp = 0; kp < pairs; ++kp) {
            __m512bh vp0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p0[kp])));
            __m512bh vp1 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p1[kp])));
            __m512bh vp2 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p2[kp])));
            __m512bh vp3 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p3[kp])));
            const uint16_t* vp = vp_bf + size_t(kp) * (HD * 2) + 128;
            __m512bh v0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp +  0));
            __m512bh v1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 32));
            __m512bh v2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 64));
            __m512bh v3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 96));
            a0 = _mm512_dpbf16_ps(a0, vp0, v0); b0 = _mm512_dpbf16_ps(b0, vp1, v0); c0 = _mm512_dpbf16_ps(c0, vp2, v0); d0 = _mm512_dpbf16_ps(d0, vp3, v0);
            a1 = _mm512_dpbf16_ps(a1, vp0, v1); b1 = _mm512_dpbf16_ps(b1, vp1, v1); c1 = _mm512_dpbf16_ps(c1, vp2, v1); d1 = _mm512_dpbf16_ps(d1, vp3, v1);
            a2 = _mm512_dpbf16_ps(a2, vp0, v2); b2 = _mm512_dpbf16_ps(b2, vp1, v2); c2 = _mm512_dpbf16_ps(c2, vp2, v2); d2 = _mm512_dpbf16_ps(d2, vp3, v2);
            a3 = _mm512_dpbf16_ps(a3, vp0, v3); b3 = _mm512_dpbf16_ps(b3, vp1, v3); c3 = _mm512_dpbf16_ps(c3, vp2, v3); d3 = _mm512_dpbf16_ps(d3, vp3, v3);
        }
        _mm512_storeu_ps(dst0 + 64, a0); _mm512_storeu_ps(dst0 + 80, a1); _mm512_storeu_ps(dst0 + 96, a2); _mm512_storeu_ps(dst0 + 112, a3);
        _mm512_storeu_ps(dst1 + 64, b0); _mm512_storeu_ps(dst1 + 80, b1); _mm512_storeu_ps(dst1 + 96, b2); _mm512_storeu_ps(dst1 + 112, b3);
        _mm512_storeu_ps(dst2 + 64, c0); _mm512_storeu_ps(dst2 + 80, c1); _mm512_storeu_ps(dst2 + 96, c2); _mm512_storeu_ps(dst2 + 112, c3);
        _mm512_storeu_ps(dst3 + 64, d0); _mm512_storeu_ps(dst3 + 80, d1); _mm512_storeu_ps(dst3 + 96, d2); _mm512_storeu_ps(dst3 + 112, d3);
    };

    auto dot128_bf16 = [](const uint16_t* a, const uint16_t* b) -> float {
        __m512 d = _mm512_setzero_ps();
        d = _mm512_dpbf16_ps(d, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a +  0)), reinterpret_cast<__m512bh>(_mm512_loadu_si512(b +  0)));
        d = _mm512_dpbf16_ps(d, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + 32)), reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + 32)));
        d = _mm512_dpbf16_ps(d, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + 64)), reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + 64)));
        d = _mm512_dpbf16_ps(d, reinterpret_cast<__m512bh>(_mm512_loadu_si512(a + 96)), reinterpret_cast<__m512bh>(_mm512_loadu_si512(b + 96)));
        return _mm512_reduce_add_ps(d);
    };

    auto hsum4_avx512 = [](__m512 a, __m512 b, __m512 c, __m512 d) -> __m128 {
        __m256 a2 = _mm256_add_ps(_mm512_castps512_ps256(a), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1)));
        __m256 b2 = _mm256_add_ps(_mm512_castps512_ps256(b), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(b), 1)));
        __m256 c2 = _mm256_add_ps(_mm512_castps512_ps256(c), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(c), 1)));
        __m256 d2 = _mm256_add_ps(_mm512_castps512_ps256(d), _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(d), 1)));
        __m128 a1 = _mm_add_ps(_mm256_castps256_ps128(a2), _mm256_extractf128_ps(a2, 1));
        __m128 b1 = _mm_add_ps(_mm256_castps256_ps128(b2), _mm256_extractf128_ps(b2, 1));
        __m128 c1 = _mm_add_ps(_mm256_castps256_ps128(c2), _mm256_extractf128_ps(c2, 1));
        __m128 d1 = _mm_add_ps(_mm256_castps256_ps128(d2), _mm256_extractf128_ps(d2, 1));
        __m128 t0 = _mm_unpacklo_ps(a1, b1);
        __m128 t1 = _mm_unpackhi_ps(a1, b1);
        __m128 t2 = _mm_unpacklo_ps(c1, d1);
        __m128 t3 = _mm_unpackhi_ps(c1, d1);
        __m128 r0 = _mm_movelh_ps(t0, t2);
        __m128 r1 = _mm_movehl_ps(t2, t0);
        __m128 r2 = _mm_movelh_ps(t1, t3);
        __m128 r3 = _mm_movehl_ps(t3, t1);
        return _mm_add_ps(_mm_add_ps(r0, r1), _mm_add_ps(r2, r3));
    };

    const __m128 vscale4 = _mm_set1_ps(scale);
    int t = 0;
    for (; t + 3 < q_len; t += 4) {
        const uint16_t* qb0 = q_bf.data() + size_t(t + 0) * HD;
        const uint16_t* qb1 = q_bf.data() + size_t(t + 1) * HD;
        const uint16_t* qb2 = q_bf.data() + size_t(t + 2) * HD;
        const uint16_t* qb3 = q_bf.data() + size_t(t + 3) * HD;
        __m512bh q0_0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb0 +  0));
        __m512bh q0_1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb0 + 32));
        __m512bh q0_2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb0 + 64));
        __m512bh q0_3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb0 + 96));
        __m512bh q1_0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb1 +  0));
        __m512bh q1_1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb1 + 32));
        __m512bh q1_2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb1 + 64));
        __m512bh q1_3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb1 + 96));
        __m512bh q2_0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb2 +  0));
        __m512bh q2_1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb2 + 32));
        __m512bh q2_2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb2 + 64));
        __m512bh q2_3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb2 + 96));
        __m512bh q3_0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb3 +  0));
        __m512bh q3_1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb3 + 32));
        __m512bh q3_2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb3 + 64));
        __m512bh q3_3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(qb3 + 96));

        const int k_shared = causal ? (kv_base + t + 1) : kv_len;
        __m128 vmax4 = _mm_set1_ps(-1e30f);

        for (int s = 0; s < k_shared; ++s) {
            const uint16_t* kb = k_bf + size_t(s) * HD;
            __m512bh k0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(kb +  0));
            __m512bh k1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(kb + 32));
            __m512bh k2 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(kb + 64));
            __m512bh k3 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(kb + 96));
            __m512 d0 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q0_0, k0), q0_1, k1), q0_2, k2), q0_3, k3);
            __m512 d1 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q1_0, k0), q1_1, k1), q1_2, k2), q1_3, k3);
            __m512 d2 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q2_0, k0), q2_1, k1), q2_2, k2), q2_3, k3);
            __m512 d3 = _mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_dpbf16_ps(_mm512_setzero_ps(), q3_0, k0), q3_1, k1), q3_2, k2), q3_3, k3);
            __m128 vr = _mm_mul_ps(hsum4_avx512(d0, d1, d2, d3), vscale4);
            vmax4 = _mm_max_ps(vmax4, vr);
            alignas(16) float rf[4];
            _mm_store_ps(rf, vr);
            sc0[size_t(s)] = rf[0];
            sc1[size_t(s)] = rf[1];
            sc2[size_t(s)] = rf[2];
            sc3[size_t(s)] = rf[3];
        }
        alignas(16) float mf[4];
        _mm_store_ps(mf, vmax4);
        float m0 = mf[0], m1 = mf[1], m2 = mf[2], m3 = mf[3];
        int l0 = k_shared, l1 = k_shared, l2 = k_shared, l3 = k_shared;
        if (causal) {
            l1 = k_shared + 1; l2 = k_shared + 2; l3 = k_shared + 3;
            const uint16_t* ka = k_bf + size_t(k_shared) * HD;
            float r1 = dot128_bf16(qb1, ka) * scale; sc1[size_t(k_shared)] = r1; if (r1 > m1) m1 = r1;
            float r2 = dot128_bf16(qb2, ka) * scale; sc2[size_t(k_shared)] = r2; if (r2 > m2) m2 = r2;
            float r3 = dot128_bf16(qb3, ka) * scale; sc3[size_t(k_shared)] = r3; if (r3 > m3) m3 = r3;
            const uint16_t* kb = k_bf + size_t(k_shared + 1) * HD;
            r2 = dot128_bf16(qb2, kb) * scale; sc2[size_t(k_shared + 1)] = r2; if (r2 > m2) m2 = r2;
            r3 = dot128_bf16(qb3, kb) * scale; sc3[size_t(k_shared + 1)] = r3; if (r3 > m3) m3 = r3;
            const uint16_t* kc = k_bf + size_t(k_shared + 2) * HD;
            r3 = dot128_bf16(qb3, kc) * scale; sc3[size_t(k_shared + 2)] = r3; if (r3 > m3) m3 = r3;
        }
        float iv0 = 1.0f / exp_sub_max_sum_simd(sc0.data(), l0, m0);
        float iv1 = 1.0f / exp_sub_max_sum_simd(sc1.data(), l1, m1);
        float iv2 = 1.0f / exp_sub_max_sum_simd(sc2.data(), l2, m2);
        float iv3 = 1.0f / exp_sub_max_sum_simd(sc3.data(), l3, m3);
        pv_4queries(sc0.data(), l0, iv0, O_dst + size_t(t + 0) * o_stride,
                    sc1.data(), l1, iv1, O_dst + size_t(t + 1) * o_stride,
                    sc2.data(), l2, iv2, O_dst + size_t(t + 2) * o_stride,
                    sc3.data(), l3, iv3, O_dst + size_t(t + 3) * o_stride);
    }
    for (; t < q_len; ++t) {
        const uint16_t* qb = q_bf.data() + size_t(t) * HD;
        const int kl = causal ? (kv_base + t + 1) : kv_len;
        float mx = -1e30f;
        for (int s = 0; s < kl; ++s) {
            float r = dot128_bf16(qb, k_bf + size_t(s) * HD) * scale;
            sc0[size_t(s)] = r; if (r > mx) mx = r;
        }
        float iv = 1.0f / exp_sub_max_sum_simd(sc0.data(), kl, mx);
        int pairs = (kl + 1) / 2;
        scale_to_bf16(sc0.data(), kl, iv, wbf0.data(), pairs * 2);
        const uint32_t* p0 = reinterpret_cast<const uint32_t*>(wbf0.data());
        __m512 o0 = _mm512_setzero_ps(), o1 = _mm512_setzero_ps(), o2 = _mm512_setzero_ps(), o3 = _mm512_setzero_ps();
        __m512 o4 = _mm512_setzero_ps(), o5 = _mm512_setzero_ps(), o6 = _mm512_setzero_ps(), o7 = _mm512_setzero_ps();
        for (int kp = 0; kp < pairs; ++kp) {
            __m512bh vp0 = reinterpret_cast<__m512bh>(_mm512_set1_epi32(int(p0[kp])));
            const uint16_t* vp = vp_bf + size_t(kp) * (HD * 2);
            o0 = _mm512_dpbf16_ps(o0, vp0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp +   0)));
            o1 = _mm512_dpbf16_ps(o1, vp0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp +  32)));
            o2 = _mm512_dpbf16_ps(o2, vp0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp +  64)));
            o3 = _mm512_dpbf16_ps(o3, vp0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp +  96)));
            o4 = _mm512_dpbf16_ps(o4, vp0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 128)));
            o5 = _mm512_dpbf16_ps(o5, vp0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 160)));
            o6 = _mm512_dpbf16_ps(o6, vp0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 192)));
            o7 = _mm512_dpbf16_ps(o7, vp0, reinterpret_cast<__m512bh>(_mm512_loadu_si512(vp + 224)));
        }
        float* dst = O_dst + size_t(t) * o_stride;
        _mm512_storeu_ps(dst +   0, o0); _mm512_storeu_ps(dst +  16, o1);
        _mm512_storeu_ps(dst +  32, o2); _mm512_storeu_ps(dst +  48, o3);
        _mm512_storeu_ps(dst +  64, o4); _mm512_storeu_ps(dst +  80, o5);
        _mm512_storeu_ps(dst +  96, o6); _mm512_storeu_ps(dst + 112, o7);
    }
#else
    (void)HD;
    (void)Q_src; (void)q_stride; (void)q_len; (void)k_bf; (void)vp_bf; (void)kv_len;
    (void)O_dst; (void)o_stride; (void)scale; (void)causal; (void)kv_base;
    (void)q_bf; (void)sc1; (void)sc2; (void)sc3; (void)wbf0; (void)wbf1; (void)wbf2; (void)wbf3;
#endif
}

// Convenience wrapper that packs contiguous Kh/Vh then runs attn_head_bf16_128_prepacked
inline void attn_head_bf16_128(
    const float* Q_src, int q_stride, int q_len,
    const float* Kh, const float* Vh, int kv_len,
    float* O_dst, int o_stride,
    float scale, bool causal, int kv_base,
    std::vector<uint16_t>& q_bf,
    std::vector<uint16_t>& k_bf,
    std::vector<uint16_t>& vp_bf,
    std::vector<float>& sc0, std::vector<float>& sc1,
    std::vector<float>& sc2, std::vector<float>& sc3) {

    constexpr int HD = 128;
    const int n_pairs = (kv_len + 1) / 2;
    const int kv_pad = n_pairs * 2;
#if defined(__AVX512F__) && defined(__AVX512BF16__)
    if (int(k_bf.size()) < kv_pad * HD) k_bf.resize(size_t(kv_pad) * HD);
    if (int(vp_bf.size()) < n_pairs * HD * 2) vp_bf.resize(size_t(n_pairs) * HD * 2);
    pack_kv_bf16_128(Kh, HD, Vh, HD, kv_len, k_bf.data(), vp_bf.data());
    std::vector<uint16_t> wbf0, wbf1, wbf2, wbf3;
    attn_head_bf16_128_prepacked(Q_src, q_stride, q_len, k_bf.data(), vp_bf.data(), kv_len,
                                 O_dst, o_stride, scale, causal, kv_base,
                                 q_bf, sc0, sc1, sc2, sc3, wbf0, wbf1, wbf2, wbf3);
#else
    (void)q_bf; (void)k_bf; (void)vp_bf; (void)sc1; (void)sc2; (void)sc3;
    if (int(sc0.size()) < kv_pad) sc0.resize(static_cast<size_t>(kv_pad));
    float o0[HD];
    for (int t = 0; t < q_len; ++t) {
        const float* qt = Q_src + size_t(t) * q_stride;
        const int kl = causal ? (kv_base + t + 1) : kv_len;
        float mx = -1e30f;
        for (int s = 0; s < kl; ++s) {
            float r = dot_f32_simd(qt, Kh + size_t(s) * HD, HD) * scale;
            sc0[size_t(s)] = r; if (r > mx) mx = r;
        }
        float iv = 1.0f / exp_sub_max_sum_simd(sc0.data(), kl, mx);
        std::memset(o0, 0, sizeof(o0));
        for (int s = 0; s < kl; ++s) axpy_f32_simd(o0, Vh + size_t(s) * HD, sc0[size_t(s)] * iv, HD);
        std::memcpy(O_dst + size_t(t) * o_stride, o0, size_t(HD) * sizeof(float));
    }
#endif
}

} // namespace halo::npu
