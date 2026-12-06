#pragma once
#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/dot_product.hpp>
#include <oneapi/mkl.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <vector>

namespace halo {

namespace sycl_exp = sycl::ext::oneapi::experimental;

// ============================================================================
// Aligned POD Vector Types (match CUDA/HIP float2/float4/int2/int4/uint2/uint4
// with .x/.y/.z/.w members and 8B/16B alignment for wide Xe3 LSC loads/stores)
// ============================================================================
struct alignas(8)  float2 { float x, y; };
struct alignas(16) float4 { float x, y, z, w; };
struct alignas(8)  int2   { int32_t x, y; };
struct alignas(16) int4   { int32_t x, y, z, w; };
struct alignas(8)  uint2  { uint32_t x, y; };
struct alignas(16) uint4  { uint32_t x, y, z, w; };

inline float4 make_float4(float x, float y, float z, float w) { return float4{x, y, z, w}; }
inline float2 make_float2(float x, float y) { return float2{x, y}; }

// Half-precision types matching __half / __half2 memory layout (2B / 4B)
using __half = sycl::half;
struct alignas(4) __half2 {
    sycl::half x;
    sycl::half y;
};
static_assert(sizeof(__half) == 2, "__half must be 2 bytes");
static_assert(sizeof(__half2) == 4, "__half2 must be 4 bytes");

inline float  __half2float(__half h) { return static_cast<float>(h); }
inline __half __float2half(float f)  { return static_cast<__half>(f); }
inline __half __float2half_rn(float f) { return static_cast<__half>(f); }
inline float2 __half22float2(__half2 h) { return float2{static_cast<float>(h.x), static_cast<float>(h.y)}; }
inline __half2 __floats2half2_rn(float a, float b) { return __half2{static_cast<__half>(a), static_cast<__half>(b)}; }
inline __half __low2half(__half2 h) { return h.x; }
inline __half __high2half(__half2 h) { return h.y; }

inline int32_t  __float2int_rn(float x)     { return static_cast<int32_t>(sycl::rint(x)); }
inline float    __uint_as_float(uint32_t u) { return sycl::bit_cast<float>(u); }
inline uint32_t __float_as_uint(float f)    { return sycl::bit_cast<uint32_t>(f); }
inline int      __popc(uint32_t x)          { return static_cast<int>(sycl::popcount(x)); }
inline float    __fmul_rn(float a, float b) { return a * b; }

// DP4A / packed 4x8-bit dot-accumulate mapped to native Xe3 DP4A instruction
inline int32_t sycl_sudot4(bool sA, uint32_t a, bool sB, uint32_t b, int32_t acc) {
    if (sA && sB)       return sycl::ext::oneapi::dot_acc(static_cast<int32_t>(a), static_cast<int32_t>(b), acc);
    else if (!sA && sB) return sycl::ext::oneapi::dot_acc(a, static_cast<int32_t>(b), acc);
    else if (sA && !sB) return sycl::ext::oneapi::dot_acc(static_cast<int32_t>(a), b, acc);
    else                return sycl::ext::oneapi::dot_acc(a, b, acc);
}
#define HALO_SUDOT4(sA, a, sB, b, c) ::halo::sycl_sudot4((sA), static_cast<uint32_t>(a), (sB), static_cast<uint32_t>(b), (c))

// Device math aliases using SYCL builtins so device code never pulls host libm
inline float sycl_fmaxf(float a, float b) { return sycl::fmax(a, b); }
inline float sycl_fminf(float a, float b) { return sycl::fmin(a, b); }
inline float sycl_fabsf(float a)          { return sycl::fabs(a); }
inline float sycl_expf(float a)           { return sycl::exp(a); }
inline float sycl_logf(float a)           { return sycl::log(a); }
inline float sycl_sqrtf(float a)          { return sycl::sqrt(a); }
inline float sycl_rsqrtf(float a)         { return sycl::rsqrt(a); }
inline float sycl_sinf(float a)           { return sycl::sin(a); }
inline float sycl_cosf(float a)           { return sycl::cos(a); }
inline float sycl_powf(float a, float b)  { return sycl::pow(a, b); }
inline float sycl_tanhf(float a)          { return sycl::tanh(a); }

// Subgroup-32 primitives (both explicit-sg and free-function via this_work_item)
inline float sg_shfl(sycl::sub_group sg, float v, int src_lane) {
    return sycl::select_from_group(sg, v, static_cast<uint32_t>(src_lane));
}
inline int sg_shfl(sycl::sub_group sg, int v, int src_lane) {
    return sycl::select_from_group(sg, v, static_cast<uint32_t>(src_lane));
}
inline float sg_shfl_down(sycl::sub_group sg, float v, int delta) {
    return sycl::shift_group_left(sg, v, static_cast<uint32_t>(delta));
}
inline int sg_shfl_down(sycl::sub_group sg, int v, int delta) {
    return sycl::shift_group_left(sg, v, static_cast<uint32_t>(delta));
}
inline float sg_shfl_xor(sycl::sub_group sg, float v, int mask) {
    return sycl::permute_group_by_xor(sg, v, static_cast<uint32_t>(mask));
}
inline int sg_shfl_xor(sycl::sub_group sg, int v, int mask) {
    return sycl::permute_group_by_xor(sg, v, static_cast<uint32_t>(mask));
}
inline uint32_t sg_ballot32(sycl::sub_group sg, bool pred) {
    uint32_t bits = 0;
    sycl::ext::oneapi::group_ballot(sg, pred).extract_bits(bits);
    return bits;
}

template <typename T>
inline T __shfl(T v, int src_lane, int /*width*/ = 32) {
    return sycl::select_from_group(sycl::ext::oneapi::this_work_item::get_sub_group(),
                                   v, static_cast<uint32_t>(src_lane));
}
template <typename T>
inline T __shfl_down(T v, int delta, int /*width*/ = 32) {
    return sycl::shift_group_left(sycl::ext::oneapi::this_work_item::get_sub_group(),
                                  v, static_cast<uint32_t>(delta));
}
template <typename T>
inline T __shfl_xor(T v, int mask, int /*width*/ = 32) {
    return sycl::permute_group_by_xor(sycl::ext::oneapi::this_work_item::get_sub_group(),
                                      v, static_cast<uint32_t>(mask));
}
inline uint32_t __ballot(int pred) {
    return sg_ballot32(sycl::ext::oneapi::this_work_item::get_sub_group(), pred != 0);
}
inline void __syncthreads() {
    sycl::group_barrier(sycl::ext::oneapi::this_work_item::get_work_group<3>());
}

inline int wmma_xor_lane_i(int v, int offset) { return __shfl_xor(v, offset, 32); }
inline float wmma_xor_lane_f(float v, int offset) { return __shfl_xor(v, offset, 32); }

// Local / generic atomicAdd helper
template <typename T>
inline T atomicAdd(T* ptr, T val) {
    sycl::atomic_ref<T, sycl::memory_order::relaxed, sycl::memory_scope::work_group,
                     sycl::access::address_space::generic_space> ar(*ptr);
    return ar.fetch_add(val);
}

// Device-safe min/max helpers matching CUDA/HIP unqualified min/max
inline int      min(int a, int b)           { return a < b ? a : b; }
inline int      max(int a, int b)           { return a > b ? a : b; }
inline uint32_t min(uint32_t a, uint32_t b) { return a < b ? a : b; }
inline uint32_t max(uint32_t a, uint32_t b) { return a > b ? a : b; }
inline float    fmaxf(float a, float b)     { return sycl::fmax(a, b); }
inline float    fminf(float a, float b)     { return sycl::fmin(a, b); }
inline float    fabsf(float a)              { return sycl::fabs(a); }
inline float    expf(float a)               { return sycl::exp(a); }
inline float    logf(float a)               { return sycl::log(a); }
inline float    log1pf(float a)             { return sycl::log1p(a); }
inline float    sqrtf(float a)              { return sycl::sqrt(a); }
inline float    rsqrtf(float a)             { return sycl::rsqrt(a); }
inline float    sinf(float a)               { return sycl::sin(a); }
inline float    cosf(float a)               { return sycl::cos(a); }
inline float    powf(float a, float b)      { return sycl::pow(a, b); }
inline float    tanhf(float a)              { return sycl::tanh(a); }

// Helper struct providing blockIdx/threadIdx/blockDim/gridDim inside SYCL kernels
struct SyclIdx3 {
    int x, y, z;
};
#define HALO_SYCL_ITEM_PROLOGUE(it) \
    const ::halo::SyclIdx3 blockIdx{int((it).get_group(2)), int((it).get_group(1)), int((it).get_group(0))}; \
    const ::halo::SyclIdx3 threadIdx{int((it).get_local_id(2)), int((it).get_local_id(1)), int((it).get_local_id(0))}; \
    const ::halo::SyclIdx3 blockDim{int((it).get_local_range(2)), int((it).get_local_range(1)), int((it).get_local_range(0))}; \
    const ::halo::SyclIdx3 gridDim{int((it).get_group_range(2)), int((it).get_group_range(1)), int((it).get_group_range(0))}; \
    (void)blockIdx; (void)threadIdx; (void)blockDim; (void)gridDim;

// Shared StateSlot & MoETask structs (exact layout match with HIP backend)
struct StateSlot {
    float* cur;
    float* snap[6];
};

struct MoETask {
    int32_t exp_id;
    int32_t start;
    int32_t count;
    int32_t _pad;
};

// ============================================================================
// 3D Grid/Block Descriptor & Launch Helper (matches CUDA/HIP dim3 semantics)
// SYCL nd_range<3>(z, y, x): dim 2 is fastest-varying (contiguous lane X)!
// ============================================================================
struct dim3 {
    uint32_t x = 1, y = 1, z = 1;
    constexpr dim3(uint32_t x_ = 1, uint32_t y_ = 1, uint32_t z_ = 1) : x(x_), y(y_), z(z_) {}
};

struct SyclGraphExec {
    std::unique_ptr<sycl_exp::command_graph<sycl_exp::graph_state::executable>> exec;
    bool valid() const { return exec != nullptr; }
    void reset() { exec.reset(); }
};

struct SyclQueueHolder {
    sycl::queue q;
    bool is_intel_gpu = true;
    bool graph_supported = false;
    std::string device_name;

    SyclQueueHolder()
        : q(sycl::gpu_selector_v, sycl::property::queue::in_order{}) {
        auto dev = q.get_device();
        device_name = dev.get_info<sycl::info::device::name>();
        graph_supported = dev.has(sycl::aspect::ext_oneapi_graph) ||
                          dev.has(sycl::aspect::ext_oneapi_limited_graph);
        fprintf(stderr, "[helios-sycl] GPU: %s (CU=%u, LocalMem=%zu KB, GlobalMem=%.2f GiB, Graph=%s)\n",
                device_name.c_str(),
                dev.get_info<sycl::info::device::max_compute_units>(),
                dev.get_info<sycl::info::device::local_mem_size>() / 1024,
                dev.get_info<sycl::info::device::global_mem_size>() / (1024.0 * 1024.0 * 1024.0),
                graph_supported ? "on" : "off");
    }
};

// Launch a functor `fn(sycl::nd_item<3>)` with required subgroup size 32
template <typename KernelFn>
inline void sycl_launch_sg32(sycl::queue& q, dim3 grid, dim3 block, KernelFn fn) {
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
    sycl::range<3> local(block.z, block.y, block.x);
    sycl::range<3> global(size_t(grid.z) * block.z, size_t(grid.y) * block.y, size_t(grid.x) * block.x);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(global, local),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(32)]] {
                fn(it);
            });
    });
}

// Launch with subgroup size 16 (for Xe3 XMX joint_matrix DPAS kernels)
template <typename KernelFn>
inline void sycl_launch_sg16(sycl::queue& q, dim3 grid, dim3 block, KernelFn fn) {
    if (grid.x == 0 || grid.y == 0 || grid.z == 0) return;
    sycl::range<3> local(block.z, block.y, block.x);
    sycl::range<3> global(size_t(grid.z) * block.z, size_t(grid.y) * block.y, size_t(grid.x) * block.x);
    q.submit([&](sycl::handler& h) {
        h.parallel_for(sycl::nd_range<3>(global, local),
            [=](sycl::nd_item<3> it) [[sycl::reqd_sub_group_size(16)]] {
                fn(it);
            });
    });
}

// ============================================================================
// oneMKL FP16 GEMM & Batched GEMM Helpers (drop-in for rocblas_gemm_ex)
// ============================================================================
inline void sycl_gemm_f16(
    sycl::queue& q,
    bool transA, bool transB,
    int M, int N, int K,
    float alpha,
    const __half* A, int lda,
    const __half* B, int ldb,
    float beta,
    __half* C, int ldc)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    oneapi::mkl::transpose tA = transA ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    oneapi::mkl::transpose tB = transB ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    oneapi::mkl::blas::column_major::gemm(
        q, tA, tB,
        static_cast<int64_t>(M), static_cast<int64_t>(N), static_cast<int64_t>(K),
        static_cast<sycl::half>(alpha),
        A, static_cast<int64_t>(lda),
        B, static_cast<int64_t>(ldb),
        static_cast<sycl::half>(beta),
        C, static_cast<int64_t>(ldc));
}

inline void sycl_gemm_f16_to_f32(
    sycl::queue& q,
    bool transA, bool transB,
    int M, int N, int K,
    float alpha,
    const __half* A, int lda,
    const __half* B, int ldb,
    float beta,
    float* C, int ldc)
{
    if (M <= 0 || N <= 0 || K <= 0) return;
    oneapi::mkl::transpose tA = transA ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    oneapi::mkl::transpose tB = transB ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    oneapi::mkl::blas::column_major::gemm(
        q, tA, tB,
        static_cast<int64_t>(M), static_cast<int64_t>(N), static_cast<int64_t>(K),
        alpha,
        A, static_cast<int64_t>(lda),
        B, static_cast<int64_t>(ldb),
        beta,
        C, static_cast<int64_t>(ldc));
}

inline void sycl_gemm_batched_f16(
    sycl::queue& q,
    bool transA, bool transB,
    int M, int N, int K,
    float alpha,
    const __half* const* A_ptrs, int lda,
    const __half* const* B_ptrs, int ldb,
    float beta,
    __half* const* C_ptrs, int ldc,
    int batch_count)
{
    if (batch_count <= 0 || M <= 0 || N <= 0 || K <= 0) return;
    oneapi::mkl::transpose tA = transA ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    oneapi::mkl::transpose tB = transB ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    int64_t m_a = M, n_a = N, k_a = K, lda_a = lda, ldb_a = ldb, ldc_a = ldc, gs_a = batch_count;
    sycl::half a_h = static_cast<sycl::half>(alpha);
    sycl::half b_h = static_cast<sycl::half>(beta);
    oneapi::mkl::blas::column_major::gemm_batch(
        q, &tA, &tB, &m_a, &n_a, &k_a,
        &a_h,
        const_cast<const sycl::half**>(A_ptrs), &lda_a,
        const_cast<const sycl::half**>(B_ptrs), &ldb_a,
        &b_h,
        const_cast<sycl::half**>(C_ptrs), &ldc_a,
        1, &gs_a);
}

inline void sycl_gemm_strided_batched_f16(
    sycl::queue& q,
    bool transA, bool transB,
    int M, int N, int K,
    float alpha,
    const __half* A, int lda, int64_t strideA,
    const __half* B, int ldb, int64_t strideB,
    float beta,
    __half* C, int ldc, int64_t strideC,
    int batch_count)
{
    if (batch_count <= 0 || M <= 0 || N <= 0 || K <= 0) return;
    oneapi::mkl::transpose tA = transA ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    oneapi::mkl::transpose tB = transB ? oneapi::mkl::transpose::trans : oneapi::mkl::transpose::nontrans;
    oneapi::mkl::blas::column_major::gemm_batch(
        q, tA, tB,
        static_cast<int64_t>(M), static_cast<int64_t>(N), static_cast<int64_t>(K),
        static_cast<sycl::half>(alpha),
        A, static_cast<int64_t>(lda), strideA,
        B, static_cast<int64_t>(ldb), strideB,
        static_cast<sycl::half>(beta),
        C, static_cast<int64_t>(ldc), strideC,
        static_cast<int64_t>(batch_count));
}

} // namespace halo
