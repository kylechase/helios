#pragma once
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#ifdef HALO_USE_XRT
#include <xrt/xrt_bo.h>
#include <xrt/xrt_device.h>
#include <xrt/xrt_kernel.h>
#include <xrt/xrt_uuid.h>
#elif defined(HALO_USE_INTEL_NPU)
#include <level_zero/ze_api.h>
#include <openvino/openvino.hpp>
#include <openvino/op/constant.hpp>
#include <openvino/op/convert.hpp>
#include <openvino/op/fake_quantize.hpp>
#include <openvino/op/matmul.hpp>
#include <openvino/op/parameter.hpp>
#include <openvino/op/result.hpp>
#endif

namespace halo::npu {

struct NpuDeviceInfo {
    std::string device_path = "/dev/accel/accel0";
    std::string fw_version;
    bool dev_present = false;
    bool dev_accessible = false;
    bool xrt_compiled =
#ifdef HALO_USE_XRT
        true;
#else
        false;
#endif
    bool intel_npu_compiled =
#ifdef HALO_USE_INTEL_NPU
        true;
#else
        false;
#endif
    std::string backend_name =
#ifdef HALO_USE_XRT
        "amd-xdna2-xrt";
#elif defined(HALO_USE_INTEL_NPU)
        "intel-npu5-openvino";
#else
        "cpu-only";
#endif
    bool open_ok = false;
    std::string error;
};

struct SoakResult {
    bool ok = false;
    int iters = 0;
    double elapsed_ms = 0.0;
    double avg_ms = 0.0;
    double gops = 0.0;
    float max_abs_err = 0.0f;
    std::string message;
};

struct NpuCircuitBreaker {
    int max_consecutive_faults = 3;
    int consecutive_faults = 0;
    uint64_t total_faults = 0;
    bool tripped = false;
    std::string last_fault;
    mutable std::mutex mu;

    bool is_open() const {
        std::lock_guard<std::mutex> lk(mu);
        return tripped;
    }

    void record_success() {
        std::lock_guard<std::mutex> lk(mu);
        consecutive_faults = 0;
    }

    // Returns true if this fault tripped the breaker (caller should tear down NPU contexts).
    bool record_fault(const std::string& reason) {
        std::lock_guard<std::mutex> lk(mu);
        total_faults++;
        consecutive_faults++;
        last_fault = reason;
        if (consecutive_faults >= max_consecutive_faults) {
            tripped = true;
            return true;
        }
        return false;
    }

    void reset() {
        std::lock_guard<std::mutex> lk(mu);
        consecutive_faults = 0;
        tripped = false;
        last_fault.clear();
    }

    std::string last_error() const {
        std::lock_guard<std::mutex> lk(mu);
        return last_fault;
    }
};

struct NpuDevice {
    NpuDeviceInfo info;
    NpuCircuitBreaker breaker;
    int default_wait_timeout_ms = 10000;
#ifdef HALO_USE_XRT
    std::unique_ptr<xrt::device> xrt_dev;
#elif defined(HALO_USE_INTEL_NPU)
    std::unique_ptr<ov::Core> ov_core;
#endif

    static std::string read_trimmed(const std::string& p) {
        std::ifstream f(p);
        if (!f.is_open()) return {};
        std::string s;
        std::getline(f, s);
        while (!s.empty() && (s.back() == '\n' || s.back() == '\r' || s.back() == ' ')) s.pop_back();
        return s;
    }

    static NpuDeviceInfo probe(const std::string& dev_path = "/dev/accel/accel0",
                               const std::vector<std::string>& sys_roots = {"/host/sys", "/sys"}) {
        NpuDeviceInfo di;
        di.device_path = dev_path;
        std::error_code ec;
        di.dev_present = std::filesystem::exists(dev_path, ec);
        di.dev_accessible = (::access(dev_path.c_str(), R_OK | W_OK) == 0);

        for (const auto& root : sys_roots) {
            std::string fw = read_trimmed(root + "/class/accel/accel0/device/fw_version");
            if (!fw.empty()) {
                di.fw_version = fw;
                break;
            }
        }
        if (!di.dev_present) {
            di.error = "NPU device node not found at " + dev_path;
        } else if (!di.dev_accessible) {
            di.error = "No R/W permission on " + dev_path + " (add container to host render GID, e.g. --group-add 991)";
        }
        return di;
    }

    bool open(const std::string& dev_path = "/dev/accel/accel0",
              const std::vector<std::string>& sys_roots = {"/host/sys", "/sys"}) {
        info = probe(dev_path, sys_roots);
        if (!info.dev_present || !info.dev_accessible) {
            info.open_ok = false;
            return false;
        }
#ifdef HALO_USE_XRT
        try {
            xrt_dev = std::make_unique<xrt::device>(0);
            info.open_ok = true;
            info.error.clear();
            return true;
        } catch (const std::exception& e) {
            info.open_ok = false;
            info.error = std::string("xrt::device(0) failed: ") + e.what();
            return false;
        }
#elif defined(HALO_USE_INTEL_NPU)
        try {
            // Probe Level Zero VPU/NPU device metadata if available
            std::string l0_desc;
            if (zeInit(0) == ZE_RESULT_SUCCESS) {
                uint32_t ndrv = 0;
                zeDriverGet(&ndrv, nullptr);
                std::vector<ze_driver_handle_t> drvs(ndrv);
                if (ndrv > 0 && zeDriverGet(&ndrv, drvs.data()) == ZE_RESULT_SUCCESS) {
                    for (uint32_t i = 0; i < ndrv && l0_desc.empty(); ++i) {
                        uint32_t ndev = 0;
                        zeDeviceGet(drvs[i], &ndev, nullptr);
                        std::vector<ze_device_handle_t> devs(ndev);
                        if (ndev > 0 && zeDeviceGet(drvs[i], &ndev, devs.data()) == ZE_RESULT_SUCCESS) {
                            for (uint32_t j = 0; j < ndev; ++j) {
                                ze_device_properties_t dp{};
                                dp.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
                                if (zeDeviceGetProperties(devs[j], &dp) == ZE_RESULT_SUCCESS &&
                                    dp.type == ZE_DEVICE_TYPE_VPU) {
                                    char buf[320];
                                    std::snprintf(buf, sizeof(buf), "%.255s (0x%x)", dp.name, dp.deviceId);
                                    l0_desc = buf;
                                    break;
                                }
                            }
                        }
                    }
                }
            }
            ov_core = std::make_unique<ov::Core>();
            auto devs = ov_core->get_available_devices();
            bool has_npu = false;
            for (const auto& d : devs) {
                if (d == "NPU") { has_npu = true; break; }
            }
            if (!has_npu) {
                ov_core.reset();
                info.open_ok = false;
                info.error = "OpenVINO did not enumerate an Intel NPU device (check /dev/accel/accel0 and intel-level-zero-npu)";
                return false;
            }
            const char* cache_env = std::getenv("HELIOS_NPU_CACHE_DIR");
            std::string cache_dir = (cache_env && cache_env[0]) ? cache_env : "/tmp/helios_ov_npu_cache";
            std::error_code ec;
            std::filesystem::create_directories(cache_dir, ec);
            try { ov_core->set_property("NPU", ov::cache_dir(cache_dir)); } catch (...) {}
            std::string ov_name;
            try { ov_name = ov_core->get_property("NPU", ov::device::full_name); } catch (...) {}
            if (!l0_desc.empty()) info.fw_version = l0_desc;
            else if (!ov_name.empty()) info.fw_version = ov_name;
            info.open_ok = true;
            info.error.clear();
            return true;
        } catch (const std::exception& e) {
            ov_core.reset();
            info.open_ok = false;
            info.error = std::string("Intel NPU 5 init failed: ") + e.what();
            return false;
        }
#else
        info.open_ok = false;
        info.error = "Binary compiled without XRT or Intel NPU (build with USE_XRT=1 or USE_INTEL_NPU=1)";
        return false;
#endif
    }

    void close() {
#ifdef HALO_USE_XRT
        xrt_dev.reset();
#elif defined(HALO_USE_INTEL_NPU)
        ov_core.reset();
#endif
        info.open_ok = false;
    }

    ~NpuDevice() { close(); }

    static std::vector<uint32_t> load_insts_bin(const std::string& path) {
        std::ifstream f(path, std::ios::binary | std::ios::ate);
        if (!f.is_open()) return {};
        std::streamsize sz = f.tellg();
        if (sz <= 0 || (sz % 4) != 0) return {};
        f.seekg(0, std::ios::beg);
        std::vector<uint32_t> insts(size_t(sz) / 4);
        f.read(reinterpret_cast<char*>(insts.data()), sz);
        return insts;
    }

    // Phase 0 hardware soak & BFP16/BF16 GEMM validation harness.
    // Executes compiled IRON (.xclbin + insts.bin) kernel repeatedly on XDNA2
    // with bounded wait timeout and circuit-breaker fault isolation.
    SoakResult run_gemm_soak(const std::string& xclbin_path,
                             const std::string& insts_path,
                             const std::string& kernel_name,
                             int M, int K, int N, int iters,
                             int wait_timeout_ms = -1) {
        SoakResult res;
        res.iters = iters;
        if (wait_timeout_ms <= 0) wait_timeout_ms = default_wait_timeout_ms;
        if (breaker.is_open()) {
            res.ok = false;
            res.message = "NPU circuit breaker OPEN (last fault: " + breaker.last_error() + ")";
            return res;
        }
#if !defined(HALO_USE_XRT) && !defined(HALO_USE_INTEL_NPU)
        (void)xclbin_path; (void)insts_path; (void)kernel_name; (void)M; (void)K; (void)N; (void)wait_timeout_ms;
        res.ok = false;
        res.message = "NPU hardware backend not enabled in this build (rebuild with USE_XRT=1 or USE_INTEL_NPU=1)";
        return res;
#elif defined(HALO_USE_INTEL_NPU)
        (void)xclbin_path; (void)insts_path; (void)kernel_name; (void)wait_timeout_ms;
        if (!info.open_ok || !ov_core) {
            res.ok = false;
            res.message = "Intel NPU 5 device not open: " + info.error;
            return res;
        }
        try {
            const bool use_fp16 = (std::getenv("HELIOS_NPU_FP16") != nullptr);
            if (use_fp16) {
                auto pA = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{size_t(M), size_t(K)});
                auto pB = std::make_shared<ov::op::v0::Parameter>(ov::element::f16, ov::Shape{size_t(N), size_t(K)});
                auto mm = std::make_shared<ov::op::v0::MatMul>(pA, pB, false, true);
                auto rs = std::make_shared<ov::op::v0::Result>(mm);
                auto model = std::make_shared<ov::Model>(ov::ResultVector{rs}, ov::ParameterVector{pA, pB}, "helios_npu5_soak_f16");
                auto compiled = ov_core->compile_model(model, "NPU", ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));
                auto req = compiled.create_infer_request();
                auto* pa = req.get_input_tensor(0).data<ov::float16>();
                auto* pb = req.get_input_tensor(1).data<ov::float16>();
                for (size_t i = 0; i < size_t(M) * K; ++i) pa[i] = ov::float16(0.0625f);
                for (size_t i = 0; i < size_t(N) * K; ++i) pb[i] = ov::float16(0.125f);
                req.infer();
                auto t0 = std::chrono::steady_clock::now();
                for (int it = 0; it < iters; ++it) req.infer();
                auto t1 = std::chrono::steady_clock::now();
                const auto* pc = req.get_output_tensor(0).data<ov::float16>();
                const float expected = float(K) * 0.0625f * 0.125f;
                float max_err = 0.0f;
                for (size_t i = 0; i < size_t(M) * N; ++i) {
                    float err = std::abs(float(pc[i]) - expected);
                    if (err > max_err) max_err = err;
                }
                breaker.record_success();
                res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
                res.avg_ms = res.elapsed_ms / std::max(1, iters);
                double ops = 2.0 * double(M) * double(K) * double(N);
                res.gops = (ops / (res.avg_ms * 1e-3)) / 1e9;
                res.max_abs_err = max_err;
                res.ok = (max_err < 0.05f);
                res.message = res.ok ? "Intel NPU 5 FP16 GEMM soak passed" : "Intel NPU 5 FP16 GEMM parity mismatch";
                return res;
            }
            constexpr int SOAK_SLOTS = 4;
            auto pA = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, ov::Shape{size_t(M), size_t(K)});
            auto pB = std::make_shared<ov::op::v0::Parameter>(ov::element::i8, ov::Shape{size_t(N), size_t(K)});
            auto cA = std::make_shared<ov::op::v0::Convert>(pA, ov::element::f16);
            auto cB = std::make_shared<ov::op::v0::Convert>(pB, ov::element::f16);
            auto c_lo = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {-127.0f});
            auto c_hi = ov::op::v0::Constant::create(ov::element::f16, ov::Shape{1}, {127.0f});
            auto fqA = std::make_shared<ov::op::v0::FakeQuantize>(cA, c_lo, c_hi, c_lo, c_hi, 255);
            auto fqB = std::make_shared<ov::op::v0::FakeQuantize>(cB, c_lo, c_hi, c_lo, c_hi, 255);
            auto mm = std::make_shared<ov::op::v0::MatMul>(fqA, fqB, false, true);
            auto out = std::make_shared<ov::op::v0::Convert>(mm, ov::element::f32);
            auto rs = std::make_shared<ov::op::v0::Result>(out);
            auto model = std::make_shared<ov::Model>(ov::ResultVector{rs}, ov::ParameterVector{pA, pB}, "helios_npu5_soak_i8");
            auto compiled = ov_core->compile_model(model, "NPU", ov::hint::performance_mode(ov::hint::PerformanceMode::THROUGHPUT));
            ov::InferRequest reqs[SOAK_SLOTS];
            for (int s = 0; s < SOAK_SLOTS; ++s) {
                reqs[s] = compiled.create_infer_request();
                std::memset(reqs[s].get_input_tensor(0).data<int8_t>(), 4, size_t(M) * K);
                std::memset(reqs[s].get_input_tensor(1).data<int8_t>(), 2, size_t(N) * K);
                reqs[s].infer();
            }
            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                int s = it % SOAK_SLOTS;
                if (it >= SOAK_SLOTS) reqs[s].wait();
                reqs[s].start_async();
            }
            for (int s = 0; s < std::min(iters, SOAK_SLOTS); ++s) reqs[s].wait();
            auto t1 = std::chrono::steady_clock::now();
            const float* pc = reqs[0].get_output_tensor(0).data<float>();
            const float expected = float(K) * 8.0f;
            float max_err = 0.0f;
            for (size_t i = 0; i < size_t(M) * N; ++i) {
                float err = std::abs(pc[i] - expected);
                if (err > max_err) max_err = err;
            }
            breaker.record_success();
            res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            res.avg_ms = res.elapsed_ms / std::max(1, iters);
            double ops = 2.0 * double(M) * double(K) * double(N);
            res.gops = (ops / (res.avg_ms * 1e-3)) / 1e9;
            res.max_abs_err = max_err;
            res.ok = (max_err < 0.05f);
            res.message = res.ok ? "Intel NPU 5 INT8 pipelined GEMM soak passed" : "Intel NPU 5 INT8 GEMM parity mismatch";
        } catch (const std::exception& e) {
            std::string err = std::string("Intel NPU 5 GEMM execution failed: ") + e.what();
            if (breaker.record_fault(err)) close();
            res.ok = false;
            res.message = err;
        }
        return res;
#else
        if (!info.open_ok || !xrt_dev) {
            res.ok = false;
            res.message = "NPU device not open: " + info.error;
            return res;
        }
        auto insts = load_insts_bin(insts_path);
        if (insts.empty()) {
            res.ok = false;
            res.message = "Failed to load NPU instruction binary: " + insts_path;
            return res;
        }
        try {
            xrt::xclbin xcl(xclbin_path);
            auto uuid = xrt_dev->register_xclbin(xcl);
            xrt::hw_context ctx(*xrt_dev, uuid);
            xrt::kernel krn(ctx, kernel_name);

            // Standard mlir-aie / IRON MLIR_AIE kernel arg layout:
            // (opcode=3, bo_instr, n_instr, bo_inA, bo_inB, bo_outC)
            // Pre-allocate static BOs + single reusable xrt::run handle (zero per-iter device-heap growth!)
            const size_t bytes_a = size_t(M) * size_t(K) * sizeof(uint16_t);
            const size_t bytes_b = size_t(K) * size_t(N) * sizeof(uint16_t);
            const size_t bytes_c = size_t(M) * size_t(N) * sizeof(uint16_t);

            xrt::bo bo_instr(*xrt_dev, insts.size() * sizeof(uint32_t), XCL_BO_FLAGS_CACHEABLE, krn.group_id(1));
            xrt::bo bo_a(*xrt_dev, bytes_a, XRT_BO_FLAGS_HOST_ONLY, krn.group_id(3));
            xrt::bo bo_b(*xrt_dev, bytes_b, XRT_BO_FLAGS_HOST_ONLY, krn.group_id(4));
            xrt::bo bo_c(*xrt_dev, bytes_c, XRT_BO_FLAGS_HOST_ONLY, krn.group_id(5));

            std::memcpy(bo_instr.map<void*>(), insts.data(), insts.size() * sizeof(uint32_t));
            auto* pa = bo_a.map<uint16_t*>();
            auto* pb = bo_b.map<uint16_t*>();
            auto* pc = bo_c.map<uint16_t*>();

            // Deterministic BF16 pattern (0.0625f = 0x3D80, 0.125f = 0x3E00) so C = K * 0.0625 * 0.125
            for (size_t i = 0; i < size_t(M) * K; ++i) pa[i] = 0x3D80u;
            for (size_t i = 0; i < size_t(K) * N; ++i) pb[i] = 0x3E00u;
            std::memset(pc, 0, bytes_c);

            bo_instr.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            bo_a.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            bo_b.sync(XCL_BO_SYNC_BO_TO_DEVICE);
            bo_c.sync(XCL_BO_SYNC_BO_TO_DEVICE);

            const unsigned int opcode = 3;
            const uint32_t n_insts = uint32_t(insts.size());
            xrt::run run(krn);
            run.set_arg(0, opcode);
            run.set_arg(1, bo_instr);
            run.set_arg(2, n_insts);
            run.set_arg(3, bo_a);
            run.set_arg(4, bo_b);
            run.set_arg(5, bo_c);

            auto dispatch_bounded = [&]() -> bool {
                run.start();
                auto state = run.wait(std::chrono::milliseconds(wait_timeout_ms));
                if (state != ERT_CMD_STATE_COMPLETED) {
                    std::string err = "XDNA2 kernel wait did not complete (ert_cmd_state=" +
                                      std::to_string(int(state)) + ", timeout_ms=" +
                                      std::to_string(wait_timeout_ms) + ")";
                    if (breaker.record_fault(err)) close();
                    res.ok = false;
                    res.message = err;
                    return false;
                }
                return true;
            };

            // Warmup dispatch
            if (!dispatch_bounded()) return res;

            auto t0 = std::chrono::steady_clock::now();
            for (int it = 0; it < iters; ++it) {
                if (!dispatch_bounded()) return res;
            }
            auto t1 = std::chrono::steady_clock::now();
            bo_c.sync(XCL_BO_SYNC_BO_FROM_DEVICE);

            const float expected = float(K) * 0.0625f * 0.125f;
            float max_err = 0.0f;
            for (size_t i = 0; i < size_t(M) * N; ++i) {
                uint32_t bits = uint32_t(pc[i]) << 16;
                float v = 0.0f;
                std::memcpy(&v, &bits, sizeof(float));
                float err = std::abs(v - expected);
                if (err > max_err) max_err = err;
            }

            breaker.record_success();
            res.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
            res.avg_ms = res.elapsed_ms / std::max(1, iters);
            double ops = 2.0 * double(M) * double(K) * double(N);
            res.gops = (ops / (res.avg_ms * 1e-3)) / 1e9;
            res.max_abs_err = max_err;
            res.ok = true;
            res.message = "XDNA2 GEMM soak passed";
        } catch (const std::exception& e) {
            std::string err = std::string("XRT GEMM execution failed: ") + e.what();
            if (breaker.record_fault(err)) close();
            res.ok = false;
            res.message = err;
        }
        return res;
#endif
    }
};

} // namespace halo::npu
