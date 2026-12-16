#pragma once
#include "server.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unistd.h>

namespace halo {

struct SystemTelemetrySnapshot {
    int64_t     ts_ms = 0;
    std::string hostname;
    std::string backend = "cpu";   // "hip" | "sycl" | "cpu"
    std::string gpu_vendor = "unknown";
    std::string gpu_name;
    std::string cpu_model;
    int         cpu_cores = 1;
    double      cpu_percent = 0.0;
    double      load_1m = 0.0;
    double      uptime_s = 0.0;

    // Unified / Host RAM (GiB)
    double ram_total_gb = 0.0;
    double ram_used_gb = 0.0;
    double ram_available_gb = 0.0;
    double ram_cached_gb = 0.0;
    double swap_total_gb = 0.0;
    double swap_used_gb = 0.0;

    // GPU hardware telemetry
    bool        gpu_detected = false;
    int         gpu_busy_pct = -1;
    double      gpu_gtt_used_gb = 0.0;
    double      gpu_gtt_total_gb = 0.0;
    double      gpu_vram_used_gb = 0.0;
    double      gpu_vram_total_gb = 0.0;
    double      gpu_temp_c = -1.0;
    double      gpu_power_w = -1.0;
    int         gpu_freq_mhz = -1;
    std::string fclk_state;
};

class SystemTelemetryCollector {
public:
    explicit SystemTelemetryCollector(std::string backend_name = "cpu")
        : backend_(std::move(backend_name)) {
        char hbuf[128] = {};
        if (::gethostname(hbuf, sizeof(hbuf) - 1) == 0) hostname_ = hbuf;
        cpu_cores_ = std::max(1, int(std::thread::hardware_concurrency()));
        read_cpu_model_once();
        discover_gpu_sysfs_once();
        sample_cpu_percent(); // prime baseline
    }

    SystemTelemetrySnapshot sample() {
        SystemTelemetrySnapshot s;
        s.ts_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                      std::chrono::system_clock::now().time_since_epoch()).count();
        s.hostname = hostname_;
        s.backend = backend_;
        s.cpu_model = cpu_model_;
        s.cpu_cores = cpu_cores_;
        s.gpu_vendor = gpu_vendor_;
        s.gpu_name = gpu_name_;
        s.gpu_detected = !gpu_dev_dir_.empty();

        // /proc/meminfo
        {
            std::ifstream f("/proc/meminfo");
            std::string k, u;
            uint64_t val = 0;
            uint64_t tot = 0, avail = 0, cached = 0, buf = 0, stot = 0, sfree = 0;
            while (f >> k >> val) {
                std::getline(f, u);
                if (k == "MemTotal:")          tot = val;
                else if (k == "MemAvailable:") avail = val;
                else if (k == "Cached:")       cached = val;
                else if (k == "Buffers:")      buf = val;
                else if (k == "SwapTotal:")    stot = val;
                else if (k == "SwapFree:")     sfree = val;
            }
            constexpr double K2G = 1.0 / (1024.0 * 1024.0);
            s.ram_total_gb     = double(tot) * K2G;
            s.ram_available_gb = double(avail) * K2G;
            s.ram_used_gb      = std::max(0.0, s.ram_total_gb - s.ram_available_gb);
            s.ram_cached_gb    = double(cached + buf) * K2G;
            s.swap_total_gb    = double(stot) * K2G;
            s.swap_used_gb     = double(stot > sfree ? (stot - sfree) : 0) * K2G;
        }

        // /proc/loadavg & /proc/uptime
        {
            std::ifstream f("/proc/loadavg");
            f >> s.load_1m;
        }
        {
            std::ifstream f("/proc/uptime");
            f >> s.uptime_s;
        }
        s.cpu_percent = sample_cpu_percent();

        // GPU sysfs
        if (!gpu_dev_dir_.empty()) {
            long long v = 0;
            if (read_ll(gpu_dev_dir_ + "/gpu_busy_percent", v)) s.gpu_busy_pct = int(v);
            if (read_ll(gpu_dev_dir_ + "/mem_info_gtt_used", v))  s.gpu_gtt_used_gb  = double(v) / (1024.0 * 1024.0 * 1024.0);
            if (read_ll(gpu_dev_dir_ + "/mem_info_gtt_total", v)) s.gpu_gtt_total_gb = double(v) / (1024.0 * 1024.0 * 1024.0);
            if (read_ll(gpu_dev_dir_ + "/mem_info_vram_used", v))  s.gpu_vram_used_gb  = double(v) / (1024.0 * 1024.0 * 1024.0);
            if (read_ll(gpu_dev_dir_ + "/mem_info_vram_total", v)) s.gpu_vram_total_gb = double(v) / (1024.0 * 1024.0 * 1024.0);
            if (!gpu_hwmon_dir_.empty()) {
                if (read_ll(gpu_hwmon_dir_ + "/temp1_input", v)) s.gpu_temp_c = double(v) / 1000.0;
                if (read_ll(gpu_hwmon_dir_ + "/power1_average", v) || read_ll(gpu_hwmon_dir_ + "/power1_input", v)) {
                    s.gpu_power_w = double(v) / 1e6;
                }
            }
            // AMD FCLK DPM state
            {
                std::ifstream f(gpu_dev_dir_ + "/pp_dpm_fclk");
                std::string line;
                while (std::getline(f, line)) {
                    if (line.find('*') != std::string::npos) {
                        s.fclk_state = line;
                        break;
                    }
                }
            }
            // Intel Xe / i915 frequency fallback
            if (read_ll(gpu_card_dir_ + "/gt/gt0/rps_act_freq_mhz", v) ||
                read_ll(gpu_card_dir_ + "/gt_act_freq_mhz", v)) {
                s.gpu_freq_mhz = int(v);
            }
        }
        return s;
    }

    static std::string to_json(const SystemTelemetrySnapshot& s,
                               bool hub_mode,
                               const std::string& version_str = "helios-2.0",
                               const std::string& npu_fragment = "") {
        std::ostringstream o;
        o << "{\"ts_ms\":" << s.ts_ms
          << ",\"hostname\":\"" << json_escape(s.hostname) << "\""
          << ",\"version\":\"" << json_escape(version_str) << "\""
          << ",\"backend\":\"" << json_escape(s.backend) << "\""
          << ",\"hub_mode\":" << (hub_mode ? "true" : "false")
          << ",\"uptime_s\":" << s.uptime_s
          << ",\"cpu\":{"
          << "\"model\":\"" << json_escape(s.cpu_model) << "\""
          << ",\"cores\":" << s.cpu_cores
          << ",\"percent\":" << s.cpu_percent
          << ",\"load_1m\":" << s.load_1m
          << "}"
          << ",\"memory\":{"
          << "\"total_gb\":" << s.ram_total_gb
          << ",\"used_gb\":" << s.ram_used_gb
          << ",\"available_gb\":" << s.ram_available_gb
          << ",\"cached_gb\":" << s.ram_cached_gb
          << ",\"swap_total_gb\":" << s.swap_total_gb
          << ",\"swap_used_gb\":" << s.swap_used_gb
          << "}"
          << ",\"gpu\":{"
          << "\"detected\":" << (s.gpu_detected ? "true" : "false")
          << ",\"vendor\":\"" << json_escape(s.gpu_vendor) << "\""
          << ",\"name\":\"" << json_escape(s.gpu_name) << "\""
          << ",\"busy_pct\":" << s.gpu_busy_pct
          << ",\"gtt_used_gb\":" << s.gpu_gtt_used_gb
          << ",\"gtt_total_gb\":" << s.gpu_gtt_total_gb
          << ",\"vram_used_gb\":" << s.gpu_vram_used_gb
          << ",\"vram_total_gb\":" << s.gpu_vram_total_gb
          << ",\"temp_c\":" << s.gpu_temp_c
          << ",\"power_w\":" << s.gpu_power_w
          << ",\"freq_mhz\":" << s.gpu_freq_mhz
          << ",\"fclk\":\"" << json_escape(s.fclk_state) << "\""
          << "}";
        if (!npu_fragment.empty()) {
            o << ",\"npu\":" << npu_fragment;
        }
        o << "}";
        return o.str();
    }

private:
    std::string backend_;
    std::string hostname_;
    std::string cpu_model_;
    int         cpu_cores_ = 1;
    std::string gpu_card_dir_;
    std::string gpu_dev_dir_;
    std::string gpu_hwmon_dir_;
    std::string gpu_vendor_ = "unknown";
    std::string gpu_name_;

    std::mutex  cpu_mu_;
    uint64_t    prev_total_ = 0;
    uint64_t    prev_idle_ = 0;

    static bool read_ll(const std::string& path, long long& out) {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        return bool(f >> out);
    }

    static std::string read_trimmed(const std::string& path) {
        std::ifstream f(path);
        std::string s;
        if (!std::getline(f, s)) return "";
        while (!s.empty() && (s.back() == '\r' || s.back() == '\n' || s.back() == ' ')) s.pop_back();
        return s;
    }

    void read_cpu_model_once() {
        std::ifstream f("/proc/cpuinfo");
        std::string line;
        while (std::getline(f, line)) {
            if (line.rfind("model name", 0) == 0) {
                size_t c = line.find(':');
                if (c != std::string::npos) {
                    cpu_model_ = line.substr(c + 1);
                    while (!cpu_model_.empty() && cpu_model_.front() == ' ') cpu_model_.erase(cpu_model_.begin());
                    break;
                }
            }
        }
    }

    void discover_gpu_sysfs_once() {
        namespace fs = std::filesystem;
        std::error_code ec;
        const char* roots[] = {"/host/sys/class/drm", "/sys/class/drm"};
        for (const char* root : roots) {
            if (!fs::exists(root, ec)) continue;
            for (int i = 0; i < 8; ++i) {
                std::string cdir = std::string(root) + "/card" + std::to_string(i);
                std::string ddir = cdir + "/device";
                if (!fs::exists(ddir + "/vendor", ec)) continue;
                std::string vend = read_trimmed(ddir + "/vendor");
                if (vend == "0x1002" || vend == "0x8086") {
                    gpu_card_dir_ = cdir;
                    gpu_dev_dir_ = ddir;
                    gpu_vendor_ = (vend == "0x1002") ? "amd" : "intel";
                    gpu_name_ = (vend == "0x1002") ? "AMD Radeon / Strix Halo" : "Intel Arc / Xe3";
                    std::string prod = read_trimmed(ddir + "/product_name");
                    if (!prod.empty()) gpu_name_ = prod;
                    // Find hwmon
                    if (fs::exists(ddir + "/hwmon", ec)) {
                        for (const auto& e : fs::directory_iterator(ddir + "/hwmon", ec)) {
                            if (e.is_directory(ec)) {
                                gpu_hwmon_dir_ = e.path().string();
                                break;
                            }
                        }
                    }
                    return;
                }
            }
        }
    }

    double sample_cpu_percent() {
        std::lock_guard<std::mutex> lk(cpu_mu_);
        std::ifstream f("/proc/stat");
        std::string cpu;
        uint64_t u = 0, n = 0, s = 0, id = 0, iow = 0, irq = 0, sirq = 0, st = 0;
        if (!(f >> cpu >> u >> n >> s >> id >> iow >> irq >> sirq >> st)) return 0.0;
        uint64_t idle = id + iow;
        uint64_t total = u + n + s + idle + irq + sirq + st;
        double pct = 0.0;
        if (prev_total_ > 0 && total > prev_total_) {
            uint64_t dt = total - prev_total_;
            uint64_t di = idle - prev_idle_;
            pct = 100.0 * double(dt > di ? (dt - di) : 0) / double(dt);
        }
        prev_total_ = total;
        prev_idle_ = idle;
        return std::round(pct * 10.0) / 10.0;
    }
};

} // namespace halo
