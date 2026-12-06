#pragma once
#include <algorithm>
#include <cctype>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <string>
#include <vector>

namespace halo::npu {

struct FabricStatus {
    bool found = false;
    bool locked = false;
    bool pinned_by_us = false;
    std::string device_dir;
    std::string perf_level;
    int active_level = -1;
    int active_mhz = 0;
    int max_level = -1;
    int max_mhz = 0;
    std::string message;
};

struct FabricGuard {
    static std::string trim(std::string s) {
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.front()))) s.erase(s.begin());
        while (!s.empty() && std::isspace(static_cast<unsigned char>(s.back()))) s.pop_back();
        return s;
    }

    static bool read_file_text(const std::string& path, std::string& out) {
        std::ifstream f(path);
        if (!f.is_open()) return false;
        std::ostringstream ss;
        ss << f.rdbuf();
        out = ss.str();
        return true;
    }

    static bool write_file_text(const std::string& path, const std::string& content) {
        std::ofstream f(path);
        if (!f.is_open()) return false;
        f << content;
        f.flush();
        return f.good();
    }

    // Parse AMD sysfs pp_dpm_fclk format:
    //   0: 400Mhz
    //   ...
    //   7: 2000Mhz *
    static bool parse_pp_dpm_fclk(const std::string& text,
                                  int& active_level, int& active_mhz,
                                  int& max_level, int& max_mhz) {
        active_level = -1;
        active_mhz = 0;
        max_level = -1;
        max_mhz = 0;
        std::istringstream iss(text);
        std::string line;
        bool any = false;
        while (std::getline(iss, line)) {
            line = trim(line);
            if (line.empty()) continue;
            size_t colon = line.find(':');
            if (colon == std::string::npos) continue;
            int lvl = std::atoi(line.substr(0, colon).c_str());
            std::string rest = trim(line.substr(colon + 1));
            int mhz = std::atoi(rest.c_str());
            bool is_active = (rest.find('*') != std::string::npos);
            any = true;
            if (mhz > max_mhz || (mhz == max_mhz && lvl > max_level)) {
                max_mhz = mhz;
                max_level = lvl;
            }
            if (is_active) {
                active_level = lvl;
                active_mhz = mhz;
            }
        }
        return any && max_level >= 0;
    }

    static std::string find_drm_device_dir(const std::vector<std::string>& roots) {
        namespace fs = std::filesystem;
        for (const auto& root : roots) {
            std::error_code ec;
            if (!fs::exists(root, ec) || !fs::is_directory(root, ec)) continue;
            // Collect sorted card* entries for deterministic selection
            std::vector<fs::path> cards;
            for (const auto& entry : fs::directory_iterator(root, ec)) {
                std::string name = entry.path().filename().string();
                if (name.rfind("card", 0) == 0 && name.find('-') == std::string::npos) {
                    cards.push_back(entry.path() / "device");
                }
            }
            std::sort(cards.begin(), cards.end());
            for (const auto& dev : cards) {
                if (fs::exists(dev / "pp_dpm_fclk", ec) &&
                    fs::exists(dev / "power_dpm_force_performance_level", ec)) {
                    return dev.string();
                }
            }
        }
        return {};
    }

    static FabricStatus inspect(const std::vector<std::string>& drm_roots = {
                                    "/host/sys/class/drm", "/sys/class/drm"}) {
        FabricStatus st;
        st.device_dir = find_drm_device_dir(drm_roots);
        if (st.device_dir.empty()) {
            st.message = "No AMD GPU pp_dpm_fclk sysfs node found (checked /host/sys/class/drm and /sys/class/drm)";
            return st;
        }
        st.found = true;

        std::string perf_raw, fclk_raw;
        if (!read_file_text(st.device_dir + "/power_dpm_force_performance_level", perf_raw) ||
            !read_file_text(st.device_dir + "/pp_dpm_fclk", fclk_raw)) {
            st.message = "Failed to read fabric clock sysfs files in " + st.device_dir;
            return st;
        }
        st.perf_level = trim(perf_raw);
        if (!parse_pp_dpm_fclk(fclk_raw, st.active_level, st.active_mhz, st.max_level, st.max_mhz)) {
            st.message = "Could not parse pp_dpm_fclk contents in " + st.device_dir;
            return st;
        }

        // On Strix Halo (gfx1151), concurrent GPU + XDNA2 NPU execution can hang if fabric
        // frequency scales dynamically. Require either manual@max or high performance level.
        bool mode_ok = (st.perf_level == "manual" || st.perf_level == "high");
        bool freq_ok = (st.active_level == st.max_level && st.max_level >= 0);
        st.locked = (mode_ok && freq_ok);
        if (st.locked) {
            st.message = "Fabric clock locked (" + st.perf_level + ", level " +
                         std::to_string(st.active_level) + " @ " +
                         std::to_string(st.active_mhz) + " MHz)";
        } else {
            st.message = "Fabric clock UNLOCKED (mode=" + st.perf_level + ", active=" +
                         std::to_string(st.active_level) + ":" + std::to_string(st.active_mhz) +
                         "MHz, max=" + std::to_string(st.max_level) + ":" + std::to_string(st.max_mhz) +
                         "MHz). Pin with: echo manual > " + st.device_dir +
                         "/power_dpm_force_performance_level && echo " + std::to_string(st.max_level) +
                         " > " + st.device_dir + "/pp_dpm_fclk";
        }
        return st;
    }

    static FabricStatus ensure_locked(bool allow_write_pin,
                                      const std::vector<std::string>& drm_roots = {
                                          "/host/sys/class/drm", "/sys/class/drm"}) {
        FabricStatus st = inspect(drm_roots);
        if (!st.found || st.locked || !allow_write_pin) return st;

        bool w1 = write_file_text(st.device_dir + "/power_dpm_force_performance_level", "manual\n");
        bool w2 = write_file_text(st.device_dir + "/pp_dpm_fclk", std::to_string(st.max_level) + "\n");
        if (!w1 || !w2) {
            st.message = "Attempted to pin fabric clock in " + st.device_dir +
                         " but sysfs write failed (mount /sys:/host/sys rw or use host fabric-clock.service)";
            return st;
        }
        FabricStatus after = inspect(drm_roots);
        after.pinned_by_us = after.locked;
        return after;
    }
};

} // namespace halo::npu
