#pragma once
// ============================================================================
// Helios Hugging Face GGUF Model Puller (Zero-Dependency C++20 via curl execvp)
// - Search Hugging Face GGUF repos & list .gguf files with sizes
// - Check free disk space on /models via POSIX statvfs()
// - Background resumable downloads (.part -> atomic rename) with live progress
// - Optional auto-registration of a ModelProfile on completion
// ============================================================================

#include "config_store.hpp"
#include "server.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <fstream>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <fcntl.h>
#include <signal.h>
#include <sys/stat.h>
#include <sys/statvfs.h>
#include <sys/wait.h>
#include <unistd.h>

namespace halo {

struct PullJob {
    std::string id;
    std::string repo_id;
    std::string filename;
    std::string url;
    std::string dest_path;
    std::string status = "queued"; // queued, downloading, completed, cancelled, error
    std::string error;
    uint64_t    bytes_downloaded = 0;
    uint64_t    total_bytes = 0;
    double      speed_mbps = 0.0;
    double      pct = 0.0;
    bool        auto_register = true;
    int64_t     created_at_ms = 0;
    int64_t     updated_at_ms = 0;
    pid_t       pid = -1;
    bool        cancel_requested = false;
};

class ModelPullManager {
public:
    // Optional callback fired when a pull finishes with auto_register=true
    std::function<void(const PullJob&)> on_completed;
    // Optional custom curl output provider for deterministic offline unit tests
    std::function<std::string(const std::vector<std::string>&)> test_exec_override;

    ModelPullManager() = default;
    ~ModelPullManager() { shutdown(); }

    void init(const std::string& data_dir) {
        std::lock_guard<std::mutex> lk(mu_);
        store_path_ = (data_dir.empty() ? "." : data_dir) + "/pulls.json";
        load_jobs_locked();
    }

    void shutdown() {
        stop_flag_.store(true);
        std::vector<pid_t> pids;
        {
            std::lock_guard<std::mutex> lk(mu_);
            for (auto& kv : jobs_) {
                if (kv.second->pid > 0) pids.push_back(kv.second->pid);
            }
        }
        for (pid_t p : pids) ::kill(p, SIGTERM);
    }

    static bool is_safe_repo_id(const std::string& repo) {
        if (repo.empty() || repo.size() > 160) return false;
        if (repo.find("..") != std::string::npos || repo[0] == '/' || repo.back() == '/') return false;
        for (char c : repo) {
            bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                      (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '/';
            if (!ok) return false;
        }
        return repo.find('/') != std::string::npos;
    }

    static bool is_safe_filename(const std::string& fn) {
        if (fn.empty() || fn.size() > 260) return false;
        if (fn.find("..") != std::string::npos || fn[0] == '/') return false;
        for (char c : fn) {
            if (static_cast<unsigned char>(c) < 0x20 || c == ';' || c == '|' || c == '&' || c == '$' || c == '`') {
                return false;
            }
        }
        return true;
    }

    static std::string url_encode(const std::string& s) {
        static constexpr char kHex[] = "0123456789ABCDEF";
        std::string out;
        for (unsigned char c : s) {
            if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.' || c == '~') {
                out.push_back(char(c));
            } else {
                out.push_back('%');
                out.push_back(kHex[c >> 4]);
                out.push_back(kHex[c & 0x0F]);
            }
        }
        return out;
    }

    static std::string disk_space_json(const std::string& dir) {
        std::string target = dir.empty() ? "/models" : dir;
        struct statvfs st{};
        if (::statvfs(target.c_str(), &st) != 0) {
            if (::statvfs("/", &st) != 0) {
                return "{\"dir\":\"" + json_escape(target) + "\",\"total_gb\":0,\"free_gb\":0,\"available_gb\":0}";
            }
        }
        const double gb = 1024.0 * 1024.0 * 1024.0;
        double total_gb = double(st.f_blocks) * double(st.f_frsize) / gb;
        double free_gb  = double(st.f_bfree)  * double(st.f_frsize) / gb;
        double avail_gb = double(st.f_bavail) * double(st.f_frsize) / gb;
        std::ostringstream o;
        o << "{\"dir\":\"" << json_escape(target)
          << "\",\"total_gb\":" << std::round(total_gb * 10.0) / 10.0
          << ",\"free_gb\":" << std::round(free_gb * 10.0) / 10.0
          << ",\"available_gb\":" << std::round(avail_gb * 10.0) / 10.0 << "}";
        return o.str();
    }

    // Search Hugging Face GGUF repositories via HF REST API
    std::string search_hf_json(const std::string& query, int limit = 15, const std::string& hf_token = "") const {
        limit = std::clamp(limit, 1, 40);
        std::string url = "https://huggingface.co/api/models?filter=gguf&sort=downloads&direction=-1&limit=" +
                          std::to_string(limit);
        if (!query.empty()) url += "&search=" + url_encode(query);
        std::vector<std::string> args = {"curl", "-fsSL", "--max-time", "12"};
        std::string tok = hf_token;
        if (tok.empty()) {
            if (const char* et = std::getenv("HF_TOKEN")) tok = et;
        }
        if (!tok.empty()) {
            args.push_back("-H");
            args.push_back("Authorization: Bearer " + tok);
        }
        args.push_back(url);

        std::string raw = run_capture(args);
        if (raw.empty()) {
            return "{\"ok\":false,\"error\":\"Failed to reach Hugging Face API\",\"results\":[]}";
        }
        JsonParser jp{raw, 0};
        JsonVal arr = jp.parse();
        if (arr.type != JsonVal::J_ARR) {
            return "{\"ok\":false,\"error\":\"Unexpected Hugging Face API response\",\"results\":[]}";
        }
        std::ostringstream o;
        o << "{\"ok\":true,\"results\":[";
        bool first = true;
        for (const auto& item : arr.arr) {
            if (item.type != JsonVal::J_OBJ || !item.has("id") || item.at("id").type != JsonVal::J_STR) continue;
            if (!first) o << ",";
            first = false;
            int64_t dl = (item.has("downloads") && item.at("downloads").type == JsonVal::J_NUM) ? int64_t(item.at("downloads").num) : 0;
            int64_t lk = (item.has("likes") && item.at("likes").type == JsonVal::J_NUM) ? int64_t(item.at("likes").num) : 0;
            std::string lm = (item.has("lastModified") && item.at("lastModified").type == JsonVal::J_STR) ? item.at("lastModified").str : "";
            o << "{\"id\":\"" << json_escape(item.at("id").str)
              << "\",\"downloads\":" << dl
              << ",\"likes\":" << lk
              << ",\"last_modified\":\"" << json_escape(lm) << "\"}";
        }
        o << "]}";
        return o.str();
    }

    // List .gguf files inside a Hugging Face repo (recursive tree)
    std::string list_hf_files_json(const std::string& repo_id, const std::string& hf_token = "") const {
        if (!is_safe_repo_id(repo_id)) {
            return "{\"ok\":false,\"error\":\"Invalid Hugging Face repo ID (expected org/repo)\",\"files\":[]}";
        }
        std::string url = "https://huggingface.co/api/models/" + repo_id + "/tree/main?recursive=true";
        std::vector<std::string> args = {"curl", "-fsSL", "--max-time", "15"};
        std::string tok = hf_token;
        if (tok.empty()) {
            if (const char* et = std::getenv("HF_TOKEN")) tok = et;
        }
        if (!tok.empty()) {
            args.push_back("-H");
            args.push_back("Authorization: Bearer " + tok);
        }
        args.push_back(url);

        std::string raw = run_capture(args);
        if (raw.empty()) {
            return "{\"ok\":false,\"error\":\"Failed to fetch files for " + json_escape(repo_id) + "\",\"files\":[]}";
        }
        JsonParser jp{raw, 0};
        JsonVal arr = jp.parse();
        if (arr.type != JsonVal::J_ARR) {
            return "{\"ok\":false,\"error\":\"Repo not found or private (set HF_TOKEN if gated)\",\"files\":[]}";
        }
        std::ostringstream o;
        o << "{\"ok\":true,\"repo_id\":\"" << json_escape(repo_id) << "\",\"files\":[";
        bool first = true;
        for (const auto& item : arr.arr) {
            if (item.type != JsonVal::J_OBJ || !item.has("path") || item.at("path").type != JsonVal::J_STR) continue;
            const std::string& path = item.at("path").str;
            if (path.size() < 5 || path.compare(path.size() - 5, 5, ".gguf") != 0) continue;
            uint64_t sz = 0;
            if (item.has("size") && item.at("size").type == JsonVal::J_NUM) sz = uint64_t(std::max(0.0, item.at("size").num));
            if (item.has("lfs") && item.at("lfs").type == JsonVal::J_OBJ &&
                item.at("lfs").has("size") && item.at("lfs").at("size").type == JsonVal::J_NUM) {
                sz = uint64_t(std::max(0.0, item.at("lfs").at("size").num));
            }
            std::string low = path;
            for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
            bool is_mmproj = (low.find("mmproj") != std::string::npos);
            if (!first) o << ",";
            first = false;
            double gb = double(sz) / (1024.0 * 1024.0 * 1024.0);
            o << "{\"path\":\"" << json_escape(path)
              << "\",\"size_bytes\":" << sz
              << ",\"size_gb\":" << std::round(gb * 100.0) / 100.0
              << ",\"is_mmproj\":" << (is_mmproj ? "true" : "false")
              << ",\"url\":\"https://huggingface.co/" << json_escape(repo_id) << "/resolve/main/" << json_escape(path) << "\"}";
        }
        o << "]}";
        return o.str();
    }

    // Start a resumable background download job
    std::string start_pull(const std::string& repo_id,
                           const std::string& filename,
                           const std::string& models_dir,
                           uint64_t expected_bytes,
                           bool auto_register,
                           const std::string& hf_token,
                           std::string& err_out) {
        if (!is_safe_repo_id(repo_id)) { err_out = "Invalid repo_id (expected org/repo)"; return ""; }
        if (!is_safe_filename(filename)) { err_out = "Invalid filename"; return ""; }

        std::string base_dir = models_dir.empty() ? "/models" : models_dir;
        std::filesystem::path dest = std::filesystem::path(base_dir) / repo_id / filename;
        std::error_code ec;
        std::filesystem::create_directories(dest.parent_path(), ec);
        if (ec) {
            err_out = "Failed to create destination directory: " + ec.message();
            return "";
        }

        auto job = std::make_shared<PullJob>();
        job->id = "pull-" + std::to_string(now_ms()) + "-" + std::to_string(++seq_);
        job->repo_id = repo_id;
        job->filename = filename;
        job->url = "https://huggingface.co/" + repo_id + "/resolve/main/" + filename;
        job->dest_path = dest.string();
        job->total_bytes = expected_bytes;
        job->auto_register = auto_register;
        job->status = "downloading";
        job->created_at_ms = now_ms();
        job->updated_at_ms = job->created_at_ms;

        {
            std::lock_guard<std::mutex> lk(mu_);
            jobs_[job->id] = job;
            order_.push_back(job->id);
            while (order_.size() > 64) {
                std::string old = order_.front();
                order_.pop_front();
                auto it = jobs_.find(old);
                if (it != jobs_.end() && it->second->status != "downloading") jobs_.erase(it);
            }
            save_jobs_locked();
        }

        std::string tok = hf_token;
        if (tok.empty()) {
            if (const char* et = std::getenv("HF_TOKEN")) tok = et;
        }
        std::thread([this, job, tok]() { run_pull_worker(job, tok); }).detach();
        return job->id;
    }

    bool cancel_pull(const std::string& job_id) {
        pid_t target_pid = -1;
        {
            std::lock_guard<std::mutex> lk(mu_);
            auto it = jobs_.find(job_id);
            if (it == jobs_.end()) return false;
            it->second->cancel_requested = true;
            if (it->second->status == "downloading" || it->second->status == "queued") {
                it->second->status = "cancelled";
                it->second->updated_at_ms = now_ms();
                target_pid = it->second->pid;
            }
            save_jobs_locked();
        }
        if (target_pid > 0) ::kill(target_pid, SIGTERM);
        return true;
    }

    std::string jobs_json(const std::string& models_dir = "/models") const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "{\"disk\":" << disk_space_json(models_dir) << ",\"jobs\":[";
        bool first = true;
        for (auto it = order_.rbegin(); it != order_.rend(); ++it) {
            auto ji = jobs_.find(*it);
            if (ji == jobs_.end()) continue;
            const auto& j = *ji->second;
            if (!first) o << ",";
            first = false;
            o << "{\"id\":\"" << json_escape(j.id)
              << "\",\"repo_id\":\"" << json_escape(j.repo_id)
              << "\",\"filename\":\"" << json_escape(j.filename)
              << "\",\"dest_path\":\"" << json_escape(j.dest_path)
              << "\",\"status\":\"" << json_escape(j.status)
              << "\",\"error\":\"" << json_escape(j.error)
              << "\",\"bytes_downloaded\":" << j.bytes_downloaded
              << ",\"total_bytes\":" << j.total_bytes
              << ",\"speed_mbps\":" << std::round(j.speed_mbps * 100.0) / 100.0
              << ",\"pct\":" << std::round(j.pct * 10.0) / 10.0
              << ",\"auto_register\":" << (j.auto_register ? "true" : "false")
              << ",\"created_at_ms\":" << j.created_at_ms
              << ",\"updated_at_ms\":" << j.updated_at_ms << "}";
        }
        o << "]}";
        return o.str();
    }

    static bool is_sidecar_gguf(const std::string& filename) {
        std::string low = filename;
        for (char& c : low) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (low.find("mmproj") != std::string::npos || low.find("dflash") != std::string::npos ||
            low.find("mtp") != std::string::npos || low.find("engram") != std::string::npos) {
            return true;
        }
        size_t of_pos = low.rfind("-of-");
        if (of_pos != std::string::npos && of_pos >= 6) {
            std::string idx_str = low.substr(of_pos - 5, 5);
            if (idx_str != "00001" && std::all_of(idx_str.begin(), idx_str.end(), ::isdigit)) {
                return true;
            }
        }
        return false;
    }

    // Build a suggested ModelProfile for a newly pulled GGUF file (auto-pairing sibling mmproj / dflash / mtp!)
    static ModelProfile build_profile_for_pull(const PullJob& j) {
        ModelProfile p;
        std::filesystem::path fp(j.dest_path);
        std::string stem = fp.stem().string();
        std::string id;
        for (char c : stem) {
            if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-' || c == '.' || c == '_') id.push_back(c);
            else if (c >= 'A' && c <= 'Z') id.push_back(char(c - 'A' + 'a'));
            else id.push_back('-');
        }
        while (!id.empty() && id.front() == '-') id.erase(id.begin());
        if (id.empty()) id = "pulled-model";

        std::string arch = detect_gguf_arch_hint(j.repo_id + "/" + j.filename);
        // Probe repo root & parent folder for sibling mmproj / dflash / mtp sidecars
        std::string mmproj_path, dflash_path, mtp_path;
        std::error_code ec;
        std::vector<std::filesystem::path> search_dirs;
        if (!fp.parent_path().empty()) {
            search_dirs.push_back(fp.parent_path());
            if (!fp.parent_path().parent_path().empty()) {
                std::string par = fp.parent_path().filename().string();
                std::string lpar = par;
                for (char& c : lpar) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (par.rfind("UD-", 0) == 0 || par.rfind("Q", 0) == 0 ||
                    lpar.find("mxfp4") != std::string::npos || lpar.find("q4_") != std::string::npos ||
                    lpar.find("q3_") != std::string::npos || lpar.find("q5_") != std::string::npos ||
                    lpar.find("q6_") != std::string::npos || lpar.find("q8_") != std::string::npos ||
                    lpar.find("iq") != std::string::npos) {
                    search_dirs.push_back(fp.parent_path().parent_path());
                }
            }
        }
        for (const auto& d : search_dirs) {
            if (!std::filesystem::exists(d, ec) || !std::filesystem::is_directory(d, ec)) continue;
            for (const auto& ent : std::filesystem::directory_iterator(d, ec)) {
                if (!ent.is_regular_file(ec)) continue;
                std::string fn = ent.path().filename().string();
                std::string lf = fn;
                for (char& c : lf) c = char(std::tolower(static_cast<unsigned char>(c)));
                if (!lf.ends_with(".gguf")) continue;
                if (mmproj_path.empty() && lf.find("mmproj") != std::string::npos) mmproj_path = ent.path().string();
                if (dflash_path.empty() && lf.find("dflash") != std::string::npos) dflash_path = ent.path().string();
                if (mtp_path.empty() && lf.find("mtp") != std::string::npos) mtp_path = ent.path().string();
            }
        }

        p.id = id;
        p.display_name = j.repo_id + " (" + fp.filename().string() + ")";
        p.model_path = j.dest_path;
        p.mmproj_path = mmproj_path;
        p.mtp_path = mtp_path;
        double sz_gb = double(j.total_bytes > 0 ? j.total_bytes : j.bytes_downloaded) / (1024.0 * 1024.0 * 1024.0);
        p.estimated_ram_gb = std::max(4.0, std::round((sz_gb + 6.0) * 10.0) / 10.0);
        p.tier = (sz_gb > 40.0) ? "heavy" : (sz_gb > 12.0 ? "standard" : "light");
        p.exclusive_group = "chat-llm";
        p.context_length = (arch == "muse-glimmer" || arch == "nemochonk" || arch == "dory2") ? 131072 : 65536;
        p.cap_vision = !mmproj_path.empty();
        p.cap_tools = true;
        p.cap_reasoning = true;

        if (arch == "muse-glimmer") {
            p.estimated_ram_gb = std::max(24.0, std::round((sz_gb + 8.0) * 10.0) / 10.0);
            p.startup_timeout_s = 240;
            if (j.filename.find("1.5") != std::string::npos || j.repo_id.find("1.5") != std::string::npos) {
                p.aliases = {"muse-glimmer-1.5", "glimmer-1.5"};
            }
        } else if (arch == "nemochonk") {
            p.tier = "heavy";
            p.estimated_ram_gb = std::max(58.0, std::round((sz_gb + 12.0) * 10.0) / 10.0);
            p.compact_before_load = true;
            p.startup_timeout_s = 300;
            std::string low_name = j.repo_id + "/" + j.filename;
            for (char& c : low_name) c = char(std::tolower(static_cast<unsigned char>(c)));
            if (low_name.find("uncensored") != std::string::npos || low_name.find("abliterated") != std::string::npos) {
                p.aliases = {"mistral-5-nano-uncensored", "nemochonk-nano-uncensored"};
            } else {
                p.aliases = {"mistral-5-nano", "nemochonk-nano"};
            }
        } else if (arch == "dory2") {
            p.tier = "light";
            p.estimated_ram_gb = std::max(10.0, std::round((sz_gb + 8.0) * 10.0) / 10.0);
            p.startup_timeout_s = 120;
            p.aliases = {"dory2-4b", "dory-2.0-4b"};
        }

        if (arch == "qwen4exp" || arch == "muse-glimmer" || arch == "nemochonk" || arch == "dory2") {
            p.runner = "helios";
            if (arch == "muse-glimmer" && !dflash_path.empty()) p.dflash_dir = dflash_path;
            if (arch == "nemochonk") p.quant_profile = "q4";
        } else {
            p.runner = "command";
            p.command = build_llama_server_command(j.dest_path, arch, mmproj_path, dflash_path, mtp_path, p.context_length);
        }
        return p;
    }

private:
    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch()).count();
    }

    std::string run_capture(const std::vector<std::string>& args) const {
        if (test_exec_override) return test_exec_override(args);
        if (args.empty()) return {};
        int pfd[2];
        if (::pipe(pfd) != 0) return {};
        pid_t pid = ::fork();
        if (pid < 0) { ::close(pfd[0]); ::close(pfd[1]); return {}; }
        if (pid == 0) {
            ::dup2(pfd[1], STDOUT_FILENO);
            int devnull = ::open("/dev/null", O_WRONLY);
            if (devnull >= 0) { ::dup2(devnull, STDERR_FILENO); ::close(devnull); }
            ::close(pfd[0]); ::close(pfd[1]);
            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
            argv.push_back(nullptr);
            ::execvp(argv[0], argv.data());
            ::_exit(127);
        }
        ::close(pfd[1]);
        std::string out;
        char buf[8192];
        ssize_t n;
        while ((n = ::read(pfd[0], buf, sizeof(buf))) > 0 && out.size() < (8ULL << 20)) {
            out.append(buf, size_t(n));
        }
        ::close(pfd[0]);
        int st = 0;
        ::waitpid(pid, &st, 0);
        if (!WIFEXITED(st) || WEXITSTATUS(st) != 0) return {};
        return out;
    }

    void run_pull_worker(std::shared_ptr<PullJob> job, const std::string& hf_token) {
        std::string part_path = job->dest_path + ".part";
        std::vector<std::string> args = {
            "curl", "-fSL", "-C", "-", "--retry", "3", "--connect-timeout", "15",
            "-o", part_path
        };
        if (!hf_token.empty()) {
            args.push_back("-H");
            args.push_back("Authorization: Bearer " + hf_token);
        }
        args.push_back(job->url);

        pid_t pid = ::fork();
        if (pid < 0) {
            std::lock_guard<std::mutex> lk(mu_);
            job->status = "error";
            job->error = "fork() failed";
            job->updated_at_ms = now_ms();
            return;
        }
        if (pid == 0) {
            int devnull = ::open("/dev/null", O_RDWR);
            if (devnull >= 0) {
                ::dup2(devnull, STDIN_FILENO);
                ::dup2(devnull, STDOUT_FILENO);
                ::dup2(devnull, STDERR_FILENO);
                ::close(devnull);
            }
            std::vector<char*> argv;
            argv.reserve(args.size() + 1);
            for (const auto& s : args) argv.push_back(const_cast<char*>(s.c_str()));
            argv.push_back(nullptr);
            ::execvp(argv[0], argv.data());
            ::_exit(127);
        }
        {
            std::lock_guard<std::mutex> lk(mu_);
            job->pid = pid;
        }

        uint64_t prev_bytes = 0;
        auto prev_tp = std::chrono::steady_clock::now();
        int status = 0;
        while (true) {
            pid_t w = ::waitpid(pid, &status, WNOHANG);
            struct stat st{};
            uint64_t cur_bytes = (::stat(part_path.c_str(), &st) == 0) ? uint64_t(st.st_size) : 0;
            auto now_tp = std::chrono::steady_clock::now();
            double dt_s = std::chrono::duration<double>(now_tp - prev_tp).count();
            {
                std::lock_guard<std::mutex> lk(mu_);
                job->bytes_downloaded = cur_bytes;
                if (dt_s >= 0.25) {
                    double mb = double(cur_bytes >= prev_bytes ? (cur_bytes - prev_bytes) : 0) / (1024.0 * 1024.0);
                    job->speed_mbps = mb / dt_s;
                    prev_bytes = cur_bytes;
                    prev_tp = now_tp;
                }
                if (job->total_bytes > 0) {
                    job->pct = std::min(99.9, 100.0 * double(cur_bytes) / double(job->total_bytes));
                }
                job->updated_at_ms = now_ms();
            }
            if (w == pid || w < 0) break;
            if (stop_flag_.load()) { ::kill(pid, SIGTERM); break; }
            std::this_thread::sleep_for(std::chrono::milliseconds(250));
        }

        bool ok = (WIFEXITED(status) && WEXITSTATUS(status) == 0);
        bool fire_cb = false;
        PullJob snap;
        {
            std::lock_guard<std::mutex> lk(mu_);
            job->pid = -1;
            if (job->cancel_requested || stop_flag_.load()) {
                job->status = "cancelled";
            } else if (!ok) {
                job->status = "error";
                job->error = "curl exited with code " + std::to_string(WIFEXITED(status) ? WEXITSTATUS(status) : -1);
            } else {
                std::error_code ec;
                std::filesystem::rename(part_path, job->dest_path, ec);
                if (ec) {
                    job->status = "error";
                    job->error = "Rename failed: " + ec.message();
                } else {
                    struct stat st{};
                    if (::stat(job->dest_path.c_str(), &st) == 0) {
                        job->bytes_downloaded = uint64_t(st.st_size);
                        if (job->total_bytes == 0) job->total_bytes = job->bytes_downloaded;
                    }
                    job->pct = 100.0;
                    job->speed_mbps = 0.0;
                    job->status = "completed";
                    fire_cb = job->auto_register;
                    snap = *job;
                }
            }
            job->updated_at_ms = now_ms();
            save_jobs_locked();
        }
        if (fire_cb && on_completed) on_completed(snap);
    }

    void save_jobs_locked() const {
        if (store_path_.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(store_path_).parent_path(), ec);
        std::string tmp = store_path_ + ".tmp";
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return;
        ofs << "{\"jobs\":[";
        bool first = true;
        for (const auto& id : order_) {
            auto ji = jobs_.find(id);
            if (ji == jobs_.end()) continue;
            const auto& j = *ji->second;
            if (!first) ofs << ",";
            first = false;
            ofs << "{\"id\":\"" << json_escape(j.id)
                << "\",\"repo_id\":\"" << json_escape(j.repo_id)
                << "\",\"filename\":\"" << json_escape(j.filename)
                << "\",\"dest_path\":\"" << json_escape(j.dest_path)
                << "\",\"status\":\"" << json_escape(j.status)
                << "\",\"error\":\"" << json_escape(j.error)
                << "\",\"bytes_downloaded\":" << j.bytes_downloaded
                << ",\"total_bytes\":" << j.total_bytes
                << ",\"pct\":" << j.pct
                << ",\"auto_register\":" << (j.auto_register ? "true" : "false")
                << ",\"created_at_ms\":" << j.created_at_ms
                << ",\"updated_at_ms\":" << j.updated_at_ms << "}";
        }
        ofs << "]}";
        ofs.close();
        std::filesystem::rename(tmp, store_path_, ec);
    }

    void load_jobs_locked() {
        if (store_path_.empty()) return;
        std::ifstream ifs(store_path_);
        if (!ifs) return;
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (raw.empty()) return;
        JsonParser jp{raw, 0};
        JsonVal root = jp.parse();
        if (root.type != JsonVal::J_OBJ || !root.has("jobs") || root.at("jobs").type != JsonVal::J_ARR) return;
        for (const auto& item : root.at("jobs").arr) {
            if (item.type != JsonVal::J_OBJ || !item.has("id") || item.at("id").type != JsonVal::J_STR) continue;
            auto j = std::make_shared<PullJob>();
            j->id = item.at("id").str;
            if (item.has("repo_id") && item.at("repo_id").type == JsonVal::J_STR) j->repo_id = item.at("repo_id").str;
            if (item.has("filename") && item.at("filename").type == JsonVal::J_STR) j->filename = item.at("filename").str;
            if (item.has("dest_path") && item.at("dest_path").type == JsonVal::J_STR) j->dest_path = item.at("dest_path").str;
            if (item.has("status") && item.at("status").type == JsonVal::J_STR) j->status = item.at("status").str;
            if (item.has("error") && item.at("error").type == JsonVal::J_STR) j->error = item.at("error").str;
            if (item.has("bytes_downloaded") && item.at("bytes_downloaded").type == JsonVal::J_NUM) j->bytes_downloaded = uint64_t(std::max(0.0, item.at("bytes_downloaded").num));
            if (item.has("total_bytes") && item.at("total_bytes").type == JsonVal::J_NUM) j->total_bytes = uint64_t(std::max(0.0, item.at("total_bytes").num));
            if (item.has("pct") && item.at("pct").type == JsonVal::J_NUM) j->pct = item.at("pct").num;
            if (item.has("auto_register") && item.at("auto_register").type == JsonVal::J_BOOL) j->auto_register = item.at("auto_register").b;
            if (item.has("created_at_ms") && item.at("created_at_ms").type == JsonVal::J_NUM) j->created_at_ms = int64_t(item.at("created_at_ms").num);
            if (item.has("updated_at_ms") && item.at("updated_at_ms").type == JsonVal::J_NUM) j->updated_at_ms = int64_t(item.at("updated_at_ms").num);
            if (j->status == "downloading" || j->status == "queued") {
                j->status = "cancelled";
                j->error = "Interrupted by server restart (re-pull to resume from .part)";
            }
            jobs_[j->id] = j;
            order_.push_back(j->id);
        }
    }

    mutable std::mutex mu_;
    std::string store_path_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> seq_{0};
    std::unordered_map<std::string, std::shared_ptr<PullJob>> jobs_;
    std::deque<std::string> order_;
};

} // namespace halo
