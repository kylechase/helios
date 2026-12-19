#pragma once
// ============================================================================
// Helios OpenAI-Compatible Files (/v1/files) & Idle-Priority Batch API (/v1/batches)
// - Stores JSONL batch inputs & outputs cleanly under <data_dir>/files/
// - Executes batch items sequentially at priority="low" (0) so interactive traffic wins
// - Supports create, list, retrieve, cancel, and output/error file downloads
// ============================================================================

#include "http_proxy.hpp"
#include "server.hpp"

#include <atomic>
#include <chrono>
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
#include <unordered_map>
#include <vector>

namespace halo {

struct StoredFileRecord {
    std::string id;
    std::string filename;
    std::string purpose = "batch";
    std::string disk_path;
    uint64_t    bytes = 0;
    int64_t     created_at = 0;
};

struct BatchJobRecord {
    std::string id;
    std::string endpoint = "/v1/chat/completions";
    std::string input_file_id;
    std::string output_file_id;
    std::string error_file_id;
    std::string completion_window = "24h";
    std::string status = "validating"; // validating, in_progress, completed, cancelling, cancelled, failed
    std::string error_message;
    int64_t     created_at = 0;
    int64_t     completed_at = 0;
    int         total_reqs = 0;
    int         completed_reqs = 0;
    int         failed_reqs = 0;
    std::shared_ptr<std::atomic<bool>> cancel_flag;
};

class BatchManager {
public:
    // Local HTTP target (default 127.0.0.1:8080) or injected executor for unit tests
    std::string local_host = "127.0.0.1";
    int         local_port = 8080;

    // Executor: (endpoint_path, body_json) -> (http_status, response_body_json)
    using ItemExecutor = std::function<std::pair<int, std::string>(const std::string& path, const std::string& body)>;
    ItemExecutor custom_executor;

    BatchManager() = default;
    ~BatchManager() { shutdown(); }

    void init(const std::string& data_dir, int port = 8080) {
        std::lock_guard<std::mutex> lk(mu_);
        files_dir_ = (data_dir.empty() ? "." : data_dir) + "/files";
        batches_path_ = (data_dir.empty() ? "." : data_dir) + "/batches.json";
        local_port = port > 0 ? port : 8080;
        std::error_code ec;
        std::filesystem::create_directories(files_dir_, ec);
        load_existing_files_locked();
        load_batches_locked();
    }

    void shutdown() {
        stop_flag_.store(true);
        std::lock_guard<std::mutex> lk(mu_);
        for (auto& kv : batches_) {
            if (kv.second->cancel_flag) kv.second->cancel_flag->store(true);
        }
    }

    // --- Files API ---
    StoredFileRecord store_file(const std::string& filename, const std::string& purpose, const std::string& content) {
        StoredFileRecord rec;
        rec.id = "file-" + std::to_string(now_ms()) + "-" + std::to_string(++file_seq_);
        rec.filename = filename.empty() ? (rec.id + ".jsonl") : filename;
        rec.purpose = purpose.empty() ? "batch" : purpose;
        rec.bytes = uint64_t(content.size());
        rec.created_at = int64_t(std::time(nullptr));
        {
            std::lock_guard<std::mutex> lk(mu_);
            if (files_dir_.empty()) files_dir_ = "./.helios/files";
            std::error_code ec;
            std::filesystem::create_directories(files_dir_, ec);
            rec.disk_path = files_dir_ + "/" + rec.id + ".dat";
            {
                std::ofstream ofs(rec.disk_path, std::ios::binary | std::ios::trunc);
                ofs.write(content.data(), std::streamsize(content.size()));
            }
            {
                std::ofstream mfs(files_dir_ + "/" + rec.id + ".meta", std::ios::trunc);
                mfs << file_to_json(rec);
            }
            files_[rec.id] = rec;
            file_order_.push_back(rec.id);
        }
        return rec;
    }

    bool get_file(const std::string& id, StoredFileRecord& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = files_.find(id);
        if (it == files_.end()) return false;
        out = it->second;
        return true;
    }

    bool read_file_content(const std::string& id, std::string& out) const {
        StoredFileRecord rec;
        if (!get_file(id, rec)) return false;
        std::ifstream ifs(rec.disk_path, std::ios::binary);
        if (!ifs) return false;
        out.assign((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        return true;
    }

    bool delete_file(const std::string& id) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = files_.find(id);
        if (it == files_.end()) return false;
        std::error_code ec;
        std::filesystem::remove(it->second.disk_path, ec);
        std::filesystem::remove(files_dir_ + "/" + id + ".meta", ec);
        files_.erase(it);
        return true;
    }

    static std::string file_to_json(const StoredFileRecord& f) {
        std::ostringstream o;
        o << "{\"id\":\"" << json_escape(f.id)
          << "\",\"object\":\"file\",\"bytes\":" << f.bytes
          << ",\"created_at\":" << f.created_at
          << ",\"filename\":\"" << json_escape(f.filename)
          << "\",\"purpose\":\"" << json_escape(f.purpose)
          << "\",\"status\":\"processed\"}";
        return o.str();
    }

    std::string list_files_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "{\"object\":\"list\",\"data\":[";
        bool first = true;
        for (auto it = file_order_.rbegin(); it != file_order_.rend(); ++it) {
            auto fi = files_.find(*it);
            if (fi == files_.end()) continue;
            if (!first) o << ",";
            first = false;
            o << file_to_json(fi->second);
        }
        o << "]}";
        return o.str();
    }

    // --- Batches API ---
    std::shared_ptr<BatchJobRecord> create_batch(const std::string& input_file_id,
                                                 const std::string& endpoint,
                                                 const std::string& completion_window,
                                                 const std::string& auth_header,
                                                 std::string& err_out) {
        std::string content;
        if (!read_file_content(input_file_id, content)) {
            err_out = "Input file not found: " + input_file_id;
            return nullptr;
        }
        std::vector<std::string> lines;
        std::istringstream iss(content);
        std::string line;
        while (std::getline(iss, line)) {
            std::string t = trim_ws(line);
            if (!t.empty()) lines.push_back(std::move(t));
        }
        if (lines.empty()) {
            err_out = "Input JSONL file contains no requests";
            return nullptr;
        }

        auto job = std::make_shared<BatchJobRecord>();
        job->id = "batch_" + std::to_string(now_ms()) + "_" + std::to_string(++batch_seq_);
        job->endpoint = endpoint.empty() ? "/v1/chat/completions" : endpoint;
        job->input_file_id = input_file_id;
        job->completion_window = completion_window.empty() ? "24h" : completion_window;
        job->status = "in_progress";
        job->created_at = int64_t(std::time(nullptr));
        job->total_reqs = int(lines.size());
        job->cancel_flag = std::make_shared<std::atomic<bool>>(false);

        {
            std::lock_guard<std::mutex> lk(mu_);
            batches_[job->id] = job;
            batch_order_.push_back(job->id);
            save_batches_locked();
        }

        std::thread([this, job, lines = std::move(lines), auth_header]() {
            run_batch_worker(job, lines, auth_header);
        }).detach();
        return job;
    }

    bool get_batch_json(const std::string& id, std::string& out) const {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = batches_.find(id);
        if (it == batches_.end()) return false;
        out = batch_to_json(*it->second);
        return true;
    }

    bool cancel_batch(const std::string& id, std::string& out_json) {
        std::lock_guard<std::mutex> lk(mu_);
        auto it = batches_.find(id);
        if (it == batches_.end()) return false;
        if (it->second->cancel_flag) it->second->cancel_flag->store(true);
        if (it->second->status == "in_progress" || it->second->status == "validating") {
            it->second->status = "cancelling";
        }
        save_batches_locked();
        out_json = batch_to_json(*it->second);
        return true;
    }

    std::string list_batches_json() const {
        std::lock_guard<std::mutex> lk(mu_);
        std::ostringstream o;
        o << "{\"object\":\"list\",\"data\":[";
        bool first = true;
        for (auto it = batch_order_.rbegin(); it != batch_order_.rend(); ++it) {
            auto bi = batches_.find(*it);
            if (bi == batches_.end()) continue;
            if (!first) o << ",";
            first = false;
            o << batch_to_json(*bi->second);
        }
        o << "]}";
        return o.str();
    }

    static std::string batch_to_json(const BatchJobRecord& b) {
        std::ostringstream o;
        o << "{\"id\":\"" << json_escape(b.id)
          << "\",\"object\":\"batch\",\"endpoint\":\"" << json_escape(b.endpoint)
          << "\",\"input_file_id\":\"" << json_escape(b.input_file_id) << "\"";
        if (!b.output_file_id.empty()) o << ",\"output_file_id\":\"" << json_escape(b.output_file_id) << "\"";
        else o << ",\"output_file_id\":null";
        if (!b.error_file_id.empty()) o << ",\"error_file_id\":\"" << json_escape(b.error_file_id) << "\"";
        else o << ",\"error_file_id\":null";
        o << ",\"completion_window\":\"" << json_escape(b.completion_window)
          << "\",\"status\":\"" << json_escape(b.status)
          << "\",\"created_at\":" << b.created_at;
        if (b.completed_at > 0) o << ",\"completed_at\":" << b.completed_at;
        o << ",\"request_counts\":{\"total\":" << b.total_reqs
          << ",\"completed\":" << b.completed_reqs
          << ",\"failed\":" << b.failed_reqs << "}}";
        return o.str();
    }

private:
    static int64_t now_ms() {
        return std::chrono::duration_cast<std::chrono::milliseconds>(
                   std::chrono::system_clock::now().time_since_epoch()).count();
    }

    void load_existing_files_locked() {
        std::error_code ec;
        if (!std::filesystem::exists(files_dir_, ec)) return;
        for (const auto& ent : std::filesystem::directory_iterator(files_dir_, ec)) {
            if (!ent.is_regular_file() || ent.path().extension() != ".meta") continue;
            std::ifstream ifs(ent.path());
            if (!ifs) continue;
            std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
            JsonParser jp{raw, 0};
            JsonVal j = jp.parse();
            if (j.type != JsonVal::J_OBJ || !j.has("id")) continue;
            StoredFileRecord r;
            r.id = j.at("id").str;
            r.filename = j.has("filename") ? j.at("filename").str : (r.id + ".jsonl");
            r.purpose = j.has("purpose") ? j.at("purpose").str : "batch";
            r.bytes = j.has("bytes") ? uint64_t(std::max(0.0, j.at("bytes").num)) : 0;
            r.created_at = j.has("created_at") ? int64_t(j.at("created_at").num) : 0;
            r.disk_path = files_dir_ + "/" + r.id + ".dat";
            if (std::filesystem::exists(r.disk_path, ec)) {
                files_[r.id] = r;
                file_order_.push_back(r.id);
            }
        }
    }

    void run_batch_worker(std::shared_ptr<BatchJobRecord> job,
                          const std::vector<std::string>& lines,
                          const std::string& auth_header) {
        std::ostringstream out_lines;
        std::ostringstream err_lines;
        bool has_err_lines = false;
        int idx = 0;

        for (const auto& ln : lines) {
            if (stop_flag_.load() || (job->cancel_flag && job->cancel_flag->load())) {
                std::lock_guard<std::mutex> lk(mu_);
                job->status = "cancelled";
                job->completed_at = int64_t(std::time(nullptr));
                break;
            }
            ++idx;
            JsonParser jp{ln, 0};
            JsonVal item = jp.parse();
            std::string custom_id = (item.type == JsonVal::J_OBJ && item.has("custom_id") && item.at("custom_id").type == JsonVal::J_STR)
                                        ? item.at("custom_id").str : ("req-" + std::to_string(idx));
            std::string url = (item.type == JsonVal::J_OBJ && item.has("url") && item.at("url").type == JsonVal::J_STR && !item.at("url").str.empty())
                                  ? item.at("url").str : job->endpoint;
            std::string req_body;
            if (item.type == JsonVal::J_OBJ && item.has("body") && item.at("body").type == JsonVal::J_OBJ) {
                JsonVal bcopy = item.at("body");
                // Always run batch requests non-streaming at LOW priority so interactive users are never starved!
                JsonVal fbool; fbool.type = JsonVal::J_BOOL; fbool.b = false;
                bcopy.obj["stream"] = fbool;
                JsonVal pstr; pstr.type = JsonVal::J_STR; pstr.str = "low";
                bcopy.obj["priority"] = pstr;
                req_body = json_stringify(bcopy);
            } else {
                req_body = ln;
            }

            int status = 500;
            std::string resp_body;
            if (custom_executor) {
                auto r = custom_executor(url, req_body);
                status = r.first;
                resp_body = std::move(r.second);
            } else {
                // Execute against local Helios HTTP endpoint
                std::map<std::string, std::string> hdrs;
                hdrs["content-type"] = "application/json";
                if (!auth_header.empty()) hdrs["authorization"] = auth_header;
                std::string raw_resp;
                bool ok = http_proxy_consume(
                    -1, local_host, local_port, "POST", url, hdrs, req_body,
                    [&](const char* data, size_t len) -> bool {
                        if (raw_resp.size() < 16ULL * 1024ULL * 1024ULL) raw_resp.append(data, len);
                        return !(job->cancel_flag && job->cancel_flag->load());
                    }, 5000, 600000, [cf = job->cancel_flag]() { return cf && cf->load(); });
                if (ok) {
                    size_t sep = raw_resp.find("\r\n\r\n");
                    if (sep != std::string::npos) {
                        std::string h0 = raw_resp.substr(0, raw_resp.find("\r\n"));
                        size_t sp1 = h0.find(' ');
                        if (sp1 != std::string::npos) status = std::atoi(h0.c_str() + sp1 + 1);
                        resp_body = raw_resp.substr(sep + 4);
                    }
                }
            }

            bool item_ok = (status >= 200 && status < 300);
            bool valid_json = (!resp_body.empty() && (resp_body[0] == '{' || resp_body[0] == '['));
            std::string body_val = valid_json ? resp_body : ("{\"raw\":\"" + json_escape(resp_body) + "\"}");
            std::ostringstream row;
            row << "{\"id\":\"batch_req_" << idx << "\",\"custom_id\":\"" << json_escape(custom_id)
                << "\",\"response\":{\"status_code\":" << status << ",\"body\":" << body_val
                << "},\"error\":" << (item_ok ? "null" : ("{\"code\":\"http_" + std::to_string(status) + "\",\"message\":\"Request failed\"}")) << "}\n";
            if (item_ok) {
                out_lines << row.str();
                std::lock_guard<std::mutex> lk(mu_);
                job->completed_reqs++;
            } else {
                err_lines << row.str();
                has_err_lines = true;
                std::lock_guard<std::mutex> lk(mu_);
                job->failed_reqs++;
            }
        }

        std::string out_str = out_lines.str();
        std::string err_str = err_lines.str();
        std::string out_fid, err_fid;
        if (!out_str.empty()) {
            out_fid = store_file(job->id + "_output.jsonl", "batch_output", out_str).id;
        }
        if (has_err_lines && !err_str.empty()) {
            err_fid = store_file(job->id + "_errors.jsonl", "batch_output", err_str).id;
        }

        std::lock_guard<std::mutex> lk(mu_);
        job->output_file_id = out_fid;
        job->error_file_id = err_fid;
        if (job->status != "cancelled") {
            job->status = (job->completed_reqs == 0 && job->failed_reqs > 0) ? "failed" : "completed";
            job->completed_at = int64_t(std::time(nullptr));
        }
        save_batches_locked();
    }

    void save_batches_locked() const {
        if (batches_path_.empty()) return;
        std::error_code ec;
        std::filesystem::create_directories(std::filesystem::path(batches_path_).parent_path(), ec);
        std::string tmp = batches_path_ + ".tmp";
        std::ofstream ofs(tmp, std::ios::trunc);
        if (!ofs) return;
        ofs << "{\"batches\":[";
        bool first = true;
        for (const auto& id : batch_order_) {
            auto bi = batches_.find(id);
            if (bi == batches_.end()) continue;
            if (!first) ofs << ",";
            first = false;
            ofs << batch_to_json(*bi->second);
        }
        ofs << "]}";
        ofs.close();
        std::filesystem::rename(tmp, batches_path_, ec);
    }

    void load_batches_locked() {
        if (batches_path_.empty()) return;
        std::ifstream ifs(batches_path_);
        if (!ifs) return;
        std::string raw((std::istreambuf_iterator<char>(ifs)), std::istreambuf_iterator<char>());
        if (raw.empty()) return;
        JsonParser jp{raw, 0};
        JsonVal root = jp.parse();
        if (root.type != JsonVal::J_OBJ || !root.has("batches") || root.at("batches").type != JsonVal::J_ARR) return;
        for (const auto& j : root.at("batches").arr) {
            if (j.type != JsonVal::J_OBJ || !j.has("id") || j.at("id").type != JsonVal::J_STR) continue;
            auto job = std::make_shared<BatchJobRecord>();
            job->id = j.at("id").str;
            if (j.has("endpoint") && j.at("endpoint").type == JsonVal::J_STR) job->endpoint = j.at("endpoint").str;
            if (j.has("input_file_id") && j.at("input_file_id").type == JsonVal::J_STR) job->input_file_id = j.at("input_file_id").str;
            if (j.has("output_file_id") && j.at("output_file_id").type == JsonVal::J_STR) job->output_file_id = j.at("output_file_id").str;
            if (j.has("error_file_id") && j.at("error_file_id").type == JsonVal::J_STR) job->error_file_id = j.at("error_file_id").str;
            if (j.has("completion_window") && j.at("completion_window").type == JsonVal::J_STR) job->completion_window = j.at("completion_window").str;
            if (j.has("status") && j.at("status").type == JsonVal::J_STR) job->status = j.at("status").str;
            if (j.has("created_at") && j.at("created_at").type == JsonVal::J_NUM) job->created_at = int64_t(j.at("created_at").num);
            if (j.has("completed_at") && j.at("completed_at").type == JsonVal::J_NUM) job->completed_at = int64_t(j.at("completed_at").num);
            if (j.has("request_counts") && j.at("request_counts").type == JsonVal::J_OBJ) {
                const auto& rc = j.at("request_counts");
                if (rc.has("total") && rc.at("total").type == JsonVal::J_NUM) job->total_reqs = int(rc.at("total").num);
                if (rc.has("completed") && rc.at("completed").type == JsonVal::J_NUM) job->completed_reqs = int(rc.at("completed").num);
                if (rc.has("failed") && rc.at("failed").type == JsonVal::J_NUM) job->failed_reqs = int(rc.at("failed").num);
            }
            if (job->status == "in_progress" || job->status == "validating" || job->status == "cancelling") {
                job->status = "failed";
                job->error_message = "Interrupted by server restart";
            }
            job->cancel_flag = std::make_shared<std::atomic<bool>>(false);
            batches_[job->id] = job;
            batch_order_.push_back(job->id);
        }
    }

    mutable std::mutex mu_;
    std::string files_dir_;
    std::string batches_path_;
    std::atomic<bool> stop_flag_{false};
    std::atomic<uint64_t> file_seq_{0};
    std::atomic<uint64_t> batch_seq_{0};
    std::unordered_map<std::string, StoredFileRecord> files_;
    std::deque<std::string> file_order_;
    std::unordered_map<std::string, std::shared_ptr<BatchJobRecord>> batches_;
    std::deque<std::string> batch_order_;
};

} // namespace halo
