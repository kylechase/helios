#include <arpa/inet.h>
#include <netinet/in.h>
#include <sys/socket.h>
#include <unistd.h>

#include <atomic>
#include <cassert>
#include <chrono>
#include <cmath>
#include <csignal>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "server.hpp"
#include "ple_cache.hpp"
#include "moe_cache.hpp"
#include "prefix_disk_cache.hpp"
#include "speculative_policy.hpp"
#include "json_schema_constraint.hpp"
#include "paged_kv.hpp"
#include "sampling_utils.hpp"
#include "lora.hpp"
#include "dflash.hpp"
#include "log_ring.hpp"
#include "http_proxy.hpp"
#include "config_store.hpp"
#include "model_orchestrator.hpp"
#include "admin_api.hpp"

namespace fs = std::filesystem;

static void write_text(const fs::path& p, const std::string& s) {
    fs::create_directories(p.parent_path());
    std::ofstream f(p);
    assert(f.is_open());
    f << s;
}

static std::string http_exchange(int port, const std::string& method, const std::string& path,
                                 const std::string& body, const std::string& content_type = "application/json") {
    int fd = ::socket(AF_INET, SOCK_STREAM, 0);
    assert(fd >= 0);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    int rc = ::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr));
    assert(rc == 0);

    std::ostringstream req;
    req << method << " " << path << " HTTP/1.1\r\n"
        << "Host: 127.0.0.1\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body.size() << "\r\n"
        << "Connection: close\r\n\r\n"
        << body;
    std::string raw = req.str();
    ssize_t wr = ::send(fd, raw.data(), raw.size(), 0);
    assert(wr == ssize_t(raw.size()));

    std::string resp;
    char buf[4096];
    while (true) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n <= 0) break;
        resp.append(buf, size_t(n));
    }
    ::close(fd);
    return resp;
}

static void test_fabric_guard() {
    fs::path tmp = fs::temp_directory_path() / "helios_npu_test_sysfs";
    fs::remove_all(tmp);
    fs::path dev = tmp / "card1" / "device";

    const std::string fclk_locked =
        "0: 400Mhz \n"
        "1: 1000Mhz \n"
        "7: 2000Mhz *\n";
    write_text(dev / "power_dpm_force_performance_level", "manual\n");
    write_text(dev / "pp_dpm_fclk", fclk_locked);

    auto st1 = halo::npu::FabricGuard::inspect({tmp.string()});
    assert(st1.found);
    assert(st1.locked);
    assert(st1.active_level == 7 && st1.active_mhz == 2000);
    assert(st1.max_level == 7 && st1.max_mhz == 2000);

    // Unlocked case: auto + 1000Mhz active
    write_text(dev / "power_dpm_force_performance_level", "auto\n");
    write_text(dev / "pp_dpm_fclk", "0: 400Mhz \n1: 1000Mhz *\n7: 2000Mhz \n");
    auto st2 = halo::npu::FabricGuard::inspect({tmp.string()});
    assert(st2.found);
    assert(!st2.locked);
    assert(st2.active_level == 1 && st2.max_level == 7);

    // Auto-pin attempt writes "manual\n" and "7\n"
    auto st3 = halo::npu::FabricGuard::ensure_locked(true, {tmp.string()});
    (void)st3;
    std::string written_mode, written_fclk;
    assert(halo::npu::FabricGuard::read_file_text((dev / "power_dpm_force_performance_level").string(), written_mode));
    assert(halo::npu::FabricGuard::read_file_text((dev / "pp_dpm_fclk").string(), written_fclk));
    assert(halo::npu::FabricGuard::trim(written_mode) == "manual");
    assert(halo::npu::FabricGuard::trim(written_fclk) == "7");

    fs::remove_all(tmp);
    fprintf(stderr, "[PASS] test_fabric_guard\n");
}

static void test_model_config_parser() {
    assert(halo::npu::NpuManager::parse_model_list("").empty());
    assert(halo::npu::NpuManager::parse_model_list("none").empty());
    auto all = halo::npu::NpuManager::parse_model_list("all");
    assert(all.size() == 10);
    auto sub = halo::npu::NpuManager::parse_model_list(" qwen3-embedding-0.6b , decider-0.8b, qwen3-embedding-0.6b ");
    assert(sub.size() == 2);
    assert(sub[0] == "qwen3-embedding-0.6b");
    assert(sub[1] == "decider-0.8b");

    halo::npu::NpuManager bad;
    halo::npu::NpuConfig cfg;
    cfg.requested_models = {"nonexistent-model"};
    cfg.allow_without_hw = true;
    assert(!bad.init(cfg));
    fprintf(stderr, "[PASS] test_model_config_parser\n");
}

static void test_priority_preemption_scheduler() {
    halo::npu::NpuScheduler sched;
    sched.start();

    std::mutex log_mu;
    std::vector<std::string> log;
    std::atomic<bool> step0_started{false};
    std::atomic<bool> jobs_queued{false};

    int flux_step = 0;
    auto f_flux = sched.submit_stepped(halo::npu::NpuPriority::LOW_PREEMPTIBLE, "flux2", [&]() {
        int s = flux_step++;
        if (s == 0) {
            step0_started.store(true);
            while (!jobs_queued.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));
        }
        {
            std::lock_guard<std::mutex> lk(log_mu);
            log.push_back("flux-" + std::to_string(s));
        }
        return flux_step < 3;
    });

    while (!step0_started.load()) std::this_thread::sleep_for(std::chrono::milliseconds(1));

    // Queue NORMAL then HIGH while flux step 0 is running; HIGH must run before NORMAL, both before flux-1
    auto f_norm = sched.submit_once(halo::npu::NpuPriority::NORMAL, "qwen35", [&]() {
        std::lock_guard<std::mutex> lk(log_mu);
        log.push_back("normal-chat");
    });
    auto f_high = sched.submit_once(halo::npu::NpuPriority::HIGH, "decider", [&]() {
        std::lock_guard<std::mutex> lk(log_mu);
        log.push_back("high-decider");
    });
    jobs_queued.store(true);

    f_high.get();
    f_norm.get();
    f_flux.get();
    sched.stop();

    assert(log.size() == 5);
    assert(log[0] == "flux-0");
    assert(log[1] == "high-decider");
    assert(log[2] == "normal-chat");
    assert(log[3] == "flux-1");
    assert(log[4] == "flux-2");
    fprintf(stderr, "[PASS] test_priority_preemption_scheduler\n");
}

static void test_http_routing() {
    halo::npu::NpuManager mgr;
    halo::npu::NpuConfig cfg;
    cfg.requested_models = halo::npu::NpuManager::parse_model_list(
        "qwen3-embedding-0.6b,decider-0.8b,qwen3.5-2b,qwen3-asr-0.6b");
    cfg.allow_without_hw = true;
    cfg.require_fclk_lock = false;
    assert(mgr.init(cfg, {}, {}));

    std::atomic<int> gpu_calls{0};
    halo::OpenAIServer srv;
    srv.model_name = "helios";
    srv.npu = &mgr;
    srv.handler = [&](const halo::GenRequest&, std::function<void(const std::string&, const std::string&)>) {
        gpu_calls.fetch_add(1);
        halo::GenStats st;
        st.content = "gpu-ok";
        return st;
    };

    // Bind ephemeral port on loopback
    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(sfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    assert(::listen(sfd, 16) == 0);

    std::atomic<bool> stop_srv{false};
    std::thread srv_thr([&]() {
        while (!stop_srv.load()) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(sfd, &rfds);
            timeval tv{0, 50000};
            if (::select(sfd + 1, &rfds, nullptr, nullptr, &tv) > 0) {
                int cfd = ::accept(sfd, nullptr, nullptr);
                if (cfd >= 0) srv.handle_client(cfd);
            }
        }
        ::close(sfd);
    });

    auto r_health = http_exchange(port, "GET", "/health", "");
    assert(r_health.find("200 OK") != std::string::npos);
    assert(r_health.find("\"enabled\":true") != std::string::npos);
    assert(r_health.find("\"decider-0.8b\"") != std::string::npos);

    auto r_models = http_exchange(port, "GET", "/v1/models", "");
    assert(r_models.find("200 OK") != std::string::npos);
    assert(r_models.find("\"helios\"") != std::string::npos);
    assert(r_models.find("\"qwen3-embedding-0.6b\"") != std::string::npos);
    assert(r_models.find("\"flux2-klein-4b\"") == std::string::npos); // not enabled!

    // Enabled NPU endpoints return structured 501 Phase 0 response
    auto r_emb = http_exchange(port, "POST", "/v1/embeddings",
                               "{\"model\":\"qwen3-embedding-0.6b\",\"input\":\"hello\"}");
    assert(r_emb.find("501 Not Implemented") != std::string::npos);
    assert(r_emb.find("\"phase\":1") != std::string::npos);

    auto r_dec = http_exchange(port, "POST", "/v1/systemone",
                               "{\"model\":\"decider-0.8b\",\"state\":\"hi\",\"questions\":{}}");
    assert(r_dec.find("501 Not Implemented") != std::string::npos);
    assert(r_dec.find("\"phase\":2") != std::string::npos);

    // Multipart ASR model field extraction
    std::string mp = "--BOUND\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\nqwen3-asr-0.6b\r\n--BOUND--\r\n";
    auto r_asr = http_exchange(port, "POST", "/v1/audio/transcriptions", mp, "multipart/form-data; boundary=BOUND");
    assert(r_asr.find("501 Not Implemented") != std::string::npos);
    assert(r_asr.find("\"phase\":3") != std::string::npos);

    // Disabled NPU model returns 404 model_not_enabled
    auto r_img = http_exchange(port, "POST", "/v1/images/generations",
                               "{\"model\":\"flux2-klein-4b\",\"prompt\":\"a cat\"}");
    assert(r_img.find("404 Not Found") != std::string::npos);
    assert(r_img.find("model_not_enabled") != std::string::npos);

    // Chat completions: qwen3.5-2b routes to NPU; helios routes to GPU handler
    auto r_npu_chat = http_exchange(port, "POST", "/v1/chat/completions",
                                    "{\"model\":\"qwen3.5-2b\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    assert(r_npu_chat.find("501 Not Implemented") != std::string::npos);
    assert(gpu_calls.load() == 0);

    auto r_gpu_chat = http_exchange(port, "POST", "/v1/chat/completions",
                                    "{\"model\":\"helios\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    assert(r_gpu_chat.find("200 OK") != std::string::npos);
    assert(r_gpu_chat.find("gpu-ok") != std::string::npos);
    assert(gpu_calls.load() == 1);

    // Circuit breaker isolation: 3 consecutive NPU faults trip breaker -> NPU returns 503 while GPU stays 200 OK!
    mgr.record_npu_fault("simulated timeout 1");
    mgr.record_npu_fault("simulated timeout 2");
    assert(!mgr.device.breaker.is_open());
    mgr.record_npu_fault("simulated timeout 3");
    assert(mgr.device.breaker.is_open());

    auto r_tripped_npu = http_exchange(port, "POST", "/v1/embeddings",
                                       "{\"model\":\"qwen3-embedding-0.6b\",\"input\":\"hello\"}");
    assert(r_tripped_npu.find("503 Service Unavailable") != std::string::npos);
    assert(r_tripped_npu.find("npu_circuit_open") != std::string::npos);

    auto r_tripped_health = http_exchange(port, "GET", "/health", "");
    assert(r_tripped_health.find("\"circuit_open\":true") != std::string::npos);

    auto r_gpu_still_ok = http_exchange(port, "POST", "/v1/chat/completions",
                                        "{\"model\":\"helios\",\"messages\":[{\"role\":\"user\",\"content\":\"still alive?\"}]}");
    assert(r_gpu_still_ok.find("200 OK") != std::string::npos);
    assert(gpu_calls.load() == 2);

    mgr.device.breaker.reset();
    assert(!mgr.device.breaker.is_open());

    stop_srv.store(true);
    srv_thr.join();
    mgr.shutdown();
    fprintf(stderr, "[PASS] test_http_routing\n");
}

static std::unique_ptr<halo::npu::Qwen3NpuModel> make_tiny_qwen3(bool reranker) {
    auto m = std::make_unique<halo::npu::Qwen3NpuModel>();
    m->cfg.n_layers = 2;
    m->cfg.d_model = 32;
    m->cfg.n_q_heads = 4;
    m->cfg.n_kv_heads = 2;
    m->cfg.head_dim = 8;
    m->cfg.ffn_dim = 64;
    m->cfg.max_seq = 256;
    m->is_reranker = reranker;

    // Minimal byte-level vocab covering printable ASCII + special tokens + yes/no
    std::vector<std::string> vocab;
    std::vector<int32_t> ttypes;
    for (int b = 33; b <= 126; ++b) {
        vocab.push_back(std::string(1, char(b)));
        ttypes.push_back(1);
    }
    vocab.push_back("\xC4\xA0"); ttypes.push_back(1); // space byte in GPT-2 BPE
    vocab.push_back("\xC4\x8A"); ttypes.push_back(1); // newline byte
    vocab.push_back("<|endoftext|>"); ttypes.push_back(3);
    vocab.push_back("<|im_start|>");  ttypes.push_back(3);
    vocab.push_back("<|im_end|>");    ttypes.push_back(3);
    vocab.push_back("yes");           ttypes.push_back(1);
    vocab.push_back("no");            ttypes.push_back(1);
    m->tokenizer.init(vocab, {}, ttypes);
    m->cfg.vocab_size = int(vocab.size());
    m->id_yes = int32_t(vocab.size() - 2);
    m->id_no  = int32_t(vocab.size() - 1);

    auto det_val = [](size_t idx, float scale) -> uint16_t {
        uint64_t h = (idx * 6364136223846793005ULL + 1442695040888963407ULL) >> 33;
        float v = (float(int(h % 2001) - 1000) / 1000.0f) * scale;
        return halo::npu::fp32_to_bf16(v);
    };

    m->tok_embd.resize(size_t(m->cfg.vocab_size) * m->cfg.d_model);
    for (size_t i = 0; i < m->tok_embd.size(); ++i) m->tok_embd[i] = det_val(i + 7, 0.5f);
    m->output_norm.assign(size_t(m->cfg.d_model), 1.0f);

    m->layers.resize(size_t(m->cfg.n_layers));
    for (int l = 0; l < m->cfg.n_layers; ++l) {
        auto& lw = m->layers[size_t(l)];
        lw.attn_norm.assign(size_t(m->cfg.d_model), 1.0f);
        lw.ffn_norm.assign(size_t(m->cfg.d_model), 1.0f);
        lw.q_norm.assign(size_t(m->cfg.head_dim), 1.0f);
        lw.k_norm.assign(size_t(m->cfg.head_dim), 1.0f);
        auto fill_w = [&](std::vector<uint16_t>& w, int N, int K, size_t salt) {
            w.resize(size_t(N) * K);
            for (size_t i = 0; i < w.size(); ++i) w[i] = det_val(i + salt + size_t(l) * 997, 0.12f);
        };
        int Q = m->cfg.n_q_heads * m->cfg.head_dim;
        int KV = m->cfg.n_kv_heads * m->cfg.head_dim;
        fill_w(lw.wq, Q, m->cfg.d_model, 101);
        fill_w(lw.wk, KV, m->cfg.d_model, 202);
        fill_w(lw.wv, KV, m->cfg.d_model, 303);
        fill_w(lw.wo, m->cfg.d_model, Q, 404);
        fill_w(lw.wgate, m->cfg.ffn_dim, m->cfg.d_model, 505);
        fill_w(lw.wup,   m->cfg.ffn_dim, m->cfg.d_model, 606);
        fill_w(lw.wdown, m->cfg.d_model, m->cfg.ffn_dim, 707);
    }
    m->loaded = true;
    return m;
}

static void test_qwen3_embed_and_rerank() {
    halo::npu::NpuManager mgr;
    halo::npu::NpuConfig cfg;
    cfg.requested_models = {"qwen3-embedding-0.6b", "qwen3-reranker-0.6b"};
    cfg.allow_without_hw = true;
    cfg.require_fclk_lock = false;
    assert(mgr.init(cfg, {}, {}));
    mgr.embed_model = make_tiny_qwen3(false);
    mgr.rerank_model = make_tiny_qwen3(true);

    // 1. Direct OpenAI /v1/embeddings execution with MRL dimensions=16 + batch of 2 inputs
    auto re = halo::OpenAIServer::handle_npu_request(
        mgr, "POST", "/v1/embeddings",
        "{\"model\":\"qwen3-embedding-0.6b\",\"input\":[\"hello world\",\"different text\"],\"dimensions\":16}");
    assert(re.status == 200);
    halo::JsonParser jp1{re.body, 0};
    auto j1 = jp1.parse();
    assert(j1.at("object").str == "list");
    assert(j1.at("data").arr.size() == 2);
    const auto& v0 = j1.at("data").arr[0].at("embedding").arr;
    const auto& v1 = j1.at("data").arr[1].at("embedding").arr;
    assert(v0.size() == 16 && v1.size() == 16);
    double n0 = 0.0, n1 = 0.0, dot = 0.0;
    for (size_t i = 0; i < 16; ++i) {
        n0 += v0[i].num * v0[i].num;
        n1 += v1[i].num * v1[i].num;
        dot += v0[i].num * v1[i].num;
    }
    assert(std::abs(std::sqrt(n0) - 1.0) < 1e-4);
    assert(std::abs(std::sqrt(n1) - 1.0) < 1e-4);
    assert(dot < 0.9999); // distinct texts produce distinct embeddings

    // 2. Direct Cohere/Jina /v1/rerank execution with top_n=2 + return_documents=true
    auto rr = halo::OpenAIServer::handle_npu_request(
        mgr, "POST", "/v1/rerank",
        "{\"model\":\"qwen3-reranker-0.6b\",\"query\":\"strix halo npu\","
        "\"documents\":[\"doc A\",\"doc B\",\"doc C\"],\"top_n\":2,\"return_documents\":true}");
    assert(rr.status == 200);
    halo::JsonParser jp2{rr.body, 0};
    auto j2 = jp2.parse();
    assert(j2.at("results").arr.size() == 2);
    double s0 = j2.at("results").arr[0].at("relevance_score").num;
    double s1 = j2.at("results").arr[1].at("relevance_score").num;
    assert(s0 >= s1 && s0 >= 0.0 && s0 <= 1.0 && s1 >= 0.0 && s1 <= 1.0);
    assert(j2.at("results").arr[0].at("document").has("text"));

    mgr.shutdown();
    fprintf(stderr, "[PASS] test_qwen3_embed_and_rerank (norm=%.4f, cos=%.4f, top_rerank=%.4f)\n",
            std::sqrt(n0), dot, s0);
}

static void test_isolated_supervisor_recovery(const char* self_exe) {
    std::string sock = "/tmp/helios_npu_test_sup_" + std::to_string(int(getpid())) + ".sock";
    halo::npu::NpuSupervisor sup;
    bool ok = sup.start({self_exe, "--child-worker", sock}, {"qwen3-embedding-0.6b"}, sock);
    assert(ok);
    pid_t pid1 = sup.current_pid();
    assert(pid1 > 0);

    std::atomic<int> gpu_calls{0};
    halo::OpenAIServer srv;
    srv.model_name = "helios";
    srv.npu_sup = &sup;
    srv.handler = [&](const halo::GenRequest&, std::function<void(const std::string&, const std::string&)>) {
        gpu_calls.fetch_add(1);
        halo::GenStats st;
        st.content = "gpu-alive";
        return st;
    };

    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(sfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    assert(::listen(sfd, 16) == 0);

    std::atomic<bool> stop_srv{false};
    std::thread srv_thr([&]() {
        while (!stop_srv.load()) {
            fd_set rfds;
            FD_ZERO(&rfds);
            FD_SET(sfd, &rfds);
            timeval tv{0, 50000};
            if (::select(sfd + 1, &rfds, nullptr, nullptr, &tv) > 0) {
                int cfd = ::accept(sfd, nullptr, nullptr);
                if (cfd >= 0) srv.handle_client(cfd);
            }
        }
        ::close(sfd);
    });

    // 1. Verify isolated child serves real embeddings over Unix socket
    auto r1 = http_exchange(port, "POST", "/v1/embeddings",
                            "{\"model\":\"qwen3-embedding-0.6b\",\"input\":\"hello\",\"dimensions\":8}");
    assert(r1.find("200 OK") != std::string::npos);
    assert(r1.find("\"embedding\":[") != std::string::npos);

    // 2. Hard SIGKILL the NPU child (simulates fatal libxrt/driver crash!)
    ::kill(pid1, SIGKILL);

    // GPU server MUST stay 100% unaffected immediately
    auto rgpu = http_exchange(port, "POST", "/v1/chat/completions",
                              "{\"model\":\"helios\",\"messages\":[{\"role\":\"user\",\"content\":\"ping\"}]}");
    assert(rgpu.find("200 OK") != std::string::npos);
    assert(rgpu.find("gpu-alive") != std::string::npos);

    // 3. Wait for supervisor auto-restart (new PID) and verify /v1/embeddings self-healed!
    for (int i = 0; i < 60; ++i) {
        if (sup.restart_count.load() >= 1 && sup.is_ready()) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    assert(sup.restart_count.load() >= 1);
    assert(sup.current_pid() != pid1);

    auto r2 = http_exchange(port, "POST", "/v1/embeddings",
                            "{\"model\":\"qwen3-embedding-0.6b\",\"input\":\"recovered\",\"dimensions\":8}");
    assert(r2.find("200 OK") != std::string::npos);
    assert(r2.find("\"embedding\":[") != std::string::npos);

    stop_srv.store(true);
    srv_thr.join();
    sup.stop();
    fprintf(stderr, "[PASS] test_isolated_supervisor_recovery (old_pid=%d -> restarted=%d, gpu_calls=%d)\n",
            int(pid1), sup.restart_count.load(), gpu_calls.load());
}

static void test_per_model_ttl_and_lazy_unload() {
    bool ok = false;
    auto ttls = halo::npu::NpuManager::parse_ttl_spec(
        "default=5m,qwen3-embedding-0.6b=0,flux2-klein-4b=1s:lazy,qwen3-asr-0.6b=2h", &ok);
    assert(ok);
    assert(ttls["qwen3-embedding-0.6b"].ttl_sec == 0 && !ttls["qwen3-embedding-0.6b"].lazy);
    assert(ttls["qwen3-reranker-0.6b"].ttl_sec == 300 && !ttls["qwen3-reranker-0.6b"].lazy);
    assert(ttls["flux2-klein-4b"].ttl_sec == 1 && ttls["flux2-klein-4b"].lazy);
    assert(ttls["qwen3-asr-0.6b"].ttl_sec == 7200 && !ttls["qwen3-asr-0.6b"].lazy);

    // Live auto-unload test: pin embed (ttl=0) and set reranker ttl=1s, verify only reranker unloads!
    halo::npu::NpuManager mgr;
    halo::npu::NpuConfig cfg;
    cfg.requested_models = {"qwen3-embedding-0.6b", "qwen3-reranker-0.6b"};
    cfg.model_ttls = halo::npu::NpuManager::parse_ttl_spec("qwen3-embedding-0.6b=0,qwen3-reranker-0.6b=1s");
    cfg.ttl_poll_ms = 50;
    cfg.allow_without_hw = true;
    cfg.require_fclk_lock = false;
    assert(mgr.init(cfg, {}, {}));
    mgr.embed_model = make_tiny_qwen3(false);
    mgr.rerank_model = make_tiny_qwen3(true);
    mgr.touch_model("qwen3-embedding-0.6b");
    mgr.touch_model("qwen3-reranker-0.6b");
    assert(mgr.is_model_loaded("qwen3-embedding-0.6b"));
    assert(mgr.is_model_loaded("qwen3-reranker-0.6b"));

    // Wait up to 2s for 1s TTL reaper to unload reranker while keeping embed pinned
    for (int i = 0; i < 40; ++i) {
        if (!mgr.is_model_loaded("qwen3-reranker-0.6b")) break;
        std::this_thread::sleep_for(std::chrono::milliseconds(50));
    }
    assert(!mgr.is_model_loaded("qwen3-reranker-0.6b"));
    assert(mgr.is_model_loaded("qwen3-embedding-0.6b"));
    assert(mgr.unload_count == 1);

    std::string h = mgr.health_json_fragment();
    assert(h.find("\"model_states\":{") != std::string::npos);
    assert(h.find("\"qwen3-reranker-0.6b\":{\"loaded\":false,\"ttl_sec\":1") != std::string::npos);
    assert(h.find("\"qwen3-embedding-0.6b\":{\"loaded\":true,\"ttl_sec\":0") != std::string::npos);
    mgr.shutdown();
    fprintf(stderr, "[PASS] test_per_model_ttl_and_lazy_unload\n");
}

static void test_safetensors_roundtrip() {
    std::string path = "/tmp/halo_test_st_" + std::to_string(::getpid()) + ".safetensors";
    std::string hdr = "{\"w_f32\":{\"dtype\":\"F32\",\"shape\":[2,2],\"data_offsets\":[0,16]},"
                      "\"w_bf16\":{\"dtype\":\"BF16\",\"shape\":[2],\"data_offsets\":[16,20]}}";
    uint64_t hlen = hdr.size();
    float fvals[4] = {1.5f, -2.25f, 0.5f, 4.0f};
    uint16_t bvals[2] = {halo::npu::f32_to_bf16_rtne(3.5f), halo::npu::f32_to_bf16_rtne(-1.25f)};
    {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(&hlen), 8);
        ofs.write(hdr.data(), std::streamsize(hdr.size()));
        ofs.write(reinterpret_cast<const char*>(fvals), sizeof(fvals));
        ofs.write(reinterpret_cast<const char*>(bvals), sizeof(bvals));
    }
    halo::npu::SafetensorsArchive ar;
    assert(ar.load_path(path));
    std::vector<float> rf, rb;
    assert(ar.read_f32("w_f32", rf) && rf.size() == 4);
    assert(std::fabs(rf[1] - (-2.25f)) < 1e-6f);
    assert(ar.read_f32("w_bf16", rb) && rb.size() == 2);
    assert(std::fabs(rb[0] - 3.5f) < 1e-2f && std::fabs(rb[1] - (-1.25f)) < 1e-2f);
    ::unlink(path.c_str());
    fprintf(stderr, "[PASS] test_safetensors_roundtrip\n");
}

static void test_asr_wav_and_mel() {
    assert(halo::npu::Qwen3AsrNpuModel::feat_extract_out_len(100) == 13);
    assert(halo::npu::Qwen3AsrNpuModel::feat_extract_out_len(1100) == 143);

    // Build synthetic 0.5s 44.1 kHz stereo 16-bit PCM WAV with 440 Hz tone
    const uint32_t sr = 44100, n_frames = sr / 2;
    const uint16_t ch = 2, bits = 16;
    const uint32_t data_bytes = n_frames * ch * (bits / 8);
    std::vector<uint8_t> wav(44 + data_bytes, 0);
    auto put32 = [&](size_t o, uint32_t v) { std::memcpy(wav.data() + o, &v, 4); };
    auto put16 = [&](size_t o, uint16_t v) { std::memcpy(wav.data() + o, &v, 2); };
    std::memcpy(wav.data() + 0, "RIFF", 4); put32(4, 36 + data_bytes);
    std::memcpy(wav.data() + 8, "WAVEfmt ", 8); put32(16, 16);
    put16(20, 1); put16(22, ch); put32(24, sr); put32(28, sr * ch * 2);
    put16(32, ch * 2); put16(34, bits);
    std::memcpy(wav.data() + 36, "data", 4); put32(40, data_bytes);
    for (uint32_t i = 0; i < n_frames; ++i) {
        int16_t s = int16_t(12000.0 * std::sin(2.0 * 3.141592653589793 * 440.0 * i / sr));
        std::memcpy(wav.data() + 44 + i * 4 + 0, &s, 2);
        std::memcpy(wav.data() + 44 + i * 4 + 2, &s, 2);
    }

    std::vector<float> pcm16k;
    double dur = 0.0;
    std::string err;
    assert(halo::npu::Qwen3AsrNpuModel::decode_wav_16k(wav.data(), wav.size(), pcm16k, dur, err));
    assert(std::fabs(dur - 0.5) < 0.01);
    assert(pcm16k.size() >= 7990 && pcm16k.size() <= 8010);

    halo::npu::Qwen3AsrNpuModel asr;
    asr.init_tables();
    std::vector<float> mel;
    int T_mel = asr.compute_mel_spectrogram(pcm16k.data(), int(pcm16k.size()), mel);
    assert(T_mel == 50 && mel.size() == size_t(128 * T_mel));
    for (float v : mel) assert(std::isfinite(v));
    fprintf(stderr, "[PASS] test_asr_wav_and_mel (44.1kHz stereo -> %zu @16kHz, mel=128x%d)\n", pcm16k.size(), T_mel);
}

static void test_flux2_png_and_schedule() {
    std::vector<uint8_t> rgb(32 * 32 * 3);
    for (int y = 0; y < 32; ++y) {
        for (int x = 0; x < 32; ++x) {
            rgb[(y * 32 + x) * 3 + 0] = uint8_t(x * 8);
            rgb[(y * 32 + x) * 3 + 1] = uint8_t(y * 8);
            rgb[(y * 32 + x) * 3 + 2] = 128;
        }
    }
    auto png = halo::npu::Flux2KleinNpuModel::encode_png_rgb(rgb.data(), 32, 32);
    const uint8_t sig[8] = {137, 80, 78, 71, 13, 10, 26, 10};
    assert(png.size() > 64 && std::memcmp(png.data(), sig, 8) == 0);
    std::string b64 = halo::npu::Flux2KleinNpuModel::base64_encode(png.data(), png.size());
    assert(!b64.empty() && b64.size() % 4 == 0);

    halo::npu::Flux2KleinNpuModel fm;
    halo::npu::Flux2KleinNpuModel::GenState st;
    fm.prepare_gen_state(st, "test", 512, 512, 4, 1, 42);
    assert(st.sigmas.size() == 5);
    assert(std::fabs(st.sigmas[0] - 1.0f) < 1e-5f && st.sigmas[4] == 0.0f);
    for (size_t i = 0; i + 1 < st.sigmas.size(); ++i) assert(st.sigmas[i] > st.sigmas[i + 1]);
    fprintf(stderr, "[PASS] test_flux2_png_and_schedule (png=%zuB, b64=%zuB)\n", png.size(), b64.size());
}

static void test_atb_bfp16ebs8_pack_and_gemm() {
    // Test packing non-aligned [N=140, K=300] BF16 weights into 256x256? No, tile_dim=1024 (e.g. N=300, K=1200 -> 2 K-tiles!)
    // Verify multi-K accumulation (accum=false then accum=true) + M=15 (non-multiple of 4) vs exact FP32!
    const int M = 15, K = 1152, N = 300, T = 1024;
    std::vector<float> A(size_t(M) * K);
    std::vector<uint16_t> W_nk(size_t(N) * K);
    std::vector<float> W_f32(size_t(N) * K);
    for (size_t i = 0; i < A.size(); ++i) {
        A[i] = float(int((i * 2654435761u) % 2001) - 1000) * 0.001f;
    }
    for (size_t i = 0; i < W_nk.size(); ++i) {
        float v = float(int(((i + 31) * 2246822519u) % 2001) - 1000) * 0.001f;
        W_nk[i] = halo::npu::fp32_to_bf16(v);
        W_f32[i] = halo::npu::bf16_to_fp32(W_nk[i]);
    }
    // Pack 2 K-tiles (ki=0: k=0..1023, ki=1: k=1024..1151 padded to 1024)
    std::vector<uint8_t> b0(size_t(T) * T * 9u / 8u);
    std::vector<uint8_t> b1(size_t(T) * T * 9u / 8u);
    halo::npu::pack_bfp16ebs8_atb_tile(W_nk.data(), N, K, 0, 0, T, b0.data());
    halo::npu::pack_bfp16ebs8_atb_tile(W_nk.data(), N, K, 0, T, T, b1.data());

    std::vector<float> C(size_t(M) * N, -999.0f);
    std::vector<uint16_t> A_bf(size_t(M) * T, 0);

    // K-tile 0 (accum = false)
    for (int m = 0; m < M; ++m) halo::npu::fp32_to_bf16_vec(A.data() + size_t(m) * K, A_bf.data() + size_t(m) * T, T);
    halo::npu::AtbCpuTileTask t0{b0.data(), C.data(), N, 0, N};
    halo::npu::gemm_cpu_bfp16_atb_tasks(A_bf.data(), M, T, &t0, 1, false);

    // K-tile 1 (accum = true, k_valid = 128)
    std::fill(A_bf.begin(), A_bf.end(), 0);
    for (int m = 0; m < M; ++m) halo::npu::fp32_to_bf16_vec(A.data() + size_t(m) * K + T, A_bf.data() + size_t(m) * T, K - T);
    halo::npu::AtbCpuTileTask t1{b1.data(), C.data(), N, 0, N};
    halo::npu::gemm_cpu_bfp16_atb_tasks(A_bf.data(), M, T, &t1, 1, true);

    double dot = 0.0, na = 0.0, nb = 0.0;
    for (int m = 0; m < M; ++m) {
        for (int n = 0; n < N; ++n) {
            double ref = 0.0;
            for (int k = 0; k < K; ++k) ref += double(A[size_t(m) * K + k]) * double(W_f32[size_t(n) * K + k]);
            double got = double(C[size_t(m) * N + n]);
            dot += ref * got; na += ref * ref; nb += got * got;
        }
    }
    double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
    assert(cos_sim > 0.9998);
    fprintf(stderr, "[PASS] test_atb_bfp16ebs8_pack_and_gemm (M=%d K=%d N=%d cos=%.6f)\n", M, K, N, cos_sim);
}

static void test_attn_head_bf16_128() {
    constexpr int HD = 128;
    const int kv_base = 7, q_len = 19, kv_len = kv_base + q_len;
    const float scale = 1.0f / std::sqrt(float(HD));
    std::vector<float> Q(size_t(q_len) * HD), K(size_t(kv_len) * HD), V(size_t(kv_len) * HD);
    for (size_t i = 0; i < Q.size(); ++i) Q[i] = float(int((i * 1103515245u + 12345u) % 2001) - 1000) * 0.002f;
    for (size_t i = 0; i < K.size(); ++i) K[i] = float(int((i * 214013u + 2531011u) % 2001) - 1000) * 0.002f;
    for (size_t i = 0; i < V.size(); ++i) V[i] = float(int((i * 1664525u + 1013904223u) % 2001) - 1000) * 0.002f;

    std::vector<uint16_t> q_bf, k_bf, vp_bf;
    std::vector<float> sc0, sc1, sc2, sc3;
    for (bool causal : {false, true}) {
        std::vector<float> O(size_t(q_len) * HD, 0.0f);
        halo::npu::attn_head_bf16_128(Q.data(), HD, q_len, K.data(), V.data(), kv_len,
                                      O.data(), HD, scale, causal, kv_base,
                                      q_bf, k_bf, vp_bf, sc0, sc1, sc2, sc3);
        double max_err = 0.0, dot = 0.0, na = 0.0, nb = 0.0;
        for (int t = 0; t < q_len; ++t) {
            int kl = causal ? (kv_base + t + 1) : kv_len;
            std::vector<double> sc(static_cast<size_t>(kl));
            double mx = -1e30;
            for (int s = 0; s < kl; ++s) {
                double d = 0.0;
                for (int i = 0; i < HD; ++i) d += double(Q[size_t(t) * HD + i]) * double(K[size_t(s) * HD + i]);
                sc[size_t(s)] = d * double(scale);
                if (sc[size_t(s)] > mx) mx = sc[size_t(s)];
            }
            double sm = 0.0;
            for (int s = 0; s < kl; ++s) { sc[size_t(s)] = std::exp(sc[size_t(s)] - mx); sm += sc[size_t(s)]; }
            for (int i = 0; i < HD; ++i) {
                double ref = 0.0;
                for (int s = 0; s < kl; ++s) ref += (sc[size_t(s)] / sm) * double(V[size_t(s) * HD + i]);
                double got = double(O[size_t(t) * HD + i]);
                max_err = std::max(max_err, std::abs(ref - got));
                dot += ref * got; na += ref * ref; nb += got * got;
            }
        }
        double cos_sim = dot / (std::sqrt(na) * std::sqrt(nb) + 1e-12);
        assert(cos_sim > 0.9999 && max_err < 3e-3);
    }
    fprintf(stderr, "[PASS] test_attn_head_bf16_128 (causal + bidirectional exact parity)\n");
}

static void test_openai_tool_calling_format_and_parse() {
    // 1. Parse OpenAI request with tools, tool_choice, null-content assistant tool_calls, and out-of-order tool results
    const std::string req_json = R"JSON({
        "model": "helios",
        "tool_choice": "auto",
        "tools": [
            {
                "type": "function",
                "function": {
                    "name": "issue_refund",
                    "description": "Issue a refund for an order",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "order_id": {"type": "string"},
                            "amount_usd": {"type": "number"},
                            "dry_run": {"type": "boolean"},
                            "zip_code": {"type": "string"},
                            "tags": {"type": "array"}
                        },
                        "required": ["order_id", "amount_usd"]
                    }
                }
            },
            {
                "type": "function",
                "function": {
                    "name": "get_weather",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "city": {"type": "string"},
                            "unit": {"type": "string"}
                        }
                    }
                }
            }
        ],
        "messages": [
            {"role": "user", "content": "Refund ORD-9012 for $42.50 and check Tokyo weather."},
            {
                "role": "assistant",
                "content": null,
                "tool_calls": [
                    {"id": "call_A", "type": "function", "function": {"name": "issue_refund", "arguments": "{\"order_id\":\"ORD-9012\",\"amount_usd\":42.5}"}},
                    {"id": "call_B", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Tokyo\",\"unit\":\"celsius\"}"}}
                ]
            },
            {"role": "tool", "tool_call_id": "call_B", "content": "{\"temp_c\": 21}"},
            {"role": "tool", "tool_call_id": "call_A", "content": "{\"status\": \"refunded\"}"}
        ]
    })JSON";

    halo::JsonParser jp{req_json, 0};
    halo::JsonVal root = jp.parse();
    std::vector<halo::JsonVal> tools;
    std::string tc_mode, tc_name;
    halo::parse_tools_and_choice(root, tools, tc_mode, tc_name);
    assert(tools.size() == 2);
    assert(tc_mode == "auto" && tc_name.empty());

    auto msgs = halo::OpenAIServer::parse_chat_messages(root.at("messages"));
    assert(msgs.size() == 4);
    assert(msgs[1].role == "assistant" && msgs[1].content.empty() && msgs[1].tool_calls.size() == 2);

    std::string prompt = halo::format_qwen4_prompt(msgs, true, tools, tc_mode, tc_name);
    assert(prompt.find("# Tools") != std::string::npos);
    assert(prompt.find("<tools>\n") != std::string::npos);
    assert(prompt.find("<function=issue_refund>") != std::string::npos);
    assert(prompt.find("<parameter=amount_usd>\n42.5\n</parameter>") != std::string::npos);
    // Out-of-order tool results (call_B then call_A) must be reordered to call_A then call_B!
    size_t pos_a = prompt.find("refunded");
    size_t pos_b = prompt.find("temp_c");
    assert(pos_a != std::string::npos && pos_b != std::string::npos && pos_a < pos_b);

    // tool_choice == "none" must NOT inject <tools>
    std::string prompt_none = halo::format_qwen4_prompt(msgs, false, tools, "none", "");
    assert(prompt_none.find("<tools>") == std::string::npos);

    // 2. Parse Qwen4 XML parallel tool calls with schema-aware JSON typing
    const std::string xml_out =
        "<tool_call>\n"
        "<function=issue_refund>\n"
        "<parameter=order_id>\nORD-9012\n</parameter>\n"
        "<parameter=amount_usd>\n42.5\n</parameter>\n"
        "<parameter=dry_run>\ntrue\n</parameter>\n"
        "<parameter=zip_code>\n01234\n</parameter>\n"
        "<parameter=tags>\n[\"urgent\", \"vip\"]\n</parameter>\n"
        "</function>\n"
        "</tool_call>\n"
        "<tool_call>\n"
        "<function=get_weather>\n"
        "<parameter=city>\nTokyo\n</parameter>\n"
        "<parameter=unit>\ncelsius\n</parameter>\n"
        "</function>\n"
        "</tool_call>";
    std::string cleaned;
    auto parsed = halo::parse_qwen_tool_calls(xml_out, tools, cleaned);
    assert(parsed.size() == 2);
    assert(cleaned.empty());
    assert(parsed[0].name == "issue_refund");
    assert(parsed[1].name == "get_weather");

    halo::JsonParser ap0{parsed[0].arguments, 0};
    halo::JsonVal a0 = ap0.parse();
    assert(a0.type == halo::JsonVal::J_OBJ);
    assert(a0.at("order_id").type == halo::JsonVal::J_STR && a0.at("order_id").str == "ORD-9012");
    assert(a0.at("amount_usd").type == halo::JsonVal::J_NUM && std::fabs(a0.at("amount_usd").num - 42.5) < 1e-9);
    assert(a0.at("dry_run").type == halo::JsonVal::J_BOOL && a0.at("dry_run").b == true);
    // Schema says string -> leading-zero digits MUST stay string!
    assert(a0.at("zip_code").type == halo::JsonVal::J_STR && a0.at("zip_code").str == "01234");
    assert(a0.at("tags").type == halo::JsonVal::J_ARR && a0.at("tags").arr.size() == 2);

    // 3. Parse Qwen3 JSON fallback format
    const std::string json_tc = "Checking now.\n<tool_call>\n{\"name\":\"get_weather\",\"arguments\":{\"city\":\"Paris\",\"unit\":\"celsius\"}}\n</tool_call>";
    std::string cleaned2;
    auto parsed2 = halo::parse_qwen_tool_calls(json_tc, tools, cleaned2);
    assert(parsed2.size() == 1 && parsed2[0].name == "get_weather" && cleaned2 == "Checking now.");

    // 4. Plain content without tool_call passes through unchanged
    std::string cleaned3;
    auto parsed3 = halo::parse_qwen_tool_calls("Hello, 2 < 3!", tools, cleaned3);
    assert(parsed3.empty() && cleaned3 == "Hello, 2 < 3!");

    // 5. Serialized OpenAI JSON parses cleanly (both non-streaming and streaming)
    std::string s_non = halo::serialize_tool_calls_json(parsed, false);
    std::string s_str = halo::serialize_tool_calls_json(parsed, true);
    halo::JsonParser sp1{s_non, 0}, sp2{s_str, 0};
    halo::JsonVal j1 = sp1.parse(), j2 = sp2.parse();
    assert(j1.type == halo::JsonVal::J_ARR && j1.arr.size() == 2 && !j1.arr[0].has("index"));
    assert(j2.type == halo::JsonVal::J_ARR && j2.arr.size() == 2 && j2.arr[0].has("index") && int(j2.arr[1].at("index").num) == 1);

    fprintf(stderr, "[PASS] test_openai_tool_calling_format_and_parse (XML + JSON fallback + multi-turn + schema typing)\n");
}

static void test_ttl_presets_and_memory_json() {
    bool ok = false;
    auto bal = halo::npu::NpuManager::parse_ttl_spec("balanced", &ok);
    assert(ok);
    assert(bal["qwen3-embedding-0.6b"].ttl_sec == 0 && !bal["qwen3-embedding-0.6b"].lazy);
    assert(bal["qwen3-reranker-0.6b"].ttl_sec == 0 && !bal["qwen3-reranker-0.6b"].lazy);
    assert(bal["decider-0.8b"].ttl_sec == 0 && !bal["decider-0.8b"].lazy);
    assert(bal["flux2-klein-4b"].ttl_sec == 300 && bal["flux2-klein-4b"].lazy);
    assert(bal["qwen3-asr-0.6b"].ttl_sec == 300 && bal["qwen3-asr-0.6b"].lazy);
    assert(bal["qwen3.5-2b"].ttl_sec == 600 && bal["qwen3.5-2b"].lazy);

    auto ov = halo::npu::NpuManager::parse_ttl_spec("balanced,qwen3.5-2b=0", &ok);
    assert(ok && ov["qwen3.5-2b"].ttl_sec == 0 && !ov["qwen3.5-2b"].lazy && ov["flux2-klein-4b"].lazy);

    auto agg = halo::npu::NpuManager::parse_ttl_spec("aggressive", &ok);
    assert(ok && agg["qwen3-embedding-0.6b"].ttl_sec == 120 && agg["qwen3-embedding-0.6b"].lazy);

    auto off = halo::npu::NpuManager::parse_ttl_spec("off", &ok);
    assert(ok && off["flux2-klein-4b"].ttl_sec == 0 && !off["flux2-klein-4b"].lazy);

    halo::OpenAIServer srv;
    srv.memory_json_provider = []() { return std::string("{\"quant\":{\"profile\":\"hybrid\"}}"); };
    std::string mj = srv.build_memory_json();
    halo::JsonParser jp{mj, 0};
    halo::JsonVal root = jp.parse();
    assert(root.type == halo::JsonVal::J_OBJ);
    assert(root.has("process") && root.at("process").has("vm_rss_mib"));
    assert(root.has("engine") && root.at("engine").at("quant").at("profile").str == "hybrid");
    fprintf(stderr, "[PASS] test_ttl_presets_and_memory_json (balanced/aggressive/off + /v1/memory JSON)\n");
}

static void test_ple_nvme_row_cache_parity() {
    std::string path = "/tmp/halo_test_ple_" + std::to_string(::getpid()) + ".bin";
    constexpr uint64_t BASE_OFF = 128; // intentionally non-4K aligned like GGUF data_offset!
    constexpr int N_ROWS = 4096;
    constexpr int DIM = 128;
    constexpr size_t RB = 4 * sizeof(halo::block_q8_0); // 136 B (straddles 4K pages every ~30 rows!)
    std::vector<uint8_t> raw(BASE_OFF + size_t(N_ROWS) * RB, 0);
    for (int r = 0; r < N_ROWS; ++r) {
        auto* blks = reinterpret_cast<halo::block_q8_0*>(raw.data() + BASE_OFF + size_t(r) * RB);
        for (int b = 0; b < 4; ++b) {
            // fp16 0.25 = 0x3400, 0.5 = 0x3800
            blks[b].d = ((r + b) & 1) ? 0x3400u : 0x3800u;
            for (int j = 0; j < 32; ++j) {
                blks[b].qs[j] = int8_t(((r * 13 + b * 7 + j * 3) % 251) - 125);
            }
        }
    }
    {
        std::ofstream ofs(path, std::ios::binary);
        ofs.write(reinterpret_cast<const char*>(raw.data()), std::streamsize(raw.size()));
    }

    // Test both io_uring (if allowed by sandbox) AND pread fallback, plus 0-MB bypass and cached LRU hits
    for (bool use_uring : {true, false}) {
        for (size_t cache_mb : {size_t(0), size_t(1)}) {
            halo::PleRowCache cache;
            assert(cache.init(path, BASE_OFF, halo::GGML_Q8_0, DIM, cache_mb, use_uring, true));
            // Query rows including 0, 4K-straddling rows (29, 30, 31, 60, 61), duplicates, and last EOF row N_ROWS-1!
            std::vector<uint64_t> qrows = {0, 29, 30, 31, 60, 61, 1023, 2048, 3000, 4094, 4095, 30, 4095, 29};
            std::vector<float> out(qrows.size() * DIM, -999.0f);
            std::vector<halo::PleRowCache::RowReq> reqs(qrows.size());
            for (size_t i = 0; i < qrows.size(); ++i) reqs[i] = {qrows[i], out.data() + i * DIM};
            cache.fetch_and_dequant_batch(reqs.data(), int(reqs.size()));

            // Verify bit-exact parity against direct memory dequantization!
            for (size_t i = 0; i < qrows.size(); ++i) {
                float ref[DIM];
                halo::dequant_row_q8_0_host(raw.data() + BASE_OFF + qrows[i] * RB, ref, DIM);
                for (int d = 0; d < DIM; ++d) {
                    assert(out[i * DIM + d] == ref[d]);
                }
            }
            if (cache_mb > 0) {
                uint64_t reads_before = cache.total_nvme_reads;
                cache.fetch_and_dequant_batch(reqs.data(), int(reqs.size()));
                // Second identical batch must be 100% cache hits (0 new NVMe reads)!
                assert(cache.total_nvme_reads == reads_before);
                assert(cache.total_hits >= qrows.size());
            }
            cache.shutdown();
        }
    }
    ::unlink(path.c_str());

    // Also verify GGML_Q4_0 host dequantization
    halo::block_q4_0 q4{};
    q4.d = 0x3C00u; // 1.0 in fp16
    for (int j = 0; j < 16; ++j) q4.qs[j] = uint8_t(((j & 0xF)) | (((15 - j) & 0xF) << 4));
    float q4_out[32];
    halo::dequant_row_q4_0_host(&q4, q4_out, 32);
    assert(q4_out[0] == -8.0f && q4_out[8] == 0.0f && q4_out[16] == 7.0f && q4_out[31] == -8.0f);
    fprintf(stderr, "[PASS] test_ple_nvme_row_cache_parity (4K-straddle + EOF + LRU + pread/uring + Q4_0)\n");
}

static void test_moe_nvme_lru_slab_cache() {
    std::string path = "/tmp/halo_test_moe_" + std::to_string(::getpid()) + ".halo_moe";
    constexpr int NL = 4;
    constexpr int NE = 32;
    constexpr size_t G_BYTES = 4096;
    constexpr size_t U_BYTES = 4096;
    constexpr size_t D_BYTES = 4096;
    constexpr size_t BUNDLE  = G_BYTES + U_BYTES + D_BYTES; // 12288 B (3x 4K pages)

    // Write a synthetic .halo_moe file with distinct deterministic bytes per (layer, expert, part)
    int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
    assert(fd >= 0);
    halo::HaloMoeFileHeader hdr{};
    std::memcpy(hdr.magic, halo::HALO_MOE_MAGIC, 8);
    hdr.version = halo::HALO_MOE_VERSION;
    hdr.n_layers = NL;
    hdr.n_experts = NE;
    hdr.moe_q4_mode = 3;
    hdr.src_file_size = 12345678ULL;
    hdr.slot_stride = BUNDLE;
    uint64_t foff = halo::HALO_MOE_HEADER_DISK_BYTES;

    auto tag_byte = [](int il, int e, int part) -> uint8_t {
        return uint8_t(((il * 53 + e * 7 + part * 19 + 11) & 0xFF));
    };

    for (int il = 0; il < NL; ++il) {
        auto& m = hdr.layers[il];
        m.type_gate = m.type_up = m.type_down = halo::GGML_HALO_Q4_1_64;
        m.gate_bytes = G_BYTES; m.up_bytes = U_BYTES; m.down_bytes = D_BYTES;
        m.gate_off = 0; m.up_off = G_BYTES; m.down_off = G_BYTES + U_BYTES;
        m.bundle_bytes = BUNDLE;
        m.layer_file_off = foff;
        std::vector<uint8_t> g(NE * G_BYTES), u(NE * U_BYTES), d(NE * D_BYTES);
        for (int e = 0; e < NE; ++e) {
            std::memset(g.data() + e * G_BYTES, tag_byte(il, e, 0), G_BYTES);
            std::memset(u.data() + e * U_BYTES, tag_byte(il, e, 1), U_BYTES);
            std::memset(d.data() + e * D_BYTES, tag_byte(il, e, 2), D_BYTES);
        }
        halo::MoeExpertCache::write_layer_bundles(fd, m, NE, g.data(), u.data(), d.data());
        foff += BUNDLE * NE;
    }
    halo::MoeExpertCache::write_header(fd, hdr);
    ::close(fd);

    halo::HaloMoeFileHeader chk{};
    assert(halo::MoeExpertCache::validate_cache_file(path, 12345678ULL, NL, NE, 3, chk));
    assert(!halo::MoeExpertCache::validate_cache_file(path, 99999999ULL, NL, NE, 3, chk));
    assert(!halo::MoeExpertCache::validate_cache_file(path, 12345678ULL, NL, NE, 0, chk));

    halo::MoeExpertCache mc;
    // Force 48-slot slab across 4x32 = 128 total experts to heavily exercise Clock-Pro/2Q eviction!
    assert(mc.init_from_file(path, 0.5, true, true, true, -1, 48));
    assert(mc.enabled && mc.num_slots == 48);

    // 1. Warm up a decode hot set (8 experts/layer = 32 hot experts -> fits inside 48-slot slab!)
    for (int step = 0; step < 3; ++step) {
        for (int il = 0; il < NL; ++il) {
            int32_t exps[8] = {0, 3, 7, 11, 15, 20, 25, 31};
            int32_t slots[8] = {};
            mc.resolve_experts(il, exps, 8, slots, false);
            for (int k = 0; k < 8; ++k) {
                int s = slots[k];
                assert(s >= 0 && s < mc.num_slots);
                const uint8_t* gp = mc.layer_gate_base(il) + size_t(s) * mc.slot_stride;
                const uint8_t* up = mc.layer_up_base(il)   + size_t(s) * mc.slot_stride;
                const uint8_t* dp = mc.layer_down_base(il) + size_t(s) * mc.slot_stride;
                assert(gp[0] == tag_byte(il, exps[k], 0) && gp[G_BYTES - 1] == tag_byte(il, exps[k], 0));
                assert(up[0] == tag_byte(il, exps[k], 1) && up[U_BYTES - 1] == tag_byte(il, exps[k], 1));
                assert(dp[0] == tag_byte(il, exps[k], 2) && dp[D_BYTES - 1] == tag_byte(il, exps[k], 2));
            }
            mc.prefetch_next_layer(il + 1);
        }
    }
    assert(mc.total_hits >= 64);

    // 2. Run a full-layer prefill sweep across all 4 layers (32 experts/layer = 128 > 48 slots -> triggers evictions!)
    for (int il = 0; il < NL; ++il) {
        int32_t all_e[NE], slots[NE];
        for (int e = 0; e < NE; ++e) all_e[e] = e;
        mc.resolve_experts(il, all_e, NE, slots, /*is_prefill=*/true);
        for (int e = 0; e < NE; ++e) {
            int s = slots[e];
            assert(s >= 0 && s < mc.num_slots);
            const uint8_t* gp = mc.layer_gate_base(il) + size_t(s) * mc.slot_stride;
            const uint8_t* dp = mc.layer_down_base(il) + size_t(s) * mc.slot_stride;
            assert(gp[0] == tag_byte(il, e, 0) && dp[D_BYTES - 1] == tag_byte(il, e, 2));
        }
    }
    assert(mc.total_evictions > 0);
    mc.shutdown();
    ::unlink(path.c_str());

    // 3. Exercise AsyncBlockReader persistent striped multi-thread O_DIRECT pool (>= 256 KiB blocks):
    //    both single-op sub-striping (1 x 2.5 MiB) and multi-op fanout (4 x 1 MiB).
    {
        std::string big_path = "/tmp/halo_test_striped_" + std::to_string(::getpid()) + ".bin";
        constexpr size_t TOTAL = 4ULL << 20; // 4 MiB
        std::vector<uint8_t> src(TOTAL);
        for (size_t i = 0; i < TOTAL; i += 4096) {
            uint8_t tag = uint8_t(((i >> 12) * 37 + 13) & 0xFF);
            std::memset(src.data() + i, tag, 4096);
        }
        int bfd = ::open(big_path.c_str(), O_WRONLY | O_CREAT | O_TRUNC, 0644);
        assert(bfd >= 0);
        size_t written = 0;
        while (written < TOTAL) {
            ssize_t w = ::pwrite(bfd, src.data() + written, TOTAL - written, off_t(written));
            assert(w > 0);
            written += size_t(w);
        }
        ::close(bfd);

        halo::AsyncBlockReader br;
        assert(br.open(big_path, true, true, 64));
        void* aligned_buf = nullptr;
        assert(posix_memalign(&aligned_buf, 4096, TOTAL) == 0 && aligned_buf != nullptr);
        auto* dst = reinterpret_cast<uint8_t*>(aligned_buf);

        // Single 2.5 MiB op (forces sub-op 4K striping across worker pool)
        std::memset(dst, 0, TOTAL);
        constexpr size_t SINGLE_LEN = (2560ULL << 10); // 2.5 MiB
        halo::BlockReadOp op1{dst, SINGLE_LEN, 4096ULL * 17};
        br.read_batch(&op1, 1);
        assert(br.using_pool && br.pool_threads >= 2);
        assert(std::memcmp(dst, src.data() + 4096ULL * 17, SINGLE_LEN) == 0);

        // Multi-op 4 x 1 MiB batch
        std::memset(dst, 0, TOTAL);
        halo::BlockReadOp ops4[4] = {
            {dst + (0ULL << 20), 1ULL << 20, 3ULL << 20},
            {dst + (1ULL << 20), 1ULL << 20, 1ULL << 20},
            {dst + (2ULL << 20), 1ULL << 20, 2ULL << 20},
            {dst + (3ULL << 20), 1ULL << 20, 0ULL << 20},
        };
        br.read_batch(ops4, 4);
        for (int k = 0; k < 4; ++k) {
            assert(std::memcmp(ops4[k].dst, src.data() + ops4[k].offset, ops4[k].len) == 0);
        }

        br.close_all();
        ::free(aligned_buf);
        ::unlink(big_path.c_str());
    }

    fprintf(stderr, "[PASS] test_moe_nvme_lru_slab_cache (.halo_moe validate + 48/128 eviction + striped pool + bit-exact + prefetch)\n");
}

static void test_npu_pool_generation_barrier_stress() {
    halo::npu::NpuThreadPool pool(16);
    const int sizes[] = {2, 5, 3, 256, 4, 128, 7, 64, 5, 192, 1, 16, 6, 32};
    for (int iter = 0; iter < 1500; ++iter) {
        int n = sizes[iter % (sizeof(sizes) / sizeof(sizes[0]))];
        // Deliberately stack-allocated per iteration to catch any worker lagging after return!
        int stack_buf[256];
        int* ptr = stack_buf;
        for (int i = 0; i < n; ++i) ptr[i] = 0;
        pool.parallel_for(n, [&](int a, int b) {
            for (int i = a; i < b; ++i) ptr[i] = i * 3 + iter;
        });
        for (int i = 0; i < n; ++i) {
            assert(stack_buf[i] == i * 3 + iter);
        }
    }
    fprintf(stderr, "[PASS] test_npu_pool_generation_barrier_stress (1500 alternating small/full iters, 16 threads)\n");
}

static void test_utf8_stream_buffering_and_json_escape() {
    // 1. 3-byte UTF-8 em-dash (0xE2 0x80 0x94) split byte-by-byte across 3 streaming tokens
    std::string pending;
    pending += "hi ";
    pending.push_back(char(0xE2));
    assert(halo::utf8_extract_complete(pending) == "hi ");
    assert(pending.size() == 1);
    pending.push_back(char(0x80));
    assert(halo::utf8_extract_complete(pending).empty());
    assert(pending.size() == 2);
    pending.push_back(char(0x94));
    pending += " ok";
    assert(halo::utf8_extract_complete(pending) == "\xE2\x80\x94 ok");
    assert(pending.empty());

    // 2. 4-byte UTF-8 emoji (0xF0 0x9F 0x9A 0x80) split 2+2
    pending.push_back(char(0xF0));
    pending.push_back(char(0x9F));
    assert(halo::utf8_extract_complete(pending).empty());
    pending.push_back(char(0x9A));
    pending.push_back(char(0x80));
    assert(halo::utf8_extract_complete(pending) == "\xF0\x9F\x9A\x80");
    assert(pending.empty());

    // 3. Invalid/truncated UTF-8 in json_escape replaced cleanly with U+FFFD
    std::string bad = "A";
    bad.push_back(char(0xE2));
    bad += "B";
    std::string esc = halo::json_escape(bad);
    assert(esc == "A\xEF\xBF\xBD" "B");

    // 4. Monotonic globally-unique tool call IDs
    std::string id1 = halo::next_tool_call_id(0);
    std::string id2 = halo::next_tool_call_id(0);
    assert(id1 != id2 && id1.rfind("call_", 0) == 0);
    fprintf(stderr, "[PASS] test_utf8_stream_buffering_and_json_escape (split 3B/4B UTF-8 + U+FFFD sanitize + unique tool IDs)\n");
}

static void test_prefix_slot_routing_and_reasoning_effort() {
    // 1. Prefix-aware 2-slot routing protects large Hermes session on slot 0
    std::vector<int32_t> hermes_100k(1000, 42);
    std::vector<int32_t> hermes_next = hermes_100k; hermes_next.push_back(99);
    std::vector<int32_t> tiny_other(50, 7);
    std::vector<int32_t> tiny_other2(200, 11);
    std::vector<int32_t> sess2(400, 88);
    std::vector<int32_t> sess2_next = sess2; sess2_next.push_back(123);

    bool active[2] = {false, false};
    std::vector<int32_t> cached[2] = {hermes_100k, {}};
    // Unrelated tiny request MUST go to empty slot 1, NOT evict slot 0!
    assert(halo::select_best_free_slot(tiny_other, false, active, cached, 2) == 1);
    // Even when slot 1 holds a 50-tok cache, another unrelated request evicts slot 1 (smaller), protecting slot 0!
    cached[1] = tiny_other;
    assert(halo::select_best_free_slot(tiny_other2, false, active, cached, 2) == 1);
    // Hermes follow-up routes back to slot 0 (100% prefix hit!)
    assert(halo::select_best_free_slot(hermes_next, false, active, cached, 2) == 0);
    // Two big sessions coexist: each routes to its matching slot!
    cached[1] = sess2;
    assert(halo::select_best_free_slot(sess2_next, false, active, cached, 2) == 1);
    assert(halo::select_best_free_slot(hermes_next, false, active, cached, 2) == 0);
    // Busy slot 0 forces slot 1
    active[0] = true;
    assert(halo::select_best_free_slot(hermes_next, false, active, cached, 2) == 1);

    // 2. Qwen4 native reasoning_effort normalization & prompt formatting
    assert(halo::normalize_qwen4_reasoning_effort("off") == "off");
    assert(halo::normalize_qwen4_reasoning_effort("none") == "off");
    assert(halo::normalize_qwen4_reasoning_effort("minimal") == "low");
    assert(halo::normalize_qwen4_reasoning_effort("low") == "low");
    assert(halo::normalize_qwen4_reasoning_effort("medium") == "low");
    assert(halo::normalize_qwen4_reasoning_effort("high") == "high");
    assert(halo::normalize_qwen4_reasoning_effort("xhigh") == "xhigh");
    assert(halo::normalize_qwen4_reasoning_effort("max") == "xhigh");

    std::vector<halo::ChatMessage> msgs = {{"user", "What is 2+2?", "", {}, {}, ""}};
    std::string p_low = halo::format_qwen4_prompt(msgs, true, {}, "auto", "", "low", true);
    assert(p_low.find("<|im_start|>system\nReasoning effort is set to low.<|im_end|>\n") == 0);
    assert(p_low.rfind("<|im_start|>assistant\n<think>") == p_low.size() - std::string("<|im_start|>assistant\n<think>").size());

    std::string p_high = halo::format_qwen4_prompt(msgs, true, {}, "auto", "", "high", true);
    assert(p_high.find("<|im_start|>system\nReasoning effort is set to high.<|im_end|>\n") == 0);

    std::string p_off = halo::format_qwen4_prompt(msgs, false, {}, "auto", "", "high", true);
    assert(p_off.find("<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n") == 0);
    assert(p_off.find("<think></think>") != std::string::npos);

    // 3. HTTP server reasoning_effort parsing (default=low, per-request overrides)
    int port = 18994;
    halo::OpenAIServer srv;
    srv.model_name = "helios";
    srv.default_reasoning_effort = "low";
    std::string last_eff;
    bool last_think = false;
    srv.handler = [&](const halo::GenRequest& req, std::function<void(const std::string&, const std::string&)>) {
        last_eff = req.reasoning_effort;
        last_think = req.enable_thinking;
        halo::GenStats st;
        st.content = "ok";
        return st;
    };
    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1; setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = htons(uint16_t(port));
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    assert(::listen(sfd, 8) == 0);
    std::atomic<bool> done{false};
    std::thread thr([&]() {
        while (!done.load()) {
            pollfd pfd{sfd, POLLIN, 0};
            if (::poll(&pfd, 1, 50) > 0) {
                int cfd = ::accept(sfd, nullptr, nullptr);
                if (cfd >= 0) srv.handle_client(cfd);
            }
        }
        ::close(sfd);
    });
    auto r_def = http_exchange(port, "POST", "/v1/chat/completions",
                               "{\"model\":\"helios\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    assert(r_def.find("200 OK") != std::string::npos && last_eff == "low" && last_think);

    auto r_hi = http_exchange(port, "POST", "/v1/chat/completions",
                              "{\"model\":\"helios\",\"reasoning_effort\":\"high\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    assert(r_hi.find("200 OK") != std::string::npos && last_eff == "high" && last_think);

    auto r_xh = http_exchange(port, "POST", "/v1/chat/completions",
                              "{\"model\":\"helios\",\"reasoning\":{\"effort\":\"xhigh\"},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    assert(r_xh.find("200 OK") != std::string::npos && last_eff == "xhigh" && last_think);

    auto r_no = http_exchange(port, "POST", "/v1/chat/completions",
                              "{\"model\":\"helios\",\"chat_template_kwargs\":{\"enable_thinking\":false},\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}");
    assert(r_no.find("200 OK") != std::string::npos && last_eff == "off" && !last_think);

    done.store(true);
    thr.join();
    fprintf(stderr, "[PASS] test_prefix_slot_routing_and_reasoning_effort (dual-slot protect + Qwen4 off/low/high/xhigh)\n");
}

static void test_prefix_disk_cache_store() {
    namespace fs = std::filesystem;
    std::string dir = "/tmp/helios_test_disk_cache_" + std::to_string(::getpid());
    std::error_code ec;
    fs::remove_all(dir, ec);

    const uint64_t fp = halo::PrefixDiskCache::compute_model_fp("Qwen4-35B-A3B.gguf", 24720000000ULL, 40, 248320, 262144);
    std::vector<int32_t> sessA_100(100), sessA_200(200), sessB_150(150), sessC_160(160);
    for (int i = 0; i < 100; ++i) sessA_100[size_t(i)] = 1000 + i;
    for (int i = 0; i < 200; ++i) sessA_200[size_t(i)] = 1000 + i; // superset of sessA_100!
    for (int i = 0; i < 150; ++i) sessB_150[size_t(i)] = 5000 + i;
    for (int i = 0; i < 160; ++i) sessC_160[size_t(i)] = 9000 + i;

    std::vector<uint8_t> payA100(4096, 0x11);
    std::vector<uint8_t> payA200(4096, 0x22);
    std::vector<uint8_t> payB150(4096, 0x33);
    std::vector<uint8_t> payC160(4096, 0x44);

    // 1. Save 3 checkpoints asynchronously and verify longest-prefix + mid-prompt edit fallback
    {
        halo::PrefixDiskCache dc;
        assert(dc.init(dir, 1024ULL * 1024ULL, fp));
        assert(dc.enqueue_save(sessA_100, 0, 30, 11, payA100));
        dc.flush_writes();
        assert(dc.enqueue_save(sessA_200, 12, 30, 11, payA200));
        dc.flush_writes();
        assert(dc.enqueue_save(sessB_150, 8, 30, 11, payB150));
        dc.flush_writes();

        std::vector<int32_t> qA = sessA_200; qA.push_back(777);
        halo::PrefixDiskCache::Entry e;
        assert(dc.find_best_prefix(qA, 0, e) && e.n_tokens == 200 && e.mtp_kv_len == 12);
        std::vector<uint8_t> loaded;
        assert(dc.load_payload(e, loaded) && loaded == payA200);

        // Edited conversation diverging at token 120 -> falls back to mid-prompt checkpoint 100!
        std::vector<int32_t> qA_edit = sessA_100;
        for (int i = 0; i < 40; ++i) qA_edit.push_back(8888 + i);
        assert(dc.find_best_prefix(qA_edit, 0, e) && e.n_tokens == 100);
        assert(dc.load_payload(e, loaded) && loaded == payA100);

        // Stray .tmp file should be cleaned on restart
        {
            std::ofstream ofs(dir + "/orphan.hck.tmp", std::ios::binary);
            ofs << "partial";
        }
        dc.shutdown();
    }

    // 2. Restart persistence + frontier-preserving eviction (evict superseded sessA_100 before frontiers!)
    {
        // Budget fits 3 files (~4.9 KiB each -> 16 KiB fits 3, NOT 4!)
        halo::PrefixDiskCache dc;
        assert(dc.init(dir, 16000, fp));
        assert(dc.entries.size() == 3);
        assert(!fs::exists(dir + "/orphan.hck.tmp"));

        // Add Session C -> triggers eviction of 1 file; MUST evict superseded sessA_100, keeping A_200, B_150, C_160!
        assert(dc.enqueue_save(sessC_160, 4, 30, 11, payC160));
        dc.flush_writes();
        assert(dc.total_evictions >= 1);

        halo::PrefixDiskCache::Entry e;
        std::vector<int32_t> qA = sessA_200; qA.push_back(1);
        std::vector<int32_t> qB = sessB_150; qB.push_back(1);
        std::vector<int32_t> qC = sessC_160; qC.push_back(1);
        std::vector<int32_t> qA_old = sessA_100; qA_old.push_back(99999);
        assert(dc.find_best_prefix(qA, 0, e) && e.n_tokens == 200);
        assert(dc.find_best_prefix(qB, 0, e) && e.n_tokens == 150);
        assert(dc.find_best_prefix(qC, 0, e) && e.n_tokens == 160);
        assert(!dc.find_best_prefix(qA_old, 0, e)); // superseded ancestor was evicted first!
        assert(dc.stats_json().find("\"enabled\":true") != std::string::npos);
        dc.shutdown();

        // Verify kv_quant_mode isolation: FP16 checkpoints on disk are rejected when opened in Q8_0 mode!
        halo::PrefixDiskCache dc_q8;
        assert(dc_q8.init(dir, 16000, fp, 1));
        assert(dc_q8.entries.empty());
        dc_q8.shutdown();
    }

    // Tier-1.5 RAM Prefix Cache: longest-prefix match, frontier-preserving LRU eviction, zero-copy shared_ptr
    {
        halo::PrefixRamCache rc;
        assert(rc.init(12000, 1)); // fits 3 x 4096B = 12288 > 12000 -> fits 2, evicts on 3rd!
        auto pA1 = std::make_shared<std::vector<uint8_t>>(4000, 0x11);
        auto pA2 = std::make_shared<std::vector<uint8_t>>(4000, 0x22);
        auto pB1 = std::make_shared<std::vector<uint8_t>>(4000, 0x33);
        auto pC1 = std::make_shared<std::vector<uint8_t>>(4000, 0x44);
        assert(rc.put(sessA_100, 2, pA1));
        assert(rc.put(sessA_200, 4, pA2));
        assert(rc.put(sessB_150, 3, pB1));
        assert(rc.entries.size() == 3);
        // 4th entry triggers eviction -> MUST evict superseded sessA_100 first!
        assert(rc.put(sessC_160, 4, pC1));
        assert(rc.total_evictions == 1);
        halo::PrefixRamCache::Entry re;
        std::vector<int32_t> qA = sessA_200; qA.push_back(7);
        std::vector<int32_t> qB = sessB_150; qB.push_back(7);
        std::vector<int32_t> qC = sessC_160; qC.push_back(7);
        std::vector<int32_t> qA_old = sessA_100; qA_old.push_back(99999);
        assert(rc.find_best_prefix(qA, 0, re) && re.n_tokens == 200 && re.payload == pA2);
        assert(rc.find_best_prefix(qB, 0, re) && re.n_tokens == 150 && re.payload == pB1);
        assert(rc.find_best_prefix(qC, 0, re) && re.n_tokens == 160 && re.payload == pC1);
        assert(!rc.find_best_prefix(qA_old, 0, re));
        assert(rc.stats_json().find("\"enabled\":true") != std::string::npos);
    }

    fs::remove_all(dir, ec);
    fprintf(stderr, "[PASS] test_prefix_disk_cache_store (async save + restart recovery + mid-prompt fallback + frontier LRU + Tier-1.5 RAM)\n");
}

static void test_socket_disconnect_and_cancellation() {
    int fds[2] = {-1, -1};
    assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, fds) == 0);
    // Open socket is connected
    assert(!halo::socket_is_disconnected(fds[0]));
    assert(!halo::socket_is_disconnected(fds[1]));
    // Closing peer immediately triggers disconnect detection via poll/MSG_PEEK
    ::close(fds[1]);
    assert(halo::socket_is_disconnected(fds[0]));
    ::close(fds[0]);
    assert(halo::socket_is_disconnected(-1));
    fprintf(stderr, "[PASS] test_socket_disconnect_and_cancellation (socketpair peer close + EOF detection)\n");
}

static void test_resume_prompt_lookup_and_adaptive_draft() {
    halo::ResumePromptLookup lk;
    // Build a 40-token prompt containing a repeated 20-token code block
    std::vector<int32_t> hist;
    for (int i = 0; i < 40; ++i) hist.push_back(100 + i);
    lk.begin_request(hist.size());
    lk.sync(hist);

    // First step skips lookup (Gufo chat-wrapper safety rule)
    int32_t drafts[4] = {};
    size_t ms = halo::ResumePromptLookup::kNoResume;
    assert(lk.propose(hist, 110, true, 4, drafts, ms) == 0);

    // Greedy 4-token match inside prompt: [107, 108, 109] + cur_tok=110 -> drafts [111, 112, 113, 114]
    hist.push_back(107); hist.push_back(108); hist.push_back(109);
    int n = lk.propose(hist, 110, true, 4, drafts, ms);
    assert(n == 4 && drafts[0] == 111 && drafts[1] == 112 && drafts[2] == 113 && drafts[3] == 114);
    assert(ms == 11);

    // Sampled request rejects a short 4-token match before resume is armed
    assert(lk.propose(hist, 110, false, 4, drafts, ms) == 0);

    // Arm resume window after accepting 3/4 drafts -> resume_pos = 14!
    lk.observe(11, 4, 3);
    assert(lk.resume_pos() == 14);

    // Now even a SAMPLED request re-locks with just 4 matching tokens inside the 512-tok resume window!
    hist.push_back(999); // edited token
    hist.push_back(116); hist.push_back(117); hist.push_back(118);
    n = lk.propose(hist, 119, false, 4, drafts, ms);
    assert(n == 4 && drafts[0] == 120 && drafts[1] == 121 && drafts[2] == 122 && drafts[3] == 123);

    // O(1) 4-gram suffix extension after MTP pair
    std::vector<int32_t> h2;
    for (int i = 0; i < 30; ++i) h2.push_back(200 + i);
    h2.push_back(205); h2.push_back(206);
    halo::ResumePromptLookup lk2;
    lk2.begin_request(30);
    int ext = lk2.propose_after_pair(h2, 207, 208, true, 3, drafts);
    assert(ext == 3 && drafts[0] == 209 && drafts[1] == 210 && drafts[2] == 211);

    // AdaptiveDraftController: probes up to d=3/4 on high full-acceptance streaks, drops to d=1 on low acceptance
    halo::AdaptiveDraftController ctrl;
    ctrl.reset();
    int d_init = ctrl.choose_depth(4, false);
    assert(d_init >= 2 && d_init <= 3);
    for (int i = 0; i < 6; ++i) ctrl.observe(2, 2);
    int d_high = ctrl.choose_depth(4, false);
    assert(d_high >= 3);
    for (int i = 0; i < 12; ++i) ctrl.observe(3, 0);
    int d_low = ctrl.choose_depth(4, false);
    assert(d_low == 1);

    // Online DraftCostModel calibration: spike rejection, interpolation, and steep-slope adaptation (e.g. Mode 3 NVMe / Panther Lake)
    halo::DraftCostModel cm;
    // Cold graph-capture spike on first observation (600ms) followed by warm step (54ms) should self-heal immediately
    cm.observe_step(false, 2, 600.0f);
    cm.observe_step(false, 2, 54.0f);
    // Warm transient stall (>2.2x) should be ignored
    cm.observe_step(false, 2, 55.0f);
    cm.observe_step(false, 2, 300.0f);
    // Observe d=1 as well (45ms -> slope = 9.5ms/draft)
    for (int i = 0; i < 4; ++i) cm.observe_step(false, 1, 45.0f);
    float est[halo::DraftCostModel::kMaxSingleDepth + 1] = {};
    cm.get_costs(false, est);
    assert(est[1] > 44.0f && est[1] < 46.0f);
    assert(est[2] > 53.0f && est[2] < 56.0f);
    assert(est[3] > 61.0f && est[3] < 66.0f); // linear extrapolation from d=1,2
    assert(est[4] > est[3] && est[3] > est[2] && est[2] > est[1] && est[1] > est[0]);

    // Steep cost curve (e.g. Mode 3 NVMe where each extra draft costs +25ms) chooses shallower d than flat curve at same p!
    halo::DraftCostModel cm_flat, cm_steep;
    for (int i = 0; i < 5; ++i) {
        cm_flat.observe_step(false, 1, 40.0f);  cm_flat.observe_step(false, 2, 43.0f);
        cm_flat.observe_step(false, 3, 46.0f);  cm_flat.observe_step(false, 4, 49.0f);
        cm_steep.observe_step(false, 1, 40.0f); cm_steep.observe_step(false, 2, 65.0f);
        cm_steep.observe_step(false, 3, 90.0f); cm_steep.observe_step(false, 4, 115.0f);
    }
    halo::AdaptiveDraftController c_flat, c_steep;
    c_flat.set_cost_model(&cm_flat);   c_flat.reset();
    c_steep.set_cost_model(&cm_steep); c_steep.reset();
    // Feed identical moderate acceptance (~60%, 1.5 accepted)
    for (int i = 0; i < 6; ++i) { c_flat.observe(3, 1); c_steep.observe(3, 1); }
    int d_flat  = c_flat.choose_depth(4, false);
    int d_steep = c_steep.choose_depth(4, false);
    assert(d_flat > d_steep && d_steep == 1);

    // Cold-cache staleness recovery: 3 cold Turn-1 samples at d=2 (340ms) must be cleared once d=1 warms to 150ms
    {
        halo::DraftCostModel cm_cold;
        for (int i = 0; i < 3; ++i) cm_cold.observe_step(false, 2, 340.0f);
        for (int i = 0; i < 36; ++i) cm_cold.observe_step(false, 1, 150.0f);
        assert(cm_cold.observations(false, 2) == 0);
        float c2[halo::DraftCostModel::kMaxSingleDepth + 1] = {};
        cm_cold.get_costs(false, c2);
        assert(c2[2] < 200.0f); // re-estimated from warm d=1 prior ratio, not stuck at 340ms!
    }

    fprintf(stderr, "[PASS] test_resume_prompt_lookup_and_adaptive_draft (O(1) 3-gram + resume window + d=%d->%d->%d, cal flat=%d steep=%d)\n",
            d_init, d_high, d_low, d_flat, d_steep);
}

static void test_sys_boundary_prompt_split() {
    std::vector<halo::ChatMessage> msgs;
    msgs.push_back({"system", "You are Hermes, a concise coding assistant.", "", {}, {}, ""});
    msgs.push_back({"user", "Fix main.cpp please.", "", {}, {}, ""});
    size_t sys_b = 0;
    std::string full = halo::format_qwen4_prompt(msgs, true, {}, "auto", "", "low", true, &sys_b);
    assert(sys_b > 0 && sys_b < full.size());
    std::string prefix = full.substr(0, sys_b);
    std::string suffix = full.substr(sys_b);
    assert(prefix.find("You are Hermes") != std::string::npos);
    assert(prefix.find("Fix main.cpp") == std::string::npos);
    assert(suffix.rfind("<|im_start|>user\nFix main.cpp", 0) == 0);
    fprintf(stderr, "[PASS] test_sys_boundary_prompt_split (sys_boundary=%zu/%zu bytes)\n", sys_b, full.size());
}

static void test_json_schema_constraint_and_masking() {
    // 1. json_object mode
    {
        halo::JsonSchemaState st(halo::JsonSchemaCompiled::compile_json_object());
        assert(!st.can_stop());
        assert(!st.can_accept("Hello"));
        assert(st.can_accept("{\"a\":1,\"b\":[true,null,\"hi\\n\"]}"));
        assert(st.advance("{\"a\":1,\"b\":[true,null,\"hi\\n\"]}"));
        assert(st.can_stop());
        assert(!st.can_accept("extra"));
    }

    // 2. Strict json_schema with properties, required, additionalProperties:false, enum, integer, nullable array, $defs/$ref
    const std::string schema_str = R"({
        "$defs": {
            "Tag": {"type": "string", "minLength": 1}
        },
        "type": "object",
        "properties": {
            "city": {"type": "string"},
            "temp": {"type": "integer"},
            "status": {"enum": ["ok", "warn", "err"]},
            "note": {"type": ["string", "null"]},
            "tags": {"type": "array", "items": {"$ref": "#/$defs/Tag"}, "minItems": 1, "maxItems": 2}
        },
        "required": ["city", "temp", "status"],
        "additionalProperties": false
    })";
    halo::JsonVal schema_v = halo::JsonParser{schema_str}.parse();
    auto compiled = halo::JsonSchemaCompiled::compile_schema(schema_v);
    {
        halo::JsonSchemaState st(compiled);
        assert(!st.can_accept("[1,2]"));
        assert(!st.can_accept("{\"unknown\":1}"));
        assert(!st.can_accept("{\"city\":\"Paris\"}")); // missing required temp & status
        assert(!st.can_accept("{\"city\":\"Paris\",\"temp\":21.5,\"status\":\"ok\"}")); // float not integer!
        assert(!st.can_accept("{\"city\":\"Paris\",\"temp\":21,\"status\":\"bad\"}")); // invalid enum!
        assert(!st.can_accept("{\"city\":\"Paris\",\"temp\":21,\"status\":\"ok\",\"tags\":[]}")); // violates minItems=1!
        assert(!st.can_accept("{\"city\":\"Paris\",\"temp\":21,\"status\":\"ok\",\"tags\":[\"a\",\"b\",\"c\"]}")); // violates maxItems=2!
        assert(st.can_accept("{\"city\":\"Paris\",\"temp\":-5,\"status\":\"ok\",\"note\":null,\"tags\":[\"eu\"]}"));

        // Incremental token-by-token advance
        std::vector<std::string> pieces = {"{\"ci", "ty\":\"Par", "is\",\"te", "mp\":", "21,\"stat", "us\":\"ok\"", ",\"note\":null}"};
        for (const auto& p : pieces) {
            assert(st.can_accept(p));
            assert(st.advance(p));
        }
        assert(st.can_stop());
    }

    // 3. TokenConstraintSampler top-32 filter + full-vocab fallback
    struct MockTok {
        int32_t id_im_end = 10, id_eos = 11, id_eot = 11;
        int32_t id_tool_call_s = -1, id_tool_call_e = -1;
        std::vector<std::string> v = {
            "Here", " is", "{", "\"city\"", ":", "\"Paris\"", ",", "\"temp\"", "21", "}", "<|im_end|>", "<|endoftext|>", "\"status\"", "\"ok\""
        };
        bool is_stop(int32_t id) const { return id == id_im_end || id == id_eos || id == id_eot; }
        std::string decode_token(int32_t id) const { return (id >= 0 && id < int(v.size())) ? v[size_t(id)] : ""; }
    } mtok;

    halo::JsonSchemaState st(compiled);
    // Simulate full-vocab fallback when model strongly prefers prose "Here" over "{"
    std::vector<float> logits(mtok.v.size(), -10.0f);
    logits[0] = 9.0f;  // "Here" (invalid!)
    logits[1] = 8.0f;  // " is"  (valid? starts with space, wait: space is valid ws before '{'!)
    logits[2] = 5.0f;  // "{"    (valid!)
    logits[10] = 7.0f; // <|im_end|> (invalid because not complete!)
    float out_v[32]; int32_t out_i[32];
    int nk = halo::TokenConstraintSampler::scan_full_vocab_top32(st, mtok, logits.data(), int(logits.size()), true, out_v, out_i);
    assert(nk == 1 && out_i[0] == 2); // rejects "Here", " is" ('i' invalid after ws), and <|im_end|>, picks "{"!
    fprintf(stderr, "[PASS] test_json_schema_constraint_and_masking (json_object + strict schema + $ref + enum + full-vocab fallback)\n");
}

static void test_sampling_min_p_penalties_and_logprobs() {
    // 1. min_p filtering
    float vals[4] = {10.0f, 9.0f, 5.0f, 1.0f};
    int32_t ids[4] = {100, 101, 102, 103};
    float probs[32];
    int K = halo::build_probs_topK_filtered(vals, ids, 4, 1.0f, 32, 1.0f, 0.1f, probs);
    // exp(0)=1, exp(-1)=0.368 (>=0.1), exp(-5)=0.0067 (<0.1) -> keeps only 2 tokens!
    assert(K == 2);
    assert(std::fabs((probs[0] + probs[1]) - 1.0f) < 1e-5f);
    assert(probs[2] == 0.0f && probs[3] == 0.0f);

    // 2. Penalties (presence, frequency, repetition on both positive and negative logits)
    float p_in[3] = {4.0f, 3.5f, -2.0f};
    int32_t id_in[3] = {10, 20, 30};
    std::unordered_map<int32_t, int> counts = {{10, 2}, {30, 1}};
    float p_out[3]; int32_t id_out[3];
    // token 10: 4.0 / 2.0 - 0.5*2 - 0.5 = 2.0 - 1.5 = 0.5
    // token 20: 3.5 (untouched -> becomes rank 0!)
    // token 30: -2.0 * 2.0 - 0.5*1 - 0.5 = -5.0
    halo::apply_penalties_topK(p_in, id_in, 3, 0.5f, 0.5f, 2.0f, counts, p_out, id_out);
    assert(id_out[0] == 20 && std::fabs(p_out[0] - 3.5f) < 1e-5f);
    assert(id_out[1] == 10 && std::fabs(p_out[1] - 0.5f) < 1e-5f);
    assert(id_out[2] == 30 && std::fabs(p_out[2] - (-5.0f)) < 1e-5f);

    // 3. Logprobs + JSON serializers
    auto dec = [](int32_t tid) -> std::string {
        if (tid == 100) return "Hello";
        if (tid == 101) return "Hi";
        if (tid == 102) return "Hey";
        return "?";
    };
    auto lp = halo::compute_token_logprob_from_topK(vals, ids, 4, 100, 3, dec);
    assert(lp.token == "Hello");
    assert(lp.logprob < 0.0f && lp.logprob > -1.0f);
    assert(lp.top_logprobs.size() == 3 && lp.top_logprobs[0].token == "Hello" && lp.top_logprobs[1].token == "Hi");
    std::vector<halo::TokenLogprobInfo> lpv = {lp};
    std::string chat_lp = halo::serialize_chat_logprobs_json(lpv);
    std::string cmpl_lp = halo::serialize_completion_logprobs_json(lpv);
    halo::JsonParser jp1{chat_lp, 0}, jp2{cmpl_lp, 0};
    halo::JsonVal j1 = jp1.parse(), j2 = jp2.parse();
    assert(j1.type == halo::JsonVal::J_OBJ && j1.has("content") && j1.at("content").arr.size() == 1);
    assert(j1.at("content").arr[0].at("token").str == "Hello");
    assert(j1.at("content").arr[0].at("bytes").arr.size() == 5);
    assert(j1.at("content").arr[0].at("top_logprobs").arr.size() == 3);
    assert(j2.type == halo::JsonVal::J_OBJ && j2.at("tokens").arr[0].str == "Hello");
    assert(j2.at("token_logprobs").arr.size() == 1 && j2.at("top_logprobs").arr[0].has("Hi"));

    // 4. Streaming-safe StopSequenceFilter (split across tokens + clean flush)
    halo::StopSequenceFilter sf;
    sf.reset({"STOP", "\n\n"});
    std::string emitted;
    auto r1 = sf.push("Hel");   assert(!r1.stopped); emitted += r1.emit;
    auto r2 = sf.push("loST");  assert(!r2.stopped); emitted += r2.emit;
    assert(emitted == "Hello"); // "ST" held back!
    auto r3 = sf.push("OPworld"); assert(r3.stopped); emitted += r3.emit;
    assert(emitted == "Hello"); // stop sequence and suffix never emitted!

    // Partial match followed by normal end -> flush preserves held suffix
    sf.reset({"STOP"});
    std::string emitted2;
    auto a1 = sf.push("abS"); assert(!a1.stopped); emitted2 += a1.emit;
    assert(emitted2 == "ab" && sf.pending() == "S");
    emitted2 += sf.flush();
    assert(emitted2 == "abS");

    fprintf(stderr, "[PASS] test_sampling_min_p_penalties_and_logprobs (min_p + penalties + logprobs JSON + StopSequenceFilter)\n");
}

static void test_prometheus_metrics_and_new_endpoints() {
    // 1. ServerMetrics Prometheus rendering
    halo::ServerMetrics m;
    m.requests_total.store(5);
    m.active_slots.store(1);
    halo::GenStats gs;
    gs.prompt_n = 120; gs.cached_n = 100; gs.pred_n = 40;
    gs.prompt_ms = 10.0; gs.pred_ms = 400.0;
    gs.draft_n = 20; gs.draft_accepted = 15;
    m.record_completion(gs);
    halo::GenStats cs; cs.cancelled = true;
    m.record_completion(cs);
    std::string prom = m.render_prometheus("helios_custom_gauge 1\n");
    assert(prom.find("helios_requests_total 5\n") != std::string::npos);
    assert(prom.find("helios_requests_completed_total 1\n") != std::string::npos);
    assert(prom.find("helios_requests_cancelled_total 1\n") != std::string::npos);
    assert(prom.find("helios_prompt_tokens_evaluated_total 20\n") != std::string::npos);
    assert(prom.find("helios_prompt_tokens_cached_total 100\n") != std::string::npos);
    assert(prom.find("helios_generated_tokens_total 40\n") != std::string::npos);
    assert(prom.find("helios_speculative_draft_accepted_total 15\n") != std::string::npos);
    assert(prom.find("helios_custom_gauge 1\n") != std::string::npos);

    // 2. Live loopback HTTP roundtrip for /metrics, /v1/completions, and /v1/responses (non-stream + SSE)
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    assert(::listen(lfd, 8) == 0);

    halo::OpenAIServer srv;
    srv.model_name = "helios";
    srv.metrics_provider = [&]() { return m.render_prometheus(); };
    srv.handler = [](const halo::GenRequest& req, std::function<void(const std::string&, const std::string&)> cb) {
        halo::GenStats st;
        st.prompt_n = 10; st.cached_n = 4; st.pred_n = 2;
        st.finish_reason = (req.max_tokens == 2) ? "length" : "stop";
        if (req.raw_prompt_mode) {
            st.content = " Paris";
            if (req.logprobs) {
                halo::TokenLogprobInfo lp; lp.token = " Paris"; lp.logprob = -0.1f;
                lp.top_logprobs.push_back({" Paris", -0.1f});
                st.logprobs.push_back(lp);
            }
        } else if (req.response_format_type == "json_schema") {
            st.content = "{\"ok\":true}";
        } else {
            st.content = "Hi!";
        }
        if (cb) cb(st.content, "");
        return st;
    };

    std::atomic<bool> stop_srv{false};
    std::thread th([&]() {
        for (int i = 0; i < 4; ++i) {
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) break;
            srv.handle_client(cfd);
        }
        stop_srv.store(true);
    });

    auto http_call = [port](const std::string& raw_req) -> std::string {
        int c = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        assert(::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        assert(::send(c, raw_req.data(), raw_req.size(), 0) == ssize_t(raw_req.size()));
        std::string resp;
        char buf[4096];
        ssize_t n;
        while ((n = ::recv(c, buf, sizeof(buf), 0)) > 0) resp.append(buf, size_t(n));
        ::close(c);
        return resp;
    };

    // (a) GET /metrics
    std::string r_met = http_call("GET /metrics HTTP/1.1\r\nHost: localhost\r\n\r\n");
    assert(r_met.find("200 OK") != std::string::npos);
    assert(r_met.find("text/plain; version=0.0.4") != std::string::npos);
    assert(r_met.find("helios_requests_total 5\n") != std::string::npos);

    // (b) POST /v1/completions
    std::string b_cmpl = "{\"model\":\"helios\",\"prompt\":\"Capital of France:\",\"echo\":true,\"logprobs\":1,\"max_tokens\":16}";
    std::string r_cmpl = http_call("POST /v1/completions HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                   std::to_string(b_cmpl.size()) + "\r\n\r\n" + b_cmpl);
    assert(r_cmpl.find("200 OK") != std::string::npos);
    assert(r_cmpl.find("\"object\":\"text_completion\"") != std::string::npos);
    assert(r_cmpl.find("Capital of France: Paris") != std::string::npos);
    assert(r_cmpl.find("\"token_logprobs\":[-0.1]") != std::string::npos);

    // (c) POST /v1/responses (non-streaming with text.format json_schema)
    std::string b_resp = "{\"model\":\"helios\",\"instructions\":\"Be brief\",\"input\":\"ping\","
                         "\"text\":{\"format\":{\"type\":\"json_schema\",\"name\":\"r\",\"schema\":{\"type\":\"object\"}}}}";
    std::string r_resp = http_call("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                   std::to_string(b_resp.size()) + "\r\n\r\n" + b_resp);
    assert(r_resp.find("200 OK") != std::string::npos);
    assert(r_resp.find("\"object\":\"response\"") != std::string::npos);
    assert(r_resp.find("\"output_text\":\"{\\\"ok\\\":true}\"") != std::string::npos);

    // (d) POST /v1/responses (streaming SSE)
    std::string b_rsse = "{\"model\":\"helios\",\"input\":\"hi\",\"stream\":true}";
    std::string r_rsse = http_call("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nContent-Length: " +
                                   std::to_string(b_rsse.size()) + "\r\n\r\n" + b_rsse);
    assert(r_rsse.find("text/event-stream") != std::string::npos);
    assert(r_rsse.find("event: response.created") != std::string::npos);
    assert(r_rsse.find("event: response.output_text.delta") != std::string::npos);
    assert(r_rsse.find("event: response.completed") != std::string::npos);

    th.join();
    ::close(lfd);
    fprintf(stderr, "[PASS] test_prometheus_metrics_and_new_endpoints (GET /metrics + /v1/completions + /v1/responses JSON & SSE)\n");
}

static void write_minimal_safetensors(const fs::path& path,
                                      const std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>>& tensors) {
    fs::create_directories(path.parent_path());
    std::ostringstream hdr;
    hdr << "{";
    size_t off = 0;
    for (size_t i = 0; i < tensors.size(); ++i) {
        const auto& [name, dtype, shape, bytes] = tensors[i];
        if (i) hdr << ",";
        hdr << "\"" << name << "\":{\"dtype\":\"" << dtype << "\",\"shape\":[";
        for (size_t s = 0; s < shape.size(); ++s) { if (s) hdr << ","; hdr << shape[s]; }
        hdr << "],\"data_offsets\":[" << off << "," << (off + bytes.size()) << "]}";
        off += bytes.size();
    }
    hdr << "}";
    std::string hs = hdr.str();
    uint64_t hlen = hs.size();
    std::ofstream ofs(path, std::ios::binary);
    ofs.write(reinterpret_cast<const char*>(&hlen), 8);
    ofs.write(hs.data(), std::streamsize(hs.size()));
    for (const auto& [n, dt, sh, bytes] : tensors) {
        ofs.write(reinterpret_cast<const char*>(bytes.data()), std::streamsize(bytes.size()));
    }
}

static std::vector<uint8_t> to_f32_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 4);
    std::memcpy(b.data(), v.data(), b.size());
    return b;
}

static std::vector<uint8_t> to_bf16_bytes(const std::vector<float>& v) {
    std::vector<uint8_t> b(v.size() * 2);
    for (size_t i = 0; i < v.size(); ++i) {
        uint16_t bf = halo::npu::f32_to_bf16_rtne(v[i]);
        std::memcpy(b.data() + i * 2, &bf, 2);
    }
    return b;
}

static void test_lora_safetensors_and_gguf_loader() {
    fs::path tmp = fs::temp_directory_path() / ("helios_test_lora_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp);

    // 1. CLI spec parser
    auto sp = halo::parse_lora_cli_spec("/models/my_lora.safetensors:0.75:coder");
    assert(sp.path == "/models/my_lora.safetensors" && std::fabs(sp.scale - 0.75f) < 1e-6f && sp.name == "coder");

    // 2. HuggingFace PEFT safetensors + adapter_config.json (r=2, alpha=4 -> scale=2.0)
    write_text(tmp / "adapter_config.json", "{\"r\": 2, \"lora_alpha\": 4.0, \"peft_type\": \"LORA\"}");
    std::vector<float> A = {1.0f, 0.5f, -0.5f, 2.0f,   0.0f, 1.0f, 1.0f, -1.0f}; // [2, 4]
    std::vector<float> B = {0.5f, -1.0f,   2.0f, 0.25f,   -0.5f, 0.5f};          // [3, 2]
    write_minimal_safetensors(tmp / "adapter_model.safetensors", {
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight", "F32", {2, 4}, to_f32_bytes(A)},
        {"base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight", "BF16", {3, 2}, to_bf16_bytes(B)},
    });

    halo::LoraAdapter ad;
    std::string err;
    assert(ad.load(tmp.string(), 0.5f, "peft_test", &err));
    assert(ad.name == "peft_test" && ad.format == "safetensors");
    assert(ad.modules.size() == 1 && ad.min_rank == 2 && ad.max_rank == 2);
    assert(ad.modules[0].target == "blk.0.attn_q.weight");
    assert(std::fabs(ad.modules[0].scale - 2.0f) < 1e-5f);

    // Exact FP32 reference check: X=[1, 2, 3, 4], strength=0.5 -> eff = 0.5 * 2.0 = 1.0
    // tmp = A*X = [1 + 1 - 1.5 + 8, 0 + 2 + 3 - 4] = [8.5, 1.0]
    // dY = B*tmp = [4.25 - 1.0, 17.0 + 0.25, -4.25 + 0.5] = [3.25, 17.25, -3.75]
    float X[4] = {1.0f, 2.0f, 3.0f, 4.0f};
    float Y[3] = {10.0f, 20.0f, 30.0f};
    ad.modules[0].apply_cpu(X, Y, 1, 0.5f);
    assert(std::fabs(Y[0] - 13.25f) < 1e-3f);
    assert(std::fabs(Y[1] - 37.25f) < 1e-3f);
    assert(std::fabs(Y[2] - 26.25f) < 1e-3f);

    // 3. Synthetic GGUF v3 LoRA file
    fs::path gpath = tmp / "synth.gguf";
    {
        std::ofstream ofs(gpath, std::ios::binary);
        auto w_u32 = [&](uint32_t v) { ofs.write(reinterpret_cast<const char*>(&v), 4); };
        auto w_u64 = [&](uint64_t v) { ofs.write(reinterpret_cast<const char*>(&v), 8); };
        auto w_f32 = [&](float v)    { ofs.write(reinterpret_cast<const char*>(&v), 4); };
        auto w_str = [&](const std::string& s) { w_u64(s.size()); ofs.write(s.data(), std::streamsize(s.size())); };
        ofs.write("GGUF", 4);
        w_u32(3); // version 3
        w_u64(2); // 2 tensors
        w_u64(1); // 1 kv
        w_str("adapter.lora.alpha"); w_u32(6); w_f32(6.0f); // F32 alpha=6 -> scale = 6/2 = 3.0
        w_str("blk.3.ssm_out.weight.lora_a"); w_u32(2); w_u64(4); w_u64(2); w_u32(0); w_u64(0);
        w_str("blk.3.ssm_out.weight.lora_b"); w_u32(2); w_u64(2); w_u64(3); w_u32(0); w_u64(32);
        // Align to 32 bytes
        size_t cur = size_t(ofs.tellp());
        size_t pad = (32 - (cur % 32)) % 32;
        std::vector<char> zeros(pad, 0);
        if (pad) ofs.write(zeros.data(), std::streamsize(pad));
        ofs.write(reinterpret_cast<const char*>(A.data()), 32);
        ofs.write(reinterpret_cast<const char*>(B.data()), 24);
    }
    halo::LoraAdapter gad;
    assert(gad.load(gpath.string(), 1.0f, "", &err));
    assert(gad.format == "gguf" && gad.modules.size() == 1);
    assert(gad.modules[0].target == "blk.3.ssm_out.weight");
    assert(std::fabs(gad.modules[0].scale - 3.0f) < 1e-5f);

    fs::remove_all(tmp);
    fprintf(stderr, "[PASS] test_lora_safetensors_and_gguf_loader (PEFT safetensors + GGUF v3 + HF->GGUF map + FP32 parity)\n");
}

static void test_qwen3_tts_pipeline_and_speech_api() {
    fs::path tmp = fs::temp_directory_path() / ("helios_test_tts_" + std::to_string(::getpid()));
    fs::remove_all(tmp);
    fs::create_directories(tmp / "speech_tokenizer");

    // Tiny synthetic Qwen3-TTS model (H=16, F=32, 2H/2KV/8HD, 1 talker L, 1 pred L, 4 code groups, 1 dec L)
    const int H = 16, TH = 16, F = 32, nH = 2, nKV = 2, HD = 8, G = 4;
    const int TV = 64, CV = 32, PV = 16, CB_SZ = 16, CB_DIM = 8, DH = 16, DL = 16, DD = 16, DF = 32;
    write_text(tmp / "config.json", R"JSON({
      "tts_model_type": "custom_voice",
      "im_start_token_id": 10, "im_end_token_id": 11,
      "tts_pad_token_id": 12, "tts_bos_token_id": 13, "tts_eos_token_id": 14,
      "talker_config": {
        "vocab_size": 32, "text_vocab_size": 64, "hidden_size": 16, "text_hidden_size": 16,
        "intermediate_size": 32, "num_hidden_layers": 1, "num_attention_heads": 2,
        "num_key_value_heads": 2, "head_dim": 8, "num_code_groups": 4,
        "codec_eos_token_id": 20, "codec_bos_id": 19, "codec_pad_id": 18,
        "codec_think_id": 21, "codec_nothink_id": 22, "codec_think_bos_id": 23, "codec_think_eos_id": 24,
        "spk_id": {"ryan": 25, "serena": 26},
        "codec_language_id": {"english": 27},
        "code_predictor_config": {
          "vocab_size": 16, "hidden_size": 16, "intermediate_size": 32,
          "num_hidden_layers": 1, "num_attention_heads": 2, "num_key_value_heads": 2, "head_dim": 8
        }
      }
    })JSON");
    write_text(tmp / "speech_tokenizer/config.json", R"JSON({
      "output_sample_rate": 24000,
      "decoder_config": {
        "codebook_size": 16, "codebook_dim": 16, "hidden_size": 16, "latent_dim": 16,
        "decoder_dim": 16, "intermediate_size": 32, "num_hidden_layers": 1,
        "num_attention_heads": 2, "head_dim": 8, "sliding_window": 16
      }
    })JSON");
    write_text(tmp / "vocab.json", "{\"H\":0,\"e\":1,\"l\":2,\"o\":3,\"a\":4,\"s\":5,\"i\":6,\"t\":7,\"n\":8,\"\\n\":9}");
    write_text(tmp / "merges.txt", "#version: 0.2\n");

    auto fill_bf16 = [](size_t n, float v) { return to_bf16_bytes(std::vector<float>(n, v)); };
    auto fill_f32  = [](size_t n, float v) { return to_f32_bytes(std::vector<float>(n, v)); };

    std::vector<std::tuple<std::string, std::string, std::vector<int64_t>, std::vector<uint8_t>>> mt, dt;
    mt.push_back({"talker.model.text_embedding.weight", "BF16", {TV, TH}, fill_bf16(TV * TH, 0.05f)});
    mt.push_back({"talker.model.codec_embedding.weight", "BF16", {CV, H}, fill_bf16(CV * H, 0.05f)});
    mt.push_back({"talker.text_projection.linear_fc1.weight", "BF16", {TH, TH}, fill_bf16(TH * TH, 0.02f)});
    mt.push_back({"talker.text_projection.linear_fc1.bias", "F32", {TH}, fill_f32(TH, 0.0f)});
    mt.push_back({"talker.text_projection.linear_fc2.weight", "BF16", {H, TH}, fill_bf16(H * TH, 0.02f)});
    mt.push_back({"talker.text_projection.linear_fc2.bias", "F32", {H}, fill_f32(H, 0.0f)});
    mt.push_back({"talker.model.norm.weight", "F32", {H}, fill_f32(H, 1.0f)});
    mt.push_back({"talker.codec_head.weight", "BF16", {CV, H}, fill_bf16(CV * H, 0.01f)});
    auto add_qwen_layer = [&](const std::string& p) {
        mt.push_back({p + "input_layernorm.weight", "F32", {H}, fill_f32(H, 1.0f)});
        mt.push_back({p + "post_attention_layernorm.weight", "F32", {H}, fill_f32(H, 1.0f)});
        mt.push_back({p + "self_attn.q_norm.weight", "F32", {HD}, fill_f32(HD, 1.0f)});
        mt.push_back({p + "self_attn.k_norm.weight", "F32", {HD}, fill_f32(HD, 1.0f)});
        mt.push_back({p + "self_attn.q_proj.weight", "BF16", {nH * HD, H}, fill_bf16(nH * HD * H, 0.02f)});
        mt.push_back({p + "self_attn.k_proj.weight", "BF16", {nKV * HD, H}, fill_bf16(nKV * HD * H, 0.02f)});
        mt.push_back({p + "self_attn.v_proj.weight", "BF16", {nKV * HD, H}, fill_bf16(nKV * HD * H, 0.02f)});
        mt.push_back({p + "self_attn.o_proj.weight", "BF16", {H, nH * HD}, fill_bf16(H * nH * HD, 0.02f)});
        mt.push_back({p + "mlp.gate_proj.weight", "BF16", {F, H}, fill_bf16(F * H, 0.02f)});
        mt.push_back({p + "mlp.up_proj.weight", "BF16", {F, H}, fill_bf16(F * H, 0.02f)});
        mt.push_back({p + "mlp.down_proj.weight", "BF16", {H, F}, fill_bf16(H * F, 0.02f)});
    };
    add_qwen_layer("talker.model.layers.0.");
    add_qwen_layer("talker.code_predictor.model.layers.0.");
    mt.push_back({"talker.code_predictor.model.norm.weight", "F32", {H}, fill_f32(H, 1.0f)});
    for (int g = 0; g + 1 < G; ++g) {
        mt.push_back({"talker.code_predictor.lm_head." + std::to_string(g) + ".weight", "BF16", {PV, H}, fill_bf16(PV * H, 0.01f)});
        mt.push_back({"talker.code_predictor.model.codec_embedding." + std::to_string(g) + ".weight", "BF16", {PV, H}, fill_bf16(PV * H, 0.02f)});
    }
    write_minimal_safetensors(tmp / "model.safetensors", mt);

    // SpeechTokenizer decoder safetensors (use single upsample ratio/rate? Note defaults upsample_ratios={2,2}, upsample_rates={8,5,4,3} -> 1920 samples/frame!)
    dt.push_back({"decoder.quantizer.rvq_first.vq.layers.0._codebook.embedding_sum", "F32", {CB_SZ, CB_DIM}, fill_f32(CB_SZ * CB_DIM, 0.1f)});
    dt.push_back({"decoder.quantizer.rvq_first.vq.layers.0._codebook.cluster_usage", "F32", {CB_SZ}, fill_f32(CB_SZ, 1.0f)});
    for (int g = 0; g + 1 < G; ++g) {
        dt.push_back({"decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook.embedding_sum", "F32", {CB_SZ, CB_DIM}, fill_f32(CB_SZ * CB_DIM, 0.1f)});
        dt.push_back({"decoder.quantizer.rvq_rest.vq.layers." + std::to_string(g) + "._codebook.cluster_usage", "F32", {CB_SZ}, fill_f32(CB_SZ, 1.0f)});
    }
    dt.push_back({"decoder.quantizer.rvq_first.output_proj.weight", "BF16", {DH, CB_DIM}, fill_bf16(DH * CB_DIM, 0.05f)});
    dt.push_back({"decoder.quantizer.rvq_rest.output_proj.weight",  "BF16", {DH, CB_DIM}, fill_bf16(DH * CB_DIM, 0.05f)});
    dt.push_back({"decoder.pre_conv.conv.weight", "F32", {DL, DH, 3}, fill_f32(DL * DH * 3, 0.02f)});
    dt.push_back({"decoder.pre_conv.conv.bias", "F32", {DL}, fill_f32(DL, 0.0f)});
    dt.push_back({"decoder.pre_transformer.input_proj.weight", "BF16", {DH, DL}, fill_bf16(DH * DL, 0.02f)});
    dt.push_back({"decoder.pre_transformer.input_proj.bias", "F32", {DH}, fill_f32(DH, 0.0f)});
    dt.push_back({"decoder.pre_transformer.norm.weight", "F32", {DH}, fill_f32(DH, 1.0f)});
    dt.push_back({"decoder.pre_transformer.output_proj.weight", "BF16", {DL, DH}, fill_bf16(DL * DH, 0.02f)});
    dt.push_back({"decoder.pre_transformer.output_proj.bias", "F32", {DL}, fill_f32(DL, 0.0f)});
    {
        std::string p = "decoder.pre_transformer.layers.0";
        dt.push_back({p + ".input_layernorm.weight", "F32", {DH}, fill_f32(DH, 1.0f)});
        dt.push_back({p + ".post_attention_layernorm.weight", "F32", {DH}, fill_f32(DH, 1.0f)});
        dt.push_back({p + ".self_attn_layer_scale.scale", "F32", {DH}, fill_f32(DH, 0.01f)});
        dt.push_back({p + ".mlp_layer_scale.scale", "F32", {DH}, fill_f32(DH, 0.01f)});
        dt.push_back({p + ".self_attn.q_proj.weight", "BF16", {DH, DH}, fill_bf16(DH * DH, 0.02f)});
        dt.push_back({p + ".self_attn.k_proj.weight", "BF16", {DH, DH}, fill_bf16(DH * DH, 0.02f)});
        dt.push_back({p + ".self_attn.v_proj.weight", "BF16", {DH, DH}, fill_bf16(DH * DH, 0.02f)});
        dt.push_back({p + ".self_attn.o_proj.weight", "BF16", {DH, DH}, fill_bf16(DH * DH, 0.02f)});
        dt.push_back({p + ".mlp.gate_proj.weight", "BF16", {DF, DH}, fill_bf16(DF * DH, 0.02f)});
        dt.push_back({p + ".mlp.up_proj.weight", "BF16", {DF, DH}, fill_bf16(DF * DH, 0.02f)});
        dt.push_back({p + ".mlp.down_proj.weight", "BF16", {DH, DF}, fill_bf16(DH * DF, 0.02f)});
    }
    for (int s = 0; s < 2; ++s) {
        std::string p = "decoder.upsample." + std::to_string(s);
        dt.push_back({p + ".0.conv.weight", "F32", {DL, DL, 2}, fill_f32(DL * DL * 2, 0.01f)});
        dt.push_back({p + ".0.conv.bias", "F32", {DL}, fill_f32(DL, 0.0f)});
        dt.push_back({p + ".1.dwconv.conv.weight", "F32", {DL, 1, 7}, fill_f32(DL * 7, 0.01f)});
        dt.push_back({p + ".1.dwconv.conv.bias", "F32", {DL}, fill_f32(DL, 0.0f)});
        dt.push_back({p + ".1.norm.weight", "F32", {DL}, fill_f32(DL, 1.0f)});
        dt.push_back({p + ".1.norm.bias", "F32", {DL}, fill_f32(DL, 0.0f)});
        dt.push_back({p + ".1.gamma", "F32", {DL}, fill_f32(DL, 0.1f)});
        dt.push_back({p + ".1.pwconv1.weight", "BF16", {DL * 4, DL}, fill_bf16(DL * 4 * DL, 0.01f)});
        dt.push_back({p + ".1.pwconv1.bias", "F32", {DL * 4}, fill_f32(DL * 4, 0.0f)});
        dt.push_back({p + ".1.pwconv2.weight", "BF16", {DL, DL * 4}, fill_bf16(DL * DL * 4, 0.01f)});
        dt.push_back({p + ".1.pwconv2.bias", "F32", {DL}, fill_f32(DL, 0.0f)});
    }
    dt.push_back({"decoder.decoder.0.conv.weight", "F32", {DD, DL, 7}, fill_f32(DD * DL * 7, 0.01f)});
    dt.push_back({"decoder.decoder.0.conv.bias", "F32", {DD}, fill_f32(DD, 0.0f)});
    const int rates[4] = {8, 5, 4, 3};
    int ch = DD;
    for (int b = 0; b < 4; ++b) {
        int out_c = ch / 2;
        std::string p = "decoder.decoder." + std::to_string(b + 1) + ".block";
        dt.push_back({p + ".0.alpha", "F32", {ch}, fill_f32(ch, 0.0f)});
        dt.push_back({p + ".0.beta", "F32", {ch}, fill_f32(ch, 0.0f)});
        dt.push_back({p + ".1.conv.weight", "F32", {ch, out_c, rates[b] * 2}, fill_f32(ch * out_c * rates[b] * 2, 0.01f)});
        dt.push_back({p + ".1.conv.bias", "F32", {out_c}, fill_f32(out_c, 0.0f)});
        for (int u = 0; u < 3; ++u) {
            std::string up = p + "." + std::to_string(u + 2);
            dt.push_back({up + ".act1.alpha", "F32", {out_c}, fill_f32(out_c, 0.0f)});
            dt.push_back({up + ".act1.beta", "F32", {out_c}, fill_f32(out_c, 0.0f)});
            dt.push_back({up + ".conv1.conv.weight", "F32", {out_c, out_c, 7}, fill_f32(out_c * out_c * 7, 0.01f)});
            dt.push_back({up + ".conv1.conv.bias", "F32", {out_c}, fill_f32(out_c, 0.0f)});
            dt.push_back({up + ".act2.alpha", "F32", {out_c}, fill_f32(out_c, 0.0f)});
            dt.push_back({up + ".act2.beta", "F32", {out_c}, fill_f32(out_c, 0.0f)});
            dt.push_back({up + ".conv2.conv.weight", "F32", {out_c, out_c, 1}, fill_f32(out_c * out_c, 0.01f)});
            dt.push_back({up + ".conv2.conv.bias", "F32", {out_c}, fill_f32(out_c, 0.0f)});
        }
        ch = out_c;
    }
    dt.push_back({"decoder.decoder.5.alpha", "F32", {ch}, fill_f32(ch, 0.0f)});
    dt.push_back({"decoder.decoder.5.beta", "F32", {ch}, fill_f32(ch, 0.0f)});
    dt.push_back({"decoder.decoder.6.conv.weight", "F32", {1, ch, 7}, fill_f32(ch * 7, 0.05f)});
    dt.push_back({"decoder.decoder.6.conv.bias", "F32", {1}, fill_f32(1, 0.02f)});
    write_minimal_safetensors(tmp / "speech_tokenizer/model.safetensors", dt);

    // Load via NpuManager and invoke /v1/audio/voices and /v1/audio/speech (WAV + PCM)!
    halo::npu::NpuManager mgr;
    halo::npu::NpuConfig cfg;
    cfg.requested_models = {"qwen3-tts"};
    cfg.models_dir = tmp.parent_path().string();
    cfg.allow_without_hw = true;
    cfg.require_fclk_lock = false;
    assert(mgr.init(cfg, {}, {}));
    mgr.tts_model = std::make_unique<halo::npu::Qwen3TtsNpuModel>();
    assert(mgr.tts_model->load_dir(tmp.string(), &mgr.shared_xdna));

    auto vr = halo::OpenAIServer::handle_npu_request(mgr, "GET", "/v1/audio/voices", "");
    assert(vr.status == 200 && vr.body.find("\"ryan\"") != std::string::npos && vr.body.find("\"serena\"") != std::string::npos);

    auto wr = halo::OpenAIServer::handle_npu_request(mgr, "POST", "/v1/audio/speech",
        "{\"model\":\"qwen3-tts\",\"input\":\"Hello\",\"voice\":\"ryan\",\"language\":\"english\",\"response_format\":\"wav\",\"max_frames\":2,\"seed\":42}");
    assert(wr.status == 200 && wr.content_type == "audio/wav");
    assert(wr.body.size() == 44 + 2 * 1920 * 2); // 2 frames * 1920 samples/frame * 2 bytes/sample + 44B WAV header!
    assert(std::memcmp(wr.body.data(), "RIFF", 4) == 0 && std::memcmp(wr.body.data() + 8, "WAVE", 4) == 0);

    auto pr = halo::OpenAIServer::handle_npu_request(mgr, "POST", "/v1/audio/speech",
        "{\"model\":\"qwen3-tts\",\"input\":\"Hello\",\"voice\":\"serena\",\"response_format\":\"pcm\",\"speed\":2.0,\"max_frames\":2,\"seed\":42}");
    assert(pr.status == 200 && pr.content_type == "audio/pcm");
    assert(pr.body.size() == 1920 * 2); // speed=2.0 halves sample count!

    mgr.shutdown();
    fs::remove_all(tmp);
    fprintf(stderr, "[PASS] test_qwen3_tts_pipeline_and_speech_api (Talker + CodePredictor + 12Hz Vocoder + WAV/PCM + /v1/audio/voices)\n");
}

static void test_dflash_config_conv_and_candidate_selector() {
    // 1. Parse Qwen4-35B-A3B-Dflash2 config.json schema and verify SGLang +1 capture_layer_ids()
    const std::string cfg_json = R"({
      "hidden_size": 2048,
      "intermediate_size": 6144,
      "num_hidden_layers": 5,
      "num_attention_heads": 16,
      "num_key_value_heads": 8,
      "head_dim": 128,
      "vocab_size": 248320,
      "rms_norm_eps": 1e-6,
      "rope_theta": 10000000.0,
      "block_size": 8,
      "sliding_window": 4096,
      "dflash_config": {
        "target_layer_ids": [19, 23, 27, 31, 35],
        "mask_token_id": 248070,
        "conv_kernel_size": 4,
        "conv_group_size": 128,
        "selector_top_k": 16,
        "selector_rank": 256
      }
    })";
    halo::DFlashConfig cfg;
    std::string cfg_err;
    assert(halo::DFlashConfig::parse_json_str(cfg_json, cfg, &cfg_err));
    assert(cfg.hidden_size == 2048 && cfg.num_hidden_layers == 5 && cfg.block_size == 8);
    assert(cfg.num_predict() == 7 && cfg.conv_num_groups() == 16 && cfg.sliding_window == 4096);
    assert(cfg.selector_top_k == 16 && cfg.selector_rank == 256);
    auto caps = cfg.capture_layer_ids();
    assert(caps.size() == 5 && caps[0] == 20 && caps[1] == 24 && caps[2] == 28 && caps[3] == 32 && caps[4] == 36);

    // 2. Verify grouped_conv_cpu causal taps + side=0/side=1 offsets
    const int M = 4, H = 4, taps = 2, G = 2; // GS=2, NC=2*2*2=8
    std::vector<float> x = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12,
        13, 14, 15, 16
    };
    std::vector<float> base(2 * taps * H, 0.0f);
    // side=0: tap0=1.0, tap1=0.5; side=1: tap0=2.0, tap1=-0.25
    for (int c = 0; c < H; ++c) {
        base[0 * H + c] = 1.0f;
        base[1 * H + c] = 0.5f;
        base[2 * H + c] = 2.0f;
        base[3 * H + c] = -0.25f;
    }
    std::vector<float> coeff(M * 2 * taps * G, 0.0f);
    // At t=1, side=0, tap0, group1 += 0.25
    coeff[1 * 8 + 0 * G + 1] = 0.25f;
    std::vector<float> y0(M * H), y1(M * H);
    halo::DFlashCheckpoint::grouped_conv_cpu(x.data(), coeff.data(), base.data(), y0.data(), M, H, taps, G, 0);
    halo::DFlashCheckpoint::grouped_conv_cpu(x.data(), coeff.data(), base.data(), y1.data(), M, H, taps, G, 1);
    // t=0: only tap0 applies -> y0[0,:] = x[0,:]
    assert(std::fabs(y0[0] - 1.0f) < 1e-6f && std::fabs(y0[3] - 4.0f) < 1e-6f);
    // t=1, c=0 (g=0): 1.0*5 + 0.5*1 = 5.5; c=2 (g=1): (1.0+0.25)*7 + 0.5*3 = 10.25
    assert(std::fabs(y0[4 + 0] - 5.5f) < 1e-6f && std::fabs(y0[4 + 2] - 10.25f) < 1e-6f);
    // side=1, t=1, c=0: 2.0*5 - 0.25*1 = 9.75
    assert(std::fabs(y1[4 + 0] - 9.75f) < 1e-6f);

    // 3. Verify CandidateSelector greedy & sampled parity vs full KxK lattice + lossless q_probs sum-to-1
    halo::DFlashCheckpoint ckpt;
    ckpt.cfg.vocab_size = 16;
    ckpt.cfg.selector_top_k = 4;
    ckpt.cfg.selector_rank = 4;
    ckpt.cfg.block_size = 4; // 3 draft slots
    auto f32_to_bf16 = [](float v) -> uint16_t {
        uint32_t u = 0;
        std::memcpy(&u, &v, 4);
        u += 0x7FFFu + ((u >> 16) & 1u);
        return uint16_t(u >> 16);
    };
    std::vector<uint16_t> pred_cb(16 * 4), succ_cb(16 * 4);
    for (int v = 0; v < 16; ++v) {
        for (int r = 0; r < 4; ++r) {
            pred_cb[v * 4 + r] = f32_to_bf16(0.1f * float((v + r) % 7 - 3));
            succ_cb[v * 4 + r] = f32_to_bf16(0.2f * float((v * 3 + r) % 5 - 2));
        }
    }
    ckpt.sel_pred_codebook = pred_cb.data();
    ckpt.sel_succ_codebook = succ_cb.data();

    const int n_slots = 3, stride = 4;
    int32_t cand_ids[n_slots * stride] = {
        1, 2, 3, 4,
        5, 6, 7, 8,
        9, 10, 11, 12
    };
    float unary[n_slots * stride] = {
        1.5f, 1.4f, 0.2f, -0.5f,
        0.5f, 1.8f, 1.6f, 0.0f,
        2.1f, 0.9f, 0.4f, -1.0f
    };
    float proj_h[n_slots * 4] = {
        1.0f, -0.5f, 0.25f, 0.75f,
        -0.4f, 0.9f, 0.3f, -0.2f,
        0.6f, 0.2f, -0.8f, 0.5f
    };
    int32_t draft_g[3] = {}, draft_s[3] = {};
    float q_probs[3][32] = {};
    int32_t q_ids[3][32] = {};
    int q_K[3] = {};
    float confs[3] = {};
    std::mt19937_64 rng(12345);

    // Greedy check vs independent brute-force calculation
    ckpt.select_candidates_cpu(0, n_slots, cand_ids, unary, stride, proj_h, 0.0f, rng, draft_g, q_probs, q_ids, q_K, confs);
    int32_t ref_prev = 0;
    for (int e = 0; e < n_slots; ++e) {
        float best_sc = -1e30f;
        int32_t best_tok = -1;
        for (int c = 0; c < 4; ++c) {
            int32_t tok = cand_ids[e * stride + c];
            float dot = 0.0f;
            for (int r = 0; r < 4; ++r) {
                dot += halo::npu::bf16_to_f32_scalar(pred_cb[ref_prev * 4 + r]) *
                       proj_h[e * 4 + r] *
                       halo::npu::bf16_to_f32_scalar(succ_cb[tok * 4 + r]);
            }
            float sc = unary[e * stride + c] + dot;
            if (sc > best_sc) { best_sc = sc; best_tok = tok; }
        }
        assert(draft_g[e] == best_tok);
        assert(q_K[e] == 4);
        assert(confs[e] > 0.0f && confs[e] <= 1.0f);
        float psum = 0.0f;
        for (int c = 0; c < 4; ++c) psum += q_probs[e][c];
        assert(std::fabs(psum - 1.0f) < 1e-6f);
        ref_prev = best_tok;
    }

    // Sampled check: q_probs valid probability simplex, chosen token inside cand_ids, conf == q_probs[chosen]
    ckpt.select_candidates_cpu(0, n_slots, cand_ids, unary, stride, proj_h, 0.8f, rng, draft_s, q_probs, q_ids, q_K, confs);
    for (int e = 0; e < n_slots; ++e) {
        assert(q_K[e] == 4);
        float psum = 0.0f;
        bool found = false;
        for (int c = 0; c < 4; ++c) {
            assert(q_probs[e][c] >= 0.0f && q_probs[e][c] <= 1.0f);
            psum += q_probs[e][c];
            if (q_ids[e][c] == draft_s[e]) {
                found = true;
                assert(std::fabs(confs[e] - q_probs[e][c]) < 1e-6f);
            }
        }
        assert(found && std::fabs(psum - 1.0f) < 1e-5f);
    }
    fprintf(stderr, "[PASS] test_dflash_config_conv_and_candidate_selector (config JSON, +1 taps, grouped conv, CandidateSelector greedy/sampled)\n");
}

static void test_q5_1_q8_0_and_multipart_gguf() {
    // 1. Q5_1 host dequant parity (32 elements, testing both low 4 bits and high 5th bit in qh)
    halo::block_q5_1 blk{};
    blk.d = halo::fp32_to_fp16_host(0.25f);
    blk.m = halo::fp32_to_fp16_host(-1.5f);
    uint32_t qh = 0;
    float expected[32];
    for (int i = 0; i < 16; ++i) {
        int q_lo = (i * 3 + 1) & 31;
        int q_hi = (i * 5 + 7) & 31;
        blk.qs[i] = uint8_t((q_lo & 0xF) | ((q_hi & 0xF) << 4));
        if (q_lo & 16) qh |= (1u << i);
        if (q_hi & 16) qh |= (1u << (i + 16));
        expected[i]      = 0.25f * float(q_lo) - 1.5f;
        expected[i + 16] = 0.25f * float(q_hi) - 1.5f;
    }
    std::memcpy(blk.qh, &qh, 4);
    float out_q5[32] = {};
    halo::dequant_row_q5_1_host(&blk, out_q5, 32);
    for (int i = 0; i < 32; ++i) {
        assert(std::fabs(out_q5[i] - expected[i]) < 1e-5f);
    }

    // 2. Q8_0 host quantize -> dequant round-trip
    float src_q8[64];
    for (int i = 0; i < 64; ++i) src_q8[i] = std::sin(float(i) * 0.23f) * 1.75f;
    std::vector<uint8_t> q8_bytes(halo::ggml_row_bytes(halo::GGML_Q8_0, 64));
    halo::quantize_row_q8_0_host(src_q8, q8_bytes.data(), 64);
    float dec_q8[64] = {};
    halo::dequant_row_q8_0_host(q8_bytes.data(), dec_q8, 64);
    float max_q8_err = 0.0f;
    for (int i = 0; i < 64; ++i) max_q8_err = std::max(max_q8_err, std::fabs(src_q8[i] - dec_q8[i]));
    assert(max_q8_err < 0.02f);

    // 3. BF16 host dequant exactness
    uint16_t bf16_in[4] = {0x3F80u, 0xC000u, 0x3FC0u, 0x0000u}; // 1.0, -2.0, 1.5, 0.0
    float bf16_out[4] = {};
    halo::dequant_row_bf16_host(bf16_in, bf16_out, 4);
    assert(bf16_out[0] == 1.0f && bf16_out[1] == -2.0f && bf16_out[2] == 1.5f && bf16_out[3] == 0.0f);

    // 4. Multi-part split GGUF auto-discovery + skip_ple_shard + open_merge sidecar MTP
    auto write_tiny_gguf = [](const fs::path& path,
                              const std::vector<std::pair<std::string, uint64_t>>& u64_kvs,
                              const std::vector<std::pair<std::string, std::vector<float>>>& tensors) {
        fs::create_directories(path.parent_path());
        std::ofstream f(path, std::ios::binary);
        assert(f.is_open());
        auto wu32 = [&](uint32_t v) { f.write(reinterpret_cast<const char*>(&v), 4); };
        auto wu64 = [&](uint64_t v) { f.write(reinterpret_cast<const char*>(&v), 8); };
        auto wstr = [&](const std::string& s) { wu64(s.size()); f.write(s.data(), s.size()); };
        wu32(0x46554747u); // "GGUF"
        wu32(3u);          // version 3
        wu64(tensors.size());
        wu64(u64_kvs.size());
        for (const auto& kv : u64_kvs) {
            wstr(kv.first);
            wu32(4u); // UINT32
            wu32(uint32_t(kv.second));
        }
        uint64_t off = 0;
        for (const auto& t : tensors) {
            wstr(t.first);
            wu32(1u); // n_dims = 1
            wu64(t.second.size());
            wu32(halo::GGML_F32);
            wu64(off);
            off += t.second.size() * sizeof(float);
            off = (off + 31ULL) & ~31ULL;
        }
        uint64_t pos = uint64_t(f.tellp());
        uint64_t pad = ((pos + 31ULL) & ~31ULL) - pos;
        std::vector<char> z(32, 0);
        if (pad) f.write(z.data(), pad);
        for (const auto& t : tensors) {
            f.write(reinterpret_cast<const char*>(t.second.data()), t.second.size() * sizeof(float));
            size_t nb = t.second.size() * sizeof(float);
            size_t tpad = ((nb + 31ULL) & ~31ULL) - nb;
            if (tpad) f.write(z.data(), tpad);
        }
        f.close();
    };

    fs::path tmp = fs::temp_directory_path() / "helios_multipart_gguf_test";
    fs::remove_all(tmp);
    fs::path p1  = tmp / "q38-00001-of-00003.gguf";
    fs::path p2  = tmp / "q38-00002-of-00003.gguf";
    fs::path p3  = tmp / "q38-00003-of-00003.gguf";
    fs::path mtp = tmp / "mtp-q38.gguf";
    write_tiny_gguf(p1,  {{"qwen4exp.embedding_length", 2560}, {"split.count", 3}}, {{"blk.0.w", {1.25f, 2.5f, 3.75f, 4.0f}}});
    write_tiny_gguf(p2,  {}, {{"blk.1.w", {9.0f, -8.5f, 7.25f, 6.0f}}});
    write_tiny_gguf(p3,  {}, {{"per_layer_token_embd.weight", {42.0f, 43.0f}}});
    write_tiny_gguf(mtp, {}, {{"blk.48.nextn.eh_proj.weight", {-1.0f, 0.5f, 2.0f, -3.5f}}});

    halo::GGUFFile gf;
    gf.open(p1.string(), true, true, /*skip_ple_shard=*/true);
    assert(gf.parts.size() == 2); // skipped shard 3 (PLE-only)!
    assert(gf.has("blk.0.w") && gf.has("blk.1.w"));
    assert(!gf.has("per_layer_token_embd.weight"));
    assert(gf.kv_u64.at("qwen4exp.embedding_length") == 2560);

    gf.open_merge(mtp.string());
    assert(gf.parts.size() == 3);
    assert(gf.has("blk.48.nextn.eh_proj.weight"));
    const float* d0 = reinterpret_cast<const float*>(gf.get("blk.0.w").data);
    const float* d1 = reinterpret_cast<const float*>(gf.get("blk.1.w").data);
    const float* dm = reinterpret_cast<const float*>(gf.get("blk.48.nextn.eh_proj.weight").data);
    assert(d0[0] == 1.25f && d0[3] == 4.0f);
    assert(d1[0] == 9.0f  && d1[1] == -8.5f);
    assert(dm[0] == -1.0f && dm[3] == -3.5f);
    assert(gf.file_size == fs::file_size(p1) + fs::file_size(p2) + fs::file_size(mtp));

    gf.release_data_mmaps();
    for (const auto& pt : gf.parts) {
        assert(pt.mapped == nullptr);
    }
    fs::remove_all(tmp);
    fprintf(stderr, "[PASS] test_q5_1_q8_0_and_multipart_gguf (Q5_1, Q8_0, BF16, split GGUF + skip_ple_shard + open_merge)\n");
}

static void test_log_ring_and_progress_parser() {
    halo::LogRingBuffer ring(64, 64);
    int cb_count = 0;
    std::string last_src, last_line;
    uint64_t lid = ring.add_listener([&](const halo::LogEntry& e) {
        cb_count++;
        last_src = e.source;
        last_line = e.line;
    });
    for (int i = 0; i < 80; ++i) {
        ring.push(i % 2 == 0 ? "hub" : "qwen4", "line " + std::to_string(i));
    }
    assert(cb_count == 80);
    assert(last_src == "qwen4" && last_line == "line 79");
    auto all = ring.recent("", 100);
    assert(all.size() == 64);
    assert(all.front().line == "line 16" && all.back().line == "line 79");
    auto only_hub = ring.recent("hub", 10);
    assert(only_hub.size() == 10);
    for (const auto& e : only_hub) assert(e.source == "hub");
    ring.remove_listener(lid);

    // Load progress parser
    auto p1 = halo::parse_worker_load_progress("Mode 1 PLE NVMe cache active");
    assert(p1.matched && p1.pct == 15);
    auto p2 = halo::parse_worker_load_progress("repacked dense weights in 0.8s");
    assert(p2.matched && p2.pct == 30);
    auto p3 = halo::parse_worker_load_progress("repacked 256 MoE experts");
    assert(p3.matched && p3.pct == 82);
    auto p4 = halo::parse_worker_load_progress("loaded 48 layers");
    assert(p4.matched && p4.pct == 92);
    auto p5 = halo::parse_worker_load_progress("OpenAI server listening on http://127.0.0.1:41234");
    assert(p5.matched && p5.pct == 100);
    fprintf(stderr, "[PASS] test_log_ring_and_progress_parser (ring cap, source filter, listener, progress stages)\n");
}

static void test_hub_config_roundtrip_scan_and_llama_swap_import() {
    fs::path tmp = "/tmp/halo_hub_cfg_" + std::to_string(::getpid());
    fs::remove_all(tmp);
    fs::create_directories(tmp / "models" / "qwen3.8-flash-next");
    fs::create_directories(tmp / "models" / "qwen4-35b");
    fs::create_directories(tmp / "models" / "dflash2-q4");

    // Create synthetic files for directory scanner
    write_text(tmp / "models" / "qwen3.8-flash-next" / "Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf", "gguf1");
    write_text(tmp / "models" / "qwen3.8-flash-next" / "Qwen3.8-Flash-Next-Q4_K_M-00002-of-00003.gguf", "gguf2");
    write_text(tmp / "models" / "qwen3.8-flash-next" / "Qwen3.8-Flash-Next-Q4_K_M-00003-of-00003.gguf", "gguf3");
    write_text(tmp / "models" / "qwen3.8-flash-next" / "mtp-qwen3.8.gguf", "mtp");
    write_text(tmp / "models" / "qwen3.8-flash-next" / "mmproj-qwen3.8-BF16.gguf", "mmproj");
    write_text(tmp / "models" / "qwen4-35b" / "Qwen4-35B-A3B-Q4_K_M.gguf", "q4");
    write_text(tmp / "models" / "dflash2-q4" / "config.json", "{\"dflash\":true}");
    write_text(tmp / "models" / "dflash2-q4" / "model.safetensors", "st");

    auto scanned = halo::scan_models_directory((tmp / "models").string());
    assert(scanned.size() == 2);
    bool found_q38 = false, found_q4 = false;
    for (const auto& s : scanned) {
        if (s.suggested_id.find("qwen3.8") != std::string::npos) {
            found_q38 = true;
            assert(!s.mtp_path.empty() && !s.mmproj_path.empty());
        }
        if (s.suggested_id.find("qwen4") != std::string::npos) {
            found_q4 = true;
        }
    }
    assert(found_q38 && found_q4);

    // Atomic save + reload roundtrip
    halo::HubConfig cfg;
    cfg.ram_headroom_gb = 7.5;
    cfg.models_scan_dir = (tmp / "models").string();
    halo::ModelProfile p;
    p.id = "qwen3.8-flash-next";
    p.display_name = "Qwen 3.8 Flash Next";
    p.aliases = {"qwen3.8", "flash"};
    p.runner = "helios";
    p.tier = "heavy";
    p.exclusive_group = "chat-llm";
    p.estimated_ram_gb = 70.0;
    p.context_length = 262144;
    p.model_path = (tmp / "models" / "qwen3.8-flash-next" / "Qwen3.8-Flash-Next-Q4_K_M-00001-of-00003.gguf").string();
    p.mtp_path = (tmp / "models" / "qwen3.8-flash-next" / "mtp-qwen3.8.gguf").string();
    p.mmproj_path = (tmp / "models" / "qwen3.8-flash-next" / "mmproj-qwen3.8-BF16.gguf").string();
    p.cap_vision = true;
    p.evict_hook = {"POST", "http://127.0.0.1:8188/free", "{\"unload_models\":true}"};
    p.use_model_name = "qwen3.8-canonical";
    p.strip_params = {"temperature"};
    halo::JsonVal ovt; ovt.type = halo::JsonVal::J_NUM; ovt.num = 1.0;
    p.override_params["temperature"] = ovt;
    cfg.models.push_back(p);

    std::string err;
    assert(cfg.validate(err));
    fs::path cfg_path = tmp / "helios.json";
    assert(halo::save_hub_config_file_atomic(cfg_path.string(), cfg, err));
    halo::HubConfig loaded;
    assert(halo::load_hub_config_file(cfg_path.string(), loaded, err));
    assert(std::fabs(loaded.ram_headroom_gb - 7.5) < 1e-6);
    assert(loaded.models.size() == 1);
    assert(loaded.find_by_id_or_alias("flash") != nullptr);
    assert(loaded.models[0].context_length == 262144);
    assert(loaded.models[0].evict_hook.active() && loaded.models[0].evict_hook.method == "POST");
    assert(loaded.models[0].use_model_name == "qwen3.8-canonical");
    assert(loaded.models[0].strip_params.size() == 1 && loaded.models[0].override_params.count("temperature") == 1);

    // Import llama-swap YAML
    std::string yaml =
        "models:\n"
        "  qwen4-helios:\n"
        "    proxy: http://helios:8090\n"
        "    aliases:\n"
        "      - qwen4\n"
        "      - default\n"
        "    ttl: 0\n"
        "  llama-coder:\n"
        "    cmd: /usr/local/bin/llama-server -m /models/coder.gguf --port ${PORT}\n"
        "    ttl: 600\n"
        "  comfyui:\n"
        "    proxy: http://comfyui:8188\n"
        "    cmdStop: curl -X POST http://comfyui:8188/free\n";
    auto imported = halo::import_llama_swap_yaml(yaml);
    assert(imported.models.size() == 3);
    assert(imported.find_by_id_or_alias("qwen4") != nullptr);
    assert(imported.find_by_id_or_alias("qwen4-helios")->runner == "proxy");
    assert(imported.find_by_id_or_alias("llama-coder")->runner == "command");
    assert(imported.find_by_id_or_alias("llama-coder")->ttl_seconds == 600);

    fs::remove_all(tmp);
    fprintf(stderr, "[PASS] test_hub_config_roundtrip_scan_and_llama_swap_import (scanner, atomic JSON, YAML import)\n");
}

static void test_orchestrator_eviction_planner_and_command_proxy(const char* self_exe) {
    // 1. Test compute_eviction_plan across tiers, pinned, exclusive_group, and RAM headroom LRU
    std::vector<halo::EvictionCandidate> resident = {
        {"qwen4-35b",    "standard", "chat-llm", 32.0, 1000, false},
        {"embed-npu",    "cpu_npu",  "",          1.2,  500, false},
        {"flux-light",   "light",    "vision",   10.0,  800, false},
        {"pinned-guard", "light",    "guard",     4.0,  200, true},
    };
    halo::ModelProfile incoming;
    incoming.id = "qwen3.8-flash-next";
    incoming.tier = "heavy";
    incoming.exclusive_group = "chat-llm";
    incoming.estimated_ram_gb = 70.0;

    // Available = 50 GB, headroom = 6 GB -> need 76 GB.
    // Evicting qwen4-35b (32 GB) gives 82 GB >= 76 GB -> flux-light & embed-npu & pinned-guard stay!
    auto plan1 = halo::compute_eviction_plan(incoming, resident, 50.0, 6.0);
    assert(plan1.size() == 1 && plan1[0] == "qwen4-35b");

    // Available = 38 GB, headroom = 6 GB -> need 76 GB.
    // Evicting qwen4-35b (32 GB) gives 70 GB < 76 GB -> must also LRU-evict flux-light (10 GB -> 80 GB), NOT embed-npu or pinned-guard!
    auto plan2 = halo::compute_eviction_plan(incoming, resident, 38.0, 6.0);
    assert(plan2.size() == 2 && plan2[0] == "qwen4-35b" && plan2[1] == "flux-light");

    // 2. Real process spawn + health poll + streaming HTTP proxy + clean unload via ModelOrchestrator
    halo::HubConfig cfg;
    cfg.ram_headroom_gb = 0.0;
    halo::ModelProfile mock_m;
    mock_m.id = "mock-echo";
    mock_m.aliases = {"echo-alias"};
    mock_m.runner = "command";
    mock_m.tier = "light";
    mock_m.estimated_ram_gb = 0.05;
    mock_m.command = std::string(self_exe) + " --mock-http-worker ${PORT}";
    mock_m.health_path = "/health";
    mock_m.startup_timeout_s = 10;
    mock_m.stop_grace_s = 3;
    cfg.models.push_back(mock_m);

    halo::ModelOrchestrator orch;
    orch.mem_reader = []() {
        halo::HostMemInfo mi; mi.total_gb = 128.0; mi.available_gb = 96.0; mi.used_gb = 32.0; return mi;
    };
    orch.init(self_exe, "", cfg);

    std::string resolved = orch.resolve_model_id("echo-alias");
    assert(resolved == "mock-echo");

    // Acquire triggers load + health poll
    auto lease = orch.acquire("echo-alias");
    assert(lease.ok && lease.model_id == "mock-echo" && lease.port > 0);

    // Verify status JSON shows ready + valid PID + port
    std::string st_json = orch.models_status_json();
    halo::JsonParser jp{st_json, 0};
    halo::JsonVal stv = jp.parse();
    assert(stv.type == halo::JsonVal::J_OBJ && stv.has("models"));
    const auto& marr = stv.at("models").arr;
    assert(marr.size() == 1);
    assert(marr[0].at("state").str == "ready");
    assert(int(marr[0].at("pid").num) > 0);
    assert(int(marr[0].at("port").num) == lease.port);

    // Proxy a streaming SSE request through an ephemeral local socket pair
    int sp[2];
    assert(::socketpair(AF_UNIX, SOCK_STREAM, 0, sp) == 0);
    bool ok = halo::http_proxy_stream(sp[0], lease.host, lease.port, "POST", "/v1/chat/completions",
                                      {{"Content-Type", "application/json"}},
                                      "{\"model\":\"echo-alias\",\"stream\":true}");
    orch.release(lease.model_id);
    ::shutdown(sp[0], SHUT_WR);
    assert(ok);

    std::string proxied;
    char buf[1024];
    ssize_t n;
    while ((n = ::recv(sp[1], buf, sizeof(buf), 0)) > 0) proxied.append(buf, size_t(n));
    ::close(sp[0]);
    ::close(sp[1]);
    assert(proxied.find("200 OK") != std::string::npos);
    assert(proxied.find("data: {\"ok\":true,\"echo\":") != std::string::npos);
    assert(proxied.find("data: [DONE]") != std::string::npos);

    // Unload cleanly
    assert(orch.unload_model("mock-echo", false));
    orch.shutdown();
    fprintf(stderr, "[PASS] test_orchestrator_eviction_planner_and_command_proxy (eviction tiers/LRU + real child spawn + SSE proxy + unload)\n");
}

static void test_orchestrator_concurrent_load_unload_no_deadlock(const char* self_exe) {
    halo::HubConfig cfg;
    cfg.ram_headroom_gb = 0.0;
    auto make_mock = [&](const std::string& id) {
        halo::ModelProfile m;
        m.id = id;
        m.runner = "command";
        m.tier = "heavy";
        m.exclusive_group = "chat-llm";
        m.estimated_ram_gb = 30.0;
        m.command = std::string(self_exe) + " --mock-http-worker ${PORT}";
        m.health_path = "/health";
        m.startup_timeout_s = 15;
        m.stop_grace_s = 3;
        return m;
    };
    cfg.models = {make_mock("mock-a"), make_mock("mock-b")};

    halo::ModelOrchestrator orch;
    orch.mem_reader = []() { return halo::HostMemInfo{128.0, 96.0, 32.0, 0.0}; };
    orch.init(self_exe, "", cfg);

    // 1. Concurrent ensure_loaded + unload_model + cross-model swap in same exclusive_group
    //    must serialize cleanly without double-spawning or deadlocking mu_.
    std::atomic<int> ok_loads{0};
    std::vector<std::thread> racers;
    for (int i = 0; i < 4; ++i) {
        racers.emplace_back([&, i]() {
            std::string err;
            if (orch.ensure_loaded(i % 2 == 0 ? "mock-a" : "mock-b", err)) {
                ok_loads.fetch_add(1);
            }
        });
    }
    racers.emplace_back([&]() {
        std::this_thread::sleep_for(std::chrono::milliseconds(40));
        orch.unload_model("mock-a", false);
    });
    // Concurrently hammer models_status_json() to prove mu_ is never stalled
    std::atomic<bool> poll_done{false};
    std::thread poller([&]() {
        while (!poll_done.load()) {
            std::string s = orch.models_status_json();
            assert(s.find("\"models\"") != std::string::npos);
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
    });
    for (auto& t : racers) t.join();
    poll_done.store(true);
    poller.join();
    assert(ok_loads.load() >= 2);

    // Verify at most ONE exclusive_group model is READY at the end (no double-resident conflict)
    std::string st_json = orch.models_status_json();
    halo::JsonParser jp{st_json, 0};
    halo::JsonVal stv = jp.parse();
    int ready_cnt = 0;
    for (const auto& m : stv.at("models").arr) {
        if (m.at("state").str == "ready") ready_cnt++;
    }
    assert(ready_cnt <= 1);

    // 2. Rapid load -> unload -> reload cycles must never deadlock on log_reader_thr retirement
    for (int c = 0; c < 3; ++c) {
        std::string err;
        assert(orch.ensure_loaded("mock-a", err));
        assert(orch.unload_model("mock-a", false));
    }

    orch.shutdown();
    fprintf(stderr, "[PASS] test_orchestrator_concurrent_load_unload_no_deadlock (serialized exclusive_group + lock-free reader retirement)\n");
}

static void test_qwen3_asr_17b_and_ecapa_diarization() {
    // 1. Verify catalog + balanced TTL presets include qwen3-asr-1.7b and ecapa-tdnn-diarize
    assert(halo::npu::NpuManager::find_spec("qwen3-asr-1.7b") != nullptr);
    assert(halo::npu::NpuManager::find_spec("ecapa-tdnn-diarize") != nullptr);
    bool ttl_ok = false;
    auto ttls = halo::npu::NpuManager::parse_ttl_spec("balanced", &ttl_ok);
    assert(ttl_ok);
    assert(ttls["qwen3-asr-1.7b"].ttl_sec == 300 && ttls["qwen3-asr-1.7b"].lazy);
    assert(ttls["ecapa-tdnn-diarize"].ttl_sec == 300 && ttls["ecapa-tdnn-diarize"].lazy);

    // 2. Verify Qwen3AsrNpuModel auto-detects both 0.6B and 1.7B tensor shapes
    {
        halo::npu::SafetensorsArchive st17;
        st17.tensors["thinker.audio_tower.conv_out.weight"].shape = {1024, 7680};
        for (int i = 0; i < 24; ++i) {
            st17.tensors["thinker.audio_tower.layers." + std::to_string(i) + ".fc1.weight"].shape = {4096, 1024};
        }
        st17.tensors["thinker.model.embed_tokens.weight"].shape = {151936, 2048};
        st17.tensors["thinker.model.layers.0.self_attn.q_proj.weight"].shape = {2048, 2048};
        st17.tensors["thinker.model.layers.0.self_attn.k_proj.weight"].shape = {1024, 2048};
        st17.tensors["thinker.model.layers.0.mlp.gate_proj.weight"].shape = {6144, 2048};
        for (int i = 0; i < 28; ++i) {
            st17.tensors["thinker.model.layers." + std::to_string(i) + ".input_layernorm.weight"].shape = {2048};
        }
        halo::npu::Qwen3AsrNpuModel asr17;
        assert(asr17.detect_dims_from_safetensors(st17));
        assert(asr17.ENC_LAYERS == 24 && asr17.ENC_DIM == 1024 && asr17.ENC_HEADS == 16 && asr17.ENC_FFN == 4096);
        assert(asr17.DEC_LAYERS == 28 && asr17.DEC_DIM == 2048 && asr17.DEC_Q_HEADS == 16 && asr17.DEC_KV_HEADS == 8 && asr17.DEC_FFN == 6144);
        assert(asr17.model_label == "qwen3-asr-1.7b");
    }

    // 3. Verify ECAPA-TDNN FBANK + VAD segmentation + cosine clustering on synthetic 2-speaker audio
    halo::npu::EcapaTdnnModel diar;
    diar.init_tables();
    constexpr int SR = 16000;
    constexpr double PI = 3.14159265358979323846;
    // Build 7.4s clip: [0.2..2.2s] speaker A (low harmonic) | [2.8..4.8s] speaker B (high harmonic) | [5.4..7.2s] speaker A
    std::vector<float> pcm(size_t(7.4 * SR), 0.0f);
    auto fill_voice = [&](double s0, double s1, double f0, double f1) {
        int i0 = int(s0 * SR), i1 = int(s1 * SR);
        for (int i = i0; i < i1; ++i) {
            double t = double(i) / double(SR);
            pcm[size_t(i)] = float(0.25 * std::sin(2.0 * PI * f0 * t) + 0.15 * std::sin(2.0 * PI * f1 * t));
        }
    };
    fill_voice(0.2, 2.2, 160.0, 480.0);
    fill_voice(2.8, 4.8, 1200.0, 2600.0);
    fill_voice(5.4, 7.2, 160.0, 480.0);

    auto spans = halo::npu::EcapaTdnnModel::detect_speech_spans(pcm.data(), int(pcm.size()));
    assert(spans.size() == 3);

    halo::npu::DiarizeOptions opts;
    opts.num_speakers = 2;
    auto dres = diar.diarize_pcm16k(pcm.data(), int(pcm.size()), opts);
    assert(dres.speakers.size() == 2);
    assert(dres.segments.size() == 3);
    assert(dres.segments[0].speaker == "SPEAKER_00");
    assert(dres.segments[1].speaker == "SPEAKER_01");
    assert(dres.segments[2].speaker == "SPEAKER_00");
    assert(dres.segments[0].end_sec > 1.8 && dres.segments[1].start_sec > 2.4 && dres.segments[2].start_sec > 5.0);

    // 4. Verify clustering cosine math directly
    std::vector<std::vector<float>> synthetic_embs = {
        {1.0f, 0.0f, 0.0f},
        {0.0f, 1.0f, 0.0f},
        {0.98f, 0.199f, 0.0f},
        {0.1f, 0.995f, 0.0f},
    };
    halo::npu::DiarizeOptions auto_opts;
    auto_opts.num_speakers = 0;
    auto_opts.sim_threshold = 0.55f;
    auto labels = halo::npu::EcapaTdnnModel::cluster_embeddings(synthetic_embs, auto_opts);
    assert(labels.size() == 4);
    assert(labels[0] == 0 && labels[1] == 1 && labels[2] == 0 && labels[3] == 1);

    fprintf(stderr, "[PASS] test_qwen3_asr_17b_and_ecapa_diarization (1.7B dims + VAD 3-turn + 2-speaker clustering)\n");
}

static void test_cohere_transcribe_2_nano() {
    // 1. Verify catalog + balanced TTL preset include cohere-transcribe-2-nano
    const auto* spec = halo::npu::NpuManager::find_spec("cohere-transcribe-2-nano");
    assert(spec != nullptr);
    assert(spec->kind == halo::npu::NpuModelKind::ASR);
    assert(spec->endpoint == "/v1/audio/transcriptions");
    assert(spec->upstream_hf == "CohereLabs/cohere-transcribe-2.0-nano");
    bool ttl_ok = false;
    auto ttls = halo::npu::NpuManager::parse_ttl_spec("balanced", &ttl_ok);
    assert(ttl_ok);
    assert(ttls["cohere-transcribe-2-nano"].ttl_sec == 300 && ttls["cohere-transcribe-2-nano"].lazy);

    // 2. Verify CohereAsrV2NpuModel auto-detects Nano (24L d=768 + 4L d=1024) tensor shapes
    {
        halo::npu::SafetensorsArchive st;
        st.tensors["encoder.pre_encode.conv.0.weight"].shape = {256, 1, 3, 3};
        st.tensors["encoder.pre_encode.out.weight"].shape = {768, 4096};
        st.tensors["encoder.layers.0.self_attn.q_norm.weight"].shape = {96};
        st.tensors["encoder.layers.0.conv.depthwise_conv.weight"].shape = {768, 1, 9};
        for (int i = 0; i < 24; ++i) {
            st.tensors["encoder.layers." + std::to_string(i) + ".feed_forward1.gate_proj.weight"].shape = {2304, 768};
        }
        st.tensors["transf_decoder._decoder.embedding.token_embedding.weight"].shape = {16384, 1024};
        st.tensors["transf_decoder._decoder.layers.0.self_attention.q_proj.weight"].shape = {1024, 1024};
        st.tensors["transf_decoder._decoder.layers.0.self_attention.k_proj.weight"].shape = {512, 1024};
        st.tensors["transf_decoder._decoder.layers.0.self_attention.q_norm.weight"].shape = {128};
        st.tensors["transf_decoder._decoder.layers.0.cross_attention.k_proj.weight"].shape = {1024, 1024};
        st.tensors["transf_decoder._decoder.layers.0.ffn.gate_proj.weight"].shape = {3072, 1024};
        for (int i = 0; i < 4; ++i) {
            st.tensors["transf_decoder._decoder.layers." + std::to_string(i) + ".self_norm.weight"].shape = {1024};
        }
        halo::npu::CohereAsrV2NpuModel m;
        assert(m.detect_dims_from_safetensors(st));
        assert(m.SUB_CH == 256 && m.ENC_LAYERS == 24 && m.ENC_DIM == 768 && m.ENC_HEADS == 8 && m.ENC_HD == 96 && m.ENC_FFN == 2304 && m.CONV_K == 9);
        assert(m.DEC_LAYERS == 4 && m.DEC_DIM == 1024 && m.DEC_Q_HEADS == 8 && m.DEC_KV_HEADS == 4 && m.DEC_CROSS_HEADS == 8 && m.DEC_HD == 128 && m.DEC_FFN == 3072);
        assert(m.vocab_size == 16384 && m.model_label == "cohere-transcribe-2-nano");
    }

    // 3. Verify CohereSpTokenizer JSON parsing, special tokens, ▁ decoding, and <0xXX> UTF-8 byte fallback
    {
        std::string tj_path = "/tmp/test_cohere_tok.json";
        {
            std::ofstream ofs(tj_path);
            ofs << R"({
                "added_tokens": [
                    {"id": 3, "content": "<|endoftext|>", "special": true},
                    {"id": 4, "content": "<|startoftranscript|>", "special": true},
                    {"id": 5, "content": "<|pnc|>", "special": true},
                    {"id": 7, "content": "<|startofcontext|>", "special": true},
                    {"id": 21, "content": "<|unklang|>", "special": true},
                    {"id": 62, "content": "<|en|>", "special": true},
                    {"id": 221, "content": "<|verbatim|>", "special": true},
                    {"id": 222, "content": "<|clean|>", "special": true}
                ],
                "model": {
                    "type": "BPE",
                    "vocab": {
                        "<|endoftext|>": 3,
                        "<|startoftranscript|>": 4,
                        "<|pnc|>": 5,
                        "<|startofcontext|>": 7,
                        "<|unklang|>": 21,
                        "<|en|>": 62,
                        "<|verbatim|>": 221,
                        "<|clean|>": 222,
                        "<0xC3>": 300,
                        "<0xA9>": 301,
                        "\u2581Hello": 500,
                        "\u2581caf": 501,
                        "!": 502,
                        "\u2581": 13764
                    }
                }
            })";
        }
        halo::npu::CohereAsrV2NpuModel m;
        assert(m.tok.load_tokenizer_json(tj_path));
        std::remove(tj_path.c_str());

        assert(m.tok.id_start == 13764 && m.tok.id_eos == 3 && m.tok.id_verbatim == 221 && m.tok.id_clean == 222);
        auto prompt_en = m.build_decoder_prompt("en", "verbatim");
        assert(prompt_en.size() == 6);
        assert(prompt_en[0] == 13764 && prompt_en[1] == 7 && prompt_en[2] == 4 &&
               prompt_en[3] == 5 && prompt_en[4] == 221 && prompt_en[5] == 62);
        auto prompt_auto = m.build_decoder_prompt("", "clean");
        assert(prompt_auto[4] == 222 && prompt_auto[5] == 21);

        // Decode with special tokens skipped + UTF-8 byte fallback (<0xC3><0xA9> == "é")
        std::string decoded = m.tok.decode_ids({13764, 7, 4, 5, 221, 62, 500, 501, 300, 301, 502, 3}, true);
        assert(decoded == "Hello caf\xC3\xA9!");
    }

    // 4. Verify language/mode canonicalization, mel spectrogram normalization, and 8x subsampling math
    assert(halo::npu::CohereAsrV2NpuModel::canonicalize_language("English") == "en");
    assert(halo::npu::CohereAsrV2NpuModel::canonicalize_language("FR") == "fr");
    assert(halo::npu::CohereAsrV2NpuModel::canonicalize_language("mandarin") == "zh");
    assert(halo::npu::CohereAsrV2NpuModel::canonicalize_language("").empty());
    assert(halo::npu::CohereAsrV2NpuModel::canonicalize_transcript_mode("CLEAN") == "clean");
    assert(halo::npu::CohereAsrV2NpuModel::canonicalize_transcript_mode("") == "verbatim");
    assert(halo::npu::CohereAsrV2NpuModel::subsampling_out_len(100) == 13);
    assert(halo::npu::CohereAsrV2NpuModel::subsampling_out_len(400) == 50);

    halo::npu::CohereAsrV2NpuModel mel_mod;
    mel_mod.init_tables();
    std::vector<float> sine(16000);
    for (int i = 0; i < 16000; ++i) sine[size_t(i)] = 0.25f * std::sin(2.0f * 3.14159265f * 440.0f * float(i) / 16000.0f);
    std::vector<float> mel;
    int T_mel = mel_mod.compute_mel_spectrogram(sine.data(), int(sine.size()), mel);
    assert(T_mel == 100);
    assert(mel.size() == size_t(T_mel) * 128);
    // Check per-feature zero-mean normalization on mel bin 10
    double mean10 = 0.0;
    for (int t = 0; t < T_mel; ++t) mean10 += mel[size_t(t) * 128 + 10];
    mean10 /= double(T_mel);
    assert(std::abs(mean10) < 1e-4);

    // 5. Verify cohere-transcribe-2-nano is the default ASR engine for realtime WS and NpuManager
    halo::RealtimeCallbacks rt_cb;
    assert(rt_cb.default_asr_model == "cohere-transcribe-2-nano");
    assert(halo::build_wav_multipart_body("RIFF").find("cohere-transcribe-2-nano") != std::string::npos);

    fprintf(stderr, "[PASS] test_cohere_transcribe_2_nano (catalog + dims + SP/byte-fallback tok + mel norm + subsampling + default)\n");
}

static void test_admin_api_telemetry_sse_and_hub_routing(const char* self_exe) {
    halo::HubConfig cfg;
    cfg.ram_headroom_gb = 0.0;
    halo::ModelProfile mock_m;
    mock_m.id = "mock-chat";
    mock_m.aliases = {"chat-default"};
    mock_m.runner = "command";
    mock_m.tier = "light";
    mock_m.estimated_ram_gb = 0.05;
    mock_m.command = std::string(self_exe) + " --mock-http-worker ${PORT}";
    mock_m.health_path = "/health";
    mock_m.startup_timeout_s = 10;
    mock_m.stop_grace_s = 3;
    cfg.models.push_back(mock_m);

    halo::ModelOrchestrator orch;
    orch.mem_reader = []() {
        halo::HostMemInfo mi; mi.total_gb = 128.0; mi.available_gb = 96.0; mi.used_gb = 32.0; return mi;
    };
    orch.init(self_exe, "", cfg);

    halo::HeliosAdminController admin("hip");
    admin.attach_orchestrator(&orch);

    halo::OpenAIServer srv;
    srv.model_name = "none";
    srv.hub_models_provider = [&]() { return orch.list_advertised_names(); };
    srv.admin_http_handler = [&](int cfd, const std::string& m, const std::string& p, const std::string& q,
                                 const std::map<std::string, std::string>& hdrs, const std::string& b) {
        return admin.handle_admin_http(cfd, m, p, q, hdrs, b);
    };
    srv.hub_proxy_handler = [&](int cfd, const std::string& m, const std::string& p,
                                const std::map<std::string, std::string>& hdrs, const std::string& b) {
        return admin.maybe_proxy_v1(cfd, m, p, hdrs, b);
    };
    srv.ui_asset_handler = [&](int cfd, const std::string& m, const std::string& p,
                               const std::map<std::string, std::string>& hdrs) {
        return admin.serve_ui(cfd, m, p, hdrs);
    };

    int port = 18997;
    std::thread thr([&]() { srv.serve("127.0.0.1", port); });
    std::this_thread::sleep_for(std::chrono::milliseconds(80));

    // 1. CORS OPTIONS preflight
    auto r_opt = http_exchange(port, "OPTIONS", "/api/models", "");
    assert(r_opt.find("204 No Content") != std::string::npos);
    assert(r_opt.find("Access-Control-Allow-Origin: *") != std::string::npos);

    // 2. GET /api/system
    auto r_sys = http_exchange(port, "GET", "/api/system", "");
    assert(r_sys.find("200 OK") != std::string::npos);
    assert(r_sys.find("\"hub_mode\":true") != std::string::npos);
    assert(r_sys.find("\"backend\":\"hip\"") != std::string::npos);

    // 3. GET /v1/models lists both id and alias
    auto r_v1m = http_exchange(port, "GET", "/v1/models", "");
    assert(r_v1m.find("mock-chat") != std::string::npos && r_v1m.find("chat-default") != std::string::npos);

    // 4. Auto-load + streaming proxy on POST /v1/chat/completions
    auto r_chat = http_exchange(port, "POST", "/v1/chat/completions",
                                "{\"model\":\"chat-default\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}],\"stream\":true}");
    assert(r_chat.find("200 OK") != std::string::npos);
    assert(r_chat.find("data: {\"ok\":true,\"echo\":1}") != std::string::npos);
    assert(r_chat.find("data: [DONE]") != std::string::npos);

    // 5. GET /api/models confirms ready state + pin/ttl update + unload
    auto r_mods = http_exchange(port, "GET", "/api/models", "");
    assert(r_mods.find("\"state\":\"ready\"") != std::string::npos);
    auto r_pin = http_exchange(port, "POST", "/api/models/mock-chat/pin", "{\"pinned\":true,\"ttl_seconds\":300}");
    assert(r_pin.find("\"ok\":true") != std::string::npos);
    auto r_un = http_exchange(port, "POST", "/api/models/mock-chat/unload", "{\"force\":true}");
    assert(r_un.find("\"ok\":true") != std::string::npos);

    // 6. Logs + Embedded UI + SPA fallback
    auto r_logs = http_exchange(port, "GET", "/api/logs?limit=50", "");
    assert(r_logs.find("200 OK") != std::string::npos && r_logs.find("\"entries\":[") != std::string::npos);
    auto r_ui = http_exchange(port, "GET", "/", "");
    assert(r_ui.find("200 OK") != std::string::npos && r_ui.find("text/html") != std::string::npos);
    auto r_spa = http_exchange(port, "GET", "/playground", "");
    assert(r_spa.find("200 OK") != std::string::npos && r_spa.find("text/html") != std::string::npos);

    srv.stop_flag.store(true);
    thr.join();
    orch.shutdown();
    fprintf(stderr, "[PASS] test_admin_api_telemetry_sse_and_hub_routing (CORS + /api/system + /api/models + auto-swap /v1 proxy + SPA UI)\n");
}

static int run_mock_http_worker(int port) {
    int sfd = ::socket(AF_INET, SOCK_STREAM, 0);
    if (sfd < 0) return 1;
    int opt = 1;
    ::setsockopt(sfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(uint16_t(port));
    ::inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) { ::close(sfd); return 2; }
    if (::listen(sfd, 16) != 0) { ::close(sfd); return 3; }

    static std::atomic<bool> stop_mock{false};
    std::signal(SIGTERM, [](int) { stop_mock.store(true); });
    fprintf(stderr, "OpenAI server listening on http://127.0.0.1:%d\n", port);
    fflush(stderr);

    while (!stop_mock.load()) {
        pollfd pfd{sfd, POLLIN, 0};
        if (::poll(&pfd, 1, 100) <= 0) continue;
        int cfd = ::accept(sfd, nullptr, nullptr);
        if (cfd < 0) continue;
        char buf[4096];
        ssize_t n = ::recv(cfd, buf, sizeof(buf) - 1, 0);
        if (n > 0) {
            buf[n] = '\0';
            std::string req(buf, size_t(n));
            if (req.find("GET /health") == 0) {
                std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
                (void)::send(cfd, resp.data(), resp.size(), MSG_NOSIGNAL);
            } else {
                std::string sse = "data: {\"ok\":true,\"echo\":1}\n\ndata: [DONE]\n\n";
                std::string resp = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nContent-Length: " +
                                   std::to_string(sse.size()) + "\r\nConnection: close\r\n\r\n" + sse;
                (void)::send(cfd, resp.data(), resp.size(), MSG_NOSIGNAL);
            }
        }
        ::close(cfd);
    }
    ::close(sfd);
    return 0;
}

static void test_auth_users_tokens_and_audit_review() {
    // 1. SHA-256 NIST test vectors + password hashing
    assert(halo::sha256_hex("") == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(halo::sha256_hex("abc") == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");
    std::string ph = halo::hash_password("helios-secret-123");
    assert(ph.rfind("s256$", 0) == 0);
    assert(halo::verify_password("helios-secret-123", ph));
    assert(!halo::verify_password("wrong-password", ph));

    // 2. AuthStore: users, multiple API tokens per user, progressive vs strict auth, quotas, persistence
    std::string dir = "/tmp/helios_test_auth_" + std::to_string(::getpid());
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    {
        halo::AuthStore store;
        assert(store.init(dir + "/users.json"));

        // Progressive default: anonymous allowed when require_api_auth=false
        auto anon_chk = store.authenticate_v1({});
        assert(anon_chk.allowed && anon_chk.identity.username == "anonymous");

        // Cannot enable require_ui_auth without an admin user with password
        {
            halo::JsonParser jp{"{\"require_ui_auth\":true}", 0};
            std::string err;
            assert(!store.update_settings(jp.parse(), err));
        }

        // Create admin user with password + daily quota
        halo::UserRecord admin_u;
        {
            std::string ujson = "{\"username\":\"kyle\",\"display_name\":\"Kyle\",\"role\":\"admin\",\"password\":\"adminpass\",\"quota\":{\"daily_token_limit\":1000}}";
            halo::JsonParser jp{ujson, 0};
            std::string err;
            assert(store.create_user(jp.parse(), admin_u, err));
            assert(admin_u.role == "admin" && !admin_u.id.empty());
        }

        // Login succeeds and resolves session cookie
        std::string sess_tok, login_err;
        halo::AuthIdentity logged;
        assert(store.login("kyle", "adminpass", sess_tok, logged, login_err));
        assert(logged.authenticated && logged.is_admin && sess_tok.rfind("hlss_", 0) == 0);
        auto sid = store.resolve_request_identity({{"cookie", "helios_session=" + sess_tok}});
        assert(sid.authenticated && sid.user_id == admin_u.id);

        // Self-service credential modification: wrong current_password rejected, valid accepted
        {
            halo::UserRecord upd;
            std::string uerr;
            halo::JsonParser jp_bad{"{\"current_password\":\"wrong\",\"new_password\":\"newpass123\"}", 0};
            assert(!store.update_self_credentials(admin_u.id, jp_bad.parse(), upd, uerr));

            halo::JsonParser jp_ok{"{\"username\":\"kyle.admin\",\"display_name\":\"Kyle C\",\"current_password\":\"adminpass\",\"new_password\":\"newpass123\"}", 0};
            assert(store.update_self_credentials(admin_u.id, jp_ok.parse(), upd, uerr));
            assert(upd.username == "kyle.admin" && upd.display_name == "Kyle C");

            std::string sess2;
            halo::AuthIdentity logged2;
            assert(!store.login("kyle.admin", "adminpass", sess2, logged2, uerr));
            assert(store.login("kyle.admin", "newpass123", sess2, logged2, uerr));
            assert(logged2.authenticated && logged2.username == "kyle.admin");
        }

        // Create two API tokens for user
        halo::ApiTokenRecord tok1, tok2;
        std::string plain1, plain2, terr;
        {
            halo::JsonParser jp{"{\"name\":\"Cursor\"}", 0};
            assert(store.create_token(admin_u.id, jp.parse(), tok1, plain1, terr));
            assert(plain1.rfind("hls_", 0) == 0);
        }
        {
            halo::JsonParser jp{"{\"name\":\"CLI\"}", 0};
            assert(store.create_token(admin_u.id, jp.parse(), tok2, plain2, terr));
            assert(plain2 != plain1);
        }

        // Valid token authenticates & attributes
        auto chk1 = store.authenticate_v1({{"authorization", "Bearer " + plain1}});
        assert(chk1.allowed && chk1.identity.authenticated && chk1.identity.user_id == admin_u.id && chk1.identity.token_id == tok1.id);

        // Unknown hls_ token is rejected even in progressive mode
        auto chk_bad = store.authenticate_v1({{"authorization", "Bearer hls_000000000000000000000000000000000000000000000000"}});
        assert(!chk_bad.allowed && chk_bad.http_status == 401);

        // Non-hls placeholder token stays anonymous when require_api_auth=false
        auto chk_dummy = store.authenticate_v1({{"authorization", "Bearer sk-local-dummy"}});
        assert(chk_dummy.allowed && !chk_dummy.identity.authenticated);

        // Enable strict API auth + UI auth -> missing or dummy token returns 401
        {
            halo::JsonParser jp{"{\"require_api_auth\":true,\"require_ui_auth\":true}", 0};
            std::string err;
            assert(store.update_settings(jp.parse(), err));
        }
        assert(!store.authenticate_v1({}).allowed);
        assert(!store.authenticate_v1({{"authorization", "Bearer sk-local-dummy"}}).allowed);

        // Revoke tok2 -> 401
        halo::ApiTokenRecord toggled;
        assert(store.toggle_token(admin_u.id, tok2.id, true, false, toggled, terr));
        assert(!toggled.enabled);
        auto chk2 = store.authenticate_v1({{"authorization", "Bearer " + plain2}});
        assert(!chk2.allowed && chk2.http_status == 401);

        // Record token usage up to daily quota -> 429 on next check
        store.record_usage(chk1.identity, 600, 450);
        auto chk_quota = store.authenticate_v1({{"authorization", "Bearer " + plain1}});
        assert(!chk_quota.allowed && chk_quota.http_status == 429);

        // Persistence roundtrip reload
        halo::AuthStore reloaded;
        assert(reloaded.init(dir + "/users.json"));
        assert(reloaded.get_settings().require_api_auth == true);
        assert(reloaded.get_settings().require_ui_auth == true);
        auto rchk = reloaded.authenticate_v1({{"authorization", "Bearer " + plain1}});
        assert(!rchk.allowed && rchk.http_status == 429);
    }

    // 3. AuditLogStore + HttpResponseTap (chunked SSE + JSON + review + export)
    {
        halo::AuditLogStore logs;
        assert(logs.init(dir + "/audit_logs.jsonl", 500));

        halo::HttpResponseTap tap(65536);
        std::string chunk1 = "data: {\"choices\":[{\"delta\":{\"reasoning_content\":\"Thinking...\"}}]}\n\n";
        std::string chunk2 = "data: {\"choices\":[{\"delta\":{\"content\":\"Hello \"}}]}\n\n"
                             "data: {\"choices\":[{\"delta\":{\"content\":\"world!\"}}],\"usage\":{\"prompt_tokens\":42,\"completion_tokens\":12,\"total_tokens\":54},\"timings\":{\"predicted_per_second\":88.5}}\n\n"
                             "data: [DONE]\n\n";
        auto make_chunk = [](const std::string& s) {
            std::ostringstream o;
            o << std::hex << s.size() << "\r\n" << s << "\r\n";
            return o.str();
        };
        std::string raw_sse = "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nTransfer-Encoding: chunked\r\n\r\n"
                              + make_chunk(chunk1) + make_chunk(chunk2) + "0\r\n\r\n";
        tap.feed(raw_sse.data(), raw_sse.size());

        halo::AuditLogEntry e;
        e.user_id = "usr_1";
        e.username = "kyle";
        e.token_id = "tok_1";
        e.token_name = "Cursor";
        e.token_prefix = "hls_1234...abcd";
        e.model = "qwen3.8-flash-next";
        e.stream = true;
        std::string req_body = "{\"model\":\"qwen3.8-flash-next\",\"temperature\":0.7,\"messages\":[{\"role\":\"user\",\"content\":\"Say hello\"}]}";
        halo::extract_request_audit_fields("/v1/chat/completions", req_body, 65536, e);
        tap.apply_to(e);

        assert(e.status == 200);
        assert(e.response_content == "Hello world!");
        assert(e.response_reasoning == "Thinking...");
        assert(e.prompt_tokens == 42 && e.completion_tokens == 12 && e.total_tokens == 54);
        assert(std::fabs(e.tg_tps - 88.5) < 1e-6);

        uint64_t id = logs.append(e);
        assert(id == 1);

        // Update review status & note, then verify persistence across reload
        std::string updated_json;
        assert(logs.update_review(id, "flagged", "Check reasoning verbosity", "", updated_json));
        assert(updated_json.find("\"review_status\":\"flagged\"") != std::string::npos);

        halo::AuditLogStore logs2;
        assert(logs2.init(dir + "/audit_logs.jsonl", 500));
        halo::AuditFilter f;
        f.review_status = "flagged";
        f.query = "hello";
        std::string qj = logs2.query_json(f);
        assert(qj.find("\"total\":1") != std::string::npos);
        assert(qj.find("\"flagged_count\":1") != std::string::npos);

        std::string csv = logs2.export_csv(f);
        assert(csv.find("kyle") != std::string::npos && csv.find("Check reasoning verbosity") != std::string::npos);
    }

    std::filesystem::remove_all(dir);
    fprintf(stderr, "[PASS] test_auth_users_tokens_and_audit_review (SHA-256 + passwords + multi-tokens + quotas + SSE tap + JSONL audit)\n");
}

static void test_streaming_tool_call_deltas() {
    // Build a tool schema where "content" is string-only and "lines" is integer
    std::string tools_json =
        "[{\"type\":\"function\",\"function\":{\"name\":\"write_file\",\"parameters\":{\"type\":\"object\","
        "\"properties\":{\"path\":{\"type\":\"string\"},\"content\":{\"type\":\"string\"},\"lines\":{\"type\":\"integer\"}}}}}]";
    halo::JsonParser jp{tools_json, 0};
    halo::JsonVal tools_arr = jp.parse();

    // 1. Qwen4 XML streamed in 2-byte chunks across every tag boundary
    std::string xml_stream =
        "Writing file now.\n"
        "<tool_call>\n"
        "<function=write_file>\n"
        "<parameter=path>\n/tmp/demo.txt\n</parameter>\n"
        "<parameter=content>\nHello \"world\"\nLine 2\n</parameter>\n"
        "<parameter=lines>\n2\n</parameter>\n"
        "</function>\n"
        "</tool_call>";

    halo::StreamingToolCallParser p(tools_arr.arr, "call_");
    std::string got_text;
    std::vector<std::string> started_names;
    std::vector<std::string> arg_deltas;
    int ended_count = 0;
    p.on_text = [&](const std::string& t) { got_text += t; };
    p.on_tool_start = [&](size_t, const std::string& id, const std::string& name) {
        assert(id.rfind("call_", 0) == 0);
        started_names.push_back(name);
    };
    p.on_tool_args_delta = [&](size_t, const std::string& d) { arg_deltas.push_back(d); };
    p.on_tool_end = [&](size_t) { ended_count++; };

    for (size_t i = 0; i < xml_stream.size(); i += 2) {
        p.feed(xml_stream.substr(i, 2));
    }
    p.finish();

    assert(got_text == "Writing file now.\n");
    assert(started_names.size() == 1 && started_names[0] == "write_file");
    assert(ended_count == 1);
    assert(arg_deltas.size() > 8); // truly streamed incrementally!
    std::string full_args;
    for (const auto& d : arg_deltas) full_args += d;
    halo::JsonParser ap{full_args, 0};
    halo::JsonVal aobj = ap.parse();
    assert(aobj.type == halo::JsonVal::J_OBJ);
    assert(aobj.at("path").str == "/tmp/demo.txt");
    assert(aobj.at("content").str == "Hello \"world\"\nLine 2");
    assert(aobj.at("lines").type == halo::JsonVal::J_NUM && int(aobj.at("lines").num) == 2);

    // 2. Qwen3 JSON fallback streamed in 3-byte chunks
    std::string json_stream =
        "Checking weather."
        "<tool_call>{\"name\":\"get_weather\",\"arguments\":{\"city\":\"San Francisco\",\"unit\":\"c\"}}</tool_call>";
    halo::StreamingToolCallParser p2(tools_arr.arr, "toolu_");
    std::string got_text2, full_args2;
    std::vector<std::string> ids2, names2;
    int deltas2 = 0;
    p2.on_text = [&](const std::string& t) { got_text2 += t; };
    p2.on_tool_start = [&](size_t, const std::string& id, const std::string& name) {
        ids2.push_back(id);
        names2.push_back(name);
    };
    p2.on_tool_args_delta = [&](size_t, const std::string& d) { deltas2++; full_args2 += d; };
    for (size_t i = 0; i < json_stream.size(); i += 3) {
        p2.feed(json_stream.substr(i, 3));
    }
    p2.finish();
    assert(got_text2 == "Checking weather.");
    assert(ids2.size() == 1 && ids2[0].rfind("toolu_", 0) == 0);
    assert(names2.size() == 1 && names2[0] == "get_weather");
    assert(deltas2 >= 5);
    halo::JsonParser ap2{full_args2, 0};
    halo::JsonVal aobj2 = ap2.parse();
    assert(aobj2.type == halo::JsonVal::J_OBJ && aobj2.at("city").str == "San Francisco");

    fprintf(stderr, "[PASS] test_streaming_tool_call_deltas (Qwen4 XML %zu deltas + Qwen3 JSON %d deltas)\n",
            arg_deltas.size(), deltas2);
}

static void test_anthropic_messages_api_and_sse() {
    halo::OpenAIServer srv;
    srv.model_name = "qwen3.8-flash-next";
    srv.count_tokens_fn = [](const std::string& s) { return int(s.size() / 4) + 1; };
    srv.handler = [](const halo::GenRequest& req,
                     std::function<void(const std::string&, const std::string&)> cb) -> halo::GenStats {
        halo::GenStats st;
        st.prompt_n = 42;
        st.cached_n = 10;
        st.pred_n = 18;
        st.prompt_ms = 5.0;
        st.pred_ms = 20.0;
        st.finish_reason = "stop";
        st.reasoning = "Need to call search.";
        if (!req.tools.empty()) {
            st.content = "Let me check.<tool_call><function=search><parameter=q>\nhelios\n</parameter></function></tool_call>";
        } else {
            st.content = "Hello from Helios!";
        }
        if (cb) {
            cb("", "Need to ");
            cb("", "call search.");
            for (size_t i = 0; i < st.content.size(); i += 4) {
                cb(st.content.substr(i, 4), "");
            }
        }
        return st;
    };

    const int port = 18994;
    std::thread th([&]() { srv.serve("127.0.0.1", port); });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));

    // 1. POST /v1/messages/count_tokens
    {
        auto r = halo::http_request_simple(
            "POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/messages/count_tokens",
            "{\"model\":\"qwen3.8-flash-next\",\"system\":\"Be brief.\",\"messages\":[{\"role\":\"user\",\"content\":\"Hello world\"}]}");
        assert(r.ok && r.status == 200);
        assert(r.body.find("\"input_tokens\":") != std::string::npos);
    }

    // 2. Non-streaming POST /v1/messages with thinking + tool_use
    {
        std::string req_body =
            "{\"model\":\"qwen3.8-flash-next\",\"max_tokens\":256,"
            "\"system\":[{\"type\":\"text\",\"text\":\"You are helpful.\"}],"
            "\"thinking\":{\"type\":\"enabled\",\"budget_tokens\":2048},"
            "\"tools\":[{\"name\":\"search\",\"description\":\"Search\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":[{\"type\":\"text\",\"text\":\"Find helios\"}]}]}";
        auto r = halo::http_request_simple("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/messages", req_body);
        assert(r.ok && r.status == 200);
        halo::JsonParser jp{r.body, 0};
        halo::JsonVal j = jp.parse();
        assert(j.type == halo::JsonVal::J_OBJ);
        assert(j.at("type").str == "message");
        assert(j.at("stop_reason").str == "tool_use");
        assert(j.at("content").arr.size() == 3); // thinking, text, tool_use
        assert(j.at("content").arr[0].at("type").str == "thinking");
        assert(j.at("content").arr[1].at("type").str == "text");
        assert(j.at("content").arr[2].at("type").str == "tool_use");
        assert(j.at("content").arr[2].at("name").str == "search");
        assert(j.at("content").arr[2].at("input").at("q").str == "helios");
        assert(int(j.at("usage").at("input_tokens").num) == 42);
        assert(int(j.at("usage").at("cache_read_input_tokens").num) == 10);
    }

    // 3. Streaming POST /v1/messages with incremental thinking_delta, text_delta, input_json_delta
    {
        std::string req_body =
            "{\"model\":\"qwen3.8-flash-next\",\"max_tokens\":256,\"stream\":true,"
            "\"tools\":[{\"name\":\"search\",\"description\":\"Search\",\"input_schema\":{\"type\":\"object\",\"properties\":{\"q\":{\"type\":\"string\"}}}}],"
            "\"messages\":[{\"role\":\"user\",\"content\":\"Find helios\"}]}";
        auto r = halo::http_request_simple("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/messages", req_body);
        assert(r.ok && r.status == 200);
        assert(r.body.find("event: message_start") != std::string::npos);
        assert(r.body.find("\"type\":\"thinking_delta\"") != std::string::npos);
        assert(r.body.find("\"type\":\"text_delta\"") != std::string::npos);
        assert(r.body.find("\"type\":\"tool_use\"") != std::string::npos);
        assert(r.body.find("\"type\":\"input_json_delta\"") != std::string::npos);
        assert(r.body.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        assert(r.body.find("event: message_stop") != std::string::npos);
    }

    // 4. OpenAIToAnthropicSseTranslator (Hub proxy translation for llama-server)
    {
        std::string out_sse;
        halo::OpenAIToAnthropicSseTranslator tr(
            "msg_hub1", "gpt-oss",
            [&](const std::string& frame) { out_sse += frame; return true; });
        std::string fake_oai =
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n\r\n"
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"reasoning_content\":\"think\"}}]}\n\n"
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"content\":\"Hi!\"}}]}\n\n"
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"id\":\"call_1\",\"type\":\"function\",\"function\":{\"name\":\"ls\",\"arguments\":\"\"}}]}}]}\n\n"
            "data: {\"choices\":[{\"index\":0,\"delta\":{\"tool_calls\":[{\"index\":0,\"function\":{\"arguments\":\"{\\\"path\\\":\\\"/\\\"}\"}}]}}]}\n\n"
            "data: {\"choices\":[{\"index\":0,\"delta\":{},\"finish_reason\":\"tool_calls\"}],\"usage\":{\"prompt_tokens\":12,\"completion_tokens\":9}}\n\n"
            "data: [DONE]\n\n";
        tr.feed(fake_oai.data(), fake_oai.size());
        tr.finish();
        assert(out_sse.find("event: message_start") != std::string::npos);
        assert(out_sse.find("\"type\":\"thinking_delta\",\"thinking\":\"think\"") != std::string::npos);
        assert(out_sse.find("\"type\":\"text_delta\",\"text\":\"Hi!\"") != std::string::npos);
        assert(out_sse.find("\"type\":\"tool_use\",\"id\":\"toolu_1\",\"name\":\"ls\"") != std::string::npos);
        assert(out_sse.find("\"type\":\"input_json_delta\"") != std::string::npos);
        assert(out_sse.find("\"stop_reason\":\"tool_use\"") != std::string::npos);
        assert(tr.prompt_tokens == 12 && tr.completion_tokens == 9);
    }

    srv.stop_flag.store(true);
    th.join();
    fprintf(stderr, "[PASS] test_anthropic_messages_api_and_sse (/v1/messages JSON + SSE + count_tokens + Hub OpenAI->Anthropic translator)\n");
}

static void test_http_hardening_and_keep_alive() {
    halo::OpenAIServer srv;
    srv.model_name = "test-model";
    srv.max_header_bytes = 512;
    srv.max_body_bytes = 256;
    srv.header_read_timeout_ms = 250;
    srv.keep_alive_timeout_ms = 800;

    const int port = 18993;
    std::thread th([&]() { srv.serve("127.0.0.1", port); });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));

    // 1. HTTP/1.1 Keep-Alive: 2 sequential requests on a single TCP connection + X-Request-Id
    {
        int fd = halo::tcp_connect_timeout("127.0.0.1", port, 2000);
        assert(fd >= 0);
        std::string r1 = "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Request-Id: custom-req-42\r\nConnection: keep-alive\r\n\r\n";
        assert(halo::tcp_send_all(fd, r1.data(), r1.size()));
        char buf[4096];
        std::string resp1;
        while (resp1.find("{\"status\":\"ok\"}") == std::string::npos) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            assert(n > 0);
            resp1.append(buf, size_t(n));
        }
        assert(resp1.find("200 OK") != std::string::npos);
        assert(resp1.find("Connection: keep-alive") != std::string::npos);
        assert(resp1.find("X-Request-Id: custom-req-42") != std::string::npos);

        // Second request on the SAME socket!
        std::string r2 = "GET /v1/models HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n";
        assert(halo::tcp_send_all(fd, r2.data(), r2.size()));
        std::string resp2;
        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            resp2.append(buf, size_t(n));
        }
        ::close(fd);
        assert(resp2.find("200 OK") != std::string::npos);
        assert(resp2.find("test-model") != std::string::npos);
        assert(resp2.find("X-Request-Id: req_") != std::string::npos);
    }

    // 2. 413 Content Too Large when Content-Length > max_body_bytes
    {
        std::string big_body(300, 'a');
        auto r = halo::http_request_simple("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/chat/completions", big_body);
        assert(r.status == 413);
    }

    // 3. 431 Request Header Fields Too Large
    {
        int fd = halo::tcp_connect_timeout("127.0.0.1", port, 2000);
        assert(fd >= 0);
        std::string huge_hdr = "GET /health HTTP/1.1\r\nHost: localhost\r\nX-Pad: " + std::string(600, 'x') + "\r\n\r\n";
        (void)halo::tcp_send_all(fd, huge_hdr.data(), huge_hdr.size());
        std::string resp;
        char buf[1024];
        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            resp.append(buf, size_t(n));
        }
        ::close(fd);
        assert(resp.find("431 Request Header Fields Too Large") != std::string::npos);
    }

    // 4. 408 Request Timeout on stalled client
    {
        int fd = halo::tcp_connect_timeout("127.0.0.1", port, 2000);
        assert(fd >= 0);
        std::string partial = "GET /health HTTP/1.1\r\nHost: loc";
        assert(halo::tcp_send_all(fd, partial.data(), partial.size()));
        std::string resp;
        char buf[1024];
        while (true) {
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
            if (n <= 0) break;
            resp.append(buf, size_t(n));
        }
        ::close(fd);
        assert(resp.find("408 Request Timeout") != std::string::npos);
    }

    srv.stop_flag.store(true);
    th.join();
    fprintf(stderr, "[PASS] test_http_hardening_and_keep_alive (Keep-Alive + X-Request-Id + 413 + 431 + 408)\n");
}

static void test_rate_limits_model_allowlists_and_audit_rotation() {
    std::string dir = "/tmp/helios_test_ratelimit_" + std::to_string(::getpid());
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);

    {
        halo::AuthStore auth;
        assert(auth.init(dir + "/users.json"));
        std::string err;

        // Create user with RPM=3, TPM=100, allowed_models=["qwen*", "cactus-mirage-51m"]
        halo::UserRecord u;
        {
            halo::JsonParser jp{
                "{\"username\":\"alice\",\"role\":\"user\",\"allowed_models\":[\"qwen*\",\"cactus-mirage-51m\"],"
                "\"quota\":{\"rpm_limit\":3,\"tpm_limit\":100}}", 0};
            assert(auth.create_user(jp.parse(), u, err));
        }
        assert(u.allowed_models.size() == 2);
        assert(u.quota.rpm_limit == 3 && u.quota.tpm_limit == 100);

        // Create token with narrower scope: only qwen3*, RPM=2
        halo::ApiTokenRecord tok;
        std::string secret;
        {
            halo::JsonParser jp{"{\"name\":\"scoped\",\"rpm_limit\":2,\"allowed_models\":[\"qwen3*\"]}", 0};
            assert(auth.create_token(u.id, jp.parse(), tok, secret, err));
        }

        std::map<std::string, std::string> hdrs{{"x-api-key", secret}};

        // Disallowed by user allowlist -> 403
        auto r_deny_user = auth.authenticate_v1(hdrs, "llama-3-70b");
        assert(!r_deny_user.allowed && r_deny_user.http_status == 403 && r_deny_user.error_type == "model_not_allowed");

        // Allowed by user (qwen*), disallowed by token (qwen3*) -> 403
        auto r_deny_tok = auth.authenticate_v1(hdrs, "qwen2.5-coder");
        assert(!r_deny_tok.allowed && r_deny_tok.http_status == 403 && r_deny_tok.error_type == "model_not_allowed");

        // Allowed by both -> 1st RPM hit OK
        auto r1 = auth.authenticate_v1(hdrs, "qwen3.8-flash-next");
        assert(r1.allowed && r1.remaining_rpm == 1);

        // 2nd RPM hit OK (reaches token limit 2)
        auto r2 = auth.authenticate_v1(hdrs, "qwen3.8-flash-next");
        assert(r2.allowed && r2.remaining_rpm == 0);

        // 3rd burst request -> 429 RPM exceeded with Retry-After >= 1
        auto r3 = auth.authenticate_v1(hdrs, "qwen3.8-flash-next");
        assert(!r3.allowed && r3.http_status == 429 && r3.retry_after_sec >= 1);

        // Create a second token without token RPM limit to test user TPM limit
        halo::ApiTokenRecord tok2;
        std::string secret2;
        {
            halo::JsonParser jp{"{\"name\":\"unrestricted_rpm\"}", 0};
            assert(auth.create_token(u.id, jp.parse(), tok2, secret2, err));
        }
        std::map<std::string, std::string> hdrs2{{"authorization", "Bearer " + secret2}};
        // Record 120 tokens (> 100 TPM limit)
        auth.record_usage(r1.identity, 60, 60);
        auto r_tpm = auth.authenticate_v1(hdrs2, "qwen3.8-flash-next");
        assert(!r_tpm.allowed && r_tpm.http_status == 429 && r_tpm.error_message.find("TPM") != std::string::npos);

        // Reload from disk and confirm persistence of RPM/TPM + allowed_models
        halo::AuthStore auth2;
        assert(auth2.init(dir + "/users.json"));
        halo::UserRecord u2;
        assert(auth2.get_user_by_id(u.id, u2));
        assert(u2.quota.rpm_limit == 3 && u2.quota.tpm_limit == 100);
        assert(u2.allowed_models.size() == 2);
        assert(u2.tokens.size() == 2 && u2.tokens[0].rpm_limit == 2 && u2.tokens[0].allowed_models.size() == 1);
    }

    // Test AuditLogStore size-based rotation & backup archive cap
    {
        std::string log_path = dir + "/audit_logs.jsonl";
        halo::AuditLogStore logs;
        assert(logs.init(log_path, 500, 1, 2, 30));
        logs.set_max_file_bytes(400); // trigger rotation every ~400 bytes

        for (int i = 0; i < 6; ++i) {
            halo::AuditLogEntry e;
            e.endpoint = "/v1/messages";
            e.model = "qwen3.8-flash-next";
            e.username = "alice";
            e.prompt_preview = "rotation test entry " + std::to_string(i);
            e.response_content = std::string(220, 'R');
            logs.append(std::move(e));
        }

        assert(std::filesystem::exists(log_path + ".1"));
        assert(std::filesystem::exists(log_path + ".2"));
        assert(!std::filesystem::exists(log_path + ".3")); // max_backups = 2

        std::string qj = logs.query_json({});
        assert(qj.find("\"backup_count\":2") != std::string::npos);

        std::string rj = logs.rotate_now_json();
        assert(rj.find("\"ok\":true") != std::string::npos);
        assert(!std::filesystem::exists(log_path + ".3"));
    }

    std::filesystem::remove_all(dir);
    fprintf(stderr, "[PASS] test_rate_limits_model_allowlists_and_audit_rotation (RPM/TPM sliding window + glob allowlists + log rotation)\n");
}

static void test_virtual_routes_fallbacks_and_multinode_proxy() {
    // 1. Config round-trip for routes, fallback_models, and proxy_urls
    std::string cfg_json = R"({
        "hub": { "port": 8080 },
        "routes": [
            { "name": "coding", "strategy": "fallback", "targets": ["qwen-coder", "qwen-general"] },
            { "name": "fast", "strategy": "round_robin", "targets": ["qwen-fast-a", "qwen-fast-b"] }
        ],
        "models": [
            { "id": "qwen-coder", "runner": "helios", "model_path": "/models/coder.gguf", "fallback_models": ["qwen-general"] },
            { "id": "qwen-general", "runner": "proxy", "proxy_urls": ["http://127.0.0.1:19991", "http://127.0.0.1:19992"] },
            { "id": "qwen-fast-a", "runner": "helios", "model_path": "/models/fast-a.gguf" },
            { "id": "qwen-fast-b", "runner": "helios", "model_path": "/models/fast-b.gguf" }
        ]
    })";
    halo::HubConfig cfg;
    std::string err;
    assert(halo::hub_config_from_json_str(cfg_json, cfg, err));
    assert(cfg.routes.size() == 2);
    assert(cfg.find_route("coding") != nullptr && cfg.find_route("coding")->targets.size() == 2);
    const auto* gen_prof = cfg.find_by_id_or_alias("qwen-general");
    assert(gen_prof != nullptr && gen_prof->effective_proxy_urls().size() == 2);

    // Serialize and re-parse
    std::string ser = halo::json_stringify(halo::hub_config_to_json(cfg));
    halo::HubConfig cfg2;
    assert(halo::hub_config_from_json_str(ser, cfg2, err));
    assert(cfg2.routes.size() == 2);
    assert(cfg2.find_by_id_or_alias("qwen-coder")->fallback_models.size() == 1);
    assert(cfg2.find_by_id_or_alias("qwen-general")->effective_proxy_urls().size() == 2);

    // Candidate chain resolution (route + model fallback + built-in default)
    std::string strat;
    auto c_code = cfg2.resolve_candidate_chain("coding", &strat);
    assert(strat == "fallback" && c_code.size() == 2 && c_code[0] == "qwen-coder" && c_code[1] == "qwen-general");
    auto c_def = cfg2.resolve_candidate_chain("default");
    assert(!c_def.empty() && c_def[0] == "qwen-coder");

    // 2. Orchestrator advertised names include virtual routes & multi-node proxy failover
    halo::ModelOrchestrator orch;
    orch.init("/bin/true", "", cfg2);
    std::string rr_strat;
    auto c_rr = orch.resolve_candidates("fast", &rr_strat);
    assert(rr_strat == "round_robin" && c_rr.size() == 2 && c_rr[0] == "qwen-fast-a" && c_rr[1] == "qwen-fast-b");
    auto adv = orch.list_advertised_names();
    auto has_name = [&](const std::string& n) {
        return std::find(adv.begin(), adv.end(), n) != adv.end();
    };
    assert(has_name("coding") && has_name("fast") && has_name("qwen-coder") && has_name("qwen-general"));

    // Spin up a tiny mock healthy backend on node 2 while node 1 is closed (unreachable)
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int live_port = ntohs(addr.sin_port);
    assert(::listen(lfd, 8) == 0);

    std::atomic<bool> stop_mock{false};
    std::thread mock_th([&]() {
        while (!stop_mock.load()) {
            struct pollfd pfd{lfd, POLLIN, 0};
            if (::poll(&pfd, 1, 50) <= 0) continue;
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) break;
            char buf[512];
            (void)::recv(cfd, buf, sizeof(buf), 0);
            std::string ok = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
            (void)::send(cfd, ok.data(), ok.size(), 0);
            ::close(cfd);
        }
    });

    // Configure proxy_urls: [closed_port, live_port] -> acquire() should skip closed_port and select live_port!
    halo::HubConfig pcfg;
    halo::ModelProfile mp;
    mp.id = "multi-node";
    mp.runner = "proxy";
    mp.proxy_urls = {"http://127.0.0.1:19999", "http://127.0.0.1:" + std::to_string(live_port)};
    pcfg.models.push_back(mp);
    halo::ModelOrchestrator orch2;
    orch2.init("/bin/true", "", pcfg);
    auto lease = orch2.acquire("multi-node");
    assert(lease.ok && lease.port == live_port);
    orch2.release(lease.model_id);

    // Mark live_port unhealthy -> verify cooldown helper works cleanly
    orch2.mark_remote_node_unhealthy("127.0.0.1", live_port, 15000);
    orch2.shutdown();
    orch.shutdown();
    stop_mock.store(true);
    mock_th.join();
    ::close(lfd);

    fprintf(stderr, "[PASS] test_virtual_routes_fallbacks_and_multinode_proxy (routes + round-robin + fallback + multi-node failover)\n");
}

static void test_latency_histograms_and_metrics_summary() {
    halo::ServerMetrics m;
    for (int i = 1; i <= 20; ++i) {
        m.record_http_request("qwen4", "/v1/chat/completions", 200, "alice",
                              double(i * 50), double(i * 10), 100, 20);
    }
    m.requests_overloaded.fetch_add(2);

    std::string prom = m.render_prometheus();
    assert(prom.find("helios_ttft_seconds_bucket{le=\"0.1\"}") != std::string::npos);
    assert(prom.find("helios_tpot_seconds_bucket{le=\"+Inf\"} 20\n") != std::string::npos);
    assert(prom.find("helios_request_duration_seconds_count 20\n") != std::string::npos);
    assert(prom.find("helios_http_requests_total{model=\"qwen4\",endpoint=\"/v1/chat/completions\",status=\"200\",user=\"alice\"} 20\n") != std::string::npos);
    assert(prom.find("helios_requests_overloaded_total 2\n") != std::string::npos);

    std::string sum = m.summary_json();
    halo::JsonParser jp{sum, 0};
    halo::JsonVal j = jp.parse();
    assert(j.type == halo::JsonVal::J_OBJ);
    assert(j.at("ttft").at("count").num == 20.0);
    assert(j.at("ttft").at("p50_ms").num > 50.0 && j.at("ttft").at("p99_ms").num >= j.at("ttft").at("p50_ms").num);
    assert(j.at("e2e").at("count").num == 20.0);
    assert(j.at("by_model").arr.size() == 1 && j.at("by_model").arr[0].at("model").str == "qwen4");

    fprintf(stderr, "[PASS] test_latency_histograms_and_metrics_summary (TTFT/TPOT/E2E histograms + quantiles + labeled counters)\n");
}

static void test_ollama_compat_tokenize_and_model_lookup() {
    // 1. GgufTokenizerCache::extract_gguf_path helper
    assert(halo::GgufTokenizerCache::extract_gguf_path("/models/foo.gguf", "") == "/models/foo.gguf");
    assert(halo::GgufTokenizerCache::extract_gguf_path("", "llama-server -m /models/bar.gguf --port 8099") == "/models/bar.gguf");
    assert(halo::GgufTokenizerCache::extract_gguf_path("", "llama-server --model '/models/with space.gguf' -ngl 99") == "/models/with space.gguf");

    // 2. Live loopback HTTP tests for /v1/models/{id}, /v1/tokenize, /v1/detokenize, and Ollama /api/*
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    assert(::listen(lfd, 16) == 0);

    halo::OpenAIServer srv;
    srv.model_name = "qwen4-test";
    srv.tokenize_fn = [](const std::string& text, bool add_sp) -> std::vector<int32_t> {
        std::vector<int32_t> out;
        if (add_sp) out.push_back(151644);
        for (unsigned char c : text) out.push_back(int32_t(c));
        return out;
    };
    srv.detokenize_fn = [](const std::vector<int32_t>& ids) -> std::string {
        std::string out;
        for (int32_t id : ids) if (id >= 32 && id < 127) out.push_back(char(id));
        return out;
    };
    srv.handler = [](const halo::GenRequest&, std::function<void(const std::string&, const std::string&)> cb) {
        halo::GenStats st;
        st.prompt_n = 8; st.pred_n = 2; st.finish_reason = "stop";
        st.content = "Hello Ollama!";
        if (cb) { cb("Hello ", ""); cb("Ollama!", ""); }
        return st;
    };

    std::thread th([&]() {
        for (int i = 0; i < 9; ++i) {
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) break;
            srv.handle_client(cfd);
        }
    });

    auto http_call = [port](const std::string& raw_req) -> std::string {
        int c = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        assert(::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        assert(::send(c, raw_req.data(), raw_req.size(), 0) == ssize_t(raw_req.size()));
        std::string resp;
        char buf[4096];
        ssize_t n;
        while ((n = ::recv(c, buf, sizeof(buf), 0)) > 0) resp.append(buf, size_t(n));
        ::close(c);
        return resp;
    };

    // GET /v1/models/qwen4-test (200) and /v1/models/nope (404)
    auto r1 = http_call("GET /v1/models/qwen4-test HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(r1.find("200 OK") != std::string::npos && r1.find("\"id\":\"qwen4-test\"") != std::string::npos);
    auto r2 = http_call("GET /v1/models/does-not-exist HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(r2.find("404 Not Found") != std::string::npos);

    // POST /v1/tokenize & /v1/detokenize
    std::string b_tok = "{\"prompt\":\"Hi!\",\"add_special\":true}";
    auto r3 = http_call("POST /v1/tokenize HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(b_tok.size()) + "\r\n\r\n" + b_tok);
    assert(r3.find("200 OK") != std::string::npos && r3.find("\"exact\":true") != std::string::npos && r3.find("\"count\":4") != std::string::npos);
    std::string b_dtok = "{\"tokens\":[72,105,33]}";
    auto r4 = http_call("POST /v1/detokenize HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(b_dtok.size()) + "\r\n\r\n" + b_dtok);
    assert(r4.find("200 OK") != std::string::npos && r4.find("\"text\":\"Hi!\"") != std::string::npos);

    // Ollama GET /api/version, /api/tags, POST /api/show
    auto r5 = http_call("GET /api/version HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(r5.find("200 OK") != std::string::npos && r5.find("\"version\"") != std::string::npos);
    auto r6 = http_call("GET /api/tags HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(r6.find("200 OK") != std::string::npos && r6.find("qwen4-test") != std::string::npos);
    std::string b_show = "{\"model\":\"qwen4-test\"}";
    auto r7 = http_call("POST /api/show HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(b_show.size()) + "\r\n\r\n" + b_show);
    assert(r7.find("200 OK") != std::string::npos && r7.find("\"details\"") != std::string::npos);

    // Ollama POST /api/chat (streaming NDJSON) and POST /api/generate (non-streaming JSON)
    std::string b_oc = "{\"model\":\"qwen4-test\",\"stream\":true,\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
    auto r8 = http_call("POST /api/chat HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(b_oc.size()) + "\r\n\r\n" + b_oc);
    assert(r8.find("application/x-ndjson") != std::string::npos && r8.find("Hello ") != std::string::npos && r8.find("\"done\":true") != std::string::npos);

    std::string b_og = "{\"model\":\"qwen4-test\",\"stream\":false,\"prompt\":\"hi\"}";
    auto r9 = http_call("POST /api/generate HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(b_og.size()) + "\r\n\r\n" + b_og);
    assert(r9.find("200 OK") != std::string::npos && r9.find("\"response\":\"Hello Ollama!\"") != std::string::npos && r9.find("\"done\":true") != std::string::npos);

    th.join();
    ::close(lfd);
    fprintf(stderr, "[PASS] test_ollama_compat_tokenize_and_model_lookup (/v1/models/{id} + /v1/tokenize + /v1/detokenize + Ollama API)\n");
}

static void test_stateful_responses_background_and_cancel() {
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    assert(::listen(lfd, 16) == 0);

    std::atomic<size_t> seen_msgs_turn2{0};
    halo::OpenAIServer srv;
    srv.model_name = "qwen4-test";
    srv.handler = [&](const halo::GenRequest& req, std::function<void(const std::string&, const std::string&)>) {
        halo::GenStats st;
        st.prompt_n = 5; st.pred_n = 3; st.finish_reason = "stop";
        if (req.priority <= 0 && !req.messages.empty() && req.messages.back().content == "bg-slow") {
            for (int k = 0; k < 40; ++k) {
                if (req.is_cancelled && req.is_cancelled()) { st.cancelled = true; st.finish_reason = "cancelled"; return st; }
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
            }
        }
        if (req.messages.size() >= 3) seen_msgs_turn2.store(req.messages.size());
        st.content = "Reply#" + std::to_string(req.messages.size());
        return st;
    };

    std::thread th([&]() {
        for (int i = 0; i < 7; ++i) {
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) break;
            srv.handle_client(cfd);
        }
    });

    auto http_call = [port](const std::string& raw_req) -> std::string {
        int c = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        assert(::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        assert(::send(c, raw_req.data(), raw_req.size(), 0) == ssize_t(raw_req.size()));
        std::string resp;
        char buf[4096];
        ssize_t n;
        while ((n = ::recv(c, buf, sizeof(buf), 0)) > 0) resp.append(buf, size_t(n));
        ::close(c);
        return resp;
    };
    auto extract_body = [](const std::string& r) {
        size_t s = r.find("\r\n\r\n");
        return (s == std::string::npos) ? r : r.substr(s + 4);
    };

    // 1. Create response #1 (store=true by default)
    std::string b1 = "{\"model\":\"qwen4-test\",\"input\":\"Hello turn 1\"}";
    auto r1 = http_call("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(b1.size()) + "\r\n\r\n" + b1);
    assert(r1.find("200 OK") != std::string::npos);
    halo::JsonParser jp1{extract_body(r1), 0};
    halo::JsonVal j1 = jp1.parse();
    std::string id1 = j1.at("id").str;
    assert(id1.rfind("resp-", 0) == 0 && j1.at("status").str == "completed");

    // 2. GET /v1/responses/{id1}
    auto r2 = http_call("GET /v1/responses/" + id1 + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(r2.find("200 OK") != std::string::npos && r2.find(id1) != std::string::npos);

    // 3. Chain turn 2 via previous_response_id -> handler must receive [user1, assistant1, user2] (3 messages!)
    std::string b3 = "{\"model\":\"qwen4-test\",\"previous_response_id\":\"" + id1 + "\",\"input\":\"Follow-up turn 2\"}";
    auto r3 = http_call("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(b3.size()) + "\r\n\r\n" + b3);
    assert(r3.find("200 OK") != std::string::npos);
    assert(seen_msgs_turn2.load() == 3);

    // 4. Async background response + cancel
    std::string b4 = "{\"model\":\"qwen4-test\",\"background\":true,\"input\":\"bg-slow\"}";
    auto r4 = http_call("POST /v1/responses HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(b4.size()) + "\r\n\r\n" + b4);
    assert(r4.find("200 OK") != std::string::npos);
    halo::JsonParser jp4{extract_body(r4), 0};
    halo::JsonVal j4 = jp4.parse();
    std::string bg_id = j4.at("id").str;
    assert(j4.at("status").str == "in_progress");

    auto r5 = http_call("POST /v1/responses/" + bg_id + "/cancel HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 0\r\n\r\n");
    assert(r5.find("200 OK") != std::string::npos && r5.find("\"status\":\"cancelled\"") != std::string::npos);

    // 5. DELETE /v1/responses/{id1} -> subsequent GET returns 404
    auto r6 = http_call("DELETE /v1/responses/" + id1 + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(r6.find("200 OK") != std::string::npos && r6.find("\"deleted\":true") != std::string::npos);
    auto r7 = http_call("GET /v1/responses/" + id1 + " HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(r7.find("404 Not Found") != std::string::npos);

    std::this_thread::sleep_for(std::chrono::milliseconds(60)); // let cancelled bg thread exit cleanly
    th.join();
    ::close(lfd);
    fprintf(stderr, "[PASS] test_stateful_responses_background_and_cancel (previous_response_id + GET/DELETE + background/cancel)\n");
}

static void test_regex_nfa_and_tool_choice_grammar_constraints() {
    // 1. RegexNfa date pattern YYYY-MM-DD
    auto st_date = halo::JsonSchemaState::from_regex("^[0-9]{4}-[0-9]{2}-[0-9]{2}$");
    assert(st_date.active());
    assert(st_date.can_accept("2026"));
    assert(!st_date.can_accept("abcd"));
    assert(st_date.advance("2026-12-"));
    assert(!st_date.can_stop());
    assert(st_date.can_accept("18"));
    assert(!st_date.can_accept("189"));
    assert(st_date.advance("18"));
    assert(st_date.can_stop());

    // 2. RegexNfa alternation
    auto st_yn = halo::JsonSchemaState::from_regex("^(yes|no)$");
    assert(st_yn.can_accept("ye") && st_yn.can_accept("no") && !st_yn.can_accept("maybe"));
    assert(st_yn.advance("yes") && st_yn.can_stop());

    // 3. Grammar-enforced tool_choice: "function"
    std::string tools_json = R"([{"type":"function","function":{"name":"get_weather","parameters":{"type":"object","properties":{"city":{"type":"string"}}}}}])";
    halo::JsonParser jp{tools_json, 0};
    halo::JsonVal tools_arr = jp.parse();
    auto st_tc = halo::JsonSchemaState::for_tool_choice(tools_arr.arr, "function", "get_weather");
    assert(st_tc.active() && st_tc.allow_tool_tokens());
    assert(!st_tc.can_accept("Sure, let me check!"));
    assert(st_tc.can_accept("<tool_call>\n<function=get_weather>\n"));
    assert(!st_tc.can_accept("<tool_call>\n<function=other_tool>\n"));
    assert(st_tc.advance("<tool_call>\n<function=get_weather>\n<parameter=city>\nSeattle\n</parameter>\n</function>\n</tool_call>"));
    assert(st_tc.can_stop());

    fprintf(stderr, "[PASS] test_regex_nfa_and_tool_choice_grammar_constraints (Thompson NFA regex + forced tool_choice grammar)\n");
}

static void test_priority_queue_backpressure_and_realtime_ws() {
    // 1. Bounded PriorityRequestQueue ordering + FIFO ties + backpressure rejection
    halo::PriorityRequestQueue<std::string> pq;
    pq.max_size = 3;
    assert(pq.try_push(0, "low1"));
    assert(pq.try_push(2, "high1"));
    assert(pq.try_push(2, "high2"));
    assert(!pq.try_push(1, "rejected_overflow")); // backpressure!
    std::string out;
    assert(pq.pop_highest(out) && out == "high1");
    assert(pq.pop_highest(out) && out == "high2");
    assert(pq.pop_highest(out) && out == "low1");
    assert(!pq.pop_highest(out));

    // 2. RFC 6455 Sec-WebSocket-Accept exact spec vector (RFC 6455 Section 4.2.2)
    assert(halo::ws_compute_accept_key("dGhlIHNhbXBsZSBub25jZQ==") == "s3pPLMBiTxaQ9kYGzzhZRbK+xOo=");

    // 3. PCM16 <-> WAV round-trip
    std::string pcm(320, '\x11');
    std::string wav = halo::pcm16_to_wav(pcm, 16000);
    int sr_out = 0;
    std::string pcm_back = halo::wav_extract_pcm16(wav, sr_out);
    assert(sr_out == 16000 && pcm_back == pcm);

    // 4. Live loopback WebSocket /v1/realtime handshake + audio commit + response stream + overload 503 check
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    assert(::listen(lfd, 8) == 0);

    halo::OpenAIServer srv;
    srv.model_name = "qwen4-test";
    srv.handler = [](const halo::GenRequest&, std::function<void(const std::string&, const std::string&)>) {
        halo::GenStats ov{};
        ov.cancelled = true;
        ov.overloaded = true;
        ov.finish_reason = "overloaded";
        return ov;
    };
    srv.realtime_ws_handler = [](int cfd, const std::string& q, const std::map<std::string, std::string>& hdrs) {
        halo::RealtimeCallbacks cb;
        cb.default_model = "qwen4-test";
        cb.transcribe_wav = [](const std::string& w, const std::string&) -> std::string {
            return w.size() > 44 ? "hello helios" : "";
        };
        cb.stream_chat = [](const std::string&, const std::vector<halo::ChatMessage>& msgs,
                            std::function<void(const std::string&)> on_delta) -> std::string {
            std::string reply = "Heard: " + (msgs.empty() ? "" : msgs.back().content) + ".";
            if (on_delta) on_delta(reply);
            return reply;
        };
        cb.synthesize_wav = [](const std::string&, const std::string&) -> std::string {
            return halo::pcm16_to_wav(std::string(64, '\x22'), 24000);
        };
        return halo::run_realtime_ws_session(cfd, q, hdrs, cb);
    };

    std::thread th([&]() {
        for (int i = 0; i < 2; ++i) {
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) break;
            srv.handle_client(cfd);
        }
    });

    // (a) Verify 503 + Retry-After on overloaded handler
    {
        int c = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        assert(::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        std::string body = "{\"model\":\"qwen4-test\",\"messages\":[{\"role\":\"user\",\"content\":\"hi\"}]}";
        std::string req = "POST /v1/chat/completions HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                          std::to_string(body.size()) + "\r\n\r\n" + body;
        assert(::send(c, req.data(), req.size(), 0) == ssize_t(req.size()));
        std::string resp; char buf[1024]; ssize_t n;
        while ((n = ::recv(c, buf, sizeof(buf), 0)) > 0) resp.append(buf, size_t(n));
        ::close(c);
        assert(resp.find("503 Service Unavailable") != std::string::npos);
        assert(resp.find("Retry-After: 2") != std::string::npos);
    }

    // (b) Full RFC 6455 WebSocket client session to /v1/realtime
    {
        int c = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        assert(::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        std::string hs =
            "GET /v1/realtime?model=qwen4-test HTTP/1.1\r\n"
            "Host: localhost\r\n"
            "Upgrade: websocket\r\n"
            "Connection: Upgrade\r\n"
            "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\n"
            "Sec-WebSocket-Version: 13\r\n\r\n";
        assert(::send(c, hs.data(), hs.size(), 0) == ssize_t(hs.size()));

        // Read HTTP 101 response headers
        std::string hresp;
        char ch;
        while (hresp.find("\r\n\r\n") == std::string::npos && ::recv(c, &ch, 1, 0) == 1) hresp.push_back(ch);
        assert(hresp.find("101 Switching Protocols") != std::string::npos);
        assert(hresp.find("s3pPLMBiTxaQ9kYGzzhZRbK+xOo=") != std::string::npos);

        auto send_masked = [&](uint8_t op, const std::string& pl) {
            uint8_t mask[4] = {0x12, 0x34, 0x56, 0x78};
            std::string fr;
            fr.push_back(char(0x80u | op));
            if (pl.size() < 126) {
                fr.push_back(char(0x80u | pl.size()));
            } else {
                fr.push_back(char(0x80u | 126));
                fr.push_back(char((pl.size() >> 8) & 0xFF));
                fr.push_back(char(pl.size() & 0xFF));
            }
            fr.append(reinterpret_cast<const char*>(mask), 4);
            for (size_t i = 0; i < pl.size(); ++i) fr.push_back(char(uint8_t(pl[i]) ^ mask[i & 3u]));
            assert(halo::OpenAIServer::send_all(c, fr.data(), fr.size()));
        };

        uint8_t rop = 0;
        std::string rpl;
        // 1. Expect session.created
        assert(halo::ws_read_message(c, rop, rpl) && rop == 0x1u && rpl.find("session.created") != std::string::npos);

        // 2. Append audio + commit + response.create
        std::string b64_pcm = halo::ws_base64_encode(reinterpret_cast<const uint8_t*>(pcm.data()), pcm.size());
        send_masked(0x1u, "{\"type\":\"input_audio_buffer.append\",\"audio\":\"" + b64_pcm + "\"}");
        send_masked(0x1u, "{\"type\":\"input_audio_buffer.commit\"}");
        send_masked(0x1u, "{\"type\":\"response.create\"}");

        bool got_asr = false, got_text = false, got_audio = false, got_done = false;
        for (int k = 0; k < 16 && !got_done; ++k) {
            assert(halo::ws_read_message(c, rop, rpl) && rop == 0x1u);
            if (rpl.find("input_audio_transcription.completed") != std::string::npos && rpl.find("hello helios") != std::string::npos) got_asr = true;
            if (rpl.find("response.audio_transcript.delta") != std::string::npos && rpl.find("Heard: hello helios.") != std::string::npos) got_text = true;
            if (rpl.find("response.audio.delta") != std::string::npos && rpl.find("\"sample_rate\":24000") != std::string::npos) got_audio = true;
            if (rpl.find("response.done") != std::string::npos) got_done = true;
        }
        assert(got_asr && got_text && got_audio && got_done);

        // 3. Ping -> Pong & Close
        send_masked(0x9u, "ping!");
        assert(halo::ws_read_message(c, rop, rpl) && rop == 0xAu && rpl == "ping!");
        send_masked(0x8u, "");
        assert(halo::ws_read_message(c, rop, rpl) && rop == 0x8u);
        ::close(c);
    }

    th.join();
    ::close(lfd);
    fprintf(stderr, "[PASS] test_priority_queue_backpressure_and_realtime_ws (PriorityRequestQueue + 503 + RFC6455 /v1/realtime)\n");
}

static void test_routes_api_and_remote_node_probe() {
    // Live mock remote node for health probing
    int mock_fd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(mock_fd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in maddr{}; maddr.sin_family = AF_INET; maddr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &maddr.sin_addr);
    assert(::bind(mock_fd, reinterpret_cast<sockaddr*>(&maddr), sizeof(maddr)) == 0);
    socklen_t malen = sizeof(maddr);
    assert(::getsockname(mock_fd, reinterpret_cast<sockaddr*>(&maddr), &malen) == 0);
    int live_port = ntohs(maddr.sin_port);
    assert(::listen(mock_fd, 8) == 0);

    std::atomic<bool> stop_mock{false};
    std::thread mock_th([&]() {
        while (!stop_mock.load()) {
            pollfd pfd{mock_fd, POLLIN, 0};
            if (::poll(&pfd, 1, 40) <= 0) continue;
            int cfd = ::accept(mock_fd, nullptr, nullptr);
            if (cfd < 0) break;
            char b[256]; (void)::recv(cfd, b, sizeof(b), 0);
            std::string r = "HTTP/1.1 200 OK\r\nContent-Type: application/json\r\nContent-Length: 15\r\nConnection: close\r\n\r\n{\"status\":\"ok\"}";
            (void)::send(cfd, r.data(), r.size(), 0);
            ::close(cfd);
        }
    });

    std::string cfg_path = "/tmp/helios_routes_test_" + std::to_string(::getpid()) + ".json";
    halo::HubConfig cfg;
    halo::ModelProfile m1;
    m1.id = "pool-llm"; m1.runner = "proxy"; m1.health_path = "/health";
    m1.proxy_urls = {"http://127.0.0.1:19998", "http://127.0.0.1:" + std::to_string(live_port)};
    m1.fallback_models = {"backup-llm"};
    halo::ModelProfile m2;
    m2.id = "backup-llm"; m2.runner = "helios"; m2.model_path = "/models/backup.gguf";
    cfg.models = {m1, m2};

    halo::ModelOrchestrator orch;
    orch.init("/bin/true", cfg_path, cfg);

    // Check models_status_json exposes proxy_urls and fallback_models
    std::string msj = orch.models_status_json();
    assert(msj.find("\"fallback_models\":[\"backup-llm\"]") != std::string::npos);
    assert(msj.find("\"proxy_urls\":[\"http://127.0.0.1:19998\"") != std::string::npos);

    halo::HeliosAdminController admin("cpu");
    admin.attach_orchestrator(&orch);

    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int srv_port = ntohs(addr.sin_port);
    assert(::listen(lfd, 8) == 0);

    halo::OpenAIServer srv;
    srv.admin_http_handler = [&](int cfd, const std::string& m, const std::string& p, const std::string& q,
                                 const std::map<std::string, std::string>& hdrs, const std::string& b) {
        return admin.handle_admin_http(cfd, m, p, q, hdrs, b);
    };
    std::thread sth([&]() {
        for (int i = 0; i < 3; ++i) {
            int cfd = ::accept(lfd, nullptr, nullptr);
            if (cfd < 0) break;
            srv.handle_client(cfd);
        }
    });

    auto http_call = [srv_port](const std::string& raw) {
        int c = ::socket(AF_INET, SOCK_STREAM, 0);
        sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(srv_port));
        inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
        assert(::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
        assert(::send(c, raw.data(), raw.size(), 0) == ssize_t(raw.size()));
        std::string r; char buf[4096]; ssize_t n;
        while ((n = ::recv(c, buf, sizeof(buf), 0)) > 0) r.append(buf, size_t(n));
        ::close(c);
        return r;
    };

    // 1. PUT /api/routes
    std::string put_body = "{\"routes\":[{\"name\":\"coding\",\"strategy\":\"fallback\",\"targets\":[\"pool-llm\",\"backup-llm\"]}]}";
    auto r1 = http_call("PUT /api/routes HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: " +
                        std::to_string(put_body.size()) + "\r\n\r\n" + put_body);
    assert(r1.find("200 OK") != std::string::npos && r1.find("\"name\":\"coding\"") != std::string::npos);

    // 2. GET /api/routes
    auto r2 = http_call("GET /api/routes HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n");
    assert(r2.find("200 OK") != std::string::npos && r2.find("\"coding\"") != std::string::npos && r2.find("\"remote_pools\"") != std::string::npos);

    // 3. POST /api/routes/probe
    auto r3 = http_call("POST /api/routes/probe HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\nContent-Length: 2\r\n\r\n{}");
    assert(r3.find("200 OK") != std::string::npos);
    assert(r3.find("\"healthy\":true") != std::string::npos);
    assert(r3.find("\"healthy\":false") != std::string::npos);

    sth.join();
    ::close(lfd);
    orch.shutdown();
    stop_mock.store(true);
    mock_th.join();
    ::close(mock_fd);
    std::error_code ec;
    std::filesystem::remove(cfg_path, ec);
    fprintf(stderr, "[PASS] test_routes_api_and_remote_node_probe (GET/PUT /api/routes + live POST /api/routes/probe)\n");
}

static void test_realtime_server_vad_and_barge_in() {
    // Helper to synthesize PCM16 chunks at 16kHz (100ms = 1600 samples = 3200 bytes)
    auto make_pcm16 = [](int ms, int16_t amp) {
        size_t n = size_t(ms) * 16;
        std::string out(n * 2, '\0');
        for (size_t i = 0; i < n; ++i) {
            int16_t v = (i & 1) ? amp : int16_t(-amp);
            out[i * 2] = char(v & 0xFF);
            out[i * 2 + 1] = char((v >> 8) & 0xFF);
        }
        return out;
    };

    std::string loud_100ms = make_pcm16(100, 12000); // RMS ~0.366
    std::string quiet_100ms = make_pcm16(100, 0);    // RMS = 0.0
    assert(halo::pcm16_rms(loud_100ms) > 0.3f);
    assert(halo::pcm16_rms(quiet_100ms) == 0.0f);

    // 1. Direct ServerVadState state machine check
    {
        halo::ServerVadState vad;
        vad.cfg.enabled = true;
        vad.cfg.threshold = 0.05f;
        vad.cfg.prefix_padding_ms = 100;
        vad.cfg.min_speech_ms = 100;
        vad.cfg.silence_duration_ms = 200;

        auto s0 = vad.feed(quiet_100ms, 16000);
        assert(!s0.speech_started && !s0.speech_stopped);
        auto s1 = vad.feed(loud_100ms, 16000);
        assert(s1.speech_started && !s1.speech_stopped);
        auto s2 = vad.feed(quiet_100ms, 16000);
        assert(!s2.speech_stopped);
        auto s3 = vad.feed(quiet_100ms, 16000);
        assert(s3.speech_stopped && s3.committed_pcm.size() >= loud_100ms.size() * 2); // includes prefix + speech + trailing silence
    }

    // 2. Live WebSocket /v1/realtime Server VAD + Barge-In cancellation test
    int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
    int opt = 1;
    setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = 0;
    inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
    assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
    socklen_t alen = sizeof(addr);
    assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
    int port = ntohs(addr.sin_port);
    assert(::listen(lfd, 8) == 0);

    std::atomic<bool> saw_barge_cancel{false};
    halo::OpenAIServer srv;
    srv.realtime_ws_handler = [&](int cfd, const std::string& q, const std::map<std::string, std::string>& hdrs) {
        halo::RealtimeCallbacks cb;
        cb.default_model = "vad-test";
        cb.transcribe_wav = [](const std::string& w, const std::string&) -> std::string {
            return w.size() > 44 ? "tell me a long story" : "";
        };
        cb.stream_chat_cancel = [&](const std::string&, const std::vector<halo::ChatMessage>&,
                                    std::function<void(const std::string&)> on_delta,
                                    std::function<bool()> is_cancelled) -> std::string {
            if (on_delta) on_delta("Once upon a time ");
            for (int k = 0; k < 60; ++k) {
                if (is_cancelled && is_cancelled()) {
                    saw_barge_cancel.store(true);
                    return "Once upon a time ";
                }
                std::this_thread::sleep_for(std::chrono::milliseconds(15));
            }
            return "Once upon a time finished.";
        };
        return halo::run_realtime_ws_session(cfd, q, hdrs, cb);
    };

    std::thread sth([&]() {
        int cfd = ::accept(lfd, nullptr, nullptr);
        if (cfd >= 0) srv.handle_client(cfd);
    });

    int c = ::socket(AF_INET, SOCK_STREAM, 0);
    sockaddr_in a{}; a.sin_family = AF_INET; a.sin_port = htons(uint16_t(port));
    inet_pton(AF_INET, "127.0.0.1", &a.sin_addr);
    assert(::connect(c, reinterpret_cast<sockaddr*>(&a), sizeof(a)) == 0);
    std::string hs =
        "GET /v1/realtime HTTP/1.1\r\nHost: localhost\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n"
        "Sec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\r\nSec-WebSocket-Version: 13\r\n\r\n";
    assert(::send(c, hs.data(), hs.size(), 0) == ssize_t(hs.size()));
    std::string hresp; char ch;
    while (hresp.find("\r\n\r\n") == std::string::npos && ::recv(c, &ch, 1, 0) == 1) hresp.push_back(ch);
    assert(hresp.find("101 Switching Protocols") != std::string::npos);

    auto send_masked = [&](uint8_t op, const std::string& pl) {
        uint8_t mask[4] = {0x55, 0xAA, 0x11, 0x22};
        std::string fr;
        fr.push_back(char(0x80u | op));
        if (pl.size() < 126) {
            fr.push_back(char(0x80u | pl.size()));
        } else {
            fr.push_back(char(0x80u | 126));
            fr.push_back(char((pl.size() >> 8) & 0xFF));
            fr.push_back(char(pl.size() & 0xFF));
        }
        fr.append(reinterpret_cast<const char*>(mask), 4);
        for (size_t i = 0; i < pl.size(); ++i) fr.push_back(char(uint8_t(pl[i]) ^ mask[i & 3u]));
        assert(halo::OpenAIServer::send_all(c, fr.data(), fr.size()));
    };

    uint8_t rop = 0; std::string rpl;
    assert(halo::ws_read_message(c, rop, rpl) && rpl.find("session.created") != std::string::npos);

    // Enable Server VAD + Barge-In
    send_masked(0x1u, "{\"type\":\"session.update\",\"session\":{\"modalities\":[\"text\"],\"turn_detection\":{\"type\":\"server_vad\",\"threshold\":0.05,\"prefix_padding_ms\":100,\"min_speech_ms\":50,\"silence_duration_ms\":200,\"create_response\":true,\"interrupt_response\":true}}}");
    assert(halo::ws_read_message(c, rop, rpl) && rpl.find("session.updated") != std::string::npos && rpl.find("server_vad") != std::string::npos);

    // Stream speech + silence using raw binary frames (opcode 0x2)
    send_masked(0x2u, loud_100ms);
    send_masked(0x2u, quiet_100ms);
    send_masked(0x2u, quiet_100ms);

    bool got_start = false, got_stop = false, got_delta = false;
    for (int k = 0; k < 12 && !got_delta; ++k) {
        assert(halo::ws_read_message(c, rop, rpl));
        if (rpl.find("input_audio_buffer.speech_started") != std::string::npos) got_start = true;
        if (rpl.find("input_audio_buffer.speech_stopped") != std::string::npos) got_stop = true;
        if (rpl.find("response.audio_transcript.delta") != std::string::npos) got_delta = true;
    }
    assert(got_start && got_stop && got_delta);

    // BARGE-IN: send loud speech while assistant turn is still streaming!
    send_masked(0x2u, loud_100ms);
    bool got_cancelled = false;
    for (int k = 0; k < 8 && !got_cancelled; ++k) {
        assert(halo::ws_read_message(c, rop, rpl));
        if (rpl.find("response.cancelled") != std::string::npos) got_cancelled = true;
    }
    assert(got_cancelled);

    send_masked(0x8u, "");
    ::close(c);
    sth.join();
    ::close(lfd);
    assert(saw_barge_cancel.load());
    fprintf(stderr, "[PASS] test_realtime_server_vad_and_barge_in (Server VAD auto-turn + instant barge-in stream cancel)\n");
}

static void test_compiled_grammar_mask_cache_and_paged_kv() {
    // 1. CompiledGrammarMaskCache parity vs uncached scan_full_vocab_top32 + hit tracking + LRU eviction
    struct TinyTok {
        int32_t id_im_end = 10;
        int32_t id_eos = 11;
        int32_t id_eot = 12;
        int32_t id_tool_call_s = 13;
        int32_t id_tool_call_e = 14;
        std::vector<std::string> vocab;
        bool is_stop(int32_t id) const { return id == id_im_end || id == id_eos || id == id_eot; }
        std::string decode_token(int32_t id) const {
            if (id < 0 || id >= int32_t(vocab.size())) return "";
            return vocab[size_t(id)];
        }
    } tok;
    tok.vocab = {
        "{", "}", "\"ok\"", ":", "true", "false", ",", " ", "hello", "123",
        "<|im_end|>", "<|eos|>", "<|eot|>", "<tool_call>", "</tool_call>"
    };
    const int n_vocab = int(tok.vocab.size());
    std::vector<float> logits(size_t(n_vocab), -2.0f);
    logits[0] = 5.0f;  // "{"
    logits[2] = 4.5f;  // "\"ok\""
    logits[3] = 4.0f;  // ":"
    logits[4] = 3.5f;  // "true"
    logits[5] = 3.0f;  // "false"
    logits[1] = 2.5f;  // "}"
    logits[8] = 9.0f;  // "hello" (invalid at JSON root!)
    logits[10] = 6.0f; // <|im_end|>

    halo::JsonParser jp{"{\"type\":\"object\",\"properties\":{\"ok\":{\"type\":\"boolean\"}},\"required\":[\"ok\"],\"additionalProperties\":false}", 0};
    auto schema = halo::JsonSchemaCompiled::compile_schema(jp.parse());
    assert(schema != nullptr);

    halo::CompiledGrammarMaskCache cache(2); // small LRU to exercise eviction
    halo::JsonSchemaState st1(schema);
    halo::JsonSchemaState st2(schema);

    float uv[32], cv[32];
    int32_t ui[32], ci[32];
    int uk = halo::TokenConstraintSampler::scan_full_vocab_top32(st1, tok, logits.data(), n_vocab, false, uv, ui);
    int ck = halo::TokenConstraintSampler::scan_full_vocab_top32_cached(cache, st1, tok, logits.data(), n_vocab, false, cv, ci);
    assert(uk == ck && uk >= 1);
    assert(ui[0] == ci[0] && ci[0] == 0); // "{" is top valid, "hello" (9.0) rejected!
    assert(cache.misses() == 1 && cache.hits() == 0);

    // Repeat on identical state -> cache hit!
    int ck2 = halo::TokenConstraintSampler::scan_full_vocab_top32_cached(cache, st2, tok, logits.data(), n_vocab, true, cv, ci);
    assert(ck2 == 1 && ci[0] == 0);
    assert(cache.hits() == 1 && cache.misses() == 1);

    // Advance through 3 distinct states to verify LRU cap == 2
    assert(st1.advance("{"));
    (void)halo::TokenConstraintSampler::scan_full_vocab_top32_cached(cache, st1, tok, logits.data(), n_vocab, true, cv, ci);
    assert(ci[0] == 2); // "\"ok\""
    assert(st1.advance("\"ok\""));
    (void)halo::TokenConstraintSampler::scan_full_vocab_top32_cached(cache, st1, tok, logits.data(), n_vocab, true, cv, ci);
    assert(ci[0] == 3); // ":"
    assert(cache.size() <= 2);

    // 2. PagedKvBlockPool: 4 concurrent slots sharing a 128-token prefix (block_size=64) + CoW + LRU eviction
    halo::PagedKvBlockPool pool(12, 64);
    std::vector<int32_t> sys_prefix(128);
    for (int i = 0; i < 128; ++i) sys_prefix[size_t(i)] = 1000 + i;

    for (int slot = 0; slot < 4; ++slot) {
        std::vector<int32_t> prompt = sys_prefix;
        for (int j = 0; j < 20; ++j) prompt.push_back(5000 + slot * 100 + j);
        auto r = pool.bind_slot_prompt(slot, prompt);
        assert(r.ok && r.allocated_blocks == 3);
        if (slot == 0) assert(r.cached_tokens == 0);
        else assert(r.cached_tokens == 128);
    }
    auto st = pool.stats();
    assert(st.active_slots == 4);
    assert(st.shared_blocks == 2);
    assert(st.used_blocks == 6); // 2 shared + 4 unique tails (instead of 12!)
    assert(st.memory_saved_ratio > 0.45);
    assert(pool.stats_json().find("\"shared_blocks\":2") != std::string::npos);

    // Bind slot 4 to exact 128-token prefix (tail block is shared!) -> append_token allocates fresh block cleanly
    auto r4 = pool.bind_slot_prompt(4, sys_prefix);
    assert(r4.ok && r4.cached_tokens == 128 && r4.allocated_blocks == 2);
    int32_t cow_src = -1;
    int32_t new_blk = pool.append_token(4, 9999, &cow_src);
    assert(new_blk >= 0 && new_blk != r4.block_table.back());

    // Release all slots -> sealed prefix blocks stay warm in LRU cache, then reuse on re-bind
    for (int slot = 0; slot < 5; ++slot) pool.release_slot(slot);
    auto st_idle = pool.stats();
    assert(st_idle.active_slots == 0 && st_idle.cached_blocks == 2);

    auto r_warm = pool.bind_slot_prompt(0, sys_prefix);
    assert(r_warm.ok && r_warm.cached_tokens == 128);
    pool.release_slot(0);

    // Trigger LRU eviction under block pressure (pool has only 12 blocks total)
    std::vector<int32_t> big_prompt(12 * 64);
    for (size_t i = 0; i < big_prompt.size(); ++i) big_prompt[i] = int32_t(90000 + i);
    auto r_big = pool.bind_slot_prompt(1, big_prompt);
    assert(r_big.ok && r_big.allocated_blocks == 12);
    assert(pool.stats().evictions >= 2);
    fprintf(stderr, "[PASS] test_compiled_grammar_mask_cache_and_paged_kv (bitset LRU cache + 8-slot CoW paged KV prefix sharing)\n");
}

static void test_hf_model_puller_and_disk_space() {
    halo::ModelPullManager puller;
    assert(halo::ModelPullManager::is_safe_repo_id("unsloth/Qwen3.5-9B-GGUF"));
    assert(!halo::ModelPullManager::is_safe_repo_id("../escape/repo"));
    assert(!halo::ModelPullManager::is_safe_repo_id("no-slash"));
    assert(!halo::ModelPullManager::is_safe_repo_id("org/repo;rm -rf /"));
    assert(halo::ModelPullManager::is_safe_filename("Qwen3.5-9B-Q4_K_M.gguf"));
    assert(!halo::ModelPullManager::is_safe_filename("../evil.gguf"));
    assert(!halo::ModelPullManager::is_safe_filename("bad;file.gguf"));

    std::string dj = halo::ModelPullManager::disk_space_json("/tmp");
    halo::JsonParser djp{dj, 0};
    auto dval = djp.parse();
    assert(dval.type == halo::JsonVal::J_OBJ && dval.at("total_gb").num > 0.0);

    puller.test_exec_override = [](const std::vector<std::string>& args) -> std::string {
        const std::string& url = args.back();
        if (url.find("/api/models?") != std::string::npos) {
            return "[{\"id\":\"unsloth/Qwen3.5-9B-GGUF\",\"downloads\":42000,\"likes\":310,\"lastModified\":\"2026-04-01\"}]";
        }
        if (url.find("/tree/main") != std::string::npos) {
            return "[{\"path\":\"README.md\",\"size\":1024},"
                   "{\"path\":\"Qwen3.5-9B-Q4_K_M.gguf\",\"lfs\":{\"size\":5368709120}},"
                   "{\"path\":\"mmproj-F16.gguf\",\"size\":629145600}]";
        }
        return "";
    };

    std::string sr = puller.search_hf_json("Qwen3.5", 10);
    assert(sr.find("\"ok\":true") != std::string::npos);
    assert(sr.find("unsloth/Qwen3.5-9B-GGUF") != std::string::npos);
    assert(sr.find("42000") != std::string::npos);

    std::string fl = puller.list_hf_files_json("unsloth/Qwen3.5-9B-GGUF");
    assert(fl.find("\"ok\":true") != std::string::npos);
    assert(fl.find("Qwen3.5-9B-Q4_K_M.gguf") != std::string::npos);
    assert(fl.find("README.md") == std::string::npos); // non-GGUF filtered out
    assert(fl.find("\"is_mmproj\":true") != std::string::npos);

    halo::PullJob job;
    job.repo_id = "unsloth/Qwen3.5-9B-GGUF";
    job.filename = "Qwen3.5-9B-Q4_K_M.gguf";
    job.dest_path = "/models/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf";
    auto prof = halo::ModelPullManager::build_profile_for_pull(job);
    assert(prof.id == "qwen3.5-9b-q4_k_m");
    assert(prof.runner == "command");
    assert(prof.command.find("/models/unsloth/Qwen3.5-9B-GGUF/Qwen3.5-9B-Q4_K_M.gguf") != std::string::npos);
    fprintf(stderr, "[PASS] test_hf_model_puller_and_disk_space (HF search/files, statvfs disk check, safe path validation, auto-profile)\n");
}

static void test_observability_alerts_and_w3c_otlp_traces() {
    std::string dir = "/tmp/helios_test_obs_" + std::to_string(::getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);

    // 1. W3C traceparent parse/format & OTLP span JSON
    std::string tid, psid;
    assert(halo::parse_w3c_traceparent("00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01", tid, psid));
    assert(tid == "4bf92f3577b34da6a3ce929d0e0e4736" && psid == "00f067aa0ba902b7");
    assert(halo::format_w3c_traceparent(tid, psid) == "00-4bf92f3577b34da6a3ce929d0e0e4736-00f067aa0ba902b7-01");
    assert(!halo::parse_w3c_traceparent("invalid-header", tid, psid));

    halo::TraceSpan sp;
    sp.trace_id = tid;
    sp.span_id = "1234567890abcdef";
    sp.parent_span_id = psid;
    sp.name = "POST /v1/chat/completions";
    sp.endpoint = "/v1/chat/completions";
    sp.model = "qwen3.5-9b";
    sp.http_status = 200;
    sp.duration_ms = 42.5;
    sp.prompt_tokens = 20;
    sp.completion_tokens = 15;
    std::string otlp = halo::ObservabilityManager::build_otlp_span_json(sp);
    assert(otlp.find("\"resourceSpans\"") != std::string::npos);
    assert(otlp.find(tid) != std::string::npos);
    assert(otlp.find("gen_ai.request.model") != std::string::npos);

    // 2. Alert config persistence + cooldown suppression + forced test alert
    int deliver_calls = 0;
    {
        halo::ObservabilityManager obs;
        obs.init(dir);
        obs.test_deliver_hook = [&](const std::string& url, const std::string&, const std::string&, std::string&) {
            deliver_calls++;
            return url.find("ntfy.example") != std::string::npos;
        };
        halo::JsonParser jp{"{\"enabled\":true,\"ntfy_url\":\"https://ntfy.example/helios\",\"gpu_temp_threshold_c\":85,\"cooldown_seconds\":300}", 0};
        assert(obs.update_config_from_json(jp.parse()));

        auto a1 = obs.trigger_alert("failover", "warn", "Failover", "Switched to backup", false, true);
        assert(a1.id > 0 && a1.delivered);
        // Same key within cooldown -> suppressed!
        auto a2 = obs.trigger_alert("failover", "warn", "Failover", "Switched again", false, true);
        assert(a2.id == 0);
        assert(deliver_calls == 1);

        // Forced test alert bypasses cooldown!
        auto a3 = obs.trigger_alert("test", "info", "Test Alert", "Hello", true, true);
        assert(a3.id > 0 && a3.delivered && deliver_calls == 2);
        obs.record_span(sp);
        assert(obs.traces_json().find(tid) != std::string::npos);
    }

    // 3. Reload persisted config + live Admin API HTTP endpoints (/api/alerts/config, /api/alerts/test, /api/alerts/history, /api/traces)
    {
        halo::HeliosAdminController admin;
        admin.init_auth_audit(dir);
        assert(admin.obs.get_config().enabled);
        assert(admin.obs.get_config().ntfy_url == "https://ntfy.example/helios");
        assert(admin.obs.get_config().gpu_temp_threshold_c == 85);
        admin.obs.test_deliver_hook = [](const std::string&, const std::string&, const std::string&, std::string&) { return true; };

        halo::OpenAIServer srv;
        srv.admin_http_handler = [&](int fd, const std::string& m, const std::string& p, const std::string& q,
                                     const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return admin.handle_admin_http(fd, m, p, q, hdrs, b);
        };

        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        int opt = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = 0;
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        socklen_t alen = sizeof(addr);
        assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
        int port = ntohs(addr.sin_port);
        assert(::listen(lfd, 8) == 0);

        std::thread sth([&]() {
            for (int k = 0; k < 4; ++k) {
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd >= 0) srv.handle_client(cfd);
            }
        });

        auto r_get = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/api/alerts/config", "");
        assert(r_get.ok && r_get.status == 200 && r_get.body.find("https://ntfy.example/helios") != std::string::npos);

        auto r_test = halo::http_request_simple("POST", "http://127.0.0.1:" + std::to_string(port) + "/api/alerts/test", "{}");
        assert(r_test.ok && r_test.status == 200 && r_test.body.find("\"ok\":true") != std::string::npos);

        auto r_hist = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/api/alerts/history", "");
        assert(r_hist.ok && r_hist.status == 200 && r_hist.body.find("Helios Test Alert") != std::string::npos);

        admin.obs.record_span(sp);
        auto r_tr = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/api/traces", "");
        assert(r_tr.ok && r_tr.status == 200 && r_tr.body.find(tid) != std::string::npos);

        sth.join();
        ::close(lfd);
    }

    fs::remove_all(dir);
    fprintf(stderr, "[PASS] test_observability_alerts_and_w3c_otlp_traces (ntfy/webhook cooldown + persistence + W3C traceparent + OTLP JSON)\n");
}

static void test_openai_files_and_batches_api() {
    std::string dir = "/tmp/helios_test_batches_" + std::to_string(::getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);

    halo::HeliosAdminController admin;
    admin.init_auth_audit(dir);
    std::atomic<int> low_prio_hits{0};
    admin.batches.custom_executor = [&](const std::string& ep, const std::string& body) -> std::pair<int, std::string> {
        assert(ep == "/v1/chat/completions");
        if (body.find("\"priority\":\"low\"") != std::string::npos &&
            body.find("\"stream\":false") != std::string::npos) {
            low_prio_hits.fetch_add(1);
        }
        return {200, "{\"id\":\"chatcmpl-batch\",\"choices\":[{\"message\":{\"role\":\"assistant\",\"content\":\"batch-ok\"}}]}"};
    };

    halo::OpenAIServer srv;
    srv.v1_files_batches_handler = [&](int fd, const std::string& m, const std::string& p, const std::string& q,
                                       const std::map<std::string, std::string>& hdrs, const std::string& b) {
        return admin.handle_v1_files_batches(fd, m, p, q, hdrs, b);
    };

    const int port = 18998;
    std::thread sth([&]() { srv.serve("127.0.0.1", port); });
    std::this_thread::sleep_for(std::chrono::milliseconds(150));

    // 1. POST /v1/files (JSON content upload)
    std::string jsonl =
        "{\"custom_id\":\"req-1\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi 1\"}]}}\n"
        "{\"custom_id\":\"req-2\",\"method\":\"POST\",\"url\":\"/v1/chat/completions\",\"body\":{\"model\":\"qwen\",\"messages\":[{\"role\":\"user\",\"content\":\"hi 2\"}]}}\n";
    std::string upload_body = "{\"filename\":\"jobs.jsonl\",\"purpose\":\"batch\",\"content\":\"" + halo::json_escape(jsonl) + "\"}";
    auto r_up = halo::http_request_simple("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/files", upload_body);
    assert(r_up.ok && r_up.status == 200);
    halo::JsonParser up_jp{r_up.body, 0};
    auto up_val = up_jp.parse();
    std::string file_id = up_val.at("id").str;
    assert(file_id.rfind("file-", 0) == 0);

    // 2. GET /v1/files lists it
    auto r_lf = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/v1/files", "");
    assert(r_lf.ok && r_lf.status == 200 && r_lf.body.find(file_id) != std::string::npos);

    // 3. POST /v1/batches -> poll until completed
    auto r_cb = halo::http_request_simple("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/batches",
                                          "{\"input_file_id\":\"" + file_id + "\",\"endpoint\":\"/v1/chat/completions\",\"completion_window\":\"24h\"}");
    assert(r_cb.ok && r_cb.status == 200);
    halo::JsonParser cb_jp{r_cb.body, 0};
    std::string batch_id = cb_jp.parse().at("id").str;
    assert(batch_id.rfind("batch_", 0) == 0);

    std::string output_file_id;
    bool completed = false;
    for (int i = 0; i < 40; ++i) {
        auto r_gb = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/v1/batches/" + batch_id, "");
        assert(r_gb.ok && r_gb.status == 200);
        halo::JsonParser gb_jp{r_gb.body, 0};
        auto bv = gb_jp.parse();
        if (bv.at("status").str == "completed") {
            completed = true;
            output_file_id = bv.at("output_file_id").str;
            assert(int(bv.at("request_counts").at("completed").num) == 2);
            break;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(25));
    }
    assert(completed && !output_file_id.empty());
    assert(low_prio_hits.load() == 2);

    // 4. Download output file content
    auto r_out = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/v1/files/" + output_file_id + "/content", "");
    assert(r_out.ok && r_out.status == 200);
    assert(r_out.body.find("\"custom_id\":\"req-1\"") != std::string::npos);
    assert(r_out.body.find("\"custom_id\":\"req-2\"") != std::string::npos);
    assert(r_out.body.find("batch-ok") != std::string::npos);

    // 5. Cancel + Delete file
    auto r_can = halo::http_request_simple("POST", "http://127.0.0.1:" + std::to_string(port) + "/v1/batches/" + batch_id + "/cancel", "{}");
    assert(r_can.ok && r_can.status == 200);
    auto r_del = halo::http_request_simple("DELETE", "http://127.0.0.1:" + std::to_string(port) + "/v1/files/" + file_id, "");
    assert(r_del.ok && r_del.status == 200 && r_del.body.find("\"deleted\":true") != std::string::npos);

    srv.stop_flag.store(true);
    sth.join();
    fs::remove_all(dir);
    fprintf(stderr, "[PASS] test_openai_files_and_batches_api (/v1/files + /v1/batches idle-priority queue + output download + cancel/delete)\n");
}

static void test_paged_kv_peer_slot_and_prometheus() {
    halo::PagedKvBlockPool pool(32, 64);
    std::vector<int32_t> shared_sys(192);
    for (int i = 0; i < 192; ++i) shared_sys[size_t(i)] = 2000 + i;
    auto b0 = pool.bind_slot_prompt(0, shared_sys);
    assert(b0.ok && b0.allocated_blocks == 3);

    std::vector<int32_t> q = shared_sys;
    q.push_back(777);
    auto peer = pool.find_best_peer_slot(1, q);
    assert(peer.first == 0 && peer.second == 192);

    auto b1 = pool.bind_slot_prompt(1, q);
    assert(b1.ok && b1.cached_tokens == 192);
    std::string prom = pool.render_prometheus();
    assert(prom.find("helios_paged_kv_blocks_shared 3\n") != std::string::npos);
    assert(prom.find("helios_paged_kv_prefix_hits_total 3\n") != std::string::npos);
    fprintf(stderr, "[PASS] test_paged_kv_peer_slot_and_prometheus (cross-slot peer prefix lookup + Prometheus metrics)\n");
}

static void test_benchmark_suite_and_persistence() {
    std::string dir = "/tmp/helios_test_bench_" + std::to_string(::getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);

    std::string run_id;
    {
        halo::BenchmarkManager bm;
        bm.init(dir, 18080);
        bm.custom_executor = [](const std::string&, const std::string& req) -> halo::BenchmarkManager::ExecOut {
            halo::BenchmarkManager::ExecOut out;
            out.status = 200;
            out.ttft_ms = 25.0;
            out.total_ms = 250.0;
            if (req.find("json_schema") != std::string::npos) {
                assert(req.find("\"max_tokens\":1024") != std::string::npos);
                out.body = "{\"choices\":[{\"finish_reason\":\"stop\",\"message\":{\"content\":\"{\\\"ok\\\":true,\\\"score\\\":42}\",\"reasoning_content\":\"thinking...\"}}],\"usage\":{\"prompt_tokens\":30,\"completion_tokens\":10}}";
            } else if (req.find("get_weather") != std::string::npos) {
                assert(req.find("\"max_tokens\":1024") != std::string::npos);
                out.body = "{\"choices\":[{\"finish_reason\":\"tool_calls\",\"message\":{\"content\":\"\",\"reasoning_content\":\"thinking...\",\"tool_calls\":[{\"id\":\"c1\",\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"arguments\":\"{\\\"city\\\":\\\"Seattle\\\"}\"}}]}}],\"usage\":{\"prompt_tokens\":40,\"completion_tokens\":12}}";
            } else {
                out.body = "{\"choices\":[{\"finish_reason\":\"stop\",\"message\":{\"content\":\"Bench throughput response tokens.\"}}],\"usage\":{\"prompt_tokens\":64,\"completion_tokens\":50}}";
            }
            return out;
        };
        run_id = bm.start_run("qwen3.5-9b", "full", 64, "", /*sync_for_test=*/true);
        std::string rj;
        assert(bm.get_run_json(run_id, rj));
        assert(rj.find("\"status\":\"completed\"") != std::string::npos);
        assert(rj.find("\"json_schema_pass\":1") != std::string::npos);
        assert(rj.find("\"tool_call_pass\":1") != std::string::npos);
        assert(rj.find("\"decode_tps\":200") != std::string::npos);
    }

    // Reload persisted runs from disk
    {
        halo::BenchmarkManager bm2;
        bm2.init(dir, 18080);
        assert(bm2.runs_json().find(run_id) != std::string::npos);
        assert(bm2.delete_run(run_id));
        assert(bm2.runs_json().find(run_id) == std::string::npos);
    }

    fs::remove_all(dir);
    fprintf(stderr, "[PASS] test_benchmark_suite_and_persistence (full perf + JSON Schema + tool-call suite + disk persistence)\n");
}

static void test_response_cache_and_pin_eviction() {
    std::string dir = "/tmp/helios_test_rcache_" + std::to_string(::getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);

    {
        halo::ResponseCache rc;
        rc.init(dir);
        halo::JsonParser jp{"{\"enabled\":true,\"cache_temp_zero_only\":true,\"ttl_seconds\":600,\"max_entries\":2}", 0};
        assert(rc.update_config_from_json(jp.parse()));

        std::map<std::string, std::string> hdrs;
        std::string k1, m1, p1;
        // temperature=0.7 rejected when cache_temp_zero_only=true
        assert(!rc.compute_cache_key("/v1/chat/completions", "{\"model\":\"qwen\",\"temperature\":0.7,\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]}", hdrs, k1, m1, p1));
        // temperature=0 accepted
        assert(rc.compute_cache_key("/v1/chat/completions", "{\"model\":\"qwen\",\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]}", hdrs, k1, m1, p1));
        assert(m1 == "qwen" && p1 == "a");
        // X-Helios-Cache: no-store bypasses
        std::map<std::string, std::string> bypass{{"x-helios-cache", "no-store"}};
        assert(!rc.compute_cache_key("/v1/chat/completions", "{\"model\":\"qwen\",\"temperature\":0,\"messages\":[{\"role\":\"user\",\"content\":\"a\"}]}", bypass, k1, m1, p1));

        rc.store(k1, "qwen", "/v1/chat/completions", "a", 200, "{\"ok\":1}");
        assert(rc.set_pin(k1, true));
        rc.store("key2", "qwen", "/v1/chat/completions", "b", 200, "{\"ok\":2}");
        // Inserting key3 exceeds max_entries=2 -> must evict unpinned key2, keeping pinned k1!
        rc.store("key3", "qwen", "/v1/chat/completions", "c", 200, "{\"ok\":3}");

        std::string out; int st = 0;
        assert(rc.lookup(k1, out, st) && out == "{\"ok\":1}" && st == 200);
        assert(!rc.lookup("key2", out, st));
        assert(rc.lookup("key3", out, st) && out == "{\"ok\":3}");

        // clear(false) removes unpinned key3 while keeping pinned k1
        assert(rc.clear(false) == 1);
        assert(rc.lookup(k1, out, st));
        assert(!rc.lookup("key3", out, st));
    }

    // Verify config persisted across reload
    {
        halo::ResponseCache rc2;
        rc2.init(dir);
        assert(rc2.get_config().enabled && rc2.get_config().max_entries == 2);
    }

    fs::remove_all(dir);
    fprintf(stderr, "[PASS] test_response_cache_and_pin_eviction (temp=0 gating, bypass header, pin-protected LRU, config persistence)\n");
}

static void test_ops_persistence_backup_restore_and_openapi_docs() {
    std::string dir = "/tmp/helios_test_ops_" + std::to_string(::getpid());
    fs::remove_all(dir);
    fs::create_directories(dir);

    // 1. BatchManager persists completed jobs across restart
    std::string persisted_batch_id;
    {
        halo::BatchManager bm;
        bm.init(dir, 18080);
        bm.custom_executor = [](const std::string&, const std::string&) { return std::make_pair(200, std::string("{\"ok\":true}")); };
        auto f = bm.store_file("in.jsonl", "batch", "{\"custom_id\":\"1\",\"body\":{\"model\":\"qwen\"}}\n");
        std::string err;
        auto job = bm.create_batch(f.id, "/v1/chat/completions", "24h", "", err);
        assert(job != nullptr);
        persisted_batch_id = job->id;
        for (int i = 0; i < 40; ++i) {
            std::string bj;
            if (bm.get_batch_json(persisted_batch_id, bj) && bj.find("\"status\":\"completed\"") != std::string::npos) break;
            std::this_thread::sleep_for(std::chrono::milliseconds(15));
        }
    }
    {
        halo::BatchManager bm2;
        bm2.init(dir, 18080);
        std::string bj;
        assert(bm2.get_batch_json(persisted_batch_id, bj));
        assert(bj.find("\"status\":\"completed\"") != std::string::npos);
    }

    // 2. Live HTTP check: /openapi.json, /docs, /api/ops/backup -> /api/ops/restore
    {
        halo::HeliosAdminController admin;
        admin.init_auth_audit(dir);
        halo::JsonParser aj{"{\"enabled\":true,\"ntfy_url\":\"https://ntfy.example/ops\",\"gpu_temp_threshold_c\":88}", 0};
        assert(admin.obs.update_config_from_json(aj.parse()));
        halo::JsonParser cj{"{\"enabled\":true,\"ttl_seconds\":900,\"max_entries\":128}", 0};
        assert(admin.resp_cache.update_config_from_json(cj.parse()));

        halo::OpenAIServer srv;
        srv.admin_http_handler = [&](int fd, const std::string& m, const std::string& p, const std::string& q,
                                     const std::map<std::string, std::string>& hdrs, const std::string& b) {
            return admin.handle_admin_http(fd, m, p, q, hdrs, b);
        };
        srv.ui_asset_handler = [&](int fd, const std::string& m, const std::string& p,
                                    const std::map<std::string, std::string>& hdrs) {
            return admin.serve_ui(fd, m, p, hdrs);
        };

        int lfd = ::socket(AF_INET, SOCK_STREAM, 0);
        int opt = 1;
        setsockopt(lfd, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
        sockaddr_in addr{}; addr.sin_family = AF_INET; addr.sin_port = 0;
        inet_pton(AF_INET, "127.0.0.1", &addr.sin_addr);
        assert(::bind(lfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        socklen_t alen = sizeof(addr);
        assert(::getsockname(lfd, reinterpret_cast<sockaddr*>(&addr), &alen) == 0);
        int port = ntohs(addr.sin_port);
        assert(::listen(lfd, 8) == 0);

        std::thread sth([&]() {
            for (int k = 0; k < 4; ++k) {
                int cfd = ::accept(lfd, nullptr, nullptr);
                if (cfd >= 0) srv.handle_client(cfd);
            }
        });

        auto r_oas = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/openapi.json", "");
        assert(r_oas.ok && r_oas.status == 200 && r_oas.body.find("\"openapi\": \"3.1.0\"") != std::string::npos);

        auto r_docs = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/docs", "");
        assert(r_docs.ok && r_docs.status == 200 && r_docs.body.find("Helios API Docs") != std::string::npos);

        auto r_bak = halo::http_request_simple("GET", "http://127.0.0.1:" + std::to_string(port) + "/api/ops/backup", "");
        assert(r_bak.ok && r_bak.status == 200 && r_bak.body.find("https://ntfy.example/ops") != std::string::npos);

        // Mutate config, then restore from exported backup JSON!
        halo::JsonParser rst_a{"{\"enabled\":false,\"ntfy_url\":\"\"}", 0};
        assert(admin.obs.update_config_from_json(rst_a.parse()));
        assert(!admin.obs.get_config().enabled);

        auto r_res = halo::http_request_simple("POST", "http://127.0.0.1:" + std::to_string(port) + "/api/ops/restore", r_bak.body);
        assert(r_res.ok && r_res.status == 200 && r_res.body.find("\"alerts\":true") != std::string::npos);
        assert(admin.obs.get_config().enabled && admin.obs.get_config().ntfy_url == "https://ntfy.example/ops");

        sth.join();
        ::close(lfd);
    }

    fs::remove_all(dir);
    fprintf(stderr, "[PASS] test_ops_persistence_backup_restore_and_openapi_docs (batch reload + backup/restore + /openapi.json + /docs)\n");
}

static void test_muse_glimmer_and_mistral5_nano_scanner_and_puller() {
    std::string dir = "/tmp/helios_test_glimmer_m5_" + std::to_string(::getpid());
    fs::remove_all(dir);

    // 1. Muse Glimmer 1.5 bundle: main GGUF + mmproj + dflash drafter GGUF
    std::string gdir = dir + "/unsloth/Muse-Glimmer-1.5-30B-GGUF";
    write_text(gdir + "/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf", "main-glimmer");
    write_text(gdir + "/mmproj-Muse-Glimmer-1.5-30B-BF16.gguf", "mmproj-glimmer");
    write_text(gdir + "/dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf", "dflash-glimmer");

    // 2. Mistral 5 Nano (NemoChonk) bundle: 2-part split GGUF under UD-Q4_K_XL/ + mmproj + mtp drafter
    std::string ndir = dir + "/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF";
    write_text(ndir + "/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf", "nemo-1");
    write_text(ndir + "/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf", "nemo-2");
    write_text(ndir + "/mmproj-BF16.gguf", "mmproj-nemo");
    write_text(ndir + "/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf", "mtp-nemo");

    auto found = halo::scan_models_directory(dir);
    assert(found.size() == 2); // sidecars & shard-00002 must NOT appear as standalone models!
    bool saw_glimmer = false, saw_nemo = false;
    for (const auto& b : found) {
        if (b.arch_hint == "muse-glimmer") {
            saw_glimmer = true;
            assert(!b.mmproj_path.empty() && !b.dflash_gguf_path.empty());
            std::string cmd = halo::build_llama_server_command(b.model_path, b.arch_hint, b.mmproj_path, b.dflash_gguf_path, b.mtp_path, 131072);
            assert(cmd.find("--mmproj") != std::string::npos);
            assert(cmd.find("--spec-draft-model") != std::string::npos);
            assert(cmd.find("--spec-draft-n-max 8") != std::string::npos);
            assert(cmd.find("-fa on") != std::string::npos);
        } else if (b.arch_hint == "nemochonk") {
            saw_nemo = true;
            assert(!b.mmproj_path.empty() && !b.mtp_path.empty());
            std::string cmd = halo::build_llama_server_command(b.model_path, b.arch_hint, b.mmproj_path, b.dflash_gguf_path, b.mtp_path, 131072);
            assert(cmd.find("--mmproj") != std::string::npos);
            assert(cmd.find("--spec-type draft-mtp") != std::string::npos);
            assert(cmd.find("--spec-draft-model") != std::string::npos);
        }
    }
    assert(saw_glimmer && saw_nemo);

    // 3. ModelPullManager sidecar filter + auto-profile generation
    assert(halo::ModelPullManager::is_sidecar_gguf("mmproj-Muse-Glimmer-1.5-30B-BF16.gguf"));
    assert(halo::ModelPullManager::is_sidecar_gguf("dflash-Muse-Glimmer-1.5-30B-Q4_K_M.gguf"));
    assert(halo::ModelPullManager::is_sidecar_gguf("mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf"));
    assert(halo::ModelPullManager::is_sidecar_gguf("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00002-of-00002.gguf"));
    assert(!halo::ModelPullManager::is_sidecar_gguf("NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf"));

    halo::PullJob gj;
    gj.repo_id = "unsloth/Muse-Glimmer-1.5-30B-GGUF";
    gj.filename = "Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    gj.dest_path = gdir + "/Muse-Glimmer-1.5-30B-UD-Q4_K_XL.gguf";
    gj.total_bytes = 16ULL * 1024ULL * 1024ULL * 1024ULL;
    auto gp = halo::ModelPullManager::build_profile_for_pull(gj);
    assert(gp.runner == "helios" && gp.cap_vision && gp.context_length == 131072);
    assert(!gp.dflash_dir.empty() && !gp.mmproj_path.empty());

    halo::PullJob nj;
    nj.repo_id = "unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF";
    nj.filename = "UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf";
    nj.dest_path = ndir + "/UD-Q4_K_XL/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf";
    nj.total_bytes = 53ULL * 1024ULL * 1024ULL * 1024ULL;
    auto np = halo::ModelPullManager::build_profile_for_pull(nj);
    assert(np.runner == "helios" && np.cap_vision && np.compact_before_load && np.tier == "heavy");
    assert(!np.mtp_path.empty() && !np.mmproj_path.empty());
    assert(np.aliases.size() == 2 && np.aliases[0] == "mistral-5-nano" && np.aliases[1] == "nemochonk-nano");

    // 4. Mistral 5 Nano Uncensored (abliterated NemoChonk variant): distinct aliases, native helios runner
    assert(halo::detect_gguf_arch_hint("AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF") == "nemochonk");
    assert(halo::ModelPullManager::is_sidecar_gguf("NemoChonk-Nano-95B-A7B-Uncensored-MXFP4_MOE-00002-of-00002.gguf"));
    assert(!halo::ModelPullManager::is_sidecar_gguf("NemoChonk-Nano-95B-A7B-Uncensored-MXFP4_MOE-00001-of-00002.gguf"));
    std::string nudir = dir + "/AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF";
    write_text(nudir + "/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf", "nu-1");
    write_text(nudir + "/mmproj-NemoChonk-Nano-95B-A7B-Preview-BF16.gguf", "mmproj-nu");
    halo::PullJob nuj;
    nuj.repo_id = "AtomicChat/NemoChonk-Nano-95B-A7B-Uncensored-GGUF";
    nuj.filename = "NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf";
    nuj.dest_path = nudir + "/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE/NemoChonk-Nano-95B-A7B-Preview-Uncensored-MXFP4_MOE-00001-of-00002.gguf";
    nuj.total_bytes = 53ULL * 1024ULL * 1024ULL * 1024ULL;
    auto nup = halo::ModelPullManager::build_profile_for_pull(nuj);
    assert(nup.runner == "helios" && nup.compact_before_load && nup.tier == "heavy" && nup.context_length == 131072);
    assert(nup.quant_profile == "q4" && nup.cap_vision && !nup.mmproj_path.empty());
    assert(nup.aliases.size() == 2 && nup.aliases[0] == "mistral-5-nano-uncensored" && nup.aliases[1] == "nemochonk-nano-uncensored");

    fs::remove_all(dir);
    fprintf(stderr, "[PASS] test_muse_glimmer_and_mistral5_nano_scanner_and_puller (Muse Glimmer 1.5 + Mistral 5 Nano/NemoChonk native helios auto-pairing)\n");
}

static void test_mxfp4_and_muse_nemochonk_templates_and_parsers() {
    // 1. MXFP4 dequantization exact check
    assert(halo::ggml_block_elems(halo::GGML_MXFP4) == 32);
    assert(halo::ggml_block_bytes(halo::GGML_MXFP4) == 17);
    assert(std::fabs(halo::e8m0_to_fp32_half_host(127) - 0.5f) < 1e-7f);
    assert(std::fabs(halo::e8m0_to_fp32_half_host(128) - 1.0f) < 1e-7f);
    halo::block_mxfp4 blk{};
    blk.e = 128; // scale = 1.0 (since kvalues are 2x E2M1)
    for (int j = 0; j < 16; ++j) blk.qs[j] = uint8_t((j & 0xF) | (((15 - j) & 0xF) << 4));
    float out32[32] = {};
    halo::dequant_row_mxfp4_host(&blk, out32, 32);
    assert(out32[0] == 0.0f && out32[7] == 12.0f && out32[15] == -12.0f);
    assert(out32[16] == -12.0f && out32[23] == 0.0f && out32[31] == 0.0f);

    // 2. Dynamic special-token tokenizer matching ([INST], [TOOL_CALLS], <|start|>)
    {
        halo::Qwen4Tokenizer tok;
        std::vector<std::string> vocab = {"<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[THINK]", "[/THINK]", "[TOOL_CALLS]", "[ARGS]", "Hi"};
        std::vector<int32_t> tt = {3, 3, 3, 3, 3, 3, 3, 3, 3, 1};
        tok.init(vocab, {}, tt);
        auto ids = tok.encode("<s>[INST]Hi[/INST]", true);
        assert(ids.size() == 4 && ids[0] == 1 && ids[1] == 3 && ids[2] == 9 && ids[3] == 4);
        assert(tok.is_stop(2) && !tok.is_stop(9));
        assert(tok.id_think_s == 5 && tok.id_think_e == 6);
    }

    // 3. Muse Glimmer chat template + ATEM tool call parser (batch + streaming)
    {
        halo::ChatMessage um; um.role = "user"; um.content = "Call get_weather for Seattle.";
        std::vector<halo::ChatMessage> msgs = {um};
        halo::JsonParser tp{"{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}},\"required\":[\"city\"]}}}", 0};
        std::vector<halo::JsonVal> tools = {tp.parse()};
        std::string mp = halo::format_muse_glimmer_prompt(msgs, true, tools, "auto", "", "low", "");
        assert(mp.find("<|begin_of_text|>") == 0);
        assert(mp.find("Reasoning strength: 8.") != std::string::npos);
        assert(mp.find("<atem:function_calls>") != std::string::npos);
        assert(mp.find("<|start|>assistant") != std::string::npos);

        std::string raw_atem = "Checking now.\n<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n<atem:parameter name=\"city\">Seattle</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
        std::string cleaned;
        auto calls = halo::parse_qwen_tool_calls(raw_atem, tools, cleaned);
        assert(calls.size() == 1 && calls[0].name == "get_weather");
        assert(calls[0].arguments.find("\"Seattle\"") != std::string::npos);
        assert(cleaned == "Checking now.");

        halo::StreamingToolCallParser sp(tools, "call_");
        for (size_t i = 0; i < raw_atem.size(); i += 7) sp.feed(raw_atem.substr(i, 7));
        sp.finish();
        assert(sp.completed_calls.size() == 1 && sp.completed_calls[0].name == "get_weather");
        assert(sp.completed_calls[0].arguments.find("\"Seattle\"") != std::string::npos);
    }

    // 4. NemoChonk chat template + Mistral [TOOL_CALLS]...[ARGS]... parser (batch + streaming)
    {
        halo::ChatMessage um; um.role = "user"; um.content = "Call get_weather for Seattle.";
        std::vector<halo::ChatMessage> msgs = {um};
        halo::JsonParser tp{"{\"type\":\"function\",\"function\":{\"name\":\"get_weather\",\"description\":\"Get weather\",\"parameters\":{\"type\":\"object\",\"properties\":{\"city\":{\"type\":\"string\"}}}}}", 0};
        std::vector<halo::JsonVal> tools = {tp.parse()};
        std::string np = halo::format_nemochonk_prompt(msgs, true, tools, "auto", "", "low", "");
        assert(np.find("<s>") == 0);
        assert(np.find("[AVAILABLE_TOOLS]") != std::string::npos);
        assert(np.find("[MODEL_SETTINGS]{\"reasoning_effort\":\"low\"}[/MODEL_SETTINGS]") != std::string::npos);
        assert(np.find("[INST]Call get_weather for Seattle.[/INST]") != std::string::npos);
        std::string np_off = halo::format_nemochonk_prompt(msgs, false, {}, "auto", "", "off", "");
        assert(np_off.find("[MODEL_SETTINGS]{\"reasoning_effort\":\"none\"}[/MODEL_SETTINGS]") != std::string::npos);

        std::string raw_m = "[TOOL_CALLS]get_weather[ARGS]{\"city\":\"Seattle\"}";
        std::string cleaned;
        auto calls = halo::parse_qwen_tool_calls(raw_m, tools, cleaned);
        assert(calls.size() == 1 && calls[0].name == "get_weather" && calls[0].arguments == "{\"city\":\"Seattle\"}");

        halo::StreamingToolCallParser sp(tools, "call_");
        for (size_t i = 0; i < raw_m.size(); i += 5) sp.feed(raw_m.substr(i, 5));
        sp.finish();
        assert(sp.completed_calls.size() == 1 && sp.completed_calls[0].name == "get_weather" && sp.completed_calls[0].arguments == "{\"city\":\"Seattle\"}");
    }

    fprintf(stderr, "[PASS] test_mxfp4_and_muse_nemochonk_templates_and_parsers (MXFP4 + dynamic tokenizer + Muse ATEM + Mistral TOOL_CALLS)\n");
}

static void test_dory2_template_tokenizer_and_hub_integration() {
    // 1. Scanner arch detection & Hub puller auto-profile
    assert(halo::detect_gguf_arch_hint("NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-Q8_0.gguf") == "dory2");
    assert(halo::detect_gguf_arch_hint("/models/nvidia/dory-2.0-4b-Q4_K_M.gguf") == "dory2");

    halo::PullJob pj;
    pj.repo_id = "javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-GGUF";
    pj.filename = "NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-Q8_0.gguf";
    pj.dest_path = "/models/javiermtinez/NVIDIA-Nemotron-Labs-Dory2.0-4B-abliterated-GGUF/" + pj.filename;
    pj.total_bytes = 4390000000ULL;
    auto prof = halo::ModelPullManager::build_profile_for_pull(pj);
    assert(prof.runner == "helios");
    assert(prof.tier == "light");
    assert(prof.context_length == 131072);
    assert(prof.cap_tools && prof.cap_reasoning);
    assert(!prof.aliases.empty() && prof.aliases[0] == "dory2-4b");

    // 2. Tokenizer special-token precedence (Dory2 vocab contains BOTH Mistral [TOOL_CALLS] and ChatML <tool_call>!)
    halo::Qwen4Tokenizer tok;
    std::vector<std::string> vocab = {
        "<unk>", "<s>", "</s>", "[INST]", "[/INST]", "[AVAILABLE_TOOLS]", "[/AVAILABLE_TOOLS]",
        "[TOOL_RESULTS]", "[/TOOL_RESULTS]", "[TOOL_CALLS]",
        "<|im_start|>", "<|im_end|>", "<think>", "</think>", "<tool_call>", "</tool_call>",
        "<tool_response>", "</tool_response>", "hello"
    };
    std::vector<int32_t> ttype(vocab.size(), 3);
    ttype[12] = 4; ttype[13] = 4; ttype[14] = 4; ttype[15] = 4; ttype[16] = 4; ttype[17] = 4;
    ttype[18] = 1;
    tok.init(vocab, {}, ttype);
    std::unordered_map<std::string, uint64_t> kv_u64 = {
        {"tokenizer.ggml.bos_token_id", 1},
        {"tokenizer.ggml.eos_token_id", 11},
        {"tokenizer.ggml.add_bos_token", 0}
    };
    std::unordered_map<std::string, std::string> kv_str = {{"tokenizer.ggml.pre", "pixtral"}};
    tok.configure_from_kv(kv_u64, kv_str);
    assert(tok.id_eos == 11);
    assert(tok.id_im_start == 10 && tok.id_im_end == 11);
    assert(tok.id_think_s == 12 && tok.id_think_e == 13);
    assert(tok.id_tool_call_s == 14 && tok.id_tool_call_e == 15);
    assert(!tok.add_bos);

    // 3. Dory2 ChatML prompt formatting (thinking on/off, efficient effort, XML tools, tool_response, history truncation)
    std::vector<halo::ChatMessage> msgs;
    {
        halo::ChatMessage s; s.role = "system"; s.content = "Be concise."; msgs.push_back(s);
        halo::ChatMessage u0; u0.role = "user"; u0.content = "Hi"; msgs.push_back(u0);
        halo::ChatMessage a0; a0.role = "assistant"; a0.reasoning = "Old thought"; a0.content = "Hello!"; msgs.push_back(a0);
        halo::ChatMessage u1; u1.role = "user"; u1.content = "Weather in Tokyo?"; msgs.push_back(u1);
    }
    halo::JsonParser tjp{R"({"type":"function","function":{"name":"get_weather","description":"Get weather","parameters":{"type":"object","properties":{"city":{"type":"string","description":"City"}},"required":["city"]}}})", 0};
    std::vector<halo::JsonVal> tools = {tjp.parse()};

    std::string p_think = halo::format_chat_prompt(halo::ChatFormat::DORY2, msgs, true, tools, "auto", "", "medium");
    assert(p_think.find("<|im_start|>system\nBe concise.\n\n# Tools\n\nYou have access to the following functions:\n\n<tools>") != std::string::npos);
    assert(p_think.find("<function>\n<name>get_weather</name>") != std::string::npos);
    assert(p_think.find("<required>[\"city\"]</required>") != std::string::npos);
    assert(p_think.find("Old thought") == std::string::npos); // history thinking truncated before last user msg
    assert(p_think.find("<|im_start|>assistant\n<think></think>Hello!<|im_end|>\n") != std::string::npos);
    assert(p_think.find("Weather in Tokyo?\n\n{reasoning effort: efficient}<|im_end|>\n") != std::string::npos);
    assert(p_think.ends_with("<|im_start|>assistant\n<think>\n"));

    std::string p_nothink = halo::format_chat_prompt(halo::ChatFormat::DORY2, msgs, false, {}, "none");
    assert(p_nothink.ends_with("<|im_start|>assistant\n<think></think>"));
    assert(p_nothink.find("{reasoning effort: efficient}") == std::string::npos);

    // 4. StreamingToolCallParser roundtrip on Dory2 XML tool call output
    std::string emitted_text, parsed_name, parsed_args;
    halo::StreamingToolCallParser parser(tools);
    parser.on_text = [&](const std::string& s) { emitted_text += s; };
    parser.on_tool_start = [&](size_t, const std::string&, const std::string& name) { parsed_name = name; };
    parser.on_tool_args_delta = [&](size_t, const std::string& d) { parsed_args += d; };
    std::string dory_out = "<tool_call>\n<function=get_weather>\n<parameter=city>\nTokyo\n</parameter>\n<parameter=unit>\ncelsius\n</parameter>\n</function>\n</tool_call>\n";
    parser.feed(dory_out);
    parser.finish();
    assert(parsed_name == "get_weather");
    assert(parsed_args.find("\"city\"") != std::string::npos && parsed_args.find("Tokyo") != std::string::npos);
    assert(parsed_args.find("\"unit\"") != std::string::npos && parsed_args.find("celsius") != std::string::npos);
    assert(emitted_text.find("get_weather") == std::string::npos);

    fprintf(stderr, "[PASS] test_dory2_template_tokenizer_and_hub_integration (arch hint + puller + XML/Mistral special tok precedence + Dory2 prompt + tool parser)\n");
}

int main(int argc, char** argv) {
    if (argc == 3 && std::string(argv[1]) == "--mock-http-worker") {
        return run_mock_http_worker(std::atoi(argv[2]));
    }
    if (argc == 3 && std::string(argv[1]) == "--child-worker") {
        halo::npu::NpuManager mgr;
        halo::npu::NpuConfig cfg;
        cfg.requested_models = {"qwen3-embedding-0.6b"};
        cfg.allow_without_hw = true;
        cfg.require_fclk_lock = false;
        assert(mgr.init(cfg, {}, {}));
        mgr.embed_model = make_tiny_qwen3(false);

        static halo::npu::NpuWorkerServer* g_w = nullptr;
        halo::npu::NpuWorkerServer w;
        g_w = &w;
        std::signal(SIGTERM, [](int) { if (g_w) g_w->stop_flag.store(true); });
        int rc = w.serve(argv[2], [&](const std::string& m, const std::string& p, const std::string& b) {
            return halo::OpenAIServer::handle_npu_request(mgr, m, p, b);
        });
        mgr.shutdown();
        return rc;
    }

    test_fabric_guard();
    test_model_config_parser();
    test_priority_preemption_scheduler();
    test_http_routing();
    test_qwen3_embed_and_rerank();
    test_isolated_supervisor_recovery(argv[0]);
    test_per_model_ttl_and_lazy_unload();
    test_safetensors_roundtrip();
    test_asr_wav_and_mel();
    test_flux2_png_and_schedule();
    test_atb_bfp16ebs8_pack_and_gemm();
    test_attn_head_bf16_128();
    test_openai_tool_calling_format_and_parse();
    test_ttl_presets_and_memory_json();
    test_ple_nvme_row_cache_parity();
    test_moe_nvme_lru_slab_cache();
    test_npu_pool_generation_barrier_stress();
    test_utf8_stream_buffering_and_json_escape();
    test_prefix_slot_routing_and_reasoning_effort();
    test_prefix_disk_cache_store();
    test_socket_disconnect_and_cancellation();
    test_resume_prompt_lookup_and_adaptive_draft();
    test_sys_boundary_prompt_split();
    test_json_schema_constraint_and_masking();
    test_sampling_min_p_penalties_and_logprobs();
    test_prometheus_metrics_and_new_endpoints();
    test_lora_safetensors_and_gguf_loader();
    test_qwen3_tts_pipeline_and_speech_api();
    test_dflash_config_conv_and_candidate_selector();
    test_q5_1_q8_0_and_multipart_gguf();
    test_log_ring_and_progress_parser();
    test_hub_config_roundtrip_scan_and_llama_swap_import();
    test_orchestrator_eviction_planner_and_command_proxy(argv[0]);
    test_admin_api_telemetry_sse_and_hub_routing(argv[0]);
    test_auth_users_tokens_and_audit_review();
    test_streaming_tool_call_deltas();
    test_anthropic_messages_api_and_sse();
    test_http_hardening_and_keep_alive();
    test_rate_limits_model_allowlists_and_audit_rotation();
    test_virtual_routes_fallbacks_and_multinode_proxy();
    test_latency_histograms_and_metrics_summary();
    test_ollama_compat_tokenize_and_model_lookup();
    test_stateful_responses_background_and_cancel();
    test_regex_nfa_and_tool_choice_grammar_constraints();
    test_priority_queue_backpressure_and_realtime_ws();
    test_routes_api_and_remote_node_probe();
    test_realtime_server_vad_and_barge_in();
    test_compiled_grammar_mask_cache_and_paged_kv();
    test_hf_model_puller_and_disk_space();
    test_observability_alerts_and_w3c_otlp_traces();
    test_openai_files_and_batches_api();
    test_paged_kv_peer_slot_and_prometheus();
    test_benchmark_suite_and_persistence();
    test_response_cache_and_pin_eviction();
    test_ops_persistence_backup_restore_and_openapi_docs();
    test_muse_glimmer_and_mistral5_nano_scanner_and_puller();
    test_mxfp4_and_muse_nemochonk_templates_and_parsers();
    test_orchestrator_concurrent_load_unload_no_deadlock(argv[0]);
    test_qwen3_asr_17b_and_ecapa_diarization();
    test_cohere_transcribe_2_nano();
    test_dory2_template_tokenizer_and_hub_integration();
    fprintf(stderr, "ALL 61 NPU + SERVER + OFFLOAD + DFLASH2 + GGUF + HUB + ADMIN + AUTH/AUDIT + ANTHROPIC + OLLAMA + REALTIME + PULLER + ALERTS + BATCHES + BENCH + CACHE + OPS + GLIMMER/M5 + DIARIZE/ASR1.7B/COHERE-ASR2 + DORY2 UNIT TESTS PASSED!\n");
    return 0;
}
