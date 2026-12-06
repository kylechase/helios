#pragma once
#include <poll.h>
#include <signal.h>
#include <sys/socket.h>
#include <sys/types.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "npu_manager.hpp"

namespace halo::npu {

// ============================================================================
// Length-Prefixed Binary Framing over AF_UNIX (zero HTTP re-parse overhead)
// ============================================================================
namespace ipc {

inline bool write_all(int fd, const void* data, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(data);
    size_t sent = 0;
    while (sent < len) {
        ssize_t n = ::send(fd, p + sent, len - sent, MSG_NOSIGNAL);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        sent += size_t(n);
    }
    return true;
}

inline bool read_all(int fd, void* data, size_t len) {
    uint8_t* p = static_cast<uint8_t*>(data);
    size_t got = 0;
    while (got < len) {
        ssize_t n = ::recv(fd, p + got, len - got, 0);
        if (n <= 0) {
            if (n < 0 && errno == EINTR) continue;
            return false;
        }
        got += size_t(n);
    }
    return true;
}

inline bool write_str(int fd, const std::string& s) {
    uint32_t n = uint32_t(s.size());
    return write_all(fd, &n, 4) && (n == 0 || write_all(fd, s.data(), n));
}

inline bool read_str(int fd, std::string& s, uint32_t max_bytes = 32u * 1024u * 1024u) {
    uint32_t n = 0;
    if (!read_all(fd, &n, 4) || n > max_bytes) return false;
    s.resize(n);
    return (n == 0 || read_all(fd, s.data(), n));
}

inline bool set_timeouts(int fd, int timeout_ms) {
    timeval tv{};
    tv.tv_sec = timeout_ms / 1000;
    tv.tv_usec = (timeout_ms % 1000) * 1000;
    return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv)) == 0 &&
           setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv)) == 0;
}

} // namespace ipc

// ============================================================================
// Child Worker Server (--npu-worker --npu-sock <path>)
// ============================================================================
struct NpuWorkerServer {
    using DispatchFn = std::function<NpuHttpResponse(const std::string& method,
                                                     const std::string& path,
                                                     const std::string& body)>;
    std::atomic<bool> stop_flag{false};

    int serve(const std::string& sock_path, DispatchFn dispatch) {
        ::unlink(sock_path.c_str());
        int sfd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (sfd < 0) {
            perror("[helios-npu-worker] socket");
            return 1;
        }
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        if (sock_path.size() >= sizeof(addr.sun_path)) {
            fprintf(stderr, "[helios-npu-worker] socket path too long: %s\n", sock_path.c_str());
            ::close(sfd);
            return 1;
        }
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::bind(sfd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            perror("[helios-npu-worker] bind");
            ::close(sfd);
            return 1;
        }
        if (::listen(sfd, 32) != 0) {
            perror("[helios-npu-worker] listen");
            ::close(sfd);
            ::unlink(sock_path.c_str());
            return 1;
        }
        fprintf(stderr, "[helios-npu-worker] pid=%d listening on unix://%s\n", int(getpid()), sock_path.c_str());

        while (!stop_flag.load()) {
            pollfd pfd{sfd, POLLIN, 0};
            int pr = ::poll(&pfd, 1, 100);
            if (pr <= 0) continue;
            int cfd = ::accept(sfd, nullptr, nullptr);
            if (cfd < 0) continue;
            std::thread([cfd, &dispatch]() {
                std::string method, path, body;
                if (ipc::read_str(cfd, method, 64) &&
                    ipc::read_str(cfd, path, 4096) &&
                    ipc::read_str(cfd, body)) {
                    NpuHttpResponse r = dispatch(method, path, body);
                    int32_t st = int32_t(r.status);
                    ipc::write_all(cfd, &st, 4);
                    ipc::write_str(cfd, r.content_type);
                    ipc::write_str(cfd, r.body);
                }
                ::close(cfd);
            }).detach();
        }
        ::close(sfd);
        ::unlink(sock_path.c_str());
        return 0;
    }
};

// ============================================================================
// Parent Process Supervisor (same container, same port, OS process isolation)
// ============================================================================
struct NpuSupervisor {
    std::string sock_path;
    std::vector<std::string> child_argv;
    std::vector<std::string> configured_models;
    int request_timeout_ms = 180000;
    int startup_timeout_ms = 60000;

    std::mutex mu;
    pid_t child_pid = -1;
    std::atomic<bool> running{false};
    std::atomic<bool> worker_ready{false};
    std::atomic<int> restart_count{0};
    std::thread watch_thr;

    NpuSupervisor() = default;
    ~NpuSupervisor() { stop(); }

    NpuSupervisor(const NpuSupervisor&) = delete;
    NpuSupervisor& operator=(const NpuSupervisor&) = delete;

    static std::string default_socket_path() {
        return "/tmp/helios-npu-" + std::to_string(int(getpid())) + ".sock";
    }

    static bool probe_socket(const std::string& path) {
        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) return false;
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, path.c_str(), sizeof(addr.sun_path) - 1);
        bool ok = (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) == 0);
        ::close(fd);
        return ok;
    }

    bool start(const std::vector<std::string>& argv,
               const std::vector<std::string>& models,
               const std::string& custom_sock = "") {
        child_argv = argv;
        configured_models = models;
        sock_path = custom_sock.empty() ? default_socket_path() : custom_sock;
        running.store(true);
        if (!spawn_and_wait()) return false;
        watch_thr = std::thread([this]() { monitor_loop(); });
        return true;
    }

    void stop() {
        bool expected = true;
        if (!running.compare_exchange_strong(expected, false)) return;
        if (watch_thr.joinable()) watch_thr.join();
        terminate_child();
        ::unlink(sock_path.c_str());
    }

    bool is_ready() const { return worker_ready.load(); }

    NpuHttpResponse forward(const std::string& method,
                            const std::string& path,
                            const std::string& body,
                            int timeout_ms = -1) {
        if (timeout_ms <= 0) timeout_ms = request_timeout_ms;
        if (!worker_ready.load()) {
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_worker_restarting\",\"message\":\"Isolated NPU worker is restarting; GPU serving unaffected.\"}}"};
        }
        int fd = ::socket(AF_UNIX, SOCK_STREAM, 0);
        if (fd < 0) {
            return {503, "application/json", "{\"error\":{\"type\":\"ipc_error\",\"message\":\"Failed to open unix socket\"}}"};
        }
        ipc::set_timeouts(fd, timeout_ms);
        sockaddr_un addr{};
        addr.sun_family = AF_UNIX;
        std::strncpy(addr.sun_path, sock_path.c_str(), sizeof(addr.sun_path) - 1);
        if (::connect(fd, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            ::close(fd);
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_worker_unavailable\",\"message\":\"Could not connect to NPU worker socket\"}}"};
        }

        bool ok = ipc::write_str(fd, method) &&
                  ipc::write_str(fd, path) &&
                  ipc::write_str(fd, body);
        int32_t st = 503;
        std::string ct, rbody;
        if (ok) {
            ok = ipc::read_all(fd, &st, 4) &&
                 ipc::read_str(fd, ct, 256) &&
                 ipc::read_str(fd, rbody);
        }
        ::close(fd);

        if (!ok) {
            // Timed out or child crashed mid-request -> force restart child cleanly
            fprintf(stderr, "[helios-npu-sup] IPC failure on %s %s — recycling NPU worker\n",
                    method.c_str(), path.c_str());
            kill_child_async();
            return {503, "application/json",
                    "{\"error\":{\"type\":\"npu_worker_fault\",\"message\":\"NPU worker faulted/timed out and is restarting; GPU serving unaffected.\"}}"};
        }
        return {int(st), ct.empty() ? "application/json" : ct, std::move(rbody)};
    }

    // Force-kill current worker (used by timeout handler or unit tests)
    void kill_child_async() {
        std::lock_guard<std::mutex> lk(mu);
        worker_ready.store(false);
        if (child_pid > 0) ::kill(child_pid, SIGTERM);
    }

    pid_t current_pid() {
        std::lock_guard<std::mutex> lk(mu);
        return child_pid;
    }

private:
    bool spawn_and_wait() {
        ::unlink(sock_path.c_str());
        std::vector<char*> cargv;
        cargv.reserve(child_argv.size() + 1);
        for (const auto& s : child_argv) cargv.push_back(const_cast<char*>(s.c_str()));
        cargv.push_back(nullptr);

        pid_t pid = ::fork();
        if (pid < 0) {
            perror("[helios-npu-sup] fork");
            return false;
        }
        if (pid == 0) {
            ::execv(cargv[0], cargv.data());
            perror("[helios-npu-sup] execv");
            ::_exit(127);
        }

        {
            std::lock_guard<std::mutex> lk(mu);
            child_pid = pid;
        }

        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(startup_timeout_ms);
        while (std::chrono::steady_clock::now() < deadline && running.load()) {
            int status = 0;
            pid_t w = ::waitpid(pid, &status, WNOHANG);
            if (w == pid) {
                std::lock_guard<std::mutex> lk(mu);
                child_pid = -1;
                worker_ready.store(false);
                return false;
            }
            if (probe_socket(sock_path)) {
                worker_ready.store(true);
                return true;
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        terminate_child();
        return false;
    }

    void terminate_child() {
        pid_t pid = -1;
        {
            std::lock_guard<std::mutex> lk(mu);
            pid = child_pid;
            child_pid = -1;
            worker_ready.store(false);
        }
        if (pid <= 0) return;
        ::kill(pid, SIGTERM);
        for (int i = 0; i < 50; ++i) {
            int st = 0;
            if (::waitpid(pid, &st, WNOHANG) == pid) return;
            std::this_thread::sleep_for(std::chrono::milliseconds(20));
        }
        ::kill(pid, SIGKILL);
        int st = 0;
        ::waitpid(pid, &st, 0);
    }

    void monitor_loop() {
        int backoff_ms = 100;
        while (running.load()) {
            pid_t pid = -1;
            {
                std::lock_guard<std::mutex> lk(mu);
                pid = child_pid;
            }
            if (pid > 0) {
                int st = 0;
                pid_t w = ::waitpid(pid, &st, WNOHANG);
                if (w == pid) {
                    {
                        std::lock_guard<std::mutex> lk(mu);
                        if (child_pid == pid) child_pid = -1;
                        worker_ready.store(false);
                    }
                    if (!running.load()) break;
                    fprintf(stderr, "[helios-npu-sup] NPU worker pid=%d exited (status=%d, sig=%d) — restarting in %d ms\n",
                            int(pid), WIFEXITED(st) ? WEXITSTATUS(st) : -1,
                            WIFSIGNALED(st) ? WTERMSIG(st) : 0, backoff_ms);
                    std::this_thread::sleep_for(std::chrono::milliseconds(backoff_ms));
                    if (!running.load()) break;
                    if (spawn_and_wait()) {
                        restart_count.fetch_add(1);
                        backoff_ms = 100;
                        fprintf(stderr, "[helios-npu-sup] NPU worker restarted cleanly (restarts=%d)\n",
                                restart_count.load());
                    } else {
                        backoff_ms = std::min(backoff_ms * 2, 5000);
                    }
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
    }
};

} // namespace halo::npu
