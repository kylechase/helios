#pragma once
#include <arpa/inet.h>
#include <fcntl.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <unistd.h>

#include <algorithm>
#include <cctype>
#include <cerrno>
#include <cstring>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <vector>

namespace halo {

struct ParsedUrl {
    bool        valid = false;
    std::string host;
    int         port = 80;
    std::string path = "/";
};

inline ParsedUrl parse_http_url(const std::string& url) {
    ParsedUrl u;
    std::string s = url;
    if (s.rfind("http://", 0) == 0) {
        s = s.substr(7);
    } else if (s.rfind("https://", 0) == 0) {
        // Plain HTTP only for local/LAN upstreams
        return u;
    }
    size_t slash = s.find('/');
    std::string hostport = (slash == std::string::npos) ? s : s.substr(0, slash);
    u.path = (slash == std::string::npos) ? "/" : s.substr(slash);
    if (hostport.empty()) return u;

    size_t colon = hostport.rfind(':');
    if (colon != std::string::npos && hostport.find(']') == std::string::npos) {
        u.host = hostport.substr(0, colon);
        try { u.port = std::stoi(hostport.substr(colon + 1)); } catch (...) { return u; }
    } else {
        u.host = hostport;
        u.port = 80;
    }
    if (u.host.empty() || u.port <= 0 || u.port > 65535) return u;
    u.valid = true;
    return u;
}

inline int tcp_connect_timeout(const std::string& host, int port, int timeout_ms) {
    struct addrinfo hints{};
    hints.ai_family = AF_UNSPEC;
    hints.ai_socktype = SOCK_STREAM;
    struct addrinfo* res = nullptr;
    std::string port_str = std::to_string(port);
    if (::getaddrinfo(host.c_str(), port_str.c_str(), &hints, &res) != 0 || !res) {
        return -1;
    }

    int fd = -1;
    for (struct addrinfo* p = res; p != nullptr; p = p->ai_next) {
        int s = ::socket(p->ai_family, p->ai_socktype | SOCK_NONBLOCK, p->ai_protocol);
        if (s < 0) continue;
        int rc = ::connect(s, p->ai_addr, p->ai_addrlen);
        if (rc == 0) {
            fd = s;
            break;
        }
        if (errno == EINPROGRESS) {
            pollfd pfd{};
            pfd.fd = s;
            pfd.events = POLLOUT;
            int pr = ::poll(&pfd, 1, timeout_ms);
            if (pr > 0) {
                int so_err = 0;
                socklen_t len = sizeof(so_err);
                if (::getsockopt(s, SOL_SOCKET, SO_ERROR, &so_err, &len) == 0 && so_err == 0) {
                    fd = s;
                    break;
                }
            }
        }
        ::close(s);
    }
    ::freeaddrinfo(res);
    if (fd >= 0) {
        // Restore blocking mode and enable TCP_NODELAY for minimal SSE latency
        int flags = ::fcntl(fd, F_GETFL, 0);
        if (flags >= 0) ::fcntl(fd, F_SETFL, flags & ~O_NONBLOCK);
        int one = 1;
        ::setsockopt(fd, IPPROTO_TCP, TCP_NODELAY, &one, sizeof(one));
    }
    return fd;
}

inline bool tcp_send_all(int fd, const void* buf, size_t len) {
    const uint8_t* p = static_cast<const uint8_t*>(buf);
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

struct SimpleHttpResp {
    bool        ok = false;
    int         status = 0;
    std::string body;
    std::string error;
};

// Lightweight blocking HTTP/1.1 client for health probes, /v1/memory polling, and evict hooks.
inline SimpleHttpResp http_request_simple(const std::string& method,
                                          const std::string& url,
                                          const std::string& body = "",
                                          int timeout_ms = 5000,
                                          const std::string& content_type = "application/json") {
    SimpleHttpResp out;
    ParsedUrl u = parse_http_url(url);
    if (!u.valid) {
        out.error = "Invalid URL: " + url;
        return out;
    }
    int fd = tcp_connect_timeout(u.host, u.port, std::min(timeout_ms, 5000));
    if (fd < 0) {
        out.error = "Connection refused/timeout: " + u.host + ":" + std::to_string(u.port);
        return out;
    }
    timeval tv{timeout_ms / 1000, (timeout_ms % 1000) * 1000};
    ::setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &tv, sizeof(tv));
    ::setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &tv, sizeof(tv));

    std::ostringstream req;
    req << method << " " << u.path << " HTTP/1.1\r\n"
        << "Host: " << u.host << ":" << u.port << "\r\n"
        << "Connection: close\r\n";
    if (!body.empty()) {
        req << "Content-Type: " << content_type << "\r\n"
            << "Content-Length: " << body.size() << "\r\n";
    }
    req << "\r\n";
    std::string hdr = req.str();
    if (!tcp_send_all(fd, hdr.data(), hdr.size()) || (!body.empty() && !tcp_send_all(fd, body.data(), body.size()))) {
        ::close(fd);
        out.error = "Failed to send HTTP request";
        return out;
    }

    std::string raw;
    char buf[8192];
    while (raw.size() < (8ULL << 20)) {
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n < 0) {
            if (errno == EINTR) continue;
            break;
        }
        if (n == 0) break;
        raw.append(buf, size_t(n));
    }
    ::close(fd);

    size_t sep = raw.find("\r\n\r\n");
    if (sep == std::string::npos) {
        out.error = "Malformed HTTP response";
        return out;
    }
    std::string status_line = raw.substr(0, raw.find("\r\n"));
    size_t sp1 = status_line.find(' ');
    if (sp1 != std::string::npos) {
        try { out.status = std::stoi(status_line.substr(sp1 + 1)); } catch (...) { out.status = 0; }
    }
    out.body = raw.substr(sep + 4);
    out.ok = (out.status >= 200 && out.status < 300);
    return out;
}

// Zero-buffering HTTP/1.1 streaming reverse proxy (supports SSE, chunked transfer, and instant client disconnect abort).
// Optional `on_upstream_chunk` taps raw upstream response bytes without adding buffering latency.
inline bool http_proxy_stream(int client_fd,
                              const std::string& upstream_host,
                              int upstream_port,
                              const std::string& method,
                              const std::string& target_path,
                              const std::map<std::string, std::string>& req_headers,
                              const std::string& req_body,
                              int connect_timeout_ms = 5000,
                              int idle_timeout_ms = 600000,
                              std::function<void(const char*, size_t)> on_upstream_chunk = nullptr) {
    int ufd = tcp_connect_timeout(upstream_host, upstream_port, connect_timeout_ms);
    if (ufd < 0) return false;

    std::ostringstream req;
    req << method << " " << target_path << " HTTP/1.1\r\n"
        << "Host: " << upstream_host << ":" << upstream_port << "\r\n"
        << "Connection: close\r\n";
    for (const auto& kv : req_headers) {
        std::string lk = kv.first;
        for (char& c : lk) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (lk == "host" || lk == "connection" || lk == "content-length" || lk == "transfer-encoding" ||
            lk == "cookie" || lk == "x-helios-client-ip") continue;
        if (lk == "authorization") {
            // Never forward Helios-issued user API tokens or UI session tokens to upstream workers
            if (kv.second.find("hls_") != std::string::npos || kv.second.find("hlss_") != std::string::npos) continue;
        }
        if (lk == "x-api-key" && (kv.second.rfind("hls_", 0) == 0 || kv.second.rfind("hlss_", 0) == 0)) continue;
        req << kv.first << ": " << kv.second << "\r\n";
    }
    if (!req_body.empty() || method == "POST" || method == "PUT" || method == "PATCH") {
        req << "Content-Length: " << req_body.size() << "\r\n";
    }
    req << "\r\n";
    std::string hdr = req.str();
    if (!tcp_send_all(ufd, hdr.data(), hdr.size()) ||
        (!req_body.empty() && !tcp_send_all(ufd, req_body.data(), req_body.size()))) {
        ::close(ufd);
        return false;
    }

    // Stream upstream bytes straight to client_fd while watching client_fd for premature disconnect.
    char buf[16384];
    bool any_sent = false;
    while (true) {
        pollfd pfds[2];
        pfds[0].fd = ufd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = client_fd;
        pfds[1].events = POLLRDHUP | POLLERR | POLLHUP;
        pfds[1].revents = 0;

        int pr = ::poll(pfds, 2, idle_timeout_ms);
        if (pr <= 0) {
            if (pr < 0 && errno == EINTR) continue;
            break;
        }
        if (pfds[1].revents & (POLLERR | POLLHUP | POLLRDHUP)) {
            // Client disconnected -> immediately abort upstream generation!
            break;
        }
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            ssize_t n = ::recv(ufd, buf, sizeof(buf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            if (!tcp_send_all(client_fd, buf, size_t(n))) break;
            if (on_upstream_chunk) on_upstream_chunk(buf, size_t(n));
            any_sent = true;
        }
    }
    ::close(ufd);
    return any_sent;
}

// Streaming upstream consumer for protocol translation (e.g., Anthropic /v1/messages <-> OpenAI /v1/chat/completions).
// Monitors client_fd for disconnect while feeding raw upstream HTTP/1.1 bytes to `on_chunk`.
inline bool http_proxy_consume(int client_fd,
                               const std::string& upstream_host,
                               int upstream_port,
                               const std::string& method,
                               const std::string& target_path,
                               const std::map<std::string, std::string>& req_headers,
                               const std::string& req_body,
                               std::function<bool(const char*, size_t)> on_chunk,
                               int connect_timeout_ms = 5000,
                               int idle_timeout_ms = 600000,
                               std::function<bool()> cancel_fn = nullptr) {
    int ufd = tcp_connect_timeout(upstream_host, upstream_port, connect_timeout_ms);
    if (ufd < 0) return false;

    std::ostringstream req;
    req << method << " " << target_path << " HTTP/1.1\r\n"
        << "Host: " << upstream_host << ":" << upstream_port << "\r\n"
        << "Connection: close\r\n"
        << "Content-Type: application/json\r\n";
    for (const auto& kv : req_headers) {
        std::string lk = kv.first;
        for (char& c : lk) c = char(std::tolower(static_cast<unsigned char>(c)));
        if (lk == "host" || lk == "connection" || lk == "content-length" || lk == "transfer-encoding" ||
            lk == "content-type" || lk == "cookie" || lk == "x-helios-client-ip" ||
            lk == "anthropic-version" || lk == "anthropic-beta") continue;
        if (lk == "authorization" &&
            (kv.second.find("hls_") != std::string::npos || kv.second.find("hlss_") != std::string::npos)) continue;
        if (lk == "x-api-key") continue;
        req << kv.first << ": " << kv.second << "\r\n";
    }
    req << "Content-Length: " << req_body.size() << "\r\n\r\n";
    std::string hdr = req.str();
    if (!tcp_send_all(ufd, hdr.data(), hdr.size()) ||
        (!req_body.empty() && !tcp_send_all(ufd, req_body.data(), req_body.size()))) {
        ::close(ufd);
        return false;
    }

    char buf[16384];
    bool any_recv = false;
    int waited_ms = 0;
    while (true) {
        if (cancel_fn && cancel_fn()) break;
        pollfd pfds[2];
        pfds[0].fd = ufd;
        pfds[0].events = POLLIN;
        pfds[0].revents = 0;
        pfds[1].fd = client_fd;
        pfds[1].events = POLLRDHUP | POLLERR | POLLHUP;
        pfds[1].revents = 0;

        int slice_ms = cancel_fn ? std::min(50, std::max(1, idle_timeout_ms - waited_ms)) : idle_timeout_ms;
        int pr = ::poll(pfds, 2, slice_ms);
        if (pr == 0) {
            if (cancel_fn) {
                waited_ms += slice_ms;
                if (waited_ms >= idle_timeout_ms) break;
                continue;
            }
            break;
        }
        if (pr < 0) {
            if (errno == EINTR) continue;
            break;
        }
        waited_ms = 0;
        if (pfds[1].revents & (POLLERR | POLLHUP | POLLRDHUP)) break;
        if (pfds[0].revents & (POLLIN | POLLHUP | POLLERR)) {
            ssize_t n = ::recv(ufd, buf, sizeof(buf), 0);
            if (n < 0) {
                if (errno == EINTR) continue;
                break;
            }
            if (n == 0) break;
            any_recv = true;
            if (on_chunk && !on_chunk(buf, size_t(n))) break;
        }
    }
    ::close(ufd);
    return any_recv;
}

} // namespace halo
