// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "server_internal.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <ctime>
#include <iostream>
#include <limits>
#include <sstream>

#ifdef _WIN32
#include <windows.h>
#endif

namespace say_a::fitq2::server_internal {

bool set_socket_timeouts(SockFd fd, int recv_sec, int send_sec) noexcept {
#ifdef _WIN32
    DWORD r_ms = static_cast<DWORD>(recv_sec * 1000);
    DWORD s_ms = static_cast<DWORD>(send_sec * 1000);
    return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&r_ms), sizeof(r_ms)) == 0 &&
           setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&s_ms), sizeof(s_ms)) == 0;
#else
    timeval rtv{recv_sec, 0};
    timeval stv{send_sec, 0};
    return setsockopt(fd, SOL_SOCKET, SO_RCVTIMEO, &rtv, sizeof(rtv)) == 0 &&
           setsockopt(fd, SOL_SOCKET, SO_SNDTIMEO, &stv, sizeof(stv)) == 0;
#endif
}

bool is_socket_disconnected(SockFd fd) noexcept {
    if (fd == kInvalidSock) return false;
#ifdef _WIN32
    WSAPOLLFD pfd{};
    pfd.fd = fd;
    pfd.events = POLLRDNORM;
    int rc = WSAPoll(&pfd, 1, 0);
    if (rc < 0) return true;
    if (rc == 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL)) return true;
    if (pfd.revents & POLLRDNORM) {
        char ch = 0;
        int n = ::recv(fd, &ch, 1, MSG_PEEK);
        if (n == 0) return true;
    }
    return false;
#else
    pollfd pfd{};
    pfd.fd = fd;
    pfd.events = POLLIN
#ifdef POLLRDHUP
                 | POLLRDHUP
#endif
        ;
    int rc = ::poll(&pfd, 1, 0);
    if (rc < 0) return true;
    if (rc == 0) return false;
    if (pfd.revents & (POLLHUP | POLLERR | POLLNVAL
#ifdef POLLRDHUP
                       | POLLRDHUP
#endif
                       )) {
        return true;
    }
    if (pfd.revents & POLLIN) {
        char ch = 0;
        ssize_t n = ::recv(fd, &ch, 1, MSG_PEEK | MSG_DONTWAIT);
        if (n == 0) return true;
    }
    return false;
#endif
}

bool is_ipv4_loopback(const std::string& host) noexcept {
    in_addr addr{};
    if (inet_pton(AF_INET, host.c_str(), &addr) != 1) return false;
    const uint32_t ip = ntohl(addr.s_addr);
    return ((ip >> 24) & 0xFFu) == 127u;
}

bool parse_strict_u64_dec(const std::string& s, size_t& out) noexcept {
    if (s.empty() || s.size() > 20) return false;
    uint64_t val = 0;
    for (unsigned char c : s) {
        if (c < '0' || c > '9') return false;
        const uint64_t d = static_cast<uint64_t>(c - '0');
        if (val > (std::numeric_limits<uint64_t>::max() - d) / 10u) return false;
        val = val * 10u + d;
    }
    out = static_cast<size_t>(val);
    return true;
}

bool parse_strict_u64_hex(const std::string& s, size_t& out) noexcept {
    size_t i = 0, j = s.size();
    while (i < j && (s[i] == ' ' || s[i] == '\t')) ++i;
    while (j > i && (s[j - 1] == ' ' || s[j - 1] == '\t')) --j;
    const size_t len = j - i;
    if (len == 0 || len > 16) return false;
    uint64_t val = 0;
    for (size_t k = i; k < j; ++k) {
        unsigned char c = static_cast<unsigned char>(s[k]);
        uint64_t d = 0;
        if (c >= '0' && c <= '9') d = c - '0';
        else if (c >= 'a' && c <= 'f') d = 10u + (c - 'a');
        else if (c >= 'A' && c <= 'F') d = 10u + (c - 'A');
        else return false;
        if (val > (std::numeric_limits<uint64_t>::max() >> 4)) return false;
        val = (val << 4) | d;
    }
    out = static_cast<size_t>(val);
    return true;
}

std::string to_lower_ascii(std::string s) {
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    return s;
}

std::string trim_ascii(const std::string& s) {
    size_t a = 0;
    while (a < s.size() && (s[a] == ' ' || s[a] == '\t' || s[a] == '\r' || s[a] == '\n')) ++a;
    size_t b = s.size();
    while (b > a && (s[b - 1] == ' ' || s[b - 1] == '\t' || s[b - 1] == '\r' || s[b - 1] == '\n')) --b;
    return s.substr(a, b - a);
}

// Strip CR/LF/NUL/CTL bytes from dynamic HTTP response header values (P1-07).
std::string sanitize_header_value(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (unsigned char c : in) {
        if (c >= 0x20 && c != 0x7f) {
            out.push_back(static_cast<char>(c));
        }
    }
    return out;
}

// Structured, thread-safe, zero-secret HTTP request/error logger for live debugging.
void log_http_event(
    const std::string& method,
    const std::string& path,
    int status_code,
    double elapsed_ms,
    const std::string& detail
) {
    if (path == "/health" && status_code == 200) return;
    static std::mutex log_mu;
    const auto now = std::chrono::system_clock::now();
    const std::time_t tt = std::chrono::system_clock::to_time_t(now);
    std::tm tm_buf{};
#ifdef _WIN32
    localtime_s(&tm_buf, &tt);
#else
    localtime_r(&tt, &tm_buf);
#endif
    char ts[16];
    std::snprintf(ts, sizeof(ts), "%02d:%02d:%02d", tm_buf.tm_hour, tm_buf.tm_min, tm_buf.tm_sec);

    std::string safe_detail = sanitize_header_value(detail);
    if (safe_detail.size() > 240) {
        safe_detail.resize(237);
        safe_detail += "...";
    }
    std::ostringstream oss;
    oss << (status_code >= 400 ? "[HTTP ERR] " : "[HTTP] ")
        << ts << " " << sanitize_header_value(method) << " " << sanitize_header_value(path)
        << " -> " << status_code << " (" << std::fixed;
    oss.precision(1);
    oss << elapsed_ms << "ms)";
    if (!safe_detail.empty()) oss << " " << safe_detail;
    oss << "\n";
    const std::string line = oss.str();

    std::lock_guard<std::mutex> lk(log_mu);
    if (status_code >= 400) {
        std::cerr << line << std::flush;
    } else {
        std::cout << line << std::flush;
    }
}

std::string json_escape(const std::string& in) {
    std::string out;
    out.reserve(in.size() + 8);
    for (unsigned char c : in) {
        switch (c) {
            case '"': out += "\\\""; break;
            case '\\': out += "\\\\"; break;
            case '\b': out += "\\b"; break;
            case '\f': out += "\\f"; break;
            case '\n': out += "\\n"; break;
            case '\r': out += "\\r"; break;
            case '\t': out += "\\t"; break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    std::snprintf(buf, sizeof(buf), "\\u%04x", c);
                    out += buf;
                } else {
                    out.push_back(static_cast<char>(c));
                }
        }
    }
    return out;
}

uint64_t fnv1a_64(const void* data, size_t len) noexcept {
    const auto* p = static_cast<const uint8_t*>(data);
    uint64_t h = 14695981039346656037ull;
    for (size_t i = 0; i < len; ++i) {
        h ^= static_cast<uint64_t>(p[i]);
        h *= 1099511628211ull;
    }
    return h;
}

bool send_all(SockFd fd, const void* data, size_t len) {
    const char* p = static_cast<const char*>(data);
    size_t sent = 0;
    while (sent < len) {
#ifdef _WIN32
        int n = ::send(fd, p + sent, static_cast<int>(std::min<size_t>(len - sent, 1 << 20)), 0);
#else
        ssize_t n = ::send(fd, p + sent, std::min<size_t>(len - sent, 1 << 20), MSG_NOSIGNAL);
#endif
        if (n <= 0) return false;
        sent += static_cast<size_t>(n);
    }
    return true;
}

bool send_chunk(SockFd fd, const void* data, size_t len) {
    if (len == 0) return true;
    char hdr[32];
    int hl = std::snprintf(hdr, sizeof(hdr), "%zx\r\n", len);
    if (!send_all(fd, hdr, static_cast<size_t>(hl))) return false;
    if (!send_all(fd, data, len)) return false;
    return send_all(fd, "\r\n", 2);
}

bool send_stream_packet(SockFd fd, char tag, const void* payload, uint32_t len) {
    uint8_t hdr[5];
    hdr[0] = static_cast<uint8_t>(tag);
    hdr[1] = static_cast<uint8_t>(len & 0xFFu);
    hdr[2] = static_cast<uint8_t>((len >> 8) & 0xFFu);
    hdr[3] = static_cast<uint8_t>((len >> 16) & 0xFFu);
    hdr[4] = static_cast<uint8_t>((len >> 24) & 0xFFu);
    std::vector<uint8_t> pkt(5u + static_cast<size_t>(len));
    std::memcpy(pkt.data(), hdr, 5u);
    if (len > 0) std::memcpy(pkt.data() + 5u, payload, static_cast<size_t>(len));
    return send_chunk(fd, pkt.data(), pkt.size());
}

void send_http_response(
    SockFd fd,
    int code,
    const char* status_text,
    const char* content_type,
    const void* body,
    size_t body_len,
    const std::string& extra_headers
) {
    std::ostringstream oss;
    oss << "HTTP/1.1 " << code << " " << status_text << "\r\n"
        << "Content-Type: " << content_type << "\r\n"
        << "Content-Length: " << body_len << "\r\n"
        << "Cache-Control: no-store\r\n"
        << "X-Content-Type-Options: nosniff\r\n"
        << "X-Frame-Options: DENY\r\n"
        << "Referrer-Policy: no-referrer\r\n"
        << "Permissions-Policy: camera=(), geolocation=()\r\n"
        << "Connection: close\r\n"
        << extra_headers
        << "\r\n";
    std::string hdr = oss.str();
    if (send_all(fd, hdr.data(), hdr.size()) && body_len > 0) {
        send_all(fd, body, body_len);
    }
}

void send_gate_error(SockFd fd, const FifoGenGate::Lease& lease, const HttpRequest* req) {
    const std::string method = req ? req->method : "POST";
    const std::string path = req ? req->path : "<gate>";
    if (lease.status == FifoGenGate::Status::Disconnected) {
        log_http_event(method, path, 499, lease.wait_ms, "client disconnected while queued");
        return;
    }
    if (lease.status == FifoGenGate::Status::Shutdown) {
        log_http_event(method, path, 503, lease.wait_ms, "server shutting down");
        const std::string body = "{\"error\":\"server shutting down\"}";
        send_http_response(fd, 503, "Service Unavailable", "application/json", body.data(), body.size());
    } else if (lease.status == FifoGenGate::Status::QueueFull) {
        log_http_event(method, path, 429, lease.wait_ms, "synthesis queue full");
        const std::string body = "{\"error\":\"synthesis queue full (max " +
                                 std::to_string(FifoGenGate::kMaxWaiting) + " pending)\",\"queue_limit\":" +
                                 std::to_string(FifoGenGate::kMaxWaiting) + "}";
        send_http_response(fd, 429, "Too Many Requests", "application/json",
                           body.data(), body.size(), "Retry-After: 2\r\n");
    } else {
        log_http_event(method, path, 429, lease.wait_ms, "timed out waiting in synthesis queue");
        const std::string body = "{\"error\":\"timed out waiting in synthesis queue\"}";
        send_http_response(fd, 429, "Too Many Requests", "application/json",
                           body.data(), body.size(), "Retry-After: 5\r\n");
    }
}

// Phase 1: Parse HTTP/1.1 request line & headers with strict RFC 9112 smuggling checks (P1-01/P1-02).
bool read_http_headers(SockFd fd, HttpRequest& req, HttpBodyState& state) {
    constexpr size_t kMaxHeaderBytes = server_limits::kMaxHeaderBytes;
    state = HttpBodyState{};
    state.deadline = Clock::now() + std::chrono::seconds(30);

    std::string raw;
    raw.reserve(4096);
    char buf[8192];
    size_t hdr_end = std::string::npos;

    while (hdr_end == std::string::npos) {
        if (Clock::now() >= state.deadline) return false;
#ifdef _WIN32
        int n = ::recv(fd, buf, sizeof(buf), 0);
#else
        ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
        if (n <= 0) return false;
        raw.append(buf, static_cast<size_t>(n));
        hdr_end = raw.find("\r\n\r\n");
        if (hdr_end == std::string::npos && raw.size() > kMaxHeaderBytes) return false;
        if (hdr_end != std::string::npos && hdr_end > kMaxHeaderBytes) return false;
    }

    const std::string hdr_block = raw.substr(0, hdr_end);
    state.pending.assign(raw.begin() + static_cast<std::ptrdiff_t>(hdr_end + 4), raw.end());

    std::istringstream iss(hdr_block);
    std::string req_line;
    if (!std::getline(iss, req_line)) return false;
    if (!req_line.empty() && req_line.back() == '\r') req_line.pop_back();
    {
        std::istringstream ls(req_line);
        std::string target, ver, extra;
        if (!(ls >> req.method >> target >> ver) || (ls >> extra)) return false;
        if (ver != "HTTP/1.1" && ver != "HTTP/1.0") return false;
        auto qpos = target.find('?');
        if (qpos != std::string::npos) {
            req.path = target.substr(0, qpos);
            req.query = target.substr(qpos + 1);
        } else {
            req.path = target;
        }
    }

    std::string line;
    bool has_te = false;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        auto col = line.find(':');
        if (col == std::string::npos || col == 0) return false;
        std::string k = to_lower_ascii(line.substr(0, col));
        if (k.find_first_of(" \t") != std::string::npos) return false;
        std::string v = trim_ascii(line.substr(col + 1));

        if (k == "content-length") {
            size_t parsed_cl = 0;
            if (!parse_strict_u64_dec(v, parsed_cl)) return false;
            if (state.has_content_length && parsed_cl != state.content_length) return false;
            state.content_length = parsed_cl;
            state.has_content_length = true;
        } else if (k == "transfer-encoding") {
            const std::string te_lc = to_lower_ascii(v);
            if (has_te || te_lc != "chunked") return false;
            has_te = true;
            state.is_chunked = true;
        } else if (k == "expect") {
            if (to_lower_ascii(v).find("100-continue") != std::string::npos) state.expect_100 = true;
        }
        req.headers[k] = v;
    }

    if (state.is_chunked && state.has_content_length) return false;
    if (state.has_content_length && state.content_length > server_limits::kMaxHttpBodyBytes) {
        state.body_too_large = true;
    }
    return true;
}

// Phase 2: Read HTTP body ONLY after caller validates auth / CSRF / Content-Type (P1-01/P1-02).
bool read_http_body(SockFd fd, HttpRequest& req, HttpBodyState& state) {
    constexpr size_t kMaxBodyBytes = server_limits::kMaxHttpBodyBytes;
    constexpr size_t kMaxChunkLineBytes = 1024;
    char buf[8192];

    if (state.expect_100) {
        if (!send_all(fd, "HTTP/1.1 100 Continue\r\n\r\n", 25)) return false;
    }

    if (state.is_chunked) {
        auto fill_more = [&]() -> bool {
            if (Clock::now() >= state.deadline) return false;
#ifdef _WIN32
            int n = ::recv(fd, buf, sizeof(buf), 0);
#else
            ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
#endif
            if (n <= 0) return false;
            state.pending.append(buf, static_cast<size_t>(n));
            return true;
        };
        req.body.clear();
        while (true) {
            size_t crlf = state.pending.find("\r\n");
            while (crlf == std::string::npos) {
                if (state.pending.size() > kMaxChunkLineBytes || !fill_more()) return false;
                crlf = state.pending.find("\r\n");
            }
            if (crlf > kMaxChunkLineBytes) return false;
            std::string hex_line = state.pending.substr(0, crlf);
            auto semi = hex_line.find(';');
            if (semi != std::string::npos) hex_line.resize(semi);
            size_t chunk_sz = 0;
            if (!parse_strict_u64_hex(hex_line, chunk_sz)) return false;
            state.pending.erase(0, crlf + 2);
            if (chunk_sz == 0) break;
            if (chunk_sz > kMaxBodyBytes || chunk_sz > kMaxBodyBytes - req.body.size()) {
                state.body_too_large = true;
                return false;
            }
            while (state.pending.size() < chunk_sz + 2) {
                if (!fill_more()) return false;
            }
            if (state.pending[chunk_sz] != '\r' || state.pending[chunk_sz + 1] != '\n') return false;
            req.body.append(state.pending.data(), chunk_sz);
            state.pending.erase(0, chunk_sz + 2);
        }
        return true;
    }

    if (!state.has_content_length || state.content_length == 0) return true;
    if (state.content_length > kMaxBodyBytes) {
        state.body_too_large = true;
        return false;
    }

    req.body = std::move(state.pending);
    if (req.body.size() < state.content_length) {
        req.body.reserve(state.content_length);
    }
    while (req.body.size() < state.content_length) {
        if (Clock::now() >= state.deadline) return false;
        size_t want = std::min(sizeof(buf), state.content_length - req.body.size());
#ifdef _WIN32
        int n = ::recv(fd, buf, static_cast<int>(want), 0);
#else
        ssize_t n = ::recv(fd, buf, want, 0);
#endif
        if (n <= 0) return false;
        req.body.append(buf, static_cast<size_t>(n));
    }
    if (req.body.size() > state.content_length) req.body.resize(state.content_length);
    return true;
}

std::string url_decode(const std::string& in) {
    std::string out;
    out.reserve(in.size());
    for (size_t i = 0; i < in.size(); ++i) {
        if (in[i] == '%' && i + 2 < in.size()) {
            char hex[3] = {in[i + 1], in[i + 2], 0};
            char* endp = nullptr;
            long v = std::strtol(hex, &endp, 16);
            if (endp == hex + 2) {
                out.push_back(static_cast<char>(v));
                i += 2;
                continue;
            }
        } else if (in[i] == '+') {
            out.push_back(' ');
            continue;
        }
        out.push_back(in[i]);
    }
    return out;
}

std::string query_param(const std::string& q, const std::string& key) {
    size_t pos = 0;
    while (pos < q.size()) {
        size_t amp = q.find('&', pos);
        std::string part = q.substr(pos, amp == std::string::npos ? std::string::npos : amp - pos);
        size_t eq = part.find('=');
        if (eq != std::string::npos && part.substr(0, eq) == key) {
            return url_decode(part.substr(eq + 1));
        }
        if (amp == std::string::npos) break;
        pos = amp + 1;
    }
    return "";
}

} // namespace say_a::fitq2::server_internal
