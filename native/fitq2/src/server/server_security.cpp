// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
// Authentication, session cookie, Same-Origin CSRF, login page, and IP allowlist enforcement.

#include "server_internal.h"

#include <algorithm>
#include <cstring>
#include <random>
#include <stdexcept>

namespace say_a::fitq2::server_internal {

bool const_time_eq(const std::string& a, const std::string& b) noexcept {
    const size_t max_len = std::max(a.size(), b.size());
    uint8_t diff = static_cast<uint8_t>(a.size() != b.size());
    for (size_t i = 0; i < max_len; ++i) {
        const uint8_t ca = (i < a.size()) ? static_cast<uint8_t>(a[i]) : 0u;
        const uint8_t cb = (i < b.size()) ? static_cast<uint8_t>(b[i]) : 0u;
        diff |= static_cast<uint8_t>(ca ^ cb);
    }
    return diff == 0;
}

std::string generate_session_token() {
    static const char kHex[] = "0123456789abcdef";
    std::random_device rd;
    std::string out;
    out.reserve(64);
    for (int i = 0; i < 8; ++i) {
        uint32_t v = rd();
        for (int s = 28; s >= 0; s -= 4) {
            out.push_back(kHex[(v >> s) & 0xFu]);
        }
    }
    return out;
}

std::string generate_random_password(size_t len) {
    static const char kChars[] = "ABCDEFGHJKLMNPQRSTUVWXYZabcdefghijkmnopqrstuvwxyz23456789";
    constexpr size_t kN = sizeof(kChars) - 1;
    std::random_device rd;
    std::uniform_int_distribution<size_t> dist(0, kN - 1);
    std::string out;
    out.reserve(len);
    for (size_t i = 0; i < len; ++i) {
        out.push_back(kChars[dist(rd)]);
    }
    return out;
}

bool is_safe_executable_path(const std::string& bin_path) noexcept {
    if (bin_path.empty() || bin_path.size() > 1024) return false;
    for (unsigned char c : bin_path) {
        if (c < 0x20 || c == '"' || c == '\'' || c == ';' || c == '|' || c == '&' ||
            c == '`' || c == '$' || c == '(' || c == ')' || c == '<' || c == '>' ||
            c == '^' || c == '%' || c == '\n' || c == '\r') {
            return false;
        }
    }
    return true;
}

static std::string extract_cookie_value(const std::string& cookie_hdr, const std::string& name) {
    size_t pos = 0;
    while (pos < cookie_hdr.size()) {
        size_t semi = cookie_hdr.find(';', pos);
        std::string part = trim_ascii(cookie_hdr.substr(pos, semi == std::string::npos ? std::string::npos : semi - pos));
        size_t eq = part.find('=');
        if (eq != std::string::npos && trim_ascii(part.substr(0, eq)) == name) {
            return trim_ascii(part.substr(eq + 1));
        }
        if (semi == std::string::npos) break;
        pos = semi + 1;
    }
    return "";
}

bool check_http_auth(const std::string& api_key, const std::string& auth_hdr) {
    if (api_key.empty()) return true;
    if (auth_hdr.empty()) return false;
    const std::string lc = to_lower_ascii(auth_hdr);
    if (lc.rfind("bearer ", 0) == 0) {
        return const_time_eq(trim_ascii(auth_hdr.substr(7)), api_key);
    }
    if (lc.rfind("basic ", 0) == 0) {
        std::vector<uint8_t> dec;
        if (!base64_decode(trim_ascii(auth_hdr.substr(6)), dec, 1024)) return false;
        std::string up(reinterpret_cast<const char*>(dec.data()), dec.size());
        auto col = up.find(':');
        if (col == std::string::npos) return false;
        return const_time_eq(up.substr(col + 1), api_key);
    }
    return false;
}

bool check_request_auth_gen(
    const ServerRuntime* rt,
    const std::unordered_map<std::string, std::string>& headers,
    bool& out_authenticated,
    uint64_t& out_generation
) {
    out_authenticated = false;
    out_generation = 0;
    if (!rt) return true;
    std::string key;
    std::string sess;
    uint64_t gen = 0;
    {
        std::lock_guard<std::mutex> lk(rt->auth_mutex);
        key = rt->runtime_api_key;
        sess = rt->session_token;
        gen = rt->auth_generation.load(std::memory_order_acquire);
    }
    out_generation = gen;
    if (key.empty()) {
        // No auth configured: request admitted, but explicitly NOT authenticated.
        out_authenticated = false;
        return true;
    }
    auto ait = headers.find("authorization");
    if (ait != headers.end() && check_http_auth(key, ait->second)) {
        out_authenticated = true;
        return true;
    }
    if (!sess.empty()) {
        auto cit = headers.find("cookie");
        if (cit != headers.end()) {
            const std::string tok = extract_cookie_value(cit->second, "say_a_session");
            if (!tok.empty() && const_time_eq(tok, sess)) {
                out_authenticated = true;
                return true;
            }
        }
    }
    return false;
}

bool check_request_auth(const ServerRuntime* rt, const std::unordered_map<std::string, std::string>& headers) {
    bool authed = false;
    uint64_t gen = 0;
    return check_request_auth_gen(rt, headers, authed, gen);
}

bool has_active_api_key(const ServerRuntime* rt) {
    if (!rt) return false;
    std::lock_guard<std::mutex> lk(rt->auth_mutex);
    return !rt->runtime_api_key.empty();
}

bool verify_login_password(const ServerRuntime* rt, const std::string& pw, std::string& out_session_token) {
    if (!rt) return false;
    std::string key;
    std::string sess;
    {
        std::lock_guard<std::mutex> lk(rt->auth_mutex);
        key = rt->runtime_api_key;
        sess = rt->session_token;
    }
    if (key.empty()) {
        out_session_token.clear();
        return true;
    }
    if (pw.empty() || !const_time_eq(pw, key)) {
        return false;
    }
    out_session_token = sess;
    return true;
}

static bool parse_ip_bytes(const std::string& ip_raw, bool& is_v6, uint8_t out[16]) {
    std::string s = trim_ascii(ip_raw);
    if (s.empty()) return false;
    if (s.size() >= 2 && s.front() == '[' && s.back() == ']') {
        s = s.substr(1, s.size() - 2);
    }
    in_addr v4{};
    if (inet_pton(AF_INET, s.c_str(), &v4) == 1) {
        is_v6 = false;
        std::memset(out, 0, 16);
        std::memcpy(out, &v4, 4);
        return true;
    }
    in6_addr v6{};
    if (inet_pton(AF_INET6, s.c_str(), &v6) == 1) {
        const uint8_t* b = reinterpret_cast<const uint8_t*>(&v6);
        // Normalize IPv4-mapped IPv6 (::ffff:a.b.c.d) to IPv4 so v4 rules match cleanly.
        bool v4_mapped = true;
        for (int i = 0; i < 10; ++i) if (b[i] != 0) v4_mapped = false;
        if (v4_mapped && b[10] == 0xFF && b[11] == 0xFF) {
            is_v6 = false;
            std::memset(out, 0, 16);
            std::memcpy(out, b + 12, 4);
            return true;
        }
        is_v6 = true;
        std::memcpy(out, b, 16);
        return true;
    }
    return false;
}

static bool is_loopback_ip_str(const std::string& ip) {
    bool is_v6 = false;
    uint8_t b[16]{};
    if (!parse_ip_bytes(ip, is_v6, b)) return false;
    if (!is_v6) return b[0] == 127;
    for (int i = 0; i < 15; ++i) if (b[i] != 0) return false;
    return b[15] == 1;
}

bool is_direct_loopback_request(SockFd fd, const std::unordered_map<std::string, std::string>& headers) {
    const std::string peer = get_socket_peer_ip(fd);
    if (!is_loopback_ip_str(peer)) return false;
    // Reject any request forwarded through Cloudflare Tunnel or a reverse proxy.
    static const char* kProxyHeaders[] = {
        "cf-connecting-ip", "cf-ray", "x-forwarded-for", "forwarded", "x-real-ip"
    };
    for (const char* h : kProxyHeaders) {
        if (headers.find(h) != headers.end()) return false;
    }
    return true;
}

bool is_loopback_ip_address(const std::string& ip) {
    return is_loopback_ip_str(ip);
}

std::vector<IpAllowRule> parse_ip_allowlist(const std::vector<std::string>& entries) {
    std::vector<IpAllowRule> rules;
    std::unordered_set<std::string> seen;
    for (const auto& entry : entries) {
        std::string s = trim_ascii(entry);
        if (s.empty() || s[0] == '#') continue;
        if (rules.size() >= 512) {
            throw std::runtime_error("Too many IP allowlist entries (max 512)");
        }
        std::string ip_part = s;
        int prefix = -1;
        auto slash = s.find('/');
        if (slash != std::string::npos) {
            ip_part = trim_ascii(s.substr(0, slash));
            const std::string pfx_s = trim_ascii(s.substr(slash + 1));
            size_t pv = 0;
            if (!parse_strict_u64_dec(pfx_s, pv) || pv > 128) {
                throw std::runtime_error("Invalid CIDR prefix: " + s);
            }
            prefix = static_cast<int>(pv);
        }
        IpAllowRule rule;
        rule.raw = s;
        if (!parse_ip_bytes(ip_part, rule.is_v6, rule.addr)) {
            throw std::runtime_error("Invalid IP address: " + s);
        }
        const int max_bits = rule.is_v6 ? 128 : 32;
        if (prefix < 0) prefix = max_bits;
        if (prefix > max_bits) {
            throw std::runtime_error("CIDR prefix out of range: " + s);
        }
        rule.prefix_len = prefix;
        if (seen.insert(rule.raw).second) {
            rules.push_back(std::move(rule));
        }
    }
    return rules;
}

std::vector<IpAllowRule> parse_ip_allowlist_lines(const std::string& newline_text) {
    std::vector<std::string> lines;
    size_t pos = 0;
    while (pos <= newline_text.size()) {
        size_t nl = newline_text.find('\n', pos);
        std::string line = (nl == std::string::npos)
                               ? newline_text.substr(pos)
                               : newline_text.substr(pos, nl - pos);
        if (!line.empty() && line.back() == '\r') line.pop_back();
        line = trim_ascii(line);
        if (!line.empty() && line[0] != '#') {
            lines.push_back(std::move(line));
        }
        if (nl == std::string::npos) break;
        pos = nl + 1;
    }
    return parse_ip_allowlist(lines);
}

std::string get_socket_peer_ip(SockFd fd) {
    sockaddr_storage ss{};
    socklen_t len = sizeof(ss);
    if (::getpeername(fd, reinterpret_cast<sockaddr*>(&ss), &len) != 0) {
        return "";
    }
    char buf[INET6_ADDRSTRLEN]{};
    if (ss.ss_family == AF_INET) {
        const auto* sa = reinterpret_cast<const sockaddr_in*>(&ss);
        if (inet_ntop(AF_INET, &sa->sin_addr, buf, sizeof(buf))) return buf;
    } else if (ss.ss_family == AF_INET6) {
        const auto* sa6 = reinterpret_cast<const sockaddr_in6*>(&ss);
        if (inet_ntop(AF_INET6, &sa6->sin6_addr, buf, sizeof(buf))) return buf;
    }
    return "";
}

// Strict fail-closed proxy-header boundary (P0-02):
// - Non-loopback peer: ALWAYS use socket peer IP (ignore all forwarded headers).
// - Neither trust_cf nor trust_xff: return loopback socket peer IP directly.
// - trust_cf (--cloudflare-tunnel): require valid CF-Connecting-IP; missing/malformed fails closed ("").
// - trust_xff (--trust-proxy): require valid rightmost X-Forwarded-For; missing/malformed fails closed ("").
std::string resolve_client_ip(
    SockFd fd,
    const std::unordered_map<std::string, std::string>& headers,
    bool trust_cf,
    bool trust_xff
) {
    const std::string peer = get_socket_peer_ip(fd);
    if (!is_loopback_ip_str(peer)) {
        return peer;
    }
    if (!trust_cf && !trust_xff) {
        return peer;
    }
    auto valid_ip = [](const std::string& cand) {
        bool v6 = false;
        uint8_t b[16]{};
        return parse_ip_bytes(cand, v6, b);
    };
    if (trust_cf) {
        auto cf = headers.find("cf-connecting-ip");
        if (cf != headers.end()) {
            const std::string cand = trim_ascii(cf->second);
            return valid_ip(cand) ? cand : std::string();
        }
        if (!trust_xff) {
            return "";
        }
    }
    if (trust_xff) {
        auto xff = headers.find("x-forwarded-for");
        if (xff != headers.end()) {
            const std::string& val = xff->second;
            size_t end = val.size();
            while (end > 0) {
                size_t comma = val.rfind(',', end - 1);
                size_t start = (comma == std::string::npos) ? 0 : (comma + 1);
                const std::string cand = trim_ascii(val.substr(start, end - start));
                if (!cand.empty()) {
                    return valid_ip(cand) ? cand : std::string();
                }
                if (comma == std::string::npos) break;
                end = comma;
            }
            return "";
        }
        return "";
    }
    return "";
}

bool is_ip_allowed(const std::vector<IpAllowRule>& rules, const std::string& ip) {
    if (rules.empty()) return true;
    bool is_v6 = false;
    uint8_t b[16]{};
    if (!parse_ip_bytes(ip, is_v6, b)) return false;
    for (const auto& r : rules) {
        if (r.is_v6 != is_v6) continue;
        const int full_bytes = r.prefix_len / 8;
        const int rem_bits = r.prefix_len % 8;
        bool ok = true;
        for (int i = 0; i < full_bytes; ++i) {
            if (b[i] != r.addr[i]) { ok = false; break; }
        }
        if (ok && rem_bits > 0) {
            const uint8_t mask = static_cast<uint8_t>(0xFFu << (8 - rem_bits));
            if ((b[full_bytes] & mask) != (r.addr[full_bytes] & mask)) ok = false;
        }
        if (ok) return true;
    }
    return false;
}

const std::string& get_login_html() {
    static const std::string kHtml = R"HTML(<!doctype html>
<html lang="ko" data-theme="dark">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Say-A</title>
<style>
:root,[data-theme="dark"]{--bg:#0b0f17;--card:#131a26;--card2:#1a2333;--line:#27344b;--fg:#eef2f8;--muted:#93a4be;--acc:#4f8cff;--err:#fca5a5;--err-bg:rgba(239,68,68,.12);color-scheme:dark}
[data-theme="light"]{--bg:#f4f7fb;--card:#ffffff;--card2:#f1f5f9;--line:#d5dfec;--fg:#0f172a;--muted:#52637a;--acc:#2563eb;--err:#b91c1c;--err-bg:rgba(220,38,38,.08);color-scheme:light}
*{box-sizing:border-box}
body{margin:0;min-height:100vh;display:flex;align-items:center;justify-content:center;padding:20px;background:var(--bg);color:var(--fg);font:14px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Roboto,"Noto Sans KR",sans-serif}
.box{width:100%;max-width:320px;background:var(--card);border:1px solid var(--line);border-radius:14px;padding:22px 20px;box-shadow:0 10px 30px rgba(0,0,0,.18)}
h1{margin:0 0 14px;font-size:17px;font-weight:700;letter-spacing:-0.02em}
.pw-wrap{position:relative;display:flex;align-items:center}
input{width:100%;background:var(--card2);color:var(--fg);border:1px solid var(--line);border-radius:10px;padding:10px 38px 10px 12px;font:inherit;outline:none}
input:focus{border-color:var(--acc)}
.eye{position:absolute;right:6px;background:transparent;border:0;color:var(--muted);cursor:pointer;padding:6px;font-size:13px}
.eye:hover{color:var(--fg)}
button.submit{width:100%;margin-top:10px;background:var(--acc);color:#fff;border:0;border-radius:10px;padding:10px 14px;font-weight:700;font-size:14px;cursor:pointer}
button.submit:disabled{opacity:.55;cursor:not-allowed}
.err{margin-top:10px;padding:8px 10px;border-radius:8px;background:var(--err-bg);color:var(--err);font-size:12px;display:none}
</style>
</head>
<body>
<form class="box" id="f">
  <h1>Say-A</h1>
  <div class="pw-wrap">
    <input id="pw" type="password" autocomplete="current-password" required autofocus>
    <button class="eye" id="eye" type="button" aria-label="Toggle password">👁</button>
  </div>
  <button class="submit" id="btn" type="submit"></button>
  <div class="err" id="err"></div>
</form>
<script>
const theme=localStorage.getItem("say_a_theme")||(matchMedia("(prefers-color-scheme:light)").matches?"light":"dark");
document.documentElement.setAttribute("data-theme",theme==="light"?"light":"dark");
const ko=(localStorage.getItem("say_a_lang")||navigator.language||"ko").toLowerCase().startsWith("ko");
document.getElementById("pw").placeholder=ko?"비밀번호":"Password";
document.getElementById("btn").textContent=ko?"로그인":"Sign In";
const pw=document.getElementById("pw"),btn=document.getElementById("btn"),err=document.getElementById("err");
document.getElementById("eye").onclick=()=>{pw.type=pw.type==="password"?"text":"password";pw.focus();};
document.getElementById("f").onsubmit=async e=>{
  e.preventDefault();err.style.display="none";btn.disabled=true;
  try{
    const r=await fetch("/api/login",{method:"POST",headers:{"Content-Type":"application/json"},body:JSON.stringify({password:pw.value})});
    if(r.ok){location.reload();return;}
    err.textContent=ko?"비밀번호가 올바르지 않습니다.":"Invalid password.";
    err.style.display="block";pw.select();pw.focus();
  }catch(ex){
    err.textContent=ko?"연결 실패: "+ex.message:"Connection failed: "+ex.message;
    err.style.display="block";
  }finally{btn.disabled=false;}
};
</script>
</body>
</html>)HTML";
    return kHtml;
}

static bool parse_origin_url(const std::string& raw, std::string& out_scheme, std::string& out_host, int& out_port) {
    const std::string s = to_lower_ascii(trim_ascii(raw));
    if (s.empty() || s == "null") return false;
    std::string auth;
    if (s.rfind("http://", 0) == 0) {
        out_scheme = "http";
        auth = s.substr(7);
        out_port = 80;
    } else if (s.rfind("https://", 0) == 0) {
        out_scheme = "https";
        auth = s.substr(8);
        out_port = 443;
    } else {
        return false;
    }
    const auto slash = auth.find('/');
    if (slash != std::string::npos) auth.resize(slash);
    if (auth.empty()) return false;

    if (auth.front() == '[') {
        const auto rb = auth.find(']');
        if (rb == std::string::npos) return false;
        out_host = auth.substr(1, rb - 1);
        if (rb + 1 < auth.size()) {
            if (auth[rb + 1] != ':') return false;
            size_t pv = 0;
            if (!parse_strict_u64_dec(auth.substr(rb + 2), pv) || pv == 0 || pv > 65535) return false;
            out_port = static_cast<int>(pv);
        }
    } else {
        const auto col = auth.rfind(':');
        if (col != std::string::npos) {
            out_host = auth.substr(0, col);
            size_t pv = 0;
            if (!parse_strict_u64_dec(auth.substr(col + 1), pv) || pv == 0 || pv > 65535) return false;
            out_port = static_cast<int>(pv);
        } else {
            out_host = auth;
        }
    }
    return !out_host.empty();
}

static bool parse_host_header(const std::string& raw, int default_port, std::string& out_host, int& out_port) {
    const std::string s = to_lower_ascii(trim_ascii(raw));
    if (s.empty()) return false;
    out_port = default_port;
    if (s.front() == '[') {
        const auto rb = s.find(']');
        if (rb == std::string::npos) return false;
        out_host = s.substr(1, rb - 1);
        if (rb + 1 < s.size()) {
            if (s[rb + 1] != ':') return false;
            size_t pv = 0;
            if (!parse_strict_u64_dec(s.substr(rb + 2), pv) || pv == 0 || pv > 65535) return false;
            out_port = static_cast<int>(pv);
        }
    } else {
        const auto col = s.rfind(':');
        if (col != std::string::npos) {
            out_host = s.substr(0, col);
            size_t pv = 0;
            if (!parse_strict_u64_dec(s.substr(col + 1), pv) || pv == 0 || pv > 65535) return false;
            out_port = static_cast<int>(pv);
        } else {
            out_host = s;
        }
    }
    return !out_host.empty();
}

bool check_same_origin(const ServerRuntime* rt, const std::unordered_map<std::string, std::string>& headers) {
    // 1. Honor Fetch Metadata Sec-Fetch-Site when present (blocks cross-site/subdomain browser CSRF even if Origin is absent)
    auto sfs_it = headers.find("sec-fetch-site");
    if (sfs_it != headers.end() && !sfs_it->second.empty()) {
        const std::string sfs = to_lower_ascii(trim_ascii(sfs_it->second));
        if (sfs != "same-origin" && sfs != "none") {
            return false;
        }
    }

    // 2. Validate Origin header strictly against trusted local, configured, or active tunnel origins (scheme + host + port)
    auto oit = headers.find("origin");
    if (oit == headers.end() || oit->second.empty()) return true;

    std::string o_scheme, o_host;
    int o_port = 0;
    if (!parse_origin_url(oit->second, o_scheme, o_host, o_port)) return false;

    if (!rt) return false;

    // Trusted local HTTP listener origins
    const bool is_local_host = (o_host == "127.0.0.1" || o_host == "localhost" || o_host == "::1");
    if (o_scheme == "http" && o_port == rt->opts.port) {
        if (is_local_host) return true;
        const std::string bind_host = to_lower_ascii(trim_ascii(rt->opts.host));
        if (!bind_host.empty() && bind_host != "0.0.0.0" && o_host == bind_host) return true;
        if (bind_host == "0.0.0.0") {
            // Only accept origins matching independently discovered local interface IPs (never trust Host header, P1-03).
            if (rt->local_bind_ips.find(o_host) != rt->local_bind_ips.end()) {
                return true;
            }
        }
    }

    // Trusted active Cloudflare Quick Tunnel public origin (exact HTTPS host match)
    if (rt->tunnel) {
        const TunnelSnapshot tsnap = rt->tunnel->get_snapshot();
        if (tsnap.enabled && !tsnap.url.empty()) {
            std::string t_scheme, t_host;
            int t_port = 0;
            if (parse_origin_url(tsnap.url, t_scheme, t_host, t_port) &&
                o_scheme == t_scheme && o_host == t_host && o_port == t_port) {
                return true;
            }
        }
    }

    // Explicit --trust-proxy mode: validate scheme against X-Forwarded-Proto and host/port against Host header
    if (rt->opts.trust_proxy) {
        std::string exp_scheme = "http";
        auto xfp = headers.find("x-forwarded-proto");
        if (xfp != headers.end()) {
            const std::string p = to_lower_ascii(trim_ascii(xfp->second));
            if (p == "https" || p == "http") exp_scheme = p;
        }
        auto hit = headers.find("host");
        if (hit != headers.end()) {
            std::string hh;
            int hp = 0;
            const int def_p = (exp_scheme == "https") ? 443 : 80;
            if (parse_host_header(hit->second, def_p, hh, hp) &&
                o_scheme == exp_scheme && o_host == hh && o_port == hp) {
                return true;
            }
        }
    }

    return false;
}

} // namespace say_a::fitq2::server_internal
