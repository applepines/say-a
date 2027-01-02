// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
// Host-only security, authentication, same-origin CSRF, IP allowlist, and host memory telemetry tests.

#include "server_internal.h"

#include <iostream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace say_a::fitq2;
using namespace say_a::fitq2::server_internal;

namespace {

#define REQUIRE(cond)                                                                              \
    do {                                                                                           \
        if (!(cond)) {                                                                             \
            std::cerr << "FAIL at " << __FILE__ << ":" << __LINE__ << ": " << #cond << "\n";       \
            return 1;                                                                              \
        }                                                                                          \
    } while (0)

int test_host_memory_telemetry() {
    const HostMemoryInfo hmem = query_host_memory();
    REQUIRE(hmem.valid);
    REQUIRE(hmem.total_phys_bytes > 0);
    REQUIRE(hmem.avail_phys_bytes <= hmem.total_phys_bytes);
#if defined(__linux__) || defined(_WIN32)
    REQUIRE(hmem.process_rss_bytes > 0);
#endif
    return 0;
}

int test_auth_and_session_transitions() {
    ServerRuntime rt;
    rt.opts.host = "127.0.0.1";
    rt.opts.port = 8877;

    bool authed = true;
    uint64_t gen = 99;

    // 1. Unauthenticated local mode: request admitted, but explicitly marked not authenticated.
    REQUIRE(check_request_auth_gen(&rt, {}, authed, gen));
    REQUIRE(!authed);
    REQUIRE(gen == 0);
    REQUIRE(!has_active_api_key(&rt));

    // 2. Tunnel activates temporary API key + session token (gen=1).
    {
        std::lock_guard<std::mutex> alk(rt.auth_mutex);
        rt.runtime_api_key = "tunnel-secret-key";
        rt.session_token = "0123456789abcdef0123456789abcdef";
        rt.auth_generation.store(1, std::memory_order_release);
    }
    REQUIRE(has_active_api_key(&rt));
    REQUIRE(!check_request_auth_gen(&rt, {}, authed, gen));
    REQUIRE(!authed);
    REQUIRE(gen == 1);

    // Bearer token succeeds
    REQUIRE(check_request_auth_gen(&rt, {{"authorization", "Bearer tunnel-secret-key"}}, authed, gen));
    REQUIRE(authed);
    REQUIRE(gen == 1);

    // Wrong Bearer token rejected
    REQUIRE(!check_request_auth_gen(&rt, {{"authorization", "Bearer wrong-key"}}, authed, gen));

    // Session cookie succeeds
    REQUIRE(check_request_auth_gen(&rt, {{"cookie", "foo=1; say_a_session=0123456789abcdef0123456789abcdef"}}, authed, gen));
    REQUIRE(authed);
    REQUIRE(gen == 1);

    // Login password verification
    std::string sess_out;
    REQUIRE(!verify_login_password(&rt, "wrong", sess_out));
    REQUIRE(verify_login_password(&rt, "tunnel-secret-key", sess_out));
    REQUIRE(sess_out == "0123456789abcdef0123456789abcdef");
    return 0;
}

int test_same_origin_and_csrf() {
    ServerRuntime rt;
    rt.opts.host = "127.0.0.1";
    rt.opts.port = 8877;

    REQUIRE(check_same_origin(&rt, {{"origin", "http://127.0.0.1:8877"}, {"sec-fetch-site", "same-origin"}}));
    REQUIRE(check_same_origin(&rt, {{"origin", "http://localhost:8877"}}));
    REQUIRE(!check_same_origin(&rt, {{"origin", "https://127.0.0.1:8877"}})); // scheme mismatch
    REQUIRE(!check_same_origin(&rt, {{"origin", "http://127.0.0.1:9999"}}));  // port mismatch
    REQUIRE(!check_same_origin(&rt, {{"origin", "http://evil.com"}, {"host", "evil.com"}})); // spoofed Host rejected

    // Wildcard 0.0.0.0 bind MUST NOT trust arbitrary Host header; ONLY discovered local_bind_ips.
    rt.opts.host = "0.0.0.0";
    rt.local_bind_ips = {"127.0.0.1", "192.168.1.42"};
    REQUIRE(check_same_origin(&rt, {{"origin", "http://192.168.1.42:8877"}}));
    REQUIRE(!check_same_origin(&rt, {{"origin", "http://evil.com:8877"}, {"host", "evil.com:8877"}}));
    REQUIRE(!check_same_origin(&rt, {{"sec-fetch-site", "cross-site"}})); // cross-site without Origin rejected
    REQUIRE(check_same_origin(&rt, {})); // non-browser CLI client allowed
    return 0;
}

int test_ip_allowlist_and_exec_path_safety() {
    const auto rules = parse_ip_allowlist({"127.0.0.1", "10.0.0.0/8", "2001:db8::/32"});
    REQUIRE(is_ip_allowed(rules, "127.0.0.1"));
    REQUIRE(is_ip_allowed(rules, "::ffff:127.0.0.1"));
    REQUIRE(is_ip_allowed(rules, "10.42.7.9"));
    REQUIRE(!is_ip_allowed(rules, "192.168.1.1"));
    REQUIRE(is_ip_allowed(rules, "2001:db8::1"));
    REQUIRE(!is_ip_allowed(rules, "2001:db9::1"));
    REQUIRE(!is_ip_allowed(rules, "not-an-ip"));

    // Newline-separated UI whitelist parsing (CRLF, blanks, comments, deduplication, invalid rejection)
    const auto nl_rules = parse_ip_allowlist_lines(
        "# office\r\n 203.0.113.10 \n\n192.168.0.0/24\r\n203.0.113.10\n2001:db8::/48\n");
    REQUIRE(nl_rules.size() == 3);
    REQUIRE(is_ip_allowed(nl_rules, "203.0.113.10"));
    REQUIRE(is_ip_allowed(nl_rules, "192.168.0.77"));
    REQUIRE(!is_ip_allowed(nl_rules, "198.51.100.5"));
    REQUIRE(is_loopback_ip_address("127.0.0.1"));
    REQUIRE(is_loopback_ip_address("::1"));
    REQUIRE(!is_loopback_ip_address("203.0.113.10"));
    bool threw_bad_ip = false;
    try {
        (void)parse_ip_allowlist_lines("10.0.0.1\n999.999.1.1\n");
    } catch (const std::exception&) {
        threw_bad_ip = true;
    }
    REQUIRE(threw_bad_ip);

    REQUIRE(is_safe_executable_path("cloudflared"));
    REQUIRE(is_safe_executable_path("/usr/local/bin/cloudflared"));
    REQUIRE(!is_safe_executable_path("cloudflared; rm -rf /"));
    REQUIRE(!is_safe_executable_path("cloudflared$(id)"));
    REQUIRE(!is_safe_executable_path(""));
    return 0;
}

int test_vram_cap_request_validation() {
    auto parse_str = [](const char* json, uint64_t& cap_mib, bool& reload, std::string& err) -> bool {
        yyjson_doc* doc = yyjson_read(json, std::strlen(json), 0);
        if (!doc) return false;
        const bool ok = parse_vram_cap_request_mib(yyjson_doc_get_root(doc), cap_mib, reload, err);
        yyjson_doc_free(doc);
        return ok;
    };

    uint64_t cap = 999;
    bool reload = false;
    std::string err;

    // Auto (0 / null)
    REQUIRE(parse_str("{\"vram_cap_mib\":0}", cap, reload, err));
    REQUIRE(cap == 0 && reload == true);
    REQUIRE(parse_str("{\"vram_cap_mib\":null,\"reload\":false}", cap, reload, err));
    REQUIRE(cap == 0 && reload == false);
    REQUIRE(parse_str("{\"vram_cap_gib\":0}", cap, reload, err));
    REQUIRE(cap == 0 && reload == true);
    REQUIRE(parse_str("{\"vram_cap_gib\":null}", cap, reload, err));
    REQUIRE(cap == 0 && reload == true);

    // Explicit MiB and GiB
    REQUIRE(parse_str("{\"vram_cap_mib\":8192,\"reload\":true}", cap, reload, err));
    REQUIRE(cap == 8192 && reload == true);
    REQUIRE(parse_str("{\"vram_cap_mib\":1024}", cap, reload, err));
    REQUIRE(cap == 1024);
    REQUIRE(parse_str("{\"vram_cap_gib\":6.5}", cap, reload, err));
    REQUIRE(cap == 6656);
    REQUIRE(parse_str("{\"vram_cap_gib\":14.0}", cap, reload, err));
    REQUIRE(cap == 14336);

    // Reject invalid payloads
    REQUIRE(!parse_str("{}", cap, reload, err));
    REQUIRE(!parse_str("[]", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_mib\":512}", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_mib\":-1}", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_mib\":2000000}", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_mib\":\"8192\"}", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_gib\":0.5}", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_gib\":-2.0}", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_gib\":2048.0}", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_mib\":8192,\"vram_cap_gib\":8.0}", cap, reload, err));
    REQUIRE(!parse_str("{\"vram_cap_mib\":8192,\"reload\":\"yes\"}", cap, reload, err));

    // SSOT DAC decoder VRAM estimate
    REQUIRE(estimated_dac_decoder_vram_bytes(false) == (480ull << 20));
    REQUIRE(estimated_dac_decoder_vram_bytes(true) == (850ull << 20));
    return 0;
}

} // namespace

int main() {
    if (test_host_memory_telemetry() != 0) return 1;
    std::cout << "[OK] Host RAM & process memory telemetry\n";

    if (test_auth_and_session_transitions() != 0) return 1;
    std::cout << "[OK] Auth, session cookie, and tunnel credential transitions\n";

    if (test_same_origin_and_csrf() != 0) return 1;
    std::cout << "[OK] Trusted same-origin & Fetch Metadata CSRF checks\n";

    if (test_ip_allowlist_and_exec_path_safety() != 0) return 1;
    std::cout << "[OK] IP/CIDR allowlist & executable path safety\n";

    if (test_vram_cap_request_validation() != 0) return 1;
    std::cout << "[OK] VRAM cap request parsing & SSOT DAC footprint checks\n";

    std::cout << "SAY_A_SERVER_SECURITY_TESTS_PASSED\n";
    return 0;
}
