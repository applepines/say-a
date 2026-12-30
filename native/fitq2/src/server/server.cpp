// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "server_internal.h"

#include <algorithm>
#include <csignal>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#ifndef _WIN32
#include <fcntl.h>
#include <ifaddrs.h>
#endif

namespace say_a::fitq2 {
namespace {

using namespace server_internal;

std::atomic<bool> g_serve_stop_requested{false};
std::atomic<int> g_serve_listen_fd{-1};

void handle_serve_signal(int /*sig*/) noexcept {
    g_serve_stop_requested.store(true, std::memory_order_relaxed);
#ifndef _WIN32
    int fd = g_serve_listen_fd.load(std::memory_order_relaxed);
    if (fd >= 0) {
        (void)::shutdown(fd, SHUT_RDWR);
    }
#endif
}

} // namespace

int run_http_server(const ServeOptions& opts) {
#ifdef _WIN32
    WSADATA wsa{};
    if (WSAStartup(MAKEWORD(2, 2), &wsa) != 0) {
        throw std::runtime_error("WSAStartup failed");
    }
#endif
    if (opts.cloudflare_tunnel && opts.api_key.empty()) {
        throw std::runtime_error(
            "Security policy: --cloudflare-tunnel exposes your server to the public internet and requires "
            "SAY_A_API_KEY (recommended) or --api-key.");
    }
    if (!is_ipv4_loopback(opts.host) && opts.api_key.empty() && !opts.allow_unauthenticated_lan) {
        throw std::runtime_error(
            "Security policy: binding non-loopback host '" + opts.host + "' requires SAY_A_API_KEY or --api-key "
            "(explicit opt-out: --allow-unauthenticated-lan).");
    }
    if (!is_safe_executable_path(opts.cloudflared_bin)) {
        throw std::runtime_error("Invalid characters in --cloudflared-bin path");
    }

    const GpuProbeResult probe = probe_all_gpus(/*allow_cuda_ctx_init=*/opts.device_index < 0);
    if (probe.status != ProbeStatus::Ready) {
        throw std::runtime_error(std::string(gpu_backend_name()) + " unavailable: " + probe.diagnostic);
    }
    const int dev_idx = select_best_gpu(probe, opts.device_index);

    // Fail-fast port bind & listen BEFORE loading multi-GB weights so busy ports fail in milliseconds
    // and concurrent startups cannot race between bind() and listen() (P1-04).
    SockFd srv = ::socket(AF_INET, SOCK_STREAM, 0);
    if (srv == kInvalidSock) throw std::runtime_error("socket() failed");
    struct ListenSockGuard {
        SockFd& s;
        ~ListenSockGuard() {
            if (s != kInvalidSock) {
                close_sock(s);
                s = kInvalidSock;
            }
        }
    } srv_guard{srv};
    {
        int yes = 1;
#ifdef _WIN32
        if (setsockopt(srv, SOL_SOCKET, SO_EXCLUSIVEADDRUSE, reinterpret_cast<const char*>(&yes), sizeof(yes)) != 0) {
            throw std::runtime_error("setsockopt(SO_EXCLUSIVEADDRUSE) failed");
        }
#else
        if (setsockopt(srv, SOL_SOCKET, SO_REUSEADDR, reinterpret_cast<const char*>(&yes), sizeof(yes)) != 0) {
            throw std::runtime_error("setsockopt(SO_REUSEADDR) failed");
        }
#endif
        sockaddr_in addr{};
        addr.sin_family = AF_INET;
        addr.sin_port = htons(static_cast<uint16_t>(opts.port));
        if (inet_pton(AF_INET, opts.host.c_str(), &addr.sin_addr) != 1) {
            throw std::runtime_error("Invalid IPv4 --host address: " + opts.host);
        }
        if (::bind(srv, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
            throw std::runtime_error(
                "bind() failed on " + opts.host + ":" + std::to_string(opts.port) +
                " (port already in use — stop the existing say-a process or pass --port <N>)");
        }
        if (::listen(srv, 64) != 0) {
            throw std::runtime_error("listen() failed on " + opts.host + ":" + std::to_string(opts.port));
        }
    }

    ServerRuntime rt;
    rt.opts = opts;
    rt.runtime_api_key = opts.api_key;
    if (!rt.runtime_api_key.empty()) {
        rt.auth_generation.store(1, std::memory_order_release);
    }
    // Discover independently trusted local interface IPs for wildcard 0.0.0.0 origin checks (P1-03)
    rt.local_bind_ips.insert("127.0.0.1");
    rt.local_bind_ips.insert("::1");
#ifdef _WIN32
    {
        char hname[256]{};
        if (::gethostname(hname, sizeof(hname) - 1) == 0) {
            addrinfo hints{};
            hints.ai_family = AF_UNSPEC;
            hints.ai_socktype = SOCK_STREAM;
            addrinfo* res = nullptr;
            if (::getaddrinfo(hname, nullptr, &hints, &res) == 0 && res) {
                for (addrinfo* cur = res; cur != nullptr; cur = cur->ai_next) {
                    char buf[INET6_ADDRSTRLEN]{};
                    if (cur->ai_family == AF_INET) {
                        const auto* sa = reinterpret_cast<const sockaddr_in*>(cur->ai_addr);
                        if (inet_ntop(AF_INET, &sa->sin_addr, buf, sizeof(buf))) rt.local_bind_ips.insert(to_lower_ascii(buf));
                    } else if (cur->ai_family == AF_INET6) {
                        const auto* sa6 = reinterpret_cast<const sockaddr_in6*>(cur->ai_addr);
                        if (inet_ntop(AF_INET6, &sa6->sin6_addr, buf, sizeof(buf))) rt.local_bind_ips.insert(to_lower_ascii(buf));
                    }
                }
                ::freeaddrinfo(res);
            }
        }
    }
#else
    {
        ifaddrs* ifa = nullptr;
        if (::getifaddrs(&ifa) == 0 && ifa) {
            for (ifaddrs* cur = ifa; cur != nullptr; cur = cur->ifa_next) {
                if (!cur->ifa_addr) continue;
                char buf[INET6_ADDRSTRLEN]{};
                if (cur->ifa_addr->sa_family == AF_INET) {
                    const auto* sa = reinterpret_cast<const sockaddr_in*>(cur->ifa_addr);
                    if (inet_ntop(AF_INET, &sa->sin_addr, buf, sizeof(buf))) rt.local_bind_ips.insert(to_lower_ascii(buf));
                } else if (cur->ifa_addr->sa_family == AF_INET6) {
                    const auto* sa6 = reinterpret_cast<const sockaddr_in6*>(cur->ifa_addr);
                    if (inet_ntop(AF_INET6, &sa6->sin6_addr, buf, sizeof(buf))) rt.local_bind_ips.insert(to_lower_ascii(buf));
                }
            }
            ::freeifaddrs(ifa);
        }
    }
#endif
    rt.active_ckpt_dir = opts.ckpt_dir;
    {
        std::vector<std::string> self_ips(rt.local_bind_ips.begin(), rt.local_bind_ips.end());
        std::sort(self_ips.begin(), self_ips.end(), [](const std::string& a, const std::string& b) {
            if (a == "127.0.0.1") return true;
            if (b == "127.0.0.1") return false;
            if (a == "::1") return true;
            if (b == "::1") return false;
            const bool av6 = (a.find(':') != std::string::npos);
            const bool bv6 = (b.find(':') != std::string::npos);
            if (av6 != bv6) return !av6;
            return a < b;
        });
        std::vector<std::string> valid_self;
        for (const auto& ip : self_ips) {
            try {
                auto one = parse_ip_allowlist({ip});
                if (!one.empty()) {
                    rt.server_self_ip_rules.push_back(one.front());
                    // Omit noisy fe80:: link-local addresses from UI summary badges (still auto-allowed!)
                    if (ip.rfind("fe80:", 0) != 0) {
                        rt.server_self_ip_display.push_back(ip);
                    }
                }
            } catch (...) {
            }
        }
    }
    if (!opts.allow_ips.empty()) {
        rt.ip_allowlist = parse_ip_allowlist(opts.allow_ips);
        rt.ip_whitelist_enabled = true;
        std::cout << "[Security] IP allowlist active (" << rt.ip_allowlist.size() << " rule(s) + server IPs auto-allowed): ";
        for (size_t i = 0; i < rt.ip_allowlist.size(); ++i) {
            if (i > 0) std::cout << ", ";
            std::cout << rt.ip_allowlist[i].raw;
        }
        std::cout << " | trust_proxy=" << ((opts.trust_proxy || opts.cloudflare_tunnel) ? "ON" : "OFF") << "\n";
    }
    if (!rt.runtime_api_key.empty()) {
        rt.session_token = generate_session_token();
    }
    rt.gpus = probe.gpus;
    rt.device_idx = dev_idx;
    rt.gpu_name = probe.gpus[static_cast<size_t>(dev_idx)].name;
    rt.info.model = clean_model_display_name(opts.ckpt_dir);
    discover_model_catalog(&rt);

    std::cout << "[Say-A Native Serve] Starting on "
              << (probe.gpus[static_cast<size_t>(dev_idx)].is_hip ? "hip:" : "cuda:")
              << dev_idx << " (" << rt.gpu_name << ") | discovered " << rt.models.size() << " checkpoint(s)\n";
    std::cout << "[1/4] Loading config & tokenizer...\n";
    rt.cfg = Drama3Config::load_from_file(opts.ckpt_dir / "config.json");
    // Enforce native DAC codebook compatibility at startup (P0-05).
    validate_checkpoint_codec_compat(rt.cfg);
    rt.tok.load_from_file(opts.ckpt_dir / "tokenizer.json");

    if (!opts.ref_dir.empty() && std::filesystem::is_directory(opts.ref_dir)) {
        // Optional manifest.json transcripts (same schema as Python server: [{file, transcript, ...}]).
        // Uses TOCTOU-free confined regular-file read so symlinks outside ref_dir are rejected.
        std::unordered_map<std::string, std::string> manifest_transcripts;
        {
            std::vector<uint8_t> man_bytes;
            bool man_too_large = false;
            if (read_confined_regular_file(
                    opts.ref_dir, opts.ref_dir / "manifest.json", 1024u * 1024u, man_bytes, man_too_large)) {
                yyjson_doc* mdoc = yyjson_read(
                    reinterpret_cast<const char*>(man_bytes.data()), man_bytes.size(), 0);
                if (mdoc) {
                    yyjson_val* mroot = yyjson_doc_get_root(mdoc);
                    if (mroot && yyjson_is_arr(mroot)) {
                        size_t idx = 0, max_n = 0;
                        yyjson_val* row = nullptr;
                        yyjson_arr_foreach(mroot, idx, max_n, row) {
                            if (!yyjson_is_obj(row)) continue;
                            const std::string fname = trim_ascii(json_get_str(row, "file"));
                            std::string tr = json_get_str(row, "transcript");
                            while (!tr.empty() && (tr.back() == '\n' || tr.back() == '\r')) {
                                tr.pop_back();
                            }
                            if (!fname.empty() && !tr.empty()) {
                                manifest_transcripts[fname] = std::move(tr);
                            }
                        }
                    }
                    yyjson_doc_free(mdoc);
                }
            }
        }
        std::vector<std::filesystem::path> wavs;
        for (const auto& entry : std::filesystem::directory_iterator(opts.ref_dir)) {
            if (entry.is_regular_file()) {
                // Enforce canonical containment within ref_dir (P1-05).
                if (!is_path_within_root(entry.path(), opts.ref_dir)) continue;
                std::string ext = to_lower_ascii(path_to_utf8(entry.path().extension()));
                if (ext == ".wav") wavs.push_back(entry.path());
            }
        }
        std::sort(wavs.begin(), wavs.end());
        size_t with_transcript = 0;
        for (const auto& wp : wavs) {
            RefPreset rp;
            rp.name = path_to_utf8(wp.filename());
            rp.path = wp;
            std::filesystem::path txtp = wp;
            txtp.replace_extension(".txt");
            std::vector<uint8_t> txt_bytes;
            bool txt_too_large = false;
            if (read_confined_regular_file(opts.ref_dir, txtp, 65536u, txt_bytes, txt_too_large)) {
                rp.transcript.assign(reinterpret_cast<const char*>(txt_bytes.data()), txt_bytes.size());
                while (!rp.transcript.empty() && (rp.transcript.back() == '\n' || rp.transcript.back() == '\r')) {
                    rp.transcript.pop_back();
                }
            }
            if (rp.transcript.empty()) {
                auto mit = manifest_transcripts.find(rp.name);
                if (mit != manifest_transcripts.end()) {
                    rp.transcript = mit->second;
                }
            }
            if (!rp.transcript.empty()) ++with_transcript;
            rt.refs.push_back(std::move(rp));
        }
        std::cout << "  found " << rt.refs.size() << " reference WAV preset(s) ("
                  << with_transcript << " with transcript) in "
                  << path_to_utf8(opts.ref_dir) << "\n";
    }

    std::cout << "[2/4] Loading Modded-DAC ("
              << (opts.dac_device == CodecDevice::Cpu ? "CPU" : "Auto GPU FP16") << " streaming decoder)...\n";
    {
        CodecLoadOptions dec_opt;
        dec_opt.device = opts.dac_device;
        dec_opt.cuda_device = dev_idx;
        dec_opt.load_encoder = false;
        dec_opt.load_decoder = true;
        dec_opt.decode_fp32 = opts.dac_fp32;
        dec_opt.vram_budget_override = opts.plan_req.vram_budget_override;
        rt.dec_codec.load(opts.codec_path, dec_opt);
        refresh_dac_snapshot(&rt);
        std::cout << "  decoder=" << rt.dec_codec.device_summary() << "\n";
    }

    std::cout << "[3/4] Loading FITQ 2.0 Drama 3 model (" << rt.info.model << ")...\n";
    const auto t_load0 = Clock::now();
    PlanRequest preq = build_runtime_plan_req(&rt);
    rt.model = load_drama3_model(opts.ckpt_dir, preq);
    rt.engine = std::make_unique<Drama3Engine>(rt.model);
    reload_ref_encoder_for_current_vram(&rt);
    {
        std::lock_guard<std::mutex> ilk(rt.info_mutex);
        rt.info.dtype = (rt.model->plan.compute_dtype == DTYPE_BF16 ? "BF16" : "FP16");
        rt.info.plan = rt.model->plan.summary();
        rt.info.max_seq_len = rt.model->plan.max_seq_len;
        rt.info.loaded = true;
    }
    const double load_s = std::chrono::duration<double>(Clock::now() - t_load0).count();
    std::cout << "  loaded in " << std::fixed << std::setprecision(2) << load_s << " s | "
              << (rt.model->plan.compute_dtype == DTYPE_BF16 ? "BF16" : "FP16")
              << " | " << rt.model->plan.summary() << "\n"
              << "  ref encoder=" << rt.enc_codec.device_summary()
              << " | decoder=" << rt.dec_codec.device_summary() << "\n";

#ifndef SAY_A_VERSION_STR
#define SAY_A_VERSION_STR "1.0.0"
#endif
    std::cout << "[4/4] Say-A v" << SAY_A_VERSION_STR << " listening on http://" << opts.host << ":" << opts.port << "/\n"
              << "      API Docs: http://" << opts.host << ":" << opts.port << "/docs\n"
              << std::flush;

    CloudflareTunnelHandle cf_tunnel;
    rt.tunnel = &cf_tunnel;
    if (opts.cloudflare_tunnel) {
        std::cout << "[Cloudflare] Launching Quick Tunnel (HTTP/2) via '" << opts.cloudflared_bin << "'...\n" << std::flush;
        if (cf_tunnel.start(opts.cloudflared_bin, opts.port)) {
            rt.tunnel_active_flag.store(true, std::memory_order_relaxed);
        }
    }

    if (opts.open_browser) {
        const std::string browser_host = (opts.host == "0.0.0.0") ? "127.0.0.1" : opts.host;
        const std::string url = "http://" + browser_host + ":" + std::to_string(opts.port) + "/";
#ifdef _WIN32
        wchar_t sys_dir[MAX_PATH] = {};
        const UINT slen = GetSystemDirectoryW(sys_dir, MAX_PATH);
        if (slen > 0 && slen < MAX_PATH - 16) {
            const std::wstring cmd_exe = std::wstring(sys_dir, slen) + L"\\cmd.exe";
            const std::wstring wurl(url.begin(), url.end());
            std::wstring cmdline = L"\"" + cmd_exe + L"\" /c start \"\" \"" + wurl + L"\"";
            std::vector<wchar_t> cmd_buf(cmdline.begin(), cmdline.end());
            cmd_buf.push_back(L'\0');
            STARTUPINFOW si{};
            si.cb = sizeof(si);
            PROCESS_INFORMATION pi{};
            if (CreateProcessW(cmd_exe.c_str(), cmd_buf.data(), nullptr, nullptr, FALSE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi)) {
                CloseHandle(pi.hThread);
                CloseHandle(pi.hProcess);
            }
        }
#else
        pid_t p1 = ::fork();
        if (p1 == 0) {
            pid_t p2 = ::fork();
            if (p2 == 0) {
                (void)::setsid();
                int devnull = ::open("/dev/null", O_RDWR);
                if (devnull >= 0) {
                    (void)::dup2(devnull, STDIN_FILENO);
                    (void)::dup2(devnull, STDOUT_FILENO);
                    (void)::dup2(devnull, STDERR_FILENO);
                    if (devnull > 2) ::close(devnull);
                }
                ::execlp("xdg-open", "xdg-open", url.c_str(), static_cast<char*>(nullptr));
                ::execlp("sensible-browser", "sensible-browser", url.c_str(), static_cast<char*>(nullptr));
                ::_exit(127);
            }
            ::_exit(0);
        } else if (p1 > 0) {
            (void)::waitpid(p1, nullptr, 0);
        }
#endif
    }

    g_serve_stop_requested.store(false, std::memory_order_relaxed);
#ifndef _WIN32
    g_serve_listen_fd.store(srv, std::memory_order_relaxed);
    std::signal(SIGPIPE, SIG_IGN);
    std::signal(SIGINT, handle_serve_signal);
    std::signal(SIGTERM, handle_serve_signal);
#endif

    while (!g_serve_stop_requested.load(std::memory_order_relaxed)) {
        sockaddr_in cli{};
        socklen_t clilen = sizeof(cli);
        SockFd cfd = ::accept(srv, reinterpret_cast<sockaddr*>(&cli), &clilen);
        if (cfd == kInvalidSock) {
            if (g_serve_stop_requested.load(std::memory_order_relaxed)) break;
            continue;
        }
        int prev = rt.active_conns.fetch_add(1, std::memory_order_relaxed);
        if (prev >= server_limits::kMaxConcurrentConns) {
            rt.active_conns.fetch_sub(1, std::memory_order_relaxed);
            const std::string body = "{\"error\":\"server busy\"}";
            send_http_response(cfd, 503, "Service Unavailable", "application/json", body.data(), body.size());
            close_sock(cfd);
            continue;
        }
        int nd = 1;
        setsockopt(cfd, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nd), sizeof(nd));
        // WorkerTracker takes ownership of `cfd` on success and unregisters BEFORE closing (P0-3).
        if (!rt.worker_tracker.spawn(cfd, [&rt](SockFd s) { handle_http_client(s, &rt); })) {
            rt.active_conns.fetch_sub(1, std::memory_order_relaxed);
            close_sock(cfd);
        }
    }

#ifndef _WIN32
    g_serve_listen_fd.store(-1, std::memory_order_relaxed);
#endif
    rt.cancel_flag.store(true, std::memory_order_relaxed);
    rt.gen_gate.shutdown_all();
    close_sock(srv);
    srv = kInvalidSock;
    rt.worker_tracker.shutdown_and_join_all();
    cf_tunnel.stop();
    rt.tunnel = nullptr;
#ifdef _WIN32
    WSACleanup();
#endif
    return 0;
}

} // namespace say_a::fitq2
