// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
// FIFO execution gate, worker lifecycle tracker, and Cloudflare Quick Tunnel process manager.

#include "server_internal.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <regex>

#ifdef _WIN32
#include <windows.h>
#else
#include <cerrno>
#include <csignal>
#include <sys/stat.h>
#include <unistd.h>
extern char** environ;
#ifdef __linux__
#include <sys/prctl.h>
#endif
#endif

namespace say_a::fitq2::server_internal {

// ---------------------------------------------------------------------------
// FifoGenGate (strict FIFO, unconditional capacity bound, disconnect-aware)
// ---------------------------------------------------------------------------

void FifoGenGate::Lease::release() noexcept {
    if (gate && status == Status::Acquired) {
        std::lock_guard<std::mutex> lk(gate->mu);
        gate->busy = false;
        gate->cv.notify_all();
        gate = nullptr;
        status = Status::Shutdown;
    }
}

FifoGenGate::Lease FifoGenGate::acquire(std::chrono::seconds max_wait, SockFd client_fd) {
    const auto t0 = Clock::now();
    const auto deadline = t0 + max_wait;
    Lease out;
    std::unique_lock<std::mutex> lk(mu);
    if (shutdown) {
        out.status = Status::Shutdown;
        return out;
    }
    if (static_cast<int>(queue.size()) >= kMaxWaiting) {
        out.status = Status::QueueFull;
        return out;
    }
    const uint64_t my_ticket = next_ticket++;
    queue.push_back(my_ticket);

    bool disconnected = false;
    while (!shutdown && !(!busy && !queue.empty() && queue.front() == my_ticket)) {
        const auto now = Clock::now();
        if (now >= deadline) break;
        if (client_fd != kInvalidSock && is_socket_disconnected(client_fd)) {
            disconnected = true;
            break;
        }
        const auto step = std::min(deadline, now + std::chrono::milliseconds(250));
        cv.wait_until(lk, step, [&]() {
            return shutdown || (!busy && !queue.empty() && queue.front() == my_ticket);
        });
    }

    out.wait_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
    if (!shutdown && !disconnected && !busy && !queue.empty() && queue.front() == my_ticket) {
        queue.pop_front();
        busy = true;
        out.gate = this;
        out.status = Status::Acquired;
        return out;
    }

    auto it = std::find(queue.begin(), queue.end(), my_ticket);
    if (it != queue.end()) queue.erase(it);
    if (!busy && !queue.empty()) cv.notify_all();
    out.status = shutdown ? Status::Shutdown : (disconnected ? Status::Disconnected : Status::Timeout);
    return out;
}

int FifoGenGate::queued_count() {
    std::lock_guard<std::mutex> lk(mu);
    return static_cast<int>(queue.size());
}

void FifoGenGate::shutdown_all() {
    std::lock_guard<std::mutex> lk(mu);
    shutdown = true;
    cv.notify_all();
}

// ---------------------------------------------------------------------------
// WorkerTracker (owns socket lifetime: unregister BEFORE close_sock, P0-3)
// ---------------------------------------------------------------------------

void WorkerTracker::reap_finished_locked() {
    std::vector<std::thread> to_join;
    auto it = workers.begin();
    while (it != workers.end()) {
        if (it->done && it->done->load(std::memory_order_acquire)) {
            if (it->th.joinable()) to_join.push_back(std::move(it->th));
            it = workers.erase(it);
        } else {
            ++it;
        }
    }
    for (auto& t : to_join) {
        if (t.joinable()) t.join();
    }
}

bool WorkerTracker::spawn(SockFd fd, std::function<void(SockFd)> fn) {
    std::lock_guard<std::mutex> lk(mu);
    reap_finished_locked();
    if (stopping) return false;
    try {
        workers.reserve(workers.size() + 1);
        auto done = std::make_shared<std::atomic<bool>>(false);
        active_fds.insert(fd);
        try {
            std::thread th([this, fd, done, f = std::move(fn)]() mutable {
                try {
                    f(fd);
                } catch (...) {
                }
                unregister_fd(fd);
                close_sock(fd);
                done->store(true, std::memory_order_release);
            });
            workers.push_back(Entry{std::move(th), std::move(done)});
            return true;
        } catch (...) {
            active_fds.erase(fd);
            return false;
        }
    } catch (...) {
        return false;
    }
}

void WorkerTracker::unregister_fd(SockFd fd) {
    std::lock_guard<std::mutex> lk(mu);
    active_fds.erase(fd);
}

void WorkerTracker::shutdown_and_join_all() {
    std::vector<Entry> all_workers;
    {
        std::lock_guard<std::mutex> lk(mu);
        stopping = true;
        for (SockFd fd : active_fds) {
            shutdown_sock(fd);
        }
        all_workers.swap(workers);
    }
    for (auto& e : all_workers) {
        if (e.th.joinable()) e.th.join();
    }
}

// ---------------------------------------------------------------------------
// CloudflareTunnelHandle (shared log parser, P1-14 race-free shutdown, P1-15 edge+DNS active gate)
// ---------------------------------------------------------------------------

void CloudflareTunnelHandle::process_log_buffer(std::string& acc, bool& announced) {
    static const std::regex kUrlRe("https://[a-z0-9-]+\\.trycloudflare\\.com", std::regex::icase);
    if (!announced) {
        std::smatch m;
        if (std::regex_search(acc, m, kUrlRe)) {
            announced = true;
            const std::string found_url = m.str(0);
            {
                std::lock_guard<std::mutex> lk(mu);
                public_url = found_url;
                if (status == "starting") status = "propagating";
                start_dns_prober_locked(found_url);
            }
            std::cout << "\n[Say-A] Public Cloudflare Quick Tunnel URL: " << found_url << "\n"
                      << "[Say-A] API Docs: " << found_url << "/docs\n" << std::flush;
        }
    }
    if (acc.find("Registered tunnel connection") != std::string::npos) {
        std::lock_guard<std::mutex> lk(mu);
        if (!edge_registered) {
            edge_registered = true;
            probe_cv.notify_all();
        }
    }
    if (acc.size() > 8192) acc.erase(0, 4096);
}

void CloudflareTunnelHandle::start_dns_prober_locked(const std::string& url) {
    if (prober.joinable()) return;
    std::string host = url;
    if (host.rfind("https://", 0) == 0) host = host.substr(8);
    else if (host.rfind("http://", 0) == 0) host = host.substr(7);
    auto sl = host.find('/');
    if (sl != std::string::npos) host.resize(sl);
    if (host.empty()) return;

    prober = std::thread([this, host, url]() {
        // Wait briefly for Cloudflare edge registration & avoid poisoning negative DNS caches on ms 0.
        {
            std::unique_lock<std::mutex> lk(mu);
            probe_cv.wait_for(lk, std::chrono::seconds(4), [&]() {
                return stop_requested || status == "error";
            });
            if (stop_requested || status == "error") return;
        }
        bool dns_ok = false;
        while (true) {
            if (!dns_ok) {
                addrinfo hints{};
                hints.ai_family = AF_UNSPEC;
                hints.ai_socktype = SOCK_STREAM;
                addrinfo* res = nullptr;
                const int rc = ::getaddrinfo(host.c_str(), "443", &hints, &res);
                if (rc == 0 && res != nullptr) {
                    ::freeaddrinfo(res);
                    dns_ok = true;
                } else if (res) {
                    ::freeaddrinfo(res);
                }
            }
            {
                std::unique_lock<std::mutex> lk(mu);
                if (stop_requested || status == "error") return;
                // Require BOTH DNS resolution AND edge tunnel connection registration (P1-15).
                if (dns_ok && edge_registered) {
                    status = "active";
                    lk.unlock();
                    std::cout << "[Say-A] Cloudflare Quick Tunnel LIVE (edge + DNS ready): " << url << "\n" << std::flush;
                    return;
                }
                probe_cv.wait_for(lk, std::chrono::seconds(5), [&]() {
                    return stop_requested || status == "error" || (dns_ok && edge_registered);
                });
                if (stop_requested || status == "error") return;
            }
        }
    });
}

#ifndef _WIN32
static bool is_executable_available_posix(const std::string& bin_path) {
    if (bin_path.empty()) return false;
    if (bin_path.find('/') != std::string::npos) {
        return ::access(bin_path.c_str(), X_OK) == 0;
    }
    const char* path_env = std::getenv("PATH");
    if (!path_env || !path_env[0]) return false;
    std::string path_str(path_env);
    size_t pos = 0;
    while (pos <= path_str.size()) {
        size_t col = path_str.find(':', pos);
        if (col == std::string::npos) col = path_str.size();
        std::string dir = path_str.substr(pos, col - pos);
        if (dir.empty()) dir = ".";
        std::string cand = dir + "/" + bin_path;
        if (::access(cand.c_str(), X_OK) == 0) return true;
        if (col == path_str.size()) break;
        pos = col + 1;
    }
    return false;
}
#endif

bool CloudflareTunnelHandle::start(const std::string& bin_path, int port) {
    std::lock_guard<std::mutex> life_lk(lifecycle_mu);
    // Cleanly stop any prior tunnel instance before starting a fresh one.
    {
        std::lock_guard<std::mutex> lk(mu);
        stop_requested = true;
    }
    probe_cv.notify_all();
#ifdef _WIN32
    if (h_proc) {
        TerminateProcess(static_cast<HANDLE>(h_proc), 0);
        WaitForSingleObject(static_cast<HANDLE>(h_proc), 2000);
        CloseHandle(static_cast<HANDLE>(h_proc));
        h_proc = nullptr;
    }
    if (watcher.joinable()) watcher.join();
    if (prober.joinable()) prober.join();
    if (h_read) {
        CloseHandle(static_cast<HANDLE>(h_read));
        h_read = nullptr;
    }
#else
    if (pid > 0) {
        ::kill(pid, SIGTERM);
        int st = 0;
        bool reaped = false;
        for (int i = 0; i < 30; ++i) {
            pid_t r = ::waitpid(pid, &st, WNOHANG);
            if (r == pid || (r < 0 && errno == ECHILD)) { reaped = true; break; }
            if (r < 0 && errno == EINTR) { --i; continue; }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!reaped) {
            ::kill(pid, SIGKILL);
            while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        }
        pid = -1;
    }
    if (watcher.joinable()) watcher.join();
    if (prober.joinable()) prober.join();
    if (read_fd >= 0) {
        ::close(read_fd);
        read_fd = -1;
    }
#endif

    if (!is_safe_executable_path(bin_path)) {
        std::lock_guard<std::mutex> lk(mu);
        enabled = false;
        status = "error";
        error_msg = "Invalid cloudflared binary path";
        return false;
    }

#ifndef _WIN32
    if (!is_executable_available_posix(bin_path)) {
        std::lock_guard<std::mutex> lk(mu);
        enabled = false;
        status = "error";
        error_msg = "cloudflared not found (install cloudflared or pass --cloudflared-bin)";
        std::cerr << "[Cloudflare] " << error_msg << "\n";
        return false;
    }
#endif

    {
        std::lock_guard<std::mutex> lk(mu);
        enabled = true;
        stop_requested = false;
        edge_registered = false;
        public_url.clear();
        error_msg.clear();
        status = "starting";
    }
    const std::string target = "http://127.0.0.1:" + std::to_string(port);
#ifdef _WIN32
    auto utf8_to_wide = [](const std::string& s) -> std::wstring {
        if (s.empty()) return {};
        const int need = MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), nullptr, 0);
        if (need <= 0) return {};
        std::wstring out(static_cast<size_t>(need), L'\0');
        MultiByteToWideChar(CP_UTF8, 0, s.data(), static_cast<int>(s.size()), out.data(), need);
        return out;
    };
    auto resolve_win32_exe = [&](const std::string& raw_bin) -> std::wstring {
        const std::wstring wbin = utf8_to_wide(raw_bin);
        if (wbin.empty()) return {};
        const bool has_sep = (wbin.find(L'\\') != std::wstring::npos) ||
                             (wbin.find(L'/') != std::wstring::npos) ||
                             (wbin.find(L':') != std::wstring::npos);
        if (has_sep) {
            DWORD full_n = GetFullPathNameW(wbin.c_str(), 0, nullptr, nullptr);
            if (full_n == 0) return {};
            std::wstring full(full_n, L'\0');
            DWORD got = GetFullPathNameW(wbin.c_str(), full_n, full.data(), nullptr);
            if (got == 0 || got >= full_n) return {};
            full.resize(got);
            const DWORD attrs = GetFileAttributesW(full.c_str());
            if (attrs == INVALID_FILE_ATTRIBUTES || (attrs & FILE_ATTRIBUTE_DIRECTORY)) return {};
            return full;
        }
        // Strictly search PATH only (never CWD or application directory) to prevent DLL/EXE hijacking (P1-6).
        const DWORD path_n = GetEnvironmentVariableW(L"PATH", nullptr, 0);
        if (path_n == 0) return {};
        std::wstring env_path(path_n, L'\0');
        const DWORD got_p = GetEnvironmentVariableW(L"PATH", env_path.data(), path_n);
        if (got_p == 0 || got_p >= path_n) return {};
        env_path.resize(got_p);
        const DWORD found_n = SearchPathW(env_path.c_str(), wbin.c_str(), L".exe", 0, nullptr, nullptr);
        if (found_n == 0) return {};
        std::wstring resolved(found_n, L'\0');
        const DWORD got_f = SearchPathW(env_path.c_str(), wbin.c_str(), L".exe", found_n, resolved.data(), nullptr);
        if (got_f == 0 || got_f >= found_n) return {};
        resolved.resize(got_f);
        return resolved;
    };

    const std::wstring resolved_exe = resolve_win32_exe(bin_path);
    if (resolved_exe.empty()) {
        std::lock_guard<std::mutex> lk(mu);
        enabled = false;
        status = "error";
        error_msg = "cloudflared not found in PATH (install: winget install Cloudflare.cloudflared)";
        std::cerr << "[Cloudflare] " << error_msg << "\n";
        return false;
    }

    SECURITY_ATTRIBUTES sa{};
    sa.nLength = sizeof(sa);
    sa.bInheritHandle = TRUE;
    HANDLE h_r = nullptr;
    HANDLE h_w = nullptr;
    if (!CreatePipe(&h_r, &h_w, &sa, 0)) {
        std::lock_guard<std::mutex> lk(mu);
        enabled = false;
        status = "error";
        error_msg = "CreatePipe failed";
        std::cerr << "[Cloudflare] CreatePipe failed\n";
        return false;
    }
    SetHandleInformation(h_r, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = h_w;
    si.hStdError = h_w;
    PROCESS_INFORMATION pi{};
    const std::wstring wtarget(target.begin(), target.end());
    std::wstring cmd = L"\"" + resolved_exe + L"\" tunnel --url " + wtarget + L" --protocol http2 --no-autoupdate";
    std::vector<wchar_t> cmd_buf(cmd.begin(), cmd.end());
    cmd_buf.push_back(L'\0');
    BOOL ok = CreateProcessW(resolved_exe.c_str(), cmd_buf.data(), nullptr, nullptr, TRUE, CREATE_NO_WINDOW, nullptr, nullptr, &si, &pi);
    CloseHandle(h_w);
    if (!ok) {
        CloseHandle(h_r);
        {
            std::lock_guard<std::mutex> lk(mu);
            enabled = false;
            status = "error";
            error_msg = "cloudflared failed to launch (install: winget install Cloudflare.cloudflared)";
        }
        std::cerr << "[Cloudflare] Failed to launch '" << bin_path << "' (install: winget install Cloudflare.cloudflared)\n";
        return false;
    }
    CloseHandle(pi.hThread);
    h_proc = pi.hProcess;
    h_read = h_r;
    // Pass owned read handle by value; stop() terminates child & joins watcher BEFORE closing h_read (P1-14).
    watcher = std::thread([this, local_h_read = h_r]() {
        char buf[1024];
        std::string acc;
        DWORD n = 0;
        bool announced = false;
        while (ReadFile(local_h_read, buf, sizeof(buf) - 1, &n, nullptr) && n > 0) {
            acc.append(buf, n);
            process_log_buffer(acc, announced);
        }
        std::lock_guard<std::mutex> lk(mu);
        if (!stop_requested) {
            status = "error";
            if (error_msg.empty()) error_msg = "cloudflared process exited unexpectedly";
            probe_cv.notify_all();
        }
    });
    return true;
#else
    // Resolve executable path BEFORE forking so child uses async-signal-safe execve() (P1-05).
    auto resolve_exec_path = [](const std::string& bin) -> std::string {
        if (bin.empty()) return "";
        auto is_exec_file = [](const std::string& p) -> bool {
            struct stat st{};
            return ::stat(p.c_str(), &st) == 0 && S_ISREG(st.st_mode) && ::access(p.c_str(), X_OK) == 0;
        };
        if (bin.find('/') != std::string::npos) {
            return is_exec_file(bin) ? bin : std::string();
        }
        const char* env_path = std::getenv("PATH");
        if (!env_path) return "";
        const std::string path_s(env_path);
        size_t pos = 0;
        while (pos <= path_s.size()) {
            size_t col = path_s.find(':', pos);
            if (col == std::string::npos) col = path_s.size();
            const std::string dir = (col == pos) ? "." : path_s.substr(pos, col - pos);
            const std::string cand = dir + "/" + bin;
            if (is_exec_file(cand)) return cand;
            if (col == path_s.size()) break;
            pos = col + 1;
        }
        return "";
    };
    const std::string resolved_bin = resolve_exec_path(bin_path);
    if (resolved_bin.empty()) {
        std::lock_guard<std::mutex> lk(mu);
        enabled = false;
        status = "error";
        error_msg = "cloudflared executable not found: " + bin_path;
        std::cerr << "[Cloudflare] " << error_msg << "\n";
        return false;
    }

    int pipefd[2];
    if (::pipe(pipefd) != 0) {
        std::lock_guard<std::mutex> lk(mu);
        enabled = false;
        status = "error";
        error_msg = "pipe() failed";
        std::cerr << "[Cloudflare] pipe() failed\n";
        return false;
    }

    // Fork INSIDE the long-lived watcher thread so Linux PR_SET_PDEATHSIG binds to
    // the watcher thread (alive for the entire tunnel lifetime) instead of an ephemeral
    // HTTP request worker thread that exits immediately after returning 200 OK!
    struct SpawnSync {
        std::mutex m;
        std::condition_variable cv;
        bool done = false;
        pid_t child_pid = -1;
    };
    auto sync = std::make_shared<SpawnSync>();
    const int rfd = pipefd[0];
    const int wfd = pipefd[1];

    watcher = std::thread([this, sync, rfd, wfd, bin_copy = resolved_bin, target_copy = target]() {
        // Prepare execve argv strictly BEFORE fork() (async-signal-safe child)
        std::string arg_tunnel = "tunnel";
        std::string arg_url_flag = "--url";
        std::string arg_url_val = target_copy;
        std::string arg_proto_flag = "--protocol";
        std::string arg_proto_val = "http2";
        std::string arg_no_upd = "--no-autoupdate";
        std::string arg0 = bin_copy;
        char* argv_exec[] = {
            arg0.data(),
            arg_tunnel.data(),
            arg_url_flag.data(),
            arg_url_val.data(),
            arg_proto_flag.data(),
            arg_proto_val.data(),
            arg_no_upd.data(),
            nullptr
        };
        char** envp = environ;

        const pid_t parent_pid = ::getpid();
        pid_t child = ::fork();
        if (child == 0) {
#ifdef __linux__
            if (::prctl(PR_SET_PDEATHSIG, SIGTERM) != 0) ::_exit(126);
            if (::getppid() != parent_pid) ::_exit(126);
#else
            (void)parent_pid;
#endif
            ::close(rfd);
            if (::dup2(wfd, STDOUT_FILENO) < 0 || ::dup2(wfd, STDERR_FILENO) < 0) ::_exit(126);
            ::close(wfd);
            for (int cfd = 3; cfd < 256; ++cfd) ::close(cfd);
            ::execve(arg0.c_str(), argv_exec, envp);
            ::_exit(127);
        }
        ::close(wfd);
        {
            std::lock_guard<std::mutex> slk(sync->m);
            sync->child_pid = child;
            sync->done = true;
        }
        sync->cv.notify_one();
        if (child < 0) return;

        char buf[1024];
        std::string acc;
        bool announced = false;
        while (true) {
            const ssize_t n = ::read(rfd, buf, sizeof(buf));
            if (n > 0) {
                acc.append(buf, static_cast<size_t>(n));
                process_log_buffer(acc, announced);
            } else if (n < 0 && errno == EINTR) {
                continue;
            } else {
                break;
            }
        }
        std::lock_guard<std::mutex> lk(mu);
        if (!stop_requested) {
            status = "error";
            if (error_msg.empty()) error_msg = "cloudflared process exited unexpectedly";
            probe_cv.notify_all();
        }
    });

    {
        std::unique_lock<std::mutex> slk(sync->m);
        sync->cv.wait(slk, [&]() { return sync->done; });
    }
    if (sync->child_pid < 0) {
        if (watcher.joinable()) watcher.join();
        ::close(rfd);
        std::lock_guard<std::mutex> lk(mu);
        enabled = false;
        status = "error";
        error_msg = "fork() failed";
        std::cerr << "[Cloudflare] fork() failed\n";
        return false;
    }
    pid = sync->child_pid;
    read_fd = rfd;
    return true;
#endif
}

void CloudflareTunnelHandle::stop() {
    std::lock_guard<std::mutex> life_lk(lifecycle_mu);
    {
        std::lock_guard<std::mutex> lk(mu);
        stop_requested = true;
    }
    probe_cv.notify_all();
#ifdef _WIN32
    // Terminate child first so its pipe write-end closes and unblocks ReadFile cleanly, then join BEFORE closing h_read (P1-14).
    if (h_proc) {
        TerminateProcess(static_cast<HANDLE>(h_proc), 0);
        WaitForSingleObject(static_cast<HANDLE>(h_proc), 2000);
        CloseHandle(static_cast<HANDLE>(h_proc));
        h_proc = nullptr;
    }
    if (watcher.joinable()) watcher.join();
    if (prober.joinable()) prober.join();
    if (h_read) {
        CloseHandle(static_cast<HANDLE>(h_read));
        h_read = nullptr;
    }
#else
    if (pid > 0) {
        ::kill(pid, SIGTERM);
        int st = 0;
        bool reaped = false;
        for (int i = 0; i < 30; ++i) {
            pid_t r = ::waitpid(pid, &st, WNOHANG);
            if (r == pid || (r < 0 && errno == ECHILD)) { reaped = true; break; }
            if (r < 0 && errno == EINTR) { --i; continue; }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        if (!reaped) {
            ::kill(pid, SIGKILL);
            while (::waitpid(pid, &st, 0) < 0 && errno == EINTR) {}
        }
        pid = -1;
    }
    if (watcher.joinable()) watcher.join();
    if (prober.joinable()) prober.join();
    if (read_fd >= 0) {
        ::close(read_fd);
        read_fd = -1;
    }
#endif
    {
        std::lock_guard<std::mutex> lk(mu);
        enabled = false;
        edge_registered = false;
        public_url.clear();
        error_msg.clear();
        status = "off";
    }
}

TunnelSnapshot CloudflareTunnelHandle::get_snapshot() {
    std::lock_guard<std::mutex> lk(mu);
    return TunnelSnapshot{enabled, public_url, status, error_msg};
}

CloudflareTunnelHandle::~CloudflareTunnelHandle() {
    stop();
}

} // namespace say_a::fitq2::server_internal
