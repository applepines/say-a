// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
#pragma once

#include "say_a/server.h"
#include "server_limits.h"

#include "say_a/config.h"
#include "say_a/cuda_utils.h"
#include "say_a/engine.h"
#include "say_a/prompt.h"
#include "say_a/tokenizer.h"
#include "say_a/wav.h"

#include <yyjson.h>

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <filesystem>
#include <functional>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <winsock2.h>
#include <ws2tcpip.h>
using SockFd = SOCKET;
constexpr SockFd kInvalidSock = INVALID_SOCKET;
static inline void close_sock(SockFd s) noexcept { if (s != INVALID_SOCKET) closesocket(s); }
static inline void shutdown_sock(SockFd s) noexcept { if (s != INVALID_SOCKET) ::shutdown(s, SD_BOTH); }
#else
#include <arpa/inet.h>
#include <netdb.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <poll.h>
#include <sys/socket.h>
#include <sys/time.h>
#include <sys/wait.h>
#include <unistd.h>
using SockFd = int;
constexpr SockFd kInvalidSock = -1;
static inline void close_sock(SockFd s) noexcept { if (s >= 0) ::close(s); }
static inline void shutdown_sock(SockFd s) noexcept { if (s >= 0) ::shutdown(s, SHUT_RDWR); }
#endif

namespace say_a::fitq2::server_internal {

using Clock = std::chrono::steady_clock;

// ---------------------------------------------------------------------------
// Core HTTP & request types
// ---------------------------------------------------------------------------

struct HttpRequest {
    std::string method;
    std::string path;
    std::string query;
    std::unordered_map<std::string, std::string> headers;
    std::string body;
    bool is_loopback = false;
    bool authenticated = false;
    uint64_t auth_generation = 0;
};

struct HttpBodyState {
    std::string pending;
    size_t content_length = 0;
    bool has_content_length = false;
    bool is_chunked = false;
    bool expect_100 = false;
    bool body_too_large = false;
    Clock::time_point deadline{};
};

struct RefPreset {
    std::string name;
    std::filesystem::path path;
    std::string transcript;
};

struct ModelCatalogEntry {
    std::string id;
    std::string dir_name;
    std::filesystem::path path;
};

struct RefInputSpec {
    std::string preset;
    std::string pcm16_b64;
    std::string wav_b64;
    std::string text;
    double start_sec = 0.0;
    double end_sec = 0.0;
    int speaker_id = -1;
    bool no_preset_transcript = false;
};

struct SamplingOptions {
    float temperature = server_limits::kDefaultTemperature;
    int top_k = server_limits::kDefaultTopK;
    float top_p = server_limits::kDefaultTopP;
    int64_t seed_raw = server_limits::kDefaultSeed;
    int max_frames = server_limits::kDefaultMaxFrames;
};

struct SynthesisSpec {
    std::string req_model;
    std::string text;
    std::string format = "wav";
    std::vector<RefInputSpec> refs;
    SamplingOptions sampling;
};

struct BatchItemSpec {
    std::string text;
    SamplingOptions sampling;
    bool has_custom_refs = false;
    std::vector<RefInputSpec> refs;
};

struct BatchSpec {
    std::string req_model;
    std::string format = "wav";
    std::vector<RefInputSpec> shared_refs;
    std::vector<BatchItemSpec> items;
};

struct SynthesisBudget {
    size_t max_pcm_bytes = server_limits::kMaxSingleAudioBytes;
    size_t max_takes = server_limits::kMaxTakesPerRequest;
    int max_frames = server_limits::kMaxTotalFramesPerRequest;
};

struct SynthesisOutcome {
    std::vector<int16_t> pcm16;
    double audio_sec = 0.0;
    double decode_rtx = 0.0;
    double prefill_ms = 0.0;
    double decode_ms = 0.0;
    int32_t seed = 42;
    size_t num_takes = 0;
    size_t planned_takes = 0;
    size_t completed_takes = 0;
    size_t empty_takes = 0;
    int num_frames = 0;
    int sem_frames = 0;
    bool hit_eos = false;
    bool used_cuda_graph = false;
    bool cancelled = false;
};

// Thread-safe snapshot read by /api/info and /health without lock-free DAC access (P0-06).
struct RuntimeInfoSnapshot {
    std::string model;
    std::string dtype = "BF16";
    std::string plan;
    std::string dac;
    int max_seq_len = 2048;
    bool loaded = false;
    uint64_t vram_cap_mib = 0;         // 0 = Auto (unlimited / automatic)
    uint64_t vram_min_mib = 1024;      // Minimum feasible VRAM cap for active checkpoint (MiB)
    uint64_t vram_full_mib = 0;        // 100%-resident VRAM requirement for active checkpoint (MiB)
    uint64_t vram_est_mib = 0;         // Current plan's estimated peak VRAM including GPU DAC (MiB)
    int resident_moe_layers = 0;
    int total_moe_layers = 0;
    int offloaded_tower_layers = 0;
    int total_tower_layers = 0;
    int offloaded_core_layers = 0;
};

// Strict FIFO bounded execution gate with disconnect-aware waiting and clean shutdown.
struct FifoGenGate {
    static constexpr int kMaxWaiting = server_limits::kMaxWaitingRequests;

    enum class Status { Acquired, QueueFull, Timeout, Disconnected, Shutdown };

    struct Lease {
        FifoGenGate* gate = nullptr;
        Status status = Status::QueueFull;
        double wait_ms = 0.0;

        Lease() = default;
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& o) noexcept : gate(o.gate), status(o.status), wait_ms(o.wait_ms) {
            o.gate = nullptr;
            o.status = Status::Shutdown;
        }
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                release();
                gate = o.gate;
                status = o.status;
                wait_ms = o.wait_ms;
                o.gate = nullptr;
                o.status = Status::Shutdown;
            }
            return *this;
        }
        ~Lease() { release(); }

        bool acquired() const noexcept { return status == Status::Acquired; }
        void release() noexcept;
    };

    std::mutex mu;
    std::condition_variable cv;
    std::deque<uint64_t> queue;
    uint64_t next_ticket = 1;
    bool busy = false;
    bool shutdown = false;

    Lease acquire(std::chrono::seconds max_wait, SockFd client_fd = kInvalidSock);
    int queued_count();
    void shutdown_all();
};

// Owns every client worker thread AND socket lifetime: unregisters FD BEFORE close_sock (P0-3).
struct WorkerTracker {
    struct Entry {
        std::thread th;
        std::shared_ptr<std::atomic<bool>> done;
    };

    std::mutex mu;
    std::unordered_set<SockFd> active_fds;
    std::vector<Entry> workers;
    bool stopping = false;

    // Takes ownership of `fd` when returning true (closes `fd` after unregistering on exit).
    // On false return, caller still owns `fd`.
    bool spawn(SockFd fd, std::function<void(SockFd)> fn);
    void unregister_fd(SockFd fd);
    void reap_finished_locked();
    void shutdown_and_join_all();
};

struct TunnelSnapshot {
    bool enabled = false;
    std::string url;
    std::string status = "off"; // off | starting | propagating | active | error
    std::string error;
};

struct CloudflareTunnelHandle {
#ifdef _WIN32
    void* h_proc = nullptr;
    void* h_read = nullptr;
#else
    pid_t pid = -1;
    int read_fd = -1;
#endif
    std::thread watcher;
    std::thread prober;
    std::mutex lifecycle_mu;
    std::mutex mu;
    std::condition_variable probe_cv;
    bool enabled = false;
    bool stop_requested = false;
    bool edge_registered = false;
    std::string public_url;
    std::string status = "off";
    std::string error_msg;

    bool start(const std::string& bin_path, int port);
    void stop();
    void process_log_buffer(std::string& acc, bool& announced);
    void start_dns_prober_locked(const std::string& url);
    TunnelSnapshot get_snapshot();
    ~CloudflareTunnelHandle();
};

struct IpAllowRule {
    bool is_v6 = false;
    uint8_t addr[16]{};
    int prefix_len = 32;
    std::string raw;
};

struct ServerRuntime {
    ServeOptions opts;
    mutable std::mutex auth_mutex;
    std::mutex tunnel_tx_mutex;
    std::mutex catalog_mutex;
    std::string runtime_api_key;
    std::string session_token;
    bool api_key_auto_generated = false;
    std::atomic<uint64_t> auth_generation{0};
    std::atomic<bool> tunnel_active_flag{false};
    mutable std::mutex ip_allowlist_mutex;
    bool ip_whitelist_enabled = false;
    std::vector<IpAllowRule> ip_allowlist;
    std::vector<IpAllowRule> server_self_ip_rules;
    std::vector<std::string> server_self_ip_display;
    std::unordered_set<std::string> local_bind_ips;
    CloudflareTunnelHandle* tunnel = nullptr;
    std::vector<GpuInfo> gpus;
    std::string gpu_name;
    int device_idx = 0;
    std::filesystem::path active_ckpt_dir;
    std::vector<ModelCatalogEntry> models;
    size_t active_model_idx = 0;
    RuntimeInfoSnapshot info;
    Drama3Config cfg;
    Qwen3Tokenizer tok;
    std::shared_ptr<Drama3Model> model;
    std::unique_ptr<Drama3Engine> engine;
    Drama3Codec enc_codec;
    Drama3Codec dec_codec;
    std::vector<RefPreset> refs;
    std::mutex info_mutex;
    mutable std::mutex cancel_mutex;
    FifoGenGate gen_gate;
    WorkerTracker worker_tracker;
    std::atomic<bool> cancel_flag{false};
    uint64_t active_req_id = 0;
    uint64_t cancelled_req_id = 0;
    std::atomic<uint64_t> next_req_id{1};
    std::atomic<int> active_conns{0};
    std::unordered_map<uint64_t, EncodedCodes> ref_cache;
    std::deque<uint64_t> ref_cache_order;
    std::atomic<size_t> ref_cache_bytes_atomic_{0};
    std::atomic<size_t> ref_cache_entries_atomic_{0};

    EncodedCodes get_or_encode_ref(const std::vector<float>& pcm);
    // Must be called while holding gen_gate (serializes engine & ref_cache access).
    size_t clear_all_caches_locked() noexcept;
};

// ---------------------------------------------------------------------------
// server_assets.cpp (Build-time embedded HTML & generated OpenAPI 3.0.3 JSON)
// ---------------------------------------------------------------------------
const std::string& get_studio_html();
const std::string& get_api_docs_html();
const std::string& get_openapi_json();

// ---------------------------------------------------------------------------
// server_http.cpp (HTTP/1.1 framing, auth-before-body, security, queue, tunnel)
// ---------------------------------------------------------------------------
bool set_socket_timeouts(SockFd fd, int recv_sec, int send_sec) noexcept;
bool is_socket_disconnected(SockFd fd) noexcept;
bool is_ipv4_loopback(const std::string& host) noexcept;
bool parse_strict_u64_dec(const std::string& s, size_t& out) noexcept;
bool parse_strict_u64_hex(const std::string& s, size_t& out) noexcept;
std::string to_lower_ascii(std::string s);
std::string trim_ascii(const std::string& s);
std::string sanitize_header_value(const std::string& in);
void log_http_event(
    const std::string& method,
    const std::string& path,
    int status_code,
    double elapsed_ms,
    const std::string& detail = ""
);
std::string json_escape(const std::string& in);
uint64_t fnv1a_64(const void* data, size_t len) noexcept;
bool send_all(SockFd fd, const void* data, size_t len);
bool send_chunk(SockFd fd, const void* data, size_t len);
bool send_stream_packet(SockFd fd, char tag, const void* payload, uint32_t len);
void send_http_response(
    SockFd fd,
    int code,
    const char* status_text,
    const char* content_type,
    const void* body,
    size_t body_len,
    const std::string& extra_headers = ""
);
void send_gate_error(SockFd fd, const FifoGenGate::Lease& lease, const HttpRequest* req = nullptr);
bool const_time_eq(const std::string& a, const std::string& b) noexcept;
std::string generate_session_token();
std::string generate_random_password(size_t len = 24);
bool check_http_auth(const std::string& api_key, const std::string& auth_hdr);
bool check_request_auth(const ServerRuntime* rt, const std::unordered_map<std::string, std::string>& headers);
bool check_request_auth_gen(
    const ServerRuntime* rt,
    const std::unordered_map<std::string, std::string>& headers,
    bool& out_authenticated,
    uint64_t& out_generation
);
bool has_active_api_key(const ServerRuntime* rt);
bool verify_login_password(const ServerRuntime* rt, const std::string& pw, std::string& out_session_token);
bool is_direct_loopback_request(SockFd fd, const std::unordered_map<std::string, std::string>& headers);
bool is_safe_executable_path(const std::string& bin_path) noexcept;
std::vector<IpAllowRule> parse_ip_allowlist(const std::vector<std::string>& entries);
std::vector<IpAllowRule> parse_ip_allowlist_lines(const std::string& newline_text);
std::string get_socket_peer_ip(SockFd fd);
std::string resolve_client_ip(
    SockFd fd,
    const std::unordered_map<std::string, std::string>& headers,
    bool trust_cf,
    bool trust_xff
);
bool is_ip_allowed(const std::vector<IpAllowRule>& rules, const std::string& ip);
bool is_loopback_ip_address(const std::string& ip);
const std::string& get_login_html();
bool check_same_origin(const ServerRuntime* rt, const std::unordered_map<std::string, std::string>& headers);
// Split header/body read so auth/CSRF/Content-Type run BEFORE accepting large bodies (P1-01).
bool read_http_headers(SockFd fd, HttpRequest& req, HttpBodyState& state);
bool read_http_body(SockFd fd, HttpRequest& req, HttpBodyState& state);
std::string url_decode(const std::string& in);
std::string query_param(const std::string& q, const std::string& key);

// ---------------------------------------------------------------------------
// server_media.cpp (Strict Base64, WAV, trim, containment, model catalog/switch)
// ---------------------------------------------------------------------------
bool base64_decode(const std::string& in, std::vector<uint8_t>& out, size_t max_decoded_bytes = 0);
std::string base64_encode(const void* data, size_t len);
std::vector<uint8_t> build_wav_bytes_pcm16(const std::vector<int16_t>& pcm16, int sample_rate);
bool is_path_within_root(const std::filesystem::path& candidate, const std::filesystem::path& root);
bool read_confined_regular_file(
    const std::filesystem::path& root_dir,
    const std::filesystem::path& target_path,
    size_t max_bytes,
    std::vector<uint8_t>& out,
    bool& out_too_large
);
std::string clean_model_display_name(const std::filesystem::path& ckpt_dir);
void validate_checkpoint_codec_compat(const Drama3Config& cfg);
void refresh_dac_snapshot(ServerRuntime* rt);
void reload_ref_encoder_for_current_vram(ServerRuntime* rt);
void apply_ref_trim_and_cap(std::vector<float>& pcm, double start_sec, double end_sec);
std::vector<ReferenceTurn> encode_ref_inputs(
    const std::vector<RefInputSpec>& specs,
    ServerRuntime* rt,
    const ScriptPlan* plan = nullptr,
    uint64_t req_id = 0,
    SockFd fd = kInvalidSock,
    bool* out_cancelled = nullptr
);
void discover_model_catalog(ServerRuntime* rt);
bool is_generic_model_alias(const std::string& requested_raw);
int resolve_model_entry(
    ServerRuntime* rt,
    const std::string& requested_raw,
    ModelCatalogEntry& out_entry,
    std::string& err_out,
    bool* out_used_generic_alias = nullptr
);
std::string build_available_models_json(ServerRuntime* rt);
uint64_t estimated_dac_decoder_vram_bytes(bool dac_fp32) noexcept;
void publish_plan_info_locked(ServerRuntime* rt, const std::string& model_id = "");
PlanRequest build_runtime_plan_req(ServerRuntime* rt);
bool load_or_switch_model_locked(ServerRuntime* rt, const ModelCatalogEntry& target);
bool switch_gpu_device_locked(ServerRuntime* rt, int target_dev);
bool update_vram_cap_and_reload_locked(
    ServerRuntime* rt,
    uint64_t target_vram_cap_bytes,
    bool force_reload = true
);
bool parse_vram_cap_request_mib(
    yyjson_val* root,
    uint64_t& out_cap_mib,
    bool& out_reload,
    std::string& err_out
);

// ---------------------------------------------------------------------------
// server_request.cpp (Shared JSON parsing & validation across all endpoints)
// ---------------------------------------------------------------------------
std::string json_get_str(yyjson_val* obj, const char* key);
double json_get_num(yyjson_val* obj, const char* key, double def = 0.0);
int64_t parse_seed_json(yyjson_val* obj, const char* key, int64_t def = server_limits::kDefaultSeed);
std::vector<RefInputSpec> parse_ref_inputs(yyjson_val* root);
SamplingOptions parse_sampling_options(yyjson_val* obj, const SamplingOptions& defaults = SamplingOptions{});
SynthesisSpec parse_synthesis_spec(const HttpRequest& req, bool allow_openai_fields);
BatchSpec parse_batch_spec(const HttpRequest& req);

// ---------------------------------------------------------------------------
// server_synthesis.cpp (Shared synthesis, admission, and dialogue helpers)
// ---------------------------------------------------------------------------
inline constexpr int kInterTurnPauseSamples = 7938; // ~180 ms natural dialogue gap @ 44.1 kHz
inline constexpr int kTurnEdgeFadeSamples = 220;    // ~5 ms click-free edge ramp @ 44.1 kHz

inline bool is_request_cancelled(const ServerRuntime* rt, uint64_t req_id) noexcept {
    if (!rt) return false;
    if (rt->cancel_flag.load(std::memory_order_relaxed)) return true;
    if (req_id == 0) return false;
    std::lock_guard<std::mutex> lk(rt->cancel_mutex);
    return rt->cancelled_req_id == req_id;
}

inline bool request_cancel_if_active(ServerRuntime* rt, uint64_t target_req_id) noexcept {
    if (!rt || target_req_id == 0) return false;
    std::lock_guard<std::mutex> lk(rt->cancel_mutex);
    if (rt->active_req_id == target_req_id) {
        rt->cancelled_req_id = target_req_id;
        return true;
    }
    return false;
}

struct ActiveRequestGuard {
    ServerRuntime* rt = nullptr;
    uint64_t id = 0;

    explicit ActiveRequestGuard(ServerRuntime* r) : rt(r) {
        if (rt) {
            id = rt->next_req_id.fetch_add(1, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lk(rt->cancel_mutex);
            rt->active_req_id = id;
            if (rt->cancelled_req_id != id) {
                rt->cancelled_req_id = 0;
            }
        }
    }
    ActiveRequestGuard(const ActiveRequestGuard&) = delete;
    ActiveRequestGuard& operator=(const ActiveRequestGuard&) = delete;
    ~ActiveRequestGuard() {
        if (rt) {
            std::lock_guard<std::mutex> lk(rt->cancel_mutex);
            if (rt->active_req_id == id) {
                rt->active_req_id = 0;
            }
            if (rt->cancelled_req_id == id) {
                rt->cancelled_req_id = 0;
            }
        }
    }
};

int32_t resolve_seed(int64_t seed_raw);
int compute_turn_max_frames(std::string_view turn_text, int request_max_frames, bool multi_turn);
void apply_edge_fade_pcm16(std::vector<int16_t>& pcm, bool fade_in, bool fade_out, int fade_samples = kTurnEdgeFadeSamples);
DecodeOptions make_decode_options(const ServerRuntime* rt, int prompt_rows, const SamplingOptions& s, int32_t seed);
PromptFrames prepare_turn_prompt(
    const ServerRuntime* rt,
    const DialogueTake& tk,
    const std::vector<ReferenceTurn>& all_refs,
    bool is_structured,
    const std::unordered_map<int, HistoryTurn>& auto_spk_history,
    bool& out_has_refs
);
void commit_auto_speaker_history(
    std::unordered_map<int, HistoryTurn>& auto_spk_history,
    int speaker_id,
    const std::string& text,
    const GenerateResult& gen,
    int sem_frames
);
bool acquire_model_lease(
    SockFd fd,
    const HttpRequest& req,
    ServerRuntime* rt,
    const std::string& req_model,
    std::chrono::seconds wait_timeout,
    FifoGenGate::Lease& out_lease,
    ModelCatalogEntry& out_target
);
SynthesisOutcome synthesize_one(
    ServerRuntime* rt,
    SockFd fd,
    const std::string& text,
    const std::vector<ReferenceTurn>& ref_turns,
    const SamplingOptions& sampling,
    uint64_t req_id = 0,
    SynthesisBudget* budget = nullptr
);

// ---------------------------------------------------------------------------
// server_stream.cpp (/api/stream framed J/P/D/E streaming)
// ---------------------------------------------------------------------------
void handle_stream_request(SockFd fd, const HttpRequest& req, ServerRuntime* rt);

// ---------------------------------------------------------------------------
// server_routes.cpp (HTTP route dispatch & REST/batch handlers)
// ---------------------------------------------------------------------------
void handle_http_client(SockFd fd, ServerRuntime* rt);

} // namespace say_a::fitq2::server_internal
