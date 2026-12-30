// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors
//
// Zero-dependency cross-platform HTTP/1.1 real-time streaming TTS server
// (`say-a serve`) with embedded Server Console & Quick Inference UI.
#pragma once

#include "say_a/codec.h"
#include "say_a/planner.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <vector>

namespace say_a::fitq2 {

struct ServeOptions {
    std::filesystem::path ckpt_dir;
    std::filesystem::path models_dir;
    std::filesystem::path codec_path;
    std::filesystem::path ref_dir;
    std::string host = "127.0.0.1";
    int port = 8877;
    std::string api_key;
    std::vector<std::string> allow_ips;
    bool trust_proxy = false;
    bool allow_unauthenticated_lan = false;
    bool cloudflare_tunnel = false;
    std::string cloudflared_bin = "cloudflared";
    int device_index = -1;
    CodecDevice dac_device = CodecDevice::Auto;
    bool dac_fp32 = false;
    int dac_chunk_frames = 16;
    PlanRequest plan_req;
    bool use_cuda_graph = true;
    bool open_browser = false;
};

int run_http_server(const ServeOptions& opts);

} // namespace say_a::fitq2
