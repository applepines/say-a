// SPDX-License-Identifier: CC-BY-NC-SA-4.0
// Copyright 2026 Say-A Contributors

#include "server_internal.h"
#include "web_assets.h"

namespace say_a::fitq2::server_internal {

const std::string& get_studio_html() {
    static const std::string s(
        reinterpret_cast<const char*>(web_assets::kWebStudioHtmlBytes),
        web_assets::kWebStudioHtmlBytesLen);
    return s;
}

const std::string& get_api_docs_html() {
    static const std::string s(
        reinterpret_cast<const char*>(web_assets::kWebDocsHtmlBytes),
        web_assets::kWebDocsHtmlBytesLen);
    return s;
}

const std::string& get_openapi_json() {
    static const std::string s(
        reinterpret_cast<const char*>(web_assets::kWebOpenApiJsonBytes),
        web_assets::kWebOpenApiJsonBytesLen);
    return s;
}

} // namespace say_a::fitq2::server_internal
