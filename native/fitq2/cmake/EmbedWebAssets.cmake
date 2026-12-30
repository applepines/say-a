# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Build-time pure-CMake generator embedding the Vite singlefile console bundle
# (web/studio/dist/index.html), docs.html, and openapi.json into UTF-8 C++ byte
# arrays. Avoids MSVC C2026 string literal limits and keeps say-a a single
# self-contained executable.

function(_emit_hex_array out_var var_name file_path)
    if(NOT EXISTS "${file_path}")
        message(FATAL_ERROR "EmbedWebAssets.cmake: missing required asset '${file_path}'")
    endif()
    file(READ "${file_path}" _hex HEX)
    string(LENGTH "${_hex}" _hex_len)
    math(EXPR _byte_len "${_hex_len} / 2")
    # Wrap at 16 bytes (32 hex chars) per line using portable CMake regex (MSVC-safe <= 85 chars/line)
    set(_h16 "[0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f][0-9a-f]")
    string(REGEX REPLACE "(${_h16}${_h16})" "\\1\n    " _hex_wrapped "${_hex}")
    string(REGEX REPLACE "([0-9a-f][0-9a-f])" "0x\\1," _wrapped "${_hex_wrapped}")
    string(CONCAT _joined
        "inline constexpr unsigned char ${var_name}[] = {\n"
        "    ${_wrapped}0x00\n"
        "};\n"
        "inline constexpr std::size_t ${var_name}Len = ${_byte_len}u;\n\n"
    )
    set(${out_var} "${_joined}" PARENT_SCOPE)
endfunction()

if(NOT DEFINED STUDIO_HTML OR NOT DEFINED DOCS_HTML OR NOT DEFINED OPENAPI_JSON OR NOT DEFINED OUT_HEADER)
    message(FATAL_ERROR "EmbedWebAssets.cmake requires STUDIO_HTML, DOCS_HTML, OPENAPI_JSON, OUT_HEADER")
endif()

_emit_hex_array(_studio_code kWebStudioHtmlBytes "${STUDIO_HTML}")
_emit_hex_array(_docs_code kWebDocsHtmlBytes "${DOCS_HTML}")
_emit_hex_array(_openapi_code kWebOpenApiJsonBytes "${OPENAPI_JSON}")

get_filename_component(_out_dir "${OUT_HEADER}" DIRECTORY)
file(MAKE_DIRECTORY "${_out_dir}")

file(WRITE "${OUT_HEADER}"
    "// SPDX-License-Identifier: CC-BY-NC-SA-4.0\n"
    "// AUTO-GENERATED at CMake build time from native/fitq2/web/* — DO NOT EDIT.\n"
    "#pragma once\n\n"
    "#include <cstddef>\n\n"
    "namespace say_a::fitq2::web_assets {\n\n"
    "${_studio_code}"
    "${_docs_code}"
    "${_openapi_code}"
    "} // namespace say_a::fitq2::web_assets\n"
)
