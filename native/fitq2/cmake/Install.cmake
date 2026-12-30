# SPDX-License-Identifier: CC-BY-NC-SA-4.0
# Single Source of Truth for release package staging (`cmake --install <build> --prefix <dist>`).

get_filename_component(_SAY_A_REPO_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)

install(TARGETS say-a
    RUNTIME DESTINATION .
)

if(WIN32)
    if(EXISTS "${_SAY_A_REPO_ROOT}/scripts/run_native_windows.bat")
        install(FILES "${_SAY_A_REPO_ROOT}/scripts/run_native_windows.bat"
            DESTINATION .
            RENAME run_windows.bat
        )
    endif()
else()
    if(EXISTS "${_SAY_A_REPO_ROOT}/scripts/run_native_linux.sh")
        install(PROGRAMS "${_SAY_A_REPO_ROOT}/scripts/run_native_linux.sh"
            DESTINATION .
            RENAME run_linux.sh
        )
    endif()
endif()

foreach(_doc_file
    "${_SAY_A_REPO_ROOT}/LICENSE"
    "${_SAY_A_REPO_ROOT}/NOTICE"
    "${CMAKE_CURRENT_SOURCE_DIR}/THIRD_PARTY_LICENSES.txt"
    "${CMAKE_CURRENT_SOURCE_DIR}/BUILD.md"
)
    if(EXISTS "${_doc_file}")
        install(FILES "${_doc_file}" DESTINATION .)
    endif()
endforeach()

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/resources/MODELS_README.txt"
    DESTINATION models
    RENAME README.txt
)

install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/yyjson/LICENSE"
    DESTINATION third_party_licenses
    RENAME yyjson-LICENSE
)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/utf8proc/LICENSE.md"
    DESTINATION third_party_licenses
    RENAME utf8proc-LICENSE.md
)
install(FILES "${CMAKE_CURRENT_SOURCE_DIR}/third_party/llama_tokenizer/LICENSE"
    DESTINATION third_party_licenses
    RENAME llama_tokenizer-LICENSE
)
