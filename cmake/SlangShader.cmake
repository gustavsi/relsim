# Locate pinned slangc (prefer repo-local third_party/slang, then VULKAN_SDK, then PATH)
find_program(SLANGC_EXECUTABLE
    NAMES slangc
    HINTS
        "${CMAKE_SOURCE_DIR}/third_party/slang/bin"
        "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)

find_program(SPIRV_VAL_EXECUTABLE
    NAMES spirv-val
    HINTS
        "$ENV{VULKAN_SDK}/bin"
    REQUIRED
)

message(STATUS "Using slangc:    ${SLANGC_EXECUTABLE}")
message(STATUS "Using spirv-val: ${SPIRV_VAL_EXECUTABLE}")

set(RELSIM_SHADER_OUTPUT_DIR "${CMAKE_BINARY_DIR}/shaders")
file(MAKE_DIRECTORY "${RELSIM_SHADER_OUTPUT_DIR}")

# Compilacao automatica Slang -> SPIR-V 1.6 + validacao obrigatoria spirv-val
function(add_slang_shader TARGET_NAME SRC_FILE ENTRY_POINT STAGE OUT_SPV)
    set(EXTRA_DEPS ${ARGN})
    add_custom_command(
        OUTPUT "${OUT_SPV}"
        COMMAND "${SLANGC_EXECUTABLE}" "${SRC_FILE}"
                -target spirv -profile spirv_1_6 -emit-spirv-directly
                -fvk-use-entrypoint-name
                -matrix-layout-column-major
                -entry "${ENTRY_POINT}" -stage "${STAGE}"
                -I "${CMAKE_SOURCE_DIR}/shaders"
                -O3 -o "${OUT_SPV}"
        COMMAND "${SPIRV_VAL_EXECUTABLE}" --target-env vulkan1.4 "${OUT_SPV}"
        DEPENDS "${SRC_FILE}" ${EXTRA_DEPS}
        COMMENT "Slang -> SPIR-V 1.6 + spirv-val: ${ENTRY_POINT} (${STAGE})"
        VERBATIM
    )
    add_custom_target("${TARGET_NAME}" DEPENDS "${OUT_SPV}")
endfunction()
