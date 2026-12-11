cmake_minimum_required(VERSION 3.28)

if(NOT UNIX OR APPLE)
    message(FATAL_ERROR "relsim targets native Linux x86-64 exclusively.")
endif()

project(relsim
    VERSION 0.1.0
    DESCRIPTION "Native Linux Relativistic Vision & Time Dilation Simulator (Vulkan 1.4 / RDNA 4)"
    LANGUAGES C CXX
)

set(CMAKE_CXX_STANDARD 23)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

option(RELSIM_ENABLE_VVL_DEFAULT "Enable Vulkan Validation Layers by default in interactive runs" ON)
option(RELSIM_BUILD_TESTS "Build CPU unit tests" ON)

include(cmake/Dependencies.cmake)
include(cmake/SlangShader.cmake)

# Shared Slang module dependencies
set(SLANG_MODULE_DEPS
    "${CMAKE_SOURCE_DIR}/shaders/common/terrain_height.inc"
    "${CMAKE_SOURCE_DIR}/shaders/common/types.slang"
    "${CMAKE_SOURCE_DIR}/shaders/relativity/boost_fp64.slang"
    "${CMAKE_SOURCE_DIR}/shaders/relativity/ray_cones.slang"
    "${CMAKE_SOURCE_DIR}/shaders/spectral/blackbody_lut.slang"
    "${CMAKE_SOURCE_DIR}/shaders/spectral/bands16.slang"
    "${CMAKE_SOURCE_DIR}/shaders/spectral/nebula_lines.slang"
    "${CMAKE_SOURCE_DIR}/shaders/render/scene_trace.slang"
)

# Compiled SPIR-V 1.6 shaders (validated against Vulkan 1.4)
add_slang_shader(shader_primary_ray
    "${CMAKE_SOURCE_DIR}/shaders/passes/primary_ray.slang"
    primaryRayMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/primary_ray.spv"
    ${SLANG_MODULE_DEPS}
)

add_slang_shader(shader_ssaa_classify
    "${CMAKE_SOURCE_DIR}/shaders/passes/ssaa_classify.slang"
    ssaaClassifyMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/ssaa_classify.spv"
)

add_slang_shader(shader_ssaa_resolve
    "${CMAKE_SOURCE_DIR}/shaders/passes/ssaa_resolve.slang"
    ssaaResolveMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/ssaa_resolve.spv"
    ${SLANG_MODULE_DEPS}
)

add_slang_shader(shader_star_cull
    "${CMAKE_SOURCE_DIR}/shaders/passes/star_cull.slang"
    starCullMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/star_cull.spv"
    "${CMAKE_SOURCE_DIR}/shaders/common/types.slang"
    "${CMAKE_SOURCE_DIR}/shaders/spectral/blackbody_lut.slang"
)

add_slang_shader(shader_star_splat
    "${CMAKE_SOURCE_DIR}/shaders/passes/star_splat.slang"
    starSplatMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/star_splat.spv"
)

add_slang_shader(shader_nebula_vdb
    "${CMAKE_SOURCE_DIR}/shaders/passes/nebula_vdb.slang"
    nebulaVdbMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/nebula_vdb.spv"
    "${CMAKE_SOURCE_DIR}/shaders/common/types.slang"
    "${CMAKE_SOURCE_DIR}/shaders/relativity/boost_fp64.slang"
    "${CMAKE_SOURCE_DIR}/shaders/spectral/bands16.slang"
    "${CMAKE_SOURCE_DIR}/shaders/spectral/nebula_lines.slang"
)

add_slang_shader(shader_ev_histogram
    "${CMAKE_SOURCE_DIR}/shaders/passes/ev_histogram.slang"
    evHistogramMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/ev_histogram.spv"
)

add_slang_shader(shader_ev_reduce
    "${CMAKE_SOURCE_DIR}/shaders/passes/ev_reduce.slang"
    evReduceMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/ev_reduce.spv"
)

add_slang_shader(shader_bloom_row_fft
    "${CMAKE_SOURCE_DIR}/shaders/passes/bloom_row_fft.slang"
    bloomRowFftMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/bloom_row_fft.spv"
    "${CMAKE_SOURCE_DIR}/shaders/passes/bloom_common.slang"
)

add_slang_shader(shader_bloom_col_convolve
    "${CMAKE_SOURCE_DIR}/shaders/passes/bloom_col_convolve.slang"
    bloomColConvolveMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/bloom_col_convolve.spv"
    "${CMAKE_SOURCE_DIR}/shaders/passes/bloom_common.slang"
)

add_slang_shader(shader_bloom_row_ifft
    "${CMAKE_SOURCE_DIR}/shaders/passes/bloom_row_ifft.slang"
    bloomRowIfftMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/bloom_row_ifft.spv"
    "${CMAKE_SOURCE_DIR}/shaders/passes/bloom_common.slang"
)

add_slang_shader(shader_post_tonemap
    "${CMAKE_SOURCE_DIR}/shaders/passes/post_tonemap.slang"
    postTonemapMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/post_tonemap.spv"
    "${CMAKE_SOURCE_DIR}/shaders/color/color_management.slang"
    "${CMAKE_SOURCE_DIR}/shaders/passes/bloom_common.slang"
)

add_slang_shader(shader_cockpit_3d
    "${CMAKE_SOURCE_DIR}/shaders/passes/cockpit_3d.slang"
    cockpit3dMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/cockpit_3d.spv"
    "${CMAKE_SOURCE_DIR}/shaders/passes/bloom_common.slang"
)

add_slang_shader(shader_blackhole_gr
    "${CMAKE_SOURCE_DIR}/shaders/passes/blackhole_gr.slang"
    blackholeGrMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/blackhole_gr.spv"
    "${CMAKE_SOURCE_DIR}/shaders/common/types.slang"
    "${CMAKE_SOURCE_DIR}/shaders/spectral/blackbody_lut.slang"
)

add_slang_shader(shader_tonemap_srgb
    "${CMAKE_SOURCE_DIR}/shaders/passes/tonemap_srgb.slang"
    tonemapSrgbMain
    compute
    "${RELSIM_SHADER_OUTPUT_DIR}/tonemap_srgb.spv"
    "${CMAKE_SOURCE_DIR}/shaders/common/types.slang"
)

add_custom_target(relsim_shaders ALL
    DEPENDS
        shader_primary_ray
        shader_ssaa_classify
        shader_ssaa_resolve
        shader_star_cull
        shader_star_splat
        shader_nebula_vdb
        shader_ev_histogram
        shader_ev_reduce
        shader_bloom_row_fft
        shader_bloom_col_convolve
        shader_bloom_row_ifft
        shader_post_tonemap
        shader_cockpit_3d
        shader_blackhole_gr
        shader_tonemap_srgb
)

# Core physics & colorimetry library (header-only/CPU-testable without Vulkan)
add_library(relsim_physics INTERFACE)
target_include_directories(relsim_physics INTERFACE "${CMAKE_SOURCE_DIR}/src")
target_link_libraries(relsim_physics INTERFACE glm::glm)

# Main executable
add_executable(relsim
    src/main.cpp
    src/app/interactive_app.cpp
    src/app/exploration.cpp
    src/render/exploration_map.cpp
    src/app/spaceship_audio.cpp
    src/core/vk_context.cpp
    src/core/vma_allocator.cpp
    src/core/ktx2_loader.cpp
    src/core/swapchain_hdr.cpp
    src/core/timestamp_profiler.cpp
    src/render/bvh_manager.cpp
    src/render/mesh_builder.cpp
    src/render/atmosphere_lut.cpp
    src/render/primary_ray_pass.cpp
    src/render/ssaa_adaptive_pass.cpp
    src/render/star_pipeline.cpp
    src/render/nebula_vdb_pass.cpp
    src/render/post_hdr_pass.cpp
    src/render/cockpit_pass.cpp
    src/render/blackhole_pass.cpp
    src/render/tonemap_pass.cpp
    src/render/hud_imgui.cpp
    src/verify/contact_sheet.cpp
    src/verify/gates_physics.cpp
    src/verify/headless_runner.cpp
)

add_dependencies(relsim relsim_shaders)

target_include_directories(relsim PRIVATE "${CMAKE_SOURCE_DIR}/src")
target_compile_definitions(relsim PRIVATE
    RELSIM_SHADER_DIR="${RELSIM_SHADER_OUTPUT_DIR}"
    RELSIM_ASSETS_DIR="${CMAKE_SOURCE_DIR}/assets"
    RELSIM_DEFAULT_VVL=$<BOOL:${RELSIM_ENABLE_VVL_DEFAULT}>
    VK_NO_PROTOTYPES
    GLM_FORCE_RADIANS
    GLM_FORCE_DEPTH_ZERO_TO_ONE
)
target_compile_options(relsim PRIVATE
    -Wall -Wextra -Wpedantic
    -Wno-missing-field-initializers
)

target_link_libraries(relsim PRIVATE
    relsim_physics
    volk::volk
    Vulkan::Headers
    GPUOpen::VulkanMemoryAllocator
    vk-bootstrap::vk-bootstrap
    nlohmann_json::nlohmann_json
    stb_headers
    tinyexr_lib
)

if(SDL3_FOUND)
    target_link_libraries(relsim PRIVATE SDL3::SDL3 imgui_vk_sdl3)
    target_compile_definitions(relsim PRIVATE RELSIM_HAS_SDL3=1)
else()
    target_compile_definitions(relsim PRIVATE RELSIM_HAS_SDL3=0)
endif()

# A self-contained data layout; the host supplies its SDL3 and Vulkan runtime.
install(TARGETS relsim RUNTIME DESTINATION .)
install(DIRECTORY "${RELSIM_SHADER_OUTPUT_DIR}/" DESTINATION shaders FILES_MATCHING PATTERN "*.spv")
install(DIRECTORY "${CMAKE_SOURCE_DIR}/assets/" DESTINATION assets)
install(FILES README.md LICENSE DESTINATION .)
install(DIRECTORY docs/screenshots DESTINATION docs)
install(FILES "${volk_SOURCE_DIR}/LICENSE.md" DESTINATION licenses RENAME volk.md)
install(FILES "${vma_SOURCE_DIR}/LICENSE.txt" DESTINATION licenses RENAME vma.txt)
install(FILES "${vk-bootstrap_SOURCE_DIR}/LICENSE.txt" DESTINATION licenses RENAME vk-bootstrap.txt)
install(FILES "${glm_SOURCE_DIR}/copying.txt" DESTINATION licenses RENAME glm.txt)
install(FILES "${nlohmann_json_SOURCE_DIR}/LICENSE.MIT" DESTINATION licenses RENAME nlohmann-json.txt)
install(FILES "${stb_SOURCE_DIR}/LICENSE" DESTINATION licenses RENAME stb.txt)
install(FILES "${tinyexr_SOURCE_DIR}/LICENSE" DESTINATION licenses RENAME tinyexr.txt)
install(FILES "${imgui_SOURCE_DIR}/LICENSE.txt" DESTINATION licenses RENAME imgui.txt)

# Auxiliary target to audit RADV ACO shader statistics (VGPRs <= 96, 0 spills)
add_custom_target(audit_shaderstats
    COMMAND ${CMAKE_COMMAND} -E env RADV_DEBUG=shaderstats $<TARGET_FILE:relsim> --headless --verify --gate=sanity
    DEPENDS relsim
    WORKING_DIRECTORY "${CMAKE_SOURCE_DIR}"
    COMMENT "Auditing RADV ACO shaderstats (VGPRs <= 96, zero spills)"
)

if(RELSIM_BUILD_TESTS)
    enable_testing()
    add_executable(test_relativity_cpu
        tests/test_relativity_cpu.cpp
    )
    target_link_libraries(test_relativity_cpu PRIVATE relsim_physics)
    target_compile_options(test_relativity_cpu PRIVATE -Wall -Wextra -Wpedantic)
    add_test(NAME relativity_cpu COMMAND test_relativity_cpu)
    add_executable(test_exploration tests/test_exploration.cpp src/app/exploration.cpp)
    target_link_libraries(test_exploration PRIVATE relsim_physics)
    add_test(NAME exploration_cpu COMMAND test_exploration)
endif()
