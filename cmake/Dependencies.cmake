include(FetchContent)

# System Vulkan headers + SDL3 (optional for interactive mode; never initialized in --headless)
find_package(Vulkan REQUIRED)
find_package(SDL3 QUIET)

# Pinned FetchContent cache shared across presets so deps are downloaded once
set(FETCHCONTENT_BASE_DIR "${CMAKE_SOURCE_DIR}/build/_deps" CACHE PATH "Shared FetchContent cache")
set(FETCHCONTENT_QUIET OFF)

# 1. volk (exact match for Vulkan 1.4.341 headers)
set(VOLK_STATIC_DEFINES VK_USE_PLATFORM_WAYLAND_KHR VK_USE_PLATFORM_XCB_KHR CACHE STRING "" FORCE)
FetchContent_Declare(
    volk
    GIT_REPOSITORY https://github.com/zeux/volk.git
    GIT_TAG        vulkan-sdk-1.4.341.0
    GIT_SHALLOW    TRUE
)

# 2. Vulkan Memory Allocator (VMA)
FetchContent_Declare(
    vma
    GIT_REPOSITORY https://github.com/GPUOpen-LibrariesAndSDKs/VulkanMemoryAllocator.git
    GIT_TAG        v3.5.0
    GIT_SHALLOW    TRUE
)

# 3. vk-bootstrap (exact match for Vulkan 1.4.341)
set(VK_BOOTSTRAP_TEST OFF CACHE BOOL "" FORCE)
set(VK_BOOTSTRAP_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    vk-bootstrap
    GIT_REPOSITORY https://github.com/charles-lunarg/vk-bootstrap.git
    GIT_TAG        v1.4.341
    GIT_SHALLOW    TRUE
)

# 4. GLM
set(GLM_BUILD_TESTS OFF CACHE BOOL "" FORCE)
set(GLM_BUILD_INSTALL OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    glm
    GIT_REPOSITORY https://github.com/g-truc/glm.git
    GIT_TAG        1.0.3
    GIT_SHALLOW    TRUE
)

# 5. nlohmann/json
set(JSON_BuildTests OFF CACHE BOOL "" FORCE)
set(JSON_Install OFF CACHE BOOL "" FORCE)
FetchContent_Declare(
    nlohmann_json
    GIT_REPOSITORY https://github.com/nlohmann/json.git
    GIT_TAG        v3.12.0
    GIT_SHALLOW    TRUE
)

# 6. stb (header-only stb_image_write.h)
FetchContent_Declare(
    stb
    GIT_REPOSITORY https://github.com/nothings/stb.git
    GIT_TAG        6b5799bae8a1fe3792691ef4b72ae26434c3e799
)

# 7. tinyexr (header-only RGBA32F EXR writer + bundled miniz)
FetchContent_Declare(
    tinyexr
    GIT_REPOSITORY https://github.com/syoyo/tinyexr.git
    GIT_TAG        v3.4.0
    GIT_SHALLOW    TRUE
)

# 8. Dear ImGui (SDL3 + Vulkan Dynamic Rendering + volk)
FetchContent_Declare(
    imgui
    GIT_REPOSITORY https://github.com/ocornut/imgui.git
    GIT_TAG        v1.93.1
    GIT_SHALLOW    TRUE
)

FetchContent_MakeAvailable(volk vma vk-bootstrap glm nlohmann_json)

FetchContent_GetProperties(stb)
if(NOT stb_POPULATED)
    FetchContent_Populate(stb)
endif()
add_library(stb_headers INTERFACE)
target_include_directories(stb_headers SYSTEM INTERFACE "${stb_SOURCE_DIR}")

FetchContent_GetProperties(tinyexr)
if(NOT tinyexr_POPULATED)
    FetchContent_Populate(tinyexr)
endif()
add_library(tinyexr_lib STATIC
    "${tinyexr_SOURCE_DIR}/deps/miniz/miniz.c"
)
target_include_directories(tinyexr_lib SYSTEM PUBLIC
    "${tinyexr_SOURCE_DIR}"
    "${tinyexr_SOURCE_DIR}/deps/miniz"
)
target_compile_definitions(tinyexr_lib PUBLIC TINYEXR_USE_MINIZ=1 TINYEXR_USE_STB_ZLIB=0)

FetchContent_GetProperties(imgui)
if(NOT imgui_POPULATED)
    FetchContent_Populate(imgui)
endif()
if(SDL3_FOUND)
    add_library(imgui_vk_sdl3 STATIC
        "${imgui_SOURCE_DIR}/imgui.cpp"
        "${imgui_SOURCE_DIR}/imgui_draw.cpp"
        "${imgui_SOURCE_DIR}/imgui_tables.cpp"
        "${imgui_SOURCE_DIR}/imgui_widgets.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_sdl3.cpp"
        "${imgui_SOURCE_DIR}/backends/imgui_impl_vulkan.cpp"
    )
    target_include_directories(imgui_vk_sdl3 SYSTEM PUBLIC
        "${imgui_SOURCE_DIR}"
        "${imgui_SOURCE_DIR}/backends"
    )
    target_compile_definitions(imgui_vk_sdl3 PUBLIC
        IMGUI_IMPL_VULKAN_USE_VOLK
        VK_NO_PROTOTYPES
    )
    target_link_libraries(imgui_vk_sdl3 PUBLIC volk::volk Vulkan::Headers SDL3::SDL3)
endif()
