#include "app/interactive_app.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#if RELSIM_HAS_SDL3
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#endif

#include "app/spaceship_audio.hpp"
#include "core/ktx2_loader.hpp"
#include "core/swapchain_hdr.hpp"
#include "core/timestamp_profiler.hpp"
#include "core/vk_context.hpp"
#include "core/vma_allocator.hpp"
#include "physics/relativity_fp64.hpp"
#include "render/atmosphere_lut.hpp"
#include "render/blackhole_pass.hpp"
#include "render/bvh_manager.hpp"
#include "render/cockpit_pass.hpp"
#include "render/hud_imgui.hpp"
#include "render/nebula_vdb_pass.hpp"
#include "render/post_hdr_pass.hpp"
#include "render/primary_ray_pass.hpp"
#include "render/ssaa_adaptive_pass.hpp"
#include "render/star_pipeline.hpp"
#include "verify/contact_sheet.hpp"
#include "verify/gates_physics.hpp"

namespace relsim::app {

namespace {

std::vector<std::vector<uint8_t>> generateEquirectGridMips(uint32_t base_w, uint32_t base_h) {
    std::vector<std::vector<uint8_t>> mips;
    std::vector<uint8_t> mip0(static_cast<size_t>(base_w) * base_h * 4);
    for (uint32_t y = 0; y < base_h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(base_h);
        for (uint32_t x = 0; x < base_w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(base_w);
            const int cu = static_cast<int>(std::floor(u * 16.0f));
            const int cv = static_cast<int>(std::floor(v * 8.0f));
            const bool checker = ((cu + cv) & 1) == 0;
            const float fu = std::abs(u * 16.0f - std::round(u * 16.0f));
            const float fv = std::abs(v * 8.0f - std::round(v * 8.0f));
            const bool grid_line = (fu < 0.045f || fv < 0.045f);
            const bool equator   = std::abs(v - 0.5f) < 0.015f;
            const bool prime_mer = std::abs(u - 0.5f) < 0.008f;

            uint8_t r = checker ? 210 : 95;
            uint8_t g = checker ? 215 : 110;
            uint8_t b = checker ? 225 : 135;
            if (grid_line) { r = 40; g = 45; b = 55; }
            if (equator)   { r = 235; g = 85; b = 60; }
            if (prime_mer) { r = 60; g = 215; b = 95; }

            const size_t idx = (static_cast<size_t>(y) * base_w + x) * 4;
            mip0[idx + 0] = r; mip0[idx + 1] = g; mip0[idx + 2] = b; mip0[idx + 3] = 255;
        }
    }
    mips.push_back(std::move(mip0));
    uint32_t pw = base_w, ph = base_h;
    while (pw > 1u || ph > 1u) {
        const uint32_t nw = std::max(1u, pw >> 1u);
        const uint32_t nh = std::max(1u, ph >> 1u);
        const auto& prev = mips.back();
        std::vector<uint8_t> cur(static_cast<size_t>(nw) * nh * 4);
        for (uint32_t y = 0; y < nh; ++y) {
            const uint32_t py0 = std::min(ph - 1u, y * 2u);
            const uint32_t py1 = std::min(ph - 1u, y * 2u + 1u);
            for (uint32_t x = 0; x < nw; ++x) {
                const uint32_t px0 = std::min(pw - 1u, x * 2u);
                const uint32_t px1 = std::min(pw - 1u, x * 2u + 1u);
                for (int c = 0; c < 4; ++c) {
                    const uint32_t sum =
                        prev[(static_cast<size_t>(py0) * pw + px0) * 4 + c] +
                        prev[(static_cast<size_t>(py0) * pw + px1) * 4 + c] +
                        prev[(static_cast<size_t>(py1) * pw + px0) * 4 + c] +
                        prev[(static_cast<size_t>(py1) * pw + px1) * 4 + c];
                    cur[(static_cast<size_t>(y) * nw + x) * 4 + c] = static_cast<uint8_t>((sum + 2u) >> 2u);
                }
            }
        }
        mips.push_back(std::move(cur));
        pw = nw; ph = nh;
    }
    return mips;
}

double queryVramMB(const core::VulkanContext& ctx) {
    VmaTotalStatistics stats{};
    vmaCalculateStatistics(ctx.allocator(), &stats);
    return static_cast<double>(stats.total.statistics.allocationBytes) / (1024.0 * 1024.0);
}

#if RELSIM_HAS_SDL3
float applyStickDeadzone(int16_t raw, float deadzone = 0.12f) {
    const float v = std::clamp(static_cast<float>(raw) / 32767.0f, -1.0f, 1.0f);
    const float a = std::abs(v);
    if (a <= deadzone) return 0.0f;
    const float norm = (a - deadzone) / (1.0f - deadzone);
    // Smooth quadratic-blended curve for crisp micro-adjustments + fast full deflection
    const float shaped = norm * (0.4f + 0.6f * norm);
    return (v >= 0.0f) ? shaped : -shaped;
}

float applyTriggerDeadzone(int16_t raw, float deadzone = 0.04f) {
    const float v = std::clamp(static_cast<float>(raw) / 32767.0f, 0.0f, 1.0f);
    if (v <= deadzone) return 0.0f;
    const float norm = (v - deadzone) / (1.0f - deadzone);
    return norm * (0.35f + 0.65f * norm);
}

physics::AnalyticSphere makeWorldSphere(const glm::dvec3& center, double radius,
                                        const glm::vec3& albedo_xyz, uint32_t mat_id) {
    physics::AnalyticSphere sph{};
    sph.center[0]     = static_cast<float>(center.x);
    sph.center[1]     = static_cast<float>(center.y);
    sph.center[2]     = static_cast<float>(center.z);
    sph.radius        = static_cast<float>(radius);
    sph.albedo_xyz[0] = albedo_xyz.x;
    sph.albedo_xyz[1] = albedo_xyz.y;
    sph.albedo_xyz[2] = albedo_xyz.z;
    sph.gamma         = 1.0f;
    sph.material_id   = mat_id;
    sph.rest_bol_flux = 1.0f;
    sph.center_d[0]   = center.x;
    sph.center_d[1]   = center.y;
    sph.center_d[2]   = center.z;
    sph.radius_d      = radius;
    return sph;
}

physics::AnalyticSphere makeStarSphere(const glm::dvec3& center, double radius,
                                       float temp_k, float emissive_scale) {
    physics::AnalyticSphere sph{};
    sph.center[0]      = static_cast<float>(center.x);
    sph.center[1]      = static_cast<float>(center.y);
    sph.center[2]      = static_cast<float>(center.z);
    sph.radius         = static_cast<float>(radius);
    sph.albedo_xyz[0]  = 1.0f;
    sph.albedo_xyz[1]  = 1.0f;
    sph.albedo_xyz[2]  = 1.0f;
    sph.emissive_scale = emissive_scale;
    sph.gamma          = 1.0f;
    sph.temp_k         = temp_k;
    sph.material_id    = 300u; // Real 3D Blazing Star Photosphere (granulation + limb darkening + Doppler)
    sph.rest_bol_flux  = 1.0f;
    sph.center_d[0]    = center.x;
    sph.center_d[1]    = center.y;
    sph.center_d[2]    = center.z;
    sph.radius_d       = radius;
    return sph;
}

// Real 1:1 Astrophysical Scale Star System (1 scene unit = 1 real kilometer, FP64 floating origin!)
// - Orbital Jump Gate : 850 m radius at 1.8 km ahead
// - Terra Nova (Earth): R = 6,371 km at ~21,880 km (high orbit!)
// - Luna (Moon)       : R = 1,737 km at 384,650 km (real Earth-Moon distance!)
// - Ares IV (Mars)    : R = 3,390 km at 0.52 AU (78,000,000 km!)
// - Helios Prime (Sun): R = 696,340 km (109x Earth!) at EXACTLY 1.000 AU (149,597,871 km!)
// - Gargantua (Sgr A*): R_s = 12,000,000 km (1,883x Earth, 17.2x Sun!) at 4.21 AU (630,000,000 km!)
// - Rigel Beacon      : R = 54,000,000 km (78x Sun!) at 18.0 AU (2.7 billion km!)
// - Orion Nebula      : 5.0 AU x 3.2 AU x 4.5 AU cloud at 12.0 AU!
verify::SceneSetup buildInteractiveSpaceshipScene(uint32_t width, uint32_t height, uint32_t cube_blas_idx) {
    verify::SceneSetup s{};
    s.camera.width        = width;
    s.camera.height       = height;
    s.camera.vfov_deg     = 60.0;
    s.camera.rapidity_eta = 0.0;
    s.camera.velocity_dir = {0.0, 0.0, -1.0};
    s.camera.rel_flags    = physics::kRelFlagAllPhysics | physics::kRelFlagSurfaceGridTex | physics::kRelFlagRichVisuals;
    s.tonemap_exposure    = 0.65f;
    s.enable_ssaa         = true;
    s.enable_star_cat     = true;
    s.star_gain_scale     = 9.5f;
    s.enable_nebula       = true;
    // 5.0 AU x 3.2 AU x 4.5 AU real interstellar emission cloud at 12.0 AU
    s.nebula_box_min      = {-375.0e6f, -240.0e6f, -2140.0e6f};
    s.nebula_box_max      = { 375.0e6f,  240.0e6f, -1465.0e6f};
    s.nebula_gain         = 5.6e-10f; // Scale-invariant optical depth over 675,000,000 km path!

    uint32_t cid = 0;
    // 1. Real-scale Orbital Jump Gate right outside your spaceship (1.8 km ahead, 850 m ring radius!)
    constexpr int kRingSegs = 12;
    for (int i = 0; i < kRingSegs; ++i) {
        const float ang = static_cast<float>(i) * (6.2831853f / static_cast<float>(kRingSegs));
        glm::mat4 m(1.0f);
        m = glm::translate(m, glm::vec3(std::cos(ang) * 0.85f, std::sin(ang) * 0.85f, -1.8f));
        m = glm::rotate(m, ang, glm::vec3(0.0f, 0.0f, 1.0f));
        m = glm::scale(m, glm::vec3(0.075f, 0.21f, 0.13f));
        s.instances.push_back({m, cid++, cube_blas_idx});
    }

    // 2. Orbital Approach Beacon Buoys stretching 24 km out from the Jump Gate
    for (int step = 1; step <= 6; ++step) {
        const float z = -2.6f - static_cast<float>(step) * 3.6f;
        const float spread = 1.4f + 0.25f * static_cast<float>(step);
        for (int side : {-1, 1}) {
            glm::mat4 m(1.0f);
            m = glm::translate(m, glm::vec3(static_cast<float>(side) * spread, -0.55f, z));
            m = glm::scale(m, glm::vec3(0.11f, 0.30f, 0.11f));
            s.instances.push_back({m, cid++, cube_blas_idx});
        }
    }

    // 3. Relativistic passing orbital freighter probe (250 m hull, beta_obj = 0.6)
    {
        render::MovingGroupInput mg{};
        mg.x_obj0_world     = {1.4, 0.45, -2.8};
        mg.v_obj_hat        = {1.0, 0.0, 0.0};
        mg.beta_obj         = 0.6;
        mg.bound_center_obj = {0.0f, 0.0f, 0.0f};
        mg.bound_radius_obj = 0.5f;
        mg.custom_id_base   = 0;
        mg.instances_in_obj_frame.push_back({glm::scale(glm::mat4(1.0f), glm::vec3(0.24f, 0.08f, 0.12f)), 0, cube_blas_idx});
        s.moving_groups.push_back(std::move(mg));
    }

    // 4. REAL 1:1 ASTROPHYSICAL PLANETS, MOON & STARS (exact radii & positions in km!)
    s.spheres.push_back(makeWorldSphere({ -9400.0,      -3200.0,     -19500.0},     6371.0, {0.85f, 0.95f, 1.08f}, 201u)); // Terra Nova (Earth: 6,371 km)
    s.spheres.push_back(makeWorldSphere({125000.0,      36000.0,    -362000.0},     1737.0, {0.82f, 0.78f, 0.76f}, 100u)); // Luna (Moon: 1,737 km @ 384,650 km)
    s.spheres.push_back(makeWorldSphere({ 26.0e6,       -8.5e6,       -73.0e6},     3390.0, {1.05f, 0.72f, 0.45f}, 102u)); // Ares IV (Mars: 3,390 km @ 0.52 AU)
    s.spheres.push_back(makeStarSphere ({-56.0e6,       28.0e6,      -135.9e6},   696340.0, 5778.0f,  0.65f));             // Helios Prime (Sun: 696,340 km @ 1.000 AU!)
    s.spheres.push_back(makeStarSphere ({950.0e6,     -320.0e6,     -2500.0e6},   54.0e6,  12500.0f,  0.80f));             // Rigel Beacon (Blue Supergiant: 78 R_sun @ 18 AU!)
    return s;
}
#endif

} // namespace

int runInteractiveApp(const InteractiveOptions& opts) {
#if !RELSIM_HAS_SDL3
    (void)opts;
    std::fprintf(stderr, "[interactive] Built without SDL3; interactive mode unavailable.\n");
    return 1;
#else
    // Prioritize native Wayland (wp-color-management-v1 HDR) with automatic X11 fallback
    if (std::getenv("WAYLAND_DISPLAY") != nullptr) {
        SDL_SetHint(SDL_HINT_VIDEO_DRIVER, "wayland,x11");
    }
    if (!SDL_Init(SDL_INIT_VIDEO | SDL_INIT_GAMEPAD)) {
        std::fprintf(stderr, "[interactive] SDL_Init failed: %s\n", SDL_GetError());
        return 1;
    }
    std::fprintf(stdout, "[interactive] SDL3 video driver: %s\n",
                 SDL_GetCurrentVideoDriver() ? SDL_GetCurrentVideoDriver() : "<unknown>");

    // Open first connected gamepad if already plugged in (hot-plug handled in event loop)
    SDL_Gamepad* gamepad = nullptr;
    SDL_JoystickID gamepad_id = 0;
    {
        int gp_count = 0;
        SDL_JoystickID* gp_ids = SDL_GetGamepads(&gp_count);
        if (gp_ids && gp_count > 0) {
            gamepad = SDL_OpenGamepad(gp_ids[0]);
            if (gamepad) {
                gamepad_id = gp_ids[0];
                std::fprintf(stdout, "[interactive] Gamepad connected: %s\n",
                             SDL_GetGamepadName(gamepad) ? SDL_GetGamepadName(gamepad) : "Generic Gamepad");
            }
        }
        SDL_free(gp_ids);
    }

    // Procedural real-time stereo spaceship soundscape (48 kHz SDL3 AudioStream)
    SpaceshipAudio audio;
    const bool audio_ok = audio.init();

    SDL_Window* window = SDL_CreateWindow(
        "relsim — Native Linux Relativistic Simulator (Vulkan 1.4 / RDNA 4)",
        static_cast<int>(opts.width),
        static_cast<int>(opts.height),
        SDL_WINDOW_VULKAN | SDL_WINDOW_RESIZABLE | SDL_WINDOW_HIGH_PIXEL_DENSITY);
    if (!window) {
        std::fprintf(stderr, "[interactive] SDL_CreateWindow failed: %s\n", SDL_GetError());
        SDL_Quit();
        return 1;
    }

    uint32_t sdl_ext_count = 0;
    const char* const* sdl_exts = SDL_Vulkan_GetInstanceExtensions(&sdl_ext_count);

    core::VulkanContext ctx;
    core::VulkanContextConfig vk_cfg{};
    vk_cfg.enable_headless        = false;
    vk_cfg.enable_validation      = opts.enable_vvl;
    vk_cfg.enable_sync_validation = opts.enable_vvl;
    vk_cfg.prefer_discrete_gpu    = true;
    for (uint32_t i = 0; i < sdl_ext_count; ++i) {
        vk_cfg.wsi_instance_extensions.push_back(sdl_exts[i]);
    }
    vk_cfg.create_surface_fn = [window](VkInstance inst) -> VkSurfaceKHR {
        VkSurfaceKHR surf = VK_NULL_HANDLE;
        if (!SDL_Vulkan_CreateSurface(window, inst, nullptr, &surf)) {
            std::fprintf(stderr, "[interactive] SDL_Vulkan_CreateSurface failed: %s\n", SDL_GetError());
            return VK_NULL_HANDLE;
        }
        return surf;
    };

    if (!ctx.init(vk_cfg)) {
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    int pix_w = 0, pix_h = 0;
    SDL_GetWindowSizeInPixels(window, &pix_w, &pix_h);
    uint32_t cur_w = static_cast<uint32_t>(std::max(1, pix_w));
    uint32_t cur_h = static_cast<uint32_t>(std::max(1, pix_h));

    core::SwapchainHdr swapchain;
    if (!swapchain.init(ctx, cur_w, cur_h, opts.hdr_mode, opts.vsync)) {
        ctx.shutdown();
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }
    cur_w = swapchain.info().extent.width;
    cur_h = swapchain.info().extent.height;

    render::HudImGui hud;
    if (!hud.init(ctx, window, swapchain.info().format,
                  std::max(2u, swapchain.imageCount()), swapchain.imageCount(),
                  swapchain.info().output_encoding)) {
        swapchain.shutdown();
        ctx.shutdown();
        SDL_DestroyWindow(window);
        SDL_Quit();
        return 1;
    }

    // Load offline scientific assets & initialize all compute passes
    const std::string shader_dir = RELSIM_SHADER_DIR;
    const std::string assets_dir = RELSIM_ASSETS_DIR;

    auto bb_lut_img   = core::loadKtx2Image2D(ctx, assets_dir + "/blackbody_lut_1024.ktx2");
    auto mat16_img    = core::loadKtx2Image2D(ctx, assets_dir + "/materials_16band.ktx2");
    auto cmb_oct_img  = core::loadKtx2Image2D(ctx, assets_dir + "/planck_cmb_oct.ktx2");
    auto dust_oct_img = core::loadKtx2Image2D(ctx, assets_dir + "/planck_dust_oct.ktx2");

    const auto surf_mips = generateEquirectGridMips(512, 256);
    auto surf_tex_img = core::createImage2D(
        ctx, 512, 256, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        static_cast<uint32_t>(surf_mips.size()));
    core::uploadMipmappedImage2D(ctx, surf_mips, surf_tex_img);

    VkSampler bb_sampler = VK_NULL_HANDLE, surf_sampler = VK_NULL_HANDLE, sky_sampler = VK_NULL_HANDLE;
    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vkCreateSampler(ctx.device(), &sci, nullptr, &bb_sampler);

        sci.mipmapMode       = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy    = 8.0f;
        sci.maxLod           = 16.0f;
        vkCreateSampler(ctx.device(), &sci, nullptr, &sky_sampler);

        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.maxLod       = static_cast<float>(surf_mips.size());
        vkCreateSampler(ctx.device(), &sci, nullptr, &surf_sampler);
    }

    render::BvhManager       bvh;
    render::AtmosphereLut16  atmo_lut;
    render::PrimaryRayPass   primary_pass;
    render::SsaaAdaptivePass ssaa_pass;
    render::StarPipeline     star_pipe;
    render::NebulaVdbPass    nebula_pass;
    render::BlackHolePass    blackhole_pass;
    render::CockpitPass      cockpit_pass;
    render::PostHdrPass      post_hdr;

    bool init_ok = bvh.init(ctx)
                && atmo_lut.init(ctx)
                && primary_pass.init(ctx, shader_dir + "/primary_ray.spv")
                && ssaa_pass.init(ctx, shader_dir + "/ssaa_classify.spv", shader_dir + "/ssaa_resolve.spv", 3840, 2160)
                && star_pipe.init(ctx, shader_dir + "/star_cull.spv", shader_dir + "/star_splat.spv",
                                  assets_dir + "/stars_catalog.bin", 3840, 2160)
                && nebula_pass.init(ctx, shader_dir + "/nebula_vdb.spv", assets_dir + "/nebula_orion.svdb")
                && blackhole_pass.init(ctx, shader_dir + "/blackhole_gr.spv")
                && cockpit_pass.init(ctx, shader_dir + "/cockpit_3d.spv")
                && post_hdr.init(ctx, shader_dir);

    if (!init_ok) {
        std::fprintf(stderr, "[interactive] Failed to initialize rendering passes/assets\n");
        return 1;
    }

    const uint32_t cube_blas_idx = bvh.buildCubeBlas(0.5f);
    const render::SpectralBindings spec{
        .blackbody_lut_view = bb_lut_img.view,
        .blackbody_sampler  = bb_sampler,
        .surface_tex_view   = surf_tex_img.view,
        .surface_sampler    = surf_sampler,
        .materials_16_view  = mat16_img.view,
        .atmo_lut_views     = atmo_lut.views(),
        .atmo_sampler       = atmo_lut.sampler(),
        .cmb_oct_view       = cmb_oct_img.view,
        .dust_oct_view      = dust_oct_img.view,
        .sky_sampler        = sky_sampler,
    };

    // Resolution-dependent offscreen render targets
    core::AllocatedImage linear_img{}, diag_img{}, ssaa_aux_img{}, display_img{};
    auto recreateTargets = [&](uint32_t w, uint32_t h) {
        core::destroyImage(ctx, display_img);
        core::destroyImage(ctx, ssaa_aux_img);
        core::destroyImage(ctx, diag_img);
        core::destroyImage(ctx, linear_img);

        linear_img = core::createImage2D(
            ctx, w, h, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
        diag_img = core::createImage2D(
            ctx, w, h, VK_FORMAT_R32G32B32A32_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        ssaa_aux_img = core::createImage2D(
            ctx, w, h, VK_FORMAT_R16G16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
        display_img = core::createImage2D(
            ctx, w, h, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            core::transitionImage(cmd, linear_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            core::transitionImage(cmd, diag_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            core::transitionImage(cmd, ssaa_aux_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            core::transitionImage(cmd, display_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        });
    };
    recreateTargets(cur_w, cur_h);

    // Persistent scene buffers (updated on preset switch)
    auto probe_buf = core::createBuffer(
        ctx, sizeof(physics::GpuProbeResult),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

    core::AllocatedBuffer sph_buf{}, star_buf{}, mg_buf{};
    uint32_t cur_sph_count = 0, cur_star_count = 0, cur_mg_count = 0;

    // Double-buffered per-frame synchronization & profilers
    static constexpr uint32_t kFramesInFlight = 2;
    VkCommandPool frame_pool = VK_NULL_HANDLE;
    {
        VkCommandPoolCreateInfo pci{VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO, nullptr,
                                    VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, ctx.computeQueueFamily()};
        vkCreateCommandPool(ctx.device(), &pci, nullptr, &frame_pool);
    }
    std::array<VkCommandBuffer, kFramesInFlight> cmds{};
    std::array<VkSemaphore, kFramesInFlight>     img_avail_sems{};
    std::array<VkFence, kFramesInFlight>         in_flight_fences{};
    std::array<core::TimestampProfiler, kFramesInFlight> profilers{};
    std::vector<VkSemaphore>                     render_done_sems(swapchain.imageCount());

    {
        VkCommandBufferAllocateInfo ai{VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO, nullptr,
                                       frame_pool, VK_COMMAND_BUFFER_LEVEL_PRIMARY, kFramesInFlight};
        vkAllocateCommandBuffers(ctx.device(), &ai, cmds.data());

        VkSemaphoreCreateInfo sci{VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO, nullptr, 0};
        VkFenceCreateInfo fci{VK_STRUCTURE_TYPE_FENCE_CREATE_INFO, nullptr, VK_FENCE_CREATE_SIGNALED_BIT};
        for (uint32_t i = 0; i < kFramesInFlight; ++i) {
            vkCreateSemaphore(ctx.device(), &sci, nullptr, &img_avail_sems[i]);
            vkCreateFence(ctx.device(), &fci, nullptr, &in_flight_fences[i]);
            profilers[i].init(ctx, 32);
        }
        for (auto& s : render_done_sems) {
            vkCreateSemaphore(ctx.device(), &sci, nullptr, &s);
        }
    }

    render::HudControlState ctrl{};
    render::HudTelemetry    tel{};
    tel.cockpit.audio_active = audio_ok;

    // 6-DOF spaceship attitude, smooth angular momentum, true 3D Einstein 4-velocity u = gamma*beta & FP64 km coords!
    glm::dquat ship_q(1.0, 0.0, 0.0, 0.0);
    glm::dvec3 ang_vel(0.0, 0.0, 0.0);           // Smooth local (pitch, yaw, roll) rad/s
    glm::dvec3 u_world(0.0, 0.0, 0.0);           // True 3D relativistic proper velocity u = gamma * beta (in R^3!)
    glm::dvec3 ship_pos_km(0.0, 0.0, 0.0);       // Exact FP64 world position in REAL kilometers!
    glm::vec3  star_pos_pc(0.0f, 0.0f, 0.0f);    // Interstellar 3D position inside 65,536-star catalog (parsecs)
    double     head_yaw       = 0.0;             // Pilot head yaw inside cockpit (rad)
    double     head_pitch     = 0.0;             // Pilot head pitch inside cockpit (rad)
    float      ship_roll_vis  = 0.0f;
    float      sway_x         = 0.0f;
    float      sway_y         = 0.0f;
    float      g_kick         = 0.0f;
    bool       dragging       = false;
    bool       running        = true;
    double     elapsed_s      = 0.0;
    uint32_t   frame_idx      = 0;
    uint32_t   total_frames   = 0;
    bool       scene_dirty    = true;
    verify::SceneSetup active_scene{};

    auto resetShipPose = [&]() {
        ship_pos_km    = glm::dvec3(0.0);
        star_pos_pc    = glm::vec3(0.0f);
        ang_vel        = glm::dvec3(0.0);
        u_world        = glm::dvec3(0.0);
        ctrl.rapidity_eta = 0.0;
        head_yaw       = 0.0;
        head_pitch     = 0.0;
        ship_roll_vis  = 0.0f;
        sway_x = sway_y = g_kick = 0.0f;
        tel.cockpit.distance_travelled = 0.0;
        tel.cockpit.parsecs_travelled  = 0.0;
        if (ctrl.scene_preset == render::InteractiveScenePreset::TerrellPenrose) {
            const double yaw0 = 27.1896 * (3.14159265358979323846 / 180.0);
            ship_q = glm::angleAxis(-yaw0, glm::dvec3(0.0, 1.0, 0.0));
        } else if (ctrl.scene_preset == render::InteractiveScenePreset::RindlerBeacon) {
            ship_q = glm::angleAxis(3.14159265358979323846, glm::dvec3(0.0, 1.0, 0.0));
        } else {
            ship_q = glm::dquat(1.0, 0.0, 0.0, 0.0);
        }
    };

    auto uploadScenePreset = [&]() {
        vkDeviceWaitIdle(ctx.device());
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
            active_scene = buildInteractiveSpaceshipScene(cur_w, cur_h, cube_blas_idx);
            ctrl.kinematics_mode = render::KinematicsMode::Inertial;
            ctrl.rapidity_eta    = 0.0; // Start at rest facing orbital ring gate; press RT/W to fly!
            ctrl.vfov_deg        = 60.0;
        } else if (ctrl.scene_preset == render::InteractiveScenePreset::TerrellPenrose) {
            active_scene = verify::buildGate3TerrellPenroseScene(cur_w, cur_h);
            ctrl.kinematics_mode = render::KinematicsMode::Inertial;
            ctrl.rapidity_eta    = std::atanh(0.9);
            ctrl.vfov_deg        = 36.0;
        } else if (ctrl.scene_preset == render::InteractiveScenePreset::CmbExtreme) {
            active_scene = verify::buildGate4ExtremeGammaScene(cur_w, cur_h, 7071.0678, 0.15);
            ctrl.kinematics_mode = render::KinematicsMode::Inertial;
            ctrl.rapidity_eta    = std::acosh(7071.0678);
            ctrl.vfov_deg        = 0.15;
        } else {
            active_scene = verify::buildGate5RindlerSnapshotScene(cur_w, cur_h, ctrl.ship_tau_yr);
            ctrl.kinematics_mode = render::KinematicsMode::HyperbolicRocket;
            ctrl.vfov_deg        = 40.0;
        }
        resetShipPose();

        bvh.buildTlas(active_scene.instances);
        std::vector<physics::MovingTlasGroup> gpu_mgs;
        bvh.buildMovingTlasGroups(active_scene.moving_groups, active_scene.camera.world_pos, gpu_mgs);

        core::destroyBuffer(ctx, sph_buf);
        core::destroyBuffer(ctx, star_buf);
        core::destroyBuffer(ctx, mg_buf);

        cur_sph_count  = static_cast<uint32_t>(active_scene.spheres.size());
        cur_star_count = static_cast<uint32_t>(active_scene.stars.size());
        cur_mg_count   = static_cast<uint32_t>(gpu_mgs.size());

        sph_buf = core::createBuffer(ctx, std::max<size_t>(1, cur_sph_count) * sizeof(physics::AnalyticSphere),
                                     VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                     VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
        if (cur_sph_count > 0) core::uploadToDeviceBuffer(ctx, active_scene.spheres.data(), cur_sph_count * sizeof(physics::AnalyticSphere), sph_buf);

        star_buf = core::createBuffer(ctx, std::max<size_t>(1, cur_star_count) * sizeof(physics::PointStar),
                                      VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                      VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
        if (cur_star_count > 0) core::uploadToDeviceBuffer(ctx, active_scene.stars.data(), cur_star_count * sizeof(physics::PointStar), star_buf);

        mg_buf = core::createBuffer(ctx, std::max<size_t>(1, cur_mg_count) * sizeof(physics::MovingTlasGroup),
                                    VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                    VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
        if (cur_mg_count > 0) core::uploadToDeviceBuffer(ctx, gpu_mgs.data(), cur_mg_count * sizeof(physics::MovingTlasGroup), mg_buf);

        scene_dirty = false;
    };
    uploadScenePreset();

    auto last_tp = std::chrono::steady_clock::now();

    while (running) {
        const auto now = std::chrono::steady_clock::now();
        const double dt_s = std::chrono::duration<double>(now - last_tp).count();
        last_tp = now;
        tel.frame_ms = (total_frames == 0) ? 16.6 : (0.9 * tel.frame_ms + 0.1 * (dt_s * 1000.0));

        SDL_Event ev;
        while (SDL_PollEvent(&ev)) {
            hud.processEvent(ev);
            if (ev.type == SDL_EVENT_QUIT) {
                running = false;
            } else if (ev.type == SDL_EVENT_GAMEPAD_ADDED) {
                if (!gamepad) {
                    gamepad = SDL_OpenGamepad(ev.gdevice.which);
                    if (gamepad) {
                        gamepad_id = ev.gdevice.which;
                        std::fprintf(stdout, "[interactive] Gamepad connected: %s\n",
                                     SDL_GetGamepadName(gamepad) ? SDL_GetGamepadName(gamepad) : "Generic Gamepad");
                    }
                }
            } else if (ev.type == SDL_EVENT_GAMEPAD_REMOVED) {
                if (gamepad && ev.gdevice.which == gamepad_id) {
                    SDL_CloseGamepad(gamepad);
                    gamepad    = nullptr;
                    gamepad_id = 0;
                    std::fprintf(stdout, "[interactive] Gamepad disconnected\n");
                }
            } else if (ev.type == SDL_EVENT_GAMEPAD_BUTTON_DOWN) {
                switch (ev.gbutton.button) {
                    case SDL_GAMEPAD_BUTTON_SOUTH: { // A: cycle Vision Adaptation mode
                        const int next_v = (static_cast<int>(ctrl.vision_mode) + 1) % 4;
                        ctrl.vision_mode    = static_cast<render::VisionAdaptationMode>(next_v);
                        ctrl.bloom_strength = render::getVisionProfile(ctrl.vision_mode).default_bloom;
                        audio.triggerChime(740.0f, 0.14f);
                        break;
                    }
                    case SDL_GAMEPAD_BUTTON_EAST: // B: full stop emergency brake
                        ctrl.rapidity_eta = 0.0;
                        u_world = glm::dvec3(0.0);
                        audio.triggerChime(330.0f, 0.16f);
                        break;
                    case SDL_GAMEPAD_BUTTON_WEST: // X: toggle cockpit canopy HUD
                        ctrl.enable_cockpit_hud = !ctrl.enable_cockpit_hud;
                        audio.triggerChime(587.0f, 0.12f);
                        break;
                    case SDL_GAMEPAD_BUTTON_NORTH: // Y: reset ship position & pose
                        ctrl.reset_position_req = true;
                        audio.triggerChime(523.0f, 0.14f);
                        break;
                    case SDL_GAMEPAD_BUTTON_LEFT_STICK: // L3: toggle Uncoupled Newtonian Drift vs Fly-By-Wire
                        ctrl.uncoupled_drift = !ctrl.uncoupled_drift;
                        audio.triggerChime(ctrl.uncoupled_drift ? 440.0f : 660.0f, 0.14f);
                        break;
                    case SDL_GAMEPAD_BUTTON_RIGHT_STICK: // R3: recenter pilot head
                        ctrl.recenter_head_req = true;
                        audio.triggerChime(880.0f, 0.10f);
                        break;
                    case SDL_GAMEPAD_BUTTON_BACK: // Back/View: toggle scientific HUD sidebar
                    case SDL_GAMEPAD_BUTTON_START:
                        ctrl.show_scientific_hud = !ctrl.show_scientific_hud;
                        audio.triggerChime(620.0f, 0.10f);
                        break;
                    default:
                        break;
                }
            } else if (ev.type == SDL_EVENT_KEY_DOWN && !hud.wantCaptureKeyboard()) {
                if (ev.key.key == SDLK_ESCAPE) running = false;
                if (ev.key.key == SDLK_TAB || ev.key.key == SDLK_H) {
                    ctrl.show_scientific_hud = !ctrl.show_scientific_hud;
                    audio.triggerChime(620.0f, 0.10f);
                }
                if (ev.key.key == SDLK_C) {
                    ctrl.enable_cockpit_hud = !ctrl.enable_cockpit_hud;
                    audio.triggerChime(587.0f, 0.12f);
                }
                if (ev.key.key == SDLK_R) {
                    ctrl.recenter_head_req = true;
                    audio.triggerChime(880.0f, 0.10f);
                }
                if (ev.key.key == SDLK_U) {
                    ctrl.uncoupled_drift = !ctrl.uncoupled_drift;
                    audio.triggerChime(ctrl.uncoupled_drift ? 440.0f : 660.0f, 0.14f);
                }
                if (ev.key.key == SDLK_M) {
                    ctrl.audio_muted = !ctrl.audio_muted;
                }
                if (ev.key.key == SDLK_V) {
                    const int next_v = (static_cast<int>(ctrl.vision_mode) + 1) % 4;
                    ctrl.vision_mode    = static_cast<render::VisionAdaptationMode>(next_v);
                    ctrl.bloom_strength = render::getVisionProfile(ctrl.vision_mode).default_bloom;
                    audio.triggerChime(740.0f, 0.14f);
                }
                if (ev.key.key == SDLK_SPACE && ctrl.kinematics_mode == render::KinematicsMode::HyperbolicRocket) {
                    ctrl.rocket_running = !ctrl.rocket_running;
                }
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN && !hud.wantCaptureMouse()) {
                if (ev.button.button == SDL_BUTTON_LEFT) dragging = true;
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_UP) {
                if (ev.button.button == SDL_BUTTON_LEFT) dragging = false;
            } else if (ev.type == SDL_EVENT_MOUSE_MOTION && dragging && !hud.wantCaptureMouse()) {
                const double sgn = ctrl.invert_pitch ? 1.0 : -1.0;
                head_yaw   = std::clamp(head_yaw + static_cast<double>(ev.motion.xrel) * 0.003, -1.30, 1.30);
                head_pitch = std::clamp(head_pitch + sgn * static_cast<double>(ev.motion.yrel) * 0.003, -0.95, 0.95);
            } else if (ev.type == SDL_EVENT_MOUSE_WHEEL && !hud.wantCaptureMouse()) {
                ctrl.vfov_deg = std::clamp(ctrl.vfov_deg * std::pow(0.85, static_cast<double>(ev.wheel.y)), 0.001, 90.0);
            }
        }

        if (ctrl.reset_requested || scene_dirty) {
            ctrl.reset_requested = false;
            uploadScenePreset();
        }
        if (ctrl.reset_position_req) {
            ctrl.reset_position_req = false;
            resetShipPose();
        }
        if (ctrl.recenter_head_req) {
            ctrl.recenter_head_req = false;
            head_yaw   = 0.0;
            head_pitch = 0.0;
        }

        // Poll continuous SDL3 Gamepad + Keyboard 6-DOF spaceship flight controls
        float rt_in = 0.0f, lt_in = 0.0f;
        float steer_yaw_in = 0.0f, steer_pitch_in = 0.0f, roll_in = 0.0f;
        float look_x_in = 0.0f, look_y_in = 0.0f;
        float strafe_x_in = 0.0f, strafe_y_in = 0.0f;

        if (gamepad) {
            tel.cockpit.gamepad_connected = true;
            const char* gname = SDL_GetGamepadName(gamepad);
            tel.cockpit.gamepad_name = gname ? gname : "SDL3 Gamepad";

            rt_in = applyTriggerDeadzone(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHT_TRIGGER));
            lt_in = applyTriggerDeadzone(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFT_TRIGGER));
            const float lx = applyStickDeadzone(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTX));
            const float ly = applyStickDeadzone(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_LEFTY));
            const float rx = applyStickDeadzone(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHTX));
            const float ry = applyStickDeadzone(SDL_GetGamepadAxis(gamepad, SDL_GAMEPAD_AXIS_RIGHTY));

            if (!ctrl.swap_sticks) {
                steer_yaw_in = lx; steer_pitch_in = ly;
                look_x_in    = rx; look_y_in      = ry;
            } else {
                steer_yaw_in = rx; steer_pitch_in = ry;
                look_x_in    = lx; look_y_in      = ly;
            }

            if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_LEFT_SHOULDER))  roll_in     -= 1.0f;
            if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER)) roll_in     += 1.0f;
            if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_UP))        strafe_y_in += 1.0f;
            if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_DOWN))      strafe_y_in -= 1.0f;
            if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_RIGHT))     strafe_x_in += 1.0f;
            if (SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_DPAD_LEFT))      strafe_x_in -= 1.0f;
        } else {
            tel.cockpit.gamepad_connected = false;
            tel.cockpit.gamepad_name.clear();
        }

        if (!hud.wantCaptureKeyboard()) {
            const bool* keys = SDL_GetKeyboardState(nullptr);
            if (keys) {
                if (keys[SDL_SCANCODE_W])      rt_in = std::max(rt_in, 1.0f);
                if (keys[SDL_SCANCODE_S])      lt_in = std::max(lt_in, 1.0f);
                if (keys[SDL_SCANCODE_A])      steer_yaw_in   = std::clamp(steer_yaw_in - 1.0f, -1.0f, 1.0f);
                if (keys[SDL_SCANCODE_D])      steer_yaw_in   = std::clamp(steer_yaw_in + 1.0f, -1.0f, 1.0f);
                if (keys[SDL_SCANCODE_Q])      roll_in        = std::clamp(roll_in - 1.0f, -1.0f, 1.0f);
                if (keys[SDL_SCANCODE_E])      roll_in        = std::clamp(roll_in + 1.0f, -1.0f, 1.0f);
                if (keys[SDL_SCANCODE_UP])     steer_pitch_in = std::clamp(steer_pitch_in - 1.0f, -1.0f, 1.0f);
                if (keys[SDL_SCANCODE_DOWN])   steer_pitch_in = std::clamp(steer_pitch_in + 1.0f, -1.0f, 1.0f);
                if (keys[SDL_SCANCODE_LEFT])   steer_yaw_in   = std::clamp(steer_yaw_in - 1.0f, -1.0f, 1.0f);
                if (keys[SDL_SCANCODE_RIGHT])  steer_yaw_in   = std::clamp(steer_yaw_in + 1.0f, -1.0f, 1.0f);
                if (keys[SDL_SCANCODE_SPACE] && ctrl.kinematics_mode == render::KinematicsMode::Inertial) {
                    strafe_y_in = std::clamp(strafe_y_in + 1.0f, -1.0f, 1.0f);
                }
                if (keys[SDL_SCANCODE_LCTRL]) {
                    strafe_y_in = std::clamp(strafe_y_in - 1.0f, -1.0f, 1.0f);
                }
            }
        }

        const double dt_clamped = std::clamp(dt_s, 0.0, 0.05);
        elapsed_s += dt_clamped;
        const double pitch_sgn  = ctrl.invert_pitch ? 1.0 : -1.0;

        // Left Stick + LB/RB: smooth 6-DOF angular momentum & fly-by-wire damping (zero gimbal lock)
        const double tgt_pitch =  pitch_sgn * static_cast<double>(steer_pitch_in) * ctrl.stick_sensitivity;
        const double tgt_yaw   = -static_cast<double>(steer_yaw_in) * ctrl.stick_sensitivity;
        const double tgt_roll  = -static_cast<double>(roll_in) * (ctrl.stick_sensitivity * 1.25);
        const double ang_blend = std::clamp(dt_clamped * 8.5, 0.02, 0.55);
        ang_vel.x += (tgt_pitch - ang_vel.x) * ang_blend;
        ang_vel.y += (tgt_yaw   - ang_vel.y) * ang_blend;
        ang_vel.z += (tgt_roll  - ang_vel.z) * ang_blend;

        if (glm::length(ang_vel) > 1e-6) {
            const glm::dquat q_yaw   = glm::angleAxis(ang_vel.y * dt_clamped, glm::dvec3(0.0, 1.0, 0.0));
            const glm::dquat q_pitch = glm::angleAxis(ang_vel.x * dt_clamped, glm::dvec3(1.0, 0.0, 0.0));
            const glm::dquat q_roll  = glm::angleAxis(ang_vel.z * dt_clamped, glm::dvec3(0.0, 0.0, -1.0));
            ship_q = glm::normalize(ship_q * q_yaw * q_pitch * q_roll);
        }

        // Right Stick: move pilot head / vision inside the 3D cockpit cabin
        if (std::abs(look_x_in) > 1e-5f || std::abs(look_y_in) > 1e-5f) {
            head_yaw   = std::clamp(head_yaw   + static_cast<double>(look_x_in) * ctrl.stick_sensitivity * 1.2 * dt_clamped, -1.35, 1.35);
            head_pitch = std::clamp(head_pitch + pitch_sgn * static_cast<double>(look_y_in) * ctrl.stick_sensitivity * 1.2 * dt_clamped, -0.95, 0.95);
        }

        // Smooth cockpit inertia sway + thrust G-kick for authentic moving-cabin sensation
        const float damp = static_cast<float>(std::clamp(dt_clamped * 7.5, 0.02, 0.45));
        sway_x       += (-steer_yaw_in - sway_x) * damp;
        sway_y       += (steer_pitch_in - sway_y) * damp;
        g_kick       += ((rt_in - lt_in * 0.65f) - g_kick) * damp;
        ship_roll_vis += ((-steer_yaw_in * 0.25f + roll_in * 0.45f) - ship_roll_vis) * damp;

        const glm::dvec3 ship_forward = glm::normalize(ship_q * glm::dvec3(0.0, 0.0, -1.0));
        const glm::dvec3 ship_right   = glm::normalize(ship_q * glm::dvec3(1.0, 0.0, 0.0));
        const glm::dvec3 ship_up      = glm::normalize(ship_q * glm::dvec3(0.0, 1.0, 0.0));

        // True 3D Einstein Relativistic 4-Velocity (u = gamma * beta in R^3; v < c always in ALL 3D directions!)
        const float net_thrust = rt_in - lt_in;
        if (ctrl.kinematics_mode == render::KinematicsMode::HyperbolicRocket) {
            if (ctrl.rocket_running) {
                ctrl.ship_tau_yr += dt_clamped * 0.25;
            }
            if (std::abs(net_thrust) > 1e-4f) {
                ctrl.ship_tau_yr = std::max(0.0, ctrl.ship_tau_yr + static_cast<double>(net_thrust) * 0.85 * dt_clamped);
            }
            const auto rs = physics::evaluateRindlerRearBeacon(ctrl.ship_tau_yr, ctrl.accel_g_ms2);
            ctrl.rapidity_eta = rs.eta;
            ctrl.earth_t_yr   = rs.t_earth_yr;
            active_scene.camera.t_obs_scene = rs.t_earth_yr;
        } else if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
            // Sync if user pressed "Full Stop" button in menu
            if (ctrl.rapidity_eta == 0.0 && glm::length(u_world) > 1e-6 && std::abs(net_thrust) < 1e-4f
                && std::abs(strafe_x_in) < 1e-4f && std::abs(strafe_y_in) < 1e-4f) {
                u_world = glm::dvec3(0.0);
            }

            // Compute 3D proper thrust vector in world space: RT forward, LT retro/reverse, D-Pad 3D strafe!
            const glm::dvec3 thrust_dir_vec = ship_forward * static_cast<double>(net_thrust)
                                            + ship_right   * (static_cast<double>(strafe_x_in) * 0.55)
                                            + ship_up      * (static_cast<double>(strafe_y_in) * 0.55);
            const double u_mag = glm::length(u_world);
            if (glm::length(thrust_dir_vec) > 1e-5) {
                // Multi-scale logarithmic proper-velocity throttle:
                //   0..2s RT: 1 km/s .. 500 km/s (crisp orbital flight around Jump Gate & Terra Nova!)
                //   2..5s RT: 0.01c .. 0.95c (Moon in ~2s, planetary cruise!)
                //   5..9s RT: gamma = 10 .. 500+ (Sun 1 AU in ~10s, Gargantua 4.2 AU in ~12s!)
                //   9..13s RT: gamma = 1,000 .. 100,000+ (interstellar light-year crossing!)
                const double accel = static_cast<double>(ctrl.thrust_sensitivity) * (0.00045 + 1.05 * u_mag);
                u_world += thrust_dir_vec * (accel * dt_clamped);
                const double new_mag = glm::length(u_world);
                constexpr double kMaxU = 250000.0; // Up to gamma = 250,000!
                if (new_mag > kMaxU) {
                    u_world *= (kMaxU / new_mag);
                }
            }

            // In Easy Fly-By-Wire mode, gently carve 3D velocity direction toward ship nose (or tail if flying backward)
            const double u_now = glm::length(u_world);
            if (!ctrl.uncoupled_drift && u_now > 1e-6 && std::abs(strafe_x_in) < 0.05f && std::abs(strafe_y_in) < 0.05f) {
                const glm::dvec3 u_hat   = u_world / u_now;
                const double     fwd_dot = glm::dot(u_hat, ship_forward);
                const glm::dvec3 target_dir = (fwd_dot >= -0.25) ? ship_forward : -ship_forward;
                const double     carve   = std::clamp(dt_clamped * (4.2 + 2.5 * static_cast<double>(rt_in)), 0.02, 0.45);
                const glm::dvec3 blended = u_hat * (1.0 - carve) + target_dir * carve;
                const double     blen    = glm::length(blended);
                if (blen > 1e-6) {
                    u_world = (blended / blen) * u_now;
                }
            }

            const double final_u = glm::length(u_world);
            ctrl.rapidity_eta = std::asinh(final_u);
            const auto rs = physics::stateFromRapidity(ctrl.rapidity_eta);
            ctrl.ship_tau_yr += dt_clamped * 1e-6;
            ctrl.earth_t_yr  += dt_clamped * 1e-6 * rs.gamma;
            active_scene.camera.t_obs_scene += dt_clamped * 4.0;
            if (active_scene.camera.t_obs_scene > 30.0) active_scene.camera.t_obs_scene = -30.0;
        } else {
            if (std::abs(net_thrust) > 1e-4f) {
                const double rate = static_cast<double>(ctrl.thrust_sensitivity) * (1.0 + 0.42 * ctrl.rapidity_eta);
                ctrl.rapidity_eta = std::clamp(ctrl.rapidity_eta + static_cast<double>(net_thrust) * rate * dt_clamped,
                                               0.0, 14.5087);
            }
            const auto rs = physics::stateFromRapidity(ctrl.rapidity_eta);
            ctrl.ship_tau_yr += dt_clamped * 1e-6;
            ctrl.earth_t_yr  += dt_clamped * 1e-6 * rs.gamma;
        }

        // Compose spaceship hull orientation with subtle visual bank & pilot head-look inside cabin
        const glm::dquat q_bank = glm::angleAxis(static_cast<double>(ship_roll_vis) * 0.35, glm::dvec3(0.0, 0.0, -1.0));
        const glm::dquat q_head = glm::angleAxis(-head_yaw, glm::dvec3(0.0, 1.0, 0.0))
                                * glm::angleAxis(head_pitch, glm::dvec3(1.0, 0.0, 0.0));
        const glm::dquat hull_q = glm::normalize(ship_q * q_bank);
        const glm::dquat cam_q  = glm::normalize(hull_q * q_head);

        // Apply EXACT 1:1 REAL EINSTEIN PROPER VELOCITY (c = 299,792.458 km/s) in FP64 kilometers!
        const auto cur_rs = physics::stateFromRapidity(ctrl.rapidity_eta);
        const bool near_home_gate = (glm::length(ship_pos_km) < 2500.0);
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
            const double u_len = glm::length(u_world);
            const glm::dvec3 vel_dir = (u_len > 1e-10) ? (u_world / u_len) : ship_forward;
            active_scene.camera.velocity_dir = vel_dir;

            if (ctrl.enable_spatial_flight && u_len > 1e-9) {
                // Exact Einstein proper speed: dx_km / d_tau = (gamma * beta) * c_km_s = u_world * 299,792.458 km/s!
                constexpr double kSpeedOfLightKmS = 299792.458;
                const glm::dvec3 dpos_km = u_world * (kSpeedOfLightKmS * dt_clamped);
                const double     ds_km   = glm::length(dpos_km);
                ship_pos_km += dpos_km;
                tel.cockpit.distance_travelled += ds_km;

                // Real parsec travel through 65,536-star 3D catalog (1 pc = 3.08567758e13 km)
                // Plus at very high gamma (> 20), smooth visual galactic cruise through 3D catalog stars
                const double real_dpc = ds_km / 3.0856775814913673e13;
                const double vis_dpc  = (cur_rs.gamma > 5.0)
                    ? (std::min(cur_rs.gamma * 0.008, 25.0) * static_cast<double>(ctrl.interstellar_pc_rate) * dt_clamped)
                    : 0.0;
                const double d_pc = std::max(real_dpc, vis_dpc);
                star_pos_pc += glm::vec3(vel_dir * d_pc);
                tel.cockpit.parsecs_travelled += d_pc;
                const float pc_dist = glm::length(star_pos_pc);
                if (pc_dist > 350.0f) {
                    star_pos_pc -= glm::normalize(star_pos_pc) * 700.0f;
                }
            }
            // Within 2,500 km of the Orbital Jump Gate, use local_origin = ship_pos_km for TLAS;
            // beyond 2,500 km, pure FP64 floating origin at (0,0,0) for zero jitter out to 100+ AU!
            active_scene.camera.local_origin = near_home_gate ? glm::vec3(ship_pos_km) : glm::vec3(0.0f);
            active_scene.camera.star_pos_pc  = star_pos_pc;
        } else {
            active_scene.camera.local_origin = glm::vec3(0.0f);
            active_scene.camera.star_pos_pc  = glm::vec3(0.0f);
        }

        // Feed real-time procedural stereo audio engine
        {
            const float rcs_mag = std::clamp(std::abs(steer_yaw_in) + std::abs(steer_pitch_in)
                                           + std::abs(roll_in) + std::abs(strafe_x_in) + std::abs(strafe_y_in),
                                             0.0f, 1.0f);
            const float rcs_pan = std::clamp(steer_yaw_in + roll_in + strafe_x_in * 0.6f, -1.0f, 1.0f);
            SpaceshipAudioParams ap{};
            ap.throttle_rt = rt_in;
            ap.brake_lt    = lt_in;
            ap.rcs_mag     = rcs_mag;
            ap.rcs_pan     = rcs_pan;
            ap.beta        = static_cast<float>(cur_rs.beta);
            ap.log_gamma   = static_cast<float>(std::log(std::max(cur_rs.gamma, 1.0)));
            ap.master_vol  = ctrl.audio_volume;
            ap.muted       = ctrl.audio_muted;
            audio.update(ap);
        }

        // Update camera orientation & Kraus-Zahn feature flags
        active_scene.camera.width        = cur_w;
        active_scene.camera.height       = cur_h;
        active_scene.camera.vfov_deg     = ctrl.vfov_deg;
        active_scene.camera.rapidity_eta = ctrl.rapidity_eta;
        active_scene.camera.forward      = glm::normalize(cam_q * glm::dvec3(0.0, 0.0, -1.0));
        active_scene.camera.right        = glm::normalize(cam_q * glm::dvec3(1.0, 0.0, 0.0));
        active_scene.camera.up           = glm::normalize(cam_q * glm::dvec3(0.0, 1.0, 0.0));

        // Project relativistic prograde (+v), retrograde (-v), ship heading/pitch, and 3D Nav Waypoints for HUD
        {
            const double aspect = static_cast<double>(cur_w) / std::max(1.0, static_cast<double>(cur_h));
            const double tan_y  = std::tan(0.5 * ctrl.vfov_deg * (3.14159265358979323846 / 180.0));
            const double tan_x  = tan_y * aspect;

            auto projectDir = [&](const glm::dvec3& dir, float& out_sx, float& out_sy,
                                  bool& out_in_front, bool& out_on_screen) {
                const double vz = glm::dot(dir, active_scene.camera.forward);
                out_in_front = (vz > 0.03);
                const double z_safe = std::max(std::abs(vz), 0.03);
                double nx = glm::dot(dir, active_scene.camera.right) / (z_safe * tan_x);
                double ny = glm::dot(dir, active_scene.camera.up)    / (z_safe * tan_y);
                if (!out_in_front) {
                    // Project behind-camera directions smoothly to the screen perimeter edge
                    const double r = std::max(std::hypot(nx, ny), 1e-4);
                    nx = (nx / r) * 1.15;
                    ny = (ny / r) * 1.15;
                }
                out_sx = static_cast<float>((nx * 0.5 + 0.5) * static_cast<double>(cur_w));
                out_sy = static_cast<float>((0.5 - ny * 0.5) * static_cast<double>(cur_h));
                out_on_screen = out_in_front && (std::abs(nx) <= 0.96 && std::abs(ny) <= 0.94);
            };

            const glm::dvec3 v_dir = glm::normalize(active_scene.camera.velocity_dir);
            bool dummy_f = false;
            projectDir( v_dir, tel.cockpit.prograde_sx,   tel.cockpit.prograde_sy,   dummy_f, tel.cockpit.prograde_visible);
            projectDir(-v_dir, tel.cockpit.retrograde_sx, tel.cockpit.retrograde_sy, dummy_f, tel.cockpit.retrograde_visible);

            // True ship galactic heading (0..360 deg) and nose pitch (-90..+90 deg)
            const double h_rad = std::atan2(ship_forward.x, -ship_forward.z);
            double h_deg = h_rad * (180.0 / 3.14159265358979323846);
            if (h_deg < 0.0) h_deg += 360.0;
            tel.cockpit.ship_heading_deg = static_cast<float>(h_deg);
            tel.cockpit.ship_pitch_rad   = static_cast<float>(std::asin(std::clamp(ship_forward.y, -1.0, 1.0)));

            // 3D Diegetic Nav Waypoints in real kilometers / AU (with exact forward relativistic aberration!)
            tel.cockpit.nav_markers.clear();
            if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
                struct Landmark { const char* name; glm::dvec3 pos_km; uint8_t kind; };
                static constexpr std::array<Landmark, 7> kLandmarks = {{
                    {"JUMP GATE",           {      0.0,       0.0,        -1.8}, 0},
                    {"TERRA NOVA",          {  -9400.0,   -3200.0,    -19500.0}, 1},
                    {"LUNA",                { 125000.0,   36000.0,   -362000.0}, 1},
                    {"ARES IV",             {  26.0e6,    -8.5e6,     -73.0e6 }, 1},
                    {"HELIOS PRIME (SUN)",  { -56.0e6,    28.0e6,    -135.9e6 }, 0},
                    {"GARGANTUA (SGR A*)",  { 205.0e6,    72.0e6,    -592.0e6 }, 2},
                    {"ORION NEBULA",        {      0.0,       0.0,   -1800.0e6}, 2},
                }};

                int   best_lock_idx = -1;
                float best_lock_px  = 220.0f; // Auto-lock target closest to reticle within 220 px
                const float cx = static_cast<float>(cur_w) * 0.5f;
                const float cy = static_cast<float>(cur_h) * 0.5f;

                for (size_t i = 0; i < kLandmarks.size(); ++i) {
                    const auto& lm = kLandmarks[i];
                    const glm::dvec3 rel = lm.pos_km - ship_pos_km;
                    const double dist = glm::length(rel);
                    if (dist < 0.05) continue;
                    const glm::dvec3 d_rest = rel / dist;

                    glm::dvec3 d_obs = d_rest;
                    double dop = 1.0;
                    if (cur_rs.beta > 1e-6 && ctrl.opt_aberration) {
                        const double cw = glm::dot(d_rest, v_dir);
                        const glm::dvec3 d_perp = d_rest - cw * v_dir;
                        const double one_p = (cw >= 0.0)
                            ? (1.0 + cur_rs.beta * cw)
                            : std::fma(cur_rs.beta, 1.0 + cw, cur_rs.one_minus_beta);
                        const double safe_op = std::max(one_p, 1e-12);
                        dop = cur_rs.gamma * safe_op;
                        d_obs = glm::normalize(((cw + cur_rs.beta) / safe_op) * v_dir
                                             + d_perp / (cur_rs.gamma * safe_op));
                    }

                    render::NavMarker3D m{};
                    m.name    = lm.name;
                    m.dist_km = dist;
                    m.doppler = static_cast<float>(dop);
                    m.kind    = lm.kind;
                    projectDir(d_obs, m.sx, m.sy, m.in_front, m.on_screen);

                    if (m.on_screen) {
                        const float dpx = std::hypot(m.sx - cx, m.sy - cy);
                        if (dpx < best_lock_px) {
                            best_lock_px  = dpx;
                            best_lock_idx = static_cast<int>(tel.cockpit.nav_markers.size());
                        }
                    }
                    tel.cockpit.nav_markers.push_back(std::move(m));
                }
                if (best_lock_idx >= 0) {
                    tel.cockpit.nav_markers[static_cast<size_t>(best_lock_idx)].is_locked = true;
                }
            }

            tel.cockpit.throttle_rt    = rt_in;
            tel.cockpit.brake_lt       = lt_in;
            tel.cockpit.net_thrust     = net_thrust;
            tel.cockpit.steer_x        = steer_yaw_in;
            tel.cockpit.steer_y        = steer_pitch_in;
            tel.cockpit.ship_roll_rad  = ship_roll_vis;
            tel.cockpit.head_yaw_rad   = static_cast<float>(head_yaw);
            tel.cockpit.head_pitch_rad = static_cast<float>(head_pitch);
            tel.cockpit.cabin_sway_x   = sway_x;
            tel.cockpit.cabin_sway_y   = sway_y;
            tel.cockpit.cabin_g_kick   = g_kick;
            tel.cockpit.reverse_flight = (cur_rs.beta > 0.0005) && (glm::dot(v_dir, ship_forward) < -0.25);
            tel.cockpit.ship_pos       = glm::vec3(ship_pos_km);
            tel.cockpit.star_pos_pc    = star_pos_pc;
        }

        uint32_t rflags = 0u;
        if (ctrl.opt_aberration)    rflags |= physics::kRelFlagAberration;
        if (ctrl.opt_doppler_shift) rflags |= physics::kRelFlagDopplerShift;
        if (ctrl.opt_beaming_d4)    rflags |= physics::kRelFlagBeamingD4;
        if (ctrl.opt_finite_light)  rflags |= physics::kRelFlagFiniteLightTime;
        if (ctrl.opt_surface_grid)  rflags |= physics::kRelFlagSurfaceGridTex;
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
            rflags |= physics::kRelFlagRichVisuals;
        }
        active_scene.camera.rel_flags = rflags;

        // Wait for current frame-in-flight fence
        vkWaitForFences(ctx.device(), 1, &in_flight_fences[frame_idx], VK_TRUE, UINT64_MAX);
        if (total_frames >= kFramesInFlight) {
            tel.timings = profilers[frame_idx].resolve();
        }
        tel.hdr_info = swapchain.info();
        tel.vram_mb  = queryVramMB(ctx);

        // Read back lightweight telemetry periodically (every 8 frames to keep GPU pipeline stall-free)
        if ((total_frames % 8u) == 0u && total_frames > 0u) {
            core::readbackDeviceBuffer(ctx, probe_buf, &tel.probe, sizeof(tel.probe));
            tel.exposure          = post_hdr.readbackExposure();
            tel.hist_256          = post_hdr.readbackHistogram256();
            tel.active_ssaa_tiles = ctrl.enable_ssaa ? ssaa_pass.readbackActiveTileCount() : 0u;
            tel.star_stats        = ctrl.enable_stars ? star_pipe.readbackStats() : render::StarPipelineStats{};
        }

        uint32_t sc_img_idx = 0;
        VkResult acq = swapchain.acquireNextImage(img_avail_sems[frame_idx], sc_img_idx);
        if (acq == VK_ERROR_OUT_OF_DATE_KHR) {
            SDL_GetWindowSizeInPixels(window, &pix_w, &pix_h);
            cur_w = static_cast<uint32_t>(std::max(1, pix_w));
            cur_h = static_cast<uint32_t>(std::max(1, pix_h));
            swapchain.recreate(cur_w, cur_h);
            cur_w = swapchain.info().extent.width;
            cur_h = swapchain.info().extent.height;
            recreateTargets(cur_w, cur_h);
            continue;
        }
        if (acq != VK_SUCCESS && acq != VK_SUBOPTIMAL_KHR) {
            break;
        }

        vkResetFences(ctx.device(), 1, &in_flight_fences[frame_idx]);

        // Build ImGui HUD frame
        hud.beginFrame();
        hud.buildScientificHud(ctrl, tel);

        VkCommandBuffer cmd = cmds[frame_idx];
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer(cmd, &bi);

        profilers[frame_idx].reset(cmd);

        // FP64 floating-origin update of planetary & star spheres inline in command buffer (< 1 us, zero jitter!)
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace && cur_sph_count > 0) {
            std::vector<physics::AnalyticSphere> shifted = active_scene.spheres;
            const glm::dvec3 origin_shift = ship_pos_km - glm::dvec3(active_scene.camera.local_origin);
            for (auto& sp : shifted) {
                const glm::dvec3 rel(sp.center_d[0] - origin_shift.x,
                                     sp.center_d[1] - origin_shift.y,
                                     sp.center_d[2] - origin_shift.z);
                sp.center[0]   = static_cast<float>(rel.x);
                sp.center[1]   = static_cast<float>(rel.y);
                sp.center[2]   = static_cast<float>(rel.z);
                sp.center_d[0] = rel.x;
                sp.center_d[1] = rel.y;
                sp.center_d[2] = rel.z;
            }
            {
                VkMemoryBarrier2 pre_u{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                                       VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT,
                                       VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &pre_u, 0, nullptr, 0, nullptr};
                vkCmdPipelineBarrier2(cmd, &dep);
            }
            vkCmdUpdateBuffer(cmd, sph_buf.buffer, 0,
                              static_cast<VkDeviceSize>(cur_sph_count) * sizeof(physics::AnalyticSphere),
                              shifted.data());
            {
                VkMemoryBarrier2 post_u{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                                        VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT};
                VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &post_u, 0, nullptr, 0, nullptr};
                vkCmdPipelineBarrier2(cmd, &dep);
            }
        }

        const bool active_has_tlas = bvh.hasTlas()
            && (ctrl.scene_preset != render::InteractiveScenePreset::MixedSpace || near_home_gate);
        const uint32_t active_mg_count =
            (ctrl.scene_preset != render::InteractiveScenePreset::MixedSpace || near_home_gate) ? cur_mg_count : 0u;

        const auto pc = physics::buildCameraBoostPC(
            active_scene.camera,
            sph_buf.bda, cur_sph_count,
            star_buf.bda, cur_star_count,
            active_has_tlas,
            mg_buf.bda, active_mg_count,
            probe_buf.bda);
        const auto tlas_arr = bvh.tlasArray();

        auto linBarrier = [](VkCommandBuffer c) {
            VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                               VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                               VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
            vkCmdPipelineBarrier2(c, &dep);
        };

        // 1. Primary Ray-Query (Wave32)
        const uint32_t p_ray = profilers[frame_idx].beginPass(cmd, "primary_ray_wave32");
        primary_pass.dispatch(cmd, tlas_arr, linear_img.view, diag_img.view, ssaa_aux_img.view, spec, pc);
        profilers[frame_idx].endPass(cmd, p_ray);

        const bool use_ssaa      = ctrl.enable_ssaa && (ctrl.scene_preset != render::InteractiveScenePreset::CmbExtreme);
        const bool use_nebula    = ctrl.enable_nebula && (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace);
        const bool use_stars     = ctrl.enable_stars && (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace);
        const bool use_blackhole = (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace);

        if (use_ssaa || use_nebula || use_stars || use_blackhole) {
            core::transitionImage(cmd, diag_img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        }

        if (use_ssaa) {
            core::transitionImage(cmd, ssaa_aux_img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            linBarrier(cmd);
            const uint32_t p_ssaa = profilers[frame_idx].beginPass(cmd, "ssaa_adaptive_4x4");
            ssaa_pass.dispatch(cmd, tlas_arr, ssaa_aux_img.view, diag_img.view, linear_img.view, spec, pc, 20.0f);
            profilers[frame_idx].endPass(cmd, p_ssaa);
            core::transitionImage(cmd, ssaa_aux_img.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }

        const auto vision = render::getVisionProfile(ctrl.vision_mode);

        if (use_nebula) {
            linBarrier(cmd);
            const uint32_t p_neb = profilers[frame_idx].beginPass(cmd, "nebula_vdb_wave32");
            // Exact FP64 floating-origin shift of the 4.5-AU Orion Nebula AABB relative to ship_pos_km!
            const glm::vec3 neb_min = glm::vec3(glm::dvec3(active_scene.nebula_box_min) - ship_pos_km);
            const glm::vec3 neb_max = glm::vec3(glm::dvec3(active_scene.nebula_box_max) - ship_pos_km);
            const float dust_sigma_scaled = 0.06f * (64.0f / 480.0e6f); // Scale-invariant optical extinction over 3.2 AU!
            nebula_pass.dispatch(cmd, active_scene.camera, neb_min, neb_max,
                                 diag_img.view, linear_img.view,
                                 active_scene.nebula_gain * vision.nebula_gain_mult, dust_sigma_scaled);
            profilers[frame_idx].endPass(cmd, p_neb);
        }

        if (use_stars) {
            linBarrier(cmd);
            const uint32_t p_st = profilers[frame_idx].beginPass(cmd, "star_catalog_wave64");
            const float star_gain = vision.star_gain_scale * ctrl.star_brightness_mult;
            star_pipe.dispatch(cmd, active_scene.camera, bb_lut_img.view, bb_sampler,
                               diag_img.view, linear_img.view, vision.ev_cull_floor, star_gain);
            profilers[frame_idx].endPass(cmd, p_st);
        }

        if (use_blackhole) {
            linBarrier(cmd);
            const uint32_t p_bh = profilers[frame_idx].beginPass(cmd, "blackhole_gr_wave32");
            render::BlackHoleRenderParams bhp{};
            bhp.ship_pos_km   = ship_pos_km;
            bhp.bh_world_km   = { 205.0e6,   72.0e6,  -592.0e6}; // Gargantua / Sgr A* at 4.21 AU (630M km)
            bhp.bh_rs_km      = 12.0e6;                          // Exact Sgr A* Schwarzschild radius = 12,000,000 km!
            bhp.sun0_world_km = { -56.0e6,   28.0e6,  -135.9e6}; // Helios Prime at 1.000 AU (149.6M km)
            bhp.sun0_rad_km   = 696340.0;                        // Exact Solar radius = 696,340 km (109x Earth!)
            bhp.sun0_temp     = 5778.0f;
            bhp.sun1_world_km = { 950.0e6, -320.0e6, -2500.0e6}; // Rigel Beacon at 18.0 AU (2.7B km)
            bhp.sun1_rad_km   = 54.0e6;                          // 78 solar radii blue supergiant!
            bhp.sun1_temp     = 12500.0f;
            bhp.time_s        = static_cast<float>(elapsed_s);
            bhp.mw_gain       = (ctrl.vision_mode == render::VisionAdaptationMode::HumanEyeCockpitDay) ? 0.04f
                              : (ctrl.vision_mode == render::VisionAdaptationMode::Astrophotography)   ? 0.28f
                                                                                                       : 0.13f;
            blackhole_pass.dispatch(cmd, active_scene.camera, diag_img.view,
                                    bb_lut_img.view, bb_sampler, linear_img.view, bhp);
            profilers[frame_idx].endPass(cmd, p_bh);
        }

        if (use_ssaa || use_nebula || use_stars || use_blackhole) {
            core::transitionImage(cmd, diag_img.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        }

        // 1b. Next-Gen 3D PBR Ray-Marched Starship Bridge Cockpit + Holographic Canopy (linear HDR)
        if (ctrl.enable_cockpit_hud) {
            linBarrier(cmd);
            const uint32_t p_ck = profilers[frame_idx].beginPass(cmd, "cockpit_3d_pbr");

            // Head-look camera basis in ship-local cabin coordinates
            const glm::dquat q_head_local = glm::angleAxis(-head_yaw, glm::dvec3(0.0, 1.0, 0.0))
                                          * glm::angleAxis(head_pitch, glm::dvec3(1.0, 0.0, 0.0));
            const glm::dvec3 h_fwd   = glm::normalize(q_head_local * glm::dvec3(0.0, 0.0, -1.0));
            const glm::dvec3 h_right = glm::normalize(q_head_local * glm::dvec3(1.0, 0.0, 0.0));
            const glm::dvec3 h_up    = glm::normalize(q_head_local * glm::dvec3(0.0, 1.0, 0.0));

            // Velocity vector transformed into ship-local coordinates (for 3D holo prograde & warp dust)
            const glm::dvec3 vel_ship = glm::normalize(glm::inverse(hull_q) * active_scene.camera.velocity_dir);

            // Physical pilot eye position inside 3D cabin: G-force recoil + banking sway + subtle engine micro-vibration
            const float vib = (rt_in * 0.0028f + lt_in * 0.0018f);
            const float vx  = vib * std::sin(static_cast<float>(elapsed_s) * 47.0f);
            const float vy  = vib * std::cos(static_cast<float>(elapsed_s) * 61.0f);
            const glm::vec3 eye_pos(
                sway_x * 0.032f + vx,
                0.155f + sway_y * 0.024f + vy,
                0.16f + g_kick * 0.048f);

            const double aspect = static_cast<double>(cur_w) / std::max(1.0, static_cast<double>(cur_h));
            const double tan_y  = std::tan(0.5 * ctrl.vfov_deg * (3.14159265358979323846 / 180.0));
            const double tan_x  = tan_y * aspect;

            render::CockpitRenderParams cp{};
            cp.width           = cur_w;
            cp.height          = cur_h;
            cp.tan_half_fov_x  = static_cast<float>(tan_x);
            cp.tan_half_fov_y  = static_cast<float>(tan_y);
            cp.head_fwd        = glm::vec3(h_fwd);
            cp.head_right      = glm::vec3(h_right);
            cp.head_up         = glm::vec3(h_up);
            cp.head_eye_pos    = eye_pos;
            cp.vel_in_ship     = glm::vec3(vel_ship);
            cp.beta            = static_cast<float>(cur_rs.beta);
            cp.gamma           = static_cast<float>(cur_rs.gamma);
            cp.throttle_rt     = rt_in;
            cp.brake_lt        = lt_in;
            cp.time_s          = static_cast<float>(elapsed_s);
            cp.ship_roll       = ship_roll_vis;
            cp.ship_pitch      = static_cast<float>(ang_vel.x);
            cp.rcs_yaw         = steer_yaw_in;
            cp.enable_cockpit  = true;
            cp.enable_dust     = (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace);
            cp.uncoupled_drift = ctrl.uncoupled_drift;

            cockpit_pass.dispatch(cmd, linear_img.view,
                                  post_hdr.exposureBuffer(), post_hdr.exposureBufferSize(), cp);
            profilers[frame_idx].endPass(cmd, p_ck);
        }

        // 2. Post-HDR (64-Stop EV Histogram + Stockham FFT Bloom + ACES RGC/AgX or ACES 2.0)
        core::transitionImage(cmd, linear_img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

        render::PostHdrSettings post_cfg{};
        post_cfg.width              = cur_w;
        post_cfg.height             = cur_h;
        post_cfg.manual_exposure    = ctrl.manual_ev_lock ? std::exp2(-ctrl.manual_ev) : 0.0f;
        post_cfg.max_exposure_scale = vision.max_exposure_scale;
        post_cfg.adapt_alpha        = (total_frames < 2u)
                                    ? 1.0f
                                    : static_cast<float>(std::clamp(dt_s * vision.adapt_rate_hz, 0.015, 0.25));
        post_cfg.bloom_strength  = ctrl.bloom_strength;
        post_cfg.peak_nits       = swapchain.info().peak_nits;
        post_cfg.color_mode      = ctrl.color_mode;
        post_cfg.output_encoding = swapchain.info().output_encoding;
        post_cfg.enable_bloom    = ctrl.enable_bloom;

        post_hdr.dispatch(cmd, &profilers[frame_idx], linear_img.view, display_img.view, post_cfg);

        core::transitionImage(cmd, linear_img.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        // 3. Blit HDR/SDR encoded display_img -> swapchain image
        VkImage sc_img = swapchain.image(sc_img_idx);
        core::transitionImage(cmd, display_img.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);
        core::transitionImage(cmd, sc_img, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT);

        VkImageBlit2 blit{};
        blit.sType = VK_STRUCTURE_TYPE_IMAGE_BLIT_2;
        blit.srcSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.srcOffsets[1]  = {static_cast<int32_t>(cur_w), static_cast<int32_t>(cur_h), 1};
        blit.dstSubresource = {VK_IMAGE_ASPECT_COLOR_BIT, 0, 0, 1};
        blit.dstOffsets[1]  = {static_cast<int32_t>(cur_w), static_cast<int32_t>(cur_h), 1};
        VkBlitImageInfo2 blit_info{VK_STRUCTURE_TYPE_BLIT_IMAGE_INFO_2, nullptr,
                                   display_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                                   sc_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                                   1, &blit, VK_FILTER_NEAREST};
        vkCmdBlitImage2(cmd, &blit_info);

        core::transitionImage(cmd, display_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        // 4. Dear ImGui Scientific HUD over Vulkan 1.4 Dynamic Rendering
        core::transitionImage(cmd, sc_img, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL,
                              VK_PIPELINE_STAGE_2_BLIT_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT,
                              VK_ACCESS_2_COLOR_ATTACHMENT_READ_BIT | VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT);

        hud.renderDynamic(cmd, swapchain.imageView(sc_img_idx), swapchain.info().extent);

        core::transitionImage(cmd, sc_img, VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL, VK_IMAGE_LAYOUT_PRESENT_SRC_KHR,
                              VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, VK_ACCESS_2_COLOR_ATTACHMENT_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_BOTTOM_OF_PIPE_BIT, VK_ACCESS_2_NONE);

        vkEndCommandBuffer(cmd);

        VkSemaphoreSubmitInfo wait_si{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                      img_avail_sems[frame_idx], 0,
                                      VK_PIPELINE_STAGE_2_COLOR_ATTACHMENT_OUTPUT_BIT, 0};
        VkCommandBufferSubmitInfo cmd_si{VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO, nullptr, cmd, 0};
        VkSemaphoreSubmitInfo sig_si{VK_STRUCTURE_TYPE_SEMAPHORE_SUBMIT_INFO, nullptr,
                                     render_done_sems[sc_img_idx], 0,
                                     VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT, 0};
        VkSubmitInfo2 sub2{VK_STRUCTURE_TYPE_SUBMIT_INFO_2, nullptr, 0,
                           1, &wait_si, 1, &cmd_si, 1, &sig_si};
        vkQueueSubmit2(ctx.computeQueue(), 1, &sub2, in_flight_fences[frame_idx]);

        const VkResult pres = swapchain.present(render_done_sems[sc_img_idx], sc_img_idx);
        if (pres == VK_ERROR_OUT_OF_DATE_KHR || pres == VK_SUBOPTIMAL_KHR) {
            SDL_GetWindowSizeInPixels(window, &pix_w, &pix_h);
            cur_w = static_cast<uint32_t>(std::max(1, pix_w));
            cur_h = static_cast<uint32_t>(std::max(1, pix_h));
            swapchain.recreate(cur_w, cur_h);
            cur_w = swapchain.info().extent.width;
            cur_h = swapchain.info().extent.height;
            recreateTargets(cur_w, cur_h);
        }

        // Trigger automatic capture on last smoke frame if RELSIM_SMOKE_CAPTURE=1
        if (opts.smoke_frames > 0u && total_frames + 1u == opts.smoke_frames
            && std::getenv("RELSIM_SMOKE_CAPTURE") != nullptr) {
            ctrl.capture_request = true;
        }

        // One-click linear .EXR + sRGB .PNG capture
        if (ctrl.capture_request) {
            ctrl.capture_request = false;
            vkDeviceWaitIdle(ctx.device());
            const size_t npix = static_cast<size_t>(cur_w) * cur_h;
            std::vector<float> lin_rb(npix * 4);
            core::readbackImage2D(ctx, linear_img, VK_IMAGE_LAYOUT_GENERAL,
                                  lin_rb.data(), lin_rb.size() * sizeof(float));

            // Refresh exact GPU exposure right before PNG tone-preview conversion
            std::vector<uint8_t> png_rb(npix * 4, 255);
            tel.exposure = post_hdr.readbackExposure();
            const float ex = std::max(tel.exposure.exposure_scale, 1e-12f);
            for (size_t i = 0; i < npix; ++i) {
                const float X = lin_rb[i * 4 + 0] * ex;
                const float Y = lin_rb[i * 4 + 1] * ex;
                const float Z = lin_rb[i * 4 + 2] * ex;
                float rgb[3] = {
                    std::max(0.0f,  3.2404542f * X - 1.5371385f * Y - 0.4985314f * Z),
                    std::max(0.0f, -0.9692660f * X + 1.8760108f * Y + 0.0415560f * Z),
                    std::max(0.0f,  0.0556434f * X - 0.2040259f * Y + 1.0572252f * Z),
                };
                for (int c = 0; c < 3; ++c) {
                    const float m = rgb[c] / (rgb[c] + 1.0f);
                    const float s = (m <= 0.0031308f) ? (12.92f * m) : (1.055f * std::pow(m, 1.0f / 2.4f) - 0.055f);
                    png_rb[i * 4 + c] = static_cast<uint8_t>(std::clamp(s * 255.0f, 0.0f, 255.0f));
                }
            }

            verify::VerifyReport cap{};
            cap.all_passed        = true;
            cap.device            = ctx.limits();
            cap.vram_allocated_mb = queryVramMB(ctx);
            verify::GateTile t{};
            t.title          = "INTERACTIVE CAPTURE";
            t.subtitle       = swapchain.info().mode_label;
            t.passed         = true;
            t.width          = cur_w;
            t.height         = cur_h;
            t.linear_rgba32f = std::move(lin_rb);
            t.srgb_rgba8     = std::move(png_rb);
            t.timings        = tel.timings;
            cap.tiles.push_back(std::move(t));
            verify::writeVerificationArtifacts(opts.output_dir + "/capture", cap);
            ctrl.last_capture_msg = "Saved to " + opts.output_dir + "/capture/";
        }

        frame_idx = (frame_idx + 1u) % kFramesInFlight;
        ++total_frames;
        if (opts.smoke_frames > 0u && total_frames >= opts.smoke_frames) {
            running = false;
        }
    }

    vkDeviceWaitIdle(ctx.device());
    const uint32_t vvl_errs = ctx.validationErrorCount();
    std::fprintf(stdout, "[interactive] Rendered %u frames (%s) | VVL errors=%u\n",
                 total_frames, swapchain.info().mode_label.c_str(), vvl_errs);

    for (auto& s : render_done_sems) vkDestroySemaphore(ctx.device(), s, nullptr);
    for (uint32_t i = 0; i < kFramesInFlight; ++i) {
        profilers[i].shutdown();
        vkDestroyFence(ctx.device(), in_flight_fences[i], nullptr);
        vkDestroySemaphore(ctx.device(), img_avail_sems[i], nullptr);
    }
    vkDestroyCommandPool(ctx.device(), frame_pool, nullptr);

    core::destroyBuffer(ctx, mg_buf);
    core::destroyBuffer(ctx, star_buf);
    core::destroyBuffer(ctx, sph_buf);
    core::destroyBuffer(ctx, probe_buf);
    core::destroyImage(ctx, display_img);
    core::destroyImage(ctx, ssaa_aux_img);
    core::destroyImage(ctx, diag_img);
    core::destroyImage(ctx, linear_img);

    post_hdr.shutdown();
    cockpit_pass.shutdown();
    blackhole_pass.shutdown();
    nebula_pass.shutdown();
    star_pipe.shutdown();
    ssaa_pass.shutdown();
    primary_pass.shutdown();
    atmo_lut.shutdown();
    bvh.shutdown();
    vkDestroySampler(ctx.device(), sky_sampler, nullptr);
    vkDestroySampler(ctx.device(), surf_sampler, nullptr);
    vkDestroySampler(ctx.device(), bb_sampler, nullptr);
    core::destroyImage(ctx, surf_tex_img);
    core::destroyImage(ctx, dust_oct_img);
    core::destroyImage(ctx, cmb_oct_img);
    core::destroyImage(ctx, mat16_img);
    core::destroyImage(ctx, bb_lut_img);

    audio.shutdown();
    if (gamepad) {
        SDL_CloseGamepad(gamepad);
        gamepad = nullptr;
    }
    hud.shutdown();
    swapchain.shutdown();
    ctx.shutdown();
    SDL_DestroyWindow(window);
    SDL_Quit();
    return (vvl_errs == 0) ? 0 : 1;
#endif
}

} // namespace relsim::app
