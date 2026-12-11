#include "app/interactive_app.hpp"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <glm/gtc/matrix_transform.hpp>
#include <glm/gtc/quaternion.hpp>

#if RELSIM_HAS_SDL3
#include <SDL3/SDL.h>
#include <SDL3/SDL_vulkan.h>
#endif

#include "app/elite_gameplay.hpp"
#include "app/flight_controls.hpp"
#include "app/spaceship_audio.hpp"
#include "render/exploration_map.hpp"
#include "core/ktx2_loader.hpp"
#include "core/swapchain_hdr.hpp"
#include "core/timestamp_profiler.hpp"
#include "core/vk_context.hpp"
#include "core/runtime_paths.hpp"
#include "core/vma_allocator.hpp"
#include "physics/relativity_fp64.hpp"
#include "render/atmosphere_lut.hpp"
#include "render/blackhole_pass.hpp"
#include "render/bvh_manager.hpp"
#include "render/cockpit_pass.hpp"
#include "render/hud_imgui.hpp"
#include "render/mesh_builder.hpp"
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
float applyStickDeadzone(int16_t raw, float deadzone = 0.085f) {
    const float v = std::clamp(static_cast<float>(raw) / 32767.0f, -1.0f, 1.0f);
    const float a = std::abs(v);
    if (a <= deadzone) return 0.0f;
    const float norm = (a - deadzone) / (1.0f - deadzone);
    // Smooth quadratic-blended curve for crisp micro-adjustments + fast full deflection
    const float shaped = norm * (0.65f + 0.35f * norm);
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

std::vector<physics::AnalyticSphere> systemSpheres(const explore::System& system) {
    using explore::Kind;
    std::vector<physics::AnalyticSphere> spheres;
    const auto& sun = system.bodies[system.primary];
    for (const auto& body : system.bodies) {
        if (body.kind == Kind::Star) {
            spheres.push_back(makeStarSphere(body.km, body.radius, body.temperature, 0.7f));
            continue;
        }
        uint32_t material = 0;
        switch (body.kind) {
        case Kind::Ocean: material = 201; break;
        case Kind::Rock: material = 100; break;
        case Kind::Desert: material = 102; break;
        case Kind::Ice: material = 103; break;
        case Kind::Gas: material = 204; break;
        case Kind::RingedGas: material = 207; break;
        case Kind::IceGiant: material = 205; break;
        case Kind::Cloud: material = 206; break;
        default: continue; // The gate, nebula and black hole have dedicated passes.
        }
        auto sphere = makeWorldSphere(body.km, body.radius, glm::vec3(1), material);
        const auto light = glm::normalize(sun.km - body.km);
        for (int axis = 0; axis < 3; ++axis) sphere.light_dir[axis] = float(light[axis]);
        sphere.surface_seed = (body.seed & 0x00ffffffu) | (body.settled ? 0x80000000u : 0u);
        spheres.push_back(sphere);
    }
    return spheres;
}

// A cube-face grid keeps nearby rocks and vegetation anchored as the ship moves.
constexpr int sceneryRadius = 3;
constexpr int sceneryCapacity = 4 * (2 * sceneryRadius + 1) * (2 * sceneryRadius + 1);
void appendSurfaceScenery(std::vector<physics::AnalyticSphere>& spheres, const explore::System& system,
                          const glm::dvec3& eye) {
    for (const auto& body : system.bodies) {
        if (!explore::hasSurface(body.kind)) continue;
        const auto local = eye - body.km;
        const double distance = glm::length(local);
        if (distance < 1 || distance > body.radius + 10) continue;
        const auto radial = local / distance;
        if (distance - explore::surfaceRadius(body, radial) > 0.35) continue;
        const auto a = glm::abs(radial);
        const int face = a.x >= a.y && a.x >= a.z ? 0 : (a.y >= a.z ? 1 : 2);
        const int x = (face + 1) % 3, y = (face + 2) % 3;
        const double cells = body.radius / 0.036; // About 36 m between samples at a face center.
        const int ix = int(std::floor(radial[x] / a[face] * cells));
        const int iy = int(std::floor(radial[y] / a[face] * cells));
        const auto light = glm::normalize(system.bodies[system.primary].km - body.km);
        for (int j = iy - sceneryRadius; j <= iy + sceneryRadius; ++j) {
            for (int i = ix - sceneryRadius; i <= ix + sceneryRadius; ++i) {
                uint32_t seed = body.seed ^ (uint32_t(i) * 0x9e3779b9u) ^ (uint32_t(j) * 0x85ebca6bu)
                                ^ (uint32_t(face + (radial[face] < 0 ? 3 : 0)) * 0xc2b2ae35u);
                auto random = [&]() {
                    seed ^= seed >> 16; seed *= 0x7feb352du; seed ^= seed >> 15; seed *= 0x846ca68bu;
                    return double(seed ^ (seed >> 16)) / 4294967296.0;
                };
                glm::dvec3 dir(0);
                dir[face] = std::copysign(1.0, radial[face]);
                dir[x] = (i + 0.15 + random() * 0.7) / cells;
                dir[y] = (j + 0.15 + random() * 0.7) / cells;
                dir = glm::normalize(dir);
                const double surface = explore::surfaceRadius(body, dir);
                if (body.kind == explore::Kind::Ocean && surface <= body.radius + 0.001) continue;
                const auto ground = body.km + surface * dir;
                const double size = 0.55 + random();
                auto prop = [&](uint32_t mat, double height, double radius, glm::dvec3 branch = {}) {
                    auto sp = makeWorldSphere(ground + (dir * height + branch) * size,
                                              radius * size, glm::vec3(dir), mat);
                    sp.surface_seed = seed;
                    for (int axis = 0; axis < 3; ++axis) sp.light_dir[axis] = float(light[axis]);
                    spheres.push_back(sp);
                };
                bool woodland = body.kind == explore::Kind::Ocean && std::abs(dir.y) < 0.88 && random() < 0.68;
                if (woodland) {
                    auto east = glm::normalize(glm::cross(dir, glm::dvec3(0,1,0)));
                    auto north = glm::cross(dir,east);
                    double azimuth = random() * 6.283185307;
                    auto limb = east*std::cos(azimuth) + north*std::sin(azimuth);
                    prop(32, 0.0020, 0.00050);
                    prop(33, 0.0056, 0.0020);
                    prop(33, 0.0041, 0.00165, limb*0.00145);
                    prop(33, 0.0044, 0.00178, -limb*0.00117 + north*0.0006);
                } else {
                    prop(31, 0.00045, 0.0018);  // Weathered outcrop
                }
            }
        }
        return;
    }
}

struct InteractiveBlasSet {
    uint32_t cube_idx       = 0;
    uint32_t starship_idx   = 0;
    uint32_t coriolis_idx   = 0;
    uint32_t jump_gate_idx  = 0;
    uint32_t asteroid0_idx  = 0;
    uint32_t asteroid1_idx  = 0;
};

inline uint32_t packMeshCustomId(uint32_t blas_idx, uint32_t kind, uint32_t seq) {
    return ((blas_idx & 0xFu) << 12u) | ((kind & 0xFu) << 8u) | (seq & 0xFFu);
}

// Real 1:1 Astrophysical Scale Star System (1 scene unit = 1 real kilometer, FP64 floating origin!)
// - Sculpted Beveled Jump Gate Super-Ring (850 m radius at 2.4 km)
// - Elite-style Beveled Coriolis Mega-Station (1.3 km across at 6.6 km)
// - 3D Delta-Wedge Patrol Starships (static wingmen + relativistic 0.6c flyby ships)
// - Craggy 3D Orbital Asteroid Field (14 rocky asteroids)
// - Terra Nova (6,371 km Earth w/ enterable atmosphere), Luna (384,650 km), Ares IV (0.52 AU),
//   Helios Prime (696,340 km Sun @ 1.00 AU), Gargantua (12,000,000 km R_s @ 4.21 AU), Orion Nebula (12 AU)
verify::SceneSetup buildInteractiveSpaceshipScene(uint32_t width, uint32_t height,
                                                  const InteractiveBlasSet& blas) {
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
    s.nebula_box_min      = {-375.0e6f, -240.0e6f, -2140.0e6f};
    s.nebula_box_max      = { 375.0e6f,  240.0e6f, -1465.0e6f};
    s.nebula_gain         = 5.6e-10f;

    uint32_t seq = 0;

    // 1. Sculpted Continuous 24-Segment Beveled Titanium Jump Gate Super-Ring (2.4 km ahead, 850 m radius)
    {
        glm::mat4 mg = glm::translate(glm::mat4(1.0f), glm::vec3(0.0f, 0.0f, -2.4f));
        mg = glm::scale(mg, glm::vec3(0.85f));
        s.instances.push_back({mg, packMeshCustomId(blas.jump_gate_idx, 0u, seq++), blas.jump_gate_idx});
    }

    // 2. Iconic Beveled Coriolis Mega-Station orbiting cleanly off starboard-bow (7.5 km away!)
    {
        glm::mat4 mc = glm::translate(glm::mat4(1.0f), glm::vec3(4.1f, 0.95f, -6.2f));
        mc = glm::rotate(mc, -0.58f, glm::vec3(0.0f, 1.0f, 0.0f));
        mc = glm::rotate(mc,  0.22f, glm::vec3(1.0f, 0.0f, 0.0f));
        mc = glm::scale(mc, glm::vec3(0.68f));
        s.instances.push_back({mc, packMeshCustomId(blas.coriolis_idx, 0u, seq++), blas.coriolis_idx});
    }

    // 3. Detailed 3D Delta-Wedge Patrol Starships flanking the Jump Gate & Station
    {
        // Wingman 1 cruising port-side ahead of Jump Gate (showing sleek swept wings + glowing twin engines!)
        glm::mat4 ms1 = glm::translate(glm::mat4(1.0f), glm::vec3(-0.78f, -0.22f, -2.9f));
        ms1 = glm::rotate(ms1, 0.45f, glm::vec3(0.0f, 1.0f, 0.0f));
        ms1 = glm::rotate(ms1, -0.18f, glm::vec3(0.0f, 0.0f, 1.0f));
        ms1 = glm::scale(ms1, glm::vec3(0.18f));
        s.instances.push_back({ms1, packMeshCustomId(blas.starship_idx, 1u, seq++), blas.starship_idx});

        // Wingman 2 patrolling near the Coriolis Station docking bay
        glm::mat4 ms2 = glm::translate(glm::mat4(1.0f), glm::vec3(1.65f, 0.32f, -4.3f));
        ms2 = glm::rotate(ms2, -0.85f, glm::vec3(0.0f, 1.0f, 0.0f));
        ms2 = glm::rotate(ms2,  0.15f, glm::vec3(1.0f, 0.0f, 0.0f));
        ms2 = glm::scale(ms2, glm::vec3(0.16f));
        s.instances.push_back({ms2, packMeshCustomId(blas.starship_idx, 1u, seq++), blas.starship_idx});
    }

    // 4. Craggy 3D Orbital Asteroid Field (12 displaced rocky asteroids around the Jump Gate sector)
    const std::array<glm::vec4, 12> rocks = {{
        {-3.4f,  1.4f, -4.8f, 0.24f},
        {-4.6f, -1.8f, -7.2f, 0.34f},
        { 4.8f, -1.5f, -4.5f, 0.28f},
        { 1.2f,  2.2f, -6.4f, 0.22f},
        {-2.1f,  2.6f, -8.5f, 0.31f},
        { 5.6f,  2.4f, -9.2f, 0.38f},
        {-1.8f, -2.4f, -5.2f, 0.20f},
        { 2.5f, -2.8f, -8.8f, 0.30f},
        {-6.2f,  0.4f, -9.5f, 0.42f},
        { 0.4f, -3.5f, -11.0f, 0.36f},
        { 6.8f, -0.6f, -13.5f, 0.45f},
        {-5.0f,  3.2f, -12.8f, 0.40f},
    }};
    for (size_t i = 0; i < rocks.size(); ++i) {
        const auto& rk = rocks[i];
        const uint32_t ab = ((i & 1u) == 0u) ? blas.asteroid0_idx : blas.asteroid1_idx;
        glm::mat4 ma = glm::translate(glm::mat4(1.0f), glm::vec3(rk.x, rk.y, rk.z));
        ma = glm::rotate(ma, static_cast<float>(i) * 0.9f, glm::normalize(glm::vec3(0.4f, 0.8f, 0.3f)));
        ma = glm::scale(ma, glm::vec3(rk.w));
        s.instances.push_back({ma, packMeshCustomId(ab, 2u, seq++), ab});
    }

    // 5. Relativistic Passing Delta-Wedge Interceptor Starship (beta_obj = 0.58 streaking past the Jump Gate!)
    {
        render::MovingGroupInput mg{};
        mg.x_obj0_world     = {1.4, 0.55, -3.4};
        mg.v_obj_hat        = {1.0, 0.0, 0.0};
        mg.beta_obj         = 0.58;
        mg.bound_center_obj = {0.0f, 0.0f, 0.0f};
        mg.bound_radius_obj = 0.45f;
        mg.custom_id_base   = 0;
        glm::mat4 ms = glm::rotate(glm::mat4(1.0f), -1.5707963f, glm::vec3(0.0f, 1.0f, 0.0f));
        ms = glm::scale(ms, glm::vec3(0.22f));
        mg.instances_in_obj_frame.push_back({ms, packMeshCustomId(blas.starship_idx, 1u, 1u), blas.starship_idx});
        s.moving_groups.push_back(std::move(mg));
    }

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
    const core::RuntimePaths runtime;
    const auto& shader_dir = runtime.shaders;
    const auto& assets_dir = runtime.assets;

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
    const explore::Atlas atlas;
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
                                  assets_dir + "/stars_catalog.bin", 3840, 2160, &atlas)
                && nebula_pass.init(ctx, shader_dir + "/nebula_vdb.spv", assets_dir + "/nebula_orion.svdb")
                && blackhole_pass.init(ctx, shader_dir + "/blackhole_gr.spv")
                && cockpit_pass.init(ctx, shader_dir + "/cockpit_3d.spv")
                && post_hdr.init(ctx, shader_dir);

    if (!init_ok) {
        std::fprintf(stderr, "[interactive] Failed to initialize rendering passes/assets\n");
        return 1;
    }

    // Build GPU-only compacted BLASes for all detailed 3D sci-fi models (zero host AS builds!)
    InteractiveBlasSet blas_set{};
    blas_set.cube_idx = bvh.buildCubeBlas(0.5f);
    {
        const auto ship_m = render::generateStarshipMesh();
        const auto stat_m = render::generateCoriolisStationMesh();
        const auto gate_m = render::generateJumpGateRingMesh();
        const auto ast0_m = render::generateAsteroidMesh(13u);
        const auto ast1_m = render::generateAsteroidMesh(47u);
        blas_set.starship_idx  = bvh.buildMeshBlas(ship_m.vertices, ship_m.indices);
        blas_set.coriolis_idx  = bvh.buildMeshBlas(stat_m.vertices, stat_m.indices);
        blas_set.jump_gate_idx = bvh.buildMeshBlas(gate_m.vertices, gate_m.indices);
        blas_set.asteroid0_idx = bvh.buildMeshBlas(ast0_m.vertices, ast0_m.indices);
        blas_set.asteroid1_idx = bvh.buildMeshBlas(ast1_m.vertices, ast1_m.indices);
    }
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
    EliteGameState          elite{};
    tel.cockpit.audio_active = audio_ok;

    // 6-DOF spaceship attitude, smooth angular momentum, true 3D Einstein 4-velocity u = gamma*beta & FP64 km coords!
    glm::dquat ship_q(1.0, 0.0, 0.0, 0.0);
    glm::dvec3 ang_vel(0.0, 0.0, 0.0);           // Smooth local (pitch, yaw, roll) rad/s
    glm::dvec3 u_world(0.0, 0.0, 0.0);           // True 3D relativistic proper velocity u = gamma * beta (in R^3!)
    explore::Navigation nav;
    explore::Position ship;
    auto& ship_pos_km = ship.km;
    render::ExplorationMap atlasMap;
    std::string journalPath;
    if (char* prefs = SDL_GetPrefPath("relsim", "relsim")) {
        journalPath = std::string(prefs) + "survey-v1.log";
        SDL_free(prefs);
        std::ifstream journal(journalPath);
        explore::Address entry;
        while (journal >> entry.system >> entry.body)
            if (atlas.contains(entry)) nav.surveyed.insert(entry);
    }
    glm::vec3 star_pos_pc(0);
    double     head_yaw       = 0.0;             // Pilot head yaw inside cockpit (rad)
    double     head_pitch     = 0.0;             // Pilot head pitch inside cockpit (rad)
    float      ship_roll_vis  = 0.0f;
    float      sway_x         = 0.0f;
    float      sway_y         = 0.0f;
    float      g_kick         = 0.0f;
    bool       dragging       = false;
    bool       rmb_laser_held = false;
    bool       running        = true;
    double     elapsed_s      = 0.0;
    uint32_t   frame_idx      = 0;
    uint32_t   total_frames   = 0;
    bool       scene_dirty    = true;
    verify::SceneSetup active_scene{};

    auto resetShipPose = [&]() {
        ship = {};
        nav.charging.reset();
        nav.landing = {};
        nav.selected = {};
        nav.approach = explore::Approach::StandOff;
        nav.messageSeconds = 0;
        nav.mapOpen = nav.scanRequested = false;
        atlasMap.locate(atlas, ship);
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
        resetShipPose();
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
            active_scene = buildInteractiveSpaceshipScene(cur_w, cur_h, blas_set);
            star_pipe.selectGalaxy(0);
            active_scene.spheres = systemSpheres(atlas.systems[0]);
            ctrl.kinematics_mode = render::KinematicsMode::Inertial;
            ctrl.rapidity_eta    = 0.0; // Start at rest facing Jump Gate & Coriolis Station; press RT/W to fly!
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
        bvh.buildTlas(active_scene.instances);
        std::vector<physics::MovingTlasGroup> gpu_mgs;
        bvh.buildMovingTlasGroups(active_scene.moving_groups, active_scene.camera.world_pos, gpu_mgs);

        core::destroyBuffer(ctx, sph_buf);
        core::destroyBuffer(ctx, star_buf);
        core::destroyBuffer(ctx, mg_buf);

        cur_sph_count  = static_cast<uint32_t>(active_scene.spheres.size());
        cur_star_count = static_cast<uint32_t>(active_scene.stars.size());
        cur_mg_count   = static_cast<uint32_t>(gpu_mgs.size());

        size_t sphereCapacity = std::max<size_t>(1, cur_sph_count);
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace)
            for (const auto& system : atlas.systems)
                sphereCapacity = std::max(sphereCapacity, system.bodies.size() + sceneryCapacity);
        sph_buf = core::createBuffer(ctx, sphereCapacity * sizeof(physics::AnalyticSphere),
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

        const int previousSystem = ship.system;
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
                if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
                    if (ev.gbutton.button == SDL_GAMEPAD_BUTTON_BACK) {
                        nav.mapOpen = !nav.mapOpen;
                        continue;
                    }
                    if (nav.mapOpen) {
                        using render::MapInput;
                        switch (ev.gbutton.button) {
                        case SDL_GAMEPAD_BUTTON_DPAD_UP: case SDL_GAMEPAD_BUTTON_DPAD_LEFT:
                            atlasMap.input(MapInput::Previous, atlas, nav); break;
                        case SDL_GAMEPAD_BUTTON_DPAD_DOWN: case SDL_GAMEPAD_BUTTON_DPAD_RIGHT:
                            atlasMap.input(MapInput::Next, atlas, nav); break;
                        case SDL_GAMEPAD_BUTTON_SOUTH: atlasMap.input(MapInput::Open, atlas, nav); break;
                        case SDL_GAMEPAD_BUTTON_LEFT_SHOULDER: case SDL_GAMEPAD_BUTTON_EAST:
                            atlasMap.input(MapInput::Back, atlas, nav); break;
                        case SDL_GAMEPAD_BUTTON_WEST: atlasMap.input(MapInput::Approach, atlas, nav); break;
                        case SDL_GAMEPAD_BUTTON_NORTH: atlasMap.input(MapInput::Warp, atlas, nav); break;
                        case SDL_GAMEPAD_BUTTON_RIGHT_SHOULDER: atlasMap.input(MapInput::TimeScale, atlas, nav); break;
                        default: break;
                        }
                        continue;
                    }
                }
                if (ctrl.show_scientific_hud && ev.gbutton.button != SDL_GAMEPAD_BUTTON_START) continue;
                switch (ev.gbutton.button) {
                    case SDL_GAMEPAD_BUTTON_SOUTH: // A: Activate Relativistic Discovery Exo-Scanner!
                        nav.scanRequested = true;
                        break;
                    case SDL_GAMEPAD_BUTTON_EAST: // B: full stop emergency brake
                        ctrl.rapidity_eta = 0.0;
                        u_world = glm::dvec3(0.0);
                        audio.triggerChime(330.0f, 0.16f);
                        break;
                    case SDL_GAMEPAD_BUTTON_WEST: // X: handled continuously below for Twin Pulse Lasers!
                        break;
                    case SDL_GAMEPAD_BUTTON_NORTH: // Y: landing gear or takeoff
                        if (nav.charging) nav.cancel();
                        else if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) nav.toggleLanding(atlas, ship);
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
            } else if (ev.type == SDL_EVENT_KEY_DOWN && !ev.key.repeat &&
                       ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace &&
                       (ev.key.key == SDLK_G || ev.key.key == SDLK_J || ev.key.key == SDLK_F ||
                        (nav.mapOpen && ev.key.key == SDLK_ESCAPE))) {
                if (ev.key.key == SDLK_G || ev.key.key == SDLK_ESCAPE) nav.mapOpen = !nav.mapOpen;
                else if (ev.key.key == SDLK_F) nav.scanRequested = true;
                else if (nav.charging) nav.cancel();
                else nav.engage();
                dragging = false;
            } else if (ev.type == SDL_EVENT_KEY_DOWN && !ev.key.repeat && !nav.mapOpen && !hud.wantCaptureKeyboard()) {
                if (ev.key.key == SDLK_ESCAPE) running = false;
                if (ev.key.key == SDLK_HOME) ctrl.reset_position_req = true;
                if (ev.key.key == SDLK_L && ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace)
                    nav.toggleLanding(atlas, ship);
                if (ev.key.key == SDLK_TAB || ev.key.key == SDLK_H) {
                    ctrl.show_scientific_hud = !ctrl.show_scientific_hud;
                    audio.triggerChime(620.0f, 0.10f);
                }
                if (ev.key.key == SDLK_B) { ctrl.rapidity_eta = 0; u_world = glm::dvec3(0); }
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
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_DOWN && !nav.mapOpen && !hud.wantCaptureMouse()) {
                if (ev.button.button == SDL_BUTTON_LEFT)  dragging = true;
                if (ev.button.button == SDL_BUTTON_RIGHT) rmb_laser_held = true;
            } else if (ev.type == SDL_EVENT_MOUSE_BUTTON_UP) {
                if (ev.button.button == SDL_BUTTON_LEFT)  dragging = false;
                if (ev.button.button == SDL_BUTTON_RIGHT) rmb_laser_held = false;
            } else if (ev.type == SDL_EVENT_MOUSE_MOTION && dragging && !nav.mapOpen && !hud.wantCaptureMouse()) {
                const double sgn = ctrl.invert_pitch ? 1.0 : -1.0;
                head_yaw   = std::clamp(head_yaw + static_cast<double>(ev.motion.xrel) * 0.003, -1.30, 1.30);
                head_pitch = std::clamp(head_pitch + sgn * static_cast<double>(ev.motion.yrel) * 0.003, -0.95, 0.95);
            } else if (ev.type == SDL_EVENT_MOUSE_WHEEL && !nav.mapOpen && !hud.wantCaptureMouse()) {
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

        if (gamepad && !nav.mapOpen && !ctrl.show_scientific_hud) {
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
        } else if (!gamepad) {
            tel.cockpit.gamepad_connected = false;
            tel.cockpit.gamepad_name.clear();
        }
        const bool laser_held = !ctrl.show_scientific_hud && !nav.mapOpen && (rmb_laser_held
            || (gamepad && SDL_GetGamepadButton(gamepad, SDL_GAMEPAD_BUTTON_WEST)));

        if (!nav.mapOpen && !hud.wantCaptureKeyboard()) {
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

        ship_q = steerShip(ship_q, ang_vel, pitch_sgn * steer_pitch_in, steer_yaw_in, roll_in,
                           ctrl.stick_sensitivity, std::clamp(dt_s, 0.0, 0.1));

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
        const bool surfaceSequence = nav.landing.gear != explore::Gear::Flying;
        const bool inWarp = nav.charging && nav.charging->duration > 0;
        if (inWarp || surfaceSequence) rt_in = lt_in = strafe_x_in = strafe_y_in = 0;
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
            double groundKm = 100;
            if (!ctrl.uncoupled_drift && !inWarp)
                for (const auto& b : atlas.systems[ship.system].bodies) {
                    if (!explore::hasSurface(b.kind)) continue;
                    const auto radial = ship.km - b.km;
                    const double distance = glm::length(radial);
                    if (distance > 1 && distance < b.radius * 1.01 + 100)
                        groundKm = std::min(groundKm, distance - explore::surfaceRadius(b, radial / distance));
                }
            if (surfaceSequence) {
                u_world = {};
            } else if (groundKm < 100 && !inWarp) {
                // Meter-scale control at touchdown and progressively faster flight toward orbit.
                const double speedKmS = (0.055 + 0.015 * std::pow(std::max(0.0, groundKm), 1.55)) * ctrl.thrust_sensitivity;
                const auto desired = thrust_dir_vec * (speedKmS / 299792.458);
                u_world += (desired - u_world) * -std::expm1(-2.2 * dt_clamped);
            } else if (glm::length(thrust_dir_vec) > 1e-5) {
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
            if (!inWarp && !ctrl.uncoupled_drift && u_now > 1e-6 && std::abs(strafe_x_in) < 0.05f && std::abs(strafe_y_in) < 0.05f) {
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
            ctrl.ship_tau_yr += dt_clamped / physics::kJulianYearS;
            ctrl.earth_t_yr  += dt_clamped * rs.gamma / physics::kJulianYearS;
            active_scene.camera.t_obs_scene += dt_clamped * rs.gamma * (physics::kSpeedOfLight / 1000);
        } else {
            if (std::abs(net_thrust) > 1e-4f) {
                const double rate = static_cast<double>(ctrl.thrust_sensitivity) * (1.0 + 0.42 * ctrl.rapidity_eta);
                ctrl.rapidity_eta = std::clamp(ctrl.rapidity_eta + static_cast<double>(net_thrust) * rate * dt_clamped,
                                               0.0, 14.5087);
            }
            const auto rs = physics::stateFromRapidity(ctrl.rapidity_eta);
            ctrl.ship_tau_yr += dt_clamped / physics::kJulianYearS;
            ctrl.earth_t_yr  += dt_clamped * rs.gamma / physics::kJulianYearS;
        }

        // Apply EXACT 1:1 REAL EINSTEIN PROPER VELOCITY (c = 299,792.458 km/s) in FP64 kilometers!
        bool near_home_gate = false;
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
            if (surfaceSequence) {
                nav.advanceLanding(atlas, ship, dt_s);
                const auto up = nav.landing.up;
                auto tangent = ship_forward - up * glm::dot(ship_forward, up);
                if (glm::length(tangent) < 0.01)
                    tangent = glm::cross(up, std::abs(up.y) < 0.9 ? glm::dvec3(0,1,0) : glm::dvec3(1,0,0));
                const auto level = glm::quatLookAtRH(glm::normalize(tangent - 0.14 * up), up);
                ship_q = glm::normalize(glm::slerp(ship_q, level, -std::expm1(-4.0 * dt_clamped)));
                ang_vel = {};
            } else if (ctrl.enable_spatial_flight && !inWarp) {
                const auto start = ship.km;
                if (explore::moveShip(atlas.systems[ship.system], ship.km, u_world, dt_clamped))
                    ctrl.rapidity_eta = std::asinh(glm::length(u_world));
                tel.cockpit.distance_travelled += glm::length(ship.km - start);
                tel.cockpit.parsecs_travelled = tel.cockpit.distance_travelled / explore::kmPerPc;
                atlas.rebase(ship);
            }
            std::string locked;
            if (ship.system == previousSystem)
                for (const auto& marker : tel.cockpit.nav_markers)
                    if (marker.is_locked) { locked = marker.name; break; }
            const auto flight = physics::stateFromRapidity(ctrl.rapidity_eta);
            const auto events = tickEliteGameplay(elite, ship.km, u_world, flight.beta, flight.gamma,
                rt_in, laser_held, nav.scanRequested, locked, ship.system == 0 && !nav.charging,
                ctrl.helios_contracts, dt_clamped);
            if (ctrl.kinematics_mode == render::KinematicsMode::Inertial)
                ctrl.rapidity_eta = std::asinh(glm::length(u_world));
            if (events.scan_started) audio.triggerChime(880, 0.16f);
            if (events.discovery_logged) audio.triggerChime(1046.5f, 0.22f);
            if (events.contract_completed) audio.triggerChime(1318.5f, 0.26f);
            // Apply the fictional displacement after the ordinary proper-time step.
            if (nav.advance(atlas, ship, dt_s)) {
                const auto& target = atlas.at(nav.selected);
                glm::dvec3 forward = glm::normalize(target.km - ship.km);
                glm::dvec3 up = std::abs(forward.y) > 0.98 ? glm::dvec3(1,0,0) : glm::dvec3(0,1,0);
                if (nav.approach == explore::Approach::LowPass && explore::hasSurface(target.kind)) {
                    const auto tangent = glm::normalize(glm::cross(forward, up));
                    up = -forward;
                    forward = glm::normalize(tangent - up * 0.12);
                }
                ship_q = glm::quatLookAtRH(forward, up);
                ang_vel = glm::dvec3(0);
                ship_roll_vis = 0;
                head_yaw = head_pitch = 0;
                audio.triggerChime(784, 0.25f);
            } else if (nav.charging && nav.charging->duration > 0 && nav.charging->distanceKm > 0.001) {
                const auto dir = nav.charging->deltaKm / nav.charging->distanceKm;
                const glm::dvec3 up = std::abs(dir.y) < 0.98 ? glm::dvec3(0,1,0) : glm::dvec3(1,0,0);
                ship_q = glm::slerp(ship_q, glm::quatLookAtRH(dir, up), -std::expm1(-3.0 * dt_clamped));
            }
            if (ship.system != previousSystem) {
                star_pipe.selectGalaxy(atlas.systems[ship.system].galaxy);
                active_scene.spheres = systemSpheres(atlas.systems[ship.system]);
                cur_sph_count = uint32_t(active_scene.spheres.size());
                atlasMap.locate(atlas, ship);
            }
            if (nav.scanRequested) {
                nav.scanRequested = false;
                if (nav.scan(atlas, ship)) {
                    audio.triggerChime(988, 0.18f);
                    // Each successful survey is a single append. Repeated scans are idempotent.
                    std::ofstream journal(journalPath, std::ios::app);
                    const auto entry = nav.lastSurvey;
                    journal << entry.system << ' ' << entry.body << '\n';
                    if (!journal.flush()) nav.notify("Survey recorded for this session / journal unavailable");
                }
            }
            const double speed = glm::length(u_world);
            active_scene.camera.velocity_dir = speed > 1e-10 ? u_world / speed :
                ship_q * glm::dvec3(0,0,-1);
            star_pos_pc = glm::vec3(atlas.systems[ship.system].pc + ship.km / explore::kmPerPc);
            near_home_gate = ship.system == 0 && glm::length(ship.km) < 2500;
            // Within 2,500 km of the Orbital Jump Gate, use local_origin = ship_pos_km for TLAS;
            // beyond 2,500 km, pure FP64 floating origin at (0,0,0) for zero jitter out to 100+ AU!
            active_scene.camera.local_origin = near_home_gate ? glm::vec3(ship_pos_km) : glm::vec3(0.0f);
            active_scene.camera.star_pos_pc  = star_pos_pc;
        } else {
            active_scene.camera.local_origin = glm::vec3(0.0f);
            active_scene.camera.star_pos_pc  = glm::vec3(0.0f);
        }

        // Compose spaceship hull orientation with subtle visual bank & pilot head-look inside cabin
        const glm::dquat q_bank = glm::angleAxis(static_cast<double>(ship_roll_vis) * 0.35, glm::dvec3(0.0, 0.0, -1.0));
        const glm::dquat q_head = glm::angleAxis(-head_yaw, glm::dvec3(0.0, 1.0, 0.0))
                                * glm::angleAxis(head_pitch, glm::dvec3(1.0, 0.0, 0.0));
        const glm::dquat hull_q = glm::normalize(ship_q * q_bank);
        const glm::dquat cam_q  = glm::normalize(hull_q * q_head);

        const auto cur_rs = physics::stateFromRapidity(ctrl.rapidity_eta);



        // Feed real-time procedural stereo audio engine (engines, warp, RCS, re-entry roar, pulse lasers, fuel scoop!)
        {
            const float rcs_mag = std::clamp(std::abs(steer_yaw_in) + std::abs(steer_pitch_in)
                                           + std::abs(roll_in) + std::abs(strafe_x_in) + std::abs(strafe_y_in),
                                             0.0f, 1.0f);
            const float rcs_pan = std::clamp(steer_yaw_in + roll_in + strafe_x_in * 0.6f, -1.0f, 1.0f);
            SpaceshipAudioParams ap{};
            ap.throttle_rt  = rt_in;
            ap.brake_lt     = lt_in;
            ap.rcs_mag      = rcs_mag;
            ap.rcs_pan      = rcs_pan;
            ap.beta         = static_cast<float>(cur_rs.beta);
            ap.log_gamma    = static_cast<float>(std::log(std::max(cur_rs.gamma, 1.0)));
            ap.reentry_heat = elite.reentry_heat;
            ap.laser_fire   = elite.laser_fire;
            ap.fuel_scoop   = elite.fuel_scoop;
            ap.master_vol   = ctrl.audio_volume;
            ap.muted        = ctrl.audio_muted;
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
                const auto& landmarks = atlas.systems[ship.system].bodies;
                int   best_lock_idx = -1;
                float best_lock_px  = 220.0f; // Auto-lock target closest to reticle within 220 px
                const float cx = static_cast<float>(cur_w) * 0.5f;
                const float cy = static_cast<float>(cur_h) * 0.5f;

                for (size_t i = 0; i < landmarks.size(); ++i) {
                    const auto& lm = landmarks[i];
                    const glm::dvec3 rel = lm.km - ship_pos_km;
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
                    m.kind    = (lm.kind == explore::Kind::Gate || lm.kind == explore::Kind::Station || lm.kind == explore::Kind::Star) ? 0 :
                                (lm.kind == explore::Kind::BlackHole || lm.kind == explore::Kind::Nebula) ? 2 : 1;
                    m.is_destination = nav.selected == explore::Address{ship.system, int(i)};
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

            // Mirror Elite gameplay & planetary entry telemetry to HUD
            tel.cockpit.credits          = elite.credits;
            tel.cockpit.pilot_rank       = pilotRankFromCredits(elite.credits);
            tel.cockpit.active_contract  = ctrl.helios_contracts && ship.system == 0 ? contractTitle(elite.active_contract) : "";
            tel.cockpit.hull_pct         = elite.hull_pct;
            tel.cockpit.shield_pct       = elite.shield_pct;
            tel.cockpit.fuel_pct         = elite.fuel_pct;
            tel.cockpit.heat_pct         = elite.heat_pct;
            tel.cockpit.in_orbital_mode  = elite.in_orbital_mode;
            tel.cockpit.in_atmosphere    = elite.in_atmosphere;
            tel.cockpit.nearest_body     = elite.nearest_body;
            tel.cockpit.altitude_km      = elite.altitude_km;
            tel.cockpit.vert_speed_kms   = elite.vert_speed_kms;
            tel.cockpit.local_gravity_g  = elite.local_gravity_g;
            tel.cockpit.reentry_heat     = elite.reentry_heat;
            tel.cockpit.fuel_scoop       = elite.fuel_scoop;
            tel.cockpit.scanning_active  = elite.scanning_active;
            tel.cockpit.scan_progress    = elite.scan_progress;
            tel.cockpit.scan_target_name = elite.scan_target_name;
            tel.cockpit.banner_title     = elite.banner_title;
            tel.cockpit.banner_sub       = elite.banner_sub;
            tel.cockpit.banner_timer_s   = elite.banner_timer_s;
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
        hud.beginFrame(ctrl.show_scientific_hud && !nav.mapOpen);
        if (!nav.mapOpen) hud.buildScientificHud(ctrl, tel);
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace)
            atlasMap.draw(atlas, ship, nav);

        VkCommandBuffer cmd = cmds[frame_idx];
        vkResetCommandBuffer(cmd, 0);
        VkCommandBufferBeginInfo bi{VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO, nullptr,
                                    VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT, nullptr};
        vkBeginCommandBuffer(cmd, &bi);

        profilers[frame_idx].reset(cmd);

        // FP64 floating-origin update of planetary & star spheres inline in command buffer (< 1 us, zero jitter!)
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace && cur_sph_count > 0) {
            std::vector<physics::AnalyticSphere> shifted = active_scene.spheres;
            appendSurfaceScenery(shifted, atlas.systems[ship.system], ship.km);
            cur_sph_count = static_cast<uint32_t>(shifted.size());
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

        auto pc = physics::buildCameraBoostPC(
            active_scene.camera,
            sph_buf.bda, cur_sph_count,
            star_buf.bda, cur_star_count,
            active_has_tlas,
            mg_buf.bda, active_mg_count,
            probe_buf.bda,
            (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) ? bvh.meshTableBda() : 0ULL);
        float skyVisibility = 1.0f;
        pc.visual_time_s = float(std::fmod(elapsed_s, 3600.0));
        if (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
            double nearest = 20.0;
            for (uint32_t i = 0; i < active_scene.spheres.size(); ++i) {
                const auto& s = active_scene.spheres[i];
                if (s.material_id != 201 && s.material_id != 102 && s.material_id != 206) continue;
                const glm::dvec3 center(s.center_d[0], s.center_d[1], s.center_d[2]);
                const double radii = glm::length(ship.km - center) / s.radius_d;
                if (radii < nearest) {
                    nearest = radii;
                    pc.atmosphere_index = i;
                    const auto up = (ship.km-center) / std::max(1e-9, radii*s.radius_d);
                    const auto light = glm::dvec3(s.light_dir[0],s.light_dir[1],s.light_dir[2]);
                    double daylight = glm::smoothstep(-0.12, 0.10, glm::dot(up,light));
                    skyVisibility = float(1.0 - daylight*(1.0-glm::smoothstep(1.0008,1.014,radii)));
                }
            }
        }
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
        const bool use_nebula    = ship.system == 0 && ctrl.enable_nebula && (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace);
        const bool use_stars     = ctrl.enable_stars && skyVisibility > 0.001f && (ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace);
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
            const float star_gain = vision.star_gain_scale * ctrl.star_brightness_mult * skyVisibility;
            star_pipe.dispatch(cmd, active_scene.camera, bb_lut_img.view, bb_sampler,
                               diag_img.view, linear_img.view, vision.ev_cull_floor, star_gain);
            profilers[frame_idx].endPass(cmd, p_st);
        }

        if (use_blackhole) {
            linBarrier(cmd);
            const uint32_t p_bh = profilers[frame_idx].beginPass(cmd, "blackhole_gr_wave32");
            render::BlackHoleRenderParams bhp{};
            bhp.ship_pos_km   = ship_pos_km;
            const auto& system = atlas.systems[ship.system];
            const auto& sun = system.bodies[system.primary];
            bhp.sun0_world_km = sun.km;
            bhp.sun0_rad_km = sun.radius;
            bhp.sun0_temp = sun.temperature;
            if (ship.system != 0) {
                bhp.bh_rs_km = 0;
                bhp.sun1_rad_km = 0;
            }
            bhp.time_s        = static_cast<float>(elapsed_s);
            bhp.mw_gain       = (ctrl.vision_mode == render::VisionAdaptationMode::HumanEyeCockpitDay) ? 0.04f
                              : (ctrl.vision_mode == render::VisionAdaptationMode::Astrophotography)   ? 0.28f
                                                                                                       : 0.13f;
            bhp.atmo_up       = elite.atmo_up;
            bhp.atmo_density  = pc.atmosphere_index == UINT32_MAX ? elite.atmo_density : 0.f;
            bhp.atmo_tint     = elite.atmo_tint;
            bhp.atmo_sun_elev = elite.atmo_sun_elev;
            bhp.mw_gain *= skyVisibility;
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

            // Physical pilot eye position: G-force recoil + banking sway + engine & atmospheric re-entry buffeting!
            const float vib = (rt_in * 0.0028f + lt_in * 0.0018f + elite.reentry_heat * 0.0085f);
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
            cp.reentry_heat    = elite.reentry_heat;
            cp.laser_fire      = elite.laser_fire;
            cp.scan_wave       = elite.scan_wave;
            cp.fuel_scoop      = elite.fuel_scoop;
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
                                      VK_PIPELINE_STAGE_2_BLIT_BIT, 0};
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

    if (opts.smoke_frames && ctrl.scene_preset == render::InteractiveScenePreset::MixedSpace) {
        const char* gearNames[] = {"flying", "descending", "landed", "ascending"};
        std::fprintf(stdout, "[flight] System=%s | Target=%s | Gear=%s | Position=%.6f,%.6f,%.6f km\n",
                     atlas.systems[ship.system].name.c_str(), atlas.at(nav.selected).name.c_str(),
                     gearNames[static_cast<int>(nav.landing.gear)], ship.km.x, ship.km.y, ship.km.z);
    }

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
