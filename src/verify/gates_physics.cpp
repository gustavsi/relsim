#include "verify/gates_physics.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <limits>
#include <sstream>

#include <glm/gtc/matrix_transform.hpp>

namespace relsim::verify {

namespace {

constexpr double kPi = 3.14159265358979323846;

struct FiniteStats {
    uint64_t nan_count         = 0;
    uint64_t inf_count         = 0;
    uint64_t bvh_hits          = 0;
    uint64_t moving_bvh_hits   = 0;
    uint64_t sph_hits          = 0;
    uint64_t star_hits         = 0;
    uint64_t sky_hits          = 0;
    double   max_abs_d_minus_1 = 0.0;
};

FiniteStats scanBuffers(const std::vector<float>& linear_rgba, const std::vector<float>& diag_rgba) {
    FiniteStats st{};
    const size_t npix = linear_rgba.size() / 4;
    for (size_t i = 0; i < npix; ++i) {
        for (int c = 0; c < 4; ++c) {
            const float v = linear_rgba[i * 4 + c];
            if (std::isnan(v)) ++st.nan_count;
            else if (std::isinf(v)) ++st.inf_count;

            if (!diag_rgba.empty()) {
                const float d = diag_rgba[i * 4 + c];
                if (std::isnan(d)) ++st.nan_count;
                else if (std::isinf(d)) ++st.inf_count;
            }
        }
        if (!diag_rgba.empty()) {
            const double doppler = static_cast<double>(diag_rgba[i * 4 + 1]);
            const float  hit_id  = diag_rgba[i * 4 + 2];
            st.max_abs_d_minus_1 = std::max(st.max_abs_d_minus_1, std::abs(doppler - 1.0));
            if (hit_id >= 3000.0f)      ++st.moving_bvh_hits;
            else if (hit_id >= 2000.0f) ++st.star_hits;
            else if (hit_id >= 1000.0f) ++st.bvh_hits;
            else if (hit_id >= 1.0f)    ++st.sph_hits;
            else                        ++st.sky_hits;
        }
    }
    return st;
}

glm::dvec2 projectPinholePixel(const glm::dvec3& p, const physics::CameraConfig& cam) {
    const double aspect   = static_cast<double>(cam.width) / static_cast<double>(cam.height);
    const double vfov_rad = cam.vfov_deg * (kPi / 180.0);
    const double tan_y    = std::tan(0.5 * vfov_rad);
    const double tan_x    = tan_y * aspect;

    const glm::dvec3 d  = p - cam.world_pos;
    const double     z  = glm::dot(d, glm::normalize(cam.forward));
    const double     nx = glm::dot(d, glm::normalize(cam.right)) / (z * tan_x);
    const double     ny = glm::dot(d, glm::normalize(cam.up)) / (z * tan_y);

    const double px = (nx * 0.5 + 0.5) * static_cast<double>(cam.width) - 0.5;
    const double py = (0.5 - ny * 0.5) * static_cast<double>(cam.height) - 0.5;
    return {px, py};
}

glm::dvec3 observerRayDirection(uint32_t x, uint32_t y, const physics::CameraConfig& cam) {
    const double aspect   = static_cast<double>(cam.width) / static_cast<double>(cam.height);
    const double vfov_rad = cam.vfov_deg * (kPi / 180.0);
    const double tan_y    = std::tan(0.5 * vfov_rad);
    const double tan_x    = tan_y * aspect;

    const double nx = ((static_cast<double>(x) + 0.5) / static_cast<double>(cam.width)) * 2.0 - 1.0;
    const double ny = 1.0 - ((static_cast<double>(y) + 0.5) / static_cast<double>(cam.height)) * 2.0;

    return glm::normalize(glm::normalize(cam.forward)
                        + (nx * tan_x) * glm::normalize(cam.right)
                        + (ny * tan_y) * glm::normalize(cam.up));
}

double pixelSolidAngleCPU(uint32_t x, uint32_t y, const physics::CameraConfig& cam) {
    const double aspect   = static_cast<double>(cam.width) / static_cast<double>(cam.height);
    const double vfov_rad = cam.vfov_deg * (kPi / 180.0);
    const double tan_y    = std::tan(0.5 * vfov_rad);
    const double tan_x    = tan_y * aspect;

    const double nx = ((static_cast<double>(x) + 0.5) / static_cast<double>(cam.width)) * 2.0 - 1.0;
    const double ny = 1.0 - ((static_cast<double>(y) + 0.5) / static_cast<double>(cam.height)) * 2.0;
    const double tx = nx * tan_x;
    const double ty = ny * tan_y;
    const double dA = (2.0 * tan_x / static_cast<double>(cam.width))
                    * (2.0 * tan_y / static_cast<double>(cam.height));
    const double r2 = 1.0 + tx * tx + ty * ty;
    return dA / (r2 * std::sqrt(r2));
}

physics::PointStar makeCalibratedG2VStar(const glm::dvec3& dir_unit) {
    constexpr double kDistPc = 10.0;
    const double     dist_m  = kDistPc * physics::kParsecMeters;
    const double     ang_rad = physics::kSolarRadiusM / dist_m;

    physics::PointStar st{};
    st.world_pos[0]       = static_cast<float>(dir_unit.x * 1.0e12);
    st.world_pos[1]       = static_cast<float>(dir_unit.y * 1.0e12);
    st.world_pos[2]       = static_cast<float>(dir_unit.z * 1.0e12);
    st.distance_pc        = static_cast<float>(kDistPc);
    st.lum_solar          = 1.0f;
    st.teff_k             = 5778.0f;
    st.radius_rsun        = 1.0f;
    st.angular_radius_rad = static_cast<float>(ang_rad);
    return st;
}

physics::AnalyticSphere makeSphere(const glm::dvec3& rel_center, double radius,
                                   const glm::vec3& albedo_xyz, uint32_t material_id = 0,
                                   float temp_k = 0.0f, float emissive_scale = 0.0f,
                                   float rest_bol_flux = 1.0f) {
    physics::AnalyticSphere sph{};
    sph.center[0]      = static_cast<float>(rel_center.x);
    sph.center[1]      = static_cast<float>(rel_center.y);
    sph.center[2]      = static_cast<float>(rel_center.z);
    sph.radius         = static_cast<float>(radius);
    sph.albedo_xyz[0]  = albedo_xyz.x;
    sph.albedo_xyz[1]  = albedo_xyz.y;
    sph.albedo_xyz[2]  = albedo_xyz.z;
    sph.emissive_scale = emissive_scale;
    sph.gamma          = 1.0f;
    sph.temp_k         = temp_k;
    sph.material_id    = material_id;
    sph.rest_bol_flux  = rest_bol_flux;
    sph.center_d[0]    = rel_center.x;
    sph.center_d[1]    = rel_center.y;
    sph.center_d[2]    = rel_center.z;
    sph.radius_d       = radius;
    return sph;
}

bool readCieXY(const std::vector<float>& linear_rgba, uint32_t w, uint32_t x, uint32_t y,
               double& out_x, double& out_y) {
    const size_t i = static_cast<size_t>(y) * w + x;
    const double X = static_cast<double>(linear_rgba[i * 4 + 0]);
    const double Y = static_cast<double>(linear_rgba[i * 4 + 1]);
    const double Z = static_cast<double>(linear_rgba[i * 4 + 2]);
    const double S = X + Y + Z;
    if (S <= 0.0 || !std::isfinite(S)) {
        return false;
    }
    out_x = X / S;
    out_y = Y / S;
    return true;
}

} // namespace

// ============================================================================
// GATE 1: SANITY (beta = 0.5, full M3 mixed scene)
// ============================================================================
SceneSetup buildGate1SanityScene(uint32_t width, uint32_t height, uint32_t cube_blas_idx) {
    SceneSetup s{};
    s.camera.width        = width;
    s.camera.height       = height;
    s.camera.vfov_deg     = 60.0;
    s.camera.rapidity_eta = std::atanh(0.5);
    s.camera.velocity_dir = {0.0, 0.0, -1.0};
    s.camera.rel_flags    = physics::kRelFlagAllPhysics | physics::kRelFlagSurfaceGridTex;
    s.tonemap_exposure    = 0.65f;
    s.enable_ssaa         = true;
    s.enable_star_cat     = true;
    s.star_gain_scale     = 5000.0f;
    s.enable_nebula       = true;
    s.nebula_box_min      = {-10.0f, -7.0f, -26.0f};
    s.nebula_box_max      = { 10.0f,  7.0f, -15.0f};
    s.nebula_gain         = 0.045f;

    uint32_t cid = 0;
    for (int iy = -1; iy <= 1; ++iy) {
        for (int ix = -1; ix <= 1; ++ix) {
            if (ix == 0 && iy == 0) continue;
            glm::mat4 m = glm::translate(glm::mat4(1.0f), glm::vec3(ix * 3.2f, iy * 2.6f, -12.0f));
            s.instances.push_back({m, cid++, cube_blas_idx});
        }
    }

    render::MovingGroupInput mg{};
    mg.x_obj0_world     = {6.0, 0.0, -13.0};
    mg.v_obj_hat        = {1.0, 0.0, 0.0};
    mg.beta_obj         = 0.6;
    mg.bound_center_obj = {0.0f, 0.0f, 0.0f};
    mg.bound_radius_obj = 3.5f;
    mg.custom_id_base   = 0;
    mg.instances_in_obj_frame.push_back({glm::scale(glm::mat4(1.0f), glm::vec3(1.6f)), 0, cube_blas_idx});
    s.moving_groups.push_back(std::move(mg));

    // Planet sphere using 16-band Warren & Brandt H2O ice (id=1) + 16-band Bruneton/Nishita atmosphere (200 + 1)
    s.spheres.push_back(makeSphere({0.0, 0.0, -10.0}, 1.35, {0.85f, 0.95f, 1.08f}, 201u));

    s.stars.push_back(makeCalibratedG2VStar(glm::normalize(glm::dvec3(0.22, 0.16, -1.0))));
    return s;
}

GateTile evaluateGate1Sanity(const SceneSetup& scene,
                             const std::vector<float>& linear_rgba32f,
                             const std::vector<float>& diag_rgba32f,
                             const std::vector<uint8_t>& srgb_rgba8,
                             uint32_t active_ssaa_tiles,
                             const render::StarPipelineStats& star_stats,
                             const render::FftIntegrityReport& fft_report,
                             double vram_allocated_mb,
                             uint32_t vvl_errors,
                             const std::vector<core::PassTiming>& timings) {
    const FiniteStats st = scanBuffers(linear_rgba32f, diag_rgba32f);

    const bool pass = (st.nan_count == 0)
                   && (st.inf_count == 0)
                   && (vvl_errors == 0)
                   && (st.bvh_hits > 0)
                   && (st.moving_bvh_hits > 0)
                   && (st.sph_hits > 0)
                   && (active_ssaa_tiles > 0)
                   && (star_stats.visible_stars > 0)
                   && fft_report.passed
                   && (vram_allocated_mb < 4096.0);

    GateTile tile{};
    tile.title          = "GATE 1: SANITY (M4 HDR+FFT+AGX)";
    tile.passed         = pass;
    tile.width          = scene.camera.width;
    tile.height         = scene.camera.height;
    tile.linear_rgba32f = linear_rgba32f;
    tile.srgb_rgba8     = srgb_rgba8;
    tile.timings        = timings;

    char buf[160];
    std::snprintf(buf, sizeof(buf), "NAN=%llu VVL=%u FFT=%.4f%% INJ=%llu VRAM=%.0fMB",
                  static_cast<unsigned long long>(st.nan_count),
                  vvl_errors, fft_report.max_energy_err_pct,
                  static_cast<unsigned long long>(fft_report.nan_injection_nans + fft_report.nan_injection_infs),
                  vram_allocated_mb);
    tile.subtitle = buf;

    tile.metrics = {
        {"nan_count", st.nan_count},
        {"inf_count", st.inf_count},
        {"vvl_errors", vvl_errors},
        {"bvh_hit_pixels", st.bvh_hits},
        {"moving_bvh_hit_pixels", st.moving_bvh_hits},
        {"sphere_hit_pixels", st.sph_hits},
        {"active_ssaa_tiles", active_ssaa_tiles},
        {"catalog_total_stars", star_stats.total_catalog_stars},
        {"catalog_visible_stars", star_stats.visible_stars},
        {"catalog_promoted_stars", star_stats.promoted_stars},
        {"fft_impulse_energy_rgb", {fft_report.impulse_energy_r, fft_report.impulse_energy_g, fft_report.impulse_energy_b}},
        {"fft_max_energy_err_pct", fft_report.max_energy_err_pct},
        {"nan_injection_leaked_nans", fft_report.nan_injection_nans},
        {"nan_injection_leaked_infs", fft_report.nan_injection_infs},
        {"aces2_hellwig_finite_ok", fft_report.aces2_finite_ok},
        {"vram_allocated_mb", vram_allocated_mb},
    };
    return tile;
}

// ============================================================================
// GATE 2: DEAD-STOP (beta = 0)
// ============================================================================
SceneSetup buildGate2DeadStopScene(uint32_t width, uint32_t height, uint32_t cube_blas_idx) {
    SceneSetup s{};
    s.camera.width        = width;
    s.camera.height       = height;
    s.camera.vfov_deg     = 60.0;
    s.camera.rapidity_eta = 0.0;
    s.camera.velocity_dir = {0.0, 0.0, -1.0};
    s.camera.rel_flags    = physics::kRelFlagAllPhysics;
    s.tonemap_exposure    = 1.0f;
    s.enable_ssaa         = true;

    const std::array<glm::vec3, 4> cube_centers = {{
        {-3.5f,  2.2f, -12.0f},
        { 3.5f,  2.2f, -12.0f},
        {-3.5f, -2.2f, -12.0f},
        { 3.5f, -2.2f, -12.0f},
    }};
    for (uint32_t i = 0; i < cube_centers.size(); ++i) {
        glm::mat4 m = glm::translate(glm::mat4(1.0f), cube_centers[i]);
        s.instances.push_back({m, i, cube_blas_idx});
    }

    s.spheres.push_back(makeSphere({0.0, 0.0, -10.0}, 1.2, {0.95047f, 1.00000f, 1.08883f}, 0u));

    const uint32_t target_px = (width * 3u) / 4u;
    const uint32_t target_py = height / 4u;
    const double   aspect    = static_cast<double>(width) / static_cast<double>(height);
    const double   tan_y     = std::tan(0.5 * 60.0 * (kPi / 180.0));
    const double   tan_x     = tan_y * aspect;
    const double   nx        = ((static_cast<double>(target_px) + 0.5) / static_cast<double>(width)) * 2.0 - 1.0;
    const double   ny        = 1.0 - ((static_cast<double>(target_py) + 0.5) / static_cast<double>(height)) * 2.0;
    const glm::dvec3 star_dir = glm::normalize(glm::dvec3(nx * tan_x, ny * tan_y, -1.0));
    s.stars.push_back(makeCalibratedG2VStar(star_dir));

    return s;
}

GateTile evaluateGate2DeadStop(const SceneSetup& scene,
                               const std::vector<float>& linear_rgba32f,
                               const std::vector<float>& diag_rgba32f,
                               const std::vector<uint8_t>& srgb_rgba8,
                               uint32_t vvl_errors,
                               const std::vector<core::PassTiming>& timings) {
    const FiniteStats st = scanBuffers(linear_rgba32f, diag_rgba32f);
    const uint32_t w = scene.camera.width;
    const uint32_t h = scene.camera.height;

    double max_pos_err_px = 0.0;
    double max_depth_err  = 0.0;

    for (const auto& inst : scene.instances) {
        const float target_id = static_cast<float>(1000u + inst.custom_id);
        double ex_min_x =  1e9, ex_max_x = -1e9;
        double ex_min_y =  1e9, ex_max_y = -1e9;
        for (int s = 0; s < 8; ++s) {
            const glm::vec4 local((s & 1) ? 0.5f : -0.5f,
                                  (s & 2) ? 0.5f : -0.5f,
                                  (s & 4) ? 0.5f : -0.5f, 1.0f);
            const glm::vec4 wp = inst.transform * local;
            const glm::dvec2 p = projectPinholePixel({wp.x, wp.y, wp.z}, scene.camera);
            ex_min_x = std::min(ex_min_x, p.x);
            ex_max_x = std::max(ex_max_x, p.x);
            ex_min_y = std::min(ex_min_y, p.y);
            ex_max_y = std::max(ex_max_y, p.y);
        }
        const int exp_x0 = static_cast<int>(std::ceil(ex_min_x));
        const int exp_x1 = static_cast<int>(std::floor(ex_max_x));
        const int exp_y0 = static_cast<int>(std::ceil(ex_min_y));
        const int exp_y1 = static_cast<int>(std::floor(ex_max_y));

        int obs_x0 = static_cast<int>(w), obs_x1 = -1;
        int obs_y0 = static_cast<int>(h), obs_y1 = -1;
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                if (std::abs(diag_rgba32f[(static_cast<size_t>(y) * w + x) * 4 + 2] - target_id) < 0.25f) {
                    obs_x0 = std::min(obs_x0, static_cast<int>(x));
                    obs_x1 = std::max(obs_x1, static_cast<int>(x));
                    obs_y0 = std::min(obs_y0, static_cast<int>(y));
                    obs_y1 = std::max(obs_y1, static_cast<int>(y));
                }
            }
        }
        max_pos_err_px = std::max({max_pos_err_px,
                                   std::abs(static_cast<double>(obs_x0 - exp_x0)),
                                   std::abs(static_cast<double>(obs_x1 - exp_x1)),
                                   std::abs(static_cast<double>(obs_y0 - exp_y0)),
                                   std::abs(static_cast<double>(obs_y1 - exp_y1))});
    }

    {
        double sum_x = 0.0, sum_y = 0.0;
        uint64_t cnt = 0;
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                if (std::abs(diag_rgba32f[(static_cast<size_t>(y) * w + x) * 4 + 2] - 1.0f) < 0.25f) {
                    sum_x += static_cast<double>(x);
                    sum_y += static_cast<double>(y);
                    ++cnt;
                }
            }
        }
        if (cnt > 0) {
            const glm::dvec2 obs_c(sum_x / static_cast<double>(cnt), sum_y / static_cast<double>(cnt));
            const auto& sph = scene.spheres[0];
            const glm::dvec2 exp_c = projectPinholePixel({sph.center[0], sph.center[1], sph.center[2]}, scene.camera);
            max_pos_err_px = std::max(max_pos_err_px, glm::length(obs_c - exp_c));

            const uint32_t cx = static_cast<uint32_t>(std::round(exp_c.x));
            const uint32_t cy = static_cast<uint32_t>(std::round(exp_c.y));
            const double obs_t = static_cast<double>(diag_rgba32f[(static_cast<size_t>(cy) * w + cx) * 4 + 0]);
            max_depth_err = std::max(max_depth_err, std::abs(obs_t - (std::abs(sph.center[2]) - sph.radius)));
        } else {
            max_pos_err_px = 999.0;
        }
    }

    double star_pos_err_px   = 999.0;
    double star_cie_x        = 0.0;
    double star_cie_y        = 0.0;
    double star_cie_err      = 999.0;
    double star_flux_rel_err = 999.0;

    const auto bb_ref = physics::evaluateBlackbodyCIE(5778.0);
    const double omega_star_exact = kPi * std::pow(physics::kSolarRadiusM / (10.0 * physics::kParsecMeters), 2.0);
    const double flux_exact       = bb_ref.L_vis_cd_m2 * omega_star_exact;

    if (!scene.stars.empty()) {
        const auto& star = scene.stars[0];
        const glm::dvec2 exp_star_px = projectPinholePixel(
            {star.world_pos[0], star.world_pos[1], star.world_pos[2]}, scene.camera);

        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                const size_t i = static_cast<size_t>(y) * w + x;
                if (std::abs(diag_rgba32f[i * 4 + 2] - 2000.0f) < 0.25f) {
                    star_pos_err_px = std::hypot(static_cast<double>(x) - exp_star_px.x,
                                                 static_cast<double>(y) - exp_star_px.y);
                    if (readCieXY(linear_rgba32f, w, x, y, star_cie_x, star_cie_y)) {
                        star_cie_err = std::max(std::abs(star_cie_x - bb_ref.x_cie),
                                                std::abs(star_cie_y - bb_ref.y_cie));
                        const double Y = static_cast<double>(linear_rgba32f[i * 4 + 1]);
                        const double flux_gpu = Y * pixelSolidAngleCPU(x, y, scene.camera);
                        star_flux_rel_err = std::abs(flux_gpu - flux_exact) / flux_exact;
                    }
                }
            }
        }
    }

    max_pos_err_px = std::max(max_pos_err_px, star_pos_err_px);

    const bool pass = (st.nan_count == 0)
                   && (st.inf_count == 0)
                   && (vvl_errors == 0)
                   && (max_pos_err_px < 0.1)
                   && (st.max_abs_d_minus_1 < 1e-6)
                   && (star_cie_err < 0.0005)
                   && (star_flux_rel_err <= 0.002);

    GateTile tile{};
    tile.title          = "GATE 2: DEAD-STOP (BETA=0)";
    tile.passed         = pass;
    tile.width          = w;
    tile.height         = h;
    tile.linear_rgba32f = linear_rgba32f;
    tile.srgb_rgba8     = srgb_rgba8;
    tile.timings        = timings;

    char buf[160];
    std::snprintf(buf, sizeof(buf), "POS=%.3fPX DERR=%.1e XYERR=%.5f FLUX=%.3f%%",
                  max_pos_err_px, st.max_abs_d_minus_1, star_cie_err, star_flux_rel_err * 100.0);
    tile.subtitle = buf;

    tile.metrics = {
        {"nan_count", st.nan_count},
        {"inf_count", st.inf_count},
        {"vvl_errors", vvl_errors},
        {"max_positional_error_px", max_pos_err_px},
        {"max_depth_error_m", max_depth_err},
        {"max_abs_doppler_minus_1", st.max_abs_d_minus_1},
        {"g2v_cie_xy_measured", {star_cie_x, star_cie_y}},
        {"g2v_cie_xy_expected", {bb_ref.x_cie, bb_ref.y_cie}},
        {"g2v_cie_xy_max_err", star_cie_err},
        {"g2v_flux_rel_err_pct", star_flux_rel_err * 100.0},
    };
    return tile;
}

// ============================================================================
// GATE 3: TERRELL-PENROSE (beta = 0.9, R/d = 1/3 at theta = 90 deg)
// ============================================================================
SceneSetup buildGate3TerrellPenroseScene(uint32_t width, uint32_t height) {
    SceneSetup s{};
    s.camera.width        = width;
    s.camera.height       = height;
    s.camera.vfov_deg     = 36.0;
    s.camera.rapidity_eta = std::atanh(0.9);
    s.camera.velocity_dir = {0.0, 0.0, -1.0};
    s.camera.rel_flags    = physics::kRelFlagAllPhysics | physics::kRelFlagSurfaceGridTex;
    s.tonemap_exposure    = 0.35f;
    s.enable_ssaa         = true;

    const double aim_theta = 27.1896 * (kPi / 180.0);
    s.camera.forward = glm::normalize(glm::dvec3(std::sin(aim_theta), 0.0, -std::cos(aim_theta)));
    s.camera.up      = {0.0, 1.0, 0.0};
    s.camera.right   = glm::normalize(glm::cross(s.camera.forward, s.camera.up));

    s.spheres.push_back(makeSphere({30.0, 0.0, 0.0}, 10.0, {0.95f, 1.00f, 1.05f}, 1u));
    return s;
}

GateTile evaluateGate3TerrellPenrose(const SceneSetup& scene,
                                     const std::vector<float>& linear_rgba32f,
                                     const std::vector<float>& diag_rgba32f,
                                     const std::vector<uint8_t>& srgb_rgba8,
                                     uint32_t active_ssaa_tiles,
                                     uint32_t vvl_errors,
                                     const std::vector<core::PassTiming>& timings) {
    const FiniteStats st = scanBuffers(linear_rgba32f, diag_rgba32f);
    const uint32_t w = scene.camera.width;
    const uint32_t h = scene.camera.height;
    const glm::dvec3 v_hat = glm::normalize(scene.camera.velocity_dir);

    double theta_min =  1e9;
    double theta_max = -1e9;
    uint64_t hit_count = 0;

    for (uint32_t y = 0; y < h; ++y) {
        for (uint32_t x = 0; x < w; ++x) {
            if (std::abs(diag_rgba32f[(static_cast<size_t>(y) * w + x) * 4 + 2] - 1.0f) < 0.25f) {
                const glm::dvec3 d_obs = observerRayDirection(x, y, scene.camera);
                const double th = std::acos(std::clamp(glm::dot(d_obs, v_hat), -1.0, 1.0));
                theta_min = std::min(theta_min, th);
                theta_max = std::max(theta_max, th);
                ++hit_count;
            }
        }
    }

    double forward_shift_deg  = 0.0;
    double r_app_parallel_deg = 0.0;
    double r_app_perp_deg     = 0.0;
    double circularity        = 0.0;

    if (hit_count > 100) {
        const double theta_center = 0.5 * (theta_min + theta_max);
        forward_shift_deg  = (0.5 * kPi - theta_center) * (180.0 / kPi);
        r_app_parallel_deg = 0.5 * (theta_max - theta_min) * (180.0 / kPi);

        const glm::dvec3 e_perp(0.0, 1.0, 0.0);
        double perp_max = 0.0;
        for (uint32_t y = 0; y < h; ++y) {
            for (uint32_t x = 0; x < w; ++x) {
                if (std::abs(diag_rgba32f[(static_cast<size_t>(y) * w + x) * 4 + 2] - 1.0f) < 0.25f) {
                    const glm::dvec3 d_obs = observerRayDirection(x, y, scene.camera);
                    perp_max = std::max(perp_max, std::asin(std::clamp(std::abs(glm::dot(d_obs, e_perp)), 0.0, 1.0)));
                }
            }
        }
        r_app_perp_deg = perp_max * (180.0 / kPi);
        circularity    = (r_app_perp_deg > 1e-6) ? (r_app_parallel_deg / r_app_perp_deg) : 0.0;
    }

    constexpr double kExpectedShiftDeg = 62.8104;
    const double shift_err_deg = std::abs(forward_shift_deg - kExpectedShiftDeg);
    const double circ_err      = std::abs(circularity - 1.0);

    const bool pass = (st.nan_count == 0)
                   && (st.inf_count == 0)
                   && (vvl_errors == 0)
                   && (circ_err <= 0.005)
                   && (shift_err_deg <= 0.05);

    GateTile tile{};
    tile.title          = "GATE 3: TERRELL-PENROSE (BETA=0.9)";
    tile.passed         = pass;
    tile.width          = w;
    tile.height         = h;
    tile.linear_rgba32f = linear_rgba32f;
    tile.srgb_rgba8     = srgb_rgba8;
    tile.timings        = timings;

    char buf[160];
    std::snprintf(buf, sizeof(buf), "CIRC=%.4f SHIFT=%.3fDEG R=%.3fDEG SSAA=%u",
                  circularity, forward_shift_deg, r_app_parallel_deg, active_ssaa_tiles);
    tile.subtitle = buf;

    tile.metrics = {
        {"nan_count", st.nan_count},
        {"inf_count", st.inf_count},
        {"vvl_errors", vvl_errors},
        {"sphere_hit_pixels", hit_count},
        {"circularity", circularity},
        {"circularity_err", circ_err},
        {"forward_shift_deg", forward_shift_deg},
        {"forward_shift_expected_deg", kExpectedShiftDeg},
        {"forward_shift_err_deg", shift_err_deg},
        {"apparent_radius_parallel_deg", r_app_parallel_deg},
        {"apparent_radius_perp_deg", r_app_perp_deg},
        {"active_ssaa_tiles", active_ssaa_tiles},
    };
    return tile;
}

// ============================================================================
// GATE 4: EXTREME-GAMMA (beta = 0.99999999, gamma = 7071.07)
// CMB monopole at gamma = 147, 1060, 7071.07 + 0.15 deg telephoto radial rings
// Targets: (0.6631, 0.3363), (0.3262, 0.3360), (0.2477, 0.2452), Delta xy <= 0.003
// ============================================================================
SceneSetup buildGate4ExtremeGammaScene(uint32_t width, uint32_t height, double gamma, double vfov_deg) {
    SceneSetup s{};
    s.camera.width        = width;
    s.camera.height       = height;
    s.camera.vfov_deg     = vfov_deg;
    s.camera.rapidity_eta = std::acosh(gamma);
    s.camera.velocity_dir = {0.0, 0.0, -1.0};
    s.camera.forward      = {0.0, 0.0, -1.0};
    s.camera.right        = {1.0, 0.0, 0.0};
    s.camera.up           = {0.0, 1.0, 0.0};
    s.camera.cmb_temp_k   = static_cast<float>(physics::kCmbTempK);
    s.camera.scene_mode   = 1u; // Pure CMB monopole T0 = 2.72548 K
    s.camera.rel_flags    = physics::kRelFlagAllPhysics;
    s.camera.fp64_gate_override = 1; // Wave-gated 26-FLOP FP64 (exercises real wave gating at gamma=7071!)
    s.tonemap_exposure    = (gamma > 2000.0) ? 2.5e-10f : ((gamma > 500.0) ? 1.0e-9f : 100.0f);
    s.enable_ssaa         = false;
    return s;
}

GateTile evaluateGate4ExtremeGamma(uint32_t width,
                                   uint32_t height,
                                   const std::vector<ExtremeGammaSnapshot>& snapshots,
                                   const std::vector<uint8_t>& showcase_srgb_rgba8,
                                   uint32_t vvl_errors,
                                   const std::vector<core::PassTiming>& timings) {
    struct TargetSpec {
        double gamma;
        double exp_x;
        double exp_y;
    };
    const std::array<TargetSpec, 3> pole_targets = {{
        {147.0,     0.6631, 0.3363},
        {1060.0,    0.3262, 0.3360},
        {7071.0678, 0.2477, 0.2452},
    }};

    uint64_t total_nans = 0;
    uint64_t total_infs = 0;
    double   max_dxy    = 0.0;
    bool     all_ok     = (snapshots.size() == 3);

    nlohmann::json snap_json = nlohmann::json::array();
    const uint32_t cx = width / 2u;
    const uint32_t cy = height / 2u;

    for (size_t idx = 0; idx < snapshots.size() && idx < 3; ++idx) {
        const auto& sn  = snapshots[idx];
        const auto& tgt = pole_targets[idx];
        total_nans += sn.nan_count;
        total_infs += sn.inf_count;

        double mx = 0.0, my = 0.0;
        const bool valid = readCieXY(sn.linear_rgba32f, width, cx, cy, mx, my);
        const double dxy = valid ? std::hypot(mx - tgt.exp_x, my - tgt.exp_y) : 999.0;
        max_dxy = std::max(max_dxy, dxy);
        all_ok  = all_ok && valid && (dxy <= 0.003);

        snap_json.push_back({
            {"gamma", sn.gamma},
            {"measured_xy", {mx, my}},
            {"expected_xy", {tgt.exp_x, tgt.exp_y}},
            {"delta_xy", dxy},
        });
    }

    // Also verify radial telephoto rings in the gamma = 7071.07 (FOV = 0.15 deg) snapshot:
    //   theta' = 0.000' -> 38544 K (0.2477, 0.2452)
    //   theta' = 1.158' ->  5778 K (0.3262, 0.3360)
    //   theta' = 3.337' ->   801 K (0.6631, 0.3363)
    nlohmann::json rings_json = nlohmann::json::array();
    if (snapshots.size() >= 3) {
        const auto& s7071 = snapshots[2];
        const double aspect   = static_cast<double>(width) / static_cast<double>(height);
        const double tan_y    = std::tan(0.5 * s7071.vfov_deg * (kPi / 180.0));
        const double tan_x    = tan_y * aspect;

        struct RingSpec { double arcmin; double exp_x; double exp_y; const char* label; };
        const std::array<RingSpec, 3> rings = {{
            {0.000, 0.2477, 0.2452, "pole_38544K"},
            {1.158, 0.3262, 0.3360, "ring_5778K"},
            {3.337, 0.6631, 0.3363, "ring_801K"},
        }};

        for (const auto& rg : rings) {
            const double th_rad = (rg.arcmin / 60.0) * (kPi / 180.0);
            const double nx     = std::tan(th_rad) / tan_x;
            const uint32_t px   = std::min(width - 1u,
                                           static_cast<uint32_t>(std::round((nx * 0.5 + 0.5) * width - 0.5)));
            double rx = 0.0, ry = 0.0;
            const bool valid = readCieXY(s7071.linear_rgba32f, width, px, cy, rx, ry);
            const double dxy = valid ? std::hypot(rx - rg.exp_x, ry - rg.exp_y) : 999.0;
            max_dxy = std::max(max_dxy, dxy);
            all_ok  = all_ok && valid && (dxy <= 0.003);

            rings_json.push_back({
                {"ring", rg.label},
                {"theta_arcmin", rg.arcmin},
                {"sample_px", {px, cy}},
                {"measured_xy", {rx, ry}},
                {"expected_xy", {rg.exp_x, rg.exp_y}},
                {"delta_xy", dxy},
            });
        }
    }

    const bool pass = all_ok && (total_nans == 0) && (total_infs == 0) && (vvl_errors == 0);

    GateTile tile{};
    tile.title          = "GATE 4: EXTREME-GAMMA (G=7071 CMB)";
    tile.passed         = pass;
    tile.width          = width;
    tile.height         = height;
    tile.linear_rgba32f = snapshots.empty() ? std::vector<float>{} : snapshots.back().linear_rgba32f;
    tile.srgb_rgba8     = showcase_srgb_rgba8;
    tile.timings        = timings;

    char buf[160];
    std::snprintf(buf, sizeof(buf), "MAX_DXY=%.5f (LIM 0.003) NAN=%llu INF=%llu",
                  max_dxy, static_cast<unsigned long long>(total_nans),
                  static_cast<unsigned long long>(total_infs));
    tile.subtitle = buf;

    tile.metrics = {
        {"nan_count", total_nans},
        {"inf_count", total_infs},
        {"vvl_errors", vvl_errors},
        {"max_delta_xy", max_dxy},
        {"pole_snapshots", snap_json},
        {"radial_rings_gamma7071", rings_json},
    };
    return tile;
}

// ============================================================================
// GATE 5: RINDLER FREEZING (1g hyperbolic rocket)
// ============================================================================
SceneSetup buildGate5RindlerSnapshotScene(uint32_t width, uint32_t height, double tau_yr) {
    const auto rs = physics::evaluateRindlerRearBeacon(tau_yr, physics::kStandardG);

    SceneSetup s{};
    s.camera.width        = width;
    s.camera.height       = height;
    s.camera.vfov_deg     = (rs.x_ship_ly > 2.0) ? 12.0 : 40.0;
    s.camera.rapidity_eta = rs.eta;
    s.camera.velocity_dir = {0.0, 0.0, -1.0};
    s.camera.t_obs_scene  = rs.t_earth_yr;
    s.camera.world_pos    = {0.0, 0.0, -rs.x_ship_ly};
    s.camera.rel_flags    = physics::kRelFlagAllPhysics;
    s.camera.fp64_gate_override = 2;

    s.camera.forward = {0.0, 0.0, 1.0};
    s.camera.up      = {0.0, 1.0, 0.0};
    s.camera.right   = {-1.0, 0.0, 0.0};
    s.tonemap_exposure = 1.0e-7f;
    s.enable_ssaa      = false;

    const double beacon_radius_ly = 4.0;
    const double eps_ly           = (tau_yr == 0.0) ? 1.0e-9 : 0.0;
    const glm::dvec3 beacon_world(0.0, 0.0, beacon_radius_ly + eps_ly);
    const glm::dvec3 rel_center = physics::floatingOriginShift(beacon_world, s.camera.world_pos);

    s.spheres.push_back(makeSphere(rel_center, beacon_radius_ly, {1.0f, 1.0f, 1.0f},
                                   2u, 5778.0f, 1.0f, 1.0f));
    return s;
}

GateTile evaluateGate5Rindler(uint32_t width,
                              uint32_t height,
                              const std::vector<RindlerProbeMeasurement>& samples,
                              const std::vector<float>& showcase_linear_rgba32f,
                              const std::vector<uint8_t>& showcase_srgb_rgba8,
                              uint32_t vvl_errors,
                              const std::vector<core::PassTiming>& timings) {
    uint64_t total_nans = 0;
    uint64_t total_infs = 0;
    double max_flux_rel_err = 0.0;
    double max_flux_ev_err  = 0.0;
    double max_t_ret_err_yr = 0.0;
    bool all_valid = !samples.empty();

    nlohmann::json sample_rows = nlohmann::json::array();
    for (const auto& m : samples) {
        total_nans += m.nan_count;
        total_infs += m.inf_count;

        const auto ref = physics::evaluateRindlerRearBeacon(m.tau_yr, physics::kStandardG);
        const bool probe_ok = (m.probe.valid == 1u) && (std::abs(m.probe.hit_id - 1.0f) < 0.25f);
        all_valid = all_valid && probe_ok;

        const double flux_rel_err = std::abs(m.probe.bolometric_flux - ref.flux_ratio_d4) / ref.flux_ratio_d4;
        const double ev_meas      = (m.probe.bolometric_flux > 0.0) ? std::log2(m.probe.bolometric_flux) : -999.0;
        const double ev_err       = std::abs(ev_meas - ref.flux_ev);
        const double t_ret_err    = std::abs(m.probe.t_ret_scene - ref.t_ret_beacon_yr);

        max_flux_rel_err = std::max(max_flux_rel_err, flux_rel_err);
        max_flux_ev_err  = std::max(max_flux_ev_err, ev_err);
        max_t_ret_err_yr = std::max(max_t_ret_err_yr, t_ret_err);

        sample_rows.push_back({
            {"tau_yr", m.tau_yr},
            {"flux_gpu", m.probe.bolometric_flux},
            {"flux_exact", ref.flux_ratio_d4},
            {"flux_rel_err_pct", flux_rel_err * 100.0},
            {"flux_ev_gpu", ev_meas},
            {"flux_ev_exact", ref.flux_ev},
            {"t_ret_gpu_yr", m.probe.t_ret_scene},
            {"t_ret_exact_yr", ref.t_ret_beacon_yr},
            {"t_ret_err_yr", t_ret_err},
            {"doppler_gpu", m.probe.doppler_total},
        });
    }

    const bool pass = all_valid
                   && (total_nans == 0)
                   && (total_infs == 0)
                   && (vvl_errors == 0)
                   && (max_flux_rel_err <= 0.005)
                   && (max_flux_ev_err <= 0.01)
                   && (max_t_ret_err_yr < 1.0e-5);

    GateTile tile{};
    tile.title          = "GATE 5: RINDLER FREEZING (1G)";
    tile.passed         = pass;
    tile.width          = width;
    tile.height         = height;
    tile.linear_rgba32f = showcase_linear_rgba32f;
    tile.srgb_rgba8     = showcase_srgb_rgba8;
    tile.timings        = timings;

    char buf[160];
    std::snprintf(buf, sizeof(buf), "MAXFLUX=%.4f%% MAXEV=%.4f TRETERR=%.1eYR",
                  max_flux_rel_err * 100.0, max_flux_ev_err, max_t_ret_err_yr);
    tile.subtitle = buf;

    tile.metrics = {
        {"nan_count", total_nans},
        {"inf_count", total_infs},
        {"vvl_errors", vvl_errors},
        {"max_flux_rel_err_pct", max_flux_rel_err * 100.0},
        {"max_flux_ev_err", max_flux_ev_err},
        {"max_t_ret_err_yr", max_t_ret_err_yr},
        {"horizon_x_ly", physics::evaluateRindlerRearBeacon(0.0).horizon_x_ly},
        {"samples", sample_rows},
    };
    return tile;
}

} // namespace relsim::verify
