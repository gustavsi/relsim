#pragma once

#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

#include "physics/relativity_fp64.hpp"
#include "render/bvh_manager.hpp"
#include "render/post_hdr_pass.hpp"
#include "render/star_pipeline.hpp"
#include "verify/contact_sheet.hpp"

namespace relsim::verify {

struct SceneSetup {
    physics::CameraConfig                 camera;
    std::vector<render::TlasInstanceDesc> instances;
    std::vector<render::MovingGroupInput> moving_groups;
    std::vector<physics::AnalyticSphere>  spheres;
    std::vector<physics::PointStar>       stars;
    float                                 tonemap_exposure = 1.0f;
    bool                                  enable_ssaa      = true;
    float                                 ssaa_doppler_thr = 20.0f;
    bool                                  enable_star_cat  = false;
    float                                 star_gain_scale  = 1.0e8f;
    bool                                  enable_nebula    = false;
    glm::vec3                             nebula_box_min{-12.0f, -8.0f, -34.0f};
    glm::vec3                             nebula_box_max{ 12.0f,  8.0f, -16.0f};
    float                                 nebula_gain      = 0.14f;
};

// Gate 1: Sanity (beta = 0.5, full M3 mixed scene: static+moving BVH8, 16-band planet+atmo, 65k stars, nebula, SSAA)
SceneSetup buildGate1SanityScene(uint32_t width, uint32_t height, uint32_t cube_blas_idx);
GateTile   evaluateGate1Sanity(const SceneSetup& scene,
                               const std::vector<float>& linear_rgba32f,
                               const std::vector<float>& diag_rgba32f,
                               const std::vector<uint8_t>& srgb_rgba8,
                               uint32_t active_ssaa_tiles,
                               const render::StarPipelineStats& star_stats,
                               const render::FftIntegrityReport& fft_report,
                               double vram_allocated_mb,
                               uint32_t vvl_errors,
                               const std::vector<core::PassTiming>& timings);

// Gate 2: Dead-Stop (beta = 0, BVH8 cube grid + analytic sphere + calibrated G2V 5778 K @ 10 pc)
SceneSetup buildGate2DeadStopScene(uint32_t width, uint32_t height, uint32_t cube_blas_idx);
GateTile   evaluateGate2DeadStop(const SceneSetup& scene,
                                 const std::vector<float>& linear_rgba32f,
                                 const std::vector<float>& diag_rgba32f,
                                 const std::vector<uint8_t>& srgb_rgba8,
                                 uint32_t vvl_errors,
                                 const std::vector<core::PassTiming>& timings);

// Gate 3: Terrell-Penrose (beta = 0.9, R/d = 1/3 at theta = 90 deg)
SceneSetup buildGate3TerrellPenroseScene(uint32_t width, uint32_t height);
GateTile   evaluateGate3TerrellPenrose(const SceneSetup& scene,
                                       const std::vector<float>& linear_rgba32f,
                                       const std::vector<float>& diag_rgba32f,
                                       const std::vector<uint8_t>& srgb_rgba8,
                                       uint32_t active_ssaa_tiles,
                                       uint32_t vvl_errors,
                                       const std::vector<core::PassTiming>& timings);

// Gate 4: Extreme-gamma (CMB monopole at gamma = 147, 1060, 7071.07 + 0.15 deg telephoto radial rings)
SceneSetup buildGate4ExtremeGammaScene(uint32_t width, uint32_t height, double gamma, double vfov_deg);

struct ExtremeGammaSnapshot {
    double             gamma     = 1.0;
    double             vfov_deg  = 0.15;
    std::vector<float> linear_rgba32f;
    uint64_t           nan_count = 0;
    uint64_t           inf_count = 0;
};

GateTile evaluateGate4ExtremeGamma(uint32_t width,
                                   uint32_t height,
                                   const std::vector<ExtremeGammaSnapshot>& snapshots,
                                   const std::vector<uint8_t>& showcase_srgb_rgba8,
                                   uint32_t vvl_errors,
                                   const std::vector<core::PassTiming>& timings);

// Gate 5: Rindler Freezing (1g hyperbolic rocket, rear blackbody beacon at d=0, tau in {0, 0.5, 1, 2, 3, 5} yr)
SceneSetup buildGate5RindlerSnapshotScene(uint32_t width, uint32_t height, double tau_yr);

struct RindlerProbeMeasurement {
    double                  tau_yr = 0.0;
    physics::GpuProbeResult probe{};
    uint64_t                nan_count = 0;
    uint64_t                inf_count = 0;
};

GateTile evaluateGate5Rindler(uint32_t width,
                              uint32_t height,
                              const std::vector<RindlerProbeMeasurement>& samples,
                              const std::vector<float>& showcase_linear_rgba32f,
                              const std::vector<uint8_t>& showcase_srgb_rgba8,
                              uint32_t vvl_errors,
                              const std::vector<core::PassTiming>& timings);

} // namespace relsim::verify
