#pragma once

#include <cstdint>
#include <string>

#include <glm/glm.hpp>
#include <volk.h>

#include "physics/relativity_fp64.hpp"

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

struct BlackHoleRenderParams {
    glm::dvec3 ship_pos_km{0.0, 0.0, 0.0};                  // Exact FP64 ship position in real km
    glm::dvec3 bh_world_km{205.0e6, 72.0e6, -592.0e6};      // Sgr A* / Gargantua (4.21 AU away)
    double     bh_rs_km     = 12.0e6;                       // Exact Sgr A* Schwarzschild radius = 12,000,000 km!
    glm::dvec3 sun0_world_km{-56.0e6, 28.0e6, -135.9e6};    // Helios Prime (1.000 AU away)
    double     sun0_rad_km  = 696340.0;                     // Exact Solar radius = 696,340 km (109x Earth!)
    float      sun0_temp    = 5778.0f;
    glm::dvec3 sun1_world_km{950.0e6, -320.0e6, -2500.0e6}; // Rigel Beacon (~18 AU away)
    double     sun1_rad_km  = 54.0e6;                       // Exact Blue Supergiant radius (~78 R_sun!)
    float      sun1_temp    = 12500.0f;
    float      time_s        = 0.0f;
    float      mw_gain       = 0.13f;                       // Milky Way Galactic Core brightness
    glm::vec3  atmo_up{0.0f, 1.0f, 0.0f};                   // Local planet zenith when inside atmosphere
    float      atmo_density  = 0.0f;                        // 0 = space, 1 = surface sea-level sky
    glm::vec3  atmo_tint{0.14f, 0.44f, 1.05f};              // Rayleigh scattering hue
    float      atmo_sun_elev = 0.6f;                        // Solar elevation (-1..+1)
};

// Wave32 General-Relativistic Schwarzschild Black Hole + Milky Way Core + Solar Coronas Pass
class BlackHolePass {
public:
    BlackHolePass() = default;
    ~BlackHolePass();

    BlackHolePass(const BlackHolePass&) = delete;
    BlackHolePass& operator=(const BlackHolePass&) = delete;

    bool init(const core::VulkanContext& ctx, const std::string& spv_path);
    void shutdown();

    void dispatch(VkCommandBuffer cmd,
                  const physics::CameraConfig& cam,
                  VkImageView in_diag_view,
                  VkImageView blackbody_lut_view,
                  VkSampler blackbody_sampler,
                  VkImageView io_linear_xyz_view,
                  const BlackHoleRenderParams& params) const;

private:
    const core::VulkanContext* ctx_        = nullptr;
    VkDescriptorSetLayout      set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout           pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline                 pipeline_   = VK_NULL_HANDLE;
};

} // namespace relsim::render
