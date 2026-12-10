#pragma once

#include <cstdint>
#include <string>

#include <glm/glm.hpp>
#include <volk.h>

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

struct CockpitRenderParams {
    uint32_t  width          = 1920;
    uint32_t  height         = 1080;
    float     tan_half_fov_x = 1.0f;
    float     tan_half_fov_y = 0.577f;
    glm::vec3 head_fwd{0.0f, 0.0f, -1.0f};
    glm::vec3 head_right{1.0f, 0.0f, 0.0f};
    glm::vec3 head_up{0.0f, 1.0f, 0.0f};
    glm::vec3 head_eye_pos{0.0f, 0.16f, 0.18f};
    glm::vec3 vel_in_ship{0.0f, 0.0f, -1.0f};
    float     beta           = 0.0f;
    float     gamma          = 1.0f;
    float     throttle_rt    = 0.0f;
    float     brake_lt       = 0.0f;
    float     time_s         = 0.0f;
    float     ship_roll      = 0.0f;
    float     ship_pitch     = 0.0f;
    float     rcs_yaw         = 0.0f;
    float     reentry_heat    = 0.0f;
    float     laser_fire      = 0.0f;
    float     scan_wave       = 0.0f;
    float     fuel_scoop      = 0.0f;
    bool      enable_cockpit  = true;
    bool      enable_dust    = true;
    bool      uncoupled_drift = false;
};

// Wave32 3D PBR Ray-Marched Starship Bridge Interior + Holographic Canopy Pass (linear CIE XYZ HDR)
class CockpitPass {
public:
    CockpitPass() = default;
    ~CockpitPass();

    CockpitPass(const CockpitPass&) = delete;
    CockpitPass& operator=(const CockpitPass&) = delete;

    bool init(const core::VulkanContext& ctx, const std::string& spv_path);
    void shutdown();

    void dispatch(VkCommandBuffer cmd,
                  VkImageView io_linear_xyz_view,
                  VkBuffer exposure_buf,
                  VkDeviceSize exposure_buf_size,
                  const CockpitRenderParams& params) const;

private:
    const core::VulkanContext* ctx_        = nullptr;
    VkDescriptorSetLayout      set_layout_ = VK_NULL_HANDLE;
    VkPipelineLayout           pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline                 pipeline_   = VK_NULL_HANDLE;
};

} // namespace relsim::render
