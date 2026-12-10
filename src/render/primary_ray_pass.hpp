#pragma once

#include <array>
#include <string>

#include <volk.h>

#include "physics/relativity_fp64.hpp"
#include "render/bvh_manager.hpp"

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

struct SpectralBindings {
    VkImageView                blackbody_lut_view   = VK_NULL_HANDLE;
    VkSampler                  blackbody_sampler    = VK_NULL_HANDLE;
    VkImageView                surface_tex_view     = VK_NULL_HANDLE;
    VkSampler                  surface_sampler      = VK_NULL_HANDLE;
    VkImageView                materials_16_view    = VK_NULL_HANDLE;
    std::array<VkImageView, 4> atmo_lut_views{};
    VkSampler                  atmo_sampler         = VK_NULL_HANDLE;
    VkImageView                cmb_oct_view         = VK_NULL_HANDLE;
    VkImageView                dust_oct_view        = VK_NULL_HANDLE;
    VkSampler                  sky_sampler          = VK_NULL_HANDLE;
};

class PrimaryRayPass {
public:
    PrimaryRayPass() = default;
    ~PrimaryRayPass();

    bool init(const core::VulkanContext& ctx, const std::string& spv_path);
    void shutdown();

    void dispatch(VkCommandBuffer cmd,
                  const std::array<VkAccelerationStructureKHR, BvhManager::kTotalTlasSlots>& tlas_array,
                  VkImageView out_linear_xyz_view,
                  VkImageView out_diag_view,
                  VkImageView out_ssaa_aux_view,
                  const SpectralBindings& spec,
                  const physics::CameraBoostPC& pc) const;

private:
    VkDevice              device_      = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_  = VK_NULL_HANDLE;
    VkPipelineLayout      pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline            pipeline_    = VK_NULL_HANDLE;
};

} // namespace relsim::render
