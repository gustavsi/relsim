#pragma once

#include <array>
#include <cstdint>
#include <string>

#include <volk.h>

#include "core/vma_allocator.hpp"
#include "physics/relativity_fp64.hpp"
#include "render/bvh_manager.hpp"
#include "render/primary_ray_pass.hpp"

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

class SsaaAdaptivePass {
public:
    SsaaAdaptivePass() = default;
    ~SsaaAdaptivePass();

    bool init(const core::VulkanContext& ctx,
              const std::string& classify_spv_path,
              const std::string& resolve_spv_path,
              uint32_t max_width = 3840,
              uint32_t max_height = 2160);
    void shutdown();

    void dispatch(VkCommandBuffer cmd,
                  const std::array<VkAccelerationStructureKHR, BvhManager::kTotalTlasSlots>& tlas_array,
                  VkImageView in_ssaa_aux_view,
                  VkImageView in_diag_view,
                  VkImageView io_linear_xyz_view,
                  const SpectralBindings& spec,
                  const physics::CameraBoostPC& pc,
                  float doppler_threshold = 20.0f) const;

    [[nodiscard]] uint32_t readbackActiveTileCount() const;

private:
    struct ClassifyPC {
        uint32_t width;
        uint32_t height;
        float    doppler_threshold;
        uint32_t max_tiles;
    };

    const core::VulkanContext* ctx_ = nullptr;
    uint32_t                   max_tiles_ = 0;

    VkDescriptorSetLayout classify_set_layout_  = VK_NULL_HANDLE;
    VkPipelineLayout      classify_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline            classify_pipeline_    = VK_NULL_HANDLE;

    VkDescriptorSetLayout resolve_set_layout_   = VK_NULL_HANDLE;
    VkPipelineLayout      resolve_pipe_layout_  = VK_NULL_HANDLE;
    VkPipeline            resolve_pipeline_     = VK_NULL_HANDLE;

    core::AllocatedBuffer indirect_cmd_buf_;
    core::AllocatedBuffer tile_worklist_buf_;
};

} // namespace relsim::render
