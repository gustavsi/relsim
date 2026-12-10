#pragma once

#include <cstdint>
#include <string>

#include <glm/glm.hpp>
#include <volk.h>

#include "core/vma_allocator.hpp"
#include "physics/relativity_fp64.hpp"

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

class NebulaVdbPass {
public:
    NebulaVdbPass() = default;
    ~NebulaVdbPass();

    bool init(const core::VulkanContext& ctx,
              const std::string& spv_path,
              const std::string& svdb_path);
    void shutdown();

    void dispatch(VkCommandBuffer cmd,
                  const physics::CameraConfig& cam,
                  const glm::vec3& box_min,
                  const glm::vec3& box_max,
                  VkImageView in_diag_view,
                  VkImageView io_linear_xyz_view,
                  float emission_gain = 0.25f,
                  float dust_sigma = 0.08f) const;

    [[nodiscard]] bool isLoaded() const noexcept { return svdb_buf_.buffer != VK_NULL_HANDLE; }

private:
    const core::VulkanContext* ctx_ = nullptr;
    VkDescriptorSetLayout      set_layout_  = VK_NULL_HANDLE;
    VkPipelineLayout           pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline                 pipeline_    = VK_NULL_HANDLE;
    core::AllocatedBuffer      svdb_buf_;
};

} // namespace relsim::render
