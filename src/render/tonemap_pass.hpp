#pragma once

#include <cstdint>
#include <string>

#include <volk.h>

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

struct TonemapPC {
    uint32_t width    = 0;
    uint32_t height   = 0;
    float    exposure = 1.0f;
    uint32_t mode     = 0;
};

class TonemapPass {
public:
    TonemapPass() = default;
    ~TonemapPass();

    bool init(const core::VulkanContext& ctx, const std::string& spv_path);
    void shutdown();

    void dispatch(VkCommandBuffer cmd,
                  VkImageView in_linear_xyz_view,
                  VkImageView out_srgb_view,
                  const TonemapPC& pc) const;

private:
    VkDevice              device_      = VK_NULL_HANDLE;
    VkDescriptorSetLayout set_layout_  = VK_NULL_HANDLE;
    VkPipelineLayout      pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline            pipeline_    = VK_NULL_HANDLE;
};

} // namespace relsim::render
