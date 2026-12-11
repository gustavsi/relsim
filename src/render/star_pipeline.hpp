#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <volk.h>

#include "core/vma_allocator.hpp"
#include "physics/relativity_fp64.hpp"

namespace relsim::core {
class VulkanContext;
}

namespace relsim::explore { struct Atlas; }

namespace relsim::render {

struct StarPipelineStats {
    uint32_t total_catalog_stars = 0;
    uint32_t visible_stars       = 0;
    uint32_t promoted_stars      = 0;
};

class StarPipeline {
public:
    StarPipeline() = default;
    ~StarPipeline();

    bool init(const core::VulkanContext& ctx,
              const std::string& cull_spv_path,
              const std::string& splat_spv_path,
              const std::string& catalog_bin_path,
              uint32_t max_width = 3840,
              uint32_t max_height = 2160,
              const explore::Atlas* atlas = nullptr);
    void selectGalaxy(size_t index);
    void shutdown();

    void dispatch(VkCommandBuffer cmd,
                  const physics::CameraConfig& cam,
                  VkImageView blackbody_lut_view,
                  VkSampler blackbody_sampler,
                  VkImageView in_diag_view,
                  VkImageView io_linear_xyz_view,
                  float ev_cull_floor = 1e-18f,
                  float gain_scale = 1.0f) const;

    [[nodiscard]] StarPipelineStats readbackStats() const;
    [[nodiscard]] uint32_t catalogCount() const noexcept { return catalog_count_; }

private:
    static constexpr uint32_t kMaxStarsPerTile  = 128;
    static constexpr uint32_t kMaxVisibleStars  = 262144;
    static constexpr uint32_t kMaxPromotedStars = 256;

    const core::VulkanContext* ctx_ = nullptr;
    struct CatalogRange { uint32_t first, count; };
    std::vector<CatalogRange>     catalogs_;
    VkDeviceSize                  catalog_offset_ = 0;
    uint32_t                      catalog_count_ = 0;
    uint32_t                   max_tiles_     = 0;

    VkDescriptorSetLayout cull_set_layout_   = VK_NULL_HANDLE;
    VkPipelineLayout      cull_pipe_layout_  = VK_NULL_HANDLE;
    VkPipeline            cull_pipeline_     = VK_NULL_HANDLE;

    VkDescriptorSetLayout splat_set_layout_  = VK_NULL_HANDLE;
    VkPipelineLayout      splat_pipe_layout_ = VK_NULL_HANDLE;
    VkPipeline            splat_pipeline_    = VK_NULL_HANDLE;

    core::AllocatedBuffer catalog_buf_;
    core::AllocatedBuffer visible_buf_;
    core::AllocatedBuffer counters_buf_;
    core::AllocatedBuffer tile_counts_buf_;
    core::AllocatedBuffer tile_indices_buf_;
    core::AllocatedBuffer promoted_buf_;
};

} // namespace relsim::render
