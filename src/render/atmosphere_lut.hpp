#pragma once

#include <array>
#include <cstdint>

#include <volk.h>

#include "core/vma_allocator.hpp"

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

// Precomputed 16-band log-spaced (100-4000 nm) Bruneton/Nishita spectral atmosphere LUTs
// packed into 4 RGBA16F textures (4 bands per texture: Rayleigh lambda^-4 + Mie + Ozone).
class AtmosphereLut16 {
public:
    AtmosphereLut16() = default;
    ~AtmosphereLut16();

    bool init(const core::VulkanContext& ctx);
    void shutdown();

    [[nodiscard]] std::array<VkImageView, 4> views() const noexcept {
        return {lut_imgs_[0].view, lut_imgs_[1].view, lut_imgs_[2].view, lut_imgs_[3].view};
    }
    [[nodiscard]] VkSampler sampler() const noexcept { return sampler_; }

private:
    const core::VulkanContext*         ctx_ = nullptr;
    std::array<core::AllocatedImage, 4> lut_imgs_{};
    VkSampler                          sampler_ = VK_NULL_HANDLE;
};

} // namespace relsim::render
