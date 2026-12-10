#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <volk.h>

#include "render/post_hdr_pass.hpp"

namespace relsim::core {

class VulkanContext;

enum class HdrForceMode {
    Auto,
    Pq,
    ScRgb,
    Sdr,
};

struct SwapchainHdrInfo {
    VkFormat                format          = VK_FORMAT_UNDEFINED;
    VkColorSpaceKHR         color_space     = VK_COLOR_SPACE_SRGB_NONLINEAR_KHR;
    VkPresentModeKHR        present_mode    = VK_PRESENT_MODE_FIFO_KHR;
    VkExtent2D              extent{0, 0};
    render::OutputEncoding  output_encoding = render::OutputEncoding::Srgb;
    float                   peak_nits       = 100.0f;
    std::string             mode_label      = "SDR (sRGB)";
    bool                    hdr_metadata_sent = false;
};

class SwapchainHdr {
public:
    SwapchainHdr() = default;
    ~SwapchainHdr();

    bool init(const VulkanContext& ctx,
              uint32_t width,
              uint32_t height,
              HdrForceMode force_mode = HdrForceMode::Auto,
              bool vsync = false);

    bool recreate(uint32_t width, uint32_t height);
    void shutdown();

    VkResult acquireNextImage(VkSemaphore image_available_sem, uint32_t& out_index) const;
    VkResult present(VkSemaphore render_finished_sem, uint32_t image_index) const;

    [[nodiscard]] VkSwapchainKHR handle() const noexcept { return swapchain_; }
    [[nodiscard]] const SwapchainHdrInfo& info() const noexcept { return info_; }
    [[nodiscard]] uint32_t imageCount() const noexcept { return static_cast<uint32_t>(images_.size()); }
    [[nodiscard]] VkImage image(uint32_t idx) const noexcept { return images_[idx]; }
    [[nodiscard]] VkImageView imageView(uint32_t idx) const noexcept { return image_views_[idx]; }

private:
    bool buildSwapchain(uint32_t width, uint32_t height, VkSwapchainKHR old_swapchain);

    const VulkanContext*     ctx_        = nullptr;
    HdrForceMode             force_mode_ = HdrForceMode::Auto;
    bool                     vsync_      = false;
    VkSwapchainKHR           swapchain_  = VK_NULL_HANDLE;
    SwapchainHdrInfo         info_{};
    std::vector<VkImage>     images_;
    std::vector<VkImageView> image_views_;
};

} // namespace relsim::core
