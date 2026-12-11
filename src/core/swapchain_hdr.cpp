#include "core/swapchain_hdr.hpp"
#include "core/vk_context.hpp"

#include <algorithm>
#include <cstdio>

namespace relsim::core {

SwapchainHdr::~SwapchainHdr() {
    shutdown();
}

bool SwapchainHdr::init(const VulkanContext& ctx,
                        uint32_t width,
                        uint32_t height,
                        HdrForceMode force_mode,
                        bool vsync) {
    ctx_        = &ctx;
    force_mode_ = force_mode;
    vsync_      = vsync;
    return buildSwapchain(width, height, VK_NULL_HANDLE);
}

bool SwapchainHdr::recreate(uint32_t width, uint32_t height) {
    if (!ctx_ || width == 0 || height == 0) return false;
    vkDeviceWaitIdle(ctx_->device());
    VkSwapchainKHR old_sc = swapchain_;
    for (VkImageView v : image_views_) {
        vkDestroyImageView(ctx_->device(), v, nullptr);
    }
    image_views_.clear();
    images_.clear();
    swapchain_ = VK_NULL_HANDLE;

    const bool ok = buildSwapchain(width, height, old_sc);
    if (old_sc != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(ctx_->device(), old_sc, nullptr);
    }
    return ok;
}

void SwapchainHdr::shutdown() {
    if (!ctx_) return;
    VkDevice dev = ctx_->device();
    for (VkImageView v : image_views_) {
        vkDestroyImageView(dev, v, nullptr);
    }
    image_views_.clear();
    images_.clear();
    if (swapchain_ != VK_NULL_HANDLE) {
        vkDestroySwapchainKHR(dev, swapchain_, nullptr);
        swapchain_ = VK_NULL_HANDLE;
    }
    ctx_ = nullptr;
}

bool SwapchainHdr::buildSwapchain(uint32_t width, uint32_t height, VkSwapchainKHR old_swapchain) {
    VkPhysicalDevice phys = ctx_->physicalDevice();
    VkDevice         dev  = ctx_->device();
    VkSurfaceKHR     surf = ctx_->surface();

    VkSurfaceCapabilitiesKHR caps{};
    if (vkGetPhysicalDeviceSurfaceCapabilitiesKHR(phys, surf, &caps) != VK_SUCCESS) {
        return false;
    }

    uint32_t fmt_count = 0;
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surf, &fmt_count, nullptr);
    if (fmt_count == 0) return false;
    std::vector<VkSurfaceFormatKHR> formats(fmt_count);
    vkGetPhysicalDeviceSurfaceFormatsKHR(phys, surf, &fmt_count, formats.data());

    auto findFormat = [&](VkFormat fmt, VkColorSpaceKHR cs, VkSurfaceFormatKHR& out) -> bool {
        for (const auto& f : formats) {
            if (f.format == fmt && f.colorSpace == cs) {
                out = f;
                return true;
            }
        }
        return false;
    };

    // Strict 3-tier Wayland wp-color-management-v1 HDR hierarchy:
    //  1. HDR10 ST2084 PQ (A2B10G10R10_UNORM + BT2020 PQ)
    //  2. Extended Linear HDR (R16G16B16A16_SFLOAT + EXTENDED_SRGB_LINEAR)
    //  3. SDR fallback (B8G8R8A8_UNORM / R8G8B8A8_UNORM + SRGB_NONLINEAR)
    VkSurfaceFormatKHR chosen = formats[0];
    bool matched = false;

    const bool try_pq    = (force_mode_ == HdrForceMode::Auto || force_mode_ == HdrForceMode::Pq);
    const bool try_scrgb = (force_mode_ == HdrForceMode::Auto || force_mode_ == HdrForceMode::ScRgb);

    if (try_pq && findFormat(VK_FORMAT_A2B10G10R10_UNORM_PACK32, VK_COLOR_SPACE_HDR10_ST2084_EXT, chosen)) {
        info_.output_encoding = render::OutputEncoding::Hdr10PQ_Rec2020;
        info_.peak_nits       = 1000.0f;
        info_.mode_label      = "Wayland HDR10 PQ (A2B10G10R10 BT.2020)";
        matched = true;
    } else if (try_scrgb && findFormat(VK_FORMAT_R16G16B16A16_SFLOAT, VK_COLOR_SPACE_EXTENDED_SRGB_LINEAR_EXT, chosen)) {
        info_.output_encoding = render::OutputEncoding::ExtendedLinear;
        info_.peak_nits       = 1000.0f;
        info_.mode_label      = "Wayland Extended Linear HDR (RGBA16F scRGB)";
        matched = true;
    }

    if (!matched) {
        if (!findFormat(VK_FORMAT_B8G8R8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, chosen) &&
            !findFormat(VK_FORMAT_R8G8B8A8_UNORM, VK_COLOR_SPACE_SRGB_NONLINEAR_KHR, chosen)) {
            chosen = formats[0];
        }
        info_.output_encoding = render::OutputEncoding::Srgb;
        info_.peak_nits       = 100.0f;
        info_.mode_label      = "SDR Fallback (UNORM sRGB OETF)";
    }

    // Select present mode: prefer MAILBOX for tear-free high-refresh (144 Hz), fallback FIFO
    uint32_t pm_count = 0;
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surf, &pm_count, nullptr);
    std::vector<VkPresentModeKHR> pmodes(pm_count);
    vkGetPhysicalDeviceSurfacePresentModesKHR(phys, surf, &pm_count, pmodes.data());

    VkPresentModeKHR chosen_pm = VK_PRESENT_MODE_FIFO_KHR;
    if (!vsync_) {
        for (auto pm : pmodes) {
            if (pm == VK_PRESENT_MODE_MAILBOX_KHR) {
                chosen_pm = pm;
                break;
            }
        }
        if (chosen_pm == VK_PRESENT_MODE_FIFO_KHR) {
            for (auto pm : pmodes) {
                if (pm == VK_PRESENT_MODE_IMMEDIATE_KHR) {
                    chosen_pm = pm;
                    break;
                }
            }
        }
    }

    VkExtent2D extent{};
    if (caps.currentExtent.width != UINT32_MAX) {
        extent = caps.currentExtent;
    } else {
        extent.width  = std::clamp(width, caps.minImageExtent.width, caps.maxImageExtent.width);
        extent.height = std::clamp(height, caps.minImageExtent.height, caps.maxImageExtent.height);
    }

    uint32_t img_count = std::max(3u, caps.minImageCount);
    if (caps.maxImageCount > 0 && img_count > caps.maxImageCount) {
        img_count = caps.maxImageCount;
    }

    VkImageUsageFlags usage = VK_IMAGE_USAGE_COLOR_ATTACHMENT_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT;
    if (caps.supportedUsageFlags & VK_IMAGE_USAGE_STORAGE_BIT) {
        usage |= VK_IMAGE_USAGE_STORAGE_BIT;
    }

    VkSwapchainCreateInfoKHR sc_ci{};
    sc_ci.sType            = VK_STRUCTURE_TYPE_SWAPCHAIN_CREATE_INFO_KHR;
    sc_ci.surface          = surf;
    sc_ci.minImageCount    = img_count;
    sc_ci.imageFormat      = chosen.format;
    sc_ci.imageColorSpace  = chosen.colorSpace;
    sc_ci.imageExtent      = extent;
    sc_ci.imageArrayLayers = 1;
    sc_ci.imageUsage       = usage;
    sc_ci.imageSharingMode = VK_SHARING_MODE_EXCLUSIVE;
    sc_ci.preTransform     = caps.currentTransform;
    sc_ci.compositeAlpha   = VK_COMPOSITE_ALPHA_OPAQUE_BIT_KHR;
    sc_ci.presentMode      = chosen_pm;
    sc_ci.clipped          = VK_TRUE;
    sc_ci.oldSwapchain     = old_swapchain;

    if (vkCreateSwapchainKHR(dev, &sc_ci, nullptr, &swapchain_) != VK_SUCCESS) {
        std::fprintf(stderr, "[swapchain_hdr] Failed to create Vulkan swapchain\n");
        return false;
    }

    info_.format            = chosen.format;
    info_.color_space       = chosen.colorSpace;
    info_.present_mode      = chosen_pm;
    info_.extent            = extent;
    info_.hdr_metadata_sent = false;

    // Send static HDR10 BT.2020 mastering display metadata when presenting in HDR10 PQ
    if (info_.output_encoding == render::OutputEncoding::Hdr10PQ_Rec2020 &&
        ctx_->limits().hdr_metadata_supported &&
        vkSetHdrMetadataEXT != nullptr) {
        VkHdrMetadataEXT meta{};
        meta.sType                     = VK_STRUCTURE_TYPE_HDR_METADATA_EXT;
        meta.displayPrimaryRed         = {0.708f, 0.292f};
        meta.displayPrimaryGreen       = {0.170f, 0.797f};
        meta.displayPrimaryBlue        = {0.131f, 0.046f};
        meta.whitePoint                = {0.3127f, 0.3290f};
        meta.maxLuminance              = info_.peak_nits;
        meta.minLuminance              = 0.001f;
        meta.maxContentLightLevel      = info_.peak_nits;
        meta.maxFrameAverageLightLevel = 400.0f;
        vkSetHdrMetadataEXT(dev, 1, &swapchain_, &meta);
        info_.hdr_metadata_sent = true;
    }

    uint32_t actual_count = 0;
    vkGetSwapchainImagesKHR(dev, swapchain_, &actual_count, nullptr);
    images_.resize(actual_count);
    vkGetSwapchainImagesKHR(dev, swapchain_, &actual_count, images_.data());

    image_views_.resize(actual_count);
    for (uint32_t i = 0; i < actual_count; ++i) {
        VkImageViewCreateInfo iv_ci{};
        iv_ci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
        iv_ci.image                           = images_[i];
        iv_ci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
        iv_ci.format                          = chosen.format;
        iv_ci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        iv_ci.subresourceRange.levelCount     = 1;
        iv_ci.subresourceRange.layerCount     = 1;
        if (vkCreateImageView(dev, &iv_ci, nullptr, &image_views_[i]) != VK_SUCCESS) {
            return false;
        }
    }

    std::fprintf(stdout, "[swapchain_hdr] %ux%u | %s | Images=%u | Present=%s | HDRMeta=%s\n",
                 extent.width, extent.height, info_.mode_label.c_str(), actual_count,
                 chosen_pm == VK_PRESENT_MODE_FIFO_KHR ? "FIFO" : chosen_pm == VK_PRESENT_MODE_MAILBOX_KHR ? "MAILBOX" : "IMMEDIATE",
                 info_.hdr_metadata_sent ? "SENT" : "N/A");
    return true;
}

VkResult SwapchainHdr::acquireNextImage(VkSemaphore image_available_sem, uint32_t& out_index) const {
    return vkAcquireNextImageKHR(ctx_->device(), swapchain_, UINT64_MAX,
                                 image_available_sem, VK_NULL_HANDLE, &out_index);
}

VkResult SwapchainHdr::present(VkSemaphore render_finished_sem, uint32_t image_index) const {
    VkPresentInfoKHR pi{};
    pi.sType              = VK_STRUCTURE_TYPE_PRESENT_INFO_KHR;
    pi.waitSemaphoreCount = 1;
    pi.pWaitSemaphores    = &render_finished_sem;
    pi.swapchainCount     = 1;
    pi.pSwapchains        = &swapchain_;
    pi.pImageIndices      = &image_index;
    return vkQueuePresentKHR(ctx_->presentQueue(), &pi);
}

} // namespace relsim::core
