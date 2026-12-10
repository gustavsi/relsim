#define VMA_IMPLEMENTATION
#define VMA_STATIC_VULKAN_FUNCTIONS 0
#define VMA_DYNAMIC_VULKAN_FUNCTIONS 0

#include "core/vma_allocator.hpp"
#include "core/vk_context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>

namespace relsim::core {

AllocatedBuffer createBuffer(const VulkanContext& ctx,
                             VkDeviceSize size,
                             VkBufferUsageFlags usage,
                             VmaMemoryUsage mem_usage,
                             VmaAllocationCreateFlags alloc_flags,
                             bool query_bda) {
    AllocatedBuffer out{};
    out.size = size;

    if (query_bda) {
        usage |= VK_BUFFER_USAGE_SHADER_DEVICE_ADDRESS_BIT;
    }

    VkBufferCreateInfo buf_ci{};
    buf_ci.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
    buf_ci.size  = size;
    buf_ci.usage = usage;

    VmaAllocationCreateInfo alloc_ci{};
    alloc_ci.usage = mem_usage;
    alloc_ci.flags = alloc_flags;

    if (vmaCreateBuffer(ctx.allocator(), &buf_ci, &alloc_ci, &out.buffer, &out.allocation, &out.info) != VK_SUCCESS) {
        std::fprintf(stderr, "[vma] Failed to allocate buffer of %llu bytes\n",
                     static_cast<unsigned long long>(size));
        return {};
    }

    if (query_bda) {
        VkBufferDeviceAddressInfo bda_info{};
        bda_info.sType  = VK_STRUCTURE_TYPE_BUFFER_DEVICE_ADDRESS_INFO;
        bda_info.buffer = out.buffer;
        out.bda         = vkGetBufferDeviceAddress(ctx.device(), &bda_info);
    }
    return out;
}

void destroyBuffer(const VulkanContext& ctx, AllocatedBuffer& buf) {
    if (buf.buffer != VK_NULL_HANDLE) {
        vmaDestroyBuffer(ctx.allocator(), buf.buffer, buf.allocation);
        buf = {};
    }
}

bool uploadToDeviceBuffer(const VulkanContext& ctx,
                          const void* data,
                          VkDeviceSize size,
                          AllocatedBuffer& dst_buf) {
    auto staging = createBuffer(
        ctx, size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (staging.buffer == VK_NULL_HANDLE) {
        return false;
    }

    std::memcpy(staging.info.pMappedData, data, static_cast<size_t>(size));
    vmaFlushAllocation(ctx.allocator(), staging.allocation, 0, size);

    const bool ok = ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkBufferCopy copy{};
        copy.size = size;
        vkCmdCopyBuffer(cmd, staging.buffer, dst_buf.buffer, 1, &copy);

        VkMemoryBarrier2 barrier{};
        barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        barrier.srcStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
        barrier.srcAccessMask = VK_ACCESS_2_TRANSFER_WRITE_BIT;
        barrier.dstStageMask  = VK_PIPELINE_STAGE_2_ALL_COMMANDS_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_MEMORY_READ_BIT | VK_ACCESS_2_MEMORY_WRITE_BIT;

        VkDependencyInfo dep{};
        dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    });

    destroyBuffer(ctx, staging);
    return ok;
}

bool readbackDeviceBuffer(const VulkanContext& ctx,
                          const AllocatedBuffer& src_buf,
                          void* dst_host,
                          VkDeviceSize size) {
    auto staging = createBuffer(
        ctx, size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (staging.buffer == VK_NULL_HANDLE) {
        return false;
    }

    const bool ok = ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        VkMemoryBarrier2 pre{};
        pre.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        pre.srcStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        pre.srcAccessMask = VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT;
        pre.dstStageMask  = VK_PIPELINE_STAGE_2_COPY_BIT;
        pre.dstAccessMask = VK_ACCESS_2_TRANSFER_READ_BIT;

        VkDependencyInfo dep{};
        dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &pre;
        vkCmdPipelineBarrier2(cmd, &dep);

        VkBufferCopy copy{};
        copy.size = size;
        vkCmdCopyBuffer(cmd, src_buf.buffer, staging.buffer, 1, &copy);
    });

    if (ok) {
        vmaInvalidateAllocation(ctx.allocator(), staging.allocation, 0, size);
        std::memcpy(dst_host, staging.info.pMappedData, static_cast<size_t>(size));
    }

    destroyBuffer(ctx, staging);
    return ok;
}

AllocatedImage createImage2D(const VulkanContext& ctx,
                             uint32_t width,
                             uint32_t height,
                             VkFormat format,
                             VkImageUsageFlags usage,
                             uint32_t mip_levels) {
    AllocatedImage out{};
    out.format     = format;
    out.extent     = {width, height, 1};
    out.mip_levels = std::max(1u, mip_levels);

    VkImageCreateInfo img_ci{};
    img_ci.sType         = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
    img_ci.imageType     = VK_IMAGE_TYPE_2D;
    img_ci.format        = format;
    img_ci.extent        = out.extent;
    img_ci.mipLevels     = out.mip_levels;
    img_ci.arrayLayers   = 1;
    img_ci.samples       = VK_SAMPLE_COUNT_1_BIT;
    img_ci.tiling        = VK_IMAGE_TILING_OPTIMAL;
    img_ci.usage         = usage;
    img_ci.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

    VmaAllocationCreateInfo alloc_ci{};
    alloc_ci.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;

    if (vmaCreateImage(ctx.allocator(), &img_ci, &alloc_ci, &out.image, &out.allocation, nullptr) != VK_SUCCESS) {
        std::fprintf(stderr, "[vma] Failed to allocate %ux%u image\n", width, height);
        return {};
    }

    VkImageViewCreateInfo view_ci{};
    view_ci.sType                           = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
    view_ci.image                           = out.image;
    view_ci.viewType                        = VK_IMAGE_VIEW_TYPE_2D;
    view_ci.format                          = format;
    view_ci.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    view_ci.subresourceRange.baseMipLevel   = 0;
    view_ci.subresourceRange.levelCount     = out.mip_levels;
    view_ci.subresourceRange.baseArrayLayer = 0;
    view_ci.subresourceRange.layerCount     = 1;

    if (vkCreateImageView(ctx.device(), &view_ci, nullptr, &out.view) != VK_SUCCESS) {
        vmaDestroyImage(ctx.allocator(), out.image, out.allocation);
        return {};
    }
    return out;
}

void destroyImage(const VulkanContext& ctx, AllocatedImage& img) {
    if (img.view != VK_NULL_HANDLE) {
        vkDestroyImageView(ctx.device(), img.view, nullptr);
    }
    if (img.image != VK_NULL_HANDLE) {
        vmaDestroyImage(ctx.allocator(), img.image, img.allocation);
    }
    img = {};
}

void transitionImage(VkCommandBuffer cmd,
                     VkImage image,
                     VkImageLayout old_layout,
                     VkImageLayout new_layout,
                     VkPipelineStageFlags2 src_stage,
                     VkAccessFlags2 src_access,
                     VkPipelineStageFlags2 dst_stage,
                     VkAccessFlags2 dst_access,
                     uint32_t mip_levels) {
    VkImageMemoryBarrier2 barrier{};
    barrier.sType                           = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER_2;
    barrier.srcStageMask                    = src_stage;
    barrier.srcAccessMask                   = src_access;
    barrier.dstStageMask                    = dst_stage;
    barrier.dstAccessMask                   = dst_access;
    barrier.oldLayout                       = old_layout;
    barrier.newLayout                       = new_layout;
    barrier.srcQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    barrier.dstQueueFamilyIndex             = VK_QUEUE_FAMILY_IGNORED;
    barrier.image                           = image;
    barrier.subresourceRange.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
    barrier.subresourceRange.baseMipLevel   = 0;
    barrier.subresourceRange.levelCount     = mip_levels;
    barrier.subresourceRange.baseArrayLayer = 0;
    barrier.subresourceRange.layerCount     = 1;

    VkDependencyInfo dep{};
    dep.sType                   = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
    dep.imageMemoryBarrierCount = 1;
    dep.pImageMemoryBarriers    = &barrier;
    vkCmdPipelineBarrier2(cmd, &dep);
}

bool uploadImage2D(const VulkanContext& ctx,
                   const void* data,
                   VkDeviceSize byte_size,
                   AllocatedImage& dst_img) {
    auto staging = createBuffer(
        ctx, byte_size,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (staging.buffer == VK_NULL_HANDLE) {
        return false;
    }

    std::memcpy(staging.info.pMappedData, data, static_cast<size_t>(byte_size));
    vmaFlushAllocation(ctx.allocator(), staging.allocation, 0, byte_size);

    const bool ok = ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        transitionImage(cmd, dst_img.image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        dst_img.mip_levels);

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent                 = dst_img.extent;
        vkCmdCopyBufferToImage(cmd, staging.buffer, dst_img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);

        transitionImage(cmd, dst_img.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        dst_img.mip_levels);
    });

    destroyBuffer(ctx, staging);
    return ok;
}

bool uploadMipmappedImage2D(const VulkanContext& ctx,
                            const std::vector<std::vector<uint8_t>>& mips,
                            AllocatedImage& dst_img) {
    if (mips.size() != dst_img.mip_levels) {
        return false;
    }
    VkDeviceSize total_bytes = 0;
    for (const auto& m : mips) {
        total_bytes += m.size();
    }

    auto staging = createBuffer(
        ctx, total_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (staging.buffer == VK_NULL_HANDLE) {
        return false;
    }

    auto* mapped = static_cast<uint8_t*>(staging.info.pMappedData);
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(mips.size());

    VkDeviceSize offset = 0;
    uint32_t mw = dst_img.extent.width;
    uint32_t mh = dst_img.extent.height;
    for (uint32_t level = 0; level < dst_img.mip_levels; ++level) {
        std::memcpy(mapped + offset, mips[level].data(), mips[level].size());
        VkBufferImageCopy r{};
        r.bufferOffset                    = offset;
        r.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        r.imageSubresource.mipLevel       = level;
        r.imageSubresource.layerCount     = 1;
        r.imageExtent                     = {mw, mh, 1};
        regions.push_back(r);

        offset += mips[level].size();
        mw = std::max(1u, mw >> 1u);
        mh = std::max(1u, mh >> 1u);
    }
    vmaFlushAllocation(ctx.allocator(), staging.allocation, 0, total_bytes);

    const bool ok = ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        transitionImage(cmd, dst_img.image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        dst_img.mip_levels);

        vkCmdCopyBufferToImage(cmd, staging.buffer, dst_img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(regions.size()), regions.data());

        transitionImage(cmd, dst_img.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        dst_img.mip_levels);
    });

    destroyBuffer(ctx, staging);
    return ok;
}

bool readbackImage2D(const VulkanContext& ctx,
                     const AllocatedImage& src_img,
                     VkImageLayout current_layout,
                     void* dst_host,
                     VkDeviceSize byte_size) {
    auto staging = createBuffer(
        ctx, byte_size,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_RANDOM_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (staging.buffer == VK_NULL_HANDLE) {
        return false;
    }

    const bool ok = ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        transitionImage(cmd, src_img.image,
                        current_layout, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT);

        VkBufferImageCopy region{};
        region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
        region.imageSubresource.layerCount = 1;
        region.imageExtent                 = src_img.extent;
        vkCmdCopyImageToBuffer(cmd, src_img.image, VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL,
                               staging.buffer, 1, &region);

        transitionImage(cmd, src_img.image,
                        VK_IMAGE_LAYOUT_TRANSFER_SRC_OPTIMAL, current_layout,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_READ_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                        VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    });

    if (ok) {
        vmaInvalidateAllocation(ctx.allocator(), staging.allocation, 0, byte_size);
        std::memcpy(dst_host, staging.info.pMappedData, static_cast<size_t>(byte_size));
    }

    destroyBuffer(ctx, staging);
    return ok;
}

} // namespace relsim::core
