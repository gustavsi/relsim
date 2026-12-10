#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <volk.h>
#include <vk_mem_alloc.h>

namespace relsim::core {

class VulkanContext;

struct AllocatedBuffer {
    VkBuffer          buffer     = VK_NULL_HANDLE;
    VmaAllocation     allocation = VK_NULL_HANDLE;
    VmaAllocationInfo info{};
    VkDeviceSize      size       = 0;
    VkDeviceAddress   bda        = 0;
};

struct AllocatedImage {
    VkImage       image      = VK_NULL_HANDLE;
    VkImageView   view       = VK_NULL_HANDLE;
    VmaAllocation allocation = VK_NULL_HANDLE;
    VkFormat      format     = VK_FORMAT_UNDEFINED;
    VkExtent3D    extent{0, 0, 0};
    uint32_t      mip_levels = 1;
};

// Buffer helpers
AllocatedBuffer createBuffer(const VulkanContext& ctx,
                             VkDeviceSize size,
                             VkBufferUsageFlags usage,
                             VmaMemoryUsage mem_usage,
                             VmaAllocationCreateFlags alloc_flags = 0,
                             bool query_bda = false);

void destroyBuffer(const VulkanContext& ctx, AllocatedBuffer& buf);

bool uploadToDeviceBuffer(const VulkanContext& ctx,
                          const void* data,
                          VkDeviceSize size,
                          AllocatedBuffer& dst_buf);

bool readbackDeviceBuffer(const VulkanContext& ctx,
                          const AllocatedBuffer& src_buf,
                          void* dst_host,
                          VkDeviceSize size);

// 2D image helpers
AllocatedImage createImage2D(const VulkanContext& ctx,
                             uint32_t width,
                             uint32_t height,
                             VkFormat format,
                             VkImageUsageFlags usage,
                             uint32_t mip_levels = 1);

void destroyImage(const VulkanContext& ctx, AllocatedImage& img);

bool uploadImage2D(const VulkanContext& ctx,
                   const void* data,
                   VkDeviceSize byte_size,
                   AllocatedImage& dst_img);

// Upload a full RGBA8 mip chain (mip 0..mip_levels-1) and transition to SHADER_READ_ONLY_OPTIMAL
bool uploadMipmappedImage2D(const VulkanContext& ctx,
                            const std::vector<std::vector<uint8_t>>& mips,
                            AllocatedImage& dst_img);

bool readbackImage2D(const VulkanContext& ctx,
                     const AllocatedImage& src_img,
                     VkImageLayout current_layout,
                     void* dst_host,
                     VkDeviceSize byte_size);

void transitionImage(VkCommandBuffer cmd,
                     VkImage image,
                     VkImageLayout old_layout,
                     VkImageLayout new_layout,
                     VkPipelineStageFlags2 src_stage,
                     VkAccessFlags2 src_access,
                     VkPipelineStageFlags2 dst_stage,
                     VkAccessFlags2 dst_access,
                     uint32_t mip_levels = 1);

} // namespace relsim::core
