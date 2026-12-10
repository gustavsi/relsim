#include "core/ktx2_loader.hpp"
#include "core/vk_context.hpp"

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <vector>

namespace relsim::core {

namespace {

struct Ktx2Header {
    uint8_t  identifier[12];
    uint32_t vkFormat;
    uint32_t typeSize;
    uint32_t pixelWidth;
    uint32_t pixelHeight;
    uint32_t pixelDepth;
    uint32_t layerCount;
    uint32_t faceCount;
    uint32_t levelCount;
    uint32_t supercompressionScheme;
    uint32_t dfdByteOffset;
    uint32_t dfdByteLength;
    uint32_t kvdByteOffset;
    uint32_t kvdByteLength;
    uint64_t sgdByteOffset;
    uint64_t sgdByteLength;
};
static_assert(sizeof(Ktx2Header) == 80);

struct Ktx2LevelIndex {
    uint64_t byteOffset;
    uint64_t byteLength;
    uint64_t uncompressedByteLength;
};
static_assert(sizeof(Ktx2LevelIndex) == 24);

} // namespace

AllocatedImage loadKtx2Image2D(const VulkanContext& ctx, const std::string& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "[ktx2] Cannot open %s\n", path.c_str());
        return {};
    }
    const auto file_size = static_cast<size_t>(f.tellg());
    if (file_size < sizeof(Ktx2Header)) {
        return {};
    }
    f.seekg(0, std::ios::beg);

    Ktx2Header hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    static constexpr uint8_t kMagic[12] = {0xAB, 'K', 'T', 'X', ' ', '2', '0', 0xBB, '\r', '\n', 0x1A, '\n'};
    if (std::memcmp(hdr.identifier, kMagic, 12) != 0) {
        std::fprintf(stderr, "[ktx2] Invalid magic in %s\n", path.c_str());
        return {};
    }
    if (hdr.supercompressionScheme != 0) {
        std::fprintf(stderr, "[ktx2] Unsupported supercompression scheme %u in %s\n",
                     hdr.supercompressionScheme, path.c_str());
        return {};
    }

    const uint32_t levels = std::max(1u, hdr.levelCount);
    std::vector<Ktx2LevelIndex> index(levels);
    f.read(reinterpret_cast<char*>(index.data()), static_cast<std::streamsize>(levels * sizeof(Ktx2LevelIndex)));

    VkDeviceSize total_bytes = 0;
    for (const auto& lv : index) {
        total_bytes += lv.byteLength;
    }

    auto img = createImage2D(
        ctx, hdr.pixelWidth, hdr.pixelHeight,
        static_cast<VkFormat>(hdr.vkFormat),
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        levels);
    if (img.image == VK_NULL_HANDLE) {
        return {};
    }

    auto staging = createBuffer(
        ctx, total_bytes,
        VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_HOST,
        VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT | VMA_ALLOCATION_CREATE_MAPPED_BIT);
    if (staging.buffer == VK_NULL_HANDLE) {
        destroyImage(ctx, img);
        return {};
    }

    auto* mapped = static_cast<uint8_t*>(staging.info.pMappedData);
    std::vector<VkBufferImageCopy> regions;
    regions.reserve(levels);

    VkDeviceSize dst_off = 0;
    uint32_t mw = hdr.pixelWidth;
    uint32_t mh = hdr.pixelHeight;
    for (uint32_t lv = 0; lv < levels; ++lv) {
        f.seekg(static_cast<std::streamoff>(index[lv].byteOffset), std::ios::beg);
        f.read(reinterpret_cast<char*>(mapped + dst_off), static_cast<std::streamsize>(index[lv].byteLength));

        VkBufferImageCopy r{};
        r.bufferOffset                    = dst_off;
        r.imageSubresource.aspectMask     = VK_IMAGE_ASPECT_COLOR_BIT;
        r.imageSubresource.mipLevel       = lv;
        r.imageSubresource.layerCount     = 1;
        r.imageExtent                     = {mw, mh, 1};
        regions.push_back(r);

        dst_off += index[lv].byteLength;
        mw = std::max(1u, mw >> 1u);
        mh = std::max(1u, mh >> 1u);
    }
    vmaFlushAllocation(ctx.allocator(), staging.allocation, 0, total_bytes);

    const bool ok = ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        transitionImage(cmd, img.image,
                        VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                        VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        levels);

        vkCmdCopyBufferToImage(cmd, staging.buffer, img.image,
                               VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL,
                               static_cast<uint32_t>(regions.size()), regions.data());

        transitionImage(cmd, img.image,
                        VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                        VK_PIPELINE_STAGE_2_COPY_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                        VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                        levels);
    });

    destroyBuffer(ctx, staging);
    if (!ok) {
        destroyImage(ctx, img);
        return {};
    }
    return img;
}

} // namespace relsim::core
