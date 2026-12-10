#pragma once

#include <string>

#include "core/vma_allocator.hpp"

namespace relsim::core {

class VulkanContext;

// Load an uncompressed KTX2 v2.0 2D texture (with full mip chain) directly into VRAM
AllocatedImage loadKtx2Image2D(const VulkanContext& ctx, const std::string& path);

} // namespace relsim::core
