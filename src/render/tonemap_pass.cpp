#include "render/tonemap_pass.hpp"
#include "core/vk_context.hpp"

#include <array>
#include <cstdio>
#include <fstream>
#include <vector>

namespace relsim::render {

namespace {

bool loadSpvFile(const std::string& path, std::vector<uint32_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "[shader] Cannot open SPIR-V file: %s\n", path.c_str());
        return false;
    }
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) {
        return false;
    }
    out.resize(static_cast<size_t>(sz) / 4);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good();
}

} // namespace

TonemapPass::~TonemapPass() {
    shutdown();
}

bool TonemapPass::init(const core::VulkanContext& ctx, const std::string& spv_path) {
    device_ = ctx.device();

    std::vector<uint32_t> spv;
    if (!loadSpvFile(spv_path, spv)) {
        return false;
    }

    const std::array<VkDescriptorSetLayoutBinding, 2> bindings = {{
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
    dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl_ci.pBindings    = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dsl_ci, nullptr, &set_layout_) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pc_range{};
    pc_range.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
    pc_range.offset     = 0;
    pc_range.size       = sizeof(TonemapPC);

    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount         = 1;
    pl_ci.pSetLayouts            = &set_layout_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges    = &pc_range;
    if (vkCreatePipelineLayout(device_, &pl_ci, nullptr, &pipe_layout_) != VK_SUCCESS) {
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{};
    sm_ci.sType    = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
    sm_ci.codeSize = spv.size() * sizeof(uint32_t);
    sm_ci.pCode    = spv.data();
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
        return false;
    }

    // Explicitly pin Wave64 + full subgroups for bandwidth-bound full-screen post-processing
    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{};
    sg_ci.sType                = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO;
    sg_ci.requiredSubgroupSize = 64;

    VkPipelineShaderStageCreateInfo stage_ci{};
    stage_ci.sType  = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
    stage_ci.pNext  = &sg_ci;
    stage_ci.flags  = VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT;
    stage_ci.stage  = VK_SHADER_STAGE_COMPUTE_BIT;
    stage_ci.module = mod;
    stage_ci.pName  = "tonemapSrgbMain";

    VkComputePipelineCreateInfo pipe_ci{};
    pipe_ci.sType  = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO;
    pipe_ci.stage  = stage_ci;
    pipe_ci.layout = pipe_layout_;

    const VkResult res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe_ci, nullptr, &pipeline_);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        std::fprintf(stderr, "[tonemap_pass] Failed to create Wave64 compute pipeline\n");
        return false;
    }
    return true;
}

void TonemapPass::shutdown() {
    if (device_ == VK_NULL_HANDLE) {
        return;
    }
    if (pipeline_ != VK_NULL_HANDLE) {
        vkDestroyPipeline(device_, pipeline_, nullptr);
        pipeline_ = VK_NULL_HANDLE;
    }
    if (pipe_layout_ != VK_NULL_HANDLE) {
        vkDestroyPipelineLayout(device_, pipe_layout_, nullptr);
        pipe_layout_ = VK_NULL_HANDLE;
    }
    if (set_layout_ != VK_NULL_HANDLE) {
        vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
        set_layout_ = VK_NULL_HANDLE;
    }
    device_ = VK_NULL_HANDLE;
}

void TonemapPass::dispatch(VkCommandBuffer cmd,
                           VkImageView in_linear_xyz_view,
                           VkImageView out_srgb_view,
                           const TonemapPC& pc) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);

    VkDescriptorImageInfo in_img{};
    in_img.imageView   = in_linear_xyz_view;
    in_img.imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

    VkDescriptorImageInfo out_img{};
    out_img.imageView   = out_srgb_view;
    out_img.imageLayout = VK_IMAGE_LAYOUT_GENERAL;

    std::array<VkWriteDescriptorSet, 2> writes{};
    writes[0].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[0].dstBinding      = 0;
    writes[0].descriptorCount = 1;
    writes[0].descriptorType  = VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE;
    writes[0].pImageInfo      = &in_img;

    writes[1].sType           = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
    writes[1].dstBinding      = 1;
    writes[1].descriptorCount = 1;
    writes[1].descriptorType  = VK_DESCRIPTOR_TYPE_STORAGE_IMAGE;
    writes[1].pImageInfo      = &out_img;

    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0,
                           static_cast<uint32_t>(writes.size()), writes.data());

    vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    // Workgroup is [numthreads(8, 8, 1)] = 64 threads (1 Wave64)
    const uint32_t gx = (pc.width + 7u) / 8u;
    const uint32_t gy = (pc.height + 7u) / 8u;
    vkCmdDispatch(cmd, gx, gy, 1);
}

} // namespace relsim::render
