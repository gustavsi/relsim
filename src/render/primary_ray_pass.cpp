#include "render/primary_ray_pass.hpp"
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
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz) / 4);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good();
}

} // namespace

PrimaryRayPass::~PrimaryRayPass() {
    shutdown();
}

bool PrimaryRayPass::init(const core::VulkanContext& ctx, const std::string& spv_path) {
    device_ = ctx.device();

    std::vector<uint32_t> spv;
    if (!loadSpvFile(spv_path, spv)) return false;

    const std::array<VkDescriptorSetLayoutBinding, 10> bindings = {{
        {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, BvhManager::kTotalTlasSlots, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {5, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {6, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {9, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};

    VkDescriptorSetLayoutCreateInfo dsl_ci{};
    dsl_ci.sType        = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    dsl_ci.flags        = VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT;
    dsl_ci.bindingCount = static_cast<uint32_t>(bindings.size());
    dsl_ci.pBindings    = bindings.data();
    if (vkCreateDescriptorSetLayout(device_, &dsl_ci, nullptr, &set_layout_) != VK_SUCCESS) return false;

    VkPushConstantRange pc_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(physics::CameraBoostPC)};
    VkPipelineLayoutCreateInfo pl_ci{};
    pl_ci.sType                  = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
    pl_ci.setLayoutCount         = 1;
    pl_ci.pSetLayouts            = &set_layout_;
    pl_ci.pushConstantRangeCount = 1;
    pl_ci.pPushConstantRanges    = &pc_range;
    if (vkCreatePipelineLayout(device_, &pl_ci, nullptr, &pipe_layout_) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                   spv.size() * sizeof(uint32_t), spv.data()};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(device_, &sm_ci, nullptr, &mod) != VK_SUCCESS) return false;

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
    VkPipelineShaderStageCreateInfo stage_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg_ci,
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
        VK_SHADER_STAGE_COMPUTE_BIT, mod, "primaryRayMain", nullptr};
    VkComputePipelineCreateInfo pipe_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                        stage_ci, pipe_layout_, VK_NULL_HANDLE, 0};

    const VkResult res = vkCreateComputePipelines(device_, VK_NULL_HANDLE, 1, &pipe_ci, nullptr, &pipeline_);
    vkDestroyShaderModule(device_, mod, nullptr);
    if (res != VK_SUCCESS) {
        std::fprintf(stderr, "[primary_ray_pass] Failed to create Wave32 compute pipeline\n");
        return false;
    }
    return true;
}

void PrimaryRayPass::shutdown() {
    if (device_ == VK_NULL_HANDLE) return;
    if (pipeline_ != VK_NULL_HANDLE)    vkDestroyPipeline(device_, pipeline_, nullptr);
    if (pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(device_, pipe_layout_, nullptr);
    if (set_layout_ != VK_NULL_HANDLE)  vkDestroyDescriptorSetLayout(device_, set_layout_, nullptr);
    pipeline_ = VK_NULL_HANDLE;
    pipe_layout_ = VK_NULL_HANDLE;
    set_layout_ = VK_NULL_HANDLE;
    device_ = VK_NULL_HANDLE;
}

void PrimaryRayPass::dispatch(VkCommandBuffer cmd,
                              const std::array<VkAccelerationStructureKHR, BvhManager::kTotalTlasSlots>& tlas_array,
                              VkImageView out_linear_xyz_view,
                              VkImageView out_diag_view,
                              VkImageView out_ssaa_aux_view,
                              const SpectralBindings& spec,
                              const physics::CameraBoostPC& pc) const {
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);

    VkWriteDescriptorSetAccelerationStructureKHR as_write{};
    as_write.sType                      = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_write.accelerationStructureCount = static_cast<uint32_t>(tlas_array.size());
    as_write.pAccelerationStructures    = tlas_array.data();

    VkDescriptorImageInfo linear_img{VK_NULL_HANDLE, out_linear_xyz_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo diag_img{VK_NULL_HANDLE, out_diag_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo lut_img{spec.blackbody_sampler, spec.blackbody_lut_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo surf_img{spec.surface_sampler, spec.surface_tex_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo aux_img{VK_NULL_HANDLE, out_ssaa_aux_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo mat_img{VK_NULL_HANDLE, spec.materials_16_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    std::array<VkDescriptorImageInfo, 4> atmo_imgs{};
    for (size_t i = 0; i < 4; ++i) {
        atmo_imgs[i] = {spec.atmo_sampler, spec.atmo_lut_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    VkDescriptorImageInfo cmb_img{spec.sky_sampler, spec.cmb_oct_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo dust_img{spec.sky_sampler, spec.dust_oct_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    std::array<VkWriteDescriptorSet, 10> writes{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as_write, VK_NULL_HANDLE, 0, 0,
                 static_cast<uint32_t>(tlas_array.size()), VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &linear_img, nullptr, nullptr};
    writes[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &diag_img, nullptr, nullptr};
    writes[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lut_img, nullptr, nullptr};
    writes[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &surf_img, nullptr, nullptr};
    writes[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &aux_img, nullptr, nullptr};
    writes[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 6, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &mat_img, nullptr, nullptr};
    writes[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 7, 0, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, atmo_imgs.data(), nullptr, nullptr};
    writes[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cmb_img, nullptr, nullptr};
    writes[9] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 9, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dust_img, nullptr, nullptr};

    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0,
                           static_cast<uint32_t>(writes.size()), writes.data());
    vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    vkCmdDispatch(cmd, (pc.width + 7u) / 8u, (pc.height + 3u) / 4u, 1u);
}

} // namespace relsim::render
