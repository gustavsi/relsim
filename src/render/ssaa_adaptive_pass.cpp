#include "render/ssaa_adaptive_pass.hpp"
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

SsaaAdaptivePass::~SsaaAdaptivePass() {
    shutdown();
}

bool SsaaAdaptivePass::init(const core::VulkanContext& ctx,
                            const std::string& classify_spv_path,
                            const std::string& resolve_spv_path,
                            uint32_t max_width,
                            uint32_t max_height) {
    ctx_ = &ctx;
    VkDevice dev = ctx.device();

    const uint32_t tiles_x = (max_width + 7u) / 8u;
    const uint32_t tiles_y = (max_height + 7u) / 8u;
    max_tiles_ = tiles_x * tiles_y;

    indirect_cmd_buf_ = core::createBuffer(
        ctx, sizeof(VkDispatchIndirectCommand),
        VK_BUFFER_USAGE_INDIRECT_BUFFER_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    tile_worklist_buf_ = core::createBuffer(
        ctx, static_cast<VkDeviceSize>(max_tiles_) * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    if (indirect_cmd_buf_.buffer == VK_NULL_HANDLE || tile_worklist_buf_.buffer == VK_NULL_HANDLE) {
        return false;
    }

    // --- 1. Classify Pipeline (Wave64) ---
    {
        std::vector<uint32_t> spv;
        if (!loadSpvFile(classify_spv_path, spv)) return false;

        const std::array<VkDescriptorSetLayoutBinding, 4> bindings = {{
            {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};

        VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                               VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                                               static_cast<uint32_t>(bindings.size()), bindings.data()};
        if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &classify_set_layout_) != VK_SUCCESS) return false;

        VkPushConstantRange pc_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(ClassifyPC)};
        VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                         1, &classify_set_layout_, 1, &pc_range};
        if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &classify_pipe_layout_) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                       spv.size() * sizeof(uint32_t), spv.data()};
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &sm_ci, nullptr, &mod) != VK_SUCCESS) return false;

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 64};
        VkPipelineShaderStageCreateInfo stage_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg_ci,
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
            VK_SHADER_STAGE_COMPUTE_BIT, mod, "ssaaClassifyMain", nullptr};
        VkComputePipelineCreateInfo pipe_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                            stage_ci, classify_pipe_layout_, VK_NULL_HANDLE, 0};
        const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipe_ci, nullptr, &classify_pipeline_);
        vkDestroyShaderModule(dev, mod, nullptr);
        if (res != VK_SUCCESS) return false;
    }

    // --- 2. Resolve Pipeline (Wave32 Indirect 4x4 SSAA) ---
    {
        std::vector<uint32_t> spv;
        if (!loadSpvFile(resolve_spv_path, spv)) return false;

        const std::array<VkDescriptorSetLayoutBinding, 9> bindings = {{
            {0, VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, BvhManager::kTotalTlasSlots, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {6, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 4, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {7, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {8, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};

        VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                               VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                                               static_cast<uint32_t>(bindings.size()), bindings.data()};
        if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &resolve_set_layout_) != VK_SUCCESS) return false;

        VkPushConstantRange pc_range{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(physics::CameraBoostPC)};
        VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                         1, &resolve_set_layout_, 1, &pc_range};
        if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &resolve_pipe_layout_) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                       spv.size() * sizeof(uint32_t), spv.data()};
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &sm_ci, nullptr, &mod) != VK_SUCCESS) return false;

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
        VkPipelineShaderStageCreateInfo stage_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg_ci,
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
            VK_SHADER_STAGE_COMPUTE_BIT, mod, "ssaaResolveMain", nullptr};
        VkComputePipelineCreateInfo pipe_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                            stage_ci, resolve_pipe_layout_, VK_NULL_HANDLE, 0};
        const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &pipe_ci, nullptr, &resolve_pipeline_);
        vkDestroyShaderModule(dev, mod, nullptr);
        if (res != VK_SUCCESS) return false;
    }

    return true;
}

void SsaaAdaptivePass::shutdown() {
    if (!ctx_) return;
    VkDevice dev = ctx_->device();

    if (resolve_pipeline_ != VK_NULL_HANDLE)     vkDestroyPipeline(dev, resolve_pipeline_, nullptr);
    if (resolve_pipe_layout_ != VK_NULL_HANDLE)  vkDestroyPipelineLayout(dev, resolve_pipe_layout_, nullptr);
    if (resolve_set_layout_ != VK_NULL_HANDLE)   vkDestroyDescriptorSetLayout(dev, resolve_set_layout_, nullptr);
    if (classify_pipeline_ != VK_NULL_HANDLE)    vkDestroyPipeline(dev, classify_pipeline_, nullptr);
    if (classify_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, classify_pipe_layout_, nullptr);
    if (classify_set_layout_ != VK_NULL_HANDLE)  vkDestroyDescriptorSetLayout(dev, classify_set_layout_, nullptr);

    resolve_pipeline_ = VK_NULL_HANDLE;
    resolve_pipe_layout_ = VK_NULL_HANDLE;
    resolve_set_layout_ = VK_NULL_HANDLE;
    classify_pipeline_ = VK_NULL_HANDLE;
    classify_pipe_layout_ = VK_NULL_HANDLE;
    classify_set_layout_ = VK_NULL_HANDLE;

    core::destroyBuffer(*ctx_, tile_worklist_buf_);
    core::destroyBuffer(*ctx_, indirect_cmd_buf_);
    ctx_ = nullptr;
}

void SsaaAdaptivePass::dispatch(VkCommandBuffer cmd,
                                const std::array<VkAccelerationStructureKHR, BvhManager::kTotalTlasSlots>& tlas_array,
                                VkImageView in_ssaa_aux_view,
                                VkImageView in_diag_view,
                                VkImageView io_linear_xyz_view,
                                const SpectralBindings& spec,
                                const physics::CameraBoostPC& pc,
                                float doppler_threshold) const {
    const VkDispatchIndirectCommand init_cmd{0u, 2u, 1u};
    vkCmdUpdateBuffer(cmd, indirect_cmd_buf_.buffer, 0, sizeof(init_cmd), &init_cmd);

    {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, classify_pipeline_);
    VkDescriptorImageInfo aux_info{VK_NULL_HANDLE, in_ssaa_aux_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo diag_info{VK_NULL_HANDLE, in_diag_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo ind_info{indirect_cmd_buf_.buffer, 0, sizeof(VkDispatchIndirectCommand)};
    VkDescriptorBufferInfo wl_info{tile_worklist_buf_.buffer, 0, tile_worklist_buf_.size};

    std::array<VkWriteDescriptorSet, 4> cwrites{};
    cwrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &aux_info, nullptr, nullptr};
    cwrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &diag_info, nullptr, nullptr};
    cwrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &ind_info, nullptr};
    cwrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &wl_info, nullptr};

    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, classify_pipe_layout_, 0,
                           static_cast<uint32_t>(cwrites.size()), cwrites.data());

    const ClassifyPC cpc{pc.width, pc.height, doppler_threshold, max_tiles_};
    vkCmdPushConstants(cmd, classify_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
    vkCmdDispatch(cmd, (pc.width + 7u) / 8u, (pc.height + 7u) / 8u, 1u);

    {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_DRAW_INDIRECT_BIT | VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_INDIRECT_COMMAND_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolve_pipeline_);

    VkWriteDescriptorSetAccelerationStructureKHR as_write{};
    as_write.sType                      = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET_ACCELERATION_STRUCTURE_KHR;
    as_write.accelerationStructureCount = static_cast<uint32_t>(tlas_array.size());
    as_write.pAccelerationStructures    = tlas_array.data();

    VkDescriptorImageInfo lin_info{VK_NULL_HANDLE, io_linear_xyz_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorImageInfo lut_info{spec.blackbody_sampler, spec.blackbody_lut_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo surf_info{spec.surface_sampler, spec.surface_tex_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo mat_info{VK_NULL_HANDLE, spec.materials_16_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    std::array<VkDescriptorImageInfo, 4> atmo_imgs{};
    for (size_t i = 0; i < 4; ++i) {
        atmo_imgs[i] = {spec.atmo_sampler, spec.atmo_lut_views[i], VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    }
    VkDescriptorImageInfo cmb_info{spec.sky_sampler, spec.cmb_oct_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo dust_info{spec.sky_sampler, spec.dust_oct_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};

    std::array<VkWriteDescriptorSet, 9> rwrites{};
    rwrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, &as_write, VK_NULL_HANDLE, 0, 0,
                  static_cast<uint32_t>(tlas_array.size()), VK_DESCRIPTOR_TYPE_ACCELERATION_STRUCTURE_KHR, nullptr, nullptr, nullptr};
    rwrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &lin_info, nullptr, nullptr};
    rwrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &wl_info, nullptr};
    rwrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lut_info, nullptr, nullptr};
    rwrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &surf_info, nullptr, nullptr};
    rwrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 5, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &mat_info, nullptr, nullptr};
    rwrites[6] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 6, 0, 4, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, atmo_imgs.data(), nullptr, nullptr};
    rwrites[7] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 7, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cmb_info, nullptr, nullptr};
    rwrites[8] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 8, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &dust_info, nullptr, nullptr};

    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, resolve_pipe_layout_, 0,
                           static_cast<uint32_t>(rwrites.size()), rwrites.data());
    vkCmdPushConstants(cmd, resolve_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatchIndirect(cmd, indirect_cmd_buf_.buffer, 0);
}

uint32_t SsaaAdaptivePass::readbackActiveTileCount() const {
    if (!ctx_ || indirect_cmd_buf_.buffer == VK_NULL_HANDLE) return 0;
    VkDispatchIndirectCommand cmd_out{};
    if (!core::readbackDeviceBuffer(*ctx_, indirect_cmd_buf_, &cmd_out, sizeof(cmd_out))) {
        return 0;
    }
    return cmd_out.x;
}

} // namespace relsim::render
