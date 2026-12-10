#include "render/cockpit_pass.hpp"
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
        std::fprintf(stderr, "[cockpit_pass] Cannot open SPIR-V: %s\n", path.c_str());
        return false;
    }
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz) / 4);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good();
}

// Exact layout match with shaders/passes/cockpit_3d.slang CockpitPC (128 B <= 256 B)
struct CockpitPC {
    float    head_fwd[3];
    uint32_t width;
    float    head_right[3];
    uint32_t height;
    float    head_up[3];
    float    tan_half_fov_x;
    float    head_eye_pos[3];
    float    tan_half_fov_y;
    float    vel_in_ship[3];
    float    beta;
    float    gamma;
    float    throttle_rt;
    float    brake_lt;
    float    time_s;
    float    ship_roll;
    float    ship_pitch;
    float    rcs_yaw;
    uint32_t flags;
    float    reentry_heat;
    float    laser_fire;
    float    scan_wave;
    float    fuel_scoop;
};
static_assert(sizeof(CockpitPC) == 128);
static_assert(sizeof(CockpitPC) <= 256);

} // namespace

CockpitPass::~CockpitPass() {
    shutdown();
}

bool CockpitPass::init(const core::VulkanContext& ctx, const std::string& spv_path) {
    ctx_ = &ctx;
    VkDevice dev = ctx.device();

    std::vector<uint32_t> spv;
    if (!loadSpvFile(spv_path, spv)) return false;

    const std::array<VkDescriptorSetLayoutBinding, 2> bindings = {{
        {0, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    VkDescriptorSetLayoutCreateInfo dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        static_cast<uint32_t>(bindings.size()), bindings.data()};
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &set_layout_) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(CockpitPC)};
    VkPipelineLayoutCreateInfo pl_ci{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        1, &set_layout_, 1, &pcr};
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &pipe_layout_) != VK_SUCCESS) {
        return false;
    }

    VkShaderModuleCreateInfo sm_ci{
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
        spv.size() * sizeof(uint32_t), spv.data()};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &sm_ci, nullptr, &mod) != VK_SUCCESS) {
        return false;
    }

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
    VkPipelineShaderStageCreateInfo st_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg_ci,
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
        VK_SHADER_STAGE_COMPUTE_BIT, mod, "cockpit3dMain", nullptr};
    VkComputePipelineCreateInfo p_ci{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        st_ci, pipe_layout_, VK_NULL_HANDLE, 0};

    const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p_ci, nullptr, &pipeline_);
    vkDestroyShaderModule(dev, mod, nullptr);
    return res == VK_SUCCESS;
}

void CockpitPass::shutdown() {
    if (!ctx_) return;
    VkDevice dev = ctx_->device();
    if (pipeline_    != VK_NULL_HANDLE) vkDestroyPipeline(dev, pipeline_, nullptr);
    if (pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, pipe_layout_, nullptr);
    if (set_layout_  != VK_NULL_HANDLE) vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
    pipeline_    = VK_NULL_HANDLE;
    pipe_layout_ = VK_NULL_HANDLE;
    set_layout_  = VK_NULL_HANDLE;
    ctx_         = nullptr;
}

void CockpitPass::dispatch(VkCommandBuffer cmd,
                           VkImageView io_linear_xyz_view,
                           VkBuffer exposure_buf,
                           VkDeviceSize exposure_buf_size,
                           const CockpitRenderParams& p) const {
    if (pipeline_ == VK_NULL_HANDLE || !p.enable_cockpit) return;

    CockpitPC pc{};
    pc.head_fwd[0]     = p.head_fwd.x;
    pc.head_fwd[1]     = p.head_fwd.y;
    pc.head_fwd[2]     = p.head_fwd.z;
    pc.width           = p.width;
    pc.head_right[0]   = p.head_right.x;
    pc.head_right[1]   = p.head_right.y;
    pc.head_right[2]   = p.head_right.z;
    pc.height          = p.height;
    pc.head_up[0]      = p.head_up.x;
    pc.head_up[1]      = p.head_up.y;
    pc.head_up[2]      = p.head_up.z;
    pc.tan_half_fov_x  = p.tan_half_fov_x;
    pc.head_eye_pos[0] = p.head_eye_pos.x;
    pc.head_eye_pos[1] = p.head_eye_pos.y;
    pc.head_eye_pos[2] = p.head_eye_pos.z;
    pc.tan_half_fov_y  = p.tan_half_fov_y;
    pc.vel_in_ship[0]  = p.vel_in_ship.x;
    pc.vel_in_ship[1]  = p.vel_in_ship.y;
    pc.vel_in_ship[2]  = p.vel_in_ship.z;
    pc.beta            = p.beta;
    pc.gamma           = p.gamma;
    pc.throttle_rt     = p.throttle_rt;
    pc.brake_lt        = p.brake_lt;
    pc.time_s          = p.time_s;
    pc.ship_roll       = p.ship_roll;
    pc.ship_pitch      = p.ship_pitch;
    pc.rcs_yaw         = p.rcs_yaw;
    pc.flags           = (p.enable_cockpit ? 1u : 0u)
                       | (p.enable_dust ? 2u : 0u)
                       | (p.uncoupled_drift ? 4u : 0u);
    pc.reentry_heat    = p.reentry_heat;
    pc.laser_fire      = p.laser_fire;
    pc.scan_wave       = p.scan_wave;
    pc.fuel_scoop      = p.fuel_scoop;

    VkDescriptorImageInfo  img_i{VK_NULL_HANDLE, io_linear_xyz_view, VK_IMAGE_LAYOUT_GENERAL};
    VkDescriptorBufferInfo exp_b{exposure_buf, 0, exposure_buf_size};

    const std::array<VkWriteDescriptorSet, 2> writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &img_i, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &exp_b, nullptr},
    }};

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0,
                           static_cast<uint32_t>(writes.size()), writes.data());
    vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (p.width + 7u) / 8u, (p.height + 3u) / 4u, 1u);
}

} // namespace relsim::render
