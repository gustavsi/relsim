#include "render/blackhole_pass.hpp"
#include "core/vk_context.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

namespace relsim::render {

namespace {

bool loadSpvFile(const std::string& path, std::vector<uint32_t>& out) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "[blackhole_pass] Cannot open SPIR-V: %s\n", path.c_str());
        return false;
    }
    const auto sz = f.tellg();
    if (sz <= 0 || (sz % 4) != 0) return false;
    out.resize(static_cast<size_t>(sz) / 4);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(out.data()), sz);
    return f.good();
}

// Exact layout match with shaders/passes/blackhole_gr.slang BlackHolePC (144 B <= 256 B)
struct BlackHolePC {
    float    cam_forward[3];
    uint32_t width;
    float    cam_right[3];
    uint32_t height;
    float    cam_up[3];
    float    tan_half_fov_x;
    float    v_hat[3];
    float    tan_half_fov_y;
    float    bh_rel_pos[3];
    float    bh_rs;
    float    sun0_rel_pos[3];
    float    sun0_rad;
    float    sun1_rel_pos[3];
    float    sun1_rad;
    float    beta;
    float    gamma;
    float    one_minus_beta;
    float    time_s;
    float    sun0_temp;
    float    sun1_temp;
    float    mw_gain;
    uint32_t rel_flags;
    float    atmo_up[3];
    float    atmo_density;
    float    atmo_tint[3];
    float    atmo_sun_elev;
};
static_assert(sizeof(BlackHolePC) == 176);
static_assert(sizeof(BlackHolePC) <= 256);

} // namespace

BlackHolePass::~BlackHolePass() {
    shutdown();
}

bool BlackHolePass::init(const core::VulkanContext& ctx, const std::string& spv_path) {
    ctx_ = &ctx;
    VkDevice dev = ctx.device();

    std::vector<uint32_t> spv;
    if (!loadSpvFile(spv_path, spv)) return false;

    const std::array<VkDescriptorSetLayoutBinding, 3> bindings = {{
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    VkDescriptorSetLayoutCreateInfo dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        static_cast<uint32_t>(bindings.size()), bindings.data()};
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &set_layout_) != VK_SUCCESS) {
        return false;
    }

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(BlackHolePC)};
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
        VK_SHADER_STAGE_COMPUTE_BIT, mod, "blackholeGrMain", nullptr};
    VkComputePipelineCreateInfo p_ci{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        st_ci, pipe_layout_, VK_NULL_HANDLE, 0};

    const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p_ci, nullptr, &pipeline_);
    vkDestroyShaderModule(dev, mod, nullptr);
    return res == VK_SUCCESS;
}

void BlackHolePass::shutdown() {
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

void BlackHolePass::dispatch(VkCommandBuffer cmd,
                             const physics::CameraConfig& cam,
                             VkImageView in_diag_view,
                             VkImageView blackbody_lut_view,
                             VkSampler blackbody_sampler,
                             VkImageView io_linear_xyz_view,
                             const BlackHoleRenderParams& p) const {
    if (pipeline_ == VK_NULL_HANDLE) return;

    const auto rs = physics::stateFromRapidity(cam.rapidity_eta);
    const glm::dvec3 fwd = glm::normalize(cam.forward);
    const glm::dvec3 rgt = glm::normalize(cam.right);
    const glm::dvec3 upv = glm::normalize(cam.up);
    const glm::dvec3 vh  = glm::normalize(cam.velocity_dir);

    const double aspect = static_cast<double>(cam.width) / std::max(1.0, static_cast<double>(cam.height));
    const double tan_y  = std::tan(0.5 * cam.vfov_deg * (3.14159265358979323846 / 180.0));
    const double tan_x  = tan_y * aspect;

    // Exact FP64 floating-origin subtraction in real km (zero FP32 jitter from 10 m to 100 AU!)
    const glm::dvec3 bh_rel_d   = p.bh_world_km   - p.ship_pos_km;
    const glm::dvec3 sun0_rel_d = p.sun0_world_km - p.ship_pos_km;
    const glm::dvec3 sun1_rel_d = p.sun1_world_km - p.ship_pos_km;

    BlackHolePC pc{};
    pc.cam_forward[0]  = static_cast<float>(fwd.x);
    pc.cam_forward[1]  = static_cast<float>(fwd.y);
    pc.cam_forward[2]  = static_cast<float>(fwd.z);
    pc.width           = cam.width;
    pc.cam_right[0]    = static_cast<float>(rgt.x);
    pc.cam_right[1]    = static_cast<float>(rgt.y);
    pc.cam_right[2]    = static_cast<float>(rgt.z);
    pc.height          = cam.height;
    pc.cam_up[0]       = static_cast<float>(upv.x);
    pc.cam_up[1]       = static_cast<float>(upv.y);
    pc.cam_up[2]       = static_cast<float>(upv.z);
    pc.tan_half_fov_x  = static_cast<float>(tan_x);
    pc.v_hat[0]        = static_cast<float>(vh.x);
    pc.v_hat[1]        = static_cast<float>(vh.y);
    pc.v_hat[2]        = static_cast<float>(vh.z);
    pc.tan_half_fov_y  = static_cast<float>(tan_y);
    pc.bh_rel_pos[0]   = static_cast<float>(bh_rel_d.x);
    pc.bh_rel_pos[1]   = static_cast<float>(bh_rel_d.y);
    pc.bh_rel_pos[2]   = static_cast<float>(bh_rel_d.z);
    pc.bh_rs           = static_cast<float>(p.bh_rs_km);
    pc.sun0_rel_pos[0] = static_cast<float>(sun0_rel_d.x);
    pc.sun0_rel_pos[1] = static_cast<float>(sun0_rel_d.y);
    pc.sun0_rel_pos[2] = static_cast<float>(sun0_rel_d.z);
    pc.sun0_rad        = static_cast<float>(p.sun0_rad_km);
    pc.sun1_rel_pos[0] = static_cast<float>(sun1_rel_d.x);
    pc.sun1_rel_pos[1] = static_cast<float>(sun1_rel_d.y);
    pc.sun1_rel_pos[2] = static_cast<float>(sun1_rel_d.z);
    pc.sun1_rad        = static_cast<float>(p.sun1_rad_km);
    pc.beta            = static_cast<float>(rs.beta);
    pc.gamma           = static_cast<float>(rs.gamma);
    pc.one_minus_beta  = static_cast<float>(rs.one_minus_beta);
    pc.time_s          = p.time_s;
    pc.sun0_temp       = p.sun0_temp;
    pc.sun1_temp       = p.sun1_temp;
    pc.mw_gain         = p.mw_gain;
    pc.rel_flags       = cam.rel_flags;
    pc.atmo_up[0]      = p.atmo_up.x;
    pc.atmo_up[1]      = p.atmo_up.y;
    pc.atmo_up[2]      = p.atmo_up.z;
    pc.atmo_density    = p.atmo_density;
    pc.atmo_tint[0]    = p.atmo_tint.x;
    pc.atmo_tint[1]    = p.atmo_tint.y;
    pc.atmo_tint[2]    = p.atmo_tint.z;
    pc.atmo_sun_elev   = p.atmo_sun_elev;

    VkDescriptorImageInfo diag_i{VK_NULL_HANDLE, in_diag_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo lut_i{blackbody_sampler, blackbody_lut_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo lin_i{VK_NULL_HANDLE, io_linear_xyz_view, VK_IMAGE_LAYOUT_GENERAL};

    const std::array<VkWriteDescriptorSet, 3> writes = {{
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1,
         VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &diag_i, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1,
         VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lut_i, nullptr, nullptr},
        {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1,
         VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &lin_i, nullptr, nullptr},
    }};

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);
    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0,
                           static_cast<uint32_t>(writes.size()), writes.data());
    vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(cmd, (cam.width + 7u) / 8u, (cam.height + 3u) / 4u, 1u);
}

} // namespace relsim::render
