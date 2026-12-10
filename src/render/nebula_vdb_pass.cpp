#include "render/nebula_vdb_pass.hpp"
#include "core/vk_context.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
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

uint32_t crc32Compute(const uint8_t* data, size_t len) {
    uint32_t crc = 0xFFFFFFFFu;
    for (size_t i = 0; i < len; ++i) {
        crc ^= data[i];
        for (int k = 0; k < 8; ++k) {
            crc = (crc >> 1) ^ (0xEDB88320u & (0u - (crc & 1u)));
        }
    }
    return ~crc;
}

struct NebulaPC {
    float    cam_forward[3];
    uint32_t width;
    float    cam_right[3];
    uint32_t height;
    float    cam_up[3];
    float    tan_half_fov_x;
    float    v_hat[3];
    float    tan_half_fov_y;
    float    box_min[3];
    float    beta;
    float    box_max[3];
    float    gamma;
    float    one_minus_beta;
    float    emission_gain;
    float    dust_sigma;
    uint32_t rel_flags;
    uint64_t svdb_bda;
};
static_assert(sizeof(NebulaPC) <= 256);

} // namespace

NebulaVdbPass::~NebulaVdbPass() {
    shutdown();
}

bool NebulaVdbPass::init(const core::VulkanContext& ctx,
                         const std::string& spv_path,
                         const std::string& svdb_path) {
    ctx_ = &ctx;
    VkDevice dev = ctx.device();

    // Load sparse HDDA volume & verify CRC32 integrity checksum
    std::ifstream f(svdb_path, std::ios::binary | std::ios::ate);
    if (!f) {
        std::fprintf(stderr, "[nebula_vdb] Cannot open %s\n", svdb_path.c_str());
        return false;
    }
    const size_t sz = static_cast<size_t>(f.tellg());
    if (sz < 32) return false;
    std::vector<uint8_t> raw(sz);
    f.seekg(0, std::ios::beg);
    f.read(reinterpret_cast<char*>(raw.data()), static_cast<std::streamsize>(sz));

    uint32_t hdr[8]{};
    std::memcpy(hdr, raw.data(), 32);
    if (std::memcmp(raw.data(), "SVDB", 4) != 0) {
        std::fprintf(stderr, "[nebula_vdb] Invalid SVDB magic in %s\n", svdb_path.c_str());
        return false;
    }
    const uint32_t expected_crc = hdr[5];
    const uint32_t actual_crc   = crc32Compute(raw.data() + 32, sz - 32);
    if (expected_crc != actual_crc) {
        std::fprintf(stderr, "[nebula_vdb] CRC32 mismatch in %s (expected 0x%08x, got 0x%08x)\n",
                     svdb_path.c_str(), expected_crc, actual_crc);
        return false;
    }

    svdb_buf_ = core::createBuffer(
        ctx, sz,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
    if (!core::uploadToDeviceBuffer(ctx, raw.data(), sz, svdb_buf_)) {
        return false;
    }

    // Build Wave32 compute pipeline
    std::vector<uint32_t> spv;
    if (!loadSpvFile(spv_path, spv)) return false;

    const std::array<VkDescriptorSetLayoutBinding, 2> bindings = {{
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }};
    VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                           VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                                           static_cast<uint32_t>(bindings.size()), bindings.data()};
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &set_layout_) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(NebulaPC)};
    VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                     1, &set_layout_, 1, &pcr};
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &pipe_layout_) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                   spv.size() * sizeof(uint32_t), spv.data()};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &sm_ci, nullptr, &mod) != VK_SUCCESS) return false;

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 32};
    VkPipelineShaderStageCreateInfo st_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg_ci,
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
        VK_SHADER_STAGE_COMPUTE_BIT, mod, "nebulaVdbMain", nullptr};
    VkComputePipelineCreateInfo p_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                     st_ci, pipe_layout_, VK_NULL_HANDLE, 0};
    const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p_ci, nullptr, &pipeline_);
    vkDestroyShaderModule(dev, mod, nullptr);
    return res == VK_SUCCESS;
}

void NebulaVdbPass::shutdown() {
    if (!ctx_) return;
    VkDevice dev = ctx_->device();
    if (pipeline_ != VK_NULL_HANDLE)    vkDestroyPipeline(dev, pipeline_, nullptr);
    if (pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, pipe_layout_, nullptr);
    if (set_layout_ != VK_NULL_HANDLE)  vkDestroyDescriptorSetLayout(dev, set_layout_, nullptr);
    pipeline_ = VK_NULL_HANDLE;
    pipe_layout_ = VK_NULL_HANDLE;
    set_layout_ = VK_NULL_HANDLE;
    core::destroyBuffer(*ctx_, svdb_buf_);
    ctx_ = nullptr;
}

void NebulaVdbPass::dispatch(VkCommandBuffer cmd,
                             const physics::CameraConfig& cam,
                             const glm::vec3& box_min,
                             const glm::vec3& box_max,
                             VkImageView in_diag_view,
                             VkImageView io_linear_xyz_view,
                             float emission_gain,
                             float dust_sigma) const {
    const auto rs = physics::stateFromRapidity(cam.rapidity_eta);
    const glm::dvec3 fwd = glm::normalize(cam.forward);
    const glm::dvec3 rgt = glm::normalize(cam.right);
    const glm::dvec3 upv = glm::normalize(cam.up);
    const glm::dvec3 vh  = glm::normalize(cam.velocity_dir);

    const double aspect = static_cast<double>(cam.width) / static_cast<double>(cam.height);
    const double tan_y  = std::tan(0.5 * cam.vfov_deg * (3.14159265358979323846 / 180.0));
    const double tan_x  = tan_y * aspect;

    NebulaPC pc{};
    pc.cam_forward[0] = static_cast<float>(fwd.x);
    pc.cam_forward[1] = static_cast<float>(fwd.y);
    pc.cam_forward[2] = static_cast<float>(fwd.z);
    pc.width          = cam.width;
    pc.cam_right[0]   = static_cast<float>(rgt.x);
    pc.cam_right[1]   = static_cast<float>(rgt.y);
    pc.cam_right[2]   = static_cast<float>(rgt.z);
    pc.height         = cam.height;
    pc.cam_up[0]      = static_cast<float>(upv.x);
    pc.cam_up[1]      = static_cast<float>(upv.y);
    pc.cam_up[2]      = static_cast<float>(upv.z);
    pc.tan_half_fov_x = static_cast<float>(tan_x);
    pc.v_hat[0]       = static_cast<float>(vh.x);
    pc.v_hat[1]       = static_cast<float>(vh.y);
    pc.v_hat[2]       = static_cast<float>(vh.z);
    pc.tan_half_fov_y = static_cast<float>(tan_y);
    pc.box_min[0]     = box_min.x;
    pc.box_min[1]     = box_min.y;
    pc.box_min[2]     = box_min.z;
    pc.beta           = static_cast<float>(rs.beta);
    pc.box_max[0]     = box_max.x;
    pc.box_max[1]     = box_max.y;
    pc.box_max[2]     = box_max.z;
    pc.gamma          = static_cast<float>(rs.gamma);
    pc.one_minus_beta = static_cast<float>(rs.one_minus_beta);
    pc.emission_gain  = emission_gain;
    pc.dust_sigma     = dust_sigma;
    pc.rel_flags      = cam.rel_flags;
    pc.svdb_bda       = svdb_buf_.bda;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipeline_);

    VkDescriptorImageInfo diag_i{VK_NULL_HANDLE, in_diag_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo lin_i{VK_NULL_HANDLE, io_linear_xyz_view, VK_IMAGE_LAYOUT_GENERAL};
    std::array<VkWriteDescriptorSet, 2> writes{};
    writes[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &diag_i, nullptr, nullptr};
    writes[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &lin_i, nullptr, nullptr};

    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, pipe_layout_, 0,
                           static_cast<uint32_t>(writes.size()), writes.data());
    vkCmdPushConstants(cmd, pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);

    vkCmdDispatch(cmd, (cam.width + 7u) / 8u, (cam.height + 3u) / 4u, 1u);
}

} // namespace relsim::render
