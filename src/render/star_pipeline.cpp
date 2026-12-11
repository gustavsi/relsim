#include "render/star_pipeline.hpp"
#include "app/exploration.hpp"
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

struct StarCullPC {
    float    cam_forward[3];
    uint32_t star_count;
    float    cam_right[3];
    uint32_t width;
    float    cam_up[3];
    uint32_t height;
    float    v_hat[3];
    float    beta;
    float    cam_pos_pc[3];
    float    gamma;
    float    one_minus_beta;
    float    tan_half_fov_x;
    float    tan_half_fov_y;
    float    ev_cull_floor;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t max_stars_per_tile;
    uint32_t max_visible_stars;
    uint32_t max_promoted;
    uint32_t rel_flags;
    uint64_t catalog_bda;
};
static_assert(sizeof(StarCullPC) <= 256);

struct StarSplatPC {
    uint32_t width;
    uint32_t height;
    uint32_t tiles_x;
    uint32_t tiles_y;
    uint32_t max_stars_per_tile;
    float    tan_half_fov_x;
    float    tan_half_fov_y;
    float    gain_scale;
};

struct VisibleStarGPU {
    float    data[6];
    uint32_t flags;
    uint32_t pad0;
};
static_assert(sizeof(VisibleStarGPU) == 32);

} // namespace

StarPipeline::~StarPipeline() {
    shutdown();
}

bool StarPipeline::init(const core::VulkanContext& ctx,
                        const std::string& cull_spv_path,
                        const std::string& splat_spv_path,
                        const std::string& catalog_bin_path,
                        uint32_t max_width,
                        uint32_t max_height,
                        const explore::Atlas* atlas) {
    ctx_ = &ctx;
    VkDevice dev = ctx.device();

    // Load 32-byte StarGPU binary catalog ("RSTR" 16B header + N * 32B)
    std::ifstream f(catalog_bin_path, std::ios::binary);
    if (!f) {
        std::fprintf(stderr, "[star_pipeline] Cannot open star catalog: %s\n", catalog_bin_path.c_str());
        return false;
    }
    struct Header { char magic[4]; uint32_t version; uint32_t count; uint32_t reserved; } hdr{};
    f.read(reinterpret_cast<char*>(&hdr), sizeof(hdr));
    if (std::memcmp(hdr.magic, "RSTR", 4) != 0 || hdr.count == 0) {
        std::fprintf(stderr, "[star_pipeline] Invalid star catalog header in %s\n", catalog_bin_path.c_str());
        return false;
    }
    std::vector<physics::StarGPU> background(hdr.count);
    if (!f.read(reinterpret_cast<char*>(background.data()), background.size() * sizeof(physics::StarGPU)))
        return false;
    std::vector<physics::StarGPU> packed;
    catalogs_.clear();
    if (atlas) {
        for (size_t i = 0; i < atlas->galaxies.size(); ++i) {
            auto field = atlas->starField(int(i), background);
            catalogs_.push_back({uint32_t(packed.size()), uint32_t(field.size())});
            packed.insert(packed.end(), field.begin(), field.end());
        }
    } else {
        packed = std::move(background);
        catalogs_.push_back({0, hdr.count});
    }
    selectGalaxy(0);
    auto bytes = packed.size() * sizeof(physics::StarGPU);
    catalog_buf_ = core::createBuffer(
        ctx, bytes, VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
    if (!core::uploadToDeviceBuffer(ctx, packed.data(), bytes, catalog_buf_)) return false;

    const uint32_t max_tx = (max_width + 15u) / 16u;
    const uint32_t max_ty = (max_height + 15u) / 16u;
    max_tiles_ = max_tx * max_ty;

    visible_buf_ = core::createBuffer(
        ctx, static_cast<VkDeviceSize>(kMaxVisibleStars) * sizeof(VisibleStarGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    counters_buf_ = core::createBuffer(
        ctx, 2 * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    tile_counts_buf_ = core::createBuffer(
        ctx, static_cast<VkDeviceSize>(max_tiles_) * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    tile_indices_buf_ = core::createBuffer(
        ctx, static_cast<VkDeviceSize>(max_tiles_) * kMaxStarsPerTile * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    promoted_buf_ = core::createBuffer(
        ctx, static_cast<VkDeviceSize>(kMaxPromotedStars) * sizeof(physics::AnalyticSphere),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    // --- 1. Cull pipeline (Wave64) ---
    {
        std::vector<uint32_t> spv;
        if (!loadSpvFile(cull_spv_path, spv)) return false;

        const std::array<VkDescriptorSetLayoutBinding, 6> bindings = {{
            {0, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {5, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};

        VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                               VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                                               static_cast<uint32_t>(bindings.size()), bindings.data()};
        if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &cull_set_layout_) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(StarCullPC)};
        VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                         1, &cull_set_layout_, 1, &pcr};
        if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &cull_pipe_layout_) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                       spv.size() * sizeof(uint32_t), spv.data()};
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &sm_ci, nullptr, &mod) != VK_SUCCESS) return false;

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 64};
        VkPipelineShaderStageCreateInfo st_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg_ci,
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
            VK_SHADER_STAGE_COMPUTE_BIT, mod, "starCullMain", nullptr};
        VkComputePipelineCreateInfo p_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                         st_ci, cull_pipe_layout_, VK_NULL_HANDLE, 0};
        const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p_ci, nullptr, &cull_pipeline_);
        vkDestroyShaderModule(dev, mod, nullptr);
        if (res != VK_SUCCESS) return false;
    }

    // --- 2. Splat pipeline (Wave64) ---
    {
        std::vector<uint32_t> spv;
        if (!loadSpvFile(splat_spv_path, spv)) return false;

        const std::array<VkDescriptorSetLayoutBinding, 5> bindings = {{
            {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {3, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
            {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        }};

        VkDescriptorSetLayoutCreateInfo dsl_ci{VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
                                               VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
                                               static_cast<uint32_t>(bindings.size()), bindings.data()};
        if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &splat_set_layout_) != VK_SUCCESS) return false;

        VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(StarSplatPC)};
        VkPipelineLayoutCreateInfo pl_ci{VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
                                         1, &splat_set_layout_, 1, &pcr};
        if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &splat_pipe_layout_) != VK_SUCCESS) return false;

        VkShaderModuleCreateInfo sm_ci{VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
                                       spv.size() * sizeof(uint32_t), spv.data()};
        VkShaderModule mod = VK_NULL_HANDLE;
        if (vkCreateShaderModule(dev, &sm_ci, nullptr, &mod) != VK_SUCCESS) return false;

        VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 64};
        VkPipelineShaderStageCreateInfo st_ci{
            VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg_ci,
            VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
            VK_SHADER_STAGE_COMPUTE_BIT, mod, "starSplatMain", nullptr};
        VkComputePipelineCreateInfo p_ci{VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
                                         st_ci, splat_pipe_layout_, VK_NULL_HANDLE, 0};
        const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p_ci, nullptr, &splat_pipeline_);
        vkDestroyShaderModule(dev, mod, nullptr);
        if (res != VK_SUCCESS) return false;
    }

    return true;
}

void StarPipeline::selectGalaxy(size_t index) {
    const auto range = catalogs_.at(index);
    catalog_offset_ = VkDeviceSize(range.first) * sizeof(physics::StarGPU);
    catalog_count_ = range.count;
}

void StarPipeline::shutdown() {
    if (!ctx_) return;
    VkDevice dev = ctx_->device();
    if (splat_pipeline_ != VK_NULL_HANDLE)    vkDestroyPipeline(dev, splat_pipeline_, nullptr);
    if (splat_pipe_layout_ != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, splat_pipe_layout_, nullptr);
    if (splat_set_layout_ != VK_NULL_HANDLE)  vkDestroyDescriptorSetLayout(dev, splat_set_layout_, nullptr);
    if (cull_pipeline_ != VK_NULL_HANDLE)     vkDestroyPipeline(dev, cull_pipeline_, nullptr);
    if (cull_pipe_layout_ != VK_NULL_HANDLE)  vkDestroyPipelineLayout(dev, cull_pipe_layout_, nullptr);
    if (cull_set_layout_ != VK_NULL_HANDLE)   vkDestroyDescriptorSetLayout(dev, cull_set_layout_, nullptr);

    splat_pipeline_ = VK_NULL_HANDLE;
    splat_pipe_layout_ = VK_NULL_HANDLE;
    splat_set_layout_ = VK_NULL_HANDLE;
    cull_pipeline_ = VK_NULL_HANDLE;
    cull_pipe_layout_ = VK_NULL_HANDLE;
    cull_set_layout_ = VK_NULL_HANDLE;

    core::destroyBuffer(*ctx_, promoted_buf_);
    core::destroyBuffer(*ctx_, tile_indices_buf_);
    core::destroyBuffer(*ctx_, tile_counts_buf_);
    core::destroyBuffer(*ctx_, counters_buf_);
    core::destroyBuffer(*ctx_, visible_buf_);
    core::destroyBuffer(*ctx_, catalog_buf_);
    ctx_ = nullptr;
}

void StarPipeline::dispatch(VkCommandBuffer cmd,
                            const physics::CameraConfig& cam,
                            VkImageView blackbody_lut_view,
                            VkSampler blackbody_sampler,
                            VkImageView in_diag_view,
                            VkImageView io_linear_xyz_view,
                            float ev_cull_floor,
                            float gain_scale) const {
    const uint32_t tiles_x = (cam.width + 15u) / 16u;
    const uint32_t tiles_y = (cam.height + 15u) / 16u;
    const uint32_t tile_total = tiles_x * tiles_y;

    // 1. Zero counters and tile counts on GPU
    vkCmdFillBuffer(cmd, counters_buf_.buffer, 0, counters_buf_.size, 0u);
    vkCmdFillBuffer(cmd, tile_counts_buf_.buffer, 0, static_cast<VkDeviceSize>(tile_total) * sizeof(uint32_t), 0u);

    {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // 2. Pass 1: Wave64 star culling & 16x16 tile binning
    const auto rs = physics::stateFromRapidity(cam.rapidity_eta);
    const glm::dvec3 fwd = glm::normalize(cam.forward);
    const glm::dvec3 rgt = glm::normalize(cam.right);
    const glm::dvec3 upv = glm::normalize(cam.up);
    const glm::dvec3 vh  = glm::normalize(cam.velocity_dir);

    const double aspect   = static_cast<double>(cam.width) / static_cast<double>(cam.height);
    const double tan_y    = std::tan(0.5 * cam.vfov_deg * (3.14159265358979323846 / 180.0));
    const double tan_x    = tan_y * aspect;

    StarCullPC cpc{};
    cpc.cam_forward[0] = static_cast<float>(fwd.x);
    cpc.cam_forward[1] = static_cast<float>(fwd.y);
    cpc.cam_forward[2] = static_cast<float>(fwd.z);
    cpc.star_count     = catalog_count_;
    cpc.cam_right[0]   = static_cast<float>(rgt.x);
    cpc.cam_right[1]   = static_cast<float>(rgt.y);
    cpc.cam_right[2]   = static_cast<float>(rgt.z);
    cpc.width          = cam.width;
    cpc.cam_up[0]      = static_cast<float>(upv.x);
    cpc.cam_up[1]      = static_cast<float>(upv.y);
    cpc.cam_up[2]      = static_cast<float>(upv.z);
    cpc.height         = cam.height;
    cpc.v_hat[0]       = static_cast<float>(vh.x);
    cpc.v_hat[1]       = static_cast<float>(vh.y);
    cpc.v_hat[2]       = static_cast<float>(vh.z);
    cpc.beta           = static_cast<float>(rs.beta);
    cpc.cam_pos_pc[0]  = cam.star_pos_pc.x;
    cpc.cam_pos_pc[1]  = cam.star_pos_pc.y;
    cpc.cam_pos_pc[2]  = cam.star_pos_pc.z;
    cpc.gamma          = static_cast<float>(rs.gamma);
    cpc.one_minus_beta = static_cast<float>(rs.one_minus_beta);
    cpc.tan_half_fov_x = static_cast<float>(tan_x);
    cpc.tan_half_fov_y = static_cast<float>(tan_y);
    cpc.ev_cull_floor  = ev_cull_floor;
    cpc.tiles_x        = tiles_x;
    cpc.tiles_y        = tiles_y;
    cpc.max_stars_per_tile = kMaxStarsPerTile;
    cpc.max_visible_stars  = kMaxVisibleStars;
    cpc.max_promoted       = kMaxPromotedStars;
    cpc.rel_flags          = cam.rel_flags;
    cpc.catalog_bda        = catalog_buf_.bda + catalog_offset_;

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipeline_);
    VkDescriptorImageInfo  lut_i{blackbody_sampler, blackbody_lut_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo vis_b{visible_buf_.buffer, 0, visible_buf_.size};
    VkDescriptorBufferInfo cnt_b{counters_buf_.buffer, 0, counters_buf_.size};
    VkDescriptorBufferInfo tcn_b{tile_counts_buf_.buffer, 0, tile_counts_buf_.size};
    VkDescriptorBufferInfo tid_b{tile_indices_buf_.buffer, 0, tile_indices_buf_.size};
    VkDescriptorBufferInfo pro_b{promoted_buf_.buffer, 0, promoted_buf_.size};

    std::array<VkWriteDescriptorSet, 6> cwrites{};
    cwrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &lut_i, nullptr, nullptr};
    cwrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vis_b, nullptr};
    cwrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &cnt_b, nullptr};
    cwrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &tcn_b, nullptr};
    cwrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &tid_b, nullptr};
    cwrites[5] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 5, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &pro_b, nullptr};

    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, cull_pipe_layout_, 0,
                           static_cast<uint32_t>(cwrites.size()), cwrites.data());
    vkCmdPushConstants(cmd, cull_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(cpc), &cpc);
    vkCmdDispatch(cmd, (catalog_count_ + 63u) / 64u, 1u, 1u);

    // Barrier: cull write -> splat read
    {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    // 3. Pass 2: Wave64 16x16 tiled star splatting (4 KB LDS, zero VRAM float atomics)
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, splat_pipeline_);
    VkDescriptorImageInfo diag_i{VK_NULL_HANDLE, in_diag_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo lin_i{VK_NULL_HANDLE, io_linear_xyz_view, VK_IMAGE_LAYOUT_GENERAL};

    std::array<VkWriteDescriptorSet, 5> swrites{};
    swrites[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &vis_b, nullptr};
    swrites[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &tcn_b, nullptr};
    swrites[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &tid_b, nullptr};
    swrites[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &diag_i, nullptr, nullptr};
    swrites[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &lin_i, nullptr, nullptr};

    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, splat_pipe_layout_, 0,
                           static_cast<uint32_t>(swrites.size()), swrites.data());

    const StarSplatPC spc{
        cam.width, cam.height, tiles_x, tiles_y, kMaxStarsPerTile,
        static_cast<float>(tan_x), static_cast<float>(tan_y), gain_scale};
    vkCmdPushConstants(cmd, splat_pipe_layout_, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(spc), &spc);
    vkCmdDispatch(cmd, tiles_x, tiles_y, 1u);
}

StarPipelineStats StarPipeline::readbackStats() const {
    StarPipelineStats st{};
    st.total_catalog_stars = catalog_count_;
    if (!ctx_ || counters_buf_.buffer == VK_NULL_HANDLE) return st;
    uint32_t raw[2] = {0, 0};
    if (core::readbackDeviceBuffer(*ctx_, counters_buf_, raw, sizeof(raw))) {
        st.visible_stars  = raw[0];
        st.promoted_stars = raw[1];
    }
    return st;
}

} // namespace relsim::render
