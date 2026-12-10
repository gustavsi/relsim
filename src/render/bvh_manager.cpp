#include "render/bvh_manager.hpp"
#include "core/vk_context.hpp"

#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>

#include <glm/gtc/matrix_transform.hpp>

namespace relsim::render {

namespace {

VkTransformMatrixKHR glmToVkTransform(const glm::mat4& m) {
    VkTransformMatrixKHR out{};
    for (int row = 0; row < 3; ++row) {
        for (int col = 0; col < 4; ++col) {
            out.matrix[row][col] = m[col][row];
        }
    }
    return out;
}

} // namespace

BvhManager::~BvhManager() {
    shutdown();
}

bool BvhManager::init(const core::VulkanContext& ctx) {
    ctx_ = &ctx;
    return true;
}

void BvhManager::destroyTlasSlot(uint32_t slot) {
    if (!ctx_ || slot >= kTotalTlasSlots) {
        return;
    }
    auto& s = tlas_slots_[slot];
    if (s.handle != VK_NULL_HANDLE) {
        vkDestroyAccelerationStructureKHR(ctx_->device(), s.handle, nullptr);
        s.handle = VK_NULL_HANDLE;
    }
    core::destroyBuffer(*ctx_, s.as_buf);
    core::destroyBuffer(*ctx_, s.instance_buf);
    s.bda = 0;
}

void BvhManager::shutdown() {
    if (!ctx_) {
        return;
    }
    for (uint32_t i = 0; i < kTotalTlasSlots; ++i) {
        destroyTlasSlot(i);
    }
    for (auto& b : blas_list_) {
        if (b.handle != VK_NULL_HANDLE) {
            vkDestroyAccelerationStructureKHR(ctx_->device(), b.handle, nullptr);
        }
        core::destroyBuffer(*ctx_, b.as_buf);
        core::destroyBuffer(*ctx_, b.vertex_buf);
        core::destroyBuffer(*ctx_, b.index_buf);
    }
    core::destroyBuffer(*ctx_, mesh_table_buf_);
    blas_list_.clear();
    has_static_instances_ = false;
    dummy_blas_idx_       = UINT32_MAX;
    ctx_ = nullptr;
}

void BvhManager::syncMeshTableBuffer() {
    if (!ctx_ || blas_list_.empty()) return;
    std::vector<MeshGeomEntry> entries;
    entries.reserve(blas_list_.size());
    for (const auto& b : blas_list_) {
        entries.push_back({b.vertex_buf.bda, b.index_buf.bda});
    }
    core::destroyBuffer(*ctx_, mesh_table_buf_);
    mesh_table_buf_ = core::createBuffer(
        *ctx_, entries.size() * sizeof(MeshGeomEntry),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
    core::uploadToDeviceBuffer(*ctx_, entries.data(), entries.size() * sizeof(MeshGeomEntry), mesh_table_buf_);
}

uint32_t BvhManager::buildCubeBlas(float h) {
    const std::vector<glm::vec3> vertices = {
        {-h, -h, -h}, { h, -h, -h}, { h,  h, -h}, {-h,  h, -h},
        {-h, -h,  h}, { h, -h,  h}, { h,  h,  h}, {-h,  h,  h},
    };
    const std::vector<uint32_t> indices = {
        4, 5, 6,  4, 6, 7, // +Z
        1, 0, 3,  1, 3, 2, // -Z
        5, 1, 2,  5, 2, 6, // +X
        0, 4, 7,  0, 7, 3, // -X
        7, 6, 2,  7, 2, 3, // +Y
        0, 1, 5,  0, 5, 4  // -Y
    };
    return buildMeshBlas(vertices, indices);
}

uint32_t BvhManager::buildMeshBlas(const std::vector<glm::vec3>& vertices,
                                   const std::vector<uint32_t>& indices) {
    if (vertices.empty() || indices.size() < 3) {
        return UINT32_MAX;
    }

    BlasMesh mesh{};
    mesh.vertex_buf = core::createBuffer(
        *ctx_, vertices.size() * sizeof(glm::vec3),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

    mesh.index_buf = core::createBuffer(
        *ctx_, indices.size() * sizeof(uint32_t),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT
            | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

    core::uploadToDeviceBuffer(*ctx_, vertices.data(), vertices.size() * sizeof(glm::vec3), mesh.vertex_buf);
    core::uploadToDeviceBuffer(*ctx_, indices.data(), indices.size() * sizeof(uint32_t), mesh.index_buf);

    VkAccelerationStructureGeometryTrianglesDataKHR tri_data{};
    tri_data.sType                    = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    tri_data.vertexFormat             = VK_FORMAT_R32G32B32_SFLOAT;
    tri_data.vertexData.deviceAddress = mesh.vertex_buf.bda;
    tri_data.vertexStride             = sizeof(glm::vec3);
    tri_data.maxVertex                = static_cast<uint32_t>(vertices.size() - 1);
    tri_data.indexType                = VK_INDEX_TYPE_UINT32;
    tri_data.indexData.deviceAddress  = mesh.index_buf.bda;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType       = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geom.flags              = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.triangles = tri_data;

    VkAccelerationStructureBuildGeometryInfoKHR build_info{};
    build_info.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build_info.type          = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
    build_info.flags         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
                             | VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    build_info.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build_info.geometryCount = 1;
    build_info.pGeometries   = &geom;

    const uint32_t prim_count = static_cast<uint32_t>(indices.size() / 3);
    VkAccelerationStructureBuildSizesInfoKHR size_info{};
    size_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(
        ctx_->device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &build_info, &prim_count, &size_info);

    mesh.uncompacted_bytes = size_info.accelerationStructureSize;

    auto uncompacted_buf = core::createBuffer(
        *ctx_, size_info.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

    VkAccelerationStructureCreateInfoKHR as_ci{};
    as_ci.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    as_ci.buffer = uncompacted_buf.buffer;
    as_ci.size   = size_info.accelerationStructureSize;
    as_ci.type   = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;

    VkAccelerationStructureKHR uncompacted_as = VK_NULL_HANDLE;
    vkCreateAccelerationStructureKHR(ctx_->device(), &as_ci, nullptr, &uncompacted_as);

    auto scratch_buf = core::createBuffer(
        *ctx_, size_info.buildScratchSize + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

    build_info.dstAccelerationStructure  = uncompacted_as;
    build_info.scratchData.deviceAddress = (scratch_buf.bda + 255ULL) & ~255ULL;

    VkAccelerationStructureBuildRangeInfoKHR range_info{};
    range_info.primitiveCount = prim_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range_info;

    VkQueryPoolCreateInfo qp_ci{};
    qp_ci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    qp_ci.queryType  = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    qp_ci.queryCount = 1;
    VkQueryPool qp   = VK_NULL_HANDLE;
    vkCreateQueryPool(ctx_->device(), &qp_ci, nullptr, &qp);

    ctx_->immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdResetQueryPool(cmd, qp, 0, 1);
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_info, &p_range);

        VkMemoryBarrier2 barrier{};
        barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        barrier.srcStageMask  = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        barrier.dstStageMask  = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

        VkDependencyInfo dep{};
        dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);

        vkCmdWriteAccelerationStructuresPropertiesKHR(
            cmd, 1, &uncompacted_as,
            VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR, qp, 0);
    });

    VkDeviceSize compacted_size = 0;
    vkGetQueryPoolResults(ctx_->device(), qp, 0, 1, sizeof(VkDeviceSize), &compacted_size,
                          sizeof(VkDeviceSize), VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);
    vkDestroyQueryPool(ctx_->device(), qp, nullptr);

    if (compacted_size > 0 && compacted_size < size_info.accelerationStructureSize) {
        mesh.compacted_bytes = compacted_size;
        mesh.as_buf = core::createBuffer(
            *ctx_, compacted_size,
            VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

        VkAccelerationStructureCreateInfoKHR comp_ci{};
        comp_ci.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
        comp_ci.buffer = mesh.as_buf.buffer;
        comp_ci.size   = compacted_size;
        comp_ci.type   = VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR;
        vkCreateAccelerationStructureKHR(ctx_->device(), &comp_ci, nullptr, &mesh.handle);

        ctx_->immediateSubmit([&](VkCommandBuffer cmd) {
            VkCopyAccelerationStructureInfoKHR copy_info{};
            copy_info.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
            copy_info.src   = uncompacted_as;
            copy_info.dst   = mesh.handle;
            copy_info.mode  = VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR;
            vkCmdCopyAccelerationStructureKHR(cmd, &copy_info);
        });

        vkDestroyAccelerationStructureKHR(ctx_->device(), uncompacted_as, nullptr);
        core::destroyBuffer(*ctx_, uncompacted_buf);
    } else {
        mesh.compacted_bytes = size_info.accelerationStructureSize;
        mesh.as_buf          = uncompacted_buf;
        mesh.handle          = uncompacted_as;
    }

    core::destroyBuffer(*ctx_, scratch_buf);

    VkAccelerationStructureDeviceAddressInfoKHR addr_info{};
    addr_info.sType                 = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    addr_info.accelerationStructure = mesh.handle;
    mesh.bda = vkGetAccelerationStructureDeviceAddressKHR(ctx_->device(), &addr_info);

    const uint32_t idx = static_cast<uint32_t>(blas_list_.size());
    blas_list_.push_back(mesh);
    syncMeshTableBuffer();
    if (dummy_blas_idx_ == UINT32_MAX) {
        dummy_blas_idx_ = idx;
    }
    return idx;
}

bool BvhManager::buildTlasIntoSlot(uint32_t slot, const std::vector<TlasInstanceDesc>& instances) {
    if (slot >= kTotalTlasSlots) {
        return false;
    }
    destroyTlasSlot(slot);

    std::vector<VkAccelerationStructureInstanceKHR> vk_insts;
    vk_insts.reserve(std::max<size_t>(1, instances.size()));

    if (instances.empty()) {
        // Build a valid 1-instance masked-off (mask=0) dummy TLAS so descriptors are always valid under VVL
        if (dummy_blas_idx_ == UINT32_MAX) {
            return false;
        }
        VkAccelerationStructureInstanceKHR vi{};
        vi.transform                      = glmToVkTransform(glm::mat4(1.0f));
        vi.mask                           = 0x00; // Never intersected
        vi.accelerationStructureReference = blas_list_[dummy_blas_idx_].bda;
        vk_insts.push_back(vi);
    } else {
        for (const auto& inst : instances) {
            if (inst.blas_index >= blas_list_.size()) {
                return false;
            }
            VkAccelerationStructureInstanceKHR vi{};
            vi.transform                              = glmToVkTransform(inst.transform);
            vi.instanceCustomIndex                    = inst.custom_id & 0xFFFFFFu;
            vi.mask                                   = 0xFF;
            vi.instanceShaderBindingTableRecordOffset = 0;
            vi.flags                                  = VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR;
            vi.accelerationStructureReference         = blas_list_[inst.blas_index].bda;
            vk_insts.push_back(vi);
        }
    }

    auto& dst = tlas_slots_[slot];
    const VkDeviceSize inst_bytes = vk_insts.size() * sizeof(VkAccelerationStructureInstanceKHR);
    dst.instance_buf = core::createBuffer(
        *ctx_, inst_bytes,
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_BUILD_INPUT_READ_ONLY_BIT_KHR,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
    core::uploadToDeviceBuffer(*ctx_, vk_insts.data(), inst_bytes, dst.instance_buf);

    VkAccelerationStructureGeometryInstancesDataKHR inst_data{};
    inst_data.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;
    inst_data.arrayOfPointers    = VK_FALSE;
    inst_data.data.deviceAddress = dst.instance_buf.bda;

    VkAccelerationStructureGeometryKHR geom{};
    geom.sType              = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geom.geometryType       = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geom.flags              = VK_GEOMETRY_OPAQUE_BIT_KHR;
    geom.geometry.instances = inst_data;

    VkAccelerationStructureBuildGeometryInfoKHR build_info{};
    build_info.sType         = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build_info.type          = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    build_info.flags         = VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR;
    build_info.mode          = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build_info.geometryCount = 1;
    build_info.pGeometries   = &geom;

    const uint32_t inst_count = static_cast<uint32_t>(vk_insts.size());
    VkAccelerationStructureBuildSizesInfoKHR size_info{};
    size_info.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    vkGetAccelerationStructureBuildSizesKHR(
        ctx_->device(), VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &build_info, &inst_count, &size_info);

    dst.as_buf = core::createBuffer(
        *ctx_, size_info.accelerationStructureSize,
        VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

    VkAccelerationStructureCreateInfoKHR as_ci{};
    as_ci.sType  = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    as_ci.buffer = dst.as_buf.buffer;
    as_ci.size   = size_info.accelerationStructureSize;
    as_ci.type   = VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR;
    if (vkCreateAccelerationStructureKHR(ctx_->device(), &as_ci, nullptr, &dst.handle) != VK_SUCCESS) {
        return false;
    }

    auto scratch_buf = core::createBuffer(
        *ctx_, size_info.buildScratchSize + 256,
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

    build_info.dstAccelerationStructure  = dst.handle;
    build_info.scratchData.deviceAddress = (scratch_buf.bda + 255ULL) & ~255ULL;

    VkAccelerationStructureBuildRangeInfoKHR range_info{};
    range_info.primitiveCount = inst_count;
    const VkAccelerationStructureBuildRangeInfoKHR* p_range = &range_info;

    const bool ok = ctx_->immediateSubmit([&](VkCommandBuffer cmd) {
        vkCmdBuildAccelerationStructuresKHR(cmd, 1, &build_info, &p_range);

        VkMemoryBarrier2 barrier{};
        barrier.sType         = VK_STRUCTURE_TYPE_MEMORY_BARRIER_2;
        barrier.srcStageMask  = VK_PIPELINE_STAGE_2_ACCELERATION_STRUCTURE_BUILD_BIT_KHR;
        barrier.srcAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_WRITE_BIT_KHR;
        barrier.dstStageMask  = VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT;
        barrier.dstAccessMask = VK_ACCESS_2_ACCELERATION_STRUCTURE_READ_BIT_KHR;

        VkDependencyInfo dep{};
        dep.sType              = VK_STRUCTURE_TYPE_DEPENDENCY_INFO;
        dep.memoryBarrierCount = 1;
        dep.pMemoryBarriers    = &barrier;
        vkCmdPipelineBarrier2(cmd, &dep);
    });

    core::destroyBuffer(*ctx_, scratch_buf);

    if (ok) {
        VkAccelerationStructureDeviceAddressInfoKHR addr_info{};
        addr_info.sType                 = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
        addr_info.accelerationStructure = dst.handle;
        dst.bda = vkGetAccelerationStructureDeviceAddressKHR(ctx_->device(), &addr_info);
    }
    return ok;
}

bool BvhManager::buildTlas(const std::vector<TlasInstanceDesc>& instances) {
    has_static_instances_ = !instances.empty();
    return buildTlasIntoSlot(0, instances);
}

bool BvhManager::buildMovingTlasGroups(const std::vector<MovingGroupInput>& groups,
                                       const glm::dvec3& observer_world_pos,
                                       std::vector<physics::MovingTlasGroup>& out_gpu_groups) {
    out_gpu_groups.clear();
    const uint32_t count = std::min<uint32_t>(static_cast<uint32_t>(groups.size()),
                                              physics::kMaxMovingTlasGroups);

    for (uint32_t g = 0; g < count; ++g) {
        const auto& src  = groups[g];
        const uint32_t slot = 1u + g;
        if (!buildTlasIntoSlot(slot, src.instances_in_obj_frame)) {
            return false;
        }

        const auto rs = physics::stateFromBeta(src.beta_obj);
        const glm::dvec3 rel_x0 = physics::floatingOriginShift(src.x_obj0_world, observer_world_pos);
        const glm::dvec3 vh = glm::normalize(src.v_obj_hat);

        physics::MovingTlasGroup gpu{};
        gpu.x_obj0[0]       = static_cast<float>(rel_x0.x);
        gpu.x_obj0[1]       = static_cast<float>(rel_x0.y);
        gpu.x_obj0[2]       = static_cast<float>(rel_x0.z);
        gpu.beta_obj        = static_cast<float>(rs.beta);
        gpu.v_obj_hat[0]    = static_cast<float>(vh.x);
        gpu.v_obj_hat[1]    = static_cast<float>(vh.y);
        gpu.v_obj_hat[2]    = static_cast<float>(vh.z);
        gpu.gamma_obj       = static_cast<float>(rs.gamma);
        gpu.bound_center[0] = src.bound_center_obj.x;
        gpu.bound_center[1] = src.bound_center_obj.y;
        gpu.bound_center[2] = src.bound_center_obj.z;
        gpu.bound_radius    = src.bound_radius_obj;
        gpu.tlas_slot       = slot;
        gpu.custom_id_base  = src.custom_id_base;
        gpu.one_minus_beta  = static_cast<float>(rs.one_minus_beta);
        gpu.pad0            = 0;
        out_gpu_groups.push_back(gpu);
    }

    for (uint32_t s = 1u + count; s < kTotalTlasSlots; ++s) {
        destroyTlasSlot(s);
    }
    return true;
}

std::array<VkAccelerationStructureKHR, BvhManager::kTotalTlasSlots> BvhManager::tlasArray() const noexcept {
    std::array<VkAccelerationStructureKHR, kTotalTlasSlots> arr{};
    const VkAccelerationStructureKHR fallback = tlas_slots_[0].handle;
    for (uint32_t i = 0; i < kTotalTlasSlots; ++i) {
        arr[i] = (tlas_slots_[i].handle != VK_NULL_HANDLE) ? tlas_slots_[i].handle : fallback;
    }
    return arr;
}

} // namespace relsim::render
