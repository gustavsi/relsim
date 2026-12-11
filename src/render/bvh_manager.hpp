#pragma once

#include <array>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>
#include <volk.h>

#include "core/vma_allocator.hpp"
#include "physics/relativity_fp64.hpp"

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

struct BlasMesh {
    core::AllocatedBuffer      vertex_buf;
    core::AllocatedBuffer      index_buf;
    core::AllocatedBuffer      as_buf;
    VkAccelerationStructureKHR handle            = VK_NULL_HANDLE;
    VkDeviceAddress            bda               = 0;
    uint64_t                   uncompacted_bytes = 0;
    uint64_t                   compacted_bytes   = 0;
};

struct TlasInstanceDesc {
    glm::mat4 transform{1.0f};
    uint32_t  custom_id  = 0;
    uint32_t  blas_index = 0;
};

struct MovingGroupInput {
    glm::dvec3                    x_obj0_world{0.0, 0.0, 0.0};
    glm::dvec3                    v_obj_hat{1.0, 0.0, 0.0};
    double                        beta_obj = 0.0;
    glm::vec3                     bound_center_obj{0.0f, 0.0f, 0.0f};
    float                         bound_radius_obj = 10.0f;
    uint32_t                      custom_id_base   = 0;
    std::vector<TlasInstanceDesc> instances_in_obj_frame;
};

struct MeshGeomEntry {
    uint64_t vert_bda = 0;
    uint64_t idx_bda  = 0;
};
static_assert(sizeof(MeshGeomEntry) == 16);

class BvhManager {
public:
    static constexpr uint32_t kTotalTlasSlots = 1 + physics::kMaxMovingTlasGroups; // 9

    BvhManager() = default;
    ~BvhManager();

    bool init(const core::VulkanContext& ctx);
    void shutdown();

    // Build and compact arbitrary indexed triangle BLAS strictly on the GPU (zero host AS commands)
    uint32_t buildMeshBlas(const std::vector<glm::vec3>& vertices,
                           const std::vector<uint32_t>& indices);
    uint32_t buildCubeBlas(float half_extent = 0.5f);

    // Build static TLAS (slot 0, S_world beta_obj = 0); guarantees a valid handle even if empty
    bool buildTlas(const std::vector<TlasInstanceDesc>& instances);

    // Build up to 8 moving kinematic TLAS groups (slots 1..8) in their rest frames S_obj
    bool buildMovingTlasGroups(const std::vector<MovingGroupInput>& groups,
                               const glm::dvec3& observer_world_pos,
                               std::vector<physics::MovingTlasGroup>& out_gpu_groups);

    [[nodiscard]] VkAccelerationStructureKHR tlas() const noexcept { return tlas_slots_[0].handle; }
    [[nodiscard]] bool hasTlas() const noexcept { return has_static_instances_; }
    [[nodiscard]] std::array<VkAccelerationStructureKHR, kTotalTlasSlots> tlasArray() const noexcept;
    [[nodiscard]] const std::vector<BlasMesh>& blasList() const noexcept { return blas_list_; }
    [[nodiscard]] uint64_t meshTableBda() const noexcept { return mesh_table_buf_.bda; }

private:
    struct TlasSlot {
        core::AllocatedBuffer      instance_buf;
        core::AllocatedBuffer      as_buf;
        VkAccelerationStructureKHR handle = VK_NULL_HANDLE;
        VkDeviceAddress            bda    = 0;
    };

    bool buildTlasIntoSlot(uint32_t slot, const std::vector<TlasInstanceDesc>& instances);
    void destroyTlasSlot(uint32_t slot);
    void syncMeshTableBuffer();

    const core::VulkanContext*            ctx_ = nullptr;
    std::vector<BlasMesh>                 blas_list_;
    core::AllocatedBuffer                 mesh_table_buf_;
    std::array<TlasSlot, kTotalTlasSlots> tlas_slots_{};
    bool                              has_static_instances_ = false;
    uint32_t                          dummy_blas_idx_       = UINT32_MAX;
};

} // namespace relsim::render
