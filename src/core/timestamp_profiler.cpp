#include "core/timestamp_profiler.hpp"
#include "core/vk_context.hpp"

#include <cstdio>

namespace relsim::core {

TimestampProfiler::~TimestampProfiler() {
    shutdown();
}

bool TimestampProfiler::init(const VulkanContext& ctx, uint32_t max_passes) {
    device_              = ctx.device();
    max_passes_          = max_passes;
    timestamp_period_ns_ = ctx.limits().timestamp_period_ns;

    VkQueryPoolCreateInfo ci{};
    ci.sType      = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    ci.queryType  = VK_QUERY_TYPE_TIMESTAMP;
    ci.queryCount = max_passes * 2;

    if (vkCreateQueryPool(device_, &ci, nullptr, &pool_) != VK_SUCCESS) {
        std::fprintf(stderr, "[profiler] Failed to create timestamp query pool\n");
        return false;
    }
    return true;
}

void TimestampProfiler::shutdown() {
    if (pool_ != VK_NULL_HANDLE && device_ != VK_NULL_HANDLE) {
        vkDestroyQueryPool(device_, pool_, nullptr);
        pool_ = VK_NULL_HANDLE;
    }
    pass_names_.clear();
}

void TimestampProfiler::reset(VkCommandBuffer cmd) {
    pass_names_.clear();
    vkCmdResetQueryPool(cmd, pool_, 0, max_passes_ * 2);
}

uint32_t TimestampProfiler::beginPass(VkCommandBuffer cmd, std::string name) {
    const uint32_t idx = static_cast<uint32_t>(pass_names_.size());
    pass_names_.push_back(std::move(name));
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, pool_, idx * 2);
    return idx;
}

void TimestampProfiler::endPass(VkCommandBuffer cmd, uint32_t pass_index) {
    vkCmdWriteTimestamp2(cmd, VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, pool_, pass_index * 2 + 1);
}

std::vector<PassTiming> TimestampProfiler::resolve() const {
    std::vector<PassTiming> results;
    if (pass_names_.empty() || pool_ == VK_NULL_HANDLE) {
        return results;
    }

    const uint32_t query_count = static_cast<uint32_t>(pass_names_.size() * 2);
    std::vector<uint64_t> raw(query_count, 0);

    const VkResult res = vkGetQueryPoolResults(
        device_, pool_, 0, query_count,
        raw.size() * sizeof(uint64_t), raw.data(), sizeof(uint64_t),
        VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT);

    if (res != VK_SUCCESS) {
        return results;
    }

    results.reserve(pass_names_.size());
    for (size_t i = 0; i < pass_names_.size(); ++i) {
        const uint64_t t0    = raw[i * 2];
        const uint64_t t1    = raw[i * 2 + 1];
        const double   dt_ns = static_cast<double>(t1 >= t0 ? (t1 - t0) : 0ULL) * static_cast<double>(timestamp_period_ns_);
        results.push_back(PassTiming{
            .name         = pass_names_[i],
            .milliseconds = dt_ns * 1e-6,
        });
    }
    return results;
}

} // namespace relsim::core
