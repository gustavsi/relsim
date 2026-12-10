#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <volk.h>

namespace relsim::core {

class VulkanContext;

struct PassTiming {
    std::string name;
    double      milliseconds = 0.0;
};

class TimestampProfiler {
public:
    TimestampProfiler() = default;
    ~TimestampProfiler();

    bool init(const VulkanContext& ctx, uint32_t max_passes = 32);
    void shutdown();

    void reset(VkCommandBuffer cmd);
    uint32_t beginPass(VkCommandBuffer cmd, std::string name);
    void endPass(VkCommandBuffer cmd, uint32_t pass_index);

    [[nodiscard]] std::vector<PassTiming> resolve() const;

private:
    VkDevice                 device_              = VK_NULL_HANDLE;
    VkQueryPool              pool_                = VK_NULL_HANDLE;
    uint32_t                 max_passes_          = 0;
    float                    timestamp_period_ns_ = 1.0f;
    std::vector<std::string> pass_names_;
};

} // namespace relsim::core
