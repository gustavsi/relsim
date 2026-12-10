#pragma once

#include <atomic>
#include <cstdint>
#include <functional>
#include <mutex>
#include <string>
#include <vector>

#include <volk.h>
#include <vk_mem_alloc.h>

namespace relsim::core {

struct VulkanContextConfig {
    bool        enable_headless        = true;  // Zero WSI extensions when true
    bool        enable_validation      = true;  // VK_LAYER_KHRONOS_validation
    bool        enable_sync_validation = true;  // VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT
    bool        prefer_discrete_gpu    = true;  // Prefer AMD RX 9060 XT (RADV GFX1200)
    std::string app_name               = "relsim";

    // Interactive WSI mode only (strictly ignored when enable_headless == true)
    std::vector<const char*>                  wsi_instance_extensions;
    std::function<VkSurfaceKHR(VkInstance)>   create_surface_fn;
};

struct DeviceLimitsSummary {
    std::string device_name;
    std::string driver_info;
    uint32_t    api_version_major       = 0;
    uint32_t    api_version_minor       = 0;
    uint32_t    api_version_patch       = 0;
    uint32_t    max_push_constants_size = 0;
    uint32_t    min_subgroup_size       = 0;
    uint32_t    max_subgroup_size       = 0;
    float       timestamp_period_ns     = 0.0f;
    bool        shader_float64          = false;
    bool        shader_int64            = false;
    bool        preserve_nan_inf_f32    = false;
    bool        ray_query_supported     = false;
    bool        accel_struct_supported  = false;
    bool        hdr_metadata_supported  = false;
    bool        colorspace_supported    = false;
    bool        anti_lag_supported      = false;
};

class VulkanContext {
public:
    VulkanContext() = default;
    ~VulkanContext();

    VulkanContext(const VulkanContext&)            = delete;
    VulkanContext& operator=(const VulkanContext&) = delete;

    bool init(const VulkanContextConfig& cfg);
    void shutdown();

    bool immediateSubmit(const std::function<void(VkCommandBuffer)>& record_fn) const;

    [[nodiscard]] VkInstance       instance() const noexcept { return instance_; }
    [[nodiscard]] VkSurfaceKHR     surface() const noexcept { return surface_; }
    [[nodiscard]] VkPhysicalDevice physicalDevice() const noexcept { return physical_device_; }
    [[nodiscard]] VkDevice         device() const noexcept { return device_; }
    [[nodiscard]] VkQueue          computeQueue() const noexcept { return compute_queue_; }
    [[nodiscard]] uint32_t         computeQueueFamily() const noexcept { return compute_queue_family_; }
    [[nodiscard]] VkQueue          presentQueue() const noexcept { return present_queue_; }
    [[nodiscard]] uint32_t         presentQueueFamily() const noexcept { return present_queue_family_; }
    [[nodiscard]] VmaAllocator     allocator() const noexcept { return allocator_; }
    [[nodiscard]] bool             isHeadless() const noexcept { return headless_; }
    [[nodiscard]] const DeviceLimitsSummary& limits() const noexcept { return limits_; }

    [[nodiscard]] uint32_t validationErrorCount() const noexcept { return vvl_error_count_.load(); }
    [[nodiscard]] uint32_t validationWarningCount() const noexcept { return vvl_warning_count_.load(); }
    [[nodiscard]] std::vector<std::string> validationMessages() const;
    void resetValidationCounters();

private:
    static VKAPI_ATTR VkBool32 VKAPI_CALL debugCallback(
        VkDebugUtilsMessageSeverityFlagBitsEXT      severity,
        VkDebugUtilsMessageTypeFlagsEXT             type,
        const VkDebugUtilsMessengerCallbackDataEXT* callback_data,
        void*                                       user_data);

    bool                     headless_             = true;
    VkInstance               instance_             = VK_NULL_HANDLE;
    VkSurfaceKHR             surface_              = VK_NULL_HANDLE;
    VkDebugUtilsMessengerEXT debug_messenger_      = VK_NULL_HANDLE;
    VkPhysicalDevice         physical_device_      = VK_NULL_HANDLE;
    VkDevice                 device_               = VK_NULL_HANDLE;
    VkQueue                  compute_queue_        = VK_NULL_HANDLE;
    uint32_t                 compute_queue_family_ = 0;
    VkQueue                  present_queue_        = VK_NULL_HANDLE;
    uint32_t                 present_queue_family_ = 0;
    VkCommandPool            cmd_pool_             = VK_NULL_HANDLE;
    VmaAllocator             allocator_            = VK_NULL_HANDLE;
    DeviceLimitsSummary      limits_{};

    std::atomic<uint32_t>    vvl_error_count_{0};
    std::atomic<uint32_t>    vvl_warning_count_{0};
    mutable std::mutex       vvl_mutex_;
    std::vector<std::string> vvl_messages_;
};

} // namespace relsim::core
