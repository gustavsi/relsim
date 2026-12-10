#include "core/vk_context.hpp"

#include <cstdio>
#include <cstring>
#include <functional>

#include <VkBootstrap.h>

namespace relsim::core {

VulkanContext::~VulkanContext() {
    shutdown();
}

VKAPI_ATTR VkBool32 VKAPI_CALL VulkanContext::debugCallback(
    VkDebugUtilsMessageSeverityFlagBitsEXT      severity,
    VkDebugUtilsMessageTypeFlagsEXT             /*type*/,
    const VkDebugUtilsMessengerCallbackDataEXT* callback_data,
    void*                                       user_data) {
    auto* self = static_cast<VulkanContext*>(user_data);
    const char* msg = (callback_data && callback_data->pMessage) ? callback_data->pMessage : "<null>";

    if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT) {
        if (self) {
            self->vvl_error_count_.fetch_add(1);
            std::lock_guard lock(self->vvl_mutex_);
            self->vvl_messages_.emplace_back(std::string("[VVL ERROR] ") + msg);
        }
        std::fprintf(stderr, "[VVL ERROR] %s\n", msg);
    } else if (severity & VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT) {
        if (self) {
            self->vvl_warning_count_.fetch_add(1);
            std::lock_guard lock(self->vvl_mutex_);
            self->vvl_messages_.emplace_back(std::string("[VVL WARN] ") + msg);
        }
        std::fprintf(stderr, "[VVL WARN] %s\n", msg);
    }
    return VK_FALSE;
}

std::vector<std::string> VulkanContext::validationMessages() const {
    std::lock_guard lock(vvl_mutex_);
    return vvl_messages_;
}

void VulkanContext::resetValidationCounters() {
    vvl_error_count_.store(0);
    vvl_warning_count_.store(0);
    std::lock_guard lock(vvl_mutex_);
    vvl_messages_.clear();
}

bool VulkanContext::init(const VulkanContextConfig& cfg) {
    headless_ = cfg.enable_headless;

    if (volkInitialize() != VK_SUCCESS) {
        std::fprintf(stderr, "[vk_context] Failed to initialize volk Vulkan loader\n");
        return false;
    }

    auto sys_info_ret = vkb::SystemInfo::get_system_info();
    const bool has_colorspace_ext = sys_info_ret && sys_info_ret->is_extension_available(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);

    vkb::InstanceBuilder inst_builder;
    inst_builder
        .set_app_name(cfg.app_name.c_str())
        .set_engine_name("relsim-vk14")
        .require_api_version(1, 4, 0);

    if (cfg.enable_headless) {
        // Strictly ZERO WSI extensions in headless verification mode
        inst_builder.set_headless(true);
    } else {
        for (const char* ext : cfg.wsi_instance_extensions) {
            inst_builder.enable_extension(ext);
        }
        if (has_colorspace_ext) {
            inst_builder.enable_extension(VK_EXT_SWAPCHAIN_COLOR_SPACE_EXTENSION_NAME);
            limits_.colorspace_supported = true;
        }
    }

    if (cfg.enable_validation) {
        inst_builder
            .request_validation_layers(true)
            .add_debug_messenger_severity(
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_WARNING_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_SEVERITY_ERROR_BIT_EXT)
            .add_debug_messenger_type(
                VK_DEBUG_UTILS_MESSAGE_TYPE_GENERAL_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_VALIDATION_BIT_EXT |
                VK_DEBUG_UTILS_MESSAGE_TYPE_PERFORMANCE_BIT_EXT)
            .set_debug_callback(&VulkanContext::debugCallback)
            .set_debug_callback_user_data_pointer(this);

        if (cfg.enable_sync_validation) {
            inst_builder.add_validation_feature_enable(
                VK_VALIDATION_FEATURE_ENABLE_SYNCHRONIZATION_VALIDATION_EXT);
        }
    }

    auto inst_ret = inst_builder.build();
    if (!inst_ret) {
        std::fprintf(stderr, "[vk_context] Failed to create Vulkan 1.4 instance: %s\n",
                     inst_ret.error().message().c_str());
        return false;
    }
    vkb::Instance vkb_inst = inst_ret.value();
    instance_        = vkb_inst.instance;
    debug_messenger_ = vkb_inst.debug_messenger;

    volkLoadInstance(instance_);

    if (!cfg.enable_headless) {
        if (!cfg.create_surface_fn) {
            std::fprintf(stderr, "[vk_context] Interactive mode requires create_surface_fn\n");
            return false;
        }
        surface_ = cfg.create_surface_fn(instance_);
        if (surface_ == VK_NULL_HANDLE) {
            std::fprintf(stderr, "[vk_context] Failed to create Vulkan WSI surface\n");
            return false;
        }
    }

    VkPhysicalDeviceFeatures req_features10{};
    req_features10.shaderFloat64     = VK_TRUE;
    req_features10.shaderInt64       = VK_TRUE;
    req_features10.shaderInt16       = VK_TRUE;
    req_features10.samplerAnisotropy = VK_TRUE;

    VkPhysicalDeviceVulkan12Features req_features12{};
    req_features12.sType               = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES;
    req_features12.shaderFloat16       = VK_TRUE;
    req_features12.bufferDeviceAddress = VK_TRUE;
    req_features12.scalarBlockLayout   = VK_TRUE;
    req_features12.timelineSemaphore   = VK_TRUE;
    req_features12.descriptorIndexing  = VK_TRUE;
    req_features12.runtimeDescriptorArray                     = VK_TRUE;
    req_features12.shaderStorageBufferArrayNonUniformIndexing = VK_TRUE;
    req_features12.shaderSampledImageArrayNonUniformIndexing  = VK_TRUE;

    VkPhysicalDeviceVulkan13Features req_features13{};
    req_features13.sType                = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_FEATURES;
    req_features13.synchronization2     = VK_TRUE;
    req_features13.dynamicRendering     = VK_TRUE;
    req_features13.subgroupSizeControl  = VK_TRUE;
    req_features13.computeFullSubgroups = VK_TRUE;

    VkPhysicalDeviceVulkan14Features req_features14{};
    req_features14.sType                     = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_4_FEATURES;
    req_features14.pushDescriptor            = VK_TRUE;
    req_features14.dynamicRenderingLocalRead = VK_TRUE;

    VkPhysicalDeviceAccelerationStructureFeaturesKHR req_as{};
    req_as.sType                 = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_ACCELERATION_STRUCTURE_FEATURES_KHR;
    req_as.accelerationStructure = VK_TRUE;

    VkPhysicalDeviceRayQueryFeaturesKHR req_rq{};
    req_rq.sType    = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_RAY_QUERY_FEATURES_KHR;
    req_rq.rayQuery = VK_TRUE;

    vkb::PhysicalDeviceSelector selector(vkb_inst);
    selector
        .set_minimum_version(1, 4)
        .set_required_features(req_features10)
        .set_required_features_12(req_features12)
        .set_required_features_13(req_features13)
        .set_required_features_14(req_features14)
        .add_required_extension(VK_KHR_ACCELERATION_STRUCTURE_EXTENSION_NAME)
        .add_required_extension(VK_KHR_RAY_QUERY_EXTENSION_NAME)
        .add_required_extension(VK_KHR_DEFERRED_HOST_OPERATIONS_EXTENSION_NAME)
        .add_required_extension_features(req_as)
        .add_required_extension_features(req_rq);

    if (!cfg.enable_headless) {
        selector.set_surface(surface_);
        selector.add_required_extension(VK_KHR_SWAPCHAIN_EXTENSION_NAME);
    }
    if (cfg.prefer_discrete_gpu) {
        selector.prefer_gpu_device_type(vkb::PreferredDeviceType::discrete);
    }

    auto phys_ret = selector.select();
    if (!phys_ret) {
        std::fprintf(stderr, "[vk_context] Failed to select Vulkan 1.4 physical device: %s\n",
                     phys_ret.error().message().c_str());
        return false;
    }
    vkb::PhysicalDevice vkb_phys = phys_ret.value();
    physical_device_ = vkb_phys.physical_device;

    // Enable optional WSI HDR extensions if supported by RADV
    if (!cfg.enable_headless) {
        if (vkb_phys.enable_extension_if_present(VK_EXT_HDR_METADATA_EXTENSION_NAME)) {
            limits_.hdr_metadata_supported = true;
        }
#ifdef VK_AMD_ANTI_LAG_EXTENSION_NAME
        if (vkb_phys.enable_extension_if_present(VK_AMD_ANTI_LAG_EXTENSION_NAME)) {
            limits_.anti_lag_supported = true;
        }
#endif
    }

    VkPhysicalDeviceVulkan12Properties props12{};
    props12.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES;

    VkPhysicalDeviceVulkan13Properties props13{};
    props13.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES;
    props13.pNext = &props12;

    VkPhysicalDeviceProperties2 props2{};
    props2.sType = VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_PROPERTIES_2;
    props2.pNext = &props13;
    vkGetPhysicalDeviceProperties2(physical_device_, &props2);

    limits_.device_name             = props2.properties.deviceName;
    limits_.driver_info             = props12.driverInfo;
    limits_.api_version_major       = VK_API_VERSION_MAJOR(props2.properties.apiVersion);
    limits_.api_version_minor       = VK_API_VERSION_MINOR(props2.properties.apiVersion);
    limits_.api_version_patch       = VK_API_VERSION_PATCH(props2.properties.apiVersion);
    limits_.max_push_constants_size = props2.properties.limits.maxPushConstantsSize;
    limits_.min_subgroup_size       = props13.minSubgroupSize;
    limits_.max_subgroup_size       = props13.maxSubgroupSize;
    limits_.timestamp_period_ns     = props2.properties.limits.timestampPeriod;
    limits_.shader_float64          = true;
    limits_.shader_int64            = true;
    limits_.preserve_nan_inf_f32    = (props12.shaderSignedZeroInfNanPreserveFloat32 == VK_TRUE);
    limits_.ray_query_supported     = true;
    limits_.accel_struct_supported  = true;

    if (limits_.max_push_constants_size < 256) {
        std::fprintf(stderr, "[vk_context] Device maxPushConstantsSize (%u) < 256 B required by Vulkan 1.4\n",
                     limits_.max_push_constants_size);
        return false;
    }

    vkb::DeviceBuilder dev_builder(vkb_phys);
    auto dev_ret = dev_builder.build();
    if (!dev_ret) {
        std::fprintf(stderr, "[vk_context] Failed to create logical Vulkan 1.4 device: %s\n",
                     dev_ret.error().message().c_str());
        return false;
    }
    vkb::Device vkb_dev = dev_ret.value();
    device_ = vkb_dev.device;

    volkLoadDevice(device_);

    auto q_ret  = vkb_dev.get_queue(vkb::QueueType::graphics);
    auto qf_ret = vkb_dev.get_queue_index(vkb::QueueType::graphics);
    if (!q_ret || !qf_ret) {
        q_ret  = vkb_dev.get_queue(vkb::QueueType::compute);
        qf_ret = vkb_dev.get_queue_index(vkb::QueueType::compute);
    }
    if (!q_ret || !qf_ret) {
        std::fprintf(stderr, "[vk_context] Failed to obtain compute-capable queue\n");
        return false;
    }
    compute_queue_        = q_ret.value();
    compute_queue_family_ = qf_ret.value();

    if (!cfg.enable_headless) {
        auto pq_ret  = vkb_dev.get_queue(vkb::QueueType::present);
        auto pqf_ret = vkb_dev.get_queue_index(vkb::QueueType::present);
        present_queue_        = pq_ret ? pq_ret.value() : compute_queue_;
        present_queue_family_ = pqf_ret ? pqf_ret.value() : compute_queue_family_;
    }

    VkCommandPoolCreateInfo pool_ci{};
    pool_ci.sType            = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
    pool_ci.flags            = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT;
    pool_ci.queueFamilyIndex = compute_queue_family_;
    if (vkCreateCommandPool(device_, &pool_ci, nullptr, &cmd_pool_) != VK_SUCCESS) {
        std::fprintf(stderr, "[vk_context] Failed to create command pool\n");
        return false;
    }

    VmaVulkanFunctions vma_funcs{};
    vma_funcs.vkGetInstanceProcAddr                   = vkGetInstanceProcAddr;
    vma_funcs.vkGetDeviceProcAddr                     = vkGetDeviceProcAddr;
    vma_funcs.vkGetPhysicalDeviceProperties           = vkGetPhysicalDeviceProperties;
    vma_funcs.vkGetPhysicalDeviceMemoryProperties     = vkGetPhysicalDeviceMemoryProperties;
    vma_funcs.vkAllocateMemory                        = vkAllocateMemory;
    vma_funcs.vkFreeMemory                            = vkFreeMemory;
    vma_funcs.vkMapMemory                             = vkMapMemory;
    vma_funcs.vkUnmapMemory                           = vkUnmapMemory;
    vma_funcs.vkFlushMappedMemoryRanges               = vkFlushMappedMemoryRanges;
    vma_funcs.vkInvalidateMappedMemoryRanges          = vkInvalidateMappedMemoryRanges;
    vma_funcs.vkBindBufferMemory                      = vkBindBufferMemory;
    vma_funcs.vkBindImageMemory                       = vkBindImageMemory;
    vma_funcs.vkGetBufferMemoryRequirements           = vkGetBufferMemoryRequirements;
    vma_funcs.vkGetImageMemoryRequirements            = vkGetImageMemoryRequirements;
    vma_funcs.vkCreateBuffer                          = vkCreateBuffer;
    vma_funcs.vkDestroyBuffer                         = vkDestroyBuffer;
    vma_funcs.vkCreateImage                           = vkCreateImage;
    vma_funcs.vkDestroyImage                          = vkDestroyImage;
    vma_funcs.vkCmdCopyBuffer                         = vkCmdCopyBuffer;
    vma_funcs.vkGetBufferMemoryRequirements2KHR       = vkGetBufferMemoryRequirements2;
    vma_funcs.vkGetImageMemoryRequirements2KHR        = vkGetImageMemoryRequirements2;
    vma_funcs.vkBindBufferMemory2KHR                  = vkBindBufferMemory2;
    vma_funcs.vkBindImageMemory2KHR                   = vkBindImageMemory2;
    vma_funcs.vkGetPhysicalDeviceMemoryProperties2KHR = vkGetPhysicalDeviceMemoryProperties2;
    vma_funcs.vkGetPhysicalDeviceProperties2KHR       = vkGetPhysicalDeviceProperties2;
    vma_funcs.vkGetDeviceBufferMemoryRequirements     = vkGetDeviceBufferMemoryRequirements;
    vma_funcs.vkGetDeviceImageMemoryRequirements      = vkGetDeviceImageMemoryRequirements;

    VmaAllocatorCreateInfo alloc_ci{};
    alloc_ci.flags            = VMA_ALLOCATOR_CREATE_BUFFER_DEVICE_ADDRESS_BIT;
    alloc_ci.vulkanApiVersion = VK_API_VERSION_1_4;
    alloc_ci.physicalDevice   = physical_device_;
    alloc_ci.device           = device_;
    alloc_ci.instance         = instance_;
    alloc_ci.pVulkanFunctions = &vma_funcs;

    if (vmaCreateAllocator(&alloc_ci, &allocator_) != VK_SUCCESS) {
        std::fprintf(stderr, "[vk_context] Failed to create VMA allocator\n");
        return false;
    }

    std::fprintf(stdout,
                 "[vk_context] Initialized %s (%s) | Vulkan %u.%u.%u | Mode: %s | Wave: %u..%u | PushConst: %u B | NaN/InfPreserve: %s\n",
                 limits_.device_name.c_str(),
                 limits_.driver_info.c_str(),
                 limits_.api_version_major,
                 limits_.api_version_minor,
                 limits_.api_version_patch,
                 headless_ ? "HEADLESS (zero WSI)" : "INTERACTIVE (WSI/HDR)",
                 limits_.min_subgroup_size,
                 limits_.max_subgroup_size,
                 limits_.max_push_constants_size,
                 limits_.preserve_nan_inf_f32 ? "YES" : "NO");
    return true;
}

void VulkanContext::shutdown() {
    if (device_ != VK_NULL_HANDLE) {
        vkDeviceWaitIdle(device_);
    }
    if (allocator_ != VK_NULL_HANDLE) {
        vmaDestroyAllocator(allocator_);
        allocator_ = VK_NULL_HANDLE;
    }
    if (cmd_pool_ != VK_NULL_HANDLE) {
        vkDestroyCommandPool(device_, cmd_pool_, nullptr);
        cmd_pool_ = VK_NULL_HANDLE;
    }
    if (device_ != VK_NULL_HANDLE) {
        vkDestroyDevice(device_, nullptr);
        device_ = VK_NULL_HANDLE;
    }
    if (surface_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        vkDestroySurfaceKHR(instance_, surface_, nullptr);
        surface_ = VK_NULL_HANDLE;
    }
    if (debug_messenger_ != VK_NULL_HANDLE && instance_ != VK_NULL_HANDLE) {
        vkDestroyDebugUtilsMessengerEXT(instance_, debug_messenger_, nullptr);
        debug_messenger_ = VK_NULL_HANDLE;
    }
    if (instance_ != VK_NULL_HANDLE) {
        vkDestroyInstance(instance_, nullptr);
        instance_ = VK_NULL_HANDLE;
    }
}

bool VulkanContext::immediateSubmit(const std::function<void(VkCommandBuffer)>& record_fn) const {
    VkCommandBufferAllocateInfo alloc_info{};
    alloc_info.sType              = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
    alloc_info.commandPool        = cmd_pool_;
    alloc_info.level              = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
    alloc_info.commandBufferCount = 1;

    VkCommandBuffer cmd = VK_NULL_HANDLE;
    if (vkAllocateCommandBuffers(device_, &alloc_info, &cmd) != VK_SUCCESS) {
        return false;
    }

    VkCommandBufferBeginInfo begin_info{};
    begin_info.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
    begin_info.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
    vkBeginCommandBuffer(cmd, &begin_info);

    record_fn(cmd);

    vkEndCommandBuffer(cmd);

    VkFenceCreateInfo fence_ci{};
    fence_ci.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO;
    VkFence fence  = VK_NULL_HANDLE;
    vkCreateFence(device_, &fence_ci, nullptr, &fence);

    VkCommandBufferSubmitInfo cmd_info{};
    cmd_info.sType         = VK_STRUCTURE_TYPE_COMMAND_BUFFER_SUBMIT_INFO;
    cmd_info.commandBuffer = cmd;

    VkSubmitInfo2 submit_info{};
    submit_info.sType                  = VK_STRUCTURE_TYPE_SUBMIT_INFO_2;
    submit_info.commandBufferInfoCount = 1;
    submit_info.pCommandBufferInfos    = &cmd_info;

    const VkResult res = vkQueueSubmit2(compute_queue_, 1, &submit_info, fence);
    if (res == VK_SUCCESS) {
        vkWaitForFences(device_, 1, &fence, VK_TRUE, UINT64_MAX);
    }

    vkDestroyFence(device_, fence, nullptr);
    vkFreeCommandBuffers(device_, cmd_pool_, 1, &cmd);
    return res == VK_SUCCESS;
}

} // namespace relsim::core
