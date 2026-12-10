#pragma once

#include <cstdint>
#include <string>

#include <volk.h>

#include "core/vma_allocator.hpp"

namespace relsim::core {
class VulkanContext;
class TimestampProfiler;
}

namespace relsim::render {

enum class ColorPipelineMode : uint32_t {
    AcesRgcExpandedCyan_AgX = 0, // ACES RGC (l_cyan = 1.400) + AgX
    Aces2_HellwigJMh        = 1, // ACES 2.0 Output Transform (auto-disables standalone RGC)
};

enum class OutputEncoding : uint32_t {
    Srgb           = 0,
    Hdr10PQ_Rec2020 = 1,
    ExtendedLinear = 2,
};

struct ExposureStateGPU {
    float    exposure_scale;
    float    avg_ev;
    float    low_ev;
    float    high_ev;
    uint32_t nonblack_pixels;
    uint32_t total_pixels;
    uint32_t pad0;
    uint32_t pad1;
};
static_assert(sizeof(ExposureStateGPU) == 32);

struct PostHdrSettings {
    uint32_t          width              = 1280;
    uint32_t          height             = 720;
    float             manual_exposure    = 0.0f;  // > 0 overrides 64-stop auto-exposure
    float             adapt_alpha        = 1.0f;  // 1.0 = instant (--verify)
    float             bloom_strength     = 0.08f;
    float             peak_nits          = 100.0f;
    ColorPipelineMode color_mode         = ColorPipelineMode::AcesRgcExpandedCyan_AgX;
    OutputEncoding    output_encoding    = OutputEncoding::Srgb;
    bool              enable_bloom       = true;
    float             max_exposure_scale = 0.0f;  // > 0 caps human-eye dark-adaptation pupil ceiling
};

struct FftIntegrityReport {
    double   impulse_energy_r     = 0.0;
    double   impulse_energy_g     = 0.0;
    double   impulse_energy_b     = 0.0;
    double   max_energy_err_pct   = 100.0;
    uint64_t nan_injection_nans   = 0;
    uint64_t nan_injection_infs   = 0;
    bool     aces2_finite_ok      = false;
    bool     passed               = false;
};

class PostHdrPass {
public:
    static constexpr uint32_t kFftW = 1024;
    static constexpr uint32_t kFftH = 512;

    PostHdrPass() = default;
    ~PostHdrPass();

    bool init(const core::VulkanContext& ctx, const std::string& shader_dir);
    void shutdown();

    // Record EV histogram -> FFT diffraction bloom -> ACES RGC+AgX / ACES 2.0 color pipeline
    void dispatch(VkCommandBuffer cmd,
                  core::TimestampProfiler* profiler,
                  VkImageView in_linear_xyz_view,
                  VkImageView out_display_view,
                  const PostHdrSettings& cfg) const;

    [[nodiscard]] ExposureStateGPU readbackExposure() const;
    [[nodiscard]] std::vector<uint32_t> readbackHistogram256() const;
    [[nodiscard]] VkBuffer exposureBuffer() const noexcept { return exposure_buf_.buffer; }
    [[nodiscard]] VkDeviceSize exposureBufferSize() const noexcept { return exposure_buf_.size; }

    // Mandatory M4 verification tests:
    //  1) Unit impulse FFT/IFFT energy conservation (< 0.1% error across R, G, B)
    //  2) Synthetic NaN/+Inf/-Inf injection immunity (0 NaN, 0 Inf post-FFT and post-ACES2)
    [[nodiscard]] FftIntegrityReport runIntegritySelfTests() const;

private:
    bool buildChromaticPsfOtf();
    bool buildAces2CuspLuts();

    const core::VulkanContext* ctx_ = nullptr;

    // 6 Wave64 compute pipelines
    struct ComputePipe {
        VkDescriptorSetLayout set_layout  = VK_NULL_HANDLE;
        VkPipelineLayout      pipe_layout = VK_NULL_HANDLE;
        VkPipeline            pipeline    = VK_NULL_HANDLE;
    };
    ComputePipe ev_hist_pipe_{};
    ComputePipe ev_reduce_pipe_{};
    ComputePipe bloom_row_fft_pipe_{};
    ComputePipe bloom_col_conv_pipe_{};
    ComputePipe bloom_row_ifft_pipe_{};
    ComputePipe post_tonemap_pipe_{};

    // Persistent GPU resources
    core::AllocatedBuffer hist_buf_;       // 256 uint bins
    core::AllocatedBuffer exposure_buf_;   // ExposureStateGPU (32 B)
    core::AllocatedBuffer fft_scratch_buf_;// 3 * 512 * 1024 * float2 (12 MB)
    core::AllocatedBuffer psf_otf_buf_;    // 3 * 512 * 1024 * float2 (12 MB)
    core::AllocatedBuffer dummy_psf_buf_;  // 16 B dummy binding when mode != 1
    core::AllocatedImage  bloom_out_img_;  // 1024 x 512 RGBA32F
    core::AllocatedImage  cusp_lut_srgb_;  // 362 x 1 RG32F (Rec.709 cusp boundary)
    core::AllocatedImage  cusp_lut_r2020_; // 362 x 1 RG32F (Rec.2020 cusp boundary)
    VkSampler             linear_sampler_ = VK_NULL_HANDLE;
};

} // namespace relsim::render
