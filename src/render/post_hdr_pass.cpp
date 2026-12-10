#include "render/post_hdr_pass.hpp"
#include "core/timestamp_profiler.hpp"
#include "core/vk_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <limits>
#include <vector>

namespace relsim::render {

namespace {

constexpr double kPi = 3.14159265358979323846;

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

bool createWave64Pipe(VkDevice dev,
                      const std::string& spv_path,
                      const char* entry_name,
                      const std::vector<VkDescriptorSetLayoutBinding>& bindings,
                      uint32_t push_const_bytes,
                      VkDescriptorSetLayout& out_dsl,
                      VkPipelineLayout& out_pl,
                      VkPipeline& out_pipe) {
    std::vector<uint32_t> spv;
    if (!loadSpvFile(spv_path, spv)) return false;

    VkDescriptorSetLayoutCreateInfo dsl_ci{
        VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO, nullptr,
        VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT,
        static_cast<uint32_t>(bindings.size()), bindings.data()};
    if (vkCreateDescriptorSetLayout(dev, &dsl_ci, nullptr, &out_dsl) != VK_SUCCESS) return false;

    VkPushConstantRange pcr{VK_SHADER_STAGE_COMPUTE_BIT, 0, push_const_bytes};
    VkPipelineLayoutCreateInfo pl_ci{
        VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO, nullptr, 0,
        1, &out_dsl, 1, &pcr};
    if (vkCreatePipelineLayout(dev, &pl_ci, nullptr, &out_pl) != VK_SUCCESS) return false;

    VkShaderModuleCreateInfo sm_ci{
        VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO, nullptr, 0,
        spv.size() * sizeof(uint32_t), spv.data()};
    VkShaderModule mod = VK_NULL_HANDLE;
    if (vkCreateShaderModule(dev, &sm_ci, nullptr, &mod) != VK_SUCCESS) return false;

    VkPipelineShaderStageRequiredSubgroupSizeCreateInfo sg_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO, nullptr, 64};
    VkPipelineShaderStageCreateInfo st_ci{
        VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO, &sg_ci,
        VK_PIPELINE_SHADER_STAGE_CREATE_REQUIRE_FULL_SUBGROUPS_BIT,
        VK_SHADER_STAGE_COMPUTE_BIT, mod, entry_name, nullptr};
    VkComputePipelineCreateInfo p_ci{
        VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO, nullptr, 0,
        st_ci, out_pl, VK_NULL_HANDLE, 0};

    const VkResult res = vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &p_ci, nullptr, &out_pipe);
    vkDestroyShaderModule(dev, mod, nullptr);
    return res == VK_SUCCESS;
}

struct EvHistPC {
    uint32_t width;
    uint32_t height;
    float    ev_min;
    float    ev_range;
};

struct EvReducePC {
    float    ev_min;
    float    ev_range;
    float    low_percentile;
    float    high_percentile;
    float    adapt_alpha;
    float    manual_exposure;
    float    key_value;
    uint32_t total_pixels;
    float    max_exposure_scale;
};

struct BloomFftPC {
    uint32_t src_width;
    uint32_t src_height;
    uint32_t active_width;
    uint32_t active_height;
    float    override_exposure;
    uint32_t mode;
    uint32_t pad0;
    uint32_t pad1;
};

struct PostTonemapPC {
    uint32_t width;
    uint32_t height;
    float    bloom_strength;
    float    override_exposure;
    float    peak_nits;
    uint32_t color_mode;
    uint32_t output_encoding;
    uint32_t enable_bloom;
    float    bloom_uv_scale_x;
    float    bloom_uv_scale_y;
};

// CPU Hellwig 2022 JMh forward transform for exact 362-entry ACES 2.0 gamut cusp table generation
void rgbToHellwigJMh(double r, double g, double b, bool is_rec2020,
                     double& out_J, double& out_M, double& out_h) {
    double X, Y, Z;
    if (is_rec2020) {
        X = 0.6369580483 * r + 0.1446169036 * g + 0.1688809752 * b;
        Y = 0.2627002120 * r + 0.6779980715 * g + 0.0593017165 * b;
        Z = 0.0000000000 * r + 0.0280726930 * g + 1.0609850577 * b;
    } else {
        X = 0.4124564 * r + 0.3575761 * g + 0.1804375 * b;
        Y = 0.2126729 * r + 0.7151522 * g + 0.0721750 * b;
        Z = 0.0193339 * r + 0.1191920 * g + 0.9503041 * b;
    }
    X *= 100.0; Y *= 100.0; Z *= 100.0;

    const double rc =  0.401288 * X + 0.650173 * Y - 0.051461 * Z;
    const double gc = -0.250268 * X + 1.204414 * Y + 0.045854 * Z;
    const double bc = -0.002079 * X + 0.048952 * Y + 0.953127 * Z;

    auto fn = [](double c) {
        const double x = std::pow(std::max(c, 0.0) * 0.01, 0.42);
        return (400.0 * x) / (27.13 + x);
    };
    const double ra = fn(rc), ga = fn(gc), ba = fn(bc);
    const double a  = ra - (12.0 / 11.0) * ga + (1.0 / 11.0) * ba;
    const double bb = (1.0 / 9.0) * (ra + ga - 2.0 * ba);
    const double A  = 2.0 * ra + ga + 0.05 * ba;
    const double Aw = 2.0 * fn(95.047) + fn(100.0) + 0.05 * fn(108.883);

    out_J = 100.0 * std::pow(std::max(A / Aw, 0.0), 0.69);
    out_M = 43.0 * std::sqrt(std::max(a * a + bb * bb, 0.0));
    out_h = std::atan2(bb, a) * (180.0 / kPi);
    if (out_h < 0.0) out_h += 360.0;
}

std::vector<float> buildCuspLut362(bool is_rec2020) {
    // Trace the 6 saturated edges of the RGB cube (100% saturation cusps) and resample onto 0..360 deg + wrap (362)
    struct CuspPt { double h, J, M; };
    std::vector<CuspPt> pts;
    constexpr int kPerEdge = 240;
    const std::array<std::array<double, 3>, 6> corners = {{
        {1, 0, 0}, {1, 1, 0}, {0, 1, 0}, {0, 1, 1}, {0, 0, 1}, {1, 0, 1}
    }};
    for (int e = 0; e < 6; ++e) {
        const auto& c0 = corners[e];
        const auto& c1 = corners[(e + 1) % 6];
        for (int i = 0; i < kPerEdge; ++i) {
            const double t = static_cast<double>(i) / kPerEdge;
            double J, M, h;
            rgbToHellwigJMh(c0[0] + t * (c1[0] - c0[0]),
                            c0[1] + t * (c1[1] - c0[1]),
                            c0[2] + t * (c1[2] - c0[2]),
                            is_rec2020, J, M, h);
            pts.push_back({h, J, M});
        }
    }
    std::sort(pts.begin(), pts.end(), [](const CuspPt& a, const CuspPt& b) { return a.h < b.h; });

    std::vector<float> lut(362 * 2, 0.0f);
    for (uint32_t deg = 0; deg < 362; ++deg) {
        const double target_h = static_cast<double>(deg % 360);
        // Find bracketing points on hue circle
        auto it = std::lower_bound(pts.begin(), pts.end(), target_h,
                                   [](const CuspPt& p, double h) { return p.h < h; });
        const CuspPt& p1 = (it == pts.end()) ? pts.front() : *it;
        const CuspPt& p0 = (it == pts.begin()) ? pts.back() : *std::prev(it);

        double h0 = p0.h, h1 = p1.h;
        double ht = target_h;
        if (h1 < h0) {
            h1 += 360.0;
            if (ht < h0) ht += 360.0;
        }
        const double f = (h1 > h0 + 1e-6) ? std::clamp((ht - h0) / (h1 - h0), 0.0, 1.0) : 0.0;
        lut[deg * 2 + 0] = static_cast<float>(p0.J + f * (p1.J - p0.J));
        lut[deg * 2 + 1] = static_cast<float>(p0.M + f * (p1.M - p0.M));
    }
    return lut;
}

} // namespace

PostHdrPass::~PostHdrPass() {
    shutdown();
}

bool PostHdrPass::init(const core::VulkanContext& ctx, const std::string& shader_dir) {
    ctx_ = &ctx;
    VkDevice dev = ctx.device();

    // 1. Allocate buffers & images
    hist_buf_ = core::createBuffer(
        ctx, 256 * sizeof(uint32_t),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    exposure_buf_ = core::createBuffer(
        ctx, sizeof(ExposureStateGPU),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    const ExposureStateGPU init_exp{1.0f, 0.0f, -12.0f, 12.0f, 0u, 0u, 0u, 0u};
    core::uploadToDeviceBuffer(ctx, &init_exp, sizeof(init_exp), exposure_buf_);

    const VkDeviceSize complex_bytes = static_cast<VkDeviceSize>(3) * kFftH * kFftW * sizeof(float) * 2;
    fft_scratch_buf_ = core::createBuffer(
        ctx, complex_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    psf_otf_buf_ = core::createBuffer(
        ctx, complex_bytes, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    dummy_psf_buf_ = core::createBuffer(
        ctx, 16, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);

    bloom_out_img_ = core::createImage2D(
        ctx, kFftW, kFftH, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    VkSamplerCreateInfo sci{};
    sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter    = VK_FILTER_LINEAR;
    sci.minFilter    = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    if (vkCreateSampler(dev, &sci, nullptr, &linear_sampler_) != VK_SUCCESS) return false;

    // 2. Create all 6 Wave64 compute pipelines
    bool ok = true;
    ok = ok && createWave64Pipe(dev, shader_dir + "/ev_histogram.spv", "evHistogramMain", {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, sizeof(EvHistPC), ev_hist_pipe_.set_layout, ev_hist_pipe_.pipe_layout, ev_hist_pipe_.pipeline);

    ok = ok && createWave64Pipe(dev, shader_dir + "/ev_reduce.spv", "evReduceMain", {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, sizeof(EvReducePC), ev_reduce_pipe_.set_layout, ev_reduce_pipe_.pipe_layout, ev_reduce_pipe_.pipeline);

    ok = ok && createWave64Pipe(dev, shader_dir + "/bloom_row_fft.spv", "bloomRowFftMain", {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, sizeof(BloomFftPC), bloom_row_fft_pipe_.set_layout, bloom_row_fft_pipe_.pipe_layout, bloom_row_fft_pipe_.pipeline);

    ok = ok && createWave64Pipe(dev, shader_dir + "/bloom_col_convolve.spv", "bloomColConvolveMain", {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, sizeof(BloomFftPC), bloom_col_conv_pipe_.set_layout, bloom_col_conv_pipe_.pipe_layout, bloom_col_conv_pipe_.pipeline);

    ok = ok && createWave64Pipe(dev, shader_dir + "/bloom_row_ifft.spv", "bloomRowIfftMain", {
        {0, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,  1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, sizeof(BloomFftPC), bloom_row_ifft_pipe_.set_layout, bloom_row_ifft_pipe_.pipe_layout, bloom_row_ifft_pipe_.pipeline);

    ok = ok && createWave64Pipe(dev, shader_dir + "/post_tonemap.spv", "postTonemapMain", {
        {0, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {2, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,         1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {3, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
        {4, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE,          1, VK_SHADER_STAGE_COMPUTE_BIT, nullptr},
    }, sizeof(PostTonemapPC), post_tonemap_pipe_.set_layout, post_tonemap_pipe_.pipe_layout, post_tonemap_pipe_.pipeline);

    if (!ok) return false;

    // Transition bloom_out_img_ to initial SHADER_READ_ONLY_OPTIMAL
    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        core::transitionImage(cmd, bloom_out_img_.image,
                              VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });

    return buildAces2CuspLuts() && buildChromaticPsfOtf();
}

bool PostHdrPass::buildAces2CuspLuts() {
    const auto srgb_lut  = buildCuspLut362(false);
    const auto r2020_lut = buildCuspLut362(true);

    cusp_lut_srgb_ = core::createImage2D(
        *ctx_, 362, 1, VK_FORMAT_R32G32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    cusp_lut_r2020_ = core::createImage2D(
        *ctx_, 362, 1, VK_FORMAT_R32G32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);

    return core::uploadImage2D(*ctx_, srgb_lut.data(), srgb_lut.size() * sizeof(float), cusp_lut_srgb_)
        && core::uploadImage2D(*ctx_, r2020_lut.data(), r2020_lut.size() * sizeof(float), cusp_lut_r2020_);
}

bool PostHdrPass::buildChromaticPsfOtf() {
    // Generate physical chromatic optical diffraction PSF (Airy disk + 6-vane aperture spikes)
    // scaled proportionally to wavelength (R=630nm, G=532nm, B=465nm) with exact sum == 1.0 per channel
    const std::array<double, 3> lambda_scale = {630.0 / 532.0, 1.0, 465.0 / 532.0};
    std::vector<float> psf_spatial(static_cast<size_t>(3) * kFftH * kFftW, 0.0f);

    for (uint32_t c = 0; c < 3; ++c) {
        const double lscale = lambda_scale[c];
        const size_t base   = static_cast<size_t>(c) * kFftH * kFftW;
        double sum = 0.0;

        for (uint32_t y = 0; y < kFftH; ++y) {
            // Cyclic wrap around (0, 0) so the PSF has exact zero phase shift
            const double dy = (y <= kFftH / 2) ? static_cast<double>(y) : (static_cast<double>(y) - kFftH);
            for (uint32_t x = 0; x < kFftW; ++x) {
                const double dx = (x <= kFftW / 2) ? static_cast<double>(x) : (static_cast<double>(x) - kFftW);
                const double r  = std::hypot(dx, dy);

                // Smoothly taper to zero at radius 60 px so the PSF sits strictly inside the >=12.5% guard band
                if (r > 60.0) continue;
                const double win = 0.5 * (1.0 + std::cos(kPi * r / 60.0));

                // 1. Chromatic Airy disk core + Lorentzian optical glare halo
                const double rs   = r / (2.2 * lscale);
                const double airy = (rs < 1e-4) ? 1.0 : std::pow(std::sin(kPi * rs) / (kPi * rs), 2.0);
                const double halo = 0.045 / std::pow(1.0 + (r / (4.5 * lscale)) * (r / (4.5 * lscale)), 1.35);

                // 2. 6-blade hexagonal aperture diffraction spikes
                const double ang  = std::atan2(dy, dx);
                const double spk6 = std::pow(std::abs(std::cos(3.0 * ang)), 36.0);
                const double spike = 0.025 * spk6 * std::exp(-r / (22.0 * lscale));

                const double val = (0.72 * airy + halo + spike) * win;
                psf_spatial[base + static_cast<size_t>(y) * kFftW + x] = static_cast<float>(val);
                sum += val;
            }
        }
        // Exact FP64 normalization -> sum(PSF_c) == 1.00000000 -> DC bin OTF(0,0) == (1.0, 0.0)
        const double inv_sum = 1.0 / sum;
        for (size_t i = 0; i < static_cast<size_t>(kFftH) * kFftW; ++i) {
            psf_spatial[base + i] = static_cast<float>(static_cast<double>(psf_spatial[base + i]) * inv_sum);
        }
    }

    auto psf_buf = core::createBuffer(
        *ctx_, psf_spatial.size() * sizeof(float),
        VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE);
    if (!core::uploadToDeviceBuffer(*ctx_, psf_spatial.data(), psf_spatial.size() * sizeof(float), psf_buf)) {
        core::destroyBuffer(*ctx_, psf_buf);
        return false;
    }

    // Run GPU Forward Row FFT + Forward Col FFT (mode=1) once to build psf_otf_buf_
    const bool ok = ctx_->immediateSubmit([&](VkCommandBuffer cmd) {
        const BloomFftPC pc{kFftW, kFftH, kFftW, kFftH, 1.0f, 1u, 0u, 0u};

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_fft_pipe_.pipeline);
        VkDescriptorImageInfo  dummy_img{VK_NULL_HANDLE, bloom_out_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorBufferInfo exp_b{exposure_buf_.buffer, 0, exposure_buf_.size};
        VkDescriptorBufferInfo psf_b{psf_buf.buffer, 0, psf_buf.size};
        VkDescriptorBufferInfo fft_b{fft_scratch_buf_.buffer, 0, fft_scratch_buf_.size};
        std::array<VkWriteDescriptorSet, 4> rw{};
        rw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &dummy_img, nullptr, nullptr};
        rw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &exp_b, nullptr};
        rw[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &psf_b, nullptr};
        rw[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &fft_b, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_fft_pipe_.pipe_layout, 0,
                               static_cast<uint32_t>(rw.size()), rw.data());
        vkCmdPushConstants(cmd, bloom_row_fft_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, 1u, kFftH, 3u);

        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(cmd, &dep);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_col_conv_pipe_.pipeline);
        VkDescriptorBufferInfo otf_b{psf_otf_buf_.buffer, 0, psf_otf_buf_.size};
        std::array<VkWriteDescriptorSet, 2> cw{};
        cw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &fft_b, nullptr};
        cw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &otf_b, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_col_conv_pipe_.pipe_layout, 0,
                               static_cast<uint32_t>(cw.size()), cw.data());
        vkCmdPushConstants(cmd, bloom_col_conv_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(cmd, kFftW, 1u, 3u);
    });

    core::destroyBuffer(*ctx_, psf_buf);
    return ok;
}

void PostHdrPass::shutdown() {
    if (!ctx_) return;
    VkDevice dev = ctx_->device();

    auto destroyPipe = [&](ComputePipe& p) {
        if (p.pipeline != VK_NULL_HANDLE)    vkDestroyPipeline(dev, p.pipeline, nullptr);
        if (p.pipe_layout != VK_NULL_HANDLE) vkDestroyPipelineLayout(dev, p.pipe_layout, nullptr);
        if (p.set_layout != VK_NULL_HANDLE)  vkDestroyDescriptorSetLayout(dev, p.set_layout, nullptr);
        p = {};
    };
    destroyPipe(post_tonemap_pipe_);
    destroyPipe(bloom_row_ifft_pipe_);
    destroyPipe(bloom_col_conv_pipe_);
    destroyPipe(bloom_row_fft_pipe_);
    destroyPipe(ev_reduce_pipe_);
    destroyPipe(ev_hist_pipe_);

    if (linear_sampler_ != VK_NULL_HANDLE) {
        vkDestroySampler(dev, linear_sampler_, nullptr);
        linear_sampler_ = VK_NULL_HANDLE;
    }
    core::destroyImage(*ctx_, cusp_lut_r2020_);
    core::destroyImage(*ctx_, cusp_lut_srgb_);
    core::destroyImage(*ctx_, bloom_out_img_);
    core::destroyBuffer(*ctx_, dummy_psf_buf_);
    core::destroyBuffer(*ctx_, psf_otf_buf_);
    core::destroyBuffer(*ctx_, fft_scratch_buf_);
    core::destroyBuffer(*ctx_, exposure_buf_);
    core::destroyBuffer(*ctx_, hist_buf_);
    ctx_ = nullptr;
}

void PostHdrPass::dispatch(VkCommandBuffer cmd,
                           core::TimestampProfiler* profiler,
                           VkImageView in_linear_xyz_view,
                           VkImageView out_display_view,
                           const PostHdrSettings& cfg) const {
    auto computeBarrier = [](VkCommandBuffer c) {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(c, &dep);
    };

    // --- 1. 64-Stop EV Histogram (Wave64) + [20%, 95%] Reduce ---
    const uint32_t p_ev = profiler ? profiler->beginPass(cmd, "ev_histogram_wave64") : 0u;
    {
        VkMemoryBarrier2 pre_clear{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                                   VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_2_CLEAR_BIT,
                                   VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT | VK_ACCESS_2_TRANSFER_WRITE_BIT,
                                   VK_PIPELINE_STAGE_2_CLEAR_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &pre_clear, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(cmd, &dep);
    }
    vkCmdFillBuffer(cmd, hist_buf_.buffer, 0, hist_buf_.size, 0u);
    {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                           VK_PIPELINE_STAGE_2_TRANSFER_BIT, VK_ACCESS_2_TRANSFER_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(cmd, &dep);
    }

    VkDescriptorImageInfo  lin_i{VK_NULL_HANDLE, in_linear_xyz_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorBufferInfo hist_b{hist_buf_.buffer, 0, hist_buf_.size};
    VkDescriptorBufferInfo exp_b{exposure_buf_.buffer, 0, exposure_buf_.size};

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ev_hist_pipe_.pipeline);
    std::array<VkWriteDescriptorSet, 2> hw{};
    hw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &lin_i, nullptr, nullptr};
    hw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hist_b, nullptr};
    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ev_hist_pipe_.pipe_layout, 0, 2, hw.data());
    const EvHistPC hpc{cfg.width, cfg.height, -24.0f, 64.0f};
    vkCmdPushConstants(cmd, ev_hist_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(hpc), &hpc);
    vkCmdDispatch(cmd, (cfg.width + 15u) / 16u, (cfg.height + 15u) / 16u, 1u);

    computeBarrier(cmd);

    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ev_reduce_pipe_.pipeline);
    std::array<VkWriteDescriptorSet, 2> redw{};
    redw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &hist_b, nullptr};
    redw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &exp_b, nullptr};
    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, ev_reduce_pipe_.pipe_layout, 0, 2, redw.data());
    const EvReducePC rpc{-24.0f, 64.0f, 0.20f, 0.95f, cfg.adapt_alpha, cfg.manual_exposure, 0.18f,
                         cfg.width * cfg.height, cfg.max_exposure_scale};
    vkCmdPushConstants(cmd, ev_reduce_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(rpc), &rpc);
    vkCmdDispatch(cmd, 1u, 1u, 1u);
    if (profiler) profiler->endPass(cmd, p_ev);

    computeBarrier(cmd);

    // --- 2. Stockham Radix-2 2D FFT Physical Optical Diffraction Bloom ---
    if (cfg.enable_bloom) {
        const uint32_t p_fft = profiler ? profiler->beginPass(cmd, "bloom_fft_wave64") : 0u;
        // Enforce >= 12.5% zero-padded guard band in 1024x512 (active <= 896x448)
        const uint32_t act_w = std::min(std::max(1u, cfg.width / 2u), 896u);
        const uint32_t act_h = std::min(std::max(1u, cfg.height / 2u), 448u);
        const BloomFftPC bpc{cfg.width, cfg.height, act_w, act_h, cfg.manual_exposure, 0u, 0u, 0u};

        VkDescriptorBufferInfo dummy_b{dummy_psf_buf_.buffer, 0, dummy_psf_buf_.size};
        VkDescriptorBufferInfo fft_b{fft_scratch_buf_.buffer, 0, fft_scratch_buf_.size};
        VkDescriptorBufferInfo otf_b{psf_otf_buf_.buffer, 0, psf_otf_buf_.size};

        // Pass 2a: Sanitize + Pre-Expose + Zero-Pad + Row Forward FFT
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_fft_pipe_.pipeline);
        std::array<VkWriteDescriptorSet, 4> rw{};
        rw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &lin_i, nullptr, nullptr};
        rw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &exp_b, nullptr};
        rw[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dummy_b, nullptr};
        rw[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &fft_b, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_fft_pipe_.pipe_layout, 0, 4, rw.data());
        vkCmdPushConstants(cmd, bloom_row_fft_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
        vkCmdDispatch(cmd, 1u, kFftH, 3u);

        computeBarrier(cmd);

        // Pass 2b: Fused Col Forward FFT + Chromatic Airy/Aperture OTF Multiply + Col Inverse FFT
        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_col_conv_pipe_.pipeline);
        std::array<VkWriteDescriptorSet, 2> cw{};
        cw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &fft_b, nullptr};
        cw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &otf_b, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_col_conv_pipe_.pipe_layout, 0, 2, cw.data());
        vkCmdPushConstants(cmd, bloom_col_conv_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
        vkCmdDispatch(cmd, kFftW, 1u, 3u);

        computeBarrier(cmd);

        // Pass 2c: Row Inverse FFT -> bloom_out_img_
        core::transitionImage(cmd, bloom_out_img_.image,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_ifft_pipe_.pipeline);
        VkDescriptorImageInfo bl_out{VK_NULL_HANDLE, bloom_out_img_.view, VK_IMAGE_LAYOUT_GENERAL};
        std::array<VkWriteDescriptorSet, 2> iw{};
        iw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &fft_b, nullptr};
        iw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &bl_out, nullptr, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_ifft_pipe_.pipe_layout, 0, 2, iw.data());
        vkCmdPushConstants(cmd, bloom_row_ifft_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
        vkCmdDispatch(cmd, 1u, act_h, 1u);

        core::transitionImage(cmd, bloom_out_img_.image,
                              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
        if (profiler) profiler->endPass(cmd, p_fft);
    }

    // --- 3. Color Management (ACES RGC l_cyan=1.400 + AgX  OR  ACES 2.0 Hellwig JMh) ---
    const uint32_t p_cm = profiler ? profiler->beginPass(cmd, "color_hdr_wave64") : 0u;
    vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_tonemap_pipe_.pipeline);

    const VkImageView cusp_view = (cfg.output_encoding == OutputEncoding::Hdr10PQ_Rec2020)
        ? cusp_lut_r2020_.view : cusp_lut_srgb_.view;

    VkDescriptorImageInfo bl_samp{linear_sampler_, bloom_out_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo cusp_samp{linear_sampler_, cusp_view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
    VkDescriptorImageInfo disp_out{VK_NULL_HANDLE, out_display_view, VK_IMAGE_LAYOUT_GENERAL};

    std::array<VkWriteDescriptorSet, 5> tw{};
    tw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &lin_i, nullptr, nullptr};
    tw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &bl_samp, nullptr, nullptr};
    tw[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &exp_b, nullptr};
    tw[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, &cusp_samp, nullptr, nullptr};
    tw[4] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 4, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &disp_out, nullptr, nullptr};

    vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, post_tonemap_pipe_.pipe_layout, 0, 5, tw.data());

    const uint32_t act_w = std::min(std::max(1u, cfg.width / 2u), 896u);
    const uint32_t act_h = std::min(std::max(1u, cfg.height / 2u), 448u);
    const PostTonemapPC tpc{
        cfg.width, cfg.height, cfg.bloom_strength, cfg.manual_exposure, cfg.peak_nits,
        static_cast<uint32_t>(cfg.color_mode), static_cast<uint32_t>(cfg.output_encoding),
        cfg.enable_bloom ? 1u : 0u,
        static_cast<float>(act_w) / static_cast<float>(kFftW),
        static_cast<float>(act_h) / static_cast<float>(kFftH)};
    vkCmdPushConstants(cmd, post_tonemap_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(tpc), &tpc);
    vkCmdDispatch(cmd, (cfg.width + 7u) / 8u, (cfg.height + 7u) / 8u, 1u);
    if (profiler) profiler->endPass(cmd, p_cm);
}

ExposureStateGPU PostHdrPass::readbackExposure() const {
    ExposureStateGPU st{};
    if (ctx_ && exposure_buf_.buffer != VK_NULL_HANDLE) {
        core::readbackDeviceBuffer(*ctx_, exposure_buf_, &st, sizeof(st));
    }
    return st;
}

std::vector<uint32_t> PostHdrPass::readbackHistogram256() const {
    std::vector<uint32_t> bins(256, 0u);
    if (ctx_ && hist_buf_.buffer != VK_NULL_HANDLE) {
        core::readbackDeviceBuffer(*ctx_, hist_buf_, bins.data(), bins.size() * sizeof(uint32_t));
    }
    return bins;
}

FftIntegrityReport PostHdrPass::runIntegritySelfTests() const {
    FftIntegrityReport rep{};
    if (!ctx_) return rep;

    auto computeBarrier = [](VkCommandBuffer c) {
        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
        VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
        vkCmdPipelineBarrier2(c, &dep);
    };

    // --- TEST 1: Unit Impulse Energy Conservation (< 0.1%) ---
    ctx_->immediateSubmit([&](VkCommandBuffer cmd) {
        const BloomFftPC bpc{kFftW, kFftH, 640u, 360u, 1.0f, 2u, 0u, 0u};

        VkDescriptorImageInfo  dummy_i{VK_NULL_HANDLE, bloom_out_img_.view, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL};
        VkDescriptorBufferInfo exp_b{exposure_buf_.buffer, 0, exposure_buf_.size};
        VkDescriptorBufferInfo dum_b{dummy_psf_buf_.buffer, 0, dummy_psf_buf_.size};
        VkDescriptorBufferInfo fft_b{fft_scratch_buf_.buffer, 0, fft_scratch_buf_.size};
        VkDescriptorBufferInfo otf_b{psf_otf_buf_.buffer, 0, psf_otf_buf_.size};

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_fft_pipe_.pipeline);
        std::array<VkWriteDescriptorSet, 4> rw{};
        rw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE, &dummy_i, nullptr, nullptr};
        rw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &exp_b, nullptr};
        rw[2] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 2, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &dum_b, nullptr};
        rw[3] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 3, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &fft_b, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_fft_pipe_.pipe_layout, 0, 4, rw.data());
        vkCmdPushConstants(cmd, bloom_row_fft_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
        vkCmdDispatch(cmd, 1u, kFftH, 3u);

        computeBarrier(cmd);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_col_conv_pipe_.pipeline);
        std::array<VkWriteDescriptorSet, 2> cw{};
        cw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &fft_b, nullptr};
        cw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &otf_b, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_col_conv_pipe_.pipe_layout, 0, 2, cw.data());
        vkCmdPushConstants(cmd, bloom_col_conv_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
        vkCmdDispatch(cmd, kFftW, 1u, 3u);

        computeBarrier(cmd);

        core::transitionImage(cmd, bloom_out_img_.image,
                              VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        vkCmdBindPipeline(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_ifft_pipe_.pipeline);
        VkDescriptorImageInfo bl_out{VK_NULL_HANDLE, bloom_out_img_.view, VK_IMAGE_LAYOUT_GENERAL};
        std::array<VkWriteDescriptorSet, 2> iw{};
        iw[0] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 0, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, nullptr, &fft_b, nullptr};
        iw[1] = {VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, nullptr, VK_NULL_HANDLE, 1, 0, 1, VK_DESCRIPTOR_TYPE_STORAGE_IMAGE, &bl_out, nullptr, nullptr};
        vkCmdPushDescriptorSet(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, bloom_row_ifft_pipe_.pipe_layout, 0, 2, iw.data());
        vkCmdPushConstants(cmd, bloom_row_ifft_pipe_.pipe_layout, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(bpc), &bpc);
        vkCmdDispatch(cmd, 1u, kFftH, 1u);
    });

    std::vector<float> imp_rb(static_cast<size_t>(kFftW) * kFftH * 4, 0.0f);
    core::readbackImage2D(*ctx_, bloom_out_img_, VK_IMAGE_LAYOUT_GENERAL,
                          imp_rb.data(), imp_rb.size() * sizeof(float));

    ctx_->immediateSubmit([&](VkCommandBuffer cmd) {
        core::transitionImage(cmd, bloom_out_img_.image,
                              VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
    });

    double er = 0.0, eg = 0.0, eb = 0.0;
    for (size_t i = 0; i < static_cast<size_t>(kFftW) * kFftH; ++i) {
        er += static_cast<double>(imp_rb[i * 4 + 0]);
        eg += static_cast<double>(imp_rb[i * 4 + 1]);
        eb += static_cast<double>(imp_rb[i * 4 + 2]);
    }
    rep.impulse_energy_r   = er;
    rep.impulse_energy_g   = eg;
    rep.impulse_energy_b   = eb;
    rep.max_energy_err_pct = std::max({std::abs(er - 1.0), std::abs(eg - 1.0), std::abs(eb - 1.0)}) * 100.0;

    // --- TEST 2: Synthetic NaN / +Inf / -Inf Injection Immunity + ACES 2.0 Verification ---
    constexpr uint32_t kTW = 256, kTH = 128;
    std::vector<float> poisoned(static_cast<size_t>(kTW) * kTH * 4, 0.5f);
    const float qnan = std::numeric_limits<float>::quiet_NaN();
    const float pinf = std::numeric_limits<float>::infinity();
    const float ninf = -std::numeric_limits<float>::infinity();
    // Inject poison pixels across the image
    poisoned[(10 * kTW + 10) * 4 + 0] = qnan;
    poisoned[(30 * kTW + 50) * 4 + 1] = pinf;
    poisoned[(64 * kTW + 128) * 4 + 2] = ninf;
    poisoned[(100 * kTW + 200) * 4 + 0] = 1.0e28f;

    auto test_in = core::createImage2D(
        *ctx_, kTW, kTH, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
    auto test_out_agx = core::createImage2D(
        *ctx_, kTW, kTH, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);
    auto test_out_aces2 = core::createImage2D(
        *ctx_, kTW, kTH, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    core::uploadImage2D(*ctx_, poisoned.data(), poisoned.size() * sizeof(float), test_in);
    ctx_->immediateSubmit([&](VkCommandBuffer cmd) {
        core::transitionImage(cmd, test_out_agx.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        core::transitionImage(cmd, test_out_aces2.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);

        PostHdrSettings s_agx{};
        s_agx.width           = kTW;
        s_agx.height          = kTH;
        s_agx.manual_exposure = 1.0f;
        s_agx.color_mode      = ColorPipelineMode::AcesRgcExpandedCyan_AgX;
        s_agx.enable_bloom    = true;
        dispatch(cmd, nullptr, test_in.view, test_out_agx.view, s_agx);

        PostHdrSettings s_aces2 = s_agx;
        s_aces2.color_mode      = ColorPipelineMode::Aces2_HellwigJMh;
        s_aces2.peak_nits       = 1000.0f;
        s_aces2.output_encoding = OutputEncoding::Hdr10PQ_Rec2020;
        dispatch(cmd, nullptr, test_in.view, test_out_aces2.view, s_aces2);
    });

    std::vector<float> rb_agx(static_cast<size_t>(kTW) * kTH * 4);
    std::vector<float> rb_aces2(static_cast<size_t>(kTW) * kTH * 4);
    core::readbackImage2D(*ctx_, test_out_agx, VK_IMAGE_LAYOUT_GENERAL, rb_agx.data(), rb_agx.size() * sizeof(float));
    core::readbackImage2D(*ctx_, test_out_aces2, VK_IMAGE_LAYOUT_GENERAL, rb_aces2.data(), rb_aces2.size() * sizeof(float));

    uint64_t nans = 0, infs = 0;
    for (float v : rb_agx) {
        if (std::isnan(v)) ++nans;
        else if (std::isinf(v)) ++infs;
    }
    uint64_t a2_bad = 0;
    for (float v : rb_aces2) {
        if (!std::isfinite(v)) ++a2_bad;
    }

    rep.nan_injection_nans = nans;
    rep.nan_injection_infs = infs;
    rep.aces2_finite_ok    = (a2_bad == 0);
    rep.passed             = (rep.max_energy_err_pct < 0.1) && (nans == 0) && (infs == 0) && rep.aces2_finite_ok;

    core::destroyImage(*ctx_, test_out_aces2);
    core::destroyImage(*ctx_, test_out_agx);
    core::destroyImage(*ctx_, test_in);
    return rep;
}

} // namespace relsim::render
