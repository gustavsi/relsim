#include "verify/headless_runner.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

#include "core/ktx2_loader.hpp"
#include "core/timestamp_profiler.hpp"
#include "core/vk_context.hpp"
#include "core/runtime_paths.hpp"
#include "core/vma_allocator.hpp"
#include "physics/relativity_fp64.hpp"
#include "render/atmosphere_lut.hpp"
#include "render/bvh_manager.hpp"
#include "render/nebula_vdb_pass.hpp"
#include "render/post_hdr_pass.hpp"
#include "render/primary_ray_pass.hpp"
#include "render/ssaa_adaptive_pass.hpp"
#include "render/star_pipeline.hpp"
#include "verify/contact_sheet.hpp"
#include "verify/gates_physics.hpp"

namespace relsim::verify {

namespace {

std::vector<std::vector<uint8_t>> generateEquirectGridMips(uint32_t base_w, uint32_t base_h) {
    std::vector<std::vector<uint8_t>> mips;
    std::vector<uint8_t> mip0(static_cast<size_t>(base_w) * base_h * 4);

    for (uint32_t y = 0; y < base_h; ++y) {
        const float v = (static_cast<float>(y) + 0.5f) / static_cast<float>(base_h);
        for (uint32_t x = 0; x < base_w; ++x) {
            const float u = (static_cast<float>(x) + 0.5f) / static_cast<float>(base_w);
            const int cu = static_cast<int>(std::floor(u * 16.0f));
            const int cv = static_cast<int>(std::floor(v * 8.0f));
            const bool checker = ((cu + cv) & 1) == 0;
            const float fu = std::abs(u * 16.0f - std::round(u * 16.0f));
            const float fv = std::abs(v * 8.0f - std::round(v * 8.0f));
            const bool grid_line = (fu < 0.045f || fv < 0.045f);
            const bool equator   = std::abs(v - 0.5f) < 0.015f;
            const bool prime_mer = std::abs(u - 0.5f) < 0.008f;

            uint8_t r = checker ? 210 : 95;
            uint8_t g = checker ? 215 : 110;
            uint8_t b = checker ? 225 : 135;
            if (grid_line) { r = 40; g = 45; b = 55; }
            if (equator)   { r = 235; g = 85; b = 60; }
            if (prime_mer) { r = 60; g = 215; b = 95; }

            const size_t idx = (static_cast<size_t>(y) * base_w + x) * 4;
            mip0[idx + 0] = r;
            mip0[idx + 1] = g;
            mip0[idx + 2] = b;
            mip0[idx + 3] = 255;
        }
    }
    mips.push_back(std::move(mip0));

    uint32_t pw = base_w, ph = base_h;
    while (pw > 1u || ph > 1u) {
        const uint32_t nw = std::max(1u, pw >> 1u);
        const uint32_t nh = std::max(1u, ph >> 1u);
        const auto& prev = mips.back();
        std::vector<uint8_t> cur(static_cast<size_t>(nw) * nh * 4);
        for (uint32_t y = 0; y < nh; ++y) {
            const uint32_t py0 = std::min(ph - 1u, y * 2u);
            const uint32_t py1 = std::min(ph - 1u, y * 2u + 1u);
            for (uint32_t x = 0; x < nw; ++x) {
                const uint32_t px0 = std::min(pw - 1u, x * 2u);
                const uint32_t px1 = std::min(pw - 1u, x * 2u + 1u);
                for (int c = 0; c < 4; ++c) {
                    const uint32_t sum =
                        prev[(static_cast<size_t>(py0) * pw + px0) * 4 + c] +
                        prev[(static_cast<size_t>(py0) * pw + px1) * 4 + c] +
                        prev[(static_cast<size_t>(py1) * pw + px0) * 4 + c] +
                        prev[(static_cast<size_t>(py1) * pw + px1) * 4 + c];
                    cur[(static_cast<size_t>(y) * nw + x) * 4 + c] = static_cast<uint8_t>((sum + 2u) >> 2u);
                }
            }
        }
        mips.push_back(std::move(cur));
        pw = nw;
        ph = nh;
    }
    return mips;
}

double queryAllocatedVramMB(const core::VulkanContext& ctx) {
    VmaTotalStatistics stats{};
    vmaCalculateStatistics(ctx.allocator(), &stats);
    return static_cast<double>(stats.total.statistics.allocationBytes) / (1024.0 * 1024.0);
}

} // namespace

int runHeadlessVerify(const HeadlessVerifyOptions& opts) {
    core::VulkanContext ctx;
    core::VulkanContextConfig vk_cfg{};
    vk_cfg.enable_headless        = true;
    vk_cfg.enable_validation      = opts.enable_vvl;
    vk_cfg.enable_sync_validation = opts.enable_vvl;
    vk_cfg.prefer_discrete_gpu    = true;

    if (!ctx.init(vk_cfg)) {
        std::fprintf(stderr, "[headless_verify] Failed to initialize Vulkan 1.4 headless context\n");
        return 1;
    }

    const core::RuntimePaths runtime;
    const auto& shader_dir = runtime.shaders;
    const auto& assets_dir = runtime.assets;

    auto linear_img = core::createImage2D(
        ctx, opts.width, opts.height, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    auto diag_img = core::createImage2D(
        ctx, opts.width, opts.height, VK_FORMAT_R32G32B32A32_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    auto ssaa_aux_img = core::createImage2D(
        ctx, opts.width, opts.height, VK_FORMAT_R16G16_SFLOAT,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);

    auto srgb_img = core::createImage2D(
        ctx, opts.width, opts.height, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_TRANSFER_SRC_BIT);

    // Load offline-built scientific KTX2 assets directly into VRAM (zero runtime CSV/FITS parsing)
    auto bb_lut_img   = core::loadKtx2Image2D(ctx, assets_dir + "/blackbody_lut_1024.ktx2");
    auto mat16_img    = core::loadKtx2Image2D(ctx, assets_dir + "/materials_16band.ktx2");
    auto cmb_oct_img  = core::loadKtx2Image2D(ctx, assets_dir + "/planck_cmb_oct.ktx2");
    auto dust_oct_img = core::loadKtx2Image2D(ctx, assets_dir + "/planck_dust_oct.ktx2");

    // 512x256 mipmapped equirectangular surface grid texture
    const auto surf_mips = generateEquirectGridMips(512, 256);
    auto surf_tex_img = core::createImage2D(
        ctx, 512, 256, VK_FORMAT_R8G8B8A8_UNORM,
        VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT,
        static_cast<uint32_t>(surf_mips.size()));

    VkSampler bb_sampler   = VK_NULL_HANDLE;
    VkSampler surf_sampler = VK_NULL_HANDLE;
    VkSampler sky_sampler  = VK_NULL_HANDLE;
    {
        VkSamplerCreateInfo sci{};
        sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
        sci.magFilter    = VK_FILTER_LINEAR;
        sci.minFilter    = VK_FILTER_LINEAR;
        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
        vkCreateSampler(ctx.device(), &sci, nullptr, &bb_sampler);

        sci.mipmapMode       = VK_SAMPLER_MIPMAP_MODE_LINEAR;
        sci.anisotropyEnable = VK_TRUE;
        sci.maxAnisotropy    = 8.0f;
        sci.maxLod           = 16.0f;
        vkCreateSampler(ctx.device(), &sci, nullptr, &sky_sampler);

        sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
        sci.maxLod       = static_cast<float>(surf_mips.size());
        vkCreateSampler(ctx.device(), &sci, nullptr, &surf_sampler);
    }

    auto probe_buf = core::createBuffer(
        ctx, sizeof(physics::GpuProbeResult),
        VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);

    render::BvhManager       bvh;
    render::AtmosphereLut16  atmo_lut;
    render::PrimaryRayPass   primary_pass;
    render::SsaaAdaptivePass ssaa_pass;
    render::StarPipeline     star_pipe;
    render::NebulaVdbPass    nebula_pass;
    render::PostHdrPass      post_hdr;
    core::TimestampProfiler  profiler;

    bool init_ok = (linear_img.image != VK_NULL_HANDLE)
                && (diag_img.image != VK_NULL_HANDLE)
                && (ssaa_aux_img.image != VK_NULL_HANDLE)
                && (srgb_img.image != VK_NULL_HANDLE)
                && (bb_lut_img.image != VK_NULL_HANDLE)
                && (mat16_img.image != VK_NULL_HANDLE)
                && (cmb_oct_img.image != VK_NULL_HANDLE)
                && (dust_oct_img.image != VK_NULL_HANDLE)
                && (surf_tex_img.image != VK_NULL_HANDLE)
                && (probe_buf.buffer != VK_NULL_HANDLE)
                && core::uploadMipmappedImage2D(ctx, surf_mips, surf_tex_img)
                && bvh.init(ctx)
                && atmo_lut.init(ctx)
                && primary_pass.init(ctx, shader_dir + "/primary_ray.spv")
                && ssaa_pass.init(ctx, shader_dir + "/ssaa_classify.spv", shader_dir + "/ssaa_resolve.spv", 3840, 2160)
                && star_pipe.init(ctx, shader_dir + "/star_cull.spv", shader_dir + "/star_splat.spv",
                                  assets_dir + "/stars_catalog.bin", 3840, 2160)
                && nebula_pass.init(ctx, shader_dir + "/nebula_vdb.spv", assets_dir + "/nebula_orion.svdb")
                && post_hdr.init(ctx, shader_dir)
                && profiler.init(ctx, 32);

    if (!init_ok) {
        std::fprintf(stderr, "[headless_verify] Pipeline/asset initialization failed. Run: python3 tools/assets/build_all_assets.py\n");
        return 1;
    }

    const render::SpectralBindings spec{
        .blackbody_lut_view = bb_lut_img.view,
        .blackbody_sampler  = bb_sampler,
        .surface_tex_view   = surf_tex_img.view,
        .surface_sampler    = surf_sampler,
        .materials_16_view  = mat16_img.view,
        .atmo_lut_views     = atmo_lut.views(),
        .atmo_sampler       = atmo_lut.sampler(),
        .cmb_oct_view       = cmb_oct_img.view,
        .dust_oct_view      = dust_oct_img.view,
        .sky_sampler        = sky_sampler,
    };

    ctx.immediateSubmit([&](VkCommandBuffer cmd) {
        core::transitionImage(cmd, linear_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        core::transitionImage(cmd, diag_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        core::transitionImage(cmd, ssaa_aux_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        core::transitionImage(cmd, srgb_img.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                              VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                              VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
    });

    const uint32_t cube_blas_idx = bvh.buildCubeBlas(0.5f);

    struct SceneExecOutput {
        std::vector<float>            linear;
        std::vector<float>            diag;
        std::vector<uint8_t>          srgb;
        physics::GpuProbeResult       probe{};
        uint32_t                      active_ssaa_tiles = 0;
        render::StarPipelineStats     star_stats{};
        std::vector<core::PassTiming> timings;
    };

    auto executeScene = [&](const SceneSetup& scene, SceneExecOutput& out, bool readback_images = true) -> bool {
        if (!bvh.buildTlas(scene.instances)) return false;

        std::vector<physics::MovingTlasGroup> gpu_moving_groups;
        if (!bvh.buildMovingTlasGroups(scene.moving_groups, scene.camera.world_pos, gpu_moving_groups)) {
            return false;
        }

        auto sph_buf = core::createBuffer(
            ctx, std::max<size_t>(1, scene.spheres.size()) * sizeof(physics::AnalyticSphere),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
        if (!scene.spheres.empty()) {
            core::uploadToDeviceBuffer(ctx, scene.spheres.data(),
                                       scene.spheres.size() * sizeof(physics::AnalyticSphere), sph_buf);
        }

        auto star_buf = core::createBuffer(
            ctx, std::max<size_t>(1, scene.stars.size()) * sizeof(physics::PointStar),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
        if (!scene.stars.empty()) {
            core::uploadToDeviceBuffer(ctx, scene.stars.data(),
                                       scene.stars.size() * sizeof(physics::PointStar), star_buf);
        }

        auto mg_buf = core::createBuffer(
            ctx, std::max<size_t>(1, gpu_moving_groups.size()) * sizeof(physics::MovingTlasGroup),
            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
        if (!gpu_moving_groups.empty()) {
            core::uploadToDeviceBuffer(ctx, gpu_moving_groups.data(),
                                       gpu_moving_groups.size() * sizeof(physics::MovingTlasGroup), mg_buf);
        }

        const physics::GpuProbeResult zero_probe{};
        core::uploadToDeviceBuffer(ctx, &zero_probe, sizeof(zero_probe), probe_buf);

        const auto pc = physics::buildCameraBoostPC(
            scene.camera,
            sph_buf.bda, static_cast<uint32_t>(scene.spheres.size()),
            star_buf.bda, static_cast<uint32_t>(scene.stars.size()),
            bvh.hasTlas(),
            mg_buf.bda, static_cast<uint32_t>(gpu_moving_groups.size()),
            probe_buf.bda);

        const auto tlas_arr = bvh.tlasArray();
        const render::PostHdrSettings post_cfg{
            .width           = scene.camera.width,
            .height          = scene.camera.height,
            .manual_exposure = scene.tonemap_exposure,
            .adapt_alpha     = 1.0f,
            .bloom_strength  = 0.08f,
            .peak_nits       = 100.0f,
            .color_mode      = render::ColorPipelineMode::AcesRgcExpandedCyan_AgX,
            .output_encoding = render::OutputEncoding::Srgb,
            .enable_bloom    = true,
        };

        auto linearStorageBarrier = [](VkCommandBuffer cmd) {
            VkMemoryBarrier2 lb{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
            VkDependencyInfo dep{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &lb, 0, nullptr, 0, nullptr};
            vkCmdPipelineBarrier2(cmd, &dep);
        };

        const bool sub_ok = ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            profiler.reset(cmd);

            // Pass 1: Primary Ray-Query + 16-Band Spectral + Octahedral Sky (Wave32)
            const uint32_t p_ray = profiler.beginPass(cmd, "primary_ray_wave32");
            primary_pass.dispatch(cmd, tlas_arr, linear_img.view, diag_img.view, ssaa_aux_img.view, spec, pc);
            profiler.endPass(cmd, p_ray);

            // Transition diag & ssaa_aux to SHADER_READ_ONLY_OPTIMAL for downstream passes
            const bool need_diag_read = scene.enable_ssaa || scene.enable_nebula || scene.enable_star_cat;
            if (need_diag_read) {
                core::transitionImage(cmd, diag_img.image,
                                      VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
            }

            // Pass 2: Indirect 4x4 Adaptive SSAA (Wave64 classify + Wave32 resolve)
            if (scene.enable_ssaa) {
                core::transitionImage(cmd, ssaa_aux_img.image,
                                      VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                linearStorageBarrier(cmd);

                const uint32_t p_ssaa = profiler.beginPass(cmd, "ssaa_adaptive_4x4");
                ssaa_pass.dispatch(cmd, tlas_arr, ssaa_aux_img.view, diag_img.view, linear_img.view,
                                   spec, pc, scene.ssaa_doppler_thr);
                profiler.endPass(cmd, p_ssaa);

                core::transitionImage(cmd, ssaa_aux_img.image,
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }

            // Pass 3: Sparse HDDA Volumetric Emission Nebula (Wave32, 10 atomic lines)
            if (scene.enable_nebula) {
                linearStorageBarrier(cmd);
                const uint32_t p_neb = profiler.beginPass(cmd, "nebula_vdb_wave32");
                nebula_pass.dispatch(cmd, scene.camera, scene.nebula_box_min, scene.nebula_box_max,
                                     diag_img.view, linear_img.view, scene.nebula_gain, 0.06f);
                profiler.endPass(cmd, p_neb);
            }

            // Pass 4: Wave64 Star Catalog Culling & 16x16 Tiled Splatting
            if (scene.enable_star_cat) {
                linearStorageBarrier(cmd);
                const uint32_t p_star = profiler.beginPass(cmd, "star_catalog_wave64");
                star_pipe.dispatch(cmd, scene.camera, bb_lut_img.view, bb_sampler,
                                   diag_img.view, linear_img.view, 1e-22f, scene.star_gain_scale);
                profiler.endPass(cmd, p_star);
            }

            if (need_diag_read) {
                core::transitionImage(cmd, diag_img.image,
                                      VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            }

            // Pass 5: Full M4 HDR Post-Processing (64-stop EV Histogram + Stockham FFT Bloom + ACES RGC/AgX)
            core::transitionImage(cmd, linear_img.image,
                                  VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

            post_hdr.dispatch(cmd, &profiler, linear_img.view, srgb_img.view, post_cfg);

            core::transitionImage(cmd, linear_img.image,
                                  VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        });

        out.timings           = profiler.resolve();
        out.active_ssaa_tiles = scene.enable_ssaa ? ssaa_pass.readbackActiveTileCount() : 0u;
        out.star_stats        = scene.enable_star_cat ? star_pipe.readbackStats() : render::StarPipelineStats{};

        bool rb_ok = sub_ok && core::readbackDeviceBuffer(ctx, probe_buf, &out.probe, sizeof(out.probe));
        if (rb_ok && readback_images) {
            const size_t npix = static_cast<size_t>(opts.width) * opts.height;
            out.linear.resize(npix * 4);
            out.diag.resize(npix * 4);
            out.srgb.resize(npix * 4);
            rb_ok = core::readbackImage2D(ctx, linear_img, VK_IMAGE_LAYOUT_GENERAL,
                                          out.linear.data(), out.linear.size() * sizeof(float))
                 && core::readbackImage2D(ctx, diag_img, VK_IMAGE_LAYOUT_GENERAL,
                                          out.diag.data(), out.diag.size() * sizeof(float))
                 && core::readbackImage2D(ctx, srgb_img, VK_IMAGE_LAYOUT_GENERAL,
                                          out.srgb.data(), out.srgb.size() * sizeof(uint8_t));
        }

        core::destroyBuffer(ctx, mg_buf);
        core::destroyBuffer(ctx, star_buf);
        core::destroyBuffer(ctx, sph_buf);
        return rb_ok;
    };

    VerifyReport report{};
    report.device            = ctx.limits();
    report.vram_allocated_mb = queryAllocatedVramMB(ctx);
    report.all_passed        = true;

    const bool run_g1   = (opts.gate == "all" || opts.gate == "sanity"   || opts.gate == "1");
    const bool run_g2   = (opts.gate == "all" || opts.gate == "deadstop" || opts.gate == "2");
    const bool run_g3   = (opts.gate == "all" || opts.gate == "terrell"  || opts.gate == "3");
    const bool run_g4   = (opts.gate == "all" || opts.gate == "extreme"  || opts.gate == "4");
    const bool run_g5   = (opts.gate == "all" || opts.gate == "rindler"  || opts.gate == "5");
    const bool run_fp64 = opts.run_fp64_bench || (opts.gate == "fp64bench");
    const bool run_perf = opts.run_perf_bench || (opts.gate == "perfbench");

    auto printTimings = [](const std::vector<core::PassTiming>& timings) {
        for (const auto& pt : timings) {
            std::fprintf(stdout, "         GPU pass %-22s: %.3f ms\n", pt.name.c_str(), pt.milliseconds);
        }
    };

    if (run_g1) {
        const auto fft_rep = post_hdr.runIntegritySelfTests();
        const auto scene = buildGate1SanityScene(opts.width, opts.height, cube_blas_idx);
        SceneExecOutput out;
        if (!executeScene(scene, out)) {
            report.all_passed = false;
        } else {
            report.vram_allocated_mb = std::max(report.vram_allocated_mb, queryAllocatedVramMB(ctx));
            auto tile = evaluateGate1Sanity(scene, out.linear, out.diag, out.srgb,
                                            out.active_ssaa_tiles, out.star_stats, fft_rep,
                                            report.vram_allocated_mb, ctx.validationErrorCount(), out.timings);
            std::fprintf(stdout, "[verify] %s -> %s (%s)\n",
                         tile.title.c_str(), tile.passed ? "PASS" : "FAIL", tile.subtitle.c_str());
            printTimings(out.timings);
            report.all_passed = report.all_passed && tile.passed;
            report.tiles.push_back(std::move(tile));
        }
    }

    if (run_g2) {
        const auto scene = buildGate2DeadStopScene(opts.width, opts.height, cube_blas_idx);
        SceneExecOutput out;
        if (!executeScene(scene, out)) {
            report.all_passed = false;
        } else {
            auto tile = evaluateGate2DeadStop(scene, out.linear, out.diag, out.srgb,
                                              ctx.validationErrorCount(), out.timings);
            std::fprintf(stdout, "[verify] %s -> %s (%s)\n",
                         tile.title.c_str(), tile.passed ? "PASS" : "FAIL", tile.subtitle.c_str());
            printTimings(out.timings);
            report.all_passed = report.all_passed && tile.passed;
            report.tiles.push_back(std::move(tile));
        }
    }

    if (run_g3) {
        const auto scene = buildGate3TerrellPenroseScene(opts.width, opts.height);
        SceneExecOutput out;
        if (!executeScene(scene, out)) {
            report.all_passed = false;
        } else {
            auto tile = evaluateGate3TerrellPenrose(scene, out.linear, out.diag, out.srgb,
                                                    out.active_ssaa_tiles, ctx.validationErrorCount(), out.timings);
            std::fprintf(stdout, "[verify] %s -> %s (%s)\n",
                         tile.title.c_str(), tile.passed ? "PASS" : "FAIL", tile.subtitle.c_str());
            printTimings(out.timings);
            report.all_passed = report.all_passed && tile.passed;
            report.tiles.push_back(std::move(tile));
        }
    }

    if (run_g4) {
        const std::array<std::pair<double, double>, 3> cfgs = {{
            {147.0,     1.0},
            {1060.0,    0.5},
            {7071.067811865475, 0.15}, // beta = 0.99999999 exact, telephoto 0.15 deg sweep
        }};
        std::vector<ExtremeGammaSnapshot> snaps;
        std::vector<uint8_t> showcase_srgb;
        std::vector<core::PassTiming> showcase_timings;
        bool ok_all = true;

        for (size_t i = 0; i < cfgs.size(); ++i) {
            const auto scene = buildGate4ExtremeGammaScene(opts.width, opts.height, cfgs[i].first, cfgs[i].second);
            SceneExecOutput out;
            if (!executeScene(scene, out, true)) {
                ok_all = false;
                break;
            }
            uint64_t nans = 0, infs = 0;
            for (float v : out.linear) {
                if (std::isnan(v)) ++nans;
                else if (std::isinf(v)) ++infs;
            }
            snaps.push_back({cfgs[i].first, cfgs[i].second, std::move(out.linear), nans, infs});
            if (i == 2) {
                showcase_srgb    = std::move(out.srgb);
                showcase_timings = std::move(out.timings);
            }
        }

        if (!ok_all) {
            report.all_passed = false;
        } else {
            auto tile = evaluateGate4ExtremeGamma(opts.width, opts.height, snaps,
                                                  showcase_srgb, ctx.validationErrorCount(), showcase_timings);
            std::fprintf(stdout, "[verify] %s -> %s (%s)\n",
                         tile.title.c_str(), tile.passed ? "PASS" : "FAIL", tile.subtitle.c_str());
            printTimings(showcase_timings);
            report.all_passed = report.all_passed && tile.passed;
            report.tiles.push_back(std::move(tile));
        }
    }

    if (run_g5) {
        const std::array<double, 6> taus = {0.0, 0.5, 1.0, 2.0, 3.0, 5.0};
        std::vector<RindlerProbeMeasurement> meas;
        std::vector<float> showcase_lin;
        std::vector<uint8_t> showcase_srgb;
        std::vector<core::PassTiming> showcase_timings;
        bool ok_all = true;

        for (double tau : taus) {
            const auto scene = buildGate5RindlerSnapshotScene(opts.width, opts.height, tau);
            SceneExecOutput out;
            const bool is_showcase = (std::abs(tau - 1.0) < 1e-6);
            if (!executeScene(scene, out, true)) {
                ok_all = false;
                break;
            }
            uint64_t nans = 0, infs = 0;
            for (float v : out.linear) {
                if (std::isnan(v)) ++nans;
                else if (std::isinf(v)) ++infs;
            }
            meas.push_back({tau, out.probe, nans, infs});
            if (is_showcase) {
                showcase_lin     = std::move(out.linear);
                showcase_srgb    = std::move(out.srgb);
                showcase_timings = std::move(out.timings);
            }
        }

        if (!ok_all) {
            report.all_passed = false;
        } else {
            auto tile = evaluateGate5Rindler(opts.width, opts.height, meas,
                                             showcase_lin, showcase_srgb,
                                             ctx.validationErrorCount(), showcase_timings);
            std::fprintf(stdout, "[verify] %s -> %s (%s)\n",
                         tile.title.c_str(), tile.passed ? "PASS" : "FAIL", tile.subtitle.c_str());
            printTimings(showcase_timings);
            report.all_passed = report.all_passed && tile.passed;
            report.tiles.push_back(std::move(tile));
        }
    }

    if (run_fp64) {
        constexpr uint32_t k4kW = 3840, k4kH = 2160;
        auto lin4k = core::createImage2D(ctx, k4kW, k4kH, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        auto dig4k = core::createImage2D(ctx, k4kW, k4kH, VK_FORMAT_R32G32B32A32_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);
        auto aux4k = core::createImage2D(ctx, k4kW, k4kH, VK_FORMAT_R16G16_SFLOAT, VK_IMAGE_USAGE_STORAGE_BIT);

        ctx.immediateSubmit([&](VkCommandBuffer cmd) {
            core::transitionImage(cmd, lin4k.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            core::transitionImage(cmd, dig4k.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            core::transitionImage(cmd, aux4k.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                  VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                  VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
        });

        bvh.buildTlas({});
        const auto tlas_arr = bvh.tlasArray();

        auto benchMode = [&](int gate_mode) -> double {
            physics::CameraConfig cam{};
            cam.width              = k4kW;
            cam.height             = k4kH;
            cam.vfov_deg           = 60.0;
            cam.rapidity_eta       = std::acosh(100.0);
            cam.velocity_dir       = {0.0, 0.0, -1.0};
            cam.scene_mode         = 1u;
            cam.fp64_gate_override = gate_mode;
            const auto pc = physics::buildCameraBoostPC(cam, 0, 0, 0, 0, false, 0, 0, 0);

            std::vector<double> times;
            for (int it = 0; it < 8; ++it) {
                ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                    profiler.reset(cmd);
                    const uint32_t p = profiler.beginPass(cmd, "fp64_bench");
                    primary_pass.dispatch(cmd, tlas_arr, lin4k.view, dig4k.view, aux4k.view, spec, pc);
                    profiler.endPass(cmd, p);
                });
                const auto res = profiler.resolve();
                if (it >= 2 && !res.empty()) times.push_back(res[0].milliseconds);
            }
            std::sort(times.begin(), times.end());
            return times.empty() ? 999.0 : times[times.size() / 2];
        };

        const double t_fp32_ms   = benchMode(0);
        const double t_gated_ms  = benchMode(1);
        const double t_full64_ms = benchMode(2);
        const double fp64_delta  = std::max(0.0, t_gated_ms - t_fp32_ms);
        const bool   budget_ok   = (fp64_delta < 0.20);

        std::fprintf(stdout,
                     "[fp64bench 4K 3840x2160 gamma=100 FOV=60deg]\n"
                     "  CF-FP32 (gate=0)        : %.3f ms\n"
                     "  Wave-gated FP64 (gate=1): %.3f ms  (FP64 delta = %.3f ms | budget < 0.200 ms -> %s)\n"
                     "  Full-screen FP64(gate=2): %.3f ms\n",
                     t_fp32_ms, t_gated_ms, fp64_delta, budget_ok ? "PASS" : "FAIL", t_full64_ms);

        report.all_passed = report.all_passed && budget_ok;
        core::destroyImage(ctx, aux4k);
        core::destroyImage(ctx, dig4k);
        core::destroyImage(ctx, lin4k);
    }

    // Milestone 5 Empirical Throughput Benchmark: 1440p (<= 6.94 ms / >= 144 FPS) & 4K (<= 16.67 ms / >= 60 FPS)
    if (run_perf) {
        auto benchResolution = [&](uint32_t bw, uint32_t bh, double target_ms, const char* label) -> bool {
            auto b_lin  = core::createImage2D(ctx, bw, bh, VK_FORMAT_R32G32B32A32_SFLOAT,
                                              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            auto b_diag = core::createImage2D(ctx, bw, bh, VK_FORMAT_R32G32B32A32_SFLOAT,
                                              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            auto b_aux  = core::createImage2D(ctx, bw, bh, VK_FORMAT_R16G16_SFLOAT,
                                              VK_IMAGE_USAGE_STORAGE_BIT | VK_IMAGE_USAGE_SAMPLED_BIT);
            auto b_disp = core::createImage2D(ctx, bw, bh, VK_FORMAT_R8G8B8A8_UNORM,
                                              VK_IMAGE_USAGE_STORAGE_BIT);

            ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                core::transitionImage(cmd, b_lin.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                      VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                core::transitionImage(cmd, b_diag.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                      VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                core::transitionImage(cmd, b_aux.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                      VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                core::transitionImage(cmd, b_disp.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_GENERAL,
                                      VK_PIPELINE_STAGE_2_NONE, VK_ACCESS_2_NONE,
                                      VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
            });

            const auto scene = buildGate1SanityScene(bw, bh, cube_blas_idx);
            bvh.buildTlas(scene.instances);
            std::vector<physics::MovingTlasGroup> gpu_mgs;
            bvh.buildMovingTlasGroups(scene.moving_groups, scene.camera.world_pos, gpu_mgs);

            auto sph_b = core::createBuffer(ctx, scene.spheres.size() * sizeof(physics::AnalyticSphere),
                                            VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                            VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
            core::uploadToDeviceBuffer(ctx, scene.spheres.data(), scene.spheres.size() * sizeof(physics::AnalyticSphere), sph_b);
            auto mg_b = core::createBuffer(ctx, gpu_mgs.size() * sizeof(physics::MovingTlasGroup),
                                           VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
                                           VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE, 0, true);
            core::uploadToDeviceBuffer(ctx, gpu_mgs.data(), gpu_mgs.size() * sizeof(physics::MovingTlasGroup), mg_b);

            const auto pc = physics::buildCameraBoostPC(
                scene.camera, sph_b.bda, static_cast<uint32_t>(scene.spheres.size()),
                0, 0, bvh.hasTlas(), mg_b.bda, static_cast<uint32_t>(gpu_mgs.size()), probe_buf.bda);
            const auto tlas_arr = bvh.tlasArray();
            const render::PostHdrSettings post_cfg{
                bw, bh, scene.tonemap_exposure, 1.0f, 0.08f, 100.0f,
                render::ColorPipelineMode::AcesRgcExpandedCyan_AgX, render::OutputEncoding::Srgb, true};

            std::vector<double> totals;
            std::vector<core::PassTiming> last_timings;
            for (int it = 0; it < 10; ++it) {
                ctx.immediateSubmit([&](VkCommandBuffer cmd) {
                    profiler.reset(cmd);
                    auto lb = [](VkCommandBuffer c) {
                        VkMemoryBarrier2 b{VK_STRUCTURE_TYPE_MEMORY_BARRIER_2, nullptr,
                                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                           VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT,
                                           VK_ACCESS_2_SHADER_STORAGE_READ_BIT | VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT};
                        VkDependencyInfo d{VK_STRUCTURE_TYPE_DEPENDENCY_INFO, nullptr, 0, 1, &b, 0, nullptr, 0, nullptr};
                        vkCmdPipelineBarrier2(c, &d);
                    };

                    const uint32_t p1 = profiler.beginPass(cmd, "primary_ray_wave32");
                    primary_pass.dispatch(cmd, tlas_arr, b_lin.view, b_diag.view, b_aux.view, spec, pc);
                    profiler.endPass(cmd, p1);

                    core::transitionImage(cmd, b_diag.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                    core::transitionImage(cmd, b_aux.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);
                    lb(cmd);

                    const uint32_t p2 = profiler.beginPass(cmd, "ssaa_adaptive_4x4");
                    ssaa_pass.dispatch(cmd, tlas_arr, b_aux.view, b_diag.view, b_lin.view, spec, pc, 20.0f);
                    profiler.endPass(cmd, p2);

                    lb(cmd);
                    const uint32_t p3 = profiler.beginPass(cmd, "nebula_vdb_wave32");
                    nebula_pass.dispatch(cmd, scene.camera, scene.nebula_box_min, scene.nebula_box_max,
                                         b_diag.view, b_lin.view, scene.nebula_gain, 0.06f);
                    profiler.endPass(cmd, p3);

                    lb(cmd);
                    const uint32_t p4 = profiler.beginPass(cmd, "star_catalog_wave64");
                    star_pipe.dispatch(cmd, scene.camera, bb_lut_img.view, bb_sampler,
                                       b_diag.view, b_lin.view, 1e-22f, scene.star_gain_scale);
                    profiler.endPass(cmd, p4);

                    core::transitionImage(cmd, b_aux.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                    core::transitionImage(cmd, b_diag.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                    core::transitionImage(cmd, b_lin.image, VK_IMAGE_LAYOUT_GENERAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT);

                    post_hdr.dispatch(cmd, &profiler, b_lin.view, b_disp.view, post_cfg);

                    core::transitionImage(cmd, b_lin.image, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_IMAGE_LAYOUT_GENERAL,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_SAMPLED_READ_BIT,
                                          VK_PIPELINE_STAGE_2_COMPUTE_SHADER_BIT, VK_ACCESS_2_SHADER_STORAGE_WRITE_BIT);
                });
                auto t = profiler.resolve();
                if (it >= 2) {
                    double sum = 0.0;
                    for (const auto& pt : t) sum += pt.milliseconds;
                    totals.push_back(sum);
                    last_timings = std::move(t);
                }
            }
            std::sort(totals.begin(), totals.end());
            const double med_ms = totals[totals.size() / 2];
            const double fps    = 1000.0 / std::max(med_ms, 1e-6);
            const bool   ok     = (med_ms <= target_ms);

            std::fprintf(stdout, "[perfbench %s %ux%u] Median Total = %.3f ms (%.1f FPS) | target <= %.2f ms -> %s\n",
                         label, bw, bh, med_ms, fps, target_ms, ok ? "PASS" : "FAIL");
            for (const auto& pt : last_timings) {
                std::fprintf(stdout, "         %-22s: %.3f ms\n", pt.name.c_str(), pt.milliseconds);
            }

            core::destroyBuffer(ctx, mg_b);
            core::destroyBuffer(ctx, sph_b);
            core::destroyImage(ctx, b_disp);
            core::destroyImage(ctx, b_aux);
            core::destroyImage(ctx, b_diag);
            core::destroyImage(ctx, b_lin);
            return ok;
        };

        const bool ok_1440p = benchResolution(2560, 1440, 6.94,  "1440p");
        const bool ok_4k    = benchResolution(3840, 2160, 16.67, "4K");
        report.all_passed   = report.all_passed && ok_1440p && ok_4k;
    }

    report.vvl_errors   = ctx.validationErrorCount();
    report.vvl_warnings = ctx.validationWarningCount();
    report.vvl_messages = ctx.validationMessages();
    report.all_passed   = report.all_passed && (report.vvl_errors == 0);

    writeVerificationArtifacts(opts.output_dir, report);

    profiler.shutdown();
    post_hdr.shutdown();
    nebula_pass.shutdown();
    star_pipe.shutdown();
    ssaa_pass.shutdown();
    primary_pass.shutdown();
    atmo_lut.shutdown();
    bvh.shutdown();
    core::destroyBuffer(ctx, probe_buf);
    vkDestroySampler(ctx.device(), sky_sampler, nullptr);
    vkDestroySampler(ctx.device(), surf_sampler, nullptr);
    vkDestroySampler(ctx.device(), bb_sampler, nullptr);
    core::destroyImage(ctx, surf_tex_img);
    core::destroyImage(ctx, dust_oct_img);
    core::destroyImage(ctx, cmb_oct_img);
    core::destroyImage(ctx, mat16_img);
    core::destroyImage(ctx, bb_lut_img);
    core::destroyImage(ctx, srgb_img);
    core::destroyImage(ctx, ssaa_aux_img);
    core::destroyImage(ctx, diag_img);
    core::destroyImage(ctx, linear_img);

    const uint32_t final_vvl_errs = ctx.validationErrorCount();
    ctx.shutdown();

    if (final_vvl_errs > 0) {
        std::fprintf(stderr, "[headless_verify] Detected %u VVL errors during execution/shutdown!\n", final_vvl_errs);
        return 1;
    }

    std::fprintf(stdout, "[headless_verify] OVERALL RESULT: %s (VVL errors=%u, warnings=%u, VRAM=%.1f MB)\n",
                 report.all_passed ? "PASS" : "FAIL", report.vvl_errors, report.vvl_warnings,
                 report.vram_allocated_mb);
    return report.all_passed ? 0 : 1;
}

} // namespace relsim::verify
