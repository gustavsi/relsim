#include "render/atmosphere_lut.hpp"
#include "core/vk_context.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>

namespace relsim::render {

namespace {

// IEEE-754 float32 -> float16 converter for compact RGBA16F atmospheric LUT upload
uint16_t floatToHalf(float f) {
    uint32_t x;
    std::memcpy(&x, &f, sizeof(x));
    const uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        return static_cast<uint16_t>(sign);
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp to max finite FP16 (65504)
    }
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | (mant >> 13));
}

// Ozone absorption cross section shape across 100..4000 nm (Hartley UV 255 nm + Chappuis 600 nm)
double ozoneAbsorption(double wave_nm) {
    const double hartley  = 1.8e-4 * std::exp(-0.5 * std::pow((wave_nm - 255.0) / 32.0, 2.0));
    const double chappuis = 6.5e-7 * std::exp(-0.5 * std::pow((wave_nm - 600.0) / 55.0, 2.0));
    return hartley + chappuis;
}

} // namespace

AtmosphereLut16::~AtmosphereLut16() {
    shutdown();
}

bool AtmosphereLut16::init(const core::VulkanContext& ctx) {
    ctx_ = &ctx;

    constexpr uint32_t kW = 128; // view cosine mu_view
    constexpr uint32_t kH = 64;  // sun cosine mu_sun
    constexpr double kLambdaMin = 100.0;
    constexpr double kLambdaMax = 4000.0;
    const double dln = std::log(kLambdaMax / kLambdaMin) / 16.0;

    std::array<double, 16> beta_r{};
    std::array<double, 16> beta_m{};
    std::array<double, 16> beta_o{};
    for (int b = 0; b < 16; ++b) {
        const double lam_nm = kLambdaMin * std::exp((b + 0.5) * dln);
        // Rayleigh scattering proportional to lambda^-4 anchored at 550 nm (tau_R ~ 0.095)
        const double r_ratio = 550.0 / lam_nm;
        beta_r[b] = std::min(0.095 * std::pow(r_ratio, 4.0), 40.0);
        // Mie aerosols (Angstrom exponent 1.3)
        beta_m[b] = 0.025 * std::pow(r_ratio, 1.3);
        // Ozone optical depth (Hartley UV + Chappuis visible)
        beta_o[b] = ozoneAbsorption(lam_nm) * 1.2e4;
    }

    // Generate 4 packed RGBA16F textures (4 spectral bands each)
    for (int t = 0; t < 4; ++t) {
        std::vector<uint16_t> tex_f16(static_cast<size_t>(kW) * kH * 4);

        for (uint32_t y = 0; y < kH; ++y) {
            const double mu_sun = (static_cast<double>(y) + 0.5) / static_cast<double>(kH) * 2.0 - 1.0;
            const double airmass_sun = 1.0 / std::max(0.06, std::abs(mu_sun) + 0.12);

            for (uint32_t x = 0; x < kW; ++x) {
                const double mu_view = (static_cast<double>(x) + 0.5) / static_cast<double>(kW) * 2.0 - 1.0;
                // Grazing limb path length amplification (Chapman-like airmass)
                const double limb_factor = 1.0 / std::max(0.08, std::sqrt(std::max(1.0 - mu_view * mu_view, 0.0)) * 0.15 + std::abs(mu_view));
                const double cos_theta   = std::clamp(mu_view * mu_sun, -1.0, 1.0);
                const double phase_r     = 0.75 * (1.0 + cos_theta * cos_theta);
                constexpr double g       = 0.76;
                const double phase_m     = (1.0 - g * g) / std::pow(1.0 + g * g - 2.0 * g * cos_theta, 1.5);

                const size_t idx = (static_cast<size_t>(y) * kW + x) * 4;
                for (int c = 0; c < 4; ++c) {
                    const int b = t * 4 + c;
                    const double tau_ext = (beta_r[b] + beta_m[b] + beta_o[b]) * (0.5 * limb_factor + 0.5 * airmass_sun);
                    const double trans   = std::exp(-std::min(tau_ext, 40.0));
                    // Single + approximate multiple-scattering spectral radiance (Bruneton/Nishita)
                    const double scat_r  = beta_r[b] * phase_r * limb_factor * 0.25;
                    const double scat_m  = beta_m[b] * phase_m * limb_factor * 0.08;
                    const double rad     = (scat_r + scat_m) * trans * std::max(0.0, mu_sun + 0.25);
                    tex_f16[idx + c]     = floatToHalf(static_cast<float>(std::clamp(rad, 0.0, 32.0)));
                }
            }
        }

        lut_imgs_[t] = core::createImage2D(
            ctx, kW, kH, VK_FORMAT_R16G16B16A16_SFLOAT,
            VK_IMAGE_USAGE_SAMPLED_BIT | VK_IMAGE_USAGE_TRANSFER_DST_BIT);
        if (lut_imgs_[t].image == VK_NULL_HANDLE) {
            return false;
        }
        if (!core::uploadImage2D(ctx, tex_f16.data(), tex_f16.size() * sizeof(uint16_t), lut_imgs_[t])) {
            return false;
        }
    }

    VkSamplerCreateInfo sci{};
    sci.sType        = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
    sci.magFilter    = VK_FILTER_LINEAR;
    sci.minFilter    = VK_FILTER_LINEAR;
    sci.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    sci.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_EDGE;
    return vkCreateSampler(ctx.device(), &sci, nullptr, &sampler_) == VK_SUCCESS;
}

void AtmosphereLut16::shutdown() {
    if (!ctx_) return;
    if (sampler_ != VK_NULL_HANDLE) {
        vkDestroySampler(ctx_->device(), sampler_, nullptr);
        sampler_ = VK_NULL_HANDLE;
    }
    for (auto& img : lut_imgs_) {
        core::destroyImage(*ctx_, img);
    }
    ctx_ = nullptr;
}

} // namespace relsim::render
