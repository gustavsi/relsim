#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "core/timestamp_profiler.hpp"
#include "core/vk_context.hpp"

namespace relsim::verify {

struct GateTile {
    std::string          title;
    std::string          subtitle;
    bool                 passed = false;
    uint32_t             width  = 0;
    uint32_t             height = 0;
    std::vector<float>   linear_rgba32f; // width * height * 4
    std::vector<uint8_t> srgb_rgba8;     // width * height * 4
    nlohmann::json       metrics;
    std::vector<core::PassTiming> timings;
};

struct VerifyReport {
    bool                           all_passed        = false;
    uint32_t                       vvl_errors        = 0;
    uint32_t                       vvl_warnings      = 0;
    double                         vram_allocated_mb = 0.0;
    core::DeviceLimitsSummary      device{};
    std::vector<GateTile>          tiles;
    std::vector<std::string>       vvl_messages;
};

// Write artifacts/contact_sheet_verify.png, artifacts/contact_sheet_linear.exr, artifacts/verify.json
bool writeVerificationArtifacts(const std::string& output_dir, const VerifyReport& report);

} // namespace relsim::verify
