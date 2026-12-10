#pragma once

#include <cstdint>
#include <string>

#include "core/swapchain_hdr.hpp"

namespace relsim::app {

struct InteractiveOptions {
    uint32_t           width        = 1920;
    uint32_t           height       = 1080;
    core::HdrForceMode hdr_mode     = core::HdrForceMode::Auto;
    bool               enable_vvl   = false;
    bool               vsync        = false;
    uint32_t           smoke_frames = 0; // > 0: render N real Wayland frames and exit cleanly
    std::string        output_dir   = "artifacts";
};

int runInteractiveApp(const InteractiveOptions& opts);

} // namespace relsim::app
