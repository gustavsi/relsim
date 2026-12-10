#pragma once

#include <cstdint>
#include <string>

namespace relsim::verify {

struct HeadlessVerifyOptions {
    uint32_t    width          = 1280;
    uint32_t    height         = 720;
    std::string gate           = "all"; // "all", "sanity", "deadstop", "terrell", "extreme", "rindler", "fp64bench", "perfbench"
    std::string output_dir     = "artifacts";
    bool        enable_vvl     = true;
    bool        run_fp64_bench = false;
    bool        run_perf_bench = false; // 1440p (>=144 FPS) & 4K (>=60 FPS) full-pipeline RX 9060 XT benchmark
};

// Run zero-WSI Vulkan 1.4 verification suite; returns 0 on PASS, non-zero on FAIL
int runHeadlessVerify(const HeadlessVerifyOptions& opts);

} // namespace relsim::verify
