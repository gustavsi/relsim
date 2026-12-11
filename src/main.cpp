#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>

#include "app/interactive_app.hpp"
#include "verify/headless_runner.hpp"

namespace {

void printUsage(const char* argv0) {
    std::fprintf(stdout,
                 "Usage: %s [options]\n"
                 "  --headless                      Run without WSI/SDL3 (pure Vulkan 1.4 compute)\n"
                 "  --verify                        Execute deterministic physics & sanity gates (1..5)\n"
                 "  --gate=NAME                     all | sanity | deadstop | terrell | extreme | rindler | fp64bench | perfbench\n"
                 "  --fp64-bench                    Run 4K targeted FP64 timing audit (< 0.20 ms)\n"
                 "  --perf-bench                    Run 1440p (>=144 FPS) & 4K (>=60 FPS) RX 9060 XT benchmark\n"
                 "  --force-hdr-mode=MODE           auto | pq | scrgb | sdr (interactive Wayland HDR mode)\n"
                 "  --smoke-frames=N                Render N interactive Wayland/HDR frames and exit cleanly\n"
                 "  --vsync / --no-vsync            Toggle interactive VSync (default: on)\n"
                 "  --width=N                       Window/target width (default: 1280 headless, 1920 interactive)\n"
                 "  --height=N                      Window/target height (default: 720 headless, 1080 interactive)\n"
                 "  --output-dir=PATH               Artifacts output directory (default: artifacts)\n"
                 "  --vvl / --no-vvl                Explicitly enable or disable Vulkan Validation Layers\n"
                 "  --help                          Show this message\n",
                 argv0);
}

bool startsWith(const char* s, const char* prefix) {
    return std::strncmp(s, prefix, std::strlen(prefix)) == 0;
}

} // namespace

int main(int argc, char** argv) {
    bool headless   = false;
    bool verify     = false;
    bool width_set  = false;
    bool height_set = false;
    bool vvl_set    = false;

    relsim::verify::HeadlessVerifyOptions v_opts{};
    relsim::app::InteractiveOptions       i_opts{};
    v_opts.enable_vvl = (RELSIM_DEFAULT_VVL != 0);
    i_opts.enable_vvl = (RELSIM_DEFAULT_VVL != 0);

    for (int i = 1; i < argc; ++i) {
        const char* arg = argv[i];
        if (std::strcmp(arg, "--help") == 0 || std::strcmp(arg, "-h") == 0) {
            printUsage(argv[0]);
            return 0;
        } else if (std::strcmp(arg, "--headless") == 0) {
            headless = true;
        } else if (std::strcmp(arg, "--verify") == 0) {
            verify = true;
            if (!vvl_set) v_opts.enable_vvl = true;
        } else if (std::strcmp(arg, "--fp64-bench") == 0) {
            v_opts.run_fp64_bench = true;
        } else if (std::strcmp(arg, "--perf-bench") == 0) {
            v_opts.run_perf_bench = true;
        } else if (std::strcmp(arg, "--vsync") == 0) {
            i_opts.vsync = true;
        } else if (std::strcmp(arg, "--no-vsync") == 0) {
            i_opts.vsync = false;
        } else if (std::strcmp(arg, "--vvl") == 0) {
            vvl_set = true;
            v_opts.enable_vvl = true;
            i_opts.enable_vvl = true;
        } else if (std::strcmp(arg, "--no-vvl") == 0) {
            vvl_set = true;
            v_opts.enable_vvl = false;
            i_opts.enable_vvl = false;
        } else if (startsWith(arg, "--gate=")) {
            v_opts.gate = arg + std::strlen("--gate=");
        } else if (startsWith(arg, "--force-hdr-mode=")) {
            const char* m = arg + std::strlen("--force-hdr-mode=");
            if (std::strcmp(m, "pq") == 0)         i_opts.hdr_mode = relsim::core::HdrForceMode::Pq;
            else if (std::strcmp(m, "scrgb") == 0) i_opts.hdr_mode = relsim::core::HdrForceMode::ScRgb;
            else if (std::strcmp(m, "sdr") == 0)   i_opts.hdr_mode = relsim::core::HdrForceMode::Sdr;
            else                                   i_opts.hdr_mode = relsim::core::HdrForceMode::Auto;
        } else if (startsWith(arg, "--smoke-frames=")) {
            i_opts.smoke_frames = static_cast<uint32_t>(std::strtoul(arg + std::strlen("--smoke-frames="), nullptr, 10));
        } else if (startsWith(arg, "--width=")) {
            const uint32_t w = static_cast<uint32_t>(std::strtoul(arg + std::strlen("--width="), nullptr, 10));
            v_opts.width = w; i_opts.width = w; width_set = true;
        } else if (startsWith(arg, "--height=")) {
            const uint32_t h = static_cast<uint32_t>(std::strtoul(arg + std::strlen("--height="), nullptr, 10));
            v_opts.height = h; i_opts.height = h; height_set = true;
        } else if (startsWith(arg, "--output-dir=")) {
            v_opts.output_dir = arg + std::strlen("--output-dir=");
            i_opts.output_dir = v_opts.output_dir;
        } else {
            std::fprintf(stderr, "Unknown argument: %s\n", arg);
            printUsage(argv[0]);
            return 2;
        }
    }

    (void)width_set; (void)height_set;

    if (headless || verify) {
        return relsim::verify::runHeadlessVerify(v_opts);
    }

    return relsim::app::runInteractiveApp(i_opts);
}
