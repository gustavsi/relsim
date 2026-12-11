#pragma once

#include <filesystem>
#include <string>

namespace relsim::core {

// Installed packages carry assets/ and shaders/ next to the Linux executable.
// Developers can still run a preset's binary directly from the build tree.
struct RuntimePaths {
    std::string assets = RELSIM_ASSETS_DIR;
    std::string shaders = RELSIM_SHADER_DIR;

    RuntimePaths() {
        std::error_code ec;
        const auto exe = std::filesystem::read_symlink("/proc/self/exe", ec);
        if (ec) return;
        const auto root = exe.parent_path();
        if (std::filesystem::is_directory(root / "assets", ec) &&
            std::filesystem::is_directory(root / "shaders", ec)) {
            assets = (root / "assets").string();
            shaders = (root / "shaders").string();
        }
    }
};

} // namespace relsim::core
