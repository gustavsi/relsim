#include "verify/contact_sheet.hpp"

#include <algorithm>
#include <array>
#include <cctype>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>

#define STB_IMAGE_WRITE_IMPLEMENTATION
#include <stb_image_write.h>

#define TINYEXR_IMPLEMENTATION
#include <tinyexr.h>

namespace relsim::verify {

namespace {

// Minimal 5x7 uppercase ASCII bitmap font for crisp contact sheet labels
std::array<uint8_t, 7> glyph5x7(char c) {
    c = static_cast<char>(std::toupper(static_cast<unsigned char>(c)));
    switch (c) {
        case 'A': return {0x0E, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'B': return {0x1E, 0x11, 0x11, 0x1E, 0x11, 0x11, 0x1E};
        case 'C': return {0x0E, 0x11, 0x10, 0x10, 0x10, 0x11, 0x0E};
        case 'D': return {0x1E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x1E};
        case 'E': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x1F};
        case 'F': return {0x1F, 0x10, 0x10, 0x1E, 0x10, 0x10, 0x10};
        case 'G': return {0x0E, 0x11, 0x10, 0x17, 0x11, 0x11, 0x0F};
        case 'H': return {0x11, 0x11, 0x11, 0x1F, 0x11, 0x11, 0x11};
        case 'I': return {0x0E, 0x04, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case 'J': return {0x07, 0x02, 0x02, 0x02, 0x12, 0x12, 0x0C};
        case 'K': return {0x11, 0x12, 0x14, 0x18, 0x14, 0x12, 0x11};
        case 'L': return {0x10, 0x10, 0x10, 0x10, 0x10, 0x10, 0x1F};
        case 'M': return {0x11, 0x1B, 0x15, 0x15, 0x11, 0x11, 0x11};
        case 'N': return {0x11, 0x19, 0x15, 0x13, 0x11, 0x11, 0x11};
        case 'O': return {0x0E, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'P': return {0x1E, 0x11, 0x11, 0x1E, 0x10, 0x10, 0x10};
        case 'Q': return {0x0E, 0x11, 0x11, 0x11, 0x15, 0x12, 0x0D};
        case 'R': return {0x1E, 0x11, 0x11, 0x1E, 0x14, 0x12, 0x11};
        case 'S': return {0x0F, 0x10, 0x10, 0x0E, 0x01, 0x01, 0x1E};
        case 'T': return {0x1F, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04};
        case 'U': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x11, 0x0E};
        case 'V': return {0x11, 0x11, 0x11, 0x11, 0x11, 0x0A, 0x04};
        case 'W': return {0x11, 0x11, 0x11, 0x15, 0x15, 0x1B, 0x11};
        case 'X': return {0x11, 0x11, 0x0A, 0x04, 0x0A, 0x11, 0x11};
        case 'Y': return {0x11, 0x11, 0x0A, 0x04, 0x04, 0x04, 0x04};
        case 'Z': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x10, 0x1F};
        case '0': return {0x0E, 0x11, 0x13, 0x15, 0x19, 0x11, 0x0E};
        case '1': return {0x04, 0x0C, 0x04, 0x04, 0x04, 0x04, 0x0E};
        case '2': return {0x0E, 0x11, 0x01, 0x06, 0x08, 0x10, 0x1F};
        case '3': return {0x1E, 0x01, 0x01, 0x0E, 0x01, 0x01, 0x1E};
        case '4': return {0x02, 0x06, 0x0A, 0x12, 0x1F, 0x02, 0x02};
        case '5': return {0x1F, 0x10, 0x1E, 0x01, 0x01, 0x11, 0x0E};
        case '6': return {0x0E, 0x10, 0x1E, 0x11, 0x11, 0x11, 0x0E};
        case '7': return {0x1F, 0x01, 0x02, 0x04, 0x08, 0x08, 0x08};
        case '8': return {0x0E, 0x11, 0x11, 0x0E, 0x11, 0x11, 0x0E};
        case '9': return {0x0E, 0x11, 0x11, 0x0F, 0x01, 0x02, 0x0C};
        case '.': return {0x00, 0x00, 0x00, 0x00, 0x00, 0x06, 0x06};
        case ':': return {0x00, 0x06, 0x06, 0x00, 0x06, 0x06, 0x00};
        case '-': return {0x00, 0x00, 0x00, 0x1F, 0x00, 0x00, 0x00};
        case '=': return {0x00, 0x00, 0x1F, 0x00, 0x1F, 0x00, 0x00};
        case '/': return {0x01, 0x02, 0x02, 0x04, 0x08, 0x08, 0x10};
        case '%': return {0x19, 0x19, 0x02, 0x04, 0x08, 0x13, 0x13};
        case '(': return {0x02, 0x04, 0x08, 0x08, 0x08, 0x04, 0x02};
        case ')': return {0x08, 0x04, 0x02, 0x02, 0x02, 0x04, 0x08};
        case '[': return {0x0E, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0E};
        case ']': return {0x0E, 0x02, 0x02, 0x02, 0x02, 0x02, 0x0E};
        case ',': return {0x00, 0x00, 0x00, 0x00, 0x06, 0x04, 0x08};
        default:  return {0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00};
    }
}

void drawTextRGBA8(std::vector<uint8_t>& img, uint32_t w, uint32_t h,
                   uint32_t x0, uint32_t y0, const std::string& text,
                   uint8_t r, uint8_t g, uint8_t b, uint32_t scale = 2) {
    uint32_t cx = x0;
    for (char ch : text) {
        const auto rows = glyph5x7(ch);
        for (uint32_t row = 0; row < 7; ++row) {
            for (uint32_t col = 0; col < 5; ++col) {
                if ((rows[row] & (1u << (4u - col))) == 0) {
                    continue;
                }
                for (uint32_t sy = 0; sy < scale; ++sy) {
                    for (uint32_t sx = 0; sx < scale; ++sx) {
                        const uint32_t px = cx + col * scale + sx;
                        const uint32_t py = y0 + row * scale + sy;
                        if (px < w && py < h) {
                            const size_t idx = (static_cast<size_t>(py) * w + px) * 4;
                            img[idx + 0] = r;
                            img[idx + 1] = g;
                            img[idx + 2] = b;
                            img[idx + 3] = 255;
                        }
                    }
                }
            }
        }
        cx += 6 * scale;
    }
}

void fillRectRGBA8(std::vector<uint8_t>& img, uint32_t w, uint32_t h,
                   uint32_t x0, uint32_t y0, uint32_t rw, uint32_t rh,
                   uint8_t r, uint8_t g, uint8_t b) {
    const uint32_t x1 = std::min(w, x0 + rw);
    const uint32_t y1 = std::min(h, y0 + rh);
    for (uint32_t y = y0; y < y1; ++y) {
        for (uint32_t x = x0; x < x1; ++x) {
            const size_t idx = (static_cast<size_t>(y) * w + x) * 4;
            img[idx + 0] = r;
            img[idx + 1] = g;
            img[idx + 2] = b;
            img[idx + 3] = 255;
        }
    }
}

bool saveLinearExrRGBA32F(const std::string& path, uint32_t width, uint32_t height,
                          const std::vector<float>& rgba) {
    EXRHeader header;
    InitEXRHeader(&header);

    EXRImage image;
    InitEXRImage(&image);

    const size_t npix = static_cast<size_t>(width) * height;
    std::vector<float> ch_r(npix), ch_g(npix), ch_b(npix), ch_a(npix);
    for (size_t i = 0; i < npix; ++i) {
        ch_r[i] = rgba[i * 4 + 0];
        ch_g[i] = rgba[i * 4 + 1];
        ch_b[i] = rgba[i * 4 + 2];
        ch_a[i] = rgba[i * 4 + 3];
    }

    // EXR channels must be sorted alphabetically: A, B, G, R
    float* image_ptr[4] = {ch_a.data(), ch_b.data(), ch_g.data(), ch_r.data()};

    image.num_channels = 4;
    image.images       = reinterpret_cast<unsigned char**>(image_ptr);
    image.width        = static_cast<int>(width);
    image.height       = static_cast<int>(height);

    header.num_channels = 4;
    EXRChannelInfo channels[4];
    std::strncpy(channels[0].name, "A", 255);
    std::strncpy(channels[1].name, "B", 255);
    std::strncpy(channels[2].name, "G", 255);
    std::strncpy(channels[3].name, "R", 255);
    header.channels = channels;

    int pixel_types[4]           = {TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT,
                                    TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT};
    int requested_pixel_types[4] = {TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT,
                                    TINYEXR_PIXELTYPE_FLOAT, TINYEXR_PIXELTYPE_FLOAT};
    header.pixel_types           = pixel_types;
    header.requested_pixel_types = requested_pixel_types;
    header.compression_type      = TINYEXR_COMPRESSIONTYPE_ZIP;

    const char* err = nullptr;
    const int ret = SaveEXRImageToFile(&image, &header, path.c_str(), &err);
    if (ret != TINYEXR_SUCCESS) {
        std::fprintf(stderr, "[contact_sheet] Failed to save EXR %s: %s\n",
                     path.c_str(), err ? err : "unknown error");
        if (err) {
            FreeEXRErrorMessage(err);
        }
        return false;
    }
    return true;
}

} // namespace

bool writeVerificationArtifacts(const std::string& output_dir, const VerifyReport& report) {
    namespace fs = std::filesystem;
    std::error_code ec;
    fs::create_directories(output_dir, ec);

    // 1. Write JSON verification report
    nlohmann::json j;
    j["all_passed"]        = report.all_passed;
    j["vvl_errors"]        = report.vvl_errors;
    j["vvl_warnings"]      = report.vvl_warnings;
    j["vram_allocated_mb"] = report.vram_allocated_mb;
    j["device"] = {
        {"name", report.device.device_name},
        {"driver", report.device.driver_info},
        {"vulkan_api", std::to_string(report.device.api_version_major) + "."
                     + std::to_string(report.device.api_version_minor) + "."
                     + std::to_string(report.device.api_version_patch)},
        {"max_push_constants_bytes", report.device.max_push_constants_size},
        {"subgroup_size_range", {report.device.min_subgroup_size, report.device.max_subgroup_size}},
        {"preserve_nan_inf_f32", report.device.preserve_nan_inf_f32},
    };
    j["vvl_messages"] = report.vvl_messages;

    nlohmann::json gates_json = nlohmann::json::array();
    for (const auto& t : report.tiles) {
        nlohmann::json timings_json = nlohmann::json::object();
        for (const auto& pt : t.timings) {
            timings_json[pt.name] = pt.milliseconds;
        }
        gates_json.push_back({
            {"title", t.title},
            {"passed", t.passed},
            {"resolution", {t.width, t.height}},
            {"metrics", t.metrics},
            {"gpu_timings_ms", timings_json},
        });
    }
    j["gates"] = gates_json;

    const std::string json_path = (fs::path(output_dir) / "verify.json").string();
    {
        std::ofstream ofs(json_path);
        if (!ofs) {
            std::fprintf(stderr, "[contact_sheet] Failed to write %s\n", json_path.c_str());
            return false;
        }
        ofs << j.dump(2) << "\n";
    }

    if (report.tiles.empty()) {
        return true;
    }

    // 2. Compose contact sheet (up to 3 columns x 2 rows) for both sRGB PNG and linear RGBA32F EXR
    const uint32_t tile_w = report.tiles[0].width;
    const uint32_t tile_h = report.tiles[0].height;
    const uint32_t banner_h = 44;
    const uint32_t cols = std::min<uint32_t>(3u, static_cast<uint32_t>(report.tiles.size()));
    const uint32_t rows = (static_cast<uint32_t>(report.tiles.size()) + cols - 1u) / cols;

    const uint32_t sheet_w     = cols * tile_w;
    const uint32_t sheet_h_png = rows * (tile_h + banner_h);
    const uint32_t sheet_h_exr = rows * tile_h;

    std::vector<uint8_t> png_buf(static_cast<size_t>(sheet_w) * sheet_h_png * 4, 20);
    std::vector<float>   exr_buf(static_cast<size_t>(sheet_w) * sheet_h_exr * 4, 0.0f);

    for (size_t idx = 0; idx < report.tiles.size(); ++idx) {
        const auto& t = report.tiles[idx];
        const uint32_t col = static_cast<uint32_t>(idx) % cols;
        const uint32_t row = static_cast<uint32_t>(idx) / cols;

        const uint32_t ox = col * tile_w;
        const uint32_t oy_png = row * (tile_h + banner_h);
        const uint32_t oy_exr = row * tile_h;

        // Top status banner in PNG
        if (t.passed) {
            fillRectRGBA8(png_buf, sheet_w, sheet_h_png, ox, oy_png, tile_w, banner_h, 18, 52, 28);
        } else {
            fillRectRGBA8(png_buf, sheet_w, sheet_h_png, ox, oy_png, tile_w, banner_h, 90, 20, 20);
        }

        const std::string header = (t.passed ? "[PASS] " : "[FAIL] ") + t.title;
        drawTextRGBA8(png_buf, sheet_w, sheet_h_png, ox + 10, oy_png + 6, header, 240, 248, 240, 2);
        drawTextRGBA8(png_buf, sheet_w, sheet_h_png, ox + 10, oy_png + 26, t.subtitle, 200, 215, 225, 1);

        // Copy tile pixels
        const uint32_t copy_w = std::min(tile_w, t.width);
        const uint32_t copy_h = std::min(tile_h, t.height);
        for (uint32_t y = 0; y < copy_h; ++y) {
            std::memcpy(
                &png_buf[(static_cast<size_t>(oy_png + banner_h + y) * sheet_w + ox) * 4],
                &t.srgb_rgba8[(static_cast<size_t>(y) * t.width) * 4],
                static_cast<size_t>(copy_w) * 4);

            std::memcpy(
                &exr_buf[(static_cast<size_t>(oy_exr + y) * sheet_w + ox) * 4],
                &t.linear_rgba32f[(static_cast<size_t>(y) * t.width) * 4],
                static_cast<size_t>(copy_w) * 4 * sizeof(float));
        }
    }

    const std::string png_path = (fs::path(output_dir) / "contact_sheet_verify.png").string();
    const std::string exr_path = (fs::path(output_dir) / "contact_sheet_linear.exr").string();

    if (!stbi_write_png(png_path.c_str(), static_cast<int>(sheet_w), static_cast<int>(sheet_h_png),
                        4, png_buf.data(), static_cast<int>(sheet_w * 4))) {
        std::fprintf(stderr, "[contact_sheet] Failed to save PNG %s\n", png_path.c_str());
        return false;
    }

    if (!saveLinearExrRGBA32F(exr_path, sheet_w, sheet_h_exr, exr_buf)) {
        return false;
    }

    std::fprintf(stdout, "[contact_sheet] Wrote:\n  - %s\n  - %s\n  - %s\n",
                 json_path.c_str(), png_path.c_str(), exr_path.c_str());
    return true;
}

} // namespace relsim::verify
