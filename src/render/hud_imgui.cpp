#include "render/hud_imgui.hpp"
#include "core/vk_context.hpp"
#include "core/runtime_paths.hpp"

#if RELSIM_HAS_SDL3
#include <SDL3/SDL.h>
#include <imgui.h>
#include <imgui_impl_sdl3.h>
#include <imgui_impl_vulkan.h>
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>

namespace relsim::render {

namespace {

#if RELSIM_HAS_SDL3
void formatRealDistanceKm(double km, char* out, size_t out_sz) {
    constexpr double kAuKm = 149597870.7;
    constexpr double kLyKm = 9.4607304725808e12;
    if (km < 1.0) {
        std::snprintf(out, out_sz, "%.0f m", km * 1000.0);
    } else if (km < 1000.0) {
        std::snprintf(out, out_sz, "%.1f km", km);
    } else if (km < 1.0e6) {
        std::snprintf(out, out_sz, "%.0f km", km);
    } else if (km < 0.05 * kAuKm) {
        std::snprintf(out, out_sz, "%.2fM km", km * 1e-6);
    } else if (km < 5000.0 * kAuKm) {
        std::snprintf(out, out_sz, "%.2f AU", km / kAuKm);
    } else {
        std::snprintf(out, out_sz, "%.2f ly", km / kLyKm);
    }
}

void drawGlowArc(ImDrawList* dl, ImVec2 center, float radius,
                 float a_min, float a_max, ImU32 col, float thickness, int segs = 36) {
    if (std::abs(a_max - a_min) < 1e-4f) return;
    dl->PathClear();
    dl->PathArcTo(center, radius, a_min, a_max, segs);
    dl->PathStroke(col, 0, thickness);
}

void drawSpaceshipCockpitOverlay(const HudControlState& ctrl, const HudTelemetry& tel) {
    // 3D PBR cockpit hull, titanium canopy ribs, curved glass, and MFD consoles are rendered in
    // linear HDR by CockpitPass (cockpit_3d.slang) before FFT Bloom & AgX.
    // Here we render a crisp Elite: Dangerous / Everspace 2 / No Man's Sky style holographic flight HUD!
    ImDrawList* dl = ImGui::GetForegroundDrawList();
    const float w = static_cast<float>(tel.hdr_info.extent.width);
    const float h = static_cast<float>(tel.hdr_info.extent.height);
    if (w < 128.0f || h < 128.0f) return;

    const auto& ck = tel.cockpit;
    const auto  rs = physics::stateFromRapidity(ctrl.rapidity_eta);
    const ImVec2 center(w * 0.5f, h * 0.5f);
    const float  min_dim = std::min(w, h);

    // Palette inspired by Elite: Dangerous / Everspace 2 (translucent holo cyan + warm amber accents)
    const ImU32 c_cyan       = IM_COL32( 88, 226, 255, 225);
    const ImU32 c_cyan_glow  = IM_COL32( 65, 200, 255,  65);
    const ImU32 c_cyan_dim   = IM_COL32( 88, 226, 255,  95);
    const ImU32 c_track      = IM_COL32( 20,  46,  64, 130);
    const ImU32 c_amber      = IM_COL32(255, 178,  66, 230);
    const ImU32 c_amber_glow = IM_COL32(255, 155,  45,  65);
    const ImU32 c_violet     = IM_COL32(165, 135, 255, 235);
    const ImU32 c_green      = IM_COL32( 95, 240, 175, 220);
    const ImU32 c_text_hi    = IM_COL32(215, 246, 255, 240);
    const ImU32 c_text_sub   = IM_COL32(130, 205, 228, 195);
    const ImU32 c_panel_bg   = IM_COL32(  8,  16,  26, 140);

    // ========================================================================
    // 1. TOP GALACTIC COMPASS TAPE (000..360 deg + N/E/S/W, Everspace 2 style)
    // ========================================================================
    {
        const float tape_w = std::min(w * 0.28f, 380.0f);
        const float tape_y = 26.0f;
        const float x0     = center.x - tape_w * 0.5f;
        const float x1     = center.x + tape_w * 0.5f;

        dl->AddRectFilled(ImVec2(x0 - 8.0f, tape_y - 12.0f), ImVec2(x1 + 8.0f, tape_y + 18.0f),
                          IM_COL32(6, 14, 24, 125), 5.0f);
        dl->AddLine(ImVec2(x0, tape_y + 14.0f), ImVec2(x1, tape_y + 14.0f), c_cyan_dim, 1.0f);

        const float px_per_deg = tape_w / 100.0f; // 100-degree visible compass window
        const float hdg = ck.ship_heading_deg;
        const int   deg_start = static_cast<int>(std::floor((hdg - 50.0f) / 5.0f)) * 5;
        for (int d = deg_start; d <= deg_start + 105; d += 5) {
            const float dx = static_cast<float>(d) - hdg;
            const float sx = center.x + dx * px_per_deg;
            if (sx < x0 + 4.0f || sx > x1 - 4.0f) continue;

            const int norm_d = ((d % 360) + 360) % 360;
            const bool major = (norm_d % 15) == 0;
            dl->AddLine(ImVec2(sx, tape_y + (major ? 4.0f : 9.0f)),
                        ImVec2(sx, tape_y + 14.0f),
                        major ? c_cyan : c_cyan_dim, major ? 1.5f : 1.0f);

            if ((norm_d % 45) == 0) {
                const char* card = (norm_d == 0)   ? "N"  : (norm_d == 45)  ? "NE"
                                 : (norm_d == 90)  ? "E"  : (norm_d == 135) ? "SE"
                                 : (norm_d == 180) ? "S"  : (norm_d == 225) ? "SW"
                                 : (norm_d == 270) ? "W"  : "NW";
                const ImVec2 tsz = ImGui::CalcTextSize(card);
                dl->AddText(ImVec2(sx - tsz.x * 0.5f, tape_y - 10.0f),
                            (norm_d % 90 == 0) ? c_amber : c_text_sub, card);
            }
        }
        // Center heading caret & numeric readout
        dl->AddTriangleFilled(ImVec2(center.x, tape_y + 16.0f),
                              ImVec2(center.x - 5.0f, tape_y + 23.0f),
                              ImVec2(center.x + 5.0f, tape_y + 23.0f), c_amber);
        char hbuf[16];
        std::snprintf(hbuf, sizeof(hbuf), "%03d", static_cast<int>(std::round(hdg)) % 360);
        const ImVec2 hsz = ImGui::CalcTextSize(hbuf);
        dl->AddRectFilled(ImVec2(center.x - hsz.x * 0.5f - 6.0f, tape_y + 24.0f),
                          ImVec2(center.x + hsz.x * 0.5f + 6.0f, tape_y + 24.0f + hsz.y + 2.0f),
                          c_panel_bg, 3.0f);
        dl->AddText(ImVec2(center.x - hsz.x * 0.5f, tape_y + 25.0f), c_text_hi, hbuf);
    }

    // ========================================================================
    // 2. CURVED DIEGETIC FLIGHT ARCS (LEFT: SPEED / VELOCITY, RIGHT: TIME DILATION)
    // ========================================================================
    {
        const float arc_r = min_dim * 0.255f;
        const float kPi   = 3.14159265f;

        // --- LEFT ARC: VELOCITY & RELATIVISTIC SPEEDOMETER (Elite / Everspace 2 signature) ---
        // Spans bottom-left (130 deg) up to top-left (230 deg) in ImGui screen coords (0=+X, +90=+Y)
        const float l_bot = 132.0f * (kPi / 180.0f);
        const float l_top = 228.0f * (kPi / 180.0f);

        // Background track + outer tick ring
        drawGlowArc(dl, center, arc_r, l_bot, l_top, c_track, 7.0f, 36);
        drawGlowArc(dl, center, arc_r + 6.5f, l_bot, l_top, c_cyan_dim, 1.0f, 36);

        // Speed fill: nonlinear perceptual scale so 0..0.9c AND 0.9..0.9999c are BOTH super expressive!
        const float beta_f = static_cast<float>(rs.beta);
        const float speed_frac = std::clamp(
            0.72f * std::sqrt(std::max(beta_f, 0.0f)) + 0.28f * std::min(static_cast<float>(ctrl.rapidity_eta) / 6.0f, 1.0f),
            0.0f, 1.0f);
        const ImU32 spd_col  = ck.reverse_flight ? c_amber
                             : (beta_f > 0.90f)  ? c_violet
                             : (ck.brake_lt > 0.1f) ? c_amber : c_cyan;
        const ImU32 spd_glow = (ck.reverse_flight || ck.brake_lt > 0.1f) ? c_amber_glow : c_cyan_glow;

        if (speed_frac > 0.004f) {
            const float a_fill = l_bot + (l_top - l_bot) * speed_frac;
            drawGlowArc(dl, center, arc_r, l_bot, a_fill, spd_glow, 13.0f, 32);
            drawGlowArc(dl, center, arc_r, l_bot, a_fill, spd_col,   4.5f, 32);
        }

        // Tick marks along left velocity arc
        for (int t = 0; t <= 8; ++t) {
            const float f   = static_cast<float>(t) / 8.0f;
            const float ang = l_bot + (l_top - l_bot) * f;
            const float ca = std::cos(ang), sa = std::sin(ang);
            const float len = (t % 2 == 0) ? 9.0f : 5.0f;
            dl->AddLine(ImVec2(center.x + ca * (arc_r - 4.0f), center.y + sa * (arc_r - 4.0f)),
                        ImVec2(center.x + ca * (arc_r - 4.0f - len), center.y + sa * (arc_r - 4.0f - len)),
                        (f <= speed_frac) ? spd_col : c_cyan_dim, (t % 2 == 0) ? 1.6f : 1.0f);
        }

        // Live RT/LT throttle impulse indicator caret on outer edge of left arc
        {
            const float thr_pos = std::clamp(speed_frac + (ck.throttle_rt - ck.brake_lt) * 0.14f, 0.0f, 1.0f);
            const float ang     = l_bot + (l_top - l_bot) * thr_pos;
            const float ca = std::cos(ang), sa = std::sin(ang);
            const ImVec2 tip(center.x + ca * (arc_r + 7.0f), center.y + sa * (arc_r + 7.0f));
            const ImVec2 b1 (center.x + ca * (arc_r + 15.0f) - sa * 4.5f, center.y + sa * (arc_r + 15.0f) + ca * 4.5f);
            const ImVec2 b2 (center.x + ca * (arc_r + 15.0f) + sa * 4.5f, center.y + sa * (arc_r + 15.0f) - ca * 4.5f);
            dl->AddTriangleFilled(tip, b1, b2, (ck.brake_lt > 0.05f) ? c_amber : c_cyan);
        }

        // Crisp VELOCITY Readout block beside the left arc (shows exact m/s, km/s, AND c!)
        {
            const double kms = rs.beta * 299792.458;
            char spd_main[48], spd_sub[48];
            if (kms < 1.0) {
                std::snprintf(spd_main, sizeof(spd_main), "%.0f m/s", kms * 1000.0);
                std::snprintf(spd_sub,  sizeof(spd_sub),  "%.6f c", rs.beta);
            } else if (rs.beta < 0.01) {
                std::snprintf(spd_main, sizeof(spd_main), "%.1f km/s", kms);
                std::snprintf(spd_sub,  sizeof(spd_sub),  "%.5f c", rs.beta);
            } else if (rs.beta < 0.999) {
                std::snprintf(spd_main, sizeof(spd_main), "%.3f c", rs.beta);
                std::snprintf(spd_sub,  sizeof(spd_sub),  "%.0f km/s", kms);
            } else {
                std::snprintf(spd_main, sizeof(spd_main), "%.6f c", rs.beta);
                std::snprintf(spd_sub,  sizeof(spd_sub),  "g = %.1f", rs.gamma);
            }

            const char* mode_tag = ck.reverse_flight         ? "REVERSE"
                                 : (ck.throttle_rt > 0.08f)  ? "MAIN DRIVE"
                                 : (ck.brake_lt > 0.08f)     ? "RETRO BRAKE"
                                 : ctrl.uncoupled_drift      ? "EINSTEIN DRIFT"
                                 : (rs.beta > 0.001)         ? "REL CRUISE"
                                                             : "STATION KEEP";

            const float rx = center.x - arc_r - 22.0f;
            const float ry = center.y - 26.0f;
            const ImVec2 s1 = ImGui::CalcTextSize(spd_main);
            const ImVec2 s2 = ImGui::CalcTextSize(spd_sub);
            const ImVec2 s3 = ImGui::CalcTextSize(mode_tag);
            const float  bw = std::max({s1.x, s2.x, s3.x, 86.0f}) + 18.0f;

            dl->AddRectFilled(ImVec2(rx - bw, ry - 4.0f), ImVec2(rx, ry + 54.0f), c_panel_bg, 5.0f);
            dl->AddLine(ImVec2(rx, ry - 4.0f), ImVec2(rx, ry + 54.0f), spd_col, 2.2f);
            dl->AddText(ImVec2(rx - s1.x - 9.0f, ry + 1.0f),  c_text_hi,  spd_main);
            dl->AddText(ImVec2(rx - s2.x - 9.0f, ry + 19.0f), c_text_sub, spd_sub);
            dl->AddText(ImVec2(rx - s3.x - 9.0f, ry + 36.0f), spd_col,    mode_tag);
        }

        // --- RIGHT ARC: EINSTEIN TIME DILATION & LORENTZ GAMMA ---
        // Spans bottom-right (+48 deg) up to top-right (-48 deg)
        const float r_bot =  48.0f * (kPi / 180.0f);
        const float r_top = -48.0f * (kPi / 180.0f);

        drawGlowArc(dl, center, arc_r, r_top, r_bot, c_track, 7.0f, 36);
        drawGlowArc(dl, center, arc_r + 6.5f, r_top, r_bot, c_cyan_dim, 1.0f, 36);

        // Log-scale gamma fill: gamma=1 -> 0%, gamma=2 -> 25%, gamma=10 -> 50%, gamma=1000 -> 100%
        const float g_frac = std::clamp(static_cast<float>(std::log10(std::max(rs.gamma, 1.0)) / 3.0), 0.0f, 1.0f);
        const ImU32 g_col  = (rs.gamma > 10.0) ? c_violet : (rs.gamma > 1.5) ? c_amber : c_green;
        const ImU32 g_glow = (rs.gamma > 1.5)  ? c_amber_glow : c_cyan_glow;
        if (g_frac > 0.004f) {
            const float a_fill = r_bot - (r_bot - r_top) * g_frac;
            drawGlowArc(dl, center, arc_r, a_fill, r_bot, g_glow, 13.0f, 32);
            drawGlowArc(dl, center, arc_r, a_fill, r_bot, g_col,   4.5f, 32);
        }

        for (int t = 0; t <= 8; ++t) {
            const float f   = static_cast<float>(t) / 8.0f;
            const float ang = r_bot - (r_bot - r_top) * f;
            const float ca = std::cos(ang), sa = std::sin(ang);
            const float len = (t % 2 == 0) ? 9.0f : 5.0f;
            dl->AddLine(ImVec2(center.x + ca * (arc_r - 4.0f), center.y + sa * (arc_r - 4.0f)),
                        ImVec2(center.x + ca * (arc_r - 4.0f - len), center.y + sa * (arc_r - 4.0f - len)),
                        (f <= g_frac) ? g_col : c_cyan_dim, (t % 2 == 0) ? 1.6f : 1.0f);
        }

        // Crisp EINSTEIN TIME DILATION Readout beside the right arc
        {
            char td_main[48], td_sub[48], td_dist[48];
            if (rs.gamma < 100.0) {
                std::snprintf(td_main, sizeof(td_main), "1s = %.2fs", rs.gamma);
            } else {
                std::snprintf(td_main, sizeof(td_main), "1s = %.0fs", rs.gamma);
            }
            std::snprintf(td_sub,  sizeof(td_sub),  "TIME DILATION");
            char d_flown[32];
            formatRealDistanceKm(ck.distance_travelled, d_flown, sizeof(d_flown));
            std::snprintf(td_dist, sizeof(td_dist), "%s FLOWN", d_flown);

            const float lx = center.x + arc_r + 22.0f;
            const float ly = center.y - 26.0f;
            const ImVec2 s1 = ImGui::CalcTextSize(td_main);
            const ImVec2 s2 = ImGui::CalcTextSize(td_sub);
            const ImVec2 s3 = ImGui::CalcTextSize(td_dist);
            const float  bw = std::max({s1.x, s2.x, s3.x, 96.0f}) + 18.0f;

            dl->AddRectFilled(ImVec2(lx, ly - 4.0f), ImVec2(lx + bw, ly + 54.0f), c_panel_bg, 5.0f);
            dl->AddLine(ImVec2(lx, ly - 4.0f), ImVec2(lx, ly + 54.0f), g_col, 2.2f);
            dl->AddText(ImVec2(lx + 9.0f, ly + 1.0f),  c_text_hi,  td_main);
            dl->AddText(ImVec2(lx + 9.0f, ly + 19.0f), g_col,      td_sub);
            dl->AddText(ImVec2(lx + 9.0f, ly + 36.0f), c_text_sub, td_dist);
        }
    }

    // ========================================================================
    // 3. CENTRAL PITCH LADDER, EVERSPACE-STYLE STEERING VECTOR & RETROGRADE MARKER
    // ========================================================================
    {
        const float cr = std::cos(-ck.ship_roll_rad);
        const float sr = std::sin(-ck.ship_roll_rad);
        auto rotPt = [&](float lx, float ly) -> ImVec2 {
            return ImVec2(center.x + lx * cr - ly * sr,
                          center.y + lx * sr + ly * cr);
        };

        // Subtle moving pitch ladder (-15 / 0 / +15 deg)
        const float pitch_deg = ck.ship_pitch_rad * (180.0f / 3.14159265f);
        const float px_per_deg = min_dim * 0.0085f;
        for (int p_step = -30; p_step <= 30; p_step += 15) {
            const float ly = (pitch_deg - static_cast<float>(p_step)) * px_per_deg;
            if (std::abs(ly) > min_dim * 0.16f) continue;
            const float gap = (p_step == 0) ? 46.0f : 34.0f;
            const float w_r = (p_step == 0) ? 26.0f : 16.0f;
            const ImU32 col = (p_step == 0) ? c_cyan_dim : IM_COL32(88, 226, 255, 60);
            dl->AddLine(rotPt(-gap - w_r, ly), rotPt(-gap, ly), col, 1.2f);
            dl->AddLine(rotPt( gap,       ly), rotPt( gap + w_r, ly), col, 1.2f);
        }

        // Active stick turn deflection arrow (Everspace 2 feel!)
        const float s_mag = std::hypot(ck.steer_x, ck.steer_y);
        if (s_mag > 0.08f) {
            const float sgn = ctrl.invert_pitch ? 1.0f : -1.0f;
            const ImVec2 tip(center.x + ck.steer_x * 42.0f, center.y - sgn * ck.steer_y * 42.0f);
            dl->AddLine(center, tip, c_cyan_dim, 1.5f);
            dl->AddCircleFilled(tip, 3.0f, c_cyan);
        }

        // Amber Retrograde Marker (-X-) when looking backward or in Einstein Drift flip-and-burn!
        if (ck.retrograde_visible && rs.beta > 0.008) {
            const ImVec2 rv(ck.retrograde_sx, ck.retrograde_sy);
            dl->AddCircle(rv, 8.0f, c_amber, 20, 1.6f);
            dl->AddLine(ImVec2(rv.x - 5.5f, rv.y - 5.5f), ImVec2(rv.x + 5.5f, rv.y + 5.5f), c_amber, 1.6f);
            dl->AddLine(ImVec2(rv.x - 5.5f, rv.y + 5.5f), ImVec2(rv.x + 5.5f, rv.y - 5.5f), c_amber, 1.6f);
            dl->AddText(ImVec2(rv.x + 12.0f, rv.y - 6.0f), c_amber, "RETRO");
        }
    }

    // ========================================================================
    // 4. 3D DIEGETIC NAV TARGET BRACKETS (No Man's Sky / Everspace 2 / Elite)
    // ========================================================================
    for (const auto& m : ck.nav_markers) {
        const ImU32 mcol = (m.kind == 0) ? c_amber
                         : (m.kind == 1) ? c_green
                                         : c_violet;
        if (m.on_screen) {
            const ImVec2 p(m.sx, m.sy);
            if (m.is_locked) {
                // Animated tactical corner lock brackets around target closest to crosshair!
                const float r = 20.0f;
                const float l = 7.0f;
                dl->AddLine(ImVec2(p.x - r, p.y - r), ImVec2(p.x - r + l, p.y - r), mcol, 2.0f);
                dl->AddLine(ImVec2(p.x - r, p.y - r), ImVec2(p.x - r, p.y - r + l), mcol, 2.0f);
                dl->AddLine(ImVec2(p.x + r, p.y - r), ImVec2(p.x + r - l, p.y - r), mcol, 2.0f);
                dl->AddLine(ImVec2(p.x + r, p.y - r), ImVec2(p.x + r, p.y - r + l), mcol, 2.0f);
                dl->AddLine(ImVec2(p.x - r, p.y + r), ImVec2(p.x - r + l, p.y + r), mcol, 2.0f);
                dl->AddLine(ImVec2(p.x - r, p.y + r), ImVec2(p.x - r, p.y + r - l), mcol, 2.0f);
                dl->AddLine(ImVec2(p.x + r, p.y + r), ImVec2(p.x + r - l, p.y + r), mcol, 2.0f);
                dl->AddLine(ImVec2(p.x + r, p.y + r), ImVec2(p.x + r, p.y + r - l), mcol, 2.0f);

                char dbuf[32], l1[80], l2[64];
                formatRealDistanceKm(m.dist_km, dbuf, sizeof(dbuf));
                std::snprintf(l1, sizeof(l1), "%s  •  %s", m.name.c_str(), dbuf);
                const char* d_lbl = (m.doppler > 1.03f) ? "BLUE" : (m.doppler < 0.97f) ? "RED" : "REST";
                std::snprintf(l2, sizeof(l2), "DOPPLER %.2fx %s", m.doppler, d_lbl);
                dl->AddText(ImVec2(p.x + r + 8.0f, p.y - 13.0f), c_text_hi, l1);
                dl->AddText(ImVec2(p.x + r + 8.0f, p.y +  2.0f), mcol,      l2);
            } else {
                // Compact diegetic diamond marker for unlocked star-system bodies
                const float d = 5.5f;
                const ImVec2 dia[4] = {
                    ImVec2(p.x, p.y - d), ImVec2(p.x + d, p.y),
                    ImVec2(p.x, p.y + d), ImVec2(p.x - d, p.y),
                };
                dl->AddPolyline(dia, 4, mcol, ImDrawFlags_Closed, 1.3f);
                char dbuf[32], tag[80];
                formatRealDistanceKm(m.dist_km, dbuf, sizeof(dbuf));
                std::snprintf(tag, sizeof(tag), "%s %s", m.name.c_str(), dbuf);
                dl->AddText(ImVec2(p.x + 9.0f, p.y - 7.0f), IM_COL32(190, 225, 240, 165), tag);
            }
        } else if (m.is_destination) {
            // Off-screen Home Jump Gate edge pointer so pilot NEVER gets lost in deep 3D space!
            const float pad = 42.0f;
            const float ex = std::clamp(m.sx, pad, w - pad);
            const float ey = std::clamp(m.sy, pad + 26.0f, h - pad - 30.0f);
            const float dx = m.sx - center.x;
            const float dy = m.sy - center.y;
            const float dn = std::max(std::hypot(dx, dy), 1e-4f);
            const float ux = dx / dn, uy = dy / dn;
            const ImVec2 tip(ex + ux * 9.0f, ey + uy * 9.0f);
            const ImVec2 b1 (ex - ux * 6.0f - uy * 6.0f, ey - uy * 6.0f + ux * 6.0f);
            const ImVec2 b2 (ex - ux * 6.0f + uy * 6.0f, ey - uy * 6.0f - ux * 6.0f);
            dl->AddTriangleFilled(tip, b1, b2, c_amber);
            char dbuf[32], htag[64];
            formatRealDistanceKm(m.dist_km, dbuf, sizeof(dbuf));
            std::snprintf(htag, sizeof(htag), "%s %s", m.name.c_str(), dbuf);
            dl->AddText(ImVec2(ex - 36.0f, ey + 11.0f), c_amber, htag);
        }
    }

    // ========================================================================
    // 5. PLANETARY ORBITAL APPROACH / ATMOSPHERIC ENTRY LADDER & SCANNER RING
    // ========================================================================
    if (ck.in_orbital_mode) {
        const float px = center.x;
        const float py = center.y + min_dim * 0.21f;
        char alt_str[32], orb_l1[96], orb_l2[96];
        formatRealDistanceKm(ck.altitude_km, alt_str, sizeof(alt_str));
        const char* phase = (ck.reentry_heat > 0.12f) ? "THERMAL RE-ENTRY"
                          : ck.in_atmosphere          ? "ATMOSPHERIC FLIGHT"
                                                      : "ORBITAL APPROACH";
        const ImU32 pcol  = (ck.reentry_heat > 0.12f) ? IM_COL32(255, 115, 45, 240)
                          : ck.in_atmosphere          ? c_cyan : c_green;
        std::snprintf(orb_l1, sizeof(orb_l1), "%s  •  %s", phase, ck.nearest_body.c_str());
        std::snprintf(orb_l2, sizeof(orb_l2), "ALT %s   |   V/S %+.1f km/s   |   %.2f G",
                      alt_str, ck.vert_speed_kms, ck.local_gravity_g);
        const ImVec2 s1 = ImGui::CalcTextSize(orb_l1);
        const ImVec2 s2 = ImGui::CalcTextSize(orb_l2);
        const float  bw = std::max(s1.x, s2.x) + 28.0f;
        dl->AddRectFilled(ImVec2(px - bw * 0.5f, py - 4.0f), ImVec2(px + bw * 0.5f, py + 38.0f), c_panel_bg, 6.0f);
        dl->AddRect(ImVec2(px - bw * 0.5f, py - 4.0f), ImVec2(px + bw * 0.5f, py + 38.0f), pcol, 6.0f, 0, 1.3f);
        dl->AddText(ImVec2(px - s1.x * 0.5f, py),        pcol,      orb_l1);
        dl->AddText(ImVec2(px - s2.x * 0.5f, py + 18.0f), c_text_hi, orb_l2);
    }

    // Active Discovery Scanner progress ring around center crosshair
    if (ck.scanning_active) {
        const float kPi = 3.14159265f;
        const float sr  = 34.0f;
        drawGlowArc(dl, center, sr, -0.5f * kPi, -0.5f * kPi + 2.0f * kPi * ck.scan_progress, c_cyan, 2.8f, 32);
        char sbuf[96];
        std::snprintf(sbuf, sizeof(sbuf), "SCANNING %s  %.0f%%",
                      ck.scan_target_name.c_str(), ck.scan_progress * 100.0f);
        const ImVec2 ssz = ImGui::CalcTextSize(sbuf);
        dl->AddText(ImVec2(center.x - ssz.x * 0.5f, center.y + sr + 8.0f), c_cyan, sbuf);
    }

    // Fuel Scooping Alert near Helios Prime
    if (ck.fuel_scoop > 0.05f) {
        char fbuf[64];
        std::snprintf(fbuf, sizeof(fbuf), "FUEL SCOOPING ACTIVE  •  FUEL %.0f%%", ck.fuel_pct);
        const ImVec2 fsz = ImGui::CalcTextSize(fbuf);
        const float  fy  = center.y - min_dim * 0.22f;
        dl->AddRectFilled(ImVec2(center.x - fsz.x * 0.5f - 12.0f, fy - 4.0f),
                          ImVec2(center.x + fsz.x * 0.5f + 12.0f, fy + fsz.y + 4.0f), c_panel_bg, 5.0f);
        dl->AddText(ImVec2(center.x - fsz.x * 0.5f, fy), c_amber, fbuf);
    }

    // Transient Elite Discovery / Contract Complete Notification Banner
    if (ck.banner_timer_s > 0.05f && !ck.banner_title.empty()) {
        const float alpha = std::clamp(ck.banner_timer_s * 1.4f, 0.0f, 1.0f);
        const ImU32 b_bg  = IM_COL32(8, 20, 32, static_cast<int>(195.0f * alpha));
        const ImU32 b_hi  = IM_COL32(255, 198, 86, static_cast<int>(245.0f * alpha));
        const ImU32 b_sub = IM_COL32(195, 240, 255, static_cast<int>(230.0f * alpha));
        const ImVec2 s1 = ImGui::CalcTextSize(ck.banner_title.c_str());
        const ImVec2 s2 = ImGui::CalcTextSize(ck.banner_sub.c_str());
        const float  bw = std::max(s1.x, s2.x) + 34.0f;
        const float  by = 76.0f;
        dl->AddRectFilled(ImVec2(center.x - bw * 0.5f, by), ImVec2(center.x + bw * 0.5f, by + 44.0f), b_bg, 6.0f);
        dl->AddRect(ImVec2(center.x - bw * 0.5f, by), ImVec2(center.x + bw * 0.5f, by + 44.0f), b_hi, 6.0f, 0, 1.4f);
        dl->AddText(ImVec2(center.x - s1.x * 0.5f, by + 5.0f),  b_hi,  ck.banner_title.c_str());
        dl->AddText(ImVec2(center.x - s2.x * 0.5f, by + 23.0f), b_sub, ck.banner_sub.c_str());
    }

    // ========================================================================
    // 6. TOP-LEFT CONTROLS, TOP-RIGHT MISSION/CREDITS & BOTTOM-LEFT SHIP SYSTEMS
    // ========================================================================
    if (!ctrl.show_scientific_hud) {
        const char* hint = ck.gamepad_connected
            ? "[RT/LT] Thrust • [L-Stick] Fly 3D • [R-Stick] Look • [A] Scan • [X] Lasers • [B] Stop • [Start] Menu"
            : "[W/S] Thrust • [A/D+Arrows] Fly 3D • [Drag] Look • [F] Scan • [RClick] Lasers • [Tab] Menu";
        const ImVec2 hsz = ImGui::CalcTextSize(hint);
        dl->AddRectFilled(ImVec2(12.0f, 10.0f), ImVec2(24.0f + hsz.x, 30.0f), IM_COL32(6, 12, 20, 125), 5.0f);
        dl->AddText(ImVec2(18.0f, 13.0f), IM_COL32(150, 215, 235, 185), hint);
    }

    // Top-right: Pilot Rank, Credits, Active Contract & Vision/FPS
    if (!ck.active_contract.empty()) {
        const double fps = (tel.frame_ms > 1e-4) ? (1000.0 / tel.frame_ms) : 0.0;
        char r1[128], r2[144];
        std::snprintf(r1, sizeof(r1), "CMDR %s  •  %llu CR  •  %.0f FPS",
                      ck.pilot_rank.c_str(), static_cast<unsigned long long>(ck.credits), fps);
        std::snprintf(r2, sizeof(r2), "CONTRACT: %s",
                      ck.active_contract.empty() ? "FREE EXPLORATION" : ck.active_contract.c_str());
        const ImVec2 s1 = ImGui::CalcTextSize(r1);
        const ImVec2 s2 = ImGui::CalcTextSize(r2);
        const float  bw = std::max(s1.x, s2.x) + 22.0f;
        dl->AddRectFilled(ImVec2(w - bw - 12.0f, 10.0f), ImVec2(w - 12.0f, 52.0f), c_panel_bg, 6.0f);
        dl->AddLine(ImVec2(w - 12.0f, 10.0f), ImVec2(w - 12.0f, 52.0f), c_amber, 2.2f);
        dl->AddText(ImVec2(w - s1.x - 22.0f, 14.0f), c_amber,    r1);
        dl->AddText(ImVec2(w - s2.x - 22.0f, 32.0f), c_text_sub, r2);
    }

    // Bottom-left compact Ship Systems status strip (SHD / FUEL / HEAT)
    {
        char sys_buf[96];
        std::snprintf(sys_buf, sizeof(sys_buf), "SHD %.0f%%   FUEL %.0f%%   HEAT %.0f%%",
                      ck.shield_pct, ck.fuel_pct, ck.heat_pct);
        const ImVec2 ssz = ImGui::CalcTextSize(sys_buf);
        const float  sy  = h - 130.0f;
        const ImU32  hcol = (ck.heat_pct > 75.0f) ? IM_COL32(255, 95, 50, 240) : c_text_sub;
        dl->AddRectFilled(ImVec2(14.0f, sy - 3.0f), ImVec2(30.0f + ssz.x, sy + ssz.y + 4.0f), c_panel_bg, 5.0f);
        dl->AddText(ImVec2(22.0f, sy), hcol, sys_buf);
    }
}
#endif

} // namespace

HudImGui::~HudImGui() {
    shutdown();
}

bool HudImGui::init(const core::VulkanContext& ctx,
                    SDL_Window* window,
                    VkFormat swapchain_format,
                    uint32_t min_image_count,
                    uint32_t image_count,
                    OutputEncoding encoding) {
#if !RELSIM_HAS_SDL3
    (void)ctx; (void)window; (void)swapchain_format; (void)min_image_count; (void)image_count; (void)encoding;
    return false;
#else
    ctx_              = &ctx;
    swapchain_format_ = swapchain_format;

    // Dedicated descriptor pool for ImGui font atlas + widgets (ImGui 1.93 uses combined + separate descriptors)
    VkDescriptorPoolSize pool_sizes[] = {
        {VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER, 64},
        {VK_DESCRIPTOR_TYPE_SAMPLER,                64},
        {VK_DESCRIPTOR_TYPE_SAMPLED_IMAGE,          64},
    };
    VkDescriptorPoolCreateInfo pool_ci{};
    pool_ci.sType         = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
    pool_ci.flags         = VK_DESCRIPTOR_POOL_CREATE_FREE_DESCRIPTOR_SET_BIT;
    pool_ci.maxSets       = 64;
    pool_ci.poolSizeCount = static_cast<uint32_t>(sizeof(pool_sizes) / sizeof(pool_sizes[0]));
    pool_ci.pPoolSizes    = pool_sizes;
    if (vkCreateDescriptorPool(ctx.device(), &pool_ci, nullptr, &desc_pool_) != VK_SUCCESS) {
        return false;
    }

    IMGUI_CHECKVERSION();
    ImGui::CreateContext();
    ImGuiIO& io = ImGui::GetIO();
    io.Fonts->AddFontFromFileTTF((core::RuntimePaths{}.assets + "/fonts/Barlow-Medium.ttf").c_str(), 15.0f);
    io.ConfigFlags |= ImGuiConfigFlags_NavEnableKeyboard | ImGuiConfigFlags_NavEnableGamepad;
    ImGui::StyleColorsDark();

    // Scale UI style gracefully for HDR10 PQ / Extended Linear comfort (~200 nits SDR white)
    ImGuiStyle& style = ImGui::GetStyle();
    style.WindowRounding = 6.0f;
    style.FrameRounding  = 4.0f;
    style.WindowBorderSize = 1.0f;
    if (encoding == OutputEncoding::Hdr10PQ_Rec2020) {
        style.Colors[ImGuiCol_Text]     = ImVec4(0.62f, 0.65f, 0.68f, 1.0f);
        style.Colors[ImGuiCol_WindowBg] = ImVec4(0.06f, 0.07f, 0.09f, 0.85f);
    } else {
        style.Colors[ImGuiCol_WindowBg] = ImVec4(0.06f, 0.07f, 0.10f, 0.82f);
    }

    if (!ImGui_ImplSDL3_InitForVulkan(window)) {
        return false;
    }

    ImGui_ImplVulkan_LoadFunctions(
        VK_API_VERSION_1_4,
        [](const char* fn, void* user_data) -> PFN_vkVoidFunction {
            return vkGetInstanceProcAddr(static_cast<VkInstance>(user_data), fn);
        },
        ctx.instance());

    VkPipelineRenderingCreateInfo dyn_ci{};
    dyn_ci.sType                   = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
    dyn_ci.colorAttachmentCount    = 1;
    dyn_ci.pColorAttachmentFormats = &swapchain_format_;

    ImGui_ImplVulkan_InitInfo init_info{};
    init_info.ApiVersion                          = VK_API_VERSION_1_4;
    init_info.Instance                            = ctx.instance();
    init_info.PhysicalDevice                      = ctx.physicalDevice();
    init_info.Device                              = ctx.device();
    init_info.QueueFamily                         = ctx.computeQueueFamily();
    init_info.Queue                               = ctx.computeQueue();
    init_info.DescriptorPool                      = desc_pool_;
    init_info.MinImageCount                       = min_image_count;
    init_info.ImageCount                          = image_count;
    init_info.UseDynamicRendering                 = true;
    init_info.PipelineInfoMain.MSAASamples        = VK_SAMPLE_COUNT_1_BIT;
    init_info.PipelineInfoMain.PipelineRenderingCreateInfo = dyn_ci;

    if (!ImGui_ImplVulkan_Init(&init_info)) {
        return false;
    }

    initialized_ = true;
    return true;
#endif
}

void HudImGui::shutdown() {
#if RELSIM_HAS_SDL3
    if (initialized_) {
        vkDeviceWaitIdle(ctx_->device());
        ImGui_ImplVulkan_Shutdown();
        ImGui_ImplSDL3_Shutdown();
        ImGui::DestroyContext();
        initialized_ = false;
    }
    if (desc_pool_ != VK_NULL_HANDLE && ctx_) {
        vkDestroyDescriptorPool(ctx_->device(), desc_pool_, nullptr);
        desc_pool_ = VK_NULL_HANDLE;
    }
    ctx_ = nullptr;
#endif
}

void HudImGui::processEvent(const SDL_Event& ev) {
#if RELSIM_HAS_SDL3
    if (initialized_) {
        ImGui_ImplSDL3_ProcessEvent(&ev);
    }
#else
    (void)ev;
#endif
}

void HudImGui::beginFrame(bool gamepadMenu) {
#if RELSIM_HAS_SDL3
    if (!initialized_) return;
    auto& flags = ImGui::GetIO().ConfigFlags;
    if (gamepadMenu) flags |= ImGuiConfigFlags_NavEnableGamepad;
    else flags &= ~ImGuiConfigFlags_NavEnableGamepad;
    ImGui_ImplVulkan_NewFrame();
    ImGui_ImplSDL3_NewFrame();
    ImGui::NewFrame();
#else
    (void)gamepadMenu;
#endif
}

void HudImGui::buildScientificHud(HudControlState& ctrl, const HudTelemetry& tel) {
#if !RELSIM_HAS_SDL3
    (void)ctrl; (void)tel;
#else
    if (!initialized_) return;

    // 1. Diegetic Moving Spaceship Cockpit Canopy & Prograde Flight HUD
    if (ctrl.enable_cockpit_hud) {
        drawSpaceshipCockpitOverlay(ctrl, tel);
    }

    // 2. Subtle center reticle crosshair marking the 1-pixel FP64 GPU probe
    {
        ImDrawList* dl = ImGui::GetForegroundDrawList();
        const ImVec2 center(static_cast<float>(tel.hdr_info.extent.width) * 0.5f,
                            static_cast<float>(tel.hdr_info.extent.height) * 0.5f);
        const ImU32 col = IM_COL32(120, 235, 255, 145);
        dl->AddLine(ImVec2(center.x - 10.0f, center.y), ImVec2(center.x - 3.0f, center.y), col, 1.5f);
        dl->AddLine(ImVec2(center.x + 3.0f, center.y),  ImVec2(center.x + 10.0f, center.y), col, 1.5f);
        dl->AddLine(ImVec2(center.x, center.y - 10.0f), ImVec2(center.x, center.y - 3.0f), col, 1.5f);
        dl->AddLine(ImVec2(center.x, center.y + 3.0f),  ImVec2(center.x, center.y + 10.0f), col, 1.5f);
    }

    if (!ctrl.show_scientific_hud) {
        return;
    }

    ImGui::SetNextWindowPos(ImVec2(14.0f, 14.0f), ImGuiCond_FirstUseEver);
    ImGui::SetNextWindowSize(ImVec2(360.0f, 420.0f), ImGuiCond_FirstUseEver);
    if (ImGui::Begin("Starship Flight Menu (Tab / Start to hide)")) {
        const auto rs = physics::stateFromRapidity(ctrl.rapidity_eta);
        ImGui::Text("Speed: %.5fc  |  1s Ship = %.2fs Earth", rs.beta, rs.gamma);
        if (tel.cockpit.gamepad_connected) {
            ImGui::TextColored(ImVec4(0.35f, 0.92f, 0.55f, 1.0f), "Controller: %s", tel.cockpit.gamepad_name.c_str());
        } else {
            ImGui::TextDisabled("Controller: Keyboard + Mouse (plug gamepad anytime)");
        }
        ImGui::Separator();

        // Simple pilot essentials (no 50-button clutter!)
        const char* vision_names[] = {
            "Human Eye (Dark-Adapted)",
            "Human Eye (Cockpit Daylight)",
            "Astrophotography (Deep Sky)",
            "Scientific Raw (1:1)",
        };
        int vmode = static_cast<int>(ctrl.vision_mode);
        if (ImGui::Combo("Eye / Vision (V)", &vmode, vision_names, 4)) {
            ctrl.vision_mode    = static_cast<VisionAdaptationMode>(vmode);
            ctrl.bloom_strength = getVisionProfile(ctrl.vision_mode).default_bloom;
        }
        ImGui::SliderFloat("Star Brightness", &ctrl.star_brightness_mult, 0.10f, 6.0f, "%.2fx",
                           ImGuiSliderFlags_Logarithmic);

        ImGui::Checkbox("Helios contracts and credits", &ctrl.helios_contracts);
        ImGui::Checkbox("3D Spaceship Cockpit (C)", &ctrl.enable_cockpit_hud);
        ImGui::Checkbox("Pure Einstein Inertial Drift (L3 / U)", &ctrl.uncoupled_drift);
        ImGui::Checkbox("Invert Pitch", &ctrl.invert_pitch);
        ImGui::SameLine();
        ImGui::Checkbox("Swap Sticks", &ctrl.swap_sticks);

        ImGui::SliderFloat("Engine Power", &ctrl.thrust_sensitivity, 0.3f, 3.5f, "%.2f");
        ImGui::SliderFloat("Volume", &ctrl.audio_volume, 0.0f, 1.2f, "%.2f", ImGuiSliderFlags_AlwaysClamp);
        ImGui::SameLine();
        ImGui::Checkbox("Mute (M)", &ctrl.audio_muted);

        if (ImGui::Button("Full Stop (B)"))      ctrl.rapidity_eta = 0.0;
        ImGui::SameLine();
        if (ImGui::Button("Home System (Home)"))    ctrl.reset_position_req = true;
        ImGui::SameLine();
        if (ImGui::Button("Center Head (R3)"))   ctrl.recenter_head_req = true;

        ImGui::Separator();
        // Optional collapsed Advanced Physics Lab for scientist controls & benchmarks
        if (ImGui::CollapsingHeader("Advanced Physics Lab & GPU Profiler")) {
            const char* preset_names[] = {
                "Free-Flight Star System (Mixed 3D)",
                "Terrell-Penrose Calibration Sphere (0.9c)",
                "Extreme-gamma CMB Monopole",
                "Rindler 1g Rear Blackbody Beacon",
            };
            int preset_i = static_cast<int>(ctrl.scene_preset);
            if (ImGui::Combo("Scene Preset", &preset_i, preset_names, 4)) {
                ctrl.scene_preset = static_cast<InteractiveScenePreset>(preset_i);
                ctrl.reset_requested = true;
            }

            ImGui::Checkbox("Aberration", &ctrl.opt_aberration);
            ImGui::SameLine();
            ImGui::Checkbox("Doppler", &ctrl.opt_doppler_shift);
            ImGui::SameLine();
            ImGui::Checkbox("D^4 Beaming", &ctrl.opt_beaming_d4);
            ImGui::Checkbox("Finite Light / S_obj", &ctrl.opt_finite_light);
            ImGui::SameLine();
            ImGui::Checkbox("Spatial Flight", &ctrl.enable_spatial_flight);

            ImGui::SliderFloat("Turn Sensitivity", &ctrl.stick_sensitivity, 0.4f, 3.0f, "%.2f");

            float log_fov = static_cast<float>(std::log10(std::clamp(ctrl.vfov_deg, 0.001, 90.0)));
            if (ImGui::SliderFloat("Zoom FOV (log deg)", &log_fov, -3.0f, 1.95424f, "%.3f")) {
                ctrl.vfov_deg = std::clamp(std::pow(10.0, static_cast<double>(log_fov)), 0.001, 90.0);
            }

            int cm = static_cast<int>(ctrl.color_mode);
            ImGui::RadioButton("ACES RGC + AgX", &cm, 0);
            ImGui::SameLine();
            ImGui::RadioButton("ACES 2.0", &cm, 1);
            ctrl.color_mode = static_cast<ColorPipelineMode>(cm);

            ImGui::Checkbox("FFT Bloom", &ctrl.enable_bloom);
            ImGui::SameLine();
            ImGui::Checkbox("SSAA", &ctrl.enable_ssaa);
            ImGui::SameLine();
            ImGui::Checkbox("Nebula", &ctrl.enable_nebula);
            ImGui::SameLine();
            ImGui::Checkbox("Stars", &ctrl.enable_stars);

            ImGui::Checkbox("Manual EV Lock", &ctrl.manual_ev_lock);
            if (ctrl.manual_ev_lock) {
                ImGui::SliderFloat("Manual EV", &ctrl.manual_ev, -24.0f, 40.0f, "%.2f EV");
            }
            if (ImGui::Button("Capture .EXR + .PNG")) {
                ctrl.capture_request = true;
            }
            if (!ctrl.last_capture_msg.empty()) {
                ImGui::TextWrapped("%s", ctrl.last_capture_msg.c_str());
            }

            ImGui::Separator();
            const double fps = (tel.frame_ms > 1e-4) ? (1000.0 / tel.frame_ms) : 0.0;
            ImGui::Text("%.1f FPS (%.2f ms) | %s | VRAM %.0f MB",
                        fps, tel.frame_ms, tel.hdr_info.mode_label.c_str(), tel.vram_mb);
            for (const auto& pt : tel.timings) {
                ImGui::Text("  %-20s: %5.2f ms", pt.name.c_str(), pt.milliseconds);
            }
        }
    }
    ImGui::End();
#endif
}

void HudImGui::renderDynamic(VkCommandBuffer cmd,
                             VkImageView swapchain_view,
                             VkExtent2D extent) {
#if !RELSIM_HAS_SDL3
    (void)cmd; (void)swapchain_view; (void)extent;
#else
    if (!initialized_) return;
    ImGui::Render();

    VkRenderingAttachmentInfo color_att{};
    color_att.sType       = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
    color_att.imageView   = swapchain_view;
    color_att.imageLayout = VK_IMAGE_LAYOUT_COLOR_ATTACHMENT_OPTIMAL;
    color_att.loadOp      = VK_ATTACHMENT_LOAD_OP_LOAD; // Preserve rendered scene beneath HUD
    color_att.storeOp     = VK_ATTACHMENT_STORE_OP_STORE;

    VkRenderingInfo render_info{};
    render_info.sType                = VK_STRUCTURE_TYPE_RENDERING_INFO;
    render_info.renderArea           = {{0, 0}, extent};
    render_info.layerCount           = 1;
    render_info.colorAttachmentCount = 1;
    render_info.pColorAttachments    = &color_att;

    vkCmdBeginRendering(cmd, &render_info);
    ImGui_ImplVulkan_RenderDrawData(ImGui::GetDrawData(), cmd);
    vkCmdEndRendering(cmd);
#endif
}

bool HudImGui::wantCaptureMouse() const {
#if RELSIM_HAS_SDL3
    return initialized_ && ImGui::GetIO().WantCaptureMouse;
#else
    return false;
#endif
}

bool HudImGui::wantCaptureKeyboard() const {
#if RELSIM_HAS_SDL3
    return initialized_ && ImGui::GetIO().WantCaptureKeyboard;
#else
    return false;
#endif
}

} // namespace relsim::render
