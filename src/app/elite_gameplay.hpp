#pragma once

#include "app/exploration.hpp"

#include <algorithm>
#include <cmath>
#include <array>
#include <cstdint>
#include <string>
#include <vector>

#include <glm/glm.hpp>

namespace relsim::app {

struct PlanetaryBodyInfo {
    const char* name;
    glm::dvec3  world_km;
    double      radius_km;
    double      atmo_height_km;  // 0 if airless
    glm::vec3   atmo_tint;
    float       surface_g;       // Surface gravity in Earth g
    const char* astro_fact;      // Real scientific scan readout
    uint32_t    scan_reward_cr;
    bool        is_star;
    bool        is_black_hole;
};

struct EliteGameState {
    // Ship systems & progression
    uint64_t    credits          = 1000;
    uint32_t    active_contract  = 0;     // 0..5 (6 = all complete!)
    float       hull_pct         = 100.0f;
    float       shield_pct       = 100.0f;
    float       fuel_pct         = 100.0f;
    float       heat_pct         = 24.0f;

    // Planetary approach & atmospheric entry state
    bool        in_orbital_mode  = false;
    bool        in_atmosphere    = false;
    std::string nearest_body;
    double      altitude_km      = 0.0;
    double      vert_speed_kms   = 0.0;
    float       local_gravity_g  = 0.0f;
    float       atmo_density     = 0.0f;
    glm::vec3   atmo_up{0.0f, 1.0f, 0.0f};
    glm::vec3   atmo_tint{0.14f, 0.44f, 1.05f};
    float       atmo_sun_elev    = 0.6f;
    float       reentry_heat     = 0.0f;
    float       fuel_scoop       = 0.0f;

    // Active gameplay actions
    float       laser_fire       = 0.0f;
    float       scan_wave        = 0.0f; // 0 = idle, 0..1 = expanding holographic pulse
    bool        scanning_active  = false;
    float       scan_progress    = 0.0f; // 0..1
    std::string scan_target_name;
    std::string last_scan_fact;

    // Discovery tracking (indexed by body order)
    std::array<bool, 6> discovered{};
    bool                passed_jump_gate = false;
    bool                entered_terra_atmo = false;
    bool                scooped_helios = false;
    bool                reached_rel_99c = false;

    // Transient banner alert
    std::string banner_title;
    std::string banner_sub;
    float       banner_timer_s = 0.0f;
};

struct EliteTickEvents {
    bool contract_completed = false;
    bool discovery_logged   = false;
    bool scan_started       = false;
};

inline const char* pilotRankFromCredits(uint64_t cr) noexcept {
    if (cr >= 350000) return "ELITE";
    if (cr >= 180000) return "PIONEER";
    if (cr >=  90000) return "RANGER";
    if (cr >=  40000) return "PATHFINDER";
    if (cr >=  10000) return "SCOUT";
    return "AIMLESS";
}

inline const char* contractTitle(uint32_t idx) noexcept {
    switch (idx) {
        case 0: return "FLY THROUGH THE ORBITAL JUMP GATE";
        case 1: return "ENTER TERRA NOVA ATMOSPHERE (<150 km) & SCAN";
        case 2: return "SUPERCRUISE TO LUNA (384,650 km) & SCAN";
        case 3: return "FUEL SCOOP SOLAR PLASMA AT HELIOS PRIME (1 AU)";
        case 4: return "RELATIVISTIC RUN: EXCEED 0.99c (DILATION > 7x)";
        case 5: return "APPROACH GARGANTUA (4.21 AU) & SCAN HORIZON";
        default: return "ALL CONTRACTS COMPLETE — FREE EXPLORATION";
    }
}

inline uint32_t contractReward(uint32_t idx) noexcept {
    static constexpr std::array<uint32_t, 6> kRewards = {5000, 25000, 35000, 60000, 80000, 250000};
    return (idx < kRewards.size()) ? kRewards[idx] : 0u;
}

inline const std::array<PlanetaryBodyInfo, 6>& systemBodies() noexcept {
    static const std::array<PlanetaryBodyInfo, 6> kBodies = {{
        {"Terra Nova",          {  -9400.0,   -3200.0,   -19500.0},   6371.0, explore::terraNovaAtmosphereKm, {0.14f, 0.44f, 1.05f}, 1.00f,
         "R=6,371 km | 1.00 G | N2-O2 Ocean Biosphere | v_esc=11.2 km/s", 25000, false, false},
        {"Luna",                { 125000.0,   36000.0,  -362000.0},   1737.0,    0.0, {0.0f,  0.0f,  0.0f }, 0.165f,
         "R=1,737 km | 0.16 G | Anorthosite Cratered Moon | v_esc=2.38 km/s", 20000, false, false},
        {"Ares IV",             {  26.0e6,    -8.5e6,    -73.0e6 },   3390.0, explore::aresAtmosphereKm, {0.78f, 0.36f, 0.16f}, 0.38f,
         "R=3,390 km | 0.38 G | Thin CO2 Desert World | v_esc=5.03 km/s", 30000, false, false},
        {"Helios Prime",  { -56.0e6,    28.0e6,   -135.9e6 }, 696340.0,    0.0, {0.0f,  0.0f,  0.0f }, 27.9f,
         "G2V Main Sequence | T=5,778 K | R=696,340 km (109x Earth) | 1.00 M_sun", 45000, true, false},
        {"Gargantua",  { 205.0e6,    72.0e6,   -592.0e6 }, 12.0e6,      0.0, {0.0f,  0.0f,  0.0f }, 999.0f,
         "SMBH | R_s=12,000,000 km | M=4.15e6 M_sun | Photon Sphere=1.5 R_s", 120000, false, true},
        {"Rigel Beacon",        { 950.0e6,  -320.0e6,  -2500.0e6 },  54.0e6,     0.0, {0.0f,  0.0f,  0.0f }, 0.50f,
         "B8Ia Blue Supergiant | T=12,500 K | R=78 R_sun | L=120,000 L_sun", 65000, true, false},
    }};
    return kBodies;
}

inline EliteTickEvents tickEliteGameplay(EliteGameState& gs,
                                         glm::dvec3& ship_pos_km,
                                         glm::dvec3& u_world,
                                         double beta,
                                         double gamma,
                                         float rt_in,
                                         bool laser_held,
                                         bool scan_pressed,
                                         const std::string& locked_target_name,
                                         bool in_home_system, bool contracts, double dt_s) {
    EliteTickEvents ev{};
    const auto& bodies = systemBodies();
    constexpr double kC_KmS = 299792.458;

    auto pushBanner = [&](const std::string& title, const std::string& sub, float dur = 4.2f) {
        gs.banner_title   = title;
        gs.banner_sub     = sub;
        gs.banner_timer_s = dur;
    };

    if (gs.banner_timer_s > 0.0f) {
        gs.banner_timer_s = std::max(0.0f, gs.banner_timer_s - static_cast<float>(dt_s));
    }

    // 1. Evaluate nearest planet/moon for Orbital Approach, Atmospheric Entry, and Surface Glide!
    const bool was_out = !gs.in_atmosphere;
    gs.nearest_body.clear();
    gs.in_orbital_mode = false;
    gs.in_atmosphere   = false;
    gs.atmo_density    = 0.0f;
    gs.reentry_heat    = 0.0f;
    gs.fuel_scoop      = 0.0f;

    const glm::dvec3 vel_kms = u_world * (kC_KmS / gamma);
    const double     spd_kms = glm::length(vel_kms);

    for (size_t i = 0; in_home_system && i < bodies.size(); ++i) {
        const auto& b = bodies[i];
        const glm::dvec3 from_center = ship_pos_km - b.world_km;
        const double dist = glm::length(from_center);
        const double alt  = dist - b.radius_km;

        // Solar Fuel Scooping near Helios Prime / Rigel Beacon
        if (b.is_star && alt < b.radius_km * 5.5) {
            const float scoop_f = static_cast<float>(std::clamp(1.0 - alt / (b.radius_km * 5.5), 0.0, 1.0));
            gs.fuel_scoop = std::max(gs.fuel_scoop, scoop_f);
            gs.fuel_pct   = std::min(100.0f, gs.fuel_pct + scoop_f * 24.0f * static_cast<float>(dt_s));
            gs.heat_pct   = std::min(100.0f, gs.heat_pct + scoop_f * 14.0f * static_cast<float>(dt_s));
            if (i == 3 && !gs.scooped_helios && scoop_f > 0.15f) {
                gs.scooped_helios = true;
            }
            // Safe solar corona repulsion floor so ship doesn't clip inside star
            if (alt < b.radius_km * 0.25 && dist > 1.0) {
                const glm::dvec3 n_up = from_center / dist;
                ship_pos_km = b.world_km + n_up * (b.radius_km * 1.25);
                if (glm::dot(u_world, n_up) < 0.0) {
                    u_world -= n_up * glm::dot(u_world, n_up);
                }
            }
            continue;
        }

        // Event Horizon safety repulsion on Gargantua at 1.35 R_s (just outside photon ring!)
        if (b.is_black_hole && dist < b.radius_km * 1.35 && dist > 1.0) {
            const glm::dvec3 n_up = from_center / dist;
            ship_pos_km = b.world_km + n_up * (b.radius_km * 1.35);
            if (glm::dot(u_world, n_up) < 0.0) {
                u_world -= n_up * glm::dot(u_world, n_up);
            }
            gs.heat_pct = std::min(100.0f, gs.heat_pct + 20.0f * static_cast<float>(dt_s));
            continue;
        }

        // Planetary Orbital Approach & Seamless Atmospheric Entry!
        if (!b.is_star && !b.is_black_hole && alt < b.radius_km * 1.15) {
            const glm::dvec3 n_up = (dist > 1e-3) ? (from_center / dist) : glm::dvec3(0.0, 1.0, 0.0);
            gs.in_orbital_mode = true;
            gs.nearest_body    = b.name;
            gs.altitude_km     = std::max(0.0, alt);
            gs.vert_speed_kms  = glm::dot(vel_kms, n_up);
            gs.local_gravity_g = static_cast<float>(b.surface_g * (b.radius_km * b.radius_km) / std::max(dist * dist, 1.0));
            gs.atmo_up         = glm::vec3(n_up);

            if (b.atmo_height_km > 0.0 && alt < b.atmo_height_km) {
                gs.in_atmosphere = true;
                const double h_frac = std::clamp(1.0 - alt / b.atmo_height_km, 0.0, 1.0);
                gs.atmo_density  = static_cast<float>(std::pow(h_frac, 1.45));
                gs.atmo_tint     = b.atmo_tint;

                // Solar elevation at ship's latitude/longitude on the planet
                const glm::dvec3 to_sun = glm::normalize(bodies[3].world_km - ship_pos_km);
                gs.atmo_sun_elev = static_cast<float>(glm::dot(n_up, to_sun));

                if (i == 0 && alt < 150.0) {
                    gs.entered_terra_atmo = true;
                }
                if (was_out && gs.banner_timer_s <= 0.1f && alt < b.atmo_height_km * 0.85) {
                    pushBanner(std::string("ENTERING ") + b.name + " ATMOSPHERE",
                               "THERMAL SHIELDS ENGAGED — AERODYNAMIC GLIDE ACTIVE", 3.5f);
                }

                // Atmospheric aerodynamic drag & fiery re-entry plasma when entering fast!
                const double safe_atmo_kms = 4.0 + std::clamp(alt / b.atmo_height_km, 0.0, 1.0) * 140.0;
                if (spd_kms > safe_atmo_kms) {
                    const double excess = (spd_kms - safe_atmo_kms) / std::max(safe_atmo_kms, 10.0);
                    gs.reentry_heat = static_cast<float>(std::clamp(excess * gs.atmo_density * 1.4, 0.0, 1.0));
                    const double safeBeta = safe_atmo_kms / kC_KmS;
                    const double safeU = safeBeta / std::sqrt(1.0 - safeBeta * safeBeta);
                    const double speedU = glm::length(u_world);
                    const double drag = -std::expm1(-dt_s * (1.2 + 3.5 * gs.atmo_density));
                    u_world *= 1.0 - drag * (1.0 - safeU / speedU);
                    gs.heat_pct = std::min(100.0f, gs.heat_pct + gs.reentry_heat * 18.0f * static_cast<float>(dt_s));
                }
            }

            break;
        }
    }

    // 2. Fuel, Thermal Cooling, Shield Recharge & Twin Pulse Lasers
    if (rt_in > 0.05f && gs.fuel_scoop < 0.05f) {
        gs.fuel_pct = std::max(8.0f, gs.fuel_pct - rt_in * 0.45f * static_cast<float>(dt_s));
    }
    const float tgt_laser = laser_held ? 1.0f : 0.0f;
    gs.laser_fire += (tgt_laser - gs.laser_fire) * static_cast<float>(std::clamp(dt_s * 22.0, 0.05, 0.8));
    if (laser_held) {
        gs.heat_pct = std::min(100.0f, gs.heat_pct + 15.0f * static_cast<float>(dt_s));
    } else if (gs.reentry_heat < 0.05f && gs.fuel_scoop < 0.05f) {
        gs.heat_pct += (24.0f - gs.heat_pct) * static_cast<float>(std::clamp(dt_s * 0.9, 0.01, 0.2));
    }
    gs.shield_pct = std::min(100.0f, gs.shield_pct + 4.0f * static_cast<float>(dt_s));

    // 3. Relativistic Discovery Exo-Scanner (Press A / F)
    if (!in_home_system || !contracts) {
        gs.scanning_active = false;
        gs.scan_wave = gs.scan_progress = 0;
        return ev;
    }
    if (scan_pressed && !gs.scanning_active) {
        gs.scanning_active  = true;
        gs.scan_progress    = 0.0f;
        gs.scan_wave        = 0.02f;
        gs.scan_target_name = !locked_target_name.empty() ? locked_target_name
                            : (!gs.nearest_body.empty() ? gs.nearest_body : "DEEP SPACE");
        ev.scan_started     = true;
    }
    if (gs.scan_wave > 0.0f) {
        gs.scan_wave += static_cast<float>(dt_s) * 0.95f;
        if (gs.scan_wave >= 1.0f) gs.scan_wave = 0.0f;
    }
    if (gs.scanning_active) {
        gs.scan_progress += static_cast<float>(dt_s) * 0.85f;
        if (gs.scan_progress >= 1.0f) {
            gs.scanning_active = false;
            gs.scan_progress   = 0.0f;
            bool matched_body  = false;
            for (size_t i = 0; in_home_system && i < bodies.size(); ++i) {
                if (gs.scan_target_name == bodies[i].name) {
                    matched_body = true;
                    gs.last_scan_fact = bodies[i].astro_fact;
                    if (!gs.discovered[i]) {
                        gs.discovered[i] = true;
                        gs.credits += bodies[i].scan_reward_cr;
                        ev.discovery_logged = true;
                        pushBanner(std::string("DISCOVERY LOGGED: ") + bodies[i].name,
                                   std::string("+") + std::to_string(bodies[i].scan_reward_cr) + " CR  |  " + bodies[i].astro_fact,
                                   5.0f);
                    } else {
                        pushBanner(std::string("SCAN COMPLETE: ") + bodies[i].name, bodies[i].astro_fact, 4.0f);
                    }
                    break;
                }
            }
            if (!matched_body) {
                pushBanner("DEEP-SPACE SCAN COMPLETE", "ALIGN RETICLE WITH A PLANET, STAR OR BLACK HOLE TO CATALOG", 3.2f);
            }
        }
    }

    // 4. Contract / Mission Progression Checks
    if (!gs.passed_jump_gate) {
        const double d_gate = glm::length(ship_pos_km - glm::dvec3(0.0, 0.0, -2.4));
        if (d_gate < 0.88) {
            gs.passed_jump_gate = true;
        }
    }
    if (!gs.reached_rel_99c && beta >= 0.99 && gamma >= 7.0) {
        gs.reached_rel_99c = true;
    }

    auto completeContract = [&](uint32_t idx) {
        const uint32_t rew = contractReward(idx);
        gs.credits += rew;
        gs.active_contract = idx + 1u;
        ev.contract_completed = true;
        pushBanner(std::string("CONTRACT COMPLETE  (+") + std::to_string(rew) + " CR)",
                   std::string("RANK: ") + pilotRankFromCredits(gs.credits) + "  |  NEXT: " + contractTitle(gs.active_contract),
                   5.5f);
    };

    if (gs.active_contract == 0 && gs.passed_jump_gate) {
        completeContract(0);
    } else if (gs.active_contract == 1 && gs.entered_terra_atmo && gs.discovered[0]) {
        completeContract(1);
    } else if (gs.active_contract == 2 && gs.discovered[1]
               && glm::length(ship_pos_km - bodies[1].world_km) < 40000.0) {
        completeContract(2);
    } else if (gs.active_contract == 3 && gs.scooped_helios) {
        completeContract(3);
    } else if (gs.active_contract == 4 && gs.reached_rel_99c) {
        completeContract(4);
    } else if (gs.active_contract == 5 && gs.discovered[4]
               && glm::length(ship_pos_km - bodies[4].world_km) < 180.0e6) {
        completeContract(5);
    }

    return ev;
}

} // namespace relsim::app
