#include "app/exploration.hpp"
#include "app/elite_gameplay.hpp"
#include "app/flight_controls.hpp"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>

using namespace relsim::explore;

void require(bool value, const char* msg) {
    if (!value) {
        std::fprintf(stderr, "%s\n", msg);
        std::exit(1);
    }
}

void finishWarp(Navigation& nav, const Atlas& atlas, Position& ship) {
    require(!nav.advance(atlas, ship, chargeSeconds), "Warp skipped its journey");
    require(nav.advance(atlas, ship, nav.charging->duration + 0.001), "Unreachable destination");
}

void checkInertialFlight() {
    using relsim::app::advanceDrive;
    constexpr double c = relsim::physics::kSpeedOfLight / 1000.0;
    const double beta = 3000.0 / c;
    const glm::dvec3 initial(0, 0, -beta / std::sqrt(1.0-beta*beta));
    System vacuum{"Vacuum", 0, {}, {}, 0};
    for (int hz : {30, 60, 144}) {
        double dt = 1.0 / hz;
        glm::dvec3 u = initial, position(0), rate(0);
        glm::dquat hull(1,0,0,0);
        for (int n=0; n<hz; ++n) {
            hull = relsim::app::steerShip(hull,rate,0,1,0,2.1,dt);
            u = advanceDrive(u, hull * glm::dvec3(0), 1.25, 100, true, dt);
            moveShip(vacuum,position,u,dt);
        }
        require((hull * glm::dvec3(0,0,-1)).z > 0.2, "Test ship did not turn past 90 degrees");
        require(u == initial && glm::length(position-c*initial) < 1e-8, "Turning the hull bent a coasting trajectory");

        for (int n=0; n<hz; ++n) u = advanceDrive(u, {1,0,0}, 1.25, 100, true, dt);
        double turnDegrees = glm::degrees(std::atan2(u.x, -u.z));
        require(u.z == initial.z && turnDegrees > 1.3 && turnDegrees < 1.5,
                "Cross thrust erased forward momentum or exceeded lateral authority");
    }
    const auto retro = advanceDrive(initial, {0,0,1}, 1.25, 100, false, 0.01);
    require(retro.z > initial.z && retro.z < 0 && retro.x == 0, "Retro thrust did not brake along its axis");
    const auto localCoast = advanceDrive({0,0,-0.5/c}, {}, 1.25, 2, true, 0.05);
    require(localCoast.z == -0.5/c, "Sub-limit surface coasting needs no corrective thrusters");
}

void checkDescent(const Atlas& atlas) {
    constexpr double c = relsim::physics::kSpeedOfLight / 1000.0;
    const auto& terra = atlas.at({0,0});
    const auto up = glm::dvec3(0,0,1);
    double ground = surfaceRadius(terra, up);
    auto position = terra.km + up*(ground+15);
    glm::dvec3 u(0);
    relsim::app::EliteGameState elite;
    double elapsed = 0;
    constexpr double dt = 1.0/60;
    while (glm::length(position-terra.km)-ground > 2.0 && elapsed < 20) {
        double h = glm::length(position-terra.km)-ground;
        u = relsim::app::advanceDrive(u, -up, 1.25, h, true, dt);
        moveShip(atlas.systems[0],position,u,dt);
        double gamma = std::sqrt(1.0+glm::dot(u,u));
        relsim::app::tickEliteGameplay(elite,position,u,glm::length(u)/gamma,gamma,1,false,false,"",true,false,dt);
        elapsed += dt;
    }
    require(elapsed < 7 && elapsed > 1.0, "Full-throttle approach from 15 to 2 km outside flight envelope");
    const auto trim = relsim::app::advanceDrive({}, -0.1*up, 1.25, 0.01, true, dt);
    require(glm::length(trim)*c < 0.005, "No fine throttle authority close to the ground");
    std::printf("Terra Nova, 15 to 2 km, full throttle from rest: %.2f s\n", elapsed);
}

void checkAtmosphericSky(const Atlas& atlas) {
    const double terraTop = atmosphereHeightKm(atlas.at({0,0}));
    require(terraTop == terraNovaAtmosphereKm && starfieldVisibility(300,terraTop) == 0, "Stars leaked into Helios entry");
    for (const auto& system : atlas.systems) for (const auto& body : system.bodies) {
        const double top = atmosphereHeightKm(body);
        if (top == 0) {
            require(starfieldVisibility(0,top) == 1, "Lost stars in vacuum");
            continue;
        }
        require(starfieldVisibility(0,top) == 0 && starfieldVisibility(top,top) == 0, "Stars below atmospheric boundary");
        float fade = starfieldVisibility(1.1*top,top);
        require(fade > 0 && fade < 1 && starfieldVisibility(1.21*top,top) == 1, "Space sky did not return smoothly");
    }
    require(atmosphereHeightKm(atlas.at({1,3})) > 0 && atmosphereHeightKm(atlas.at({0,1})) == 0,
            "Earth and Luna must use different skies");
}

int main() {
    for (double bank : {-1.0, 1.0}) {
        glm::dvec3 angularRate(0);
        auto attitude = relsim::app::steerShip(glm::dquat(1,0,0,0), angularRate, 0, 0, bank, 2.1, 1.0/60.0);
        auto wing = attitude * glm::dvec3(bank, 0, 0);
        require(wing.y < 0, "Bank input raised the selected wing");
    }
    const Atlas atlas, again;
    require(atlas.galaxies.size() == 3 &&
                atlas.systems.size() == 2 + size_t(3 * generatedSystemsPerGalaxy),
            "Incomplete procedural atlas");
    checkInertialFlight();
    checkDescent(atlas);
    checkAtmosphericSky(atlas);
    Navigation nav;
    Position ship;
    for (size_t i = 0; i < atlas.systems.size(); ++i) {
        const auto& s = atlas.systems[i];
        require(s.bodies[s.primary].kind == Kind::Star, "Missing system primary");
        for (size_t j = 0; j < s.bodies.size(); ++j) {
            Address a{int(i), int(j)};
            const auto& b = atlas.at(a);
            require(b.km == again.at(a).km && b.seed == again.at(a).seed, "Unstable world seed");
            require(b.radius > 0 && std::isfinite(glm::length(b.km)), "Invalid body");
            // Exercise every guided route and a deterministic sample of the large catalog.
            if (i >= 32 && (i % 257 != 0 || j != 0)) continue;
            nav.selected = a;
            nav.approach = Approach::StandOff;
            nav.engage();
            finishWarp(nav, atlas, ship);
            require(ship.system == a.system && glm::length(ship.km - b.km) > b.radius, "Unsafe stand-off");
            require(nav.scan(atlas, ship) && nav.lastSurvey == a, "Ambiguous or unreachable survey");
            require(!nav.scan(atlas, ship), "Duplicate survey");
        }
    }

    const auto& earth = atlas.at({1, 3});
    require(earth.name == "Earth" && std::abs(glm::length(earth.km) / kmPerAu - 1) < 1e-12, "Sol scale");
    require(std::abs(glm::length(atlas.at({1, 9}).km - earth.km) - 384400) < 1e-5, "Lunar scale");
    Position home;
    auto displacement = atlas.displacementKm(home, {12, 0});
    require(glm::length(displacement) / kmPerPc > 770000, "Intergalactic scale");
    nav.selected = {12, 1};
    nav.approach = Approach::LowPass;
    nav.engage();
    require(!nav.advance(atlas, home, chargeSeconds * 0.8) && home.km == glm::dvec3(0),
            "Warp applied before charge");
    nav.cancel();
    require(!nav.advance(atlas, home, chargeSeconds), "Cancelled warp moved the ship");
    nav.engage();
    nav.selected = {1, 3}; // Editing the map must not retarget an engaged drive.
    require(!nav.advance(atlas, home, chargeSeconds + 1.0), "Skipped intergalactic cruise");
    const auto progress = home;
    require(!nav.advance(atlas, home, 2), "Reached a galaxy in two seconds");
    require(std::abs(glm::length(home.km - progress.km)/kmPerLy - 2.0) < 1e-9, "Warp cruise speed");
    require(nav.advance(atlas, home, nav.charging->duration), "Route did not complete");
    const auto& landed = atlas.at({12, 1});
    require(home.system == 12 && nav.selected == Address{12, 1}, "Route changed in flight");
    require(std::abs(glm::length(home.km - landed.km) -
                     surfaceRadius(landed, glm::normalize(home.km - landed.km)) - 2) < 1e-5,
            "Lost local precision");
    nav.toggleLanding(atlas, home);
    require(nav.landing.gear == Gear::Descending && nav.landing.duration < 4.0, "Low-pass landing too slow");
    const auto beforeDescent = home.km;
    nav.advanceLanding(atlas, home, nav.landing.duration * 0.5);
    require(glm::length(home.km - beforeDescent) > 0.6, "No intermediate descent");
    nav.advanceLanding(atlas, home, nav.landing.duration);
    const auto touchdown = home.km;
    require(nav.landing.gear == Gear::Landed && std::abs(glm::length(home.km - landed.km) -
        surfaceRadius(landed,nav.landing.up) - 0.004) < 1e-5, "Gear failed terrain contact");
    nav.advanceLanding(atlas, home, 5);
    nav.engage();
    require(home.km == touchdown && !nav.charging, "Parked ship drifted or entered warp");
    nav.toggleLanding(atlas, home);
    nav.advanceLanding(atlas, home, 5);
    require(nav.landing.gear == Gear::Flying && glm::length(home.km - touchdown) > 0.15, "Takeoff failed");
    nav.warpTimeScale = 100000;
    nav.selected = {0, 0};
    nav.engage();
    require(!nav.advance(atlas, home, chargeSeconds + 2) && nav.charging->duration < 40,
            "Accelerated intergalactic transit");
    const auto midWarp = home;
    nav.cancel();
    nav.advance(atlas, home, 50);
    require(home.system == midWarp.system && home.km == midWarp.km, "Abort teleported the ship");

    relsim::app::EliteGameState elite;
    glm::dvec3 gate(0,0,-2.4), idle(0);
    auto tick = [&](bool helios, bool contracts) {
        return relsim::app::tickEliteGameplay(elite, gate, idle, 0, 1, 0, false, false, "", helios, contracts, 0.04);
    };
    require(!tick(false,true).contract_completed && !tick(true,false).contract_completed, "Ghost contract");
    require(tick(true,true).contract_completed, "Helios contract unavailable");
    Position cruise{0, atlas.offsetPc(0, 1) * kmPerPc + glm::dvec3(100, 200, 300)};
    // An unre-based position 10 pc away has a spacing of 0.0625 km on its longest axis.
    double framePrecision = std::numeric_limits<double>::epsilon() * glm::length(cruise.km);
    atlas.rebase(cruise);
    require(cruise.system == 1 && glm::length(cruise.km - glm::dvec3(100, 200, 300)) < framePrecision,
            "Normal flight cannot enter Sol within its source-frame precision");

    System rock{"Test", 0, {0, 0, 0}, {{"Rock", Kind::Rock, {0, 0, 0}, 6371, 7}}, 0};
    glm::dvec3 position{0, 0, 20000}, velocity{0, 0, -100};
    require(moveShip(rock, position, velocity, 1), "Tunneled through a world");
    require(std::abs(position.z - surfaceRadius(rock.bodies[0], {0, 0, 1}) - 0.01) < 1e-3 &&
                glm::length(velocity) < 10,
            "Inward velocity persisted");
    velocity = {0, 0, 1};
    auto initial = position;
    require(!moveShip(rock, position, velocity, 1), "Takeoff failed");
    require(std::abs(glm::length(position - initial) - 299792.458) < 1e-6, "Proper distance integration");
    std::printf("Visited and surveyed %zu bodies across %zu systems\n", nav.surveyed.size(),
                atlas.systems.size());
}
