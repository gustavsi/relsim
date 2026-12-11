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

int main() {
    for (double bank : {-1.0, 1.0}) {
        glm::dvec3 angularRate(0);
        auto attitude = relsim::app::steerShip(glm::dquat(1,0,0,0), angularRate, 0, 0, bank, 2.1, 1.0/60.0);
        auto wing = attitude * glm::dvec3(bank, 0, 0);
        require(wing.y < 0, "Bank input raised the selected wing");
    }
    const Atlas atlas, again;
    require(atlas.galaxies.size() == 3 && atlas.systems.size() == 32, "Incomplete atlas");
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
    require(nav.landing.gear == Gear::Descending, "Gear refused low pass");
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
