#include "app/exploration.hpp"

#include <cstdio>
#include <numbers>

namespace relsim::explore {
namespace {

using std::abs;
using std::max;
using std::min;
using std::sin;
#include "../../shaders/common/terrain_height.inc"

double reliefLimit(double radius) {
    return std::clamp(radius * 0.0012, 1.0, 9.0);
}

struct Random {
    uint32_t state;
    uint32_t next() {
        state += 0x9e3779b9u;
        uint32_t x = state;
        x = (x ^ (x >> 16)) * 0x21f0aaadu;
        x = (x ^ (x >> 15)) * 0x735a2d97u;
        return x ^ (x >> 15);
    }
    double unit() {
        return next() * 0x1p-32;
    }
};

std::string proceduralSystemName(int galaxy, int index) {
    static constexpr const char* prefixes[] = {
        "Astra", "Boreal", "Cinder", "Dawn", "Ember", "Fallow", "Gale", "Haven",
        "Iris", "Jade", "Kite", "Lumen", "Morrow", "Nacre", "Orchid", "Pale",
    };
    static constexpr const char* suffixes[] = {
        "Reach", "Drift", "Crown", "Vale", "Tide", "Spur", "Basin", "Arc",
        "Hollow", "Shelf", "Lantern", "Pass", "Field", "Rift", "March", "Expanse",
    };
    const uint32_t key = uint32_t(index) * 0x9e3779b9u ^ uint32_t(galaxy + 1) * 0x85ebca6bu;
    char code[8];
    std::snprintf(code, sizeof(code), "%04X", key & 0xffffu);
    return std::string(prefixes[(key >> 4) & 15u]) + " " + suffixes[(key >> 12) & 15u] + " " + code;
}

constexpr double tau = 2 * std::numbers::pi;
Body onOrbit(std::string name, Kind kind, double radius, double au, Random& rng) {
    const double phase = rng.unit() * tau;
    const double tilt = 0.08 * (rng.unit() - 0.5);
    const glm::dvec3 radial(std::cos(phase), std::sin(phase) * std::sin(tilt),
                            std::sin(phase) * std::cos(tilt));
    return {std::move(name), kind, radial * (au * kmPerAu), radius, rng.next()};
}

System home() {
    return {"Helios",
            0,
            {0, 0, 0},
            {{"Terra Nova", Kind::Ocean, {-9400, -3200, -19500}, 6371, 128, 0, true, terraNovaAtmosphereKm},
             {"Luna", Kind::Rock, {125000, 36000, -362000}, 1737, 17},
             {"Ares IV", Kind::Desert, {26e6, -8.5e6, -73e6}, 3390, 801, 0, false, aresAtmosphereKm},
             {"Helios Prime", Kind::Star, {-56e6, 28e6, -135.9e6}, 696340, 13, 5778},
             {"Rigel Beacon", Kind::Star, {950e6, -320e6, -2500e6}, 54e6, 27, 12500},
             {"Jump Gate", Kind::Gate, {0, 0, -2.4}, 0.85, 0},
             {"Gargantua", Kind::BlackHole, {205e6, 72e6, -592e6}, 12e6, 0},
             {"Orion Nebula", Kind::Nebula, {0, 0, -1800e6}, 320e6, 0},
             {"Coriolis Station", Kind::Station, {4.1, 0.95, -6.2}, 0.68, 0}},
            3};
}

System sol() {
    // Mean radii and approximate semimajor axes from JPL SSD. Phases are illustrative.
    System s{"Sol", 0, {0, 0, -10}, {{"Sun", Kind::Star, {0, 0, 0}, 695700, 42, 5772}}, 0};
    struct Planet {
        const char* name;
        Kind kind;
        double radius, au;
    };
    constexpr Planet planets[] = {
        {"Mercury", Kind::Rock, 2439.4, 0.3871},    {"Venus", Kind::Cloud, 6051.8, 0.7233},
        {"Earth", Kind::Ocean, 6371.0, 1.0000},     {"Mars", Kind::Desert, 3389.5, 1.5237},
        {"Jupiter", Kind::Gas, 69911, 5.2029},      {"Saturn", Kind::RingedGas, 58232, 9.5367},
        {"Uranus", Kind::IceGiant, 25362, 19.1892}, {"Neptune", Kind::IceGiant, 24622, 30.0699}};
    Random rng{42};
    for (const auto& p : planets)
        s.bodies.push_back(onOrbit(p.name, p.kind, p.radius, p.au, rng));
    s.bodies[3].settled = true;
    s.bodies.push_back({"Moon", Kind::Rock, s.bodies[3].km + glm::dvec3(384400, 0, 0), 1737.4, 933});
    return s;
}

System generateSystem(int galaxy, int index, std::string name) {
    Random rng{uint32_t(1727 + galaxy * 4219 + index * 1237)};
    double phase = rng.unit() * tau;
    // Include both nearby neighborhoods and destinations across the galactic disk.
    double reach = index < 6 ? 3.0 + rng.unit() * 45.0 : 50.0 + rng.unit() * 50000.0;
    glm::dvec3 pc = reach * glm::dvec3(std::cos(phase), (rng.unit() - 0.5) * 0.07, std::sin(phase));
    System s{std::move(name), galaxy, pc, {}, 0};
    double mass = 0.48 + rng.unit() * 1.12;
    s.bodies.push_back({s.name,
                        Kind::Star,
                        {0, 0, 0},
                        695700 * std::pow(mass, 0.8),
                        rng.next(),
                        float(5772 * std::sqrt(mass))});
    double au = mass * mass * (0.20 + 0.08 * rng.unit());
    int count = 5 + int(rng.next() % 4);
    constexpr const char* suffix[] = {" b", " c", " d", " e", " f", " g", " h", " i"};
    for (int i = 0; i < count; ++i) {
        const double fluxRadius = au / (mass * mass);
        Kind kind = fluxRadius < 0.35   ? Kind::Rock
                    : fluxRadius < 0.72 ? Kind::Desert
                    : fluxRadius < 1.65 ? Kind::Ocean
                    : fluxRadius < 3.5  ? Kind::Ice
                                        : (i % 2 ? Kind::Gas : Kind::IceGiant);
        if (kind == Kind::Gas && rng.unit() < 0.45) kind = Kind::RingedGas;
        bool giant = kind == Kind::Gas || kind == Kind::RingedGas || kind == Kind::IceGiant;
        double radius = giant ? 23000 + rng.unit() * 55000 : 1800 + rng.unit() * 6400;
        s.bodies.push_back(onOrbit(s.name + suffix[i], kind, radius, au, rng));
        au *= 1.52 + rng.unit() * 0.45;
    }
    return s;
}

} // namespace

const char* description(Kind k) {
    switch (k) {
    case Kind::Ocean:
        return "Temperate ocean world";
    case Kind::Rock:
        return "Airless rocky world";
    case Kind::Desert:
        return "Desert world";
    case Kind::Ice:
        return "Frozen terrestrial world";
    case Kind::Gas:
        return "Gas giant";
    case Kind::RingedGas:
        return "Ringed gas giant";
    case Kind::IceGiant:
        return "Ice giant";
    case Kind::Cloud:
        return "Cloud-shrouded world";
    case Kind::Star:
        return "Stellar photosphere";
    case Kind::Station:
        return "Orbital station";
    case Kind::Gate:
        return "Orbital jump gate";
    case Kind::BlackHole:
        return "Black hole";
    case Kind::Nebula:
        return "Emission nebula";
    }
    return "";
}

bool hasSurface(Kind k) {
    return k == Kind::Ocean || k == Kind::Desert || k == Kind::Rock || k == Kind::Ice;
}

double atmosphereHeightKm(const Body& body) {
    if (body.atmosphereOverrideKm > 0) return body.atmosphereOverrideKm;
    switch (body.kind) {
    case Kind::Ocean: case Kind::Desert: case Kind::Cloud:
    case Kind::Gas: case Kind::RingedGas: case Kind::IceGiant:
        return body.radius * 0.014;
    default:
        return 0;
    }
}

float starfieldVisibility(double altitudeKm, double atmosphereKm) {
    if (atmosphereKm <= 0) return 1.0f;
    return float(glm::smoothstep(atmosphereKm, atmosphereKm * 1.20, altitudeKm));
}

double surfaceRadius(const Body& b, glm::dvec3 n) {
    if (!hasSurface(b.kind)) return b.radius;
    float phase = float(b.seed & 1023u) * 0.0371f;
    float sea = b.kind == Kind::Ocean ? 0.04f : -0.8f;
    return b.radius + reliefLimit(b.radius) * reliefFraction(float(n.x), float(n.y), float(n.z), phase, sea);
}

Atlas::Atlas() {
    // Schematic Local Group orientation; intergalactic baselines are in parsecs.
    galaxies = {
        {"Milky Way", {0, 0, 0}}, {"Andromeda", {780000, 0, 0}}, {"Triangulum", {815000, 18000, 215000}}};
    systems.push_back(home());
    systems.push_back(sol());
    constexpr const char* names[][10] = {
        {"Vela Reach", "Sundrift", "Meridian", "Kestrel", "Pelagos", "Lacuna", "Cinder", "Janus", "Far Lantern",
         "Caldera"},
        {"Ilyra", "Halcyon", "Brume", "Vesper", "Nacre", "Vireo", "Talus", "Lumen", "Opaline", "Aster"},
        {"Cyrene", "Lys", "Rill", "Umber", "Iskra", "Cirrus", "Hesper", "Orison", "Thalassa", "Caelum"}};
    // Keep the original guided route indices stable, then append the large
    // deterministic catalog behind them for existing save files and tests.
    for (int g = 0; g < 3; ++g)
        for (int i = 0; i < 10; ++i)
            systems.push_back(generateSystem(g, i, names[g][i]));
    for (int g = 0; g < 3; ++g)
        for (int i = 10; i < generatedSystemsPerGalaxy; ++i)
            systems.push_back(generateSystem(g, i, proceduralSystemName(g, i)));
}

bool Atlas::contains(Address a) const {
    return a.system >= 0 && size_t(a.system) < systems.size() && a.body >= 0 &&
           size_t(a.body) < systems[a.system].bodies.size();
}

glm::dvec3 Atlas::offsetPc(int from, int to) const {
    const auto& a = systems[from];
    const auto& b = systems[to];
    return (galaxies[b.galaxy].pc - galaxies[a.galaxy].pc) + (b.pc - a.pc);
}

glm::dvec3 Atlas::displacementKm(const Position& from, Address to) const {
    return offsetPc(from.system, to.system) * kmPerPc + (at(to).km - from.km);
}

std::vector<physics::StarGPU> Atlas::starField(int galaxy,
                                               const std::vector<physics::StarGPU>& background) const {
    std::vector<physics::StarGPU> field;
    field.reserve(background.size() + systems.size() + 64 * 1024);
    Random rng{uint32_t(1951 + galaxy)};
    double angle = 2.36 * galaxy;
    for (auto star : background) {
        // Sol replaces the bundled synthetic solar twin at the same coordinates.
        if (star.pos_pc[0] == 0 && star.pos_pc[1] == 0 && star.pos_pc[2] == -10) continue;
        double x = star.pos_pc[0], z = star.pos_pc[2];
        star.pos_pc[0] = float(x * std::cos(angle) - z * std::sin(angle));
        star.pos_pc[2] = float(x * std::sin(angle) + z * std::cos(angle));
        field.push_back(star);
    }
    int distant_systems = 0;
    for (const auto& s : systems) {
        if (s.galaxy != galaxy) continue;
        for (const auto& b : s.bodies) {
            if (b.kind != Kind::Star) continue;
            physics::StarGPU star{};
            const auto pc = s.pc + b.km / kmPerPc;
            for (int k = 0; k < 3; ++k)
                star.pos_pc[k] = float(pc[k]);
            star.teff_k = b.temperature;
            star.radius_rsun = float(b.radius / (physics::kSolarRadiusM / 1000));
            star.lum_solar = star.radius_rsun * star.radius_rsun * std::pow(star.teff_k / 5772.f, 4.f);
            star.flags_extinction = 1u << 11; // Locally resolved as an analytic photosphere.
            field.push_back(star);
        }
        if (glm::length(s.pc) < 500 || background.empty() || distant_systems++ >= 64) continue;
        // Populate distant neighborhoods in their own part of the galactic disk.
        for (int i = 0; i < 1024; ++i) {
            auto star = background[rng.next() % background.size()];
            glm::dvec3 p(star.pos_pc[0], star.pos_pc[1], star.pos_pc[2]);
            p = s.pc + 0.25 * glm::dvec3(p.z, p.x, p.y);
            for (int k = 0; k < 3; ++k)
                star.pos_pc[k] = float(p[k]);
            field.push_back(star);
        }
    }
    return field;
}

void Atlas::rebase(Position& ship) const {
    if (glm::length(ship.km) < 0.5 * kmPerPc) return;
    const auto pc = ship.km / kmPerPc;
    for (int i = 0; i < int(systems.size()); ++i) {
        if (i == ship.system) continue;
        const auto delta = offsetPc(ship.system, i);
        if (glm::length(pc - delta) < 0.5) {
            ship.km -= delta * kmPerPc;
            ship.system = i;
            return;
        }
    }
}

void Navigation::notify(std::string text) {
    message = std::move(text);
    messageSeconds = 5;
}

void Navigation::engage() {
    if (charging) return;
    if (landing.gear != Gear::Flying) {
        notify("Take off before engaging warp");
        return;
    }
    charging = Route{selected, approach};
    charging->timeScale = warpTimeScale;
    mapOpen = false;
}

void Navigation::cancel() {
    if (charging) {
        charging.reset();
        notify("Warp cancelled");
    }
}

static glm::dvec3 arrivalPoint(const Atlas& atlas, const Route& route) {
    const auto& system = atlas.systems[route.target.system];
    const auto& target = atlas.at(route.target);
    glm::dvec3 sun = system.bodies[system.primary].km - target.km;
    glm::dvec3 radial = glm::normalize(glm::dvec3(0.27, 0.48, 1.0));
    if (glm::length(sun) > 0) {
        const auto lit = glm::normalize(sun);
        const auto side =
            glm::normalize(glm::cross(lit, std::abs(lit.y) < 0.9 ? glm::dvec3(0, 1, 0) : glm::dvec3(1, 0, 0)));
        radial = glm::normalize(0.46 * lit + side);
    }
    const bool low = route.approach == Approach::LowPass && hasSurface(target.kind);
    const double altitude = low ? 2.0 : std::max(0.8, target.radius * 1.8);
    if (low && target.kind == Kind::Ocean) {
        // Put the pilot over a sunlit coast or grassland when the approach allows it.
        auto east = glm::normalize(glm::cross(radial, glm::dvec3(0, 1, 0)));
        auto north = glm::cross(radial, east);
        for (int i = 0; i < 24; ++i) {
            auto candidate =
                glm::normalize(radial + 0.035 * i * (std::cos(i * 2.4) * east + std::sin(i * 2.4) * north));
            if (surfaceRadius(target, candidate) > target.radius + 0.25 && glm::dot(candidate, sun) > 0) {
                radial = candidate;
                break;
            }
        }
    }
    double surface = low ? surfaceRadius(target, radial) : target.radius;
    return target.km + radial * (surface + altitude);
}

bool Navigation::advance(const Atlas& atlas, Position& ship, double seconds) {
    seconds = std::max(0.0, seconds);
    messageSeconds = std::max(0.0, messageSeconds - seconds);
    if (!charging) return false;
    auto& route = *charging;
    route.elapsed += seconds;
    if (route.elapsed < chargeSeconds) return false;
    if (route.duration == 0) {
        route.departure = ship;
        route.arrivalKm = arrivalPoint(atlas, route);
        route.deltaKm = atlas.offsetPc(ship.system, route.target.system) * kmPerPc + (route.arrivalKm - ship.km);
        route.distanceKm = glm::length(route.deltaKm);
        // One-second acceleration and deceleration ramps, with a 1 ly/s cruise at 1x.
        route.duration = std::max(5.0, 1.0 + route.distanceKm / (kmPerLy * route.timeScale));
    }
    const double t = route.elapsed - chargeSeconds;
    if (t >= route.duration) {
        selected = route.target;
        approach = route.approach;
        ship = {selected.system, route.arrivalKm};
        charging.reset();
        notify(atlas.at(selected).name + "  /  Arrived");
        return true;
    }
    const double remaining = route.duration - t;
    const double norm = route.duration - 1;
    // Evaluate each half in its local frame so the last kilometers retain precision.
    if (t < 0.5 * route.duration) {
        route.progress = (t < 1 ? 0.5 * t * t : t - 0.5) / norm;
        ship = {route.departure.system, route.departure.km + route.deltaKm * route.progress};
    } else {
        double left = (remaining < 1 ? 0.5 * remaining * remaining : remaining - 0.5) / norm;
        route.progress = 1 - left;
        ship = {route.target.system, route.arrivalKm - route.deltaKm * left};
    }
    return false;
}

void Navigation::toggleLanding(const Atlas& atlas, const Position& ship) {
    if (charging) { notify("Leave warp before deploying gear"); return; }
    if (landing.gear == Gear::Landed) {
        landing.gear = Gear::Ascending;
        landing.elapsed = 0;
        landing.duration = 4;
        notify("Liftoff");
        return;
    }
    if (landing.gear != Gear::Flying) return;
    const auto& bodies = atlas.systems[ship.system].bodies;
    for (int i = 0; i < int(bodies.size()); ++i) {
        const auto& body = bodies[i];
        if (!hasSurface(body.kind)) continue;
        glm::dvec3 offset = ship.km - body.km;
        double distance = glm::length(offset);
        if (distance < 1 || distance > body.radius + reliefLimit(body.radius) + 15) continue;
        auto up = offset / distance;
        double ground = surfaceRadius(body, up);
        double altitude = distance - ground;
        if (altitude > 15) continue;
        if (body.kind == Kind::Ocean && ground <= body.radius + 0.001) {
            notify("Water below / find dry land");
            return;
        }
        landing = {Gear::Descending, {ship.system, i}, up, std::max(0.0, altitude), 0,
                   std::clamp(2.8 + altitude * 0.38, 2.8, 8.5)};
        notify("Gear down / powered descent");
        return;
    }
    notify("Landing requires solid ground within 15 km");
}

void Navigation::advanceLanding(const Atlas& atlas, Position& ship, double seconds) {
    if (landing.gear == Gear::Flying) return;
    const auto& body = atlas.at(landing.site);
    landing.elapsed += std::max(0.0, seconds);
    double t = std::min(1.0, landing.elapsed / landing.duration);
    double ease = t*t*(3 - 2*t);
    constexpr double deckHeightKm = 0.004; // Pilot eye height with the gear on the ground.
    double altitude = deckHeightKm;
    if (landing.gear == Gear::Ascending) {
        altitude += 0.16 * ease;
        if (t >= 1) landing.gear = Gear::Flying;
    } else if (landing.gear == Gear::Descending) {
        altitude += (landing.startAltitude - deckHeightKm) * (1 - ease);
        if (t >= 1) {
            landing.gear = Gear::Landed;
            notify("Touchdown / " + body.name);
        }
    }
    ship = {landing.site.system, body.km + landing.up * (surfaceRadius(body, landing.up) + altitude)};
}

bool Navigation::scan(const Atlas& atlas, const Position& ship) {
    const auto& worlds = atlas.systems[ship.system].bodies;
    Address best{ship.system, -1};
    double range = 4.0;
    for (int i = 0; i < int(worlds.size()); ++i) {
        const double radii = glm::length(worlds[i].km - ship.km) / worlds[i].radius;
        if (radii <= range) {
            best.body = i;
            range = radii;
        }
    }
    if (best.body < 0) {
        notify("Survey out of range  /  Approach within 4 body radii");
        return false;
    }
    lastSurvey = best;
    const bool added = surveyed.insert(best).second;
    notify(atlas.at(best).name + (added ? "  /  Survey recorded" : "  /  Already surveyed"));
    return added;
}

bool moveShip(const System& system, glm::dvec3& pos, glm::dvec3& u, double seconds) {
    const double magnitude = glm::length(u);
    if (magnitude == 0 || seconds <= 0) return false;
    const auto dir = u / magnitude;
    double travel = magnitude * (physics::kSpeedOfLight / 1000) * seconds;
    const Body* contact = nullptr;
    for (const Body& b : system.bodies) {
        if (b.kind == Kind::Gate || b.kind == Kind::Station || b.kind == Kind::Nebula) continue;
        const auto toCenter = b.km - pos;
        const double along = glm::dot(toCenter, dir);
        const bool terrain = hasSurface(b.kind);
        const double clearance = std::max(0.01, b.radius * 1e-7);
        const double base = b.radius + clearance;
        const double outer = base + (terrain ? reliefLimit(b.radius) : 0);
        if (along + outer < 0 || along - outer > travel) continue;
        const auto perp = toCenter - along * dir;
        const double perp2 = glm::dot(perp, perp);
        if (perp2 > outer * outer) continue;
        const double half = std::sqrt(outer * outer - perp2);
        double entry = std::max(0.0, along - half);
        if (entry > travel || along + half <= 0) continue;
        if (terrain) {
            const double baseChord = base * base - perp2;
            double end = std::min(travel, along + half);
            if (baseChord >= 0 && along - std::sqrt(baseChord) > entry)
                end = std::min(end, along - std::sqrt(baseChord) + 0.001);
            if (end < entry) continue;
            auto gap = [&](double t) {
                const auto r = (t - along) * dir - perp;
                const auto len = glm::length(r);
                return len - surfaceRadius(b, r / std::max(len, 1e-12)) - clearance;
            };
            double lo = entry;
            bool found = false;
            for (int n = 1; n <= 16; ++n) {
                double hi = entry + (end - entry) * n / 16.0;
                if (gap(hi) <= 0) {
                    for (int j = 0; j < 17; ++j) {
                        double mid = (hi + lo) * 0.5;
                        if (gap(mid) > 0)
                            lo = mid;
                        else
                            hi = mid;
                    }
                    entry = lo;
                    found = true;
                    break;
                }
                lo = hi;
            }
            if (!found) continue;
        } else if (along <= 0)
            continue;
        travel = entry;
        contact = &b;
    }
    pos += travel * dir;
    if (!contact) return false;
    auto up = glm::normalize(pos - contact->km);
    if (hasSurface(contact->kind)) {
        // Remove motion into the local slope while retaining tangential flight.
        const auto axis = std::abs(up.y) < 0.98 ? glm::dvec3(0, 1, 0) : glm::dvec3(1, 0, 0);
        const auto tx = glm::normalize(glm::cross(up, axis));
        const auto ty = glm::cross(up, tx);
        constexpr double eps = 0.00018;
        const double r = surfaceRadius(*contact, up);
        double dx = surfaceRadius(*contact, glm::normalize(up + eps * tx)) - r;
        double dy = surfaceRadius(*contact, glm::normalize(up + eps * ty)) - r;
        up = glm::normalize(up - (dx * tx + dy * ty) / (eps * r));
    }
    u -= std::min(0.0, glm::dot(u, up)) * up;
    return true;
}

} // namespace relsim::explore
