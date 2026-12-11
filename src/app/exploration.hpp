#pragma once

#include "physics/relativity_fp64.hpp"

#include <compare>
#include <optional>
#include <set>
#include <string>
#include <vector>

namespace relsim::explore {

inline constexpr double kmPerPc = physics::kParsecMeters / 1000.0;
inline constexpr double kmPerAu = physics::kAuMeters / 1000.0;
inline constexpr double chargeSeconds = 3.0;
// The atlas keeps the first ten named systems per galaxy for guided routes and
// streams thousands of additional deterministic systems from the same seed.
// Their coordinates and planetary families are reproducible between launches.
inline constexpr int generatedSystemsPerGalaxy = 16384;

enum class Kind { Ocean, Rock, Desert, Ice, Gas, RingedGas, IceGiant, Cloud, Star, Gate, BlackHole, Nebula, Station };
const char* description(Kind kind);
bool hasSurface(Kind kind);

inline constexpr double terraNovaAtmosphereKm = 420.0;
inline constexpr double aresAtmosphereKm = 180.0;

struct Body {
    std::string name;
    Kind kind;
    glm::dvec3 km;
    double radius;
    uint32_t seed;
    float temperature = 0;
    bool settled = false;
    double atmosphereOverrideKm = 0;
};

double atmosphereHeightKm(const Body& body);
float starfieldVisibility(double altitudeKm, double atmosphereKm);
double surfaceRadius(const Body& body, glm::dvec3 normal);

struct System {
    std::string name;
    int galaxy;
    glm::dvec3 pc; // Relative to the galaxy anchor.
    std::vector<Body> bodies;
    int primary;
};

struct Galaxy {
    std::string name;
    glm::dvec3 pc;
};

struct Address {
    int system = 0;
    int body = 0;
    auto operator<=>(const Address&) const = default;
};

struct Position {
    int system = 0;
    glm::dvec3 km{0}; // Relative to the system. Never add this to an absolute universe-space double.
};

struct Atlas {
    Atlas();
    std::vector<Galaxy> galaxies;
    std::vector<System> systems;
    const Body& at(Address a) const {
        return systems.at(a.system).bodies.at(a.body);
    }
    bool contains(Address a) const;
    glm::dvec3 offsetPc(int from, int to) const;
    glm::dvec3 displacementKm(const Position& from, Address to) const;
    void rebase(Position& ship) const;
    std::vector<physics::StarGPU> starField(int galaxy, const std::vector<physics::StarGPU>& background) const;
};

enum class Approach { StandOff, LowPass };
inline constexpr double kmPerLy = physics::kLightYearM / 1000.0;
enum class Gear { Flying, Descending, Landed, Ascending };
struct Landing {
    Gear gear = Gear::Flying;
    Address site{};
    glm::dvec3 up{0, 1, 0};
    double startAltitude = 0, elapsed = 0, duration = 0;
};
struct Route {
    Address target;
    Approach approach;
    double elapsed = 0;
    double duration = 0;
    Position departure{};
    glm::dvec3 arrivalKm{0};
    glm::dvec3 deltaKm{0};
    double distanceKm = 0;
    double progress = 0;
    int timeScale = 1;
};

struct Navigation {
    Address selected{};
    Address lastSurvey{};
    Approach approach = Approach::StandOff;
    std::optional<Route> charging;
    int warpTimeScale = 1;
    Landing landing;
    void toggleLanding(const Atlas& atlas, const Position& ship);
    void advanceLanding(const Atlas& atlas, Position& ship, double seconds);
    std::set<Address> surveyed;
    bool mapOpen = false;
    bool scanRequested = false;
    std::string message;
    double messageSeconds = 0;
    void notify(std::string text);
    void engage();
    void cancel();
    bool advance(const Atlas& atlas, Position& ship, double seconds);
    bool scan(const Atlas& atlas, const Position& ship);
};

// Sweep the entire proper-time step so a relativistic ship cannot tunnel through a planet.
bool moveShip(const System& system, glm::dvec3& position, glm::dvec3& properVelocity, double seconds);

} // namespace relsim::explore
