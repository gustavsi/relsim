#pragma once

#include <algorithm>
#include <cmath>
#include "physics/relativity_fp64.hpp"
#include <glm/gtc/quaternion.hpp>

namespace relsim::app {

// All three rates are in ship space. The ship looks down -Z, so positive bank lowers its right wing.
inline glm::dquat steerShip(glm::dquat attitude, glm::dvec3& rate, double pitch, double yaw,
                            double bank, double sensitivity, double seconds) {
    const glm::dvec3 target(pitch * sensitivity, -yaw * sensitivity, bank * 1.25 * sensitivity);
    rate += (target - rate) * -std::expm1(-15.0 * seconds);
    const auto yawStep = glm::angleAxis(rate.y * seconds, glm::dvec3(0, 1, 0));
    const auto pitchStep = glm::angleAxis(rate.x * seconds, glm::dvec3(1, 0, 0));
    const auto rollStep = glm::angleAxis(rate.z * seconds, glm::dvec3(0, 0, -1));
    return glm::normalize(attitude * yawStep * pitchStep * rollStep);
}

// Integrate engine impulse in world space. Input direction is the ship's commanded
// thrust (its magnitude is the analog throttle). Attitude alone never supplies impulse.
inline glm::dvec3 advanceDrive(glm::dvec3 u, glm::dvec3 thrust, double power, double groundKm,
                               bool surfaceAssist, double seconds) {
    constexpr double c = physics::kSpeedOfLight / 1000.0;
    if (seconds <= 0) return u;
    const double speed = glm::length(u);
    const glm::dvec3 travelDirection = speed > 0 ? u / speed : glm::dvec3(0);
    const double engineAccel = power * (0.00045 + 1.05 * speed);
    const double h = std::clamp(groundKm, 0.0, 100.0);
    const double assist = surfaceAssist ? 1.0 - glm::smoothstep(75.0, 100.0, h) : 0.0;
    // Target full-throttle speed (km/s) above local terrain, with trim authority near touchdown.
    const double surfaceLimit = power * (0.12 + 0.20 * h + 0.002 * h * h) / c;
    if (assist > 0 && speed > surfaceLimit) {
        // The approach governor can brake along the flight path, within the engine's impulse budget.
        double brake = std::min(engineAccel * seconds, (speed - surfaceLimit) * -std::expm1(-2.2 * seconds));
        u -= travelDirection * (assist * brake);
    }

    const double input = glm::length(thrust);
    if (input == 0) return u;
    const auto axis = thrust / input;
    const double throttle = std::min(input, 1.0);
    double accel = engineAccel;
    if (speed > 0) {
        // The high-speed cruise drive builds longitudinal momentum. Its transverse acceleration is finite.
        const double sine = glm::length(glm::cross(travelDirection, axis));
        if (sine > 0) accel = std::min(accel, (60.0 * power / c) / sine);
    }
    double impulse = accel * throttle * seconds;
    if (assist > 0) {
        double headroom = std::max(0.0, surfaceLimit * throttle - glm::dot(u, axis));
        double approachImpulse = std::min(impulse, headroom * -std::expm1(-3.5 * seconds));
        impulse = glm::mix(impulse, approachImpulse, assist);
    }
    u += axis * impulse;
    constexpr double maxProperSpeed = 250000.0;
    const double resultSpeed = glm::length(u);
    if (resultSpeed > maxProperSpeed) u *= maxProperSpeed / resultSpeed;
    return u;
}

} // namespace relsim::app
