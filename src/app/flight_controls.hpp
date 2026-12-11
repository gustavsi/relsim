#pragma once

#include <cmath>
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

} // namespace relsim::app
