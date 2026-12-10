#include <cmath>
#include <cstdio>
#include <cstdlib>

#include "physics/relativity_fp64.hpp"

using namespace relsim::physics;

namespace {

int g_failures = 0;

void expect(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "[FAIL] %s\n", msg);
        ++g_failures;
    } else {
        std::fprintf(stdout, "[PASS] %s\n", msg);
    }
}

void testCancellationFreeRapidity() {
    const auto rs = stateFromGamma(1.0e6);
    const double exact_omb = 1.0 / (rs.gamma * (rs.gamma + std::sqrt(rs.gamma * rs.gamma - 1.0)));
    const double rel_err = std::abs(rs.one_minus_beta - exact_omb) / exact_omb;
    expect(std::abs(rs.gamma - 1.0e6) / 1.0e6 < 1e-12, "Rapidity gamma=1e6 roundtrip");
    expect(rel_err < 1e-12, "Cancellation-free (1 - beta) at gamma=1e6 < 1e-12 rel err");
}

void testPreProjectedBoostFP64() {
    CameraConfig cfg{};
    cfg.width        = 3840;
    cfg.height       = 2160;
    cfg.vfov_deg     = 0.001;
    cfg.velocity_dir = glm::normalize(glm::dvec3(0.37, -0.21, -0.905));
    cfg.forward      = cfg.velocity_dir;
    const auto vb    = buildVelocityBasis(cfg.velocity_dir);
    cfg.right        = vb.e1;
    cfg.up           = vb.e2;
    cfg.rapidity_eta = std::acosh(1.0e6);

    const auto pc = buildCameraBoostPC(cfg, 0, 0, 0, 0, false);

    const auto br = boostRayFP64Ref(0.0, 0.0, pc);
    const double exact_d = pc.gamma * (1.0 + pc.beta);
    const double d_rel_err = std::abs(br.doppler - exact_d) / exact_d;
    const double norm_err  = std::abs(glm::length(br.d_rest) - 1.0);
    expect(d_rel_err < 1e-12, "FP64 boost Doppler accuracy at gamma=1e6 < 1e-12");
    expect(norm_err < 1e-14, "FP64 boost d_rest unit normalization < 1e-14");
}

void testObjectFrameNullRayInvariance() {
    const glm::dvec3 x_obs(12.5, -3.1, 4.2);
    const double     t_obs = 7.3;
    const glm::dvec3 d_world = glm::normalize(glm::dvec3(-0.4, 0.3, -0.866));
    const glm::dvec3 x_obj0(0.0, 0.0, -50.0);
    const glm::dvec3 v_hat = glm::normalize(glm::dvec3(0.6, 0.2, -0.774596669));
    const auto r = transformRayToObjectFrame(x_obs, t_obs, d_world, x_obj0, v_hat, 0.8);
    const double norm_err = std::abs(glm::length(r.d_obj) - 1.0);
    expect(norm_err < 1e-14, "S_obj null ray Lorentz invariance (|d_obj| - 1 < 1e-14)");
}

void testFloatingOrigin100AU() {
    // Ship at 100 AU, planet 1000 km away -> FP64 subtraction retains sub-millimeter precision
    const glm::dvec3 ship_pos(100.0 * kAuMeters, -12.3 * kAuMeters, 4.7 * kAuMeters);
    const glm::dvec3 delta(1.0e6, -2.5e5, -7.5e5);
    const glm::dvec3 planet_pos = ship_pos + delta;
    const glm::dvec3 shifted    = floatingOriginShift(planet_pos, ship_pos);
    const double err_m = glm::length(shifted - delta);
    expect(err_m < 1e-2, "FP64 floating origin at 100 AU preserves sub-cm precision");
}

void testEquirectangularJacobian() {
    // Compare analytical Jacobian against finite-difference equirectangular UV on sphere
    constexpr double kPi = 3.14159265358979323846;
    const double R = 10.0;
    const glm::dvec3 n = glm::normalize(glm::dvec3(0.4, 0.5, 0.76811457));
    const glm::dvec3 t = glm::normalize(glm::cross(glm::dvec3(0.0, 1.0, 0.0), n));
    const double eps = 1e-6;
    const glm::dvec3 dp = t * eps;

    auto uvOf = [&](const glm::dvec3& nn) {
        const double u = std::atan2(nn.z, nn.x) / (2.0 * kPi) + 0.5;
        const double v = std::acos(std::clamp(nn.y, -1.0, 1.0)) / kPi;
        return glm::dvec2(u, v);
    };

    const glm::dvec3 n_plus  = glm::normalize(n + (dp / R));
    const glm::dvec3 n_minus = glm::normalize(n - (dp / R));
    const glm::dvec2 fd_duv  = 0.5 * (uvOf(n_plus) - uvOf(n_minus));
    const glm::dvec2 an_duv  = equirectangularSphereJacobian(n, dp, R);
    const double rel_err = glm::length(an_duv - fd_duv) / std::max(glm::length(fd_duv), 1e-12);
    expect(rel_err < 1e-6, "Equirectangular ray-cone Jacobian matches finite diff (< 1e-6)");
}

void testBlackbodyCIE() {
    const auto s801   = evaluateBlackbodyCIE(801.0);
    const auto s5778  = evaluateBlackbodyCIE(5778.0);
    const auto s38544 = evaluateBlackbodyCIE(38544.0);

    expect(std::abs(s801.x_cie - 0.6631) < 0.0005 && std::abs(s801.y_cie - 0.3363) < 0.0005,
           "Wyman-Sloan-Shirley CIE xy at 801 K == (0.6631, 0.3363)");
    expect(std::abs(s5778.x_cie - 0.3262) < 0.0005 && std::abs(s5778.y_cie - 0.3360) < 0.0005,
           "Wyman-Sloan-Shirley CIE xy at 5778 K == (0.3262, 0.3360)");
    expect(std::abs(s38544.x_cie - 0.2477) < 0.0005 && std::abs(s38544.y_cie - 0.2452) < 0.0005,
           "Wyman-Sloan-Shirley CIE xy at 38544 K == (0.2477, 0.2452)");
}

void testRindler1g() {
    const auto r1 = evaluateRindlerRearBeacon(1.0);
    const auto r5 = evaluateRindlerRearBeacon(5.0);
    expect(std::abs(r1.flux_ev - (-5.96)) < 0.01, "Rindler 1g rear flux at tau=1 yr == -5.96 EV");
    expect(std::abs(r5.flux_ev - (-29.79)) < 0.01, "Rindler 1g rear flux at tau=5 yr == -29.79 EV");
    expect(std::abs(r5.t_ret_beacon_yr - 0.963161) < 1e-5, "Rindler 1g t_ret at tau=5 yr == 0.963161 yr");
}

} // namespace

int main() {
    testCancellationFreeRapidity();
    testPreProjectedBoostFP64();
    testObjectFrameNullRayInvariance();
    testFloatingOrigin100AU();
    testEquirectangularJacobian();
    testBlackbodyCIE();
    testRindler1g();
    if (g_failures > 0) {
        std::fprintf(stderr, "CPU tests FAILED (%d failures)\n", g_failures);
        return 1;
    }
    std::fprintf(stdout, "All CPU physics & colorimetry tests PASSED.\n");
    return 0;
}
