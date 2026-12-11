#pragma once

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <vector>

#include <glm/glm.hpp>

namespace relsim::physics {

inline constexpr double kSpeedOfLight = 299792458.0;            // m/s (exact SI)
inline constexpr double kPlanckH      = 6.62607015e-34;         // J*s (exact SI)
inline constexpr double kBoltzmannK   = 1.380649e-23;           // J/K (exact SI)
inline constexpr double kKcd          = 683.002;                // lm/W (CIE photopic)
inline constexpr double kParsecMeters = 3.0856775814913673e16;  // m (IAU 2012)
inline constexpr double kAuMeters     = 1.495978707e11;         // m (IAU 2012)
inline constexpr double kLightYearM   = 9.4607304725808e15;     // m (IAU)
inline constexpr double kJulianYearS  = 31557600.0;             // s (365.25 days)
inline constexpr double kSolarRadiusM = 6.957e8;                // m (IAU 2015)
inline constexpr double kSolarLumW    = 3.828e26;               // W (IAU 2015)
inline constexpr double kStandardG    = 9.80665;                // m/s^2
inline constexpr double kCmbTempK     = 2.72548;                // K (COBE/FIRAS)

// Blackbody LUT log10(T) bounds matching shaders/spectral/blackbody_lut.slang
inline constexpr uint32_t kBlackbodyLutSize  = 1024;
inline constexpr double   kBlackbodyLog10Min = 2.0;  // 10^2 = 100 K
inline constexpr double   kBlackbodyLog10Max = 7.0;  // 10^7 = 10,000,000 K

inline constexpr uint32_t kMaxMovingTlasGroups = 8;

// Kraus-Zahn relativistic feature flags (CameraBoostPC::flags)
enum RelativisticFlags : uint32_t {
    kRelFlagAberration      = 1u << 0,
    kRelFlagDopplerShift    = 1u << 1,
    kRelFlagBeamingD4       = 1u << 2,
    kRelFlagFiniteLightTime = 1u << 3,
    kRelFlagSurfaceGridTex  = 1u << 4,
    kRelFlagRichVisuals     = 1u << 5, // Next-gen procedural PBR planets & sci-fi hull greebling (interactive only)
    kRelFlagAllPhysics      = kRelFlagAberration | kRelFlagDopplerShift | kRelFlagBeamingD4 | kRelFlagFiniteLightTime,
};

// Push constant layout shared verbatim with shaders/common/types.slang (256 B <= 256 B Vulkan 1.4)
struct CameraBoostPC {
    // 9 pre-projected camera basis scalars in velocity basis (v_hat, e1, e2)
    double f_para;
    double r_para;
    double u_para;
    double f_p1;
    double r_p1;
    double u_p1;
    double f_p2;
    double r_p2;
    double u_p2;

    // Cancellation-free Lorentz boost parameters
    double beta;
    double gamma;
    double one_minus_beta; // exp(-eta) / cosh(eta)

    // Velocity orthonormal basis (FP32 for fast post-boost reconstruction)
    float    v_hat[3];
    uint32_t flags; // RelativisticFlags bitmask

    float    e1[3];
    uint32_t width;

    float    e2[3];
    uint32_t height;

    // Camera floating origin (usually 0,0,0 in floating-origin render space)
    float    cam_origin[3];
    uint32_t sphere_count;

    float    tan_half_fov_x;
    float    tan_half_fov_y;
    uint32_t star_count;
    uint32_t has_tlas;

    float    cmb_temp_k;
    float    exposure_scale;
    uint32_t enable_fp64_gate; // 0: CF-FP32 global path, 1: wave-gated FP64, 2: force FP64
    uint32_t scene_mode;       // 0: full scene, 1: CMB-only

    uint64_t spheres_bda;
    uint64_t stars_bda;

    // Milestone 2: moving TLAS kinematic groups, 1-pixel GPU probe, and FP64 observer coordinate time
    uint64_t moving_groups_bda;
    uint64_t probe_bda;
    double   t_obs_scene; // c * t_obs in scene length units (meters or light-years)
    uint32_t moving_group_count;
    float    visual_time_s;
    uint32_t atmosphere_index; // Nearest world with a visible atmospheric shell, or UINT32_MAX.
    float    space_visibility;
    uint64_t mesh_table_bda; // Optional BDA to MeshGeomEntry[] for exact 3D BVH8 triangle normals
};
static_assert(sizeof(CameraBoostPC) == 256, "CameraBoostPC must be exactly 256 bytes");
static_assert(sizeof(CameraBoostPC) <= 256, "CameraBoostPC must fit inside 256-byte Vulkan 1.4 push constants");

// Analytic sphere descriptor (112 bytes, 16-byte aligned)
// Includes FP64 floating-origin relative center & radius for exact 1-pixel probe retarded clock
struct alignas(16) AnalyticSphere {
    float    center[3];        // 12 B: Floating-origin relative center in FP32
    float    radius;           //  4 B: Radius in scene units
    float    albedo_xyz[3];    // 12 B: Diffuse CIE XYZ albedo
    float    emissive_scale;   //  4 B: Emissive multiplier (0 = diffuse)
    float    vel_beta[3];      // 12 B: Uniform velocity vector v_obj / c in S_world
    float    gamma;            //  4 B: Lorentz factor of sphere rest frame S_obj
    float    temp_k;           //  4 B: Rest blackbody temperature K (0 = non-thermal)
    uint32_t material_id;      //  4 B: 0 = Lambertian, 1 = Textured grid (SampleGrad), 2 = Blackbody beacon
    float    rest_bol_flux;    //  4 B: Reference rest bolometric radiance (for Rindler Gate 5)
    float    atmosphere_km;    //  4 B: outer atmospheric boundary above the mean radius
    double   center_d[3];      // 24 B: Exact FP64 floating-origin center (1-100 AU & multi-ly)
    double   radius_d;
    float    light_dir[3];
    uint32_t surface_seed;
};
static_assert(sizeof(AnalyticSphere) == 112);

// Moving kinematic TLAS group descriptor (64 bytes, 16-byte aligned)
struct alignas(16) MovingTlasGroup {
    float    x_obj0[3];        // 12 B: Floating-origin position of S_obj origin at t=0
    float    beta_obj;         //  4 B: |v_obj| / c
    float    v_obj_hat[3];     // 12 B: Unit velocity direction in S_world
    float    gamma_obj;        //  4 B: Lorentz factor
    float    bound_center[3];  // 12 B: Bounding sphere center in S_obj
    float    bound_radius;     //  4 B: Bounding sphere radius in S_obj
    uint32_t tlas_slot;        //  4 B: Index into tlas_array (1..8)
    uint32_t custom_id_base;   //  4 B: Base ID offset for diagnostics
    float    one_minus_beta;   //  4 B: Cancellation-free 1 - beta_obj
    uint32_t pad0;             //  4 B
};
static_assert(sizeof(MovingTlasGroup) == 64);

// 1-pixel GPU center reticle probe written by pixel (width/2, height/2) (64 bytes)
struct alignas(16) GpuProbeResult {
    double   t_ret_scene;      //  8 B: Exact retarded emission time t_obs - lambda_world (FP64)
    double   tau_emit_scene;   //  8 B: Surface proper emission time in S_obj (FP64)
    double   lambda_world;     //  8 B: Past light-cone world distance (FP64)
    double   doppler_total;    //  8 B: Combined Doppler factor D_total (FP64)
    double   bolometric_flux;  //  8 B: Bolometric radiance D_total^4 * rest_bol_flux (FP64)
    float    linear_xyz[3];    // 12 B: Linear CIE XYZ radiance at center pixel
    float    hit_id;           //  4 B: Hit ID (0=sky, 1..999=sphere, 1000+=static BVH, 3000+=moving BVH)
    uint32_t valid;            //  4 B: 1 if written
    uint32_t pad0;             //  4 B
};
static_assert(sizeof(GpuProbeResult) == 64);

struct alignas(16) PointStar {
    float    world_pos[3];
    float    distance_pc;
    float    lum_solar;
    float    teff_k;
    float    radius_rsun;
    float    angular_radius_rad;
    float    flux_xyz[3];
    uint32_t flags;
};
static_assert(sizeof(PointStar) == 48);

// 32-byte GPU star catalog entry (used in Milestone 3 AT-HYG + Gaia DR4 pipeline)
struct alignas(16) StarGPU {
    float    pos_pc[3];
    float    lum_solar;
    float    teff_k;
    float    radius_rsun;
    int16_t  vel_kms[3];
    uint16_t flags_extinction;
};
static_assert(sizeof(StarGPU) == 32);

struct RapidityState {
    double eta            = 0.0;
    double beta           = 0.0;
    double gamma          = 1.0;
    double one_minus_beta = 1.0;
};

[[nodiscard]] inline RapidityState stateFromRapidity(double eta) noexcept {
    RapidityState s{};
    s.eta = std::max(0.0, eta);
    if (s.eta == 0.0) {
        s.beta           = 0.0;
        s.gamma          = 1.0;
        s.one_minus_beta = 1.0;
        return s;
    }
    s.gamma          = std::cosh(s.eta);
    s.beta           = std::tanh(s.eta);
    s.one_minus_beta = std::exp(-s.eta) / s.gamma;
    return s;
}

[[nodiscard]] inline RapidityState stateFromBeta(double beta) noexcept {
    beta = std::clamp(beta, 0.0, 1.0 - 1e-15);
    return stateFromRapidity(std::atanh(beta));
}

[[nodiscard]] inline RapidityState stateFromGamma(double gamma) noexcept {
    gamma = std::max(1.0, gamma);
    return stateFromRapidity(std::acosh(gamma));
}

struct VelocityBasis {
    glm::dvec3 v_hat{0.0, 0.0, -1.0};
    glm::dvec3 e1{1.0, 0.0, 0.0};
    glm::dvec3 e2{0.0, 1.0, 0.0};
};

[[nodiscard]] inline VelocityBasis buildVelocityBasis(const glm::dvec3& velocity_dir) noexcept {
    VelocityBasis b{};
    const double len = glm::length(velocity_dir);
    b.v_hat = (len > 1e-15) ? (velocity_dir / len) : glm::dvec3(0.0, 0.0, -1.0);
    const glm::dvec3 ref = (std::abs(b.v_hat.y) < 0.9) ? glm::dvec3(0.0, 1.0, 0.0)
                                                      : glm::dvec3(1.0, 0.0, 0.0);
    b.e1 = glm::normalize(glm::cross(ref, b.v_hat));
    b.e2 = glm::normalize(glm::cross(b.v_hat, b.e1));
    return b;
}

// Camera-centered floating-origin shift in FP64 (for 1-100 AU & multi-light-year scales)
[[nodiscard]] inline glm::dvec3 floatingOriginShift(const glm::dvec3& object_world_pos,
                                                    const glm::dvec3& observer_world_pos) noexcept {
    return object_world_pos - observer_world_pos;
}

struct CameraConfig {
    glm::dvec3 world_pos{0.0, 0.0, 0.0};
    glm::vec3  local_origin{0.0f, 0.0f, 0.0f}; // Floating-origin relative ship position for interactive flight
    glm::vec3  star_pos_pc{0.0f, 0.0f, 0.0f};  // Interstellar ship position in parsecs inside 3D star catalog
    double     t_obs_scene    = 0.0; // c * t_obs in scene length units
    glm::dvec3 forward{0.0, 0.0, -1.0};
    glm::dvec3 right{1.0, 0.0, 0.0};
    glm::dvec3 up{0.0, 1.0, 0.0};
    glm::dvec3 velocity_dir{0.0, 0.0, -1.0};
    double     rapidity_eta   = 0.0;
    double     vfov_deg       = 60.0;
    uint32_t   width          = 1280;
    uint32_t   height         = 720;
    float      cmb_temp_k     = static_cast<float>(kCmbTempK);
    float      exposure_scale = 1.0f;
    uint32_t   scene_mode     = 0;
    uint32_t   rel_flags      = kRelFlagAllPhysics;
    int        fp64_gate_override = -1; // -1: auto, 0: force CF-FP32, 1: wave-gated FP64, 2: force FP64
};

// Build 256-byte push constants pre-projected onto (v_hat, e1, e2) in FP64
[[nodiscard]] inline CameraBoostPC buildCameraBoostPC(const CameraConfig& cfg,
                                                      uint64_t spheres_bda,
                                                      uint32_t sphere_count,
                                                      uint64_t stars_bda,
                                                      uint32_t star_count,
                                                      bool has_tlas,
                                                      uint64_t moving_groups_bda = 0,
                                                      uint32_t moving_group_count = 0,
                                                      uint64_t probe_bda = 0,
                                                      uint64_t mesh_table_bda = 0) noexcept {
    const RapidityState rs = stateFromRapidity(cfg.rapidity_eta);
    const VelocityBasis vb = buildVelocityBasis(cfg.velocity_dir);

    const double aspect        = static_cast<double>(cfg.width) / static_cast<double>(cfg.height);
    const double vfov_rad      = cfg.vfov_deg * (3.14159265358979323846 / 180.0);
    const double tan_half_fovy = std::tan(0.5 * vfov_rad);
    const double tan_half_fovx = tan_half_fovy * aspect;

    const glm::dvec3 f = glm::normalize(cfg.forward);
    const glm::dvec3 r = glm::normalize(cfg.right) * tan_half_fovx;
    const glm::dvec3 u = glm::normalize(cfg.up) * tan_half_fovy;

    CameraBoostPC pc{};
    pc.f_para = glm::dot(f, vb.v_hat);
    pc.r_para = glm::dot(r, vb.v_hat);
    pc.u_para = glm::dot(u, vb.v_hat);

    pc.f_p1 = glm::dot(f, vb.e1);
    pc.r_p1 = glm::dot(r, vb.e1);
    pc.u_p1 = glm::dot(u, vb.e1);

    pc.f_p2 = glm::dot(f, vb.e2);
    pc.r_p2 = glm::dot(r, vb.e2);
    pc.u_p2 = glm::dot(u, vb.e2);

    pc.beta           = rs.beta;
    pc.gamma          = rs.gamma;
    pc.one_minus_beta = rs.one_minus_beta;

    pc.v_hat[0] = static_cast<float>(vb.v_hat.x);
    pc.v_hat[1] = static_cast<float>(vb.v_hat.y);
    pc.v_hat[2] = static_cast<float>(vb.v_hat.z);
    pc.flags    = cfg.rel_flags;

    pc.e1[0]  = static_cast<float>(vb.e1.x);
    pc.e1[1]  = static_cast<float>(vb.e1.y);
    pc.e1[2]  = static_cast<float>(vb.e1.z);
    pc.width  = cfg.width;

    pc.e2[0]  = static_cast<float>(vb.e2.x);
    pc.e2[1]  = static_cast<float>(vb.e2.y);
    pc.e2[2]  = static_cast<float>(vb.e2.z);
    pc.height = cfg.height;

    pc.cam_origin[0] = cfg.local_origin.x;
    pc.cam_origin[1] = cfg.local_origin.y;
    pc.cam_origin[2] = cfg.local_origin.z;
    pc.sphere_count  = sphere_count;

    pc.tan_half_fov_x = static_cast<float>(tan_half_fovx);
    pc.tan_half_fov_y = static_cast<float>(tan_half_fovy);
    pc.star_count     = star_count;
    pc.has_tlas       = has_tlas ? 1u : 0u;

    pc.cmb_temp_k     = cfg.cmb_temp_k;
    pc.exposure_scale = cfg.exposure_scale;
    if (cfg.fp64_gate_override >= 0) {
        pc.enable_fp64_gate = static_cast<uint32_t>(cfg.fp64_gate_override);
    } else if (rs.gamma >= 20.0 || cfg.vfov_deg < 2.0) {
        pc.enable_fp64_gate = 1u;
    } else {
        pc.enable_fp64_gate = 0u;
    }
    pc.scene_mode = cfg.scene_mode;

    pc.spheres_bda        = spheres_bda;
    pc.stars_bda          = stars_bda;
    pc.moving_groups_bda  = moving_groups_bda;
    pc.probe_bda          = probe_bda;
    pc.t_obs_scene        = cfg.t_obs_scene;
    pc.moving_group_count = moving_group_count;
    pc.atmosphere_index   = UINT32_MAX;
    pc.space_visibility   = 1.0f;
    pc.mesh_table_bda     = mesh_table_bda;
    return pc;
}

struct BoostResultFP64 {
    glm::dvec3 d_rest;
    double     doppler;
};

[[nodiscard]] inline BoostResultFP64 boostRayFP64Ref(double ndc_x, double ndc_y, const CameraBoostPC& pc) noexcept {
    const double px = std::fma(ndc_x, pc.r_para, std::fma(ndc_y, pc.u_para, pc.f_para));
    const double py = std::fma(ndc_x, pc.r_p1, std::fma(ndc_y, pc.u_p1, pc.f_p1));
    const double pz = std::fma(ndc_x, pc.r_p2, std::fma(ndc_y, pc.u_p2, pc.f_p2));

    const double perp2 = std::fma(py, py, pz * pz);
    const double len2  = std::fma(px, px, perp2);
    const double invL  = 1.0 / std::sqrt(len2);
    const double L     = len2 * invL;

    const double one_m_ct = (px >= 0.0) ? (perp2 / (L * (L + px))) : (1.0 - px * invL);
    const double denom    = std::fma(pc.beta, one_m_ct, pc.one_minus_beta);

    const double inv_g_denom = 1.0 / (pc.gamma * denom);
    const double rest_para   = (pc.one_minus_beta - one_m_ct) / denom;
    const double perp_scale  = invL * inv_g_denom;

    const glm::dvec3 v_hat(pc.v_hat[0], pc.v_hat[1], pc.v_hat[2]);
    const glm::dvec3 e1(pc.e1[0], pc.e1[1], pc.e1[2]);
    const glm::dvec3 e2(pc.e2[0], pc.e2[1], pc.e2[2]);

    BoostResultFP64 res{};
    res.doppler = inv_g_denom;
    res.d_rest  = glm::normalize(rest_para * v_hat + (py * perp_scale) * e1 + (pz * perp_scale) * e2);
    return res;
}

// Transform a past light-cone null ray from S_world to an object's instantaneous rest frame S_obj
struct ObjectFrameRay {
    glm::dvec3 o_obj;
    double     t_obs_obj;
    glm::dvec3 d_obj;
    double     kappa_obj;
};

[[nodiscard]] inline ObjectFrameRay transformRayToObjectFrame(const glm::dvec3& x_obs,
                                                              double t_obs,
                                                              const glm::dvec3& d_world,
                                                              const glm::dvec3& x_obj0,
                                                              const glm::dvec3& v_obj_hat,
                                                              double beta_obj) noexcept {
    const double     gamma_obj = 1.0 / std::sqrt(1.0 - beta_obj * beta_obj);
    const glm::dvec3 dx0       = x_obs - x_obj0;
    const double     dx0_para  = glm::dot(dx0, v_obj_hat);
    const glm::dvec3 dx0_perp  = dx0 - dx0_para * v_obj_hat;

    const double     dw_para = glm::dot(d_world, v_obj_hat);
    const glm::dvec3 dw_perp = d_world - dw_para * v_obj_hat;

    ObjectFrameRay out{};
    out.o_obj     = dx0_perp + gamma_obj * (dx0_para - beta_obj * t_obs) * v_obj_hat;
    out.t_obs_obj = gamma_obj * (t_obs - beta_obj * dx0_para);
    out.kappa_obj = gamma_obj * (1.0 + beta_obj * dw_para);
    out.d_obj     = (dw_perp + gamma_obj * (dw_para + beta_obj) * v_obj_hat) / out.kappa_obj;
    return out;
}

// Analytical equirectangular sphere UV Jacobian for ray-cone LOD (verified < 4.6e-7 rel err)
[[nodiscard]] inline glm::dvec2 equirectangularSphereJacobian(const glm::dvec3& n,
                                                              const glm::dvec3& dp,
                                                              double radius) noexcept {
    constexpr double kPi = 3.14159265358979323846;
    const double horiz2 = std::max(n.x * n.x + n.z * n.z, 1e-6);
    const double sin_th = std::max(std::sqrt(std::max(1.0 - n.y * n.y, 0.0)), 1e-6);
    const double du     = (n.x * dp.z - n.z * dp.x) / (2.0 * kPi * radius * horiz2);
    const double dv     = -dp.y / (kPi * radius * sin_th);
    return {du, dv};
}

// Wyman, Sloan & Shirley (2013) multi-lobe piecewise Gaussian fit to CIE 1931 2-deg CMFs
[[nodiscard]] inline double cieXFit1931(double wave_nm) noexcept {
    const double t1 = (wave_nm - 442.0) * ((wave_nm < 442.0) ? 0.0624 : 0.0374);
    const double t2 = (wave_nm - 599.8) * ((wave_nm < 599.8) ? 0.0264 : 0.0323);
    const double t3 = (wave_nm - 501.1) * ((wave_nm < 501.1) ? 0.0490 : 0.0382);
    return 0.362 * std::exp(-0.5 * t1 * t1)
         + 1.056 * std::exp(-0.5 * t2 * t2)
         - 0.065 * std::exp(-0.5 * t3 * t3);
}

[[nodiscard]] inline double cieYFit1931(double wave_nm) noexcept {
    const double t1 = (wave_nm - 568.8) * ((wave_nm < 568.8) ? 0.0213 : 0.0247);
    const double t2 = (wave_nm - 530.9) * ((wave_nm < 530.9) ? 0.0613 : 0.0322);
    return 0.821 * std::exp(-0.5 * t1 * t1)
         + 0.286 * std::exp(-0.5 * t2 * t2);
}

[[nodiscard]] inline double cieZFit1931(double wave_nm) noexcept {
    const double t1 = (wave_nm - 437.0) * ((wave_nm < 437.0) ? 0.0845 : 0.0278);
    const double t2 = (wave_nm - 459.0) * ((wave_nm < 459.0) ? 0.0385 : 0.0725);
    return 1.217 * std::exp(-0.5 * t1 * t1)
         + 0.681 * std::exp(-0.5 * t2 * t2);
}

struct BlackbodySample {
    double x_cie;
    double y_cie;
    double z_cie;
    double L_vis_cd_m2;
    double log2_L_vis;
};

[[nodiscard]] inline BlackbodySample evaluateBlackbodyCIE(double temp_k) noexcept {
    constexpr double kWaveMin  = 360.0;
    constexpr double kWaveMax  = 830.0;
    constexpr int    kSteps    = 940;
    constexpr double kDWaveNm  = (kWaveMax - kWaveMin) / static_cast<double>(kSteps);
    constexpr double kDLambdaM = kDWaveNm * 1e-9;

    const double c1 = 2.0 * kPlanckH * kSpeedOfLight * kSpeedOfLight;
    const double c2 = (kPlanckH * kSpeedOfLight) / kBoltzmannK;

    double X = 0.0, Y = 0.0, Z = 0.0;
    for (int i = 0; i <= kSteps; ++i) {
        const double w   = kWaveMin + static_cast<double>(i) * kDWaveNm;
        const double lam = w * 1e-9;
        const double arg = c2 / (lam * temp_k);
        double B = 0.0;
        if (arg < 700.0) {
            const double lam5 = lam * lam * lam * lam * lam;
            B = c1 / (lam5 * std::expm1(arg));
        }
        const double weight = (i == 0 || i == kSteps) ? 0.5 : 1.0;
        X += weight * B * cieXFit1931(w) * kDLambdaM;
        Y += weight * B * cieYFit1931(w) * kDLambdaM;
        Z += weight * B * cieZFit1931(w) * kDLambdaM;
    }

    const double sum = X + Y + Z;
    BlackbodySample s{};
    if (sum > 0.0) {
        s.x_cie = X / sum;
        s.y_cie = Y / sum;
        s.z_cie = Z / sum;
    } else {
        s.x_cie = 0.7347;
        s.y_cie = 0.2653;
        s.z_cie = 0.0;
    }
    s.L_vis_cd_m2 = kKcd * Y;
    s.log2_L_vis  = (s.L_vis_cd_m2 > 0.0) ? std::log2(s.L_vis_cd_m2) : -120.0;
    return s;
}

[[nodiscard]] inline std::vector<float> generateBlackbodyLutRGBA32F() {
    std::vector<float> data(kBlackbodyLutSize * 4);
    for (uint32_t i = 0; i < kBlackbodyLutSize; ++i) {
        const double u     = static_cast<double>(i) / static_cast<double>(kBlackbodyLutSize - 1);
        const double logT  = kBlackbodyLog10Min + u * (kBlackbodyLog10Max - kBlackbodyLog10Min);
        const double tempK = std::pow(10.0, logT);
        const auto   s     = evaluateBlackbodyCIE(tempK);
        data[i * 4 + 0] = static_cast<float>(s.x_cie);
        data[i * 4 + 1] = static_cast<float>(s.y_cie);
        data[i * 4 + 2] = static_cast<float>(s.z_cie);
        data[i * 4 + 3] = static_cast<float>(s.log2_L_vis);
    }
    return data;
}

// Hyperbolic 1g rocket kinematics (light-year / year natural units & SI)
struct RindlerSample {
    double tau_yr;
    double t_earth_yr;
    double x_ship_ly;
    double eta;
    double doppler_rear;
    double flux_ratio_d4;
    double flux_ev;
    double t_ret_beacon_yr;
    double horizon_x_ly;
};

[[nodiscard]] inline RindlerSample evaluateRindlerRearBeacon(double tau_yr, double g_ms2 = kStandardG) noexcept {
    const double a_per_s  = g_ms2 / kSpeedOfLight;
    const double a_per_yr = a_per_s * kJulianYearS;
    const double x_h_ly   = 1.0 / a_per_yr; // 0.9687148... ly for g = 9.80665 m/s^2
    const double eta      = a_per_yr * tau_yr;

    RindlerSample s{};
    s.tau_yr          = tau_yr;
    s.eta             = eta;
    s.horizon_x_ly    = x_h_ly;
    s.t_earth_yr      = x_h_ly * std::sinh(eta);
    s.x_ship_ly       = x_h_ly * (std::cosh(eta) - 1.0);
    s.t_ret_beacon_yr = x_h_ly * (1.0 - std::exp(-eta));
    s.doppler_rear    = std::exp(-eta);
    s.flux_ratio_d4   = std::exp(-4.0 * eta);
    s.flux_ev         = std::log2(s.flux_ratio_d4);
    return s;
}

} // namespace relsim::physics
