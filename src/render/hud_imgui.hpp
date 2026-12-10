#pragma once

#include <cstdint>
#include <string>
#include <vector>

#include <volk.h>

#include "core/swapchain_hdr.hpp"
#include "core/timestamp_profiler.hpp"
#include "physics/relativity_fp64.hpp"
#include "render/post_hdr_pass.hpp"
#include "render/star_pipeline.hpp"

struct SDL_Window;
union SDL_Event;

namespace relsim::core {
class VulkanContext;
}

namespace relsim::render {

enum class KinematicsMode : int {
    Inertial         = 0,
    HyperbolicRocket = 1,
};

enum class InteractiveScenePreset : int {
    MixedSpace     = 0,
    TerrellPenrose = 1,
    CmbExtreme     = 2,
    RindlerBeacon  = 3,
};

// Physically-grounded observer vision / sensor adaptation presets
enum class VisionAdaptationMode : int {
    HumanEyeDarkAdapted = 0, // Dark-adapted bridge eye: m_V <= 6.7, realistic star radiance, smooth pupil
    HumanEyeCockpitDay  = 1, // Bright-adapted eye (ISS cupola / sunlit planet): m_V <= 3.5, dim background stars
    Astrophotography    = 2, // Deep-sky long exposure: reveals faint catalog stars & diffraction spikes
    ScientificRaw       = 3, // Unboosted 1:1 physical radiometric calibration
};

struct VisionProfile {
    float ev_cull_floor;      // Minimum star illuminance (lux) in star_cull
    float star_gain_scale;    // Base star splat multiplier
    float default_bloom;      // Recommended optical bloom strength
    float adapt_rate_hz;      // Exposure adaptation rate
    float nebula_gain_mult;   // Relative nebula perception multiplier
    float max_exposure_scale; // Human-eye pupil dilation ceiling (0 = unlimited camera)
    const char* label;
};

[[nodiscard]] inline VisionProfile getVisionProfile(VisionAdaptationMode mode) noexcept {
    switch (mode) {
        case VisionAdaptationMode::HumanEyeDarkAdapted:
            return {6.5e-9f, 9.5f, 0.035f, 1.2f, 0.85f, 1.80f, "Human Eye (Dark-Adapted, m_V<=6.5)"};
        case VisionAdaptationMode::HumanEyeCockpitDay:
            return {1.2e-7f, 2.5f, 0.020f, 3.0f, 0.30f, 0.85f, "Human Eye (Cockpit Daylight, m_V<=3.5)"};
        case VisionAdaptationMode::Astrophotography:
            return {1.0e-22f, 320.0f, 0.075f, 3.0f, 1.50f, 0.0f, "Astrophotography (Long Exposure)"};
        case VisionAdaptationMode::ScientificRaw:
        default:
            return {1.0e-22f, 1.0f, 0.040f, 3.0f, 1.00f, 0.0f, "Scientific Radiometric (1:1)"};
    }
}

struct HudControlState {
    // Kraus-Zahn independent relativistic toggles
    bool opt_aberration      = true;
    bool opt_doppler_shift   = true;
    bool opt_beaming_d4      = true;
    bool opt_finite_light    = true;
    bool opt_surface_grid    = true;

    // Kinematics & Spaceship Flight
    KinematicsMode         kinematics_mode       = KinematicsMode::Inertial;
    InteractiveScenePreset scene_preset          = InteractiveScenePreset::MixedSpace;
    double                 rapidity_eta          = 0.0; // Start at rest so pressing RT launches smoothly!
    double                 accel_g_ms2           = physics::kStandardG;
    double                 ship_tau_yr           = 0.0;
    double                 earth_t_yr            = 0.0;
    bool                   rocket_running        = false;
    bool                   reset_requested       = false;
    bool                   recenter_head_req     = false;
    bool                   reset_position_req    = false;

    // Spaceship Cabin, Flight & Audio Controls
    bool                   enable_cockpit_hud    = true;
    bool                   show_scientific_hud   = false; // Clean full-screen spaceship bridge by default! (Tab/Start opens menu)
    bool                   enable_spatial_flight = true;
    bool                   uncoupled_drift       = false; // True = Pure Einstein Inertial Drift (Expanse flip-and-burn)
    float                  flight_speed_scale    = 22.0f; // Local scene units/s at cruising speed
    float                  interstellar_pc_rate  = 2.6f;  // Parsecs/s per (gamma*beta) in 3D star catalog
    float                  thrust_sensitivity    = 1.25f; // Proper thrust acceleration responsiveness for RT/LT
    float                  stick_sensitivity     = 1.65f; // rad/s ship steer & head look rate
    bool                   invert_pitch          = false;
    bool                   swap_sticks           = false; // Swap Left/Right sticks if preferred
    float                  audio_volume          = 0.70f;
    bool                   audio_muted           = false;

    // Optics, Vision Adaptation & Color Management
    VisionAdaptationMode   vision_mode           = VisionAdaptationMode::HumanEyeDarkAdapted;
    float                  star_brightness_mult  = 1.0f;  // User fine-tune multiplier (0.05x .. 10x)
    double                 vfov_deg              = 60.0;  // Logarithmic 90 deg .. 0.001 deg
    bool                   manual_ev_lock        = false;
    float                  manual_ev             = 0.0f;  // EV -24 .. +40
    float                  bloom_strength        = 0.030f;
    bool                   enable_bloom          = true;
    bool                   enable_ssaa           = true;
    bool                   enable_nebula         = true;
    bool                   enable_stars          = true;
    ColorPipelineMode      color_mode            = ColorPipelineMode::AcesRgcExpandedCyan_AgX;
    bool                   capture_request       = false;
    std::string            last_capture_msg;
};

struct NavMarker3D {
    std::string name;
    float       sx        = 0.0f;
    float       sy        = 0.0f;
    double      dist_km   = 0.0; // Exact real distance in kilometers!
    float       doppler   = 1.0f;
    bool        in_front  = false;
    bool        on_screen = false;
    bool        is_locked = false;
    uint8_t     kind      = 0; // 0 = Station/Star, 1 = Planet, 2 = Black Hole / Nebula
};

struct CockpitTelemetry {
    bool        gamepad_connected  = false;
    std::string gamepad_name;
    float       throttle_rt        = 0.0f; // 0..1 forward thrust (RT / W)
    float       brake_lt           = 0.0f; // 0..1 retro thrust (LT / S)
    float       net_thrust         = 0.0f; // -1..+1 smoothed thrust impulse
    float       steer_x            = 0.0f; // -1..+1 active steering X
    float       steer_y            = 0.0f; // -1..+1 active steering Y
    float       ship_roll_rad      = 0.0f; // Current spaceship bank/roll angle
    float       ship_pitch_rad     = 0.0f; // Current spaceship nose pitch (-pi/2..+pi/2)
    float       ship_heading_deg   = 0.0f; // Galactic azimuth 0..360 deg
    float       head_yaw_rad       = 0.0f; // Pilot head yaw inside cockpit
    float       head_pitch_rad     = 0.0f; // Pilot head pitch inside cockpit
    float       cabin_sway_x       = 0.0f; // Normalized cockpit inertia parallax X (-1..1)
    float       cabin_sway_y       = 0.0f; // Normalized cockpit inertia parallax Y (-1..1)
    float       cabin_g_kick       = 0.0f; // Engine thrust G-force pushback (0..1)
    float       prograde_sx        = 0.0f; // Screen-space X of velocity vector +v_hat
    float       prograde_sy        = 0.0f; // Screen-space Y of velocity vector +v_hat
    bool        prograde_visible   = false;
    float       retrograde_sx      = 0.0f; // Screen-space X of retrograde vector -v_hat
    float       retrograde_sy      = 0.0f; // Screen-space Y of retrograde vector -v_hat
    bool        retrograde_visible = false;
    bool        reverse_flight     = false;
    bool        audio_active       = false;
    double      distance_travelled = 0.0; // Scene units flown
    double      parsecs_travelled  = 0.0; // Parsecs flown through 3D star catalog
    glm::vec3   ship_pos{0.0f};
    glm::vec3   star_pos_pc{0.0f};
    std::vector<NavMarker3D> nav_markers;

    // Elite: Dangerous gameplay & planetary entry telemetry
    uint64_t    credits          = 1000;
    std::string pilot_rank       = "AIMLESS";
    std::string active_contract;
    float       hull_pct         = 100.0f;
    float       shield_pct       = 100.0f;
    float       fuel_pct         = 100.0f;
    float       heat_pct         = 24.0f;
    bool        in_orbital_mode  = false;
    bool        in_atmosphere    = false;
    std::string nearest_body;
    double      altitude_km      = 0.0;
    double      vert_speed_kms   = 0.0;
    float       local_gravity_g  = 0.0f;
    float       reentry_heat     = 0.0f;
    float       fuel_scoop       = 0.0f;
    bool        scanning_active  = false;
    float       scan_progress    = 0.0f;
    std::string scan_target_name;
    std::string banner_title;
    std::string banner_sub;
    float       banner_timer_s   = 0.0f;
};

struct HudTelemetry {
    physics::GpuProbeResult       probe{};
    ExposureStateGPU              exposure{};
    std::vector<uint32_t>         hist_256;
    std::vector<core::PassTiming> timings;
    StarPipelineStats             star_stats{};
    uint32_t                      active_ssaa_tiles = 0;
    double                        vram_mb           = 0.0;
    double                        frame_ms          = 0.0;
    core::SwapchainHdrInfo        hdr_info{};
    CockpitTelemetry              cockpit{};
};

class HudImGui {
public:
    HudImGui() = default;
    ~HudImGui();

    bool init(const core::VulkanContext& ctx,
              SDL_Window* window,
              VkFormat swapchain_format,
              uint32_t min_image_count,
              uint32_t image_count,
              OutputEncoding encoding);
    void shutdown();

    void processEvent(const SDL_Event& ev);
    void beginFrame();
    void buildScientificHud(HudControlState& ctrl, const HudTelemetry& tel);
    void renderDynamic(VkCommandBuffer cmd,
                       VkImageView swapchain_view,
                       VkExtent2D extent);

    [[nodiscard]] bool wantCaptureMouse() const;
    [[nodiscard]] bool wantCaptureKeyboard() const;

private:
    const core::VulkanContext* ctx_              = nullptr;
    VkDescriptorPool           desc_pool_        = VK_NULL_HANDLE;
    VkFormat                   swapchain_format_ = VK_FORMAT_UNDEFINED;
    bool                       initialized_      = false;
};

} // namespace relsim::render
