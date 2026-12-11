#pragma once

#include <atomic>
#include <cstdint>

struct SDL_AudioStream;

namespace relsim::app {

struct SpaceshipAudioParams {
    float throttle_rt  = 0.0f; // 0..1 forward main drive thrust
    float brake_lt     = 0.0f; // 0..1 retro-thruster brake
    float rcs_mag      = 0.0f; // 0..1 attitude maneuvering intensity
    float rcs_pan      = 0.0f; // -1 (left) .. +1 (right) stereo RCS pan
    float beta         = 0.0f; // 0..1 fraction of c
    float log_gamma    = 0.0f; // ln(gamma), 0..14.5
    float reentry_heat = 0.0f; // 0..1 atmospheric re-entry wind/plasma roar
    float laser_fire   = 0.0f; // 0..1 twin pulse laser discharge
    float fuel_scoop   = 0.0f; // 0..1 solar plasma fuel scoop hum
    float master_vol   = 0.70f;
    bool  muted        = false;
};

// Procedural 48 kHz stereo SDL3 spaceship bridge soundscape (zero external audio files).
// Strictly used in interactive mode only; never initialized in --headless verification.
class SpaceshipAudio {
public:
    SpaceshipAudio() = default;
    ~SpaceshipAudio();

    SpaceshipAudio(const SpaceshipAudio&) = delete;
    SpaceshipAudio& operator=(const SpaceshipAudio&) = delete;

    bool init();
    void shutdown();

    void update(const SpaceshipAudioParams& params) noexcept;
    void triggerChime(float freq_hz = 660.0f, float gain = 0.16f) noexcept;

    [[nodiscard]] bool isActive() const noexcept { return active_; }

private:
    static void audioCallback(void* userdata, SDL_AudioStream* stream, int additional_amount, int total_amount);
    void synthesize(float* out_stereo, int frames);

    SDL_AudioStream* stream_ = nullptr;
    bool             active_ = false;

    // Lock-free atomic state written on main thread, read on audio callback thread
    std::atomic<float> tgt_rt_{0.0f};
    std::atomic<float> tgt_lt_{0.0f};
    std::atomic<float> tgt_rcs_mag_{0.0f};
    std::atomic<float> tgt_rcs_pan_{0.0f};
    std::atomic<float> tgt_beta_{0.0f};
    std::atomic<float> tgt_log_gamma_{0.0f};
    std::atomic<float> tgt_reentry_{0.0f};
    std::atomic<float> tgt_laser_{0.0f};
    std::atomic<float> tgt_scoop_{0.0f};
    std::atomic<float> tgt_vol_{0.70f};
    std::atomic<bool>  tgt_muted_{false};

    std::atomic<uint32_t> chime_seq_{0};
    std::atomic<float>    chime_freq_req_{660.0f};
    std::atomic<float>    chime_gain_req_{0.16f};

    // Audio-thread-only DSP state
    float sm_rt_        = 0.0f;
    float sm_lt_        = 0.0f;
    float sm_rcs_mag_   = 0.0f;
    float sm_rcs_pan_   = 0.0f;
    float sm_beta_      = 0.0f;
    float sm_log_gamma_ = 0.0f;
    float sm_reentry_   = 0.0f;
    float sm_laser_     = 0.0f;
    float sm_scoop_     = 0.0f;
    float sm_vol_       = 0.0f;

    double ph_hum1_  = 0.0;
    double ph_hum2_  = 0.0;
    double ph_lfo_   = 0.0;
    double ph_eng_   = 0.0;
    double ph_warp1_ = 0.0;
    double ph_warp2_ = 0.0;
    double ph_warp3_ = 0.0;
    double ph_laser_ = 0.0;
    double ph_scoop_ = 0.0;
    float  lp_atmo_  = 0.0f;

    // One-pole filter states & xorshift32 noise PRNG
    uint32_t rng_state_ = 0x5EED1234u;
    float    lp_air_l_  = 0.0f;
    float    lp_air_r_  = 0.0f;
    float    lp_eng1_   = 0.0f;
    float    lp_eng2_   = 0.0f;
    float    hp_rcs_    = 0.0f;
    float    lp_rcs_    = 0.0f;
    float    hp_lt_     = 0.0f;
    float    lp_lt_     = 0.0f;

    uint32_t last_chime_seq_ = 0;
    double   chime_ph_       = 0.0;
    float    chime_env_      = 0.0f;
    float    chime_freq_     = 660.0f;
};

} // namespace relsim::app
