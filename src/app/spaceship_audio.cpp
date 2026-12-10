#include "app/spaceship_audio.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

#if RELSIM_HAS_SDL3
#include <SDL3/SDL.h>
#endif

namespace relsim::app {

namespace {

constexpr double kSampleRate = 48000.0;
constexpr double kTwoPi      = 6.28318530717958647692;

inline float fastNoise(uint32_t& s) noexcept {
    s ^= s << 13u;
    s ^= s >> 17u;
    s ^= s << 5u;
    return static_cast<float>(static_cast<int32_t>(s)) * (1.0f / 2147483648.0f);
}

inline double wrapPhase(double p) noexcept {
    if (p >= kTwoPi) p -= kTwoPi;
    return p;
}

} // namespace

SpaceshipAudio::~SpaceshipAudio() {
    shutdown();
}

bool SpaceshipAudio::init() {
#if !RELSIM_HAS_SDL3
    return false;
#else
    if (!SDL_InitSubSystem(SDL_INIT_AUDIO)) {
        std::fprintf(stderr, "[audio] SDL_INIT_AUDIO failed (continuing muted): %s\n", SDL_GetError());
        return false;
    }

    SDL_AudioSpec spec{};
    spec.format   = SDL_AUDIO_F32;
    spec.channels = 2;
    spec.freq     = static_cast<int>(kSampleRate);

    stream_ = SDL_OpenAudioDeviceStream(SDL_AUDIO_DEVICE_DEFAULT_PLAYBACK, &spec,
                                        &SpaceshipAudio::audioCallback, this);
    if (!stream_) {
        std::fprintf(stderr, "[audio] SDL_OpenAudioDeviceStream failed (continuing muted): %s\n", SDL_GetError());
        return false;
    }

    if (!SDL_ResumeAudioStreamDevice(stream_)) {
        std::fprintf(stderr, "[audio] SDL_ResumeAudioStreamDevice failed: %s\n", SDL_GetError());
        SDL_DestroyAudioStream(stream_);
        stream_ = nullptr;
        return false;
    }

    active_ = true;
    std::fprintf(stdout, "[audio] Procedural Starship Soundscape active (48 kHz stereo F32)\n");
    return true;
#endif
}

void SpaceshipAudio::shutdown() {
#if RELSIM_HAS_SDL3
    if (stream_) {
        SDL_DestroyAudioStream(stream_);
        stream_ = nullptr;
    }
    if (active_) {
        SDL_QuitSubSystem(SDL_INIT_AUDIO);
        active_ = false;
    }
#endif
}

void SpaceshipAudio::update(const SpaceshipAudioParams& p) noexcept {
    tgt_rt_.store(std::clamp(p.throttle_rt, 0.0f, 1.0f), std::memory_order_relaxed);
    tgt_lt_.store(std::clamp(p.brake_lt, 0.0f, 1.0f), std::memory_order_relaxed);
    tgt_rcs_mag_.store(std::clamp(p.rcs_mag, 0.0f, 1.0f), std::memory_order_relaxed);
    tgt_rcs_pan_.store(std::clamp(p.rcs_pan, -1.0f, 1.0f), std::memory_order_relaxed);
    tgt_beta_.store(std::clamp(p.beta, 0.0f, 1.0f), std::memory_order_relaxed);
    tgt_log_gamma_.store(std::clamp(p.log_gamma, 0.0f, 15.0f), std::memory_order_relaxed);
    tgt_reentry_.store(std::clamp(p.reentry_heat, 0.0f, 1.0f), std::memory_order_relaxed);
    tgt_laser_.store(std::clamp(p.laser_fire, 0.0f, 1.0f), std::memory_order_relaxed);
    tgt_scoop_.store(std::clamp(p.fuel_scoop, 0.0f, 1.0f), std::memory_order_relaxed);
    tgt_vol_.store(std::clamp(p.master_vol, 0.0f, 1.5f), std::memory_order_relaxed);
    tgt_muted_.store(p.muted, std::memory_order_relaxed);
}

void SpaceshipAudio::triggerChime(float freq_hz, float gain) noexcept {
    chime_freq_req_.store(freq_hz, std::memory_order_relaxed);
    chime_gain_req_.store(gain, std::memory_order_relaxed);
    chime_seq_.fetch_add(1u, std::memory_order_release);
}

void SpaceshipAudio::audioCallback(void* userdata, SDL_AudioStream* stream,
                                   int additional_amount, int /*total_amount*/) {
#if !RELSIM_HAS_SDL3
    (void)userdata; (void)stream; (void)additional_amount;
#else
    if (!userdata || !stream || additional_amount <= 0) return;
    auto* self = static_cast<SpaceshipAudio*>(userdata);

    constexpr int kChunkFrames = 256;
    std::array<float, kChunkFrames * 2> buf{};

    int remaining_bytes = additional_amount;
    while (remaining_bytes > 0) {
        const int want_frames = std::min(kChunkFrames, (remaining_bytes + 7) / 8);
        self->synthesize(buf.data(), want_frames);
        const int put_bytes = want_frames * 2 * static_cast<int>(sizeof(float));
        SDL_PutAudioStreamData(stream, buf.data(), put_bytes);
        remaining_bytes -= put_bytes;
    }
#endif
}

void SpaceshipAudio::synthesize(float* out_stereo, int frames) {
    const float t_rt        = tgt_rt_.load(std::memory_order_relaxed);
    const float t_lt        = tgt_lt_.load(std::memory_order_relaxed);
    const float t_rcs_mag   = tgt_rcs_mag_.load(std::memory_order_relaxed);
    const float t_rcs_pan   = tgt_rcs_pan_.load(std::memory_order_relaxed);
    const float t_beta      = tgt_beta_.load(std::memory_order_relaxed);
    const float t_log_gamma = tgt_log_gamma_.load(std::memory_order_relaxed);
    const float t_reentry   = tgt_reentry_.load(std::memory_order_relaxed);
    const float t_laser     = tgt_laser_.load(std::memory_order_relaxed);
    const float t_scoop     = tgt_scoop_.load(std::memory_order_relaxed);
    const bool  muted       = tgt_muted_.load(std::memory_order_relaxed);
    const float t_vol       = muted ? 0.0f : tgt_vol_.load(std::memory_order_relaxed);

    const uint32_t cseq = chime_seq_.load(std::memory_order_acquire);
    if (cseq != last_chime_seq_) {
        last_chime_seq_ = cseq;
        chime_freq_     = chime_freq_req_.load(std::memory_order_relaxed);
        chime_env_      = chime_gain_req_.load(std::memory_order_relaxed);
        chime_ph_       = 0.0;
    }

    constexpr float kSmoothFast = 0.0018f; // ~11 ms at 48 kHz
    constexpr float kSmoothSlow = 0.0005f; // ~40 ms at 48 kHz

    for (int i = 0; i < frames; ++i) {
        sm_rt_        += (t_rt        - sm_rt_)        * kSmoothFast;
        sm_lt_        += (t_lt        - sm_lt_)        * kSmoothFast;
        sm_rcs_mag_   += (t_rcs_mag   - sm_rcs_mag_)   * kSmoothFast;
        sm_rcs_pan_   += (t_rcs_pan   - sm_rcs_pan_)   * kSmoothFast;
        sm_beta_      += (t_beta      - sm_beta_)      * kSmoothSlow;
        sm_log_gamma_ += (t_log_gamma - sm_log_gamma_) * kSmoothSlow;
        sm_reentry_   += (t_reentry   - sm_reentry_)   * kSmoothFast;
        sm_laser_     += (t_laser     - sm_laser_)     * (kSmoothFast * 2.5f);
        sm_scoop_     += (t_scoop     - sm_scoop_)     * kSmoothSlow;
        sm_vol_       += (t_vol       - sm_vol_)       * kSmoothFast;

        // 1. Warm pressurized spaceship bridge reactor hum + subtle air circulation
        ph_lfo_  = wrapPhase(ph_lfo_  + kTwoPi * 0.16 / kSampleRate);
        const float lfo = 0.85f + 0.15f * static_cast<float>(std::sin(ph_lfo_));

        const double hum_base_hz = 46.0 + 10.0 * static_cast<double>(sm_beta_);
        ph_hum1_ = wrapPhase(ph_hum1_ + kTwoPi * hum_base_hz / kSampleRate);
        ph_hum2_ = wrapPhase(ph_hum2_ + kTwoPi * (hum_base_hz * 1.503) / kSampleRate);
        const float cabin_hum = (0.045f * static_cast<float>(std::sin(ph_hum1_))
                               + 0.022f * static_cast<float>(std::sin(ph_hum2_))) * lfo;

        const float n_l = fastNoise(rng_state_);
        const float n_r = fastNoise(rng_state_);
        lp_air_l_ += (n_l - lp_air_l_) * 0.032f;
        lp_air_r_ += (n_r - lp_air_r_) * 0.032f;
        const float air_l = lp_air_l_ * 0.055f;
        const float air_r = lp_air_r_ * 0.055f;

        // 2. Main Fusion / Antimatter Drive Roar (RT)
        const float n_eng = fastNoise(rng_state_);
        const float eng_cut = 0.015f + 0.055f * sm_rt_;
        lp_eng1_ += (n_eng - lp_eng1_) * eng_cut;
        lp_eng2_ += (lp_eng1_ - lp_eng2_) * (eng_cut * 0.75f);

        const double eng_hz = 54.0 + 68.0 * static_cast<double>(sm_rt_) + 18.0 * static_cast<double>(sm_beta_);
        ph_eng_ = wrapPhase(ph_eng_ + kTwoPi * eng_hz / kSampleRate);
        const float eng_tone = static_cast<float>(std::sin(ph_eng_) + 0.35 * std::sin(2.0 * ph_eng_));
        const float eng_sig  = sm_rt_ * (lp_eng2_ * 1.15f + eng_tone * 0.14f);

        // 3. Relativistic Lorentz Warp Resonance (swells smoothly with beta & ln(gamma))
        const float warp_lvl = std::clamp(sm_beta_ * sm_beta_ * 0.24f + std::min(sm_log_gamma_, 8.0f) * 0.022f,
                                          0.0f, 0.36f);
        const double warp_root = 82.41 * (1.0 + 0.65 * static_cast<double>(sm_beta_)
                                              + 0.14 * static_cast<double>(std::min(sm_log_gamma_, 10.0f)));
        ph_warp1_ = wrapPhase(ph_warp1_ + kTwoPi * warp_root / kSampleRate);
        ph_warp2_ = wrapPhase(ph_warp2_ + kTwoPi * (warp_root * 1.498) / kSampleRate);
        ph_warp3_ = wrapPhase(ph_warp3_ + kTwoPi * (warp_root * 2.004) / kSampleRate);
        const float warp_l = warp_lvl * (0.45f * static_cast<float>(std::sin(ph_warp1_))
                                       + 0.32f * static_cast<float>(std::sin(ph_warp2_))
                                       + 0.23f * static_cast<float>(std::sin(ph_warp3_)));
        const float warp_r = warp_lvl * (0.45f * static_cast<float>(std::sin(ph_warp1_ + 0.25))
                                       + 0.32f * static_cast<float>(std::sin(ph_warp2_ - 0.18))
                                       + 0.23f * static_cast<float>(std::sin(ph_warp3_ + 0.42)));

        // 4. Retro-Thruster Braking Hiss (LT) - band-passed plasma/cold-gas whoosh
        const float n_lt = fastNoise(rng_state_);
        hp_lt_ += (n_lt - hp_lt_) * 0.045f;
        const float lt_high = n_lt - hp_lt_;
        lp_lt_ += (lt_high - lp_lt_) * 0.22f;
        const float lt_sig = sm_lt_ * lp_lt_ * 0.42f;

        // 5. Directional Stereo RCS Attitude Thruster Puffs (Left Stick / LB / RB)
        const float n_rcs = fastNoise(rng_state_);
        hp_rcs_ += (n_rcs - hp_rcs_) * 0.09f;
        const float rcs_high = n_rcs - hp_rcs_;
        lp_rcs_ += (rcs_high - lp_rcs_) * 0.30f;
        const float rcs_base = sm_rcs_mag_ * lp_rcs_ * 0.32f;
        const float rcs_l    = rcs_base * std::clamp(1.0f - 0.55f * sm_rcs_pan_, 0.25f, 1.35f);
        const float rcs_r    = rcs_base * std::clamp(1.0f + 0.55f * sm_rcs_pan_, 0.25f, 1.35f);

        // 6. Soft Cockpit UI Chime
        float chime_sig = 0.0f;
        if (chime_env_ > 1e-5f) {
            ph_lfo_ += 0.0; // no-op
            chime_ph_ = wrapPhase(chime_ph_ + kTwoPi * static_cast<double>(chime_freq_) / kSampleRate);
            chime_sig = chime_env_ * static_cast<float>(std::sin(chime_ph_) + 0.25 * std::sin(2.0 * chime_ph_));
            chime_env_ *= 0.99965f; // ~120 ms smooth decay
        }

        // 7. Atmospheric Re-Entry Roar, Twin Pulse Lasers & Solar Fuel Scoop Shimmer
        float fx_sig = 0.0f;
        if (sm_reentry_ > 0.005f) {
            const float n_atmo = fastNoise(rng_state_);
            lp_atmo_ += (n_atmo - lp_atmo_) * (0.045f + 0.09f * sm_reentry_);
            fx_sig += sm_reentry_ * lp_atmo_ * 0.72f;
        }
        if (sm_laser_ > 0.01f) {
            // Rhythmic 8 Hz twin sci-fi pulse-laser frequency sweep
            const float pulse_t = static_cast<float>(std::fmod(ph_lfo_ * 8.0, 1.0));
            const double l_hz   = 920.0 * std::exp(-3.4 * static_cast<double>(pulse_t)) + 135.0;
            ph_laser_ = wrapPhase(ph_laser_ + kTwoPi * l_hz / kSampleRate);
            const float env = std::exp(-4.5f * pulse_t);
            fx_sig += sm_laser_ * env * 0.24f * static_cast<float>(std::sin(ph_laser_) + 0.35 * std::sin(2.0 * ph_laser_));
        }
        if (sm_scoop_ > 0.005f) {
            ph_scoop_ = wrapPhase(ph_scoop_ + kTwoPi * (196.0 + 95.0 * static_cast<double>(sm_scoop_)) / kSampleRate);
            fx_sig += sm_scoop_ * 0.14f * static_cast<float>(std::sin(ph_scoop_) + 0.5 * std::sin(1.5 * ph_scoop_));
        }

        // Stereo sum + gentle soft-clipping tanh limiter
        const float mix_l = (cabin_hum + air_l + eng_sig + warp_l + lt_sig + rcs_l + chime_sig + fx_sig) * sm_vol_;
        const float mix_r = (cabin_hum + air_r + eng_sig + warp_r + lt_sig + rcs_r + chime_sig + fx_sig) * sm_vol_;
        out_stereo[i * 2 + 0] = std::tanh(mix_l);
        out_stereo[i * 2 + 1] = std::tanh(mix_r);
    }
}

} // namespace relsim::app
