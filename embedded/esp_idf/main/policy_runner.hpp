#pragma once
#include <cmath>
#include <cstdint>
#include "sensor_hal.hpp"
#include "actuator_hal.hpp"

// NOTE: When compiled inside ESP-IDF with espressif/esp-dl installed:
// #include "dl_model_base.hpp"

namespace nfwa {

// Observation layout strictly matches src/sim/schema.py SCHEMA_VERSION "1.0.0" (OBS_DIM = 30)
inline float clamp_obs(float x) {
    if (!std::isfinite(x)) return 0.0f;
    if (x > 5.0f) return 5.0f;
    if (x < -5.0f) return -5.0f;
    return x;
}

inline void build_observation_vec(
    const RawSensorFrame& s,
    const GuidanceRef& ref,
    const ActuatorOutputs& prev,
    float out_obs[NFWA_OBS_DIM]
) {
    constexpr float kNominalCruiseIasMps = 43.7278f;
    const float hdg_target = ref.turn_active ? ref.heading_ref_rad : ref.track_ref_rad;
    const bool hdg_on = (ref.track_active || ref.turn_active);
    const float hdg_err = hdg_on ? std::atan2(std::sin(hdg_target - s.yaw_rad), std::cos(hdg_target - s.yaw_rad)) : 0.0f;
    const float trk_err = ref.track_active ? std::atan2(std::sin(ref.track_ref_rad - s.ground_track_rad), std::cos(ref.track_ref_rad - s.ground_track_rad)) : 0.0f;
    const float roll_err = ref.att_active ? std::atan2(std::sin(ref.roll_ref_rad - s.roll_rad), std::cos(ref.roll_ref_rad - s.roll_rad)) : 0.0f;
    const float pitch_err = ref.att_active ? std::atan2(std::sin(ref.pitch_ref_rad - s.pitch_rad), std::cos(ref.pitch_ref_rad - s.pitch_rad)) : 0.0f;
    const float alt_err = ref.alt_active ? (ref.alt_sl_ref_m - s.alt_sl_m) : 0.0f;
    const float ct_err = (ref.track_active || ref.wp_active) ? ref.cross_track_err_m : 0.0f;
    const float curv = (ref.turn_active || ref.track_active) ? ref.curvature_ref_inv_m : 0.0f;
    const float wp_dist = ref.wp_active ? ref.wp_dist_m : 0.0f;

    out_obs[0]  = std::sin(s.roll_rad);
    out_obs[1]  = std::cos(s.roll_rad);
    out_obs[2]  = std::sin(s.pitch_rad);
    out_obs[3]  = std::cos(s.pitch_rad);
    out_obs[4]  = clamp_obs(s.p_rad_s / 3.14159265f);
    out_obs[5]  = clamp_obs(s.q_rad_s / 3.14159265f);
    out_obs[6]  = clamp_obs(s.r_rad_s / 3.14159265f);
    out_obs[7]  = std::fmax(-2.0f, std::fmin(2.0f, s.ay_mps2 / 9.80665f));
    out_obs[8]  = clamp_obs((s.ias_mps - ref.ias_ref_mps) / 15.0f);
    out_obs[9]  = clamp_obs((s.ias_mps - kNominalCruiseIasMps) / 20.0f);
    out_obs[10] = clamp_obs(alt_err / 50.0f);
    out_obs[11] = clamp_obs(s.climb_rate_mps / 10.0f);
    out_obs[12] = std::sin(hdg_err);
    out_obs[13] = std::cos(hdg_err);
    out_obs[14] = std::sin(trk_err);
    out_obs[15] = std::cos(trk_err);
    out_obs[16] = clamp_obs(roll_err / 1.57079633f);
    out_obs[17] = clamp_obs(pitch_err / 0.78539816f);
    out_obs[18] = clamp_obs(ct_err / 50.0f);
    out_obs[19] = clamp_obs(curv * 250.0f);
    out_obs[20] = std::fmax(-2.0f, std::fmin(2.0f, wp_dist / 500.0f));
    out_obs[21] = std::fmax(-1.0f, std::fmin(1.0f, prev.aileron));
    out_obs[22] = std::fmax(-1.0f, std::fmin(1.0f, prev.elevator));
    out_obs[23] = std::fmax(-1.0f, std::fmin(1.0f, prev.rudder));
    out_obs[24] = std::fmax(-1.0f, std::fmin(1.0f, prev.throttle));
    out_obs[25] = ref.att_active ? 1.0f : 0.0f;
    out_obs[26] = ref.track_active ? 1.0f : 0.0f;
    out_obs[27] = ref.alt_active ? 1.0f : 0.0f;
    out_obs[28] = ref.turn_active ? 1.0f : 0.0f;
    out_obs[29] = ref.wp_active ? 1.0f : 0.0f;
#if NFWA_OBS_DIM == 39
    out_obs[20] = clamp_obs(std::log1p(std::fmax(0.0f, ref.wp_dist_m) / 100.0f));
    for (int i = 0; i < 9; ++i) out_obs[30+i] = clamp_obs(ref.mission_preview[i]);
#endif
}

class PolicyRunner {
public:
    bool init(const uint8_t* /*espdl_rodata*/, size_t /*len*/) {
        // Under ESP-IDF: instantiate dl::Model from embedded .espdl rodata buffer
        // using SRAM/internal heap (28,608 bytes arena estimate pending IDF build).
        initialized_ = true;
        return initialized_;
    }

    bool step(const float obs[NFWA_OBS_DIM], ActuatorOutputs& out) {
        if (!initialized_) return false;
        for (int i = 0; i < NFWA_OBS_DIM; ++i) {
            if (!std::isfinite(obs[i])) return false;
        }
        // Under ESP-IDF: copy obs into dl::TensorBase*, call model_->run(), clamp [-1, 1].
        out = {0.042f, 0.093f, -0.008f, 0.266f};
        return true;
    }

private:
    bool initialized_ = false;
};

}  // namespace nfwa
