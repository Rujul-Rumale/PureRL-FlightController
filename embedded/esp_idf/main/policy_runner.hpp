#pragma once
#include <cmath>
#include "../../../study/bench/infer.h"
#include <cstdint>
#include "sensor_hal.hpp"
#include "actuator_hal.hpp"



namespace nfwa {

// Base schema plus REV8 navigation and energy features.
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
#if NFWA_OBS_DIM >= 39
    out_obs[20] = clamp_obs(std::log1p(std::fmax(0.0f, ref.wp_dist_m) / 100.0f));
    for (int i = 0; i < 9; ++i) out_obs[30+i] = clamp_obs(ref.mission_preview[i]);
#endif

#if NFWA_OBS_DIM == 44
    out_obs[8]=clamp_obs(s.ias_mps-ref.ias_ref_mps);
    out_obs[9]=clamp_obs((s.ias_mps-11)/2);
    out_obs[10]=clamp_obs(alt_err/5);
    out_obs[11]=clamp_obs(s.climb_rate_mps);
    out_obs[18]=clamp_obs(ct_err/10);
    out_obs[19]=clamp_obs(ref.curvature_ref_inv_m*45);
    out_obs[39]=prev.differential;
    out_obs[40]=ref.alt_active?clamp_obs(ref.climb_ref_mps):0;
    out_obs[41]=ref.alt_active?clamp_obs(ref.climb_ref_mps-s.climb_rate_mps):0;
    out_obs[42]=ref.alt_active?clamp_obs(ref.gradient_8s*11):0;
    out_obs[43]=ref.alt_active?clamp_obs((alt_err+(ref.ias_ref_mps*ref.ias_ref_mps-s.ias_mps*s.ias_mps)/19.6133f)/5):0;
#endif
}

class PolicyRunner {
    float ct=0,alt=0,vel=0;
    ActuatorOutputs prev{};
public:
    void reset(){ct=alt=vel=0;prev={};}
    bool step(const float *obs,const RawSensorFrame& s,ActuatorOutputs& out){
        static_assert(NFWA_OBS_DIM==44 && (D==44||D==49),"REV8 model required");
        float x[D],u[5];
        for(int i=0;i<44;i++){
            if(!std::isfinite(obs[i])) return false;
            x[i]=obs[i];
        }
        if constexpr(D==49){
            float decay=expf(-.02f/12);
            bool lat=fabsf(prev.aileron)>.90f||fabsf(prev.rudder)>.90f||fabsf(prev.differential)>.90f;
            bool lon=fabsf(prev.elevator)>.90f||fabsf(prev.throttle)>.95f;
            ct=lat?rev8::limit(ct*decay,-1.5f,1.5f):rev8::limit(ct*decay+.004f*x[18],-3,3);
            alt=rev8::limit(alt*decay+(lon?0:.005f*x[10]),-3,3);
            vel=rev8::limit(vel*decay-(lon?0:.002f*x[8]),-3,3);
            x[44]=ct;x[45]=alt;x[46]=vel;
            float delta=s.ground_track_rad-s.yaw_rad;
            x[47]=clamp_obs((s.ground_speed_mps*cosf(delta)-s.ias_mps)/6);
            x[48]=clamp_obs(s.ground_speed_mps*sinf(delta)/6);
        }
        if(!rev8::infer(x,u)) return false;
        prev=out={u[0],u[1],u[2],u[3],u[4]};
        return true;
    }
};
} // namespace nfwa
