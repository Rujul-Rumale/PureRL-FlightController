#pragma once
#include <stdint.h>
#include "protocol.h"

namespace nfwa {

struct RawSensorFrame {
    uint64_t timestamp_us;
    float roll_rad;
    float pitch_rad;
    float yaw_rad;
    float p_rad_s;
    float q_rad_s;
    float r_rad_s;
    float ay_mps2;
    float ias_mps;
    float alt_sl_m;
    float climb_rate_mps;
    float ground_track_rad;
    float ground_speed_mps{};
    bool imu_ok;
    bool baro_ok;
    bool airspeed_ok;
    bool gnss_ok;
};

struct GuidanceRef {
    float roll_ref_rad;
    float pitch_ref_rad;
    float heading_ref_rad;
    float track_ref_rad;
    float alt_sl_ref_m;
    float ias_ref_mps;
    float cross_track_err_m;
    float curvature_ref_inv_m;
    float wp_dist_m;
    bool att_active;
    bool track_active;
    bool alt_active;
    bool turn_active;
    bool wp_active;
    // Normalized angle/pi, curvature*45 (REV8) or *250 (legacy), altitude difference/50,
    // sampled at 1, 2 and 4 seconds using measured navigation state.
    float mission_preview[9]{};
    float climb_ref_mps{}, gradient_8s{};
};

class SensorHAL {
public:
    virtual ~SensorHAL() = default;
    virtual bool init() = 0;
    virtual bool read_frame(RawSensorFrame& out) = 0;
};

}  // namespace nfwa
