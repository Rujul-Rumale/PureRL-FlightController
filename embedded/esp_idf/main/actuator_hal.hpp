#pragma once
#include "protocol.h"

namespace nfwa {

struct ActuatorOutputs {
    float aileron;   // [-1, 1]
    float elevator;  // [-1, 1]
    float rudder;    // [-1, 1]
    float throttle;  // [-1, 1] -> mapped to [0, 1] / PWM [1000us, 2000us]
    float differential{};
};

class ActuatorHAL {
public:
    virtual ~ActuatorHAL() = default;
    virtual bool init() = 0;
    virtual void write(const ActuatorOutputs& cmd) = 0;
    virtual void failsafe_neutral() = 0;
};

}  // namespace nfwa
