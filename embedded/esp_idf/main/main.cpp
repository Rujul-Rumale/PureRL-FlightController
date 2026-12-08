#include <cstdint>
#include "policy_runner.hpp"
#include "protocol.h"

// Placeholder FreeRTOS 50 Hz autopilot loop entrypoint for ESP-IDF ESP32-S3 target.
// Build requires Espressif ESP-IDF v5.3+ (`idf.py set-target esp32s3 && idf.py build`).

extern "C" void app_main(void) {
    nfwa::PolicyRunner runner;
    runner.init(nullptr, 0);

    nfwa::RawSensorFrame sensor{};
    nfwa::GuidanceRef ref{};
    nfwa::ActuatorOutputs prev_cmd{0.042f, 0.093f, -0.008f, 0.266f};
    nfwa::ActuatorOutputs next_cmd = prev_cmd;

    float obs[NFWA_OBS_DIM]{};
    nfwa::build_observation_vec(sensor, ref, prev_cmd, obs);
    runner.step(obs, next_cmd);
}
