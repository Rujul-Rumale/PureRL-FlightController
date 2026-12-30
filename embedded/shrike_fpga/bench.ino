#include <Arduino.h>
#include <SPI.h>
#include "model.h"

constexpr int kClock = 12;
constexpr int kSelect = 10;
constexpr int kMosi = 11;
constexpr int kMiso = 13;
constexpr uint32_t kBusHz = 2000000;
constexpr size_t kInferenceBytes = 45 + wait_bytes;
constexpr size_t kConfigBytes = 2 + sizeof(coefficients);
constexpr size_t kFrameBytes = kInferenceBytes > kConfigBytes ? kInferenceBytes : kConfigBytes;
uint8_t tx[kFrameBytes];
uint8_t rx[kFrameBytes];

void exchange(size_t count) {
    SPI.beginTransaction(SPISettings(kBusHz, MSBFIRST, SPI_MODE0));
    digitalWrite(kSelect, LOW);
    SPI.transferBytes(tx, rx, count);
    digitalWrite(kSelect, HIGH);
    SPI.endTransaction();
}

void setup() {
    Serial.begin(115200);
    pinMode(kSelect, OUTPUT);
    digitalWrite(kSelect, HIGH);
    SPI.begin(kClock, kMiso, kMosi, kSelect);
    tx[0] = 0x50;
    memcpy(tx + 1, coefficients, sizeof(coefficients));
    exchange(kConfigBytes);
    if (rx[kConfigBytes - 1] != 0xA5) {
        Serial.println("FAIL FPGA coefficient upload");
        return;
    }

    memset(tx, 0, sizeof(tx));
    tx[0] = 0x49;
    memcpy(tx + 1, observation, sizeof(observation));
    uint32_t worst_us = 0;
    for (int i = 0; i < 200; ++i) {
        uint32_t start = micros();
        exchange(kInferenceBytes);
        uint32_t elapsed = micros() - start;
        if (elapsed > worst_us) worst_us = elapsed;
        if (rx[kInferenceBytes - 5] != 0xA5 ||
            memcmp(rx + kInferenceBytes - 4, expected_action, sizeof(expected_action))) {
            Serial.println("FAIL FPGA does not match reference action");
            return;
        }
        delay(20);
    }
    Serial.printf("%s 200 inferences worst round trip %lu us\n",
                  worst_us <= 10000 ? "PASS" : "FAIL", static_cast<unsigned long>(worst_us));
}

void loop() {
    delay(1000);
}
