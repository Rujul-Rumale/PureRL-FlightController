#pragma once
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define NFWA_MAGIC_0 'N'
#define NFWA_MAGIC_1 'F'
#define NFWA_MAGIC_2 'W'
#define NFWA_MAGIC_3 'A'
#define NFWA_PROTOCOL_VERSION 1
#ifndef NFWA_OBS_DIM
#define NFWA_OBS_DIM 44
#endif
#if NFWA_OBS_DIM != 30 && NFWA_OBS_DIM != 39 && NFWA_OBS_DIM != 44
#error Unsupported observation schema dimension
#endif
#if NFWA_OBS_DIM == 44
#define NFWA_OBSERVATION_PROTOCOL_VERSION 3
#define NFWA_ACT_DIM 5
#define NFWA_ACTION_PROTOCOL_VERSION 3
#elif NFWA_OBS_DIM == 39
#define NFWA_OBSERVATION_PROTOCOL_VERSION 2
#define NFWA_ACT_DIM 4
#define NFWA_ACTION_PROTOCOL_VERSION 1
#else
#define NFWA_OBSERVATION_PROTOCOL_VERSION 1
#define NFWA_ACT_DIM 4
#define NFWA_ACTION_PROTOCOL_VERSION 1
#endif

#define NFWA_FLAG_NONE 0U
#define NFWA_FLAG_FALLBACK 1U
#define NFWA_FLAG_TIMEOUT 2U

#pragma pack(push, 1)
typedef struct {
    char magic[4];
    uint16_t version;
    uint16_t obs_dim;
    uint32_t seq;
    uint32_t timestamp_ms;
    float obs[NFWA_OBS_DIM];
} nfwa_obs_packet_t;

typedef struct {
    char magic[4];
    uint16_t version;
    uint16_t act_dim;
    uint32_t seq;
    uint32_t timestamp_ms;
    uint32_t infer_us;
    float actions[NFWA_ACT_DIM];
    uint32_t flags;
} nfwa_act_packet_t;
#pragma pack(pop)

#ifdef __cplusplus
}
#endif
