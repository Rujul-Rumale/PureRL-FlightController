"""Unit tests for REV8 44x5 binary protocol packing and protocol.h parity."""

from __future__ import annotations

from pathlib import Path
import re
import numpy as np
import pytest

from embedded.common.protocol import (
    ACTION_PACKET_SIZE,
    OBS_PACKET_SIZE,
    REV8_ACT_DIM,
    REV8_ACTION_PACKET_SIZE,
    REV8_OBS_DIM,
    REV8_OBS_PACKET_SIZE,
    REV8_PROTOCOL_VERSION,
    REV8_SAFE_TRIM_ACTION,
    ActionPacket,
    ObservationPacket,
    ProtocolError,
    SafetyMonitor,
)


def test_protocol_header_defines_44x5_and_matches_python_sizes() -> None:
    hdr = Path("embedded/common/protocol.h").read_text(encoding="utf-8")
    assert "#define NFWA_OBS_DIM 44" in hdr
    assert "#define NFWA_ACT_DIM 5" in hdr
    assert "#define NFWA_OBSERVATION_PROTOCOL_VERSION 3" in hdr
    assert "#pragma pack(push, 1)" in hdr

    # C packed struct sizes:
    # nfwa_obs_packet_t: 4 + 2 + 2 + 4 + 4 + 44*4 = 192 bytes
    # nfwa_act_packet_t: 4 + 2 + 2 + 4 + 4 + 4 + 5*4 + 4 = 44 bytes
    assert OBS_PACKET_SIZE == 136
    assert ACTION_PACKET_SIZE == 40
    assert REV8_OBS_DIM == 44 and REV8_ACT_DIM == 5
    assert REV8_OBS_PACKET_SIZE == 192
    assert REV8_ACTION_PACKET_SIZE == 44


def test_protocol_44x5_roundtrip_and_safety_monitor() -> None:
    obs44 = np.linspace(-2.0, 2.0, 44, dtype=np.float32)
    raw_obs = ObservationPacket(seq=17, timestamp_ms=340, obs=obs44).pack()
    assert len(raw_obs) == 192
    unp_obs = ObservationPacket.unpack(raw_obs)
    assert unp_obs.seq == 17 and unp_obs.timestamp_ms == 340
    np.testing.assert_allclose(unp_obs.obs, obs44, atol=1e-6)

    act5 = np.array([0.2, -0.6, 0.05, 0.7, -0.15], dtype=np.float32)
    raw_act = ActionPacket(seq=17, timestamp_ms=340, infer_us=120, actions=act5).pack()
    assert len(raw_act) == 44
    unp_act = ActionPacket.unpack(raw_act)
    assert unp_act.seq == 17 and unp_act.infer_us == 120
    np.testing.assert_allclose(unp_act.actions, act5, atol=1e-6)

    # Wrong version byte must raise ProtocolError
    bad = bytearray(raw_act)
    bad[5] = REV8_PROTOCOL_VERSION + 10
    with pytest.raises(ProtocolError):
        ActionPacket.unpack(bytes(bad))

    mon = SafetyMonitor(timeout_ms=50, act_dim=5)
    fb, flg = mon.clamp_or_fallback(np.array([np.nan, 0.0, 0.0, 0.0, 0.0], dtype=np.float32))
    assert flg == 1 and fb.shape == (5,)
    np.testing.assert_allclose(fb, REV8_SAFE_TRIM_ACTION)
