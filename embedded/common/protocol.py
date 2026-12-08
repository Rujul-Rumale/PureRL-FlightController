"""Versioned binary UDP protocol, validation, and failsafe monitor (mirrors protocol.h)."""

from __future__ import annotations

from dataclasses import dataclass
import struct

import numpy as np

from src.sim import ACTION_DIM, OBS_CLIP, OBS_DIM

MAGIC = b"NFWA"
PROTOCOL_VERSION = 1
SAFE_TRIM_ACTION = np.array([0.042, 0.093, -0.008, 0.266], dtype=np.float32)

_OBS_HDR_FMT = "!4sHHII"
_OBS_FMT = f"{_OBS_HDR_FMT}{OBS_DIM}f"
OBS_PACKET_SIZE = struct.calcsize(_OBS_FMT)

_ACT_HDR_FMT = "!4sHHIII"
_ACT_FMT = f"{_ACT_HDR_FMT}{ACTION_DIM}fI"
ACTION_PACKET_SIZE = struct.calcsize(_ACT_FMT)

FLAG_NONE = 0
FLAG_FALLBACK = 1
FLAG_TIMEOUT = 2


class ProtocolError(ValueError):
    """Raised when a received packet fails magic, version, dimension, or range checks."""


@dataclass(frozen=True)
class ObservationPacket:
    seq: int
    timestamp_ms: int
    obs: np.ndarray

    def pack(self) -> bytes:
        arr = np.asarray(self.obs, dtype=np.float32)
        if arr.shape != (OBS_DIM,) or not np.all(np.isfinite(arr)):
            raise ProtocolError(f"Invalid obs array shape/finiteness: {arr.shape}")
        return struct.pack(
            _OBS_FMT,
            MAGIC,
            PROTOCOL_VERSION,
            OBS_DIM,
            int(self.seq),
            int(self.timestamp_ms),
            *arr.tolist(),
        )

    @classmethod
    def unpack(cls, payload: bytes) -> ObservationPacket:
        if len(payload) != OBS_PACKET_SIZE:
            raise ProtocolError(f"Expected {OBS_PACKET_SIZE} bytes, got {len(payload)}")
        unpacked = struct.unpack(_OBS_FMT, payload)
        magic, ver, dim, seq, ts_ms = unpacked[:5]
        if magic != MAGIC:
            raise ProtocolError(f"Bad magic: {magic!r}")
        if ver != PROTOCOL_VERSION:
            raise ProtocolError(f"Unsupported version: {ver}")
        if dim != OBS_DIM:
            raise ProtocolError(f"Unexpected obs_dim: {dim}")
        obs = np.array(unpacked[5:], dtype=np.float32)
        if not np.all(np.isfinite(obs)):
            raise ProtocolError("Non-finite observation values")
        if np.any(np.abs(obs) > OBS_CLIP + 0.5):
            raise ProtocolError(f"Observation exceeds range limit {OBS_CLIP + 0.5}")
        return cls(seq=int(seq), timestamp_ms=int(ts_ms), obs=obs)


@dataclass(frozen=True)
class ActionPacket:
    seq: int
    timestamp_ms: int
    infer_us: int
    actions: np.ndarray
    flags: int = FLAG_NONE

    def pack(self) -> bytes:
        arr = np.asarray(self.actions, dtype=np.float32)
        if arr.shape != (ACTION_DIM,) or not np.all(np.isfinite(arr)):
            raise ProtocolError(f"Invalid action array: {arr.shape}")
        return struct.pack(
            _ACT_FMT,
            MAGIC,
            PROTOCOL_VERSION,
            ACTION_DIM,
            int(self.seq),
            int(self.timestamp_ms),
            int(self.infer_us),
            *arr.tolist(),
            int(self.flags),
        )

    @classmethod
    def unpack(cls, payload: bytes) -> ActionPacket:
        if len(payload) != ACTION_PACKET_SIZE:
            raise ProtocolError(f"Expected {ACTION_PACKET_SIZE} bytes, got {len(payload)}")
        unpacked = struct.unpack(_ACT_FMT, payload)
        magic, ver, dim, seq, ts_ms, infer_us = unpacked[:6]
        if magic != MAGIC:
            raise ProtocolError(f"Bad magic: {magic!r}")
        if ver != PROTOCOL_VERSION:
            raise ProtocolError(f"Unsupported version: {ver}")
        if dim != ACTION_DIM:
            raise ProtocolError(f"Unexpected act_dim: {dim}")
        actions = np.array(unpacked[6 : 6 + ACTION_DIM], dtype=np.float32)
        flags = int(unpacked[6 + ACTION_DIM])
        if not np.all(np.isfinite(actions)) or np.any(np.abs(actions) > 1.05):
            raise ProtocolError("Action out of bounds [-1.05, 1.05] or non-finite")
        return cls(
            seq=int(seq),
            timestamp_ms=int(ts_ms),
            infer_us=int(infer_us),
            actions=np.clip(actions, -1.0, 1.0).astype(np.float32),
            flags=flags,
        )


class SafetyMonitor:
    """Enforces packet monotonicity, freshness timeouts, and safe neutral-trim fallback."""

    def __init__(self, timeout_ms: int = 100) -> None:
        self.timeout_ms = int(timeout_ms)
        self.last_seq: int = -1
        self.last_ts_ms: int = -1
        self.timeout_count: int = 0
        self.fallback_count: int = 0

    def validate_incoming_obs(self, pkt: ObservationPacket) -> bool:
        if pkt.seq <= self.last_seq:
            self.fallback_count += 1
            return False
        if self.last_ts_ms >= 0 and (pkt.timestamp_ms - self.last_ts_ms) > self.timeout_ms:
            self.timeout_count += 1
        self.last_seq = pkt.seq
        self.last_ts_ms = pkt.timestamp_ms
        return True

    def clamp_or_fallback(self, action: np.ndarray | None) -> tuple[np.ndarray, int]:
        if action is None or action.shape != (ACTION_DIM,) or not np.all(np.isfinite(action)):
            self.fallback_count += 1
            return SAFE_TRIM_ACTION.copy(), FLAG_FALLBACK
        return np.clip(action, -1.0, 1.0).astype(np.float32), FLAG_NONE
