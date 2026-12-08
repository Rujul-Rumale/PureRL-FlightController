"""Shared packet protocol for host SIL co-simulation and ESP32-S3 HIL telemetry."""

from embedded.common.protocol import (
    ACTION_PACKET_SIZE,
    MAGIC,
    OBS_PACKET_SIZE,
    PROTOCOL_VERSION,
    SAFE_TRIM_ACTION,
    ActionPacket,
    ObservationPacket,
    ProtocolError,
    SafetyMonitor,
)

__all__ = [
    "ACTION_PACKET_SIZE",
    "ActionPacket",
    "MAGIC",
    "OBS_PACKET_SIZE",
    "ObservationPacket",
    "PROTOCOL_VERSION",
    "ProtocolError",
    "SAFE_TRIM_ACTION",
    "SafetyMonitor",
]
