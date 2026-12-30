"""Exact left/right lateral mirror symmetry operators for 44-D REV8 observations & 5-D actions."""

from __future__ import annotations

import numpy as np
import torch

# Exact mirrored indices verified against src/sim/schema.py and src/envs/fixed_wing_env.py
# Flips: sin_roll(0), p(4), r(6), ay(7), sin_hdg(12), sin_trk(14), roll_err(16), ct_err(18),
# curv(19), prev_ail(21), prev_rud(23), preview_1s_trk(30), preview_1s_curv(31),
# preview_2s_trk(33), preview_2s_curv(34), preview_4s_trk(36), preview_4s_curv(37), prev_diff(39)
OBS_MIRROR_FLIP_INDICES: tuple[int, ...] = (
    0,
    4,
    6,
    7,
    12,
    14,
    16,
    18,
    19,
    21,
    23,
    30,
    31,
    33,
    34,
    36,
    37,
    39,
)

# Actions: [aileron(0), elevator(1), rudder(2), throttle(3), differential(4)]
ACT_MIRROR_FLIP_INDICES: tuple[int, ...] = (0, 2, 4)
# 49-D memory obs adds [ct_int(44), alt_int(45), ias_int(46), w_long_body(47), w_lat_body(48)]
OBS49_MIRROR_FLIP_INDICES: tuple[int, ...] = OBS_MIRROR_FLIP_INDICES + (44, 48)

_OBS_SIGN_NP = np.ones(44, dtype=np.float32)
_OBS_SIGN_NP[list(OBS_MIRROR_FLIP_INDICES)] = -1.0

_OBS49_SIGN_NP = np.ones(49, dtype=np.float32)
_OBS49_SIGN_NP[list(OBS49_MIRROR_FLIP_INDICES)] = -1.0

_ACT_SIGN_NP = np.ones(5, dtype=np.float32)
_ACT_SIGN_NP[list(ACT_MIRROR_FLIP_INDICES)] = -1.0


def _obs_sign_for_dim(dim: int) -> np.ndarray:
    if dim == 44:
        return _OBS_SIGN_NP
    if dim == 49:
        return _OBS49_SIGN_NP
    raise ValueError(f"Unsupported observation width for mirror operator: {dim}")


def mirror_obs(obs: np.ndarray) -> np.ndarray:
    """Apply exact lateral reflection M_o(o) to 44-D or 49-D REV8 observation."""
    arr = np.asarray(obs, dtype=np.float32)
    return arr * _obs_sign_for_dim(arr.shape[-1])


def mirror_actions(action: np.ndarray) -> np.ndarray:
    """Apply exact lateral reflection M_a(u) to 5-D (or batched [..., 5]) REV8 action."""
    arr = np.asarray(action, dtype=np.float32)
    return arr * _ACT_SIGN_NP


def mirror_obs_torch(obs: torch.Tensor) -> torch.Tensor:
    """Torch tensor lateral reflection over trailing 44-D or 49-D axis."""
    sign = torch.as_tensor(_obs_sign_for_dim(int(obs.shape[-1])), device=obs.device, dtype=obs.dtype)
    return obs * sign


def mirror_actions_torch(act: torch.Tensor) -> torch.Tensor:
    """Torch tensor lateral reflection over trailing 5-D axis."""
    sign = torch.as_tensor(_ACT_SIGN_NP, device=act.device, dtype=act.dtype)
    return act * sign
