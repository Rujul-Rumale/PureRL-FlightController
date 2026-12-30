"""Deterministic actor extraction matching SB3 MlpPolicy for deployment/export."""

from __future__ import annotations

import copy
from typing import Iterable

import numpy as np
import torch
import torch.nn as nn
from stable_baselines3 import PPO




class ClippedActorMLP(nn.Module):
    """Pure sequential actor network with deterministic [-1, 1] clipping.

    Maps normalized observations (B, inputs) through the extracted SB3 actor trunk
    (Linear -> Act -> Linear -> Act -> Linear -> Hardtanh(-1, 1)), matching
    SB3 deterministic evaluation (`np.clip(mu, -1.0, 1.0)`) while remaining
    100% exportable via ONNX / ESP-DL (`esp-ppq`).
    """

    def __init__(self, layers: Iterable[nn.Module]) -> None:
        super().__init__()
        self.net = nn.Sequential(*layers)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.net(obs)

    @torch.no_grad()
    def predict_action(self, obs: np.ndarray) -> np.ndarray:
        """Single-observation inference returning float32 array with the model action dimension."""
        x = torch.as_tensor(obs, dtype=torch.float32).reshape(1, -1)
        out = self.forward(x).squeeze(0).cpu().numpy().astype(np.float32)
        return out


def extract_deterministic_actor(model: PPO) -> ClippedActorMLP:
    """Copy SB3 PPO actor weights into a standalone ClippedActorMLP on CPU."""
    policy = model.policy
    policy_net = policy.mlp_extractor.policy_net
    action_net = policy.action_net

    layers: list[nn.Module] = []
    for mod in policy_net.modules():
        if mod is policy_net:
            continue
        layers.append(copy.deepcopy(mod).cpu())

    layers.append(copy.deepcopy(action_net).cpu())
    layers.append(nn.Hardtanh(min_val=-1.0, max_val=1.0))

    actor = ClippedActorMLP(layers).cpu()
    actor.eval()

    # Quick shape guard
    dummy = torch.zeros(1, model.observation_space.shape[0], dtype=torch.float32)
    out = actor(dummy)
    if tuple(out.shape) != (1, model.action_space.shape[0]):
        raise ValueError(f"Expected actor output shape (1, {model.action_space.shape[0]}), got {tuple(out.shape)}")
    return actor


def initialize_ppo_actor_bias(model: PPO, bias_values: list[float] | tuple[float, ...]) -> None:
    """Initialize SB3 actor output bias near nominal aircraft trim."""
    if len(bias_values) != model.action_space.shape[0]:
        raise ValueError(f"Expected {model.action_space.shape[0]} bias values, got {len(bias_values)}")
    with torch.no_grad():
        bias_tensor = torch.tensor(bias_values, dtype=model.policy.action_net.bias.dtype)
        model.policy.action_net.bias.copy_(bias_tensor.to(model.policy.action_net.bias.device))
