"""Phase 3 RL training algorithms & asymmetric/mirror-augmented PPO extensions for REV8."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from gymnasium import spaces
import numpy as np
from stable_baselines3 import PPO
from stable_baselines3.common.policies import ActorCriticPolicy
from stable_baselines3.common.type_aliases import Schedule
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.rl.mirror_aug import mirror_actions_torch, mirror_obs_torch
from src.rl.policies import ClippedActorMLP


class _DictActorCriticNet(nn.Module):
    """Decoupled extractor where actor sees only noisy `obs` and critic sees `critic_obs`."""

    def __init__(self, actor_dim: int, critic_dim: int, hidden: tuple[int, int] = (64, 64)) -> None:
        super().__init__()
        self.latent_dim_pi = hidden[-1]
        self.latent_dim_vf = hidden[-1]
        self.policy_net = nn.Sequential(
            nn.Linear(actor_dim, hidden[0]),
            nn.Tanh(),
            nn.Linear(hidden[0], hidden[1]),
            nn.Tanh(),
        )
        self.value_net = nn.Sequential(
            nn.Linear(critic_dim, hidden[0]),
            nn.Tanh(),
            nn.Linear(hidden[0], hidden[1]),
            nn.Tanh(),
        )

    def forward(self, features: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        # Features concatenated [obs (actor_dim), critic_obs (critic_dim)]
        raise RuntimeError("Use forward_actor and forward_critic via AsymmetricActorCriticPolicy")

    def forward_actor(self, obs_vec: torch.Tensor) -> torch.Tensor:
        return self.policy_net(obs_vec)

    def forward_critic(self, critic_vec: torch.Tensor) -> torch.Tensor:
        return self.value_net(critic_vec)


class AsymmetricActorCriticPolicy(ActorCriticPolicy):
    """SB3 policy where actor pi sees noisy obs[44/49] and critic vf sees privileged critic_obs."""

    def __init__(
        self,
        observation_space: spaces.Dict,
        action_space: spaces.Box,
        lr_schedule: Schedule,
        **kwargs: Any,
    ) -> None:
        self._actor_dim = int(observation_space["obs"].shape[0])
        self._critic_dim = int(observation_space["critic_obs"].shape[0])
        super().__init__(observation_space, action_space, lr_schedule, **kwargs)

    def _build_mlp_extractor(self) -> None:
        self.mlp_extractor = _DictActorCriticNet(self._actor_dim, self._critic_dim, hidden=(64, 64))

    def extract_features(self, obs: Any, features_extractor: Any = None) -> tuple[torch.Tensor, torch.Tensor]:
        return obs["obs"].float(), obs["critic_obs"].float()

    def forward(self, obs: Any, deterministic: bool = False) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        pi_in, vf_in = self.extract_features(obs)
        latent_pi = self.mlp_extractor.forward_actor(pi_in)
        latent_vf = self.mlp_extractor.forward_critic(vf_in)
        distribution = self._get_action_dist_from_latent(latent_pi)
        actions = distribution.get_actions(deterministic=deterministic)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return actions, values, log_prob

    def evaluate_actions(self, obs: Any, actions: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        pi_in, vf_in = self.extract_features(obs)
        latent_pi = self.mlp_extractor.forward_actor(pi_in)
        latent_vf = self.mlp_extractor.forward_critic(vf_in)
        distribution = self._get_action_dist_from_latent(latent_pi)
        log_prob = distribution.log_prob(actions)
        values = self.value_net(latent_vf)
        return values, log_prob, distribution.entropy()

    def get_distribution(self, obs: Any):
        pi_in, _ = self.extract_features(obs)
        latent_pi = self.mlp_extractor.forward_actor(pi_in)
        return self._get_action_dist_from_latent(latent_pi)

    def predict_values(self, obs: Any) -> torch.Tensor:
        _, vf_in = self.extract_features(obs)
        latent_vf = self.mlp_extractor.forward_critic(vf_in)
        return self.value_net(latent_vf)


class MirrorSymmetricPPO(PPO):
    """PPO with exact lateral mirror consistency regularization pi(M_o(o)) ~= M_a(pi(o))."""

    def __init__(self, *args: Any, mirror_coef: float = 0.25, **kwargs: Any) -> None:
        self.mirror_coef = float(mirror_coef)
        super().__init__(*args, **kwargs)

    def train(self) -> None:
        # Run standard SB3 PPO epoch updates plus mirror-equivariance fine-tuning step
        super().train()
        if self.mirror_coef <= 0.0:
            return
        self.policy.set_training_mode(True)
        obs_tensors = []
        for batch in self.rollout_buffer.get(self.batch_size):
            obs = batch.observations
            if isinstance(obs, dict):
                obs = obs["obs"]
            if obs.shape[-1] in (44, 49):
                obs_tensors.append(obs)
        if not obs_tensors:
            return
        all_obs = torch.cat(obs_tensors, dim=0)
        # Single clean gradient pass per rollout iteration enforcing mirror equivariance
        idx = torch.randperm(all_obs.shape[0], device=self.device)[: min(1024, all_obs.shape[0])]
        xb = all_obs[idx]
        if isinstance(self.policy, AsymmetricActorCriticPolicy):
            mean_orig = self.policy.action_net(self.policy.mlp_extractor.forward_actor(xb))
            mean_mir = self.policy.action_net(self.policy.mlp_extractor.forward_actor(mirror_obs_torch(xb)))
        else:
            mean_orig = self.policy.action_net(self.policy.mlp_extractor.forward_actor(xb))
            mean_mir = self.policy.action_net(self.policy.mlp_extractor.forward_actor(mirror_obs_torch(xb)))
        loss_sym = self.mirror_coef * F.mse_loss(mean_mir, mirror_actions_torch(mean_orig.detach()))
        self.policy.optimizer.zero_grad()
        loss_sym.backward()
        torch.nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
        self.policy.optimizer.step()


def extract_goal_actor(model: PPO) -> ClippedActorMLP:
    """Extract deployment ClippedActorMLP matching exact actor weights regardless of critic structure."""
    pol = model.policy
    if isinstance(pol, AsymmetricActorCriticPolicy):
        layers = list(pol.mlp_extractor.policy_net.children()) + [pol.action_net, nn.Hardtanh(-1.0, 1.0)]
        actor = ClippedActorMLP(layers)
        actor.eval()
        actor.cpu()
        return actor
    from src.rl.policies import extract_deterministic_actor

    return extract_deterministic_actor(model)


def load_warmstart_weights(target_model: PPO, source_zip: str | Path) -> None:
    """Copy compatible actor (+ critic where shapes match) weights from base 44x5 PPO checkpoint."""
    src = PPO.load(str(source_zip), device="cpu")
    src_pol = src.policy
    tgt_pol = target_model.policy

    # Copy actor trunk (44 -> 64 -> 64 -> 5) cleanly if shapes align
    with torch.no_grad():
        if isinstance(tgt_pol, AsymmetricActorCriticPolicy):
            for i in (0, 2):  # Linear layers in Sequential(0:Linear, 1:Tanh, 2:Linear, 3:Tanh)
                sw = src_pol.mlp_extractor.policy_net[i].weight
                sb = src_pol.mlp_extractor.policy_net[i].bias
                tw = tgt_pol.mlp_extractor.policy_net[i].weight
                tb = tgt_pol.mlp_extractor.policy_net[i].bias
                tw[:, : sw.shape[1]].copy_(sw[: tw.shape[0], :])
                tb.copy_(sb)
            tgt_pol.action_net.weight.copy_(src_pol.action_net.weight)
            tgt_pol.action_net.bias.copy_(src_pol.action_net.bias)
            # Zero-init privileged columns of vf layer 0, copy base 44 columns cleanly
            sw0 = src_pol.mlp_extractor.value_net[0].weight
            tgt_pol.mlp_extractor.value_net[0].weight.zero_()
            tgt_pol.mlp_extractor.value_net[0].weight[:, : sw0.shape[1]].copy_(sw0)
            tgt_pol.mlp_extractor.value_net[0].bias.copy_(src_pol.mlp_extractor.value_net[0].bias)
            tgt_pol.mlp_extractor.value_net[2].weight.copy_(src_pol.mlp_extractor.value_net[2].weight)
            tgt_pol.mlp_extractor.value_net[2].bias.copy_(src_pol.mlp_extractor.value_net[2].bias)
            tgt_pol.value_net.weight.copy_(src_pol.value_net.weight)
            tgt_pol.value_net.bias.copy_(src_pol.value_net.bias)
            tgt_pol.log_std.copy_(src_pol.log_std)
        else:
            src_sd = src_pol.state_dict()
            tgt_sd = tgt_pol.state_dict()
            for k, v in tgt_sd.items():
                if k in src_sd:
                    sv = src_sd[k]
                    if sv.shape == v.shape:
                        v.copy_(sv)
                    elif v.ndim == 2 and sv.ndim == 2 and v.shape[0] == sv.shape[0] and v.shape[1] >= sv.shape[1]:
                        v.zero_()
                        v[:, : sv.shape[1]].copy_(sv)
            tgt_pol.load_state_dict(tgt_sd)
