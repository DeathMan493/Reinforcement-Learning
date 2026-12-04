"""Double-Q temporal-difference learning for IQL and VDN (Sunehag et al., 2018)."""

from copy import deepcopy

import torch
from torch import nn
from torch.nn import functional as F

from .networks import build_inputs


def temporal_difference_loss(chosen, next_values, rewards, terminated, mask, gamma, algorithm):
    """Explicit loss function for auditable team-reward and padding semantics."""
    if algorithm == "vdn":
        estimates = chosen.sum(-1)
        targets = rewards + gamma * (1 - terminated) * next_values.sum(-1)
        loss_mask = mask
    elif algorithm == "iql":
        estimates = chosen
        targets = rewards.unsqueeze(-1) + gamma * (1 - terminated).unsqueeze(-1) * next_values
        loss_mask = mask.unsqueeze(-1).expand_as(estimates)
    else:
        raise ValueError(f"Unknown algorithm {algorithm}")
    errors = estimates - targets.detach()
    loss = (F.smooth_l1_loss(estimates, targets.detach(), reduction="none") * loss_mask).sum()
    loss = loss / loss_mask.sum().clamp_min(1)
    mean_td = (errors.detach().abs() * loss_mask).sum() / loss_mask.sum().clamp_min(1)
    return loss, mean_td


class Learner:
    def __init__(self, network, config, device, state_dim=None):
        self.config = config
        self.device = torch.device(device)
        self.online = network.to(self.device)
        self.target = deepcopy(network).to(self.device).eval()
        self.target.requires_grad_(False)
        self.mixer = self.target_mixer = None
        self.parameters = list(self.online.parameters())
        if config.algorithm == "qmix":
            from .mixers import QMixer

            if state_dim is None:
                raise ValueError("QMIX requires a global state dimension")
            self.mixer = QMixer(
                network.n_agents, state_dim, config.mixer_dim, config.hypernet_dim
            ).to(self.device)
            self.target_mixer = deepcopy(self.mixer).eval().requires_grad_(False)
            self.parameters += list(self.mixer.parameters())
        self.optimizer = torch.optim.Adam(self.parameters, lr=config.learning_rate)
        self.updates = 0

    def update(self, batch):
        self.online.train()
        inputs = build_inputs(batch["observations"], batch["actions"], self.online.n_actions)
        q, _ = self.online(inputs)
        chosen = q[:, :-1].gather(-1, batch["actions"].unsqueeze(-1)).squeeze(-1)
        with torch.no_grad():
            target_q, _ = self.target(inputs)
            next_actions = q[:, 1:].detach().argmax(-1, keepdim=True)
            next_values = target_q[:, 1:].gather(-1, next_actions).squeeze(-1)
        if self.mixer is not None:
            if "states" not in batch:
                raise ValueError("QMIX replay must contain aligned global states")
            chosen = self.mixer(chosen, batch["states"][:, :-1]).unsqueeze(-1)
            with torch.no_grad():
                next_values = self.target_mixer(next_values, batch["states"][:, 1:]).unsqueeze(-1)
        loss, mean_td = temporal_difference_loss(
            chosen,
            next_values,
            batch["rewards"],
            batch["terminated"],
            batch["mask"],
            self.config.gamma,
            "vdn" if self.mixer is not None else self.config.algorithm,
        )
        if not torch.isfinite(loss):
            raise FloatingPointError("Non-finite TD loss")
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        grad_norm = nn.utils.clip_grad_norm_(self.parameters, self.config.grad_clip)
        if not torch.isfinite(grad_norm):
            raise FloatingPointError("Non-finite gradient")
        self.optimizer.step()
        self.updates += 1
        if self.updates % self.config.target_update_interval == 0:
            self.target.load_state_dict(self.online.state_dict())
            if self.mixer is not None:
                self.target_mixer.load_state_dict(self.mixer.state_dict())
        return dict(
            loss=float(loss.item()),
            mean_abs_td_error=float(mean_td.item()),
            grad_norm=float(grad_norm.item()),
            updates=self.updates,
        )

    def actor(self):
        return deepcopy(self.online).to("cpu").eval().requires_grad_(False)
