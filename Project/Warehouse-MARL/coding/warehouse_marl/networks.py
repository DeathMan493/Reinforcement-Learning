"""Recurrent local Q-values. No global simulator state enters the network."""

import numpy as np
import torch
from torch import nn


class AgentRNN(nn.Module):
    def __init__(self, input_dim, hidden_dim, n_actions):
        super().__init__()
        self.encoder = nn.Sequential(nn.Linear(input_dim, hidden_dim), nn.ReLU())
        self.rnn = nn.GRU(hidden_dim, hidden_dim, batch_first=True)
        self.head = nn.Linear(hidden_dim, n_actions)

    def forward(self, inputs, hidden=None):
        features, hidden = self.rnn(self.encoder(inputs), hidden)
        return self.head(features), hidden


class MultiAgentQ(nn.Module):
    def __init__(self, obs_dim, n_agents, n_actions, hidden_dim=64, share_parameters=True):
        super().__init__()
        self.obs_dim, self.n_agents, self.n_actions = obs_dim, n_agents, n_actions
        self.hidden_dim, self.share_parameters = hidden_dim, share_parameters
        self.input_dim = obs_dim + n_actions + n_agents
        self.agents = nn.ModuleList(
            [
                AgentRNN(self.input_dim, hidden_dim, n_actions)
                for _ in range(1 if share_parameters else n_agents)
            ]
        )

    def forward(self, inputs, hidden=None):
        """inputs [batch, time, agents, features]; Qs [batch,time,agents,actions]."""
        batch, length, agents, features = inputs.shape
        if agents != self.n_agents or features != self.input_dim:
            raise ValueError("Incorrect agent count or input features")
        if self.share_parameters:
            flat = inputs.permute(0, 2, 1, 3).reshape(batch * agents, length, features)
            q, hidden = self.agents[0](flat, hidden)
            return q.reshape(batch, agents, length, self.n_actions).permute(0, 2, 1, 3), hidden
        if hidden is None:
            hidden = [None] * agents
        outputs, next_hidden = [], []
        for i, network in enumerate(self.agents):
            q, hi = network(inputs[:, :, i], hidden[i])
            outputs.append(q)
            next_hidden.append(hi)
        return torch.stack(outputs, dim=2), next_hidden

    def initial_previous_actions(self):
        return np.zeros((self.n_agents, self.n_actions), dtype=np.float32)

    @torch.inference_mode()
    def act(self, observations, previous_actions, hidden, epsilon, rng):
        # Actors run on CPU: tiny per-step CUDA calls often cost more than they save.
        identities = np.eye(self.n_agents, dtype=np.float32)
        features = np.concatenate((observations, previous_actions, identities), axis=-1)
        tensor = torch.as_tensor(features, device=next(self.parameters()).device)[None, None]
        q, hidden = self(tensor, hidden)
        greedy = q[0, 0].argmax(-1).cpu().numpy()
        if epsilon > 0:
            explore = rng.random(self.n_agents) < epsilon
            random_actions = rng.integers(self.n_actions, size=self.n_agents)
            greedy = np.where(explore, random_actions, greedy)
        return greedy.astype(np.int64), hidden


def build_inputs(observations, actions, n_actions):
    """Build aligned T+1 observations/history, including zero previous action at reset."""
    batch, steps_plus_one, n_agents, _ = observations.shape
    previous = observations.new_zeros((batch, steps_plus_one, n_agents, n_actions))
    previous[:, 1:] = torch.nn.functional.one_hot(actions, n_actions).to(observations.dtype)
    identity = torch.eye(n_agents, device=observations.device, dtype=observations.dtype)
    identity = identity.view(1, 1, n_agents, n_agents).expand(batch, steps_plus_one, -1, -1)
    return torch.cat((observations, previous, identity), dim=-1)
