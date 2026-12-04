"""State-conditioned monotonic mixing (Rashid et al., ICML 2018).

Architecture follows the QMIX paper: nonnegative mixing weights, ELU hidden
activation, state-dependent biases. Original implementation for this project.
https://proceedings.mlr.press/v80/rashid18a.html
"""

import torch
from torch import nn
from torch.nn import functional as F


class QMixer(nn.Module):
    def __init__(self, n_agents, state_dim, mixing_dim=32, hypernet_dim=64):
        super().__init__()
        self.n_agents, self.state_dim, self.mixing_dim = n_agents, state_dim, mixing_dim

        def hyper(output):
            return nn.Sequential(
                nn.Linear(state_dim, hypernet_dim), nn.ReLU(), nn.Linear(hypernet_dim, output)
            )

        self.first_weights = hyper(n_agents * mixing_dim)
        self.final_weights = hyper(mixing_dim)
        self.first_bias = nn.Linear(state_dim, mixing_dim)
        self.state_value = nn.Sequential(
            nn.Linear(state_dim, mixing_dim), nn.ReLU(), nn.Linear(mixing_dim, 1)
        )

    def forward(self, agent_values, states):
        if (
            agent_values.shape[:-1] != states.shape[:-1]
            or agent_values.shape[-1] != self.n_agents
            or states.shape[-1] != self.state_dim
        ):
            raise ValueError("Mixer values and global states have incompatible dimensions")
        state = states.reshape(-1, self.state_dim)
        values = agent_values.reshape(-1, 1, self.n_agents)
        first = self.first_weights(state).abs().reshape(-1, self.n_agents, self.mixing_dim)
        hidden = F.elu(torch.bmm(values, first) + self.first_bias(state).unsqueeze(1))
        final = self.final_weights(state).abs().reshape(-1, self.mixing_dim, 1)
        total = torch.bmm(hidden, final).reshape(-1) + self.state_value(state).reshape(-1)
        return total.reshape(agent_values.shape[:-1])
