"""Recurrent shared actors and a centralized critic with on-policy clipped PPO.

Project implementation based on Yu et al., NeurIPS 2022 (arXiv:2103.01955).
Complete episodes form recurrent minibatches, avoiding hidden-state resets inside
sequences. Uses GAE, advantage normalization, value clipping and entropy bonus.
This is an inspectable MAPPO variant, not the official benchmark implementation.
"""

import signal
import time
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .environment import WarehouseEnv
from .evaluation import evaluate
from .mappo_config import MAPPOConfig
from .networks import MultiAgentQ, build_inputs
from .replay import Episode, collate
from .utils import (
    append_csv,
    load_checkpoint,
    provenance,
    reconcile_logs,
    resolve_device,
    save_torch,
    seed_everything,
    utc_now,
    write_json,
)


class MAPPOPolicy(MultiAgentQ):
    """The local network outputs categorical-action logits, not Q values."""

    @torch.inference_mode()
    def sample_actions(self, observations, previous_actions, hidden):
        features = np.concatenate(
            (observations, previous_actions, np.eye(self.n_agents, dtype=np.float32)), axis=-1
        )
        logits, hidden = self(torch.as_tensor(features)[None, None], hidden)
        distribution = Categorical(logits=logits[0, 0])
        actions = distribution.sample()
        return actions.numpy().astype(np.int64), distribution.log_prob(actions).numpy(), hidden

    @torch.inference_mode()
    def act_stochastic(self, observations, previous_actions, hidden, rng):
        features = np.concatenate(
            (observations, previous_actions, np.eye(self.n_agents, dtype=np.float32)), axis=-1
        )
        logits, hidden = self(torch.as_tensor(features)[None, None], hidden)
        probabilities = logits[0, 0].softmax(-1).numpy().astype(np.float64)
        probabilities /= probabilities.sum(-1, keepdims=True)
        actions = np.array([rng.choice(self.n_actions, p=p) for p in probabilities], dtype=np.int64)
        return actions, hidden


class CentralCritic(nn.Module):
    def __init__(self, state_dim, n_agents, hidden_dim=128):
        super().__init__()
        self.state_dim, self.n_agents = state_dim, n_agents
        self.value = nn.Sequential(
            nn.Linear(state_dim + n_agents, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, states):
        identity = torch.eye(self.n_agents, device=states.device, dtype=states.dtype)
        identity = identity.expand(*states.shape[:-1], self.n_agents, self.n_agents)
        shared = states.unsqueeze(-2).expand(*states.shape[:-1], self.n_agents, self.state_dim)
        return self.value(torch.cat((shared, identity), -1)).squeeze(-1)


def initialize(module, final_gain=1):
    for layer in module.modules():
        if isinstance(layer, nn.Linear):
            nn.init.orthogonal_(layer.weight, gain=2**0.5)
            nn.init.zeros_(layer.bias)
        elif isinstance(layer, nn.GRU):
            for name, parameter in layer.named_parameters():
                if "bias" in name:
                    nn.init.zeros_(parameter)
                else:
                    for gate in parameter.chunk(3, dim=0):
                        nn.init.orthogonal_(gate)
    last = [layer for layer in module.modules() if isinstance(layer, nn.Linear)][-1]
    nn.init.orthogonal_(last.weight, gain=final_gain)


def generalized_advantage(rewards, values, terminated, gamma, gae_lambda):
    """One episode at a time: bootstrap truncations, never true terminal states."""
    rewards = np.asarray(rewards, dtype=np.float32)
    values = np.asarray(values, dtype=np.float32)
    terminated = np.asarray(terminated, dtype=np.float32)
    if values.ndim != 2 or len(values) != len(rewards) + 1 or terminated.shape != rewards.shape:
        raise ValueError("GAE requires T rewards/terminal flags and T+1 per-agent values")
    if np.any(terminated[:-1]) or not all(
        np.isfinite(x).all() for x in [rewards, values, terminated]
    ):
        raise ValueError("Invalid episode for GAE")
    advantages = np.zeros_like(values[:-1])
    carry = np.zeros(values.shape[-1], dtype=np.float32)
    for t in reversed(range(len(rewards))):
        bootstrap = 1 - terminated[t]
        delta = rewards[t] + gamma * bootstrap * values[t + 1] - values[t]
        carry = delta + gamma * gae_lambda * bootstrap * carry
        advantages[t] = carry
    return advantages, advantages + values[:-1]


def ppo_objective(
    log_probs, old_log_probs, advantages, values, old_values, returns, entropy, mask, config
):
    weights = mask.unsqueeze(-1).expand_as(log_probs)
    denominator = weights.sum().clamp_min(1)

    def mean(x):
        return (x * weights).sum() / denominator

    ratio = (log_probs - old_log_probs).exp()
    surrogate = torch.minimum(
        ratio * advantages, ratio.clamp(1 - config.ppo_clip, 1 + config.ppo_clip) * advantages
    )
    policy_loss = -mean(surrogate)
    clipped_values = old_values + (values - old_values).clamp(-config.value_clip, config.value_clip)
    value_loss = 0.5 * mean(
        torch.maximum((values - returns).square(), (clipped_values - returns).square())
    )
    entropy_mean = mean(entropy)
    actor_loss = policy_loss - config.entropy_coefficient * entropy_mean
    metrics = dict(
        policy_loss=policy_loss,
        value_loss=value_loss,
        entropy=entropy_mean,
        approx_kl=mean((ratio - 1) - (log_probs - old_log_probs)),
        clip_fraction=mean(((ratio - 1).abs() > config.ppo_clip).float()),
    )
    return actor_loss, config.value_coefficient * value_loss, metrics


class MAPPOLearner:
    def __init__(self, policy, state_dim, config, device):
        self.config, self.device = config, torch.device(device)
        self.online = policy.to(self.device)
        self.critic = CentralCritic(state_dim, policy.n_agents, config.critic_hidden_dim).to(
            self.device
        )
        initialize(self.online, final_gain=0.01)
        initialize(self.critic)
        self.actor_optimizer = torch.optim.Adam(
            self.online.parameters(), lr=config.learning_rate, eps=1e-5
        )
        self.critic_optimizer = torch.optim.Adam(
            self.critic.parameters(), lr=config.critic_learning_rate, eps=1e-5
        )
        self.updates = 0

    def update(self, episodes, old_logs, old_values, advantages, returns, rng):
        batch = collate(episodes, self.device)
        count, length, agents = batch["actions"].shape
        for key, source in [
            ("old_logs", old_logs),
            ("old_values", old_values),
            ("advantages", advantages),
            ("returns", returns),
        ]:
            packed = np.zeros((count, length, agents), dtype=np.float32)
            for i, values in enumerate(source):
                packed[i, : len(values)] = values
            batch[key] = torch.as_tensor(packed, device=self.device)
        valid = batch["mask"].bool().unsqueeze(-1).expand_as(batch["advantages"])
        selected = batch["advantages"][valid]
        batch["advantages"] = (batch["advantages"] - selected.mean()) / selected.std(
            unbiased=False
        ).clamp_min(1e-8)
        results = []
        for _ in range(self.config.ppo_epochs):
            order = rng.permutation(count)
            for start in range(0, count, self.config.minibatch_episodes):
                indices = torch.as_tensor(
                    order[start : start + self.config.minibatch_episodes], device=self.device
                )
                b = {key: value[indices] for key, value in batch.items()}
                logits, _ = self.online(
                    build_inputs(b["observations"], b["actions"], self.online.n_actions)
                )
                distribution = Categorical(logits=logits[:, :-1])
                values = self.critic(b["states"][:, :-1])
                actor_loss, critic_loss, metrics = ppo_objective(
                    distribution.log_prob(b["actions"]),
                    b["old_logs"],
                    b["advantages"],
                    values,
                    b["old_values"],
                    b["returns"],
                    distribution.entropy(),
                    b["mask"],
                    self.config,
                )
                if not torch.isfinite(actor_loss + critic_loss):
                    raise FloatingPointError("Non-finite PPO objective")
                self.actor_optimizer.zero_grad(set_to_none=True)
                actor_loss.backward()
                actor_norm = nn.utils.clip_grad_norm_(
                    self.online.parameters(), self.config.max_grad_norm
                )
                self.critic_optimizer.zero_grad(set_to_none=True)
                critic_loss.backward()
                critic_norm = nn.utils.clip_grad_norm_(
                    self.critic.parameters(), self.config.max_grad_norm
                )
                if not torch.isfinite(actor_norm + critic_norm):
                    raise FloatingPointError("Non-finite PPO gradient")
                self.actor_optimizer.step()
                self.critic_optimizer.step()
                self.updates += 1
                results.append(
                    {key: float(value.detach()) for key, value in metrics.items()}
                    | dict(loss=float((actor_loss + critic_loss).detach()))
                )
        return {key: float(np.mean([row[key] for row in results])) for key in results[0]}


def doctor(config, output, steps=500):
    """Measure actual on-policy collection and PPO updates without saving a trained policy."""
    if steps < 2:
        raise ValueError("Doctor needs at least two steps")
    config.validate()
    seed_everything(config.seed, config.torch_threads)
    device = resolve_device(config.device)
    env = WarehouseEnv(config.environment)
    try:
        learner = MAPPOLearner(
            MAPPOPolicy(env.obs_dim, env.n_agents, env.n_actions, config.hidden_dim),
            env.state_dim,
            config,
            device,
        )
        actor = deepcopy(learner.online).cpu().eval().requires_grad_(False)
        obs, states = [env.reset(12345)], [env.global_state()]
        actions, logs, rewards, terminated = [], [], [], []
        previous, hidden = actor.initial_previous_actions(), None
        started = time.perf_counter()
        for _ in range(min(steps, config.environment.episode_limit)):
            action, logp, hidden = actor.sample_actions(obs[-1], previous, hidden)
            transition = env.step(action)
            actions.append(action)
            logs.append(logp)
            rewards.append(transition.reward)
            terminated.append(transition.terminated)
            obs.append(transition.observations)
            states.append(env.global_state())
            previous = np.eye(env.n_actions, dtype=np.float32)[action]
            if transition.terminated or transition.truncated:
                break
        elapsed = time.perf_counter() - started
        episode = Episode(
            np.asarray(obs, np.float32),
            np.asarray(actions, np.int64),
            np.asarray(rewards, np.float32),
            np.asarray(terminated, np.float32),
            np.asarray(states, np.float32),
        )
        with torch.inference_mode():
            values = learner.critic(torch.as_tensor(episode.states, device=device)).cpu().numpy()
        adv, returns = generalized_advantage(
            episode.rewards, values, episode.terminated, config.gamma, config.gae_lambda
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        started = time.perf_counter()
        metrics = learner.update(
            [episode],
            [np.asarray(logs, np.float32)],
            [values[:-1]],
            [adv],
            [returns],
            np.random.default_rng(0),
        )
        if device.startswith("cuda"):
            torch.cuda.synchronize()
        result = dict(
            algorithm="mappo",
            finite_update=all(np.isfinite(v) for v in metrics.values()),
            measured_episode_steps=len(episode),
            collection_seconds=elapsed,
            collection_steps_per_second=len(episode) / elapsed,
            ppo_update_seconds=time.perf_counter() - started,
            minibatch_updates=learner.updates,
            actor_parameters=sum(p.numel() for p in learner.online.parameters()),
            critic_parameters=sum(p.numel() for p in learner.critic.parameters()),
            device=device,
            provenance=provenance(),
            environment=config.environment.__dict__,
            limitation="One episode runtime probe; not a training result or full-study time guarantee",
        )
    finally:
        env.close()
    write_json(output, result)
    return result


def train(config: MAPPOConfig, output, resume=None):
    config.validate()
    output = Path(output)
    saved = load_checkpoint(resume) if resume else None
    if saved is not None:
        if (
            not saved.get("resumable")
            or saved["config"] != config.to_dict()
            or Path(resume).resolve().parent != output.resolve()
        ):
            raise ValueError("Resume requires this run's resumable checkpoint and exact config")
    elif output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Run directory is not empty: {output}")
    output.mkdir(parents=True, exist_ok=True)
    seed_everything(config.seed, config.torch_threads)
    device = resolve_device(config.device)
    env = WarehouseEnv(config.environment)
    spec = dict(
        obs_dim=env.obs_dim,
        n_agents=env.n_agents,
        n_actions=env.n_actions,
        hidden_dim=config.hidden_dim,
        share_parameters=config.share_parameters,
    )
    learner = MAPPOLearner(MAPPOPolicy(**spec), env.state_dim, config, device)
    rng = np.random.default_rng(config.seed + 100000)
    step = episode_index = 0
    last_eval, last_save = -1, 0
    previous_wall = 0
    if saved:
        if saved["network_spec"] != spec or saved["state_dim"] != env.state_dim:
            raise ValueError("Checkpoint dimensions differ from simulator")
        learner.online.load_state_dict(saved["online"])
        learner.critic.load_state_dict(saved["critic"])
        learner.actor_optimizer.load_state_dict(saved["actor_optimizer"])
        learner.critic_optimizer.load_state_dict(saved["critic_optimizer"])
        learner.updates = saved["updates"]
        step, episode_index = saved["step"], saved["episode"]
        last_eval, last_save = saved["last_eval"], step
        previous_wall = saved["wall_seconds"]
        rng.bit_generator.state = saved["minibatch_rng"]
        torch.set_rng_state(saved["torch_rng"])
        if device.startswith("cuda"):
            torch.cuda.set_rng_state_all(saved["cuda_rng"])
        reconcile_logs(output, step)
    actor = deepcopy(learner.online).cpu().eval().requires_grad_(False)
    critic = deepcopy(learner.critic).cpu().eval().requires_grad_(False)
    metadata = dict(
        status="running",
        condition="mappo",
        seed=config.seed,
        started_at=utc_now(),
        learner_device=device,
        actor_device="cpu",
        provenance=provenance(),
        resumed_from=str(resume) if resume else None,
        scientific_status="MAPPO implementation/pilot; not a completed benchmark",
        exploration="Categorical policy sampling; no epsilon-greedy or replay",
        objective="Clipped PPO + centralized value loss; not a TD loss",
    )
    write_json(output / "config.json", config.to_dict())
    write_json(output / (f"resume_{step}.json" if saved else "provenance.json"), metadata)
    write_json(output / "manifest.json", metadata)
    started = time.perf_counter()
    stop = False

    def request_stop(signum, frame):
        nonlocal stop
        stop = True

    old_signal = signal.signal(signal.SIGINT, request_stop)

    def wall():
        return previous_wall + time.perf_counter() - started

    def checkpoint(resumable=True):
        state = dict(
            format_version=2,
            resumable=resumable,
            config=config.to_dict(),
            network_spec=spec,
            state_dim=env.state_dim,
            online=learner.online.state_dict(),
            critic=learner.critic.state_dict(),
            step=step,
            episode=episode_index,
            updates=learner.updates,
            wall_seconds=wall(),
            last_eval=last_eval,
            critic_hidden_dim=config.critic_hidden_dim,
            stage="standard",
        )
        if resumable:
            state.update(
                actor_optimizer=learner.actor_optimizer.state_dict(),
                critic_optimizer=learner.critic_optimizer.state_dict(),
                minibatch_rng=rng.bit_generator.state,
                torch_rng=torch.get_rng_state(),
                cuda_rng=torch.cuda.get_rng_state_all() if device.startswith("cuda") else None,
            )
        return state

    def validation():
        nonlocal last_eval
        summary, _ = evaluate(config, actor, config.validation_episodes, "validation")
        append_csv(
            output / "validation.csv",
            dict(step=step) | {k: v for k, v in summary.items() if not isinstance(v, (list, dict))},
        )
        last_eval = step
        save_torch(output / f"policy_step_{step}.pt", checkpoint(False))
        print(
            f"  MAPPO validation step={step} deliveries/1k={summary['deliveries_per_1000_steps']:.3f}",
            flush=True,
        )

    try:
        if last_eval < 0:
            validation()
        while step < config.total_steps and not stop:
            episodes, logs, old_values, advantages, returns, rows = [], [], [], [], [], []
            for _ in range(config.rollout_episodes):
                # A stop request must not shorten the on-policy batch: commit the
                # same full rollout/update boundary as uninterrupted training.
                if step >= config.total_steps:
                    break
                if episode_index >= 1000000:
                    raise RuntimeError("Training seed namespace exhausted")
                seed = config.seed * 1000000 + episode_index
                observations, states = [env.reset(seed)], [env.global_state()]
                actions, rewards, terminals, log_probs = [], [], [], []
                previous, hidden = actor.initial_previous_actions(), None
                deliveries = forwards = blocked = 0
                limit = min(config.environment.episode_limit, config.total_steps - step)
                for _ in range(limit):
                    action, log_prob, hidden = actor.sample_actions(
                        observations[-1], previous, hidden
                    )
                    transition = env.step(action)
                    observations.append(transition.observations)
                    states.append(env.global_state())
                    actions.append(action)
                    rewards.append(transition.reward)
                    terminals.append(transition.terminated)
                    log_probs.append(log_prob)
                    previous = np.eye(env.n_actions, dtype=np.float32)[action]
                    deliveries += transition.deliveries
                    forwards += transition.forward_attempts
                    blocked += transition.blocked_forward_moves
                    if transition.terminated or transition.truncated:
                        break
                episode = Episode(
                    np.asarray(observations, np.float32),
                    np.asarray(actions, np.int64),
                    np.asarray(rewards, np.float32),
                    np.asarray(terminals, np.float32),
                    np.asarray(states, np.float32),
                )
                with torch.inference_mode():
                    values = critic(torch.from_numpy(episode.states)).numpy()
                adv, ret = generalized_advantage(
                    episode.rewards, values, episode.terminated, config.gamma, config.gae_lambda
                )
                episodes.append(episode)
                logs.append(np.asarray(log_probs, np.float32))
                old_values.append(values[:-1])
                advantages.append(adv)
                returns.append(ret)
                step += len(episode)
                episode_index += 1
                rows.append(
                    dict(
                        step=step,
                        episode=episode_index,
                        episode_seed=seed,
                        stage="standard",
                        length=len(episode),
                        deliveries=deliveries,
                        team_return=float(sum(rewards)),
                        deliveries_per_1000_steps=1000 * deliveries / len(episode),
                        forward_attempts=forwards,
                        blocked_forward_moves=blocked,
                    )
                )
            metrics = learner.update(episodes, logs, old_values, advantages, returns, rng)
            actor.load_state_dict(learner.online.state_dict())
            critic.load_state_dict(learner.critic.state_dict())
            for row in rows:
                append_csv(
                    output / "training.csv",
                    row | metrics | dict(updates=learner.updates, wall_seconds=wall()),
                )
            print(
                f"mappo seed={config.seed} step={step}/{config.total_steps} loss={metrics['loss']:.6f} entropy={metrics['entropy']:.3f}",
                flush=True,
            )
            if step // config.eval_interval > max(last_eval, 0) // config.eval_interval:
                validation()
            if step - last_save >= config.checkpoint_interval:
                save_torch(output / "last.pt", checkpoint())
                last_save = step
        if stop and step < config.total_steps:
            raise KeyboardInterrupt
        if last_eval != step:
            validation()
        save_torch(output / "last.pt", checkpoint())
        save_torch(output / "final.pt", checkpoint(False))
        metadata.update(
            status="completed",
            completed_steps=step,
            episodes=episode_index,
            updates=learner.updates,
            wall_seconds=wall(),
            finished_at=utc_now(),
        )
    except KeyboardInterrupt:
        save_torch(output / "last.pt", checkpoint())
        metadata.update(
            status="interrupted",
            completed_steps=step,
            episodes=episode_index,
            updates=learner.updates,
            finished_at=utc_now(),
        )
    except Exception as error:
        metadata.update(
            status="failed", error=repr(error), completed_steps=step, finished_at=utc_now()
        )
        raise
    finally:
        signal.signal(signal.SIGINT, old_signal)
        env.close()
        write_json(output / "manifest.json", metadata)
    return metadata
