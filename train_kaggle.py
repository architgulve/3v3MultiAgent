"""
train_kaggle.py
---------------
Self-contained training script for the 3v3 Basketball MARL environment.
Designed to run headlessly on Kaggle / Google Colab with GPU support.

Architecture: Independent PPO (IPPO) with a SHARED policy network.
All 6 agents observe and act through the same neural network weights,
which significantly reduces the parameter count and encourages
emergent team play.

Usage (Kaggle cell):
    !pip install pettingzoo gymnasium torch numpy
    !python train_kaggle.py

    # Or import and call:
    from train_kaggle import train
    train(total_episodes=5000, checkpoint_every=500)
"""

import os
import sys
import time
import math
import random
import collections
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.distributions import Categorical

# Detect GPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print(f"[train] Using device: {DEVICE}")

# ---------------------------------------------------------------------------
# Hyperparameters (tuned for Kaggle T4 / P100)
# ---------------------------------------------------------------------------

HP = {
    # Environment
    "num_envs": 8,              # parallel env workers (simulated in Python)
    "max_steps_per_ep": 500,    # must match basketball_env.MAX_STEPS

    # Rollout
    "rollout_steps": 256,       # steps collected before each update
    "num_epochs": 4,            # PPO update epochs per rollout
    "minibatch_size": 512,      # minibatch size for gradient updates

    # PPO
    "clip_eps": 0.2,
    "entropy_coef": 0.03,
    "value_loss_coef": 0.5,
    "max_grad_norm": 0.5,
    "gamma": 0.99,
    "gae_lambda": 0.95,

    # Optimiser
    "lr": 3e-4,
    "lr_decay": True,           # linear decay over training

    # Network
    "hidden_dim": 256,
    "num_layers": 3,

    # Training
    "total_episodes": 10_000,
    "checkpoint_every": 1_000,  # episodes
    "checkpoint_dir": "./checkpoints",
    "log_every": 100,           # episodes
    "seed": 42,
}


# ---------------------------------------------------------------------------
# Neural network: shared actor-critic
# ---------------------------------------------------------------------------

class ActorCritic(nn.Module):
    """
    Shared actor-critic network used by all 6 agents (IPPO with shared weights).

    Input  : observation vector of shape (obs_dim,)
    Output : action logits (n_actions,) + state value (1,)
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden_dim: int, num_layers: int):
        super().__init__()

        # Shared trunk
        layers: List[nn.Module] = [nn.Linear(obs_dim, hidden_dim), nn.Tanh()]
        for _ in range(num_layers - 1):
            layers += [nn.Linear(hidden_dim, hidden_dim), nn.Tanh()]
        self.trunk = nn.Sequential(*layers)

        # Actor head
        self.actor_head = nn.Linear(hidden_dim, n_actions)

        # Critic head
        self.critic_head = nn.Linear(hidden_dim, 1)

        # Orthogonal init (recommended for PPO)
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.orthogonal_(m.weight, gain=math.sqrt(2))
                nn.init.zeros_(m.bias)
        # Policy output gain should be small
        nn.init.orthogonal_(self.actor_head.weight, gain=0.01)
        nn.init.orthogonal_(self.critic_head.weight, gain=1.0)

    def forward(self, x: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        features = self.trunk(x)
        logits = self.actor_head(features)
        value = self.critic_head(features).squeeze(-1)
        return logits, value

    def get_action_and_value(
        self, x: torch.Tensor, action: Optional[torch.Tensor] = None
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        logits, value = self.forward(x)
        dist = Categorical(logits=logits)
        if action is None:
            action = dist.sample()
        log_prob = dist.log_prob(action)
        entropy = dist.entropy()
        return action, log_prob, entropy, value


# ---------------------------------------------------------------------------
# Rollout buffer
# ---------------------------------------------------------------------------

class RolloutBuffer:
    """Stores transitions for all agents across multiple envs."""

    def __init__(self, rollout_steps: int, num_envs: int, num_agents: int, obs_dim: int):
        self.T = rollout_steps
        self.N = num_envs
        self.A = num_agents
        self.obs_dim = obs_dim

        # Shapes: [T, N, A, ...]
        self.obs = np.zeros((self.T, self.N, self.A, obs_dim), dtype=np.float32)
        self.actions = np.zeros((self.T, self.N, self.A), dtype=np.int64)
        self.log_probs = np.zeros((self.T, self.N, self.A), dtype=np.float32)
        self.rewards = np.zeros((self.T, self.N, self.A), dtype=np.float32)
        self.values = np.zeros((self.T, self.N, self.A), dtype=np.float32)
        self.dones = np.zeros((self.T, self.N), dtype=np.float32)  # env-level done

        self.ptr = 0

    def add(
        self,
        obs: np.ndarray,        # [N, A, obs_dim]
        actions: np.ndarray,    # [N, A]
        log_probs: np.ndarray,  # [N, A]
        rewards: np.ndarray,    # [N, A]
        values: np.ndarray,     # [N, A]
        dones: np.ndarray,      # [N]
    ):
        self.obs[self.ptr] = obs
        self.actions[self.ptr] = actions
        self.log_probs[self.ptr] = log_probs
        self.rewards[self.ptr] = rewards
        self.values[self.ptr] = values
        self.dones[self.ptr] = dones
        self.ptr += 1

    def compute_advantages_and_returns(
        self,
        last_values: np.ndarray,  # [N, A]
        gamma: float,
        gae_lambda: float,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """GAE advantage estimation. Returns (advantages, returns)."""
        advantages = np.zeros_like(self.rewards)
        last_gae = np.zeros((self.N, self.A), dtype=np.float32)

        for t in reversed(range(self.T)):
            if t == self.T - 1:
                next_values = last_values
                next_non_terminal = 1.0 - self.dones[t][:, None]
            else:
                next_values = self.values[t + 1]
                next_non_terminal = 1.0 - self.dones[t][:, None]

            delta = (
                self.rewards[t]
                + gamma * next_values * next_non_terminal
                - self.values[t]
            )
            last_gae = delta + gamma * gae_lambda * next_non_terminal * last_gae
            advantages[t] = last_gae

        returns = advantages + self.values
        return advantages, returns

    def get_flat_tensors(
        self, advantages: np.ndarray, returns: np.ndarray, device: torch.device
    ):
        """Flatten [T, N, A, ...] → [T*N*A, ...] tensors."""
        def to_t(x):
            return torch.tensor(x, dtype=torch.float32, device=device)

        n = self.T * self.N * self.A
        obs_t = to_t(self.obs.reshape(n, self.obs_dim))
        actions_t = torch.tensor(self.actions.reshape(n), dtype=torch.long, device=device)
        old_logp_t = to_t(self.log_probs.reshape(n))
        adv_t = to_t(advantages.reshape(n))
        ret_t = to_t(returns.reshape(n))

        # Normalise advantages (across all agent samples)
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        return obs_t, actions_t, old_logp_t, adv_t, ret_t

    def reset(self):
        self.ptr = 0


# ---------------------------------------------------------------------------
# Parallel env wrapper (pure Python, no subprocess)
# ---------------------------------------------------------------------------

class ParallelEnvPool:
    """
    Runs N independent basketball environments in the same process.
    Fast enough for our small observation space.
    """

    def __init__(self, num_envs: int, seed: int = 0):
        from basketball_env import Basketball3v3Env

        self.num_envs = num_envs
        self.envs = [
            Basketball3v3Env(render_mode=None, seed=seed + i)
            for i in range(num_envs)
        ]
        self.possible_agents = self.envs[0].possible_agents
        self.num_agents = len(self.possible_agents)
        self.obs_dim = self.envs[0].observation_space(self.possible_agents[0]).shape[0]
        self.n_actions = self.envs[0].action_space(self.possible_agents[0]).n

        self._obs: List[Optional[Dict]] = [None] * num_envs
        self._episode_rewards = [0.0] * num_envs
        self._episode_lengths = [0] * num_envs

    def reset_all(self) -> np.ndarray:
        """Reset all envs. Returns obs array [N, A, obs_dim]."""
        obs_arr = np.zeros((self.num_envs, self.num_agents, self.obs_dim), dtype=np.float32)
        for i, env in enumerate(self.envs):
            obs_dict, _ = env.reset()
            for j, aid in enumerate(self.possible_agents):
                obs_arr[i, j] = obs_dict[aid]
            self._obs[i] = obs_dict
            self._episode_rewards[i] = 0.0
            self._episode_lengths[i] = 0
        return obs_arr

    def step(
        self, actions: np.ndarray  # [N, A]
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray, List[Dict]]:
        """
        Step all envs.
        Returns obs [N,A,D], rewards [N,A], dones [N], infos [N].
        """
        new_obs = np.zeros((self.num_envs, self.num_agents, self.obs_dim), dtype=np.float32)
        reward_arr = np.zeros((self.num_envs, self.num_agents), dtype=np.float32)
        done_arr = np.zeros(self.num_envs, dtype=np.float32)
        infos = []

        for i, env in enumerate(self.envs):
            action_dict = {
                aid: int(actions[i, j])
                for j, aid in enumerate(self.possible_agents)
            }
            obs_dict, rew_dict, term_dict, trunc_dict, info_dict = env.step(action_dict)

            for j, aid in enumerate(self.possible_agents):
                new_obs[i, j] = obs_dict.get(aid, np.zeros(self.obs_dim, dtype=np.float32))
                reward_arr[i, j] = rew_dict.get(aid, 0.0)

            done = any(term_dict.values()) or any(trunc_dict.values())
            done_arr[i] = float(done)
            self._episode_rewards[i] += reward_arr[i].sum()
            self._episode_lengths[i] += 1

            if done:
                infos.append({
                    "episode_reward": self._episode_rewards[i],
                    "episode_length": self._episode_lengths[i],
                    "score": env.score,
                })
                obs_dict, _ = env.reset()
                for j, aid in enumerate(self.possible_agents):
                    new_obs[i, j] = obs_dict[aid]
                self._episode_rewards[i] = 0.0
                self._episode_lengths[i] = 0
            else:
                infos.append({})

        return new_obs, reward_arr, done_arr, infos


# ---------------------------------------------------------------------------
# PPO update
# ---------------------------------------------------------------------------

def ppo_update(
    policy: ActorCritic,
    optimizer: optim.Optimizer,
    buffer: RolloutBuffer,
    last_values: np.ndarray,
    hp: Dict,
    device: torch.device,
) -> Dict[str, float]:
    """Run PPO update from the collected rollout. Returns loss dict."""

    advantages, returns = buffer.compute_advantages_and_returns(
        last_values, hp["gamma"], hp["gae_lambda"]
    )

    obs_t, act_t, old_logp_t, adv_t, ret_t = buffer.get_flat_tensors(
        advantages, returns, device
    )

    total_samples = obs_t.shape[0]
    mb_size = hp["minibatch_size"]

    loss_log = collections.defaultdict(list)

    for _ in range(hp["num_epochs"]):
        perm = torch.randperm(total_samples, device=device)
        for start in range(0, total_samples, mb_size):
            idx = perm[start: start + mb_size]
            mb_obs = obs_t[idx]
            mb_act = act_t[idx]
            mb_old_logp = old_logp_t[idx]
            mb_adv = adv_t[idx]
            mb_ret = ret_t[idx]

            _, new_logp, entropy, new_val = policy.get_action_and_value(mb_obs, mb_act)

            # Policy loss (clipped)
            ratio = torch.exp(new_logp - mb_old_logp)
            pg_loss1 = -mb_adv * ratio
            pg_loss2 = -mb_adv * torch.clamp(ratio, 1.0 - hp["clip_eps"], 1.0 + hp["clip_eps"])
            pg_loss = torch.max(pg_loss1, pg_loss2).mean()

            # Value loss (clipped)
            v_loss = 0.5 * F.mse_loss(new_val, mb_ret)

            # Entropy bonus
            entropy_loss = -entropy.mean()

            loss = (
                pg_loss
                + hp["value_loss_coef"] * v_loss
                + hp["entropy_coef"] * entropy_loss
            )

            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(policy.parameters(), hp["max_grad_norm"])
            optimizer.step()

            loss_log["pg"].append(pg_loss.item())
            loss_log["vf"].append(v_loss.item())
            loss_log["ent"].append(-entropy_loss.item())
            loss_log["total"].append(loss.item())

    return {k: float(np.mean(v)) for k, v in loss_log.items()}


# ---------------------------------------------------------------------------
# Main training loop
# ---------------------------------------------------------------------------

def train(hp: Dict = HP, resume_from: Optional[str] = None):
    """
    Main IPPO training loop.

    Parameters
    ----------
    hp : dict
        Hyperparameter dict.
    resume_from : str or None
        Path to a checkpoint .pt file to resume from.
    """
    torch.manual_seed(hp["seed"])
    np.random.seed(hp["seed"])
    random.seed(hp["seed"])

    os.makedirs(hp["checkpoint_dir"], exist_ok=True)

    # --- Environment pool ---
    print(f"[train] Spawning {hp['num_envs']} parallel environments...")
    env_pool = ParallelEnvPool(num_envs=hp["num_envs"], seed=hp["seed"])
    obs_dim = env_pool.obs_dim
    n_actions = env_pool.n_actions
    num_agents = env_pool.num_agents
    print(f"[train] obs_dim={obs_dim}, n_actions={n_actions}, agents={num_agents}")

    # --- Policy ---
    policy = ActorCritic(
        obs_dim=obs_dim,
        n_actions=n_actions,
        hidden_dim=hp["hidden_dim"],
        num_layers=hp["num_layers"],
    ).to(DEVICE)

    optimizer = optim.Adam(policy.parameters(), lr=hp["lr"], eps=1e-5)

    total_params = sum(p.numel() for p in policy.parameters())
    print(f"[train] Policy parameters: {total_params:,}")

    start_episode = 0
    if resume_from:
        ckpt = torch.load(resume_from, map_location=DEVICE)
        policy.load_state_dict(ckpt["policy"])
        optimizer.load_state_dict(ckpt["optimizer"])
        start_episode = ckpt.get("episode", 0)
        print(f"[train] Resumed from {resume_from} (episode {start_episode})")

    # --- Rollout buffer ---
    buffer = RolloutBuffer(
        rollout_steps=hp["rollout_steps"],
        num_envs=hp["num_envs"],
        num_agents=num_agents,
        obs_dim=obs_dim,
    )

    # --- Metrics tracking ---
    episode_rewards = collections.deque(maxlen=100)
    episode_lengths = collections.deque(maxlen=100)
    wins_a = collections.deque(maxlen=100)
    wins_b = collections.deque(maxlen=100)

    # --- Initial reset ---
    current_obs = env_pool.reset_all()  # [N, A, obs_dim]
    total_steps = 0
    episodes_done = start_episode

    total_updates = hp["total_episodes"]   # number of rollouts to do
    print(f"[train] Starting training for {total_updates} episodes...\n")

    t_start = time.time()

    # We track "episodes" loosely by counting env resets
    update_count = 0

    while episodes_done < start_episode + hp["total_episodes"]:
        # LR schedule
        if hp["lr_decay"]:
            progress = episodes_done / (start_episode + hp["total_episodes"])
            lr_now = hp["lr"] * (1.0 - progress)
            for pg in optimizer.param_groups:
                pg["lr"] = max(lr_now, 1e-6)

        # --- Collect rollout ---
        buffer.reset()
        policy.eval()

        for step in range(hp["rollout_steps"]):
            obs_tensor = torch.tensor(
                current_obs.reshape(-1, obs_dim), dtype=torch.float32, device=DEVICE
            )  # [N*A, obs_dim]

            with torch.no_grad():
                actions_t, log_probs_t, _, values_t = policy.get_action_and_value(obs_tensor)

            actions_np = actions_t.cpu().numpy().reshape(hp["num_envs"], num_agents)
            log_probs_np = log_probs_t.cpu().numpy().reshape(hp["num_envs"], num_agents)
            values_np = values_t.cpu().numpy().reshape(hp["num_envs"], num_agents)

            new_obs, rewards_np, dones_np, infos = env_pool.step(actions_np)

            buffer.add(current_obs, actions_np, log_probs_np, rewards_np, values_np, dones_np)
            current_obs = new_obs
            total_steps += hp["num_envs"]

            # Collect episode stats
            for info in infos:
                if "episode_reward" in info:
                    episode_rewards.append(info["episode_reward"])
                    episode_lengths.append(info["episode_length"])
                    score = info.get("score", [0, 0])
                    wins_a.append(1 if score[0] > score[1] else 0)
                    wins_b.append(1 if score[1] > score[0] else 0)
                    episodes_done += 1

        # --- Bootstrap last values ---
        obs_tensor = torch.tensor(
            current_obs.reshape(-1, obs_dim), dtype=torch.float32, device=DEVICE
        )
        with torch.no_grad():
            _, _, _, last_values_t = policy.get_action_and_value(obs_tensor)
        last_values = last_values_t.cpu().numpy().reshape(hp["num_envs"], num_agents)

        # --- PPO update ---
        policy.train()
        loss_dict = ppo_update(policy, optimizer, buffer, last_values, hp, DEVICE)
        update_count += 1

        # --- Logging ---
        if episodes_done % hp["log_every"] < hp["num_envs"] or update_count == 1:
            elapsed = time.time() - t_start
            fps = total_steps / max(elapsed, 1)
            mean_rew = np.mean(episode_rewards) if episode_rewards else 0.0
            mean_len = np.mean(episode_lengths) if episode_lengths else 0.0
            win_rate_a = np.mean(wins_a) if wins_a else 0.0

            print(
                f"Ep {episodes_done:6d}/{start_episode + hp['total_episodes']} | "
                f"Steps {total_steps:8d} | "
                f"FPS {fps:6.0f} | "
                f"Rew {mean_rew:7.2f} | "
                f"Len {mean_len:5.0f} | "
                f"WinA {win_rate_a:.2f} | "
                f"PG {loss_dict['pg']:6.4f} | "
                f"VF {loss_dict['vf']:6.4f} | "
                f"Ent {loss_dict['ent']:5.3f}"
            )

        # --- Checkpointing ---
        if episodes_done > 0 and (episodes_done % hp["checkpoint_every"]) < hp["num_envs"]:
            ckpt_path = os.path.join(
                hp["checkpoint_dir"], f"policy_ep{episodes_done:06d}.pt"
            )
            torch.save(
                {
                    "episode": episodes_done,
                    "policy": policy.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "hp": hp,
                    "obs_dim": obs_dim,
                    "n_actions": n_actions,
                },
                ckpt_path,
            )
            print(f"  [ckpt] Saved → {ckpt_path}")

    # Final checkpoint
    final_path = os.path.join(hp["checkpoint_dir"], "policy_final.pt")
    torch.save(
        {
            "episode": episodes_done,
            "policy": policy.state_dict(),
            "optimizer": optimizer.state_dict(),
            "hp": hp,
            "obs_dim": obs_dim,
            "n_actions": n_actions,
        },
        final_path,
    )
    print(f"\n[train] Done! Final checkpoint → {final_path}")
    print(f"[train] Total steps: {total_steps:,} | Elapsed: {time.time()-t_start:.1f}s")

    return policy


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Train 3v3 Basketball MARL (IPPO)")
    parser.add_argument("--episodes", type=int, default=HP["total_episodes"],
                        help="Total training episodes")
    parser.add_argument("--envs", type=int, default=HP["num_envs"],
                        help="Number of parallel environments")
    parser.add_argument("--lr", type=float, default=HP["lr"],
                        help="Learning rate")
    parser.add_argument("--resume", type=str, default=None,
                        help="Path to checkpoint to resume from")
    parser.add_argument("--checkpoint-dir", type=str, default=HP["checkpoint_dir"],
                        help="Directory for saving checkpoints")
    args = parser.parse_args()

    hp = dict(HP)
    hp["total_episodes"] = args.episodes
    hp["num_envs"] = args.envs
    hp["lr"] = args.lr
    hp["checkpoint_dir"] = args.checkpoint_dir

    train(hp=hp, resume_from=args.resume)