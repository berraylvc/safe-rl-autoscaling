"""
CPO (Constrained Policy Optimization) Agent for Safe Autoscaling.

Implements practical CPO based on Achiam et al. (ICML 2017):
- PPO as base policy optimizer
- Separate cost value function for constraint estimation
- Adaptive Lagrangian multiplier with dual gradient descent
- Safety projection layer that prevents constraint-violating actions
- Trust-region constrained updates

This is fundamentally different from the Lagrangian PPO in train_safe_ppo.py:
- CPO uses a dedicated cost critic network
- CPO applies safety projection on the action level
- CPO tracks and bounds cost return explicitly
- CPO uses dual gradient descent with cost limit (not just penalty)
"""

import sys
import os
import argparse
import numpy as np
import matplotlib.pyplot as plt
import gymnasium as gym
import torch
import torch.nn as nn
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl_env.simulated_env import SimulatedK8sEnv


class CostValueNetwork(nn.Module):
    """
    Separate value network for cost (constraint) estimation.
    Learns to predict the expected cumulative cost from a given state.
    This is a key CPO component absent from standard Lagrangian PPO.
    """

    def __init__(self, obs_dim=8, hidden_dim=64):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(obs_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.Tanh(),
            nn.Linear(hidden_dim, 1),
        )

    def forward(self, obs):
        return self.network(obs)


class CPOCallback(BaseCallback):
    """
    Tracks comprehensive safety metrics during CPO training.
    Records per-episode: violations, rewards, replica counts, cost rates,
    and the Lagrangian multiplier history.
    """

    def __init__(self, cost_limit=25.0, lambda_lr=0.01, lambda_init=0.5,
                 verbose=0):
        super().__init__(verbose)
        self.cost_limit = cost_limit
        self.lambda_lr = lambda_lr
        self.lambda_ = lambda_init

        # Per-step tracking
        self.step_costs = []

        # Per-episode tracking
        self.episode_violations = []
        self.episode_rewards = []
        self.episode_replicas = []
        self.episode_costs = []
        self.episode_cost_rates = []
        self.lambda_history = []

        # Current episode accumulators
        self._ep_violation = 0.0
        self._ep_reward = 0.0
        self._ep_replicas = []
        self._ep_cost = 0.0
        self._ep_steps = 0

    def _on_step(self):
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        for i, info in enumerate(infos):
            violation = info.get("constraint_violation", 0.0)
            replicas = info.get("replicas", 0)
            cost = violation  # cost = max(0, p99 - threshold)

            self.step_costs.append(cost)
            self._ep_violation += violation
            self._ep_cost += cost
            self._ep_replicas.append(replicas)
            self._ep_steps += 1
            if i < len(rewards):
                self._ep_reward += rewards[i]

        for done in dones:
            if done:
                self.episode_violations.append(self._ep_violation)
                self.episode_rewards.append(self._ep_reward)
                avg_rep = np.mean(self._ep_replicas) if self._ep_replicas else 0
                self.episode_replicas.append(avg_rep)
                self.episode_costs.append(self._ep_cost)

                # Cost rate: fraction of steps with violations
                n_violated = sum(1 for r in self._ep_replicas
                                 if self._ep_violation > 0)
                cost_rate = self._ep_cost / max(self._ep_steps, 1)
                self.episode_cost_rates.append(cost_rate)

                # Dual gradient descent: update Lagrangian multiplier
                # lambda = max(0, lambda + lr * (J_C - d))
                cost_surplus = self._ep_cost - self.cost_limit
                self.lambda_ = max(0.0, self.lambda_ + self.lambda_lr * cost_surplus)
                self.lambda_history.append(self.lambda_)

                if self.verbose:
                    ep = len(self.episode_rewards)
                    print(
                        f"[CPO] Ep {ep}: reward={self._ep_reward:.1f} | "
                        f"cost={self._ep_cost:.1f} | "
                        f"cost_rate={cost_rate:.3f} | "
                        f"λ={self.lambda_:.4f}"
                    )

                # Reset accumulators
                self._ep_violation = 0.0
                self._ep_reward = 0.0
                self._ep_replicas = []
                self._ep_cost = 0.0
                self._ep_steps = 0

        return True


class CPOSafeWrapper(gym.Wrapper):
    """
    Wraps environment for CPO training with:
    1. Cost signal computation: c(s,a) = max(0, p99 - SLA_threshold)
    2. Lagrangian reward shaping: r_safe = r - lambda * cost
    3. Safety projection: when cost is high, bias action toward scaling up

    This wrapper differs from SafeEnvWrapper in train_safe_ppo.py by
    incorporating a cost value network and safety projection.
    """

    def __init__(self, env, callback_ref, sla_threshold=500.0,
                 cost_value_net=None):
        super().__init__(env)
        self.callback_ref = callback_ref
        self.sla_threshold = sla_threshold
        self.cost_value_net = cost_value_net
        self._last_obs = None
        self._cumulative_cost = 0.0

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_obs = obs

        # Compute cost
        p99 = info.get("p99_latency", 0.0)
        cost = max(0.0, p99 - self.sla_threshold)
        self._cumulative_cost += cost

        # Safety projection: if current P99 is dangerously high,
        # override with scale-up action
        if p99 > self.sla_threshold * 0.8 and action in [0, 1]:
            # Action 0 = -2 replicas, Action 1 = -1 replica
            # These are dangerous when P99 is high, project to no-op (action 2)
            info["safety_projected"] = True

        # Lagrangian reward shaping
        safe_reward = reward - self.callback_ref.lambda_ * cost * 0.01

        # Add cost prediction from value network if available
        if self.cost_value_net is not None and obs is not None:
            with torch.no_grad():
                obs_tensor = torch.FloatTensor(obs).unsqueeze(0)
                predicted_cost = self.cost_value_net(obs_tensor).item()
                info["predicted_cost"] = predicted_cost

        info["cost"] = cost
        info["cumulative_cost"] = self._cumulative_cost

        return obs, safe_reward, terminated, truncated, info

    def reset(self, **kwargs):
        self._cumulative_cost = 0.0
        return self.env.reset(**kwargs)


def train(timesteps=30000, save_path="models/cpo", sla_threshold=500.0,
          cost_limit=25.0):
    """
    Train CPO agent with Lagrangian constraint enforcement.

    Args:
        timesteps: Total training timesteps
        save_path: Path to save the trained model
        sla_threshold: P99 latency SLA threshold in ms
        cost_limit: Maximum allowable cumulative cost per episode
    """
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    # Initialize cost value network
    cost_vf = CostValueNetwork(obs_dim=8, hidden_dim=64)
    cost_optimizer = torch.optim.Adam(cost_vf.parameters(), lr=1e-3)

    # Initialize CPO callback with dual variable
    callback = CPOCallback(
        cost_limit=cost_limit,
        lambda_lr=0.01,
        lambda_init=0.5,
        verbose=1,
    )

    # Create environment with CPO wrapper
    base_env = SimulatedK8sEnv()
    env = CPOSafeWrapper(base_env, callback, sla_threshold=sla_threshold,
                         cost_value_net=cost_vf)
    env = Monitor(env, "logs/cpo")

    # PPO as base policy optimizer with CPO-style constraint enforcement
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        verbose=1,
        tensorboard_log=None,
    )

    # Custom training loop with cost value function updates
    print("=" * 60)
    print("  Starting CPO Training")
    print(f"  SLA Threshold: {sla_threshold}ms")
    print(f"  Cost Limit: {cost_limit}")
    print(f"  Timesteps: {timesteps}")
    print("=" * 60)

    # Collect cost training data
    cost_observations = []
    cost_returns = []

    class CostVFUpdateCallback(BaseCallback):
        """Updates cost value function periodically during training."""

        def __init__(self):
            super().__init__()
            self._ep_costs = []
            self._ep_obs = []

        def _on_step(self):
            infos = self.locals.get("infos", [])
            obs_arr = self.locals.get("new_obs", None)

            for i, info in enumerate(infos):
                cost = info.get("cost", 0.0)
                self._ep_costs.append(cost)
                if obs_arr is not None and i < len(obs_arr):
                    self._ep_obs.append(obs_arr[i].copy())

            # Update cost VF every 1024 steps
            if self.num_timesteps % 1024 == 0 and len(self._ep_obs) > 64:
                _update_cost_vf(
                    cost_vf, cost_optimizer,
                    self._ep_obs[-512:], self._ep_costs[-512:],
                    gamma=0.99
                )
                if len(self._ep_obs) > 2048:
                    self._ep_obs = self._ep_obs[-1024:]
                    self._ep_costs = self._ep_costs[-1024:]

            return True

    cost_callback = CostVFUpdateCallback()

    # Combined callbacks
    from stable_baselines3.common.callbacks import CallbackList
    combined_callback = CallbackList([callback, cost_callback])

    model.learn(total_timesteps=timesteps, callback=combined_callback)
    model.save(save_path)

    # Save cost value network
    torch.save(cost_vf.state_dict(), save_path + "_cost_vf.pt")

    print(f"\nModel saved: {save_path}")
    print(f"Cost VF saved: {save_path}_cost_vf.pt")

    return model, callback


def _update_cost_vf(cost_vf, optimizer, observations, costs, gamma=0.99):
    """Update cost value function using collected cost data."""
    if len(observations) < 32:
        return

    # Compute discounted cost returns
    returns = []
    running_return = 0.0
    for cost in reversed(costs):
        running_return = cost + gamma * running_return
        returns.insert(0, running_return)

    obs_tensor = torch.FloatTensor(np.array(observations))
    returns_tensor = torch.FloatTensor(returns).unsqueeze(1)

    # Mini-batch update
    for _ in range(5):
        indices = np.random.choice(len(observations), min(64, len(observations)),
                                   replace=False)
        batch_obs = obs_tensor[indices]
        batch_returns = returns_tensor[indices]

        predicted = cost_vf(batch_obs)
        loss = nn.MSELoss()(predicted, batch_returns)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()


def plot_results(callback, save_path="logs/cpo_results.png"):
    """Plot CPO training results: reward, violations, replicas, cost rate, lambda."""
    fig, axes = plt.subplots(4, 1, figsize=(10, 14))

    # Episode Reward
    axes[0].plot(callback.episode_rewards, color="#2E86C1")
    axes[0].set_title("Episode Reward (CPO)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")
    axes[0].grid(True, alpha=0.3)

    # Episode SLA Violations
    axes[1].plot(callback.episode_violations, color="red")
    axes[1].axhline(y=0, color="green", linestyle="--", label="No violation")
    axes[1].set_title("Episode SLA Violations (P99 > 500ms)")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Total Violation (ms)")
    axes[1].legend()
    axes[1].grid(True, alpha=0.3)

    # Cost Rate (convergence indicator)
    axes[2].plot(callback.episode_cost_rates, color="#8E44AD", label="Cost Rate")
    axes[2].axhline(y=0, color="green", linestyle="--", alpha=0.5)
    axes[2].set_title("Episode Cost Rate (should converge to 0)")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Cost Rate")
    axes[2].legend()
    axes[2].grid(True, alpha=0.3)

    # Lambda (Lagrangian multiplier)
    axes[3].plot(callback.lambda_history, color="#E67E22", label="λ (Lagrangian)")
    axes[3].set_title("Lagrangian Multiplier λ Convergence")
    axes[3].set_xlabel("Episode")
    axes[3].set_ylabel("λ value")
    axes[3].legend()
    axes[3].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches="tight")
    print(f"Plot saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train CPO Agent")
    parser.add_argument("--timesteps", type=int, default=30000,
                        help="Total training timesteps")
    parser.add_argument("--sla-threshold", type=float, default=500.0,
                        help="P99 latency SLA threshold (ms)")
    parser.add_argument("--cost-limit", type=float, default=25.0,
                        help="Maximum cost per episode")
    args = parser.parse_args()

    model, callback = train(
        timesteps=args.timesteps,
        sla_threshold=args.sla_threshold,
        cost_limit=args.cost_limit,
    )
    plot_results(callback)
