"""
Vanilla (Unconstrained) PPO Agent for Kubernetes Autoscaling.

This serves as the baseline RL agent without any safety constraints.
It maximizes reward (throughput - cost - SLA penalty) but has no
explicit mechanism to prevent constraint violations during exploration.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl_env.simulated_env import SimulatedK8sEnv


class TrainingMetricsCallback(BaseCallback):
    """Records per-episode training metrics for vanilla PPO."""

    def __init__(self, verbose=0):
        super().__init__(verbose)
        self.episode_rewards = []
        self.episode_violations = []
        self.episode_replicas = []
        self._ep_reward = 0.0
        self._ep_violation = 0.0
        self._ep_replicas = []

    def _on_step(self):
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])
        dones = self.locals.get("dones", [])

        for i, info in enumerate(infos):
            self._ep_violation += info.get("constraint_violation", 0)
            self._ep_replicas.append(info.get("replicas", 0))
            if i < len(rewards):
                self._ep_reward += rewards[i]

        for done in dones:
            if done:
                self.episode_rewards.append(self._ep_reward)
                self.episode_violations.append(self._ep_violation)
                avg_rep = np.mean(self._ep_replicas) if self._ep_replicas else 0
                self.episode_replicas.append(avg_rep)
                self._ep_reward = 0.0
                self._ep_violation = 0.0
                self._ep_replicas = []

        return True


def train(timesteps=30000, save_path="models/vanilla_ppo"):
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    callback = TrainingMetricsCallback(verbose=0)
    env = SimulatedK8sEnv()
    env = Monitor(env, "logs/vanilla_ppo")

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=512,
        batch_size=64,
        n_epochs=10,
        gamma=0.99,
        verbose=1,
        tensorboard_log=None,
    )

    print("Starting Vanilla PPO training (unconstrained)...")
    model.learn(total_timesteps=timesteps, callback=callback)
    model.save(save_path)
    print(f"Model saved: {save_path}")

    return model, callback


def plot_results(callback, save_path="logs/vanilla_ppo_results.png"):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))

    axes[0].plot(callback.episode_rewards, color="#2E86C1")
    axes[0].set_title("Episode Reward (Vanilla PPO)")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")
    axes[0].grid(True)

    axes[1].plot(callback.episode_violations, color="red")
    axes[1].axhline(y=0, color="green", linestyle="--", label="No violation")
    axes[1].set_title("Episode SLA Violations")
    axes[1].set_xlabel("Episode")
    axes[1].set_ylabel("Total Violation (ms)")
    axes[1].legend()
    axes[1].grid(True)

    axes[2].plot(callback.episode_replicas, color="orange")
    axes[2].set_title("Average Replica Count")
    axes[2].set_xlabel("Episode")
    axes[2].set_ylabel("Replicas")
    axes[2].grid(True)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    print(f"Plot saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    model, callback = train(timesteps=30000)
    plot_results(callback)
