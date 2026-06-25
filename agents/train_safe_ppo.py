"""
Safe PPO Agent with Lagrangian Relaxation for Kubernetes Autoscaling.

This implements Lagrangian relaxation on top of PPO, where an adaptive
multiplier lambda grows when SLA violations occur, penalizing the agent
into learning safe behavior. This is different from CPO (train_cpo.py)
which uses a dedicated cost value function and safety projection.

Reference: Tessler et al., "Reward Constrained Policy Optimization," ICLR 2019
"""

import sys
import os
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from stable_baselines3 import PPO
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.callbacks import BaseCallback

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl_env.simulated_env import SimulatedK8sEnv


class LagrangianSafeCallback(BaseCallback):
    """
    Lagrangian multiplier for SLA constraint enforcement.
    If P99 > threshold, lambda is increased each step,
    which grows the penalty in subsequent episodes.
    """

    def __init__(self, constraint_threshold=500.0, lambda_lr=0.005,
                 lambda_init=1.0, verbose=0):
        super().__init__(verbose)
        self.threshold = constraint_threshold
        self.lambda_lr = lambda_lr
        self.lambda_ = lambda_init
        self.violations = []
        self.episode_violations = []
        self.episode_rewards = []
        self.episode_replicas = []
        self._current_ep_violation = 0
        self._current_ep_reward = 0
        self._current_ep_replicas = []
        self._ep_count = 0

    def _on_step(self):
        infos = self.locals.get("infos", [])
        rewards = self.locals.get("rewards", [])

        for i, info in enumerate(infos):
            violation = info.get("constraint_violation", 0)
            replicas = info.get("replicas", 0)
            self.violations.append(violation)
            self._current_ep_violation += violation
            self._current_ep_replicas.append(replicas)
            if i < len(rewards):
                self._current_ep_reward += rewards[i]

        dones = self.locals.get("dones", [])
        for done in dones:
            if done:
                self.episode_violations.append(self._current_ep_violation)
                self.episode_rewards.append(self._current_ep_reward)
                avg_replicas = np.mean(self._current_ep_replicas) if self._current_ep_replicas else 0
                self.episode_replicas.append(avg_replicas)
                self._current_ep_violation = 0
                self._current_ep_reward = 0
                self._current_ep_replicas = []
                self._ep_count += 1

        # Update lambda every 200 steps
        if len(self.violations) % 200 == 0 and len(self.violations) > 0:
            recent = self.violations[-200:]
            mean_v = np.mean(recent)
            self.lambda_ = max(0.1, self.lambda_ + self.lambda_lr * mean_v)
            if self.verbose:
                print(f"[Safe PPO] Lambda: {self.lambda_:.3f} | Mean violation: {mean_v:.1f}ms")

        return True


class SafeEnvWrapper(gym.Wrapper):
    """Applies Lagrangian penalty to rewards based on constraint violations."""

    def __init__(self, env, callback_ref):
        super().__init__(env)
        self.callback_ref = callback_ref

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)
        violation = info.get("constraint_violation", 0)
        safe_reward = reward - self.callback_ref.lambda_ * violation * 0.01
        return obs, safe_reward, terminated, truncated, info


def train(timesteps=30000, save_path="models/safe_ppo"):
    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)

    callback = LagrangianSafeCallback(
        constraint_threshold=500.0,
        lambda_lr=0.005,
        lambda_init=1.0,
        verbose=1,
    )

    base_env = SimulatedK8sEnv()
    env = SafeEnvWrapper(base_env, callback)
    env = Monitor(env, "logs/safe_ppo")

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

    print("Starting Safe PPO (Lagrangian) training...")
    model.learn(total_timesteps=timesteps, callback=callback)
    model.save(save_path)
    print(f"Model saved: {save_path}")

    return model, callback


def plot_results(callback, save_path="logs/safe_ppo_results.png"):
    fig, axes = plt.subplots(3, 1, figsize=(10, 10))

    axes[0].plot(callback.episode_rewards)
    axes[0].set_title("Episode Reward")
    axes[0].set_xlabel("Episode")
    axes[0].set_ylabel("Reward")
    axes[0].grid(True)

    axes[1].plot(callback.episode_violations, color="red")
    axes[1].axhline(y=0, color="green", linestyle="--", label="No violation")
    axes[1].set_title("Episode SLA Violations (P99 > 500ms total ms)")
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
    plt.savefig(save_path)
    print(f"Plot saved: {save_path}")
    plt.close()


if __name__ == "__main__":
    model, callback = train(timesteps=30000)
    plot_results(callback)
