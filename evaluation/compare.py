"""
Basic 3-policy comparison: HPA vs Vanilla PPO vs Safe PPO/CPO.
This is the original compare.py updated to work with new env and agents.
"""

import sys
import os
import numpy as np
import matplotlib.pyplot as plt
from stable_baselines3 import PPO

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl_env.simulated_env import SimulatedK8sEnv


def evaluate(model_or_policy, env, n_steps=200, is_hpa=False, hpa_threshold=0.5):
    """Run evaluation and collect metrics."""
    obs, _ = env.reset()
    p99_list, replicas_list, violations = [], [], 0

    for _ in range(n_steps):
        if is_hpa:
            cpu = obs[1]
            if cpu > hpa_threshold:
                action = 3
            elif cpu < hpa_threshold * 0.4 and obs[0] > 1:
                action = 1
            else:
                action = 2
        else:
            action, _ = model_or_policy.predict(obs, deterministic=True)

        obs, reward, terminated, truncated, info = env.step(action)
        p99_list.append(info["p99_latency"])
        replicas_list.append(info["replicas"])
        if info["constraint_violation"] > 0:
            violations += 1
        if terminated or truncated:
            obs, _ = env.reset()

    return {
        "p99_mean": np.mean(p99_list),
        "p99_max": np.max(p99_list),
        "p99_list": p99_list,
        "replicas_mean": np.mean(replicas_list),
        "replicas_list": replicas_list,
        "violations": violations,
        "violation_rate": violations / n_steps * 100,
    }


def compare_three():
    """Compare HPA, Vanilla PPO, and Safe PPO/CPO."""
    results = {}

    # HPA baseline (70%)
    print("Running HPA-70% baseline...")
    env = SimulatedK8sEnv()
    results["HPA-70%"] = evaluate(None, env, is_hpa=True, hpa_threshold=0.7)

    # Vanilla PPO
    if os.path.exists("models/vanilla_ppo.zip"):
        print("Running Vanilla PPO...")
        env = SimulatedK8sEnv()
        model = PPO.load("models/vanilla_ppo")
        results["Vanilla PPO"] = evaluate(model, env)
    else:
        print("Vanilla PPO model not found, skipping")

    # CPO or Safe PPO
    for name, path in [("CPO", "models/cpo"), ("Safe PPO", "models/safe_ppo")]:
        if os.path.exists(path + ".zip"):
            print(f"Running {name}...")
            env = SimulatedK8sEnv()
            model = PPO.load(path)
            results[name] = evaluate(model, env)
            break  # Use first available
    else:
        print("No safe agent model found, skipping")

    # Print table
    print(f"\n{'Policy':<18} {'Mean P99':>10} {'Max P99':>10} {'Violations':>12} "
          f"{'Rate':>8} {'Replicas':>10}")
    print("=" * 70)
    for name, r in results.items():
        print(f"{name:<18} {r['p99_mean']:>10.1f} {r['p99_max']:>10.1f} "
              f"{r['violations']:>12d} {r['violation_rate']:>7.1f}% "
              f"{r['replicas_mean']:>10.2f}")

    # Plot
    if len(results) >= 2:
        fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(12, 8), sharex=True)
        colors = {"HPA-70%": "#2E86C1", "Vanilla PPO": "#E74C3C",
                  "Safe PPO": "#F39C12", "CPO": "#27AE60"}

        for name, r in results.items():
            ax1.plot(r["p99_list"], label=name, color=colors.get(name, "gray"),
                     linewidth=1.5, alpha=0.8)
            ax2.plot(r["replicas_list"], label=name, color=colors.get(name, "gray"),
                     linewidth=1.5, alpha=0.8)

        ax1.axhline(y=500, color="red", linestyle="--", alpha=0.5,
                     label="SLA Threshold")
        ax1.set_ylabel("P99 Latency (ms)")
        ax1.set_title("Policy Comparison: P99 Latency")
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        ax2.set_xlabel("Timestep")
        ax2.set_ylabel("Replicas")
        ax2.set_title("Policy Comparison: Replica Count")
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig("logs/comparison_results.png", dpi=150)
        print("\nPlot saved: logs/comparison_results.png")
        plt.close()


if __name__ == "__main__":
    os.makedirs("logs", exist_ok=True)
    compare_three()
