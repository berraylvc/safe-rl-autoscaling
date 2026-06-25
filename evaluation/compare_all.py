"""
Comprehensive comparison: 6 policies × 3 workload patterns = 18 experiments.

Policies: HPA-50%, HPA-70%, HPA-90%, Vanilla PPO, CPO, VPA
Workloads: constant, oscillating, spike
"""

import sys
import os
import csv
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl_env.simulated_env import SimulatedK8sEnv


def run_hpa_baseline(threshold_pct, workload_pattern="mixed", n_steps=200, sla=500.0):
    """Simulate HPA with a given CPU threshold percentage."""
    env = SimulatedK8sEnv(workload_pattern=workload_pattern)
    obs, _ = env.reset()
    cpu_threshold = threshold_pct / 100.0
    results = {"p99": [], "p50": [], "replicas": [], "violations": 0,
               "rewards": [], "resource_cost": 0.0}

    for _ in range(n_steps):
        cpu = obs[1]
        replicas = int(obs[0])

        if cpu > cpu_threshold:
            action = 3  # +1
        elif cpu < cpu_threshold * 0.4 and replicas > 1:
            action = 1  # -1
        else:
            action = 2  # no-op

        obs, reward, terminated, truncated, info = env.step(action)
        results["p99"].append(info["p99_latency"])
        results["p50"].append(info["p50_latency"])
        results["replicas"].append(info["replicas"])
        results["rewards"].append(reward)
        results["resource_cost"] += info.get("resource_cost", info["replicas"])
        if info["constraint_violation"] > 0:
            results["violations"] += 1
        if terminated or truncated:
            obs, _ = env.reset()

    return results


def run_vpa_baseline(workload_pattern="mixed", n_steps=200):
    """Run VPA baseline simulation."""
    sys.path.append(os.path.join(os.path.dirname(os.path.dirname(
        os.path.abspath(__file__))), "agents"))
    from train_vpa_baseline import run_vpa_baseline as _run_vpa
    return _run_vpa(n_steps=n_steps, workload_pattern=workload_pattern)


def run_agent(model_path, workload_pattern="mixed", n_steps=200):
    """Run a trained RL agent."""
    from stable_baselines3 import PPO
    env = SimulatedK8sEnv(workload_pattern=workload_pattern)
    model = PPO.load(model_path)
    obs, _ = env.reset()
    results = {"p99": [], "p50": [], "replicas": [], "violations": 0,
               "rewards": [], "resource_cost": 0.0}

    for _ in range(n_steps):
        action, _ = model.predict(obs, deterministic=True)
        obs, reward, terminated, truncated, info = env.step(action)
        results["p99"].append(info["p99_latency"])
        results["p50"].append(info["p50_latency"])
        results["replicas"].append(info["replicas"])
        results["rewards"].append(reward)
        results["resource_cost"] += info.get("resource_cost", info["replicas"])
        if info["constraint_violation"] > 0:
            results["violations"] += 1
        if terminated or truncated:
            obs, _ = env.reset()

    return results


def summarize(results, n_steps=200):
    """Generate summary dict from results."""
    return {
        "mean_p99": np.mean(results["p99"]),
        "max_p99": np.max(results["p99"]),
        "mean_p50": np.mean(results["p50"]),
        "violations": results["violations"],
        "violation_rate": results["violations"] / n_steps * 100,
        "mean_replicas": np.mean(results["replicas"]),
        "resource_cost": results["resource_cost"],
        "total_reward": np.sum(results["rewards"]),
    }


def print_table(all_results):
    """Print formatted comparison table."""
    header = f"{'Policy':<22} {'Workload':<12} {'MeanP99':>8} {'MaxP99':>8} " \
             f"{'MeanP50':>8} {'Viol':>6} {'Rate':>6} {'Replicas':>9} {'Cost':>8}"
    print("\n" + "=" * len(header))
    print(header)
    print("=" * len(header))

    for (policy, workload), summary in sorted(all_results.items()):
        print(f"{policy:<22} {workload:<12} "
              f"{summary['mean_p99']:>8.1f} {summary['max_p99']:>8.1f} "
              f"{summary['mean_p50']:>8.1f} {summary['violations']:>6d} "
              f"{summary['violation_rate']:>5.1f}% "
              f"{summary['mean_replicas']:>9.2f} "
              f"{summary['resource_cost']:>8.1f}")

    print("=" * len(header))


def save_csv(all_results, path="evaluation/results/comparison_matrix.csv"):
    """Save results to CSV."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["policy", "workload", "mean_p99", "max_p99",
                         "mean_p50", "violations", "violation_rate",
                         "mean_replicas", "resource_cost", "total_reward"])
        for (policy, workload), s in sorted(all_results.items()):
            writer.writerow([policy, workload, f"{s['mean_p99']:.1f}",
                             f"{s['max_p99']:.1f}", f"{s['mean_p50']:.1f}",
                             s['violations'], f"{s['violation_rate']:.1f}",
                             f"{s['mean_replicas']:.2f}",
                             f"{s['resource_cost']:.1f}",
                             f"{s['total_reward']:.1f}"])
    print(f"\nResults saved to {path}")


if __name__ == "__main__":
    N = 200
    workloads = ["constant", "oscillating", "spike"]
    all_results = {}

    print("=" * 60)
    print("  Comprehensive Policy Comparison")
    print("  6 policies × 3 workloads = 18 experiments")
    print("=" * 60)

    for wl in workloads:
        print(f"\n── Workload: {wl} ──")

        # HPA baselines
        for threshold in [50, 70, 90]:
            name = f"HPA-{threshold}%"
            print(f"  Running {name}...")
            r = run_hpa_baseline(threshold, workload_pattern=wl, n_steps=N)
            all_results[(name, wl)] = summarize(r, N)

        # VPA baseline
        print("  Running VPA...")
        r = run_vpa_baseline(workload_pattern=wl, n_steps=N)
        all_results[("VPA", wl)] = summarize(r, N)

        # RL agents (if models exist)
        for model_name, label in [("vanilla_ppo", "Vanilla PPO"),
                                   ("safe_ppo", "Safe PPO"),
                                   ("cpo", "CPO (ours)")]:
            model_path = f"models/{model_name}"
            if os.path.exists(model_path + ".zip"):
                print(f"  Running {label}...")
                r = run_agent(model_path, workload_pattern=wl, n_steps=N)
                all_results[(label, wl)] = summarize(r, N)
            else:
                print(f"  Skipping {label} (model not found)")

    print_table(all_results)
    save_csv(all_results)
