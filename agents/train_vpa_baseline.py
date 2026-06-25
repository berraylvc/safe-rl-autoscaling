"""
VPA (Vertical Pod Autoscaler) Baseline for comparison.

Simulates vertical scaling behavior: instead of changing replica count,
adjusts resource allocation per pod. Maps VPA resource recommendations
to equivalent capacity changes in the SimulatedK8sEnv.

This provides a fair comparison point for the HPA and RL-based approaches.
"""

import sys
import os
import numpy as np

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl_env.simulated_env import SimulatedK8sEnv


def run_vpa_baseline(n_steps=200, sla_threshold=500.0, workload_pattern="mixed"):
    """
    Simulate VPA behavior using the SimulatedK8sEnv.

    VPA strategy: Instead of scaling replicas, it adjusts resource limits.
    We model this by keeping replica count relatively stable but adjusting
    the effective service rate per replica based on CPU utilization.

    VPA Recommender logic (simplified):
    - If CPU > 80%: recommend higher CPU limit → scale up 1 replica as proxy
    - If CPU < 20%: recommend lower CPU limit → scale down 1 replica as proxy
    - Otherwise: maintain current resources
    - VPA has a longer stabilization window than HPA (5 min default)
    """
    env = SimulatedK8sEnv(workload_pattern=workload_pattern)
    obs, _ = env.reset()
    results = {
        "p99": [], "p50": [], "replicas": [],
        "violations": 0, "rewards": [], "resource_cost": 0.0,
    }

    stabilization_counter = 0
    stabilization_window = 15  # steps (simulating ~5 min with 20s steps)

    for step in range(n_steps):
        cpu = obs[1]
        replicas = int(obs[0])

        # VPA recommender: conservative vertical scaling
        if stabilization_counter > 0:
            action = 2  # no-op during stabilization
            stabilization_counter -= 1
        elif cpu > 0.8:
            # VPA would increase CPU limit; we proxy this as +1 replica
            action = 3  # +1
            stabilization_counter = stabilization_window
        elif cpu < 0.2 and replicas > 1:
            # VPA would decrease CPU limit; proxy as -1 replica
            action = 1  # -1
            stabilization_counter = stabilization_window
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


if __name__ == "__main__":
    for pattern in ["constant", "oscillating", "spike"]:
        results = run_vpa_baseline(workload_pattern=pattern)
        n = len(results["p99"])
        print(f"\nVPA Baseline ({pattern}):")
        print(f"  Mean P99: {np.mean(results['p99']):.1f}ms")
        print(f"  Max P99:  {np.max(results['p99']):.1f}ms")
        print(f"  Violations: {results['violations']}/{n} "
              f"({results['violations']/n*100:.1f}%)")
        print(f"  Mean Replicas: {np.mean(results['replicas']):.2f}")
