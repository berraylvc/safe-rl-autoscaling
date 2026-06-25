"""
Tests real Kubernetes environment connection.
Runs 3 manual steps to verify metrics and scaling work.
"""
import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from rl_env.k8s_real_env import K8sRealEnv


def main():
    print("=" * 50)
    print("Real Kubernetes Environment Test")
    print("=" * 50)

    env = K8sRealEnv(
        namespace="default",
        deployment="frontend",
        min_replicas=1,
        max_replicas=10,
        sla_threshold_ms=500.0,
        step_interval=15,  # shorter for testing
    )

    print("\n[1] Resetting environment...")
    obs, _ = env.reset()
    print(f"  Initial state: replicas={obs[0]:.0f} | cpu={obs[1]:.3f} | "
          f"p99={obs[4]:.1f}ms")

    actions = [3, 2, 1]  # scale up, no-op, scale down
    names   = ["scale +1", "no-op", "scale -1"]

    for i, (action, name) in enumerate(zip(actions, names)):
        print(f"\n[{i+2}] Action: {name} (action={action})")
        obs, reward, terminated, truncated, info = env.step(action)
        print(f"  Result → p99={info['p99_latency']:.1f}ms | "
              f"replicas={info['replicas']:.0f} | "
              f"violation={info['constraint_violation']:.1f}ms | "
              f"reward={reward:.2f}")

    print("\n" + "=" * 50)
    print("Test completed successfully.")
    print("Real Kubernetes connection is working.")
    print("=" * 50)


if __name__ == "__main__":
    main()
