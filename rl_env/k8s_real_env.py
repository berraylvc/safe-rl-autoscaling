import time
import numpy as np
import gymnasium as gym
from kubernetes import client, config
from prometheus_api_client import PrometheusConnect


class K8sRealEnv(gym.Env):
    """
    Real Kubernetes environment for Safe RL autoscaling.
    Reads metrics from Prometheus, scales via Kubernetes API.
    Each step takes ~20 seconds to allow the system to stabilize.
    """

    def __init__(
        self,
        namespace="default",
        deployment="frontend",
        min_replicas=1,
        max_replicas=10,
        sla_threshold_ms=500.0,
        step_interval=20,
        prometheus_url="http://localhost:9090",
    ):
        super().__init__()

        self.namespace = namespace
        self.deployment = deployment
        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.sla_threshold = sla_threshold_ms
        self.step_interval = step_interval

        # Kubernetes client
        config.load_kube_config()
        self.k8s_apps = client.AppsV1Api()

        # Prometheus client
        self.prom = PrometheusConnect(url=prometheus_url, disable_ssl=True)

        # Action space: -2, -1, 0, +1, +2, +4
        self.action_space = gym.spaces.Discrete(6)
        self.action_map = [-2, -1, 0, 1, 2, 4]

        # State: [replicas, cpu, memory, rps, p99_ms, p50_ms, pending, cooldown]
        self.observation_space = gym.spaces.Box(
            low=np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([10, 1, 1, 1000, 5000, 5000, 500, 300], dtype=np.float32),
            dtype=np.float32,
        )

        self.step_count = 0
        self.max_steps = 100
        self._last_scale_time = 0

    # ------------------------------------------------------------------
    # Prometheus helpers
    # ------------------------------------------------------------------

    def _query(self, promql, default=0.0):
        try:
            result = self.prom.custom_query(promql)
            if result:
                return float(result[0]["value"][1])
            return default
        except Exception:
            return default

    def _get_cpu(self):
        query = (
            f'avg(rate(container_cpu_usage_seconds_total{{'
            f'namespace="{self.namespace}",'
            f'pod=~"{self.deployment}-.*",'
            f'cpu="total"}}[1m]))'
        )
        raw = self._query(query, default=0.0)
        # Normalize: assume 0.5 CPU limit per pod
        return float(np.clip(raw / 0.5, 0.0, 1.0))

    def _get_memory(self):
        query = (
            f'avg(container_memory_working_set_bytes{{'
            f'namespace="{self.namespace}",'
            f'pod=~"{self.deployment}-.*",'
            f'container!=""}})'
        )
        raw = self._query(query, default=0.0)
        # Normalize: assume 256MB limit
        return float(np.clip(raw / (256 * 1024 * 1024), 0.0, 1.0))

    def _get_rps(self):
        # Use network receive bytes as proxy for RPS
        query = (
            f'sum(rate(container_network_receive_bytes_total{{'
            f'pod=~"{self.deployment}-.*"}}[1m]))'
        )
        raw = self._query(query, default=0.0)
        if raw > 0:
            return float(np.clip(raw / 5000.0, 0.0, 1000.0))
        # Fallback: estimate from CPU
        cpu = self._get_cpu()
        return float(np.clip(cpu * 100.0, 0.0, 1000.0))

    def _get_p99_latency(self):
        # Try istio histogram first, fall back to 0
        query = (
            'histogram_quantile(0.99, '
            f'sum(rate(istio_request_duration_milliseconds_bucket{{'
            f'destination_workload="{self.deployment}",'
            f'namespace="{self.namespace}"}}[1m])) by (le))'
        )
        val = self._query(query, default=0.0)
        if val > 0:
            return float(np.clip(val, 0.0, 5000.0))

        # Fallback: estimate from CPU utilization
        cpu = self._get_cpu()
        replicas = self._get_replicas()
        if replicas == 0:
            return 5000.0
        rho = cpu * replicas / max(replicas, 1)
        rho = min(rho, 0.99)
        base = 50.0
        p99 = base + (rho / (1 - rho)) * 100.0
        return float(np.clip(p99, base, 5000.0))

    def _get_replicas(self):
        try:
            dep = self.k8s_apps.read_namespaced_deployment(
                self.deployment, self.namespace
            )
            return int(dep.status.ready_replicas or 1)
        except Exception:
            return 1

    # ------------------------------------------------------------------
    # Kubernetes scaling
    # ------------------------------------------------------------------

    def _scale(self, n):
        try:
            dep = self.k8s_apps.read_namespaced_deployment(
                self.deployment, self.namespace
            )
            dep.spec.replicas = n
            self.k8s_apps.patch_namespaced_deployment(
                self.deployment, self.namespace, dep
            )
            self._last_scale_time = time.time()
        except Exception as e:
            print(f"[K8sRealEnv] Scale error: {e}")

    # ------------------------------------------------------------------
    # Gym interface
    # ------------------------------------------------------------------

    def _get_obs(self):
        replicas = self._get_replicas()
        cpu = self._get_cpu()
        mem = self._get_memory()
        rps = self._get_rps()
        p99 = self._get_p99_latency()
        p50 = p99 * 0.4
        cooldown = max(0.0, 60.0 - (time.time() - self._last_scale_time))

        return np.array(
            [replicas, cpu, mem, rps, p99, p50, 0.0, cooldown],
            dtype=np.float32,
        )

    def step(self, action):
        delta = self.action_map[int(action)]
        current_replicas = self._get_replicas()
        new_replicas = int(np.clip(
            current_replicas + delta,
            self.min_replicas,
            self.max_replicas,
        ))

        if new_replicas != current_replicas:
            self._scale(new_replicas)
            print(f"  [K8s] Scaled {self.deployment}: {current_replicas} → {new_replicas}")

        print(f"  [K8s] Waiting {self.step_interval}s for system to stabilize...")
        time.sleep(self.step_interval)

        obs = self._get_obs()
        p99 = float(obs[4])
        replicas = float(obs[0])
        rps = float(obs[3])

        # Reward
        reward = rps * 0.05
        reward -= replicas * 0.3
        if p99 > self.sla_threshold:
            reward -= 50.0
        if action != 2:
            reward -= 0.5

        constraint_violation = max(0.0, p99 - self.sla_threshold)
        self.step_count += 1
        terminated = self.step_count >= self.max_steps

        info = {
            "p99_latency": p99,
            "replicas": replicas,
            "rps": rps,
            "constraint_violation": constraint_violation,
        }

        print(
            f"  [Metrics] replicas={replicas:.0f} | cpu={obs[1]:.2f} | "
            f"p99={p99:.1f}ms | violation={constraint_violation:.1f}ms | reward={reward:.2f}"
        )

        return obs, reward, terminated, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.step_count = 0
        print(f"[K8sRealEnv] Resetting: scaling {self.deployment} to 2 replicas")
        self._scale(2)
        time.sleep(15)
        return self._get_obs(), {}
