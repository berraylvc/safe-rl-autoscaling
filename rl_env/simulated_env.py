import gymnasium as gym
import numpy as np


class SimulatedK8sEnv(gym.Env):
    """
    Kubernetes ortamini M/M/k kuyruk modeliyle simule eder.
    Gercek Kubernetes olmadan RL agentini egitmek icin kullanilir.

    Supports configurable workload patterns and volatility levels
    for comprehensive experimental evaluation.
    """

    WORKLOAD_PATTERNS = ["mixed", "constant", "oscillating", "spike"]

    def __init__(self, min_replicas=1, max_replicas=10, sla_threshold_ms=500.0,
                 workload_pattern="mixed", volatility=1.0):
        super().__init__()

        self.min_replicas = min_replicas
        self.max_replicas = max_replicas
        self.sla_threshold = sla_threshold_ms
        self.service_rate_per_replica = 30.0  # req/s per replica
        self.base_latency_ms = 50.0
        self.workload_pattern = workload_pattern
        self.volatility = volatility

        if workload_pattern not in self.WORKLOAD_PATTERNS:
            raise ValueError(
                f"Unknown workload_pattern '{workload_pattern}'. "
                f"Choose from {self.WORKLOAD_PATTERNS}"
            )

        # Action space: -2, -1, 0, +1, +2, +4
        self.action_space = gym.spaces.Discrete(6)
        self.action_map = [-2, -1, 0, 1, 2, 4]

        # State: [replicas, cpu, memory, rps, p99_latency, p50_latency, pending, cooldown]
        self.observation_space = gym.spaces.Box(
            low=np.array([1, 0, 0, 0, 0, 0, 0, 0], dtype=np.float32),
            high=np.array([10, 1, 1, 1000, 5000, 5000, 500, 300], dtype=np.float32),
            dtype=np.float32,
        )

        self.current_replicas = 2
        self.current_rps = 50.0
        self.step_count = 0
        self.max_steps = 200

    def _simulate_latency(self, replicas, rps):
        """M/M/k queueing model for latency estimation."""
        capacity = replicas * self.service_rate_per_replica
        if rps >= capacity:
            return 5000.0
        rho = rps / capacity
        queue_delay = (rho / (1 - rho)) * (1000.0 / self.service_rate_per_replica)
        p99 = self.base_latency_ms + queue_delay * 2.5
        return float(np.clip(p99, self.base_latency_ms, 5000.0))

    def _simulate_workload(self):
        """Generate workload based on the configured pattern and volatility."""
        t = self.step_count
        noise = np.random.normal(0, 5 * self.volatility)

        if self.workload_pattern == "constant":
            # Steady-state load at 60 RPS
            rps = 60.0 + noise

        elif self.workload_pattern == "oscillating":
            # Sinusoidal pattern: period=40 steps, amplitude=40 RPS around 60 base
            base = 60.0
            periodic = 40.0 * np.sin(2 * np.pi * t / 40)
            rps = base + periodic + noise

        elif self.workload_pattern == "spike":
            # Baseline at 40 RPS with spike to 300 at steps 80-100
            base = 40.0
            spike = 250.0 if 80 <= t <= 100 else 0.0
            rps = base + spike + noise

        else:  # "mixed" - original behavior
            base = 50.0
            periodic = 30.0 * np.sin(2 * np.pi * t / 50)
            spike = 200.0 if 80 <= t <= 90 else 0.0
            rps = base + periodic + noise + spike

        return float(np.clip(rps, 5.0, 500.0))

    def _get_obs(self):
        p99 = self._simulate_latency(self.current_replicas, self.current_rps)
        cpu = np.clip(self.current_rps / (self.current_replicas * self.service_rate_per_replica * 1.2), 0, 1)
        p50 = p99 * 0.5
        return np.array([
            self.current_replicas,
            cpu,
            cpu * 0.8,
            self.current_rps,
            p99,
            p50,
            0.0,
            0.0,
        ], dtype=np.float32)

    def step(self, action):
        delta = self.action_map[action]
        self.current_replicas = int(np.clip(
            self.current_replicas + delta,
            self.min_replicas,
            self.max_replicas
        ))
        self.current_rps = self._simulate_workload()
        self.step_count += 1

        obs = self._get_obs()
        p99 = obs[4]
        p50 = obs[5]

        # Reward
        reward = self.current_rps * 0.05
        reward -= self.current_replicas * 0.3
        if p99 > self.sla_threshold:
            reward -= 50.0
        if action != 2:
            reward -= 0.5

        constraint_violation = max(0.0, p99 - self.sla_threshold)
        resource_cost = float(self.current_replicas) * 1.0
        terminated = self.step_count >= self.max_steps

        info = {
            "p99_latency": float(p99),
            "p50_latency": float(p50),
            "replicas": self.current_replicas,
            "rps": self.current_rps,
            "constraint_violation": constraint_violation,
            "resource_cost": resource_cost,
        }

        return obs, reward, terminated, False, info

    def reset(self, seed=None, options=None):
        super().reset(seed=seed)
        self.current_replicas = 2
        self.current_rps = 50.0
        self.step_count = 0
        return self._get_obs(), {}
