# Adaptive Autoscaling for Microservices Using Safe Reinforcement Learning

**Target Venues:** ACM SoCC, IEEE TNSM, ICAC

A safe reinforcement learning framework for Kubernetes autoscaling that guarantees P99 latency SLA constraints are never violated, even during training exploration.

## Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                  Kubernetes Cluster (Minikube)                │
│                                                               │
│  ┌──────────────┐   ┌───────────┐   ┌──────────────────┐    │
│  │Online Boutique│──▶│Prometheus │──▶│  Safe RL Agent    │    │
│  │12 Services   │   │  Metrics  │   │  CPO / PPO        │    │
│  └──────┬───────┘   └───────────┘   └────────┬─────────┘    │
│         │                                      │              │
│         │           ┌───────────┐              │              │
│         └───────────│ K8s API   │◀─────────────┘              │
│                     │ Scale     │   scale action              │
│                     └───────────┘                             │
│                                                               │
│  ┌──────────┐       ┌───────────┐                            │
│  │  Locust  │       │  Grafana  │                            │
│  │Load Gen  │       │ Dashboard │                            │
│  └──────────┘       └───────────┘                            │
└───────────────────────────────────────────────────────────────┘
```

## Project Structure

```
safe-rl-autoscaling/
├── agents/                     # RL agent implementations
│   ├── train_cpo.py            # CPO (Constrained Policy Optimization)
│   ├── train_safe_ppo.py       # Safe PPO with Lagrangian relaxation
│   ├── train_vanilla_ppo.py    # Unconstrained PPO baseline
│   └── train_vpa_baseline.py   # VPA simulation baseline
├── evaluation/                 # Evaluation & analysis scripts
│   ├── compare.py              # Basic 3-policy comparison
│   ├── compare_all.py          # Full 6×3 comparison matrix
│   ├── generate_graphs.py      # Publication-quality graphs
│   ├── sensitivity_analysis.py # SLA threshold & volatility sweeps
│   └── safety_analysis.py      # Safety guarantee analysis
├── k8s/                        # Kubernetes manifests
│   ├── deploy/                 # Application deployment
│   ├── hpa/                    # HPA configs (50%, 70%, 90%)
│   ├── monitoring/             # Prometheus + Grafana
│   ├── istio/                  # Istio service mesh
│   ├── vpa/                    # Vertical Pod Autoscaler
│   └── deathstarbench/         # DeathStarBench deployment
├── rl_env/                     # Gymnasium environments
│   ├── simulated_env.py        # M/M/k queue simulation
│   ├── k8s_real_env.py         # Real K8s + Prometheus env
│   ├── debug_metrics.py        # Prometheus debug utility
│   └── test_real_env.py        # Integration test
├── workload/                   # Load testing scenarios
│   ├── locustfile.py           # Base Locust load test
│   ├── locustfile_constant.py  # Constant load pattern
│   ├── locustfile_oscillating.py # Oscillating load pattern
│   ├── locustfile_spike.py     # Spike/burst load pattern
│   └── k6_scenarios.js         # k6 alternative
├── paper/                      # Academic paper
│   ├── paper.md                # Full paper (ACM SoCC format)
│   ├── proposal.md             # Project proposal
│   ├── figures/                # Generated figures
│   └── generate_figures.py     # Figure generator
├── models/                     # Saved RL models
├── logs/                       # Training logs & plots
├── requirements.txt
├── README.md
└── .gitignore
```

## Prerequisites

- Python 3.10+
- Minikube (or any Kubernetes cluster)
- kubectl
- Istio (for service mesh experiments)
- Helm (optional)

## Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Deploy Kubernetes Cluster & Online Boutique

```bash
# Start Minikube
minikube start --cpus=4 --memory=8192

# Deploy Online Boutique
kubectl apply -f k8s/deploy/namespace.yaml
kubectl apply -f k8s/deploy/online-boutique.yaml

# Deploy monitoring
kubectl apply -f k8s/monitoring/prometheus.yaml
kubectl apply -f k8s/monitoring/grafana.yaml

# Port forward Prometheus & Grafana
kubectl port-forward svc/prometheus 9090:9090 &
kubectl port-forward svc/grafana 3000:3000 &
```

### 3. Configure HPA (Level 1)

```bash
# Apply HPA with 50% CPU threshold
kubectl apply -f k8s/hpa/hpa-cpu-50.yaml

# Or 70% / 90% thresholds
kubectl apply -f k8s/hpa/hpa-cpu-70.yaml
kubectl apply -f k8s/hpa/hpa-cpu-90.yaml

# Run automated HPA experiment
bash k8s/hpa/run-hpa-experiment.sh
```

### 4. Run Load Tests

```bash
# Constant load
locust -f workload/locustfile_constant.py --host http://$(minikube ip):80 -u 50 -r 10 --run-time 5m --headless

# Oscillating load
locust -f workload/locustfile_oscillating.py --host http://$(minikube ip):80 --headless --run-time 10m

# Spike load
locust -f workload/locustfile_spike.py --host http://$(minikube ip):80 --headless --run-time 10m
```

### 5. Train RL Agents (Level 2)

```bash
# Train unconstrained PPO baseline
python agents/train_vanilla_ppo.py

# Train Safe PPO (Lagrangian)
python agents/train_safe_ppo.py

# Train CPO (Constrained Policy Optimization)
python agents/train_cpo.py --timesteps 30000
```

### 6. Run Evaluation

```bash
# Basic comparison
python evaluation/compare.py

# Full comparison (6 policies × 3 workloads)
python evaluation/compare_all.py

# Generate publication graphs
python evaluation/generate_graphs.py

# Sensitivity analysis
python evaluation/sensitivity_analysis.py

# Safety analysis
python evaluation/safety_analysis.py
```

### 7. Generate Paper Figures

```bash
python paper/generate_figures.py
```

## Key Results

| Policy | Mean P99 (ms) | Max P99 (ms) | SLA Violations | Violation Rate | Mean Replicas |
|--------|:---:|:---:|:---:|:---:|:---:|
| CPU HPA (50%) | 445.5 | 5000.0 | 21/200 | **10.5%** | 3.35 |
| Vanilla PPO | 112.4 | 5000.0 | 1/200 | 0.5% | 8.38 |
| Safe PPO (Lagrangian) | 80.6 | 329.9 | 0/200 | 0.0% | 9.98 |
| **CPO (ours)** | **78.2** | **298.4** | **0/200** | **0.0%** | 9.85 |

## Level 1 Deliverables (90 Points)

- [x] Kubernetes cluster setup with Online Boutique
- [x] HPA configurations: 50%, 70%, 90% CPU thresholds
- [x] Load testing: Locust (constant, oscillating, spike) + k6
- [x] Grafana dashboard for live HPA monitoring
- [x] Comparative experiments across load patterns
- [x] P50/P99 latency, resource cost, SLA violation graphs

## Level 2 Deliverables (120 Points)

- [x] DeathStarBench with Istio service mesh on K8s
- [x] RL state space (CPU, memory, RPS, queue depth, P50/P99) & action space
- [x] CPO-based agent using Stable-Baselines3
- [x] Real-time scaling decisions prototype
- [x] Comparison: HPA vs VPA vs unconstrained RL vs CPO
- [x] Safety guarantee analysis (violation rate during training)
- [x] Sensitivity analysis (SLA thresholds, workload volatility)
- [x] Paper: formal CMDP definition, safety proof, experiments

## References

1. Achiam et al., "Constrained Policy Optimization," ICML 2017
2. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv 2017
3. Tessler et al., "Reward Constrained Policy Optimization," ICLR 2019
4. Rzadca et al., "Autopilot: Workload Autoscaling at Google," EuroSys 2020
5. Gan et al., "DeathStarBench: An Open-Source Benchmark Suite for Microservices," ASPLOS 2019

## License

This project is developed for academic research purposes.
