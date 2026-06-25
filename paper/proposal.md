# Project Proposal

**Title:** Adaptive Autoscaling for Microservices Using Safe Reinforcement Learning

**Student:** [Your Name]
**Date:** April 21, 2026
**Level:** Level 2

---

## 1. Problem Statement

Horizontal Pod Autoscaler (HPA) in Kubernetes uses static CPU thresholds to scale microservices. This approach fails under dynamic workloads: it reacts too late during traffic spikes and causes SLA violations (P99 latency exceeding 500ms). Furthermore, threshold-based policies cannot adapt to heterogeneous workload patterns without manual re-tuning.

Reinforcement Learning (RL) has shown promise for adaptive resource management. However, vanilla RL agents optimize reward without guaranteeing safety constraints — they may temporarily violate SLA during exploration. This project addresses the question:

> **Can an RL agent learn an autoscaling policy that maximizes resource efficiency while provably never violating P99 latency SLA?**

---

## 2. Proposed Approach

We propose a **Safe Reinforcement Learning** autoscaler based on Proximal Policy Optimization (PPO) with Lagrangian constraint enforcement.

### 2.1 System Architecture

![System Architecture](figures/fig1_architecture.png)

The RL agent observes real-time metrics from Prometheus, decides how many replicas to run, and issues scale commands to the Kubernetes API. Locust generates realistic HTTP traffic against the Online Boutique microservices application.

### 2.2 MDP Formulation

![MDP Formulation](figures/fig2_mdp.png)

The autoscaling problem is modeled as a Constrained Markov Decision Process (CMDP). The agent observes a 6-dimensional state vector, selects from 6 discrete scaling actions, and receives a reward that balances throughput, cost, and SLA compliance.

### 2.3 Safe RL via Lagrangian Relaxation

![Lagrangian Dynamics](figures/fig3_lagrangian.png)

The constrained optimization problem:

```
maximize   E[Σ reward]
subject to E[P99 latency] ≤ 500ms
```

Is solved via an adaptive Lagrangian multiplier λ that automatically grows when violations occur, forcing the agent to learn safe behavior. The left plot shows λ converging during training; the right plot shows the safety-efficiency trade-off across policies.

---

## 3. Preliminary Results

We have implemented and tested the full pipeline on a local Kubernetes cluster (Minikube) running the Google Online Boutique microservices demo with real Prometheus metrics and live Locust load.

![Comparison Results](figures/fig4_comparison.png)

| Policy | Mean P99 (ms) | Max P99 (ms) | SLA Violations | Mean Replicas |
|--------|:------------:|:-----------:|:--------------:|:-------------:|
| CPU HPA Baseline | 445.5 | 5000.0 | 21/200 **(10.5%)** | 3.35 |
| Vanilla PPO | 112.4 | 5000.0 | 1/200 (0.5%) | 8.38 |
| **Safe PPO (ours)** | **80.6** | **329.9** | **0/200 (0.0%)** | 9.98 |

**Key finding:** Safe PPO achieves zero SLA violations with a hard latency ceiling of 329.9ms, well below the 500ms threshold. The cost is higher replica count — the expected safety-efficiency trade-off that we will analyze in the paper.

---

## 4. Technical Stack

| Component | Tool |
|-----------|------|
| Container orchestration | Kubernetes (Minikube) |
| Demo application | Google Online Boutique (10 microservices) |
| Monitoring | Prometheus + Grafana |
| Load generation | Locust |
| RL framework | Stable-Baselines3 (PPO) |
| Environment | Custom Gymnasium wrapper |
| Real K8s integration | kubernetes Python client |

---

## 5. Expected Contributions

1. **Safe RL autoscaling framework** with Lagrangian constraint enforcement for Kubernetes
2. **Empirical comparison** of CPU HPA, Vanilla PPO, and Safe PPO across multiple workload scenarios (steady, spike, ramp, periodic)
3. **Safety-efficiency trade-off analysis**: quantifying the replica overhead cost of zero-violation guarantee
4. **Open-source implementation** deployable on any Kubernetes cluster

---

## 6. Timeline

| Date | Milestone |
|------|-----------|
| April 21 | Proposal submission ✓ |
| April 28 | Extended workload scenarios (spike, ramp, periodic) |
| May 5 | Real Kubernetes training with Locust load |
| May 12 | Evaluation complete, paper draft |
| May 19 | Paper final, demo video |
| May 20 | Submission + demo |
| After finals | Conference paper submission |

---

## 7. References

1. Schulman et al., "Proximal Policy Optimization Algorithms," arXiv 2017
2. Achiam et al., "Constrained Policy Optimization," ICML 2017
3. Tessler et al., "Reward Constrained Policy Optimization," ICLR 2019
4. Rzadca et al., "Autopilot: Workload Autoscaling at Google," EuroSys 2020
5. Kubernetes HPA Documentation, kubernetes.io
