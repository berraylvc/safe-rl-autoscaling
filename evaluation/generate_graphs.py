"""
Publication-quality graph generator for all experimental results.
Generates P50/P99 latency, resource cost, SLA violation, and combined figures.
"""

import sys
import os
import csv
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import rcParams

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from rl_env.simulated_env import SimulatedK8sEnv

# Publication styling
rcParams.update({
    "font.family": "serif",
    "font.size": 11,
    "axes.labelsize": 12,
    "axes.titlesize": 13,
    "xtick.labelsize": 10,
    "ytick.labelsize": 10,
    "legend.fontsize": 9,
    "figure.dpi": 150,
})

RESULTS_DIR = "evaluation/results"
COLORS = {
    "HPA-50%": "#2E86C1", "HPA-70%": "#3498DB", "HPA-90%": "#85C1E9",
    "VPA": "#E67E22", "Vanilla PPO": "#E74C3C",
    "Safe PPO": "#F39C12", "CPO (ours)": "#27AE60",
}


def _load_csv(path="evaluation/results/comparison_matrix.csv"):
    """Load results from CSV."""
    data = {}
    if not os.path.exists(path):
        return None
    with open(path, "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            key = (row["policy"], row["workload"])
            data[key] = {k: float(v) for k, v in row.items()
                         if k not in ("policy", "workload")}
    return data


def _run_simulations():
    """Run quick simulations if CSV doesn't exist."""
    from evaluation.compare_all import run_hpa_baseline, run_vpa_baseline, summarize
    results = {}
    for wl in ["constant", "oscillating", "spike"]:
        for t in [50, 70, 90]:
            r = run_hpa_baseline(t, workload_pattern=wl)
            results[(f"HPA-{t}%", wl)] = summarize(r)
        r = run_vpa_baseline(workload_pattern=wl)
        results[("VPA", wl)] = summarize(r)
    return results


def plot_p99_comparison(data, save=True):
    """Bar chart: Mean P99 per policy, grouped by workload pattern."""
    fig, ax = plt.subplots(figsize=(12, 6))
    workloads = ["constant", "oscillating", "spike"]
    policies = [p for p in COLORS.keys() if any((p, w) in data for w in workloads)]

    x = np.arange(len(workloads))
    width = 0.12
    for i, policy in enumerate(policies):
        vals = [data.get((policy, w), {}).get("mean_p99", 0) for w in workloads]
        ax.bar(x + i * width, vals, width, label=policy,
               color=COLORS.get(policy, "#999"), alpha=0.85)

    ax.axhline(y=500, color="red", linestyle="--", linewidth=1.5,
               label="SLA Threshold (500ms)", alpha=0.7)
    ax.set_xlabel("Workload Pattern")
    ax.set_ylabel("Mean P99 Latency (ms)")
    ax.set_title("P99 Tail Latency Comparison Across Workload Patterns")
    ax.set_xticks(x + width * (len(policies) - 1) / 2)
    ax.set_xticklabels([w.capitalize() for w in workloads])
    ax.legend(loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save:
        os.makedirs(RESULTS_DIR, exist_ok=True)
        plt.savefig(f"{RESULTS_DIR}/p99_comparison.png", bbox_inches="tight")
    plt.close()


def plot_p50_comparison(data, save=True):
    """Bar chart: Mean P50 per policy."""
    fig, ax = plt.subplots(figsize=(12, 6))
    workloads = ["constant", "oscillating", "spike"]
    policies = [p for p in COLORS.keys() if any((p, w) in data for w in workloads)]

    x = np.arange(len(workloads))
    width = 0.12
    for i, policy in enumerate(policies):
        vals = [data.get((policy, w), {}).get("mean_p50", 0) for w in workloads]
        ax.bar(x + i * width, vals, width, label=policy,
               color=COLORS.get(policy, "#999"), alpha=0.85)

    ax.set_xlabel("Workload Pattern")
    ax.set_ylabel("Mean P50 Latency (ms)")
    ax.set_title("P50 Latency Comparison Across Workload Patterns")
    ax.set_xticks(x + width * (len(policies) - 1) / 2)
    ax.set_xticklabels([w.capitalize() for w in workloads])
    ax.legend(loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/p50_comparison.png", bbox_inches="tight")
    plt.close()


def plot_violation_rate(data, save=True):
    """Bar chart: SLA violation rate per policy."""
    fig, ax = plt.subplots(figsize=(12, 6))
    workloads = ["constant", "oscillating", "spike"]
    policies = [p for p in COLORS.keys() if any((p, w) in data for w in workloads)]

    x = np.arange(len(workloads))
    width = 0.12
    for i, policy in enumerate(policies):
        vals = [data.get((policy, w), {}).get("violation_rate", 0) for w in workloads]
        ax.bar(x + i * width, vals, width, label=policy,
               color=COLORS.get(policy, "#999"), alpha=0.85)

    ax.set_xlabel("Workload Pattern")
    ax.set_ylabel("SLA Violation Rate (%)")
    ax.set_title("SLA Violation Rate Comparison")
    ax.set_xticks(x + width * (len(policies) - 1) / 2)
    ax.set_xticklabels([w.capitalize() for w in workloads])
    ax.legend(loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/violation_rate.png", bbox_inches="tight")
    plt.close()


def plot_resource_cost(data, save=True):
    """Bar chart: resource cost comparison."""
    fig, ax = plt.subplots(figsize=(12, 6))
    workloads = ["constant", "oscillating", "spike"]
    policies = [p for p in COLORS.keys() if any((p, w) in data for w in workloads)]

    x = np.arange(len(workloads))
    width = 0.12
    for i, policy in enumerate(policies):
        vals = [data.get((policy, w), {}).get("mean_replicas", 0) for w in workloads]
        ax.bar(x + i * width, vals, width, label=policy,
               color=COLORS.get(policy, "#999"), alpha=0.85)

    ax.set_xlabel("Workload Pattern")
    ax.set_ylabel("Mean Replica Count")
    ax.set_title("Resource Cost Comparison (Mean Replicas)")
    ax.set_xticks(x + width * (len(policies) - 1) / 2)
    ax.set_xticklabels([w.capitalize() for w in workloads])
    ax.legend(loc="upper left", ncol=2)
    ax.grid(True, alpha=0.3, axis="y")

    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/resource_cost.png", bbox_inches="tight")
    plt.close()


def plot_combined_dashboard(data, save=True):
    """2×3 combined dashboard figure for paper."""
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    workloads = ["constant", "oscillating", "spike"]
    policies = [p for p in COLORS.keys() if any((p, w) in data for w in workloads)]

    metrics = [
        ("mean_p99", "Mean P99 Latency (ms)", axes[0, 0]),
        ("mean_p50", "Mean P50 Latency (ms)", axes[0, 1]),
        ("violation_rate", "SLA Violation Rate (%)", axes[0, 2]),
        ("mean_replicas", "Mean Replicas", axes[1, 0]),
        ("resource_cost", "Total Resource Cost", axes[1, 1]),
        ("total_reward", "Total Reward", axes[1, 2]),
    ]

    for metric_key, title, ax in metrics:
        x = np.arange(len(workloads))
        width = 0.12
        for i, policy in enumerate(policies):
            vals = [data.get((policy, w), {}).get(metric_key, 0) for w in workloads]
            ax.bar(x + i * width, vals, width, label=policy,
                   color=COLORS.get(policy, "#999"), alpha=0.85)

        ax.set_title(title, fontweight="bold")
        ax.set_xticks(x + width * (len(policies) - 1) / 2)
        ax.set_xticklabels([w[:5] for w in workloads])
        ax.grid(True, alpha=0.3, axis="y")

    axes[0, 0].legend(loc="upper left", fontsize=7, ncol=2)
    fig.suptitle("Comprehensive Policy Comparison Dashboard", fontsize=15,
                 fontweight="bold")
    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/combined_dashboard.png", bbox_inches="tight")
    plt.close()


def plot_hpa_threshold_comparison(data, save=True):
    """Dedicated HPA 50/70/90% comparison figure."""
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))
    workloads = ["constant", "oscillating", "spike"]
    thresholds = ["HPA-50%", "HPA-70%", "HPA-90%"]
    colors = ["#2E86C1", "#3498DB", "#85C1E9"]

    for ax_idx, metric in enumerate(["mean_p99", "violation_rate", "mean_replicas"]):
        titles = ["Mean P99 Latency (ms)", "SLA Violation Rate (%)", "Mean Replicas"]
        x = np.arange(len(workloads))
        width = 0.25
        for i, (t, c) in enumerate(zip(thresholds, colors)):
            vals = [data.get((t, w), {}).get(metric, 0) for w in workloads]
            axes[ax_idx].bar(x + i * width, vals, width, label=t, color=c, alpha=0.85)
        axes[ax_idx].set_title(titles[ax_idx], fontweight="bold")
        axes[ax_idx].set_xticks(x + width)
        axes[ax_idx].set_xticklabels([w.capitalize() for w in workloads])
        axes[ax_idx].legend()
        axes[ax_idx].grid(True, alpha=0.3, axis="y")

    fig.suptitle("HPA CPU Threshold Comparison (50% vs 70% vs 90%)",
                 fontsize=13, fontweight="bold")
    plt.tight_layout()
    if save:
        plt.savefig(f"{RESULTS_DIR}/hpa_threshold_comparison.png", bbox_inches="tight")
    plt.close()


if __name__ == "__main__":
    os.makedirs(RESULTS_DIR, exist_ok=True)

    data = _load_csv()
    if data is None:
        print("No CSV found, running simulations...")
        data = _run_simulations()

    print("Generating graphs...")
    plot_p99_comparison(data)
    print("  ✓ P99 comparison")
    plot_p50_comparison(data)
    print("  ✓ P50 comparison")
    plot_violation_rate(data)
    print("  ✓ Violation rate")
    plot_resource_cost(data)
    print("  ✓ Resource cost")
    plot_combined_dashboard(data)
    print("  ✓ Combined dashboard")
    plot_hpa_threshold_comparison(data)
    print("  ✓ HPA threshold comparison")
    print(f"\nAll graphs saved to {RESULTS_DIR}/")
