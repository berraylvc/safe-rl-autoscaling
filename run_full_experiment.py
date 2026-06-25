#!/usr/bin/env python3
"""
CPO Model Training Runner + Evaluation Script.

Bu script:
1. Vanilla PPO, Safe PPO, ve CPO agentlerini egitir
2. 18 deney (6 politika x 3 is yuku) calistirir
3. Tum grafikleri uretir
4. Sunum icin hazir CSV ve gorsel cikti saglar

Kullanim:
  python run_full_experiment.py            # Tum egitim + degerlenirme
  python run_full_experiment.py --eval-only # Sadece degerlenirme (modeller varsa)
  python run_full_experiment.py --graphs-only # Sadece grafik uret
"""

import sys
import os
import argparse

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def train_all_agents(timesteps=30000):
    """Train all three RL agents."""
    print("\n" + "=" * 60)
    print("  PHASE 1: Training RL Agents")
    print("=" * 60)

    # Vanilla PPO (unconstrained baseline)
    print("\n[1/3] Training Vanilla PPO...")
    from agents.train_vanilla_ppo import train as train_vanilla
    model_v, cb_v = train_vanilla(timesteps=timesteps, save_path="models/vanilla_ppo")
    from agents.train_vanilla_ppo import plot_results as plot_vanilla
    plot_vanilla(cb_v, save_path="logs/vanilla_ppo_results.png")
    print("  ✓ Vanilla PPO done")

    # Safe PPO (Lagrangian)
    print("\n[2/3] Training Safe PPO (Lagrangian)...")
    from agents.train_safe_ppo import train as train_safe
    model_s, cb_s = train_safe(timesteps=timesteps, save_path="models/safe_ppo")
    from agents.train_safe_ppo import plot_results as plot_safe
    plot_safe(cb_s, save_path="logs/safe_ppo_results.png")
    print("  ✓ Safe PPO done")

    # CPO (Constrained Policy Optimization)
    print("\n[3/3] Training CPO...")
    from agents.train_cpo import train as train_cpo, plot_results as plot_cpo
    model_c, cb_c = train_cpo(
        timesteps=timesteps,
        save_path="models/cpo",
        sla_threshold=500.0,
        cost_limit=25.0,
    )
    plot_cpo(cb_c, save_path="logs/cpo_results.png")
    print("  ✓ CPO done")

    return True


def run_evaluation():
    """Run comprehensive 18-experiment evaluation."""
    print("\n" + "=" * 60)
    print("  PHASE 2: Comprehensive Evaluation (18 experiments)")
    print("=" * 60)

    # Run compare_all.py logic
    from evaluation.compare_all import (
        run_hpa_baseline, run_vpa_baseline, run_agent, summarize,
        print_table, save_csv
    )

    N = 200
    workloads = ["constant", "oscillating", "spike"]
    all_results = {}

    for wl in workloads:
        print(f"\n── Workload: {wl} ──")

        for threshold in [50, 70, 90]:
            name = f"HPA-{threshold}%"
            print(f"  Running {name}...")
            r = run_hpa_baseline(threshold, workload_pattern=wl, n_steps=N)
            all_results[(name, wl)] = summarize(r, N)

        print("  Running VPA...")
        r = run_vpa_baseline(workload_pattern=wl, n_steps=N)
        all_results[("VPA", wl)] = summarize(r, N)

        for model_name, label in [
            ("vanilla_ppo", "Vanilla PPO"),
            ("safe_ppo", "Safe PPO"),
            ("cpo", "CPO (ours)"),
        ]:
            model_path = f"models/{model_name}"
            if os.path.exists(model_path + ".zip"):
                print(f"  Running {label}...")
                r = run_agent(model_path, workload_pattern=wl, n_steps=N)
                all_results[(label, wl)] = summarize(r, N)
            else:
                print(f"  Skipping {label} (model not found at {model_path}.zip)")

    print_table(all_results)
    save_csv(all_results, "evaluation/results/comparison_matrix.csv")
    return all_results


def generate_all_graphs():
    """Generate all publication-quality graphs."""
    print("\n" + "=" * 60)
    print("  PHASE 3: Generating Graphs")
    print("=" * 60)

    from evaluation.generate_graphs import (
        _load_csv, _run_simulations,
        plot_p99_comparison, plot_p50_comparison,
        plot_violation_rate, plot_resource_cost,
        plot_combined_dashboard, plot_hpa_threshold_comparison,
    )

    data = _load_csv("evaluation/results/comparison_matrix.csv")
    if data is None:
        print("  No CSV found, running quick simulations for graphs...")
        data = _run_simulations()

    plot_p99_comparison(data)
    print("  ✓ P99 comparison saved")
    plot_p50_comparison(data)
    print("  ✓ P50 comparison saved")
    plot_violation_rate(data)
    print("  ✓ Violation rate saved")
    plot_resource_cost(data)
    print("  ✓ Resource cost saved")
    plot_combined_dashboard(data)
    print("  ✓ Combined dashboard saved")
    plot_hpa_threshold_comparison(data)
    print("  ✓ HPA threshold comparison saved")


def run_safety_analysis():
    """Run safety guarantee analysis."""
    print("\n" + "=" * 60)
    print("  PHASE 4: Safety Analysis")
    print("=" * 60)

    import subprocess
    subprocess.run([sys.executable, "evaluation/safety_analysis.py"], check=False)
    subprocess.run([sys.executable, "evaluation/sensitivity_analysis.py"], check=False)


def print_summary():
    """Print final summary of all outputs."""
    print("\n" + "=" * 60)
    print("  EXPERIMENT COMPLETE — Output Files")
    print("=" * 60)

    outputs = [
        ("Models", [
            "models/vanilla_ppo.zip",
            "models/safe_ppo.zip",
            "models/cpo.zip",
            "models/cpo_cost_vf.pt",
        ]),
        ("Training Logs", [
            "logs/vanilla_ppo_results.png",
            "logs/safe_ppo_results.png",
            "logs/cpo_results.png",
            "logs/comparison.png",
        ]),
        ("Evaluation Results", [
            "evaluation/results/comparison_matrix.csv",
            "evaluation/results/p99_comparison.png",
            "evaluation/results/p50_comparison.png",
            "evaluation/results/violation_rate.png",
            "evaluation/results/resource_cost.png",
            "evaluation/results/combined_dashboard.png",
            "evaluation/results/hpa_threshold_comparison.png",
        ]),
        ("Safety Analysis", [
            "evaluation/results/safety/training_convergence.png",
            "evaluation/results/safety/safety_envelope.png",
            "evaluation/results/safety/worst_case_boxplot.png",
        ]),
        ("Sensitivity Analysis", [
            "evaluation/results/sensitivity/sla_threshold_sweep.png",
            "evaluation/results/sensitivity/volatility_sweep.png",
            "evaluation/results/sensitivity/sensitivity_heatmap.png",
            "evaluation/results/sensitivity/pareto_frontier.png",
        ]),
    ]

    all_ok = True
    for category, files in outputs:
        print(f"\n  [{category}]")
        for f in files:
            exists = os.path.exists(f)
            status = "✓" if exists else "✗ MISSING"
            if not exists:
                all_ok = False
            print(f"    {status}  {f}")

    print()
    if all_ok:
        print("  ✓ All outputs present. Proje sunum icin hazir!")
    else:
        print("  ⚠ Some outputs missing. Yukaridaki komutlari calistirin.")
    print("=" * 60)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Safe RL Autoscaling — Full Experiment Runner")
    parser.add_argument("--eval-only", action="store_true",
                        help="Skip training, only run evaluation")
    parser.add_argument("--graphs-only", action="store_true",
                        help="Only generate graphs from existing CSV")
    parser.add_argument("--safety-only", action="store_true",
                        help="Only run safety analysis")
    parser.add_argument("--timesteps", type=int, default=30000,
                        help="Training timesteps per agent (default: 30000)")
    parser.add_argument("--summary", action="store_true",
                        help="Just print output file summary")
    args = parser.parse_args()

    os.makedirs("models", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    os.makedirs("evaluation/results", exist_ok=True)

    if args.summary:
        print_summary()
    elif args.graphs_only:
        generate_all_graphs()
    elif args.safety_only:
        run_safety_analysis()
    elif args.eval_only:
        run_evaluation()
        generate_all_graphs()
        run_safety_analysis()
    else:
        # Full pipeline
        train_all_agents(timesteps=args.timesteps)
        run_evaluation()
        generate_all_graphs()
        run_safety_analysis()

    print_summary()
