"""
Run All Simulations and Generate Figures

This script:
1. Runs all 6 scenarios with V3 model
2. Runs V0-V3 version comparison
3. Runs sensitivity analysis
4. Runs Monte Carlo uncertainty
5. Generates all figures for the paper
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
import json
from pathlib import Path

from src.models.e4tb_dt import E4TBModel
from src.simulation.scenarios import get_scenario
from src.simulation.uncertainty import local_sensitivity, monte_carlo_tte, get_top_k_sensitivity
from src.utils.visualization import (
    plot_soc_voltage_temp, plot_power_breakdown, plot_tte_table,
    plot_sensitivity, plot_monte_carlo, plot_version_comparison,
    plot_multi_scenario_summary
)

# Output directory
output_dir = Path("/data1/userdata/zqwang/MCM/figures")
output_dir.mkdir(exist_ok=True)

# Scenarios to run
scenarios_config = {
    'S1_light_daily': 'Light daily usage with intermittent screen + WiFi',
    'S2_video_stream': 'Video streaming via LTE (high power)',
    'S3_gaming': 'Gaming (high CPU + temperature)',
    'S4_navigation': 'Navigation (GPS + screen on)',
    'S5_weak_signal': 'Weak signal commute',
    'S6_cold_outdoor': 'Cold outdoor usage',
}

print("=" * 70)
print("E4TB-DT Complete Simulation Suite")
print("=" * 70)

# ============================================================================
# 1. Run All Scenarios with V3 Model
# ============================================================================

print("\n[1/6] Running scenario simulations...")
scenario_results = {}

for scenario_id, description in scenarios_config.items():
    print(f"\n  Running {scenario_id}: {description}")

    try:
        u_func = get_scenario(scenario_id)
        model = E4TBModel(version='V3')
        result = model.simulate(u_func, initial_SOC=0.8, t_max=28800, dt_eval=300)

        scenario_results[scenario_id] = result

        print(f"    TTE: {result.TTE/3600:.2f}h")
        print(f"    Final SOC: {result.final_SOC:.1%}")
        print(f"    Final V: {result.final_voltage:.2f}V")
        print(f"    Reason: {result.depletion_reason}")

    except Exception as e:
        print(f"    ERROR: {e}")

# ============================================================================
# 2. Run V0-V3 Version Comparison
# ============================================================================

print("\n[2/6] Running V0-V3 version comparison...")

# Use S2 as the comparison scenario
compare_scenario = 'S2_video_stream'
version_results = {}

for version in ['V0', 'V1', 'V2', 'V3']:
    print(f"  Running {version}...")
    try:
        model = E4TBModel(version=version)
        u_func = get_scenario(compare_scenario)

        # Adjust t_max based on version (V0 depletes faster)
        t_max = 14400 if version == 'V0' else 28800
        result = model.simulate(u_func, initial_SOC=0.8, t_max=t_max, dt_eval=300)

        version_results[version] = result
        print(f"    {version}: TTE={result.TTE/3600:.2f}h, Final SOC={result.final_SOC:.1%}")
    except Exception as e:
        print(f"    ERROR: {e}")

# ============================================================================
# 3. Run Sensitivity Analysis
# ============================================================================

print("\n[3/6] Running sensitivity analysis...")

sensitivity_scenarios = ['S1_light_daily', 'S2_video_stream', 'S3_gaming']
sensitivity_results = {}

for scenario_id in sensitivity_scenarios:
    print(f"  Running sensitivity for {scenario_id}...")
    try:
        u_func = get_scenario(scenario_id)
        results = local_sensitivity(u_func, initial_SOC=0.8, t_max=7200, epsilon=0.1)
        sensitivity_results[scenario_id] = results

        # Get top 5
        top_k = get_top_k_sensitivity(results, k=5)
        print(f"    Top 5:")
        for i, r in enumerate(top_k, 1):
            print(f"      {i}. {r.parameter}: {r.elasticity:.4f}")
    except Exception as e:
        print(f"    ERROR: {e}")

# ============================================================================
# 4. Run Monte Carlo Uncertainty
# ============================================================================

print("\n[4/6] Running Monte Carlo uncertainty...")

mc_scenarios = ['S2_video_stream']
mc_results = {}

for scenario_id in mc_scenarios:
    print(f"  Running Monte Carlo for {scenario_id} (n=200)...")
    try:
        u_func = get_scenario(scenario_id)
        mc_result = monte_carlo_tte(u_func, initial_SOC=0.8, t_max=7200,
                                     n_samples=200, seed=42)
        mc_results[scenario_id] = mc_result
        print(f"    Mean TTE: {mc_result.tte_mean/3600:.2f}h")
        print(f"    95% CI: [{mc_result.tte_p5/3600:.2f}, {mc_result.tte_p95/3600:.2f}]h")
    except Exception as e:
        print(f"    ERROR: {e}")

# ============================================================================
# 5. Generate All Figures
# ============================================================================

print("\n[5/6] Generating figures...")

# 5a. Scenario time series for each scenario
for scenario_id, result in scenario_results.items():
    print(f"  Generating time series for {scenario_id}...")
    try:
        plot_soc_voltage_temp(result, scenario_id, save_path=output_dir)
        plot_power_breakdown(result, scenario_id, save_path=output_dir)
    except Exception as e:
        print(f"    ERROR: {e}")

# 5b. Multi-scenario summary
print("  Generating multi-scenario summary...")
try:
    plot_multi_scenario_summary(scenario_results, save_path=output_dir)
except Exception as e:
    print(f"    ERROR: {e}")

# 5c. Version comparison
print("  Generating version comparison...")
try:
    plot_version_comparison(version_results, compare_scenario, save_path=output_dir)
except Exception as e:
    print(f"    ERROR: {e}")

# 5d. Sensitivity plots
for scenario_id, results in sensitivity_results.items():
    print(f"  Generating sensitivity plot for {scenario_id}...")
    try:
        plot_sensitivity(results, scenario_id, save_path=output_dir)
    except Exception as e:
        print(f"    ERROR: {e}")

# 5e. Monte Carlo plots
for scenario_id, result in mc_results.items():
    print(f"  Generating Monte Carlo plot for {scenario_id}...")
    try:
        plot_monte_carlo(result, scenario_id, save_path=output_dir)
    except Exception as e:
        print(f"    ERROR: {e}")

# ============================================================================
# 6. Save Results Summary
# ============================================================================

print("\n[6/6] Saving results summary...")

summary = {
    'scenarios': {},
    'version_comparison': {},
    'sensitivity_top5': {},
    'monte_carlo': {},
}

# Scenario results
for scenario_id, result in scenario_results.items():
    summary['scenarios'][scenario_id] = {
        'TTE_hours': result.TTE / 3600,
        'final_SOC': result.final_SOC,
        'final_voltage': result.final_voltage,
        'depletion_reason': result.depletion_reason,
        'avg_power_W': float(np.mean(result.P_total)),
    }

# Version comparison
for version, result in version_results.items():
    summary['version_comparison'][version] = {
        'TTE_hours': result.TTE / 3600,
        'final_SOC': result.final_SOC,
    }

# Sensitivity top 5
for scenario_id, results in sensitivity_results.items():
    top_k = get_top_k_sensitivity(results, k=5)
    summary['sensitivity_top5'][scenario_id] = [
        {'parameter': r.parameter, 'elasticity': r.elasticity}
        for r in top_k
    ]

# Monte Carlo
for scenario_id, result in mc_results.items():
    summary['monte_carlo'][scenario_id] = {
        'mean_hours': result.tte_mean / 3600,
        'std_hours': result.tte_std / 3600,
        'p5_hours': result.tte_p5 / 3600,
        'p95_hours': result.tte_p95 / 3600,
    }

# Save summary
summary_path = Path("/data1/userdata/zqwang/MCM/results/simulation_summary.json")
summary_path.parent.mkdir(exist_ok=True)
with open(summary_path, 'w') as f:
    json.dump(summary, f, indent=2)

print(f"  Summary saved to {summary_path}")

# ============================================================================
# Final Summary
# ============================================================================

print("\n" + "=" * 70)
print("SIMULATION COMPLETE")
print("=" * 70)

print("\nScenario Results (80% initial SOC):")
print(f"{'Scenario':<25} {'TTE (h)':<12} {'Final SOC':<12} {'Status'}")
print("-" * 70)
for scenario_id, result in scenario_results.items():
    tte_h = result.TTE / 3600
    soc_pct = result.final_SOC * 100
    status = result.depletion_reason
    print(f"{scenario_id:<25} {tte_h:>10.2f}   {soc_pct:>10.1f}%   {status}")

print(f"\nFigures saved to: {output_dir}")
print(f"Results saved to: {summary_path}")

print("\nKey Findings:")
print(f"  • Longest battery life: {max(scenario_results.items(), key=lambda x: x[1].TTE)[0]}")
print(f"  • Shortest battery life: {min(scenario_results.items(), key=lambda x: x[1].TTE)[0]}")

print("\nNext steps:")
print("  1. Review figures in /data1/userdata/zqwang/MCM/figures/")
print("  2. Use results for paper writing")
print("  3. Generate additional analysis as needed")
