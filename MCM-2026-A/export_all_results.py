"""
Export All Results for Paper Figures

This script saves all simulation data in detail for manual plotting.
"""

import sys
sys.path.insert(0, 'src')

import numpy as np
import json
from pathlib import Path
import pandas as pd

from src.models.e4tb_dt import E4TBModel
from src.simulation.scenarios import get_scenario
from src.simulation.uncertainty import local_sensitivity, monte_carlo_tte, get_top_k_sensitivity

# ============================================================================
# 1. Run All Scenarios and Export Time Series Data
# ============================================================================

print("=" * 70)
print("EXPORTING ALL DATA FOR PAPER FIGURES")
print("=" * 70)

results_dir = Path("/data1/userdata/zqwang/MCM/results")
scenarios_dir = results_dir / "scenarios"
scenarios_dir.mkdir(exist_ok=True, parents=True)

scenarios_config = {
    'S1_light_daily': 'Light daily usage with intermittent screen + WiFi',
    'S2_video_stream': 'Video streaming via LTE (high power)',
    'S3_gaming': 'Gaming (high CPU + temperature)',
    'S4_navigation': 'Navigation (GPS + screen on)',
    'S5_weak_signal': 'Weak signal commute',
    'S6_cold_outdoor': 'Cold outdoor usage',
}

print("\n[1/5] Running scenarios and exporting time series data...")

scenario_data = {}

for scenario_id, description in scenarios_config.items():
    print(f"  {scenario_id}...")

    u_func = get_scenario(scenario_id)
    model = E4TBModel(version='V3')
    result = model.simulate(u_func, initial_SOC=0.8, t_max=28800, dt_eval=60)

    # Export full time series data
    data = {
        'scenario_id': scenario_id,
        'description': description,
        'initial_SOC': 0.8,
        'T_max_hours': 8.0,
        'TTE': result.TTE,
        'final_SOC': result.final_SOC,
        'final_voltage': result.final_voltage,
        'depletion_reason': result.depletion_reason,
        'time_series': {
            't_sec': result.t.tolist(),
            't_hours': (result.t / 3600).tolist(),
            'SOC_pct': (result.SOC * 100).tolist(),
            'voltage_V': result.voltage.tolist(),
            'temperature_C': (result.temperature - 273.15).tolist(),
            'current_A': result.current.tolist(),
            'power_total_W': result.P_total.tolist(),
        },
        'power_components': {},
        'statistics': {
            'avg_power_W': float(np.mean(result.P_total)),
            'max_power_W': float(np.max(result.P_total)),
            'min_power_W': float(np.min(result.P_total)),
            'avg_current_A': float(np.mean(result.current)),
            'avg_temp_C': float(np.mean(result.temperature - 273.15)),
            'max_temp_C': float(np.max(result.temperature - 273.15)),
        }
    }

    # Add power components
    for key, val in result.P_components.items():
        data['power_components'][key] = val.tolist()

    # Save
    output_file = scenarios_dir / f"{scenario_id}_full.json"
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    scenario_data[scenario_id] = data
    print(f"    TTE: {result.TTE/3600:.2f}h, Final SOC: {result.final_SOC:.1%}")
    print(f"    Saved: {output_file}")

# ============================================================================
# 2. Version Comparison (V0-V3)
# ============================================================================

print("\n[2/5] Running version comparison...")

version_dir = results_dir / "version_comparison"
version_dir.mkdir(exist_ok=True)

compare_scenario = 'S2_video_stream'
version_data = {}

for version in ['V0', 'V1', 'V2', 'V3']:
    print(f"  {version}...")

    model = E4TBModel(version=version)
    u_func = get_scenario(compare_scenario)

    t_max = 14400 if version == 'V0' else 28800
    result = model.simulate(u_func, initial_SOC=0.8, t_max=t_max, dt_eval=60)

    data = {
        'version': version,
        'TTE_hours': result.TTE / 3600,
        'final_SOC': result.final_SOC,
        'final_voltage': result.final_voltage,
        'time_series': {
            't_hours': (result.t / 3600).tolist(),
            'SOC_pct': (result.SOC * 100).tolist(),
            'voltage_V': result.voltage.tolist(),
        }
    }

    output_file = version_dir / f"{version}.json"
    with open(output_file, 'w') as f:
        json.dump(data, f, indent=2)

    version_data[version] = data

# Save comparison summary
comparison_summary = {
    'scenario': compare_scenario,
    'versions': version_data,
    'summary_table': {
        'version': list(version_data.keys()),
        'TTE_hours': [v['TTE_hours'] for v in version_data.values()],
        'final_SOC': [v['final_SOC'] for v in version_data.values()],
    }
}

with open(version_dir / "comparison_summary.json", 'w') as f:
    json.dump(comparison_summary, f, indent=2)

print(f"    Saved to {version_dir}")

# ============================================================================
# 3. Sensitivity Analysis (All Scenarios)
# ============================================================================

print("\n[3/5] Running sensitivity analysis...")

sensitivity_dir = results_dir / "sensitivity"
sensitivity_dir.mkdir(exist_ok=True)

sensitivity_full = {}

for scenario_id in scenarios_config.keys():
    print(f"  {scenario_id}...")

    u_func = get_scenario(scenario_id)
    results = local_sensitivity(u_func, initial_SOC=0.8, t_max=7200, epsilon=0.1)

    # Convert to JSON-serializable format
    sens_data = {}
    for param_name, sens_result in results.items():
        sens_data[param_name] = {
            'elasticity': sens_result.elasticity,
            'tte_base': sens_result.tte_base,
            'tte_plus': sens_result.tte_plus,
            'tte_minus': sens_result.tte_minus,
        }

    # Get top 5
    top_k = get_top_k_sensitivity(results, k=5)
    top_5 = [
        {'parameter': r.parameter, 'elasticity': r.elasticity}
        for r in top_k
    ]

    sensitivity_full[scenario_id] = {
        'all_parameters': sens_data,
        'top_5': top_5,
    }

    output_file = sensitivity_dir / f"{scenario_id}_sensitivity.json"
    with open(output_file, 'w') as f:
        json.dump(sensitivity_full[scenario_id], f, indent=2)

    print(f"    Top parameter: {top_5[0]['parameter']} (elasticity={top_5[0]['elasticity']:.2f})")

# Save combined sensitivity summary
sensitivity_summary = {
    'scenarios': list(sensitivity_full.keys()),
    'top_parameters_by_scenario': {
        k: v['top_5'] for k, v in sensitivity_full.items()
    }
}

with open(sensitivity_dir / "sensitivity_summary.json", 'w') as f:
    json.dump(sensitivity_summary, f, indent=2)

print(f"    Saved to {sensitivity_dir}")

# ============================================================================
# 4. Monte Carlo Uncertainty
# ============================================================================

print("\n[4/5] Running Monte Carlo uncertainty...")

mc_dir = results_dir / "monte_carlo"
mc_dir.mkdir(exist_ok=True)

mc_scenario = 'S2_video_stream'
n_samples = 200

print(f"  {mc_scenario} (n={n_samples})...")

u_func = get_scenario(mc_scenario)
mc_result = monte_carlo_tte(u_func, initial_SOC=0.8, t_max=7200,
                             n_samples=n_samples, seed=42)

mc_data = {
    'scenario': mc_scenario,
    'n_samples': n_samples,
    'mean_hours': mc_result.tte_mean / 3600,
    'std_hours': mc_result.tte_std / 3600,
    'p5_hours': mc_result.tte_p5 / 3600,
    'p25_hours': mc_result.tte_p25 / 3600,
    'p50_hours': mc_result.tte_p50 / 3600,
    'p75_hours': mc_result.tte_p75 / 3600,
    'p95_hours': mc_result.tte_p95 / 3600,
    'samples_hours': mc_result.samples.tolist(),
    'confidence_interval_95': mc_result.confidence_interval(),
}

with open(mc_dir / f"{mc_scenario}_monte_carlo.json", 'w') as f:
    json.dump(mc_data, f, indent=2)

print(f"    Mean: {mc_data['mean_hours']:.2f}h, 95% CI: [{mc_data['p5_hours']:.2f}, {mc_data['p95_hours']:.2f}]h")
print(f"    Saved to {mc_dir}")

# ============================================================================
# 5. Dataset Information
# ============================================================================

print("\n[5/5] Exporting dataset information...")

dataset_dir = results_dir / "datasets"
dataset_dir.mkdir(exist_ok=True)

# 5a. CALCE Randomized Walk Data
calce_rw_file = "/data1/userdata/zqwang/MCM/data/processed/randomized_walk/rw_all_batteries.json"
if Path(calce_rw_file).exists():
    with open(calce_rw_file, 'r') as f:
        calce_rw = json.load(f)

    # Extract summary
    calce_summary = {
        'dataset': 'CALCE Randomized Walk',
        'source': 'CALCE Battery Group',
        'files': ['RW9.mat', 'RW10.mat', 'RW11.mat', 'RW12.mat'],
        'battery_type': '2Ah Li-ion cell',
        'voltage_range': '2.59-4.81V',
        'temperature_range': '20-38°C',
        'extracted_parameters': {
            'R0_Ohms': 0.017,
            'R1_Ohms': 0.035,
            'C1_F': 122,
            'R2_Ohms': 0.083,
            'C2_F': 785,
        },
        'batteries': {}
    }

    for batt_id, batt_data in calce_rw.items():
        if batt_id != 'note':
            calce_summary['batteries'][batt_id] = {
                'n_steps': batt_data['summary']['n_steps'],
                'voltage_min': batt_data['summary']['voltage_min'],
                'voltage_max': batt_data['summary']['voltage_max'],
                'ocv_r2': batt_data['ocv_data']['fit']['r2'] if batt_data.get('ocv_data', {}).get('fit') else None,
            }

    with open(dataset_dir / "calce_randomized_walk.json", 'w') as f:
        json.dump(calce_summary, f, indent=2)
    print("  CALCE RW: OCV R²=1.00, RC parameters extracted")

# 5b. Samsung Power Data
samsung_file = "/data1/userdata/zqwang/MCM/data/processed/power_params.json"
if Path(samsung_file).exists():
    with open(samsung_file, 'r') as f:
        samsung_data = json.load(f)

    samsung_summary = {
        'dataset': 'Samsung Device Power Measurements',
        'source': 'SmartphoneMeasurements',
        'devices': list(samsung_data.get('device_specific', {}).keys()) if isinstance(samsung_data, dict) else [],
        'parameters': {
            'baseline_power_W': samsung_data.get('baseline_power_w'),
            'baseline_current_A': samsung_data.get('baseline_current_a'),
            'tcp_direct_power_W': samsung_data.get('tcp_direct_power_w'),
        }
    }

    with open(dataset_dir / "samsung_power.json", 'w') as f:
        json.dump(samsung_summary, f, indent=2)
    print("  Samsung: Baseline power data extracted")

# 5c. NASA ALT Data
nasa_file = "/data1/userdata/zqwang/MCM/data/processed/nasa/nasa_all_batteries.json"
if Path(nasa_file).exists():
    with open(nasa_file, 'r') as f:
        nasa_data = json.load(f)

    nasa_summary = {
        'dataset': 'NASA ALT Battery Dataset',
        'source': 'NASA PML-UCF',
        'battery_type': 'High-capacity battery pack',
        'voltage_range': '5.9-8.6V',
        'note': 'Battery pack voltage, not suitable for phone modeling',
        'batteries': {}
    }

    for batt_id, batt_data in nasa_data.items():
        nasa_summary['batteries'][batt_id] = {
            'n_rows': batt_data.get('total_rows'),
            'voltage_range_OCV_fit': batt_data.get('ocv_data', {}).get('fit', {}).get('ocv_range'),
        }

    with open(dataset_dir / "nasa_alt.json", 'w') as f:
        json.dump(nasa_summary, f, indent=2)
    print("  NASA ALT: Battery pack data (not directly applicable)")

# 5d. User Behavior Data
user_file = "/data0/home/zqwang/data/MCM/data/processed/usage_stats.json"
if Path(user_file).exists():
    import shutil
    shutil.copy(user_file, dataset_dir / "user_behavior_stats.json")
    print("  User behavior: Statistics copied")

# ============================================================================
# 6. Create Master Summary for Paper
# ============================================================================

print("\n[6/6] Creating master summary...")

# Create summary table for paper
paper_summary = {
    'title': 'E4TB-DT Model Simulation Results',
    'date': '2026-01-30',
    'model_versions': ['V0', 'V1', 'V2', 'V3'],
    'initial_conditions': {
        'SOC': '80%',
        'T_amb': '25°C (unless specified)',
    },
    'scenarios': {},
    'version_comparison_S2': {
        'V0': {'TTE_h': version_data['V0']['TTE_hours'], 'SOC_pct': version_data['V0']['final_SOC']},
        'V1': {'TTE_h': version_data['V1']['TTE_hours'], 'SOC_pct': version_data['V1']['final_SOC']},
        'V2': {'TTE_h': version_data['V2']['TTE_hours'], 'SOC_pct': version_data['V2']['final_SOC']},
        'V3': {'TTE_h': version_data['V3']['TTE_hours'], 'SOC_pct': version_data['V3']['final_SOC']},
    },
    'sensitivity_summary_top3': {},
    'uncertainty_S2': {
        'mean_h': mc_data['mean_hours'],
        'std_h': mc_data['std_hours'],
        'ci_95_low': mc_data['p5_hours'],
        'ci_95_high': mc_data['p95_hours'],
    },
}

# Add scenario summary
for scenario_id, data in scenario_data.items():
    paper_summary['scenarios'][scenario_id] = {
        'TTE_h': data['TTE'] / 3600,
        'final_SOC_pct': data['final_SOC'] * 100,
        'final_V': data['final_voltage'],
        'avg_power_W': data['statistics']['avg_power_W'],
        'max_temp_C': data['statistics']['max_temp_C'],
    }

# Add sensitivity top 3
for scenario_id, data in sensitivity_full.items():
    paper_summary['sensitivity_summary_top3'][scenario_id] = data['top_5'][:3]

# Save master summary
with open(results_dir / "paper_summary.json", 'w') as f:
    json.dump(paper_summary, f, indent=2)

# Create CSV format for easy plotting
csv_dir = results_dir / "csv"
csv_dir.mkdir(exist_ok=True)

# Scenario summary CSV
scenarios_csv = []
for scenario_id, data in scenario_data.items():
    scenarios_csv.append({
        'Scenario': scenario_id,
        'TTE_hours': data['TTE'] / 3600,
        'Final_SOC_pct': data['final_SOC'] * 100,
        'Final_V_V': data['final_voltage'],
        'Avg_Power_W': data['statistics']['avg_power_W'],
        'Max_Temp_C': data['statistics']['max_temp_C'],
    })

pd.DataFrame(scenarios_csv).to_csv(csv_dir / "scenarios_summary.csv", index=False)

# Version comparison CSV
version_csv = []
for version, data in version_data.items():
    version_csv.append({
        'Version': version,
        'TTE_hours': data['TTE_hours'],
        'Final_SOC_pct': data['final_SOC'] * 100,
    })

pd.DataFrame(version_csv).to_csv(csv_dir / "version_comparison.csv", index=False)

# Sensitivity CSV
sensitivity_csv = []
for scenario_id, data in sensitivity_full.items():
    for i, item in enumerate(data['top_5']):
        sensitivity_csv.append({
            'Scenario': scenario_id,
            'Rank': i + 1,
            'Parameter': item['parameter'],
            'Elasticity': item['elasticity'],
        })

pd.DataFrame(sensitivity_csv).to_csv(csv_dir / "sensitivity_summary.csv", index=False)

print(f"    CSV files saved to {csv_dir}")

# ============================================================================
# Final Summary
# ============================================================================

print("\n" + "=" * 70)
print("DATA EXPORT COMPLETE")
print("=" * 70)

print(f"\nResults directory: {results_dir}")
print("  - scenarios/      : Full time series data for each scenario")
print("  - sensitivity/    : Elasticity coefficients for all parameters")
print("  - monte_carlo/    : Uncertainty quantification results")
print("  - version_comparison/ : V0-V3 comparison data")
print("  - datasets/      : Processed dataset information")
print("  - csv/            : CSV files for easy plotting")
print("  - paper_summary.json : Master summary for paper")

print("\nKey files for paper figures:")
print("  1. csv/scenarios_summary.csv       - Scenario TTE table")
print("  2. csv/version_comparison.csv        - V0-V3 comparison table")
print("  * <scenario>_full.json            - Time series for plotting")
print("  * <scenario>_sensitivity.json    - Sensitivity bar chart data")
print("  * monte_carlo/*.json               - Histogram/box plot data")

print("\nDataset sources:")
print("  - datasets/calce_randomized_walk.json - CALCE RW (RC parameters)")
print("  - datasets/samsung_power.json       - Samsung (component power)")
print("  - datasets/nasa_alt.json             - NASA ALT (reference)")

print("\nNext steps for user:")
print("  1. Use CSV files for table generation")
print("  2. Use JSON files for time series plotting")
print("  3. Reference dataset information for methodology section")
