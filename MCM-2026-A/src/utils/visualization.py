"""
Visualization Utilities for E4TB-DT

This module provides functions to generate all required figures:
1. SOC(t), V(t), T(t) curves
2. Power breakdown stacked plots
3. TTE tables
4. Sensitivity bar charts
5. Monte Carlo uncertainty plots
6. V0-V3 comparison plots
7. Tail/Recovery ablation plots
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.gridspec import GridSpec
import seaborn as sns
from typing import Optional, Dict
from pathlib import Path

# Set style
sns.set_style('whitegrid')
plt.rcParams['figure.dpi'] = 100
plt.rcParams['savefig.dpi'] = 300
plt.rcParams['font.size'] = 10


# ============================================================================
# Basic Plot Setup
# ============================================================================

def setup_figure(figsize=(10, 6), nrows=1, ncols=1):
    """Setup figure with consistent styling."""
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    if nrows == 1 and ncols == 1:
        axes = np.array([axes])
    return fig, axes


def save_figure(fig, name: str, output_dir: Optional[Path] = None):
    """Save figure to file."""
    if output_dir is None:
        output_dir = Path.cwd() / "figures"
    output_dir.mkdir(parents=True, exist_ok=True)
    filepath = output_dir / f"{name}.png"
    fig.savefig(filepath, bbox_inches='tight')
    print(f"Saved: {filepath}")


# ============================================================================
# SOC/Voltage/Temperature Plots
# ============================================================================

def plot_soc_voltage_temp(result, scenario_name: str = "Scenario",
                         save_path: Optional[Path] = None):
    """
    Plot SOC, voltage, and temperature curves.

    Parameters
    ----------
    result : SimulationResult
        Simulation result
    scenario_name : str
        Scenario name for title
    save_path : Path, optional
        Path to save figure
    """
    fig = plt.figure(figsize=(12, 8))
    gs = GridSpec(3, 1, figure=fig, hspace=0.3)

    t_hours = result.t / 3600

    # SOC
    ax1 = fig.add_subplot(gs[0])
    ax1.plot(t_hours, result.SOC * 100, 'b-', linewidth=2)
    ax1.set_ylabel('SOC (%)')
    ax1.set_ylim(0, 105)
    ax1.set_title(f'{scenario_name}: Battery State Evolution')
    ax1.grid(True, alpha=0.3)

    # Voltage
    ax2 = fig.add_subplot(gs[1])
    ax2.plot(t_hours, result.voltage, 'r-', linewidth=2)
    ax2.axhline(y=3.3, color='r', linestyle='--', alpha=0.5, label='Cutoff')
    ax2.set_ylabel('Voltage (V)')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # Temperature
    ax3 = fig.add_subplot(gs[2])
    t_celsius = result.temperature - 273.15
    ax3.plot(t_hours, t_celsius, 'g-', linewidth=2)
    ax3.set_ylabel('Temperature (°C)')
    ax3.set_xlabel('Time (hours)')
    ax3.grid(True, alpha=0.3)

    if save_path:
        save_figure(fig, f"{scenario_name.replace(' ', '_')}_state_curves")

    return fig


# ============================================================================
# Power Breakdown Stacked Plot
# ============================================================================

def plot_power_breakdown(result, scenario_name: str = "Scenario",
                        save_path: Optional[Path] = None):
    """
    Plot power breakdown as stacked area chart.

    Parameters
    ----------
    result : SimulationResult
        Simulation result
    scenario_name : str
        Scenario name
    save_path : Path, optional
        Path to save figure
    """
    fig, ax = setup_figure(figsize=(10, 6))

    t_hours = result.t / 3600

    # Stack components
    components = ['base', 'screen', 'cpu', 'network', 'gps', 'background']
    colors = ['#CCCCCC', '#3498db', '#e74c3c', '#2ecc71', '#f39c12', '#9b59b6']

    bottom = np.zeros_like(result.t)
    for comp, color in zip(components, colors):
        ax.fill_between(t_hours, bottom, bottom + result.P_components[comp],
                       label=comp.capitalize(), color=color, alpha=0.7)
        bottom += result.P_components[comp]

    ax.set_xlabel('Time (hours)')
    ax.set_ylabel('Power (W)')
    ax.set_title(f'{scenario_name}: Power Breakdown')
    ax.legend(loc='upper right')
    ax.grid(True, alpha=0.3)
    ax.set_ylim(0, max(result.P_total) * 1.1)

    if save_path:
        save_figure(fig, f"{scenario_name.replace(' ', '_')}_power_breakdown")

    return fig


# ============================================================================
# TTE Table Plot
# ============================================================================

def plot_tte_table(results: dict, scenario_names: Optional[list] = None,
                  save_path: Optional[Path] = None):
    """
    Create TTE comparison table/heatmap.

    Parameters
    ----------
    results : dict
        {scenario_name: {initial_SOC: SimulationResult}}
    scenario_names : list, optional
        Scenario names (in order)
    save_path : Path, optional
        Path to save figure
    """
    if scenario_names is None:
        scenario_names = list(results.keys())

    # Extract TTE data
    soc_levels = sorted({k for v in results.values() for k in v.keys()
                        if 'SOC=' in k})

    tte_matrix = np.zeros((len(scenario_names), len(soc_levels)))

    for i, scenario in enumerate(scenario_names):
        for j, soc in enumerate(soc_levels):
            if soc in results.get(scenario, {}):
                tte_matrix[i, j] = results[scenario][soc].TTE / 3600

    fig, ax = setup_figure(figsize=(8, 6))

    im = ax.imshow(tte_matrix, cmap='YlOrRd_r', aspect='auto')

    # Set ticks
    ax.set_xticks(np.arange(len(soc_levels)))
    ax.set_yticks(np.arange(len(scenario_names)))
    ax.set_xticklabels([s.replace('SOC=', '') for s in soc_levels])
    ax.set_yticklabels([s.replace('_', ' ').title() for s in scenario_names])

    # Add text annotations
    for i in range(len(scenario_names)):
        for j in range(len(soc_levels)):
            text = ax.text(j, i, f'{tte_matrix[i, j]:.1f}',
                          ha="center", va="center", color="black", fontsize=9)

    ax.set_xlabel('Initial SOC')
    ax.set_ylabel('Scenario')
    ax.set_title('Time-to-Empty (hours)')

    cbar = plt.colorbar(im, ax=ax)
    cbar.set_label('TTE (hours)')

    plt.tight_layout()

    if save_path:
        save_figure(fig, "tte_comparison_table")

    return fig


# ============================================================================
# Sensitivity Bar Chart
# ============================================================================

def plot_sensitivity(sensitivity_results: dict, scenario_name: str = "Scenario",
                    top_k: int = 8, save_path: Optional[Path] = None):
    """
    Plot sensitivity analysis results as bar chart.

    Parameters
    ----------
    sensitivity_results : dict
        {parameter_name: SensitivityResult}
    scenario_name : str
        Scenario name
    top_k : int
        Number of top parameters to show
    save_path : Path, optional
        Path to save figure
    """
    # Sort by absolute elasticity
    sorted_results = sorted(sensitivity_results.values(),
                          key=lambda x: abs(x.elasticity),
                          reverse=True)[:top_k]

    params = [r.parameter for r in sorted_results]
    elasticities = [r.elasticity for r in sorted_results]

    fig, ax = setup_figure(figsize=(10, 6))

    colors = ['green' if e < 0 else 'red' for e in elasticities]
    bars = ax.barh(params, elasticities, color=colors, alpha=0.7)

    ax.set_xlabel('Elasticity Coefficient')
    ax.set_title(f'{scenario_name}: Parameter Sensitivity (Top {top_k})')
    ax.axvline(x=0, color='black', linestyle='-', linewidth=0.5)
    ax.grid(True, alpha=0.3, axis='x')

    # Add legend
    red_patch = mpatches.Patch(color='red', alpha=0.7, label='Positive (+)')
    green_patch = mpatches.Patch(color='green', alpha=0.7, label='Negative (-)')
    ax.legend(handles=[red_patch, green_patch], loc='lower right')

    plt.tight_layout()

    if save_path:
        save_figure(fig, f"{scenario_name.replace(' ', '_')}_sensitivity")

    return fig


# ============================================================================
# Monte Carlo Uncertainty Plot
# ============================================================================

def plot_monte_carlo(mc_result, scenario_name: str = "Scenario",
                     save_path: Optional[Path] = None):
    """
    Plot Monte Carlo uncertainty results.

    Parameters
    ----------
    mc_result : MCResult
        Monte Carlo results
    scenario_name : str
        Scenario name
    save_path : Path, optional
        Path to save figure
    """
    fig, axes = setup_figure(figsize=(12, 4), nrows=1, ncols=2)

    # Histogram
    ax1 = axes[0]
    tte_hours = mc_result.samples / 3600
    ax1.hist(tte_hours, bins=30, color='steelblue', alpha=0.7, edgecolor='black')
    ax1.axvline(mc_result.tte_mean / 3600, color='red', linestyle='--',
               linewidth=2, label=f'Mean: {mc_result.tte_mean/3600:.2f}h')
    ax1.axvline(mc_result.tte_p5 / 3600, color='green', linestyle=':',
               linewidth=1.5, label=f'95% CI')
    ax1.axvline(mc_result.tte_p95 / 3600, color='green', linestyle=':',
               linewidth=1.5)
    ax1.set_xlabel('Time-to-Empty (hours)')
    ax1.set_ylabel('Frequency')
    ax1.set_title(f'{scenario_name}: TTE Distribution')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Box plot with statistics
    ax2 = axes[1]
    bp = ax2.boxplot([tte_hours], vert=True, patch_artist=True,
                      labels=['TTE'])
    bp['boxes'][0].set_facecolor('steelblue')
    bp['boxes'][0].set_alpha(0.7)

    # Add statistics text
    stats_text = f"Mean: {mc_result.tte_mean/3600:.2f}h\n"
    stats_text += f"Std: {mc_result.tte_std/3600:.2f}h\n"
    stats_text += f"Median: {mc_result.tte_p50/3600:.2f}h\n"
    stats_text += f"95% CI: [{mc_result.tte_p5/3600:.2f}, {mc_result.tte_p95/3600:.2f}]h"
    ax2.text(1.1, 0.5, stats_text, transform=ax2.transData, va='center')

    ax2.set_ylabel('TTE (hours)')
    ax2.set_title(f'{scenario_name}: Uncertainty Statistics')
    ax2.grid(True, alpha=0.3, axis='y')

    plt.tight_layout()

    if save_path:
        save_figure(fig, f"{scenario_name.replace(' ', '_')}_monte_carlo")

    return fig


# ============================================================================
# Version Comparison Plot (V0-V3)
# ============================================================================

def plot_version_comparison(results: dict, scenario_name: str = "Scenario",
                           save_path: Optional[Path] = None):
    """
    Compare V0-V3 model versions.

    Parameters
    ----------
    results : dict
        {version: SimulationResult}
    scenario_name : str
        Scenario name
    save_path : Path, optional
        Path to save figure
    """
    fig, axes = setup_figure(figsize=(14, 4), nrows=1, ncols=3)

    versions = ['V0', 'V1', 'V2', 'V3']
    colors = ['#888888', '#3498db', '#2ecc71', '#e74c3c']

    # SOC comparison
    ax1 = axes[0]
    for version, color in zip(versions, colors):
        if version in results:
            t_hours = results[version].t / 3600
            ax1.plot(t_hours, results[version].SOC * 100,
                    color=color, linewidth=2, label=version)
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('SOC (%)')
    ax1.set_title('SOC Comparison')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Voltage comparison
    ax2 = axes[1]
    for version, color in zip(versions, colors):
        if version in results:
            t_hours = results[version].t / 3600
            ax2.plot(t_hours, results[version].voltage,
                    color=color, linewidth=2, label=version)
    ax2.axhline(y=3.3, color='r', linestyle='--', alpha=0.5, label='Cutoff')
    ax2.set_xlabel('Time (hours)')
    ax2.set_ylabel('Voltage (V)')
    ax2.set_title('Voltage Comparison')
    ax2.legend()
    ax2.grid(True, alpha=0.3)

    # TTE comparison
    ax3 = axes[2]
    tte_values = [results[v].TTE / 3600 for v in versions if v in results]
    ax3.bar(versions[:len(tte_values)], tte_values, color=colors[:len(tte_values)], alpha=0.7)
    ax3.set_ylabel('TTE (hours)')
    ax3.set_title('TTE Comparison')
    ax3.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'{scenario_name}: Model Version Comparison', y=1.02)
    plt.tight_layout()

    if save_path:
        save_figure(fig, f"{scenario_name.replace(' ', '_')}_version_comparison")

    return fig


# ============================================================================
# Ablation Study Plot
# ============================================================================

def plot_ablation(ablation_results: dict, scenario_name: str = "Scenario",
                 save_path: Optional[Path] = None):
    """
    Plot tail and recovery ablation study results.

    Parameters
    ----------
    ablation_results : dict
        {'Full V3': result, 'No Tail': result, 'No KiBaM': result}
    scenario_name : str
        Scenario name
    save_path : Path, optional
        Path to save figure
    """
    fig, axes = setup_figure(figsize=(12, 4), nrows=1, ncols=3)

    configs = list(ablation_results.keys())
    colors = ['#2ecc71', '#e74c3c', '#f39c12']

    # SOC comparison
    ax1 = axes[0]
    for config, color in zip(configs, colors):
        if config in ablation_results:
            t_hours = ablation_results[config].t / 3600
            ax1.plot(t_hours, ablation_results[config].SOC * 100,
                    color=color, linewidth=2, label=config)
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('SOC (%)')
    ax1.set_title('Ablation: SOC Curves')
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # TTE bar chart
    ax2 = axes[1]
    tte_values = [ablation_results[c].TTE / 3600 for c in configs if c in ablation_results]
    ax2.bar(range(len(tte_values)), tte_values, color=colors[:len(tte_values)], alpha=0.7)
    ax2.set_xticks(range(len(configs)))
    ax2.set_xticklabels([c.replace(' ', '\n') for c in configs[:len(tte_values)]], fontsize=8)
    ax2.set_ylabel('TTE (hours)')
    ax2.set_title('Ablation: TTE Comparison')
    ax2.grid(True, alpha=0.3, axis='y')

    # Improvement from full model
    ax3 = axes[2]
    full_tte = ablation_results.get('Full V3')
    if full_tte:
        improvements = {}
        for config in ['No Tail', 'No KiBaM']:
            if config in ablation_results:
                diff = ablation_results[config].TTE - full_tte.TTE
                pct = (diff / full_tte.TTE) * 100
                improvements[config] = pct

        if improvements:
            ax3.bar(improvements.keys(), improvements.values(),
                   color=['#e74c3c', '#f39c12'], alpha=0.7)
            ax3.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
            ax3.set_ylabel('TTE Difference (%)')
            ax3.set_title('Impact of Removing Feature')
            ax3.grid(True, alpha=0.3, axis='y')

    plt.suptitle(f'{scenario_name}: Tail & Recovery Ablation Study', y=1.02)
    plt.tight_layout()

    if save_path:
        save_figure(fig, f"{scenario_name.replace(' ', '_')}_ablation")

    return fig


# ============================================================================
# Multi-Scenario Summary Plot
# ============================================================================

def plot_multi_scenario_summary(results: dict, save_path: Optional[Path] = None):
    """
    Create summary plot for all scenarios.

    Parameters
    ----------
    results : dict
        {scenario_name: SimulationResult} for initial_SOC=0.8
    save_path : Path, optional
        Path to save figure
    """
    fig = plt.figure(figsize=(14, 10))
    gs = GridSpec(3, 2, figure=fig, hspace=0.3, wspace=0.3)

    scenarios = list(results.keys())

    # TTE bar chart
    ax1 = fig.add_subplot(gs[0, :])
    tte_values = [results[s].TTE / 3600 for s in scenarios]
    colors = plt.cm.viridis(np.linspace(0, 1, len(scenarios)))
    bars = ax1.bar(range(len(scenarios)), tte_values, color=colors, alpha=0.7)
    ax1.set_xticks(range(len(scenarios)))
    ax1.set_xticklabels([s.replace('_', ' ').title() for s in scenarios], rotation=45, ha='right')
    ax1.set_ylabel('TTE (hours)')
    ax1.set_title('Time-to-Empty Comparison (SOC=80%)')
    ax1.grid(True, alpha=0.3, axis='y')

    # Add value labels on bars
    for bar, val in zip(bars, tte_values):
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height,
                f'{val:.1f}h', ha='center', va='bottom', fontsize=8)

    # Final SOC pie chart
    ax2 = fig.add_subplot(gs[1, 0])
    final_soc_values = [results[s].final_SOC * 100 for s in scenarios]
    wedges, texts, autotexts = ax2.pie(final_soc_values, labels=scenarios, autopct='%0.0f%%',
                                        colors=colors, startangle=90)
    ax2.set_title('Remaining SOC at Depletion')

    # Average power
    ax3 = fig.add_subplot(gs[1, 1])
    avg_powers = [np.mean(results[s].P_total) for s in scenarios]
    ax3.barh(range(len(scenarios)), avg_powers, color=colors, alpha=0.7)
    ax3.set_yticks(range(len(scenarios)))
    ax3.set_yticklabels([s.replace('_', ' ').title() for s in scenarios])
    ax3.set_xlabel('Average Power (W)')
    ax3.set_title('Average Power Consumption')
    ax3.grid(True, alpha=0.3, axis='x')

    # Temperature range
    ax4 = fig.add_subplot(gs[2, 0])
    temp_ranges = [(results[s].temperature.max() - 273.15,
                    (results[s].temperature.min() - 273.15))
                   for s in scenarios]
    temp_max = [tr[0] for tr in temp_ranges]
    temp_min = [tr[1] for tr in temp_ranges]
    ax4.barh(range(len(scenarios)), temp_max, color='#e74c3c', alpha=0.7, label='Max')
    ax4.barh(range(len(scenarios)), temp_min, left=0, color='#3498db', alpha=0.7, label='Min')
    ax4.set_yticks(range(len(scenarios)))
    ax4.set_yticklabels([s.replace('_', ' ').title() for s in scenarios])
    ax4.set_xlabel('Temperature (°C)')
    ax4.set_title('Temperature Range')
    ax4.legend()
    ax4.grid(True, alpha=0.3, axis='x')

    # Depletion reasons
    ax5 = fig.add_subplot(gs[2, 1])
    reasons = {}
    for s in scenarios:
        reason = results[s].depletion_reason
        reasons[reason] = reasons.get(reason, 0) + 1

    if reasons:
        ax5.bar(range(len(reasons)), list(reasons.values()),
               color='#9b59b6', alpha=0.7)
        ax5.set_xticks(range(len(reasons)))
        ax5.set_xticklabels(list(reasons.keys()), rotation=45, ha='right')
        ax5.set_ylabel('Count')
        ax5.set_title('Depletion Reasons')
        ax5.grid(True, alpha=0.3, axis='y')

    plt.suptitle('Multi-Scenario Summary', fontsize=14, y=0.995)

    if save_path:
        save_figure(fig, "multi_scenario_summary")

    return fig


if __name__ == "__main__":
    # Test visualization module
    print("Visualization module loaded successfully")
    print("Available functions:")
    print("  - plot_soc_voltage_temp()")
    print("  - plot_power_breakdown()")
    print("  - plot_tte_table()")
    print("  - plot_sensitivity()")
    print("  - plot_monte_carlo()")
    print("  - plot_version_comparison()")
    print("  - plot_ablation()")
    print("  - plot_multi_scenario_summary()")
