"""
Sensitivity Analysis and Uncertainty Quantification

This module implements:
- Local sensitivity analysis (elasticity coefficients)
- Monte Carlo uncertainty quantification
- Structural sensitivity analysis (V0-V3 comparison)
"""

import numpy as np
from dataclasses import dataclass
from typing import Callable, Optional
from tqdm import tqdm

from ..models.e4tb_dt import E4TBModel
from ..models.battery import BatteryParameters
from ..models.load import LoadParameters, ControlInput, PiecewiseControl
from ..simulation.solver import simulate_tte


# ============================================================================
# Sensitivity Analysis Results
# ============================================================================

@dataclass
class SensitivityResult:
    """Results from sensitivity analysis."""
    parameter: str
    elasticity: float
    tte_base: float
    tte_plus: float
    tte_minus: float


@dataclass
class MCResult:
    """Results from Monte Carlo simulation."""
    tte_mean: float
    tte_std: float
    tte_p5: float
    tte_p25: float
    tte_p50: float
    tte_p75: float
    tte_p95: float
    samples: np.ndarray

    def confidence_interval(self, level: float = 0.95) -> tuple[float, float]:
        """Get confidence interval."""
        alpha = 1 - level
        lower = np.percentile(self.samples, alpha/2 * 100)
        upper = np.percentile(self.samples, (1 - alpha/2) * 100)
        return lower, upper


# ============================================================================
# Local Sensitivity Analysis
# ============================================================================

def compute_elasticity(param_name: str,
                       param_value: float,
                       base_tte: float,
                       tte_plus: float,
                       tte_minus: float,
                       epsilon: float = 0.1) -> float:
    """
    Compute elasticity (local sensitivity coefficient).

    S_p = (TTE(p*(1+ε)) - TTE(p*(1-ε))) / (2*ε*TTE(p))

    Parameters
    ----------
    param_name : str
        Parameter name
    param_value : float
        Base parameter value
    base_tte : float
        TTE at base parameter value
    tte_plus : float
        TTE at p*(1+ε)
    tte_minus : float
        TTE at p*(1-ε)
    epsilon : float
        Perturbation size (default: 0.1 = 10%)

    Returns
    -------
    float
        Elasticity coefficient
    """
    numerator = tte_plus - tte_minus
    denominator = 2 * epsilon * base_tte
    return numerator / denominator


def local_sensitivity(u_func: Callable[[float], ControlInput],
                      initial_SOC: float = 0.8,
                      battery_params: Optional[BatteryParameters] = None,
                      load_params: Optional[LoadParameters] = None,
                      epsilon: float = 0.1,
                      T_amb: float = 298.15,
                      t_max: float = 3600) -> dict[str, SensitivityResult]:
    """
    Perform local sensitivity analysis on key parameters.

    Parameters
    ----------
    u_func : callable
        Control input function
    initial_SOC : float
        Initial SOC
    battery_params : BatteryParameters, optional
        Battery parameters
    load_params : LoadParameters, optional
        Load parameters
    epsilon : float
        Perturbation size
    T_amb : float
        Ambient temperature
    t_max : float
        Maximum simulation time

    Returns
    -------
    dict
        Dictionary of {parameter_name: SensitivityResult}
    """
    bp = battery_params or BatteryParameters()
    lp = load_params or LoadParameters()

    # Parameters to analyze
    battery_params_list = [
        ('Q_eff', bp.Q_eff, 'battery'),
        ('R0', bp.R0, 'battery'),
        ('R1', bp.R1, 'battery'),
        ('R2', bp.R2, 'battery'),
        ('c', bp.c, 'battery'),
        ('k_kibam', bp.k_kibam, 'battery'),
        ('V_cut', bp.V_cut, 'battery'),
    ]

    load_params_list = [
        ('P_scr_max', lp.P_scr_max, 'load'),
        ('gamma', lp.gamma, 'load'),
        ('k_cpu', lp.k_cpu, 'load'),
        ('tau_tail', lp.tau_tail, 'load'),
        ('kappa_tail', lp.kappa_tail, 'load'),
        ('alpha_s', lp.alpha_s, 'load'),
        ('P_gps_active', lp.P_gps_active, 'load'),
        ('eta_conv', lp.eta_conv, 'load'),
    ]

    all_params = battery_params_list + load_params_list

    # Get baseline TTE
    model = E4TBModel(version='V3', battery_params=bp, load_params=lp)
    result_base = model.simulate(u_func, initial_SOC, T_amb, t_max)
    base_tte = result_base.TTE

    results = {}

    for param_name, param_value, param_type in all_params:
        # Perturb parameter upward
        if param_type == 'battery':
            bp_plus = BatteryParameters(**{**bp.__dict__, param_name: param_value * (1 + epsilon)})
            bp_minus = BatteryParameters(**{**bp.__dict__, param_name: param_value * (1 - epsilon)})
            lp_plus = lp_minus = lp
        else:
            lp_plus = LoadParameters(**{**lp.__dict__, param_name: param_value * (1 + epsilon)})
            lp_minus = LoadParameters(**{**lp.__dict__, param_name: param_value * (1 - epsilon)})
            bp_plus = bp_minus = bp

        # Ensure parameters don't go negative
        if param_name == 'c':
            bp_minus = BatteryParameters(**{**bp.__dict__, param_name: max(0.01, min(0.99, param_value * (1 - epsilon)))})
        if param_name in ['tau_tail', 'kappa_tail']:
            lp_minus = LoadParameters(**{**lp.__dict__, param_name: max(0.01, param_value * (1 - epsilon))})

        # Run perturbed simulations
        model_plus = E4TBModel(version='V3', battery_params=bp_plus, load_params=lp_plus)
        result_plus = model_plus.simulate(u_func, initial_SOC, T_amb, t_max)
        tte_plus = result_plus.TTE

        model_minus = E4TBModel(version='V3', battery_params=bp_minus, load_params=lp_minus)
        result_minus = model_minus.simulate(u_func, initial_SOC, T_amb, t_max)
        tte_minus = result_minus.TTE

        # Compute elasticity
        elasticity = compute_elasticity(param_name, param_value, base_tte,
                                        tte_plus, tte_minus, epsilon)

        results[param_name] = SensitivityResult(
            parameter=param_name,
            elasticity=elasticity,
            tte_base=base_tte,
            tte_plus=tte_plus,
            tte_minus=tte_minus,
        )

        print(f"{param_name}: elasticity = {elasticity:.4f}")

    return results


def get_top_k_sensitivity(sensitivity_results: dict[str, SensitivityResult],
                          k: int = 5) -> list[SensitivityResult]:
    """
    Get top-K most sensitive parameters.

    Parameters
    ----------
    sensitivity_results : dict
        Sensitivity analysis results
    k : int
        Number of top parameters to return

    Returns
    -------
    list
        Top-K SensitivityResult objects
    """
    sorted_results = sorted(sensitivity_results.values(),
                           key=lambda x: abs(x.elasticity),
                           reverse=True)
    return sorted_results[:k]


# ============================================================================
# Monte Carlo Uncertainty Quantification
# ============================================================================

def monte_carlo_tte(u_func: Callable[[float], ControlInput],
                    initial_SOC: float = 0.8,
                    battery_params: Optional[BatteryParameters] = None,
                    load_params: Optional[LoadParameters] = None,
                    param_ranges: Optional[dict[str, tuple]] = None,
                    n_samples: int = 500,
                    T_amb: float = 298.15,
                    t_max: float = 3600,
                    seed: Optional[int] = None) -> MCResult:
    """
    Perform Monte Carlo uncertainty quantification.

    Parameters
    ----------
    u_func : callable
        Control input function
    initial_SOC : float
        Initial SOC
    battery_params : BatteryParameters, optional
        Base battery parameters
    load_params : LoadParameters, optional
        Base load parameters
    param_ranges : dict, optional
        Parameter ranges for sampling {name: (min, max)}
        If None, uses default ranges
    n_samples : int
        Number of Monte Carlo samples
    T_amb : float
        Ambient temperature
    t_max : float
        Maximum simulation time
    seed : int, optional
        Random seed

    Returns
    -------
    MCResult
        Monte Carlo results
    """
    if seed is not None:
        np.random.seed(seed)

    bp = battery_params or BatteryParameters()
    lp = load_params or LoadParameters()

    # Default parameter ranges (±20% for most)
    if param_ranges is None:
        param_ranges = {
            'Q_eff': (bp.Q_eff * 0.8, bp.Q_eff * 1.2),
            'R0': (bp.R0 * 0.8, bp.R0 * 1.2),
            'P_scr_max': (lp.P_scr_max * 0.8, lp.P_scr_max * 1.2),
            'gamma': (lp.gamma * 0.9, lp.gamma * 1.1),
            'tau_tail': (lp.tau_tail * 0.7, lp.tau_tail * 1.3),
            'eta_conv': (lp.eta_conv * 0.9, lp.eta_conv * 1.1),
            'k_kibam': (bp.k_kibam * 0.5, bp.k_kibam * 1.5),
        }

    tte_samples = np.zeros(n_samples)

    for i in tqdm(range(n_samples), desc="Monte Carlo simulation"):
        # Sample parameters
        bp_sample = BatteryParameters(
            Q_nom=bp.Q_nom,
            Q_eff=np.random.uniform(*param_ranges.get('Q_eff', (bp.Q_eff, bp.Q_eff))),
            eta_d=bp.eta_d,
            R0=np.random.uniform(*param_ranges.get('R0', (bp.R0, bp.R0))),
            R1=bp.R1,
            C1=bp.C1,
            R2=bp.R2,
            C2=bp.C2,
            c=bp.c,
            k_kibam=np.random.uniform(*param_ranges.get('k_kibam', (bp.k_kibam, bp.k_kibam))),
            C_th=bp.C_th,
            R_th=bp.R_th,
            R_loss_coeff=bp.R_loss_coeff,
            V_cut=bp.V_cut,
            z_min=bp.z_min,
            T_ref=bp.T_ref,
            E_R=bp.E_R,
            beta_Q=bp.beta_Q,
        )

        lp_sample = LoadParameters(
            P_base=lp.P_base,
            P_scr_min=lp.P_scr_min,
            P_scr_max=np.random.uniform(*param_ranges.get('P_scr_max', (lp.P_scr_max, lp.P_scr_max))),
            gamma=np.random.uniform(*param_ranges.get('gamma', (lp.gamma, lp.gamma))),
            P_cpu_idle=lp.P_cpu_idle,
            k_cpu=lp.k_cpu,
            P_net_idle=lp.P_net_idle,
            P_net_active=lp.P_net_active,
            tau_tail=np.random.uniform(*param_ranges.get('tau_tail', (lp.tau_tail, lp.tau_tail))),
            kappa_tail=lp.kappa_tail,
            alpha_s=lp.alpha_s,
            P_gps_idle=lp.P_gps_idle,
            P_gps_active=lp.P_gps_active,
            tau_gps=lp.tau_gps,
            P_bg_bar=lp.P_bg_bar,
            tau_bg=lp.tau_bg,
            sigma_bg=lp.sigma_bg,
            k_bg=lp.k_bg,
            eta_conv=np.random.uniform(*param_ranges.get('eta_conv', (lp.eta_conv, lp.eta_conv))),
        )

        # Run simulation
        model = E4TBModel(version='V3', battery_params=bp_sample, load_params=lp_sample)
        result = model.simulate(u_func, initial_SOC, T_amb, t_max)
        tte_samples[i] = result.TTE

    # Compute statistics
    mc_result = MCResult(
        tte_mean=np.mean(tte_samples),
        tte_std=np.std(tte_samples),
        tte_p5=np.percentile(tte_samples, 5),
        tte_p25=np.percentile(tte_samples, 25),
        tte_p50=np.percentile(tte_samples, 50),
        tte_p75=np.percentile(tte_samples, 75),
        tte_p95=np.percentile(tte_samples, 95),
        samples=tte_samples,
    )

    print(f"\nMonte Carlo Results ({n_samples} samples):")
    print(f"  Mean TTE: {mc_result.tte_mean/3600:.2f} h")
    print(f"  Std TTE: {mc_result.tte_std/3600:.2f} h")
    print(f"  95% CI: [{mc_result.tte_p5/3600:.2f}, {mc_result.tte_p95/3600:.2f}] h")

    return mc_result


# ============================================================================
# Structural Sensitivity (V0-V3 Comparison)
# ============================================================================

def structural_sensitivity(u_func: Callable[[float], ControlInput],
                          initial_SOC: float = 0.8,
                          T_amb: float = 298.15,
                          t_max: float = 3600) -> dict[str, dict]:
    """
    Analyze structural sensitivity by comparing V0-V3.

    Parameters
    ----------
    u_func : callable
        Control input function
    initial_SOC : float
        Initial SOC
    T_amb : float
        Ambient temperature
    t_max : float
        Maximum simulation time

    Returns
    -------
    dict
        Results for each version
    """
    from ..models.e4tb_dt import compare_versions

    results = compare_versions(u_func, initial_SOC, T_amb, t_max)

    # Analyze differences
    summary = {}
    for version, result in results.items():
        summary[version] = {
            'TTE': result.TTE,
            'TTE_hours': result.TTE / 3600,
            'final_SOC': result.final_SOC,
            'final_voltage': result.final_voltage,
            'depletion_reason': result.depletion_reason,
        }

    # Compute differences from V0 (baseline)
    v0_tte = results['V0'].TTE
    summary['differences'] = {}
    for version in ['V1', 'V2', 'V3']:
        diff_tte = results[version].TTE - v0_tte
        diff_pct = (diff_tte / v0_tte) * 100
        summary['differences'][version] = {
            'TTE_diff': diff_tte,
            'TTE_diff_pct': diff_pct,
        }

    print("\nStructural Sensitivity Results:")
    print(f"  V0 (baseline): {results['V0'].TTE/3600:.2f}h")
    for version in ['V1', 'V2', 'V3']:
        tte_h = results[version].TTE / 3600
        diff_pct = summary['differences'][version]['TTE_diff_pct']
        print(f"  {version}: {tte_h:.2f}h ({diff_pct:+.1f}% vs V0)")

    return summary


# ============================================================================
# Variance Decomposition
# ============================================================================

def variance_decomposition(u_func: Callable[[float], ControlInput],
                         initial_SOC: float = 0.8,
                         battery_params: Optional[BatteryParameters] = None,
                         load_params: Optional[LoadParameters] = None,
                         param_ranges: Optional[dict] = None,
                         n_samples: int = 200,
                         T_amb: float = 298.15,
                         t_max: float = 3600) -> dict[str, float]:
    """
    Perform variance decomposition to identify main uncertainty sources.

    Uses one-at-a-time (OAT) sampling to estimate each parameter's
    contribution to total variance.

    Parameters
    ----------
    u_func : callable
        Control input function
    initial_SOC : float
        Initial SOC
    battery_params : BatteryParameters, optional
        Base battery parameters
    load_params : LoadParameters, optional
        Base load parameters
    param_ranges : dict, optional
        Parameter ranges for sampling
    n_samples : int
        Samples per parameter
    T_amb : float
        Ambient temperature
    t_max : float
        Maximum simulation time

    Returns
    -------
    dict
        Variance contribution for each parameter
    """
    bp = battery_params or BatteryParameters()
    lp = load_params or LoadParameters()

    if param_ranges is None:
        param_ranges = {
            'Q_eff': (bp.Q_eff * 0.8, bp.Q_eff * 1.2),
            'R0': (bp.R0 * 0.8, bp.R0 * 1.2),
            'P_scr_max': (lp.P_scr_max * 0.8, lp.P_scr_max * 1.2),
            'tau_tail': (lp.tau_tail * 0.7, lp.tau_tail * 1.3),
        }

    contributions = {}

    for param_name, (p_min, p_max) in param_ranges.items():
        tte_samples = []

        for _ in range(n_samples):
            # Sample only this parameter
            if param_name.startswith('Q') or param_name.startswith('R') or param_name == 'c' or param_name.startswith('k_'):
                bp_sample = BatteryParameters(**{**bp.__dict__, param_name: np.random.uniform(p_min, p_max)})
                lp_sample = lp
            else:
                bp_sample = bp
                lp_sample = LoadParameters(**{**lp.__dict__, param_name: np.random.uniform(p_min, p_max)})

            model = E4TBModel(version='V3', battery_params=bp_sample, load_params=lp_sample)
            result = model.simulate(u_func, initial_SOC, T_amb, t_max)
            tte_samples.append(result.TTE)

        contributions[param_name] = np.var(tte_samples)
        print(f"{param_name}: variance contribution = {contributions[param_name]:.2e}")

    # Normalize
    total_var = sum(contributions.values())
    normalized = {k: v/total_var for k, v in contributions.items()}

    print("\nNormalized variance contributions:")
    for param, contrib in sorted(normalized.items(), key=lambda x: -x[1]):
        print(f"  {param}: {contrib*100:.1f}%")

    return normalized


if __name__ == "__main__":
    # Test sensitivity analysis
    from ..models.load import PiecewiseControl

    # Create scenario
    segments = [
        (0, 1800, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3, 'r': 0.2, 's': 0.8}),
        (1800, 3600, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 0.8}),
    ]
    u_func = PiecewiseControl(segments)

    print("Testing Sensitivity Analysis Module")
    print("=" * 50)

    # Local sensitivity
    print("\n1. Local Sensitivity Analysis:")
    sens_results = local_sensitivity(u_func, t_max=3600)  # Quick sanity test

    # Top-K
    top_k = get_top_k_sensitivity(sens_results, k=5)
    print("\nTop 5 Most Sensitive Parameters:")
    for i, result in enumerate(top_k, 1):
        print(f"  {i}. {result.parameter}: elasticity = {result.elasticity:.4f}")
