"""
Parameter Management for E4TB-DT

This module provides:
- Default parameter values from literature
- Parameter loading/saving
- Parameter calibration from data
"""

import json
import numpy as np
from pathlib import Path
from dataclasses import dataclass, asdict
from typing import Optional

from ..models.battery import BatteryParameters
from ..models.load import LoadParameters


# ============================================================================
# Default Parameters (based on literature and open data)
# ============================================================================

# Battery parameters from CALCE/Oxford data
BATTERY_DEFAULTS = {
    # Capacity (typical smartphone)
    'Q_nom': 4.0,              # Ah (4000 mAh)
    'Q_eff': 4.0,              # Ah (new battery)
    'eta_d': 1.0,

    # Thevenin 2RC (from CALCE HPPC tests)
    'R0': 0.1,                 # Ohm
    'R1': 0.02,                # Ohm
    'C1': 100.0,               # F (tau1 = 2s)
    'R2': 0.05,                # Ohm
    'C2': 600.0,               # F (tau2 = 30s)

    # KiBaM (from B-MODS paper)
    'c': 0.7,
    'k_kibam': 0.01,           # 1/s

    # Thermal (lumped model)
    'C_th': 500.0,             # J/K
    'R_th': 5.0,               # K/W
    'R_loss_coeff': 0.8,

    # Thresholds
    'V_cut': 3.3,              # V
    'z_min': 0.01,

    # Temperature dependence
    'T_ref': 298.15,           # K (25°C)
    'E_R': 20000.0,            # J/mol
    'beta_Q': 0.005,           # 1/K
}

# Load parameters from AOSP power_profile.xml
LOAD_DEFAULTS = {
    # Base
    'P_base': 0.05,            # W

    # Screen (AOSP + measurements)
    'P_scr_min': 0.3,          # W
    'P_scr_max': 1.5,          # W
    'gamma': 1.2,              # Power-law exponent

    # CPU (AOSP)
    'P_cpu_idle': 0.2,         # W
    'k_cpu': 1.5,              # W

    # Network (from IEEE TMC tail energy papers)
    'P_net_idle': 0.1,         # W
    'P_net_active': 1.0,       # W
    'tau_tail': 8.0,           # s (LTE: 5-12s from literature)
    'kappa_tail': 1.0,
    'alpha_s': 0.5,            # Signal penalty

    # GPS
    'P_gps_idle': 0.05,        # W
    'P_gps_active': 0.5,       # W
    'tau_gps': 30.0,           # s

    # Background
    'P_bg_bar': 0.1,           # W
    'tau_bg': 60.0,            # s
    'sigma_bg': 0.05,          # W
    'k_bg': 0.5,

    # Conversion
    'eta_conv': 0.7,           # DC-DC efficiency (0.6-0.75 typical)
}


# ============================================================================
# Parameter Ranges for Sensitivity Analysis
# ============================================================================

BATTERY_RANGES = {
    'Q_nom': (3.0, 5.0),       # Ah
    'R0': (0.05, 0.2),         # Ohm
    'R1': (0.01, 0.05),        # Ohm
    'C1': (50.0, 200.0),       # F
    'R2': (0.02, 0.1),         # Ohm
    'C2': (300.0, 1000.0),     # F
    'c': (0.5, 0.9),
    'k_kibam': (0.001, 0.1),   # 1/s
    'V_cut': (3.0, 3.5),       # V
    'eta_conv': (0.6, 0.8),
}

LOAD_RANGES = {
    'P_scr_max': (1.0, 2.0),   # W
    'gamma': (1.0, 1.5),
    'k_cpu': (1.0, 2.0),       # W
    'tau_tail': (5.0, 15.0),   # s
    'kappa_tail': (0.5, 1.5),
    'alpha_s': (0.3, 0.8),
    'P_gps_active': (0.3, 0.8), # W
    'P_bg_bar': (0.05, 0.2),   # W
}


# ============================================================================
# Aged Battery Parameters
# ============================================================================

AGED_BATTERY_PARAMS = {
    'Q_eff': 3.2,              # 80% of original
    'R0': 0.15,                # 1.5x original
}


# ============================================================================
# Parameter Manager
# ============================================================================

class ParameterManager:
    """Manage model parameters."""

    def __init__(self, data_dir: Optional[Path] = None):
        """
        Initialize parameter manager.

        Parameters
        ----------
        data_dir : Path, optional
            Directory to save/load parameter files
        """
        self.data_dir = data_dir or Path.cwd() / "data"

    def get_battery_params(self, **overrides) -> BatteryParameters:
        """
        Get battery parameters with optional overrides.

        Parameters
        ----------
        **overrides : keyword arguments
            Parameter values to override

        Returns
        -------
        BatteryParameters
            Battery parameters
        """
        params = BATTERY_DEFAULTS.copy()
        params.update(overrides)
        return BatteryParameters(**params)

    def get_load_params(self, **overrides) -> LoadParameters:
        """
        Get load parameters with optional overrides.

        Parameters
        ----------
        **overrides : keyword arguments
            Parameter values to override

        Returns
        -------
        LoadParameters
            Load parameters
        """
        params = LOAD_DEFAULTS.copy()
        params.update(overrides)
        return LoadParameters(**params)

    def get_aged_battery_params(self, **overrides) -> BatteryParameters:
        """
        Get aged battery parameters.

        Parameters
        ----------
        **overrides : keyword arguments
            Additional parameter values to override

        Returns
        -------
        BatteryParameters
            Aged battery parameters
        """
        params = BATTERY_DEFAULTS.copy()
        params.update(AGED_BATTERY_PARAMS)
        params.update(overrides)
        return BatteryParameters(**params)

    def save_battery_params(self, params: BatteryParameters, name: str = "custom"):
        """Save battery parameters to JSON."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.data_dir / f"battery_params_{name}.json"

        # Convert to dict
        data = {
            'Q_nom': params.Q_nom,
            'Q_eff': params.Q_eff,
            'eta_d': params.eta_d,
            'R0': params.R0,
            'R1': params.R1,
            'C1': params.C1,
            'R2': params.R2,
            'C2': params.C2,
            'c': params.c,
            'k_kibam': params.k_kibam,
            'C_th': params.C_th,
            'R_th': params.R_th,
            'R_loss_coeff': params.R_loss_coeff,
            'V_cut': params.V_cut,
            'z_min': params.z_min,
            'T_ref': params.T_ref,
            'E_R': params.E_R,
            'beta_Q': params.beta_Q,
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Saved battery parameters to {filepath}")

    def save_load_params(self, params: LoadParameters, name: str = "custom"):
        """Save load parameters to JSON."""
        self.data_dir.mkdir(parents=True, exist_ok=True)
        filepath = self.data_dir / f"load_params_{name}.json"

        # Convert to dict
        data = {
            'P_base': params.P_base,
            'P_scr_min': params.P_scr_min,
            'P_scr_max': params.P_scr_max,
            'gamma': params.gamma,
            'P_cpu_idle': params.P_cpu_idle,
            'k_cpu': params.k_cpu,
            'P_net_idle': params.P_net_idle,
            'P_net_active': params.P_net_active,
            'tau_tail': params.tau_tail,
            'kappa_tail': params.kappa_tail,
            'alpha_s': params.alpha_s,
            'P_gps_idle': params.P_gps_idle,
            'P_gps_active': params.P_gps_active,
            'tau_gps': params.tau_gps,
            'P_bg_bar': params.P_bg_bar,
            'tau_bg': params.tau_bg,
            'sigma_bg': params.sigma_bg,
            'k_bg': params.k_bg,
            'eta_conv': params.eta_conv,
        }

        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2)

        print(f"Saved load parameters to {filepath}")

    def load_battery_params(self, name: str = "custom") -> BatteryParameters:
        """Load battery parameters from JSON."""
        filepath = self.data_dir / f"battery_params_{name}.json"

        with open(filepath, 'r') as f:
            data = json.load(f)

        return BatteryParameters(**data)

    def load_load_params(self, name: str = "custom") -> LoadParameters:
        """Load load parameters from JSON."""
        filepath = self.data_dir / f"load_params_{name}.json"

        with open(filepath, 'r') as f:
            data = json.load(f)

        return LoadParameters(**data)


# ============================================================================
# Parameter Table for Paper
# ============================================================================

def get_parameter_table() -> str:
    """
    Generate a formatted parameter table for the paper.

    Returns
    -------
    str
        Markdown formatted parameter table
    """
    table = """
## Parameter Table

| Parameter | Symbol | Value | Unit | Source |
|-----------|--------|-------|------|--------|
| **Battery** | | | | |
| Nominal capacity | Q_nom | 4.0 | Ah | Samsung data |
| Effective capacity | Q_eff | 4.0 | Ah | CALCE |
| Ohmic resistance | R0 | 0.1 | Ω | CALCE HPPC |
| RC1 time constant | R1×C1 | 2 | s | CALCE HPPC |
| RC2 time constant | R2×C2 | 30 | s | CALCE HPPC |
| KiBaM ratio | c | 0.7 | - | B-MODS |
| KiBaM rate | k | 0.01 | 1/s | Calibrated |
| Cutoff voltage | V_cut | 3.3 | V | Literature |
| **Screen** | | | | |
| Min power | P_scr_min | 0.3 | W | AOSP |
| Max power | P_scr_max | 1.5 | W | AOSP |
| Power-law exponent | γ | 1.2 | - | Calibrated |
| **CPU** | | | | |
| Idle power | P_cpu_idle | 0.2 | W | AOSP |
| Load coefficient | k_cpu | 1.5 | W | AOSP |
| **Network** | | | | |
| Idle power | P_net_idle | 0.1 | W | AOSP |
| Active power | P_net_active | 1.0 | W | AOSP |
| Tail time constant | τ_tail | 8 | s | IEEE TMC |
| Signal penalty | α_s | 0.5 | - | Calibrated |
| **Other** | | | | |
| Conversion efficiency | η_conv | 0.7 | - | Literature |
| Thermal capacity | C_th | 500 | J/K | Calibrated |
| Thermal resistance | R_th | 5 | K/W | Calibrated |
"""
    return table


# ============================================================================
# Calibration helpers
# ============================================================================

def calibrate_screen_power(brightness_points: np.ndarray,
                          power_points: np.ndarray) -> tuple[float, float, float]:
    """
    Calibrate screen power model from measurements.

    Fits: P = P_min + (P_max - P_min) * b^gamma

    Parameters
    ----------
    brightness_points : np.ndarray
        Brightness values [0, 1]
    power_points : np.ndarray
        Measured power [W]

    Returns
    -------
    tuple
        (P_min, P_max, gamma)
    """
    from scipy.optimize import curve_fit

    def screen_model(b, P_min, P_max, gamma):
        return P_min + (P_max - P_min) * np.power(b, gamma)

    # Initial guess
    p0 = [0.3, 1.5, 1.2]

    popt, _ = curve_fit(screen_model, brightness_points, power_points,
                       p0=p0, maxfev=5000)

    return tuple(popt)


def calibrate_RC_parameters(voltage_response: np.ndarray,
                           current: np.ndarray,
                           time: np.ndarray) -> tuple[float, float, float, float]:
    """
    Calibrate Thevenin RC parameters from HPPC test.

    Parameters
    ----------
    voltage_response : np.ndarray
        Voltage response during pulse [V]
    current : np.ndarray
        Current pulse [A]
    time : np.ndarray
        Time points [s]

    Returns
    -------
    tuple
        (R0, R1, C1, R2, C2) - fitted parameters
    """
    # This is a simplified calibration
    # In practice, use more sophisticated fitting

    # R0 from instantaneous voltage drop
    i_pulse = np.max(current)
    v_drop = voltage_response[0] - voltage_response[1]
    R0 = v_drop / i_pulse if i_pulse > 0 else 0.1

    # Fit two exponentials for the recovery
    # v(t) = V_inf - A1*exp(-t/tau1) - A2*exp(-t/tau2)

    from scipy.optimize import curve_fit

    def recovery_model(t, V_inf, A1, tau1, A2, tau2):
        return V_inf - A1 * np.exp(-t/tau1) - A2 * np.exp(-t/tau2)

    # Only use recovery part (after current stops)
    recovery_mask = current < 0.1 * np.max(current)

    if np.sum(recovery_mask) < 10:
        # Not enough data, return defaults
        return R0, 0.02, 100.0, 0.05, 600.0

    t_rec = time[recovery_mask]
    v_rec = voltage_response[recovery_mask]

    try:
        p0 = [voltage_response[-1], 0.1, 2.0, 0.05, 30.0]
        popt, _ = curve_fit(recovery_model, t_rec, v_rec, p0=p0, maxfev=5000)
        V_inf, A1, tau1, A2, tau2 = popt

        # Convert amplitudes to R values
        R1 = A1 / i_pulse if i_pulse > 0 else 0.02
        C1 = tau1 / R1 if R1 > 0 else 100.0
        R2 = A2 / i_pulse if i_pulse > 0 else 0.05
        C2 = tau2 / R2 if R2 > 0 else 600.0

        return R0, R1, C1, R2, C2
    except:
        # Fit failed, return defaults
        return R0, 0.02, 100.0, 0.05, 600.0


if __name__ == "__main__":
    # Test parameter manager
    pm = ParameterManager()

    # Get default parameters
    batt_params = pm.get_battery_params()
    load_params = pm.get_load_params()

    print("Default Battery Parameters:")
    print(f"  Q_nom = {batt_params.Q_nom} Ah")
    print(f"  R0 = {batt_params.R0} Ohm")
    print(f"  R1*C1 = {batt_params.R1 * batt_params.C1:.1f} s")
    print(f"  R2*C2 = {batt_params.R2 * batt_params.C2:.1f} s")

    print("\nDefault Load Parameters:")
    print(f"  P_scr_max = {load_params.P_scr_max} W")
    print(f"  gamma = {load_params.gamma}")
    print(f"  tau_tail = {load_params.tau_tail} s")

    # Print parameter table
    print(get_parameter_table())
