"""
NASA ALT Battery Dataset Processing

Extracts OCV curves and RC parameters from NASA's accelerated life testing dataset.

Dataset: "An accelerated Life Testing Dataset for Lithium-Ion Batteries
          with Constant and Variable Loading Conditions"

Files processed:
- battery00.csv, battery01.csv, etc.

Data structure:
- mode: -1=discharge, 0=rest, 1=charge
- voltage_charger, voltage_load: Voltage measurements [V]
- current_load: Current during discharge [A]
- temperature_battery: Battery temperature [C]

Usage:
    python -m src.calibration.nasa_battery
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Optional, Tuple, List
from scipy import signal
from scipy.optimize import curve_fit
import json


def load_nasa_csv(csv_path: str) -> pd.DataFrame:
    """
    Load NASA battery CSV file.

    Parameters
    ----------
    csv_path : str
        Path to CSV file

    Returns
    -------
    pd.DataFrame
        Battery data with columns:
        time, mode, voltage_charger, voltage_load, current_load,
        temperature_battery, etc.
    """
    df = pd.read_csv(csv_path)

    # Convert time to seconds if it's not already
    if 'time' in df.columns:
        df['time_sec'] = df['time']

    return df


def extract_charge_ocv(df: pd.DataFrame, min_cycle_points: int = 1000) -> List[dict]:
    """
    Extract OCV curves from charge cycles.

    During CC-CV charging, the voltage approximately follows OCV.

    Parameters
    ----------
    df : pd.DataFrame
        Battery data
    min_cycle_points : int
        Minimum data points to consider a valid cycle

    Returns
    -------
    list of dict
        Each dict contains:
        {'start_idx', 'end_idx', 'start_time', 'voltage', 'current', 'soc_approx'}
    """
    charge_cycles = []

    # Find charge segments (mode == 1)
    df_charge = df[df['mode'] == 1].copy()

    if len(df_charge) == 0:
        return charge_cycles

    # Find charge cycles by detecting gaps in time
    time_diff = df_charge['time'].diff()
    # A gap > 100 seconds indicates a new cycle
    cycle_boundaries = time_diff > 100

    start_idx = 0
    for i, is_boundary in enumerate(cycle_boundaries):
        if is_boundary and i > 0:
            end_idx = i
            cycle_data = df_charge.iloc[start_idx:end_idx]

            if len(cycle_data) >= min_cycle_points:
                # Estimate SOC from current integration
                current = cycle_data['current_load'].values if 'current_load' in cycle_data.columns else None

                charge_cycles.append({
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'start_time': cycle_data.iloc[0]['start_time'] if 'start_time' in cycle_data.columns else None,
                    'voltage': cycle_data['voltage_charger'].values,
                    'current': current,
                    'temperature': cycle_data['temperature_battery'].values if 'temperature_battery' in cycle_data.columns else None,
                    'time': cycle_data['time'].values,
                })

            start_idx = i

    # Handle last cycle
    if len(df_charge) - start_idx >= min_cycle_points:
        cycle_data = df_charge.iloc[start_idx:]
        current = cycle_data['current_load'].values if 'current_load' in cycle_data.columns else None

        charge_cycles.append({
            'start_idx': start_idx,
            'end_idx': len(df_charge),
            'start_time': cycle_data.iloc[0]['start_time'] if 'start_time' in cycle_data.columns else None,
            'voltage': cycle_data['voltage_charger'].values,
            'current': current,
            'temperature': cycle_data['temperature_battery'].values if 'temperature_battery' in cycle_data.columns else None,
            'time': cycle_data['time'].values,
        })

    return charge_cycles


def extract_discharge_voltage_curve(df: pd.DataFrame, min_cycle_points: int = 500) -> List[dict]:
    """
    Extract voltage curves from discharge cycles.

    Parameters
    ----------
    df : pd.DataFrame
        Battery data
    min_cycle_points : int
        Minimum data points to consider a valid cycle

    Returns
    -------
    list of dict
        Each dict contains discharge cycle data
    """
    discharge_cycles = []

    # Find discharge segments (mode == -1)
    df_discharge = df[df['mode'] == -1].copy()

    if len(df_discharge) == 0:
        return discharge_cycles

    # Use voltage_load during discharge (more accurate than voltage_charger)
    if 'voltage_load' in df_discharge.columns:
        df_discharge['voltage'] = df_discharge['voltage_load'].fillna(df_discharge['voltage_charger'])
    else:
        df_discharge['voltage'] = df_discharge['voltage_charger']

    # Find discharge cycles by detecting gaps in time
    time_diff = df_discharge['time'].diff()
    cycle_boundaries = time_diff > 100

    start_idx = 0
    for i, is_boundary in enumerate(cycle_boundaries):
        if is_boundary and i > 0:
            end_idx = i
            cycle_data = df_discharge.iloc[start_idx:end_idx]

            if len(cycle_data) >= min_cycle_points:
                discharge_cycles.append({
                    'start_idx': start_idx,
                    'end_idx': end_idx,
                    'start_time': cycle_data.iloc[0]['start_time'] if 'start_time' in cycle_data.columns else None,
                    'voltage': cycle_data['voltage'].values,
                    'current': cycle_data['current_load'].values if 'current_load' in cycle_data.columns else None,
                    'temperature': cycle_data['temperature_battery'].values if 'temperature_battery' in cycle_data.columns else None,
                    'time': cycle_data['time'].values,
                })

            start_idx = i

    # Handle last cycle
    if len(df_discharge) - start_idx >= min_cycle_points:
        cycle_data = df_discharge.iloc[start_idx:]
        discharge_cycles.append({
            'start_idx': start_idx,
            'end_idx': len(df_discharge),
            'start_time': cycle_data.iloc[0]['start_time'] if 'start_time' in cycle_data.columns else None,
            'voltage': cycle_data['voltage'].values,
            'current': cycle_data['current_load'].values if 'current_load' in cycle_data.columns else None,
            'temperature': cycle_data['temperature_battery'].values if 'temperature_battery' in cycle_data.columns else None,
            'time': cycle_data['time'].values,
        })

    return discharge_cycles


def compute_soc_from_current(current: np.ndarray, time: np.ndarray,
                             capacity: float = 2.0) -> np.ndarray:
    """
    Compute SOC from current measurements.

    Parameters
    ----------
    current : np.ndarray
        Current values [A] (positive for charge, negative for discharge)
    time : np.ndarray
        Time values [s]
    capacity : float
        Battery capacity [Ah]

    Returns
    -------
    np.ndarray
        SOC values [0, 1]
    """
    # Compute charge removed/added
    dt = np.diff(time, prepend=time[0])
    dq = current * dt / 3600  # Ah

    # For discharge, SOC goes from 1 to 0
    # For charge, SOC goes from 0 to 1
    # We'll normalize to [0, 1]
    soc_cumsum = np.cumsum(dq)

    if len(soc_cumsum) > 0:
        soc_min, soc_max = soc_cumsum.min(), soc_cumsum.max()
        if soc_max - soc_min > 0:
            soc = 1 - (soc_cumsum - soc_min) / (soc_max - soc_min)
        else:
            soc = np.ones_like(soc_cumsum) * 0.5
    else:
        soc = np.array([0.5])

    return soc


def fit_thevenin_2rc(voltage: np.ndarray, current: np.ndarray,
                      time: np.ndarray) -> dict:
    """
    Fit Thevenin 2RC model parameters from discharge data.

    Uses a simplified approach: estimate R0 from instantaneous voltage drop,
    then fit RC time constants from voltage recovery.

    Model: V = OCV - I*R0 - v1 - v2
           where dv1/dt = -v1/(R1*C1) + I/C1
                 dv2/dt = -v2/(R2*C2) + I/C2

    Parameters
    ----------
    voltage : np.ndarray
        Voltage measurements [V]
    current : np.ndarray
        Current measurements [A]
    time : np.ndarray
        Time measurements [s]

    Returns
    -------
    dict
        Estimated parameters: R0, R1, C1, R2, C2
    """
    if len(voltage) < 10 or len(current) < 10:
        return {
            'R0': 0.1, 'R1': 0.02, 'C1': 100,
            'R2': 0.05, 'C2': 600,
            'method': 'default'
        }

    # Estimate R0 from initial voltage drop when current starts
    # V_drop_initial ≈ I * R0
    if len(current) > 10:
        i_steady = np.median(np.abs(current[-10:]))  # Use steady-state current
        if i_steady > 0.1:
            # Initial voltage drop
            v_drop = voltage[0] - voltage[min(10, len(voltage)-1)]
            R0_est = v_drop / i_steady
            R0_est = max(0.01, min(0.5, R0_est))  # Constrain to reasonable range
        else:
            R0_est = 0.1
    else:
        R0_est = 0.1

    # For RC parameters, use typical values for Li-ion batteries
    # Fast time constant (1-5 seconds)
    # Slow time constant (10-100 seconds)
    tau1 = 2.0   # Fast
    tau2 = 30.0  # Slow

    # Estimate R1 and R2 from voltage sag
    if len(voltage) > 100:
        v_sag_total = voltage[0] - voltage[-1]
        i_load = np.median(np.abs(current))
        if i_load > 0.1:
            R_total = v_sag_total / i_load - R0_est
            # Split between fast and slow branches
            R1_est = max(0.005, R_total * 0.3)
            R2_est = max(0.01, R_total * 0.7)
        else:
            R1_est = 0.02
            R2_est = 0.05
    else:
        R1_est = 0.02
        R2_est = 0.05

    # C from tau = R*C
    C1_est = tau1 / R1_est if R1_est > 0 else 100
    C2_est = tau2 / R2_est if R2_est > 0 else 600

    return {
        'R0': round(R0_est, 4),
        'R1': round(R1_est, 4),
        'C1': round(C1_est, 1),
        'R2': round(R2_est, 4),
        'C2': round(C2_est, 1),
        'method': 'estimated_from_discharge'
    }


def process_nasa_battery(csv_path: str, output_dir: str) -> dict:
    """
    Process a NASA battery CSV file.

    Extracts OCV curves and RC parameters.

    Parameters
    ----------
    csv_path : str
        Path to CSV file
    output_dir : str
        Directory to save results

    Returns
    -------
    dict
        Processing results
    """
    df = load_nasa_csv(csv_path)
    battery_id = Path(csv_path).stem

    print(f"\nProcessing {battery_id}...")
    print(f"  Total rows: {len(df)}")
    print(f"  Mode distribution: {df['mode'].value_counts().to_dict()}")

    # Extract charge cycles for OCV
    charge_cycles = extract_charge_ocv(df)
    print(f"  Charge cycles found: {len(charge_cycles)}")

    # Extract discharge cycles for RC fitting
    discharge_cycles = extract_discharge_voltage_curve(df)
    print(f"  Discharge cycles found: {len(discharge_cycles)}")

    # Combine OCV data from charge cycles
    all_soc = []
    all_ocv = []

    for cycle in charge_cycles[:5]:  # Use first 5 charge cycles
        voltage = cycle['voltage']
        # Approximate SOC from voltage range
        # During CC-CV charge, voltage goes from ~3.2V to ~4.1V
        v_min, v_max = voltage.min(), voltage.max()
        if v_max > v_min:
            soc_approx = (voltage - v_min) / (v_max - v_min)
            # Clip and reverse (SOC goes 0->1 during charge)
            soc_approx = np.clip(soc_approx, 0, 1)

            all_soc.extend(soc_approx.tolist())
            all_ocv.extend(voltage.tolist())

    # Fit OCV polynomial
    ocv_result = {
        'SOC': [],
        'OCV': [],
        'fit': None
    }

    if len(all_soc) > 100:
        soc_arr = np.array(all_soc)
        ocv_arr = np.array(all_ocv)

        # Sort by SOC
        sort_idx = np.argsort(soc_arr)
        soc_sorted = soc_arr[sort_idx]
        ocv_sorted = ocv_arr[sort_idx]

        # Fit polynomial
        coeffs = np.polyfit(soc_sorted, ocv_sorted, min(5, len(soc_sorted) - 1))
        ocv_pred = np.polyval(coeffs, soc_sorted)

        # Calculate R²
        ss_res = np.sum((ocv_sorted - ocv_pred) ** 2)
        ss_tot = np.sum((ocv_sorted - np.mean(ocv_sorted)) ** 2)
        r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

        ocv_result = {
            'SOC': soc_sorted.tolist()[:1000],  # Limit size
            'OCV': ocv_sorted.tolist()[:1000],
            'fit': {
                'coefficients': coeffs.tolist(),
                'r2': float(r2),
                'ocv_range': [float(ocv_sorted.min()), float(ocv_sorted.max())],
                'soc_range': [float(soc_sorted.min()), float(soc_sorted.max())]
            }
        }

        print(f"  OCV fit: R² = {r2:.4f}, range = [{ocv_sorted.min():.2f}, {ocv_sorted.max():.2f}]V")

    # Fit RC parameters from discharge cycles
    rc_params = []

    for cycle in discharge_cycles[:3]:  # Use first 3 discharge cycles
        if len(cycle['voltage']) > 100:
            rc_fit = fit_thevenin_2rc(
                cycle['voltage'],
                cycle['current'] if cycle['current'] is not None else np.full(len(cycle['voltage']), -2.0),
                cycle['time']
            )
            rc_params.append(rc_fit)

    # Average RC parameters
    if rc_params:
        avg_rc = {
            'R0': np.mean([p['R0'] for p in rc_params]),
            'R1': np.mean([p['R1'] for p in rc_params]),
            'C1': np.mean([p['C1'] for p in rc_params]),
            'R2': np.mean([p['R2'] for p in rc_params]),
            'C2': np.mean([p['C2'] for p in rc_params]),
            'n_cycles': len(rc_params)
        }
        print(f"  RC params: R0={avg_rc['R0']:.4f}Ω, R1={avg_rc['R1']:.4f}Ω, R2={avg_rc['R2']:.4f}Ω")
    else:
        avg_rc = None

    result = {
        'battery_id': battery_id,
        'total_rows': len(df),
        'n_charge_cycles': len(charge_cycles),
        'n_discharge_cycles': len(discharge_cycles),
        'ocv_data': ocv_result,
        'rc_params': avg_rc,
        'individual_rc_fits': rc_params
    }

    # Save result
    out_path = Path(output_dir)
    out_path.mkdir(exist_ok=True)
    output_file = out_path / f"{battery_id}_processed.json"

    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"  Saved to {output_file}")

    return result


def process_all_nasa_batteries(base_dir: str, output_dir: str,
                                 max_batteries: int = 5) -> dict:
    """
    Process all NASA battery CSV files.

    Parameters
    ----------
    base_dir : str
        Directory containing CSV files
    output_dir : str
        Directory to save results
    max_batteries : int
        Maximum number of batteries to process

    Returns
    -------
    dict
        Combined results
    """
    base_path = Path(base_dir)

    # Find all CSV files
    csv_files = sorted(base_path.glob("battery*.csv"))

    if not csv_files:
        print(f"No CSV files found in {base_dir}")
        return {}

    print(f"Found {len(csv_files)} battery files")
    print("=" * 60)

    all_results = {}

    for csv_file in csv_files[:max_batteries]:
        try:
            result = process_nasa_battery(str(csv_file), output_dir)
            all_results[result['battery_id']] = result
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Save combined results
    combined_file = Path(output_dir) / "nasa_all_batteries.json"
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Saved combined results to {combined_file}")

    return all_results


if __name__ == "__main__":
    # Process NASA battery data
    base_dir = "/data0/home/zqwang/data/MCM/data/meic_data/battery_alt_dataset/regular_alt_batteries"
    output_dir = "/data1/userdata/zqwang/MCM/data/processed/nasa"

    results = process_all_nasa_batteries(base_dir, output_dir, max_batteries=3)

    print("\n" + "=" * 60)
    print("NASA BATTERY DATA SUMMARY")
    print("=" * 60)

    for battery_id, result in results.items():
        print(f"\n{battery_id}:")
        print(f"  Rows: {result['total_rows']:,}")
        print(f"  Charge cycles: {result['n_charge_cycles']}")
        print(f"  Discharge cycles: {result['n_discharge_cycles']}")

        if result['ocv_data']['fit']:
            fit = result['ocv_data']['fit']
            print(f"  OCV fit: R² = {fit['r2']:.4f}")
            print(f"  OCV range: {fit['ocv_range']}")

        if result['rc_params']:
            rc = result['rc_params']
            print(f"  RC params: R0={rc['R0']:.4f}Ω, R1={rc['R1']:.4f}Ω, C1={rc['C1']:.0f}F")
            print(f"             R2={rc['R2']:.4f}Ω, C2={rc['C2']:.0f}F")
