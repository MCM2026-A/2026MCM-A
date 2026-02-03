"""
CALCE Randomized Walk Battery Data Processing

Extracts OCV curves and RC parameters from CALCE's randomized walk dataset.

Dataset: "Randomized Battery Usage Data Set"
Files: RW9.mat, RW10.mat, RW11.mat, RW12.mat

Data structure:
- step: Individual charge/discharge/rest steps
- Each step has: type (C/D/R), voltage, current, temperature, time
- Voltage range: 3.2-4.2V (single cell - suitable for phone modeling)

Usage:
    python -m src.calibration.randomized_walk
"""

import numpy as np
import scipy.io as sio
from pathlib import Path
from typing import List, Tuple, Dict
import json


def load_rw_mat(mat_path: str) -> dict:
    """
    Load CALCE Randomized Walk .mat file.

    Parameters
    ----------
    mat_path : str
        Path to .mat file

    Returns
    -------
    dict
        Dictionary with step data
    """
    mat = sio.loadmat(mat_path)
    data_struct = mat['data'][0, 0]
    step_data = data_struct['step'][0]

    return {
        'steps': step_data,
        'procedure': data_struct['procedure'][0] if 'procedure' in data_struct.dtype.names else None,
        'description': data_struct['description'][0] if 'description' in data_struct.dtype.names else None,
    }


def extract_steps_by_type(data: dict, step_type: str) -> List[dict]:
    """
    Extract steps of a specific type.

    Parameters
    ----------
    data : dict
        Loaded RW data
    step_type : str
        'C' for charge, 'D' for discharge, 'R' for rest

    Returns
    -------
    list of dict
        Each dict contains step data
    """
    steps = []
    step_data = data['steps']

    for i in range(len(step_data)):
        step = step_data[i]
        type_str = step['type'][0].item() if hasattr(step['type'][0], 'item') else str(step['type'][0])

        if type_str == step_type:
            voltage = step['voltage'][0].flatten()
            current = step['current'][0].flatten()
            temperature = step['temperature'][0].flatten()
            rel_time = step['relativeTime'][0].flatten()

            steps.append({
                'index': i,
                'voltage': voltage,
                'current': current,
                'temperature': temperature,
                'time': rel_time,
            })

    return steps


def extract_ocv_from_charge(data: dict, max_steps: int = 50) -> Dict:
    """
    Extract OCV curve from charge steps.

    During CC charging, voltage approximately follows OCV.

    Parameters
    ----------
    data : dict
        Loaded RW data
    max_steps : int
        Maximum number of charge steps to process

    Returns
    -------
    dict
        OCV data with SOC and OCV arrays
    """
    charge_steps = extract_steps_by_type(data, 'C')
    print(f"Found {len(charge_steps)} charge steps")

    if len(charge_steps) == 0:
        return {'SOC': [], 'OCV': [], 'fit': None}

    # Use first few charge steps
    all_soc = []
    all_ocv = []

    for step in charge_steps[:max_steps]:
        voltage = step['voltage']
        current = step['current']
        time = step['time']

        # Skip if not enough data
        if len(voltage) < 50:
            continue

        # Filter for CC charging phase (constant negative current)
        # During charge, current is negative (discharging from charger perspective)
        # or positive depending on sign convention
        i_median = np.median(current)

        # Approximate SOC from voltage (simple linear mapping)
        # During charge, voltage goes from ~3.4V to ~4.2V
        v_min, v_max = voltage.min(), voltage.max()
        if v_max > v_min + 0.5:  # Significant voltage range
            soc_approx = (voltage - v_min) / (v_max - v_min)
            soc_approx = np.clip(soc_approx, 0, 1)

            all_soc.extend(soc_approx.tolist())
            all_ocv.extend(voltage.tolist())

    if len(all_soc) < 100:
        return {'SOC': [], 'OCV': [], 'fit': None}

    # Convert to arrays and sort
    soc_arr = np.array(all_soc)
    ocv_arr = np.array(all_ocv)

    # Sort by SOC and remove duplicates
    sort_idx = np.argsort(soc_arr)
    soc_sorted = soc_arr[sort_idx]
    ocv_sorted = ocv_arr[sort_idx]

    # Downsample for efficiency
    n_points = min(len(soc_sorted), 5000)
    indices = np.linspace(0, len(soc_sorted) - 1, n_points, dtype=int)
    soc_downsampled = soc_sorted[indices]
    ocv_downsampled = ocv_sorted[indices]

    # Fit polynomial
    degree = min(5, len(soc_downsampled) - 1)
    coeffs = np.polyfit(soc_downsampled, ocv_downsampled, degree)
    ocv_pred = np.polyval(coeffs, soc_downsampled)

    # Calculate R²
    ss_res = np.sum((ocv_downsampled - ocv_pred) ** 2)
    ss_tot = np.sum((ocv_downsampled - np.mean(ocv_downsampled)) ** 2)
    r2 = 1 - (ss_res / ss_tot) if ss_tot > 0 else 0

    return {
        'SOC': soc_downsampled.tolist()[:1000],
        'OCV': ocv_downsampled.tolist()[:1000],
        'fit': {
            'coefficients': coeffs.tolist(),
            'r2': float(r2),
            'ocv_range': [float(ocv_downsampled.min()), float(ocv_downsampled.max())],
            'soc_range': [float(soc_downsampled.min()), float(soc_downsampled.max())]
        }
    }


def fit_rc_from_discharge(data: dict, max_steps: int = 30) -> Dict:
    """
    Fit Thevenin RC parameters from discharge steps.

    Parameters
    ----------
    data : dict
        Loaded RW data
    max_steps : int
        Maximum number of discharge steps to analyze

    Returns
    -------
    dict
        RC parameters
    """
    discharge_steps = extract_steps_by_type(data, 'D')
    print(f"Found {len(discharge_steps)} discharge steps")

    if len(discharge_steps) == 0:
        return {}

    rc_params_list = []

    for step in discharge_steps[:max_steps]:
        voltage = step['voltage']
        current = step['current']
        time = step['time']

        if len(voltage) < 50:
            continue

        # Estimate parameters
        # R0 from instantaneous voltage drop
        v_start = voltage[0]
        v_end = voltage[min(10, len(voltage)-1)]
        i_load = np.median(current)

        if abs(i_load) > 0.1:
            R0 = abs(v_start - v_end) / abs(i_load)
            R0 = max(0.01, min(0.5, R0))
        else:
            R0 = 0.1

        # Typical values for 2Ah cell
        tau1 = 2.0  # Fast RC (seconds)
        tau2 = 30.0  # Slow RC (seconds)

        # Estimate voltage sag
        v_sag_total = voltage[0] - voltage[-1]
        if abs(i_load) > 0.1:
            R_total = abs(v_sag_total) / abs(i_load)
            R_total = max(R0, R_total)

            # Split between fast and slow
            R1 = R_total * 0.3
            R2 = R_total * 0.7
        else:
            R1 = 0.02
            R2 = 0.05

        C1 = tau1 / R1 if R1 > 0 else 100
        C2 = tau2 / R2 if R2 > 0 else 600

        rc_params_list.append({
            'R0': R0,
            'R1': R1,
            'C1': C1,
            'R2': R2,
            'C2': C2,
        })

    if not rc_params_list:
        return {}

    # Average parameters
    avg_rc = {
        'R0': np.mean([p['R0'] for p in rc_params_list]),
        'R1': np.mean([p['R1'] for p in rc_params_list]),
        'C1': np.mean([p['C1'] for p in rc_params_list]),
        'R2': np.mean([p['R2'] for p in rc_params_list]),
        'C2': np.mean([p['C2'] for p in rc_params_list]),
        'n_steps': len(rc_params_list),
    }

    return avg_rc


def get_voltage_summary(data: dict) -> dict:
    """Get voltage/current/temperature summary statistics."""
    step_data = data['steps']

    all_v = []
    all_i = []
    all_t = []

    for step in step_data:
        all_v.extend(step['voltage'][0].flatten().tolist())
        all_i.extend(step['current'][0].flatten().tolist())
        all_t.extend(step['temperature'][0].flatten().tolist())

    all_v = np.array(all_v)
    all_i = np.array(all_i)
    all_t = np.array(all_t)

    return {
        'voltage_min': float(all_v.min()),
        'voltage_max': float(all_v.max()),
        'voltage_mean': float(all_v.mean()),
        'current_min': float(all_i.min()),
        'current_max': float(all_i.max()),
        'temp_min': float(all_t.min()),
        'temp_max': float(all_t.max()),
        'n_steps': len(step_data),
    }


def process_rw_file(mat_path: str, output_dir: str) -> dict:
    """
    Process a single Randomized Walk .mat file.

    Parameters
    ----------
    mat_path : str
        Path to .mat file
    output_dir : str
        Directory to save results

    Returns
    -------
    dict
        Processing results
    """
    file_id = Path(mat_path).stem

    print(f"\nProcessing {file_id}...")

    # Load data
    data = load_rw_mat(mat_path)

    # Get summary statistics
    summary = get_voltage_summary(data)
    print(f"  Steps: {summary['n_steps']:,}")
    print(f"  Voltage: [{summary['voltage_min']:.2f}, {summary['voltage_max']:.2f}] V")
    print(f"  Current: [{summary['current_min']:.2f}, {summary['current_max']:.2f}] A")

    # Extract OCV
    ocv_data = extract_ocv_from_charge(data, max_steps=100)
    if ocv_data['fit']:
        print(f"  OCV fit: R² = {ocv_data['fit']['r2']:.4f}")

    # Fit RC parameters
    rc_params = fit_rc_from_discharge(data, max_steps=50)
    if rc_params:
        print(f"  RC params: R0={rc_params['R0']:.4f}Ω, R1={rc_params['R1']:.4f}Ω, "
              f"C1={rc_params['C1']:.0f}F, R2={rc_params['R2']:.4f}Ω, C2={rc_params['C2']:.0f}F")

    result = {
        'file_id': file_id,
        'summary': summary,
        'ocv_data': ocv_data,
        'rc_params': rc_params,
    }

    # Save result
    out_path = Path(output_dir)
    out_path.mkdir(exist_ok=True)
    output_file = out_path / f"{file_id}_processed.json"

    with open(output_file, 'w') as f:
        json.dump(result, f, indent=2)

    print(f"  Saved to {output_file}")

    return result


def process_all_rw_files(base_dir: str, output_dir: str) -> dict:
    """
    Process all Randomized Walk .mat files.

    Parameters
    ----------
    base_dir : str
        Directory containing .mat files
    output_dir : str
        Directory to save results

    Returns
    -------
    dict
        Combined results
    """
    base_path = Path(base_dir)

    # Find all .mat files
    mat_files = sorted(base_path.glob("RW*.mat"))

    if not mat_files:
        print(f"No RW .mat files found in {base_dir}")
        return {}

    print(f"Found {len(mat_files)} RW files")
    print("=" * 60)

    all_results = {}

    for mat_file in mat_files:
        try:
            result = process_rw_file(str(mat_file), output_dir)
            all_results[result['file_id']] = result
        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Save combined results
    combined_file = Path(output_dir) / "rw_all_batteries.json"
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Saved combined results to {combined_file}")

    return all_results


if __name__ == "__main__":
    # Process Randomized Walk data
    base_dir = "/data0/home/zqwang/data/MCM/data/randomized_usage/11. Randomized Battery Usage Data Set/uniform_charge/Battery_Uniform_Distribution_Charge_Discharge_DataSet_2Post/data/Matlab"
    output_dir = "/data1/userdata/zqwang/MCM/data/processed/randomized_walk"

    results = process_all_rw_files(base_dir, output_dir)

    print("\n" + "=" * 60)
    print("RANDOMIZED WALK BATTERY DATA SUMMARY")
    print("=" * 60)

    for file_id, result in results.items():
        print(f"\n{file_id}:")
        print(f"  Steps: {result['summary']['n_steps']:,}")
        print(f"  Voltage range: [{result['summary']['voltage_min']:.2f}, {result['summary']['voltage_max']:.2f}] V")

        if result['ocv_data']['fit']:
            fit = result['ocv_data']['fit']
            print(f"  OCV fit: R² = {fit['r2']:.4f}")

        if result['rc_params']:
            rc = result['rc_params']
            print(f"  RC: R0={rc['R0']:.4f}Ω, R1={rc['R1']:.4f}Ω, R2={rc['R2']:.4f}Ω")
