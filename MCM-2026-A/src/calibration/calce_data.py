"""
CALCE Battery Data Processing

Extracts OCV curves and impedance parameters from CALCE dataset.
Dataset: NASA CALCE Battery Aging Data

Files processed:
- B0005.mat, B0006.mat, B0007.mat, B0018.mat

Data structure:
- cycle: charge, discharge, impedance operations
- discharge: Voltage_measured, Current_measured, Temperature_measured, Capacity
- impedance: Sense_current, Battery_impedance, Re, Rct

Usage:
    python -m src.calibration.calce_data
"""

import numpy as np
import scipy.io as sio
from pathlib import Path
from typing import Optional
import json


def load_calce_mat(mat_path: str) -> dict:
    """
    Load CALCE .mat file.

    The CALCE data structure is:
    - Top level: {'B0005': (1, 1) struct with 'cycle' field}
    - cycle field: (1, N) struct array where N = number of cycles
    - Each cycle has: type, ambient_temperature, time, data

    Parameters
    ----------
    mat_path : str
        Path to .mat file

    Returns
    -------
    np.ndarray
        Structured array of cycles with shape (1, N)
    """
    mat = sio.loadmat(mat_path)
    # Find the battery ID key
    for key in mat.keys():
        if not key.startswith('__'):
            battery_struct = mat[key]
            # Extract cycle array: (1, N_cycles)
            cycle_data = battery_struct[0, 0]['cycle']
            return cycle_data
    raise ValueError(f"Could not find cycle data in {mat_path}")


def extract_ocv_curve(mat_path: str, cycle_index: int = 0) -> dict:
    """
    Extract OCV curve from a discharge cycle.

    Uses the discharge data to estimate OCV vs SOC relationship.
    At low C-rates, terminal voltage approximates OCV.

    Parameters
    ----------
    mat_path : str
        Path to .mat file
    cycle_index : int
        Which discharge cycle to use (typically first cycle for fresh battery)

    Returns
    -------
    dict
        {'SOC': [...], 'OCV': [...], 'V_full': [...], 'I_full': [...]}
    """
    data = load_calce_mat(mat_path)
    # data shape is (1, N_cycles)
    n_cycles = data.shape[1]

    # Find discharge cycles
    discharge_cycles = []
    for i in range(n_cycles):
        cycle = data[0, i]
        # type is a string in object array
        cycle_type_str = str(cycle['type'][0])
        if cycle_type_str == 'discharge':
            discharge_cycles.append((i, cycle))

    if not discharge_cycles:
        raise ValueError(f"No discharge cycles found in {mat_path}")

    # Use specified cycle (or first available)
    idx, cycle = discharge_cycles[min(cycle_index, len(discharge_cycles) - 1)]

    # Extract discharge data
    cycle_data = cycle['data'][0, 0]
    voltage = cycle_data['Voltage_measured'][0, 0].flatten()
    current = cycle_data['Current_measured'][0, 0].flatten()
    time = cycle_data['Time'][0, 0].flatten()

    # Calculate SOC (assuming starts at 100%)
    # Integrate current to get charge removed
    dt = np.diff(time, prepend=0)
    dq = -current * dt / 3600  # Ah
    soc = 1.0 - np.cumsum(dq)
    soc = soc / soc.max()  # Normalize to [0, 1]

    # Filter: only use reasonable SOC range
    valid = (soc > 0.05) & (soc < 0.98)
    soc_filtered = soc[valid]
    ocv_filtered = voltage[valid]

    # Sort by SOC for proper OCV curve
    sort_idx = np.argsort(soc_filtered)
    soc_sorted = soc_filtered[sort_idx]
    ocv_sorted = ocv_filtered[sort_idx]

    return {
        'SOC': soc_sorted.tolist(),
        'OCV': ocv_sorted.tolist(),
        'V_full': voltage.tolist(),
        'I_full': current.tolist(),
        'time_full': time.tolist(),
        'cycle_index': idx
    }


def extract_impedance_params(mat_path: str) -> dict:
    """
    Extract impedance parameters from EIS measurements.

    Parameters
    ----------
    mat_path : str
        Path to .mat file

    Returns
    -------
    dict
        {'Re': [...], 'Rct': [...], 'R_total': [...], 'cycle_indices': [...]}
    """
    data = load_calce_mat(mat_path)
    n_cycles = data.shape[1]

    # Find impedance cycles
    impedance_cycles = []
    for i in range(n_cycles):
        cycle = data[0, i]
        cycle_type_str = str(cycle['type'][0])
        if cycle_type_str == 'impedance':
            impedance_cycles.append((i, cycle))

    if not impedance_cycles:
        raise ValueError(f"No impedance cycles found in {mat_path}")

    results = {
        'Re': [],
        'Rct': [],
        'R_total': [],
        'cycle_indices': [],
        'Battery_impedance': []
    }

    for idx, cycle in impedance_cycles:
        cycle_data = cycle['data'][0, 0]

        # Extract impedance parameters
        if 'Re' in cycle_data.dtype.names and 'Rct' in cycle_data.dtype.names:
            Re = cycle_data['Re'][0, 0].flatten()
            Rct = cycle_data['Rct'][0, 0].flatten()

            # Use median value for this cycle
            Re_median = float(np.median(Re)) if len(Re) > 0 else 0.0
            Rct_median = float(np.median(Rct)) if len(Rct) > 0 else 0.0

            results['Re'].append(Re_median)
            results['Rct'].append(Rct_median)
            results['R_total'].append(Re_median + Rct_median)
            results['cycle_indices'].append(int(idx))

        if 'Battery_impedance' in cycle_data.dtype.names:
            Z = cycle_data['Battery_impedance'][0, 0].flatten()
            results['Battery_impedance'].append(Z.tolist())

    return results


def extract_capacity_fade(mat_path: str) -> dict:
    """
    Extract capacity fade over battery lifetime.

    Parameters
    ----------
    mat_path : str
        Path to .mat file

    Returns
    -------
    dict
        {'cycle': [...], 'capacity': [...], 'capacity_pct': [...]}
    """
    data = load_calce_mat(mat_path)
    n_cycles = data.shape[1]

    cycles = []
    capacities = []

    for i in range(n_cycles):
        cycle = data[0, i]
        cycle_type_str = str(cycle['type'][0])

        if cycle_type_str == 'discharge':
            cycle_data = cycle['data'][0, 0]

            # Get capacity if available
            if 'Capacity' in cycle_data.dtype.names:
                cap = cycle_data['Capacity'][0, 0].flatten()
                if len(cap) > 0:
                    cycles.append(i)
                    capacities.append(float(cap[0]))

    # Normalize to percentage of initial capacity
    if capacities:
        initial_cap = capacities[0]
        cap_pct = [c / initial_cap * 100 for c in capacities]
    else:
        cap_pct = []

    return {
        'cycle': cycles,
        'capacity': capacities,
        'capacity_pct': cap_pct,
        'initial_capacity': capacities[0] if capacities else None
    }


def fit_ocv_polynomial(soc: np.ndarray, ocv: np.ndarray, degree: int = 5) -> dict:
    """
    Fit OCV-SOC curve with polynomial.

    Parameters
    ----------
    soc : np.ndarray
        State of charge values [0, 1]
    ocv : np.ndarray
        OCV corresponding to SOC
    degree : int
        Polynomial degree

    Returns
    -------
    dict
        Polynomial coefficients and fit quality
    """
    coeffs = np.polyfit(soc, ocv, degree)

    # Calculate R²
    ocv_pred = np.polyval(coeffs, soc)
    ss_res = np.sum((ocv - ocv_pred) ** 2)
    ss_tot = np.sum((ocv - np.mean(ocv)) ** 2)
    r2 = 1 - (ss_res / ss_tot)

    # Calculate RMSE
    rmse = np.sqrt(np.mean((ocv - ocv_pred) ** 2))

    return {
        'coefficients': coeffs.tolist(),
        'r2': float(r2),
        'rmse': float(rmse),
        'soc_range': [float(soc.min()), float(soc.max())],
        'ocv_range': [float(ocv.min()), float(ocv.max())]
    }


def process_all_calce_data(base_dir: str, output_dir: str):
    """
    Process all CALCE battery data files.

    Parameters
    ----------
    base_dir : str
        Directory containing .mat files
    output_dir : str
        Directory to save processed results
    """
    base_path = Path(base_dir)
    out_path = Path(output_dir)
    out_path.mkdir(exist_ok=True)

    # Find all .mat files
    mat_files = list(base_path.glob("B*.mat"))

    if not mat_files:
        print(f"No .mat files found in {base_dir}")
        return

    print(f"Found {len(mat_files)} CALCE battery files")
    print("=" * 60)

    all_results = {}

    for mat_file in sorted(mat_files):
        battery_id = mat_file.stem
        print(f"\nProcessing {battery_id}...")

        try:
            # Extract OCV curve
            ocv_data = extract_ocv_curve(str(mat_file))
            soc = np.array(ocv_data['SOC'])
            ocv = np.array(ocv_data['OCV'])

            # Fit polynomial
            ocv_fit = fit_ocv_polynomial(soc, ocv, degree=5)

            # Extract impedance
            imp_data = extract_impedance_params(str(mat_file))

            # Extract capacity fade
            cap_data = extract_capacity_fade(str(mat_file))

            # Combine results
            result = {
                'battery_id': battery_id,
                'ocv_data': ocv_data,
                'ocv_fit': ocv_fit,
                'impedance': imp_data,
                'capacity_fade': cap_data
            }

            all_results[battery_id] = result

            # Save individual file
            output_file = out_path / f"{battery_id}_processed.json"
            with open(output_file, 'w') as f:
                json.dump(result, f, indent=2)

            print(f"  OCV range: {ocv_fit['ocv_range'][0]:.2f} - {ocv_fit['ocv_range'][1]:.2f} V")
            print(f"  OCV fit R²: {ocv_fit['r2']:.4f}")
            print(f"  Initial capacity: {cap_data['initial_capacity']:.2f} Ah")
            if imp_data['Re']:
                print(f"  Initial Re: {imp_data['Re'][0]:.4f} Ohm")
                print(f"  Initial Rct: {imp_data['Rct'][0]:.4f} Ohm")

        except Exception as e:
            print(f"  ERROR: {e}")
            import traceback
            traceback.print_exc()

    # Save combined results
    combined_file = out_path / "calce_all_batteries.json"
    with open(combined_file, 'w') as f:
        json.dump(all_results, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Saved results to {out_path}")

    return all_results


def print_summary(all_results: dict):
    """Print summary of processed CALCE data."""
    print("\n" + "=" * 60)
    print("CALCE BATTERY DATA SUMMARY")
    print("=" * 60)

    for battery_id, result in all_results.items():
        print(f"\n{battery_id}:")
        print(f"  OCV fit: R² = {result['ocv_fit']['r2']:.4f}")
        print(f"  Capacity: {result['capacity_fade']['initial_capacity']:.2f} Ah")

        imp = result['impedance']
        if imp['Re']:
            print(f"  Re (first): {imp['Re'][0]:.4f} Ohm")
            print(f"  Re (last): {imp['Re'][-1]:.4f} Ohm")
            print(f"  Re increase: {(imp['Re'][-1]/imp['Re'][0] - 1)*100:.1f}%")

        cap = result['capacity_fade']
        if cap['capacity_pct']:
            print(f"  Cycles: {len(cap['capacity_pct'])}")
            print(f"  Capacity fade: {cap['capacity_pct'][-1]:.1f}% of initial")


if __name__ == "__main__":
    # Process CALCE data
    base_dir = "/data0/home/zqwang/data/MCM/data/battery_dataset/5. Battery Data Set/FY08Q4"
    output_dir = "/data1/userdata/zqwang/MCM/data/processed/calce"

    results = process_all_calce_data(base_dir, output_dir)
    print_summary(results)
