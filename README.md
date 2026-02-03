# E<sup>4</sup>TB-DT: Event-driven + Electro-thermal + Tail-aware + Recovery-aware Battery Digital Twin

**MCM 2026 Problem A: Modeling Smartphone Battery Drain**

A comprehensive battery digital twin model for predicting smartphone Time-to-Empty (TTE) with integrated electro-chemical, thermal, and usage pattern modeling.

## Overview

This project implements a multi-physics battery model that combines:

- **Thevenin 2RC equivalent circuit model** for electro-chemical dynamics
- **KiBaM (Kinetic Battery Model)** for recovery effect modeling
- **Thermal model** for temperature-dependent battery behavior
- **Component-level load decomposition** (Screen, CPU, Network, GPS, Background)
- **Network tail effect** modeling for power bursts after data transmission
- **6 usage scenarios** covering typical smartphone use cases

## Project Structure

```
MCM/
├── src/
│   ├── models/              # Core model implementations
│   │   ├── battery.py       # Thevenin 2RC + KiBaM battery model
│   │   ├── load.py          # Component power decomposition
│   │   ├── thermal.py       # Thermal model
│   │   └── e4tb_dt.py       # E4TB-DT main model (V0-V3)
│   ├── simulation/          # Simulation and analysis
│   │   ├── solver.py        # ODE/DAE solver + TTE event detection
│   │   ├── scenarios.py     # 6 usage scenario definitions
│   │   └── uncertainty.py   # Sensitivity analysis + Monte Carlo
│   ├── calibration/         # Parameter calibration
│   │   ├── calce_data.py    # CALCE battery data processing
│   │   ├── nasa_battery.py  # NASA battery data
│   │   └── data_processing.py
│   └── utils/               # Utilities
│       ├── parameters.py    # Parameter management
│       └── visualization.py # Plotting and charts
├── run_all_simulations.py   # Main simulation script
├── process_data.py          # Data processing
└── export_all_results.py    # Result export
```

## Model Versions

| Version | Description | Components |
|---------|-------------|------------|
| **V0** | Baseline energy bucket | Simple energy balance |
| **V1** | V0 + Thevenin 2RC | Voltage dynamics, transient response |
| **V2** | V1 + Thermal | Temperature-dependent parameters |
| **V3** | V2 + Tail + KiBaM | Full model with recovery and network effects |

## Usage Scenarios

| Scenario | Description | Key Characteristics |
|----------|-------------|---------------------|
| **S1** | Light daily use | Low power, intermittent usage |
| **S2** | Video streaming | Continuous screen + network |
| **S3** | Gaming | High CPU/GPU load |
| **S4** | Navigation | GPS + continuous network |
| **S5** | Weak signal commute | Network tail effects, variable signal |
| **S6** | Cold outdoor use | Low temperature operation |

## Installation

```bash
# Clone the repository
git clone https://github.com/MCM-Team-2625227/MCM-2026-A.git
cd MCM-2026-A

# Install dependencies
pip install numpy scipy matplotlib seaborn
```

## Quick Start

```python
from src.models.e4tb_dt import E4TB_DT_V3
from src.simulation.scenarios import get_scenario

# Load scenario
scenario = get_scenario('S1')  # Light daily use

# Create model
model = E4TB_DT_V3()

# Run simulation
results = model.simulate(scenario, t_max=24*3600)  # 24 hours

# Get Time-to-Empty prediction
tte = results['tte']
print(f"Predicted battery life: {tte/3600:.1f} hours")
```

## Key Features

### 1. Multi-Physics Battery Model
- Thevenin 2RC equivalent circuit for voltage dynamics
- KiBaM for charge recovery effect
- Temperature-dependent internal resistance and capacity
- Coupled electro-thermal simulation

### 2. Component-Level Load Modeling
- **Screen**: Power proportional to brightness and area
- **CPU**: Dynamic power based on usage intensity
- **Network**: Tail effect modeling (3G/4G/5G/WiFi)
- **GPS**: Positioning power consumption
- **Background**: Random background processes

### 3. Analysis Tools
- **TTE Prediction**: Real-time time-to-empty estimation
- **Sensitivity Analysis**: Identify critical parameters
- **Monte Carlo Simulation**: Uncertainty quantification
- **Ablation Studies**: Compare model versions (V0-V3)

### 4. Visualization
- SOC, voltage, temperature curves
- Power decomposition stack plots
- TTE comparison tables
- Sensitivity analysis charts

## Data Sources

This project uses publicly available datasets:

- **CALCE Battery Data** (University of Maryland) - Battery parameters
- **NASA Battery Aging Data** - Aging model validation
- **Oxford Battery Degradation Dataset** - OCV curves, RC parameters
- **Samsung Device Power Data** - Component power benchmarks

## Results

The model successfully predicts smartphone battery life across various usage scenarios with uncertainty quantification through Monte Carlo simulation.

Key outputs:
- TTE predictions for all 6 scenarios
- Parameter sensitivity rankings (Top 3 critical parameters)
- Version comparison (V0-V3 ablation study)
- Confidence intervals from Monte Carlo analysis

## Requirements

```
numpy >= 1.20.0
scipy >= 1.7.0
matplotlib >= 3.3.0
seaborn >= 0.11.0
```

## Team

MCM Team 2625227

## License

This project is for academic purposes related to the MCM 2026 competition.

## Acknowledgments

- CALCE Battery Research Group (University of Maryland)
- NASA Ames Research Center
- MCM 2026 Problem A Committee
