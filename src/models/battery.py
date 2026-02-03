"""
Battery Model: Thevenin 2RC + KiBaM (Kinetic Battery Model)

This module implements the battery layer of the E4TB-DT framework:
- Thevenin equivalent circuit with 2 RC branches
- KiBaM (Kinetic Battery Model) for recovery effect
- Thermal model
- Terminal voltage calculation
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional


@dataclass
class BatteryParameters:
    """Battery model parameters based on CALCE/Oxford data."""

    # Capacity parameters
    Q_nom: float = 4.0          # Nominal capacity [Ah]
    Q_eff: float = 4.0          # Effective capacity [Ah] (can be reduced by aging)
    eta_d: float = 1.0          # Discharge Coulombic efficiency

    # Thevenin 2RC parameters
    R0: float = 0.1             # Ohmic resistance [Ohm]
    R1: float = 0.02            # Fast polarization resistance [Ohm]
    C1: float = 100.0           # Fast polarization capacitance [F]
    R2: float = 0.05            # Slow polarization resistance [Ohm]
    C2: float = 600.0           # Slow polarization capacitance [F]

    # KiBaM (Recovery effect) parameters
    c: float = 0.7              # Available well fraction [0, 1]
    k_kibam: float = 0.01       # Exchange rate between wells [1/s]

    # Thermal parameters
    C_th: float = 500.0         # Thermal capacity [J/K]
    R_th: float = 5.0           # Thermal resistance [K/W]
    R_loss_coeff: float = 0.8   # Fraction of I^2*R loss converted to heat

    # Voltage thresholds
    V_cut: float = 3.3          # Cutoff voltage [V]
    z_min: float = 0.01         # Minimum SOC

    # Temperature dependence parameters
    T_ref: float = 298.15       # Reference temperature [K] (25°C)
    E_R: float = 20000.0        # Activation energy for resistance [J/mol]
    beta_Q: float = 0.005       # Capacity temperature coefficient [1/K]

    def get_R0(self, T: float) -> float:
        """Get ohmic resistance at temperature T."""
        return self.R0 * np.exp(self.E_R / 8.314 * (1/T - 1/self.T_ref))

    def get_Q_eff(self, T: float) -> float:
        """Get effective capacity at temperature T."""
        delta_T = max(0, self.T_ref - T)
        return self.Q_eff * (1 - self.beta_Q * delta_T)


def U_oc(z: float, T: float = 298.15) -> float:
    """
    Open Circuit Voltage as a function of SOC and temperature.

    Simplified OCV-SOC relationship based on typical Li-ion battery.
    Uses a combination of polynomial and logarithmic terms.

    Parameters
    ----------
    z : float or np.ndarray
        State of Charge [0, 1]
    T : float
        Temperature [K]

    Returns
    -------
    float or np.ndarray
        Open circuit voltage [V]
    """
    # Preserve scalar flag before conversion
    is_scalar = np.isscalar(z)

    # Convert to numpy array for element-wise operations
    z = np.asarray(z, dtype=float)

    # Temperature correction (small positive slope with T)
    T_corr = 0.0001 * (T - 298.15)

    # Clip z to valid range to avoid log(0) or log(negative)
    z_safe = np.clip(z, 1e-6, 1.0 - 1e-6)

    # Combined model: polynomial + log terms
    # This captures the steep rise at low SOC and plateau at mid-high SOC
    v_oc = (
        3.2 +
        0.6 * z_safe +
        0.3 * z_safe**2 -
        0.2 * z_safe**3 +
        0.1 * np.log(z_safe + 0.01) +
        0.05 * np.log(1.01 - z_safe)
    )

    # Add temperature correction and clip to physical range
    result = np.clip(v_oc + T_corr, 3.0, 4.3)

    # Return scalar if input was scalar
    if is_scalar:
        return float(result)
    return result


class BatteryState:
    """Battery state vector."""

    def __init__(self, z: float = 1.0, v1: float = 0.0, v2: float = 0.0,
                 Qa: Optional[float] = None, Qb: Optional[float] = None,
                 T: float = 298.15):
        """
        Initialize battery state.

        Parameters
        ----------
        z : float
            SOC [0, 1]
        v1 : float
            Fast polarization voltage [V]
        v2 : float
            Slow polarization voltage [V]
        Qa : float, optional
            Available well charge [Ah]. If None, derived from z and c
        Qb : float, optional
            Bound well charge [Ah]. If None, derived from z and c
        T : float
            Battery temperature [K]
        """
        self.z = z
        self.v1 = v1
        self.v2 = v2
        self.T = T

        # Initialize KiBaM wells if not provided
        self.Qa = Qa
        self.Qb = Qb

    def initialize_wells(self, Q_total: float, c: float):
        """Initialize KiBaM wells from total charge."""
        self.Qa = Q_total * c
        self.Qb = Q_total * (1 - c)

    def to_array(self) -> np.ndarray:
        """Convert state to numpy array for ODE solver."""
        return np.array([self.z, self.v1, self.v2,
                        self.Qa if self.Qa is not None else 0.0,
                        self.Qb if self.Qb is not None else 0.0,
                        self.T])

    @classmethod
    def from_array(cls, arr: np.ndarray):
        """Create state from numpy array."""
        return cls(z=arr[0], v1=arr[1], v2=arr[2],
                  Qa=arr[3], Qb=arr[4], T=arr[5])


def battery_ode(t: float, y: np.ndarray, I: float, params: BatteryParameters,
                T_amb: float = 298.15) -> np.ndarray:
    """
    Battery ODE system.

    State vector: [z, v1, v2, Qa, Qb, T]

    Equations:
        dz/dt = (dQa/dt + dQb/dt) / Q_nom  # KiBaM-coupled SOC
        dv1/dt = -v1/(R1*C1) + I/C1
        dv2/dt = -v2/(R2*C2) + I/C2
        dQa/dt = -I + phi
        dQb/dt = -phi
        dT/dt = I^2 * R_loss / C_th - (T - T_amb) / (R_th * C_th)

    where phi = k * (Qb/(1-c) - Qa/c) is the KiBaM exchange flux.

    Parameters
    ----------
    t : float
        Time [s]
    y : np.ndarray
        State vector [z, v1, v2, Qa, Qb, T]
    I : float
        Current [A] (positive for discharge)
    params : BatteryParameters
        Battery parameters
    T_amb : float
        Ambient temperature [K]

    Returns
    -------
    np.ndarray
        Time derivatives of state vector
    """
    z, v1, v2, Qa, Qb, T = y

    # Get temperature-dependent parameters
    R0_T = params.get_R0(T)

    # KiBaM (Kinetic Battery Model) - recovery effect
    # Charge heights in each well (handle negative Qa for proper KiBaM behavior)
    h_a = max(Qa, 0) / params.c
    h_b = max(Qb, 0) / (1 - params.c)

    # Exchange flux (from bound to available well)
    phi = params.k_kibam * (h_b - h_a)

    # Convert I (A) to Ah/s for KiBaM charge balance
    dQa_dt = -I / 3600 + phi
    dQb_dt = -phi

    # SOC dynamics - coupled with KiBaM (z tracks (Qa+Qb)/Q_nom)
    # This allows recovery effect to increase apparent SOC
    # Note: dQa_dt and dQb_dt are in Ah/s, Q_nom is in Ah
    dz_dt = (dQa_dt + dQb_dt) / params.Q_nom

    # Thevenin 2RC polarization dynamics
    dv1_dt = -v1 / (params.R1 * params.C1) + I / params.C1
    dv2_dt = -v2 / (params.R2 * params.C2) + I / params.C2

    # Thermal model (lumped)
    # Heat generation: I^2 * R_loss (Joule heating)
    # Heat dissipation: (T - T_amb) / R_th
    R_total = R0_T + params.R1 + params.R2
    Q_gen = (I**2) * R_total * params.R_loss_coeff
    Q_diss = (T - T_amb) / params.R_th
    dT_dt = (Q_gen - Q_diss) / params.C_th

    return np.array([dz_dt, dv1_dt, dv2_dt, dQa_dt, dQb_dt, dT_dt])


def terminal_voltage(y: np.ndarray, I: float, params: BatteryParameters) -> float:
    """
    Calculate terminal voltage.

    V = U_oc(z, T) - I*R0(T) - v1 - v2

    Parameters
    ----------
    y : np.ndarray
        State vector [z, v1, v2, Qa, Qb, T]
    I : float
        Current [A] (positive for discharge)
    params : BatteryParameters
        Battery parameters

    Returns
    -------
    float
        Terminal voltage [V]
    """
    z, v1, v2, Qa, Qb, T = y

    # Get temperature-dependent OCV and resistance
    V_oc = U_oc(z, T)
    R0_T = params.get_R0(T)

    # Terminal voltage
    V_term = V_oc - I * R0_T - v1 - v2

    return V_term


def solve_current_for_power(y: np.ndarray, P_load: float,
                           params: BatteryParameters,
                           eta_conv: float = 0.7) -> tuple[float, float]:
    """
    Solve for battery current given power demand (DAE coupling).

    For a constant power load:
        P_batt = P_load / eta_conv = V * I
        V = U_oc - I*R0 - v1 - v2

    This gives a quadratic equation:
        R0 * I^2 - U' * I + P_batt = 0
    where U' = U_oc - v1 - v2

    The physically meaningful root (smaller one) is:
        I = [U' - sqrt(U'^2 - 4*R0*P_batt)] / (2*R0)

    Parameters
    ----------
    y : np.ndarray
        State vector [z, v1, v2, Qa, Qb, T]
    P_load : float
        Load power demand [W]
    params : BatteryParameters
        Battery parameters
    eta_conv : float
        DC-DC conversion efficiency

    Returns
    -------
    tuple
        (I, V) - Current [A] and Voltage [V]
        Returns (None, None) if power demand is too high
    """
    z, v1, v2, Qa, Qb, T = y

    # Battery power demand
    P_batt = P_load / eta_conv

    # Reduced open circuit voltage (excluding polarization drops)
    U_prime = U_oc(z, T) - v1 - v2
    R0_T = params.get_R0(T)

    # Quadratic coefficients: R0*I^2 - U'*I + P_batt = 0
    a = R0_T
    b = -U_prime
    c = P_batt

    # Discriminant
    disc = b**2 - 4*a*c

    if disc < 0:
        # Power demand too high - cannot maintain voltage
        return None, None

    # Smaller root is the physical one
    sqrt_disc = np.sqrt(disc)
    I = (-b - sqrt_disc) / (2*a)

    # Terminal voltage
    V = U_prime - I * R0_T

    return I, V


def is_depleted(y: np.ndarray, I: float, params: BatteryParameters) -> bool:
    """
    Check if battery is depleted.

    Depletion conditions:
        1. SOC <= z_min
        2. V <= V_cut
        3. Qa <= 0 (available well empty)

    Parameters
    ----------
    y : np.ndarray
        State vector
    I : float
        Current [A]
    params : BatteryParameters
        Battery parameters

    Returns
    -------
    bool
        True if battery is depleted
    """
    z, v1, v2, Qa, Qb, T = y

    # Check SOC threshold
    if z <= params.z_min:
        return True

    # Check voltage cutoff
    V = terminal_voltage(y, I, params)
    if V <= params.V_cut:
        return True

    # Check available well depletion (KiBaM)
    if Qa is not None and Qa <= 0:
        return True

    return False


if __name__ == "__main__":
    # Simple test
    params = BatteryParameters()
    state = BatteryState(z=1.0, T=298.15)
    state.initialize_wells(params.Q_nom, params.c)

    print("Battery Model Test")
    print(f"Nominal capacity: {params.Q_nom} Ah")
    print(f"Initial SOC: {state.z}")
    print(f"Initial Qa: {state.Qa:.3f} Ah")
    print(f"Initial Qb: {state.Qb:.3f} Ah")
    print(f"OCV at z=1.0: {U_oc(1.0):.3f} V")
    print(f"OCV at z=0.5: {U_oc(0.5):.3f} V")
    print(f"OCV at z=0.1: {U_oc(0.1):.3f} V")

    # Test current solve
    y = state.to_array()
    for P in [0.5, 1.0, 2.0, 5.0]:
        I, V = solve_current_for_power(y, P, params)
        print(f"P_load={P}W -> I={I:.3f}A, V={V:.3f}V")
