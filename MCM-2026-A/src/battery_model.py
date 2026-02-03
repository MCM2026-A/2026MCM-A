"""
Battery Layer Model: Thevenin 2RC + KiBaM Recovery + Thermal Model
==============================================================

This module implements the continuous-time battery dynamics including:
- Thevenin equivalent circuit with 2RC branches
- KiBaM (Kinetic Battery Model) for recovery effect
- Lumped thermal model with temperature-dependent parameters
- Aging effects (as scenarios/slow variables)

Reference: IEEE TVT 2011 (He et al.), IEEE TIE (thermal coupling)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class BatteryParams:
    """Battery parameters with temperature/aging dependencies"""

    # Nominal capacity (Ah)
    Q_nom: float = 3.5  # Typical smartphone battery

    # Thevenin 2RC parameters (at reference temperature)
    R0: float = 0.08    # Ohm - internal resistance
    R1: float = 0.02    # Ohm - fast polarization
    C1: float = 1000    # Farad - fast polarization capacitance
    R2: float = 0.03    # Ohm - slow polarization
    C2: float = 5000    # Farad - slow polarization capacitance

    # KiBaM recovery parameters
    c: float = 0.7      # Available well fraction
    k: float = 1e-4     # Exchange rate (1/s)

    # Thermal parameters
    C_th: float = 500   # J/K - thermal capacity
    R_th: float = 5.0   # K/W - thermal resistance
    T_ref: float = 298.15  # K - reference temperature (25°C)

    # Temperature dependence parameters
    E_R: float = 20000  # J/mol - activation energy for resistance
    beta: float = 0.005 # 1/K - capacity temperature coefficient

    # OCV parameters (sigmoid approximation)
    OCV_0: float = 4.2  # V at SOC=1
    OCV_1: float = 3.0  # V at SOC=0

    # Voltage cutoff
    V_cut: float = 3.3  # V - phone shutdown voltage

    # Aging scenario parameters
    Q_eff: float = field(init=False)
    R0_age: float = field(init=False)

    def __post_init__(self):
        self.Q_eff = self.Q_nom
        self.R0_age = 0.0

    def set_aging(self, capacity_loss: float = 0.0, resistance_increase: float = 0.0):
        """Set aging scenario"""
        self.Q_eff = self.Q_nom * (1 - capacity_loss)
        self.R0_age = self.R0 * resistance_increase

    def get_R0(self, T: float) -> float:
        """Temperature-dependent internal resistance"""
        T_ref = self.T_ref
        R0_base = self.R0 + self.R0_age
        # Arrhenius-like dependence
        return R0_base * np.exp(self.E_R / 8.314 * (1/T - 1/T_ref))

    def get_Q_max(self, T: float) -> float:
        """Temperature-dependent capacity"""
        # Capacity decreases at low temperatures
        T_diff = self.T_ref - T
        return self.Q_eff * (1 - self.beta * max(0, T_diff))

    def OCV(self, z: float, T: Optional[float] = None) -> float:
        """
        Open Circuit Voltage as function of SOC
        Using a smoothed sigmoid that approximates typical Li-ion OCV curve
        """
        # Sigmoid approximation for OCV-SOC curve
        # This gives the characteristic curve: flat in middle, steep at ends
        z = np.clip(z, 0.001, 0.999)
        base = self.OCV_1 + (self.OCV_0 - self.OCV_1) * (
            1 / (1 + np.exp(-10 * (z - 0.5)))
        )
        # Small temperature correction (typically -0.5mV/°C)
        if T is not None:
            dT = T - self.T_ref
            base -= 0.0005 * dT
        return base


@dataclass
class BatteryState:
    """Battery state vector (continuous-time)"""
    z: float = 1.0        # SOC [0, 1]
    v1: float = 0.0       # Fast polarization voltage (V)
    v2: float = 0.0       # Slow polarization voltage (V)
    Qa: float = 0.0       # Available well charge (Ah)
    Qb: float = 0.0       # Bound well charge (Ah)
    T: float = 298.15     # Temperature (K)

    def __post_init__(self):
        # Initialize Qa, Qb based on z
        if self.Qa == 0 and self.Qb == 0:
            self.Qa = self.z * 3.5 * 0.7  # Assume c=0.7, Q_nom=3.5
            self.Qb = self.z * 3.5 * 0.3

    def to_vector(self) -> np.ndarray:
        """Convert state to vector for ODE solver"""
        return np.array([self.z, self.v1, self.v2, self.Qa, self.Qb, self.T])

    @classmethod
    def from_vector(cls, vec: np.ndarray) -> 'BatteryState':
        """Create state from vector"""
        return cls(z=vec[0], v1=vec[1], v2=vec[2], Qa=vec[3], Qb=vec[4], T=vec[5])


class BatteryModel:
    """
    Continuous-time battery dynamics model

    State equations:
        dz/dt = -I / Q_eff
        dv1/dt = -v1/(R1*C1) + I/C1
        dv2/dt = -v2/(R2*C2) + I/C2
        dQa/dt = -I + k*(Qb/(1-c) - Qa/c)
        dQb/dt = -k*(Qb/(1-c) - Qa/c)
        dT/dt = I²*R_loss/C_th - (T - T_amb)/(R_th*C_th)
    """

    def __init__(self, params: Optional[BatteryParams] = None):
        self.params = params or BatteryParams()

    def dynamics(self, t: float, state: np.ndarray, I: float, T_amb: float) -> np.ndarray:
        """
        State derivative for ODE solver

        Args:
            t: time (s)
            state: [z, v1, v2, Qa, Qb, T]
            I: current (A, positive for discharge)
            T_amb: ambient temperature (K)

        Returns:
            dstate/dt
        """
        z, v1, v2, Qa, Qb, T = state
        p = self.params

        # Get temperature-dependent parameters
        R0 = p.get_R0(T)
        Q_max = p.get_Q_max(T)

        # SOC derivative (coulomb counting)
        dz_dt = -I / (3600 * Q_max)  # Convert Ah to Coulomb

        # RC branch dynamics
        dv1_dt = -v1 / (p.R1 * p.C1) + I / p.C1
        dv2_dt = -v2 / (p.R2 * p.C2) + I / p.C2

        # KiBaM recovery dynamics
        # Height difference drives exchange
        h_a = Qa / p.c if p.c > 0 else 0
        h_b = Qb / (1 - p.c) if (1 - p.c) > 0 else 0
        phi = p.k * (h_b - h_a) * 3600  # Convert to Ah/s

        dQa_dt = -I / 3600 + phi  # I in A, convert to Ah/s
        dQb_dt = -phi

        # Thermal dynamics (lumped model)
        # Joule heating + convection cooling
        R_loss = R0 + 0.3 * p.R1 + 0.3 * p.R2  # Approximate loss resistance
        Q_gen = I**2 * R_loss
        dT_dt = Q_gen / p.C_th - (T - T_amb) / (p.R_th * p.C_th)

        return np.array([dz_dt, dv1_dt, dv2_dt, dQa_dt, dQb_dt, dT_dt])

    def terminal_voltage(self, state: np.ndarray, I: float) -> float:
        """
        Calculate terminal voltage

        V = OCV(z, T) - I*R0 - v1 - v2
        """
        z, v1, v2, Qa, Qb, T = state
        p = self.params

        OCV = p.OCV(z, T)
        R0 = p.get_R0(T)

        V = OCV - I * R0 - v1 - v2
        return V

    def solve_current_for_power(self, state: np.ndarray, P_batt: float,
                                eta_conv: float = 0.7) -> Tuple[Optional[float], float]:
        """
        Solve for current given battery power demand (constant power load)

        From: P_batt = V * I
        and: V = OCV - I*R0 - v1 - v2

        We get: R0*I² - (OCV - v1 - v2)*I + P_batt = 0

        Returns:
            I: current (A) or None if power demand cannot be met
            V: terminal voltage (V)
        """
        z, v1, v2, Qa, Qb, T = state
        p = self.params

        OCV = p.OCV(z, T)
        R0 = p.get_R0(T)
        U_prime = OCV - v1 - v2

        # Target battery power (accounting for conversion efficiency)
        P_target = P_batt / eta_conv

        # Solve quadratic: R0*I² - U_prime*I + P_target = 0
        discriminant = U_prime**2 - 4 * R0 * P_target

        if discriminant < 0:
            # Power demand too high - cannot maintain voltage
            return None, 0.0

        # Choose the smaller positive root (physical discharge current)
        I = (U_prime - np.sqrt(discriminant)) / (2 * R0)

        if I < 0:
            I = (U_prime + np.sqrt(discriminant)) / (2 * R0)

        V = U_prime - I * R0

        return I, V

    def is_empty(self, state: np.ndarray, I: float) -> bool:
        """
        Check if battery is empty (shutdown condition)

        Empty if:
        1. SOC <= z_min (typically 0%)
        2. Terminal voltage <= V_cut (voltage cutoff)
        3. Available well Qa <= 0 (recovery effect)
        """
        z, v1, v2, Qa, Qb, T = state
        p = self.params

        V = self.terminal_voltage(state, I)

        z_min = 0.0

        if z <= z_min:
            return True
        if V <= p.V_cut:
            return True
        if Qa <= 0:
            return True

        return False


def V0_model_dynamics(t: float, state: np.ndarray, I: float, Q_max: float) -> np.ndarray:
    """
    V0: Simple energy bucket model (no voltage, no thermal, no recovery)

    dz/dt = -I / Q_max
    """
    z = state[0]
    dz_dt = -I / (3600 * Q_max)
    return np.array([dz_dt])


def V1_model_dynamics(t: float, state: np.ndarray, I: float,
                     R0: float, C1: float, R1: float, C2: float, R2: float) -> np.ndarray:
    """
    V1: Thevenin 2RC + constant power coupling (no thermal, no recovery)

    State: [z, v1, v2]
    """
    z, v1, v2 = state

    Q_max = 3.5  # Ah
    dz_dt = -I / (3600 * Q_max)
    dv1_dt = -v1 / (R1 * C1) + I / C1
    dv2_dt = -v2 / (R2 * C2) + I / C2

    return np.array([dz_dt, dv1_dt, dv2_dt])


def V2_model_dynamics(t: float, state: np.ndarray, I: float, T_amb: float,
                     params: BatteryParams) -> np.ndarray:
    """
    V2: V1 + thermal model

    State: [z, v1, v2, T]
    """
    z, v1, v2, T = state

    Q_max = params.get_Q_max(T)
    R0 = params.get_R0(T)

    dz_dt = -I / (3600 * Q_max)
    dv1_dt = -v1 / (params.R1 * params.C1) + I / params.C1
    dv2_dt = -v2 / (params.R2 * params.C2) + I / params.C2

    # Thermal dynamics
    R_loss = R0 + 0.3 * params.R1 + 0.3 * params.R2
    dT_dt = (I**2 * R_loss) / params.C_th - (T - T_amb) / (params.R_th * params.C_th)

    return np.array([dz_dt, dv1_dt, dv2_dt, dT_dt])
