"""
Load Model: Component Power Decomposition

This module implements the load layer of the E4TB-DT framework:
- Screen power (brightness-dependent, power-law)
- CPU/GPU power (load-dependent)
- Network power with tail effect (continuous-time memory state)
- GPS power (warm-up/hold state)
- Background disturbance (unobservable load)
"""

import numpy as np
from dataclasses import dataclass
from typing import Optional, Callable


@dataclass
class LoadParameters:
    """Load model parameters based on AOSP power_profile.xml."""

    # Base power
    P_base: float = 0.05          # Base idle power [W]

    # Screen parameters (power-law model)
    P_scr_min: float = 0.3        # Screen min power [W]
    P_scr_max: float = 1.5        # Screen max power [W]
    gamma: float = 1.2            # Brightness power-law exponent

    # CPU parameters
    P_cpu_idle: float = 0.2       # CPU idle power [W]
    k_cpu: float = 1.5            # CPU power coefficient [W]

    # Network parameters (tail effect)
    P_net_idle: float = 0.1       # Network idle power [W]
    P_net_active: float = 1.0     # Network active power [W]
    tau_tail: float = 8.0         # Tail time constant [s]
    kappa_tail: float = 1.0       # Tail activation coefficient
    alpha_s: float = 0.5          # Signal weakness penalty coefficient

    # GPS parameters
    P_gps_idle: float = 0.05      # GPS idle power [W]
    P_gps_active: float = 0.5     # GPS active power [W]
    tau_gps: float = 30.0         # GPS warm-up time constant [s]

    # Background disturbance
    P_bg_bar: float = 0.1         # Background mean power [W]
    tau_bg: float = 60.0          # Background decay time [s]
    sigma_bg: float = 0.05        # Background noise magnitude [W]
    k_bg: float = 0.5             # Background state coupling

    # Conversion efficiency
    eta_conv: float = 0.7         # DC-DC conversion efficiency


@dataclass
class ControlInput:
    """Control input vector u(t) from scenarios."""

    # Screen
    u_scr: float = 0.0            # Screen on/off [0, 1]
    b: float = 0.0                # Brightness normalized [0, 1]

    # CPU
    u_cpu: float = 0.0            # CPU utilization [0, 1]

    # Network
    r: float = 0.0                # Network transfer intensity [0, 1]
    s: float = 1.0                # Signal strength [0, 1], 1=best

    # GPS
    g: float = 0.0                # GPS on/off [0, 1]

    # Environment
    T_amb: float = 298.15         # Ambient temperature [K]


@dataclass
class LoadState:
    """Load state vector (memory states for tail effects)."""

    x_tail: float = 0.0           # Network tail state [0, 1]
    x_bg: float = 0.0             # Background disturbance state
    a_gps: float = 0.0            # GPS activation state [0, 1]

    def to_array(self) -> np.ndarray:
        """Convert to numpy array."""
        return np.array([self.x_tail, self.x_bg, self.a_gps])

    @classmethod
    def from_array(cls, arr: np.ndarray):
        """Create from numpy array."""
        return cls(x_tail=arr[0], x_bg=arr[1], a_gps=arr[2])


def screen_power(u: ControlInput, params: LoadParameters) -> float:
    """
    Calculate screen power consumption.

    P_scr = u_scr * (P_min + (P_max - P_min) * b^gamma)

    Parameters
    ----------
    u : ControlInput
        Control input vector
    params : LoadParameters
        Load parameters

    Returns
    -------
    float
        Screen power [W]
    """
    if u.u_scr <= 0:
        return 0.0
    return u.u_scr * (params.P_scr_min +
                     (params.P_scr_max - params.P_scr_min) *
                     (u.b ** params.gamma))


def cpu_power(u: ControlInput, params: LoadParameters) -> float:
    """
    Calculate CPU power consumption.

    P_cpu = P_cpu_idle + k_cpu * u_cpu

    Parameters
    ----------
    u : ControlInput
        Control input vector
    params : LoadParameters
        Load parameters

    Returns
    -------
    float
        CPU power [W]
    """
    return params.P_cpu_idle + params.k_cpu * u.u_cpu


def network_power(u: ControlInput, state: LoadState,
                  params: LoadParameters) -> float:
    """
    Calculate network power with tail effect.

    Tail state dynamics:
        dx_tail/dt = -x_tail/tau_tail + kappa_tail * r

    Power consumption:
        P_net = P_idle + Delta_P * x_tail * w(s)
    where w(s) = 1 + alpha_s * (1 - s) accounts for weak signal.

    Parameters
    ----------
    u : ControlInput
        Control input vector
    state : LoadState
        Load state (contains x_tail)
    params : LoadParameters
        Load parameters

    Returns
    -------
    float
        Network power [W]
    """
    # Signal penalty (weaker signal -> higher power)
    w_s = 1 + params.alpha_s * (1 - u.s)

    # Tail-enhanced power (clip to [0, 1] for physical realism)
    delta_P = params.P_net_active - params.P_net_idle
    x_tail = np.clip(state.x_tail, 0.0, 1.0)
    P_net = params.P_net_idle + delta_P * x_tail * w_s

    return P_net


def gps_power(u: ControlInput, state: LoadState,
              params: LoadParameters) -> float:
    """
    Calculate GPS power with warm-up/hold state.

    GPS state dynamics:
        da_gps/dt = (g - a_gps) / tau_gps

    Power consumption:
        P_gps = P_gps_idle + Delta_P_gps * a_gps

    Parameters
    ----------
    u : ControlInput
        Control input vector
    state : LoadState
        Load state (contains a_gps)
    params : LoadParameters
        Load parameters

    Returns
    -------
    float
        GPS power [W]
    """
    delta_P = params.P_gps_active - params.P_gps_idle
    a_gps = np.clip(state.a_gps, 0.0, 1.0)
    return params.P_gps_idle + delta_P * a_gps


def background_power(state: LoadState, params: LoadParameters) -> float:
    """
    Calculate background disturbance power.

    P_bg = P_bg_bar + k_bg * x_bg

    Parameters
    ----------
    state : LoadState
        Load state (contains x_bg)
    params : LoadParameters
        Load parameters

    Returns
    -------
    float
        Background power [W]
    """
    return params.P_bg_bar + params.k_bg * state.x_bg


def total_load_power(u: ControlInput, state: LoadState,
                     params: LoadParameters) -> float:
    """
    Calculate total load power demand.

    P_load = P_base + P_scr + P_cpu + P_net + P_gps + P_bg

    Parameters
    ----------
    u : ControlInput
        Control input vector
    state : LoadState
        Load state
    params : LoadParameters
        Load parameters

    Returns
    -------
    float
        Total load power [W]
    """
    P_scr = screen_power(u, params)
    P_cpu = cpu_power(u, params)
    P_net = network_power(u, state, params)
    P_gps = gps_power(u, state, params)
    P_bg = background_power(state, params)

    return params.P_base + P_scr + P_cpu + P_net + P_gps + P_bg


def power_breakdown(u: ControlInput, state: LoadState,
                    params: LoadParameters) -> dict[str, float]:
    """
    Get individual component powers for analysis.

    Parameters
    ----------
    u : ControlInput
        Control input vector
    state : LoadState
        Load state
    params : LoadParameters
        Load parameters

    Returns
    -------
    dict
        Dictionary with component powers
    """
    return {
        'base': params.P_base,
        'screen': screen_power(u, params),
        'cpu': cpu_power(u, params),
        'network': network_power(u, state, params),
        'gps': gps_power(u, state, params),
        'background': background_power(state, params),
    }


def load_ode(t: float, y: np.ndarray, u_func: Callable[[float], ControlInput],
             params: LoadParameters) -> np.ndarray:
    """
    Load state ODE system.

    State vector: [x_tail, x_bg, a_gps]

    Equations:
        dx_tail/dt = -x_tail/tau_tail + kappa_tail * r(t)
        dx_bg/dt = -x_bg/tau_bg + sigma_bg * w(t) (with w(t) as noise/pulse)
        da_gps/dt = (g(t) - a_gps) / tau_gps

    Parameters
    ----------
    t : float
        Time [s]
    y : np.ndarray
        Load state [x_tail, x_bg, a_gps]
    u_func : callable
        Function that returns ControlInput at time t
    params : LoadParameters
        Load parameters

    Returns
    -------
    np.ndarray
        Time derivatives of load state
    """
    x_tail, x_bg, a_gps = y

    # Get current control input
    u = u_func(t)

    # Tail state dynamics (network)
    dx_tail = -x_tail / params.tau_tail + params.kappa_tail * u.r

    # Background state dynamics (disturbance)
    # For deterministic simulation, use a simple decay toward zero
    # In stochastic mode, add noise term
    dx_bg = -x_bg / params.tau_bg

    # GPS activation state dynamics
    da_gps = (u.g - a_gps) / params.tau_gps

    return np.array([dx_tail, dx_bg, da_gps])


class PiecewiseControl:
    """
    Piecewise constant control input for scenarios.

    Example:
        segments = [
            (0, 3600, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3}),
            (3600, 7200, {'u_scr': 0, 'b': 0, 'u_cpu': 0.1}),
        ]
        u_func = PiecewiseControl(segments)
    """

    def __init__(self, segments: list[tuple[float, float, dict]]):
        """
        Initialize with time segments.

        Parameters
        ----------
        segments : list of tuples
            Each tuple is (t_start, t_end, {param: value, ...})
        """
        self.segments = sorted(segments, key=lambda x: x[0])
        self.defaults = {
            'u_scr': 0.0, 'b': 0.0, 'u_cpu': 0.05,
            'r': 0.0, 's': 1.0, 'g': 0.0,
            'T_amb': 298.15
        }

    def __call__(self, t: float) -> ControlInput:
        """Get control input at time t."""
        # Find the active segment
        params = self.defaults.copy()
        for t_start, t_end, seg_params in self.segments:
            if t_start <= t < t_end:
                params.update(seg_params)
                break
            elif t >= t_end:
                params.update(seg_params)
            # else: keep previous params

        return ControlInput(**params)


if __name__ == "__main__":
    # Test load model
    params = LoadParameters()
    state = LoadState()

    # Test different scenarios
    print("Load Model Test")
    print("=" * 50)

    # Scenario 1: Idle
    u_idle = ControlInput()
    P_idle = total_load_power(u_idle, state, params)
    breakdown = power_breakdown(u_idle, state, params)
    print(f"\nIdle: P_total = {P_idle:.3f} W")
    print(f"  Breakdown: {breakdown}")

    # Scenario 2: Screen on
    u_screen = ControlInput(u_scr=1, b=0.5)
    P_screen = total_load_power(u_screen, state, params)
    breakdown = power_breakdown(u_screen, state, params)
    print(f"\nScreen (b=0.5): P_total = {P_screen:.3f} W")
    print(f"  Breakdown: {breakdown}")

    # Scenario 3: Heavy use
    u_heavy = ControlInput(u_scr=1, b=1.0, u_cpu=0.8, r=0.5)
    state_heavy = LoadState(x_tail=0.8)  # Active tail
    P_heavy = total_load_power(u_heavy, state_heavy, params)
    breakdown = power_breakdown(u_heavy, state_heavy, params)
    print(f"\nHeavy use: P_total = {P_heavy:.3f} W")
    print(f"  Breakdown: {breakdown}")

    # Test brightness nonlinearity
    print(f"\nBrightness nonlinearity (gamma={params.gamma}):")
    for b in [0.2, 0.4, 0.6, 0.8, 1.0]:
        u = ControlInput(u_scr=1, b=b)
        P = screen_power(u, params)
        print(f"  b={b:.1f} -> P_scr={P:.3f} W")
