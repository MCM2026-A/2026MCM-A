"""
ODE/DAE Solver with TTE Event Detection

This module implements the solver for the E4TB-DT framework:
- ODE integration using scipy.solve_ivp
- DAE coupling (power-to-current calculation)
- Time-to-Empty (TTE) event detection
- Full system simulation
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass
from typing import Callable, Optional, Tuple

from ..models.battery import (
    BatteryParameters, BatteryState, battery_ode,
    terminal_voltage, solve_current_for_power, is_depleted, U_oc
)
from ..models.load import (
    LoadParameters, LoadState, ControlInput,
    total_load_power, load_ode, PiecewiseControl
)


@dataclass
class SimulationResult:
    """Results from a TTE simulation."""

    # Time points
    t: np.ndarray

    # Battery states
    SOC: np.ndarray
    voltage: np.ndarray
    temperature: np.ndarray

    # Load states
    x_tail: np.ndarray
    a_gps: np.ndarray

    # Power breakdown
    P_total: np.ndarray
    P_components: dict[str, np.ndarray]

    # Current
    current: np.ndarray

    # TTE
    TTE: float

    # Depletion reason
    depletion_reason: str

    # Final state
    final_SOC: float
    final_voltage: float


def combined_ode(t: float, y: np.ndarray,
                battery_params: BatteryParameters,
                load_params: LoadParameters,
                u_func: Callable[[float], ControlInput],
                T_amb: float = 298.15) -> np.ndarray:
    """
    Combined ODE system for battery + load.

    State vector structure:
        y[0:6]  - Battery state [z, v1, v2, Qa, Qb, T]
        y[6:9]  - Load state [x_tail, x_bg, a_gps]

    Parameters
    ----------
    t : float
        Time [s]
    y : np.ndarray
        Combined state vector
    battery_params : BatteryParameters
        Battery parameters
    load_params : LoadParameters
        Load parameters
    u_func : callable
        Control input function
    T_amb : float
        Ambient temperature [K]

    Returns
    -------
    np.ndarray
        Time derivatives
    """
    # Split state
    y_batt = y[0:6]
    y_load = y[6:9]

    # Get current control input
    u = u_func(t)
    T_env = u.T_amb if hasattr(u, 'T_amb') else T_amb

    # Get load state
    load_state = LoadState.from_array(y_load)

    # Calculate power demand
    P_load = total_load_power(u, load_state, load_params)

    # Solve DAE for current (power -> current coupling)
    I, V = solve_current_for_power(y_batt, P_load, battery_params,
                                   load_params.eta_conv)

    # If power demand is too high, return large derivatives to trigger shutdown
    if I is None or V is None:
        return np.zeros(9)

    # Battery ODE
    dy_batt = battery_ode(t, y_batt, I, battery_params, T_env)

    # Load ODE
    dy_load = load_ode(t, y_load, u_func, load_params)

    return np.concatenate([dy_batt, dy_load])


def depletion_event(t: float, y: np.ndarray,
                   battery_params: BatteryParameters,
                   load_params: LoadParameters,
                   u_func: Callable[[float], ControlInput],
                   T_amb: float = 298.15) -> float:
    """
    Event function for depletion detection.

    Returns value that crosses zero when depletion occurs.
    solve_ivp will detect the root and stop integration.

    Parameters
    ----------
    t, y : State
    battery_params, load_params, u_func, T_amb : Model parameters

    Returns
    -------
    float
        Distance to depletion (positive = OK, negative/zero = depleted)
    """
    y_batt = y[0:6]
    z, v1, v2, Qa, Qb, T = y_batt

    # Get current
    u = u_func(t)
    T_env = u.T_amb if hasattr(u, 'T_amb') else T_amb
    load_state = LoadState(x_tail=y[6], x_bg=y[7], a_gps=y[8])
    P_load = total_load_power(u, load_state, load_params)
    I, V = solve_current_for_power(y_batt, P_load, battery_params,
                                   load_params.eta_conv)

    if I is None:
        return -1.0  # Power demand too high

    # Check depletion conditions
    # Return positive margin if OK, negative if depleted

    # SOC margin
    soc_margin = z - battery_params.z_min

    # Voltage margin
    R0_T = battery_params.get_R0(T)
    V_oc = U_oc(z, T)
    V_term = V_oc - I * R0_T - v1 - v2
    voltage_margin = V_term - battery_params.V_cut

    # Available well margin: use total charge (Qa + Qb)
    # The KiBaM model allows Qa to go negative while Qb still has charge
    Q_total = Qa + Qb
    z_min_charge = battery_params.z_min * battery_params.Q_nom  # Minimum charge in Ah
    well_margin = Q_total - z_min_charge

    # Return the smallest margin (first to hit zero triggers event)
    return min(soc_margin, voltage_margin, well_margin)


# Configure event to trigger when crossing zero from positive to negative
depletion_event.terminal = True
depletion_event.direction = -1


def simulate_tte(
    initial_SOC: float,
    u_func: Callable[[float], ControlInput],
    battery_params: Optional[BatteryParameters] = None,
    load_params: Optional[LoadParameters] = None,
    T_amb: float = 298.15,
    t_max: float = 86400,  # 24 hours
    dt_eval: float = 60.0,  # 1 minute output
) -> SimulationResult:
    """
    Simulate Time-to-Empty (TTE) for a given scenario.

    Parameters
    ----------
    initial_SOC : float
        Initial state of charge [0, 1]
    u_func : callable
        Control input function u(t)
    battery_params : BatteryParameters, optional
        Battery parameters (default: typical smartphone)
    load_params : LoadParameters, optional
        Load parameters (default: typical smartphone)
    T_amb : float
        Ambient temperature [K]
    t_max : float
        Maximum simulation time [s]
    dt_eval : float
        Output time step [s]

    Returns
    -------
    SimulationResult
        Simulation results including TTE
    """
    # Default parameters
    if battery_params is None:
        battery_params = BatteryParameters()
    if load_params is None:
        load_params = LoadParameters()

    # Initialize states
    initial_u = u_func(0)
    T0 = initial_u.T_amb if hasattr(initial_u, 'T_amb') else T_amb
    batt_state = BatteryState(z=initial_SOC, T=T0)
    # Initialize wells with correct total charge based on initial_SOC
    Q_total = initial_SOC * battery_params.Q_nom
    batt_state.Qa = Q_total * battery_params.c
    batt_state.Qb = Q_total * (1 - battery_params.c)
    load_state = LoadState()

    # Combined initial state
    y0 = np.concatenate([batt_state.to_array(), load_state.to_array()])

    # Time points for output
    t_eval = np.arange(0, t_max, dt_eval)

    # Run simulation
    sol = solve_ivp(
        fun=lambda t, y: combined_ode(t, y, battery_params, load_params,
                                     u_func, T_amb),
        t_span=(0, t_max),
        y0=y0,
        t_eval=t_eval,
        events=lambda t, y: depletion_event(t, y, battery_params,
                                           load_params, u_func, T_amb),
        dense_output=False,
        rtol=1e-5,
        atol=1e-7,
        max_step=10.0,  # Smaller max step for better event detection
    )

    # Extract results
    t = sol.t
    y = sol.y

    # Parse states
    SOC = y[0, :]
    v1 = y[1, :]
    v2 = y[2, :]
    Qa = y[3, :]
    Qb = y[4, :]
    T = y[5, :]
    x_tail = y[6, :]
    x_bg = y[7, :]
    a_gps = y[8, :]

    # Calculate voltage and current at each point
    n = len(t)
    voltage = np.zeros(n)
    current = np.zeros(n)
    P_total = np.zeros(n)
    P_components = {
        'base': np.zeros(n),
        'screen': np.zeros(n),
        'cpu': np.zeros(n),
        'network': np.zeros(n),
        'gps': np.zeros(n),
        'background': np.zeros(n),
    }

    for i in range(n):
        y_batt = y[0:6, i]
        u = u_func(t[i])
        ls = LoadState(x_tail=x_tail[i], x_bg=x_bg[i], a_gps=a_gps[i])

        # Power
        P_total[i] = total_load_power(u, ls, load_params)
        from ..models.load import power_breakdown
        pb = power_breakdown(u, ls, load_params)
        for key in P_components:
            P_components[key][i] = pb[key]

        # Current and voltage
        I, V = solve_current_for_power(y_batt, P_total[i], battery_params,
                                      load_params.eta_conv)
        if I is None or V is None:
            z_i, v1_i, v2_i, _, _, T_i = y_batt
            U_prime = U_oc(z_i, T_i) - v1_i - v2_i
            R0_T = battery_params.get_R0(T_i)
            if U_prime <= 0 or R0_T <= 0:
                I, V = 0.0, 0.0
            else:
                I = U_prime / (2 * R0_T)
                V = U_prime - I * R0_T
        current[i] = I
        voltage[i] = V

    # Determine TTE and depletion reason
    if sol.status == 1:  # Event triggered
        TTE = sol.t_events[0][0]
        final_y = sol.y[:, -1]

        # Check what caused depletion
        z_final = final_y[0]
        v1_final = final_y[1]
        v2_final = final_y[2]
        Qa_final = final_y[3]
        T_final = final_y[5]

        # Recompute voltage at final state
        R0_T = battery_params.get_R0(T_final)
        V_final = U_oc(z_final, T_final) - current[-1]*R0_T - v1_final - v2_final

        if z_final <= battery_params.z_min * 1.01:
            reason = "SOC depleted"
        elif V_final <= battery_params.V_cut * 1.01:
            reason = "Voltage cutoff"
        elif Qa_final <= 0:
            reason = "Available well depleted (recovery needed)"
        else:
            reason = "Unknown"
    else:
        TTE = t_max
        reason = "Maximum time reached (not depleted)"

    result = SimulationResult(
        t=t,
        SOC=SOC,
        voltage=voltage,
        temperature=T,
        x_tail=x_tail,
        a_gps=a_gps,
        P_total=P_total,
        P_components=P_components,
        current=current,
        TTE=TTE,
        depletion_reason=reason,
        final_SOC=SOC[-1],
        final_voltage=voltage[-1],
    )

    return result


def simulate_batch(
    initial_SOCs: list[float],
    scenarios: dict[str, Callable[[float], ControlInput]],
    battery_params: Optional[BatteryParameters] = None,
    load_params: Optional[LoadParameters] = None,
) -> dict[str, dict[str, SimulationResult]]:
    """
    Simulate multiple scenarios with multiple initial SOCs.

    Parameters
    ----------
    initial_SOCs : list of float
        Initial SOC values to test
    scenarios : dict
        Dictionary of {scenario_name: u_func}
    battery_params : BatteryParameters, optional
    load_params : LoadParameters, optional

    Returns
    -------
    dict
        Nested dict: {scenario_name: {SOC: SimulationResult}}
    """
    results = {}

    for scenario_name, u_func in scenarios.items():
        results[scenario_name] = {}
        for soc in initial_SOCs:
            result = simulate_tte(
                initial_SOC=soc,
                u_func=u_func,
                battery_params=battery_params,
                load_params=load_params,
            )
            results[scenario_name][f"SOC={soc:.0%}"] = result
            print(f"{scenario_name}, SOC={soc:.0%}: TTE={result.TTE/3600:.2f}h "
                  f"({result.depletion_reason})")

    return results


if __name__ == "__main__":
    # Test solver with simple scenario
    print("Testing E4TB-DT Solver")
    print("=" * 50)

    # Create a simple scenario: 30 min screen on, then idle
    segments = [
        (0, 1800, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3}),  # 30 min light use
        (1800, 3600, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05}),  # 30 min idle
    ]
    u_func = PiecewiseControl(segments)

    # Run simulation
    result = simulate_tte(
        initial_SOC=0.8,
        u_func=u_func,
        t_max=3600,
        dt_eval=60,
    )

    print(f"\nSimulation Results:")
    print(f"  TTE: {result.TTE/3600:.2f} hours")
    print(f"  Final SOC: {result.final_SOC:.1%}")
    print(f"  Final Voltage: {result.final_voltage:.2f} V")
    print(f"  Depletion reason: {result.depletion_reason}")
    print(f"  Average power: {np.mean(result.P_total):.2f} W")
