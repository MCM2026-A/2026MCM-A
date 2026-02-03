"""
E⁴TB-DT: Event-driven + Electro-thermal + Tail-aware + Recovery-aware Battery Digital Twin

This module implements the complete E4TB-DT model with version support (V0-V3)
for structural sensitivity analysis and ablation studies.
"""

import numpy as np
from scipy.integrate import solve_ivp
from dataclasses import dataclass
from typing import Optional, Callable, Literal

from .battery import (
    BatteryParameters, BatteryState, U_oc,
    solve_current_for_power, is_depleted
)
from ..models.load import (
    LoadParameters, LoadState, ControlInput,
    total_load_power, load_ode
)
from ..simulation.solver import SimulationResult


# ============================================================================
# Model Versions
# ============================================================================

ModelVersion = Literal['V0', 'V1', 'V2', 'V3']

VERSION_DESCRIPTIONS = {
    'V0': 'Pure energy bucket (SOC only)',
    'V1': 'V0 + Thevenin 2RC (voltage constraint)',
    'V2': 'V1 + Thermal model (temperature effects)',
    'V3': 'V2 + Tail effect + KiBaM recovery (full model)',
}

VERSION_STATE_DIM = {
    'V0': 1,   # [z]
    'V1': 3,   # [z, v1, v2]
    'V2': 4,   # [z, v1, v2, T]
    'V3': 9,   # [z, v1, v2, Qa, Qb, T, x_tail, x_bg, a_gps]
}


# ============================================================================
# E4TB-DT Model
# ============================================================================

class E4TBModel:
    """
    E⁴TB-DT: Event-driven + Electro-thermal + Tail-aware + Recovery-aware
    Battery Digital Twin

    Supports multiple model versions for structural sensitivity analysis:
    - V0: Pure energy bucket (baseline)
    - V1: V0 + Thevenin 2RC
    - V2: V1 + Thermal model
    - V3: V2 + Tail + KiBaM (full innovation)
    """

    def __init__(self,
                 version: ModelVersion = 'V3',
                 battery_params: Optional[BatteryParameters] = None,
                 load_params: Optional[LoadParameters] = None):
        """
        Initialize E4TB-DT model.

        Parameters
        ----------
        version : ModelVersion
            Model version ('V0', 'V1', 'V2', 'V3')
        battery_params : BatteryParameters, optional
            Battery parameters (default: typical smartphone)
        load_params : LoadParameters, optional
            Load parameters (default: typical smartphone)
        """
        self.version = version
        self.battery_params = battery_params or BatteryParameters()
        self.load_params = load_params or LoadParameters()

    @property
    def state_dim(self) -> int:
        """Get state dimension for current version."""
        return VERSION_STATE_DIM[self.version]

    def get_features(self) -> dict[str, bool]:
        """Get feature set for current version."""
        return {
            'soc': True,
            'thevenin_2rc': self.version in ['V1', 'V2', 'V3'],
            'thermal': self.version in ['V2', 'V3'],
            'tail': self.version == 'V3',
            'kibam': self.version == 'V3',
        }

    def _build_ode(self, version: ModelVersion):
        """Get ODE function for specified version."""
        bp = self.battery_params
        lp = self.load_params

        if version == 'V0':
            # Pure energy bucket: dz/dt = -I/Q_eff
            def ode_v0(t, y, u_func, T_amb):
                z = y[0]
                u = u_func(t)
                T_env = u.T_amb if hasattr(u, 'T_amb') else T_amb

                # Simple current from power (no voltage constraint)
                P_load = total_load_power(u, LoadState(), lp)
                I = (P_load / lp.eta_conv) / 3.7  # Assume constant voltage

                dz_dt = -I / (bp.Q_eff * 3600)
                return np.array([dz_dt])
            return ode_v0

        elif version == 'V1':
            # V0 + Thevenin 2RC
            def ode_v1(t, y, u_func, T_amb):
                z, v1, v2 = y
                u = u_func(t)
                T_env = u.T_amb if hasattr(u, 'T_amb') else T_amb

                P_load = total_load_power(u, LoadState(), lp)
                I, _ = solve_current_for_power(
                    np.array([z, v1, v2, 0, 0, T_env]),
                    P_load, bp, lp.eta_conv
                )
                if I is None:
                    I = (P_load / lp.eta_conv) / 3.7

                dz_dt = -bp.eta_d * I / (bp.Q_eff * 3600)
                dv1_dt = -v1 / (bp.R1 * bp.C1) + I / bp.C1
                dv2_dt = -v2 / (bp.R2 * bp.C2) + I / bp.C2

                return np.array([dz_dt, dv1_dt, dv2_dt])
            return ode_v1

        elif version == 'V2':
            # V1 + Thermal
            def ode_v2(t, y, u_func, T_amb):
                z, v1, v2, T = y
                u = u_func(t)
                T_env = u.T_amb if hasattr(u, 'T_amb') else T_amb

                P_load = total_load_power(u, LoadState(), lp)
                I, _ = solve_current_for_power(
                    np.array([z, v1, v2, 0, 0, T]),
                    P_load, bp, lp.eta_conv
                )
                if I is None:
                    I = (P_load / lp.eta_conv) / 3.7

                dz_dt = -bp.eta_d * I / (bp.Q_eff * 3600)
                dv1_dt = -v1 / (bp.R1 * bp.C1) + I / bp.C1
                dv2_dt = -v2 / (bp.R2 * bp.C2) + I / bp.C2

                # Thermal model
                R_total = bp.get_R0(T) + bp.R1 + bp.R2
                Q_gen = (I**2) * R_total * bp.R_loss_coeff
                Q_diss = (T - T_env) / bp.R_th
                dT_dt = (Q_gen - Q_diss) / bp.C_th

                return np.array([dz_dt, dv1_dt, dv2_dt, dT_dt])
            return ode_v2

        elif version == 'V3':
            # Full model: V2 + Tail + KiBaM
            def ode_v3(t, y, u_func, T_amb):
                z, v1, v2, Qa, Qb, T, x_tail, x_bg, a_gps = y

                u = u_func(t)
                T_env = u.T_amb if hasattr(u, 'T_amb') else T_amb

                # First, calculate raw power demand
                load_state_raw = LoadState(x_tail=x_tail, x_bg=x_bg, a_gps=a_gps)
                P_load_raw = total_load_power(u, load_state_raw, lp)

                # Solve DAE for current
                I, V = solve_current_for_power(
                    np.array([z, v1, v2, Qa, Qb, T]),
                    P_load_raw, bp, lp.eta_conv
                )

                # If power demand is too high, use fallback
                if I is None:
                    I = (P_load_raw / lp.eta_conv) / 3.7

                # Calculate terminal voltage
                R0_T = bp.get_R0(T)
                V_oc = U_oc(z, T)
                V_term = V_oc - I * R0_T - v1 - v2

                # Voltage-aware power management (DVFS)
                # When voltage approaches V_cut, reduce power to extend battery life
                # This simulates real phone behavior: dim screen, throttle CPU, etc.
                V_margin = V_term - bp.V_cut

                # Define power reduction zones:
                # - V_margin > 0.2V: full power (factor = 1.0)
                # - 0.05V < V_margin <= 0.2V: gradual reduction (factor: 0.3 to 1.0)
                # - 0V < V_margin <= 0.05V: aggressive reduction (factor: 0.1 to 0.3)
                # - V_margin <= 0V: minimal power (factor = 0.1)

                if V_margin > 0.2:
                    power_factor = 1.0
                elif V_margin > 0.05:
                    # Linear ramp from 1.0 to 0.3
                    power_factor = 0.3 + 0.7 * (V_margin - 0.05) / 0.15
                elif V_margin > 0:
                    # Linear ramp from 0.3 to 0.1
                    power_factor = 0.1 + 0.2 * (V_margin) / 0.05
                else:
                    # Minimal power - phone is in deep discharge mode
                    power_factor = 0.1

                # Apply power reduction to control inputs
                u_adjusted = ControlInput(
                    u_scr=u.u_scr,
                    b=u.b * power_factor,      # Dim screen
                    u_cpu=u.u_cpu * power_factor, # Throttle CPU
                    r=u.r * power_factor,         # Reduce network
                    s=u.s,
                    g=u.g * power_factor          # Reduce GPS if on
                )

                # Recalculate power with adjusted inputs
                load_state = LoadState(x_tail=x_tail, x_bg=x_bg, a_gps=a_gps)
                P_load = total_load_power(u_adjusted, load_state, lp)

                # Recalculate current with reduced power
                I, V = solve_current_for_power(
                    np.array([z, v1, v2, Qa, Qb, T]),
                    P_load, bp, lp.eta_conv
                )

                if I is None:
                    I = (P_load / lp.eta_conv) / 3.7

                # Check voltage again with reduced power
                V_term = V_oc - I * R0_T - v1 - v2

                # If still below cutoff even with minimal power, stop
                if V_term < bp.V_cut - 0.05:  # 50mV hysteresis
                    return np.zeros(9)

                # Battery dynamics
                # KiBaM - compute exchange flux first
                # Handle negative Qa/ Qb for proper KiBaM behavior
                h_a = max(Qa, 0) / bp.c
                h_b = max(Qb, 0) / (1 - bp.c)
                phi = bp.k_kibam * (h_b - h_a)
                dQa_dt = -I / 3600 + phi
                dQb_dt = -phi

                # For V3: z should track (Qa + Qb) / Q_nom (not Coulomb counting)
                # This couples z with the KiBaM recovery effect
                # Note: dQa_dt and dQb_dt are in Ah/s, Q_nom is in Ah
                dz_dt = (dQa_dt + dQb_dt) / bp.Q_nom

                # Thevenin 2RC polarization
                dv1_dt = -v1 / (bp.R1 * bp.C1) + I / bp.C1
                dv2_dt = -v2 / (bp.R2 * bp.C2) + I / bp.C2

                # Thermal
                R_total = R0_T + bp.R1 + bp.R2
                Q_gen = (I**2) * R_total * bp.R_loss_coeff
                Q_diss = (T - T_env) / bp.R_th
                dT_dt = (Q_gen - Q_diss) / bp.C_th

                # Tail state (use original r for tail dynamics, not reduced)
                dx_tail = -x_tail / lp.tau_tail + lp.kappa_tail * u.r

                # Background state
                dx_bg = -x_bg / lp.tau_bg

                # GPS state
                da_gps = (u.g - a_gps) / lp.tau_gps

                return np.array([dz_dt, dv1_dt, dv2_dt, dQa_dt, dQb_dt,
                               dT_dt, dx_tail, dx_bg, da_gps])
            return ode_v3

    def _get_depletion_event(self, version: ModelVersion):
        """Get event function for depletion detection."""
        bp = self.battery_params
        lp = self.load_params

        def event(t, y, u_func, T_amb):
            if version == 'V0':
                z = y[0]
                return z - bp.z_min
            elif version == 'V1':
                z, v1, v2 = y
                u = u_func(t)
                T_env = u.T_amb if hasattr(u, 'T_amb') else T_amb
                # Check SOC
                soc_margin = z - bp.z_min
                # Check voltage (use power-coupled current)
                P_load = total_load_power(u, LoadState(), lp)
                I, _ = solve_current_for_power(
                    np.array([z, v1, v2, 0, 0, T_env]),
                    P_load, bp, lp.eta_conv
                )
                if I is None:
                    return -1.0
                V_oc = U_oc(z, T_env)
                V_term = V_oc - I * bp.get_R0(T_env) - v1 - v2
                volt_margin = V_term - bp.V_cut
                return min(soc_margin, volt_margin)
            elif version == 'V2':
                z, v1, v2, T = y
                u = u_func(t)
                T_env = u.T_amb if hasattr(u, 'T_amb') else T_amb
                soc_margin = z - bp.z_min
                P_load = total_load_power(u, LoadState(), lp)
                I, _ = solve_current_for_power(
                    np.array([z, v1, v2, 0, 0, T]),
                    P_load, bp, lp.eta_conv
                )
                if I is None:
                    return -1.0
                R0_T = bp.get_R0(T)
                V_oc = U_oc(z, T)
                V_term = V_oc - I * R0_T - v1 - v2
                volt_margin = V_term - bp.V_cut
                return min(soc_margin, volt_margin)
            else:  # V3
                z, v1, v2, Qa, Qb, T, x_tail, x_bg, a_gps = y
                u = u_func(t)
                load_state = LoadState(x_tail=x_tail, a_gps=a_gps)
                P_load = total_load_power(u, load_state, lp)

                # Get current
                I, _ = solve_current_for_power(
                    np.array([z, v1, v2, Qa, Qb, T]),
                    P_load, bp, lp.eta_conv
                )
                if I is None:
                    return -1.0

                # Check voltage cutoff (primary for V3 with DVFS)
                R0_T = bp.get_R0(T)
                V_oc = U_oc(z, T)
                V_term = V_oc - I * R0_T - v1 - v2

                # Also check SOC
                soc_margin = z - bp.z_min

                # Return the smaller margin (first to hit zero triggers)
                return min(soc_margin, V_term - bp.V_cut)

        event.terminal = True
        event.direction = -1
        return event

    def simulate(self,
                 u_func: Callable[[float], ControlInput],
                 initial_SOC: float = 1.0,
                 T_amb: float = 298.15,
                 t_max: float = 86400,
                 dt_eval: float = 60.0) -> SimulationResult:
        """
        Run simulation for a given scenario.

        Parameters
        ----------
        u_func : callable
            Control input function u(t)
        initial_SOC : float
            Initial state of charge [0, 1]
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
        bp = self.battery_params
        lp = self.load_params

        # Initialize state based on version
        if self.version == 'V0':
            y0 = np.array([initial_SOC])
        elif self.version == 'V1':
            y0 = np.array([initial_SOC, 0.0, 0.0])
        elif self.version == 'V2':
            y0 = np.array([initial_SOC, 0.0, 0.0, T_amb])
        else:  # V3
            # Initialize wells with correct total charge based on initial_SOC
            Q_total = initial_SOC * bp.Q_nom
            Qa0 = Q_total * bp.c
            Qb0 = Q_total * (1 - bp.c)

            y0 = np.array([
                initial_SOC,  # z
                0.0,          # v1
                0.0,          # v2
                Qa0,          # Qa
                Qb0,          # Qb
                T_amb,        # T
                0.0,          # x_tail
                0.0,          # x_bg
                0.0,          # a_gps
            ])

        # Time points
        t_eval = np.arange(0, t_max, dt_eval)

        # Get ODE and event for current version
        ode_func = self._build_ode(self.version)
        event_func = self._get_depletion_event(self.version)

        # Create event wrapper with proper attributes
        def event_wrapper(t, y):
            return event_func(t, y, u_func, T_amb)
        event_wrapper.terminal = event_func.terminal
        event_wrapper.direction = event_func.direction

        # Run simulation
        sol = solve_ivp(
            fun=lambda t, y: ode_func(t, y, u_func, T_amb),
            t_span=(0, t_max),
            y0=y0,
            t_eval=t_eval,
            events=event_wrapper,
            dense_output=False,
            rtol=1e-5,
            atol=1e-7,
            max_step=10.0,  # Smaller max step for better event detection
        )

        # Parse results
        t = sol.t
        y = sol.y

        # Extract based on version
        if self.version == 'V0':
            SOC = y[0, :]
            voltage = np.full_like(SOC, 3.7)  # Assume constant
            temperature = np.full_like(SOC, T_amb)
            x_tail = np.zeros_like(SOC)
            a_gps = np.zeros_like(SOC)
        elif self.version == 'V1':
            SOC = y[0, :]
            v1 = y[1, :]
            v2 = y[2, :]
            voltage = np.zeros_like(SOC)
            temperature = np.full_like(SOC, T_amb)
            x_tail = np.zeros_like(SOC)
            a_gps = np.zeros_like(SOC)
        elif self.version == 'V2':
            SOC = y[0, :]
            v1 = y[1, :]
            v2 = y[2, :]
            T = y[3, :]
            voltage = np.zeros_like(SOC)
            temperature = T
            x_tail = np.zeros_like(SOC)
            a_gps = np.zeros_like(SOC)
        else:  # V3
            SOC = y[0, :]
            v1 = y[1, :]
            v2 = y[2, :]
            Qa = y[3, :]
            Qb = y[4, :]
            T = y[5, :]
            x_tail = y[6, :]
            x_bg = y[7, :]
            a_gps = y[8, :]

            voltage = np.zeros_like(SOC)  # Initialize voltage
            temperature = T

        # Calculate power
        n = len(t)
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
            u = u_func(t[i])
            ls = LoadState(
                x_tail=x_tail[i] if self.version == 'V3' else 0,
                x_bg=y[7, i] if self.version == 'V3' else 0,
                a_gps=a_gps[i] if self.version == 'V3' else 0
            )
            P_total[i] = total_load_power(u, ls, lp)
            from ..models.load import power_breakdown
            pb = power_breakdown(u, ls, lp)
            for key in P_components:
                P_components[key][i] = pb[key]

        # Current and voltage (consistent power coupling)
        current = np.zeros(n)
        if self.version in ['V1', 'V2', 'V3']:
            for i in range(n):
                if self.version == 'V1':
                    T_i = T_amb
                    y_batt = np.array([SOC[i], v1[i], v2[i], 0, 0, T_i])
                elif self.version == 'V2':
                    T_i = T[i]
                    y_batt = np.array([SOC[i], v1[i], v2[i], 0, 0, T_i])
                else:
                    y_batt = np.array([SOC[i], v1[i], v2[i], Qa[i], Qb[i], T[i]])

                I, V = solve_current_for_power(y_batt, P_total[i], bp, lp.eta_conv)
                if I is None or V is None:
                    U_prime = U_oc(SOC[i], y_batt[5]) - v1[i] - v2[i]
                    R0_T = bp.get_R0(y_batt[5])
                    if U_prime <= 0 or R0_T <= 0:
                        I, V = 0.0, 0.0
                    else:
                        I = U_prime / (2 * R0_T)
                        V = U_prime - I * R0_T
                current[i] = I
                voltage[i] = V
        else:
            current = (P_total / lp.eta_conv) / 3.7
            voltage = np.full_like(current, 3.7)

        # Determine TTE
        if sol.status == 1:
            TTE = sol.t_events[0][0]
            reason = "Depleted"
        else:
            TTE = t_max
            reason = "Maximum time reached"

        result = SimulationResult(
            t=t,
            SOC=SOC,
            voltage=voltage,
            temperature=temperature,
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


def compare_versions(u_func: Callable[[float], ControlInput],
                     initial_SOC: float = 0.8,
                     T_amb: float = 298.15,
                     t_max: float = 7200) -> dict[ModelVersion, SimulationResult]:
    """
    Compare all model versions on the same scenario.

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
        Dictionary of {version: SimulationResult}
    """
    results = {}

    for version in ['V0', 'V1', 'V2', 'V3']:
        model = E4TBModel(version=version)
        result = model.simulate(u_func, initial_SOC, T_amb, t_max)
        results[version] = result
        print(f"{version}: TTE = {result.TTE/3600:.2f}h, "
              f"Final SOC = {result.final_SOC:.1%}")

    return results


def ablation_study(u_func: Callable[[float], ControlInput],
                   initial_SOC: float = 0.8,
                   t_max: float = 3600) -> dict[str, SimulationResult]:
    """
    Perform ablation study on V3 model.

    Tests:
    - Full V3 (with tail and KiBaM)
    - V3 without tail
    - V3 without KiBaM

    Parameters
    ----------
    u_func : callable
        Control input function
    initial_SOC : float
        Initial SOC
    t_max : float
        Maximum simulation time

    Returns
    -------
    dict
        Dictionary of {configuration: SimulationResult}
    """
    results = {}

    # Full V3
    model_full = E4TBModel(version='V3')
    results['Full V3'] = model_full.simulate(u_func, initial_SOC, 298.15, t_max)

    # V3 without tail (set tau_tail very small)
    lp_no_tail = LoadParameters(tau_tail=0.1)
    model_no_tail = E4TBModel(version='V3', load_params=lp_no_tail)
    results['No Tail'] = model_no_tail.simulate(u_func, initial_SOC, 298.15, t_max)

    # V3 without KiBaM (set k_kibam very small)
    bp_no_kibam = BatteryParameters(k_kibam=1e-6)
    model_no_kibam = E4TBModel(version='V3', battery_params=bp_no_kibam)
    results['No KiBaM'] = model_no_kibam.simulate(u_func, initial_SOC, 298.15, t_max)

    # Print comparison
    print("\nAblation Study Results:")
    for name, result in results.items():
        print(f"  {name}: TTE = {result.TTE/3600:.2f}h")

    return results


if __name__ == "__main__":
    # Test E4TB-DT model
    from ..models.load import PiecewiseControl

    print("Testing E4TB-DT Model")
    print("=" * 50)

    # Create a simple scenario
    segments = [
        (0, 1800, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3, 'r': 0.2}),
        (1800, 3600, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0}),
    ]
    u_func = PiecewiseControl(segments)

    # Compare versions
    print("\nVersion Comparison:")
    results = compare_versions(u_func, initial_SOC=0.8, t_max=3600)

    # Ablation study
    print("\nAblation Study:")
    ablation = ablation_study(u_func, initial_SOC=0.8, t_max=3600)
