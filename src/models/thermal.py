"""
Thermal Model Utilities

Provides a lightweight thermal ODE for the battery core temperature.
"""

from __future__ import annotations

from .battery import BatteryParameters


def thermal_ode(T: float, I: float, T_amb: float, params: BatteryParameters) -> float:
    """
    Compute dT/dt for a lumped thermal model.

    dT/dt = (I^2 * R_loss) / C_th - (T - T_amb) / (R_th * C_th)
    where R_loss = (R0 + R1 + R2) * R_loss_coeff
    """
    R_total = params.get_R0(T) + params.R1 + params.R2
    Q_gen = (I ** 2) * R_total * params.R_loss_coeff
    Q_diss = (T - T_amb) / params.R_th
    return (Q_gen - Q_diss) / params.C_th
