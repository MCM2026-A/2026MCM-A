"""
Usage Scenarios for E4TB-DT

This module defines the 6 required + 2 extended scenarios:
- S1: Light daily usage
- S2: Video streaming (LTE)
- S3: Gaming
- S4: Navigation
- S5: Weak signal commute
- S6: Cold outdoor
- S7: High-frequency small traffic (tail ablation)
- S8: Aged battery
"""

import numpy as np
from ..models.load import PiecewiseControl


# ============================================================================
# Scenario Parameters (24-hour profiles)
# ============================================================================

def scenario_S1_light_daily() -> PiecewiseControl:
    """
    S1: Light Daily Usage

    Characteristics: Intermittent screen + WiFi + small messages
    Key effect: Tail energy from frequent small network requests
    """
    segments = [
        # 0-0.5h: Morning browsing (screen intermittent, WiFi, small packets)
        (0, 600, {'u_scr': 1, 'b': 0.4, 'u_cpu': 0.2, 'r': 0.1, 's': 1.0}),
        (600, 900, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 1.0}),
        (900, 1500, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3, 'r': 0.15, 's': 1.0}),
        (1500, 1800, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 1.0}),

        # 0.5-2h: Social media (more frequent small packets)
        (1800, 3600, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3, 'r': 0.2, 's': 1.0}),
        (3600, 4200, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 1.0}),
        (4200, 5400, {'u_scr': 1, 'b': 0.6, 'u_cpu': 0.35, 'r': 0.2, 's': 1.0}),
        (5400, 7200, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 1.0}),

        # 2-4h: Mostly idle with occasional checks
        (7200, 14400, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 1.0}),
    ]
    return PiecewiseControl(segments)


def scenario_S2_video_stream() -> PiecewiseControl:
    """
    S2: Video Streaming (LTE)

    Characteristics: Screen always on + high brightness + continuous network
    Key effect: Constant power draw -> voltage drops faster at low SOC
    """
    segments = [
        # 0-2h: Continuous video streaming
        (0, 7200, {'u_scr': 1, 'b': 0.8, 'u_cpu': 0.6, 'r': 0.8, 's': 0.8}),
        # LTE active streaming
    ]
    return PiecewiseControl(segments)


def scenario_S3_gaming() -> PiecewiseControl:
    """
    S3: Gaming

    Characteristics: High CPU/GPU + screen on + temperature rise
    Key effect: Electro-thermal coupling, high power
    """
    segments = [
        # 0-1.5h: Intense gaming
        (0, 5400, {
            'u_scr': 1,
            'b': 1.0,           # Max brightness
            'u_cpu': 0.9,       # High CPU load
            'r': 0.3,           # Some network traffic
            's': 1.0,
            'T_amb': 298.15     # Starts at 25°C
        }),
    ]
    return PiecewiseControl(segments)


def scenario_S4_navigation() -> PiecewiseControl:
    """
    S4: Navigation

    Characteristics: GPS always on + screen on + LTE data
    Key effect: GPS + screen dominated power drain
    """
    segments = [
        # 0-2h: Continuous navigation
        (0, 7200, {
            'u_scr': 1,
            'b': 0.7,
            'u_cpu': 0.4,
            'r': 0.4,           # Map data
            's': 0.9,
            'g': 1.0,           # GPS on
        }),
    ]
    return PiecewiseControl(segments)


def scenario_S5_weak_signal() -> PiecewiseControl:
    """
    S5: Weak Signal Commute

    Characteristics: Signal strength periodically degrades
    Key effect: Weak signal amplifies power consumption (w(s) factor)
    """
    segments = [
        # 0-0.5h: Normal signal
        (0, 900, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3, 'r': 0.2, 's': 0.8}),
        (900, 1800, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 0.5}),

        # 0.5-1h: Weak signal (commute through poor coverage)
        (1800, 2700, {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3, 'r': 0.3, 's': 0.3}),
        (2700, 3600, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 0.2}),

        # 1-1.5h: Very weak signal
        (3600, 4500, {'u_scr': 1, 'b': 0.4, 'u_cpu': 0.25, 'r': 0.4, 's': 0.15}),
        (4500, 5400, {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 0.1}),
    ]
    return PiecewiseControl(segments)


def scenario_S6_cold_outdoor() -> PiecewiseControl:
    """
    S6: Cold Outdoor

    Characteristics: Low ambient temperature
    Key effect: R0 increases, Q_eff decreases -> earlier V_cut
    """
    segments = [
        # 0-1h: Outdoor activity in cold weather
        (0, 3600, {
            'u_scr': 1,
            'b': 0.6,
            'u_cpu': 0.4,
            'r': 0.3,
            's': 0.7,
            'T_amb': 268.15    # -5°C
        }),
    ]
    return PiecewiseControl(segments)


def scenario_S7_tail_comparison() -> tuple[PiecewiseControl, PiecewiseControl]:
    """
    S7: Tail Effect Ablation (High-frequency vs Batched)

    Returns two scenarios for comparison:
    - Original: High-frequency small requests
    - Optimized: Batched requests

    This demonstrates the benefit of tail-aware batching.
    """
    # Original: Request every 30 seconds
    total_time = 3000  # 50 minutes
    n_requests = 100
    request_duration = 5  # 5 seconds per request

    segments_original = []
    for i in range(n_requests):
        t_start = i * 30
        segments_original.append((
            t_start,
            t_start + request_duration,
            {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.2, 'r': 0.5, 's': 1.0}
        ))
        segments_original.append((
            t_start + request_duration,
            t_start + 30,
            {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 1.0}
        ))

    # Optimized: Batch into 10 large requests every 5 minutes
    segments_optimized = []
    batch_duration = 30  # 30 seconds per batch
    for i in range(10):
        t_start = i * 300
        segments_optimized.append((
            t_start,
            t_start + batch_duration,
            {'u_scr': 1, 'b': 0.5, 'u_cpu': 0.3, 'r': 0.8, 's': 1.0}
        ))
        segments_optimized.append((
            t_start + batch_duration,
            t_start + 300,
            {'u_scr': 0, 'b': 0, 'u_cpu': 0.05, 'r': 0, 's': 1.0}
        ))

    return PiecewiseControl(segments_original), PiecewiseControl(segments_optimized)


def scenario_S8_aged_battery(base_scenario='S1') -> PiecewiseControl:
    """
    S8: Aged Battery

    Same usage pattern as base scenario but with:
    - Q_eff = 0.8 * Q_nom
    - R0 = 1.5 * R0_nom

    This is handled by modifying battery parameters, not the control input.
    Returns the control input for the specified base scenario.
    """
    # Get the base scenario's control
    scenario_map = {
        'S1': scenario_S1_light_daily,
        'S2': scenario_S2_video_stream,
        'S3': scenario_S3_gaming,
        'S4': scenario_S4_navigation,
        'S5': scenario_S5_weak_signal,
        'S6': scenario_S6_cold_outdoor,
    }

    if base_scenario in scenario_map:
        return scenario_map[base_scenario]()
    else:
        return scenario_S1_light_daily()


# ============================================================================
# Scenario Registry
# ============================================================================

SCENARIOS = {
    'S1_light_daily': scenario_S1_light_daily,
    'S2_video_stream': scenario_S2_video_stream,
    'S3_gaming': scenario_S3_gaming,
    'S4_navigation': scenario_S4_navigation,
    'S5_weak_signal': scenario_S5_weak_signal,
    'S6_cold_outdoor': scenario_S6_cold_outdoor,
}

SCENARIO_DESCRIPTIONS = {
    'S1_light_daily': 'Intermittent screen + WiFi + small messages (tail effect)',
    'S2_video_stream': 'High brightness + continuous LTE throughput (voltage drop)',
    'S3_gaming': 'High CPU + temperature rise (electro-thermal)',
    'S4_navigation': 'GPS always on + screen on',
    'S5_weak_signal': 'Signal strength periodically degrades',
    'S6_cold_outdoor': 'Low ambient temperature (R0 increase, Q_eff decrease)',
    'S7_tail_comparison': 'High-frequency vs batched network requests (tail ablation)',
    'S8_aged_battery': 'Aged battery parameters (Q_eff↓, R0↑)',
}


def get_scenario(name: str):
    """Get a scenario function by name."""
    if name in SCENARIOS:
        return SCENARIOS[name]()
    elif name == 'S7_tail_comparison':
        return scenario_S7_tail_comparison()
    elif name == 'S8_aged_battery':
        return scenario_S8_aged_battery()
    else:
        raise ValueError(f"Unknown scenario: {name}")


def list_scenarios() -> dict[str, str]:
    """List all available scenarios with descriptions."""
    return SCENARIO_DESCRIPTIONS


if __name__ == "__main__":
    # Test scenarios
    print("E4TB-DT Scenarios")
    print("=" * 60)

    for name, desc in list_scenarios().items():
        print(f"\n{name}: {desc}")

        # Get scenario and test it
        if name == 'S7_tail_comparison':
            u_orig, u_opt = get_scenario(name)
            print(f"  Original: {len(u_orig.segments)} segments")
            print(f"  Optimized: {len(u_opt.segments)} segments")
        elif name == 'S8_aged_battery':
            u_func = get_scenario(name)
            print(f"  Base scenario: {len(u_func.segments)} segments")
            print(f"  (Apply aged battery params separately)")
        else:
            u_func = get_scenario(name)
            print(f"  Segments: {len(u_func.segments)}")

            # Show first segment
            if u_func.segments:
                t0, t1, params = u_func.segments[0]
                print(f"  First segment: {t0}-{t1}s, params={params}")
