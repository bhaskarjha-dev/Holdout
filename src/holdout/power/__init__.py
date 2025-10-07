"""Real-noise Monte Carlo power, false-alarm, and MDE simulation engine."""

from holdout.power.simulator import (
    NoiseProfile,
    PowerCellResult,
    PowerStudyResult,
    build_mde_table,
    noise_profile_from_calibration,
    run_power_simulation,
)

__all__ = [
    "NoiseProfile",
    "PowerCellResult",
    "PowerStudyResult",
    "build_mde_table",
    "noise_profile_from_calibration",
    "run_power_simulation",
]
