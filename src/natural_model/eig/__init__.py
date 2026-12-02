"""Task-Targeted Bayesian Expected Information Gain & Active Sensing (NGI Principle 5)."""

from natural_model.eig.sensor_planner import compute_target_eig, select_sensors_celf

__all__ = [
    "compute_target_eig",
    "select_sensors_celf",
]
