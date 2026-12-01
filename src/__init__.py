"""منطق محاكاة انتشار الوباء على الشبكات الاجتماعية."""

from .agent import Agent, HealthState
from .network import NetworkGenerator, NetworkType, NetworkStats
from .epidemic import EpidemicSimulation, SimulationConfig, SimulationResult
from .experiments import ExperimentRunner, ExperimentResult
from .metrics import EpidemicMetrics, compute_metrics

__all__ = [
    "Agent",
    "HealthState",
    "NetworkGenerator",
    "NetworkType",
    "NetworkStats",
    "EpidemicSimulation",
    "SimulationConfig",
    "SimulationResult",
    "ExperimentRunner",
    "ExperimentResult",
    "EpidemicMetrics",
    "compute_metrics",
]
