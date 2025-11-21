"""
Simulation package for latency-aware edge orchestration.

Modules:
    config: Scenario configuration schemas.
    entities: Runtime dataclasses for nodes and workloads.
    workload: Workload generation helpers.
    simulator: EdgeSimulator combining network + workload dynamics.
"""

from .config import ScenarioConfig, load_default_scenario
from .simulator import EdgeSimulator

__all__ = ["ScenarioConfig", "EdgeSimulator", "load_default_scenario"]

