"""Runtime dataclasses used by the simulator."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict


@dataclass
class NodeState:
    name: str
    role: str
    compute_capacity: float
    base_latency_ms: float
    energy_cost: float
    migration_penalty_ms: float = 5.0
    utilization: float = 0.0
    queue_depth: float = 0.0

    def available_capacity(self) -> float:
        return max(self.compute_capacity - self.utilization, 0.0)


@dataclass
class WorkloadClass:
    name: str
    sla_ms: float
    penalty_weight: float


@dataclass
class WorkloadInstance:
    workload_id: str
    user_id: str
    cls: WorkloadClass
    compute_required: float
    remaining_compute: float
    packet_size_kb: float
    migration_state_mb: float
    ingress_node: str
    age_steps: int = 0
    assigned_node: str | None = None
    cumulative_latency_ms: float = 0.0
    sla_violations: int = 0

    def tick(self) -> None:
        self.age_steps += 1


@dataclass
class SimulationMetrics:
    step: int
    per_class_latency: Dict[str, float] = field(default_factory=dict)
    per_class_violations: Dict[str, float] = field(default_factory=dict)
    fairness: float = 1.0
    energy_proxy: float = 0.0
    migration_cost_ms: float = 0.0
    total_reward: float = 0.0

