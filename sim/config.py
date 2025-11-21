"""Scenario configuration schemas for the edge simulation."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List, Optional

from pydantic import BaseModel, Field, validator


class NodeConfig(BaseModel):
    name: str
    role: str = Field(description="radio|edge|cloud")
    compute_capacity: float = Field(gt=0, description="TFLOPS-equivalent")
    base_latency_ms: float = Field(ge=0)
    energy_cost: float = Field(default=1.0, ge=0)
    migration_penalty_ms: float = Field(default=5.0, ge=0)


class LinkConfig(BaseModel):
    src: str
    dst: str
    latency_ms: float = Field(ge=0)
    bandwidth_gbps: float = Field(gt=0)


class WorkloadClassConfig(BaseModel):
    name: str
    sla_ms: float = Field(gt=0)
    arrival_rate: float = Field(gt=0, description="Poisson arrivals per second")
    compute_mean: float = Field(gt=0, description="Mean TFLOPS required per task")
    compute_std: float = Field(gt=0)
    packet_size_kb: float = Field(gt=0)
    penalty_weight: float = Field(ge=0, default=1.0)
    migration_state_mb: float = Field(gt=0, default=5.0)


class ScenarioConfig(BaseModel):
    name: str = "urban_multi_user"
    time_step_s: float = 1.0
    max_steps: int = 900
    seed: int = 42
    nodes: List[NodeConfig]
    links: List[LinkConfig]
    workload_classes: List[WorkloadClassConfig]

    @validator("nodes", "links", "workload_classes")
    def non_empty(cls, value: List) -> List:
        if not value:
            raise ValueError("Configuration section cannot be empty")
        return value

    def node_map(self) -> Dict[str, NodeConfig]:
        return {n.name: n for n in self.nodes}

    def workloads(self) -> Dict[str, WorkloadClassConfig]:
        return {w.name: w for w in self.workload_classes}


def load_default_scenario(_: Optional[Path] = None) -> ScenarioConfig:
    """Return the baked-in scenario derived from docs/scenario.md."""

    nodes = [
        NodeConfig(
            name="gNB-1",
            role="radio",
            compute_capacity=5,
            base_latency_ms=3,
            energy_cost=0.5,
        ),
        NodeConfig(
            name="gNB-2",
            role="radio",
            compute_capacity=5,
            base_latency_ms=3.5,
            energy_cost=0.5,
        ),
        NodeConfig(
            name="gNB-3",
            role="radio",
            compute_capacity=5,
            base_latency_ms=4,
            energy_cost=0.5,
        ),
        NodeConfig(
            name="gNB-4",
            role="radio",
            compute_capacity=5,
            base_latency_ms=4,
            energy_cost=0.5,
        ),
        NodeConfig(
            name="Edge-North",
            role="edge",
            compute_capacity=120,
            base_latency_ms=6,
            energy_cost=1.0,
        ),
        NodeConfig(
            name="Edge-South",
            role="edge",
            compute_capacity=120,
            base_latency_ms=6.5,
            energy_cost=1.0,
        ),
        NodeConfig(
            name="Central-Cloud",
            role="cloud",
            compute_capacity=500,
            base_latency_ms=25,
            energy_cost=2.5,
        ),
    ]

    links = [
        LinkConfig(src=f"gNB-{i}", dst="Edge-North", latency_ms=5, bandwidth_gbps=20)
        for i in range(1, 3)
    ] + [
        LinkConfig(src=f"gNB-{i}", dst="Edge-South", latency_ms=5, bandwidth_gbps=20)
        for i in range(3, 5)
    ] + [
        LinkConfig(src="Edge-North", dst="Central-Cloud", latency_ms=25, bandwidth_gbps=40),
        LinkConfig(src="Edge-South", dst="Central-Cloud", latency_ms=25, bandwidth_gbps=40),
    ]

    workloads = [
        WorkloadClassConfig(
            name="AR",
            sla_ms=15,
            arrival_rate=0.8,
            compute_mean=6,
            compute_std=1.5,
            packet_size_kb=800,
            penalty_weight=1.5,
            migration_state_mb=20,
        ),
        WorkloadClassConfig(
            name="Robot",
            sla_ms=10,
            arrival_rate=1.2,
            compute_mean=4,
            compute_std=1.0,
            packet_size_kb=200,
            penalty_weight=2.0,
            migration_state_mb=15,
        ),
        WorkloadClassConfig(
            name="IoT",
            sla_ms=35,
            arrival_rate=0.3,
            compute_mean=8,
            compute_std=3.0,
            packet_size_kb=1600,
            penalty_weight=0.8,
            migration_state_mb=40,
        ),
    ]

    return ScenarioConfig(nodes=nodes, links=links, workload_classes=workloads)

