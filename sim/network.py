"""Network and latency modeling helpers."""

from __future__ import annotations

from typing import Dict, Tuple

from .config import LinkConfig, ScenarioConfig
from .entities import NodeState


def build_latency_lookup(cfg: ScenarioConfig) -> Dict[Tuple[str, str], float]:
    lookup: Dict[Tuple[str, str], float] = {}
    for link in cfg.links:
        lookup[(link.src, link.dst)] = link.latency_ms
    return lookup


def path_latency(
    src_radio: str, dst_node: str, lookup: Dict[Tuple[str, str], float]
) -> float:
    if src_radio == dst_node:
        return 0.0
    return lookup.get((src_radio, dst_node), 25.0)


def compute_execution_latency(node: NodeState, demand: float) -> float:
    utilization_ratio = (node.utilization + demand) / max(node.compute_capacity, 1e-6)
    if utilization_ratio <= 0.8:
        return node.base_latency_ms
    penalty = (utilization_ratio - 0.8) * 40
    return node.base_latency_ms + penalty


def queue_penalty(node: NodeState) -> float:
    return max(node.queue_depth - 0.5, 0) * 5

