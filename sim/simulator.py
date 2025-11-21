"""Core discrete-time simulator for latency-aware edge orchestration."""

from __future__ import annotations

import random
from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np

from .config import ScenarioConfig, load_default_scenario
from .entities import NodeState, SimulationMetrics, WorkloadInstance
from .network import build_latency_lookup, compute_execution_latency, path_latency, queue_penalty
from .workload import build_workload_classes, sample_workloads


class EdgeSimulator:
    """Simulates workload arrivals, placements, and latency metrics."""

    def __init__(self, scenario: ScenarioConfig | None = None, seed: int | None = None):
        self.cfg = scenario or load_default_scenario()
        self.seed = seed or self.cfg.seed
        self.rng = random.Random(self.seed)
        self.latency_lookup = build_latency_lookup(self.cfg)
        self.workload_classes = build_workload_classes(self.cfg)
        self.nodes: Dict[str, NodeState] = {}
        self.active: Dict[str, WorkloadInstance] = {}
        self.step_count = 0
        self.history: List[SimulationMetrics] = []
        self.default_edge = "Edge-North"
        self.reset()

    # ------------------------------------------------------------------
    def reset(self, seed: int | None = None) -> Dict:
        if seed is not None:
            self.seed = seed
        self.rng = random.Random(self.seed)
        self.nodes = {
            node.name: NodeState(
                name=node.name,
                role=node.role,
                compute_capacity=node.compute_capacity,
                base_latency_ms=node.base_latency_ms,
                energy_cost=node.energy_cost,
                migration_penalty_ms=node.migration_penalty_ms,
            )
            for node in self.cfg.nodes
            if node.role != "radio"
        }
        self.active = {}
        self.history.clear()
        self.step_count = 0
        return self._observation()

    # ------------------------------------------------------------------
    def step(self, action: Dict | None = None) -> Tuple[Dict, float, bool, Dict]:
        action = action or {}
        placements: Dict[str, str] = action.get("placements", {})
        policy_dist: Dict[str, float] | None = action.get("policy")
        throttle = float(action.get("throttle_iot", 0.0))
        throttle = min(max(throttle, 0.0), 1.0)
        demand_multiplier = action.get("demand_multiplier")

        new_workloads = self._ingest_new_workloads(throttle, demand_multiplier)
        for wl in new_workloads:
            target = placements.get(wl.workload_id, self._sample_from_policy(policy_dist))
            wl.assigned_node = self._sanitize_target(target)
            self.active[wl.workload_id] = wl

        migration_cost = self._apply_migrations(placements)
        metrics = self._simulate_latency(migration_cost)

        reward = self._compute_reward(metrics)
        done = self.step_count >= self.cfg.max_steps
        obs = self._observation()
        info = {
            "metrics": metrics,
            "active_workloads": len(self.active),
        }
        return obs, reward, done, info

    # ------------------------------------------------------------------
    def _ingest_new_workloads(
        self, throttle: float, multiplier: Dict[str, float] | None
    ) -> List[WorkloadInstance]:
        arrivals = sample_workloads(self.cfg, self.workload_classes, self.rng)
        kept: List[WorkloadInstance] = []
        for wl in arrivals:
            factor = multiplier.get(wl.cls.name) if multiplier else 1.0
            factor = max(factor, 0.0)
            duplicates = 0
            fractional = 0.0
            if factor >= 1.0:
                duplicates = int(factor) - 1
                fractional = factor - int(factor)
            else:
                fractional = factor
            instances = [wl]
            for _ in range(duplicates):
                instances.append(self._clone_workload(wl))
            if self.rng.random() < fractional:
                instances.append(self._clone_workload(wl))
            for inst in instances:
                if factor < 1.0 and self.rng.random() > factor:
                    continue
                if wl.cls.name == "IoT" and self.rng.random() < throttle:
                    continue
                kept.append(inst)
        return kept

    def _clone_workload(self, wl: WorkloadInstance) -> WorkloadInstance:
        clone = WorkloadInstance(
            workload_id=f"{wl.workload_id}-dup",
            user_id=wl.user_id,
            cls=wl.cls,
            compute_required=wl.compute_required,
            remaining_compute=wl.compute_required,
            packet_size_kb=wl.packet_size_kb,
            migration_state_mb=wl.migration_state_mb,
            ingress_node=wl.ingress_node,
        )
        return clone

    # ------------------------------------------------------------------
    def _sample_from_policy(self, policy: Dict[str, float] | None) -> str:
        if not policy:
            return self.default_edge
        nodes = list(self.nodes.keys())
        weights = np.array([max(policy.get(node, 0.0), 0.0) for node in nodes], dtype=float)
        if np.sum(weights) == 0:
            return self.default_edge
        weights = weights / np.sum(weights)
        choice = self.rng.random()
        cumulative = 0.0
        for node, weight in zip(nodes, weights):
            cumulative += weight
            if choice <= cumulative:
                return node
        return nodes[-1]

    # ------------------------------------------------------------------
    def _sanitize_target(self, target: str) -> str:
        if target in self.nodes:
            return target
        return self.default_edge

    # ------------------------------------------------------------------
    def _apply_migrations(self, placements: Dict[str, str]) -> float:
        migration_cost = 0.0
        for wl_id, wl in self.active.items():
            if wl_id not in placements:
                continue
            target = self._sanitize_target(placements[wl_id])
            if wl.assigned_node == target:
                continue
            migration_cost += self.nodes[target].migration_penalty_ms + wl.migration_state_mb * 0.2
            wl.assigned_node = target
        return migration_cost

    # ------------------------------------------------------------------
    def _simulate_latency(self, migration_cost: float) -> SimulationMetrics:
        self.step_count += 1
        # Reset node utilizations
        for node in self.nodes.values():
            node.utilization = 0.0
            node.queue_depth = 0.0

        per_node_workloads: Dict[str, List[WorkloadInstance]] = defaultdict(list)
        for wl in self.active.values():
            node_name = wl.assigned_node or self.default_edge
            wl.assigned_node = node_name
            per_node_workloads[node_name].append(wl)

        class_latency: Dict[str, List[float]] = defaultdict(list)
        class_violations: Dict[str, int] = defaultdict(int)
        completed: List[str] = []

        for node_name, workloads in per_node_workloads.items():
            node = self.nodes[node_name]
            total_demand = sum(wl.remaining_compute for wl in workloads)
            service_rate = node.compute_capacity
            per_workload_service = service_rate / max(len(workloads), 1)

            if total_demand > node.compute_capacity:
                node.queue_depth = total_demand / node.compute_capacity
            for wl in workloads:
                exec_latency = compute_execution_latency(node, wl.remaining_compute)
                path_delay = path_latency(wl.ingress_node, node_name, self.latency_lookup)
                latency = path_delay + exec_latency + queue_penalty(node)
                wl.cumulative_latency_ms += latency
                class_latency[wl.cls.name].append(latency)
                if latency > wl.cls.sla_ms:
                    wl.sla_violations += 1
                    class_violations[wl.cls.name] += 1

                wl.remaining_compute -= per_workload_service
                wl.tick()
                if wl.remaining_compute <= 0:
                    completed.append(wl.workload_id)
            node.utilization = min(total_demand, node.compute_capacity)

        for wl_id in completed:
            self.active.pop(wl_id, None)

        fairness = self._jain_index([np.mean(v) for v in class_latency.values() if v])
        energy_proxy = sum(
            node.energy_cost * (node.utilization / node.compute_capacity) for node in self.nodes.values()
        )

        metrics = SimulationMetrics(
            step=self.step_count,
            per_class_latency={k: float(np.mean(v)) for k, v in class_latency.items()},
            per_class_violations={k: float(v) for k, v in class_violations.items()},
            fairness=fairness,
            energy_proxy=float(energy_proxy),
            migration_cost_ms=migration_cost,
        )
        self.history.append(metrics)
        return metrics

    # ------------------------------------------------------------------
    def _compute_reward(self, metrics: SimulationMetrics) -> float:
        weighted_latency = 0.0
        violation_rate = 0.0
        for cls, latency in metrics.per_class_latency.items():
            weight = self.workload_classes[cls].penalty_weight
            weighted_latency += weight * latency
            vio = metrics.per_class_violations.get(cls, 0.0)
            violation_rate += weight * vio
        reward = -(
            weighted_latency
            + 0.3 * violation_rate
            + 0.1 * metrics.migration_cost_ms
            + 0.05 * metrics.energy_proxy
        )
        reward += 0.2 * metrics.fairness
        metrics.total_reward = reward
        return float(reward)

    # ------------------------------------------------------------------
    def _jain_index(self, samples: List[float]) -> float:
        if not samples:
            return 1.0
        num = sum(samples) ** 2
        denom = len(samples) * sum(x**2 for x in samples)
        if denom == 0:
            return 1.0
        return float(num / denom)

    # ------------------------------------------------------------------
    def _observation(self) -> Dict[str, float]:
        obs: Dict[str, float] = {}
        for node in self.nodes.values():
            obs[f"{node.name}_util"] = node.utilization / max(node.compute_capacity, 1e-6)
            obs[f"{node.name}_queue"] = node.queue_depth
        class_counts = defaultdict(int)
        for wl in self.active.values():
            class_counts[wl.cls.name] += 1
        for cls_name in self.workload_classes:
            obs[f"{cls_name}_queued"] = class_counts.get(cls_name, 0)
        obs["active_workloads"] = len(self.active)
        obs["step"] = self.step_count
        return obs

    # ------------------------------------------------------------------
    def current_observation(self) -> Dict[str, float]:
        """Public wrapper to expose the latest observation snapshot."""
        return self._observation()

