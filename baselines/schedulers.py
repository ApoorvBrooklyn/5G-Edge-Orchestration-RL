"""Baseline heuristic schedulers for comparison."""

from __future__ import annotations

from collections import deque
from typing import Deque, Dict, List


class Scheduler:
    def act(self, obs: Dict[str, float]) -> Dict:
        raise NotImplementedError


class RoundRobinScheduler(Scheduler):
    def __init__(self, node_names: List[str]):
        self.queue: Deque[str] = deque(node_names)

    def act(self, obs: Dict[str, float]) -> Dict:
        if not self.queue:
            return {"policy": {}}
        node = self.queue[0]
        self.queue.rotate(-1)
        policy = {node: 1.0}
        return {"policy": policy, "throttle_iot": 0.0}


class LatencyGreedyScheduler(Scheduler):
    def __init__(self, node_names: List[str]):
        self.node_names = node_names

    def act(self, obs: Dict[str, float]) -> Dict:
        if not self.node_names:
            return {"policy": {}}
        # pick node with lowest utilization + queue proxy
        def score(node: str) -> float:
            util = obs.get(f"{node}_util", 0.0)
            queue = obs.get(f"{node}_queue", 0.0)
            return util + queue

        best = min(self.node_names, key=score)
        policy = {node: 0.8 if node == best else 0.1 for node in self.node_names}
        # throttle IoT when active workloads high
        active = obs.get("active_workloads", 0)
        throttle = min(max((active - 200) / 200, 0.0), 0.6)
        return {"policy": policy, "throttle_iot": throttle}

