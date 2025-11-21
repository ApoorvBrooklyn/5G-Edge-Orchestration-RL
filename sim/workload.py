"""Workload generation utilities."""

from __future__ import annotations

import itertools
import math
import random
from typing import Dict, List

import numpy as np

from .config import ScenarioConfig, WorkloadClassConfig
from .entities import WorkloadClass, WorkloadInstance

_workload_counter = itertools.count()


def _lognormal(mean: float, std: float, rng: random.Random) -> float:
    # Convert mean/std to mu/sigma for log-normal sampling
    variance = std**2
    mu = math.log(mean**2 / math.sqrt(variance + mean**2))
    sigma = math.sqrt(math.log(1 + variance / mean**2))
    return float(rng.lognormvariate(mu, sigma))


def build_workload_classes(cfg: ScenarioConfig) -> Dict[str, WorkloadClass]:
    return {
        item.name: WorkloadClass(
            name=item.name, sla_ms=item.sla_ms, penalty_weight=item.penalty_weight
        )
        for item in cfg.workload_classes
    }


def sample_workloads(
    cfg: ScenarioConfig,
    workload_classes: Dict[str, WorkloadClass],
    rng: random.Random,
) -> List[WorkloadInstance]:
    new_instances: List[WorkloadInstance] = []
    radios = [node.name for node in cfg.nodes if node.role == "radio"]
    if not radios:
        radios = ["gNB-1"]
    for wc in cfg.workload_classes:
        arrivals = np.random.poisson(wc.arrival_rate)
        for _ in range(arrivals):
            workload_id = f"wl-{next(_workload_counter)}"
            user_id = f"user-{rng.randint(0, 200)}"
            compute = max(_lognormal(wc.compute_mean, wc.compute_std, rng), 0.1)
            packet = max(_lognormal(wc.packet_size_kb, wc.packet_size_kb * 0.1, rng), 1.0)
            new_instances.append(
                WorkloadInstance(
                    workload_id=workload_id,
                    user_id=user_id,
                    cls=workload_classes[wc.name],
                    compute_required=compute,
                    remaining_compute=compute,
                    packet_size_kb=packet,
                    migration_state_mb=wc.migration_state_mb,
                    ingress_node=rng.choice(radios),
                )
            )
    return new_instances

