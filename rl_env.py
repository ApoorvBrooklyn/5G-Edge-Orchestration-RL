"""Gymnasium environment that wraps the edge simulator."""

from __future__ import annotations

from typing import Dict, Tuple

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from sim import EdgeSimulator, ScenarioConfig, load_default_scenario


class EdgeOrchestrationEnv(gym.Env):
    metadata = {"render_modes": ["metrics"], "render_fps": 1}

    def __init__(self, scenario: ScenarioConfig | None = None):
        super().__init__()
        self.scenario = scenario or load_default_scenario()
        self.sim = EdgeSimulator(self.scenario)
        self.node_names = [node.name for node in self.scenario.nodes if node.role != "radio"]
        self.class_names = [wc.name for wc in self.scenario.workload_classes]
        self.observation_keys = self._build_observation_keys()
        self.observation_space = spaces.Box(
            low=-np.inf,
            high=np.inf,
            shape=(len(self.observation_keys),),
            dtype=np.float32,
        )
        # Action vector: len(node_names) logits + 1 throttle scalar
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(len(self.node_names) + 1,), dtype=np.float32
        )
        self.last_info: Dict | None = None

    # ------------------------------------------------------------------
    def reset(self, *, seed: int | None = None, options: Dict | None = None) -> Tuple[np.ndarray, Dict]:
        obs = self.sim.reset(seed=seed)
        return self._obs_to_array(obs), {}

    # ------------------------------------------------------------------
    def step(self, action: np.ndarray):
        policy, throttle = self._decode_action(action)
        obs, reward, done, info = self.sim.step(
            {"policy": policy, "throttle_iot": throttle}
        )
        self.last_info = info
        return self._obs_to_array(obs), reward, done, False, info

    # ------------------------------------------------------------------
    def render(self):
        return self.last_info

    # ------------------------------------------------------------------
    def _build_observation_keys(self):
        keys = []
        for node in self.node_names:
            keys.append(f"{node}_util")
            keys.append(f"{node}_queue")
        for cls in self.class_names:
            keys.append(f"{cls}_queued")
        keys.extend(["active_workloads", "step"])
        return keys

    # ------------------------------------------------------------------
    def _obs_to_array(self, obs: Dict[str, float]) -> np.ndarray:
        return np.array([float(obs.get(k, 0.0)) for k in self.observation_keys], dtype=np.float32)

    # ------------------------------------------------------------------
    def _decode_action(self, action: np.ndarray) -> Tuple[Dict[str, float], float]:
        if action is None:
            action = np.zeros(self.action_space.shape, dtype=np.float32)
        logits = action[: len(self.node_names)]
        throttle = float(action[-1])
        exp = np.exp(logits - np.max(logits))
        probs = exp / np.clip(np.sum(exp), 1e-6, None)
        policy = {node: float(prob) for node, prob in zip(self.node_names, probs)}
        throttle = (throttle + 1) / 2  # map [-1,1] -> [0,1]
        return policy, throttle

