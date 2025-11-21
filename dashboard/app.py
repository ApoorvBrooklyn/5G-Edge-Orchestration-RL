"""Streamlit dashboard for demoing latency-aware edge orchestration."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import pandas as pd
import streamlit as st

from baselines.schedulers import LatencyGreedyScheduler, RoundRobinScheduler
from rl_env import EdgeOrchestrationEnv
from sim import EdgeSimulator, load_default_scenario

try:
    from stable_baselines3 import PPO
except Exception:  # pragma: no cover - optional dependency during quick runs
    PPO = None


st.set_page_config(page_title="Latency-Aware Edge Orchestration", layout="wide")
st.title("Latency-Aware Edge Orchestration Demo")
st.caption("Simulated multi-user 5G scenario with RL vs. heuristic schedulers")


def flatten_metrics(metrics, reward):
    row = {
        "step": metrics.step,
        "reward": reward,
        "fairness": metrics.fairness,
        "energy_proxy": metrics.energy_proxy,
        "migration_cost_ms": metrics.migration_cost_ms,
    }
    for cls, latency in metrics.per_class_latency.items():
        row[f"{cls}_latency_ms"] = latency
    return row


def build_multiplier(step: int, steps: int, mobility: bool, bandwidth: bool) -> Dict[str, float] | None:
    multiplier: Dict[str, float] = {}
    if mobility and step >= steps // 2:
        multiplier["AR"] = 1.6
        multiplier["Robot"] = 1.4
    if bandwidth and step >= steps // 3:
        multiplier["IoT"] = 1.3
    return multiplier or None


def run_heuristic(scheduler_cls, steps: int, mobility: bool, bandwidth: bool) -> pd.DataFrame:
    sim = EdgeSimulator(load_default_scenario())
    sim.reset()
    scheduler = scheduler_cls(list(sim.nodes.keys()))
    rows: List[Dict] = []
    for s in range(steps):
        obs = sim.current_observation()
        action = scheduler.act(obs)
        multiplier = build_multiplier(s, steps, mobility, bandwidth)
        if multiplier:
            action["demand_multiplier"] = multiplier
        _, reward, done, info = sim.step(action)
        rows.append(flatten_metrics(info["metrics"], reward))
        if done:
            break
    return pd.DataFrame(rows)


def run_rl(steps: int, mobility: bool, bandwidth: bool) -> pd.DataFrame:
    if PPO is None:
        st.warning("stable-baselines3 not installed. Install to enable RL playback.")
        return pd.DataFrame()
    model_path = Path("reports/data/rl_runs/final_model.zip")
    if not model_path.exists():
        st.warning("Trained RL model not found at reports/data/rl_runs/final_model.zip.")
        return pd.DataFrame()
    env = EdgeOrchestrationEnv()
    model = PPO.load(model_path)
    obs, _ = env.reset()
    rows: List[Dict] = []
    for s in range(steps):
        action, _states = model.predict(obs, deterministic=True)
        policy, throttle = env._decode_action(action)  # pylint: disable=protected-access
        sim_action = {"policy": policy, "throttle_iot": throttle}
        multiplier = build_multiplier(s, steps, mobility, bandwidth)
        if multiplier:
            sim_action["demand_multiplier"] = multiplier
        obs_dict, reward, done, info = env.sim.step(sim_action)
        obs = env._obs_to_array(obs_dict)  # pylint: disable=protected-access
        rows.append(flatten_metrics(info["metrics"], reward))
        if done:
            break
    return pd.DataFrame(rows)


with st.sidebar:
    st.header("Scenario Controls")
    policy = st.selectbox(
        "Select scheduler/policy",
        options=["Round Robin", "Latency Greedy", "RL Policy (requires training)"],
    )
    steps = st.slider("Simulation steps", min_value=100, max_value=900, value=400, step=50)
    mobility = st.checkbox("Inject mobility shock (crowding)")
    bandwidth = st.checkbox("Inject bandwidth degradation")
    run_clicked = st.button("Run simulation")
    uploaded = st.file_uploader("Replay metrics CSV", type=["csv"])


def plot_metrics(df: pd.DataFrame, label: str):
    st.subheader(f"{label} metrics")
    if df.empty:
        st.info("No data to display yet.")
        return
    latency_cols = [c for c in df.columns if c.endswith("_latency_ms")]
    chart_cols = latency_cols + ["fairness", "energy_proxy"]
    st.line_chart(df.set_index("step")[chart_cols])
    st.metric("Mean reward", f"{df['reward'].mean():.2f}")
    st.metric("Mean fairness", f"{df['fairness'].mean():.2f}")


if run_clicked:
    if policy == "Round Robin":
        df = run_heuristic(RoundRobinScheduler, steps, mobility, bandwidth)
    elif policy == "Latency Greedy":
        df = run_heuristic(LatencyGreedyScheduler, steps, mobility, bandwidth)
    else:
        df = run_rl(steps, mobility, bandwidth)
    st.session_state["latest_df"] = df
    plot_metrics(df, policy)
elif uploaded is not None:
    df = pd.read_csv(uploaded)
    st.session_state["latest_df"] = df
    plot_metrics(df, "Uploaded Replay")
elif "latest_df" in st.session_state:
    plot_metrics(st.session_state["latest_df"], "Last Run")
else:
    st.info("Use the sidebar to run a simulation or upload metrics.")


st.markdown("---")
st.subheader("Scenario Snapshot")
st.write(
    """
- **Workload classes**: AR streaming (<15 ms), robot control (<10 ms), IoT analytics (<35 ms)
- **Nodes**: Edge-North & Edge-South (120 TFLOPS each) + Central Cloud
- Toggle shocks to emulate user crowding and fronthaul/bandwidth degradation.
- Compare heuristic schedulers against the PPO-trained RL policy for SLA adherence and fairness.
"""
)

