"""Run baseline schedulers and log metrics for comparison."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean

import pandas as pd

from baselines.schedulers import LatencyGreedyScheduler, RoundRobinScheduler
from sim import EdgeSimulator, load_default_scenario


def parse_args():
    parser = argparse.ArgumentParser(description="Run heuristic schedulers for comparison")
    parser.add_argument("--steps", type=int, default=600)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/data"))
    return parser.parse_args()


def run_scheduler(name: str, scheduler_cls, steps: int, output_dir: Path):
    scenario = load_default_scenario()
    sim = EdgeSimulator(scenario)
    sim.reset()
    scheduler = scheduler_cls([node.name for node in sim.nodes])

    rows = []
    for _ in range(steps):
        obs = sim.current_observation()
        action = scheduler.act(obs)
        _, reward, done, info = sim.step(action)
        metrics = info["metrics"]
        row = {
            "step": metrics.step,
            "reward": reward,
            "fairness": metrics.fairness,
            "energy_proxy": metrics.energy_proxy,
            "migration_cost_ms": metrics.migration_cost_ms,
        }
        for cls, latency in metrics.per_class_latency.items():
            row[f"{cls}_latency_ms"] = latency
        for cls, vio in metrics.per_class_violations.items():
            row[f"{cls}_violations"] = vio
        rows.append(row)
        if done:
            break

    df = pd.DataFrame(rows)
    csv_path = output_dir / f"{name}_metrics.csv"
    df.to_csv(csv_path, index=False)
    summary = {
        "scheduler": name,
        "mean_reward": float(df["reward"].mean()),
        "mean_fairness": float(df["fairness"].mean()),
        "mean_energy": float(df["energy_proxy"].mean()),
    }
    return summary


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    summaries = []
    summaries.append(run_scheduler("round_robin", RoundRobinScheduler, args.steps, args.output_dir))
    summaries.append(run_scheduler("latency_greedy", LatencyGreedyScheduler, args.steps, args.output_dir))

    summary_path = args.output_dir / "baseline_summary.json"
    with summary_path.open("w", encoding="utf-8") as fp:
        json.dump(summaries, fp, indent=2)
    print(f"Wrote baseline metrics to {args.output_dir}")


if __name__ == "__main__":
    main()

