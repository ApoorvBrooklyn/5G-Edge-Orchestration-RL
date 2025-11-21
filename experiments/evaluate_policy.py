"""Evaluate a trained RL policy and log metrics for dashboard/report usage."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
from stable_baselines3 import PPO

from rl_env import EdgeOrchestrationEnv


def parse_args():
    parser = argparse.ArgumentParser(description="Evaluate trained RL policy")
    parser.add_argument("--model-path", type=Path, default=Path("reports/data/rl_runs/final_model.zip"))
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output-dir", type=Path, default=Path("reports/data"))
    return parser.parse_args()


def rollout(model_path: Path, episodes: int, output_dir: Path):
    env = EdgeOrchestrationEnv()
    model = PPO.load(model_path)

    rows = []
    for ep in range(episodes):
        obs, _ = env.reset()
        done = False
        while not done:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, _, info = env.step(action)
            metrics = info["metrics"]
            rows.append(
                {
                    "episode": ep,
                    "step": metrics.step,
                    "reward": reward,
                    "fairness": metrics.fairness,
                    "energy_proxy": metrics.energy_proxy,
                    "migration_cost_ms": metrics.migration_cost_ms,
                    **{f"{cls}_latency_ms": val for cls, val in metrics.per_class_latency.items()},
                }
            )
    df = pd.DataFrame(rows)
    csv_path = output_dir / "rl_policy_metrics.csv"
    df.to_csv(csv_path, index=False)
    summary = {
        "mean_reward": float(df["reward"].mean()),
        "mean_fairness": float(df["fairness"].mean()),
    }
    with (output_dir / "rl_policy_summary.json").open("w", encoding="utf-8") as fp:
        json.dump(summary, fp, indent=2)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    rollout(args.model_path, args.episodes, args.output_dir)
    print("RL evaluation metrics saved.")


if __name__ == "__main__":
    main()

