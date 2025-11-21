"""Training script for the latency-aware edge orchestration policy."""

from __future__ import annotations

import argparse
from pathlib import Path

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import EvalCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from rl_env import EdgeOrchestrationEnv


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train PPO policy for edge orchestration")
    parser.add_argument("--timesteps", type=int, default=100_000, help="RL training steps")
    parser.add_argument("--log-dir", type=Path, default=Path("reports/data/rl_runs"))
    parser.add_argument("--eval-freq", type=int, default=5_000)
    return parser.parse_args()


def make_env():
    def _init():
        env = EdgeOrchestrationEnv()
        return Monitor(env)

    return _init


def train():
    args = parse_args()
    args.log_dir.mkdir(parents=True, exist_ok=True)

    env = DummyVecEnv([make_env()])
    eval_env = DummyVecEnv([make_env()])

    eval_callback = EvalCallback(
        eval_env,
        best_model_save_path=str(args.log_dir / "best_model"),
        log_path=str(args.log_dir / "eval"),
        eval_freq=args.eval_freq,
    )

    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=3e-4,
        n_steps=1024,
        batch_size=512,
        gamma=0.99,
        gae_lambda=0.9,
        verbose=1,
    )
    model.learn(total_timesteps=args.timesteps, callback=eval_callback)
    model.save(args.log_dir / "final_model")


if __name__ == "__main__":
    train()

