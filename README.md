Latency-Aware Edge Orchestration (LAEO)
======================================

This project demonstrates **latency-aware orchestration for multi-user 5G edge deployments** powered by reinforcement learning (RL). It simulates radio access nodes, edge clusters, and a central cloud, then trains an RL policy to decide **where to place and migrate user workloads** (e.g., AR streaming, collaborative analytics) to meet stringent latency Service Level Agreements (SLAs).

Project Highlights
------------------
- **Hybrid simulator** (`sim/`) that models user mobility, dynamic bandwidth, and compute contention across radio, edge, and cloud tiers.
- **RL control loop** (`rl_env.py`, `experiments/train_rl.py`) exposing latency-centric state, edge orchestration actions, and a shaped reward for SLA adherence and resource efficiency.
- **Baselines** (`baselines/`) for round-robin and greedy schedulers to benchmark RL gains.
- **Interactive dashboard** (`dashboard/`) built with Streamlit to replay simulations, visualize per-user latency, utilization, Jain’s fairness, and compare RL vs. baselines.
- **Technical report** (`reports/LatencyAwareEdgeRL.md`) covering architecture, design decisions, and demo instructions.

Quick Start
-----------
1. Create and activate a Python 3.11 environment.
2. Install dependencies: `pip install -r requirements.txt`
3. Run a quick baseline simulation: `python experiments/run_baselines.py`
4. Train the RL policy (optional, can run offline): `python experiments/train_rl.py`
5. Launch the interactive dashboard: `streamlit run dashboard/app.py`
6. Follow the live demo script in `scripts/run_demo.sh` or the technical report for guidance.

Demo Script
-----------
```bash
chmod +x scripts/run_demo.sh
./scripts/run_demo.sh
```
The script installs (if needed) project dependencies, runs heuristic baselines, trains the PPO policy unless a checkpoint already exists, and finally launches the Streamlit dashboard for the live demo.

Repository Layout
-----------------
- `sim/`: Simulation primitives (infrastructure, network, workloads, orchestrator loop).
- `rl_env.py`: Gymnasium-compatible environment bridged to the simulator.
- `experiments/`: Training/evaluation scripts plus result logging.
- `baselines/`: Heuristic schedulers for comparison.
- `dashboard/`: Streamlit dashboard for live demos.
- `reports/`: Data artifacts and the technical write-up.
- `scripts/`: Helper scripts for reproducible demos.

Next Steps
----------
1. Finalize scenario parameters & SLA targets (`docs/scenario.md`).
2. Implement the simulator core, RL environment, baselines, dashboard, and documentation per plan.

