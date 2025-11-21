Latency-Aware Edge Orchestration Scenario
=========================================

Overview
--------
We simulate a dense urban 5G deployment supporting three latency-sensitive workload classes:

1. **Collaborative AR streaming** – bidirectional video + hologram overlays, SLA < 15 ms 95p.
2. **Cooperative robot control** – closed-loop control packets, SLA < 10 ms 99p plus jitter tolerance ±2 ms.
3. **IoT analytics bursts** – micro-batch sensor fusion, SLA < 35 ms 95p but large throughput swings.

Infrastructure Topology
-----------------------
- **4 gNodeB (gNB) cells** with overlapping coverage; each backs 50–120 concurrent users.
- **2 edge clusters** (Edge-North, Edge-South) connected to gNBs with 5–8 ms one-way latency, each providing 120 TFLOPS GPU-equivalent compute and 20 Gbps backhaul.
- **Central cloud** region reachable at 25 ms one-way latency, virtually unlimited compute but higher network cost.

Mobility & Traffic
------------------
- Users roam between cells following random waypoint mobility with dwell times 30–120 s.
- Each user generates workload episodes characterized by:
  - Arrival rate λ sampled per user type (AR: 0.8/s, Robot: 1.2/s, IoT: 0.3/s).
  - Packet size / compute demand drawn from log-normal distributions to capture burstiness.
  - Penalty multiplier for SLA violations (Robot > AR > IoT).

Latency & Cost Model
--------------------
Total latency = radio access + fronthaul + queuing + execution + backhaul.  
Execution latency depends on allocated compute share at edge/cloud nodes, while queuing grows when utilization exceeds 80%.  
Migration incurs a fixed 5 ms stall + state transfer cost proportional to workload footprint.

Control Objectives
------------------
1. Keep per-class latency under SLA percentiles.
2. Maintain Jain’s fairness index ≥ 0.9 across users.
3. Minimize energy proxy (compute utilization) and migration churn.

Observation & Action Spaces (for RL)
------------------------------------
- **State**: per-node utilization, per-class latency 50/95/99p, queue depths, mobility forecast (next cell occupancy), link bandwidth, current placement map.
- **Actions**: assign or migrate each active workload to {Edge-North, Edge-South, Cloud}; throttle or defer IoT batch jobs when overloaded.

Reward Definition
-----------------
`reward = - (weighted_latency + 0.3 * violation_rate + 0.1 * migration_cost + 0.05 * energy_proxy) + 0.2 * fairness_gain`

Demo Storyboard
---------------
1. Start with baseline scheduler (round-robin) under moderate load to show SLA drift.
2. Introduce mobility shock (users flock to Edge-North) and observe RL policy reallocating to Edge-South/cloud while keeping latency < targets.
3. Trigger bandwidth degradation event; highlight RL’s anticipatory throttling of IoT bursts.
4. Conclude with dashboard view comparing aggregate metrics RL vs. baselines.

