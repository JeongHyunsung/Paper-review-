---
title: "Architectural Implications of Agentic AI Workflows"
ref: 
date : 2026-12-08
PI : Jovan Stojkovic
level: "Review"
status: "Draft"
---


# TL;DR

## 1. Problem Context

### 1.1 Main Problem
Datacenter Agentic AI Workload-Hardware mismatch

Architectural characterization of agentic AI is largely unexplored, even though it is new important workload class of datacenters.

### 1.2 Previous Approaches and Their Limitations
3 main mismatches of conventional uniform servers.
- Fragmenteed execution strands CPU and GPU capacity despite bursty demand. (based on tool call/ tool finish, CPU/GPU become busy) => harvesting 
- different software roles make homogeneous CPU provisioning inefficient. (scheduler is latency-critical, orchestrator-?, runner-diverse)
- multiplexing many agents onto shared cores degrades microarchitectural locality and increases coordination overhead.




## 2. Methodology

### 2.1. Taxonomy & Profiling 
- Orchestration: Host/LLM-orchestrated 
- Execution Structure: Sequential/Parallel
- Model composition: Homogeneous/Heterogeneous
- Finding1: observed that in agentic workflow, temporal fragmentation and load imbalance of computaitonal resource degrades overall efficiency.
- Finding2: Inter role(scheduler, orchestrator, runner), inter tool/task heterogenity is not well-served by homogeneous CPUs.
- Finding3: microarchitectural inefficiency (MPKI increase when naive sharing of cores across agents)
=> Temporal fragmentation, Resource heterogenity, Microarchitectural interference, Growing coordination overhead stress server 

=> Motivates CPU/GPU harvesting, pin cores to match differing demands of worker.




### 2.2. Agora (System prototype)
#### 2.2.1. CPU side optimization
- handles Fragmented execution of CPU-GPU 
- A. Role-aware pooling : assign each software role a specific core. 
- B. Affinity-aware pinning : assign task into a set of cores
- C. CPU harvesting : How much thread can be assigned to other worklaods? 

#### 2.2.2. GPU side optimization 
- A. GPU consolidation, oversubscription : multi agents in single GPU, offload inactive states
- B. MILP determination of GPU assignment, number.


## 3. Results and Discussion

### 3.1 Experimental Setup

### 3.2 Key Results

## 4. Implications 

A. Hardware-assisted scheduling and context switching
- Dedicated hardware engine for agent scheduling.
- Hardware queues to manage agent contexts.
- Reduce OS-level coordination overhead.

B. Hardware partitioning of microarchitectural structures
- Agent-aware partitioning of caches, TLBs, branch predictors.
- Finer-grained isolation than core-level pinning.
- Trade-off: locality preservation vs. resource utilization.

C. Heterogeneous and morphable cores
- Energy-efficient cores for scheduler/orchestrator.
- High-performance cores for compute-intensive runners.
- Dynamically reconfigure core resources as the role mix changes.

