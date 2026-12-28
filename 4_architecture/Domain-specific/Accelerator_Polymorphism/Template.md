---
title: "Accelerator Polymorphism: Transcending Domain-Specific Architectures with Robotics"
ref: ISCA 2026
date : 2026-12-15
PI : Hadi Esmaeilzadeh
level: "Review"
status: "Draft"
---

# TL;DR

---

## 1. Problem Context
Progress of robotics is constrained by lack of well-suited hardware platform

### 1.1 Main Problem
Robotic computational demand's Cross-domain diversity motivates new design point, that **transcend siloed boundaries of domain-specific accelerators without reintroducing general-purpose processing overhead.**

### 1.2 Previous Approaches and Their Limitations
CPU: General-purpose, latency-optimized for a single instruction stream.
GPU: General-purpose parallel computing, throughput-optimized for data/thread-level parallelism using latency hiding.

1. Single-core CPU: Optimized for single instruction stream latency.
- How to improve?: Increase clock frequency, increase IPC.
- A. Collapse of Dennard Scaling (constant power density under transistor scaling), power/thermal wall => limits frequency scaling.
- B. Fundamental ILP limitation within an instruction stream & ILP extraction overhead (ROB, issue queue, LSQ, etc.) => diminishing returns in IPC scaling.
=> Motivates multi-core scaling.

2. Multi-core CPU
- How to improve?: Aggressively exploit thread-level parallelism while preserving ILP and frequency within each instruction stream.
- A. Fundamental limitation of TLP (limited parallelizable fraction, synchronization overhead, load imbalance).
- B. Per-core hardware duplication (per-core controller, frontend/decoder, etc.) and shared resource contention (memory system, cache, interconnect).
- C. Dark Silicon: Power-limited scaling prevents all hardware components from operating simultaneously at full performance.
- D. Cost of generality: Supporting fully general-purpose computations introduces unnecessary instruction processing, control, addressing, and execution overhead for domain-specific workloads.
=> Motivates specialized accelerators.

3. Specialized Accelerator
- How to improve?: Eliminate or amortize unnecessary overheads of general-purpose processing units by exploiting specific workload characteristics (systolic arrays for data reuse, SIMD for instruction processing redundancy, etc.). In other words, reduce E_compute / E_control / E_data_movement.
- A. Limited adaptability to rapidly evolving software-level workloads (MoE, Agentic AI, VLA, etc.).
- B. Hardware underutilization due to static resource partitioning across multiple specialized accelerators within a chip.
- C. Data movement and synchronization overhead between accelerators.
- D. High NRE costs and fragmented hardware/software ecosystems due to limited hardware reuse across domains.
=> Motivates reconfigurable specialized accelerators.

4. Reconfigurable Specialized Accelerator (Polymorphic Accelerator)
- Motivation: Preserve specialization efficiency while recovering flexibility through dynamic reconfiguration of a shared physical substrate.
- A. Adaptability: Adapt to diverse and rapidly evolving workloads without hardware redesign.
- B. Resource utilization: Dynamically allocate physical resources according to workload-specific computational demands, overcoming static resource partitioning.
- C. Data locality: Reduce cross-accelerator data movement through shared physical resources.
- D. Economies of scale: Broaden market applicability through cross-domain hardware reuse, amortizing potentially higher NRE costs over a larger market.
=> Achieve the computational efficiency of specialization and the economic scalability of general-purpose architectures.

### 1.3. Motivation & Key Architectural Contributions

- Reconfigurable Specialized Accelerator for robotics
    - Queue as a common data structure across traditional robotics workloads (BFS/A*/SLAM/Motion Planning, etc.).
    - Queue as a first-class operand for SIMD operations (independent operations on partitioned sub-queues can be processed concurrently while preserving ordering).
    - Register-less, deeply pipelined architecture (each execution stage contains an ALU, a local scratchpad sub-bank, and a queue manager).
    - In-pipeline dynamic memory allocation (hardware-managed memory allocation for dynamically-sized queues, reducing software-level memory management overhead).
    - Lightweight reconfiguration across five execution morphas (queue-centric SIMD, vector, graph, tree, and systolic).
    - Instruction-driven execution with four fixed routing patterns, avoiding complex spatial compilation and interconnect overhead of conventional reconfigurable fabrics.

## 2. Methodology

### 2.1. Core Idea

#### 2.1.1. Accelerator Polymorphism
- Reconfigure a shared physical substrate into different specialized execution models while preserving specialization efficiency.

#### 2.1.2. Morphatron
- Morphatron supports five execution morphas (Queue-centric SIMD / Graph / Tree / Vector / Systolic).
- Morphatron consists of a 32×4 grid of Morpha Cores, a reconfigurable interconnect, and a global controller. Programmable interconnect is a 5x5 crossbar (N S W E Local) and statically configured for systolic/vector/queue, and dynamically for graph/tree.
- Each Morpha Core consists of eight pipelined execution stages, each containing an ALU, a scratchpad sub-bank, and a queue manager.
- Reconfiguration is enabled through configurable routing, execution modes, and power gating.
- Unified compute semantics: represent specific operand using combination of namespace(datatype), and ID, multiple operation can be applied for all types.

1. Systolic Morpha
- 1x8 pipeline alu is reused to consist Systolic array.
- Global buffer, sub-bank is repurposed for input/output buffers, weight buffer.

2. Wider queue/vector Morpha 
- Reuse decoded instruction from 1 frontend (1 core) 4 times, (vertical connection with 4 cores), forming 32-wide SIMD pipeline.

3. Graph Morpha
- Inter/Intra-vertex operation as queue. Each core has own instruction stream, and within core, pipelined SIMD.

4. Tree Morpha 
- Pointer chasing workload demand large memory access, and relatively small computation overhead.
- Activate only one core's computation logic, Only memory sub-banks and interconnect switches are activated for other morpha cores.


 

#### 2.1.3. Morpha Core
- IF-ID-Memory Allocation-EX1-...-EX8
- A logical queue is interleaved across execution stages, with each sub-queue sharing the same queue ID. The sub-queue index is implicitly determined by its physical stage.
- Each stage independently manages its local queue metadata (head, tail, and size), enabling hardware-managed POP, PEEK, and PUSH operations.
- Each execution stage's 8 KB scratchpad is divided into 32 slices of 256 B, dynamically allocated by buddy tree allocators in a dedicated pipeline stage.
- The Queue Manager maintains head/tail pointers and manages allocated slices as a linked list using the last word of each slice as a next-slice pointer.

### 2.2 How and Why It Works

#### 2.2.1. Why Queue-Centric SIMD over Conventional SIMD or MIMD?
- For data-dependent execution over dynamically sized queues, conventional SIMD requires additional masking, head/tail pointer management, address calculation, vector register file accesses, and dynamic loop control.
- Multi threading incurs significant overheads such as duplication of instruction, thread scheduling, control complexity

#### 2.2.2. Why Deeply pipelined SIMD over Parallel SIMD?
- Biggest motivation for "pipelined" SIMD seems to be systolic pass of data. Morphatron reuse this intra-core pipelined structure as one of two dimensions of systolic array. 

### 2.3 Implementation Details (When Necessary)

## 3. Results and Discussion

### 3.1 Experimental Setup
- Workload: RoWild (end-to-end robotics workload) 
- Implementation: Verilog, 7nm, 625MHz
- Evaluation: Cycle-level simulation
- Baseline: Cortex-A78, Xeon Gold 6226R, Jetson Orin Nano, RTX 3090

### 3.2 Key Results
- Significnatly Improved Latency over CPU, Energy efficiency over GPU. 
- Ablation shows supporting Systolic/Vector morpha largely degrade performance, using 5 types of morpha improves end-to-end latency.

### 3.3 Conclusions and Implications
- If we exploit commonality of given workload family as a primitive of hardware operation, it can reduce redundant management/control overhead and improve efficiency.
- Given that commonality, what is different? and which level is the best place to reconfigure, to support that heterogenity? In this paper, it was inter-core level.


## 4. My Perspective (Optional)
- Target workload focused on traditional robotics workload, the application of the concept 'accelerator polymorphism' to modern robotics workload isn't straightforward. 
- While inter-core pipelining can be justified by scalability and communication locality, the necessity of intra-core ALU-level pipelining is unclear. A hybrid architecture with intra-core broadcast and inter-core systolic propagation could potentially reduce execution latency while preserving throughput and polymorphic capability.
- SRAM latency, is 1op/1stage/1cycle feasible?