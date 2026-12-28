---
title: PhaseWeave: Phase-Aware Execution on Heterogeneous Chiplet Architectures for Datacenters
ref: ISCA2026
date : 2026-11-09
PI : Jovan Stojkovic
level: review
status: draft
---

# Reversed
1. Observation of mismatch between heterogeneous Datacenter workloads <-> Homogeneous CPU server.
2. Asking, how workload's computation behavior differs in terms of causes(3 sources) and frequences(phase)
3. Profile how these metrics(IPC/LLCmiss/IO/Syscalls) differ, across 3 sources mentioned, across hardware variables(sensitivity analysis)
4. Define the baseline CPUs that can composed and sclae to multi-chiplet system. (4 base types)
5. Then, how to predict thread's next epoch's beneficial chiplets, which objective should be prioritized during next 1 epoch execution? 
6. Examine multiple algorithms, and when we decide, we should justift its selection. (why the other is suboptimal)




# 1. Motivation 

## 1.1. Background 
Datacenter application is build on microservice (decomposition of applicaions into ~~) architectures. 

Microservices introduce different computaitonal characteristics, for example, cache (memory-intensive), frontend (network-intensive), backend (compute-intensive such as AI) 

## 1.2. Motivation 
Different characteristic of microservices, and datacenter tax(additional overhead from encryption, serialization, ..), Different internal structure of individual microservice introduce **Phase-based execution property**

And this phase-based exeuction introduces hardware-sensitive execution. 
- Compute intensive GEMM: benefit from high core-frequency, wide issue width
- Memory Bounded deep copy: limited by memory bandwidth 
- Network heavy phase RPC request handling, depend on I/O latency and efficienct data movement.

As a result, hardware resources are underutilized (compute demand < memory/network demand)/ under-provisioned (compute demand > memory/network demand)


# 2. Past Method 


# 3. Proposed Method 

## 3.1. Heterogeneous chiplet-based cpus

- 4 types of chiplet: high-compute, fast-memory, near-network, low-power chiplets.

### 1. High-compute chiplet 
- high clock frequency, wide issue width, large reorder bufferes(RoB), large load/store buffers(LSQ)
- wide SIMD/vector and TAGE branch predictor.
- larger LLC / lower off-chip memory bandwidth 
- without networking interface 

### 2. Fast-Memory Chiplets
- Narowwer pipelines and lower core frequencies
- Attached to larger number of high-bandwidth memory channels & stacked DRAM interfaces 

### 3. Near-network Chiplets
- 1+ NICs directly into the die
- smaller cache, reduced-width vector units
- moderate DRAM bandwidth 

### 4. Low-power Chiplets 
- smaller private caches, slower, low-power DRAM channels
- no NICs, Vector units for low-power

## 3.2 Chiplet based architectures 
### 1. Unified Memory and Allocation Policies 
- NUMA(Unified Physical address space, each chiplet connects to dedicated DRAM capacity.)
- Initial placement is local (to chiplet), but NUMA-like page migration policies migrate hotpages.

### 2. Cache Coherence
- Two level MESI protocol, maintains intra-chiplet directory and inter-chiplet directory 
**MESI protocol** modified/exclusive/shared/invalid




## 3.3. Phase-aware execution framework 

### 3.3.1. Hardware-based phase predictor
- to predict next best chiplet to execute current thread. 
- determination of duration of single epoch is trade-off between execution granularity and migration overhead.

#### Migration overhead vs Execution Granularity 
Cons: inter chiplet cache access (pronounced on early-epoch)
Cons: sending the context of thread
Pros: reducing workload-hardware mismatch, reducing underutilization/under-provisoning (if their prediction is correct.) (100micro was best!) 

**Random Forest** was the Pareto dominates others in Accuracy-Hardware resource grid.
- and this is implemented using Decision Storage storing internal node and leaves of Random Forest.
- decision is pointer-traicing until leaf node.
-> negligible in cost(energy&area) & not in critical path on application(latency)

### 3.3.2. Benefit-aware migration algorithm
Migration should be decided carefully, bacause if we migrate into heavily loaded chiplet, resulting in queuing delay.
- OS is responsible for thread scheduling, and based on prediction result from Phase predictor, OS see recommendation through dedicated MSR, using algorithm, determine migration. 





# 4. Experiment

# 5. Conclusion

# 7. My Perspective

- Beyond Heterogneous-specialized architectures, how about well-consolidated homogeneous architectures, such as MorphaCore? 
- In real datacenter, they internally have inter-node heterogenity. Is this always better to exploit heterogeneity at inter-chiplet level? (not intra-core level or inter-node level?)

- Phase "prediction" unit seems to be trained to categorize phase, not predict next phase.


