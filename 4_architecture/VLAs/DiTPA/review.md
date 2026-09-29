---
title: DiTPA: A DiT-based Action Planner Accelerator Exploiting Action-Denoising-Multimodality Redundancy for Embodied Artificial Intelligence
ref: ISCA2026
date : 2026-09-28
PI : Fengbin Tu
level: review
status: draft
---

# TL;DR

# 1. Motivation
- Action Expert (Action Planner) is frequency-sensitive part of VLAs. However, modern implementation contains diffusion transformer, whose execution contains significant repetition (layers, diffusion iterations, ). 
- However, these repetition introduce three different levels of **redundencies**. (action redundancy, denoising redundancy, mumltimodality redundancy )

# 2. Past Method 
- Previously, software/hardware oriented optimization exploit these redundancies. 
1. Cambricon-D(ISCA2024): exploit iteration-level redendancy (compute the differential output across denoising step)
2. Ditto(HPCA2025): quantization + Cambrion-D
3. EXION(HPCA2025): exploit iteration-level redundancy (similarity of FFN result acorss iteration) , model-level redundancy(only compute big attention score-related computation)

# 3. Proposed Method 
- At the high level, DiTPA exploit 3 different levels of redandancy, directly incorporating them into hardware deisgn.

## 3.1. Observations

1. **Trajectory Redundancy:** Consecutive robot actions often exhibit small changes in position and orientation.
2. **Iteration Redundancy:** Attention and FFN outputs exhibit high similarity across adjacent denoising iterations.
3. **Multimodal Redundancy:** Different modalities have different lifespans, and many vision and language tokens remain unchanged across iterations.

## 3.2. Software-Level Optimizations

1. **Orientation-Conditioned Action Prediction:** Skip the next action inference and reuse the current action when the orientation change is below a predefined threshold.
2. **Alternating Denoising with Feature Reuse:** Identify low-impact denoising iterations through offline similarity and loss analysis, then reuse buffered Attention and FFN outputs instead of recomputing them.
3. **Calibrated Multimodal Approximate Computing:** Reuse features of unchanged modalities, including buffered K/V for attention calibration, while periodically performing full computation to limit accumulated errors.

## 3.3. Hardware Architecture

1. **Action Predictor:** Detect small orientation variations using simplified arithmetic and skip redundant action inferences with minimal hardware overhead.
2. **Reconfigurable PE Array:** Use hidden-size-dimension-first tiling and reconfigurable execution modes to maintain high PE utilization despite varying token lengths.
3. **Multimodal Scheduler:** Manage modality-specific feature buffering, reuse, and updates using lifespan-based scheduling, while detecting and skipping sparse attention columns with workload balancing.

# 4. Experiment

## 4.1. Workload 
LIBERO-Long 10 task x 50 configurations for each task, DiTA model 

## 4.2. Implementation
28nm, 0.88V, 500MHz 

**Evaluation**
- (SDC synthesis=> area), (Synopsys VCS, PrimeTime PX=> power, latency) 
- DRAM energy is seperately calaulated. 

## 4.3. Reported Results 
- Area, Power (based on post-synthesis estimated on-chip power + dram power for power, and post-synthesis netlist estimated area for area.) and compared to SOTA emboded AI computer.
- Success Rate => defense for performance degradation of approximate computing
- Main evaluation: Energy efficiency, Task execution time, Action frequency for GPU/EXION/Ditto/DiTPA
- Ablation: component study(incremental effect)
- Ablation: performance-accuracy trade-offs, threshold sensitivity.
- Ablation: different VLAs, Different Benchmarks, Token length increment sentitivity.
- FPGA+robot arm demo

# 5. Conclusion

# 6. My perspective 

- In trajectory level redundency => **can we compute action only when its accleration changes?** : 1. React when you need to (2026.9, based on image difference across timestep, they predict when the new action chunk computation is requried) 2. VLA-Corrector (when predicted position and real position different, perform corrective replanning)

- Weakness1. On-chip storage cannot natively contain all weight. Neverthless Dram spill/reload is not considered in latency(memory bottleneck), and power(additional dram access) computation. 

- Weakness2. Energy computation for baselines are unspecified.

- Weakness3. Latency computation depends on analytical model, who assumes that intended reuse can be captured by sram without considering its required capacity, assume ideal bandwidth without considering bank conflict/layout for DRAM/SRAM, 
