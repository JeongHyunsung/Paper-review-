---
title: Characterizing Vision-Language-Action Models across XPUs: Constraints and Acceleration for On-Robot Deploymen
ref: ICML 2026
date : 2026-10-10
PI : Jinyu Gu
level: review
status: draft
---

# TL;DR

# 1. Motivation
- Lack of system-level understanding of state-of-the-art VLA models, with a combination of edge hardware platforms.
- Building on this analysis, propose DP-cache, V-AEFusion.

# 2. Past Method 
1. Acceleration method 
- redundancy reduction (skip unnecessary layers/activations/computation step)
- algorithmic efficiency (reduce diffusion step by knowledge distillation, lightweight backbones)
- system-level pipelining (pipeline observe-infer-act)
- speculative inference (reduce the sequential denoising overhead for VLM decoding/diffusion sampling)

# 3. Proposed Method 
## 3.1. Model-Hardawre combination analysis board.
=> Action expert was memory-bounded, and occupies about 70% of inference time.

## 3.2. DP-cache 
redundency across denoising step: if activations are simillar, reuse 

## 3.3. V-AEFusion
Pipelining VLM/Action expert. 

**denoising step 6-10 use recent observation => therefore, observation-to-action latency path decrease.



# 4. Experiment

## 4.1. Workload 

## 4.3. Reported Results 


# 5. Conclusion

# 6. My perspective 

- Given the context of SnapFlow (one-step action generation), is this analysis still meaningful?
- DP cache, (denoising iteration level redundancy, isn't it proposed in DiTPA or even previous work?)
