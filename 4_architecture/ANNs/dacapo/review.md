---
title: DACAPO: Accelerating Continuous Learning in Autonomous Systems for Video Analytics
ref: ISCA2024
date : 2026-10-13
PI : Jongse Park
level: review
status: draft
---

# TL;DR

# 1. Motivation
Conventional continous learning system overlooks concurrent compute needs for labeling/compute, rely on GPUs in server, motivates algorithm-hardware co-designed approach 

- 1. start with datacenter GPU => edge GPU (show that current SOTA system cannot efficiently deploy it! )
- 2. workload characterization : (why time-multiplexing is suboptimal => why dedicated accelerator is suboptimal: becasue portion of each kernels differs based on hyperparameters)
- 3. dynamic precision opportunity 


# 2. Past Method 
Ekya: runs on multi-GPU edge server 
RECL: offload retraining computations to cloud.

- 3 challenges
1. Higher efficiency 
2. Flexible, Dynamic scheduling / assignment of workload 
3. resource-accuracy trade off.


# 3. Proposed Method 

## 3.1. Overall workflow 
1. System initialization (initialized with pre-trained student/teacher model )
2. Performance estimation (evaluating which precision configurations results in reasonable performance)
3. Offline spatial resource allocation (calculate required number of rows for B-SA to process inference)
4. Online temporal resource allocation (T-SA use time multiplexing to process labeling/retraining)




# 4. Experiment

## 4.3. Reported Results 

# 5. Conclusion

# 6. My perspective 

- This paper mirrors the key motivation: VLA inference typically rely on power-hungry GPUs even though robot's ideal deployment scenario is edge, and low utilization is caused by small sequence length in the action expert. / Data movement characteristics of VIT/VLM/AE differs & Portion of VIT/VLM/AE changes based on their hyperparameters (frequency for multi-modal context/action expert) / finally, dynamic precision opportunity also exists on VLAs and actively used for model compression. (However, runtime-flexible precision is motivated by simultaneous training/inference of different models.)

- So, at the same time, it gives us useful starting point. : using BFP(block floating point for hardware quantization), use ScaleSim for performance evaluation, and flow of overall logic of paper.
