---
title: MIXFOLD: SUB-4-BIT MIXED-PRECISION LLM INFERENCE VIA OUTPUT-CHANNEL GROUPING ON MOBILE NPUS
ref: Vinnam Kim
date : 2026-11-25
PI : 
level: review
status: draft
---


# 1. Motivation 
sub 4-bit quantization memory saving do not tranalate into faster decoding. mixed-precision prevents efficient usage of matrix units.

# 2. Past Method 
## 2.1. Improve model performance
- better datatype (perfectly symmetric 2-bit, 3-bit weights)
- mixed-precision (finer-grained algorithm space)

## 2.2. Algorithm side
% output-channel-group-wise MP allows more fine-grained algorithm space optimziation relative to layer-wise MP. => need for fine-grained mixed-precision configuration finding.


## 2.3. Software side 
% however, its footprint gain does not translate into faster execution in **mobile NPU**, because i) translation from 2,3 bit to 4 bit(native) performed on vector unit, but its throughput 1% or 0.1% of matrix unit. => need for **NATIVE EXECUTION** of perfectly symmetric quantization schema

## 2.4. Background

### 1. Integer MMA execution 
X = Sa(X-Za) W = SwW
Y = sum(XW) = SwSa * (sum(XqWq) - Za * sum(Wq)) 

Yq = Y/Sy + Zy = SwSa/Sy * (P - Za*sum(Wq)) + Zy

### 2. Qualcomm hexagon NPUs
composed of 
i) MMA(matrix unit): 4WA16, W2A16, FP16 .. native, 32X32 systolic (output stationary) array.
ii) 

# 3. Proposed Method 





# 4. Experiment

# 5. Conclusion

# 7. My Perspective

- 1. reduction dimension k 로 32 element 씩 tiling 되는데, 이 방향으로도 mixed precision 을 사용하면 more finer-grained 최적화가 가능하지 않을까 ? <- first blocker: Output stationary 의 benefit 을 유지하려면, accumulator 가 시간에 따라 해당 값을 누적해서 마지막에 한번만 flush 해야 하는데, mixed precision 의 서로 다른 scale 로 곱해진 partial sum 들을 accmulation 하면, 문제가 됨. <- 그렇다면 same scale 을 강제하고, finer-grained Mixed precision setting 을 QAT 로 학습시키면 어떨까?
=> output channel-group wise 로 하든, tilewise 로 하든 MP 에서 best configuration 을 찾는 문제는 global challenge 인듯. 

- 2. 왜 qualcomm 은 output stationary 를 선택했을까? 기본적으로 output stationary systolic array 는 input 에는 (batch 혹은 reduction 이 아닌 다른 차원) 이 unroll 되고, weight 에는 (reduction 은 temporally mapping 되고, 그 외의 차원이 spatially mapping 되는데), GEMV 연산이 대부분인 llm decode 에서 output stationary systolic array 는 ideal utilization 이 1/T 인데. 
대체 왜 output stationary 라는 설계 선택을 했을까? <- 개발 당시에는 batch size 가 1이어도 convolution 이나, BERT 같은 encoder model 에서는 input channel 이나, 
