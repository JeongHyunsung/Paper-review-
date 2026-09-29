# 07.29: Keynote (Qualcomm CTO: baaziz achour)

## presentation 
10/10 
: 큰 문제에서 시작해서, 점점 더 specific, detail 들을 설명하고, 다시 큰 문제로 돌아옴. 어떤 문제가 challenging 하고, 그 문제에서 subchallenge 는 무엇이며, 그걸 해결하기 위해선 어떤게 필요하고, 어떤 부분에 기회가 있는지, 이 기술적 수요와 기회라는 하나의 큰 아이디어가 presentation 을 관통.
: 아이디어들이 유기적으로 연결되며, technical density 가 높음 (example, figure 들 하나 하나가 quality 가 정말 높음)

## memo

: Intellectual device is increasingly diversifying, central challenge is to rapidly adjust the products to the changing workloads.
=> Important thing is: securing common IPs across broad scales(from AR to Datacenters), and broad functionality.

Challenge. each production environment requires different objective (latency/throughput/robustness) 
=> even though we have the selection of common IPs, different architecture and integration is forced to meet this requirements.

And this adaptation triggers huge wor: load flows (design verification, P&R)

How to rapidly evolve existing SoC to make new product? 
Timing closure, ... ex, takes 3 month with human guidance to make this design valid.

Base RTL  : RTL changes, verifying and integrating RTL,
RTL changes : design verification, SoC integration
implementation : Floorplanning, 

Challenges: 
ex. 
1.thermal vs PDN (power delivery network) trade-offs. 
2.thermal vs SIPI(signal integrity) vs mechanical stress 
where can innovate? : 
1.tools that can adjust multiobjective optimiation (handling complex trade-offs.)
2.Tools that can parametrize these multiphysics.

where need innovation? =>>>>>>>>> Resaoning gap. (changing design to meet new requirement takes months to make sure its validity and practicality.)
All is about reducing the gap between human insight(idea) into silicon.

1. RTL PPA analysis and customization 
2. Core IP ad SoC architecture analysis and optimization
3. RCA and debug synthesis recipe 
4. SoC floorplan reshaping and placement (such as some IP need more area!)
5. PnR recipe and tech retarget 
6. Package multiphysics 3DIC DFT 

7. GenAI for design collecteral agentic AI for flow orchestration 
8. EDA algorithms runtime and compute reduction

# 07.29: Why people need CPU again? 
## presentation 
1/10 
: detail 들을 외워서 나열하고, CPU GPU 를 customer 입장에서 리뷰하는 정도에 머물러 있음. 
: presentation 의 주요 아이디어는 CPU 가 왜 더 agentic workflow 에 다시 emerge 하는가인데, presentation 의 대부분은 customer 입장의 얕은 기술적 리뷰. 

## memo 
CPU is not just an host for GPU, its functionality is not restricted to hosting GPUs.

# 07.29: Research Session, 

## memo
**RAG in heterogeneous mobile architecture**
RAG : workload nature is heterogeneous 
Mobile system : architecture nature is heterogeneous

**Learning the why










