# DAC 2026 회고

DAC 2026에서 발표와 포스터를 마치고, 여러 세션을 듣고 많은 연구자를 만나며 연구적으로도 분명 배운 점이 있었지만, 제가 걷고 있는 길을 조금 더 멀리서 바라볼 수 있게 된 경험이었습니다.

## 1. Interaction: 다른 사람에게 나를 소개하는 데 필요한 것은 먼저 말을 걸 용기가 전부다

저를 전혀 모르고 아무런 connection도 없는 사람에게 먼저 다가가 저를 소개하는 일에는 생각보다 더 큰 용기가 필요했습니다. 제가 요청한 대화가 상대방에게 방해로 느껴질지, 저를 어떻게 바라볼지 두려웠기 때문입니다. 그래서 학회에 앞서 저를 소개하는 문장을 외워 가거나, 교수님께서 어떤 연구 분야와 방향성을 가지고 계시고 최근에는 어떤 연구를 하셨는지를 조사하는 데 꽤 긴 시간을 썼습니다.

하지만 막상 먼저 말을 걸고 저를 소개해 보니, 필요한 것은 화려한 기교나 communication skill이 아니었습니다. 제가 어떤 일을 해왔고 어떤 공부를 하고 있는지를 보여주는 저의 본질과, 먼저 말을 거는 한순간의 용기가 전부였습니다. 화려한 언변으로 제가 실제로 가지고 있는 것보다 더 높은 평가를 받으려고 하는 것은 저를 불안하게 만들고, 오히려 많은 시간을 잡아먹었습니다.

여전히 새로운 사람에게 reach하는 과정은 어렵습니다. 하지만 이번 경험을 통해 판이 깔리고 완벽한 기회가 생길 때까지 기다리기보다, 더 active하게 먼저 다가갈 수 있는 용기를 기를 수 있었습니다.

## 2. Presentation: 좋은 프레젠테이션은 하나의 큰 아이디어가 모든 detail을 품을 수 있어야 하고, 그것은 정말 어렵다

이번 학회에서는 물론 열심히 준비했지만, 제가 발표한 프레젠테이션에서도 부족함을 많이 느꼈습니다. 다른 presentation들을 보면서도 좋은 presentation과 그렇지 않은 presentation 사이의 확연한 차이를 느낄 수 있었습니다.

아래에서 다룰 Qualcomm keynote는 general한 큰 문제에서 시작해, 그 문제의 구성 요소와 bottleneck을 찾아내고, 그 안에서 찾을 수 있는 기회들을 설명한 뒤 마지막에는 다시 처음의 큰 문제로 돌아왔습니다.

비록 이 프레젠테이션은 굉장히 general한 아이디어를 다루고 있었지만, 이를 뒷받침하는 example과 설명은 re-placement를 다룰 때 실제 chip layout을 보여주는 것처럼 매우 구체적이었습니다.

이러한 방식은 연구를 소개하는 presentation에도 적용될 수 있을 것입니다. 개별 연구에서 풀고자 하는 문제는 훨씬 더 specific하고 작은 문제이지만, 그 context 안에서 같은 구조를 적용할 수 있다면 detail에 잠식당하지 않으면서도 너무 추상적이지 않은 발표를 만들 수 있을 것입니다.

하지만 이것은 정말 어려운 일이며, 아직도 많이 배워야 할 부분이라고 느꼈습니다.

## 3. Technical Insight: 결국 모든 것은 architectural decision을 더 적절하게 내리기 위함이다

기술적인 관점에서 가장 크게 얻은 것은 현재 hardware industry가 어떤 문제를 마주하고 있고, 제가 해왔던 연구가 그 흐름 속 어디에 위치하는지에 대한 관점이었습니다. 이 부분은 Qualcomm keynote를 중심으로 여러 세션에서 공통적이고 반복적으로 언급된 내용이었습니다.

오늘날 workload와 intelligent device는 빠르게 다양해지고 있습니다. Workload의 nature는 AR/VR부터 distributed LLM serving까지 극과 극의 scale을 가지고 있습니다. 또한 data center, edge AI, autonomous driving 등의 production environment에서는 서로 극단적으로 다른 requirement가 요구됩니다.

이에 대응하기 위해서는 product를 specialize하거나 완전히 새롭게 만들어, 굉장히 다양한 product를 빠른 시간 안에 deploy해야 한다는 global challenge가 존재합니다.

하지만 이 일은 어렵습니다. 단순한 scaling이 아니라 각 requirement와 scale에 맞는 architecture를 사용해야 하며, 따라서 common IP를 재사용하거나 parameterize하는 것만으로는 충분하지 않습니다.

문제는 architectural decision에 대한 검증 과정과 feedback path가 매우 느리다는 것입니다. 이 때문에 하나의 architectural decision에 필요한 비용이 매우 크고, 최적의 판단을 내리는 일도 극도로 어렵습니다.

사람의 architectural idea가 silicon에서 검증되기까지는 긴 과정이 필요합니다. RTL을 변경하면 verification과 SoC integration이 필요하고, 이후 synthesis부터 timing closure까지 오랜 기간의 manual human effort가 요구됩니다. 이 과정에는 많은 computing demand와 manual effort가 필요합니다.

다르게 말하면, architectural idea를 제시하는 일은 비교적 짧은 시간 안에 이루어지지만, 그 idea가 silicon-ready product로 발전하기까지는 너무 많은 시간이 걸립니다. 따라서 처음 보기에 좋은 아이디어가 실제로도 유효한지를 알아내는 것은 어렵습니다.

이것은 마치 안개 속에서 산길을 찾는 것, 또는 엄청나게 멀리 떨어진 과녁을 향해 다트를 던지는 것과 비슷합니다. 지금의 선택이 큰 효과를 불러올 수 있지만, 당장은 그 효과를 확인하기 어렵습니다. 막다른 길에 도착하거나 다트가 과녁에 꽂힌 결과를 확인하기까지 오랜 시간과 노력이 필요하기 때문입니다.

이 어려운 문제를 어떻게 해결할 수 있을까요? 크게 세 가지의 서로 다른 접근법이 있을 것입니다.

1. **Accelerate**
   과녁판이나 막다른 길까지 더 빠르게 달려가는 것입니다. Traditional silicon flow를 algorithmically 가속하거나, 특정 hardware platform에서 가속하는 방식입니다.

2. **Intermediate feedback**
   산길 중간중간에 표지판을 설치하거나, 다트의 궤적을 보고 점수를 예측하는 것입니다. Silicon까지 도달해 완전히 정확한 결과를 보기 전에, 더 제한된 정보를 이용해 early stage에서 feedback을 주는 방식입니다.

3. **Automate**
   전 과정에서의 human effort를 최소화하는 것입니다. 첫 번째 접근에서 최적화하는 tool flow와는 별개로, 사람이 직접 개입해야 하는 bottleneck을 줄이는 방식입니다.

이 세 가지 방식은 서로 orthogonal하며 동시에 적용될 수 있습니다. 그리고 하나의 공통된 목표를 가집니다.

> Architectural decision에 필요한 비용을 낮추어, 더 적절한 판단을 빠르게 내릴 수 있게 하는 것.

Qualcomm keynote에서는 이 목표를 human insight와 silicon 사이의 **reasoning gap**을 줄이는 것으로 표현했습니다.

개별 연구만 보았을 때에는 완전히 다른 문제를 해결하는 것처럼 보입니다. 하지만 조금 더 멀리서 바라보니, 정말 많은 연구가 이 하나의 목표를 향해 가고 있다는 점이 인상적이었습니다.

제가 하는 연구는 이 중 두 번째인 intermediate feedback에 가깝습니다. 최종 silicon implementation까지 진행하기 전에 제한된 정보와 더 높은 abstraction level에서 design을 검증하고 평가함으로써, 더 좋은 architectural decision을 더 이른 시점에 내릴 수 있도록 하는 것입니다.

이번 DAC를 통해 아직 모르는 것도, 배워야 할 것도 너무나 많다는 것을 다시 한번 느꼈습니다. 그래도 이런 문제를 조금씩 이해하고 해결해 나가는 과정은 분명 저에게 재미있는 일인 것 같습니다. 앞으로도 눈앞의 문제에 너무 파묻히지 않고, 더 큰 흐름 속에서 제가 하는 일이 어디에 놓여 있는지를 생각하며 제 방향을 찾아가고 싶습니다.



# Reflections on DAC 2026

After completing my presentation and poster session at DAC 2026, attending many sessions, and meeting numerous researchers, I certainly learned a great deal academically. More importantly, however, the experience allowed me to step back and look at the path I am taking from a broader perspective.

## 1. Interaction: All it takes to introduce yourself is the courage to start a conversation

Approaching someone who did not know me and with whom I had no prior connection required more courage than I had expected. I was afraid that my request for a conversation might feel intrusive or that the other person might judge me negatively.

Before the conference, I spent a considerable amount of time memorizing how to introduce myself and researching the areas, research directions, and recent work of the professors I hoped to meet.

However, once I actually approached them and introduced myself, I realized that what I needed was not an impressive technique or exceptional communication skill. What mattered was the substance of what I had done and studied, together with the courage required for that single moment of starting the conversation.

Trying to present myself more impressively than what I had genuinely accomplished only made me anxious and consumed even more of my time.

Reaching out to new people is still difficult for me. However, this experience gave me the courage to be more active instead of waiting for the perfect setting or opportunity to appear.

## 2. Presentation: A good presentation needs one central idea that can hold every detail, and that is extremely difficult

Although I prepared diligently for my presentation, I still noticed many areas where I could have done better. Watching other talks also made the difference between an effective presentation and an ineffective one very clear.

The Qualcomm keynote discussed below began with a broad, general problem. It then identified the components and bottlenecks within that problem, explained the opportunities that could emerge from them, and finally returned to the original big picture.

Although the presentation targeted a very general idea, the examples and explanations supporting it were highly concrete. For instance, when discussing re-placement, the speaker showed an actual chip layout.

I believe the same approach can be applied when presenting an individual research project. The problem addressed by a single research project is much more specific and smaller in scope. Still, if the same structure can be applied within that context, the presentation can avoid being overwhelmed by details without becoming overly abstract.

Achieving that balance is extremely difficult, and it is something I still have much to learn about.

## 3. Technical Insight: Ultimately, it is all about making better architectural decisions

My biggest technical takeaway was gaining a clearer view of the challenges currently facing the hardware industry and where my own research fits within that broader landscape. This theme appeared repeatedly across several sessions, particularly in the Qualcomm keynote.

Today, workloads and intelligent devices are rapidly diversifying. Workloads span radically different scales, from AR/VR to distributed LLM serving. Production environments such as data centers, edge AI systems, and autonomous vehicles also impose drastically different requirements.

To respond to this diversity, the industry faces the global challenge of quickly deploying a wide range of specialized, or entirely new products.

However, this is difficult. Meeting different requirements at different scales requires more than simple scaling. Reusing common IP or parameterizing an existing design is often insufficient. An appropriate architecture must be chosen for each requirement and scale.

The problem is that the validation process and feedback path for an architectural decision are extremely slow. As a result, each architectural decision is costly, and finding the optimal choice becomes exceedingly difficult.

There is a long path between a human architectural idea and its validation in silicon. Changing the RTL requires verification and SoC integration, followed by synthesis, timing closure, and many other steps that demand significant computation and sustained manual effort.

In other words, proposing an architectural idea can happen relatively quickly, but developing that idea into a silicon-ready product takes far more time. This makes it difficult to determine whether an idea that initially appears promising will actually prove effective.

This is similar to finding a path through a mountain covered in fog, or throwing a dart toward a target located extremely far away. A decision made now may have a significant impact, but its effect cannot be observed immediately. Reaching the dead end of a path or finally seeing where the dart lands requires a great deal of time and effort.

How can this difficult problem be addressed? I see three different approaches.

1. **Accelerate**
   Reach the target or the end of the path more quickly. This means accelerating the traditional silicon design flow algorithmically or using a specialized hardware platform.

2. **Intermediate feedback**
   Place signposts along the mountain trail or predict the score by observing the trajectory of the dart. Instead of waiting for a fully accurate result from silicon, this approach provides feedback at an earlier stage using more limited information.

3. **Automate**
   Minimize the human effort required throughout the process. Separate from accelerating the tool flow itself, this approach reduces bottlenecks that require direct human intervention.

These three approaches are orthogonal and can be applied simultaneously. They also share one common goal:

> To reduce the cost of architectural decisions so that better decisions can be made more quickly.

The Qualcomm keynote described this goal as reducing the **reasoning gap** between human insight and silicon.

When viewed individually, the research projects presented at the conference seemed to address completely different problems. From a broader perspective, however, it was striking to see how many of them were moving toward this same goal.

My own research is closest to the second approach: intermediate feedback. By validating and evaluating designs with limited information and at a higher level of abstraction—before proceeding to final silicon implementation—it aims to support better architectural decisions at an earlier stage.

DAC reminded me once again how much I still do not know and how much I still have to learn. Nevertheless, I genuinely enjoy the process of gradually understanding and solving these problems. Moving forward, I hope not to become too absorbed in the problem directly in front of me, but to continue thinking about where my work belongs within the broader landscape as I find my own direction.
