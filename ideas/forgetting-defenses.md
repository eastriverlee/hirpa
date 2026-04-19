# 망각 방지 메커니즘 — EWC와 뇌의 비교

**상태**: 아카이브 (2026-04-19). HIRPA 채택 여부는 학습 단계에서 증상 관찰 후 결정.

## 배경

*Choudhary & Kandoi 2026 (IJTRP "Artificial Brain")* 논문이 "synaptic tagging (EWC)"을 catastrophic forgetting 방어 기법 중 하나로 제시. EWC는 **Kirkpatrick et al. 2017 PNAS** 원논문 기법이며 이름만 생물학에서 빌린 것. 실제 뇌의 망각 방지는 **여러 층의 메커니즘 합작**.

## EWC (Elastic Weight Consolidation)

Task A 학습 후 Task B를 배울 때, A에서 중요했던 weight의 변화를 penalize:

$$L_{\text{total}}(\theta) = L_B(\theta) + \sum_i \frac{\lambda}{2} F_i (\theta_i - \theta_{A,i}^*)^2$$

- $F_i$: Fisher Information Matrix 대각 성분 — Task A loss가 weight $i$ 변화에 얼마나 민감한지.
- $\theta_{A,i}^*$: Task A 끝났을 때 수렴한 weight 값.
- 직관: 각 weight가 자기만의 quadratic spring으로 $\theta_A^*$에 묶이고, stiffness가 중요도 ($F_i$).

**변형**:
- Online EWC (Schwarz 2018): task 경계 없이 Fisher 누적.
- Synaptic Intelligence (Zenke 2017): 학습 중 weight trajectory로 중요도 계산 (Fisher 없이 path integral).

**한계**:
- Fisher는 한 번 계산 후 고정 — 뇌의 동적 태그와 다름.
- 과다 task 누적 시 weight가 "잠금" 상태 → 신규 학습 악화.
- 경험적으로 **replay buffer가 EWC보다 자주 이김** (Chaudhry et al. 2018 NeurIPS).

## 실제 뇌의 망각 방지 (7가지)

### 1. Synaptic tagging & capture (STC)

Frey & Morris 1997 *Nature*. Early-LTP가 시냅스에 local tag 형성 → 세포체가 만든 plasticity-related proteins(PRPs)를 **태그된 시냅스만 capture**해서 late-LTP로 전환. 태그는 **transient** (분~시간).

EWC의 원조 생물 개념이지만 **태그가 일시적**이라는 점에서 EWC와 결정적으로 다름.

### 2. Complementary Learning Systems (CLS)

McClelland, McNaughton & O'Reilly 1995 *Psychol. Rev.*

- **Hippocampus**: 빠른 one-shot, sparse/orthogonal 표현으로 interference 최소화.
- **Neocortex**: 느린 distributed, interference 취약.
- Sleep replay로 hippocampus→cortex interleaved training → 수 주~수 개월에 걸쳐 systems consolidation.

### 3. Sharp-wave ripples + NREM replay

NREM sleep 중 hippocampus place cell이 낮 경험을 7~20배 속도로 재생. Slow oscillation이 hippocampus↔cortex 대화 조율. Replay 중에만 cortical weight 서서히 업데이트.

### 4. PKMζ 유지

장기 기억된 시냅스는 PKMζ kinase가 지속적으로 활성. PKMζ inhibitor (ZIP) → 수 주 된 기억도 소거 (Sacktor 2011). 망각 방지 = **active maintenance**이지 정적 보존이 아님.

### 5. Sparse coding + pattern separation

Dentate gyrus(DG) <1% active. 비슷한 경험을 서로 다른 뉴런 집합에 encoding → 중첩 최소화. Adult neurogenesis로 새 뉴런 할당 → 기존 회로 보호.

### 6. Metaplasticity

최근 활동 이력이 향후 plasticity 규칙을 바꿈. 이미 강화된 시냅스는 추가 강화 어려움 (saturation, self-limiting). BCM theory의 sliding threshold — homeostatic regulation.

### 7. Reconsolidation

기억 회상 시 labile 상태로 복귀 → 재안정화 필요. 이 window에서 수정 가능. EWC에 대응 개념 없음 (고정 $\theta^*$ 가정).

## HIRPA 대응 현황

**이미 갖춘 것**:
- CLS의 fast/slow 분리: Hebbian `H` (fast) vs `W_v` (slow) — M2a/M2d.
- Replay-via-distillation: `W_v += α · mean(H)` — hippocampus→neocortex transfer 유사.
- Fast weight decay: `H ← (1-β)·H` — early-LTP 유지 실패와 유사.
- Shallow slot reset: DG turnover의 약한 아날로그.
- 8개 slot × 다른 timescale: sparse 분화의 약한 아날로그.

**없는 것**:
- **EWC-style Fisher regularization**: slow weight (W_v 등)가 새 data에 과적합해 옛 knowledge 날아가는 것 방어 없음. 현재는 gradient clip만.
- **진짜 replay buffer**: 우리 sleep은 distillation이지 과거 샘플 재생이 아님.
- **Reconsolidation / metaplasticity**: slot 재방문 시 plasticity 규칙 조정 없음.

## 채택 여부

**보류** — 증상 기반 처방. Phase 2→3 전환이나 multi-domain 학습에서 Phase 1 능력이 붕괴하면 그때 도입 검토.

우선순위:
1. **Replay buffer** (small): 경험적으로 EWC보다 강력. 구현 단순.
2. **Online EWC** or **Synaptic Intelligence**: task 경계 없이 동작. 1번으로 부족할 때.
3. **Metaplasticity** (sliding threshold): BCM-style. 장기적 ablation 대상.

## 관련 연구

- Kirkpatrick et al. 2017 PNAS — EWC 원논문.
- Frey & Morris 1997 Nature — STC 가설.
- McClelland et al. 1995 Psychol Rev — CLS theory.
- Zenke, Poole & Ganguli 2017 ICML — Synaptic Intelligence.
- Chaudhry et al. 2018 NeurIPS — rehearsal > EWC 경험적 비교.
- Schwarz et al. 2018 ICML — Online EWC (Progress & Compress).
- Sacktor 2011 — PKMζ 유지 메커니즘.
- Redondo & Morris 2011 — STC review.
