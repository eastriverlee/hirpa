# 학습 패러다임: 처음부터 GAN-like / self-evolving 사전학습

**상태**: 방향 결정, 세부 설계 저충실도 (low fidelity) — 대화 필요

## 아이디어

일반 MLE(next-token prediction) pretrain 이후 self-play 파인튜닝을 얹는 **"경로 X"가 아닌**, 사전학습 자체를 **두 역할(또는 둘 이상) 적대/협력** 구조로 처음부터 돌리는 **"경로 Y"** 선택.

## 왜 경로 Y인가

- "완전히 새로운 것을 만들고 싶다"는 프로젝트 동기와 직결
- 연구적으로 미개척 (대부분의 self-play 연구는 post-training)
- 실패 확률 높지만 학습 가치 큼 — 실패 자체가 통찰

## 현재 저충실도 상태

다음이 아직 결정 안 됨:
1. **구조 (몇 개의 에이전트/네트워크?)**
   - 2-role: Generator + Discriminator (고전 GAN)
   - 2-role: Proposer + Solver (Absolute Zero 계열)
   - 3-role: Proposer + Solver + Judge (Multi-Agent Evolve)
   - 1-모델 multi-role (역할 전환)
2. **학습 신호**
   - 분포 매칭 (진짜 텍스트 vs 가짜 텍스트 구분)
   - 검증 가능 정답 (코드 실행, 수학) — char-level 사전학습엔 부적합
   - 자기 판정 reward
   - 혼합
3. **역전파 경로**
   - 텍스트는 이산 → 고전 GAN backprop 불가
   - RL (REINFORCE/PPO) from scratch는 매우 불안정
   - Gumbel-Softmax? Straight-through? 연속 임베딩 공간에서 판정?
4. **커리큘럼**
   - 쉬운 것부터 어려운 것으로 진화?
   - Proposer가 난이도 조절?
5. **초기화 문제**
   - 완전 랜덤에서 시작하면 서로 noise만 주고받음
   - 초기 "kickstart" 단계가 필요한가 (짧은 MLE 워밍업?)

## 관련 선행 연구

| 이름 | 연도 | 시사점 |
|---|---|---|
| **ScratchGAN** | 2019 | 처음부터 텍스트 GAN pretrain 가능하지만 MLE 수준만 |
| **SPIN** | 2024 | post-training에서 자기 vs 이전 자기 |
| **Self-Rewarding LM** | 2024 | 한 모델이 생성 + 보상 |
| **Absolute Zero Reasoner** | 2025 (NeurIPS spotlight) | 데이터 0개, proposer+solver self-play. 단 검증 가능 과제만 |
| **Multi-Agent Evolve (MAE)** | 2026 | 한 LLM에서 3역할 분리, RL co-evolve |
| **Generative Adversarial Reasoner (GAR)** | 2026 | 가장 "GAN-like" — reasoner vs discriminator RL |

## 우리 상황의 제약

- 0.5-0.8B 파라미터
- Colab (무료 T4 또는 Pro A100/L4)
- 처음부터 사전학습 + char-level 토큰 (시퀀스 매우 김)
- 2-5B 토큰 예산 (Chinchilla 미달)
- 학습/이해 목적 (production 아님)

## 열린 질문 (대화로 결정)

1. "GAN 같은 느낌"의 핵심은 어디? — **두 네트워크의 적대성**? **co-evolution**? **데이터 없이 자기 생성**? **판정 신호로 학습**?
2. 완전 랜덤 초기화에서 시작? 아니면 아주 짧은 MLE kickstart(수백만 토큰)로 "말이 되기 시작하는 지점"부터?
3. Discriminator가 해야 할 일은? (진짜 텍스트 vs 가짜 구분? 의미적 일관성? 특정 속성?)
4. 리워드 해킹/mode collapse 방지 장치는?
5. 어떻게 학습됐다고 "판단"할 것인가 — loss 외의 신호?
