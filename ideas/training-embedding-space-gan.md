# 학습: Embedding-Space Adversarial (GAN-like)

**상태**: 설계 중 — 아키텍처가 embedding 공간에서 돌아간다는 결정이 이 학습 방식을 자연스럽게 만듦

## 왜 이것이 큰 장점인가

### 기존 텍스트 GAN의 근본 문제

- Generator → 이산 토큰 (argmax / sample) → Discriminator
- `argmax`는 미분 불가능 → gradient가 G로 흐르지 못함
- 우회: REINFORCE / PPO / Gumbel-Softmax → 모두 분산 크고 불안정
- 역사적 결과: "Language GANs Falling Short" (Caccia et al., ICLR 2020) — 대부분의 text GAN이 MLE에 못 미침
- ScratchGAN(2019) 수준이 한계 (MLE와 비슷)

### 이 아키텍처가 해결하는 방식

모델의 입출력이 **연속 embedding 벡터** (`v_0`)이므로:

```
Generator G → v_0^G (continuous) ─┐
                                   ├──→ D → scalar
Encoder E(real chars) → v_0^E ─────┘
```

- 이산화(argmax) 없음 → **gradient가 그대로 흐름**
- 표준 GAN 학습 루프 그대로 사용 가능 (WGAN-GP, spectral norm 등)
- 고전 GAN 테크닉의 안정화 기법 전부 이식 가능

### 문자(char) 복원은 언제?

- 내부 동역학(턴 주고받기)은 embedding 공간에서만 진행
- 사람이 읽어야 할 때만 decoder D_c(`v_0`) → chars
- 학습 중에는 문자 복원 거칠 필요 없음 → gradient chain 깨뜨릴 필요 없음

## GAN 구조 옵션 (결정 필요)

### Option I. Single-utterance G vs D
- Encoder E: 실제 대화의 각 발화 → embedding 분포 정의
- G: 노이즈 / 대화 맥락으로부터 embedding 생성
- D: (real E(x)) vs (fake G(z))
- 장점: 고전적 GAN 구조 그대로
- 단점: 대화의 turn-to-turn 일관성 판단이 약함

### Option II. Dialogue-flow G vs D
- D는 embedding **시퀀스** (턴 주고받기)를 입력으로 받아 "진짜 대화인지" 판정
- G는 대화 모델 — 턴별로 embedding 산출
- 장점: 대화 일관성이 학습 신호
- 단점: D가 더 복잡해짐

### Option III. 두 generator + 공유 D (self-play 스타일)
- 모델 A, B가 서로 대화 (각자의 메모리 어레이)
- D는 A/B 아무것의 발화든 real vs fake 판정
- 둘 다 D를 속이려 함 → co-evolve
- 장점: "두 명 대화" 설계와 직접 맞물림
- 단점: A/B 동시 학습, 수렴 어려울 수 있음

### Option IV. A vs B (discriminator 없음, 직접 적대)
- A는 B가 못 풀 발화를 생성, B는 이해·응답
- Absolute Zero Reasoner 계보
- 장점: self-contained
- 단점: "이해했다"의 신호를 뭘로 정의할지가 어려움 (verifier 필요)

### Option V. 협력적 self-play (non-adversarial)
- A, B가 대화. 학습 신호는 mutual information / 예측 가능성
- "GAN-like" 정신은 덜하지만 안정성 ↑
- 장점: 적대성 없이도 co-evolve
- 단점: 사용자의 "GAN 같은 느낌" 원안에서 벗어남

## 실무적 고민

### A. Embedding drift
G가 유효하지 않은 embedding 영역(디코더가 못 읽는 곳)으로 빠질 위험
- 해결: VAE-style KL 제약, D의 latent는 항상 E의 이미지 공간 근처
- 또는: 주기적 reality check (embedding을 decode → encode 왕복 일치 확인)

### B. Encoder/decoder 학습
처음엔 encoder·decoder도 랜덤. 학습 방법:
- (B1) autoencoder 선학습 → 그 다음 본체 학습
- (B2) joint — reconstruction loss + LM loss + 적대 loss 다중 목표
- (B3) 공유 weight tying — encoder와 decoder가 char embedding table을 공유

### C. Mode collapse
G가 한 가지 embedding만 내놓는 문제
- WGAN-GP, spectral norm, diversity reward, minibatch discrimination

### D. 초기화 문제 (처음부터 학습)
랜덤 initialization에서 시작하면 G와 D 모두 noise → gradient 의미 없음
- (D1) 짧은 autoencoder warm-up (encoder·decoder 먼저 stable하게)
- (D2) G도 짧은 MLE 워밍업 (실제 데이터 일부로)
- (D3) curriculum: 짧은 대화 → 긴 대화

### E. 평가
GAN은 loss 곡선이 품질과 잘 맞지 않음
- 정기적으로 decode → 실제 텍스트 품질 평가 (자동 + 수작업)
- 앞서 결정한 벤치마크 (HellaSwag 등)는 post-hoc으로 적용

## Discriminator 세부 (2026-04-18 결정)

### Task
- 입력: `(v_A, v_B)` 페어 — 자극 embedding + 반응 embedding
- 출력: scalar (WGAN-GP critic value)
- 판정: "실제 (자극, 반응) 분포에서 왔는가"

### 아키텍처: Cross-Attention Pair Critic

```
interaction_AB = CrossAttention(q=v_A, k=v_B, v=v_B)   # A가 B를 읽음
interaction_BA = CrossAttention(q=v_B, k=v_A, v=v_A)   # B가 A를 읽음
combined = concat(v_A, v_B, interaction_AB, interaction_BA)
score = MLP(combined)   # 2-3 layer, spectral norm 적용
return score   # scalar, 마지막 activation 없음
```

- **파라미터**: ~35M
- **Spectral normalization**: 모든 linear layer (1-Lipschitz 유지)
- **마지막 layer**: linear, no activation (WGAN-GP critic 규칙)

### 손실: WGAN-GP

- **Wasserstein 거리 + Gradient penalty**
- λ_gp = 10 (관례)
- 실제·생성 사이 보간점에서 gradient norm penalty
- 학습 안정성 가장 높음 (vanilla GAN 대비)

### Hyperparameter

- D optimizer: Adam(β1=0.0, β2=0.9), lr=4e-4
- G optimizer: Adam(β1=0.0, β2=0.9), lr=1e-4
- D:G update ratio = 5:1 (WGAN 관례)
- Gradient penalty λ = 10

### 왜 축소 메모리 어레이(Option C)가 아닌가

- Recurrent + state-based는 **WGAN-GP Lipschitz 유지 어려움**
- PC·Hebbian의 fast weights가 gradient penalty 계산 불안정화
- 전통 GAN에서 D는 G보다 단순한 게 표준 (SeqGAN, ScratchGAN, RelGAN 등)
- Cross-attention critic이 ScratchGAN/RelGAN 검증된 구조

### 확장 여지

나중에 "다중 턴 흐름 판정"이 필요하면 D 위에 별도 recurrent 층 추가로 확장 가능. 현재는 페어 판정만.

## 결정된 것 (2026-04-18)

### 통신 프로토콜: (3) 하이브리드 (embedding 직전달 + cycle consistency)

```
A의 u_0^A^t (embedding)  →  B의 v_0^B^{t+1}  (직전달, gradient 흐름)
                              ↓
        aux loss: A가 u_0^A를 chars로 decode → re-encode → u_0^A와 일치해야 함
```

- 본 forward: embedding ↔ embedding, gradient 연속
- 보조 loss: `L_cycle = || encode(decode(u_0^A)) − u_0^A ||²` → embedding이 "읽을 수 있는" 공간에 묶임
- Drift 방지와 gradient 이점을 동시에

### 구조: Option III (A ⇄ B + 공유 D)

- 모델 A, B: 같은 아키텍처(메모리 어레이+프랙탈), 처음엔 별개 가중치
- 공유 Discriminator D: 발화 embedding 시퀀스가 "실제 대화" 분포에 속하는지 판정
- 학습: A, B 둘 다 D를 속이려 함 (co-evolve)

### Cold start: a + b + c 전부 조합 (4단계 커리큘럼)

| 단계 | 이름 | 무엇을 | 데이터 | 기간 |
|---|---|---|---|---|
| **Phase 0** | Autoencoder warm-up | encoder·decoder만 학습, reconstruction loss | 실제 텍스트 | 총 예산의 ~10% |
| **Phase 1** | MLE warm-up | 전체 모델 (메모리 어레이 포함), next-turn cross-entropy on 실제 대화 | 대화 데이터셋 | ~30% |
| **Phase 2** | 적대 학습 (GAN 본체) | A, B가 D를 속이려 대화 생성, D는 real vs fake 판정 | real 대화 + A,B 생성 | ~50% |
| **Phase 3** | 순수 self-play | 실제 데이터 비율 줄이고 A,B 자체 생성 중심 | 주로 A,B 생성 | ~10% |

**커리큘럼 (c) 는 모든 Phase에 적용**: 턴 길이를 짧게 시작(예: 1-2 문장), 점진적으로 확장(수십 문장).

총 loss 예시 (Phase 2 기준):
```
L_total = L_adv (GAN 손실)
        + λ_MLE · L_MLE (보조: next-token CE on 실제 데이터 일부)
        + λ_cycle · L_cycle (embedding cycle consistency)
        + λ_R1 · R1_reg (D에 gradient penalty, 안정화)
```

- λ들은 하이퍼파라미터, 학습 진행에 따라 점진적으로 L_MLE 비중 ↓, L_adv 비중 ↑

## 기존 결정과의 정합성 체크

- **char-level 토크나이저**: encoder가 chars → embedding으로 매핑하는 지점에 자연스러움
- **압축은 state 내부**: embedding 자체가 압축된 표현
- **two-person dialogue 기본**: Option III 또는 IV와 직결
- **0.5-0.8B, Colab, 2-5B 토큰 예산**: GAN은 hyperparameter 민감 → 실험 예산 빠듯. 가능한 한 안정화된 variant (WGAN-GP 등) 사용 필수

## 관련 선행 연구

- **ScratchGAN** (2019): from-scratch text GAN, embedding 공간 활용 → MLE 수준까지
- **TESS: Text-to-Text Self-Conditioned Simplex Diffusion** (2023): continuous text latent
- **Latent Language Models / Plaid** (2023-2024): latent diffusion on text
- **BLT의 잠재 공간 접근**: patch embedding이 연속
- **EMBER / DELLA** (embedding-space LM 관련, 최신)
- **SPIRAL** (2026): zero-sum self-play reasoning