# Brain-Inspired 확장: Plasticity, Neuromodulation, Sleep, Predictive Coding

**상태**: 결정됨 (2026-04-18). 4가지 요소 모두 채택.

## 배경

사용자 목표: **"뇌 동작 방식과 유사한" self-evolving 모델**.

기존 메모리 어레이(`architecture-memory-array.md`)는 이미 **CLS (Complementary Learning Systems)** 이론의 컴퓨팅 버전 — 얕은 슬롯이 해마(episodic, fast), 깊은 슬롯이 피질(semantic, slow), β 쓰기가 consolidation.

그 위에 뇌의 **4가지 핵심 메커니즘** 추가:
1. **Hebbian fast weights** — 실제 시냅스 LTP 메커니즘
2. **Neuromodulation** — 도파민·세로토닌 같은 global 신호
3. **Sleep/Consolidation** — 오프라인 memory 재조직
4. **Predictive Coding** — Friston's Free Energy Principle

## 통합 업데이트 수식 (per slot i, per turn t)

### 1) Predictive Coding: v_i가 v_{i-1}을 예측

```
predicted_{i-1}^t = Pred_i(v_i^t)               # 예측 함수, d→d
error_{i-1}^t = v_{i-1}^t - predicted_{i-1}^t   # 오차 (놀람)
```

오차만 위로 전파. 예상 맞는 부분은 조용.

### 2) 후보 계산 (오차 기반)

```
h_i^t   = silu( W^in · (error_{i-1}^t ⊕ v_i^t) )    # hidden, 이전과 동일 구조
cand_i  = W^out · h_i^t                              # new_info 후보
s_i^t   = w^gate · h_i^t                             # 게이트 스칼라 signal
```

입력이 **raw v_{i-1}**에서 **error_{i-1}**로 바뀜.

### 3) Neuromodulation (global 신호)

```
m^t = σ( f_mod( ||errors||, global_context ) )       # 0~1 스칼라 (또는 벡터)
```

"전체적으로 얼마나 놀라운가" 측정. 큰 오차 → 높은 m → plasticity 증가.

### 4) 게이트 (Neuromodulated)

```
g_i^t = σ( s_i^t - b_i ) · m^t
```

기존 게이트에 m 곱해짐. 중요한 순간에만 빠른 업데이트.

### 5) Hebbian Fast Weight 업데이트

```
H_i^{t+1} = (1 - η_i) · H_i^t + η_i · m^t · (v_{i-1}^t ⊗ cand_i^t)
```

- `⊗`: outer product (d×d 행렬 생성)
- m이 높을 때 강하게 축적 (뇌의 LTP 조건과 일치)
- η_i: 학습률 (슬롯별, 깊은 슬롯일수록 작음)

### 6) State (slow) 업데이트 — 기존 유지

```
v_i^{t+1} = (1 - g_i^t) · v_i^t + g_i^t · cand_i^t
```

### 7) 읽기 (Slow + Fast 결합)

```
q^t       = W_q · v_0^t
k_i^t     = W_k · v_i^t
attn_i^t  = softmax_i( (q^t · k_i^t) / √d + b_i^read )
u_0^t     = Σ_i attn_i^t · ( (W_v + H_i^t) · v_i^t )    # 슬로우 + 패스트
```

H_i가 영행렬이면 기존과 동일. 학습됨에 따라 associations 담아 readout 수정.

## Sleep/Consolidation Phase (오프라인, 주기적)

매 K턴 (또는 대화 한 번 끝날 때마다):

### Step 1: Replay 생성
```
얕은 슬롯(v_1, v_2)과 fast weights(H_1, H_2)를 사용해
합성 대화 시퀀스 generate (자체 생성)
```

### Step 2: Replay로 slow weights 학습
```
for replay_turn in replay_sequence:
    forward pass (정상 추론)
    self-supervised loss (next-token prediction on replay)
    gradient step on {W_q, W_k, W_v, W^in, W^out, Pred_i, 등}
```

### Step 3: Fast → Slow 증류
```
W_v ← W_v + α · avg(H_i)            # 일부 fast knowledge가 slow로
H_i ← (1 - β) · H_i                  # fast는 연화 (비울 공간)
```

### Step 4: Hippocampal 망각
```
v_1, v_2 ← ε · v_1, ε · v_2          # 얕은 slot 부분 리셋 (에피소드 소실)
```

뇌의 SWR (Sharp Wave Ripples)·수면 기억 통합과 대응.

## 파라미터 추가량

| 요소 | 크기 | 총계 |
|---|---|---|
| Pred_i (슬롯당 d×d) | 1M × 8 | ~8M |
| H_i (슬롯당 d×d, fast weight) | 1M × 8 | ~8M |
| Neuromodulator f_mod | 수 K | 무시 |
| **추가 합계** | | **~16M** |

기존 메모리 모듈 53M + 추가 16M = **메모리 전체 ~70M** (0.5-0.8B 예산의 10-15%).

## 새 연구 매핑

| 요소 | 뇌 대응 | 선행 연구 |
|---|---|---|
| Hebbian fast weights | LTP, 시냅스 가소성 | Miconi et al. 2018, Schlag 2021, 2510.21908 |
| Neuromodulation | 도파민, 노르에피네프린, 아세틸콜린 | Miconi 2018 neuromodulated plasticity |
| Sleep/Consolidation | SWR, 해마-피질 transfer | McClelland 1995, Kumaran 2016 |
| Predictive coding | 피질 hierarchical prediction | Rao & Ballard 1999, Friston 2010 |
| CLS 전반 | 해마+피질 | McClelland 1995, Kumaran-Hassabis 2016 |

## Self-play GAN과의 상호작용

- **Discriminator가 예측 역할**: GAR (Generative Adversarial Reasoner) 방식처럼 D가 "다음에 올 발화 예측" 형태면 PC와 맞물림
- **Neuromodulation = 적대 신호**: D의 판정이 surprise 신호로 작용 가능
- **Sleep = self-generated fake 데이터**: Phase 3 self-play의 대체·보완
- **Fast weights = 라운드별 적응**: A와 B가 서로에게 빠르게 적응

## 위험 / 주의

1. **학습 복잡도 폭발**: 4개 메커니즘이 서로 영향 → 디버깅 난이도 큼
2. **Warm-up 필수**: Pred_i 초기 랜덤 → 오차 랜덤 → 학습 방향 잃기 쉬움
3. **하이퍼파라미터 많아짐**: η_i (슬롯별), α, β, ε, m^t 스케일
4. **Sleep 빈도**: 너무 자주면 학습 느림, 너무 드물면 효과 적음
5. **Fast weight 스케일 폭발**: H_i의 norm 모니터링 필수, norm clipping 또는 decay η_i 튜닝

## 구현 순서 권장

Phase별로 **점진적** 도입:

1. **Base**: 기존 메모리 어레이만 (state + gate)
2. **+ Predictive coding**: error-based input
3. **+ Hebbian fast weights**: H_i 추가
4. **+ Neuromodulation**: m^t 신호
5. **+ Sleep phase**: 마지막 단계, 가장 복잡

각 단계 sanity check 후 다음으로.

## 정직한 위치

이 설계는 **연구 bet**이 큽니다:
- 4개 메커니즘 통합된 brain-inspired LLM 예시 선행 연구 많지 않음
- 성공하면 논문 가치 매우 높음 ("Multi-scale predictive memory with Hebbian plasticity and neuromodulated consolidation")
- 실패하면 어느 메커니즘 문제인지 분리하기 어려움 → 단계적 ablation 필수

## 관련 파일

- `architecture-memory-array.md`: 기반 메모리 어레이 (수정 필요 — 본 확장 반영)
- `architecture-fractal-recursive.md`: inner·outer 공유 원칙 — 본 확장도 공유
- `training-embedding-space-gan.md`: self-play와 상호작용 부분
