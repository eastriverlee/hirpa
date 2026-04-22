# Belief Strength를 별도 스칼라 채널로 분리

**상태**: 설계 옵션 (아직 구현 X). §2.8 Belief Stratification 구현 시점에 재검토.

## 배경

HIRPA 원안은 **slot 벡터의 magnitude가 곧 belief strength**를 표현한다고 가정했음 (§2.8). 하지만 architecture.md §2.3-§2.4의 pre-norm RMSNorm 추가로 이 의미가 compute path에서 희석됨:

- Slot 저장 magnitude는 유지 (raw state)
- 그러나 attention (Q/K/V)과 decoder 입력은 모두 normed ṽ_i로 계산
- 결과적으로 "강한 belief"가 downstream output에 **직접 영향을 주지 못함**
- 간접 효과로는 convex-combo update의 "고집(persistence)"만 남음

이 변경은 원하는 결과 아님 — 의도치 않은 부작용.

## 제안: 발언권 분리

Magnitude 하나가 겸하던 두 역할을 분리:

| 역할 | 메커니즘 |
|---|---|
| **고집 (persistence)** | Slot 저장 magnitude → convex combo에서 덜 덮임 (이미 유지됨) |
| **발언권 (influence)** | 별도 learnable scalar → attention/read에서 가중치 |

## 구현 옵션

### 방식 A — 정적 per-slot scalar

```python
self.belief_strength = nn.Parameter(torch.zeros(slot_count))  # [N], 학습됨
```

- 각 slot의 "구조적 중요도"를 학습
- §2.5의 단조 바이어스 b_i^read와 유사한 역할이지만 분리된 채널
- 훈련 중 fixed되지 않고 gradient로 업데이트

### 방식 B — 동적 state-dependent

```python
belief_i = some_small_mlp(slot_i)  # [B, N], 내용 기반
```

- Slot 현재 상태에 따라 강도 결정
- "이 slot이 지금 확실한 믿음 담고 있나?"를 모델이 판정
- 표현력 높지만 파라미터 많아짐

### 어디에 쓰나

**Attention에:**
```python
attention_logits = (q·k)/√d + b_read + log(softplus(belief_strength))
# 신념 강한 slot이 attention에서 유리해짐
```

**Readout에:**
```python
u_0 = Σ_i attn_i · softplus(belief_strength_i) · (W_v · ṽ_i)
```

두 군데 다 써도 됨.

## 하이퍼파라미터가 아님을 강조

- 하이퍼파라미터: 설계자가 고정값으로 정해둠 (`alpha=0.5` 같은 것)
- 이 스칼라 채널: **모델이 데이터로부터 학습하는 파라미터**
- 설계자는 단지 "이런 채널이 존재한다"와 "어느 위치에 개입한다"만 정함

## 왜 지금은 추가 안 하는가

1. **§2.8 Resonance layer 자체가 미구현.** 그 설계 시점에 필요성 재평가.
2. **검증되지 않은 필요성.** Phase 2/3에서 belief-sensitive task (일관성 요구, 장기 관점 같은) 돌려봐야 "실제로 발언권 분리가 필요한지" 판단 가능.
3. **간단한 해결책이 먼저.** RMSNorm 추가만으로 학습 안정성 확보됨. belief-sensitive 실패 사례 확인 전엔 premature optimization.

## 언제 추가 고려

Phase 2+ 에서 다음 중 하나가 관찰되면:
- **Shallow slot domination**: attention이 항상 shallow slot에 집중됨 (deep belief가 무시됨)
- **Contradiction handling 실패**: 입력이 기존 belief와 모순돼도 모델이 쉽게 양보함 (stubbornness 부족)
- **§2.8 Resonance 구현 요구**: token-slot alignment를 attention logit에 반영해야 할 때

현재 상태: 옵션으로 기록만 해둠. PC+Neuromod+Hebbian+Sleep 돌려본 뒤 결정.

## 관련 파일

- `architecture.md` §2.3-§2.4 — pre-norm RMSNorm으로 magnitude 의미 약화된 지점
- `ideas/belief-stratification-resonance.md` — §2.8 원안
- `ideas/free-energy-objective.md` — Surprise 신호 bounded 공간으로 옮긴 영향
