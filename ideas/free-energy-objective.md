# Free-Energy 통합 Objective: Surprise 최소화를 학습 방향 자체로

**상태**: 방향 결정 (2026-04-21). 구현은 Phase 1 MLE가 안정된 뒤 Phase 2 이후.

## 배경

`architecture-brain-inspired.md`가 4가지 메커니즘 (Hebbian / PC / Neuromod / Sleep)을 도입했지만 **뇌의 보상 체계에 대응하는 요소가 비어 있었다.** 사용자가 DishBrain (Kagan et al. 2022, Cortical Labs) 논문을 레퍼런스로 이 부분을 채우려 함.

## DishBrain 핵심 통찰

**외부 보상 없이** MEA 위 피질 뉴런이 Pong을 학습했다는 결과. 트릭:
- 공을 맞히면 **구조화된(예측 가능한) 전기 자극**
- 놓치면 **푸아송 노이즈 (예측 불가)**

Free Energy Principle 기반: 뉴런은 본성적으로 surprise를 최소화하려 함. 환경을 "예측 가능 = 공을 살려둔 상태"로 설계하면, **생존 보상이 자동으로 surprise 최소화와 일치**. 도파민 같은 top-down reward가 아니라, **예측 에러 그 자체가 암묵적 보상**.

## 사용자의 아키텍처적 명제

> "학습의 방향 자체가 surprise signal을 최대한 오래 최소한으로 유지하는 방향으로 가면 되는 거 아닐까?"

즉, 별도 reward 메커니즘을 볼트온하지 말고 **training objective 자체를 surprise 적분 최소화로 정의**. FEP의 깔끔한 operationalization.

## Trivial Solution 함정

단순히 "PC errors 최소화"만 objective로 걸면:
- Predictor `W_pred_i`가 identity로 수렴
- `v_i ≈ v_{i-1}` → 내부 에러 0
- 학습 신호 소멸 (slot hierarchy collapse)

**DishBrain이 피한 방식**: 환경이 공을 놓치면 Poisson noise를 강제 주입 → surprise를 "무시할 수 없게" 만듦. 환경이 trivial minima의 벽 역할.

**HIRPA에서 그 역할**: 자연어 자체. 텍스트 입력은 high-entropy라 다음 토큰 예측은 본질적으로 nontrivial. 즉 output-level surprise (next-token CE)가 환경이 제공하는 불확실성 장벽.

## 통합 Objective

```
L_total = Σ_turn ( CE(next_token^t) + λ · ||errors^t||² )
```

| 항 | 역할 |
|---|---|
| `CE(next_token)` | 환경(언어) 제공 unpredictability. Trivial 해 방지. 기존 Phase 1 loss. |
| `||errors^t||²` | Internal surprise. 현재 neuromodulator input으로만 쓰고 직접 최적화 안 함. 이걸 loss에 넣으면 `W_pred_i`가 더 명확한 gradient 받음. |
| `Σ_turn` | react() iteration 전체 적분. "최대한 오래 최소한으로"의 operational form. |

## 아키텍처 전반에 분산된 보상 체계

단일 스칼라 dopamine에 의존하지 않고 기존 HIRPA 구조에 surprise 처리가 이미 분산되어 있음. FEP objective가 연결만 해주면 됨:

| 위치 | 역할 | 현재 상태 |
|---|---|---|
| PC errors | Local surprise | 있음. Neuromod input으로만 쓰임. **Loss 항으로 승격 필요.** |
| Neuromod `m^t` | Global surprise → plasticity rate | 있음. 그대로 유지. |
| Hebbian η | Plasticity 속도 | 있음. `m^t`가 스케일. 유지. |
| Halt head | Low-surprise → halt | 있음. `||errors||`을 halt bias에 직접 연결하는 것 고려. |
| Sleep α, β | Episode-level consolidation | 있음. Episode 누적 surprise로 modulate 고려. |

도파민의 실제 생물학적 역할도 "reward 자체"가 아니라 **RPE (Reward Prediction Error)** = surprise 유도 학습률 modulator. HIRPA의 `m^t`가 이미 그 역할.

## Credit Assignment

react() 여러 iteration 거치면서 축적되는 surprise를 어떻게 처리할지:

**옵션 A — Episode sum**: react() 동안 `Σ ||errors^t||`을 누적, halt 때 그 값을 Hebbian rate와 sleep α modulate. BPTT 불필요.

**옵션 B — 지수 discount**: 뒷 iteration일수록 가중 (halt 임박 = confidence 높아야 함). `Σ γ^(T-t) ||errors^t||`.

**옵션 C — 역진 discount**: 앞 iteration일수록 가중 (초기 prediction이 더 중요). 반대 방향.

B가 가장 자연스러워 보임 — 사람이 결론에 가까울수록 surprise 낮아야 한다는 직관과 일치. γ는 하이퍼파라미터.

## 구현 계획 (순서)

1. **Phase 1 MLE 안정화 먼저** — CE 단독으로 loss 7.38 → 낮은 수치까지 수렴 확인. 이미 smoke test에서 600 step에 2.70 확인됨.
2. **L_surprise 항 추가** — `λ = 0.01` 소규모로 시작. `W_pred_i` gradient가 흐르는지, ||errors|| trajectory가 단조 감소하는지 검증.
3. **λ ramp-up** — Phase 2에서 PC path 안정되면 λ를 0.1까지 올림.
4. **Halt-surprise 연결** — `p_halt = σ(w_halt·u_0 + α·(1-m^t) + β·(1 - ||errors||/threshold))`로 halt에 surprise 직접 반영. B_max 도달 빈도 모니터링.
5. **Sleep α episodic modulation** — 에피소드 누적 surprise 높으면 `α` 올려서 fast→slow 전송 강화. 낮으면 transfer 보류.
6. **Ablation** — L_surprise 끄고 켜고로 실제 이득 측정. PC path가 이미 CE gradient로 학습되고 있어 margin이 작을 수 있음.

## 주의점

1. **λ 너무 크면 collapse 가능** — PC predictor가 trivial 해로 빨리 수렴. warm start 필수.
2. **Halt 조기 종료 위험** — surprise 낮다고 바로 halt하면 reasoning depth가 줄어듦. `β` 작게 유지하거나 최소 iteration 보장.
3. **Catatonic stability** — 모든 입력을 무시하고 internal stable attractor에만 머무르는 실패 모드. §2.8 Belief Stratification의 deep slot resonance가 일부 방어, 하지만 FEP objective가 **engagement vs stability** balance를 어떻게 잡는지 모니터링 필요.
4. **Verifiable task와의 충돌** — verifier가 제공하는 ground-truth 보상을 hybrid로 쓸지 여부는 후속 결정. 지금은 순수 FEP으로 시작.

## 배제된 대안 (기록)

| 대안 | 기각 이유 |
|---|---|
| 명시적 reward 스칼라 (RL식) | 환경 루프 필요, verifier 의존. 볼트온 느낌. |
| Verifier-only 보상 | Verifier 없는 free-form 텍스트 학습에 적용 불가. |
| 도파민 트레이스 별도 모듈 | `m^t`가 이미 그 역할. 중복. |
| 보상을 loss가 아닌 gradient multiplier로만 | gradient 흐름 방향성 모호, 수학적 정합성 약함. |

Hybrid (FEP + verifier) 는 **배제된 게 아니라 후속 과제**. 단일 FEP이 안정적으로 돌아가면 verifier 보상을 보조 항으로 추가 고려.

## 뇌 대응

| HIRPA 요소 | 뇌 대응 |
|---|---|
| PC errors | 피질 hierarchical prediction error (Rao & Ballard 1999, Friston 2010) |
| `m^t` neuromodulation | VTA 도파민 RPE, locus coeruleus 노르에피네프린 |
| Halt via surprise | 전두엽 uncertainty monitoring, anterior cingulate cortex |
| Sleep consolidation | SWR (Sharp Wave Ripples), 해마-피질 transfer |
| L_surprise + CE | Free Energy minimization (Friston 2010): 변분 bound = sensory surprise + complexity cost |

## 관련 파일

- `architecture-brain-inspired.md` — 4대 메커니즘 도입 (본 문서가 보상 체계 부분 보완)
- `architecture-memory-array.md` — 기반 update rule
- `forgetting-defenses.md` — §2.8 Belief Stratification이 catatonic stability 방어 일부
- `architecture.md` §4 Training — L_total 공식 반영 필요
- `architecture.md` §2.3 — `m^t`가 이미 neuromod-via-surprise 구조 제공
