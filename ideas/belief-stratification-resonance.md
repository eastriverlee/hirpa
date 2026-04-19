# 믿음 층화 + Resonance Layer

**상태**: 설계 완료 (2026-04-19). 구현은 §2.2 fractal inner recursion 교체 시점까지 예약. architecture.md §2.8에 본문 수록.

## 왜 필요한가

HIRPA가 추론 시점에 **입력 스트림에 의해 재훈련되지 않아야 함**. 구체적 실패 시나리오:

> 훈련에서 `1+1=2`를 학습한 모델에게, 추론 시 사용자가 `1+1=3`을 계속 주입. 모델이 흔들리지 않아야 함.

현재 아키텍처의 보호 수준:
- **Cross-call**: 이미 불변 — slow weight freeze + Hebbian·slot state reset per `react()` call.
- **Within-call (장문 입력에 `1+1=3` 반복 포함)**: 취약. v_0에 반복 패턴이 인코딩되고 slot이 끌려갈 수 있음.

§2.8은 within-call drift를 **구조적으로** 방어.

## 핵심 설계 결정

### 1. Slot stack = 믿음 계층 (작업 메모리 아님)

- 얕은 slot ($v_1 \sim v_3$): working context, 빠른 adapt.
- 중간 slot ($v_4 \sim v_5$): 대화 수준 믿음.
- 깊은 slot ($v_6 \sim v_8$): core beliefs / values, 바위.

§2.3/§2.4의 cumulative softplus (`b_i^gate`, `b_i^read`)가 이미 이 stratification을 구조적으로 제공. §2.8은 이 기존 구조를 "믿음 가중치"로 **해석하고 확장**.

### 2. 확증편향은 feature

버그가 아니라 의도. 깊은 slot과 일치하는 입력은 통과/강화, 모순되는 입력은 attenuate. "설득되지 않는 것"이 목적.

부작용: 새 정보 학습 저해 가능 → Phase 0/1에선 감도 파라미터($\gamma, \delta$)를 0으로 초기화하고 annealing.

### 3. Scalar 아닌 Layer

Per-token granularity 필수. 이유:
- **공격 지점 파악**: "`1+1=3`의 어느 문자가 이상한가"를 개별 grapheme 단위로 식별.
- **선택적 필터**: 전체 입력 감쇠 아닌, 특정 토큰만 제외.
- **해석 가능성**: $R[t, i]$ heatmap으로 모델의 믿음-입력 정렬 검사 가능.

### 4. 이름은 Resonance

검토한 후보: Suspicion, Preference, Affinity, Receptivity, Valence, Credence, Coherence, Attunement. 선택: **Resonance (공명)**.

선정 이유:
- 양극성이 메타포 안에 내재 (in-phase ↔ out-of-phase).
- "깊은 slot과 공명하는 토큰은 강화, 상쇄하는 토큰은 걸러짐" — 아키텍처 의도를 서사로 정확히 담음.
- Symbol $\mathbf{R}$이 깔끔, 혼동 없음.

## 구현 비용 분석

| 성분 | 비용 | 비고 |
|---|---|---|
| Slot 예측 $\hat p_i = W^\text{outer}_{\text{pred},i} \cdot \text{slot}_i$ | $O(N \cdot d^2)$ | 기존 slot MLP와 같은 order |
| Per-token dot product $R[t, i]$ | $O(T \cdot N \cdot d)$ | T 선형, N factor |
| Typical values ($d=1024, N=8, T=128$) | Forward cost의 +10–15% | Asymptotic class 변화 없음 |

**고찰**: per-token 의미 유지 + T에 대해 literal $O(1)$은 정보 이론적으로 불가능. 실질 증가는 10–15%로 실전 무시 가능. §2.2 fractal recursion 구현 시점에 **비용 0으로 수렴** (inner recursion의 자연 부산물).

## 거부된 대안

- **Identity prior vector** (단순 학습 벡터 mix): 약함. 강한 입력 앞에서 무력.
- **Persistent identity slot** (고정 gate=0): Identity prior의 slot 버전, 중복.
- **Double-path decode** (병렬 belief path): 복잡도 과다.
- **Scalar per-slot agreement**: 토큰 단위 해석 포기, 공격 지점 식별 불가.
- **Rank-1 factorization** $R[t,i] \approx u[t] \cdot v[i]$: T·d로 비용 축소되지만 "토큰 t가 slot 1엔 일치, slot 2엔 모순" 같은 패턴 표현 불가 — over-engineering.

## 구현 타이밍

**지금 아님**. 이유:

1. M3b mean-pool은 임시. §2.2 fractal 구현 시 resonance가 공짜 부산물이 되므로 지금 최적화 투자는 throwaway.
2. Phase 0/1에선 $\gamma = \delta = 0$이라 기능 비활성. 실질 효과는 Phase 2+ 이후.
3. 먼저 baseline 학습 후 "1+1=3 공격"이 실제로 실패하는지 경험적 확인 필요. Slow weight가 충분히 강하면 argmax가 안 뒤집힐 수도.

## 의존성

- **§2.2 Fractal Inner Recursion** (미구현): 완성 시 §2.8 계산 비용 0으로.
- **§2.3 Predictive Path** (M2b, 구현됨): outer prediction이 inter-slot prediction의 병렬. $W^\text{outer}_{\text{pred}}$는 $W_{\text{pred}}$와 구조 공유.
- **§2.3 NeuromodGate** (M2c, 구현됨): 전역 plasticity throttle에 resonance 평균 사용 가능.
- **§2.6 Sleep** (M2d, 구현됨): 깊은 slot은 online fortress이지만 distillation으로 재편집 가능.

## 관련 논의 이력

- `ideas/forgetting-defenses.md` — 망각 방지의 일반 분류. §2.8은 **그 중 "trained prior가 slot drift를 이기는" 메커니즘**의 구체화.
- Choudhary & Kandoi 2026 (IJTRP "Artificial Brain") — DMN / Identity Core 개념 참조. 본 설계와 직접 비교하면, 별도 streaming 모델을 두는 접근 대신 **기존 slot 구조에 depth-weighted resonance를 더하는 쪽**으로 선택.
