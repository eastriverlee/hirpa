# 아키텍처: 계층적 메모리 슬롯 어레이 (turn-recurrent)

**상태**: 탐색 중 (exploring) — 사용자 원안 저충실도, 함께 구체화 중

## 사용자 원안 (재구성)

**구조**: 모델의 입력/출력은 **벡터의 어레이** — `[v_0, v_1, ..., v_N]`.
- `v_0`: "사용자 인터페이스" 슬롯 — 외부와 입출력
- `v_1 ... v_N`: 메모리 슬롯들, 뒤로 갈수록 **장기 기억**
- 어레이 길이 `N+1`은 **조절 가능한 하이퍼파라미터**
- 입력·출력 벡터 차원은 동일 (`d`)

**동역학 (turn-recurrent)**:
- 매 턴 `t`: 모델이 `input^t → output^t`
- `input^t[0]` = 이번 턴의 사용자 입력, `output^t[0]` = 사용자에게 보이는 응답
- `input^{t+1}[1:] = output^t[1:]` — **메모리 슬롯은 턴 경계에서 이어받음**
- 즉, `v_0`만 외부와 맞물리고 나머지는 **자기 자신과 맞물린다 (recurrent)**

**직관**: context length를 무한히 늘리는 대신, 설계 자체로 **장·단기 기억을 분리된 슬롯에 넣어 압축·보존**한다.

## 선행 유사 연구 (참고·비교)

이 발상은 독자적으로 흥미롭지만 몇몇 선행 작업과 계보를 공유함:

- **Compressive Transformer** (Rae et al., DeepMind 2019): 단기 memory + 압축된 장기 memory 두 층으로 분리. 우리 원안과 가장 유사한 정신.
- **Transformer-XL**: segment-level 재귀, cached hidden states. 슬롯 계층은 없지만 "턴 경계 가로지르는 상태"는 동일.
- **Recurrent Memory Transformer (RMT)**: 특수 memory token을 두고 segment 간 전파.
- **Neural Turing Machine / DNC** (Graves et al.): 명시적 read/write 가능한 외부 메모리.
- **Infini-attention** (Google, 2024): compressive memory로 무한 context.
- **Mamba / SSM**: hidden state가 이미 "지금까지의 요약" 역할 — 우리 원안의 연속 버전.
- **Hierarchical Reasoning Model (HRM)** (2024): 두 개의 timescale로 recurrent.
- **xLSTM**: matrix memory로 LSTM 확장.

**우리 원안의 차별점 가설**:
1. 메모리가 **어레이 구조 (discrete slots)** — SSM의 연속 state와 다름
2. `v_0`만 "외부 인터페이스"라는 명시적 역할 분리
3. 슬롯 위치 자체가 "timescale 계층" 역할 (학습 바이어스 + 업데이트 규칙으로 induce)

## 저충실도 지점 (결정 필요)

### A. "턴"의 정의 (char-level 사전학습에서)

**사용자 결정 (2026-04-18): 턴 = 몇 개의 문장 (대화 1 발화 단위)**. 이 아키텍처는 **두 명의 대화를 기본 전제로 설계됨**. "턴"은 문자-수준 청크가 아니라 **대화의 발화(utterance)** 단위.

**함의**:
- 데이터가 **대화 구조**를 가져야 함 — monologue 텍스트를 그냥 집어넣을 수 없음
- 자연스럽게 **self-play / GAN-like 학습 패러다임과 정렬됨** — 두 모델(또는 한 모델의 두 인스턴스)이 발화를 주고받는 구조
- `v_0`는 현재 상대 발화 / 내 발화의 인터페이스 역할

### A. (원안) 다른 해석 (참고용)
- (A1) 매 문자 한 개 = 한 턴 — 확정된 해석과 다름
- (A2) 고정 chunk — 확정된 해석과 다름
- (A3) 문장/문서 경계 — 사용자 결정의 축소판 (대화 없음)
- (A4) 계층적 multi-rate — 여전히 결합 가능 (α와 함께 자동으로 다중 timescale)

### B. 슬롯 간 연산 (어떻게 "맞물리게" 하나)
무엇이 `input^t`에서 `output^t`를 만드나? 후보:
- (B1) 모든 슬롯이 모두와 상호작용 (작은 cross-attention, O((N+1)²) — N이 작으면 OK)
- (B2) 인접 슬롯만 상호작용 (conv-like, O(N))
- (B3) 슬롯별 독립 업데이트 + 게이팅 (SSM-like per slot)
- (B4) 슬롯들이 다른 "해상도"로 업데이트 (fast vs slow, HRM 스타일)

### C. 계층성 + 업데이트 규칙 (게이트 기반으로 통일)

**사용자 결정 (2026-04-18 최종): 수동적 감쇠 없이 게이트 기반으로만 갱신**

수동적 시간 감쇠(α-decay) **기각**. 이유:
- 중복: 모델이 게이트로 이미 학습 가능
- "조용한 턴"에 원치 않는 정보 손실 위험
- LSTM/GRU/Mamba 모두 감쇠 없이 게이트만으로 타임스케일 분리 성공
- 단순하게 시작, 필요시 나중에 추가 (Occam's Razor)

**최종 업데이트 규칙 (2026-04-18 완결)**:
```
# 슬롯별 MLP (inner·outer 공유, 슬롯 인덱스별 8개)
h_i^t   = silu( W_i^in · (v_{i-1}^t ⊕ v_i^t) )   # hidden 2d
cand_i  = W_i^out · h_i^t                         # new_info 후보, d-dim
s_i^t   = w_i^gate · h_i^t                        # 게이트 스칼라 신호

# 기본 게이트 (per-unit 강도)
g_i_raw = σ( s_i^t - b_i )                        # b_i 단조 증가, 학습

# 턴 길이 비례 compound (2026-04-18 추가)
g_i^t   = 1 - (1 - g_i_raw)^(T_t / T_ref)
# T_t: 이번 턴 char 수, T_ref: 기준 길이 (hyperparameter, 시작값 128)
# 효과: 긴 턴에서 자동으로 업데이트 강도 증가, continuous update와 수학적 동등

# 슬롯 업데이트
v_i^{t+1} = (1 - g_i^t) · v_i^t + g_i^t · cand_i
```

**T_ref 설정**: 128 chars로 시작. 데이터 통계(평균 턴 길이)에 따라 조정.

**효과 곡선**:
- 짧은 턴 (yes, 32 chars): g_raw의 ~1/4 (영향 적음)
- 기준 턴 (~128 chars): g_raw 그대로
- 긴 문단 (1024 chars): g_raw의 ~5배 (큰 반영)
- 무한 턴: g → 1 (완전 덮어쓰기, 포화)

## 재귀적 Chain-of-Thought (2026-04-18 추가)

모델이 외부 응답 전에 내부적으로 여러 번 "사고 턴"을 돌릴 수 있음. 아키텍처가 이미 turn-based라 자연 편입.

### 동작

```
외부 입력 → v_0 → 외부 턴 처리 (정상 슬롯·H 업데이트)
           ↓
           u_0^0  (1차 내부 출력)
           
           [스냅샷 저장: v_snapshot, H_snapshot]
           
           for t in 1 ... B_max:
               # 매 내부 턴 시작 시 스냅샷으로 복원
               slots, H = restore(snapshot)
               
               # 이번 내부 턴 처리 (u_0^{t-1}이 입력)
               u_0^t = process_turn(u_0^{t-1}, slots, H)
               
               # Halting check
               p_halt^t = σ(w_halt · u_0^t + α · (1 - m^t))
               cum_halt += p_halt^t
               if cum_halt > threshold (0.99):
                   break
           
           # 루프 종료: slots, H = snapshot + 마지막 내부 턴 update
           외부 출력: u_0^t
```

### 핵심 원칙: Snapshot-Restore

**"초안은 버리고 최종안만 메모리에 commit"**

- 내부 사고는 `u_0` 연쇄에 누적 (embedding space chain-of-thought)
- 슬롯·H는 매 내부 턴 시작 시 snapshot으로 복원
- 마지막 내부 턴의 update만 persistent
- 결과: **외부 맥락 보존 + 사고 과정은 u_0 chain에 있음**

### 인지과학 대응

- 슬롯 = working memory of external reality (변하지 않음)
- `u_0` 연쇄 = 내적 독백 / scratch pad (사고는 여기서)
- 최종 commit = 결론만 working memory에 기록

### Halting

- **학습 파라미터**: `w_halt` (d → 1)
- **Neuromodulation 결합**: m^t 낮으면 (수렴) halt 경향 ↑
- **Pondering cost**: 턴당 작은 페널티 (ε × turn_count) loss에 추가 — 불필요한 연산 방지

### 하이퍼파라미터

| 이름 | 역할 | 시작값 |
|---|---|---|
| `B_max` | 재귀 최대 턴 수 | 16 |
| `threshold` | halting 누적 확률 임계 | 0.99 |
| `ε_ponder` | pondering cost 계수 | 0.001 |

### 학습 방식 (2026-04-18 결정)

- **Phase 1 (MLE)**: 마지막 내부 턴 output에만 loss (단순)
- **Phase 2 (GAN)**: D가 최종 출력 판정 → gradient가 전체 chain에 자연 흐름
- (2) "모든 턴에 weighted loss"는 복잡도 대비 이득 불명확으로 채택 X

### 메모리 비용

Snapshot 저장:
- 슬롯: N × d = 8K floats
- Fast weights: N × d² = 8M floats
- 총 ~32MB (float32) — 허용 범위

### 연구 매핑

| 연구 | 우리 버전 |
|---|---|
| OpenAI o1 (2024) thinking tokens | Hidden thinking **turns** (embedding level) |
| DeepSeek R1 (2025) reasoning traces | Self-play GAN이 유사 효과 유도 |
| ACT (Graves 2016) | Halting 메커니즘 기반 |
| Universal Transformer (2018) | Turn 간 recurrent의 모티브 |
| Chain-of-Thought (Wei 2022) | 내부에서 잠재 수행 (명시 출력 X) |

**핵심 이점**: o1/R1이 수천 thinking token 생성하는 비용을, 우리는 **수십 single-vector 턴**으로 대체. 동일한 사고 효과, 훨씬 적은 계산.
- `b_i` 초기화: `i`에 대해 선형 증가 (예: `b_i = 2i`)
- `b_i` 단조 하드 제약: `b_i = b_base + Σ_{j ≤ i} softplus(θ_j)`
- 슬롯별 MLP의 hidden layer에서 new_info와 gate 신호가 같이 갈림 → 일관성·효율
- `g_i^t = 0`: 슬롯 완전 보존 — **시간 지나도 감쇠 없음** (마지막 슬롯의 요구 충족)
- `g_i^t = 1`: 완전 덮어쓰기 — 능동적 갱신은 모든 슬롯에서 가능
- `b_i`: 슬롯별 학습 편향, **단조 증가** (뒤로 갈수록 열기 어려움) → 계층성 induce
- `new_info_i`: β 규칙에 따라 `v_{i-1}`과 `v_i` 둘 다에서 계산된 증류물 (아래 참조)

**`new_info_i` 형태 (2026-04-18 결정)**: **슬롯별 MLP**, 현재 슬롯 상태도 입력에 포함
```
new_info_i^t = MLP_i( v_{i-1}^t ⊕ v_i^t )      # ⊕는 concat
```
- `MLP_i`: 슬롯마다 독립 2-layer MLP (입력 2d, hidden 2d, 출력 d)
- 파라미터: 슬롯당 ~6d² → 전체 `N × 6 × d² ≈ 8 × 6 × 1024² ≈ 50M`
- `v_i^t` 포함 이유: 현재 담고 있는 내용에 맞춰 **선별적 흡수** 가능 (LSTM의 candidate cell update 정신)
- 슬롯별 별개 MLP 이유: 타임스케일이 다른 슬롯은 뽑아내야 할 정보의 종류가 다름

**세 메커니즘의 통합 (계층성 induction)**:
- **게이트 bias `b_i` 단조성**: 깊은 슬롯은 드물게만 갱신 → 장기 보존
- **(β) 쓰기 경로**: `v_0 → v_1 → v_2 → ...` 일방향 상행
- **(ε) 읽기 가중치**: `u_0` 계산 시 뒤 슬롯일수록 강한 가중치

**게이트 bias `b_i` 학습 세부**:
- 단조성 하드 제약: `b_i = b_base + Σ_{j ≤ i} softplus(θ_j)` (누적합 → 비감소)
- 스코프: per-slot 스칼라 1개로 시작. 필요시 per-dimension으로 확장.
- 초기화: i에 대해 선형 증가 prior

### C. (기각된 원안) 다른 방법들 (참고용)
- (C1) 수동적 감쇠 (α-decay) — **기각** (게이트에 흡수)
- (C3) 학습 신호로 강제 (auxiliary loss) — 추후 필요시
- (C4) 아무 것도 안 함 — 위험해서 안 함

### D. 정보 흐름 방향

**사용자 결정 (2026-04-18): D3 — 쓰기는 상행(β), 읽기는 제한 없이 모든 슬롯에서 가능하되 가중치로만 차별화(ε)**
- 쓰기: `v_0 → v_1 → v_2 → ... → v_N` (일방향 계단)
- 읽기: 모든 슬롯 참조 가능. 맥락 의존 attention + 단조 bias로 ε 유도.

**읽기 수식 (2026-04-18 완결)**:
```
q^t      = W_q · v_0^t                                          # query = 이번 턴 입력
k_i^t    = W_k · v_i^t                                          # key per slot
val_i^t  = W_v · v_i^t                                          # value per slot
attn_i^t = softmax_over_i( (q^t · k_i^t) / √d + b_i^read )     # b_i^read 단조 증가
u_0^t    = Σ_i attn_i^t · val_i^t
```
- `W_q`, `W_k`, `W_v`: d × d 행렬, inner·outer 공유
- `b_i^read`: 슬롯별 단조 증가 bias (예: 선형 `b_i^read = 0.5 · i`), 학습 가능
- 파라미터: 3d² ≈ 3M + N 개 bias
- 맥락에 따라 적응적으로 슬롯 선택 가능 (초반/후반 대화에서 다른 슬롯 우선)

### D. (원안) 다른 방향들 (참고용)
- (D1) 상행만, 읽기도 상행 제한 — 기각
- (D2) 완전 양방향 — 기각 (쓰기는 β로 제한)

### E. 학습 시 backprop 범위
- (E1) 한 턴만 (truncated BPTT, 메모리에 grad 안 흘림)
- (E2) N턴 (제한된 BPTT)
- (E3) 메모리 슬롯에 대해서만 grad (input/output에는 stop-gradient)

### F. 슬롯 벡터의 의미
- (F1) 하나의 입력 "토큰"의 임베딩과 같은 것 (`d = d_model`)
- (F2) "상태 요약 벡터" — 토큰 임베딩보다 훨씬 크게 만들 수도 (matrix 단위)

### G. 초기 메모리
- (G1) 모두 0
- (G2) 학습 가능한 초기 벡터 (BOS embedding처럼)
- (G3) 데이터 의존적 초기화 (첫 K 토큰으로 warm-up)

## 기존 결정들과의 상호작용

**Char-level 시퀀스 (매우 김)**:
- A1 (매 문자 = 턴)은 자연스러움 — "슬롯 어레이"가 곧 hidden state role
- A2 (chunk)은 효율적 — 긴 시퀀스를 chunk로 쪼개서 처리, chunk 간 메모리 전달
- A4 (계층 timescale)은 char-level에서 특히 매력적 — 다른 슬롯이 문자/단어/문장/단락 수준을 각각 기억?

**Self-evolving 학습 (GAN-like)**:
- 메모리 슬롯이 "진화"하는 주체가 되면 여러 역할(Generator/Discriminator/Proposer)을 **같은 메모리 공간 위에서** 돌릴 수 있음
- 슬롯별 역할 분리 가능 (예: `v_1`은 판정자의 뷰, `v_2`는 생성자의 뷰)

**선형시간**:
- 슬롯 수 N이 고정 → 시퀀스 길이와 무관하게 상수 상태 → 전체 선형시간 ✓
- B1 (모든 슬롯 상호작용)도 N²이지만 N이 작으면 무시할 수준

## 미해결 설계 공간

- 슬롯 개수 N의 실제 값 (4? 16? 64?)
- 슬롯 차원 `d`의 값
- 업데이트 규칙 수식
- 왜 "어레이"여야 하는가 (연속 state보다 discrete slot이 이점인 부분)
- 위치 인코딩이 슬롯 위치에도 필요한가

## 참고: 이 구조의 숨은 특성

- `v_0`가 "bottleneck" 역할 — 모든 외부 정보는 `v_0`만 통과. 용량 부족 시 병목.
- 메모리 슬롯이 "단일 벡터"면 표현력 제한 — 여러 벡터/행렬이면 훨씬 강함 (xLSTM의 mLSTM 접근)
- 턴 경계에서만 메모리 업데이트 → 턴이 너무 길면 장기 기억 업데이트 주기가 느려짐