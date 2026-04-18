# 스케일 파라미터: `d = 1024`, `N = 8`, Context 목표 1M~6M chars

**상태**: 결정됨 (2026-04-18) — 출발점. 실험에서 조정 가능.

## Context Length 목표 (2026-04-18 추가)

- **기본 목표**: **1M chars** (해리포터 책 1-2권 규모)
- **스트레치 목표**: **6M chars** (해리포터 전 7권)

**장기 기억 확보 방식 결정 (2026-04-18)**:
- Retrieval-augmented landmark store: **미채택** (기존 compressive 설계로 충분한지 검증 우선)
- N=12로 slot 확장: **미채택** (N=8 유지, fractal 공유 보존)
- 대신 **이미 결정된 요소들에 의존**:
  - Hebbian fast weights `H_i` (슬롯당 d² 연관 메모리)
  - Predictive coding (놀람 기반 효율 압축)
  - Sleep/Consolidation (주기적 memory 재조직)
  - 필요시 b_i 타임스케일 stretch (기하급수 확장)
- 실험 결과 long-context recall 품질 부족 시 landmark store 추가 고려
- **구조적 가능 이유**: outer memory array가 state-based → context 길이와 무관하게 연산 비용 O(1) per turn
- **추론 비용**: 고정 (Mamba/SSM 계보와 동일)
- **Recall 품질**: 압축 capacity (8 slot × d + fast weights)에 제약 — long context에서 degradation 예상
- **학습 전략**: Train short (Phase 1-2: 10-100K chars) → Eval long (Phase 4+: 1M 이상). State-based라 length extrapolation 유리
- **참고 연구**: Infini-attention (100× 압축, 1M retrieval 100%), Mamba (million-length scaling), Magic LTM-2-Mini (100M context), TTT-E2E (2M at 35×)

## 결정

- **`d = 1024`** — 슬롯 벡터 차원 (embedding dim)
- **`N = 8`** — 메모리 슬롯 개수 (`v_0` 포함하면 어레이 길이 9)

## `d = 1024`인 이유

**0.5–0.8B 스케일의 표준**. 이 근처 파라미터 수의 모델들은 대부분 `d=1024`:
- GPT-2 medium (355M): 1024
- Pythia-410M: 1024
- Mamba-370M: 1024
- OLMo-1B (1.1B): 2048 (위로 간 케이스)
- Llama-3.2-1B: 2048

**`d`가 담아야 하는 것**:
1. 한 턴 발화(수십~수백 char) 의미 압축 — 작으면 병목
2. 메모리 슬롯이 수십~수백 턴 맥락 요약 → 용량 필요
3. Encoder/Decoder 내부 공통 차원
4. 슬롯 간 연산의 공유 공간

**왜 1024**:
- 512 이하: char-level이라 정보 밀도가 낮은데 압축 공간이 좁아 의미 손실
- 1024: 여유. 선행 연구 다수 성공 스케일
- 2048+: 파라미터 폭증, Colab 학습 비용 급증

스케일업 필요시 1536 또는 2048로.

## `N = 8`인 이유

**대화 타임스케일의 로그 스케일 커버리지**가 기준.

슬롯별 실효 타임스케일 (게이트 편향 `b_i` 단조 증가로 induce):

| 슬롯 | 실효 타임스케일 |
|---|---|
| `v_1` | ~1-2턴 (직전 발화) |
| `v_2` | ~3-5턴 (최근 주고받기) |
| `v_3` | ~8-15턴 (대화 소주제) |
| `v_4` | ~30-50턴 (대화 주제) |
| `v_5` | ~100-200턴 (세션 초반) |
| `v_6` | ~500-1000턴 (장기 관계/페르소나) |
| `v_7` | ~2000-5000턴 (누적 지식) |
| `v_8` | 사실상 영속 (모델 "세계관") |

**왜 8**:
- **≤4**: 너무 성김. 사이 빈틈 큼.
- **≥16**: 이웃 슬롯 타임스케일이 거의 겹쳐 중복, 학습 난이도 ↑, 계산 낭비.
- **8**: 로그 스케일 `2^0 ~ 2^13` 범위 골고루 커버.
- 비유: Miller 7±2 (인간 작업 기억 용량), 일상의 시간 범주("현재/방금/오늘/이번 주/이번 달/…")와 부합.

## 단계별 스케일 (실험 흐름)

| 단계 | d | N | 대략 파라미터 |
|---|---|---|---|
| Phase 2 (로컬 sanity, TinyStories) | 256 | 4 | ~10M |
| Phase 3 (Colab 중간 실험) | 768 | 8 | ~150M |
| **Phase 4 (본학습 목표)** | **1024** | **8** | **~500-700M** |

**N은 스케일업에서 고정**. 슬롯 개수가 바뀌면 "i번 슬롯이 어떤 타임스케일"의 의미가 흔들리므로. 키울 땐 `d`만.

## 주의·재조정 조건

실험에서 다음이 관찰되면 조정:
- **특정 슬롯이 죽음** (계속 0에 가깝고 게이트 안 열림) → 해당 슬롯 타임스케일이 불필요 → N 줄이기
- **Hierarchy가 안 생김** (모든 슬롯이 비슷한 내용) → 게이트 bias `b_i` 초기화·학습률 재검토, 또는 수동 감쇠 추가 (기각한 메커니즘 부활)
- **`d` 병목** (encoder에서 의미 손실 크게 보임) → d=1536, 2048로
- **파라미터 초과** (Colab 메모리 못 맞춤) → d 줄이거나 encoder/decoder 깊이 축소

## 관련 결정들

- `architecture-memory-array.md` — 슬롯·게이트·β·ε 규칙
- `tokenizer-char-level.md` — char-level → 시퀀스 긴 → d가 의미 압축에 중요
- `dialogue-as-primitive.md` — 한 턴 = 한 발화 → d가 그 크기의 정보 담음
