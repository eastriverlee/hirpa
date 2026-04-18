# 아키텍처: 재귀적(프랙탈) 메모리 어레이

**상태**: 결정됨 (2026-04-18) — 메타 구조 원칙

## 결정

문자 → `v_0` 변환, 그리고 `u_0` → 문자 생성을 **별도 encoder/decoder로 만들지 않고**, 메모리 어레이 구조 자체를 **재귀적으로 사용**한다. 모든 계층이 동일한 수학적 형태.

## 계층 구조

```
┌─────────────────────────────────────────────────────────────┐
│ OUTER (대화 수준)                                            │
│   단위: 턴 (1 발화)                                          │
│   어레이: [v_0, v_1, ..., v_8]  (d=1024)                    │
│   v_0 = 이번 턴의 "요약"                                     │
│   v_1..v_8 = 턴 간 메모리 (1턴 ~ 수천 턴 타임스케일)         │
└──────────┬──────────────────────────────────────────────────┘
           │ v_0 생성 경로  ↑     ↓ v_0에서 출력 생성 경로
           │                     │
┌──────────┴──────────────────────────────────────────────────┐
│ INNER (발화 내부 수준)                                       │
│   단위: 문자 (char)                                          │
│   어레이: [u_0, u_1, ..., u_M]  (d=1024)                    │
│   u_0 = 현재 문자                                            │
│   u_1..u_M = 문자 간 메모리 (1 char ~ 문장 타임스케일)       │
│                                                              │
│   입력: chars 하나씩 주입 → 턴 끝에서 u_0 최종 상태가 outer v_0  │
│   출력: outer u_0가 inner 초기 상태 → chars 하나씩 생성       │
└─────────────────────────────────────────────────────────────┘
```

## 결정된 것

- **2 계층 (char → turn → dialog)**: 문장·단락 레벨 중간 계층은 처음엔 안 넣음. 필요시 추가.
- **동일 수식**: 두 계층 모두 `g_i · new_info + (1-g_i) · v_i` 업데이트 규칙, β 쓰기 경로, ε 읽기 가중치, 게이트 bias 단조성.
- **Inner N**: outer와 동일 N=8 슬롯 (또는 inner는 더 많게 할 수도 있음 — 문자 수가 많아서). **임시 결정**: Inner도 N=8로 시작, 실험에서 재조정.

## 미결정 (다음 질문들)

### Q1. 가중치 공유 (inner ↔ outer)

**결정 (2026-04-18): 완전 공유로 시작, 실패 시 하이브리드로 fallback**

- 1차 시도: **완전 공유** (진정한 프랙탈). 슬롯별 MLP_i, 게이트 파라미터, 읽기 가중치 등 inner·outer **전부 동일**. 파라미터 ~50M.
- 검증: 학습 중 hierarchy가 두 계층에서 제대로 induce되는지 관찰
- 실패 신호: inner와 outer 중 한쪽이 수렴 안 됨, 또는 hierarchy 붕괴, 또는 두 계층이 서로 간섭
- Fallback: **하이브리드** — 슬롯별 MLP는 공유, 게이트 bias `b_i`와 읽기 가중치 `w_i`만 계층별로 분리 (timescale 차이는 이 소수 파라미터가 흡수)

이유: 연구적 가치. 프랙탈이 실제로 학습되는지 먼저 확인하는 것이 중요. 안 되면 최소한의 분리로 회복.

### Q1. (기각된 대안)
- **완전 분리**: 파라미터 2배, 프랙탈 미학 상실 — 필요 없어 보임

### Q2. Inner의 세부
- Inner N (슬롯 개수): 8로 시작
- Inner M (시퀀스 길이, char 수): 가변 (turn 길이에 따라)
- **Inner v_0의 갱신 주기**: inner는 chars마다 움직이므로 매 char = 1 "inner turn". Outer는 매 turn (≈ 수십~수백 inner turns) = 1 "outer turn".

### Q3. 출력 생성 (decoding)
Inner를 거꾸로 돌린다는 개념:
- Outer u_0 → inner의 "초기 메모리 어레이" 로 세팅 (어떻게? 고정 mapping? 학습 사영?)
- 그 다음 inner를 돌리면서 매 step마다 char 하나 생성 (`u_0_inner → char logits`)
- 종료 조건: EOT 특수 char? 고정 길이?

### Q4. 학습
- Inner와 outer가 같은 gradient graph로 학습됨 (end-to-end)
- BPTT 범위: inner는 한 turn 내부, outer는 turns 간 — 분리 가능
- 손실: 다음 turn의 char 시퀀스 예측 (language modeling) + self-play 적대 손실

## 관련 선행 (참고용)

- **Chunker / History Compression** (Schmidhuber, 1991): 시퀀스를 재귀적으로 짧아지게 압축
- **Hierarchical RNN** (Chung et al., 2016): 다중 timescale recurrent
- **Clockwork RNN** (Koutnik et al., 2014): 명시적 multi-timescale
- **Hierarchical Attention Networks** (Yang et al., 2016): word→sentence→document
- **Universal Transformer** (Dehghani et al., 2018): 같은 layer 반복 적용
- **HRM (Hierarchical Reasoning Model)** (2024): 두 timescale recurrent, 최신

## 잠재 장점

- 수학적 우아함 — 전체 시스템이 한 primitive의 반복
- 파라미터 효율 (가중치 공유 시)
- 학습·디버깅 일관성 (한 규칙만 이해하면 전체 이해)
- **self-play GAN과 정합**: inner/outer 모두 embedding 공간이므로 gradient 전 구간 연속

## 잠재 위험

- Outer와 inner의 timescale 격차(100×)가 같은 함수로 처리 어려울 수 있음
- 학습 불안정 (재귀 구조는 gradient 폭주/소멸 위험)
- 디버깅 난이도 ↑ (어느 계층 문제인지 구분 어려움)
- 순수 프랙탈이 실제 작동한 선행 연구가 많지 않음 (연구적 도전)
