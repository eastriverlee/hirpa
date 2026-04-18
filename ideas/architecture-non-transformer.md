# 아키텍처: 비-트랜스포머 (공동 설계)

**상태**: 열림 (open) — 사용자와 대화로 결정

## 아이디어

토큰 믹싱 메커니즘을 트랜스포머(self-attention)가 아닌 다른 것으로 구성. 사용자와 공동 설계.

## 제약 (다른 결정들이 이 공간을 좁혔음)

1. **Char-level 토큰 → 시퀀스가 매우 김** (BPE 대비 3-5배). 한국어처럼 정보 밀도 낮은 언어는 더 길게.
   - **함의**: O(n²) self-attention은 비현실적. **선형 시간 아키텍처가 사실상 필수**.
2. **GAN-like 사전학습** — 학습 signal이 RL/판정일 수 있음.
   - **함의**: backward pass가 복잡할 가능성. 계산이 단순하고 재현성 좋은 구조가 유리.
3. **0.5-0.8B 파라미터, 2-5B 토큰 예산, Colab 환경**.
   - **함의**: 과도하게 커스텀한 CUDA 의존 구조는 피해야 함. Mojo 커널로 핵심 연산만.

## 후보 족보 (중립 요약, 추천 순위 없음)

### A. Selective State Space Models (SSM)
- **Mamba / Mamba-2** — 선택적 게이팅이 있는 SSM. S6 메커니즘. 선형 시간, 병렬 scan 가능.
- **S4 / S5** — Mamba 이전 SSM 원조.
- 장점: 긴 시퀀스, 추론 시 O(1) 메모리
- 단점: 복잡한 scan 커널, in-context retrieval 약점 (작은 사이즈일수록 두드러짐)

### B. 선형 RNN / 선형 Attention
- **RWKV** (v5/v6/v7) — 선형 RNN을 attention과 접목. 커뮤니티 활발.
- **RetNet** — chunk-wise parallel + recurrent dual form
- **GLA (Gated Linear Attention)** — 게이팅된 linear attention
- **HGRN2** — hierarchical gated linear RNN
- 장점: 선형, 비교적 이해 쉬움
- 단점: 모델별 성능 편차 큼

### C. 롱 컨볼루션
- **Hyena / StripedHyena** — 긴 convolution으로 attention 대체
- **M2 (Monarch Mixer)** — 구조적 행렬
- 장점: attention 없이도 동작
- 단점: 학습 안정성, 메모리 효율 이슈

### D. LSTM 재부흥
- **xLSTM** — sLSTM + mLSTM, 현대적 LSTM
- 장점: 순수 recurrent, 잘 이해되는 기제
- 단점: 최신 툴링 미성숙

### E. 하이브리드 (일부 attention 포함)
- **Jamba** — Mamba + soft attention 블록 섞음
- **Samba** — Mamba + Sliding Window Attention
- **Zamba** — Mamba 위에 전역 attention
- 장점: in-context 성능 보강
- 단점: 순수 non-transformer가 아닐 수 있음 (정의에 따라)

### F. 완전 새 설계
- 위 요소들의 새 조합
- 새로운 token mixing primitive
- char-level + GAN 목적에 특화된 구조

## 열린 질문 (대화 필요)

1. 위 족보 중 하나를 변형? 새로 조합? 완전히 새 것?
2. "메모리 상태"를 명시적으로 설계할까? (RNN style) 아니면 implicit?
3. 깊이 vs 폭 선호?
4. Char-level의 이점을 살리는 구조적 아이디어 (예: 계층적 downsampling)?
5. GAN-like 학습을 돕는 아키텍처 특성 (예: 반사실 생성 용이한 구조)?

## 제약들이 주는 신호

- 선형 시간 + char-level + self-play → **state-based (SSM/RNN) 쪽이 자연스럽게 끌림**. 단 최종 선택은 사용자.
