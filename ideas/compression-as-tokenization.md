# 압축이 토크나이저 역할을 할 수 있다 / Grapheme + Lossless Compression

**상태**: 탐색 중 (exploring) — char-level 결정을 어떻게 구현할지 영향

## 질문의 출처

"토크나이저 없이 압축만으로 충분하다"는 주장은 주로 다음 논문들에서 논의됨:

### 1. "Language Modeling Is Compression" (DeepMind, ICLR 2024)
- arxiv: 2309.10668
- **핵심 주장**: LM은 범용 무손실 압축기다. 압축률(bits per byte)이 다음 토큰 예측 성능과 동등.
- **토크나이저에 대한 관찰**: enwik8에서 ASCII(256 vocab, 토크나이저 없음)가 BPE 1K~20K vocab보다 **최종 압축률이 더 좋음**. BPE는 "고정 context 안에 더 많은 정보를 집어넣는" 트레이드오프.
- 함의: 토크나이저는 성능 향상이 아니라 **context length 압박을 해결하는 트릭**에 가까움.

### 2. Byte Latent Transformer (BLT) — Meta, 2024 (arxiv 2412.09871)
- **완전 토크나이저-프리**. raw bytes를 직접 받음.
- 핵심: **entropy 기반 동적 patching** — 다음 byte가 예측 쉬우면 긴 patch, 어려우면 짧은 patch. → 학습된 "자동 토크나이저" 같은 효과.
- 8B params, 4T bytes까지 스케일링. BPE 모델과 matching.

### 3. MambaByte / MegaByte — byte-level 가능성 입증
- MegaByte: 고정 patch로 bytes→patches, 1B/400B bytes에서 BPE 수준
- MambaByte: Mamba를 byte-level로

### 4. Training LLMs over Neurally Compressed Text (2024, arxiv 2404.03626)
- **문자 그대로**: 텍스트를 neural compression으로 압축한 후 그 위에서 LM 학습
- 가능은 하지만 까다로움 (압축 결과의 통계적 특성 문제)

### 5. Grapheme Pair Encoding (GPE) — ACL 2025
- Unicode **grapheme cluster**를 기본 단위로 사용 (사용자 방향과 정확히 일치)
- 타밀/신할라/힌디어 등에서 byte-level보다 우수
- 현대 토크나이저 연구에서 grapheme을 primitive로 취급하는 드문 예

### 6. "Tokenization Is More Than Compression" (Schmidt & Reddy, 2024)
- arxiv: 2402.18376
- **가설**: "corpus token count가 적을수록 downstream 성능이 좋다" (= 압축 많이 할수록 좋다)
- **결과**: 64개 언어모델 (350M~2.4B), 18개 토크나이저 변형, 10개 downstream 태스크 실험 → **가설 기각**
- **Pearson 상관 (CTC vs 정확도) = 0.241** (약한 양의 상관)
- 저자들이 만든 **PathPiece** (최소 토큰 최적 분할): 가장 "압축률" 좋은데 18개 중 18위 (꼴찌급)
- **정작 중요한 건**: pre-tokenization (word boundary 존중), vocabulary 초기화 방법(BPE로 init한 게 최고), 형태소 정합성
- 인용: *"compression is not a straightforward explanation of what makes a tokenizer effective"*
- **역 U자 곡선**: 압축 너무 많이 하면 오히려 성능 하락

## 두 논문의 종합 (DeepMind LMIC + TIMC)

겉보기엔 모순 같지만 다른 층위를 말함:
- **LMIC**: LM은 범용 압축기다 (모델 자체의 성질)
- **TIMC**: 토크나이저가 "더 잘 압축"한다고 downstream이 좋아지는 건 아니다 (전처리의 역할)

둘을 합치면: **"모델에게 압축을 맡기고, 전처리는 언어학적 구조에 충실하라"** — 이게 일관된 교훈.

## 사용자 제안 재구성

> grapheme cluster 단위로 하고 그걸 lossless로 압축해서 전달

이 제안은 아래 스펙트럼 어딘가:

| 스펙트럼 | A: 순수 grapheme | B: 정적 압축 | C: 동적 patch (BLT-style) | D: Neural compression |
|---|---|---|---|---|
| 개념 | 1 grapheme = 1 token | grapheme 스트림을 Huffman/arithmetic coding | entropy 기반 grapheme patching | encoder로 압축된 latent |
| vocab | Unicode 관찰분 ~10-50K | 불필요 (bit stream) | 계층적 | 학습된 코드북 |
| 손실성 | lossless | lossless | lossless (재구성 가능) | 손실/무손실 선택 가능 |
| 모델이 보는 것 | grapheme id 시퀀스 | bit stream | patch 시퀀스 (각 patch는 grapheme들의 군집) | 연속 latent |

## 핵심 인사이트 (DeepMind 논문 재해석)

- **"압축률"과 "context 효율"은 다른 축**
- 순수 grapheme (= 우리의 A): 압축률 좋음, context 길어짐
- BLT-style (= C): 양쪽 다 잡으려는 시도
- 사용자의 제안은 **B 또는 C 변형** 같음

## 열린 질문 (이게 지금 대화 주제)

1. **정적 압축(B)**: 예컨대 grapheme freq 기반 arithmetic coding 하면 모델 input은 **bit sequence**가 됨. 모델이 "bit를 언어로서" 학습해야 하는가? (실험적으로 흥미롭지만 매우 어려움)
2. **동적 patch(C)**: BLT처럼 entropy로 묶는 건 결국 **학습된 토크나이저**에 가까움 — 순수주의 관점에서 이탈?
3. **무손실성의 의미**: 압축/해제가 결정적(deterministic)이고 역산 가능하면 "lossless". 우리 목적에선 loss보다 **정보 보존**이 핵심.
4. **char-level 결정과의 관계**:
   - 단순 char-level: 이미 lossless (모든 grapheme = id). 추가 압축 없이 시작 가능.
   - char-level + 동적 patching: 효과적 압축이지만 "한 글자 = 한 토큰" 원칙과 충돌
5. **압축기를 모델에게 맡기기**: LM 자체가 압축기 (DeepMind 입장) → 전처리 압축이 불필요할 수 있음

## 내 생각 (참고용, 결정권은 사용자)

**TIMC 논문이 사용자의 char-level 결정을 오히려 뒷받침함**:
- TIMC 결론: 토크나이저가 성능을 올리는 건 "압축" 때문이 아니라 **형태소·언어학적 단위를 존중**하기 때문
- char-level (1 grapheme = 1 token)은 **가장 원자적인 언어학적 단위** — 어떤 형태소 분할도 훼손하지 않음
- → 순수 char-level (A)는 TIMC 관점에서 방어 가능한 선택

**반면 "lossless 압축 전처리 (B)"는 TIMC 관점에서 더 위험해짐**:
- arithmetic coding/Huffman은 빈도 기반 — 언어학적 구조를 **깨뜨림**
- 모델이 bit stream을 보게 되면 형태소 경계 신호를 잃음
- TIMC가 경고하는 "compression for compression's sake"의 전형

**LMIC 관점까지 종합**:
- 모델 자체가 압축기 (LMIC)
- 전처리 압축은 오히려 해로울 수 있음 (TIMC)
- → **전처리는 최소화하고(grapheme 그대로), 압축은 모델 state에게 맡긴다**
- 이는 state-based 아키텍처(SSM/RNN)의 hidden state가 "지금까지 본 것의 lossless 요약" 역할을 하는 것과 자연스럽게 맞물림

**다만 사용자의 "lossless 압축" 제안의 살아있는 각도**:
- BLT-style 동적 patching (C)은 **학습된 boundary** — 즉 "언어학적 구조"를 데이터에서 발견해서 압축. TIMC의 경고를 피할 수 있음 (경계가 의미 있게 설정되면)
- 하지만 이건 "압축이 따로 있다"기보다 "아키텍처의 일부로 압축이 내재됨" — 순수 char-level과 다른 길
