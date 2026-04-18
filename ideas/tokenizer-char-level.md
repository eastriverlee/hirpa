# 토크나이저: 문자 단위 (character-level)

**상태**: 결정됨 (2026-04-17). 2차 논의로 **"전처리 압축 없음, 순수 grapheme 그대로"** 방식 확정.

## 아이디어

한 글자 = 한 토큰. 멀티바이트 문자(한글, CJK, 이모지 등)도 전부 **하나의 토큰**으로 처리. BPE/subword/word 개념 없음. **전처리 압축(Huffman/arithmetic coding 등) 적용 안 함** — 압축은 모델 내부 state가 담당.

## 의도

- 토크나이저 훈련·유지 부담 제거
- 어휘가 단순하여 OOV 없음 (Unicode 범위 안에서)
- self-evolving/GAN-like 학습 시 토큰 경계가 모델이 배워야 할 문제의 일부가 되지 않음
- "날 것의 글자"에서 의미가 스스로 구조화되는지 보고 싶은 연구 동기

## 논문 근거 (compression-as-tokenization.md 참조)

- **DeepMind "Language Modeling Is Compression"** (ICLR 2024): LM 자체가 범용 압축기 → 전처리 압축이 본질적으로 필요 없음
- **Schmidt & Reddy "Tokenization Is More Than Compression"** (2024, arxiv 2402.18376): 토크나이저의 압축률(CTC)과 downstream 성능의 상관관계 **0.241** (약함). 최적 압축 토크나이저 PathPiece는 18위. 정작 중요한 건 형태소·언어학적 정합성.
- **교훈**: 1 grapheme = 가장 원자적 언어학적 단위 → 형태소를 훼손하지 않는 가장 안전한 선택. 빈도 기반 압축(Huffman/arithmetic)은 오히려 이 정합성을 깰 위험.

## 열린 질문 (설계 대화 필요)

1. **단위 정의**: Unicode codepoint 단위? 아니면 grapheme cluster(시각적 글자) 단위? 예: 🇰🇷는 codepoint 2개로 구성, 한 글자처럼 보임. 'é'는 NFC/NFD에 따라 1 or 2 codepoint.
2. **어휘 구성**:
   - 전체 Unicode (~150K 할당 codepoint) vs 코퍼스 관찰 문자만 (~10-50K)
   - special tokens (BOS/EOS/PAD) 필요 여부
3. **정규화**: NFC로 통일할지? 원문 그대로 둘지?
4. **미관측 문자 처리**: 훈련 중 못 본 codepoint 등장 시 UNK? 아니면 전체 Unicode를 미리 할당?

## 설계상 파급 효과

- **시퀀스 길이 폭증**: BPE 대비 3-5배 길어짐. 한국어는 더 길게 (BPE 1토큰 ≈ 1.5-2 한글자 vs char-level 1글자=1토큰)
- **아키텍처 선택 제약**: O(n²) attention은 비현실적 → 선형 시간 아키텍처(SSM, 선형 RNN) 사실상 필수
- **정보 밀도**: 토큰당 정보량이 낮음 → 모델이 더 깊게 / 많이 봐야 함
- **임베딩 테이블 크기**: 전체 Unicode면 150K × d_model, 관찰 문자만이면 훨씬 작음
- **평가**: HellaSwag 등 BPE 기반 평가 프로토콜이랑 호환되는지 확인 필요

## 참고 구현

- **ByT5** (Google, 2021): UTF-8 byte-level. 256 vocab. codepoint는 여러 byte로 나뉨 — 우리 방식과 다름
- **Canine** (Google): Unicode codepoint-level + downsampling
- **CharFormer**: character-level + gradient-based subword 학습
