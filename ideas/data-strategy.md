# 데이터 전략 (상위 구조)

**상태**: 주요 결정 완료 (2026-04-18)

## 핵심 원칙

**프로그램 주도 + LLM 보조 하이브리드**. 순수 LLM 생성(초기 GLM 5.1 계획)은 힌디 테스트에서 스크립트 누출·문화 환각 관찰 후 폐기.

## 데이터 생성 Level

| Level | 방법 | 검증 |
|---|---|---|
| **1** | Grammar-aware slot filling | 문법 규칙 (코드) |
| **1.5** | 결정론적 char task (count, repeat, reverse 등) | 코드 직접 계산 |
| **1.7** | 제약 instruction (포함/배제/길이 등) | 코드 또는 코드+LLM judge |
| **1.9** | 문단 단위 구조 (1, 2, 3문단…) | 코드 (문단 수) + LLM judge |
| **1.95** | 장·책 단위 long-form | 구조 코드 + LLM judge |
| **2** | World model scenario simulation | 코드 (일관성) + LLM judge |
| **3** | Claude rephrasing (BeyondWeb 스타일) | 없음 (의미 보존) |
| **실** | 실제 데이터 혼합 | — |

세부: `data-verifiable-tasks.md` (Level 1.5~1.95), `data-world-model.md` (Level 2, 미작성).

## 합성/실제 비율 (언어별)

| 언어 | 합성 | 실제 | 비고 |
|---|---|---|---|
| English | 70% | 30% | |
| Chinese | 70% | 30% | |
| Japanese | 70% | 30% | |
| Spanish | 70% | 30% | |
| French | 70% | 30% | |
| Korean | 65% | 35% | 사용자 평가 |
| **Hindi** | **50%** | **50%** | GLM 전면 배제, Claude+프로그램만 |

## 언어 토큰 비중

| 언어 | % |
|---|---|
| English | 24 |
| Chinese | 18 |
| Japanese | 14 |
| Korean | 12 |
| Spanish | 13 |
| French | 12 |
| Hindi | 7 |

## LLM-as-Judge

- **Judge 모델**: **Opus 4.7** 주력, Haiku 4.5로 1차 스크리닝 (cost tiering)
- **GLM 5.1 judge 금지** (누출·환각 관찰)
- **평가 대상**: 창의성, 서사 일관성, 스타일, 문체 모방 등 코드 불가 항목
- **표본율**: 전수 아님 — 생성 데이터의 1-10% 샘플링, 대표 지표 모니터
- **참고**: MT-Bench (Zheng 2023), Prometheus (2024), G-Eval, Chatbot Arena

## "합성 금지 구역"

어떤 Level에서도 금지, 반드시 실제 소스:
- 속담, 관용구, 격언
- 시, 가사, 문학 인용
- 역사 인물 발언
- 문화 레퍼런스 (명절, 음식 전통, 지역 관습)
- 방언, 지역 표현
- 법률·의료 팩트

## Phase별 데이터 구성

| Phase | 구성 | 합성/실제 | 문단 분포 |
|---|---|---|---|
| **Phase 0** (Autoencoder) | Raw text (대화 아님 포함) | 0/100 | 혼합 |
| **Phase 1** (MLE warm-up) | Level 1+1.5~1.9+3 + 실제 | 70/30 | 1문단 70%, 2-3문단 20%, 짧은 발화 10% |
| **Phase 2** (GAN 본체) | Phase 1 분포 + A·B 생성 | 적대 | 1-3문단 50%, 장 30%, 짧은 20% |
| **Phase 3** (순수 self-play) | 실제 최소, A·B 자체 | — | 장 40%, multi-장 30%, 기타 30% |

## 문단·장·책 사다리 (long-form 목표)

메모리 슬롯의 로그 스케일 타임스케일과 정합:
- `v_1~v_3` ≈ 문장·문단
- `v_5~v_6` ≈ 장(chapter)
- `v_7~v_8` ≈ 책 전반

**현실적 기대치**:
- ✅ 1-10 문단 코히런트
- 🔶 짧은 장 (2-5K 단어) challenging
- ❓ 책 전체 (50-100K 단어) aspirational — 성공 시 획기적

데이터: Project Gutenberg + Wikisource 공공영역 책 + Claude 생성 short chapter.

## 품질 필터

```
원시 → [Script 순도]    — Unicode 블록 제한
     → [문법 검증]       — 언어별
     → [길이/반복]
     → [MinHash dedup]
     → [언어 판별 fasttext]
     → [제약 검증]       — Level 1.5~ 해당 제약
     → [LLM judge 샘플]  — 1-10%
     → 학습 데이터셋
```

## 실제 데이터 소스

### 다국어 대화
- WildChat, UltraChat 200K, OASST2, LMSYS-Chat-1M, Tulu3

### 한국어
- OASST2 KR, KoChat, HAE-RAE Hub, AI Hub 대화, KLUE

### 힌디어
- AI4Bharat Sangraha, IndicCorp v2, OASST2 HI, Hindi Wikipedia, Hindi OpenSubtitles

### Long-form (전 언어)
- Project Gutenberg (70K+ 책)
- Wikisource
- Archive.org 공공영역

## Claude의 역할

1. Template bank 작성 (Level 1)
2. Slot 사전 구축 + 수동 보완 (Level 1)
3. Scenario Card YAML 작성 (Level 2)
4. Rule engine Python 구현 (Level 2)
5. Level 3 rephrasing
6. 복합 제약 candidate 생성 (Level 1.7, 1.9)
7. Long-form 후보 생성 (Level 1.95)

## 미결정

- 총 token 예산 Level별 분배
- Scenario Card YAML 스키마
- Judge 호출 비용 예산
- 구현 우선순위
