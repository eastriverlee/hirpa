# Verifiable Instruction Tasks (Level 1.5 ~ 1.95)

**상태**: 카테고리 합의 (2026-04-18)

## 원칙

모든 task는 **프로그램으로 답 생성 또는 검증** 가능해야 함. 검증 불가 항목은 **LLM-as-Judge** (Opus 4.7).

**전략적 가치**:
- Char-level 아키텍처의 구조적 강점 직접 활용 (BPE 모델 실패 영역)
- IFEval 표준 벤치 커버
- 무한 생성 + 완벽 검증
- 문단 사다리 → long-form 쓰기 역량 기반

## 카테고리 (A~O)

### A. 결정론적 char 조작 (답 = 코드 계산)

| 유형 | 예시 | 구현 |
|---|---|---|
| 문자 count | "strawberry에 r은?" → 3 | `s.count(c)` |
| 자모 count (KO) | "가나에 ㅏ는?" → 2 | `hgtk` |
| 부분문자열 count | "abab에 ab는?" → 2 | `s.count(sub)` |
| 위치 query | "apple 3번째?" → p | `s[i]` |
| 길이 | "몇 글자?" | `len(s)` |
| 반복 | "가나다 세 번" → 가나다가나다가나다 | `s * n` |
| 역순 | "거꾸로" | `s[::-1]` |
| 정렬 | "사전순" | `sorted(s)` |
| 유일 문자 수 | | `len(set(s))` |
| 첫/마지막 등장 | "p 처음 위치?" | `s.find(c)` |
| 공통/차이 | "공통 글자" | `set(a) & set(b)` |
| 회문 판별 | | `s == s[::-1]` |
| 자모 분해 (KO) | "김밥 몇 자모?" | `hgtk.decompose` |
| 한자 획수 | "好 몇 획?" | stroke dict |
| 음절 count | "가나다라 몇 음절?" → 4 | Hangul block count |
| NFC/NFD | | `unicodedata` |
| 스크립트 식별 | "ア는 어느?" | `unicodedata.name` |
| 대소문자 | "HELLO → 소문자" | `.lower()`, `.upper()` |

### A.1. 텍스트 치환 (Text Replacement) — 상세

결정론적 치환은 자주 쓰이므로 전용 subsection.

| 유형 | 예시 | 구현 |
|---|---|---|
| 단일 글자 모두 치환 | "apple에서 p를 q로" → aqqle | `s.replace(a, b)` |
| 부분문자열 치환 | "abcabc에서 ab를 XY로" → XYcXYc | `s.replace(sub, new)` |
| 단어 치환 | "John은 행복하다에서 John을 Mary로" | `s.replace(word, new)` |
| N번째 등장만 치환 | "첫 번째 p만 q로" / "마지막 p만" / "2번째" | 인덱스 기반 치환 |
| 범위 치환 | "3~5번째 글자를 X로" | slice 덮어쓰기 |
| 다중 동시 치환 | "a→b, c→d, e→f 동시에" | `str.translate` 또는 순차 치환 |
| 글자 스왑 | "a와 b를 서로 바꿔" | 임시 placeholder |
| 삭제 (빈 치환) | "모든 p 제거" | `s.replace(c, '')` |
| 삽입 | "p 뒤마다 X 삽입" | 정규식 sub |
| 대소문자 구분 있음/없음 | "A와 a 모두 치환" | `re.sub(flags=IGNORECASE)` |
| 패턴 기반 | "숫자 모두 *로" / "모든 모음 X로" | regex |
| 공백 처리 | "공백 → _" / "여러 공백 → 하나" | regex |
| Conditional | "받침 있는 글자 뒤 '을', 없는 뒤 '를'" | 언어 규칙 엔진 |
| 다국어 특수 | 중국어 简体↔繁体, 일본어 旧字体→新字体 | 사전 lookup |

**자가 수정 trace 예시** (복합 치환):
```
Q: "apple에서 'p'를 'PP'로, 'e'를 ''로 동시에 치환."

A trace:
  [접근1] 순차 처리 위험 — 순서 영향 가능
  [확인] p 위치: 1,2. e 위치: 4. 서로 겹치지 않음.
  [시도] p 먼저 처리: "aPPPPle" → e 제거: "aPPPPl"
  [검토] 원본 apple의 e 위치는 4. 치환 후에도 e는 한 곳. 성공.
  [최종] aPPPPl
```

### A.2. 한글 자모 수준 조작 (Korean Jamo-level)

Char-level + 한글 decompose의 native 조합. 아무 BPE 모델도 흉내 못 냄.

사용 도구: `hgtk` (`hgtk.letter.decompose`, `hgtk.letter.compose`).

| 유형 | 예시 | 구현 |
|---|---|---|
| **초성(자음) 치환** | "김밥의 초성 ㄱ을 ㅁ으로" → "밈밥" | decompose → 초성만 교체 → compose |
| **중성(모음) 치환** | "사과의 ㅏ를 ㅗ로" → "소고" | 중성 교체 |
| **종성(받침) 치환** | "밥의 받침 ㅂ을 ㅁ으로" → "밤" | 종성 교체 |
| **받침 추가** | "가에 받침 ㅁ 추가" → "감" | 종성 None→값 |
| **받침 제거** | "감에서 받침 제거" → "가" | 종성 값→None |
| **자모 단위 count** | "안녕에 ㄴ은? (자모 수준)" → 2 (안의 ㄴ, 녕의 ㄴ) | decompose 후 count |
| **초성만 추출** | "안녕하세요 초성체" → "ㅇㄴㅎㅅㅇ" | 초성 뽑기 |
| **중성만 추출** | "안녕 중성만" → "ㅏㅕ" | 중성 뽑기 |
| **종성만 추출** | "안녕 종성만" → "ㄴㅇ" | 종성 뽑기 |
| **자모 분해** | "김을 자모로" → "ㄱ+ㅣ+ㅁ" | decompose |
| **자모 결합** | "ㄱ+ㅏ+ㅁ = ?" → "감" | compose |
| **받침 유무 판별** | "다음 중 받침 있는 글자만 골라라" | 종성 ≠ None |
| **평음→경음 변환** | "가 → 까" / "ㄱ→ㄲ" | 경음 매핑 |
| **평음→격음** | "가 → 카" / "ㄱ→ㅋ" | 격음 매핑 |
| **모음 조화 변환** | "ㅏ계열 ↔ ㅓ계열" ("아프다→어프다" 가정) | 모음 group swap |
| **자모 caesar shift** | "ㄱ→ㄴ, ㄴ→ㄷ … 각 자모 +1" | 자모 index shift |
| **두벌식 입력 복원** | "rkskek → 가나다" | 키보드 매핑 |
| **한영 타자 치환** | "안녕 → dkssud" | 매핑 역변환 |

**응용**: 받침 기반 조사 선택 task ("다음 단어에 적절한 조사: '밥' + (을/를)?" → "을").

### A.3. 일본어 특수 조작

| 유형 | 예시 |
|---|---|
| ひらがな ↔ カタカナ | "あり → アリ" |
| 漢字 → よみ | "山 → やま" (사전 lookup) |
| 濁音 추가/제거 | "か → が" / "が → か" |
| 半濁音 | "は → ぱ" |
| 促音 삽입 | "いっぱい" 구조 |
| 長音 처리 | "おおさか" / "おーさか" 변환 |
| 送り仮名 분석 | "食べる" → 어간/활용 분리 |

### A.4. 힌디어 특수 조작

| 유형 | 예시 |
|---|---|
| मात्रा (matra, 모음 diacritic) 추가/제거 | "क + ा = का" |
| नुक्ता (nukta) 추가 | "ड → ड़" |
| 합자(संयुक्त) 분해/결합 | "क्ष → क + ष" |
| Devanagari ↔ 로마자 음차 | "नमस्ते → namaste" |
| 성(gender) 판별 | 어미로 남/녀 추론 |

### A.5. 중국어 특수 조작

| 유형 | 예시 |
|---|---|
| 简体 ↔ 繁体 | "国 ↔ 國" (OpenCC 사용) |
| Pinyin ↔ Hanzi | "hǎo → 好" (사전 lookup) |
| 부수 추출 | "好 → 女 + 子" |
| 획수 count | "好 → 6획" |
| 성조 표기 변환 | "hao3 ↔ hǎo" |

### A.6. 유럽 언어 특수 조작

| 유형 | 예시 |
|---|---|
| 악센트 유/무 변환 (FR, ES) | "café ↔ cafe" |
| Ligature (FR) | "œ ↔ oe" |
| 성·수 활용 (ES, FR) | "el gato → los gatos" |
| 동사 활용 (ES, FR) | "hablar → hablo/hablas/habla…" |
| Elision (FR) | "le + ami → l'ami" |
| 독일어 Umlaut | "ü → ue" transliteration |

### B. 구조·운율 (창의 + 제약 검증)

| 유형 | 제약 | 검증 |
|---|---|---|
| 하이쿠 | 5-7-5 음절 | 음절 counter |
| 단카 | 5-7-5-7-7 | 음절 counter |
| 아크로스틱 | 행 첫 글자 = 지정 | `first_chars == target` |
| 회문 생성 | 회문 | `s == s[::-1]` |
| 소네트/리머릭 | 행+운율 | rhyme check (+ judge) |

### C. 길이·분량

| 유형 | 검증 |
|---|---|
| 정확히 N 문장 | sent split + count |
| 최대 N 글자 | `len ≤ N` |
| 정확히 N 단어 | word count |
| N~M 범위 | count range |
| N 문단 | paragraph split |

### D. 내용 포함

| 유형 |
|---|
| 단어 필수 |
| 집합 중 N개 이상 |
| 순서 강제 |
| 자모 필수 (N번 이상) |
| 구문 필수 (질문 시작 등) |

### E. 내용 배제 (Lipogram)

| 유형 |
|---|
| 글자 배제 |
| 단어 배제 |
| 자모군 배제 |
| 스크립트 배제 (한자 없이/영어 없이) |
| 어원 배제 (한자어 금지/외래어 금지) |
| 품사 배제 (형용사 없이) |
| 문체 배제 (존댓말/반말 금지) |

### F. 포맷

| 유형 |
|---|
| 불릿 N개 |
| 번호 리스트 |
| 질문형만 |

### G. 특수 제약

| 유형 | 설명 |
|---|---|
| Pangram | 모든 자음 한 번 이상 |
| Isogram | 어떤 글자도 두 번 이상 X |
| Heterogram | 서로 다른 글자만 |
| 음소 제한 | "양순음만" (ㅂ, ㅍ, ㅁ) |
| 특정 받침만 | "받침 ㄴ만" |

### H. 복합 제약

- "봄에 대해 3문장, ㅏ 없이, 꽃 필수, 100자 이내"
- "하이쿠 + 특정 글자 금지 + 아크로스틱"

### I. 문단 수 제약

| 유형 |
|---|
| 정확히 N 문단 (1~10) |
| 서론-본론-결론 3문단 |
| 5-문단 에세이 |

검증: double-newline 기준 split + count.

### J. 장·책 구조 (long-form)

| 유형 | 검증 |
|---|---|
| N개 장, 각 장 X단어 | 구조 + 길이 |
| 장별 주제 | 주제 일관성 (judge) |
| 서론/전개/결말 | 구조 체크 + judge |

### K. 장-간 callback

"1장에 등장한 X가 3장에 재등장" — NER + 재등장 확인 (코드 가능).

### L. 일관성 (consistency)

| 유형 | 검증 |
|---|---|
| 주인공 이름/성별/나이 불변 | NER 추적 |
| 설정 consistent | LLM judge |

### M. 스타일 유지

| 유형 | 검증 |
|---|---|
| 일관된 시점 (1/3인칭) | 언어학적 파서 |
| 일관된 시제 | 파서 |
| 존댓말 레벨 유지 | 어미 pattern |

### N. Plot graph 준수

주어진 plot 개요(YAML) 순서대로 전개 — 주요 이벤트 등장·순서 확인.

### O. 문체·페르소나 모방

- "도스토예프스키 풍" / "하루키 풍"
- 순수 코드 불가 → **LLM judge (Opus 4.7) 전담**

## 구현 방식

### 방식 1: 결정론적 (Category A, 일부 C, I)

```python
def gen_count_char(s, c):
    return {'Q': f"'{s}'에 '{c}'는 몇 개? 숫자만.", 'A': str(s.count(c))}

def gen_repeat(s, n):
    return {'Q': f"'{s}'를 {n}번 반복.", 'A': s * n}
```

### 방식 2: Reject sampling (B, D, E, F, G, H)

```python
for _ in range(K):
    candidate = claude_generate(prompt_with_constraints)
    if verify_all(candidate, constraints):
        save({'Q': q, 'A': candidate})
        break
```

### 방식 3: LLM-as-Judge (J, L, M, O 일부)

```python
judge_score = opus_judge(candidate, rubric)
if judge_score >= threshold:
    save(...)
```

Judge 비용 절약: 1차 Haiku로 명백한 거절, 2차 Opus로 borderline만.

## 자가 수정 데이터 (think-aloud trace)

실패 후보 + 검토 + 수정 → 성공의 full trace 학습. rStar / Absolute Zero 스타일.

```
Q: 봄에 대해 'ㅏ' 없이 써줘.

A trace:
  [시도1] 따스한 봄바람이 분다
  [검토] 따(ㅏ), 바(ㅏ), 람(ㅏ) → 실패
  [시도2] 춥던 계절 끝에 꽃들이 피었네요
  [검토] 각 글자 분해 → ㅏ 없음 → 성공
  [최종] 춥던 계절 끝에 꽃들이 피었네요
```

Char-level 모델의 자기 검증 능력 직접 훈련.

## 난이도 커리큘럼

1. 결정론 task (A) — 볼륨 폭발
2. 단일 포함/배제 (D, E 단순)
3. 구조 형식 (B, I 단순 문단)
4. 복합 제약 (H)
5. 문단 다수 (I)
6. 장 단위 (J)
7. 책 단위 (J + K + L)
8. 자가 수정 trace (모든 카테고리 확장)

## 대화 포맷 포장

두 화자 아키텍처이므로 Q&A를 대화로:
```
A: '가나'에 'ㅏ'는 몇 개야? 숫자만.
B: 2
A: 정확해. '바나나'는?
B: 3
```

## 평가 벤치마크 매핑

- **SimpleStrawberry** (custom 500문제): A 카테고리
- **IFEval** (Zhou 2023): C, D, E, F
- **Custom Korean**: 자모 count, 조사 제약, 한자어 금지
- **Long-form eval** (custom): I, J — 문단·장 coherence

## 구현 순서

1. Category A 결정론 생성기 — 즉시 대량 가능
2. Category C 길이 제약
3. Category D, E reject sampling
4. Category B 구조·운율 (음절 counter 언어별)
5. Category I 문단 수
6. Category H 복합
7. Category J, K, L, M (long-form)
8. Category O (judge-only)
9. 자가 수정 trace

## 관련 연구

- **IFEval** (Zhou 2023): verifiable instruction 표준
- **MT-Bench / Prometheus**: LLM-as-Judge
- **rStar / Absolute Zero**: self-correction trace
- **BeyondWeb** (2508.10975): rephrasing 혼합
- **Oulipo / Perec**: 제약 문학 전통
