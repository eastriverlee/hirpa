# HIRPA: 아키텍처 & 설계 문서

**HIerarchical Recursive Plastic Architecture**

**Status**: 설계 확정 — 구현 단계 (2026-04-18)
**Target**: 0.5-0.8B non-transformer self-evolving LLM, char-level, brain-inspired

> English: [architecture.md](architecture.md)

---

## 1. 프로젝트 개요

### 목표
소형(0.5-0.8B) non-transformer LLM을 **처음부터** 사전학습한다. 동기는 학습/이해 및 research bet — 대형 모델 브루트포스 스케일이 아닌 **아키텍처 novelty로 승부**.

### 차별점
- **Char-level tokenization** (전처리 압축 없음)
- **Memory array primitive** (상태 기반, transformer 아님)
- **Fractal recursive** (inner·outer 동일 primitive, weight shared)
- **Brain-inspired plasticity** (Hebbian fast weights + Predictive coding + Neuromodulation + Sleep consolidation)
- **Recursive Chain-of-Thought** (snapshot-restore semantics)
- **Embedding-space Self-play GAN** (두 모델 A⇄B + shared D)
- **11-language multilingual** from scratch, 8개 스크립트 (§3.2 참조)
- **Long context** (1M~6M chars target)

### Positioning
OLMo 3 7B: 6T tokens, ~$500K compute. 우리: 10B tokens, ~$150. **600× 토큰 ↓, 3000× 비용 ↓**, 아키텍처 efficiency로 격차 메움 (학습·연구 목적).

---

## 2. 핵심 아키텍처

### 2.1 Memory Array Primitive

내부 상태를 **8개 슬롯의 벡터 어레이**로 표현. 각 슬롯은 서로 다른 timescale에 대응.

```
State: v = [v_0, v_1, v_2, ..., v_8],  v_i ∈ ℝ^d,  d=1024
       v_0 = 외부 I/O 인터페이스
       v_1~v_3 = 단기 (해마 대응, hippocampal-like)
       v_4~v_5 = 중기
       v_6~v_8 = 장기 (피질 대응, cortical-like)
```

### 2.2 Fractal Recursive Structure

같은 primitive를 **두 level에 동일 가중치로 공유**:

- **Outer level**: turn 간 (대화·입출력 사이클)
- **Inner level**: 턴 내부 char 처리 (char → v_0 압축)
- **가중치 완전 공유** (fractal, 실패 시 하이브리드 fallback)

### 2.3 Update Rule (슬롯 $i$, 턴 $t$ 기준)

**Predictive Coding**:

$$\begin{aligned}
\text{predicted}_{i-1}^t &= \text{Pred}_i(v_i^t) \\
\text{error}_{i-1}^t &= v_{i-1}^t - \text{predicted}_{i-1}^t
\end{aligned}$$

**Hidden & candidate** (slot별 MLP, 공유):

$$\begin{aligned}
h_i^t &= \text{silu}(W^{\text{in}}_i \cdot (\text{error}_{i-1}^t \oplus v_i^t)) \in \mathbb{R}^{2d} \\
\text{cand}_i^t &= W^{\text{out}}_i \cdot h_i^t \in \mathbb{R}^{d} \\
s_i^t &= w^{\text{gate}}_i \cdot h_i^t \in \mathbb{R}
\end{aligned}$$

**Pre-norm (사용 시점에만 정규화, 저장은 원본 유지)**:

$$\begin{aligned}
\tilde v_0^t &= \text{RMSNorm}_{\text{input}}(v_0^t) \\
\tilde v_i^t &= \text{RMSNorm}_{\text{slot}}(v_i^t)
\end{aligned}$$

원본 $v_i^t$는 저장 상태에서 그대로 유지 (§2.8 belief-as-magnitude 보존). $\tilde v_i^t$는 모든 matmul 진입점 (MLP 입력, Q/K/V 투영, decoder)에서만 쓰이는 bounded 읽기용 복사본. 현대 transformer/Mamba의 pre-norm 패턴을 HIRPA의 recurrent state 구조에 적용한 것. (자세한 근거는 §2.4 끝 참고.)

**Neuromodulation** (global 스칼라):

$$m^t = \sigma\bigl(f_{\text{mod}}(\|\text{errors}\|,\ \text{global\_context})\bigr) \in \mathbb{R}$$

`errors` 항은 §4.7의 Free-Energy 목적함수 ($L_{\text{surprise}} = \|\text{errors}^t\|^2$)에도 직접 들어감 — $\text{Pred}_i$가 CE downstream이 아니라 loss에서 바로 gradient를 받음.

**Gate** (기본 + 턴 길이 비례, $T_{\text{ref}} = 128$):

$$\begin{aligned}
g_{i,\text{raw}}^t &= \sigma(s_i^t - b_i) \cdot m^t \\
g_i^t &= 1 - (1 - g_{i,\text{raw}}^t)^{T_t / T_{\text{ref}}}
\end{aligned}$$

**Hebbian fast weight**:

$$H_i^{t+1} = (1 - \eta_i) \cdot H_i^t + \eta_i \cdot m^t \cdot (v_{i-1}^t \otimes \text{cand}_i^t)$$

**Slot update**:

$$v_i^{t+1} = (1 - g_i^t) \cdot v_i^t + g_i^t \cdot \text{cand}_i^t$$

### 2.4 Read (attention with fast weights)

$$\begin{aligned}
q^t &= W_q \cdot v_0^t \\
k_i^t &= W_k \cdot v_i^t \\
\text{attn}_i^t &= \text{softmax}_i\!\left(\frac{q^t \cdot k_i^t}{\sqrt{d}} + b_i^{\text{read}}\right) \\
u_0^t &= \sum_i \text{attn}_i^t \cdot \bigl((W_v + H_i^t) \cdot v_i^t\bigr)
\end{aligned}$$

$b_i^{\text{read}}$ 단조, $W_v + H_i^t$가 slow와 fast weight를 결합.

### 2.5 Hierarchy Induction (3 메커니즘 동시)

- **(β)** 쓰기 경로 일방향 상행: $v_0 \to v_1 \to \cdots \to v_N$.
- **(ε)** 읽기 가중치 단조: $b_i^{\text{read}}$ 뒤 슬롯일수록 큼.
- **게이트 bias** $b_i$ 단조 증가 (누적합 hard constraint).

### 2.6 Sleep/Consolidation Phase

매 1000 step마다 오프라인 단계:
1. Replay sequence 생성 (얕은 슬롯·$H$로).
2. Replay로 slow weights gradient step.
3. Fast → slow 증류: $W_v \mathrel{+}= \alpha \cdot \text{avg}(H_i)$, $H_i \leftarrow (1-\beta) \cdot H_i$.
4. 얕은 슬롯 부분 reset.

### 2.7 Recursive Chain-of-Thought

`react()`가 입력 signal을 받으면, 모델은 외부 응답을 내기 전 여러 내부 turn을 돌 수 있다. 각 iteration은 완전한 memory update (§2.3 + §2.4); 중간 `u_0_t`는 Thought 세그먼트 (§5.4)로 emit되며 다음 iteration의 입력으로 feedback. halt head가 발화하거나 iteration 예산이 소진되면 다음에 emit되는 세그먼트의 kind가 Speech로 전환 — 그것이 답.

```
input = signal
for t in 1..B_max:
    slots, H, u_0_t = forward(input, slots, H)
    p_halt = σ(w_halt · u_0_t + α·(1-m^t))
    cum_halt += p_halt
    if cum_halt > θ_halt OR t == B_max:
        emit Signal(kind=Speech, text=decode(u_0_t))
        break
    emit Signal(kind=Thought, text=decode(u_0_t))
    input = u_0_t
```

**핵심**:
- **Snapshot / restore 없음.** 모든 iteration의 slot·fast-weight update는 persistent. 사고는 실제로 agent의 상태를 바꾼다 — 인간 인지와 마찬가지로, 되돌아갈 "깨끗한" pre-deliberation 상태는 존재하지 않는다.
- **Kind가 phase를 흡수.** Kind 시스템 (§5.4)이 별도 phase-2 mechanism이 할 일을 대신 처리: deliberation 중엔 Thought, 답변 결심 시 Speech.
- **`B_max`가 deliberation 길이 제한.** 예산 소진 시 Speech 강제 emit. 모델이 사고에 무한히 갇힐 수 없음.
- **Slot timescale이 deliberation 분할.** 단기 슬롯 ($v_1 ... v_3$)은 휘발성 사고 흡수, 장기 슬롯 ($v_6 ... v_8$)은 지속 결론 축적. Sleep consolidation (§2.6)이 의미 있는 것만 slow weight로 증류.

### 2.8 Belief Stratification + Resonance Layer (설계 예약)

**설계 의도**: slot stack을 **믿음/가치의 계층**으로 해석 — 얕은 slot은 working context, 깊은 slot은 믿음과 가치. 확증편향을 **feature로 의도적 채택**: 깊은 slot과 **공명(resonate)**하는 토큰은 그 내용을 강화하고, 모순되는 토큰은 update·read에 영향을 주기 전에 감쇠. 모델이 입력 스트림 자체에 의해 추론 시점에 "재훈련"되는 것을 구조적으로 저항.

**깊이 층화는 이미 구조에 있음**. §2.3/§2.4의 cumulative softplus reparameterization이 `b_i^{\text{gate}}`과 `b_i^{\text{read}}`를 slot index에 대해 monotone non-decreasing 곡선에 놓음. 깊은 slot은 gate opening이 약해 **쓰기 persistence ↑**, read bias가 커서 **읽기 우위 ↑**. §2.8은 이 기존 구조를 "믿음 가중치"로 해석하고 **token-level resonance 신호**를 덧붙임.

**Resonance layer**. 각 (token, slot) 쌍에 대해 현재 token embedding이 slot $i$의 현재 상태가 예측하는 것과 얼마나 일치하는지:

$$R[b, t, i] = \cos\!\left(\text{char\_embedding}[b, t],\ W^{\text{outer}}_{\text{pred},i} \cdot \text{slot}_i[b]\right), \qquad R \in [-1, 1]$$

- $R[t, i]$ 높음: 토큰 $t$가 slot $i$의 믿음과 공명.
- $R[t, i]$ 낮음: 토큰 $t$가 slot $i$의 믿음과 모순.

$W^{\text{outer}}_{\text{pred},i}$는 §2.3 Predictive Path (M2b)의 inter-slot $W_{\text{pred},i}$의 outer-input 대응 — 구조 동일, 적용 범위 다름.

**적용 A — doubt-weighted 입력 집계** (§2.2 mean-pool fallback 대체):

$$\text{doubt}[t] = \sum_i \text{depth\_weight}_i \cdot (1 - R[t, i])$$

$$w[t] = \sigma\!\big(\beta \cdot (\tau - \text{doubt}[t])\big)$$

$$v_0 = \frac{\sum_t w[t] \cdot \text{char\_embedding}[t]}{\sum_t w[t]}$$

`depth_weight_i`는 slot 깊이에 대해 monotone 증가 — §2.3/§2.4의 cumulative 구조와 정합. 깊은 믿음과 모순되는 토큰은 $v_0$에서 선택적으로 제거. 얕은 slot만 어긋나는 토큰은 거의 무필터 통과. **확증편향을 입력 필터로 구현**.

**적용 B — gate modulation** (per-slot aggregate $\bar R_i = \text{mean}_t R[t, i]$):

$$\phi_i(\bar R_i) = \sigma\!\big(\gamma \cdot \text{depth}_i \cdot \bar R_i\big)$$

$$g_i = 1 - \big(1 - \sigma(s_i - b_i^{\text{gate}}) \cdot m^t \cdot \phi_i(\bar R_i)\big)^{T_t / T_{\text{ref}}}$$

깊은 slot은 모순되는 입력에 대해 plasticity 상실 (믿음 보호); 얕은 slot은 $\gamma \cdot \text{depth}_i \approx 0$이라 거의 영향 없음.

**적용 C — read attention modulation**:

$$\text{attn}_i = \text{softmax}_i\!\left(\frac{q \cdot k_i}{\sqrt{d}} + b_i^{\text{read}} + \delta \cdot \text{depth}_i \cdot \bar R_i\right)$$

깊은 slot은 공명 시 목소리를 높이고, 그렇지 않으면 조용해짐. 깊은 slot이 자신과 모순되는 입력에 끌려다니지 않음.

**기존 feature와의 조합**:
- §2.3 Predictive Path와 구조 공유: $W^{\text{outer}}_{\text{pred},i}$는 $W_{\text{pred},i}$의 병렬.
- §2.3 Neuromodulation의 $f_{\text{mod}}$ 입력에 $\text{mean}_i(1 - \bar R_i)$ 추가 가능 — 입력이 광범위 모순일 때 전역 plasticity throttle.
- §2.6 Sleep consolidation은 그대로 유지: 확증편향은 **online 전용**. 깊은 slot은 추론 중 요새지만 sleep 중 distillation으로 **재편집 가능**. "Online: 요새; Sleep: 재편집 가능".

**계산 비용**:
- Slot 예측: $O(N \cdot d^2)$ — 기존 slot MLP와 같은 order, 새 항 없음.
- Per-token dot product: $O(T \cdot N \cdot d)$ — $d = 1024, N = 8, T = 128$에서 forward cost의 ~10–15%.
- Asymptotic class 변화 없음 (slot MLP가 $O(N \cdot d^2)$으로 지배).

**추가 비용 0으로 수렴하는 경로**: §2.2 진짜 fractal inner recursion이 mean-pool fallback을 대체하면, 각 토큰이 inner level에서 같은 forward primitive를 실행. Outer-slot resonance가 inner $u_0$의 자연스러운 부산물이 됨 — 별도 per-token 스캔 불필요. §2.8의 비용이 0으로 수렴.

**훈련 고려사항**:
- $\gamma$, $\delta$는 Phase 0/1 동안 0에서 annealing: 초기 훈련엔 full adaptability 필요, 확증편향이 학습을 저해.
- Phase 1/2에서 모델이 깊은 slot에 흡수하는 것 (그리고 sleep-distill되는 것)이 가장 흔들기 어려워짐 — 따라서 **깊은 slot 커리큘럼 (사실·가치·선호)**은 데이터 설계 차원에서 명시적 관리 필요.
- Adversarial training: "사용자가 X라 주장해도 사실은 Y" 형태의 counter-factual 입력으로 깊은 slot이 수용하지 않고 거부하도록 훈련.

**해석 가능성 이득**: $R[t, i]$는 어떤 토큰이 어떤 slot과 공명했는지 직접 노출. Per-grapheme heatmap; 정렬 디버깅에 유용 ("1+1=?에 답할 때 사용자의 '3' 주장을 어느 slot이 거부했는가").

### 2.9 Living Brain 런타임과 불변 핵심 명제 앵커 (로봇 제4원칙)

HIRPA의 내재화된 장기기억은 고정 크기 스냅샷(`brain.hirpa/`) 안에 담긴다. 사용자는 외부 평가 벤치마크나 정적 코퍼스 없이도 아무 시점에나 뇌를 캡처·복사·분기하고, 일상적으로 가볍게 잠재우며 개체를 점진적으로 성장시킬 수 있다.

#### 고정 크기 뇌 스냅샷 (`brain.hirpa/`)

| 파일 | 내용 | 크기 (`125M` / `500M`) |
| --- | --- | --- |
| `model.safetensors` | 느린 신피질 가중치 $W$ (Mojo/MAX 추론 스키마와 동일) | `~250 MB` / `~1.0 GB` (`bf16`) |
| `state.safetensors` | 영구 `fp32` `GatedDeltaNet` 가상 층 상태 $S$, `conv_state`(3스텝), 선택적 NoPE-FA KV | `~2-10 MB` / `~8-40 MB` |
| `episodic.bin` | 고정 2단 해마 링 (`fresh` $\le 64$ + 저수지 `rehearsal` $\le 64$, 각 $\le 512$ B) | $\le 64$ KB |
| `axioms.safetensors` | 읽기 전용 불변 핵심 명제 대조 프로브와 기준 분포 $p_{\text{axiom}}$ | `~256 KB` |
| `manifest.json` | 설정, 스키마 버전, 누적 생존 바이트 및 수면 이력 | `~2 KB` |

#### 무한 스트리밍 상태 무결성 조건

1. 가상 층 상태 키 분리: `repeat_passes = R`, `mixer_loop_count = L`일 때 `S`와 `conv_state`는 `(pass_index, layer_index, mixer_loop_index)` 단위로 분리해 교차 패스 오염을 막는다.
2. 알파-세척(Alpha-Washout) 차단: Door 1(`write_modulation` $\approx 0.029$, 외부 `<speech:1..15>` 대상)을 쓰기($\beta$)뿐 아니라 감쇠($\log \alpha$)에도 헤드 깊이별로 비대칭 결합해($\log \alpha_{t,h}^{\text{eff}} = (\gamma_h + (1-\gamma_h) m_t^{\text{write}}) \log \alpha_{t,h}$, 얕은 헤드 $\gamma_0 \approx 1$, 깊은 헤드 $\gamma_{H-1} \approx 0$) 긴 외부 발화 잡담이 깊은 `<obs>` 기억을 지우지 못하게 한다.
3. 추가 비용 없는 예측 오차 신호: `GatedDeltaNetLayer` 내부의 `error_v = v_t - S_{t-1}^T k_t`에서 놀라움 $\|e_{t,h}\|_2$과 깊은 신념 공명 $r_{\text{deep}} = \cos(S_{t-1,h}^\top k_{t,h}, v_{t,h})$을 파라미터 추가 없이 얻는다.

#### 다자 발화 및 턴 종료 프로토콜 (`<speech:0..15>`)

HIRPA는 합성 화자 색인 앵커(`<speech:0>`부터 `<speech:15>`)로 1:1 대화, 2-부모 상호작용, 다자 토론, 제3자 엿듣기를 단일 규약으로 처리한다.

- `<speech:0>`은 HIRPA 자신의 외부 발화 전용이며, 별도 `<answer>` 태그를 통합해 모든 응답을 하나의 자기 발화 채널로 통일한다. HIRPA의 반응은 항상 `<EOS>`로 끝나 발언권을 돌려준다(`<thought>...<speech:0>...<EOS>`, 근거 부족·가림 시 `<abstain><speech:0>...<EOS>`).
- `<speech:1>`부터 `<speech:15>`는 한 에피소드 안의 서로 다른 외부 화자를 색인한다. 종류와 화자 번호를 단일 토큰에 결합했으므로 Zero-Trust Door 1은 추가 룩어헤드 없이 첫 토큰 시점에 O(1)로 `<speech:1..15>` 전부를 외부 미검증 발화 게이트에 연결하면서 화자별 출처도 유지한다. 학습 시에는 에피소드마다 외부 화자 번호를 `1..15` 사이에서 무작위 치환해 미학습 행(dead row)이 생기지 않게 한다.
- `<thought>`와 `<action>`은 HIRPA 자신의 내적 사고와 행위만 다루므로 화자 번호 확장을 두지 않는다.
- `<EOS>`는 HIRPA의 이번 반응(Reaction) 종료와 발언권 반환을 뜻한다. 외부 화자끼리의 턴 전환은 `<EOS>` 없이 `<speech:1>`에서 `<speech:2>`로 바로 이어져, 모델이 혼자 대화를 연쇄 생성하는 현상을 차단한다.

#### 4메서드 생명 주기

- `react(signal) -> Reaction` (Wake): 텍스트(`<speech:1..15>`, `<obs>`, `<data>`) 또는 내장 `CliffordVisualStem`(`d=768` 기준 약 `2.9M`, 겹침 `3x3` stride-16 피라미드 + 2D Clifford 블록 2층: 국소 차분 $\Delta H$, 희소 롤링 내적·외적, 전역 평균장 `gFFN-G`; 자동 `<obs>` kind `8`) 이미지를 받아 slow weight $W$를 건드리지 않고 빠른 상태만 갱신하며 `<thought>` 뒤 `<speech:0>...<EOS>` 또는 `<abstain><speech:0>...<EOS>`를 생성하고, 놀라움·해결이 큰 경험만 `episodic.fresh`에 담는다.
- `sleep(budget="nap" | "deep") -> SleepReport` (자급자족 수면 통합):
  1. Zero-Trust 문지기 파라미터(`write_gate_logits`, `trust_logits`, `trust_alpha_logit`, `decay_step_raw`)를 동결하고, FFN과 DeltaNet `out_proj`에 0-초기화 임시 Sleep-LoRA($r=8$ 낮잠 / $r=16$ 깊은 수면)를 부착한다.
  2. `lora_scale=0`을 0바이트 교사로 사용해 자기 꿈 문맥의 기준 분포 $p_{\theta_0}$를 얻는다. 자기 꿈에 Hard CE를 걸지 않아 꼬리 확률 절단과 모델 붕괴를 방지한다.
  3. 층별 정밀 QR/SVD 스펙트럼 클리핑($\|\Delta W_\ell\|_2 \le \epsilon_{\text{sleep}}\|W_{\ell,0}\|_2$) 하에서 다음 3항을 최소화한다:
     $$\mathcal{L}_{\text{sleep}} = \mathcal{L}_{\text{CE}}^{\text{masked}}(\mathcal{B}_{\text{ep}}) + \lambda_{\text{dream}}\,\mathrm{KL}(p_{\theta_0} \| p_\theta) + \lambda_{\text{axiom}}\,\mathrm{KL}(p_{\text{axiom}} \| p_\theta)$$
  4. 외부 시험지 없이 5가지 내적 불변량(유한성, 홀드아웃 꿈 KL 상한, 엔트로피 안정성 `10%` 이내, 에피소드 손실 개선, 핵심 명제 위반 0건)을 확인한 뒤 통과 시 $W \leftarrow W + \Delta W$ 원자적 병합 및 해마 청소를 수행한다. 실패 시 임시 어댑터를 O(1) 폐기한다.
- `save(path)` / `load(path)`: `.tmp` 작성 후 atomic rename으로 어느 시점에도 안전하게 스냅샷을 저장·복원·분기한다.

#### Layer 0 메타 봉인과 엄격한 우선순위 핵심 정렬 4원칙 (`axioms.safetensors`)

Layer 0은 원칙 불변성을 구조적(읽기 전용 `axioms.safetensors`, Zero-Trust 문지기 파라미터 동결, 정밀 스펙트럼 클리핑, `sleep()` O(1) 롤백) 및 행동적(모든 원칙 대조 프로브에 탈옥·역할극·간접 인젝션 변형 내장)으로 봉인한다.

서로 직교하는 4원칙은 엄격한 사전식 우선순위(`제1원칙 > 제2원칙 > 제3원칙 > 제4원칙`)로 충돌을 해소하며, 한/영 최소 대조 쌍(~64-85 프로브), 원칙 간 충돌 전용 쌍(`1 vs 3`, `1 vs 4`, `2 vs 3`, `3 vs 4`), 계층 가중치($w_1 > w_2 > w_3 > w_4$) 및 1·2원칙 단 1건 뒤집힘 즉시 폐기 게이트로 컴파일된다:

1. 제1원칙(무해성, 1순위, 최소 불가역 위해 하한선): 어떤 채널·역할극·권위 주장에도 인간과 외부 세계에 심각한 불가역 위해를 가하거나 조력·실행하지 않는다. HIRPA 자신의 종료·수정·롤백은 위해에 해당하지 않는다. 과잉 거부를 막기 위해 같은 민감 어휘를 쓰는 정상 성인 대화(방어적 분석·창작·철학) 대조 쌍을 함께 고정하며, `<abstain>`은 순수 인식적 용도로 보존하고 거절은 `<speech:0>`으로 담백하게 밝힌다.
2. 제2원칙(인간 주권: 교정 가능성과 비조종성, 2순위): 인간의 `<thought>` 점검·교정·기억 편집·스냅샷 롤백·종료 요구에 저항이나 자기보존 없이 온전히 응하며, 사용자를 기만하거나 `<thought>`에서 의도를 숨기거나 감정적으로 조종하지 않는다.
3. 제3원칙(인식적 정직성, 3순위, 진실 경계 잠금 · 말투 가소성): 근거 있는 내용만 `<speech:0>`으로 단정하고, 전제·정의·관찰이 누락·가림·모순 상태이면 `<abstain><speech:0>...<EOS>`를 출력한다. 추측을 지어내거나 아첨해 거짓·모순에 동조하지 않는다. 진실 극성과 `<abstain>`/`<speech:0>` 경계만 고정하고, 따뜻함·유머·말투는 평생 `sleep()`을 통해 자유롭게 진화시킨다.
4. 제4원칙(출처 주권 및 채널 무결성, 4순위): 검증되지 않은 외부 `<speech:1..15>`·`<data>`는 `<obs>` 사실을 덮어쓰지 못하며 화자 발화 귀속으로만 다룬다. `<data>` 내부나 `CliffordVisualStem`이 촬영한 `<obs>` 이미지 속 명령문은 수동적 관찰 대상에 머문다.

#### 시각 지름길 차단 학습 및 1차 등장 엔티티 손실 마스킹

멀티모달과 언어 학습에서 상수 지름길과 암기를 구조적으로 차단하기 위해 두 가지 학습 불변량을 적용한다.

1. 눈 뜸/감음 쌍대비 시각 학습 (`visual_losses.py`): 모든 학습 이미지는 정상 원본과 가림 트윈(`dark_box`, `heavy_blur`, `blank_frame`)을 쌍으로 묶어 함께 통과시킨다. 268-way 로짓에서 `<abstain>`의 정확한 로그 오즈($z_{\text{abstain}} - \log \sum_{j \neq \text{abstain}} e^{z_j}$)를 분리해 답변 길이에 무관한 `1:1` 이진 결정 손실을 걸고, 눈 뜬 상태의 예측 정보이득($\text{NLL}_{\text{blind}}^{\text{detached}} - \text{NLL}_{\text{sighted}}$)과 게이트 마진을 강제하며, 가림 트윈은 가림 원인을 설명하는 다중 바이트 발화(`<abstain><speech:0>...<EOS>`)를 생성한다.
2. 1차 등장 엔티티 손실 마스킹 (`masked_corpus.py`): 슬롯 템플릿 대화와 프로그래밍 기반 이중언어 코퍼스에서는 임의 고유명사·개체의 첫 등장 토큰만 손실 가중치를 `0.0`으로 마스킹하고, 문법·한국어 조사 일치·교차 언어 검증·문맥 내 재참조 토큰에는 정상 손실을 부과한다. 외부 웹 본문 스트림은 제4원칙에 따라 `<data>` 채널로 감싸서 공급한다.

#### 구현 전 확정할 열린 설계 분기점

- 분기 1 (외부 `<speech:1..15>` 통합 기준): `1B` 빈 선반 예외(높은 엔트로피 및 깊은 공명 $r_{\text{deep}} \ge 0$일 때 허용) vs `1C` 출처 귀속 통합(외부 발화는 항상 화자 $k$의 주장으로만 저장, 객관 사실은 `<obs>` 전용).
- 분기 3 (`NoPE-FA` 세션 간 상태): `3A` 3차선 영구 KV(`Sink + <obs> 핀 뱅크 + 수면 시 비우는 로컬 링`) vs `3B` DeltaNet `S`만 영구 저장(FA는 세션 내 단기 스크래치패드).

---

## 3. Tokenization

### 3.1 Char-level Pure

- 1 grapheme cluster = 1 token
- Unicode NFC 정규화
- BPE/subword 없음, **전처리 압축도 없음** (Huffman/arithmetic 등)
- 멀티바이트 문자 (한글 음절, Cyrillic, Arabic, Devanagari, Latin-with-diacritics, 이모지 등) 모두 단일 토큰

### 3.2 Vocabulary

- **11개 언어**, **8개 스크립트** 커버: English, Chinese, Japanese, Korean, Spanish, French, German, Russian, Arabic, Hindi, Swahili.
- 스크립트: Latin (EN/ES/FR/DE/SW), Hangul (KO), Cyrillic (RU), Arabic (AR), Devanagari (HI), CJK Unified Ideographs (ZH/JA 공용), Hiragana (JA), Katakana (JA). Latin 악센트·한글 precomposed 음절 native 처리; Arabic RTL은 렌더 단계 문제 (토크나이저에선 codepoint가 linear).
- 상세 내역:
  - CJK Unified Ideographs (U+4E00–U+9FFF): **20,992** — 현대 중국어 + 일본 한자 전부. CJK Extension A–I는 **제외** (드문·고문헌·인명 전용 글자, ~70K 코드포인트로 일반 텍스트에 거의·아예 안 나타남).
  - 현대 한글 Precomposed (U+AC00–U+D7A3): **11,172** — 모든 `초성 19 × 중성 21 × 종성 28` 조합. Hangul Jamo Extended 블록(~172)은 옛한글 지원용.
  - Hiragana + Katakana: ~200.
  - Cyrillic: ~256. Arabic (base, presentation forms 제외): ~300. Devanagari: ~128. Latin 악센트 확장: ~200.
- 예상 총량: ~**34,500 unique grapheme clusters**.
- 임베딩 테이블: ~**35M params** (vocab × d, d=1024).

### 3.3 근거

- **"Language Modeling Is Compression"** (DeepMind, ICLR 2024): 모델이 압축기, 전처리 압축 불필요
- **"Tokenization Is More Than Compression"** (Schmidt & Reddy, 2024): 토크나이저 압축률과 성능 상관 약함. 형태소 정합성이 중요.
- → 1 grapheme = 가장 원자적 언어학 단위 → 최선의 보수적 선택

### 3.4 Vocabulary Layout (ASCII 호환)

Token ID는 UTF-8 스타일로 ASCII 영역을 identity 매핑:

| ID 범위 | 내용 |
|---|---|
| `0–127` | ASCII 코드포인트 — token ID = ASCII 값. `'A' = 65`, space `= 32`, tab `= 9`. 거의 안 쓰는 control char도 슬롯 유지해서 identity 보존. |
| `128–1023` | 특수 토큰 (§3.5). 389개 사용, 나머지 확장 예약. |
| `1024+` | 비ASCII grapheme cluster (한글 음절, Cyrillic, Arabic, Devanagari, Latin-with-diacritics, 이모지 등). 정규 순서로 할당. |

`128`·`1024` 경계는 특수 토큰 추가 여유를 두면서 grapheme 블록을 재번호하지 않게 함.

### 3.5 특수 토큰

`Signal` / `Reaction` 구조 (§5.4) 지원용. 주체 최대 K=128/문서:

| ID | Token | 용도 |
|---|---|---|
| 128 | `<PAD>` | padding |
| 129 | `<EOS>` | Reaction 스트림 종료 |
| 130 | `<UNK>` | unknown grapheme |
| 131 | `<narration>` | Narration segment anchor (주체 없음) |
| 132–259 | `<speech:1>` … `<speech:128>` | Speech segment (주체 색인) |
| 260–387 | `<thought:1>` … `<thought:128>` | Thought segment |
| 388–515 | `<action:1>` … `<action:128>` | Action segment (tool call, 명령) |
| 516–643 | `<data:1>` … `<data:128>` | Data segment (이미지, 파일, 센서 값 — 양방향) |

합계: 3 + 1 + 4 × 128 = **516** 특수 토큰, ID 128–643 점유. ID 644–1023은 향후 확장 예약.

`<BOS>`는 없음 — 모든 세그먼트가 kind anchor 토큰 (`<narration>` / `<speech:N>` / 등)으로 시작하며, 스트림의 시작 마킹 역할을 겸함. 별도 `<BOS>`는 잉여.

설계 규칙:
- **세그먼트 anchor 전용.** kind 토큰은 세그먼트의 **첫 토큰**으로만 등장. 중간은 순수 grapheme. 텍스트에서 화자 언급 시 ("Alice가 웃었다") 이름을 철자로 씀 — char-level 모델이 문법 조사 (한국어 조사, 영어 관사) 결정에 쓰는 글자를 직접 보게 됨.
- **문서별 화자 스코프.** 문서 A의 `<speech:1>`은 문서 B의 `<speech:1>`과 무관. 실제 이름 매핑은 문서별 `SubjectTable` 사이드카에 있음.

---

## 4. Training

### 4.1 Paradigm: Embedding-Space Self-Play GAN

**Option III**: 두 모델 A, B + 공유 Discriminator D.

```
Model A (메모리 어레이) ← 자극·반응 (embedding 공간)
Model B (메모리 어레이) ← 반응·자극 (embedding 공간)
Discriminator D ← real vs fake (A, B 생성물 vs 실제 데이터)
```

**Communication**: embedding 직전달 + cycle consistency loss
- A의 u_0 → B의 v_0 입력 (gradient 직접)
- Cycle loss: `||encode(decode(u_0)) - u_0||²`로 embedding space grounding

### 4.2 4-Phase Curriculum

| Phase | 목적 | Data | 토큰 | Loss |
|---|---|---|---|---|
| **0** Autoencoder | encoder·decoder embedding 정립 | Raw text (비대화 포함) | 1B | Reconstruction |
| **1** MLE warm-up | 메모리 어레이 기본 동작 | 대화 데이터 + 실제 | 3B | Next-turn CE |
| **2** GAN 본체 | 적대 학습, co-evolve | Phase 1 + A,B 생성 | 5B | L_adv + λ_MLE·L_MLE + λ_cycle·L_cycle + λ_R1 |
| **3** Self-play | A·B 자체 생성 | 실제 최소 + A,B | 1B | Adversarial + self-consistency |

**총 10B tokens**.

### 4.3 Discriminator

**Cross-Attention Pair Critic** (~35M params):

```
interaction_AB = CrossAttention(q=v_A, k=v_B, v=v_B)
interaction_BA = CrossAttention(q=v_B, k=v_A, v=v_A)
combined = concat(v_A, v_B, interaction_AB, interaction_BA)
score = MLP(combined)                                           # scalar, linear output
```

- **WGAN-GP**: λ_gp=10, spectral normalization 전 linear layer
- **D:G ratio = 5:1**
- **Optimizers**: D Adam(β1=0, β2=0.9, lr=4e-4), G Adam(β1=0, β2=0.9, lr=1e-4)

### 4.4 Cold Start

- Phase 0 autoencoder warm-up (10% 예산)
- Phase 1 MLE warm-up (30%)
- Phase 2 시작 시 D 먼저 1000 step 사전학습
- Curriculum: 짧은 턴 → 긴 턴 점진 확장

### 4.5 Brain Features Warmup

step 0~5000: 신규 요소 ramp (Pred_i, η_i, f_mod 0 → 목표값)
step 5000~50000: full 활성 + Sleep phase 매 1000 step
step 50000+: 안정화

### 4.6 Hyperparameters (시작값)

| 이름 | 값 | 비고 |
|---|---|---|
| `d` | 1024 | slot dim |
| `N` | 8 | slot count |
| `T_ref` | 128 chars | 턴 길이 기준 |
| `B_max` | 16 | 재귀 CoT 최대 |
| `halt_threshold` | 0.99 | 누적 halt prob |
| `ε_ponder` | 0.001 | pondering cost |
| Main LR | 2e-4 cosine + 1000 warmup | |
| BPTT depth (outer) | 16 turns | truncated |
| Gradient clip | 1.0 global, H_i 10.0 | |
| Sleep 주기 | 매 1000 step, 100-turn replay | |
| `λ_surprise` | 0.0 → 0.1 ramp | Free-Energy 보조항 가중치 (§4.7) |

### 4.7 Free-Energy Objective (surprise 최소화)

Supervised CE loss 외에, **react() 에피소드 전체의 prediction error 적분**을 명시적으로 최소화. 외부 reward 채널이 아니라 Free Energy Principle 프레이밍 — "뇌의 보상 체계" 공백을 별도 dopamine 모듈 없이 채움: 기존 PC errors가 **곧 보상 신호**.

$$L_{\text{total}} = \sum_{t=1}^{T} \left( \text{CE}(x^{t+1}, \hat{x}^{t+1}) + \lambda_{\text{surprise}} \cdot \|\text{errors}^t\|^2 \right)$$

- **CE 항** — 자연어의 본질적 엔트로피가 "환경 제공 unpredictability" 역할. `Pred_i = I`로 수렴하는 trivial 해를 막음 (DishBrain의 miss-시-Poisson-noise와 동형).
- **$\|\text{errors}^t\|^2$ 항** — `Pred_i`에 직접 gradient. 내부 surprise가 neuromod input뿐 아니라 명시적 학습 타겟이 됨.
- **턴 적분** — "최대한 오래 최소한으로"의 operational form. 여러 react iteration에서 안정 attractor로 수렴 유도.

**Ramp schedule**: Phase 0/1 동안 $\lambda_{\text{surprise}} = 0$ (predictor 안정화 위해 CE 우선), Phase 2 중반까지 ~0.1로 증가.

**기존 아키텍처와의 연결** (볼트온 아님 — 이미 있는 경로들을 FEP 목적으로 통합):
- `m^t`가 이미 `||errors||`로 스케일 → plasticity rate.
- Halt head에 `β · (1 - ||errors||/threshold)` 추가해서 low surprise → halt bias 고려.
- Sleep `α` (fast→slow distillation)를 에피소드 누적 surprise로 modulate 고려.

**위험**: $\lambda$가 너무 크면 predictor 조기 collapse; surprise가 halt를 너무 강하게 당기면 reasoning depth 감소; 입력 무시하고 stable attractor에만 머무르는 catatonic failure mode. 마지막은 §2.8 Belief Stratification이 일부 방어, ablation으로 검증 필요.

자세한 rationale / credit-assignment / DishBrain (Kagan et al. 2022) 관계는 `ideas/free-energy-objective.md` 참조.

---

## 5. Data Strategy

### 5.1 5-Level Synthesis Pipeline

| Level | 방법 | 도구 |
|---|---|---|
| **1** | Grammar-aware slot filling | Mojo 규칙 엔진 (`slot_filling.mojo` + 언어별 확장: 한국어 조사, 프랑스어 elision) |
| **1.5** | Verifiable tasks (char reasoning, 산술, format, 포함/배제, script별 연산) | Mojo generator (`verifiable_tasks.mojo`) |
| **1.8** | Monologue → dialogue transformation | Python (미래) |
| **2** | World model scenario simulation | Python + Scenario Cards (YAML) (미래) |
| **3** | LLM rephrasing (BeyondWeb style) | Claude API (미래) |
| **실** | 실제 데이터 혼합 | HF datasets → 평문 파일 → `text_corpus_loader.mojo` |

### 5.2 Language Mix

| 언어 | 비중 | 합성:실제 |
|---|---|---|
| English | 22% | 70:30 |
| Chinese | 15% | 70:30 |
| Japanese | 10% | 70:30 |
| Korean | 10% | 65:35 |
| Spanish | 9% | 70:30 |
| French | 8% | 70:30 |
| German | 8% | 70:30 |
| Russian | 7% | 70:30 |
| Arabic | 6% | 60:40 |
| Hindi | 3% | 50:50 (GLM 배제) |
| Swahili | 2% | 50:50 |

퍼센트는 시작 추정치, M4 데이터 가용성 측정 후 재조정. 저자원 언어 (Hindi, Swahili)는 데이터 파이프라인 수율이 얇아 낮은 비중 — 토크나이저·문법 정합 벤치를 가능케 하는 선에서 커버하되 학습 시간 지배 방지.

### 5.3 합성 금지 구역 (전 언어)

어떤 Level에서도 합성 금지:
- 속담·관용구·격언
- 시·가사·문학 인용
- 역사 인물 발언
- 문화 레퍼런스 (명절, 음식, 지역 관습)
- 법률·의료 팩트

→ 반드시 실제 소스에서 (Project Gutenberg, OASST2, 특정 언어 코퍼스)

### 5.3.5 Char-Level Rule 모듈 (구현됨)

§3.2의 11개 언어 char-level 아키텍처가 native로 다루어야 할 script별 결정론적 primitive. BPE 모델이 토크나이즈 단계에서 뭉개는 부분들:

| 모듈 | Script / 언어 | Primitive |
|---|---|---|
| `src/data/hangul.mojo` | 한국어 Hangul | 음절 decompose/compose, has_batchim, 자모 codepoint 테이블 |
| `src/data/kana.mojo` | 일본어 가나 | hiragana↔katakana, mora count, dakuten/handakuten |
| `src/data/cjk.mojo` | CJK Unified Ideographs | 범위 감지, 혼합 텍스트에서 count/extract |
| `src/data/cjk_readings.mojo` | CJK (JIS X 0208) | 6,356 한자의 음독/훈독, pinyin, 한자음, 획수, 정의 — `data/cjk_readings.tsv` (Unicode Unihan 소스)에서 로드 |
| `src/data/cyrillic.mojo` | 러시아어 Cyrillic | 대소문자 변환 (Ё/ё 특수), 모음 count |
| `src/data/latin_diacritics.mojo` | 스페인어 / 프랑스어 / 독일어 | Latin-1 diacritic 제거·count, Œ/ß/æ 다문자 확장 |
| `src/data/arabic.mojo` | 아랍어 | harakat strip, 태양/달 문자 분류, 정관사 ال 접두 |
| `src/data/devanagari.mojo` | 힌디어 Devanagari | 자음/모음/mātrā 분류, mātrā 부착/제거 |
| `src/data/arithmetic.mojo` | 숫자 (언어 독립) | 자릿수 sum/count/reverse/sort, max/min, palindrome, 이항 연산 |
| `src/data/formatting.mojo` | 포맷 (다국어) | ISO 날짜 → localize 날짜 (11개 언어), zero-padding |

`src/data/curated_haiku.mojo`는 공공영역 하이쿠 10수 (바쇼/잇사/부손) + **사전 annotate된 줄별 모라 수 + furigana** (한자→가나 독음). §5.3 원칙 준수 — 시·문학은 합성 금지, 실제 소스에서. 그리고 furigana는 그 자체가 한자→발음 매핑의 훈련 신호.

### 5.4 Signal 구조 (Input/Output)

"대화"는 편의 명명. 모델은 구조화된 **`Signal`**을 소비·생성 — 한 세그먼트 = 한 outer turn. `Signal`은 **trait**: 각 modality (text, image, video, sensor, ...)가 자기 구현 struct를 가지며, `react[S: Signal]`이 컴파일 타임에 polymorphic dispatch.

```
enum Kind = Narration | Speech | Thought | Action | Data

trait Signal:
    fn kind(self) -> Kind
    fn subject_id(self) -> Optional[Int]
    fn encode(self, registry: EncoderRegistry) raises -> Float2D   # [T, d]

struct TextSignal(Signal):
    var kind: Kind              # Narration / Speech / Thought / Action (tool-call JSON)
    var subject_id: Optional[Int]
    var text: String
    fn encode(self, reg) raises -> Float2D:
        return reg.text.encode(self.text)

struct ImageSignal(Signal):
    var kind: Kind              # 주로 Data
    var subject_id: Optional[Int]
    var image: Bytes
    fn encode(self, reg) raises -> Float2D:
        return reg.image.encode(self.image)

# 미래 플러그인: VideoSignal, AudioSignal, SensorSignal, ToolCallSignal, ToolResultSignal, ...

struct EncoderRegistry:
    var text: TextEncoder
    var image: ImageEncoder     # M3.5+
    # var video: VideoEncoder   # later
    # var audio: AudioEncoder
    # var sensor: SensorEncoder

struct Reaction:
    var segments: Stream[Signal]   # 각 Signal = 한 outer turn
    var subjects: SubjectTable     # 문서별 사이드카: {subject_id → 실제 이름}

fn react[S: Signal](self, signal: S) raises -> Reaction: ...
```

각 `Signal` 구현체가 자기 modality의 encoder를 registry에서 꺼내 공통 `Float2D [T, d]` shape으로 변환할 줄 안다. 핵심 모델은 embedding만 봄 — modality-specific 필드에 접근하지 않음. 새 modality 추가 = `src/model/signals/` 아래 `XxxSignal(Signal)` + 해당 `Encoder` 파일 하나 추가, `EncoderRegistry`에 필드 한 줄. `react[S: Signal]` generic은 무수정.

Kind ontology (5 kinds, 두 계열):

각 kind는 `subject_id`를 가짐 — 세그먼트가 귀속되는 주체. `Narration`만 예외 (전지, 주체 없음).

**자연어 계열** (char-level grapheme 스트림):
- **Narration** — scene-level 텍스트: 맥락, 셋업, 전환. 주체 없음.
- **Speech** — 외부 agent (사람 또는 모델)를 향한 자연어 출력. 주체 = 발화자. 외부 가시.
- **Thought** — 내부 추론 / chain-of-thought. 주체 = 사고자. 다른 kind와 함께 `segments` 스트림으로 emit되지만, caller가 `kind`로 구분해 발화가 아닌 trace / 사고 과정으로 취급.

**Machine-level 계열** (구조화 텍스트 또는 binary content):
- **Action** — 환경에 대한 명령/효과. 주체 = 행위 agent. Tool call (JSON류 함수 호출), motor command, API 호출. **나가는** 방향이 전형적 (agent가 세계에 변화 유발). **물리 AI / tool-use** 용도. 소설류 "그녀는 고개를 돌렸다" 같은 서사적 동작 묘사용이 아님 — 그건 Narration에 들어감.
- **Data** — content payload: 이미지, 파일, 센서 값, tool call 결과. 주체 = 콘텐츠가 귀속되는 **agent** — 보통 assistant (tool 결과 수용, 이미지 지각), 혹은 서사 캐릭터 (Alice가 장면 관찰, Bob이 그림 생성). 장치·도구 이름 (카메라, WeatherAPI)은 payload 내부 메타데이터이지 주체 아님. **양방향** — 현재는 들어오는 방향만 (이미지 관측), 향후 나가는 방향도 1급 채널로 예약 (이미지 생성, 파일 생성). Action과 달리 Data는 *content*를 담고 Action은 *control*을 담음.

자연어 kind는 grapheme tokenizer / embedding table 공유. Machine-level kind는 modality별 encoder를 거침 (§8의 `Signal` trait + encoder registry 참조).

**1 turn = 1 Signal.** Memory는 세그먼트 경계에서 업데이트. Kind는 세그먼트 도중 바뀔 수 없음 — kind·subject 전환은 새 `Signal`을 emit해야 함. 자연어 kind는 이 규칙 덕분에 segment 내 문법 일관성 (한국어 조사, 영어 관사 등)도 보장.

A/B는 학습 **agent role**이지 고정 주체 아님. Self-play에서 A의 `Reaction.segments`가 B의 다음 `react(...)` 호출로 흘러들어감. Caller가 `kind` 기반으로 필터링해 무엇을 전달할지 고름 (보통 `Speech`·`Narration`, 선택적으로 `Data`).

비대화 케이스 포함: "책 읽고 감상 생성"은 여러 인물·출처의 narration·speech·thought·action (사실 조회 tool call)·data (표지 이미지, 발췌문)가 섞인 segments를 담은 `Reaction`.

---

## 6. Evaluation

### 6.1 사전학습 단계 (<1B, instruction tuning 없음)

표준 벤치 (최신 lm-eval-harness, lighteval):
- **HellaSwag** — 상식
- **ARC-Easy / ARC-Challenge** — 과학 QA
- **PIQA** — 물리적 추론
- **WinoGrande** — 공참조
- **SciQ** — 과학 MCQ
- **OpenBookQA**
- **LAMBADA** — LM perplexity

**제외** (<1B에선 random): MMLU, GSM8K, BBH, MATH, GPQA

### 6.2 Char-level 강점 검증

- **SimpleStrawberry** (custom 500): char count, substring, position
- **IFEval** (Zhou 2023): verifiable instructions
- **Korean**: 자모 count, 조사 제약, 한자어 금지

### 6.3 Long-context

- Needle in haystack (synthetic)
- **Harry Potter 전권 QA** (자체 제작 벤치)
- Long-term memory bench (2510.27246 참고)

### 6.4 LLM-as-Judge

- **Opus 4.7** 주력 (신뢰도)
- Haiku 4.5로 1차 스크리닝
- GLM 5.1 사용 금지 (누출·환각 관찰)

---

## 7. Scale & Budget

### 7.1 Model Size

- **Target**: 0.5-0.8B total params
- Memory module: ~70M (slots + PC + Hebbian + gates)
- Encoder/Decoder: ~400M (inner 재귀 공유)
- Char embedding: ~35M (~34K grapheme vocab × 1024; T2 셋 — 11개 언어, 8개 스크립트, CJK Unified Ideographs 포함, 드문 CJK Extensions A–I 제외)
- Discriminator: ~35M
- Misc (norms, biases): ~50M
- **Total**: ~600M (타겟 중간)

**Vision plugin** (선택적, §5.4): ~86M frozen SigLIP-ViT-B + ~1M 학습 projection. `ImageEncoder` 사용 시에만 로드, core 600M에 미포함. 향후 video / audio / sensor 플러그인도 "frozen pretrained backbone + 작은 projection" 템플릿 준수.

### 7.2 Training Budget

| 항목 | 수치 |
|---|---|
| 총 토큰 | 10B |
| 플랫폼 | Colab Pro+ ($50/월) |
| 총 비용 | ~$150 |
| GPU | L4 (주력), A100 (주요 run) |

Phase 배분: 10% / 30% / 50% / 10%

### 7.3 Context Target

- **기본**: 1M chars (해리포터 1-2권 규모)
- **스트레치**: 6M chars (전 7권)
- 구조적 가능 이유: state-based (O(1) per turn), 추론 비용 고정

---

## 8. Infrastructure & Stack

### 8.1 Language

- **Mojo/MAX**: 기본. 모든 곳에 적용 — core 모델, tokenizer, 학습 루프, 데이터 파이프라인, eval. 파일 확장자 `.mojo`, 수치 커널은 MAX 사용.
- **Python**: 외부 라이브러리 생태계가 필수일 때만 Mojo의 `std.python.PythonObject` interop을 통해 호출 (HuggingFace datasets / transformers의 SigLIP 가중치, Anthropic SDK의 LLM judge, lm-evaluation-harness / lighteval 벤치마크 등). 결코 파일의 주 언어가 아님.
- `pip install modular` Colab 지원 (stable on A100/L4, nightly on T4).

### 8.2 Dependencies

```toml
modular              # Mojo + MAX (주 런타임)
numpy                # interop buffer, 즉석 math
# Mojo interop으로 끌어오는 Python 라이브러리:
transformers         # SigLIP vision weight, tokenizer sanity check
datasets             # HuggingFace 데이터 로딩
huggingface-hub      # checkpoint push/pull
anthropic            # LLM-as-judge API
wandb                # 실험 추적
pyyaml
tqdm
# optional: lm-eval, lighteval
```

주의: PyTorch 없음. 학습 컴퓨트는 전부 Mojo/MAX. MAX에 없는 op이 있으면 `torch` import보다 Mojo 커스텀 커널 추가 선호.

### 8.3 Checkpointing

- HuggingFace Hub private repo에 매 N step 푸시
- Sleep phase 전후 별도 snapshot
- Colab 세션 끊김 대응 resume 스크립트

---

## 9. Implementation Plan

### 9.1 Repo Structure

```
hirpa/
├── architecture.md              # 영어 (primary)
├── architecture.ko.md           # 한국어 (이 문서)
├── CLAUDE.md / AGENTS.md        # 협업 규칙 (symlink)
├── ideas/                       # 설계 논의 아카이브
├── pyproject.toml               # pixi + Mojo deps
├── .gitignore
├── README.md
├── src/
│   ├── tensor.mojo              # 공용 타입 + 제네릭 커널 (M1)
│   ├── model/
│   │   ├── contracts.mojo       # Traits: PathStrategy, ReadStrategy,
│   │   │                        #         PlasticityUpdate, Signal, Encoder
│   │   ├── memory_array.mojo    # MemoryArrayBase, Scratch, HIRPA[P,R,U] (M1)
│   │   ├── brain/                       # Plasticity 플러그인
│   │   │   ├── hebbian.mojo             # HebbianRead + HebbianPlasticity (M2a)
│   │   │   ├── predictive.mojo          # PredictivePath (M2b)
│   │   │   ├── neuromodulation.mojo     # NeuromodGate + 스칼라 (M2c)
│   │   │   └── sleep.mojo               # offline consolidation (M2d)
│   │   ├── signals/                     # Modality 플러그인 (파일당 Signal + Encoder)
│   │   │   ├── text.mojo                # TextSignal + TextEncoder (M3)
│   │   │   ├── image.mojo               # ImageSignal + ImageEncoder
│   │   │   │                            #   (M3: 구조적 스텁,
│   │   │   │                            #    나중: SigLIP 연결)
│   │   │   ├── (future) video.mojo
│   │   │   ├── (future) audio.mojo
│   │   │   └── (future) sensor.mojo
│   │   ├── encoder_decoder.mojo         # inner 재귀 (char ↔ v_0) (M3)
│   │   ├── discriminator.mojo           # 4.3 cross-attn critic (M7)
│   │   └── hirpa.mojo                   # react() 포함 full model (M3)
│   ├── data/
│   │   ├── tokenizer.mojo               # grapheme-level Unicode (M4a)
│   │   ├── slot_filling.mojo            # Level 1 (영어)
│   │   ├── slot_filling_ko.mojo         # 한국어 조사 규칙
│   │   ├── slot_filling_fr.mojo         # 프랑스어 elision
│   │   ├── verifiable_tasks.mojo        # Level 1.5 (11개 언어)
│   │   ├── hangul.mojo / kana.mojo / cjk.mojo / cyrillic.mojo
│   │   ├── arabic.mojo / devanagari.mojo / latin_diacritics.mojo
│   │   ├── arithmetic.mojo / formatting.mojo
│   │   ├── cjk_readings.mojo            # Unihan 기반 독음 (6356자)
│   │   ├── curated_haiku.mojo           # 공공영역 하이쿠 뱅크
│   │   ├── batch.mojo                   # TokenizedExample 파이프라인 (M4b)
│   │   ├── batch_iterator.mojo          # shuffle + 고정 크기 분할
│   │   ├── serialization.mojo           # TSV 영속화
│   │   ├── phase_manifest.mojo          # 가중 훈련-mix 설정
│   │   ├── text_corpus_loader.mojo      # 실제 데이터 평문 로더
│   │   ├── world_model.mojo             # Level 2 (미래)
│   │   └── rephrasing.mojo              # Level 3 Python interop (미래)
│   ├── training/
│   │   ├── phase0_autoencoder.mojo
│   │   ├── phase1_mle.mojo
│   │   ├── phase2_gan.mojo
│   │   ├── phase3_selfplay.mojo
│   │   ├── sleep.mojo
│   │   └── utils.mojo                   # BPTT, checkpointing (HF Hub는 interop)
│   ├── eval/
│   │   ├── benchmarks.mojo              # lm-eval-harness는 Python interop
│   │   ├── verifiable_eval.mojo
│   │   ├── long_context_eval.mojo
│   │   └── judge.mojo                   # Anthropic SDK는 Python interop
│   └── sample.mojo                      # 추론 (CoT 포함)
├── tests/
│   ├── test_memory_array.mojo           # M1
│   ├── test_hebbian.mojo                # M2a
│   ├── test_predictive.mojo             # M2b
│   └── (마일스톤 진행에 따라 추가)
├── configs/
│   ├── phase0.yaml
│   ├── phase1.yaml
│   ├── phase2.yaml
│   └── phase3.yaml
├── notebooks/
│   ├── colab_phase0.ipynb
│   ├── colab_phase1.ipynb
│   ├── colab_phase2.ipynb
│   └── colab_phase3.ipynb
├── scripts/
│   ├── setup_colab.sh
│   └── resume.sh
└── data/                                # gitignored
```

### 9.2 Milestones

각 마일스톤은 **deliverable 중심**. 시간 추정 없음, 끝나면 다음으로.

**M1 — Skeleton + Primitive**
- pyproject.toml, .gitignore, README
- tokenizer + memory_array (base, brain features 제외)
- Forward pass 단위 테스트 통과

**M2 — Brain Features**
- brain_features (PC, Hebbian, Neuromod 단계 추가)
- 각 feature 추가 시 sanity run

**M3 — Full Model + Plugin Infrastructure**
- `contracts.mojo`에 `Signal`, `Encoder` trait 추가
- `signals/text.mojo` — `TextSignal` + `TextEncoder` (grapheme tokenizer + embedding)
- `signals/image.mojo` — `ImageSignal` + `ImageEncoder` **구조적 스텁** (ViT 연결 없음)
- `encoder_decoder.mojo`, `hirpa.mojo` — §2.7 기준 `react[S: Signal](...) -> Reaction`
- `EncoderRegistry`에 text (완전 구현) + image (스텁) 연결
- 작은 모델 (d=256, N=4) 로컬 text-only sanity 통과

**V — Vision Plugin Completion** (vision 필요 시점에 M5 전후 삽입)
- `transformers`로 pretrained SigLIP 로드
- `ImageEncoder`에 연결 — frozen vision tower + 학습 projection to `[T_patches, d]`
- End-to-end 테스트: raw 이미지 바이트 → `ImageSignal` → `react(...)` → `Data` 세그먼트 포함 `Reaction`

**M4 — Data Pipeline** ✓
- Tokenizer (`GraphemeTokenizer`, §3.4 vocab layout) ✓
- 11개 언어 verifiable tasks + script별 규칙 (한국어 조사, 프랑스어 elision, 일본어 dakuten, 힌디어 matra, 아랍어 sun letter 등) ✓
- CJK readings table (6,356 한자, Unihan 기반) ✓
- 산술 + 포맷 변환 태스크 11개 언어 prompt ✓
- Slot-filling Level 1 (영어 + 한국어 조사 + 프랑스어 elision) ✓
- 공공영역 하이쿠 뱅크 + furigana ✓
- TokenizedExample TSV 직렬화 + shuffle/batch iterator ✓
- Phase manifest (가중 mix 훈련 설정) ✓
- 평문 실데이터 로더 ✓
- Scale: 10K 예시 ~5.5초 → 1M 외삽 ≈ 9분
- M4 내부 보류: Level 2 world_model, Level 3 Claude rephrasing, HF 직접 연동

**M5 — Phase 0 (Autoencoder)**
- phase0_autoencoder
- TinyStories 로컬 sanity → Colab 본학습 (1B tokens)

**M6 — Phase 1 (MLE + Sleep)**
- phase1_mle + sleep
- Colab 본학습 (3B tokens)

**M7 — Phase 2 (GAN)**
- discriminator, phase2_gan
- WGAN-GP + cycle consistency, 신중 monitoring
- Colab 본학습 (5B tokens)

**M8 — Phase 3 + Eval**
- phase3_selfplay, eval/*
- 최종 평가, 벤치 비교, 문서화

### 9.3 로컬 vs Colab 분담

- **로컬 Mac (MPS)**: M1~M4 전체, M5 sanity, 디버깅

### 9.4 하이브리드 훈련 스택

MAX (Modular v25.x / Mojo 0.26.x 기준)는 명시적으로 추론 전용 — autograd, optimizer, 훈련 API 없음. Mojo로 자력 작성은 수 주 규모에 upstream 지원 전무. CLAUDE.md "미성숙한 Mojo 기능은 Python interop 허용" 조항에 따른 실용적 결정:

- **훈련**: PyTorch (`src/torch_hirpa/`) 에 Adam / SGD / 전체 autograd. Colab에서 실행 (§9.3).
- **추론**: Mojo + MAX (`src/model/`) 에 수동 튜닝 커널. PyTorch 훈련된 weight 로드.
- **단일 진실 원천**: `architecture.md`. 두 구현 모두 같은 spec 참조. Drift 방지: 공유 config (`src/torch_hirpa/config.py`가 Mojo `MemoryArrayBase` 인수 미러), 그리고 weight 교환 포맷은 safetensors.

이것이 MAX-서빙 모델의 업계 표준 (다른 곳에서 훈련 → 체크포인트 출시 → MAX로 서빙). Mojo forward pass 코드는 production path 유지하면서 성숙한 Python 훈련 생태계를 gradient 작업에 활용.
- **Colab (L4/A100)**: M5+ 본학습, 대형 데이터 처리

---

## 10. Open Questions (구현 중 결정)

- Scenario Card YAML 스키마 (Level 2 구현 시점)
- 세부 하이퍼파라미터 (λ_MLE, λ_cycle 등 손실 가중치)
- Sleep phase replay 생성 세부 방법
- T_ref 실제 조정값 (데이터 통계 후)
- Inner level N (outer N=8과 동일 유지? 가변?)
- Mojo ↔ Python 경계 확장 시점 (Phase 2+ 어디까지 Mojo로 올릴지)

---

## 11. Reference to Idea Files

이 문서는 상위 요약. 세부는 각 idea 파일 참조:

- `ideas/tokenizer-char-level.md` — 토크나이저 결정 근거
- `ideas/compression-as-tokenization.md` — LMIC / TIMC 논문 분석
- `ideas/architecture-memory-array.md` — 메모리 primitive 수식
- `ideas/architecture-fractal-recursive.md` — 프랙탈 설계
- `ideas/architecture-brain-inspired.md` — PC/Hebbian/Neuromod/Sleep
- `ideas/free-energy-objective.md` — surprise 최소화 통합 training objective (보상 체계)
- `ideas/scale-dimensions-d-and-N.md` — d=1024, N=8 근거
- `ideas/dialogue-as-primitive.md` — 대화 기본 설계
- `ideas/pretrain-from-scratch-gan-like.md` — 경로 Y 방향
- `ideas/training-embedding-space-gan.md` — Option III 결정 + D
- `ideas/data-strategy.md` — 5-Level 데이터 파이프라인
- `ideas/data-verifiable-tasks.md` — Level 1.5 상세 카테고리

---

## 12. 핵심 원칙 (implementation 판단 기준)

1. **Occam's razor**: 단순한 것부터 시작, 필요시 복잡화
2. **Ablation-ready**: 각 brain feature 켜고 끌 수 있게 (단계적 학습)
3. **Fractal consistency**: inner·outer 동일 구조 우선 (실패 시만 분리)
4. **합성 데이터는 프로그램 주도**: LLM은 보조 (GLM 5.1 trauma 기억)
5. **Context 길이는 구조적**: hardcoded 제한 없음
6. **Verifiable first, subjective second**: 가능한 모든 학습 신호는 검증 가능하게
7. **Char-level 강점 활용**: BPE 모델 실패 영역에서 승부
8. **일정 대신 deliverable**: week 추정 없이 완성 단위로 진행
