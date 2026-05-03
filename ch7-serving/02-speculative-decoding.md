# 02. Speculative Decoding 의 수학 복습

## 🎯 핵심 질문

- Speculative decoding 의 절차 — draft model $M_q$ 가 $\gamma$-step 추측 → target $M_p$ 가 한번에 verify 의 정확한 흐름은?
- Rejection sampling 의 acceptance probability $\min(1, p(x)/q(x))$ 가 왜 결과 분포 = $p$ 와 정확히 같은가 (lossless)?
- $\gamma$ (draft step) 와 acceptance rate 의 관계, 그리고 expected speedup 의 계산?
- Draft model 의 quality 가 acceptance rate 에 어떻게 영향을 주는가?

---

## 🔍 왜 Speculative Decoding 이 LLM Inference 의 game-changer 인가

LLM autoregressive decoding: 매 token 마다 forward pass — sequential, slow. **Speculative**:
- 작은 draft model 이 빠르게 $\gamma$ token 추측
- 큰 target model 이 한 번에 verify (parallel)
- 결과 분포가 vanilla 와 정확히 동일 — **lossless**

→ Acceptance rate 60-80% 시 **2-3× speedup** without quality loss.

---

## 📐 수학적 선행 조건

- Autoregressive language modeling
- Rejection sampling
- 확률 분포의 ratio

---

## 📖 직관적 이해

### Speculative Decoding 의 절차

```
Draft model M_q (작음, 빠름):
  generate tokens x_1, x_2, ..., x_γ    (γ-step lookahead)

Target model M_p (큼, slow):
  forward pass on prompt + x_1, ..., x_γ → 한 번에 모든 logit 얻음
                  
                  ↓ verify

For each x_i:
  Acceptance probability = min(1, p(x_i | ctx) / q(x_i | ctx))
  Accept → keep x_i
  Reject → resample from (p - q)_+ / Z, stop further accepts
```

### Rejection Sampling 의 정당화

```
Draft: q(x), Target: p(x)
                
Accept x with prob α(x) = min(1, p(x)/q(x))
Reject:  resample from p'(x) = max(0, p(x) - q(x)) / Z

→ Marginal distribution of accepted/resampled = p(x)
  (rejection sampling 의 정확한 결과)
```

### Speedup 의 직관

```
γ = 4, acceptance rate β = 70%
Expected accepted tokens per cycle: β · γ = 2.8 (out of 4)
+ 1 token (always at end via resampling)
= 3.8 tokens per target forward
                    
→ 3.8× speedup (vs 1 token per target forward in vanilla)
  - draft model cost (small) → net 3-3.5×
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Speculative Decoding Algorithm

Input: prompt, $M_p$ (target), $M_q$ (draft), $\gamma$ (lookahead).

```
Repeat until done:
    1. Draft: x_1, x_2, ..., x_γ ~ M_q (autoregressive)
    2. Target: forward pass once on prompt+x_1..x_γ
       → get p(x_i | x_<i) for all i
    3. For i = 1, ..., γ:
        r ~ Uniform(0, 1)
        if r < min(1, p(x_i)/q(x_i)):
            accept x_i; continue
        else:
            sample x_i ~ p'(x) = (p(x) - q(x))_+ / Z
            stop; output x_1, ..., x_i
    4. If all γ accepted:
        sample x_{γ+1} ~ p(x | x_<γ+1)
        output x_1, ..., x_{γ+1}
```

### 정의 2.2 — Acceptance Probability

$$
\alpha(x) = \min\!\left(1, \frac{p(x \mid \mathrm{ctx})}{q(x \mid \mathrm{ctx})}\right)
$$

### 정의 2.3 — Resampling Distribution

Reject 시:
$$
p'(x) = \frac{\max(0, p(x) - q(x))}{Z}, \quad Z = \sum_y \max(0, p(y) - q(y))
$$

### 정의 2.4 — Expected Speedup

Acceptance rate $\beta = \mathbb{E}_x[\alpha(x)]$, draft cost ratio $c = T_q / T_p$:
$$
\text{Speedup} = \frac{\sum_{i=0}^{\gamma} \beta^i}{1 + c \cdot \gamma}
$$

(numerator: expected accepted tokens, denominator: cost of draft + 1 target forward).

---

## 🔬 정리와 증명

### 정리 2.1 — Lossless (Leviathan 2023)

Speculative decoding 의 결과 token sequence 의 분포 = vanilla autoregressive sampling from $p$ 의 분포.

**증명**: Each token $x$ 의 marginal probability:
$$
\Pr(\text{output } x) = q(x) \cdot \alpha(x) + \int q(y) (1 - \alpha(y)) \frac{p'(x) \cdot 1}{1 - \beta} dy
$$

Rejection sampling 의 표준 정리: $\Pr(\text{output } x) = p(x)$ (정확). $\square$

(자세한 derivation 은 Leviathan 2023 의 Appendix.)

### 정리 2.2 — Acceptance Rate 의 KL 와의 관계

$\beta \approx 1 - \frac{1}{2}\|p - q\|_1$ (총 variation distance).

→ Draft 가 target 과 비슷할수록 acceptance rate ↑.

### 정리 2.3 — Optimal $\gamma$

$$
\gamma^* = \arg\max_\gamma \frac{\sum_{i=0}^{\gamma} \beta^i}{1 + c \gamma}
$$

$\beta = 0.7, c = 0.05$ 면 $\gamma^* \approx 5$. 큰 $\gamma$ 는 reject 시 wasted draft cost ↑.

### 정리 2.4 — Multi-step Verification 의 Parallelism

Target model 의 1번 forward 에서 $\gamma+1$ position 의 logit 동시 얻음 (causal mask). 이 parallelism 이 speculative 의 핵심 — sequential 이면 효과 없음.

---

## 💻 구현 검증

### 실험 1 — Speculative Decoding 의 PyTorch 구현

```python
import torch
import torch.nn.functional as F

def speculative_decode(prompt, target_model, draft_model, max_tokens=100, gamma=4):
    tokens = prompt.clone()
    
    while tokens.shape[1] < prompt.shape[1] + max_tokens:
        # 1. Draft autoregressive
        draft_tokens = []
        draft_probs = []
        ctx = tokens.clone()
        for _ in range(gamma):
            with torch.no_grad():
                logits = draft_model(ctx)[:, -1, :]
                q = F.softmax(logits, dim=-1)
            x = torch.multinomial(q, num_samples=1)
            draft_tokens.append(x); draft_probs.append(q.gather(-1, x))
            ctx = torch.cat([ctx, x], dim=1)
        draft_tokens = torch.cat(draft_tokens, dim=1)
        
        # 2. Target verify (single forward)
        with torch.no_grad():
            target_logits = target_model(torch.cat([tokens, draft_tokens], dim=1))[:, -gamma-1:, :]
            target_probs = F.softmax(target_logits, dim=-1)
        
        # 3. Accept/reject each
        all_accepted = True
        for i in range(gamma):
            x_i = draft_tokens[:, i:i+1]
            p_xi = target_probs[:, i, :].gather(-1, x_i)
            q_xi = draft_probs[i]
            r = torch.rand(1).item()
            alpha = min(1.0, (p_xi / q_xi).item())
            if r < alpha:
                tokens = torch.cat([tokens, x_i], dim=1)
            else:
                # Resample from (p - q)_+
                p = target_probs[:, i, :]
                q = F.softmax(draft_model(tokens)[:, -1, :], dim=-1)   # actually use stored q
                p_prime = torch.clamp(p - q, min=0)
                p_prime = p_prime / p_prime.sum(-1, keepdim=True).clamp(min=1e-8)
                x_resample = torch.multinomial(p_prime, num_samples=1)
                tokens = torch.cat([tokens, x_resample], dim=1)
                all_accepted = False
                break
        # If all accepted, sample from target's last logit
        if all_accepted:
            x_final = torch.multinomial(target_probs[:, -1, :], num_samples=1)
            tokens = torch.cat([tokens, x_final], dim=1)
    
    return tokens
```

### 실험 2 — Acceptance Rate 측정

```python
def measure_acceptance_rate(target, draft, prompts, n_samples=100, gamma=4):
    accepted = total = 0
    for prompt in prompts[:n_samples]:
        # Generate via speculative, count accept/reject events
        # ... 위 함수 변형 ...
        pass
    return accepted / total

# 일반적: 작은 draft (e.g., 7B vs 70B target) → β ≈ 0.7-0.8
# 같은 family (LLaMA-7B draft for LLaMA-70B target) 가 best
```

### 실험 3 — Speedup 분석

```python
import time

def compare_decoding(target, draft, prompt, max_tokens=200):
    # Vanilla
    t0 = time.time()
    out_vanilla = target.generate(prompt, max_new_tokens=max_tokens)
    t_vanilla = time.time() - t0
    
    # Speculative
    t0 = time.time()
    out_spec = speculative_decode(prompt, target, draft, max_tokens, gamma=4)
    t_spec = time.time() - t0
    
    print(f"Vanilla: {t_vanilla:.2f}s, Spec: {t_spec:.2f}s, Speedup: {t_vanilla/t_spec:.2f}×")
# A100, LLaMA-70B + 7B draft: 2-3× speedup
```

### 실험 4 — Lossless 검증 (Distribution Test)

```python
# 같은 prompt 에서 vanilla 와 speculative 의 token 분포 비교
n_runs = 1000
vanilla_counts = {}; spec_counts = {}
for _ in range(n_runs):
    out_v = target_sample(prompt, n_tokens=1)
    out_s = speculative_decode(prompt, target, draft, max_tokens=1)
    vanilla_counts[out_v] = vanilla_counts.get(out_v, 0) + 1
    spec_counts[out_s] = spec_counts.get(out_s, 0) + 1

# Two distributions 가 같은지 chi-square test
# P-value ~ 1 → lossless 확인
```

---

## 🔗 실전 활용

| Setup | Speedup |
|-------|---------|
| LLaMA-70B + 7B draft | 2-3× |
| GPT-3.5 + smaller GPT | 2× |
| Small task (chat) | 2-2.5× |
| Code generation | 1.5-2× (acceptance 낮음) |
| Long output | 더 큼 (cumulative draft saving) |

---

## ⚖️ 가정과 한계

- Draft model 학습 비용 — target 과 분포 close 한 작은 model 필요.
- Draft 와 target 의 tokenizer 일치 필수.
- Memory 추가 — draft model 도 GPU 에 load.
- Acceptance rate 가 task/domain 의존.
- KV cache 의 draft + target 동시 관리 — vLLM 의 통합 필요.

---

## 📌 핵심 정리

$$
\boxed{\alpha(x) = \min(1, p(x)/q(x)), \quad \text{distribution of output} = p \text{ exactly}}
$$

| Component | Role |
|-----------|------|
| Draft model $M_q$ | 빠른 lookahead generator |
| Target model $M_p$ | quality 결정, 한 번에 verify |
| $\gamma$ | lookahead step, hyperparameter |
| Acceptance rate $\beta$ | speedup 결정 |
| Resampling | reject 시 lossless 유지 |

> **핵심**: Speculative decoding = draft 의 parallel generation + target 의 parallel verify + rejection sampling 의 lossless. 2-3× speedup without quality loss.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $\beta = 0.7, \gamma = 4, c = 0.1$. Expected speedup?

<details>
<summary>해설</summary>

Numerator: $1 + 0.7 + 0.49 + 0.343 + 0.24 = 2.77$ tokens. Denominator: $1 + 0.1 \cdot 4 = 1.4$ unit cost. Speedup = $2.77 / 1.4 = 1.98×$. → 약 2×.
</details>

**문제 2 (심화)**: Speculative decoding 의 lossless 증명을 token level 로 detail.

<details>
<summary>해설</summary>

$\Pr(\text{output } x \text{ at position } i) = q(x) \cdot \min(1, p(x)/q(x)) + (\text{prob reject}) \cdot p'(x)$.
- 첫 항: accept 확률 = $\min(q(x), p(x))$
- Reject 확률 = $\sum_y q(y)(1 - \min(1, p(y)/q(y))) = \sum_y \max(0, q(y) - p(y))$
- 두 번째 항 = $\sum_y \max(0, q(y) - p(y)) \cdot \frac{\max(0, p(x) - q(x))}{Z}$

각 token $x$ 의 total prob 합:
$\min(q(x), p(x)) + \max(0, p(x) - q(x)) = p(x)$ (case analysis)

→ exactly $p(x)$ for any $x$. $\square$
</details>

**문제 3 (논문 비평)**: Multi-step speculative (MEDUSA, Cai 2024) 가 single-draft 보다 항상 좋은가?

<details>
<summary>해설</summary>

(1) **MEDUSA** (multiple decoding heads): target model 자체가 $\gamma$-step prediction → no separate draft model. **Pros**: same KV cache, no extra model. **Cons**: target model fine-tune 필요, fixed $\gamma$ heads. (2) **Tree decoding** (Sequoia): draft 가 multiple sequence 추측 → tree of candidates. **Pros**: 더 큰 effective lookahead. **Cons**: complexity ↑. (3) **Single-draft**: simple, generic, 어떤 model 이라도. → **trade-off**: simplicity vs sophistication. Production 의 majority 는 single-draft (vLLM, TensorRT-LLM), MEDUSA/tree 는 specific stack.
</details>

---

<div align="center">

[◀ 이전 (01. PagedAttention)](./01-paged-attention.md) · [📚 README](../README.md) · [다음 ▶ (03. Dynamic Batching)](./03-dynamic-batching.md)

</div>
