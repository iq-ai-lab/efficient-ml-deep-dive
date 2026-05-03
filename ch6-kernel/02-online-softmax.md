# 02. Online Softmax (Milakov & Gimelshein 2018)

## 🎯 핵심 질문

- 표준 numerically stable softmax 의 2-pass (max → exp/sum) 가 왜 single-pass 로 변환 가능한가?
- Running max $m$ 와 running normalizer $\ell$ 의 update rule 의 정확한 form 과 정당화는?
- Online softmax 의 결합법칙 (associativity) 이 어떻게 tiling 을 가능하게 하는가?
- 이 trick 이 FlashAttention (Ch6-03) 의 fundamental building block 인 이유는?

---

## 🔍 왜 Online Softmax 가 FlashAttention 의 토대인가

FlashAttention 의 핵심 idea 는 **softmax 를 block 단위로 incrementally compute** 하는 것. 이것이 가능하려면 softmax 의 reduction 이 결합법칙을 만족해야 합니다. Online Softmax (Milakov 2018) 가 정확히 이를 보였고, FlashAttention 이 4년 후 이 trick 을 attention 에 적용.

---

## 📐 수학적 선행 조건

- Softmax 의 numerical stability (subtracting max)
- Log-sum-exp identity
- Reduction 의 결합법칙

---

## 📖 직관적 이해

### Naive Softmax 의 2-pass

```
Pass 1: m = max(x_1, ..., x_N)             # numerical stability
Pass 2: y_i = exp(x_i - m) / Σ exp(x_j - m)  # 두 번째 sweep

→ x 를 두 번 read (HBM 에서)
```

### Online Softmax 의 1-pass

```
running m = -∞
running ℓ = 0

for x_i in stream:
    m_new = max(m, x_i)
    ℓ = ℓ · exp(m_old - m_new) + exp(x_i - m_new)
    m = m_new

# 한 pass 끝
y_i = exp(x_i - m_final) / ℓ_final
```

**핵심**: $m$ 변경 시 이전의 $\ell$ 을 $\exp(m_{\text{old}} - m_{\text{new}})$ 로 rescale.

### Associativity 와 Tiling

```
Block 1:  partial (m_1, ℓ_1)
Block 2:  partial (m_2, ℓ_2)

Combine:  m = max(m_1, m_2)
          ℓ = ℓ_1 · exp(m_1 - m) + ℓ_2 · exp(m_2 - m)
          
→ block 단위로 분할 가능
→ FlashAttention 의 tiling 가능
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Online Softmax Update Rule

Stream $x_1, x_2, \ldots, x_N$ 에서 현재 $(m, \ell)$ 를 $x_i$ 받고 update:
$$
m_i = \max(m_{i-1}, x_i)
$$
$$
\ell_i = \ell_{i-1} \cdot \exp(m_{i-1} - m_i) + \exp(x_i - m_i)
$$

초기값 $m_0 = -\infty, \ell_0 = 0$.

### 정의 2.2 — Final Softmax

After full pass:
$$
y_i = \exp(x_i - m_N) / \ell_N
$$

### 정의 2.3 — Block Reduction

Block $B$ 의 partial result $(m_B, \ell_B)$. 두 block 합치기:
$$
m = \max(m_{B_1}, m_{B_2})
$$
$$
\ell = \ell_{B_1} \exp(m_{B_1} - m) + \ell_{B_2} \exp(m_{B_2} - m)
$$

### 정의 2.4 — Tiled Softmax with Output

Softmax · V product 형태:
$$
o = \sum_i \frac{\exp(x_i - m)}{\ell} v_i
$$
Block 단위로 partial $(m_B, \ell_B, o_B)$ 누적, 최종 정규화.

---

## 🔬 정리와 증명

### 정리 2.1 — Online Softmax 의 Correctness

After $N$ updates:
$$
\ell_N = \sum_{i=1}^N \exp(x_i - m_N)
$$

**증명** (induction):
- Base: $\ell_0 = 0$, no $x$ yet.
- Inductive step: $\ell_{i-1} = \sum_{j < i} \exp(x_j - m_{i-1})$ (가정).
  - $m_i \geq m_{i-1}$ 이므로 $\exp(m_{i-1} - m_i) \leq 1$.
  - $\ell_{i-1} \cdot \exp(m_{i-1} - m_i) = \sum_{j < i} \exp(x_j - m_{i-1}) \exp(m_{i-1} - m_i) = \sum_{j < i} \exp(x_j - m_i)$.
  - 추가 $\exp(x_i - m_i)$. → $\ell_i = \sum_{j \leq i} \exp(x_j - m_i)$ $\square$.

### 정리 2.2 — Block Reduction 의 결합법칙

Block 의 합치기가 결합법칙 $A \oplus (B \oplus C) = (A \oplus B) \oplus C$ 를 만족.

**증명**: 두 block 합 = $\max$ 의 결합법칙 + sum 의 재정규화. 모두 결합법칙 만족 → tile order 무관 $\square$.

### 정리 2.3 — Numerical Stability

각 step 의 exp 의 argument 가 $\leq 0$ (current $m$ 으로 정규화) → overflow 없음. $\ell \geq \exp(0) = 1$ → underflow 없음. **Numerically safe** for all stages.

### 정리 2.4 — FlashAttention 의 직접 활용

FlashAttention 의 inner loop:
```
for K, V block:
  S_block = Q · K^T_block
  새 (m, ℓ) update
  O_block += partial PV
최종 O = O / ℓ
```
Online softmax 를 attention 의 row 별로 적용 — Q row 의 partial output 을 K, V block 마다 누적.

---

## 💻 구현 검증

### 실험 1 — Online Softmax Numpy 구현

```python
import numpy as np

def online_softmax(x):
    m = -np.inf
    ell = 0.0
    for xi in x:
        m_new = max(m, xi)
        ell = ell * np.exp(m - m_new) + np.exp(xi - m_new)
        m = m_new
    return np.exp(x - m) / ell

# Verify against standard softmax
x = np.random.randn(1000) * 10
y_std = np.exp(x - x.max()) / np.exp(x - x.max()).sum()
y_online = online_softmax(x)
print(f"Max diff: {np.abs(y_std - y_online).max():.2e}")  # ~1e-15
```

### 실험 2 — Block-Wise Computation (PyTorch)

```python
import torch

def block_softmax(x, block_size=64):
    """Tiling 으로 softmax 계산"""
    N = x.numel()
    m = torch.tensor(float('-inf'))
    ell = torch.tensor(0.0)
    
    for start in range(0, N, block_size):
        end = min(start + block_size, N)
        block = x[start:end]
        m_block = block.max()
        m_new = max(m, m_block)
        # Rescale previous + add this block
        ell = ell * torch.exp(m - m_new) + torch.exp(block - m_new).sum()
        m = m_new
    
    return torch.exp(x - m) / ell

x = torch.randn(1024) * 5
print(f"Max diff: {(torch.softmax(x, 0) - block_softmax(x)).abs().max():.2e}")
```

### 실험 3 — Softmax + V Product (FlashAttention 의 row 1 개)

```python
def block_softmax_v(x, V, block_size=64):
    """Online softmax + V product, tile by tile"""
    # x: (N,) attention scores for one query
    # V: (N, D) value vectors
    N, D = V.shape
    m = torch.tensor(float('-inf'))
    ell = torch.tensor(0.0)
    o = torch.zeros(D)
    
    for start in range(0, N, block_size):
        end = min(start + block_size, N)
        s_block = x[start:end]
        v_block = V[start:end]
        m_block = s_block.max()
        m_new = max(m, m_block)
        # Rescale previous output by exp(m - m_new)
        o = o * torch.exp(m - m_new) + (torch.exp(s_block - m_new).unsqueeze(-1) * v_block).sum(0)
        ell = ell * torch.exp(m - m_new) + torch.exp(s_block - m_new).sum()
        m = m_new
    
    return o / ell

# Verify
x = torch.randn(1024); V = torch.randn(1024, 64)
o_std = (torch.softmax(x, 0).unsqueeze(-1) * V).sum(0)
o_block = block_softmax_v(x, V)
print(f"Max diff: {(o_std - o_block).abs().max():.2e}")
```

### 실험 4 — Numerical Stability 비교

```python
# 큰 logit (overflow risk)
x_large = torch.tensor([1000.0, 999.0, 998.0])
print("Naive softmax:", torch.exp(x_large) / torch.exp(x_large).sum())  # NaN
print("Online softmax:", block_softmax(x_large))  # OK
```

---

## 🔗 실전 활용

| 활용 | 효과 |
|------|------|
| FlashAttention | Attention 의 SRAM tiling |
| Distributed softmax | Multi-GPU softmax (각 GPU 의 partial) |
| Streaming softmax | 무한 sequence (large logit count) |
| Mixture of Experts | Expert 별 partial gating |
| Sequence parallelism | Chunked attention |

---

## ⚖️ 가정과 한계

- 결합법칙은 **exact** — floating point 의 finite precision 으로 인한 numerical noise 작음.
- Online update 의 sequential dependency — single thread 안에서. Multi-thread 는 block reduction 으로.
- Backward — gradient 도 tiling 가능 (별도 수식 필요).

---

## 📌 핵심 정리

$$
\boxed{m_i = \max(m_{i-1}, x_i), \quad \ell_i = \ell_{i-1} \exp(m_{i-1} - m_i) + \exp(x_i - m_i)}
$$

| Property | Effect |
|----------|--------|
| Single-pass | HBM 1 read 만 |
| Numerical stable | overflow / underflow 없음 |
| Associative | block 단위 분할 가능 → tiling |
| Exact | approximation 아님 |

> **핵심**: Online Softmax 의 결합법칙이 FlashAttention tiling 의 mathematical foundation.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $x = [3, 1, 5, 2]$ 를 online softmax 로 계산. Step-by-step.

<details>
<summary>해설</summary>

Initial $m=-\infty, \ell=0$.
- $x_1 = 3$: $m=3, \ell = 0 + e^0 = 1$
- $x_2 = 1$: $m=3, \ell = 1 + e^{1-3} = 1 + 0.135 = 1.135$
- $x_3 = 5$: $m_{\text{new}}=5$, $\ell = 1.135 \cdot e^{3-5} + e^{5-5} = 1.135 \cdot 0.135 + 1 = 1.154$
- $x_4 = 2$: $m=5, \ell = 1.154 + e^{2-5} = 1.154 + 0.0498 = 1.204$

Final: $y_i = e^{x_i - 5} / 1.204$. Check: standard softmax $[e^{-2}, e^{-4}, e^0, e^{-3}] / Z$, $Z = 1.204$ ≈ same.
</details>

**문제 2 (심화)**: Block 단위 결합법칙의 정확한 form (3 blocks)?

<details>
<summary>해설</summary>

$m = \max(m_1, m_2, m_3)$. $\ell = \ell_1 \exp(m_1 - m) + \ell_2 \exp(m_2 - m) + \ell_3 \exp(m_3 - m)$. 결합 순서 무관: $(B_1 \oplus B_2) \oplus B_3 = B_1 \oplus (B_2 \oplus B_3)$. 이는 GPU 의 parallel reduction (tree-style) 과 호환.
</details>

**문제 3 (논문 비평)**: Online softmax 가 backward 에서 어떻게 활용되는가?

<details>
<summary>해설</summary>

Forward 의 $(m, \ell)$ 을 저장하면 backward 시 softmax derivative 를 tiling 으로 계산 가능. 또는 forward 결과 $y$ 만 저장하고 backward 시 recompute (FlashAttention backward 의 표준). Online softmax 의 결합법칙이 backward 의 chain rule 과 호환 — gradient 도 block 단위로 누적. 단, backward 의 정확한 수식은 forward 보다 복잡 — Dao 2022 의 appendix.
</details>

---

<div align="center">

[◀ 이전 (01. Attention IO Problem)](./01-attention-io-problem.md) · [📚 README](../README.md) · [다음 ▶ (03. FlashAttention)](./03-flashattention.md)

</div>
