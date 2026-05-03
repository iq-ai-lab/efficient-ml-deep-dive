# 02. Compression 의 4가지 분류와 이론적 근거

## 🎯 핵심 질문

- 왜 Compression 을 정확히 4가지 (Pruning · Quantization · Distillation · Low-Rank) 로 분류할 수 있는가?
- 각 분류는 weight space / function space / representation space 의 어떤 축을 줄이는가?
- 4가지가 **orthogonal** 하다는 것의 정확한 의미 — 왜 조합 가능한가?
- "Pruning + Quantization + Distillation" 의 hybrid recipe 가 왜 multiplicative 한 압축률을 내는가?

---

## 🔍 왜 분류 자체가 중요한가

각 기법을 독립적으로 보면 "어떤 게 더 좋은가" 라는 잘못된 질문에 빠집니다. 실제로는 4가지가 **서로 다른 redundancy 를 제거** 하므로 조합 시 효과가 곱해집니다 (Han 2016 Deep Compression 의 49× 가 그 실증).

이 문서는 4분류의 **수학적 정의** 와 **orthogonality** 를 명시하여 이후 챕터의 frame 을 통일합니다.

---

## 📐 수학적 선행 조건

- Linear algebra: rank, SVD, sparsity
- 정보 이론 기초: entropy, KL divergence
- (선택) Functional analysis: function space 의 distance

---

## 📖 직관적 이해

### 신경망의 4가지 redundancy

```
원본 모델 W (parameter space)
   │
   ├── (1) 어떤 weight 는 0 이어도 됨            → Pruning (support 축소)
   ├── (2) 각 weight 는 1024 levels 면 충분      → Quantization (precision 축소)
   ├── (3) 큰 모델의 function 을 작은 모델로 모방  → Distillation (function transfer)
   └── (4) W 가 사실상 low rank (UV 로 표현 가능) → Low-Rank (rank 축소)
```

### 4 분류의 직교성 비유

| 분류 | "건축 자재" 비유 |
|------|----------------|
| Pruning | 안 쓰는 방을 없앤다 (집의 면적 감소) |
| Quantization | 같은 방을 더 효율적으로 쓴다 (단위 면적당 정밀도 감소) |
| Distillation | 작은 집에 똑같이 살 수 있게 한다 (기능 이전) |
| Low-Rank | 큰 방을 작은 방 + 통로로 분할 (구조 분해) |

각각이 **다른 차원** 의 redundancy 를 다루기에 조합 가능.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — Compression Mapping

**Original**: 모델 $f_W: \mathcal{X} \to \mathcal{Y}$, weight $W \in \mathbb{R}^d$.
**Compressed**: $\tilde{f}_{\tilde{W}}: \mathcal{X} \to \mathcal{Y}$ with smaller storage / faster compute.

**Quality**: $D(f_W, \tilde{f}_{\tilde{W}}) = \mathbb{E}_{x \sim p}[\ell(f_W(x), \tilde{f}_{\tilde{W}}(x))]$.

### 정의 2.2 — 4 가지 Compression

**Pruning**: $\tilde{W} = W \odot M$, $M \in \{0, 1\}^d$, $\|M\|_0 \leq (1-s)d$ (sparsity $s$).

**Quantization**: $\tilde{W} = Q(W)$, $Q: \mathbb{R} \to \{q_1, \ldots, q_K\}$ (codebook), $K \ll \infty$ (예: $K = 256$ for INT8, $K = 16$ for INT4).

**Distillation**: $\tilde{f}$ 는 다른 architecture (smaller), $\tilde{W} = \arg\min_{\tilde{W}} D_{\text{KD}}(f_W, \tilde{f}_{\tilde{W}})$ (Ch4).

**Low-Rank**: $\tilde{W} = U V^\top$, $U \in \mathbb{R}^{m \times r}, V \in \mathbb{R}^{n \times r}$, $r \ll \min(m, n)$.

### 정의 2.3 — Orthogonality

두 compression $\mathcal{C}_1, \mathcal{C}_2$ 가 **orthogonal** 한 것은:
$$
\mathcal{C}_1 \circ \mathcal{C}_2 \quad \text{의 결과가} \quad \mathcal{C}_1(W) \text{ 와 } \mathcal{C}_2(W) \text{ 의 압축률 곱과 비슷}
$$

(엄밀하게는 "compressed representation space 가 서로 다른 기저로 설명됨")

---

## 🔬 정리와 증명

### 정리 2.1 — 4 Compression 의 압축률 곱셈성 (heuristic)

Sparsity $s_p$ + INT $b$-bit + rank $r$ + KD (architecture $1/k$ smaller) 시 압축률:
$$
\rho \approx \frac{32}{b} \cdot \frac{1}{1-s_p} \cdot \frac{r}{\min(m,n)} \cdot k
$$

(rank 와 sparsity 는 weight matrix 단위, KD 는 model 단위 — 정확히는 layer 별로 분리)

**증명 sketch**: 각 compression 이 다른 축에서 redundancy 제거. Han 2016 의 Deep Compression: pruning 9× × quantization 5.5× × Huffman ≈ 49× $\square$.

### 정리 2.2 — Pruning 과 Low-Rank 의 차이

Pruning 은 $W$ 를 **sparse**, Low-Rank 는 $W$ 를 **low-rank**. 두 개는 **다른 manifold**:
- Sparse: $\|W\|_0 \leq k$ — 좌표축 정렬된 subspace
- Low-rank: $\mathrm{rank}(W) \leq r$ — 임의 방향의 subspace

**예**: $W = I_n$ (identity) 는 sparse (n entries) 이지만 full rank. $W = \mathbf{1}\mathbf{1}^\top$ 는 rank-1 이지만 dense (모든 entry 비영). 두 분류가 본질적으로 다른 redundancy 를 잡음 $\square$.

### 정리 2.3 — Quantization 과 Distillation 의 차이

Quantization 은 **same architecture, lower precision**. Distillation 은 **different (smaller) architecture, full precision** (또는 추가로 quantize).

**파라미터 수**: Quantization 은 $|W|$ 그대로, bit 만 축소. Distillation 은 $|W|$ 자체 축소.

이는 **Memory** vs **Compute** 의 다른 측면을 다루는 것 — quantize 는 memory bandwidth, distill 은 FLOPs.

---

## 💻 PyTorch 구현 검증

### 실험 1 — 4 가지 단독 적용

```python
import torch
import torch.nn as nn

W = torch.randn(1024, 1024)        # 4 MB (FP32)

# (1) Pruning: 50% sparsity
mask = (W.abs() > torch.quantile(W.abs(), 0.5)).float()
W_pruned = W * mask
print(f"Pruning: {(W_pruned == 0).float().mean():.2%} zero")

# (2) Quantization: INT8
scale = W.abs().max() / 127
W_q = (W / scale).round().clamp(-128, 127).to(torch.int8)
W_dq = W_q.float() * scale
print(f"Quant error: {(W - W_dq).abs().mean():.4f}")

# (3) Low-Rank: rank 64
U, S, V = torch.svd(W)
r = 64
W_lr = U[:, :r] @ torch.diag(S[:r]) @ V[:, :r].T
print(f"LR error: {(W - W_lr).norm() / W.norm():.4f}")

# (4) Distillation: 작은 layer 가 큰 layer 모방 (Ch4 에서 자세히)
# teacher: 1024 → 1024, student: 1024 → 256 → 1024
```

### 실험 2 — 조합 압축률 검증

```python
# Pruning 50% + INT8 + Rank 256
def combined_compression(W, sparsity=0.5, bits=8, rank=256):
    # Original: m*n*32 bits = 1024*1024*32 = 32M bits
    m, n = W.shape
    # Low-rank first: 2 * m * rank
    U, S, V = torch.svd(W)
    W_lr = U[:, :rank] @ torch.diag(S[:rank]) @ V[:, :rank].T
    # Then prune
    thr = torch.quantile(W_lr.abs(), sparsity)
    M = (W_lr.abs() > thr).float()
    W_pq = W_lr * M
    # Then quantize
    scale = W_pq.abs().max() / (2**(bits-1) - 1)
    Wq = (W_pq / scale).round()
    return Wq, scale, M

Wq, _, _ = combined_compression(W)
```

### 실험 3 — 압축률 측정

```python
def storage_bits(W, method, **kwargs):
    m, n = W.shape
    if method == 'fp32':
        return m * n * 32
    if method == 'pruning':
        s = kwargs['sparsity']
        nonzero = int(m * n * (1 - s))
        # value (FP32) + index (log2(m*n) bits)
        return nonzero * (32 + (m*n).bit_length())
    if method == 'int8':
        return m * n * 8
    if method == 'low_rank':
        r = kwargs['rank']
        return (m + n) * r * 32
```

### 실험 4 — Hybrid Recipe 의 multiplicative gain

```python
# Han 2016 의 Deep Compression 실험 재현 sketch
# AlexNet: 240MB → 6.9MB (35×)
# Pruning 9× (sparsity ~89%) × Quantization 4× (FP32→INT8) × Huffman ~1.4×
```

---

## 🔗 실전 활용

| 상황 | 추천 분류 | 이유 |
|------|----------|------|
| LLM weight 압축 | Quantization (GPTQ/AWQ) | 큰 모델에서 4-8× 감소 + accuracy 보존 |
| Vision 모델 mobile | Distillation + Pruning + INT8 | 모든 redundancy 활용 |
| Fine-tuning cost 감소 | LoRA (Low-Rank) | parameter-efficient |
| Hardware accel (Sparse Tensor Core) | N:M Structured Pruning | 2× wall-clock |
| KV cache 압축 | Quantization (INT8 KV) | sequence 길이 영향 직접 |

---

## ⚖️ 가정과 한계

- 4분류는 **이상적 분리** — 실제 기법은 종종 hybrid (e.g., GPTQ 는 quantization 이지만 pruning 의 Hessian-based 의도 차용).
- Orthogonality 는 heuristic — 한 기법이 다른 기법의 효과를 약화시킬 수 있음 (e.g., 너무 많이 prune 후 quantize 면 small weight 의 정밀도 손실 누적).
- 압축률 곱셈은 lossless 가정 — 실제로는 quality drop 누적.

---

## 📌 핵심 정리

| 분류 | 줄이는 차원 | 대표 기법 | 챕터 |
|------|------------|----------|------|
| Pruning | sparsity (support) | OBD/OBS, LTH, N:M | Ch2 |
| Quantization | precision (bits) | PTQ, QAT, GPTQ, AWQ | Ch3 |
| Distillation | architecture (params) | Hinton KD, FitNets | Ch4 |
| Low-Rank | rank (effective dim) | SVD, Tucker, LoRA | Ch5 |

> **핵심**: 4 분류는 서로 다른 redundancy 를 다루어 **조합 시 multiplicative**.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 1024×1024 FP32 weight matrix. 50% sparsity + INT8 + rank 256 적용 시 storage 비율은?

<details>
<summary>해설</summary>

원본 32M bits. Low-rank 256: $(1024+1024) \cdot 256 \cdot 32 = 16.8$M bits (rank 만으로 0.5×). 그 후 sparse 50%: 8.4M, INT8: 2.1M. 총 약 15× 압축. 단 sparse storage overhead (index) 무시.
</details>

**문제 2 (심화)**: Pruning 과 Low-Rank 가 같은 weight matrix 에서 어떤 redundancy 를 잡는지 SVD 관점에서 설명.

<details>
<summary>해설</summary>

SVD $W = U\Sigma V^\top$. Low-rank 는 작은 $\sigma_i$ 를 0 으로 (singular value 의 sparsity). Pruning 은 $W$ 자체 entry 를 0 으로 (matrix entry 의 sparsity). 둘은 일반적으로 dual 이 아님 — sparse matrix 도 full rank 가능. Lottery Ticket 의 sparse mask 는 SVD 에서 모든 singular value 를 보존하면서 **basis 의 일부만 활성** 하는 것에 가까움.
</details>

**문제 3 (논문 비평)**: "Pruning + Quantization 시 prune 먼저 하면 안 좋다" 라는 주장에 대한 반박/지지?

<details>
<summary>해설</summary>

지지: prune 후 weight 분포가 narrower 해져 quantization grid 사용이 더 효율 (small-magnitude weight 만 남으면 dynamic range 작아짐). 반박: prune 으로 일부 weight 가 critical role 을 가지면 quantize 로 그 정밀도 손실이 더 치명적. 실증 (Han 2016): prune → quantize 가 quantize → prune 보다 종종 우월하지만 task-dependent. SqueezeLLM (Kim 2023) 같은 동시 방법이 새 frontier.
</details>

---

<div align="center">

[◀ 이전 (01. Efficiency 4대 축)](./01-efficiency-axes.md) · [📚 README](../README.md) · [다음 ▶ (03. Evaluation Metrics)](./03-evaluation-metrics.md)

</div>
