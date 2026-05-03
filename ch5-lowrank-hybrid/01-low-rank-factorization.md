# 01. Low-Rank Factorization 복습 — SVD-Based Approximation

## 🎯 핵심 질문

- $W \approx UV^\top$ 의 rank-$r$ approximation 이 왜 SVD 의 truncation 으로 정확히 풀리는가?
- Eckart-Young 정리 가 어떻게 rank-$r$ approximation 의 Frobenius-norm optimality 를 보장하는가?
- Compression ratio $r(m+n)/(mn)$ 가 어떤 $r$ 부터 효과적인가?
- Lebedev 2014 의 SVD-based convolution 분해는 어떻게 4D kernel 에서 작동하는가?

---

## 🔍 왜 Low-Rank 가 Compression 의 4번째 axis 인가

Pruning · Quantization · KD 외에 weight matrix 가 **사실상 low rank** 라는 redundancy 가 있습니다. 학습된 weight 의 SVD 가 long-tail spectrum 을 보이면 (작은 singular value 가 많음) → rank truncation 이 자연스러운 압축.

이 redundancy 는 LoRA (Ch5-03) 의 fine-tune 시 직접 활용되고, MobileNet 의 depthwise separable convolution (Ch5-02 의 일반화) 도 같은 동기.

---

## 📐 수학적 선행 조건

- 선형 대수: SVD, eigenvalue, rank
- Frobenius / spectral norm
- (선택) Optimization 의 PCA

---

## 📖 직관적 이해

### SVD 의 의미

$W = U \Sigma V^\top$:
- $U$: left singular vector — output space basis
- $\Sigma$: singular value (대각, 내림차순) — 각 basis 의 "중요도"
- $V$: right singular vector — input space basis

```
W (m×n)  =  U (m×r)  ·  Σ (r×r)  ·  V^T (r×n)
            ↑          ↑           ↑
            기저       크기       기저
            
Truncate: 작은 σ_i 무시 → rank r' < r 로 압축
```

### Storage 비교

```
Original W:        m × n parameters
Low-rank UV^T:    (m + n) × r parameters

Compression ratio: r(m+n) / (mn) = r/(min(m,n)) approximately
                  → r ≪ min(m, n) 이면 효율
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — SVD

$W \in \mathbb{R}^{m \times n}$ ($m \geq n$ 가정):
$$
W = U \Sigma V^\top, \quad U \in \mathbb{R}^{m \times n}, \Sigma = \mathrm{diag}(\sigma_1, \ldots, \sigma_n), V \in \mathbb{R}^{n \times n}
$$

$\sigma_1 \geq \sigma_2 \geq \ldots \geq \sigma_n \geq 0$.

### 정의 1.2 — Low-Rank Approximation

Rank-$r$ truncation:
$$
W_r = U_{:, :r} \Sigma_{:r, :r} V_{:, :r}^\top = \sum_{i=1}^r \sigma_i u_i v_i^\top
$$

### 정의 1.3 — Approximation Error

Frobenius norm:
$$
\|W - W_r\|_F^2 = \sum_{i=r+1}^n \sigma_i^2
$$

Spectral norm: $\|W - W_r\|_2 = \sigma_{r+1}$.

### 정의 1.4 — Factored Form

$U' = U_{:, :r} \sqrt{\Sigma_{:r, :r}} \in \mathbb{R}^{m \times r}$, $V' = V_{:, :r} \sqrt{\Sigma_{:r, :r}} \in \mathbb{R}^{n \times r}$:
$$
W_r = U' V'^\top
$$

→ neural network 에서 $Wx$ 대신 $U' (V'^\top x)$ — 작은 두 matmul.

---

## 🔬 정리와 증명

### 정리 1.1 — Eckart-Young (Rank-r Frobenius Optimality)

$$
W_r = \arg\min_{B: \mathrm{rank}(B) \leq r} \|W - B\|_F^2
$$

**증명 sketch**: $W = U\Sigma V^\top$. $B$ 의 rank-$r$ → $B = X Y^\top$, $X \in \mathbb{R}^{m \times r}$, $Y \in \mathbb{R}^{n \times r}$. $\|W - XY^\top\|_F^2$ 최소화 → KKT 분석으로 $X = U_{:, :r}, Y^\top = \Sigma_{:r, :r} V_{:, :r}^\top$ (또는 동등) $\square$.

### 정리 1.2 — Compression Effectiveness

$W \in \mathbb{R}^{1024 \times 1024}$, rank 256 → params $1024^2 \to 2 \cdot 1024 \cdot 256 = 524288$ ≈ 50% 감소. $r = 64$ → 87.5% 감소. $r = 16$ → 96.9% 감소.

### 정리 1.3 — Spectrum 의 Long-Tail Property

학습된 NN weight 의 singular value 가 종종 long-tail — top 10% singular value 가 합의 80% 차지 (heavy-head). → small $r$ 으로도 대부분 정보 보존.

(이 성질이 LoRA 의 motivation, Aghajanyan 2020 의 intrinsic rank.)

### 정리 1.4 — Convolution 의 분해 (Lebedev 2014)

Conv kernel $K \in \mathbb{R}^{C_o \times C_i \times k \times k}$. Reshape to 2D matrix $K' \in \mathbb{R}^{C_o \times (C_i k^2)}$ → SVD → rank-$r$:
$$
K' \approx U V^\top, \quad U \in \mathbb{R}^{C_o \times r}, V \in \mathbb{R}^{(C_i k^2) \times r}
$$

→ original conv = (1×1 conv $V'$) ∘ (decoded back to spatial) ∘ (1×1 conv $U$). Computation 감소.

---

## 💻 PyTorch 구현 검증

### 실험 1 — SVD-Based Linear Layer 압축

```python
import torch
import torch.nn as nn

def low_rank_decompose(W, rank):
    """W (m, n) → (U, V) where W ≈ U V^T, rank r"""
    U, S, V = torch.svd(W)
    U_r = U[:, :rank] * S[:rank].sqrt()
    V_r = V[:, :rank] * S[:rank].sqrt()
    return U_r, V_r   # W ≈ U_r @ V_r.T

class LowRankLinear(nn.Module):
    def __init__(self, in_f, out_f, rank):
        super().__init__()
        self.A = nn.Linear(in_f, rank, bias=False)   # V^T
        self.B = nn.Linear(rank, out_f, bias=True)   # U
    def forward(self, x):
        return self.B(self.A(x))
    
    @classmethod
    def from_linear(cls, linear, rank):
        U, V = low_rank_decompose(linear.weight.data, rank)
        layer = cls(linear.in_features, linear.out_features, rank)
        layer.A.weight.data = V.T     # rank × in_f
        layer.B.weight.data = U       # out_f × rank
        if linear.bias is not None: layer.B.bias.data = linear.bias.data
        return layer
```

### 실험 2 — Approximation Error 측정

```python
def compute_error(W, rank):
    U, S, V = torch.svd(W)
    W_r = U[:, :rank] @ torch.diag(S[:rank]) @ V[:, :rank].T
    return (W - W_r).norm() / W.norm()

W = torch.randn(1024, 1024)
for r in [16, 32, 64, 128, 256, 512]:
    err = compute_error(W, r)
    compression = (W.numel() - 2*W.shape[0]*r) / W.numel()
    print(f"rank {r}: error {err:.4f}, compression {compression:.2%}")
# Random matrix 는 spectrum flat → low rank 가 효과 적음
# Trained NN weight 에서는 dramatic drop
```

### 실험 3 — Trained NN 의 Spectrum 분석

```python
import torchvision.models as models

resnet = models.resnet50(pretrained=True)
W = resnet.layer4[0].conv2.weight.flatten(1)   # (256, 256·9) reshape
U, S, V = torch.svd(W)
import matplotlib.pyplot as plt
plt.semilogy(S.numpy()); plt.xlabel('singular value index'); plt.ylabel('σ')
plt.title('ResNet50 layer 의 spectrum (long-tail)')
# Top 100 σ 가 합의 90% → rank 100 으로 압축 가능
```

### 실험 4 — Lebedev Conv 분해

```python
def decompose_conv(conv_layer, rank):
    """4D kernel 의 SVD-based 분해"""
    K = conv_layer.weight.data   # (C_o, C_i, k, k)
    C_o, C_i, kh, kw = K.shape
    K_2d = K.reshape(C_o, C_i * kh * kw)
    U, S, V = torch.svd(K_2d)
    U_r = U[:, :rank] * S[:rank].sqrt()
    V_r = V[:, :rank] * S[:rank].sqrt()
    
    # Original: (B, C_i, H, W) → conv → (B, C_o, H, W)
    # Decomposed: 
    #   (B, C_i, H, W) → spatial conv with V_r reshape (rank, C_i, k, k) → (B, rank, H, W)
    #   → 1×1 conv with U_r (C_o, rank) → (B, C_o, H, W)
    
    spatial_conv = nn.Conv2d(C_i, rank, (kh, kw), 
                             stride=conv_layer.stride, padding=conv_layer.padding, bias=False)
    spatial_conv.weight.data = V_r.T.reshape(rank, C_i, kh, kw)
    
    pointwise_conv = nn.Conv2d(rank, C_o, 1, bias=conv_layer.bias is not None)
    pointwise_conv.weight.data = U_r.reshape(C_o, rank, 1, 1)
    if conv_layer.bias is not None: pointwise_conv.bias.data = conv_layer.bias.data
    
    return nn.Sequential(spatial_conv, pointwise_conv)
```

---

## 🔗 실전 활용

| 시나리오 | Low-Rank 적용 |
|---------|-------------|
| LLM fine-tuning | LoRA (Ch5-03) — frozen W + low-rank update |
| MobileNet | Depthwise separable conv (Tucker 의 special case) |
| BERT 압축 | Layer-wise SVD truncation |
| CNN edge inference | Lebedev 의 conv 분해 |
| RNN/Transformer 의 weight | rank-256 으로 50% 압축 가능 |

---

## ⚖️ 가정과 한계

- Spectrum 이 long-tail 일 때만 효과적 — 일부 layer (특히 attention output) 은 거의 full-rank.
- 압축률 $r/n$ 의 acc-cost trade-off — small $r$ 시 큰 acc drop.
- Fine-tune 후 SVD 또는 SVD 후 fine-tune 의 순서 영향 — 후자가 일반적.
- Low-rank = 2 sequential GEMM — kernel launch overhead 때문에 small batch 에서 효과 미미.

---

## 📌 핵심 정리

$$
\boxed{W \approx U_r \Sigma_r V_r^\top, \quad \|W - W_r\|_F^2 = \sum_{i > r} \sigma_i^2}
$$

| Decision | Option |
|----------|--------|
| Rank $r$ | spectrum 분석 후 선택 |
| Layer 적용 | spectrum long-tail 한 layer 만 |
| Combination | + Pruning / Quantization (Ch5-04) |

> **핵심**: SVD truncation 의 Eckart-Young optimality — rank-$r$ approximation 의 표준.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 4096×1024 weight 의 rank-128 압축 시 storage ratio?

<details>
<summary>해설</summary>

Original: $4096 \cdot 1024 = 4.19$M. Low-rank: $(4096 + 1024) \cdot 128 = 655$K. Ratio = 15.6%. 약 6.4× compression.
</details>

**문제 2 (심화)**: SVD 의 truncation 이 다른 norm (e.g., $L_1$, spectral) 에서도 optimal 인가?

<details>
<summary>해설</summary>

(1) **Spectral norm**: SVD truncation 도 optimal (Mirsky 정리). (2) **$L_1$ norm**: 일반적으로 NOT optimal — robust PCA, Huber loss 가 다른 해. (3) **Weighted Frobenius**: optimal solution 이 weighted SVD. 일반적인 distortion 에서는 SVD 가 best practice 지만 task-specific norm 이면 다른 분해 (e.g., NMF, robust PCA) 고려.
</details>

**문제 3 (논문 비평)**: Low-rank approximation 이 LLM 에서 dramatic 한 효과를 못 내는 이유?

<details>
<summary>해설</summary>

(1) **Attention QKV** 의 spectrum 이 종종 flat — 모든 head 가 다른 방향 활용. (2) **Embedding** layer 의 rank 가 vocabulary 크기 — naturally 큼. (3) **Multi-head attention** 후의 output projection 도 다양한 head 의 정보 합산 — low-rank 손실 큼. → LoRA 같은 **delta** approach (frozen W + low-rank update) 가 효과적 (Ch5-03). 직접 truncation 보다 fine-tune 의 efficient parameterization 으로.
</details>

---

<div align="center">

[◀ 이전 (Ch4-06. Self-Distillation)](../ch4-distillation/06-self-distillation.md) · [📚 README](../README.md) · [다음 ▶ (02. Tucker · CP Decomposition)](./02-tensor-decomposition.md)

</div>
