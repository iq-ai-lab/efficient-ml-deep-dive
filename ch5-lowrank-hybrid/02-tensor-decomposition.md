# 02. Tucker · CP Decomposition

## 🎯 핵심 질문

- 4D conv kernel $K \in \mathbb{R}^{C_o \times C_i \times k \times k}$ 가 어떻게 multilinear tensor decomposition 으로 분해되는가?
- CP decomposition 의 sum of rank-1 outer products $\sum_r u_r \otimes v_r \otimes w_r$ 이 어떻게 효율적인가?
- Tucker decomposition $\mathcal{T} = \mathcal{G} \times_1 U \times_2 V \times_3 W$ 의 core tensor $\mathcal{G}$ 와 factor matrices 의 의미는?
- MobileNet 의 depthwise separable convolution 이 Tucker decomposition 의 어떤 special case 인가?

---

## 🔍 왜 Tensor Decomposition 이 CNN 압축의 토대인가

CNN 의 conv kernel 은 4D tensor — 2D SVD 만으로 자연스럽게 분해 안 됨. Tucker / CP decomposition 이 multi-dimensional 분해의 일반화 — MobileNet 의 separable conv, Inception 의 1×1 + 3×3 분리 등 모두 이 framework 의 instance.

---

## 📐 수학적 선행 조건

- SVD (Ch5-01)
- Tensor 의 outer product, mode-$n$ product
- Tucker 분해의 ALS (Alternating Least Squares)

---

## 📖 직관적 이해

### CP Decomposition

```
4D tensor T (a, b, c, d)
        ↓
T ≈ ∑_{r=1}^R u_r ⊗ v_r ⊗ w_r ⊗ x_r

각 항: rank-1 4D tensor (4 vector 의 outer product)
                                   
Storage:  R · (a + b + c + d)  vs original  a·b·c·d
```

### Tucker Decomposition

```
T = G ×_1 U ×_2 V ×_3 W ×_4 X
    ↑    ↑    ↑    ↑    ↑
    core  factor matrices (각 mode 의 basis)

T (a × b × c × d) = G (R_1 × R_2 × R_3 × R_4) ×_1 U (a × R_1) ...

Storage:  R_1·R_2·R_3·R_4 (core) + a·R_1 + b·R_2 + c·R_3 + d·R_4
```

### MobileNet 의 Separable Conv = Tucker 의 special case

```
Standard conv:    K (C_o × C_i × k × k)  ← 4D, 모든 channel × spatial 동시
                            ↓ Tucker (R_2 = C_i, R_3 = R_4 = k)
Depthwise:        D (C_i × 1 × k × k)    ← spatial conv per channel (group=C_i)
Pointwise:        P (C_o × C_i × 1 × 1)  ← channel mixing only
                            ↑ Tucker 의 R_1 작음 형태
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — CP Decomposition

$\mathcal{T} \in \mathbb{R}^{a_1 \times \ldots \times a_N}$:
$$
\mathcal{T} \approx \sum_{r=1}^R u_r^{(1)} \otimes u_r^{(2)} \otimes \ldots \otimes u_r^{(N)}
$$

$u_r^{(i)} \in \mathbb{R}^{a_i}$, $\otimes$: outer product.

### 정의 2.2 — Tucker Decomposition

$$
\mathcal{T} \approx \mathcal{G} \times_1 U^{(1)} \times_2 U^{(2)} \times \ldots \times_N U^{(N)}
$$

$\mathcal{G} \in \mathbb{R}^{R_1 \times \ldots \times R_N}$: core tensor.
$U^{(i)} \in \mathbb{R}^{a_i \times R_i}$: factor matrix.

### 정의 2.3 — Mode-$n$ Product

$\mathcal{T} \times_n U$ : $T \in \mathbb{R}^{a_1 \times \ldots \times a_n \times \ldots \times a_N}$, $U \in \mathbb{R}^{a_n' \times a_n}$:
$$
(\mathcal{T} \times_n U)_{i_1, \ldots, i_n', \ldots, i_N} = \sum_{i_n} T_{i_1, \ldots, i_n, \ldots, i_N} U_{i_n', i_n}
$$

### 정의 2.4 — HOSVD (Higher-Order SVD)

Tucker 의 표준 algorithm: 각 mode 의 unfolding 의 SVD 로 factor matrix 결정.
- $T_{(n)}$: mode-$n$ unfolding (matrix)
- $U^{(n)} = $ left singular vectors of $T_{(n)}$
- $\mathcal{G} = \mathcal{T} \times_1 U^{(1)\top} \times_2 \ldots$

---

## 🔬 정리와 증명

### 정리 2.1 — CP rank 의 일반적 NP-hard

CP rank 결정 (필요 minimum $R$) 은 NP-hard — Tucker 와 다른 점.

**Tucker rank**: 각 mode unfolding 의 rank (multilinear rank). Polynomial time HOSVD.

### 정리 2.2 — Tucker 의 Compression Ratio

원 tensor $a_1 \cdot a_2 \cdot a_3 \cdot a_4$ vs Tucker $R_1 R_2 R_3 R_4 + \sum a_i R_i$.

CNN $4 \times 4 \times 3 \times 3 \times 64 \times 64$ 의 conv: original $\sim 36k$. Tucker $R_3 = R_4 = 3, R_1 = R_2 = 16$: core $9 \cdot 16^2 \approx 2k$ + factor $\sim 320$ → 6× compression.

### 정리 2.3 — Depthwise Separable as Tucker Special Case

Depthwise conv: $C_i$ 별 독립 → group conv with $\mathrm{groups} = C_i$. Tucker 의 $R_3 = R_4 = k$ (spatial mode 그대로) + $R_1 = 1$ (output channel collapse before pointwise) + $R_2 = C_i$ (input channel preserve in groups).

Then pointwise: $1 \times 1$ conv $\Leftrightarrow$ Tucker 의 mode-1 expansion.

### 정리 2.4 — CP 의 ALS Convergence

Alternating Least Squares 가 CP 의 standard algorithm — 각 factor 를 fix 하고 다른 factor optimize. **Local minimum** 으로 수렴 (global 보장 없음, NP-hard).

---

## 💻 PyTorch 구현 검증

### 실험 1 — Tucker 분해 (HOSVD)

```python
import torch
import tensorly as tl
from tensorly.decomposition import tucker

K = torch.randn(64, 32, 3, 3)   # CNN kernel
ranks = [16, 16, 3, 3]   # Tucker ranks
core, factors = tucker(K.numpy(), rank=ranks)
print(f"Core: {core.shape}, factors: {[f.shape for f in factors]}")

# Reconstruct
K_approx = tl.tucker_to_tensor((core, factors))
err = ((K.numpy() - K_approx) ** 2).mean()
print(f"Reconstruction error: {err:.6f}")
```

### 실험 2 — CP 분해

```python
from tensorly.decomposition import parafac

K = torch.randn(64, 32, 3, 3)
weights, factors = parafac(K.numpy(), rank=32)
# factors: [u (64, 32), v (32, 32), w (3, 32), x (3, 32)]
K_cp = tl.cp_to_tensor((weights, factors))
err = ((K.numpy() - K_cp) ** 2).mean()
print(f"CP error (rank 32): {err:.6f}")
```

### 실험 3 — CNN 의 Tucker 분해 적용

```python
import torch.nn as nn

def tucker_conv(conv_layer, ranks=[16, 16, 3, 3]):
    """Tucker decomposition of conv kernel + 3 layer split"""
    K = conv_layer.weight.data
    core, factors = tucker(K.numpy(), rank=ranks)
    
    # 3-layer decomposition:
    # 1. Pointwise: input channel → R_2
    # 2. Tucker core conv: R_2 → R_1 with kernel of size R_3 × R_4
    # 3. Pointwise: R_1 → output channel
    
    in_ch, out_ch = K.shape[1], K.shape[0]
    pw1 = nn.Conv2d(in_ch, ranks[1], 1, bias=False)
    pw1.weight.data = torch.tensor(factors[1].T).reshape(ranks[1], in_ch, 1, 1).float()
    
    core_conv = nn.Conv2d(ranks[1], ranks[0], (ranks[2], ranks[3]),
                          stride=conv_layer.stride, padding=conv_layer.padding, bias=False)
    core_conv.weight.data = torch.tensor(core).float()
    
    pw2 = nn.Conv2d(ranks[0], out_ch, 1, bias=conv_layer.bias is not None)
    pw2.weight.data = torch.tensor(factors[0]).reshape(out_ch, ranks[0], 1, 1).float()
    if conv_layer.bias is not None: pw2.bias.data = conv_layer.bias.data
    
    return nn.Sequential(pw1, core_conv, pw2)
```

### 실험 4 — Depthwise Separable 비교

```python
class DepthwiseSeparable(nn.Module):
    """MobileNet 스타일"""
    def __init__(self, in_ch, out_ch, k=3, padding=1):
        super().__init__()
        self.dw = nn.Conv2d(in_ch, in_ch, k, padding=padding, groups=in_ch, bias=False)
        self.pw = nn.Conv2d(in_ch, out_ch, 1)
    def forward(self, x):
        return self.pw(self.dw(x))

# Vs standard conv
in_ch, out_ch, k = 256, 512, 3
std_params = in_ch * out_ch * k * k                     # 1.18M
dw_params = in_ch * k * k + in_ch * out_ch              # 133K, ~9× 압축
print(f"Standard: {std_params}, DW separable: {dw_params}")
```

---

## 🔗 실전 활용

| Tensor Decomp | 사용 |
|--------------|-----|
| Tucker | CNN conv 압축 (Lebedev 2014) |
| CP | RNN weight 압축 (rare) |
| Depthwise Separable | MobileNet, ShuffleNet, EfficientNet |
| Block Term Decomposition | 중간 형태 |
| Tensor Train (TT) | 매우 high-dim tensor (RNN의 hidden state) |

---

## ⚖️ 가정과 한계

- CP rank 결정의 NP-hard — heuristic rank 선택만 가능.
- ALS 의 local minimum — 다른 초기값에서 다른 결과.
- Conv 의 Tucker 분해는 spatial dim ($k=3$) 을 그대로 또는 작게 — 이미 작은 spatial dim 의 추가 분해 효과 미미.
- Hardware 효과 — 3-step decomposed conv 의 launch overhead 가 작은 input 에서 dominant.
- Fine-tune 필요 — naive truncation 후 acc drop, retraining 으로 회복.

---

## 📌 핵심 정리

| 분해 | 형식 | 사용 |
|------|------|------|
| CP | $\sum_r u_r \otimes v_r \otimes w_r$ | 작은 분해 (RNN) |
| Tucker | $\mathcal{G} \times_1 U \times_2 V \times_3 W$ | CNN conv |
| Depthwise Separable | Tucker 의 special case | MobileNet |
| TT | sequential matrix product | 매우 high-dim |

> **핵심**: Tensor decomposition 은 multi-dim weight 의 redundancy 분리 — CNN 의 separable conv 가 그 instance.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $K \in \mathbb{R}^{64 \times 32 \times 3 \times 3}$ 의 Tucker (16, 16, 3, 3) 압축률?

<details>
<summary>해설</summary>

Original: $64 \cdot 32 \cdot 9 = 18{,}432$. Tucker: core $16 \cdot 16 \cdot 9 = 2304$ + factor $64 \cdot 16 + 32 \cdot 16 + 3 \cdot 3 + 3 \cdot 3 = 1554$ = 3858. 5× 압축.
</details>

**문제 2 (심화)**: Depthwise Separable Conv 의 receptive field 가 표준 conv 와 차이 없는 이유?

<details>
<summary>해설</summary>

Depthwise: 각 channel 별 spatial conv ($k \times k$) — receptive field $k \times k$. Pointwise: 1×1 — receptive field 변화 없음. 합산하면 $k \times k$ — standard conv 와 동일. **차이는 cross-channel mixing 의 timing**: standard 는 spatial+channel 동시, separable 은 spatial 먼저 그 후 channel — capacity 차이는 있지만 receptive field 동일.
</details>

**문제 3 (논문 비평)**: Tucker 의 rank 자동 결정 방법?
**문제 3 (논문 비평)**: Tucker 의 rank 자동 결정 방법?

<details>
<summary>해설</summary>

(1) **Spectrum thresholding**: 각 mode unfolding 의 SVD 의 누적 energy (e.g., 90%) 까지의 rank. (2) **Bayesian Tucker**: variational Bayes 로 rank 자동 (Mørup 2009). (3) **VBMF (Variational Bayesian Matrix Factorization)**: noise model 가정 하 optimal rank 추정. (4) **Cross-validation**: holdout error minimum 에서. 실용적으로는 spectrum thresholding + fine-tune 후 acc 측정의 grid search.
</details>

---

<div align="center">

[◀ 이전 (01. Low-Rank Factorization)](./01-low-rank-factorization.md) · [📚 README](../README.md) · [다음 ▶ (03. LoRA Revisit)](./03-lora-revisit.md)

</div>
