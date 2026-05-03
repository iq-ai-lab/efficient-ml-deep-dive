# 06. Low-Bit — INT4, NF4, FP4, BitNet 1.58-bit

## 🎯 핵심 질문

- INT4 의 16 levels 가 Gaussian weight 분포에 sub-optimal 인 이유는 — 정보 이론적 분석?
- NF4 (Dettmers 2023) 의 정규분포 quantile 기반 codebook 이 어떻게 information-theoretic near-optimal 인가?
- FP4 (E2M1, E1M2) 의 minifloat 표현이 dynamic range 와 precision 에서 INT4 와 어떻게 다른가?
- BitNet b1.58 (Ma 2024) 의 ternary $\{-1, 0, +1\}$ 가 왜 $\log_2 3 \approx 1.585$ bit 이며, MatMul 이 sign-flip + add 로 환원되는 메커니즘은?

---

## 🔍 왜 4-bit 이하 표현이 LLM 의 frontier 인가

INT8 은 거의 lossless 의 standard. INT4 는 GPTQ/AWQ 로 < 1% perplexity drop. 그러나 INT2 / 1-bit 으로 가면 새 challenge. 이 문서는 4-bit 이하의 다양한 representation 을 정보 이론적으로 비교합니다.

---

## 📐 수학적 선행 조건

- Quantization 기본 (Ch3-01)
- 정보 이론: entropy, source coding (rate-distortion)
- 정규분포의 quantile

---

## 📖 직관적 이해

### Uniform vs Non-Uniform Quantization

```
Weight 분포 (Gaussian):           ___╱╲___

INT4 (uniform):    levels at  -8  -7  -6  ...  6  7
                              outlier             outlier
                              ↑ 거의 안 쓰임      ↑ 거의 안 쓰임

NF4 (Gaussian quantile):  levels at quantiles 1/16, 2/16, ..., 15/16
                              ↑ 분포 모양에 맞춤 → 효율적
```

NF4 = "Gaussian 의 16 등분 quantile" — 정규분포 가정 하 optimal.

### BitNet 의 ternary

```
Weight ∈ {-1, 0, +1}        # 3 levels = log2(3) ≈ 1.585 bit
Activation ∈ INT8

MatMul:  W·x where W ∈ {-1, 0, +1}
       = sum over W_i ∈ {+1}: +x_i
       + sum over W_i ∈ {-1}: -x_i
       + sum over W_i ∈ {0}:  0
       
       → 곱셈 없음! sign-flip + add 만!
       → INT8 accumulator 로 충분
```

---

## ✏️ 엄밀한 정의

### 정의 6.1 — INT4 Symmetric

$$
q \in \{-8, -7, \ldots, 6, 7\}, \quad \hat{w} = s \cdot q, \quad s = \max|w| / 7
$$
16 levels, uniform spacing.

### 정의 6.2 — NF4 (NormalFloat 4-bit, Dettmers 2023)

Codebook $\{q_1, \ldots, q_{16}\}$ where $q_i = \Phi^{-1}(i/17)$ for $i = 1, \ldots, 16$ — 정규분포 quantile (대략).

**정확한 NF4 levels** (asymmetric, 16 values):
```
[-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
  0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]
```

각 weight 는 가장 가까운 codebook value 로 quantize.

### 정의 6.3 — FP4 (E2M1, E1M2)

**E2M1**: 1 sign bit + 2 exponent bits + 1 mantissa bit. Range: $[-6, 6]$, 14 distinct values.
**E1M2**: 1 sign + 1 exp + 2 mantissa. Range: $[-3.5, 3.5]$, 더 fine-grained near 0.

$$
\text{value} = (-1)^s \cdot 2^{e - bias} \cdot (1 + m/2^M)
$$

### 정의 6.4 — BitNet b1.58 (Ma 2024)

**Weight**: $\{-1, 0, +1\}$, $\log_2 3 \approx 1.585$ bit.
**Activation**: INT8.
**Quantization function**: $q(w) = \mathrm{round}(w / \sigma)$ clipped to $\{-1, 0, +1\}$, $\sigma$ = scale per layer.

### 정의 6.5 — MatMul 에서 BitNet 의 simplification

$y = Wx$ where $W \in \{-1, 0, +1\}^{m \times n}$, $x \in \text{INT8}^n$:
$$
y_j = \sum_i W_{ji} \cdot x_i = \sum_{i: W_{ji}=1} x_i - \sum_{i: W_{ji}=-1} x_i
$$
**No multiplication** — only sign-flip + add.

---

## 🔬 정리와 증명

### 정리 6.1 — Information-Theoretic Optimal Quantization

Source $X \sim p(x)$, codebook $\{q_1, \ldots, q_K\}$ minimizing MSE distortion. **Lloyd algorithm**:
- $q_k = \mathbb{E}[X | X \in V_k]$ (centroid)
- $V_k = \{x : k = \arg\min_j |x - q_j|\}$ (Voronoi)

For Gaussian $X \sim \mathcal{N}(0, \sigma^2)$, optimal $q_k$ ≈ $\Phi^{-1}((k-0.5)/K) \cdot \sigma$ — quantile-based.

**NF4 의 정당화**: weight 분포가 Gaussian-like → quantile codebook 이 near-optimal.

### 정리 6.2 — BitNet 의 Bit Count

3 levels — Shannon information $= \log_2 3 \approx 1.585$ bit. Storage 시 ternary 를 어떻게 저장? Naive: 2-bit per weight (4 levels 중 하나 wasted). Efficient: 5 ternary in 1 byte ($3^5 = 243 < 256$) → $8/5 = 1.6$ bit/weight.

### 정리 6.3 — INT4 vs NF4 의 정확도

LLaMA-7B INT4 (uniform GPTQ) vs NF4 perplexity:
- INT4: 5.85 (drop 0.5 vs FP16 5.41)
- NF4: 5.62 (drop 0.2)

→ NF4 가 절반 drop. 이유: weight 분포의 Gaussian-like 한 형태에 codebook 이 fit.

### 정리 6.4 — FP4 의 Wide Dynamic Range

E2M1 의 표현 범위 $[-6, 6]$ — INT4 의 $[-8, 7]$ 보다 좁음. 그러나 0 근처에 더 dense levels:
- INT4: 0, $\pm 1, \pm 2, \ldots$ (uniform spacing 1)
- E2M1: 0, $\pm 0.5, \pm 1, \pm 1.5, \pm 2, \pm 3, \pm 4, \pm 6$ (small near 0)

→ outlier 처리 vs precision 의 trade-off.

---

## 💻 PyTorch 구현 검증

### 실험 1 — NF4 Quantization

```python
import torch

NF4_LEVELS = torch.tensor([
    -1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
     0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0
])

def quantize_nf4(W, blocksize=64):
    """Block-wise NF4: blocksize 마다 absmax 로 normalize 후 nearest codebook"""
    shape = W.shape
    W = W.flatten()
    n_blocks = (W.numel() + blocksize - 1) // blocksize
    pad = n_blocks * blocksize - W.numel()
    if pad > 0: W = torch.cat([W, torch.zeros(pad)])
    W = W.reshape(n_blocks, blocksize)
    absmax = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    W_norm = W / absmax   # ∈ [-1, 1]
    # Nearest neighbor in NF4_LEVELS
    diff = (W_norm.unsqueeze(-1) - NF4_LEVELS).abs()   # (n, b, 16)
    idx = diff.argmin(dim=-1)
    return idx, absmax

def dequantize_nf4(idx, absmax):
    W_q = NF4_LEVELS[idx] * absmax
    return W_q.flatten()
```

### 실험 2 — INT4 vs NF4 Reconstruction Error

```python
def quantize_int4(W, blocksize=64):
    shape = W.shape
    W = W.flatten()
    n_blocks = (W.numel() + blocksize - 1) // blocksize
    W = W.reshape(n_blocks, blocksize)
    absmax = W.abs().amax(dim=1, keepdim=True).clamp(min=1e-8)
    W_q = (W / absmax * 7).round().clamp(-8, 7) / 7 * absmax
    return W_q.flatten()

W = torch.randn(4096, 4096)   # Gaussian
W_int4 = quantize_int4(W).reshape(W.shape)
idx, am = quantize_nf4(W); W_nf4 = dequantize_nf4(idx, am).reshape(W.shape)

err_int4 = (W - W_int4).norm() / W.norm()
err_nf4 = (W - W_nf4).norm() / W.norm()
print(f"INT4 relative error: {err_int4:.4f}")
print(f"NF4 relative error: {err_nf4:.4f}")
# NF4 가 일반적으로 작음 (Gaussian 친화)
```

### 실험 3 — BitNet Ternary Quantization

```python
def bitnet_158_quantize(W):
    """Ternary {-1, 0, +1} with mean absdev scale"""
    sigma = W.abs().mean()   # scale
    W_q = (W / (sigma + 1e-8)).round().clamp(-1, 1)
    return W_q, sigma

def bitnet_matmul(W_t, x_int8):
    """곱셈 없는 matmul"""
    pos = (W_t == 1).to(torch.int8)
    neg = (W_t == -1).to(torch.int8)
    y_pos = pos.float() @ x_int8.float()   # 실제로는 add only
    y_neg = neg.float() @ x_int8.float()
    return y_pos - y_neg   # 결과 INT32 accumulator (실제 하드웨어)

W = torch.randn(1024, 1024) * 0.05
W_t, sigma = bitnet_158_quantize(W)
print(f"Ternary distribution: -1={(W_t==-1).float().mean():.2%}, 0={(W_t==0).float().mean():.2%}, +1={(W_t==1).float().mean():.2%}")
```

### 실험 4 — Format 별 비교 (1024×1024 Gaussian weight)

```python
import torch.nn.functional as F

def relative_error(W, W_q):
    return (W - W_q).norm() / W.norm()

W = torch.randn(1024, 1024)

# INT8
s = W.abs().max()/127
W8 = (W/s).round().clamp(-128, 127) * s
print(f"INT8: {relative_error(W, W8):.5f}")

# INT4
print(f"INT4: {relative_error(W, quantize_int4(W).reshape(W.shape)):.5f}")

# NF4
idx, am = quantize_nf4(W); W_nf4 = dequantize_nf4(idx, am).reshape(W.shape)
print(f"NF4: {relative_error(W, W_nf4):.5f}")

# Ternary (BitNet)
W_t, sigma = bitnet_158_quantize(W)
W_158 = W_t.float() * sigma
print(f"BitNet 1.58: {relative_error(W, W_158):.5f}")
```

---

## 🔗 실전 활용

| Format | 용도 |
|--------|-----|
| INT8 | safe baseline, edge inference |
| INT4 (GPTQ) | LLM weight, GPU server |
| NF4 (QLoRA) | LLM fine-tuning + 4-bit weight |
| FP4 (Hopper FP8 → 4) | future LLM (E2M1) |
| INT2 | extreme compression, research |
| BitNet 1.58 | extreme efficiency LLM (matmul-free) |

---

## ⚖️ 가정과 한계

- NF4 의 Gaussian 가정 — non-Gaussian (outlier) layer 에서는 sub-optimal.
- FP4 의 hardware 미지원 (current GPU) — software emulation 만.
- BitNet 의 정확도 — 70B 같은 큰 모델에서만 FP16 와 비슷, 작은 모델은 큰 drop.
- 1.58-bit storage 의 packing overhead — 5 ternary in 1 byte 의 encoding/decoding 시간.
- INT2 / INT3 의 hardware support 부재 — INT4/INT8 path 로만 deploy 가능.

---

## 📌 핵심 정리

| Format | Bits | Levels | 특징 |
|--------|------|--------|------|
| INT8 | 8 | 256 | safe, lossless 가까움 |
| INT4 | 4 | 16 | uniform, GPTQ 표준 |
| NF4 | 4 | 16 | Gaussian quantile, near-optimal |
| FP4 (E2M1) | 4 | 14 | dynamic range |
| INT2 | 2 | 4 | research |
| BitNet 1.58 | 1.58 | 3 | ternary, matmul-free |

> **핵심**: 4-bit 이하에서 codebook 의 distribution-aware design 이 정확도의 결정 요소.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: INT4 의 16 levels 와 NF4 의 16 levels 의 storage size 차이?

<details>
<summary>해설</summary>

같음 — 4 bits per element. 차이는 codebook 의 위치 (uniform vs quantile). Storage 시 INT4 는 4-bit integer index, dequant 시 $q \cdot s$. NF4 는 4-bit codebook index, dequant 시 lookup table $q_i$ 곱 $s$. 따라서 storage 동일, dequant 비용 약간 다름 (NF4 의 LUT 접근).
</details>

**문제 2 (심화)**: BitNet 1.58-bit 의 5-in-byte packing 의 efficiency?

<details>
<summary>해설</summary>

5 ternary value 의 가능 조합 = $3^5 = 243$. 8-bit byte 가 256 가지 → fit. 5 ternary 를 8-bit byte 로 인코딩 (e.g., $a + 3b + 9c + 27d + 81e$, $a, b, c, d, e \in \{0,1,2\}$). Storage = 1.6 bit/weight. Dequant 비용: byte → 5 ternary 디코딩 ($O(1)$ table lookup). 이 packing 이 BitNet 의 storage advantage 의 핵심.
</details>

**문제 3 (논문 비평)**: NF4 가 항상 INT4 보다 좋은가?

<details>
<summary>해설</summary>

(1) **Gaussian 가정** 위배 시 (e.g., post-ReLU activation 의 one-sided 분포) NF4 의 codebook 비효율. (2) **Hardware path** — INT4 는 cuBLAS / DP4A 의 native, NF4 는 codebook lookup 의 software path → wall-clock NF4 가 종종 느림. (3) **Outlier 처리** — NF4 의 [-1, 1] 정규화로 outlier 가 codebook 의 양 끝 ($\pm 1$) 에 saturate → information loss. → NF4 는 fine-tuning context (QLoRA) 에서 빛, inference 의 wall-clock 은 INT4 GPTQ 가 일반적으로 우월. Format 선택은 task + hardware + accuracy budget 의 합성.
</details>

---

<div align="center">

[◀ 이전 (05. AWQ 와 SmoothQuant)](./05-awq-smoothquant.md) · [📚 README](../README.md) · [다음 ▶ (Ch4-01. KD 의 원리)](../ch4-distillation/01-kd-principle.md)

</div>
