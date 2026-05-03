# 01. Quantization 의 기본 수학

## 🎯 핵심 질문

- $x_q = \mathrm{round}(x/s) + z$ 의 scale $s$ 와 zero-point $z$ 는 어떤 calibration 기준 (absolute-max · percentile · KL divergence min) 에서 도출되는가?
- Symmetric ($z = 0$) vs asymmetric quantization 의 trade-off 와 사용 상황은?
- Per-tensor · per-channel · per-group granularity 의 정확도-비용 trade-off 는?
- INT8/INT4 의 정수 표현 범위가 정해지면 quantization grid 는 어떻게 결정되는가?

---

## 🔍 왜 Quantization 의 기본 수학이 모든 챕터의 토대인가

PTQ (Ch3-02), QAT (Ch3-03), GPTQ (Ch3-04) 는 모두 이 기본 quantization 함수 위에 builds. Calibration · granularity 의 결정이 acc-speed Pareto 의 시작점이고, **scale 결정의 단일 잘못이 layer 전체 정확도를 망가뜨릴 수 있습니다**.

---

## 📐 수학적 선행 조건

- 정보 이론 (KL divergence)
- 확률 분포의 quantile, percentile
- (선택) Information Theory Deep Dive

---

## 📖 직관적 이해

### Quantization = "연속 → 이산"

```
연속 weight ──────────────────────►
              ▲   ▲   ▲   ▲   ▲
              │   │   │   │   │  ← INT8: 256 levels
              │   │   │   │   │
              ↓   ↓   ↓   ↓   ↓
이산 (codebook):  q_1  q_2  q_3 ... q_K
```

Scale $s$: 한 level 간 실제 distance. Zero-point $z$: 0 이 어느 integer 에 매핑되는지.

### Symmetric vs Asymmetric

```
Symmetric (z=0):  [-127, ..., -1, 0, 1, ..., 127]    ← 0 이 정확히 0
                  weight 분포가 0 중심 (Gaussian) 일 때 자연

Asymmetric:      [-128, ..., 127]    ← 0 이 어느 integer 에도
                 ReLU 출력 ([0, +∞)) 같은 one-sided 분포에 적합
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Uniform Quantizer

$$
\boxed{x_q = \mathrm{clip}(\mathrm{round}(x/s) + z,\, q_{\min},\, q_{\max})}
$$

INT8 symmetric: $q_{\min} = -128, q_{\max} = 127, z = 0, s = \max|x|/127$.
INT8 asymmetric: $q_{\min} = 0, q_{\max} = 255, s, z$ 는 calibration 에 의해.

**Dequantization**: $\hat{x} = (x_q - z) \cdot s$. 일반적으로 $\hat{x} \neq x$ (rounding error).

### 정의 1.2 — Calibration Methods

**Absolute-max**: $s = \max(|x|) / q_{\max}$. 단순, outlier 에 민감.

**Percentile (e.g., 99.9%)**: $s = \mathrm{percentile}(|x|, 99.9) / q_{\max}$. Outlier 보호.

**KL divergence minimization** (Jacob 2018 / Migacz 2017):
$$
s^* = \arg\min_s D_{\mathrm{KL}}(P_{\text{orig}} \| P_{\text{quant}}(s))
$$

원 분포와 quantized 분포의 정보 손실 minimum.

### 정의 1.3 — Granularity

**Per-tensor**: 전체 matrix $W$ 에 single $(s, z)$. 가장 거친.
**Per-channel**: $W$ 의 output dimension 별 $(s_i, z_i)$. 채널 간 magnitude 차이 보정.
**Per-group**: matrix 의 block 단위 (e.g., 128 elements per group). GPTQ 의 표준.

### 정의 1.4 — Bit-width 와 Level 수

INT-$b$: $2^b$ levels. $q_{\min} = -2^{b-1}, q_{\max} = 2^{b-1} - 1$ (symmetric signed).

| Bits | Levels | 표현 범위 |
|------|--------|----------|
| 8 | 256 | [-128, 127] |
| 4 | 16 | [-8, 7] |
| 3 | 8 | [-4, 3] |
| 2 | 4 | [-2, 1] |
| 1.58 (BitNet) | 3 | {-1, 0, +1} |

---

## 🔬 정리와 증명

### 정리 1.1 — Quantization Error 의 Variance Bound

$x \sim \mathrm{Uniform}([-s/2, s/2])$ 가정 시 (noise 의 worst case):
$$
\mathrm{Var}(\mathrm{round}(x/s) \cdot s - x) = \frac{s^2}{12}
$$

(uniform noise on $[-s/2, s/2]$). 이는 **rounding error 가 $s$ 에 linear** — scale 키우면 정확도 떨어짐.

### 정리 1.2 — Symmetric vs Asymmetric 의 Storage

같은 bit-width 에서:
- Symmetric: $z = 0$ 으로 fixed, scale 만 저장 → 1 FP per tensor
- Asymmetric: $z$ 도 저장 → 1 FP + 1 int

거의 무시 가능 (matrix 크기 대비). 그러나 **asymmetric 은 dequant 가 1 op 더** (subtraction).

### 정리 1.3 — Per-Channel 의 정확도 우위

Channel 간 weight magnitude 차이가 큰 경우 per-tensor 는 dynamic range 낭비. Per-channel 은 각 channel 의 max 에 fit:
$$
\text{Quant error}_{\text{per-channel}} \leq \text{Quant error}_{\text{per-tensor}}
$$

특히 BatchNorm 후의 channel 간 scale 차이가 큰 CNN 에서 결정적.

### 정리 1.4 — KL Calibration 의 Optimal s

KL divergence minimize 는 quantized distribution 이 원 분포를 가장 잘 보존. 실전 algorithm:
1. 원 weight/activation 의 histogram (e.g., 2048 bins)
2. 다양한 $s$ 값 (e.g., 99% to 100% of |max|) 에 대해 quantize
3. 각 $s$ 의 KL divergence 계산
4. minimum 선택

TensorRT 의 calibration 표준.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Basic Uniform Quantizer

```python
import torch

def quantize_symmetric(x, n_bits=8):
    qmax = 2**(n_bits-1) - 1
    s = x.abs().max() / qmax
    xq = torch.clamp((x / s).round(), -qmax-1, qmax)
    return xq.to(torch.int8 if n_bits == 8 else torch.int32), s

def dequantize_symmetric(xq, s):
    return xq.float() * s

x = torch.randn(1024)
xq, s = quantize_symmetric(x, n_bits=8)
xhat = dequantize_symmetric(xq, s)
print(f"Original: {x.abs().mean():.4f}, Quant error: {(x - xhat).abs().mean():.4f}")
print(f"SNR: {20*torch.log10(x.norm()/(x-xhat).norm()):.2f} dB")
```

### 실험 2 — Asymmetric Quantization

```python
def quantize_asymmetric(x, n_bits=8):
    qmin, qmax = 0, 2**n_bits - 1
    s = (x.max() - x.min()) / (qmax - qmin)
    z = qmin - (x.min() / s).round()
    xq = torch.clamp((x / s + z).round(), qmin, qmax).to(torch.uint8)
    return xq, s, z

def dequantize_asymmetric(xq, s, z):
    return (xq.float() - z) * s

# ReLU output 같은 one-sided 분포에 적합
x_relu = torch.relu(torch.randn(1024))
xq, s, z = quantize_asymmetric(x_relu)
print(f"z = {z.item()}, range fully utilized vs symmetric (would waste neg side)")
```

### 실험 3 — Per-Channel Quantization

```python
def per_channel_quantize(W, n_bits=8, dim=0):
    """W: (C_out, C_in) — channel = dim 0"""
    qmax = 2**(n_bits-1) - 1
    s = W.abs().amax(dim=tuple(d for d in range(W.dim()) if d != dim), keepdim=True) / qmax
    Wq = torch.clamp((W / s).round(), -qmax-1, qmax).to(torch.int8)
    return Wq, s

def per_channel_dequant(Wq, s):
    return Wq.float() * s

W = torch.randn(64, 1024) * torch.linspace(0.1, 10, 64).unsqueeze(1)  # 채널 별 다른 scale
Wq_pt, s_pt = quantize_symmetric(W)
Wq_pc, s_pc = per_channel_quantize(W, dim=0)
err_pt = (W - dequantize_symmetric(Wq_pt, s_pt)).abs().mean()
err_pc = (W - per_channel_dequant(Wq_pc, s_pc)).abs().mean()
print(f"Per-tensor err: {err_pt:.4f}, Per-channel err: {err_pc:.4f}")
# Per-channel 가 훨씬 작음 (채널 간 scale 차이 보정)
```

### 실험 4 — KL Divergence Calibration

```python
import numpy as np

def kl_calibrate(x, n_bits=8, n_bins=2048):
    """원 분포 vs quantized 분포의 KL 최소화하는 s"""
    qmax = 2**(n_bits-1) - 1
    abs_max = x.abs().max().item()
    hist_orig, _ = np.histogram(x.flatten().numpy(), bins=n_bins, range=(-abs_max, abs_max))
    hist_orig = hist_orig + 1e-10  # avoid log(0)
    p_orig = hist_orig / hist_orig.sum()

    best_kl, best_s = float('inf'), None
    for percentile in [99.0, 99.5, 99.9, 99.99, 100.0]:
        s = np.percentile(np.abs(x.numpy()), percentile) / qmax
        xq = np.clip(np.round(x.numpy() / s), -qmax-1, qmax) * s
        hist_q, _ = np.histogram(xq, bins=n_bins, range=(-abs_max, abs_max))
        hist_q = hist_q + 1e-10
        p_q = hist_q / hist_q.sum()
        kl = (p_orig * np.log(p_orig / p_q)).sum()
        if kl < best_kl: best_kl, best_s = kl, s
    return best_s, best_kl
```

---

## 🔗 실전 활용

| Granularity | 사용 |
|------------|------|
| Per-tensor | INT8 inference 의 simplest, edge device |
| Per-channel | CNN weight (BatchNorm 후 channel scale 차이) |
| Per-group (128) | LLM weight (GPTQ 의 표준) |
| Per-row | Transformer 의 attention QKV |
| Activation per-token | dynamic activation (LLM inference) |

---

## ⚖️ 가정과 한계

- Uniform quantizer 가정 — non-uniform (NF4, log) 은 distribution-aware (Ch3-06).
- Calibration set 의 representativeness — OOD 에서 큰 acc drop 가능.
- Outlier 처리 — single outlier 가 scale 을 좌우하면 dynamic range 낭비.
- Per-channel 의 storage overhead — 작은 layer 에서는 metadata 가 무시 못할 비중.

---

## 📌 핵심 정리

$$
\boxed{x_q = \mathrm{clip}(\mathrm{round}(x/s) + z,\, q_{\min},\, q_{\max})}
$$

| 결정 | 옵션 |
|------|------|
| Symmetric vs Asymmetric | weight (S), activation (A) |
| Granularity | per-tensor → per-channel → per-group |
| Calibration | abs-max · percentile · **KL min** |
| Bits | 8 (safe) → 4 (LLM) → 1.58 (BitNet) |

> **핵심**: Quantization 의 acc 는 **scale 결정의 함수** — 이후 모든 챕터의 출발점.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $x \in [-2.5, 3.0]$ 의 INT8 asymmetric quantization 의 $s, z$?

<details>
<summary>해설</summary>

$qmin=0, qmax=255$. $s = (3.0 - (-2.5)) / 255 = 0.0216$. $z = 0 - (-2.5 / 0.0216).round() = 116$. Verify: $x = -2.5$ → $xq = (-2.5/0.0216 + 116).round() = (-115.7 + 116).round() = 0$. $x = 3.0$ → $xq = (138.9 + 116).round() = 255$.
</details>

**문제 2 (심화)**: KL calibration 이 absolute-max 보다 일반적으로 우월한 이유와 예외 케이스?

<details>
<summary>해설</summary>

**우월**: long-tail outlier 가 있을 때 abs-max 는 dynamic range 의 99.9% 가 매우 작은 영역 → effective levels 적음. KL 은 outlier clip 으로 main mass 의 정밀도 ↑. **예외**: 진짜 critical 한 outlier (e.g., attention score 의 큰 값) 를 clip 하면 그 자체가 정보 손실. 이때 abs-max + larger bit-width 가 안전. SmoothQuant (Ch3-05) 의 outlier transfer 가 대안.
</details>

**문제 3 (논문 비평)**: "INT8 quantization 은 거의 lossless" 라는 주장의 한계 조건?

<details>
<summary>해설</summary>

(1) **Calibration 이 완벽** — KL min, sufficient samples, in-distribution. (2) **Per-channel weight + per-token activation** — granularity 충분히 fine. (3) **Symmetric distribution** — Gaussian-like. (4) **No catastrophic outlier** — LLM 의 일부 channel 이 1000× 큰 magnitude 시 INT8 도 collapse. SmoothQuant/AWQ 의 동기. → "lossless" 는 task + model 별로 검증 필요.
</details>

---

<div align="center">

[◀ 이전 (Ch2-06. Structured N:M Sparsity)](../ch2-pruning/06-structured-nm-sparsity.md) · [📚 README](../README.md) · [다음 ▶ (02. Post-Training Quantization)](./02-post-training-quantization.md)

</div>
