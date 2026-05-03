# 02. Post-Training Quantization (PTQ)

## 🎯 핵심 질문

- PTQ 의 calibration 절차는 어떻게 작동하는가 — unlabeled small set 으로 어떻게 $s, z$ 결정?
- Static (activation 분포 고정) vs dynamic (runtime 측정) PTQ 의 trade-off 는?
- 4-bit 이하 PTQ 에서 왜 정확도 drop 이 가속되는가 — layer-wise error 누적?
- Cross-Layer Equalization (Nagel 2019) 이 어떻게 channel scale 균형을 통해 PTQ 정확도를 개선하는가?

---

## 🔍 왜 PTQ 가 가장 널리 쓰이는 quantization 방식인가

QAT (Ch3-03) 의 fine-tuning 비용 없이, PTQ 는 작은 calibration set 만으로 INT8 deploy 가능합니다. 단점은 4-bit 이하에서 정확도 drop. PTQ 의 핵심 절차와 한계를 이 문서에서 정리합니다.

---

## 📐 수학적 선행 조건

- Quantization 기본 (Ch3-01)
- (선택) Optimal Brain Surgeon (Ch2-02) — error 누적의 직관

---

## 📖 직관적 이해

### PTQ 의 흐름

```
Pre-trained model W (FP32)
         ↓ calibration set (~100-1000 samples)
Activation 분포 통계 측정 → activation s, z
Weight 분포 통계 측정    → weight s, z (필요 시)
         ↓
Quantized model (INT8) → deploy
```

학습 없음. 단순함이 PTQ 의 장점.

### Static vs Dynamic Activation Quantization

```
Static:  calibration set 으로 한번 결정 → runtime 고정
         ✓ 빠름 (recompute 없음)
         ✗ 분포 shift 시 정확도 ↓

Dynamic: 매 inference 의 activation 에서 직접 s 계산
         ✓ 분포 변화 적응
         ✗ 느림 (매번 max/percentile 계산)
         → LLM inference 에서 흔히 쓰임 (per-token activation)
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — PTQ Procedure

```
1. Load pre-trained FP32 model
2. Collect calibration data D_cal (수백 ~ 수천 sample, unlabeled OK)
3. For each layer:
     - Collect activation/weight statistics on D_cal
     - Compute (s, z) per granularity (per-tensor / per-channel)
4. Replace ops with quantized counterparts
5. Save model (INT8 weights + scale tables)
```

### 정의 2.2 — Calibration Statistics

각 tensor $T$ 에 대해 수집:
- $T_{\min}, T_{\max}$ (over $D_{\text{cal}}$)
- Histogram (KL calibration 용)
- Percentile (99.0, 99.9, 99.99)

### 정의 2.3 — Cross-Layer Equalization (CLE)

연속 layer $W_1, W_2$ ($W_1$ 의 output channel = $W_2$ 의 input channel) 에서:
$$
W_1 \cdot \mathrm{diag}(s)^{-1}, \quad \mathrm{diag}(s) \cdot W_2
$$

원 출력 동일 ($W_2 W_1 x = (\mathrm{diag}(s) W_2)(W_1 \mathrm{diag}(s)^{-1}) x$).
$s_i = \sqrt{r_1^{(i)} \cdot r_2^{(i)}}$, $r_k^{(i)}$ = $W_k$ 의 channel $i$ 의 magnitude scale.

→ 두 layer 의 channel magnitude **균형** → per-tensor quantization 시 dynamic range 활용도 ↑.

### 정의 2.4 — Bias Correction

Quantization 의 systematic bias (e.g., signed asymmetric distribution 의 round bias):
$$
b_{\text{corr}} = \mathbb{E}[\text{quant}(x) - x]
$$
다음 layer 의 bias 에 더해 보상.

---

## 🔬 정리와 증명

### 정리 2.1 — PTQ Layer-Wise Error 누적

각 layer $\ell$ 의 quantization error $\epsilon_\ell$. Forward pass 의 total error:
$$
\|\Delta y\| \leq \sum_\ell \prod_{k > \ell} \|W_k\|_{\text{op}} \cdot \|\epsilon_\ell\|
$$

Deeper network 일수록 압축률 같아도 error 누적 ↑.

### 정리 2.2 — CLE 의 Channel Balance

CLE 후 두 연속 layer 의 channel-wise magnitude:
$$
\sqrt{r_1^{(i)} \cdot r_2^{(i)}} \quad (\text{geometric mean})
$$

→ channel 간 dynamic range 차이 감소 → per-tensor quantization 효율 ↑.

**증명**: $r_1^{(i)\, \text{new}} = r_1^{(i)} / s^{(i)} = \sqrt{r_1^{(i)} / r_2^{(i)}}$, 비슷하게 $r_2^{(i)\, \text{new}} = \sqrt{r_2^{(i)} / r_1^{(i)}}$. 두 layer 모두 같은 channel ratio 가짐 $\square$.

### 정리 2.3 — Static vs Dynamic Activation 의 정확도

Distribution shift 가 작은 일반 task 에서 정적 PTQ 가 inference 빠름. LLM 의 long context 같은 dynamic distribution 에서는 dynamic 이 우월.

### 정리 2.4 — 4-bit PTQ 의 한계

4-bit 의 16 levels 만으로는 long-tail 분포의 정보 보존 어려움. GPTQ (Ch3-04) 의 column-wise error compensation 이 해결책 — naive PTQ 보다 dramatic improvement.

---

## 💻 PyTorch 구현 검증

### 실험 1 — 단순 PTQ (per-tensor)

```python
import torch
import torch.nn as nn

class QuantLinear(nn.Module):
    def __init__(self, lin):
        super().__init__()
        # Quantize weight (per-tensor symmetric INT8)
        W = lin.weight.data
        self.scale_w = W.abs().max() / 127
        self.W_q = torch.clamp((W / self.scale_w).round(), -128, 127).to(torch.int8)
        self.bias = lin.bias
        self.scale_a = None  # to be set by calibration

    def forward(self, x):
        if self.scale_a is None:  # dynamic
            self.scale_a = x.abs().max() / 127
        x_q = torch.clamp((x / self.scale_a).round(), -128, 127)
        # INT8 GEMM (실제는 cuBLASLt int8 path)
        out_q = (x_q.float() @ self.W_q.float().T) * (self.scale_a * self.scale_w)
        return out_q + self.bias if self.bias is not None else out_q

def calibrate_static(model, cal_loader):
    model.eval()
    with torch.no_grad():
        for x, _ in cal_loader:
            model(x)   # activation scale 자동 갱신 (위 forward 의 dynamic 코드)
```

### 실험 2 — Cross-Layer Equalization

```python
def cle(W1, W2):
    """Connected layers W1 (out: C) and W2 (in: C) — channel C 균형"""
    r1 = W1.abs().amax(dim=tuple(range(1, W1.dim())))   # per-output-channel max
    r2 = W2.abs().amax(dim=tuple(range(2, W2.dim())) + (0,))   # per-input-channel max
    s = torch.sqrt(r1 / (r2 + 1e-8))   # equalization factor
    s = s.clamp(min=1e-3, max=1e3)
    W1_new = W1 / s.view(-1, *[1]*(W1.dim()-1))
    W2_new = W2 * s.view(1, -1, *[1]*(W2.dim()-2))
    return W1_new, W2_new

# 사용 예: ResNet 의 conv→conv pair
W1, W2 = model.layer1.conv1.weight.data, model.layer1.conv2.weight.data
W1_eq, W2_eq = cle(W1, W2)
model.layer1.conv1.weight.data = W1_eq
model.layer1.conv2.weight.data = W2_eq
```

### 실험 3 — KL Calibration (Activation)

```python
import numpy as np

def kl_calibrate_activation(activations, n_bits=8, n_bins=2048):
    qmax = 2**(n_bits-1) - 1
    abs_max = activations.abs().max().item()
    hist, edges = np.histogram(activations.numpy(), bins=n_bins, range=(-abs_max, abs_max))
    hist = hist + 1e-10; p_orig = hist / hist.sum()
    best_kl, best_s = float('inf'), None
    for tail in [0.001, 0.01, 0.05, 0.1]:
        s = np.percentile(np.abs(activations), 100*(1-tail)) / qmax
        a_q = np.clip(np.round(activations.numpy()/s), -qmax-1, qmax) * s
        h2, _ = np.histogram(a_q, bins=n_bins, range=(-abs_max, abs_max))
        h2 = h2 + 1e-10; p_q = h2 / h2.sum()
        kl = (p_orig * np.log(p_orig/p_q)).sum()
        if kl < best_kl: best_kl, best_s = kl, s
    return best_s
```

### 실험 4 — Bias Correction

```python
def bias_correction(layer, calib_data):
    """Quantization 후 bias drift 보상"""
    with torch.no_grad():
        out_orig = layer(calib_data)
        layer.weight.data = quantize_dequantize(layer.weight.data)  # in-place
        out_q = layer(calib_data)
        bias_shift = (out_orig - out_q).mean(dim=0)
        if layer.bias is not None:
            layer.bias.data = layer.bias.data + bias_shift
        else:
            layer.bias = nn.Parameter(bias_shift)
```

---

## 🔗 실전 활용

| 시나리오 | PTQ 추천 |
|---------|---------|
| Mobile (TFLite) | Static + per-channel + bias correction |
| Server (TensorRT) | KL calibration + per-channel |
| LLM weight | GPTQ/AWQ (PTQ 의 발전형) |
| LLM activation | Dynamic (per-token) |
| Quick prototype | Per-tensor symmetric |

---

## ⚖️ 가정과 한계

- Calibration set 의 representativeness — OOD 에서 큰 drop.
- Layer-wise error 누적 — naive layer-by-layer 는 deep model 에서 위험.
- Per-tensor activation 은 outlier (LLM) 에 치명적.
- 4-bit 이하 단순 PTQ 의 acc drop — GPTQ 같은 advanced method 필요.

---

## 📌 핵심 정리

| 결정 | 옵션 |
|------|------|
| Calibration | abs-max · percentile · **KL min** |
| Granularity | per-tensor (단순) → per-channel (CNN) → per-group (LLM) |
| Activation | static (빠름) · dynamic (정확) |
| Pre-process | CLE · Bias Correction |
| Bit | 8 (safe) → 4 (advanced PTQ 필요) |

> **핵심**: PTQ 는 fine-tune 없이 INT8 까지는 안전. 4-bit 는 GPTQ/AWQ 같은 layer-wise correction 필수.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 100 sample calibration set 으로 LLM activation 의 percentile 99.9 를 측정. Sample 충분?

<details>
<summary>해설</summary>

100 sample × seq_len 2048 → 200K activation values. 99.9 percentile 의 noise: 약 200 worst values 만 — 충분한 추정. 단 outlier channel 의 sparse activation 은 sample 별 분산 큼 → 1000 sample 이 안전.
</details>

**문제 2 (심화)**: Static PTQ 가 LLM inference 에서 큰 acc drop 을 내는 이유?

<details>
<summary>해설</summary>

LLM activation 의 분포가 (a) sequence length 에 따라 변화 (long context 에서 magnitude ↑), (b) prompt 종류에 따라 dynamic range 변화, (c) outlier channel 이 일부 layer 에 집중 (Dettmers 2022 의 "outlier feature"). Static 은 calibration 시점의 평균만 잡음 → outlier 가 큰 sample 에서 saturation. → Dynamic + per-token + outlier handling (SmoothQuant, AWQ) 필요.
</details>

**문제 3 (논문 비평)**: "PTQ 가 lossless" 라는 주장의 검증 protocol?

<details>
<summary>해설</summary>

(1) Multiple task — single benchmark 만으로는 한계. (2) **In + OOD distribution** — calibration 외 분포에서도 측정. (3) Long-context 또는 sequence length 변화 — LLM 에서 결정적. (4) **Per-class / per-cluster acc** — 평균 acc 동등도 minority sample 에서 큰 차이. (5) **End-to-end production traffic** — A/B test 가 ground truth.
</details>

---

<div align="center">

[◀ 이전 (01. Quantization 기본 수학)](./01-quantization-basics.md) · [📚 README](../README.md) · [다음 ▶ (03. QAT 와 STE)](./03-qat-ste.md)

</div>
