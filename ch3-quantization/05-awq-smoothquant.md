# 05. AWQ 와 SmoothQuant — Activation 처리의 두 방향

## 🎯 핵심 질문

- LLM 의 일부 channel 이 1000× 큰 activation magnitude 를 갖는 "outlier feature" (Dettmers 2022) 가 왜 quantization 의 결정적 장애인가?
- AWQ (Lin 2023) 의 equivalent transform $W' = W \mathrm{diag}(s)^{-1}, X' = \mathrm{diag}(s) X$ 가 어떻게 weight 분포를 outlier 친화적으로 만드는가?
- SmoothQuant (Xiao 2023) 가 activation outlier 를 weight 로 transfer 하여 W8A8 enable 하는 메커니즘은?
- AWQ 와 SmoothQuant 의 trade-off 는 — 같은 equivalent transform 인데 왜 다른 방향?

---

## 🔍 왜 Activation Outlier 가 LLM Quantization 의 결정적 문제인가

LLM (GPT, LLaMA) 의 forward pass 분석에서 발견된 사실: 일부 hidden dimension 의 activation magnitude 가 다른 dimension 의 100-1000× 큼. 이는 **per-tensor activation quantization 을 부수는** 원인.

이 문서는 두 해결책 — AWQ (weight 보호) 와 SmoothQuant (outlier transfer) — 를 정리합니다.

---

## 📐 수학적 선행 조건

- Quantization 기본 (Ch3-01), PTQ (Ch3-02)
- 선형 대수: equivalent transform of GEMM
- (선택) GPTQ (Ch3-04) — weight quantization 의 baseline

---

## 📖 직관적 이해

### LLM Outlier 현상

```
Activation magnitude per channel (LLaMA layer):
   |  ▁▁▁▁▁██▁▁▁██▁▁▁▁▁▁▁▁▁██▁▁▁▁▁▁▁▁▁▁▁
   |  ▁▁▁▁▁██▁▁▁██▁▁▁▁▁▁▁▁▁██▁▁▁▁▁▁▁▁▁▁▁
   |  ▁▁▁▁▁██▁▁▁██▁▁▁▁▁▁▁▁▁██▁▁▁▁▁▁▁▁▁▁▁
   └─────────────────────────────────────────► channel index
       outlier channels: ~1% of channels
       magnitude: 100-1000× of others
```

Per-tensor activation scale = max → outlier 가 결정 → 다른 99% channel 의 effective bits ≈ 1.

### AWQ 의 직관

```
Original:  Y = W X
           ↓ outlier 보호
Equivalent: Y = W diag(s)^{-1} · diag(s) X
                 ↑                ↑
            weight 가 큼         activation 작음
            (FP16 OK)            (quantize 안전)
```

### SmoothQuant 의 직관

```
Original:  Y = W X
           ↓ outlier 를 weight 쪽으로
Equivalent: Y = (W diag(s)) (diag(s)^{-1} X)
                  ↑              ↑
             weight magnitude ↑   activation magnitude ↓
             (W8 OK with care)    (A8 안전)
```

**중요**: 두 기법 같은 equivalent transform 이지만 $s$ 의 결정 기준이 반대.

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Equivalent Transform

Diagonal matrix $S = \mathrm{diag}(s_1, \ldots, s_d)$ ($s_i > 0$). $Y = W X$ ↔ $Y = (W S^{-1})(S X)$. Output 동일.

### 정의 5.2 — AWQ Scaling

**Activation-aware**: outlier channel $i$ 의 큰 $|x_i|$ 에 대해 큰 $s_i$ → activation $s_i x_i$ 도 크지만 그 channel 의 weight $w_i / s_i$ 는 작아져 quantization 시 보호.

**Search**: $s$ 를 grid search 또는 optimize $\min_s \|Q(W S^{-1}) (S X) - W X\|^2$.

**Weight-only quantization**: AWQ 는 보통 weight 만 quantize, activation 은 FP16 유지.

### 정의 5.3 — SmoothQuant Scaling

**W8A8** (weight INT8 + activation INT8) 을 위해:
$$
s_i = \max(|X_i|)^\alpha / \max(|W_i|)^{1-\alpha}
$$
$\alpha \in [0, 1]$, 보통 0.5 (square-root smoothing). 의미: outlier $|X_i|$ 를 weight 쪽으로 "transfer" — activation 은 smooth, weight 는 약간 더 spiky.

### 정의 5.4 — Salient Channel

AWQ 의 "salient" : activation magnitude 가 큰 channel — quantize 시 보호 대상. 일반적으로 hidden dim 의 1% 정도.

---

## 🔬 정리와 증명

### 정리 5.1 — Equivalent Transform 의 정확성

$Y = W X = (W S^{-1})(S X)$ — 모든 $S$ invertible 에 대해 정확. Quantization 후 $\hat{W}_S \cdot X_S \neq W X$ 이지만, 적절한 $S$ 로 quantization error 최소화 가능 $\square$.

### 정리 5.2 — AWQ 의 Salient Channel Protection

Channel $i$ 가 outlier ($|x_i| \gg \text{others}$) 시 $s_i \gg 1$ 선택. 그 channel 의 weight $w_i / s_i \ll w_i$ → quantization grid 에서 더 작은 영역만 차지 → 다른 channel 의 grid 에 영향 적음.

### 정리 5.3 — SmoothQuant 의 W/A Magnitude 균형

$\alpha = 0.5$ 시 $s_i = \sqrt{\max|X_i|/\max|W_i|}$. 변환 후:
- $\max|W'_i| = \max|W_i| \cdot s_i = \sqrt{\max|W_i| \cdot \max|X_i|}$
- $\max|X'_i| = \max|X_i| / s_i = \sqrt{\max|X_i| \cdot \max|W_i|}$ (동일)

→ weight 와 activation 의 channel-wise magnitude 가 같아짐 (geometric mean) → 둘 다 quantize 친화 $\square$.

### 정리 5.4 — AWQ vs SmoothQuant 의 적용 영역

| 측면 | AWQ | SmoothQuant |
|------|-----|------------|
| 양자화 대상 | weight only (W4A16) | W8A8 (둘 다) |
| Activation 처리 | FP16 유지 | INT8 |
| 속도 이득 | weight bandwidth | weight + activation |
| 정확도 (LLM) | INT4 friendly | INT8 friendly |

→ INT4 weight LLM serving (vLLM/TensorRT-LLM) 은 AWQ, INT8 throughput 최적화는 SmoothQuant.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Outlier Detection

```python
import torch

def detect_outlier_channels(activations, threshold_ratio=10.0):
    """activations: (N, D), N = sample, D = hidden"""
    per_channel_max = activations.abs().amax(dim=0)   # (D,)
    median = per_channel_max.median()
    outlier_mask = per_channel_max > threshold_ratio * median
    return outlier_mask, per_channel_max
```

### 실험 2 — AWQ Scaling Search

```python
def awq_search(W, X, n_bits=4, n_grid=20):
    """
    W: (out, in), X: (in, n_samples) calibration
    s를 grid search — minimize quantization error of W S^-1 on S X
    """
    s_max = X.abs().amax(dim=1)   # (in,)
    qmax = 2**(n_bits-1) - 1
    best_loss = float('inf'); best_s = None

    for grid in torch.linspace(0.1, 2.0, n_grid):
        s = s_max ** grid   # (in,)
        s = s / s.mean()    # normalize
        s = s.clamp(min=1e-3)
        W_scaled = W / s.view(1, -1)
        X_scaled = X * s.view(-1, 1)
        # Quantize W_scaled
        scale_w = W_scaled.abs().max() / qmax
        W_q = (W_scaled / scale_w).round().clamp(-qmax-1, qmax) * scale_w
        # Reconstruction error
        loss = ((W @ X) - (W_q * s.view(1, -1) @ X)).norm()  # original output 과 비교
        # 위 식의 의도: equivalent transform 이지만 quant error 다름
        if loss < best_loss: best_loss, best_s = loss, s
    return best_s
```

### 실험 3 — SmoothQuant Scaling

```python
def smoothquant_scale(W, X, alpha=0.5):
    """W: (out, in), X: (in, N) — channel별 outlier transfer"""
    act_max = X.abs().amax(dim=1)            # (in,) per-channel max activation
    weight_max = W.abs().amax(dim=0)         # (in,) per-input-channel max weight
    s = (act_max ** alpha) / (weight_max ** (1 - alpha) + 1e-5)
    s = s.clamp(min=1e-3)
    return s

# Apply
s = smoothquant_scale(W, X)
W_smoothed = W * s.view(1, -1)              # weight 흡수
X_smoothed = X / s.view(-1, 1)              # activation 감소
# Now quantize W_smoothed (W8) and X_smoothed (A8) safely
```

### 실험 4 — AWQ vs SmoothQuant Acc 비교 (시뮬레이션)

```python
def quantize_pseudo(x, n_bits=8):
    qmax = 2**(n_bits-1) - 1
    s = x.abs().max() / qmax
    return (x/s).round().clamp(-qmax-1, qmax) * s

def naive_w8a8_acc(W, X, target):
    Wq = quantize_pseudo(W, 8); Xq = quantize_pseudo(X, 8)
    return (Wq @ Xq - target).norm()

def smoothquant_w8a8_acc(W, X, target, alpha=0.5):
    s = smoothquant_scale(W, X, alpha)
    Wq = quantize_pseudo(W * s, 8); Xq = quantize_pseudo(X / s.view(-1,1), 8)
    return (Wq @ Xq - target).norm()

# LLM-like: 일부 channel 에 outlier 주입
W = torch.randn(2048, 4096); X = torch.randn(4096, 512)
X[:50] *= 50.0   # 50 outlier channels
target = W @ X
print("Naive W8A8:", naive_w8a8_acc(W, X, target))
print("SmoothQuant W8A8:", smoothquant_w8a8_acc(W, X, target))
# SmoothQuant 가 dramatic 우위
```

---

## 🔗 실전 활용

| 시나리오 | 추천 |
|---------|------|
| LLM weight INT4 + activation FP16 | AWQ (TensorRT-LLM, vLLM) |
| LLM W8A8 throughput | SmoothQuant |
| Vision INT8 | 일반 PTQ (outlier 적음) |
| Mixed precision (W4A8) | AWQ + per-token activation |
| Custom hardware | SmoothQuant + AWQ 결합 |

---

## ⚖️ 가정과 한계

- $s$ 결정의 sensitivity — alpha, search grid 의 미세 차이가 acc 에 큼.
- AWQ 의 weight-only — activation 은 여전히 FP16, A8 throughput 못 얻음.
- SmoothQuant 의 W magnitude 증가 — INT8 weight 의 dynamic range 부족 가능.
- Calibration set 의 outlier representativeness — 학습 시 못 본 prompt 의 outlier 패턴.
- Layer 별로 $s$ 가 달라야 함 (channel pattern 다름).

---

## 📌 핵심 정리

$$
\boxed{Y = (W S^{-1})(S X), \quad \text{AWQ: } S \text{ to protect outlier weight, SmoothQuant: } S \text{ to balance W/A}}
$$

| 기법 | 양자화 대상 | $s$ 결정 |
|------|----------|---------|
| AWQ | W4 only | activation outlier scale로 |
| SmoothQuant | W8A8 | $\sqrt{|X|/|W|}$ geometric mean |
| Combined | W4A8 | 두 단계 적용 가능 |

> **핵심**: Equivalent transform 의 $S$ 선택이 quantization budget 분배를 결정.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: SmoothQuant 의 $\alpha = 0$ 과 $\alpha = 1$ 의 의미?

<details>
<summary>해설</summary>

$\alpha = 0$: $s = 1/|W|$ — weight 전체 normalize, activation 은 그대로. $\alpha = 1$: $s = |X|$ — activation outlier 그대로 weight 로 transfer. $\alpha = 0.5$ (geometric mean): 균형. Xiao 2023 의 실증으로는 0.5-0.85 가 task 별 최적.
</details>

**문제 2 (심화)**: AWQ + GPTQ 결합 시 적용 순서가 중요한 이유?

<details>
<summary>해설</summary>

(1) **AWQ 먼저**: equivalent transform 으로 $W'$ 생성 → 이 $W'$ 를 GPTQ 가 column-wise quantize. $W'$ 의 분포가 outlier-balanced 이므로 GPTQ 의 LS objective 가 더 정확. (2) **GPTQ 먼저**: $\hat{W}$ 가 결정된 후 AWQ 의 transform 은 무의미 (이미 quantized). → AWQ → GPTQ 순서. 일부 stack (TensorRT-LLM) 이 이 조합 자동.
</details>

**문제 3 (논문 비평)**: SmoothQuant 가 모든 LLM layer 에 동일하게 적용되지 않는 이유?

<details>
<summary>해설</summary>

(1) **Layer 의 outlier pattern 이 다름** — embedding 의 outlier vs FFN 의 outlier 가 다른 channel. (2) **Attention 의 QKV 와 output projection 의 dynamic range 차이**. (3) **Layer normalization 후의 activation 분포** — pre-LN vs post-LN architecture 차이. → Per-layer $\alpha$ tuning 또는 hierarchical (block 별 다른 $s$) 필요. SmoothQuant 의 follow-up (OmniQuant, Shao 2023) 이 layer-aware optimization.
</details>

---

<div align="center">

[◀ 이전 (04. GPTQ)](./04-gptq.md) · [📚 README](../README.md) · [다음 ▶ (06. Low-Bit Formats)](./06-low-bit-formats.md)

</div>
