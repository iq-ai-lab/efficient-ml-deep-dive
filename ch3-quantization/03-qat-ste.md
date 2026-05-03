# 03. Quantization-Aware Training (QAT) 와 Straight-Through Estimator

## 🎯 핵심 질문

- Round 함수의 derivative 가 거의 어디서나 0 인데 어떻게 quantized weight 가 학습 가능한가?
- Bengio 2013 의 Straight-Through Estimator (STE) 가 정확히 무엇이며 왜 정당한 근사인가?
- $\nabla_w \approx \mathrm{stop\text{-}grad}(\mathrm{round}(w)) + w - \mathrm{stop\text{-}grad}(w)$ 의 PyTorch 등가 구현은?
- QAT 와 PTQ 의 정확도 차이가 4-bit 이하에서 왜 dramatic 해지는가?

---

## 🔍 왜 STE 가 모든 학습형 quantization 의 토대인가

QAT 는 forward 에서 quantize, backward 에서 gradient 통과를 가능하게 합니다. STE 가 이를 정당화 — Jacob 2018 의 INT8 inference 표준이 STE 위에서 작동하고, BitNet (Ch3-06) 의 1.58-bit 학습도 STE 의 변형입니다.

---

## 📐 수학적 선행 조건

- 미분: round 의 piecewise constant 성질
- Backpropagation, autograd
- (선택) Bengio 2013 의 stochastic neuron

---

## 📖 직관적 이해

### Round 의 미분 문제

```
y = round(x)
            ▲
   y = 1    │   ┌─────
            │   │
   y = 0    │ ──┘
            │
            └─────────► x
            -0.5  0.5
            
  derivative: 0 어디서나 (또는 +∞ at jumps)
  → vanilla backprop 으로는 학습 불가
```

### STE 의 트릭

```
Forward:   y = round(x)        # exact quantization
Backward:  dy/dx ≈ 1            # identity approximation
                              ↑
                         "마치 round 가 identity 인 것처럼"
```

이는 incorrect derivative 지만 **practical 하게 잘 작동**.

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Straight-Through Estimator (Bengio 2013)

Forward $y = q(x)$ (non-differentiable), backward:
$$
\nabla_x y \approx I \quad \text{(identity gradient)}
$$

PyTorch 의 형식:
$$
y = \mathrm{stop\text{-}grad}(q(x)) + x - \mathrm{stop\text{-}grad}(x)
$$

Forward: $y = q(x)$. Backward: $\nabla_x y = 0 + 1 - 0 = 1$.

### 정의 3.2 — Fake Quantization

학습 시 forward 에서:
$$
\hat{w} = s \cdot \mathrm{clip}(\mathrm{round}(w/s),\, q_{\min},\, q_{\max})
$$

(quantize → dequantize, FP32 stay). Backward 에서 STE 로 round 통과.

### 정의 3.3 — QAT Procedure

```
1. Insert FakeQuantize ops at weights and activations
2. Fine-tune from pre-trained model (lower LR, fewer epochs)
3. Backward via STE
4. Final: convert FakeQuantize → real INT8 ops for deploy
```

### 정의 3.4 — Learnable Scale (LSQ, Esser 2020)

$s$ 자체를 학습 가능 parameter:
$$
\hat{w} = s \cdot \mathrm{round}(w/s)
$$
$\nabla_s \hat{w}$ 도 STE 로 — task loss 가 직접 $s$ 를 조정. Calibration 자동화.

---

## 🔬 정리와 증명

### 정리 3.1 — STE 의 Bias

$\nabla_x y \approx 1$ 은 정확하지 않음 — 진짜 $\nabla_x \mathrm{round}(x) = 0$ a.e. 그러나:

**해석**: 학습은 weight 분포 자체를 점진적으로 quantization grid 에 맞추는 것. STE 는 "weight 가 quantize 결과처럼 행동" 한다고 가정 → loss 가 grid 점에서 평가되어도 gradient 는 continuous landscape 의 것.

### 정리 3.2 — STE Correctness in Expectation

$x \in [-s/2, s/2]$ uniform noise 가정 시:
$$
\mathbb{E}[\nabla_x \mathrm{round}(x/s) \cdot s] = 1 \cdot 1 = 1
$$

(uniform noise 에 대한 expectation 은 identity). 이는 stochastic rounding 에서 정확.

### 정리 3.3 — QAT > PTQ at Low Bits

4-bit 이하에서 QAT 의 accuracy 가 PTQ 보다 일반적으로 우월 (Jacob 2018 측정). 이유:
1. Weight 가 quantization-aware 한 위치로 수렴
2. Activation 분포가 quantize 친화적으로 변형
3. 학습이 quantization noise 를 implicit regularization 으로 활용

### 정리 3.4 — Learnable Scale 의 Gradient

$\hat{w} = s \cdot \mathrm{round}(w/s)$ 에 대해:
$$
\nabla_s \hat{w} = \mathrm{round}(w/s) - (w/s) \cdot \nabla_x \mathrm{round}(x)|_{x=w/s}
$$
STE: $\nabla_x \mathrm{round}(x) \approx 1$. 따라서 $\nabla_s \hat{w} \approx \mathrm{round}(w/s) - w/s$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — STE Custom Function

```python
import torch
import torch.nn as nn

class STERound(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x):
        return torch.round(x)
    @staticmethod
    def backward(ctx, grad_output):
        return grad_output    # identity

# 사용: STERound.apply(x)

# 등가 트릭 (no Function class):
def ste_round(x):
    return (x.round() - x).detach() + x   # forward = round, backward = 1
```

### 실험 2 — Fake Quantize Module

```python
class FakeQuantize(nn.Module):
    def __init__(self, num_bits=8):
        super().__init__()
        self.num_bits = num_bits
        self.qmin = -(2**(num_bits-1))
        self.qmax = 2**(num_bits-1) - 1
        self.scale = nn.Parameter(torch.ones(1))   # learnable

    def forward(self, x):
        s = self.scale.abs().clamp(min=1e-8)
        x_int = ste_round(x / s).clamp(self.qmin, self.qmax)
        return x_int * s

# fake quantize 를 weight 와 activation 양쪽에 삽입
class QuantLinear(nn.Module):
    def __init__(self, in_f, out_f, n_bits=8):
        super().__init__()
        self.linear = nn.Linear(in_f, out_f)
        self.fq_w = FakeQuantize(n_bits)
        self.fq_a = FakeQuantize(n_bits)

    def forward(self, x):
        x = self.fq_a(x)
        w = self.fq_w(self.linear.weight)
        return torch.nn.functional.linear(x, w, self.linear.bias)
```

### 실험 3 — STE Gradient 검증

```python
x = torch.tensor([0.3, 0.7, -0.5], requires_grad=True)
y = ste_round(x)
y.sum().backward()
print(x.grad)   # tensor([1., 1., 1.])  — identity gradient
# 만약 STE 없이 round 만 쓰면 grad = 0
```

### 실험 4 — QAT vs PTQ Acc 비교

```python
# Pre-trained ResNet on CIFAR-10 (FP32 acc 92%)
ptq_model = ptq_quantize(pretrained, calib_loader, n_bits=4)  # 약 86% (큰 drop)
qat_model = qat_finetune(pretrained, train_loader, n_bits=4, epochs=10)  # 약 91%

# 측정: 4-bit 에서 dramatic difference
```

---

## 🔗 실전 활용

| 시나리오 | QAT or PTQ |
|---------|-----------|
| INT8 server deploy | PTQ (충분, fast) |
| INT4 LLM | GPTQ (PTQ + Hessian, Ch3-04) |
| INT4 vision | QAT (PTQ 의 acc drop 큼) |
| Custom precision (e.g., FP4) | QAT 필수 |
| Dynamic networks | LSQ (learnable scale) |

---

## ⚖️ 가정과 한계

- STE 의 "거짓 gradient" — 학습이 발산하는 케이스 존재 (특히 활성 함수 + quantize 조합).
- QAT 의 학습 비용 — 추가 fine-tune epoch.
- Pre-trained 가 quantization grid 와 너무 멀면 학습 불안정 → warm-up + low LR.
- Activation quantization 시 batchnorm 처리 — fold into preceding conv 표준.

---

## 📌 핵심 정리

$$
\boxed{\text{STE: } y = \mathrm{stop\text{-}grad}(q(x)) + x - \mathrm{stop\text{-}grad}(x), \quad \nabla_x y = 1}
$$

| QAT 컴포넌트 | 역할 |
|------------|------|
| FakeQuantize | forward quantize, backward STE |
| Learnable scale (LSQ) | calibration 자동화 |
| Fold BN | activation quantization 친화 |
| Low LR fine-tune | quantization-aware 수렴 |
| Convert to INT8 deploy | inference 시 real quantize |

> **핵심**: STE 는 **"비미분 함수에 identity gradient 부여"** 의 일반 트릭. QAT, BitNet, learnable mask (Movement) 모두 적용.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $x = 0.7, s = 1$ 의 fake quantize 결과와 $\partial \hat{w}/\partial x$ 는?

<details>
<summary>해설</summary>

$\hat{w} = 1 \cdot \mathrm{round}(0.7) = 1$. $\partial \hat{w}/\partial x = 1$ (STE). PyTorch 등가: $\hat{w} = (1 - 0.7).detach() + 0.7 = 1$, gradient 가 0.7 의 부분으로만 흐름 → $\partial / \partial x = 1$.
</details>

**문제 2 (심화)**: STE 의 identity gradient 가 항상 안전한 이유와 위험 케이스?

<details>
<summary>해설</summary>

**안전**: weight gradient 의 부호와 magnitude 가 round 후에도 task improvement 방향을 유지 (small batch size 에 noise robust). **위험**: weight 가 quantization grid 의 boundary 근처에서 oscillate — gradient 가 1 인데 round 결과가 jump → loss 가 step function 처럼 변동. 해결: temperature 점진 감소 (continuous → discrete schedule), DSQ (Differentiable Soft Quantization).
</details>

**문제 3 (논문 비평)**: BitNet (1.58-bit) 같은 극저 bit 에서 STE 가 작동하는 메커니즘?

<details>
<summary>해설</summary>

3 levels {-1, 0, +1} 만으로 표현. STE 는 round 의 derivative 를 1 로 — gradient 가 ternary grid 와 무관하게 통과. **핵심 통찰**: weight 자체 분포가 학습 중 ternary 친화적으로 변함 (small magnitude → 0, larger → ±1). 학습이 quantization-aware 분포 발견. 단, BitNet 은 추가로 LayerNorm, learning rate schedule, weight decay 의 careful tuning 필요 — STE 만으로는 부족.
</details>

---

<div align="center">

[◀ 이전 (02. Post-Training Quantization)](./02-post-training-quantization.md) · [📚 README](../README.md) · [다음 ▶ (04. GPTQ)](./04-gptq.md)

</div>
