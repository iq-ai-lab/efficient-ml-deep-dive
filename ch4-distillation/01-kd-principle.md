# 01. Knowledge Distillation 의 원리 (Hinton 2015)

## 🎯 핵심 질문

- Hard label $[1, 0, 0, \ldots]$ 과 soft target (teacher 의 probability distribution) 의 정보량 차이는?
- Temperature $T$ 가 softmax 분포에 어떻게 영향을 주는가 — $T = 1$ 부터 $T \to \infty$ 까지의 변화는?
- 왜 student 가 soft target 을 모방하면 hard label 만 학습한 경우보다 일반화가 좋아지는가?
- KD 가 단순한 "model 압축 기법" 이상의 일반 framework 인 이유는?

---

## 🔍 왜 KD 가 Compression 의 새 axis 인가

Pruning · Quantization 은 weight space 의 redundancy 제거. KD (Hinton 2015) 는 다른 차원: **function space 의 transfer**. 큰 model 의 학습된 mapping 을 작은 model 이 모방. 이는:

1. **Architecture 자체 압축** — params 자체 감소 (vs Pruning 의 weight masking)
2. **Soft target 의 정보 활용** — class 간 similarity 같은 hard label 에 없는 정보
3. **Self-distillation, 동시에 ensemble 효과** — 학습 일반화 향상

이 문서는 Hinton 2015 의 origin 과 핵심 직관을 정리합니다.

---

## 📐 수학적 선행 조건

- Softmax 함수, cross-entropy loss
- 정보 이론: entropy, KL divergence
- (선택) Information Theory Deep Dive

---

## 📖 직관적 이해

### Hard Label vs Soft Target

```
이미지: cat 사진

Hard label (one-hot):  [cat: 1, dog: 0, truck: 0, plane: 0, ...]
                         정보량: cat 이 정답 (단지)

Soft target (teacher):  [cat: 0.85, dog: 0.10, truck: 0.001, plane: 0.0005, ...]
                         정보량: 
                           - cat 이 정답
                           - dog 가 두 번째로 비슷 (cat 과 dog 의 유사성)
                           - truck/plane 은 매우 다름 (cat 과 vehicle 의 구별)
                         → "Dark Knowledge" — Ch4-03
```

### Temperature Scaling

```
Logits z = [8, 4, 1, 0.1]

T = 1:  softmax = [0.95, 0.04, 0.001, ...]   (sharp, dominant cat)
T = 4:  softmax = [0.62, 0.23, 0.10, 0.05]   (softer, dog 도 visible)
T = 10: softmax = [0.40, 0.27, 0.20, 0.13]   (very soft, near-uniform)
T → ∞:  softmax = [0.25, 0.25, 0.25, 0.25]   (uniform — no info)
```

→ **T 키우면 soft target 의 dark knowledge 활용도 ↑**, 너무 크면 정보 손실.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Temperature-Scaled Softmax

$$
\boxed{p_i = \frac{\exp(z_i / T)}{\sum_j \exp(z_j / T)}}
$$

$T > 1$: softer distribution (entropy 증가).
$T \to \infty$: $p_i \to 1/K$ (uniform).
$T \to 0^+$: $p_i \to \mathbf{1}[i = \arg\max z]$ (one-hot).
$T = 1$: 일반 softmax.

### 정의 1.2 — Dark Knowledge

Hard label 에 없는 **non-target class 간의 relative probability**. 예: cat 이미지에서 teacher 가 dog: 0.10, truck: 0.001 → ratio 100, 이는 cat 과 dog 의 visual similarity 표현. Hinton 2015 의 표현.

### 정의 1.3 — KD 의 Joint Loss

Student $f^S$, teacher $f^T$, 입력 $x$, label $y$:
$$
L = (1 - \alpha) \cdot L_{\mathrm{CE}}(f^S(x), y) + \alpha \cdot L_{\mathrm{KD}}(f^S(x), f^T(x), T)
$$

$\alpha \in [0, 1]$ 의 weight. 일반적으로 $\alpha \in [0.5, 0.9]$.

### 정의 1.4 — Teacher-Student Architecture

**Teacher**: 큰 model (e.g., ResNet-152). 사전 학습됨, 학습 시 frozen.
**Student**: 작은 model (e.g., ResNet-18). 학습 시 teacher 의 출력 모방.

---

## 🔬 정리와 증명

### 정리 1.1 — Temperature 가 Logit Difference Preservation

$T \to \infty$ 시 $p_i \to 1/K$ (uniform) 으로 수렴하지만, Taylor 전개:
$$
p_i \approx \frac{1}{K}(1 + (z_i - \bar{z})/T + O(1/T^2))
$$
$\bar{z} = (1/K)\sum_j z_j$. → high $T$ 에서도 logit 의 **차이** 정보가 $1/T$ scale 로 보존 — uniform 이 아닌 first-order perturbation.

### 정리 1.2 — Soft Target 의 정보량

Soft target 의 entropy:
$$
H(p) = -\sum_i p_i \log p_i
$$

Hard label 의 $H = 0$. Soft target $H > 0$ — **추가 정보**. 학습 시 student 가 이 추가 정보를 활용 → 일반화 ↑.

### 정리 1.3 — KD 가 Effective Regularization

Soft target 으로 학습한 student 가 hard label only 로 학습한 동일 architecture 보다 test acc 우월 (Hinton 2015 의 ImageNet 실증).

**해석**: Teacher 의 soft target 이 noise label 의 일부 robust 역할 + class similarity prior 제공.

### 정리 1.4 — Self-Distillation Improvement (Furlanello 2018)

같은 architecture 의 student 가 teacher (자기 자신) 보다 약간 우월. Born-Again Networks (Ch4-06).

---

## 💻 PyTorch 구현 검증

### 실험 1 — Temperature 효과 시각화

```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

logits = torch.tensor([8.0, 4.0, 1.0, 0.5, 0.1])
plt.figure(figsize=(8, 4))
for T in [1, 2, 4, 8, 16]:
    p = F.softmax(logits / T, dim=0)
    plt.plot(p.numpy(), 'o-', label=f'T={T}')
plt.yscale('log')
plt.xlabel('Class index'); plt.ylabel('Probability (log scale)')
plt.title('Temperature → softer distribution')
plt.legend(); plt.show()
# T=1: dominant class[0], T=16: near-uniform
```

### 실험 2 — Soft Target의 Entropy

```python
def soft_target_entropy(logits, T):
    p = F.softmax(logits / T, dim=-1)
    return -(p * (p + 1e-12).log()).sum(-1).mean()

logits = torch.randn(100, 10)
for T in [1, 2, 4, 8, 16]:
    print(f"T={T}: entropy = {soft_target_entropy(logits, T):.4f}")
# Entropy 단조 증가 with T
```

### 실험 3 — 간단 KD 학습 (CIFAR-10)

```python
import torch.nn as nn
from torchvision.models import resnet152, resnet18

teacher = resnet152(pretrained=True).cuda().eval()
student = resnet18(num_classes=10).cuda()

opt = torch.optim.SGD(student.parameters(), lr=0.1, momentum=0.9)

T = 4.0; alpha = 0.7
for x, y in train_loader:
    x, y = x.cuda(), y.cuda()
    with torch.no_grad():
        z_t = teacher(x)
    z_s = student(x)
    
    # Hard label loss
    L_ce = F.cross_entropy(z_s, y)
    # KD loss (Ch4-02 에서 자세히 — 우선 sketch)
    p_t = F.softmax(z_t / T, dim=-1)
    log_p_s = F.log_softmax(z_s / T, dim=-1)
    L_kd = -(p_t * log_p_s).sum(-1).mean() * (T**2)
    
    loss = (1 - alpha) * L_ce + alpha * L_kd
    opt.zero_grad(); loss.backward(); opt.step()
```

### 실험 4 — KD vs No-KD 비교

```python
# Same architecture, same data, same hyperparams 외에
# (1) student-only with hard label
# (2) student with KD from teacher
# 비교 후 test acc 측정 — KD 가 1-3% 우월 (CIFAR-10 기준)
```

---

## 🔗 실전 활용

| 시나리오 | KD 적용 |
|---------|---------|
| Mobile deployment | 큰 model → 작은 model + KD |
| LLM compression | TinyBERT, DistilBERT |
| Noisy label dataset | Soft target 이 implicit denoising |
| Domain adaptation | Source teacher → target student |
| Ensemble distill | Ensemble 의 soft target 으로 single student |

---

## ⚖️ 가정과 한계

- Teacher 가 student 에 적합한 abstraction — task drift 시 KD ineffective.
- Temperature $T$ 의 hyperparameter — task 마다 optimal 다름.
- Student capacity 가 너무 작으면 KD 도 못 따라감 — capacity gap 의 한계.
- Cold start (random student) 에서 KD 가 발산 가능 — warm-up 또는 partial init 권장.

---

## 📌 핵심 정리

$$
\boxed{p_i = \exp(z_i/T) / \sum_j \exp(z_j/T), \quad L = (1-\alpha) L_{\mathrm{CE}} + \alpha L_{\mathrm{KD}}}
$$

| 컴포넌트 | 역할 |
|---------|------|
| Teacher | 사전 학습, frozen, 큰 model |
| Student | 학습 대상, 작은 model |
| Temperature $T$ | soft 정도 조절 ($T > 1$) |
| $\alpha$ | hard vs soft loss balance |

> **핵심**: KD = teacher 의 **function** 을 student 에 transfer. Soft target 이 hard label 에 없는 dark knowledge 전달.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: Logits $z = [4, 2, -1]$ 의 $T = 1, 2, 4$ 별 softmax?

<details>
<summary>해설</summary>

$T = 1$: softmax([4, 2, -1]) ≈ [0.866, 0.117, 0.016]. $T = 2$: softmax([2, 1, -0.5]) ≈ [0.659, 0.243, 0.099]. $T = 4$: softmax([1, 0.5, -0.25]) ≈ [0.474, 0.288, 0.169]. T 증가 → softer.
</details>

**문제 2 (심화)**: Hard label 대비 soft target 의 정보량 (entropy) 이 학습 신호로 어떻게 활용되는가?

<details>
<summary>해설</summary>

Hard label 은 cross-entropy 의 단일 target → 다른 class 의 정보 0. Soft target 은 모든 class 에 대한 probability → student 가 "이 input 은 cat 90%, dog 10%" 같은 distributional structure 를 배움. 그 결과 (a) class 간 similarity 학습, (b) noisy label 에 robust (mislabeled hard 을 soft target 이 약화), (c) ensemble-like effect (teacher 의 다양한 input distribution 평균). 정량화: KL(soft || hard) 만큼의 information gain.
</details>

**문제 3 (논문 비평)**: KD 가 항상 효과적인가? Failure mode 는?

<details>
<summary>해설</summary>

(1) **Capacity gap** — student 가 teacher 의 복잡한 pattern 을 표현할 수 없으면 KD 가 noise. (2) **Teacher 가 wrong** — overconfident on wrong class 시 student 도 wrong. (3) **Domain mismatch** — teacher 의 distribution 과 student 의 task 가 다르면 KD 부정확. (4) **Long-tail class** — teacher 도 minority class 에 부정확. → KD 의 효과는 teacher 의 quality + student capacity + task difficulty 의 함수.
</details>

---

<div align="center">

[◀ 이전 (Ch3-06. Low-Bit Formats)](../ch3-quantization/06-low-bit-formats.md) · [📚 README](../README.md) · [다음 ▶ (02. KD Loss 유도와 T² Factor)](./02-kd-loss-derivation.md)

</div>
