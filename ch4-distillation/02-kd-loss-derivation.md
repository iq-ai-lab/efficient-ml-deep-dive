# 02. KD Loss 유도와 $T^2$ Factor

## 🎯 핵심 질문

- KD loss $L_{\mathrm{KD}} = T^2 \cdot \mathrm{KL}(p^T_T \| p^S_T)$ 의 정확한 유도는?
- 왜 $T^2$ factor 가 필요한가 — gradient magnitude 분석으로 정확히 어떻게 도출되는가?
- $T^2$ 가 없으면 hard label loss $L_{\mathrm{CE}}$ 와 KD loss 의 weight balance $\alpha$ 가 $T$ 에 의존하게 되는 이유는?
- KL divergence vs cross-entropy 형태의 KD loss 의 등가성과 차이는?

---

## 🔍 왜 $T^2$ Factor 가 KD 의 핵심 trick 인가

Hinton 2015 논문에서 가장 자주 간과되는 부분이 $T^2$ factor 입니다. 이는 단순한 normalization 이 아니라 **gradient magnitude 의 $1/T^2$ scaling 을 정확히 상쇄** 하는 정확한 trick. 이 factor 없으면:

- High-$T$ 에서 KD gradient 가 매우 작아짐
- Hard label loss 가 dominate
- $\alpha$ 의 의미가 $T$ 에 의존 → hyperparameter tuning 어려움

---

## 📐 수학적 선행 조건

- Softmax derivative: $\partial p_i / \partial z_j$
- Cross-entropy & KL divergence
- Chain rule
- Temperature softmax (Ch4-01)

---

## 📖 직관적 이해

### KD Gradient 의 $1/T$ Scale

$z$ 가 logit, $p = \mathrm{softmax}(z/T)$. $T$ 가 클수록 $p$ 의 변화가 smooth.
$$
\partial p_i / \partial z_j \propto 1/T
$$
→ KD loss 의 gradient 가 $1/T$ scale.

### $T^2$ 의 보상

KD loss 자체는 $1/T$ gradient. $T^2$ 곱하면 $T$ gradient. Hard label loss 의 gradient 가 $O(1)$ 이므로 → 같은 scale 로 맞춰짐.

```
Without T²:  ∇L_KD = O(1/T) ;  ∇L_CE = O(1)
             → KD signal 약함, α 가 T 에 의존

With T²:  ∇(T²·L_KD) = O(T) ≈ O(1) for moderate T
          → KD signal scale 안정, α 의 의미 일관
```

---

## ✏️ 엄밀한 정의

### 정의 2.1 — KD Loss (KL form)

$$
\boxed{L_{\mathrm{KD}}(z^S, z^T; T) = T^2 \cdot \mathrm{KL}\bigl( \mathrm{softmax}(z^T/T)\, \big\|\, \mathrm{softmax}(z^S/T) \bigr)}
$$

### 정의 2.2 — KD Loss (Cross-Entropy form)

$$
L_{\mathrm{KD}}^{\mathrm{CE}}(z^S, z^T; T) = -T^2 \cdot \sum_i p^T_i \log p^S_i
$$

KL form 과 차이는 constant ($p^T \log p^T$): gradient 동일.

### 정의 2.3 — Joint Loss

$$
L = (1 - \alpha) \cdot L_{\mathrm{CE}}(z^S, y) + \alpha \cdot L_{\mathrm{KD}}(z^S, z^T; T)
$$

### 정의 2.4 — Softmax Derivative

$p_i = \exp(z_i/T) / \sum_j \exp(z_j/T)$:
$$
\partial p_i / \partial z_k = \frac{1}{T}(p_i (\delta_{ik} - p_k))
$$

---

## 🔬 정리와 증명

### 정리 2.1 — KD Loss 의 Logit Gradient

$$
\partial L_{\mathrm{KD}} / \partial z^S_i = T \cdot (p^S_i - p^T_i)
$$

**증명**:
KL: $L = T^2 \sum_i p^T_i \log(p^T_i / p^S_i)$ → $\partial L/\partial \log p^S_i = -T^2 p^T_i$.

Chain: $\log p^S_i = z^S_i / T - \log Z(z^S/T)$, 따라서 $\partial \log p^S_i / \partial z^S_j = (\delta_{ij} - p^S_j) / T$.

따라서:
$$
\partial L / \partial z^S_j = \sum_i (\partial L / \partial \log p^S_i)(\partial \log p^S_i / \partial z^S_j) = -T^2 \sum_i p^T_i (\delta_{ij} - p^S_j)/T = T(p^S_j - p^T_j) \quad \square
$$

### 정리 2.2 — Without $T^2$ 의 Gradient

$L_{\mathrm{KD}}^{\text{no-T²}} = \mathrm{KL}(p^T_T \| p^S_T)$ 의 gradient:
$$
\partial L^{\text{no-T²}} / \partial z^S_i = (p^S_i - p^T_i) / T
$$

→ $1/T$ scale. High $T$ 에서 vanishing.

### 정리 2.3 — Hard Label Loss Gradient (비교)

Cross-entropy at $T = 1$:
$$
\partial L_{\mathrm{CE}} / \partial z^S_i = p^S_i - y_i \quad O(1)
$$

→ $T^2$ 가 KD 의 gradient 를 $L_{\mathrm{CE}}$ 와 같은 scale 로 만듦.

### 정리 2.4 — $T^2$ 의 정확한 정당화

$L_{\mathrm{KD}}$ 의 gradient $T(p^S - p^T)$ 가 $T \cdot O(1) = O(T)$ — 정확히는 high-$T$ regime 에서 $p^S, p^T$ 모두 uniform 가까우므로 $O(1/T)$. 두 효과 곱: $T \cdot O(1/T) = O(1)$. → **$T^2$ 가 정확히 cancel**.

(주의: $T \to \infty$ 의 정확한 분석은 1차 Taylor 전개로 $p_i = 1/K + (z_i - \bar{z})/(KT) + O(1/T^2)$, gradient 가 $\sim O(1/T^2)$ → $T^2$ 곱 = $O(1)$)

---

## 💻 PyTorch 구현 검증

### 실험 1 — KD Loss 함수

```python
import torch
import torch.nn.functional as F

def kd_loss(student_logits, teacher_logits, T=4.0):
    """L_KD = T² · KL(p^T_T || p^S_T)"""
    p_t = F.softmax(teacher_logits / T, dim=-1)
    log_p_s = F.log_softmax(student_logits / T, dim=-1)
    kl = (p_t * (p_t.clamp_min(1e-12).log() - log_p_s)).sum(-1)
    return (T ** 2) * kl.mean()

# 등가: cross-entropy form
def kd_loss_ce(student_logits, teacher_logits, T=4.0):
    p_t = F.softmax(teacher_logits / T, dim=-1)
    log_p_s = F.log_softmax(student_logits / T, dim=-1)
    return -(T ** 2) * (p_t * log_p_s).sum(-1).mean()
```

### 실험 2 — Joint Loss

```python
def total_kd_loss(student_logits, teacher_logits, labels, T=4.0, alpha=0.7):
    L_ce = F.cross_entropy(student_logits, labels)
    L_kd = kd_loss(student_logits, teacher_logits, T=T)
    return (1 - alpha) * L_ce + alpha * L_kd
```

### 실험 3 — Gradient Magnitude 측정

```python
def gradient_magnitude(loss_fn, T):
    z_s = torch.randn(32, 10, requires_grad=True)
    z_t = torch.randn(32, 10)
    L = loss_fn(z_s, z_t, T=T)
    L.backward()
    return z_s.grad.abs().mean().item()

# Without T² (변형)
def kd_no_t2(z_s, z_t, T=4.0):
    p_t = F.softmax(z_t / T, dim=-1)
    log_p_s = F.log_softmax(z_s / T, dim=-1)
    return -(p_t * log_p_s).sum(-1).mean()

for T in [1, 2, 4, 8, 16]:
    g_with = gradient_magnitude(kd_loss, T)
    g_without = gradient_magnitude(kd_no_t2, T)
    print(f"T={T}: with T² = {g_with:.4f}, without T² = {g_without:.4f}")
# Without T²: gradient 가 1/T 로 줄어듦
# With T²: gradient 가 거의 일정 (T 에 robust)
```

### 실험 4 — Joint Loss 의 $\alpha$ Sensitivity

```python
# T = 4 고정, α 값 별 student acc
for alpha in [0.0, 0.3, 0.5, 0.7, 0.9, 1.0]:
    student = train_with_kd(teacher, alpha=alpha, T=4)
    print(f"α={alpha}: acc={evaluate(student):.4f}")
# 일반적으로 α ∈ [0.5, 0.9] 가 best
# α=0 은 KD 없음 (worse), α=1 은 hard label 무시 (test set 에 fragile)
```

---

## 🔗 실전 활용

| 상황 | $T$, $\alpha$ |
|------|--------------|
| Standard CV (CIFAR/ImageNet) | $T = 4$, $\alpha = 0.7$ |
| LLM (DistilBERT) | $T = 1$ (logit-based), 추가 cosine sim loss |
| Class imbalance | 큰 $\alpha$ (KD 의 implicit denoise) |
| 작은 student | 큰 $T$ (capacity gap 보완) |
| Strong teacher | 작은 $\alpha$ (hard label 도 충분) |

---

## ⚖️ 가정과 한계

- $T^2$ factor 의 정당화는 **softmax + KL** 의 specific 조합 — 다른 loss (e.g., MSE on logits) 는 다른 scaling.
- High $T$ regime 의 Taylor 근사 $1/T$ 가 small $T$ ($T < 2$) 에서는 부정확.
- $\alpha$ 의 task-dependence 여전 — $T^2$ 는 $T$-independence 만 보장.
- Numerical stability: very high $T$ 에서 softmax 의 numerical underflow → log-sum-exp trick.

---

## 📌 핵심 정리

$$
\boxed{\partial L_{\mathrm{KD}} / \partial z^S = T(p^S - p^T) \approx O(1) \text{ via } T^2 \text{ factor}}
$$

| 측면 | with $T^2$ | without $T^2$ |
|------|-----------|---------------|
| Gradient scale | $O(T \cdot 1/T) = O(1)$ | $O(1/T)$ |
| $\alpha$ 의 의미 | $T$-independent | $T$ 의존 |
| Hyperparameter tuning | 단순 | 복잡 |

> **핵심**: $T^2$ 는 임의 선택이 아닌 **gradient magnitude compensation** 의 정확한 분석 결과.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $T = 8$, hard label loss 와 KD loss 의 gradient scale 을 같게 하는 $T^2$ multiplier 의 값?

<details>
<summary>해설</summary>

$T^2 = 64$ 그대로. KD gradient $O(1/T)$ + $T^2$ 곱 → $O(T) \cdot$ small factor → 평균적으로 $O(1)$ 와 비슷. 그러나 정확히는 logit difference 에 비례하므로 task-dependent. 표준 implementation 은 $T^2$ 를 항상 곱.
</details>

**문제 2 (심화)**: KL form vs CE form 의 gradient 가 동일한 이유?

<details>
<summary>해설</summary>

KL: $L = \sum p^T \log p^T - \sum p^T \log p^S$. 첫 항은 $z^S$ 무관 → gradient 0. 두 번째 항이 CE form. 따라서 $\partial / \partial z^S$ 동일. KL form 은 추가 information ($p^T$ 의 self-entropy 표현) 만, gradient 동일.
</details>

**문제 3 (논문 비평)**: $T^2$ factor 의 일반화 — 다른 loss 형태로 적용 가능한가?

<details>
<summary>해설</summary>

(1) **MSE on logits** $\|z^S - z^T\|^2$ — temperature 무관, $T^2$ 불필요. 그러나 dark knowledge 활용 X. (2) **Feature distillation** (FitNets, Ch4-04) — feature space 의 다른 normalization. (3) **Generalized $T^p$** — non-Hinton form 에서 연구. **결론**: $T^2$ 는 **softmax + KL** 의 구체적 조합에서만 derive — 일반 transfer learning 의 universal trick 아님.
</details>

---

<div align="center">

[◀ 이전 (01. KD 의 원리)](./01-kd-principle.md) · [📚 README](../README.md) · [다음 ▶ (03. Dark Knowledge)](./03-dark-knowledge.md)

</div>
