# 03. Dark Knowledge — Non-Target Class Ratios

## 🎯 핵심 질문

- "Dark Knowledge" 는 정확히 무엇인가 — soft target 의 어느 부분이 hard label 에 없는 정보인가?
- 왜 non-target class 들의 **probability ratio** 가 inter-class similarity 의 정량화인가?
- $T \to \infty$ 시 soft target 이 uniform 으로 가지 않는 이유 — logit 차이 정보 보존?
- Teacher 의 logit 만 (label 없이) 으로 학습한 student 가 teacher 와 비슷한 성능을 내는 실증?

---

## 🔍 왜 Dark Knowledge 가 KD 의 핵심 통찰인가

KD 의 효과를 "soft label is more informative" 로만 설명하면 부족합니다. Hinton 의 핵심 통찰: **non-target class 의 ratio 가 class manifold 의 distance 정보를 인코딩**. 이 통찰이 distillation 의 정량적 우위를 설명합니다.

---

## 📐 수학적 선행 조건

- Softmax 분포 (Ch4-01, Ch4-02)
- Logarithm, log ratio
- KL divergence

---

## 📖 직관적 이해

### Dark Knowledge 의 예

```
이미지: BMW 자동차

Teacher logits:  car: 8, truck: 4, plane: 0.5, dog: -2, person: -3

Hard label:      [car: 1, others: 0]            ← "car 다"
                 ↓ 정보량 1 bit

Soft target T=4: [car: 0.62, truck: 0.23, plane: 0.10, dog: 0.04, person: 0.01]
                 ↓ 정보량 풍부:
                 - "car 와 truck 이 비슷" (둘 다 vehicle)
                 - "plane 도 좀 비슷" (vehicle)
                 - "dog 와 person 은 매우 다름"
                 → vehicle vs animal 의 manifold 구조 반영
```

### Ratio 의 의미

```
truck/dog = 0.23 / 0.04 = 5.75    "car 입장에서 truck 이 dog 보다 5.75× 더 가까움"
plane/dog = 0.10 / 0.04 = 2.5     "plane 도 vehicle 이라 약간 가까움"

이 ratio 는 hard label 로는 표현 불가 — 모두 0
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Dark Knowledge

Soft target $p$ 의 **non-target class entries** $\{p_i : i \neq y\}$ 의 information content. 정확히:
$$
DK(p, y) = \{p_i\}_{i \neq y} \text{ 의 distribution information}
$$

### 정의 3.2 — Class Similarity from Logits

$T \to \infty$ 의 1st-order:
$$
p_i \approx \frac{1}{K}\bigl(1 + (z_i - \bar{z})/T \bigr)
$$
$\bar{z} = \frac{1}{K}\sum_j z_j$. → $p_i - p_j \propto (z_i - z_j)/T$ — **logit difference** 가 보존.

### 정의 3.3 — Pairwise Similarity

Class $i, j$ 의 similarity (relative):
$$
\mathrm{sim}_T(i, j) = \log(p_i / p_j) = (z_i - z_j) / T
$$

→ teacher 의 logit difference 가 inter-class distance 의 noisy 측정.

### 정의 3.4 — Logit-Only Training

Hard label 없이 teacher logits 만으로 student 학습:
$$
L = L_{\mathrm{KD}}(z^S, z^T) \quad \text{only}
$$
(no hard label term).

---

## 🔬 정리와 증명

### 정리 3.1 — Dark Knowledge 가 Hard Label Information 을 Strict 포함

Soft target $p^T$ 에서 $\arg\max p^T$ = hard label (well-trained teacher) → hard label 은 soft target 의 함수. 반대는 X — soft target 의 ratio 정보가 hard label 에 없음.

### 정리 3.2 — Logit-Only KD 의 효과 (Hinton 2015)

MNIST 에서 teacher 의 soft target 만으로 (label 없이) 학습한 student 가 hard label 만 학습한 동일 architecture 보다 우월. **Implication**: dark knowledge 가 학습 신호의 substantial 부분.

### 정리 3.3 — High Temperature Limit 의 Information

$T \to \infty$ 시 $p_i \to 1/K$ uniform — naive 하게는 정보 사라짐. 그러나 **logit difference 정보가 first-order term 에 보존**:
$$
p_i - 1/K \approx (z_i - \bar{z})/(KT) + O(1/T^2)
$$
→ "uniform around mean" 이지만 deviation 이 logit 비례. KD 가 이 작은 deviation 을 학습.

### 정리 3.4 — Dark Knowledge 와 Manifold

Class set 위의 metric — class $i, j$ 의 visual/semantic 유사도. Teacher 의 잘 학습된 logit 이 이 metric 을 (soft) 인코딩. Student 가 그 metric 을 transfer 받음 → robust generalization.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Dark Knowledge 시각화

```python
import torch
import torch.nn.functional as F
import matplotlib.pyplot as plt

def visualize_dark_knowledge(teacher, x, classes, T=4.0):
    """단일 image 의 teacher soft target"""
    teacher.eval()
    with torch.no_grad():
        z = teacher(x.unsqueeze(0))[0]
    p_T1 = F.softmax(z, dim=0)
    p_T4 = F.softmax(z / T, dim=0)
    
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    axes[0].bar(classes, p_T1.numpy()); axes[0].set_title(f'T=1 (sharp)'); axes[0].set_yscale('log')
    axes[1].bar(classes, p_T4.numpy()); axes[1].set_title(f'T={T} (soft, dark knowledge visible)')
    plt.show()

# CIFAR-10 의 cat 이미지 → dog 의 probability 가 truck 보다 큼 명확히 보임
```

### 실험 2 — Pairwise Class Similarity Matrix

```python
def class_similarity_matrix(teacher, val_loader, n_classes=10, T=4.0):
    """Per-class average soft target → pairwise similarity"""
    avg_probs = torch.zeros(n_classes, n_classes)
    counts = torch.zeros(n_classes)
    teacher.eval()
    with torch.no_grad():
        for x, y in val_loader:
            z = teacher(x.cuda())
            p = F.softmax(z / T, dim=-1).cpu()
            for i, lbl in enumerate(y):
                avg_probs[lbl] += p[i]
                counts[lbl] += 1
    avg_probs = avg_probs / counts.unsqueeze(1)
    return avg_probs

sim = class_similarity_matrix(teacher, val_loader)
plt.imshow(sim.numpy(), cmap='hot'); plt.colorbar()
plt.title('Teacher의 inter-class similarity (dark knowledge)')
# CIFAR-10 의 경우: cat-dog, truck-car, ship-plane 의 cross-confusion 명확
```

### 실험 3 — Logit-Only KD (no hard label)

```python
# Hinton 2015 reproduction
def train_logit_only(teacher, student, train_loader, epochs=10, T=4.0):
    teacher.eval()
    opt = torch.optim.Adam(student.parameters(), lr=1e-3)
    for ep in range(epochs):
        for x, _ in train_loader:   # label discard!
            x = x.cuda()
            with torch.no_grad():
                z_t = teacher(x)
            z_s = student(x)
            L = -(F.softmax(z_t/T, -1) * F.log_softmax(z_s/T, -1)).sum(-1).mean() * T**2
            opt.zero_grad(); L.backward(); opt.step()
    return student

# Hard-label only baseline 과 비교
# Logit-only 가 종종 비슷하거나 우월 → dark knowledge 의 학습 신호 가치
```

### 실험 4 — Logit Difference vs Probability Ratio 의 관계

```python
def verify_logit_to_ratio(z, T):
    p = F.softmax(z / T, dim=-1)
    # log(p_i/p_j) should equal (z_i - z_j)/T
    K = z.shape[-1]
    for i in range(K):
        for j in range(K):
            log_ratio = (p[i].log() - p[j].log()).item()
            logit_diff = ((z[i] - z[j]) / T).item()
            assert abs(log_ratio - logit_diff) < 1e-5
    print("Verified: log ratio = logit difference / T")

z = torch.randn(10)
verify_logit_to_ratio(z, T=4.0)
```

---

## 🔗 실전 활용

| 시나리오 | Dark Knowledge 활용 |
|---------|------------------|
| Fine-grained classification | High $T$ → 비슷한 class 간 ratio 정보 ↑ |
| Long-tail dataset | Soft target 의 minority class 정보 보존 |
| Multi-task transfer | Auxiliary task 의 logit similarity |
| Domain adaptation | Source domain 의 class manifold transfer |
| Confidence calibration | Soft target 이 explicit calibration |

---

## ⚖️ 가정과 한계

- Teacher 가 sufficiently calibrated — overconfident teacher 는 dark knowledge 도 misleading.
- Class imbalanced training set 에서는 일부 minority class 의 soft target 자체가 noisy.
- "Logit difference = similarity" 는 well-trained Gaussian-mixture 같은 가정의 first-order — non-trivial cases 에서 위배.
- Teacher 의 hidden representation 도 별개의 dark knowledge 보유 — feature distillation (Ch4-04) 의 동기.

---

## 📌 핵심 정리

$$
\boxed{\log(p_i / p_j) = (z_i - z_j) / T \quad \text{— inter-class similarity 인코딩}}
$$

| Hard label | Soft target | Dark Knowledge |
|-----------|------------|---------------|
| 1-bit, single class | $K$ probabilities | Non-target ratios |
| Class identity only | Class identity + similarity | Manifold structure |

> **핵심**: KD 의 학습 신호 우위는 **target class info + non-target class ratio** 의 합 — dark knowledge 가 후자.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: Teacher logit $z = [5, 2, 0, -1]$ 의 $T = 4$ 에서 class 0 vs class 1 의 ratio 는?

<details>
<summary>해설</summary>

$\log(p_0/p_1) = (5-2)/4 = 0.75$, $p_0/p_1 = e^{0.75} ≈ 2.12$. Class 0 이 class 1 보다 2.12× 가까움. Hard label $[1, 0, 0, 0]$ 으로는 표현 불가.
</details>

**문제 2 (심화)**: Dark Knowledge 가 ensemble distillation 에서 더 풍부한 이유?

<details>
<summary>해설</summary>

Ensemble teacher = 여러 model 의 soft target 평균. 각 model 이 different inductive bias → averaged probability ratio 가 single model 보다 더 robust class similarity. 또한 ensemble 의 disagreement 가 자체로 dark knowledge — 모든 model 이 confident 한 class 와 그렇지 않은 class 의 구분. Hinton 2015 의 specialist + generalist ensemble 도 이 관점.
</details>

**문제 3 (논문 비평)**: Hard label + soft target 의 joint training 이 logit-only 보다 항상 좋은가?

<details>
<summary>해설</summary>

(1) Teacher 가 wrong on hard label → joint 가 wrong signal 강화. 이때 logit-only 가 안전. (2) Teacher 의 soft target 자체가 hard label 정보 포함 (well-trained 이면 $\arg\max p^T = y$) → hard label 추가 정보 없음. (3) 그러나 noisy teacher 는 soft target 도 noisy → hard label 의 ground truth signal 필요. → $\alpha$ 가 teacher quality 의 함수. Hinton 2015 의 $\alpha = 0.5$ 는 typical case 의 default — task-specific tuning 필수.
</details>

---

<div align="center">

[◀ 이전 (02. KD Loss 유도)](./02-kd-loss-derivation.md) · [📚 README](../README.md) · [다음 ▶ (04. Feature Distillation)](./04-feature-distillation.md)

</div>
