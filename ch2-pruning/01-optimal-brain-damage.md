# 01. Optimal Brain Damage (LeCun 1990)

## 🎯 핵심 질문

- Loss 의 2차 Taylor 전개 $\Delta L \approx \frac{1}{2} \Delta w^\top H \Delta w$ 에서 어떻게 saliency $s_i = \tfrac{1}{2}H_{ii}w_i^2$ 가 도출되는가?
- 왜 **diagonal Hessian 가정** 이 OBD 의 핵심이며, 이 가정이 위배되면 어떤 일이 일어나는가 (→ OBS, Ch2-02)?
- Pruning 이 본질적으로 **constrained optimization** 인데, 왜 saliency 가 optimal 한 선택 기준이 되는가?
- Magnitude pruning ($|w|$) 이 OBD 의 어떤 특수 케이스인가 — $H \approx I$ 가정?

---

## 🔍 왜 OBD 가 Pruning 이론의 출발점인가

"작은 weight 를 0 으로" 라는 직관은 1989년 이전부터 있었습니다. 그러나 **왜 그게 좋은 기준인지** 의 첫 수학적 정당화는 LeCun, Denker, Solla (1990) 의 OBD 입니다. OBD 는:

1. **Loss 의 2차 Taylor 전개** 로 pruning 의 영향을 정량화
2. **Diagonal Hessian 가정** 으로 weight 별 독립 saliency 도출
3. **이론적 정확** 한 pruning ranking 을 제공 — magnitude 는 그 특수 케이스

OBS (Hassibi 1993, Ch2-02), GPTQ (Frantar 2023, Ch3-04) 모두 OBD 의 직계 후손. **모든 Hessian-based 압축의 효시**.

---

## 📐 수학적 선행 조건

- 다변수 미적분: Taylor 전개 (gradient, Hessian)
- 선형 대수: Hessian matrix, eigenvalue
- (선택) Calculus & Optimization Deep Dive — 2차 정리 critical point
- 신경망 학습의 minimum 가정 (gradient ≈ 0)

---

## 📖 직관적 이해

### Pruning 의 영향 = "weight 를 얼마나 움직이는가"

Trained model 에서 weight $w_i$ 를 0 으로 만드는 것은 **$\Delta w_i = -w_i$ 의 변화**. Loss 가 이 변화에 얼마나 민감한지가 saliency.

```
Loss surface (1D 시각화)
                  
    L(w)│      /\
        │     /  \
        │    /    \  ← steep slope (큰 H_ii)
        │   /      \    → 작은 |w| 도 큰 ΔL
        │  /________\___
        │ /         w*  
        └────────────────► w
        
    flat region (작은 H_ii)
        → 큰 |w| 도 작은 ΔL
```

**핵심**: pruning 영향은 $w_i$ 의 크기와 그 위치의 **곡률** 의 곱.

### 왜 Diagonal Hessian?

Full Hessian $H \in \mathbb{R}^{d \times d}$ 는 storage $O(d^2)$ — 1M params 면 $10^{12}$ entries (4TB). **Diagonal 가정** $H \approx \mathrm{diag}(H_{ii})$ 으로 storage $O(d)$, weight 간 독립 가정.

OBS (Ch2-02) 는 full Hessian 으로 이 가정 풀지만 sparsity 잘 활용한 inversion 트릭 사용.

---

## ✏️ 엄밀한 정의

### 정의 1.1 — 2차 Taylor 전개

학습된 weight $w^* \in \mathbb{R}^d$ 근방의 loss:
$$
L(w^* + \Delta w) = L(w^*) + g^\top \Delta w + \tfrac{1}{2} \Delta w^\top H \Delta w + O(\|\Delta w\|^3)
$$

$g = \nabla_w L(w^*)$, $H = \nabla^2_w L(w^*)$.

### 정의 1.2 — Trained Minimum 가정

학습이 충분히 수렴 → $g \approx 0$. 이 가정 하에:
$$
\Delta L \approx \tfrac{1}{2} \Delta w^\top H \Delta w
$$

### 정의 1.3 — Diagonal Hessian 가정

$$
H \approx \mathrm{diag}(H_{11}, H_{22}, \ldots, H_{dd})
$$

→ weight 간 cross term 무시:
$$
\Delta L \approx \tfrac{1}{2} \sum_i H_{ii} (\Delta w_i)^2
$$

### 정의 1.4 — OBD Saliency

Weight $i$ 를 prune ($w_i \to 0$, 즉 $\Delta w_i = -w_i$) 시:
$$
\boxed{s_i := \tfrac{1}{2} H_{ii} w_i^2}
$$

이 값이 작을수록 prune 시 loss 증가가 작음 → 우선 prune 후보.

### 정의 1.5 — Diagonal Hessian 추정 (Fisher)

Full $H$ 비싸므로 **Fisher information** 으로 근사:
$$
H_{ii} \approx \mathbb{E}_x\!\left[\left(\frac{\partial L}{\partial w_i}\right)^2\right]
$$

(loss 가 negative log-likelihood 일 때 정확히 Fisher = empirical Hessian, in expectation).

---

## 🔬 정리와 증명

### 정리 1.1 — OBD Saliency Formula

학습된 minimum 에서 diagonal Hessian 가정 하에 weight $w_i$ 를 prune 시 loss 증가:
$$
\Delta L_i = \tfrac{1}{2} H_{ii} w_i^2 + O(w_i^3)
$$

**증명**:
$g \approx 0$ 가정 + Taylor 전개 + diagonal 가정:
$$
\Delta L = g_i \cdot (-w_i) + \tfrac{1}{2} H_{ii} w_i^2 = 0 + \tfrac{1}{2} H_{ii} w_i^2 \quad \square
$$

### 정리 1.2 — Magnitude Pruning 은 OBD 의 $H = I$ 케이스

$H_{ii} = c$ (상수 동일) 가정 시 $s_i \propto w_i^2$ → $|w_i|$ 가 ranking 동일.

**증명**: $s_i = \tfrac{c}{2} w_i^2$, monotonic 변환 후 $|w_i|$ ranking 과 동일 $\square$.

이것이 magnitude pruning (Han 2015) 의 이론적 정당화 — OBD 의 simplification.

### 정리 1.3 — OBD 의 Greedy Optimality (Approximate)

Independent saliency 가정 하에 prune $k$ weight 를 선택하는 최적해는 lowest-$k$ saliency.

**증명**: Loss 증가 = $\sum_{i \in P} s_i$ ($P$: prune set). Independence 가정 하 합 minimization → smallest-$k$ 선택 $\square$.

(현실: independence 위배 → iterative 또는 OBS 로 보완)

### 정리 1.4 — OBD 의 한계

$H$ 의 off-diagonal entry 가 클 때 saliency 가 wrong. **반례**: $H = \begin{pmatrix} 1 & 0.99 \\ 0.99 & 1 \end{pmatrix}$, $w = (1, -1)$. Diagonal 가정: $\Delta L \approx 1$. 실제: $\Delta L = w^\top H w / 2 \cdot \text{(both pruned)}$ = ... — cross term 이 dominant.

→ OBS (Ch2-02) 가 이 한계 해결.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Diagonal Hessian (Fisher) 추정

```python
import torch
import torch.nn as nn
import torch.nn.functional as F

def fisher_diagonal(model, loader, n_batches=50):
    """E[(∂L/∂w_i)²] 로 H_ii 근사"""
    fisher = {n: torch.zeros_like(p) for n, p in model.named_parameters() if p.requires_grad}
    model.eval()
    for i, (x, y) in enumerate(loader):
        if i >= n_batches: break
        x, y = x.cuda(), y.cuda()
        model.zero_grad()
        logits = model(x)
        loss = F.cross_entropy(logits, y)
        grads = torch.autograd.grad(loss, [p for _, p in model.named_parameters() if p.requires_grad])
        for (n, p), g in zip([(n, p) for n, p in model.named_parameters() if p.requires_grad], grads):
            fisher[n] += g.pow(2)
    return {n: f / n_batches for n, f in fisher.items()}
```

### 실험 2 — OBD Saliency 계산 및 Pruning

```python
def obd_prune(model, loader, sparsity=0.5):
    """OBD: s_i = 0.5 * H_ii * w_i² 기반 pruning"""
    fisher = fisher_diagonal(model, loader)
    saliency = {}
    all_sal = []
    for n, p in model.named_parameters():
        if 'weight' in n and p.dim() >= 2:
            s = 0.5 * fisher[n] * p.detach().pow(2)
            saliency[n] = s
            all_sal.append(s.flatten())
    all_sal = torch.cat(all_sal)
    threshold = torch.quantile(all_sal, sparsity)

    # Apply mask
    masks = {}
    for n, s in saliency.items():
        masks[n] = (s > threshold).float()
        for pn, p in model.named_parameters():
            if pn == n: p.data *= masks[n]
    return masks
```

### 실험 3 — OBD vs Magnitude Pruning 비교

```python
def magnitude_prune(model, sparsity=0.5):
    """비교용 magnitude pruning"""
    all_w = torch.cat([p.detach().abs().flatten() for n, p in model.named_parameters() 
                       if 'weight' in n and p.dim() >= 2])
    threshold = torch.quantile(all_w, sparsity)
    for n, p in model.named_parameters():
        if 'weight' in n and p.dim() >= 2:
            p.data *= (p.abs() > threshold).float()
    return model

# 실험: 작은 MLP on MNIST
model_obd = MLP().cuda(); model_mag = MLP().cuda()
# 동일 학습 후
obd_prune(model_obd, loader, sparsity=0.7)
magnitude_prune(model_mag, sparsity=0.7)
# Test acc 비교 — OBD 가 일반적으로 더 좋음 (특히 high sparsity)
```

### 실험 4 — Saliency Map 시각화

```python
import matplotlib.pyplot as plt

# First conv layer 의 saliency vs |w|
layer = model.conv1.weight
fisher_layer = fisher['conv1.weight']
sal = 0.5 * fisher_layer * layer.detach().pow(2)
mag = layer.detach().abs()

# Scatter
plt.scatter(mag.flatten().cpu(), sal.flatten().cpu(), alpha=0.3)
plt.xlabel('|w|'); plt.ylabel('OBD saliency')
plt.title('correlation of magnitude vs OBD saliency')
plt.xscale('log'); plt.yscale('log')
# 작은 |w| 인데 saliency 큰 entry 가 OBD 와 magnitude 의 차이
```

---

## 🔗 실전 활용

| 상황 | OBD 사용 근거 |
|------|--------------|
| 학습된 model, accuracy 보존 critical | Magnitude 보다 우월 (특히 high sparsity) |
| 작은 모델 (computable Hessian) | Full Hessian 추정 가능 → OBS (Ch2-02) 가 더 정확 |
| LLM (param ≫ 10^9) | Diagonal 가정의 Fisher 만 가능 — magnitude 와 거의 동일 효과 |
| Iterative pruning | 매 cycle 마다 saliency 재계산 (학습 후 H 변화) |
| Block-level / channel-level | Block 단위 saliency 합산 |

---

## ⚖️ 가정과 한계

- **Trained minimum** 가정 — fine-tune 직후가 아니면 $g \neq 0$ 가능, OBD 부정확.
- **Diagonal Hessian** — weight 간 strong 상관관계 (e.g., redundant filter pair) 시 wrong.
- **Fisher = Hessian** 등치는 NLL loss 의 expectation 일 때 — squared error 등에서는 보정 필요.
- Saliency 계산이 dataset 의존 — calibration set 의 representativeness 중요.
- **Single-shot vs iterative** — 한번에 많이 prune 시 부정확 (정리 1.4 의 cross term 누적).

---

## 📌 핵심 정리

$$
\boxed{s_i = \tfrac{1}{2} H_{ii} w_i^2 \quad \text{from} \quad \Delta L \approx \tfrac{1}{2}\sum_i H_{ii}(\Delta w_i)^2}
$$

| 가정 | 결과 |
|------|------|
| $g = 0$ (trained minimum) | 1차 항 소거 |
| $H = \mathrm{diag}(H_{ii})$ | weight 별 독립 saliency |
| $\Delta w_i = -w_i$ (prune to 0) | $\Delta L_i = \tfrac{1}{2}H_{ii}w_i^2$ |
| $H_{ii} \approx c$ | OBD ≈ Magnitude pruning |

> **핵심**: OBD 는 **2차 Taylor + diagonal Hessian + trained minimum** 의 직접 결과. Magnitude pruning 의 이론적 토대.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 학습된 모델에서 $w_1 = 0.1, H_{11} = 100, w_2 = 1.0, H_{22} = 0.5$. 어느 weight 를 먼저 prune?

<details>
<summary>해설</summary>

$s_1 = 0.5 \cdot 100 \cdot 0.01 = 0.5$, $s_2 = 0.5 \cdot 0.5 \cdot 1 = 0.25$. $s_2 < s_1$ → $w_2$ 먼저 prune. **Magnitude 만 보면 $w_1$ 을 prune 했을 것** — OBD 와 magnitude 가 다른 결정을 내리는 케이스. 곡률 큰 영역의 작은 weight 는 prune 시 loss 증가가 큼.
</details>

**문제 2 (심화)**: Fisher = Hessian 가정의 정당화를 derive 하라 (NLL loss 기준).

<details>
<summary>해설</summary>

$L = -\log p(y|x; w)$. $\nabla L = -\nabla \log p$. $H = \nabla^2 L = -\nabla^2 \log p$. **Fisher**: $F_{ij} = \mathbb{E}_y[\nabla \log p \cdot \nabla \log p^\top]$. **관계**: $\mathbb{E}_y[H] = F$ (under model). 즉 expectation 에서 동일. 단, 학습된 model 이 true distribution 과 다르면 (data 의 expectation 과 model 의 expectation 차이) 차이 발생 — Empirical Fisher.
</details>

**문제 3 (논문 비평)**: LLM 에서 OBD 가 magnitude pruning 대비 큰 이득이 없는 이유?

<details>
<summary>해설</summary>

(1) Diagonal Fisher 추정의 noise — 큰 모델에서 batch 노이즈 dominant. (2) Calibration set 작아 Fisher 부정확. (3) Pre-trained LLM 은 fully-trained minimum 가정 위반 가능 (특히 fine-tune 전). (4) Magnitude 가 weight 분포 (정규성) 가정 하 OBD 의 좋은 근사. → LLM 에서는 GPTQ 같은 layer-wise OBS-style (Ch3-04) 가 더 효과적.
</details>

---

<div align="center">

[◀ 이전 (Ch1-04. Hardware Co-design)](../ch1-foundations/04-hardware-codesign.md) · [📚 README](../README.md) · [다음 ▶ (02. Optimal Brain Surgeon)](./02-optimal-brain-surgeon.md)

</div>
