# 02. Optimal Brain Surgeon (Hassibi 1993)

## 🎯 핵심 질문

- Diagonal Hessian 가정 (OBD) 을 풀고 **full Hessian** 을 사용하면 saliency 와 pruning 절차가 어떻게 변하는가?
- $\Delta L_i = \tfrac{1}{2}\frac{w_i^2}{H^{-1}_{ii}}$ 의 closed-form 은 어떻게 도출되는가 — Lagrangian 으로 weight $w_i = 0$ 제약 하 quadratic minimization?
- 왜 OBS 는 prune 후 **나머지 weight 들도 optimal adjust** 하는가 — $\Delta w$ 의 closed-form?
- $H^{-1}$ 의 직접 inversion 이 비싼데 OBS 가 어떻게 incremental update 로 대응하는가?
- 왜 OBS 가 GPTQ (Ch3-04) 의 직접적 조상인가 — single-weight removal → single-column quantization 일반화?

---

## 🔍 왜 OBS 가 핵심인가

OBD (Ch2-01) 의 diagonal 가정은 **weight 간 상관관계 무시** 라는 큰 한계. Hassibi & Stork (1993) 은:

1. **Full Hessian** 사용 — cross term 정확히 처리
2. **Constrained optimization** 정식화 — "$w_i = 0$ 강제하면서 다른 weight 는 어떻게 조정?"
3. **Closed-form solution** — Lagrangian 으로 한 번에 풀이
4. **Remaining weights 의 optimal adjustment** — 일부 prune 후 다른 weight 의 fine-tune 없이 즉시 보상

이 4가지는 GPTQ 의 **column-wise Hessian-based update** 로 30년 후 LLM 에 부활합니다.

---

## 📐 수학적 선행 조건

- 다변수 미적분 (Taylor, gradient)
- Constrained optimization (Lagrangian, KKT)
- 선형 대수 (matrix inversion, Sherman-Morrison)
- (선행) OBD (Ch2-01)
- (선택) Calculus & Optimization Deep Dive

---

## 📖 직관적 이해

### 한 weight 를 0 으로, 나머지는 어떻게?

```
원래:    w = (w_1, w_2, w_3)        L = L_0
                ↓ prune w_2
OBD:    w' = (w_1, 0, w_3)         L_OBD = L_0 + ΔL_2 + ε (cross term)
                ↓
OBS:    w' = (w_1 + δ_1, 0, w_3 + δ_3)
              ⟵ optimal δ ⟶
                          L_OBS ≤ L_OBD (more accurate)
```

OBS 의 핵심: **prune 으로 인한 loss 증가를 다른 weight 가 즉시 보상**.

### 왜 Lagrangian?

"$w_i$ 를 정확히 0 으로" 는 equality constraint $e_i^\top \Delta w + w_i = 0$. Quadratic loss 의 constrained minimization → Lagrangian.

---

## ✏️ 엄밀한 정의

### 정의 2.1 — OBS Optimization Problem

Trained $w^*$ 에서 weight $i$ 를 0 으로 만들면서 loss 증가 최소화:
$$
\min_{\Delta w} \tfrac{1}{2} \Delta w^\top H \Delta w \quad \text{s.t.} \quad e_i^\top \Delta w + w_i = 0
$$

$e_i$: $i$-th standard basis vector. Constraint 는 $w_i^* + \Delta w_i = 0$ ↔ $\Delta w_i = -w_i^*$.

### 정의 2.2 — Closed-Form Solution

Lagrangian $\mathcal{L} = \tfrac{1}{2}\Delta w^\top H \Delta w + \lambda (e_i^\top \Delta w + w_i)$:

KKT:
$$
\nabla_{\Delta w} \mathcal{L} = H \Delta w + \lambda e_i = 0 \quad \Rightarrow \quad \Delta w = -\lambda H^{-1} e_i
$$

Constraint 대입:
$$
e_i^\top (-\lambda H^{-1} e_i) + w_i = 0 \quad \Rightarrow \quad \lambda = \frac{w_i}{[H^{-1}]_{ii}}
$$

따라서:
$$
\boxed{\Delta w = -\frac{w_i}{[H^{-1}]_{ii}} H^{-1} e_i}
$$

$\Delta w$ 의 $i$-th entry $= -w_i$ (정확히 prune), 나머지 entry 는 $-\frac{w_i}{[H^{-1}]_{ii}} [H^{-1}]_{ji}$ 로 update.

### 정의 2.3 — OBS Saliency

위 $\Delta w$ 대입한 loss 증가:
$$
\boxed{\Delta L_i = \tfrac{1}{2} \frac{w_i^2}{[H^{-1}]_{ii}}}
$$

OBD ($s = \tfrac{1}{2}H_{ii}w_i^2$) 와의 차이: $[H^{-1}]_{ii} \neq 1/H_{ii}$ (off-diagonal 영향).

### 정의 2.4 — Iterative OBS Procedure

```
loop:
    1. 모든 i 의 saliency Δ L_i 계산
    2. 가장 작은 saliency 의 weight i* 선택
    3. Δ w 적용 (i* 를 0 으로, 나머지 update)
    4. H^(-1) 업데이트 (incremental)
until 목표 sparsity 달성
```

---

## 🔬 정리와 증명

### 정리 2.1 — OBS Solution

OBS optimization 의 minimum 은 (정의 2.2 의 closed-form) + saliency $\Delta L_i = \tfrac{1}{2}w_i^2/[H^{-1}]_{ii}$.

**증명**: KKT 조건은 위에서 도출. Loss 증가 계산:
$$
\Delta L = \tfrac{1}{2}\Delta w^\top H \Delta w = \tfrac{1}{2} \cdot \frac{w_i^2}{[H^{-1}]_{ii}^2} \cdot e_i^\top H^{-1} H H^{-1} e_i
= \tfrac{1}{2} \cdot \frac{w_i^2}{[H^{-1}]_{ii}^2} \cdot [H^{-1}]_{ii} = \tfrac{1}{2}\frac{w_i^2}{[H^{-1}]_{ii}} \quad \square
$$

### 정리 2.2 — OBD ≤ OBS Accuracy

OBS 의 prediction 이 OBD 보다 항상 정확 (또는 동등):
$$
\Delta L_i^{\text{OBS}} \leq \Delta L_i^{\text{OBD}}
$$

**이유**: OBS 는 다른 weight 의 optimal adjustment 까지 고려 → 같은 prune 결과 (same $w_i = 0$) 에서 더 작은 loss.

**Diagonal $H$ 케이스**: $[H^{-1}]_{ii} = 1/H_{ii}$, $\Delta L_i^{\text{OBS}} = \tfrac{1}{2}H_{ii}w_i^2 = \Delta L_i^{\text{OBD}}$. 두 식 일치 → OBD 는 OBS 의 special case $\square$.

### 정리 2.3 — Sherman-Morrison 으로 H^{-1} Incremental Update

Weight $i$ 를 prune 후 row/column $i$ 를 제거한 $H'^{-1}$:
$$
[H'^{-1}]_{jk} = [H^{-1}]_{jk} - \frac{[H^{-1}]_{ji}[H^{-1}]_{ik}}{[H^{-1}]_{ii}}
$$

(Schur complement 형태). $O(d^2)$ update — full inversion $O(d^3)$ 회피.

### 정리 2.4 — OBS 의 GPTQ 일반화

OBS 의 single-weight constraint 를 **single-column quantization constraint** 로 일반화:
$$
\min_{\hat{W}} \tfrac{1}{2} \|W X - \hat{W} X\|_F^2 \quad \text{column-by-column,} \quad \text{quantizing column } i \text{ updates remaining columns}
$$

$H = X X^\top$ 를 사용한 column-wise OBS update — 이것이 GPTQ (Ch3-04) $\square$.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Toy 문제: 작은 quadratic

```python
import torch

# 3-dim quadratic L(w) = 0.5 w^T H w 의 minimum is w=0
H = torch.tensor([[1.0, 0.5, 0.1],
                  [0.5, 2.0, 0.3],
                  [0.1, 0.3, 1.5]])
w_star = torch.tensor([1.0, -0.5, 0.8])

# Prune w_2 (index 1) 시:
def obs_remove(H, w, idx):
    Hinv = torch.linalg.inv(H)
    delta_L = 0.5 * w[idx]**2 / Hinv[idx, idx]
    delta_w = -w[idx] / Hinv[idx, idx] * Hinv[:, idx]
    new_w = w + delta_w
    new_w[idx] = 0
    return new_w, delta_L.item()

new_w, dL = obs_remove(H, w_star, 1)
print(f"OBS Δ L = {dL:.4f}, new_w = {new_w}")
# OBD: 0.5 * H[1,1] * w[1]² = 0.25
# OBS: 0.5 * w[1]² / Hinv[1,1] — 더 작음 (off-diagonal compensation)
```

### 실험 2 — Hessian 추정 (작은 MLP)

```python
import torch.nn as nn
import torch.nn.functional as F

def empirical_hessian(model, loader, n_batches=10):
    """torch.autograd.functional.hessian 로 layer-wise H 계산"""
    # 큰 model 에서는 GPU memory 한계 — 1 layer 씩
    layer = model.fc1
    w = layer.weight.flatten()  # (d,)

    def loss_fn(w_flat):
        layer.weight.data = w_flat.reshape(layer.weight.shape)
        total = 0
        for x, y in loader:
            logits = model(x)
            total += F.cross_entropy(logits, y)
        return total / n_batches

    H = torch.autograd.functional.hessian(loss_fn, w)
    return H
```

### 실험 3 — OBS Pruning 절차

```python
def obs_prune_layer(W, H, sparsity=0.5):
    """Single layer 에서 OBS pruning"""
    W = W.flatten().clone()
    H_inv = torch.linalg.inv(H + 1e-6 * torch.eye(H.shape[0]))
    n_prune = int(W.shape[0] * sparsity)
    pruned_idx = []

    for _ in range(n_prune):
        # Compute saliency
        sal = 0.5 * W.pow(2) / H_inv.diag()
        sal[pruned_idx] = float('inf')  # 이미 pruned
        i = sal.argmin().item()
        # Update W (others adjusted)
        delta_w = -W[i] / H_inv[i, i] * H_inv[:, i]
        W = W + delta_w; W[i] = 0
        # Update H_inv (Sherman-Morrison)
        H_inv = H_inv - torch.outer(H_inv[:, i], H_inv[i, :]) / H_inv[i, i]
        pruned_idx.append(i)
    return W
```

### 실험 4 — OBD vs OBS Loss Drop 비교

```python
# 작은 MLP on MNIST
import copy
model_obs = MLP(); model_obd = MLP()
# ... 동일 학습 ...

# Layer 별로 OBS vs OBD apply
for layer_name in ['fc1', 'fc2']:
    H = empirical_hessian(model_obs, loader, layer=layer_name)
    fisher_diag = ...  # OBD 용
    
W_obs = obs_prune_layer(W_orig, H, sparsity=0.7)
W_obd = obd_prune_layer(W_orig, fisher_diag, sparsity=0.7)

# Test loss 비교
loss_obs = eval_loss(model_obs)
loss_obd = eval_loss(model_obd)
print(f"OBS Δ Loss = {loss_obs - loss_orig:.4f}")
print(f"OBD Δ Loss = {loss_obd - loss_orig:.4f}")
# OBS 가 더 작은 loss drop (high sparsity 에서 차이 명확)
```

---

## 🔗 실전 활용

| 시나리오 | OBS 적용 가능성 |
|---------|---------------|
| 작은 model (params < 10M) | Full Hessian 가능, 직접 OBS |
| 중간 model | Layer-wise OBS — 한 layer 씩 H 추정 |
| LLM (params > 1B) | Full H 불가, **layer-wise + column-wise** = GPTQ (Ch3-04) |
| Iterative pruning | 각 step 마다 H 재계산 (성능 ↑, 비용 ↑) |
| Block-level | 한 block 씩 OBS — channel pruning 으로 일반화 |

**역사적 의의**: 30년 동안 large model 에서 비실용적이었으나 **layer-wise + column-wise** 변형으로 GPTQ 부활 → INT4 LLM 표준.

---

## ⚖️ 가정과 한계

- **Trained minimum** 가정 — OBD 와 동일.
- **Quadratic approximation** — large pruning step 에서는 부정확 (iterative 필요).
- **Full Hessian** $O(d^2)$ memory — 1B params 면 4 PB. Layer-wise + column-wise 가 실용적.
- **Sequential prune** — 한 weight 씩 prune 시 $O(d^2)$ per step → 총 $O(d^3)$. Block 처리 (GPTQ 의 group quantization) 로 완화.
- **Loss landscape 의 non-convexity** — single quadratic 이 global 묘사 못 함.

---

## 📌 핵심 정리

$$
\boxed{\Delta L_i^{\text{OBS}} = \tfrac{1}{2}\frac{w_i^2}{[H^{-1}]_{ii}}, \quad \Delta w = -\frac{w_i}{[H^{-1}]_{ii}} H^{-1} e_i}
$$

| 측면 | OBD | OBS |
|------|-----|-----|
| Hessian | diagonal | full |
| Saliency | $\tfrac{1}{2}H_{ii}w_i^2$ | $\tfrac{1}{2}w_i^2/[H^{-1}]_{ii}$ |
| 다른 weight 조정 | X | ✓ closed-form |
| 비용 (per prune) | $O(d)$ | $O(d^2)$ |
| LLM 적용 | 약함 | GPTQ 로 부활 (Ch3-04) |

> **핵심**: OBS = OBD + remaining weights 의 optimal adjustment + full Hessian. **GPTQ 의 직접 조상**.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $H = \begin{pmatrix} 2 & 1 \\ 1 & 2 \end{pmatrix}$, $w = (1, 1)$. $w_1$ prune 시 OBD 와 OBS 의 saliency 비교.

<details>
<summary>해설</summary>

OBD: $\tfrac{1}{2} H_{11} w_1^2 = 1$. OBS: $H^{-1} = \tfrac{1}{3}\begin{pmatrix} 2 & -1 \\ -1 & 2 \end{pmatrix}$, $[H^{-1}]_{11} = 2/3$. OBS saliency $= \tfrac{1}{2} \cdot 1 / (2/3) = 0.75$. OBS 가 작음 — $w_2$ 가 $-(-1/3)/(2/3) \cdot 1 = 0.5$ 만큼 증가하여 보상.
</details>

**문제 2 (심화)**: GPTQ 가 OBS 를 어떻게 LLM 에 적용 가능하게 만들었는지 layer-wise 와 column-wise 의 두 trick 으로 설명.

<details>
<summary>해설</summary>

(1) **Layer-wise**: 전체 model 의 H 대신 layer 별로 — $H = XX^\top$ 사용 (input activation 의 covariance). 즉 layer output 의 reconstruction loss $\|WX - \hat{W}X\|^2$ 에 대한 Hessian. (2) **Column-wise**: weight matrix 의 column 단위 quantization → 각 column 양자화 후 나머지 column update. 두 trick 으로 $O(d^2)$ → $O(\text{column}^2)$ + $O(\text{layer count})$ — 1B model 도 single GPU 에서 수 시간.
</details>

**문제 3 (논문 비평)**: OBS 가 wrong direction 의 update 를 할 수 있는 케이스?

<details>
<summary>해설</summary>

(1) Hessian 추정 noise — small batch 의 H 가 noisy → wrong $H^{-1}$. (2) Loss landscape 의 non-quadratic — $\Delta w$ 가 크면 quadratic 근사 위반, 실제로 loss 증가 가능. (3) Trained minimum 위반 — fine-tune 부족 시 $g \neq 0$, Lagrangian KKT 자체가 wrong. **Iterative + small step + 매번 H 재계산** 이 안전 — GPTQ 도 group 별로 sequential.
</details>

---

<div align="center">

[◀ 이전 (01. Optimal Brain Damage)](./01-optimal-brain-damage.md) · [📚 README](../README.md) · [다음 ▶ (03. Magnitude Pruning)](./03-magnitude-pruning.md)

</div>
