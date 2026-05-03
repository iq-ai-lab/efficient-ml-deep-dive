# 03. Magnitude Pruning과 Iterative vs One-Shot

## 🎯 핵심 질문

- Magnitude pruning ($|w|$ 기반) 이 OBD 의 어떤 가정 ($H \approx cI$) 에서 나오는 특수 케이스인가?
- 왜 **iterative magnitude pruning (IMP)** 이 one-shot pruning 보다 같은 sparsity 에서 더 좋은 accuracy 를 내는가?
- Han 2015 의 Deep Compression 에서 magnitude pruning + retraining 이 어떻게 9× 압축에서도 acc 유지하는가?
- Unstructured (개별 weight) vs structured (channel/filter) pruning 의 hardware 효과 차이는?

---

## 🔍 왜 Magnitude Pruning 이 실전 표준인가

OBD/OBS 의 우월성에도 불구하고, 실전에서는 **magnitude pruning 이 가장 널리 쓰입니다**. 이유:

1. **계산 비용** — Hessian 계산 없음, $O(d)$ for sorting.
2. **Robustness** — Hessian 추정 noise 영향 없음.
3. **Iterative + Retraining** — small step 의 누적이 H 정보 부재를 보완.
4. **LLM 같은 거대 모델** 에서 OBD/OBS 의 Hessian 부정확 → magnitude 가 더 stable.

이 문서는 magnitude pruning 의 이론적 정당화와 iterative 의 효과를 분석합니다.

---

## 📐 수학적 선행 조건

- OBD (Ch2-01) — magnitude 가 OBD 의 어떤 case 인지
- 통계 기초: weight 분포의 Gaussian 가정
- (선택) Lottery Ticket Hypothesis (Ch2-04) — IMP 의 init 의존성

---

## 📖 직관적 이해

### Magnitude = "사용되지 않는 weight"

학습된 model 에서:
- 큰 $|w|$: 강한 영향을 미치는 connection
- 작은 $|w|$: model 이 "거의 사용하지 않는" connection — 안전하게 제거 가능

이는 **regularization 의 효과** — L2 weight decay 가 안 쓰는 weight 를 0 근처로 수렴시킴.

### Iterative vs One-Shot

```
Sparsity 0% ─→ 50% (one-shot)
              위험: 한번에 많이 잘라 acc 큰 drop
              "큰 가지를 한번에 자르는 격"

Sparsity 0% ─→ 10% ─→ 20% ─→ ... ─→ 50% (iterative)
              안전: 매 step 작게 prune, retrain 으로 보상
              "작은 가지를 점진적으로 자르고 새 잎 자라게"
```

**Lottery Ticket** (Ch2-04) 은 iterative pruning 의 메커니즘 — sparse subnetwork 가 fully-trained 만큼 학습 가능.

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Magnitude Pruning

Sparsity $s \in [0, 1]$ 에서:
$$
M_i = \mathbf{1}[|w_i| > \tau], \quad \tau = \mathrm{quantile}(\{|w_i|\}, s)
$$
$$
\tilde{w} = w \odot M
$$

### 정의 3.2 — Iterative Magnitude Pruning (IMP)

```
W_0 ← initial weights
W_T ← train(W_0, T epochs)         # full training
for k = 1, 2, ..., K:               # K rounds
    M_k ← magnitude_mask(W_T, sparsity=s_k)   # 점진적 sparsity
    W ← W_T ⊙ M_k                   # apply mask
    W ← train(W, T_k epochs)        # retrain (or finetune)
return W ⊙ M_K
```

각 round 의 sparsity $s_k$ 는 점증 (e.g., 20%, 40%, 60%, 80%).

### 정의 3.3 — Unstructured vs Structured

**Unstructured**: 개별 $w_i$ 단위 — irregular sparsity pattern.

**Structured (channel/filter)**: $W \in \mathbb{R}^{C_o \times C_i \times \cdots}$ 의 $C_o$ 단위 (filter) 또는 $C_i$ 단위 (channel) 로 통째 0. Hardware 친화적.

---

## 🔬 정리와 증명

### 정리 3.1 — Magnitude = OBD 의 Special Case

$H_{ii} \approx c$ (모든 $i$ 에 동일 상수) 가정 시 OBD saliency $s_i = \tfrac{c}{2}w_i^2$ 의 ranking 이 $|w_i|$ 와 동일.

**증명**: $f(x) = x^2$ 이 $x \geq 0$ 에서 단조증가 → $|w_i|$ 의 ranking = $w_i^2$ 의 ranking $\square$.

**해석**: weight 분포가 isotropic (모든 방향 동일 곡률) 일 때 magnitude 가 optimal saliency.

### 정리 3.2 — Iterative > One-Shot (Empirical)

**Han 2015** 실험: AlexNet 에서 sparsity 89% 일 때 one-shot 은 6% acc drop, iterative + retrain 은 0.4% drop. 차이의 이유:

1. **Loss landscape 의 비-quadratic** — 큰 step 은 Taylor 근사 위반.
2. **Retraining 의 보상** — pruning 후 fine-tune 이 다른 weight 를 재배치.
3. **점진적 weight 분포 변화** — magnitude 작은 weight 가 작아질 시간.

### 정리 3.3 — Structured Pruning 의 Hardware Speedup

Channel pruning ($C_o$ 의 $r$ 비율 제거) 시:
$$
\text{FLOPs reduction} = \text{exact } r \quad (\text{dense GEMM 의 size 자체 축소})
$$

Wall-clock speedup ≈ FLOPs reduction (Tensor Core dense 사용 가능). Unstructured 는 종종 1.5× 미만 (Ch1-04 참조).

### 정리 3.4 — Lottery Ticket Hypothesis (Frankle 2019, Ch2-04 미리보기)

IMP 에서 발견된 sparse subnetwork 를 **original initialization $w_0$ 으로 reset** 하고 retrain 시 fully-trained 와 동등 또는 우월. **Magnitude pruning + iterative + reset** 의 조합 → "winning ticket" 발견.

이는 magnitude pruning 이 단순히 "안 쓰는 weight" 가 아니라 **initialization 의 informative subset** 을 발견한다는 시각.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Magnitude Pruning 구현

```python
import torch
import torch.nn as nn

def magnitude_prune_global(model, sparsity=0.5):
    """전 layer 통합 ranking → global threshold"""
    all_w = []
    for n, p in model.named_parameters():
        if 'weight' in n and p.dim() >= 2:
            all_w.append(p.detach().abs().flatten())
    all_w = torch.cat(all_w)
    threshold = torch.quantile(all_w, sparsity)
    
    masks = {}
    for n, p in model.named_parameters():
        if 'weight' in n and p.dim() >= 2:
            mask = (p.abs() > threshold).float()
            p.data *= mask
            masks[n] = mask
    return masks

def magnitude_prune_layerwise(model, sparsity=0.5):
    """Layer 별 sparsity 적용"""
    masks = {}
    for n, p in model.named_parameters():
        if 'weight' in n and p.dim() >= 2:
            thr = torch.quantile(p.abs().flatten(), sparsity)
            masks[n] = (p.abs() > thr).float()
            p.data *= masks[n]
    return masks
```

### 실험 2 — Iterative Magnitude Pruning (IMP) 절차

```python
def imp(model, train_fn, val_fn, target_sparsity=0.9, n_rounds=10, retrain_epochs=10):
    """
    target_sparsity 까지 점진적 pruning + retraining
    """
    sparsity_schedule = [1 - (1 - target_sparsity) ** (i / n_rounds) for i in range(1, n_rounds+1)]
    history = []

    train_fn(model, epochs=20)  # full pre-training
    for round_idx, s in enumerate(sparsity_schedule):
        masks = magnitude_prune_global(model, sparsity=s)
        # Re-train with masks (frozen 0)
        for epoch in range(retrain_epochs):
            train_fn(model, epochs=1, masks=masks)  # masks 적용 매 step
        acc = val_fn(model)
        history.append((s, acc))
        print(f"Round {round_idx+1}: sparsity={s:.2f}, acc={acc:.4f}")
    return history
```

### 실험 3 — One-Shot vs Iterative 비교

```python
import copy

def compare_one_shot_vs_iterative(base_model, target_sparsity=0.9):
    # One-shot
    m1 = copy.deepcopy(base_model)
    magnitude_prune_global(m1, sparsity=target_sparsity)
    train(m1, epochs=20)  # retrain once
    acc_oneshot = evaluate(m1)

    # Iterative (10 rounds)
    m2 = copy.deepcopy(base_model)
    imp(m2, train_fn, val_fn, target_sparsity=target_sparsity, n_rounds=10)
    acc_iter = evaluate(m2)

    return acc_oneshot, acc_iter
# 일반적으로 iterative 가 1-3% 우월 (high sparsity 에서)
```

### 실험 4 — Structured (Channel) Pruning

```python
def channel_prune_conv(conv_layer, prune_ratio=0.3):
    """Conv layer 에서 output channel 단위 pruning"""
    W = conv_layer.weight  # (C_o, C_i, k, k)
    # Channel importance: L1-norm of each filter
    importance = W.abs().sum(dim=(1, 2, 3))  # (C_o,)
    n_keep = int(W.shape[0] * (1 - prune_ratio))
    _, keep_idx = importance.topk(n_keep)
    
    new_W = W[keep_idx]      # (C_o', C_i, k, k)
    new_layer = nn.Conv2d(W.shape[1], n_keep, W.shape[2:], 
                          stride=conv_layer.stride, padding=conv_layer.padding)
    new_layer.weight.data = new_W
    return new_layer, keep_idx
# 다음 layer 의 input channel 도 keep_idx 로 정렬 — full network 의 graph rewriting
```

---

## 🔗 실전 활용

| 시나리오 | 추천 |
|---------|------|
| 빠른 prototyping | Magnitude (one-shot) — 즉시 적용 가능 |
| Production accuracy critical | IMP — 점진적, 안정적 |
| Mobile deployment | Channel/filter pruning — wall-clock speedup |
| Sparse Tensor Core 활용 | N:M (Ch2-06) — 정확히 2× speedup |
| LLM | Magnitude per-layer + iterative + KD (Ch4) 보조 |
| 학습 중 dynamic | Movement pruning (Ch2-05) — fine-tune 친화 |

---

## ⚖️ 가정과 한계

- Magnitude $\propto$ saliency 가정은 $H \approx cI$ 에서만 정확 — 실제 NN 에서 종종 위배.
- Layer 별 sparsity 가 다를 때 global threshold 가 일부 layer 에서 critical weight 를 prune 가능 (Han 2015 의 layer-wise sensitivity 측정).
- Iterative 의 retrain epoch 비용 — 총 학습 시간 2-3× 증가.
- One-shot 후 retrain vs iterative + retrain 의 wall-clock cost 차이.
- **Pruning 의 lottery effect** — 같은 sparsity 도 다른 mask 가 다른 결과 (Ch2-04 의 winning ticket).

---

## 📌 핵심 정리

$$
\boxed{M_i = \mathbf{1}[|w_i| > \tau_s] \quad \text{with} \quad \tau_s = \mathrm{quantile}(|w|, s)}
$$

| 측면 | One-shot | Iterative (IMP) |
|------|---------|----------------|
| 절차 | 1번 prune + retrain | $K$ rounds, 점증 sparsity |
| Acc (high sparsity) | 더 떨어짐 | 더 보존 |
| Wall-clock | 빠름 | $K \times$ |
| 이론 | OBD ($H = cI$) | LTH (winning ticket) |

> **핵심**: Magnitude = OBD 의 isotropic Hessian 케이스. **Iterative + retrain** 이 high sparsity 의 표준.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 1024×1024 weight matrix 에서 magnitude pruning 90% 시 nonzero 개수와 storage (CSR format)?

<details>
<summary>해설</summary>

Nonzero $= 1024^2 \cdot 0.1 = 104{,}858$. CSR: value (FP32 4B) + col index (log2(1024) = 10b → 2B) + row pointer ($\sim$ 1024). Total $\approx 104858 \cdot 6 \approx 630$ KB. 원본 $4$ MB → 6.3× 압축. Index overhead 가 무시 못할 비중. 90% sparsity 도 dense FP16 (2MB) 와 비슷한 storage — INT8 로 quantize 까지 결합해야 진정한 압축.
</details>

**문제 2 (심화)**: Iterative pruning 의 sparsity schedule 에서 linear ($s_k = k/K$) vs exponential ($s_k = 1 - (1-s_K)^{k/K}$) 의 trade-off?

<details>
<summary>해설</summary>

**Linear**: 매 round 같은 absolute increment — 초반에 큰 비율의 weight 한번에 제거 (e.g., 0% → 10% 는 100% 의 weight 중 10% 제거). **Exponential** (또는 polynomial): 초반 천천히, 후반 빠르게 — high sparsity 에서 안전. **선택**: Han 2015, Frankle 2019 모두 exponential — 초반의 작은 step 이 안정성 ↑. Trade-off: round 수 늘리면 정확도 ↑ but training cost.
</details>

**문제 3 (논문 비평)**: "Magnitude pruning 90% 도 acc 거의 안 떨어진다" 의 함정?

<details>
<summary>해설</summary>

(1) **Layer 의존성** — 일부 layer (first conv, last fc) 는 sparsity 50% 도 치명적. Global pruning 시 이를 무시하면 acc drop 큼. (2) **Retrain epoch 의 비용** — "acc 안 떨어짐" 의 비용은 추가 학습 시간 (often 2-3× original). (3) **Hardware 효과 부재** — 90% sparsity 도 unstructured 면 wall-clock 1.5× 미만. (4) **Generalization gap** — train acc 보존이 test acc 보존을 의미하지 않음 (특히 OOD). N:M structured (Ch2-06) + KD (Ch4) + Quantization (Ch3) 으로 hardware ROI + acc 동시 확보가 표준.
</details>

---

<div align="center">

[◀ 이전 (02. Optimal Brain Surgeon)](./02-optimal-brain-surgeon.md) · [📚 README](../README.md) · [다음 ▶ (04. Lottery Ticket Hypothesis)](./04-lottery-ticket.md)

</div>
