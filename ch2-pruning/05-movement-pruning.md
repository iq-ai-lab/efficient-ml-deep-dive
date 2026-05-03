# 05. Movement Pruning (Sanh 2020)

## 🎯 핵심 질문

- 왜 pre-trained LLM 에서 magnitude pruning 이 종종 sub-optimal 인가 — magnitude 큰 weight 가 fine-tuning 중 0 으로 향할 수 있음?
- Movement pruning 의 score $S = -\partial L/\partial w \cdot w$ 의 부호가 왜 "weight 가 0 에서 멀어지는지/가까워지는지" 를 측정하는가?
- 왜 이 기법이 **fine-tuning 중에 동시 적용** 되어야 효과적인가?
- BERT 같은 transfer learning 에서 magnitude pruning 대비 movement 의 우위는?

---

## 🔍 왜 Movement Pruning 이 LLM 시대에 등장했나

Magnitude pruning 의 가정: "큰 |w| = 중요한 weight". 그러나 pre-trained model 의 fine-tuning 시:

- Pre-train 시 큰 magnitude 가 된 weight 도, 새 task 에서는 0 으로 향할 수 있음.
- Pre-train 시 작았던 weight 가 new task 에 critical 할 수 있음.

**Movement pruning** 은 fine-tuning 중 weight 의 **이동 방향** 을 본다. 0 에서 멀어지면 (= task 에 활용됨) 보존, 0 으로 가까워지면 prune.

---

## 📐 수학적 선행 조건

- Magnitude Pruning (Ch2-03)
- Gradient · chain rule
- Pre-training & fine-tuning paradigm
- L0/L1 regularization

---

## 📖 직관적 이해

### Magnitude vs Movement

```
Pre-trained:  w = 0.5  (큰 magnitude)
              ↓ fine-tune
              w → 0.4 → 0.3 → 0.1 → 0.05    (0 으로 향함)
              
   Magnitude: keep (큰 |w|)         ← wrong
   Movement:  prune (이동 방향이 0 으로)  ← correct
   
Pre-trained:  w = 0.05  (작은 magnitude)
              ↓ fine-tune
              w → 0.1 → 0.3 → 0.7 → 1.2     (0 에서 멀어짐)
              
   Magnitude: prune (작은 |w|)              ← wrong
   Movement:  keep (이동 방향이 0 에서 멀어짐)  ← correct
```

### Score 의 정체: $-\nabla L \cdot w$

$\partial L/\partial w$ 와 $w$ 의 부호 곱:
- $-\partial L/\partial w \cdot w > 0$: gradient step 이 $w$ 를 0 에서 **멀어지게** 함 → keep
- $-\partial L/\partial w \cdot w < 0$: gradient step 이 $w$ 를 0 으로 **가까이** → prune

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Movement Score (per step)

매 step $t$ 에서:
$$
S^{(t)}_i = -\eta \cdot \partial L/\partial w_i \cdot w_i^{(t)}
$$

$\eta$: learning rate. Cumulative score (전체 fine-tuning):
$$
S_i = \sum_t -\partial L^{(t)}/\partial w_i \cdot w_i^{(t)}
$$

### 정의 5.2 — Movement Pruning Mask

Top-$k$ score 유지:
$$
M_i = \mathbf{1}[S_i \in \mathrm{top}_k(S)]
$$

$k = (1-s) \cdot d$, $s$ = sparsity.

### 정의 5.3 — Soft Movement (Differentiable)

Hard top-$k$ 대신 sigmoid + threshold:
$$
M_i = \sigma(S_i - \tau)
$$

학습 가능 — gradient 가 mask 를 통해 흐름.

### 정의 5.4 — Sanh 2020 의 Implementation

Score 를 별도 parameter 로 — fine-tune 시 weight 와 score 동시 학습:
$$
\tilde{w}_i = w_i \cdot \mathrm{topk}_K(S)_i
$$
$\nabla_{S_i} L$ 로 score update — STE-like (Ch3-03).

---

## 🔬 정리와 증명

### 정리 5.1 — Movement Score 의 미분 의미

$-\partial L/\partial w \cdot w$ 의 부호:
$$
\mathrm{sign}(-\partial L/\partial w \cdot w) = \mathrm{sign}(\Delta w \cdot w)
$$

(SGD 에서 $\Delta w = -\eta \partial L/\partial w$). 즉 score 는 **$|w|$ 의 변화율** 의 부호:
$$
\frac{d|w|}{dt} = \mathrm{sign}(w) \cdot \frac{dw}{dt} \propto -\mathrm{sign}(w) \cdot \partial L/\partial w \cdot \eta
$$

→ $-\partial L/\partial w \cdot w / |w|$ 의 부호 = $|w|$ 가 증가/감소 $\square$.

### 정리 5.2 — Movement vs Magnitude (Pre-trained 시 차이)

Pre-trained model $W_0$, task loss $L_T$.
- Magnitude: $|w_i|$ 만 — pre-train 결과만 반영
- Movement: $-\partial L_T/\partial w_i \cdot w_i$ — task-specific direction 반영

→ Movement 는 task-aware, Magnitude 는 task-agnostic.

### 정리 5.3 — Soft Movement 의 Gradient Flow

Sigmoid mask $\sigma(S_i - \tau)$ 에서:
$$
\partial L/\partial S_i = \partial L/\partial M_i \cdot \sigma'(S_i - \tau)
$$

$\sigma'$ 가 0 이 아니어서 score 학습 가능. 학습 후 hard mask $\mathbf{1}[\sigma > 0.5]$ 로 변환.

### 정리 5.4 — Movement 가 LLM 에서 유리한 이유

Pre-trained LLM 은 magnitude 분포가 task 와 무관 — magnitude pruning 의 "informative weight" 가정이 깨짐. Movement 는 task gradient 를 직접 본다 → fine-tune target 에 정렬된 weight 보존.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Cumulative Movement Score

```python
import torch
import torch.nn as nn

def movement_score(model, train_loader, n_steps=1000):
    """Fine-tuning 중 cumulative score 추적"""
    score = {n: torch.zeros_like(p) for n, p in model.named_parameters() 
             if 'weight' in n and p.dim() >= 2}
    opt = torch.optim.Adam(model.parameters(), lr=1e-4)
    crit = nn.CrossEntropyLoss()
    step = 0
    for x, y in train_loader:
        x, y = x.cuda(), y.cuda()
        opt.zero_grad(); loss = crit(model(x), y); loss.backward()
        for n, p in model.named_parameters():
            if n in score:
                score[n] += -p.grad.detach() * p.detach()
        opt.step()
        step += 1
        if step >= n_steps: break
    return score
```

### 실험 2 — Movement Pruning Mask

```python
def movement_prune(model, scores, sparsity=0.5):
    """Score 기반 top-k mask 적용"""
    all_s = torch.cat([s.flatten() for s in scores.values()])
    threshold = torch.quantile(all_s, sparsity)
    masks = {}
    for n, p in model.named_parameters():
        if n in scores:
            masks[n] = (scores[n] > threshold).float()
            p.data *= masks[n]
    return masks
```

### 실험 3 — Soft Movement (Learnable Mask)

```python
class SoftMovementLinear(nn.Module):
    """Score 를 learnable parameter 로"""
    def __init__(self, in_f, out_f):
        super().__init__()
        self.weight = nn.Parameter(torch.randn(out_f, in_f) * 0.01)
        self.score = nn.Parameter(torch.zeros(out_f, in_f))   # 초기 score = 0
        self.tau = 0.0   # threshold

    def forward(self, x):
        # Soft mask via sigmoid (학습 시) 또는 hard top-k (eval 시)
        if self.training:
            mask = torch.sigmoid(self.score - self.tau)
        else:
            k = int(self.score.numel() * 0.5)  # 50% sparsity 예
            thr = torch.kthvalue(self.score.flatten(), k).values
            mask = (self.score > thr).float()
        return torch.nn.functional.linear(x, self.weight * mask)

# Score 의 gradient: backward 가 자동으로 흐름 (sigmoid 미분 가능)
```

### 실험 4 — Magnitude vs Movement (BERT pruning 시뮬레이션)

```python
import copy

def compare_pruning_methods(pretrained, train_loader, val_loader, sparsity=0.5):
    # Magnitude
    m1 = copy.deepcopy(pretrained)
    fine_tune(m1, train_loader, epochs=3)
    magnitude_prune(m1, sparsity=sparsity)
    fine_tune(m1, train_loader, epochs=3)
    acc_mag = evaluate(m1, val_loader)

    # Movement
    m2 = copy.deepcopy(pretrained)
    scores = {n: torch.zeros_like(p) for n, p in m2.named_parameters() if p.dim() >= 2}
    # Fine-tune + accumulate score
    opt = torch.optim.Adam(m2.parameters(), lr=1e-4)
    for x, y in train_loader:  # 1-2 epoch
        opt.zero_grad(); loss = nn.functional.cross_entropy(m2(x), y); loss.backward()
        for n, p in m2.named_parameters():
            if n in scores: scores[n] += -p.grad * p
        opt.step()
    movement_prune(m2, scores, sparsity=sparsity)
    fine_tune(m2, train_loader, epochs=3)
    acc_mov = evaluate(m2, val_loader)
    return acc_mag, acc_mov
# Sanh 2020: BERT 60-90% sparsity 에서 Movement >> Magnitude
```

---

## 🔗 실전 활용

| 시나리오 | Movement vs Magnitude |
|---------|---------------------|
| BERT/GPT fine-tuning + pruning | Movement (Sanh 2020 실증) |
| 처음부터 학습 (no pre-train) | Magnitude (movement 의 score 가 noisy) |
| Vision pre-trained → custom task | Movement (특히 task 가 ImageNet 과 멀 때) |
| LLM continual learning | Movement (task drift 추적) |
| Quick prototyping | Magnitude (구현 간단) |

---

## ⚖️ 가정과 한계

- Score 가 **누적** — fine-tuning step 이 짧으면 noisy.
- Soft mask 의 sigmoid threshold $\tau$ 가 추가 hyperparameter.
- Pre-trained model 이 fine-tune 데이터와 비슷하면 magnitude 와 차이 작음.
- Cumulative score 의 gradient noise 처리 — Adam 같은 momentum 의 효과 분석 필요.
- Hardware speedup 은 unstructured magnitude 와 동일 한계 — N:M (Ch2-06) 으로 확장 가능하지만 score-based N:M 은 추가 연구 필요.

---

## 📌 핵심 정리

$$
\boxed{S_i = \sum_t -\partial L^{(t)}/\partial w_i \cdot w_i^{(t)} \quad ; \quad M_i = \mathbf{1}[S_i \in \mathrm{top}_k(S)]}
$$

| 측면 | Magnitude | Movement |
|------|----------|----------|
| 입력 | $|w|$ only | $w + \nabla L$ |
| Task awareness | X | ✓ |
| Pre-trained 적합성 | 보통 | 우월 |
| 구현 복잡도 | 매우 간단 | 중간 |
| 적용 시점 | post-training | during fine-tuning |

> **핵심**: Pre-trained LLM 의 task-specific pruning 은 magnitude 가 아닌 **task gradient 의 movement** 가 옳은 신호.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $w = 0.5$, fine-tuning 한 step 후 $\partial L/\partial w = 1.0$, $\eta = 0.01$. 새 $w$ 와 movement score?

<details>
<summary>해설</summary>

새 $w = 0.5 - 0.01 \cdot 1.0 = 0.49$ — 0 에 가까워짐 (magnitude 감소). Movement score = $-1.0 \cdot 0.5 = -0.5$ < 0 → prune candidate. Magnitude 는 여전히 큼 (0.49) 이지만 movement 가 prune signal 을 줌.
</details>

**문제 2 (심화)**: Soft movement 의 sigmoid mask 가 hard top-k 와 학습 dynamics 에서 어떻게 다른가?

<details>
<summary>해설</summary>

Sigmoid: 매 step gradient 가 score 를 update — score 가 점진적으로 confident → hard threshold 와 자연스러운 transition. Hard top-k: ranking 에 의해 binary, gradient 가 mask 를 통과 못 함 (STE 필요). Soft 는 score 의 **continuous learning** 이지만 inference 시 hard 로 변환 — 학습-추론 mismatch. Sanh 2020 은 두 방식 다 시도, soft 가 약간 우월.
</details>

**문제 3 (논문 비평)**: Movement pruning 이 magnitude 보다 항상 좋은가? 실패 케이스는?

<details>
<summary>해설</summary>

(1) **Fresh init + small dataset** — score noise dominant, magnitude 가 안전. (2) **Small fine-tune step** — score 누적 부족. (3) **Multi-task learning** — 한 task 의 movement 가 다른 task 와 충돌. (4) **Pre-trained model 이 이미 task 에 잘 맞으면** — magnitude 가 fine 하게 동작. Sanh 2020 도 BERT-base + GLUE 의 specific 실증 — 일반화는 task-by-task.
</details>

---

<div align="center">

[◀ 이전 (04. Lottery Ticket Hypothesis)](./04-lottery-ticket.md) · [📚 README](../README.md) · [다음 ▶ (06. Structured N:M Sparsity)](./06-structured-nm-sparsity.md)

</div>
