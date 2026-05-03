# 04. Lottery Ticket Hypothesis (Frankle & Carbin 2019)

## 🎯 핵심 질문

- Lottery Ticket Hypothesis 의 정확한 statement 는? "Dense network 안에 winning subnetwork 가 존재한다" 라는 직관의 수학적 정식화는?
- 왜 winning ticket 발견에 **iterative magnitude pruning + reset to original initialization** 이 필요한가?
- Random initialization 으로 retrain 하면 왜 회복 불가능한가 — initialization 자체가 informative prior 인가?
- 이 가설이 magnitude pruning + iterative 의 이론적 정당화를 어떻게 제공하는가?

---

## 🔍 왜 LTH 가 Pruning 의 새 frame 인가

LTH 이전: pruning 은 "모델을 작게 만드는 후처리". LTH 이후: pruning 은 **"original network 에 숨어있던 sparse trainable subnetwork 발견"**. 이는:

1. **Initialization 의 정보량** — random init 자체가 task-relevant prior.
2. **IMP 의 정당화** — 점진적 pruning + reset 이 이 subnetwork 발견의 표준 절차.
3. **Sparse training** 의 가능성 — 처음부터 sparse 로 학습 (RigL, SET).
4. **Model size 의 의미 재고** — 큰 모델의 가치는 "winning ticket 후보가 많음".

---

## 📐 수학적 선행 조건

- Magnitude Pruning (Ch2-03)
- Initialization theory (선택, Glorot/Kaiming)
- Loss landscape 의 connectivity (선택)

---

## 📖 직관적 이해

### "복권 추첨" 비유

```
Dense network = 복권 1억 장 통째로 사기
                ↓
Pruning = 당첨 복권 식별 (magnitude 큰 weight)
                ↓
Reset to init = 처음 산 복권으로 돌아가기
                ↓
Retrain = 그 복권만 들고 학습 → 1억 장 짜리와 같은 성능
                
"복권을 새로 사면 (random init) 당첨 안 됨"
```

이 비유가 통하는 이유: **dense init 자체가 winning ticket 의 "추첨 결과"** 를 결정.

### IMP 의 흐름

```
Step 1: dense network W_0 → train → W_T (trained dense)
Step 2: magnitude prune W_T → mask M (e.g., 20% remove)
Step 3: W_0 ⊙ M  ← 원래 init 으로 reset, mask 유지
Step 4: 다시 학습 → 이게 winning ticket

이걸 K round 반복: M_1, M_2, ..., M_K (점증 sparsity)
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Lottery Ticket Hypothesis (Frankle & Carbin 2019)

Dense network $f(x; W_0)$ 에서:
$$
\exists \text{ mask } M \in \{0,1\}^d \text{ with } \|M\|_0 \ll d
$$
such that training $f(x; W_0 \odot M)$ from scratch (using $W_0$, not random init) reaches accuracy comparable to or better than the dense network in similar training time.

### 정의 4.2 — Winning Ticket

위 조건을 만족하는 mask $M$ 과 그 sparse subnetwork $f(\cdot; W_0 \odot M)$.

### 정의 4.3 — Iterative Magnitude Pruning with Reset (IMP-Reset)

```
W ← W_0
W ← train(W, T epochs) → W_T
M_1 ← magnitude_mask(W_T, sparsity s_1)
W ← W_0 ⊙ M_1                    # ← reset
W ← train(W, T epochs) → W_T'
M_2 ← magnitude_mask(W_T', sparsity s_2)
W ← W_0 ⊙ M_2                    # ← reset 매 round
... 
return W_0 ⊙ M_K
```

### 정의 4.4 — Stable Lottery Ticket (Frankle 2020)

큰 모델 (ResNet-50, BERT) 에서는 정확히 $W_0$ 가 아니라 **early-stage weight $W_k$ ($k$ ≪ T)** 으로 reset 해야 winning ticket 발견 — "rewinding to early phase".

---

## 🔬 정리와 증명

### 정리 4.1 — Random Init 으로 Retrain 시 Failure

같은 mask $M$ 을 random init $W_0' \neq W_0$ 에 적용하면 dense baseline 대비 큰 acc drop.

**증명 sketch (empirical, Frankle 2019)**: ResNet-20 + CIFAR-10 의 IMP 결과:
- $W_0 \odot M$ (winning ticket): 90% sparsity 에서 acc 보존
- $W_0' \odot M$ (random init + same M): 90% sparsity 에서 큰 drop

→ mask 만으로는 부족, **specific init 과의 조합** 필요 $\square$.

### 정리 4.2 — Iterative > One-Shot for Winning Tickets

IMP 가 one-shot pruning + reset 보다 더 좋은 winning ticket 발견.

**해석**: one-shot 90% prune 은 noise 큼. Iterative 의 점진적 sparsity 가 mask 의 quality 향상.

### 정리 4.3 — Lottery Ticket 의 일반화

LTH 가 ResNet, VGG, BERT, GPT 등 다양한 architecture 에서 성립. NLP 의 BERT lottery (Chen 2020) 도 확인.

### 정리 4.4 — Stable LTH 와 Linear Mode Connectivity (Frankle 2020)

큰 모델에서는 early-stage rewinding 이 필요. 그 이유: 학습 초반의 SGD trajectory 가 "linear mode connectivity" 를 가지면 그 시점부터 winning ticket 가능.

---

## 💻 PyTorch 구현 검증

### 실험 1 — IMP-Reset 구현

```python
import torch
import torch.nn as nn
import copy

def imp_reset(model_class, train_fn, val_fn, n_rounds=10, target_sparsity=0.95,
              T_epochs=30, init_seed=42):
    """
    Lottery Ticket: W_0 저장 → train → prune → reset → train → ...
    """
    torch.manual_seed(init_seed)
    model = model_class().cuda()
    W_0 = {n: p.detach().clone() for n, p in model.state_dict().items()}  # 원본 init 저장

    sparsity_schedule = [1 - (1 - target_sparsity) ** (i/n_rounds) for i in range(1, n_rounds+1)]

    for round_idx, s in enumerate(sparsity_schedule):
        # 1. Train
        train_fn(model, epochs=T_epochs)

        # 2. Compute mask via magnitude
        all_w = torch.cat([p.detach().abs().flatten() 
                          for n, p in model.named_parameters() if 'weight' in n and p.dim() >= 2])
        thr = torch.quantile(all_w, s)
        mask = {n: (p.abs() > thr).float() 
                for n, p in model.named_parameters() if 'weight' in n and p.dim() >= 2}

        # 3. Reset to W_0, apply mask
        model.load_state_dict(W_0)
        for n, m in mask.items():
            model.state_dict()[n].data *= m

        acc = val_fn(model)
        print(f"Round {round_idx+1}: sparsity={s:.3f}, acc after reset+train={acc:.4f}")

    return model, mask
```

### 실험 2 — Random Init 비교 (Negative Control)

```python
def random_reinit_test(model, mask, train_fn, val_fn, T_epochs=30):
    """Winning ticket 의 mask 를 random init 에 적용 → 성능 회복 안 됨 검증"""
    new_model = copy.deepcopy(model)
    # Re-initialize randomly (다른 seed)
    for n, p in new_model.named_parameters():
        if p.dim() >= 2: nn.init.kaiming_normal_(p)
    # Apply same mask
    for n, m in mask.items():
        new_model.state_dict()[n].data *= m
    train_fn(new_model, epochs=T_epochs)
    return val_fn(new_model)
```

### 실험 3 — Stable LTH (early-stage rewinding)

```python
def imp_with_rewinding(model_class, train_fn, val_fn, rewind_step=500,
                       n_rounds=10, target_sparsity=0.95):
    """W_0 대신 train step k 의 weight 로 reset"""
    model = model_class().cuda()
    # Train for `rewind_step` iterations to get W_k
    train_fn(model, iterations=rewind_step)
    W_rewind = {n: p.detach().clone() for n, p in model.state_dict().items()}

    # Continue training fully
    train_fn(model, epochs=30)

    sparsity_schedule = [1 - (1 - target_sparsity) ** (i/n_rounds) for i in range(1, n_rounds+1)]
    for s in sparsity_schedule:
        # Magnitude mask
        all_w = torch.cat([p.detach().abs().flatten() for n, p in model.named_parameters() if p.dim() >= 2])
        thr = torch.quantile(all_w, s)
        # Reset to W_rewind, apply mask
        model.load_state_dict(W_rewind)
        for n, p in model.named_parameters():
            if p.dim() >= 2: p.data *= (p.abs() > thr).float()
        train_fn(model, epochs=30)
    return model
```

### 실험 4 — Sparsity vs Accuracy Curve

```python
import matplotlib.pyplot as plt

# IMP rounds 마다 (sparsity, acc) 기록
sparsities = [0.2, 0.4, 0.6, 0.8, 0.9, 0.95, 0.98]
acc_winning = []   # winning ticket
acc_random = []    # random init + mask

for s in sparsities:
    model_w, mask = imp_reset(MLP, train_fn, val_fn, target_sparsity=s)
    acc_winning.append(val_fn(model_w))
    acc_random.append(random_reinit_test(model_w, mask, train_fn, val_fn))

plt.plot(sparsities, acc_winning, '-o', label='Winning ticket (W_0 reset)')
plt.plot(sparsities, acc_random, '-x', label='Random init + same mask')
plt.xlabel('Sparsity'); plt.ylabel('Test Acc')
plt.legend(); plt.title('Lottery Ticket Hypothesis')
# winning ticket 은 sparsity 95% 까지도 dense 와 비슷, random 은 큰 drop
```

---

## 🔗 실전 활용

| 시나리오 | LTH 적용 |
|---------|----------|
| Sparse training from scratch | Winning ticket 미리 발견 → 작은 model 로 학습 |
| Production model 압축 | IMP-Reset 의 충분한 retrain → high sparsity |
| Architecture search | LTH 가 architecture 의 잠재력 측정 |
| Generalization 연구 | "큰 model 의 essence 가 sparse subnetwork 인가" 의 실증 |
| LLM | Stable LTH 가 BERT/GPT 의 일부 layer 에서 성립 (Chen 2020) |

---

## ⚖️ 가정과 한계

- LTH 의 winning ticket **발견 비용** — full IMP 는 dense 학습의 K× ($K$ rounds).
- Architecture / dataset / hyperparameter 에 민감 — 같은 setup 에서만 재현.
- **Sparse training** 으로 직접 가지 않음 — IMP 자체는 dense 학습 사용. RigL, SET 같은 dynamic sparse 와 별개.
- **Stable LTH 의 rewinding step** 결정이 hyperparameter — 너무 작으면 random init 과 다름없고, 너무 크면 winning ticket 너무 일찍 결정.
- **Generalization 의 의미** — LTH 의 sparse subnetwork 가 OOD 에서도 robust 한지 unclear.

---

## 📌 핵심 정리

$$
\boxed{\exists\, M \in \{0,1\}^d : f(x; W_0 \odot M) \text{ trains to dense-equivalent accuracy}}
$$

| 단계 | 역할 |
|------|------|
| Dense train | Magnitude 기반 mask 발견 |
| Magnitude mask | Winning weights 식별 |
| **Reset to $W_0$** | Init 의 informative prior 활용 |
| Iterative | 점진적 sparsity 로 mask 정확도 ↑ |
| Stable rewinding | 큰 model 에서 early-stage $W_k$ |

> **핵심**: Pruning 의 기적은 **mask + initialization 의 조합** — random init 으로는 같은 mask 도 안 됨.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: ResNet-20 의 winning ticket 을 0% sparsity (dense) 에서 시작하여 90% 까지 IMP-Reset 으로 발견하려면 총 학습 epoch 수는?

<details>
<summary>해설</summary>

10 rounds × 30 epoch each = 300 epoch (dense baseline 30 epoch 의 10×). LTH 의 큰 비용. 단, 한번 발견된 winning ticket 은 sparse 로 deploy — 추론 시 작음.
</details>

**문제 2 (심화)**: Stable LTH (early-stage rewinding) 의 정당화를 loss landscape 의 linear mode connectivity 로 설명.

<details>
<summary>해설</summary>

학습 trajectory 의 두 시점 $W_a, W_b$ 가 같은 loss valley 안에 있으면 (linear path 의 loss 가 valley 깊이 이상으로 안 올라가면) **mode-connected**. 학습 초반 (k step) 까지의 SGD trajectory 가 linear mode connectivity 의 basin 결정 → 그 시점 $W_k$ 부터 sparse mask 적용해도 같은 basin 안에서 학습 가능. $W_0$ 는 너무 random — 다른 basin 으로 가버림. Frankle 2020 의 핵심 통찰.
</details>

**문제 3 (논문 비평)**: LTH 가 sparse training (RigL, SET) 의 motivation 으로 자주 인용되지만 직접 정당화하지 않는 이유?

<details>
<summary>해설</summary>

LTH 는 **존재 증명** — winning ticket 이 있다는 것만 보임, 발견 절차는 IMP (dense 학습 필요). RigL/SET 는 **sparse from scratch** — dense 학습 없이 sparse subnet 학습. RigL 이 LTH 의 winning ticket 만큼 좋은 성능 내려면 sparse mask 의 dynamic update + careful init scheme 필요. 즉 LTH 는 "가능하다" 의 증명, sparse training 은 "효율적으로 발견하자" 의 다른 절차.
</details>

---

<div align="center">

[◀ 이전 (03. Magnitude Pruning)](./03-magnitude-pruning.md) · [📚 README](../README.md) · [다음 ▶ (05. Movement Pruning)](./05-movement-pruning.md)

</div>
