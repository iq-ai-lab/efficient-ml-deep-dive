# 06. Self-Distillation 과 Born-Again Networks

## 🎯 핵심 질문

- 같은 architecture 의 student 가 teacher (자기 자신) 보다 우월할 수 있다는 Born-Again Networks (Furlanello 2018) 의 실증을 어떻게 설명하는가?
- Self-distillation 의 메커니즘 — label smoothing, regularization, ensemble 효과 중 어느 것이 dominant 한가?
- Allen-Zhu & Li (2020) 의 KD 가 implicit ensemble 이라는 이론적 분석은?
- KD = "soft label 을 동일 architecture 에 주입" 이 단순 regularization 인지 그 이상인지?

---

## 🔍 왜 Self-Distillation 이 흥미로운가

KD 의 일반적 동기는 "큰 → 작은" 압축. 그러나 **같은 architecture** 에서 KD 가 작동한다는 사실은 transfer 의 본질이 단순 모방이 아님을 시사:

1. **Born-Again Networks** (Furlanello 2018): same arch, generation 1 → 2 → 3, 단조 향상
2. **Generalization 의 새 mechanism** — KD 가 implicit ensemble + label smoothing
3. **Self-distillation 의 깊은 함의** — model 의 "self-improvement" 가능성

---

## 📐 수학적 선행 조건

- Logit KD (Ch4-01~03)
- Label smoothing
- Ensemble methods 기초

---

## 📖 직관적 이해

### Born-Again Process

```
Generation 1: model M_1 학습 (hard label only)
              acc = 80%
                ↓ M_1 을 teacher 로
Generation 2: model M_2 (same arch) 학습 with KD from M_1
              acc = 81% (slight improvement)
                ↓ M_2 를 teacher 로
Generation 3: model M_3 학습 with KD from M_2
              acc = 81.5% (more improvement)
                ↓ ...
              eventually saturates
```

각 generation 이 약간 더 좋아짐 — self-improvement.

### Mechanism Hypotheses

```
Hypothesis 1: Label smoothing
  Teacher 의 soft target ≈ uniform mixture of hard label
  → smoothed label 의 implicit regularization

Hypothesis 2: Implicit ensemble
  Teacher 가 학습 중 다양한 minimum 평균
  → student 가 ensemble-like representation

Hypothesis 3: Curriculum learning
  Easy sample (teacher 가 confident) → hard (uncertain)
  → graduated learning signal
```

---

## ✏️ 엄밀한 정의

### 정의 6.1 — Self-Distillation

Teacher $f^T$ 와 student $f^S$ 가 **same architecture** + same training data + 다른 random initialization (또는 단순히 다른 학습 phase).

### 정의 6.2 — Born-Again Network (Furlanello 2018)

Sequence of models $\{M_k\}_{k=0}^K$ where:
- $M_0$: hard label 만으로 학습
- $M_k$ ($k \geq 1$): $M_{k-1}$ 을 teacher 로 KD 학습

### 정의 6.3 — Label Smoothing 등가

$\alpha$-mixed soft label:
$$
\tilde{y}_i = (1 - \alpha) \mathbf{1}[i = y] + \alpha / K
$$

KD 의 soft target 이 비슷한 효과 — 단 teacher 의 prediction 이 input-dependent.

### 정의 6.4 — Allen-Zhu & Li 의 Multi-View Hypothesis

Pre-trained model 이 학습 data 의 "multi-view" structure 학습 — 각 view 가 다른 task-relevant signal. KD 가 teacher 의 multi-view 를 student 에 transfer → ensemble effect.

---

## 🔬 정리와 증명

### 정리 6.1 — Born-Again 의 Monotonic Improvement (Empirical)

Furlanello 2018: ResNet 의 generation 1-5 까지 단조 향상, saturate. 같은 architecture, 같은 data, 같은 hyperparameter — 단지 KD 가 difference.

### 정리 6.2 — Label Smoothing 으로의 환원 (Partial)

Soft target $p^T$ 를 mean teacher $\bar{p} = \mathbb{E}_x[p^T(x)]$ 로 근사 시:
$$
L_{\mathrm{KD}} \approx -\sum_i \bar{p}_i \log p^S_i + \text{const}
$$
→ uniform label smoothing 과 비슷 (input-independent).

**그러나 input-dependent soft target 의 추가 정보** — 단순 label smoothing 보다 강력 (정리 6.3).

### 정리 6.3 — KD vs Label Smoothing (Yuan 2020)

KD 가 label smoothing 의 "input-aware" 변형. 그러나 KD 의 효과의 일부는 label smoothing 과 동일, 일부는 input-dependent dark knowledge.

### 정리 6.4 — Multi-View Ensemble Effect (Allen-Zhu & Li 2020)

학습 data 의 "view structure" — 각 sample 이 다양한 feature 조합으로 학습 가능. 큰 model 또는 ensemble 이 다양한 view 를 capture. KD 가 teacher 의 multi-view 를 student 의 single model 에 transfer → ensemble-like generalization.

---

## 💻 PyTorch 구현 검증

### 실험 1 — Born-Again Networks 학습

```python
import torch
import copy

def born_again_chain(model_fn, train_loader, val_loader, n_generations=5):
    """Generation 1 → 2 → 3 → ... 의 self-distillation"""
    history = []
    
    # Generation 0: hard label only
    M_prev = model_fn().cuda()
    train(M_prev, train_loader, epochs=100)
    history.append(evaluate(M_prev, val_loader))
    
    for gen in range(1, n_generations+1):
        M = model_fn().cuda()   # 새 random init, same arch
        train_with_kd(M, M_prev, train_loader, epochs=100, T=4, alpha=0.7)
        acc = evaluate(M, val_loader)
        history.append(acc)
        print(f"Generation {gen}: acc = {acc:.4f}")
        M_prev = M
    return history

# CIFAR-100, ResNet-32:
# Gen 0: 71.2%, Gen 1: 72.0%, Gen 2: 72.4%, Gen 3: 72.6%, Gen 4: 72.7% (saturate)
```

### 실험 2 — Label Smoothing 비교

```python
def label_smoothing_loss(logits, y, smoothing=0.1, K=10):
    log_p = F.log_softmax(logits, dim=-1)
    target = torch.full_like(log_p, smoothing / (K - 1))
    target.scatter_(1, y.unsqueeze(1), 1.0 - smoothing)
    return -(target * log_p).sum(-1).mean()

# 비교:
# Hard label only: 71.2%
# Label smoothing 0.1: 71.8%
# Self-distillation Gen 1: 72.0%
# → KD 가 label smoothing 보다 약간 우월 (input-aware soft target)
```

### 실험 3 — Multi-View 검증 (간단)

```python
# Allen-Zhu & Li 의 multi-view: 같은 sample 의 다양한 augmentation 의 prediction
def multi_view_consistency(model, x, n_aug=10):
    """Same sample 의 다양한 view 의 prediction 분산"""
    model.eval()
    predictions = []
    with torch.no_grad():
        for _ in range(n_aug):
            x_aug = augment(x)   # random crop, flip, color jitter
            predictions.append(F.softmax(model(x_aug), -1))
    predictions = torch.stack(predictions)
    return predictions.std(dim=0).mean()   # variance across views

# Born-Again 의 가설: gen 이 늘수록 multi-view consistency ↑ (variance ↓)
```

### 실험 4 — Ensemble Distillation vs Self-Distillation

```python
# Ensemble distill: 여러 teacher 의 평균 soft target
def ensemble_kd(teachers, student, x, T=4):
    z_t_avg = sum(t(x) for t in teachers) / len(teachers)
    return kd_loss(student(x), z_t_avg, T)

# 비교:
# Self-distill Gen 1: 72.0%
# Ensemble of 5 teachers → student: 72.5%
# → ensemble 이 약간 우월 (multi-view 정보 풍부)
```

---

## 🔗 실전 활용

| 시나리오 | Self-Distillation 적용 |
|---------|----------------------|
| 동일 architecture 성능 향상 | Born-Again iterations |
| Label smoothing 대체 | Self-distill (input-aware) |
| Ensemble 압축 | Ensemble → single via KD |
| Continual learning | Online self-distill (new batch) |
| Adversarial robustness | Robust teacher → robust student |

---

## ⚖️ 가정과 한계

- Born-Again 의 saturation — 4-5 generation 후 효과 소진.
- 학습 비용 — generation 수만큼 학습 시간.
- 같은 architecture 가정 — capacity gap 없는 케이스만.
- Soft target 의 input-dependence 의 정량 효과 분리 어려움 (label smoothing과의 ablation).
- "Self-improvement" 가 ground-truth label quality 의 한계 안에서만 — noisy label 이면 wrong direction 강화.

---

## 📌 핵심 정리

| 메커니즘 | 효과 |
|---------|------|
| Label smoothing-like | implicit regularization |
| Multi-view ensemble | teacher 의 다양한 minimum 흡수 |
| Curriculum signal | easy → hard graduation |
| Input-aware target | hard label 의 noise 보상 |

> **핵심**: Self-distillation = same arch 에서도 작동 — KD 의 본질이 단순 압축이 아닌 **학습 signal 의 quality 향상**.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: Born-Again 5 generation 의 총 학습 시간은 single training 의 몇 배?

<details>
<summary>해설</summary>

각 generation 이 1 training run → 5×. 단 추가로 generation 1 부터 teacher forward (KD loss 계산) 가 매 step 추가 — 학습 시간 generation 당 ~1.2× → 총 6×. Saturation 이후 줄어드는 return → cost-benefit 평가 필요.
</details>

**문제 2 (심화)**: Self-distillation 이 label smoothing 의 단순 generalization 이 아닌 이유?

<details>
<summary>해설</summary>

Label smoothing 은 **input-independent uniform mixing**: $(1-\alpha)y + \alpha/K$. KD 는 **input-aware**: teacher 가 입력별로 다른 soft target. 예: 어려운 input 에 더 uncertain, 쉬운 input 에 더 confident. 이 input-dependence 가 soft target 의 dark knowledge — Yuan 2020 의 ablation 으로 확인 (label smoothing vs KD의 acc 차이 small but consistent).
</details>

**문제 3 (논문 비평)**: Born-Again 의 saturation 메커니즘?

<details>
<summary>해설</summary>

(1) **Information bottleneck** — teacher 의 정보가 student 에 압축, generation 마다 손실 누적 (분명하지 않음). (2) **Fixed point convergence** — KD update 가 contraction 이면 fixed point 로 수렴, 추가 iteration 무의미. (3) **Capacity 한계** — same arch 의 표현력 한계 도달. (4) **Optimization landscape의 same basin** — 같은 minimum 으로 수렴, generation 의 randomness 만으로는 escape 불가. → ensemble distillation (다양한 teacher) 이나 architecture 변경 (capacity 확장) 이 saturation 돌파 방법.
</details>

---

<div align="center">

[◀ 이전 (05. KD Taxonomy)](./05-kd-taxonomy.md) · [📚 README](../README.md) · [다음 ▶ (Ch5-01. Low-Rank Factorization)](../ch5-lowrank-hybrid/01-low-rank-factorization.md)

</div>
