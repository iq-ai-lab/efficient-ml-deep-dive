# 05. Response · Feature · Relation-Based KD 의 비교

## 🎯 핵심 질문

- KD 의 transfer 대상에 따른 3 가지 분류 — response, feature, relation 의 정확한 정의는?
- 각 방식이 어떤 종류의 teacher knowledge 를 transfer 하는가?
- Relational Knowledge Distillation (RKD, Park 2019) 의 sample 간 distance/angle matching 이 individual sample matching 과 어떻게 다른가?
- 세 방식의 joint 사용이 single 보다 일반적으로 우월한 이유?

---

## 🔍 왜 KD 의 분류가 중요한가

KD literature 가 풍부 — Hinton 2015 부터 100+ variants. **transfer 대상** 으로 정리하면 framework 가 명확:

1. **Response-based** (Hinton 2015) — output logit/probability
2. **Feature-based** (FitNets, AT) — intermediate hidden representation
3. **Relation-based** (RKD, CRD) — sample 간 또는 layer 간 관계

각 방식이 다른 inductive bias 를 transfer.

---

## 📐 수학적 선행 조건

- Logit KD (Ch4-01~03)
- Feature distillation (Ch4-04)
- Sample 간 distance metric

---

## 📖 직관적 이해

### 3가지 transfer 대상

```
Response-based:  ┌── teacher logit p^T ─┐
                 │                       │ → student p^S 매칭
                 └─── per-sample ────────┘

Feature-based:   ┌── teacher feature F^T ─┐
                 │                         │ → student F^S 매칭
                 └─── per-sample, intermediate ──┘

Relation-based:  Teacher samples relations:  d^T_ij, ψ^T_ijk
                                              ↓ 매칭
                 Student samples relations:  d^S_ij, ψ^S_ijk
```

### Relation 의 직관

```
Sample 1: cat  →  embedding e_1^T (teacher), e_1^S (student)
Sample 2: dog  →  embedding e_2^T,           e_2^S
Sample 3: car  →  embedding e_3^T,           e_3^S

Pairwise distance:
  Teacher:  d^T_12 (cat-dog 가까움), d^T_13 (cat-car 멈) 
  Student:  d^S_12,                  d^S_13

Relation match:  d^S_12 / d^S_13 ≈ d^T_12 / d^T_13
                 → "sample 간의 상대적 관계" transfer
                 → individual embedding 자체는 자유
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Response-Based KD

Teacher / student output 매칭:
$$
L_{\mathrm{resp}} = D(z^T, z^S) \quad \text{e.g., } \mathrm{KL}(p^T \| p^S)
$$

대표: Hinton 2015 (Ch4-01~03).

### 정의 5.2 — Feature-Based KD

Intermediate representation 매칭:
$$
L_{\mathrm{feat}} = \sum_l D(F^{T,l}, g_l(F^{S,l}))
$$

대표: FitNets, AT (Ch4-04).

### 정의 5.3 — Relation-Based KD (Park 2019)

Sample pair 의 distance:
$$
\psi_D(x_i, x_j) = \|e_i - e_j\|_2
$$
$$
L_{\mathrm{RKD-D}} = \sum_{i,j} \ell_\delta(\psi_D^T(x_i, x_j), \psi_D^S(x_i, x_j))
$$
($\ell_\delta$: Huber loss).

Sample triple 의 angle:
$$
\psi_A(x_i, x_j, x_k) = \cos\bigl(\angle(e_i - e_j, e_k - e_j)\bigr)
$$
$$
L_{\mathrm{RKD-A}} = \sum_{i,j,k} \ell_\delta(\psi_A^T, \psi_A^S)
$$

### 정의 5.4 — Contrastive RKD (CRD, Tian 2020)

Anchor + positive (teacher 와 student 의 같은 sample) + negative (다른 sample) 의 contrastive loss — InfoNCE form.

---

## 🔬 정리와 증명

### 정리 5.1 — RKD 의 Translation/Rotation Invariance

$\psi_D(x_i, x_j) = \|e_i - e_j\|$ 은 student embedding 의 **translation invariant**. $\psi_A$ 은 추가로 rotation invariant.

→ Student 의 embedding 자체는 teacher 와 다른 좌표계라도 OK — relation 만 일치.

### 정리 5.2 — 세 방식의 Information 보완성

- Response: class-level prediction
- Feature: per-sample intermediate state
- Relation: cross-sample structure

각 방식이 다른 invariance 갖음 → joint 사용 시 information 합산.

### 정리 5.3 — Joint Loss

$$
L = (1-\alpha-\beta-\gamma) L_{\mathrm{CE}} + \alpha L_{\mathrm{resp}} + \beta L_{\mathrm{feat}} + \gamma L_{\mathrm{rel}}
$$

각 weight 가 task 별 sweep — 일반적으로 $\alpha \approx 0.5, \beta \approx 0.3, \gamma \approx 0.2$.

### 정리 5.4 — RKD 의 metric learning 으로의 환원

RKD-D 가 **deep metric learning** 의 distillation form. Triplet loss 같은 metric learning objective 의 teacher-guided variant.

---

## 💻 PyTorch 구현 검증

### 실험 1 — RKD-Distance Loss

```python
import torch
import torch.nn.functional as F

def rkd_distance_loss(F_t, F_s):
    """
    F_t, F_s: (B, D) embedding
    Pairwise distance 매칭 (Huber loss)
    """
    def pdist(F):
        return torch.cdist(F, F)   # (B, B)
    d_t = pdist(F_t)
    d_s = pdist(F_s)
    # Normalize by mean (relative distance)
    d_t = d_t / d_t.mean()
    d_s = d_s / d_s.mean()
    return F.smooth_l1_loss(d_s, d_t)
```

### 실험 2 — RKD-Angle Loss

```python
def rkd_angle_loss(F_t, F_s):
    """Triplet 의 angle 매칭"""
    def angle(F):
        # F: (B, D)
        td = F.unsqueeze(0) - F.unsqueeze(1)   # (B, B, D), pairwise diff
        norm_td = F.normalize(td, dim=-1)
        # cos(angle of triple)
        return torch.einsum('ijd,kjd->ijk', norm_td, norm_td)   # (B, B, B)
    a_t = angle(F_t)
    a_s = angle(F_s)
    return F.smooth_l1_loss(a_s, a_t)
```

### 실험 3 — Joint Three-Way KD

```python
def total_kd_loss_3way(z_s, z_t, F_s, F_t, e_s, e_t, y, T=4.0,
                       alpha=0.5, beta=0.3, gamma=0.2):
    L_ce = F.cross_entropy(z_s, y)
    L_resp = kd_loss(z_s, z_t, T)         # Ch4-02
    L_feat = at_loss(F_t, F_s)             # Ch4-04
    L_rel = rkd_distance_loss(e_t, e_s) + rkd_angle_loss(e_t, e_s)
    return (1-alpha-beta-gamma) * L_ce + alpha * L_resp + beta * L_feat + gamma * L_rel
```

### 실험 4 — Single vs Joint 효과 비교

```python
# 4 가지 setting:
# (1) Hard label only (no KD)
# (2) Response only
# (3) Feature only
# (4) All three
results = {}
for cfg in ['none', 'resp', 'feat', 'all']:
    student = train_student(teacher, cfg=cfg)
    results[cfg] = evaluate(student)
print(results)
# 일반적으로: all > resp ≈ feat > none
# CIFAR-100 에서 1-2% 차이가 흔함
```

---

## 🔗 실전 활용

| Task | 추천 KD 조합 |
|------|-----------|
| Image classification | Response + Feature (AT) |
| Face recognition | Relation (embedding metric 우선) |
| Object detection | Feature (FPN level) + Response |
| LLM | Response (logit) + Feature (hidden state) |
| Self-supervised | Contrastive RKD |

---

## ⚖️ 가정과 한계

- 세 방식의 weight balance — task/dataset 별 sweep, no universal default.
- Relation-based 는 batch size 의존 — 작은 batch 에서 sample pair 부족.
- Feature-based 의 layer pair 선택 heuristic.
- Response-based 의 capacity gap 한계 (Ch4-01).
- 모두 teacher quality 에 dependent.

---

## 📌 핵심 정리

| 분류 | 매칭 대상 | 대표 |
|------|---------|------|
| Response | Output logit | Hinton 2015 |
| Feature | Intermediate state | FitNets, AT |
| Relation | Sample 간 distance/angle | RKD, CRD |
| Joint | All three | Joint loss |

> **핵심**: 세 방식이 다른 invariance/granularity 를 transfer — joint 사용이 SOTA.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: Batch (B=64) 에서 RKD-D 의 pairwise distance 개수와 RKD-A 의 angle triple 개수?

<details>
<summary>해설</summary>

Pairwise: $\binom{64}{2} = 2016$. Angle triple: $64 \cdot 63 \cdot 62 = 249984$ ordered triples. Memory: triple 의 $O(B^3)$ — large batch 에서 prohibitive. 보통 sub-sampling.
</details>

**문제 2 (심화)**: RKD 가 logit/feature KD 와 다른 invariance 를 갖는 이유?

<details>
<summary>해설</summary>

Logit KD: student logit 자체가 teacher 와 일치 — student space 가 teacher space 와 same coordinate. Feature KD: feature 자체 일치 — adapter $g$ 로 변환. RKD: relation (distance/angle) 만 일치 — student space 의 isometry/conformal transform 자유. 즉 RKD 는 더 weak constraint, generalization 에 유리하지만 transfer 정보량 적음.
</details>

**문제 3 (논문 비평)**: Joint loss 의 weight $\alpha, \beta, \gamma$ 자동 tuning 가능성?

<details>
<summary>해설</summary>

(1) **Heuristic**: equal weight, fixed defaults. (2) **GradNorm**: 각 loss 의 gradient magnitude 를 같은 scale 로 정규화 (Chen 2018). (3) **Uncertainty weighting** (Kendall 2018): task uncertainty $\sigma_i$ 학습, $L = \sum L_i / (2\sigma_i^2) + \log \sigma_i$. (4) **Meta-learning**: validation set 으로 weight 학습. **trade-off**: 자동화 vs hyperparameter 증가, 실용적으로는 GradNorm 가 효과적.
</details>

---

<div align="center">

[◀ 이전 (04. Feature Distillation)](./04-feature-distillation.md) · [📚 README](../README.md) · [다음 ▶ (06. Self-Distillation)](./06-self-distillation.md)

</div>
