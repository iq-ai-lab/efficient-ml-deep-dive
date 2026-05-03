# 04. Feature Distillation — FitNets, Attention Transfer

## 🎯 핵심 질문

- Output logit 이 아닌 **intermediate hidden representation** 을 매칭하는 것의 동기는?
- FitNets (Romero 2015) 의 hint loss $\|F^T - g(F^S)\|^2$ 에서 dimension matching projection $g$ 의 역할은?
- Attention Transfer (Zagoruyko 2017) 의 spatial attention map $A = \sum_c |F_c|^p$ 가 channel 차원을 collapse 하면서 무엇을 보존하는가?
- Feature distillation 이 logit-based KD (Ch4-01~03) 와 어떻게 상호보완적인가?

---

## 🔍 왜 Feature Distillation 이 필요한가

Logit KD (Hinton 2015) 의 한계:
1. **Output 단계 만 모방** — internal representation 이 다를 수 있음
2. **Teacher 의 hidden hierarchy 미활용** — early layer 의 low-level feature 무시
3. **Capacity gap** — 큰 차이의 architecture 에서 logit 만으로는 transfer 부족

Feature distillation 은 deeper supervision — student 의 layer 별로 teacher 의 대응 layer 와 representation 을 정렬.

---

## 📐 수학적 선행 조건

- Logit KD (Ch4-01~03)
- CNN 의 feature map (channel × H × W)
- L2 norm, MSE loss

---

## 📖 직관적 이해

### Feature Distillation 의 흐름

```
Teacher:  Layer1 → Layer2 → Layer3 → Layer4 → Logits
            ↓        ↓        ↓        ↓
            F_T1    F_T2     F_T3     F_T4

Student:  Layer1 → Layer2 → Layer3 → Logits  (less layers)
            ↓        ↓        ↓
            F_S1    F_S2     F_S3

Hint loss:  ‖F_T2 - g_2(F_S2)‖²    (대응 layer 매칭)
            ‖F_T3 - g_3(F_S3)‖²    (g: dimension matching)
            
+ Logit KD (Ch4-01~03)
+ Hard label CE
```

### Attention Map 의 의미

```
Feature map F: (C × H × W)
              ↓ ∑_c |F_c|^p
Attention map A: (H × W)
              ↑ "spatial 어디에 model 이 집중"

Channel 정보 collapsed, spatial focus 만 보존
→ teacher와 student의 architecture 가 다른 channel count 에도 매칭 가능
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — FitNet Hint Loss (Romero 2015)

Teacher feature $F^T \in \mathbb{R}^{C_T \times H \times W}$, student $F^S \in \mathbb{R}^{C_S \times H \times W}$. Adapter $g: F^S \to \tilde{F}^S \in \mathbb{R}^{C_T \times H \times W}$ (1×1 conv):
$$
L_{\mathrm{hint}} = \|F^T - g(F^S)\|_2^2
$$

### 정의 4.2 — Attention Transfer (Zagoruyko 2017)

Spatial attention map:
$$
A(F) = \sum_{c=1}^C |F_c|^p \in \mathbb{R}^{H \times W}
$$
(보통 $p = 2$).

**AT loss**:
$$
L_{\mathrm{AT}} = \left\|\frac{A(F^T)}{\|A(F^T)\|_2} - \frac{A(F^S)}{\|A(F^S)\|_2}\right\|_2^2
$$
(L2-normalize 후 MSE).

### 정의 4.3 — Layer Pair Selection

Teacher 의 4개 stage (ResNet 의 conv2_x, conv3_x, conv4_x, conv5_x) 에 student 의 4개 대응 stage 매칭.

### 정의 4.4 — Total Distillation Loss

$$
L = L_{\mathrm{CE}} + \alpha \cdot L_{\mathrm{KD}} + \beta \sum_{l \in \text{layers}} L_{\mathrm{hint/AT}}^{(l)}
$$

---

## 🔬 정리와 증명

### 정리 4.1 — FitNet 의 Adapter 의 필요성

Student 와 teacher 의 channel 수가 다르면 feature 직접 비교 불가. 1×1 conv adapter $g$ 는 $C_S \to C_T$ projection 으로 dimension 일치 + learnable transform.

**Trade-off**: $g$ 가 free → loss minimize 의 trivial solution ($g$ 가 항상 $F^T$ 출력) 위험. 보통 small initialization + early stop.

### 정리 4.2 — Attention Transfer 의 Architecture-Agnostic

$A(F) \in \mathbb{R}^{H \times W}$ 는 channel 수와 무관 → student/teacher 의 channel 차이 자동 처리.

### 정리 4.3 — Feature 와 Logit KD 의 상호보완

- **Logit KD**: output 의 dark knowledge (class-level)
- **Feature KD**: intermediate 의 spatial/structural knowledge (lower-level)

→ joint 사용 시 student acc 가 single 사용 보다 우월 (Romero 2015 실증).

### 정리 4.4 — AT 의 Lipschitz Smoothness

Attention map 매칭 = student 의 spatial focus 를 teacher 와 일치 → student 의 implicit regularization (sharp 한 잘못된 attention 방지).

---

## 💻 PyTorch 구현 검증

### 실험 1 — FitNet Hint Loss

```python
import torch
import torch.nn as nn

class FitNetAdapter(nn.Module):
    """student feature → teacher feature dim"""
    def __init__(self, in_ch, out_ch):
        super().__init__()
        self.proj = nn.Conv2d(in_ch, out_ch, kernel_size=1, bias=False)
    def forward(self, x):
        return self.proj(x)

def fitnet_loss(F_t, F_s, adapter):
    F_s_proj = adapter(F_s)
    return ((F_t - F_s_proj) ** 2).mean()
```

### 실험 2 — Attention Transfer

```python
def attention_map(F, p=2):
    """F: (B, C, H, W) → (B, H, W)"""
    return (F.abs() ** p).sum(dim=1)

def at_loss(F_t, F_s, p=2):
    a_t = attention_map(F_t, p).flatten(1)   # (B, H*W)
    a_s = attention_map(F_s, p).flatten(1)
    a_t = a_t / (a_t.norm(dim=1, keepdim=True) + 1e-8)
    a_s = a_s / (a_s.norm(dim=1, keepdim=True) + 1e-8)
    return ((a_t - a_s) ** 2).mean()
```

### 실험 3 — Hook 으로 Intermediate Feature 추출

```python
class FeatureExtractor:
    def __init__(self, model, layer_names):
        self.model = model
        self.features = {}
        self.hooks = []
        for name, module in model.named_modules():
            if name in layer_names:
                h = module.register_forward_hook(
                    lambda m, i, o, n=name: self.features.update({n: o})
                )
                self.hooks.append(h)
    
    def __call__(self, x):
        self.features = {}
        out = self.model(x)
        return out, self.features

# 사용
teacher_extractor = FeatureExtractor(teacher, ['layer2', 'layer3', 'layer4'])
student_extractor = FeatureExtractor(student, ['layer2', 'layer3', 'layer4'])

logits_t, F_t = teacher_extractor(x)
logits_s, F_s = student_extractor(x)
```

### 실험 4 — Joint Training (Logit + Feature + Hard Label)

```python
def train_step(x, y, teacher, student, adapters, opt, T=4.0, alpha=0.5, beta=1.0):
    teacher.eval(); student.train()
    with torch.no_grad():
        z_t, F_t = teacher_extractor(x)
    z_s, F_s = student_extractor(x)
    
    L_ce = F.cross_entropy(z_s, y)
    L_kd = kd_loss(z_s, z_t, T=T)
    
    # Feature distillation (multiple layers)
    L_feat = sum(at_loss(F_t[l], F_s[l]) for l in F_t)
    # 또는 fitnet_loss(F_t[l], F_s[l], adapters[l])
    
    L = L_ce + alpha * L_kd + beta * L_feat
    opt.zero_grad(); L.backward(); opt.step()
    return L.item()
```

---

## 🔗 실전 활용

| 시나리오 | 추천 |
|---------|------|
| 큰 teacher, 작은 student (ResNet152→18) | FitNet + Logit KD |
| Channel 수 차이 큼 | AT (architecture-agnostic) |
| Object detection | FPN feature 별로 distill |
| Semantic segmentation | Pixel-wise feature matching |
| LLM (transformer) | Hidden state alignment per layer |

---

## ⚖️ 가정과 한계

- Adapter $g$ 의 capacity — 너무 크면 trivial solution, 너무 작으면 dimension mismatch.
- Layer pair selection 의 heuristic — teacher/student 의 stage 가 정확히 대응 안 할 수 있음.
- Spatial size 차이 — student 의 H×W 가 다르면 interpolation 또는 pooling 필요.
- AT 의 channel collapse 가 정보 손실 — 일부 task 에서 channel-aware feature distill 더 효과적.
- Multi-loss balance ($\alpha, \beta$) hyperparameter — task 별 sweep 필요.

---

## 📌 핵심 정리

$$
\boxed{L_{\mathrm{hint}} = \|F^T - g(F^S)\|^2 \quad ; \quad L_{\mathrm{AT}} = \|\widehat{A(F^T)} - \widehat{A(F^S)}\|^2}
$$

| 기법 | 매칭 대상 | Architecture-Agnostic |
|------|---------|---------------------|
| FitNet | Feature directly (with adapter) | partial |
| AT | Attention map (channel collapsed) | yes |
| Logit KD | Output logits | yes |

> **핵심**: Feature distillation = deeper supervision; logit KD 와 **상호보완**, 결합 시 SOTA.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: Teacher feature (256, 14, 14), student feature (128, 14, 14). FitNet adapter 의 input/output channel?

<details>
<summary>해설</summary>

Adapter: 1×1 conv, in=128, out=256. Spatial size 동일. Adapter parameter = $128 \cdot 256 = 32768$ (1×1 kernel). Student forward 에 추가 cost.
</details>

**문제 2 (심화)**: AT 가 channel-aware (channel-wise attention) 보다 일반적으로 robust 한 이유?

<details>
<summary>해설</summary>

(1) **Channel 수 차이 자동 처리** — student/teacher 의 channel mismatch 무시. (2) **Spatial focus 가 task-relevant** — vision 의 attention 은 어디 에 집중하는지가 무엇 보다 중요. (3) **Implicit averaging** — channel collapse 가 channel-specific noise smoothing. 단점: channel 별 specialization 정보 잃음. Channel-aware 변형 (AB loss, Heo 2019) 도 연구.
</details>

**문제 3 (논문 비평)**: Feature distillation 의 layer pair selection 자동화 가능성?

<details>
<summary>해설</summary>

(1) **Heuristic**: 같은 spatial resolution 또는 같은 receptive field. (2) **Learnable**: gating mechanism 으로 teacher 의 어느 layer 를 attend (Ahn 2019 Variational Information Distillation). (3) **All-to-all**: 모든 teacher layer 와 student layer 의 cross-attention. **Trade-off**: 자동화 의 flexibility vs hyperparameter 증가. 실용적으로는 teacher/student 의 stage boundary 매칭이 stable.
</details>

---

<div align="center">

[◀ 이전 (03. Dark Knowledge)](./03-dark-knowledge.md) · [📚 README](../README.md) · [다음 ▶ (05. KD Taxonomy)](./05-kd-taxonomy.md)

</div>
