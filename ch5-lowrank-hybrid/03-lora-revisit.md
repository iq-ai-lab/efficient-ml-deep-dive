# 03. LoRA 와 Efficient Fine-tuning 복습

## 🎯 핵심 질문

- LoRA 의 $W = W_0 + BA$ 에서 $W_0$ frozen + $BA$ low-rank update 라는 parameterization 의 동기는?
- 왜 Aghajanyan 2020 의 "intrinsic rank" 가설이 LoRA 의 효과를 정당화하는가?
- QLoRA (Dettmers 2023) 의 NF4 quantized base + FP16 LoRA 가 어떻게 65B 모델을 single GPU 에 fit 하는가?
- LoRA 의 rank $r$ 결정과 task complexity 의 관계는?

---

## 🔍 왜 LoRA 가 LLM Fine-tuning 의 표준이 되었나

기존 fine-tuning: $W$ 전체 update — 70B params 면 280GB optimizer state. **LoRA**:
1. **$W_0$ frozen** — pre-trained weight 그대로
2. **Low-rank update $BA$ (rank $r$)** — learnable params 만 $r(d_{in} + d_{out})$
3. **Inference 시 $W_0 + BA$ 합쳐서 사용** — additional latency 0

이 trick 으로 fine-tuning cost 100-1000× 감소.

---

## 📐 수학적 선행 조건

- Low-Rank (Ch5-01)
- Pre-training & fine-tuning paradigm
- (선택) LLM Efficiency Deep Dive

---

## 📖 직관적 이해

### LoRA 의 핵심

```
Original fine-tune:  W ← W - η ∇L         (모든 entry update)
                     storage: full W (e.g., 4096×4096)

LoRA:  W = W_0 + B A    (W_0 frozen)
       B (d_out × r), A (r × d_in)
       
       Forward: y = (W_0 + BA) x = W_0 x + B(Ax)
       
       Storage: W_0 (frozen, can be quantized)
                + B, A (small, learnable)
                
       Update:  B ← B - η ∇_B L
                A ← A - η ∇_A L
                ※ W_0 그대로
```

### Intrinsic Rank Hypothesis

```
Pre-trained W_0 → fine-tuned W' = W_0 + ΔW
                  ↑
                  ΔW 의 rank 가 작다 (Aghajanyan 2020)
                  → ΔW = BA, r ≪ min(m, n) 으로 충분

Why? Pre-train 이 generic, fine-tune 은 narrow task → 작은 변화로 충분
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — LoRA Layer

Original: $W \in \mathbb{R}^{d_{out} \times d_{in}}$. LoRA:
$$
W' = W_0 + \Delta W = W_0 + B A, \quad B \in \mathbb{R}^{d_{out} \times r}, A \in \mathbb{R}^{r \times d_{in}}
$$

$r \ll \min(d_{in}, d_{out})$. $W_0$ frozen.

### 정의 3.2 — LoRA Initialization

$A$: Gaussian or Kaiming. $B$: **zero** initialization → 학습 시작 시 $\Delta W = 0$, original behavior 유지. 이후 학습이 점진적으로 $B$ 활성.

### 정의 3.3 — Scale Factor

$$
W' = W_0 + (\alpha / r) \cdot B A
$$
$\alpha$: scaling (보통 $\alpha = r$ 또는 $\alpha = 16$). Rank 변경 시 effective scale 일정.

### 정의 3.4 — QLoRA (Dettmers 2023)

$W_0$ 를 NF4 (Ch3-06) 로 quantize, $BA$ 만 FP16 학습. Memory:
- 7B model: 14 GB → 3.5 GB (NF4) + LoRA params (수 MB)
- 65B model: 130 GB → 33 GB → single 80GB GPU

### 정의 3.5 — LoRA 의 Module 적용 위치

Transformer 의 attention 의 $W_q, W_k, W_v, W_o$ 와 FFN 의 $W_1, W_2$ — 일반적으로 **attention 만** 또는 **모든 linear** 에 적용.

---

## 🔬 정리와 증명

### 정리 3.1 — Intrinsic Rank Hypothesis (Aghajanyan 2020)

Pre-trained model 의 fine-tune 후 weight change $\Delta W$ 의 effective rank:
$$
\mathrm{rank}_{\text{eff}}(\Delta W) \ll \min(d_{in}, d_{out})
$$

**Empirical**: BERT 의 task-specific update 의 stable rank 가 32-128 정도 — full rank 768 의 일부.

### 정리 3.2 — LoRA 의 Memory Saving

Full fine-tune: optimizer state $\approx 4 \cdot \text{params (FP32 master + 2 moments)}$, 활성화도 large.
LoRA: 학습 가능 params $r(d_{in} + d_{out})$, optimizer state 동일 비율, $W_0$ 의 gradient 불필요.

70B model, $r=8$: full 의 0.05% params 만 학습.

### 정리 3.3 — LoRA Inference Latency 0

학습 후 $W_0 + BA$ 를 single matrix 로 merge → original layer 와 동일 cost. Multi-task LoRA 는 task switch 시 unmerge → 약간 overhead.

### 정리 3.4 — QLoRA 의 효율

NF4 base 의 forward: dequant on-the-fly, LoRA adapter 는 FP16. Backward: NF4 base 의 gradient 불필요 ($W_0$ frozen). Optimizer state (Adam) 는 LoRA params 만 → 65B 모델의 fine-tune memory:
- $W_0$: 33 GB (NF4)
- LoRA params: ~50 MB (rank 64)
- Adam state: 100 MB
- Activation: 학습 batch 의 ~10 GB
→ 80GB GPU fit.

---

## 💻 PyTorch 구현 검증

### 실험 1 — LoRA Layer 구현

```python
import torch
import torch.nn as nn

class LoRALinear(nn.Module):
    def __init__(self, base_linear, rank=8, alpha=16):
        super().__init__()
        self.base = base_linear
        for p in self.base.parameters(): p.requires_grad = False   # frozen
        self.A = nn.Parameter(torch.randn(rank, base_linear.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base_linear.out_features, rank))   # zero init
        self.scale = alpha / rank

    def forward(self, x):
        return self.base(x) + (x @ self.A.T @ self.B.T) * self.scale

# Replace nn.Linear with LoRALinear
def add_lora(model, target_modules=['q_proj', 'v_proj'], rank=8):
    for name, module in model.named_modules():
        for t in target_modules:
            if t in name and isinstance(module, nn.Linear):
                # 부모 module 에서 replace
                parent_name = '.'.join(name.split('.')[:-1])
                attr = name.split('.')[-1]
                parent = model.get_submodule(parent_name)
                setattr(parent, attr, LoRALinear(module, rank=rank))
    return model
```

### 실험 2 — Trainable Parameter 수 측정

```python
def count_trainable(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

base = transformer_model
print(f"Full fine-tune: {sum(p.numel() for p in base.parameters())} params")
add_lora(base, rank=8)
print(f"LoRA r=8: {count_trainable(base)} params")
# 100-1000× 감소
```

### 실험 3 — Intrinsic Rank 측정

```python
def measure_intrinsic_rank(W_pre, W_post, threshold=0.99):
    """ΔW = W_post - W_pre 의 effective rank"""
    delta = W_post - W_pre
    U, S, V = torch.svd(delta)
    cumsum = (S**2).cumsum(0) / (S**2).sum()
    rank = (cumsum < threshold).sum().item() + 1
    return rank, S

# Pre-trained vs fine-tuned BERT 의 layer 별 rank
for layer in [0, 6, 11]:
    W_pre = bert_pretrained.encoder.layer[layer].attention.self.query.weight.data
    W_post = bert_finetuned.encoder.layer[layer].attention.self.query.weight.data
    r, _ = measure_intrinsic_rank(W_pre, W_post)
    print(f"Layer {layer}: intrinsic rank = {r}")
# 일반적으로 r < 100 (full rank 768 의 13%)
```

### 실험 4 — QLoRA 시뮬레이션

```python
import bitsandbytes as bnb

class QLoRALinear(nn.Module):
    def __init__(self, base_linear, rank=64, alpha=16):
        super().__init__()
        # NF4 quantize base
        self.base_q = bnb.nn.Linear4bit(
            base_linear.in_features, base_linear.out_features,
            bias=base_linear.bias is not None, quant_type='nf4'
        )
        self.base_q.load_state_dict(base_linear.state_dict())
        for p in self.base_q.parameters(): p.requires_grad = False
        
        # LoRA in FP16
        self.A = nn.Parameter(torch.randn(rank, base_linear.in_features) * 0.01)
        self.B = nn.Parameter(torch.zeros(base_linear.out_features, rank))
        self.scale = alpha / rank

    def forward(self, x):
        return self.base_q(x) + (x @ self.A.T @ self.B.T) * self.scale
```

---

## 🔗 실전 활용

| 시나리오 | LoRA 설정 |
|---------|----------|
| Instruction fine-tune (LLM) | rank 8-16, attention 만 |
| Domain adaptation | rank 32-64, all linear |
| Multi-task | task 별 LoRA, share base |
| Few-shot | rank 4-8, very small |
| QLoRA (memory critical) | NF4 base + rank 64 |

---

## ⚖️ 가정과 한계

- Intrinsic rank 가정이 위배되는 task — large architecture change 가 필요한 task 에서 LoRA 부족.
- Adapter 위치 — attention 만 vs FFN 도 의 task-dependence.
- $\alpha / r$ scaling 의 hyperparameter sensitivity.
- QLoRA 의 forward dequant overhead — small batch 에서 성능 손실.
- LoRA 가 catastrophic forgetting 일부 mitigate — 그러나 strong domain shift 에서 한계.

---

## 📌 핵심 정리

$$
\boxed{W' = W_0 + (\alpha/r) \cdot BA, \quad W_0 \text{ frozen, only } B, A \text{ trained}}
$$

| 컴포넌트 | 역할 |
|---------|------|
| $W_0$ frozen | pre-trained 보존, quantize 가능 (QLoRA) |
| $B$ zero init | 학습 시작 시 baseline |
| $r$ | task complexity ↔ params budget |
| $\alpha$ scale | rank 변경 시 effective scale 일정 |

> **핵심**: LoRA = pre-trained weight 의 fine-tune 시 **intrinsic low-rank update 만 학습** — fine-tuning cost 의 100-1000× 감소.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 4096×4096 weight 에 rank-8 LoRA 시 추가 params?

<details>
<summary>해설</summary>

$A$: $8 \times 4096 = 32768$. $B$: $4096 \times 8 = 32768$. Total $65536$ — original $4096^2 = 16{,}777{,}216$ 의 0.39%. ~256× compression of trainable params.
</details>

**문제 2 (심화)**: LoRA rank 가 너무 작으면 학습 fail 하는 메커니즘?

<details>
<summary>해설</summary>

Task 가 요구하는 intrinsic rank > LoRA rank 시 $\Delta W = BA$ 가 task-required 변화를 표현 불가 → fitting 한계, validation acc plateau. **검출**: LoRA validation curve 가 fine-tune full 보다 빨리 saturate. **해결**: rank 증가, 더 많은 layer 에 적용, dropout 감소.
</details>

**문제 3 (논문 비평)**: LoRA 가 모든 task 에 universal 한가?

<details>
<summary>해설</summary>

(1) **In-domain task** (instruction following, QA): 우월. (2) **Out-of-domain** (medical, legal): 종종 부족 — full fine-tune 또는 더 큰 rank 필요. (3) **Architecture change** (multi-modal addition): LoRA 만으로 안 됨. (4) **Long context fine-tune**: KV cache 의 long-range pattern 학습이 LoRA 로 제한. → LoRA 는 efficient fine-tune 의 default 이지만 task 복잡도에 따라 full fine-tune, prefix tuning, adapter 등 대안 검토.
</details>

---

<div align="center">

[◀ 이전 (02. Tensor Decomposition)](./02-tensor-decomposition.md) · [📚 README](../README.md) · [다음 ▶ (04. Hybrid Compression)](./04-hybrid-compression.md)

</div>
