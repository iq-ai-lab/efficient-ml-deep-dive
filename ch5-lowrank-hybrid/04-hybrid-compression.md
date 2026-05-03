# 04. Hybrid Recipe — Pruning + Quantization + Distillation

## 🎯 핵심 질문

- 압축 기법의 적용 순서가 결과에 영향을 주는 메커니즘은? Prune → quantize → distill 이 일반적 best 인 이유?
- Han 2016 의 Deep Compression (prune + quantize + Huffman) 이 어떻게 49× ResNet 압축에서도 acc 보존하는가?
- SqueezeLLM, OmniQuant 같은 최신 hybrid recipe 가 단순 sequential 보다 우월한 이유?
- PTQ + KD 의 fine-tune-free quantization 효과는?

---

## 🔍 왜 Hybrid 가 4축 압축의 표준인가

단일 기법 (e.g., INT8) 의 압축률은 4×. 단일 max 사용 시 acc 손해 큼. **Hybrid**:
- Pruning 50% × INT8 4× × KD smaller arch 4× = **64× 압축**
- 각 기법이 다른 redundancy 제거 → multiplicative

이 문서는 hybrid recipe 의 설계 원칙과 대표 사례들을 정리합니다.

---

## 📐 수학적 선행 조건

- Pruning (Ch2 전체)
- Quantization (Ch3 전체)
- KD (Ch4 전체)
- Low-Rank (Ch5-01~03)

---

## 📖 직관적 이해

### Sequential Recipe

```
Pre-trained model
       ↓ (1) Pruning (sparsity 50%)  → W 의 작은 entry 제거
       ↓ (2) Fine-tune                → 남은 entry 재배치
       ↓ (3) Quantization (INT8/4)     → 각 entry precision 감소
       ↓ (4) KD (선택)                  → 더 작은 arch 로 transfer
       ↓ (5) Edge compile (ONNX/TVM)   → hardware-specific 최적화
```

### 순서의 영향

```
Prune → Quant:  prune 후 weight 분포 narrower → quant grid 더 효율적
Quant → Prune:  quantized weight 의 0 근처 cluster → magnitude pruning 부정확

→ 일반적 표준: Prune → Quant
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Hybrid Compression Pipeline

```
Stage 1 (Pruning):
  W_p = W ⊙ M, M ∈ {0,1}^d, sparsity s_p
Stage 2 (Fine-tune with mask):
  W_p' = optimize over W_p with M fixed
Stage 3 (Quantization):
  W_q = Quantize(W_p', bits=b)
Stage 4 (Distillation, optional):
  Student trained from teacher = compressed model with KD
Stage 5 (Compile):
  ONNX → TVM/TFLite/CoreML for target hardware
```

### 정의 4.2 — Han 2016 Deep Compression

3-step pipeline (no KD):
1. **Pruning**: magnitude + iterative + retrain → 9-13× sparsity
2. **Quantization**: shared weight (k-means cluster) → 4-bit codebook → 4× more
3. **Huffman coding**: storage 의 추가 1.4× compression (variable length encoding)

→ AlexNet 240MB → 6.9MB (35×), VGG-16 552MB → 11.3MB (49×).

### 정의 4.3 — SqueezeLLM (Kim 2023)

LLM 의 sparse + dense decomposition:
$$
W = W_{\text{outlier}} + W_{\text{dense}}
$$
- $W_{\text{outlier}}$: 0.5% large entries, FP16 retained
- $W_{\text{dense}}$: rest, INT4 non-uniform quantization (k-means)

→ INT4 + outlier protection + dense matrix → near-FP16 acc.

### 정의 4.4 — OmniQuant (Shao 2023)

**Differentiable** scale + clip:
- $\hat{w} = \mathrm{clip}(\mathrm{round}((w \cdot s) / \mathrm{scale}), q_{\min}, q_{\max})$
- $s$: learnable scaling factor (per-channel)
- $\mathrm{scale}, q_{\min}, q_{\max}$: learnable boundary

LayerWise minimization with gradient — calibration set 위에서 STE backward.

---

## 🔬 정리와 증명

### 정리 4.1 — Pruning Before Quantization 의 우월성

Pruning 후 nonzero weight 의 dynamic range 가 narrower → 같은 bit budget 으로 더 fine grid. Han 2016 의 ablation: prune-first 가 quantize-first 보다 acc 1-2% 우월.

### 정리 4.2 — Multiplicative Compression Ratio

$$
\rho_{\text{total}} = \rho_{\text{prune}} \cdot \rho_{\text{quant}} \cdot \rho_{\text{distill}} \cdot \rho_{\text{lowrank}}
$$

각 ratio 가 다른 axis 의 redundancy 제거 가정 (Ch1-02 의 orthogonality).

### 정리 4.3 — KD 가 PTQ 의 acc 보상

Quantization 후 small acc drop → student model 을 KD 로 학습 (teacher = original FP32). Quantized student 가 직접 fine-tune 보다 quality 우월 — **dark knowledge** 의 quantization noise 보상.

### 정리 4.4 — End-to-End Recipe 의 hardware 효과

LLM serving 의 SOTA stack:
1. GPTQ INT4 (weight)
2. KV cache INT8
3. FlashAttention (Ch6)
4. PagedAttention (Ch7)
5. Continuous Batching

→ 10-20× throughput 향상 vs naive FP16.

---

## 💻 PyTorch 구현 검증

### 실험 1 — End-to-End Pipeline

```python
import torch, copy
from torch.quantization import quantize_dynamic

def compress_pipeline(model, train_loader, val_loader, teacher=None):
    # Step 1: Magnitude pruning (50%)
    masks = magnitude_prune_global(model, sparsity=0.5)
    
    # Step 2: Fine-tune with mask
    fine_tune_with_mask(model, train_loader, masks, epochs=10)
    
    # Step 3: Quantization (INT8 PTQ)
    model_int8 = quantize_dynamic(model, {nn.Linear}, dtype=torch.qint8)
    
    # Step 4: KD (optional, if teacher provided)
    if teacher is not None:
        student = train_with_kd(teacher, model_int8, train_loader, epochs=5)
    else:
        student = model_int8
    
    return student

# Compression ratio 측정
def measure_size(model):
    return sum(p.numel() * p.element_size() for p in model.parameters())

original = full_model
compressed = compress_pipeline(copy.deepcopy(original), train_loader, val_loader)
print(f"Compression: {measure_size(original) / measure_size(compressed):.2f}×")
```

### 실험 2 — Han 2016 Deep Compression Sketch

```python
def deep_compression(model, sparsity=0.9, n_clusters=16):
    """Magnitude pruning + weight clustering"""
    # Step 1: Magnitude prune
    magnitude_prune_global(model, sparsity=sparsity)
    
    # Step 2: K-means clustering of nonzero weights
    from sklearn.cluster import KMeans
    for n, p in model.named_parameters():
        if 'weight' in n and p.dim() >= 2:
            nonzero = p.data[p.data != 0].cpu().numpy().reshape(-1, 1)
            if len(nonzero) > n_clusters:
                km = KMeans(n_clusters=n_clusters).fit(nonzero)
                # Replace each weight with nearest cluster center
                w_cluster = torch.tensor(km.cluster_centers_).to(p.device).flatten()
                indices = torch.searchsorted(w_cluster.sort()[0], p.data.flatten())
                indices = indices.clamp(0, n_clusters-1)
                p.data = w_cluster[indices].reshape(p.shape) * (p.data != 0).float()
    return model
```

### 실험 3 — SqueezeLLM Sparse-Dense Decomposition

```python
def sparse_dense_decompose(W, outlier_ratio=0.005):
    """0.5% outlier (FP16) + rest dense INT4"""
    threshold = torch.quantile(W.abs().flatten(), 1 - outlier_ratio)
    outlier_mask = W.abs() > threshold
    W_outlier = W * outlier_mask
    W_dense = W * (~outlier_mask).float()
    
    # Quantize W_dense to INT4
    s = W_dense.abs().max() / 7
    W_dense_q = (W_dense / s).round().clamp(-8, 7)
    
    return W_outlier, W_dense_q, s, outlier_mask

# Reconstruct: W ≈ W_outlier + (W_dense_q * s) * (1 - outlier_mask)
```

### 실험 4 — Recipe 별 Acc-Compression Pareto

```python
recipes = {
    'baseline': lambda m: m,
    'INT8 only': lambda m: quantize_dynamic(m, {nn.Linear}, dtype=torch.qint8),
    'Prune 50%': lambda m: magnitude_prune_global(m, 0.5),
    'Prune + INT8': lambda m: quantize_dynamic(magnitude_prune_global(m, 0.5), {nn.Linear}, dtype=torch.qint8),
    'Prune + INT8 + KD': lambda m: kd_finetune(quantize_dynamic(magnitude_prune_global(m, 0.5), {nn.Linear}, dtype=torch.qint8), teacher),
}

for name, fn in recipes.items():
    m = copy.deepcopy(base_model)
    m = fn(m)
    print(f"{name}: acc={evaluate(m):.4f}, size={measure_size(m)/1e6:.1f}MB")
```

---

## 🔗 실전 활용

| Target | Recipe |
|--------|--------|
| Mobile classification | Distill → Prune (channel) → INT8 PTQ → ONNX → TFLite |
| LLM serving (server) | GPTQ INT4 + KV INT8 + FlashAttention + PagedAttention |
| LLM mobile | QLoRA + INT4 + KV INT8 + ONNX Runtime |
| Edge embedded | Distill → Prune (N:M) → INT8 QAT → TVM |
| Real-time CV | Prune (filter) → INT8 + TensorRT |

---

## ⚖️ 가정과 한계

- 압축률 multiplicative 가정의 한계 — 한 기법의 effect 가 다른 기법을 약화시키는 케이스.
- Recipe 별 hyperparameter 의 explosion — sweep 비용.
- Acc 측정의 task-dependence — 일부 task 에서 합산 acc drop 이 individual sum 보다 큼.
- Hardware 의존성 — recipe 마다 deploy stack 다름.
- Production traffic 의 OOD distribution 에서 compressed model 의 robustness 별도 검증.

---

## 📌 핵심 정리

| Stage | 기법 | 효과 |
|-------|------|------|
| 1 | Distillation (Ch4) | architecture 자체 축소 |
| 2 | Pruning (Ch2) | weight support 축소 |
| 3 | Quantization (Ch3) | precision 축소 |
| 4 | Low-Rank (Ch5-01~03) | rank 축소 |
| 5 | Kernel/Serving (Ch6, Ch7) | runtime 최적화 |

> **핵심**: 4축 압축 + system 최적화 = **multiplicative gain**. Han 2016 의 49× 부터 GPTQ + Flash + PagedAttention 의 LLM serving 의 20× 까지.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: Pruning 75% + INT4 + rank 64 (1024×1024 layer) 의 압축률?

<details>
<summary>해설</summary>

Original $1024^2 \times 32 = 32$M bits. Low-rank rank 64: $(1024+1024) \times 64 \times 32 = 4.2$M bits (8× 압축). + Pruning 75% 후 nonzero 25%: 약 1.05M bits (32×). + INT4: 약 132K bits (256×). 하지만 sparse format storage overhead 약 50% 추가 → 실효 ~150-200×.
</details>

**문제 2 (심화)**: Compress 후 acc drop 이 individual ablation 의 합보다 큰 케이스의 메커니즘?

<details>
<summary>해설</summary>

(1) **Compounding errors**: pruning 후 남은 weight 가 critical → quantize 시 그 critical entry 의 정밀도 손실이 prune-only 보다 dramatic. (2) **Low-rank 후 sparsity 가 의미 없음**: rank truncation 후 weight 가 이미 dense, sparse mask 효과 약화. (3) **KD teacher 가 quantized model 의 분포 따라감**: student 도 quantization noise 흡수 — compounding effect. → **mitigation**: 매 단계 후 fine-tune, 또는 OmniQuant 같이 differentiable joint optimization.
</details>

**문제 3 (논문 비평)**: SqueezeLLM 의 outlier protection 이 모든 LLM 에 universal 한가?

<details>
<summary>해설</summary>

(1) **Outlier 의 위치 layer-dependent** — embedding 의 outlier vs FFN 의 outlier 는 다른 channel 에 집중. Universal 0.5% 임계값이 sub-optimal. (2) **Architecture-dependent**: GPT 의 outlier pattern 과 LLaMA 의 pattern 이 다름. (3) **Prompt distribution 의 의존**: in-distribution outlier 만 보호 → OOD 에서는 보호 부족. (4) **Quantize hardware kernel** 의 outlier handling — sparse FP16 + dense INT4 의 mixed precision GEMM 이 specialized kernel 필요 (cuSPARSELt/CUTLASS). → SqueezeLLM 은 LLaMA-style 에서 잘 작동, 다른 architecture 는 layer-by-layer 검증 필요.
</details>

---

<div align="center">

[◀ 이전 (03. LoRA Revisit)](./03-lora-revisit.md) · [📚 README](../README.md) · [다음 ▶ (Ch6-01. Attention IO Problem)](../ch6-kernel/01-attention-io-problem.md)

</div>
