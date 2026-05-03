# 04. FlashAttention-2 와 v3 — Hopper 의 활용

## 🎯 핵심 질문

- FlashAttention-2 (Dao 2023) 의 work partitioning 개선 — outer loop 를 K 가 아닌 Q 로 변경한 이유는?
- Causal mask 에서 lower triangle 만 compute 하는 최적화의 효과는?
- FlashAttention-3 (Shah 2024) 의 H100 async (TMA, WGMMA) 활용이 어떻게 3-way pipeline 으로 throughput 을 개선하는가?
- FP8 지원이 가져오는 추가 throughput 의 정량적 효과는?

---

## 🔍 왜 v2/v3 가 SOTA Attention 인가

FlashAttention-1 (Dao 2022) 이 dramatic 했지만 GPU 의 utilization 이 여전히 70% 정도. v2/v3 는 hardware 의 fine-grained feature 를 더 활용 — 추가 2-3× speedup. 이는 LLM serving 의 cost 의 결정적 차이.

---

## 📐 수학적 선행 조건

- FlashAttention v1 (Ch6-03)
- Online softmax (Ch6-02)
- Hopper architecture (Ch1-04)

---

## 📖 직관적 이해

### v1 → v2: Outer Loop Swap

```
v1:  outer loop = K, V block (column 방향)
     inner loop = Q block (row 방향)
     
     문제: Q block 별로 partial O, m, ℓ 을 매번 update — write conflict 가능
     
v2:  outer loop = Q block (row 방향)
     inner loop = K, V block (column 방향)
     
     이점: 각 Q block 이 own partial O, m, ℓ — sequential update, conflict 없음
           Causal mask 시 lower triangle 만 — 절반 computation
```

### v3: Hopper Async Features

```
H100 의 async features:
  TMA (Tensor Memory Accelerator):
    HBM → SMEM async copy (background)
  WGMMA (Warp-Group MMA):
    Tensor Core async matmul (background)
    
v3 의 3-way pipeline:
  iteration k:    [copy K_{k+2}]        ← TMA async
                  [matmul K_{k+1} · V]   ← WGMMA async
                  [softmax K_k]          ← compute
                  
  세 가지가 동시 진행 → utilization 90%+

+ FP8 support: H100 의 FP8 Tensor Core → 2× throughput
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — FlashAttention-2 의 Work Partitioning

```
Outer loop (Q rows):
  for i = 1, ..., T_r:
    Initialize partial O_i, m_i, ℓ_i in registers/SRAM
    Inner loop (K, V columns):
      for j = 1, ..., T_c:
        Compute partial S, P, O for (Q_i, K_j, V_j)
        Online softmax update m_i, ℓ_i, O_i
    Final normalize O_i / ℓ_i, write to HBM
```

각 Q block 이 fully owned by one thread block — no cross-block sync.

### 정의 4.2 — Causal Mask Optimization (v2)

Causal: $S_{ij} = -\infty$ for $j > i$. Lower triangle 만 compute:
$$
\text{FLOPs}_{\text{causal}} = \text{FLOPs}_{\text{full}} / 2
$$

v2 가 explicit 한 lower-triangle skip — block 단위로 $j > i$ 인 block 전체 skip.

### 정의 4.3 — FlashAttention-3 의 Pipeline (Hopper)

3-stage async:
1. **Copy stage** (TMA): K, V block from HBM to SMEM
2. **Matmul stage** (WGMMA): S = Q · K^T using async Tensor Core
3. **Softmax stage**: rescale, update O

세 stage 가 다른 K, V block 에 대해 동시 진행 — overlap.

### 정의 4.4 — FP8 Support

H100 의 E4M3 (1 sign + 4 exp + 3 mantissa) FP8: range $[-448, 448]$, 16 levels of mantissa. Attention score 에 적용 — output 정확도 거의 BF16 와 동등.

---

## 🔬 정리와 증명

### 정리 4.1 — v2 의 Speedup over v1

A100 측정 (Dao 2023): $N = 4096, D = 64$ 에서 v1: 340 GB/s, v2: 580 GB/s — 1.7× 추가 speedup.

이유:
1. Sequential write per Q block — atomic operation 제거
2. Causal mask 의 explicit lower triangle (50% compute 절감 in causal model)
3. Better warp scheduling

### 정리 4.2 — v3 Async 의 Utilization

H100 에서 v3 가 peak FLOPs 의 75% 도달 (vs v2 의 35%). 이유:
1. TMA + WGMMA pipeline 으로 memory + compute overlap
2. FP8 의 2× throughput

### 정리 4.3 — FP8 Attention 의 Accuracy

E4M3 의 weight + BF16 의 accumulator + per-tensor scaling → BF16-quality attention output. **정확도 손실 < 0.1% perplexity** in LLM benchmarks.

### 정리 4.4 — v3 의 Production Adoption

H100 LLM inference (vLLM, TensorRT-LLM) 의 default — v1 대비 2-3× attention throughput.

---

## 💻 구현 검증

### 실험 1 — v1 vs v2 Speedup (causal)

```python
import torch
import torch.nn.functional as F

# Causal attention
def causal_attn(Q, K, V):
    return F.scaled_dot_product_attention(Q, K, V, is_causal=True)

# Non-causal
def full_attn(Q, K, V):
    return F.scaled_dot_product_attention(Q, K, V)

import torch.utils.benchmark as bench

N = 4096
Q = K = V = torch.randn(1, 12, N, 64, device='cuda', dtype=torch.float16)
t_full = bench.Timer('full_attn(Q, K, V)', globals=globals()).timeit(50)
t_causal = bench.Timer('causal_attn(Q, K, V)', globals=globals()).timeit(50)
print(f"Full: {t_full.mean*1000:.2f}ms, Causal: {t_causal.mean*1000:.2f}ms")
print(f"Causal speedup: {t_full.mean/t_causal.mean:.2f}×")  # ~1.5-1.7× (v2 의 lower triangle)
```

### 실험 2 — flash-attn 라이브러리 사용

```python
# pip install flash-attn
from flash_attn import flash_attn_func

# Format: (B, N, H, D) — 다른 layout
Q = K = V = torch.randn(1, 4096, 12, 64, device='cuda', dtype=torch.float16)
O = flash_attn_func(Q, K, V, causal=True, dropout_p=0.0)
print(O.shape)  # (1, 4096, 12, 64)
```

### 실험 3 — H100 FP8 Attention (preview)

```python
# 실제 FP8 attention 은 TransformerEngine (NVIDIA) 사용
# import transformer_engine.pytorch as te

# fp8_recipe = te.fp8.DelayedScaling(margin=0, interval=1, fp8_format=te.fp8.Format.E4M3)
# with te.fp8_autocast(enabled=True, fp8_recipe=fp8_recipe):
#     O = attention_fp8(Q, K, V)

# H100 only — A100 에서는 fallback to BF16
```

### 실험 4 — Backward Memory 비교

```python
# v1 vs v2 backward memory (training mode)
Q = K = V = torch.randn(1, 12, 8192, 64, device='cuda', dtype=torch.float16, requires_grad=True)

torch.cuda.reset_peak_memory_stats()
O = F.scaled_dot_product_attention(Q, K, V)
O.sum().backward()
print(f"Flash backward peak: {torch.cuda.max_memory_allocated()/1e6:.0f} MB")
# vs Standard would OOM at this N
```

---

## 🔗 실전 활용

| GPU | 권장 |
|-----|------|
| V100 (Volta) | FlashAttention v1 (FP16) |
| A100 (Ampere) | FlashAttention v2 (BF16) |
| H100 (Hopper) | FlashAttention v3 (FP8, async) |
| Consumer GPU (3090, 4090) | v2 (FP16) |
| Mobile / Edge | xformers efficient attention (less memory) |

---

## ⚖️ 가정과 한계

- v3 의 FP8 은 LLM 같은 large model 에서만 stable — small model 에서 numerical issue.
- TMA, WGMMA 는 H100+ 만 — 다른 GPU 에서는 v2 fallback.
- Custom attention pattern (sparse, sliding) 은 v2/v3 미지원 — xformers 또는 custom kernel.
- Block size 가 GPU 별 다름 — sub-optimal block size 시 효과 감소.
- v3 의 implementation complexity — Triton 또는 CUDA C++ 의 expert level.

---

## 📌 핵심 정리

| Version | Year | 핵심 개선 |
|---------|------|---------|
| v1 (Dao 2022) | 2022 | Online softmax + tiling, $O(N)$ memory |
| v2 (Dao 2023) | 2023 | Outer loop swap, causal mask, 1.7× speedup |
| v3 (Shah 2024) | 2024 | Hopper async (TMA, WGMMA, FP8), 2× more |

> **핵심**: v1 의 algorithmic breakthrough → v2 의 work partitioning 정밀화 → v3 의 hardware async 활용. SOTA LLM serving 의 표준.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: Causal attention 에서 v2 의 compute 절감?

<details>
<summary>해설</summary>

Lower triangle 만: $N(N+1)/2$ 개 (vs $N^2$ full). 약 50% compute 절감. v1 도 mask 후 prune 했지만 block-level 의 explicit skip 이 v2 의 추가 효율 — block $j > i$ 전체 skip.
</details>

**문제 2 (심화)**: v3 의 3-way async pipeline 의 throughput utilization 분석.

<details>
<summary>해설</summary>

(1) Copy (TMA): HBM → SMEM, latency $T_{\text{copy}}$. (2) Matmul (WGMMA): SMEM → Tensor Core, latency $T_{\text{mm}}$. (3) Softmax + scale: latency $T_{\text{sm}}$. Async pipeline 의 total time = $\max(T_{\text{copy}}, T_{\text{mm}}, T_{\text{sm}}) \cdot N_{\text{iterations}}$ (idle 없을 때). Sequential 은 $\sum T \cdot N_{\text{iter}}$. 3 stage 가 비슷하면 3× speedup, 한 stage dominant 면 부분 효과. 잘 balance 한 v3 의 measured: 1.5-2× over v2.
</details>

**문제 3 (논문 비평)**: FlashAttention 의 future direction (v4?)?

<details>
<summary>해설</summary>

(1) **Sparse attention pattern** — block-sparse Flash 가 specific pattern (sliding window, longformer) 에서 가능. (2) **Long-context optimization** — KV cache compression integrate, ring attention (multi-GPU). (3) **MoE attention** — expert 별 separate Flash. (4) **Pre-rotated KV cache (RoPE)** — Flash 안에서 rotation. (5) **Variable-length sequence batch** — padding 없는 packed sequence. → 이미 Flash-3 외 여러 variant 가 production stack 에 통합 중.
</details>

---

<div align="center">

[◀ 이전 (03. FlashAttention)](./03-flashattention.md) · [📚 README](../README.md) · [다음 ▶ (05. Kernel Fusion)](./05-kernel-fusion.md)

</div>
