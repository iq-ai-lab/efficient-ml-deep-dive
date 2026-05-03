# 06. Structured Pruning과 N:M Sparsity (NVIDIA Ampere)

## 🎯 핵심 질문

- 왜 unstructured pruning 90% 도 wall-clock 1.5× 미만인가 — Tensor Core 의 dense 가정?
- N:M sparsity ($m$ 개 중 $n$ 개 0) 가 어떻게 hardware 에서 정확히 $m/n$ × speedup 을 보장하는가?
- 2:4 sparsity (NVIDIA Ampere) 의 Sparse Tensor Core 가 weight 를 어떻게 표현·압축·skip 하는가?
- Channel/filter pruning 의 graph rewriting (다음 layer 의 input dim 동기화) 은 왜 trickier 한가?
- Pruning + Quantization + Tensor Core 의 누적 speedup 가능성은?

---

## 🔍 왜 N:M Sparsity 가 Production 의 표준이 되었나

Unstructured pruning 의 wall-clock 한계는 hardware 와 algorithm 의 mismatch:
- Sparse Tensor Core (Ampere+) 는 **고정된 sparsity pattern** 만 가속
- 2:4 = 4 element 중 정확히 2 개 0 → hardware 가 deterministic skip → **2× exact**

이 문서는 hardware-software co-design 의 가장 성공적인 사례 (NVIDIA 의 2:4) 를 분석합니다.

---

## 📐 수학적 선행 조건

- Hardware Co-design (Ch1-04) — Tensor Core, Sparse Tensor Core
- Magnitude Pruning (Ch2-03) — selection criterion
- Linear algebra: matrix-vector product 의 element 단위 분해

---

## 📖 직관적 이해

### Sparse Tensor Core 의 동작 (2:4)

```
Weight row (4 elements):  [w_0, w_1, w_2, w_3]
                              ↓ N:M = 2:4 mask
                          [w_0,  0,  w_2,  0 ]   ← 4 중 2 개 0

Compressed storage:  values [w_0, w_2]  (2 element)
                     index  [0, 2]      (각 weight 의 원래 위치, 2-bit each)

Activation row:      [a_0, a_1, a_2, a_3]
                              ↓ index 로 select
                     [a_0, a_2]

Dot product:  w_0·a_0 + w_2·a_2  (2 ops, not 4)
                                  ↑ 정확히 1/2
```

**핵심**: hardware 가 index 를 보고 unselected activation 을 자동 skip → **dense 의 정확히 1/2 cycles**.

### Unstructured 와의 차이

```
Unstructured 90% sparse:
  [0, 0, w_2, 0, 0, w_5, 0, 0, ..., w_99]   (irregular)
  Tensor Core 못 씀 → fallback to scalar/SIMD → 종종 dense 보다도 느림

2:4 sparse (50% sparse):
  [w_0, 0, w_2, 0,  0, w_5, w_6, 0,  w_8, w_9, 0, 0, ...]   (regular pattern)
  Sparse Tensor Core → 2× speed
```

Sparsity ratio 만 보면 unstructured 가 우월 (90% vs 50%) 이지만 **hardware 효율** 에서 N:M 압승.

---

## ✏️ 엄밀한 정의

### 정의 6.1 — N:M Sparsity

Weight matrix $W$ 의 row 를 길이 $M$ block 으로 분할. 각 block 안에서 **정확히 $N$ 개 nonzero**:
$$
\sum_{j \in \text{block}} \mathbf{1}[w_j \neq 0] = N \quad \text{for every block}
$$

**Sparsity** $= 1 - N/M$. 2:4 의 경우 50%.

### 정의 6.2 — N:M Mask 생성 (Magnitude-based)

각 block 에서 magnitude top-$N$ 을 keep:
```
W_reshape = W.reshape(-1, M)        # blocks
top_idx = W_reshape.abs().topk(N, dim=1).indices
mask = scatter(top_idx → 1)
W_pruned = W * mask
```

### 정의 6.3 — Channel/Filter Pruning

**Filter pruning**: $W \in \mathbb{R}^{C_o \times C_i \times k \times k}$ 의 $C_o$ 차원에서 일부 filter 통째로 제거. 출력 channel 수 자체 감소.

**Channel pruning**: $C_i$ 차원의 일부 input channel 제거. 다음 layer 의 input 도 동기 변경 필요.

### 정의 6.4 — Sparse Tensor Core Format (NVIDIA)

Compressed: weight (FP16 × $N$ per block) + 2-bit index (per kept weight in 4-element block, since $\log_2(4) = 2$). 그래서 4-element block 의 storage:
- Dense: 4 × 16 = 64 bits
- 2:4: 2 × 16 + 2 × 2 = 36 bits → **44% storage** (compute 는 50%)

---

## 🔬 정리와 증명

### 정리 6.1 — N:M Speedup 의 정확한 lower bound

Sparse Tensor Core 의 throughput = $M/N$ × dense throughput (no overhead in steady state).

**증명 sketch**: 각 cycle 에 dense 는 4-element dot product, 2:4 는 2-element + 2-bit index lookup (free). 동일 cycle 에 2× 작업 → 2× throughput. NVIDIA A100 측정 (Mishra 2021): GEMM 에서 정확히 ~2× $\square$.

### 정리 6.2 — 2:4 Magnitude Pruning 의 Acc Drop

ImageNet ResNet-50: dense 76.1%, 2:4 magnitude 75.8% (0.3% drop). Re-train 후 76.0% 회복. Wall-clock 1.7-2× speedup → **Pareto 우월** (Ch1-03 의 frontier 이동).

### 정리 6.3 — 2:4 의 Storage Saving

Block 단위 storage: $N \cdot \text{bits}_w + N \cdot \log_2 M$ bits per block of size $M$. 2:4: $2 \cdot 16 + 2 \cdot 2 = 36$ bits vs dense 64 bits → 44% storage.

### 정리 6.4 — Filter Pruning 의 그래프 의존성

Conv layer $L_k$ 의 output channel $i$ prune 시:
1. $L_k$ 의 weight $W_k[i, :, :, :]$ 제거
2. $L_{k+1}$ 의 input channel $i$ 의 weight $W_{k+1}[:, i, :, :]$ 동기 제거
3. Skip connection (ResNet) 시 add 의 channel 정렬 — same indices on both branches

**그래프 rewriting** 의 복잡성 — 자동화 도구 (torch-pruning) 필요.

---

## 💻 PyTorch 구현 검증

### 실험 1 — 2:4 Mask 생성

```python
import torch

def make_2_4_mask(W):
    """4 element 중 magnitude 큰 2 개만 keep"""
    shape = W.shape
    W_flat = W.reshape(-1, 4)
    _, top2_idx = W_flat.abs().topk(2, dim=1)
    mask = torch.zeros_like(W_flat).scatter_(1, top2_idx, 1.0)
    return (W_flat * mask).reshape(shape), mask.reshape(shape)

W = torch.randn(1024, 1024, dtype=torch.float16)
W_2_4, mask = make_2_4_mask(W)
assert (W_2_4 == 0).float().mean().item() == 0.5
print("Sparsity:", (W_2_4 == 0).float().mean().item())
```

### 실험 2 — cuSPARSELt Speedup 측정

```python
# PyTorch 2.1+ 의 to_sparse_semi_structured (cuSPARSELt 백엔드)
from torch.sparse import to_sparse_semi_structured
import torch.utils.benchmark as bench

W = torch.randn(8192, 8192, device='cuda', dtype=torch.float16)
W_2_4, _ = make_2_4_mask(W)
x = torch.randn(8192, 8192, device='cuda', dtype=torch.float16)

# Dense GEMM
t_dense = bench.Timer('W @ x', globals={'W': W_2_4, 'x': x}).timeit(100)

# 2:4 Sparse GEMM
W_sparse = to_sparse_semi_structured(W_2_4)
t_sparse = bench.Timer('W @ x', globals={'W': W_sparse, 'x': x}).timeit(100)

print(f"Dense: {t_dense.mean*1000:.2f}ms")
print(f"2:4 Sparse: {t_sparse.mean*1000:.2f}ms")
print(f"Speedup: {t_dense.mean/t_sparse.mean:.2f}×")  # ~1.7-2×
```

### 실험 3 — Channel Pruning (Filter)

```python
import torch.nn as nn

def prune_conv_filters(conv, prune_ratio=0.3):
    W = conv.weight  # (C_o, C_i, k, k)
    importance = W.abs().sum(dim=(1,2,3))  # L1-norm per filter
    n_keep = int((1 - prune_ratio) * W.shape[0])
    _, keep_idx = importance.topk(n_keep)
    keep_idx, _ = keep_idx.sort()
    new_conv = nn.Conv2d(W.shape[1], n_keep, W.shape[2:], 
                         stride=conv.stride, padding=conv.padding)
    new_conv.weight.data = W[keep_idx]
    if conv.bias is not None: new_conv.bias.data = conv.bias[keep_idx]
    return new_conv, keep_idx

def update_next_layer(next_conv, keep_idx):
    """다음 conv 의 input channel 정렬"""
    W = next_conv.weight  # (C_o', C_i, k, k)
    new_conv = nn.Conv2d(len(keep_idx), W.shape[0], W.shape[2:],
                        stride=next_conv.stride, padding=next_conv.padding)
    new_conv.weight.data = W[:, keep_idx]
    if next_conv.bias is not None: new_conv.bias.data = next_conv.bias
    return new_conv
```

### 실험 4 — N:M + INT8 + Tensor Core 누적 효과

```python
# A100 기준 추정
# 1) FP16 dense GEMM:                  base
# 2) FP16 2:4 sparse:                  ~1.7×
# 3) INT8 dense:                       ~1.5×
# 4) INT8 + 2:4 sparse:                ~2.5-3×

# bitsandbytes + cuSPARSELt 결합 시 추정 — 정확한 측정은 layer 별 profiling
# 실전 (TensorRT-LLM): combined recipe 가 5-8× LLM serving throughput
```

---

## 🔗 실전 활용

| 시나리오 | 추천 |
|---------|------|
| A100/H100 inference | 2:4 sparsity 의무 (free 2×) |
| Edge GPU (MX150 등) | Channel pruning + INT8 |
| Mobile (CPU) | Filter pruning (FLOPs 직접 감소) |
| LLM training | 2:4 + AMP — TensorRT-LLM 표준 |
| Custom ASIC | Block sparsity (e.g., 32×32 block 단위) |

---

## ⚖️ 가정과 한계

- Sparse Tensor Core 는 **inference**, **forward** — backward 에서 transpose 필요 (training 의 sparse 활용 제한).
- 2:4 의 50% sparsity 는 fixed — 더 aggressive sparsity (e.g., 1:4 = 75% sparse) 는 hardware 미지원.
- N:M 의 "block 안의 magnitude top-N" 가정 — 더 정교한 OBS-style structured 가능 (현재 연구).
- Channel pruning 의 graph rewriting 은 ResNet 같은 standard 가 아닌 custom architecture 에서 어려움.
- 2:4 + INT8 의 누적은 layer 별로 효과 다름 — small batch 시 launch overhead dominant.

---

## 📌 핵심 정리

$$
\boxed{\text{N:M sparsity: } \sum_{j \in \text{block of }M}\mathbf{1}[w_j \neq 0] = N \quad \to \quad M/N \times \text{ exact speedup}}
$$

| Pruning 종류 | Sparsity | Wall-clock | Hardware |
|------------|---------|-----------|---------|
| Unstructured 90% | 90% | < 1.5× | CPU SIMD only |
| Channel 50% | 50% | ~2× | Dense Tensor Core (size↓) |
| 2:4 N:M | 50% | ~1.7-2× | Sparse Tensor Core |
| 2:4 + INT8 | 50% precision↓ | ~3-4× | Sparse + DP4A |
| 2:4 + INT4 (LLM) | 50% precision↓ | ~5-8× | Sparse + INT4 (Hopper) |

> **핵심**: Hardware-aware sparsity (N:M) 가 production wall-clock 의 표준. Algorithm-aware sparsity (unstructured) 는 storage 만.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 4096×4096 FP16 weight 의 2:4 sparse 형태로 storage size?

<details>
<summary>해설</summary>

Block of 4: 2 FP16 + 2-bit × 2 = 36 bits/block. Block 수 = $4096^2 / 4 = 4.19$M. Total = $4.19$M × 36 / 8 ≈ 18.9 MB. Dense FP16: $4096^2 \times 2 = 33.5$ MB. 약 56% storage.
</details>

**문제 2 (심화)**: 2:4 보다 더 sparse 한 1:4 (75% sparse) 가 hardware 에서 안 가속되는 이유?

<details>
<summary>해설</summary>

Sparse Tensor Core 의 instruction 이 2:4 fixed — circuit 내부에 2-element dot product 단위 hardcoded. 1:4 는 4-element 중 1 개만 → 1-element dot product 가 필요한데 dense scalar 대비 SIMD 효율 떨어짐 (overhead 커짐). 4× speedup 의 이론적 가능성도 launch overhead, instruction granularity 한계로 실제 < 2.5×. NVIDIA 의 향후 spec 에서 확장 가능 (H200, B100 의 발표 주시).
</details>

**문제 3 (논문 비평)**: "2:4 sparsity 가 unstructured 와 같은 acc 를 낸다" 의 함정?

<details>
<summary>해설</summary>

(1) **Constraint regularization** — 2:4 는 "block 안 균일 sparsity" 강제하는데, model 이 그 pattern 에 맞춰 weight 분포 조정 (re-training 필수). (2) **Sparsity 절대값 50%** 는 unstructured 의 50%-70% 와 비슷, 90% 와 비교는 unfair. (3) **Re-train epoch 비용** — 2:4 의 acc 회복은 30% 추가 training. (4) **Acc 평가 task** — ImageNet acc 는 보존되지만 fine-grained task (medical, OOD) 에서 차이 가능. **trade-off**: hardware 친화 vs algorithm 자유도, production 에서는 전자 압승.
</details>

---

<div align="center">

[◀ 이전 (05. Movement Pruning)](./05-movement-pruning.md) · [📚 README](../README.md) · [다음 ▶ (Ch3-01. Quantization 기본 수학)](../ch3-quantization/01-quantization-basics.md)

</div>
