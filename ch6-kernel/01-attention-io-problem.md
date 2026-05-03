# 01. Attention 의 IO-Awareness 문제

## 🎯 핵심 질문

- Standard attention 의 $O(N^2)$ HBM read/write 가 어떻게 memory-bound 이며 arithmetic intensity 가 낮은가?
- $S = QK^\top, P = \mathrm{softmax}(S), O = PV$ 의 단계마다 HBM 왕복이 발생하는 이유는?
- 왜 attention 의 latency 가 GPU peak compute 의 일부만 사용 — Roofline 의 어느 영역?
- FlashAttention 이 풀려는 정확한 문제 — bytes 자체 줄이기?

---

## 🔍 왜 Attention 의 IO 문제가 LLM 의 핵심 병목인가

LLM inference 의 latency profile:
- Attention: 30-50% (long context 에서 더 큼)
- MLP: 30-50%
- 기타: 5-20%

Attention 의 표준 implementation 은 **memory-bound** — HBM bandwidth 가 limit. FlashAttention (Ch6-03) 가 이 문제를 풀어 LLM serving 의 SOTA standard 가 되었습니다.

---

## 📐 수학적 선행 조건

- Roofline model · arithmetic intensity (Ch1-01)
- GPU memory hierarchy (Ch1-04)
- Self-attention 수식

---

## 📖 직관적 이해

### Standard Attention 의 5-step Pipeline

```
Step 1:  Load Q, K, V from HBM → SRAM
Step 2:  Compute S = Q K^T              → SRAM full?
         Save S → HBM (N×N matrix!)     ← 큰 HBM write
Step 3:  Read S → SRAM
         Compute P = softmax(S)
         Save P → HBM                    ← 또 N×N HBM write
Step 4:  Read P, V → SRAM
         Compute O = P V
         Save O → HBM                    ← N×D HBM write

Total HBM: O(N²) for S, P + O(ND) for I/O
       → memory-bound
```

### Arithmetic Intensity 분석

```
FLOPs:    2 N² D (QK^T) + 2 N² D (PV) ≈ 4 N²D
Bytes:    Q (ND), K (ND), V (ND), O (ND), S (N²), P (N²)
          ≈ 4ND + 2N² bytes (FP16 = 2 bytes)
          
For N=2048, D=128:
  FLOPs: 4 × 2048² × 128 ≈ 2.1 GFLOPs
  Bytes: 4 × 2048 × 128 × 2 + 2 × 2048² × 2 ≈ 18 MB
  AI = FLOPs / Bytes = 2.1G / 18M ≈ 117

A100 boundary: 201 → AI < 201, memory-bound
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — Standard Attention

$Q, K, V \in \mathbb{R}^{N \times D}$:
$$
S = \frac{Q K^\top}{\sqrt{D}} \in \mathbb{R}^{N \times N}
$$
$$
P = \mathrm{softmax}(S) \in \mathbb{R}^{N \times N}
$$
$$
O = P V \in \mathbb{R}^{N \times D}
$$

### 정의 1.2 — HBM Access Count

GPU 의 메모리는 layered: HBM (large, slow) ↔ SRAM (small, fast). Algorithm 의 HBM access:
- Standard attention: $\Theta(ND + N^2)$
- $N^2$ 부분이 dominant when $N \gg D$

### 정의 1.3 — Memory-Bound Regime

Arithmetic intensity $\mathrm{AI} = \mathrm{FLOPs} / \mathrm{bytes}$. Memory-bound:
$$
\mathrm{AI} < \pi_{\text{peak}} / \beta
$$

Operation 의 latency 가 bandwidth 만으로 결정 — compute 는 idle.

### 정의 1.4 — Backward 의 Memory 문제

Backward 시 forward 의 $S$ 또는 $P$ 가 필요 → HBM 에 저장 (training 의 activation memory).
- Storing $P$ ($N \times N$): $N = 8192$ 면 67MB per layer.
- 32 layer × 67MB = 2 GB peak activation memory.
- Long context 에서 polynomial scaling.

---

## 🔬 정리와 증명

### 정리 1.1 — Standard Attention 의 Time Complexity

$$
T_{\text{compute}} = O(N^2 D) \quad \text{FLOPs}
$$
$$
T_{\text{memory}} = \frac{O(N D + N^2)}{\beta} \quad \text{bytes / bandwidth}
$$

$N \gg D$ 일 때 $N^2$ HBM bytes 가 dominant → $T_{\text{memory}} \gg T_{\text{compute}} / \pi$ → memory-bound.

### 정리 1.2 — AI 의 N 의존성

$$
\mathrm{AI} = \frac{O(N^2 D)}{O(N^2 + ND)} \approx O(D) \quad \text{for large } N
$$

→ AI 가 $N$ 과 무관하게 $O(D)$ — D 가 작을수록 memory-bound 심각.

### 정리 1.3 — Backward Activation Memory 의 Bound

Forward 후 backward 를 위해 $P$ 또는 $S$ 저장 → $O(N^2)$ memory per layer. Total training memory:
$$
M_{\text{act}} = O(L \cdot B \cdot H \cdot N^2)
$$
($L$: layer, $B$: batch, $H$: head). Long context training 의 fundamental 한계.

### 정리 1.4 — FlashAttention 의 Theoretical Improvement

FlashAttention (Ch6-03) 의 HBM access:
$$
\Theta\!\left(\frac{N^2 D}{M}\right) \quad (M: \text{SRAM size})
$$

$M$ 클수록 $N^2/M$ 배 감소 → $N^2$ 의 HBM 저장 회피. Exact (no approximation).

---

## 💻 구현 검증

### 실험 1 — Standard Attention 의 HBM 사용 측정

```python
import torch
import torch.nn.functional as F

def standard_attention(Q, K, V, scale=None):
    """
    Q, K, V: (B, H, N, D)
    HBM 왕복: S, P 저장
    """
    if scale is None: scale = Q.shape[-1] ** -0.5
    S = (Q @ K.transpose(-2, -1)) * scale   # (B, H, N, N)  ← HBM
    P = S.softmax(-1)                       # (B, H, N, N)  ← HBM 또
    O = P @ V                               # (B, H, N, D)
    return O

# Memory peak 측정
torch.cuda.reset_peak_memory_stats()
B, H, N, D = 1, 12, 2048, 128
Q = torch.randn(B, H, N, D, device='cuda', dtype=torch.float16)
K = torch.randn(B, H, N, D, device='cuda', dtype=torch.float16)
V = torch.randn(B, H, N, D, device='cuda', dtype=torch.float16)
O = standard_attention(Q, K, V)
print(f"Peak memory: {torch.cuda.max_memory_allocated()/1e6:.1f} MB")
# N²=4M entries × FP16 × H = 12 → 96 MB just for S, P
```

### 실험 2 — Arithmetic Intensity 추정

```python
def measure_AI(N, D, dtype_bytes=2):
    flops = 4 * N**2 * D    # QK^T (2N²D) + PV (2N²D)
    bytes_io = 4 * N * D * dtype_bytes + 2 * N**2 * dtype_bytes  # Q,K,V,O + S,P
    return flops / bytes_io

for N in [512, 1024, 2048, 4096, 8192]:
    print(f"N={N}: AI = {measure_AI(N, D=128):.1f} (A100 boundary: 201)")
# N 변해도 AI ~ D 근처
```

### 실험 3 — Latency Roofline 측정

```python
import torch.utils.benchmark as bench

for N in [512, 1024, 2048, 4096]:
    Q = K = V = torch.randn(1, 12, N, 128, device='cuda', dtype=torch.float16)
    t = bench.Timer('standard_attention(Q, K, V)',
                    globals={'standard_attention': standard_attention, 'Q': Q, 'K': K, 'V': V}).timeit(50)
    bytes_total = 4 * N * 128 * 2 + 2 * N**2 * 2
    achieved_bw = bytes_total / (t.mean * 1e9)
    print(f"N={N}: {t.mean*1000:.2f} ms, {achieved_bw:.0f} GB/s (HBM peak ~1500 GB/s)")
# Achieved BW ≈ 70-80% of peak → memory-bound 확인
```

### 실험 4 — Flash vs Standard 비교 (preview Ch6-03)

```python
# PyTorch 2.0+ 의 scaled_dot_product_attention 가 자동으로 FlashAttention 사용
import torch.nn.functional as F

# Standard
t_std = bench.Timer('standard_attention(Q, K, V)', globals=...).timeit(50)
# Flash
t_flash = bench.Timer('F.scaled_dot_product_attention(Q, K, V)', globals=...).timeit(50)
print(f"Speedup: {t_std.mean / t_flash.mean:.2f}×")  # 2-4×
```

---

## 🔗 실전 활용

| Context | Memory 문제 |
|---------|-----------|
| Short context (N < 1024) | 일반적으로 OK |
| Long context (N > 4096) | $O(N^2)$ 가 critical, Flash 필수 |
| Training | Activation memory 폭증 |
| Inference (decoding) | KV cache 의 $O(N)$ 별도 |
| Multi-head | Memory 의 H 배 추가 |

---

## ⚖️ 가정과 한계

- AI 분석은 single-head, single-batch — multi-head batched 에서 약간 변함.
- HBM bandwidth 는 측정 환경 (thermal, contention) 에 의존.
- Cache hit (L2) 가 일부 HBM access 를 대체 — 작은 N 에서 무시 못 함.
- Multi-GPU 시 NVLink/PCIe 가 또 다른 BW 한계 — single GPU 의 분석 한계.

---

## 📌 핵심 정리

$$
\boxed{\text{Standard attention HBM access} = \Theta(ND + N^2), \quad \mathrm{AI} \approx O(D)}
$$

| Component | Memory Footprint |
|-----------|----------------|
| Q, K, V load | $O(ND)$ |
| S, P storage | $O(N^2)$ ← dominant |
| O store | $O(ND)$ |
| Backward | $O(N^2)$ activation |

> **핵심**: Attention 은 standard implementation 에서 memory-bound — FlashAttention 이 SRAM tiling 으로 $O(N^2)$ HBM 회피.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: $N = 8192, D = 128, H = 32, B = 1$ 의 standard attention 의 S+P storage (FP16)?

<details>
<summary>해설</summary>

$2 \cdot N^2 \cdot 2 (\text{S, P}) \cdot H = 2 \cdot 8192^2 \cdot 2 \cdot 32 = 8.6$ GB. Single layer 만으로 H100 의 HBM 의 10%. Long context training 의 fundamental 한계.
</details>

**문제 2 (심화)**: AI 가 $D$ 에 의존하므로 D 키우면 compute-bound 되는데, 왜 D 를 임의로 키울 수 없는가?

<details>
<summary>해설</summary>

(1) **Quality**: $D$ 는 model capacity — 무한 키우면 overfitting + computational cost. (2) **D 와 head 수의 trade-off**: 같은 model dim 에서 더 큰 D 는 더 적은 H — multi-head 의 표현력 손실. (3) **Memory of QKV**: $D$ 키우면 weight matrix 의 memory 도 비례 증가. (4) **Heuristic**: $D = 64, 128, 256$ 가 표준 (transformer 의 hyperparameter convention). FlashAttention 이 D 를 키우지 않고 효율 향상.
</details>

**문제 3 (논문 비평)**: Linear attention (Performer, Linformer) 이 attention 의 $O(N^2)$ 를 $O(N)$ 로 줄이는데, 왜 FlashAttention 이 더 인기?

<details>
<summary>해설</summary>

(1) **Approximation**: Linear attention 은 softmax 의 kernel approximation — exact 가 아님. Quality 손실 일부. (2) **FlashAttention 은 exact** — 같은 결과, 빠르게. (3) **Adoption**: 기존 model (BERT, GPT) 의 weight 그대로 inference 가능 (FlashAttention drop-in). Linear attention 은 별도 학습 필요. (4) **Hardware efficiency**: FlashAttention 의 SRAM tiling 이 compiler-friendly. → exact + drop-in 의 조합이 industrial 표준 결정.
</details>

---

<div align="center">

[◀ 이전 (Ch5-04. Hybrid Compression)](../ch5-lowrank-hybrid/04-hybrid-compression.md) · [📚 README](../README.md) · [다음 ▶ (02. Online Softmax)](./02-online-softmax.md)

</div>
