# 04. Hardware-Software Co-design — GPU Feature 와 효율화의 궁합

## 🎯 핵심 질문

- GPU memory hierarchy (HBM ↔ L2 ↔ SMEM/SRAM ↔ Register) 의 latency·bandwidth 차이는 효율화 기법 설계에 어떻게 영향을 주는가?
- Tensor Core (FP16, BF16, TF32, FP8) 와 Sparse Tensor Core (2:4) 의 hardware 가속이 어떤 효율화 기법과 궁합인가?
- INT8 DP4A · cuBLASLt · cuSPARSELt 같은 vendor library 의 활용이 왜 wall-clock speedup 의 결정적 요소인가?
- "Unstructured pruning 90% 인데 실제 1.5× 도 안 빠르다" 는 현상이 왜 발생하는가 — Sparse Tensor Core 의 N:M 제약?

---

## 🔍 왜 Hardware 를 알아야 하는가

알고리즘 측 압축률과 실제 wall-clock speedup 은 **종종 dramatic 하게 괴리** 합니다. 이론 sparsity 95% 가 wall-clock 1.2× 인 경우가 흔합니다. 이유는:

1. **Memory bandwidth 가 종종 진짜 병목** — FLOPs 줄여도 HBM access 그대로면 속도 같음.
2. **Hardware 가 dense 연산에 최적화** — Tensor Core 는 dense GEMM 에만, sparse 는 별도 unit 필요.
3. **Vendor library 가 not-yet-supported 면 fallback** — 최신 알고리즘이 cuSPARSELt 미지원이면 PyTorch 의 native 로 — 느림.

이 문서는 GPU 의 핵심 feature 와 각 효율화 기법의 궁합을 정리합니다.

---

## 📐 수학적 선행 조건

- 컴퓨터 구조: cache hierarchy, bandwidth vs latency
- (선택) PyTorch Internals — CUDA kernel, warp, SM
- 정의: TFLOPS, GB/s, arithmetic intensity (Ch1-01)

---

## 📖 직관적 이해

### GPU Memory Hierarchy (A100 기준)

```
┌──────────────────────────────────────┐  capacity   bandwidth     latency
│ HBM (off-chip)        80 GB    1.55 TB/s    400 ns    ← roofline 의 β
├──────────────────────────────────────┤
│ L2 cache              40 MB    4 TB/s       100 ns
├──────────────────────────────────────┤
│ SMEM / L1 (per SM)    192 KB   ~19 TB/s     20 ns     ← FlashAttention 의 SRAM
├──────────────────────────────────────┤
│ Register (per thread) 256 reg  ~80 TB/s     1 cycle   ← inner loop 의 hot data
└──────────────────────────────────────┘
```

**비유**: HBM = 창고 (멀고 큼), L2 = 사무실 캐비닛 (가까움), SMEM = 책상 위 (즉시), Register = 손에 든 책.

### Tensor Core 의 위치

각 SM 에 **4 Tensor Core** (A100 기준), 각 Tensor Core 는 1 cycle 에 $4 \times 4 \times 4$ FP16 matmul. 모이면 312 FP16 TFLOPS — FP32 (19.5 TFLOPS) 의 16×.

```
FP32  ──┐
FP16  ──┤ 16×
BF16  ──┤ 16× (range 우월, precision 동일)
TF32  ──┤ 8×  (FP32 호환 mode)
INT8  ──┤ 32× (DP4A)
INT4  ──┤ 64×
FP8   ──┘ 32× (Hopper)
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — Memory Hierarchy Bandwidth

각 layer $i$ 의 bandwidth $\beta_i$ 와 capacity $c_i$:
$$
\beta_{\text{HBM}} \ll \beta_{\text{L2}} \ll \beta_{\text{SMEM}} \ll \beta_{\text{reg}}
$$

**Effective bandwidth** for an operation:
$$
\beta_{\text{eff}} = \frac{\text{bytes accessed}}{\text{time}}
$$

Operation 이 SMEM 에 fit 하면 HBM bandwidth 회피 가능 — FlashAttention 의 핵심 (Ch6-03).

### 정의 4.2 — Tensor Core Operation

A100 의 mma instruction: $D = A \cdot B + C$, $A, B$ FP16/BF16, $C, D$ FP32. Block size $16 \times 16 \times 16$. Hopper 의 WGMMA: warp-group 단위 async matmul.

### 정의 4.3 — Sparse Tensor Core (Ampere)

**Constraint**: 4 개 연속 weight 중 2 개 0 (2:4 sparsity). Hardware 가 0 인 element 를 skip — dense 대비 정확히 2× TFLOPS. **Granularity**: weight matrix 의 row 방향 4-element block.

### 정의 4.4 — INT8 / INT4 Inference Path

INT8 GEMM: weight + activation 모두 INT8 → DP4A (4-element dot product) → INT32 accumulator → FP16/FP32 output (dequantize). cuBLASLt 의 INT8 path.

---

## 🔬 정리와 증명

### 정리 4.1 — Roofline 의 Hardware 의존

같은 algorithm (e.g., attention) 이 GPU 종류에 따라 memory-bound vs compute-bound 가 달라짐. AI boundary $= \pi/\beta$:

| GPU | $\pi$ (FP16 TFLOPS) | $\beta$ (TB/s) | AI boundary |
|-----|---------------------|----------------|-------------|
| V100 | 125 | 0.9 | 139 |
| A100 | 312 | 1.55 | 201 |
| H100 | 989 | 3.35 | 295 |

H100 으로 갈수록 boundary 증가 — **memory-bound 영역 확대**, FlashAttention 의 가치 증가.

### 정리 4.2 — Unstructured Pruning 의 Hardware Limit

Unstructured sparsity $s$ 라도 wall-clock speedup 은 일반적으로 $\ll 1/(1-s)$. 이유:
1. **Tensor Core unusable** — irregular sparsity 는 dense matrix unit 못 씀.
2. **Index overhead** — CSR/CSC 같은 sparse format 의 metadata 가 추가 bandwidth.
3. **Branch divergence** — warp 안에서 thread 별 다른 sparsity → SIMT 효율 저하.

→ **Structured sparsity** (channel pruning, N:M) 이 hardware-friendly $\square$.

### 정리 4.3 — N:M Sparsity 의 정확히 2× Speedup

Sparse Tensor Core 는 4 element 중 2 element 만 multiply → throughput 정확히 2× (Mishra 2021 측정). 압축률 50% 와 일치.

### 정리 4.4 — Mixed Precision 의 정확도 분석

**Recipe** (Micikevicius 2018):
- Weights · activations: FP16
- Accumulator: FP32 (mma instruction 의 output)
- Master weights: FP32 (optimizer 가 보존)
- Loss scale: gradient underflow 방지

→ FP32 대비 정확도 거의 동일, 메모리 1/2, 속도 2-4× $\square$.

---

## 💻 구현 검증

### 실험 1 — Memory Hierarchy Bandwidth 측정

```python
import torch
import time

def measure_bandwidth(size_bytes, n_iter=100):
    n = size_bytes // 4  # FP32
    a = torch.randn(n, device='cuda')
    b = torch.randn(n, device='cuda')
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(n_iter): c = a + b
    torch.cuda.synchronize()
    t = time.perf_counter() - t0
    bw = (3 * size_bytes * n_iter) / t / 1e9   # 3 = read a + read b + write c
    return bw

for size_MB in [1, 10, 100, 1000]:
    print(f"{size_MB}MB: {measure_bandwidth(size_MB * 1024 * 1024):.1f} GB/s")
# 작은 size → cache hit (높은 BW), 큰 size → HBM bound
```

### 실험 2 — Tensor Core 활용 측정

```python
import torch.utils.benchmark as bench

# FP32 (Tensor Core 못 씀)
A32 = torch.randn(4096, 4096, device='cuda', dtype=torch.float32)
B32 = torch.randn(4096, 4096, device='cuda', dtype=torch.float32)
t32 = bench.Timer('A @ B', globals={'A': A32, 'B': B32}).timeit(100)

# FP16 (Tensor Core 사용)
A16 = A32.half(); B16 = B32.half()
t16 = bench.Timer('A @ B', globals={'A': A16, 'B': B16}).timeit(100)

print(f"FP32: {t32.mean*1000:.2f}ms, FP16: {t16.mean*1000:.2f}ms")
print(f"Speedup: {t32.mean/t16.mean:.1f}×")
# A100 에서 ~10-12× speedup
```

### 실험 3 — N:M Sparsity Speedup (cuSPARSELt 필요)

```python
# PyTorch 2.1+ 의 to_sparse_semi_structured
from torch.sparse import to_sparse_semi_structured

def make_2_4_sparse(W):
    """4 element 중 magnitude 큰 2 개만 보존"""
    shape = W.shape
    W4 = W.reshape(-1, 4)
    _, idx = W4.abs().topk(2, dim=1)
    mask = torch.zeros_like(W4).scatter_(1, idx, 1)
    return (W4 * mask).reshape(shape)

W = torch.randn(4096, 4096, device='cuda', dtype=torch.float16)
W_sparse_dense = make_2_4_sparse(W)

# Dense GEMM
x = torch.randn(4096, 4096, device='cuda', dtype=torch.float16)
t_dense = bench.Timer('W @ x', globals={'W': W_sparse_dense, 'x': x}).timeit(100)

# 2:4 Sparse GEMM (cuSPARSELt)
W_2_4 = to_sparse_semi_structured(W_sparse_dense)
t_sparse = bench.Timer('W @ x', globals={'W': W_2_4, 'x': x}).timeit(100)
print(f"Speedup: {t_dense.mean/t_sparse.mean:.2f}×")  # 약 2×
```

### 실험 4 — INT8 GEMM 속도

```python
# torch.ao.quantization 또는 bitsandbytes 사용
import bitsandbytes as bnb

W_int8, state = bnb.functional.quantize_blockwise(W.float())
# Linear layer 호환 inference path
# A100: INT8 vs FP16 ≈ 1.5-2× speedup (bandwidth 우선 효과)
```

---

## 🔗 실전 활용

| 효율화 기법 | Hardware feature | 효과 |
|-----------|------------------|------|
| FP16 mixed precision | Tensor Core (V100+) | 2-4× 속도, 1/2 메모리 |
| BF16 | Tensor Core (A100+) | FP16 + range 안정성 |
| FP8 | Tensor Core (H100+) | 추가 2× 속도 |
| 2:4 Structured Pruning | Sparse Tensor Core (A100+) | 정확히 2× (Sparse) |
| INT8 GEMM | DP4A · cuBLASLt | 4× compute, BW 절감 |
| INT4 GPTQ | bitsandbytes / TensorRT-LLM | weight bandwidth 4× 절감 |
| FlashAttention | SMEM 사용 → HBM 회피 | memory-bound 탈출 |
| KV cache INT8 | bandwidth + capacity 모두 | long context 가능 |

---

## ⚖️ 가정과 한계

- Vendor library 의존성 — 최신 GPU 에서 최신 라이브러리 미지원이면 알고리즘 우월해도 wall-clock 손해.
- 측정 시 thermal throttling 주의 — 5분 sustained 와 1초 burst 결과 다름.
- Sparse Tensor Core 는 inference 만 — training 의 backward 는 dense 로 변환해야 (transpose).
- INT8 weight + FP16 activation 같은 mixed quantization 은 dequant overhead 가 BW 이득을 상쇄할 수 있음 (kernel fusion 필요).

---

## 📌 핵심 정리

| Hardware feature | 가속 대상 | 챕터 |
|-----------------|---------|------|
| HBM bandwidth | memory-bound op (attention, embedding) | Ch6-01, 02 |
| Tensor Core (FP16/BF16) | GEMM | Ch6 전반 |
| Sparse Tensor Core (2:4) | structured pruning | Ch2-06 |
| DP4A · cuBLASLt INT8 | INT8 GEMM | Ch3-02, 03 |
| TMA · WGMMA (Hopper) | async kernel | Ch6-04 |
| SMEM (192KB/SM) | tiling | Ch6-03 |

> **핵심**: 알고리즘 압축률 ≠ wall-clock speedup. 항상 hardware-software 궁합 검증.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 1024×1024 FP16 matrix-vector product 의 arithmetic intensity 와 A100 에서 memory/compute-bound?

<details>
<summary>해설</summary>

FLOPs $= 2 \cdot 1024^2 \approx 2.1$M. Bytes $= 1024^2 \cdot 2 + 1024 \cdot 2 + 1024 \cdot 2 \approx 2.1$ MB. AI = FLOPs/bytes ≈ 1 → **strongly memory-bound** (A100 boundary 201). Latency = bytes/$\beta$ = 2.1MB / 1.55 TB/s ≈ 1.3 μs (HBM 만으로 결정).
</details>

**문제 2 (심화)**: Unstructured 90% sparsity 가 H100 에서 wall-clock 1.5× 도 안 나오는 이유?

<details>
<summary>해설</summary>

(1) Tensor Core/WGMMA 는 dense, irregular sparsity 무시. (2) CSR 같은 sparse format 의 index metadata 가 BW 추가. (3) Warp divergence — 같은 warp 의 thread 가 서로 다른 nonzero pattern → SIMT 효율 저하. (4) cuSPARSE 같은 sparse library 가 dense 대비 종종 느림 (overhead). 해결: N:M structured (Ch2-06) 또는 channel/filter pruning.
</details>

**문제 3 (논문 비평)**: "FP8 이 H100 에서 2× 빠르다" 는 주장이 모든 layer 에 적용되지 않는 이유?

<details>
<summary>해설</summary>

(1) 작은 GEMM (small batch, small dim) 은 launch overhead 가 dominant — precision 무관. (2) Layer norm, softmax 등 elementwise op 은 BW-bound, FP8 의 효과는 weight load 만. (3) FP8 dynamic range 가 좁아 일부 layer (gradient, attention score) 에서 overflow 위험 — fallback 필요. (4) Master weight 는 여전히 FP32, optimizer state 도 — 전체 메모리 절감은 weight 부분만. **layer-by-layer profiling** 필수.
</details>

---

<div align="center">

[◀ 이전 (03. Evaluation Metrics)](./03-evaluation-metrics.md) · [📚 README](../README.md) · [다음 ▶ (Ch2-01. Optimal Brain Damage)](../ch2-pruning/01-optimal-brain-damage.md)

</div>
