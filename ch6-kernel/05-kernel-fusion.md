# 05. Kernel Fusion — Triton 으로 직접 작성

## 🎯 핵심 질문

- 여러 elementwise op 을 한 kernel 로 합치는 것이 왜 HBM 왕복을 제거하고 latency 를 단축하는가?
- TorchInductor 의 자동 kernel fusion 과 Triton 의 수동 fusion 의 차이는?
- $y = \mathrm{GELU}(Wx + b)$ 를 single kernel 로 작성 시 SRAM 활용 흐름은?
- Linear + Activation, LayerNorm + Linear 같은 fusion pattern 의 production 효과는?

---

## 🔍 왜 Kernel Fusion 이 모든 efficient ML stack 의 기본기인가

PyTorch 의 default 는 **op-by-op execution** — 각 op 후 HBM 왕복. Modern compiler (TorchInductor, XLA) 와 Triton 이 fusion 으로 이를 제거. FlashAttention 도 fusion 의 극한 사례.

---

## 📐 수학적 선행 조건

- GPU memory hierarchy (Ch1-04)
- CUDA / Triton 의 SIMT 모델
- (선택) PyTorch Internals Deep Dive

---

## 📖 직관적 이해

### Op-by-Op vs Fused

```
y = Wx + b
z = GELU(y)

Op-by-op:
  kernel 1:  y = Wx + b      (SRAM 에서 계산, HBM write)
  kernel 2:  z = GELU(y)     (HBM read, SRAM compute, HBM write)
  
  HBM access: y (write) + y (read) = 2× HBM traffic for y

Fused:
  kernel 1:  y = Wx + b → keep in SRAM/register
             z = GELU(y) → directly compute
             write z to HBM
  
  HBM access: z (write) only — 50% 절감
```

### TorchInductor (자동) vs Triton (수동)

```
TorchInductor:
  PyTorch 2.0 의 default compile (torch.compile)
  Graph 분석 → fusion 자동
  표준 pattern (elementwise + GEMM) 잘 처리
  
Triton:
  수동 작성 — FlashAttention, custom matmul
  Inductor 가 못 따라가는 패턴 (irregular, complex)
  Performance 의 ceiling
```

---

## ✏️ 엄밀한 정의

### 정의 5.1 — Kernel Fusion

여러 op 의 sequence 를 single kernel 안에서 처리. 중간 결과는 register/SRAM 에만 — HBM 우회.

### 정의 5.2 — Fusion Patterns

**Vertical fusion** (같은 element 의 sequential ops):
```
y = Wx + b → ReLU(y) → 다음 layer
```

**Horizontal fusion** (다른 elements 의 같은 op):
```
y_1 = W_1 x;  y_2 = W_2 x  → batch concat → single GEMM
```

### 정의 5.3 — TorchInductor Fusion

Graph IR 분석 → element-wise group 식별 → Triton kernel 자동 생성:
```python
@torch.compile
def f(x, W, b):
    return F.gelu(F.linear(x, W, b))
# Inductor 가 fusion 적용
```

### 정의 5.4 — Triton Fused Kernel Skeleton

```python
@triton.jit
def fused_linear_gelu(X_ptr, W_ptr, B_ptr, Y_ptr, M, K, N,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr):
    # Compute output block
    pid_m, pid_n = ...
    # Load X block, W block to SRAM
    acc = tl.zeros((BLOCK_M, BLOCK_N))
    for k in range(0, K, BLOCK_K):
        x = tl.load(X_ptr + ...)
        w = tl.load(W_ptr + ...)
        acc += tl.dot(x, w)
    # Add bias and apply GELU in same kernel
    bias = tl.load(B_ptr + ...)
    acc = acc + bias
    acc = 0.5 * acc * (1 + tl.libdevice.tanh(0.7978845608 * (acc + 0.044715 * acc**3)))
    tl.store(Y_ptr + ..., acc)
```

---

## 🔬 정리와 증명

### 정리 5.1 — Fusion 의 HBM 절감 비율

$N$ 개 elementwise op 의 sequence:
- Op-by-op: $2(N-1) \cdot |X|$ HBM access (intermediate read + write)
- Fused: $0$ intermediate (only input + final output)

→ Fusion 이 HBM bandwidth $N-1$ 배 절감.

### 정리 5.2 — Memory-Bound Op 의 Fusion 의 Speedup

Memory-bound op (e.g., LayerNorm + Linear) 의 latency 가 HBM bandwidth 로 결정. Fusion 으로 HBM 절반 이하 → 거의 2× speedup.

### 정리 5.3 — TorchInductor 의 Limitation

Inductor 가 자동 fuse 못하는 케이스:
1. **Different shapes** (broadcast 의 복잡한 pattern)
2. **Recurrent dependence** (state machine)
3. **Custom op** (non-PyTorch)
→ 이런 경우 Triton 직접 작성.

### 정리 5.4 — Fusion 의 Register Pressure

너무 큰 fusion 은 register spill — performance 손실. **Sweet spot**: 2-5 op fusion. FlashAttention 같은 12-op fusion 은 careful tiling.

---

## 💻 구현 검증

### 실험 1 — Op-by-Op vs torch.compile

```python
import torch
import torch.nn.functional as F
import torch.utils.benchmark as bench

def naive(x, W, b):
    y = F.linear(x, W, b)
    z = F.gelu(y)
    return z

@torch.compile
def compiled(x, W, b):
    return F.gelu(F.linear(x, W, b))

x = torch.randn(2048, 4096, device='cuda', dtype=torch.float16)
W = torch.randn(4096, 4096, device='cuda', dtype=torch.float16)
b = torch.randn(4096, device='cuda', dtype=torch.float16)

# Warmup
for _ in range(10): compiled(x, W, b)

t_naive = bench.Timer('naive(x, W, b)', globals=globals()).timeit(100)
t_compiled = bench.Timer('compiled(x, W, b)', globals=globals()).timeit(100)
print(f"Naive: {t_naive.mean*1000:.2f}ms, Compiled: {t_compiled.mean*1000:.2f}ms")
# Compiled 가 1.5-2× 빠름 (memory-bound 영역에서)
```

### 실험 2 — Manual Triton Fused Kernel (간단)

```python
import triton
import triton.language as tl

@triton.jit
def relu_add_kernel(X_ptr, Y_ptr, Z_ptr, N, BLOCK: tl.constexpr):
    """Compute Z = ReLU(X) + Y, fused"""
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < N
    x = tl.load(X_ptr + offsets, mask=mask)
    y = tl.load(Y_ptr + offsets, mask=mask)
    z = tl.where(x > 0, x, 0.0) + y     # fused
    tl.store(Z_ptr + offsets, z, mask=mask)

# 사용
N = 1_000_000
x = torch.randn(N, device='cuda')
y = torch.randn(N, device='cuda')
z = torch.empty_like(x)
grid = lambda meta: (triton.cdiv(N, meta['BLOCK']),)
relu_add_kernel[grid](x, y, z, N, BLOCK=1024)
```

### 실험 3 — LayerNorm + Linear Fusion

```python
@triton.jit
def fused_layernorm_linear_kernel(...):
    """
    Layer norm + linear in one kernel
    1. Compute mean, var of input
    2. Normalize
    3. Apply gamma, beta
    4. Apply linear (GEMM)
    """
    # Real implementation: complex, see Triton tutorial
    pass

# 효과: BERT 의 standard 1.3-1.5× speedup vs unfused
```

### 실험 4 — Fusion Profile (Nsight)

```bash
# Profiling
nsys profile --stats=true python script.py

# Inductor 가 만든 fused kernel 의 latency 와 HBM throughput 측정
# 일반적으로 Inductor fusion 후 HBM read/write 가 30-50% 감소
```

---

## 🔗 실전 활용

| Pattern | Fusion 효과 |
|---------|-----------|
| Linear + Activation | 1.5-2× (memory-bound 시) |
| LayerNorm + Linear | 1.3-1.5× |
| Attention (FlashAttention) | 2-4× (full fusion) |
| Cross-entropy + softmax | 2× (numerical stability + fusion) |
| Conv + BN + ReLU | inference 시 fold (Ch3-02) |

---

## ⚖️ 가정과 한계

- Fusion 이 register spill 시 negative — 큰 op group 은 split.
- Inductor 의 자동 fusion 이 항상 optimal 아님 — 수동 Triton 이 30% 더 빠를 수 있음.
- Fusion 후 debugging 어려움 — middle state 가 SRAM 에만, profiler 로 확인 필요.
- Different precision 의 op 은 fusion 어려움 (FP16 + INT8 mixed).
- Backward 의 fusion 은 forward 와 별도 문제 — 별 kernel 구현.

---

## 📌 핵심 정리

| Approach | Pros | Cons |
|----------|------|------|
| Manual op-by-op | 단순 | HBM 왕복 dominant |
| TorchInductor (`torch.compile`) | 자동, drop-in | 일부 pattern 미지원 |
| Triton 수동 | 최고 성능 | 작성 어려움 |
| FlashAttention | full fusion | 일반 pattern 만 |

> **핵심**: Memory-bound op 의 fusion = HBM 왕복 제거 = 가장 직접적 latency 단축. `torch.compile` 이 default starting point.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 5 elementwise op sequence, 각 tensor 1MB, HBM bandwidth 1.5 TB/s. 비-fused vs fused HBM 시간?

<details>
<summary>해설</summary>

비-fused: 각 op 마다 1 read + 1 write = 2MB. 5 op = 10MB. Time = $10/1500 \approx 6.7$ μs. Fused: input 1MB read + output 1MB write = 2MB. Time = $2/1500 \approx 1.3$ μs. **5× 절감**.
</details>

**문제 2 (심화)**: TorchInductor 가 자동 fuse 못하는 대표 케이스와 해결?

<details>
<summary>해설</summary>

(1) **Custom autograd Function** — Inductor 가 graph 추적 못 함. **해결**: `torch.compile` 의 `mode='reduce-overhead'` 또는 직접 Triton. (2) **Dynamic shape** — runtime shape 가 매번 다른 경우. **해결**: dynamic compile 또는 padding. (3) **Out-of-band I/O** (file read in middle) — non-tensor op. **해결**: pre-load. (4) **Recurrent dependence** (RNN cell) — backward 의 graph 가 too long. **해결**: chunked compile. → Inductor 의 강점 + 한계 둘 다 알기.
</details>

**문제 3 (논문 비평)**: FlashAttention 같은 deep fusion 이 모든 attention 변형에 적용 가능한가?

<details>
<summary>해설</summary>

(1) **Sparse attention** (sliding window, longformer): block-sparse Flash 가 specific pattern 만. (2) **Cross-attention** (encoder-decoder): Q 와 K, V 가 다른 sequence — Flash 자체는 OK. (3) **Multi-query attention** (MQA, GQA): K, V 의 head 수 다름 — Flash 적용 가능 but layout 조정. (4) **Custom mask** (irregular): generic Flash 미지원, custom kernel. (5) **Sliding window + causal**: Flash-2 의 paged attention variant 또는 별 kernel. → Flash 가 default, 특수 case 는 별 implementation. **trade-off**: 일반성 vs 최적화.
</details>

---

<div align="center">

[◀ 이전 (04. FlashAttention v2/v3)](./04-flashattention-v2-v3.md) · [📚 README](../README.md) · [다음 ▶ (Ch7-01. PagedAttention)](../ch7-serving/01-paged-attention.md)

</div>
