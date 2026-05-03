# 03. FlashAttention (Dao 2022)

## 🎯 핵심 질문

- FlashAttention 의 tiling 전략이 Q, K, V 를 SRAM block 단위로 어떻게 처리하는가?
- Online softmax (Ch6-02) 가 어떻게 partial S, P, O 를 incrementally 누적 가능하게 하는가?
- 왜 FlashAttention 이 **exact** (not approximation) 인가?
- Backward 의 recomputation 이 왜 memory $O(N)$ 으로 충분한가 — compute overhead 의 trade-off?

---

## 🔍 왜 FlashAttention 이 LLM 의 game-changer 가 되었나

Dao 2022 의 FlashAttention:
- **2-4× wall-clock speedup** (forward + backward)
- **Memory $O(N)$** (vs standard $O(N^2)$) — long context training 가능
- **Exact** — 같은 결과, approximation 없음
- **Drop-in** — 기존 model 의 attention 만 교체

3년 만에 PyTorch 의 default (`scaled_dot_product_attention`), HuggingFace, vLLM 에 모두 통합. Long context (32K+) 의 표준.

---

## 📐 수학적 선행 조건

- Online Softmax (Ch6-02)
- Attention IO 문제 (Ch6-01)
- GPU memory hierarchy (Ch1-04)

---

## 📖 직관적 이해

### Tiling 의 기본 아이디어

```
Q (N×D)         K (N×D)         V (N×D)
   ↓ split        ↓ split          ↓ split
   Q_1, ..., Q_Tr  K_1, ..., K_Tc   V_1, ..., V_Tc

Outer loop: for Q_i:
    Initialize partial output O_i, m_i, ℓ_i in SRAM
    Inner loop: for K_j, V_j:
        Load K_j, V_j to SRAM
        Compute S_ij = Q_i · K_j^T   (block 단위)
        Online softmax update (m_i, ℓ_i) with S_ij
        Update O_i += partial PV
    Write final O_i to HBM
```

→ **$N \times N$ matrix S, P 가 HBM 에 절대 저장되지 않음**.

### 왜 Exact 인가

Online softmax (Ch6-02) 의 결합법칙으로 block 단위 누적이 standard softmax 의 same result. **No approximation, just memory rearrangement**.

### Backward 의 Recomputation

```
Standard backward:  forward 의 P (N×N) 저장 → backward 시 사용
                    → memory O(N²)

Flash backward:     forward 의 m, ℓ (N) 만 저장
                    backward 시 P 를 recompute (forward 다시 한번)
                    → compute 약간 늘지만 memory O(N)
                    → trade-off 의 win (memory bottleneck 해소)
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — FlashAttention Forward

```
Q, K, V ∈ R^{N×D} in HBM
SRAM size: M bytes
Block sizes: B_r (Q), B_c (K, V)

T_r = ceil(N / B_r), T_c = ceil(N / B_c)

Initialize O = 0, ℓ = 0, m = -∞ in HBM

for i = 1, ..., T_r:
    Load Q_i (B_r × D) to SRAM
    Initialize O_i = 0, ℓ_i = 0, m_i = -∞ in SRAM
    
    for j = 1, ..., T_c:
        Load K_j, V_j (B_c × D) to SRAM
        
        # Compute attention scores
        S_ij = Q_i · K_j^T / √D            # (B_r, B_c)
        
        # Online softmax update
        m_ij = rowmax(S_ij)                 # (B_r,)
        m_new = max(m_i, m_ij)
        P_ij = exp(S_ij - m_new[:, None])   # (B_r, B_c)
        ℓ_new = ℓ_i · exp(m_i - m_new) + rowsum(P_ij)
        
        # Update O
        O_i = (ℓ_i · exp(m_i - m_new))[:, None] · O_i + P_ij @ V_j
        m_i = m_new
        ℓ_i = ℓ_new
    
    # Final normalize
    O_i = O_i / ℓ_i[:, None]
    Write O_i, ℓ_i, m_i to HBM
```

### 정의 3.2 — Block Size 결정

SRAM size $M$ 에서:
$$
B_r \cdot D + 2 \cdot B_c \cdot D + B_r \cdot B_c \leq M / \text{element size}
$$

각 block 이 SRAM 에 fit 하도록 결정. A100 SRAM = 192KB, FP16 → $B_r = B_c \approx 64$ 또는 128.

### 정의 3.3 — HBM Access Count

$$
\text{HBM access} = \Theta\!\left(\frac{N^2 D}{M}\right)
$$

vs standard $\Theta(N^2 + ND)$. $M$ 이 충분히 크면 dramatic 감소.

### 정의 3.4 — Backward 의 Recomputation

Backward 시 $\nabla Q, \nabla K, \nabla V$ 계산을 위해 $P$ 필요. Standard: $P$ 저장 ($O(N^2)$). Flash: $m, \ell$ 만 저장 ($O(N)$), $P$ 를 재계산 (forward 의 inner loop 일부 반복).

---

## 🔬 정리와 증명

### 정리 3.1 — FlashAttention Forward 의 Correctness

위 algorithm 의 final $O$ = standard attention $O$.

**증명 sketch**: Online softmax 의 결합법칙 (Ch6-02 정리 2.2) 으로 block 단위 누적 = full softmax. $O$ 의 형태 $O = PV$ 도 block 단위 sum 으로 동등 $\square$.

### 정리 3.2 — HBM Access 의 Asymptotic Improvement

$M$ 가 SRAM size, $N$ 가 sequence length:
- Standard: $\Theta(N^2 + ND)$
- Flash: $\Theta(N^2 D / M)$

$M$ 큰 GPU 에서 dramatic — A100 의 $M$ ≈ 192KB / 2 (FP16) = 96K elements, $D = 128$ 이면 $N^2 / M \cdot D = N^2 \cdot 128 / 96K$. $N = 8192$ 면 $128 \cdot 8192 = 1$M HBM access vs standard $N^2 = 67$M → 67× 감소.

### 정리 3.3 — Speedup 의 Wall-Clock

A100, $N = 4096, D = 64, B = 64$ multi-head:
- Standard: 540 ms
- Flash: 130 ms → 4× speedup

긴 context 일수록 더 큼.

### 정리 3.4 — Backward Memory Trade-off

Recompute 의 추가 compute 비용:
$$
T_{\text{compute, backward}} = T_{\text{forward}} \cdot 1.3
$$

(약 30% overhead). Memory 절감 $O(N^2) \to O(N)$ 가 큰 이득 — long context 학습 가능.

---

## 💻 구현 검증

### 실험 1 — PyTorch 의 FlashAttention 활용

```python
import torch
import torch.nn.functional as F

# PyTorch 2.0+: scaled_dot_product_attention 자동으로 Flash 사용 (FP16 input + GPU)
Q = K = V = torch.randn(1, 12, 4096, 64, device='cuda', dtype=torch.float16)

# Flash (자동 dispatch)
with torch.backends.cuda.sdp_kernel(enable_flash=True, enable_math=False, enable_mem_efficient=False):
    O_flash = F.scaled_dot_product_attention(Q, K, V)

# Standard (math implementation)
with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True, enable_mem_efficient=False):
    O_std = F.scaled_dot_product_attention(Q, K, V)

# Verify exactness
print(f"Max diff: {(O_flash - O_std).abs().max():.5f}")  # near 0 (FP16 precision)
```

### 실험 2 — Wall-Clock Benchmark

```python
import torch.utils.benchmark as bench

for N in [1024, 2048, 4096, 8192]:
    Q = K = V = torch.randn(1, 12, N, 64, device='cuda', dtype=torch.float16)
    
    with torch.backends.cuda.sdp_kernel(enable_flash=True):
        t_flash = bench.Timer('F.scaled_dot_product_attention(Q, K, V)',
                             globals={'F': F, 'Q': Q, 'K': K, 'V': V}).timeit(50)
    with torch.backends.cuda.sdp_kernel(enable_flash=False, enable_math=True):
        t_std = bench.Timer('F.scaled_dot_product_attention(Q, K, V)',
                           globals={'F': F, 'Q': Q, 'K': K, 'V': V}).timeit(50)
    print(f"N={N}: Flash {t_flash.mean*1000:.2f}ms, Std {t_std.mean*1000:.2f}ms, "
          f"Speedup {t_std.mean/t_flash.mean:.2f}×")
```

### 실험 3 — Memory Footprint 비교

```python
def measure_peak_memory(fn, *args):
    torch.cuda.reset_peak_memory_stats()
    fn(*args)
    return torch.cuda.max_memory_allocated() / 1e6  # MB

N = 8192
Q = K = V = torch.randn(1, 12, N, 64, device='cuda', dtype=torch.float16)

mem_flash = measure_peak_memory(lambda Q,K,V: F.scaled_dot_product_attention(Q, K, V), Q, K, V)
print(f"Flash memory peak: {mem_flash:.0f} MB")
# vs Standard: O(N²) ~ N²·H·dtype = 8192²·12·2/2 = 800 MB (S, P 각각)
```

### 실험 4 — Triton 으로 직접 작성한 FlashAttention skeleton

```python
import triton
import triton.language as tl

@triton.jit
def flash_attn_fwd_kernel(
    Q_ptr, K_ptr, V_ptr, O_ptr,
    sm_scale,
    stride_qz, stride_qh, stride_qm, stride_qk,
    stride_kz, stride_kh, stride_kn, stride_kk,
    Z, H, N, D,
    BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_D: tl.constexpr,
):
    """
    Simplified FlashAttention forward kernel.
    Real implementation: see https://github.com/Dao-AILab/flash-attention
    
    Tiling logic:
    - Q block (BLOCK_M, BLOCK_D) loaded to SRAM
    - For each K, V block:
        - Load K_block, V_block to SRAM
        - Compute S = Q · K^T / sqrt(D)
        - Online softmax update
        - O += P · V
    - Final normalize and write
    """
    pass  # 실제 구현은 매우 길다 — Triton tutorial 참조
```

---

## 🔗 실전 활용

| Context | 효과 |
|---------|------|
| Long context training (32K+) | Memory $O(N)$ 으로 가능 |
| LLM inference | 2-4× attention speedup |
| Multi-head | Head 별 parallel tiling |
| Causal mask | Lower triangle 만 — Flash-2 가 추가 최적화 |
| Backward (training) | Memory $O(N)$, compute 30% 추가 |

---

## ⚖️ 가정과 한계

- SRAM size $M$ 의존 — 작은 GPU 에서 Flash 효과 작음.
- Block size hyperparameter 가 GPU 별 다름 (A100 vs H100 vs RTX).
- Causal mask 처리 — Flash-2 (Ch6-04) 가 개선.
- Custom attention pattern (sparse, sliding window) 은 generic Flash 미지원 — 별도 kernel.
- Backward 의 recompute overhead 는 short context 에서 net loss 가능.

---

## 📌 핵심 정리

$$
\boxed{\text{HBM access: } O(N^2 + ND) \to O(N^2 D / M), \quad \text{exact, 2-4× speedup}}
$$

| Component | Size | Location |
|-----------|------|---------|
| Q, K, V | $O(ND)$ | HBM |
| Q block | $O(B_r D)$ | SRAM |
| K, V block | $O(B_c D)$ | SRAM |
| S block | $O(B_r B_c)$ | SRAM |
| O | $O(ND)$ | HBM |
| m, ℓ | $O(N)$ | HBM (backward 용) |

> **핵심**: FlashAttention = **online softmax + tiling + recomputation**. Exact, fast, memory-efficient — LLM 의 standard.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: A100 SRAM 192KB 에서 FP16 attention 의 $B_r = B_c$ 의 maximum 가능 값?

<details>
<summary>해설</summary>

SRAM 에 fit: $B_r \cdot D + 2 B_c \cdot D + B_r B_c$ FP16 elements ≤ 96K (192KB / 2). $D = 64$, $B_r = B_c$ 라면: $64 B + 128 B + B^2 \leq 96K$ → $B^2 + 192 B - 96000 \leq 0$ → $B \approx 254$. 실제 구현은 register pressure, latency 고려 64 또는 128.
</details>

**문제 2 (심화)**: Backward 의 recompute 가 net win 인 경계는?

<details>
<summary>해설</summary>

Recompute 의 FLOPs 가 standard backward 대비 ~30% 추가. 그러나 Memory $O(N^2) \to O(N)$ → larger batch 가능 → throughput ↑. **Net win condition**: standard 가 OOM 으로 batch 못 키울 때. 즉 long context training 에서는 Flash 의 memory 가 거의 항상 더 가치. Short context 에서는 standard 가 빠를 수 있음.
</details>

**문제 3 (논문 비평)**: FlashAttention 의 wall-clock speedup 이 H100 에서 더 큰 이유는?

<details>
<summary>해설</summary>

(1) **HBM bandwidth 차이** — H100 의 HBM3 가 A100 의 HBM2 보다 빠르지만, peak compute 가 더 빨리 늘어 boundary AI 가 295 (A100 은 201). → memory-bound regime 더 큼 → Flash 의 효과 더 큼. (2) **SRAM size**: H100 의 SRAM 이 더 커 (228KB), 큰 block size 가능 → tiling 효율 ↑. (3) **Async features** (TMA, WGMMA) 활용 — Flash-3 (Ch6-04). (4) **FP8 support** — Flash-3 에서 추가 2× throughput. → 새 hardware 일수록 Flash 의 가치가 커짐.
</details>

---

<div align="center">

[◀ 이전 (02. Online Softmax)](./02-online-softmax.md) · [📚 README](../README.md) · [다음 ▶ (04. FlashAttention v2/v3)](./04-flashattention-v2-v3.md)

</div>
