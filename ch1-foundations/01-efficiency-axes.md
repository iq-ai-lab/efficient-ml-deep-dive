# 01. Efficiency 의 4대 축과 trade-off

## 🎯 핵심 질문

- "모델이 효율적이다" 는 정확히 무엇을 의미하는가 — Memory · Compute · Latency · Throughput 의 4축은 어떻게 정의되는가?
- 왜 이 4축이 서로 **trade-off** 관계인가? Memory 줄이면 왜 Latency 가 느려질 수 있는가 (recomputation), Throughput 높이면 왜 Latency 가 나빠지는가 (batching)?
- **Roofline model** 의 arithmetic intensity 가 어떻게 memory-bound 와 compute-bound 의 경계를 정량적으로 결정하는가?
- 이 4축의 통합 frame 이 왜 이후 모든 챕터 (Pruning · Quantization · KD · Kernel · Serving) 의 분석 도구가 되는가?

---

## 🔍 왜 이 4축이 Efficient ML 의 출발점인가

Efficient ML 자료의 90% 는 **"모델을 작게 만들면 빠르다"** 또는 **"INT8 으로 양자화하면 4배 압축된다"** 에서 멈춥니다. 그러나 다음을 정확히 모르면 어느 시점에 어느 기법이 정당한지 판단 불가능합니다:

1. **Memory 와 Compute 는 같은 축이 아니다** — 작은 모델 (params 적음) 이 항상 빠른 것이 아님. KV cache 는 model size 와 무관하게 sequence length 에 비례.
2. **Latency 와 Throughput 은 정반대 방향** — autonomous driving 은 P99 latency, batch translation 은 throughput. 같은 hardware, 다른 운영점.
3. **Memory bandwidth 가 종종 병목** — Transformer attention 은 compute 가 아닌 HBM access 가 한계 (Ch6-01, Ch6-03 의 직접 동기).

이 문서는 Roofline model 로 4축을 통합하고, 이후 챕터 모두에서 "이 기법이 어느 축을 개선하는가" 를 묻는 frame 을 세웁니다.

---

## 📐 수학적 선행 조건

- 기본 미적분 (FLOPs 계산)
- 컴퓨터 구조 기초: 캐시 계층, memory bandwidth, FLOP/sec
- (선택) PyTorch Internals — CUDA architecture, GPU memory hierarchy

---

## 📖 직관적 이해

### 4 축의 일상 비유

```
Memory      차의 짐칸 크기 (한 번에 얼마나 실을 수 있나)
Compute     엔진 마력 (단위 시간당 얼마나 일하나)
Latency     단일 배달의 시간 (도어 투 도어)
Throughput  하루 동안의 총 배달 수
```

**Trade-off 의 직관**:
- 짐칸 (Memory) 을 키우면 차가 무거워져 가속 (Latency) 이 느려짐.
- 한 번에 많이 실으면 (large batch) 하루 배달량 (Throughput) ↑ 이지만 첫 배송지 도착 시간 (Latency) ↓.
- 마력 (Compute) 이 충분해도 짐 싣고 내리는 시간 (memory I/O) 가 길면 무용지물.

### Roofline 그림

```
log(FLOP/sec)  ▲
               │      ╱──── peak compute (compute-bound)
               │    ╱
               │  ╱
               │╱   memory-bound (slope = bandwidth)
               │
               └──────────────► log(arithmetic intensity = FLOP/byte)

  · Standard attention: AI ≈ O(d) → memory-bound 영역
  · GEMM (large): AI ≈ O(N) → compute-bound 영역
  · FlashAttention 의 효과: AI 를 키워 compute-bound 로 이동
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — 4 축

**Memory** $M$ (bytes):
$$
M = M_{\text{params}} + M_{\text{activations}} + M_{\text{KV cache}} + M_{\text{optimizer}}
$$

각 항: parameter $W$ 의 element 수 × dtype size, activation 의 peak (gradient checkpointing 시 감소), KV cache $= 2 \cdot N \cdot L \cdot d \cdot \text{dtype}$, Adam 은 master FP32 + 2 moment.

**Compute** $C$ (FLOPs): forward 1 토큰 기준 Transformer 는 $C \approx 6 N P$ ($N$ = seq len, $P$ = params, factor 6 은 GEMM 의 매트릭스 연산 횟수).

**Latency** $L$ (sec): 단일 query 의 end-to-end 시간. P50, P95, P99 분포로 보고.

**Throughput** $T$ (queries/sec or tokens/sec): 단위 시간당 처리량. Batch 크기에 비례하다 saturation.

### 정의 1.2 — Roofline Model

**Arithmetic intensity**:
$$
\mathrm{AI} = \frac{\text{FLOPs}}{\text{bytes accessed}}
$$

**Roofline**:
$$
\text{Performance} \leq \min\bigl(\, \pi_{\text{peak}},\, \beta \cdot \mathrm{AI}\, \bigr)
$$

$\pi_{\text{peak}}$: peak FLOP/sec, $\beta$: memory bandwidth (bytes/sec). **Memory-bound** : $\mathrm{AI} < \pi_{\text{peak}} / \beta$, **compute-bound**: 그 이상.

### 정의 1.3 — Pareto Frontier

두 metric 공간 (예: accuracy × latency) 에서 점 $A$ 가 점 $B$ 를 **Pareto dominate** 한다는 것: $A$ 가 $B$ 를 모든 metric 에서 같거나 우월. **Pareto frontier**: 어떤 점도 dominate 하지 않는 점들의 집합.

---

## 🔬 정리와 증명

### 정리 1.1 — Latency vs Throughput 의 Trade-off

Batch size $B$ 가 커지면 throughput $T(B) = B / L(B)$ 는 일반적으로 단조증가 (saturation 까지) 하지만 latency $L(B)$ 는 단조증가.

**증명 sketch**: Latency $L(B) = \max(L_{\text{compute}}(B), L_{\text{memory}}(B))$. Compute-bound 이면 $L_{\text{compute}} \propto B$. Memory-bound 이면 weight load 비용 $C_w$ 가 amortize 되어 $L \approx C_w + B \cdot c$, throughput $T = B/(C_w + Bc) \to 1/c$ as $B \to \infty$. 따라서 $T$ 는 saturation, $L$ 은 단조증가 $\square$.

### 정리 1.2 — KV Cache Memory Scaling

Transformer decoding 시 KV cache 는 sequence length $N$ 에 **linear**, model dim $d$ 와 layer $L_{\text{layer}}$ 에 비례:
$$
M_{\text{KV}} = 2 \cdot N \cdot L_{\text{layer}} \cdot d_{\text{model}} \cdot \text{dtype}_{\text{bytes}}
$$

**예시**: LLaMA-7B (32 layers, $d = 4096$), $N = 4096$, FP16: $M_{\text{KV}} \approx 2 \cdot 4096 \cdot 32 \cdot 4096 \cdot 2 = 2$ GB. **Params 자체 (14GB) 와 별도** — 따라서 long context 시 KV cache 가 dominant. Ch7-01 PagedAttention 의 동기.

### 정리 1.3 — Memory-Bound Regime 의 Bandwidth Bound

Operation 이 $\mathrm{AI} < \pi_{\text{peak}}/\beta$ 일 때 latency 는 **bandwidth 만으로** 결정:
$$
L \geq \frac{\text{bytes accessed}}{\beta}
$$

**의미**: Compute 를 줄여도 (e.g., FLOPs 감소) latency 가 그대로 — bytes 를 줄여야 (e.g., FlashAttention 의 tiling) 빨라짐 $\square$.

---

## 💻 PyTorch / Triton / ONNX 구현 검증

### 실험 1 — 4축 측정 함수 작성

```python
import torch, time
import torch.nn as nn

def measure_axes(model, x, device='cuda', warmup=10, iters=100):
    model = model.to(device).eval(); x = x.to(device)

    # 1. Memory (params + activations)
    n_params = sum(p.numel() for p in model.parameters())
    M_params_MB = n_params * 4 / 1e6     # FP32 가정
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        _ = model(x)
    M_peak_MB = torch.cuda.max_memory_allocated() / 1e6

    # 2. FLOPs (간단 추정 — 실제로는 fvcore / ptflops 사용)
    # 3. Latency (P50, P99)
    for _ in range(warmup): model(x); torch.cuda.synchronize()
    times = []
    for _ in range(iters):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(): model(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times = sorted(times)
    P50, P99 = times[len(times)//2], times[int(len(times)*0.99)]

    # 4. Throughput (batch 대비)
    B = x.shape[0]; thrpt = B / (P50 / 1000)
    return dict(params_MB=M_params_MB, peak_MB=M_peak_MB,
                latency_P50_ms=P50, latency_P99_ms=P99, throughput_qps=thrpt)

mlp = nn.Sequential(nn.Linear(1024, 4096), nn.GELU(), nn.Linear(4096, 1024))
print(measure_axes(mlp, torch.randn(32, 1024)))
```

### 실험 2 — Latency vs Throughput Pareto 측정

```python
results = []
for B in [1, 2, 4, 8, 16, 32, 64, 128]:
    x = torch.randn(B, 1024)
    r = measure_axes(mlp, x)
    results.append((B, r['latency_P50_ms'], r['throughput_qps']))

# 시각화: x = throughput, y = latency → Pareto curve
# Latency 가 작을수록 좋고 throughput 이 클수록 좋음
```

### 실험 3 — Roofline 측정 (간단 attention)

```python
def attention(Q, K, V):
    # Q, K, V: (B, H, N, D)
    S = Q @ K.transpose(-2, -1) / (Q.shape[-1] ** 0.5)
    P = S.softmax(-1)
    return P @ V

# AI = FLOPs / bytes
# FLOPs ≈ 4 N² D (QK^T + PV 각각 2N²D)
# Bytes ≈ 4 N² (S, P 매번 HBM 왕복) + 3 N D (Q, K, V)
# N >> D 이면 AI ~ D (작음) → memory-bound
```

### 실험 4 — KV Cache Memory 검증

```python
def kv_cache_bytes(N, L, D, dtype_bytes=2):
    return 2 * N * L * D * dtype_bytes

# LLaMA-7B
print(kv_cache_bytes(N=4096, L=32, D=4096) / 1e9, "GB")  # ≈ 2.15 GB
# vs params: 7e9 * 2 = 14 GB → KV 가 별도 추가 부담
```

---

## 🔗 실전 활용

| 시나리오 | 우선 축 | 추천 기법 |
|---------|--------|----------|
| Mobile 추론 | Memory + Latency | KD + INT8 + N:M (Ch4 + Ch3 + Ch2) |
| LLM serving (high QPS) | Throughput + Memory | PagedAttention + Continuous Batching (Ch7-01, 03) |
| Real-time (autonomous) | P99 Latency | FlashAttention + Speculative Decoding (Ch6-03, Ch7-02) |
| Edge (battery) | Energy = Memory bandwidth | INT4 + Pruning + 작은 모델 (Ch3 + Ch2) |
| 대규모 batch translation | Throughput | Large batch + Flash + Quantize (Ch6 + Ch3) |

---

## ⚖️ 가정과 한계

- Roofline 모델은 **단일 operation** 분석 — multi-op pipeline (e.g., LLM decode) 은 합성 필요.
- AI 계산은 cache hit 가정 (L1/L2 캐시 무시). 실측은 nvprof/Nsight 로.
- Throughput 은 SLO (latency 상한) 가 있어야 의미가 있음 — "latency 무시한 throughput" 은 무의미.
- KV cache 추정은 attention 에만 — MLP layer 의 activation 별도.

---

## 📌 핵심 정리

$$
\boxed{\text{Performance} \leq \min(\pi_{\text{peak}},\; \beta \cdot \mathrm{AI})}
$$

| 축 | 정의 | 줄이는 기법 (이후 챕터) |
|---|------|----------------------|
| Memory | params + activation + KV + opt | Pruning · Quantization · LoRA · PagedAttention |
| Compute | FLOPs | Pruning (structured) · Distillation (작은 model) |
| Latency | end-to-end 1 query | FlashAttention · Kernel fusion · Speculative |
| Throughput | queries/sec | Continuous batching · Quantization (큰 batch) |

> **핵심**: 모든 효율화 기법은 4축 중 어느 것을 개선하고 어느 것을 trade-off 하는지로 분류 가능.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: LLaMA-13B (40 layers, $d = 5120$) 에 sequence length 8192 로 inference 시 KV cache 크기는? FP16 기준.

<details>
<summary>해설</summary>

$M_{\text{KV}} = 2 \cdot 8192 \cdot 40 \cdot 5120 \cdot 2 = 6.7$ GB. Params 자체 26GB 외에 추가 6.7GB → 단일 80GB H100 에서도 batch size 제한 (또 Ch7-01 의 fragmentation 까지 고려).
</details>

**문제 2 (심화)**: A100 의 peak FP16 = 312 TFLOPS, HBM bandwidth = 1.55 TB/s. AI 의 boundary 는?

<details>
<summary>해설</summary>

$\pi_{\text{peak}}/\beta = 312 \cdot 10^{12} / (1.55 \cdot 10^{12}) = 201$ FLOP/byte. AI < 201 이면 memory-bound. Standard attention 의 AI ≈ $d$ (e.g., 128) → memory-bound. FlashAttention 은 SRAM tiling 으로 effective AI 를 늘려 compute-bound 영역으로 이동 (Ch6-03).
</details>

**문제 3 (논문 비평)**: "GPTQ 로 INT4 양자화하면 4× 압축이니 4× 빠르다" 는 주장의 결함?

<details>
<summary>해설</summary>

(1) Compute 는 dequant 후 FP16 로 — FLOPs 변화 없음. (2) 속도 향상의 진정한 원인은 **memory bandwidth** 감소 (weight 만 INT4 로 HBM→SRAM transfer 4× 적음) — i.e., memory-bound regime 에서만 의미. Compute-bound layer (large GEMM with small N) 에서는 효과 미미. AI 와 roofline 으로 정량화해야 정확.
</details>

---

<div align="center">

[◀ 이전 (README)](../README.md) · [📚 README](../README.md) · [다음 ▶ (02. Compression Taxonomy)](./02-compression-taxonomy.md)

</div>
