# 03. Dynamic Batching 과 SLO Optimization

## 🎯 핵심 질문

- Static batching 의 padding 낭비 vs continuous batching (Orca, vLLM) 의 매 step batch composition update 의 차이는?
- Throughput 과 latency 의 fundamental trade-off 가 batch size 에 따라 어떻게 정량화되는가?
- SLO (Service Level Objective) 가 P99 latency 상한일 때 throughput 을 어떻게 maximize 하는가?
- Multi-tenant priority scheduling 이 같은 GPU 의 다양한 요청을 어떻게 dispatch 하는가?

---

## 🔍 왜 Continuous Batching 이 LLM Serving 의 표준인가

LLM 의 sequence length 가 다양 → naive batching 은 짧은 sequence 가 긴 것 끝날 때까지 padding 으로 wait. Continuous batching:
- 매 generation step 마다 끝난 sequence drop, 새 request 추가
- GPU utilization 90%+
- Static batching 의 50-70% utilization 대비 dramatic 향상

---

## 📐 수학적 선행 조건

- Latency vs Throughput 의 trade-off (Ch1-01 정리 1.1)
- PagedAttention (Ch7-01) — KV cache 의 dynamic 관리
- Queue theory 기초

---

## 📖 직관적 이해

### Static Batching 의 낭비

```
Batch of 4 sequences:
  Seq A: 50 tokens
  Seq B: 200 tokens
  Seq C: 100 tokens
  Seq D: 1000 tokens

Static batching: 모두 1000 token 까지 함께 진행
  → A, B, C 가 끝나도 batch 가 D 끝날 때까지 wait
  → A 의 50% utilization, B 의 80%, C 의 90%, D 의 100%
  → 평균 80% — 20% 낭비
```

### Continuous Batching

```
Step t:    Batch = {A, B, C, D}
Step t+50: A done → drop A, add E
           Batch = {B, C, D, E}
Step t+100: C done → drop C, add F
           Batch = {B, D, E, F}
Step t+200: B done → drop B, add G
           Batch = {D, E, F, G}
...

매 step 마다 batch composition update
GPU 가 idle 시간 거의 없음 → 90%+ utilization
```

### Throughput-Latency Pareto

```
batch size B → throughput ~ B (compute-bound 까지)
              latency ~ B (linear in B for compute-bound, BW-bound 일부)

Throughput
  ▲
  │       saturate (compute-bound)
  │      ╱
  │    ╱
  │  ╱
  │╱
  └────────────► Latency
  
SLO 가 latency 상한 → 그 안에서 max throughput
```

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Continuous Batching

각 generation step (token 1 개 produce) 마다:
1. Finished sequence 제거
2. Pending request queue 에서 새 sequence 추가
3. Padding 없이 (PagedAttention 의 block 단위) batch 구성

### 정의 3.2 — Latency Components

$$
\text{Latency} = T_{\text{queue}} + T_{\text{prefill}} + T_{\text{decode}}
$$
- $T_{\text{queue}}$: waiting in queue
- $T_{\text{prefill}}$: prompt processing (parallel, faster)
- $T_{\text{decode}}$: token-by-token generation (sequential)

### 정의 3.3 — SLO

Service Level Objective: e.g., "P99 latency < 2 sec for max_tokens=128".

### 정의 3.4 — Priority Scheduling

각 request 에 priority 부여:
- Tier 1 (paid): low latency SLO
- Tier 2 (free): higher latency OK
Priority queue + preemption 으로 스케줄.

---

## 🔬 정리와 증명

### 정리 3.1 — Continuous Batching 의 Throughput Gain

Static batching utilization $\bar{u} = \mathbb{E}[\text{seq len}] / \max(\text{seq len})$. 일반적 LLM workload 에서 0.3-0.5.

Continuous batching utilization ≈ 0.9+ (PagedAttention + scheduling).

→ Throughput 2-3× over static.

### 정리 3.2 — Latency-Throughput Pareto

Compute-bound regime:
$$
\text{Throughput} = B / T(B), \quad T(B) \sim T_0 + \beta B
$$
Throughput 단조증가 to saturation. 큰 $B$ → throughput ↑ but latency ↑.

### 정리 3.3 — SLO-Aware Scheduling 의 Optimality

SLO constraint $T \leq T_{\text{max}}$ 하 throughput maximize. Solution: $B^* = \arg\max_B B/T(B)$ s.t. $T(B) \leq T_{\text{max}}$. Linear scheduling 또는 deadline-first.

### 정리 3.4 — Multi-Tenant Fair Scheduling

Weighted fair queuing 으로 다양한 priority 처리:
$$
\text{share}_i = w_i / \sum_j w_j
$$

각 sequence 의 GPU time 이 weight 비례.

---

## 💻 구현 검증

### 실험 1 — Static vs Continuous Batching 시뮬레이션

```python
import numpy as np

def simulate_batching(n_requests=100, max_seq_len=2048, mode='static'):
    """Workload simulation"""
    seq_lens = np.random.lognormal(5, 1, n_requests).astype(int)
    seq_lens = np.clip(seq_lens, 50, max_seq_len)
    
    if mode == 'static':
        # Batch of 4, pad to max
        batch_size = 4
        total_steps = 0
        for i in range(0, n_requests, batch_size):
            batch = seq_lens[i:i+batch_size]
            total_steps += batch.max()
        return total_steps, sum(seq_lens), sum(seq_lens) / total_steps
    
    elif mode == 'continuous':
        # 매 step batch 4 유지 (PagedAttention 가정)
        batch_size = 4
        active = []  # remaining tokens per sequence
        idx = 0
        total_steps = 0
        while active or idx < n_requests:
            while len(active) < batch_size and idx < n_requests:
                active.append(seq_lens[idx]); idx += 1
            for i in range(len(active)): active[i] -= 1
            active = [a for a in active if a > 0]
            total_steps += 1
        return total_steps, sum(seq_lens), sum(seq_lens) / total_steps

steps_s, total_s, util_s = simulate_batching(mode='static')
steps_c, total_c, util_c = simulate_batching(mode='continuous')
print(f"Static: util={util_s:.2%}, steps={steps_s}")
print(f"Continuous: util={util_c:.2%}, steps={steps_c}")
# Continuous: ~90% util, Static: ~40-50%
```

### 실험 2 — vLLM 의 SLO Scheduling

```python
# vLLM 의 priority + SLO
from vllm import LLM, SamplingParams

llm = LLM(model='meta-llama/Llama-2-7b-hf')

# Priority 지정
high_priority_prompts = [...]
low_priority_prompts = [...]

# vLLM 0.4+ supports priority param (실제 구현 simplified)
high_outputs = llm.generate(high_priority_prompts, SamplingParams(max_tokens=128))
low_outputs = llm.generate(low_priority_prompts, SamplingParams(max_tokens=128))
```

### 실험 3 — Throughput-Latency Curve 측정

```python
import time

def measure_pareto(llm, prompts, batch_sizes):
    results = []
    for B in batch_sizes:
        batch_prompts = prompts * B
        t0 = time.time()
        outputs = llm.generate(batch_prompts, SamplingParams(max_tokens=128))
        t = time.time() - t0
        throughput = sum(len(o.outputs[0].token_ids) for o in outputs) / t
        avg_latency = t  # rough
        results.append((B, throughput, avg_latency))
    return results

# Plot: throughput vs latency Pareto
```

### 실험 4 — Queue Time + Prefill + Decode 분해

```python
def latency_breakdown(prompt, llm):
    queue_t = time.time()
    # ... submit to queue ...
    prefill_t = time.time() - queue_t
    # Prefill (prompt processing)
    # ...
    decode_t = time.time()
    # Token-by-token
    return queue_t, prefill_t, decode_t

# Long prompt → prefill dominant
# Long output → decode dominant
# High concurrency → queue dominant
```

---

## 🔗 실전 활용

| Workload | 추천 |
|---------|-----|
| Public API (mixed) | vLLM + continuous batching + priority |
| Internal high-priority | Reserved batch slots |
| Batch translation (offline) | Large static batch + parallel |
| Real-time chat | SLO-aware (P99 < 2s), small batch |
| Edge (single user) | No batching, single sequence |

---

## ⚖️ 가정과 한계

- Continuous batching 의 latency overhead — 매 step batch composition update.
- Workload distribution 가정 — heavy-tail 시 short sequence 의 long wait 가능.
- Priority scheduling 의 starvation — low priority 의 indefinite delay 위험.
- Prefill 과 decode 의 다른 compute pattern — separate scheduler 필요.

---

## 📌 핵심 정리

| Component | Effect |
|-----------|--------|
| PagedAttention | dynamic memory, no padding |
| Continuous batching | matchstep batch update |
| SLO-aware scheduler | latency budget 안에서 throughput |
| Priority queues | tiered service |
| Prefill-decode split | compute pattern 차이 활용 |

> **핵심**: Continuous batching = padding 없음 + 매 step 새 request → GPU utilization 90%+ → 2-3× throughput.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 4개 sequence 의 길이 (50, 200, 100, 1000). Static vs continuous batching 의 GPU step?

<details>
<summary>해설</summary>

Static: 1000 step (max). Total work = 1350 token, util = 1350/4000 = 33.75%. Continuous: roughly $1350/4 ≈ 338$ step (if can sustain batch=4). 단 실제는 다른 request 추가로 batch 유지 → 1350 step 중 거의 매 step batch 4 → GPU step 약 338, util ~99%. **약 3× speedup**.
</details>

**문제 2 (심화)**: Prefill 과 decode 의 compute pattern 차이?

<details>
<summary>해설</summary>

(1) **Prefill**: 전체 prompt $P$ token 동시 forward — parallel, compute-bound. FLOPs $\sim P \cdot$ model size. (2) **Decode**: 1 token 씩, sequential, memory-bound (KV cache load 가 dominant). FLOPs 작지만 BW 큼. → 다른 scheduler: prefill 은 large batch 가능 (compute-bound 까지), decode 는 small batch (memory-bound 한계). vLLM 이 prefill-decode 분리 — different SM allocation.
</details>

**문제 3 (논문 비평)**: SLO-aware scheduling 의 starvation 방지?

<details>
<summary>해설</summary>

(1) **Aging**: long-waiting request 의 priority 자동 증가. (2) **Reserved bandwidth** for low-priority (e.g., 10% GPU time 보장). (3) **Hybrid scheduling**: high-priority preempt + fairness floor. (4) **Backpressure**: queue full 시 reject (signal client to retry). 구현은 복잡 — Orca 의 EVO scheduler, vLLM 의 priority queue 가 부분적 구현.
</details>

---

<div align="center">

[◀ 이전 (02. Speculative Decoding)](./02-speculative-decoding.md) · [📚 README](../README.md) · [다음 ▶ (04. Edge Deployment)](./04-edge-deployment.md)

</div>
