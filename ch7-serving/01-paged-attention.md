# 01. vLLM 의 PagedAttention 복습 (Kwon 2023)

## 🎯 핵심 질문

- KV cache 의 fragmentation (internal + external) 문제가 LLM serving 에서 왜 50-80% memory 낭비를 일으키는가?
- PagedAttention 이 어떻게 OS 의 virtual memory 영감으로 fragmentation 을 해결하는가 — page table, block 단위 allocation?
- Prefix sharing 이 어떻게 같은 prompt 의 여러 sample 의 KV cache 를 공유하는가?
- vLLM 의 24× throughput 이라는 숫자가 어떤 측정 조건에서 도출되었는가?

---

## 🔍 왜 PagedAttention 이 LLM Serving 의 표준이 되었나

LLM inference 의 KV cache 는 sequence length 에 비례 → memory 의 dominant 부분. Naive contiguous allocation:
- 미리 max length 예약 → over-reservation (internal fragmentation)
- Sequence 끝 후 returned memory 가 작은 chunk → external fragmentation
- 합쳐서 50-80% memory 낭비

**PagedAttention** (Kwon 2023) 이 OS virtual memory 영감으로 이 문제 해결 — 24× throughput, vLLM 의 핵심.

---

## 📐 수학적 선행 조건

- KV cache 의 memory scaling (Ch1-01 정리 1.2)
- OS 의 paging mechanism
- (선택) PyTorch Internals — memory allocator

---

## 📖 직관적 이해

### Naive KV Cache 의 Fragmentation

```
Sequence A: max 2048, actual 100 → 95% over-reservation (internal)
Sequence B: max 2048, actual 1500 → contiguous block 사용

A 가 끝나면 작은 hole 이 여러 곳에 — external fragmentation

Memory 사용:
[████ A ████ B' ┊_____________]
       ↑ actual           ↑ over-reserved
  internal frag           external frag (after A done)
```

### PagedAttention 의 Page Block

```
KV cache 를 fixed-size block (e.g., 16 tokens) 으로 분할:
  
  Logical sequence: token1 ... token N
                        ↓ map via page table
  Physical blocks:  [B_5][B_2][B_8][B_1] ...   (non-contiguous)
                    
  Page table per sequence: [block IDs]
  
  Allocation: 새 token 마다 block 추가 — small chunk
  Free: sequence done → block 즉시 free, no fragmentation
```

### Prefix Sharing

```
Prompt: "Translate to French: Hello"  ← shared across 5 samples
Sample outputs: 5 different completions

Naive: 5× KV cache (same prompt 5번 저장)
PagedAttention: 1× prompt KV (shared block) + 5× completion KV
              → memory N× → 1 + N (prompt 부분)
              → batch size larger
```

---

## ✏️ 엄밀한 정의

### 정의 1.1 — KV Cache Block

Fixed size $B_{\text{block}}$ tokens (보통 16). 한 block 의 storage:
$$
M_{\text{block}} = 2 \cdot B_{\text{block}} \cdot L_{\text{layer}} \cdot d_{\text{model}} \cdot \text{dtype}
$$

### 정의 1.2 — Page Table

Sequence $s$ 의 logical token $t$ 가 어떤 physical block 에 있는지:
$$
\mathrm{PageTable}(s, t) \to (\text{block\_id}, \text{offset\_within\_block})
$$

### 정의 1.3 — PagedAttention Forward

표준 attention 을 page table indirection 으로 수행:
1. Query token 에 대해 page table 조회 → physical block IDs
2. 각 block 에서 K, V 읽음
3. Online softmax + attention 계산 (Ch6 와 동일)

### 정의 1.4 — Prefix Sharing (Reference Counting)

Block 별로 reference count:
- Allocate: 새 sequence 가 block 사용 시 ref_count++
- Free: ref_count == 0 시 free
- Copy-on-Write: 두 sequence 가 같은 block 공유 후 한 sequence 가 modify 시 새 block 으로 copy

### 정의 1.5 — Continuous Batching

매 generation step 에서 batch composition update — 끝난 sequence drop, 새 request 추가. PagedAttention 과 함께 → max GPU utilization.

---

## 🔬 정리와 증명

### 정리 1.1 — Fragmentation 의 Bound

Naive contiguous allocation:
- Internal: $\mathbb{E}[\text{actual}/\text{reserved}] = 0.5$ (uniform), 즉 50% 낭비
- External: $O(N^2)$ holes 가능

PagedAttention:
- Internal: 0 (block 단위 정확)
- External: 0 (block 어디든 fit)

→ Memory utilization 50% → 95%+.

### 정리 1.2 — Throughput 의 Linear Scaling

Memory utilization 2× → batch size 2× → throughput 2× (compute-bound 가 아닐 때).

vLLM 측정 (Kwon 2023): LLaMA-13B, A100 single GPU 에서 24× over naive HuggingFace.

### 정리 1.3 — Prefix Sharing 의 Memory Saving

$N$ sample 이 같은 prompt (length $P$): naive $N \cdot P$ tokens. Shared $P + N \cdot \text{output\_len}$ tokens. Long prompt + small output 시 dramatic 절감.

### 정리 1.4 — PagedAttention 의 Latency Overhead

Page table indirection 의 비용 — block 별 separate K, V load. 약 5-10% latency overhead vs contiguous. 그러나 batch size ↑ 의 net throughput 우월.

---

## 💻 구현 검증

### 실험 1 — Page Table 시뮬레이션 (Python)

```python
import torch

class KVCacheBlock:
    """Fixed-size block of KV cache"""
    def __init__(self, block_size, n_layer, d_model, dtype=torch.float16):
        self.size = block_size
        self.K = torch.zeros(n_layer, block_size, d_model, dtype=dtype, device='cuda')
        self.V = torch.zeros(n_layer, block_size, d_model, dtype=dtype, device='cuda')
        self.ref_count = 0
        self.filled = 0   # 현재 채워진 token 수

class PagedKVCache:
    def __init__(self, n_blocks, block_size, n_layer, d_model):
        self.blocks = [KVCacheBlock(block_size, n_layer, d_model) for _ in range(n_blocks)]
        self.free_list = list(range(n_blocks))
        self.sequence_tables = {}   # {seq_id: [block_ids]}

    def allocate_block(self):
        if not self.free_list: raise RuntimeError("Out of blocks")
        bid = self.free_list.pop()
        self.blocks[bid].ref_count = 1
        self.blocks[bid].filled = 0
        return bid

    def append_token(self, seq_id, layer_id, k, v):
        if seq_id not in self.sequence_tables:
            self.sequence_tables[seq_id] = [self.allocate_block()]
        last_bid = self.sequence_tables[seq_id][-1]
        block = self.blocks[last_bid]
        if block.filled >= block.size:
            new_bid = self.allocate_block()
            self.sequence_tables[seq_id].append(new_bid)
            block = self.blocks[new_bid]
        block.K[layer_id, block.filled] = k
        block.V[layer_id, block.filled] = v
        block.filled += 1

    def free_sequence(self, seq_id):
        for bid in self.sequence_tables[seq_id]:
            self.blocks[bid].ref_count -= 1
            if self.blocks[bid].ref_count == 0:
                self.free_list.append(bid)
        del self.sequence_tables[seq_id]
```

### 실험 2 — Fragmentation 비교 (시뮬레이션)

```python
# Naive contiguous vs Paged
def simulate_fragmentation(workload, total_memory, max_seq_len=2048):
    """
    workload: list of (arrival_time, sequence_len)
    """
    naive_used = 0
    naive_holes = []   # external fragmentation
    paged_used = 0
    block_size = 16

    for t, seq_len in sorted(workload):
        # Naive: max_seq_len 예약
        naive_used += max_seq_len * 2 * 32 * 4096 * 2  # KV bytes
        # Paged: actual blocks needed
        n_blocks = (seq_len + block_size - 1) // block_size
        paged_used += n_blocks * block_size * 2 * 32 * 4096 * 2

    print(f"Naive used: {naive_used/1e9:.1f} GB")
    print(f"Paged used: {paged_used/1e9:.1f} GB")
    print(f"Saving: {(1 - paged_used/naive_used)*100:.0f}%")

# 실제 vLLM workload 흉내
workload = [(i, np.random.randint(50, 2000)) for i in range(100)]
simulate_fragmentation(workload, 80e9)
# Saving 종종 60-80%
```

### 실험 3 — vLLM 사용 (실전)

```python
# pip install vllm
from vllm import LLM, SamplingParams

llm = LLM(model='meta-llama/Llama-2-7b-hf', dtype='float16',
          gpu_memory_utilization=0.9)
prompts = ['What is AI?', 'Explain quantum.', ...] * 100

params = SamplingParams(temperature=0.7, max_tokens=128)
outputs = llm.generate(prompts, params)
# vLLM 의 throughput: ~5000+ tokens/sec on A100 (vs HF ~200)
```

### 실험 4 — Prefix Sharing 효과

```python
# 같은 prompt 의 여러 sample
shared_prompt = "Translate to French: Hello world. The translation is: "
prompts = [shared_prompt] * 32   # 32 개 sample 같은 prompt
params = SamplingParams(n=1, max_tokens=20)   # 다른 sample
outputs = llm.generate(prompts, params)
# Memory: prompt 부분 1×, output 부분 32× (vs naive 32× 전체)
```

---

## 🔗 실전 활용

| Workload | 효과 |
|---------|------|
| LLM serving (high concurrency) | 24× throughput |
| Batch inference | OOM 회피, larger batch |
| Same-prompt many samples | Prefix sharing 으로 추가 절감 |
| Multi-tenant | Sequence 별 isolation |
| Streaming (generation) | Continuous batching 통합 |

---

## ⚖️ 가정과 한계

- Block size 의 hyperparameter — 너무 작으면 page table overhead, 너무 크면 internal frag.
- Prefix sharing 은 exact match 만 — semantic similar 한 prompt 는 별 block.
- Copy-on-write 의 latency overhead.
- Page table indirection 의 5-10% latency cost — small batch 에서는 net loss.
- Custom attention kernel 필요 — page-aware FlashAttention.

---

## 📌 핵심 정리

| Component | Role |
|-----------|------|
| Block (fixed size) | Allocation 단위 |
| Page table | Logical → physical mapping |
| Reference count | Sharing 관리 |
| Continuous batching | 매 step batch update |
| Prefix sharing | Same prompt 의 KV 공유 |

> **핵심**: PagedAttention = OS virtual memory + KV cache. **24× throughput** 의 vLLM 의 토대.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: LLaMA-13B (40 layer, $d=5120$), block size 16. 한 block 의 KV memory (FP16)?

<details>
<summary>해설</summary>

$M_{\text{block}} = 2 \cdot 16 \cdot 40 \cdot 5120 \cdot 2 = 13.1$ MB. 80GB GPU 에서 약 6000 block — 처리 가능 sequence 수가 큼.
</details>

**문제 2 (심화)**: Prefix sharing 의 copy-on-write 동작?

<details>
<summary>해설</summary>

Sample A, B 가 같은 prompt block share. A 가 token 추가 시 block 의 ref_count > 1 → **copy** 새 block 으로 + ref_count-- on original. B 는 original 그대로 사용. → memory 약간 증가 but isolation 보장. CoW 의 latency: block copy = O(block_size · d) — small. Tree-of-thoughts, beam search 같은 branching 에서 효과적.
</details>

**문제 3 (논문 비평)**: PagedAttention 의 한계와 future work?

<details>
<summary>해설</summary>

(1) **Block size hyperparameter**: 모든 model 에 universal default 없음. (2) **Prefix sharing 의 exact match 한계**: semantic similar prompt 도 별 block. → fuzzy prefix sharing (semantic block 매칭) 연구. (3) **Cross-GPU paging**: multi-GPU LLM 의 KV cache 공유 — distributed page table. (4) **KV cache compression**: PagedAttention 위에 INT8/INT4 quantize. (5) **Speculative + Paged**: draft model 의 KV cache 도 paged. → vLLM 의 follow-up 들이 이 axes 에서 진행 중.
</details>

---

<div align="center">

[◀ 이전 (Ch6-05. Kernel Fusion)](../ch6-kernel/05-kernel-fusion.md) · [📚 README](../README.md) · [다음 ▶ (02. Speculative Decoding)](./02-speculative-decoding.md)

</div>
