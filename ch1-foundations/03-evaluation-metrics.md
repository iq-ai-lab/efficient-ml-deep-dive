# 03. 효율화 평가 Metric — Quality vs Efficiency Pareto

## 🎯 핵심 질문

- Quality metric (accuracy · perplexity · BLEU) 와 efficiency metric (FLOPs · params · latency · memory) 의 관계는 어떻게 정량화하는가?
- **Pareto frontier** 의 정의와 효율화 기법의 위치를 비교하는 표준 방법은?
- MLPerf benchmark 의 표준화는 왜 중요하며 어떻게 측정 protocol 이 결과의 비교 가능성을 보장하는가?
- "P50 latency" 와 "P99 latency" 의 차이는 production 에서 왜 결정적인가?

---

## 🔍 왜 Metric 자체가 핵심인가

"이 모델이 더 빠르다" 는 측정 방법에 따라 결과가 달라집니다. Single batch 측정과 large batch 측정, FP32 와 FP16, 같은 GPU 에서도 thermal throttling 유무 — 이 모든 것이 결과를 바꿉니다. **Reproducibility 와 fair comparison** 이 효율화 연구의 가장 큰 함정.

---

## 📐 수학적 선행 조건

- 통계: percentile, 분포의 tail
- 정보 이론: cross-entropy, perplexity
- 게임 이론 (선택): Pareto optimality

---

## 📖 직관적 이해

### Quality vs Efficiency 의 Pareto Curve

```
Accuracy ▲
         │  ●  Original (큰 모델)
         │     ╲
         │      ●  KD-only (중간)
         │         ╲
         │          ●  KD + INT8 (Pareto 위)
         │             ╲
         │              ●  KD + INT8 + Prune (Pareto 위)
         │                  ◌ 안 좋은 점 (위 곡선 아래)
         │
         └─────────────────────────► Latency
         (작은 latency = 좋음)
```

**Pareto 위**: 어떤 다른 점도 양 metric 모두에서 우월하지 않음.

### P50 vs P99 Latency

```
빈도 ▲
     │     ╱╲
     │    ╱  ╲          
     │   ╱    ╲___      
     │  ╱        ╲___
     │ ╱             ╲___ <- 긴 tail (P99 가 잡음)
     └─────────────────────► Latency (ms)
        ↑           ↑
       P50         P99

P50: 중앙값 (절반의 query 가 이보다 빠름)
P99: 99% 의 query 가 이보다 빠름 (1% 는 더 느림)
```

User experience 는 P99 (worst case) 가 좌우, throughput 은 평균 (≈P50) 으로 결정.

---

## ✏️ 엄밀한 정의

### 정의 3.1 — Quality Metric

**Classification accuracy**: $\mathrm{Acc}(\hat{y}, y) = \frac{1}{N}\sum_i \mathbf{1}[\hat{y}_i = y_i]$.

**Perplexity** (LM): $\mathrm{PPL} = \exp\bigl(-\frac{1}{N}\sum_i \log p(x_i)\bigr) = \exp(\mathrm{CE})$.

**BLEU / ROUGE**: n-gram overlap (translation/summarization).

**MMLU, HellaSwag**: standardized LLM benchmark.

### 정의 3.2 — Efficiency Metric

| 카테고리 | Metric |
|---------|--------|
| Model size | $\#$ parameters, model file MB |
| Compute | FLOPs (forward), MACs |
| Memory | peak VRAM, KV cache size |
| Latency | P50, P95, P99 (ms per query/token) |
| Throughput | tokens/sec, queries/sec |
| Energy | Joules / inference, Watts |

### 정의 3.3 — Pareto Optimality

점 $(q, e)$ 가 **Pareto-optimal** 인 것은 어떤 $(q', e')$ 도 다음을 만족하지 않을 때:
$$
q' \geq q \quad \text{and} \quad e' \leq e \quad \text{(at least one strict)}
$$

(quality 높을수록, efficiency cost 낮을수록 좋다고 가정)

### 정의 3.4 — Pareto Frontier

$\mathcal{P} = \{(q, e) : (q, e) \text{ is Pareto-optimal}\}$.

---

## 🔬 정리와 증명

### 정리 3.1 — Pareto 비교의 부분 순서

Pareto dominance $\preceq$ 는 **partial order** (반사·반대칭·이행).

**증명**: 정의에서 자명. Total order 가 아닌 이유: $(q_1, e_1)$ 와 $(q_2, e_2)$ 가 quality $q_1 > q_2$ 인데 efficiency $e_1 > e_2$ 면 incomparable $\square$.

### 정리 3.2 — Pareto Hypervolume

여러 점의 dominate 영역의 부피. 단일 scalar 로 frontier 비교 가능.

**예**: 2D (quality × 1/latency), reference point $(0, 0)$ 기준 hypervolume 이 클수록 Pareto 우월.

### 정리 3.3 — P99 의 Tail Bound (Markov)

Latency $L \geq 0$ 의 평균이 $\mu$ 이면:
$$
\Pr(L \geq P_{99}) \leq \mu / P_{99} \cdot 100
$$

(Markov inequality 의 변형). 실전에서는 P99 가 평균의 3-10× — heavy tail 시사. 이는 GC, scheduling, network jitter 등에 의해 발생.

### 정리 3.4 — MLPerf Reproducibility Protocol

MLPerf 는 다음을 고정: dataset version, framework, hardware spec, 측정 protocol (warmup, iterations, batching). 이는 "같은 조건에서 측정" 을 강제 — 절대 성능보다 **상대 비교** 의 신뢰성에 집중.

---

## 💻 구현 검증

### 실험 1 — Quality·Efficiency Joint 측정

```python
import torch, time
from torchvision.models import resnet50

def evaluate_full(model, val_loader, x_dummy):
    # Quality
    correct = total = 0
    with torch.no_grad():
        for x, y in val_loader:
            x, y = x.cuda(), y.cuda()
            correct += (model(x).argmax(-1) == y).sum().item()
            total += y.size(0)
    accuracy = correct / total

    # Latency (P50, P99)
    model.eval(); x = x_dummy.cuda()
    for _ in range(10): model(x); torch.cuda.synchronize()
    times = []
    for _ in range(200):
        torch.cuda.synchronize(); t0 = time.perf_counter()
        with torch.no_grad(): model(x)
        torch.cuda.synchronize()
        times.append((time.perf_counter() - t0) * 1000)
    times.sort()
    P50, P99 = times[len(times)//2], times[int(len(times)*0.99)]

    # Memory
    n_params = sum(p.numel() for p in model.parameters()) / 1e6  # M params
    return dict(acc=accuracy, P50=P50, P99=P99, params_M=n_params)
```

### 실험 2 — Pareto Frontier 그리기

```python
import matplotlib.pyplot as plt

points = [
    ('FP32',         {'acc': 76.1, 'latency_ms': 23.4}),
    ('FP16',         {'acc': 76.1, 'latency_ms': 12.1}),
    ('INT8 PTQ',     {'acc': 75.8, 'latency_ms': 6.8}),
    ('Pruning 50%',  {'acc': 75.5, 'latency_ms': 18.2}),
    ('KD-Distilled', {'acc': 75.3, 'latency_ms': 8.1}),
    ('All combined', {'acc': 75.0, 'latency_ms': 4.2}),
]

def is_pareto(p, others):
    for q in others:
        if q is p: continue
        if q['acc'] >= p['acc'] and q['latency_ms'] <= p['latency_ms']:
            if q['acc'] > p['acc'] or q['latency_ms'] < p['latency_ms']:
                return False
    return True

# Plot
xs = [v['latency_ms'] for _, v in points]
ys = [v['acc'] for _, v in points]
labels = [n for n, _ in points]
plt.scatter(xs, ys); 
for x, y, l in zip(xs, ys, labels): plt.annotate(l, (x, y))
plt.xlabel('Latency (ms)'); plt.ylabel('Accuracy (%)'); plt.title('Pareto Frontier')
```

### 실험 3 — P99 Tail Distribution

```python
import numpy as np

# 가상 latency 측정 (실제는 위의 측정 코드)
times = np.random.lognormal(mean=2.5, sigma=0.3, size=10000)
print(f"P50: {np.percentile(times, 50):.2f}ms")
print(f"P95: {np.percentile(times, 95):.2f}ms")
print(f"P99: {np.percentile(times, 99):.2f}ms")
print(f"Max: {times.max():.2f}ms")
# P99/P50 ratio = "tail factor" — production 에서 SLO 설계의 기초
```

### 실험 4 — Hypervolume 계산 (간단 2D)

```python
def hypervolume_2d(points, ref=(0, 0)):
    """points: [(quality, 1/efficiency)], ref = (worst quality, worst 1/eff)"""
    pareto = [p for p in points if all(
        not (q[0] >= p[0] and q[1] >= p[1] and (q[0] > p[0] or q[1] > p[1]))
        for q in points if q != p
    )]
    pareto.sort(key=lambda p: -p[0])
    hv = 0; prev_y = ref[1]
    for x, y in pareto:
        hv += (x - ref[0]) * (y - prev_y)
        prev_y = y
    return hv
```

---

## 🔗 실전 활용

| 시나리오 | 우선 metric | 측정 protocol |
|---------|-----------|--------------|
| Latency-critical (검색) | P99 latency, accuracy | warmup, 1000 iter, isolated GPU |
| Throughput (batch translation) | tokens/sec at QoS | sustained 측정, thermal stable |
| Mobile (battery) | Joules per inference | external power meter |
| LLM benchmark | MMLU, HumanEval, perplexity | open eval framework (lm-eval-harness) |
| Hardware comparison | MLPerf | 표준 protocol 강제 |

---

## ⚖️ 가정과 한계

- Single-model metric 은 production traffic pattern 무시 — A/B test 가 ground truth.
- Pareto frontier 는 fixed task — task 가 바뀌면 frontier 도 바뀜.
- P99 측정은 sample size 와 outlier 에 민감 — 충분한 iter 와 thermal stable 필요.
- Quality drop 의 user-perceived impact 는 task-dependent — perplexity 0.1 차이가 어떤 task 에서는 무관, 다른 task 에서는 결정적.

---

## 📌 핵심 정리

$$
\boxed{\text{Pareto-optimal} \iff \nexists\, (q', e'): q' \geq q,\, e' \leq e,\, (q', e') \neq (q, e)}
$$

| Production stage | 핵심 metric |
|-----------------|------------|
| Research | accuracy, perplexity, FLOPs |
| Engineering | latency P50/P99, memory peak |
| Deployment | throughput at SLO, cost per query |
| Monitoring | quality drift, latency drift |

> **핵심**: 효율화는 항상 quality 와 같이 측정. 단일 점 비교는 무의미, **Pareto frontier** 위 위치 비교가 표준.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 두 모델: A (acc=85, P99=10ms), B (acc=83, P99=5ms). Pareto-comparable 인가?

<details>
<summary>해설</summary>

Incomparable (둘 다 Pareto-optimal). A 는 quality 우월, B 는 latency 우월. 어느 쪽이 좋은지는 task SLO 에 의존. Latency budget 7ms 면 B 만 가능, accuracy budget 84 면 A 만 가능.
</details>

**문제 2 (심화)**: P99 / P50 ratio 가 5 라는 것이 production 에서 의미하는 바와 대처 방법은?

<details>
<summary>해설</summary>

5× tail factor — 일부 query 가 평균보다 5배 느림. 원인: GC pause, kernel preemption, memory contention, batch composition. 대처: ① warmup, ② kernel pre-compilation (CUDA graph), ③ priority queue (SLO-aware), ④ replica + load balancer 로 outlier 영향 dilute. SLO 설계 시 P50 만 보면 user experience 와 괴리.
</details>

**문제 3 (논문 비평)**: "INT8 PTQ 가 정확도 0.1% 만 떨어뜨린다" 라는 주장의 잠재적 함정?

<details>
<summary>해설</summary>

(1) 어떤 task — ImageNet acc 의 0.1% 와 LLM perplexity 의 절대 비교 불가. (2) 어떤 분포 — calibration set 이 in-distribution 일 때만, OOD 에서는 더 큰 drop 가능. (3) 평균 vs worst-case — 평균 acc 0.1% drop 이지만 minority class 에서 5% drop 가능 (fairness). MLPerf 같은 표준 protocol 과 task 별 분석 필수.
</details>

---

<div align="center">

[◀ 이전 (02. Compression Taxonomy)](./02-compression-taxonomy.md) · [📚 README](../README.md) · [다음 ▶ (04. Hardware Co-design)](./04-hardware-codesign.md)

</div>
