# 04. Edge Deployment — Mobile / Embedded

## 🎯 핵심 질문

- ONNX Runtime · TensorFlow Lite · CoreML · TVM 의 tooling 차이와 각자의 강점은?
- Mobile compression recipe — distill → prune → INT8 → ONNX → target compile 의 각 단계 정당화는?
- Whisper 같은 큰 model 을 mobile 에 fit 하는 end-to-end 절차는?
- TVM 의 AutoSchedule + LLVM backend 가 어떻게 ARM CPU/GPU/NPU 의 heterogeneous edge 를 처리하는가?

---

## 🔍 왜 Edge Deployment 가 모든 챕터의 종착점인가

Server-side optimizations (FlashAttention, PagedAttention) 와 별도로 mobile/embedded 는:
1. **Memory** 100MB-1GB 한계
2. **Compute** mobile GPU/NPU의 다양성
3. **Battery** Joule per inference 가 SLO
4. **Heterogeneous hardware** — ARM CPU, Mali/Adreno GPU, Apple Neural Engine, NPU

이 문서는 server 의 LLM 압축 recipe 가 mobile 까지 전달되는 stack 을 정리합니다.

---

## 📐 수학적 선행 조건

- Pruning, Quantization, Distillation (Ch2~4)
- ONNX format
- (선택) TVM 의 tensor IR

---

## 📖 직관적 이해

### Mobile Deployment Stack

```
PyTorch model (FP32)
       ↓ Distill (Ch4)
Smaller model (FP32)
       ↓ Prune (Ch2)
Sparse model (FP32)
       ↓ INT8 PTQ/QAT (Ch3)
Quantized model (INT8)
       ↓ ONNX export
model.onnx
       ↓ Target compile
       │
       ├── ONNX Runtime (cross-platform)
       ├── TFLite (Android, TFLite Micro)
       ├── CoreML (iOS, Apple Neural Engine)
       └── TVM (custom hardware, LLVM)
       
       ↓
Mobile app integration
```

### Tooling Strengths

```
ONNX Runtime:    cross-platform, server + mobile, mature
TFLite:          Android first, TPU support, small ops
CoreML:          iOS only, ANE acceleration
TVM:             custom hardware (NPU, FPGA), AutoTune
```

---

## ✏️ 엄밀한 정의

### 정의 4.1 — ONNX (Open Neural Network Exchange)

Format for representing neural network — graph + weight 의 protobuf. Framework-independent.

### 정의 4.2 — TVM Compilation Pipeline

```
ONNX → TVM Relay IR → 
    ↓ AutoSchedule (search 최적 schedule)
    ↓ tensor IR (TIR)
    ↓ LLVM IR
    ↓ target machine code (ARM, x86, GPU)
```

### 정의 4.3 — Apple CoreML

Apple 의 ML format. Neural Engine (ANE) 으로 가속. Pre-defined ops + custom layer.

### 정의 4.4 — Quantization on Mobile

INT8 (TFLite) 또는 INT16 / FP16 (CoreML, ONNX Runtime). Hardware NPU 의 native dtype 따라.

---

## 🔬 정리와 증명

### 정리 4.1 — Whisper Mobile Compression

Whisper-large (1.5GB FP32):
- Distill to Whisper-small (244MB)
- Prune 50% (122MB effective)
- INT8 (122MB → 30MB)
- TFLite (~30MB final)

→ A14 Bionic 에서 real-time speech-to-text.

### 정리 4.2 — TVM AutoSchedule 의 Speedup

Hand-tuned vs TVM auto-tuned: 종종 같거나 우월. Custom hardware (NPU) 에서 manual 작성 비용 회피.

### 정리 4.3 — Mobile Latency Profile

Mobile inference 의 dominant cost:
- Memory bandwidth (mobile 의 DRAM 이 server 보다 훨씬 느림)
- Quantization helpers (dequantize, scale lookup)

### 정리 4.4 — Battery 와 Quantization

INT8 inference 가 FP32 대비 5-10× battery efficient (memory access ↓ + integer arithmetic). Mobile 의 critical metric.

---

## 💻 구현 검증

### 실험 1 — PyTorch → ONNX Export

```python
import torch
import torch.onnx

model = MyModel().eval()
dummy_input = torch.randn(1, 3, 224, 224)
torch.onnx.export(
    model, dummy_input, 'model.onnx',
    opset_version=17,
    input_names=['input'],
    output_names=['output'],
    dynamic_axes={'input': {0: 'batch'}, 'output': {0: 'batch'}}
)

# Verify
import onnx; onnx.checker.check_model('model.onnx')
```

### 실험 2 — ONNX Runtime Inference

```python
import onnxruntime as ort
import numpy as np

sess = ort.InferenceSession('model.onnx', providers=['CPUExecutionProvider'])
# Or: 'CUDAExecutionProvider', 'TensorrtExecutionProvider', 'CoreMLExecutionProvider'

input_data = np.random.randn(1, 3, 224, 224).astype(np.float32)
output = sess.run(None, {'input': input_data})
print(output[0].shape)
```

### 실험 3 — TFLite Conversion

```python
import tensorflow as tf

# PyTorch → ONNX → TF (via onnx-tf) → TFLite
import onnx
from onnx_tf.backend import prepare

onnx_model = onnx.load('model.onnx')
tf_rep = prepare(onnx_model)
tf_rep.export_graph('model_tf')

converter = tf.lite.TFLiteConverter.from_saved_model('model_tf')
converter.optimizations = [tf.lite.Optimize.DEFAULT]   # INT8 quantization
converter.target_spec.supported_types = [tf.int8]
tflite_model = converter.convert()
with open('model.tflite', 'wb') as f: f.write(tflite_model)
```

### 실험 4 — TVM Auto-tune (간단)

```python
import tvm
from tvm import relay
import onnx

onnx_model = onnx.load('model.onnx')
mod, params = relay.frontend.from_onnx(onnx_model, {'input': (1, 3, 224, 224)})

target = 'llvm -mcpu=cortex-a72'   # ARM CPU example
with tvm.transform.PassContext(opt_level=3):
    lib = relay.build(mod, target=target, params=params)

# AutoSchedule (long search, hours)
# from tvm.auto_scheduler import RPCRunner, auto_schedule
# tasks, ... = auto_schedule.extract_tasks(...)

# Inference
ctx = tvm.cpu()
m = tvm.contrib.graph_executor.GraphModule(lib['default'](ctx))
m.set_input('input', input_data)
m.run()
output = m.get_output(0).numpy()
```

---

## 🔗 실전 활용

| Target | Tooling |
|--------|---------|
| iOS app | CoreML (best ANE 활용) |
| Android app | TFLite (Google ecosystem) |
| Cross-platform | ONNX Runtime |
| Custom NPU/FPGA | TVM (LLVM 기반) |
| Embedded (no OS) | TFLite Micro |
| WebAssembly | ONNX Runtime Web, TF.js |

---

## ⚖️ 가정과 한계

- Operator coverage — 일부 PyTorch op 이 ONNX/TFLite 미지원, manual replacement 필요.
- Performance gap — server 와 mobile 의 dataflow 차이로 동일 model 도 latency 다름.
- Quantization 의 hardware-specific path — ANE 의 INT8 path 와 Mali GPU 의 차이.
- TVM 의 auto-tune cost — search 시간이 길음 (hours).
- Mobile profiling 의 어려움 — Apple Instruments, Android Studio Profiler 별도.

---

## 📌 핵심 정리

| Stage | Tool | Output |
|-------|------|--------|
| 1. Compress | Distill + Prune + INT8 | small model |
| 2. Export | torch.onnx.export | model.onnx |
| 3. Optimize | ONNX Runtime / TVM optimize | compiled model |
| 4. Deploy | TFLite / CoreML / Native | app |
| 5. Profile | Instruments / Profiler | bottleneck 분석 |

> **핵심**: Edge deployment = full compression stack (Ch2-Ch5) + target compilation. Server LLM serving 의 모든 학습이 mobile 에서 hardware-aware compile 로 결실.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: 1.5GB FP32 model 을 mobile 100MB 로 압축하는 단계별 size?

<details>
<summary>해설</summary>

1.5GB → distill (1/4 size, 375MB) → prune 50% (effective 188MB) → INT8 (47MB) → ONNX optimization (45MB). 100MB 안에 fit. 추가 sparsity (INT4) 시 더 작게.
</details>

**문제 2 (심화)**: TVM 의 AutoSchedule 이 manual TVM tuning 보다 우월한 케이스?

<details>
<summary>해설</summary>

(1) **Custom hardware** — manual expert 부족, AutoSchedule 의 search 가 더 효율. (2) **Many models / fast iteration** — manual tuning 의 cost 낭비. (3) **Heterogeneous workload** — multiple ops 의 joint optimization. (4) **Long-tail** ops — 표준 라이브러리 미지원. **Limitations**: search 시간 (hours), 정확도 보장 없음. → AutoSchedule 의 강점이 인력 부재 시.
</details>

**문제 3 (논문 비평)**: Mobile 의 LLM serving (Whisper, LLaMA-mobile) 의 한계와 future?

<details>
<summary>해설</summary>

(1) **Memory limit** — 1B+ params 가 4-bit quantize 후에도 500MB+. mobile 의 RAM 한계. (2) **Battery** — sustained inference 의 thermal throttling. (3) **Latency** — server 의 GPU 보다 100× 느린 mobile NPU. → **Future**: (a) MLC-LLM 같은 mobile-specific compile, (b) Apple ANE 의 1B model 직접 지원, (c) BitNet 1.58-bit (Ch3-06) 으로 memory + compute 모두 절감, (d) Federated inference (server + mobile split). LLM 의 mobile-first 설계가 next frontier.
</details>

---

<div align="center">

[◀ 이전 (03. Dynamic Batching)](./03-dynamic-batching.md) · [📚 README](../README.md) · [🏁 END (Back to README)](../README.md)

</div>
