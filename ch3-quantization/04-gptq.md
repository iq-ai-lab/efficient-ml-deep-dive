# 04. GPTQ — Optimal Brain Quantization (Frantar 2023)

## 🎯 핵심 질문

- GPTQ 의 objective $\min_{\hat{W}} \|WX - \hat{W}X\|_F^2$ 가 어떻게 OBS (Ch2-02) 의 직접 일반화인가?
- $H = XX^\top$ (Hessian of LS loss) 를 어떻게 column-wise 양자화에 사용하는가?
- Column $i$ 양자화 후 나머지 column 을 update 하는 closed-form 은?
- 왜 GPTQ 가 4-bit LLM 의 표준이 되었는가 — calibration 작은 set 으로도 minimal acc drop?

---

## 🔍 왜 GPTQ 가 LLM Quantization 의 표준인가

GPTQ (Frantar 2023) 는 OBS 의 30년 만의 부활 — **layer-wise + column-wise** 의 두 핵심 변형으로 1B+ params LLM 에서도 single GPU 에서 INT4 양자화 가능. 이 문서는 그 수학적 정당화와 알고리즘을 정리합니다.

---

## 📐 수학적 선행 조건

- Optimal Brain Surgeon (Ch2-02) — full Hessian 기반 single-weight removal
- Quantization 기본 (Ch3-01)
- 선형 대수: matrix inversion, Cholesky, Sherman-Morrison
- Least squares optimization

---

## 📖 직관적 이해

### Layer-Wise Reconstruction

```
Pre-trained layer:  y = W x       (W: weight, x: activation)
                          ↓ quantize
Quantized layer:    ŷ = Ŵ x

Goal:    minimize ‖W x − Ŵ x‖² over calibration set X
         ↑
         layer-wise — model 전체 loss 보다 단순
```

### Column-Wise Sequential Quantization

```
W = [w_1 | w_2 | ... | w_d]   (column 단위 분해)
                ↓
Quantize w_1: w_1 → ŵ_1
Update w_2, ..., w_d:  Hessian 기반 error compensation
                ↓
Quantize w_2: ...
                ↓
... 계속
```

**핵심**: 각 column 양자화 시 발생하는 error 를 다음 column 들이 즉시 흡수 (OBS 의 remaining weights adjustment).

---

## ✏️ 엄밀한 정의

### 정의 4.1 — GPTQ Objective

각 layer 별:
$$
\min_{\hat{W}} \|WX - \hat{W}X\|_F^2 = \min_{\hat{W}} \mathrm{tr}((W-\hat{W}) XX^\top (W-\hat{W})^\top)
$$

$X \in \mathbb{R}^{d \times N_{\text{cal}}}$: calibration activation. **Hessian** $H = XX^\top$.

### 정의 4.2 — Column-wise Update Rule

Column $q$ 를 quantize $\hat{w}_q = Q(w_q)$. 발생 error $e_q = w_q - \hat{w}_q$. 나머지 columns:
$$
W[:, q+1:] \leftarrow W[:, q+1:] - e_q \cdot \frac{H^{-1}_{q, q+1:}}{H^{-1}_{qq}}
$$

(OBS 의 Sherman-Morrison-like update — column 기준 일반화).

### 정의 4.3 — GPTQ Algorithm

```
Input: W (d × m), H = XX^T (d × d)
1. H = H + λI                       # numerical stability
2. H_inv = Cholesky(H)^{-1}          # upper triangular
3. for column q = 1, 2, ..., d:
     ŵ_q = Q(w_q)                    # quantize
     e_q = (w_q - ŵ_q) / H_inv[q,q]
     W[:, q+1:] -= e_q ⊗ H_inv[q, q+1:]    # update remaining
4. return ŵ
```

### 정의 4.4 — Group-wise Quantization

각 column 을 group (e.g., 128 element) 으로 나눠 각 group 마다 own scale $s_g$:
$$
\hat{w}_{q, g} = s_g \cdot \mathrm{round}(w_{q, g} / s_g)
$$

→ per-channel 보다 fine-grained → INT4 에서도 acc 보존.

---

## 🔬 정리와 증명

### 정리 4.1 — GPTQ ↔ OBS 의 일반화

OBS 의 single-weight removal $\Delta L = w_i^2 / (2 H^{-1}_{ii})$, $\Delta w \propto -H^{-1}_{:, i}$. GPTQ 의 column-wise quantization:
- "$w_i$ 를 0 으로" → "$w_q$ 를 $\hat{w}_q$ 로"
- Single weight → entire column

→ OBS 의 row/column 일반화.

**증명 sketch**: column quantization 의 LS objective 의 미분이 OBS 의 KKT condition 과 동형. Hessian $H$ 와 update 규칙 동일 form $\square$.

### 정리 4.2 — Cholesky-Based Efficient Inversion

Hessian $H$ 의 Cholesky $H = L L^\top$. $H^{-1} = L^{-\top} L^{-1}$. Column $q$ 의 update 만 필요 → $L^{-1}$ 의 column 직접 계산 가능, $O(d^2)$ per column.

총 $O(d^3)$ per layer — 1B param × 80 layer 에 대해 single GPU 에서 수 시간.

### 정리 4.3 — Calibration Set 의 작은 size 충분

GPTQ 는 128-1024 sample 만으로 정확. 이유: $H$ 의 dominant eigenstructure 가 small sample 로 충분히 추정. **Marchenko-Pastur** distribution 의 spectrum convergence.

### 정리 4.4 — INT4 GPTQ 의 acc 보존

LLaMA-7B 의 INT4 GPTQ: perplexity drop < 0.5 (vs FP16). Naive PTQ INT4: drop > 5. **column-wise error compensation** 의 결정적 차이.

---

## 💻 PyTorch 구현 검증

### 실험 1 — GPTQ 의 핵심 알고리즘

```python
import torch

def gptq_quantize_layer(W, X, n_bits=4, group_size=128, damp=0.01):
    """
    W: (rows, cols) — rows = output_dim, cols = input_dim (we quantize columns)
    X: (cols, n_cal) — calibration input
    """
    rows, cols = W.shape
    H = X @ X.T   # (cols, cols)
    H = H + damp * torch.diag(torch.diag(H))   # damping
    
    # Cholesky inverse (upper triangular)
    H = torch.linalg.cholesky(H, upper=True)
    H = torch.linalg.cholesky_inverse(H)
    H = torch.linalg.cholesky(H, upper=True)
    Hinv = H

    W_q = W.clone()
    qmax = 2**(n_bits-1) - 1

    for q in range(cols):
        col = W_q[:, q].clone()
        # Quantize this column (per-row scale within group)
        # Group quantization: 매 group_size column 마다 새 scale
        if q % group_size == 0:
            group_end = min(q + group_size, cols)
            scales = W_q[:, q:group_end].abs().amax(dim=1) / qmax  # per-row
        s = scales
        col_q = (col / s).round().clamp(-qmax-1, qmax)
        W_q[:, q] = col_q * s
        # Compute error
        e = (col - W_q[:, q]) / Hinv[q, q]
        # Update remaining columns
        if q + 1 < cols:
            W_q[:, q+1:] -= torch.outer(e, Hinv[q, q+1:])

    return W_q
```

### 실험 2 — Calibration Set 수집

```python
def collect_activation(model, layer_name, calib_loader, n_samples=128):
    """Layer 의 input activation 수집"""
    activations = []
    def hook(module, input, output):
        activations.append(input[0].detach())
    handle = dict(model.named_modules())[layer_name].register_forward_hook(hook)
    model.eval()
    with torch.no_grad():
        for i, (x, _) in enumerate(calib_loader):
            if i >= n_samples: break
            model(x.cuda())
    handle.remove()
    return torch.cat(activations, dim=0)   # (n_samples * batch, hidden)
```

### 실험 3 — Layer-by-Layer GPTQ

```python
def gptq_full_model(model, calib_loader, n_bits=4):
    """Each Linear layer 를 sequential GPTQ"""
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            X = collect_activation(model, name, calib_loader)   # (N, in_features)
            X = X.T   # (in_features, N) for our convention
            W = module.weight.data.clone()   # (out, in)
            W_q = gptq_quantize_layer(W, X, n_bits=n_bits)
            module.weight.data = W_q
    return model
```

### 실험 4 — Naive PTQ vs GPTQ Acc 비교

```python
def naive_int4(W):
    qmax = 7
    s = W.abs().max() / qmax
    return (W/s).round().clamp(-8, 7) * s

# 비교
W = layer.weight.data
W_naive = naive_int4(W)
W_gptq = gptq_quantize_layer(W, X_cal, n_bits=4)

# Reconstruction error
err_naive = ((W - W_naive) @ X_cal).norm()
err_gptq = ((W - W_gptq) @ X_cal).norm()
print(f"Naive: {err_naive:.4f}, GPTQ: {err_gptq:.4f}")
# GPTQ 가 dramatically smaller (5-10× 감소가 흔함)
```

---

## 🔗 실전 활용

| 모델 | GPTQ 적용 |
|------|----------|
| LLaMA-7B / 13B | INT4 group-128, perplexity drop < 0.5 |
| LLaMA-70B | INT4 + GPTQ + 80GB GPU fitting |
| GPT-NeoX-20B | INT4 GPTQ + KV cache INT8 |
| Mistral 7B | INT4, MoE 의 expert 별 GPTQ |
| Vision (less common) | GPTQ less mature, AWQ 권장 |

---

## ⚖️ 가정과 한계

- $H = XX^\top$ 의 LS Hessian 가정 — softmax/non-quadratic loss 의 다른 layer 에서는 다른 H.
- Sequential column processing — parallelism 제한 (group 단위로 partial parallelism).
- Calibration set bias — OOD prompt 에서 큰 drop.
- 4-bit 이하 (INT2, INT3) 는 GPTQ 도 unstable — AWQ + GPTQ 결합 또는 NF4 (Ch3-06) 권장.
- Fine-tuned model 은 GPTQ 후 추가 calibration 필요.

---

## 📌 핵심 정리

$$
\boxed{\hat{w}_q = Q(w_q), \quad W[:, q+1:] \leftarrow W[:, q+1:] - \frac{w_q - \hat{w}_q}{H^{-1}_{qq}} \cdot H^{-1}_{q, q+1:}}
$$

| GPTQ 컴포넌트 | 역할 |
|-------------|------|
| Layer-wise objective | $\|WX - \hat{W}X\|^2$, 작음 |
| Column-wise sequential | OBS-style error propagation |
| Cholesky inverse | $O(d^2)$ per column update |
| Group quantization | per-128 elements, fine-grained scale |
| Small calibration | 128-1024 sample 충분 |

> **핵심**: GPTQ = OBS 의 LLM 적용 — single GPU 에서 INT4 LLM 을 수 시간에 quantize.

---

## 🤔 생각해볼 문제 (+ 해설)

**문제 1 (기초)**: GPTQ 의 column-wise update 가 "한 column quantize 후 나머지 보상" 인 이유?

<details>
<summary>해설</summary>

LS loss $\|WX - \hat{W}X\|^2$ 는 column 간 cross term 을 H 에 인코딩. column $q$ 양자화 시 error $e_q$ 가 발생하면, 나머지 column 이 그 error 를 흡수하도록 update 가능 — H 의 off-diagonal 이 정확히 그 흡수 방향. OBS 의 single-weight removal 의 LLM column 일반화.
</details>

**문제 2 (심화)**: GPTQ + AWQ (Ch3-05) 를 결합하면 어떤 이득이 있을 수 있는가?

<details>
<summary>해설</summary>

AWQ 는 activation outlier channel 보호 (equivalent scaling). GPTQ 는 weight 양자화 정확도 개선. 결합 절차: ① AWQ 로 outlier-protected $W'$ 변환, ② $W'$ 를 GPTQ 로 column-wise INT4. 두 효과 곱 — outlier robustness + Hessian 기반 정확. 실제로 일부 LLM serving stack 이 이 조합 사용.
</details>

**문제 3 (논문 비평)**: GPTQ 가 INT2 에서 fails 하는 근본 원인?

<details>
<summary>해설</summary>

INT2 의 4 levels 만으로는 column 단위 LS objective 의 해 공간이 너무 작음. Quadratic 근사 (LS 의 H) 가 정확한 영역 외부로 step 강제 → error compensation 의 가정 위반. 또한 small calibration H 추정의 noise 가 INT2 의 narrow grid 에서 dominant. → INT2 에는 BitNet 같은 ternary-aware training 또는 NF (non-uniform) format 이 필요. AWQ + GPTQ 결합도 INT2 에서는 fail — 새 연구 영역.
</details>

---

<div align="center">

[◀ 이전 (03. QAT 와 STE)](./03-qat-ste.md) · [📚 README](../README.md) · [다음 ▶ (05. AWQ 와 SmoothQuant)](./05-awq-smoothquant.md)

</div>
