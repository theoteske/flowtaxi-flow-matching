# FlowTaxi Model Card — Conditional Continuous-Time Flow Matching

## 1. Model Overview

| Property | Value |
| :--- | :--- |
| **Model Name** | FlowTaxi Velocity Field MLP |
| **Model Architecture** | Conditional Vector Field MLP (Residual Blocks + Fourier/Sinusoidal Embeddings) |
| **Model Type** | Continuous-Time Conditional Flow Matching (Rectified Flow) |
| **Framework** | PyTorch 2.4+ (Pure PyTorch ML layer) |
| **Model Artifact Format** | `safetensors` (`models/production/model.safetensors`) |
| **Model SHA256** | `86737e027424ac58c8f3df1facbd5435c537e1dd8854c58754c55f1185b27567` |
| **W&B Experiment Run** | [c8s7vb5k](https://wandb.ai/theo-teske-umn/flowtaxi-flow-matching/runs/c8s7vb5k) |
| **Target Distribution** | Manhattan Yellow Taxi Drop-off Locations |
| **Conditioning Variable** | Weekday Drop-off Clock Hour ($h \in \{0, \dots, 23\}$) |

---

## 2. Model Architecture & Training Objective

### Continuous-Time Flow Matching Objective
FlowTaxi is trained using **Rectified Flow Matching**. The model learns a time-dependent vector field $v_\theta(\mathbf{x}_t, t, h)$ that transports standard 2D Gaussian noise $\mathbf{x}_0 \sim \mathcal{N}(0, \mathbf{I}_2)$ to normalized Manhattan drop-off coordinates $\mathbf{x}_1 \sim q(\mathbf{x} | h)$ along straight conditional probability paths:

$$\mathbf{x}_t = (1 - t)\mathbf{x}_0 + t\mathbf{x}_1, \quad t \in [0, 1]$$

The objective minimizes the mean squared error against the conditional target velocity $u_t(\mathbf{x}_1 | \mathbf{x}_0) = \mathbf{x}_1 - \mathbf{x}_0$:

$$\mathcal{L}_{\text{CFM}}(\theta) = \mathbb{E}_{t \sim U(0,1), \mathbf{x}_0 \sim \mathcal{N}(0, \mathbf{I}_2), (\mathbf{x}_1, h) \sim \mathcal{D}_{\text{train}}} \left[ \| v_\theta(\mathbf{x}_t, t, h) - (\mathbf{x}_1 - \mathbf{x}_0) \|_2^2 \right]$$

### Neural Architecture
- **Spatial Fourier Features**: Project 2D coordinates $\mathbf{x}_t$ into a $32$-dimensional spatial feature vector using $K=16$ random Gaussian Fourier projections at scale $\sigma=4.0$.
- **Time Embedding**: 128-dimensional sinusoidal time embedding $e(t)$ for $t \in [0, 1]$.
- **Cyclic Hour Embedding**: Cyclic trigonometric encoding $(\sin(2\pi h / 24), \cos(2\pi h / 24))$ projected through a linear layer into a 32-dimensional hour embedding.
- **Residual Vector Field MLP**: 4 residual blocks with hidden dimension $256$, SiLU activations, LayerNorm, and linear output projection to $2\text{D}$ velocity vectors.
- **Exponential Moving Average (EMA)**: Maintained with decay rate $\mu = 0.999$ during training. Production weights store the EMA parameters.

---

## 3. Intended Use & Non-Goals

### Primary Intended Use
- Educational showcase of production-grade continuous-time generative modeling, spatial data engineering, and serving infrastructure.
- High-fidelity visual sampling of Manhattan taxi demand density conditioned on weekday clock hour.

### Non-Goals & Out-of-Scope Uses
- **Not Demand Volume Forecasting**: The model predicts the *relative spatial probability density* given an hour, not total taxi trip volume or trip count.
- **Not Individual Trip Prediction**: The model generates samples from a continuous spatial distribution, not individual origin-destination trip paths.
- **Not Operational Dispatch**: Not intended for real-time fleet routing, pricing, or safety-critical urban infrastructure planning without further validation.

---

## 4. Quantitative Evaluation Results

The model was evaluated against held-out test drop-off records ($N=50,000$) across 5 key weekday hours ($00:00$, $08:00$, $12:00$, $18:00$, $23:00$) using $10,000$ generated samples per hour with the Midpoint solver (48 steps). Baseline comparisons include a **Global Gaussian Baseline** and a **Spatial Kernel Density Estimation (KDE) Baseline**.

### Overall Distributional Performance Metrics

| Model / Baseline | Sliced Wasserstein Distance (SWD) ↓ | H3 Jensen-Shannon Divergence (Res 9) ↓ | Top-20 Hotspot Recall ↑ |
| :--- | :---: | :---: | :---: |
| **Gaussian Baseline** | 0.1431 | 0.1807 | 24.0% |
| **Spatial KDE Baseline** | 0.0616 | 0.1326 | 42.0% |
| **FlowTaxi CFM (Ours)** | **0.0592** | **0.0589** | **62.0%** |

### Per-Hour Metrics Breakdown (FlowTaxi CFM)

| Weekday Hour | Sliced Wasserstein Distance (SWD) ↓ | H3 JSD (Res 9) ↓ | Top-20 Hotspot Recall ↑ |
| :---: | :---: | :---: | :---: |
| **00:00 (Midnight)** | 0.0789 | 0.0911 | 45.0% |
| **08:00 (Morning Rush)** | 0.0650 | 0.0533 | 90.0% |
| **12:00 (Midday)** | 0.0553 | 0.0561 | 60.0% |
| **18:00 (Evening Rush)** | **0.0272** | **0.0421** | 60.0% |
| **23:00 (Late Night)** | 0.0696 | 0.0517 | 55.0% |

---

## 5. Serving & Hardware Performance

Benchmarked on **GCP Cloud Run** (1 vCPU, 2 GiB RAM, single Uvicorn worker, PyTorch CPU execution) for $800$ trajectory samples per request with trajectory stride $2$.

| Quality Preset | ODE Solver | ODE Steps | Min Latency | p50 (Median) Latency | p95 Latency | Error Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Fast** | Midpoint | 48 | 10.14s | **11.95s** | 13.55s | 0.0% |
| **High Quality** | RK4 | 64 | 26.11s | **32.49s** | 35.36s | 0.0% |

---

## 6. Model Safety & Security Safeguards

1. **No Raw Pickles**: Saved exclusively in `safetensors` format (`model.safetensors`). Python `pickle` files are prohibited in production serving.
2. **SHA256 Integrity Verification**: The FastAPI lifespan startup handler computes the SHA256 hash of `model.safetensors` and verifies it against `metadata.json`. If a hash mismatch or corruption occurs, the service aborts initialization.
3. **Immutability**: All model parameters have `requires_grad_(False)` set and are locked in evaluation mode (`eval()`) during serving.
