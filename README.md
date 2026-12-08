# Unified Tokenizer (UT)

Official implementation of **"Unified Neural Population Tokenization for Generalizable Decoding Across Recording Conditions"**.

## Overview

Intracortical brain–computer interfaces (iBCIs) suffer from neural recording drift across sessions and electrode configurations. Existing neural foundation models rely on session-, subject-, or unit-specific tokenizer parameters, which prevents zero-shot transfer to unseen sessions.

**Unified Tokenizer (UT)** is a lightweight, condition-agnostic front-end tokenizer containing **no session-, subject-, or unit-specific parameters**:
- Processes variable-size neural populations (`[B, N, T]`) into fixed-shape, permutation-invariant latent tokens (`[B, T, d]`).
- Maps recordings from different sessions, subjects, and tasks into a unified low-dimensional latent space without post-hoc alignment.
- Integrates seamlessly with downstream self-supervised neural foundation model backbones (e.g., NDT2, NEDS) to enable zero-shot and few-shot cross-session / cross-subject transfer.

## Architecture

The UT model (`models/ut.py`) is composed of four modular components:

- **`NeuroAdaptiveProjector`** (`models/neuro_adaptive_projector.py`): Shared temporal feature extraction followed by adaptive average pooling across the neuron dimension (Shared Temporal Encoder + Adaptive Symmetric Aggregator), producing a fixed-size, permutation-invariant population representation regardless of neuron count $N$.
- **`NeuralEncoder`** (`models/neural_encoder.py`): Compresses the aggregated representation into a low-dimensional variational latent space.
- **`NeuralDecoder`** (`models/neural_decoder.py`): Generative decoder backbone used during training to upsample latent tokens back to standardized feature maps.
- **`NeuroReconstructor`** (`models/neuro_reconstructor.py`): Adaptively interpolates decoder features back to the target session's neuron count $N_c$ for spike reconstruction (discarded at inference time).

Shared building blocks (`ResnetBlock`, `ResnetBlock1D`, `AttnBlock`, `Upsample`, `Downsample`, `Normalize`) live in `models/modules.py`.

## Repository Structure

```text
UnifiedTokenizer/
├── config/                         # Hydra configuration files
│   ├── defaults.yaml               # Default training & loss hyperparameters
│   ├── dataset/                    # Dataset split configs (Center-Out / Random-Target)
│   ├── model/                      # Model architecture configs
│   ├── train_co_multi_subject.yaml
│   ├── train_co_rt_multi_subject.yaml
│   └── train_rt_multi_subject.yaml
├── models/                         # Unified Tokenizer architecture
│   ├── __init__.py
│   ├── ut.py                       # NeuralVAE (UT) & BehaviorVAE definitions
│   ├── neuro_adaptive_projector.py # Shared temporal encoder & symmetric aggregator
│   ├── neural_encoder.py           # Universal / variational latent encoder
│   ├── neural_decoder.py           # Generative decoder
│   ├── neuro_reconstructor.py      # Adaptive neural reconstructor
│   └── modules.py                  # Shared residual, attention, and sampling blocks
├── utils/                          # Training & evaluation utilities
│   ├── dataset.py                  # Multi-session dataset & domain-level splits
│   ├── ema_model.py                # Exponential Moving Average (EMA)
│   ├── losses.py                   # KL & latent smoothness losses
│   ├── metrics.py                  # Reconstruction metrics & tracker
│   ├── plot_and_save.py            # Training curve plotting & logging
│   ├── scaler.py                   # Behavior normalization (max-scale / z-score)
│   └── scheduler.py                # Learning rate schedulers
├── comparison_with_spint/          # SPINT vs. UT+SPINT comparison code & configs (Table 5, App. S.14)
├── results/                        # Example visualization results
├── train_unified_tokenizer.py      # Main training entry point (Hydra + Accelerate)
└── environment.yml                 # Conda environment specification
```

## Installation

```bash
conda env create -f environment.yml
conda activate neds
```

## Data Preparation

Experiments use publicly available macaque M1/PMd motor cortex recordings (Perich & Miller, 2017) spanning center-out and random-target reaching tasks, binned at 20 ms intervals.

Place the preprocessed `.pkl` dataset files under `data/` according to the paths configured in `config/dataset/`, for example:
- `data/poyomp_center_out_20ms.pkl`
- `data/poyomp_random_target_20ms.pkl`
- `data/poyomp_center_out_random_target_20ms.pkl`

## Training

Training is managed with [Hydra](https://hydra.cc/) and [Accelerate](https://huggingface.co/docs/accelerate/):

```bash
# Single-GPU training (Center-Out multi-subject)
python train_unified_tokenizer.py --config-name train_co_multi_subject

# Multi-GPU training with Accelerate (Combined Center-Out + Random-Target)
accelerate launch train_unified_tokenizer.py --config-name train_co_rt_multi_subject
```

Outputs, checkpoints, and diagnostic snapshots are saved automatically to the Hydra run directory under `output/`.

## Citation

Citation details will be updated upon publication.
