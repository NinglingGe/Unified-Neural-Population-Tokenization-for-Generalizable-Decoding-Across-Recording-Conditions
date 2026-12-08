# Comparison with SPINT (SPINT vs. UT+SPINT)

This directory contains the key model implementations, configurations, and evaluation code for the **SPINT vs. UT+SPINT** zero-shot and few-shot decoding comparison reported in **Table 5** and **Appendix S.14** of the paper.

## Overview

- **SPINT (Baseline)**: Uses raw per-neuron sliding windows (`[B, W, N]`) with a context-dependent identity encoder (`IDEncoder`) calibrated on unlabeled target trials, dynamic channel dropout, and a cross-attention decoder.
- **UT+SPINT**: Replaces SPINT's unit-level front-end with frozen 16-dimensional UT latents (`[B, W, 16]`) extracted over the same sliding windows, using a shared linear projection (`16 -> H`) and learnable temporal positional embeddings (`1 x W x H`), while keeping the cross-attention decoder, readout head, and training hyperparameters identical.

## Directory Structure

```text
comparison_with_spint/
├── configs/
│   ├── co_rt_spint.yaml        # SPINT baseline configuration
│   └── co_rt_ut_spint.yaml     # UT+SPINT configuration
└── src/
    ├── run_compare.py          # Experiment script (prepare / train / eval / summarize)
    ├── data/
    │   └── co_rt_datamodule.py # Sliding-window TrialStore, calibration sampling & few-shot splits
    └── models/
        ├── spint.py            # Original SPINT architecture (Le et al., 2026)
        └── ut_spint.py         # UT+SPINT adaptation
```

## Notes

- `src/data/co_rt_datamodule.py` and `src/run_compare.py` expect `UT_ROOT` and `UT_CONFIG` environment variables pointing to the preprocessed stage-2 dataset/metrics utilities when running `prepare` or `eval`.
- `src/models/spint.py` is adapted from the official SPINT repository (Copyright (c) 2024–2026 University of Washington, UW NeuroAI Lab).
