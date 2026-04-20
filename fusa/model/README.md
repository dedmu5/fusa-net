# `fusa/model` — FUSA-Net Architecture

FUSA-Net is a multimodal contrastive learning model that aligns piano **score images** with **audio recordings** at the fragment level.

## Architecture

```
Audio WAV  →  [MuQ Audio Encoder (frozen)]   →  1024-d embedding
Score PNG  →  [SMT Visual Encoder (frozen)]  →  1024-d embedding
                                                       │
                                            [CCA Projection → D-d]
                                                       │
                                      [Residual Adapter (optional)]
                                                       │
                                              L2 Normalization
                                            ↙               ↘
                                     [DCL Loss]       [MTL Auxiliary Tasks]
                                  audio ↔ score         key, polyphony,
                                  alignment              tempo, meter,
                                  (identity targets)     register, density,
                                                         num_notes, num_barlines
```

## Module Reference

| File | Contents |
|------|----------|
| `config.py` | `FUSANetConfig` — all hyperparameters as a frozen dataclass |
| `model.py` | `FUSANet` — encoders, projection heads (residual / linear / MLP), MTL heads |
| `dataset.py` | `FUSADataset` — paired image+audio loader with grouped sampling; `FUSANetCollator` |
| `losses.py` | `DCLLoss` (decoupled contrastive, bidirectional) · `MTLLoss` (classification + regression) |
| `evaluation.py` | `evaluate_retrieval` — Recall@1/5/10 for audio→score and score→audio |
| `trainer.py` | `FUSANetTrainer` — CCA warm-start, AMP, gradient accumulation, early stopping, W&B logging |

## Key Design Decisions

**CCA warm-start** (`disable_cca=False`, default): fits a Canonical Correlation Analysis on a subset of embeddings before contrastive training. Result is cached to `cca_checkpoint.pt` and reused across ablation runs.

**Residual projection** (`projector_type="residual"`, default): a small non-linear adapter on top of the CCA linear base. Allows the model to correct the CCA alignment without discarding it.

**DCL identity targets**: only exact (audio, score) fragment pairs are positives. In-batch fragments from the same piece but different positions are treated as negatives — forcing fine-grained alignment.

**MTL grounding**: 8 auxiliary prediction tasks train on the same projected embeddings, grounding them in musical semantics. Weights are fixed scalars (default) or Kendall 2018 learnable log-variance parameters (`learnable_mtl_weights=True`).

## Quick Start

```python
from fusa.model import FUSANet, FUSANetConfig, FUSANetTrainer

config = FUSANetConfig(
    data_dir="./pdmx_fusa",
    output_dir="./checkpoints",
    epochs=500,
    batch_size=512,
)

trainer = FUSANetTrainer(config)
trainer.setup()
trainer.train()
```
