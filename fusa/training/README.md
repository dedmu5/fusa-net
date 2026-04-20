# `fusa/training` — Training Entry Points

## `train.py` — Main training script

Parses CLI arguments, builds a `FUSANetConfig`, and launches `FUSANetTrainer`.

```bash
python fusa/training/train.py \
  --data_dir ./pdmx_fusa \
  --output_dir ./checkpoints \
  --epochs 500 \
  --batch_size 512 \
  --projector_type residual \
  --wandb_project fusa

# Multi-GPU via Accelerate
accelerate launch fusa/training/train.py --data_dir ./pdmx_fusa ...
```

Key flags:

| Flag | Default | Description |
|------|---------|-------------|
| `--projector_type` | `residual` | Projection head: `residual`, `linear`, or `mlp` |
| `--disable_cca` | False | Cold start — skip CCA warm-start |
| `--cca_cache_path` | `./cca_checkpoint.pt` | Path to reuse CCA across runs |
| `--learnable_mtl_weights` | False | Kendall 2018 uncertainty-based MTL weights |
| `--unfreeze_last_n_layers` | 0 | Fine-tune last N encoder layers (0 = fully frozen) |
| `--weight_mtl_*` | varies | Per-task MTL loss weights |

## `ablation_configs.py` — Ablation study registry

Centralizes all ablation presets so experiments are reproducible from a single source of truth.

```python
from fusa.training.ablation_configs import build_ablation_config, list_experiments
from fusa.model import FUSANetConfig

print(list_experiments())  # show all (dimension, variant) pairs

base = FUSANetConfig(data_dir="./pdmx_fusa", ...)
config = build_ablation_config(base, dimension="mtl", variant="none")
```

Ablation dimensions:

| Dimension | Variants | Description |
|-----------|----------|-------------|
| `init` | `cca`, `cold` | CCA warm-start vs. cold start |
| `mtl` | `full`, `none`, `symmetric_only`, `asymmetric_only` | MTL task ablation |
| `proj` | `residual`, `linear`, `mlp` | Projection head architecture |
| `pool` | `concat`, `gem` | Pooling strategy |
