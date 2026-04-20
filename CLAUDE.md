# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project Overview

**FUSA** (Fine-Grained Unified Score-Audio Alignment) is a multimodal MIR research system with two components:
1. **Dataset pipeline** — processes MusicXML files into **PDMX-FUSA**: paired score images + synthesized audio with musical annotations
2. **FUSA-Net** — a contrastive learning model that aligns the audio and score modalities

## Common Commands

### Dataset Generation
```bash
# Single file
python cli.py process score.mxl --output-dir ./pdmx_fusa

# Multiple files
python cli.py process *.mxl --output-dir ./pdmx_fusa --workers 8

# Batch from CSV
python scripts/batch_process.py dataset.csv --output-dir ./pdmx_fusa

# Analyze / report
python cli.py report ./pdmx_fusa --output report.json
```

### Training FUSA-Net
```bash
python fusa/training/train.py \
  --data_dir ./pdmx_fusa \
  --output_dir ./checkpoints \
  --epochs 500 \
  --batch_size 512 \
  --projector_type residual \
  --wandb_project fusa

# Multi-GPU
accelerate launch fusa/training/train.py --data_dir ./pdmx_fusa ...

# Resume from checkpoint
python fusa/training/train.py --data_dir ./pdmx_fusa --resume ./checkpoints/checkpoint_epoch_10.pt
```

### Evaluation
```bash
python fusa/evaluation/alignment/evaluate_alignment.py --model_path ./checkpoints/best.pt --data_dir ./pdmx_fusa
python fusa/evaluation/audio/evaluate.py --data_dir ./pdmx_fusa
python fusa/evaluation/visual/evaluate.py --data_dir ./pdmx_fusa

# Pre-cache embeddings
python fusa/evaluation/audio/precache.py --data_dir ./pdmx_fusa --output embeddings/
python fusa/evaluation/visual/precache.py --data_dir ./pdmx_fusa --output embeddings/

# Visualize dataset (Streamlit)
streamlit run scripts/visualize_dataset.py -- --data_dir ./pdmx_fusa
```

### Ablation Studies
```bash
python -c "from fusa.training.ablation_configs import list_experiments; print(list_experiments())"
```

## Architecture

### Dataset Pipeline (`fusa/data/`)

```
MusicXML → [Validation] → [Fragmentation ~30s] → [4 Augmentations] → [Rendering]
                                                                           ↓
                                                              images/ + audio/ + *.csv
```

- `pipeline.py` — orchestrates end-to-end processing per file
- `fragmentation.py` — splits scores into measure-based chunks
- `worker.py` — parallel augmentation + rendering (multiprocessing)
- `visual_renderer.py` — Verovio (MXL→SVG) + rsvg-convert (SVG→PNG)
- `audio_renderer.py` — FluidSynth (MIDI→WAV at 24 kHz)
- `feature_extraction.py` — extracts key, tempo, polyphony, density, etc. via music21
- `augmentations/` — pitch shift, transpose, note delete, swing

### FUSA-Net (`fusa/model/`)

```
Audio WAV → [MuQ encoder (frozen)]  → 1024-d
Score PNG → [SMT encoder (frozen)]  → 1024-d
                                          ↓
                              [CCA projection → 256-d]
                                          ↓
                             [Residual adapter (optional)]
                                          ↓
                                   L2 normalization
                                 ↙               ↘
                          [DCL Loss]         [MTL Losses × 8]
                       Audio↔Score          key, polyphony,
                       alignment            tempo, meter, …
```

- `config.py` — `FUSANetConfig` dataclass (single source of truth for all hyperparameters)
- `model.py` — `FUSANet`: encoders + projection heads (residual/linear/mlp)
- `dataset.py` — `FUSADataset` (grouped sampling by piece ID), `FUSANetCollator`
- `losses.py` — DCL (decoupled contrastive, identity targets) + MTL (cross-entropy + MSE)
- `trainer.py` — `FUSANetTrainer`: CCA warm-start, AMP, gradient accumulation, early stopping, R@K

### Key Design Decisions

- **Frozen encoders by default** — only projection head trains; set `--unfreeze_last_n_layers N` to fine-tune
- **CCA warm-start** — initializes projection head before contrastive training; cached at `cca_checkpoint.pt`; skip with `--disable_cca`
- **Residual projection** — linear CCA base + small non-linear correction to prevent gradient starvation
- **DCL identity targets** — only exact fragment pairs are positives; forces fine-grained alignment
- **MTL grounding** — 8 auxiliary tasks keep embeddings musically meaningful; weights fixed or learned (Kendall 2018)

## Environment & Dependencies

### External Binaries (must be in PATH or configured in `fusa/config.py`)

| Tool | Purpose | Default path |
|------|---------|--------------|
| `verovio` | MXL → SVG | `./dependencies/verovio-*/build/verovio` |
| `rsvg-convert` | SVG → PNG | system PATH |
| `fluidsynth` | MIDI → WAV | system PATH |
| GeneralUser GS SoundFont | audio synthesis | `./dependencies/GeneralUser-GS/*.sf2` |

### Key Environment Variables
```bash
FUSA_OUTPUT_DIR=./pdmx_fusa
FUSA_AUDIO_SAMPLE_RATE=24000
WANDB_PROJECT=fusa
```

### Pretrained Models
- Audio: `OpenMuQ/MuQ-large-msd-iter`
- Score: `antoniorv6/smt-camera-grandstaff`

## Install

```bash
pip install -e .
```
