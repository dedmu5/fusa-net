# FUSA-Net: Fine-Grained Unified Score-Audio Alignment

> **Master's thesis project — Pontificia Universidad Católica de Chile**  
**Data Scientist | Machine Learning Engineer | Multimodal AI**
> Cross-modal contrastive learning for Music Information Retrieval

<br>

**FUSA-Net** learns to align sheet music images and audio recordings in a shared embedding space — enabling a model to answer *"does this audio match this score?"* with high precision, even across different instruments, tempos, and transpositions.

---

## Results

Evaluated on the PDMX-FUSA test split (bidirectional audio ↔ score retrieval):

| Metric | Score |
|--------|-------|
| **Recall@1** | **66.87%** |
| **Recall@10** | **92.24%** |
| **Modality Gap** | **0.0360** |

> A modality gap of 0.036 (vs. ~0.6 in vanilla CLIP) indicates tight cross-modal alignment — the model places audio and score embeddings in nearly the same region of the latent space.

---

## Architecture

<p align="center">
  <img src="figures/architecture.png" width="720" alt="FUSA-Net architecture"/>
</p>

Both modalities pass through **frozen** pretrained encoders and are projected into a shared 256-d space via a **residual CCA-initialized projection head**. The total loss combines a Decoupled Contrastive Loss (DCL) for cross-modal alignment with 6 auxiliary musical regression/classification tasks.

**Encoders:**
- Audio → [`MuQ-large-msd-iter`](https://huggingface.co/OpenMuQ/MuQ-large-msd-iter) (music-pretrained transformer)
- Score → [`smt-camera-grandstaff`](https://huggingface.co/antoniorv6/smt-camera-grandstaff) (ConvNeXt, sheet music specialist)

---

## Key Design Decisions

### CCA Warm-Start
Standard contrastive learning suffers from a cold-start problem: random projection heads produce near-zero gradients when embeddings from two modalities are completely misaligned. FUSA-Net solves this by running **Canonical Correlation Analysis** on a representative batch before training, using the solution to initialize the projection head weights. Training then refines this initialization rather than starting from scratch.

### Notation-Aware MTL Grounding
Six auxiliary tasks — key signature, time signature, tempo, polyphony, pitch register, and note density — are jointly optimized alongside the contrastive loss. This acts as a regularizer that prevents representation collapse and keeps the latent space musically interpretable.

### Tempo Invariance by Design
Score/audio pairs are generated with deliberately varied tempos (swing, augmentation). The model therefore learns to align on **harmonic and structural identity**, ignoring absolute BPM — critical for real-world retrieval where the same piece may be performed at many different tempos.

### Residual Projection Head
Rather than discarding the CCA-initialized linear projection in favor of an MLP, a small non-linear correction is added **residually** on top. This preserves the geometrically sound CCA initialization while still allowing the head to learn non-linear corrections.

---

## PDMX-FUSA Dataset

PDMX-FUSA is a large-scale, **100% public-domain** dataset of aligned score/audio pairs, derived from the [PDMX](https://github.com/pdmx-dataset) corpus of MusicXML scores.

| Property | Value |
|----------|-------|
| Training examples | **291,648** aligned pairs |
| Score images | 1500×1500 px PNG |
| Audio | Synthesized WAV @ 24 kHz (FluidSynth) |
| Symbolic | MIDI + CSV musical features per fragment |
| License | ✅ 100% public domain |

**Curation:** Each MusicXML file is validated for rhythmic integrity, split into ~30-second **measure-aligned** fragments, and rendered through 4 augmentation variants (original, pitch shift, transpose, swing rhythm) to produce diverse training pairs. Feature extraction via music21 produces per-fragment annotations for all 6 auxiliary tasks.

---

## Stack

`Python` · `PyTorch` · `HuggingFace Transformers` · `Accelerate` · `music21` · `Verovio` · `FluidSynth` · `scikit-learn` · `FAISS` · `W&B`

---

## Installation

```bash
git clone https://github.com/dedmu5/FUSA.git
cd FUSA
pip install -e .
```

The dataset pipeline also requires **Verovio**, **FluidSynth**, and **rsvg-convert** — see [`CLAUDE.md`](CLAUDE.md) for full setup.

---

## Quickstart

```bash
# 1. Generate PDMX-FUSA from MusicXML files
python scripts/batch_process.py dataset.csv --output-dir ./pdmx_fusa

# 2. Train FUSA-Net
python fusa/training/train.py \
  --data_dir ./pdmx_fusa \
  --output_dir ./checkpoints \
  --epochs 500 --batch_size 512 --wandb_project fusa

# 3. Evaluate cross-modal alignment
python fusa/evaluation/alignment/evaluate_alignment.py \
  --model_path ./checkpoints/best_model.pt \
  --data_dir ./pdmx_fusa
```

---

## Project Structure

```
fusa/
├── data/          # PDMX-FUSA generation pipeline (fragmentation, rendering, augmentation)
├── model/         # FUSANet, FUSANetConfig, FUSANetTrainer, DCL + MTL losses
├── training/      # Training CLI + ablation study registry
├── evaluation/    # Alignment, audio encoder, and visual encoder evaluations
└── utils/         # Logging, validators, progress tracking

scripts/           # Batch processing, dataset browser (Streamlit), training launchers
```

---

## Citation

> Pretrained weights and full thesis document coming soon.

```bibtex
@mastersthesis{pozo2025fusa,
  title   = {FUSA-Net: Fine-Grained Unified Score-Audio Alignment},
  author  = {Pozo Lagos, Rodrigo Fabián},
  school  = {Pontificia Universidad Católica de Chile},
  year    = {2025},
}
```

---

## License

MIT — see [LICENSE](LICENSE).
