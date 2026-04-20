# `fusa/evaluation` — Evaluation Suite

Three evaluation tracks, each independent:

## `alignment/` — Audio-Visual Alignment

Measures how well FUSA-Net aligns audio and score embeddings using retrieval metrics.

```bash
python fusa/evaluation/alignment/evaluate_alignment.py \
  --model_path ./checkpoints/best_model.pt \
  --data_dir ./pdmx_fusa
```

**Metrics:** Recall@1, Recall@5, Recall@10 for audio→score and score→audio retrieval.

---

## `audio/` — Audio Encoder Evaluation

Evaluates audio encoder representations on downstream musical tasks (key detection, tempo estimation, etc.) independently of the score modality.

```bash
# Pre-cache embeddings (run once on login node)
python fusa/evaluation/audio/precache.py \
  --data_dir ./pdmx_fusa \
  --output ./embeddings/audio

# Evaluate with a linear probe
python fusa/evaluation/audio/evaluate.py \
  --precomputed_dir ./embeddings/audio
```

**Files:**
- `dataset.py` — `FusaAudioDataset`: loads WAV files + CSV labels
- `encoders.py` — `GeneralizedAudioEncoder`: wraps any HuggingFace audio model
- `tasks.py` — downstream task definitions and linear probe evaluation
- `precache.py` — pre-computes and saves embeddings to disk

---

## `visual/` — Visual Encoder Evaluation

Mirrors `audio/` for the score image modality.

```bash
python fusa/evaluation/visual/precache.py \
  --data_dir ./pdmx_fusa \
  --output ./embeddings/visual

python fusa/evaluation/visual/evaluate.py \
  --precomputed_dir ./embeddings/visual
```
