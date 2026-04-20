# `fusa/data` — PDMX-FUSA Dataset Generation Pipeline

This module processes raw MusicXML files into the **PDMX-FUSA** dataset: a collection of paired piano score images and synthesized audio recordings, annotated with musical features.

## Pipeline Overview

```
MusicXML file
    │
    ├─ [validation.py]       Wellformedness, rhythm, duration checks
    │
    ├─ [fragmentation.py]    Split into measure-based chunks (≤30–50 s each)
    │
    ├─ [worker.py]           For each fragment × augmentation (parallel):
    │   ├─ augmentations/    Apply pitch shift / transpose / note delete / swing
    │   ├─ visual_renderer.py  Verovio → SVG → PNG (score image)
    │   └─ audio_renderer.py   FluidSynth → WAV @ 24 kHz (audio)
    │
    └─ [feature_extraction.py]  Extract musical metadata per fragment
```

## Output Structure

```
pdmx_fusa/
├── images/           Score PNG images (one per fragment × augmentation)
├── audio/            WAV files at 24 kHz
├── musicxml/         Processed MusicXML fragments
├── logs/
└── *_features.csv    Tabular metadata per fragment
```

Each row in `*_features.csv` corresponds to one (fragment, augmentation) pair and contains:
`base_filename`, `fragment_index`, `augmentation_type`, `key`, `tempo`, `polyphony`, `meter`, `register`, `density`, `num_notes`, `num_barlines`, `duration_sec`, `output_base_name`, …

## Augmentation Strategies

| Type | Description |
|------|-------------|
| `original` | No modification |
| `pitch_shift` | Shift all pitches ±N semitones (keeps key) |
| `transpose` | Transpose to a different key |
| `note_delete` | Stochastically remove notes (simulates sparser textures) |
| `swing` | Apply swing rhythm feel |

## Key Entry Points

```python
from fusa.data import Pipeline
from fusa.config import AppConfig

config = AppConfig.from_env()
pipeline = Pipeline(config)
pipeline.run_for_file(Path("score.mxl"), max_workers=8)
```

Or via CLI: `python cli.py process score.mxl --output-dir ./pdmx_fusa`
