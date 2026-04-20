"""
Dataset and data loading module for FUSA-Net.
Fixed: Replaced class-based Resample with functional.resample to eliminate CPU bottleneck.
"""
import torch
import torch.nn.functional as F
import pandas as pd
import torchaudio
import torchaudio.functional as F_audio  # functional API avoids stateful resampler overhead
from torch.utils.data import Dataset
from pathlib import Path
from PIL import Image
from typing import Dict, List, Any, Optional
import numpy as np
from sklearn.model_selection import train_test_split
from transformers import AutoImageProcessor
import warnings
from .config import FUSANetConfig

try:
    import soundfile as sf
    import librosa
    SOUNDFILE_AVAILABLE = True
except ImportError:
    SOUNDFILE_AVAILABLE = False
    warnings.warn("soundfile/librosa not available. Audio loading may fail with torchcodec errors.")


class FUSADataset(Dataset):
    """
    Dataset for paired piano scores and audio with metadata for MTL tasks.
    """
    _split_indices: Optional[Dict[str, List[str]]] = None

    def __init__(
        self, 
        config: FUSANetConfig, 
        split: str = 'train',
        transform_image: Optional[Any] = None
    ):
        assert split in ['train', 'validation', 'test'], f"Invalid split: {split}"
        self.split = split
        self.config = config
        self.data_root = Path(config.data_dir)
        self.transform_image = transform_image
        
        # --- Check for Explicit Split Directory ---
        self.split_dir = self.data_root / split
        self.is_pre_split = self.split_dir.exists() and (self.split_dir / "images").exists()

        if self.is_pre_split:
            print(f"[Dataset] Found explicit split directory: {self.split_dir} (Skipping internal split)")
            self.images_dir = self.split_dir / "images"
            self.audio_dir = self.split_dir / "audio"
            
            # Load all basenames from the split directory
            png_files = list(self.images_dir.glob("*.png"))
            self.fragment_basenames = [p.stem for p in png_files]
            
            # Apply Dataset Percentage (Subsampling) if requested
            if self.config.dataset_percentage < 1.0:
                import random
                # Ensure deterministic subsampling
                random.seed(self.config.random_seed)
                # Sort first to ensure stability before random sample
                self.fragment_basenames.sort()
                sample_size = int(len(self.fragment_basenames) * self.config.dataset_percentage)
                if sample_size > 0:
                    self.fragment_basenames = random.sample(self.fragment_basenames, sample_size)
                    print(f"[Dataset] Applied dataset_pct={self.config.dataset_percentage}, kept {len(self.fragment_basenames)} samples")
            
        else:
            # Fallback to Monolithic (Internal Split)
            self.images_dir = self.data_root / "images"
            self.audio_dir = self.data_root / "audio"
            
            if FUSADataset._split_indices is None:
                print(f"[Dataset] First initialization - calculating splits from ROOT...")
                self._calculate_splits()
                
            self.fragment_basenames = FUSADataset._split_indices[self.split]
            
        self._load_metadata()
        self._validate_files()
        print(f"[Dataset] Split '{split}' initialized with {len(self.fragment_basenames)} samples")

    def _calculate_splits(self):
        """Split all piece IDs into train/validation/test sets without data leakage across pieces."""
        try:
            csv_files = list(self.data_root.glob("*_features.csv"))
            if not csv_files:
                raise FileNotFoundError(f"No *_features.csv files in {self.data_root}")
            
            df = pd.concat([pd.read_csv(f, sep=';') for f in csv_files], ignore_index=True)
            all_basenames = df["output_base_name"].dropna().unique().tolist()
            
            # Filter incomplete groups first
            all_basenames = self._filter_complete_groups(all_basenames)
            
            # Group by Piece ID to avoid leakage
            from collections import defaultdict
            piece_map = defaultdict(list)
            for name in all_basenames:
                pid = name.split("_")[0]
                piece_map[pid].append(name)
            
            all_piece_ids = list(piece_map.keys())
            
            # Split Piece IDs
            train_ids, test_ids = train_test_split(
                all_piece_ids, test_size=self.config.test_split_size, random_state=self.config.random_seed, shuffle=True
            )
            
            # Split Train -> Train/Val
            relative_val_size = self.config.validation_split_size / (1.0 - self.config.test_split_size)
            train_ids, val_ids = train_test_split(
                train_ids, test_size=relative_val_size, random_state=self.config.random_seed, shuffle=True
            )
            
            # Apply Dataset Percentage (Subsampling)
            if self.config.dataset_percentage < 1.0:
                import random
                random.seed(self.config.random_seed)
                train_ids = random.sample(train_ids, int(len(train_ids) * self.config.dataset_percentage))
                val_ids = random.sample(val_ids, int(len(val_ids) * self.config.dataset_percentage))
                test_ids = random.sample(test_ids, int(len(test_ids) * self.config.dataset_percentage))

            # Flatten back to list of filenames
            train = [name for pid in train_ids for name in piece_map[pid]]
            val = [name for pid in val_ids for name in piece_map[pid]]
            test = [name for pid in test_ids for name in piece_map[pid]]
            
            FUSADataset._split_indices = {'train': train, 'validation': val, 'test': test}
            
        except Exception as e:
            FUSADataset._split_indices = {'train': [], 'validation': [], 'test': []}
            raise e

    def _filter_complete_groups(self, basenames: List[str]) -> List[str]:
        """Retain only basenames belonging to pieces that have at least ``min_group_size`` fragments."""
        from collections import defaultdict
        groups = defaultdict(list)
        for basename in basenames:
            parts = basename.split("_")
            if len(parts) >= 2:
                piece_id = parts[0]
                groups[piece_id].append(basename)
        
        complete_basenames = []
        for piece_id, group_basenames in groups.items():
            if len(group_basenames) >= self.config.min_group_size:
                complete_basenames.extend(group_basenames)
        return complete_basenames

    def _load_metadata(self):
        """Load and index the feature CSV files, filtering rows to the current split."""
        # Determine search path for CSVs
        if hasattr(self, 'is_pre_split') and self.is_pre_split:
             search_path = self.split_dir
        else:
             search_path = self.data_root
             
        csv_files = list(search_path.glob("*_features.csv"))
        
        # Fallback to data_root if no CSVs found in split_dir (common metadata file)
        if not csv_files and search_path != self.data_root:
             csv_files = list(self.data_root.glob("*_features.csv"))

        if not csv_files:
            # Create empty DF if no metadata found
            self.metadata_df = pd.DataFrame(columns=["output_base_name"])
            return

        df = pd.concat([pd.read_csv(f, sep=';') for f in csv_files], ignore_index=True)
        
        # Filter for current split
        self.metadata_df = df[df["output_base_name"].isin(self.fragment_basenames)].copy()
        
        # Deduplicate
        if "output_base_name" in self.metadata_df.columns:
            self.metadata_df.set_index("output_base_name", inplace=True)
            self.metadata_df = self.metadata_df[~self.metadata_df.index.duplicated(keep='first')]

    def _validate_files(self):
        """Remove basenames whose audio or image files are missing or corrupt."""
        # Optimization: Only check a small subset if dataset is huge
        fast_mode = len(self.fragment_basenames) > 50000
        valid_basenames = []
        full_check_sample_n = min(1000, int(len(self.fragment_basenames)*0.01)) if fast_mode else len(self.fragment_basenames)
        
        for i, basename in enumerate(self.fragment_basenames):
            if not (self.audio_dir / f"{basename}.wav").exists():
                continue
            if not (self.images_dir / f"{basename}.png").exists():
                continue
            
            # Only verify image integrity for the first N samples
            if not fast_mode or i < full_check_sample_n:
                try:
                    Image.open(self.images_dir / f"{basename}.png").verify()
                except:
                    continue
            
            valid_basenames.append(basename)
            
        self.fragment_basenames = valid_basenames

    def __len__(self):
        """Return the number of valid fragments in this split."""
        return len(self.fragment_basenames)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        """Load a sample, retrying the next index on failure."""
        try:
            return self._load_sample(idx)
        except Exception as e:
            print(f"Error loading sample {idx}: {e}. Skipping.")
            # Simple retry strategy
            idx = (idx + 1) % len(self)
            return self._load_sample(idx)

    def _load_sample(self, idx: int) -> Dict[str, Any]:
        """Load image, audio, and metadata for a single fragment and return them as a dict."""
        base_name = self.fragment_basenames[idx]
        
        # --- Image Loading ---
        image_path = self.images_dir / f"{base_name}.png"
        try:
            score_image = Image.open(image_path).convert("RGB")
        except Exception as e:
            print(f"CRITICAL: Failed to load image {image_path}: {e}")
            score_image = Image.new("RGB", (224, 224))

        # --- Audio Loading ---
        audio_path = self.audio_dir / f"{base_name}.wav"
        try:
            # Torchaudio load is generally fastest
            waveform, sr = torchaudio.load(str(audio_path))
        except Exception:
            # Fallback to Soundfile if codec issues
            if SOUNDFILE_AVAILABLE:
                data, sr = sf.read(str(audio_path))
                waveform = torch.from_numpy(data).float()
                if waveform.ndim == 1:
                    waveform = waveform.unsqueeze(0)
                else:
                    waveform = waveform.T
            else:
                raise

        # Ensure Mono
        if waveform.shape[0] > 1:
            waveform = waveform.mean(dim=0, keepdim=True)

        # --- OPTIMIZED RESAMPLING ---
        # Replaced class-based transform (slow init) with functional (stateless/fast)
        if sr != self.config.target_sample_rate:
            waveform = F_audio.resample(waveform, sr, self.config.target_sample_rate)
        
        waveform = waveform.squeeze(0)
        
        metadata = self._extract_metadata(base_name)

        return {
            "score_image": score_image,
            "audio_waveform": waveform,
            "sample_rate": self.config.target_sample_rate,
            "metadata": metadata,
            "base_name": base_name
        }

    def _extract_metadata(self, base_name: str) -> Dict[str, Any]:
        """Extract musical metadata from the CSV row corresponding to ``base_name``."""
        try:
            row = self.metadata_df.loc[base_name]
            if isinstance(row, pd.DataFrame):
                row = row.iloc[0]
        except:
            return {"piece_id": base_name.split("_")[0], "augmentation_type": "original"}

        metadata = {
            "piece_id": base_name.split("_")[0],
            "augmentation_type": "transposed" if "transposed" in base_name else "original"
        }
        
        # Safe getter
        def g(k, d=0.0, t=float):
            return t(row[k]) if k in row and pd.notna(row[k]) else d
            
        metadata.update({
            "tempo": g("avg_bpm", 120.0),
            "polyphony": g("max_polyphony", 0, int),
            "register": g("pitch_mean", 60.0),
            "density": g("note_density_per_sec", 1.0),
            "num_barlines": g("num_barlines", 20.0),
            "num_notes": g("num_notes", 200.0),
            "num_rests": g("num_rests", 30.0)
        })

        if "key_signature_sharps" in row and pd.notna(row["key_signature_sharps"]):
            try:
                import ast
                l = ast.literal_eval(str(row["key_signature_sharps"]))
                if l: metadata["key"] = (int(l[0]) + 7) % 12
            except: pass
            
        if "time_signatures" in row and pd.notna(row["time_signatures"]):
            try:
                import ast
                l = ast.literal_eval(str(row["time_signatures"]))
                if l: metadata["meter"] = self._time_signature_to_class(l[0])
            except: pass
            
        return metadata

    @staticmethod
    def _time_signature_to_class(s: str) -> int:
        mapping = {"4/4":0, "3/4":1, "2/4":2, "6/8":3, "3/8":4, "2/2":5, "5/4":6, "7/8":7, "9/8":8, "12/8":9}
        return mapping.get(str(s).strip(), 0)


class FUSANetCollator:
    """
    Collate function for raw (non-precomputed) FUSA-Net batches.

    Processes score images with the HuggingFace image processor, pads or truncates
    audio waveforms to a fixed length, and stacks per-sample metadata into tensors.
    """

    def __init__(self, config, image_processor):
        """
        Args:
            config: Training configuration providing ``audio_max_samples``.
            image_processor: HuggingFace ``AutoImageProcessor`` for the score encoder.
        """
        self.config = config
        self.image_processor = image_processor

    def __call__(self, batch_samples):
        """Collate a list of dataset samples into a model-ready batch dict."""
        batch_samples = [b for b in batch_samples if b is not None]
        if not batch_samples:
            return None

        images = [s["score_image"] for s in batch_samples]
        waveforms = [s["audio_waveform"] for s in batch_samples]
        metadatas = [s["metadata"] for s in batch_samples]

        score_inputs = self.image_processor(images=images, return_tensors="pt")
        
        processed_waveforms = []
        target_len = self.config.audio_max_samples
        
        for wav in waveforms:
            if wav.shape[0] > target_len:
                wav = wav[:target_len]
            elif wav.shape[0] < target_len:
                pad_len = target_len - wav.shape[0]
                wav = F.pad(wav, (0, pad_len))
            processed_waveforms.append(wav)
            
        audio_inputs = torch.stack(processed_waveforms)
        batched_metadata = self._collate_metadata(metadatas)
        
        return {
            "score_inputs": score_inputs["pixel_values"],
            "audio_inputs": audio_inputs,
            "metadata": batched_metadata
        }

    def _collate_metadata(self, metadatas):
        """Stack per-sample metadata dicts into lists and tensors suitable for batched loss computation."""
        collated = {
            "piece_ids": [m["piece_id"] for m in metadatas],
            "augmentation_types": [m["augmentation_type"] for m in metadatas],
        }
        keys_to_stack = ["key", "tempo", "polyphony", "meter", "register", "density", "num_barlines", "num_notes", "num_rests"]
        
        if metadatas:
            first = metadatas[0]
            for key in keys_to_stack:
                if key in first:
                    vals = [m.get(key, 0) for m in metadatas]
                    dtype = torch.long if key in ["key", "polyphony", "meter"] else torch.float
                    collated[f"{key}_label"] = torch.tensor(vals, dtype=dtype)
        return collated


class PrecomputedEmbeddingsDataset(Dataset):
    """
    Dataset that serves pre-extracted encoder features from a ``.pt`` cache file.

    Using cached embeddings removes the encoder forward passes from the training loop,
    dramatically reducing GPU memory and time per epoch.
    """

    def __init__(self, precomputed_path: str):
        """Load cached audio and score embeddings plus metadata from ``precomputed_path``."""
        print(f"[PrecomputedDataset] Loading from {precomputed_path}...")
        data = torch.load(precomputed_path, weights_only=False)
        self.audio_embeddings = data["audio_embeddings"]
        self.score_embeddings = data["score_embeddings"]
        self.piece_ids = data.get("piece_ids", [])
        self.augmentation_types = data.get("augmentation_types", [])
        self.metadata = data.get("metadata", {})
        
        if len(self.piece_ids) != len(self.audio_embeddings):
            self.piece_ids = [f"unk_{i}" for i in range(len(self.audio_embeddings))]
            self.augmentation_types = ["original"] * len(self.audio_embeddings)

    def __len__(self):
        """Return the number of cached embedding pairs."""
        return len(self.audio_embeddings)

    def __getitem__(self, idx: int) -> Dict[str, Any]:
        sample = {
            "audio_embedding": self.audio_embeddings[idx],
            "score_embedding": self.score_embeddings[idx],
            "piece_id": self.piece_ids[idx],
            "augmentation_type": self.augmentation_types[idx],
        }
        if self.metadata:
            for key, val in self.metadata.items():
                if isinstance(val, torch.Tensor):
                    sample[key] = val[idx]
                elif isinstance(val, list):
                    sample[key] = val[idx]
        return sample


class PrecomputedEmbeddingsCollator:
    """Collator for ``PrecomputedEmbeddingsDataset`` that stacks embedding tensors and metadata."""

    def __call__(self, batch_samples):
        """Collate precomputed embedding samples into a model-ready batch dict."""
        batch_samples = [b for b in batch_samples if b is not None]
        if not batch_samples:
            return None
        
        audio_embs = torch.stack([s["audio_embedding"] for s in batch_samples])
        score_embs = torch.stack([s["score_embedding"] for s in batch_samples])
        
        metadata = {
            "piece_ids": [s["piece_id"] for s in batch_samples],
            "augmentation_types": [s["augmentation_type"] for s in batch_samples],
        }
        
        first = batch_samples[0]
        for key in first.keys():
            if key not in ["audio_embedding", "score_embedding", "piece_id", "augmentation_type"]:
                if isinstance(first[key], torch.Tensor):
                    metadata[key] = torch.stack([s[key] for s in batch_samples])
                    
        return {
            "audio_features": audio_embs,
            "score_features": score_embs,
            "metadata": metadata
        }


class GroupedBatchSampler(torch.utils.data.Sampler):
    """
    Sampler that builds batches by grouping samples from the same piece_id.
    """
    def __init__(self, dataset, batch_size, samples_per_piece=2, shuffle=True, drop_last=False):
        self.batch_size = int(batch_size)
        self.samples_per_piece = max(1, int(samples_per_piece))
        self.shuffle = shuffle
        self.drop_last = drop_last
        self.piece_to_indices = {}

        if hasattr(dataset, "fragment_basenames"):
            for idx, name in enumerate(dataset.fragment_basenames):
                try:
                    pid = name.split("_")[0]
                    aug = "transposed" if "transposed" in name else "original"
                except:
                    pid, aug = f"unk_{idx}", "original"
                self.piece_to_indices.setdefault(pid, []).append((idx, aug))
        elif hasattr(dataset, "piece_ids"):
             for idx, (pid, aug) in enumerate(zip(dataset.piece_ids, dataset.augmentation_types)):
                 self.piece_to_indices.setdefault(pid, []).append((idx, aug))
        else:
             for idx in range(len(dataset)):
                 self.piece_to_indices.setdefault(str(idx), []).append((idx, "original"))

        self.groups = []
        for pid, items in self.piece_to_indices.items():
            origs = [i for i, a in items if a == "original"]
            augs = [i for i, a in items if a != "original"]
            self.groups.append(origs + augs)

        self.total_samples = 0
        for group in self.groups:
            self.total_samples += min(len(group), self.samples_per_piece)

    def __len__(self):
        if self.drop_last:
            return self.total_samples // self.batch_size
        return (self.total_samples + self.batch_size - 1) // self.batch_size

    def __iter__(self):
        groups = list(self.groups)
        if self.shuffle:
            import random
            random.shuffle(groups)
        
        batch = []
        for group in groups:
            if not group: continue
            selected = group[:self.samples_per_piece]
            
            for idx in selected:
                batch.append(idx)
                if len(batch) == self.batch_size:
                    yield batch
                    batch = []
        
        if len(batch) > 0 and not self.drop_last:
            yield batch